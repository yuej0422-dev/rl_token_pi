"""
Flexiv RLT Environment.

Gymnasium 风格的非夕机械臂环境，支持 RL Token 在线学习。
三相机配置与 old_deploy 一致：
- camera_0: L515 (third view) - [960, 540] RGB, no depth
- camera_1: D405 (front) - [640, 480] RGB + depth
- camera_2: D405 (behind) - [640, 480] RGB + depth
"""

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import gymnasium as gym
import numpy as np
import torch


@dataclass
class FlexivEnvConfig:
    robot_sn: str = "Rizon4s-063274"
    control_hz: int = 10
    embodiment_config_path: str | None = None
    camera_config: dict = field(default_factory=dict)
    language_instruction: str = ""
    max_episode_steps: int = 1000
    sim_mode: bool = True  # True for simulation, False for real robot
    image_keys: list[str] = field(default_factory=lambda: ["camera_0_rgb", "camera_1_rgb", "camera_2_rgb"])


@dataclass
class ObservationSpace:
    """Observation space definition"""
    proprio_dim: int = 14  # eef_pose(7) + gripper_width(1) + joint_pos(6)
    image_keys: list[str] = field(default_factory=lambda: ["camera_0"])
    use_images: bool = True


class FlexivRLTEnv(gym.Env):
    """
    Flexiv RLT 环境。

    支持：
    - Gymnasium 风格 API
    - Safety wrapper 集成
    - Human label reward
    - Critical phase 控制
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        config: FlexivEnvConfig | None = None,
        safety_wrapper: "SafetyWrapper | None" = None,
        reward_labeler: "RewardLabeler | None" = None,
        obs_processor: Callable | None = None,
        device: str = "cuda",
    ):
        super().__init__()

        self.config = config or FlexivEnvConfig()
        self.safety_wrapper = safety_wrapper
        self.reward_labeler = reward_labeler
        self.obs_processor = obs_processor
        self.device = torch.device(device)

        self.control_dt = 1.0 / self.config.control_hz
        self.max_episode_steps = self.config.max_episode_steps
        self.current_step = 0

        self._init_cameras()
        self.robot = self._connect_robot()
        self._define_spaces()

        self._rollout_cache = {
            "obs": [],
            "actions": [],
            "rewards": [],
            "infos": [],
        }

    def _init_cameras(self):
        """初始化三相机"""
        if self.config.sim_mode:
            self.camera_wrapper = None
            return

        if self.config.embodiment_config_path and Path(self.config.embodiment_config_path).exists():
            from .flexiv_camera import FlexivCameraObserver
            self.camera_wrapper = FlexivCameraObserver(
                embodiment_config_path=self.config.embodiment_config_path
            )
        else:
            self.camera_wrapper = None

    def _connect_robot(self):
        """连接 Flexiv 机械臂"""
        if self.config.sim_mode:
            return MockFlexivRobot(self.config.robot_sn)
        else:
            from flexiv_interface import FlexivInterface
            return FlexivInterface(
                sn=self.config.robot_sn,
            )

    def _define_spaces(self):
        """定义 observation 和 action space"""
        self.observation_space = gym.spaces.Dict({
            "proprio": gym.spaces.Box(
                low=-np.inf, high=np.inf, shape=(14,), dtype=np.float32
            ),
            "camera_0_rgb": gym.spaces.Box(
                low=0, high=255, shape=(540, 960, 3), dtype=np.uint8
            ),
            "camera_1_rgb": gym.spaces.Box(
                low=0, high=255, shape=(480, 640, 3), dtype=np.uint8
            ),
            "camera_2_rgb": gym.spaces.Box(
                low=0, high=255, shape=(480, 640, 3), dtype=np.uint8
            ),
        })

        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(7,), dtype=np.float32
        )

    def reset(self, seed: int | None = None, options: dict | None = None) -> tuple[dict, dict]:
        """Reset environment"""
        super().reset(seed=seed)

        self.current_step = 0
        self._rollout_cache = {
            "obs": [],
            "actions": [],
            "rewards": [],
            "infos": [],
        }

        obs = self._get_observation()
        info = {"reset": True}

        return obs, info

    def step(self, action: np.ndarray | torch.Tensor) -> tuple[dict, float, bool, bool, dict]:
        """
        执行一步。

        Args:
            action: [action_dim] 单步 action

        Returns:
            next_obs, reward, terminated, truncated, info
        """
        if isinstance(action, torch.Tensor):
            action = action.cpu().numpy()

        self.current_step += 1

        if self.safety_wrapper is not None:
            action = self.safety_wrapper.clip(action)

        self.robot.send_action(action)
        time.sleep(self.control_dt)

        next_obs = self._get_observation()

        if self.reward_labeler is not None:
            reward, terminated, reward_info = self.reward_labeler.get_reward()
        else:
            reward = 0.0
            terminated = False
            reward_info = {}

        truncated = self.current_step >= self.max_episode_steps

        info = {
            **reward_info,
            "safety_ok": True,
            "raw_action": action.copy(),
            "step": self.current_step,
        }

        self._rollout_cache["obs"].append(self._get_observation())
        self._rollout_cache["actions"].append(action)
        self._rollout_cache["rewards"].append(reward)
        self._rollout_cache["infos"].append(info)

        return next_obs, reward, terminated, truncated, info

    def _get_observation(self) -> dict:
        """获取当前 observation"""
        proprio = self.robot.get_proprioception()

        obs = {
            "proprio": proprio.astype(np.float32),
        }

        if self.camera_wrapper is not None:
            camera_obs = self.camera_wrapper.get_observation()
            obs.update(camera_obs)
        else:
            for key in self.config.image_keys:
                obs[key] = self.robot.get_camera_image(key)

        if self.obs_processor is not None:
            obs = self.obs_processor(obs)

        return obs

    def emergency_stop(self):
        """紧急停止"""
        self.robot.emergency_stop()

    def get_rollout_cache(self) -> dict:
        """获取 rollout cache"""
        return self._rollout_cache

    def clear_rollout_cache(self):
        """清除 rollout cache"""
        self._rollout_cache = {
            "obs": [],
            "actions": [],
            "rewards": [],
            "infos": [],
        }

    def close(self):
        """关闭环境"""
        if self.camera_wrapper is not None:
            self.camera_wrapper.release()
        self.robot.disconnect()


class MockFlexivRobot:
    """Mock Flexiv robot for testing without real hardware."""

    def __init__(self, sn: str):
        self.sn = sn
        self._connected = True
        self._e_stop = False

        self._proprio = np.zeros(14, dtype=np.float32)
        self._eef_pose = np.array([0.5, 0.0, 0.3, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        self._joint_pos = np.zeros(6, dtype=np.float32)
        self._gripper_width = np.array([0.0], dtype=np.float32)

    def connect(self) -> bool:
        self._connected = True
        return True

    def disconnect(self):
        self._connected = False

    def reset(self):
        """Reset robot to home position"""
        self._eef_pose = np.array([0.5, 0.0, 0.3, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        self._joint_pos = np.zeros(6, dtype=np.float32)
        self._gripper_width = np.array([0.0], dtype=np.float32)
        self._update_proprio()

    def send_action(self, action: np.ndarray):
        """Send action to robot"""
        if self._e_stop:
            return

        delta = action[:6] * 0.01
        self._eef_pose[:6] += delta
        self._gripper_width += action[6:7] * 0.1
        self._gripper_width = np.clip(self._gripper_width, 0.0, 1.0)

        self._update_proprio()

    def get_proprioception(self) -> np.ndarray:
        """Get proprioception data"""
        return self._proprio.copy()

    def get_camera_image(self, camera_name: str = "camera_0") -> np.ndarray:
        """Get camera image"""
        if "camera_0" in camera_name:
            return np.random.randint(0, 255, (540, 960, 3), dtype=np.uint8)
        elif "camera_1" in camera_name or "camera_2" in camera_name:
            return np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        else:
            return np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

    def get_robot_state(self) -> dict:
        """Get full robot state"""
        return {
            "eef_pose": self._eef_pose.copy(),
            "joint_pos": self._joint_pos.copy(),
            "gripper_width": self._gripper_width.copy(),
            "proprio": self._proprio.copy(),
        }

    def emergency_stop(self):
        """Trigger emergency stop"""
        self._e_stop = True

    def release_estop(self):
        """Release emergency stop"""
        self._e_stop = False

    def _update_proprio(self):
        """Update internal proprioception"""
        self._proprio = np.concatenate([
            self._eef_pose,
            self._gripper_width,
            self._joint_pos,
        ]).astype(np.float32)


def make_flexiv_rlt_env(
    config: FlexivEnvConfig | dict,
    safety_config: dict | None = None,
    reward_config: dict | None = None,
) -> FlexivRLTEnv:
    """创建 Flexiv RLT 环境的便捷函数"""
    if isinstance(config, dict):
        config = FlexivEnvConfig(**config)

    safety_wrapper = None
    if safety_config is not None:
        from .safety_wrapper import SafetyWrapper
        safety_wrapper = SafetyWrapper(safety_config)

    reward_labeler = None
    if reward_config is not None:
        from .reward_labeler import RewardLabeler
        reward_labeler = RewardLabeler(reward_config)

    return FlexivRLTEnv(
        config=config,
        safety_wrapper=safety_wrapper,
        reward_labeler=reward_labeler,
    )
