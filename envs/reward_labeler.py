"""
Reward Labeler.

支持 human label reward (success/failure) 和 optional dense reward。
"""

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np


@dataclass
class RewardConfig:
    """Reward 配置"""
    mode: str = "sparse_terminal_human_label"
    success_reward: float = 1.0
    failure_reward: float = 0.0
    timeout_reward: float = 0.0
    dense_reward_enabled: bool = False
    dense_reward_scale: float = 1.0


class RewardLabeler:
    """
    Reward 计算器。

    支持：
    - Sparse terminal human label (success/failure)
    - Optional dense reward
    - Timeout handling
    """

    def __init__(
        self,
        config: RewardConfig | dict | None = None,
        teleop_device: Any | None = None,
        dense_reward_fn: Callable | None = None,
    ):
        if config is None:
            config = RewardConfig()
        elif isinstance(config, dict):
            config = RewardConfig(**config)

        self.config = config
        self.teleop_device = teleop_device
        self.dense_reward_fn = dense_reward_fn

        self._episode_reward = 0.0
        self._dense_rewards = []

    def get_reward(
        self, obs: dict | None = None, action: np.ndarray | None = None
    ) -> tuple[float, bool, dict]:
        """
        计算 reward。

        Args:
            obs: 当前 observation
            action: 当前 action

        Returns:
            reward: float
            terminated: bool (是否 episode 结束)
            reward_info: dict 包含 reward 相关信息
        """
        if self.teleop_device is not None:
            return self._get_human_labeled_reward()
        else:
            return self._get_dummy_reward()

    def _get_human_labeled_reward(self) -> tuple[float, bool, dict]:
        """从遥操作设备获取 human label"""
        events = self.teleop_device.get_events()

        if events.get("SUCCESS", False):
            return (
                self.config.success_reward,
                True,
                {"success": True, "failure": False, "label_source": "human"},
            )

        if events.get("FAILURE", False):
            return (
                self.config.failure_reward,
                True,
                {"success": False, "failure": True, "label_source": "human"},
            )

        if events.get("TIMEOUT", False):
            return (
                self.config.timeout_reward,
                True,
                {"success": False, "failure": False, "label_source": "timeout"},
            )

        return 0.0, False, {"success": False, "failure": False}

    def _get_dummy_reward(self) -> tuple[float, bool, dict]:
        """虚拟 reward（无 human label）"""
        return 0.0, False, {"success": False, "failure": False}

    def get_dense_reward(
        self, obs: dict, action: np.ndarray | None = None
    ) -> tuple[float, dict]:
        """
        计算 dense reward。

        Args:
            obs: observation
            action: action

        Returns:
            dense_reward, dense_reward_info
        """
        if not self.config.dense_reward_enabled or self.dense_reward_fn is None:
            return 0.0, {}

        reward = self.dense_reward_fn(obs, action)
        info = {"dense_reward": reward}

        return reward * self.config.dense_reward_scale, info

    def combine_reward(
        self, obs: dict, action: np.ndarray | None = None
    ) -> tuple[float, bool, dict]:
        """
        组合 sparse 和 dense reward。

        Returns:
            total_reward, terminated, combined_info
        """
        sparse_reward, terminated, sparse_info = self.get_reward(obs, action)

        total_reward = sparse_reward
        combined_info = {**sparse_info}

        if self.config.dense_reward_enabled:
            dense_reward, dense_info = self.get_dense_reward(obs, action)
            total_reward += dense_reward
            combined_info.update(dense_info)

        return total_reward, terminated, combined_info

    def reset(self):
        """重置 reward 计算器"""
        self._episode_reward = 0.0
        self._dense_rewards = []


class TeleopEventMapper:
    """
    遥操作设备事件映射器。

    将 teleop device 的事件映射为 reward label 事件。
    """

    def __init__(self, teleop_device: Any):
        self.teleop_device = teleop_device
        self._last_events = {}

    def get_events(self) -> dict[str, bool]:
        """获取当前事件"""
        raw_events = self.teleop_device.get_events()

        mapped = {
            "SUCCESS": raw_events.get("success", False) or raw_events.get("SUCCESS", False),
            "FAILURE": raw_events.get("failure", False) or raw_events.get("FAILURE", False),
            "TIMEOUT": raw_events.get("timeout", False) or raw_events.get("TIMEOUT", False),
            "IS_INTERVENTION": raw_events.get("is_intervention", False) or raw_events.get("INTERVENTION", False),
            "START_RL_PHASE": raw_events.get("start_rl_phase", False) or raw_events.get("START_RL", False),
            "EMERGENCY_STOP": raw_events.get("estop", False) or raw_events.get("ESTOP", False),
            "TERMINATE_EPISODE": raw_events.get("terminate", False) or raw_events.get("TERMINATE", False),
        }

        self._last_events = mapped
        return mapped


class KeyboardTeleopEmulator:
    """
    键盘遥操作模拟器，用于测试。

    按键映射：
    - 's': success
    - 'f': failure
    - 'i': intervention
    - 'r': start RL phase
    - 'e': emergency stop
    - 't': terminate
    """

    def __init__(self):
        self._events = {
            "success": False,
            "failure": False,
            "timeout": False,
            "is_intervention": False,
            "start_rl_phase": False,
            "estop": False,
            "terminate": False,
        }
        self._action = np.zeros(7, dtype=np.float32)

    def get_events(self) -> dict[str, bool]:
        """获取当前事件"""
        return self._events.copy()

    def set_event(self, key: str, value: bool):
        """设置事件"""
        self._events[key] = value

    def get_action(self) -> np.ndarray:
        """获取当前 action"""
        return self._action.copy()

    def set_action(self, action: np.ndarray):
        """设置 action"""
        self._action = action.copy()

    def reset(self):
        """重置所有事件"""
        for key in self._events:
            self._events[key] = False

    def step(self) -> tuple[dict, np.ndarray]:
        """执行一步"""
        events = self.get_events()
        action = self.get_action()
        return events, action
