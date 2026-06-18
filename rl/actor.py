"""
RL Token Actor Process.

真机采样进程，负责：
- 接收 Learner 的参数更新
- 环境 reset / step
- Base VLA / RLT policy 执行
- 人工干预检测
- Transition 构造和发送
"""

import time
from dataclasses import dataclass
from multiprocessing import Queue
from typing import Any

import numpy as np
import torch


@dataclass
class ActorConfig:
    """Actor 配置"""
    phase_control_mode: str = "manual_switch_first"
    base_vla_before_critical_phase: bool = True
    rl_policy_after_switch: bool = True
    train_only_after_switch: bool = True
    store_only_critical_phase: bool = True
    terminal_label_required: bool = True

    execute_prefix: int = 4
    rl_chunk_len: int = 50
    store_stride: int = 1

    max_episode_steps: int = 1000


class RLTokenActorProcess:
    """
    RL Token Actor Process。

    职责：
    1. 接收最新 actor 参数
    2. 环境 reset
    3. 运行 base VLA / RLT policy
    4. 监听 teleop device
    5. 执行动作到 Flexiv
    6. 构造 transition
    7. 发送 transition 到 Learner
    8. 执行安全检查和 emergency stop
    """

    def __init__(
        self,
        policy: torch.nn.Module,
        env: Any,
        teleop_device: Any | None = None,
        transition_queue: Queue | None = None,
        parameters_queue: Queue | None = None,
        config: ActorConfig | dict | None = None,
        device: str = "cuda",
    ):
        self.device = torch.device(device)
        self.policy = policy.to(self.device)
        self.env = env
        self.teleop_device = teleop_device
        self.transition_queue = transition_queue
        self.parameters_queue = parameters_queue

        if config is None:
            config = ActorConfig()
        elif isinstance(config, dict):
            config = ActorConfig(**config)
        self.config = config

        self.actor_version = -1
        self._running = False
        self._action_history: list[np.ndarray] = []   # episode 真实执行 action 历史
        self._stats = {
            "episodes": 0,
            "steps": 0,
            "interventions": 0,
            "rl_phase_steps": 0,
            "vla_phase_steps": 0,
        }

    def run(self):
        """主循环"""
        self._running = True
        print("[Actor] Starting actor process...")

        while self._running:
            self.try_receive_new_actor_params()

            success = self.run_episode()
            if success:
                self._stats["episodes"] += 1

        print("[Actor] Actor process stopped.")

    def run_episode(self) -> bool:
        """
        运行一个 episode。

        Returns:
            True if episode completed successfully
        """
        try:
            obs, info = self.env.reset()
        except Exception as e:
            print(f"[Actor] Error during reset: {e}")
            return False

        self._action_history.clear()  # 新 episode 重置 action 历史

        done = False
        in_rl_phase = not self.config.base_vla_before_critical_phase
        episode_steps = 0

        while not done and episode_steps < self.config.max_episode_steps:
            episode_steps += 1

            self.try_receive_new_actor_params()

            teleop_events = self._get_teleop_events()

            if teleop_events.get("EMERGENCY_STOP", False):
                self.env.emergency_stop()
                print("[Actor] Emergency stop triggered!")
                return False

            if teleop_events.get("TERMINATE_EPISODE", False):
                print("[Actor] Episode terminated by teleop.")
                return False

            if not in_rl_phase:
                transition = self._step_base_vla_phase(obs, teleop_events)
                obs = transition["next_obs"]
                self._stats["vla_phase_steps"] += 1

                if teleop_events.get("START_RL_PHASE", False):
                    print("[Actor] Switching to RL phase.")
                    in_rl_phase = True
                continue

            transition = self._step_rlt_phase(obs, teleop_events)

            if self.transition_queue is not None and in_rl_phase:
                self.transition_queue.put(transition)

            obs = transition["next_obs"]
            done = transition["done"]
            self._stats["steps"] += 1
            self._stats["rl_phase_steps"] += 1

            if transition.get("is_intervention", False):
                self._stats["interventions"] += 1

        self._stats["steps"] += episode_steps
        return True

    def _step_base_vla_phase(
        self,
        obs: dict,
        teleop_events: dict,
    ) -> dict:
        """Base VLA phase step"""
        with torch.no_grad():
            a_ref = self.policy.get_reference_action_chunk(obs)
            a_exec = a_ref[:, 0, :]

        a_exec_np = a_exec[0].cpu().numpy()
        self._action_history.append(a_exec_np)

        next_obs, reward, terminated, truncated, info = self.env.step(a_exec_np)

        executed_action_chunk = self._build_executed_action_chunk()

        transition = self._build_transition(
            obs=obs,
            next_obs=next_obs,
            policy_action_chunk=a_ref,
            reference_action_chunk=a_ref,
            executed_action_chunk=executed_action_chunk,
            source="vla_warmup" if not self.config.store_only_critical_phase else None,
            is_intervention=False,
            info=info,
            terminated=terminated,
            truncated=truncated,
        )

        return transition

    def _step_rlt_phase(
        self,
        obs: dict,
        teleop_events: dict,
    ) -> dict:
        """RLT phase step"""
        with torch.no_grad():
            z_rl = self.policy.get_rl_token(obs)
            a_ref = self.policy.get_reference_action_chunk(obs)
            proprio = self._get_proprio(obs)

            a_pi, _ = self.policy.actor(z_rl, proprio, a_ref, deterministic=True)
            a_pi = self.policy.clamp_action_chunk(a_pi)

        is_intervention = teleop_events.get("IS_INTERVENTION", False)

        if is_intervention:
            human_action = self._get_human_action()
            executed_single = human_action.cpu().numpy()
            source = "human_intervention"
        else:
            executed_single = a_pi[0].cpu().numpy()
            source = "rl_online"

        self._action_history.append(executed_single)

        next_obs, reward, terminated, truncated, info = self.env.step(executed_single)

        executed_action_chunk = self._build_executed_action_chunk()

        transition = self._build_transition(
            obs=obs,
            next_obs=next_obs,
            policy_action_chunk=a_pi,
            reference_action_chunk=a_ref,
            executed_action_chunk=executed_action_chunk,
            source=source,
            is_intervention=is_intervention,
            info=info,
            terminated=terminated,
            truncated=truncated,
        )

        return transition

    def _build_executed_action_chunk(self) -> torch.Tensor:
        """
        从 episode action history 中取最近 rl_chunk_len 步的真实执行 action，
        padding 不足的部分。

        Returns:
            executed_action_chunk: [1, rl_chunk_len, action_dim]
        """
        chunk_len = self.config.rl_chunk_len
        device = self.device

        if len(self._action_history) == 0:
            executed = torch.zeros(1, chunk_len, self.policy.action_dim, device=device)
            return executed

        recent = self._action_history[-chunk_len:]
        if len(recent) < chunk_len:
            pad_len = chunk_len - len(recent)
            pad = [np.zeros(self.policy.action_dim, dtype=np.float32)] * pad_len
            recent = pad + recent

        chunk = torch.from_numpy(np.stack(recent)).float().to(device)
        return chunk.unsqueeze(0)

    def _build_transition(
        self,
        obs: dict,
        next_obs: dict,
        policy_action_chunk: torch.Tensor,
        reference_action_chunk: torch.Tensor,
        executed_action_chunk: torch.Tensor,
        source: str,
        is_intervention: bool,
        info: dict,
        terminated: bool = False,
        truncated: bool = False,
    ) -> dict:
        """构建 transition dict"""
        transition = {
            "obs": obs,
            "next_obs": next_obs,
            "proprio": self._get_proprio(obs),
            "next_proprio": self._get_proprio(next_obs),
            "reference_action_chunk": reference_action_chunk.cpu(),
            "policy_action_chunk": policy_action_chunk.cpu(),
            "executed_action_chunk": executed_action_chunk.cpu(),
            "reward": info.get("reward", 0.0),
            "done": terminated or truncated,
            "discount_steps": self.config.store_stride,
            "source": source,
            "is_intervention": is_intervention,
            "success": info.get("success", False),
            "failure": info.get("failure", False),
            "policy_version": self.actor_version,
            "timestamp": time.time(),
        }

        if is_intervention:
            transition["intervention_action_chunk"] = executed_action_chunk.cpu()

        return transition

    def _get_teleop_events(self) -> dict:
        """获取 teleop 事件"""
        if self.teleop_device is not None:
            return self.teleop_device.get_events()
        return {}

    def _get_human_action(self) -> torch.Tensor:
        """获取 human action"""
        if self.teleop_device is not None:
            action = self.teleop_device.get_action()
            return torch.from_numpy(action).float().to(self.device)
        return torch.zeros(7, device=self.device)

    def _get_proprio(self, obs: dict) -> torch.Tensor:
        """获取 proprio"""
        if "proprio" in obs:
            proprio = obs["proprio"]
            if isinstance(proprio, torch.Tensor):
                return proprio.to(self.device)
            return torch.tensor(proprio, device=self.device)
        return torch.zeros(1, 14, device=self.device)

    def try_receive_new_actor_params(self):
        """尝试接收新的 actor 参数"""
        if self.parameters_queue is None:
            return

        while not self.parameters_queue.empty():
            try:
                payload = self.parameters_queue.get_nowait()
                if payload["version"] > self.actor_version:
                    self.policy.load_actor_params(payload["actor_state_dict"])
                    self.actor_version = payload["version"]
                    print(f"[Actor] Loaded actor version {self.actor_version}")
            except Exception:
                break

    def stop(self):
        """停止 actor"""
        self._running = False

    def get_stats(self) -> dict:
        """获取统计信息"""
        stats = self._stats.copy()
        stats["actor_version"] = self.actor_version
        stats["in_rl_phase"] = self._running
        return stats
