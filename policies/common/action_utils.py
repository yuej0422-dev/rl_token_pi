"""
Action utilities: normalization, unnormalize, clamping, chunk tools.
"""

from dataclasses import dataclass
from typing import Sequence

import torch
import numpy as np


@dataclass
class ActionConfig:
    action_dim: int = 7
    components: list[str] | None = None
    frame: str = "eef_delta"
    vla_horizon: int = 16
    rl_chunk_len: int = 8
    execute_prefix: int = 4
    store_stride: int = 1
    clip_action: bool = True
    max_delta_xyz: float = 0.02
    max_delta_rot: float = 0.05
    max_gripper_delta: float = 1.0

    action_mean: np.ndarray | None = None
    action_std: np.ndarray | None = None


def get_default_action_bounds() -> dict:
    """返回默认的 action 边界配置"""
    return {
        "max_delta_xyz": 0.02,
        "max_delta_rot": 0.05,
        "max_gripper_delta": 1.0,
        "action_dim": 7,
    }


class ActionProcessor:
    """
    处理 action 的 normalization、clamping 等操作。

    假设 action 是 delta pose + gripper，格式为:
    [dx, dy, dz, droll, dpitch, dyaw, gripper]
    """

    def __init__(self, config: ActionConfig):
        self.config = config
        self.action_dim = config.action_dim

        if config.action_mean is not None and config.action_std is not None:
            self.register_normalization(config.action_mean, config.action_std)
        else:
            self.action_mean = None
            self.action_std = None

    def register_normalization(
        self, mean: np.ndarray | Sequence[float], std: np.ndarray | Sequence[float]
    ):
        """注册 action 的 mean 和 std 用于 normalization"""
        self.action_mean = np.array(mean, dtype=np.float32)
        self.action_std = np.array(std, dtype=np.float32)
        self.action_mean = self.action_mean.reshape(1, -1)
        self.action_std = self.action_std.reshape(1, -1)

    def normalize(self, action: torch.Tensor | np.ndarray) -> torch.Tensor | np.ndarray:
        """
        将 action 标准化到 [-1, 1] 范围。
        假设 action 是 [-max, max] 范围的 delta。
        """
        if isinstance(action, torch.Tensor):
            return torch.tanh(action)
        else:
            return np.tanh(action)

    def unnormalize(
        self, normalized_action: torch.Tensor | np.ndarray
    ) -> torch.Tensor | np.ndarray:
        """从 normalized 范围恢复"""
        if self.action_mean is None or self.action_std is None:
            return normalized_action

        if isinstance(normalized_action, torch.Tensor):
            mean = torch.from_numpy(self.action_mean).to(normalized_action.device)
            std = torch.from_numpy(self.action_std).to(normalized_action.device)
            return normalized_action * std + mean
        else:
            return normalized_action * self.action_std + self.action_mean

    def clamp_action(
        self, action: torch.Tensor | np.ndarray
    ) -> torch.Tensor | np.ndarray:
        """
        对 delta action 进行 clamp，防止过大步长。

        格式: [dx, dy, dz, droll, dpitch, dyaw, gripper]
        前 6 维是 pose delta，最后 1 维是 gripper。
        """
        cfg = self.config

        if isinstance(action, torch.Tensor):
            device = action.device
            max_xyz = torch.tensor(cfg.max_delta_xyz, device=device)
            max_rot = torch.tensor(cfg.max_delta_rot, device=device)
            max_gripper = torch.tensor(cfg.max_gripper_delta, device=device)
        else:
            max_xyz = cfg.max_delta_xyz
            max_rot = cfg.max_delta_rot
            max_gripper = cfg.max_gripper_delta

        if isinstance(action, torch.Tensor):
            clamped = action.clone()
            clamped[..., 0:3] = clamped[..., 0:3].clamp(-max_xyz, max_xyz)
            clamped[..., 3:6] = clamped[..., 3:6].clamp(-max_rot, max_rot)
            clamped[..., 6:7] = clamped[..., 6:7].clamp(-max_gripper, max_gripper)
        else:
            clamped = action.copy()
            clamped[..., 0:3] = np.clip(clamped[..., 0:3], -max_xyz, max_xyz)
            clamped[..., 3:6] = np.clip(clamped[..., 3:6], -max_rot, max_rot)
            clamped[..., 6:7] = np.clip(clamped[..., 6:7], -max_gripper, max_gripper)

        return clamped

    def clip_to_limits(
        self, action: torch.Tensor | np.ndarray, limits: dict
    ) -> torch.Tensor | np.ndarray:
        """
        通用 clip 到指定限制。

        Args:
            action: [..., action_dim]
            limits: dict with keys like 'low', 'high', 'max_delta_xyz', etc.
        """
        if isinstance(action, torch.Tensor):
            return torch.clip(action, limits.get("low", -1), limits.get("high", 1))
        else:
            return np.clip(action, limits.get("low", -1), limits.get("high", 1))


def clamp_delta_xyz(
    action: torch.Tensor | np.ndarray, max_delta: float = 0.02
) -> torch.Tensor | np.ndarray:
    """只 clamp xyz delta"""
    result = action.copy() if not isinstance(action, torch.Tensor) else action.clone()
    result[..., 0:3] = np.clip(result[..., 0:3], -max_delta, max_delta)
    return result


def clamp_delta_rot(
    action: torch.Tensor | np.ndarray, max_delta: float = 0.05
) -> torch.Tensor | np.ndarray:
    """只 clamp rotation delta"""
    result = action.copy() if not isinstance(action, torch.Tensor) else action.clone()
    result[..., 3:6] = np.clip(result[..., 3:6], -max_delta, max_delta)
    return result


def clamp_gripper(
    action: torch.Tensor | np.ndarray, max_delta: float = 1.0
) -> torch.Tensor | np.ndarray:
    """只 clamp gripper delta"""
    result = action.copy() if not isinstance(action, torch.Tensor) else action.clone()
    result[..., 6:7] = np.clip(result[..., 6:7], -max_delta, max_delta)
    return result


def action_chunk_to_single_step(
    action_chunk: torch.Tensor | np.ndarray, step_idx: int = 0
) -> torch.Tensor | np.ndarray:
    """
    从 action chunk 中提取单个 step 的 action。

    Args:
        action_chunk: [..., chunk_len, action_dim]
        step_idx: 要提取的 step 索引

    Returns:
        [..., action_dim]
    """
    if isinstance(action_chunk, torch.Tensor):
        return action_chunk[..., step_idx, :]
    else:
        return action_chunk[..., step_idx, :]


def action_chunk_execute_prefix(
    action_chunk: torch.Tensor | np.ndarray, prefix_len: int
) -> list[torch.Tensor | np.ndarray]:
    """
    将 action chunk 拆分为 prefix 长度的小块列表。

    Args:
        action_chunk: [B, chunk_len, action_dim]
        prefix_len: 每个小块的长度

    Returns:
        list of [B, action_dim] actions
    """
    if isinstance(action_chunk, torch.Tensor):
        return torch.split(action_chunk, prefix_len, dim=1)
    else:
        return np.split(action_chunk, prefix_len, axis=1)


def single_action_to_chunk(
    action: torch.Tensor | np.ndarray, chunk_len: int, mode: str = "repeat"
) -> torch.Tensor | np.ndarray:
    """
    将单个 action 扩展为 action chunk。

    Args:
        action: [..., action_dim]
        chunk_len: 目标 chunk 长度
        mode: 'repeat' - 重复，或者 'zero' - 填充零

    Returns:
        [..., chunk_len, action_dim]
    """
    if isinstance(action, torch.Tensor):
        expand_dims = (1,) * (action.ndim - 1) + (chunk_len, 1)
        if mode == "repeat":
            return action.unsqueeze(-2).expand(*(-1,) * action.ndim, chunk_len).clone()
        else:
            return torch.zeros(
                *action.shape[:-1], chunk_len, action.shape[-1], device=action.device
            )
    else:
        if mode == "repeat":
            return np.repeat(action[..., np.newaxis, :], chunk_len, axis=-2)
        else:
            return np.zeros((*action.shape[:-1], chunk_len, action.shape[-1]))


def build_chunk_transition(
    obs_cache: list,
    action_cache: list,
    reward_cache: list,
    info_cache: list,
    ref_chunk_cache: list,
    policy_chunk_cache: list,
    executed_chunk_cache: list,
    discount_steps: int,
    chunk_len: int,
) -> list[dict]:
    """
    从 rollout cache 构造 chunk transitions。

    用于每个 env step 是单步但我们学习的是 chunk 的情况。
    """
    transitions = []
    num_steps = len(obs_cache)

    for start in range(0, num_steps, discount_steps):
        end = min(start + chunk_len, num_steps)
        if end - start < chunk_len:
            pad_len = chunk_len - (end - start)
            start = end - chunk_len
            if start < 0:
                continue

        transition = {
            "obs": obs_cache[start],
            "next_obs": obs_cache[min(start + discount_steps, num_steps - 1)],
            "reference_action_chunk": ref_chunk_cache[start]
            if start < len(ref_chunk_cache)
            else None,
            "policy_action_chunk": policy_chunk_cache[start]
            if start < len(policy_chunk_cache)
            else None,
            "executed_action_chunk": executed_chunk_cache[start]
            if start < len(executed_chunk_cache)
            else None,
            "reward": reward_cache[start] if start < len(reward_cache) else 0.0,
            "done": info_cache[start].get("done", False) if start < len(info_cache) else False,
            "discount_steps": discount_steps,
        }
        transitions.append(transition)

    return transitions
