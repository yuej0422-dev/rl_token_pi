"""
Safety Wrapper for Flexiv RLT Environment.

提供动作限制、工作空间限制、紧急停止等功能。
"""

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np


@dataclass
class SafetyConfig:
    """安全配置"""
    enabled: bool = True
    max_delta_xyz: float = 0.02
    max_delta_rot: float = 0.05
    max_gripper_delta: float = 1.0

    workspace_limits: dict | None = None  # {"x": (-1, 1), "y": (-1, 1), "z": (0, 1)}
    eef_position_limits: dict | None = None

    enable_collision_check: bool = False
    collision_margin: float = 0.01

    estop_enabled: bool = True


class SafetyWrapper:
    """
    安全检查 wrapper。

    在动作发送给机器人之前进行：
    1. Delta 幅度限制
    2. 工作空间限制
    3. 碰撞检查（可选）
    4. 紧急停止检查
    """

    def __init__(self, config: SafetyConfig | dict | None = None):
        if config is None:
            config = SafetyConfig()
        elif isinstance(config, dict):
            config = SafetyConfig(**config)

        self.config = config
        self._estop_triggered = False
        self._violation_count = 0

        self._workspace = WorkspaceChecker(config.workspace_limits)
        self._eef_limits = EEFPositionChecker(config.eef_position_limits)

    def clip(self, action: np.ndarray) -> np.ndarray:
        """
        对动作进行 clamp。

        Args:
            action: [action_dim] delta action

        Returns:
            clamped action
        """
        cfg = self.config
        result = action.copy()

        result[..., 0:3] = np.clip(result[..., 0:3], -cfg.max_delta_xyz, cfg.max_delta_xyz)
        result[..., 3:6] = np.clip(result[..., 3:6], -cfg.max_delta_rot, cfg.max_delta_rot)
        result[..., 6:7] = np.clip(result[..., 6:7], -cfg.max_gripper_delta, cfg.max_gripper_delta)

        return result

    def check(self, action: np.ndarray, current_pose: np.ndarray | None = None) -> bool:
        """
        执行安全检查。

        Args:
            action: [action_dim] delta action
            current_pose: 当前 TCP pose [x, y, z, qx, qy, qz, qw]

        Returns:
            True if safe, False if violation
        """
        if not self.config.enabled:
            return True

        if self._estop_triggered:
            return False

        if current_pose is not None:
            next_pose = self._compute_next_pose(current_pose, action)

            if not self._workspace.contains(next_pose):
                self._violation_count += 1
                return False

            if not self._eef_limits.contains(next_pose):
                self._violation_count += 1
                return False

        return True

    def check_workspace(self, pose: np.ndarray) -> bool:
        """检查是否在工作空间内"""
        return self._workspace.contains(pose)

    def _compute_next_pose(
        self, current_pose: np.ndarray, delta: np.ndarray
    ) -> np.ndarray:
        """计算下一个 pose"""
        next_pose = current_pose.copy()
        next_pose[:3] += delta[:3]
        return next_pose

    def trigger_estop(self):
        """触发紧急停止"""
        self._estop_triggered = True

    def release_estop(self):
        """释放紧急停止"""
        self._estop_triggered = False

    @property
    def is_estop(self) -> bool:
        """是否触发紧急停止"""
        return self._estop_triggered

    @property
    def violation_count(self) -> int:
        """安全违规次数"""
        return self._violation_count

    def reset_violation_count(self):
        """重置违规计数"""
        self._violation_count = 0


class WorkspaceChecker:
    """
    工作空间检查器。

    检查 TCP pose 是否在允许的笛卡尔空间范围内。
    """

    def __init__(self, limits: dict | None = None):
        if limits is None:
            limits = {
                "x": (-1.0, 1.0),
                "y": (-1.0, 1.0),
                "z": (-0.5, 1.5),
            }

        self.limits = {k: (float(v[0]), float(v[1])) for k, v in limits.items()}

    def contains(self, pose: np.ndarray) -> bool:
        """
        检查 pose 是否在工作空间内。

        Args:
            pose: [x, y, z, ...] 或 [x, y, z, qx, qy, qz, qw]

        Returns:
            True if inside workspace
        """
        pos = pose[:3]

        for i, axis in enumerate(["x", "y", "z"]):
            if axis in self.limits:
                low, high = self.limits[axis]
                if not (low <= pos[i] <= high):
                    return False

        return True

    def clamp_to_workspace(self, pose: np.ndarray) -> np.ndarray:
        """将 pose clamp 到工作空间内"""
        result = pose.copy()
        pos = result[:3]

        for i, axis in enumerate(["x", "y", "z"]):
            if axis in self.limits:
                low, high = self.limits[axis]
                pos[i] = np.clip(pos[i], low, high)

        return result


class EEFPositionChecker:
    """
    末端执行器位置检查器。

    可以设置更复杂的位置限制（如避障区域）。
    """

    def __init__(self, limits: dict | None = None):
        self.limits = limits or {}

        self._forbidden_regions = []
        if "forbidden" in limits:
            for region in limits["forbidden"]:
                self._forbidden_regions.append(ForbiddenRegion(region))

    def contains(self, pose: np.ndarray) -> bool:
        """
        检查 pose 是否在允许位置。

        Args:
            pose: [x, y, z, ...]

        Returns:
            True if allowed
        """
        pos = pose[:3]

        for key, (low, high) in self.limits.items():
            if key in ["x", "y", "z"]:
                idx = ["x", "y", "z"].index(key)
                if not (float(low) <= pos[idx] <= float(high)):
                    return False

        for region in self._forbidden_regions:
            if region.contains(pos):
                return False

        return True


class ForbiddenRegion:
    """
    禁止区域定义。

    可以定义球形、箱形等禁止区域。
    """

    def __init__(self, config: dict):
        self.type = config.get("type", "sphere")
        self.center = np.array(config["center"], dtype=np.float32)

        if self.type == "sphere":
            self.radius = config.get("radius", 0.1)
        elif self.type == "box":
            self.extents = np.array(config["extents"], dtype=np.float32)

    def contains(self, pos: np.ndarray) -> bool:
        """检查位置是否在禁止区域内"""
        pos = np.array(pos[:3])

        if self.type == "sphere":
            return np.linalg.norm(pos - self.center) < self.radius
        elif self.type == "box":
            half_extents = self.extents / 2
            lower = self.center - half_extents
            upper = self.center + half_extents
            return np.all(pos >= lower) and np.all(pos <= upper)

        return False


def clamp_action(
    action: np.ndarray,
    max_delta_xyz: float = 0.02,
    max_delta_rot: float = 0.05,
    max_gripper_delta: float = 1.0,
) -> np.ndarray:
    """便捷的 clamp action 函数"""
    result = action.copy()
    result[..., 0:3] = np.clip(result[..., 0:3], -max_delta_xyz, max_delta_xyz)
    result[..., 3:6] = np.clip(result[..., 3:6], -max_delta_rot, max_delta_rot)
    result[..., 6:7] = np.clip(result[..., 6:7], -max_gripper_delta, max_gripper_delta)
    return result
