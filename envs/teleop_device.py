"""
Teleop Device Interface.

提供统一的遥操作设备接口，支持：
- SpaceMouseIntervention（真实硬件）
- KeyboardTeleopEmulator（键盘模拟，用于测试）

同时支持从 config 字段自动选择。
"""

from __future__ import annotations

import sys
import time
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .spacemouse_intervention import SpacemouseIntervention


class TeleopDevice(ABC):
    """遥操作设备抽象接口。"""

    @abstractmethod
    def get_events(self) -> dict[str, bool]:
        """返回当前事件状态。"""

    @abstractmethod
    def get_action(self) -> np.ndarray:
        """返回当前动作（归一化到 [-1, 1]）。"""

    @abstractmethod
    def reset(self):
        """重置设备状态（episode 开始时调用）。"""

    @abstractmethod
    def close(self):
        """关闭设备。"""

    @property
    @abstractmethod
    def control_mode(self) -> str:
        """当前控制模式: 'POLICY' | 'HUMAN'"""


class SpaceMouseTeleopDevice(TeleopDevice):
    """
    SpaceMouse 遥操作设备。

    封装 SpacemouseIntervention，提供 RewardLabeler 需要的统一接口。
    """

    def __init__(self, intervention: "SpacemouseIntervention"):
        self._intervention = intervention

    def get_events(self) -> dict[str, bool]:
        success = self._intervention.consume_success_request()
        return {
            "success": success,
            "failure": False,
            "timeout": False,
            "is_intervention": self._intervention.control_mode == "HUMAN",
            "start_rl_phase": False,
            "estop": False,
            "terminate": False,
        }

    def get_action(self) -> np.ndarray:
        return self._intervention._last_expert_a

    def reset(self):
        self._intervention.reset()

    def close(self):
        self._intervention.close()

    @property
    def control_mode(self) -> str:
        return self._intervention.control_mode


class KeyboardTeleopEmulator:
    """
    键盘遥操作模拟器，用于测试（替代 SpaceMouse）。

    按键映射：
    - 's' / 'S': success
    - 'f' / 'F': failure
    - 'i' / 'I': intervention 切换
    - 'e' / 'E': emergency stop
    - 't' / 'T': terminate
    - Arrow keys: 6DOF 动作偏移（测试用）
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

        # 方向键增量
        self._step = 0.05
        self._arrow_action = np.zeros(6, dtype=np.float32)

    def get_events(self) -> dict[str, bool]:
        return self._events.copy()

    def get_action(self) -> np.ndarray:
        """返回键盘控制的测试动作（6DOF + gripper）。"""
        action = np.zeros(7, dtype=np.float32)
        action[:6] = self._arrow_action
        return action

    def set_event(self, key: str, value: bool):
        """外部设置事件（如按键监听器回调）。"""
        key_lower = key.lower()
        if key_lower == "s":
            self._events["success"] = value
        elif key_lower == "f":
            self._events["failure"] = value
        elif key_lower == "i":
            self._events["is_intervention"] = value
        elif key_lower == "e":
            self._events["estop"] = value
        elif key_lower == "t":
            self._events["terminate"] = value

    def apply_arrow_action(self, direction: str):
        """应用方向键动作（测试用）。"""
        d = self._step
        if direction == "up":
            self._arrow_action[0] = d
        elif direction == "down":
            self._arrow_action[0] = -d
        elif direction == "left":
            self._arrow_action[1] = -d
        elif direction == "right":
            self._arrow_action[1] = d
        elif direction == "forward":
            self._arrow_action[2] = d
        elif direction == "backward":
            self._arrow_action[2] = -d
        elif direction == "roll_left":
            self._arrow_action[3] = d
        elif direction == "roll_right":
            self._arrow_action[3] = -d
        elif direction == "pitch_up":
            self._arrow_action[4] = d
        elif direction == "pitch_down":
            self._arrow_action[4] = -d
        elif direction == "yaw_left":
            self._arrow_action[5] = -d
        elif direction == "yaw_right":
            self._arrow_action[5] = d
        elif direction == "gripper_open":
            self._arrow_action[:] = 0.0
            self._action[6] = 1.0
        elif direction == "gripper_close":
            self._arrow_action[:] = 0.0
            self._action[6] = -1.0
        elif direction == "release":
            self._arrow_action[:] = 0.0
            self._action[6] = 0.0

    def reset(self):
        for key in self._events:
            self._events[key] = False
        self._arrow_action[:] = 0.0
        self._action[:] = 0.0

    def close(self):
        pass

    @property
    def control_mode(self) -> str:
        return "HUMAN" if self._events.get("is_intervention") else "POLICY"


def make_teleop_device(config: dict) -> TeleopDevice | KeyboardTeleopEmulator | None:
    """
    根据 config 创建遥操作设备。

    Config 格式：
        human_intervention:
            enabled: true
            device: "spacemouse"  # or "keyboard"
            eps: 1e-3
            max_linear: 0.08
            max_angular: 0.5
            transition_freeze_s: 0.06
            transition_ramp_s: 0.20
            filter_tau_s: 0.05

    Returns:
        TeleopDevice 实例，或 None（未启用）
    """
    hi_cfg = config.get("human_intervention", {})
    if not hi_cfg.get("enabled", False):
        return None

    device_type = hi_cfg.get("device", "spacemouse")

    if device_type == "keyboard":
        return KeyboardTeleopEmulator()

    if device_type == "spacemouse":
        from .spacemouse_intervention import SpacemouseIntervention

        intervention = SpacemouseIntervention(
            action_shape=hi_cfg.get("action_shape", 7),
            action_indices=hi_cfg.get("action_indices"),
            eps=hi_cfg.get("eps", 1e-3),
            max_linear=hi_cfg.get("max_linear", 0.08),
            max_angular=hi_cfg.get("max_angular", 0.5),
            transition_freeze_s=hi_cfg.get("transition_freeze_s", 0.06),
            transition_ramp_s=hi_cfg.get("transition_ramp_s", 0.20),
            filter_tau_s=hi_cfg.get("filter_tau_s", 0.05),
        )
        return SpaceMouseTeleopDevice(intervention)

    raise ValueError(f"Unknown teleop device type: {device_type}")
