"""
SpaceMouse Intervention.

将 SpaceMouseExpert 输出映射为环境期望的动作格式：
- 6 维归一化增量作为前 6 维动作
- 左键松开时切换抓手开合
- 右键松开时触发 episode 成功确认
"""

from __future__ import annotations

import multiprocessing
import sys
from pathlib import Path
from typing import Tuple

import numpy as np


# ---------------- SpaceMouse Hardware Abstraction ----------------


def _import_pyspacemouse():
    """从旧部署项目的 franka_env 中导入 pyspacemouse."""
    try:
        from franka_env.spacemouse import pyspacemouse

        return pyspacemouse
    except Exception:
        # 尝试从 old_deploy 路径导入
        candidate_roots = [
            Path("/home/dx/loy/old_deploy/deploy"),
            Path("/home/dx/loy/old_deploy"),
            Path.cwd(),
        ]
        for repo_root in candidate_roots:
            franka_root = repo_root / "franka_env"
            if franka_root.exists() and str(franka_root) not in sys.path:
                sys.path.insert(0, str(franka_root))
                try:
                    from franka_env.spacemouse import pyspacemouse

                    return pyspacemouse
                except Exception:
                    sys.path.remove(str(franka_root))
        raise ImportError(
            "Cannot import pyspacemouse. "
            "Ensure /home/dx/loy/old_deploy/deploy/franka_env is accessible "
            "or install the spacemouse driver."
        )


class SpaceMouseHardware:
    """
    SpaceMouse 硬件接口，读数 100Hz。

    返回的 action 是 6 维归一化增量 (xyz + rpy)，范围约 [-1, 1]。
    buttons 是按键列表，左键 (buttons[0]) 和右键 (buttons[1])。
    """

    def __init__(self):
        self._pyspacemouse = _import_pyspacemouse()
        self._pyspacemouse.open()

        self._manager = multiprocessing.Manager()
        self._latest_data = self._manager.dict()
        self._latest_data["action"] = [0.0] * 6
        self._latest_data["buttons"] = [0, 0, 0, 0]

        self._process = multiprocessing.Process(target=self._read_loop, daemon=True)
        self._process.start()

    def _read_loop(self):
        while True:
            state = self._pyspacemouse.read_all()
            action = [0.0] * 6
            buttons = [0, 0, 0, 0]

            if len(state) >= 1:
                # 主设备 (左半部分 = 位置/旋转)
                action = [
                    -state[0].y,
                    state[0].x,
                    state[0].z,
                    -state[0].roll,
                    -state[0].pitch,
                    -state[0].yaw,
                ]
                buttons = list(state[0].buttons)

            self._latest_data["action"] = action
            self._latest_data["buttons"] = buttons

    def get_action(self) -> Tuple[np.ndarray, list]:
        """Returns (action[6], buttons[4]) from shared memory."""
        return np.array(self._latest_data["action"], dtype=np.float32), list(
            self._latest_data["buttons"]
        )

    def close(self):
        self._process.terminate()
        try:
            self._pyspacemouse.close()
        except Exception:
            pass


# ---------------- Intervention Logic ----------------


class SpacemouseIntervention:
    """
    SpaceMouse 人机干预模块。

    将 SpaceMouseHardware 的输出映射为 env 期望的 7 维动作
    (6 维姿态增量 + 1 维 gripper)。

    控制逻辑（与 old_deploy 保持一致）：
    - SpaceMouse 移动 → 覆盖 policy 动作（平滑过渡）
    - 左键松开 → 切换 gripper（开→关 或 关→开）
    - 右键松开 → 请求 episode 成功确认
    """

    def __init__(
        self,
        action_shape: int = 7,
        action_indices: list[int] | None = None,
        eps: float = 1e-3,
        max_linear: float = 0.08,
        max_angular: float = 0.5,
        transition_freeze_s: float = 0.06,
        transition_ramp_s: float = 0.20,
        filter_tau_s: float = 0.05,
    ):
        """
        Args:
            action_shape: 动作维度，默认 7 (6 DOF + gripper)
            action_indices: 可选，只使用部分动作维度
            eps: SpaceMouse 死区
            max_linear: 最大线速度 (m/s)
            max_angular: 最大角速度 (rad/s)
            transition_freeze_s: 接管瞬间冻结时长
            transition_ramp_s: 平滑接入时长
            filter_tau_s: 低通滤波器时间常数
        """
        self.action_space_shape = action_shape
        self.gripper_enabled = action_shape >= 7

        self._hardware = SpaceMouseHardware()
        self._action_indices = action_indices
        self._eps = eps
        self._max_linear = max_linear
        self._max_angular = max_angular
        self._transition_freeze_s = transition_freeze_s
        self._transition_ramp_s = transition_ramp_s
        self._filter_tau_s = filter_tau_s

        self._left = False
        self._right = False
        self._last_buttons = [False, False]
        self._last_expert_a = np.zeros(action_shape, dtype=np.float32)

        self._success_requested = False

        # 平滑过渡状态
        self._transition_start_time: float | None = None
        self._transition_from_action: np.ndarray | None = None
        self._transition_active = False

        # 低通滤波状态
        self._filtered_action: np.ndarray | None = None
        self._last_filter_time: float | None = None

        # 当前控制模式
        self._control_mode = "POLICY"  # "POLICY" | "HUMAN"

    @property
    def control_mode(self) -> str:
        return self._control_mode

    def action(
        self,
        policy_action: np.ndarray,
        current_gripper_cmd: float = 1.0,
        dt: float = 0.033,
    ) -> Tuple[np.ndarray, bool]:
        """
        核心方法：决定当前发送给机器人的动作。

        如果 SpaceMouse 有非零输入或按键，则返回干预动作；
        否则沿用 policy_action。

        Args:
            policy_action: policy 产生的动作 [7]
            current_gripper_cmd: 当前 gripper 指令（用于判断开合状态）
            dt: 控制周期 (s)

        Returns:
            (new_action[7], intervened: bool)
        """
        import time

        expert_a, buttons = self._hardware.get_action()
        expert_a = np.asarray(expert_a, dtype=np.float32)
        self._left, self._right = (
            (bool(buttons[0]), bool(buttons[1])) if len(buttons) >= 2 else (False, False)
        )
        intervened = False
        now = time.monotonic()

        # --- 1. 检测 SpaceMouse 是否有有效输入 ---
        human_input_magnitude = np.linalg.norm(expert_a[:6])
        if human_input_magnitude > self._eps:
            intervened = True
            if self._control_mode == "POLICY":
                # 进入 HUMAN 模式：开始平滑过渡
                self._control_mode = "HUMAN"
                self._transition_start_time = now
                self._transition_from_action = policy_action.copy()
                self._transition_active = True
                self._filtered_action = policy_action.copy()

        # --- 2. 左键松开 → 切换 gripper ---
        if self.gripper_enabled:
            gripper_action = np.zeros((1,), dtype=np.float32)
            if self._left != self._last_buttons[0] and not self._left:
                gripper_action[0] = -1.0 if current_gripper_cmd > 0.5 else 1.0
                intervened = True
            expert_a = np.concatenate((expert_a, gripper_action), axis=0)

        # --- 3. 右键松开 → 请求成功 ---
        if self._right != self._last_buttons[1] and not self._right:
            self._success_requested = True

        self._last_buttons = [self._left, self._right]

        # --- 4. 如果干预动作有 action_indices，zero out 非索引维度 ---
        if self._action_indices is not None:
            filtered = np.zeros_like(expert_a)
            for idx in self._action_indices:
                if idx < len(filtered):
                    filtered[idx] = expert_a[idx]
            # 保留 gripper 维度
            if len(expert_a) >= 7 and len(filtered) >= 7:
                filtered[6] = expert_a[6]
            expert_a = filtered

        # --- 5. Clip 到 [-1, 1] ---
        expert_a = np.clip(expert_a, -1.0, 1.0)

        # --- 6. 平滑过渡：freeze + ramp ---
        if intervened and self._transition_active and self._transition_from_action is not None:
            t_elapsed = now - self._transition_start_time
            if t_elapsed < self._transition_freeze_s:
                # Freeze 阶段：保持 policy 动作
                blended = self._transition_from_action.copy()
            else:
                # Ramp 阶段：平滑混合
                t_ramp = t_elapsed - self._transition_freeze_s
                # cubic smoothstep: 3t^2 - 2t^3
                blend_t = max(0.0, min(1.0, t_ramp / max(self._transition_ramp_s, 1e-6)))
                smooth = blend_t * blend_t * (3.0 - 2.0 * blend_t)
                blended = (
                    (1.0 - smooth) * self._transition_from_action
                    + smooth * expert_a
                )
            expert_a = blended
        elif intervened and self._control_mode == "HUMAN":
            # 纯 human 控制：应用低通滤波
            if self._filtered_action is None:
                self._filtered_action = expert_a.copy()
            alpha = 1.0 - np.exp(-dt / max(self._filter_tau_s, 1e-6))
            self._filtered_action = alpha * expert_a + (1.0 - alpha) * self._filtered_action
            expert_a = self._filtered_action

        # --- 7. 更新状态 ---
        self._last_expert_a = expert_a.copy()

        # 如果没有干预且刚从 HUMAN 模式返回
        if not intervened and self._control_mode == "HUMAN":
            self._control_mode = "POLICY"
            self._transition_active = False

        # Pad/pad to expected shape
        if len(expert_a) < self.action_space_shape:
            expert_a = np.pad(expert_a, (0, self.action_space_shape - len(expert_a)))

        if intervened:
            return expert_a[: self.action_space_shape], True
        return policy_action[: self.action_space_shape], False

    def consume_success_request(self) -> bool:
        """消费 success 请求（消费后清除标志）。"""
        if self._success_requested:
            self._success_requested = False
            return True
        return False

    def get_button_states(self) -> Tuple[bool, bool]:
        """返回当前左右按键状态。"""
        return self._left, self._right

    def reset(self):
        """重置干预状态（episode 开始时调用）。"""
        self._success_requested = False
        self._control_mode = "POLICY"
        self._transition_active = False
        self._transition_start_time = None
        self._transition_from_action = None
        self._filtered_action = None
        self._last_filter_time = None
        self._last_buttons = [False, False]
        self._last_expert_a = np.zeros(self.action_space_shape, dtype=np.float32)

    def close(self):
        self._hardware.close()
