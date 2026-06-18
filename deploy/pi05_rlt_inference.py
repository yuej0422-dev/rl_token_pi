"""
PI05 RLT Inference Module.

部署推理脚本，支持三相机（与 old_deploy 配置一致）：
- camera_0: L515 (third view) - [960, 540] RGB, no depth
- camera_1: D405 (front) - [640, 480] RGB + depth
- camera_2: D405 (behind) - [640, 480] RGB + depth

支持 SpaceMouse 人机干预：
- SpaceMouse 移动 → 覆盖 policy 动作（平滑 freeze+ramp 过渡）
- 左键松开 → 切换 gripper
- 右键松开 → 标记 episode 成功
- 方向键 + s/f/e 键盘控制（测试模式）
"""

from __future__ import annotations

import argparse
import json
import os
import select
import signal
import sys
import time
from pathlib import Path

import torch
import numpy as np

# Optional: colored output
try:
    from termcolor import cprint
except ImportError:
    cprint = lambda text, color=None, **kwargs: print(text)

# Optional: cv2 for timer window
try:
    import cv2
except ImportError:
    cv2 = None

# Optional: keyboard listener
try:
    import pynput.keyboard as pynput_keyboard
except ImportError:
    pynput_keyboard = None

# Optional: terminal raw input
try:
    import tty
    import termios
except ImportError:
    tty = None
    termios = None


sys.path.insert(0, "/home/dx/loy/old_deploy/deploy")

from policies.pi05_rlt import PI05RLTPolicy


# ---------------- Constants ----------------

CONTROL_MODE_POLICY = "POLICY"
CONTROL_MODE_HUMAN = "HUMAN"

TIMER_WINDOW_NAME = "EPISODE_TIMER"

# Default values matching old_deploy
DEFAULT_EPISODE_TIMEOUT_S = 90.0
DEFAULT_SUCCESS_HOLD_S = 5.0
DEFAULT_RESET_SLEEP_S = 5.0
DEFAULT_EXEC_JOINT_DELTA_LIMIT = 0.5


# ---------------- Keyboard Listener ----------------


class KeyboardListener:
    """非阻塞键盘监听，用于测试模式和紧急停止。"""

    def __init__(self):
        self._events = {
            "success": False,
            "failure": False,
            "estop": False,
            "terminate": False,
        }
        self._arrow_deltas = np.zeros(6, dtype=np.float32)
        self._step = 0.05
        self._running = True

        if pynput_keyboard is not None:
            self._listener = pynput_keyboard.Listener(
                on_press=self._on_press, on_release=self._on_release
            )
            self._listener.start()
        else:
            self._listener = None

    def _on_press(self, key):
        try:
            k = key.char.lower() if hasattr(key, "char") and key.char else key.name.lower()
        except Exception:
            return

        if k == "s":
            self._events["success"] = True
        elif k == "f":
            self._events["failure"] = True
        elif k == "e":
            self._events["estop"] = True
        elif k == "t":
            self._events["terminate"] = True
        elif k == "up":
            self._arrow_deltas[0] = self._step
        elif k == "down":
            self._arrow_deltas[0] = -self._step
        elif k == "left":
            self._arrow_deltas[1] = -self._step
        elif k == "right":
            self._arrow_deltas[1] = self._step
        elif k == "pageup":
            self._arrow_deltas[2] = self._step
        elif k == "pagedown":
            self._arrow_deltas[2] = -self._step

    def _on_release(self, key):
        try:
            k = key.char.lower() if hasattr(key, "char") and key.char else key.name.lower()
        except Exception:
            return

        if k in ("up", "down"):
            self._arrow_deltas[0] = 0.0
        elif k in ("left", "right"):
            self._arrow_deltas[1] = 0.0
        elif k in ("pageup", "pagedown"):
            self._arrow_deltas[2] = 0.0

    def get_events(self) -> dict:
        events = self._events.copy()
        self._events = {k: False for k in self._events}
        return events

    def get_arrow_action(self) -> np.ndarray:
        return self._arrow_deltas.copy()

    def close(self):
        self._running = False
        if self._listener is not None:
            self._listener.stop()


# ---------------- Timer Window (CV2) ----------------


def _draw_timer_window(title, subtitle="", footer="", bg=(200, 200, 200), fg=(0, 0, 0), size=(800, 480)):
    if cv2 is None:
        return

    canvas = np.full((size[1], size[0], 3), bg, dtype=np.uint8)

    scale_title = 2.0
    thick_title = 4
    ts = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, scale_title, thick_title)[0]
    tx = max((size[0] - ts[0]) // 2, 10)
    ty = max(size[1] // 2 - 60, 80)
    cv2.putText(canvas, title, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX,
                scale_title, fg, thick_title, cv2.LINE_AA)

    if subtitle:
        scale_sub = 1.2
        thick_sub = 3
        ss = cv2.getTextSize(subtitle, cv2.FONT_HERSHEY_SIMPLEX, scale_sub, thick_sub)[0]
        sx = max((size[0] - ss[0]) // 2, 10)
        sy = min(ty + 80, size[1] - 100)
        cv2.putText(canvas, subtitle, (sx, sy), cv2.FONT_HERSHEY_SIMPLEX,
                    scale_sub, fg, thick_sub, cv2.LINE_AA)

    if footer:
        scale_ft = 0.9
        thick_ft = 2
        fs = cv2.getTextSize(footer, cv2.FONT_HERSHEY_SIMPLEX, scale_ft, thick_ft)[0]
        fx = max((size[0] - fs[0]) // 2, 10)
        fy = size[1] - 30
        cv2.putText(canvas, footer, (fx, fy), cv2.FONT_HERSHEY_SIMPLEX,
                    scale_ft, fg, thick_ft, cv2.LINE_AA)

    cv2.imshow(TIMER_WINDOW_NAME, canvas)
    key = cv2.waitKey(1) & 0xFF
    if key in (ord("q"), 27):
        raise KeyboardInterrupt


def _show_episode_banner(title, duration_s, subtitle="", footer="", bg=None):
    if bg is None:
        bg = (180, 240, 180) if title == "SUCCESS" else (180, 180, 240)
    end_time = time.monotonic() + duration_s
    while True:
        remain = end_time - time.monotonic()
        if remain <= 0:
            break
        _draw_timer_window(
            title,
            subtitle=f"{subtitle} {remain:.1f}s",
            footer=footer,
            bg=bg,
        )
        time.sleep(0.05)


# ---------------- CLI Argument Parsing ----------------


def parse_args():
    parser = argparse.ArgumentParser(description="PI05 RLT Inference")
    parser.add_argument("--config", type=str, required=True, help="Config JSON path")
    parser.add_argument("--checkpoint", type=str, default=None, help="Checkpoint path")
    parser.add_argument("--device", type=str, default="cuda", help="Device")
    parser.add_argument("--episodes", type=int, default=10, help="Number of episodes")
    parser.add_argument("--sim_mode", action="store_true", help="Run in simulation mode")
    parser.add_argument("--embodiment_config", type=str,
                        default="/home/dx/jy/rl_token_pi/configs/flexiv_rizon4s_embodiment.json",
                        help="Embodiment config path")
    parser.add_argument("--enable_human", action="store_true",
                        help="Enable human intervention (SpaceMouse)")
    parser.add_argument("--teleop_device", type=str, default="keyboard",
                        choices=["spacemouse", "keyboard"],
                        help="Teleop device type (spacemouse or keyboard)")
    parser.add_argument("--episode_timeout", type=float, default=90.0,
                        help="Episode timeout in seconds")
    return parser.parse_args()


def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        return json.load(f)


# ---------------- Policy & Environment Creation ----------------


def create_policy(config: dict, device: torch.device):
    policy = PI05RLTPolicy(config=config["policy"], device=device)

    if config["policy"].get("checkpoint_path"):
        checkpoint_path = config["policy"]["checkpoint_path"]
        if Path(checkpoint_path).exists():
            checkpoint = torch.load(checkpoint_path, map_location=device)
            if "actor_state_dict" in checkpoint:
                policy.load_actor_params(checkpoint["actor_state_dict"])
            print(f"[Inference] Loaded actor from {checkpoint_path}")

    return policy


def create_env(config: dict, sim_mode: bool = True, embodiment_config_path: str | None = None):
    from envs.flexiv_rlt_env import FlexivRLTEnv, FlexivEnvConfig
    from envs.safety_wrapper import SafetyWrapper, SafetyConfig

    env_cfg = FlexivEnvConfig(
        robot_sn=config["env"]["robot_sn"],
        control_hz=config["env"]["control_hz"],
        sim_mode=sim_mode,
        embodiment_config_path=embodiment_config_path if not sim_mode else None,
    )

    safety_cfg = SafetyConfig(
        enabled=config["safety"]["enabled"],
        max_delta_xyz=config["action"]["max_delta_xyz"],
        max_delta_rot=config["action"]["max_delta_rot"],
        max_gripper_delta=config["action"]["max_gripper_delta"],
        workspace_limits=config["safety"].get("workspace_limits"),
    )

    env = FlexivRLTEnv(
        config=env_cfg,
        safety_wrapper=SafetyWrapper(safety_cfg),
    )

    return env


def create_teleop_device(config: dict, device_type: str | None = None, enable_human: bool = False):
    """根据 config 和命令行参数创建 teleop device。"""
    if device_type is None:
        device_type = config.get("human_intervention", {}).get("device", "keyboard")

    if not enable_human:
        enable_human = config.get("human_intervention", {}).get("enabled", False)

    if not enable_human:
        return None

    if device_type == "keyboard":
        return KeyboardTeleopEmulator()

    if device_type == "spacemouse":
        from envs.teleop_device import make_teleop_device
        return make_teleop_device(config)

    raise ValueError(f"Unknown device type: {device_type}")


# Import keyboard emulator from reward_labeler
from envs.reward_labeler import KeyboardTeleopEmulator


# ---------------- Episode Run with Human Intervention ----------------


def run_episode(
    policy: PI05RLTPolicy,
    env,
    teleop_device,
    keyboard_listener: KeyboardListener | None,
    hi_config: dict | None,
    deterministic: bool = True,
    language_instruction: str = "",
    episode_idx: int = 0,
):
    """
    运行一个 episode，支持 human intervention。

    控制逻辑：
    1. 策略正常推理，偶尔从 SpaceMouse 接收干预动作
    2. SpaceMouse 有输入时接管（平滑 freeze+ramp 过渡）
    3. 左键松开切换 gripper
    4. 右键松开 / 键盘 s 标记成功
    5. 键盘 f 标记失败
    6. 键盘 e 触发紧急停止
    7. 超时后自动结束
    8. Joint delta > limit 时danger move → 强制停止
    """
    obs, info = env.reset()
    done = False
    episode_reward = 0.0
    episode_steps = 0
    episode_start_time = time.monotonic()

    obs["task"] = [language_instruction] if language_instruction else [""]

    # 获取当前关节位置（用于 danger move 检测）
    current_joint = info.get("joint_positions", np.zeros(7))
    current_gripper_cmd = info.get("gripper_position", 1.0)

    # HI 配置
    timeout_s = (hi_config or {}).get("episode_timeout_s", DEFAULT_EPISODE_TIMEOUT_S) if hi_config else DEFAULT_EPISODE_TIMEOUT_S
    exec_delta_limit = (hi_config or {}).get("exec_joint_delta_limit", DEFAULT_EXEC_JOINT_DELTA_LIMIT) if hi_config else DEFAULT_EXEC_JOINT_DELTA_LIMIT

    # 状态追踪
    success_requested = False
    failed = False
    timed_out = False
    e_stopped = False
    danger_move = False
    control_mode = CONTROL_MODE_POLICY
    last_action = np.zeros(7, dtype=np.float32)

    # SpaceMouse / teleop device 重置
    if teleop_device is not None:
        teleop_device.reset()

    # 控制频率
    control_hz = config.get("env", {}).get("control_hz", 10)
    dt = 1.0 / control_hz

    # CV2 窗口初始化
    if cv2 is not None and teleop_device is not None:
        cv2.namedWindow(TIMER_WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(TIMER_WINDOW_NAME, 800, 480)

    while not done and episode_steps < 1000:
        loop_start = time.monotonic()

        # --- 1. 检查超时 ---
        elapsed = time.monotonic() - episode_start_time
        if elapsed > timeout_s:
            timed_out = True
            cprint(f"[Episode {episode_idx}] Timeout after {elapsed:.1f}s", "yellow")
            break

        # --- 2. 策略推理 ---
        action_chunk = policy.act(obs, deterministic=deterministic)
        policy_action = action_chunk[0, 0].cpu().numpy().astype(np.float32)

        # --- 3. Human intervention ---
        intervened = False
        if teleop_device is not None:
            teleop_device_action = teleop_device.get_action()
            if hasattr(teleop_device, "control_mode"):
                control_mode = teleop_device.control_mode
            if hasattr(teleop_device, "_intervention"):
                intervention_action, intervened = teleop_device._intervention.action(
                    policy_action, current_gripper_cmd=current_gripper_cmd, dt=dt
                )
            else:
                # Keyboard emulator
                kb_action = keyboard_listener.get_arrow_action() if keyboard_listener else np.zeros(6)
                kb_events = keyboard_listener.get_events() if keyboard_listener else {}

                if np.linalg.norm(kb_action) > 1e-3:
                    intervened = True
                    intervention_action = np.zeros(7, dtype=np.float32)
                    intervention_action[:6] = kb_action
                    control_mode = CONTROL_MODE_HUMAN

                if kb_events.get("success"):
                    success_requested = True
                if kb_events.get("failure"):
                    failed = True
                if kb_events.get("estop"):
                    e_stopped = True
                    env.safety_wrapper.trigger_estop()
                    break

                if not intervened:
                    control_mode = CONTROL_MODE_POLICY
                    intervention_action = policy_action
        else:
            intervention_action = policy_action

        # --- 4. 使用最终动作 ---
        final_action = intervention_action if intervened else policy_action

        # --- 5. Safety clip ---
        safety_ok = True
        if env.safety_wrapper is not None:
            clipped = env.safety_wrapper.clip(final_action)
            safety_ok = env.safety_wrapper.check(clipped, current_pose=info.get("tcp_pose"))

        if not safety_ok:
            cprint(f"[Episode {episode_idx}] Safety check failed, stopping", "red")
            break

        # --- 6. Danger move 检测 ---
        if exec_delta_limit > 0 and len(current_joint) >= 7:
            joint_delta = np.abs(final_action[:7] if len(final_action) >= 7 else final_action)
            if np.max(joint_delta) > exec_delta_limit:
                cprint(f"[Episode {episode_idx}] Danger move detected: "
                       f"delta={joint_delta.max():.3f} > limit={exec_delta_limit}", "red")
                danger_move = True
                break

        # --- 7. 执行一步 ---
        next_obs, reward, terminated, truncated, info = env.step(final_action)
        next_obs["task"] = obs.get("task", [""])

        # 更新当前状态
        current_joint = info.get("joint_positions", current_joint)
        current_gripper_cmd = info.get("gripper_position", current_gripper_cmd)
        last_action = final_action.copy()

        episode_reward += reward
        episode_steps += 1
        done = terminated or truncated

        # --- 8. 检查 keyboard 事件 ---
        if keyboard_listener is not None:
            kb_events = keyboard_listener.get_events()
            if kb_events.get("success"):
                success_requested = True
            if kb_events.get("failure"):
                failed = True
            if kb_events.get("estop"):
                e_stopped = True
                env.safety_wrapper.trigger_estop()
                break
            if kb_events.get("terminate"):
                break

        # --- 9. 检查 teleop_device 事件 ---
        if teleop_device is not None and hasattr(teleop_device, "get_events"):
            teleop_events = teleop_device.get_events()
            if teleop_events.get("success"):
                success_requested = True
            if teleop_events.get("failure"):
                failed = True
            if teleop_events.get("estop"):
                e_stopped = True
                env.safety_wrapper.trigger_estop()
                break

        obs = next_obs

        # --- 10. 更新 CV2 timer 窗口 ---
        if cv2 is not None and teleop_device is not None:
            elapsed = time.monotonic() - episode_start_time
            remaining = max(0, timeout_s - elapsed)
            mode_str = f"[{control_mode}]" if intervened else "[POLICY]"
            footer = f"{mode_str} steps={episode_steps} ctrl_hz={control_hz}"
            try:
                _draw_timer_window(
                    title=f"Episode {episode_idx + 1}",
                    subtitle=f"Time: {elapsed:.1f}s / {timeout_s:.0f}s | Remaining: {remaining:.1f}s",
                    footer=footer,
                    bg=(220, 240, 220) if control_mode == CONTROL_MODE_HUMAN else (240, 240, 220),
                )
            except KeyboardInterrupt:
                break

        # 控制频率
        elapsed_loop = time.monotonic() - loop_start
        sleep_time = dt - elapsed_loop
        if sleep_time > 0:
            time.sleep(sleep_time)

    # --- 10. 处理 episode 结束 ---
    elapsed = time.monotonic() - episode_start_time

    # 关闭 CV2 窗口
    if cv2 is not None:
        try:
            cv2.destroyWindow(TIMER_WINDOW_NAME)
        except Exception:
            pass

    # 判断成功/失败
    is_success = success_requested or info.get("success", False)
    is_failure = failed or danger_move or e_stopped or info.get("failure", False)

    if success_requested and not is_failure:
        cprint(f"[Episode {episode_idx}] SUCCESS requested — holding pose for {DEFAULT_SUCCESS_HOLD_S}s", "green")
        try:
            _show_episode_banner(
                "SUCCESS",
                DEFAULT_SUCCESS_HOLD_S,
                subtitle=f"Episode {episode_idx + 1}, reward={episode_reward:.2f}, steps={episode_steps}",
                footer="Restarting...",
            )
        except KeyboardInterrupt:
            pass

    return {
        "episode_reward": episode_reward,
        "episode_steps": episode_steps,
        "elapsed_time": elapsed,
        "success": is_success,
        "failure": is_failure,
        "timed_out": timed_out,
        "danger_move": danger_move,
        "e_stopped": e_stopped,
        "control_mode": control_mode,
        "success_requested": success_requested,
    }


# ---------------- Main Loop ----------------

config: dict = {}


def main():
    global config

    args = parse_args()
    config = load_config(args.config)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[Inference] Device: {device}")

    print("[Inference] Creating policy...")
    policy = create_policy(config, device)
    policy.eval()

    print("[Inference] Creating environment...")
    sim_mode = args.sim_mode or config["env"].get("sim_mode", True)
    env = create_env(config, sim_mode=sim_mode, embodiment_config_path=args.embodiment_config)

    print(f"[Inference] Mode: {'Simulation' if sim_mode else 'Real Robot'}")

    # Human intervention device
    teleop_device = create_teleop_device(config, device_type=args.teleop_device, enable_human=args.enable_human)
    keyboard_listener = None
    if teleop_device is not None:
        if args.teleop_device == "keyboard":
            keyboard_listener = KeyboardListener()
        print(f"[Inference] Human intervention enabled (device={args.teleop_device})")
    else:
        print("[Inference] Human intervention disabled — running in pure policy mode")

    language_instruction = config["env"].get("language_instruction", "")
    print(f"[Inference] Language: {language_instruction}")

    episode_timeout = args.episode_timeout or config.get("human_intervention", {}).get("episode_timeout_s", DEFAULT_EPISODE_TIMEOUT_S)
    hi_config = config.get("human_intervention", {})

    print(f"[Inference] Running {args.episodes} episodes (timeout={episode_timeout}s)...")

    results = []
    for ep in range(args.episodes):
        result = run_episode(
            policy=policy,
            env=env,
            teleop_device=teleop_device,
            keyboard_listener=keyboard_listener,
            hi_config=hi_config,
            deterministic=True,
            language_instruction=language_instruction,
            episode_idx=ep,
        )
        results.append(result)

        outcome = "SUCCESS" if result["success"] else ("FAILURE" if result["failure"] else "TIMEOUT")
        print(f"[Episode {ep+1}/{args.episodes}] "
              f"{outcome} | reward={result['episode_reward']:.2f} "
              f"steps={result['episode_steps']} time={result['elapsed_time']:.1f}s "
              f"mode={result['control_mode']}")

        # episode 之间短暂等待（真实机器人需要复位）
        if ep < args.episodes - 1 and not result["e_stopped"]:
            time.sleep(DEFAULT_RESET_SLEEP_S)

    success_rate = sum(r["success"] for r in results) / len(results)
    mean_reward = np.mean([r["episode_reward"] for r in results])
    mean_steps = np.mean([r["episode_steps"] for r in results])
    mean_time = np.mean([r["elapsed_time"] for r in results])
    n_success = sum(r["success"] for r in results)
    n_failure = sum(r["failure"] for r in results)
    n_timeout = sum(r["timed_out"] for r in results)

    print("\n=== Summary ===")
    print(f"Success: {n_success}/{args.episodes} ({success_rate:.1%})")
    print(f"Failure: {n_failure}/{args.episodes}")
    print(f"Timeout: {n_timeout}/{args.episodes}")
    print(f"Mean reward: {mean_reward:.2f}")
    print(f"Mean steps: {mean_steps:.1f}")
    print(f"Mean time: {mean_time:.1f}s")

    # Cleanup
    if keyboard_listener is not None:
        keyboard_listener.close()
    if teleop_device is not None:
        teleop_device.close()
    env.close()


if __name__ == "__main__":
    main()
