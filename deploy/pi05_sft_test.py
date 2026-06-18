"""
PI05 SFT Checkpoint Inference Test.

使用 train 出来的 step-50 checkpoint 做推理测试。
支持 simulation 模式（用随机图像）和 real-robot 模式（三相机实时采集）。

Usage:
    # Simulation mode (no robot needed):
    python deploy/pi05_sft_test.py --checkpoint outputs/pi05_sft/checkpoints/000050/pretrained_model \
        --embodiment_config config/flexiv_rizon4s_embodiment.json --sim_mode

    # Real robot mode:
    python deploy/pi05_sft_test.py --checkpoint outputs/pi05_sft/checkpoints/000050/pretrained_model \
        --embodiment_config config/flexiv_rizon4s_embodiment.json --episodes 10
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import signal
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

# ── Add lerobot to path ──────────────────────────────────────────────────────
sys.path.insert(0, "/home/dx/loy/old_deploy/deploy/deploy_pi05/official_lerobot_code/src")

from lerobot.policies.pi05 import PI05Policy
from lerobot.policies.factory import make_pre_post_processors
from lerobot.configs.policies import PreTrainedConfig

# ── Optional deps ─────────────────────────────────────────────────────────────
try:
    from termcolor import cprint
except ImportError:
    cprint = lambda text, color=None, **kwargs: print(text)

try:
    import cv2
except ImportError:
    cv2 = None

try:
    from utils.json_loader import EmbodimentLoader
    from env.embodiments.rm75_6fl import FlexivRealEnv
    HAS_ROBOT_DEPS = True
except ImportError:
    HAS_ROBOT_DEPS = False


# ── Constants ─────────────────────────────────────────────────────────────────
CAMERA_KEYS = ["observation.images.cam_0", "observation.images.cam_1", "observation.images.cam_2"]
IM_SIZE = {"observation.images.cam_0": (256, 256), "observation.images.cam_1": (128, 128), "observation.images.cam_2": (128, 128)}
TOKENIZER_PATH = "/home/dx/loy/ckpt/paligemma-3b-pt-224"
STATE_DIM = 8
ACTION_DIM = 8
CHUNK_SIZE = 50


# ── Model loading ─────────────────────────────────────────────────────────────

def load_model(checkpoint_dir: str, device: str = "cuda") -> tuple[PI05Policy, object, object]:
    """Load PI05Policy from a lerobot checkpoint directory."""
    print(f"[Load] Checkpoint: {checkpoint_dir}")
    print(f"[Load] Device: {device}")

    # Load policy
    policy = PI05Policy.from_pretrained(checkpoint_dir, local_files_only=True)
    policy.to(device)
    policy.requires_grad_(False)
    policy.eval()
    print("[Load] Policy loaded successfully")

    # Load pre/post processors
    config = PreTrainedConfig.from_pretrained(checkpoint_dir, local_files_only=True)
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=config,
        pretrained_path=checkpoint_dir,
        preprocessor_overrides={"tokenizer_processor": {"tokenizer_name": TOKENIZER_PATH}},
    )
    print("[Load] Pre/post processors ready")

    # Check dtype
    sample_param = next(policy.parameters())
    print(f"[Load] Model dtype: {sample_param.dtype}, device: {sample_param.device}")

    return policy, preprocessor, postprocessor


# ── Observation building ──────────────────────────────────────────────────────

def build_obs_from_cameras(
    camera_map: dict,
    state: np.ndarray,
    task: str = "",
    device: str = "cuda",
) -> dict[str, torch.Tensor]:
    """Build a single-step observation dict from live cameras."""
    obs = {}
    for key in CAMERA_KEYS:
        suffix = key.split(".")[-1]
        cam = camera_map[suffix]
        frame = cam.get_next_frame()[0]          # BGR, HWC
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        h, w = frame.shape[:2]
        # Crop top 1/16 for cam_0 (like deploy script)
        if suffix == "cam_0":
            crop_h = int(h / 16)
            if crop_h > 0:
                frame = frame[crop_h:, :, :]

        # Resize to expected size
        target_h, target_w = IM_SIZE[key]
        if frame.shape[:2] != (target_h, target_w):
            frame = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)

        # HWC -> CHW, [0, 255] -> [0, 1]
        obs[key] = (
            torch.from_numpy(frame.transpose(2, 0, 1))
            .unsqueeze(0)
            .float()
            .to(device)
            / 255.0
        )

    # State
    if len(state) < STATE_DIM:
        state = np.pad(state, (0, STATE_DIM - len(state)))
    elif len(state) > STATE_DIM:
        state = state[:STATE_DIM]

    obs["observation.state"] = torch.as_tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
    obs["task"] = [task]

    return obs


def build_sim_obs(state: np.ndarray, step: int, device: str = "cuda") -> dict[str, torch.Tensor]:
    """Build a simulated observation with random images (for testing without cameras)."""
    np.random.seed(step)
    obs = {}
    for key in CAMERA_KEYS:
        h, w = IM_SIZE[key]
        img = np.random.randint(0, 256, (h, w, 3), dtype=np.uint8)
        # Add some time-varying pattern so consecutive inferences differ
        t = step * 0.1
        img = (img.astype(np.float32) + np.sin(t) * 30).clip(0, 255).astype(np.uint8)

        obs[key] = (
            torch.from_numpy(img.transpose(2, 0, 1))
            .unsqueeze(0)
            .float()
            .to(device)
            / 255.0
        )

    if len(state) < STATE_DIM:
        state = np.pad(state, (0, STATE_DIM - len(state)))
    elif len(state) > STATE_DIM:
        state = state[:STATE_DIM]

    obs["observation.state"] = torch.as_tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
    obs["task"] = ["cable insertion"]

    return obs


# ── Inference ──────────────────────────────────────────────────────────────────

def single_inference(
    policy: PI05Policy,
    preprocessor: object,
    postprocessor: object,
    obs: dict[str, torch.Tensor],
) -> np.ndarray:
    """
    Run one policy inference step.

    Returns:
        action_chunk: np.ndarray of shape (chunk_size, action_dim)
    """
    # Preprocess: obs dict -> batch dict (with tokenized language, device placement, etc.)
    batch = preprocessor(obs)

    # Inference: model returns raw action predictions
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        action_tensor = policy.predict_action_chunk(batch)  # (B=1, chunk_size, action_dim)

    # Postprocess: denormalize actions
    # postprocessor returns a tensor of shape (B, chunk_size, action_dim)
    processed = postprocessor(action_tensor)
    if isinstance(processed, dict):
        processed = processed["action"]
    # Ensure 2D: (chunk_size, action_dim)
    if processed.dim() == 3:
        processed = processed.squeeze(0)          # (chunk_size, action_dim)
    elif processed.dim() == 2:
        pass
    elif processed.dim() == 4:
        processed = processed.squeeze(0).squeeze(-1)

    return processed.cpu().numpy()


# ── Simulation mode ────────────────────────────────────────────────────────────

def run_sim_inference(
    policy: PI05Policy,
    preprocessor: object,
    postprocessor: object,
    num_episodes: int = 5,
    steps_per_episode: int = 100,
    device: str = "cuda",
):
    """Run inference in simulation mode with random images."""
    cprint("\n=== Simulation Mode ===", "cyan")
    cprint(f"Episodes: {num_episodes}  |  Steps per episode: {steps_per_episode}", "cyan")
    cprint(f"Chunk size: {CHUNK_SIZE}  |  Action dim: {ACTION_DIM}", "cyan")

    state = np.zeros(STATE_DIM, dtype=np.float32)
    state[6] = 1.0   # gripper open

    warmup_steps = 3
    cprint("[Sim] Warming up (3 inference passes)...", "yellow")
    for w in range(warmup_steps):
        obs = build_sim_obs(state, w, device)
        _ = single_inference(policy, preprocessor, postprocessor, obs)
    cprint("[Sim] Warmup done", "green")

    total_time = 0.0
    total_steps = 0

    for ep in range(num_episodes):
        cprint(f"\n--- Episode {ep + 1}/{num_episodes} ---", "blue")
        state = np.zeros(STATE_DIM, dtype=np.float32)
        state[6] = 1.0

        ep_start = time.monotonic()
        ep_times = []

        for step in range(steps_per_episode):
            step_start = time.monotonic()

            obs = build_sim_obs(state, ep * 1000 + step, device)
            action_chunk = single_inference(policy, preprocessor, postprocessor, obs)

            step_time = time.monotonic() - step_start
            ep_times.append(step_time)

            # Use first action in chunk
            action = action_chunk[0]

            # Advance state (simple simulation)
            state[:6] += action[:6] * 0.01
            state[:6] = np.clip(state[:6], -2.0, 2.0)
            # Toggle gripper
            if step % 20 == 0 and step > 0:
                state[6] = 1.0 - state[6]

            fps = 1.0 / step_time if step_time > 0 else 0
            if step % 10 == 0:
                cprint(
                    f"  step {step:3d} | action=[{action[0]:+.3f}, {action[1]:+.3f}, "
                    f"{action[2]:+.3f}, {action[3]:+.3f}, {action[4]:+.3f}, "
                    f"{action[5]:+.3f}, g={action[6]:.1f}] "
                    f"| fps={fps:.1f}",
                    "white",
                )

        ep_time = time.monotonic() - ep_start
        mean_fps = steps_per_episode / ep_time
        cprint(
            f"Episode {ep + 1} done: {steps_per_episode} steps in {ep_time:.2f}s "
            f"(mean fps={mean_fps:.1f})",
            "green",
        )
        total_time += ep_time
        total_steps += steps_per_episode

    cprint(
        f"\n=== Simulation Complete ===\n"
        f"Total: {total_steps} steps in {total_time:.2f}s "
        f"(overall fps={total_steps / total_time:.1f})",
        "cyan",
    )


# ── Real robot mode ────────────────────────────────────────────────────────────

def run_robot_inference(
    policy: PI05Policy,
    preprocessor: object,
    postprocessor: object,
    config_path: str,
    num_episodes: int = 10,
    episode_timeout: float = 90.0,
    device: str = "cuda",
):
    """Run inference on real robot with live camera feeds."""
    if not HAS_ROBOT_DEPS:
        cprint("Robot dependencies not available. Install them or use --sim_mode.", "red")
        sys.exit(1)

    cprint("\n=== Real Robot Mode ===", "cyan")

    # Load embodiment config
    loader = EmbodimentLoader(False)
    flag, embodiment_cfg = loader.validate_embodiment(config_path)
    if not flag:
        cprint(f"Invalid embodiment config: {config_path}", "red")
        sys.exit(1)

    control_hz = embodiment_cfg.get("control_frequency", 10)
    dt = 1.0 / control_hz
    task = embodiment_cfg.get("language_instruction", "cable insertion")

    cprint(f"Control Hz: {control_hz}  |  Episode timeout: {episode_timeout}s", "cyan")
    cprint(f"Task: {task}", "cyan")

    # Init robot env
    cprint("[Robot] Connecting to robot...", "yellow")
    env = FlexivRealEnv(config=embodiment_cfg)
    cprint("[Robot] Robot connected", "green")

    # Init cameras
    from env.observer.cam_wrapper import RSCameraWrapper

    camera_map = {}
    for cam_cfg in embodiment_cfg.get("camera_setup", {}).values():
        cam = RSCameraWrapper(
            sn=cam_cfg["sn"],
            resolution=cam_cfg.get("resolution", [640, 480]),
            fps=cam_cfg.get("fps", 30),
        )
        camera_map[cam_cfg["name"]] = cam
        cprint(f"[Camera] {cam_cfg['name']}: {cam_cfg['sn']}", "yellow")

    # Warmup
    cprint("[Robot] Warming up model...", "yellow")
    dummy_obs = {}
    for key in CAMERA_KEYS:
        suffix = key.split(".")[-1]
        h, w = IM_SIZE[key]
        dummy_obs[key] = torch.zeros(1, 3, h, w, dtype=torch.float32, device=device)
    dummy_obs["observation.state"] = torch.zeros(1, STATE_DIM, dtype=torch.float32, device=device)
    dummy_obs["task"] = ["warmup"]
    for _ in range(3):
        _ = single_inference(policy, preprocessor, postprocessor, dummy_obs)
    cprint("[Robot] Warmup done", "green")

    # Catch Ctrl+C for clean exit
    running = [True]

    def signal_handler(sig, frame):
        cprint("\n[Signal] Caught Ctrl+C, stopping...", "yellow")
        running[0] = False

    signal.signal(signal.SIGINT, signal_handler)

    success_count = 0
    failure_count = 0

    for ep in range(num_episodes):
        if not running[0]:
            break

        cprint(f"\n--- Episode {ep + 1}/{num_episodes} ---", "blue")
        obs_dict, info = env.reset()
        state = info.get("joint_positions", np.zeros(STATE_DIM))

        ep_start = time.monotonic()
        episode_done = False
        step = 0

        while not episode_done and step < 1000 and running[0]:
            loop_start = time.monotonic()

            # Build observation from cameras
            obs = build_obs_from_cameras(camera_map, state, task, device)

            # Inference
            action_chunk = single_inference(policy, preprocessor, postprocessor, obs)
            action = action_chunk[0]   # take first step of chunk

            # Execute
            next_obs, reward, terminated, truncated, info = env.step(action)
            state = info.get("joint_positions", state)
            step += 1
            episode_done = terminated or truncated

            elapsed = time.monotonic() - ep_start
            if elapsed > episode_timeout:
                cprint(f"[Episode {ep + 1}] Timeout", "yellow")
                break

            # Show every 10 steps
            if step % 10 == 0:
                gripper = action[6] if len(action) > 6 else 0
                cprint(
                    f"  step {step:3d} | elapsed {elapsed:.1f}s "
                    f"| action=[{action[0]:+.2f}, {action[1]:+.2f}, "
                    f"{action[2]:+.2f}] g={gripper:.2f}",
                    "white",
                )

            # Respect control frequency
            loop_time = time.monotonic() - loop_start
            sleep_time = dt - loop_time
            if sleep_time > 0:
                time.sleep(sleep_time)

        elapsed = time.monotonic() - ep_start
        is_success = info.get("success", False)
        is_failure = info.get("failure", False)

        if is_success:
            success_count += 1
            cprint(
                f"Episode {ep + 1}: SUCCESS ({elapsed:.1f}s, {step} steps)",
                "green",
            )
        elif is_failure:
            failure_count += 1
            cprint(
                f"Episode {ep + 1}: FAILURE ({elapsed:.1f}s, {step} steps)",
                "red",
            )
        else:
            cprint(
                f"Episode {ep + 1}: TIMEOUT ({elapsed:.1f}s, {step} steps)",
                "yellow",
            )

        if ep < num_episodes - 1:
            time.sleep(3.0)

    # Summary
    cprint(
        f"\n=== Summary ===\n"
        f"Success: {success_count}/{num_episodes}\n"
        f"Failure: {failure_count}/{num_episodes}",
        "cyan",
    )

    # Cleanup
    env.close()
    for cam in camera_map.values():
        cam.stop()


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="PI05 SFT Checkpoint Inference Test")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="/home/dx/jy/rl_token_pi/outputs/pi05_sft/checkpoints/000050/pretrained_model",
        help="Path to checkpoint pretrained_model directory",
    )
    parser.add_argument(
        "--embodiment_config",
        type=str,
        default="/home/dx/jy/rl_token_pi/configs/flexiv_rizon4s_embodiment.json",
        help="Embodiment config JSON path",
    )
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--sim_mode", action="store_true", help="Run in simulation mode")
    parser.add_argument("--episodes", type=int, default=5, help="Number of episodes")
    parser.add_argument("--steps", type=int, default=100, help="Steps per episode")
    parser.add_argument("--episode_timeout", type=float, default=90.0)
    return parser.parse_args()


def main():
    args = parse_args()

    if not torch.cuda.is_available():
        cprint("CUDA not available. Please run with GPU.", "red")
        sys.exit(1)

    device = args.device
    ckpt_dir = Path(args.checkpoint)

    if not ckpt_dir.exists():
        cprint(f"Checkpoint not found: {ckpt_dir}", "red")
        sys.exit(1)

    # Load model
    policy, preprocessor, postprocessor = load_model(str(ckpt_dir), device)

    if args.sim_mode:
        run_sim_inference(
            policy, preprocessor, postprocessor,
            num_episodes=args.episodes,
            steps_per_episode=args.steps,
            device=device,
        )
    else:
        run_robot_inference(
            policy, preprocessor, postprocessor,
            config_path=args.embodiment_config,
            num_episodes=args.episodes,
            episode_timeout=args.episode_timeout,
            device=device,
        )


if __name__ == "__main__":
    main()
