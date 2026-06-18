#!/usr/bin/env python3
"""
PI05 SFT Deployment — PI05 policy frontend with a ConRFT-style Flexiv TCP backend.

Policy/control contract:
  - Policy output is delta-TCP (8D): [dx, dy, dz, drx, dry, drz, gripper, padding] (m, rad, binary).
  - We threshold gripper, zero task rotation, then feed [delta_tcp(6), gripper] into a
    ConRFT-style TCP target bridge.
  - The bridge maintains virtual_tcp_pose / safety_barrier_pose and runs a 100 Hz
    background IK loop that calls set_joint_target_positions, matching ConRFT FlexivEnv.
  - Reset goes directly to the configured TCP RESET_POSE, then starts the same background
    impedance control loop.

SpaceMouse intervention:
  - expert_a replaces the policy action with the same ConRFT 7D action format.
  - Edge-triggered left button = gripper toggle, right button = success (episode done).

PI05 deploy does not call `env.reset()`; reset goes directly to RESET_POSE by TCP IK.

Usage:
    python deploy/pi05_sft_deploy.py \
        --checkpoint outputs/pi05_sft/checkpoints/003000/pretrained_model \
        --config config/flexiv_rizon4s_embodiment.json \
        --fusion_type TE
"""

from __future__ import annotations

import argparse
import atexit
import dataclasses
import json
import os
import pickle
import queue
import select
import shutil
import signal
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from multiprocessing import Event, Process, Value
from pathlib import Path
from threading import Lock, Thread
from typing import List

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from termcolor import cprint
from torch import Tensor

# ── LeRobot (PI05) ──────────────────────────────────────────────────────────
sys.path.insert(
    0,
    "/home/dx/loy/old_deploy/deploy/deploy_pi05/official_lerobot_code/src",
)
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.pi05 import PI05Policy

# ── serl_robot_infra (SpaceMouse expert) ────────────────────────────────────
sys.path.insert(0, "/home/dx/jy/conrft/serl_robot_infra")
sys.path.insert(0, "/home/dx/jy/flexiv_interface/src")

# ── Local loy deploy modules ────────────────────────────────────────────────
sys.path.insert(0, "/home/dx/loy/old_deploy/deploy")
from env.embodiments.rm75_6fl import FlexivRealEnv  # noqa: E402
from env.observer.cam_wrapper import RSCameraWrapper  # noqa: E402
from flexiv_interface.common.utils import safety_barrier  # noqa: E402
from flexiv_interface.IK.pink_ik import PinkIKSolver  # noqa: E402
from utils.json_loader import EmbodimentLoader  # noqa: E402
from utils.shm.shm_wrapper import SharedMemoryWrapper  # noqa: E402

# Action fusion (TE / STE / RAE / RTC / NO / CHUNK)
from deploy.Action_fusion import (  # noqa: E402
    ChunkStrategy,
    NoStrategy,
    RAEStrategy,
    RTCStrategy,
    STEstrategy,
    TEStrategy,
)

try:
    from pynput import keyboard as pynput_keyboard
except Exception:
    pynput_keyboard = None

try:
    import termios
    import tty
except Exception:
    termios = None
    tty = None


# =============================================================================
# Constants
# =============================================================================
CAMERA_KEYS = ["observation.images.cam_0", "observation.images.cam_1", "observation.images.cam_2"]
IM_SIZE = {
    "observation.images.cam_0": (256, 256),
    "observation.images.cam_1": (128, 128),
    "observation.images.cam_2": (128, 128),
}
TOKENIZER_PATH = "/home/dx/jy/rl_token_pi/ckpt/william-yue_pi05_base"
STOP_SIGNAL = "STOP"
TIMER_WINDOW_NAME = "PI05_DEPLOY_TIMER"
URDF_PATH = "/home/dx/jy/conrft/flexiv_env/resources/flexiv_Rizon4s_kinematics.urdf"
MESH_DIR = "/home/dx/jy/conrft/flexiv_env/resources"

# Robot SN
FLEXIV_ROBOT_SN = "Rizon4s-063274"

# Workspace / reset pose, aligned with conrft_sim/examples/experiments/flexiv_assembly/config.py.
TARGET_POSE = np.array([0.60539, 0.3526, 0.28206, -np.pi, 0, np.pi], dtype=np.float64)
GRASP_POSE = np.array([0.60539, 0.3526, 0.28206, -np.pi, 0, np.pi], dtype=np.float64)
RESET_POSE = TARGET_POSE + np.array([-0.13, 0.16, 0.0, 0.0, 0.05, 0.0], dtype=np.float64)
# Workspace box for the *TCP* path. Position is clipped to this box;
# orientation is clipped in the target-aligned Euler domain (conrft semantics).
ABS_POSE_LIMIT_LOW = TARGET_POSE - np.array([0.23, -0.05, 0.08, 0.02, 0.02, 0.2], dtype=np.float64)
ABS_POSE_LIMIT_HIGH = TARGET_POSE + np.array([0.0, 0.23, 0.0, 0.02, 0.02, 0.2], dtype=np.float64)
# How far the live TCP is allowed to drift from TARGET before we stop
# trusting clip_safety_box (and refuse to clip a wildly off-distribution pose).
_SAFETY_BOX_POS_THRESHOLD = 0.3
_SAFETY_BOX_ANGLE_THRESHOLD = 1.0

# Gripper thresholding on action[6] (binary 0/1)
GRIPPER_OPEN_ACTION_THRESHOLD = 0.8
GRIPPER_CLOSE_ACTION_THRESHOLD = 0.2

# Control modes
CONTROL_MODE_POLICY = "POLICY"
CONTROL_MODE_HUMAN = "HUMAN"
CONTROL_MODE_POLICY_RESYNC = "POLICY_RESYNC"

# ── Runtime tunables (mirror loy defaults) ──────────────────────────────────
DEFAULT_EPISODE_TIMEOUT_S = 90.0
DEFAULT_MAX_EPISODE_STEPS = 300
DEFAULT_RESET_SLEEP_S = 5.0
DEFAULT_RESET_SETTLE_S = 6.0
DEFAULT_SUCCESS_HOLD_S = 5.0
DEFAULT_STATUS_PRINT_PERIOD_S = 1.0
DEFAULT_INFERENCE_BOOT_WAIT_S = 2.0
DEFAULT_MODEL_PREPARE_POLL_S = 1.0

DEFAULT_HUMAN_EPS = 1e-3
DEFAULT_HUMAN_MAX_LINEAR = 0.08
DEFAULT_HUMAN_MAX_ANGULAR = 0.0
DEFAULT_HUMAN_SINGLE_AXIS = True
DEFAULT_HUMAN_DT_MAX_S = 0.1
DEFAULT_HUMAN_TRANSITION_FREEZE_S = 0.06
DEFAULT_HUMAN_TRANSITION_RAMP_S = 0.20
DEFAULT_HUMAN_ACTION_FILTER_TAU_S = 0.05
DEFAULT_TELEOP_JOINT_DELTA_LIMIT = 0.25
DEFAULT_EXEC_JOINT_DELTA_LIMIT = 0.5
DEFAULT_GRIPPER_HANDOFF_DELAY_S = 0.5
DEFAULT_HUMAN_EXIT_QUIET_S = 0.25
DEFAULT_POLICY_RESYNC_HOLD_S = 0.30
DEFAULT_DROP_STALE_POLICY_CHUNKS = True
DEFAULT_POLICY_HANDOFF_ENABLE = True
DEFAULT_POLICY_HANDOFF_BLEND_S = 0.80
DEFAULT_POLICY_HANDOFF_MAX_JOINT_STEP = 0.008
DEFAULT_RESET_IMPEDANCE_K = 0.2
DEFAULT_CONRFT_BARRIER_DT = 0.01
DEFAULT_CONRFT_BARRIER_VEL_LIMIT = [0.1, 0.1]
DEFAULT_IMPEDANCE_SWITCH_HOLD_S = 1.0
DEFAULT_RESET_TCP_STEP_M = 0.001

# Max per-cycle TCP step (m / rad) for policy path. Rotation is locked for this
# task, so angular policy deltas are always zeroed before IK.
DEFAULT_POLICY_TCP_LINEAR_STEP = 0.004  # 0.4 cm / cycle @ 20 Hz ≈ 0.08 m/s cap
DEFAULT_POLICY_TCP_ANGULAR_STEP = 0.0
DEFAULT_POLICY_ACTION_FILTER_TAU_S = 0.0
DEFAULT_POLICY_DEBUG_EVERY_STEPS = 10
DEFAULT_POLICY_CHUNK_DEBUG_EVERY_CHUNKS = 10
DEFAULT_RESET_CURRENT_Q_HOLD_S = 0.5
DEFAULT_RESET_JOINT_SPEED_RAD_S = 0.08
DEFAULT_RESET_MIN_MOVE_S = 4.0

DEFAULT_INFERENCER_IDLE_HZ = 80.0
DEFAULT_INFERENCER_WAIT_HZ = 160.0
DEFAULT_INFERENCE_RESULT_HELPER_HZ = 80.0
DEFAULT_JOINT_HELPER_HZ = 30.0
DEFAULT_ACTION_WAIT_HZ = 320.0

DEFAULT_KEYBOARD_DEBOUNCE_S = 0.2
DEFAULT_STDIN_POLL_TIMEOUT_S = 0.1

DEFAULT_VIDEO_MAX_FRAMES = 1000
DEFAULT_FORCE_BUFFER_SIZE = 100
DEFAULT_WRITE_QUEUE_MAXSIZE = 2000
DEFAULT_WRITER_THREAD_COUNT = 4


# =============================================================================
# Trajectory record dataclasses
# =============================================================================
@dataclass(frozen=True)
class StateData:
    HostTimestamp: float
    q: List[np.float64] = field(default_factory=lambda: [0.0] * 7)
    gripper_distance: List[np.float64] = field(default_factory=lambda: [0.0])
    dq: List[np.float64] = field(default_factory=lambda: [0.0] * 7)
    tau: List[np.float64] = field(default_factory=lambda: [0.0] * 7)
    tau_ext: List[np.float64] = field(default_factory=lambda: [0.0] * 7)
    tcp_pose: List[np.float64] = field(default_factory=lambda: [0.0] * 7)
    tcp_vel: List[np.float64] = field(default_factory=lambda: [0.0] * 6)
    ext_wrench_in_tcp: List[np.float64] = field(default_factory=lambda: [0.0] * 6)
    ext_wrench_in_world: List[np.float64] = field(default_factory=lambda: [0.0] * 6)

    def to_pkl(self):
        return pickle.dumps(dataclasses.asdict(self))


@dataclass(frozen=True)
class ActionData:
    HostTimestamp: float
    q: List[np.float64] = field(default_factory=lambda: [0.0] * 7)
    pose: List[np.float64] = field(default_factory=lambda: [0.0] * 7)
    gripper_action: List[np.float64] = field(default_factory=lambda: [0.0])
    source: str = ""

    def to_pkl(self):
        return pickle.dumps(dataclasses.asdict(self))


@dataclass(frozen=True)
class CameraData:
    color_image: np.ndarray = field(hash=False, compare=False)
    depth_image: np.ndarray = field(hash=False, compare=False)
    DeviceTimestamp: float = 0.0
    HostTimestamp: float = 0.0

    def to_pkl(self):
        d = {
            "color_image": None,
            "depth_image": None,
            "DeviceTimestamp": self.DeviceTimestamp,
            "HostTimestamp": self.HostTimestamp,
        }
        if self.color_image is not None and self.color_image.size > 0:
            ok, buf = cv2.imencode(".jpg", self.color_image)
            if ok:
                d["color_image"] = buf.tobytes()
        if self.depth_image is not None and self.depth_image.size > 0:
            ok, buf = cv2.imencode(".png", self.depth_image)
            if ok:
                d["depth_image"] = buf.tobytes()
        return pickle.dumps(d)


@dataclass(frozen=True)
class InterventionData:
    HostTimestamp: float
    source: str
    left: bool
    right: bool
    intervened: bool
    policy_action: List[np.float64]
    applied_action: List[np.float64]
    expert_action: List[np.float64]

    def to_pkl(self):
        return pickle.dumps(dataclasses.asdict(self))


def get_mix_data(robot_state: np.ndarray) -> StateData:
    return StateData(
        q=robot_state[:7].tolist(),
        gripper_distance=[float(robot_state[7])],
        dq=robot_state[8:15].tolist(),
        tau=robot_state[15:22].tolist(),
        tau_ext=robot_state[22:29].tolist(),
        tcp_pose=robot_state[29:36].tolist(),
        tcp_vel=robot_state[36:42].tolist(),
        ext_wrench_in_tcp=robot_state[42:48].tolist(),
        ext_wrench_in_world=robot_state[48:54].tolist(),
        HostTimestamp=time.perf_counter(),
    )


# =============================================================================
# Trajectory writer worker
# =============================================================================
def data_writer_worker(data_queue):
    while True:
        item = data_queue.get()
        try:
            if item == STOP_SIGNAL:
                break
            data_obj, filename = item
            if hasattr(data_obj, "to_pkl"):
                pkl_bytes = data_obj.to_pkl()
            else:
                pkl_bytes = pickle.dumps(data_obj)
            os.makedirs(os.path.dirname(filename), exist_ok=True)
            with open(filename, "wb") as f:
                f.write(pkl_bytes)
        except Exception as e:
            cprint(f"[Writer] {e}", "red")
        finally:
            data_queue.task_done()


# =============================================================================
# SpaceMouse import (graceful)
# =============================================================================
def _import_spacemouse_expert():
    try:
        from franka_env.spacemouse.spacemouse_expert import SpaceMouseExpert
        return SpaceMouseExpert
    except Exception:
        here = Path(__file__).resolve()
        for cand in [here.parents[2], here.parents[1], Path.cwd()]:
            fr = cand / "serl_robot_infra"
            if fr.exists() and str(fr) not in sys.path:
                sys.path.append(str(fr))
                break
        from franka_env.spacemouse.spacemouse_expert import SpaceMouseExpert
        return SpaceMouseExpert


# =============================================================================
# Quaternion conversions (loy convention: wxyz)
# =============================================================================
def _wxyz_to_xyzw(q_wxyz):
    return np.array([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]], dtype=np.float64)


def _xyzw_to_wxyz(q_xyzw):
    return np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)


# =============================================================================
# SpaceMouse intervention (loy semantics)
# =============================================================================
class SpacemouseIntervention:
    """
    Maps SpaceMouseExpert output → env action.
      - 6-D normalized velocity becomes the first 6 dims of action (env integrates).
      - Left-button press toggles gripper.
      - Right-button release triggers episode success request.
    """

    def __init__(self, action_shape, action_indices=None, eps: float = 1e-3):
        self.action_space_shape = action_shape
        self.gripper_enabled = action_shape[0] > 6
        SpaceMouseExpert = _import_spacemouse_expert()
        self.expert = SpaceMouseExpert()
        self.left = self.right = False
        self.action_indices = action_indices
        self.eps = eps
        self._last_buttons = [False, False]
        self.last_expert_a = np.zeros((7,), dtype=np.float32)
        self.success_requested = False

    def action(self, action: np.ndarray, current_gripper_cmd: float = 1.0):
        expert_a, buttons = self.expert.get_action()
        expert_a = np.asarray(expert_a, dtype=np.float32)
        if expert_a.shape[0] >= 6:
            expert_a[3:6] = 0.0
        self.left, self.right = (
            tuple(bool(v) for v in buttons[:2]) if len(buttons) >= 2 else (False, False)
        )
        intervened = False

        if np.linalg.norm(expert_a) > self.eps:
            intervened = True

        if self.gripper_enabled:
            gripper_action = np.zeros((1,), dtype=np.float32)
            if self.left and not self._last_buttons[0]:
                gripper_action = np.array(
                    [-1.0 if current_gripper_cmd > 0.5 else 1.0], dtype=np.float32
                )
                intervened = True
            expert_a = np.concatenate((expert_a, gripper_action), axis=0)

        if self.right != self._last_buttons[1] and not self.right:
            self.success_requested = True

        self._last_buttons = [self.left, self.right]

        if self.action_indices is not None:
            filtered = np.zeros_like(expert_a)
            filtered[self.action_indices] = expert_a[self.action_indices]
            if filtered.shape[0] > 6:
                filtered[6] = expert_a[6]
            expert_a = filtered

        expert_a = np.clip(expert_a, -1.0, 1.0)
        self.last_expert_a = expert_a.copy()
        if intervened:
            return expert_a, True
        return action, False

    def consume_success_request(self) -> bool:
        if self.success_requested:
            self.success_requested = False
            return True
        return False

    def get_button_states(self) -> tuple:
        _, buttons = self.expert.get_action()
        self.left, self.right = (
            tuple(bool(v) for v in buttons[:2]) if len(buttons) >= 2 else (False, False)
        )
        return self.left, self.right


# =============================================================================
# Helpers
# =============================================================================
def _parse_indices(s):
    if not s:
        return None
    vals = []
    for tok in s.split(","):
        tok = tok.strip()
        if tok:
            vals.append(int(tok))
    return vals if vals else None


def load_policy_config_json(path: str) -> dict:
    cfg = Path(path) / "config.json"
    if not cfg.exists():
        raise FileNotFoundError(f"config.json not found: {cfg}")
    return json.loads(cfg.read_text())


def parse_policy_io(cfg: dict):
    ifeats = cfg.get("input_features", {})
    ofeats = cfg.get("output_features", {})
    state_dim = int(ifeats["observation.state"]["shape"][0])
    action_dim = int(ofeats["action"]["shape"][0])
    image_keys = sorted(k for k in ifeats if k.startswith("observation.images."))
    if not image_keys:
        raise ValueError("No observation.images.* keys in config.json")
    chunk_size = int(cfg.get("chunk_size", cfg.get("n_action_steps", 20)))
    n_action_steps = int(cfg.get("n_action_steps", chunk_size))
    action_horizon = min(chunk_size, n_action_steps)
    return state_dim, action_dim, image_keys, chunk_size, action_horizon


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "t", "y", "1"):
        return True
    if v.lower() in ("no", "false", "f", "n", "0"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


# =============================================================================
# PI05 inference subprocess
# =============================================================================
class PI05Inferencer:
    """
    Runs the PI05Policy in a child Process. Communicates via shared memory
    (joint position read in, action chunk written out).
    """

    def __init__(self, inference_arrival_event, inference_event, model_prepared_event,
                 camera_configs, checkpoint_dir, task, policy_cfg,
                 state_dim, action_dim, action_horizon, image_keys,
                 use_cfntts=False, use_opt_tts=False,
                 request_generation=None, result_generation=None):
        self.inference_arrival_event = inference_arrival_event
        self.inference_event = inference_event
        self.model_prepared_event = model_prepared_event
        self.camera_configs = camera_configs
        self.checkpoint_dir = checkpoint_dir
        self.task = task or ""
        self.policy_cfg = policy_cfg
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.action_horizon = action_horizon
        self.image_keys = image_keys
        self.use_cfntts = use_cfntts
        self.use_opt_tts = use_opt_tts
        self.request_generation = request_generation
        self.result_generation = result_generation
        self._camera_map = {}

        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
        atexit.register(self.cleanup)

    def _signal_handler(self, signum, frame):
        self.cleanup()
        sys.exit(0)

    def init_cameras(self):
        ordered_names = ["camera_1", "camera_2", "camera_0"]
        ordered_names += [
            name for name in self.camera_configs
            if name not in {"num", *ordered_names}
        ]
        for name in ordered_names:
            cfg = self.camera_configs.get(name)
            if cfg is None:
                continue
            if name == "num":
                continue
            cam_config = cfg.get("config_path", cfg)
            enable_depth = (name != "camera_0")
            cam_desc = (
                cam_config
                if isinstance(cam_config, str)
                else f'{cam_config.get("cam_model", "camera")}:{cam_config.get("SN_id", "unknown")}'
            )
            cprint(
                f"[Camera] starting {name} from {cam_desc} "
                f"(depth={'on' if enable_depth else 'off'})",
                "cyan",
            )
            cam = RSCameraWrapper(
                cam_config=cam_config,
                multiprocessing=True,
                enable_depth=enable_depth,
            )
            cam.start_multiprocessing()
            suffix = name.split("_")[-1]
            self._camera_map[f"cam_{suffix}"] = cam
        for key in self.image_keys:
            if key.split(".")[-1] not in self._camera_map:
                raise ValueError(f"Camera key {key} not in {list(self._camera_map)}")

    def cleanup(self):
        for cam in self._camera_map.values():
            try:
                if hasattr(cam, "stop_multiprocessing"):
                    cam.stop_multiprocessing()
                elif hasattr(cam, "close"):
                    cam.close()
            except Exception:
                pass

    def _apply_camera_crop(self, color: np.ndarray, camera_cfg: dict | None, camera_name: str) -> np.ndarray:
        if not camera_cfg:
            return color
        crop_cfg = camera_cfg.get("crop") or camera_cfg.get("preprocess", {}).get("crop")
        if not crop_cfg:
            return color

        h, w = color.shape[:2]
        top = int(h * float(crop_cfg.get("top_fraction", 0.0)))
        left = int(w * float(crop_cfg.get("left_fraction", 0.0)))
        bottom_fraction = crop_cfg.get("bottom_fraction")
        right_fraction = crop_cfg.get("right_fraction")
        bottom = h if bottom_fraction is None else int(h * float(bottom_fraction))
        right = w if right_fraction is None else int(w * float(right_fraction))

        if top < 0 or left < 0 or bottom > h or right > w or top >= bottom or left >= right:
            raise ValueError(
                f"Invalid crop for {camera_name}: "
                f"top={top}, left={left}, bottom={bottom}, right={right}, shape={color.shape}"
            )
        return color[top:bottom, left:right]

    def start_inference(self):
        # This process starts RealSense camera subprocesses, so it must not be
        # daemon=True. Python forbids daemon processes from creating children.
        self._proc = Process(target=self.main_loop, args=())
        self._proc.start()

    def main_loop(self):
        shm_inference_result = SharedMemoryWrapper(
            shape=(self.action_horizon, self.action_dim),
            dtype=np.float32,
            shm_name="pi05_inference_result",
            create=True,
        )
        shm_policy_state = SharedMemoryWrapper(
            shape=(self.state_dim,),
            dtype=np.float32,
            shm_name="pi05_joint_position",
            create=True,
        )
        cprint("[Inferencer] Starting cameras...", "yellow")
        self.init_cameras()
        cprint("[Inferencer] Cameras started. Loading PI05 policy...", "yellow")
        self.policy = PI05Policy.from_pretrained(
            pretrained_name_or_path=self.checkpoint_dir,
            local_files_only=True,
        )
        self.policy.eval()
        cprint("[Inferencer] PI05 policy object loaded. Preparing processors...", "yellow")
        policy_config = PreTrainedConfig.from_pretrained(
            pretrained_name_or_path=self.checkpoint_dir,
            local_files_only=True,
        )
        model_device = next(self.policy.parameters()).device
        policy_config.device = str(model_device)
        self.preprocessor, self.postprocessor = make_pre_post_processors(
            policy_cfg=policy_config,
            pretrained_path=self.checkpoint_dir,
            preprocessor_overrides={"device_processor": {"device": str(model_device)}},
        )
        cprint(f"[Inferencer] Loaded PI05 from {self.checkpoint_dir}", "green")
        self.model_prepared_event.set()
        cprint("[Inferencer] Ready.", "green")

        # Idle until main process sets inference_event.
        while not self.inference_event.is_set():
            time.sleep(1 / DEFAULT_INFERENCER_IDLE_HZ)

        while True:
            while not self.inference_event.is_set():
                time.sleep(1 / DEFAULT_INFERENCER_WAIT_HZ)

            current_generation = (
                int(self.request_generation.value) if self.request_generation is not None else 0
            )
            try:
                obs = self._collect_observation(shm_policy_state)
            except Exception as e:
                cprint(f"[Inferencer] obs collect failed: {e}", "red")
                continue

            obs = self.preprocessor(obs)
            with torch.no_grad():
                action = self.policy.predict_action_chunk(obs)
            action = self.postprocessor(action)
            action = (
                action[0][: self.action_horizon, : self.action_dim]
                .detach()
                .to(torch.float32)
                .cpu()
                .numpy()
            )
            shm_inference_result.write_array(action)
            if self.result_generation is not None:
                with self.result_generation.get_lock():
                    self.result_generation.value = current_generation
            self.inference_arrival_event.set()
            while self.inference_arrival_event.is_set():
                time.sleep(1 / DEFAULT_INFERENCER_IDLE_HZ)

    def _collect_observation(self, shm_policy_state) -> dict:
        device = next(self.policy.parameters()).device
        obs = {}
        for key in self.image_keys:
            suffix = key.split(".")[-1]
            cam = self._camera_map[suffix]
            color, _ = cam.get_next_frame()
            color = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
            camera_name = f"camera_{suffix.split('_')[-1]}"
            color = self._apply_camera_crop(color, self.camera_configs.get(camera_name), camera_name)
            feature = self.policy_cfg["input_features"][key]
            _, target_h, target_w = feature["shape"]
            if color.shape[:2] != (target_h, target_w):
                color = cv2.resize(color, (target_w, target_h), interpolation=cv2.INTER_AREA)
            obs[key] = (
                torch.from_numpy(color.transpose(2, 0, 1))
                .unsqueeze(0)
                .to(device)
                .float()
                / 255.0
            )

        state = shm_policy_state.read_array()
        if state.shape[0] < self.state_dim:
            state = np.pad(state, (0, self.state_dim - state.shape[0]))
        elif state.shape[0] > self.state_dim:
            state = state[: self.state_dim]
        obs["observation.state"] = Tensor(state).unsqueeze(0).to(device).float()
        obs["task"] = [self.task]
        return obs


# =============================================================================
# PI05 deploy manager — follows loy framework, delta-TCP policy
# =============================================================================
class PI05DeployManager:
    fusion_type_list = ["TE", "STE", "RAE", "RTC", "NO", "CHUNK"]

    def __init__(
        self,
        checkpoint_dir: str,
        config_path: str,
        task: str = "",
        fusion_type: str = "TE",
        use_cfntts: bool = False,
        use_opt_tts: bool = False,
        video_recording: bool = False,
        enable_human_intervention: bool = True,
        human_eps: float = DEFAULT_HUMAN_EPS,
        human_action_indices=None,
        human_max_linear: float = DEFAULT_HUMAN_MAX_LINEAR,
        human_max_angular: float = DEFAULT_HUMAN_MAX_ANGULAR,
        human_single_axis: bool = DEFAULT_HUMAN_SINGLE_AXIS,
        human_transition_freeze_s: float = DEFAULT_HUMAN_TRANSITION_FREEZE_S,
        human_transition_ramp_s: float = DEFAULT_HUMAN_TRANSITION_RAMP_S,
        human_action_filter_tau_s: float = DEFAULT_HUMAN_ACTION_FILTER_TAU_S,
        human_exit_quiet_s: float = DEFAULT_HUMAN_EXIT_QUIET_S,
        policy_resync_hold_s: float = DEFAULT_POLICY_RESYNC_HOLD_S,
        drop_stale_policy_chunks: bool = DEFAULT_DROP_STALE_POLICY_CHUNKS,
        policy_handoff_enable: bool = DEFAULT_POLICY_HANDOFF_ENABLE,
        policy_handoff_blend_s: float = DEFAULT_POLICY_HANDOFF_BLEND_S,
        policy_handoff_max_joint_step: float = DEFAULT_POLICY_HANDOFF_MAX_JOINT_STEP,
        policy_tcp_linear_step: float = DEFAULT_POLICY_TCP_LINEAR_STEP,
        policy_tcp_angular_step: float = DEFAULT_POLICY_TCP_ANGULAR_STEP,
        policy_action_filter_tau_s: float = DEFAULT_POLICY_ACTION_FILTER_TAU_S,
        policy_debug_every_steps: int = DEFAULT_POLICY_DEBUG_EVERY_STEPS,
        max_episode_duration_s: float = DEFAULT_EPISODE_TIMEOUT_S,
        max_episode_steps: int = DEFAULT_MAX_EPISODE_STEPS,
        reset_sleep_s: float = DEFAULT_RESET_SLEEP_S,
        reset_settle_s: float = DEFAULT_RESET_SETTLE_S,
        reset_joint_speed_rad_s: float = DEFAULT_RESET_JOINT_SPEED_RAD_S,
        success_hold_s: float = DEFAULT_SUCCESS_HOLD_S,
        record_trajectory: bool = False,
        record_all_steps: bool = False,
        record_images: bool = False,
        record_root: str = "/home/dx/jy/rl_token_pi/deploy_human_traj",
        record_dataset_name: str | None = None,
    ):
        if fusion_type not in self.fusion_type_list:
            raise ValueError(f"fusion_type must be in {self.fusion_type_list}")
        self.fusion_type = fusion_type
        self.checkpoint_dir = checkpoint_dir
        self._cleaned_up = False
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
        atexit.register(self.cleanup)

        self.inference_event = Event()
        self.model_prepared_event = Event()
        self.inference_arrival_event = Event()
        self.inference_request_generation = Value("i", 0)
        self.inference_result_generation = Value("i", -1)
        self.active_policy_generation = 0
        self.policy_resync_ready = False
        self.control_mode = CONTROL_MODE_POLICY
        self.control_mode_lock = Lock()
        self.barrier_lock = Lock()
        self.conrft_in_control = False
        self.conrft_control_thread = None
        self.safety_barrier_pose = None
        self.safety_barrier = safety_barrier(
            DEFAULT_CONRFT_BARRIER_VEL_LIMIT,
            dt=DEFAULT_CONRFT_BARRIER_DT,
        )

        self.loader = EmbodimentLoader(False)
        _, self.embodiment_cfg = self.loader.validate_embodiment(config_path)
        self.control_frequency = self.embodiment_cfg["control_frequency"]
        if self.control_frequency <= 0:
            raise ValueError("Invalid control_frequency")

        self.policy_cfg = load_policy_config_json(checkpoint_dir)
        (
            self.state_dim, self.action_dim, self.image_keys,
            self.chunk_size, self.action_horizon,
        ) = parse_policy_io(self.policy_cfg)
        cprint(
            f"Policy: state={self.state_dim}, action={self.action_dim}, "
            f"horizon={self.action_horizon}, chunk={self.chunk_size}",
            "cyan",
        )

        # ── Action fusion ───────────────────────────────────────────────
        if fusion_type == "TE":
            self.AF_manager = TEStrategy(fps=self.control_frequency, AS_length=self.action_horizon)
        elif fusion_type == "STE":
            min_exec = min(max(3, self.action_horizon // 3), max(3, self.action_horizon - 1))
            self.AF_manager = STEstrategy(
                fps=self.control_frequency,
                AS_length=self.action_horizon,
                min_exec_steps=min_exec,
                max_active_chunks=2,
                latest_weight=0.82,
            )
        elif fusion_type == "RAE":
            self.AF_manager = RAEStrategy(fps=self.control_frequency)
        elif fusion_type == "RTC":
            self.AF_manager = RTCStrategy(fps=self.control_frequency, s=8, delay_steps=6)
        elif fusion_type == "NO":
            self.AF_manager = NoStrategy(fps=self.control_frequency)
        elif fusion_type == "CHUNK":
            self.AF_manager = ChunkStrategy(fps=self.control_frequency, AS_length=self.action_horizon)
        self._sync_action_fusion_settings()

        # ── Robot env ───────────────────────────────────────────────────
        # Do not auto-reset here. Physical motion starts only after the
        # explicit Enter prompt in main_loop, so startup logs can distinguish
        # pre-reset problems from reset-path problems.
        try:
            self.env = FlexivRealEnv(auto_reset=False, impedance_K=DEFAULT_RESET_IMPEDANCE_K)
        except TypeError:
            cprint(
                "[Env] FlexivRealEnv has no auto_reset option; falling back to legacy constructor.",
                "yellow",
            )
            self.env = FlexivRealEnv()
        cprint("[Env] Robot connected; no deploy reset has run yet.", "green")
        cprint(
            f"[Env] initial q={np.round(np.asarray(self.env.controller.get_joint_position()), 4).tolist()} "
            f"tcp={np.round(np.asarray(self.env.controller.get_tcp_pose()), 4).tolist()}",
            "cyan",
        )

        # ── Reset / TCP state ────────────────────────────────────────────
        self.reset_sleep_s = reset_sleep_s
        self.reset_settle_s = max(0.0, float(reset_settle_s))
        self.reset_joint_speed_rad_s = max(0.02, float(reset_joint_speed_rad_s))
        self.success_hold_s = success_hold_s
        self.max_episode_duration_s = max_episode_duration_s
        self.max_episode_steps = int(max_episode_steps)
        reset_quat = Rotation.from_euler("xyz", RESET_POSE[3:6]).as_quat()
        reset_pose_7d = self._clip_safety_box(np.concatenate([RESET_POSE[:3], reset_quat]))
        self.locked_tcp_quat_xyzw = reset_pose_7d[3:7].copy()

        # virtual TCP state for the *policy* path
        self.virtual_tcp_pose = np.array(self.env.controller.get_tcp_pose(), dtype=np.float64)  # xyzw
        self.virtual_tcp_pose[3:7] = self.locked_tcp_quat_xyzw
        self.virtual_q = np.array(self.env.controller.get_joint_position(), dtype=np.float64)
        self.policy_tcp_linear_step = policy_tcp_linear_step
        self.policy_tcp_angular_step = policy_tcp_angular_step
        self.policy_action_filter_tau_s = max(0.0, float(policy_action_filter_tau_s))
        self.policy_debug_every_steps = max(0, int(policy_debug_every_steps))
        self.filtered_policy_delta_tcp = np.zeros((6,), dtype=np.float64)
        self.last_policy_debug = {}
        self.policy_chunk_count = 0
        self.last_policy_debug_real_tcp = None
        self.last_policy_debug_step = None
        self.pending_step_debug = None
        self._refresh_ik_from_current()

        # ── Human intervention ───────────────────────────────────────────
        self.enable_human_intervention = enable_human_intervention
        self.human_eps = human_eps
        self.human_max_linear = human_max_linear
        self.human_max_angular = human_max_angular
        self.human_single_axis = human_single_axis
        self.human_transition_freeze_s = max(0.0, human_transition_freeze_s)
        self.human_transition_ramp_s = max(0.0, human_transition_ramp_s)
        self.human_action_filter_tau_s = max(1e-4, human_action_filter_tau_s)
        self.human_exit_quiet_s = max(0.0, float(human_exit_quiet_s))
        self.policy_resync_hold_s = max(0.0, float(policy_resync_hold_s))
        self.drop_stale_policy_chunks = bool(drop_stale_policy_chunks)
        self.policy_handoff_enable = bool(policy_handoff_enable)
        self.policy_handoff_blend_s = max(0.0, float(policy_handoff_blend_s))
        self.policy_handoff_max_joint_step = max(0.0, float(policy_handoff_max_joint_step))
        self.policy_handoff_start_time = 0.0
        self.policy_handoff_start_q = None
        self.last_sent_policy_q = None
        self.human_mode = False
        self.human_mode_enter_time = 0.0
        self.last_human_activity_time = 0.0
        self.manual_target_pose = None  # wxyz 7D
        self.manual_target_q = None
        self.last_human_time = time.monotonic()
        self.filtered_human_action6 = np.zeros((6,), dtype=np.float64)
        self.last_policy_action = np.zeros((self.action_dim,), dtype=np.float64)
        self.manual_gripper_cmd = 1.0 if self.env.get_current_joint()[-1] >= 20 else 0.0
        self.gripper_handoff_delay_s = DEFAULT_GRIPPER_HANDOFF_DELAY_S
        self.gripper_handoff_deadline = 0.0
        self.gripper_handoff_locked_cmd = self.manual_gripper_cmd
        self.human_intervention = None
        self.human_solver = None
        if self.enable_human_intervention:
            self.human_intervention = SpacemouseIntervention(
                action_shape=(self.action_dim,),
                action_indices=human_action_indices,
                eps=self.human_eps,
            )

        # ── Inference subprocess ─────────────────────────────────────────
        self.pi0_inferencer_instance = PI05Inferencer(
            self.inference_arrival_event,
            self.inference_event,
            self.model_prepared_event,
            self.embodiment_cfg["sensor"]["cameras"],
            checkpoint_dir,
            task,
            self.policy_cfg,
            self.state_dim,
            self.action_dim,
            self.action_horizon,
            self.image_keys,
            use_cfntts=use_cfntts,
            use_opt_tts=use_opt_tts,
            request_generation=self.inference_request_generation,
            result_generation=self.inference_result_generation,
        )
        self.joint_position_helper_thread = Thread(
            target=self.joint_position_helper, args=(), daemon=True
        )
        self.inference_result_helper_thread = Thread(
            target=self.inference_result_helper, args=(), daemon=True
        )

        # ── Recording ────────────────────────────────────────────────────
        self.record_trajectory = record_trajectory
        self.record_all_steps = record_all_steps
        self.record_images = record_images
        self.record_global_start = time.perf_counter()
        self.episode_counters = {"success": 0, "fail": 0}
        self.success_root = None
        self.fail_root = None
        self.current_episode_steps = []
        self.current_episode_start_time = None
        self.current_episode_step_count = 0
        self.current_episode_write_idx = 0
        self.active_episode_dir = None
        self.current_episode_idx = 0
        self.write_queue = None
        self.writer_threads = []
        if self.record_trajectory:
            if record_dataset_name is None:
                record_dataset_name = time.strftime("%Y%m%d_%H%M%S")
            self.record_root = os.path.join(record_root, record_dataset_name)
            self.success_root = os.path.join(self.record_root, "success")
            self.fail_root = os.path.join(self.record_root, "fail")
            os.makedirs(self.record_root, exist_ok=True)
            os.makedirs(self.success_root, exist_ok=True)
            os.makedirs(self.fail_root, exist_ok=True)
            self.write_queue = queue.Queue(maxsize=DEFAULT_WRITE_QUEUE_MAXSIZE)
            for _ in range(DEFAULT_WRITER_THREAD_COUNT):
                t = Thread(target=data_writer_worker, args=(self.write_queue,), daemon=True)
                t.start()
                self.writer_threads.append(t)

        # ── Keyboard listener ────────────────────────────────────────────
        self.success_requested = False
        self.keyboard_listener = None
        self.stdin_listener_thread = None
        self.stdin_fd = None
        self.stdin_old_settings = None

    # ────────────────────────────────────────────────────────────────────
    # Setup
    # ────────────────────────────────────────────────────────────────────
    def _sync_action_fusion_settings(self):
        if getattr(self.AF_manager, "AS_length", None) is not None:
            if self.AF_manager.AS_length != self.action_horizon:
                cprint(
                    f"AS_length {self.AF_manager.AS_length} -> {self.action_horizon}",
                    "yellow",
                )
                self.AF_manager.AS_length = self.action_horizon
        if hasattr(self.AF_manager, "H"):
            self.AF_manager.H = self.action_horizon
        if isinstance(self.AF_manager, RTCStrategy):
            if self.AF_manager.s_min + self.AF_manager.d > self.action_horizon:
                self.AF_manager.s_min = max(1, self.action_horizon - self.AF_manager.d)

    def _maybe_print_policy_chunk_debug(self, action_chunk: np.ndarray, result_generation: int):
        self.policy_chunk_count += 1
        if self.policy_chunk_count % DEFAULT_POLICY_CHUNK_DEBUG_EVERY_CHUNKS != 0:
            return
        chunk = np.asarray(action_chunk, dtype=np.float64)
        if chunk.ndim != 2 or chunk.shape[0] == 0:
            return
        xyz_mm = chunk[:, :3] * 1000.0
        rot = chunk[:, 3:6] if chunk.shape[1] >= 6 else np.zeros((chunk.shape[0], 3))
        gripper = chunk[:, 6] if chunk.shape[1] > 6 else np.full((chunk.shape[0],), np.nan)
        xyz_norm_mm = np.linalg.norm(xyz_mm, axis=1)
        first_steps = min(5, chunk.shape[0])
        cprint(
            "[PolicyChunk] "
            f"chunk={self.policy_chunk_count} gen={result_generation} fusion={self.fusion_type} "
            f"arrival_dt={getattr(self, 'time_elapsed', 0.0):.3f}s "
            f"first{first_steps}_xyz_mm={np.round(xyz_mm[:first_steps], 2).tolist()} "
            f"xyz_norm_mm(mean/max)={xyz_norm_mm.mean():.2f}/{xyz_norm_mm.max():.2f} "
            f"rot_abs_max={float(np.max(np.abs(rot))):.4f} "
            f"gripper(min/max)={float(np.nanmin(gripper)):.3f}/{float(np.nanmax(gripper)):.3f}",
            "blue",
        )

    def _init_human_solver(self):
        urdf_path = None
        for cand in [URDF_PATH,
                     Path("/home/dx/loy/old_deploy/deploy/flexiv_interface/src/flexiv_interface/resources/flexiv_Rizon4s_kinematics.urdf")]:
            if Path(cand).exists():
                urdf_path = str(cand)
                break
        if urdf_path is None:
            raise FileNotFoundError("Cannot find flexiv_Rizon4s_kinematics.urdf for human IK")
        current_q = np.array(self.env.controller.get_joint_position())
        self.human_solver = PinkIKSolver(
            urdf_path, ee_frame="flange", visualize=False,
            mesh_dir=MESH_DIR, init_q=current_q,
        )

    def _refresh_ik_from_current(self):
        """Rebuild a fresh PinkIKSolver at the current joint position."""
        current_q = np.array(self.env.controller.get_joint_position())
        self._ik = PinkIKSolver(
            URDF_PATH, ee_frame="flange", visualize=False,
            mesh_dir=MESH_DIR, init_q=current_q,
        )

    def _get_policy_observation_state(self) -> np.ndarray:
        tcp_xyzw = np.asarray(self.env.controller.get_tcp_pose(), dtype=np.float64)
        tcp_rpy = Rotation.from_quat(tcp_xyzw[3:7]).as_euler("xyz")
        gripper_width = float(np.asarray(self.env.get_current_joint(), dtype=np.float64)[-1])
        gripper_norm = np.clip(gripper_width / 40.0, 0.0, 1.0)
        return np.asarray(
            [tcp_xyzw[0], tcp_xyzw[1], tcp_xyzw[2], tcp_rpy[0], tcp_rpy[1], tcp_rpy[2], gripper_norm, 0.0],
            dtype=np.float32,
        )

    def _refresh_policy_tcp_from_robot(self, lock_current_orientation: bool = False):
        """Reset virtual_tcp_pose from live robot (after a robot reset)."""
        tcp_pose = np.array(self.env.controller.get_tcp_pose(), dtype=np.float64)
        q = np.array(self.env.controller.get_joint_position(), dtype=np.float64)
        if lock_current_orientation:
            self.locked_tcp_quat_xyzw = tcp_pose[3:7].copy()
        tcp_pose[3:7] = self.locked_tcp_quat_xyzw
        with self.barrier_lock:
            self.virtual_tcp_pose = tcp_pose
            self.virtual_q = q
            self.safety_barrier_pose = tcp_pose.copy()
        self.filtered_policy_delta_tcp.fill(0.0)
        self.last_policy_debug_real_tcp = None
        self.last_policy_debug_step = None

    def _tcp_pose_to_xyzw(self, pose: np.ndarray | None) -> np.ndarray | None:
        if pose is None:
            return None
        pose = np.asarray(pose, dtype=np.float64)
        if pose.shape[0] >= 7:
            return pose[:7].copy()
        if pose.shape[0] >= 6:
            quat_xyzw = Rotation.from_euler("xyz", pose[3:6]).as_quat()
            return np.concatenate([pose[:3], quat_xyzw]).astype(np.float64)
        return None

    def _freeze_virtual_tcp_at_backend_target(self, label: str) -> bool:
        """Stop following stale policy targets without anchoring to sagged real TCP."""
        with self.barrier_lock:
            source_pose = self.safety_barrier_pose
            if source_pose is None:
                source_pose = self.virtual_tcp_pose
            frozen_tcp = self._tcp_pose_to_xyzw(source_pose)
            if frozen_tcp is None:
                return False
            frozen_tcp[3:7] = self.locked_tcp_quat_xyzw
            self.virtual_tcp_pose = frozen_tcp
        cprint(f"[{label}] freeze TCP target at backend command pose before reset/resync.", "cyan")
        return True

    def _target_err_to_real_mm(self, target_tcp_xyzw: np.ndarray | None) -> np.ndarray:
        if target_tcp_xyzw is None:
            return np.full(3, np.nan)
        real_tcp = np.asarray(self.env.controller.get_tcp_pose(), dtype=np.float64)
        return (np.asarray(target_tcp_xyzw, dtype=np.float64)[:3] - real_tcp[:3]) * 1000.0

    def _refresh_policy_tcp_from_manual_target(self):
        if self.manual_target_pose is None:
            self._refresh_policy_tcp_from_robot(lock_current_orientation=True)
            return
        manual_quat_xyzw = _wxyz_to_xyzw(self.manual_target_pose[3:])
        self.locked_tcp_quat_xyzw = manual_quat_xyzw.copy()
        self.virtual_tcp_pose = np.hstack((self.manual_target_pose[:3], manual_quat_xyzw)).astype(np.float64)
        if self.manual_target_q is not None and np.all(np.isfinite(self.manual_target_q)):
            self.virtual_q = np.asarray(self.manual_target_q, dtype=np.float64).copy()
        else:
            self.virtual_q = np.asarray(self.env.controller.get_joint_position(), dtype=np.float64)
        self.filtered_policy_delta_tcp.fill(0.0)
        self.last_policy_debug_real_tcp = None
        self.last_policy_debug_step = None
        cprint(
            "[Human] policy anchor <- manual target "
            f"target_err_mm={np.round(self._target_err_to_real_mm(self.virtual_tcp_pose), 2).tolist()}",
            "cyan",
        )

    def _setup_keyboard_listener(self):
        if pynput_keyboard is None:
            self._setup_stdin_listener()
            return

        def _on_press(key):
            try:
                if key == pynput_keyboard.Key.space:
                    self.success_requested = True
                    cprint("Success requested by keyboard.", "green")
                    time.sleep(DEFAULT_KEYBOARD_DEBOUNCE_S)
            except Exception:
                pass

        self.keyboard_listener = pynput_keyboard.Listener(on_press=_on_press)
        self.keyboard_listener.start()

    def _setup_stdin_listener(self):
        if termios is None or tty is None or not sys.stdin.isatty():
            return
        try:
            self.stdin_fd = sys.stdin.fileno()
            self.stdin_old_settings = termios.tcgetattr(self.stdin_fd)
            tty.setcbreak(self.stdin_fd)
        except Exception as e:
            cprint(f"stdin listener unavailable: {e}", "yellow")
            self.stdin_fd = None
            self.stdin_old_settings = None
            return

        def _loop():
            while not self._cleaned_up and self.stdin_fd is not None:
                try:
                    r, _, _ = select.select([sys.stdin], [], [], DEFAULT_STDIN_POLL_TIMEOUT_S)
                    if not r:
                        continue
                    ch = sys.stdin.read(1)
                    if ch == " ":
                        self.success_requested = True
                        cprint("Success requested by keyboard.", "green")
                        time.sleep(DEFAULT_KEYBOARD_DEBOUNCE_S)
                except Exception:
                    break

        self.stdin_listener_thread = Thread(target=_loop, daemon=True)
        self.stdin_listener_thread.start()

    def _consume_success_request(self) -> bool:
        if self.human_intervention is not None and self.human_intervention.consume_success_request():
            self.success_requested = True
        if self.success_requested:
            self.success_requested = False
            return True
        return False

    # ────────────────────────────────────────────────────────────────────
    # Control mode
    # ────────────────────────────────────────────────────────────────────
    def _set_control_mode(self, mode):
        with self.control_mode_lock:
            self.control_mode = mode

    def _get_control_mode(self):
        with self.control_mode_lock:
            return self.control_mode

    def _request_new_policy_generation(self) -> int:
        with self.inference_request_generation.get_lock():
            self.inference_request_generation.value += 1
            self.active_policy_generation = int(self.inference_request_generation.value)
            return self.active_policy_generation

    def _latest_result_generation(self) -> int:
        with self.inference_result_generation.get_lock():
            return int(self.inference_result_generation.value)

    # ────────────────────────────────────────────────────────────────────
    # Policy/backend bridge: delta-TCP action → ConRFT virtual TCP target
    # ────────────────────────────────────────────────────────────────────
    def _clip_safety_box(self, tcp_xyzw: np.ndarray) -> np.ndarray:
        """
        Clip a 7D TCP pose (xyzw) to ABS_POSE_LIMIT_LOW/HIGH, using
        conrft's semantics: position clipped directly, orientation
        clipped in the target-aligned Euler frame. Pose is left untouched
        if the live pose is too far from TARGET (refuse to warp a wild pose).
        """
        pos_low = ABS_POSE_LIMIT_LOW[:3]
        pos_high = ABS_POSE_LIMIT_HIGH[:3]
        rpy_low = ABS_POSE_LIMIT_LOW[3:6]
        rpy_high = ABS_POSE_LIMIT_HIGH[3:6]
        target_euler = TARGET_POSE[3:6]

        pos = tcp_xyzw[:3]
        quat = tcp_xyzw[3:7]
        r_current = Rotation.from_quat(quat)
        current_euler = r_current.as_euler("xyz")
        current_pos = pos

        pos_diff = np.linalg.norm(current_pos - TARGET_POSE[:3])
        r_target = Rotation.from_euler("xyz", target_euler)
        q_diff = r_current * r_target.inv()
        angle_diff = q_diff.magnitude()
        if pos_diff > _SAFETY_BOX_POS_THRESHOLD or angle_diff > _SAFETY_BOX_ANGLE_THRESHOLD:
            cprint(
                f"[Clip] pose too far from TARGET (pos_diff={pos_diff:.3f}, "
                f"ang_diff={angle_diff:.3f}); refusing to clip.",
                "yellow",
            )
            return tcp_xyzw

        clipped = tcp_xyzw.copy()
        clipped[:3] = np.clip(current_pos, pos_low, pos_high)
        diff = current_euler - target_euler
        diff = (diff + np.pi) % (2 * np.pi) - np.pi
        current_aligned = target_euler + diff
        euler_clipped = np.clip(current_aligned, rpy_low, rpy_high)
        r_clipped = Rotation.from_euler("xyz", euler_clipped)
        clipped[3:7] = r_clipped.as_quat()
        if np.dot(quat, clipped[3:7]) < 0:
            clipped[3:7] = -clipped[3:7]
        return clipped

    def _maybe_print_step_debug(self, raw_action, processed_action, source, step_elapsed_s: float):
        if source != "policy":
            return
        step = int(self.current_episode_step_count)
        if self.policy_debug_every_steps <= 0 or step <= 0 or step % self.policy_debug_every_steps != 0:
            return

        raw = np.asarray(raw_action, dtype=np.float64).copy()
        processed = np.asarray(processed_action, dtype=np.float64).copy()
        if raw.shape[0] < 7:
            raw = np.pad(raw, (0, 7 - raw.shape[0]), constant_values=np.nan)
        if processed.shape[0] < 7:
            processed = np.pad(processed, (0, 7 - processed.shape[0]), constant_values=np.nan)
        raw_xyz_mm = raw[:3] * 1000.0
        processed_xyz_mm = processed[:3] * 1000.0
        cprint(
            "[StepDebug] "
            f"step={step} src={source} dt_ms={step_elapsed_s * 1000.0:.1f} "
            f"raw_xyz_mm={np.round(raw_xyz_mm, 2).tolist()} "
            f"raw_rpy={np.round(raw[3:6], 4).tolist()} raw_g={raw[6]:.3f} "
            f"backend_xyz_mm={np.round(processed_xyz_mm, 2).tolist()} "
            f"backend_rpy={np.round(processed[3:6], 4).tolist()} backend_g={processed[6]:.3f}",
            "magenta",
        )

    def _queue_step_debug(self, raw_action, processed_action, source, step_start_time: float):
        self.pending_step_debug = (
            np.asarray(raw_action, dtype=np.float64).copy(),
            np.asarray(processed_action, dtype=np.float64).copy(),
            source,
            float(step_start_time),
        )

    def _flush_pending_step_debug(self):
        pending = self.pending_step_debug
        self.pending_step_debug = None
        if pending is None:
            return
        raw_action, processed_action, source, step_start_time = pending
        self._maybe_print_step_debug(
            raw_action,
            processed_action,
            source,
            time.perf_counter() - step_start_time,
        )

    def _policy_action_to_gripper(self, policy_action: np.ndarray) -> float:
        """Action[6] is binary 0/1 (postprocessor un-normalised). Use threshold."""
        v = float(policy_action[6])
        if v > GRIPPER_OPEN_ACTION_THRESHOLD:
            return 1.0
        if v < GRIPPER_CLOSE_ACTION_THRESHOLD:
            return 0.0
        return self.manual_gripper_cmd  # dead-band: hold

    def _policy_action_to_conrft_gripper(self, policy_action: np.ndarray) -> float:
        """ConRFT gripper action: +1 open, -1 close, 0 hold."""
        if policy_action.shape[0] <= 6:
            return 0.0
        v = float(policy_action[6])
        if v > GRIPPER_OPEN_ACTION_THRESHOLD:
            return 1.0
        if v < GRIPPER_CLOSE_ACTION_THRESHOLD:
            return -1.0
        return 0.0

    def _policy_to_conrft_action(self, policy_action: np.ndarray) -> np.ndarray:
        """
        Extract PI05 delta TCP + thresholded gripper into ConRFT's 7D action.

        The policy is trained on physical delta TCP, so we do not apply
        ConRFT's ACTION_SCALE again here. The ConRFT-style safety barrier
        below limits the backend target motion continuously.
        """
        raw_delta = np.asarray(policy_action[:6], dtype=np.float64).copy()
        delta = raw_delta.copy()
        delta[:3] = np.clip(delta[:3], -self.policy_tcp_linear_step, self.policy_tcp_linear_step)
        delta[3:6] = 0.0
        clipped_delta = delta.copy()
        alpha = None
        if self.policy_action_filter_tau_s > 0.0:
            dt = 1.0 / max(self.control_frequency, 1e-6)
            alpha = 1.0 - np.exp(-dt / self.policy_action_filter_tau_s)
            self.filtered_policy_delta_tcp = (
                (1.0 - alpha) * self.filtered_policy_delta_tcp + alpha * delta
            )
            delta = self.filtered_policy_delta_tcp.copy()
            delta[3:6] = 0.0

        action7 = np.zeros((7,), dtype=np.float64)
        action7[:6] = delta
        action7[6] = self._policy_action_to_conrft_gripper(policy_action)
        with self.barrier_lock:
            target_tcp = self.virtual_tcp_pose.copy()
            target_tcp[:3] += delta[:3]
            target_tcp[3:7] = self.locked_tcp_quat_xyzw
            target_tcp = self._clip_safety_box(target_tcp)
            target_tcp[3:7] = self.locked_tcp_quat_xyzw
        self.last_policy_debug = {
            "raw_delta": raw_delta,
            "clipped_delta": clipped_delta,
            "sent_delta": delta.copy(),
            "alpha": alpha,
            "target_tcp": target_tcp.copy(),
            "target_q": None,
            "q_step": None,
            "raw_gripper": float(policy_action[6]) if policy_action.shape[0] > 6 else np.nan,
        }
        return action7

    def _stop_conrft_tcp_control(self):
        self.conrft_in_control = False
        thread = getattr(self, "conrft_control_thread", None)
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.0)
        self.conrft_control_thread = None

    def _start_conrft_tcp_control(self, label: str, seed_q: np.ndarray | None = None):
        thread = getattr(self, "conrft_control_thread", None)
        if self.conrft_in_control and thread is not None and thread.is_alive():
            cprint(f"[{label}] ConRFT TCP background control already running.", "green")
            return
        before_tcp = np.asarray(self.env.controller.get_tcp_pose(), dtype=np.float64)
        try:
            mode_name = str(self.env.controller.robot.mode())
        except Exception:
            mode_name = ""
        if "JOINT_IMPEDANCE" not in mode_name:
            self.env.controller.start_joint_impedance_control()
        self._configure_reset_impedance()
        if seed_q is not None and DEFAULT_IMPEDANCE_SWITCH_HOLD_S > 0.0:
            seed_q = np.asarray(seed_q, dtype=np.float64)
            period_s = 1.0 / max(float(self.control_frequency), 1.0)
            deadline = time.monotonic() + DEFAULT_IMPEDANCE_SWITCH_HOLD_S
            while time.monotonic() < deadline:
                self.env.controller.set_joint_target_positions(seed_q)
                time.sleep(period_s)
            after_tcp = np.asarray(self.env.controller.get_tcp_pose(), dtype=np.float64)
            cprint(
                f"[{label}] impedance switch hold {DEFAULT_IMPEDANCE_SWITCH_HOLD_S:.1f}s "
                f"tcp_delta_mm={np.round((after_tcp[:3] - before_tcp[:3]) * 1000.0, 2).tolist()}",
                "cyan",
            )
        self.conrft_in_control = True
        self.conrft_control_thread = Thread(
            target=self._send_pos_command_conrft,
            name="conrft_tcp_control",
            daemon=True,
        )
        self.conrft_control_thread.start()
        cprint(f"[{label}] ConRFT TCP background control started.", "green")

    def _send_pos_command_conrft(self):
        while self.conrft_in_control and not self._cleaned_up:
            if self.safety_barrier_pose is not None and self.virtual_tcp_pose is not None:
                with self.barrier_lock:
                    target_pose = self.virtual_tcp_pose.copy()
                    current_pose = self.safety_barrier_pose.copy()
                    new_pose = self.safety_barrier.update(current_pose, target_pose)
                    target_q = self._ik.solve_ik_pose(
                        new_pose[:3],
                        Rotation.from_euler("xyz", new_pose[3:6]).as_quat(),
                    )
                    if np.all(np.isfinite(target_q)):
                        self.virtual_q = target_q.copy()
                        self.env.controller.set_joint_target_positions(target_q)
                        self.safety_barrier_pose = new_pose.copy()
                    else:
                        cprint("[ConRFTBackend] IK returned non-finite q; skipping command.", "red")
            time.sleep(DEFAULT_CONRFT_BARRIER_DT)
        self.conrft_control_thread = None

    def _send_conrft_gripper_command(self, gripper_action: float):
        target_cmd = None
        if gripper_action >= 0.4:
            target_cmd = 1
        elif gripper_action <= -0.4:
            target_cmd = 0
        if target_cmd is None or target_cmd == self.env.last_gripper_cmd:
            return
        if target_cmd == 1:
            self.env.controller.open_gripper()
            self.env.gripper = 40.0
            self.manual_gripper_cmd = 1.0
        else:
            self.env.controller.close_gripper()
            self.env.gripper = 0.0
            self.manual_gripper_cmd = 0.0
        self.env.last_gripper_cmd = target_cmd

    def _conrft_step_action(self, action7: np.ndarray):
        action7 = np.asarray(action7, dtype=np.float64).copy()
        if action7.shape[0] < 7:
            action7 = np.pad(action7, (0, 7 - action7.shape[0]))
        action7[:3] = np.clip(action7[:3], -self.policy_tcp_linear_step, self.policy_tcp_linear_step)
        action7[3:6] = 0.0
        with self.barrier_lock:
            target_tcp = self.virtual_tcp_pose.copy()
            target_tcp[:3] += action7[:3]
            target_tcp[3:7] = self.locked_tcp_quat_xyzw
            target_tcp = self._clip_safety_box(target_tcp)
            target_tcp[3:7] = self.locked_tcp_quat_xyzw
            self.virtual_tcp_pose = target_tcp
        self._send_conrft_gripper_command(float(action7[6]))
        return target_tcp

    # ────────────────────────────────────────────────────────────────────
    # SpaceMouse: 6D velocity → ConRFT 7D delta-TCP action
    # ────────────────────────────────────────────────────────────────────
    def _teleop_to_conrft_action(self, expert_action: np.ndarray) -> np.ndarray:
        action6 = expert_action[:6].copy()
        action6[3:6] = 0.0
        action6[2] = -action6[2]
        action6[0] = -action6[0]
        if self.human_single_axis:
            mask_idx = int(np.argmax(np.abs(action6)))
            tmp = np.zeros_like(action6)
            tmp[mask_idx] = action6[mask_idx]
            action6 = tmp

        now = time.monotonic()
        dt = max(1e-4, min(now - self.last_human_time, DEFAULT_HUMAN_DT_MAX_S))
        self.last_human_time = now
        action6 = self._smooth_human_motion(action6, dt, now)

        action7 = np.zeros((7,), dtype=np.float64)
        action7[:3] = action6[:3] * self.human_max_linear * dt
        action7[3:6] = 0.0

        if expert_action.shape[0] > 6:
            if expert_action[6] < -0.5:
                self.manual_gripper_cmd = 0.0
                self.gripper_handoff_deadline = 0.0
                cprint("[Human] gripper close", "cyan")
                action7[6] = -1.0
            elif expert_action[6] > 0.5:
                self.manual_gripper_cmd = 1.0
                self.gripper_handoff_deadline = 0.0
                cprint("[Human] gripper open", "cyan")
                action7[6] = 1.0

        return action7

    def _refresh_manual_target_pose(self, anchor_to_policy_target: bool = False):
        if anchor_to_policy_target and self.virtual_tcp_pose is not None:
            tcp_pose = np.array(self.virtual_tcp_pose, dtype=np.float64)
            self.manual_target_q = None if self.virtual_q is None else np.array(self.virtual_q, dtype=np.float64).copy()
        else:
            tcp_pose = np.array(self.env.controller.get_tcp_pose(), dtype=np.float64)
            self.manual_target_q = np.array(self.env.controller.get_joint_position(), dtype=np.float64)
        self.locked_tcp_quat_xyzw = tcp_pose[3:7].copy()
        self.manual_target_pose = np.hstack(
            (tcp_pose[:3], _xyzw_to_wxyz(tcp_pose[3:7]))
        )
        if self.human_solver is not None:
            seed_q = self.manual_target_q
            if seed_q is None or not np.all(np.isfinite(seed_q)):
                seed_q = np.array(self.env.controller.get_joint_position())
            self.human_solver.configuration.q = np.array(seed_q, dtype=np.float64)
        self.last_human_time = time.monotonic()
        cprint(
            "[Human] manual anchor "
            f"source={'policy_target' if anchor_to_policy_target else 'robot'} "
            f"target_err_mm={np.round(self._target_err_to_real_mm(tcp_pose), 2).tolist()}",
            "cyan",
        )

    def _on_enter_human_mode(self):
        self.human_mode = True
        self.filtered_human_action6.fill(0.0)
        self.human_mode_enter_time = time.monotonic()
        self.last_human_activity_time = self.human_mode_enter_time
        self.inference_event.clear()
        self.inference_arrival_event.clear()
        if hasattr(self.AF_manager, "reset"):
            self.AF_manager.reset()
        self.policy_resync_ready = False
        self.policy_handoff_start_q = None
        self.last_sent_policy_q = None
        self._set_control_mode(CONTROL_MODE_HUMAN)
        cprint("[Human] Intervention ON", "yellow")

    def _on_exit_human_mode(self):
        self.human_mode = False
        self.gripper_handoff_deadline = 0.0
        self.filtered_human_action6.fill(0.0)
        self.inference_event.clear()
        self.inference_arrival_event.clear()
        if hasattr(self.AF_manager, "reset"):
            self.AF_manager.reset()
        self.policy_resync_ready = False
        self._request_new_policy_generation()
        self.inference_event.set()
        self._set_control_mode(CONTROL_MODE_POLICY)
        cprint("[Human] Intervention OFF; policy queue reset and fresh inference requested.", "cyan")

    def _start_policy_handoff(self):
        current_joint = np.asarray(self.env.get_current_joint(), dtype=np.float64)
        self.policy_handoff_start_q = current_joint[:7].copy()
        self.last_sent_policy_q = self.policy_handoff_start_q.copy()
        self.policy_handoff_start_time = time.monotonic()
        if self.policy_handoff_enable and self.policy_handoff_blend_s > 0.0:
            cprint(
                f"Policy handoff smoothing ON for {self.policy_handoff_blend_s:.2f}s "
                f"(max step {self.policy_handoff_max_joint_step:.3f} rad).",
                "cyan",
            )

    def _apply_policy_handoff_smoothing(self, applied_action: np.ndarray, source: str):
        if source != "policy":
            return applied_action
        now = time.monotonic()
        if not self.policy_handoff_enable or self.policy_handoff_start_q is None:
            self.policy_handoff_start_q = None
            self.last_sent_policy_q = applied_action[:7].copy()
            return applied_action
        elapsed = max(0.0, now - self.policy_handoff_start_time)
        in_blend_window = self.policy_handoff_blend_s > 0.0 and elapsed < self.policy_handoff_blend_s
        if self.policy_handoff_blend_s <= 0.0:
            blend = 1.0
        else:
            blend_t = min(1.0, elapsed / self.policy_handoff_blend_s)
            blend = blend_t * blend_t * (3.0 - 2.0 * blend_t)
        base_q = self.last_sent_policy_q
        if base_q is None:
            base_q = self.policy_handoff_start_q
        target_q = applied_action[:7].copy()
        if in_blend_window:
            target_q = (1.0 - blend) * self.policy_handoff_start_q + blend * target_q
        needs_step_limit = (
            self.policy_handoff_max_joint_step > 0.0
            and np.max(np.abs(target_q - base_q)) > self.policy_handoff_max_joint_step
        )
        if not in_blend_window and not needs_step_limit:
            self.policy_handoff_start_q = None
            self.last_sent_policy_q = applied_action[:7].copy()
            return applied_action
        smoothed = applied_action.copy()
        if self.policy_handoff_max_joint_step > 0.0:
            delta = np.clip(
                target_q - base_q,
                -self.policy_handoff_max_joint_step,
                self.policy_handoff_max_joint_step,
            )
            target_q = base_q + delta
        smoothed[:7] = target_q
        self.last_sent_policy_q = target_q.copy()
        return smoothed

    def _start_gripper_handoff(self, current_gripper_cmd: float):
        self.manual_gripper_cmd = float(current_gripper_cmd)
        self.gripper_handoff_locked_cmd = float(current_gripper_cmd)
        self.gripper_handoff_deadline = time.monotonic() + self.gripper_handoff_delay_s

    def _gripper_handoff_active(self) -> bool:
        return time.monotonic() < self.gripper_handoff_deadline

    def _current_human_transition_gain(self, now: float | None = None) -> float:
        if now is None:
            now = time.monotonic()
        elapsed = max(0.0, now - self.human_mode_enter_time)
        if elapsed < self.human_transition_freeze_s:
            return 0.0
        if self.human_transition_ramp_s <= 0.0:
            return 1.0
        ramp_t = min(1.0, (elapsed - self.human_transition_freeze_s) / self.human_transition_ramp_s)
        return ramp_t * ramp_t * (3.0 - 2.0 * ramp_t)

    def _smooth_human_motion(self, action6, dt, now):
        alpha = 1.0 - np.exp(-dt / self.human_action_filter_tau_s)
        self.filtered_human_action6 = (
            (1.0 - alpha) * self.filtered_human_action6 + alpha * action6
        )
        smoothed = self.filtered_human_action6.copy()
        gain = self._current_human_transition_gain(now)
        if gain <= 0.0:
            return np.zeros_like(smoothed)
        return smoothed * gain

    def _read_current_gripper_cmd(self) -> float:
        return 1.0 if self.env.get_current_joint()[-1] >= 20 else 0.0

    def _configure_reset_impedance(self):
        if hasattr(self.env.controller, "set_impedance"):
            try:
                self.env.controller.set_impedance(K=DEFAULT_RESET_IMPEDANCE_K)
                cprint(f"[Reset] set_impedance(K={DEFAULT_RESET_IMPEDANCE_K})", "green")
            except Exception as exc:  # noqa: BLE001
                cprint(f"[Reset] set_impedance failed: {exc!r}", "yellow")

    def _prepare_reset_control(self, label: str):
        cprint(f"[{label}] prepare reset: start_joint_impedance_control -> hold current q -> open_gripper", "cyan")
        before_q = np.asarray(self.env.controller.get_joint_position(), dtype=np.float64)
        before_tcp = np.asarray(self.env.controller.get_tcp_pose(), dtype=np.float64)
        cprint(
            f"[{label}] before reset q={np.round(before_q, 4).tolist()} "
            f"tcp={np.round(before_tcp, 4).tolist()}",
            "cyan",
        )
        self.env.controller.start_joint_impedance_control()
        # Seed the controller with the current joint target before streaming the
        # TCP reset path, without moving through HOME.
        self.env.controller.set_joint_target_positions(before_q)
        self._configure_reset_impedance()
        hold_deadline = time.monotonic() + DEFAULT_RESET_CURRENT_Q_HOLD_S
        hold_period_s = 1.0 / max(float(self.control_frequency), 1.0)
        while time.monotonic() < hold_deadline:
            self.env.controller.set_joint_target_positions(before_q)
            time.sleep(hold_period_s)
        self.env.controller.open_gripper()
        self.env.gripper = 40.0
        self.env.last_gripper_cmd = 1
        after_q = np.asarray(self.env.controller.get_joint_position(), dtype=np.float64)
        after_tcp = np.asarray(self.env.controller.get_tcp_pose(), dtype=np.float64)
        cprint(
            f"[{label}] control ready q={np.round(after_q, 4).tolist()} "
            f"tcp={np.round(after_tcp, 4).tolist()}",
            "green",
        )
        self._refresh_policy_tcp_from_robot()
        self._refresh_ik_from_current()
        if self.human_solver is not None:
            self.human_solver.configuration.q = np.array(self.env.controller.get_joint_position())

    def _enter_joint_impedance_at_q(self, target_q: np.ndarray, label: str):
        self.env.controller.start_joint_impedance_control()
        self.env.controller.set_joint_target_positions(target_q)
        self._configure_reset_impedance()
        hold_period_s = 1.0 / max(float(self.control_frequency), 1.0)
        hold_deadline = time.monotonic() + DEFAULT_RESET_CURRENT_Q_HOLD_S
        while time.monotonic() < hold_deadline:
            self.env.controller.set_joint_target_positions(target_q)
            time.sleep(hold_period_s)
        after_q = np.asarray(self.env.controller.get_joint_position(), dtype=np.float64)
        after_tcp = np.asarray(self.env.controller.get_tcp_pose(), dtype=np.float64)
        cprint(
            f"[{label}] impedance ready q={np.round(after_q, 4).tolist()} "
            f"tcp={np.round(after_tcp, 4).tolist()}",
            "green",
        )

    def _settle_after_reset_like_conrft(self, label: str):
        if self.reset_settle_s <= 0.0:
            return
        start_tcp = np.asarray(self.env.controller.get_tcp_pose(), dtype=np.float64)
        cprint(
            f"[{label}] settle {self.reset_settle_s:.1f}s like conrft before episode start; "
            "background TCP backend holds RESET_POSE",
            "cyan",
        )
        time.sleep(self.reset_settle_s)
        after_tcp = np.asarray(self.env.controller.get_tcp_pose(), dtype=np.float64)
        cprint(
            f"[{label}] settle done tcp={np.round(after_tcp, 4).tolist()} "
            f"delta_mm={np.round((after_tcp[:3] - start_tcp[:3]) * 1000.0, 2).tolist()}",
            "green",
        )

    def _publish_reset_tcp_trajectory(self, reset_pose_7d: np.ndarray, label: str):
        real_start_tcp = np.asarray(self.env.controller.get_tcp_pose(), dtype=np.float64)
        with self.barrier_lock:
            start_tcp = self._tcp_pose_to_xyzw(self.safety_barrier_pose)
            if start_tcp is None:
                start_tcp = self._tcp_pose_to_xyzw(self.virtual_tcp_pose)
        if start_tcp is None:
            start_tcp = real_start_tcp.copy()
        start_tcp[3:7] = self.locked_tcp_quat_xyzw
        target_tcp = np.asarray(reset_pose_7d, dtype=np.float64).copy()
        target_tcp[3:7] = self.locked_tcp_quat_xyzw

        distance = float(np.linalg.norm(target_tcp[:3] - start_tcp[:3]))
        steps = max(1, int(np.ceil(distance / DEFAULT_RESET_TCP_STEP_M)))
        period_s = 1.0 / max(float(self.control_frequency), 1.0)
        cprint(
            f"[{label}] TCP reset trajectory distance_mm={distance * 1000.0:.1f} "
            f"steps={steps} period={period_s * 1000.0:.1f}ms "
            f"target_minus_real_start_mm={np.round((start_tcp[:3] - real_start_tcp[:3]) * 1000.0, 2).tolist()}",
            "cyan",
        )
        with self.barrier_lock:
            self.virtual_tcp_pose = start_tcp.copy()
            self.safety_barrier_pose = start_tcp.copy()
        for idx in range(steps + 1):
            t = idx / steps
            u = t * t * (3.0 - 2.0 * t)
            step_tcp = start_tcp.copy()
            step_tcp[:3] = start_tcp[:3] + (target_tcp[:3] - start_tcp[:3]) * u
            step_tcp[3:7] = self.locked_tcp_quat_xyzw
            with self.barrier_lock:
                self.virtual_tcp_pose = step_tcp
            time.sleep(period_s)
        with self.barrier_lock:
            self.virtual_tcp_pose = target_tcp.copy()
        after_tcp = np.asarray(self.env.controller.get_tcp_pose(), dtype=np.float64)
        cprint(
            f"[{label}] TCP reset trajectory published; "
            f"real_tcp_delta_mm={np.round((after_tcp[:3] - real_start_tcp[:3]) * 1000.0, 2).tolist()}",
            "green",
        )

    def _move_to_reset_q_like_conrft(self, target_q: np.ndarray, label: str):
        cprint(
            f"[{label}] slow joint-impedance interpolation to reset_q "
            f"(speed={self.reset_joint_speed_rad_s:.3f} rad/s, no HOME target)",
            "cyan",
        )
        current_q = np.asarray(self.env.controller.get_joint_position(), dtype=np.float64)
        target_q = np.asarray(target_q, dtype=np.float64)
        delta = float(np.max(np.abs(target_q - current_q)))
        move_s = max(delta / self.reset_joint_speed_rad_s, DEFAULT_RESET_MIN_MOVE_S)
        period_s = 1.0 / max(float(self.control_frequency), 1.0)
        steps = max(1, int(np.ceil(move_s / period_s)))
        start_tcp = np.asarray(self.env.controller.get_tcp_pose(), dtype=np.float64)
        for idx in range(steps + 1):
            t = idx / steps
            # Smoothstep avoids a velocity discontinuity at reset start/end.
            u = t * t * (3.0 - 2.0 * t)
            step_q = current_q + (target_q - current_q) * u
            self.env.controller.set_joint_target_positions(step_q)
            time.sleep(period_s)
        after_tcp = np.asarray(self.env.controller.get_tcp_pose(), dtype=np.float64)
        cprint(
            f"[{label}] slow move done duration={move_s:.2f}s "
            f"tcp_delta_mm={np.round((after_tcp[:3] - start_tcp[:3]) * 1000.0, 2).tolist()}",
            "green",
        )

    def _read_human_intervention(self):
        if self.human_intervention is None:
            return np.zeros((7,), dtype=np.float32), False, False
        current_gripper_cmd = self.manual_gripper_cmd if self.human_mode else self._read_current_gripper_cmd()
        if not self.human_mode:
            self.manual_gripper_cmd = current_gripper_cmd
        neutral_action = np.zeros((self.action_dim,), dtype=np.float32)
        _, replaced = self.human_intervention.action(
            neutral_action, current_gripper_cmd=current_gripper_cmd,
        )
        expert_action = self.human_intervention.last_expert_a.copy()
        active = self._expert_action_is_active(expert_action)
        if active:
            self.last_human_activity_time = time.monotonic()
        return expert_action, replaced, active

    def _expert_action_is_active(self, expert_action) -> bool:
        motion = np.linalg.norm(expert_action[:6]) > self.human_intervention.eps
        gripper = expert_action.shape[0] > 6 and abs(float(expert_action[6])) > 0.5
        return bool(motion or gripper)

    def _poll_human_takeover(self) -> bool:
        if not self.enable_human_intervention or self._get_control_mode() != CONTROL_MODE_POLICY:
            return False
        expert_action, replaced, active = self._read_human_intervention()
        if not replaced:
            return False
        self._on_enter_human_mode()
        return True

    def _select_action(self, policy_action):
        if not self.enable_human_intervention:
            return policy_action, "policy", False, np.zeros((7,), dtype=np.float32)
        expert_action, replaced, active = self._read_human_intervention()
        if replaced:
            if not self.human_mode:
                self._on_enter_human_mode()
            manual_action = self._teleop_to_conrft_action(expert_action)
            return manual_action, "human", True, expert_action
        if self.human_mode:
            self._on_exit_human_mode()
        return policy_action, "policy", False, expert_action

    # ────────────────────────────────────────────────────────────────────
    # Reset to RESET_POSE (TCP, verified reachable)
    # ────────────────────────────────────────────────────────────────────
    def _go_to_reset_pose(self):
        """Reset by publishing an interpolated TCP target trajectory to the backend."""
        cprint("[Reset] publish interpolated TCP targets to RESET_POSE", "cyan")
        before_tcp = np.asarray(self.env.controller.get_tcp_pose(), dtype=np.float64)
        cprint(
            f"[Reset] before reset tcp={np.round(before_tcp, 4).tolist()}",
            "cyan",
        )

        reset_euler = RESET_POSE.copy()
        reset_quat = Rotation.from_euler("xyz", reset_euler[3:]).as_quat()
        reset_pose_7d = np.concatenate([reset_euler[:3], reset_quat])
        # Safety-clip RESET_POSE into the workspace box (idempotent if already
        # inside, but guards against the constant being edited by mistake).
        reset_pose_7d = self._clip_safety_box(reset_pose_7d)
        self.locked_tcp_quat_xyzw = reset_pose_7d[3:7].copy()
        cprint(
            f"[Reset] target TCP (xyzw): "
            f"pos={reset_pose_7d[:3].round(3).tolist()} quat={reset_pose_7d[3:].round(3).tolist()}",
            "cyan",
        )
        self._start_conrft_tcp_control("Reset")
        self._publish_reset_tcp_trajectory(reset_pose_7d, "Reset")
        self._settle_after_reset_like_conrft("Reset")
        if self.human_solver is not None:
            self.human_solver.configuration.q = np.array(self.env.controller.get_joint_position())

    # ────────────────────────────────────────────────────────────────────
    # Episode lifecycle
    # ────────────────────────────────────────────────────────────────────
    def _episode_elapsed(self) -> float:
        if self.current_episode_start_time is None:
            return 0.0
        return time.monotonic() - self.current_episode_start_time

    def _episode_step_limit_reached(self) -> bool:
        return self.max_episode_steps > 0 and self.current_episode_step_count >= self.max_episode_steps

    def _handle_step_limit_if_needed(self) -> bool:
        if not self._episode_step_limit_reached():
            return False
        cprint(
            f"[Episode] step limit reached: "
            f"{self.current_episode_step_count}/{self.max_episode_steps}",
            "yellow",
        )
        self._finalize_episode(success=False, timeout=True)
        self._reset_after_episode(success=False, timeout=True, reason="STEP_LIMIT")
        return True

    def _reset_runtime_state(self):
        self.current_episode_steps = []
        self.current_episode_start_time = time.monotonic()
        self.current_episode_step_count = 0
        self.current_episode_write_idx = 0
        self.current_episode_idx = self.episode_counters["success"] + self.episode_counters["fail"]
        self.success_requested = False

    def _start_episode(self):
        self._reset_runtime_state()
        if self.record_trajectory:
            self.active_episode_dir = os.path.join(self.record_root, "__active_episode")
            if os.path.exists(self.active_episode_dir):
                shutil.rmtree(self.active_episode_dir)
            os.makedirs(self.active_episode_dir, exist_ok=True)
        if hasattr(self.AF_manager, "reset"):
            self.AF_manager.reset()
        self.inference_arrival_event.clear()
        self.policy_resync_ready = False
        self._set_control_mode(CONTROL_MODE_POLICY)
        self._request_new_policy_generation()
        self.inference_event.set()

    def _hold_current_pose_with_banner(self, title, duration_s, footer="", background_color=(255, 255, 255), subtitle=""):
        if duration_s <= 0.0:
            return
        self._freeze_virtual_tcp_at_backend_target(title)
        self._write_policy_state_to_shm()
        time.sleep(duration_s)

    def _run_finish_confirmation_window(self) -> bool:
        self.inference_event.clear()
        self.inference_arrival_event.clear()
        if hasattr(self.AF_manager, "reset"):
            self.AF_manager.reset()
        self.human_mode = False
        self.gripper_handoff_deadline = 0.0
        self.manual_gripper_cmd = 1.0
        self._freeze_virtual_tcp_at_backend_target("Finish")
        self._send_conrft_gripper_command(1.0)
        last_left = last_right = False
        if self.human_intervention is not None:
            last_left, last_right = self.human_intervention.get_button_states()
        cprint("Finish pending. Left button => success, right button => fail.", "yellow")
        while True:
            if self.human_intervention is not None:
                left, right = self.human_intervention.get_button_states()
                if left and not last_left:
                    return True
                if right and not last_right:
                    return False
                last_left, last_right = left, right
            time.sleep(1.0 / max(float(self.control_frequency), 1.0))

    def _handle_finish_request_if_any(self) -> bool:
        if not self._consume_success_request():
            return False
        success = self._run_finish_confirmation_window()
        self._finalize_episode(success=success, timeout=False)
        self._reset_after_episode(success=success, timeout=False)
        return True

    def _reset_after_episode(self, success: bool, timeout: bool, reason: str | None = None):
        status = "SUCCESS" if success else "TIMEOUT_FAIL" if timeout else "FAIL"
        if reason:
            status = f"{status}:{reason}"
        cprint(f"Episode end: {status}", "cyan")
        self.inference_event.clear()
        self.inference_arrival_event.clear()
        if hasattr(self.AF_manager, "reset"):
            self.AF_manager.reset()
        if self.human_mode:
            self.human_mode = False
        self.gripper_handoff_deadline = 0.0
        self._hold_current_pose_with_banner(
            title=status, duration_s=self.reset_sleep_s,
            background_color=(120, 220, 120) if success else (120, 120, 255) if timeout else (255, 210, 120),
        )
        # Physical reset to RESET_POSE by retargeting the ConRFT TCP backend.
        self._go_to_reset_pose()
        if self.human_solver is not None:
            self.human_solver.configuration.q = np.array(self.env.controller.get_joint_position())
        # Start a fresh episode
        self._start_episode()

    def _finalize_episode(self, success: bool, timeout: bool):
        self._flush_episode_steps(success=success, timeout=timeout)
        self.current_episode_steps = []

    def _write_policy_state_to_shm(self):
        if hasattr(self, "shm_joint_position"):
            self.shm_joint_position.write_array(self._get_policy_observation_state())

    def _append_trajectory_step(self, state_data, action_data, intervention_data, images):
        if not self.record_trajectory or self.write_queue is None or self.active_episode_dir is None:
            return
        second = int(time.perf_counter() - self.record_global_start)
        idx_name = f"{second}_{self.current_episode_write_idx}"
        self.current_episode_write_idx += 1
        self.write_queue.put((state_data, os.path.join(self.active_episode_dir, "STATE", f"{idx_name}.pkl")))
        self.write_queue.put((action_data, os.path.join(self.active_episode_dir, "ACTION", f"{idx_name}.pkl")))
        self.write_queue.put((intervention_data, os.path.join(self.active_episode_dir, "INTERVENTION", f"{idx_name}.pkl")))
        if images is not None:
            for i, sub in enumerate(["CAM_L515", "CAM_D405_front", "CAM_D405_side"]):
                self.write_queue.put((images[i], os.path.join(self.active_episode_dir, sub, f"{idx_name}.pkl")))
        self.current_episode_steps.append({"idx_name": idx_name})

    def _flush_episode_steps(self, success: bool, timeout: bool):
        if self.write_queue is not None:
            self.write_queue.join()
        if not self.record_trajectory or len(self.current_episode_steps) == 0:
            if self.active_episode_dir is not None and os.path.exists(self.active_episode_dir):
                shutil.rmtree(self.active_episode_dir)
            self.active_episode_dir = None
            return
        outcome = "success" if success else "fail"
        target_root = self.success_root if success else self.fail_root
        if target_root is None:
            shutil.rmtree(self.active_episode_dir)
            self.active_episode_dir = None
            return
        os.makedirs(target_root, exist_ok=True)
        episode_idx = self.episode_counters[outcome]
        self.episode_counters[outcome] += 1
        final_episode_dir = os.path.join(target_root, f"{episode_idx}")
        if os.path.exists(final_episode_dir):
            shutil.rmtree(final_episode_dir)
        shutil.move(self.active_episode_dir, final_episode_dir)
        self.active_episode_dir = None

    def _collect_record_images(self):
        if not self.record_images:
            return None
        camera_data = []
        for suffix in ["cam_0", "cam_1", "cam_2"]:
            cam = self.pi0_inferencer_instance._camera_map.get(suffix)
            if cam is None:
                continue
            color, depth = cam.get_next_frame()
            camera_data.append(
                CameraData(
                    color_image=color.copy(),
                    depth_image=None if depth is None else depth.copy(),
                    DeviceTimestamp=0.0,
                    HostTimestamp=time.perf_counter() - self.record_global_start,
                )
            )
        return camera_data

    # ────────────────────────────────────────────────────────────────────
    # Execute one action step
    # ────────────────────────────────────────────────────────────────────
    def _execute_and_record_action(
        self,
        policy_action,
        applied_action,
        source,
        intervened,
        expert_action,
        step_start_time: float | None = None,
    ):
        if step_start_time is None:
            step_start_time = time.perf_counter()
        applied_action = np.asarray(applied_action, dtype=np.float64)
        if applied_action.shape[0] < 7:
            cprint("Danger Move!!! ConRFT action must be 7D.", "red")
            return False
        raw_debug_action = policy_action
        applied_action[:3] = np.clip(
            applied_action[:3],
            -self.policy_tcp_linear_step,
            self.policy_tcp_linear_step,
        )
        applied_action[3:6] = 0.0
        target_tcp = self._conrft_step_action(applied_action)
        self.current_episode_step_count += 1
        self._queue_step_debug(raw_debug_action, applied_action, source, step_start_time)

        if self.record_trajectory and (self.record_all_steps or intervened):
            try:
                robot_state = self.env.controller.robot.states()
                gripper_state = self.env.controller.get_gripper_state()
                state_array = np.hstack(
                    [
                        robot_state.q.copy(),
                        [gripper_state],
                        robot_state.dq.copy(),
                        robot_state.tau.copy(),
                        robot_state.tau_ext.copy(),
                        robot_state.tcp_pose.copy(),
                        robot_state.tcp_vel.copy(),
                        robot_state.ext_wrench_in_tcp.copy(),
                        robot_state.ext_wrench_in_world.copy(),
                    ],
                    dtype=np.float64,
                )
                state_data = get_mix_data(state_array)
                tcp_pose_xyzw = np.array(self.env.controller.get_tcp_pose(), dtype=np.float64).tolist()
                target_q = (
                    self.virtual_q.copy()
                    if self.virtual_q is not None
                    else np.asarray(self.env.controller.get_joint_position(), dtype=np.float64)
                )
                action_data = ActionData(
                    q=target_q.tolist(),
                    pose=target_tcp.tolist(),
                    gripper_action=[float(applied_action[6])],
                    source=source,
                    HostTimestamp=time.perf_counter(),
                )
                intervention_data = InterventionData(
                    HostTimestamp=time.perf_counter(),
                    source=source,
                    left=bool(self.human_intervention.left) if self.human_intervention else False,
                    right=bool(self.human_intervention.right) if self.human_intervention else False,
                    intervened=intervened,
                    policy_action=policy_action.tolist(),
                    applied_action=applied_action.tolist(),
                    expert_action=[],
                )
                images = self._collect_record_images()
                self._append_trajectory_step(state_data, action_data, intervention_data, images)
            except Exception as e:
                cprint(f"[Record] {e}", "red")
        return True

    def _run_human_control_cycle(self) -> bool:
        expert_action, replaced, active = self._read_human_intervention()
        if not replaced:
            self._on_exit_human_mode()
            return True
        manual_action = self._teleop_to_conrft_action(expert_action)
        ok = self._execute_and_record_action(
            policy_action=self.last_policy_action.copy(),
            applied_action=manual_action,
            source="human",
            intervened=True,
            expert_action=expert_action,
        )
        if not ok:
            return False
        if active:
            return True
        if time.monotonic() - self.last_human_activity_time >= self.human_exit_quiet_s:
            self._on_exit_human_mode()
        return True

    def _run_policy_resync(self) -> bool:
        self._freeze_virtual_tcp_at_backend_target("PolicyResync")
        self._write_policy_state_to_shm()
        end_time = time.monotonic() + self.policy_resync_hold_s
        while time.monotonic() < end_time:
            time.sleep(min(1.0 / max(float(self.control_frequency), 1.0), max(0.0, end_time - time.monotonic())))
        if hasattr(self.AF_manager, "reset"):
            self.AF_manager.reset()
        self.inference_event.clear()
        self.inference_arrival_event.clear()
        self.policy_resync_ready = False
        self._request_new_policy_generation()
        self.inference_event.set()
        cprint(f"Policy resync requested generation {self.active_policy_generation}.", "cyan")
        while not self.policy_resync_ready:
            if self._episode_elapsed() >= self.max_episode_duration_s:
                self._finalize_episode(success=False, timeout=True)
                self._reset_after_episode(success=False, timeout=True)
                return False
            time.sleep(1 / DEFAULT_ACTION_WAIT_HZ)
        return True

    # ────────────────────────────────────────────────────────────────────
    # Helper background threads
    # ────────────────────────────────────────────────────────────────────
    def joint_position_helper(self):
        while True:
            start = time.time()
            if hasattr(self, "shm_joint_position"):
                self.shm_joint_position.write_array(self._get_policy_observation_state())
            time.sleep(max(0, 1 / DEFAULT_JOINT_HELPER_HZ - (time.time() - start)))

    def inference_result_helper(self):
        shm = SharedMemoryWrapper(
            shape=(self.action_horizon, self.action_dim),
            dtype=np.float32,
            shm_name="pi05_inference_result",
            create=False,
        )
        first = True
        while True:
            start = time.time()
            if self.inference_arrival_event.is_set():
                if first:
                    self.last_arrival_time = time.time()
                    first = False
                else:
                    self.time_elapsed = time.time() - self.last_arrival_time
                    self.last_arrival_time = time.time()
                result_generation = self._latest_result_generation()
                mode = self._get_control_mode()
                if self.drop_stale_policy_chunks and mode == CONTROL_MODE_HUMAN:
                    if hasattr(self.AF_manager, "reset"):
                        self.AF_manager.reset()
                    self.inference_arrival_event.clear()
                    continue
                if self.drop_stale_policy_chunks and result_generation < self.active_policy_generation:
                    self.inference_arrival_event.clear()
                    continue
                if mode == CONTROL_MODE_POLICY_RESYNC and result_generation != self.active_policy_generation:
                    self.inference_arrival_event.clear()
                    continue
                self.AF_manager.update_timing(self.last_arrival_time)
                action_chunk = shm.read_array()
                self._maybe_print_policy_chunk_debug(action_chunk, result_generation)
                if isinstance(self.AF_manager, RTCStrategy) and self.AF_manager.update_action():
                    self.AF_manager.record_action(action=action_chunk)
                    self.inference_arrival_event.clear()
                elif not isinstance(self.AF_manager, RTCStrategy):
                    self.AF_manager.record_action(action=action_chunk)
                    self.inference_arrival_event.clear()
                else:
                    time.sleep(max(0, 1 / DEFAULT_INFERENCE_RESULT_HELPER_HZ - (time.time() - start)))
                    continue
                if mode == CONTROL_MODE_POLICY_RESYNC:
                    self.policy_resync_ready = True
                    self._set_control_mode(CONTROL_MODE_POLICY)
                    cprint(f"Policy resync accepted generation {result_generation}.", "cyan")
            time.sleep(max(0, 1 / DEFAULT_INFERENCE_RESULT_HELPER_HZ - (time.time() - start)))

    # ────────────────────────────────────────────────────────────────────
    # Main loop
    # ────────────────────────────────────────────────────────────────────
    def main_loop(self):
        try:
            self.pi0_inferencer_instance.start_inference()
            time.sleep(DEFAULT_INFERENCE_BOOT_WAIT_S)
            print("Waiting for model to be prepared...", end="")
            while not self.model_prepared_event.is_set():
                proc = getattr(self.pi0_inferencer_instance, "_proc", None)
                if proc is not None and not proc.is_alive():
                    raise RuntimeError(
                        f"Inference process exited before model was prepared "
                        f"(exitcode={proc.exitcode}). Check camera/model initialization logs above."
                    )
                print(".", end="", flush=True)
                time.sleep(DEFAULT_MODEL_PREPARE_POLL_S)
            self.inference_result_helper_thread.start()
            self.shm_joint_position = SharedMemoryWrapper(
                shape=(self.state_dim,), dtype=np.float32,
                shm_name="pi05_joint_position", create=False,
            )
            self._write_policy_state_to_shm()
            self.joint_position_helper_thread.start()
            print()

            input(
                "Press Enter to start PI05 "
                "(SpaceMouse right = finish/success, left = gripper toggle)..."
            )
            self._setup_keyboard_listener()

            cprint(
                "[Manager] Initial reset to RESET_POSE "
                "(ConRFT TCP backend; no joint-position reset)...",
                "cyan",
            )
            self._refresh_policy_tcp_from_robot(lock_current_orientation=True)
            self._refresh_ik_from_current()
            self._start_conrft_tcp_control(
                "Initial",
                seed_q=np.asarray(self.env.controller.get_joint_position(), dtype=np.float64),
            )
            self._go_to_reset_pose()
            if self.human_solver is not None:
                self.human_solver.configuration.q = np.array(self.env.controller.get_joint_position())
            self._start_episode()

            last_time = time.time()
            cnt = 0
            while True:
                start = time.time()
                step_start_perf = time.perf_counter()
                if self._handle_finish_request_if_any():
                    last_time = time.time()
                    cnt = 0
                    continue
                if self._handle_step_limit_if_needed():
                    last_time = time.time()
                    cnt = 0
                    continue
                if self._episode_elapsed() >= self.max_episode_duration_s:
                    self._finalize_episode(success=False, timeout=True)
                    self._reset_after_episode(success=False, timeout=True)
                    last_time = time.time()
                    cnt = 0
                    continue

                mode = self._get_control_mode()
                if mode == CONTROL_MODE_HUMAN:
                    self._run_human_control_cycle()
                    if self._handle_step_limit_if_needed():
                        last_time = time.time()
                        cnt = 0
                        continue
                    cnt += 1
                    time.sleep(max(0, 1 / self.control_frequency - (time.time() - start)))
                    self._flush_pending_step_debug()
                    if abs(time.time() - last_time) >= DEFAULT_STATUS_PRINT_PERIOD_S:
                        remain = max(0.0, self.max_episode_duration_s - self._episode_elapsed())
                        cprint(
                            f"FPS: {cnt} | MODE: {mode} | REMAIN: {remain:.1f}s "
                            f"| STEP: {self.current_episode_step_count}/{self.max_episode_steps}",
                            "green",
                        )
                        cnt = 0
                        last_time = time.time()
                    continue
                if mode == CONTROL_MODE_POLICY_RESYNC:
                    self._run_policy_resync()
                    last_time = time.time()
                    cnt = 0
                    continue
                if self._poll_human_takeover():
                    continue

                # POLICY path: wait for action
                action = None
                while True:
                    if self._handle_finish_request_if_any():
                        action = None
                        break
                    if self._handle_step_limit_if_needed():
                        action = None
                        break
                    if self._episode_elapsed() >= self.max_episode_duration_s:
                        self._finalize_episode(success=False, timeout=True)
                        self._reset_after_episode(success=False, timeout=True)
                        action = None
                        break
                    if self._poll_human_takeover():
                        action = None
                        break
                    flag, action = self.AF_manager.get_action()
                    if isinstance(self.AF_manager, RTCStrategy) and self.AF_manager.new_inference():
                        self.inference_event.set()
                    if not flag or len(action) == 0:
                        time.sleep(1 / DEFAULT_ACTION_WAIT_HZ)
                        continue
                    break
                if action is None:
                    continue

                policy_action = np.array(action, dtype=np.float64)
                self.last_policy_action = policy_action.copy()

                policy_conrft_action = self._policy_to_conrft_action(policy_action)
                applied_action, source, intervened, expert_action = self._select_action(policy_conrft_action)

                if self._handle_finish_request_if_any():
                    last_time = time.time()
                    cnt = 0
                    continue
                if not self._execute_and_record_action(
                    policy_action=policy_action,
                    applied_action=applied_action,
                    source=source,
                    intervened=intervened,
                    expert_action=expert_action,
                    step_start_time=step_start_perf,
                ):
                    self._finalize_episode(success=False, timeout=False)
                    self._reset_after_episode(success=False, timeout=False)
                    last_time = time.time()
                    cnt = 0
                    continue
                if self._handle_step_limit_if_needed():
                    last_time = time.time()
                    cnt = 0
                    continue

                cnt += 1
                time.sleep(max(0, 1 / self.control_frequency - (time.time() - start)))
                self._flush_pending_step_debug()
                if abs(time.time() - last_time) >= DEFAULT_STATUS_PRINT_PERIOD_S:
                    remain = max(0.0, self.max_episode_duration_s - self._episode_elapsed())
                    cprint(
                        f"FPS: {cnt} | MODE: {mode} | REMAIN: {remain:.1f}s "
                        f"| STEP: {self.current_episode_step_count}/{self.max_episode_steps}",
                        "green",
                    )
                    cnt = 0
                    last_time = time.time()
        except KeyboardInterrupt:
            cprint("\n[Manager] Keyboard interrupt.", "yellow")
        except Exception as e:
            cprint(f"[Manager] Error: {e}", "red")
            import traceback
            traceback.print_exc()
        finally:
            self.cleanup()

    # ────────────────────────────────────────────────────────────────────
    # Cleanup
    # ────────────────────────────────────────────────────────────────────
    def _signal_handler(self, signum, frame):
        cprint(f"\n[Manager] Signal {signum}, shutting down...", "yellow")
        self.cleanup()
        sys.exit(0)

    def cleanup(self):
        if self._cleaned_up:
            return
        self._cleaned_up = True
        cprint("[Manager] Shutting down...", "yellow")

        if hasattr(self, "inference_event"):
            self.inference_event.clear()

        try:
            self._stop_conrft_tcp_control()
        except Exception:
            pass

        if getattr(self, "keyboard_listener", None) is not None:
            try:
                self.keyboard_listener.stop()
            except Exception:
                pass

        if getattr(self, "stdin_fd", None) is not None and getattr(self, "stdin_old_settings", None) is not None:
            try:
                termios.tcsetattr(self.stdin_fd, termios.TCSADRAIN, self.stdin_old_settings)
            except Exception:
                pass

        write_queue = getattr(self, "write_queue", None)
        if write_queue is not None:
            for _ in getattr(self, "writer_threads", []):
                write_queue.put(STOP_SIGNAL)
            write_queue.join()

        pi = getattr(self, "pi0_inferencer_instance", None)
        if pi is not None and hasattr(pi, "_proc") and pi._proc.is_alive():
            pi._proc.terminate()
            pi._proc.join(timeout=5)
            if pi._proc.is_alive():
                pi._proc.kill()
        if pi is not None:
            pi.cleanup()
        cprint("[Manager] Cleanup done.", "green")


# =============================================================================
# CLI
# =============================================================================
def parse_args():
    p = argparse.ArgumentParser(description="PI05 SFT Deployment on Flexiv (loy-framework)")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--config", type=str, required=True)
    p.add_argument("--task", type=str, default=None)
    p.add_argument("--fusion_type", type=str, default="TE", choices=["TE", "STE", "RAE", "RTC", "NO", "CHUNK"])
    p.add_argument("--use_cfntts", type=str2bool, nargs="?", const=True, default=False)
    p.add_argument("--use_opt_tts", type=str2bool, nargs="?", const=True, default=False)
    p.add_argument("--video_recording", type=str2bool, nargs="?", const=True, default=False)
    p.add_argument("--enable_human_intervention", type=str2bool, nargs="?", const=True, default=True)
    p.add_argument("--human_eps", type=float, default=DEFAULT_HUMAN_EPS)
    p.add_argument("--human_action_indices", type=str, default=None)
    p.add_argument("--human_max_linear", type=float, default=DEFAULT_HUMAN_MAX_LINEAR)
    p.add_argument("--human_max_angular", type=float, default=DEFAULT_HUMAN_MAX_ANGULAR)
    p.add_argument("--human_single_axis", type=str2bool, nargs="?", const=True, default=DEFAULT_HUMAN_SINGLE_AXIS)
    p.add_argument("--policy_tcp_linear_step", type=float, default=DEFAULT_POLICY_TCP_LINEAR_STEP)
    p.add_argument("--policy_tcp_angular_step", type=float, default=DEFAULT_POLICY_TCP_ANGULAR_STEP)
    p.add_argument("--policy_action_filter_tau_s", type=float, default=DEFAULT_POLICY_ACTION_FILTER_TAU_S)
    p.add_argument("--policy_debug_every_steps", type=int, default=DEFAULT_POLICY_DEBUG_EVERY_STEPS)
    p.add_argument("--policy_handoff_blend_s", type=float, default=DEFAULT_POLICY_HANDOFF_BLEND_S)
    p.add_argument("--policy_handoff_max_joint_step", type=float, default=DEFAULT_POLICY_HANDOFF_MAX_JOINT_STEP)
    p.add_argument("--max_episode_duration_s", type=float, default=DEFAULT_EPISODE_TIMEOUT_S)
    p.add_argument("--max_episode_steps", type=int, default=DEFAULT_MAX_EPISODE_STEPS)
    p.add_argument("--reset_sleep_s", type=float, default=DEFAULT_RESET_SLEEP_S)
    p.add_argument("--reset_settle_s", type=float, default=DEFAULT_RESET_SETTLE_S)
    p.add_argument("--reset_joint_speed_rad_s", type=float, default=DEFAULT_RESET_JOINT_SPEED_RAD_S)
    p.add_argument("--success_hold_s", type=float, default=DEFAULT_SUCCESS_HOLD_S)
    p.add_argument("--record_trajectory", type=str2bool, nargs="?", const=True, default=False)
    p.add_argument("--record_all_steps", type=str2bool, nargs="?", const=True, default=False)
    p.add_argument("--record_images", type=str2bool, nargs="?", const=True, default=False)
    p.add_argument("--record_root", type=str, default="/home/dx/jy/rl_token_pi/deploy_human_traj")
    p.add_argument("--record_dataset_name", type=str, default=None)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    manager = PI05DeployManager(
        checkpoint_dir=args.checkpoint,
        config_path=args.config,
        task=args.task,
        fusion_type=args.fusion_type,
        use_cfntts=args.use_cfntts,
        use_opt_tts=args.use_opt_tts,
        video_recording=args.video_recording,
        enable_human_intervention=args.enable_human_intervention,
        human_eps=args.human_eps,
        human_action_indices=_parse_indices(args.human_action_indices),
        human_max_linear=args.human_max_linear,
        human_max_angular=args.human_max_angular,
        human_single_axis=args.human_single_axis,
        policy_tcp_linear_step=args.policy_tcp_linear_step,
        policy_tcp_angular_step=args.policy_tcp_angular_step,
        policy_action_filter_tau_s=args.policy_action_filter_tau_s,
        policy_debug_every_steps=args.policy_debug_every_steps,
        policy_handoff_blend_s=args.policy_handoff_blend_s,
        policy_handoff_max_joint_step=args.policy_handoff_max_joint_step,
        max_episode_duration_s=args.max_episode_duration_s,
        max_episode_steps=args.max_episode_steps,
        reset_sleep_s=args.reset_sleep_s,
        reset_settle_s=args.reset_settle_s,
        reset_joint_speed_rad_s=args.reset_joint_speed_rad_s,
        success_hold_s=args.success_hold_s,
        record_trajectory=args.record_trajectory,
        record_all_steps=args.record_all_steps,
        record_images=args.record_images,
        record_root=args.record_root,
        record_dataset_name=args.record_dataset_name,
    )
    manager.main_loop()
