#!/usr/bin/env python3
"""Smoke test PI05 SFT deploy without connecting the Flexiv arm.

This exercises the deploy-side templates that are safe before going on the
real robot: embodiment config, camera subprocesses, PI05 model loading,
shared-memory transport, and one action-chunk inference from fake joint state.
"""

from __future__ import annotations

import argparse
import atexit
import glob
import os
import subprocess
import signal
import sys
import time
from multiprocessing import Event, Value

import numpy as np
from termcolor import cprint

from pi05_sft_deploy import (
    DEFAULT_ACTION_WAIT_HZ,
    PI05Inferencer,
    RSCameraWrapper,
    SharedMemoryWrapper,
    load_policy_config_json,
    parse_policy_io,
)

sys.path.insert(0, "/home/dx/loy/old_deploy/deploy")
from utils.json_loader import EmbodimentLoader  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description="PI05 SFT smoke test without robot arm")
    parser.add_argument(
        "--checkpoint",
        default="/home/dx/jy/rl_token_pi/outputs/pi05_sft/checkpoints/003000/pretrained_model",
    )
    parser.add_argument(
        "--config",
        default="/home/dx/jy/rl_token_pi/configs/flexiv_rizon4s_embodiment.json",
    )
    parser.add_argument(
        "--task",
        default="pick up the Ethernet cable and insert it into the Ethernet port",
    )
    parser.add_argument("--timeout_s", type=float, default=90.0)
    parser.add_argument("--model_ready_timeout_s", type=float, default=180.0)
    return parser.parse_args()


class PI05SFTSmoke:
    def __init__(self, args):
        self.args = args
        self._cleaned_up = False
        self.inference_arrival_event = Event()
        self.inference_event = Event()
        self.model_prepared_event = Event()
        self.request_generation = Value("i", 0)
        self.result_generation = Value("i", -1)
        self.inferencer = None
        self.shm_joint_position = None
        self.shm_inference_result = None
        self._initial_smoke_pids = self._matching_smoke_pids()
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
        atexit.register(self.cleanup)

    def _signal_handler(self, signum, frame):
        cprint(f"\n[Smoke] signal {signum}, cleaning up", "yellow")
        self.cleanup()
        raise SystemExit(1)

    def _wait_for_model(self):
        deadline = time.monotonic() + self.args.model_ready_timeout_s
        print("[Smoke] waiting for model/cameras", end="", flush=True)
        while not self.model_prepared_event.is_set():
            proc = getattr(self.inferencer, "_proc", None)
            if proc is not None and not proc.is_alive():
                raise RuntimeError(
                    f"inferencer exited before ready (exitcode={proc.exitcode})"
                )
            if time.monotonic() > deadline:
                raise TimeoutError("model/camera startup timed out")
            print(".", end="", flush=True)
            time.sleep(1.0)
        print()

    def _matching_smoke_pids(self):
        pids = set()
        current_pid = os.getpid()
        for path in glob.glob("/proc/[0-9]*/cmdline"):
            try:
                pid = int(path.split("/")[2])
            except (IndexError, ValueError):
                continue
            if pid == current_pid:
                continue
            try:
                with open(path, "rb") as f:
                    cmdline = f.read().replace(b"\x00", b" ").decode("utf-8", "ignore")
            except OSError:
                continue
            if "pi05_sft_smoke.py" in cmdline and self.args.checkpoint in cmdline:
                pids.add(pid)
        return pids

    def _pid_tree(self, root_pid):
        children = {}
        try:
            out = subprocess.run(
                ["ps", "-eo", "pid=,ppid="],
                check=True,
                capture_output=True,
                text=True,
            ).stdout
        except Exception:
            return {root_pid}
        for line in out.splitlines():
            parts = line.split()
            if len(parts) != 2:
                continue
            pid, ppid = int(parts[0]), int(parts[1])
            children.setdefault(ppid, []).append(pid)
        pids = set()
        stack = [root_pid]
        while stack:
            pid = stack.pop()
            if pid in pids:
                continue
            pids.add(pid)
            stack.extend(children.get(pid, []))
        return pids

    def _terminate_pids(self, pids):
        pids = [pid for pid in pids if pid and pid != os.getpid()]
        for sig in (signal.SIGTERM, signal.SIGKILL):
            alive = []
            for pid in pids:
                try:
                    os.kill(pid, 0)
                except OSError:
                    continue
                alive.append(pid)
                try:
                    os.kill(pid, sig)
                except OSError:
                    pass
            if not alive:
                return
            time.sleep(1.0)

    def _check_camera_occupancy(self):
        paths = sorted(glob.glob("/dev/video*"))
        busy = []
        for path in paths:
            try:
                out = subprocess.run(
                    ["fuser", "-v", path],
                    check=False,
                    capture_output=True,
                    text=True,
                )
                if out.returncode == 0:
                    info = "\n".join(
                        part.strip()
                        for part in [out.stdout, out.stderr]
                        if part.strip()
                    )
                    busy.append((path, info or "busy"))
            except Exception:
                continue
        if busy:
            lines = "\n".join(f"  {path}: {info}" for path, info in busy)
            raise RuntimeError(f"camera device busy before smoke start:\n{lines}")

    def _preflight_camera_open(self, camera_items):
        for name, cam_config in camera_items:
            enable_depth = name != "camera_0"
            cam = None
            try:
                cprint(
                    f"[Smoke] preflight open {name}: "
                    f"{cam_config['cam_model']}:{cam_config['SN_id']} "
                    f"(depth={'on' if enable_depth else 'off'})",
                    "cyan",
                )
                try:
                    cam = RSCameraWrapper(
                        cam_config=cam_config,
                        multiprocessing=False,
                        enable_depth=enable_depth,
                    )
                except Exception as exc:
                    raise RuntimeError(
                        f"{name} {cam_config['cam_model']}:{cam_config['SN_id']} "
                        f"failed to open; camera may be occupied or disconnected: {exc}"
                    ) from exc
                color, depth = cam.get_next_frame()
                if color is None or color.size == 0:
                    raise RuntimeError(f"{name} returned empty color frame")
                if enable_depth and (depth is None or depth.size == 0):
                    raise RuntimeError(f"{name} returned empty depth frame")
                cprint(f"[Smoke] preflight {name} frame ok: color={color.shape}", "green")
            finally:
                if cam is not None:
                    try:
                        cam.release_source()
                    except Exception:
                        pass

    def run(self):
        cprint("[Smoke] no FlexivRealEnv will be created; robot arm is not connected", "cyan")
        _, embodiment_cfg = EmbodimentLoader(False).validate_embodiment(self.args.config)
        policy_cfg = load_policy_config_json(self.args.checkpoint)
        state_dim, action_dim, image_keys, chunk_size, action_horizon = parse_policy_io(policy_cfg)
        cprint(
            f"[Smoke] policy state={state_dim}, action={action_dim}, "
            f"horizon={action_horizon}, chunk={chunk_size}",
            "green",
        )

        camera_items = []
        for name in ["camera_1", "camera_2", "camera_0"]:
            cfg = embodiment_cfg["sensor"]["cameras"][name]
            cam_config = cfg.get("config_path", cfg)
            camera_items.append((name, cam_config))
            cprint(
                f"[Smoke] camera template {name}: "
                f"{cam_config['cam_model']}:{cam_config['SN_id']} "
                f"rgb={cam_config['cam_rgb_shape']} depth={cam_config['cam_depth_shape']}",
                "green",
            )
        for key in image_keys:
            shape = policy_cfg["input_features"][key]["shape"]
            cprint(f"[Smoke] policy image {key} shape={shape}", "green")

        self._check_camera_occupancy()
        cprint("[Smoke] camera occupancy check passed", "green")
        self._preflight_camera_open(camera_items)

        self.inferencer = PI05Inferencer(
            self.inference_arrival_event,
            self.inference_event,
            self.model_prepared_event,
            embodiment_cfg["sensor"]["cameras"],
            self.args.checkpoint,
            self.args.task,
            policy_cfg,
            state_dim,
            action_dim,
            action_horizon,
            image_keys,
            request_generation=self.request_generation,
            result_generation=self.result_generation,
        )
        self.inferencer.start_inference()
        proc = getattr(self.inferencer, "_proc", None)
        if proc is None or proc.daemon:
            raise RuntimeError("inferencer process must be non-daemon")

        self._wait_for_model()
        self.shm_joint_position = SharedMemoryWrapper(
            shape=(state_dim,), dtype=np.float32, shm_name="pi05_joint_position", create=False
        )
        self.shm_inference_result = SharedMemoryWrapper(
            shape=(action_horizon, action_dim),
            dtype=np.float32,
            shm_name="pi05_inference_result",
            create=False,
        )

        fake_state = np.zeros((state_dim,), dtype=np.float32)
        fake_state[6] = 1.0
        self.shm_joint_position.write_array(fake_state)
        with self.request_generation.get_lock():
            self.request_generation.value += 1
        self.inference_event.set()

        cprint("[Smoke] requested one action chunk", "cyan")
        deadline = time.monotonic() + self.args.timeout_s
        while not self.inference_arrival_event.is_set():
            proc = getattr(self.inferencer, "_proc", None)
            if proc is not None and not proc.is_alive():
                raise RuntimeError(f"inferencer exited during inference (exitcode={proc.exitcode})")
            if time.monotonic() > deadline:
                raise TimeoutError("action inference timed out")
            time.sleep(1.0 / DEFAULT_ACTION_WAIT_HZ)

        action = self.shm_inference_result.read_array()
        if action.shape != (action_horizon, action_dim):
            raise ValueError(f"unexpected action shape: {action.shape}")
        if not np.all(np.isfinite(action)):
            raise ValueError("action contains non-finite values")
        cprint(
            f"[Smoke] got action chunk shape={action.shape}, "
            f"first_action={np.round(action[0], 5).tolist()}",
            "green",
        )
        self.inference_arrival_event.clear()
        cprint("[Smoke] OK: cameras + model + shared memory + inference passed; robot arm untouched", "green")

    def cleanup(self):
        if self._cleaned_up:
            return
        self._cleaned_up = True
        if self.inferencer is not None:
            proc = getattr(self.inferencer, "_proc", None)
            proc_tree = self._pid_tree(proc.pid) if proc is not None and proc.pid else set()
            if proc is not None and proc.is_alive():
                proc.terminate()
                proc.join(timeout=5)
                if proc.is_alive():
                    proc.kill()
            self.inferencer.cleanup()
            self._terminate_pids(proc_tree)
        leaked_smoke_pids = self._matching_smoke_pids() - self._initial_smoke_pids
        self._terminate_pids(leaked_smoke_pids)
        for shm in [self.shm_joint_position, self.shm_inference_result]:
            if shm is not None:
                try:
                    shm.manual_cleanup()
                except Exception:
                    pass


def main():
    smoke = PI05SFTSmoke(parse_args())
    try:
        smoke.run()
    finally:
        smoke.cleanup()


if __name__ == "__main__":
    main()
