#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
把 flexiv_assembly 数据（demo pkl + conrft/buffer/transitions_*.pkl）转成 LeRobot v3.0。

源端（参考 conrft/examples/experiments/flexiv_assembly）：
    * demo pkl   - 一段连续采集的 demonstration（dones 标记每条 episode 结束）
    * buffer pkl - conrft/buffer/transitions_NNNNN.pkl，每段都以 dones=True 收尾

每个 transition 是一帧：
    {
      "observations":      {"state": (2, 19), "wrist_1": (2, 256, 256, 3),
                            "wrist_2": (2, 128, 128, 3)},
      "next_observations": 同上（t+1 帧）
      "actions":   (7,)        # [dx, dy, dz, drx, dry, drz, gripper]
      "rewards":   float
      "dones":     bool        # episode 结束
    }

obs["state"] 19 维（已验证与 conrft 实际 wrapper 输出一致）：
    [0]      gripper_pose  (mm, 7~39)
    [1:4]    tcp_force
    [4:10]   tcp_pose      (RelativeFrame 后的 6D：rel_xyz + rel_euler_xyz)
    [10:13]  tcp_torque
    [13:19]  tcp_vel

输出格式（与 convert_cable_insertion_3cam.py 完全一致）：

    observation.state (8D):
        [0] tcp_x       绝对 X (m)
        [1] tcp_y       绝对 Y
        [2] tcp_z       绝对 Z
        [3] tcp_rx      绝对 Euler X (rad)
        [4] tcp_ry      绝对 Euler Y
        [5] tcp_rz      绝对 Euler Z
        [6] gripper_norm = gripper_width / 40.0   （保留原 7~39 范围）
        [7] padding     = 0

    action (8D):
        [0..5] delta_x..delta_rz = raw_action[0..5] * (0.02, 0.02, 0.02,
                                                      0.04, 0.04, 0.04)
        [6]    gripper_action = 1.0 if gripper_width > 20 else 0.0
        [7]    padding = 0

    相机（仅 2 路，与 conrft config.py 一致）：
        wrist_1 (256x256) -> observation.images.cam_0
        wrist_2 (128x128) -> observation.images.cam_1

episode 跨 chunk 逻辑：
    pack_into_files 用贪心装箱把 *完整 episode* 当成原子塞进 (chunk, file)，
    episode 永远不会被切断。data 预算 100MB / file；video 预算 200MB / file。
    data chunk 与 video chunk 各自独立按预算打包（同一集 episode 在
    data/video 里可能落在不同 chunk 号，但同集在 data parquet 内 / 单个
    video mp4 内一定连续），通过 meta/episodes parquet 的
    data/chunk_index & videos/.../chunk_index + from/to_timestamp 定位。

Usage:
    # 仅 50 demos
    python convert_flexiv_assembly_to_lerobot.py \
        --demo-pkl   /home/dx/waylen/conrft/examples/experiments/flexiv_assembly/demo_data/flexiv_assembly_50_demos_2026-06-10_13-57-39.pkl \
        --output     /home/dx/jy/flexiv_assembly_lerobot_data_50demo

    # 50 demos + 全部 buffer transitions
    python convert_flexiv_assembly_to_lerobot.py \
        --demo-pkl   /home/dx/waylen/conrft/examples/experiments/flexiv_assembly/demo_data/flexiv_assembly_50_demos_2026-06-10_13-57-39.pkl \
        --buffer-dir /home/dx/waylen/conrft/examples/experiments/flexiv_assembly/conrft/buffer \
        --output     /home/dx/jy/flexiv_assembly_lerobot_data_full
"""

import argparse
import json
import os
import pickle
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation as R


# --------------------------------------------------------------------------- #
# 常量
# --------------------------------------------------------------------------- #
# ConRFT 环境的 reset pose（与 EnvConfig.RESET_POSE 严格一致）
RESET_POSE_6D = np.array([0.47539, 0.51260, 0.28206, -np.pi, 0.05, np.pi],
                         dtype=np.float64)
# env wrapper 顺序：RelativeFrame 用 T_b_r = T_r_o_inv @ T_b_o 把绝对 pose 变相对，
# 还原时反着用：T_abs = T(RESET_POSE) @ T(relative_pose6)
T_RESET = np.eye(4)
T_RESET[:3, :3] = R.from_euler("xyz", RESET_POSE_6D[3:]).as_matrix()
T_RESET[:3, 3] = RESET_POSE_6D[:3]

# 8D state / action 名字
STATE_NAMES_8D = [
    "tcp_x", "tcp_y", "tcp_z",
    "tcp_rx", "tcp_ry", "tcp_rz",
    "gripper_norm",
    "padding",
]
ACTION_NAMES_8D = [
    "delta_x", "delta_y", "delta_z",
    "delta_rx", "delta_ry", "delta_rz",
    "gripper_action",
    "padding",
]
ACTION_SCALE = (0.02, 0.02, 0.02, 0.04, 0.04, 0.04)
GRIPPER_OPEN_THRESHOLD = 20.0   # gripper_width 大于此值 -> 1 (open)
GRIPPER_NORM_DIVISOR = 40.0     # gripper_norm = gripper_width / 40.0

# 相机（与 conrft config.REALSENSE_CAMERAS 对齐：wrist_1=256x256, wrist_2=128x128）
KEY_TO_CAM = {
    "wrist_1": "cam_0",
    "wrist_2": "cam_1",
}
CAM_NAMES = ["cam_0", "cam_1"]
IMAGE_KEYS = list(KEY_TO_CAM.keys())

# LeRobot v3.0 路径模板
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_DATA_FILE_SIZE_IN_MB = 100
DEFAULT_VIDEO_FILE_SIZE_IN_MB = 200
DATA_PATH_TEMPLATE = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
VIDEO_PATH_TEMPLATE = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"


# --------------------------------------------------------------------------- #
# 6D pose 工具（xyz + euler_xyz <-> SE(3)）
# --------------------------------------------------------------------------- #
def pose6_to_matrix(pose6: np.ndarray) -> np.ndarray:
    """xyz(3) + euler_xyz(3) -> 4x4 homogeneous matrix。"""
    T = np.eye(4)
    T[:3, :3] = R.from_euler("xyz", pose6[3:]).as_matrix()
    T[:3, 3] = pose6[:3]
    return T


def matrix_to_pose6(T: np.ndarray) -> np.ndarray:
    """4x4 homogeneous matrix -> xyz(3) + euler_xyz(3)。"""
    xyz = T[:3, 3]
    euler = R.from_matrix(T[:3, :3]).as_euler("xyz")
    return np.concatenate([xyz, euler])


# --------------------------------------------------------------------------- #
# State / Action 转换
# --------------------------------------------------------------------------- #
def relative_pose_to_absolute(rel_pose6: np.ndarray) -> np.ndarray:
    """把 RelativeFrame 后的 6D 相对 pose 还原到绝对 base 坐标。"""
    T_rel = pose6_to_matrix(rel_pose6)
    T_abs = T_RESET @ T_rel
    return matrix_to_pose6(T_abs)


def build_8d_state(raw_state_19: np.ndarray) -> np.ndarray:
    """19D raw state -> 8D proprioceptive state（绝对 6D tcp + gripper_norm + 0）。

    19D 布局（与 conrft wrapper 输出一致）：
        [0]      gripper_pose
        [1:4]    tcp_force
        [4:10]   tcp_pose (rel xyz + rel euler_xyz)
        [10:13]  tcp_torque
        [13:19]  tcp_vel
    """
    s = np.asarray(raw_state_19, dtype=np.float32).flatten()
    if s.shape[0] < 10:
        raise ValueError(f"raw_state has only {s.shape[0]} dims, expected >= 10")

    gripper_width = float(s[0])
    abs_pose6 = relative_pose_to_absolute(s[4:10].astype(np.float64)).astype(np.float32)

    return np.array([
        abs_pose6[0], abs_pose6[1], abs_pose6[2],     # tcp_x/y/z
        abs_pose6[3], abs_pose6[4], abs_pose6[5],     # tcp_rx/ry/rz
        gripper_width / GRIPPER_NORM_DIVISOR,         # gripper_norm
        0.0,                                          # padding
    ], dtype=np.float32)


def process_action_8d(raw_action: np.ndarray, gripper_width: float) -> np.ndarray:
    """7D raw action -> 8D action（6D delta + gripper_action + 0）。

    raw_action[0..5] 是 *normalized* delta，与 (0.02, 0.02, 0.02, 0.04, 0.04, 0.04)
    相乘得到真实位姿增量。raw_action[6] 是夹爪（被脚本忽略，直接用
    gripper_width 阈值判断）。
    """
    raw = np.asarray(raw_action, dtype=np.float32).flatten()
    if raw.shape[0] < 6:
        raise ValueError(f"raw_action has only {raw.shape[0]} dims, expected >= 6")
    gripper_out = 1.0 if gripper_width > GRIPPER_OPEN_THRESHOLD else 0.0
    return np.array([
        raw[0] * ACTION_SCALE[0],
        raw[1] * ACTION_SCALE[1],
        raw[2] * ACTION_SCALE[2],
        raw[3] * ACTION_SCALE[3],
        raw[4] * ACTION_SCALE[4],
        raw[5] * ACTION_SCALE[5],
        gripper_out,
        0.0,
    ], dtype=np.float32)


# --------------------------------------------------------------------------- #
# 数据加载
# --------------------------------------------------------------------------- #
def load_buffer_transitions(buffer_dir: Path) -> list[dict]:
    """加载 conrft/buffer 下所有 transitions_*.pkl，按文件名排序逐个 extend。"""
    files = sorted(buffer_dir.glob("transitions_*.pkl"))
    print(f"Loading {len(files)} buffer files from {buffer_dir} ...")
    all_transitions: list[dict] = []
    for fp in files:
        with open(fp, "rb") as f:
            d = pickle.load(f)
        all_transitions.extend(d)
        print(f"  + {fp.name}: {len(d)} transitions")
    return all_transitions


def load_demo_transitions(demo_pkl: Path) -> list[dict]:
    """加载单个 demo pkl。"""
    print(f"Loading demo pkl: {demo_pkl} ...")
    with open(demo_pkl, "rb") as f:
        d = pickle.load(f)
    print(f"  -> {len(d)} transitions")
    return d


# --------------------------------------------------------------------------- #
# Episode boundary
# --------------------------------------------------------------------------- #
def detect_episodes(transitions: list[dict]) -> list[tuple[int, int]]:
    """把 transitions 切成 half-open episode 区间 [(start, end), ...]。

    episode 结束条件：dones/done 为 True。尾部如果还有没 done 的也保留。
    """
    episodes: list[tuple[int, int]] = []
    start = 0
    for i, t in enumerate(transitions):
        if bool(t.get("dones", False)) or bool(t.get("done", False)):
            episodes.append((start, i + 1))
            start = i + 1
    if start < len(transitions):
        episodes.append((start, len(transitions)))
    return episodes


# --------------------------------------------------------------------------- #
# 逐 transition 提取
# --------------------------------------------------------------------------- #
def get_latest_state(obs: dict) -> np.ndarray:
    """obs['state'] 是 (2, 19) — 取最新一行 (length 19)。"""
    st = np.asarray(obs["state"], dtype=np.float32)
    if st.ndim == 2:
        return st[-1]
    return st.flatten()


def get_latest_image(obs: dict, key: str) -> np.ndarray:
    """obs[key] 是 (2, H, W, 3) uint8 — 取最新一帧 (H, W, 3)。"""
    img = np.asarray(obs[key], dtype=np.uint8)
    if img.ndim == 4:
        img = img[-1]
    return img


# --------------------------------------------------------------------------- #
# 视频编码
# --------------------------------------------------------------------------- #
def create_video_from_frames(frames: list[np.ndarray], output_path: Path,
                             fps: int = 20) -> None:
    """把 list[HWC uint8 RGB] 帧编码为 mp4 (h264, yuv420p)。"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not frames:
        print(f"  [WARN] empty frames list, skip {output_path}")
        return
    tmp_dir = Path(tempfile.mkdtemp())
    try:
        for i, fr in enumerate(frames):
            cv2.imwrite(str(tmp_dir / f"frame_{i:06d}.png"), fr)
        cmd = [
            "ffmpeg", "-y",
            "-framerate", str(fps),
            "-i", str(tmp_dir / "frame_%06d.png"),
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-crf", "23",
            "-loglevel", "error",
            str(output_path),
        ]
        subprocess.run(cmd, check=True, capture_output=True)
        print(f"  video: {output_path} ({len(frames)} frames)")
    finally:
        import shutil
        shutil.rmtree(tmp_dir, ignore_errors=True)


# --------------------------------------------------------------------------- #
# Episode-aware 字节预算装箱（episode 永远是原子）
# --------------------------------------------------------------------------- #
def pack_into_files(sizes: list[int], file_size_in_mb: int) -> list[list[int]]:
    """贪心：把 episode 按字节塞进 (chunk, file) bucket，episode 不被切断。"""
    budget = file_size_in_mb * 1024 * 1024
    bins: list[list[int]] = []
    cur: list[int] = []
    cur_sz = 0
    for i, sz in enumerate(sizes):
        if cur_sz + sz > budget and cur:
            bins.append(cur)
            cur, cur_sz = [], 0
        cur.append(i)
        cur_sz += sz
    if cur:
        bins.append(cur)
    return bins


def _quantile(arr: np.ndarray, q: float) -> np.ndarray:
    return np.quantile(arr, q, axis=0)


# --------------------------------------------------------------------------- #
# 核心转换
# --------------------------------------------------------------------------- #
def convert(buffer_dir: Path | None,
            demo_pkl: Path | None,
            output_dir: Path,
            fps: int = 20,
            task_desc: str = "assemble the flexiv task with the robot arm",
            max_episodes: int | None = None) -> None:
    output_dir = Path(output_dir)
    data_dir = output_dir / "data"
    meta_dir = output_dir / "meta"
    episodes_dir = meta_dir / "episodes"
    videos_dir = output_dir / "videos"
    for d in [data_dir, meta_dir, episodes_dir, videos_dir]:
        d.mkdir(parents=True, exist_ok=True)
    for cam in CAM_NAMES:
        (videos_dir / f"observation.images.{cam}").mkdir(parents=True, exist_ok=True)

    # ---- 加载 transitions ----
    transitions: list[dict] = []
    if buffer_dir is not None:
        transitions.extend(load_buffer_transitions(Path(buffer_dir)))
    if demo_pkl is not None:
        transitions.extend(load_demo_transitions(Path(demo_pkl)))
    if not transitions:
        raise RuntimeError("No transitions loaded (give --buffer-dir and/or --demo-pkl)")
    print(f"Total transitions: {len(transitions)}")

    # ---- 切 episode ----
    episodes = detect_episodes(transitions)
    print(f"Detected {len(episodes)} episodes")
    lens = [e - s for s, e in episodes]
    if lens:
        print(f"  episode length: min={min(lens)} max={max(lens)} mean={np.mean(lens):.1f}")
    total_frames = sum(lens)

    if max_episodes is not None and len(episodes) > max_episodes:
        keep = max_episodes
        kept_episodes = episodes[:keep]
        kept_frames = sum(e - s for s, e in kept_episodes)
        print(f"  --max-episodes={max_episodes}: keeping first {keep} eps, "
              f"{kept_frames}/{total_frames} frames")
        episodes = kept_episodes
        total_frames = kept_frames

    # ---- 拿一个 sample 看图像尺寸 ----
    sample_obs = transitions[0]["observations"]
    sample_images: dict[str, np.ndarray] = {}
    for key in IMAGE_KEYS:
        if key in sample_obs:
            sample_images[key] = get_latest_image(sample_obs, key)
    sample_img_shapes = {k: tuple(v.shape) for k, v in sample_images.items()}
    print(f"Sample image shapes: {sample_img_shapes}")

    state_dim, action_dim = 8, 8

    # ---- 逐 episode 处理 ----
    print("Processing frames ...")
    ep_frames: list[list[dict]] = [[] for _ in episodes]
    ep_video_frames: list[dict[str, list[np.ndarray]]] = [
        {cam: [] for cam in CAM_NAMES} for _ in episodes
    ]
    global_frame_idx = 0
    for ep_idx, (s, e) in enumerate(episodes):
        for local_idx, t_idx in enumerate(range(s, e)):
            t = transitions[t_idx]
            obs = t["observations"]
            nobs = t.get("next_observations", obs)

            raw_state_19 = get_latest_state(obs)
            state_8d = build_8d_state(raw_state_19)
            gripper_width = float(raw_state_19[0])

            raw_action = np.asarray(t.get("actions",
                                          np.zeros(7, dtype=np.float32)),
                                    dtype=np.float32).flatten()
            action_8d = process_action_8d(raw_action, gripper_width)

            reward = float(t.get("rewards", 0.0))
            done = bool(t.get("dones", t.get("done", False)))
            truncated = bool(t.get("truncated", False))
            timestamp = global_frame_idx / fps

            frame = {
                "observation.state": state_8d.tolist(),
                "action": action_8d.tolist(),
                "next.reward": np.float32(reward),
                "next.done": done,
                "next.truncated": truncated,
                "timestamp": np.float32(timestamp),
                "frame_index": np.int64(local_idx),
                "episode_index": np.int64(ep_idx),
                "index": np.int64(global_frame_idx),
                "task_index": np.int64(0),
            }
            ep_frames[ep_idx].append(frame)
            global_frame_idx += 1

            # 图像：与 cable_insertion 一致，取 next_observations 的最新帧（BGR->RGB）
            img_src = nobs if nobs else obs
            for key in IMAGE_KEYS:
                if key in img_src:
                    img = get_latest_image(img_src, key)
                    img = img[:, :, ::-1]   # BGR -> RGB
                    cam_name = KEY_TO_CAM[key]
                    ep_video_frames[ep_idx][cam_name].append(img.copy())

    print(f"Total frames: {total_frames}, Total episodes: {len(episodes)}")

    # ---- 估算每集字节数并分 chunk/file ----
    ROW_OVERHEAD = 64
    data_bytes_per_ep = [
        len(frames) * (state_dim * 4 + action_dim * 4 + ROW_OVERHEAD)
        for frames in ep_frames
    ]
    VIDEO_COMPRESSION_RATIO = 0.1
    cam_bytes_per_ep: dict[str, list[int]] = {}
    for key in IMAGE_KEYS:
        cam_name = KEY_TO_CAM[key]
        shp = sample_img_shapes[key]
        h, w = int(shp[0]), int(shp[1])
        cam_bytes_per_ep[cam_name] = [
            int(len(frames) * h * w * 3 * VIDEO_COMPRESSION_RATIO)
            for frames in ep_frames
        ]
    data_budget = DEFAULT_DATA_FILE_SIZE_IN_MB * 1024 * 1024
    video_budget = DEFAULT_VIDEO_FILE_SIZE_IN_MB * 1024 * 1024
    data_chunks = pack_into_files(data_bytes_per_ep, data_budget)
    video_chunks: dict[str, list[list[int]]] = {
        cam: pack_into_files(cam_bytes_per_ep[cam], video_budget) for cam in CAM_NAMES
    }
    print(f"Data chunks: {len(data_chunks)} | "
          f"Video chunks per cam: " + ", ".join(
              f"{c}={len(video_chunks[c])}" for c in CAM_NAMES))

    # ---- 写 data parquet ----
    print("\nWriting data parquet ...")
    fields = [
        ("observation.state", pa.list_(pa.float32(), state_dim)),
        ("action", pa.list_(pa.float32(), action_dim)),
        ("next.reward", pa.float32()),
        ("next.done", pa.bool_()),
        ("next.truncated", pa.bool_()),
        ("timestamp", pa.float32()),
        ("frame_index", pa.int64()),
        ("episode_index", pa.int64()),
        ("index", pa.int64()),
        ("task_index", pa.int64()),
    ]
    schema = pa.schema(fields)

    chunk_layout: list[dict] = []
    for chunk_idx, ep_indices in enumerate(data_chunks):
        chunk_dir = data_dir / f"chunk-{chunk_idx:03d}"
        chunk_dir.mkdir(exist_ok=True)
        file_idx = 0
        out_path = chunk_dir / f"file-{file_idx:03d}.parquet"
        col_data = {name: [] for name, _ in fields}
        for ep_idx in ep_indices:
            for fr in ep_frames[ep_idx]:
                for name, _ in fields:
                    col_data[name].append(fr[name])
        arrays = {name: pa.array(col_data[name]) for name, _ in fields}
        table = pa.table(arrays, schema=schema)
        pq.write_table(table, str(out_path), compression="zstd")
        n_rows = sum(len(ep_frames[i]) for i in ep_indices)
        print(f"  {out_path}  ({n_rows} 帧, {len(ep_indices)} eps)")
        chunk_layout.append({
            "chunk_index": chunk_idx,
            "file_index": file_idx,
            "ep_indices": ep_indices,
        })

    # 每集在全局 parquet 里的起止 index
    ep_data_loc: list[dict] = []
    cum = 0
    for cl in chunk_layout:
        for ep_idx in cl["ep_indices"]:
            n_ep = len(ep_frames[ep_idx])
            ep_data_loc.append({
                "episode_index": ep_idx,
                "data_chunk_index": cl["chunk_index"],
                "data_file_index": cl["file_index"],
                "dataset_from_index": cum,
                "dataset_to_index": cum + n_ep,
            })
            cum += n_ep

    # ---- 写视频 ----
    print("\nWriting videos ...")
    ep_video_loc: dict[str, list[dict]] = {cam: [] for cam in CAM_NAMES}
    for cam in CAM_NAMES:
        for chunk_idx, ep_indices in enumerate(video_chunks[cam]):
            chunk_video_dir = videos_dir / f"observation.images.{cam}" / f"chunk-{chunk_idx:03d}"
            chunk_video_dir.mkdir(parents=True, exist_ok=True)
            file_idx = 0
            video_path = chunk_video_dir / f"file-{file_idx:03d}.mp4"
            all_frames: list[np.ndarray] = []
            for ep_idx in ep_indices:
                all_frames.extend(ep_video_frames[ep_idx][cam])
            create_video_from_frames(all_frames, video_path, fps=fps)
            running = 0.0
            for ep_idx in ep_indices:
                n_ep = len(ep_video_frames[ep_idx][cam])
                dur = n_ep / fps
                ep_video_loc[cam].append({
                    "episode_index": ep_idx,
                    f"videos/observation.images.{cam}/chunk_index": chunk_idx,
                    f"videos/observation.images.{cam}/file_index": file_idx,
                    f"videos/observation.images.{cam}/from_timestamp": running,
                    f"videos/observation.images.{cam}/to_timestamp": running + dur,
                })
                running += dur

    # ---- tasks.parquet ----
    print("\nWriting tasks.parquet ...")
    df_tasks = pd.DataFrame({"task_index": [0]},
                            index=pd.Index([task_desc], name="task"))
    df_tasks.to_parquet(str(meta_dir / "tasks.parquet"))

    # ---- info.json ----
    print("Writing info.json ...")
    info = {
        "codebase_version": "v3.0",
        "robot_type": "flexiv",
        "total_episodes": len(episodes),
        "total_frames": total_frames,
        "total_tasks": 1,
        "chunks_size": DEFAULT_CHUNK_SIZE,
        "data_files_size_in_mb": DEFAULT_DATA_FILE_SIZE_IN_MB,
        "video_files_size_in_mb": DEFAULT_VIDEO_FILE_SIZE_IN_MB,
        "fps": int(fps),
        "splits": {"train": f"0:{len(episodes)}"},
        "data_path": DATA_PATH_TEMPLATE,
        "video_path": VIDEO_PATH_TEMPLATE,
        "features": {
            "observation.state": {
                "dtype": "float32", "shape": [state_dim],
                "names": [STATE_NAMES_8D], "fps": int(fps),
            },
            "action": {
                "dtype": "float32", "shape": [action_dim],
                "names": [ACTION_NAMES_8D], "fps": int(fps),
            },
            "next.reward":     {"dtype": "float32", "shape": [1], "names": None, "fps": int(fps)},
            "next.done":       {"dtype": "bool",    "shape": [1], "names": None, "fps": int(fps)},
            "next.truncated":  {"dtype": "bool",    "shape": [1], "names": None, "fps": int(fps)},
            "timestamp":       {"dtype": "float32", "shape": [1], "names": None, "fps": int(fps)},
            "frame_index":     {"dtype": "int64",   "shape": [1], "names": None, "fps": int(fps)},
            "episode_index":   {"dtype": "int64",   "shape": [1], "names": None, "fps": int(fps)},
            "index":           {"dtype": "int64",   "shape": [1], "names": None, "fps": int(fps)},
            "task_index":      {"dtype": "int64",   "shape": [1], "names": None, "fps": int(fps)},
        },
    }
    for cam_name in CAM_NAMES:
        col_name = f"observation.images.{cam_name}"
        source_key = next(k for k, v in KEY_TO_CAM.items() if v == cam_name)
        key_img = sample_images[source_key]
        h, w, c = key_img.shape[0], key_img.shape[1], key_img.shape[2]
        info["features"][col_name] = {
            "dtype": "video",
            "shape": [c, h, w],
            "names": ["channels", "height", "width"],
            "info": {
                "video.height": h, "video.width": w,
                "video.codec": "h264", "video.pix_fmt": "yuv420p",
                "video.is_depth_map": False, "video.fps": int(fps),
                "video.channels": c, "has_audio": False,
            },
        }
    info["action_representation"] = "tcp_delta"
    info["original_action_representation"] = "normalized_tcp_delta"
    info["observation_stack"] = 2
    info["state_dim"] = state_dim
    info["action_dim"] = action_dim
    info["cameras"] = CAM_NAMES
    info["source_camera_mapping"] = {v: k for k, v in KEY_TO_CAM.items()}
    with open(meta_dir / "info.json", "w") as f:
        json.dump(info, f, indent=4)

    # ---- per-episode stats + episodes parquet ----
    print("\nComputing per-episode stats ...")
    numeric_features = [
        "observation.state", "action", "next.reward", "next.done",
        "next.truncated", "timestamp", "frame_index", "task_index",
    ]
    per_episode_stats: list[dict] = []
    for frames in ep_frames:
        st: dict = {}
        for feat in numeric_features:
            if not frames:
                continue
            if feat in ("next.done", "next.truncated"):
                arr = np.array([f[feat] for f in frames], dtype=np.float64).reshape(-1, 1)
            else:
                arr = np.array([f[feat] for f in frames], dtype=np.float64)
                if arr.ndim == 1:
                    arr = arr.reshape(-1, 1)
            st[feat] = {
                "min": arr.min(0).tolist(),
                "max": arr.max(0).tolist(),
                "mean": arr.mean(0).tolist(),
                "std": arr.std(0).tolist(),
                "count": [int(arr.shape[0])],
                "q01": _quantile(arr, 0.01).tolist(),
                "q10": _quantile(arr, 0.10).tolist(),
                "q50": _quantile(arr, 0.50).tolist(),
                "q90": _quantile(arr, 0.90).tolist(),
                "q99": _quantile(arr, 0.99).tolist(),
            }
        per_episode_stats.append(st)

    print("Writing episodes parquet ...")
    ep_rows: list[dict] = []
    for edl in ep_data_loc:
        ep_idx = edl["episode_index"]
        row: dict = {
            "episode_index": int(ep_idx),
            "tasks": [task_desc],
            "length": int(edl["dataset_to_index"] - edl["dataset_from_index"]),
            "data/chunk_index": int(edl["data_chunk_index"]),
            "data/file_index": int(edl["data_file_index"]),
            "dataset_from_index": int(edl["dataset_from_index"]),
            "dataset_to_index": int(edl["dataset_to_index"]),
        }
        for cam in CAM_NAMES:
            vloc = next((v for v in ep_video_loc[cam] if v["episode_index"] == ep_idx), None)
            if vloc is not None:
                row[f"videos/observation.images.{cam}/chunk_index"] = int(
                    vloc[f"videos/observation.images.{cam}/chunk_index"])
                row[f"videos/observation.images.{cam}/file_index"] = int(
                    vloc[f"videos/observation.images.{cam}/file_index"])
                row[f"videos/observation.images.{cam}/from_timestamp"] = float(
                    vloc[f"videos/observation.images.{cam}/from_timestamp"])
                row[f"videos/observation.images.{cam}/to_timestamp"] = float(
                    vloc[f"videos/observation.images.{cam}/to_timestamp"])
        row["meta/episodes/chunk_index"] = 0
        row["meta/episodes/file_index"] = 0
        for feat, stat in per_episode_stats[ep_idx].items():
            for k, v in stat.items():
                row[f"stats/{feat}/{k}"] = v
        ep_rows.append(row)

    ep_table = pa.Table.from_pylist(ep_rows)
    ep_chunk_dir = episodes_dir / "chunk-000"
    ep_chunk_dir.mkdir(exist_ok=True)
    pq.write_table(ep_table, str(ep_chunk_dir / "file-000.parquet"), compression="zstd")

    # ---- stats.json (聚合 + 相机 mean/std) ----
    print("Writing stats.json ...")
    stats: dict = {}
    for feat in numeric_features:
        all_arr = np.array([f[feat] for ep in ep_frames for f in ep], dtype=np.float64)
        if all_arr.ndim == 1:
            all_arr = all_arr.reshape(-1, 1)
        stats[feat] = {
            "min": all_arr.min(0).tolist(),
            "max": all_arr.max(0).tolist(),
            "mean": all_arr.mean(0).tolist(),
            "std": all_arr.std(0).tolist(),
            "count": [int(all_arr.shape[0])],
            "q01": _quantile(all_arr, 0.01).tolist(),
            "q10": _quantile(all_arr, 0.10).tolist(),
            "q50": _quantile(all_arr, 0.50).tolist(),
            "q90": _quantile(all_arr, 0.90).tolist(),
            "q99": _quantile(all_arr, 0.99).tolist(),
        }

    for cam in CAM_NAMES:
        pixels = []
        for ep_videos in ep_video_frames:
            for img in ep_videos[cam]:
                if img.ndim == 3:
                    pixels.append(img.astype(np.float32) / 255.0)
        if pixels:
            all_pixels = np.concatenate(pixels, axis=0)
            mean_c = [[[float(all_pixels[..., c].mean())]] for c in range(3)]
            std_c = [[[float(all_pixels[..., c].std())]] for c in range(3)]
        else:
            mean_c = [[[0.485]], [[0.456]], [[0.406]]]
            std_c = [[[0.229]], [[0.224]], [[0.225]]]
        stats[f"observation.images.{cam}"] = {"mean": mean_c, "std": std_c}

    with open(meta_dir / "stats.json", "w") as f:
        json.dump(stats, f, indent=4)

    print()
    print("=" * 60)
    print("转换完成（LeRobot v3.0, flexiv_assembly）")
    print(f"  输出目录：{output_dir}")
    print(f"  Total episodes：{len(episodes)}")
    print(f"  Total frames：{total_frames}")
    print(f"  Data chunks：{len(data_chunks)}")
    for cam in CAM_NAMES:
        print(f"  Video chunks ({cam})：{len(video_chunks[cam])}")
    print(f"  chunks_size = {DEFAULT_CHUNK_SIZE}")
    print(f"  Cameras：{CAM_NAMES}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="把 flexiv_assembly demo+buffer pkl 转 LeRobot v3.0 (cam_0+cam_1)")
    parser.add_argument("--buffer-dir", default=None,
                        help="conrft/buffer 目录（含 transitions_*.pkl）；空字符串跳过")
    parser.add_argument("--demo-pkl", default=None,
                        help="flexiv_assembly_50_demos_*.pkl 路径；空字符串跳过")
    parser.add_argument("--output", "-o", required=True, help="输出 LeRobot 数据集目录")
    parser.add_argument("--fps", type=int, default=20, help="目标 fps（默认 20）")
    parser.add_argument("--task-desc", default="assemble the flexiv task with the robot arm")
    parser.add_argument("--max-episodes", type=int, default=None,
                        help="debug: 只保留前 N 个 episode")
    args = parser.parse_args()

    convert(
        buffer_dir=Path(args.buffer_dir) if args.buffer_dir else None,
        demo_pkl=Path(args.demo_pkl) if args.demo_pkl else None,
        output_dir=Path(args.output),
        fps=args.fps,
        task_desc=args.task_desc,
        max_episodes=args.max_episodes,
    )


if __name__ == "__main__":
    main()
