"""
数据适配器：将 cable_insertion 数据集转换为 PI05 期望格式。

- State: 19D → 8D (tcp_pose 7D + gripper 1D)
- Action: 7D → 8D (delta 6D + gripper 0/1 + padding 1D)
- 相机: main → cam_0, wrist_1 → cam_1, wrist_2 → cam_2
"""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CableInsertionDataAdapter:
    """将 cable_insertion 数据适配为 PI05 格式"""

    def __init__(self, data_root: str):
        self.data_root = Path(data_root)
        self.meta_path = self.data_root / "meta" / "info.json"
        self.output_root = self.data_root.parent / "cable_insertion_pi05"

        with open(self.meta_path) as f:
            self.meta = json.load(f)

        self.total_episodes = self.meta["total_episodes"]
        self.total_frames = self.meta["total_frames"]
        self.fps = self.meta["fps"]
        self.chunks_size = self.meta["chunks_size"]

        logger.info(f"数据集: {self.total_episodes} episodes, {self.total_frames} frames, FPS={self.fps}")

    def infer_gripper_state(self, actions: np.ndarray) -> np.ndarray:
        """从 action 序列推断每帧的 gripper state (0=关闭, 1=打开)"""
        gripper_states = np.zeros(len(actions))
        for i, action in enumerate(actions):
            gripper_raw = action[6]
            gripper_states[i] = 1.0 if gripper_raw > 0.5 else 0.0
        return gripper_states

    def convert_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        """转换整个 DataFrame"""
        new_rows = []

        for ep_idx in tqdm(df["episode_index"].unique(), desc="Converting episodes"):
            ep_df = df[df["episode_index"] == ep_idx].copy()

            actions = np.stack(ep_df["action"].values)
            gripper_states = self.infer_gripper_state(actions)

            states = np.stack(ep_df["observation.state"].values)
            new_states = np.zeros((len(states), 8), dtype=np.float32)
            for i, state in enumerate(states):
                new_states[i, :7] = state[:7]
                new_states[i, 7] = gripper_states[i]

            new_actions = np.zeros((len(actions), 8), dtype=np.float32)
            for i, action in enumerate(actions):
                new_actions[i, :6] = action[:6]
                new_actions[i, 6] = 1.0 if action[6] > 0.5 else 0.0

            ep_df["observation.state"] = list(new_states)
            ep_df["action"] = list(new_actions)
            # 保持原始相机名称: main, wrist_1, wrist_2

            new_rows.append(ep_df)

        return pd.concat(new_rows, ignore_index=True)

    def convert(self):
        """执行数据转换，生成 PI05 格式的数据集"""
        self.output_root.mkdir(parents=True, exist_ok=True)

        data_dir = self.data_root / "data"
        output_data_dir = self.output_root / "data"
        output_data_dir.mkdir(parents=True, exist_ok=True)

        all_dfs = []
        for chunk_dir in sorted(data_dir.glob("chunk-*")):
            logger.info(f"Loading {chunk_dir.name}")
            for parquet_file in sorted(chunk_dir.glob("file-*.parquet")):
                df = pd.read_parquet(parquet_file)
                all_dfs.append(df)

        if not all_dfs:
            logger.error("No parquet files found!")
            return

        combined_df = pd.concat(all_dfs, ignore_index=True)
        logger.info(f"Total frames: {len(combined_df)}")

        converted_df = self.convert_batch(combined_df)

        rows_per_file = 500
        file_idx = 0

        for i in tqdm(range(0, len(converted_df), rows_per_file), desc="Writing parquet files"):
            chunk_idx = (file_idx // 10) + 1
            file_idx_in_chunk = (file_idx % 10) + 1

            chunk_dir = output_data_dir / f"chunk-{chunk_idx:03d}"
            chunk_dir.mkdir(exist_ok=True)

            output_file = chunk_dir / f"file-{file_idx_in_chunk:03d}.parquet"
            batch = converted_df.iloc[i:i + rows_per_file].copy()
            # 添加 chunk_index 列
            batch["data/chunk_index"] = chunk_idx
            batch.to_parquet(output_file, index=False)

            file_idx += 1

        self._create_meta_info()
        logger.info(f"转换完成！输出目录: {self.output_root}")

    def _create_meta_info(self):
        """创建元信息文件"""
        meta = {
            "codebase_version": "v3.0",
            "robot_type": "flexiv",
            "total_episodes": self.total_episodes,
            "total_frames": self.total_frames,
            "total_tasks": 1,
            "fps": self.fps,
            "chunks_size": self.chunks_size,
            "splits": {
                "train": f"0:{self.total_episodes}"
            },
            "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
            "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
            "features": {
                "observation.state": {
                    "dtype": "float32",
                    "shape": [8],
                    "names": [["px", "py", "pz", "qx", "qy", "qz", "qw", "gripper"]],
                    "normalized": False,
                    "note": "8D: tcp_pose(7) + gripper(1). Gripper: 0=close, 1=open."
                },
                "action": {
                    "dtype": "float32",
                    "shape": [8],
                    "names": [["d_x", "d_y", "d_z", "d_rx", "d_ry", "d_rz", "gripper", "pad"]],
                    "normalized": True,
                    "note": "8D: delta_pose(6) + gripper(1, 0/1) + padding(1). gripper: 0=close, 1=open."
                },
                "observation.images.main": {
                    "dtype": "video",
                    "shape": [3, 256, 256],
                    "info": self.meta["features"]["observation.images.main"]["info"]
                },
                "observation.images.wrist_1": {
                    "dtype": "video",
                    "shape": [3, 128, 128],
                    "info": self.meta["features"]["observation.images.wrist_1"]["info"]
                },
                "observation.images.wrist_2": {
                    "dtype": "video",
                    "shape": [3, 128, 128],
                    "info": self.meta["features"]["observation.images.wrist_2"]["info"]
                },
                "next.reward": {"dtype": "float32", "shape": [1], "names": None},
                "next.done": {"dtype": "bool", "shape": [1], "names": None},
                "next.truncated": {"dtype": "bool", "shape": [1], "names": None},
                "timestamp": {"dtype": "float32", "shape": [1], "names": None},
                "frame_index": {"dtype": "int64", "shape": [1], "names": None},
                "episode_index": {"dtype": "int64", "shape": [1], "names": None},
                "index": {"dtype": "int64", "shape": [1], "names": None},
                "task_index": {"dtype": "int64", "shape": [1], "names": None},
                "data/chunk_index": {"dtype": "int64", "shape": [1], "names": None},
            },
            "action_representation": "joint_delta",
            "original_action_representation": "joint_delta",
            "observation_stack": 2
        }

        output_meta_dir = self.output_root / "meta"
        output_meta_dir.mkdir(exist_ok=True)

        with open(output_meta_dir / "info.json", "w") as f:
            json.dump(meta, f, indent=2)

        logger.info("元信息文件已创建")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="转换 cable_insertion 数据集为 PI05 格式")
    parser.add_argument("--data_root", type=str, required=True, help="原始数据目录")
    parser.add_argument("--output_root", type=str, default=None, help="输出目录 (默认: {data_root}_pi05)")
    args = parser.parse_args()

    adapter = CableInsertionDataAdapter(args.data_root)
    adapter.convert()


if __name__ == "__main__":
    main()
