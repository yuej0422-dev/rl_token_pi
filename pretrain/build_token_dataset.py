"""
Build Token Dataset.

从 demo 数据构建 VLA embedding dataset，用于 RL Token 预训练。
"""

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader


@dataclass
class TokenDatasetConfig:
    """Token Dataset 配置"""
    demo_path: str
    language_instruction: str = ""
    obs_processor: str = "default"
    normalize_actions: bool = True
    action_mean: list[float] | None = None
    action_std: list[float] | None = None


class TokenDataset(Dataset):
    """
    VLA Token Dataset。

    存储 VLA embeddings 和对应的 actions，
    用于 RL Token 预训练。
    """

    def __init__(
        self,
        config: TokenDatasetConfig | dict,
        vla_model: torch.nn.Module | None = None,
        device: str = "cuda",
    ):
        if isinstance(config, dict):
            config = TokenDatasetConfig(**config)
        self.config = config
        self.device = torch.device(device)
        self.vla_model = vla_model

        self.samples = self._load_samples()

    def _load_samples(self) -> list[dict]:
        """加载 demo samples"""
        samples = []
        demo_path = Path(self.config.demo_path)

        if not demo_path.exists():
            print(f"[TokenDataset] Demo path not found: {demo_path}")
            print("[TokenDataset] Creating mock dataset for testing...")
            return self._create_mock_samples()

        if demo_path.is_file():
            if demo_path.suffix == ".jsonl":
                samples = self._load_jsonl(demo_path)
            elif demo_path.suffix == ".json":
                samples = self._load_json(demo_path)
        else:
            samples = self._load_directory(demo_path)

        print(f"[TokenDataset] Loaded {len(samples)} samples from {demo_path}")
        return samples

    def _load_jsonl(self, path: Path) -> list[dict]:
        """从 jsonl 文件加载"""
        samples = []
        with open(path, "r") as f:
            for line in f:
                if line.strip():
                    sample = json.loads(line)
                    samples.append(sample)
        return samples

    def _load_json(self, path: Path) -> list[dict]:
        """从 json 文件加载"""
        with open(path, "r") as f:
            data = json.load(f)
        if isinstance(data, list):
            return data
        return [data]

    def _load_directory(self, path: Path) -> list[dict]:
        """从目录加载"""
        samples = []
        for subpath in sorted(path.rglob("*.jsonl")):
            samples.extend(self._load_jsonl(subpath))
        for subpath in sorted(path.rglob("*.json")):
            if subpath.name != "meta.json":
                samples.extend(self._load_json(subpath))
        return samples

    def _create_mock_samples(self) -> list[dict]:
        """创建 mock samples 用于测试"""
        samples = []
        num_samples = 100

        for i in range(num_samples):
            sample = {
                "observation": {
                    "image": np.random.randint(0, 255, (3, 224, 224), dtype=np.uint8),
                    "proprio": np.random.randn(14).astype(np.float32),
                },
                "language_instruction": self.config.language_instruction,
                "action_chunk": np.random.randn(16, 7).astype(np.float32),
                "episode_id": i // 10,
                "step_id": i % 10,
            }
            samples.append(sample)

        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        """获取一个 sample"""
        sample = self.samples[idx]

        obs = sample["observation"]
        action_chunk = sample["action_chunk"]

        if isinstance(obs, dict):
            result_obs = {}
            for k, v in obs.items():
                if isinstance(v, np.ndarray):
                    result_obs[k] = torch.from_numpy(v)
                elif isinstance(v, (int, float)):
                    result_obs[k] = torch.tensor(v)
                else:
                    result_obs[k] = v
        else:
            result_obs = {"data": torch.from_numpy(np.array(obs))}

        if isinstance(action_chunk, np.ndarray):
            action_chunk = torch.from_numpy(action_chunk)
        elif isinstance(action_chunk, list):
            action_chunk = torch.tensor(action_chunk)

        item = {
            "observation": result_obs,
            "action_chunk": action_chunk,
            "language_instruction": sample.get("language_instruction", ""),
        }

        return item

    def collate_fn(self, batch: list[dict]) -> dict[str, Any]:
        """Collate function"""
        obs_list = [item["observation"] for item in batch]

        result = {
            "observation": obs_list[0],
            "action_chunk": torch.stack([item["action_chunk"] for item in batch]),
            "language_instruction": [item["language_instruction"] for item in batch],
        }

        return result


class VLAEmbeddingDataset(Dataset):
    """
    预计算 VLA Embeddings 的 Dataset。

    用于加速 RL Token 预训练，避免每次都计算 VLA embeddings。
    """

    def __init__(
        self,
        embeddings_path: str,
        actions_path: str | None = None,
    ):
        self.embeddings = self._load_embeddings(embeddings_path)
        self.actions = None
        if actions_path:
            self.actions = self._load_actions(actions_path)

    def _load_embeddings(self, path: str) -> torch.Tensor:
        """加载 embeddings"""
        path = Path(path)
        if path.suffix == ".pt":
            return torch.load(path, map_location="cpu")
        elif path.suffix == ".npy":
            return torch.from_numpy(np.load(path))
        else:
            raise ValueError(f"Unsupported embedding format: {path.suffix}")

    def _load_actions(self, path: str) -> torch.Tensor:
        """加载 actions"""
        path = Path(path)
        if path.suffix == ".pt":
            return torch.load(path, map_location="cpu")
        elif path.suffix == ".npy":
            return torch.from_numpy(np.load(path))
        else:
            raise ValueError(f"Unsupported action format: {path.suffix}")

    def __len__(self) -> int:
        return len(self.embeddings)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = {"vla_embeddings": self.embeddings[idx]}
        if self.actions is not None:
            item["action_chunk"] = self.actions[idx]
        return item


def extract_vla_embeddings_from_dataset(
    dataset: TokenDataset,
    vla_model: torch.nn.Module,
    device: str = "cuda",
    batch_size: int = 32,
    output_path: str | None = None,
) -> torch.Tensor:
    """
    从 TokenDataset 提取 VLA embeddings。

    Args:
        dataset: TokenDataset
        vla_model: VLA 模型
        device: 设备
        batch_size: batch size
        output_path: 可选的输出路径

    Returns:
        embeddings: [N, num_tokens, hidden_dim]
    """
    vla_model.eval()
    vla_model = vla_model.to(device)

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=dataset.collate_fn,
    )

    all_embeddings = []

    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader):
            obs = batch["observation"]

            embeddings = vla_model.get_token_embeddings(obs)
            all_embeddings.append(embeddings.cpu())

            if batch_idx % 10 == 0:
                print(f"[extract_vla_embeddings] Processed {batch_idx * batch_size} / {len(dataset)}")

    embeddings = torch.cat(all_embeddings, dim=0)

    if output_path:
        torch.save(embeddings, output_path)
        print(f"[extract_vla_embeddings] Saved embeddings to {output_path}")

    return embeddings


def build_token_dataset(
    demo_path: str,
    output_dir: str,
    language_instruction: str = "",
) -> tuple[str, str]:
    """
    构建 token dataset。

    Args:
        demo_path: demo 数据路径
        output_dir: 输出目录
        language_instruction: 语言指令

    Returns:
        embeddings_path, actions_path
    """
    os.makedirs(output_dir, exist_ok=True)

    config = TokenDatasetConfig(
        demo_path=demo_path,
        language_instruction=language_instruction,
    )

    dataset = TokenDataset(config)

    embeddings_path = os.path.join(output_dir, "vla_embeddings.pt")
    actions_path = os.path.join(output_dir, "action_chunks.pt")

    embeddings = []
    actions = []

    for i in range(len(dataset)):
        item = dataset[i]
        embeddings.append(item["observation"].get("vla_embeddings", torch.zeros(1, 512, 1024)))
        actions.append(item["action_chunk"])

    embeddings = torch.stack(embeddings)
    actions = torch.stack(actions)

    torch.save(embeddings, embeddings_path)
    torch.save(actions, actions_path)

    print(f"[build_token_dataset] Saved to {output_dir}")

    return embeddings_path, actions_path
