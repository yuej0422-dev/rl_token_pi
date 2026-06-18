"""
Replay Buffer with mixed source sampling.

支持 vla_warmup, rl_online, human_intervention, demo 等多种数据源的混合采样。
"""

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch


@dataclass
class ReplayBufferConfig:
    """Replay Buffer 配置"""
    capacity: int = 100000
    store_raw_obs: bool = True
    store_rl_token: bool = False
    store_raw_vla_embeddings: bool = False

    sample_ratio: dict[str, float] = field(default_factory=lambda: {
        "rl_online": 0.5,
        "human_intervention": 0.3,
        "vla_warmup": 0.2,
    })

    min_size_before_train: int = 500


class Transition:
    """
    单个 transition 的数据结构。

    存储 RL Token 训练所需的所有信息。
    """

    def __init__(self, data: dict[str, Any]):
        self.data = data
        self.timestamp = time.time()

    def to_dict(self) -> dict[str, Any]:
        return self.data.copy()

    def get(self, key: str, default: Any = None) -> Any:
        return self.data.get(key, default)


class ReplayBuffer:
    """
    混合采样 Replay Buffer。

    支持：
    - 多种数据源 (source)
    - 按比例混合采样
    - 最大容量限制
    """

    def __init__(self, config: ReplayBufferConfig | dict | None = None):
        if config is None:
            config = ReplayBufferConfig()
        elif isinstance(config, dict):
            config = ReplayBufferConfig(**config)

        self.config = config
        self.capacity = config.capacity

        self._buffers: dict[str, deque] = {}
        for source in config.sample_ratio.keys():
            self._buffers[source] = deque(maxlen=config.capacity)

        self._metadata: dict[str, list] = {
            "timestamps": [],
            "policy_versions": [],
            "is_interventions": [],
        }

        self._total_added = 0
        self._stats = {
            "num_added": 0,
            "num_sampled": 0,
            "empty_samples": 0,
        }

    def add(
        self,
        transition: dict[str, Any] | Transition,
        source: str = "rl_online",
    ) -> bool:
        """
        添加一个 transition。

        Args:
            transition: transition dict
            source: 数据来源 ('rl_online', 'human_intervention', 'vla_warmup', 'demo')

        Returns:
            True if added successfully
        """
        if isinstance(transition, Transition):
            transition = transition.to_dict()

        if source not in self._buffers:
            self._buffers[source] = deque(maxlen=self.capacity)

        self._buffers[source].append(transition)
        self._total_added += 1

        self._metadata["timestamps"].append(time.time())
        self._metadata["policy_versions"].append(transition.get("policy_version", -1))
        self._metadata["is_interventions"].append(transition.get("is_intervention", False))

        return True

    def add_batch(
        self,
        transitions: list[dict[str, Any]],
        sources: list[str] | None = None,
    ):
        """
        批量添加 transitions。

        Args:
            transitions: list of transition dicts
            sources: 对应的 source list，如果为 None 则从 transition 中取 source 字段
        """
        if sources is None:
            sources = [t.get("source", "rl_online") for t in transitions]

        for transition, source in zip(transitions, sources):
            self.add(transition, source)

    def sample_mixed(
        self,
        batch_size: int,
        ratios: dict[str, float] | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        混合采样。

        Args:
            batch_size: 采样数量
            ratios: 各 source 的采样比例

        Returns:
            batch dict 包含所有字段的 tensors
        """
        if ratios is None:
            ratios = self.config.sample_ratio

        available_sources = {
            source: ratio
            for source, ratio in ratios.items()
            if source in self._buffers and len(self._buffers[source]) > 0
        }

        if not available_sources:
            self._stats["empty_samples"] += 1
            return self._empty_batch(batch_size)

        total_ratio = sum(available_sources.values())
        adjusted_ratios = {k: v / total_ratio for k, v in available_sources.items()}

        batch_per_source = {
            source: max(1, int(batch_size * ratio))
            for source, ratio in adjusted_ratios.items()
        }

        remainder = batch_size - sum(batch_per_source.values())
        if remainder > 0:
            first_source = next(iter(adjusted_ratios))
            batch_per_source[first_source] += remainder

        all_transitions = []
        for source, n in batch_per_source.items():
            n = min(n, len(self._buffers[source]))
            samples = list(np.random.choice(
                list(self._buffers[source]),
                size=n,
                replace=False,
            ))
            all_transitions.extend(samples)

        batch = self._collate_transitions(all_transitions)
        self._stats["num_sampled"] += len(all_transitions)

        return batch

    def sample(self, batch_size: int, source: str | None = None) -> dict[str, torch.Tensor]:
        """
        从指定 source 采样，或均匀采样所有 source。

        Args:
            batch_size: 采样数量
            source: 如果指定，只从该 source 采样

        Returns:
            batch dict
        """
        if source is not None:
            if source not in self._buffers or len(self._buffers[source]) == 0:
                return self._empty_batch(batch_size)
            samples = list(np.random.choice(
                list(self._buffers[source]),
                size=batch_size,
                replace=False,
            ))
        else:
            all_transitions = []
            for buf in self._buffers.values():
                all_transitions.extend(buf)
            if len(all_transitions) == 0:
                return self._empty_batch(batch_size)
            samples = list(np.random.choice(
                all_transitions,
                size=min(batch_size, len(all_transitions)),
                replace=False,
            ))

        return self._collate_transitions(samples)

    def _collate_transitions(self, transitions: list[dict]) -> dict[str, torch.Tensor]:
        """
        将 list of dicts 转换为 batched tensors。
        """
        if len(transitions) == 0:
            return self._empty_batch(1)

        batch = {}

        required_keys = [
            "obs",
            "next_obs",
            "proprio",
            "next_proprio",
            "reference_action_chunk",
            "policy_action_chunk",
            "executed_action_chunk",
            "reward",
            "done",
            "discount_steps",
        ]

        for key in required_keys:
            values = []
            for t in transitions:
                val = t.get(key)
                if val is None:
                    if key == "discount_steps":
                        val = 1
                    elif key in ["reward", "done"]:
                        val = 0.0 if key == "reward" else False
                    else:
                        val = None

                if isinstance(val, torch.Tensor):
                    values.append(val)
                elif isinstance(val, np.ndarray):
                    values.append(torch.from_numpy(val))
                else:
                    values.append(torch.tensor(val))

            try:
                batch[key] = torch.stack(values)
            except Exception:
                batch[key] = torch.tensor([v if not isinstance(v, torch.Tensor) else v.item() for v in values])

        batch["source"] = [t.get("source", "unknown") for t in transitions]
        batch["is_intervention"] = torch.tensor([t.get("is_intervention", False) for t in transitions])
        batch["policy_version"] = torch.tensor([t.get("policy_version", -1) for t in transitions])

        return batch

    def _empty_batch(self, batch_size: int) -> dict[str, torch.Tensor]:
        """返回空的 batch"""
        return {
            "obs": torch.zeros(batch_size, 1),
            "next_obs": torch.zeros(batch_size, 1),
            "proprio": torch.zeros(batch_size, 14),
            "next_proprio": torch.zeros(batch_size, 14),
            "reference_action_chunk": torch.zeros(batch_size, 50, 7),
            "policy_action_chunk": torch.zeros(batch_size, 50, 7),
            "executed_action_chunk": torch.zeros(batch_size, 50, 7),
            "reward": torch.zeros(batch_size),
            "done": torch.zeros(batch_size, dtype=torch.bool),
            "discount_steps": torch.ones(batch_size, dtype=torch.long),
            "source": ["empty"] * batch_size,
            "is_intervention": torch.zeros(batch_size, dtype=torch.bool),
            "policy_version": torch.zeros(batch_size, dtype=torch.long),
        }

    def __len__(self) -> int:
        """返回 buffer 中所有 transition 的总数"""
        return sum(len(buf) for buf in self._buffers.values())

    @property
    def size(self) -> int:
        """返回 buffer 大小"""
        return len(self)

    @property
    def ready_for_training(self) -> bool:
        """是否准备好开始训练"""
        return len(self) >= self.config.min_size_before_train

    def get_size_by_source(self, source: str) -> int:
        """获取某个 source 的 buffer 大小"""
        if source not in self._buffers:
            return 0
        return len(self._buffers[source])

    def get_stats(self) -> dict:
        """获取统计信息"""
        total = len(self)
        stats = {
            "total": total,
            "ready_for_training": self.ready_for_training,
            "min_required": self.config.min_size_before_train,
            **self._stats,
        }

        for source, buf in self._buffers.items():
            stats[f"size_{source}"] = len(buf)

        return stats

    def clear(self, source: str | None = None):
        """
        清除 buffer。

        Args:
            source: 如果指定，只清除该 source；否则清除所有
        """
        if source is not None:
            if source in self._buffers:
                self._buffers[source].clear()
        else:
            for buf in self._buffers.values():
                buf.clear()
            self._metadata = {k: [] for k in self._metadata}
            self._total_added = 0

    def save(self, path: str):
        """保存 buffer 到文件"""
        import pickle
        state = {
            "buffers": {k: list(v) for k, v in self._buffers.items()},
            "metadata": self._metadata,
            "total_added": self._total_added,
            "config": self.config,
        }
        with open(path, "wb") as f:
            pickle.dump(state, f)

    def load(self, path: str):
        """从文件加载 buffer"""
        import pickle
        with open(path, "rb") as f:
            state = pickle.load(f)
        self._buffers = {k: deque(v, maxlen=self.capacity) for k, v in state["buffers"].items()}
        self._metadata = state["metadata"]
        self._total_added = state["total_added"]


def create_replay_buffer(config: dict) -> ReplayBuffer:
    """创建 replay buffer 的便捷函数"""
    return ReplayBuffer(config)
