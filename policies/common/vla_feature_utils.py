"""
VLA Feature Extraction Utilities.

从 frozen VLA 模型提取 token embeddings 和 reference actions。
"""

from dataclasses import dataclass
from typing import Any, Protocol

import torch
import torch.nn as nn


@dataclass
class VLAFeatures:
    """VLA 提取的特征容器"""

    token_embeddings: torch.Tensor
    reference_action_chunk: torch.Tensor
    hidden_states: torch.Tensor | None = None


class VLAInterface(Protocol):
    """VLA 模型的最小接口协议"""

    def forward_features(
        self,
        observation: dict[str, Any],
        language_instruction: str | None = None,
        proprio: torch.Tensor | None = None,
        return_token_embeddings: bool = False,
    ) -> dict[str, torch.Tensor]: ...

    def sample_action_chunk(
        self,
        observation: dict[str, Any],
        language_instruction: str | None = None,
        proprio: torch.Tensor | None = None,
    ) -> torch.Tensor: ...

    def get_token_embeddings(
        self,
        observation: dict[str, Any],
        language_instruction: str | None = None,
        proprio: torch.Tensor | None = None,
    ) -> torch.Tensor: ...


class MockVLA:
    """
    Mock VLA for testing without actual PI0/PI05 weights.
    """

    def __init__(
        self,
        hidden_dim: int = 1024,
        action_dim: int = 7,
        vla_horizon: int = 16,
        num_tokens: int = 512,
    ):
        self.hidden_dim = hidden_dim
        self.action_dim = action_dim
        self.vla_horizon = vla_horizon
        self.num_tokens = num_tokens

        self.eval()

    @torch.no_grad()
    def forward_features(
        self,
        observation: dict[str, Any],
        language_instruction: str | None = None,
        proprio: torch.Tensor | None = None,
        return_token_embeddings: bool = False,
    ) -> dict[str, torch.Tensor]:
        batch_size = self._get_batch_size(observation)
        outputs = {}

        if return_token_embeddings:
            token_emb = torch.randn(
                batch_size, self.num_tokens, self.hidden_dim, device=self._get_device()
            )
            outputs["token_embeddings"] = token_emb

        return outputs

    @torch.no_grad()
    def sample_action_chunk(
        self,
        observation: dict[str, Any],
        language_instruction: str | None = None,
        proprio: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch_size = self._get_batch_size(observation)
        device = self._get_device()
        return torch.randn(batch_size, self.vla_horizon, self.action_dim, device=device)

    @torch.no_grad()
    def get_token_embeddings(
        self,
        observation: dict[str, Any],
        language_instruction: str | None = None,
        proprio: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.forward_features(
            observation,
            language_instruction,
            proprio,
            return_token_embeddings=True,
        )["token_embeddings"]

    def _get_batch_size(self, observation: dict[str, Any]) -> int:
        if "image" in observation:
            img = observation["image"]
            if isinstance(img, torch.Tensor):
                return img.shape[0]
            elif isinstance(img, list):
                return len(img)
        return 1

    def _get_device(self) -> torch.device:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def freeze(self):
        """冻结所有参数"""
        for p in self.parameters():
            p.requires_grad = False
        self.eval()


class VLACachedFeatures:
    """
    缓存 VLA 特征的包装器，避免重复计算。

    如果 store_rl_token=True，训练时直接使用缓存的 token；
    否则每次动态计算（可处理 VLA/encoder 更新后的情况）。
    """

    def __init__(
        self,
        vla: VLAInterface,
        encoder: nn.Module | None = None,
        store_rl_token: bool = False,
    ):
        self.vla = vla
        self.encoder = encoder
        self.store_rl_token = store_rl_token
        self._cache: dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def get_features(
        self,
        obs: dict[str, Any],
        language_instruction: str | None = None,
        proprio: torch.Tensor | None = None,
    ) -> VLAFeatures:
        """
        获取 VLA 特征。

        Args:
            obs: observation dict
            language_instruction: 语言指令
            proprio: 本体感知状态

        Returns:
            VLAFeatures 包含 token_embeddings 和 reference_action_chunk
        """
        cache_key = self._make_cache_key(obs, language_instruction, proprio)

        if cache_key in self._cache:
            return self._cache[cache_key]

        token_embeddings = self.vla.get_token_embeddings(obs, language_instruction, proprio)
        reference_action_chunk = self.vla.sample_action_chunk(obs, language_instruction, proprio)

        features = VLAFeatures(
            token_embeddings=token_embeddings,
            reference_action_chunk=reference_action_chunk,
        )

        if self.store_rl_token and self.encoder is not None:
            features.rl_token = self.encoder(token_embeddings)

        if self.store_rl_token:
            self._cache[cache_key] = features

        return features

    def _make_cache_key(
        self,
        obs: dict[str, Any],
        language_instruction: str | None,
        proprio: torch.Tensor | None,
    ) -> str:
        """简单的 cache key 生成"""
        obs_hash = str(hash(str(obs)))[:16]
        lang = language_instruction or ""
        return f"{obs_hash}_{hash(lang)}"

    def clear_cache(self):
        """清除缓存"""
        self._cache.clear()

    def get_rl_token(
        self,
        obs: dict[str, Any],
        language_instruction: str | None = None,
        proprio: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        获取 RL token。如果 store_rl_token=True，直接返回缓存；
        否则动态计算。
        """
        if self.store_rl_token:
            features = self.get_features(obs, language_instruction, proprio)
            return features.rl_token
        else:
            with torch.no_grad():
                token_embeddings = self.vla.get_token_embeddings(
                    obs, language_instruction, proprio
                )
                if self.encoder is not None:
                    return self.encoder(token_embeddings)
                else:
                    return token_embeddings.mean(dim=1)


def extract_vla_embeddings(
    vla: VLAInterface,
    obs: dict[str, Any],
    language_instruction: str | None = None,
    proprio: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    从 VLA 提取 token embeddings 的便捷函数。

    Args:
        vla: VLA 模型
        obs: observation dict
        language_instruction: 可选的语言指令
        proprio: 可选的本体感知

    Returns:
        token_embeddings: [B, N, hidden_dim]
    """
    return vla.get_token_embeddings(obs, language_instruction, proprio)


def extract_reference_action_chunk(
    vla: VLAInterface,
    obs: dict[str, Any],
    chunk_len: int,
    language_instruction: str | None = None,
    proprio: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    从 VLA 提取 reference action chunk。

    Args:
        vla: VLA 模型
        obs: observation dict
        chunk_len: 需要的 chunk 长度
        language_instruction: 可选的语言指令
        proprio: 可选的本体感知

    Returns:
        reference_action_chunk: [B, chunk_len, action_dim]
    """
    with torch.no_grad():
        full_chunk = vla.sample_action_chunk(obs, language_instruction, proprio)
        return full_chunk[:, :chunk_len, :]
