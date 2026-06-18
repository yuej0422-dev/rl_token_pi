"""
PI05 Feature Extractor.

包装 lerobot PI05Policy，暴露 forward_features / get_token_embeddings /
sample_action_chunk，用于 RL Token 预训练阶段提取 VLA 内部 token embeddings。

设计要点：
1. PI05Policy.from_pretrained 加载 william-yue_pi05_base（包含 model.safetensors + config.json）。
2. 构造与 SFT 一致的 PI05Config（state_dim=8, action_dim=8, max_state_dim=8, max_action_dim=8）。
3. forward_features 走 paligemma 路径，避开 action expert：
   - embed_image(3 视角) → image_emb [B, 256, 2048] × 3
   - embed_language_tokens(text) → lang_emb [B, T, 2048]
   - concat + Linear(2048, hidden_dim) → vla_token_embeddings [B, N, hidden_dim]
4. hidden_dim=1024（与 gemma_expert hidden 对齐，与 RLTokenConfig.hidden_dim 匹配）。
5. 整个 module 永远 eval + requires_grad=False，预训练阶段不更新任何 VLA 参数。
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class PI05FeatureExtractorConfig:
    pretrained_path: str
    tokenizer_path: str
    state_dim: int = 8
    action_dim: int = 8
    max_state_dim: int = 32
    max_action_dim: int = 32
    hidden_dim: int = 1024  # 公共 token embedding 维度
    image_resolution: tuple[int, int] = (224, 224)
    paligemma_variant: str = "gemma_2b"
    action_expert_variant: str = "gemma_300m"
    chunk_size: int = 50
    n_action_steps: int = 50
    num_inference_steps: int = 10
    tokenizer_max_length: int = 200
    device: str = "cuda"
    dtype: str = "bfloat16"


class PI05FeatureExtractor(nn.Module):
    """
    只读包装：从 PI05 提取 token embeddings / reference action chunk。

    不训练 VLA 参数；只暴露 RL Token 预训练所需的两种特征。
    """

    def __init__(self, config: PI05FeatureExtractorConfig):
        super().__init__()
        self.config = config
        self.device = torch.device(config.device)
        self.dtype = getattr(torch, config.dtype)

        # ---- 1. 构造 PI05Config ----
        from lerobot.policies.pi05 import PI05Config, PI05Policy
        from lerobot.configs.types import FeatureType, PolicyFeature
        from lerobot.processor import TokenizerProcessorStep
        from lerobot.policies.pi05.processor_pi05 import Pi05PrepareStateTokenizerProcessorStep

        self.pi05_config = PI05Config(
            max_action_dim=config.max_action_dim,
            max_state_dim=config.max_state_dim,
            device=str(self.device),
        )
        self.pi05_config.input_features = {
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=[config.state_dim]),
            "observation.images.cam_0": PolicyFeature(
                type=FeatureType.VISUAL, shape=[3, *config.image_resolution]
            ),
            "observation.images.cam_1": PolicyFeature(
                type=FeatureType.VISUAL, shape=[3, *config.image_resolution]
            ),
            "observation.images.cam_2": PolicyFeature(
                type=FeatureType.VISUAL, shape=[3, *config.image_resolution]
            ),
        }
        self.pi05_config.output_features = {
            "action": PolicyFeature(type=FeatureType.ACTION, shape=[config.action_dim])
        }
        self.pi05_config.chunk_size = config.chunk_size
        self.pi05_config.n_action_steps = config.n_action_steps
        self.pi05_config.image_resolution = list(config.image_resolution)
        self.pi05_config.tokenizer_max_length = config.tokenizer_max_length

        # ---- 2. 加载 PI05Policy ----
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        self.policy = PI05Policy.from_pretrained(config.pretrained_path, config=self.pi05_config)
        self.policy = self.policy.to(self.device)
        self.policy.eval()
        for p in self.policy.parameters():
            p.requires_grad_(False)

        # ---- 3. 冻结的 token projection (paligemma 2048 → hidden_dim) ----
        # 用截断 + zero-pad 的固定投影，避免引入可学习参数
        proj = torch.zeros(config.hidden_dim, 2048, dtype=torch.float32)
        # 取前 hidden_dim 维作为线性投影（等价于 [I, 0; 0, 0] 的 block 矩阵）
        n = min(config.hidden_dim, 2048)
        proj[:n, :n] = torch.eye(n, dtype=torch.float32)
        self.register_buffer("token_proj", proj.to(self.device))
        self.token_proj.requires_grad_(False)

        # ---- 4. 准备 tokenizer / state prep processor（用于 sample_action_chunk） ----
        self.tokenizer_step = TokenizerProcessorStep(
            tokenizer_name=config.tokenizer_path,
            max_length=config.tokenizer_max_length,
            padding_side="right",
            padding="max_length",
        )
        # 同步持有直接可调用的 AutoTokenizer（绕过 EnvTransition 依赖）
        from transformers import AutoTokenizer
        self.text_tok = AutoTokenizer.from_pretrained(config.tokenizer_path)
        self.state_prep = Pi05PrepareStateTokenizerProcessorStep(
            max_state_dim=config.max_state_dim
        )

        # 缓存空 action / 常量 timestep（用于 sample_action_chunk）
        self._zero_noise_cache: torch.Tensor | None = None

    # ------------------------------------------------------------------ #
    #  Image / language embedding (frozen VLA internal)
    # ------------------------------------------------------------------ #
    def _embed_images(self, images: list[torch.Tensor], img_masks: list[torch.Tensor]):
        """
        images: list of [B, 3, H, W], len=3 (cam_0/1/2)
        img_masks: list of [B] bool
        returns: [B, total_img_tokens, 2048], pad_mask[B, total_img_tokens], att_mask[B, total_img_tokens]
        """
        embs = []
        pad_masks = []
        for img, mask in zip(images, img_masks, strict=True):
            # paligemma embed_image
            img_emb = self.policy.model.paligemma_with_expert.embed_image(img.to(self.device, dtype=self.dtype))
            bsize, num_img_embs = img_emb.shape[:2]
            embs.append(img_emb)
            pad_masks.append(mask[:, None].expand(bsize, num_img_embs).to(self.device))
        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.zeros(pad_masks.shape, dtype=torch.bool, device=self.device)
        return embs, pad_masks, att_masks

    def _embed_language(self, tokens: torch.Tensor, masks: torch.Tensor):
        """
        tokens: [B, T] int64
        masks:  [B, T] bool
        returns: [B, T, 2048]
        """
        lang_emb = self.policy.model.paligemma_with_expert.embed_language_tokens(
            tokens.to(self.device)
        )
        # scale by sqrt(dim) per openpi convention
        lang_emb = lang_emb * math.sqrt(lang_emb.shape[-1])
        lang_emb = lang_emb.to(dtype=self.dtype)
        return lang_emb

    @torch.no_grad()
    def forward_features(
        self,
        images: list[torch.Tensor],
        img_masks: list[torch.Tensor],
        tokens: torch.Tensor,
        text_masks: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """
        提取 VLA 内部 token embeddings。

        Returns:
            dict with:
              - "token_embeddings": [B, N, hidden_dim]   (paligemma 图像 + 文本 token)
              - "pad_mask":         [B, N] bool
              - "att_mask":         [B, N] bool (0=prefix; image+lang 不 attend to action)
        """
        img_emb, img_pad, img_att = self._embed_images(images, img_masks)
        lang_emb = self._embed_language(tokens, text_masks)

        bsize = img_emb.shape[0]
        lang_pad = text_masks.to(self.device)
        lang_att = torch.zeros(lang_pad.shape, dtype=torch.bool, device=self.device)

        embs = torch.cat([img_emb, lang_emb], dim=1)
        pad_masks = torch.cat([img_pad, lang_pad], dim=1).bool()
        att_masks = torch.cat([img_att, lang_att], dim=1).bool()

        # 2048 → hidden_dim 投影（buffer, frozen）
        embs_1024 = F.linear(embs.to(self.token_proj.dtype), self.token_proj)  # [B, N, hidden_dim]
        embs_1024 = embs_1024.to(dtype=self.dtype)

        return {
            "token_embeddings": embs_1024,
            "pad_mask": pad_masks,
            "att_mask": att_masks,
        }

    # ------------------------------------------------------------------ #
    #  Reference action chunk (用于在线 RL 阶段的 PI05RLTPolicy.act)
    # ------------------------------------------------------------------ #
    # 注：RL Token 预训练阶段不需要 sample_action_chunk；这里仅留接口，
    # 在线 RL 时再启用。PI05Pytorch.sample_actions 走完整 denoising，
    # 推理延迟较高；本类只暴露不直接调用。

    # ------------------------------------------------------------------ #
    #  Convenience: 用 raw obs dict 走完整流程
    # ------------------------------------------------------------------ #
    def encode(
        self,
        images: list[torch.Tensor],
        img_masks: list[torch.Tensor],
        tokens: torch.Tensor,
        text_masks: torch.Tensor,
    ) -> torch.Tensor:
        """返回 [B, N, hidden_dim] VLA token embeddings。"""
        out = self.forward_features(images, img_masks, tokens, text_masks)
        return out["token_embeddings"]

    # ------------------------------------------------------------------ #
    #  VLAInterface 适配层（满足 policies/common/vla_feature_utils.VLAInterface）
    # ------------------------------------------------------------------ #
    # 约定 observation dict:
    #   {
    #     "image": Tensor[B, 3, H, W] in [0,1] 或 list[Tensor[B, 3, H, W]],
    #     "proprio": Tensor[B, proprio_dim],  # 保留供调用方使用
    #     "language_instruction": str | list[str] | None,  # 若 None，使用 default instruction
    #   }
    DEFAULT_INSTRUCTION = "insert the plug into the socket"

    def _build_images_from_obs(self, observation: dict) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """
        从 observation 构造 3 camera 的 images + masks（[−1, 1] 范围，224×224）。

        兼容以下 image 格式：
        - obs["image"] is list[Tensor[B, 3, H, W]]（多视角，期望正好 3 个）
        - obs["image"] is Tensor[B, 3, H, W]（单视角，复制 3 次）
        - obs["images"] is list[Tensor[B, 3, H, W]]（多视角，期望正好 3 个）
        - obs["image"] is dict {"cam_0": ..., "cam_1": ..., "cam_2": ...}
        """
        device = self.device
        dtype = self.dtype
        target = self.config.image_resolution

        # 取出 3 视角的 image tensor
        if "images" in observation and isinstance(observation["images"], list):
            imgs = list(observation["images"])
        elif isinstance(observation.get("image"), list):
            imgs = list(observation["image"])
        elif isinstance(observation.get("image"), dict):
            imgs = [
                observation["image"]["cam_0"],
                observation["image"]["cam_1"],
                observation["image"]["cam_2"],
            ]
        else:
            # 退化：单一 image 复用 3 次
            img = observation.get("image")
            if img is None:
                raise ValueError(
                    "observation must contain 'image' (Tensor or list[Tensor]) or 'images' (list[Tensor])"
                )
            imgs = [img] * 3

        if len(imgs) != 3:
            # PI05 期望正好 3 视角
            raise ValueError(f"PI05 expects exactly 3 camera views, got {len(imgs)}")

        # 预处理: resize to 224, [0,1]→[−1,1]
        images = []
        for img in imgs:
            img = img.to(device, dtype=torch.float32)
            if img.dim() == 3:
                img = img.unsqueeze(0)  # [1, 3, H, W]
            if img.shape[-2] != target[0] or img.shape[-1] != target[1]:
                img = F.interpolate(img, size=target, mode="bilinear", align_corners=False)
            img = img * 2.0 - 1.0  # [0, 1] → [-1, 1]
            images.append(img.to(dtype))

        masks = [torch.ones(images[0].shape[0], dtype=torch.bool, device=device) for _ in range(3)]
        return images, masks

    def _tokenize_for_obs(self, observation: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """
        从 observation 拿到 language tokens / masks。

        优先使用 observation["language_tokens"] / ["language_attention_mask"]（已 tokenized）；
        否则用 observation["language_instruction"]（str 或 list[str]）调 tokenizer。
        """
        device = self.device
        if "language_tokens" in observation and "language_attention_mask" in observation:
            return (
                observation["language_tokens"].to(device).long(),
                observation["language_attention_mask"].to(device).bool(),
            )

        lang = observation.get("language_instruction") or self.DEFAULT_INSTRUCTION
        if isinstance(lang, str):
            lang = [lang]
        bsize = observation.get("proprio").shape[0] if "proprio" in observation else (
            observation["image"].shape[0] if isinstance(observation.get("image"), torch.Tensor) else 1
        )
        lang = (lang * bsize)[:bsize] if len(lang) < bsize else lang[:bsize]
        # 直接调底层 transformers tokenizer（与 PI05Policy.predict_action_chunk 等价）
        out = self.tokenizer_step.input_tokenizer(
            lang,
            padding="max_length",
            max_length=self.config.tokenizer_max_length,
            truncation=True,
            padding_side="right",
            return_tensors="pt",
        )
        tokens = out["input_ids"]
        text_masks = out["attention_mask"]
        return tokens.to(device).long(), text_masks.to(device).bool()

    @torch.no_grad()
    def forward_features(
        self,
        observation: dict,
        language_instruction: str | None = None,
        proprio: torch.Tensor | None = None,
        return_token_embeddings: bool = False,
    ) -> dict[str, torch.Tensor]:
        """
        VLAInterface.forward_features：返回 dict（VLAInterface 协议要求）。

        Args:
            observation: dict
            language_instruction: 可选 override observation 里的 language_instruction
            proprio: 可选 override observation 里的 proprio
            return_token_embeddings: 必须为 True 才返回 token_embeddings
        """
        # 兼容两种 signature：
        # - 4 参 VLAInterface 版本（observation, language_instruction, proprio, return_token_embeddings）
        # - 4 参 raw 版本（images, img_masks, tokens, text_masks）
        if isinstance(observation, list) and all(isinstance(x, torch.Tensor) for x in observation):
            return self._raw_forward_features(observation[0], observation[1], observation[2], observation[3])
        # 把 language_instruction 注入 obs 后再走标准路径
        obs = dict(observation)
        if language_instruction is not None:
            obs["language_instruction"] = language_instruction
        if proprio is not None:
            obs["proprio"] = proprio
        images, img_masks = self._build_images_from_obs(obs)
        tokens, text_masks = self._tokenize_for_obs(obs)
        out = self._raw_forward_features(images, img_masks, tokens, text_masks)
        if not return_token_embeddings:
            return {}
        return out

    def _raw_forward_features(
        self,
        images: list[torch.Tensor],
        img_masks: list[torch.Tensor],
        tokens: torch.Tensor,
        text_masks: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """原始 forward_features（保持原签名以便 stage B 预训练脚本直接调用）。"""
        img_emb, img_pad, img_att = self._embed_images(images, img_masks)
        lang_emb = self._embed_language(tokens, text_masks)

        bsize = img_emb.shape[0]
        lang_pad = text_masks.to(self.device)
        lang_att = torch.zeros(lang_pad.shape, dtype=torch.bool, device=self.device)

        embs = torch.cat([img_emb, lang_emb], dim=1)
        pad_masks = torch.cat([img_pad, lang_pad], dim=1).bool()
        att_masks = torch.cat([img_att, lang_att], dim=1).bool()

        embs_1024 = F.linear(embs.to(self.token_proj.dtype), self.token_proj)  # [B, N, hidden_dim]
        embs_1024 = embs_1024.to(dtype=self.dtype)

        return {
            "token_embeddings": embs_1024,
            "pad_mask": pad_masks,
            "att_mask": att_masks,
        }

    @torch.no_grad()
    def get_token_embeddings(
        self,
        observation: dict,
        language_instruction: str | None = None,
        proprio: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """VLAInterface.get_token_embeddings：返回 [B, N, hidden_dim]。"""
        out = self.forward_features(
            observation, language_instruction, proprio, return_token_embeddings=True
        )
        return out["token_embeddings"]

    @torch.no_grad()
    def sample_action_chunk(
        self,
        observation: dict,
        language_instruction: str | None = None,
        proprio: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        VLAInterface.sample_action_chunk：调用 PI05Policy.predict_action_chunk 走完整 denoising。

        Returns:
            action_chunk: [B, n_action_steps, action_dim]
        """
        obs = dict(observation)
        if language_instruction is not None:
            obs["language_instruction"] = language_instruction
        if proprio is not None:
            obs["proprio"] = proprio

        # 构造 policy 期望的 batch dict
        images, img_masks = self._build_images_from_obs(obs)
        tokens, text_masks = self._tokenize_for_obs(obs)

        batch = {}
        for i, cam_key in enumerate(("cam_0", "cam_1", "cam_2")):
            batch[f"observation.images.{cam_key}"] = images[i].to(torch.float32)
            batch[f"observation.image_masks.{cam_key}"] = img_masks[i]
        batch["observation.language.tokens"] = tokens
        batch["observation.language.attention_mask"] = text_masks
        if "proprio" in obs and obs["proprio"] is not None:
            batch["observation.state"] = obs["proprio"].to(torch.float32)

        action = self.policy.predict_action_chunk(batch)
        return action.to(dtype=torch.float32)


def build_feature_extractor(
    pretrained_path: str,
    tokenizer_path: str,
    state_dim: int = 8,
    action_dim: int = 8,
    hidden_dim: int = 1024,
    image_resolution: tuple[int, int] = (224, 224),
    device: str = "cuda",
    dtype: str = "bfloat16",
) -> PI05FeatureExtractor:
    cfg = PI05FeatureExtractorConfig(
        pretrained_path=pretrained_path,
        tokenizer_path=tokenizer_path,
        state_dim=state_dim,
        action_dim=action_dim,
        hidden_dim=hidden_dim,
        image_resolution=image_resolution,
        device=device,
        dtype=dtype,
    )
    return PI05FeatureExtractor(cfg)
