"""
Stage B: RL Token 预训练（cable_insertion）

按 rl_token_pi_project_revised.md §4 重新实现：
- 冻结 PI05 VLA (william-yue_pi05_base)；
- 提取 VLA 内部 token embeddings（paligemma 图像 + 文本）；
- 训练 RLTokenEncoder (Transformer) + RLTokenDecoder (Transformer)；
- Loss = MSE(pred_embeddings, target_embeddings) + std_reg。

用法：
    python -m pretrain.train_rl_token \
        --config configs/pretrain_rl_token_cable.json \
        --demo_path /home/dx/jy/rl_token_pi/cable_insertion_lerobot_data \
        --output_dir outputs/pretrain/pi05_rl_token_cable \
        --device cuda
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

# 离线/线程安全
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

# torchcodec 视频解码
from torchcodec.decoders import VideoDecoder

# 把项目根目录加入 sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from policies.common.rlt_tokenizer import RLTokenConfig, RLTokenEncoder, RLTokenDecoder
from policies.pi05_rlt.pi05_feature_extractor import PI05FeatureExtractor

torch.set_grad_enabled(True)


# ================================================================ #
# 1.  Dataset
# ================================================================ #
CAM_KEYS = ("cam_0", "cam_1", "cam_2")
TASK_INSTRUCTION = "insert the plug into the socket"


class CableInsertionParquetDataset(Dataset):
    """
    从 cable_insertion_lerobot_data 读取 state/action/reward/done，
    视频帧通过 torchcodec VideoDecoder 按需解码。
    """

    def __init__(
        self,
        data_root: str,
        max_samples: int | None = None,
        chunk_size: int = 8,
    ):
        self.data_root = Path(data_root)
        self.chunk_size = chunk_size
        df = pd.read_parquet(self.data_root / "data/chunk-000/file-000.parquet")
        if max_samples is not None and max_samples > 0:
            df = df.iloc[:max_samples].copy()
        self.df = df.reset_index(drop=True)

        # 打开 VideoDecoder（懒加载 num_frames）
        self.video_decoders: dict[str, VideoDecoder] = {}
        for cam in CAM_KEYS:
            p = self.data_root / "videos" / f"observation.images.{cam}" / "chunk-000" / "file-000.mp4"
            self.video_decoders[cam] = VideoDecoder(str(p))

        # 提取一个 reference frame 以初始化 PaliGemma 预处理
        sample0 = self.video_decoders["cam_0"][0]
        self._ref_h, self._ref_w = sample0.shape[-2], sample0.shape[-1]
        # 视频是 CHW float [0,1]（torchcodec 默认）
        # cam_0 是 256x256，cam_1/2 是 128x128

        # 读取 tasks.parquet 获取语言指令
        tasks_path = self.data_root / "meta" / "tasks.parquet"
        if tasks_path.exists():
            tasks_df = pd.read_parquet(tasks_path)
            self.instruction = (
                str(tasks_df.iloc[0]["task"])
                if "task" in tasks_df.columns
                else TASK_INSTRUCTION
            )
        else:
            self.instruction = TASK_INSTRUCTION

    def __len__(self) -> int:
        return len(self.df)

    def _decode_frame(self, cam: str, frame_index: int) -> torch.Tensor:
        """返回 [3, H, W] float32 in [0, 1]"""
        # torchcodec 返回 [C, H, W] uint8 or [T, C, H, W] float
        fr = self.video_decoders[cam][frame_index]
        if fr.dtype == torch.uint8:
            fr = fr.float() / 255.0
        return fr.float()  # [3, H, W] in [0,1]

    def _resize_pad(self, img: torch.Tensor, target: int = 224) -> torch.Tensor:
        """Resize + pad to square (target, target)，保比例。"""
        _, h, w = img.shape
        scale = target / max(h, w)
        nh, nw = int(round(h * scale)), int(round(w * scale))
        img = F.interpolate(img[None], size=(nh, nw), mode="bilinear", align_corners=False)[0]
        pad_h = target - nh
        pad_w = target - nw
        # left/right padding 居中
        top = pad_h // 2
        left = pad_w // 2
        img = F.pad(img, (left, pad_w - left, top, pad_h - top), value=0.0)
        return img

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        frame_index = int(row["frame_index"])

        # 3 相机帧
        images = []
        for cam in CAM_KEYS:
            fr = self._decode_frame(cam, frame_index)
            fr = self._resize_pad(fr, 224)  # → [3, 224, 224] in [0,1]
            fr = fr * 2.0 - 1.0  # PaliGemma 要 [-1,1]
            images.append(fr)

        # state / action
        state = torch.from_numpy(np.asarray(row["observation.state"], dtype=np.float32).copy())
        action = torch.from_numpy(np.asarray(row["action"], dtype=np.float32).copy())

        # next.reward / next.done（int）
        reward = float(np.asarray(row["next.reward"]).item())
        done = bool(np.asarray(row["next.done"]).item())

        return {
            "images": images,            # list[3] of [3,224,224] in [-1,1]
            "state": state,              # [8]
            "action": action,            # [8]
            "instruction": self.instruction,
            "reward": reward,
            "done": done,
            "frame_index": frame_index,
        }


def collate_fn(batch: list[dict]) -> dict:
    """自定义 collate：images 列表也 stack 成 [B, 3, 3, 224, 224]，再 split。"""
    out = {}
    out["images_cam0"] = torch.stack([b["images"][0] for b in batch])
    out["images_cam1"] = torch.stack([b["images"][1] for b in batch])
    out["images_cam2"] = torch.stack([b["images"][2] for b in batch])
    out["state"] = torch.stack([b["state"] for b in batch])
    out["action"] = torch.stack([b["action"] for b in batch])
    out["instructions"] = [b["instruction"] for b in batch]
    out["reward"] = torch.tensor([b["reward"] for b in batch], dtype=torch.float32)
    out["done"] = torch.tensor([b["done"] for b in batch], dtype=torch.bool)
    out["frame_index"] = torch.tensor([b["frame_index"] for b in batch], dtype=torch.long)
    return out


# ================================================================ #
# 2.  Config
# ================================================================ #
class CFG:
    # paths
    pretrained_path = "/home/dx/jy/rl_token_pi/ckpt/william-yue_pi05_base"
    tokenizer_path = "/home/dx/loy/ckpt/paligemma-3b-pt-224"
    data_root = "/home/dx/jy/rl_token_pi/cable_insertion_lerobot_data"
    output_dir = "/home/dx/jy/rl_token_pi/outputs/pretrain/pi05_rl_token_cable"

    # 模型
    rl_token_dim = 256
    encoder_num_layers = 2
    encoder_num_heads = 4
    target_token_std = 0.5
    lambda_std = 0.01
    max_state_dim = 32
    max_action_dim = 32

    # 训练
    batch_size = 8
    num_steps = 5000
    lr = 1e-4
    weight_decay = 1e-5
    grad_clip = 1.0
    save_interval = 1000
    log_interval = 20

    # 数据
    max_samples: int | None = None  # None=用全部


# ================================================================ #
# 3.  Tokenization helper
# ================================================================ #
class TextTokenizer:
    """
    用 AutoTokenizer 直接把 instruction 转 tokens / masks。
    绕过 TokenizerProcessorStep 的 EnvTransition 依赖，更轻量。
    """

    def __init__(self, tokenizer_path: str, max_length: int, device: str):
        from transformers import AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        self.max_length = max_length
        self.device = device

    def encode(self, instructions: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            tokens: [B, max_length] int64
            masks:  [B, max_length] bool (True = valid)
        """
        enc = self.tokenizer(
            instructions,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        tokens = enc["input_ids"].to(self.device).long()
        masks = enc["attention_mask"].to(self.device).bool()
        return tokens, masks


# ================================================================ #
# 4.  Train loop
# ================================================================ #
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--demo_path", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--num_steps", type=int, default=None)
    parser.add_argument("--learning_rate", type=float, default=None)
    parser.add_argument("--save_interval", type=int, default=None)
    parser.add_argument("--log_interval", type=int, default=None)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    return parser.parse_args()


def load_config(args: argparse.Namespace) -> CFG:
    cfg = CFG()
    if args.config is not None and Path(args.config).exists():
        with open(args.config) as f:
            j = json.load(f)
        for k, v in j.get("rl_token", {}).items():
            setattr(cfg, k, v)
        for k, v in j.get("train", {}).items():
            setattr(cfg, k, v)
        if j.get("policy", {}).get("pretrained_path"):
            cfg.pretrained_path = j["policy"]["pretrained_path"]
        if j.get("dataset", {}).get("root"):
            cfg.data_root = j["dataset"]["root"]
    if args.demo_path:
        cfg.data_root = args.demo_path
    if args.output_dir:
        cfg.output_dir = args.output_dir
    if args.batch_size:
        cfg.batch_size = args.batch_size
    if args.num_steps:
        cfg.num_steps = args.num_steps
    if args.learning_rate:
        cfg.lr = args.learning_rate
    if args.save_interval:
        cfg.save_interval = args.save_interval
    if args.log_interval:
        cfg.log_interval = args.log_interval
    if args.max_samples:
        cfg.max_samples = args.max_samples
    cfg.output_dir = str(cfg.output_dir)
    return cfg


def main():
    args = parse_args()
    cfg = load_config(args)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Stage B: RL Token Pretraining (cable_insertion)")
    print("=" * 60)
    print(f"  pretrained_path: {cfg.pretrained_path}")
    print(f"  data_root:       {cfg.data_root}")
    print(f"  output_dir:      {cfg.output_dir}")
    print(f"  batch_size:      {cfg.batch_size}, num_steps: {cfg.num_steps}, lr: {cfg.lr}")
    print(f"  rl_token_dim:    {cfg.hidden_dim}, enc_layers: {cfg.encoder_num_layers}")

    # ---- wandb 局部密钥（不污染全局） ----
    wandb_key = os.environ.get("WANDB_API_KEY_LOCAL", "").strip()
    if wandb_key:
        os.environ["WANDB_API_KEY"] = wandb_key
        os.environ["WANDB_MODE"] = os.environ.get("WANDB_MODE", "online")
        try:
            import wandb
            wandb.login(key=wandb_key, relogin=True, force=True)
            wandb.init(
                project="rl_token_pi_cable_pretrain",
                name=f"pi05_rl_token_{int(time.time())}",
                config=cfg.__dict__,
                dir=cfg.output_dir,
            )
            print(f"[wandb] logged in (mode={os.environ['WANDB_MODE']})")
        except Exception as e:
            print(f"[wandb] init failed: {e}, continuing without wandb")

    # ---- 加载 frozen PI05 + tokenizer ----
    extractor = _make_extractor(cfg, device)
    text_tok = TextTokenizer(cfg.tokenizer_path, max_length=200, device=str(device))

    # ---- RL Token encoder/decoder ----
    rl_token_cfg = RLTokenConfig(
        hidden_dim=1024,
        num_layers=cfg.encoder_num_layers,
        num_heads=cfg.encoder_num_heads,
        target_token_std=cfg.target_token_std,
        lambda_std=cfg.lambda_std,
    )
    encoder = RLTokenEncoder(rl_token_cfg).to(device)
    decoder = RLTokenDecoder(rl_token_cfg).to(device)
    print(f"[model] encoder params: {sum(p.numel() for p in encoder.parameters()):,}")
    print(f"[model] decoder params: {sum(p.numel() for p in decoder.parameters()):,}")

    # ---- 数据 ----
    dataset = CableInsertionParquetDataset(
        data_root=cfg.data_root,
        max_samples=cfg.max_samples,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=0,  # VideoDecoder 不可 pickle
        collate_fn=collate_fn,
        drop_last=True,
        pin_memory=False,
    )
    print(f"[data] {len(dataset)} samples, {len(dataloader)} batches/epoch")

    # ---- 优化器 ----
    optim = torch.optim.AdamW(
        list(encoder.parameters()) + list(decoder.parameters()),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )

    # ---- 训练循环 ----
    print("\n[train] starting...")
    step = 0
    t0 = time.time()
    encoder.train()
    decoder.train()
    iter_loader = iter(dataloader)

    while step < cfg.num_steps:
        try:
            batch = next(iter_loader)
        except StopIteration:
            iter_loader = iter(dataloader)
            batch = next(iter_loader)

        # 准备输入
        images = [
            batch["images_cam0"].to(device, dtype=torch.float32),
            batch["images_cam1"].to(device, dtype=torch.float32),
            batch["images_cam2"].to(device, dtype=torch.float32),
        ]
        img_masks = [torch.ones(images[0].shape[0], dtype=torch.bool, device=device) for _ in range(3)]
        tokens, text_masks = text_tok.encode(batch["instructions"])

        # 1. frozen VLA forward features
        with torch.no_grad():
            feat = extractor.forward_features(images, img_masks, tokens, text_masks)
            target_emb = feat["token_embeddings"].to(dtype=torch.float32)  # [B, N, 1024]
            pad_mask = feat["pad_mask"]  # [B, N] bool

        # 2. encoder → z_rl
        z_rl = encoder(target_emb)  # [B, hidden_dim]

        # 3. decoder → pred_emb
        # decoder 接受 [B, N, hidden_dim] target queries
        pred_emb = decoder(z_rl, target_embeddings=target_emb)  # [B, N, 1024]

        # 4. loss
        # 只在有效 token (pad_mask=True) 上算 MSE
        diff = (pred_emb - target_emb.detach()) ** 2
        diff = diff.mean(dim=-1)  # [B, N]
        n_valid = pad_mask.float().sum().clamp(min=1.0)
        recon_loss = (diff * pad_mask.float()).sum() / n_valid

        z_std = z_rl.std(dim=0).mean()
        std_reg = F.relu(torch.tensor(cfg.target_token_std, device=device) - z_std)
        loss = recon_loss + cfg.lambda_std * std_reg

        # 5. backward + step
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(encoder.parameters(), cfg.grad_clip)
        torch.nn.utils.clip_grad_norm_(decoder.parameters(), cfg.grad_clip)
        optim.step()

        step += 1
        if step % cfg.log_interval == 0 or step == 1:
            with torch.no_grad():
                # per-token MSE for logging
                per_token_mse = (diff * pad_mask.float()).sum(dim=0) / pad_mask.float().sum(dim=0).clamp(min=1.0)
            msg = (
                f"  step {step:5d}/{cfg.num_steps} | loss {loss.item():.4f} "
                f"| recon {recon_loss.item():.4f} | std_reg {std_reg.item():.4f} "
                f"| z_mean {z_rl.mean().item():.3f} | z_std {z_std.item():.3f} "
                f"| z_norm {z_rl.norm(dim=-1).mean().item():.3f} "
                f"| pred_norm {pred_emb.norm(dim=-1).mean().item():.3f} "
                f"| tgt_norm {target_emb.norm(dim=-1).mean().item():.3f} "
                f"| per_token_mse (max/min) {per_token_mse.max().item():.3f}/{per_token_mse.min().item():.3f} "
                f"| elapsed {time.time()-t0:.1f}s"
            )
            print(msg, flush=True)
            _maybe_wandb_log({
                "step": step,
                "loss": loss.item(),
                "recon_loss": recon_loss.item(),
                "std_reg": std_reg.item(),
                "z_mean": z_rl.mean().item(),
                "z_std": z_std.item(),
                "z_norm": z_rl.norm(dim=-1).mean().item(),
                "pred_embedding_norm": pred_emb.norm(dim=-1).mean().item(),
                "target_embedding_norm": target_emb.norm(dim=-1).mean().item(),
                "per_token_mse_max": per_token_mse.max().item(),
                "per_token_mse_min": per_token_mse.min().item(),
            })

        if step % cfg.save_interval == 0 or step == cfg.num_steps:
            ckpt = {
                "encoder": encoder.state_dict(),
                "decoder": decoder.state_dict(),
                "step": step,
                "config": cfg.__dict__,
                "rl_token_config": {
                    "hidden_dim": rl_token_cfg.hidden_dim,
                    "num_layers": rl_token_cfg.num_layers,
                    "num_heads": rl_token_cfg.num_heads,
                    "target_token_std": rl_token_cfg.target_token_std,
                    "lambda_std": rl_token_cfg.lambda_std,
                    "dim_feedforward_mult": rl_token_cfg.dim_feedforward_mult,
                    "activation": rl_token_cfg.activation,
                },
                "extractor_config": {
                    "pretrained_path": cfg.pretrained_path,
                    "tokenizer_path": cfg.tokenizer_path,
                    "hidden_dim": 1024,
                    "image_resolution": [224, 224],
                    "max_state_dim": cfg.max_state_dim,
                    "max_action_dim": cfg.max_action_dim,
                },
            }
            ckpt_path = Path(cfg.output_dir) / f"rl_token_step{step:05d}.pt"
            torch.save(ckpt, ckpt_path)
            print(f"  [ckpt] saved → {ckpt_path}")
            # best
            torch.save(ckpt, Path(cfg.output_dir) / "rl_token_best.pt")

    # ---- final ----
    print("\n[train] DONE")
    final_path = Path(cfg.output_dir) / "rl_token_final.pt"
    torch.save({
        "encoder": encoder.state_dict(),
        "decoder": decoder.state_dict(),
        "step": step,
        "config": cfg.__dict__,
        "rl_token_config": {
            "hidden_dim": rl_token_cfg.hidden_dim,
            "num_layers": rl_token_cfg.num_layers,
            "num_heads": rl_token_cfg.num_heads,
            "target_token_std": rl_token_cfg.target_token_std,
            "lambda_std": rl_token_cfg.lambda_std,
            "dim_feedforward_mult": rl_token_cfg.dim_feedforward_mult,
            "activation": rl_token_cfg.activation,
        },
        "extractor_config": {
            "pretrained_path": cfg.pretrained_path,
            "tokenizer_path": cfg.tokenizer_path,
            "hidden_dim": 1024,
            "image_resolution": [224, 224],
            "max_state_dim": cfg.max_state_dim,
            "max_action_dim": cfg.max_action_dim,
        },
    }, final_path)
    print(f"  [final] saved → {final_path}")
    torch.save({"encoder": encoder.state_dict(), "config": rl_token_cfg.__dict__},
               Path(cfg.output_dir) / "rl_token_encoder_only.pt")
    print("  [encoder_only] saved (drop decoder per §4.8)")

    _maybe_wandb_finish()


def _make_extractor(cfg: CFG, device: str):
    from policies.pi05_rlt.pi05_feature_extractor import PI05FeatureExtractor as _PI05
    from policies.pi05_rlt.pi05_feature_extractor import PI05FeatureExtractorConfig
    return _PI05(PI05FeatureExtractorConfig(
        pretrained_path=cfg.pretrained_path,
        tokenizer_path=cfg.tokenizer_path,
        state_dim=8,
        action_dim=8,
        max_state_dim=cfg.max_state_dim,
        max_action_dim=cfg.max_action_dim,
        hidden_dim=1024,
        image_resolution=(224, 224),
        device=str(device),
        dtype="bfloat16",
    ))


def _maybe_wandb_log(d: dict):
    if "WANDB_API_KEY_LOCAL" not in os.environ:
        return
    try:
        import wandb
        if wandb.run is not None:
            wandb.log(d)
    except Exception:
        pass


def _maybe_wandb_finish():
    try:
        import wandb
        if wandb.run is not None:
            wandb.finish()
    except Exception:
        pass


if __name__ == "__main__":
    main()
