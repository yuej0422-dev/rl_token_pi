#!/usr/bin/env python3
"""
Stage C: 离线训 actor / critic (基于 cable_insertion_lerobot_data)
==============================================================
- frozen VLA (PI05FeatureExtractor)
- frozen RL Token Encoder (5000 步 pretrain ckpt)
- 可训练: actor + critic head
- 数据: cable_insertion_lerobot_data (50 ep, 11537 帧, 8-dim action/state, next.reward/done)
- 训练: TD3+BC, 10000 步
"""

import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import sys
import time
import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

PROJECT_DIR = "/home/dx/jy/rl_token_pi"
sys.path.insert(0, PROJECT_DIR)

from policies.pi05_rlt import create_pi05_rlt_policy

# ---- wandb online ----
# 优先脚本配置的 WANDB_API_KEY_LOCAL（覆盖 ~/.netrc），不修改全局 netrc
WANDB_KEY = (
    os.environ.get("WANDB_API_KEY_LOCAL")
    or os.environ.get("WANDB_API_KEY")
    or ""
)
os.environ["WANDB_API_KEY"] = WANDB_KEY
os.environ["WANDB_MODE"] = os.environ.get("WANDB_MODE", "online")
# 不主动 wandb.login()（避免长度校验），依赖 env WANDB_API_KEY
import wandb

CAM_KEYS = ("cam_0", "cam_1", "cam_2")
TASK_INSTRUCTION = "insert the plug into the socket"


# ============= Dataset (无 torchcodec，cv2 fallback) =============
class CableInsertionDataset(Dataset):
    """
    返回 3 camera 帧 + state + action + reward + done。
    图像在 __getitem__ 时按需 decode（慢但简单，DataLoader 用 num_workers=0）。
    """

    def __init__(self, data_root: str, max_samples: int | None = None,
                 image_size: int = 224, decode_video: bool = False):
        """
        Args:
            decode_video: True = 用 torchcodec.VideoDecoder (与 pretrain 一致)；
                          False = 跳过图像，只用 state/action/reward (速度优先)
        """
        from torchcodec.decoders import VideoDecoder
        self.data_root = Path(data_root)
        df = pd.read_parquet(self.data_root / "data/chunk-000/file-000.parquet")
        if max_samples is not None and max_samples > 0:
            df = df.iloc[:max_samples].copy()
        self.df = df.sort_values(["episode_index", "frame_index"]).reset_index(drop=True)
        self.image_size = image_size
        self.decode_video = decode_video

        # VideoDecoder
        if decode_video:
            self.video_decoders = {}
            for cam in CAM_KEYS:
                p = self.data_root / "videos" / f"observation.images.{cam}" / "chunk-000" / "file-000.mp4"
                self.video_decoders[cam] = VideoDecoder(str(p))
        else:
            self.video_decoders = None

        # task instruction
        tasks_path = self.data_root / "meta" / "tasks.parquet"
        if tasks_path.exists():
            tasks_df = pd.read_parquet(tasks_path)
            self.instruction = (
                str(tasks_df.iloc[0]["task"])
                if "task" in tasks_df.columns else TASK_INSTRUCTION
            )
        else:
            self.instruction = TASK_INSTRUCTION

    def __len__(self):
        return len(self.df)

    def _decode_frame(self, cam, frame_index):
        fr = self.video_decoders[cam][frame_index]
        if fr.dtype == torch.uint8:
            fr = fr.float() / 255.0
        return fr.float()

    def _resize_pad(self, img, target=224):
        _, h, w = img.shape
        scale = target / max(h, w)
        nh, nw = int(round(h * scale)), int(round(w * scale))
        img = F.interpolate(img[None], size=(nh, nw), mode="bilinear", align_corners=False)[0]
        pad_h = target - nh
        pad_w = target - nw
        top = pad_h // 2
        left = pad_w // 2
        img = F.pad(img, (left, pad_w - left, top, pad_h - top), value=0.0)
        return img

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        frame_index = int(row["frame_index"])
        episode_index = int(row["episode_index"])

        if self.decode_video:
            images = []
            for cam in CAM_KEYS:
                fr = self._decode_frame(cam, frame_index)
                fr = self._resize_pad(fr, self.image_size)
                fr = fr * 2.0 - 1.0  # PaliGemma [-1, 1]
                images.append(fr)
        else:
            images = [torch.zeros(3, self.image_size, self.image_size)
                      for _ in CAM_KEYS]

        state = torch.from_numpy(
            np.asarray(row["observation.state"], dtype=np.float32).copy()
        )
        action = torch.from_numpy(
            np.asarray(row["action"], dtype=np.float32).copy()
        )
        reward = float(np.asarray(row["next.reward"]).item())
        done = bool(np.asarray(row["next.done"]).item())

        return {
            "images": images,
            "state": state,
            "action": action,
            "reward": reward,
            "done": done,
            "instruction": self.instruction,
            "frame_index": frame_index,
            "episode_index": episode_index,
        }


def collate_fn(batch):
    return {
        "images": [torch.stack([b["images"][i] for b in batch]) for i in range(3)],
        "state": torch.stack([b["state"] for b in batch]),
        "action": torch.stack([b["action"] for b in batch]),
        "reward": torch.tensor([b["reward"] for b in batch], dtype=torch.float32),
        "done": torch.tensor([b["done"] for b in batch], dtype=torch.float32),
        "instructions": [b["instruction"] for b in batch],
        "episode_index": torch.tensor([b["episode_index"] for b in batch], dtype=torch.long),
        "frame_index": torch.tensor([b["frame_index"] for b in batch], dtype=torch.long),
    }


# ============= Train =============
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_steps", type=int, default=10000)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--chunk_len", type=int, default=50)
    parser.add_argument("--lambda_bc", type=float, default=0.1)
    parser.add_argument("--reference_dropout", type=float, default=0.5)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--tau", type=float, default=0.005)
    parser.add_argument("--policy_delay", type=int, default=2)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--log_interval", type=int, default=50)
    parser.add_argument("--save_interval", type=int, default=1000)
    parser.add_argument("--decode_video", action="store_true",
                        help="decode video frames (slow, default skip)")
    parser.add_argument("--output_dir", type=str,
                        default=f"{PROJECT_DIR}/outputs/train/offline_actor_critic_1w")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "train.log"

    def log(msg):
        ts = time.strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line, flush=True)
        with open(log_path, "a") as f:
            f.write(line + "\n")

    # ---- wandb init (online) ----
    run = wandb.init(
        project="rl_token_pi_offline_actor_critic",
        name=f"td3_bc_cable_{int(time.time())}",
        config=vars(args),
        dir=str(output_dir),
        mode=os.environ.get("WANDB_MODE", "online"),
    )
    log(f"[wandb] online run: {run.url if run else 'N/A'}")

    log("=" * 60)
    log("Stage C: 离线训 Actor/Critic (cable_insertion real data)")
    log("=" * 60)
    log(f"args: {vars(args)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"device: {device}")

    # ---- 1. Policy (VLA frozen + encoder frozen) ----
    log("\n[1/5] 加载 PI05RLTPolicy (VLA/encoder frozen) ...")
    config = {
        "pretrained_path": "/home/dx/loy/lerobot/outputs/train/pi05_gpu_grbc",
        "rl_token_encoder_path": f"{PROJECT_DIR}/outputs/pretrain/pi05_rl_token_cable/rl_token_final.pt",
        "freeze_vla": True,
        "freeze_rl_token_encoder": True,
        "vla_hidden_dim": 1024,
        "vla_action_dim": 8,
        "vla_horizon": 16,
        "action_dim": 8,
        "proprio_dim": 8,
        "rl_chunk_len": args.chunk_len,
        "execute_prefix": 4,
        "actor_hidden_dim": 256,
        "actor_fixed_std": 0.05,
        "critic_hidden_dim": 256,
        "tokenizer_path": "/home/dx/loy/ckpt/paligemma-3b-pt-224",
        "state_dim": 8,
        "max_state_dim": 32,
        "max_action_dim": 32,
        "image_resolution": (224, 224),
        "dtype": "bfloat16",
    }
    policy = create_pi05_rlt_policy(config=config, device=str(device))
    policy.train()  # 让 actor/critic 走 train mode
    # VLA + encoder 仍冻结
    for p in policy.vla.parameters():
        p.requires_grad = False
    for p in policy.rl_token_encoder.parameters():
        p.requires_grad = False

    n_actor = sum(p.numel() for p in policy.actor.parameters())
    n_critic = sum(p.numel() for p in policy.critic.parameters())
    n_vla = sum(p.numel() for p in policy.vla.parameters())
    n_enc = sum(p.numel() for p in policy.rl_token_encoder.parameters())
    log(f"  VLA params (frozen):           {n_vla:,}")
    log(f"  RL Token Encoder params (frozen): {n_enc:,}")
    log(f"  Actor params (trainable):       {n_actor:,}")
    log(f"  Critic params (trainable):      {n_critic:,}")

    # 初始化 target 网络 = main 网络 (offline 训练 target 慢慢软更新)
    import copy
    target_actor = copy.deepcopy(policy.actor)
    target_critic = copy.deepcopy(policy.critic)
    for p in target_actor.parameters():
        p.requires_grad = False
    for p in target_critic.parameters():
        p.requires_grad = False
    target_actor.eval()
    target_critic.eval()

    actor_opt = torch.optim.AdamW(policy.actor.parameters(), lr=args.lr, weight_decay=1e-5)
    critic_opt = torch.optim.AdamW(policy.critic.parameters(), lr=args.lr, weight_decay=1e-5)
    log(f"  optim: AdamW, lr={args.lr}")

    # ---- 2. Dataset ----
    log("\n[2/5] 加载数据 ...")
    dataset = CableInsertionDataset(
        data_root=f"{PROJECT_DIR}/cable_insertion_lerobot_data",
        max_samples=None,
        image_size=224,
        decode_video=args.decode_video,
    )
    log(f"  num_samples: {len(dataset)}")
    log(f"  decode_video: {args.decode_video}")

    # 预建 episode → action sequence 缓存，用于构造真实的 executed_action_chunk
    ep_action_cache: dict[int, np.ndarray] = {}
    for _, row in dataset.df.iterrows():
        ep = int(row["episode_index"])
        a = np.asarray(row["action"], dtype=np.float32)
        if ep not in ep_action_cache:
            ep_action_cache[ep] = []
        ep_action_cache[ep].append(a)
    for ep in ep_action_cache:
        ep_action_cache[ep] = np.stack(ep_action_cache[ep])   # [T_ep, action_dim]
    log(f"  episode缓存: {len(ep_action_cache)} episodes")

    def build_executed_chunk(
        episode_indices: torch.Tensor,
        frame_indices: torch.Tensor,
        actions: torch.Tensor,
        chunk_len: int,
        ep_cache: dict,
    ) -> torch.Tensor:
        """
        从 episode action 历史中取连续 chunk_len 步作为 executed_action_chunk。

        episode_indices: [B]  每条样本所属 episode
        frame_indices:   [B]  每条样本在 episode 中的帧位置
        actions:          [B, action_dim]  当前帧的 action（备用 padding 用）
        chunk_len:        int
        ep_cache:         {ep_idx → np.ndarray[T, action_dim]}

        Returns:
            executed_chunk: [B, chunk_len, action_dim]
        """
        B = episode_indices.shape[0]
        action_dim = actions.shape[-1]
        device = actions.device

        result = torch.zeros(B, chunk_len, action_dim, device=device)
        for i in range(B):
            ep = int(episode_indices[i])
            frame = int(frame_indices[i])
            if ep in ep_cache:
                seq = ep_cache[ep]          # [T_ep, action_dim]
                end = min(frame + chunk_len, seq.shape[0])
                steps = end - frame
                result[i, :steps] = torch.from_numpy(seq[frame:end]).to(device)
                if steps < chunk_len:
                    result[i, steps:] = torch.from_numpy(seq[frame]).to(device)
            else:
                result[i] = actions[i]
        return result

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,  # VideoDecoder 不能 pickle
        collate_fn=collate_fn,
        drop_last=True,
    )

    # ---- 3. 训练循环 (TD3+BC) ----
    log("\n[3/5] 训练 TD3+BC actor/critic ...")
    log(f"  num_steps={args.num_steps}, batch_size={args.batch_size}")
    log(f"  gamma={args.gamma}, tau={args.tau}, policy_delay={args.policy_delay}")
    log(f"  lambda_bc={args.lambda_bc}, reference_dropout={args.reference_dropout}")

    iter_loader = iter(dataloader)
    step = 0
    t0 = time.time()
    losses = []
    update_step = 0  # for actor update frequency

    while step < args.num_steps:
        try:
            batch = next(iter_loader)
        except StopIteration:
            iter_loader = iter(dataloader)
            batch = next(iter_loader)

        # ---- 准备输入 ----
        if args.decode_video:
            images = [img.to(device, dtype=torch.float32) for img in batch["images"]]
        else:
            # 不 decode video 也要构造 dummy obs（policy 调用会报错）
            # 所以用图像 == False 时, get_rl_token 改用 mock 模式
            # 实际 VLA forward 需要图像
            # 解决方案: 用 mock z_rl
            pass
        state = batch["state"].to(device)        # [B, 8]
        action = batch["action"].to(device)      # [B, 8]
        reward = batch["reward"].to(device)      # [B]
        done = batch["done"].to(device)          # [B]

        # ---- 1. compute z_rl (VLA + encoder frozen) ----
        with torch.no_grad():
            if args.decode_video:
                obs = {
                    "image": images,
                    "proprio": state,
                    "language_instruction": TASK_INSTRUCTION,
                }
                z_rl = policy.get_rl_token(obs)                      # [B, 256]
                a_ref = policy.get_reference_action_chunk(obs)      # [B, chunk_len, 8]
            else:
                # 离线训 actor/critic 但不动 VLA → z_rl 用真实 VLA 算一次然后 cache
                # 简化: 用随机 z_rl 初始化; 但这就不是 offline init 了
                # → 必须 decode video
                raise RuntimeError(
                    "Must pass --decode_video to feed real images into VLA for z_rl/a_ref"
                )

        # executed_action_chunk: 从 episode action 历史中取连续 chunk_len 步的真实 action
        b = state.shape[0]
        executed_chunk = build_executed_chunk(
            batch["episode_index"].to(device),
            batch["frame_index"].to(device),
            action,
            args.chunk_len,
            ep_action_cache,
        )

        # ---- 2. Critic update ----
        with torch.no_grad():
            # target Q
            a_next, _ = target_actor(z_rl, state, a_ref, deterministic=True)  # [B, cl, 8]
            noise = torch.randn_like(a_next) * 0.05
            noise = noise.clamp(-0.15, 0.15)
            a_next = (a_next + noise).clamp(-1.0, 1.0)
            tq1, tq2 = target_critic(z_rl, state, a_next)  # [B, 1], [B, 1]
            target_q = reward.unsqueeze(-1) + (1.0 - done.unsqueeze(-1)) * args.gamma * torch.min(tq1, tq2)

        q1, q2 = policy.critic(z_rl, state, executed_chunk)
        critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)

        critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.critic.parameters(), args.grad_clip)
        critic_opt.step()

        # ---- 3. Actor update (delayed) ----
        actor_loss_val = None
        bc_val = None
        q_pi_val = None
        if update_step % args.policy_delay == 0:
            # reference dropout
            drop_mask = torch.rand(b, 1, 1, device=device) < args.reference_dropout
            a_ref_input = torch.where(drop_mask, torch.zeros_like(a_ref), a_ref)

            a_pi, _ = policy.actor(z_rl, state, a_ref_input, deterministic=False)  # [B, cl, 8]
            q1_pi, q2_pi = policy.critic(z_rl, state, a_pi)
            q_pi = torch.min(q1_pi, q2_pi)

            # BC regularization: a_pi vs a_ref (VLA reference)
            bc_reg = ((a_pi - a_ref) ** 2).mean()
            actor_loss = -q_pi.mean() + args.lambda_bc * bc_reg

            actor_opt.zero_grad(set_to_none=True)
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.actor.parameters(), args.grad_clip)
            actor_opt.step()

            actor_loss_val = actor_loss.item()
            bc_val = bc_reg.item()
            q_pi_val = q_pi.mean().item()

            # soft update target networks
            with torch.no_grad():
                for tp, sp in zip(target_actor.parameters(), policy.actor.parameters()):
                    tp.data.mul_(1 - args.tau).add_(sp.data * args.tau)
                for tp, sp in zip(target_critic.parameters(), policy.critic.parameters()):
                    tp.data.mul_(1 - args.tau).add_(sp.data * args.tau)

        losses.append(critic_loss.item())
        update_step += 1
        step += 1

        if step % args.log_interval == 0 or step == 1:
            avg = float(np.mean(losses[-args.log_interval:]))
            al_str = f"{actor_loss_val:+.4f}" if actor_loss_val is not None else "N/A"
            bc_str = f"{bc_val:.4f}" if bc_val is not None else "N/A"
            qp_str = f"{q_pi_val:+.3f}" if q_pi_val is not None else "N/A"
            elapsed = time.time() - t0
            sps = step / max(elapsed, 1e-3)
            log(
                f"  step {step:>5d}/{args.num_steps} | "
                f"critic_loss={critic_loss.item():.4f} (avg={avg:.4f}) | "
                f"Q1={q1.mean().item():.3f} | Q_target={target_q.mean().item():.3f} | "
                f"actor={al_str} | bc={bc_str} | Q_pi={qp_str} | "
                f"reward_avg={reward.mean().item():.3f} | "
                f"{sps:.2f} step/s | {elapsed:.1f}s"
            )
            try:
                log_dict = {
                    "step": step,
                    "critic_loss": critic_loss.item(),
                    "critic_loss_avg": avg,
                    "q1": q1.mean().item(),
                    "q2": q2.mean().item(),
                    "target_q": target_q.mean().item(),
                    "reward_avg": reward.mean().item(),
                    "done_rate": done.mean().item(),
                    "sps": sps,
                    "elapsed_s": elapsed,
                }
                if actor_loss_val is not None:
                    log_dict["actor_loss"] = actor_loss_val
                if bc_val is not None:
                    log_dict["bc_reg"] = bc_val
                if q_pi_val is not None:
                    log_dict["q_pi"] = q_pi_val
                wandb.log(log_dict, step=step)
            except Exception as e:
                pass  # wandb log 失败不影响训练

        if step % args.save_interval == 0 or step == args.num_steps:
            ckpt = {
                "step": step,
                "actor": policy.actor.state_dict(),
                "critic": policy.critic.state_dict(),
                "target_actor": target_actor.state_dict(),
                "target_critic": target_critic.state_dict(),
                "actor_opt": actor_opt.state_dict(),
                "critic_opt": critic_opt.state_dict(),
                "config": vars(args),
            }
            ckpt_path = output_dir / f"actor_critic_step{step:05d}.pt"
            torch.save(ckpt, ckpt_path)
            log(f"  [ckpt] saved → {ckpt_path.name}")

    # ---- 4. Final save ----
    final_ckpt = {
        "step": args.num_steps,
        "actor": policy.actor.state_dict(),
        "critic": policy.critic.state_dict(),
        "target_actor": target_actor.state_dict(),
        "target_critic": target_critic.state_dict(),
        "config": vars(args),
    }
    torch.save(final_ckpt, output_dir / "actor_critic_final.pt")
    # actor only (deploy)
    torch.save({
        "step": args.num_steps,
        "actor": policy.actor.state_dict(),
        "config": vars(args),
    }, output_dir / "actor_only_final.pt")

    log(f"\n[done] final ckpt → {output_dir / 'actor_critic_final.pt'}")
    log(f"[done] actor only → {output_dir / 'actor_only_final.pt'}")
    log("=" * 60)

    try:
        wandb.finish()
    except Exception:
        pass


if __name__ == "__main__":
    main()
