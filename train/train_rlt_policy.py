#!/usr/bin/env python3
"""
Stage C: RL Policy 训练测试
验证RLT policy能正常训练推理
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
import cv2
import json
from tqdm import tqdm

torch.set_grad_enabled(True)
print("=" * 60)
print("Stage C: RL Policy Training Test")
print("=" * 60)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"device: {device}")

# ============ 配置 ============
class CFG:
    ckpt_dir = Path("/home/dx/loy/lerobot/outputs/train/pi05_gpu_grbc")
    tokenizer_path = "/home/dx/loy/ckpt/paligemma-3b-pt-224"
    data_root = Path("/home/dx/jy/rl_token_pi/cable_insertion_lerobot_data")
    rl_token_path = Path("/home/dx/jy/rl_token_pi/outputs/pretrain/rl_token_best.pt")
    output_dir = Path("/home/dx/jy/rl_token_pi/outputs/train")
    
    # 模型
    rl_token_dim = 1024
    actor_hidden_dim = 256
    critic_hidden_dim = 256
    chunk_len = 50
    
    # 训练
    batch_size = 32
    num_updates = 100
    actor_lr = 3e-4
    critic_lr = 3e-4
    gamma = 0.99
    tau = 0.005
    policy_delay = 2
    lambda_bc = 0.1
    reference_dropout = 0.5
    grad_clip = 10.0

cfg = CFG()
cfg.output_dir.mkdir(parents=True, exist_ok=True)

# ============ 1. 加载PI05 + RLTokenEncoder ============
print("\n[1/6] 加载PI05 + RLTokenEncoder...")

from lerobot.policies.pi05 import PI05Policy, PI05Config
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.processor import (
    AddBatchDimensionProcessorStep, DeviceProcessorStep, NormalizerProcessorStep,
    RenameObservationsProcessorStep, UnnormalizerProcessorStep,
    PolicyProcessorPipeline,
)
from lerobot.processor.converters import policy_action_to_transition, transition_to_policy_action
from lerobot.policies.pi05.processor_pi05 import Pi05PrepareStateTokenizerProcessorStep
from lerobot.processor.tokenizer_processor import TokenizerProcessorStep

config = PI05Config(max_action_dim=8, max_state_dim=8, device=device)
config.input_features = {
    "observation.state": PolicyFeature(type=FeatureType.STATE, shape=[8]),
    "observation.images.cam_0": PolicyFeature(type=FeatureType.VISUAL, shape=[3, 480, 640]),
    "observation.images.cam_1": PolicyFeature(type=FeatureType.VISUAL, shape=[3, 480, 640]),
    "observation.images.cam_2": PolicyFeature(type=FeatureType.VISUAL, shape=[3, 480, 640]),
}
config.output_features = {"action": PolicyFeature(type=FeatureType.ACTION, shape=[8])}

policy = PI05Policy.from_pretrained(str(cfg.ckpt_dir), device=device)
policy.eval()
for p in policy.parameters():
    p.requires_grad = False
print("  PI05 frozen OK")

# 加载stats
with open(cfg.data_root / "meta/stats.json") as f:
    stats = json.load(f)
for k in stats:
    for k2 in stats[k]:
        if isinstance(stats[k][k2], list):
            stats[k][k2] = torch.tensor(stats[k][k2])

input_steps = [
    RenameObservationsProcessorStep(rename_map={}),
    AddBatchDimensionProcessorStep(),
    NormalizerProcessorStep(
        features={**config.input_features, **config.output_features},
        norm_map=config.normalization_mapping,
        stats=stats,
    ),
    Pi05PrepareStateTokenizerProcessorStep(max_state_dim=config.max_state_dim),
    TokenizerProcessorStep(tokenizer_name=cfg.tokenizer_path, max_length=config.tokenizer_max_length, padding_side="right", padding="max_length"),
    DeviceProcessorStep(device=device),
]
preprocessor = PolicyProcessorPipeline(steps=input_steps, name="policy_preprocessor")
print("  Preprocessor OK")

# 加载RLTokenEncoder
class RLTokenEncoder(nn.Module):
    def __init__(self, action_dim, hidden_dim=256, token_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, token_dim),
        )
    
    def forward(self, action_features):
        return self.net(action_features)

rl_token_encoder = RLTokenEncoder(action_dim=8, hidden_dim=cfg.actor_hidden_dim, token_dim=cfg.rl_token_dim).to(device)
ckpt = torch.load(cfg.rl_token_path, map_location=device)
rl_token_encoder.load_state_dict(ckpt["encoder"])
rl_token_encoder.eval()
for p in rl_token_encoder.parameters():
    p.requires_grad = False
print(f"  RLTokenEncoder loaded from {cfg.rl_token_path}")

# ============ 2. Dataset ============
print("\n[2/6] 构建Dataset...")

class FullDataset(Dataset):
    def __init__(self, data_root, max_samples=200):
        self.df = pd.read_parquet(data_root / "data/chunk-000/file-000.parquet")
        self.df = self.df[:max_samples]
        self.data_root = data_root
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        obs = {
            "observation.state": torch.from_numpy(row["observation.state"].copy()).float(),
        }
        for cam in ["cam_0", "cam_1", "cam_2"]:
            vid_path = self.data_root / "videos" / f"observation.images.{cam}" / "chunk-000" / "file-000.mp4"
            cap = cv2.VideoCapture(str(vid_path))
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(row["frame_index"]))
            ret, frame = cap.read()
            cap.release()
            if ret:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                if cam == "cam_0":
                    frame = cv2.resize(frame, (256, 256))
                else:
                    frame = cv2.resize(frame, (128, 128))
                obs[f"observation.images.{cam}"] = torch.from_numpy(frame).permute(2, 0, 1).float() / 255.0
        
        action = torch.from_numpy(row["action"].copy()).float()
        reward = torch.tensor(0.0)  # fake reward
        done = torch.tensor(False)
        return {"obs": obs, "action": action, "reward": reward, "done": done}

dataset = FullDataset(cfg.data_root, max_samples=200)
dataloader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True, num_workers=0, drop_last=True)
print(f"  Dataset: {len(dataset)} samples, {len(dataloader)} batches")

# ============ 3. Actor + Critic ============
print("\n[3/6] 创建Actor + Critic...")

class GaussianChunkActor(nn.Module):
    def __init__(self, token_dim, action_dim, chunk_len, hidden_dim=256, fixed_std=0.05):
        super().__init__()
        self.action_dim = action_dim
        self.chunk_len = chunk_len
        self.fixed_std = fixed_std
        self.max_xyz = 0.02
        self.max_rot = 0.05
        self.max_gripper = 1.0
        in_dim = token_dim + action_dim * chunk_len
        out_dim = action_dim * chunk_len
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim),
        )
    
    def forward(self, z_rl, a_ref, deterministic=False):
        x = torch.cat([z_rl, a_ref.flatten(1)], dim=-1)
        mean = self.net(x).view(-1, self.chunk_len, self.action_dim)
        if deterministic:
            return mean
        noise = torch.randn_like(mean) * self.fixed_std
        action = mean + noise
        return action

class TwinQCritic(nn.Module):
    def __init__(self, token_dim, action_dim, chunk_len, hidden_dim=256):
        super().__init__()
        # critic直接接收flattened action
        in_dim = token_dim + action_dim * chunk_len
        
        def make_q():
            return nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1),
            )
        self.q1 = make_q()
        self.q2 = make_q()
    
    def forward(self, z_rl, action_chunk):
        # action_chunk: [B, chunk_len, action_dim]
        x = torch.cat([z_rl, action_chunk.flatten(1)], dim=-1)
        return self.q1(x), self.q2(x)

action_dim = 8
actor = GaussianChunkActor(token_dim=cfg.rl_token_dim, action_dim=action_dim, chunk_len=cfg.chunk_len, hidden_dim=cfg.actor_hidden_dim).to(device)
critic = TwinQCritic(token_dim=cfg.rl_token_dim, action_dim=action_dim, chunk_len=cfg.chunk_len, hidden_dim=cfg.critic_hidden_dim).to(device)
actor_target = GaussianChunkActor(token_dim=cfg.rl_token_dim, action_dim=action_dim, chunk_len=cfg.chunk_len, hidden_dim=cfg.actor_hidden_dim).to(device)
critic_target = TwinQCritic(token_dim=cfg.rl_token_dim, action_dim=action_dim, chunk_len=cfg.chunk_len, hidden_dim=cfg.critic_hidden_dim).to(device)

# 同步target网络
actor_target.load_state_dict(actor.state_dict())
critic_target.load_state_dict(critic.state_dict())

actor_opt = torch.optim.Adam(actor.parameters(), lr=cfg.actor_lr)
critic_opt = torch.optim.Adam(critic.parameters(), lr=cfg.critic_lr)

print(f"  Actor params: {sum(p.numel() for p in actor.parameters()):,}")
print(f"  Critic params: {sum(p.numel() for p in critic.parameters()):,}")

# ============ 4. 辅助函数 ============
print("\n[4/6] 定义辅助函数...")

def soft_update(target, source, tau):
    with torch.no_grad():
        for tp, sp in zip(target.parameters(), source.parameters()):
            tp.data.add_(sp.data * tau - tp.data * tau)

def clamp_action(action, max_xyz=0.02, max_rot=0.05, max_gripper=1.0):
    action = action.clone()
    action[..., :3] = torch.clamp(action[..., :3], -max_xyz, max_xyz)
    action[..., 3:6] = torch.clamp(action[..., 3:6], -max_rot, max_rot)
    action[..., 6:] = torch.clamp(action[..., 6:], -max_gripper, max_gripper)
    return action

gamma = cfg.gamma

# ============ 5. 训练循环 ============
print("\n[5/6] 训练...")

global_step = 0
for update in tqdm(range(cfg.num_updates), desc="Training"):
    for batch in dataloader:
        obs_batch = {k: v.to(device) for k, v in batch["obs"].items()}
        action_batch = batch["action"].to(device)
        reward_batch = batch["reward"].to(device)
        done_batch = batch["done"].to(device)
        
        # VLA forward
        with torch.no_grad():
            obs_batch["task"] = ["cable insertion"] * len(action_batch)
            obs_batch = preprocessor(obs_batch)
            vla_action = policy.select_action(obs_batch)  # [B, action_dim]
            z_rl = rl_token_encoder(vla_action)
        
        # 构造reference action chunk [B, chunk_len, action_dim]
        a_ref = vla_action.unsqueeze(1).expand(-1, cfg.chunk_len, -1).clone()
        
        # Critic update
        with torch.no_grad():
            b = z_rl.shape[0]
            a_next = actor_target(z_rl, a_ref, deterministic=True)  # [B, chunk_len, action_dim]
            tq1, tq2 = critic_target(z_rl, a_next)  # [B, 1]
            # Debug: 检查维度
            if global_step == 1:
                print(f"DEBUG: b={b}, z_rl={z_rl.shape}, a_next={a_next.shape}, tq1={tq1.shape}, reward={reward_batch.shape}, done={done_batch.shape}")
            # target_q shape: [B, 1]
            r = reward_batch[:b].float().unsqueeze(1)
            d = done_batch[:b].float().unsqueeze(1)
            min_q = torch.min(tq1, tq2)
            target_q = r + (1.0 - d) * gamma * min_q
        
        action_chunk = action_batch[:b].unsqueeze(1).expand(-1, cfg.chunk_len, -1).contiguous()
        q1, q2 = critic(z_rl, action_chunk)
        critic_loss = nn.functional.mse_loss(q1, target_q) + nn.functional.mse_loss(q2, target_q)
        
        critic_opt.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), cfg.grad_clip)
        critic_opt.step()
        
        # Actor update (延迟)
        if global_step % cfg.policy_delay == 0:
            drop_mask = torch.rand(a_ref.shape[0], 1, 1, device=device) < cfg.reference_dropout
            a_ref_input = torch.where(drop_mask, torch.zeros_like(a_ref), a_ref)
            
            a_pi = actor(z_rl, a_ref_input, deterministic=False)
            
            with torch.no_grad():
                q1_pi, q2_pi = critic(z_rl, a_pi)
                q_pi_detach = torch.min(q1_pi, q2_pi).detach()
            
            bc_reg = ((a_pi - a_ref.detach()) ** 2).mean()
            actor_loss = -q_pi_detach.mean() + cfg.lambda_bc * bc_reg
            
            actor_opt.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), cfg.grad_clip)
            actor_opt.step()
            
            with torch.no_grad():
                for tp, sp in zip(actor_target.parameters(), actor.parameters()):
                    tp.data.mul_(1 - cfg.tau).add_(sp.data * cfg.tau)
                for tp, sp in zip(critic_target.parameters(), critic.parameters()):
                    tp.data.mul_(1 - cfg.tau).add_(sp.data * cfg.tau)
        
        global_step += 1
        
        if update % 20 == 0:
            al_str = f"{actor_loss.item():.4f}" if global_step % cfg.policy_delay == 0 else "N/A"
            print(f"  Step {global_step}: critic_loss={critic_loss.item():.4f}, actor_loss={al_str}, Q1={q1.mean().item():.4f}")

# ============ 6. 测试推理 ============
print("\n[6/6] 测试推理...")

actor.eval()
with torch.no_grad():
    # 取一个样本
    sample = dataset[0]
    obs = {k: v.unsqueeze(0).to(device) for k, v in sample["obs"].items()}
    obs["task"] = ["cable insertion"]
    obs = preprocessor(obs)
    
    # VLA action
    vla_action = policy.select_action(obs)
    print(f"  VLA action shape: {vla_action.shape}")
    
    # RL token
    z_rl = rl_token_encoder(vla_action)
    print(f"  RL token shape: {z_rl.shape}, std: {z_rl.std().item():.4f}")
    
    # Reference action chunk
    a_ref = vla_action.unsqueeze(1).repeat(1, cfg.chunk_len, 1)
    
    # Actor output
    a_pi = actor(z_rl, a_ref, deterministic=True)
    print(f"  Actor output shape: {a_pi.shape}")
    
    # Critic Q
    q1, q2 = critic(z_rl, a_pi)
    print(f"  Q values: Q1={q1.item():.4f}, Q2={q2.item():.4f}")

# 保存模型
actor_ckpt = {
    "actor": actor.state_dict(),
    "critic": critic.state_dict(),
    "config": {
        "rl_token_dim": cfg.rl_token_dim,
        "action_dim": action_dim,
        "chunk_len": cfg.chunk_len,
        "actor_hidden_dim": cfg.actor_hidden_dim,
        "critic_hidden_dim": cfg.critic_hidden_dim,
    }
}
torch.save(actor_ckpt, cfg.output_dir / "rlt_policy.pt")
print(f"\n  Policy saved to {cfg.output_dir / 'rlt_policy.pt'}")

print("\n" + "=" * 60)
print("Stage C: RL Policy Training COMPLETED ✓")
print("=" * 60)
