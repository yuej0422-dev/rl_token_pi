---
name: RL Token PI Project
overview: 在 jy 目录下新建项目，实现基于 RL Token 方法的 PI0/PI05 系列模型在线微调，支持非夕机械臂部署、关键阶段在线 RL、人工干预纠错与安全回退
isProject: true
todos:
  - id: step0
    content: RL Token 方法对齐与工程 smoke test
    status: pending
  - id: step1
    content: 创建项目目录结构 rl_token_pi
    status: pending
  - id: step2
    content: 实现 RL Token 预训练模块：Encoder-Decoder Bottleneck
    status: pending
  - id: step3
    content: 实现 RL Token PI05 政策模型 modeling_pi05_rlt.py
    status: pending
  - id: step4
    content: 实现 RL Token PI0 政策模型 modeling_pi0_rlt.py
    status: pending
  - id: step5
    content: 创建 Flexiv RLT 环境 flexiv_rlt_env.py
    status: pending
  - id: step6
    content: 实现 Actor 数据采集进程：VLA warmup、critical phase、HIL intervention
    status: pending
  - id: step7
    content: 实现 Learner 在线训练进程：TD3-style RLT、twin critic、target network、双/多缓冲采样
    status: pending
  - id: step8
    content: 实现 Replay Buffer：online、warmup、human intervention、demo 数据混合采样
    status: pending
  - id: step9
    content: 创建部署推理模块 pi05_rlt_inference.py
    status: pending
  - id: step10
    content: 配置文件、启动脚本、日志与安全检查
    status: pending
  - id: step11
    content: 非夕机械臂实机测试：先只推理记录，再 critical phase 在线训练
    status: pending
---

# RL Token PI 项目计划（修订版）

## 0. 项目目标

在 `jy/rl_token_pi/` 下新建一个可独立运行的工程，实现基于 **RL Token** 方法的 PI0 / PI05 在线强化学习微调框架，用于非夕机械臂真实环境部署。

核心目标不是重新训练 VLA 主干，而是：

1. 冻结 PI0 / PI05 这类预训练 VLA 模型。
2. 用少量目标任务 demo 训练一个 compact **RL Token bottleneck**。
3. 在线 RL 阶段冻结 VLA 与 RL Token encoder。
4. 只训练轻量级 actor / critic head。
5. Actor 以 **RL Token + proprio + VLA reference action chunk** 为输入，输出 refined action chunk。
6. 使用 TD3-style off-policy RL 更新 actor / twin critic。
7. 支持 base VLA warmup、关键阶段 RL、人工干预纠错、success/failure 人工标注与真机安全回退。

---

## 1. 方法对齐：RLT 不是普通 residual policy

本项目应避免把 RLT 简化成：

```python
rl_token = Linear(vla_hidden)
action = MLP(rl_token, vla_action)
```

更合理的实现路径是：

1. **RL Token 预训练阶段**
   - 冻结 VLA。
   - 提取 VLA 内部 token embeddings。
   - 训练轻量 encoder-decoder bottleneck。
   - Encoder 输出 compact RL token。
   - Decoder 用 RL token 重建 VLA embeddings。
   - 预训练完成后，保留 encoder，丢弃 decoder。

2. **在线 RL 阶段**
   - 冻结 VLA。
   - 冻结 RL Token encoder。
   - Actor 输入：
     - `z_rl`: RL token
     - `proprio`: 机器人本体状态
     - `a_ref`: VLA reference action chunk
   - Critic 输入：
     - `z_rl`
     - `proprio`
     - `a`: executed / candidate action chunk
   - 只训练 actor / twin critic。

---

## 2. 总体架构

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│                         Frozen PI0 / PI05 VLA Backbone                       │
│                                                                              │
│   observation + language + proprio                                            │
│        │                                                                     │
│        ▼                                                                     │
│   Vision / VLM / Action Expert                                                │
│        │                                                                     │
│        ├── VLA token embeddings ───────► RLTokenEncoder ───────► z_rl         │
│        │                                      ▲                               │
│        │                                      │                               │
│        │                              frozen after pretrain                   │
│        │                                                                     │
│        └── VLA reference action chunk ──────────────────────────► a_ref        │
│                                                                              │
└──────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                              RLT Trainable Head                              │
│                                                                              │
│   Actor πθ:                                                                  │
│      input  = [z_rl, proprio, a_ref]                                          │
│      output = refined action chunk a_pi                                       │
│                                                                              │
│   Twin Critic Qψ1, Qψ2:                                                       │
│      input  = [z_rl, proprio, action_chunk]                                   │
│      output = scalar Q                                                        │
│                                                                              │
│   Target networks:                                                           │
│      actor_target, critic_target                                              │
│                                                                              │
└──────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                         Actor / Learner / Replay                             │
│                                                                              │
│   Actor process:                                                             │
│      - base VLA warmup                                                        │
│      - critical phase switch                                                  │
│      - RLT action inference                                                   │
│      - HIL intervention overwrite                                             │
│      - success / failure terminal label                                       │
│      - transition queue                                                       │
│                                                                              │
│   Learner process:                                                           │
│      - mixed replay sampling                                                  │
│      - TD3-style twin critic update                                           │
│      - delayed actor update                                                   │
│      - VLA reference regularization                                           │
│      - reference action dropout                                               │
│      - target network soft update                                             │
│      - parameter sync to actor                                                │
│                                                                              │
└──────────────────────────────────────────────────────────────────────────────┘
```

---

## 3. 项目目录结构

```text
jy/rl_token_pi/
├── README.md
├── policies/
│   ├── common/
│   │   ├── rlt_tokenizer.py              # RLTokenEncoder / RLTokenDecoder
│   │   ├── rlt_actor_critic.py           # GaussianChunkActor / TwinQCritic
│   │   ├── action_utils.py               # action normalize / unnormalize / clamp / chunk tools
│   │   └── vla_feature_utils.py          # frozen VLA embeddings extraction
│   ├── pi0_rlt/
│   │   ├── modeling_pi0_rlt.py
│   │   └── configuration_pi0_rlt.py
│   └── pi05_rlt/
│       ├── modeling_pi05_rlt.py
│       └── configuration_pi05_rlt.py
├── envs/
│   ├── flexiv_rlt_env.py                 # Gymnasium 风格 Flexiv 环境
│   ├── reward_labeler.py                 # success/failure 人工标注接口
│   └── safety_wrapper.py                 # action limit、E-stop、workspace limit
├── rl/
│   ├── actor.py                          # 真机采样进程
│   ├── learner.py                        # 在线训练进程
│   ├── replay_buffer.py                  # mixed replay buffer
│   ├── rlt_update.py                     # TD3-style update 逻辑
│   ├── parameter_server.py               # actor/learner 参数同步
│   └── metrics.py
├── pretrain/
│   ├── train_rl_token.py                 # RL token 预训练
│   └── build_token_dataset.py            # 从 demo 构造 VLA embedding dataset
├── deploy/
│   └── pi05_rlt_inference.py
├── configs/
│   ├── pretrain_rl_token_pi05_flexiv.json
│   ├── train_pi05_rlt_flexiv.json
│   └── deploy_pi05_rlt_flexiv.json
├── scripts/
│   ├── pretrain_rl_token.sh
│   ├── run_actor.sh
│   ├── run_learner.sh
│   ├── run_actor_learner_local.sh
│   └── run_deploy_inference.sh
└── tests/
    ├── test_action_shapes.py
    ├── test_rl_token_forward.py
    ├── test_actor_critic_update.py
    ├── test_replay_buffer.py
    └── test_env_step_api.py
```

---

## 4. 阶段 0：RL Token 预训练

### 4.1 目标

在目标任务少量 demo 上训练 `RLTokenEncoder + RLTokenDecoder`，使 compact RL token 能压缩 VLA 内部任务相关状态。

### 4.2 数据来源

优先使用：

1. 目标任务 teleop demo。
2. base VLA rollout 数据。
3. 之前已有 Flexiv demo 数据。
4. 如果没有真机数据，先用 recorded observation 做 smoke test。

每条数据至少包含：

```python
sample = {
    "observation": obs,
    "language_instruction": instruction,
    "proprio": proprio,
    "action_chunk": action_chunk,
}
```

### 4.3 VLA embedding 提取

```python
with torch.no_grad():
    vla_outputs = frozen_vla.forward_features(
        observation=obs,
        language_instruction=lang,
        proprio=proprio,
        return_token_embeddings=True,
    )
    token_embeddings = vla_outputs["token_embeddings"]  # [B, N, D]
```

### 4.4 RLTokenEncoder

```python
class RLTokenEncoder(nn.Module):
    """
    输入 frozen VLA token embeddings，append learnable <rl> token，
    通过轻量 Transformer encoder 得到 compact RL token。
    """
    def __init__(self, hidden_dim, rl_token_dim, num_layers=2, num_heads=4):
        super().__init__()
        self.rl_query = nn.Parameter(torch.randn(1, 1, hidden_dim))
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=num_heads,
                dim_feedforward=hidden_dim * 4,
                batch_first=True,
                activation="gelu",
            ),
            num_layers=num_layers,
        )
        self.proj = nn.Linear(hidden_dim, rl_token_dim)

    def forward(self, vla_token_embeddings):
        b = vla_token_embeddings.shape[0]
        rl_query = self.rl_query.expand(b, -1, -1)
        x = torch.cat([vla_token_embeddings, rl_query], dim=1)
        h = self.encoder(x)
        z_rl = self.proj(h[:, -1])
        return z_rl
```

### 4.5 RLTokenDecoder

```python
class RLTokenDecoder(nn.Module):
    """
    仅用于 RL token 预训练阶段。
    用 z_rl 重建 frozen VLA token embeddings。
    在线 RL 阶段丢弃。
    """
    def __init__(self, rl_token_dim, hidden_dim, num_layers=2, num_heads=4):
        super().__init__()
        self.z_proj = nn.Linear(rl_token_dim, hidden_dim)
        self.decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(
                d_model=hidden_dim,
                nhead=num_heads,
                dim_feedforward=hidden_dim * 4,
                batch_first=True,
                activation="gelu",
            ),
            num_layers=num_layers,
        )
        self.out = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, z_rl, target_queries):
        memory = self.z_proj(z_rl).unsqueeze(1)
        h = self.decoder(tgt=target_queries, memory=memory)
        return self.out(h)
```

### 4.6 预训练 loss

```python
with torch.no_grad():
    target_emb = frozen_vla.get_token_embeddings(obs, lang, proprio)

z_rl = rl_token_encoder(target_emb)

# 可以直接用 learnable reconstruction queries，也可以用 shifted target embeddings
pred_emb = rl_token_decoder(z_rl, target_queries)

rl_token_recon_loss = F.mse_loss(pred_emb, target_emb.detach())

# optional: 防止 token 坍塌
z_std = z_rl.std(dim=0).mean()
std_reg = F.relu(cfg.target_token_std - z_std)

loss = rl_token_recon_loss + cfg.lambda_std * std_reg
```

### 4.7 预训练日志

必须记录：

```text
rl_token_recon_loss
rl_token_mean
rl_token_std
rl_token_norm
pred_embedding_norm
target_embedding_norm
embedding_mse_per_token
```

### 4.8 预训练完成后的处理

```python
save_checkpoint({
    "rl_token_encoder": rl_token_encoder.state_dict(),
    "config": cfg,
})

# 在线 RL 阶段：
frozen_vla.eval().requires_grad_(False)
rl_token_encoder.eval().requires_grad_(False)
discard(rl_token_decoder)
```

---

## 5. RLT 模型实现

### 5.1 PI05RLTPolicy / PI0RLTPolicy 责任

`PI05RLTPolicy` 不负责在线训练，只负责：

1. 加载 frozen PI05 / PI0。
2. 加载 RLTokenEncoder。
3. 输出 VLA reference action chunk。
4. 输出 RL token。
5. 调用 actor head 输出 refined action chunk。
6. 处理 action normalization / clipping。

### 5.2 模型类结构

```python
class PI05RLTPolicy(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.vla = load_pi05_policy(config.pretrained_path)
        self.vla.eval()
        for p in self.vla.parameters():
            p.requires_grad = False

        self.rl_token_encoder = RLTokenEncoder(...)
        self.rl_token_encoder.load_state_dict(...)
        self.rl_token_encoder.eval()
        for p in self.rl_token_encoder.parameters():
            p.requires_grad = False

        self.actor = GaussianChunkActor(...)
        self.critic = TwinQCritic(...)

    @torch.no_grad()
    def get_rl_token(self, obs):
        emb = self.vla.get_token_embeddings(obs)
        z_rl = self.rl_token_encoder(emb)
        return z_rl

    @torch.no_grad()
    def get_reference_action_chunk(self, obs):
        a_ref = self.vla.sample_action_chunk(obs)
        return a_ref[:, : self.config.rl_chunk_len]

    def act(self, obs, deterministic=True):
        with torch.no_grad():
            z_rl = self.get_rl_token(obs)
            proprio = obs["proprio"]
            a_ref = self.get_reference_action_chunk(obs)
            a_pi, _ = self.actor(z_rl, proprio, a_ref, deterministic=deterministic)
            a_pi = clamp_action(a_pi, self.config.action)
        return a_pi
```

---

## 6. Actor / Critic Head

### 6.1 GaussianChunkActor

Actor 输入：

```python
z_rl: [B, rl_token_dim]
proprio: [B, proprio_dim]
a_ref: [B, chunk_len, action_dim]
```

Actor 输出：

```python
a_pi: [B, chunk_len, action_dim]
dist: Normal distribution or None
```

实现：

```python
class GaussianChunkActor(nn.Module):
    def __init__(
        self,
        rl_token_dim,
        proprio_dim,
        action_dim,
        chunk_len,
        hidden_dim=256,
        fixed_std=0.05,
    ):
        super().__init__()
        self.action_dim = action_dim
        self.chunk_len = chunk_len
        self.fixed_std = fixed_std

        in_dim = rl_token_dim + proprio_dim + action_dim * chunk_len
        out_dim = action_dim * chunk_len

        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, z_rl, proprio, a_ref, deterministic=False):
        b = z_rl.shape[0]
        x = torch.cat([z_rl, proprio, a_ref.flatten(1)], dim=-1)
        mean = self.net(x).view(b, self.chunk_len, self.action_dim)

        std = torch.ones_like(mean) * self.fixed_std
        dist = torch.distributions.Normal(mean, std)

        if deterministic:
            action = mean
        else:
            action = dist.rsample()

        return action, dist
```

### 6.2 TwinQCritic

Critic 输入：

```python
z_rl: [B, rl_token_dim]
proprio: [B, proprio_dim]
action_chunk: [B, chunk_len, action_dim]
```

Critic 输出：

```python
q1: [B, 1]
q2: [B, 1]
```

实现：

```python
class TwinQCritic(nn.Module):
    def __init__(
        self,
        rl_token_dim,
        proprio_dim,
        action_dim,
        chunk_len,
        hidden_dim=256,
    ):
        super().__init__()
        in_dim = rl_token_dim + proprio_dim + action_dim * chunk_len

        def make_q():
            return nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, 1),
            )

        self.q1 = make_q()
        self.q2 = make_q()

    def forward(self, z_rl, proprio, action_chunk):
        x = torch.cat([z_rl, proprio, action_chunk.flatten(1)], dim=-1)
        return self.q1(x), self.q2(x)
```

---

## 7. Action Chunk 设计

### 7.1 配置

初版建议不要使用太长 chunk。非夕机械臂如果控制频率为 10Hz，可先用：

```json
"action": {
  "action_dim": 7,
  "components": ["dx", "dy", "dz", "droll", "dpitch", "dyaw", "gripper"],
  "frame": "eef_delta",
  "control_hz": 10,
  "vla_horizon": 16,
  "rl_chunk_len": 8,
  "execute_prefix": 4,
  "store_stride": 1,
  "clip_action": true,
  "max_delta_xyz": 0.02,
  "max_delta_rot": 0.05,
  "max_gripper_delta": 1.0
}
```

含义：

```text
vla_horizon: VLA 原始输出 action chunk 长度
rl_chunk_len: RLT actor 实际学习的 chunk 长度
execute_prefix: 每次重规划前实际执行前 K 个动作
store_stride: 构造 transition 的间隔
```

### 7.2 推理执行逻辑

```python
a_ref = frozen_vla.sample_action_chunk(obs)[:, :C_rl]
z_rl = rl_token_encoder(vla_embeddings)
a_pi, _ = actor(z_rl, proprio, a_ref, deterministic=True)
a_pi = clamp_action(a_pi)

for k in range(execute_prefix):
    action_k = a_pi[:, k]
    next_obs, reward, terminated, truncated, info = env.step(action_k)
```

### 7.3 Chunk transition 构造

如果 actor 输出 chunk，但环境 step 是单步，则不能直接把单步 action 当成 chunk 存。需要缓存一个 short rollout，再构造 chunk transition：

```python
rollout_cache = {
    "obs": [],
    "actions": [],
    "rewards": [],
    "infos": [],
}

for k in range(execute_prefix):
    rollout_cache["obs"].append(obs)
    rollout_cache["actions"].append(executed_action_k)
    next_obs, reward, done, truncated, info = env.step(executed_action_k)
    rollout_cache["rewards"].append(reward)
    rollout_cache["infos"].append(info)
    obs = next_obs
```

然后按 stride 存 transition：

```python
for start in range(0, execute_prefix, store_stride):
    transition = {
        "obs": obs_cache[start],
        "next_obs": obs_cache[min(start + store_stride, len(obs_cache) - 1)],
        "reference_action_chunk": ref_chunk_cache[start],
        "policy_action_chunk": policy_chunk_cache[start],
        "executed_action_chunk": executed_chunk_cache[start],
        "reward": reward_at_transition,
        "done": done,
        "discount_steps": store_stride,
        "source": source,
        "is_intervention": is_intervention,
    }
    replay.add(transition)
```

初版也可以简化为：每个 replanning step 只存一个 transition，`executed_action_chunk = a_pi`，`next_obs` 是执行 `execute_prefix` 后的 obs，`discount_steps = execute_prefix`。

---

## 8. HIL 人工干预机制

### 8.1 干预原则

人工干预不仅要覆盖实际执行动作，还要影响训练信号。

关键规则：

```python
if is_intervention:
    executed_action_chunk = human_action_chunk
    reference_action_chunk = human_action_chunk
else:
    executed_action_chunk = policy_action_chunk
    reference_action_chunk = vla_action_chunk
```

原因：

- Actor loss 里有 `BC regularization`，会把 actor 约束到 reference action。
- 如果发生干预时仍然用原始 VLA action 当 reference，actor 会继续被错误动作锚定。
- 所以干预数据中，human action 应当替换 reference action。

### 8.2 单步 human action 到 chunk

遥操作设备通常输出单步动作：

```python
human_action: [action_dim]
```

RLT 学的是 chunk：

```python
human_action_chunk: [chunk_len, action_dim]
```

初版可以直接 repeat：

```python
human_action_chunk = human_action[None, :].repeat(chunk_len, axis=0)
```

更稳定的版本：

```python
human_action_chunk = collect_next_C_human_actions_or_pad(
    teleop_device,
    target_len=chunk_len,
    pad_mode="repeat_last",
)
```

### 8.3 success / failure 标注

真机环境不一定有天然 reward，需要人工标注 terminal reward：

```python
if teleop_events["SUCCESS"]:
    reward = 1.0
    done = True
elif teleop_events["FAILURE"]:
    reward = 0.0
    done = True
elif timeout:
    reward = 0.0
    done = True
else:
    reward = 0.0
    done = False
```

### 8.4 干预 transition 字段

```python
transition = {
    "obs": obs,
    "next_obs": next_obs,
    "proprio": proprio,
    "next_proprio": next_proprio,

    "reference_action_chunk": reference_action_chunk,
    "policy_action_chunk": policy_action_chunk,
    "executed_action_chunk": executed_action_chunk,

    "reward": reward,
    "done": done,
    "discount_steps": discount_steps,

    "source": "human_intervention" if is_intervention else "rl_online",
    "is_intervention": is_intervention,
    "intervention_action_chunk": human_action_chunk if is_intervention else None,
    "success": success,
    "failure": failure,
    "policy_version": actor_version,
    "timestamp": time.time(),
}
```

---

## 9. Critical Phase 训练机制

### 9.1 为什么需要 critical phase

真实机器人任务中，VLA 往往可以完成粗略接近，但在最后精细操作阶段失败。RLT 更适合先只训练 precision-critical phase，而不是一开始接管整个任务。

### 9.2 初版阶段控制

配置：

```json
"phase_control": {
  "mode": "manual_switch_first",
  "base_vla_before_critical_phase": true,
  "rl_policy_after_switch": true,
  "train_only_after_switch": true,
  "store_only_critical_phase": true,
  "terminal_label_required": true
}
```

Actor 逻辑：

```python
in_rl_phase = False

while not done:
    if not in_rl_phase:
        action = base_vla_action(obs)
        next_obs, reward, done, truncated, info = env.step(action)

        if teleop_events["START_RL_PHASE"]:
            in_rl_phase = True

        # 可选：base VLA phase 存为 vla_warmup
        continue

    # critical phase: use RLT actor
    transition = collect_rlt_transition(obs)
    replay.add(transition)
```

### 9.3 后续自动切换

第一版不做自动切换。等手动切换数据足够后，可以训练一个 handover classifier：

```python
handover_classifier(obs, proprio) -> should_switch_to_rl
```

---

## 10. Replay Buffer 设计

### 10.1 不建议只做 online/offline 两类

推荐统一 replay buffer，并使用 `source` 字段区分：

```text
vla_warmup
rl_online
human_intervention
demo
```

### 10.2 混合采样

配置：

```json
"replay": {
  "capacity": 100000,
  "sample_ratio": {
    "rl_online": 0.5,
    "human_intervention": 0.3,
    "vla_warmup": 0.2
  },
  "min_size_before_train": 500,
  "store_raw_obs": true,
  "store_rl_token": false
}
```

采样：

```python
batch = replay.sample_mixed(
    batch_size=cfg.batch_size,
    ratios=cfg.replay.sample_ratio,
)
```

### 10.3 是否存 RL token

初版建议 `store_rl_token = false`，训练时动态用 frozen VLA + frozen RLTokenEncoder 计算。这样可以避免 encoder 更新或 obs processor 变化导致 stale token。

如果后续 VLA forward 太慢，可以缓存：

```python
"store_rl_token": true
```

但需要记录：

```python
"encoder_version"
"vla_version"
"obs_processor_version"
```

---

## 11. 在线训练：TD3-style RLT

### 11.1 为什么不用普通 SAC

本项目建议使用 TD3-style update，而不是普通 SAC：

1. Action 是连续 action chunk。
2. Actor 以 VLA reference action 为条件。
3. Twin critic + target network 实现更直接。
4. 方便加入 reference-action regularization。
5. 更接近 RLT 的核心实现方式。

如果后续需要 SAC，可以作为 ablation，而不是主路径。

### 11.2 Critic Update

```python
def update_critic(batch):
    obs = batch["obs"]
    next_obs = batch["next_obs"]
    proprio = batch["proprio"]
    next_proprio = batch["next_proprio"]
    a_exec = batch["executed_action_chunk"]
    reward = batch["reward"]
    done = batch["done"]
    discount_steps = batch["discount_steps"]

    with torch.no_grad():
        z = rl_token_encoder(vla.get_token_embeddings(obs))
        z_next = rl_token_encoder(vla.get_token_embeddings(next_obs))

        a_ref_next = vla.sample_action_chunk(next_obs)[:, :cfg.rl_chunk_len]

        a_next, _ = actor_target(
            z_next,
            next_proprio,
            a_ref_next,
            deterministic=True,
        )

        noise = torch.randn_like(a_next) * cfg.target_policy_noise
        noise = noise.clamp(-cfg.target_noise_clip, cfg.target_noise_clip)
        a_next = clamp_action(a_next + noise)

        tq1, tq2 = critic_target(z_next, next_proprio, a_next)
        target_q = reward + (1.0 - done) * (cfg.gamma ** discount_steps) * torch.min(tq1, tq2)

    q1, q2 = critic(z, proprio, a_exec)
    critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)

    critic_opt.zero_grad()
    critic_loss.backward()
    torch.nn.utils.clip_grad_norm_(critic.parameters(), cfg.grad_clip)
    critic_opt.step()

    return critic_loss
```

### 11.3 Actor Update

核心点：

1. 最大化 critic Q。
2. 用 VLA / human reference action 做 BC regularization。
3. 训练时加入 reference-action dropout，防止 actor 只复制 reference。

```python
def update_actor(batch):
    obs = batch["obs"]
    proprio = batch["proprio"]
    a_ref = batch["reference_action_chunk"]

    with torch.no_grad():
        z = rl_token_encoder(vla.get_token_embeddings(obs))

    # reference action dropout
    drop_mask = torch.rand(
        size=(a_ref.shape[0], 1, 1),
        device=a_ref.device,
    ) < cfg.reference_dropout

    a_ref_input = torch.where(
        drop_mask,
        torch.zeros_like(a_ref),
        a_ref,
    )

    a_pi, dist = actor(z, proprio, a_ref_input, deterministic=False)

    q1_pi, q2_pi = critic(z, proprio, a_pi)
    q_pi = torch.min(q1_pi, q2_pi)

    bc_reg = ((a_pi - a_ref) ** 2).mean()

    actor_loss = -q_pi.mean() + cfg.lambda_bc * bc_reg

    actor_opt.zero_grad()
    actor_loss.backward()
    torch.nn.utils.clip_grad_norm_(actor.parameters(), cfg.grad_clip)
    actor_opt.step()

    return actor_loss, bc_reg
```

### 11.4 Target Network Soft Update

```python
def soft_update(target, source, tau):
    for target_param, param in zip(target.parameters(), source.parameters()):
        target_param.data.copy_(
            target_param.data * (1.0 - tau) + param.data * tau
        )
```

### 11.5 Learner 主循环

```python
while True:
    transitions = receive_from_actor_queue()
    replay.add_batch(transitions)

    if replay.size < cfg.rl.start_learning_after_steps:
        continue

    for _ in range(cfg.rl.utd_ratio):
        batch = replay.sample_mixed(cfg.rl.batch_size, cfg.replay.sample_ratio)

        critic_loss = update_critic(batch)

        if global_update_step % cfg.rl.policy_delay == 0:
            actor_loss, bc_reg = update_actor(batch)
            soft_update(actor_target, actor, cfg.rl.tau)
            soft_update(critic_target, critic, cfg.rl.tau)

    if global_update_step % cfg.sync.send_interval == 0:
        send_actor_params_to_actor_process(actor.state_dict(), version=global_update_step)

    log_metrics(...)
    global_update_step += 1
```

---

## 12. Base VLA Warmup

### 12.1 目的

在 actor / critic 从零开始时，critic 没有任何有效数据，直接在线 RL 不稳定。需要先用 base VLA 或 demo 填 replay buffer。

### 12.2 Warmup 流程

```python
def warmup_with_base_vla(num_episodes):
    for ep in range(num_episodes):
        obs, info = env.reset()
        done = False

        while not done:
            a_ref = frozen_vla.sample_action_chunk(obs)[:, :cfg.rl_chunk_len]
            executed_action_chunk = a_ref

            transition = execute_chunk_and_build_transition(
                obs=obs,
                action_chunk=executed_action_chunk,
                reference_action_chunk=a_ref,
                source="vla_warmup",
            )
            replay.add(transition)
            obs = transition["next_obs"]
            done = transition["done"]
```

配置：

```json
"rl": {
  "warmup_episodes": 20,
  "start_learning_after_steps": 500
}
```

---

## 13. Actor 进程设计

### 13.1 Actor 职责

Actor 只负责：

1. 接收最新 actor 参数。
2. 环境 reset。
3. 运行 base VLA / RLT policy。
4. 监听 teleop device。
5. 执行动作到 Flexiv。
6. 构造 transition。
7. 发送 transition 到 Learner。
8. 执行安全检查和 emergency stop。

### 13.2 Actor 主逻辑

```python
class RLTokenActorProcess:
    def run(self):
        self.load_initial_policy()
        self.env = make_flexiv_rlt_env(self.cfg.env)
        self.teleop = make_teleop_device(self.cfg.hil)

        while True:
            self.try_receive_new_actor_params()

            obs, info = self.env.reset()
            done = False
            in_rl_phase = not self.cfg.phase_control.base_vla_before_critical_phase

            while not done:
                teleop_events = self.teleop.get_events()

                if teleop_events.get("EMERGENCY_STOP", False):
                    self.env.emergency_stop()
                    break

                if not in_rl_phase:
                    transition = self.step_base_vla_phase(obs, teleop_events)
                    obs = transition["next_obs"]

                    if teleop_events.get("START_RL_PHASE", False):
                        in_rl_phase = True
                    continue

                transition = self.step_rlt_phase(obs, teleop_events)
                self.transition_queue.put(transition)
                obs = transition["next_obs"]
                done = transition["done"]
```

### 13.3 RLT phase step

```python
def step_rlt_phase(self, obs, teleop_events):
    with torch.no_grad():
        z_rl = policy.get_rl_token(obs)
        a_ref = policy.get_reference_action_chunk(obs)
        proprio = obs["proprio"]
        a_pi, _ = actor(z_rl, proprio, a_ref, deterministic=True)
        a_pi = clamp_action(a_pi)

    is_intervention = teleop_events.get("IS_INTERVENTION", False)

    if is_intervention:
        human_action_chunk = self.get_human_action_chunk()
        executed_action_chunk = human_action_chunk
        reference_action_chunk = human_action_chunk
        source = "human_intervention"
    else:
        executed_action_chunk = a_pi
        reference_action_chunk = a_ref
        source = "rl_online"

    transition = self.execute_chunk_and_build_transition(
        obs=obs,
        policy_action_chunk=a_pi,
        reference_action_chunk=reference_action_chunk,
        executed_action_chunk=executed_action_chunk,
        source=source,
        is_intervention=is_intervention,
    )

    return transition
```

---

## 14. 环境接口设计

### 14.1 统一 Gymnasium 风格

`FlexivRLTEnv.step()` 必须返回：

```python
next_obs, reward, terminated, truncated, info = env.step(action)
```

不要让 env 有时返回 `transition`，有时返回五元组。

### 14.2 FlexivRLTEnv

```python
class FlexivRLTEnv:
    def __init__(self, config):
        self.robot = FlexivInterface(...)
        self.obs_processor = ...
        self.action_processor = ...
        self.safety_wrapper = SafetyWrapper(config.safety)
        self.reward_labeler = RewardLabeler(config.reward)

    def reset(self):
        self.robot.reset()
        obs = self.get_observation()
        info = {}
        return obs, info

    def step(self, action):
        action = self.action_processor.unnormalize(action)
        action = self.safety_wrapper.clip(action)
        self.safety_wrapper.check(action)

        self.robot.send_action(action)

        next_obs = self.get_observation()
        reward, terminated, reward_info = self.reward_labeler.get_reward()
        truncated = self.check_timeout()

        info = {
            **reward_info,
            "safety_ok": True,
            "raw_action": action,
        }

        return next_obs, reward, terminated, truncated, info
```

---

## 15. Reward 设计

### 15.1 初版：Sparse Terminal Human Label

```json
"reward": {
  "mode": "sparse_terminal_human_label",
  "success_reward": 1.0,
  "failure_reward": 0.0,
  "timeout_reward": 0.0,
  "dense_reward_enabled": false
}
```

### 15.2 RewardLabeler

```python
class RewardLabeler:
    def __init__(self, teleop_device, cfg):
        self.teleop_device = teleop_device
        self.cfg = cfg

    def get_reward(self):
        events = self.teleop_device.get_events()

        if events.get("SUCCESS", False):
            return self.cfg.success_reward, True, {"success": True, "failure": False}

        if events.get("FAILURE", False):
            return self.cfg.failure_reward, True, {"success": False, "failure": True}

        return 0.0, False, {"success": False, "failure": False}
```

### 15.3 Optional Dense Reward

后续可以接 Robometer / Robo-Dopamine：

```python
reward = sparse_reward + lambda_dense * reward_model_score
```

但第一版不建议同时加入 dense reward，否则很难判断 RLT 本身是否有效。

---

## 16. 参数同步

### 16.1 同步内容

Learner 只需要同步 actor 参数给 Actor：

```python
payload = {
    "actor_state_dict": actor.state_dict(),
    "version": global_update_step,
}
```

不需要同步 critic，除非 Actor 侧要做 uncertainty / safety gating。

### 16.2 Actor 接收

```python
def try_receive_new_actor_params(self):
    while not self.parameters_queue.empty():
        payload = self.parameters_queue.get()
        if payload["version"] > self.actor_version:
            self.actor.load_state_dict(payload["actor_state_dict"])
            self.actor_version = payload["version"]
```

### 16.3 Transition 记录版本

```python
transition["policy_version"] = self.actor_version
```

---

## 17. 配置文件

### 17.1 `configs/pretrain_rl_token_pi05_flexiv.json`

```json
{
  "policy": {
    "type": "pi05",
    "pretrained_path": "/path/to/pi05_pretrained",
    "freeze_vla": true
  },
  "dataset": {
    "demo_path": "/path/to/flexiv_demos",
    "language_instruction": "insert the plug into the socket"
  },
  "rl_token": {
    "hidden_dim": 1024,
    "token_dim": 256,
    "num_layers": 2,
    "num_heads": 4,
    "target_token_std": 0.5,
    "lambda_std": 0.01
  },
  "train": {
    "batch_size": 32,
    "num_steps": 5000,
    "learning_rate": 1e-4,
    "weight_decay": 1e-5,
    "grad_clip": 10.0,
    "save_interval": 1000
  },
  "output_dir": "outputs/pretrain/pi05_rl_token_flexiv"
}
```

### 17.2 `configs/train_pi05_rlt_flexiv.json`

```json
{
  "policy": {
    "type": "pi05_rlt",
    "pretrained_path": "/path/to/pi05_pretrained",
    "rl_token_encoder_path": "outputs/pretrain/pi05_rl_token_flexiv/best.pt",
    "freeze_vla": true,
    "freeze_rl_token_encoder": true,

    "actor": {
      "type": "gaussian_chunk_actor",
      "hidden_dim": 256,
      "num_layers": 2,
      "fixed_std": 0.05
    },

    "critic": {
      "type": "twin_q_chunk_critic",
      "hidden_dim": 256,
      "num_layers": 2
    }
  },

  "env": {
    "robot_sn": "Rizon4s-063274",
    "control_hz": 10,
    "camera_config": {},
    "language_instruction": "insert the plug into the socket"
  },

  "action": {
    "action_dim": 7,
    "components": ["dx", "dy", "dz", "droll", "dpitch", "dyaw", "gripper"],
    "frame": "eef_delta",
    "vla_horizon": 16,
    "rl_chunk_len": 8,
    "execute_prefix": 4,
    "store_stride": 1,
    "clip_action": true,
    "max_delta_xyz": 0.02,
    "max_delta_rot": 0.05,
    "max_gripper_delta": 1.0
  },

  "rl": {
    "algorithm": "td3_style_rlt",
    "actor_lr": 3e-4,
    "critic_lr": 3e-4,
    "gamma": 0.99,
    "tau": 0.005,
    "batch_size": 256,
    "policy_delay": 2,
    "utd_ratio": 4,
    "lambda_bc": 0.1,
    "reference_dropout": 0.5,
    "target_policy_noise": 0.05,
    "target_noise_clip": 0.15,
    "grad_clip": 10.0,
    "warmup_episodes": 20,
    "start_learning_after_steps": 500
  },

  "replay": {
    "capacity": 100000,
    "store_raw_obs": true,
    "store_rl_token": false,
    "sample_ratio": {
      "rl_online": 0.5,
      "human_intervention": 0.3,
      "vla_warmup": 0.2
    }
  },

  "reward": {
    "mode": "sparse_terminal_human_label",
    "success_reward": 1.0,
    "failure_reward": 0.0,
    "timeout_reward": 0.0,
    "dense_reward_enabled": false
  },

  "phase_control": {
    "mode": "manual_switch_first",
    "base_vla_before_critical_phase": true,
    "rl_policy_after_switch": true,
    "train_only_after_switch": true,
    "store_only_critical_phase": true,
    "terminal_label_required": true
  },

  "hil": {
    "enabled": true,
    "device": "keyboard",
    "intervention_overwrites_policy": true,
    "intervention_replaces_reference_action": true,
    "success_failure_label_required": true
  },

  "sync": {
    "send_interval": 10,
    "max_queue_size": 100
  },

  "logging": {
    "use_wandb": true,
    "project": "rl_token_pi",
    "run_name": "pi05_rlt_flexiv",
    "log_interval": 10,
    "save_interval": 1000
  },

  "output_dir": "outputs/train/pi05_rlt_flexiv"
}
```

---

## 18. 日志指标

必须记录：

```text
success_rate
episode_return
episode_length
critical_phase_duration
intervention_rate
intervention_steps
q1_mean
q2_mean
q1_std
q2_std
target_q_mean
target_q_std
critic_loss
actor_loss
bc_reg
action_l2_to_reference
action_l2_to_human_when_intervention
reference_dropout_rate
replay_size_total
replay_size_rl_online
replay_size_human_intervention
replay_size_vla_warmup
actor_version
learner_update_step
inference_latency_ms
env_step_latency_ms
vla_forward_latency_ms
rl_token_forward_latency_ms
rl_head_forward_latency_ms
action_clip_rate
safety_violation_count
```

重点观察：

1. `intervention_rate` 是否下降。
2. `success_rate` 是否提升。
3. `action_l2_to_reference` 是否过大或接近 0。
4. `q1/q2/target_q` 是否爆炸。
5. `action_clip_rate` 是否过高。
6. `critical_phase_duration` 是否缩短。

---

## 19. 真机安全

### 19.1 Action limit

每一步动作发送前都必须执行：

```python
action = clamp_delta_xyz(action, max_delta_xyz)
action = clamp_delta_rot(action, max_delta_rot)
action = clamp_gripper(action, max_gripper_delta)
```

### 19.2 Workspace limit

```python
if not workspace.contains(next_tcp_pose):
    reject_action()
    use_zero_action_or_stop()
```

### 19.3 Emergency stop

HIL 设备必须提供：

```text
EMERGENCY_STOP
TERMINATE_EPISODE
SUCCESS
FAILURE
START_RL_PHASE
IS_INTERVENTION
```

### 19.4 First real robot test

顺序必须是：

1. 只启动 env，测试 reset / obs。
2. 只执行 zero action。
3. 执行小幅 scripted action。
4. 执行 base VLA，但不存数据。
5. 执行 base VLA + 存 warmup 数据。
6. RLT actor 接入，但 actor 初始化为接近 VLA，不训练。
7. Learner 开启，但不回传参数。
8. Learner 回传参数，开始 critical phase RL。

---

## 20. 测试文件

### 20.1 `test_action_shapes.py`

检查：

```text
VLA action chunk shape == [B, vla_horizon, action_dim]
RLT action chunk shape == [B, rl_chunk_len, action_dim]
env.step action shape == [action_dim]
critic action input shape == [B, rl_chunk_len, action_dim]
```

### 20.2 `test_rl_token_forward.py`

检查：

```text
VLA embeddings shape
RL token shape
RL token no grad in online RL
RL token std not zero
```

### 20.3 `test_actor_critic_update.py`

检查：

```text
critic update no NaN
actor update no NaN
target network soft update works
reference dropout mask shape correct
```

### 20.4 `test_replay_buffer.py`

检查：

```text
mixed ratio sampling
human_intervention reference action replacement
discount_steps
policy_version
```

### 20.5 `test_env_step_api.py`

检查：

```text
reset returns obs, info
step returns next_obs, reward, terminated, truncated, info
action clipping
safety wrapper
```

---

## 21. 执行顺序

### 阶段 A：离线 smoke test

1. 创建目录结构。
2. 加载 PI05 / PI0。
3. 对一条 recorded obs 输出 VLA action chunk。
4. 提取 VLA token embeddings。
5. 跑通 RLTokenEncoder / Decoder。
6. 跑通 actor / critic forward。
7. 跑通一次 TD3-style update。

### 阶段 B：RL Token 预训练

1. 准备少量目标任务 demo。
2. 构建 token dataset。
3. 训练 RLTokenEncoder / Decoder。
4. 检查 token std / recon loss。
5. 保存 encoder checkpoint。

### 阶段 C：Replay + Learner 离线验证

1. 用 demo 构造 fake transition。
2. reward 用 success/failure label。
3. 训练 actor / critic 若干步。
4. 检查 loss、Q、action range。

### 阶段 D：真机只记录，不训练

1. base VLA rollout。
2. 人工标注 success/failure。
3. HIL intervention 数据记录。
4. 检查 replay buffer 数据字段。

### 阶段 E：Critical phase 在线 RL

1. base VLA 执行前半段。
2. 手动切换到 RLT。
3. critical phase 存 transition。
4. learner 在线更新。
5. actor 周期性加载新参数。
6. 评估 success rate、intervention rate、critical phase duration。

### 阶段 F：Full task 扩展

1. 增加更多任务阶段。
2. 尝试自动 handover。
3. 加入 dense reward model。
4. 做 ablation：无 reference dropout / 无 BC reg / 无 human reference replacement。

---

## 22. 复用资源清单

| 模块 | 优先复用来源 | 说明 |
|---|---|---|
| PI05 主干 | `loy/lerobot/src/lerobot/policies/pi05/` | 加载 frozen VLA |
| PI0 主干 | `loy/lerobot/src/lerobot/policies/pi0/` | 加载 frozen VLA |
| Chunk critic | `loy/lerobot/src/lerobot/policies/awbc/` 或 `smolvla_aloe/` | 参考 critic 结构 |
| HIL Actor | `loy/lerobot/src/lerobot/rl/actor.py` | 参考干预标记 |
| HIL Learner | `loy/lerobot/src/lerobot/rl/learner.py` | 参考 actor/learner 架构 |
| HIL 示例 | `loy/lerobot/examples/tutorial/rl/hilserl_example.py` | 参考双缓冲 |
| Teleop events | `loy/lerobot/src/lerobot/teleoperators/utils.py` | SUCCESS / FAILURE / IS_INTERVENTION |
| Gym manipulator | `loy/lerobot/src/lerobot/rl/gym_manipulator.py` | 环境 processor |
| Flexiv 控制 | `loy/code/flexiv_interface/` | 非夕接口 |
| 部署框架 | `loy/code/teleai_vla_deploy/` | Zenoh 部署 |
| PI05 推理 | `loy/code/teleai_vla_deploy/processes/vla/pi05_inference.py` | 部署参考 |
| Flexiv env | `jy/conrft/flexiv_env/` | 环境封装参考 |
| Actor-Learner | `jy/conrft/examples/train_conrft_octo.py` | 分布式训练参考 |
| SpaceMouse | `jy/conrft/franka_env/envs/wrappers.py` | 仅作参考 |

---

## 23. 给 Codex 的实现注意事项

1. 不要训练 PI0 / PI05 主干参数。
2. 在线 RL 阶段不要训练 RLTokenEncoder。
3. RLTokenDecoder 只在预训练阶段使用。
4. Actor 输出的是 action chunk，不是单步 action。
5. Env step 接收的是单步 action。
6. Replay buffer 里存的是 action chunk。
7. Human intervention 时必须用 human action chunk 替换 reference action chunk。
8. Critic 必须是 twin Q。
9. Target Q 必须使用 done mask。
10. Discount 要使用 `gamma ** discount_steps`。
11. Actor update 要包含：
    - `-Q`
    - `lambda_bc * ||a_pi - a_ref||^2`
    - reference action dropout
12. 真机第一版只做 critical phase RL，不要全任务 RL。
13. 所有 action 发给 Flexiv 前必须 clamp。
14. 参数同步必须带 version。
15. 所有 transition 必须记录 `source`、`policy_version`、`is_intervention`。

---

## 24. 最小可运行目标

第一版最小目标不是完整复现论文，而是完成以下闭环：

```text
recorded obs
  -> frozen PI05 embeddings
  -> RLTokenEncoder
  -> VLA reference action chunk
  -> RLT actor action chunk
  -> TwinQCritic update
  -> Actor update
  -> ReplayBuffer mixed sampling
  -> Actor/Learner 参数同步
  -> Flexiv env step smoke test
```

真机最小目标：

```text
base VLA warmup rollout
  -> store vla_warmup transitions
  -> manual switch to critical phase
  -> RLT actor executes short action chunk
  -> human can intervene
  -> success/failure label
  -> learner updates
  -> actor receives new params
```

---

## 25. 当前版本相较原 plan 的主要修正

1. 增加了 RL Token encoder-decoder 预训练阶段。
2. 将简单 linear readout 改为 bottleneck token encoder。
3. 将 SAC-style 模糊描述改为 TD3-style RLT。
4. 增加 twin critic、target actor、target critic。
5. 增加 target policy noise 和 clipped noise。
6. 增加 actor reference-action dropout。
7. 增加 VLA / human reference action regularization。
8. 明确 human intervention 需要替换 reference action。
9. 明确 action chunk 与单步 env.step 的区别。
10. 增加 critical phase 训练机制。
11. 增加 base VLA warmup。
12. 增加 sparse terminal human reward。
13. 增加 mixed replay source 设计。
14. 统一 Flexiv env API 为 Gymnasium 风格。
15. 增加真机安全、日志指标与测试文件。
