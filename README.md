# RL Token PI Project

基于 RL Token 方法的 PI0/PI05 在线微调框架，用于非夕机械臂真实环境部署。

## 核心思想

1. **冻结预训练 VLA 主干** (PI0/PI05)
2. **训练轻量 RL Token bottleneck** (encoder-decoder)
3. **在线 RL 只训练 actor/critic head**
4. **支持关键阶段 RL、人工干预纠错、真机安全回退**

## 项目结构

```
rl_token_pi/
├── policies/
│   ├── common/           # RL Token tokenizer, actor/critic heads
│   ├── pi0_rlt/          # PI0 RLT 模型
│   └── pi05_rlt/         # PI05 RLT 模型
├── envs/                 # Flexiv RLT 环境
├── rl/                   # Actor, Learner, Replay Buffer
├── pretrain/             # RL Token 预训练
├── deploy/               # 部署推理
├── configs/              # 配置文件
├── scripts/              # 启动脚本
└── tests/                # 测试文件
```

## 使用方法

### 1. RL Token 预训练

```bash
bash scripts/pretrain_rl_token.sh
```

### 2. 在线 RL 训练

```bash
# 分别启动 actor 和 learner
bash scripts/run_actor.sh
bash scripts/run_learner.sh

# 或本地联合启动
bash scripts/run_actor_learner_local.sh
```

### 3. 部署推理

```bash
bash scripts/run_deploy_inference.sh
```

## 核心模块

### RL Token Encoder

将 VLA token embeddings 压缩为 compact RL token，供 actor/critic 使用。

### GaussianChunkActor

输入 `[z_rl, proprio, a_ref]`，输出 refined action chunk。

### TwinQCritic

双 Q 网络评估 action chunk 的价值。

### FlexivRLTEnv

Gymnasium 风格环境，支持 safety wrapper 和 human label reward。

## 注意事项

- 不要训练 VLA 主干参数
- 不要训练 RL Token Encoder
- 人工干预时必须替换 reference action
- 真机第一版只做 critical phase RL
