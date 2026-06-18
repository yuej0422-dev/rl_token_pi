#!/usr/bin/env bash
# RL Token 预训练 (cable_insertion)
# 用法：
#   bash scripts/pretrain_rl_token_cable.sh           # 默认 5000 步正式预训练
#   bash scripts/pretrain_rl_token_cable.sh smoke     # 5 步 smoke test
#
# 局部 wandb 密钥：脚本里 export 局部 WANDB_API_KEY_LOCAL，不污染全局
# 在线 RL 训练从 scripts/train_pi05_sft.sh 学到的 official_lerobot_pi 环境

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

# 局部 wandb 密钥（不写到环境里、不进入 conda env 共享变量）
export WANDB_API_KEY_LOCAL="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"
# 默认 offline（避免训练时反复 ping），要 online 改成 export WANDB_MODE=online 再调用
export WANDB_MODE="${WANDB_MODE:-offline}"

# 离线/线程
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

eval "$(/home/dx/miniconda3/bin/conda shell.bash hook)"
conda activate official_lerobot_pi

MODE="${1:-full}"
if [ "$MODE" = "smoke" ]; then
    echo "=== RL Token Pretrain SMOKE (5 steps) ==="
    python -m pretrain.train_rl_token \
        --config configs/pretrain_rl_token_cable.json \
        --demo_path /home/dx/jy/rl_token_pi/cable_insertion_lerobot_data \
        --output_dir outputs/pretrain/pi05_rl_token_cable_smoke \
        --num_steps 5 \
        --batch_size 2 \
        --save_interval 5 \
        --log_interval 1 \
        --max_samples 16 \
        --device cuda
else
    echo "=== RL Token Pretrain FULL (5000 steps) ==="
    python -m pretrain.train_rl_token \
        --config configs/pretrain_rl_token_cable.json \
        --demo_path /home/dx/jy/rl_token_pi/cable_insertion_lerobot_data \
        --output_dir outputs/pretrain/pi05_rl_token_cable \
        --device cuda
fi

echo "=== Pretrain script DONE ==="
