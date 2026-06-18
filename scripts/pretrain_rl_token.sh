#!/bin/bash
# RL Token Pretrain Script

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_DIR"

CONFIG="${1:-configs/pretrain_rl_token_pi05_flexiv.json}"
DEMO_PATH="${2:-/path/to/flexiv_demos}"
OUTPUT_DIR="${3:-outputs/pretrain/pi05_rl_token_flexiv}"

echo "=== RL Token Pretrain ==="
echo "Config: $CONFIG"
echo "Demo path: $DEMO_PATH"
echo "Output dir: $OUTPUT_DIR"

mkdir -p "$OUTPUT_DIR"

python -m pretrain.train_rl_token \
    --config "$CONFIG" \
    --demo_path "$DEMO_PATH" \
    --output_dir "$OUTPUT_DIR" \
    --batch_size 32 \
    --num_steps 5000 \
    --learning_rate 1e-4 \
    --save_interval 1000 \
    --log_interval 10 \
    --device cuda

echo "=== Pretrain Complete ==="
