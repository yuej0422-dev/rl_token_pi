#!/bin/bash
# PI05 SFT Training: cable_insertion

set -e

source ~/miniconda3/etc/profile.d/conda.sh
conda activate official_lerobot_pi

DATA_ROOT="/home/dx/jy/rl_token_pi/cable_insertion_lerobot_data"
OUTPUT_DIR="/home/dx/jy/rl_token_pi/outputs/sft/pi05_cable_insertion"
POLICY_PATH="/home/dx/loy/lerobot/outputs/train/pi05_gpu_grbc"

echo "============================================"
echo "PI05 SFT Training: cable_insertion"
echo "============================================"
echo "Data root: $DATA_ROOT"
echo "Output dir: $OUTPUT_DIR"
echo "============================================"

cd /home/dx/jy/rl_token_pi

python -m lerobot.scripts.lerobot_train \
    --config-path pretrain \
    --config-name train_pi05_cable_insertion \
    policy.pretrained_path=$POLICY_PATH \
    dataset.root=$DATA_ROOT \
    output_dir=$OUTPUT_DIR
