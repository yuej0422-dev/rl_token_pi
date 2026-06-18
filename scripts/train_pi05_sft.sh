#!/bin/bash
###
 # @Author: yzq 2076188013@qq.com
 # @Date: 2026-06-15 12:47:28
 # @LastEditors: yzq 2076188013@qq.com
 # @LastEditTime: 2026-06-18 10:23:33
 # @FilePath: /jy/rl_token_pi/scripts/train_pi05_sft.sh
 # @Description: SFT cable_insertion 3-cam dataset with Pi05 + LoRA (merged on save)
###

set -e

OLD_DEPLOY=/home/dx/loy/old_deploy/deploy/deploy_pi05/official_lerobot_code

eval "$(/home/dx/miniconda3/bin/conda shell.bash hook)"
conda activate official_lerobot_pi

cd "${OLD_DEPLOY}"
export PYTHONPATH="${OLD_DEPLOY}/src:${PYTHONPATH:-}"

# 3-cam dataset: cam_0 (256x256), cam_1 (128x128), cam_2 (128x128), fps=30
DATASET=/home/dx/jy/cable_insertion_lerobot_data_3cam
OUTPUT=/home/dx/jy/rl_token_pi/outputs/pi05_sft_3cam_lora
WANDB_KEY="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"

export WANDB_API_KEY="${WANDB_KEY}"
export WANDB_RUN_NAME="pi05_cable_3cam_lora"
export WANDB_PROJECT="cable_insertion"

python -m lerobot.scripts.lerobot_train \
    --dataset.repo_id="${DATASET}" \
    --policy.type=pi05 \
    --policy.pretrained_path=/home/dx/jy/rl_token_pi/ckpt/william-yue_pi05_base \
    --policy.repo_id=local/pi05_cable_3cam_lora \
    --policy.dtype=bfloat16 \
    --policy.compile_model=false \
    --policy.gradient_checkpointing=true \
    --policy.train_expert_only=true \
    --policy.freeze_vision_encoder=true \
    --policy.push_to_hub=false \
    --policy.n_obs_steps=1 \
    --policy.chunk_size=50 \
    --batch_size=32 \
    --steps=10000 \
    --log_freq=50 \
    --save_freq=1500 \
    --eval_freq=1000 \
    --num_workers=1 \
    --output_dir="${OUTPUT}" \
    --job_name="pi05_cable_3cam" \
    --wandb.enable=true \
    --wandb.mode=online \
    --peft.method_type=LORA \
    --peft.r=16 \
    --peft.target_modules="(.*\.gemma_expert\..*\.self_attn\.(q|v)_proj|model\.(state_proj|action_in_proj|action_out_proj|action_time_mlp_in|action_time_mlp_out))" \
    --peft.full_training_modules="['action_in_proj', 'action_out_proj']"
