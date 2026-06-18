#!/bin/bash
# PI05 SFT smoke test: cameras + model + shared memory + one inference.
# This does not connect to the Flexiv arm.

set -e

SAFE_TENSOR_PATH="/home/dx/jy/rl_token_pi/outputs/pi05_sft/checkpoints/003000/pretrained_model"
CONFIG_PATH="/home/dx/jy/rl_token_pi/configs/flexiv_rizon4s_embodiment.json"
WORK_DIR="/home/dx/loy/old_deploy/deploy/deploy_pi05/official_lerobot_code"
CONDA_ENV="smolvla"
PI05_TRANSFORMERS_SRC="/home/dx/loy/old_deploy/deploy/deploy_pi05/official_lerobot_dependencies/transformers-fix-lerobot_openpi/src"
PI05_TOKENIZERS_SRC="/home/dx/jy/rl_token_pi/deploy/py_vendor/tokenizers_0_21_4"
TASK="pick up the Ethernet cable and insert it into the Ethernet port"
TIMEOUT_S=90
MODEL_READY_TIMEOUT_S=180

while [[ $# -gt 0 ]]; do
    case $1 in
        --safe_tensor_path|--checkpoint)
            SAFE_TENSOR_PATH="$2"; shift 2 ;;
        --config_path|--config)
            CONFIG_PATH="$2"; shift 2 ;;
        --task)
            TASK="$2"; shift 2 ;;
        --timeout_s)
            TIMEOUT_S="$2"; shift 2 ;;
        --model_ready_timeout_s)
            MODEL_READY_TIMEOUT_S="$2"; shift 2 ;;
        -h|--help)
            cat <<EOF
Usage: $0 [OPTIONS]

  --checkpoint PATH            Checkpoint dir
  --config PATH                Embodiment config
  --task TEXT                  Language instruction
  --timeout_s SECONDS          Action inference timeout
  --model_ready_timeout_s SEC  Camera/model startup timeout
EOF
            exit 0 ;;
        *)
            echo "[smoke_deploy_pi05_sft.sh] Unknown option: $1"; exit 1 ;;
    esac
done

echo "=========================================="
echo "PI05 SFT Smoke Test (no robot arm)"
echo "=========================================="
echo "Conda env  : $CONDA_ENV"
echo "Working dir: $WORK_DIR"
echo "Transformers src: $PI05_TRANSFORMERS_SRC"
echo "Tokenizers shim : $PI05_TOKENIZERS_SRC"
echo "Checkpoint : $SAFE_TENSOR_PATH"
echo "Config     : $CONFIG_PATH"
echo "Task       : $TASK"
echo "=========================================="

eval "$(/home/dx/miniconda3/bin/conda shell.bash hook)"
conda activate "$CONDA_ENV"
cd "$WORK_DIR"
export PYTHONPATH="$PI05_TOKENIZERS_SRC:$PI05_TRANSFORMERS_SRC:$WORK_DIR/src:${PYTHONPATH:-}"

python /home/dx/jy/rl_token_pi/deploy/pi05_sft_smoke.py \
    --checkpoint "$SAFE_TENSOR_PATH" \
    --config "$CONFIG_PATH" \
    --task "$TASK" \
    --timeout_s "$TIMEOUT_S" \
    --model_ready_timeout_s "$MODEL_READY_TIMEOUT_S"
