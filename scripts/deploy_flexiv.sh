#!/bin/bash
# Deploy PI05-RLT on Flexiv Real Robot (with 3 cameras)
# Supports human intervention via --enable_human flag

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_DIR"

# Default: use the correct config filename
CONFIG="${1:-configs/deploy_pi05_rlt_flexiv.json}"
CHECKPOINT="${2:-}"

ENABLE_HUMAN=""
TELEOP_DEVICE="keyboard"

# Parse flags
while [[ $# -gt 0 ]]; do
    case $1 in
        --enable-human)
            ENABLE_HUMAN="--enable_human"
            TELEOP_DEVICE="${3:-keyboard}"
            shift 2
            ;;
        --spacemouse)
            ENABLE_HUMAN="--enable_human"
            TELEOP_DEVICE="spacemouse"
            shift
            ;;
        --sim)
            SIM_FLAG="--sim_mode"
            shift
            ;;
        *)
            shift
            ;;
    esac
done

echo "=== Deploying PI05-RLT on Flexiv ==="
echo "Config: $CONFIG"
echo "Checkpoint: ${CHECKPOINT:-none (use config default)}"
echo "Human intervention: ${ENABLE_HUMAN:+enabled ($TELEOP_DEVICE)}"
echo "Mode: ${SIM_FLAG:+simulation} real robot"

CMD="python -m deploy.pi05_rlt_inference \
    --config \"$CONFIG\" \
    --device cuda \
    --embodiment_config /home/dx/jy/rl_token_pi/configs/flexiv_rizon4s_embodiment.json \
    $ENABLE_HUMAN \
    --teleop_device $TELEOP_DEVICE \
    ${SIM_FLAG:-} \
    ${CHECKPOINT:+--checkpoint \"$CHECKPOINT\"}"

echo "Running: $CMD"
eval $CMD

echo "=== Deployment Finished ==="
