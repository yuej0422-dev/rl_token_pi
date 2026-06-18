#!/bin/bash
# Deploy Inference

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_DIR"

CONFIG="${1:-configs/deploy_pi05_rlt_flexiv.json}"
CHECKPOINT="${2:-outputs/train/pi05_rlt_flexiv/latest.pt}"

echo "=== Running Deployment Inference ==="
echo "Config: $CONFIG"
echo "Checkpoint: $CHECKPOINT"

python -m deploy.pi05_rlt_inference \
    --config "$CONFIG" \
    --checkpoint "$CHECKPOINT" \
    --device cuda

echo "=== Inference Finished ==="
