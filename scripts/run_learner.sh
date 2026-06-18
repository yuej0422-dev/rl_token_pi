#!/bin/bash
# Run Learner Process

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_DIR"

CONFIG="${1:-configs/train_pi05_rlt_flexiv.json}"

echo "=== Running Learner Process ==="
echo "Config: $CONFIG"

python -m rl.learner \
    --config "$CONFIG" \
    --mode learner \
    --device cuda

echo "=== Learner Process Finished ==="
