#!/bin/bash
# Run Actor Process

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_DIR"

CONFIG="${1:-configs/train_pi05_rlt_flexiv.json}"

echo "=== Running Actor Process ==="
echo "Config: $CONFIG"

python -m rl.actor \
    --config "$CONFIG" \
    --mode actor \
    --device cuda

echo "=== Actor Process Finished ==="
