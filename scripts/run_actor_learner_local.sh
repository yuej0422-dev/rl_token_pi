#!/bin/bash
# Run Actor and Learner Locally (for testing)

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_DIR"

CONFIG="${1:-configs/train_pi05_rlt_flexiv.json}"

echo "=== Running Actor + Learner Locally ==="
echo "Config: $CONFIG"

python -c "
import sys
sys.path.insert(0, '.')
from rl import run_actor_learner_local

run_actor_learner_local('$CONFIG')
"

echo "=== Training Complete ==="
