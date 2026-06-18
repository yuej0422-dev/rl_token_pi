#!/bin/bash
# Convert flexiv_assembly data to LeRobot v3.0 format.
#
# Usage:
#   ./convert.sh                          # run both: 50 demos only, then 50 demos + buffer
#   ./convert.sh 50demo                   # only 50 demos
#   ./convert.sh full                     # only 50 demos + buffer
#   ./convert.sh /path/to/output_dir      # only 50 demos -> custom output dir
#
# Environment:
#   PYTHON  python interpreter to use (default: /home/dx/miniconda3/envs/conrft_jy/bin/python3)
#
# The buffer pkl files are pickled jax arrays, so they must be loaded with the
# conrft (or conrft_jy) environment. The demo pkl is plain numpy and works in any env.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT="${SCRIPT_DIR}/convert_conrft_pkl_to_lerobot.py"
PYTHON="${PYTHON:-/home/dx/miniconda3/envs/conrft_jy/bin/python3}"

DEMO_PKL="/home/dx/waylen/conrft/examples/experiments/flexiv_assembly/demo_data/flexiv_assembly_50_demos_2026-06-10_13-57-39.pkl"
BUFFER_DIR="/home/dx/waylen/conrft/examples/experiments/flexiv_assembly/conrft/buffer"

OUT_50DEMO="/home/dx/jy/flexiv_assembly_lerobot_data_50demo"
OUT_FULL="/home/dx/jy/cable_insertion_deltaTCP"

if [ ! -f "$SCRIPT" ]; then
    echo "Error: converter script not found at $SCRIPT" >&2
    exit 1
fi

if [ ! -f "$DEMO_PKL" ]; then
    echo "Error: demo pkl not found at $DEMO_PKL" >&2
    exit 1
fi

run_50demo() {
    local out_dir="${1:-$OUT_50DEMO}"
    echo "============================================================"
    echo "[1/2] 50 demos only -> ${out_dir}"
    echo "============================================================"
    rm -rf "$out_dir"
    "$PYTHON" -u "$SCRIPT" \
        --demo-pkl "$DEMO_PKL" \
        --output   "$out_dir"
    echo "[1/2] done."
    echo
}

run_full() {
    local out_dir="${1:-$OUT_FULL}"
    if [ ! -d "$BUFFER_DIR" ]; then
        echo "Error: buffer dir not found at $BUFFER_DIR" >&2
        exit 1
    fi
    echo "============================================================"
    echo "[2/2] 50 demos + buffer -> ${out_dir}"
    echo "============================================================"
    rm -rf "$out_dir"
    "$PYTHON" -u "$SCRIPT" \
        --demo-pkl   "$DEMO_PKL" \
        --buffer-dir "$BUFFER_DIR" \
        --output     "$out_dir"
    echo "[2/2] done."
    echo
}

case "${1:-all}" in
    50demo)
        run_50demo "${2:-$OUT_50DEMO}"
        ;;
    full)
        run_full "${2:-$OUT_FULL}"
        ;;
    all|"")
        run_50demo
        run_full
        ;;
    *)
        # Treat arg as a custom output dir for the 50demo run
        run_50demo "$1"
        ;;
esac

echo "All conversions complete."
