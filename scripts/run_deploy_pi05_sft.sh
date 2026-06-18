#!/bin/bash
# PI05 SFT Deployment — SmolVLA-style launcher
# Mirrors /home/dx/loy/old_deploy/deploy/pi0_multiprocessing_all_smolvla_sft.sh
# and /home/dx/loy/old_deploy/deploy/pi0_multiprocessing_all_pi05_gpu_human.sh
#
# sudo chmod 777 /dev/ttyACM*
# sudo chmod 777 /dev/ttyUSB*
#
# Environment: conda activate official_lerobot_pi  (same as training)
# Working dir: /home/dx/loy/old_deploy/deploy/deploy_pi05/official_lerobot_code
#              (so the leRobot package on PYTHONPATH is used, NOT pip's site-packages)
#
# Examples:
#   ./run_deploy_pi05_sft.sh
#   ./run_deploy_pi05_sft.sh --fusion_type CHUNK
#   ./run_deploy_pi05_sft.sh --record_images
#   ./run_deploy_pi05_sft.sh --task "Custom instruction"
#   ./run_deploy_pi05_sft.sh --disable_human

set -e

# ── Defaults (mirror pi0_multiprocessing_all_smolvla_sft.sh) ─────────────────
SAFE_TENSOR_PATH="/home/dx/jy/rl_token_pi/outputs/pi05_sft/checkpoints/003000/pretrained_model"
CONFIG_PATH="/home/dx/jy/rl_token_pi/configs/flexiv_rizon4s_embodiment.json"

# Conda env & cwd must match the deploy/runtime stack so Flexiv/pinocchio/easyhid
# come from smolvla while lerobot comes from official_lerobot_code/src.
WORK_DIR="/home/dx/loy/old_deploy/deploy/deploy_pi05/official_lerobot_code"
# Workspace binds to smolvla (has easyhid + matches the legacy deploy's
# python/torch stack). official_lerobot_pi kept as fallback if needed.
# CONDA_ENV="official_lerobot_pi"
CONDA_ENV="smolvla"
PYTHON_BIN="/home/dx/miniconda3/envs/${CONDA_ENV}/bin/python"
PI05_TRANSFORMERS_SRC="/home/dx/loy/old_deploy/deploy/deploy_pi05/official_lerobot_dependencies/transformers-fix-lerobot_openpi/src"
PI05_TOKENIZERS_SRC="/home/dx/jy/rl_token_pi/deploy/py_vendor/tokenizers_0_21_4"

# Task desc kept in sync with the training set's tasks.parquet entry.
DEFAULT_TASK="pick up the Ethernet cable and insert it into the Ethernet port"
TASK="$DEFAULT_TASK"

FUSION_TYPE="TE"
ENABLE_HUMAN=1         # default ON
RECORD_TRAJECTORY=0    # default OFF, matching the reference smolvla launcher
RECORD_IMAGES=0        # default OFF; enable explicitly when collecting data
RECORD_ALL_STEPS=0     # default: human-only (matches smolvla default behavior)
VIDEO_RECORDING=0
USE_CFNTTS=0
USE_OPT_TTS=0
RECORD_ROOT="/home/dx/jy/rl_token_pi/deploy_human_traj"
RECORD_DATASET_NAME=""
HUMAN_EPS=1e-3
HUMAN_ACTION_INDICES=""    # empty = all axes
HUMAN_MAX_LINEAR=0.08
HUMAN_MAX_ANGULAR=0.0
HUMAN_SINGLE_AXIS=1
POLICY_TCP_LINEAR_STEP=0.004
POLICY_TCP_ANGULAR_STEP=0.0
POLICY_ACTION_FILTER_TAU_S=0.0
POLICY_DEBUG_EVERY_STEPS=10
POLICY_HANDOFF_BLEND_S=0.80
POLICY_HANDOFF_MAX_JOINT_STEP=0.008
MAX_EPISODE_STEPS=300
RESET_SETTLE_S=6.0
RESET_JOINT_SPEED_RAD_S=0.08

# ── Parse flags (smolvla-style: each option on its own line for commenting) ───
while [[ $# -gt 0 ]]; do
    case $1 in
        --safe_tensor_path|--checkpoint)
            SAFE_TENSOR_PATH="$2"; shift 2 ;;
        --config_path|--config)
            CONFIG_PATH="$2"; shift 2 ;;
        --task)
            TASK="$2"; shift 2 ;;
        --fusion_type)
            FUSION_TYPE="$2"; shift 2 ;;
        --test_inx)
            shift ;;   # accepted for smolvla compatibility, ignored
        --enable_human_intervention|--enable_human)
            ENABLE_HUMAN=1; shift ;;
        --disable_human|--no_human)
            ENABLE_HUMAN=0; shift ;;
        --use_cfntts)
            USE_CFNTTS=1; shift ;;
        --use_opt_tts)
            USE_OPT_TTS=1; shift ;;
        --video_recording)
            VIDEO_RECORDING=1; shift ;;
        --record_trajectory)
            RECORD_TRAJECTORY=1; shift ;;
        --record_all_steps)
            RECORD_ALL_STEPS=1; shift ;;
        --record_images)
            RECORD_IMAGES=1; shift ;;
        --no_record_images)
            RECORD_IMAGES=0; shift ;;
        --record_root)
            RECORD_ROOT="$2"; shift 2 ;;
        --record_dataset_name)
            RECORD_DATASET_NAME="$2"; shift 2 ;;
        --human_eps)
            HUMAN_EPS="$2"; shift 2 ;;
        --human_action_indices)
            HUMAN_ACTION_INDICES="$2"; shift 2 ;;
        --human_max_linear)
            HUMAN_MAX_LINEAR="$2"; shift 2 ;;
        --human_max_angular)
            HUMAN_MAX_ANGULAR="$2"; shift 2 ;;
        --policy_tcp_linear_step)
            POLICY_TCP_LINEAR_STEP="$2"; shift 2 ;;
        --policy_tcp_angular_step)
            POLICY_TCP_ANGULAR_STEP="$2"; shift 2 ;;
        --policy_action_filter_tau_s)
            POLICY_ACTION_FILTER_TAU_S="$2"; shift 2 ;;
        --policy_debug_every_steps)
            POLICY_DEBUG_EVERY_STEPS="$2"; shift 2 ;;
        --policy_handoff_blend_s)
            POLICY_HANDOFF_BLEND_S="$2"; shift 2 ;;
        --policy_handoff_max_joint_step)
            POLICY_HANDOFF_MAX_JOINT_STEP="$2"; shift 2 ;;
        --max_episode_steps)
            MAX_EPISODE_STEPS="$2"; shift 2 ;;
        --reset_settle_s)
            RESET_SETTLE_S="$2"; shift 2 ;;
        --reset_joint_speed_rad_s)
            RESET_JOINT_SPEED_RAD_S="$2"; shift 2 ;;
        --human_single_axis)
            HUMAN_SINGLE_AXIS=1; shift ;;
        --no_human_single_axis)
            HUMAN_SINGLE_AXIS=0; shift ;;
        -h|--help)
            cat <<EOF
Usage: $0 [OPTIONS]

Core:
  --safe_tensor_path PATH      Checkpoint dir (default: $SAFE_TENSOR_PATH)
  --config_path PATH           Embodiment config (default: $CONFIG_PATH)
  --task TEXT                  Language instruction (default: training task)
  --fusion_type TYPE           TE|STE|RAE|RTC|NO|CHUNK (default: TE)

Human intervention (default: ON):
  --enable_human_intervention  Enable SpaceMouse intervention (default)
  --disable_human              Disable SpaceMouse intervention
  --human_eps EPS              Deadzone (default: 1e-3)
  --human_action_indices LIST  Comma-separated action indices (default: all)
  --human_max_linear V         Max linear speed m/s (default: 0.08)
  --human_max_angular V        Max angular speed rad/s (default: 0.0; TCP rotation locked)
  --human_single_axis          Use strongest single axis (default)
  --no_human_single_axis       Disable single-axis teleop

Policy TCP:
  --policy_tcp_linear_step V   Max policy delta-TCP translation per cycle (default: 0.004)
  --policy_tcp_angular_step V  Kept for compatibility; TCP rotation is locked to zero
  --policy_action_filter_tau_s Policy delta-TCP low-pass time constant (default: 0.0; disabled)
  --policy_debug_every_steps N Print PolicyDebug every N policy steps (default: 10; use 1 briefly)
  --policy_handoff_blend_s V   Human-to-policy blend duration in seconds (default: 0.80)
  --policy_handoff_max_joint_step V  Max joint step during handoff (default: 0.008 rad)
  --max_episode_steps N        Reset episode after N action steps (default: 300)
  --reset_settle_s V           Hold after reset before episode start (default: 6.0s)
  --reset_joint_speed_rad_s V  Reset joint interpolation speed (default: 0.08 rad/s)

Recording (default: trajectory + images OFF, all_steps OFF):
  --record_trajectory          Record trajectories
  --record_images              Record camera images
  --record_all_steps           Record all steps (default: human-only)
  --no_record_images           Disable image recording
  --record_root PATH           Output root (default: $RECORD_ROOT)
  --record_dataset_name NAME   Dataset folder (default: timestamp)

Other:
  --video_recording            Record video
  --use_cfntts / --use_opt_tts CFnTTS / OptTTS (experimental)
EOF
            exit 0 ;;
        *)
            echo "[run_deploy_pi05_sft.sh] Unknown option: $1"; exit 1 ;;
    esac
done

# ── Build command ─────────────────────────────────────────────────────────────
# Run from the official_lerobot_code dir with that env on PYTHONPATH, just like
# train_pi05_sft.sh. This is critical: the lerobot package under src/ has the
# PI05Policy; the pip-installed one in conda may not.
CMD="$PYTHON_BIN /home/dx/jy/rl_token_pi/deploy/pi05_sft_deploy.py \
    --checkpoint '$SAFE_TENSOR_PATH' \
    --config '$CONFIG_PATH' \
    --task '$TASK' \
    --fusion_type $FUSION_TYPE"

if [[ "$ENABLE_HUMAN" == "1" ]]; then
    CMD="$CMD --enable_human_intervention"
    CMD="$CMD --human_eps $HUMAN_EPS"
    CMD="$CMD --human_max_linear $HUMAN_MAX_LINEAR"
    CMD="$CMD --human_max_angular $HUMAN_MAX_ANGULAR"
    [[ -n "$HUMAN_ACTION_INDICES" ]] && CMD="$CMD --human_action_indices '$HUMAN_ACTION_INDICES'"
    CMD="$CMD --human_single_axis $([[ "$HUMAN_SINGLE_AXIS" == "1" ]] && echo "True" || echo "False")"
else
    CMD="$CMD --enable_human_intervention False"
fi
CMD="$CMD --policy_tcp_linear_step $POLICY_TCP_LINEAR_STEP"
CMD="$CMD --policy_tcp_angular_step $POLICY_TCP_ANGULAR_STEP"
CMD="$CMD --policy_action_filter_tau_s $POLICY_ACTION_FILTER_TAU_S"
CMD="$CMD --policy_debug_every_steps $POLICY_DEBUG_EVERY_STEPS"
CMD="$CMD --policy_handoff_blend_s $POLICY_HANDOFF_BLEND_S"
CMD="$CMD --policy_handoff_max_joint_step $POLICY_HANDOFF_MAX_JOINT_STEP"
CMD="$CMD --max_episode_steps $MAX_EPISODE_STEPS"
CMD="$CMD --reset_settle_s $RESET_SETTLE_S"
CMD="$CMD --reset_joint_speed_rad_s $RESET_JOINT_SPEED_RAD_S"

if [[ "$RECORD_TRAJECTORY" == "1" ]]; then
    CMD="$CMD --record_trajectory"
    if [[ "$RECORD_ALL_STEPS" == "1" ]]; then
        CMD="$CMD --record_all_steps"
    fi
    if [[ "$RECORD_IMAGES" == "1" ]]; then
        CMD="$CMD --record_images"
    fi
    [[ -n "$RECORD_DATASET_NAME" ]] && CMD="$CMD --record_dataset_name '$RECORD_DATASET_NAME'"
fi
CMD="$CMD --record_root '$RECORD_ROOT'"

[[ "$VIDEO_RECORDING" == "1" ]] && CMD="$CMD --video_recording"
[[ "$USE_CFNTTS" == "1" ]] && CMD="$CMD --use_cfntts"
[[ "$USE_OPT_TTS" == "1" ]] && CMD="$CMD --use_opt_tts"

# ── Print summary ─────────────────────────────────────────────────────────────
echo "=========================================="
echo "PI05 SFT Deployment (SmolVLA-style)"
echo "=========================================="
echo "Conda env         : $CONDA_ENV"
echo "Python            : $PYTHON_BIN"
echo "Working dir       : $WORK_DIR"
echo "Transformers src  : $PI05_TRANSFORMERS_SRC"
echo "Tokenizers shim   : $PI05_TOKENIZERS_SRC"
echo "Checkpoint        : $SAFE_TENSOR_PATH"
echo "Config            : $CONFIG_PATH"
echo "Task              : $TASK"
echo "Fusion            : $FUSION_TYPE"
echo "Human             : $([[ $ENABLE_HUMAN == 1 ]] && echo ON || echo OFF)"
echo "Human linear max  : $HUMAN_MAX_LINEAR"
echo "Human angular max : $HUMAN_MAX_ANGULAR (rotation locked in code)"
echo "Policy TCP step   : linear=$POLICY_TCP_LINEAR_STEP angular=$POLICY_TCP_ANGULAR_STEP (rotation locked in code)"
echo "Policy filter tau : $POLICY_ACTION_FILTER_TAU_S"
echo "Policy debug every: $POLICY_DEBUG_EVERY_STEPS steps"
echo "Policy handoff    : blend=${POLICY_HANDOFF_BLEND_S}s max_joint_step=${POLICY_HANDOFF_MAX_JOINT_STEP}rad"
echo "Max episode steps : $MAX_EPISODE_STEPS"
echo "Reset settle      : ${RESET_SETTLE_S}s"
echo "Reset joint speed : ${RESET_JOINT_SPEED_RAD_S} rad/s"
echo "Record trajectory : $([[ $RECORD_TRAJECTORY == 1 ]] && echo ON || echo OFF)"
echo "Record images     : $([[ $RECORD_IMAGES == 1 ]] && echo ON || echo OFF)"
echo "Record all steps  : $([[ $RECORD_ALL_STEPS == 1 ]] && echo ON || echo OFF)"
echo "Record root       : $RECORD_ROOT"
echo "=========================================="
echo ""
echo "Running: cd $WORK_DIR && PYTHONPATH=$PI05_TOKENIZERS_SRC:$PI05_TRANSFORMERS_SRC:$WORK_DIR/src:\$PYTHONPATH $CMD"
echo ""

# Use the env's absolute Python so this launcher is robust even when the caller's
# shell did not actually activate smolvla.
eval "$(/home/dx/miniconda3/bin/conda shell.bash hook)"
conda activate "$CONDA_ENV"
cd "$WORK_DIR"
export PYTHONPATH="$PI05_TOKENIZERS_SRC:$PI05_TRANSFORMERS_SRC:$WORK_DIR/src:${PYTHONPATH:-}"

eval $CMD
