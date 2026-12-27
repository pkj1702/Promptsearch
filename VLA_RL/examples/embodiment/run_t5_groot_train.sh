#!/bin/bash
# GR00T T5 CPG PPO launcher (2026-10-18): copy of run_t6_cpg_gpu3.sh that uses the separate GR00T venv
# (.venv-gr00t: gr00t = ~/Isaac-GR00T-n1.5 editable, transformers 4.51.3, flash-attn 2.7.4) and defaults to GPU 6.
# NOTE: .venv-gr00t must keep mujoco==3.2.3 (installed over the gr00t.txt pin 3.3.7 on 2026-10-18; 3.3.7 breaks the T5 policy).
# Original header:
#   * CUDA_VISIBLE_DEVICES=3 exported BEFORE `ray start` (Ray then only sees GPU 3);
#   * Ray temp / TMPDIR under $HOME (no /data on this box);
#   * OMP/MKL thread caps (PyTorch otherwise spins ~60 cores on this 64-core server);
#   * checkpoints on /ICONAS via runner.checkpoint_dir in the config.
# Usage: bash examples/embodiment/run_t5_groot_train.sh [config_name]
set -o pipefail

export EMBODIED_PATH="$( cd "$(dirname "${BASH_SOURCE[0]}" )" && pwd )"
export REPO_PATH=$(dirname $(dirname "$EMBODIED_PATH"))
export SRC_FILE="${EMBODIED_PATH}/train_embodied_agent.py"

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-6}
# Tell the RLinf scheduler which physical GPUs exist (see rlinf/scheduler/hardware/accelerators/nvidia_gpu.py);
# Ray workers inherit it from the raylet started below.
export RLINF_PHYSICAL_ACCELERATORS=${RLINF_PHYSICAL_ACCELERATORS:-$CUDA_VISIBLE_DEVICES}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-8}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-8}
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

RLINF_VENV=${RLINF_VENV:-.venv-gr00t}
source "${REPO_PATH}/${RLINF_VENV}/bin/activate"
export USE_TF=0 TRANSFORMERS_NO_TF=1   # a numpy-2 built tensorflow is importable in this venv; keep transformers off it

RAY_TMP_DIR=${RAY_TMP_DIR:-"$HOME/RLinf/ray_tmp"}
TMPDIR_BASE=${TMPDIR_BASE:-"$HOME/RLinf/tmp"}
mkdir -p "$RAY_TMP_DIR" "$TMPDIR_BASE"
export TMPDIR="$TMPDIR_BASE" TMP="$TMPDIR_BASE" TEMP="$TMPDIR_BASE"

HARD_NOFILE=$(ulimit -Hn)
if [ "$HARD_NOFILE" != "unlimited" ]; then
    ulimit -Sn "$HARD_NOFILE" 2>/dev/null || ulimit -Sn 65535 2>/dev/null || true
else
    ulimit -Sn 1048576 2>/dev/null || true
fi

if ! ray status >/dev/null 2>&1; then
    ray stop --force >/dev/null 2>&1 || true
    echo "Starting Ray head (GPU ${CUDA_VISIBLE_DEVICES} only) with --temp-dir=$RAY_TMP_DIR"
    ray start --head --temp-dir="$RAY_TMP_DIR" --disable-usage-stats --num-cpus=${RAY_NUM_CPUS:-32}
fi

export MUJOCO_GL=${MUJOCO_GL:-"egl"}
export PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-"egl"}
export PYTHONPATH=${REPO_PATH}:${REPO_PATH}/.venv/libero:$PYTHONPATH
export ROBOT_PLATFORM=${ROBOT_PLATFORM:-"LIBERO"}
export LIBERO_TYPE=standard

CONFIG_NAME=${1:-"libero_t5_ppo_gr00t_cpg_neg_w3.0_g6"}
LOG_DIR="${REPO_PATH}/logs/$(date +'%Y%m%d-%H:%M:%S')-${CONFIG_NAME}"
MEGA_LOG_FILE="${LOG_DIR}/run_embodiment.log"
mkdir -p "${LOG_DIR}"
CMD="python ${SRC_FILE} --config-path ${EMBODIED_PATH}/config/ --config-name ${CONFIG_NAME} runner.logger.log_path=${LOG_DIR} ${@:2}"
echo "${CMD}" > "${MEGA_LOG_FILE}"
echo "Log: ${MEGA_LOG_FILE}"
${CMD} 2>&1 | tee -a "${MEGA_LOG_FILE}"
