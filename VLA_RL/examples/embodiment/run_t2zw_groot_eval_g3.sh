#!/bin/bash
# 2026-11-05: copy of run_t6_groot_eval.sh for the GR00T T2ZW evals: default GPU 3 / RAY_PORT 6403 + RAY_AUTH_MODE=token.
# 2026-10-22: copy of run_t5_groot_eval.sh for the GR00T T6 right-plate evals: default GPU 2 / RAY_PORT 6402, and the
# python command is built as a bash ARRAY so Hydra overrides with spaces (e.g. actor.model.prompt_override="put white mug atop right plate")
# are passed as single arguments.  Usage: CUDA_VISIBLE_DEVICES=2 RAY_PORT=6402 bash examples/embodiment/run_t6_groot_eval.sh <config> [override ...]
# EVAL-ONLY launcher for the GR00T venv (2026-10-18): copy of run_t6_eval.sh (.venv-gr00t, default GPU 6). Original header:
# EVAL-ONLY launcher (2026-10-12): copy of run_t6_cpg_gpu3.sh that runs eval_embodied_agent.py on its OWN
# Ray head (RAY_PORT / RAY_TMP_DIR per run) so two evals can run concurrently on different GPUs.
# Usage: CUDA_VISIBLE_DEVICES=<gpu> RAY_PORT=<port> bash examples/embodiment/run_t5_groot_eval.sh <config_name>
# Original header:
#   * CUDA_VISIBLE_DEVICES=3 exported BEFORE `ray start` (Ray then only sees GPU 3);
#   * Ray temp / TMPDIR under $HOME (no /data on this box);
#   * OMP/MKL thread caps (PyTorch otherwise spins ~60 cores on this 64-core server);
#   * checkpoints on /ICONAS via runner.checkpoint_dir in the config.
# Usage: bash examples/embodiment/run_t6_cpg_gpu3.sh [config_name]
set -o pipefail

export EMBODIED_PATH="$( cd "$(dirname "${BASH_SOURCE[0]}" )" && pwd )"
export REPO_PATH=$(dirname $(dirname "$EMBODIED_PATH"))
export SRC_FILE="${EMBODIED_PATH}/eval_embodied_agent.py"

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-3}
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
export USE_TF=0 TRANSFORMERS_NO_TF=1

RAY_PORT=${RAY_PORT:-6403}
# Ray 2.59 token auth: an explicit RAY_ADDRESS does not auto-enable the client token mode (InvalidAuthToken loop otherwise).
export RAY_AUTH_MODE=${RAY_AUTH_MODE:-token}
RAY_TMP_DIR=${RAY_TMP_DIR:-"$HOME/RLinf/ray_tmp_eval_${RAY_PORT}"}
TMPDIR_BASE=${TMPDIR_BASE:-"$HOME/RLinf/tmp"}
mkdir -p "$RAY_TMP_DIR" "$TMPDIR_BASE"
export TMPDIR="$TMPDIR_BASE" TMP="$TMPDIR_BASE" TEMP="$TMPDIR_BASE"

HARD_NOFILE=$(ulimit -Hn)
if [ "$HARD_NOFILE" != "unlimited" ]; then
    ulimit -Sn "$HARD_NOFILE" 2>/dev/null || ulimit -Sn 65535 2>/dev/null || true
else
    ulimit -Sn 1048576 2>/dev/null || true
fi

# Dedicated Ray head for this eval (never `ray stop --force`: that would kill the other GPU's run).
export RAY_ADDRESS="127.0.0.1:${RAY_PORT}"
if ! ray status --address "$RAY_ADDRESS" >/dev/null 2>&1; then
    echo "Starting Ray head (GPU ${CUDA_VISIBLE_DEVICES} only) on port ${RAY_PORT} with --temp-dir=$RAY_TMP_DIR"
    ray start --head --port="$RAY_PORT" --include-dashboard=false --temp-dir="$RAY_TMP_DIR" \
        --disable-usage-stats --num-cpus=${RAY_NUM_CPUS:-24}
fi

export MUJOCO_GL=${MUJOCO_GL:-"egl"}
export PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-"egl"}
export PYTHONPATH=${REPO_PATH}:${REPO_PATH}/.venv/libero:$PYTHONPATH
export ROBOT_PLATFORM=${ROBOT_PLATFORM:-"LIBERO"}
export LIBERO_TYPE=standard

CONFIG_NAME=${1:?config name required}
LOG_DIR="${REPO_PATH}/logs/$(date +'%Y%m%d-%H:%M:%S')-${CONFIG_NAME}"
MEGA_LOG_FILE="${LOG_DIR}/run_embodiment.log"
mkdir -p "${LOG_DIR}"
CMD=(python "${SRC_FILE}" --config-path "${EMBODIED_PATH}/config/" --config-name "${CONFIG_NAME}" "runner.logger.log_path=${LOG_DIR}" "${@:2}")
printf '%q ' "${CMD[@]}" > "${MEGA_LOG_FILE}"; echo >> "${MEGA_LOG_FILE}"
echo "Log: ${MEGA_LOG_FILE}"
"${CMD[@]}" 2>&1 | tee -a "${MEGA_LOG_FILE}"
