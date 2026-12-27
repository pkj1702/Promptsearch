#!/bin/bash
# TRAINING launcher (2026-10-12): copy of run_t6_cpg_gpu3.sh that starts its OWN Ray head (RAY_PORT /
# RAY_TMP_DIR per run, like run_t6_eval.sh) so two trainings can run concurrently on different GPUs.
# Usage: CUDA_VISIBLE_DEVICES=<gpu> RAY_PORT=<port> bash examples/embodiment/run_t6_train.sh <config_name> [hydra overrides]
# Never `ray stop --force` here: it would kill the other GPU's run.
# Original header:
# T6 CPG-in-the-loop PPO on GPU 3 only. Copy of run_embodiment.sh with:
#   * CUDA_VISIBLE_DEVICES=3 exported BEFORE `ray start` (Ray then only sees GPU 3);
#   * Ray temp / TMPDIR under $HOME (no /data on this box);
#   * OMP/MKL thread caps (PyTorch otherwise spins ~60 cores on this 64-core server);
#   * checkpoints on /ICONAS via runner.checkpoint_dir in the config.
# Usage: bash examples/embodiment/run_t6_cpg_gpu3.sh [config_name]
set -o pipefail

export EMBODIED_PATH="$( cd "$(dirname "${BASH_SOURCE[0]}" )" && pwd )"
export REPO_PATH=$(dirname $(dirname "$EMBODIED_PATH"))
export SRC_FILE="${EMBODIED_PATH}/train_embodied_agent.py"

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-3}
# Tell the RLinf scheduler which physical GPUs exist (see rlinf/scheduler/hardware/accelerators/nvidia_gpu.py);
# Ray workers inherit it from the raylet started below.
export RLINF_PHYSICAL_ACCELERATORS=${RLINF_PHYSICAL_ACCELERATORS:-$CUDA_VISIBLE_DEVICES}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-8}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-8}
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

# 2026-10-12: the box regularly hits load averages of several hundred (other users' jobs). With Ray's
# default 60 s GCS reconnect / 2 min gRPC keepalive, a stall of a few minutes killed both phase-1 runs
# ("Failed to connect to GCS within 60 seconds", "keepalive watchdog timeout"). Raise every Ray liveness
# timeout to 10-30 min. Names verified against ray 2.59 _raylet.so; RAY_<name> is read by raylet/GCS at
# `ray start` and by every worker (inherited env).
export RAY_gcs_rpc_server_reconnect_timeout_s=${RAY_gcs_rpc_server_reconnect_timeout_s:-1800}
export RAY_gcs_server_request_timeout_seconds=${RAY_gcs_server_request_timeout_seconds:-600}
export RAY_gcs_rpc_server_connect_timeout_s=${RAY_gcs_rpc_server_connect_timeout_s:-120}
export RAY_grpc_client_keepalive_time_ms=${RAY_grpc_client_keepalive_time_ms:-600000}
export RAY_grpc_client_keepalive_timeout_ms=${RAY_grpc_client_keepalive_timeout_ms:-1200000}
export RAY_grpc_keepalive_time_ms=${RAY_grpc_keepalive_time_ms:-600000}
export RAY_grpc_keepalive_timeout_ms=${RAY_grpc_keepalive_timeout_ms:-1200000}
export RAY_health_check_period_ms=${RAY_health_check_period_ms:-10000}
export RAY_health_check_timeout_ms=${RAY_health_check_timeout_ms:-600000}
export RAY_health_check_failure_threshold=${RAY_health_check_failure_threshold:-20}
export RAY_raylet_death_check_interval_milliseconds=${RAY_raylet_death_check_interval_milliseconds:-60000}

source "${REPO_PATH}/.venv/bin/activate"

RAY_PORT=${RAY_PORT:-6500}
RAY_TMP_DIR=${RAY_TMP_DIR:-"$HOME/RLinf/ray_tmp_train_${RAY_PORT}"}
TMPDIR_BASE=${TMPDIR_BASE:-"$HOME/RLinf/tmp"}
mkdir -p "$RAY_TMP_DIR" "$TMPDIR_BASE"
export TMPDIR="$TMPDIR_BASE" TMP="$TMPDIR_BASE" TEMP="$TMPDIR_BASE"

HARD_NOFILE=$(ulimit -Hn)
if [ "$HARD_NOFILE" != "unlimited" ]; then
    ulimit -Sn "$HARD_NOFILE" 2>/dev/null || ulimit -Sn 65535 2>/dev/null || true
else
    ulimit -Sn 1048576 2>/dev/null || true
fi

# Dedicated Ray head for this run (never `ray stop --force`: that would kill the other GPU's run).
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
CMD="python ${SRC_FILE} --config-path ${EMBODIED_PATH}/config/ --config-name ${CONFIG_NAME} runner.logger.log_path=${LOG_DIR} ${@:2}"
echo "${CMD}" > "${MEGA_LOG_FILE}"
echo "Log: ${MEGA_LOG_FILE}"
${CMD} 2>&1 | tee -a "${MEGA_LOG_FILE}"
EXIT_CODE=$?
echo "EXIT_CODE=${EXIT_CODE}" | tee -a "${MEGA_LOG_FILE}"
exit ${EXIT_CODE}
