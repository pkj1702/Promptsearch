#!/bin/bash
# Real-robot (ICON xArm 7) pi0.5 CPG PPO: basket checkpoint -> "put red bird in round gray bowl".
# Config icon_arm_bird_bowl_ppo_openpi_pi05_cpg_neg_w3.0.yaml. Runs on the GPU server; the arm is driven by
#   python scripts/hardware/rl_env_server.py --port 8765        (robot PC, pi05_taco repo, ROS venv)
# reached through the reverse ssh tunnel opened on the robot PC:
#   ssh -N -o ServerAliveInterval=30 -R 127.0.0.1:18765:127.0.0.1:8765 <user>@<this server>
# The env connects to env.train.server.{host,port} (127.0.0.1:18765) and waits up to 30 min for it.
#
# Same environment handling as run_t6_cpg_gpu3.sh (GPU pinning before `ray start`, Ray temp under $HOME,
# thread caps, worker niceness), without the LIBERO / MuJoCo parts.
#
# Usage:  bash examples/embodiment/run_icon_arm_bird_bowl_ppo.sh [config_name] [hydra overrides...]
#   GPU="0,5"  physical GPUs; hardware rank 0 = first, rank 1 = second (see cluster.component_placement)
#   ROBOT_HOST / ROBOT_PORT  override env.{train,eval}.server.host / port (e.g. the robot PC's address, if reachable)
#   resume:    bash examples/embodiment/run_icon_arm_bird_bowl_ppo.sh "" runner.resume_dir=<ckpt>/checkpoints/global_step_N
set -o pipefail

export EMBODIED_PATH="$( cd "$(dirname "${BASH_SOURCE[0]}" )" && pwd )"
export REPO_PATH=$(dirname $(dirname "$EMBODIED_PATH"))
export SRC_FILE="${EMBODIED_PATH}/${ENTRY:-train_embodied_agent.py}"   # ENTRY=eval_embodied_agent.py: see eval_icon_arm_bird_bowl.sh

export CUDA_VISIBLE_DEVICES=${GPU:-${CUDA_VISIBLE_DEVICES:-"0,5"}}
export RLINF_PHYSICAL_ACCELERATORS=${RLINF_PHYSICAL_ACCELERATORS:-$CUDA_VISIBLE_DEVICES}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-8}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-8}
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export RAY_worker_niceness=${RAY_worker_niceness:-0}
# Generous Ray liveness margins: the env blocks for as long as the operator takes to reset the scene.
export RAY_gcs_rpc_server_reconnect_timeout_s=${RAY_gcs_rpc_server_reconnect_timeout_s:-600}
export RAY_gcs_server_request_timeout_seconds=${RAY_gcs_server_request_timeout_seconds:-300}
export RAY_grpc_client_keepalive_time_ms=${RAY_grpc_client_keepalive_time_ms:-300000}
export RAY_grpc_client_keepalive_timeout_ms=${RAY_grpc_client_keepalive_timeout_ms:-600000}
export RAY_health_check_timeout_ms=${RAY_health_check_timeout_ms:-300000}
export RAY_health_check_failure_threshold=${RAY_health_check_failure_threshold:-10}
export RAY_memory_monitor_refresh_ms=0

source "${REPO_PATH}/.venv/bin/activate"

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
    ray start --head --temp-dir="$RAY_TMP_DIR" --disable-usage-stats --num-cpus=${RAY_NUM_CPUS:-16}
else
    echo "WARNING: reusing a Ray head that is already running. Its GPUs were fixed when it started;"
    echo "         if that was not CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}, run 'ray stop' first."
fi

export PYTHONPATH=${REPO_PATH}:$PYTHONPATH

CONFIG_NAME=${1:-"icon_arm_bird_bowl_ppo_openpi_pi05_cpg_neg_w3.0"}
[ -z "$CONFIG_NAME" ] && CONFIG_NAME="icon_arm_bird_bowl_ppo_openpi_pi05_cpg_neg_w3.0"
LOG_DIR=${LOG_DIR:-"${REPO_PATH}/logs/$(date +'%Y%m%d-%H:%M:%S')-${CONFIG_NAME}"}
MEGA_LOG_FILE="${LOG_DIR}/run_embodiment.log"
mkdir -p "${LOG_DIR}"
ROBOT_OVERRIDES=""
[ -n "${ROBOT_HOST:-}" ] && ROBOT_OVERRIDES+=" env.train.server.host=${ROBOT_HOST} env.eval.server.host=${ROBOT_HOST}"
[ -n "${ROBOT_PORT:-}" ] && ROBOT_OVERRIDES+=" env.train.server.port=${ROBOT_PORT} env.eval.server.port=${ROBOT_PORT}"
# An array, not a string: an override may contain spaces, e.g. "env.eval.task_description=put red bird in gray bowl".
CMD=(python "${SRC_FILE}" --config-path "${EMBODIED_PATH}/config/" --config-name "${CONFIG_NAME}" "runner.logger.log_path=${LOG_DIR}" ${ROBOT_OVERRIDES} "${@:2}")
echo "${CMD[*]}" > "${MEGA_LOG_FILE}"
echo "Log: ${MEGA_LOG_FILE}"
"${CMD[@]}" 2>&1 | tee -a "${MEGA_LOG_FILE}"
