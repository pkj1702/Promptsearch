#!/bin/bash
# T6 CPG-in-the-loop PPO on GPU 3 only. Copy of run_embodiment.sh with:
#   * CUDA_VISIBLE_DEVICES=3 exported BEFORE `ray start` (Ray then only sees GPU 3);
#   * Ray temp / TMPDIR under $HOME (no /data on this box);
#   * OMP/MKL thread caps (PyTorch otherwise spins ~60 cores on this 64-core server);
#   * checkpoints on /ICONAS via runner.checkpoint_dir in the config.
# Usage: bash examples/embodiment/run_t6_cpg_gpu3.sh [config_name]
#
# run_t6_cpg_gpu3_numa.sh (2026-10-27 copy): + NUMA_NODE (default 1 = socket of GPU 2-6; GPU 0/1 are on node 0): `ray start` is
# wrapped in `numactl --cpunodebind=$NUMA_NODE --preferred=$NUMA_NODE` so raylet and every worker it spawns run on the GPU's socket
# and allocate local memory first (10-27: actor pages were split 19 GB node0 / 15 GB node1 with the GPU on node1);
# + JAXTYPING_DISABLE=1 (openpi's jaxtyping decorators call inspect.stack() on every forward; pure overhead in training).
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
# Ray starts worker processes at nice 15 by default (raylet config worker_niceness; meant to keep raylet/GCS responsive on a
# single-tenant node).  On this shared box that put our actor/env workers below every other user's nice-0 jobs (10-27: load 90,
# training phase 12 min -> 3 h).  0 = ordinary priority, same as everyone else.  Must be set BEFORE `ray start` (raylet inherits it).
export RAY_worker_niceness=${RAY_worker_niceness:-0}
export JAXTYPING_DISABLE=${JAXTYPING_DISABLE:-1}
NUMA_NODE=${NUMA_NODE:-1}
NUMA_PREFIX=""
if [ -n "$NUMA_NODE" ]; then
    if command -v numactl >/dev/null 2>&1; then NUMA_PREFIX="numactl --cpunodebind=$NUMA_NODE --preferred=$NUMA_NODE"
    elif [ -r /sys/devices/system/node/node$NUMA_NODE/cpulist ]; then NUMA_PREFIX="taskset -c $(cat /sys/devices/system/node/node$NUMA_NODE/cpulist)"   # no numactl on this box: CPU affinity only (first-touch keeps new pages local)
    fi
fi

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
    echo "NUMA prefix: ${NUMA_PREFIX:-none}"
    $NUMA_PREFIX ray start --head --temp-dir="$RAY_TMP_DIR" --disable-usage-stats --num-cpus=${RAY_NUM_CPUS:-32}
fi

export MUJOCO_GL=${MUJOCO_GL:-"egl"}
export PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-"egl"}
export PYTHONPATH=${REPO_PATH}:${REPO_PATH}/.venv/libero:$PYTHONPATH
export ROBOT_PLATFORM=${ROBOT_PLATFORM:-"LIBERO"}
export LIBERO_TYPE=standard

CONFIG_NAME=${1:-"libero_t6_ppo_openpi_pi05_cpg_null_w2.75"}
LOG_DIR="${REPO_PATH}/logs/$(date +'%Y%m%d-%H:%M:%S')-${CONFIG_NAME}"
MEGA_LOG_FILE="${LOG_DIR}/run_embodiment.log"
mkdir -p "${LOG_DIR}"
CMD="python ${SRC_FILE} --config-path ${EMBODIED_PATH}/config/ --config-name ${CONFIG_NAME} runner.logger.log_path=${LOG_DIR} ${@:2}"
echo "${CMD}" > "${MEGA_LOG_FILE}"
echo "Log: ${MEGA_LOG_FILE}"
$NUMA_PREFIX ${CMD} 2>&1 | tee -a "${MEGA_LOG_FILE}"
