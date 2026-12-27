#! /bin/bash

export EMBODIED_PATH="$( cd "$(dirname "${BASH_SOURCE[0]}" )" && pwd )"
export REPO_PATH=$(dirname $(dirname "$EMBODIED_PATH"))
export SRC_FILE="${EMBODIED_PATH}/train_embodied_agent.py"

# Load personal env vars (e.g. WANDB_API_KEY) from /data/kyungjoon/.env if present.
# This overrides the shared ~/.netrc wandb credentials, so logs go to your own account.
ENV_FILE="$(dirname "$REPO_PATH")/.env"
if [ -f "$ENV_FILE" ]; then
    echo "Loading env vars from $ENV_FILE"
    set -a
    . "$ENV_FILE"
    set +a
fi

# Redirect Ray + general temp files to /data (the root fs `/` only has a few GB
# free, which makes Ray's object-store spilling fail and stalls rollouts at 0%).
# /data has plenty of space. Override RAY_TMP_DIR / TMPDIR_BASE to relocate.
RAY_TMP_DIR=${RAY_TMP_DIR:-"/data/kyungjoon/ray_tmp"}
TMPDIR_BASE=${TMPDIR_BASE:-"/data/kyungjoon/tmp"}
mkdir -p "$RAY_TMP_DIR" "$TMPDIR_BASE"
export TMPDIR="$TMPDIR_BASE"
export TMP="$TMPDIR_BASE"
export TEMP="$TMPDIR_BASE"

# Ray's raylet opens a large number of file descriptors; the default soft limit
# (often 1024) makes it crash with "Too many open files" (EMFILE) during worker
# registration. Raise the soft limit to the hard limit before starting Ray.
HARD_NOFILE=$(ulimit -Hn)
if [ "$HARD_NOFILE" != "unlimited" ]; then
    ulimit -Sn "$HARD_NOFILE" 2>/dev/null || ulimit -Sn 65535 2>/dev/null || true
else
    ulimit -Sn 1048576 2>/dev/null || true
fi
echo "Open files soft limit: $(ulimit -Sn)"

# Ensure a Ray head exists with its temp dir on /data before the Python entry
# script attaches via ray.init(address="auto"). Skip if a cluster is already up
# (e.g. multi-node setups that start Ray manually).
if ! ray status >/dev/null 2>&1; then
    # Clean up any orphaned Ray processes left over from crashed/Ctrl-C'd runs
    # (these can hold fds/ports and prevent a clean restart).
    ray stop --force >/dev/null 2>&1 || true
    echo "Starting Ray head with --temp-dir=$RAY_TMP_DIR"
    ray start --head --temp-dir="$RAY_TMP_DIR" --disable-usage-stats
fi

export MUJOCO_GL=${MUJOCO_GL:-"egl"}
export PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-"egl"}
export ROBOTWIN_PATH=${ROBOTWIN_PATH:-"/path/to/RoboTwin"}
export PYTHONPATH=${REPO_PATH}:${ROBOTWIN_PATH}:$PYTHONPATH

# Base path to the BEHAVIOR dataset, which is the BEHAVIOR-1k repo's dataset folder
# Only required when running the behavior experiment.
export OMNIGIBSON_NO_OMNI_LOGS=${OMNIGIBSON_NO_OMNI_LOGS:-1}
export OMNIGIBSON_DEBUG=${OMNIGIBSON_DEBUG:-0}
export OMNIGIBSON_DATA_PATH=$OMNIGIBSON_DATA_PATH
export OMNIGIBSON_DATASET_PATH=${OMNIGIBSON_DATASET_PATH:-$OMNIGIBSON_DATA_PATH/behavior-1k-assets/}
export OMNIGIBSON_KEY_PATH=${OMNIGIBSON_KEY_PATH:-$OMNIGIBSON_DATA_PATH/omnigibson.key}
export OMNIGIBSON_ASSET_PATH=${OMNIGIBSON_ASSET_PATH:-$OMNIGIBSON_DATA_PATH/omnigibson-robot-assets/}
export OMNIGIBSON_HEADLESS=${OMNIGIBSON_HEADLESS:-1}
# Base path to Isaac Sim, only required when running the behavior experiment.
export ISAAC_PATH=${ISAAC_PATH:-/path/to/isaac-sim}
export EXP_PATH=${EXP_PATH:-$ISAAC_PATH/apps}
export CARB_APP_PATH=${CARB_APP_PATH:-$ISAAC_PATH/kit}

if [ -z "$1" ]; then
    CONFIG_NAME=${CONFIG_NAME:-"maniskill_ppo_openvlaoft"}
else
    CONFIG_NAME=$1
fi

# NOTE: Set the active robot platform (required for correct action dimension and normalization), supported platforms are LIBERO, ALOHA, BRIDGE, default is LIBERO
ROBOT_PLATFORM=${2:-${ROBOT_PLATFORM:-"LIBERO"}}

export ROBOT_PLATFORM

# Libero variant: standard, pro, plus
export LIBERO_TYPE=${LIBERO_TYPE:-"standard"}
if [ "$LIBERO_TYPE" == "pro" ]; then
    export LIBERO_PERTURBATION="all"  # all,swap,object,lan
    echo "Evaluation Mode: LIBERO-PRO | Perturbation: $LIBERO_PERTURBATION"
elif [ "$LIBERO_TYPE" == "plus" ]; then
    export LIBERO_SUFFIX="all"
    echo "Evaluation Mode: LIBERO-PLUS | Suffix: $LIBERO_SUFFIX"
else
    echo "Evaluation Mode: Standard LIBERO"
fi

echo "Using ROBOT_PLATFORM=$ROBOT_PLATFORM"

echo "Using Python at $(which python)"
LOG_DIR="${REPO_PATH}/logs/$(date +'%Y%m%d-%H:%M:%S')-${CONFIG_NAME}" #/$(date +'%Y%m%d-%H:%M:%S')"
MEGA_LOG_FILE="${LOG_DIR}/run_embodiment.log"
mkdir -p "${LOG_DIR}"
CMD="python ${SRC_FILE} --config-path ${EMBODIED_PATH}/config/ --config-name ${CONFIG_NAME} runner.logger.log_path=${LOG_DIR}"
echo ${CMD} > ${MEGA_LOG_FILE}
${CMD} 2>&1 | tee -a ${MEGA_LOG_FILE}
