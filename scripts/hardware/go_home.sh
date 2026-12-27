#!/usr/bin/env bash
# Send the xArm to its home pose and open the gripper -- a reset between policy rollouts.
#
# Mirrors icon_arm's XArmSdkHelper.go_home() (the pose xarm_teleop_node moves to at
# startup), but as plain service calls, so nothing stays running afterwards and the arm
# is left in mode 0 -- the mode deploy_node.py needs.
#
# Needs only `ros2 launch icon_arm xarm.launch.py profile:=bird`. Do NOT run this while
# deploy_node.py or xarm_teleop_node is commanding the arm.
#
# Usage:
#   bash scripts/hardware/go_home.sh            # home + open gripper
#   bash scripts/hardware/go_home.sh --no-gripper
#   bash scripts/hardware/go_home.sh --clear-error   # clear a controller fault first
set -uo pipefail

# Home joints in radians: (0, -35, 0, 0, 0, 35, 0) deg. Keep in sync with _HOME in
# icon_arm/hardware_profiles.py.
HOME_JOINTS="[0.0, -0.610865, 0.0, 0.0, 0.0, 0.610865, 0.0]"
JOINT_SPEED=0.2   # rad/s, same as XArmSdkHelper.move_joint
JOINT_ACC=5.0
GRIPPER_OPEN=800.0

OPEN_GRIPPER=true
CLEAR_ERROR=false
for ARG in "$@"; do
    case "$ARG" in
        --no-gripper) OPEN_GRIPPER=false ;;
        --clear-error) CLEAR_ERROR=true ;;
        *) echo "unknown argument: $ARG (use --no-gripper, --clear-error)" >&2; exit 2 ;;
    esac
done

if ! command -v ros2 >/dev/null; then
    echo "ros2 not found -- source /opt/ros/humble/setup.bash and the xArm workspace first" >&2
    exit 1
fi
if ! ros2 service list 2>/dev/null | grep -qx "/xarm/set_servo_angle"; then
    echo "/xarm/set_servo_angle not available -- is 'ros2 launch icon_arm xarm.launch.py profile:=bird' running?" >&2
    exit 1
fi

# call <service> <type> <request>: fail loudly unless the driver answers ret=0.
call() {
    local out
    out=$(ros2 service call "$1" "$2" "$3" 2>&1)
    if ! grep -q "ret=0" <<<"$out"; then
        echo "FAILED: $1 $3" >&2
        echo "$out" >&2
        exit 1
    fi
    echo "ok  $1"
}

# A controller fault (e.g. C35 safety boundary, C31 collision) leaves the arm in state 4,
# where every motion returns ret=-9. Refuse to move until the operator has looked at it;
# --clear-error clears it here once they have.
ERR=$(timeout 5 ros2 topic echo --once /xarm/robot_states --field err 2>/dev/null | grep -m1 -E "^[0-9]+$" || true)
if [[ -n "$ERR" && "$ERR" != "0" ]]; then
    if $CLEAR_ERROR; then
        echo "clearing controller error C$ERR ..."
        call /xarm/clean_error xarm_msgs/srv/Call "{}"
    else
        echo "ARM FAULT: controller error C$ERR -- the arm will not move until it is cleared." >&2
        echo "Check what caused it, then re-run with --clear-error." >&2
        exit 1
    fi
fi

call /xarm/motion_enable xarm_msgs/srv/SetInt16ById "{id: 8, data: 1}"
call /xarm/set_mode      xarm_msgs/srv/SetInt16     "{data: 0}"   # position mode
call /xarm/set_state     xarm_msgs/srv/SetInt16     "{data: 0}"

echo "moving to home ..."
call /xarm/set_servo_angle xarm_msgs/srv/MoveJoint \
    "{angles: $HOME_JOINTS, speed: $JOINT_SPEED, acc: $JOINT_ACC, mvtime: 0.0, wait: true}"

if $OPEN_GRIPPER; then
    call /xarm/set_gripper_enable   xarm_msgs/srv/SetInt16    "{data: 1}"
    call /xarm/set_gripper_mode     xarm_msgs/srv/SetInt16    "{data: 0}"
    call /xarm/set_gripper_speed    xarm_msgs/srv/SetFloat32  "{data: 2000.0}"
    call /xarm/set_gripper_position xarm_msgs/srv/GripperMove "{pos: $GRIPPER_OPEN, wait: true}"
fi

echo "at home."
