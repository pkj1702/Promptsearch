# ICON xArm hardware data collection for pi0.5

Real-robot counterpart of the continual-learning experiments: collect
demonstrations on the xArm, train pi0.5 on a pretrain split, then weighted-TACO
finetune on a held-out split.

Work splits across two machines and three environments:

| | machine | env | scripts |
|---|---|---|---|
| collect | lab robot PC (ROS 2 Humble) | `~/venvs/icon_collect` (py3.10) | `record_node_openpi.py`, `collect.sh`, `replay_actions.py`, `view_rollout.py`, `push_raw_to_hub.py` |
| convert | GPU box | `openpi/.venv` (py3.11, uv) | `convert_hw_to_lerobot.py`, `inspect_dataset.py` |
| train | GPU box | `openpi/.venv` | `train_hardware_single.py`, `scripts/compute_norm_stats.py`, the TACO drivers |
| serve | either GPU box | `openpi/.venv` | `serve_hardware_single.py` |
| deploy | robot PC | ROS 2 overlay + `openpi-client` | `deploy_node.py` |

The Co-Diff venv is not used anywhere in this pipeline.

---

## 0. One-time setup on the robot PC

The workspace itself comes from [`ICON_Arm/BOOTSTRAP.md`](https://github.com/labicon/ICON_Arm)
(ROS 2 Humble, `xarm_ros2`, RealSense, SpaceMouse). On top of that:

```bash
source /opt/ros/humble/setup.bash
source ~/xArm_ws/install/setup.bash

# needed once per machine if venv creation fails with "ensurepip is not available"
sudo apt install python3.10-venv

# --system-site-packages so rclpy / cv_bridge / xarm_msgs from the overlay are visible
python3.10 -m venv --system-site-packages ~/venvs/pi05_taco
source ~/venvs/pi05_taco/bin/activate

# numpy MUST stay <2 -- cv_bridge's compiled cv_bridge_boost extension is built
# against numpy 1.x's C-API; numpy 2.x in this --system-site-packages venv shadows
# the system's numpy 1.26 and crashes cv_bridge with "AttributeError: _ARRAY_API
# not found" (segfaults record_node_openpi.py mid-episode). scipy is only needed
# by replay_actions.py.
pip install "numpy<2" opencv-python scipy huggingface_hub   # huggingface_hub is only needed by push_raw_to_hub.py
```

Copy this directory to the robot PC (it has no openpi dependency):


Then bring up the arm and both cameras:

```bash
ros2 launch icon_arm xarm.launch.py
ros2 launch icon_arm camera.launch.py select_cameras:=top,wrist
ros2 run spacenav spacenav_node
ros2 run icon_arm xarm_teleop_node
```
press 'h' in xarm_teleop_mode terminal when ready to start collecting data.

## 1. Define the tasks

**Edit [`tasks.py`](tasks.py) before collecting anything.** The instructions currently
in it are placeholders inferred from a workspace photo.

The `instruction` string is the split key: it is the pi0.5 prompt, the LeRobot `task`
field, and what `task_names_keep` filters on at train time. Once collection starts,
changing one silently splits a task in two. After editing, sync the copies in
`src/openpi/training/config.py`:

```bash
python scripts/hardware/tasks.py --split pretrain --instructions-only
python scripts/hardware/tasks.py --split finetune --instructions-only
```

## 2. Collect

```bash
source ~/venvs/pi05_taco/bin/activate
export ICON_RAW_ROOT=~/icon_arm_data/raw
export ICON_OPERATOR=aayushi          # recorded into each meta.json

./collect.sh pretrain                 # all 6 pretrain tasks, 50 demos each
./collect.sh finetune                 # 2 finetune tasks, 50 each
./collect.sh pretrain push_bin_left   # or one task at a time
```

Per episode: Enter to start, teleoperate, **Ctrl-C to stop**, then `y`/`n` to keep or
discard. Ids auto-increment and the recorder counts what is already on disk, so
Ctrl-C out of a session and re-run to resume.

Episodes are auto-rejected if shorter than `--min-frames` (default 20) or if the
gripper service was unavailable for more than 5% of frames — in that case the gripper
column would be a held constant, which trains a policy that never opens its hand.

Output layout:

```
$ICON_RAW_ROOT/<split>/<task>/rollout_000/rollout.npz    # state, joint_angles, timestamps_ns, camera_top, camera_wrist
                                          meta.json      # instruction, split, cameras, rate, operator, units
```

Everything is stored **raw, in arm-native units** (xyz mm, rpy rad, gripper ~-10..850,
640×480 RGB at 20 Hz). Every representation decision happens at conversion time, so
the raw data stays re-interpretable if a choice turns out wrong.

At 400 demos × ~30 s × 2 cameras this is roughly 60–90 GB. Push to Hugging Face Hub
in batches rather than at the end — this replaces rsyncing directly to the GPU box,
so the two machines don't need direct network access to each other, only both
needing HF access:

```bash
uv run huggingface-cli login          # once, with YOUR write token
python push_raw_to_hub.py --expect-user aayushis196
```

Raw recordings land in their own dataset repo (`aayushis196/icon_arm-raw`), separate
from the converted `aayushis196/icon_arm` dataset below. Safe to re-run after every
session: already-uploaded rollouts are skipped, so only new ones transfer.
`--dry-run` first to preview without uploading.

## 3. Convert

On the GPU box, pull the raw recordings back down from the Hub, then convert:

```bash
uv run huggingface-cli download aayushis196/icon_arm-raw --repo-type dataset --local-dir /data/aayushi/hardware/raw

export HF_LEROBOT_HOME=/data/aayushi/hardware/lerobot   # own root; do NOT reuse the libero40/libero90 roots
uv run scripts/hardware/convert_hw_to_lerobot.py --raw-root /data/aayushi/hardware/raw
```

Both splits land in **one** LeRobot dataset (`aayushis196/icon_arm`), separated at train
time by `task_names_keep`. That is deliberate: a TACO drift penalty between the
pretrain and finetune policies is only meaningful if both operate in the same
normalized action space, which means one shared set of norm stats.

| | layout |
|---|---|
| `state` (7,) | `x, y, z` (mm), rotvec (rad), gripper (raw) |
| `actions` (7,) | `dx, dy, dz` (mm), d-rotvec (rad), gripper at `t+1` (**absolute**) |
| `image` | `camera_top` → `base_0_rgb`, 224×224 |
| `wrist_image` | `camera_wrist` → `left_wrist_0_rgb`, 224×224 |
| fps | 10 (subsampled from 20), so `action_horizon=10` is a 1.0 s chunk |

Notes on the choices:

- **Units stay arm-native.** pi0.5 normalizes per dimension with quantiles, which
  absorbs any uniform scale, so converting mm→m would change nothing downstream.
- **Rotations are rotvec, deltas are composed as `R[t+1] @ R[t].T`** (world frame:
  apply as `R_cmd = dR @ R_cur`). Subtracting Euler angles would inject a ~2π jump at
  the wrap; quantile norm handles that badly, since a few outliers widen q01/q99 and
  squash every real action toward zero.
- **Images are pre-resized with openpi's own `resize_with_pad`**, so 640×480 becomes
  224×168 centered in a 224×224 frame with black bars. That makes the `ResizeImages`
  model transform a no-op, so training and inference cannot drift apart.
- The conventions are written to `icon_arm_meta.json` inside the dataset so the
  serving node can assert on them instead of assuming.

## 4. Gate before the long run

On the robot PC, right after recording, a quick side-by-side render of the raw
rollout catches a miscropped/occluded camera or a bad reset before the trip to
the GPU box:

```bash
python scripts/hardware/view_rollout.py $ICON_RAW_ROOT/pretrain/push_bin_left/rollout_000 --out /tmp/rollout_000.mp4
```

Takes a `rollout_NNN/` dir (or its `rollout.npz` directly), stacks `camera_top` +
`camera_wrist` side by side, and burns in an elapsed-time + frame-index overlay —
`--cameras` picks a subset (e.g. `--cameras camera_top` for one view), `--fps`
overrides the output rate (default: the rollout's own `record_hz`). Pure
numpy/opencv, no display required, so it works headless over SSH.

Then, on the GPU box, after conversion:

```bash
uv run scripts/hardware/inspect_dataset.py --episode 0 --out /tmp/ep0.mp4
```

Re-integrates the actions and checks they reproduce the state trajectory (must close
to ~0), and renders the two views side by side. A rotation error here means the delta
was composed in the wrong frame — invisible in the loss curve, fatal on hardware.

Then, before collecting the remaining ~397 demos, do the three throwaway-demo gate:

**1. Record 3 demos → convert → render** → confirm frames, prompt and motion line up.

**2. Replay a converted episode's actions on the arm, open loop, with no policy.**
This is the one test that proves the action space round-trips. Two stages:

```bash
# on the GPU box -- no robot involved
uv run scripts/hardware/inspect_dataset.py --episode 0 --export ep0.npz
uv run scripts/hardware/replay_actions.py --episode-npz ep0.npz     # dry run

# rsync ep0.npz to the robot PC, then, arm powered and e-stop in hand:
python replay_actions.py --episode-npz ep0.npz --execute
```

The dry run integrates the actions and checks they reproduce the recorded
trajectory, bounds-checks every waypoint against `--workspace-min/--workspace-max`,
and rejects per-step motions above `--max-step-mm` / `--max-step-rad`. It exits
non-zero and refuses to go further if any of that fails, so the `--execute` stage
only ever sees a trajectory that already passed. `rclpy` is imported lazily, so
the dry run works anywhere.

With `--execute` the arm first moves to the episode's start pose, then follows the
waypoints via `MoveCartesian` on `/xarm/set_position` — both moves gated behind a
typed `yes`. Note the start pose may be far from where the arm currently is.
Afterwards it reports tracking error vs commanded; large error there is a
controller issue (speed/acc/reachability), not an action-space issue — the action
space is what the dry-run check validates.

**3. Overfit a single episode to ~0 loss.**

## 5. Train

```bash
uv run scripts/compute_norm_stats.py --config-name pi05_icon_arm_pretrain
uv run scripts/train.py pi05_icon_arm_pretrain --exp-name=icon_pretrain
```

Norm stats are computed once over the pretrain split and shared with the finetune
phase through `asset_id="icon_arm"`.

`pi05_icon_arm_taco` is the finetune-phase config (held-out tasks, lower LR); point
the weighted-TACO driver at it and at the pretrain checkpoint, the same way
`scripts/train_pi05_weighted_taco_libero90mix.py` does for LIBERO.

### Single-task smoke test

`train_hardware_single.py` finetunes one task from `pi05_base` without waiting for
the full pretrain set, and writes `hparams.json` + `train_metrics.jsonl` per run:

```bash
# norm stats for the one task, then train
uv run scripts/hardware/train_hardware_single.py --mode norm_stats --task pick_bird_into_bin
uv run scripts/hardware/train_hardware_single.py --mode train --task pick_bird_into_bin \
  --exp-name icon_single_bird --num-train-steps 5000 --lr 2.5e-5 --batch-size 32
```

Flags: `--lr` (flat), `--batch-size`, `--num-train-steps`, `--ema-decay` (default
0.999), `--fsdp-devices`, `--pretrained-path` (finetune from a checkpoint instead
of base), `--save-interval` / `--keep-period` (default keeps every checkpoint for
eval), `--overwrite` / `--resume`. It defaults `HF_LEROBOT_HOME=/data/aayushi/hardware/lerobot`.

Judge by arm eval, not the loss curve: flow-matching loss plateaus early and, with
rotation zeroed, three action dims are constant, so the absolute number is low and
uninformative. Save every 1k, eval several checkpoints, keep the best by success.

## 6. Test on hardware

Two processes: a policy server on a GPU box (this one or the robot PC's GPU) and a
ROS 2 client node on the robot PC. The client's `--host` points at whichever GPU
runs the server, so the model can live on either machine.

```bash
# GPU box (either one): serve the checkpoint. Loads norm stats from inside the
# checkpoint, so no dataset is needed here.
uv run scripts/hardware/serve_hardware_single.py \
  --checkpoint checkpoints/pi05_icon_arm_single/icon_single_bird/5000 \
  --task pick_bird_into_bin --port 8000

# robot PC (ROS 2 overlay + `pip install -e packages/openpi-client`), arm powered,
# cameras up, e-stop in hand:
python scripts/hardware/deploy_node.py --host <gpu-host> --port 8000 \
  --task pick_bird_into_bin --replan-steps 5
```

The client grabs `camera_top` + `camera_wrist` + EE pose + gripper, sends the obs,
gets a 7-D action chunk, integrates the translation deltas from the current pose,
holds the wrist orientation fixed, and commands `MoveCartesian` + gripper — the
same executor and safety gates (`--workspace-min/max`, `--max-step-mm`,
typed-`yes` confirm) as `replay_actions.py`. `--replan-steps` sets how many steps
of each chunk run before re-querying (closed-loop). It does NOT need jax/openpi on
the robot PC — inference is remote.

Three things the node keeps aligned with training, because each silently corrupts
the policy otherwise: the state rotvec is sent as **zero** (training zeroed it, so
its norm-stat span is zero and a real rotvec would explode the input); cameras are
`camera_top`→`image`, `camera_wrist`→`wrist_image`; the gripper is raw xarm units,
absolute in the action.

## Known issues in the upstream `icon_arm` package

Not fixed here, since this pipeline does not depend on them:

- `record_node.py`'s `ALL_CAMERA_INTRINSICS` holds 1280×720 values (`cx≈644, cy≈368`)
  while the cameras stream 640×480. Anything using `camera_transforms` or the 3D path
  on the `feature/camera_recording_initialization` branch is working from wrong
  intrinsics. pi0.5 uses RGB only, so this recorder does not load calibration at all.
- `projects/foundation_models/test_node_openpi.py` subscribes to `camera_left` +
  `camera_wrist`, while this dataset is `camera_top` + `camera_wrist`. It cannot be
  reused as-is to serve a policy trained on this data — the eval node needs its own
  topic list.
- `openpi_executor.py` and `delta_openpi_executor.py` are both **joint-space**
  (`MoveJoint` on `/xarm/set_servo_angle`, 8-D actions), and carry debugging kludges
  for the pi05_droid joint convention (`delta_joints[5] = -delta_joints[5]`,
  `actions = actions[:5]`). Neither can execute this dataset's EE-pose actions;
  `replay_actions.py` uses `MoveCartesian` on `/xarm/set_position` instead, matching
  `xarm_sdk_helper.move_eef_pose`. A live serving executor will need the same.
