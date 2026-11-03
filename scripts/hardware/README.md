# ICON xArm hardware data collection for pi0.5

Real-robot counterpart of the continual-learning experiments: collect
demonstrations on the xArm, train pi0.5 on a pretrain split, then weighted-TACO
finetune on a held-out split.

**Training runs on the GPU box. Everything else runs on the lab robot PC**, which has
the arm, the cameras and an RTX 4090 — so collection *and* policy serving/deployment
are both local to it.

| | machine | venv | scripts |
|---|---|---|---|
| collect | robot PC | **ROS** | `record_node_openpi.py`, `collect.sh`, `view_rollout.py`, `push_raw_to_hub.py` |
| replay (`--execute`) | robot PC | **ROS** | `replay_actions.py` |
| replay (dry run) | either | **openpi** | `replay_actions.py` |
| convert | GPU box | **openpi** | `convert_hw_to_lerobot.py`, `inspect_dataset.py` |
| train | GPU box | **openpi** | `train_hardware_single.py`, `scripts/compute_norm_stats.py`, the TACO drivers |
| serve | robot PC | **openpi** | `serve_hardware_single.py` |
| deploy | robot PC | **ROS** + `openpi-client` | `deploy_node.py` |
| push/pull checkpoints | GPU box / robot PC | **openpi** | `push_checkpoint_to_hub.py`, `pull_checkpoint_from_hub.py` |
| archive rollouts | robot PC | either | `push_rollouts_to_hub.py` |

### The two venvs (their names are confusingly similar — check which you are in)

| | path | python | how to enter | has |
|---|---|---|---|---|
| **ROS** | `~/venvs/pi05_taco` | 3.10, `--system-site-packages` | `source ~/venvs/pi05_taco/bin/activate` | `rclpy`, `cv_bridge`, `xarm_msgs`, `numpy<2`, `opencv-python`, `scipy`, `huggingface_hub`, `openpi-client` |
| **openpi** | `pi05_taco/.venv` | 3.11, uv-managed | `uv run <cmd>` from `pi05_taco/` | `jax`, `torch`, `lerobot`, `openpi` |

Rules of thumb: anything that talks to ROS 2 or the arm runs in the **ROS** venv with
`python <script>`; anything that touches jax/openpi/lerobot runs in the **openpi** venv
via `uv run`. Never `pip install` jax or openpi into the ROS venv, and never let numpy
reach 2.x there — `cv_bridge`'s compiled extension is built against the 1.x C-API and
segfaults otherwise.

`uv run` picks `pi05_taco/.venv` automatically, so it does not need activating. If a
ROS venv is active in the same shell, `uv` prints a `VIRTUAL_ENV does not match` warning
and ignores it — harmless, but it means `uv run` never accidentally uses the ROS venv.

Training needs the GPU box because even a single-task finetune was run with
`--fsdp-devices 2` at batch 32; full-param pi0.5 with AdamW wants ~37 GB, against the
4090's ~17.6 GB usable.

**Inference does not.** Serving needs only ~6.5 GB (params, no optimizer state, no
backward activations), so once a checkpoint is trained you pull it down and run it
entirely on the robot PC: the policy server and the ROS client are two terminals on
that one machine, `--host localhost`. No remote GPU, no port forwarding, and no cloud
round-trip inside the control loop.

The Co-Diff venv is not used anywhere in this pipeline.

---

## 0. One-time setup on the robot PC

The workspace itself comes from [`ICON_Arm/BOOTSTRAP.md`](https://github.com/labicon/ICON_Arm)
(ROS 2 Humble, `xarm_ros2`, RealSense, SpaceMouse). On top of that:

On this robot PC `~/.bashrc` already sources `/opt/ros/humble/setup.bash` and
`~/xArm_ws_humble/install/local_setup.bash`, so a new terminal is ready and you only
need the venv. If you are on a machine where it is not set up:

```bash
source /opt/ros/humble/setup.bash
source ~/xArm_ws_humble/install/setup.bash
```

> **Never source `~/xArm_ws`.** It is an older workspace whose `xarm_msgs` is built for
> **python3.8**, while this venv is python3.10, so every `xarm_msgs` type fails with
> `Could not import 'rosidl_typesupport_c' for package 'xarm_msgs'`. ROS overlays are
> additive and cannot be un-sourced — once a shell has it, sourcing the humble workspace
> on top does **not** fix it, because the python3.8 copy still wins. Open a fresh
> terminal instead. `collect.sh` pre-flights this and will tell you.

Then, one-time:

```bash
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


Then bring up the arm and both cameras. **This four-process set is for collection**
(steps 2–4); deploy in step 6 uses only the first two — see the warning there.

```bash
ros2 launch icon_arm xarm.launch.py
ros2 launch icon_arm camera.launch.py select_cameras:=top,wrist
ros2 run spacenav spacenav_node
ros2 run icon_arm xarm_teleop_node
```

Press `h` **in the `xarm_teleop_node` terminal** when ready to start collecting. That
terminal must have keyboard focus: the node reads stdin directly, so `h` typed anywhere
else is ignored and the SpaceMouse will appear dead — teleop starts with motion disabled
and `h` is what enables it (moves to the teleop pose and switches to mode 1).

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

ROS venv (`record_node_openpi.py` needs `rclpy`/`cv_bridge`/`xarm_msgs`):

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
in batches rather than at the end — this is how the data gets to the GPU box for
conversion and training, and doubles as the off-machine backup, so the two machines
never need direct network access to each other:

ROS venv (the raw data is on the robot PC; `huggingface_hub` is installed there):

```bash
source ~/venvs/pi05_taco/bin/activate
huggingface-cli login                 # once, with YOUR write token
python scripts/hardware/push_raw_to_hub.py --expect-user aayushis196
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
the GPU box. ROS venv (only needs numpy + opencv, both already there):

```bash
source ~/venvs/pi05_taco/bin/activate
python scripts/hardware/view_rollout.py $ICON_RAW_ROOT/pretrain/push_bin_left/rollout_000 --out ~/Videos/rollout_000.mp4
```

Write the mp4 somewhere under `$HOME`, not `/tmp`: VLC here is a snap and cannot read
the host's `/tmp`, so a file written there fails to open with a misleading MRL error.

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
# openpi venv -- no robot involved
uv run scripts/hardware/inspect_dataset.py --episode 0 --export ep0.npz
uv run scripts/hardware/replay_actions.py --episode-npz ep0.npz     # dry run

# ROS venv on the robot PC (rsync ep0.npz over first if it was made elsewhere),
# arm powered and e-stop in hand:
source ~/venvs/pi05_taco/bin/activate
python scripts/hardware/replay_actions.py --episode-npz ep0.npz --execute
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

Training happens on the GPU box, but **eval is entirely local to the robot PC**. Pull the
trained checkpoint down from the Hub once, then run two processes in **two terminals on
the robot PC**: the policy server (openpi venv, uses the 4090) and the ROS 2 client node
(ROS venv, talks to the arm). They speak over a local websocket, so nothing leaves the
machine at rollout time.

```bash
# once: fetch a checkpoint trained on the GPU box (openpi venv). Names are
# <exp>/<step>, matching how push_checkpoint_to_hub.py stores them.
uv run python scripts/hardware/pull_checkpoint_from_hub.py --list
uv run python scripts/hardware/pull_checkpoint_from_hub.py icon_pretrain_3task/14999

# once: the thin client in the ROS venv -- numpy/msgpack/websockets only, no jax
# or torch, and it respects the numpy<2 cv_bridge pin.
source ~/venvs/pi05_taco/bin/activate
pip install -e packages/openpi-client
```

Use `pull_checkpoint_from_hub.py`, not the older `scripts/download_from_hf.py` — that
one defaults to the LIBERO repo and a `/data` cache path that does not exist on the
robot PC, so it needs `HF_HOME` overridden and still writes somewhere unhelpful. The
hardware puller defaults to `aayushis196/pi05-icon-arm` and `./checkpoints`, and after
downloading it checks the checkpoint has `params/` **and**
`assets/<asset_id>/norm_stats.json`, printing the matching `serve_hardware_single.py`
command. A checkpoint without those norm stats cannot be served, and you do not want to
discover that standing at the arm.

**Do the open-loop [`replay_actions.py`](replay_actions.py) gate first** (step 4), before
any policy. It proves the action space round-trips on the arm independently of whether
the policy is any good — so if the policy then misbehaves, you know it is the model and
not the executor.

Bring up **only the arm and the cameras** — two of the four launches from step 0:

```bash
ros2 launch icon_arm xarm.launch.py
ros2 launch icon_arm camera.launch.py select_cameras:=top,wrist
```

> **Do not run `spacenav_node` or `xarm_teleop_node` for deploy, and do not press `h`.**
> Those are collection-only. Teleop's go-home puts the arm in **mode 1** (servo) while
> `deploy_node.py` needs **mode 0** for `set_position`, so leaving it running makes the
> policy's commands silently do nothing — and two processes commanding one arm is unsafe
> regardless. `deploy_node.enable()` does its own `motion_enable` / `set_mode(0)` /
> `set_state(0)` / gripper enable+mode+speed, so nothing else has to run first.

```bash
# terminal A -- openpi venv. Loads norm stats from inside the checkpoint,
# so no dataset is needed here. First inference JIT-compiles (~9 s); after
# that it is ~80 ms per 10-step chunk.

# for multi-task policy
source ~/venvs/pi05_taco/bin/activate
uv run scripts/hardware/serve_hardware_single.py   --checkpoint checkpoints/hardware_wtaco_put_cake_on_cake_tray_/9999  --task put_eraser_in_mug --asset_id aayushis196/icon_arm --port 8000

# terminal B -- ROS venv, arm powered, cameras up, e-stop in hand
source ~/venvs/pi05_taco/bin/activate
python scripts/hardware/deploy_node.py --host localhost --port 8000   --task put_cake_on_cake_tray --replan-steps 5   --speed 150 --acc 1000 --max-steps 800 --view-camera camera_left --save-dir ~/icon_arm_data/policy_rollouts 

# faster deploy
python scripts/hardware/deploy_node_fast.py --host localhost --port 8000 --task put_cake_on_cake_tray --servo --policy-hz 12 --replan-steps 6 --prefetch 2 --anchor-correct 0 --max-lead 30 --max-steps 900 --view-camera camera_left --save-dir ~/icon_arm_data/policy_rollouts_object_layout/retain_seq_cake_remove_lid


# to increase the speed of policy
python scripts/hardware/deploy_node.py --host localhost --port 8000 \
  --task pick_bird_into_bin --replan-steps 5 \
  --speed 150 --acc 1000

# to increase the max policy steps for long horizon task
python scripts/hardware/deploy_node.py --host localhost --port 8000 \
  --task pick_bird_into_bin --replan-steps 5 \
  --max-steps 800

# to record third view camera for rollout videos
python scripts/hardware/deploy_node.py --host localhost --port 8000 \
  --task pick_bird_into_bin --replan-steps 5 --view-camera camera_left --save-dir ~/icon_arm_data/policy_rollout
```

Expect two things on a first run, both normal: the **first inference pauses ~9 s** while
JAX compiles (with the arm live and already confirmed), and **motion is slower than the
demos** because execution blocks on `set_position` per step — see the note below.

A checkpoint pulled with `download_from_hf.py` lands flat as
`checkpoints/<exp-name>/<step>` (as above); on the GPU box a training run writes to
`checkpoints/pi05_icon_arm_single/<exp-name>/<step>`. Point `--checkpoint` at whichever
layout you have — `serve_hardware_single.py` only requires that it contain `params/` and
`assets/<asset_id>/norm_stats.json`, and `--asset-id` must match what it was trained
with (default `icon_arm_single`) or the norm stats will not resolve.

The client grabs `camera_top` + `camera_wrist` + EE pose + gripper, sends the obs,
gets a 7-D action chunk, integrates the translation **and rotation** deltas from the
current pose, and commands `MoveCartesian` + gripper — the same executor and safety
gates (`--workspace-min/max`, `--max-step-mm`, `--max-step-rad`, typed-`yes` confirm)
as `replay_actions.py`. `--replan-steps` sets how many steps of each chunk run before
re-querying (closed-loop). The node itself needs no jax/openpi — only `openpi-client` —
so the ROS venv stays light even though the server happens to be on the same machine.

Execution commands a **blocking `set_position` per step**, which is safe but runs at
only a few Hz, well under the 10 Hz the action chunk assumes. That is fine for
bring-up — the motion is just slower than demonstrated. For smooth runtime the change
is to stream `set_servo_cartesian` instead, once you have confirmed it moves correctly.

Three things the node keeps aligned with training, because each silently corrupts the
policy otherwise: the state orientation is the real wrist rotvec **relative to home**
(`rotvec(R_home⁻¹ @ R_current)`, imported from `tasks.R_HOME_ROTVEC` so it cannot drift
from the converter — absolute rotvec is wrong, it flips sign near angle π where this
wrist parks); cameras are `camera_top`→`image`, `camera_wrist`→`wrist_image`; the gripper
is raw xarm units, absolute in the action. Rotation is **not** zeroed at inference —
`zero_rotation` is now per-task in `tasks.py`, and the policy itself decides how much to
rotate, so a task that rotates does and one that does not stays put.

> **Known bug: the ±π Euler wrap.** The node commands orientation as Euler angles via
> `Rotation.as_euler("xyz")`, which returns roll in `(−π, π]` — and this wrist parks at
> roll ≈ π. A real rotation of 1e-4 rad across that boundary flips the *representation*
> by 2π, i.e. a commanded 360° wrist spin for essentially no motion; the arm jerks and can
> fault on joint limits. Measured on a real rollout: roll went `+3.1415 → −3.1414` between
> consecutive steps. Tasks that rotate about z (`stack_the_blocks`, `move_mug_left`) trip
> it most. `deploy_node_fast.py` has the fix (`unwrap_rpy`, plus `--log-rpy` to watch for
> it); `deploy_node.py` does **not** yet.

### Viewing a rollout

`--save-dir` writes `<save-dir>/<task>/rollout_NNN/{rollout.npz,meta.json}` in the same
schema as a teleop demo, so [`view_rollout.py`](view_rollout.py) renders it unchanged and
picks up all three cameras automatically:

```bash
python scripts/hardware/view_rollout.py \
  ~/icon_arm_data/policy_rollouts/<task>/rollout_000 --out ~/Videos/rollout_000.mp4
```

It also stores `actions` (what the policy asked for) and `commanded` (the pose actually
sent), which a demo has no equivalent of — that pair is what separates "the policy chose
badly" from "the arm did not track the command" when a rollout misbehaves.

Compression takes ~15–20 s after the arm stops and prints `do NOT interrupt`. **Wait for
it.** A Ctrl-C there truncates the npz; the save is atomic so you get no file rather than
a corrupt one, but earlier interrupted runs left npz files that still load while silently
missing the cameras written last.

### Archive rollouts to the Hub

```bash
uv run huggingface-cli login          # once, with YOUR write token

# ALWAYS preview first -- the full tree is ~90 GB
uv run python scripts/hardware/push_rollouts_to_hub.py --expect-user aayushis196 --dry-run

# push one group, or one task within it
uv run python scripts/hardware/push_rollouts_to_hub.py --expect-user aayushis196 sft_blocks
uv run python scripts/hardware/push_rollouts_to_hub.py --expect-user aayushis196 \
  wtaco_seq_cake_blocks/put_cake_on_cake_tray
```

Positional arguments are substring filters on the relative path — **never run it
unfiltered**, a single 500-step 3-camera rollout is ~1.4 GB. Rollouts land in their own
repo (`aayushis196/icon_arm-rollouts`), separate from the demos (`icon_arm-raw`) and the
training set (`icon_arm`), since they are evaluation evidence rather than training data.

Every rollout is opened before upload and refused if it does not load **or** if its npz is
missing cameras that `meta.json` says should be there — the second case is the dangerous
one, because a truncated rollout still loads and you would not notice the missing views
until much later. Re-runs are idempotent: anything already in the repo is skipped. This
script needs only numpy + huggingface_hub, so either venv works.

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
