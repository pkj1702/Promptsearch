# ICON xArm hardware — agent notes

Orientation file for anyone (human or agent) picking up this pipeline. Facts and
gotchas that are NOT obvious from the code. Read alongside `README.md` (the how-to);
this file is the why and the current state. Keep it updated when these change.

## What this is

Real-robot pi0.5 continual-learning experiments on a UFACTORY xArm 7: collect
teleop demos → convert to LeRobot → finetune pi0.5 → serve → run on the arm.
The upstream ROS 2 workspace is `labicon/ICON_Arm` (branch
`feature/camera_recording_initialization`); this `scripts/hardware/` tree is the
openpi-side pipeline that consumes/produces for it. Co-Diff is unrelated — do not
pull anything from it.

## Machines and environments (three, never mixed)

- **Robot PC**: ROS 2 Humble. Collection venv is **`~/venvs/pi05_taco`** (py3.10,
  `--system-site-packages`; numpy MUST stay <2 or cv_bridge segfaults). Runs
  `record_node_openpi.py`, `replay_actions.py --execute`, `view_rollout.py`,
  `push_raw_to_hub.py`, `deploy_node.py` (deploy also needs
  `pip install -e packages/openpi-client`, but NOT jax/openpi).
  Note the near-collision: `~/venvs/pi05_taco` is the **ROS** venv, while
  `pi05_taco/.venv` (entered via `uv run`) is the **openpi** one. Easy to conflate.
- **GPU box**: `openpi/.venv` (py3.11, uv). Conversion and training. Training needs it —
  even a single-task finetune ran `--fsdp-devices 2` at batch 32, and full-param pi0.5
  with AdamW wants ~37 GB.
- **Serving runs on the robot PC**, not the GPU box: it has an RTX 4090 (~17.6 GiB usable
  to JAX) and inference peaks at ~6.4 GiB — no optimizer state, no backward activations.
  So server and deploy node are two terminals on the robot PC with `--host localhost`;
  no port forwarding, and no cloud round-trip inside the control loop. Checkpoints get
  there via `download_from_hf.py` (needs `HF_HOME=~/hf-cache` — its `/data` default does
  not exist on the robot PC).

## Data locations (not in git)

- Raw rollouts: `/data/aayushi/hardware/raw/<split>/<task>/rollout_NNN/{rollout.npz,meta.json}`
- LeRobot dataset: `HF_LEROBOT_HOME=/data/aayushi/hardware/lerobot`, repo_id
  **`aayushis196/icon_arm`**. It is LOCAL ONLY — not on the HF Hub, so anything that
  resolves it must run with `HF_HUB_OFFLINE=1` or it 404s. The driver
  `train_hardware_single.py` sets both env vars itself; `scripts/train.py` and
  `scripts/compute_norm_stats.py` need them exported.
- Discarded data: `/data/aayushi/hardware/discarded/` (recoverable, not deleted).

## Current state (update me)

- One task collected: **`pick_bird_into_bin`**, split `pretrain`, instruction
  "pick up the red bird and place it in the black bin".
- **rollout_000 was discarded** (trailing idle frames after task completion — would
  teach the policy to stop). Dataset is now **50 episodes / 15,689 frames** at 10 fps.
- The other tasks in `tasks.py` are still PLACEHOLDERS inferred from a photo — not
  yet collected. Edit `tasks.py` before collecting them; instructions are the split
  key and immutable once collection starts.

## The four gotchas that silently corrupt results

1. **Zeroed rotation (`--zero-rotation`).** This task never rotates the wrist, so the
   rotation-delta action dims are ~0 with ~1e-5 spread. Quantile norm divides by that
   and amplifies ~1° IK/euler-wrap jitter into normalized targets of ~2500, blowing
   the loss up to 50–150 (verified on rollout_002 and rollout_008). The dataset was
   re-converted with `--zero-rotation`, which zeros state rotvec + action rotation
   deltas → they normalize to a constant → loss drops below 1. **Consequence for
   deployment**: the state rotvec MUST be sent as zero at inference (its norm-stat
   span is zero; a real rotvec explodes the input). `deploy_node.py` does this.
   Leave `--zero-rotation` OFF for any future task that genuinely rotates.

2. **Norm-stats path: write ≠ read by default.** openpi LOADS norm stats from
   `assets_dirs/<asset_id>` but `scripts/compute_norm_stats.py` WRITES to
   `assets_dirs/<repo_id>`. If a config sets `asset_id != repo_id`, stats are written
   where training never looks and it silently trains UNNORMALIZED (loss ~50+, param
   barely moves). Fixed in config.py by NOT overriding asset_id on the icon configs
   (so asset_id defaults to repo_id). The single-task driver sidesteps it differently:
   its `norm_stats` mode writes directly to the asset_id path it later reads.

3. **Config copy drift.** `tasks.py` is the source of truth for instructions. config.py
   duplicates them in `ICON_ARM_{PRETRAIN,FINETUNE}_INSTRUCTIONS` (so the robot PC can
   import tasks.py without openpi). A stale copy made `task_names_keep` match 0
   episodes once. After editing tasks.py, regenerate:
   `python scripts/hardware/tasks.py --split pretrain --instructions-only`.

4. **Loss is a weak signal here.** Flow-matching loss plateaus early, and with rotation
   zeroed three action dims are constant → the absolute number is low and
   uninformative. Judge checkpoints by ARM eval / open-loop replay, not the curve.

## State / action space (arm-native units, no scaling)

- state (7): `[x, y, z (mm), rotvec (rad, ZEROED), gripper (raw ~0..850)]`
- action (7): `[dx, dy, dz (mm), d-rotvec (rad, ZEROED), gripper at t+1 (absolute)]`
- Rotation deltas are world-frame: `R_cmd = dR @ R_cur`. Executor integrates
  translation from the current pose, holds orientation fixed, commands
  `MoveCartesian` on `/xarm/set_position`.
- Units stay raw because pi0.5 quantile-normalizes per dim (absorbs any uniform
  scale). Cameras: `camera_top`→`image`→`base_0_rgb`, `camera_wrist`→`wrist_image`→
  `left_wrist_0_rgb`; 640×480 → 224 via `resize_with_pad`. Recorded at 20 Hz,
  subsampled to 10 Hz (action_horizon=10 ⇒ 1 s chunk).

## openpi-side code (in git)

- `src/openpi/policies/icon_arm_policy.py` — IconArm in/out transforms.
- `src/openpi/training/config.py` — `LeRobotIconArmDataConfig`,
  `pi05_icon_arm_pretrain`, `pi05_icon_arm_taco` (both `wandb_enabled=False`).
- `scripts/hardware/train_hardware_single.py` — single-task driver (overrides the
  pretrain config in-script; owns its train loop to emit `hparams.json` +
  `train_metrics.jsonl`). Flags: `--lr` (flat), `--batch-size`, `--num-train-steps`,
  `--ema-decay` (default 0.999), `--fsdp-devices`, `--pretrained-path`,
  `--save-interval`/`--keep-period` (default keeps every ckpt), `--overwrite`/`--resume`.

## Recommended finetune settings (50 demos, single task)

lr 2.5e-5 (flat), batch 32 (16 if VRAM-tight), ~5–10k steps, ema 0.999. Save every
1k, keep all, eval several checkpoints on the arm, pick best by success rate. More
demos beats more steps/higher LR if it underfits generalization.

## Known upstream `icon_arm` mismatches (not fixed here)

- `record_node.py` `ALL_CAMERA_INTRINSICS` holds 1280×720 values while cameras stream
  640×480 — wrong for the 3D/calibration path (pi0.5 uses RGB only, so irrelevant here).
- `test_node_openpi.py` subscribes to `camera_left`+`camera_wrist` and runs
  `pi05_droid`; this dataset is `camera_top`+`camera_wrist`. Not reusable to serve our
  policy — `deploy_node.py` is the correct client.
- The two upstream executors are joint-space (`MoveJoint`); our actions are EE-pose
  deltas (`MoveCartesian`). Use `replay_actions.py` / `deploy_node.py`.
 
## Deploy bring-up status

- **`deploy_node.py` has driven the arm.** Closed-loop policy execution works:
  `serve_hardware_single.py` on the robot PC's 4090 + `deploy_node.py --host localhost`,
  with the `icon_single_bird_iter10k/9999` checkpoint on `pick_bird_into_bin`. The
  server/client split, the zeroed state rotvec, the camera mapping and the gripper
  units are all confirmed against real hardware, not just in principle.
- **Do not run `xarm_teleop_node` or `spacenav_node` during deploy.** They are
  collection-only, and teleop sets **mode 1** (servo) while `deploy_node.py` needs
  **mode 0** for `set_position` — the same silent mode mismatch that made teleop look
  dead earlier. `deploy_node.enable()` does the full motion_enable / mode / state /
  gripper sequence itself, so only `xarm.launch.py` + `camera.launch.py` are needed.
- **The open-loop `replay_actions.py --execute` gate passed on the arm.** The action
  space round-trips on real hardware, so a misbehaving policy is the model, not the
  executor. Its dry run also reported integration error ~2e-7 mm / 1.5e-7 rad.
- **Still open: execution is a blocking `set_position` per step** — safe but only a few
  Hz, well under the 10 Hz the chunk assumes. Fine for bring-up (motion is just slower
  than demonstrated); for smooth runtime switch to `set_servo_cartesian` streaming, once
  you have confirmed it moves correctly.
- **Watch the first inference: ~9 s of JIT compile**, then ~80 ms per 10-step chunk.
  Warm the server with one throwaway `infer` before the arm is live, or the first
  control step stalls ~9 s with the robot powered.