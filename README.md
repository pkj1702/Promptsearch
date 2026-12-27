# Promptsearch

Train and evaluate the π₀.₅ VLA on a real robot (UFACTORY xArm 7), and extend it to **new tasks by changing only the prompt**.
A policy is trained on demonstrations of one task, then given a prompt it was never trained on. Contrastive prompt
guidance (CPG) and on-robot PPO are used to make it perform the new task.

This document covers two things:

1. [Collecting demonstrations](#1-collecting-demonstrations): teleoperate with a SpaceMouse and build a dataset
2. [VLA_RL](#2-vla_rl-real-robot-evaluation-and-ppo): evaluate a policy running on a GPU server on the real robot, and train it with PPO

## Layout

| Path | Contents | Runs on |
|---|---|---|
| [`scripts/hardware/`](scripts/hardware) | Data collection, conversion, robot env server, deployment | Robot PC |
| [`scripts/hardware/tasks.py`](scripts/hardware/tasks.py) | Task names and prompts | Robot PC, conversion machine |
| [`VLA_RL/`](VLA_RL) | Evaluation and PPO code, based on RLinf | GPU server |
| [`src/openpi/`](src/openpi) | π₀.₅ model and training code, based on openpi | GPU server, robot PC |

More detail: [full hardware guide](scripts/hardware/README.md) · [hardware notes](scripts/hardware/HARDWARE_NOTES.md) ·
[openpi / TACO README](README_openpi.md)

```bash
git clone -b hardware https://github.com/pkj1702/Promptsearch.git
```

### Python environments

| Environment | How to enter | Used for |
|---|---|---|
| ROS venv | `source ~/venvs/pi05_taco/bin/activate` | Every script that talks to the robot |
| openpi venv | `uv run ...` from the repository root | Data conversion, upload, training |
| VLA_RL venv | Activated by the launch scripts (`VLA_RL/.venv`) | Evaluation and PPO on the GPU server |

To create the ROS venv for the first time, see [section 0 of the hardware guide](scripts/hardware/README.md#0-one-time-setup-on-the-robot-pc).

> **Safety:** the commands below move a real robot. Clear the area around the arm and keep the emergency stop in hand.

---

## 1. Collecting demonstrations

### How it works

An operator drives the arm with a SpaceMouse while the recorder saves two cameras and the robot state together at 20 Hz.

```
SpaceMouse ─ spacenav_node ─ xarm_teleop_node ─→ xArm 7
                                                   │ robot state
camera_top, camera_wrist ──────────────────────────┤
                                                   ▼
                          record_node_openpi.py → rollout_XXX/{rollout.npz, meta.json}
                                                   │ convert_hw_to_lerobot.py
                                                   ▼
                                    LeRobot dataset (10 Hz, 224x224) → Hugging Face
```

- **Raw data is stored unprocessed:** positions in mm, rotations in rad, images at 640x480.
- **Conversion produces the training format:** subsampled to 10 Hz, images resized to 224x224.
  - state (7-D): xyz (mm), rotation vector relative to the home pose, gripper
  - action (7-D): xyz delta, rotation delta, gripper target (absolute)
- **The prompt identifies the task.** The sentence in `tasks.py` is written into the data as is, so do not change it once collection has started.

### 1-1. Register the task

Add one line to `TASKS` in [`tasks.py`](scripts/hardware/tasks.py). Skip this if the task already exists.

```python
Task("put_left_cup_to_box", "put left cup to box", KYUNGJOON, 50),
#     task name              prompt                split      number of episodes
```

List the registered tasks:

```bash
python scripts/hardware/tasks.py --split kyungjoon
```

### 1-2. Start the nodes on the robot PC

Run each command in its own terminal.

```bash
# Terminal 1: robot arm
ros2 launch icon_arm xarm.launch.py profile:=bird

# Terminal 2: cameras
ros2 launch icon_arm camera.launch.py profile:=bird select_cameras:=top,wrist

# Terminal 3: SpaceMouse
ros2 run spacenav spacenav_node

# Terminal 4: teleoperation (the arm moves to its home pose on startup)
ICON_ARM_PROFILE=bird ros2 run icon_arm xarm_teleop_node
```

**Press `h` in terminal 4** to start teleoperation. The arm moves to the start pose and the gripper opens.
The key does nothing if it is typed in another terminal or with a non-English input method active.

| SpaceMouse control (`bird` profile) | Action |
|---|---|
| Move the puck | Translate |
| Hold the left button and move the puck | Rotate |
| Right button | Open / close the gripper |
| Hold both buttons for 0.3 s or longer | Return to the start pose |

### 1-3. Record

```bash
# Terminal 5
cd scripts/hardware
source ~/venvs/pi05_taco/bin/activate
./collect.sh kyungjoon put_left_cup_to_box
```

Repeat for each episode:

1. Arrange the objects and press `Enter` to start recording.
2. Perform the task with the SpaceMouse.
3. Press `Ctrl-C` to stop recording.
4. Press `y` (or `Enter`) to keep the episode, or `n` to discard it. `q` quits and **discards the episode you just recorded**.

Episodes are saved to `~/icon_arm_data/raw/kyungjoon/<task>/rollout_XXX/`.

**To resume after stopping early,** give the remaining number of episodes explicitly. Re-running `collect.sh` continues the
numbering but asks for the full count (50) again.

```bash
python record_node_openpi.py --task put_left_cup_to_box --num-episodes 20
```

**To record the same task again under different conditions,** use a separate folder. Otherwise the new episodes are added
after the existing ones.

```bash
ICON_RAW_ROOT=~/icon_arm_data/raw_wide_init ICON_NOTE="wide initial position range" \
  ./collect.sh kyungjoon put_apple_on_plate
```

### 1-4. Convert and upload

The conversion script puts **every task** under `--raw-root` into one dataset. To convert a single task, pass a temporary
folder that links only to that task.

```bash
# from the repository root
export TASK=put_left_cup_to_box
export HF_USER=<your Hugging Face account>
export HF_LEROBOT_HOME=~/icon_arm_data/lerobot_kyungjoon

RAW_ONE=$(mktemp -d) && mkdir -p $RAW_ONE/kyungjoon
ln -s ~/icon_arm_data/raw/kyungjoon/$TASK $RAW_ONE/kyungjoon/$TASK

# convert
uv run scripts/hardware/convert_hw_to_lerobot.py --raw-root $RAW_ONE --repo-name $HF_USER/$TASK

# upload: check the account and episode count with --dry-run first (private by default, add --public to publish)
uv run scripts/hardware/push_dataset_to_hub.py --expect-user $HF_USER --repo-name $HF_USER/$TASK --dry-run
uv run scripts/hardware/push_dataset_to_hub.py --expect-user $HF_USER --repo-name $HF_USER/$TASK
```

- If you recorded the data again, give `--repo-name` a new name such as `..._v2` to keep it apart from the earlier dataset.
- On a shared PC, someone else's Hugging Face login may be cached. `--expect-user` stops the upload if the account does not match.

---

## 2. VLA_RL: real-robot evaluation and PPO

### How it works

The policy runs on the GPU server and the robot is driven by the robot PC. An SSH tunnel connects the two.

```
        GPU server (VLA_RL)                               Robot PC
┌──────────────────────────────┐             ┌────────────────────────────────┐
│ π₀.₅ policy (+ CPG)          │  5 actions  │ rl_env_server.py               │
│ IconArmEnv                   │ ──────────→ │  · drives the arm within       │
│ PPO actor / value head       │ ←────────── │    safety limits               │
│                              │ observation,│  · reads cameras and state     │
│                              │ reward      │  · operator judges with s / f  │
└──────────────────────────────┘             └────────────────────────────────┘
        127.0.0.1:18765  ←── reverse SSH tunnel ──→  127.0.0.1:8765
```

1. The operator arranges the objects and presses `Enter` to start an episode.
2. The robot PC sends two camera images and the robot state.
3. The policy predicts 10 steps, executes the first 5 (0.5 s), then observes again.
4. The operator ends the episode with success (`s`, reward 1) or failure (`f`, reward 0). After 320 steps (32 s) the server asks for the verdict.
5. The arm returns home and waits for the next episode.

**All safety limits live on the robot PC** (workspace bounds, minimum height, maximum motion per step) and cannot be changed
from the GPU server. If the connection drops, the arm finishes the motion in progress and stops.

#### CPG (contrastive prompt guidance)

CPG reduces the policy's tendency to fall back to the instruction it was trained on. At every denoising step the velocity is
computed under two prompts and combined:

```
v = v_neg + w · (v_pos − v_neg)
```

- **positive**: the instruction you want now, e.g. `put right cup to box`
- **negative**: the instruction the checkpoint was **trained** on, e.g. `put left cup to box`
- **w**: guidance strength. `1.0` is the same as no CPG. The configs in this project use 1.5 and 3.0.

#### PPO

The policy is updated from real-robot episodes collected with CPG on. Main settings in the provided configs:

| Setting | Value |
|---|---|
| One iteration | 64 real-robot episodes (roughly an hour) |
| Trained parameters | Action expert and value head (the VLM is frozen) |
| Gradient | Through both the positive and the negative branch |
| Reward | 1 for success, 0 for failure, judged by the operator |
| Update | 4 update epochs, lr 5e-6, value lr 1e-4, γ 0.99, GAE λ 0.95 |
| Checkpoints | Saved every iteration |

Evaluation samples without exploration noise. PPO data collection samples with it.

### 2-1. Prepare a checkpoint

`VLA_RL` reads checkpoints that have been **LoRA-merged and converted to PyTorch**. The folder should look like this:

```
<checkpoint>/
├── *.safetensors
├── assets/<dataset owner>/<dataset name>/norm_stats.json
└── <dataset owner> -> assets/<dataset owner>      # symlink
```

The evaluation script looks for checkpoints under `~/openpi/checkpoints/torch/`. Use
[`examples/convert_jax_model_to_pytorch.py`](examples/convert_jax_model_to_pytorch.py) for the JAX to PyTorch conversion.
The LoRA merge script is not included in this repository.

### 2-2. Robot PC

The setup is the same for evaluation and PPO. **Stop teleoperation, `spacenav_node`, `deploy_node*.py` and `go_home.sh` first.**

```bash
# Terminal 1: robot arm
ros2 launch icon_arm xarm.launch.py profile:=bird

# Terminal 2: cameras
ros2 launch icon_arm camera.launch.py profile:=bird select_cameras:=top,wrist

# Terminal 3: robot env server (from the repository root)
source ~/venvs/pi05_taco/bin/activate
python scripts/hardware/rl_env_server.py --port 8765 \
    --log-dir ~/icon_arm_data/rl_runs/right_cup_box_eval

# Terminal 4: SSH tunnel (keep it running; no output means it is working)
ssh -N -o PubkeyAuthentication=no -o PreferredAuthentications=password,keyboard-interactive \
    -o ServerAliveInterval=30 -o ExitOnForwardFailure=yes \
    -R 127.0.0.1:18765:127.0.0.1:8765 <user>@<gpu-server>
```

- `episodes.jsonl` in `--log-dir` is appended to, so use a new folder name for each evaluation.
- Add `--save-dir <folder>` to also save observations and actions.
- Run with `--check-obs 5` to check the cameras and state without moving the arm.
- The tunnel options are for a server with password login. If you log in with a key, drop the `PubkeyAuthentication` and `PreferredAuthentications` options.

### 2-3. GPU server: evaluation

Run from the `VLA_RL` folder. This example evaluates a checkpoint trained on the left cup with the prompt `put right cup to box`.

```bash
CUDA_VISIBLE_DEVICES=<one GPU> \
CKPT=~/openpi/checkpoints/torch/<checkpoint folder> \
LOG_DIR=$PWD/logs/$(date +%Y%m%d-%H%M%S)-right_cup_box_eval \
bash examples/embodiment/eval_icon_arm_green_bell_pepper_plate.sh 10 \
    "env.eval.task_description=put right cup to box" \
    runner.logger.experiment_name=icon_arm_right_cup_box_eval
```

`10` is the number of episodes. The script defaults to the bell pepper task, but works for other tasks by overriding the
checkpoint and prompt as above. CPG is off by default. To turn it on, add ` \` to the end of the last line and continue with:

```bash
    actor.model.openpi.cpg_enable=True \
    "actor.model.openpi.cpg_negative_prompt=put left cup to box" \
    actor.model.openpi.cpg_guidance_scale=1.5
```

- **Preview:** put `DRY_RUN=1` in front to print the command that would run, without moving the robot.
- **Results:** the `EVAL_METRICS` line in the log, `$LOG_DIR/eval_result.json`, and `episodes.jsonl` on the robot PC.

### 2-4. GPU server: PPO training

| Config (`VLA_RL/examples/embodiment/config/`) | Trained task → new task | w | GPUs |
|---|---|---|---|
| `icon_arm_bird_bowl_ppo_openpi_pi05_cpg_neg_w3.0` | bird in basket → bird in bowl | 3.0 | 2 |
| `icon_arm_orange_plate_ppo_openpi_pi05_wide_cpg_neg_w1.5` | apple on plate → orange on plate | 1.5 | 1 |

```bash
CUDA_VISIBLE_DEVICES=<GPU> bash examples/embodiment/run_icon_arm_bird_bowl_ppo.sh \
    icon_arm_orange_plate_ppo_openpi_pi05_wide_cpg_neg_w1.5
```

Before running, set these values in the config for your environment:

- `actor.model.model_path`: the checkpoint folder (in the bird config, also `rollout.model.model_path`)
- `actor.model.openpi_data.repo_id`: the dataset name whose folder holds `norm_stats.json`
- `runner.checkpoint_dir`: where to save checkpoints

Resume training:

```bash
CUDA_VISIBLE_DEVICES=<GPU> bash examples/embodiment/run_icon_arm_bird_bowl_ppo.sh <config name> \
    runner.resume_dir=<checkpoint_dir>/checkpoints/global_step_N
```

Evaluate a trained checkpoint, with the prompt and CPG settings of its training config:

```bash
CONFIG=<config name> CUDA_VISIBLE_DEVICES=<GPU> bash examples/embodiment/eval_icon_arm_bird_bowl.sh 10 \
    <checkpoint_dir>/checkpoints/global_step_N
```

### 2-5. Running episodes (robot PC, terminal 3)

| Key | Action |
|---|---|
| `Enter` or `Space` | Objects are in place, start the episode |
| `s` | Success |
| `f` | Failure |
| `Ctrl-C` | Stop the server (the arm holds its last position) |

---

## Troubleshooting

| Symptom | What to check |
|---|---|
| `connect, errno=111`, `Tcp control connection failed` | The control box may still be booting. Retry after about a minute. If it persists, check for errors in xArm Studio (`http://<robot IP>:18333`). |
| The arm does not follow the SpaceMouse | Check that `xarm_teleop_node` is running and that you pressed `h` in its terminal with an English input method. |
| `xarm_msgs is unusable from this venv` | Another ROS workspace has been sourced. Open a new terminal and activate only the ROS venv. |
| SSH `Too many authentication failures` | Use the `PubkeyAuthentication=no` option from the tunnel command above. |
| The evaluation exits while waiting for a connection | The GPU server waits up to 30 minutes. Start the env server and the tunnel, then run it again. |
| A different GPU is used than the one you set | A Ray instance that is already running keeps its original GPUs. Make sure no other job is using it, run `ray stop`, and try again. |
| Errors about `norm stats` | Check that the symlink from 2-1 exists and that `repo_id` matches the actual folder name. |

## Credits

- [openpi](https://github.com/Physical-Intelligence/openpi) (Physical Intelligence): π₀.₅ model and training code
- `aayushis196/pi05_taco`: the base of this repository, including the TACO training code and the hardware collection and deployment code
- [RLinf](https://github.com/RLinf/RLinf): the RL framework `VLA_RL` is based on
- DeLock ([arXiv:2604.23121](https://arxiv.org/abs/2604.23121)): contrastive prompt guidance

See [LICENSE](LICENSE) and [VLA_RL/LICENSE](VLA_RL/LICENSE) for license terms.
