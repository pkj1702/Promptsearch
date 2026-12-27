# Promptsearch

Search for the **instruction wording** that makes a fine-tuned vision-language-action (VLA) policy do a task it was not trained on.

A policy fine-tuned on a small dataset with one instruction ("put white mug on left plate") tends to repeat that task whatever it
is told. Contrastive prompt guidance (CPG) pushes it toward a new instruction ("put white mug on right plate"), but the result
depends strongly on the exact words. Here a language model proposes wordings, the policy is rolled out with each of them, and the
measured success rates drive the next proposals. The policy weights are never changed.

This branch contains two experiments that share the same search:

1. [Simulation](#simulation-experiments): five LIBERO-based tasks with π₀.₅ and GR00T N1.5
2. [Real robot](#real-robot-experiments): three tasks on a UFACTORY xArm 7 with π₀.₅

Data collection, the robot PC software and on-robot PPO live in the
[`hardware`](https://github.com/pkj1702/Promptsearch/tree/hardware) branch.

## How the search works

1. **Axes:** the language model proposes 4 axes of wording variation for this pair of instructions.
2. **Design:** it writes 2 prompts per axis, each changing that axis only. All of them are rolled out.
3. **Exploit:** it sees every prompt tried so far with its success rate and proposes the next few. They are rolled out, and this
   repeats until the prompt budget is spent.

The terms used below:

- **Base instruction:** the plain wording of the new task. It is always measured first.
- **Negative instruction:** the instruction the checkpoint was trained on. It is also the negative prompt of CPG.
- **Exploit rounds:** a system prompt asks the model to balance small edits of good prompts with new kinds of phrasing. It sets no quota for either.
- **Filters:** a proposal is dropped if it has more than 12 words, contains a negation, uses a word that appears only in the negative instruction, or repeats an earlier prompt.

The language model sees text only: the task, its own axes, and the success rates.

**CPG.** At every denoising step the policy predicts a velocity under both instructions, and the two are combined:

```
v = v_neg + w · (v_pos − v_neg)        w = 1 is ordinary inference
```

## Repository layout

| Path | Contents |
|---|---|
| [`examples/libero/prompt_search/`](examples/libero/prompt_search) | Search code ([`prompt_search.py`](examples/libero/prompt_search/prompt_search.py)) and simulation configs |
| [`examples/libero/t1_milk_oj/`](examples/libero) … `t6_mug/` | Simulation tasks: scenes, objects, initial states, demonstration scripts |
| [`examples/xarm/`](examples/xarm) | Real-robot search, its configs, and the files it adds to RLinf |
| [`src/openpi/`](src/openpi), [`scripts/`](scripts) | openpi with CPG inference and visual-encoder regularization for training |

The code is based on [openpi](https://github.com/Physical-Intelligence/openpi). Its original README is [`README_openpi.md`](README_openpi.md).

## Setup

```bash
git clone --recurse-submodules -b main https://github.com/pkj1702/Promptsearch.git
cd Promptsearch
GIT_LFS_SKIP_SMUDGE=1 uv sync
GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .
echo 'OPENAI_API_KEY=<your key>' > .env      # ignored by git
```

The configs use `gpt-6-sol`. To use another model or an OpenAI-compatible server, change `vlm.model` and `vlm.api_base`.

---

## Simulation experiments

### Tasks

Each checkpoint is trained on one instruction and searched for another one in the same scene.

| Task | Trained instruction | Base instruction of the search | Scene |
|---|---|---|---|
| T1 | put orange juice in basket | put milk in basket | Two cartons of the same shape, a basket |
| T2 | put green mug on plate | put red mug on plate | Three mugs of the same shape, a plate |
| T3 | stack white bowl on gray bowl | stack gray bowl on white bowl | Two bowls of the same shape |
| T5 | open lower microwave | open upper microwave | Two identical microwaves, stacked |
| T6 | put white mug on left plate | put white mug on right plate | A mug, two plates, a standing book |

There is one config per task and policy in [`examples/libero/prompt_search/configs/`](examples/libero/prompt_search/configs):

| Config | Training step | CPG scale w | Config | Training step | CPG scale w |
|---|---|---|---|---|---|
| `t1_milk_in_basket_pi05` | 5000 | 1.5 | `t1_milk_in_basket_groot` | 2500 | 2.5 |
| `t2_red_mug_pi05` | 6000 | 2.0 | `t2_red_mug_groot` | 8000 | 2.5 |
| `t3_gray_on_white_pi05` | 9999 | 4.0 | `t3_gray_on_white_groot` | 3000 | 3.0 |
| `t5_upper_microwave_pi05` | 6000 | 2.5 | `t5_upper_microwave_groot` | 1000 | 3.0 |
| `t6_right_plate_pi05` | 6000 | 2.25 | `t6_right_plate_groot` | 1000 | 4.5 |

**Budget:** 20 prompts per run including the base instruction (1 + 8 design + 11 exploit), 10 rollouts each, all from one fixed
initial state. A prompt that scores 55% or more but below the 70% threshold is rolled out again, and the results are pooled.

### 1. Create the simulator environment

LIBERO needs its own Python 3.8 environment:

```bash
uv venv --python 3.8 examples/libero/.venv
source examples/libero/.venv/bin/activate
uv pip sync examples/libero/requirements.txt third_party/libero/requirements.txt \
    --extra-index-url https://download.pytorch.org/whl/cu113 --index-strategy=unsafe-best-match
uv pip install -e packages/openpi-client -e third_party/libero
PYTHONPATH=$PWD/third_party/libero python -c "import libero.libero"   # asks once for a dataset folder; answer N
deactivate
```

### 2. Get a policy checkpoint

The simulation checkpoints are not included. To train one for π₀.₅, collect scripted demonstrations, convert them, and train:

```bash
# demonstrations (T3 as the example)
cd examples/libero
MUJOCO_GL=egl PYTHONPATH=$PWD/../../third_party/libero .venv/bin/python t3_bowl_stack/collect_demos.py --num-demos 100
cd ../..

# LeRobot dataset; --repo-id must match data.repo_id of the training config
uv run examples/libero/convert_single_task_hdf5_to_lerobot.py \
    --hdf5-path examples/libero/t3_bowl_stack/demos/T3_stack_white_bowl_on_gray_bowl_demo.hdf5 \
    --repo-id kyungjoon/libero_t3_white_bowl_on_gray

# training
uv run scripts/compute_norm_stats.py --config-name pi05_libero_t3_white_bowl_on_gray_delock
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 uv run scripts/train.py pi05_libero_t3_white_bowl_on_gray_delock --exp-name t3_lambda0.1
```

| Task | Training config ([`src/openpi/training/configs/`](src/openpi/training/configs)) | Demonstration script |
|---|---|---|
| T1 | `pi05_libero_t1_orange_juice_shared_delock` | `t1_milk_oj/collect_demos.py` |
| T2 | `pi05_libero_t2zw_green_mug_delock` | `t2_mug/collect_demos.py` with `--bddl t2_mug_zones/bddl/LIVING_ROOM_SCENE_T2ZW_put_green_mug_on_plate.bddl --custom-objects t2_mug_zones/t2zw_objects.py` |
| T3 | `pi05_libero_t3_white_bowl_on_gray_delock` | `t3_bowl_stack/collect_demos.py` |
| T5 | `pi05_libero_t5_lower_microwave_delock` | None: the demonstrations came from the DeLock authors and are not redistributed here |
| T6 | `pi05_libero_1mug2plates_black_book_wrist` | `t6_mug/collect_demos.py` |

Training follows DeLock: LoRA fine-tuning of π₀.₅ with an L2 penalty (`visual_drift_reg`, λ) that keeps the visual encoder close to
its pretrained weights.

### 3. Run a search

Start the policy server with the checkpoint named in the config (`server.policy_config`, `server.policy_dir`):

```bash
# terminal 1: policy server
CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_MEM_FRACTION=0.5 uv run scripts/serve_policy.py --port 8000 policy:checkpoint \
    --policy.config pi05_libero_t3_white_bowl_on_gray_delock \
    --policy.dir checkpoints/pi05_libero_t3_white_bowl_on_gray_delock/t3_lambda0.1/9999

# terminal 2: search
uv run python examples/libero/prompt_search/prompt_search.py \
    --config examples/libero/prompt_search/configs/t3_gray_on_white_pi05.yaml \
    --run-dir data/libero/prompt_search/t3_gray_on_white_pi05_run1
```

The search sends the instruction, the negative instruction and w with every request, so one server works for every prompt.
Running the same command again resumes an interrupted search. Results are written to the run directory:

| File | Contents |
|---|---|
| `state.json` | Axes, design prompts, every prompt with its success rate, and a summary with the best prompt |
| `vlm/*.json` | Raw answers of the language model |
| `logs/*.log` | Rollout logs, one per prompt |

**Without CPG:** set `eval.guidance_scale: 1.0`.

### GR00T N1.5

The `*_groot` configs roll out with an Isaac-GR00T N1.5 checkout instead of openpi. That checkout must provide two things that
stock Isaac-GR00T does not, and **they are not part of this repository**:

- an inference service that supports CPG (it receives the negative instruction and w with each request)
- `examples/Libero/eval/run_custom_task_eval.py`, with the same options as [`main_single_task.py`](examples/libero/main_single_task.py)

```bash
# terminal 1, in the Isaac-GR00T checkout
python scripts/inference_service.py --server --model-path <merged checkpoint> --embodiment-tag new_embodiment \
    --data-config examples.Libero.custom_data_config:LiberoDataConfig --port 5555

# terminal 2, in this repository
export GROOT_ROOT=<Isaac-GR00T checkout>
uv run python examples/libero/prompt_search/prompt_search.py \
    --config examples/libero/prompt_search/configs/t3_gray_on_white_groot.yaml \
    --run-dir data/libero/prompt_search/t3_gray_on_white_groot_run1
```

The GR00T client also needs `pyzmq` and `msgpack` in the simulator environment.

---

## Real-robot experiments

The policy runs on a GPU server through RLinf (`VLA_RL/` in the `hardware` branch), and the robot PC drives the arm. An operator resets
the scene and judges every episode.

> **Safety:** the commands below move a real robot. Clear the area around the arm and keep the emergency stop in hand.

### Tasks

| Config ([`examples/xarm/configs/`](examples/xarm/configs)) | Trained instruction | Base instruction of the search | Step | w | Checkpoint |
|---|---|---|---|---|---|
| `red_bird_in_bowl` | put red bird in black basket | put red bird in gray bowl | 3000 | 3.0 | [bird-in-basket](https://huggingface.co/pkj1702/pi05-icon-arm-bird-in-basket-delock) |
| `eggplant_on_plate` | put green bell pepper on plate | put eggplant on plate | 5000 | 1.25 | [green-bell-pepper-on-plate](https://huggingface.co/pkj1702/pi05-icon-arm-green-bell-pepper-on-plate-delock) |
| `right_cup_to_box` | put left cup to box | put right cup to box | 3000 | 2.0 | [left-cup-to-box-v2](https://huggingface.co/pkj1702/pi05-icon-arm-left-cup-to-box-v2-delock) |

Each checkpoint was trained on 50 teleoperated demonstrations with the matching `pi05_icon_arm_*` training config.

### What differs from simulation

| | Simulation | Real robot |
|---|---|---|
| Prompts per run, base included | 20 (1 + 8 design + 11 exploit) | 13 (1 + 8 design + 4 exploit) |
| Exploit round | 4 prompts | 2 prompts |
| Episodes per prompt | 10 | 5, and 5 more if at least 3 succeed |
| Success | Simulator state | Operator |
| Exploration named in the exploit system prompt | New verb frames and clause structures | New ways of referring to the objects, such as an alternative name |

The axis and design requests are the same in both.

### 1. Prepare the GPU server

Set up `VLA_RL` from the `hardware` branch, then add the files that let the search change the prompt without reloading the policy:

```bash
git clone -b hardware https://github.com/pkj1702/Promptsearch.git ../Promptsearch-hardware
export RLINF_ROOT=$(realpath ../Promptsearch-hardware/VLA_RL)    # install its environment as described in its README

patch -p1 -d $RLINF_ROOT < examples/xarm/rlinf/prompt_file.patch
cp examples/xarm/rlinf/*.py examples/xarm/rlinf/*.sh $RLINF_ROOT/examples/embodiment/
```

### 2. Prepare a checkpoint

The published checkpoints are JAX LoRA checkpoints. RLinf needs them merged and converted to PyTorch. First do the one-time
`transformers_replace` step from the PyTorch section of [`README_openpi.md`](README_openpi.md). Then, for the bird checkpoint:

```bash
NAME=pi05_icon_arm_bird_in_basket_delock; STEP=3000; DATA=icon_arm_bird_in_basket
SRC=checkpoints/hf/$NAME/lambda0.1/$STEP; OUT=checkpoints/torch/${NAME}_l0.1_$STEP

uv run huggingface-cli download pkj1702/pi05-icon-arm-bird-in-basket-delock \
    --include "lambda0.1/$STEP/*" --local-dir checkpoints/hf/$NAME
uv run scripts/merge_lora_checkpoint.py --checkpoint-dir $SRC --config-name $NAME --output-dir ${SRC}_merged
JAX_PLATFORMS=cpu uv run examples/convert_jax_model_to_pytorch.py --checkpoint_dir ${SRC}_merged \
    --config_name pi05_libero --output_path $OUT

cp -r $SRC/assets $OUT/                    # normalization statistics
ln -sfn assets/kyungjoon $OUT/kyungjoon    # RLinf reads <checkpoint>/kyungjoon/$DATA/norm_stats.json
export TORCH_ROOT=$PWD/checkpoints/torch
```

`pi05_libero` is the same architecture without LoRA. For the other two tasks, replace the names:

| Task | `NAME` | `STEP` |
|---|---|---|
| `eggplant_on_plate` | `pi05_icon_arm_green_bell_pepper_on_plate_delock` | 5000 |
| `right_cup_to_box` | `pi05_icon_arm_left_cup_to_box_v2_delock` | 3000 |

### 3. Start the robot

On the robot PC, start the arm, the cameras, the robot env server and the SSH tunnel as described in
[section 2-2 of the `hardware` README](https://github.com/pkj1702/Promptsearch/tree/hardware#2-2-robot-pc). The search expects the tunnel
on port 18765 of the GPU server (`server.robot_port` in the config changes it).

### 4. Run a search

On the GPU server, from the root of this repository, with `RLINF_ROOT` and `TORCH_ROOT` set:

```bash
uv run python examples/xarm/prompt_search_xarm.py \
    --config examples/xarm/configs/red_bird_in_bowl.yaml --gpu 0 --run 1
```

| Option | Meaning |
|---|---|
| `--run N` | Run number. Results go to `data/xarm/prompt_search/<config>_s<step>_w<w>_runN` |
| `--step`, `--w` | Override the checkpoint step and the CPG scale of the config |
| `--gpu` | GPU for the policy |

The policy is loaded once and stays loaded between prompts. For every episode, the operator works in the robot env server's terminal:

1. Arrange the objects and press `Enter`.
2. Press `s` for success or `f` for failure.

Episodes that end in a robot fault are not counted and are repeated. `Ctrl-C` stops the search, and the same command resumes it with
all finished episodes kept. The run directory holds `state.json`, `episodes.jsonl` (one line per episode), `vlm/` and `logs/`.

### 5. Evaluate one prompt by hand

```bash
cd $RLINF_ROOT
CUDA_VISIBLE_DEVICES=0 bash examples/embodiment/search_icon_arm_bird_basket.sh 10 3000 "put red bird in gray bowl" 3.0
#                                                                  episodes ┘    └ step    prompt                  └ w (omit: no CPG)
```

The other launchers are `search_icon_arm_green_bell_pepper_plate.sh` and `search_icon_arm_left_cup_box.sh`. `DRY_RUN=1` prints the
command without running it.

---

## Credits

- [openpi](https://github.com/Physical-Intelligence/openpi) (Physical Intelligence): π₀.₅ model and training code
- DeLock ([arXiv:2604.23121](https://arxiv.org/abs/2604.23121)): contrastive prompt guidance and the visual-encoder regularization
- [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO): simulator; the mug, bowl and microwave models here are modified LIBERO assets
- [RLinf](https://github.com/RLinf/RLinf): base of `VLA_RL`, used for the real-robot rollouts

License: [Apache 2.0](LICENSE). Gemma weights and code: [LICENSE_GEMMA.txt](LICENSE_GEMMA.txt).
