# Promptsearch

실제 로봇(UFACTORY xArm 7)에서 π₀.₅ VLA를 학습·평가하고, **프롬프트만 바꾼 새 태스크**로 확장하는 프로젝트입니다.
한 태스크의 데모로 학습한 정책에 학습하지 않은 프롬프트를 주고, contrastive prompt guidance(CPG)와
실제 로봇 PPO로 그 태스크를 수행하게 만드는 것이 목표입니다.

이 문서는 두 가지를 다룹니다.

1. [데모 수집](#1-데모-수집): SpaceMouse로 데모를 모으고 데이터셋으로 만들기
2. [VLA_RL](#2-vla_rl-실제-로봇-평가와-ppo): GPU 서버의 정책으로 실제 로봇을 평가하고 PPO로 학습하기

## 구성

| 경로 | 내용 | 실행 위치 |
|---|---|---|
| [`scripts/hardware/`](scripts/hardware) | 데모 수집, 데이터 변환, 로봇 env 서버, 배포 | 로봇 PC |
| [`scripts/hardware/tasks.py`](scripts/hardware/tasks.py) | 태스크 이름과 프롬프트 목록 | 로봇 PC, 변환하는 PC |
| [`VLA_RL/`](VLA_RL) | RLinf 기반 평가·PPO 코드 | GPU 서버 |
| [`src/openpi/`](src/openpi) | π₀.₅ 모델과 학습 코드 (openpi 기반) | GPU 서버, 로봇 PC |

더 자세한 문서: [하드웨어 전체 가이드](scripts/hardware/README.md) · [하드웨어 주의사항](scripts/hardware/HARDWARE_NOTES.md) ·
[openpi / TACO README](README_openpi.md)

```bash
git clone -b hardware https://github.com/pkj1702/Promptsearch.git
```

### Python 환경

| 환경 | 들어가는 법 | 쓰는 곳 |
|---|---|---|
| ROS venv | `source ~/venvs/pi05_taco/bin/activate` | 로봇을 다루는 모든 스크립트 |
| openpi venv | 저장소 루트에서 `uv run ...` | 데이터 변환, 업로드, 학습 |
| VLA_RL venv | 실행 스크립트가 `VLA_RL/.venv`를 자동으로 활성화 | GPU 서버의 평가·PPO |

ROS venv를 처음 만드는 방법은 [하드웨어 가이드 0절](scripts/hardware/README.md#0-one-time-setup-on-the-robot-pc)에 있습니다.

> **안전:** 아래 명령은 실제 로봇을 움직입니다. 팔 주변을 비우고 비상정지 버튼을 손에 둔 상태에서 실행하세요.

---

## 1. 데모 수집

### 동작 방식

사람이 SpaceMouse로 팔을 조종하는 동안, 레코더가 카메라 2대와 로봇 상태를 20 Hz로 함께 저장합니다.

```
SpaceMouse ─ spacenav_node ─ xarm_teleop_node ─→ xArm 7
                                                   │ 로봇 상태
camera_top, camera_wrist ──────────────────────────┤
                                                   ▼
                          record_node_openpi.py → rollout_XXX/{rollout.npz, meta.json}
                                                   │ convert_hw_to_lerobot.py
                                                   ▼
                                    LeRobot 데이터셋 (10 Hz, 224x224) → Hugging Face
```

- **원본은 가공하지 않습니다.** 위치는 mm, 회전은 rad, 이미지는 640x480 그대로 저장합니다.
- **변환할 때 학습용 형식이 됩니다.** 10 Hz로 줄이고 이미지를 224x224로 맞춥니다.
  - state (7차원): xyz(mm), 홈 자세 기준 회전벡터, 그리퍼
  - action (7차원): xyz 변화량, 회전 변화량, 그리퍼 목표값(절대값)
- **프롬프트가 태스크를 구분합니다.** `tasks.py`의 문장이 데이터에 그대로 기록되므로, 수집을 시작한 뒤에는 바꾸지 마세요.

### 1-1. 태스크 등록

[`tasks.py`](scripts/hardware/tasks.py)의 `TASKS`에 한 줄을 추가합니다. 이미 있는 태스크면 건너뜁니다.

```python
Task("put_left_cup_to_box", "put left cup to box", KYUNGJOON, 50),
#     태스크 이름             프롬프트                split      에피소드 수
```

등록된 태스크 확인:

```bash
python scripts/hardware/tasks.py --split kyungjoon
```

### 1-2. 로봇 PC에서 노드 켜기

터미널을 하나씩 열어 실행합니다.

```bash
# 터미널 1: 로봇 팔
ros2 launch icon_arm xarm.launch.py profile:=bird

# 터미널 2: 카메라
ros2 launch icon_arm camera.launch.py profile:=bird select_cameras:=top,wrist

# 터미널 3: SpaceMouse
ros2 run spacenav spacenav_node

# 터미널 4: 텔레옵 (켜면 팔이 홈 자세로 움직임)
ICON_ARM_PROFILE=bird ros2 run icon_arm xarm_teleop_node
```

**터미널 4에서 `h`를 눌러야** 텔레옵이 시작됩니다. 팔이 시작 자세로 움직이고 그리퍼가 열립니다.
다른 터미널에서 누르거나 한글 입력 상태에서 누르면 반응하지 않습니다.

| SpaceMouse 조작 (`bird` 프로필) | 동작 |
|---|---|
| 그냥 움직이기 | 이동 |
| 왼쪽 버튼을 누른 채 움직이기 | 회전 |
| 오른쪽 버튼 | 그리퍼 열기 / 닫기 |
| 두 버튼을 0.3초 이상 같이 누르기 | 시작 자세로 돌아가기 |

### 1-3. 수집

```bash
# 터미널 5
cd scripts/hardware
source ~/venvs/pi05_taco/bin/activate
./collect.sh kyungjoon put_left_cup_to_box
```

에피소드마다 다음을 반복합니다.

1. 물체를 배치하고 `Enter`로 녹화를 시작합니다.
2. SpaceMouse로 태스크를 수행합니다.
3. `Ctrl-C`로 녹화를 끝냅니다.
4. `y`(또는 `Enter`)로 저장하거나 `n`으로 버립니다. `q`는 **방금 찍은 것을 버리고** 종료합니다.

저장 위치는 `~/icon_arm_data/raw/kyungjoon/<태스크>/rollout_XXX/`입니다.

**중간에 멈췄다면** 남은 개수를 직접 지정해서 이어 갑니다. `collect.sh`를 다시 실행하면 번호는 이어지지만
처음 설정한 개수(50개)를 새로 더 받습니다.

```bash
python record_node_openpi.py --task put_left_cup_to_box --num-episodes 20
```

**같은 태스크를 다른 조건으로 다시 수집할 때는** 저장 폴더를 나눕니다. 나누지 않으면 기존 데모 뒤에 붙습니다.

```bash
ICON_RAW_ROOT=~/icon_arm_data/raw_wide_init ICON_NOTE="wide initial position range" \
  ./collect.sh kyungjoon put_apple_on_plate
```

### 1-4. 변환과 업로드

변환 스크립트는 `--raw-root` 아래의 **모든 태스크**를 한 데이터셋으로 묶습니다.
한 태스크만 넣으려면 그 태스크만 연결한 임시 폴더를 만들어 넘깁니다.

```bash
# 저장소 루트에서
export TASK=put_left_cup_to_box
export HF_USER=<Hugging Face 계정>
export HF_LEROBOT_HOME=~/icon_arm_data/lerobot_kyungjoon

RAW_ONE=$(mktemp -d) && mkdir -p $RAW_ONE/kyungjoon
ln -s ~/icon_arm_data/raw/kyungjoon/$TASK $RAW_ONE/kyungjoon/$TASK

# 변환
uv run scripts/hardware/convert_hw_to_lerobot.py --raw-root $RAW_ONE --repo-name $HF_USER/$TASK

# 업로드: 먼저 --dry-run으로 계정과 개수를 확인 (기본은 비공개, 공개하려면 --public)
uv run scripts/hardware/push_dataset_to_hub.py --expect-user $HF_USER --repo-name $HF_USER/$TASK --dry-run
uv run scripts/hardware/push_dataset_to_hub.py --expect-user $HF_USER --repo-name $HF_USER/$TASK
```

- 데이터를 다시 수집했다면 `--repo-name`에 `_v2`처럼 새 이름을 붙여 이전 데이터셋과 구분하세요.
- 공용 PC에는 다른 사람의 Hugging Face 로그인이 남아 있을 수 있습니다. `--expect-user`가 계정이 다르면 업로드를 막습니다.

---

## 2. VLA_RL: 실제 로봇 평가와 PPO

### 동작 방식

정책은 GPU 서버에서, 로봇은 로봇 PC에서 돌아갑니다. 둘은 SSH 터널로 연결됩니다.

```
        GPU 서버 (VLA_RL)                                로봇 PC
┌──────────────────────────────┐            ┌────────────────────────────────┐
│ π₀.₅ 정책 (+ CPG)            │  액션 5스텝 │ rl_env_server.py               │
│ IconArmEnv                   │ ─────────→ │  · 안전 제한을 적용해 팔 구동   │
│ PPO actor / value head       │ ←───────── │  · 카메라와 상태 읽기           │
│                              │ 관측, 보상  │  · 사람이 s / f 로 판정         │
└──────────────────────────────┘            └────────────────────────────────┘
        127.0.0.1:18765  ←── SSH 역방향 터널 ──→  127.0.0.1:8765
```

1. 사람이 물체를 배치하고 `Enter`를 누르면 에피소드가 시작됩니다.
2. 로봇 PC가 카메라 이미지 2장과 로봇 상태를 보냅니다.
3. 정책이 10스텝을 예측하고, 그중 앞 5스텝(0.5초)만 실행한 뒤 다시 관측합니다.
4. 사람이 성공(`s`, 보상 1) 또는 실패(`f`, 보상 0)를 누르면 끝납니다. 320스텝(32초)이 지나면 판정을 묻습니다.
5. 팔이 홈으로 돌아가고 다음 에피소드를 기다립니다.

작업 범위, 최소 높이, 한 스텝 최대 이동량 같은 **안전 제한은 모두 로봇 PC에 있고** GPU 서버에서 바꿀 수 없습니다.
연결이 끊기면 팔은 실행 중이던 동작까지만 하고 멈춥니다.

#### CPG (contrastive prompt guidance)

정책이 학습한 문장에 끌려가는 것을 줄이는 방법입니다. 디노이징 스텝마다 두 프롬프트로 속도를 계산해 합칩니다.

```
v = v_neg + w · (v_pos − v_neg)
```

- **positive**: 지금 시키려는 문장. 예: `put right cup to box`
- **negative**: 체크포인트가 **학습한** 문장. 예: `put left cup to box`
- **w**: 세기. `1.0`이면 CPG를 끈 것과 같고, 이 프로젝트의 설정 파일은 1.5와 3.0을 씁니다.

#### PPO

CPG를 켠 채로 모은 실제 로봇 에피소드로 정책을 업데이트합니다. 제공된 설정의 주요 값은 다음과 같습니다.

| 항목 | 값 |
|---|---|
| 1 iteration | 실제 로봇 64 에피소드 (약 1시간) |
| 학습하는 부분 | action expert와 value head (VLM은 고정) |
| 그래디언트 | positive와 negative 양쪽 모두 |
| 보상 | 성공 1, 실패 0 (사람이 판정) |
| 업데이트 | update epoch 4, lr 5e-6, value lr 1e-4, γ 0.99, GAE λ 0.95 |
| 저장 | iteration마다 체크포인트 저장 |

평가는 탐색 노이즈 없이, PPO 데이터 수집은 노이즈를 넣고 샘플링합니다.

### 2-1. 준비: 체크포인트

`VLA_RL`은 **LoRA를 병합하고 PyTorch로 변환한** 체크포인트를 읽습니다. 폴더는 이런 모양이어야 합니다.

```
<체크포인트>/
├── *.safetensors
├── assets/<데이터셋 소유자>/<데이터셋 이름>/norm_stats.json
└── <데이터셋 소유자> -> assets/<데이터셋 소유자>      # 심볼릭 링크
```

평가 스크립트는 `~/openpi/checkpoints/torch/` 아래에서 체크포인트를 찾습니다. JAX → PyTorch 변환은
[`examples/convert_jax_model_to_pytorch.py`](examples/convert_jax_model_to_pytorch.py)를 쓰며,
LoRA 병합 스크립트는 이 저장소에 들어 있지 않습니다.

### 2-2. 로봇 PC

평가와 PPO 모두 같습니다. **텔레옵, `spacenav_node`, `deploy_node*.py`, `go_home.sh`는 먼저 끄세요.**

```bash
# 터미널 1: 로봇 팔
ros2 launch icon_arm xarm.launch.py profile:=bird

# 터미널 2: 카메라
ros2 launch icon_arm camera.launch.py profile:=bird select_cameras:=top,wrist

# 터미널 3: 로봇 env 서버 (저장소 루트에서)
source ~/venvs/pi05_taco/bin/activate
python scripts/hardware/rl_env_server.py --port 8765 \
    --log-dir ~/icon_arm_data/rl_runs/right_cup_box_eval

# 터미널 4: SSH 터널 (켜 둔 채로 유지, 아무 출력이 없으면 정상)
ssh -N -o PubkeyAuthentication=no -o PreferredAuthentications=password,keyboard-interactive \
    -o ServerAliveInterval=30 -o ExitOnForwardFailure=yes \
    -R 127.0.0.1:18765:127.0.0.1:8765 <user>@<gpu-server>
```

- `--log-dir`의 `episodes.jsonl`은 이어쓰기입니다. 평가마다 새 폴더 이름을 쓰세요.
- 관측과 액션까지 저장하려면 `--save-dir <폴더>`를 추가합니다.
- 팔을 움직이지 않고 카메라와 상태만 점검하려면 `--check-obs 5`로 실행합니다.
- 터널 옵션은 비밀번호 로그인 서버 기준입니다. 키로 로그인한다면 `PubkeyAuthentication`, `PreferredAuthentications` 옵션을 빼세요.

### 2-3. GPU 서버: 평가

`VLA_RL` 폴더에서 실행합니다. 아래는 left cup으로 학습한 체크포인트를 `put right cup to box`로 평가하는 예시입니다.

```bash
CUDA_VISIBLE_DEVICES=<GPU 1개> \
CKPT=~/openpi/checkpoints/torch/<체크포인트 폴더> \
LOG_DIR=$PWD/logs/$(date +%Y%m%d-%H%M%S)-right_cup_box_eval \
bash examples/embodiment/eval_icon_arm_green_bell_pepper_plate.sh 10 \
    "env.eval.task_description=put right cup to box" \
    runner.logger.experiment_name=icon_arm_right_cup_box_eval
```

`10`은 에피소드 수입니다. 이 스크립트의 기본값은 피망 태스크지만, 체크포인트와 프롬프트를 덮어써서 다른 태스크에도 씁니다.
기본은 CPG가 꺼진 상태입니다. 켜려면 마지막 줄 끝에 ` \`를 붙이고 이어서 씁니다.

```bash
    actor.model.openpi.cpg_enable=True \
    "actor.model.openpi.cpg_negative_prompt=put left cup to box" \
    actor.model.openpi.cpg_guidance_scale=1.5
```

- **미리 확인:** 맨 앞에 `DRY_RUN=1`을 붙이면 로봇을 움직이지 않고 실행될 명령만 출력합니다.
- **결과:** 로그의 `EVAL_METRICS` 줄과 `$LOG_DIR/eval_result.json`, 로봇 PC의 `episodes.jsonl`에 남습니다.

### 2-4. GPU 서버: PPO 학습

| 설정 파일 (`VLA_RL/examples/embodiment/config/`) | 학습한 태스크 → 새 태스크 | w | GPU |
|---|---|---|---|
| `icon_arm_bird_bowl_ppo_openpi_pi05_cpg_neg_w3.0` | bird → basket에서 bird → bowl | 3.0 | 2개 |
| `icon_arm_orange_plate_ppo_openpi_pi05_wide_cpg_neg_w1.5` | apple → plate에서 orange → plate | 1.5 | 1개 |

```bash
CUDA_VISIBLE_DEVICES=<GPU> bash examples/embodiment/run_icon_arm_bird_bowl_ppo.sh \
    icon_arm_orange_plate_ppo_openpi_pi05_wide_cpg_neg_w1.5
```

실행 전에 설정 파일의 다음 값을 자기 환경에 맞게 바꾸세요.

- `actor.model.model_path`: 체크포인트 폴더 (bird 설정은 `rollout.model.model_path`도 같이)
- `actor.model.openpi_data.repo_id`: `norm_stats.json`이 있는 데이터셋 이름
- `runner.checkpoint_dir`: 체크포인트를 저장할 위치

이어서 학습:

```bash
CUDA_VISIBLE_DEVICES=<GPU> bash examples/embodiment/run_icon_arm_bird_bowl_ppo.sh <설정 이름> \
    runner.resume_dir=<checkpoint_dir>/checkpoints/global_step_N
```

학습한 체크포인트 평가 (프롬프트와 CPG는 학습 설정을 그대로 사용):

```bash
CONFIG=<설정 이름> CUDA_VISIBLE_DEVICES=<GPU> bash examples/embodiment/eval_icon_arm_bird_bowl.sh 10 \
    <checkpoint_dir>/checkpoints/global_step_N
```

### 2-5. 에피소드 진행 (로봇 PC 터미널 3)

| 키 | 동작 |
|---|---|
| `Enter` 또는 `Space` | 물체 배치를 마치고 에피소드 시작 |
| `s` | 성공 |
| `f` | 실패 |
| `Ctrl-C` | 서버 종료 (팔은 마지막 위치에서 멈춤) |

---

## 문제 해결

| 증상 | 확인할 것 |
|---|---|
| `connect, errno=111`, `Tcp control connection failed` | 컨트롤 박스가 부팅 중일 수 있습니다. 1분쯤 뒤 다시 실행하고, 계속되면 xArm Studio(`http://<로봇 IP>:18333`)에서 에러를 확인합니다. |
| SpaceMouse를 움직여도 팔이 가만히 있음 | `xarm_teleop_node`가 켜져 있는지, 그 터미널에서 영문 상태로 `h`를 눌렀는지 확인합니다. |
| `xarm_msgs is unusable from this venv` | 다른 ROS 워크스페이스가 source된 상태입니다. 새 터미널을 열고 ROS venv만 활성화합니다. |
| SSH `Too many authentication failures` | 위 터널 명령의 `PubkeyAuthentication=no` 옵션을 넣습니다. |
| 평가가 연결을 기다리다 종료됨 | GPU 서버는 30분까지 기다립니다. env 서버와 터널을 켠 뒤 다시 실행합니다. |
| 지정한 GPU가 아닌 다른 GPU를 사용함 | 이미 떠 있는 Ray는 예전 GPU를 계속 씁니다. 그 Ray를 쓰는 작업이 없는지 확인하고 `ray stop` 후 실행합니다. |
| `norm stats` 관련 오류 | 2-1의 심볼릭 링크가 있는지, `repo_id`가 실제 폴더 이름과 같은지 확인합니다. |

## 출처

- [openpi](https://github.com/Physical-Intelligence/openpi) (Physical Intelligence): π₀.₅ 모델과 학습 코드
- `aayushis196/pi05_taco`: 이 저장소의 기반. TACO 학습 코드와 하드웨어 수집·배포 코드
- [RLinf](https://github.com/RLinf/RLinf): `VLA_RL`의 기반 RL 프레임워크
- DeLock ([arXiv:2604.23121](https://arxiv.org/abs/2604.23121)): contrastive prompt guidance

라이선스는 [LICENSE](LICENSE)와 [VLA_RL/LICENSE](VLA_RL/LICENSE)를 따릅니다.
