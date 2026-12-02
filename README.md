# Microduck Tug of War: 리그 강화학습으로 주간 컵 우승

[![Hugging Face: 컵 3 우승 모델](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-microduck--tug--p10%20(%EC%BB%B5%203%20%EC%9A%B0%EC%8A%B9)-yellow)](https://huggingface.co/SSH111111/microduck-tug-p10)
[![Hugging Face: N3-400](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-microduck--tug%20(N3--400)-lightgrey)](https://huggingface.co/SSH111111/microduck-tug)

> **학습된 모델:** https://huggingface.co/SSH111111/microduck-tug-p10 (컵 3 우승, P10-1840)
> 다운로드 방법과 파일 설명은 [아래](#학습된-모델-다운로드-hugging-face)에 있습니다.

Pollen Robotics의 [Microduck Arena](https://github.com/pollen-robotics/microduck-challenges) **Tug of War** 종목에 출전하기 위해 강화학습으로 정책을 학습한 프로젝트입니다.
작은 이족 로봇 두 대를 줄로 잇고, 상대를 구덩이로 끌어당기면 이깁니다.

- **결과**: 주간 컵 3(2026-11-20)에서 **36명 중 우승**. 경기 7승 1패, 판 15승 3패.
- **알고리즘**: PPO(rsl_rl), 그리고 직접 구현한 PPO/A2C(`rl/myppo.py`).
- **학습 방식**: 리그 학습. 공개된 참가자 정책들을 상대(sparring)로 두고, 지는 상대를 더 자주 뽑는 PFSP로 상대를 골랐습니다. 각 단계는 앞 단계 체크포인트에서 이어서 학습했습니다.

## 학습된 모델 다운로드 (Hugging Face)

| 모델 | 모델 페이지 | 비고 |
|---|---|---|
| **P10-1840** | **https://huggingface.co/SSH111111/microduck-tug-p10** | **컵 3 우승 모델** (rating 119.6 cm, 2026-11-20 업로드) |
| N3-400 | https://huggingface.co/SSH111111/microduck-tug | 컵 1·2 제출 모델 (rating 147.5 cm), 리그 학습의 시작점 |

각 저장소에 들어 있는 파일:
- `policy.onnx`: 학습된 정책. 대회와 평가에 쓰는 파일이고, 관측 정규화가 그래프 안에 포함되어 있습니다.
- `checkpoint.pt`: rsl_rl 학습 체크포인트. actor, critic, optimizer 상태가 들어 있어 이어서 학습할 수 있습니다.
- `manifest.json`: 메타데이터.

정책은 관측 61차원을 입력받아 관절 목표 14개를 냅니다.

직접 다운로드 링크:
- P10-1840: [policy.onnx](https://huggingface.co/SSH111111/microduck-tug-p10/resolve/main/policy.onnx) · [checkpoint.pt](https://huggingface.co/SSH111111/microduck-tug-p10/resolve/main/checkpoint.pt)
- N3-400: [policy.onnx](https://huggingface.co/SSH111111/microduck-tug/resolve/main/policy.onnx) · [checkpoint.pt](https://huggingface.co/SSH111111/microduck-tug/resolve/main/checkpoint.pt)

```bash
# 내려받기
curl -L -o p10.onnx https://huggingface.co/SSH111111/microduck-tug-p10/resolve/main/policy.onnx
# 기준 오리 상대 rating 측정 (setup.sh로 만든 workspace/ 안에서, CPU 가능)
uv run --group workshop arena score p10.onnx --event tug-of-war
```

## 구성

이 저장소에는 **우리가 직접 작성한 강화학습 코드만** 들어 있습니다.
로봇 모델, 시뮬레이터, 대회 엔진(Arena), 학습 템플릿은 주최측 저장소 것을 사용합니다. 그 코드는 재배포하지 않고 `setup.sh`가 내려받습니다.

```
patches/tug_of_war.patch   주최측 파일에 대한 우리 수정분 (5개 파일, +526/-27, 아래 표)
src/microduck_challenges/tug_of_war/onnx_graph.py   새로 작성한 파일 (106줄, 전부 우리 코드)
rl/myppo.py                직접 구현한 PPO / A2C
scripts/train_p6.sh        P6 학습 명령 (P5-1400 → P6)
scripts/train_p10.sh       P10 학습 명령 (P6-1700 → P10, 컵 3 우승 정책)
scripts/grow_critic.py     상대 풀이 늘었을 때 체크포인트의 critic 입력(상대 one-hot)을 넓힘
logs/eval/leagueN3_400/policy.onnx   warm start 시작점 N3-400 (opponent.py의 WARM_START)
setup.sh                   작업 환경 구성
```

### 주최측 파일 수정 요약 (`patches/tug_of_war.patch`)

주최측 파일은 일부만 고쳤습니다. 그래서 파일 전체를 올리지 않고, 고친 줄만 patch(diff)로 담았습니다.
patch는 `git apply`로 적용하며, `setup.sh`가 자동으로 적용합니다.
patch 안에서 `+`로 시작하는 줄이 우리가 추가한 코드입니다.
아래 줄 수는 컵 3 제출 시점(커밋 `e5610f7`) 기준입니다. 이 저장소에 없는 도구를 가리키던 주석 몇 줄만 정리했고, 코드는 그 커밋과 같습니다.

| 파일 | 전체 줄 | 우리가 추가한 줄 | 수정 내용 |
|---|---|---|---|
| `tug_of_war/env.py` | 1427 | 227 | 리그 학습의 중심. 상대 풀 구성, PFSP(지는 상대를 더 자주 뽑기), `TUG_POOL` 스위치(reference / uniform / pfsp / p8 / p9), blown_up 종료 조건, critic 입력(상대 id, 남은 시간) |
| `tug_of_war/rewards.py` | 220 | 73 | 보상 설계. marker_ground(빨리 당길수록 큰 보상), won_fast(빨리 이길수록 큰 보상), 45초 판정 보상 등 |
| `tug_of_war/opponent.py` | 348 | 189 | 상대 ONNX 정책을 불러 여러 환경에서 한꺼번에 실행, 학습할 정책을 이전 정책(N3-400)에서 시작(warm start) |
| `tug_of_war/challenge.toml` | 42 | 3 | 종목 설정 조정 |
| `tests/test_tug_of_war.py` | 959 | 34 | 위 기능들의 테스트 |
| `tug_of_war/onnx_graph.py` (신규) | 106 | 106 | 신경망 하나로 줄일 수 없는 상대 ONNX(여러 네트워크, lookup table 등)를 torch로 그대로 실행. patch가 아니라 파일로 포함 |

## 설치

필요한 것: Linux, NVIDIA GPU, [uv](https://docs.astral.sh/uv/), git.

```bash
git clone <이 저장소> microduck-tug && cd microduck-tug
./setup.sh                         # ./workspace 에 주최측 저장소(5cee942) clone → patch 적용 → 파일 복사 → uv sync
cd workspace
uv run --group workshop pytest     # 테스트 (CPU, 1분 이내)
```

## 실행 방법

아래 명령은 모두 `workspace/` 안에서 실행합니다.

### 1. rsl_rl PPO로 학습 (대회 제출 정책의 방식)

```bash
# 기준 오리만 상대 (다른 참가자 파일 불필요)
TUG_POOL=reference uv run train Mjlab-TugOfWar-MicroDuck --env.scene.num-envs 4096 --agent.max-iterations 300

# 리그 학습: 상대 풀 + PFSP (TUG_POOL 기본값 pfsp = P6의 풀)
uv run train Mjlab-TugOfWar-MicroDuck --env.scene.num-envs 4096 --agent.max-iterations 300
```

`TUG_POOL`로 상대 구성을 고릅니다.
- `reference`: 기준 오리만 상대합니다.
- `uniform`: 풀에서 가중치대로만 뽑습니다(PFSP 없음).
- `pfsp`: 지는 상대를 더 자주 뽑습니다.
- `p8`, `p9`: 기각된 실험의 풀입니다.

최종 정책을 만든 명령은 `scripts/train_p6.sh`와 `scripts/train_p10.sh`에 있습니다.
P10은 P6-1700에서 이어 학습했고, lr 3e-4와 목표 KL 0.003을 썼습니다(P6은 1e-3, 0.01). 200 iteration 동안 20마다 체크포인트를 저장했고, 그중 1840을 제출했습니다.
이어 학습할 run 이름은 `P5_RUN`, `P6_RUN` 환경 변수로 바꿀 수 있습니다.

### 2. 직접 구현한 PPO / A2C로 학습

```bash
uv run python rl/myppo.py --run-name myppo_pfsp_s1 --seed 1 --iters 300              # PPO
uv run python rl/myppo.py --run-name myppo_a2c_s1 --seed 1 --iters 300 --algo a2c    # A2C
uv run python rl/myppo.py --run-name myppo_lr1e-4_s1 --seed 1 --lr 1e-4              # 초기 lr 변경
TUG_POOL=reference uv run python rl/myppo.py --run-name ref_s1                       # 기준 오리만 상대
```

`myppo.py`에 직접 구현한 것:
- rollout 저장, GAE(time-out bootstrap 포함)
- clipped surrogate, clipped value loss, entropy 보너스
- KL 적응형 learning rate, 관측 정규화
- TensorBoard 로깅, ONNX export

`--algo a2c`는 ratio와 clipping이 없는 policy gradient를 rollout당 한 번만 업데이트합니다. 나머지는 PPO와 같습니다.
환경, 네트워크(actor 61→512→256→128→14, ELU, N3-400에서 warm start; critic은 privileged 관측), 하이퍼파라미터는 rsl_rl 설정과 같아서 rsl_rl PPO와 같은 조건에서 비교할 수 있습니다.
로그는 `logs/myppo/`에 쌓이고, `--save-every`(기본 100)마다 ONNX가 export됩니다.

### 3. 학습한 정책의 rating 측정

```bash
uv run --group workshop arena score policy.onnx --event tug-of-war    # 기준 오리 상대 rating (cm)
```

## 다른 참가자 정책에 관하여

리그 학습에는 Arena 리더보드에 공개된 다른 참가자들의 ONNX 정책을 **상대로만** 사용했습니다.
- 그 가중치에서 학습을 시작(warm start)한 적은 없습니다.
- 그 파일들은 이 저장소에 **포함하지 않습니다**.
- 상대 풀을 쓰는 학습(`TUG_POOL=pfsp`, `uniform` 등)을 재현하려면 리더보드에서 각 정책을 내려받아 `logs/rivals/`에 두어야 합니다. 경로는 `env.py`의 `OPPONENT_POOL`을 참고하세요.
- `TUG_POOL=reference`는 이 파일들 없이 동작합니다.

## 주최측 제공 vs 직접 작성

| 주최측 (pollen-robotics) | 직접 작성 (이 저장소) |
|---|---|
| 로봇 모델, 시뮬레이터(mjlab), Arena 대회 엔진 | 상대 풀 · PFSP 리그 학습 (`env.py`, `opponent.py`, `onnx_graph.py`) |
| Tug of War 환경 · 기본 보상 · 학습 템플릿 | 보상 설계 (`rewards.py`) |
| 기준 오리 정책(`reference.onnx`) | PPO / A2C 직접 구현 (`rl/myppo.py`) |
| `uv run train`(rsl_rl PPO) | 학습 단계별 설정 (`scripts/`) |

patch의 기준 커밋은 `5cee942`이고, 수정분은 컵 3 제출 시점의 커밋 `e5610f7`(2026-11-18)까지입니다. P10은 이 코드에서 lr과 목표 KL만 명령줄로 바꿔 학습했습니다.

## 팀원 및 기여

| 이름 | 기여 |
|---|---|
| (작성) | (작성) |
