# Microduck Tug of War: 리그 강화학습으로 주간 컵 우승

[![Hugging Face: 컵 3 우승 모델](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-microduck--tug--p10%20(%EC%BB%B5%203%20%EC%9A%B0%EC%8A%B9)-yellow)](https://huggingface.co/SSH111111/microduck-tug-p10)
[![Hugging Face: N3-400](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-microduck--tug%20(N3--400)-lightgrey)](https://huggingface.co/SSH111111/microduck-tug)

> **학습된 모델:** https://huggingface.co/SSH111111/microduck-tug-p10 (컵 3 우승, P10-1840)
> 다운로드 방법과 파일 설명은 [아래](#학습된-모델-다운로드-hugging-face)에 있습니다.
>
> **보고서(PPT, 35쪽):** [report/Microduck_강화학습_프로젝트_보고서.pptx](report/Microduck_강화학습_프로젝트_보고서.pptx)
> GitHub는 PPT 미리보기를 지원하지 않습니다. 링크에서 **Download raw file**로 내려받아 여세요.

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

## 제출 정책(P10-1840) 평가 결과

승률은 모두 승 ÷ (승 + 패)입니다(무승부 제외). 대회 시뮬레이터에서 진영을 판마다 바꾸고, 대회가 쓰지 않는 시드로 평가했습니다.

### 학습 풀과 겹치는 상대: 컵 3 참가자 전원

- **필드 평가:** 2026-11-20, 상대 35명과 각 100판 → **91.9%** (3,197승 283패, 무승부 20).
- **목표 달성 여부:** 목표였던 "모든 상대에게 50% 이상"은 **달성하지 못했습니다**. 50% 미만인 상대가 둘 있습니다.
  - juicenv: 7% (7승 93패)
  - GinDuck: 44% (41승 53패). 이 정책은 P10의 복제본입니다.
- **실제 컵 3:** 36명 중 우승. 경기 7승 1패, 판 15승 3패(83%).

### 학습에 쓰지 않은 상대 (미학습 평가)

상대는 학습 풀을 고정한 2026-11-18 이후 리더보드에 올라온 정책 중에서 골랐습니다. 조건은 두 가지입니다.
- 학습 풀의 어떤 네트워크와도 가중치가 다를 것
- P10의 복제본이 아닐 것

| 상대 | 정책 | 출전 컵 | 판 수 | P10 승–패 | 승률 |
|---|---|---|---|---|---|
| DenRakEiw | songkran-duck 3개 버전 | 4, 5 | 300 | 300–0 | 100% |
| tdesc | tug_full1 | 4, 5 | 100 | 98–0 (무 2) | 100% |
| alexhegit | tug-rocm | 5 | 100 | 96–4 | 96% |
| azukiq | titan-v3 | 3, 4, 5 | 100 | 81–19 | 81% |
| GinDuck | Tug Norris (P10을 이어 학습한 것으로 추정) | 4 | 100 | 17–83 | 17% |
| suraj-phanindra | tug-hc10-aifund | 4, 5 | 100 | 2–98 | 2% |
| (참고) 2026-11-17~19 새 제출 21개 | 가중치 중복 검사 없이 30판씩 | – | 630 | 630–0 | 100% |

- **평균:** 상대 6명 평균 승률은 **66%**(판 기준 74.4%)입니다. 학습 풀과 겹치는 필드에서의 91.9%보다 크게 낮습니다.
- **크게 진 두 상대:** 4명에게는 81~100%로 이겼지만, 2명에게는 크게 졌습니다. 둘 다 P10이 공개된 뒤에 나온 정책입니다. GinDuck은 이전 버전이 P10의 복제본이었고, 이번 버전은 P10을 바탕으로 이어 학습한 것으로 보입니다.
- **중복 처리:** GinDuck이 다른 파일로 두 번 낸 정책은 결과가 똑같아 하나로 셌습니다.
- **출전 컵:** Arena 공식 컵 기록(컵 3·4·5 출전자 목록)의 run ID와 대조했습니다. DenRakEiw의 11-20 버전과 GinDuck의 12-01 버전은 컵에 나가지 않은 리더보드 버전이고, GinDuck의 컵 5 출전작은 평가하지 못했습니다.

재현 명령 (상대 ONNX는 리더보드에서 내려받아야 합니다):

```bash
uv run python logs/tools/cup_sim.py p10.onnx <상대>.onnx --bouts 100 --salt heldout2
```

## 구성

이 저장소에는 **우리가 직접 작성한 학습·평가 코드만** 들어 있습니다.
로봇 모델, 시뮬레이터, 대회 엔진(Arena), 학습 템플릿은 주최측 저장소 것을 사용합니다. 그 코드는 재배포하지 않고 `setup.sh`가 내려받습니다.

```
patches/tug_of_war.patch   주최측 파일에 대한 우리 수정분, 컵 3 제출 시점 e5610f7 (5개 파일, +526/-27, 아래 표)
patches/experiments_7aab0ad.patch   실험 E1~E4를 돌린 시점(7aab0ad, 2026-11-17)의 수정분 (./setup.sh --experiments)
src/microduck_challenges/tug_of_war/onnx_graph.py   새로 작성한 파일 (106줄, 전부 우리 코드)
rl/myppo.py                직접 구현한 PPO / A2C
scripts/train_p6.sh        P6 학습 명령 (P5-1400 → P6)
scripts/train_p10.sh       P10 학습 명령 (P6-1700 → P10, 컵 3 우승 정책)
scripts/grow_critic.py     상대 풀이 늘었을 때 체크포인트의 critic 입력(상대 one-hot)을 넓힘
logs/eval/leagueN3_400/policy.onnx   warm start 시작점 N3-400 (opponent.py의 WARM_START)
logs/tools/run_experiments.sh   실험 E1~E4 전체 실행 (21회 학습 + 체크포인트별 평가)
logs/tools/watch_eval.sh   체크포인트가 저장될 때마다 ONNX export → rating → 필드 평가 → summary 한 줄
logs/tools/eval_field3.sh  한 정책을 컵 3 참가자 전원과 30판씩 대결 → 상대별 승패표와 필드 승률
logs/tools/cup_sim.py      정책 A 대 B를 대회 방식으로 N판 (진영 교대, 대회가 쓰지 않는 시드)
logs/tools/rr_pair.py, rr_run.sh   라운드로빈(모든 쌍 대결)
logs/tools/meta.py         라운드로빈 결과로 주간 컵을 몬테카를로 시뮬레이션 → 우승 확률
logs/tools/strip.py        상대 ONNX에서 정책 신경망만 추출 (lookup table 제거)
report/Microduck_강화학습_프로젝트_보고서.pptx   프로젝트 보고서 (발표 자료)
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

### 3. 평가

```bash
uv run --group workshop arena score policy.onnx --event tug-of-war    # 공식 rating: 기준 상대와 5판, 줄 가운데를 당긴 거리 평균 (cm)
logs/tools/eval_field3.sh policy.onnx logs/field3/mine 30               # 필드 승률: 컵 3 참가자 전원과 30판씩 (CPU)
uv run python logs/tools/cup_sim.py A.onnx B.onnx --bouts 100 --salt x  # 1:1 대결
logs/tools/watch_eval.sh logs/rsl_rl/tug_of_war/<run> mytag 300        # 학습 중 체크포인트를 차례로 평가 → logs/field3/mytag.summary
logs/tools/rr_run.sh logs/rr 30 8 a.onnx b.onnx c.onnx                  # 라운드로빈 (30판씩, 8개 병렬)
uv run python logs/tools/meta.py logs/rr entrants.txt --sims 20000      # 가상 컵 우승 확률
```

- 필드 승률 = 승 ÷ (승 + 패). 무승부는 빼고, 진영은 판마다 바꿉니다.
- `eval_field3.sh`는 `logs/rivals/cup3/`의 참가자 ONNX가 있어야 합니다(아래 "다른 참가자 정책에 관하여").
- `watch_eval.sh`의 summary 한 줄 형식: `체크포인트 rating <cm> | total <승>/<승+패> | worst: 가장 어려운 상대 5명`

### 4. 실험 E1~E4 재현

보고서의 통제 실험은 컵 3 제출 코드보다 하루 앞선 커밋 `7aab0ad`(2026-11-17)에서 돌렸습니다.
그 시점의 상대 풀은 **33개(기준 상대 1 + N3-400 1 + 컵 3 참가자 네트워크 31), 기본 가중치 wᵢ가 모두 1**입니다. 그래서 `uniform`은 33개를 같은 확률로 뽑습니다.
컵 3 제출 코드(`e5610f7`)의 기본 풀은 그 뒤 P5·P6에서 바꾼 풀(상대 추가, juicenv 가중치 6)이라 실험과 다릅니다. 실험을 재현할 때는 반드시 실험 시점 코드를 쓰세요.

```bash
./setup.sh --experiments          # ./workspace-exp 에 7aab0ad 시점 코드
cd workspace-exp
logs/tools/run_experiments.sh 0   # GPU 0에서 21회 학습 (1회 약 45분) + 체크포인트 0/100/200/300 평가
```

| 실험 | 비교 | 학습 명령 (시드 s = 1, 2, 3) |
|---|---|---|
| E1 | 상대 선택: reference / uniform / PFSP (rsl_rl PPO) | `TUG_POOL=<reference\|uniform\|pfsp> uv run train Mjlab-TugOfWar-MicroDuck --env.scene.num-envs 4096 --agent.max-iterations 301 --agent.save-interval 100 --agent.seed s --agent.run-name E1_<ref\|uni\|pfsp>_ss` |
| E2 | 직접 구현 PPO vs rsl_rl PPO (PFSP) | `uv run python rl/myppo.py --run-name myppo_pfsp_ss --seed s --iters 300` 와 E1의 pfsp |
| E3 | 초기 lr 1e-4 / 1e-3 / 1e-2 (직접 구현 PPO) | 위 명령에 `--lr 1e-4` 또는 `--lr 1e-2` (1e-3은 E2의 실행) |
| E4 | PPO vs A2C (직접 구현, lr 1e-3) | 위 명령에 `--algo a2c` (PPO는 E2의 실행) |

- 모든 실행은 N3-400에서 warm start합니다.
- 결과는 `logs/field3/<실행 이름>.summary`(rating, 필드 승률)와 TensorBoard 로그(`logs/rsl_rl/`, `logs/myppo/`)에 쌓입니다.
- 보고서의 표는 시드 3개의 iteration 300 값의 평균과 95% 신뢰구간이고, 조건 간 비교는 Welch t 검정입니다.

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
| `arena score`(공식 rating) | 필드 평가 · 1:1 대결 · 가상 컵 도구 (`logs/tools/`) |

patch의 기준 커밋은 `5cee942`이고, 수정분은 컵 3 제출 시점의 커밋 `e5610f7`(2026-11-18)까지입니다. P10은 이 코드에서 lr과 목표 KL만 명령줄로 바꿔 학습했습니다.

## 팀원 및 기여

| 이름 | 기여 |
|---|---|
| 김선아 | 분석: 시드별 필드 승률과 95% 신뢰구간 계산, 결과 시각화, 조건별 성능 해석 |
| 이상민 | 설계: 최적화 목표 정의, 보상 함수와 상대 선택·알고리즘·학습률 비교 실험 설계 |
| 하세인 | 구현: PyTorch PPO·A2C 구현, 상대 풀 샘플링 연동, 학습·평가 코드 구축 |
