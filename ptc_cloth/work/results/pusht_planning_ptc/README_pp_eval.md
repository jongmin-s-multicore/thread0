# PushT planning: 평가, report, 영상 (Coder, 2026-12-06)

설계는 `results/lab/design/20261206_pusht_planning_ptc/design.md` 의 Part A 다 (5–9, 15, 16절, sha256 `ac49e2be`). 이 file 은 값이 나오기 전에 썼다. 학습 쪽은 `README_pp_train.md` 에 있다 (`SHA256SUMS_pp_train` d3f6b0b6, Engineer 통과).

thread0-pusht-lh 의 `plan.py`, `planning/mpc.py`, `planning/cem.py`, `planning/evaluator.py`, `planning/objectives.py` 는 고치지 않는다. 통과한 학습 file 도 고치지 않는다.

## file

| file | 하는 일 |
|---|---|
| `pp_targets.py` | 칸 A, B, C 의 목표 file (episode 와 시작 전의 history) |
| `pp_plan.py` | history 를 주는 MPC-CEM (plan.py 의 loop 를 새 file 에 같은 차례로 씀) |
| `pp_vpub.py` | V-pub: plan.py 를 감싸 돌린 기준과 비교 |
| `pp_check_eval.py` | V-ptc |
| `pp_openloop.py` | open-loop latent 오차 (6.5) |
| `pp_report.py` | 성공률, Δ, 궤적 bootstrap, 표시, 판정, 보조 양, 대조 |
| `pp_videos.py` | Goal \| DINO-WM (D-eq) \| PT-C |
| `run_pp_eval.sh` | Hardware 가 실행하는 차례 (단계마다 한 번 부름) |
| `tests/test_pp_eval.py` | 시험 |

## 목표 file (`pp_targets.py`, 설계 5.2, 15.4 b)

| 칸 | 목표 거리 d | horizon | MPC 반복 | episode |
|---|---|---|---|---|
| A | 25 | 5 | 10 회까지 | 50 |
| B | 50 | 10 | 3 회까지 | 30 |
| C | 75 | 15 | 2 회까지 | 20 |

- 뽑는 법 (칸마다 `default_rng(99)` 하나, 이 차례로):
  - 시작 index 15 … 길이 − 1 − d 가 있는 val 궤적만 쓴다. 모자라는 궤적은 그 칸에서 뺀다.
  - 궤적마다 n ÷ m 개씩 주고, 나머지 n mod m 개는 궤적을 비복원으로 뽑아 하나씩 더 준다.
  - 궤적 안의 시작 index 는 비복원으로 뽑는다.
  - 칸의 episode 전체를 순열로 섞는다.
- 쌍을 만드는 법은 `repro/eval/pusht_segment_targets.py` 와 같다.
  - 시작 index 의 dataset 상태에서 출발해 궤적의 다음 d 개 action 을 env 에서 재생한다. episode j 의 seed 는 99 j + 1 이고, plan.py 의 eval seed 와 같다.
  - 처음이 obs_0, state_0 이고 끝이 obs_g, state_g 다.
- 시작 전의 history (15.4 b):
  - 시작 − 15, − 10, − 5 의 val 상태를 env 에 놓고 (env.prepare, 그 episode 의 seed) 그린다.
  - proprio 는 dataset 의 값이다 (상태의 0, 1, 5, 6 차원, raw).
  - action 은 시작 − 15 … − 1 의 dataset 의 정규화한 값이다.
  - V-hist (b): 시작 상태를 같은 법으로 그린 그림이 obs_0 과 같아야 한다 (가장 큰 pixel 차를 적는다). 시험에서 0 이었다.
- file 은 plan.py 의 goal_source=file 이 읽는 key 를 그대로 갖는다. 그래서 plan.py 가 고치지 않은 채로 읽는다. 그 밖의 key 는 history, 궤적, 시작, seed 다.
- `--n 10` 은 칸 A 의 처음 10 개다 (V-pub 의 목표 file `targets_A10.pkl`).

## planning loop (`pp_plan.py`, 설계 5.1, 15.3, 16.2)

plan.py 의 차례를 그대로 옮겼다.

1. planning 직전에 `utils.seed(99)` 를 부른다 (15.3).
2. MPC 반복:
   - CEM 으로 계획하고, 처음 n_taken (= horizon) 개의 action 을 실행한다.
   - 이미 성공한 episode 는 raw action 0 으로 바꾼다 (`_apply_success_mask`).
   - 남은 action 으로 다음 CEM 을 시작한다.
   - 지금까지의 action 을 처음 상태부터 env 에서 재생하고, action_len 의 규칙으로 성공을 정한다.
   - 마지막 env frame 과 상태가 다음 계획의 출발점이 된다.
3. CEM:
   - mu 는 남은 action 에 0 을 붙인 것이고, sigma 는 1 이다. opt step 은 30 번이다.
   - opt step 마다, 아직 성공하지 않은 episode 마다 CPU 의 `torch.randn(300, horizon, 10)` 을 device 로 옮긴 뒤 sigma 를 곱하고 mu 를 더한다. 첫 sample 은 mu 다.
   - model 의 rollout 을 낸 뒤 비용을 계산한다 (마지막 step 의 visual MSE + 1 × proprio MSE).
   - 좋은 30 개의 평균과 표준편차가 새 mu, sigma 다.
   - opt step 마다 mu 를 지금 상태에서 env 로 재생해 본다 (eval_every 1). 성공하지 않은 episode 가 모두 성공하면 멈춘다.
4. 성공은 plan.py 의 규칙이다 (16.2). 한 번 성공하면 그 뒤로 건너뛴다. 끝 상태는 성공한 step 의 상태나 마지막 상태다.

행 (설계 3, 5.1):

| 행 | model | 받는 실제 frame | history 의 action |
|---|---|---|---|
| `deq` | D-eq | 셋 (지금 − 10, − 5, 0 env step) | frame 사이의 action 둘을 계획한 action 앞에 붙임 |
| `ptc` | PT-C | 넷 (지금 − 15, − 10, − 5, 0) | 쓰지 않음 (anchor frame 3 의 action 부터 계획한 것) |
| `deq1` | D-eq | 하나 (공개 방식, 6.5 의 대조) | 없음 |
| `pub` | 공개 checkpoint | 하나 (V-pub) | 없음 |

- 시작 전의 frame 은 목표 file 에서 오고, 그 뒤의 frame 은 실행한 action 의 env frame 이다.
- 모든 행이 공개 model 의 DINOv2 와 고정한 proprio encoder 로 관측을 encode 한다 (V-obj). plan.json 에 episode 0 의 목표 latent 차를 적는다.
- PT-C 의 예측은 token 값으로 되돌린다 (visual). proprio 는 196 token 의 proprio 채널 평균이다 (15.4 a).
- history 행은 CEM 호출마다 관측을 한 번만 encode 하고, sample 300 개는 embedding 에서 predictor 를 돌린다. 값은 plan.py 의 길과 수치 끝자리만 다를 수 있다.
- `--exact` (pub 만) 는 cem.py 의 호출 그대로 `wm.rollout` 에 관측을 300 번 되풀이해 넣는다 (V-pub 용).
- plan.npz 에 저장하는 것: 성공, action_len, 끝 상태, "block 만 맞음", block 의 끝 오차 (px, 각도), agent 의 끝 오차, 실행한 action, 반복마다의 성공 수.
- plan.json 에 저장하는 것: 설정, V-hist (episode 0 의 history frame 의 시각과 출처), V-obj, 시간, card, 입력의 sha256.
- 시험용 설정 (`--samples`, `--topk`, `--opt_steps`, `--n`) 을 쓰면 log 에 TEST SETTINGS 를 찍는다.

## 검사

| 검사 | 하는 일 | 통과 |
|---|---|---|
| V-pub | plan.py (고치지 않음, runpy 로 돌리며 MPCPlanner.plan 의 입구에서 seed(99) 를 다시 부르고 action 을 저장) 와 `pp_plan.py --row pub --exact` 를 `targets_A10.pkl` 에서 돌려 견준다 | episode 마다 성공, action_len, 끝 상태 (각자의 action 을 env 로 다시 재생) 가 같다 |
| V-ptc | 학습 clip 에서 loss 의 계산 (sg_momentum 의 anchor, predictor 7 step) 과 planning 길 (`Models.rollout_from`) 의 PT-C 예측을 견준다 | 상대 1e-4 이하 |
| V-obj | 행마다 목표 latent 가 공개 model 의 encode 와 같다 | 차 0 (plan.json) |
| V-hist | episode 0 의 history frame 의 시각과 출처 (목표 file 이나 env) | plan.json 의 log 로 본다 |
| card | 한 칸의 두 행이 같은 목표 file, 같은 card 종류 | report 가 본다 |

- 시험의 작은 설정 (sample 8, top 3, opt step 2, MPC 2 회, episode 3) 에서 V-pub 은 세 episode 모두 같았다. 성공 하나를 포함하고, action 의 차와 끝 상태의 차가 0 이다 (CPU).
- V-ptc 는 seed 0 의 처음 weight 로 2e-7 이었다. 본 실행은 학습한 weight 로 다시 본다.
- V-cache 와 V-deq-loss 는 학습 쪽 (`run_pp_train.sh`) 에서 본다.

## open-loop 오차 (`pp_openloop.py`, 6.5, 서술)

- `repro/eval/pusht_openloop_error.py` 의 식이다. val 궤적 21 개에 실제 frame 을 한 번 주고 궤적의 action 으로 굴린 뒤, model step 마다 예측 latent 를 encode 한 실제 frame 과 견준다 (visual 과 proprio 의 MSE).
- 행마다 학습 때의 수의 frame 을 준다: PT-C 넷 (raw 0, 5, 10, 15), D-eq 와 D-pub 셋 (raw 5, 10, 15. 공개 model 은 history 3 으로 학습했다).
- 마지막으로 준 frame 이 모든 행에서 raw 15 라서, 행들이 같은 실제 frame 에서 견주어진다. step 1, 5, 10, 15 (env 5, 25, 50, 75 step) 와 모든 step 을 적는다.

## report (`pp_report.py`, 설계 6, 7, 16)

- s_X 는 성공한 episode 의 비 (16.2 의 규칙) 이고, Δ = s_PT-C − s_D-eq 다 (같은 episode 끼리).
- 구간: 궤적 bootstrap 이다 (칸마다 `default_rng(0)` 을 새로 연다).
  - val 궤적 21 개를 복원 추출하고, 뽑힌 궤적의 episode 를 모두 (뽑힌 횟수만큼) 넣는다.
  - 그 칸의 episode 가 없는 뽑기는 버리고 다시 뽑는다 (16.3). 쓸 수 있는 뽑기가 10,000 개가 될 때까지 뽑고, 버린 수를 적는다.
  - 95 % percentile 구간이다.
  - 같은 뽑기로 보조 양 e (block 끝 오차 px 의 평균의 차) 의 구간도 낸다.
- 표시 (6.2):

  | 칸 | PT-C 가 높다 | DINO-WM 이 높다 | 다르지 않다 |
  |---|---|---|---|
  | A | Δ ≥ 0.10, 아래 끝 > 0 | Δ ≤ −0.10, 위 끝 < 0 | \|Δ\| < 0.10, 구간이 −0.15 … 0.15 안 |
  | B | Δ ≥ 0.20, 아래 끝 > 0 | Δ ≤ −0.20, 위 끝 < 0 | \|Δ\| < 0.10, 구간이 −0.20 … 0.20 안 |
  | C | 표시 없음 | | |

  - 그 밖은 가르지 못함이다.
  - 붙임말: 두 행 모두 0.90 이상이면 "두 행 모두 상한 근처", 두 행 모두 2 episode 이하로 성공하면 "두 행 모두 닿지 못함" (그 칸의 표시는 가르지 못함).
- 판정 (6.3, 16.1):
  - H-plan 은 칸 B 로 정한다. B 가 없으면 "실행하지 않음", B 에 "닿지 못함" 이 붙으면 가르지 못함이다.
  - H-clear 는 A 와 B 로 정한다. B 를 실행하지 않았거나 B 가 "닿지 못함" 이면 A 하나로 읽고, 그때 "칸 B 는 두 행 모두 닿지 못함" 을 붙인다.
  - 6.4: D-eq 의 칸 A 가 0.50 미만이면 "기준 model 이 덜 학습됨 (공개 checkpoint 는 0.92)" 을 붙인다. PT-C 가 발산했으면 판정은 가르지 못함 (학습 발산) 이다.
  - "명확한 개선" 은 H-clear 가 참일 때만 쓴다 (`clear_improvement_words_allowed`).
  - 모든 표시에 "seed 하나 (예비)" 를 붙인다.
- 대조와 서술 (6.5):
  - history 의 대조: 칸 A 의 D-eq 한 frame 과 history 의 차를 적는다. \|차\| ≥ 0.10 이면 "history 가 기준을 바꾼다" 를 적는다.
  - D-pub 의 기록된 값을 적는다 (0.92, 17/20, 4/20, 0/20). 견주는 표시는 내지 않는다.
  - open-loop 오차, "block 만 맞음" 의 비, 반복마다의 성공 수, 두 행의 학습 시간과 GPU memory 를 적는다.
  - Stage 3 의 조건 (칸 B 에서 어느 행이든 3 episode 이상 성공) 도 적는다.
- 출력은 `runs/pusht_planning_ptc/report/pp_values.json`, `pp_tables.md` 이고 덮어쓰지 않는다. 판정 문장은 Designer 가 쓴다.

## 영상 (`pp_videos.py`, 설계 9절)

- 칸: Goal (목표 frame, 멈춘 그림) | DINO-WM (D-eq) 의 plan | PT-C 의 plan. 칸은 224 px 이고 label 은 작게 단다.
- plan 칸은 plan.npz 의 실행한 action 을 그 episode 의 seed 로 처음 상태부터 env 에서 재생한 frame 이다 (env step 마다, 예측을 그린 그림이 아니다).
  - 성공한 episode 는 성공한 step 에서 멈추고 그 frame 을 붙든다. 짧은 칸도 마지막 frame 을 붙든다.
  - label 에 성공과 실패를 적는다.
- episode: 칸 A 와 B 의 처음 12 개, 칸 C 를 실행했으면 처음 8 개다 (목표 file 의 차례).
- 형식: 12 fps (plan.py 의 영상 속도), 끝 frame 1 초 붙듦, `half_speed/`, 칸마다 `grid_<칸>.mp4`, episode 마다 마지막 frame 의 PNG (무손실, 다시 읽어 같음, sha256).
- 확인: 다시 재생한 끝 상태가 plan.npz 의 끝 상태와 같다.
- 그다음 Engineer 의 VV, Analyst 의 분석 (`results/lab/analysis/pusht_planning_ptc/video_analysis.md`) 차례다.

## 실행 (`run_pp_eval.sh`)

```bash
tmux new -d -s pp-prep 'CUDA_VISIBLE_DEVICES=1 bash $DINO_WORK/results/pusht_planning_ptc/run_pp_eval.sh prep 2>&1 | tee -a $DINO_WORK/runs/pusht_planning_ptc/eval_prep.log'
```

```bash
tmux new -d -s pp-A 'CUDA_VISIBLE_DEVICES=1 bash $DINO_WORK/results/pusht_planning_ptc/run_pp_eval.sh A 2>&1 | tee -a $DINO_WORK/runs/pusht_planning_ptc/eval_A.log'
```

- B, C, report 도 같은 꼴로 부른다. 모든 단계가 학습이 끝나기 (`stage1/STAGE1_DONE` 이나 `PTC_DIVERGED`) 를 기다린다.

| 단계 | 하는 일 |
|---|---|
| prep | 목표 file (A, B, C, A10, CPU), V-ptc, V-pub (같지 않으면 멈춤), open-loop |
| A | 칸 A: D-eq, PT-C, history 의 대조 (D-eq 한 frame) |
| B | 칸 B: D-eq, PT-C (PT-C 가 발산했으면 하지 않음, 설계 7절) |
| C | 칸 C: 칸 B 에서 어느 행이든 3 episode 이상 성공했을 때만. 아니면 `C_SKIPPED` |
| report | report (CPU), 영상 (CPU) |

- card 의 규칙 (설계 7절): 한 칸의 두 행은 한 번의 부름 안에서 차례로 돌아서 같은 card 에서 평가된다. 칸이 다르면 card 가 달라도 된다 (설계의 권고는 A 는 GPU 0, B 는 GPU 1).
- planning 의 환경은 공개 checkpoint 의 실행과 같다: `DINO_WM_ROLLOUT_CHUNK` 150 (.claude/env.local.sh), `DINO_WM_SDPA=1`, `DINO_WM_SKIP_SOLVED=1`. pp_plan.py 는 늘 성공한 episode 를 건너뛰고, plan.py 는 V-pub 에 이 변수가 필요하다.
- 표시 file 은 `runs/pusht_planning_ptc/` 의 PREP_DONE, CELL_<칸>_DONE, C_SKIPPED, REPORT_DONE, EVAL_FAILED (단계와 함께) 다.

## 시험

```bash
cd $DINO_WORK && source thread0-pusht-lh/repro/env.sh && CUDA_VISIBLE_DEVICES= python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python -I results/pusht_planning_ptc/tests/test_pp_eval.py
```

| 시험 | 보는 것 |
|---|---|
| 1 | 목표 file: 궤적마다의 수, 시작의 범위와 겹침 없음, 다시 뽑아도 같음, `--n` 이 앞부분, plan.py 의 key, V-hist 의 그림 차 0, 덮어쓰기 거절 |
| 2 | 2 step 학습한 D-eq, PT-C 로 행 deq, ptc, deq1 (CPU, 작은 설정): V-hist 의 시각과 출처, V-obj 0 |
| 3 | V-pub (작은 설정): plan.py 와 `pp_plan.py --exact` 가 episode 마다 같음, action 차 0 |
| 4 | V-ptc (처음 weight) 통과 |
| 5 | open-loop (궤적 둘, 세 행): 적는 step, 유한 |
| 6 | 답을 아는 가짜 plan file 로 report: 표시, H-plan, H-clear, 붙임말, 발산, history 의 대조, 상한, 버린 뽑기, 덮어쓰기 거절 |
| 7 | 2 의 plan 출력으로 영상 (칸 A, episode 둘): 다시 재생한 끝 상태 = plan.npz, PNG |
| 8 | `run_pp_eval.sh` 의 `bash -n`, 단계, sums |

- `pp_plan.py` 는 import 될 때 thread0-pusht-lh 의 utils, env, plan, preprocessor 를 먼저 잡는다. `lh_common` (pp_train 이 부름) 이 sys.path 앞에 le-wm-phyworld 를 넣는데, 거기에도 `utils.py` 가 있기 때문이다.
- 시험은 model 의 결과 값을 내지 않는다.

Sums: `SHA256SUMS_pp_eval`.
