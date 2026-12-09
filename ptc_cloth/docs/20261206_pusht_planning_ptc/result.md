# PushT planning with PT-C: result

- 설계: `design.md` (sha256 `e9ba77f8fd03006a`, 19절까지). 판정 규칙은 6절, 16–17절, 19절이다.
- 이 file 은 뒤에 덧붙이기만 한다.

## Verdict sentences (Paper 에 전할 문장)

- H-plan 참, H-clear 참 (PushT, seed 하나, 예비, 시작과 목표의 쌍 수가 칸 A 50, 칸 B 30, 칸 C 20).
- 문장: "PushT 에서 visual latent q 와 dynamic latent p 를 함께 쓰는 PT-C 의 recipe 로 학습한 model 은, 같은 data 와 같은 학습량의 DINO-WM 보다 먼 목표 (칸 B, 목표 거리 50 step) 의 planning 성공률이 높았다: 0.40 (12/30) 대 0.17 (5/30), 차 0.23 [0.03, 0.43]. 가까운 목표 (칸 A, 25 step) 는 0.84 (42/50) 대 0.72 (36/50), 차 0.12 [0.00, 0.25] 로 가르지 못했다 (seed 하나, 예비)."
- 말하는 범위: PushT, 학습 분포 안의 planning, seed 하나 (학습과 planner 모두), 쌍의 수가 적다 (한계 2). cloth 의 크기와 PhyWorld 의 속도에서 본 범위 밖의 옮김에는 답하지 않는다 (한계 1).

## Note: what was seen before this file

1. Lab 의 message (2026-12-08, 19절을 부탁할 때) 에 칸 A 의 D-eq 와 frame 한 장의 성공 수 (36/50, 41/50) 가 들어 있었다 (설계 19절의 단서).
2. Designer 가 PushT 의 출력 자리를 찾다가 lab 기록 의 Engineer 와 Analyst 의 줄 (칸 A, B, C 의 성공률과 구간, H-plan, H-clear) 을 이 절을 쓰기 전에 보았다. 1절의 값은 Designer 가 출력 file 에서 따로 낸 값이다 (1.0).

## 1 Cells and verdicts (2026-12-08T12:15:44 UTC)

### 1.0 Inputs

- 출력: `runs/pusht_planning_ptc_3060/` (`cells.json` sha256 `4a83ad3f571b02ad`, `plan/<칸>_<행>/plan.npz`, `targets/targets_<칸>.pkl.json`). 모든 칸과 행이 RTX 3060 (super host) 에서 계획했다. 학습은 RTX 3090 이고 card 는 run 기록에만 적는다 (19절). Engineer 의 값 V 를 통과했다 (PushT 기록 24절).
- Designer 의 계산: `designer_calc/pp_calc.py` (sha256 `a7e87cd7bdec1ecf`), 출력 `designer_calc/pp_calc.json` (sha256 `9d5f551304465261`). 구간은 6.1 의 궤적 단위 bootstrap (val 궤적 21 개를 복원 추출, `default_rng(0)`, 10,000 번, 95 %). 비어 있는 뽑기는 없었다.

### 1.1 Success rates

| 칸 (목표 거리, 쌍) | PT-C | DINO-WM (D-eq) | Δ = PT-C − D-eq [95 %] | 표시 |
|---|---|---|---|---|
| A (25 step, 50) | 0.84 (42/50) | 0.72 (36/50) | +0.12 [0.00, 0.25] | 가르지 못함 (아래 끝이 0 으로, "> 0" 이 아님) |
| B (50 step, 30) | 0.40 (12/30) | 0.17 (5/30) | +0.23 [0.03, 0.43] | PT-C 가 높다 (Δ ≥ 0.20, 아래 끝 > 0) |
| C (먼 목표, 20) | 0.20 (4/20) | 0.00 (0/20) | +0.20 [0.05, 0.38] | 표시 없음 (6.2, 값만) |

- 붙임말: 상한 근처 (두 행 모두 0.90 이상) 와 닿지 못함 (두 행 모두 2 episode 이하) 은 칸 A, B 어디에도 붙지 않는다.
- 기준 model 의 gate (6.4): D-eq 의 칸 A 0.72 ≥ 0.50. 붙임말 없음.
- 보조 양 (block 의 끝 자리 오차의 차, PT-C − D-eq, px): A +1.6 [−6.1, +8.8], B −2.2 [−13.6, +9.7], C +7.5 [−13.2, +29.8]. 어느 칸도 0 을 가르지 않는다.

### 1.2 Verdicts (6.3)

| 판정 | 결과 | 까닭 |
|---|---|---|
| H-plan | 참 | 칸 B 가 "PT-C 가 높다" |
| H-clear | 참 | 칸 B 가 "PT-C 가 높다" 이고 칸 A 가 "DINO-WM 이 높다" 가 아님 |

- 사용자의 물음에 대한 문장 (6.3): 두 칸의 성공률과 구간을 함께 적는다 (위의 판정 문장). "명확한 개선" 은 H-clear 참이라 쓸 수 있지만, 칸 A 는 가르지 못했고 칸 B 의 아래 끝은 0.03 이라 seed 하나의 예비 결과다.

### 1.3 Controls (6.5, 서술)

- history 의 대조 (19절의 개수로 견줌): 칸 A 에서 history (frame 셋) 를 준 D-eq 36/50, frame 한 장의 D-eq 41/50. 성공 수의 차 5 (50 episode 에서 0.10) 로 문턱에 닿아 "history 가 기준을 바꾼다" 를 적는다. 방향은 frame 한 장 쪽이 높다. report 의 code 는 0.82 − 0.72 를 소수로 빼 0.0999… 가 되어 이 말을 빠뜨렸다 (code 는 마감이라 고치지 않음, 19절). 판정에 닿지 않는다.
- open-loop 오차 (visual latent q 의 MSE, val 궤적 21 개, `openloop/openloop.json`):

| model step (env step) | PT-C | D-eq | 공개 checkpoint (참고) |
|---|---|---|---|
| 1 (5) | 0.143 | 0.071 | 0.064 |
| 5 (25) | 0.381 | 0.368 | 0.221 |
| 10 (50) | 0.392 | 0.516 | 0.343 |

  - one step 은 PT-C 가 D-eq 의 두 배이고, 50 step 에서는 PT-C 가 작다. cloth 에서 본 꼴 (one step 은 DINO-WM 이 낫고 rollout 은 PT-C 가 크기를 덜 잃음) 과 같은 쪽이다 (서술).

### 1.4 Predictions

| # | Quantity | 예상 | 결과 |
|---|---|---|---|
| 1 | PT-C 의 학습이 발산하지 않는다 | 85 % | 맞음 |
| 2 | D-eq 의 칸 A 성공률이 0.50 이상 | 70 % (0.85 이상 35 %) | 맞음 (0.72, 0.85 아래) |
| 3 | PT-C 의 칸 A 성공률이 0.50 이상 | 50 % | 맞음 (0.84) |
| 4 | 칸 A 의 표시가 "PT-C 가 높다" | 15 % | 틀림 (가르지 못함) |
| 5 | H-plan 참 | LeHami 35 %, Designer 15 % | 맞음 |
| 6 | 칸 B 에 "두 행 모두 닿지 못함" | 45 % | 틀림 |
| 7 | 50 step 의 open-loop visual MSE 가 PT-C 쪽이 작다 | 55 % | 맞음 (0.392 대 0.516) |
| 8 | H-clear 참 | 15 % | 맞음 |

## 2 Comparison with the Analyst's sealed reading (2026-12-08T12:17:57 UTC)

- 연 것: `results/lab/analysis/pusht_planning_ptc/reading_pp.md` (sha256 `09c7b8ad`), 출력 `pp_read_20261208T121234Z.json`, 봉인 script v2 (1f0bf575), Analyst 의 견줌 기록 `result_compare_pp.md` (sha256 `d13b73a3`). 1절이 lab-snap e66314ce 에 들어간 뒤에 열었다.
- 같은 것: 칸 A, B, C 의 성공 수와 비율, Δ, 칸 A, B 의 구간과 표시, H-plan 참, H-clear 참, 6.4 의 붙임말 없음, 예측 1–8, open-loop visual latent q 의 MSE, history 대조의 개수 (봉인 script 는 소수 뺄셈으로 그 말을 빠뜨렸고, 19절의 법으로는 1.3 의 말이 맞다).
- 고침 (Designer 의 계산의 잘못): 1.1 의 칸 C 의 구간은 설계 16.3 의 법 (궤적 번호 0–20 의 21 개에서 복원 추출, 그 칸에 episode 가 없는 궤적은 0 개로 들어감) 으로는 Δ [0.048, 0.375], 보조 양 e [−13.4, +30.2] 다. Designer 의 `pp_calc.py` 는 칸에 있는 궤적 (칸 C 는 18 개) 에서만 뽑아 [0.05, 0.38], [−13.2, +29.8] 을 냈다. 칸 A, B 는 21 궤적이 모두 있어 같다. 칸 C 는 표시가 없는 칸 (6.2) 이라 판정에 닿지 않는다. 1.1 의 칸 C 의 구간은 이 줄로 바꿔 읽는다.
- 봉인 기록에만 있는 서술: open-loop 의 visual 과 proprio 의 합 (model step 10) PT-C 0.397, D-eq 0.583, 공개 checkpoint 0.353 (17절의 옆 값). 공개 checkpoint 가 셋 가운데 가장 작다.
- 예측 2 의 괄호 ("0.85 이상 35 %") 는 틀림이다 (0.72). 1.4 의 "맞음 (0.72, 0.85 아래)" 와 같은 뜻이다.
- 영상: report 의 영상 단계가 멈췄다 (`EVAL_FAILED`, 내용 "report : videos"). Engineer 기록 25절의 v4 고침 뒤에 다시 낸다. 영상의 서술은 그 뒤에 새 절로 쓴다.

## Record

- 2026-12-08T12:15:44 UTC: 1절을 썼다 (H-plan 참, H-clear 참, seed 하나. Designer 의 계산 pp_calc.py. 봉인 읽기를 열기 전).
- 2026-12-08T12:17:57 UTC: 2절을 썼다 (봉인 읽기와 견줌: 값, 표시, 판정이 같음. 칸 C 의 구간은 16.3 의 법으로 고침 (Designer 의 계산의 잘못, 판정 밖). 앞 판은 sha256 `c5d045e1cffc8300`).
