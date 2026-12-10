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

- 출력: `runs/pusht_planning_ptc_3060/` (`cells.json` sha256 `4a83ad3f571b02ad`, `plan/<칸>_<행>/plan.npz`, `targets/targets_<칸>.pkl.json`). 모든 칸과 행이 RTX 3060 (remote host) 에서 계획했다. 학습은 RTX 3090 이고 card 는 run 기록에만 적는다 (19절). Engineer 의 값 V 를 통과했다 (PushT 기록 24절).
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

## 3 R-TF cells and verdicts (2026-12-09T23:28:51 UTC, 설계 21절, Engineer 의 값 V 뒤, 봉인 읽기를 열기 전)

### 3.0 Inputs and what was seen before

- 출력: `runs/pusht_planning_ptc_rtf/` (`plan/<칸>_rtf/plan.npz`, `bias/bias_raw.npz`, `bias/bias_summary.json`, `checks/*.json`). PT-C 와 D-eq 의 행은 `runs/pusht_planning_ptc_3060/plan/` 으로 가는 link 다. R-TF 의 칸 A, B, C 는 모두 RTX 3060 (remote host) 에서 계획했고, 목표 file 의 sha256 과 CEM 설정 (sample 300, topk 30, opt step 30, seed 99) 이 PT-C 와 같다. MPC 반복은 칸 A 10, B 3, C 2 번이다. 학습은 RTX 3090 이다 (card 는 run 기록에만, 19–20절).
- 학습: `rtf/status.json` 의 diverged 가 비어 있다 (발산 없음). code 확인 넷 (`v_pair_pp`, `v_tf_pp`, `v_ptc_rtf`, `v_block_mask`) 의 passed 가 모두 참이다. Engineer 의 값 V 는 PushT 기록 39절에서 통과했다 (Lab 의 알림).
- Designer 의 계산: `designer_calc/rtf_calc.py` (sha256 `7462536aafbe766d`), 출력 `designer_calc/rtf_calc.json` (`4b63ab17c8506d6d`). 구간은 16.3 의 법이다 (궤적 번호 0–20 의 21 개를 복원 추출, `default_rng(0)`, 10,000 번, 95 %). 2절에서 고친 대로 칸에 없는 궤적도 뽑기에 들어간다. 비어 있는 뽑기는 없었다. PT-C 와 D-eq 의 성공 수 (42, 36, 12, 5, 4, 0) 는 1절과 같다.
- 21.3 의 단서: `designer_calc/rtf_bias_calc.py` (`c0880d1b8dd4337b`), 출력 `rtf_bias_calc.json` (`4ee82628c1a4ab42`). `bias_raw.npz` 에서 `b_block` 과 MSE 를 다시 냈고 `bias_summary.json` 과 소수 넷째 자리까지 같다. `b_norm` 과 `m_open` 은 summary 의 값을 적는다 (Designer 의 식은 patch 평균과 k = 1 의 처리가 달라 0.01–0.05 차가 난다. 방향은 같다).
- 이 절을 쓰기 전에 본 값: Lab 의 message 에는 값이 없었다. Engineer 의 출력 (`5e7aee6f`) 과 봉인 읽기는 열지 않았다.

### 3.1 Success rates

| 칸 (쌍) | R-TF | PT-C | D-eq | Δ_TF = R-TF − PT-C [95 %] | 표시 | Δ_D = R-TF − D-eq [95 %] | 표시 |
|---|---|---|---|---|---|---|---|
| A (25 step, 50) | 0.64 (32/50) | 0.84 (42/50) | 0.72 (36/50) | −0.20 [−0.30, −0.09] | PT-C 가 높다 | −0.08 [−0.20, +0.06] | 가르지 못함 |
| B (50 step, 30) | 0.27 (8/30) | 0.40 (12/30) | 0.17 (5/30) | −0.13 [−0.31, +0.03] | 가르지 못함 | +0.10 [−0.07, +0.27] | 가르지 못함 |
| C (75 step, 20) | 0.00 (0/20) | 0.20 (4/20) | 0.00 (0/20) | −0.20 [−0.38, −0.05] | 표시 없음 | 0.00 [0.00, 0.00] | 표시 없음 |

- 붙임말: 상한 근처와 닿지 못함은 칸 A, B 어디에도 붙지 않는다.
- 칸 B 의 `R-TF 대 PT-C` 는 위 끝이 +0.03 이라 "PT-C 가 높다" 에 닿지 않았고, Δ 가 −0.13 이라 "다르지 않다" (|Δ| < 0.10) 도 아니다.
- 보조 양 (block 의 끝 자리 오차의 차, px, 양수면 R-TF 가 block 을 목표에서 더 멀리 남김):

| 칸 | R-TF − PT-C | R-TF − D-eq |
|---|---|---|
| A | +9.6 [+0.4, +18.9] | +11.2 [+2.0, +21.3] |
| B | +21.4 [+1.0, +43.3] | +19.2 [+1.2, +38.4] |
| C | +10.1 [−8.9, +28.9] | +17.6 [+0.4, +37.7] |

  - 칸 A, B 에서 두 견줌 모두 구간이 0 위에 있다. 성공 여부의 표시보다 이 양이 R-TF 의 약함을 더 뚜렷하게 보여 준다 (서술, 판정 밖).

### 3.2 Verdicts (21.2)

| 판정 | 결과 | 까닭 |
|---|---|---|
| H-tf-hold | 거짓 | 칸 A 의 `R-TF 대 PT-C` 표시가 "PT-C 가 높다" (거짓의 조건 둘째). `s_{R-TF}(A)` 0.64 는 0.50 을 넘는다 |
| H-plan-TF | 가르지 못함 | 칸 B 의 `R-TF 대 D-eq` 가 가르지 못함 (+0.10 [−0.07, +0.27]) |
| H-clear-TF | 가르지 못함 | 칸 A, B 의 `R-TF 대 D-eq` 가 모두 가르지 못함 |

- 칸 C (서술): R-TF 0/20, Δ_TF −0.20 [−0.38, −0.05]. PT-C 의 4 성공을 R-TF 는 하나도 내지 못했다.
- 판정 문장 (Lab 과 Paper 에 전할 문장): "PushT planning 에서 teacher forcing 으로 학습한 R-TF 는 같은 꼴과 같은 학습량의 PT-C 보다 가까운 목표 (칸 A, 25 step) 의 성공률이 낮았다: 0.64 (32/50) 대 0.84 (42/50), 차 −0.20 [−0.30, −0.09]. 먼 목표 (칸 B, 50 step) 는 0.27 (8/30) 대 0.40 (12/30), 차 −0.13 [−0.31, +0.03] 으로 가르지 못했고, 칸 C (75 step) 는 0/20 대 4/20 이었다. DINO-WM (D-eq) 과는 칸 A, B 모두 가르지 못했다 (seed 하나, 예비)."
- 교체에 대한 답 (21.0 의 물음): PushT planning 에서는 R-TF 가 PT-C 만큼 버티지 못했다. 이 시험으로는 PT-C 를 R-TF 로 바꿀 근거가 없다. seed 하나의 예비 결과이고 (한계 13), 학습 분포 안의 planning 에 대한 답이다 (한계 14).

### 3.3 Companion clue: in-range block size and latent bias (21.3, 서술)

`V-block-mask` 를 통과해 `b_block` 을 읽는다 (Engineer 의 눈 확인 포함, `checks/v_block_mask.json` 의 passed 참). 21 궤적, step 15 는 18 궤적이다.

| model step (env step) | R-TF | PT-C | D-eq | D-pub |
|---|---|---|---|---|
| T-block 면적 배 `exp(b_block)`, 1 (5) | 0.99 | 0.98 | 0.99 | 1.00 |
| 5 (25) | 0.84 | 0.75 | 0.94 | 0.99 |
| 10 (50) | 0.78 | 0.76 | 0.97 | 1.00 |
| 15 (75) | 0.71 | 0.79 | 1.00 | 1.01 |
| visual latent MSE, 1 (5) | 0.095 | 0.143 | 0.071 | 0.064 |
| 5 (25) | 0.507 | 0.381 | 0.368 | 0.221 |
| 10 (50) | 0.602 | 0.392 | 0.516 | 0.343 |
| 15 (75) | 0.721 | 0.412 | 0.604 | 0.408 |
| proprio latent MSE, 1 (5) | 0.0009 | 0.0056 | 0.0051 | 0.0019 |
| 10 (50) | 0.0209 | 0.0047 | 0.0668 | 0.0097 |
| 15 (75) | 0.0565 | 0.0085 | 0.1110 | 0.0162 |
| 움직임 비율 `m_open`, 구간 1–5 / 6–10 / 11–15 | 0.66 / 0.60 / 0.59 | 0.60 / 0.56 / 0.57 | 0.84 / 0.76 / 0.73 | 0.86 / 0.82 / 0.81 |

- R-TF 와 PT-C 는 둘 다 rollout 에서 T-block 을 작게 그린다 (25 step 부터 0.71–0.84 배). D-eq 와 D-pub 은 0.94–1.01 배다. cloth 에서 R-TF 가 범위 안 천을 크게 그린 방향 (1.01–1.06 배) 과 반대다. PushT 에서는 q, p 를 쓰는 두 행 모두 block 을 줄이므로, 이 치우침은 teacher forcing 만의 것이 아니다.
- R-TF 의 면적 배는 step 이 늘수록 계속 줄어 (0.84 → 0.78 → 0.71) 75 step 에서 PT-C (0.79) 보다 작다. PT-C 는 25 step 뒤로 0.75–0.79 에서 멈춘다.
- visual latent MSE 는 1 step 에서 R-TF 가 PT-C 보다 작고 (0.095 대 0.143), 25 step 부터 R-TF 가 크며 그 차가 커진다 (75 step 0.721 대 0.412). proprio 도 같은 꼴이다 (1 step 0.0009 대 0.0056, 75 step 0.0565 대 0.0085). cloth 긴 rollout (W2) 에서 R-TF 의 오차가 쌓인 꼴과 같은 쪽이다.
- latent norm 의 치우침 `b_norm` 은 네 행 모두 −0.03 … 0 이라 작다 (R-TF 75 step −0.029, PT-C −0.023).
- 움직임 비율은 R-TF 가 PT-C 보다 조금 크다 (0.59–0.66 대 0.56–0.60). 두 행 모두 D-eq 보다 덜 움직인다. 칸 B, C 의 실패를 "R-TF 가 덜 움직임" 으로 설명할 근거는 없다.

### 3.4 Predictions (21.6)

| # | Quantity | 예상 | 결과 |
|---|---|---|---|
| 9 | R-TF 학습이 발산하지 않는다 | 90 % | 맞음 |
| 10 | 칸 A 의 `R-TF 대 PT-C` 가 "다르지 않다" 나 "R-TF 가 높다" | 55 % | 틀림 (PT-C 가 높다) |
| 11 | 칸 B 의 `R-TF 대 PT-C` 가 "PT-C 가 높다" | 45 % | 틀림 (가르지 못함) |
| 12 | H-tf-hold 참 | 25 % | 틀림 (거짓) |
| 13 | visual latent MSE 가 1 step 은 R-TF < PT-C, 10 step 은 R-TF > PT-C | 65 % | 맞음 (0.095 대 0.143, 0.602 대 0.392) |
| 14 | H-plan-TF 참 | 25 % | 틀림 (가르지 못함) |

- 11 과 14 는 판정이 가르지 못함이고, 예상한 일이 일어나지 않았으므로 틀림으로 적는다 (17.2 의 법, Lab 의 알림).
- Designer 의 21.6 의 까닭은 먼 칸 B 에서 R-TF 가 무너지고 칸 A 는 비슷하리라 보았다. 값은 반대로 가까운 칸 A 에서 차가 갈렸고, 칸 B 는 episode 30 개의 문턱 (0.20) 에 닿지 않았다. 보조 양 (block 끝 오차) 은 칸 B 에서도 R-TF 가 나쁜 쪽에 있다.

### 3.5 Videos (21.4)

- 영상의 서술은 Analyst 의 분석 뒤에 새 절로 쓴다.

## 4 Comparison with the Analyst's sealed R-TF reading (2026-12-09T23:30:34 UTC)

- 연 것: `results/lab/analysis/pusht_planning_ptc/reading_pp_rtf.md` (sha256 `3dcb78ab`), 출력 `pp_rtf_read_v1_20261209T232646Z.json` (`9d99f57a`), 봉인 script `pp_rtf_read_v1.py` (`732e051b`). 3절이 lab-snap 952ac8fa 에 들어간 뒤에 열었다.
- 같은 것: 칸 A, B, C 의 세 행 성공 수와 비율, 네 견줌의 Δ 와 구간, 칸 A, B 의 표시, 칸 C 의 서술, block 끝 오차의 차 e 와 구간 여섯, H-tf-hold 거짓, H-plan-TF 가르지 못함, H-clear-TF 가르지 못함, 학습 발산 없음, open-loop 의 visual 과 proprio latent MSE (네 행, step 1, 5, 10, 15), 예측 9–14 의 결과.
- 다른 것: 없다.
- 봉인 읽기에만 있는 서술 (판정 밖): block 만 닿은 비율 (R-TF / PT-C / D-eq: A 0.64 / 0.84 / 0.78, B 0.27 / 0.40 / 0.30, C 0.15 / 0.20 / 0.10) 과 block 끝 오차의 행별 평균 (px). 21.2 의 붙임말 ("짧은 목표에서는 R-TF 가 높으나 …") 이 붙지 않는다는 줄은 3.2 와 같은 뜻이다.
- 3절에만 있는 서술: 21.3 의 범위 안 단서 (T-block 면적 배, `b_norm`, `m_open`). 봉인 script 는 이것을 읽지 않는다 (봉인 읽기의 한계 둘째).
- 3절의 값, 판정, 예측의 결과는 바뀌지 않는다.

## 5 Comparison with the Analyst's reading version b (21.3) (2026-12-09T23:32:46 UTC)

- 연 것: `results/lab/analysis/pusht_planning_ptc/reading_pp_rtf_b.md` (sha256 `9d8214a9`), 출력 `pp_rtf_bias_read_v1_20261209T233037Z.json` (`81f83086`), script `pp_rtf_bias_read_v1.py` (`25898400`). version b 는 4절의 판 (`3dcb78ab`) 에 21.3 절을 더했다. 그 밖의 숫자는 4절에서 견준 것과 같다.
- 같은 것: T-block 면적 배 (네 행, k = 1, 5, 10, 15), visual token norm 비 (`exp(b_norm)`), D-eq 와 D-pub 이 0.93–1.01 배이고 R-TF 와 PT-C 가 작게 그린다는 것, cloth 와 방향이 반대라는 것, PT-C 도 줄이므로 teacher forcing 에서 온 치우침으로 볼 수 없다는 읽기.
- 3.3 을 고쳐 읽는 곳 (Designer 의 쓰기가 구간 없이 점 값으로 말함):
  1. 3.3 의 "R-TF 의 면적 배는 … 75 step 에서 PT-C (0.79) 보다 작다" 는 점 값이다. R-TF − PT-C 의 log 면적 비는 k 11–15 에서 −0.032 [−0.188, +0.100] 이라 가르지 못한다. 갈리는 곳은 k 1–5 (+0.065 [+0.024, +0.110], R-TF 가 덜 줄임) 하나다.
  2. 3.3 의 "움직임 비율은 R-TF 가 PT-C 보다 조금 크다 (0.59–0.66 대 0.56–0.60)" 는 구간 평균의 차가 k = 1 (0.843 대 0.727) 에서 왔다. k = 5, 10, 15 에서는 두 행이 0.52–0.62 로 가르지 못한다. 두 행 모두 D-eq 와 D-pub 보다 덜 움직인다는 말은 바뀌지 않는다.
- 봉인 읽기에만 있고 3.3 에 더할 것:
  - proprio norm 비는 75 step 에서 R-TF 1.113 [1.032, 1.200], PT-C 0.980 [0.952, 1.009] 다. R-TF 의 proprio 평균 오차 벡터의 L2 는 0.011 → 0.475 로 커지고 (RMSE 대비 0.11 → 0.63), PT-C 는 0.055 → 0.105 다. 3.3 의 proprio MSE 의 꼴과 같은 쪽이다. R-TF 의 상태 예측은 길어질수록 한쪽으로 밀린다.
  - 면적은 복원 영상의 mask pixel 수다. 흐린 복원이 pixel 수를 줄인 것인지, model 이 block 을 작게 예측한 것인지는 이 양으로 가르지 못한다. 3.3 의 "작게 그린다" 는 이 뜻으로 읽는다. 조각난 mask 는 R-TF 가 4/105, 13/105, 13/98, PT-C 가 3/105, 5/105, 4/98 이고 빈 mask 는 없다.
  - Real 행 (실제 frame ÷ Enc-Dec) 은 0.99–1.00 이다.
- 3절의 판정 (H-tf-hold 거짓, H-plan-TF 와 H-clear-TF 가르지 못함) 과 예측의 결과는 바뀌지 않는다. 21.3 은 판정 밖이다.
- 영상 (21.4): 아직 없다. 21.4 는 서술이라 3절의 판정은 영상을 기다리지 않는다. 영상이 나오면 Analyst 의 분석 뒤에 새 절로 쓴다 (3.5).

## 6 Corrections from the Analyst's comparison (2026-12-09T23:36:15 UTC)

- 연 것: `results/lab/analysis/pusht_planning_ptc/result_compare_pp_rtf.md` (sha256 `13e62cf9`). 21.4 의 영상 절은 Engineer 가 report·영상 단계의 끝 확인과 읽기 version c (`09b9e879`) 의 text check 를 통과시킨 뒤에 새 절로 쓴다 (Lab 의 결정).
- Analyst 의 견줌: 3–5절의 칸 값, 구간, 판정, 예측의 결과는 봉인 읽기와 같다. 서술의 고칠 곳 넷을 Designer 가 `bias_raw.npz` 와 `bias_summary.json` 에서 다시 확인했고 넷 모두 맞다.

### 6.1 Corrections (서술, 판정과 예측에는 영향 없음)

1. 3.3 의 표, D-eq 의 25 step 면적 배는 0.93 (0.935) 으로 고친다. 3.3 에 적은 0.94 는 반올림 잘못이다. 3.3 의 "D-eq 와 D-pub 은 0.94–1.01 배" 는 "0.93–1.01 배" 로 읽는다.
2. 3.3 의 표, D-pub 의 `m_open` 구간 11–15 는 0.80 (0.805) 으로 고친다. 3.3 에 적은 0.81 은 반올림 잘못이다.
3. 5절의 첫째 고침 "갈리는 곳은 k 1–5 하나다" 는 구간 평균에 대한 말이다. step 하나로 보면 k = 5 의 R-TF − PT-C log 면적 비도 +0.110 [+0.018, +0.223] 으로 갈린다 (R-TF 가 덜 줄임). k 11–15 가 가르지 못한다는 말은 바뀌지 않는다.
4. 5절의 둘째 고침 "구간 평균의 차가 k = 1 에서 왔다" 는 "k = 1, 2, 3 에서 왔다" 로 읽는다. R-TF − PT-C 의 움직임 비율 차는 k = 1, 2, 3 에서 +0.116, +0.106, +0.078 이고 k = 4, 5 에서 +0.002, −0.012 다 (점 값). 구간 6–10 과 11–15 의 차는 구간이 0 을 품어 가르지 못한다.

- 3–5절의 글은 고치지 않는다. 위 넷은 그 자리를 이렇게 바꿔 읽는다는 뜻이다. 3절의 판정과 예측의 결과는 바뀌지 않는다.

## 7 Videos and failure counts (2026-12-09T23:45:00 UTC, 설계 21.4, 3.5 의 새 절, Engineer 의 끝 확인과 text check 뒤, 서술)

- 재료: 영상 `results/pusht_planning_ptc/videos_rtf_pusht_planning_ptc_rtf/` (`videos.json` `1b03aa94`, 목록 `PP_RTF_report.sha256` `e1800775`), Analyst 의 읽기 version c `results/lab/analysis/pusht_planning_ptc/reading_pp_rtf_c.md` (`09b9e879`) 의 21.4 절, 수를 센 script `pp_rtf_fail_count_v1.py` (`68a7de07`, 출력 `36e14549`). Engineer 가 report·영상 단계의 끝 확인과 읽기 b, c 와 견줌의 text check 를 통과시켰다 (PushT 기록 40–41절).
- Designer 는 영상을 따로 보지 않았다. MPC 반복의 누적 성공 수는 `plan.npz` 에서 확인했고, 아래 (a) 의 수는 script 의 조건 하나를 빼고 다시 세어 확인했다. 수는 모두 점 값이고 구간은 없다.

### 7.1 Failure counts

| 칸 (처음 block 거리 중앙값 px) | 행 | 실패 | block 이 20 px 도 안 움직임 | block 이 처음보다 목표에서 멀어짐 | agent 는 20 px 안, block 은 밖 | block 이동 거리 중앙값 px (모든 episode) |
|---|---|---|---|---|---|---|
| A (34) | R-TF | 18 | 2 | 9 | 17 | 42 |
| A | PT-C | 8 | 2 | 2 | 8 | 35 |
| B (48) | R-TF | 22 | 1 | 12 | 17 | 66 |
| B | PT-C | 18 | 2 | 7 | 16 | 43 |
| C (85) | R-TF | 20 | 1 | 8 | 5 | 82 |
| C | PT-C | 16 | 1 | 6 | 14 | 63 |

- "block 이 20 px 도 안 움직임" 은 block 이 목표에서 20 px 이상 떨어져 시작한 실패만 센다 (Engineer 의 말). 이 조건을 빼면 칸 A 의 R-TF 는 3 이고 다른 칸은 같다.
- R-TF 의 실패 가운데 block 을 거의 움직이지 않은 것은 칸마다 1–3 개다. 대부분의 실패는 block 을 움직였으나 목표에 놓지 못했다. block 의 이동 거리 중앙값은 칸 B, C 에서 R-TF 가 PT-C 보다 크다 (66 대 43, 82 대 63 px). 3.3 의 "덜 움직임으로 설명할 근거가 없다" 와 같은 쪽이다.
- "agent 만 목표 자리로 가고 block 이 남는" 꼴은 R-TF 만의 것으로 볼 수 없다. PT-C 의 실패에도 많다 (칸 B 는 R-TF 17/22, PT-C 16/18).

### 7.2 MPC iterations and the one split episode

- MPC 반복에 따른 누적 성공 수: 칸 B 는 R-TF 2 → 6 → 8, PT-C 9 → 12 → 12. 칸 C 는 R-TF 0 → 0, PT-C 3 → 4.
- 칸 B 에서 R-TF 는 첫 반복의 성공이 적고, 뒤 반복에서 6 개가 더 성공했으나 첫 반복의 차를 다 줄이지 못했다. R-TF 의 약함은 첫 계획 (horizon 10 의 긴 rollout 만으로 정하는 단계) 에서 가장 크게 나타난다. 3.3 의 "R-TF 의 오차는 step 과 함께 커진다" 와 맞는 꼴이지만, 그것이 까닭인지는 이 시험으로 가르지 못한다.
- 영상에 든 episode (A 12, B 12, C 8) 가운데 칸 B, C 에서 두 행의 성패가 갈리는 것은 `B_ep07` 하나다 (칸 C 의 갈리는 episode 10, 12, 14, 15 는 영상 밖이다). PT-C 는 block 을 목표까지 밀었고, R-TF 는 초반에 block 을 밀다가 영상의 앞 3 분의 1 뒤로 block 이 남고 agent 만 움직였다 (Analyst 의 관찰, episode 하나).

### 7.3 Note on 3.3: proprio MSE at 5 steps

- 3.3 의 표에서 proprio latent MSE 의 5 step (25 env step) 줄이 빠졌다 (Engineer 의 말). 값은 R-TF 0.0058, PT-C 0.0042, D-eq 0.0265, D-pub 0.0039 다 (`rtf_bias_calc.json` 과 같다). 5 step 에서 R-TF 는 PT-C 보다 조금 크고, 10 step (0.0209 대 0.0047) 부터 차가 커진다. 3.3 의 "proprio 도 같은 꼴이다" 는 바뀌지 않는다.
- 3절의 판정과 예측의 결과는 바뀌지 않는다. 21.4 는 판정 밖이다.

## Record

- 2026-12-08T12:15:44 UTC: 1절을 썼다 (H-plan 참, H-clear 참, seed 하나. Designer 의 계산 pp_calc.py. 봉인 읽기를 열기 전).
- 2026-12-08T12:17:57 UTC: 2절을 썼다 (봉인 읽기와 견줌: 값, 표시, 판정이 같음. 칸 C 의 구간은 16.3 의 법으로 고침 (Designer 의 계산의 잘못, 판정 밖). 앞 판은 sha256 `c5d045e1cffc8300`).
- 2026-12-09T23:28:51 UTC: 3절을 썼다 (R-TF, 설계 21절: H-tf-hold 거짓 (칸 A 에서 PT-C 가 높다, −0.20 [−0.30, −0.09]), H-plan-TF 가르지 못함, H-clear-TF 가르지 못함, 칸 C 0/20. 범위 안 단서: R-TF 와 PT-C 모두 T-block 을 작게 그림, R-TF 의 오차는 step 과 함께 커짐. 예측 9, 13 맞음, 10, 11, 12, 14 틀림. Designer 의 계산 rtf_calc.py, rtf_bias_calc.py. 봉인 읽기를 열기 전). 앞 판은 sha256 `f48f8f610c24b526` 다.
- 2026-12-09T23:30:34 UTC: 4절을 썼다 (Analyst 의 봉인 R-TF 읽기와 견줌: 값, 표시, 판정, 예측이 모두 같음. 봉인 읽기에만 있는 서술 둘, 3절에만 있는 범위 안 단서). 앞 판은 sha256 `af4657d9568db3b6` 다.
- 2026-12-09T23:32:46 UTC: 5절을 썼다 (Analyst 의 읽기 version b 의 21.3 과 견줌: 면적 배와 norm 비는 같음. 3.3 의 점 값 말 둘 (75 step 의 면적, 움직임 비율의 차) 을 구간으로 고쳐 읽음, proprio norm 비와 mask 면적의 뜻을 더함. 판정과 예측은 바뀌지 않음. 영상은 기다리지 않음). 앞 판은 sha256 `6f63622084994e65` 다.
- 2026-12-09T23:36:15 UTC: 6절을 더했다 (Analyst 의 견줌 13e62cf9 에서 온 서술의 고침 넷: 3.3 의 반올림 둘 (D-eq 25 step 면적 0.93, D-pub m_open 11–15 0.80), 5절의 말 둘 (k = 5 의 면적 차도 갈림, 움직임 차는 k = 1–3 에서 옴). Designer 가 raw 값으로 확인. 3–5절의 글, 판정, 예측은 바뀌지 않음. 영상 절은 Engineer 의 확인 뒤). 앞 판은 sha256 `30a92adfc811279f` 다.
- 2026-12-09T23:45:00 UTC: 7절을 더했다 (21.4 영상과 실패 수: R-TF 의 실패는 대부분 block 을 움직였으나 목표에 놓지 못함, 칸 B 의 첫 MPC 반복 2 대 9, 갈리는 영상 episode 는 B_ep07 하나. Engineer 의 말 둘: 20 px 세기의 조건 (없으면 칸 A R-TF 3), 3.3 에서 빠진 5 step proprio MSE 줄. Engineer 의 끝 확인과 text check 뒤 (PushT 기록 40–41절). 판정과 예측은 바뀌지 않음). 앞 판은 sha256 `d7eff97112a2f188` 다.
