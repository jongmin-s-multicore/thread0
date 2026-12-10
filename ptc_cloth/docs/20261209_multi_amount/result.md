# Multi-amount training on sand_sim and water_sim: result

- 설계: `design.md` (35절까지, sha256 `920c31b663498a1f`). 판정은 4.4, 표시는 4.3, gate 는 4.2, 창은 12.2, 마감과 decoder 는 14.2, 23, 34, 35절이다.
- 이 file 은 뒤에 덧붙이기만 한다. 1절은 sand_sim 의 판정 (봉인 읽기를 열기 전), 2절은 봉인 읽기와의 견줌이다. water_sim 은 마감 뒤 (14.2) 라 끝나면 새 절로 쓴다.

## Note: what was seen before this file

- Designer 는 1절을 쓰기 전에 Coder1 의 report (`runs/multi_amount/sand/report/tables.md`, `values.json`; `ma_report_v4.py` 를 부르는 `run_ma_eval_v6.sh`, 설계 33절까지로 Engineer 의 V 통과, 봉인 reader 와 가짜 입력에서 같은 판정) 를 읽었다. 이 report 는 통과한 측정 code 의 출력이다. Lab 과 Analyst 의 message 에는 file 이름과 sha 만 있었다. 봉인 읽기 (`analysis/multi_amount/reading_sand.md`, `ma_read_20261209T024129Z.json`) 는 이 file 이 lab-snap 에 들어간 뒤에 연다.
- 생성 단계에서 본 사실: Coder0 이 센 3.0 배의 시작 겹침 (판과 모래 알갱이) 은 최대 8 알갱이이고 10 이상인 episode 는 없었다 (목록 sha `5d1cf895`).

## 1 sand_sim: H-width and H-model (2026-12-09T02:44:06 UTC, 봉인 읽기를 열기 전)

### 1.0 Sentences for Paper (seed 하나, 예비, PyFleX 로 만든 sand_sim)

- H-width (DINO-WM): 참. "sand_sim 에서 양 셋 (0.75, 1.0, 1.5) 으로 학습한 DINO-WM 은 한 양 (1.0) 으로 학습한 DINO-WM 보다 2 배 모래의 양을 더 지킨다 (덜 옮긴다)." 2.0 배 W1 의 R̄ 은 multi 0.840, single 0.540, D +0.300 [+0.273, +0.329].
- H-width (PT-C): 참. 같은 문장을 PT-C 로. multi 0.908, single 0.656, D +0.252 [+0.232, +0.274].
- H-model: 가르지 못함. PT-C multi 0.908 대 DINO-WM multi 0.840, D +0.068 [+0.057, +0.080]. PT-C 쪽이나 문턱 0.10 에 닿지 않는다.
- 말 (서술): 학습 양을 셋으로 넓히면 두 model 모두 범위 밖 2 배 모래의 양 차를 0.54–0.66 에서 0.84–0.91 로 더 지켰다. 양 셋으로 학습한 두 model 사이의 차는 작다 (0.07). cloth mid4 와 같이 학습 범위를 넓히는 것이 model 의 종류를 바꾸는 것보다 더 큰 차를 냈다.

### 1.1 Gate, decoder, deadline

| 행 | gate (checkpoint) | G1 | G2 (e 의 최대) | G3 (E1) |
|---|---|---|---|---|
| DINO-WM multi | 2 / 2 | 0.994–0.998 | 0.035 | 0.319–0.342 |
| DINO-WM single | 2 / 2 | 0.995 | 0.032 | 0.306–0.310 |
| PT-C multi | 5 / 5 | 0.994–0.998 | 0.005 | 0.684–0.706 |
| PT-C single | 5 / 5 | 0.995 | 0.007 | 0.685–0.687 |

- G1–G3 는 4.2 와 28–31절대로 행이 학습한 양마다 냈다. 네 행 모두 gate 를 넘었다.
- V-read (Enc-Dec ÷ 실제, 양마다): 0.993–1.003. 작은 차의 규칙과 P_EncDec 0 의 규칙 (27절) 으로 뺀 step 은 없다. 도구 양 (28–31, 33절) 도 없다.
- 측정 decoder (23, 34, 35절): `decoder/vdecode_v2.json` 은 passed, utc 2026-12-09T01:58:26Z 로 03:00Z 안이다. 첫 `vdecode.json` (01:50:01Z, bit 같음의 문턱) 은 28 칸 가운데 a125 single 의 한 칸에서 넘지 못했다 (55 frame 가운데 1 frame 의 1 pixel, 34절의 사실). 35절대로 판정에 쓰지 않고 여기 적는다.
- 학습 끝: DINO-WM multi 2026-12-08T18:12Z, single 19:37Z, PT-C multi 23:36Z, single 2026-12-09T00:02Z. 평가는 02:39Z 에 끝났다. 모두 04:00Z 안 (14.2).

### 1.2 R̄ (rollout, W1 = k 1–9) and marks

| 양 | DINO-WM multi | DINO-WM single | PT-C multi | PT-C single |
|---|---|---|---|---|
| 0.5 (범위 밖, 서술) | 0.832 | 0.548 | 0.928 | 0.643 |
| 1.25 (범위 안, 학습에 없음, 서술) | 1.015 | 0.422 | 0.972 | 0.603 |
| 2.0 (판정) | 0.840 | 0.540 | 0.908 | 0.656 |
| 3.0 (먼 양, 서술) | 0.813 | 0.576 | 0.896 | 0.693 |

| 견줌 (2.0 배, W1) | D [95 %] | 표시 | 판정 |
|---|---|---|---|
| DINO-WM multi − single | +0.300 [+0.273, +0.329] | multi 가 더 지킨다 | H-width (DINO-WM) 참 |
| PT-C multi − single | +0.252 [+0.232, +0.274] | multi 가 더 지킨다 | H-width (PT-C) 참 |
| PT-C multi − DINO-WM multi | +0.068 [+0.057, +0.080] | 가르지 못함 | H-model 가르지 못함 |

- 서술 칸: H-width 의 두 견줌은 0.5, 0.75, 1.25, 1.5, 3.0 배에서도 모두 "multi 가 더 지킨다" 다. H-model 은 0.75, 1.25, 1.5 배에서 다르지 않다, 0.5 와 3.0 배에서 가르지 못함이다. single 끼리 (PT-C − DINO-WM) 는 0.5 배를 빼고 "PT-C 가 더 지킨다" (+0.116 … +0.181) 다.
- rollout 양 오차 e (W1, 서술): multi 는 범위 밖에서도 작다 (2.0 배 DINO-WM 0.052, PT-C 0.035). single 은 크다 (0.179, 0.141).

### 1.3 Longer windows (12.2, 서술)

- G-long: DINO-WM multi 의 W3 는 두 checkpoint 가운데 하나만 넘어 (e 0.225, 0.121) W3 의 DINO-WM multi 칸은 읽지 않는다. 다른 행과 창은 넘었다.
- 2.0 배 W2: multi 는 DINO-WM 0.731, PT-C 0.808 로 남고, single 은 0.209, 0.358 로 떨어진다. H-width 의 두 견줌은 W2 에서도 "multi 가 더 지킨다" (+0.522, +0.450), H-model 은 가르지 못함 (+0.077).
- 2.0 배 W3: PT-C multi 0.660, PT-C single 0.194 ("multi 가 더 지킨다", +0.466). DINO-WM 쪽과 H-model 은 DINO-WM multi 의 G-long 으로 읽지 않는다.
- 화면 끝 (18절): 3.0 배의 W2, W3 는 화면 끝에 닿은 모래가 많다 (비 0.938, 1.000). 그 칸의 서술에 이 단서를 붙인다. W1 의 2.0 배와 1.0 배는 0 이라 판정 문장에는 붙지 않는다.

### 1.4 Token quantities (23절, decoder 없는 서술)

| 2.0 배, W1 | DINO-WM multi | DINO-WM single | PT-C multi | PT-C single |
|---|---|---|---|---|
| token retention | 0.876 | 0.663 | 0.892 | 0.647 |
| one step E1 | 0.438 | 0.582 | 0.752 | 0.807 |
| rollout token 오차 | 0.471 | 0.734 | 0.503 | 0.796 |

- token retention 은 pixel R̄ 과 같은 쪽이다 (multi 가 single 보다 크고, 두 multi 는 비슷함). W3 에서는 모든 행이 0.08–0.50 으로 떨어진다.
- one step E1 은 PT-C 가 DINO-WM 보다 크다 (모든 양, 학습 양에서도 0.68–0.71 대 0.31–0.34). 그래도 rollout 의 양 차는 PT-C 가 같거나 더 지킨다.

### 1.5 Predictions read here

| # | Quantity | 예상 | 결과 |
|---|---|---|---|
| 1 | sand_sim 의 네 행이 모두 gate 를 넘는다 | 55 % | 맞음 |
| 3 | sand_sim H-width (DINO-WM) 참 | 45 % | 맞음 |
| 4 | sand_sim H-width (PT-C) 참 | 40 % | 맞음 |
| 5 | sand_sim H-model 참 | 25 % | 틀림 (가르지 못함) |
| 8 | sand_sim 의 먼 양이 3.0 으로 만들어진다 | 40 % | 맞음 |

- 2, 6, 7 (water_sim) 은 마감 뒤다.

### 1.6 Files

- report: `runs/multi_amount/sand/report/values.json`, `tables.md` (Coder1, 02:39:20Z). 평가 목록 aad205de (Lab 이 전함).
- Designer 의 계산: `designer_calc/sand_verdict_calc.py` (sha256 `ebcb92a1484e1898`), 출력 `sand_verdict_calc.json` (`3c0ec8eebd6ec6bf`). report 의 D 와 구간에 4.3 의 표와 4.4 의 판정을 다시 적용했고, decoder 와 학습 끝의 시각을 확인했다. report 의 판정과 같다.

## 2 Comparison of 1 with the sealed reading of sand_sim, and a correction to 1.0 (2026-12-09T02:46:22 UTC)

- 연 것: `results/lab/analysis/multi_amount/reading_sand.md` (sha256 `86ce512cb4f33afc`), 출력 `ma_read_20261209T024129Z.json` (`5e1552d8ed4ebf05`, ma_read_v5). 1절이 lab-snap efe05f1b (02:45:47Z) 에 들어간 뒤에 열었다.
- 같은 것: 네 행의 gate (2 / 2, 2 / 2, 5 / 5, 5 / 5), G1, V-read, 도구 칸과 P_EncDec 0 step 없음, 측정 decoder (vdecode_v2 passed 01:58:26Z, 첫 V-decode 는 서술), DINO-WM multi 의 W3 G-long 실패 (e14 0.225), 여섯 양과 세 창의 R̄, 세 판정의 D, 구간, 표시와 판정 (H-width 두 model 참, H-model 가르지 못함), H-model 의 서술 칸, 화면 끝의 단서 (3.0 배 W2, W3 의 서술만), 예측 1, 3, 4, 8 맞음.
- 봉인 문장 (Paper 에 쓴다): 세 판정 문장 끝에 긴 창의 표시가 붙는다. H-width (DINO-WM) 와 H-model 은 "25 step 까지는 <multi 가 더 지킨다 / 가르지 못함>, 50 step 까지는 읽지 않음 (범위 안 gate, W3)", H-width (PT-C) 는 "25 step 까지는 multi 가 더 지킨다, 50 step 까지는 multi 가 더 지킨다". 1.3 의 값과 같다. 1.0 의 문장에는 이 꼬리가 없었다.
- 예측 5: 봉인 기록은 "가르지 못함", 1.5 는 "틀림 (가르지 못함)" 이다. 가설이 가르지 못함이라 참이 아닌 경우이고, LDR 의 예측 6, 7 과 같은 꼴로 "틀림 (가르지 못함)" 으로 읽는다. Analyst 의 기록 꼴과 맞출지는 Lab 이 정한다.
- 봉인 읽기에만 있는 것 (서술): H-model 의 0.5 배 W2 (+0.148) 와 3.0 배 W2 (+0.152) 가 "PT-C 가 더 지킨다". single 끼리는 세 창 18 칸 가운데 16 칸이 "PT-C 가 더 지킨다" 다.

### 2.1 Correction to the narrative line of 1.0 (Designer 의 잘못)

- 1.0 의 마지막 줄 "cloth mid4 와 같이 학습 범위를 넓히는 것이 model 의 종류를 바꾸는 것보다 더 큰 차를 냈다" 는 cloth mid4 와 맞지 않는다. cloth mid4 에서는 양 넷으로 학습한 두 model 사이의 차가 컸다 (2.00 배 u: PT-C 0.132, DINO-WM 0.361, 기전 result 19.1). sand_sim 의 양 셋 학습에서는 두 model 의 차가 2.0 배 W1 에서 0.068 로 작다.
- 바꿔 읽는 줄: "sand_sim 에서는 학습 양을 셋으로 넓히는 것이 두 model 모두에서 범위 밖 2 배 모래의 양을 더 지키게 했다 (0.54–0.66 에서 0.84–0.91). 양 셋으로 학습한 두 model 사이의 차는 작다 (0.07, 가르지 못함). cloth mid4 에서 양 넷으로 학습한 PT-C 와 DINO-WM 의 차가 컸던 것과는 다르다 (seed 하나, 예비)."

## 3 Plate contact in the sand_sim test episodes (설계 41절, 서술) (2026-12-09T08:56:52 UTC, 봉인 읽기를 열기 전)

- 노출: Analyst 의 message 에는 file 이름과 sha 만 있었다. 아래 값은 통과한 접촉 출력 `runs/sand_sim/contact_count/contact_sand_sim_test_v2.json` (sha256 `9f4daeec773dcd82`, `sand_acwm_match` 31절의 규칙: δ 0.1, 넓이 ≥ 0.02, 접촉 episode = 접촉 frame ≥ 3) 에서 읽었다. 봉인 읽기 (`analysis/multi_amount/reading_contact.md`, `ma_contact_20261209T085204Z.json`) 는 이 절이 lab-snap 에 들어간 뒤에 연다.

### 3.0 Caveat check (41절)

- 41절의 단서 조건: 1.0 배나 2.0 배의 W1 (원본 frame 20–60) 에서 접촉 episode 비 E_c 가 0.80 아래이면 H-width 와 H-model 문장에 단서를 붙인다.
- 결과: 1.0 배 W1 의 E_c 는 1.000 (50 / 50), 2.0 배 W1 의 E_c 는 1.000 (50 / 50) 이다. 일곱 시험 양 모두에서 W1 과 전체 episode 의 E_c 가 1.000 이다.
- 41절의 단서가 붙지 않는다. 비접촉 episode 가 0 개라 접촉과 비접촉을 나눈 R̄ 은 따로 내지 않는다. 1–2절의 H-width, H-model 판정과 문장은 바뀌지 않는다.

### 3.1 Values by amount (각 50 episode)

| 양 | W1 E_c | W1 F_c | 전체 E_c | 전체 F_c | 입자 규칙 W1 E_c (≥ 10) | V-push 닿음 비 평균 | pixel 대 입자 frame 일치 비 |
|---|---|---|---|---|---|---|---|
| 0.50 배 | 1.000 | 0.967 | 1.000 | 0.747 | 1.000 | 0.931 | 0.807 |
| 0.75 배 | 1.000 | 0.992 | 1.000 | 0.807 | 1.000 | 0.941 | 0.860 |
| 1.00 배 | 1.000 | 0.996 | 1.000 | 0.848 | 1.000 | 0.948 | 0.896 |
| 1.25 배 | 1.000 | 0.992 | 1.000 | 0.872 | 1.000 | 0.954 | 0.915 |
| 1.50 배 | 1.000 | 0.999 | 1.000 | 0.919 | 1.000 | 0.958 | 0.957 |
| 2.00 배 | 1.000 | 1.000 | 1.000 | 0.939 | 1.000 | 0.963 | 0.973 |
| 3.00 배 | 1.000 | 1.000 | 1.000 | 0.969 | 1.000 | 0.974 | 0.984 |

- pixel 규칙과 입자 규칙 (≥ 10) 의 frame 일치 비는 모든 양에서 0.80 을 넘는다 (0.807–0.984).
- 민감도 (서술): δ = 0.05, 넓이 ≥ 0.02 에서도 일곱 양 모두 전체 E_c 는 1.000 이다 (F_c 0.527–0.877).

## 4 Comparison of 3 with the sealed contact reading of sand_sim (2026-12-09T08:58:38 UTC)

- 연 것: `results/lab/analysis/multi_amount/reading_contact.md` (sha256 `82f531cde0b22f43`), 출력 `ma_contact_20261209T085204Z.json` (`bf635be5a91edc64`, `ma_contact_v1`). 3절이 lab-snap 76b36252 (08:57:57Z) 에 들어간 뒤에 열었다.
- 같은 것: 일곱 양 모두 W1 의 E_c = 1.000 (50 / 50), W1 의 F_c (0.967–1.000), 입자 규칙 E_c = 1.000, pixel 대 입자 frame 일치 비 (0.807–0.984, 모두 0.80 이상), 41절의 단서가 붙지 않음, 1–2절의 H-width·H-model 판정과 봉인 문장이 바뀌지 않음, 비접촉 episode 가 0 개라 접촉 R̄ 이 전체 W1 R̄ 과 같음.
- 봉인 읽기에만 있는 것 (서술): W1 의 E_c 와 F_c 의 표준 오차, 접촉 R̄ 표 (Real = 1 과 함께, 비접촉 없음). 3절에만 있는 것: 전체 276 frame 의 F_c, V-push 닿음 비, δ = 0.05 민감도.
- 다른 것은 없다.

## 5 sand_sim with two seeds: H-width and H-model (설계 36.2) (2026-12-09T11:45:32 UTC, 봉인 읽기를 열기 전)

- 노출: Analyst 의 message 에는 file 이름과 sha 만 있었다. 아래 값은 두 seed report `runs/multi_amount/sand/report_seeds/values.json` (sha256 `3c6a4be0dc02b009`, Coder1 `ma_report_seeds`) 에서 Designer 가 따로 냈다. 표시는 36.2 의 seed 조건을 이 절의 계산 (`designer_calc/sand_two_seed_calc.py`, sha256 `a20616c7b8f3f5cd`, 출력 `sand_two_seed_calc.json`) 에서 다시 적용했다. 봉인 읽기 (`analysis/multi_amount/reading_sand_s1.md`, `ma_read_v6_sand_s1_20261209T113806Z.json`) 는 이 절이 lab-snap 에 들어간 뒤에 연다.
- seed 1 의 평가와 두 seed report 는 Engineer 의 값 V 를 넘었다 (`shared/engineer/20261209_multi_amount.md` 57절, sha256 `77ec8990f530`, 목록 `56de474d`).

### 5.0 Sentences for Paper (두 seed, PyFleX 로 만든 sand_sim)

- H-width (DINO-WM): 참 (두 seed). "sand_sim 에서 양 셋 (0.75, 1.0, 1.5) 으로 학습한 DINO-WM 은 한 양 (1.0) 으로 학습한 DINO-WM 보다 2 배 모래의 양을 더 지킨다 (덜 옮긴다)." 2.0 배 W1 의 R̄ 은 multi 0.841 (seed 0.840, 0.842), single 0.539 (0.540, 0.539), D +0.302 [+0.279, +0.327].
- H-width (PT-C): 참 (두 seed). multi 0.909 (0.908, 0.911), single 0.641 (0.656, 0.626), D +0.269 [+0.249, +0.290].
- H-model: 가르지 못함 (두 seed). PT-C multi 0.909 대 DINO-WM multi 0.841, D +0.068 [+0.058, +0.080]. 두 seed 모두 PT-C 쪽이나 문턱 0.10 에 닿지 않는다.
- seed 0 의 판정 (1–2절) 과 같다. 1절의 seed 0 판정은 지우지 않는다.
- 41절의 접촉 단서를 붙이지 않는다. 시험 episode 가 seed 0 과 같고, 3절에서 모든 양의 W1 E_c 가 1.000 이다.

### 5.1 Gate (seed 1)

| 행 | gate (checkpoint) |
|---|---|
| DINO-WM multi | 2 / 2 |
| DINO-WM single | 2 / 2 |
| PT-C multi | 5 / 5 |
| PT-C single | 5 / 5 |

- 네 행의 seed 1 이 모두 gate 를 넘었다. 도구 양 (28–31, 33절) 과 P_EncDec 0 으로 뺀 step 은 없다.
- V-read (seed 1, 양마다): 0.993–1.003.
- 학습 끝 (seed 1): DINO-WM 두 행 2026-12-09T04:06–04:07Z, PT-C 두 행 09:29–09:31Z. 14.2 의 마감 줄은 36.0 대로 쓰지 않는다.

### 5.2 Two-seed marks (W1, R̄ 은 seed 평균, D [95 %])

| 견줌 | 2.0 배 (판정) | 3.0 배 | 0.5 배 | 1.25 배 |
|---|---|---|---|---|
| H-width (DINO-WM) | +0.302 [+0.279, +0.327] 더 지킨다 | +0.230 더 지킨다 | +0.284 더 지킨다 | +0.589 더 지킨다 |
| H-width (PT-C) | +0.269 [+0.249, +0.290] 더 지킨다 | +0.215 더 지킨다 | +0.299 더 지킨다 | +0.382 더 지킨다 |
| H-model | +0.068 [+0.058, +0.080] 가르지 못함 | +0.093 가르지 못함 | +0.083 가르지 못함 | −0.033 다르지 않다 |
| single 끼리 (PT-C − DINO-WM, 서술) | +0.102 [+0.088, +0.117] PT-C 가 더 지킨다 | +0.108 더 지킨다 | +0.068 가르지 못함 | +0.174 더 지킨다 |

- "더 지킨다" 칸은 모두 36.2 의 seed 조건 (X 의 작은 seed 값 > Y 의 큰 seed 값) 을 넘었다.
- 0.75 배와 1.5 배는 multi 의 학습 양이라 서술이다. H-model 은 두 양 모두 "다르지 않다" 다 (+0.033, −0.002).

### 5.3 Long windows (서술, G-long 은 seed 마다)

- G-long: seed 0 의 DINO-WM multi 가 W3 에서 넘지 못했다 (1절과 같음). 나머지 열다섯 칸 (두 seed × 네 행 × W2, W3) 은 모두 넘었다. W3 의 DINO-WM multi 값은 seed 1 하나다.
- 2.0 배 W2: H-width (DINO-WM) +0.536, H-width (PT-C) +0.443, H-model +0.056 (가르지 못함), single 끼리 +0.149.
- 2.0 배 W3: H-width (DINO-WM) +0.468 (multi 는 seed 1 하나), H-width (PT-C) +0.387, H-model +0.110 (DINO-WM multi 는 seed 1 하나, 서술), single 끼리 +0.191.

### 5.4 Predictions 9–12 (36.4)

| # | 예상 | 결과 |
|---|---|---|
| 9 | seed 1 의 네 행이 모두 gate 를 넘는다 (80 %) | 맞음 |
| 10 | 두 seed 의 H-width (DINO-WM) 참 (75 %) | 맞음 |
| 11 | 두 seed 의 H-width (PT-C) 참 (75 %) | 맞음 |
| 12 | 두 seed 의 H-model 참 (15 %) | 틀림 (가르지 못함) |

## 6 Comparison of 5 with the sealed two-seed reading of sand_sim (2026-12-09T11:46:21 UTC)

- 연 것: `results/lab/analysis/multi_amount/reading_sand_s1.md` (sha256 `a74044d616e73b15`), 출력 `ma_read_v6_sand_s1_20261209T113806Z.json` (`d75711304dbfd641`, ma_read_v6), `predictions.md` (`e77f5ec85e3da8df`). 5절이 lab-snap 7a4d0cf4 (11:46:01Z) 에 들어간 뒤에 열었다.
- 같은 것: seed 1 의 네 행 gate (2 / 2, 5 / 5), V-read (0.993–1.003), 도구 칸과 P_EncDec 0 의 step 없음, 2.0 배 W1 의 seed 별 R̄ 과 seed 평균, 세 판정의 D 와 구간 (H-width (DINO-WM) +0.302 [+0.279, +0.327] 참, H-width (PT-C) +0.269 [+0.249, +0.290] 참, H-model +0.068 [+0.058, +0.080] 가르지 못함), 두 seed 조건, G-long (seed 0 의 DINO-WM multi 만 W3 에서 넘지 못함, 그 칸은 seed 1 하나), W2 와 W3 의 D, single 끼리의 2.0 배 D, 0.5 배 W1 의 single 끼리 가르지 못함, 예측 9–11 맞음과 12 틀림.
- 봉인 문장 (Paper 에 쓴다): 세 판정에 "(두 seed; S 판 (설계 1.4, 한계 3))" 과 긴 창 꼬리가 붙는다. H-width 두 model 은 "25 step 까지는 multi 가 더 지킨다, 50 step 까지는 multi 가 더 지킨다", H-model 은 "25 step 까지는 가르지 못함, 50 step 까지는 PT-C 가 더 지킨다" 다. 5.0 의 문장과 판정이 같고, 꼬리는 2절의 법대로 봉인 문장을 쓴다.
- 봉인 읽기에만 있는 것 (서술): 모든 양과 창의 R̄ 표, H-model 의 1.25 배 W2 와 W3 가 "PT-C 가 덜 지킨다" 인 것 (multi 의 학습 범위 안), G-long 의 최대 e, 화면 끝 비 (3.0 배 W2, W3 만 0 이 아님, 단서 규칙 밖).
- 봉인 읽기의 주의 줄 ("Engineer 의 평가 끝 확인은 아직") 은 Engineer 57절 (`77ec8990f530`) 의 값 V 통과로 풀렸다. 입력은 바뀌지 않았다 (목록 `56de474d`).
- 다른 것은 없다.

## 7 sand_sim PT-C-TF single: H-TF-sand (single) and H-TF-hold-sand (single) (설계 38–42절) (2026-12-09T12:30:42 UTC, 봉인 읽기를 열기 전)

- 노출: Analyst 와 Lab 의 message 에는 file 이름과 sha 만 있었다. 아래 값은 Coder1 의 report `runs/multi_amount/sand/report_tf_single_only/values.json` (sha256 `942b0381f5282c39`, 평가 출력 목록 `be38de38`) 에서 Designer 가 따로 냈다. 표시와 단서를 이 절의 계산 (`designer_calc/tf_single_calc.py`, sha256 `0db04b1a7c42ffa6`, 출력 `tf_single_calc.json`) 에서 38–42절대로 다시 냈다. 봉인 읽기는 이 절이 lab-snap 에 들어간 뒤에 연다.
- PT-C-TF single 의 평가 끝과 값은 Engineer 의 V 를 넘었다 (`shared/engineer/20261209_multi_amount.md` 62절, sha256 `17e66f732b04`, 목록 `be38de38`).
- PT-C-TF multi 는 host1 에서 학습 중이다 (오늘 마감 밖, Engineer 61절). H-TF-sand (multi), H-width-TF 와 예측 13, 14, 16, 18 은 이 절에서 읽지 않고, multi 가 끝나면 새 절로 쓴다.

### 7.0 Sentences for Paper (seed 하나, 예비, PyFleX 로 만든 sand_sim)

- H-TF-sand (single): 참. "sand_sim 에서 teacher forcing 으로 학습한 PT-C (한 양) 는 rollout loss 로 학습한 PT-C (한 양) 와 견주어 2 배 모래의 양을 더 지킨다 (seed 하나, 예비)." 2.0 배 W1 의 R̄ 은 PT-C-TF single 0.788, PT-C single 0.656, D +0.132 [+0.106, +0.160].
- H-TF-hold-sand (single): 참 (W1 유지).
- 38.3 의 두 단서를 붙이지 않는다. b: PT-C-TF single 의 학습 양 (1.0 배) W1 b 는 −0.049 (0.95 배, 작게 그림) 로 0 보다 작다. m: PT-C-TF single 의 m(W1) 은 2.0 배 0.513, 1.0 배 0.544 로 0.5 위다.
- 42.1 의 W2 줄을 붙이지 않는다. PT-C-TF single 은 W2 의 G-long 을 넘었다 (e 0.172–0.177 ≤ 0.20).
- 41절의 접촉 단서를 붙이지 않는다 (시험 episode 가 같고 3절에서 W1 E_c 1.000).

### 7.1 Gate and long windows

| 행 | gate (checkpoint) | G-long W2 | G-long W3 |
|---|---|---|---|
| PT-C-TF single | 5 / 5 | 넘음 (e 0.172–0.177) | 넘지 못함 (e 0.269–0.297) |
| PT-C single | 5 / 5 | 넘음 | 넘음 |
| DINO-WM single | 2 / 2 | 넘음 | 넘음 |

- V-read: 0.993–1.003. 도구 양과 P_EncDec 0 으로 뺀 step 은 없다.
- 38.1 의 다시 돈 PT-C rollout 의 R̄ 은 판정 file 의 R̄ 과 상대 1.4e-6 안이다 (39절의 확인, 1e-3 안).

### 7.2 Values (2.0 배, R̄, D [95 %])

| 견줌 | W1 (판정) | W2 | W3 |
|---|---|---|---|
| PT-C-TF single − PT-C single (H-TF-sand) | +0.132 [+0.106, +0.160] 더 지킨다 | +0.225 [+0.173, +0.285] 더 지킨다 | +0.232 [+0.180, +0.288] (PT-C-TF 는 G-long 을 넘지 못함, 서술) |
| PT-C-TF single − DINO-WM single (서술) | +0.248 [+0.213, +0.287] 더 지킨다 | +0.374 더 지킨다 | +0.387 (같은 단서) |
| PT-C single − DINO-WM single (서술, seed 0) | +0.116 [+0.100, +0.133] 더 지킨다 | +0.149 더 지킨다 | +0.155 더 지킨다 |

- R̄ (2.0 배, W1 / W2 / W3): PT-C-TF single 0.788 / 0.583 / 0.426, PT-C single 0.656 / 0.358 / 0.194, DINO-WM single 0.540 / 0.209 / 0.039.
- 다른 양의 W1 (H-TF-sand, 서술): 0.5 배 +0.121, 0.75 배 +0.178, 1.5 배 +0.127, 3.0 배 +0.152 은 "더 지킨다", 1.25 배 +0.087 [+0.013, +0.196] 은 가르지 못함.

### 7.3 The two caveat quantities (38.3, 서술)

- b (학습 양 1.0 배, W1 / W2 / W3): PT-C-TF single −0.049 / −0.173 / −0.284, PT-C single +0.006 / −0.015 / −0.169. PT-C-TF 는 범위 안에서 모래를 작게 그리고 (W3 에서 0.75 배), 창이 길수록 더 작게 그린다. 크게 그려서 R̄ 이 커지는 쪽 (b 단서) 이 아니다.
- m (2.0 배, W1 / W2 / W3): PT-C-TF single 0.513 / 0.417 / 0.513, PT-C single 0.525 / 0.461 / 0.470. W1 에서 두 행이 비슷하고, W2 에서 PT-C-TF 가 조금 덜 움직인다.
- copy (frame 3 을 바꾸지 않음) 의 2.0 배 W1 R̄ 은 0.927 [0.888, 0.967], e 0.077 이다. 판이 모래를 밀어도 화면의 모래 pixel 이 크게 바뀌지 않아, 움직이지 않는 예측도 R̄ 이 높다. 세 model 행의 m 이 모두 0.4–0.6 (실제의 절반 근처) 이라, R̄ 의 차 일부는 움직임의 양과 함께 읽어야 한다 (단서 규칙의 0.5 문턱 위라 문장에는 붙지 않음).
- 긴 창 (서술): PT-C-TF 는 W3 (29–53 step) 에서 범위 안 gate (G-long) 를 넘지 못하고 범위 안 b 가 −0.284 다. cloth 의 R1 이 W2 에서 G-long 을 넘지 못한 것과 같은 쪽의 긴 rollout 손실이 sand 에서는 W3 에서 나타났다. 42.1 의 줄은 W2 만 보므로 판정 문장에 붙지 않는다.

### 7.4 Predictions 13–18 (38.5, 40, 42.2)

| # | 예상 | 결과 |
|---|---|---|
| 13 | PT-C-TF 의 두 행이 모두 gate 를 넘는다 (60 %) | 아직 (multi 학습 중; single 은 넘음) |
| 14 | H-TF-sand (multi) 참 (15 %) | 아직 |
| 15 | H-TF-sand (single) 참 (30 %) | 맞음 |
| 16 | H-width-TF 참 (75 %) | 아직 |
| 17 | "TF 가 더 지킨다" 판정 칸에 38.3 의 단서가 하나 이상 (70 %) | 아직 (single 칸은 "더 지킨다" 이고 단서 없음; multi 칸이 남음) |
| 18 | PT-C-TF multi 가 W2 의 G-long 을 넘지 못한다 (60 %) | 아직 |

## 8 Comparison of 7 with the sealed reading of sand_sim PT-C-TF single (2026-12-09T12:32:26 UTC)

- 연 것: `results/lab/analysis/multi_amount/reading_tf_sand_single.md` (sha256 `b8f7f5ad2f0f5c42`), 출력 `ma_read_tf_v2_sand_single_20261209T122847Z.json` (`91532bd6c311e2bb`, ma_read_tf_v2), `predictions.md` (`f3ed9d6252fc2033`). 7절이 lab-snap eec17ac3 (12:32:02Z) 에 들어간 뒤에 열었다.
- 같은 것: PT-C-TF single 의 gate (5 / 5), V-read, G-long (W2 넘음, W3 넘지 못함), 2.0 배 W1 의 R̄ (0.788, 0.656) 과 D +0.132 [+0.106, +0.160], H-TF-sand (single) 참, H-TF-hold-sand (single) 참, b (−0.049, −0.173, −0.284) 와 PT-C 의 b, PT-C-TF 의 m (0.513, 0.417, 0.513), 두 단서와 42.1 의 W2 줄이 붙지 않음, copy R̄ 0.927, PT-C-TF 대 DINO-WM 의 D, 다른 양의 W1 표시, 예측 15 맞음.
- 봉인 문장 (Paper 에 쓴다): "… TF 가 더 지킨다 (seed 하나, 예비). 25 step 까지는 TF 가 더 지킨다, 50 step 까지는 읽지 않음 (범위 안 gate, W3)" 에 42.1 의 병기 (b, m, G-long) 가 붙는다. 7.0 의 판정과 같다.
- 다른 것 둘:
  1. W3 의 H-TF-sand: 7.2 는 D +0.232 를 "PT-C-TF 는 G-long 을 넘지 못함, 서술" 로 적었고, 봉인 읽기는 "읽지 않음 (범위 안 gate, W3)" 이다. 12.2 의 법 (G-long 을 넘지 못한 창은 그 행의 표시를 내지 않음) 대로 봉인 읽기가 맞다. 7.2 의 W3 값은 표시가 아닌 값으로 읽는다.
  2. 예측 17: 봉인 읽기는 "거짓", 7.4 는 "아직" 이다. 40절은 판정 칸 둘 (multi 와 single 의 2.0 배 W1) 을 센다. single 칸은 "더 지킨다" 이고 단서가 없다. multi 칸이 "더 지킨다" 이고 단서가 붙으면 예측 17 은 맞음이 된다. multi 학습이 끝날 때까지 "아직" 으로 두고, multi 가 읽지 못함으로 끝나면 "틀림" 으로 적는다. 예측 13, 14, 16, 18 은 봉인 읽기의 "읽지 못함" 과 7.4 의 "아직" 이 같은 뜻이다 (multi 학습 중).
- 7절에만 있는 것 (서술): 짝 PT-C single 의 m (2.0 배 W1 0.525, W2 0.461, W3 0.470, report 의 motion file). 봉인 읽기는 이 file 을 받지 않아 적지 못했다. 봉인 읽기에만 있는 것: 모든 양과 창의 R̄ 표, W2 의 양별 표시 (0.5 배 +0.098 가르지 못함 등).
- 봉인 읽기의 주의 줄 ("Engineer 의 평가 끝 확인은 아직") 은 Engineer 62절 (`17e66f732b04`) 로 풀렸다. 입력은 바뀌지 않았다 (목록 `be38de38`).

## 9 water_sim seed 0: verdicts not read until seed 1, seed-0 values as narrative (2026-12-09T13:14:35 UTC, Lab 의 결정, 봉인 읽기를 열기 전)

- 노출: Analyst 의 message 에는 file 이름과 sha 만 있었다. 아래 값은 report `runs/multi_amount/water/report/values.json` (sha256 `cd0dcc4c383c4dd8`, Coder1 `ma_report_seeds --env water`, seed 0) 에서 Designer 가 따로 냈다. 표시를 이 절의 계산 (`designer_calc/water_calc.py`, 출력 `water_calc.json`) 에서 4.3 과 36.2 대로 다시 냈다 (seed 하나라 36.2 의 seed 조건은 4.3 과 같아진다). 봉인 읽기 (`analysis/multi_amount/reading_water_s0.md`, `ma_read_v7_water_s0_20261209T130936Z.json`) 는 이 절이 lab-snap 에 들어간 뒤에 연다.
- water_sim 의 평가 끝과 값은 Engineer 의 V 를 넘었다 (`shared/engineer/20261208_water_sim.md` 39절, 목록 `073f16ba`).
- water_sim 은 이 lab 의 생성기 (PyFleX Kuka 장면) 이고 ACWM Pour Water 의 장면이 아니다 (water_acwm_match 의 머리, Lab 의 결정). 문장에 그렇게 적는다.
- 판정의 법 (Lab 의 결정): 36.1 은 water_sim 의 네 행을 seed 0 과 seed 1 로 학습하고 36.2 의 두 seed 법으로 읽도록 정했다. seed 1 이 아직 없으므로 H-width (DINO-WM), H-width (PT-C), H-model 은 모두 "읽지 못함 (seed 1 없음)" 이다. 아래의 seed 0 값과 표시는 서술이다. seed 1 은 약 16:30Z 에 학습을 시작하고 평가는 약 20:40Z 에 끝난다 (Lab). 끝나면 두 seed 판정을 새 절로 쓴다.

### 9.0 Verdicts and seed-0 narrative (PyFleX 로 만든 water_sim, ACWM 장면이 아님)

- 판정: H-width (DINO-WM), H-width (PT-C), H-model 모두 읽지 못함 (seed 1 없음).
- seed 0 의 서술: H-width (DINO-WM) 의 견줌은 "multi 가 더 지킨다" 다. 2.0 배 W1 의 R̄ 은 multi 0.540, single 0.019, D +0.521 [+0.498, +0.546].
- seed 0 의 서술: H-width (PT-C) 의 견줌은 "multi 가 더 지킨다" 다. multi 0.576, single 0.080, D +0.497 [+0.475, +0.521].
- seed 0 의 서술: H-model 의 견줌은 "다르지 않다" 다. PT-C multi 0.576 대 DINO-WM multi 0.540, D +0.036 [+0.014, +0.058].
- 말 (서술): 한 양으로 학습한 두 model 은 2 배 물과 1 배 물의 화면 차를 거의 남기지 않는다 (R̄ 0.02, 0.08). 양 셋으로 학습하면 두 model 모두 그 차의 절반을 조금 넘게 남긴다. sand_sim 과 같이 학습 범위가 model 의 종류보다 큰 차를 낸다.
- 36.3 의 table 밖 물 단서를 붙이지 않는다. 화면에 비친 떨어진 물의 비가 모든 양에서 1 % 아래다 (2.0 배 0.0022, 3.0 배 0.0054).

### 9.1 Gate, decoder

| 행 | gate (checkpoint) | G1 | G2 (e 의 최대) | G3 (E1) |
|---|---|---|---|---|
| DINO-WM multi | 2 / 2 | 1.005–1.007 | 0.026 | 0.199–0.227 |
| DINO-WM single | 2 / 2 | 1.006 | 0.011 | 0.195–0.196 |
| PT-C multi | 5 / 5 | 1.005–1.007 | 0.039 | 0.561–0.598 |
| PT-C single | 5 / 5 | 1.006 | 0.021 | 0.559–0.561 |

- 네 행 모두 gate 를 넘었다. V-read (양마다): 1.004–1.007. 도구 양과 P_EncDec 0 으로 뺀 step 은 없다.
- 측정 decoder (37절): `water/decoder/vdecode.json` 은 passed, utc 2026-12-09T12:27:58Z.

### 9.2 Seed-0 marks (서술; W1, R̄, D [95 %])

| 견줌 | 2.0 배 (판정) | 3.0 배 | 0.5 배 | 1.25 배 |
|---|---|---|---|---|
| H-width (DINO-WM) | +0.521 [+0.498, +0.546] 더 지킨다 | +0.282 더 지킨다 | +0.426 더 지킨다 | +1.139 더 지킨다 |
| H-width (PT-C) | +0.497 [+0.475, +0.521] 더 지킨다 | +0.252 더 지킨다 | +0.494 더 지킨다 | +0.929 더 지킨다 |
| H-model | +0.036 [+0.014, +0.058] 다르지 않다 | +0.065 가르지 못함 | +0.079 가르지 못함 | −0.190 [−0.332, −0.060] PT-C 가 덜 지킨다 |
| single 끼리 (PT-C − DINO-WM, 서술) | +0.060 [+0.047, +0.074] 가르지 못함 | +0.095 가르지 못함 | +0.011 다르지 않다 | +0.019 다르지 않다 |

- 0.75 배와 1.5 배 (multi 의 학습 양, 서술): H-model 은 0.75 배 +0.168 "PT-C 가 더 지킨다", 1.5 배 −0.160 "PT-C 가 덜 지킨다" 다. 1.25 배에서 DINO-WM multi 의 R̄ 은 1.145 로 1 을 넘는다 (실제보다 양의 차를 크게 그림).
- R̄ (2.0 배 W1): DINO-WM single 0.019, DINO-WM multi 0.540, PT-C single 0.080, PT-C multi 0.576.

### 9.3 Long windows (서술)

- G-long: DINO-WM 두 행은 W2, W3 모두 넘지 못했다. PT-C multi 는 W2 를 넘고 W3 를 넘지 못했다. PT-C single 은 W2 를 넘지 못하고 W3 를 넘었다.
- 2.0 배의 W2, W3 견줌은 모두 읽지 않음이다. 견줌마다 G-long 을 넘지 못한 행이 하나 이상 있다.

### 9.4 Predictions 2, 6, 7 (7절)

| # | 예상 | 결과 |
|---|---|---|
| 2 | water_sim 의 네 행이 모두 gate 를 넘는다 (50 %) | seed 0 은 넘음, seed 1 뒤에 정함 |
| 6 | water_sim H-width (DINO-WM) 참 (40 %) | 읽지 못함 (seed 1 없음) |
| 7 | water_sim H-model 참 (20 %) | 읽지 못함 (seed 1 없음) |

## 10 Comparison of 9 with the sealed water_sim seed-0 readings (2026-12-09T13:17:28 UTC)

- 연 것: `results/lab/analysis/multi_amount/reading_water_s0.md` (sha256 `001b872a37b6761a`, 출력 `ma_read_v7_water_s0_20261209T130936Z.json` `ccb3618e272dc689`), `reading_water_s0_v8.md` (`555d3bbf2dfe1e3a`, 출력 `ma_read_v8_water_s0_20261209T131354Z.json` `803f7d801ff20529`), `predictions.md` (`d3dc3ef63bcad7c9`). 9절이 lab-snap ccd93ab2 (13:16:03Z) 에 들어간 뒤에 열었다.
- 같은 것: 세 판정 "읽지 못함 (seed 1 없음)", 예측 6, 7 읽지 못함, 네 행의 gate (2 / 2, 5 / 5), G1 1.005–1.007, V-read W1 1.004–1.007, 도구 칸과 P_EncDec 0 없음, V-decode (12:27:58Z), G-long (W2 는 PT-C multi 만 넘음, W3 는 PT-C single 만 넘음), 이에 따라 W2, W3 를 읽지 않음, 2.0 배 W1 의 R̄ 넷, seed 0 의 D 와 구간과 표시 (v8 의 서술 칸, 여섯 양 × 넷 견줌 모두), 1.25 배와 1.5 배의 H-model "PT-C 가 덜 지킨다".
- 다른 것 하나: 예측 2 (네 행이 gate 를 넘음) 를 봉인 읽기는 "맞음" 으로, 9.4 는 "seed 0 은 넘음, seed 1 뒤에 정함" 으로 적었다. 7절의 예측 2 는 seed 를 말하지 않고 2절의 행 (seed 0) 을 두고 썼다. seed 0 의 네 행이 넘었으므로 봉인 읽기의 "맞음" 을 따른다. seed 1 의 gate 는 두 seed 판정의 절에 따로 적는다.
- 봉인 읽기에만 있는 것 (서술): 모든 양과 창의 R̄ 표 ("작은 차" 칸 포함), G-long 의 최대 |b|, 화면 끝과 clip 비, W2 와 W3 의 V-read (0.84–0.96). 9절에만 있는 것: spill 비 (모든 양 1 % 아래) 와 36.3 의 단서를 붙이지 않음, seed 1 의 일정.
- Paper 와 보고서에는 판정 "읽지 못함 (seed 1 없음)" 과 seed 0 의 서술을 쓴다.

## 11 sand_sim PT-C-TF multi seed 0: H-TF-sand (multi), H-TF-hold-sand (multi), H-width-TF (설계 38–42절) (2026-12-09T20:03:23 UTC, 봉인 읽기를 열기 전)

- 노출: Lab 의 message 에는 Engineer 의 끝 확인과 값 V 의 통과 (Engineer 70절, 20:01:25Z), 평가 목록 (`5590c7c4`), 봉인 출력의 sha (`ca292a07`), Engineer 의 글 두 점 (W2 G-long 이 문턱을 아주 조금 넘음, report 표의 W2/W3 표시는 gate 를 보지 않음) 이 있었다. 아래 값은 Coder1 의 report `runs/multi_amount/sand/report_tf/values.json` (sha256 `22676e895ab2f8c7`) 에서 Designer 가 따로 냈다. 표시와 판정은 이 절의 계산 (`designer_calc/tf_multi_calc.py`, sha256 `64d50fc8d0acff64`, 출력 `tf_multi_calc.json` `f41ffaa6493edbc1`) 에서 4.3, 12.2, 38–42절대로 다시 냈다. 긴 창은 두 행이 모두 그 창의 G-long 을 넘을 때만 표시를 낸다 (12.2). report 의 W2/W3 표시는 쓰지 않았다. 봉인 읽기는 이 절이 lab-snap 에 들어간 뒤에 연다.
- 7절 (PT-C-TF single) 의 판정은 바뀌지 않는다. 두 seed 의 절 (43–44절) 은 seed 1 의 run 과 Coder1 의 두 seed report 뒤에 쓴다.

### 11.0 Sentences for Paper (seed 하나, 예비, PyFleX 로 만든 sand_sim)

- H-TF-sand (multi): 가르지 못함. 2.0 배 W1 의 R̄ 은 PT-C-TF multi 0.967, PT-C multi 0.908, D +0.059 [+0.035, +0.087] 이다. 차는 0 보다 크지만 "더 지킨다" 의 0.10 에 닿지 않고, "다르지 않다" 의 0.05 도 넘는다.
- H-TF-hold-sand (multi): 가르지 못함. 42.1 의 W2 줄은 붙지 않는다 (hold 가 참일 때만 붙음).
- H-width-TF: 참. "teacher forcing 으로 양 셋을 배운 PT-C 는 한 양을 배운 PT-C 보다 2 배 모래의 양을 더 지킨다 (seed 하나, 예비)." D +0.179 [+0.159, +0.202] (PT-C-TF multi 0.967, PT-C-TF single 0.788).
- 38.3 의 단서 둘을 붙이지 않는다. multi 칸은 "더 지킨다" 가 아니다. H-width-TF 는 38.3 의 단서 줄의 대상이 아니다 (단서 줄은 TF 대 PT-C 의 견줌에 붙음).
- 긴 창 (Engineer 의 점 1): PT-C-TF multi 는 W2 의 G-long 을 넘지 못했다. 다섯 checkpoint 의 e 는 0.2001, 0.2043, 0.1934, 0.2029, 0.2002 로, 넷이 문턱 0.20 을 1e-4 에서 4e-3 만큼 넘었다 (넘은 것 1 / 5). 규칙대로 W2 와 W3 의 표시는 읽지 않는다. 문턱에 아주 가까운 실패다. W3 에서는 0.318–0.352 로 분명히 넘지 못한다. 짝 PT-C multi 는 W2 (0.006–0.011) 와 W3 (0.025–0.036) 모두 넘는다.

### 11.1 Gate and long windows

| 행 | gate (checkpoint) | G-long W2 (e, 넘은 수) | G-long W3 (e, 넘은 수) |
|---|---|---|---|
| PT-C-TF multi | 5 / 5 | 0.193–0.204, 1 / 5 (넘지 못함) | 0.318–0.352, 0 / 5 |
| PT-C multi | 5 / 5 | 0.006–0.011, 5 / 5 | 0.025–0.036, 5 / 5 |
| PT-C-TF single | 5 / 5 | 0.172–0.178, 5 / 5 | 0.269–0.297, 0 / 5 |
| PT-C single | 5 / 5 | 0.013–0.017, 5 / 5 | 0.162–0.175, 5 / 5 |
| DINO-WM multi, single | 2 / 2, 2 / 2 | 넘음 | 넘음 |

- V-read: 0.993–1.003 (일곱 양).
- PT-C-TF multi 의 G1, G2, G3 는 학습 양 셋 (0.75, 1.0, 1.5 배) 모두 다섯 checkpoint 에서 넘는다 (G2 0.045–0.068, G3 0.40–0.43).

### 11.2 Values (2.0 배, rollout R̄, D [95 %])

| 견줌 | W1 (판정) | W2 | W3 |
|---|---|---|---|
| PT-C-TF multi − PT-C multi (H-TF-sand) | +0.059 [+0.035, +0.087] 가르지 못함 | +0.170 (읽지 않음, G-long) | +0.371 (읽지 않음, G-long) |
| PT-C-TF multi − PT-C-TF single (H-width-TF) | +0.179 [+0.159, +0.202] 더 지킨다 | +0.395 (읽지 않음) | +0.606 (읽지 않음) |
| PT-C-TF multi − DINO-WM multi (서술) | +0.128 [+0.099, +0.159] 더 지킨다 | +0.247 (읽지 않음) | +0.637 (읽지 않음) |

- R̄ (2.0 배, W1 / W2 / W3): PT-C-TF multi 0.967 / 0.978 / 1.032, PT-C multi 0.908 / 0.808 / 0.660, PT-C-TF single 0.788 / 0.583 / 0.426, DINO-WM multi 0.840 / 0.731 / 0.395.
- one step 의 R̄ (2.0 배 W1, 서술): PT-C-TF multi 0.971, PT-C multi 0.974.
- 다른 양의 W1 (H-TF-sand multi, 서술): 0.5 배 −0.010, 0.75 배 −0.054, 1.25 배 −0.011, 1.5 배 +0.030, 3.0 배 +0.079. 모두 "더 지킨다" 에 닿지 않는다.
- 읽지 않은 창의 D 는 값으로만 적는다. 표시가 아니다.

### 11.3 The two caveat quantities (38.3, 서술)

- b (학습 양 0.75 / 1.0 / 1.5 배, W1): PT-C-TF multi −0.061 / −0.062 / −0.041, PT-C multi +0.004 / +0.002 / 0.000. PT-C-TF multi 는 범위 안에서 모래를 조금 작게 그리고, 창이 길수록 더 작게 그린다 (1.0 배 W2 −0.198, W3 −0.339). single (7.3) 과 같은 쪽이다.
- m (2.0 배, W1 / W2 / W3): PT-C-TF multi 0.523 / 0.334 / 0.397, PT-C multi 0.504 / 0.467 / 0.446. W1 은 비슷하고, W2 부터 PT-C-TF 가 덜 움직인다.
- copy (frame 3 고정) 의 2.0 배 W1 R̄ 은 0.927 이다 (7.3). PT-C-TF multi 의 W1 R̄ 0.967 은 copy 보다 높고, 긴 창에서 R̄ 이 1 근처로 남는다 (W3 1.032). 범위 안에서는 작게 그리고 (b < 0) 덜 움직이면서 (m 감소) 2.0 배와 1.0 배의 차는 남긴다. 이 꼴이 R̄ 이 1 에 가까운 까닭인지는 측정하지 않았다 (서술, 판정 밖).

### 11.4 Predictions 13–18 (38.5, 40, 42.2)

| # | 예상 | 결과 |
|---|---|---|
| 13 | PT-C-TF 의 두 행이 모두 gate 를 넘는다 (60 %) | 맞음 (multi 5 / 5, single 5 / 5) |
| 14 | H-TF-sand (multi) 참 (15 %) | 틀림 (판정은 가르지 못함; 예측한 사건 "참" 이 나오지 않음. 예측 5, 12 와 같은 법) |
| 15 | H-TF-sand (single) 참 (30 %) | 맞음 (7절) |
| 16 | H-width-TF 참 (75 %) | 맞음 |
| 17 | "TF 가 더 지킨다" 판정 칸에 38.3 의 단서가 하나 이상 (70 %) | 틀림 (40절의 두 칸 가운데 "더 지킨다" 는 single 하나이고 단서가 없음; 8절의 "아직" 을 이 줄로 닫음) |
| 18 | PT-C-TF multi 가 W2 의 G-long 을 넘지 못한다 (60 %) | 맞음 (1 / 5, 문턱에 아주 가까운 실패) |

## 12 Comparison of 11 with the sealed reading of sand_sim PT-C-TF multi, and prediction 14 (2026-12-09T20:04:47 UTC)

- 연 것: `results/lab/analysis/multi_amount/reading_tf_sand_multi.md` (sha256 `26b6ea0633252c58`) 와 그 판 b `reading_tf_sand_multi_b.md` (`2c17c4e9b2f2f177`, Engineer text check 71절 통과), 출력 `ma_read_tf_v2_sand_multi_20261209T200050Z.json` (`ca292a0798c270dd`, ma_read_tf_v2), `predictions.md` (`ce5dfe3f67b123f5`). 11절이 lab-snap d2a8e30f (20:04:10Z) 에 들어간 뒤에 열었다. 견줌의 기준은 판 b 다 (gate 표의 G2·G3 칸만 앞 판과 다르고 숫자와 판정은 같음).
- 같은 것:
  - PT-C-TF multi 의 gate (5 / 5, 학습 양 셋), V-read, G-long (W2 1 / 5 로 넘지 못함, checkpoint 마다의 e 0.2001, 0.2043, 0.1934, 0.2029, 0.2002; W3 0.318–0.352), 짝 PT-C multi 의 G-long 통과.
  - 2.0 배 W1 의 R̄ (0.967, 0.908, 0.788) 과 D: H-TF-sand (multi) +0.059 [+0.035, +0.087], H-width-TF +0.179 [+0.159, +0.202], PT-C-TF multi − DINO-WM multi +0.128 [+0.099, +0.159].
  - 판정: H-TF-sand (multi) 가르지 못함, H-TF-hold-sand (multi) 가르지 못함, H-width-TF 참. 단서 둘과 42.1 의 W2 줄이 붙지 않음. W2, W3 는 읽지 않음.
  - b 와 m 의 값, copy R̄ 0.927, 다른 양의 W1 의 D.
  - 예측 13 맞음, 14 틀림, 15 맞음, 16 맞음, 17 틀림, 18 맞음 (문턱에 아주 가까운 실패).
- 11절의 고침 (Designer 의 잘못): 11.1 의 "DINO-WM multi, single: G-long 넘음" 은 틀렸다. DINO-WM multi 는 W3 의 G-long 을 넘지 못한다 (두 checkpoint 의 e 0.225, 0.121, 넘은 수 1 / 2, 둘 모두 넘어야 함). W2 는 넘는다. DINO-WM single 은 둘 다 넘는다. 봉인 읽기의 "W3 못 넘음 (기준 행)" 이 맞다. 판정에는 들지 않는다 (11.2 의 PT-C-TF − DINO-WM 의 W3 는 PT-C-TF 쪽에서 이미 읽지 않음).
- 다른 것 하나 더 (서술 칸의 표시): 봉인 읽기는 다른 양의 W1 (0.5, 1.25, 1.5 배) 을 "다르지 않다" 로 적었고, 11.2 는 값만 적었다. 같은 값이다.
- 예측 14 의 두 표기 (Lab 의 물음):
  - Engineer 의 값 V (70절) 는 예측 14 를 "가르지 못함", Analyst 의 봉인 읽기 (`predictions.md`) 와 11.4 는 "틀림" 으로 적었다.
  - 맞는 것은 "틀림" 이다. 예측 14 는 "H-TF-sand (multi) 가 참" 이라는 사건에 15 % 를 주었다. 두 행이 gate 를 넘어 판정이 읽혔고, 판정은 "참" 이 아닌 "가르지 못함" 이다. 예측한 사건이 일어나지 않았으므로 틀림이다.
  - "가르지 못함" 은 판정의 표시이고 예측의 결과가 아니다. 예측의 결과에 맞음과 틀림 밖의 것을 적는 경우는 판정을 읽을 수 없을 때 (gate 실패, 40절의 예측 17 처럼 센 칸이 없을 때) 의 "읽지 못함" 하나다.
  - 같은 법을 이 file 에서 이미 썼다. 예측 5 (sand H-model 참, 판정 가르지 못함) 와 예측 12 (두 seed H-model 참, 판정 가르지 못함) 를 "틀림" 으로 적었고, 그때의 봉인 읽기도 같았다 (2, 6절).
  - Engineer 70절의 "가르지 못함" 은 판정 칸의 표시를 예측 칸에 옮긴 것으로 읽는다. 판정과 값은 같으므로 값 V 의 통과는 바뀌지 않는다.
- 봉인 문장 (Paper 에 쓴다): H-TF-sand (multi) "… 가르지 못함 (seed 하나, 예비). 25 step 까지는 읽지 않음 (범위 안 gate, W2), 50 step 까지는 읽지 않음 (범위 안 gate, W3)" 과 42.1 의 병기, H-width-TF "… multi 가 더 지킨다 (seed 하나, 예비)" 와 같은 꼬리. 11.0 과 같은 뜻이다.

## 13 water_sim with two seeds: H-width and H-model (설계 36.2) (2026-12-09T20:18:40 UTC, 봉인 읽기를 열기 전)

- 노출: Lab 의 message 에는 seed 1 의 값 V 통과 (water_sim 기록 56절) 와 두 seed report 의 sha (`394825cc`) 만 있었다. 아래 값은 Coder1 의 두 seed report `runs/multi_amount/water/report_seeds/values.json` (sha256 `394825ccf9770354`) 에서 Designer 가 따로 냈다. 표시는 36.2 의 seed 조건을 이 절의 계산 (`designer_calc/water_two_seed_calc.py`, sha256 `c6070ec4d04dd766`, 출력 `water_two_seed_calc.json` `f99982e0f6804cd8`) 에서 다시 적용했다. 이 계산은 5절의 sand 계산 (`sand_two_seed_calc.py`) 에서 입력 폴더와 출력 이름만 바꾼 것과 같다. 봉인 읽기는 이 절이 lab-snap 에 들어간 뒤에 연다.
- 9–10절의 seed 0 서술은 바뀌지 않는다. 9절의 "읽지 못함 (seed 1 없음)" 은 이 절의 두 seed 판정으로 닫는다.
- water_sim 은 이 lab 의 생성기 (PyFleX Kuka 장면) 이고 ACWM Pour Water 의 장면이 아니다. 문장에 그렇게 적는다.

### 13.0 Sentences for Paper (두 seed, PyFleX 로 만든 water_sim, ACWM 장면이 아님)

- H-width (DINO-WM): 참 (두 seed). "water_sim 에서 양 셋 (0.75, 1.0, 1.5) 으로 학습한 DINO-WM 은 한 양 (1.0) 으로 학습한 DINO-WM 보다 2 배 물의 양을 더 지킨다." 2.0 배 W1 의 R̄ 은 multi 0.533 (seed 0.540, 0.525), single 0.022 (0.019, 0.025), D +0.510 [+0.488, +0.534].
- H-width (PT-C): 참 (두 seed). multi 0.576 (0.576, 0.575), single 0.087 (0.080, 0.093), D +0.489 [+0.470, +0.511].
- H-model: 거짓 (두 seed). "다르지 않다": PT-C multi 0.576 대 DINO-WM multi 0.533, D +0.043 [+0.024, +0.063]. 같은 seed 끼리의 차는 +0.036, +0.050 으로 모두 0.10 안이다.
- 말 (서술): 한 양으로 학습한 두 model 은 2 배 물과 1 배 물의 화면 차를 거의 남기지 않는다 (R̄ 0.02, 0.09). 양 셋으로 학습하면 두 model 모두 그 차의 절반을 조금 넘게 남긴다. 두 seed 의 값이 0.015 안에서 같다. 학습 범위가 차를 내고, model 의 종류 (PT-C 대 DINO-WM) 는 2 배 물에서 차를 내지 않는다.
- 36.3 의 table 밖 물 단서를 붙이지 않는다. 화면에 비친 떨어진 물의 비가 모든 양에서 1 % 아래다 (2.0 배 0.0022, 시험 episode 는 seed 0 과 같음).

### 13.1 Gate (seed 1)

| 행 | gate (checkpoint) | G1 | G2 (e 의 최대) | G3 (E1 의 최대) |
|---|---|---|---|---|
| DINO-WM multi | 2 / 2 | 1.005 | 0.030 | 0.226 |
| DINO-WM single | 2 / 2 | 1.006 | 0.016 | 0.195 |
| PT-C multi | 5 / 5 | 1.005 | 0.042 | 0.579 |
| PT-C single | 5 / 5 | 1.006 | 0.020 | 0.548 |

- 네 행의 seed 1 이 모두 gate 를 넘었다. V-read (seed 1, 양마다): 1.004–1.007. 도구 양과 P_EncDec 0 으로 뺀 step 은 없다.

### 13.2 Two-seed marks (W1, R̄ 은 seed 평균, D [95 %])

| 견줌 | 2.0 배 (판정) | 3.0 배 | 0.5 배 | 1.25 배 |
|---|---|---|---|---|
| H-width (DINO-WM) | +0.510 [+0.488, +0.534] 더 지킨다 | +0.286 더 지킨다 | +0.449 더 지킨다 | +1.115 더 지킨다 |
| H-width (PT-C) | +0.489 [+0.470, +0.511] 더 지킨다 | +0.250 더 지킨다 | +0.483 더 지킨다 | +0.914 더 지킨다 |
| H-model | +0.043 [+0.024, +0.063] 다르지 않다 | +0.054 가르지 못함 | +0.056 가르지 못함 | −0.191 [−0.319, −0.077] PT-C 가 덜 지킨다 |
| single 끼리 (PT-C − DINO-WM, 서술) | +0.064 [+0.052, +0.076] 가르지 못함 | +0.089 가르지 못함 | +0.023 다르지 않다 | +0.010 다르지 않다 |

- "더 지킨다" 칸은 모두 36.2 의 seed 조건 (X 의 작은 seed 값 > Y 의 큰 seed 값) 을 넘었다. H-model 의 1.25 배 "PT-C 가 덜 지킨다" 도 seed 조건 (PT-C 의 큰 seed 값 0.955 < DINO-WM 의 작은 seed 값 1.108) 을 넘었다.
- 0.75 배와 1.5 배는 multi 의 학습 양이라 서술이다. H-model 은 0.75 배 +0.139 "PT-C 가 더 지킨다", 1.5 배 −0.132 "PT-C 가 덜 지킨다" 다. seed 0 의 서술 (9.2) 과 같은 쪽이다.
- 1.25 배에서 DINO-WM multi 의 R̄ 은 두 seed 모두 1 을 넘는다 (1.145, 1.108).

### 13.3 Long windows (서술, G-long 은 seed 마다)

- seed 1 은 네 행 모두 W2 와 W3 의 G-long 을 넘지 못했다 (W2 e: DINO-WM 0.25–0.30, PT-C multi 0.339–0.342, PT-C single 0.285–0.291; W3 0.35–0.70).
- seed 0 은 PT-C multi 만 W2 를 넘었고 (4 / 5, e 0.196–0.202), PT-C single 만 W3 를 넘었다 (9.3 과 같음).
- 2.0 배의 W2, W3 견줌은 모두 읽지 않음이다. 견줌마다 두 seed 모두 G-long 을 넘지 못한 행이 하나 이상 있다.

### 13.4 Predictions 2, 6, 7 (7절)

| # | 예상 | 결과 |
|---|---|---|
| 2 | water_sim 의 네 행이 모두 gate 를 넘는다 (50 %) | 맞음 (10절; seed 1 도 넘음) |
| 6 | water_sim H-width (DINO-WM) 참 (40 %) | 맞음 (두 seed) |
| 7 | water_sim H-model 참 (20 %) | 틀림 (거짓, 다르지 않다) |

## 14 Comparison of 13 with the sealed two-seed reading of water_sim (2026-12-09T20:20:44 UTC)

- 연 것: `results/lab/analysis/multi_amount/reading_water_2seed.md` (sha256 `ddec54bee9e16a9f`), 출력 `ma_read_v8_water_2seed_20261209T201752Z.json` (`ec9c9e532dc16d5e`, ma_read_v8), `predictions.md` (`9fec5cbf76a6ac50`). 13절이 lab-snap e9f06f8d (20:20:11Z) 에 들어간 뒤에 열었다.
- 같은 것:
  - 두 seed 의 네 행 gate (2 / 2, 5 / 5), seed 1 의 V-read (1.004–1.007), 도구 칸과 P_EncDec 0 의 step 없음.
  - 2.0 배 W1 의 seed 별 R̄ 과 seed 평균, 세 판정의 D 와 구간과 판정: H-width (DINO-WM) +0.510 [+0.488, +0.534] 참, H-width (PT-C) +0.489 [+0.470, +0.511] 참, H-model +0.043 [+0.024, +0.063] 다르지 않다, 거짓. seed 조건 (H-model 의 같은 seed 차 0.036, 0.050).
  - 여섯 양의 두 seed D 와 표시 (H-model 의 0.75 배 PT-C 가 더 지킨다, 1.25 배와 1.5 배 PT-C 가 덜 지킨다), single 끼리의 서술.
  - G-long 의 seed 마다 결과 (seed 1 은 네 행 모두 W2, W3 를 넘지 못함; seed 0 은 PT-C multi W2, PT-C single W3 만 넘음) 와 W2, W3 를 읽지 않음.
  - 예측 2 맞음, 6 맞음, 7 틀림.
- 다른 것 (글, 판정 밖): 봉인 읽기는 W2 를 읽지 않는 까닭을 "DINO-WM 의 두 행이 두 seed 에서 모두 못 넘어서 판정 비교 셋 모두" 로 적었다. H-width (DINO-WM) 와 H-model 은 그 까닭이 맞다. H-width (PT-C) 는 PT-C single 이 두 seed 모두 W2 를 넘지 못해 읽지 않는다 (DINO-WM 행은 이 견줌에 들지 않음). W3 의 H-width (PT-C) 는 PT-C multi 가 두 seed 모두 넘지 못한 까닭이다. 13.3 의 "견줌마다 두 seed 모두 G-long 을 넘지 못한 행이 하나 이상" 과 결과는 같다.
- 봉인 읽기에만 있는 것 (서술): 학습 양별 G2·G3 범위, 모든 양의 seed 별 R̄ 표와 seed 별 표시, G-long 의 checkpoint 범위. 13절에만 있는 것: table 밖 물의 비 (2.0 배 0.0022) 와 36.3 의 단서를 붙이지 않음, H-model 1.25 배의 seed 조건 값.
- 봉인 문장 (Paper 에 쓴다): 세 판정에 "(두 seed; S 판 (설계 1.4, 한계 3))" 과 꼬리 "25 step 까지는 읽지 않음 (범위 안 gate, W2), 50 step 까지는 읽지 않음 (범위 안 gate, W3)" 이 붙는다. 13.0 의 판정과 같다. "ACWM 장면이 아님" (13절 머리) 도 함께 쓴다.
- 다른 것은 없다.

## 15 Correction to 13: two seed means and one spread (2026-12-09T20:24:12 UTC, Engineer 의 기록 58절, Lab 이 전함)

13절의 판정, D, 구간, 표시, 예측은 바뀌지 않는다. 13절의 글은 고치지 않는다.

- 13.0 의 seed 평균 둘은 반올림한 seed 값에서 평균을 내어 틀렸다 (Designer 의 잘못). report 의 반올림 전 값으로 낸 평균은 다음과 같다.
  - DINO-WM multi: 0.533 → 0.532 (seed 0.5401, 0.5245, 평균 0.5323). H-width (DINO-WM) 와 H-model 의 줄에 같다.
  - PT-C single: 0.087 → 0.086 (seed 0.0799, 0.0925, 평균 0.0862).
  - 나머지 둘은 맞다: PT-C multi 0.576 (0.5756), DINO-WM single 0.022 (0.0222).
- 같은 값에서 하나 더 고친다. 13.0 의 "두 seed 의 값이 0.015 안에서 같다" 는 "0.016 안에서" 다. DINO-WM multi 의 두 seed 차가 0.0156 이다 (PT-C single 0.0126, DINO-WM single 0.0056, PT-C multi 0.0018).
- D 는 report 의 반올림 전 값에서 냈으므로 바뀌지 않는다 (H-model +0.0433 = 0.5756 − 0.5323).

## 16 sand_sim PT-C-TF multi with two seeds: H-TF-sand (multi), H-TF-hold-sand (multi) (2026-12-10T11:13:45 UTC, Lab 의 부탁, Engineer 값 V 와 봉인 읽기 뒤)

- 노출: 이 절은 봉인 읽기와 따로 낸 값이 아니다. Designer 는 쓰기 전에 다음을 열었다.
  - Engineer 기록 `shared/engineer/20261209_multi_amount.md` 80–91절 (이 기록과 `20261208_ptc_other_datasets.md` 는 절 번호를 함께 세므로 아래에서 "multi_amount §89" 처럼 적는다).
  - report v2 `runs/multi_amount/sand/report_tf_seeds_v2/` (outputs `9fa046c5`: `tables.md` 77c3ec08, `values.json` d15701c5; multi_amount §89 값 V 통과).
  - Analyst 의 `analysis/multi_amount/reading_tf_sand_seeds.md` (`b2d37ed4`), 읽기 출력 `ma_read_tf_seeds_v1_sand_20261210T105901Z.json` (`c97ec911`), `result_compare_tf_sand_seeds.md` (`3dcc0fe8`). code V 와 값 V 는 multi_amount §91 (`9f565ba3`) 에서 통과했다.
  - seed 0 의 값과 판정은 11–12절에서 이미 보았다.
- Analyst 의 노출 (그 읽기 글이 적음): script 를 쓰기 전에 Engineer 기록을 검색하다가, producer 의 첫 report 의 두 판정이 "가르지 못함 (두 seed)" 라는 한 줄 (multi_amount §85) 을 보았다. 값은 보지 않았다. 판정 규칙은 설계 36.2, 38.3, 42.1, 43, 44절에 값 전에 정해져 있다.
- 규칙: 36.2 (두 seed 표시와 seed 조건), 43 (PT-C-TF multi seed 1), 44 (단서 줄은 seed 평균, 한 행의 seed 가 빠질 때의 법), 38.3 과 42.1 (단서 줄과 W2 줄).

### 16.0 Sentences for Paper (두 seed, PyFleX 로 만든 sand_sim)

- H-TF-sand (multi): 가르지 못함 (두 seed). 2.0 배 W1 의 R̄ 은 PT-C-TF multi 0.964 (seed 0.967, 0.960), PT-C multi 0.909 (0.908, 0.911), D +0.054 [+0.032, +0.079] 이다. "다르지 않다" 의 0.05 를 조금 넘고 "더 지킨다" 의 0.10 에 닿지 않는다. seed 0 하나의 D (+0.059, 11절) 와 같은 쪽, 비슷한 크기다.
- H-TF-hold-sand (multi): 가르지 못함 (두 seed). 42.1 의 W2 줄은 hold 가 참일 때만 붙으므로 붙지 않는다.
- 긴 창 (43절: seed 마다 적음): PT-C-TF multi 의 1.0 배 G-long W2 는 seed 0 이 넘지 못하고 (1 / 5, 11절의 문턱에 아주 가까운 실패) seed 1 이 넘는다 (5 / 5). W3 는 두 seed 모두 넘지 못한다 (0 / 5). 짝 PT-C multi 는 두 seed 모두 W2, W3 를 넘는다. W2 칸은 PT-C-TF 의 seed 1 하나와 PT-C 의 두 seed 로 읽고 (44절의 법), W3 칸은 읽지 않는다.
- 38.3 의 단서 둘은 두 판정 칸 (2.0 배 W1) 에 붙지 않는다. 그 칸이 "더 지킨다" 가 아니다.
- seed 0 의 판정 (11절: 둘 다 가르지 못함) 은 지우지 않는다. 예측 13–18 은 seed 0 으로 읽은 대로 남는다 (43절). H-width-TF 는 PT-C-TF single 이 seed 하나라 seed 0 의 판정 (11절, 참) 으로 남는다.

### 16.1 Gate and long windows (seed 마다)

| 행 | seed | gate (checkpoint) | G-long W2 | G-long W3 |
|---|---|---|---|---|
| PT-C-TF multi | 0 | 5 / 5 | 1 / 5 (넘지 못함) | 0 / 5 |
| PT-C-TF multi | 1 | 5 / 5 | 5 / 5 | 0 / 5 |
| PT-C multi | 0 | 5 / 5 | 5 / 5 | 5 / 5 |
| PT-C multi | 1 | 5 / 5 | 5 / 5 | 5 / 5 |

- V-read: 0.993–1.003 (일곱 양).

### 16.2 Marks by amount (PT-C-TF multi − PT-C multi, rollout R̄, D [95 %])

읽기 글과 읽기 출력의 칸마다 표시를 옮겼다. report v2 의 18 칸과 같다 (multi_amount §91, Analyst 대조).

| 양 | W1 (step 4–12) | W2 (13–28; PT-C-TF 는 seed 1 하나) | W3 (29–53) |
|---|---|---|---|
| 0.5 배 | +0.002 [−0.025, +0.034] 다르지 않다 | −0.005 [−0.066, +0.063] 다르지 않다 | 읽지 않음 (PT-C-TF multi 의 범위 안 gate, W3) |
| 0.75 배 (학습) | −0.052 [−0.113, +0.027] 가르지 못함 | −0.121 [−0.293, +0.077] 가르지 못함 | 읽지 않음 (같음) |
| 1.25 배 | −0.007 [−0.069, +0.082] 다르지 않다 | −0.112 [−0.238, +0.045] 가르지 못함 | 읽지 않음 (같음) |
| 1.5 배 (학습) | +0.018 [−0.022, +0.066] 다르지 않다 | −0.033 [−0.122, +0.082] 가르지 못함 | 읽지 않음 (같음) |
| 2.0 배 (판정) | +0.054 [+0.032, +0.079] 가르지 못함 | +0.095 [+0.045, +0.151] 가르지 못함 | 읽지 않음 (같음) |
| 3.0 배 | +0.074 [+0.058, +0.090] 가르지 못함 | +0.140 [+0.108, +0.175] TF 가 더 지킨다, 단서 "덜 움직여 양이 남는 것과 가르지 않음" | 읽지 않음 (같음) |

- 셈: 다르지 않다 4, 가르지 못함 7, TF 가 더 지킨다 1, 읽지 않음 6.
- 3.0 배 W2 의 "더 지킨다" 는 판정 칸이 아니다 (서술). PT-C-TF 의 값이 seed 1 하나 (0.887) 이고, PT-C 의 두 seed (0.767, 0.727) 보다 크다. 38.3 의 m 단서가 붙는다. PT-C-TF multi 의 m(W1) 은 2.0 배에서 0.497 (seed 평균; seed 0.523, 0.471) 로 0.5 아래다. b 의 단서 줄은 붙지 않는다 (PT-C-TF 의 b 가 학습 양 모두에서 음수).
- 2.0 배 W2 는 D +0.095 로 "더 지킨다" 의 0.10 에 닿지 않아 가르지 못함이다.
- R̄ (2.0 배, seed 0 / seed 1): PT-C-TF multi W1 0.967 / 0.960, W2 0.978 (G-long 으로 뺌) / 0.888, W3 1.032 / 0.856 (둘 다 뺌). PT-C multi W1 0.908 / 0.911, W2 0.808 / 0.778, W3 0.660 / 0.556.

### 16.3 Attachments of 42.1 and 38.3 (서술)

| 행, seed | b W1 (0.75 / 1.0 / 1.5 배) | b W2 (1.0 배) | b W3 (1.0 배) | m W1 / W2 / W3 (2.0 배) | G-long W2, W3 |
|---|---|---|---|---|---|
| PT-C-TF multi 0 | −0.061 / −0.062 / −0.041 | −0.198 | −0.339 | 0.523 / 0.334 / 0.397 | 넘지 못함, 넘지 못함 |
| PT-C-TF multi 1 | −0.058 / −0.059 / −0.044 | −0.186 | −0.235 | 0.471 / 0.404 / 0.525 | 넘음, 넘지 못함 |
| PT-C multi 0 | +0.004 / +0.002 / +0.000 | +0.006 | +0.028 | 0.504 / 0.467 / 0.446 | 넘음, 넘음 |
| PT-C multi 1 | +0.005 / +0.003 / +0.001 | +0.035 | +0.107 | 0.507 / 0.478 / 0.470 | 넘음, 넘음 |

- PT-C-TF multi 는 두 seed 모두 학습 양에서 모래를 Enc-Dec 보다 4–6 % 작게 그리고 (b W1), 창이 길수록 더 작게 그린다. W2 의 G-long 은 1.0 배 |b(W2)| ≤ 0.20 인데, seed 0 은 −0.198 (checkpoint 마다 0.193–0.204) 로 문턱에 붙어 넘지 못했고 seed 1 은 −0.186 으로 넘었다. 두 seed 가 같은 쪽으로 같은 크기만큼 치우치고, 갈린 것은 문턱의 어느 쪽에 놓였는지다.
- seed 1 의 m(W1) 은 2.0 배에서 0.471 로 seed 0 (0.523) 보다 작다.

### 16.4 Limits

- card 와 함께 쓴 card (multi_amount §84 의 문장): "sand PT-C-TF multi s1 was evaluated on an RTX 3090 Ti while a training shared the card. An alone rerun of e30 gave identical tokens and 2 of 5,500 pixel cells 1 pixel apart (rel ≤ 1.2e-4); verdict quantities moved by < 1e-6. Against the RTX 3060 (s0 rows), pixel cells differ up to 1e-2 and verdict quantities up to 1e-4 (§80)."
- PT-C multi 의 m (multi_amount §87 의 문장): "PT-C multi's m comes from motion runs on an RTX 3060 (seed 0) and an RTX 3090 Ti (seed 1); on the shared arrays the seed-1 motion run is within 1.6e-3 of the RTX 3060 eval (§87), and on one checkpoint the card kind moved m by < 1e-4 (§80)."
- seed 1 의 PT-C multi 와 seed 0 의 모든 행은 host5 의 RTX 3060 에서 평가했다. 판정 칸의 D (+0.054) 는 card 가 움직인 크기 (1e-4) 보다 훨씬 크고, 표시의 문턱 (0.05, 0.10) 에서도 멀다.
- PyFleX 로 만든 sand_sim 이고 ACWM 장면이 아니다. 41절의 접촉 단서 (모든 양 E_c = 1.000) 는 바뀌지 않는다.

## 17 Corrections to 16 (2026-12-10T11:17:05 UTC, Analyst 의 대조 `analysis/multi_amount/result_compare_tf_sand_seeds_design.md` 94650b70, Lab 의 부탁)

16절의 값, 표시, 판정은 바뀌지 않는다. 글 네 곳을 고친다. 16절은 지우지 않는다.

- 16.3 의 G-long: "G-long 은 1.0 배 |b(W2)| ≤ 0.20 인데, seed 0 은 −0.198 … 로 문턱에 붙어 넘지 못했고 seed 1 은 −0.186 으로 넘었다" 는 틀렸다. G-long 의 양은 b 가 아닌 checkpoint 마다의 e(W) = |ln(Σ px_roll ÷ Σ px_EncDec)| 다 (설계 12.2). 1.0 배 e(W2) 는 seed 0 이 0.2001, 0.2043, 0.1934, 0.2029, 0.2002 (0.20 이하 하나, 1 / 5), seed 1 이 0.1843–0.1887 (5 / 5) 다. e(W3) 는 seed 0 이 0.318–0.352, seed 1 이 0.231–0.240 (둘 다 0 / 5) 다 (읽기 출력 c97ec911). 11.0 은 이 양을 맞게 e 로 적었다. 설계 42.1 의 괄호 "(1.0 배 |b(W2)| ≤ 0.20)" 가 G-long 을 b 로 적은 것이 잘못의 근원으로 보인다. 42.1 은 12.2 의 e(W) 로 읽는다.
  - 고친 글: "seed 0 의 e(W2) 는 0.193–0.204 로 문턱 0.20 에 붙어 넘지 못했고 (1 / 5), seed 1 은 0.184–0.189 로 넘었다 (5 / 5). 두 seed 의 b(W2) 는 −0.198 과 −0.186 으로 같은 쪽, 비슷한 크기다."
- 16.4 의 "판정 칸의 D (+0.054) 는 … 표시의 문턱 (0.05, 0.10) 에서도 멀다" 는 틀렸다. D 는 "다르지 않다" 의 0.05 에서 0.004 떨어져 있다. 맞는 것은 "card 가 움직인 크기 (1e-4) 보다 크다" 까지다. D 가 0.05 아래였다면 표시는 다르지 않다가 될 수 있었다 (구간도 ±0.10 안이어야 함).
- 16.2 의 3.0 배 W2 의 m 단서: 그 칸의 PT-C-TF 값은 seed 1 하나이므로, 설계 44절대로 단서의 m 은 그 칸에 든 seed 의 값 0.471 (seed 1 의 2.0 배 m(W1)) 이다. 0.497 (두 seed 평균) 이 아니다. 0.5 아래이므로 단서 줄은 바뀌지 않고 붙는다.
- 16.4 첫 줄의 이름 "card 와 함께 쓴 card" 는 글이 겹쳤다. "card 의 종류와 card 를 함께 쓴 학습" 으로 읽는다.

## Record

- 2026-12-09T02:44:06 UTC: 이 file 을 만들었다 (1절: sand_sim H-width 두 model 참, H-model 가르지 못함, 네 행 gate 넘음. 봉인 읽기를 열기 전).
- 2026-12-09T02:46:22 UTC: 2절을 더했다 (sand_sim 의 봉인 읽기와 견줌: 판정과 값이 같음, Paper 에는 긴 창 꼬리가 붙은 봉인 문장, 1.0 의 cloth mid4 서술 줄을 고침. 앞 판은 sha256 `95569637920c61f8`).
- 2026-12-09T08:56:52 UTC: 2절을 더했다 (전역 대 국소 W 의 봉인 읽기와 견줌: 판정, 확인, 값, 구간, 예측 5–7 모두 같음, 봉인 문장 옮김. 다른 것 없음. 앞 판은 sha256 `235693307d5dc92f` 다.
- 2026-12-09T08:58:38 UTC: 4절을 더했다 (41절 sand_sim 접촉 봉인 읽기와 견줌: 값, 단서 없음, 판정 유지가 모두 같음. 다른 것 없음). 앞 판은 sha256 `5c833c7e2da58f3b` 다.
- 2026-12-09T11:45:32 UTC: 5절을 더했다 (sand_sim 두 seed: H-width 두 model 참, H-model 가르지 못함, seed 1 의 네 행 gate 넘음, 예측 9–11 맞음, 12 틀림. 봉인 읽기를 열기 전). 앞 판은 sha256 `45231f4b97fddf28` 다.
- 2026-12-09T11:46:21 UTC: 6절을 더했다 (sand_sim 두 seed 의 봉인 읽기 a74044d6 과 견줌: gate, D, 구간, 판정, 예측 9–12 모두 같음, 봉인 문장의 긴 창 꼬리. 다른 것 없음). 앞 판은 sha256 `1c3c7b852f6ad2ae` 다.
- 2026-12-09T12:30:42 UTC: 7절을 더했다 (sand_sim PT-C-TF single: H-TF-sand (single) 참, H-TF-hold-sand (single) 참, 38.3 단서와 42.1 의 W2 줄 없음, W3 의 G-long 못 넘음과 copy R̄ 서술, 예측 15 맞음, 13·14·16–18 은 multi 뒤. 봉인 읽기를 열기 전). 앞 판은 sha256 `77eee8bca0c5fb59` 다.
- 2026-12-09T12:32:26 UTC: 8절을 더했다 (PT-C-TF single 의 봉인 읽기 b8f7f5ad 와 견줌: 판정, D, 단서 같음. W3 는 봉인 읽기대로 읽지 않음, 예측 17 은 multi 뒤까지 아직). 앞 판은 sha256 `21c5f52281227e96` 다.
- 2026-12-09T13:14:35 UTC: 9절을 더했다 (water_sim seed 0: 세 판정과 예측 6, 7 은 seed 1 이 없어 읽지 못함 (Lab 의 결정, 36.1), seed 0 의 값과 표시는 서술 (H-width 두 견줌 multi 가 더 지킴, H-model 다르지 않다), 네 행 gate 넘음, seed 1 은 16:30Z 시작. 봉인 읽기를 열기 전). 앞 판은 sha256 `b3b79518edb4ff4e` 다.
- 2026-12-09T13:17:28 UTC: 10절을 더했다 (water_sim seed 0 의 봉인 읽기 v7 001b872a, v8 555d3bbf 와 견줌: 판정 읽지 못함, 값, 서술 표시 모두 같음. 예측 2 는 봉인 읽기의 맞음을 따름). 앞 판은 sha256 `5ad364422758d635` 다.
- 2026-12-09T20:03:23 UTC: 11절을 더했다 (sand_sim PT-C-TF multi seed 0: gate 5 / 5, H-TF-sand (multi) 가르지 못함 (D +0.059), H-TF-hold-sand (multi) 가르지 못함, H-width-TF 참 (D +0.179), 단서 없음, W2 G-long 1 / 5 (문턱에 아주 가까운 실패) 로 W2·W3 읽지 않음, 예측 13 맞음, 14 틀림, 16 맞음, 17 틀림, 18 맞음. 봉인 읽기를 열기 전). 앞 판은 sha256 `749a87dfbbfbd10b` 다.
- 2026-12-09T20:04:47 UTC: 12절을 더했다 (sand PT-C-TF multi 의 봉인 읽기 판 b 와 견줌: gate, G-long, R̄, D, 판정, 단서, 예측이 같음; 11.1 의 DINO-WM multi W3 G-long 고침 (넘지 못함, 판정 밖); 예측 14 는 틀림이 맞음 (판정이 읽혔고 참이 아님, 예측 5, 12 와 같은 법), Engineer 70절의 가르지 못함은 판정 표시를 옮긴 것). 앞 판은 sha256 `2889b922fb6fd960` 다.
- 2026-12-09T20:18:40 UTC: 13절을 더했다 (water_sim 두 seed: seed 1 네 행 gate 넘음, H-width (DINO-WM) 참 (D +0.510), H-width (PT-C) 참 (D +0.489), H-model 거짓 (다르지 않다, D +0.043), W2·W3 읽지 않음 (seed 1 은 네 행 모두 G-long 실패), table 밖 물 단서 없음, 예측 2 맞음, 6 맞음, 7 틀림. 봉인 읽기를 열기 전). 앞 판은 sha256 `6ffa8bf44626811f` 다.
- 2026-12-09T20:20:44 UTC: 14절을 더했다 (water_sim 두 seed 의 봉인 읽기와 견줌: gate, R̄, D, 판정 셋, seed 조건, G-long, 예측 2, 6 맞음과 7 틀림이 같음; 봉인 글의 W2 까닭이 H-width (PT-C) 에는 PT-C single 이라는 글 하나 (판정 밖)). 앞 판은 sha256 `990392ee4f74e9ef` 다.
- 2026-12-09T20:24:12 UTC: 15절을 더했다 (13.0 의 seed 평균 고침: DINO-WM multi 0.532, PT-C single 0.086, 두 seed 의 폭 0.016 안; D, 구간, 판정은 같음. Engineer 58절, Lab 이 전함). 앞 판은 sha256 `6bdb413a5da30802` 다.
- 2026-12-10T11:13:45 UTC: 16절을 더했다 (sand_sim PT-C-TF multi 두 seed: H-TF-sand (multi) 가르지 못함 (두 seed, D +0.054), H-TF-hold-sand (multi) 가르지 못함 (두 seed), G-long W2 는 seed 0 못 넘음 · seed 1 넘음, W3 두 seed 못 넘음, 양마다 18 칸의 표시 (읽기 출력에서; 3.0 배 W2 만 TF 가 더 지킨다, m 단서), 42.1 · 38.3 의 병기, card 한계 §84 · §87, Analyst 의 노출. Lab 의 부탁, Engineer 값 V 와 봉인 읽기 뒤). 앞 판은 sha256 `9f25ea2f36fd2f0b` 다.
- 2026-12-10T11:17:05 UTC: 17절을 더했다 (16절의 글 고침 넷: G-long 의 양은 e(W) (seed 0 0.193–0.204 1 / 5, seed 1 0.184–0.189 5 / 5), 42.1 의 |b(W2)| 괄호는 12.2 의 e(W) 로 읽음, 판정 칸 D 는 0.05 에서 0.004, 3.0 배 W2 의 m 단서는 seed 1 의 0.471, 16.4 첫 줄의 겹친 글. Analyst 의 대조 94650b70, Lab 의 부탁). 값과 판정은 바뀌지 않았다. 앞 판은 sha256 `64908c78879ce183` 다.
