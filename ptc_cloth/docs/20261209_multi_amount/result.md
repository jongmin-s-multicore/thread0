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

## Record

- 2026-12-09T02:44:06 UTC: 이 file 을 만들었다 (1절: sand_sim H-width 두 model 참, H-model 가르지 못함, 네 행 gate 넘음. 봉인 읽기를 열기 전).
- 2026-12-09T02:46:22 UTC: 2절을 더했다 (sand_sim 의 봉인 읽기와 견줌: 판정과 값이 같음, Paper 에는 긴 창 꼬리가 붙은 봉인 문장, 1.0 의 cloth mid4 서술 줄을 고침. 앞 판은 sha256 `95569637920c61f8`).
