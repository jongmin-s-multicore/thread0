# The PT-C recipe on other datasets: result

- 설계: `design.md` (sha256 `761470f64cbc6f6d`, 20절까지). 판정 규칙은 4절, 12–13절, 15절이다.
- 이 file 은 뒤에 덧붙이기만 한다. 1절은 Push Sand 와 이 설계의 판정 (4.3) 이다. Pour Water (16절) 는 값이 나오면 새 절로 쓴다.
- 말하는 범위: 각 dataset 의 원래 InD 와 OoD, PT-C seed 하나 (Push Sand 0, PhyWorld 2), 기준 DINO-WM 저장 run 하나다.

## Note: what was seen before this file

1. 설계 0절의 노출: PhyWorld seed 0, 1 의 값, ACWM 의 10월 DINO-WM 값 (Push Sand 의 Enc-Dec 83 %, rollout 이 학습 때의 양으로 감).
2. PhyWorld seed 2 의 gate S 값은 Engineer 기록 (`shared/engineer/20261208_ptc_other_datasets.md` 20절) 에서 보았다. 이 file 의 1.3 은 그 값을 옮긴다.
3. Push Sand 의 값은 이 절을 쓰기 전에 아무 message 에서도 보지 않았다. Analyst 의 봉인 읽기 (`analysis/ptc_other_datasets/reading_sand.md`) 는 이 절이 lab-snap 에 들어간 뒤에 연다.

## 1 Push Sand, and the paper's sentence (2026-12-08T15:02:42 UTC, 봉인 읽기를 열기 전)

### 1.0 Sentences for Paper

- Push Sand (모래의 양 2 배, PT-C seed 0, 예비): PT-C 와 DINO-WM 이 "다르지 않다". rollout retention R̄ (step 4–12) 은 PT-C 0.383, DINO-WM 0.392 이고 차는 −0.010 [−0.030, +0.010] 이다. 두 model 모두 OoD 모래 양의 차를 rollout 에서 약 40 % 만 남긴다.
- PhyWorld (공의 가로 속도, PT-C seed 2): "읽지 않음 (gate)". seed 2 의 다섯 checkpoint 모두 ID one step 의 gate S 를 넘지 못했다 (평균 2.27–2.31 이나 slope 0.77–0.79, 문턱 2.30 과 0.8).
- Cloth Move 와 PhyWorld seed 3 은 마감으로 하지 않았다 (15절).
- 논문의 말 (4.3, 읽은 dataset 만으로): "PT-C 의 recipe 를 바꾸지 않고 Push Sand 에 학습하면, 모래의 양 2 배에서 DINO-WM 과 다르지 않았다 (seed 하나, 예비). 이득은 Push Sand 의 모래 양에서는 나오지 않았다. PhyWorld 의 공 속도는 PT-C 가 범위 안 gate 를 넘지 못해 읽지 않았다." 넓어진다고 쓰지 않는다. cloth_sim 의 결과를 일반 원리로 쓰지 않는다.

### 1.1 Inputs

- 출력: `runs/ptc_other/sand/eval/` 의 npz 여섯 (DINOWM_sand, PTC_sand_s0_e26..e30). Hardware 의 run (host0 RTX 3060, 2026-12-08T14:37:24Z–14:43:25Z, rc 0). code `po_sand_eval.py` bf83531a (통과판). Engineer 의 끝 확인 (기록 35절) 통과.
- Designer 의 계산: `designer_calc/sand_calc.py` (sha256 `94f2d2725609a4c6`), 출력 `designer_calc/sand_calc.json` (`194922285542660d`). 법은 4.1, 12.1, 12.2, 13.2 (7) 다. r(k) 는 (OoD 평균 − InD 평균) 의 예측 pixel ÷ 같은 차의 Enc-Dec pixel, R̄ 은 남은 step 의 평균, PT-C 는 checkpoint 다섯의 R̄ 평균이다. 구간은 양마다 `default_rng(0)`, 10,000 번, OoD episode 먼저, 같은 뽑기를 모든 행에.
- 단서 (Engineer 기록 35절): z1/copy 가 두 행 사이에 bit 같지 않다 (상대 최대 0.36 % InD, 0.22 % OoD). 두 행이 실제 token 을 다른 길로 내는 것으로 보인다. G3 는 각 행이 자기 copy 로 나눈다. PT-C 의 G3 (0.795) 에 0.36 % 를 더해도 0.80 아래다.
- V-repro (`sand/vrepro.json`): 기준 DINO-WM 의 10월 법 r(k) (k = 1–12) 이 저장 값과 최대 1.1e-4 차로 맞았다.
- card: 학습 host1, 평가 host0 (둘 다 RTX 3060). 14절과 20절대로 판정에 쓰지 않는다.

### 1.2 Push Sand

| 칸 | DINO-WM | PT-C (e26–e30) | 문턱 |
|---|---|---|---|
| G1 (InD Enc-Dec ÷ 실제, step 4–12) | 0.977 | 0.977 (다섯 같음) | 0.90–1.10 |
| G2 (InD rollout 크기 오차 e) | 0.019 | 0.008–0.009 | ≤ 0.10 |
| G3 (InD one step token 오차 ÷ copy) | 0.448 | 0.793–0.795 | ≤ 0.80 |
| gate | 넘음 | 5/5 | 넷 이상 |
| V-read (OoD Enc-Dec ÷ 실제) | 0.855 | 같음 | ≥ 0.70 |
| 작은 차 규칙 (Enc-Dec 의 group 차 < 256 px 인 step 을 뺌) | 뺀 step 없음 (차 1,395–1,491 px) | 같음 | 넷 이상 남음 |

| 양 | DINO-WM R̄ [95 %] | PT-C R̄ [95 %] | D = PT-C − DINO-WM [95 %] | 표시 |
|---|---|---|---|---|
| rollout (판정) | 0.392 [0.370, 0.414] | 0.383 [0.351, 0.411] | −0.010 [−0.030, +0.010] | 다르지 않다 |
| one step (서술) | 0.816 [0.807, 0.825] | 0.749 [0.734, 0.765] | −0.067 [−0.078, −0.056] | 가르지 못함 |

- r(k) (k = 4–12, rollout): DINO-WM 0.74, 0.58, 0.46, 0.37, 0.33, 0.30, 0.28, 0.25, 0.23. PT-C e30 0.67, 0.50, 0.44, 0.38, 0.34, 0.30, 0.29, 0.27, 0.25. PT-C 는 앞 step 에서 낮고 뒤 step 에서 조금 높아, 평균이 거의 같다.
- PT-C 의 checkpoint 다섯은 R̄ 이 0.382–0.383 으로 거의 같다.
- 서술: one step 에서 PT-C 는 OoD 모래 양의 차를 DINO-WM 보다 덜 남긴다 (0.75 대 0.82). G3 도 PT-C 가 문턱 0.80 에 가까운 0.79 로, 한 step 의 token 예측이 DINO-WM (0.45) 보다 copy 에 가깝다. cloth mid4 의 대안 S ("한 step 에 덜 움직임") 와 같은 쪽이다 (판정 밖).

### 1.3 PhyWorld (Engineer 기록 20절, 서술)

- PT-C seed 2 (host2): checkpoint 다섯 모두 id_one_step 이 gate S 를 넘지 못했다 (0/5). e26 2.266 (slope 0.774), e28 2.293 (0.786), e30 2.306 (slope 0.788 < 0.8). 실제 frame 읽기는 넘었다. DINO-WM step 60,000 은 2.487, slope 1.002 로 넘었다.
- 15절대로 PhyWorld 는 "읽지 않음 (gate)" 이다. seed 0, 1 (0절의 노출) 은 판정에 세지 않는다. seed 1 도 gate S 를 하나만 넘었다.
- 4.4 의 seed 1 진단 (CPU, 서술) 은 이 result 에서 내지 않았다 (마감).

### 1.4 The paper's sentence (4.3, 12.1)

| dataset | 표시 |
|---|---|
| Push Sand | 다르지 않다 (seed 하나, 예비) |
| PhyWorld | 읽지 않음 (gate S, seed 2) |
| Cloth Move | 하지 않음 (마감, 15절) |

- 4.3 의 마지막 줄 ("읽지 않음이 섞임: 읽은 dataset 만으로 위의 표를 쓰고, 읽지 않은 dataset 과 까닭을 적는다") 을 쓴다. 읽은 dataset 은 Push Sand 하나이고 "다르지 않다" 라 "이득은 Push Sand 에서는 나오지 않았다" 를 쓴다. 4.3 의 셋째 줄 ("이득은 cloth_sim 의 크기에서만 보였다") 은 두 dataset 을 모두 읽어야 쓰는 말이라 쓰지 않는다.

### 1.5 Predictions read here

| # | Quantity | 예상 | 결과 |
|---|---|---|---|
| 1 | PT-C (sand) 가 gate 를 넘는다 | 65 % | 맞음 (5/5) |
| 2 | Push Sand 의 표시가 "PT-C 가 더 지킨다" | 30 % | 틀림 (다르지 않다) |
| 3 | PhyWorld seed 2, 3 이 모두 gate S 를 넘는다 | 45 % | 틀림 (seed 2 가 넘지 못함, seed 3 은 뺌) |
| 4 | PhyWorld rollout 의 두 seed 문장이 "더 따라간다 (두 seed)" | 10 % | 읽지 못함 (seed 3 을 뺌, 15절) |
| 5 | 4.3 이 "넓어진다" | 7 % | 틀림 |
| 6 | 4.3 이 "이득은 cloth_sim 의 크기에서만" | 45 % | 읽지 못함 (PhyWorld 를 읽지 않음) |
| 7 | Cloth Move 의 표시가 "PT-C 가 더 지킨다" | 40 % | 읽지 못함 (마감) |

## 2 Comparison with the Analyst's sealed reading, and a correction: Push Sand is not read (2026-12-08T15:04:38 UTC)

- 연 것: `results/lab/analysis/ptc_other_datasets/reading_sand.md` (sha256 `d3e2b35c1778d975`), 출력 `po_read_20261208T150054Z.json` (`be4317115b249289`), 봉인 script po_read_v4 (1f20da83). 1절이 lab-snap a46014e2 (15:03:36Z) 에 들어간 뒤에 열었다.

### 2.0 Sentences for Paper (1.0 을 바꿔 읽음)

- Push Sand (PT-C seed 0): "읽지 않음 (PT-C 의 gate)". PT-C 의 checkpoint 다섯 가운데 하나만 범위 안 gate 를 넘었다 (넷 이상이 필요). 넘지 못한 칸은 one step token 오차 G3 하나이고, 넷이 문턱 0.80 을 0.0007–0.0009 넘었다 (0.8007–0.8009).
- PhyWorld (PT-C seed 2): "읽지 않음 (gate)" (1.3, 바뀌지 않음).
- 논문의 말 (4.3): 두 dataset 모두 판정을 내지 못했다. "PT-C 의 recipe 를 바꾸지 않고 다른 dataset 에 학습하면, Push Sand 와 PhyWorld 모두 범위 안 gate 를 넘지 못해 범위 밖 양을 판정하지 않았다 (seed 하나씩)." 넓어진다고도, 이득이 cloth_sim 에서만 보였다고도 쓰지 않는다. Cloth Move 와 PhyWorld seed 3 은 마감으로 하지 않았다.
- 서술 (판정에 쓰지 않음): gate 를 넘지 못한 Push Sand 의 값은 rollout R̄ PT-C 0.383, DINO-WM 0.392 (차 −0.010) 다. 두 model 모두 OoD 모래 양의 차를 rollout 에서 약 40 % 만 남긴다.

### 2.1 Correction: G3 (Designer 의 잘못)

- 1.2 의 G3 는 InD 의 z1 과 copy 를 episode 와 step 에 걸쳐 모두 더한 비로 냈다. 이 설계의 gate 는 cloth mid4 의 gate 이고, mid4 의 E1 은 episode 마다 (step 4–12 의 z1 평균) ÷ (copy 평균) 을 낸 뒤 episode 에 걸쳐 평균한다 (`results/cloth_mid4/m4_report.py` 의 `e1_of`). 봉인 script 도 같은 법이다.
- mid4 의 법으로 Designer 가 다시 낸 값 (같은 npz): DINO-WM 0.4541, PT-C e26 0.7996, e27 0.8007, e28 0.8007, e29 0.8009, e30 0.8008. 봉인 읽기와 같다. PT-C 는 1/5 이라 gate 를 넘지 못한다.
- 1.0 의 Push Sand 판정 ("다르지 않다"), 1.2 의 G3 줄과 gate 줄, 1.4 의 표와 문장, 1.5 의 예측 1, 2, 6 은 이 절로 바꿔 읽는다. `designer_calc/sand_calc.py` 와 그 json 은 고치지 않고 남긴다 (G3 만 다른 법).
- 단서 (서술, 판정은 규칙대로): 넷의 초과 (0.0007–0.0009) 는 G3 의 약 0.1 % 다. Engineer 가 적은 두 행 사이의 copy 차 (상대 최대 0.36 %) 보다 작다. G3 는 각 행이 자기 copy 로 나누므로 이 차는 PT-C 의 G3 에 들지 않는다. 규칙의 문턱을 값 뒤에 바꾸지 않는다.

### 2.2 Same and different

- 같은 것: G1 (0.977), G2 (DINO-WM 0.019, PT-C 0.008–0.009), V-read 0.855, 작은 차로 뺀 step 없음, V-repro (최대 1.1e-4). R̄ rollout (PT-C 0.383, DINO-WM 0.392, D −0.010, 구간 끝 0.001 안 차), one step (0.749, 0.816, D −0.067). PhyWorld 의 읽지 않음 (gate).
- 다른 것: G3 의 법 (2.1). 봉인 읽기가 맞다. 그 때문에 Push Sand 의 표시, 4.3 의 말, 예측 1 이 달랐다. 예측 3 은 봉인 읽기가 "seed 3 을 뺌", 이 file 이 "틀림 (seed 2 가 넘지 못함)" 이다 (seed 2 하나로 이미 정해짐).

### 2.3 Predictions (1.5 를 바꿔 읽음)

| # | Quantity | 예상 | 결과 |
|---|---|---|---|
| 1 | PT-C (sand) 가 gate 를 넘는다 | 65 % | 틀림 (1/5, G3) |
| 2 | Push Sand 의 표시가 "PT-C 가 더 지킨다" | 30 % | 읽지 못함 (gate) |
| 3 | PhyWorld seed 2, 3 이 모두 gate S 를 넘는다 | 45 % | 틀림 (seed 2 가 넘지 못함, seed 3 은 뺌) |
| 4 | PhyWorld 두 seed 문장 | 10 % | 읽지 못함 (seed 3 을 뺌) |
| 5 | 4.3 이 "넓어진다" | 7 % | 읽지 못함 (두 dataset 모두 gate) |
| 6 | 4.3 이 "이득은 cloth_sim 의 크기에서만" | 45 % | 읽지 못함 (같은 까닭) |
| 7 | Cloth Move | 40 % | 읽지 못함 (마감) |

- Pour Water 의 예측 (16.5) 은 그 값이 나온 뒤에 적는다.

## 3 Push Sand videos (2026-12-08T15:56:52 UTC, Analyst 의 영상 분석, 서술)

- 읽은 것: `results/lab/analysis/ptc_other_datasets/video_analysis_sand.md` (sha256 `644fd502059f09ce`). 칸 GT | DINO-WM (model_18) | PT-C (seed 0, e30), 범위 안 episode 0–2 와 2 배 episode 0–4 의 step 4, 8, 12. 모두 기준 run 의 decoder 로 그렸다. PT-C 는 gate 를 넘지 못한 행이라 판정에 쓰지 않는다.
- 범위 안: 두 model 모두 모래 덩어리의 자리와 꼴을 step 12 까지 따라간다. 판이 끌고 간 가는 모래 줄은 두 model 모두 일부만 그린다.
- 2 배 모래: 두 model 모두 step 4 부터 모래를 GT 보다 좁게 그리고 step 12 에서 그 차가 커진다. 줄어든 정도는 눈으로 비슷하다. 1.2 의 R̄ (PT-C 0.383, DINO-WM 0.392) 과 같은 쪽이다.
- PT-C 의 그림은 모래 안에 흰 점과 흐린 자리가 더 많고, 판이 흐리거나 두 조각으로 그려진 frame 이 있다. DINO-WM 의 가장자리가 더 매끈하다. PT-C 의 G3 (one step token 오차 0.80 근처) 와 같은 쪽이다.
- 한계: episode 여덟, step 셋.

## 4 Pour Water (2026-12-09T01:59:39 UTC, 봉인 읽기를 열기 전)

- 노출: Lab 과 Analyst 의 message 에는 file 이름과 sha 만 있었다. 아래 값은 Designer 가 평가 출력에서 따로 냈다. 봉인 읽기 (`reading_pour.md`, `po_read_20261209T015658Z.json`, `predictions.md`) 는 이 절이 lab-snap 에 들어간 뒤에 연다.

### 4.0 Sentences for Paper

- 16.4 의 문장 (물 많음, 판정): "물의 양에서 PT-C 와 DINO-WM 의 차는 가르지 못했다 (seed 하나, 예비)". 물 많음의 rollout R̄ 은 PT-C 0.055, DINO-WM 0.094, D −0.039 [−0.180, +0.067] 이다.
- 두 model 모두 rollout 50–59 step 에서 컵의 처음 물 양의 차를 상자 띠에 거의 남기지 않는다 (물 많음 R̄ 0.040 … 0.094, 물 적음 −0.009 … +0.133). 10월의 DINO-WM 기록 (상자에 부은 물이 처음 양과 거의 상관이 없음) 과 같은 쪽이고, PT-C 도 같은 자리에 있다.
- 물 적음 (둘째): "PT-C 가 더 지킨다" (D +0.136 [+0.083, +0.190]). 다만 두 값이 모두 작다 (PT-C 0.127, DINO-WM −0.009). 판정은 물 많음으로 내므로 이 표시는 판정에 들지 않는다.
- one step (서술): 두 model 모두 처음 물 양의 차를 대부분 남긴다 (R̄ 0.81–0.92). 물 많음에서 PT-C 0.916, DINO-WM 0.812 (D +0.103 [+0.074, +0.132]), 물 적음에서 0.914, 0.877 (D +0.037). one step 은 지키고 rollout 은 범위 안 쪽으로 옮기는 꼴이 두 model 에 같다.

### 4.1 Values (16.3, 17, 19절의 법, 상자 띠, model step 50–59)

| 칸 | DINO-WM (train_pw_h1f5 epoch 6) | PT-C s0 (e26–e30) |
|---|---|---|
| G1 (InD Enc-Dec ÷ 실제) | 0.996 | 0.996 |
| G2 (InD e, 50–59 평균, 문턱 0.20) | 0.042 | 0.046–0.068 |
| G3 (InD E1, step 4–59, 문턱 0.80) | 0.464 | 0.690–0.691 |
| gate | 넘음 | 5 / 5 |

| group | rollout R̄: DINO-WM | PT-C (checkpoint 다섯) | D [95 %] | 표시 | one step R̄: DINO-WM, PT-C, D [95 %] |
|---|---|---|---|---|---|
| 물 많음 (판정) | 0.094 | 0.055 (0.040–0.074) | −0.039 [−0.180, +0.067] | 가르지 못함 | 0.812, 0.916, +0.103 [+0.074, +0.132] |
| 물 적음 (둘째) | −0.009 | 0.127 (0.119–0.133) | +0.136 [+0.083, +0.190] | PT-C 가 더 지킨다 | 0.877, 0.914, +0.037 [+0.001, +0.074] |

- V-read: Enc-Dec ÷ 실제 가 물 많음 0.966, 물 적음 0.989 로 0.70 을 넘는다. 작은 차의 규칙: 두 group 모두 열 step 의 Enc-Dec group 차가 256 px 을 넘어 (물 많음 +350 … +379, 물 적음 −639 … −559) 뺀 step 이 없다.
- V-repro: 기준 DINO-WM 의 10월 법 (M3) 의 물 pixel 이 10월 값과 상대 최대 2.0e-5 로 통과 (`runs/ptc_other/pour/vrepro.json`).
- G3 는 mid4 의 `e1_of` 의 법 (episode 마다 z1 평균 ÷ copy 평균, episode 에 걸쳐 평균) 을 step 4–59 에 썼다 (2.1 의 고침과 같은 법).
- 평가는 super 의 RTX 3060 에서 2026-12-08T20:27:27Z 에 끝났다 (22절의 04:00Z 안).
- 표시는 4.1 의 표 (0.10, 0.05) 이고, 구간은 group 마다 `default_rng(0)` 의 episode bootstrap (10,000 번, OoD group 먼저) 이다.
- Designer 의 계산: `designer_calc/pour_calc.py` (sha256 `db12d52af8698ab7`), 출력 `pour_calc.json` (`17c32bd4b85c6dc0`).

### 4.2 Predictions read here

| # | Quantity | 예상 | 결과 |
|---|---|---|---|
| 10 | PT-C (pour) 가 gate 를 넘는다 | 55 % | 맞음 (5 / 5) |
| 11 | 물 많음에서 "PT-C 가 더 지킨다" | 25 % | 틀림 (가르지 못함) |
| 12 | 마감 안에 판정이 나온다 | 20 % | 맞음 (04:00Z 로 읽음, 22절) |

## 5 Comparison of 4 with the sealed reading of Pour Water (2026-12-09T02:02:01 UTC)

- 연 것: `results/lab/analysis/ptc_other_datasets/reading_pour.md` (sha256 `1be37a08a6004b2d`), 출력 `po_read_20261209T015658Z.json` (`80d40a6dfd78d76d`, po_read_v5), 예측 기록 `predictions.md` (`a2c11132591d540f`). 4절이 lab-snap 5ffe2379 (02:01:46Z) 에 들어간 뒤에 열었다.
- 같은 것: 두 행의 gate (G1 0.996, G2, G3 의 checkpoint 마다 값, PT-C 5 / 5, DINO-WM 넘음), V-read (0.966, 0.989), 작은 차로 뺀 step 없음, 두 group 의 rollout R̄ 과 D 와 표시 (물 많음 가르지 못함, 물 적음 PT-C 가 더 지킨다), one step 의 D, 예측 10 맞음, 11 틀림, 12 맞음.
- 구간의 끝이 0.001–0.003 다르다 (물 많음 [−0.180, +0.067] 대 봉인 [−0.177, +0.066], one step 의 아래 끝 0.074 대 0.075). 뽑기의 차례 꼴의 차로 보고, 표시는 같다.
- 봉인 문장: "물의 양: 가르지 못함 (seed 하나, 예비). 물 적음에서는 PT-C 가 더 지킨다". 4.0 과 같은 뜻이다. Paper 에는 봉인 문장을 쓴다.
- 봉인 읽기에만 있는 것 (서술, 판정 밖): 화면 전체의 물 pixel 로 내면 물 많음 rollout D +0.011 (가르지 못함), 물 적음 D +0.114 (PT-C 가 더 지킨다) 다. 상자 띠와 같은 쪽이다.
- 다른 것은 없다.

## Record

- 2026-12-08T15:02:42 UTC: 이 file 을 만들었다 (1절: Push Sand, PhyWorld, 4.3 의 말).
- 2026-12-08T15:04:38 UTC: 2절을 더했다 (봉인 읽기와 견줌, G3 의 고침: Push Sand 는 읽지 않음 (PT-C 의 gate)).
- 2026-12-08T15:56:52 UTC: 3절을 더했다 (Analyst 의 영상 분석, 서술).
- 2026-12-09T01:59:39 UTC: 4절을 더했다 (Pour Water: 두 행 gate 넘음 (PT-C 5 / 5), 물 많음 rollout R̄ 가르지 못함 (D −0.039), 물 적음 PT-C 가 더 지킨다 (둘째), 예측 10 맞음, 11 틀림, 12 맞음. 봉인 읽기를 열기 전. 앞 판은 sha256 `f89cc73a4b730803`).
- 2026-12-09T02:02:01 UTC: 5절을 더했다 (Pour Water 의 봉인 읽기와 견줌: 판정, 값, 표시, 예측이 같음, 구간 끝 0.001–0.003 차. 앞 판은 sha256 `ffb4f15b4d52b15e`).
