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
- 평가는 remote host 의 RTX 3060 에서 2026-12-08T20:27:27Z 에 끝났다 (22절의 04:00Z 안).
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

## 6 Pour Water R-TF seed 0 (2026-12-09T19:49:25 UTC, 봉인 읽기를 열기 전)

- 노출: Lab 의 message 에는 Engineer 값 V 의 통과 (기록 57절), 보고 v4 의 file 이름과 sha (`values.json` 15f7a4df), 판정 밖의 글 한 곳 (물 적음 PT-C 대 DINO-WM 의 서술 표시) 이 있었다. 아래 값은 Designer 가 평가 출력에서 따로 냈고, 보고 v4 의 `tables.md` 와 견주었다. 봉인 읽기는 이 절이 lab-snap 에 들어간 뒤에 연다.
- 규칙: 설계 25–28절. 표시의 문턱은 0.10, 0.05 이고 "다르지 않다" 의 구간 끝은 넣지 않는다 (28절).

### 6.0 Sentences for Lab and Paper

- `H-tf-pour-R` (물 많음, step 50–59 상자 띠 R̄): 거짓. R-TF 가 덜 지킨다 (seed 하나, 예비; 원본의 물 많음 시험은 처음부터 컵 밖 물이 있다 (5.6 %)). R̄ 은 R-TF −0.238, PT-C 0.055, D −0.293 [−0.442, −0.108] 이다. R-TF 는 DINO-WM (0.094) 보다도 덜 지킨다 (D −0.332 [−0.489, −0.162]).
- `H-tf-pour-R-hold` (교체 유지 관점): 물 많음 못 미침, 물 적음 가르지 못함 (D +0.101 [−0.077, +0.327]).
- `H-tf-pour-early-hold` (물 많음, 붓기 전 이른 채움): 참. 다르지 않다 (Δ_r −0.011 [−0.018, −0.004]; seed 하나, 예비; 원본의 물 많음 시험은 처음부터 컵 밖 물이 있다 (5.6 %)).
- 25.3 의 단서 둘을 붙이지 않는다. 둘 모두 "R-TF 가 더 지킨다" 가 나온 경우에 한해 붙는다.
- 교체에 대한 읽기: 이 시험에서 R-TF 는 PT-C 를 대신할 근거가 없다. gate 는 넘었으나 끝 물 양의 차를 PT-C 보다 덜 남기고, 이른 채움은 PT-C 와 같은 정도로 적다.
- 서술 (판정 밖, 값을 본 뒤의 읽기): R-TF 의 이른 채움이 적은 것은 상자의 물이 늦게 차는 것과 함께 나온다. 채움 시점 차 Δt_pour (R-TF − Real, 자격 episode, checkpoint 다섯의 평균) 는 물 많음 +9.7 step (중앙값 +10.2), 물 적음 +8.8, 범위 안 +7.3 이다. PT-C 는 +2.2, −0.8, +0.5, DINO-WM 은 −10.8, −1.8, +0.2 다. 범위 안 치우침도 같은 쪽이다. R-TF 의 `b_ind(20–29)` 는 −2.62 (exp 0.073) 로, 붓는 가운데의 상자 물을 Enc-Dec 의 약 7 % 만 그린다. 움직임 비율 m(50–59) 도 R-TF 가 0.04–0.05 로 PT-C (0.14–0.18) 의 약 3 분의 1 이다 (보고 v4 의 값). 이른 채움의 판정 "참" 은 "R-TF 가 붓는 때를 맞춘다" 로 읽지 않는다. "R-TF 는 미리 그리지 않고 늦게 그린다" 로 읽는다.

### 6.1 Values

| 칸 | DINO-WM (train_pw_h1f5 e6) | PT-C s0 (e26–e30) | R-TF s0 (e26–e30) |
|---|---|---|---|
| G1 (InD Enc-Dec ÷ 실제) | 0.996 | 0.996 | 0.996 |
| G2 (InD e, 50–59, 문턱 0.20) | 0.042 | 0.046–0.068 | 0.170–0.183 |
| G3 (InD E1, 4–59, 문턱 0.80) | 0.464 | 0.690–0.691 | 0.597–0.598 |
| gate | 넘음 | 5 / 5 | 5 / 5 |

| group | 양 | R-TF | PT-C | DINO-WM | R-TF − PT-C [95 %] | 표시 | R-TF − DINO-WM [95 %] | PT-C − DINO-WM [95 %] |
|---|---|---|---|---|---|---|---|---|
| 물 많음 (판정) | rollout | −0.238 | 0.055 | 0.094 | −0.293 [−0.442, −0.108] | R-TF 가 덜 지킨다 | −0.332 [−0.489, −0.162] | −0.039 [−0.180, +0.067] 가르지 못함 |
| 물 많음 | one step | 0.921 | 0.916 | 0.812 | +0.006 [−0.002, +0.014] | 다르지 않다 | +0.109 [+0.085, +0.134] | +0.103 [+0.074, +0.132] PT-C 가 더 지킨다 |
| 물 적음 (둘째) | rollout | 0.228 | 0.127 | −0.009 | +0.101 [−0.077, +0.327] | 가르지 못함 | +0.237 [+0.072, +0.444] | +0.136 [+0.083, +0.190] PT-C 가 더 지킨다 |
| 물 적음 | one step | 0.931 | 0.914 | 0.877 | +0.017 [+0.007, +0.026] | 다르지 않다 | +0.054 [+0.021, +0.086] | +0.037 [+0.001, +0.074] 다르지 않다 |

- V-read: 물 많음 0.966, 물 적음 0.989 (0.70 을 넘음). 작은 차의 규칙: 두 group 모두 열 step 이 남는다. 세 행의 Enc-Dec 와 실제 pixel 은 같은 값이다.
- 물 적음의 PT-C − DINO-WM 표시는 "PT-C 가 더 지킨다" 다 (4.1 과 같음, 서술).
- 물 많음 rollout 에서 R-TF 의 R̄ 이 음수다. 물이 많은 episode 의 상자 물을 범위 안 episode 보다 적게 그린다는 뜻이다.

| group | 자격 / 전체 | V-early-read | r_early: Real, Enc-Dec | DINO-WM (S_early) | PT-C (S_early) | R-TF (S_early) | Δ_r (R-TF − PT-C) [95 %] | 표시 |
|---|---|---|---|---|---|---|---|---|
| 물 많음 (판정) | 24 / 24 | 넘음 (Enc-Dec P_early 8.5 px, |Δt| 중앙값 0) | 0.007, 0.004 | 0.546 (0.958) | 0.011 (0.050) | 0.001 (0.000) | −0.011 [−0.018, −0.004] | 다르지 않다 |
| 물 적음 | 26 / 26 | 넘음 (1.8 px, 1) | 0.004, 0.001 | 0.031 (0.192) | 0.009 (0.023) | 0.000 (0.000) | −0.009 [−0.012, −0.007] | 다르지 않다 |
| 범위 안 | 50 / 50 | 넘음 (5.1 px, 0) | 0.004, 0.002 | 0.002 (0.000) | 0.001 (0.000) | 0.000 (0.000) | −0.001 [−0.002, −0.001] | 다르지 않다 |

| b_ind (InD 상자 띠, ln 비) | 20–29 | 35–44 | 50–59 |
|---|---|---|---|
| R-TF | −2.624 | −0.297 | −0.178 |
| PT-C | −0.163 | −0.061 | −0.054 |
| DINO-WM | −0.020 | +0.036 | +0.042 |

- 보고 v4 의 `tables.md` 와 견줌: gate, V-read, 세 행의 R̄, 세 짝의 D 와 표시, 이른 채움의 모든 칸, b_ind 가 같다. bootstrap 구간의 끝만 0.001–0.004 다르다 (예: 물 많음 R-TF − PT-C 의 위 끝 −0.108 대 −0.110). 뽑기의 차례가 다른 탓으로 보고, 표시는 같다.
- m(W) 는 token 출력이 필요해 따로 내지 않았고 보고 v4 의 값을 옮겼다.
- Designer 의 계산: `designer_calc/pour_rtf_calc.py` (sha256 `9eacfc9c0eec001b`), 출력 `pour_rtf_calc.json` (`c7a3848f06101278`). 채움 시점 차 (서술): `designer_calc/pour_rtf_tpour.py` (`46c81cce08d65b91`), 출력 `pour_rtf_tpour.json` (`4b5c2a510a779df6`). 입력은 Engineer 의 값 V 사본 `runs/lab/engineer_scratch/pour_rtf_v/runs/ptc_other/pour/eval/` 이다. DINO-WM 과 PT-C 의 file 은 `runs/ptc_other/pour/eval/` 과 sha 가 같다.

### 6.2 Predictions read here (25.4)

| # | Quantity | 예상 | 결과 |
|---|---|---|---|
| 13 | R-TF (pour) 가 gate 를 넘는다 | 30 % | 맞음 (5 / 5, G2 0.170–0.183) |
| 14 | `H-tf-pour-R` 참 | 10 % | 틀림 (거짓, R-TF 가 덜 지킨다) |
| 15 | `H-tf-pour-early-hold` 참 | 15 % | 맞음 (다르지 않다) |
| 16 | R-TF 의 InD b_ind(50–59) 가 양수이고 PT-C 보다 크다 | 65 % | 틀림 (−0.178, PT-C −0.054) |
| 17 | R-TF 의 물 많음 S_early 가 PT-C 보다 크다 | 60 % | 틀림 (0.000 대 0.050) |

- 예측 16 과 17 의 까닭 (긴 rollout 에서 양수 치우침과 이른 채움이 늘 것) 은 반대로 나왔다. R-TF 는 InD 에서도 물을 적게, 늦게 그린다.

## 7 Comparison of 6 with the sealed reading of Pour R-TF (2026-12-09T19:50:50 UTC)

- 연 것: `results/lab/analysis/ptc_other_datasets/reading_pour_rtf.md` (sha256 `a052de59b069f7c2`) 와 그 판 b `reading_pour_rtf_b.md` (`f2268db5ff061e69`, Engineer text check 58절 통과), 출력 `po_rtf_read_v3_pour_s0_20261209T194736Z.json` (`5db2c81834bc4e22`, po_rtf_read_v3 2b7c6f49), 예측 기록 `predictions.md` (`8601d4adfa078bac`). 6절이 lab-snap a4d11946 (19:50:10Z) 에 들어간 뒤에 열었다. 견줌의 기준은 판 b 다. 판 b 는 m 의 비 문장과 행별 구간의 출처 두 곳만 고쳤고 숫자와 판정은 같다.
- Analyst 의 첫 message 에는 읽기 글과 예측 기록의 sha 가 서로 바뀌어 적혀 있었고, Analyst 가 뒤의 message 에서 고쳤다. 위의 sha 는 file 에서 계산한 값이다.
- 같은 것:
  - 세 행의 gate (checkpoint 마다 G1, G2, G3; R-TF 5 / 5, PT-C 5 / 5, DINO-WM 넘음), V-read (0.966, 0.989), 작은 차로 뺀 step 없음.
  - 세 행의 R̄, R-TF − PT-C 와 R-TF − DINO-WM 의 D 와 표시 (두 group).
  - 판정 넷: `H-tf-pour-R` 거짓, hold 물 많음 못 미침, hold 물 적음 가르지 못함, `H-tf-pour-early-hold` 참 (다르지 않다). 단서 문장 없음.
  - 이른 채움의 r_early, Δ_r, 표시 (세 group), b_ind 의 아홉 값, 보고 v4 에서 옮긴 m(W).
  - 예측 13 맞음, 14 틀림, 15 맞음, 16 틀림, 17 틀림.
- 구간 끝이 0.001–0.004 다르다 (예: 물 많음 R-TF − PT-C [−0.442, −0.108] 대 봉인 [−0.440, −0.110]). 뽑기 차례의 차로 보고, 표시는 같다.
- 판정 밖의 글 하나 (Lab 과 Engineer 57절이 알림): 봉인 reader 의 출력은 서술 행 "PT-C vs DINO-WM" 의 물 적음 표시 칸 (`mark_ungated`) 에 "R-TF 가 더 지킨다" 를 적는다. 이 행의 X 는 PT-C 이므로 맞는 글은 보고 v4 의 "PT-C 가 더 지킨다" 다 (D +0.136 [+0.083, +0.189]). reader 가 표시 글의 행 이름을 잘못 썼다. 값과 판정은 바뀌지 않는다. 6.1 과 봉인 읽기 글은 모두 "PT-C 가 더 지킨다" 로 적었다. 봉인 file 은 고치지 않는다.
- 이 file 에만 있는 것 (서술, 판정 밖): 6.0 의 채움 시점 차 Δt_pour (R-TF 는 물 많음 +9.7 step, 범위 안 +7.3 step 늦게 채움). 봉인 읽기는 b_ind 와 m 이 함께 작다는 것까지만 적었고, R̄ 이 음수인 까닭은 측정하지 않았다고 썼다. 두 글은 서로 어긋나지 않는다. Δt_pour 도 까닭을 보이지 않는다. 늦게 채움이 함께 나타났다는 것만 보인다.
- 6.0 의 고침 (서술): "m(50–59) 도 R-TF 가 PT-C 의 약 3 분의 1" 은 느슨하다. 판 b 의 비 (R-TF ÷ PT-C) 는 50–59 창에서 물 많음 0.26, 물 적음 0.28, 범위 안 0.31 로 3 분의 1 아래이고, 4–12 창 (0.61–0.65) 에서 뒤 창으로 갈수록 작아진다. 판 b 의 글을 쓴다.
- 봉인 문장 (물 많음): "R-TF 가 덜 지킨다 (seed 하나, 예비; 원본의 물 많음 시험은 처음부터 컵 밖 물이 있다 (5.6 %))". 6.0 과 같은 뜻이다. Lab 과 Paper 에는 봉인 문장을 쓴다.
- 다른 것은 없다.

## 8 Pour Water R-TF, seed 0 and 1 (2026-12-10T10:40:50 UTC, Lab 의 부탁, Engineer 값 V 와 Analyst 읽기 뒤)

- 노출: 이 절은 두 seed 의 값과 판정이 모두 나온 뒤에 썼다. Designer 는 쓰기 전에 Engineer 기록 (`shared/engineer/20261208_ptc_other_datasets.md`) 79–85절 (85절 sha256 `8dd59fa7` 은 Lab 이 알림), 보고 `runs/ptc_other/pour_rtf/report_seeds/` 의 `values.json` (`20e6d482`) 과 `tables.md` (`63bffe87`), Analyst 의 `analysis/ptc_other_datasets/reading_pour_rtf_seeds.md` (`75b2624f`) 와 `result_compare_pour_rtf_seeds.md` (`1cac0810`, Engineer 의 text check 는 아직) 를 열었다. 이 절은 봉인 읽기와 따로 낸 값이 아니다. 아래 값은 `values.json` 에서 옮겼다.
- 규칙: 설계 29–30절 (`fdcbe643`). 표시의 문턱은 6절과 같다.

### 8.0 Sentences for Lab and Paper

- seed 1 은 두 행 모두 gate 를 넘지 못했다 (checkpoint 다섯 가운데 0). PT-C 는 G3, R-TF 는 G2 에서 걸렸다. 두 행의 값은 seed 0 하나이고, 판정은 6절의 seed 0 판정과 같다. 두 seed 로 확인한 판정이 아니다.
  - `H-tf-pour-R` (물 많음): 거짓. R-TF 가 덜 지킨다 (seed 1 은 두 행 모두 gate; 값은 seed 0 이고 두 seed 확인이 아니다; 원본의 물 많음 시험은 처음부터 컵 밖 물이 있다 (5.6 %)).
  - `H-tf-pour-R-hold`: 물 많음 못 미침, 물 적음 가르지 못함 (같은 꼬리).
  - `H-tf-pour-early-hold` (물 많음): 참. 다르지 않다 (같은 꼬리).
- 설계 29.2 는 한 행의 seed 1 만 gate 를 넘지 못하는 경우를 정했다. 두 행의 seed 1 이 모두 넘지 못하는 경우는 적지 않았다. 위의 읽기 (두 행 모두 seed 0, 판정 꼬리 "seed 1 은 두 행 모두 gate; 두 seed 확인이 아니다") 는 결과를 본 뒤에 정했다. Analyst 가 제안했고 29.2 의 한 행 규칙을 두 행에 같은 법으로 넓힌 꼴이다. 이 경우에는 남는 seed 가 seed 0 하나라 29.2 의 seed 조건 (seed 값이 겹치지 않음, 같은 seed 끼리의 차) 을 쓸 수 없고, 표시는 6절과 같은 seed 0 규칙으로만 나온다.
- gate 를 넘지 못한 것은 card 탓이 아니다 (Engineer 85절). seed 1 은 RTX 3090, seed 0 과 DINO-WM 은 RTX 3060 에서 평가했다. card 를 바꾸었을 때 판정 양은 2e-4 안에서 움직였고 (79절, PT-C s0 과 DINO-WM 으로 확인), 문턱까지의 거리는 PT-C s1 G3 가 0.036, R-TF s1 G2 가 0.061 이다.
- 바꿀 seed (seed 2) 를 쓸 수 있는지: 이 설계에는 Pour 에서 gate 를 넘지 못한 seed 를 다른 seed 로 바꾸는 글이 없다. 가까운 글은 PhyWorld 의 것 둘이다. 0절은 "이 때문에 PhyWorld 의 판정은 새 seed (2, 3) 로만 낸다" 이다. 이것은 seed 0, 1 의 값을 이미 본 탓 (노출) 이고 gate 실패의 대체 규칙이 아니다. 15절은 "seed 2 가 gate S 를 넘지 못하면 PhyWorld 는 \"읽지 않음 (gate)\" 이다" 로, 바꿀 seed 를 두지 않았다. 정하는 것은 Lab 이다. 이 글은 새 run 을 뜻하지 않는다.

### 8.1 Gate (`ind_test`, 문턱 G1 0.90–1.10, G2 ≤ 0.20, G3 ≤ 0.80)

| 행, seed | 넘은 checkpoint | G1 | G2 | G3 | card |
|---|---|---|---|---|---|
| PT-C s0 | 5 / 5 | 0.996 | 0.046–0.068 | 0.690–0.691 | RTX 3060 |
| PT-C s1 | 0 / 5 | 0.996 | 0.088–0.106 | 0.836–0.838 (넘지 못함) | RTX 3090 |
| R-TF s0 | 5 / 5 | 0.996 | 0.170–0.183 | 0.597–0.598 | RTX 3060 |
| R-TF s1 | 0 / 5 | 0.996 | 0.261–0.366 (넘지 못함) | 0.597–0.598 | RTX 3090 |
| DINO-WM (e6) | 1 / 1 | 0.996 | 0.042 | 0.464 | RTX 3060 |

- seed 1 을 빼면 보고는 6절의 seed 0 보고 v4 (`15f7a4df`) 와 같다. Engineer 85절은 수 137 칸의 차가 0 이고 판정 문장의 꼬리만 바뀌었음을 확인했다. Analyst 의 읽기도 seed 0 의 점 값과 구간이 앞 읽기와 차 0 이다.

### 8.2 Seed 1 values (gate 밖, 서술, 판정에 넣지 않음)

| 칸 | PT-C s0 | PT-C s1 | R-TF s0 | R-TF s1 |
|---|---|---|---|---|
| R̄ 물 많음 (rollout, 50–59) | 0.055 | −0.391 | −0.238 | −0.757 |
| R̄ 물 적음 | 0.127 | 0.131 | 0.228 | 0.356 |
| r_early 물 많음 | 0.011 | 0.018 | 0.001 | 0.041 |
| b_ind(50–59) | −0.054 | −0.098 | −0.178 | −0.300 |
| m(50–59) 범위 안 | 0.163 | 0.045 | 0.051 | 0.055 |

- 같은 행 안의 seed 차가 seed 0 의 행 사이 차만큼 크다. 물 많음 R̄ 에서 PT-C 의 seed 차는 0.446, R-TF 의 seed 차는 0.519 이고, seed 0 의 D (R-TF − PT-C) 는 −0.293 이다. PT-C s1 의 m 은 R-TF 두 seed 와 비슷한 크기다. 이것은 gate 밖의 값이라 판정을 바꾸지 않는다. seed 0 의 판정이 seed 가 바뀌어도 남는지는 이 data 로 알 수 없다는 한계로 적는다.

### 8.3 Limits

- card (Engineer 84절의 문장): "PT-C s1, R-TF s1 and PT-C s1 motion were evaluated on an RTX 3090, s0 and DINO-WM on host4's RTX 3060; Enc-Dec band counts differ by ≤ 3 px per cell between the cards (rule widened after the result: rel ≤ 5e-2 or ≤ 5 px); verdict quantities moved by ≤ 2e-4 on seed 0 (§79)."
- 79절의 덧붙임 (`7755edc5`): band pixel 칸의 같음 규칙은 card 확인의 결과를 본 뒤에 넓혔다 (상대 5e-2 또는 5 px). seed 1 은 gate 결과로만 들어오므로 이 규칙은 판정 숫자를 바꾸지 않는다.
- 보고 `tables.md` 1절의 Enc-Dec 줄은 괄호에 "행마다 모든 checkpoint 가 0" 이라 적고 seed 1 의 3.000 을 함께 적는다. 괄호의 글이 틀렸다 (Analyst 대조의 2). 값은 Engineer 84–85절과 같다. 통과한 file 이라 고치지 않는다.
- 29.3 대로 PT-C 대 DINO-WM 의 판정 (4–5절), 예측 10–17 (4.2, 6.2), 24절의 서술은 seed 0 으로 남는다. 이 절에서 읽는 예측은 없다.

## 9 Section 8 cites the Analyst's b version (2026-12-10T10:42:43 UTC, Lab 과 Analyst 의 알림)

- 8절은 Analyst 의 첫 판 (`reading_pour_rtf_seeds.md` 75b2624f, `result_compare_pour_rtf_seeds.md` 1cac0810) 을 인용했다. Engineer 의 text check (기록 86절, `a767d87b`) 는 첫 판의 세 줄을 통과시키지 않았다. 고친 b 판 `analysis/ptc_other_datasets/reading_pour_rtf_seeds_b.md` (sha256 `b68c6f2a`) 와 `result_compare_pour_rtf_seeds_b.md` (`054e312a`) 가 86절 덧붙임 (`f24d3efb`) 에서 통과했다. 8절의 Analyst 읽기는 이 b 판으로 읽는다.
- b 판이 고친 세 곳: R̄ 표의 PT-C s1 물 적음 0.132 → 0.131, gate 표의 R-TF s0 G3 0.598 → 0.597–0.598, 이른 채움 표의 Real 과 Enc-Dec r_early 의 출처 (seed 0 읽기 json). 8절의 표는 `values.json` 에서 옮겼으므로 처음부터 b 판과 같은 값 (0.131, 0.597–0.598) 이다. 판정은 바뀌지 않는다.
- 8.3 의 고침: "괄호의 글이 틀렸다" 는 느슨했다. `tables.md` 1절의 괄호는 확인하는 조건 ("행마다 모든 checkpoint 가 0") 을 적고, 그 뒤에 행마다의 값을 적는다. seed 1 은 이 조건에 맞지 않는다 (최대 3 px, card 차이). b 판 대조의 2 와 같은 말이다.
- 1–8절의 판정, 값, 표시는 바뀌지 않는다.

## 10 Pour Water, seeds 0 and 2 (2026-12-10T18:24:23 UTC, Lab 의 부탁, Engineer 값 V 뒤, 봉인 읽기를 열기 전)

- 입력: 보고 `runs/ptc_other/pour_s2/report_seeds02/` (`values.json` 25b41926, `tables.md` d662aabf; outputs list d2098a30, inputs 7d5b4ebf). Engineer 기록 108–110절 (110절 1e37eb2a: 끝 확인과 값 V, PASS). 아래 값은 `values.json` 에서 옮겼다.
- 규칙: 설계 31절 (31.2 의 세 경우와 꼬리), 32절, 33–35절 (`8ffe749a`). 6절 (seed 0) 과 8절 (seed 0 만, seed 1 은 gate) 은 지우지 않고, 이 절을 그 옆에 적는다.
- 노출: Designer 는 seed 0 과 seed 1 의 모든 값을 8절을 쓸 때 보았다. seed 2 의 값은 이 보고와 Engineer 110절에서 처음 보았다. Analyst 의 봉인 읽기 (`analysis/ptc_other_datasets/reading_pour_rtf_seeds02.md`, 363dafcb) 는 이 절이 lab-snap 에 들어간 뒤에 연다.

### 10.0 Sentences for Lab and Paper

- 31.2 의 경우는 "한 행만 넘음" 이다. PT-C (pour) seed 2 는 gate 를 넘었고, R-TF (pour) seed 2 는 넘지 못했다. PT-C 의 값은 seed 0 과 2 의 평균, R-TF 의 값은 seed 0 이다. 같은 seed 번호끼리의 차는 seed 0 으로만 본다. 꼬리는 "(seed 2 는 PT-C 만 gate 를 넘음; seed 1 은 gate)" 다.
  - `H-tf-pour-R` (물 많음): 거짓. R-TF 가 덜 지킨다 (seed 2 는 PT-C 만 gate 를 넘음; seed 1 은 gate; 원본의 물 많음 시험은 처음부터 컵 밖 물이 있다 (5.6 %)). D (R-TF − PT-C) −0.254 [−0.390, −0.068].
  - `H-tf-pour-R-hold`: 물 많음 못 미침, 물 적음 가르지 못함 (seed 2 는 PT-C 만 gate 를 넘음; seed 1 은 gate). 물 적음 D +0.095 [−0.073, +0.320].
  - `H-tf-pour-early-hold` (물 많음): 참. 다르지 않다 (seed 2 는 PT-C 만 gate 를 넘음; seed 1 은 gate; 원본의 물 많음 시험은 처음부터 컵 밖 물이 있다 (5.6 %)). Δ_r −0.011 [−0.018, −0.005].
- 세 판정은 6절, 8절의 seed 0 판정과 같다. 바뀐 점은 PT-C 의 두 번째 seed 가 들어온 일이다. R-TF 에는 아직 gate 를 넘은 두 번째 seed 가 없다 (seed 1 과 seed 2 모두 G2 에서 걸림). 이 판정은 R-TF 쪽에서 두 seed 확인이 아니다.
- 25.3 의 단서 둘은 붙지 않는다 ("R-TF 가 더 지킨다" 가 나온 경우에만 붙음, 6.0 과 같음).
- 29.3 대로 PT-C 대 DINO-WM 의 판정 (4–5절), 예측 10–17, 24절의 서술은 seed 0 으로 남는다.

### 10.1 Gate (`ind_test`, 문턱 G1 0.90–1.10, G2 ≤ 0.20, G3 ≤ 0.80)

| 행, seed | 넘은 checkpoint | G1 | G2 | G3 | card |
|---|---|---|---|---|---|
| PT-C s0 | 5 / 5 | 0.996 | 0.046–0.068 | 0.690–0.691 | RTX 3060 |
| PT-C s2 | 5 / 5 | 0.996 | 0.027–0.094 | 0.689–0.690 | RTX 3090 (GPU 1) |
| R-TF s0 | 5 / 5 | 0.996 | 0.170–0.183 | 0.597–0.598 | RTX 3060 |
| R-TF s2 | 0 / 5 | 0.996 | 0.253–0.344 (넘지 못함) | 0.599–0.600 | RTX 3090 (GPU 1) |
| DINO-WM (e6) | 1 / 1 | 0.996 | 0.042 | 0.464 | RTX 3060 |

- R-TF 는 seed 1 (G2 0.261–0.366) 과 seed 2 (0.253–0.344) 가 같은 G2 에서 걸렸다. seed 0 도 G2 가 0.170–0.183 으로 문턱에 가까웠다. seed 2 의 gate 항 가운데 문턱에 가장 가까운 것은 R-TF G2 의 0.053 위다 (Engineer 110절). card 효과 (2e-4) 보다 훨씬 크다.
- 32.1 의 발산은 없었다.

### 10.2 Values

| group | R-TF (s0) | PT-C (s0, s2 평균) | DINO-WM | D (R-TF − PT-C) [95 %] | 표시 | PT-C seed 마다 | 같은 seed 의 차 (s0) |
|---|---|---|---|---|---|---|---|
| 물 많음 (판정) | −0.238 | 0.015 | 0.094 | −0.254 [−0.390, −0.068] | R-TF 가 덜 지킨다 | s0 0.055, s2 −0.024 | −0.293 |
| 물 적음 | 0.228 | 0.133 | −0.009 | +0.095 [−0.073, +0.320] | 가르지 못함 | s0 0.127, s2 0.139 | +0.101 |

- 물 많음의 seed 조건 (31.2 의 한 행 규칙): R-TF 의 seed 0 값 (−0.238) 이 PT-C 의 두 seed 값 (0.055, −0.024) 모두보다 작아 겹치지 않는다. 같은 seed 의 차 (s0) −0.293 도 같은 쪽이다.
- 6절의 seed 0 값 (D −0.293 [−0.442, −0.108], 물 적음 +0.101 [−0.077, +0.327]) 과 견주면, PT-C 의 물 많음 R̄ 이 0.055 에서 0.015 로 내려가 D 가 0.039 작아졌다. 표시는 같다.
- PT-C 의 seed 차 (물 많음 R̄): s0 과 s2 는 0.079 떨어져 있다. 8.2 의 s0 과 s1 (gate 밖) 의 0.446 보다 작다.
- 서술 견줌 (판정 밖, PT-C 는 두 seed 평균): 물 많음 R-TF − DINO-WM −0.332 [−0.491, −0.160] (R-TF 가 덜 지킨다), PT-C − DINO-WM −0.079 [−0.222, +0.024] (가르지 못함). 물 적음 R-TF − DINO-WM +0.237 [+0.073, +0.441], PT-C − DINO-WM +0.142 [+0.092, +0.186] (두 행 모두 더 지킨다). PT-C 대 DINO-WM 의 판정은 29.3 대로 seed 0 으로 남는다.
- 이른 채움 (r_early, 행의 seed 평균): 물 많음 R-TF s0 0.001 / s2 0.001 (s2 는 gate 밖), PT-C s0 0.011 / s2 0.012, DINO-WM 0.546. Δ_r −0.011 [−0.018, −0.005], 같은 seed 의 차 (s0) −0.011. 물 적음 −0.009 [−0.011, −0.006], 범위 안 −0.001 [−0.002, −0.001], 모두 다르지 않다.
- 범위 안 치우침 b_ind(50–59): PT-C s0 −0.054, s2 −0.045 (평균 −0.050). R-TF 는 s0 −0.178 (s2 −0.290 은 gate 밖). 움직임 비율 m(50–59) 범위 안: PT-C s0 0.163, s2 0.164. R-TF s0 0.051. 6.0 의 서술 (R-TF 는 미리 그리지 않고 늦게 그린다, m 이 PT-C 의 약 3 분의 1) 은 PT-C s2 를 더해도 같은 꼴이다.
- gate 밖의 R-TF s2 값 (서술, 판정에 넣지 않음): 물 많음 R̄ −1.116, 물 적음 0.329, b_ind(20–29) −3.804.

### 10.3 Card (31.3, 32.2, 33–35절)

- 세 판정 표시의 조건 가운데 문턱에서 1e-3 안인 것은 없다. 문턱까지 가장 가까운 거리 (반올림 전 값, Engineer 110절):
  - `H-tf-pour-R` (물 많음): 0.068 (구간 위 끝과 0).
  - `H-tf-pour-R-hold` 물 적음 (가르지 못함): 0.0048 (D 와 0.10).
  - `H-tf-pour-early-hold`: 0.039.
- seed 2 의 gate 항의 가장 작은 거리는 0.053 이다. gate 의 flag 는 없다.
- 보고 code 는 card_margin 항목 2 개를 세웠다. 둘 다 범위 안 (ind) 이른 채움의 "다르지 않다" 견줌에서 Δ_r 의 위 끝을 0 과 견준 항목이다: R-TF vs PT-C 7.96e-4, PT-C vs DINO-WM 4.60e-4. 이 둘은 판정 표시에 닿지 않는다 (early-hold 판정은 물 많음만 읽는다). 32.2 가 버리는 flag 라 34절 (1) 로 버린다. 34절 (2), (3) 과 35절은 쓰이지 않았다. 판정 문장에 "(card 차 안)" 은 붙지 않는다.
- 때: flag 를 버리는 규칙 (32.2, Engineer 108절) 과 34–35절은 seed 2 의 값을 보기 전에 정했다. Engineer 는 110절에 적은 대로 34절의 규칙이 lab 기록 에 적힌 때 (18:12:30Z) 앞뒤에 `values.json` (gate, card_margin 항목, 판정) 을 열었고, 그 순서를 더 정확히 가를 수 없다. Engineer 는 34–35절이 쓰이기 전에 항목이나 표시를 누구에게도 보내지 않았다. 이 결과는 34절과 상관없이 나온다. 두 항목은 run 전에 이름이 붙은 32.2 의 버림 규칙 (Engineer 108절) 에 해당한다.

### 10.4 Predictions (31.5, seed 2 의 값 전)

| # | Quantity | 예상 | 결과 |
|---|---|---|---|
| 18 | PT-C (pour) seed 2 가 gate 를 넘는다 | 55 % | 맞음 (5 / 5) |
| 19 | R-TF (pour) seed 2 가 gate 를 넘는다 | 45 % | 틀림 (0 / 5, G2) |
| 20 | 두 행 모두 넘고, 두 seed (0, 2) 의 `H-tf-pour-R` 표시가 "R-TF 가 덜 지킨다" 다 | 20 % | 틀림 (R-TF 가 넘지 못함. 표시는 한 행 규칙으로 "R-TF 가 덜 지킨다" 지만, 예측이 말한 두 seed 의 표시가 아니다) |

### 10.5 Limits

- card (Engineer 109절의 문장, [x] = 3 px): "PT-C s2, R-TF s2 and PT-C s2 motion were evaluated on this host's RTX 3090 (GPU 1), s0 and DINO-WM on host4's RTX 3060; Enc-Dec band counts differ by ≤ 3 px per cell between the cards (rule widened after the result: rel ≤ 5e-2 or ≤ 5 px); verdict quantities moved by ≤ 2e-4 on seed 0 (§79)." 보고의 encdec_max_abs_px_vs_DINOWM 은 s2 file 3.0, s0 file 0 이다 (Engineer 110절).
- 보고 `tables.md` 1절의 Enc-Dec 줄 괄호 "행마다 모든 checkpoint 가 0" 은 s2 의 3.000 과 맞지 않는다 (8.3 과 같은 글). 통과한 code 의 글이라 고치지 않는다.
- 행 값은 학습 seed 가 R-TF 하나, PT-C 둘이다. bootstrap 구간은 episode 를 다시 뽑아 내므로 학습 seed 의 흔들림이 들어 있지 않다.
- R-TF 는 세 seed 가운데 하나만 gate 를 넘었다. R-TF 쪽 값은 그 seed 하나에서 나온다.

## 10 정정: corrections to 10 (2026-12-10T18:29:27 UTC, Analyst 의 대조 `analysis/ptc_other_datasets/result_compare_pour_rtf_seeds02_s10.md` 9b9dffa6, Engineer 기록 111절 31c4915d, Lab 의 부탁)

10절은 고치지 않는다. 판정, 표시, 꼬리, 예측 결과는 바뀌지 않는다.

1. 10.2 의 "D 가 0.039 작아졌다" 는 "D 의 크기가 0.039 작아졌다" 로 읽는다. D 는 −0.293 에서 −0.254 가 되었다.
2. 10.3 의 물 적음 R-hold 표시 (가르지 못함) 에서 문턱에 가장 가까운 조건은 D 와 0.10 (0.0048) 이 아니다. 29.2 의 같은 seed 끼리의 차 |·| 와 0.10 이다.
   - 31.2 의 한 행 규칙대로 seed 0 만 본다: 같은 seed 의 차 (s0) +0.101 (R-TF s0 0.228 − PT-C s0 0.127, 반올림 전 0.101300). 0.10 까지 0.0013 이다.
   - 1e-3 보다 멀어 flag 는 없다. 보고의 이 견줌의 card_margin 도 비어 있다.
   - 두 항 모두 RTX 3060 에서 평가한 seed 0 값이라 seed 2 의 card 는 이 항에 닿지 않는다. PT-C s2 는 PT-C 행 평균에만 들어간다.
   - 이 항 하나가 문턱을 넘어도 표시는 바뀌지 않는다. "다르지 않다" 에는 |D| < 0.05 (0.045 떨어짐) 와 위 끝 < +0.10 (0.22 떨어짐) 도 필요하다. 35절 (b) 로도 가르지 못함은 바뀌지 않는다.
   - 10.3 의 0.0048 은 이 항을 빠뜨린 값이다. Engineer 도 110절의 같은 곳을 111절에서 고쳤다. 10.3 의 결론 (1e-3 안인 조건 없음, 판정 문장에 "(card 차 안)" 없음) 은 바뀌지 않는다.
3. 10.2 의 이른 채움에 Real 과 Enc-Dec 의 r_early 를 더한다. 29.2 대로 V-early-read 와 이 두 값은 seed 0 의 값이다. 값 V 를 통과한 seed 0 보고 v4 (Engineer 57절의 사본) 에서 옮겼다 (6.1 의 표와 같음):

| group | Real | Enc-Dec |
|---|---|---|
| 물 많음 | 0.007 | 0.004 |
| 물 적음 | 0.004 | 0.001 |
| 범위 안 | 0.004 | 0.002 |

   - s2 의 RTX 3090 file 에서 낸 물 많음 Enc-Dec 도 소수 셋째 자리에서 같다 (Engineer 111절). report_seeds02 에는 이 두 값이 없다.

## Record

- 2026-12-08T15:02:42 UTC: 이 file 을 만들었다 (1절: Push Sand, PhyWorld, 4.3 의 말).
- 2026-12-08T15:04:38 UTC: 2절을 더했다 (봉인 읽기와 견줌, G3 의 고침: Push Sand 는 읽지 않음 (PT-C 의 gate)).
- 2026-12-08T15:56:52 UTC: 3절을 더했다 (Analyst 의 영상 분석, 서술).
- 2026-12-09T01:59:39 UTC: 4절을 더했다 (Pour Water: 두 행 gate 넘음 (PT-C 5 / 5), 물 많음 rollout R̄ 가르지 못함 (D −0.039), 물 적음 PT-C 가 더 지킨다 (둘째), 예측 10 맞음, 11 틀림, 12 맞음. 봉인 읽기를 열기 전. 앞 판은 sha256 `f89cc73a4b730803`).
- 2026-12-09T02:02:01 UTC: 5절을 더했다 (Pour Water 의 봉인 읽기와 견줌: 판정, 값, 표시, 예측이 같음, 구간 끝 0.001–0.003 차. 앞 판은 sha256 `ffb4f15b4d52b15e`).
- 2026-12-09T19:49:25 UTC: 6절을 더했다 (Pour Water R-TF seed 0: 세 행 gate 넘음 (R-TF 5 / 5, G2 0.170–0.183), H-tf-pour-R 거짓 (R-TF 가 덜 지킨다, D −0.293), hold 물 많음 못 미침 · 물 적음 가르지 못함, H-tf-pour-early-hold 참 (다르지 않다), 단서 없음, R-TF 는 늦게 채움 (서술), 예측 13 맞음, 14 틀림, 15 맞음, 16 틀림, 17 틀림. 봉인 읽기를 열기 전). 앞 판은 sha256 `4708c8ca88893d94` 다.
- 2026-12-09T19:50:50 UTC: 7절을 더했다 (Pour R-TF 의 봉인 읽기 판 b 와 견줌: gate, R̄, 판정 넷, 이른 채움, b_ind, 예측 13–17 이 같음, 구간 끝 0.001–0.004 차, reader 의 PT-C vs DINO-WM 물 적음 표시 글 잘못 (판정 밖, 봉인 file 은 고치지 않음), 6.0 의 m 비 글 고침 (서술)). 앞 판은 sha256 `b4aa3ee27654bf7d` 다.
- 2026-12-10T10:40:50 UTC: 8절을 더했다 (Pour Water R-TF seed 0 과 1: seed 1 은 두 행 모두 gate 를 넘지 못함 (PT-C G3, R-TF G2, 0 / 5), 판정은 6절의 seed 0 판정과 같고 두 seed 확인이 아님, 두 행 모두 빠지는 경우의 읽기는 결과를 본 뒤에 정함 (29.2 에 없음), card 탓이 아님 (Engineer 85절), 바꿀 seed 의 글은 설계에 없음 (Lab 이 정함), seed 1 값은 서술, 한계. Lab 의 부탁, 값과 Analyst 읽기 뒤). 앞 판은 sha256 `3ae42bf55ec640f7` 다.
- 2026-12-10T10:42:43 UTC: 9절을 더했다 (8절의 Analyst 읽기를 Engineer 86절 덧붙임에서 통과한 b 판 (b68c6f2a, 054e312a) 으로 읽음, b 판의 고침 셋은 8절의 값과 같음, 8.3 의 Enc-Dec 괄호 글 고침. Lab 과 Analyst 의 알림). 앞 판은 sha256 `793ff84b8749a205` 다.
- 2026-12-10T18:24:23 UTC: 10절을 더했다 (Pour seed 0 과 2: 31.2 의 '한 행만 넘음' (PT-C s2 5/5, R-TF s2 0/5 G2), 세 판정은 seed 0 과 같음 (R-TF 가 덜 지킨다 D −0.254, 물 적음 가르지 못함, early-hold 참), 꼬리 '(seed 2 는 PT-C 만 gate 를 넘음; seed 1 은 gate)', card: 판정 flag 없음, 코드 flag 둘은 32.2/34절 (1) 로 버림, 예측 18 맞음 19 틀림 20 틀림, limits 3 px, R-TF 는 gate 를 넘은 둘째 seed 없음. 봉인 읽기를 열기 전). 앞 판은 sha256 `eb3bf21e70969c2e` 다.
- 2026-12-10T18:29:27 UTC: '10 정정' 절을 더했다 (Analyst 의 대조 9b9dffa6, Engineer 111절: 'D 의 크기가 0.039 작아졌다', 물 적음 R-hold 의 가장 가까운 조건은 같은 seed 의 차 0.101 과 0.10 (0.0013, flag 없음, seed 0 의 3060 값), 이른 채움의 Real·Enc-Dec r_early 를 seed 0 보고 v4 에서 더함). 판정은 바뀌지 않았다. 앞 판은 sha256 `a8d2fd872f53f991` 다.
