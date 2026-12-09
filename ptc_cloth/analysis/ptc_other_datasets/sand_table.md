# Push Sand table (PT-C seed 0 vs DINO-WM)

- 쓴 시각: 2026-12-08T15:32:29Z (Analyst). Lab 의 부탁 (사용자의 "Push Sand Table"). 값은 V 를 거친 출력에서 옮겼다. 새로 낸 것은 one step z1 ÷ copy 의 짝 차와 구간 하나다 (같은 평가 npz). 만든 script sand_table.py, 값 sand_table.json (237d9531).
- 판정: **읽지 않음 (PT-C 의 gate)** (다른 dataset result.md 2.0절, 봉인 읽기 reading_sand.md d3e2b35c). PT-C 는 범위 안 gate 를 다섯 checkpoint 가운데 하나만 넘었다 (G3).
- ind = 범위 안 test, ood = 모래 2 배 test, 각 100 episode. step 은 model step 4–12.

| 행 | G1 (ind, 0.90–1.10) | G2 (ind, ≤ 0.10) | G3 E1 (ind, ≤ 0.80) | gate | R̄ rollout (ood 차 ÷ Enc-Dec 차) | 모래 양 오차 ind | 모래 양 오차 ood | token MSE ind | token MSE ood | one step z1 ÷ copy ind | one step z1 ÷ copy ood |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Real | 1.000 | – | – | – | 1 | 0 | 0 | 0 | 0 | – | – |
| DINO-WM (train_sand_h1f5 model_18) | 0.977 | 0.019 | 0.454 | 넘음 | 0.392 | 0.056 | 0.397 | 0.126 | 0.297 | 0.492 | 0.786 |
| PT-C e26 | 0.977 | 0.008 | 0.7996 | 넘음 | 0.383 | 0.041 | 0.394 | 0.148 | 0.332 | 0.848 | 1.074 |
| PT-C e27 | 0.977 | 0.009 | 0.8007 | 넘지 못함 | 0.382 | 0.042 | 0.395 | 0.148 | 0.332 | 0.849 | 1.075 |
| PT-C e28 | 0.977 | 0.008 | 0.8007 | 넘지 못함 | 0.383 | 0.041 | 0.394 | 0.148 | 0.332 | 0.849 | 1.076 |
| PT-C e29 | 0.977 | 0.009 | 0.8009 | 넘지 못함 | 0.383 | 0.042 | 0.395 | 0.148 | 0.332 | 0.849 | 1.075 |
| PT-C e30 | 0.977 | 0.009 | 0.8008 | 넘지 못함 | 0.382 | 0.042 | 0.395 | 0.148 | 0.333 | 0.849 | 1.076 |
| PT-C 평균 | 0.977 | 0.009 | 0.8005 | 1/5 | 0.383 | 0.041 | 0.395 | 0.148 | 0.332 | 0.849 | 1.075 |
| 차 PT-C − DINO-WM [95 %] | – | – | – | – | −0.010 [−0.031, +0.010] | −0.015 [−0.021, −0.009] | −0.002 [−0.010, +0.005] | +0.022 [+0.019, +0.026] | +0.036 [+0.031, +0.040] | +0.357 [+0.346, +0.369] | +0.290 [+0.270, +0.314] |

## Definitions and sources

| 열 | 정의 | 출처 (sha256) |
|---|---|---|
| G1, G2, G3, gate | 설계 4.1 의 InD gate. G3 = episode 마다 step 4–12 의 z1 평균 ÷ copy 평균, 그 평균. PT-C 는 다섯 가운데 넷이 필요 | po_read_20261208T150054Z.json (be431711), 봉인 po_read_v4 (1f20da83) |
| R̄ rollout | r(k) = (OoD − InD 의 예측 모래 px 차) ÷ (같은 차의 Enc-Dec), k 4–12 평균. 1 이면 Real 의 양 차를 다 지킴. 차의 구간은 OoD 먼저 InD 다음의 episode bootstrap | 같은 file |
| 모래 양 오차 | episode 마다 \|px_roll − px_Real\| ÷ px_Real, k 4–12 평균. 차는 같은 episode 의 짝, episode bootstrap (rng(0), 10,000) | sand_rollout_err.json (sand_rollout_err.md 7d879905) |
| token MSE | rollout token 과 그 행의 실제 token 의 MSE, k 4–12 평균. 차의 구간은 Coder2 의 bootstrap | runs/ptc_other/sand/zroll/values.json (81da2b6c, Engineer 37절), 사본 zroll_values_81da2b6c.json |
| one step z1 ÷ copy | step 마다 episode 의 z1 ÷ copy1, k 4–12 평균 (G3 와 평균 내는 차례가 다름). 차는 이 file 에서 새로 냄 (episode bootstrap, rng(0), 10,000) | sand_rollout_err.json, 평가 npz (sand_table.json 의 sources_sha256) |

- 평가 npz: runs/ptc_other/sand/eval/ (Engineer 35절, 목록 sand_eval_host0.sha256 f607d480).

## Caveats

1. PT-C seed 하나 (0), DINO-WM 저장 run 하나. PT-C 는 gate 를 넘지 못한 행이라 이 표의 차는 판정이 아니다.
2. 모래 양 오차, token MSE, one step 의 짝 차는 판정 값을 본 뒤에 고른 양이다 (사용자의 물음).
3. 두 행의 실제 token 은 만드는 길이 다르다 (DINO-WM 은 encode_obs, PT-C 는 평가의 cache 길). copy 가 상대 0.4 % 안에서 다르다 (Engineer 35–36절, NOTE_po_sand_zroll.md). token MSE 와 one step 의 차에 이 기준 차가 조금 섞인다. 표의 차는 이 크기보다 훨씬 크다.
4. 학습 host host1, 평가 host host0 (둘 다 RTX 3060). card 는 판정에 쓰지 않는다 (설계 14, 18, 20절).
