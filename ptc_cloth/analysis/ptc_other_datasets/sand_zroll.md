# Push Sand: rollout token error per step (narrative, after the values)

- 쓴 시각: 2026-12-08T15:28:45Z (Analyst). Lab 의 부탁 (사용자의 물음에서 이어짐). 값을 본 뒤의 서술이고 판정 (Push Sand "읽지 않음 (PT-C 의 gate)") 은 바뀌지 않는다.
- 입력: runs/ptc_other/sand/zroll/values.json (81da2b6c, 사본 zroll_values_81da2b6c.json), Coder2 의 po_sand_zroll.py (Engineer 기록 36절 code V, 값 V 통과; 목록 sand_zroll_host0.sha256 e9e5fd9f 를 내가 -c, OK). 수는 values.json 의 값을 옮긴 것이다 (내가 다시 내지 않음). 100 episode, PT-C seed 0 의 다섯 checkpoint 평균 (다섯의 값이 0.1482–0.1484 (ind) 로 거의 같음).
- 양: zroll = rollout token 과 그 행의 실제 token 의 MSE (step 4–12), copy3 = 실제 frame 3 을 그대로 둔 예측의 MSE, zroll ÷ copy3 = 두 평균의 비. 차 = PT-C − DINO-WM (같은 episode), 95 % 구간은 Coder2 의 bootstrap (Engineer 가 따로 뽑은 값과 0.002 안).
- 단서 (NOTE_po_sand_zroll.md, Engineer 35–36절): 두 행의 실제 token 은 만드는 길이 다르다 (DINO-WM 은 encode_obs, PT-C 는 평가의 cache 길). copy 가 상대 0.4 % 안에서 다르다. zroll 의 차에는 이 작은 기준 차가 섞인다. zroll ÷ copy3 은 같은 행의 copy 로 나누어 이 차가 상당 부분 지워진다.

## Rollout token MSE (step 4–12 평균)

| group | 행 | zroll | copy3 (frame 3 을 둠) | zroll ÷ copy3 | one step z1 |
|---|---|---|---|---|---|
| ind | DINO-WM | 0.126 | 0.454 | 0.278 | 0.091 |
| ind | PT-C | 0.148 | 0.454 | 0.327 | 0.162 |
| ind | 차 PT-C − DINO-WM | +0.022 [+0.019, +0.026] | | | |
| ood | DINO-WM | 0.297 | 0.523 | 0.567 | 0.161 |
| ood | PT-C | 0.332 | 0.523 | 0.635 | 0.224 |
| ood | 차 PT-C − DINO-WM | +0.036 [+0.031, +0.040] | | | |

## Per step (zroll)

| group | 행 | k=4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|
| ind | DINO-WM | 0.072 | 0.088 | 0.095 | 0.110 | 0.126 | 0.140 | 0.149 | 0.164 | 0.193 |
| ind | PT-C | 0.117 | 0.122 | 0.124 | 0.135 | 0.151 | 0.153 | 0.157 | 0.171 | 0.206 |
| ood | DINO-WM | 0.158 | 0.213 | 0.248 | 0.284 | 0.317 | 0.336 | 0.346 | 0.371 | 0.396 |
| ood | PT-C | 0.213 | 0.271 | 0.304 | 0.329 | 0.349 | 0.359 | 0.366 | 0.389 | 0.410 |

## What this says (서술)

- token 공간에서는 PT-C 의 rollout 오차가 ind, ood 모두, 모든 step 에서 DINO-WM 보다 크다 (k 4–12 평균 ind +0.022, ood +0.036, 구간이 0 을 품지 않음). 같은 행의 copy 로 나눈 비도 PT-C 가 크다 (ind 0.33 대 0.28, ood 0.64 대 0.57). 기준 차 (0.4 %) 보다 훨씬 큰 차라 기준 길의 차로 설명되지 않는다.
- 차는 앞 step 에서 크고 (ind k = 4 에서 +0.045) 뒤로 갈수록 줄어든다 (k = 12 에서 +0.014). 두 행 모두 step 을 따라 오차가 커지지만 DINO-WM 이 더 빨리 커진다.
- sand_rollout_err.md (모래 양 pixel) 와 견주면: 범위 안에서 PT-C 는 모래 양은 더 맞추지만 (pixel 양 오차 −0.015), token 전체는 덜 맞춘다 (+0.022). 범위 밖에서는 모래 양이 같고 token 은 덜 맞춘다. "rollout 오차가 줄었는가" 는 양에 따라 답이 다르다: 모래의 양은 범위 안에서 줄었고, 그림 전체 (token) 의 오차는 줄지 않았다.
- one step z1 도 PT-C 가 크다 (ind 0.162 대 0.091). G3 를 넘지 못한 까닭과 같은 쪽이다.
- 단서: PT-C 는 gate 를 넘지 못한 행, seed 하나. token MSE 는 모래 말고도 agent 와 배경을 함께 센다. 값을 본 뒤에 고른 양이다.
