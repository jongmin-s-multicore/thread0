# Reading: sand_sim multi-amount training (sealed ma_read_v5)

- 적은 때: 2026-12-09T02:42:36Z (Analyst). 봉인 읽기 `ma_read_v5.py` (03646a6f, Engineer 30절 통과) 를 2026-12-09T02:41:29Z 에 CPU 로 돌렸다 (rc 0). 출력 `ma_read_20261209T024129Z.json` (sha256 5e1552d8).
- 입력: `runs/multi_amount/sand/` (Hardware 가 host5 에서 rsync -a 로 옮김, 목록 aad205de 28 file -c OK). Engineer 의 평가 끝 확인 통과 (Engineer 의 말, 읽기 전에 받은 message) 뒤에 읽었다. X94 (key 77 개, shape, mtime ≤ 02:39:19Z) 는 값 전에 지났다.
- 측정 decoder: vdecode_v2.json passed True, 01:58:26Z (마감 03:00Z 전). 첫 V-decode (false, 01:50:01Z) 는 서술이다 (설계 34절).
- record_problems 없음. 네 행 모두 ok. seed 하나라 판정은 예비다 (설계 1.4, 한계 3).

## Rows and gate

| Row | 학습 양 | checkpoint | gate 통과 | G-long W2 / W3 |
|---|---|---|---|---|
| PT-C single | 1.0 | e26–e30 | 5 / 5 | 통과 / 통과 |
| PT-C multi | 0.75, 1.0, 1.5 | e26–e30 | 5 / 5 | 통과 / 통과 |
| DINO-WM single | 1.0 | e14, e15 | 2 / 2 | 통과 / 통과 |
| DINO-WM multi | 0.75, 1.0, 1.5 | e14, e15 | 2 / 2 | 통과 / 못 넘음 (e14 0.225, e15 0.121 가운데 e14 가 0.20 을 넘음) |

- V-read: 일곱 양 모두 통과 (W1 0.993–1.003). G1 (0.75, 1.0, 1.5) 0.994–0.998. 도구 칸 없음. P_EncDec 0 인 step 없음. episode 는 양마다 n = 50.
- 화면 끝 (border median): 3.0 배의 W2 0.94, W3 1.00 이고 나머지 칸은 0 이다. 봉인의 단서 규칙은 W1 (> 0.50) 과 2.0 배만 보므로 문장에 붙지 않았다 (서술).

## Retention R (Real = 1)

R 은 양 a 와 1.0 사이의 pixel 차를 rollout 이 몇 배로 지키는지다: R = (P_roll(a) − P_roll(1.0)) / (P_EncDec(a) − P_EncDec(1.0)). Real 은 Enc-Dec 을 거친 실제 frame 이고 R = 1 이다. 행 값은 checkpoint 평균, n = 50 episode.

| 양 | PT-C single W1 / W2 / W3 | PT-C multi | DINO-WM single | DINO-WM multi |
|---|---|---|---|---|
| 0.5 | 0.643 / 0.391 / 0.249 | 0.928 / 0.808 / 0.666 | 0.548 / 0.231 / 0.116 | 0.832 / 0.660 / 0.635 |
| 0.75 | 0.578 / 0.162 / 0.227 | 0.993 / 0.800 / 0.697 | 0.446 / −0.189 / −0.057 | 0.967 / 0.668 / 0.625 |
| 1.25 | 0.603 / 0.305 / 0.106 | 0.972 / 1.000 / 0.835 | 0.422 / 0.137 / −0.018 | 1.015 / 1.106 / 0.577 |
| 1.5 | 0.625 / 0.302 / 0.113 | 0.994 / 0.974 / 0.826 | 0.486 / 0.185 / −0.013 | 0.985 / 0.989 / 0.541 |
| 2.0 (판정) | 0.656 / 0.358 / 0.194 | 0.908 / 0.808 / 0.660 | 0.540 / 0.209 / 0.039 | 0.840 / 0.731 / 0.395 |
| 3.0 | 0.693 / 0.381 / 0.206 | 0.896 / 0.767 / 0.594 | 0.576 / 0.231 / 0.045 | 0.813 / 0.615 / 0.304 |

- DINO-WM multi 의 W3 값은 G-long 으로 비교에 쓰지 않는다 (값만).

## Verdicts (2.0 배, W1; D = R(X) − R(Y), 구간은 episode bootstrap 10,000 번)

| 가설 | D [95 %] | 표시 | 판정 |
|---|---|---|---|
| H-width (DINO-WM): multi − single | +0.300 [+0.273, +0.329] | multi 가 더 지킨다 | 참 |
| H-width (PT-C): multi − single | +0.252 [+0.232, +0.274] | multi 가 더 지킨다 | 참 |
| H-model: PT-C multi − DINO-WM multi | +0.068 [+0.057, +0.080] | 가르지 못함 (0.10 에 닿지 않음) | 가르지 못함 |

봉인 문장 (그대로):
- H-width (DINO-WM): "sand_sim 의 2 배 모래에서 양 셋으로 학습한 DINO-WM 은 한 양으로 학습한 DINO-WM 과 견주어 multi 가 더 지킨다 (seed 하나, 예비; S 판 (설계 1.4, 한계 3)). 25 step 까지는 multi 가 더 지킨다, 50 step 까지는 읽지 않음 (범위 안 gate, W3)"
- H-width (PT-C): "… multi 가 더 지킨다 (seed 하나, 예비; …). 25 step 까지는 multi 가 더 지킨다, 50 step 까지는 multi 가 더 지킨다"
- H-model: "sand_sim 의 2 배 모래에서 양 셋으로 학습한 PT-C 는 양 셋으로 학습한 DINO-WM 과 견주어 가르지 못함 (seed 하나, 예비; …). 25 step 까지는 가르지 못함, 50 step 까지는 읽지 않음 (범위 안 gate, W3)"

## Other cells (서술, 판정 밖)

- H-width 는 두 model 모두 여섯 양 (0.5, 0.75, 1.25, 1.5, 2.0, 3.0) 의 W1, W2 에서 "multi 가 더 지킨다" 다 (D +0.20 에서 +0.97). PT-C 는 W3 도 여섯 양 모두 같다. 0.75 와 1.5 는 multi 의 학습 양이라 범위 밖이 아니다.
- H-model 의 다른 칸: 0.5 배 W2 +0.148 [+0.077, +0.228] 과 3.0 배 W2 +0.152 [+0.122, +0.183] 은 "PT-C 가 더 지킨다", 0.75, 1.25, 1.5 배 W1 은 "다르지 않다", 나머지는 가르지 못함이다.
- single PT-C − single DINO-WM: 18 칸 가운데 16 칸이 "PT-C 가 더 지킨다" (0.5 배 W1 과 1.25 배 W3 은 가르지 못함). 한 양 학습에서는 PT-C 가 더 지키고, 양 셋 학습에서는 두 model 의 차가 2.0 배 W1 에서 0.10 에 닿지 않는다.
- 측정하지 않은 것: 양 셋 학습이 왜 2.0 배와 3.0 배 (학습 밖) 에서도 지키는지는 이 읽기로 가를 수 없다. seed 하나다.

## Predictions

- 1 (네 행 gate 통과) 맞음, 3 (H-width DINO-WM 참) 맞음, 4 (H-width PT-C 참) 맞음, 5 (H-model 참) 가르지 못함, 8 (먼 양 3.0) 맞음. 2, 6, 7 (water_sim) 은 읽지 못함 (water_sim 은 마감 뒤).
