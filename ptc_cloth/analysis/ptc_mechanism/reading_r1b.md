# Reading: PT-C mechanism, R1b seed 0 (design 27), sealed script v31

- 읽은 때: 2026-12-08T17:21:38Z (같은 명령의 `date -u`). Analyst.
- 봉인 script: `pm_read_v31.py` (sha256 `9cf7b9b3`). 명령: `pm_read_v31.py runs/ptc_mech OUT --eye results/lab/analysis/ptc_mechanism/eye_analyst.json`, rc 0.
- 출력: `pm_read_20261208T172113Z.json` (sha256 `83e99322`).
- 입력:
  - Engineer 의 값 V 통과 목록: 평가 `runs/lab/hardware/pm/lists/R1b_s0_eval.sha256` (`063fb5c3`, `sha256sum -c` OK), frames `vframe_eye_R1b.sha` (`48eed502`), 학습 `R1b_s0_train.sha256` (`fa855c21`).
  - 두 눈 셈: 내 `eye_analyst.json` 의 "R1b" 행 (utc 2026-12-08T17:20:55Z, Engineer 가 잠근 뒤에 셈), Engineer 의 `shared/engineer/vframe_eye2_R1b_s0.json` (`7db700e9`, locked_utc 2026-12-08T17:19:26Z). 나는 내 셈을 적기 전에 Engineer 의 file 과 R1b 의 지표를 열지 않았다.
- X94 (읽기 전, 이름과 모양만): R1b_s0_e26..e30.npz 의 key 109 개와 모양이 R1_s0 과 같다.
- 앞 출력 `pm_read_20261208T143110Z.json` (`db84a5ce`) 과 견주면 R1b 의 칸과 그것이 드는 칸만 바뀌었다: R1b 의 gate 와 눈 셈, 4.1 의 R1b 대 R1, R1b 대 E3, verdicts 의 세 칸, 27.3 서술, 예측 26, 27.

## R1b row (design 27: q 만, E3 과 같은 network, teacher forcing, seed 0)

- gate: 다섯 checkpoint 모두 G1–G3 을 넘는다. 두 눈 셈이 다섯 모두 pass 로 같고, 45 frame 의 표시가 모두 같다 (frame_mark_agreement 1.0).
- 행은 gate 와 V-frame 을 넘는다.

## Comparisons (27.2 의 짝 규칙, 13.1 의 bootstrap 10,000 번, n 100 episode)

u 는 범위 쪽 옮김 (0 은 크기를 지킴, 1 은 끝 크기로 옮김) 이다. 표시: "더 옮긴다" = D ≥ 0.10 이고 아래 끝 > 0, "다르지 않다" = |D| < 0.05 이고 구간이 −0.10 … +0.10 안, "덜 옮긴다" 는 반대, 그 밖은 가르지 못함.

| 크기 | 양 | u R1b | u R1 | u E3 | R1b − R1: D [95 %] | 표시 | R1b − E3: D [95 %] | 표시 |
|---|---|---|---|---|---|---|---|---|
| 4.2 | rollout | 0.203 | 0.095 | 0.216 | +0.108 [+0.086, +0.134] | 더 옮긴다 | −0.014 [−0.027, +0.001] | 다르지 않다 |
| 4.2 | one step | 0.054 | 0.031 | 0.060 | +0.024 [+0.019, +0.029] | 다르지 않다 | −0.005 [−0.009, −0.001] | 다르지 않다 |
| 2.48 | rollout | 0.196 | 0.117 | 0.134 | +0.079 [+0.047, +0.120] | 가르지 못함 | +0.062 [+0.034, +0.096] | 가르지 못함 |
| 2.48 | one step | 0.044 | 0.021 | 0.045 | +0.023 [+0.015, +0.032] | 다르지 않다 | −0.001 [−0.008, +0.006] | 다르지 않다 |
| 2.00 | rollout | 0.225 | 0.106 | 0.144 | +0.118 [+0.052, +0.232] | 더 옮긴다 | +0.081 [+0.040, +0.141] | 가르지 못함 |
| 2.00 | one step | 0.032 | 0.010 | 0.040 | +0.022 [+0.011, +0.039] | 다르지 않다 | −0.008 [−0.019, +0.005] | 다르지 않다 |

- 4.2 배의 2 × 2 (27.3 서술, rollout u): q 만 × 자기 출력 학습 E3 0.216, q 만 × teacher forcing R1b 0.203, (q, p) × 자기 출력 학습 C 0.186, (q, p) × teacher forcing R1 0.095.

## Verdict cells (27.3) and verdicts

| 후보 | 칸 | 예측 (27.3) | 표시 (4.2 rollout) | 칸의 결과 |
|---|---|---|---|---|
| V | R1b 대 R1 | R1b 가 더 옮긴다 | 더 옮긴다 | 예측대로 |
| F | R1b 대 R1 | R1b 가 더 옮긴다 | 더 옮긴다 | 예측대로 |
| R | R1b 대 E3 | R1b 가 더 옮긴다 | 다르지 않다 | 반대 |

- 판정은 바뀌지 않는다: L, V, R, F 모두 거짓, T 와 H-LG 와 P 는 가르지 못함, F 의 F2c 읽기는 판정 없음 (마감). V 와 F 는 이 칸에서 예측대로이나, 다른 칸에서 반대를 받은 판정 (V: E4, E2, E7 cos; F: E4, E2) 이라 거짓이 그대로다. R 의 문장은 "R 후보는 E4, R1b vs E3 과 맞지 않는다 (seed 하나)" 로 바뀌었다.

## Predictions (predictions.md, 27.7)

| # | Quantity | 예상 | 결과 |
|---|---|---|---|
| 24 | R1 이 gate 와 V-frame 을 모두 넘는다 | 45 % | 맞음 |
| 25 | R1 이 4.2 배에서 C 보다 "덜 옮긴다" (Paper 의 예측) | 40 % | 틀림 (가르지 못함, D −0.091) |
| 26 | R1b 가 4.2 배에서 R1 보다 "더 옮긴다" | 40 % | 맞음 (+0.108) |
| 27 | R 이 27.3 의 예측 가운데 하나에서 반대 쪽 표시를 받는다 | 45 % | 맞음 (R1b 대 E3 다르지 않다) |

## Reading (서술, seed 하나)

- teacher forcing 에서 p 를 빼면 (R1 → R1b) 4.2 배 rollout 의 옮김이 커진다 (+0.108). q 만의 입력에서 학습 방식을 바꾸면 (E3 → R1b) 옮김이 달라지지 않는다 (−0.014). 2 × 2 로 보면, 학습 방식의 차는 (q, p) 입력에서만 크다 (C 0.186 대 R1 0.095).
- one step 에서는 네 칸이 모두 작고 (0.010–0.060), R1b 대 R1, R1b 대 E3 모두 다르지 않다. 차는 rollout 에서 나온다.
- 60.4 의 단서: R1 은 범위 안에서 천을 1–3 % 크게 그린다 (b +0.012 … +0.032, `reading_r1seeds_s0.md`). R1 의 작은 u 에는 이 치우침이 섞일 수 있다 (4.2 배 u 를 약 0.02 낮춤, 측정 아님). R1b 대 R1 의 D (+0.108) 는 그보다 크다. R1b 의 범위 안 b 는 이 봉인 script 가 내지 않는다 (60.4 의 행은 R1, C, B, M 이다). 측정하지 않았다.
