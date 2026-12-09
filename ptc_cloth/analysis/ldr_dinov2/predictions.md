# Predictions 1–10 (design 10절, Designer, 0절의 값을 본 뒤, 새 run 의 값 전, Analyst 가 기록)

- 옮긴 때: 2026-12-08T07:44:54Z. 출처: design.md (2026-12-08T07:42:27Z UTC), 사본 design_at_20261208T074227Z.md (2c8100d1). Designer 는 PW-patch, K5, K6, recipe split, PhyWorld scale, collision, dissipative, mid4 의 값과 LDR 저자의 값을 본 뒤 썼다 (0절).
- 결과 칸은 새 run 의 값과 Engineer 의 V 뒤에 봉인 script 로 채운다. L0 (공개 checkpoint) 은 학습이 없어 가장 먼저 값이 나온다. L0 의 값을 본 뒤에 D1, D2 의 판정 규칙을 바꾸지 않는다 (설계 8절).

| # | Quantity | 예상 | 결과 |
|---|---|---|---|
| 1 | D2 가 gate S 를 넘는다 | 40 % | 틀림 (0/5; ldr_read_20261208T165147Z.json, v5) |
| 2 | H-D2 참 | 15 % | 틀림 (H-D2 거짓) |
| 3 | D2 의 fast one step class 가 다섯 가운데 넷 이상 follows | 15 % | 틀림 (pulled ×5) |
| 4 | D1 이 V-kp 와 V-dec 를 넘는다 | 45 % | 맞음 |
| 5 | D1 이 gate S 를 넘는다 (V-kp, V-dec 를 넘은 뒤) | 50 % | 맞음 (5/5) |
| 6 | H-D1 참 | 25 % | 참 아님 (H-D1 가르지 못함: D2 가 gate 를 넘지 못해 시험하지 못함; 봉인 출력 False) |
| 7 | H-TF 참 | 35 % | 참 아님 (H-TF 가르지 못함: D2 가 gate 를 넘지 못해 시험하지 못함; 봉인 출력 False; ldr_read_20261209T015613Z.json) |
| 8 | D2-cloth 가 gate (V-frame 포함) 를 넘는다 | 15 % | 틀림 (0/5; ldr_read_20261208T200256Z.json, v5) |
| 9 | L0 의 빠른 쪽 class 가 follows | 55 % | 맞음 (follows; ldr_read_20261208T161605Z.json, v5) |
| 10 | L0 의 빠른 쪽 k = 10 속도가 학습 끝 4 보다 크다 | 75 % | 맞음 (5.207, 51 clip; v5) |
| 11 | D2 seed 0 이 gate S 를 넘는다 | 25 % | |
| 12 | D2 seed 0 이 gate S 를 넘고, D2 seed 0 대 PT-C seed 0 의 rollout 이 "더 따라간다" | 5 % | |

## Predictions 11–12 (design 22.3, c47be3eb)

- 옮긴 때: 2026-12-09T02:48:53Z (Analyst). D2 seed 0 의 값 전이다. 예상 칸은 Designer 의 말 (설계 22.3, 22.0 의 값을 본 뒤) 이다.
- Analyst 의 예상 (따로 적음): 11 은 40 %, 12 는 5 %. 까닭: seed 2 에서는 짝 PT-C seed 2 도 같은 token file 로 gate S 0 / 5 였고, host4 의 token file 로 학습한 PT-C seed 0 은 5 / 5 였다 (reading_pw_d1d2.md). D2 seed 2 의 실패에 token file 이 한 까닭일 수 있어 Designer 보다 높게 두었다. 12 는 D2 seed 2 의 class 가 pulled ×5 였고 PT-C seed 0 이 between ×5 라 낮게 두었다.

