# Predictions 1–11 (design 9절, Designer, 값 전, Analyst 가 기록)

- 옮긴 때: 2026-12-08T02:34:07Z. 출처: design.md (2026-12-08T02:32:35Z UTC), 사본 design_at_20261208T023235Z.md (786b0fe2). Designer 는 cloth mid4 후속의 값과 서술을 모두 본 뒤 이 예측을 썼다 (설계 머리).
- 결과 칸은 새 run 의 값과 Engineer 의 V 뒤에 봉인 script 로 채운다. Paper 의 후보별 예측표가 오면 값 전에 새 절로 옮긴다 (설계 9절).

| # | Quantity | 예상 | 결과 |
|---|---|---|---|
| 1 | 새 행 넷이 모두 gate 를 넘는다 | 60 % (E4 가 가장 위험) | 맞음 (pm_read_20261208T193910Z.json) |
| 2 | E3 가 C 보다 "더 옮긴다" (4.2 배) | 45 % | 틀림 (pm_read_20261208T193910Z.json) |
| 3 | E6 가 M 보다 "덜 옮긴다" (4.2 배) | 35 % | 틀림 (pm_read_20261208T193910Z.json) |
| 4 | E4 가 B 보다 "덜 옮긴다" (4.2 배) | 40 % | 맞음 (pm_read_20261208T193910Z.json) |
| 5 | E5 가 B 와 "다르지 않다" (4.2 배) | 55 % | 틀림 (pm_read_20261208T193910Z.json) |
| 6 | E1 에서 "C 가 더 국소" | 25 % | 틀림 (pm_read_20261208T193910Z.json) |
| 7 | E7 에서 C 의 4.2 배 cos(Δq, p) 가 0.5 이상 | 60 % | 틀림 (pm_read_20261208T193910Z.json) |
| 8 | L 이 "남는다" | 15 % | 틀림 (pm_read_20261208T193910Z.json) |
| 9 | V 가 "남는다" | 25 % | 틀림 (pm_read_20261208T193910Z.json) |
| 10 | R 이 "남는다" | 15 % | 틀림 (pm_read_20261208T193910Z.json) |
| 11 | 세 후보 모두 "거짓" 이나 "가르지 못함" | 50 % | 맞음 (pm_read_20261208T193910Z.json) |

## Paper's prediction table (design 12절, 값 전, Analyst 가 기록)

- 옮긴 때: 2026-12-08T02:38:16Z. 출처: design.md 12절 (2026-12-08T02:35:47Z UTC), 사본 design_at_20261208T023547Z.md (380cd91f). Paper 가 Lab 을 거쳐 보낸 표이고 Paper 의 말 그대로다. 판정은 설계 5.1, 5.2 로 내고, 이 표는 결과 때 12.2 의 옮김으로 맞는지를 서술로 적는다.

| 실험 | L | V | R | 결과 (12.2 의 옮김으로) |
|---|---|---|---|---|
| E1 | PT-C 는 자기 자리에 기댑니다 | PT-C 는 p_i 에 기댑니다 | 차이 없음 | |
| E2 | 이득이 줄어듭니다 | 이득이 사라집니다 | 변화가 적습니다 | |
| E7 | (예측 없음) | PT-C 가 더 이어지고, OoD 에서 그 차가 커집니다 | (예측 없음) | |
| E5 | 이득 | 이득 | 없음 | |
| E3 | 줄어듭니다 | 사라집니다 | 남습니다 | |
| E4 | 큽니다 | 작습니다 | 작습니다 | |
| E6 | 작습니다 | 작습니다 | 이득 | |

## Predictions 12–17 (design 14.7, candidate F, Designer, 값 전, 14.0 의 단서를 본 뒤)

- 옮긴 때: 2026-12-08T02:42:46Z. 출처: design.md 14절 (2026-12-08T02:41:33Z UTC), 사본 design_at_20261208T024133Z.md (9e5a33c5). F 는 이미 나온 값 셋 (cloth gate, collision D-F, parabola) 을 보고 세운 후보다 (14.0, Designer 와 Paper 의 말).

| # | Quantity | 예상 | 결과 |
|---|---|---|---|
| 12 | F1 의 cloth mid4 가 "속도 항이 크게 더한다" | 35 % | 읽지 못함 (pm_read_20261208T193910Z.json) |
| 13 | F1 의 parabola 가 "속도 항이 작다" | 55 % | 틀림 (pm_read_20261208T193910Z.json) |
| 14 | F2a 가 gate 를 넘는다 | 45 % | 틀림 (0/5, G3; pm_read_20261208T193910Z.json) |
| 15 | F2b 가 gate 를 넘는다 | 30 % | 틀림 (pm_read_20261208T193910Z.json) |
| 16 | F 가 "남는다" (넓은 꼴만 남음은 넣지 않음) | 15 % | 틀림 (pm_read_20261208T193910Z.json) |
| 17 | gate 를 넘은 F2 행이 있으면, 그 행의 4.2 배 표시가 C 와 "다르지 않다" | 35 % | 읽지 못함 (pm_read_20261208T193910Z.json) |

## Predictions 18–23 (design 16.7, candidate T, Designer, 값 전, 16.0 을 본 뒤)

- 옮긴 때: 2026-12-08T03:22:48Z. 출처: design.md 16절 (2026-12-08T03:19:00Z UTC), 사본 design_at_20261208T032015Z.md (e9d4740e). Designer 는 solver step 과 dissipative 의 값을 본 뒤 썼다 (16.0).

| # | Quantity | 예상 | 결과 |
|---|---|---|---|
| 18 | T1-q1 이 gate 를 넘는다 | 10 % | 읽지 못함 (마감) (pm_read_20261208T193910Z.json) |
| 19 | T1-q8 이 gate 를 넘는다 | 25 % | 읽지 못함 (마감) (pm_read_20261208T193910Z.json) |
| 20 | T1-p8 이 gate 를 넘는다 | 45 % | 읽지 못함 (마감) (pm_read_20261208T193910Z.json) |
| 21 | 16.2 가 "시간 전개가 몫" 이나 "둘 다" | 30 % | 읽지 못함 (마감) (pm_read_20261208T193910Z.json) |
| 22 | T2 의 4.2 배에서 C 가 M 보다 "더 맞다" | 35 % | 틀림 (pm_read_20261208T193910Z.json) |
| 23 | T 가 "남는다" | 12 % | 읽지 못함 (마감) (pm_read_20261208T193910Z.json) |

## Predictions 24–28 (design 27.7, R1, R1b, R2, Designer, 값 전, 27.0 을 본 뒤)

- 옮긴 때: 2026-12-08T04:43:44Z. 출처: design.md 27절 (2026-12-08T04:42:33Z UTC), 사본 design_at_20261208T044233Z.md (93670f55). Designer 는 recipe split 의 값과 영상 서술을 본 뒤 썼다 (27.0). Paper 의 예측 (R1 은 큰 쪽 세 크기와 작은 쪽 모두에서 PT-C 보다 덜 옮긴다) 은 결과 때 서술로 견준다.

| # | Quantity | 예상 | 결과 |
|---|---|---|---|
| 24 | R1 이 gate 와 V-frame 을 모두 넘는다 | 45 % | 맞음 (pm_read v31) |
| 25 | R1 이 4.2 배에서 C 보다 "덜 옮긴다" (Paper 의 예측) | 40 % | 틀림 (가르지 못함, D −0.091) |
| 26 | R1b 가 4.2 배에서 R1 보다 "더 옮긴다" | 40 % | 맞음 (+0.108; pm_read_20261208T172113Z.json) |
| 27 | R 이 27.3 의 예측 가운데 하나에서 반대 쪽 표시를 받는다 | 45 % | 맞음 (R1b 대 E3 다르지 않다) |
| 28 | R2 로 H-p 가 두 seed 이상에서 "참" | 35 % | recipe split 의 봉인 script 가 읽는다 (pm_read_20261208T193910Z.json) |

## Predictions 29–33 (design 29.9, candidate P (가짜 복원력), Designer, 29.0 의 단서를 본 뒤, 값 전)

- 옮긴 때: 2026-12-08T05:03:17Z. 출처: design.md 29절 (2026-12-08T05:02:05Z UTC), 사본 design_at_20261208T050205Z.md (6b12eada). Paper 가 이미 나온 값 넷 (size as dynamics 의 G, mid4 후속의 one step 대 rollout, manifold M3, recipe split 의 H-loss) 을 보고 P 를 맞춰 보았다 (29.0, Designer 의 말). 그 넷은 P 의 판정에 쓰지 않는다.

| # | Quantity | 예상 | 결과 |
|---|---|---|---|
| 29 | V-probe 를 넘는다 (mid4) | 55 % | 맞음 (pm_read_20261208T193910Z.json) |
| 30 | P1 (B 의 4.2 배 가짜 힘이 범위 쪽) | 70 % | 맞음 (pm_read_20261208T193910Z.json) |
| 31 | P3 (B 의 가짜 힘이 C 보다 큼) | 55 % | 틀림 (pm_read_20261208T193910Z.json) |
| 32 | P5 (oracle 의 바꿈이 u 를 절반 넘게 줄이고 무작위는 거의 0) | 40 % | 틀림 (pm_read_20261208T193910Z.json) |
| 33 | P 가 "남는다" | 20 % | 틀림 (pm_read_20261208T193910Z.json) |

## Predictions 34–36 (design 34.6, row LG and H-LG, Designer, 34.0 의 단서를 본 뒤, 값 전)

- 옮긴 때: 2026-12-08T05:46:55Z. 출처: design.md 34절 (2026-12-08T05:43:45Z UTC), 사본 design_at_20261208T054345Z.md (852c5338). Designer 는 LC6-patch, dissipative, solver step, mid4 후속의 값을 본 뒤 썼다 (34.0).

| # | Quantity | 예상 | 결과 |
|---|---|---|---|
| 34 | LG 가 48 시간 규칙 안에서 돈다 (r 의 값과 상관없이) | 55 % | 맞음 (pm_read_20261208T193910Z.json) |
| 35 | LG 가 gate (V-frame 포함) 를 넘는다 | 20 % | 틀림 (pm_read_20261208T193910Z.json) |
| 36 | H-LG 가 "남는다" | 15 % | 틀림 (pm_read_20261208T193910Z.json) |

## Predictions 37–40 (design 37.8, row F2c, Designer, 37.0 의 단서를 본 뒤, 값 전)

- 옮긴 때: 2026-12-08T08:17:52Z. 출처: design.md 37절 (2026-12-08T08:17:11Z UTC), 사본 design_at_20261208T081711Z.md (de14bab1). Designer 는 F2b seed 0 의 발산 (step 200 의 첫 기록) 과 Engineer 의 읽기를 본 뒤 썼다. F2a 의 값은 보지 않았다 (37.0).

| # | Quantity | 예상 | 결과 |
|---|---|---|---|
| 37 | F2c 가 발산하지 않고 끝난다 | 75 % | 읽지 못함 (마감) (pm_read_20261208T193910Z.json; F2c 는 설계 58절대로 판정 없음 (마감), Lab 의 결정 2026-12-09) |
| 38 | F2c 가 gate (V-frame 포함) 를 넘는다 | 20 % | 읽지 못함 (마감) (pm_read_20261208T193910Z.json; F2c 는 설계 58절대로 판정 없음 (마감), Lab 의 결정 2026-12-09) |
| 39 | gate 를 넘었다면 s_in ≤ 0.01 | 60 % | 읽지 못함 (마감) (pm_read_20261208T193910Z.json; F2c 는 설계 58절대로 판정 없음 (마감), Lab 의 결정 2026-12-09) |
| 40 | F (F2c 의 읽기) 가 "남는다" | 8 % | 읽지 못함 (마감) (pm_read_20261208T193910Z.json; F2c 는 설계 58절대로 판정 없음 (마감), Lab 의 결정 2026-12-09) |

- 2026-12-08T19:44:56Z: 결과 칸 1–13, 15–23, 28–36 을 봉인 출력 pm_read_20261208T193910Z.json (0ae2b7d9) 의 predictions 값 그대로 채웠다 (Lab 의 부탁, Designer 가 짚은 15–17 포함; 이 칸들은 앞 읽기들에서 이미 같은 값으로 나왔으나 표에 옮기지 않았다). 37–40 (F2c) 은 F2c 의 값이 오면 채운다.
