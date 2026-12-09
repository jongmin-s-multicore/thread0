# Predictions: multi-amount training on sand_sim and water_sim (design 20261209_multi_amount, 74a17831)

- 적은 시각: 2026-12-08T15:32:54Z (Analyst). 새 data 와 새 run 의 값 전이다.
- 노출: 나는 ACWM Push Sand (gate 실패, 서술 R̄ 0.383 대 0.392, 모래 양 오차와 token MSE), cloth mid4, 기전 설계의 값을 보았다 (설계 0절과 같음).
- Designer 의 예상은 설계 7절의 말이다. Analyst 의 예상은 내가 따로 적은 것이다.

| # | Quantity | Designer | Analyst | 결과 |
|---|---|---|---|---|
| 1 | sand_sim 의 네 행이 모두 gate 를 넘는다 | 55 % | 45 % | 맞음 (봉인 5e1552d8) |
| 2 | water_sim 의 네 행이 모두 gate 를 넘는다 | 50 % | 40 % | 읽지 못함 (water_sim 은 마감 뒤) |
| 3 | sand_sim H-width (DINO-WM) 참 | 45 % | 50 % | 맞음 (봉인 5e1552d8) |
| 4 | sand_sim H-width (PT-C) 참 | 40 % | 45 % | 맞음 (봉인 5e1552d8) |
| 5 | sand_sim H-model 참 | 25 % | 25 % | 가르지 못함 (봉인 5e1552d8, D +0.068 [+0.057, +0.080]) |
| 6 | water_sim H-width (DINO-WM) 참 | 40 % | 40 % | 읽지 못함 (water_sim 은 마감 뒤) |
| 7 | water_sim H-model 참 | 20 % | 20 % | 읽지 못함 (water_sim 은 마감 뒤) |
| 8 | sand_sim 의 먼 양이 3.0 으로 만들어진다 | 40 % | 50 % | 맞음 (봉인 5e1552d8) |
| 9 | sand_sim seed 1 의 네 행이 모두 gate 를 넘는다 | 80 % | 80 % | |
| 10 | sand_sim 두 seed 의 H-width (DINO-WM) 참 | 75 % | 85 % | |
| 11 | sand_sim 두 seed 의 H-width (PT-C) 참 | 75 % | 85 % | |
| 12 | sand_sim 두 seed 의 H-model 참 | 15 % | 10 % | |
| 13 | PT-C-TF 의 두 행이 모두 gate 를 넘는다 | 60 % | 65 % | |
| 14 | H-TF-sand (multi) 참 | 15 % | 10 % | |
| 15 | H-TF-sand (single) 참 | 30 % | 25 % | |
| 16 | H-width-TF 참 | 75 % | 70 % | |
| 17 | "TF 가 더 지킨다" 가 나온 칸에 38.3 의 단서가 하나 이상 붙는다 | 70 % | 60 % | |

- Analyst 의 까닭: ACWM Push Sand 에서 PT-C 는 G3 (one step E1 ≤ 0.80) 에서 0.001 차로 떨어졌다. 같은 recipe 라 sand_sim 에서도 PT-C 행의 G3 가 문턱 근처일 수 있어 예측 1, 2 를 Designer 보다 낮게 두었다. cloth_sim 에서 크기 넷으로 넓힌 학습이 범위 밖 옮김을 줄였으므로 H-width 는 반 안팎으로 두었다.

## Predictions 9–12 (design 36.4, 993d2e2f)

- 적은 시각: 2026-12-09T02:48:53Z (Analyst). sand_sim seed 1 의 값 전이다. Designer 의 예상은 설계 36.4 의 말이고, Analyst 의 예상은 내가 따로 적은 것이다.
- 노출: 나는 sand_sim seed 0 의 값과 판정을 모두 보았다 (reading_sand.md 86ce512c).
- Analyst 의 까닭: seed 0 에서 PT-C 의 G3 (E1 0.68–0.71) 는 문턱 0.80 과 0.09 떨어져 있고 DINO-WM 은 0.31–0.34 라 예측 9 는 Designer 와 같게 두었다. H-width 의 seed 0 차는 0.25–0.30 이고 구간이 좁아 (폭 0.06 안팎), seed 조건 (multi 의 작은 seed 값 > single 의 큰 seed 값) 이 깨지려면 seed 사이에 0.2 넘게 움직여야 한다. 그래서 10, 11 을 Designer 보다 높게 두었다. H-model 은 seed 0 의 D 가 +0.068 이라 두 seed 평균이 0.10 에 닿기 어렵다고 보아 12 를 낮게 두었다.

## Predictions 13–17 (design 38.5, afe88015)

- 적은 시각: 2026-12-09T03:03:02Z (Analyst). PT-C-TF 의 값 전이다. Designer 의 예상은 설계 38.5 의 말이고, Analyst 의 예상은 내가 따로 적은 것이다.
- 노출: 나는 sand_sim seed 0 의 값, cloth 의 R1 (세 seed, 짧은 rollout 과 긴 rollout) 과 recipe split 의 R-TF 의 값을 보았다.
- Analyst 의 까닭: sand PT-C 의 학습 양 e 는 0.002–0.007 로 G2 문턱 0.10 과 멀고, teacher forcing 은 one step 을 직접 맞추므로 G3 (E1) 도 넘기 쉽다고 보아 13 을 Designer 보다 조금 높게 두었다. multi 에서 "더 지킨다" 가 되려면 2.0 배 R̄ 이 1.008 을 넘어야 해서 14 를 낮게 두었다. single 은 0.656 에서 0.756 이상이 되어야 한다 (15). cloth 의 R1 은 범위 안에서 크게 그렸지만 모래의 b 는 seed 0 에서 아직 보지 않았으므로 17 을 Designer 보다 낮게 두었다.

