# Predictions: long rollouts (design 20261208_long_rollout, ffde4244)

- 적은 시각: 2026-12-08T12:09:07Z (Analyst). 새 data 와 긴 rollout 의 값 전이다.
- 노출: 나는 mid4, mid4 후속, 기전 설계 CPU 행의 값을 보았다 (설계 0절과 같음). 긴 step 의 값은 보지 않았다.
- Designer 의 예상은 설계 9절의 말이다. Analyst 의 예상은 내가 따로 적은 것이다.

| # | Quantity | Designer | Analyst | 결과 |
|---|---|---|---|---|
| 1 | 마감 안에 4.2 배의 W3 를 읽는다 | 40 % | 35 % |틀림 |
| 2 | 새 data 의 W1 이 "C 가 덜 옮긴다" | 65 % | 60 % |틀림 (W1 가르지 못함, +0.087) |
| 3 | H-long 참 ("남는다") | 35 % | 30 % |읽지 못함 (W3 읽지 않음) |
| 4 | H-long "사라진다" | 30 % | 25 % |읽지 못함 (W3 읽지 않음) |
| 5 | B 와 C 가 모두 1.00 배의 W3 에서 G-long 을 넘는다 | 45 % | 40 % |틀림 (C s0, s1 이 W3 G-long 을 넘지 못함) |
| A1 | H-long "뒤집힌다" | – | 10 % |읽지 못함 (W3 읽지 않음) |
| A2 | 1.00 배의 W3 에서 V-read-long 을 넘는다 | – | 60 % |맞음 |

- Analyst 의 까닭: decoder 쌍은 13 frame episode 로 학습했고 늦은 frame 의 자세를 본 적이 없어 V-read-long 이 W3 에서 떨어질 수 있다. 그러면 W3 는 읽지 않음이 되어 H-long 은 가르지 못함이 된다. 예측 1 이 낮은 까닭이다.
- 2026-12-08T15:47:21Z: 결과 칸을 봉인 읽기 lr_read_v3 (81e8616d) 의 출력 lr_read_20261208T154641Z.json 으로 채웠다.
