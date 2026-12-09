# Compare: Designer mechanism result.md 17절 (F2a, F, H-LG) and the sealed reading

- 견준 때: 2026-12-08T19:44:28Z (Analyst).
- Designer 사본: `result_at_20261208T194322Z.md` (sha256 117ce62d), 17절 (2026-12-08T19:43:16 UTC, 봉인 읽기를 열기 전). Designer 는 두 눈 기록을 V-frame 의 입력으로 열었다고 적었다.
- 봉인: `pm_read_v31.py` (9cf7b9b3) 출력 `pm_read_20261208T193910Z.json` (0ae2b7d9), record `reading_f2a.md` (d7de7d38).

## Same

| 칸 | Designer 17절 | 봉인 | 같은가 |
|---|---|---|---|
| F2a gate | 0/5, G1, G2, 두 눈 셈 넘음, G3 못 넘음 | 같음 | 같음 |
| E1 (다섯 checkpoint × 다섯 크기) | 0.850–0.855 / 0.817–0.820 / 0.783–0.785 / 0.779–0.781 / 0.776–0.778 | 같음 | 같음 |
| 4.2, 2.48, 2.00 배 u (F2a, C) | 0.032 / 0.125 / 0.127, C 0.186 / 0.149 / 0.132 | 같음, 표시 "읽지 않음 (F2a 의 gate)" | 같음 |
| H-LG | 거짓 (1 step 의 KDK 안에서) | 같음 | 같음 |
| F 와 KDK (16.2b) | F 거짓, 맞지 않는 칸에 F2 (a, b) gate; F2 읽기 거짓 (1 step 의 KDK 안에서) | F 거짓 (E4, E2, F2a, F2b gate), KDK 거짓 | 같음 |
| 다른 후보 | L, V, R 거짓; T, P 가르지 못함 | 같음 | 같음 |
| 예측 14, 15, 16, 17 | 틀림, 틀림, 틀림, 읽지 못함 | False, False, False, 읽지 못함 | 같음 |

## Differences (판정에 닿지 않음)

1. Designer 는 4.2 배 F2a 의 u 에 구간 [−0.043, +0.103] 을 붙였다. 봉인 출력은 행의 u 에 구간을 내지 않고 짝 차 (F2a − C: D −0.153 [−0.231, −0.083]) 의 구간만 낸다. 견주지 못했다 (Designer 계산의 값).
2. 예측 13: Designer 는 "이 절에서 읽지 않는다" 고 적었다. 봉인 출력의 13 은 앞 읽기 때부터 False 다 (F1 parabola 칸). 이 절의 차가 아니다.
3. Designer 가 적은 pm_report 의 "읽지 않음 (V-card)" 는 봉인 v31 에 없는 칸이다. Designer 도 59절대로 쓰지 않는다고 적었다. 같은 뜻이다.

## Reading

- Designer 17.0 의 문장 ("F2a 는 작은 두 크기의 one step 을 맞추지 못했다") 과 내 record 의 서술 ("범위 안을 맞추지 못한다 의 실제 칸은 0.60, 0.80 배의 one step 오차") 이 같은 쪽이다. 4.2 배의 작은 u 를 범위 밖의 이득으로 읽지 않는 것도 같다.

## Designer's section 18 (사본 result_at_20261208T194408Z.md, sha256 a0e58057)

- Designer 18절도 판정, gate, E1, 예측 14 가 봉인과 같다고 적었다.
- "(r = 16)": 봉인 H-LG 문장에 있고 Designer 17.0 에는 없다 (57절대로 run 기록에 둠). Lab 의 결정 (message, 19:4xZ): Paper 에는 봉인 문장 그대로 ("(r = 16)" 포함) 넘긴다. 판정에 닿지 않는다.
- 예측 15, 16, 17: 봉인 출력의 predictions 는 15 False, 16 False, 17 "읽지 못함" 이다. Designer 17.3 과 같다. predictions.md 의 결과 칸이 비어 있던 것은 내가 표에 옮기지 않은 일이다. 같은 출력에서 1–13, 15–23, 28–36 의 빈 칸을 함께 채워 predictions.md 를 새 판으로 냈다 (a43ac8f7). 37–40 (F2c) 은 F2c 의 값이 오면 채운다.
- 이 견줌을 닫은 때: 2026-12-08T19:45:07Z.
