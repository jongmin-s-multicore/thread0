# Compare: Designer long-rollout result.md 4절 (R1 s0) and the sealed readings

- 견준 때: 2026-12-08T16:40:57Z (Analyst).
- Designer: `design/20261208_long_rollout/result.md` 사본 `result_at_20261208T164010Z.md` (sha256 67e20a37), 4절 (2026-12-08T16:40:03 UTC). Designer 는 쓰기 전에 Lab 의 message 로 "G-long W2 실패" 와 "2.48 배 W3 음수" 를 보았다고 적었다.
- 봉인: `lr_read_v3` 출력 `lr_read_20261208T163753Z.json` (4f37933f), record `reading_long_r1.md` (571b0f5c). b 는 `pm_r1seeds_v2` 출력 `../ptc_mechanism/pm_r1seeds_20261208T163925Z.json` (55136908), record `../ptc_mechanism/reading_r1seeds_s0.md` (e1dbdf04).

## Same

| 칸 | Designer | 봉인 | 같은가 |
|---|---|---|---|
| G-long R1 s0 (W1, W2, W3) | 0.062, 0.226 (넘지 못함), 0.131 | 0.062, 0.226 (넘지 못함), 0.131 | 같음 |
| b 1.00 배 (W1, W2, W3) | +0.064, +0.230, +0.123 | 0.064, 0.230, 0.123 (pm_r1seeds_v2) | 같음 |
| u 4.2 배 (W1, W2, W3) | 0.147, (0.128), 0.265 | 0.147, 0.128, 0.265 | 같음 |
| u 2.48 배 | 0.126, (0.159), −0.344 | 0.126, 0.159, −0.344 | 같음 |
| u 2.00 배 | 0.142, (0.102), 0.056 | 0.142, 0.102, 0.056 | 같음 |
| 4.2 배 W1 세 seed 평균 C, B, M | 0.175, 0.262, 0.292 | seed 값의 평균 0.175, 0.262, 0.292 | 같음 |
| 4.2 배 W3 B, M | 1.558, 1.327 | 1.558, 1.327 | 같음 |
| 작은 쪽 R1 (0.10, 0.26, 0.40 배; W1, W3) | 0.094/0.649, 0.256/0.456, 0.157/0.376 | 같은 값 | 같음 |

## Differences

1. C 의 4.2 배 W3: Designer 는 "C 는 gate 로 읽지 않음" 이라 적었다. 봉인 출력도 C 행의 W3 를 "읽지 않음 (범위 안 gate, W3)" 로 낸다 (seed 0, 1 이 G-long W3 를 넘지 못해 seed 2 하나만 남음). 내 record `reading_long_r1.md` 의 표는 C 세 seed 의 W3 범위 (0.538–1.150) 를 서술로 적었고, 그 가운데 두 seed 가 G-long W3 를 넘지 못한다는 말을 표 옆에 적지 않았다. 판정에는 닿지 않는다. 이 file 의 이 줄로 고쳐 읽는다.
2. W2 를 Designer 는 괄호 (읽지 않음) 로, 내 record 는 본문에서 "서술로만" 이라고 적었다. 같은 뜻이다.

## Reading

- Designer 의 4.2 ("R1 의 작은 u 를 덜 옮긴다로만 쓰지 않는다, b 와 u 를 나란히") 와 내 record 의 읽기가 같은 쪽이다.
- 내 record `reading_r1seeds_s0.md` 에는 식의 꼴에서 나온 셈 (가정: 1.00 배의 b 가 범위 밖에서도 같음) 이 하나 더 있다. 긴 rollout W2 의 b 0.230 은 4.2 배 u 를 약 0.24 낮출 수 있고, 짧은 rollout 의 b 0.022 는 약 0.023 만 낮춘다. 측정한 값이 아니다.
