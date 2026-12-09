# 비교 (판 c, 읽기 글 판 c 기준): Designer 의 result.md 13–14절 (water_sim 두 seed) 대 Analyst 의 봉인 읽기

- 쓴 때: 2026-12-09T20:22:57Z (같은 명령의 `date -u`). Analyst.
- 연 것: `result.md` (sha256 `6bdb413a5da30802`, 사본 `result_at_20261209T202257Z.md`, lab-snap a49c999b) 의 13절 (Designer 의 값, 봉인 읽기 전, lab-snap e9f06f8d) 과 14절 (Designer 의 비교).
- 내 쪽: `reading_water_2seed_c.md` (판 c, sha 아래; 중간 판 `reading_water_2seed_b.md` `ba8ebaf8`, 처음 판 `reading_water_2seed.md` `ddec54be`), 출력 `ma_read_v8_water_2seed_20261209T201752Z.json` (`ec9c9e53`), 예측 `predictions.md` (`9fec5cbf`).
- 순서: Designer 가 13절을 쓴 뒤 읽기 글을 열었고, 나는 reader 출력과 읽기 글을 낸 뒤에 result.md 를 열었다.

## 같은 것

| 칸 | 13절 (Designer) | 봉인 읽기 |
|---|---|---|
| gate | 두 seed, 네 행 모두 통과 (DINO-WM 2 / 2, PT-C 5 / 5) | 같음 |
| H-width (DINO-WM) | 참, D +0.510 [+0.488, +0.534], multi 0.533 (0.540, 0.525) 대 single 0.022 (0.019, 0.025) | D, 구간, 판정은 같음. seed 평균 multi 는 json 의 반올림 전 값으로 0.5323 이라 0.532 다 (13절 0.533 과 마지막 자리 하나 다름) |
| H-width (PT-C) | 참, D +0.489 [+0.470, +0.511], multi 0.576 (0.576, 0.575) 대 single 0.087 (0.080, 0.093) | D, 구간, 판정은 같음. seed 평균 single 은 반올림 전 값으로 0.0862 라 0.086 이다 (13절 0.087 과 마지막 자리 하나 다름) |
| H-model | 거짓, D +0.043 [+0.024, +0.063] "다르지 않다", seed 별 차 0.036, 0.050 | 같음 |
| 다른 양의 D 와 표시 | H-model 0.75 배 PT-C 가 더 지킨다, 1.25·1.5 배 덜 지킨다, single 끼리 서술 | 같음 |
| G-long | seed 1 은 네 행 모두 W2, W3 를 못 넘음. seed 0 은 PT-C multi 만 W2, PT-C single 만 W3 를 넘음 | 같음 |
| 예측 | 2 맞음, 6 맞음, 7 틀림 | 같음 |

- 내 json 으로 확인한 것: seed 평균은 json 의 반올림 전 seed 값 (`comparisons` → a200 → W1 → `seeds_X`, `seeds_Y`) 의 평균이다. DINO-WM multi 0.5323 → 0.532, DINO-WM single 0.0222 → 0.022, PT-C multi 0.5756 → 0.576, PT-C single 0.0862 → 0.086. 13.0 의 DINO-WM multi 0.533 과 PT-C single 0.087 은 세 자리로 반올림한 seed 값 (0.540, 0.525 / 0.080, 0.093) 의 평균에서 온 것으로 보이며 마지막 자리가 하나 높다 (Engineer water_sim 58절의 지적, 내 계산도 같음). D, 구간, 판정, 표시는 바뀌지 않는다. 이전 판의 "0.5325 (0.533 으로 적음)" 은 틀렸다. H-model 1.25 배 seed 조건: PT-C 두 seed 0.955, 0.917 이 모두 DINO-WM 두 seed 1.145, 1.108 보다 작다.

## 다른 것

- 판정, D, 구간에 다른 것은 없다. 위 표의 seed 평균 두 값만 마지막 자리가 하나 다르다 (반올림 순서).
- 글 하나 (판정 밖): 앞 판의 W2 사유 문장은 "DINO-WM 의 두 행이 못 넘어서 판정 비교 셋 모두 읽지 않는다" 로 적었는데, H-width (PT-C) 는 PT-C single 이 두 seed 에서 W2 를 못 넘어서 (PT-C multi 도 seed 1) 읽지 않는다. DINO-WM 행은 이 비교에 들지 않는다. Designer 의 지적이 맞고, 판 c (중간 판 b 와 같은 고침) 에서 비교마다 사유를 나누어 고쳤다 (H-width (PT-C) 의 W3 는 PT-C multi 가 두 seed 에서, PT-C single 이 seed 1 에서 못 넘음; H-model 의 W3 는 PT-C multi 와 DINO-WM multi 가 두 seed 에서 못 넘음). 결과는 같다.

## 판정 밖

- 13.0 의 말 (서술): "학습 범위가 차를 내고, model 의 종류는 2 배 물에서 차를 내지 않는다." 내 값과 맞는다. 2.0 배에서 multi − single 은 D +0.49–0.51 이고 PT-C − DINO-WM (multi) 은 +0.043 이다. 다만 이 말은 2.0 배에 한한다. 1.25 배와 1.5 배 (multi 의 학습 범위 안) 에서는 PT-C 가 DINO-WM multi 보다 덜 지킨다 (−0.191, −0.132). 0.75 배는 PT-C 가 더 지킨다 (+0.139).
- single 행의 R 이 0.02–0.09 로 작다. 이 차이의 까닭은 측정하지 않았다.
- 이 장면은 이 lab 의 PyFleX 생성기 (water_sim) 이고 ACWM Pour Water 의 장면이 아니다 (13절).
- 두 seed 이고, 구간은 episode bootstrap 만이다 (S 판).
