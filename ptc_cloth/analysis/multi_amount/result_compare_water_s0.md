# Compare: Designer result.md 9–10절 와 water_sim seed 0 봉인 읽기

- 적은 때: 2026-12-09T13:17:52Z (Analyst). Designer result.md (sha256 749a87dfbbfbd10b, 사본 `result_at_20261209T131752Z.md`) 의 9절 (2026-12-09T13:14:35 UTC, 봉인 읽기 전) 을 내 봉인 읽기 `reading_water_s0.md` (001b872a, v7 출력 ccb3618e), `reading_water_s0_v8b.md` (9f6ae6db, 원본 555d3bbf, v8 출력 803f7d80) 에 견주었다. 내 읽기는 Designer 9절을 보기 전에 끝났다 (13:09:36Z 와 13:13:54Z). 10절은 Designer 의 대조다.

## 같은 것

- 세 판정 (H-width DINO-WM, H-width PT-C, H-model) 모두 "읽지 못함 (seed 1 없음)", 예측 6, 7 읽지 못함.
- 네 행의 gate (DINO-WM 2/2, PT-C 5/5), G1 1.005–1.007, V-read W1 1.004–1.007, V-decode (12:27:58Z), 도구 칸과 P_EncDec 0 없음.
- G-long (W2 는 PT-C multi 만 통과, W3 는 PT-C single 만 통과) 과 W2, W3 의 모든 비교가 읽지 않음.
- 2.0 배 W1 의 R: DINO-WM single 0.019, DINO-WM multi 0.540, PT-C single 0.080, PT-C multi 0.576.
- seed 0 의 D, 구간, 표시 (서술): H-width (DINO-WM) +0.521 [+0.498, +0.546], H-width (PT-C) +0.497 [+0.475, +0.521], H-model +0.036 [+0.014, +0.058] "다르지 않다", single 끼리 +0.060 [+0.047, +0.074] "가르지 못함"; 3.0, 0.5, 1.25 배와 0.75, 1.5 배의 값과 표시도 같다 (1.25 배 H-model −0.190 [−0.332, −0.060], 1.5 배 −0.160 "PT-C 가 덜 지킨다").

## 다른 것

- 예측 2: 봉인 읽기는 "맞음" (seed 0 네 행 gate 통과), Designer 9.4 는 "seed 0 은 넘음, seed 1 뒤에 정함" 이었다. 10절에서 Designer 가 봉인 읽기의 "맞음" 을 따랐다. seed 1 의 gate 는 두 seed 판정의 절에서 따로 적는다.
- 그 밖에 다른 것은 없다.

## 봉인 읽기에만 있는 것 (서술)

- 모든 양과 창의 R 표 ("작은 차" 칸 포함), G-long 의 최대 값, 화면 끝과 clip 비, W2 와 W3 의 V-read. Designer 9절에만 있는 것: 떨어진 물의 비 (모든 양 1 % 아래) 와 seed 1 의 일정 (학습 약 16:30Z 시작, 평가 약 20:40Z 끝).
