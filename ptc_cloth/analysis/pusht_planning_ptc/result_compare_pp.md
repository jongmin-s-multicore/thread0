# PushT planning: Designer result.md vs Analyst sealed reading

- 쓴 시각: 2026-12-08T12:16:26Z (Analyst). 견준 file: Designer result.md (c5d045e1, 사본 result_at_20261208T121544Z.md, designer_calc/pp_calc.json 9d5f5513), Analyst 봉인 읽기 pp_read_20261208T121234Z.json (pp_analyst_read_v2 1f0bf575), 설계 19절 (e9ba77f8).

## Same

- 칸 A, B, C 의 성공 수와 비율, Δ, 칸 A, B 의 구간, 표시, H-plan 참, H-clear 참, 6.4 붙임말 없음, PT-C 발산 없음, 예측 1–8 의 맞음/틀림이 모두 같다.
- open-loop visual latent q 의 MSE (model step 10): PT-C 0.392, D-eq 0.516 로 같다.
- history 대조: Designer 는 19절대로 개수로 견주어 "history 가 기준을 바꾼다" (36/50 대 41/50, 차 5) 를 적었다. 내 script 는 소수 뺄셈으로 이 말을 빠뜨렸다 (reading_pp.md 의 단서 1). 19절의 법으로 읽으면 Designer 의 말이 맞다. 판정에 닿지 않는다.
- card: 19절대로 판정 문장에 card 말이 없다. 내 script 의 출력에도 없다.

## Different (칸 C 의 구간, 서술)

| 양 | Analyst (봉인) | Designer | Engineer (기록 24) |
|---|---|---|---|
| 칸 C Δ 의 구간 | [0.048, 0.375] | [0.05, 0.381] | [0.048, 0.375] |
| 칸 C e (px) 의 구간 | [−13.4, 30.2] | [−13.2, 29.8] | 적지 않음 |

- 까닭: 내 script 와 Engineer 는 설계 16.3 대로 궤적 번호 0–20 의 21 개에서 복원 추출한다 (칸 C 에 episode 가 없는 궤적이 뽑혀도 그 궤적은 0 개의 episode 로 들어간다). Designer 의 pp_calc.py 는 칸에 실제로 있는 궤적 (np.unique) 에서만 뽑는다. 칸 C 의 targets 에는 궤적 21 개 가운데 18 개만 있어 (episode 20 개) 뽑기가 다르다. 칸 A, B 는 21 궤적이 모두 있어 같다.
- 칸 C 는 표시가 없는 칸 (6.2, 값만) 이라 판정에 닿지 않는다. result 의 칸 C 구간은 설계 16.3 의 법으로는 [0.048, 0.375] 다.
