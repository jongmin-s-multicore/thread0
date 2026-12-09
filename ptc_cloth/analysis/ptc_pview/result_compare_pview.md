# H-pview: Designer result.md vs Analyst sealed reading

- 쓴 시각: 2026-12-08T12:27:46Z (Analyst). 견준 file: Designer result.md 1절 (88fc044e, 사본 result_at_20261208T122713Z.md), Analyst 봉인 읽기 pv_read_20261208T122428Z.json (pv_read_v6 21b1d5cd) 과 reading_pview.md (ed9c2b3d), Engineer pview 기록 10절.

## Same

- 판정 H-pview 거짓 (Q1 "p 로 읽히지 않는다", Q4 몰림 "몰리지 않는다"), 둘째 서술 판정 거짓, Q5 는 판정을 바꾸지 않음.
- 표시: Q2 읽지 않음 (V-read), Q3 다르지 않다 (−0.003 [−0.007, +0.002]), Q4 넓이 비례하지 않는다 (기울기 0.46, R² 0.99).
- 1.1 의 P_X, V-read, R²_in, V-pos 의 값과 통과/넘지 못함 다섯 행 모두. 1.2 의 u 표 (여섯 크기 × 다섯 입력). 1.3 의 E_in, E_out 과 구간 (범위 안 다섯 set). 예측 1–8 의 결과 (7 은 둘 다 아직).
- 세 구현 (Coder 출력, Engineer my_pv.json, 봉인 읽기) 의 값이 같다 (Engineer 10절의 말: 끝자리까지).

## Only in one file (서술)

- Designer 1.3 의 4.2 배 행 (E_in 1.104, E_out 2.02, n_τ 31.6, 천 pixel 7,947) 과 범위 안의 n_τ 평균, 천 pixel 평균은 출력 file 에서 옮긴 값이다. 봉인 script 는 범위 안 다섯 set 의 E 만 내고 4.2 배 행은 내지 않는다. 넓이 기울기의 점 (ln 평균 px) 은 봉인 출력과 같다 (예: 1.00 배 e^7.806 = 2,455).
- Designer 1.6: rollout 의 u 를 Analyst 봉인 읽기가 낸다고 적었다. 봉인 출력의 "rollout p (3.5)" 에는 (b), (a2) 의 P_roll, P_real, u_roll, u_real 이 C seed 0–2 와 1.00, 2.00, 2.48, 4.2 배로 있다. (b) 가 V-read 를 넘지 못해 크기의 읽기로 쓰지 않는다는 점은 같다.
- 다른 값이나 다른 표시는 없다.
