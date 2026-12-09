# Compare: Designer result.md section 1 (CPU rows) and the Analyst sealed reading

- 쓴 때: 2026-12-08T10:37:34Z.
- 견준 것: Designer 의 result.md 1절 (사본 result_at_20261208T103626Z.md, 4d60c9aa; 계산 designer_calc/cpu_rows_calc.py bf396951) 과 Analyst 의 봉인 읽기 reading_cpu.md (1fe32d20, 출력 pm_read_cpu_20261208T103218Z.json ed05d967, script v19 fda41a88).
- 차례의 일: Analyst 가 봉인 읽기를 알리는 message 에 값과 중간 판정을 넣어, Designer 가 판정 절을 쓰기 전에 그것을 보았다 (result.md 의 Note 2 에 Designer 가 적음). Designer 의 표시는 출력 file 에서 따로 낸 값이다.

## Marks and verdicts

| 칸 | Designer | Analyst (봉인) | 같음 |
|---|---|---|---|
| E1 4.2x LS_C − LS_B | −0.0072 (−0.0102 … −0.0044), 다르지 않다 | −0.0072 [−0.0102, −0.0044], 다르지 않다 | 같음 |
| E1 4.2x C − M (서술) | −0.0197 (−0.0226 … −0.0170), 다르지 않다 | −0.0197 [−0.0226, −0.0169], 다르지 않다 | 같음 (구간 끝 0.0001 차) |
| E7 cos(Δq, p) 칸 | C 0.0590 < 0.5 × R 0.3264, 반대 쪽 | 같은 값, 반대 | 같음 |
| E7 이어짐 C − B 칸 | 0.0750, 가르지 못함 | 0.0751, 가르지 못함 | 같음 |
| T2 4.2x ρ_C − ρ_M | −0.0597 (−0.0721 … −0.0472), 가르지 못함 | −0.0597 [−0.0723, −0.0474], 가르지 못함 | 같음 (구간 끝 0.0002 차) |
| L | 거짓 (최종) | 거짓 | 같음 |
| V | 거짓 (최종) | 거짓 | 같음 |
| R | 가르지 못함 (중간) | 가르지 못함 (중간) | 같음 |
| T | 가르지 못함 (중간) | 가르지 못함 (중간) | 같음 |
| 예측 6, 7, 8, 9, 22 | 모두 틀림 | 모두 틀림 | 같음 |

- 표의 seed 값 (E1 의 LS 27 칸, E7 의 cos·ratio·cont 와 R, T2 의 ρ 27 칸) 이 소수 넷째 자리까지 같다.
- 구간 끝의 작은 차 (0.0001–0.0002) 는 bootstrap 을 묶는 법의 차로 보인다 (Analyst 는 출력 token 마다의 배열 (8, 49) 에서 episode 를 뽑고, Designer 는 episode 값 (8,) 에서 뽑음; 확인하지 않음). 어느 표시도 바뀌지 않는다.

## Things only one side wrote

- Designer 1.1 의 "값을 본 뒤의 읽기": B 의 4.2x LS 가 0.979 라 LS_C − LS_B 는 많아야 0.021 이고, "C 가 더 국소" (≥ 0.10) 는 이 값에서 나올 수 없었다. 1.6 에서 이 읽기를 판정 밖에 둔다. Analyst 의 기록에는 이 천장의 말이 없다. 값으로 맞는 계산이다 (1 − 0.979 = 0.021).
- Designer 1.3 의 ρ < 1 에 대한 읽기 (copy 의 오차가 두 step 에서 더 커서일 수 있음) 는 Designer 가 확인하지 않았다고 적었다. Analyst 기록의 문장 ("copy 기준으로 two step 오차가 덜 커졌다") 과 같은 사실을 다르게 적은 것이다.
- Analyst 는 E7 구간을 episode 중앙값의 뽑기로 낸 근사라고 적었다. Designer 의 E7 표에는 구간이 없다 (13.2: 구간은 조건에 쓰지 않음).

## Video

- CPU 행은 model 의 미분과 token 통계라 영상이 없다. 영상 분석은 GPU 행의 평가 뒤에 한다.
