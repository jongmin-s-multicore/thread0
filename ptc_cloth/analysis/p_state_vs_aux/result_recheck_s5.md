# p_state_vs_aux: re-check of "5 정정" in result.md

견준 것: `design/20261210_p_state_vs_aux/result.md` (991ca01712a5868a) 의 "## 5 정정", report `report_tf_stage4/psa_values.json` (fc55a752), `result_compare_s5.md` (e1d78e17).

## Verdict: pass

| 항목 | 확인 | 결과 |
|---|---|---|
| §5 가 그대로인가 | 정정 절과 마지막 Record 줄을 빼면 sha256 이 bfb0af97132d0940 이다 | pass |
| 1 D 구간과 출처 | C-re − C +0.057 [+0.051, +0.065], AUX-roll − E3 −0.048 [−0.056, −0.042] (4.2 배). 출처를 Analyst reader (`reading_stage4.md` 92b2028a) 와 psa 52절로 적었고, "보고에 없다" 를 report file 로 좁혔다 | pass |
| 2 cos ≈ κ ÷ 2 를 뺌 | 남긴 말의 κ 0.27–0.48 과 ε ≈ 1 은 re 의 step 11–12 값 (κ 0.265–0.477, ε 0.967–1.054) 과 맞는다. 값을 본 뒤의 cos 는 적지 않았다 | pass |
| 3 b 와 u 를 따로 | C-re − C 의 b (a160) −0.032, Δu_bias 1.00 배 +0.019, 1.60 배 +0.038. D +0.057 과 견주는 크기가 u 단위 (0.019–0.038) 다 | pass |
| 4 표시 말 | 5.3, 5.5 를 "u 가 크다/작다" 로, 5.2 를 "b 도 바뀐다" 로 바꿨다. seed 별 값 (+0.041 … +0.083; −0.022, −0.062) 은 report 와 같다 | pass |

## Note (pass 에 영향 없음)

- 대조 e1d78e17 의 작은 제안 하나는 정정에 없다: 5.5 의 "같은 바꿈 C-re − C" 곁에 "C 는 이 rollout 을 학습 때 본 적이 없다" 를 붙이는 것이다. 같은 말이 5.2 에 있으므로 고치지 않아도 된다.
