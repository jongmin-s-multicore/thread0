# p_state_vs_aux: re-check of "4 정정" in result.md

견준 것: `design/20261210_p_state_vs_aux/result.md` (b8e586cd8578f794) 의 "## 4 정정", report v2 `psa_values.json` (8beea814), `result_compare_s4.md` (209e9178).

## Verdict: pass

| 항목 | 확인 | 결과 |
|---|---|---|
| §4 가 그대로인가 | 정정 절과 마지막 Record 줄을 빼면 sha256 이 264178d7e3b74be4 다 | pass |
| 1 가설 (ii) "반대 쪽" | 설계 246 줄, H-carry +0.012 [+0.008, +0.016] | pass |
| 2 범위 0.09–0.46 과 같은 set 끼리의 견줌 | 1.00 배 rollout k12 0.090 / 0.091 < 실제 k4, k8 0.305–0.456. 4.2 배 0.044 / 0.035 < 0.090–0.301 | pass |
| 3 좁힌 문장 | 말한 칸은 모두 P0 보다 0.10 이상 높다 | pass |
| 4 step 7–10 의 비 | 1.00 배 0.40–0.43, 4.2 배 0.44–0.45. step 4–6 값도 같고 step 4–10 모두 1 아래다 | pass |
| 5 "u, b, gate 상태만" | v2 에 R1b, E3 의 b 가 있고 e_tok, velocity 는 없다 | pass |

## Note (pass 에 영향 없음)

- 정정 1 의 "반대 쪽" 에는 범위 말이 없다. 설계가 이 가설에 쓰는 양은 teacher forcing 으로 학습한 R1 의 checkpoint 하나 (R1 대 R1-re) 다. stage-4 의 C-re − C (+0.057, rollout 학습의 weight) 가 §5 에 들어오므로, "teacher forcing 으로 학습한 R1 의 weight 에서" 를 붙이면 넓게 읽히지 않는다.
