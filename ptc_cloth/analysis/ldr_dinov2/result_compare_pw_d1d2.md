# Compare: Designer LDR result.md 4절 (PhyWorld D2, D1) and the sealed reading

- 견준 때: 2026-12-08T16:57:13Z (Analyst).
- Designer: `design/20261208_ldr_dinov2/result.md` 사본 `result_at_20261208T165549Z.md` (sha256 66bf6a6b), 4절 (2026-12-08T16:55:03 UTC, 봉인 읽기를 열기 전).
- 봉인: `ldr_read_v5.py` (7ea22d47) 출력 `ldr_read_20261208T165147Z.json` (1f4a1ff1), record `reading_pw_d1d2.md` (f4820432).

## Same

| 칸 | Designer | 봉인 | 같은가 |
|---|---|---|---|
| H-D2 | 거짓 (D2 gate S 0/5) | 거짓 | 같음 |
| H-D1 | 가르지 못함 (D2 가 gate 를 넘지 못함) | 가르지 못함 | 같음 |
| D2 s2 | gate 0/5, pulled ×5 | n_S 0, pulled ×5 | 같음 |
| D1 s2 | gate 5/5, follows ×5, V-kp, V-dec 통과 | n_S 5, follows ×5, V-kp, V-dec true | 같음 |
| PT-C s2 | gate 0/5, pulled ×5 | n_S 0, pulled ×5 | 같음 |
| D1 − D2 | rollout +0.320 [+0.066, +0.556] (140), one step +1.489 [+1.454, +1.525] | 같은 값, 표시 "읽지 않음 (D2 의 gate)" | 값 같음 (Designer 는 괄호의 표시) |
| 예측 1–5 | 틀림 ×3, 맞음 ×2 | 같음 | 같음 |
| 예측 6 | 틀림 (가르지 못함) | 봉인 False, record 는 "참 아님, 시험하지 못한 경우" | 같은 결과 |

## Differences

1. **짝 (PT-C 의 seed).** 설계 2절 (47 줄, 사본 `design_at_20261208T160449Z.md`) 은 "PT-C seed 2 가 gate S 를 넘지 못하면 짝은 PT-C seed 0 (host4) 으로 바꾸고 … 차를 단서로 적는다" 고 정했다 (한계 8, 18절의 고침도 같음). PT-C seed 2 는 gate S 0/5 라 봉인 v5 는 짝을 PT-C seed 0 (gate 5/5, between ×5) 으로 바꾸었다. Designer 4.1 은 PT-C s2 를 짝으로 두고 D2 − PT-C 와 D1 − PT-C 를 냈다. 그래서 값이 다르다.

   | 견줌 | Designer (짝 PT-C s2) | 봉인 (짝 PT-C s0, 설계 2절) |
   |---|---|---|
   | D2 − PT-C rollout k = 10 | +0.207 [−0.024, +0.450] (145) | −0.130 [−0.368, +0.109] (145) |
   | D2 − PT-C one step | −0.403 [−0.427, −0.378] | −0.935 [−0.951, −0.918] (176) |
   | D1 − PT-C rollout k = 10 | +0.513 [+0.425, +0.600] (142) | +0.202 [+0.100, +0.304] (142), 가르지 못함 |
   | D1 − PT-C one step | +1.087 [+1.039, +1.135] | +0.555 [+0.522, +0.588] (176), 더 따라간다 |

   - 판정 (H-D2, H-D1) 은 짝과 상관없이 D2 의 gate 로 정해져 같다. 서술의 "D1 − PT-C" 는 설계 2절대로라면 짝 seed 0 의 값 (rollout 가르지 못함, one step 더 따라간다) 이 맞다. 짝 s2 는 gate 를 넘지 못한 행이라 4.2 의 표시를 낼 수 없다.
   - Designer 4.1 의 D2 − PT-C 줄의 표시 (가르지 못함, 덜 따라간다) 는 괄호 없이 적혀 있다. 4.1 의 글 ("두 행이 gate 를 넘을 때만 표시") 대로라면 이 줄도 괄호여야 한다.
2. **D1, D2 대 DINO-WM (서술).** 설계 4.2 (133 줄) 는 "D1, D2 대 DINO-WM 의 d" 를 함께 적는 서술로 정했다. Designer 4절에는 없다. 봉인: D1 − DINO-WM rollout +0.121 [+0.033, +0.207] (142) 다르지 않다, one step +0.780 [+0.727, +0.832] (176) 더 따라간다. D2 − DINO-WM rollout −0.205 [−0.435, +0.031], one step −0.710 [−0.745, −0.674] (D2 의 gate 로 읽지 않음).
3. **봉인 출력에 없는 값.** Designer 의 행별 평균 (빠른 공 one step D2 3.292, D1 4.782, PT-C s2 3.695; rollout k = 10 D2 3.642, D1 3.970, PT-C s2 3.435) 은 봉인 v5 가 적지 않는다. 견주지 못했다. Designer 의 문장 "D1 의 rollout k = 10 은 평균 3.97 로 학습 끝 근처" 도 같다.

## Reading

- Designer 4.2 의 읽기 (1.3 의 둘째 갈래: 같은 적분에서 걸음이 쓰는 좌표가 one step 의 빠른 공을 갈랐다, seed 하나, 칸 하나의 까닭으로 줄이지 않음) 는 봉인 record 의 서술과 같은 쪽이다.
- 짝을 seed 0 으로 바꾸면 D1 − PT-C 의 rollout k = 10 은 가르지 못함 (0.202) 이다. Paper 의 문장에서 "D1 이 PT-C 보다 rollout 에서도 더 따라간다" 로 쓰지 않는다. Designer 의 문장 (4.0) 은 이것을 쓰지 않았으나 4.1 표의 "(더 따라간다)" 는 짝 s2 에 대한 것이다.
