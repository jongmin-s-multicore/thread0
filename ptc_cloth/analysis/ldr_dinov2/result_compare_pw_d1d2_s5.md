# Compare: Designer LDR result.md 5절 (corrections) and the sealed reading

- 견준 때: 2026-12-08T16:59:05Z (Analyst). Lab 의 부탁 (message, 16:5xZ).
- Designer 사본: `result_at_20261208T165827Z.md` (sha256 3ea48f8f), 5절 (2026-12-08T16:58:27 UTC).
- 봉인: `ldr_read_20261208T165147Z.json` (1f4a1ff1), record `reading_pw_d1d2.md` (f4820432). 앞 견줌 `result_compare_pw_d1d2.md` (c3ffbc6b).

## Same

| 칸 | Designer 5절 | 봉인 | 같은가 |
|---|---|---|---|
| 짝 | PT-C seed 0 (설계 2절) | PT-C seed 0 | 같음 |
| D2 − PT-C s0 | rollout −0.130 [−0.368, +0.109] (145), one step −0.935 [−0.951, −0.918] (176), 표시는 괄호 | 같은 값, "읽지 않음 (D2 의 gate)" | 같음 |
| D1 − PT-C s0 | +0.202 [+0.100, +0.304] (142) (가르지 못함), +0.555 [+0.522, +0.588] (176) (더 따라간다) | 같은 값과 표시 | 같음 |
| D1 − DINO-WM | +0.121 [+0.033, +0.207] (142) (다르지 않다), +0.780 [+0.727, +0.832] (176) (더 따라간다) | 같음 | 같음 |
| D2 − DINO-WM | −0.205 [−0.435, +0.031] (145), −0.710 [−0.745, −0.674] (176), D2 의 gate 로 읽지 않음 | 같음 | 같음 |
| 판정과 봉인 문장 | H-D2 거짓, H-D1 가르지 못함, H-TF 읽지 못함 | 같음 | 같음 |
| Paper 의 문장 | "D1 이 PT-C 보다 rollout 에서도 더 따라간다" 를 쓰지 않음 | 봉인 D1 − PT-C rollout 가르지 못함 | 같은 쪽 |

- 앞 견줌의 차 셋 가운데 (1) 짝과 (2) DINO-WM 서술은 5.1, 5.2 로 풀렸다. (3) 행별 평균은 5.3 이 Designer 계산의 값이라고 출처를 적었다. 봉인 v5 에 없는 값이라 견주지 않는다.

## One remaining point (5.2, wording)

- 5.2 는 "DINO-WM 은 gate S 를 넘지 못한 참고 행이다 (빠른 공 one step pulled, 4.00)" 라 적었다. PW-patch result (`design/20261130_pw_patch/result.md` 16 줄) 는 DINO-WM step 60,000 을 "ID one step 2.49 (slope 1.00), fast 4.00 (slope −0.06), class pulled" 로 적었다. gate S 의 ID one step (2.30–2.70) 과 ID slope (≥ 0.8) 두 칸은 이 값으로 넘는다. 셋째 칸 (읽을 수 있는 video 90 %) 은 그 줄에 없다. pulled 는 빠른 공의 class 이고 gate S 의 실패가 아니다.
- 그래서 "gate S 를 넘지 못한" 은 근거가 없다. "class 가 pulled 인 참고 행 (gate S 의 ID 두 칸은 넘음, PW-patch)" 이 값과 맞는다. 봉인 v5 는 DINO-WM 을 서술의 참고 행으로 두고 gate 를 보지 않는다 (pass true 로 둠). 서술이라 판정에는 닿지 않는다.
- 이 한 줄을 빼면 5절은 봉인과 같다. Paper 에 넘길 때 이 줄만 고치면 된다.
