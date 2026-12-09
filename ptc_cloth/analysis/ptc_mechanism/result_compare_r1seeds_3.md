# Compare: Designer mechanism result.md 19–20절 (R1 three seeds) and the sealed reading

- 견준 때: 2026-12-09T01:54:57Z (Analyst). Designer 사본 `result_at_20261209T015358Z.md` (3472e012). 봉인: `pm_r1seeds_20261209T015017Z.json` (8737432e), `reading_r1seeds_3.md` (03abcbf2). Engineer 의 값 V 통과.

## Same

- 세 seed 의 gate 와 두 눈 셈 (5/5 씩).
- 세 크기의 R1 seed 값과 평균, C 와 B 의 seed 값과 평균. 2.48 배와 2.00 배의 C (0.138, 0.164, 0.146 / 0.122, 0.138, 0.135) 와 B (0.312, 0.272, 0.259 / 0.445, 0.339, 0.300) 는 봉인 출력의 ref_seed_values 에서 확인했다.
- R1 − C, R1 − B 의 D, 구간, 표시 여섯 칸.
- 범위 안 b 의 R1 열다섯 칸 (모두 양수).
- 치우침의 셈 (1.00 배 0.011, 1.60 배 0.042 를 d 0.841 로 나눠 0.01–0.05, 측정 아님).
- R 의 판정 (거짓) 이 바뀌지 않음.

## One difference (문장의 글, 판정에 닿지 않음)

- Designer 19.0 의 문장: "R-TF (PT-C 꼴, teacher forcing) 는 4.2 배 천을 C 와 가르지 못한다 (cloth mid4, seed 셋)".
- 봉인 문장: "R-TF (PT-C 꼴, teacher forcing) 는 4.2 배 천에서 C 와 가르지 못한다 (cloth mid4, 세 seed)". Designer 20절은 봉인 문장을 바르게 옮겼다.
- Paper 에는 봉인 문장을 쓴다.
