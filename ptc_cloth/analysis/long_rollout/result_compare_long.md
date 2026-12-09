# Long rollouts: Designer result.md 1절 vs Analyst sealed reading

- 쓴 시각: 2026-12-08T15:52:26Z (Analyst). 견준 file: Designer result.md 1절 (사본 result_at_20261208T155150Z.md), 봉인 읽기 lr_read_20261208T154641Z.json (lr_read_v3 81e8616d) 과 reading_long.md.

## Same

- H-long 가르지 못함. G-long 의 값과 통과 (C s0 W3 0.329, s1 0.304; B 세 seed W2 0.265–0.286), W2 와 W3 의 읽지 않음, 4.2 배 W1 D +0.087 [+0.034, +0.171] 가르지 못함, 2.00 배 +0.144, 2.48 배 +0.161 "C 가 덜 옮긴다", 창의 u (W1 C 0.175, B 0.262, M 0.292; W2 C 0.383, M 0.618; W3 B 1.558, M 1.327), M − C W1 +0.116 "C 가 덜 옮긴다", clip 중앙값 (W3 4.2 배 0.68, 1.60 배 0.72), V-gen 의 px 차 (1.00 배 −0.12, 4.2 배 +0.10), 판정 문장의 단서 둘.
- Designer 는 Coder 의 report_v2 를 읽고 규칙을 다시 적용했다. 봉인 읽기는 평가 npz 에서 따로 냈다. 두 길의 값이 같다.

## Different (서술, 판정은 같음)

1. 예측 3, 4 (H-long 참 / 사라진다): Designer "틀림 (가르지 못함)", 봉인 출력 "읽지 못함 (W3 읽지 않음)". H-long 의 판정이 가르지 못함으로 정해졌으므로 Designer 의 "틀림" 이 뜻에 맞다. 봉인 출력은 고치지 않는다.
2. V-gen 의 표본 오차: Designer 는 ddof 0 (0.051, 0.034), 봉인 읽기는 ddof 1 (0.05, 0.03 으로 반올림). 15절의 말은 정하지 않았고, Engineer 10절은 result 에 봉인 읽기 (ddof 1) 의 값을 쓰자고 했다.
3. episode 수: Designer 가 0.10 배와 0.26 배의 N = 17 을 적었다. 봉인 읽기의 기록은 이것을 빠뜨려 Addendum 으로 고쳤다.

## Only in one file (서술)

- Designer 1.4 의 u(k) 곡선 값과 copy 의 u, 1.6 의 action 통계와 ffmpeg 판 이야기는 봉인 출력에 없다 (Coder 의 report 와 vgen_note 에서).
