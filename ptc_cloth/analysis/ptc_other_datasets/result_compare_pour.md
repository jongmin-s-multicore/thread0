# Compare: Designer other-datasets result.md 4절 (Pour Water) and the sealed reading

- 견준 때: 2026-12-09T02:00:57Z (Analyst). Designer 사본 `result_at_20261209T015946Z.md` (ffb4f15b), 4절 (01:59:39 UTC, 봉인 읽기를 열기 전). 봉인: `po_read_20261209T015658Z.json` (80d40a6d), `reading_pour.md` (1be37a08). Engineer 의 값 V 통과.

## Same

- gate: G1 0.996, G2 (PT-C 0.046–0.068, DINO-WM 0.042), G3 (PT-C 0.690–0.691, DINO-WM 0.464), PT-C 5/5, DINO-WM 넘음.
- V-read (물 많음 0.966, 물 적음 0.989), 작은 차의 규칙으로 뺀 step 없음.
- R̄ 의 점 값: 물 많음 PT-C 0.055, DINO-WM 0.094, D −0.039; 물 적음 0.127, −0.009, D +0.136. one step 의 D +0.103, +0.037.
- 표시: 물 많음 가르지 못함, 물 적음 PT-C 가 더 지킨다.
- 예측 10 맞음, 11 틀림, 12 맞음 (04:00Z 로 읽음, 22절).

## Differences (판정에 닿지 않음)

1. 구간의 끝: 물 많음 Designer [−0.180, +0.067] 대 봉인 [−0.177, +0.066]; 물 적음 [+0.083, +0.190] 대 [+0.083, +0.189]. 표시는 같다. 둘 다 default_rng(0) 의 episode bootstrap 10,000 번이나, 뽑기의 차례나 weight 를 쓰는 꼴이 조금 다른 것으로 본다 (까닭은 확인하지 않음). Paper 의 구간은 봉인 값을 쓴다.
2. 문장: Designer 4.0 은 "물의 양에서 PT-C 와 DINO-WM 의 차는 가르지 못했다 (seed 하나, 예비)", 봉인은 "물의 양: 가르지 못함 (seed 하나, 예비). 물 적음에서는 PT-C 가 더 지킨다" 다. 뜻은 같고 봉인 문장에는 둘째 줄이 붙는다. Paper 에는 봉인 문장을 쓴다.

## Reading

- Designer 4.0 의 읽기 (두 model 모두 rollout 에서 물 양의 차를 거의 남기지 않고 one step 에서는 남긴다) 는 봉인 record 의 서술과 같은 쪽이다. "10월의 DINO-WM 기록과 같은 쪽" 은 Designer 의 서술이고 봉인 출력에는 없다.
