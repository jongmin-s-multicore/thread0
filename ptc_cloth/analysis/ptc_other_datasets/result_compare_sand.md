# PT-C on other datasets: Designer result.md 1–2절 vs Analyst sealed reading (Push Sand, PhyWorld)

- 쓴 시각: 2026-12-08T15:05:12Z (Analyst). 견준 file: Designer result.md (7dfed61e, 사본 result_at_20261208T150438Z.md), 봉인 읽기 reading_sand.md (d3e2b35c), po_read_20261208T150054Z.json (be431711), reading_pw.md (03403253).

## Same (Designer 2절 뒤)

- Push Sand: "읽지 않음 (PT-C 의 gate)", PT-C 1/5, G3 (E1) DINO-WM 0.4541, PT-C 0.7996, 0.8007, 0.8007, 0.8009, 0.8008. G1 0.977, G2 (DINO-WM 0.019, PT-C 0.008–0.009), V-read 0.855, 작은 차로 뺀 step 없음, V-repro 1.1e-4.
- 서술 값: R̄ rollout PT-C 0.383, DINO-WM 0.392, D −0.010 (구간 끝의 차 0.001 안), one step 0.749, 0.816, D −0.067.
- PhyWorld: "읽지 않음 (gate)" (seed 2 가 0/5).
- 4.3: 두 dataset 모두 판정 없음. 예측 1 틀림, 2, 4, 5, 6, 7 읽지 못함.

## Different and resolved

- Designer 1절은 G3 를 episode 와 step 에 걸친 합의 비로 내어 PT-C 가 5/5 로 넘고 Push Sand 를 "다르지 않다" 로 적었다. 2.1 에서 mid4 의 법 (episode 마다의 비를 평균, m4_report.e1_of) 으로 고쳐 봉인 읽기와 같아졌다 (Designer 의 말: "Designer 의 잘못").

## One wording difference (서술)

- 예측 3 ("PhyWorld seed 2, 3 이 모두 gate S 를 넘는다"): 봉인 출력은 "읽지 못함 (seed 3 을 뺌)", Designer 는 "틀림 (seed 2 가 넘지 못함)". reading_pw.md 의 단서에 적은 대로 seed 2 가 넘지 못해 seed 3 과 상관없이 맞을 수 없으므로 Designer 의 "틀림" 이 뜻에 맞다. 봉인 출력은 고치지 않는다.
