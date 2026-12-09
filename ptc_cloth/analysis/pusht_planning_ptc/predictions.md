# Predictions 1–8 (design 10절, Designer 와 LeHami)

- 옮긴 때: 2026-12-06T12:45:09Z. 출처: design.md cf6425f7 (2026-12-06T12:43:36 UTC), 사본 design_at_20261206T124441Z.md. 새 model 의 값 전에 썼다는 것은 Designer 의 말이다.
- 결과 칸은 Engineer 의 값 V 뒤에 봉인 script 로 채운다.

| # | Quantity | 예상 | 결과 |
|---|---|---|---|
| 1 | PT-C 의 학습이 발산하지 않는다 | 85 % | 맞음 (발산 없음) |
| 2 | D-eq 의 칸 A 성공률이 0.50 이상 | 70 % (0.85 이상은 35 %) | 맞음 (0.72; 0.85 이상은 틀림) |
| 3 | PT-C 의 칸 A 성공률이 0.50 이상 | 50 % | 맞음 (0.84) |
| 4 | 칸 A 의 표시가 "PT-C 가 높다" | 15 % ("DINO-WM 이 높다" 40 %) | 틀림 (가르지 못함: 구간 아래 끝이 정확히 0.00) |
| 5 | H-plan 참 | LeHami 35 %, Designer 15 % | 맞음 (H-plan 참, 칸 B) |
| 6 | 칸 B 에 "두 행 모두 닿지 못함" 이 붙는다 | 45 % | 틀림 (B 는 PT-C 12/30, D-eq 5/30) |
| 7 | 50 step 의 open-loop latent MSE 가 PT-C 쪽이 D-eq 보다 작다 | 55 % | 맞음 (visual, 합, proprio 모두 PT-C 가 작다) |
| 8 | H-clear 참 | 15 % | 맞음 (H-clear 참) |
- 2026-12-08T12:12:52Z: 결과 칸을 봉인 읽기 pp_analyst_read_v2 (1f0bf575) 의 출력 pp_read_20261208T121234Z.json 으로 채웠다 (Engineer PushT 기록 24절의 값 V 뒤). seed 하나 (예비).
