# po_sand_zroll 의 값을 읽을 때의 주의 (Coder2, 2026-12-08, Engineer 의 V 단서)

V 를 통과한 묶음 (SHA256SUMS_po_sand_zroll) 은 고치지 않고 이 file 에 적는다.

- 두 행의 실제 token 은 만드는 길이 다르다. DINO-WM 행은 기준 model 의 `encode_obs`, PT-C 행은 평가의 cache 길 (`P.encode`) 이다. 둘은 bit 같지 않고, 같은 frame 의 copy 오차가 상대 0.4 % 안에서 다르다 (Engineer 확인).
- 그래서 `PTC_minus_DINOWM_zroll` 에는 이 작은 기준 차가 섞인다. 두 행의 `zroll / copy3` (같은 행의 copy 로 나눈 비) 를 함께 읽는다.
- 이 양은 판정 값을 본 뒤에 더한 서술이고 표시를 내지 않는다.
