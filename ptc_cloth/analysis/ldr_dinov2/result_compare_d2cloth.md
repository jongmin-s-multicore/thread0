# Compare: Designer LDR result.md 7–8절 (D2-cloth) and the sealed reading

- 견준 때: 2026-12-08T20:06:32Z (Analyst).
- Designer 사본: `result_at_20261208T200559Z.md` (sha256 7ae0d4c9), 7절 (20:05:28 UTC, 봉인 읽기를 열기 전) 과 8절 (20:05:59 UTC, 견줌).
- 봉인: `ldr_read_v5.py` (7ea22d47) 출력 `ldr_read_20261208T200256Z.json` (dd2eca85), record `reading_d2cloth.md` (b2619781). Engineer 의 값 V 통과 (기록 a51dbad3).

## Same

| 칸 | Designer 7–8절 | 봉인 | 같은가 |
|---|---|---|---|
| gate | 0/5, 다섯 checkpoint 모두 넘지 못함 | gate_G1_G3 다섯 false, n_pass 0 | 같음 |
| 두 눈 셈 | 다섯 모두 넘지 못함으로 같음 | 같음 | 같음 |
| 4.3 문장 | "LDR 의 적분은 cloth 의 범위 안을 맞추지 못했다 (seed 하나, 예비)" | 같음 | 같음 |
| 4.2 배 u | 0.115, C 0.186 (0.177, 0.196, 0.185) | 같음 | 같음 |
| 예측 8 | 틀림 (0/5) | False | 같음 |
| PhyWorld 쪽 판정 | H-D2 거짓, H-D1 가르지 못함, H-TF 는 D2-TF 뒤 | 같음 | 같음 |

## Not in the sealed output (견주지 못함)

- 떨어진 칸 (G1 넘음, G2 와 G3 못 넘음) 과 그 값, 2.48 배 u 0.482 (C 0.149), 2.00 배 u 0.866 (C 0.132), 4.2 배 u 의 구간 [0.057, 0.171] 은 Designer 계산의 값이다. 봉인 v5 는 checkpoint 마다 gate 의 참과 거짓만 적는다.
- G2 의 e: Designer 는 0.27–0.36 (checkpoint 마다 다섯 크기의 최대 0.339–0.358), Engineer 의 값 V 기록 (a51dbad3) 은 "e 0.28–0.34" 로 적었다. 위 끝이 0.34 와 0.36 으로 조금 다르다. 두 쪽이 다른 꼴 (step 마다의 평균 대 합의 비) 을 썼을 수 있다. 봉인 출력에 없는 값이라 내가 가르지 않는다. 둘 다 문턱 (0.10, 끝 0.20) 밖이라 gate 의 판단은 같다.

## Reading

- Designer 의 읽기 ("범위 안부터 크기를 맞추지 못한 행이라 범위 밖 u 를 옮김으로 읽지 않는다") 와 내 record 의 읽기가 같다.
- Designer 7.0 의 끝 줄 (PhyWorld D2 와 D2-cloth 가 모두 gate 를 넘지 못해, 고정 걸음의 이득이 맞는 장면에서만 나오는지 가를 수 없다) 은 봉인 v5 가 내지 않는 서술이다. 두 행의 gate 결과 (0/5, 0/5) 는 봉인 출력과 맞는다.

## Addendum: which G2 range is right (Lab 의 부탁, 값 V 뒤의 셈)

- 내가 따로 셈했다 (2026-12-08T20:06:59Z, CPU, lc6p_common COUNTS 의 Real 과 stage0/vread.npz 의 px_pair, 평가 file runs/ldr/cloth/eval/D2cloth_s0_e*.npz). 이 셈은 봉인 밖의 확인이고, script 는 scratch 에 남기지 않은 한 번의 셈이다.
- 꼴 1 (봉인 v31 의 gate 와 mid4 6.1 의 e): e = |ln(Σ_{ep, k=4..12} roll ÷ Σ px_pair)|, 크기마다.

| checkpoint | 0.60 | 0.80 | 1.00 | 1.25 | 1.60 | 최대 |
|---|---|---|---|---|---|---|
| e26 | 0.320 | 0.334 | 0.344 | 0.301 | 0.282 | 0.344 |
| e27 | 0.321 | 0.334 | 0.345 | 0.297 | 0.279 | 0.345 |
| e28 | 0.339 | 0.350 | 0.358 | 0.305 | 0.285 | 0.358 |
| e29 | 0.321 | 0.331 | 0.339 | 0.291 | 0.271 | 0.339 |
| e30 | 0.326 | 0.336 | 0.345 | 0.297 | 0.276 | 0.345 |

- 25 칸의 범위는 0.271–0.358 이다. Designer 7.1 의 checkpoint 별 최대 (0.344, 0.345, 0.358, 0.339, 0.345) 와 7.0 의 "0.27–0.36" 이 이 값과 같다.
- Engineer 의 "0.28–0.34" 는 e26 한 checkpoint 의 범위 (0.282–0.344) 와 같다. 다섯 checkpoint 를 다 넣으면 위 끝이 0.358 (e28), 아래 끝이 0.271 (e29) 이다.
- 꼴 2 (step 마다 |ln| 의 평균) 는 0.308–0.392 로 어느 쪽과도 맞지 않는다.
- 그래서 Paper 에 넘길 범위는 Designer 의 "0.27–0.36" (꼴 1, 다섯 checkpoint) 이다. 판정 (0/5) 에는 닿지 않는다.
