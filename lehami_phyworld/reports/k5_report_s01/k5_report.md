# K5: LeWM run1 의 encoder 를 고정한 LeHami

규칙은 `notes/lehami.md` 의 'K5' 절이다 (판정 규칙 1-3, 가설 H-K5a 와 H-K5b). 값은 `chain_k5.sh` 가 낸 평가 file 과 K0 readout 이고 이 표는 `k5_report.py` 가 만든다. G1 은 fast 평균 ≥ 4.7 이고 fast slope ≥ 0.7, S 는 ID slope ≥ 0.8 (K0 의 문턱, 점 추정) 이다. 판정 checkpoint 는 step 61,170 이다.

## 장치와 고정 확인

| run | 학습 GPU | 학습 host | 평가 GPU | K0 readout GPU (host) 61,170 | 고정 확인 (모든 checkpoint 의 encoder = run1) |
|---|---|---|---|---|---|
| K5 A_s0 | NVIDIA GeForce RTX 3090 Ti | ubuntu | NVIDIA GeForce RTX 3090 Ti | NVIDIA GeForce RTX 3090 Ti (ubuntu) | 통과 |
| K5 B_s0 | NVIDIA GeForce RTX 3060 | super | NVIDIA GeForce RTX 3090 | NVIDIA GeForce RTX 3090 (ubuntu) | 통과 |
| K5 C_s0 | NVIDIA GeForce RTX 3090 | ubuntu | NVIDIA GeForce RTX 3090 | NVIDIA GeForce RTX 3090 (ubuntu) | 통과 |
| K5 A_s1 | NVIDIA GeForce RTX 3090 | ubuntu | NVIDIA GeForce RTX 3090 | NVIDIA GeForce RTX 3090 (ubuntu) | 통과 |
| K5 B_s1 | NVIDIA GeForce RTX 3090 Ti | ubuntu | NVIDIA GeForce RTX 3090 Ti | NVIDIA GeForce RTX 3090 Ti (ubuntu) | 통과 |

## K5 의 행 (같은 arm 과 seed 의 LH-P, K2 행과 나란히)

열의 뜻은 `report_lehami.py` 와 같다.

| run | fast real | slope | ID one step | slope | gate | ID | slow | fast | slope | class | ID k=10 | slow k=10 | fast k=10 | large r ret. one step | k=10 | small r ret. one step | k=10 | fast one step from p | k=10 from p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LH-P A_s0 | 3.17 | -0.16 | 2.92 | -0.05 | FAIL 12 | 2.92 | 2.69 | 2.74 | -0.06 | pulled | -2.01 | -4.47 | 1.32 | 1.01 | 0.81 | 0.99 | 0.80 | 3.66 | 3.08 |
| K2 A_s0 | 5.25 | 1.06 | 2.67 | 0.99 | pass | 2.67 | 0.61 | 5.97 | 0.97 | follows | 2.44 | 1.54 | 2.37 | 0.99 | 0.88 | 1.00 | 1.00 | 5.61 | 4.85 |
| K5 A_s0 | 5.22 | 0.93 | 2.65 | 1.10 | pass | 2.65 | 0.93 | 5.08 | 0.47 | between | 2.44 | 0.50 | 4.89 | 0.99 | 0.68 | 1.02 | 0.67 | 5.73 | 4.82 |
| LH-P B_s0 | 4.62 | 1.07 | 2.58 | 0.64 | FAIL 12 | 2.58 | 1.17 | 4.10 | 0.59 | between | 2.48 | 1.17 | 1.05 | 1.00 | 0.62 | 0.99 | 0.41 | 4.58 | 6.98 |
| K2 B_s0 | 5.31 | 1.01 | 2.59 | 1.06 | pass | 2.59 | 0.57 | 6.16 | 1.54 | follows | 2.19 | 0.08 | 5.49 | 0.99 | 0.54 | 0.99 | 0.60 | 5.60 | 4.93 |
| K5 B_s0 | 5.20 | 0.95 | 2.51 | 1.00 | pass | 2.51 | 0.24 | 5.82 | 1.99 | follows | 2.38 | 0.85 | 4.57 | 0.98 | 0.64 | 0.97 | 0.59 | 5.91 | 4.87 |
| LH-P C_s0 | 4.90 | 1.42 | 3.29 | 0.61 | FAIL 2 | 3.29 | 0.64 | 3.18 | -0.12 | pulled | 2.59 | 2.34 | 2.06 | 0.78 | 0.47 | 0.64 | 0.67 | 2.16 | 1.72 |
| K2 C_s0 | 5.21 | 0.98 | 2.73 | 0.99 | FAIL 2 | 2.73 | -0.17 | 4.49 | 0.36 | between | 1.95 | 0.92 | 3.42 | 0.84 | 0.65 | 0.89 | 0.77 | 5.48 | 4.14 |
| K5 C_s0 | 5.26 | 1.01 | 2.85 | 0.97 | FAIL 2 | 2.85 | -0.04 | 4.13 | -0.27 | pulled | 1.84 | 0.20 | 3.47 | 0.77 | 0.53 | 0.87 | 0.67 | 5.88 | 3.91 |
| LH-P A_s1 | 4.62 | 0.32 | 2.72 | 0.46 | FAIL 12 | 2.72 | 1.98 | 3.30 | 0.02 | pulled | -1.16 | -6.21 | -0.67 | 0.99 | 0.77 | 1.00 | 0.77 | 5.92 | 6.48 |
| K2 A_s1 | 5.20 | 0.94 | 2.48 | 1.00 | pass | 2.48 | 0.60 | 5.21 | 0.87 | follows | 2.65 | 1.00 | 4.91 | 0.99 | 0.89 | 1.02 | 0.79 | 5.83 | 5.35 |
| K5 A_s1 | 5.16 | 0.84 | 2.61 | 1.09 | pass | 2.61 | 1.14 | 4.69 | -0.01 | between | 2.48 | 0.58 | 5.43 | 0.99 | 0.64 | 1.03 | 0.58 | 5.94 | 4.81 |
| LH-P B_s1 | 4.26 | 0.53 | 0.36 | 0.06 | FAIL 12 | 0.36 | 0.55 | 1.67 | 0.72 | between | 4.00 | 0.56 | 8.54 | 0.99 | 0.21 | 0.98 | 0.31 | 4.87 | 4.16 |
| K5 B_s1 | 5.16 | 0.93 | 2.49 | 0.96 | pass | 2.49 | 0.39 | 5.74 | 1.87 | follows | 2.21 | 0.22 | 4.43 | 0.98 | 0.61 | 1.02 | 0.51 | 5.95 | 4.84 |

## 값: checkpoint × feature (K0 의 꼴)

q 는 projector 출력 (96 차원), CLS 는 projector 앞의 encoder 출력 (192 차원, 고정이므로 run1 의 CLS) 이다.

| checkpoint | feature | dim | x R2 | y R2 | r R2 | fast mean | fast slope | ID mean | ID slope | slow mean | G1 | S |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K5_A0_30000 | CLS | 192 | 1.000 | 1.000 | 0.999 | 5.238 | 0.957 | 2.494 | 0.990 | 0.508 | pass | pass |
| K5_A0_30000 | q | 96 | 1.000 | 1.000 | 0.996 | 5.177 | 0.846 | 2.512 | 0.998 | 0.566 | pass | pass |
| K5_A0_61170 | CLS | 192 | 1.000 | 1.000 | 0.999 | 5.238 | 0.957 | 2.494 | 0.990 | 0.508 | pass | pass |
| K5_A0_61170 | q | 96 | 1.000 | 1.000 | 0.996 | 5.218 | 0.934 | 2.491 | 0.991 | 0.512 | pass | pass |
| K5_A1_30000 | CLS | 192 | 1.000 | 1.000 | 0.999 | 5.238 | 0.957 | 2.494 | 0.990 | 0.508 | pass | pass |
| K5_A1_30000 | q | 96 | 1.000 | 1.000 | 0.997 | 5.238 | 0.887 | 2.487 | 1.003 | 0.580 | pass | pass |
| K5_A1_61170 | CLS | 192 | 1.000 | 1.000 | 0.999 | 5.238 | 0.957 | 2.494 | 0.990 | 0.508 | pass | pass |
| K5_A1_61170 | q | 96 | 1.000 | 1.000 | 0.997 | 5.164 | 0.837 | 2.497 | 0.991 | 0.512 | pass | pass |
| K5_B0_30000 | CLS | 192 | 1.000 | 1.000 | 0.999 | 5.238 | 0.957 | 2.494 | 0.990 | 0.508 | pass | pass |
| K5_B0_30000 | q | 96 | 1.000 | 1.000 | 0.998 | 5.219 | 0.951 | 2.499 | 0.997 | 0.553 | pass | pass |
| K5_B0_61170 | CLS | 192 | 1.000 | 1.000 | 0.999 | 5.238 | 0.957 | 2.494 | 0.990 | 0.508 | pass | pass |
| K5_B0_61170 | q | 96 | 1.000 | 1.000 | 0.998 | 5.196 | 0.951 | 2.489 | 0.998 | 0.532 | pass | pass |
| K5_B1_30000 | CLS | 192 | 1.000 | 1.000 | 0.999 | 5.238 | 0.957 | 2.494 | 0.990 | 0.508 | pass | pass |
| K5_B1_30000 | q | 96 | 1.000 | 1.000 | 0.998 | 5.223 | 0.938 | 2.494 | 0.987 | 0.492 | pass | pass |
| K5_B1_61170 | CLS | 192 | 1.000 | 1.000 | 0.999 | 5.238 | 0.957 | 2.494 | 0.990 | 0.508 | pass | pass |
| K5_B1_61170 | q | 96 | 1.000 | 1.000 | 0.998 | 5.158 | 0.927 | 2.480 | 0.983 | 0.545 | pass | pass |
| K5_C0_30000 | CLS | 192 | 1.000 | 1.000 | 0.999 | 5.238 | 0.957 | 2.494 | 0.990 | 0.508 | pass | pass |
| K5_C0_30000 | q | 96 | 1.000 | 1.000 | 0.994 | 5.316 | 1.013 | 2.500 | 1.001 | 0.585 | pass | pass |
| K5_C0_61170 | CLS | 192 | 1.000 | 1.000 | 0.999 | 5.238 | 0.957 | 2.494 | 0.990 | 0.508 | pass | pass |
| K5_C0_61170 | q | 96 | 1.000 | 1.000 | 0.995 | 5.256 | 1.007 | 2.482 | 0.989 | 0.595 | pass | pass |

## 규칙 2: 다시 읽은 q 와 K5 평가 file 의 저장값 (K0 의 규칙 1)

| checkpoint | rule 1 | feature array: largest difference (float16 steps) | entries beyond one step | fit array vs emb_fit: largest difference | xy_cf array: largest difference | GPU (K0 / stored) | weights | note |
|---|---|---|---|---|---|---|---|---|
| K5_A0_30000 | pass | 0.0 | 0 of 3244032 | 0.0e+00 | 0.0e+00 | NVIDIA GeForce RTX 3090 Ti / NVIDIA GeForce RTX 3090 Ti | same sha256 |  |
| K5_A0_61170 | pass | 0.0 | 0 of 3244032 | 0.0e+00 | 0.0e+00 | NVIDIA GeForce RTX 3090 Ti / NVIDIA GeForce RTX 3090 Ti | same sha256 |  |
| K5_A1_30000 | pass | 0.0 | 0 of 3244032 | 0.0e+00 | 0.0e+00 | NVIDIA GeForce RTX 3090 / NVIDIA GeForce RTX 3090 | same sha256 |  |
| K5_A1_61170 | pass | 0.0 | 0 of 3244032 | 0.0e+00 | 0.0e+00 | NVIDIA GeForce RTX 3090 / NVIDIA GeForce RTX 3090 | same sha256 |  |
| K5_B0_30000 | pass | 0.0 | 0 of 3244032 | 0.0e+00 | 0.0e+00 | NVIDIA GeForce RTX 3090 / NVIDIA GeForce RTX 3090 | same sha256 |  |
| K5_B0_61170 | pass | 0.0 | 0 of 3244032 | 0.0e+00 | 0.0e+00 | NVIDIA GeForce RTX 3090 / NVIDIA GeForce RTX 3090 | same sha256 |  |
| K5_B1_30000 | pass | 0.0 | 0 of 3244032 | 0.0e+00 | 0.0e+00 | NVIDIA GeForce RTX 3090 Ti / NVIDIA GeForce RTX 3090 Ti | same sha256 |  |
| K5_B1_61170 | pass | 0.0 | 0 of 3244032 | 0.0e+00 | 0.0e+00 | NVIDIA GeForce RTX 3090 Ti / NVIDIA GeForce RTX 3090 Ti | same sha256 |  |
| K5_C0_30000 | pass | 0.0 | 0 of 3244032 | 0.0e+00 | 0.0e+00 | NVIDIA GeForce RTX 3090 / NVIDIA GeForce RTX 3090 | same sha256 |  |
| K5_C0_61170 | pass | 0.0 | 0 of 3244032 | 0.0e+00 | 0.0e+00 | NVIDIA GeForce RTX 3090 / NVIDIA GeForce RTX 3090 | same sha256 |  |

Values: K0 minus stored. Limit 0.01 for the 'rule' items, none for the 'info' items.

| checkpoint | item | K0 | stored | difference | limit | status |
|---|---|---|---|---|---|---|
| K5_A0_30000 | velocity fast mean | 5.1770 | 5.1770 | +0.0e+00 | 0.01 | within |
| K5_A0_30000 | velocity fast slope | 0.8458 | 0.8458 | +0.0e+00 | 0.01 | within |
| K5_A0_30000 | velocity ID mean | 2.5119 | 2.5119 | +0.0e+00 | 0.01 | within |
| K5_A0_30000 | velocity ID slope | 0.9984 | 0.9984 | +0.0e+00 | 0.01 | within |
| K5_A0_30000 | r_ridge held-out R2 | 0.9956 | 0.9956 | +0.0e+00 | 0.01 | within |
| K5_A0_30000 | xy_mlp held-out R2 x | 0.9997 | 0.9997 | +0.0e+00 | 0.01 | within |
| K5_A0_30000 | xy_mlp held-out R2 y | 0.9998 | 0.9998 | +0.0e+00 | 0.01 | within |
| K5_A0_30000 | velocity slow mean | 0.5663 | 0.5663 | +0.0e+00 | - | info |
| K5_A0_30000 | xy_ridge held-out R2 x | 0.9212 | 0.9212 | +0.0e+00 | - | info |
| K5_A0_30000 | xy_ridge held-out R2 y | 0.9043 | 0.9043 | +0.0e+00 | - | info |
| K5_A0_30000 | r_cfridge, largest of the five groups (ID) | 1.0839 | 1.0839 | +0.0e+00 | - | info |
| K5_A0_61170 | velocity fast mean | 5.2180 | 5.2180 | +0.0e+00 | 0.01 | within |
| K5_A0_61170 | velocity fast slope | 0.9342 | 0.9342 | +0.0e+00 | 0.01 | within |
| K5_A0_61170 | velocity ID mean | 2.4907 | 2.4907 | +0.0e+00 | 0.01 | within |
| K5_A0_61170 | velocity ID slope | 0.9907 | 0.9907 | +0.0e+00 | 0.01 | within |
| K5_A0_61170 | r_ridge held-out R2 | 0.9959 | 0.9959 | +0.0e+00 | 0.01 | within |
| K5_A0_61170 | xy_mlp held-out R2 x | 0.9998 | 0.9998 | +0.0e+00 | 0.01 | within |
| K5_A0_61170 | xy_mlp held-out R2 y | 0.9998 | 0.9998 | +0.0e+00 | 0.01 | within |
| K5_A0_61170 | velocity slow mean | 0.5117 | 0.5117 | +0.0e+00 | - | info |
| K5_A0_61170 | xy_ridge held-out R2 x | 0.9181 | 0.9181 | +0.0e+00 | - | info |
| K5_A0_61170 | xy_ridge held-out R2 y | 0.8881 | 0.8881 | +0.0e+00 | - | info |
| K5_A0_61170 | r_cfridge, largest of the five groups (ID) | 1.0840 | 1.0840 | +0.0e+00 | - | info |
| K5_A1_30000 | velocity fast mean | 5.2384 | 5.2384 | +0.0e+00 | 0.01 | within |
| K5_A1_30000 | velocity fast slope | 0.8872 | 0.8872 | +0.0e+00 | 0.01 | within |
| K5_A1_30000 | velocity ID mean | 2.4870 | 2.4870 | +0.0e+00 | 0.01 | within |
| K5_A1_30000 | velocity ID slope | 1.0032 | 1.0032 | +0.0e+00 | 0.01 | within |
| K5_A1_30000 | r_ridge held-out R2 | 0.9970 | 0.9970 | +0.0e+00 | 0.01 | within |
| K5_A1_30000 | xy_mlp held-out R2 x | 0.9998 | 0.9998 | +0.0e+00 | 0.01 | within |
| K5_A1_30000 | xy_mlp held-out R2 y | 0.9998 | 0.9998 | +0.0e+00 | 0.01 | within |
| K5_A1_30000 | velocity slow mean | 0.5802 | 0.5802 | +0.0e+00 | - | info |
| K5_A1_30000 | xy_ridge held-out R2 x | 0.9381 | 0.9381 | +0.0e+00 | - | info |
| K5_A1_30000 | xy_ridge held-out R2 y | 0.9075 | 0.9075 | +0.0e+00 | - | info |
| K5_A1_30000 | r_cfridge, largest of the five groups (ID) | 1.0845 | 1.0845 | +0.0e+00 | - | info |
| K5_A1_61170 | velocity fast mean | 5.1642 | 5.1642 | +0.0e+00 | 0.01 | within |
| K5_A1_61170 | velocity fast slope | 0.8367 | 0.8367 | +0.0e+00 | 0.01 | within |
| K5_A1_61170 | velocity ID mean | 2.4971 | 2.4971 | +0.0e+00 | 0.01 | within |
| K5_A1_61170 | velocity ID slope | 0.9913 | 0.9913 | +0.0e+00 | 0.01 | within |
| K5_A1_61170 | r_ridge held-out R2 | 0.9971 | 0.9971 | +0.0e+00 | 0.01 | within |
| K5_A1_61170 | xy_mlp held-out R2 x | 0.9997 | 0.9997 | +0.0e+00 | 0.01 | within |
| K5_A1_61170 | xy_mlp held-out R2 y | 0.9998 | 0.9998 | +0.0e+00 | 0.01 | within |
| K5_A1_61170 | velocity slow mean | 0.5116 | 0.5116 | +0.0e+00 | - | info |
| K5_A1_61170 | xy_ridge held-out R2 x | 0.9238 | 0.9238 | +0.0e+00 | - | info |
| K5_A1_61170 | xy_ridge held-out R2 y | 0.8869 | 0.8869 | +0.0e+00 | - | info |
| K5_A1_61170 | r_cfridge, largest of the five groups (ID) | 1.0843 | 1.0843 | +0.0e+00 | - | info |
| K5_B0_30000 | velocity fast mean | 5.2190 | 5.2190 | +0.0e+00 | 0.01 | within |
| K5_B0_30000 | velocity fast slope | 0.9511 | 0.9511 | +0.0e+00 | 0.01 | within |
| K5_B0_30000 | velocity ID mean | 2.4985 | 2.4985 | +0.0e+00 | 0.01 | within |
| K5_B0_30000 | velocity ID slope | 0.9972 | 0.9972 | +0.0e+00 | 0.01 | within |
| K5_B0_30000 | r_ridge held-out R2 | 0.9981 | 0.9981 | +0.0e+00 | 0.01 | within |
| K5_B0_30000 | xy_mlp held-out R2 x | 0.9998 | 0.9998 | +0.0e+00 | 0.01 | within |
| K5_B0_30000 | xy_mlp held-out R2 y | 0.9998 | 0.9998 | +0.0e+00 | 0.01 | within |
| K5_B0_30000 | velocity slow mean | 0.5532 | 0.5532 | +0.0e+00 | - | info |
| K5_B0_30000 | xy_ridge held-out R2 x | 0.9642 | 0.9642 | +0.0e+00 | - | info |
| K5_B0_30000 | xy_ridge held-out R2 y | 0.9470 | 0.9470 | +0.0e+00 | - | info |
| K5_B0_30000 | r_cfridge, largest of the five groups (ID) | 1.0842 | 1.0842 | +0.0e+00 | - | info |
| K5_B0_61170 | velocity fast mean | 5.1963 | 5.1963 | +0.0e+00 | 0.01 | within |
| K5_B0_61170 | velocity fast slope | 0.9514 | 0.9514 | +0.0e+00 | 0.01 | within |
| K5_B0_61170 | velocity ID mean | 2.4887 | 2.4887 | +0.0e+00 | 0.01 | within |
| K5_B0_61170 | velocity ID slope | 0.9976 | 0.9976 | +0.0e+00 | 0.01 | within |
| K5_B0_61170 | r_ridge held-out R2 | 0.9980 | 0.9980 | +0.0e+00 | 0.01 | within |
| K5_B0_61170 | xy_mlp held-out R2 x | 0.9999 | 0.9999 | +0.0e+00 | 0.01 | within |
| K5_B0_61170 | xy_mlp held-out R2 y | 0.9999 | 0.9999 | +0.0e+00 | 0.01 | within |
| K5_B0_61170 | velocity slow mean | 0.5317 | 0.5317 | +0.0e+00 | - | info |
| K5_B0_61170 | xy_ridge held-out R2 x | 0.9377 | 0.9377 | +0.0e+00 | - | info |
| K5_B0_61170 | xy_ridge held-out R2 y | 0.8973 | 0.8973 | +0.0e+00 | - | info |
| K5_B0_61170 | r_cfridge, largest of the five groups (ID) | 1.0836 | 1.0836 | +0.0e+00 | - | info |
| K5_B1_30000 | velocity fast mean | 5.2225 | 5.2225 | +0.0e+00 | 0.01 | within |
| K5_B1_30000 | velocity fast slope | 0.9375 | 0.9375 | +0.0e+00 | 0.01 | within |
| K5_B1_30000 | velocity ID mean | 2.4939 | 2.4939 | +0.0e+00 | 0.01 | within |
| K5_B1_30000 | velocity ID slope | 0.9866 | 0.9866 | +0.0e+00 | 0.01 | within |
| K5_B1_30000 | r_ridge held-out R2 | 0.9978 | 0.9978 | +0.0e+00 | 0.01 | within |
| K5_B1_30000 | xy_mlp held-out R2 x | 0.9998 | 0.9998 | +0.0e+00 | 0.01 | within |
| K5_B1_30000 | xy_mlp held-out R2 y | 0.9998 | 0.9998 | +0.0e+00 | 0.01 | within |
| K5_B1_30000 | velocity slow mean | 0.4922 | 0.4922 | +0.0e+00 | - | info |
| K5_B1_30000 | xy_ridge held-out R2 x | 0.9687 | 0.9687 | +0.0e+00 | - | info |
| K5_B1_30000 | xy_ridge held-out R2 y | 0.9477 | 0.9477 | +0.0e+00 | - | info |
| K5_B1_30000 | r_cfridge, largest of the five groups (ID) | 1.0824 | 1.0824 | +0.0e+00 | - | info |
| K5_B1_61170 | velocity fast mean | 5.1585 | 5.1585 | +0.0e+00 | 0.01 | within |
| K5_B1_61170 | velocity fast slope | 0.9269 | 0.9269 | +0.0e+00 | 0.01 | within |
| K5_B1_61170 | velocity ID mean | 2.4799 | 2.4799 | +0.0e+00 | 0.01 | within |
| K5_B1_61170 | velocity ID slope | 0.9834 | 0.9834 | +0.0e+00 | 0.01 | within |
| K5_B1_61170 | r_ridge held-out R2 | 0.9977 | 0.9977 | +0.0e+00 | 0.01 | within |
| K5_B1_61170 | xy_mlp held-out R2 x | 0.9998 | 0.9998 | +0.0e+00 | 0.01 | within |
| K5_B1_61170 | xy_mlp held-out R2 y | 0.9998 | 0.9998 | +0.0e+00 | 0.01 | within |
| K5_B1_61170 | velocity slow mean | 0.5452 | 0.5452 | +0.0e+00 | - | info |
| K5_B1_61170 | xy_ridge held-out R2 x | 0.9203 | 0.9203 | +0.0e+00 | - | info |
| K5_B1_61170 | xy_ridge held-out R2 y | 0.8660 | 0.8660 | +0.0e+00 | - | info |
| K5_B1_61170 | r_cfridge, largest of the five groups (ID) | 1.0825 | 1.0825 | +0.0e+00 | - | info |
| K5_C0_30000 | velocity fast mean | 5.3156 | 5.3156 | +0.0e+00 | 0.01 | within |
| K5_C0_30000 | velocity fast slope | 1.0127 | 1.0127 | +0.0e+00 | 0.01 | within |
| K5_C0_30000 | velocity ID mean | 2.5000 | 2.5000 | +0.0e+00 | 0.01 | within |
| K5_C0_30000 | velocity ID slope | 1.0009 | 1.0009 | +0.0e+00 | 0.01 | within |
| K5_C0_30000 | r_ridge held-out R2 | 0.9938 | 0.9938 | +0.0e+00 | 0.01 | within |
| K5_C0_30000 | xy_mlp held-out R2 x | 0.9999 | 0.9999 | +0.0e+00 | 0.01 | within |
| K5_C0_30000 | xy_mlp held-out R2 y | 0.9999 | 0.9999 | +0.0e+00 | 0.01 | within |
| K5_C0_30000 | velocity slow mean | 0.5854 | 0.5854 | +0.0e+00 | - | info |
| K5_C0_30000 | xy_ridge held-out R2 x | 0.9756 | 0.9756 | +0.0e+00 | - | info |
| K5_C0_30000 | xy_ridge held-out R2 y | 0.9601 | 0.9601 | +0.0e+00 | - | info |
| K5_C0_30000 | r_cfridge, largest of the five groups (ID) | 1.0836 | 1.0836 | +0.0e+00 | - | info |
| K5_C0_61170 | velocity fast mean | 5.2563 | 5.2563 | +0.0e+00 | 0.01 | within |
| K5_C0_61170 | velocity fast slope | 1.0068 | 1.0068 | +0.0e+00 | 0.01 | within |
| K5_C0_61170 | velocity ID mean | 2.4822 | 2.4822 | +0.0e+00 | 0.01 | within |
| K5_C0_61170 | velocity ID slope | 0.9893 | 0.9893 | +0.0e+00 | 0.01 | within |
| K5_C0_61170 | r_ridge held-out R2 | 0.9949 | 0.9949 | +0.0e+00 | 0.01 | within |
| K5_C0_61170 | xy_mlp held-out R2 x | 0.9999 | 0.9999 | +0.0e+00 | 0.01 | within |
| K5_C0_61170 | xy_mlp held-out R2 y | 0.9998 | 0.9998 | +0.0e+00 | 0.01 | within |
| K5_C0_61170 | velocity slow mean | 0.5946 | 0.5946 | +0.0e+00 | - | info |
| K5_C0_61170 | xy_ridge held-out R2 x | 0.9759 | 0.9759 | +0.0e+00 | - | info |
| K5_C0_61170 | xy_ridge held-out R2 y | 0.9574 | 0.9574 | +0.0e+00 | - | info |
| K5_C0_61170 | r_cfridge, largest of the five groups (ID) | 1.0845 | 1.0845 | +0.0e+00 | - | info |

## 규칙 3: 실패의 자리 (step 61,170)

gate 를 넘지 못한 checkpoint 에서, q readout 이 G1 이나 S 를 넘지 못하면 'projector·q 쪽', q readout 은 넘는데 one step 이 gate 2 를 넘지 못하면 'predictor 쪽' 이다. 규칙 2 를 넘지 못한 checkpoint 는 읽지 않는다. CLS 의 G1, S 는 고정된 run1 encoder 의 값이다.

| run | 규칙 2 | gate (1, 2) | q G1 | q S | CLS G1 | CLS S | 자리 | q, CLS (30,000, 흐름) |
|---|---|---|---|---|---|---|---|---|
| K5 A_s0 | pass | pass, pass | pass | pass | pass | pass | gate 통과 | q pass/pass, CLS pass/pass |
| K5 B_s0 | pass | pass, pass | pass | pass | pass | pass | gate 통과 | q pass/pass, CLS pass/pass |
| K5 C_s0 | pass | pass, FAIL | pass | pass | pass | pass | predictor 쪽 | q pass/pass, CLS pass/pass |
| K5 A_s1 | pass | pass, pass | pass | pass | pass | pass | gate 통과 | q pass/pass, CLS pass/pass |
| K5 B_s1 | pass | pass, pass | pass | pass | pass | pass | gate 통과 | q pass/pass, CLS pass/pass |

## 규칙 1: gate, class, arm 의 결과 (LH-P 의 규칙)

| arm | seed 0 | seed 1 | arm 의 결과 |
|---|---|---|---|
| A | gate 통과, between | gate 통과, between | gate 통과, between |
| B | gate 통과, follows | gate 통과, follows | gate 통과, follows |
| C | gate FAIL, pulled | - | seed 0 만 읽음: 값만 |

## 가설 H-K5a

seed 0, step 61,170. 규칙 2 를 넘은 arm: A, B, C.

| 예측 | 채운 arm | 채움 | 반박 | 채운 arm | 채움 | 읽은 결과 |
|---|---|---|---|---|---|---|
| 둘 이상의 arm 이 gate 1 과 gate 2 를 모두 넘음 | A, B | 예 | 세 arm 모두 gate 2 를 넘지 못함 | C | 아니오 | 맞음 |

## 가설 H-K5b

fast one step 의 B − A, video 단위 paired bootstrap (10,000 번, seed 0, 95 %).

| seed | B − A | 95 % 구간 | video |
|---|---|---|---|
| 0 | 0.740 | [0.589, 0.893] | 176 |
| 1 | 1.053 | [0.886, 1.228] | 176 |

예측 (두 seed 모두 B − A 의 구간이 0 위): 예. 반박 (두 seed 모두 구간이 0 아래): 아니오. 읽은 결과: 맞음.

## 설정

- 규칙 2 의 한도: 실제 frame 값 넷, r_ridge 와 xy_mlp 의 held-out R2 는 0.01, feature array 는 float16 1 칸 (bit pattern), GPU 종류가 같음, full protocol.
- DINO-WM 의 실제 frame mask: `$DINO_WORK/results/phyworld/main/eval_step60000.npz`.
- K0 readout 의 json 에 있는 `stored_evaluation` 은 같은 arm 과 seed 의 LH-P 평가를 가리킨다 (k0_readout.py 의 기본 경로). 이 표의 규칙 2 는 K5 의 평가 file 을 저장값으로 쓴다.
