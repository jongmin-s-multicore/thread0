# K2: LeWM run1 의 encoder 로 시작한 LeHami

규칙은 `notes/lehami.md` 의 'K2' 절이다 (판정 규칙 1-3, 가설 H-K2a 와 H-K2b, 읽는 방식과 LeHami 가 덧붙인 읽기 둘). 값은 `chain_k2.sh` 가 낸 평가 file 과 K0 readout 이고 이 표는 `k2_report.py` 가 만든다. G1 은 fast 평균 ≥ 4.7 이고 fast slope ≥ 0.7, S 는 ID slope ≥ 0.8 (K0 의 문턱, 점 추정) 이다. 판정 checkpoint 는 step 61,170 이다.

## 장치

| run | 학습 GPU | 학습 host | 평가 GPU | K0 readout GPU (host) 61,170 | 시작 encoder (file sha256 앞 16 자, tensor 수) |
|---|---|---|---|---|---|
| K2 A_s0 | NVIDIA GeForce RTX 3090 Ti | ubuntu | NVIDIA GeForce RTX 3090 Ti | NVIDIA GeForce RTX 3090 Ti (ubuntu) | de96404d0f0642f3, 198 |
| K2 B_s0 | NVIDIA GeForce RTX 3060 | super | NVIDIA GeForce RTX 3090 | NVIDIA GeForce RTX 3090 (ubuntu) | de96404d0f0642f3, 198 |
| K2 C_s0 | NVIDIA GeForce RTX 3090 | ubuntu | NVIDIA GeForce RTX 3090 | NVIDIA GeForce RTX 3090 (ubuntu) | de96404d0f0642f3, 198 |
| K2 A_s1 | NVIDIA GeForce RTX 3090 | ubuntu | NVIDIA GeForce RTX 3090 | NVIDIA GeForce RTX 3090 (ubuntu) | de96404d0f0642f3, 198 |
| K2 B_s1 | NVIDIA GeForce RTX 3060 | super | NVIDIA GeForce RTX 3090 | NVIDIA GeForce RTX 3090 (ubuntu) | de96404d0f0642f3, 198 |

## K2 의 행 (LH-P 의 행과 나란히)

LH-P 의 행은 같은 arm 과 seed 의 `runs/lehami_phyworld/arm<A>_s<seed>/eval_step61170` 이다. 열의 뜻은 `report_lehami.py` 와 같다.

| run | fast real | slope | ID one step | slope | gate | ID | slow | fast | slope | class | ID k=10 | slow k=10 | fast k=10 | large r ret. one step | k=10 | small r ret. one step | k=10 | fast one step from p | k=10 from p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LH-P A_s0 | 3.17 | -0.16 | 2.92 | -0.05 | FAIL 12 | 2.92 | 2.69 | 2.74 | -0.06 | pulled | -2.01 | -4.47 | 1.32 | 1.01 | 0.81 | 0.99 | 0.80 | 3.66 | 3.08 |
| K2 A_s0 | 5.25 | 1.06 | 2.67 | 0.99 | pass | 2.67 | 0.61 | 5.97 | 0.97 | follows | 2.44 | 1.54 | 2.37 | 0.99 | 0.88 | 1.00 | 1.00 | 5.61 | 4.85 |
| LH-P B_s0 | 4.62 | 1.07 | 2.58 | 0.64 | FAIL 12 | 2.58 | 1.17 | 4.10 | 0.59 | between | 2.48 | 1.17 | 1.05 | 1.00 | 0.62 | 0.99 | 0.41 | 4.58 | 6.98 |
| K2 B_s0 | 5.31 | 1.01 | 2.59 | 1.06 | pass | 2.59 | 0.57 | 6.16 | 1.54 | follows | 2.19 | 0.08 | 5.49 | 0.99 | 0.54 | 0.99 | 0.60 | 5.60 | 4.93 |
| LH-P C_s0 | 4.90 | 1.42 | 3.29 | 0.61 | FAIL 2 | 3.29 | 0.64 | 3.18 | -0.12 | pulled | 2.59 | 2.34 | 2.06 | 0.78 | 0.47 | 0.64 | 0.67 | 2.16 | 1.72 |
| K2 C_s0 | 5.21 | 0.98 | 2.73 | 0.99 | FAIL 2 | 2.73 | -0.17 | 4.49 | 0.36 | between | 1.95 | 0.92 | 3.42 | 0.84 | 0.65 | 0.89 | 0.77 | 5.48 | 4.14 |
| LH-P A_s1 | 4.62 | 0.32 | 2.72 | 0.46 | FAIL 12 | 2.72 | 1.98 | 3.30 | 0.02 | pulled | -1.16 | -6.21 | -0.67 | 0.99 | 0.77 | 1.00 | 0.77 | 5.92 | 6.48 |
| K2 A_s1 | 5.20 | 0.94 | 2.48 | 1.00 | pass | 2.48 | 0.60 | 5.21 | 0.87 | follows | 2.65 | 1.00 | 4.91 | 0.99 | 0.89 | 1.02 | 0.79 | 5.83 | 5.35 |
| LH-P B_s1 | 4.26 | 0.53 | 0.36 | 0.06 | FAIL 12 | 0.36 | 0.55 | 1.67 | 0.72 | between | 4.00 | 0.56 | 8.54 | 0.99 | 0.21 | 0.98 | 0.31 | 4.87 | 4.16 |
| K2 B_s1 | 5.27 | 0.98 | 2.58 | 1.06 | pass | 2.58 | 0.58 | 6.12 | 1.52 | follows | 2.26 | 0.26 | 5.74 | 0.99 | 0.67 | 0.99 | 0.57 | 5.59 | 4.77 |

## 값: checkpoint × feature (K0 의 꼴)

x R2, y R2 는 ID fit video 의 held-out video 에서 잰 xy_mlp 의 R2, r R2 는 r_ridge 의 R2 이다. q 는 projector 출력 (96 차원), CLS 는 projector 앞의 encoder 출력 (192 차원) 이다. 속도는 실제 frame 의 cross-fit 읽기 (frame 4-12 의 평균) 이다. 이름의 `K2_<arm><seed>_<step>` 은 K0 readout 의 이름이다.

| checkpoint | feature | dim | x R2 | y R2 | r R2 | fast mean | fast slope | ID mean | ID slope | slow mean | G1 | S |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K2_A0_30000 | CLS | 192 | 1.000 | 1.000 | 1.000 | 5.317 | 1.071 | 2.493 | 0.988 | 0.570 | pass | pass |
| K2_A0_30000 | q | 96 | 1.000 | 1.000 | 0.997 | 5.263 | 0.990 | 2.496 | 0.998 | 0.694 | pass | pass |
| K2_A0_61170 | CLS | 192 | 1.000 | 1.000 | 1.000 | 5.265 | 0.992 | 2.503 | 0.991 | 0.630 | pass | pass |
| K2_A0_61170 | q | 96 | 1.000 | 1.000 | 0.997 | 5.253 | 1.056 | 2.485 | 0.995 | 0.595 | pass | pass |
| K2_A1_30000 | CLS | 192 | 1.000 | 1.000 | 1.000 | 5.297 | 1.060 | 2.478 | 0.990 | 0.576 | pass | pass |
| K2_A1_30000 | q | 96 | 1.000 | 1.000 | 0.994 | 5.285 | 0.982 | 2.500 | 0.999 | 0.680 | pass | pass |
| K2_A1_61170 | CLS | 192 | 1.000 | 1.000 | 1.000 | 5.328 | 1.089 | 2.503 | 1.001 | 0.616 | pass | pass |
| K2_A1_61170 | q | 96 | 1.000 | 1.000 | 0.996 | 5.200 | 0.940 | 2.482 | 0.998 | 0.631 | pass | pass |
| K2_B0_30000 | CLS | 192 | 1.000 | 1.000 | 1.000 | 5.279 | 1.031 | 2.492 | 0.997 | 0.630 | pass | pass |
| K2_B0_30000 | q | 96 | 1.000 | 1.000 | 0.998 | 5.241 | 0.987 | 2.495 | 1.004 | 0.526 | pass | pass |
| K2_B0_61170 | CLS | 192 | 1.000 | 1.000 | 1.000 | 5.262 | 1.010 | 2.496 | 1.002 | 0.572 | pass | pass |
| K2_B0_61170 | q | 96 | 1.000 | 1.000 | 0.997 | 5.306 | 1.010 | 2.500 | 1.002 | 0.584 | pass | pass |
| K2_B1_30000 | CLS | 192 | 1.000 | 1.000 | 1.000 | 5.265 | 1.036 | 2.511 | 1.002 | 0.721 | pass | pass |
| K2_B1_30000 | q | 96 | 1.000 | 1.000 | 0.998 | 5.255 | 0.947 | 2.516 | 1.005 | 0.608 | pass | pass |
| K2_B1_61170 | CLS | 192 | 1.000 | 1.000 | 1.000 | 5.248 | 0.997 | 2.497 | 0.998 | 0.637 | pass | pass |
| K2_B1_61170 | q | 96 | 1.000 | 1.000 | 0.997 | 5.267 | 0.977 | 2.507 | 1.002 | 0.611 | pass | pass |
| K2_C0_30000 | CLS | 192 | 1.000 | 1.000 | 1.000 | 5.273 | 0.975 | 2.485 | 0.993 | 0.503 | pass | pass |
| K2_C0_30000 | q | 96 | 1.000 | 1.000 | 0.995 | 5.282 | 1.021 | 2.513 | 1.002 | 0.557 | pass | pass |
| K2_C0_61170 | CLS | 192 | 1.000 | 1.000 | 1.000 | 5.286 | 1.079 | 2.488 | 0.993 | 0.478 | pass | pass |
| K2_C0_61170 | q | 96 | 1.000 | 1.000 | 0.995 | 5.211 | 0.976 | 2.491 | 0.984 | 0.504 | pass | pass |

## 규칙 3: 다시 읽은 q 와 K2 평가 file 의 저장값 (K0 의 규칙 1)

| checkpoint | rule 1 | feature array: largest difference (float16 steps) | entries beyond one step | fit array vs emb_fit: largest difference | xy_cf array: largest difference | GPU (K0 / stored) | weights | note |
|---|---|---|---|---|---|---|---|---|
| K2_A0_30000 | pass | 0.0 | 0 of 3244032 | 0.0e+00 | 0.0e+00 | NVIDIA GeForce RTX 3090 Ti / NVIDIA GeForce RTX 3090 Ti | same sha256 |  |
| K2_A0_61170 | pass | 0.0 | 0 of 3244032 | 0.0e+00 | 0.0e+00 | NVIDIA GeForce RTX 3090 Ti / NVIDIA GeForce RTX 3090 Ti | same sha256 |  |
| K2_A1_30000 | pass | 0.0 | 0 of 3244032 | 0.0e+00 | 0.0e+00 | NVIDIA GeForce RTX 3090 / NVIDIA GeForce RTX 3090 | same sha256 |  |
| K2_A1_61170 | pass | 0.0 | 0 of 3244032 | 0.0e+00 | 0.0e+00 | NVIDIA GeForce RTX 3090 / NVIDIA GeForce RTX 3090 | same sha256 |  |
| K2_B0_30000 | pass | 0.0 | 0 of 3244032 | 0.0e+00 | 0.0e+00 | NVIDIA GeForce RTX 3090 / NVIDIA GeForce RTX 3090 | same sha256 |  |
| K2_B0_61170 | pass | 0.0 | 0 of 3244032 | 0.0e+00 | 0.0e+00 | NVIDIA GeForce RTX 3090 / NVIDIA GeForce RTX 3090 | same sha256 |  |
| K2_B1_30000 | pass | 0.0 | 0 of 3244032 | 0.0e+00 | 0.0e+00 | NVIDIA GeForce RTX 3090 / NVIDIA GeForce RTX 3090 | same sha256 |  |
| K2_B1_61170 | pass | 0.0 | 0 of 3244032 | 0.0e+00 | 0.0e+00 | NVIDIA GeForce RTX 3090 / NVIDIA GeForce RTX 3090 | same sha256 |  |
| K2_C0_30000 | pass | 0.0 | 0 of 3244032 | 0.0e+00 | 0.0e+00 | NVIDIA GeForce RTX 3090 / NVIDIA GeForce RTX 3090 | same sha256 |  |
| K2_C0_61170 | pass | 0.0 | 0 of 3244032 | 0.0e+00 | 0.0e+00 | NVIDIA GeForce RTX 3090 / NVIDIA GeForce RTX 3090 | same sha256 |  |

Values: K0 minus stored. Limit 0.01 for the 'rule' items, none for the 'info' items.

| checkpoint | item | K0 | stored | difference | limit | status |
|---|---|---|---|---|---|---|
| K2_A0_30000 | velocity fast mean | 5.2631 | 5.2631 | +0.0e+00 | 0.01 | within |
| K2_A0_30000 | velocity fast slope | 0.9899 | 0.9899 | +0.0e+00 | 0.01 | within |
| K2_A0_30000 | velocity ID mean | 2.4956 | 2.4956 | +0.0e+00 | 0.01 | within |
| K2_A0_30000 | velocity ID slope | 0.9977 | 0.9977 | +0.0e+00 | 0.01 | within |
| K2_A0_30000 | r_ridge held-out R2 | 0.9965 | 0.9965 | +0.0e+00 | 0.01 | within |
| K2_A0_30000 | xy_mlp held-out R2 x | 0.9995 | 0.9995 | +0.0e+00 | 0.01 | within |
| K2_A0_30000 | xy_mlp held-out R2 y | 0.9996 | 0.9996 | +0.0e+00 | 0.01 | within |
| K2_A0_30000 | velocity slow mean | 0.6943 | 0.6943 | +0.0e+00 | - | info |
| K2_A0_30000 | xy_ridge held-out R2 x | 0.9361 | 0.9361 | +0.0e+00 | - | info |
| K2_A0_30000 | xy_ridge held-out R2 y | 0.9193 | 0.9193 | +0.0e+00 | - | info |
| K2_A0_30000 | r_cfridge, largest of the five groups (ID) | 1.0791 | 1.0791 | +0.0e+00 | - | info |
| K2_A0_61170 | velocity fast mean | 5.2528 | 5.2528 | +0.0e+00 | 0.01 | within |
| K2_A0_61170 | velocity fast slope | 1.0560 | 1.0560 | +0.0e+00 | 0.01 | within |
| K2_A0_61170 | velocity ID mean | 2.4853 | 2.4853 | +0.0e+00 | 0.01 | within |
| K2_A0_61170 | velocity ID slope | 0.9945 | 0.9945 | +0.0e+00 | 0.01 | within |
| K2_A0_61170 | r_ridge held-out R2 | 0.9970 | 0.9970 | +0.0e+00 | 0.01 | within |
| K2_A0_61170 | xy_mlp held-out R2 x | 0.9997 | 0.9997 | +0.0e+00 | 0.01 | within |
| K2_A0_61170 | xy_mlp held-out R2 y | 0.9998 | 0.9998 | +0.0e+00 | 0.01 | within |
| K2_A0_61170 | velocity slow mean | 0.5955 | 0.5955 | +0.0e+00 | - | info |
| K2_A0_61170 | xy_ridge held-out R2 x | 0.9211 | 0.9211 | +0.0e+00 | - | info |
| K2_A0_61170 | xy_ridge held-out R2 y | 0.8932 | 0.8932 | +0.0e+00 | - | info |
| K2_A0_61170 | r_cfridge, largest of the five groups (ID) | 1.0768 | 1.0768 | +0.0e+00 | - | info |
| K2_A1_30000 | velocity fast mean | 5.2851 | 5.2851 | +0.0e+00 | 0.01 | within |
| K2_A1_30000 | velocity fast slope | 0.9819 | 0.9819 | +0.0e+00 | 0.01 | within |
| K2_A1_30000 | velocity ID mean | 2.5004 | 2.5004 | +0.0e+00 | 0.01 | within |
| K2_A1_30000 | velocity ID slope | 0.9986 | 0.9986 | +0.0e+00 | 0.01 | within |
| K2_A1_30000 | r_ridge held-out R2 | 0.9940 | 0.9940 | +0.0e+00 | 0.01 | within |
| K2_A1_30000 | xy_mlp held-out R2 x | 0.9995 | 0.9995 | +0.0e+00 | 0.01 | within |
| K2_A1_30000 | xy_mlp held-out R2 y | 0.9997 | 0.9997 | +0.0e+00 | 0.01 | within |
| K2_A1_30000 | velocity slow mean | 0.6798 | 0.6798 | +0.0e+00 | - | info |
| K2_A1_30000 | xy_ridge held-out R2 x | 0.9272 | 0.9272 | +0.0e+00 | - | info |
| K2_A1_30000 | xy_ridge held-out R2 y | 0.9012 | 0.9012 | +0.0e+00 | - | info |
| K2_A1_30000 | r_cfridge, largest of the five groups (ID) | 1.0720 | 1.0720 | +0.0e+00 | - | info |
| K2_A1_61170 | velocity fast mean | 5.2002 | 5.2002 | +0.0e+00 | 0.01 | within |
| K2_A1_61170 | velocity fast slope | 0.9402 | 0.9402 | +0.0e+00 | 0.01 | within |
| K2_A1_61170 | velocity ID mean | 2.4825 | 2.4825 | +0.0e+00 | 0.01 | within |
| K2_A1_61170 | velocity ID slope | 0.9982 | 0.9982 | +0.0e+00 | 0.01 | within |
| K2_A1_61170 | r_ridge held-out R2 | 0.9957 | 0.9957 | +0.0e+00 | 0.01 | within |
| K2_A1_61170 | xy_mlp held-out R2 x | 0.9997 | 0.9997 | +0.0e+00 | 0.01 | within |
| K2_A1_61170 | xy_mlp held-out R2 y | 0.9998 | 0.9998 | +0.0e+00 | 0.01 | within |
| K2_A1_61170 | velocity slow mean | 0.6311 | 0.6311 | +0.0e+00 | - | info |
| K2_A1_61170 | xy_ridge held-out R2 x | 0.8837 | 0.8837 | +0.0e+00 | - | info |
| K2_A1_61170 | xy_ridge held-out R2 y | 0.8140 | 0.8140 | +0.0e+00 | - | info |
| K2_A1_61170 | r_cfridge, largest of the five groups (ID) | 1.0753 | 1.0753 | +0.0e+00 | - | info |
| K2_B0_30000 | velocity fast mean | 5.2413 | 5.2413 | +0.0e+00 | 0.01 | within |
| K2_B0_30000 | velocity fast slope | 0.9868 | 0.9868 | +0.0e+00 | 0.01 | within |
| K2_B0_30000 | velocity ID mean | 2.4954 | 2.4954 | +0.0e+00 | 0.01 | within |
| K2_B0_30000 | velocity ID slope | 1.0039 | 1.0039 | +0.0e+00 | 0.01 | within |
| K2_B0_30000 | r_ridge held-out R2 | 0.9979 | 0.9979 | +0.0e+00 | 0.01 | within |
| K2_B0_30000 | xy_mlp held-out R2 x | 0.9999 | 0.9999 | +0.0e+00 | 0.01 | within |
| K2_B0_30000 | xy_mlp held-out R2 y | 0.9998 | 0.9998 | +0.0e+00 | 0.01 | within |
| K2_B0_30000 | velocity slow mean | 0.5263 | 0.5263 | +0.0e+00 | - | info |
| K2_B0_30000 | xy_ridge held-out R2 x | 0.9746 | 0.9746 | +0.0e+00 | - | info |
| K2_B0_30000 | xy_ridge held-out R2 y | 0.9596 | 0.9596 | +0.0e+00 | - | info |
| K2_B0_30000 | r_cfridge, largest of the five groups (ID) | 1.0819 | 1.0819 | +0.0e+00 | - | info |
| K2_B0_61170 | velocity fast mean | 5.3060 | 5.3060 | +0.0e+00 | 0.01 | within |
| K2_B0_61170 | velocity fast slope | 1.0099 | 1.0099 | +0.0e+00 | 0.01 | within |
| K2_B0_61170 | velocity ID mean | 2.5004 | 2.5004 | +0.0e+00 | 0.01 | within |
| K2_B0_61170 | velocity ID slope | 1.0024 | 1.0024 | +0.0e+00 | 0.01 | within |
| K2_B0_61170 | r_ridge held-out R2 | 0.9968 | 0.9968 | +0.0e+00 | 0.01 | within |
| K2_B0_61170 | xy_mlp held-out R2 x | 0.9999 | 0.9999 | +0.0e+00 | 0.01 | within |
| K2_B0_61170 | xy_mlp held-out R2 y | 0.9999 | 0.9999 | +0.0e+00 | 0.01 | within |
| K2_B0_61170 | velocity slow mean | 0.5841 | 0.5841 | +0.0e+00 | - | info |
| K2_B0_61170 | xy_ridge held-out R2 x | 0.9044 | 0.9044 | +0.0e+00 | - | info |
| K2_B0_61170 | xy_ridge held-out R2 y | 0.8546 | 0.8546 | +0.0e+00 | - | info |
| K2_B0_61170 | r_cfridge, largest of the five groups (ID) | 1.0868 | 1.0868 | +0.0e+00 | - | info |
| K2_B1_30000 | velocity fast mean | 5.2547 | 5.2547 | +0.0e+00 | 0.01 | within |
| K2_B1_30000 | velocity fast slope | 0.9468 | 0.9468 | +0.0e+00 | 0.01 | within |
| K2_B1_30000 | velocity ID mean | 2.5163 | 2.5163 | +0.0e+00 | 0.01 | within |
| K2_B1_30000 | velocity ID slope | 1.0052 | 1.0052 | +0.0e+00 | 0.01 | within |
| K2_B1_30000 | r_ridge held-out R2 | 0.9981 | 0.9981 | +0.0e+00 | 0.01 | within |
| K2_B1_30000 | xy_mlp held-out R2 x | 0.9999 | 0.9999 | +0.0e+00 | 0.01 | within |
| K2_B1_30000 | xy_mlp held-out R2 y | 0.9998 | 0.9998 | +0.0e+00 | 0.01 | within |
| K2_B1_30000 | velocity slow mean | 0.6080 | 0.6080 | +0.0e+00 | - | info |
| K2_B1_30000 | xy_ridge held-out R2 x | 0.9583 | 0.9583 | +0.0e+00 | - | info |
| K2_B1_30000 | xy_ridge held-out R2 y | 0.9333 | 0.9333 | +0.0e+00 | - | info |
| K2_B1_30000 | r_cfridge, largest of the five groups (ID) | 1.0864 | 1.0864 | +0.0e+00 | - | info |
| K2_B1_61170 | velocity fast mean | 5.2669 | 5.2669 | +0.0e+00 | 0.01 | within |
| K2_B1_61170 | velocity fast slope | 0.9770 | 0.9770 | +0.0e+00 | 0.01 | within |
| K2_B1_61170 | velocity ID mean | 2.5074 | 2.5074 | +0.0e+00 | 0.01 | within |
| K2_B1_61170 | velocity ID slope | 1.0020 | 1.0020 | +0.0e+00 | 0.01 | within |
| K2_B1_61170 | r_ridge held-out R2 | 0.9969 | 0.9969 | +0.0e+00 | 0.01 | within |
| K2_B1_61170 | xy_mlp held-out R2 x | 0.9999 | 0.9999 | +0.0e+00 | 0.01 | within |
| K2_B1_61170 | xy_mlp held-out R2 y | 0.9999 | 0.9999 | +0.0e+00 | 0.01 | within |
| K2_B1_61170 | velocity slow mean | 0.6113 | 0.6113 | +0.0e+00 | - | info |
| K2_B1_61170 | xy_ridge held-out R2 x | 0.8551 | 0.8551 | +0.0e+00 | - | info |
| K2_B1_61170 | xy_ridge held-out R2 y | 0.7616 | 0.7616 | +0.0e+00 | - | info |
| K2_B1_61170 | r_cfridge, largest of the five groups (ID) | 1.0896 | 1.0896 | +0.0e+00 | - | info |
| K2_C0_30000 | velocity fast mean | 5.2816 | 5.2816 | +0.0e+00 | 0.01 | within |
| K2_C0_30000 | velocity fast slope | 1.0206 | 1.0206 | +0.0e+00 | 0.01 | within |
| K2_C0_30000 | velocity ID mean | 2.5128 | 2.5128 | +0.0e+00 | 0.01 | within |
| K2_C0_30000 | velocity ID slope | 1.0024 | 1.0024 | +0.0e+00 | 0.01 | within |
| K2_C0_30000 | r_ridge held-out R2 | 0.9949 | 0.9949 | +0.0e+00 | 0.01 | within |
| K2_C0_30000 | xy_mlp held-out R2 x | 0.9999 | 0.9999 | +0.0e+00 | 0.01 | within |
| K2_C0_30000 | xy_mlp held-out R2 y | 0.9998 | 0.9998 | +0.0e+00 | 0.01 | within |
| K2_C0_30000 | velocity slow mean | 0.5573 | 0.5573 | +0.0e+00 | - | info |
| K2_C0_30000 | xy_ridge held-out R2 x | 0.9826 | 0.9826 | +0.0e+00 | - | info |
| K2_C0_30000 | xy_ridge held-out R2 y | 0.9750 | 0.9750 | +0.0e+00 | - | info |
| K2_C0_30000 | r_cfridge, largest of the five groups (ID) | 1.0869 | 1.0869 | +0.0e+00 | - | info |
| K2_C0_61170 | velocity fast mean | 5.2105 | 5.2105 | +0.0e+00 | 0.01 | within |
| K2_C0_61170 | velocity fast slope | 0.9764 | 0.9764 | +0.0e+00 | 0.01 | within |
| K2_C0_61170 | velocity ID mean | 2.4911 | 2.4911 | +0.0e+00 | 0.01 | within |
| K2_C0_61170 | velocity ID slope | 0.9839 | 0.9839 | +0.0e+00 | 0.01 | within |
| K2_C0_61170 | r_ridge held-out R2 | 0.9953 | 0.9953 | +0.0e+00 | 0.01 | within |
| K2_C0_61170 | xy_mlp held-out R2 x | 0.9999 | 0.9999 | +0.0e+00 | 0.01 | within |
| K2_C0_61170 | xy_mlp held-out R2 y | 0.9999 | 0.9999 | +0.0e+00 | 0.01 | within |
| K2_C0_61170 | velocity slow mean | 0.5040 | 0.5040 | +0.0e+00 | - | info |
| K2_C0_61170 | xy_ridge held-out R2 x | 0.9808 | 0.9808 | +0.0e+00 | - | info |
| K2_C0_61170 | xy_ridge held-out R2 y | 0.9711 | 0.9711 | +0.0e+00 | - | info |
| K2_C0_61170 | r_cfridge, largest of the five groups (ID) | 1.0871 | 1.0871 | +0.0e+00 | - | info |

## 규칙 2: encoder 의 지움

step 61,170 의 CLS 가 G1 과 S 를 모두 넘으면 '지우지 않음', 하나라도 넘지 못하면 '지움' 이고 넘지 못한 항목을 적는다. 규칙 3 을 넘지 못한 checkpoint 는 읽지 않는다. step 30,000 의 값은 흐름으로만 적는다. arm 의 결론으로 적으려면 두 seed 가 같아야 한다.

| run | 규칙 3 | CLS G1 | CLS S | CLS x R2 | 읽기 (61,170) | CLS G1, S, x R2 (30,000, 흐름) |
|---|---|---|---|---|---|---|
| K2 A_s0 | pass | pass | pass | 1.000 | 지우지 않음 | pass, pass, 1.000 |
| K2 B_s0 | pass | pass | pass | 1.000 | 지우지 않음 | pass, pass, 1.000 |
| K2 C_s0 | pass | pass | pass | 1.000 | 지우지 않음 | pass, pass, 1.000 |
| K2 A_s1 | pass | pass | pass | 1.000 | 지우지 않음 | pass, pass, 1.000 |
| K2 B_s1 | pass | pass | pass | 1.000 | 지우지 않음 | pass, pass, 1.000 |

## gate, class, arm 의 결과 (LH-P 의 규칙)

| arm | seed 0 | seed 1 | arm 의 결과 |
|---|---|---|---|
| A | gate 통과, follows | gate 통과, follows | gate 통과, follows |
| B | gate 통과, follows | gate 통과, follows | gate 통과, follows |
| C | gate FAIL, between | - | seed 0 만 읽음: 값만 |

## 가설 H-K2a, H-K2b

seed 0 의 세 checkpoint (step 61,170) 로 읽는다. 예측 조건을 채우면 맞음, 반박 조건을 채우면 반박, 그 밖은 가르지 못함이다. '둘 이상의 arm' 은 규칙 3 을 넘은 checkpoint 가운데 조건을 채운 것이 둘 이상일 때, '세 arm 모두' 는 셋이 모두 규칙 3 을 넘고 모두 조건을 채울 때 채운 것이다. 규칙 3 을 넘지 못한 checkpoint 가 들어간 조건은 채우지 못한 것으로 센다.

| arm (seed 0) | 규칙 3 | CLS x R2 | CLS S |
|---|---|---|---|
| A | pass | 1.000 | pass |
| B | pass | 1.000 | pass |
| C | pass | 1.000 | pass |

규칙 3 을 넘은 arm: A, B, C.

| 가설 | 예측 | 채운 arm | 예측을 채움 | 반박 | 채운 arm | 반박을 채움 | 읽은 결과 |
|---|---|---|---|---|---|---|---|
| H-K2a | 세 arm 모두 CLS 의 S 가 넘지 못함 | - | 아니오 | 둘 이상의 arm 에서 CLS 의 S 가 넘음 | A, B, C | 예 | 반박 |
| H-K2b | 둘 이상의 arm 이 CLS 의 x R2 ≥ 0.95 이고 S 를 넘음 | A, B, C | 예 | 세 arm 모두 CLS 의 x R2 가 0.9 아래 | - | 아니오 | 맞음 |

## 설정

- 규칙 3 의 한도: 실제 frame 값 넷, r_ridge 와 xy_mlp 의 held-out R2 는 0.01, feature array 는 float16 1 칸 (bit pattern), GPU 종류가 같음, full protocol.
- DINO-WM 의 실제 frame mask: `$DINO_WORK/results/phyworld/main/eval_step60000.npz`.
- K0 readout 의 json 에 있는 `stored_evaluation` 은 같은 arm 과 seed 의 LH-P 평가를 가리킨다 (k0_readout.py 의 기본 경로). 이 표의 규칙 3 은 K2 의 평가 file 을 저장값으로 쓴다.
