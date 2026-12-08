# K6 projector arms (두 seed, step 61,170)

V-ref: 통과. N_ref 0.08, τ 0.30.

| run | S | ID 평균 | ID 기울기 | class | fast 평균 | fast 기울기 | slow | small | large | ID 값 있는 video | fast 값 있는 video | d (X − REF) [95 %] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| REF_s0 | 통과 | 2.48 | 0.86 | between | 4.69 | 0.80 | 0.60 | 0.45 | 1.79 | 176/176 | 176/176 | - |
| REF_s1 | 통과 | 2.46 | 0.85 | between | 4.61 | 0.82 | 0.60 | 0.44 | 1.79 | 176/176 | 176/176 | - |
| NP_s0 | 실패 | 1.65 | 0.42 | between | 2.76 | 0.44 | 0.47 | 0.45 | 1.77 | 176/176 | 176/176 | -1.94 [-2.00, -1.87] (176 video) |
| NP_s1 | 실패 | 1.69 | 0.48 | between | 2.87 | 0.45 | 0.41 | 0.46 | 1.76 | 176/176 | 176/176 | -1.74 [-1.81, -1.67] (176 video) |
| NS_s0 | 실패 | 0.85 | 0.15 | pulled | 0.75 | -0.13 | 0.36 | 0.44 | 1.77 | 176/176 | 176/176 | -3.95 [-4.04, -3.85] (176 video) |
| NS_s1 | 실패 | 0.79 | 0.14 | pulled | 0.75 | -0.09 | 0.33 | 0.47 | 1.77 | 176/176 | 176/176 | -3.87 [-3.95, -3.78] (176 video) |
| RP_s0 | 실패 | 1.34 | 0.36 | pulled | 1.87 | -0.02 | 0.08 | 0.45 | 1.79 | 176/176 | 176/176 | -2.82 [-2.91, -2.74] (176 video) |
| RP_s1 | 실패 | 1.26 | 0.26 | pulled | 1.97 | 0.15 | 0.46 | 0.45 | 1.77 | 176/176 | 176/176 | -2.64 [-2.71, -2.57] (176 video) |
| LP_s0 | 실패 | 2.14 | 0.70 | between | 3.79 | 0.56 | 0.38 | 0.45 | 1.78 | 176/176 | 176/176 | -0.90 [-0.92, -0.87] (176 video) |
| LP_s1 | 실패 | 2.18 | 0.71 | between | 3.86 | 0.66 | 0.56 | 0.46 | 1.78 | 176/176 | 176/176 | -0.75 [-0.77, -0.73] (176 video) |

## arm 의 상태

| arm | 상태 |
|---|---|
| NP | 나빠진다 |
| NS | 나빠진다 |
| RP | 나빠진다 |
| LP | 나빠진다 |

## 판정

| 가설 | 판정 | 덧붙임 |
|---|---|---|
| H-proj | 참 |  |
| H-sig | 참 |  |
| H-lin-proj | 거짓 |  |
| H-learn | 가르지 못함 | RP 의 결과에 SIGReg 의 몫이 섞인다 |

## 확인 (서술)

- V-repro seed 0: fast 차 0.00, ID 차 0.00, 0.02 안
- V-repro seed 1: fast 차 0.00, ID 차 0.00, 0.02 안
- V-frozen (RP): seed 0 True, seed 1 True
- GPU: kp_REF_s0 학습 NVIDIA GeForce RTX 3090, 평가 NVIDIA GeForce RTX 3090; kp_REF_s1 학습 NVIDIA GeForce RTX 3090, 평가 NVIDIA GeForce RTX 3090; kp_NP_s0 학습 NVIDIA GeForce RTX 3090, 평가 NVIDIA GeForce RTX 3090; kp_NP_s1 학습 NVIDIA GeForce RTX 3090, 평가 NVIDIA GeForce RTX 3090; kp_NS_s0 학습 NVIDIA GeForce RTX 3090, 평가 NVIDIA GeForce RTX 3090; kp_NS_s1 학습 NVIDIA GeForce RTX 3090, 평가 NVIDIA GeForce RTX 3090; kp_RP_s0 학습 NVIDIA GeForce RTX 3090, 평가 NVIDIA GeForce RTX 3090; kp_RP_s1 학습 NVIDIA GeForce RTX 3090, 평가 NVIDIA GeForce RTX 3090; kp_LP_s0 학습 NVIDIA GeForce RTX 3090, 평가 NVIDIA GeForce RTX 3090; kp_LP_s1 학습 NVIDIA GeForce RTX 3090, 평가 NVIDIA GeForce RTX 3090

## Part 0 (저장된 K6, 서술)

| run | s_p (fast) | R_q ID v_x | R_q fast v_x |
|---|---|---|---|
| mean-A_s0 | -0.78 | 0.23 | -52.10 |
| mean-A_s1 | -0.70 | 0.24 | -52.51 |
| mean-B_s0 | -0.53 | 0.24 | -57.71 |
| mean-B_s1 | -0.30 | 0.22 | -55.32 |

H-lin: 거짓
