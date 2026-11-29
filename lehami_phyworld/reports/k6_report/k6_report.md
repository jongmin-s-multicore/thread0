# K6: DINO-WM 의 encoder (고정 DINOv2) 위의 LeHami predictor

규칙은 `notes/lehami.md` 의 'K6' 절이다 (gate, class, arm 판정은 LH-P 그대로, 가설 H-K6a 와 H-K6b). 이 표는 `k6_report.py` 가 만든다. 판정 checkpoint 는 step 61,170 이다. 입력은 고정 DINOv2 의 CLS 와 patch token 평균 (저장된 feature) 이다.

## 행

열의 뜻은 `report_lehami.py` 와 같다.

| run | fast real | slope | ID one step | slope | gate | ID | slow | fast | slope | class | ID k=10 | slow k=10 | fast k=10 | large r ret. one step | k=10 | small r ret. one step | k=10 | fast one step from p | k=10 from p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DINO-WM (rollout from frame 2) | 5.25 | 1.00 | 2.49 | 1.00 | pass | 2.49 | 0.88 | 4.00 | -0.06 | pulled | 2.44 | 1.16 | 3.82 | 1.00 | 0.83 | 1.08 | 0.94 | - | - |
| frozen DINOv2 CLS + LeWM s0 (stored rollout: k = 10 is frame 12) | 5.25 | 1.01 | 2.94 | 0.72 | FAIL 2 | 2.94 | -0.31 | 1.93 | -1.51 | pulled | 2.67 | 1.62 | 3.60 | 0.67 | 0.49 | 0.79 | 0.69 | - | - |
| frozen DINOv2 CLS + LeWM s1 (stored rollout: k = 10 is frame 12) | 5.25 | 1.01 | 2.42 | 0.83 | pass | 2.42 | -0.70 | 1.68 | -1.36 | pulled | 2.02 | 0.69 | 3.08 | 0.67 | 0.48 | 0.78 | 0.69 | - | - |
| frozen DINOv2 CLS + LeWM s2 (stored rollout: k = 10 is frame 12) | 5.25 | 1.01 | 2.64 | 0.77 | FAIL 2 | 2.64 | -0.92 | 1.67 | -1.49 | pulled | 2.33 | 1.18 | 3.29 | 0.69 | 0.49 | 0.77 | 0.63 | - | - |
| K6 CLS-A_s0 | 5.20 | 0.97 | 2.38 | 0.80 | FAIL 2 | 2.38 | 0.92 | 3.57 | -0.12 | pulled | 2.82 | 0.95 | 3.76 | 0.99 | 0.97 | 1.00 | 0.91 | 5.52 | 5.45 |
| K6 CLS-A_s1 | 5.27 | 1.02 | 2.40 | 0.79 | FAIL 2 | 2.40 | 0.90 | 3.50 | -0.17 | pulled | 2.79 | 0.87 | 3.54 | 0.99 | 0.97 | 1.00 | 0.91 | 5.49 | 5.32 |
| K6 CLS-B_s0 | 5.23 | 0.99 | 2.47 | 0.81 | pass | 2.47 | 0.67 | 4.49 | 0.77 | between | 2.49 | 0.49 | 4.29 | 1.00 | 0.92 | 1.00 | 0.95 | 5.46 | 5.09 |
| K6 CLS-B_s1 | 5.24 | 1.00 | 2.43 | 0.81 | pass | 2.43 | 0.66 | 4.44 | 0.77 | between | 2.51 | 0.40 | 4.43 | 1.00 | 0.97 | 1.00 | 0.96 | 5.41 | 5.28 |
| K6 mean-A_s0 | 5.25 | 1.00 | 2.44 | 0.88 | pass | 2.44 | 0.83 | 3.38 | -0.55 | pulled | 2.67 | 0.88 | 3.38 | 1.00 | 0.99 | 1.00 | 0.92 | 5.48 | 4.84 |
| K6 mean-A_s1 | 5.20 | 0.99 | 2.39 | 0.86 | pass | 2.39 | 0.82 | 3.46 | -0.44 | pulled | 2.68 | 0.84 | 3.34 | 1.00 | 0.97 | 1.00 | 0.91 | 5.43 | 4.86 |
| K6 mean-B_s0 | 5.20 | 0.99 | 2.48 | 0.86 | pass | 2.48 | 0.60 | 4.69 | 0.80 | between | 2.41 | 0.33 | 3.80 | 1.00 | 1.00 | 1.00 | 1.00 | 5.46 | 4.80 |
| K6 mean-B_s1 | 5.23 | 1.01 | 2.46 | 0.85 | pass | 2.46 | 0.60 | 4.61 | 0.82 | between | 2.43 | 0.34 | 3.46 | 1.00 | 0.99 | 1.00 | 0.96 | 5.35 | 4.58 |

## arm 의 결과 (두 seed 가 같을 때만)

| arm | seed 0 | seed 1 | arm 의 결과 |
|---|---|---|---|
| CLS-A | gate FAIL, pulled | gate FAIL, pulled | gate 실패, pulled |
| CLS-B | gate 통과, between | gate 통과, between | gate 통과, between |
| mean-A | gate 통과, pulled | gate 통과, pulled | gate 통과, pulled |
| mean-B | gate 통과, between | gate 통과, between | gate 통과, between |

## 재현 (step 61,170) 과 가설에서 세는 run

재현을 넘지 못한 run-seed 는 H-K6a, H-K6b 에서 gate 를 넘은 것으로도 넘지 못한 것으로도 세지 않는다 (덧붙임의 '재현').
세지 않은 run: 없음.

## 가설 H-K6a

| 예측 | 채운 arm | 채움 | 반박 | 채운 arm | 채움 | 읽은 결과 |
|---|---|---|---|---|---|---|
| 넷 가운데 하나 이상이 두 seed 모두 gate 를 넘음 | CLS-B, mean-A, mean-B | 예 | 넷 모두 '넘지 못함' (세는 seed 가운데 gate 를 넘지 못한 것이 있음) | CLS-A | 아니오 | 맞음 |

여덟 run 이 모두 평가되고 재현을 넘음: 예 (값만). 어느 쪽에도 들지 않은 arm: 없음.

## 가설 H-K6b

gate 를 두 seed 모두 넘은 B arm: CLS-B, mean-B. class: CLS-B between, between; mean-B between, between.

예측 (gate 를 넘은 B arm 이 모두 두 seed 에서 follows): 아니오. 반박 (gate 를 넘은 B arm 이 모두 두 seed 에서 pulled): 아니오. 읽은 결과: 가르지 못함.

## 규칙 2: 다시 읽은 q 와 K6 평가 file (K5 와 같은 꼴, 가설에는 쓰지 않음)

| checkpoint | rule 1 | feature array: largest difference (float16 steps) | entries beyond one step | fit array vs emb_fit: largest difference | xy_cf array: largest difference | GPU (K0 / stored) | weights | note |
|---|---|---|---|---|---|---|---|---|
| K6_clsA0_61170 | pass | 0.0 | 0 of 3244032 | 0.0e+00 | 0.0e+00 | NVIDIA GeForce RTX 3090 / NVIDIA GeForce RTX 3090 | same sha256 |  |
| K6_clsA0_30000 | pass | 0.0 | 0 of 3244032 | 0.0e+00 | 0.0e+00 | NVIDIA GeForce RTX 3090 / NVIDIA GeForce RTX 3090 | same sha256 |  |
| K6_clsA1_61170 | pass | 0.0 | 0 of 3244032 | 0.0e+00 | 0.0e+00 | NVIDIA GeForce RTX 3090 Ti / NVIDIA GeForce RTX 3090 Ti | same sha256 |  |
| K6_clsA1_30000 | pass | 0.0 | 0 of 3244032 | 0.0e+00 | 0.0e+00 | NVIDIA GeForce RTX 3090 Ti / NVIDIA GeForce RTX 3090 Ti | same sha256 |  |
| K6_clsB0_61170 | pass | 0.0 | 0 of 3244032 | 0.0e+00 | 0.0e+00 | NVIDIA GeForce RTX 3090 / NVIDIA GeForce RTX 3090 | same sha256 |  |
| K6_clsB0_30000 | pass | 0.0 | 0 of 3244032 | 0.0e+00 | 0.0e+00 | NVIDIA GeForce RTX 3090 / NVIDIA GeForce RTX 3090 | same sha256 |  |
| K6_clsB1_61170 | pass | 0.0 | 0 of 3244032 | 0.0e+00 | 0.0e+00 | NVIDIA GeForce RTX 3090 / NVIDIA GeForce RTX 3090 | same sha256 |  |
| K6_clsB1_30000 | pass | 0.0 | 0 of 3244032 | 0.0e+00 | 0.0e+00 | NVIDIA GeForce RTX 3090 / NVIDIA GeForce RTX 3090 | same sha256 |  |
| K6_meanA0_61170 | pass | 0.0 | 0 of 3244032 | 0.0e+00 | 0.0e+00 | NVIDIA GeForce RTX 3090 Ti / NVIDIA GeForce RTX 3090 Ti | same sha256 |  |
| K6_meanA0_30000 | pass | 0.0 | 0 of 3244032 | 0.0e+00 | 0.0e+00 | NVIDIA GeForce RTX 3090 Ti / NVIDIA GeForce RTX 3090 Ti | same sha256 |  |
| K6_meanA1_61170 | pass | 0.0 | 0 of 3244032 | 0.0e+00 | 0.0e+00 | NVIDIA GeForce RTX 3090 Ti / NVIDIA GeForce RTX 3090 Ti | same sha256 |  |
| K6_meanA1_30000 | pass | 0.0 | 0 of 3244032 | 0.0e+00 | 0.0e+00 | NVIDIA GeForce RTX 3090 Ti / NVIDIA GeForce RTX 3090 Ti | same sha256 |  |
| K6_meanB0_61170 | pass | 0.0 | 0 of 3244032 | 0.0e+00 | 0.0e+00 | NVIDIA GeForce RTX 3090 / NVIDIA GeForce RTX 3090 | same sha256 |  |
| K6_meanB0_30000 | pass | 0.0 | 0 of 3244032 | 0.0e+00 | 0.0e+00 | NVIDIA GeForce RTX 3090 / NVIDIA GeForce RTX 3090 | same sha256 |  |
| K6_meanB1_61170 | pass | 0.0 | 0 of 3244032 | 0.0e+00 | 0.0e+00 | NVIDIA GeForce RTX 3090 / NVIDIA GeForce RTX 3090 | same sha256 |  |
| K6_meanB1_30000 | pass | 0.0 | 0 of 3244032 | 0.0e+00 | 0.0e+00 | NVIDIA GeForce RTX 3090 / NVIDIA GeForce RTX 3090 | same sha256 |  |

Values: K0 minus stored. Limit 0.01 for the 'rule' items, none for the 'info' items.

| checkpoint | item | K0 | stored | difference | limit | status |
|---|---|---|---|---|---|---|
| K6_clsA0_61170 | velocity fast mean | 5.2020 | 5.2020 | +0.0e+00 | 0.01 | within |
| K6_clsA0_61170 | velocity fast slope | 0.9670 | 0.9670 | +0.0e+00 | 0.01 | within |
| K6_clsA0_61170 | velocity ID mean | 2.4844 | 2.4844 | +0.0e+00 | 0.01 | within |
| K6_clsA0_61170 | velocity ID slope | 1.0013 | 1.0013 | +0.0e+00 | 0.01 | within |
| K6_clsA0_61170 | r_ridge held-out R2 | 0.9977 | 0.9977 | +0.0e+00 | 0.01 | within |
| K6_clsA0_61170 | xy_mlp held-out R2 x | 0.9992 | 0.9992 | +0.0e+00 | 0.01 | within |
| K6_clsA0_61170 | xy_mlp held-out R2 y | 0.9994 | 0.9994 | +0.0e+00 | 0.01 | within |
| K6_clsA0_61170 | velocity slow mean | 0.4317 | 0.4317 | +0.0e+00 | - | info |
| K6_clsA0_61170 | xy_ridge held-out R2 x | 0.9796 | 0.9796 | +0.0e+00 | - | info |
| K6_clsA0_61170 | xy_ridge held-out R2 y | 0.9697 | 0.9697 | +0.0e+00 | - | info |
| K6_clsA0_61170 | r_cfridge, largest of the five groups (ID) | 1.0816 | 1.0816 | +0.0e+00 | - | info |
| K6_clsA0_30000 | velocity fast mean | 5.2581 | 5.2581 | +0.0e+00 | 0.01 | within |
| K6_clsA0_30000 | velocity fast slope | 1.0079 | 1.0079 | +0.0e+00 | 0.01 | within |
| K6_clsA0_30000 | velocity ID mean | 2.5081 | 2.5081 | +0.0e+00 | 0.01 | within |
| K6_clsA0_30000 | velocity ID slope | 0.9999 | 0.9999 | +0.0e+00 | 0.01 | within |
| K6_clsA0_30000 | r_ridge held-out R2 | 0.9977 | 0.9977 | +0.0e+00 | 0.01 | within |
| K6_clsA0_30000 | xy_mlp held-out R2 x | 0.9992 | 0.9992 | +0.0e+00 | 0.01 | within |
| K6_clsA0_30000 | xy_mlp held-out R2 y | 0.9993 | 0.9993 | +0.0e+00 | 0.01 | within |
| K6_clsA0_30000 | velocity slow mean | 0.4479 | 0.4479 | +0.0e+00 | - | info |
| K6_clsA0_30000 | xy_ridge held-out R2 x | 0.9891 | 0.9891 | +0.0e+00 | - | info |
| K6_clsA0_30000 | xy_ridge held-out R2 y | 0.9866 | 0.9866 | +0.0e+00 | - | info |
| K6_clsA0_30000 | r_cfridge, largest of the five groups (ID) | 1.0816 | 1.0816 | +0.0e+00 | - | info |
| K6_clsA1_61170 | velocity fast mean | 5.2655 | 5.2655 | +0.0e+00 | 0.01 | within |
| K6_clsA1_61170 | velocity fast slope | 1.0244 | 1.0244 | +0.0e+00 | 0.01 | within |
| K6_clsA1_61170 | velocity ID mean | 2.4911 | 2.4911 | +0.0e+00 | 0.01 | within |
| K6_clsA1_61170 | velocity ID slope | 1.0038 | 1.0038 | +0.0e+00 | 0.01 | within |
| K6_clsA1_61170 | r_ridge held-out R2 | 0.9977 | 0.9977 | +0.0e+00 | 0.01 | within |
| K6_clsA1_61170 | xy_mlp held-out R2 x | 0.9993 | 0.9993 | +0.0e+00 | 0.01 | within |
| K6_clsA1_61170 | xy_mlp held-out R2 y | 0.9993 | 0.9993 | +0.0e+00 | 0.01 | within |
| K6_clsA1_61170 | velocity slow mean | 0.3955 | 0.3955 | +0.0e+00 | - | info |
| K6_clsA1_61170 | xy_ridge held-out R2 x | 0.9805 | 0.9805 | +0.0e+00 | - | info |
| K6_clsA1_61170 | xy_ridge held-out R2 y | 0.9720 | 0.9720 | +0.0e+00 | - | info |
| K6_clsA1_61170 | r_cfridge, largest of the five groups (ID) | 1.0813 | 1.0813 | +0.0e+00 | - | info |
| K6_clsA1_30000 | velocity fast mean | 5.2368 | 5.2368 | +0.0e+00 | 0.01 | within |
| K6_clsA1_30000 | velocity fast slope | 1.0130 | 1.0130 | +0.0e+00 | 0.01 | within |
| K6_clsA1_30000 | velocity ID mean | 2.4942 | 2.4942 | +0.0e+00 | 0.01 | within |
| K6_clsA1_30000 | velocity ID slope | 1.0005 | 1.0005 | +0.0e+00 | 0.01 | within |
| K6_clsA1_30000 | r_ridge held-out R2 | 0.9977 | 0.9977 | +0.0e+00 | 0.01 | within |
| K6_clsA1_30000 | xy_mlp held-out R2 x | 0.9992 | 0.9992 | +0.0e+00 | 0.01 | within |
| K6_clsA1_30000 | xy_mlp held-out R2 y | 0.9993 | 0.9993 | +0.0e+00 | 0.01 | within |
| K6_clsA1_30000 | velocity slow mean | 0.4177 | 0.4177 | +0.0e+00 | - | info |
| K6_clsA1_30000 | xy_ridge held-out R2 x | 0.9887 | 0.9887 | +0.0e+00 | - | info |
| K6_clsA1_30000 | xy_ridge held-out R2 y | 0.9864 | 0.9864 | +0.0e+00 | - | info |
| K6_clsA1_30000 | r_cfridge, largest of the five groups (ID) | 1.0813 | 1.0813 | +0.0e+00 | - | info |
| K6_clsB0_61170 | velocity fast mean | 5.2264 | 5.2264 | +0.0e+00 | 0.01 | within |
| K6_clsB0_61170 | velocity fast slope | 0.9925 | 0.9925 | +0.0e+00 | 0.01 | within |
| K6_clsB0_61170 | velocity ID mean | 2.4962 | 2.4962 | +0.0e+00 | 0.01 | within |
| K6_clsB0_61170 | velocity ID slope | 1.0003 | 1.0003 | +0.0e+00 | 0.01 | within |
| K6_clsB0_61170 | r_ridge held-out R2 | 0.9979 | 0.9979 | +0.0e+00 | 0.01 | within |
| K6_clsB0_61170 | xy_mlp held-out R2 x | 0.9993 | 0.9993 | +0.0e+00 | 0.01 | within |
| K6_clsB0_61170 | xy_mlp held-out R2 y | 0.9994 | 0.9994 | +0.0e+00 | 0.01 | within |
| K6_clsB0_61170 | velocity slow mean | 0.4237 | 0.4237 | +0.0e+00 | - | info |
| K6_clsB0_61170 | xy_ridge held-out R2 x | 0.9920 | 0.9920 | +0.0e+00 | - | info |
| K6_clsB0_61170 | xy_ridge held-out R2 y | 0.9908 | 0.9908 | +0.0e+00 | - | info |
| K6_clsB0_61170 | r_cfridge, largest of the five groups (ID) | 1.0801 | 1.0801 | +0.0e+00 | - | info |
| K6_clsB0_30000 | velocity fast mean | 5.2110 | 5.2110 | +0.0e+00 | 0.01 | within |
| K6_clsB0_30000 | velocity fast slope | 0.9692 | 0.9692 | +0.0e+00 | 0.01 | within |
| K6_clsB0_30000 | velocity ID mean | 2.5060 | 2.5060 | +0.0e+00 | 0.01 | within |
| K6_clsB0_30000 | velocity ID slope | 1.0061 | 1.0061 | +0.0e+00 | 0.01 | within |
| K6_clsB0_30000 | r_ridge held-out R2 | 0.9979 | 0.9979 | +0.0e+00 | 0.01 | within |
| K6_clsB0_30000 | xy_mlp held-out R2 x | 0.9992 | 0.9992 | +0.0e+00 | 0.01 | within |
| K6_clsB0_30000 | xy_mlp held-out R2 y | 0.9994 | 0.9994 | +0.0e+00 | 0.01 | within |
| K6_clsB0_30000 | velocity slow mean | 0.4275 | 0.4275 | +0.0e+00 | - | info |
| K6_clsB0_30000 | xy_ridge held-out R2 x | 0.9958 | 0.9958 | +0.0e+00 | - | info |
| K6_clsB0_30000 | xy_ridge held-out R2 y | 0.9966 | 0.9966 | +0.0e+00 | - | info |
| K6_clsB0_30000 | r_cfridge, largest of the five groups (ID) | 1.0802 | 1.0802 | +0.0e+00 | - | info |
| K6_clsB1_61170 | velocity fast mean | 5.2403 | 5.2403 | +0.0e+00 | 0.01 | within |
| K6_clsB1_61170 | velocity fast slope | 0.9999 | 0.9999 | +0.0e+00 | 0.01 | within |
| K6_clsB1_61170 | velocity ID mean | 2.4958 | 2.4958 | +0.0e+00 | 0.01 | within |
| K6_clsB1_61170 | velocity ID slope | 1.0043 | 1.0043 | +0.0e+00 | 0.01 | within |
| K6_clsB1_61170 | r_ridge held-out R2 | 0.9977 | 0.9977 | +0.0e+00 | 0.01 | within |
| K6_clsB1_61170 | xy_mlp held-out R2 x | 0.9993 | 0.9993 | +0.0e+00 | 0.01 | within |
| K6_clsB1_61170 | xy_mlp held-out R2 y | 0.9994 | 0.9994 | +0.0e+00 | 0.01 | within |
| K6_clsB1_61170 | velocity slow mean | 0.4226 | 0.4226 | +0.0e+00 | - | info |
| K6_clsB1_61170 | xy_ridge held-out R2 x | 0.9928 | 0.9928 | +0.0e+00 | - | info |
| K6_clsB1_61170 | xy_ridge held-out R2 y | 0.9909 | 0.9909 | +0.0e+00 | - | info |
| K6_clsB1_61170 | r_cfridge, largest of the five groups (ID) | 1.0802 | 1.0802 | +0.0e+00 | - | info |
| K6_clsB1_30000 | velocity fast mean | 5.1889 | 5.1889 | +0.0e+00 | 0.01 | within |
| K6_clsB1_30000 | velocity fast slope | 0.9697 | 0.9697 | +0.0e+00 | 0.01 | within |
| K6_clsB1_30000 | velocity ID mean | 2.4902 | 2.4902 | +0.0e+00 | 0.01 | within |
| K6_clsB1_30000 | velocity ID slope | 0.9996 | 0.9996 | +0.0e+00 | 0.01 | within |
| K6_clsB1_30000 | r_ridge held-out R2 | 0.9978 | 0.9978 | +0.0e+00 | 0.01 | within |
| K6_clsB1_30000 | xy_mlp held-out R2 x | 0.9992 | 0.9992 | +0.0e+00 | 0.01 | within |
| K6_clsB1_30000 | xy_mlp held-out R2 y | 0.9994 | 0.9994 | +0.0e+00 | 0.01 | within |
| K6_clsB1_30000 | velocity slow mean | 0.4303 | 0.4303 | +0.0e+00 | - | info |
| K6_clsB1_30000 | xy_ridge held-out R2 x | 0.9953 | 0.9953 | +0.0e+00 | - | info |
| K6_clsB1_30000 | xy_ridge held-out R2 y | 0.9958 | 0.9958 | +0.0e+00 | - | info |
| K6_clsB1_30000 | r_cfridge, largest of the five groups (ID) | 1.0804 | 1.0804 | +0.0e+00 | - | info |
| K6_meanA0_61170 | velocity fast mean | 5.2457 | 5.2457 | +0.0e+00 | 0.01 | within |
| K6_meanA0_61170 | velocity fast slope | 0.9962 | 0.9962 | +0.0e+00 | 0.01 | within |
| K6_meanA0_61170 | velocity ID mean | 2.5183 | 2.5183 | +0.0e+00 | 0.01 | within |
| K6_meanA0_61170 | velocity ID slope | 1.0058 | 1.0058 | +0.0e+00 | 0.01 | within |
| K6_meanA0_61170 | r_ridge held-out R2 | 0.9972 | 0.9972 | +0.0e+00 | 0.01 | within |
| K6_meanA0_61170 | xy_mlp held-out R2 x | 0.9995 | 0.9995 | +0.0e+00 | 0.01 | within |
| K6_meanA0_61170 | xy_mlp held-out R2 y | 0.9995 | 0.9995 | +0.0e+00 | 0.01 | within |
| K6_meanA0_61170 | velocity slow mean | 0.4285 | 0.4285 | +0.0e+00 | - | info |
| K6_meanA0_61170 | xy_ridge held-out R2 x | 0.9842 | 0.9842 | +0.0e+00 | - | info |
| K6_meanA0_61170 | xy_ridge held-out R2 y | 0.9756 | 0.9756 | +0.0e+00 | - | info |
| K6_meanA0_61170 | r_cfridge, largest of the five groups (ID) | 1.0810 | 1.0810 | +0.0e+00 | - | info |
| K6_meanA0_30000 | velocity fast mean | 5.2252 | 5.2252 | +0.0e+00 | 0.01 | within |
| K6_meanA0_30000 | velocity fast slope | 0.9865 | 0.9865 | +0.0e+00 | 0.01 | within |
| K6_meanA0_30000 | velocity ID mean | 2.5013 | 2.5013 | +0.0e+00 | 0.01 | within |
| K6_meanA0_30000 | velocity ID slope | 1.0032 | 1.0032 | +0.0e+00 | 0.01 | within |
| K6_meanA0_30000 | r_ridge held-out R2 | 0.9970 | 0.9970 | +0.0e+00 | 0.01 | within |
| K6_meanA0_30000 | xy_mlp held-out R2 x | 0.9994 | 0.9994 | +0.0e+00 | 0.01 | within |
| K6_meanA0_30000 | xy_mlp held-out R2 y | 0.9995 | 0.9995 | +0.0e+00 | 0.01 | within |
| K6_meanA0_30000 | velocity slow mean | 0.4186 | 0.4186 | +0.0e+00 | - | info |
| K6_meanA0_30000 | xy_ridge held-out R2 x | 0.9886 | 0.9886 | +0.0e+00 | - | info |
| K6_meanA0_30000 | xy_ridge held-out R2 y | 0.9816 | 0.9816 | +0.0e+00 | - | info |
| K6_meanA0_30000 | r_cfridge, largest of the five groups (ID) | 1.0813 | 1.0813 | +0.0e+00 | - | info |
| K6_meanA1_61170 | velocity fast mean | 5.2044 | 5.2044 | +0.0e+00 | 0.01 | within |
| K6_meanA1_61170 | velocity fast slope | 0.9921 | 0.9921 | +0.0e+00 | 0.01 | within |
| K6_meanA1_61170 | velocity ID mean | 2.4862 | 2.4862 | +0.0e+00 | 0.01 | within |
| K6_meanA1_61170 | velocity ID slope | 0.9912 | 0.9912 | +0.0e+00 | 0.01 | within |
| K6_meanA1_61170 | r_ridge held-out R2 | 0.9973 | 0.9973 | +0.0e+00 | 0.01 | within |
| K6_meanA1_61170 | xy_mlp held-out R2 x | 0.9995 | 0.9995 | +0.0e+00 | 0.01 | within |
| K6_meanA1_61170 | xy_mlp held-out R2 y | 0.9995 | 0.9995 | +0.0e+00 | 0.01 | within |
| K6_meanA1_61170 | velocity slow mean | 0.4226 | 0.4226 | +0.0e+00 | - | info |
| K6_meanA1_61170 | xy_ridge held-out R2 x | 0.9846 | 0.9846 | +0.0e+00 | - | info |
| K6_meanA1_61170 | xy_ridge held-out R2 y | 0.9739 | 0.9739 | +0.0e+00 | - | info |
| K6_meanA1_61170 | r_cfridge, largest of the five groups (ID) | 1.0810 | 1.0810 | +0.0e+00 | - | info |
| K6_meanA1_30000 | velocity fast mean | 5.2189 | 5.2189 | +0.0e+00 | 0.01 | within |
| K6_meanA1_30000 | velocity fast slope | 1.0190 | 1.0190 | +0.0e+00 | 0.01 | within |
| K6_meanA1_30000 | velocity ID mean | 2.4908 | 2.4908 | +0.0e+00 | 0.01 | within |
| K6_meanA1_30000 | velocity ID slope | 0.9930 | 0.9930 | +0.0e+00 | 0.01 | within |
| K6_meanA1_30000 | r_ridge held-out R2 | 0.9971 | 0.9971 | +0.0e+00 | 0.01 | within |
| K6_meanA1_30000 | xy_mlp held-out R2 x | 0.9994 | 0.9994 | +0.0e+00 | 0.01 | within |
| K6_meanA1_30000 | xy_mlp held-out R2 y | 0.9995 | 0.9995 | +0.0e+00 | 0.01 | within |
| K6_meanA1_30000 | velocity slow mean | 0.4133 | 0.4133 | +0.0e+00 | - | info |
| K6_meanA1_30000 | xy_ridge held-out R2 x | 0.9896 | 0.9896 | +0.0e+00 | - | info |
| K6_meanA1_30000 | xy_ridge held-out R2 y | 0.9841 | 0.9841 | +0.0e+00 | - | info |
| K6_meanA1_30000 | r_cfridge, largest of the five groups (ID) | 1.0811 | 1.0811 | +0.0e+00 | - | info |
| K6_meanB0_61170 | velocity fast mean | 5.1956 | 5.1956 | +0.0e+00 | 0.01 | within |
| K6_meanB0_61170 | velocity fast slope | 0.9880 | 0.9880 | +0.0e+00 | 0.01 | within |
| K6_meanB0_61170 | velocity ID mean | 2.4721 | 2.4721 | +0.0e+00 | 0.01 | within |
| K6_meanB0_61170 | velocity ID slope | 0.9879 | 0.9879 | +0.0e+00 | 0.01 | within |
| K6_meanB0_61170 | r_ridge held-out R2 | 0.9977 | 0.9977 | +0.0e+00 | 0.01 | within |
| K6_meanB0_61170 | xy_mlp held-out R2 x | 0.9995 | 0.9995 | +0.0e+00 | 0.01 | within |
| K6_meanB0_61170 | xy_mlp held-out R2 y | 0.9996 | 0.9996 | +0.0e+00 | 0.01 | within |
| K6_meanB0_61170 | velocity slow mean | 0.4113 | 0.4113 | +0.0e+00 | - | info |
| K6_meanB0_61170 | xy_ridge held-out R2 x | 0.9889 | 0.9889 | +0.0e+00 | - | info |
| K6_meanB0_61170 | xy_ridge held-out R2 y | 0.9844 | 0.9844 | +0.0e+00 | - | info |
| K6_meanB0_61170 | r_cfridge, largest of the five groups (ID) | 1.0804 | 1.0804 | +0.0e+00 | - | info |
| K6_meanB0_30000 | velocity fast mean | 5.2359 | 5.2359 | +0.0e+00 | 0.01 | within |
| K6_meanB0_30000 | velocity fast slope | 1.0259 | 1.0259 | +0.0e+00 | 0.01 | within |
| K6_meanB0_30000 | velocity ID mean | 2.4796 | 2.4796 | +0.0e+00 | 0.01 | within |
| K6_meanB0_30000 | velocity ID slope | 0.9924 | 0.9924 | +0.0e+00 | 0.01 | within |
| K6_meanB0_30000 | r_ridge held-out R2 | 0.9976 | 0.9976 | +0.0e+00 | 0.01 | within |
| K6_meanB0_30000 | xy_mlp held-out R2 x | 0.9994 | 0.9994 | +0.0e+00 | 0.01 | within |
| K6_meanB0_30000 | xy_mlp held-out R2 y | 0.9995 | 0.9995 | +0.0e+00 | 0.01 | within |
| K6_meanB0_30000 | velocity slow mean | 0.4261 | 0.4261 | +0.0e+00 | - | info |
| K6_meanB0_30000 | xy_ridge held-out R2 x | 0.9964 | 0.9964 | +0.0e+00 | - | info |
| K6_meanB0_30000 | xy_ridge held-out R2 y | 0.9955 | 0.9955 | +0.0e+00 | - | info |
| K6_meanB0_30000 | r_cfridge, largest of the five groups (ID) | 1.0806 | 1.0806 | +0.0e+00 | - | info |
| K6_meanB1_61170 | velocity fast mean | 5.2341 | 5.2341 | +0.0e+00 | 0.01 | within |
| K6_meanB1_61170 | velocity fast slope | 1.0124 | 1.0124 | +0.0e+00 | 0.01 | within |
| K6_meanB1_61170 | velocity ID mean | 2.4962 | 2.4962 | +0.0e+00 | 0.01 | within |
| K6_meanB1_61170 | velocity ID slope | 0.9955 | 0.9955 | +0.0e+00 | 0.01 | within |
| K6_meanB1_61170 | r_ridge held-out R2 | 0.9977 | 0.9977 | +0.0e+00 | 0.01 | within |
| K6_meanB1_61170 | xy_mlp held-out R2 x | 0.9995 | 0.9995 | +0.0e+00 | 0.01 | within |
| K6_meanB1_61170 | xy_mlp held-out R2 y | 0.9995 | 0.9995 | +0.0e+00 | 0.01 | within |
| K6_meanB1_61170 | velocity slow mean | 0.4328 | 0.4328 | +0.0e+00 | - | info |
| K6_meanB1_61170 | xy_ridge held-out R2 x | 0.9937 | 0.9937 | +0.0e+00 | - | info |
| K6_meanB1_61170 | xy_ridge held-out R2 y | 0.9891 | 0.9891 | +0.0e+00 | - | info |
| K6_meanB1_61170 | r_cfridge, largest of the five groups (ID) | 1.0801 | 1.0801 | +0.0e+00 | - | info |
| K6_meanB1_30000 | velocity fast mean | 5.2365 | 5.2365 | +0.0e+00 | 0.01 | within |
| K6_meanB1_30000 | velocity fast slope | 1.0214 | 1.0214 | +0.0e+00 | 0.01 | within |
| K6_meanB1_30000 | velocity ID mean | 2.4856 | 2.4856 | +0.0e+00 | 0.01 | within |
| K6_meanB1_30000 | velocity ID slope | 0.9932 | 0.9932 | +0.0e+00 | 0.01 | within |
| K6_meanB1_30000 | r_ridge held-out R2 | 0.9977 | 0.9977 | +0.0e+00 | 0.01 | within |
| K6_meanB1_30000 | xy_mlp held-out R2 x | 0.9994 | 0.9994 | +0.0e+00 | 0.01 | within |
| K6_meanB1_30000 | xy_mlp held-out R2 y | 0.9995 | 0.9995 | +0.0e+00 | 0.01 | within |
| K6_meanB1_30000 | velocity slow mean | 0.4057 | 0.4057 | +0.0e+00 | - | info |
| K6_meanB1_30000 | xy_ridge held-out R2 x | 0.9963 | 0.9963 | +0.0e+00 | - | info |
| K6_meanB1_30000 | xy_ridge held-out R2 y | 0.9945 | 0.9945 | +0.0e+00 | - | info |
| K6_meanB1_30000 | r_cfridge, largest of the five groups (ID) | 1.0803 | 1.0803 | +0.0e+00 | - | info |

## 서술: 실제 frame 의 readout (K0 의 꼴, 판정과 무관)

G1 은 fast 평균 ≥ 4.7 이고 fast slope ≥ 0.7, S 는 ID slope ≥ 0.8 이다. input 은 projector 가 읽는 표준화한 DINOv2 feature (384), q 는 projector 출력 (96) 이다.

| 행 | feature | fast 평균 | fast slope | ID slope | G1 | S |
|---|---|---|---|---|---|---|
| input cls | input | 5.248 | 1.009 | 1.000 | pass | pass |
| input patchmean | input | 5.263 | 1.007 | 1.004 | pass | pass |
| CLS-A_s0 | proj | 5.202 | 0.967 | 1.001 | pass | pass |
| CLS-A_s0 | input | 5.248 | 1.009 | 1.000 | pass | pass |
| CLS-A_s1 | proj | 5.266 | 1.024 | 1.004 | pass | pass |
| CLS-A_s1 | input | 5.248 | 1.009 | 1.000 | pass | pass |
| CLS-B_s0 | proj | 5.226 | 0.993 | 1.000 | pass | pass |
| CLS-B_s0 | input | 5.248 | 1.009 | 1.000 | pass | pass |
| CLS-B_s1 | proj | 5.240 | 1.000 | 1.004 | pass | pass |
| CLS-B_s1 | input | 5.248 | 1.009 | 1.000 | pass | pass |
| mean-A_s0 | proj | 5.246 | 0.996 | 1.006 | pass | pass |
| mean-A_s0 | input | 5.263 | 1.007 | 1.004 | pass | pass |
| mean-A_s1 | proj | 5.204 | 0.992 | 0.991 | pass | pass |
| mean-A_s1 | input | 5.263 | 1.007 | 1.004 | pass | pass |
| mean-B_s0 | proj | 5.196 | 0.988 | 0.988 | pass | pass |
| mean-B_s0 | input | 5.263 | 1.007 | 1.004 | pass | pass |
| mean-B_s1 | proj | 5.234 | 1.012 | 0.996 | pass | pass |
| mean-B_s1 | input | 5.263 | 1.007 | 1.004 | pass | pass |
