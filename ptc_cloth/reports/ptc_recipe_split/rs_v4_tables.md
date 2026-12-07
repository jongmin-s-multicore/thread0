# PT-C recipe split: three seeds, seed 2 evaluated on GPU 1 (v4)

## 판정

- H-loss (0.10x u_edge): 거짓, 길 14.2 (세 seed); 읽은 seed [0, 1, 2]; teacher forcing 이 더 적게 당긴다; D {0: -0.2972, 1: -0.1731, 2: -0.1772}, 문턱 0.1603
- H-loss (4.2x u_rel) 서술: 거짓, 길 14.2 (세 seed); 읽은 seed [0, 1, 2]; D {0: -0.07239, 1: -0.1638, 2: -0.1054}, 문턱 0.15
- H-p (0.10x u_edge): 참 (seed 하나 (예비)), 길 11절 (seed 하나, 예비); 읽은 seed [1]; D {1: 0.2034}, 문턱 0.15; 읽지 않은 seed: seed 0 (R-TF-q 의 file 없음 (끝나지 않음)); seed 2 (R-TF-q 가 그 seed 의 다섯 run-checkpoint 에서 gate 를 넘지 못함)
- H-p (4.2x u_rel) 서술: 가를 수 없음 (seed 하나 (예비)), 길 11절 (seed 하나, 예비); 읽은 seed [1]; D {1: 0.1216}, 문턱 0.15; 읽지 않은 seed: seed 0 (R-TF-q 의 file 없음 (끝나지 않음)); seed 2 (R-TF-q 가 그 seed 의 다섯 run-checkpoint 에서 gate 를 넘지 못함)

## seed 와 card

- seed 0: NVIDIA A100-SXM4-80GB, torch 2.3.0+cu121
- seed 1: NVIDIA GeForce RTX 3090 Ti, torch 2.3.0+cu121
- seed 2: NVIDIA GeForce RTX 3090, torch 2.3.0+cu121
- seed 2 의 L4 평가 (PT-C, R-TF; 서술): NVIDIA L4, torch 2.3.0+cu121
- seed 0 은 Colab A100, seed 1 은 이 machine 의 RTX 3090 Ti 에서 했다. seed 2 는 Colab L4 에서 학습하고 이 machine 의 RTX 3090 에서 평가했다 (torch 는 둘 다 2.3.0). seed 2 의 평가는 학습과 다른 card 에서 했다.
- seed 2 의 R-TF-q 평가를 받기 전에 L4 VM 이 없어졌다. Colab 을 쓰지 않기로 한 사용자의 결정 (2026-12-05) 으로 L4 에서 다시 평가하지 않았다.

## seed 2: GPU 1 과 L4 의 평가 차 (서술, 16.4)

| checkpoint | e, E1 의 차 중 가장 큰 절댓값 | 0.10x u_edge 차 | 4.2x u_rel 차 | G1 같음 | G2 같음 | G3 같음 | gate 같음 | weights sha 같음 |
|---|---|---|---|---|---|---|---|---|
| PT-C s2 e26 | 2.389e-05 | -4.187e-06 | -6.912e-06 | True | True | True | True | True |
| PT-C s2 e27 | 3.48e-05 | -2.923e-05 | -5.468e-06 | True | True | True | True | True |
| PT-C s2 e28 | 1.912e-05 | -0.0001172 | -6.556e-06 | True | True | True | True | True |
| PT-C s2 e29 | 1.246e-05 | -3.369e-05 | -6.886e-07 | True | True | True | True | True |
| PT-C s2 e30 | 1.251e-05 | -0.0001481 | -1.07e-06 | True | True | True | True | True |
| R-TF s2 e26 | 1.483e-05 | -0.0001261 | 3.713e-06 | True | True | True | True | True |
| R-TF s2 e27 | 1.683e-05 | -9.756e-06 | 2.131e-06 | True | True | True | True | True |
| R-TF s2 e28 | 1.435e-05 | -3.417e-05 | 1.313e-06 | True | True | True | True | True |
| R-TF s2 e29 | 6.476e-06 | -8.292e-05 | -3.984e-06 | True | True | True | True | True |
| R-TF s2 e30 | 2.438e-05 | 5.877e-05 | -9.234e-06 | True | True | True | True | True |
- 열 짝이 모두 있다
- V-env (이 machine, 16.3): 통과 (e, E1 ≤ 0.01, 0.10x u_edge ≤ 0.02)
- c (0.10x u_edge 차의 가장 큰 절댓값, 짝 10): 0.0001481

| D_loss,2 | GPU 1 | L4 | 문턱 τ | 칸 GPU 1 | 칸 L4 | 같은 칸 |
|---|---|---|---|---|---|---|
| 0.10x u_edge | -0.1772 | -0.1773 | 0.1603 | < 0.05 | < 0.05 | True |
| 4.2x u_rel | -0.1054 | -0.1054 | 0.15 | < 0.05 | < 0.05 | True |
- 4.2x 의 줄은 서술이다. 칸의 견줌과 판정 문장은 0.10x 의 H-loss 에만 쓴다.
- D_loss,2 = -0.1772: 문턱에서 c 보다 멀다 (또는 값 없음)
- D_p,2 = 0.1045: 문턱에서 c 보다 멀다 (또는 값 없음)

## 서술: seed 마다

| seed | arm | gate (다섯) | G1 | G2 | G3 | 0.10x u_edge | 0.10x class | 4.2x u_rel | 4.2x class |
|---|---|---|---|---|---|---|---|---|---|
| 0 | PT-C | True | 5 | 5 | 5 | 0.2632 | kept | 0.06776 | kept |
| 0 | R-TF | True | 5 | 5 | 5 | -0.03407 | kept | -0.004631 | kept |
| 0 | R-TF-q | 끝나지 않음 | – | – | – | – | – | – | – |
| 1 | PT-C | True | 5 | 5 | 5 | 0.212 | kept | 0.1026 | kept |
| 1 | R-TF | True | 5 | 5 | 5 | 0.03893 | kept | -0.06117 | kept |
| 1 | R-TF-q | True | 5 | 5 | 5 | 0.2424 | kept | 0.06039 | kept |
| 2 | PT-C | True | 5 | 5 | 5 | 0.2634 | kept | 0.1052 | kept |
| 2 | R-TF | True | 5 | 5 | 5 | 0.08613 | kept | -0.0001111 | kept |
| 2 | R-TF-q | False | 5 | 0 | 5 | 0.1906 | kept | -0.007123 | kept |
| 2 (L4, 서술) | PT-C | True | 5 | 5 | 5 | 0.2634 | kept | 0.1052 | kept |
| 2 (L4, 서술) | R-TF | True | 5 | 5 | 5 | 0.08617 | kept | -0.0001099 | kept |
| 0 (LC6-patch, RTX 3090) | PT-C | True | 5 | 5 | 5 | 0.2627 | kept | 0.0667 | kept |

| seed | H-loss D (0.10x u_edge) | H-loss D (4.2x u_rel) | H-p D (0.10x u_edge) | H-p D (4.2x u_rel) |
|---|---|---|---|---|
| 0 | -0.2972 | -0.07239 | – | – |
| 1 | -0.1731 | -0.1638 | 0.2034 | 0.1216 |
| 2 | -0.1772 | -0.1054 | 0.1045 | -0.007011 |
| 2 (L4, 서술) | -0.1773 | -0.1054 | – | – |

## 서술: arm

- PT-C class over its seeds [0, 1, 2]: {"a010_u_edge_class": "kept", "a420_u_rel_class": "kept"}
- R-TF class over its seeds [0, 1, 2]: {"a010_u_edge_class": "kept", "a420_u_rel_class": "kept"}
- R-TF-q class over its seeds [1, 2]: {"a010_u_edge_class": "kept", "a420_u_rel_class": "kept"}
- DINO-WM all9-lr (the same tool): {"a010_u_edge_class": "partial", "a420_u_rel_class": "kept"}
- 입력의 출처: runs/ptc_split/report_v4/inputs/sources.json, runs/ptc_split/report_v4/inputs_l4/sources.json
