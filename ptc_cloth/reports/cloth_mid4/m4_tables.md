# cloth mid4: PT-C-mid4 against DINO-WM mid4 (seed 하나 (예비))

H-mid4: **가르지 못함, 한쪽만 (2.48 배)**

## Gate

| run-checkpoint | G1 | G2 | G3 | passes |
|---|---|---|---|---|
| PTC_e26 | True | True | True | True |
| PTC_e27 | True | True | True | True |
| PTC_e28 | True | True | True | True |
| PTC_e29 | True | True | True | True |
| PTC_e30 | True | True | True | True |
| mid4_s0_e14 | True | True | True | True |
| mid4_s0_e15 | True | False | True | False |
| mid4_s1_e15 | True | True | True | True |
| mid4_s2_e14 | True | True | True | True |
| mid4_s2_e15 | True | True | True | True |
| mid4_s3_e14 | True | True | True | True |
| mid4_s3_e15 | True | True | True | True |

PT-C passes: True (5 of 5). DINO-WM seeds used: [1, 2, 3].

## Out-of-range sizes (rollout u)

| size | d | PT-C-mid4 u | DINO-WM mid4 u | D | mark | one-step mark |
|---|---|---|---|---|---|---|
| 0.40 | 0.386 [0.268, 0.502] | 0.158 [0.051, 0.287] | 0.237 [0.124, 0.393] | 0.079 [0.010, 0.161] | 가르지 못함 | 가르지 못함 |
| 0.26 | 0.928 [0.812, 1.049] | 0.181 [0.120, 0.247] | 0.237 [0.169, 0.310] | 0.056 [-0.008, 0.118] | 가르지 못함 | 다르지 않다 |
| 0.10 | 1.802 [1.682, 1.930] | 0.276 [0.222, 0.329] | 0.322 [0.268, 0.375] | 0.046 [0.011, 0.081] | 가르지 못함 | 가르지 못함 |
| 2.00 | 0.287 [0.198, 0.380] | 0.122 [0.087, 0.177] | 0.361 [0.264, 0.536] | 0.239 [0.162, 0.376] | PT-C 가 덜 당긴다 | 가르지 못함 |
| 2.48 | 0.528 [0.445, 0.614] | 0.138 [0.113, 0.169] | 0.281 [0.230, 0.349] | 0.143 [0.107, 0.191] | PT-C 가 덜 당긴다 | 가르지 못함 |
| 4.2 | 0.841 [0.762, 0.921] | 0.177 [0.157, 0.200] | 0.296 [0.263, 0.336] | 0.119 [0.097, 0.146] | PT-C 가 덜 당긴다 | 가르지 못함 |

## In range

| set | PT-C e | PT-C E1 | DINO-WM e | DINO-WM E1 | ln(E1 PT-C / E1 DINO-WM) |
|---|---|---|---|---|---|
| nine/a060 | 0.022 | 0.733 | 0.024 | 0.475 | 0.434 |
| nine/a080 | 0.003 | 0.709 | 0.034 | 0.446 | 0.464 |
| nine/ind | 0.008 | 0.689 | 0.030 | 0.423 | 0.487 |
| nine/a125 | 0.004 | 0.684 | 0.033 | 0.421 | 0.487 |
| nine/a160 | 0.004 | 0.681 | 0.057 | 0.415 | 0.496 |
