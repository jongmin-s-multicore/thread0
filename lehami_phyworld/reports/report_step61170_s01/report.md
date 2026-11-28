# LH-P: LeHami arms on PhyWorld parabola, next to LeWM and DINO-WM

Definitions in `results/lehami_phyworld/report_lehami.py`. Velocity units/s; one step = frames 4-12; rollout k = 10 = frame 13; retention over frames 4-13 (one step) and frame 13 (rollout). Cross-fit probe on q. True: ID 2.50, slow 0.40, fast 5.25.

| run | fast real | slope | ID one step | slope | gate | ID | slow | fast | slope | class | ID k=10 | slow k=10 | fast k=10 | large r ret. one step | k=10 | small r ret. one step | k=10 | fast one step from p | k=10 from p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DINO-WM (rollout from frame 2) | 5.25 | 1.00 | 2.49 | 1.00 | pass | 2.49 | 0.88 | 4.00 | -0.06 | pulled | 2.44 | 1.16 | 3.82 | 1.00 | 0.83 | 1.08 | 0.94 | - | - |
| LeWM run1 | 5.24 | 0.90 | 2.46 | 0.87 | pass | 2.46 | 0.21 | 3.05 | -0.93 | pulled | 2.33 | 0.90 | 3.23 | 0.67 | 0.66 | 0.63 | 0.45 | - | - |
| LeWM run2 | 5.21 | 0.93 | 2.50 | 0.93 | pass | 2.50 | -0.45 | 3.20 | -0.96 | pulled | 2.27 | 0.92 | 3.04 | 0.80 | 0.56 | 0.85 | 0.29 | - | - |
| LeWM run3 | 5.19 | 0.85 | 2.50 | 0.94 | pass | 2.50 | 1.00 | 3.39 | -0.89 | pulled | 1.96 | 0.54 | 2.76 | 0.95 | 0.52 | 0.46 | -0.03 | - | - |
| LeHami A_s0 | 3.17 | -0.16 | 2.92 | -0.05 | FAIL 12 | 2.92 | 2.69 | 2.74 | -0.06 | pulled | -2.01 | -4.47 | 1.32 | 1.01 | 0.81 | 0.99 | 0.80 | 3.66 | 3.08 |
| LeHami B_s0 | 4.62 | 1.07 | 2.58 | 0.64 | FAIL 12 | 2.58 | 1.17 | 4.10 | 0.59 | between | 2.48 | 1.17 | 1.05 | 1.00 | 0.62 | 0.99 | 0.41 | 4.58 | 6.98 |
| LeHami C_s0 | 4.90 | 1.42 | 3.29 | 0.61 | FAIL 2 | 3.29 | 0.64 | 3.18 | -0.12 | pulled | 2.59 | 2.34 | 2.06 | 0.78 | 0.47 | 0.64 | 0.67 | 2.16 | 1.72 |
| LeHami A_s1 | 4.62 | 0.32 | 2.72 | 0.46 | FAIL 12 | 2.72 | 1.98 | 3.30 | 0.02 | pulled | -1.16 | -6.21 | -0.67 | 0.99 | 0.77 | 1.00 | 0.77 | 5.92 | 6.48 |
| LeHami B_s1 | 4.26 | 0.53 | 0.36 | 0.06 | FAIL 12 | 0.36 | 0.55 | 1.67 | 0.72 | between | 4.00 | 0.56 | 8.54 | 0.99 | 0.21 | 0.98 | 0.31 | 4.87 | 4.16 |
| LeHami C_s1 | 4.79 | 1.70 | 2.24 | 0.27 | FAIL 2 | 2.24 | 2.82 | 1.71 | -0.54 | pulled | 1.33 | 0.86 | 1.84 | 0.74 | 0.49 | 0.81 | 0.58 | 3.01 | 1.49 |

## Reference: old convention of the LeWM report (first predicted frame 3)

LeWM and DINO-WM one step = frames 3-12, retention = mean over k = 1..10 = frames 3-12, rollout k = 10 = frame 12 of the stored rollout (context frames 0-2). The values equal results/lewm_phyworld/runs/runs.json (cross-fit). The main table uses frames 4-12 and 4-13.

| run | ID one step | slow | fast | fast slope | ID k=10 (frame 12) | slow k=10 | fast k=10 | large r ret. one step | small r ret. one step |
|---|---|---|---|---|---|---|---|---|---|
| DINO-WM | 2.48 | 0.88 | 4.01 | -0.05 | 2.44 | 1.16 | 3.82 | 1.00 | 1.08 |
| LeWM run1 | 2.47 | 0.20 | 3.02 | -0.93 | 2.25 | 1.21 | 3.06 | 0.66 | 0.62 |
| LeWM run2 | 2.52 | -0.45 | 3.19 | -1.00 | 2.23 | 0.83 | 2.95 | 0.79 | 0.85 |
| LeWM run3 | 2.51 | 1.03 | 3.40 | -0.89 | 1.94 | 0.47 | 2.89 | 0.96 | 0.46 |

## Paired bootstrap of the fast one step (video level, 95 %)

| seed | difference | mean | 95 % interval | videos |
|---|---|---:|---|---:|
| seed0 | B-A | 1.359 | [1.138, 1.591] | 176 |
| seed0 | A-C | -0.444 | [-0.738, -0.154] | 176 |
| seed1 | B-A | -1.627 | [-1.840, -1.425] | 176 |
| seed1 | A-C | 1.593 | [1.125, 2.047] | 176 |
