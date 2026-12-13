# LeHami predictors on PhyWorld parabola: do they keep an out-of-range velocity?

This branch adds one experiment, in [`lehami_phyworld/`](lehami_phyworld/). Code, settings, how to run and the full results are in [lehami_phyworld/README.md](lehami_phyworld/README.md).

Checkpoints, evaluation outputs, the evaluation videos (converted from PhyWorld), reports and videos: [huggingface.co/hanbin5/lehami-phyworld](https://huggingface.co/hanbin5/lehami-phyworld)

A world model trained only on in-range data tends to predict out-of-range motion as if it were in range. On PhyWorld parabola (a red ball thrown horizontally; training velocities about 1.0 to 4.0 units/s), DINO-WM and LeWM predict a fast ball (true 5.25) at 3.0 to 4.0. This experiment asks whether the LeHami predictors (latent dynamics with a Hamiltonian structure, [rominay/LeHami](https://github.com/rominay/LeHami)) keep that velocity, and which encoder they need for it.

![Out-of-range table](assets/lehami_ood_table.png)

One step: the velocity read from a predicted frame, given the real frames before it (mean over frames 4 to 12; true: in-range (ID) 2.50, slow 0.40, fast 5.25). Fast slope: the slope of the predicted on the true velocity inside the fast group. Grey rows did not pass the in-range gate, so their out-of-range class is not judged.

![Rollouts](assets/lehami_rollout_grid.gif)

Rollouts of one video per group (top: in range, middle: slow, bottom: fast). Panels from the left: GT (the real video), DINO-WM, DINOv2+LeHami A and B (K6, patch-mean input, seed 0), LeWM (run1), LeWM+LeHami A and B (K2, seed 0). The model panels draw a ball at the position and radius a probe reads from the predicted latent (DINO-WM: the ball its decoder draws). The border marks the model whose ball centre stays nearest to the real one (mean pixel distance over frames 4 to 31, a rule fixed before looking).

## Results

The velocity is read from the latent by a cross-fit probe. A run's out-of-range class is judged only when it passes the in-range gate: gate 1, the probe reads the real fast frames (mean ≥ 4.7 and slope ≥ 0.7); gate 2, the in-range one step is right (mean in [2.30, 2.70] and slope ≥ 0.8). Class of the fast one step: pulled (≤ 4.3 and slope ≤ 0.3), follows (≥ 4.7 and slope ≥ 0.5), between otherwise.

| Setting | Encoder | Arm A (MLP T) | Arm B (quadratic T) | Arm C (transformer) |
|---|---|---|---|---|
| LH-P | trained from scratch with the predictor | gate fail (both seeds) | gate fail (both seeds) | gate fail (both seeds) |
| K2 | starts from LeWM run1's encoder, trained with the predictor | follows (5.97, 5.21) | follows (6.16, 6.12) | gate fail (seed 0) |
| K5 | LeWM run1's encoder, frozen | between (5.08, 4.69) | follows (5.82, 5.74) | gate fail (seed 0) |
| K6 | DINO-WM's DINOv2, frozen; input: CLS token | gate fail (both seeds) | between (4.49, 4.44) | not run |
| K6 | DINO-WM's DINOv2, frozen; input: mean of the patch tokens | pulled (3.38, 3.46) | between (4.69, 4.61) | not run |
| Reference | DINO-WM 4.00 (pulled); LeWM runs 1-3: 3.05, 3.20, 3.39 (pulled); LeWM predictor on frozen DINOv2 CLS, seeds 0-2: 1.93, 1.68, 1.67 (seed 1 pulled, seeds 0 and 2 gate fail) | | | |

Numbers in brackets are the fast one step of seed 0 and seed 1 (true 5.25).

## K6: LeHami on DINO-WM's frozen DINOv2, and its projector

### What was tested

K6 puts the LeHami predictors (arm A: MLP kinetic term, arm B: quadratic) on the frozen DINOv2 (ViT-S/14) features that DINO-WM uses, with the CLS token or the mean of the patch tokens as input, two seeds each. The question: with DINO-WM's own encoder, does a LeHami predictor keep the velocity of a fast ball (true 5.25) that DINO-WM's predictor pulls to 4.00?

A follow-up (K6 projector) takes the mean-token arm B setup and asks why it works: is the learned projector (384 → 2048 → 96, with SIGReg) needed? Part 0 reads the stored K6 latents with linear probes (CPU); Part 1 trains five variants with two seeds each.

### Result

K6 (rules fixed before the values; the sentences below are the verdicts as written):

> H-K6a 는 맞음이다. CLS-B, mean-A, mean-B 가 두 seed 모두 gate 를 넘었다.
>
> H-K6b 는 가르지 못함이다. 두 seed 모두 gate 를 넘은 B arm (CLS-B, mean-B) 은 두 seed 모두 between 이다. follows (예측) 도 pulled (반박) 도 아니다.

In English: H-K6a (some arm passes the in-range gate in both seeds) is true: CLS-B, mean-A and mean-B pass. H-K6b (a passing arm B follows the fast ball) is undecided: both passing B arms are "between" (4.44 to 4.69), neither follows nor pulled. The per-run values are in the table above and in [reports/k6_report](lehami_phyworld/reports/k6_report/k6_report.md).

K6 projector, verdict sentence from [result.md](lehami_phyworld/design/k6_projector/result.md) (one verb reworded):

> 판정 문장: PhyWorld 의 고정 DINOv2 token 평균 위에서 K6 (quadratic T) 이 범위 안을 배우고 fast 공을 덜 끌어오는 것은 학습하는 비선형 projector 와 SIGReg 가 함께 있을 때다. projector 를 빼거나, SIGReg 를 빼거나, projector 를 선형으로 바꾸면 범위 안부터 넘지 못한다 (두 seed).

In English: on the frozen DINOv2 mean token, K6 with quadratic T learns the in-range motion and pulls the fast ball less only when the learned nonlinear projector and SIGReg are both there. Without the projector, without SIGReg, or with a linear projector, it does not pass the in-range gate (two seeds).

| Arm | q | In-range gate (seed 0, 1) | Fast one step (seed 0, 1; true 5.25) |
|---|---|---|---|
| REF | learned MLP projector, SIGReg (K6 mean-B) | pass, pass | 4.69, 4.61 |
| NP | no projector (q 384) | fail, fail | 2.76, 2.87 |
| NS | learned MLP projector, no SIGReg | fail, fail | 0.75, 0.75 |
| RP | frozen random MLP projector | fail, fail | 1.87, 1.97 |
| LP | learned linear projector, SIGReg | fail, fail | 3.79, 3.86 |

Hypotheses: H-proj true, H-sig true, H-lin-proj false, H-learn undecided, H-lin (Part 0) false. In Part 0, a linear readout fitted on in-range videos does not read the fast velocity from p (slope negative in all four stored runs). Tables: [part0_tables.md](lehami_phyworld/reports/k6_projector/part0_tables.md), [kp_tables.md](lehami_phyworld/reports/k6_projector/kp_tables.md). Design and result files (Korean): [K6](lehami_phyworld/design/k6/design_and_result.md), [projector design](lehami_phyworld/design/k6_projector/design.md), [projector result](lehami_phyworld/design/k6_projector/result.md).

This is one dataset (one ball, one mean token), step 61,170 only, and a probe reading.

### Reproduce

Set up `$DINO_WORK` as in [lehami_phyworld/README.md](lehami_phyworld/README.md#setup) (items 1, 3, 4 and 7 are the ones K6 needs).

```bash
# K6: input cls or patchmean, arm A or B, seed 0 or 1
bash $DINO_WORK/results/lehami_phyworld/chain_k6.sh patchmean B 0

# K6 projector, Part 1: arm REF, NP, NS, RP or LP, seed 0 or 1
bash $DINO_WORK/results/k6_projector/kp_chain.sh REF 0
# Part 0 (CPU, stored K6 mean-A and mean-B runs) and the two-seed report
CUDA_VISIBLE_DEVICES= $DINO_WORK/le-wm/.venv/bin/python -I $DINO_WORK/results/k6_projector/kp_part0.py
CUDA_VISIBLE_DEVICES= $DINO_WORK/le-wm/.venv/bin/python -I $DINO_WORK/results/k6_projector/kp_report.py
```

K6 weights and evaluations are on Hugging Face ([hanbin5/lehami-phyworld](https://huggingface.co/hanbin5/lehami-phyworld), Part 4). Part 5 adds the K6 projector weights, evaluations and tables (`checkpoints/k6_projector/`, `eval/k6_projector/`, `reports/k6_projector/`), and seed 2 of CLS-B, mean-A and mean-B (`checkpoints/lehami/k6_*_s2/`, `eval/k6_*_s2/`, `eval/k6_k0/`; a later check, the verdicts above use seeds 0 and 1).

## thread0: DINO-WM reproduction (main)

The rest of this README is the README of `main` (the DINO-WM reproduction this branch starts from), with its headings one level down.

This repository is a fork of [gaoyuezhou/dino_wm](https://github.com/gaoyuezhou/dino_wm), the code of DINO-WM ([arXiv:2411.04983](https://arxiv.org/abs/2411.04983), "DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot Planning"). We re-ran the paper's planning benchmarks with the released code. For PointMaze, PushT and Wall we used the authors' released world models. For Rope and Granular we trained the world models ourselves, because no checkpoints were released.

- Evaluation videos: [Google Drive folder `dino-wm-videos`](https://drive.google.com/drive/folders/17M0MZGSDPzu7CCT3ez3ABMyZGjavTfx3). The videos are in group folders. [`[dinowm benchmark]`](https://drive.google.com/drive/folders/1qzPCzAmGGkH3RAtbHiuM1o4GWQTlGXI0) has one sub-folder for each benchmark run listed below. [`[acwm]`](https://drive.google.com/drive/folders/1bxrZo-VIF8ZnbS82kWPGukI-ctp-J4pi) has the ACWM-Phys experiments (branch `hanbin5/acwm-phys`). [`[dinowm camera]`](https://drive.google.com/drive/folders/1uAP6EGJESlsj-xNHfOTAo8-o6RLNh0WD) has the moving-camera experiment (branch `hanbin5/occlusion`). [`[data]`](https://drive.google.com/drive/folders/1pAgVNvCbZLKMLwGSiK3Tiukncd1LIiTg) has 10 sample episodes of each training dataset.
- Detailed results and discussion (Korean): issues [#1](https://github.com/jongmin-s-multicore/thread0/issues/1) (PointMaze, PushT, Wall) and [#2](https://github.com/jongmin-s-multicore/thread0/issues/2) (Rope, Granular). Full numbers for the main results table are in the JSON comments of those issues. The additional runs reported below are PointMaze seeds 1 and 101, the original-code-path re-run, the Rope predictor-lr 5e-5 retrain, the Rope/Granular arm-video re-runs and the Rope/Granular open-loop GD runs (`rope_gd`, `granular_gd`). They are not in the issues yet. Their run records are on the `hanbin5/local` branch (`repro/runs/`).
- Protocol (Korean): [repro/SETTINGS.md](repro/SETTINGS.md). It covers models, data, hyper-parameters, evaluation and differences from upstream. How to run (Korean): [repro/README.md](repro/README.md).

### Results

Each row is one sub-folder of [`[dinowm benchmark]`](https://drive.google.com/drive/folders/1qzPCzAmGGkH3RAtbHiuM1o4GWQTlGXI0) in the [video folder](https://drive.google.com/drive/folders/17M0MZGSDPzu7CCT3ez3ABMyZGjavTfx3). The planning seed is 99 in every row. Paper numbers are from arXiv v2. MPC numbers are from Table 1. Open-loop CEM and GD numbers are from Table 8.

| Experiment (video folder) | Environment | World model | Planner | Metric | Ours | Paper |
|---|---|---|---|---|---|---|
| [`pointmaze_mpc`](https://drive.google.com/drive/folders/158v3AxloqlmTjQle8--d_khoe-WufC1x) | PointMaze | released | MPC-CEM | success rate, 50 episodes ↑ | **1.00** | 0.98 |
| [`pointmaze_cem30`](https://drive.google.com/drive/folders/1syrPyrz8DvJUqtj0KMOJCGxLqb5_vUJ9) | PointMaze | released | open-loop CEM, 30 opt steps | success rate, 50 episodes ↑ | **0.90** | 0.80 ¹ |
| [`pointmaze_gd`](https://drive.google.com/drive/folders/18LXWuFazAfT0JonZzf79qJVFoJS9TC3o) | PointMaze | released | open-loop GD | success rate, 50 episodes ↑ | **0.20** | 0.22 |
| [`pusht_mpc`](https://drive.google.com/drive/folders/10991WBPOl-Y1ujpCPWMH6cm01HYiuEEF) | PushT | released | MPC-CEM | success rate, 50 episodes ↑ | **0.92** | 0.90 |
| [`pusht_gd`](https://drive.google.com/drive/folders/1q4bBv2dlsNlqEcVhYRjAE8il6mcGtX28) | PushT | released | open-loop GD | success rate, 50 episodes ↑ | **0.56** | 0.28 |
| [`wall_mpc`](https://drive.google.com/drive/folders/1xQaHS_Q6p0j__xbPLCeQz4wrfGnIdl4G) | Wall | released | MPC-CEM | success rate, 50 episodes ↑ | **0.94** | 0.96 |
| [`wall_cem30`](https://drive.google.com/drive/folders/1nezRBUN0DhYKTAR48FHCLnMnBY9Eyp7A) | Wall | released | open-loop CEM, 30 opt steps | success rate, 50 episodes ↑ | **0.28** | 0.74 ¹ |
| [`wall_gd`](https://drive.google.com/drive/folders/1MaVPC-GqGOIfp_qdinaCBVTbWNc2jgM3) | Wall | released | open-loop GD | success rate, 50 episodes ↑ | **0.04** | – (not reported) |
| [`rope_mpc`](https://drive.google.com/drive/folders/1KgGV_Ic2AcpQVooBJCnv4EPqivl_qxbk) | Rope | ours (100 epochs) | MPC-CEM | Chamfer distance, 10 instances ↓ | **0.933** ² | 0.41 |
| [`granular_mpc`](https://drive.google.com/drive/folders/178kKGzYE0xebNJbyfsw1ji9PyrAZUA6C) | Granular | ours (100 epochs) | MPC-CEM | Chamfer distance, 10 instances ↓ | **0.216** ² | 0.26 |
| [`rope_gd`](https://drive.google.com/drive/folders/11vKkvoIRwjlAEDlINMAWlof5tH8rt4Uw) | Rope | ours (100 epochs) | open-loop GD | Chamfer distance, 10 instances ↓ | **1.821** | – (not reported) |
| [`granular_gd`](https://drive.google.com/drive/folders/1I0p9pugvQuF-ECpoadILbVR4psliGN2o) | Granular | ours (100 epochs) | open-loop GD | Chamfer distance, 10 instances ↓ | **0.664** | – (not reported) |

¹ The paper does not state the number of optimization steps used for its open-loop CEM results (Table 8). The one CEM setting it gives is for the planning-time measurement (Appendix A.8: 100 samples, 10 steps). Our open-loop CEM with the MPC configuration's 10 steps is the same computation as MPC iteration 1 (see below). It gives PointMaze 0.86 (paper 0.80) and Wall 0.54 (paper 0.74). With 30 steps, the setting of these folders, PointMaze rises to 0.90 and Wall drops to 0.28. Wall open-loop CEM peaks at 0.58 at 9 optimization steps, and the gap between the world model's predicted latent and the latent of the real outcome grows with more optimization steps (issue #1).
² CD of the original evaluation run. Issue #2 reports these numbers. The videos in these two folders are from a separate re-run that also renders the robot arm (see [How to read the videos](#how-to-read-the-videos)). The final CD of that re-run is 1.045 for Rope and 0.224 for Granular.

Summary. MPC-CEM matches the paper on PointMaze, PushT and Wall. Every gap is 0.02, which is within the binomial standard error of 50 episodes (0.02–0.04 at success rates of 0.90–0.98). Granular reaches the paper's level (CD 0.216 vs 0.26, lower is better). Rope does not reproduce (0.933 vs 0.41). Upstream issue [gaoyuezhou/dino_wm#24](https://github.com/gaoyuezhou/dino_wm/issues/24) reports the same outcome. Open-loop CEM on Wall is below the paper at every number of optimization steps we measured (at most 0.58 vs 0.74). Open-loop GD on PushT is higher than in the paper (0.56 vs 0.28) with the upstream GD config. We did not find the cause. On Rope and Granular, open-loop GD ends with a higher CD than MPC iteration 1, which is open-loop CEM with 30 opt steps (Rope 1.821 vs 1.199, Granular 0.664 vs 0.409). GD has the lower CD in 1 of the 10 instances in each environment.

### What each experiment is

#### Environments and tasks

| Environment | Task | Goal of an episode | Success |
|---|---|---|---|
| PointMaze (D4RL U-maze, MuJoCo) | Move a point mass (green dot) through a U-shaped maze | A start and a goal position drawn independently from the free space (`goal_source=random_state`) | Position within 0.5 of the goal position |
| PushT | Push a T-shaped block with a circular agent | Start: a state on a held-out demonstration. Goal: the state 25 env steps later on the same demonstration (`goal_source=dset`). The goal is reachable in 25 steps | Agent and block positions within 20 (4-D L2, 512 px canvas) and block angle within π/9 |
| Wall | Move a dot from one room to the other through a door in a wall | Start and goal in opposite rooms. Wall and door positions are taken from validation trajectories | Position within 4.5 (env units) of the goal |
| Rope (NVIDIA FleX) | Push a rope with an xArm6 pusher | Start: a particle state from a random validation trajectory. Goal: the reset rope shape, translated and rotated | No success test. Upstream's test is false for every episode. The metric is the Chamfer distance |
| Granular (NVIDIA FleX) | Push granular particles with an xArm6 pusher | Start as for Rope. Goal: the reset particle pile, translated and scaled | as Rope |

#### World models

- Released (PointMaze, PushT, Wall): checkpoints from the authors' [OSF project](https://osf.io/bmw48/?view_only=a56a296ce3b24cceaf408383a175ce28). Each model consists of frozen DINOv2 ViT-S/14 patch features, a ViT predictor and a VQ-VAE decoder. The decoder is used only for the videos and the prediction-quality metric.
- Ours (Rope, Granular): trained with upstream `train.py` on the OSF datasets for 100 epochs (history 1, frameskip 1, batch 32, upstream default learning rates). See [SETTINGS.md §4.2](repro/SETTINGS.md).

#### Planners (upstream `conf/plan*.yaml` and `conf/planner/*.yaml` unless noted)

- MPC-CEM: CEM plans 5 actions ahead (300 samples, top 30). It runs 10 opt steps for PointMaze and Wall, and 30 for PushT, Rope and Granular. All 5 actions are executed in the simulator. The agent then replans from the observation it reached. Upstream has no limit on the number of replanning iterations. We capped them at 20 for PointMaze and Wall, 10 for PushT, and 5 for Rope and Granular. An episode counts as solved once it succeeds after any iteration. This rule is upstream behaviour. PointMaze used 4 iterations, after which all episodes were solved. PushT used 10 and Wall used 20.
- Open-loop CEM: CEM plans the whole horizon (5 actions) once and the plan is executed without feedback. With the MPC settings (10 opt steps for PointMaze and Wall, 30 for PushT), open-loop CEM is the same computation as MPC iteration 1. We compare this setting with the paper's "CEM" column. Ours are PointMaze 0.86, PushT 0.90, Wall 0.54. The paper reports 0.80 / 0.86 / 0.74. The `pointmaze_cem30` and `wall_cem30` folders are the open-loop CEM rows of the results table. They are an extra run with the default of upstream `conf/planner/cem.yaml` (30 opt steps). PushT needs no such run because its MPC setting uses 30.
- Open-loop GD: gradient descent on the action sequence through the world model (upstream `conf/planner/gd.yaml`: SGD lr 1, 1000 steps, noise 0.003). For Rope and Granular the simulator scores the plan at opt step 0 and after the last step (`planner.eval_every=1000`).
- The planning objective is the MSE between the world model's predicted final latent and the goal observation's latent. PushT and Wall add a proprioception term. The simulator executes and scores the plan. As in upstream, the planners also read the simulator's success test while planning ([gaoyuezhou/dino_wm#26](https://github.com/gaoyuezhou/dino_wm/issues/26)). CEM and GD stop optimizing once every episode has succeeded. MPC stops replanning an episode once it has succeeded.

#### Metrics

- Success rate: fraction of the 50 episodes that pass the success test above. Open-loop planners are scored on the state after the whole plan (5 planned actions = 25 env steps). MPC is scored on the state at the end of the first replanning iteration after which the episode passed, or after the last iteration if it never passed. This scoring is upstream behaviour. An episode that passed once stays counted as a success.
- Chamfer distance (CD): the distance between the final particle positions and the goal particle positions (xyz, sum of the two directional mean nearest-neighbour distances), averaged over the 10 instances. Lower is better.

### How to read the videos

Every folder contains `output_final_<i>_<tag>.mp4` for episodes `i` = 0–9. The episodes are the first 10 of the 50 evaluated episodes, or all 10 instances for Rope and Granular. `<tag>` is `success` or `failure` from the final evaluation. Every Rope and Granular video is tagged `failure`, because upstream's success test for them is false for every episode. The metric for these two environments is CD.

Each frame is one row of three panels with a label in every panel:

| Real | Model | Ground-truth |
|---|---|---|
| the simulator executing the planned actions | the world model's prediction for the same actions, decoded to pixels | the goal observation |

Real and Ground-truth are drawn darker than Model. Upstream's evaluator does this to tell rendered images from predicted ones. The evaluator in this branch still writes the older 2 × 2 grid (Real and Goal above, Model and Goal below). The evaluator in branch `main` writes the row.

- PointMaze, PushT, Wall: 12 fps, one frame per simulator step. The Model panel changes every 5 frames, once per planned action (frameskip 5). MPC videos show the whole executed trajectory up to the iteration at which the episode succeeded. Every video ends with its last frame shown for 3 s. There are no gray padding frames.
- PushT: the light-green T is drawn by the environment at a fixed pose in every image, including the training data. It is not the goal. The red outline in Real and Model is the goal pose of the block. In these converted videos the outline was fitted to the Ground-truth panel, within 3 px (512 px canvas) and 2° of the true goal pose. New runs draw the outline from the goal state.
- PointMaze: the red ring marks the goal position. Its radius is the success radius 0.5. The ring has four ticks pointing at the goal. Frames show the position one 0.01 s physics sub-step behind the state used for scoring. An episode that ends at the boundary can appear slightly outside the ring. Episode 4 of `pointmaze_mpc` is an example.
- Wall: no overlay. The goal is the dot in the Ground-truth panel.
- Rope, Granular (`rope_mpc`, `granular_mpc`): 24 fps. These videos are from a re-run that keeps the intermediate simulator frames ([`repro/eval/deform_arm_video.py`](repro/eval/deform_arm_video.py)). The xArm is seen pushing in these frames. The data and the standard evaluator keep one frame per push, taken after the arm has returned home. The Model panel advances when each push finishes. The re-run used the same model, settings, seed and start/goal particle states. FleX simulation and rendering are not bit-reproducible across processes. The Rope re-run also ran on the other of our two GPUs, and its rendered start/goal images differ slightly. The Granular re-run matches the evaluated run for two MPC iterations and then diverges. Per-instance results differ from the evaluated run. Final CD is 1.045 vs 0.933 for Rope and 0.224 vs 0.216 for Granular.
- Rope, Granular (`rope_gd`, `granular_gd`): 12 fps, from the evaluated run. There is one frame per push, taken after the arm has returned home. The Model panel changes every frame. The last frame is shown for 3 s.

The plotted frames, labels and overlays are drawn after the metrics are computed. With the overlay on and off, `logs.json` is byte-identical and the start/goal file (`plan_targets.pkl`) contains the same values. For PointMaze the start/goal file is also byte-identical. For PushT its pickle bytes differ. Old videos were converted with `repro/eval/{pusht_goal_overlay,pointmaze_goal_overlay,reformat_eval_videos}.py`.

### Additional results

The results in this section are not in the video folder.

MPC success rate vs. number of replanning iterations (iteration 1 = open-loop CEM):

| Iterations | 1 | 2 | 3 | 4 | 5–10 | 11–20 |
|---|---|---|---|---|---|---|
| PointMaze | 0.86 | 0.96 | 0.96 | 1.00 | | |
| PushT | 0.90 | 0.92 | 0.92 | 0.92 | 0.92 | (cap 10) |
| Wall | 0.54 | 0.86 | 0.94 | 0.94 | 0.94 | 0.94 |

PointMaze over three seeds (99, 1 and 101), 50 episodes each. Mean success: MPC 0.987 (paper 0.98), open-loop CEM with 10 steps 0.82 (paper 0.80), CEM with 30 steps 0.87, GD 0.25 (paper 0.22). The gaps to the paper are within seed-to-seed variation. Re-running seed 99 with the original code path (original attention, no skipping of solved episodes) gives the same success rates for open-loop CEM at each of the 30 opt steps and for MPC iteration 1 (0.86). The other logged metrics agree to within 3e-4 relative, which is consistent with the ~1e-6 latent difference of fp32 SDPA attention. GD is chaotic and its result changes (0.20 → 0.14).

Rope and Granular, MPC iterations (CD after each iteration, with the actions so far replayed from the start):

| Iteration | 1 | 2 | 3 | 4 | 5 | final evaluation | paper |
|---|---|---|---|---|---|---|---|
| Rope | 1.199 | 1.320 | 0.918 | 0.686 | 0.909 | 0.933 | 0.41 |
| Granular | 0.409 | 0.304 | 0.223 | 0.223 | 0.222 | 0.216 | 0.26 |

The final evaluation replays the same actions as iteration 5 and gives a different CD, because FleX results depend on execution history (issue #2). We also retrained Rope with the predictor learning rate listed in the paper's Table 12, which is 5e-5. Upstream uses 5e-4. Decoded prediction quality improved (LPIPS 0.043 → 0.018, SSIM 0.963 → 0.985). The gain is due to the decoder (reconstruction LPIPS 0.039 → 0.012). The decoder settings were unchanged, and planning does not use the decoder. The predictor's latent prediction loss got slightly worse (0.071 → 0.079). Planning did not improve. CD was 1.157 with the retrained model, and two runs of the 5e-4 model gave 0.933 and 1.045. The learning rate does not explain the Rope gap.

Prediction quality. The metric is VGG LPIPS ↓ / SSIM ↑ of the decoded one-step prediction on the validation split. For PointMaze and Wall it is computed on 5000 evenly spaced slices of 16200 / 7872. Paper numbers are from Table 4 and 9. The comparison is approximate, because the paper does not state its prediction horizon or sample count:

| | PointMaze | PushT | Wall | Rope | Granular |
|---|---|---|---|---|---|
| Ours | 0.0006 / 0.999 | 0.0067 / 0.987 | 0.0022 / 0.997 | 0.043 / 0.963 | 0.102 / 0.901 |
| Paper | – | 0.007 / 0.985 | 0.0016 / 0.997 | 0.009 / 0.985 | 0.035 / 0.94 |

For Rope and Granular, encode–decode reconstruction of the target frame is almost as poor as the prediction. The gap is mostly due to the decoder.

Not reproduced: Reacher, the baselines IRIS / DreamerV3 / TD-MPC2 / AVDC, the generalization environments, and the encoder and ablation studies. The Reacher data and environment were not released. The baselines are not in the codebase. The WallRandom and PushObj datasets were not released, and GranularRandom needs changes to the environment code. The encoder and ablation studies need many retrained models, and the mask and decoder-loss ablations need code changes. See [SETTINGS.md §1](repro/SETTINGS.md).

### Running it

Hardware used: two 24 GB GPUs (RTX 3090 Ti + RTX 3090) on Ubuntu 24.04. Setup scripts and the job queue are in `repro/` ([repro/README.md](repro/README.md), Korean). Run the commands below in one bash or zsh shell, from the repo root. The code blocks contain no `#` comments on purpose. Without `setopt interactivecomments`, zsh passes an inline `# ...` to the command as arguments. This option is off by default, and oh-my-zsh, for example, turns it on.

Requirements:

- An NVIDIA driver, `git curl bzip2 unzip zip gcc`, and `libglew-dev libgl1-mesa-dev` for building mujoco-py. mujoco-py builds its GPU (EGL) renderer if `/usr/lib/nvidia` exists. Ubuntu's driver packages create this directory. Otherwise mujoco-py builds a CPU renderer, which also needs `libosmesa6-dev`.
- For Rope and Granular planning: docker with the NVIDIA container runtime, usable without sudo (`docker` group).
- Disk space in the work root `$DINO_WORK` (default `~/dinowm`): about 110 GB for PointMaze, PushT and Wall (Python env 9 GB, data 91 GB, checkpoints 1 GB, zip files 6 GB), and about 160 GB more for Rope and Granular (data 144 GB, zip files 15 GB, plus a 15 GB temporary file while unzipping). The zip files in `$DINO_WORK/downloads` can be deleted after unzipping. If your home directory is small, choose a work root on a larger disk.

Install:

Nothing assumes your home directory. The commands below clone the repo into the current directory. The repo can be placed anywhere. `DINO_WORK` is the work root for the env, data, checkpoints and run outputs, and can be any path outside the repo. `~/dinowm` in the third line is the default. If your home directory is small, replace it with a path on a larger disk (see the disk space above).

```bash
git clone https://github.com/jongmin-s-multicore/thread0.git
cd thread0
export DINO_WORK=~/dinowm
bash repro/setup/install_env.sh
```

Every script reads `DINO_WORK` from the environment and uses `~/dinowm` if it is not set. If you choose another path, set it again in every new shell (for example in `~/.bashrc`), or write `export DINO_WORK=${DINO_WORK:-/your/path}` into `.claude/env.local.sh` in the repo. This file is gitignored, and `repro/env.sh` reads it first.

`install_env.sh` creates a micromamba env (Python 3.9 with the pinned versions of `environment.yaml`), installs MuJoCo 2.1.0 into `~/.mujoco/mujoco210` and builds mujoco-py. mujoco-py looks for MuJoCo in this directory by default. Set `MUJOCO_DIR` to use another path. The script installs the pip packages (about 4 GB of downloads) with uv if `uv` is on `PATH`, otherwise with pip. `bash repro/setup/install_env.sh --dry-run` prints the commands without running them.

PyFleX is needed for Rope and Granular only. Build it in docker:

```bash
bash repro/setup/install_pyflex.sh
```

Data and released checkpoints are downloaded from the authors' OSF project. `core` is PointMaze, PushT and Wall. `deformable` is Rope and Granular. If a download is interrupted, run the same command again and it resumes.

```bash
bash repro/setup/download_data.sh core checkpoints
bash repro/setup/download_data.sh deformable
```

Check and one quick planning run. `source repro/env.sh` sets the paths and puts the env's `python` first on `PATH`. Run it in every new shell. `check_env.sh` tests torch/CUDA, mujoco-py and DINOv2, then replays dataset actions in PointMaze, PushT and Wall and compares the frames with the dataset. `check_env.sh --pyflex` adds Rope and Granular. The `plan.py` command plans 2 episodes with the released PointMaze model and writes to `$DINO_RUNS/smoke/point_maze`. It takes under a minute.

```bash
source repro/env.sh
bash repro/setup/check_env.sh
python plan.py --config-name plan_point_maze.yaml model_name=point_maze ckpt_base_path=$DINO_CKPT \
  n_evals=2 planner.sub_planner.opt_steps=2 planner.max_iter=1 hydra.run.dir=$DINO_RUNS/smoke/point_maze
```

All benchmark jobs (`repro/jobs/benchmark.txt`) run in a background job queue. The queue log is `$DINO_RUNS/scheduler.log`. GPUs, jobs per GPU and free-memory thresholds are set with environment variables ([repro/README.md](repro/README.md), "머신별 설정").

```bash
bash repro/queue/start.sh
```

GPU memory and time. The table gives one planning run on one episode for each row of the results table. It uses `n_evals=1`, which is episode 0 of seed 99, and the other settings of `repro/jobs/benchmark.txt`. "Ours" is the `hanbin5/local` code that produced the results, with the defaults of its `repro/queue/run_plan.sh`. "main" is the code of the `main` branch. It has none of the memory changes of `hanbin5/local`. Peak GPU memory is the largest `nvidia-smi` value of `plan.py` and its environment worker processes. The GPU is an RTX 3090 Ti (24 GB, driver 580.178.04, PyTorch 2.3.0+cu121) that no other job used. The `main` values of `wall_cem30` and `wall_gd` were measured on an RTX 3090. The time is the wall-clock time of `plan.py` with our code, from start to exit. It includes loading the model, setting up the environment and writing the videos. The last column is the time of the full run in the results table (50 episodes, 10 for Rope and Granular). Except for `granular_mpc`, each full run shared its GPU with a second job.

| Run (results table) | Peak GPU memory, ours | Peak GPU memory, main | Time for 1 episode, ours | Episode 0 | Full run, ours |
|---|---|---|---|---|---|
| `pointmaze_mpc` | 4.3 GiB | 19.3 GiB | 40 s | success, MPC iteration 1 | 77.0 min |
| `pointmaze_cem30` | 4.3 GiB | 19.3 GiB | 21 s | success | 2.4 h |
| `pointmaze_gd` | 1.7 GiB | 2.3 GiB | 18 s | success | 68.1 min |
| `pusht_mpc` | 4.8 GiB | 19.2 GiB | 62 s | success, MPC iteration 1 | 5.3 h |
| `pusht_gd` | 1.6 GiB | 2.2 GiB | 72 s | failure | 72.6 min |
| `wall_mpc` | 3.8 GiB | 6.9 GiB | 44 s | success, MPC iteration 1 | 85.0 min |
| `wall_cem30` | 3.9 GiB | 6.9 GiB | 22 s | success | 69.8 min |
| `wall_gd` | 1.3 GiB | 1.5 GiB | 49 s | failure | 35.7 min |
| `rope_mpc` | 3.9 GiB | 7.0 GiB | 15.6 min | CD 0.219 | 4.2 h |
| `granular_mpc` | 3.9 GiB | 7.1 GiB | 22.5 min | CD 0.180 | 3.9 h |
| `rope_gd` | 1.3 GiB | 1.6 GiB | 1.9 min | CD 2.131 | 43.4 min |
| `granular_gd` | 1.3 GiB | 1.6 GiB | 3.1 min | CD 0.663 | 69.3 min |

The planners stop once the simulator reports success. This is upstream behaviour. Episode 0 succeeded after MPC iteration 1 in PointMaze, PushT and Wall, and the planners stopped there. Rope and Granular have no success test, and MPC runs all 5 iterations. Our code differs from `main` in fp32 SDPA attention and in evaluating the 300 CEM samples in two chunks of 150 (see [Branches and changes to upstream](#branches-and-changes-to-upstream)). Our runner also sets the PyTorch allocator option `expandable_segments`. With `main`, CEM for PointMaze and PushT takes 19.3 GiB. A 24 GB GPU then has 4.7 GiB left for other jobs.

Training Rope and Granular (`num_hist` 1, batch 32, 100 epochs) with our code took about 11.5 GB in `nvidia-smi`. Our code runs validation under `no_grad`. Each training run took about 10.5 h on a GPU shared with a second job.

What was tested. On 2026-10-09 we ran the commands above on the machine above in bash, with an empty home directory, a clean environment (`env -i`) and pip (no uv on `PATH`). Every step succeeded, including `check_env.sh --pyflex` and the quick planning run. The `core` and `deformable` downloads and the job queue were not repeated in that run. For those two downloads we linked our existing data. The `checkpoints` download, which uses the same downloader, was run. In a separate Ubuntu 24.04 container without `/usr/lib/nvidia`, the mujoco-py build failed without `libosmesa6-dev` and succeeded with it. The PointMaze frames rendered in that container differ from the dataset frames by a mean of 0.03 on the 0–255 scale (0.00 with the GPU renderer). Other Linux distributions and other GPUs are untested.

### Branches and changes to upstream

- `main`: upstream `0a9492f` plus fixes and features that apply to any GPU environment, and the reproduction tooling in `repro/`. Every edited upstream block has a `[repro]` comment. To list the edits, run `git diff 0a9492f -- . ':!repro' ':!*.md' ':!.gitignore'`.
- [`hanbin5/local`](https://github.com/jongmin-s-multicore/thread0/tree/hanbin5/local): `main` plus memory/speed changes for 24 GB GPUs and the run records of the results above (`repro/LOCAL.md`, `repro/runs/`). All results in this README were produced with this branch's code. LOCAL.md §6 maps each job to the commit it ran from. The changes are fp32 SDPA attention, chunked CEM rollouts and GD, decoding only the plotted rollouts, skipping CEM for episodes that MPC has solved, and validation under `no_grad`. With one exception, they keep the computation identical or within 1.4e-6 relative error. The exception is skipping solved episodes, which changes MPC from iteration 2 on. Iteration 1 is identical. With skipping, the remaining episodes draw random numbers in a different order, and the inner CEM's early stop checks the unsolved episodes. Without skipping it checks all 50.

Changes on `main`:

| File | Change | Effect on results |
|---|---|---|
| `models/dino.py` | Pin the DINOv2 torch.hub code to `85a2460` (Python 3.9, upstream issue #25) | none (identical features) |
| `env/deformable_env/.../flex_env.py` | Call `pyflex.init()` once per process, because several envs segfaulted | none |
| `train.py` | Also write epoch metrics to `epoch_logs.jsonl`, for runs without wandb | none |
| `planning/evaluator.py` | Evaluation videos: panel labels, end at the last executed frame, last frame shown for 3 s | videos only |
| `plan.py`, `env/pusht/goal_outline.py` | PushT: outline the goal block pose on plots/videos | plots/videos only (`logs.json` identical) |
| `plan.py`, `env/pointmaze/goal_marker.py` | PointMaze: ring of the success radius at the goal position on plots/videos | plots/videos only (`logs.json` identical) |

Protocol choices that differ from upstream defaults, such as the MPC iteration caps, are listed in [SETTINGS.md §6](repro/SETTINGS.md).

### License

Code is MIT like upstream ([LICENSE](LICENSE), © gaoyuezhou). `repro/` and our changes are MIT as well. Datasets and released checkpoints are from the authors' [OSF project](https://osf.io/bmw48/?view_only=a56a296ce3b24cceaf408383a175ce28) and are not redistributed here. Our trained weights are not redistributed either. The upstream README is kept as [README_upstream.md](README_upstream.md). Repository conventions are in [AGENTS.md](AGENTS.md) (Korean).
