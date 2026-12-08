# LeHami predictors on PhyWorld parabola: do they keep an out-of-range velocity?

Checkpoints, evaluation outputs, the evaluation videos (converted from PhyWorld), reports and videos: [huggingface.co/hanbin5/lehami-phyworld](https://huggingface.co/hanbin5/lehami-phyworld)

A world model trained only on in-range data tends to predict out-of-range motion as if it were in range. On PhyWorld parabola (a red ball thrown horizontally; training velocities about 1.0 to 4.0 units/s), DINO-WM and LeWM predict a fast ball (true 5.25) at 3.0 to 4.0. This experiment asks whether the LeHami predictors (latent dynamics with a Hamiltonian structure, [rominay/LeHami](https://github.com/rominay/LeHami)) keep that velocity, and which encoder they need for it.

![Out-of-range table](../assets/lehami_ood_table.png)

One step: the velocity read from a predicted frame, given the real frames before it (mean over frames 4 to 12; true: in-range (ID) 2.50, slow 0.40, fast 5.25). Fast slope: the slope of the predicted on the true velocity inside the fast group. Grey rows did not pass the in-range gate, so their out-of-range class is not judged.

![Rollouts](../assets/lehami_rollout_grid.gif)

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

- LH-P. None of the six LeHami runs (arms A, B, C; seeds 0, 1) passed the in-range gate: arms A and B missed both gates, arm C missed gate 2.
- K2. With LeWM run1's encoder as the start, arms A and B pass the gate in both seeds and follow the fast velocity. Arm C was run with seed 0 only and missed gate 2. Training did not erase what LeWM's encoder held: in all three arms the CLS token still reads the ball position (x R² ≥ 0.95) and passes the in-range slope check (H-K2a refuted, H-K2b supported).
- K5. With that encoder frozen, B follows and A is between in both seeds. The paired bootstrap of the fast one step, B − A (videos, 10,000 resamples, 95 %), is 0.740 [0.589, 0.893] in seed 0 and 1.053 [0.886, 1.228] in seed 1, so B keeps more of the velocity than A (H-K5b supported). Two or more arms pass the gate (H-K5a supported).
- K6. The LeHami predictors on DINO-WM's encoder: frozen DINOv2 ViT-S/14 features (the CLS token or the mean of the 196 patch tokens) go through a trained projector to q. Arm B is between with both inputs in both seeds. Arm A is pulled with the patch mean and misses gate 2 with CLS in both seeds. Three of the four arms pass the gate in both seeds (H-K6a supported). Both B arms pass and are between in both seeds (neither follows nor is pulled), so H-K6b is not decided. The K0 readout reproduced the stored evaluation of all eight runs, so all are counted. On the same CLS features the LeWM predictor gives 1.93, 1.68, 1.67 (three seeds).
- K0. The CLS readout of the LH-P encoders: H-K0a supported, H-K0b refuted.
- What this shows: on this data the LeHami predictors keep an out-of-range velocity when they sit on an encoder that LeWM trained on the same data; trained from scratch together they do not pass the in-range gate. On DINO-WM's frozen DINOv2 they keep part of it: arm B is between (4.44 to 4.69), above DINO-WM (4.00) and the LeWM predictor on the frozen DINOv2 CLS features (1.67 to 1.93). It is one dataset, two seeds per arm (one for arm C in K2 and K5, none in K6), and a probe reading.

The reports these numbers come from are in `reports/` (also on Hugging Face). They were checked by recomputing the values with independent code before release.

| Report | Content |
|---|---|
| `reports/report_step61170_s01/` | LH-P: six LeHami runs at step 61,170 next to LeWM runs 1-3 and DINO-WM; paired bootstrap B − A |
| `reports/k0_report_v2/` | K0: CLS against q readout of the LH-P encoders |
| `reports/k2_report_s01/` | K2: LeWM-initialised encoder, trained jointly |
| `reports/k5_report_s01/` | K5: LeWM encoder frozen |
| `reports/k6_report/` | K6: frozen DINOv2 (DINO-WM's encoder), CLS and patch-mean inputs, next to the DINO-WM row and the LeWM predictor on frozen DINOv2 CLS |
| `reports/k6_projector/` | K6 projector: Part 0 linear readouts of the stored K6 runs, Part 1 five projector variants (two seeds). Design and result files are in `design/` |

## Code

`work/` mirrors the layout under one working folder, `$DINO_WORK`:

| Path | Content |
|---|---|
| `work/results/lehami_phyworld/` | LeHami training (`train_lehami.py`, `lh_common.py`), evaluation (`eval_lehami.py`), K0 / K2 / K5 / K6 code and chains, reports, tests, `videos/make_videos.py` |
| `work/le-wm-phyworld/phyworld/` | LeWM-side PhyWorld scripts: data conversion (`convert_phyworld.py`), evaluation (`eval_phyworld.py`, `readout_cf.py`), the LeWM report |
| `work/le-wm-phyworld/config/train/data/phyworld_parabola.yaml` | the LeWM data config |
| `work/results/phyworld/make_report.py` | the DINO-WM PhyWorld measurement the reports import |
| `work/results/k6_projector/` | the K6 projector arms (training, evaluation, Part 0, report, chain, tests) |

The code is the one that produced the results; only the machine paths were replaced by `$DINO_WORK`.

### Setup

1. `export DINO_WORK=<a working folder>` and copy `work/*` into it.
2. LeWM: clone [jongmin-s-multicore/le-wm](https://github.com/jongmin-s-multicore/le-wm) into `$DINO_WORK/le-wm-phyworld`. `jepa.py`, `module.py`, `utils.py` and `train.py` are those of commit `8edfeb3`. LeWM was trained with `acwm/train_timed.py` of branch `hanbin5/acwm-phys` (commit `fdf8471`, the same four files). Make a Python environment for it as its README says (`$DINO_WORK/le-wm/.venv` in the scripts).
3. LeHami: clone [rominay/LeHami](https://github.com/rominay/LeHami) at commit `f90a3b1` into `$DINO_WORK/lehami` (Apache-2.0; not copied here).
4. Data: PhyWorld (Kang et al., ICML 2025), Hugging Face [magicr/phyworld](https://huggingface.co/datasets/magicr/phyworld) (CC BY 4.0), `id_ood_data/parabola_30K.hdf5` (training) and `parabola_eval.hdf5` (1,056 evaluation videos). The code reads both in the LeWM HDF5 layout at `$DINO_WORK/data_ssd/lewm_phyworld/parabola_{train,eval}.h5`. `work/le-wm-phyworld/phyworld/convert_phyworld.py` makes them (deterministic: the videos in sorted group order, 224 px frames, gzip level 1).
   - Evaluation: the converted file is on Hugging Face under `data/` (`parabola_eval.h5`, `parabola_eval.npz`). It is a changed copy of the source file under the same license; `data/README.md` there gives the changes and the hashes. Converting the source file again gives both files back byte for byte.
   - Training: not uploaded. Convert `parabola_30K.hdf5` with the same script.
5. To run K2 or K5 without training LeWM, put `checkpoints/lewm/run1/` from Hugging Face at `$DINO_WORK/train_runs/lewm_phyworld/home/checkpoints/lewm_phyworld_parabola/` (the chains' default encoder file).
6. The DINO-WM PhyWorld evaluation (`eval_step60000.npz`, the DINO-WM rows and the real-frame mask the reports use) is on Hugging Face under `eval/dinowm/`; put it at `$DINO_WORK/results/phyworld/main/eval_step60000.npz`.
7. K6 reads stored DINOv2 features, not frames: `$DINO_WORK/data_ssd/lewm_phyworld/dinov2_{train,eval}.npz` (keys `cls` and `patchmean`, float16, (videos, 32, 384), in the video order of the h5 files). `work/le-wm-phyworld/phyworld/frozen_dinov2.py extract` makes them with DINO-WM's DINOv2 (ViT-S/14, 224 px, the preprocessing of DINO-WM's `models/dino.py`; run it with the DINO-WM environment of this repository). The CLS runs check their standardisation against `results/lewm_phyworld/frozen_dinov2/run_s0/stats.npz`, and the K6 report reads the evaluations of the LeWM predictor on frozen DINOv2 CLS from `results/lewm_phyworld/frozen_dinov2/eval/`. Both are on Hugging Face (`checkpoints/frozen_dinov2/`, `eval/frozen_dinov2/`).

### Runs

```bash
# LeWM (PhyWorld recipe: ViT-tiny, 192-d, history 3, SIGReg 0.09, batch 128, bf16, lr 5e-5, frameskip 1, 10 epochs)
cd $DINO_WORK/le-wm-phyworld && python acwm/train_timed.py data=phyworld_parabola output_model_name=lewm_phyworld_parabola subdir=lewm_phyworld_parabola trainer.max_epochs=10
# LH-P: one arm and seed, 61,170 steps, checkpoints at 30,000 and 61,170
bash $DINO_WORK/results/lehami_phyworld/chain_lehami.sh A 0
# K2 (LeWM run1 encoder as the start) and K5 (frozen)
bash $DINO_WORK/results/lehami_phyworld/chain_k2.sh A 0
bash $DINO_WORK/results/lehami_phyworld/chain_k5.sh B 0
# K6 (frozen DINOv2 features; input cls or patchmean, arm A or B, seed)
bash $DINO_WORK/results/lehami_phyworld/chain_k6.sh patchmean B 0
```

Each chain runs a start check, a speed bench, the training, the evaluation of both checkpoints and the K0 readout. The reports: `report_lehami.py`, `k0_table.py`, `k2_report.py`, `k5_report.py`, `k6_report.py` (their usage lines are at the top of each file). Tests: `test_*.py` (CPU).

### K6 code

`k6_common.py`, `train_k6.py`, `eval_k6.py`, `k6_k0.py`, `k6_report.py`, `chain_k6.sh`, `test_k6.py`. They import the LH-P, K0 and K2 code unchanged (`lh_common.py`, `eval_lehami.py`, `report_lehami.py`, `k0_readout.py`, `k0_table.py`, `k2_report.py`, and the LeWM-side `eval_phyworld.py`, `readout_cf.py`, `make_report.py`). The K6 runs used a later local copy of `lh_common.py`; it differs from the one here only by functions added for a separate cloth experiment, which the K6 code does not call.

- Input. The stored feature, standardised per dimension with the mean and population std over every frame of the training videos (float64 sums, then float32), goes where `lehami_loss` takes a frame; the encoder is the identity, so q = projector(feature). The stats are written to the run folder (`stats.npz`). For CLS they equal those of `frozen_dinov2/run_s0` bit for bit (a start check).
- Model. Built by `lh_common.build_model`'s rule with a 384-wide projector input: the seed is set, the ViT-tiny is built and dropped (so the random numbers are drawn in the same order), then projector (384 → 2048 → 96), action encoder and predictor. Arms A and B and both inputs of one seed start from the same projector.
- Training. As K5: loss Eq. 5 with 8 steps and SIGReg 0.25 on q, zero action, AdamW lr 5e-5 and weight decay 1e-3, 611 warm-up steps then cosine, 61,170 steps, batch 32 clips of 14 frames, the same clip split and order as K5 for a seed. `config.json` records the keys that differ from K5's config (`recipe_vs_k5`) and the start checks (clip index, the first three batches against the features read directly, the CLS stats).
- Evaluation. As `eval_lehami.py` (one step from real frames t−4 to t−1, rollout from real frames 0 to 3, the same probes and cross-fit); the real q comes from the stored feature. Steps 30,000 and 61,170 are evaluated; 61,170 is judged.
- K0 readout. `k6_k0.py` reads q (96) and the standardised input (384) as K0 does; `--input-only` reads the input alone (no checkpoint). The K6 report compares the re-read q with each run's evaluation file; a run that does not reproduce at step 61,170 is not counted in H-K6a and H-K6b.
- Report. Gate, class and arm result are the LH-P functions. The DINO-WM row is the LH-P report's. The LeWM predictor on frozen DINOv2 CLS rows are built the way the LH-P report builds the LeWM rows from stored files only (one step at frames 4 to 12, the stored rollout from frames 0 to 2).

### K6 projector code

`work/results/k6_projector/`: `kp_models.py`, `kp_train.py`, `kp_eval.py`, `kp_part0.py`, `kp_report.py`, `kp_chain.sh`, `tests/`. They run the K6 code (`train_k6.main`, `eval_k6.main`) and change only the model building and the SIGReg weight for the arm; the K6 and LH-P files are imported unchanged. Its `README.md` (Korean) gives the definitions. `SHA256SUMS` there and `SHA256SUMS_k6` list the hashes of these public copies.

## Licenses of the sources

- `work/results/lehami_phyworld/lh_common.py` holds a modified copy of the loss of [rominay/LeHami](https://github.com/rominay/LeHami) (commit `f90a3b1`, Apache License 2.0, Copyright 2026 Romina Yalovetzky, Randall Balestriero, and Yann LeCun). Its license and NOTICE are in `LICENSES/`, and a notice comment at the top of the file says what was changed.
- LeWM: [le-wm](https://github.com/jongmin-s-multicore/le-wm), MIT License (`LICENSES/le-wm-LICENSE-MIT.txt`). The scripts in `work/le-wm-phyworld/phyworld/` were written for this experiment.
- PhyWorld data: [magicr/phyworld](https://huggingface.co/datasets/magicr/phyworld), CC BY 4.0. The converted evaluation videos on Hugging Face (`data/`) are a changed copy under the same license. The training videos are not included.
- No license has been chosen for the other code, the checkpoints and the evaluation files.

## Hugging Face contents

| Folder | Content |
|---|---|
| `checkpoints/lehami/<run>/` | config, training log, weights at steps 30,000 and 61,170 for the 16 runs (LH-P 6, K2 5, K5 5) |
| `checkpoints/lewm/run{1,2,3}/` | LeWM PhyWorld weights after 10 epochs (run1 is the K2 / K5 encoder source) |
| `eval/<run>/eval_step61170/` | evaluation of the judged checkpoint (latents, readouts, cross-fit probes) |
| `eval/k0`, `eval/k2_k0`, `eval/k5_k0` | the K0 readouts (json) |
| `eval/lewm_reeval/`, `eval/dinowm/` | LeWM re-evaluated with the context frames 1-3 (report rows), the DINO-WM evaluation |
| `reports/`, `videos/` | the reports and the five-panel rollout videos (also at half speed) |
| Part 2 (uploaded later) | the step-30,000 evaluations and the K0 readout arrays (3.81 GB) |
| `data/` (Part 3) | the 1,056 evaluation videos converted from PhyWorld (`parabola_eval.h5`, `.npz`, 118 MB), with `data/README.md` (source, CC BY 4.0, changes, hashes) |
| K6 projector (uploading) | `checkpoints/k6_projector/kp_<arm>_s<seed>/` (config, log, `stats.npz`, `kp_done.json`, weights at 30,000 and 61,170), `eval/k6_projector/kp_<arm>_s<seed>/eval_step61170/` (json), `reports/k6_projector/` |
| K6 seed 2 (uploading) | `checkpoints/lehami/k6_{cls_armB,mean_armA,mean_armB}_s2/`, `eval/k6_*_s2/eval_step{30000,61170}/`, `eval/k6_k0/` (seed-2 K0 json) |
| K6 (Part 4) | `checkpoints/lehami/k6_{cls,mean}_arm{A,B}_s{0,1}/` (config, log, `stats.npz`, weights at 30,000 and 61,170), `eval/k6_*/eval_step{30000,61170}/`, `eval/k6_k0/` (K0 readouts, json), `reports/k6_report/`, `videos_7panel/` (the seven-panel rollout videos, also at half speed), `checkpoints/frozen_dinov2/` and `eval/frozen_dinov2/` (the LeWM predictor on frozen DINOv2 CLS, three seeds) |

Paths inside the json files read `$DINO_WORK/...`.
