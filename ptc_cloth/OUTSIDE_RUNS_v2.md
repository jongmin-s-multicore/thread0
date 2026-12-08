# Running more PT-C mechanism rows on a larger GPU (second page)

This page adds six rows to [OUTSIDE_RUNS.md](OUTSIDE_RUNS.md), which covers E5. The rules are those of sections 20, 44 and 45 of the design, [docs/20261208_ptc_mechanism/design.md](docs/20261208_ptc_mechanism/design.md). If this page and the design differ, the design holds.

## Rows and order

Train one row at a time, in this order. Start a row only after the one before it has finished and been uploaded.

| Order | Row | Seed | What it is | Time (estimate) |
|---|---|---|---|---|
| 1 | F2c | 0 | PT-B with a velocity-squared force whose size is limited (design 37) | 12–17 h |
| 2 | LG | 0 | a token Lagrangian with a learned mass (DeLaN form, design 34) | 30–55 h on an RTX 3090; less on this card |
| 3 | T1q8 | 0 | PT-B with a position force and m substeps per frame (design 16) | 24–48 h |
| 4 | T1p8 | 0 | as T1q8, with the force of F2a; uses T1q8's m | 24–48 h |
| 5 | E3 | 1 | the second seed of E3 | about as long as PT-C |
| 6 | E6 | 1 | the second seed of E6 | about as long as PT-C |

For F2c, we write in the issue which devices to use (`1,2` or `1,2,3`). If F2c is not ready when the card is free, start LG first. Tell us in the issue which order you used.

## Setup

1. Do the Setup of [OUTSIDE_RUNS.md](OUTSIDE_RUNS.md) (clone, `DINO_WORK`, `thread0-clothsize`, Python, `DATASET_DIR`, `TORCH_HOME`). You can use the same folders as for E5.
2. Clone LeHami as the Setup section of `ptc_cloth/README.md` says (commit `f90a3b1` into `$DINO_WORK/lehami`). The PT-B rows use its `ham_flow.py`.
3. Copy the files this page needs. They are this machine's mid4 inputs and the reference files of the checks:
   ```
   cp -r thread0/ptc_cloth/work/outside_refs $DINO_WORK/
   cp -r thread0/ptc_cloth/work/results/. $DINO_WORK/results/
   ```
   Copy them as they are. The scripts check their sha256.

The first run of any row makes the mid4 token cache once, in `$DINO_WORK/data_ssd/cloth_mid4` (about 37 GB, a few minutes on this card). The episode list, the actions and the standardization statistics come from `outside_refs`. Only the DINOv2 tokens are computed on your card.

## Command

One card, chosen with `CUDA_VISIBLE_DEVICES`:

```
DINO_WORK=$DINO_WORK DATASET_DIR=$DATASET_DIR PM_PY=$(which python) RUN_ID=<your short id> CUDA_VISIBLE_DEVICES=0 \
  bash $DINO_WORK/results/ptc_mech/run_pm_outside_v2.sh <ROW> 2>&1 | tee -a $DINO_WORK/runs/ptc_mech/outside_<ROW>.log
```

For F2c, add the devices after the row: `run_pm_outside_v2.sh F2c 1,2`. `RUN_ID` may hold letters, digits, `-` and `_` only. Do not use your e-mail address.

What the script does for a row:

1. It checks the sha256 of the code and the copied files, that the data is there, and that one card is visible.
2. It makes the mid4 token cache if it is not there yet (shared by all rows).
3. It runs the row's CPU checks.
4. It runs the row's benchmark on your card. LG chooses its rank r (16, 4 or 0) and T1q8 its substep count m (8, 4 or 2) as the first value whose full training fits in 48 hours. T1p8 uses T1q8's m.
5. It trains. As soon as the run's `config.json` is written, the script compares it with our reference. If they differ in a field that must not change, it stops the training.
6. It packs the files to send into `$DINO_WORK/upload/runs/<ROW>_s<seed>_<card>_<RUN_ID>/`.

If the script stops, the reason is in `$DINO_WORK/runs/ptc_mech/<row in lower case>_s<seed>/OUT_FAILED`. Started again, it skips the steps that are done and resumes the training from its last saved state. If the benchmark rule leaves no value (`OUT_SKIPPED`), tell us in the issue.

## What must not change

- the seed of the row (above)
- batch 8 on one card, clips of 13 frames, frameskip 5
- 61,170 steps, checkpoints at 53,014, 55,053, 57,092, 59,131 and 61,170 steps
- precision: float32 with TF32 off. The script turns TF32 off for matrix products and cuDNN and records it in `precision.json`
- the training list: the 3,800 mid4 episodes, in the order of `outside_refs/index.json`
- the actions and the standardization statistics in `outside_refs`
- learning rate and its schedule, gradient clip, dropout
- the code: the files listed in `results/ptc_mech/SHA256SUMS_pm_outside`, `SHA256SUMS_pm_outside_v2` and the row's `SHA256SUMS_*`

What may change: the card, torch and CUDA versions, and the number of data workers. The run records them.

If the training stops with a non-finite loss, the script does not start it again. It writes `status.json` and still packs the files. Send them: a stopped run is a result for us.

## What to send back

The upload folder holds:

| File | Content |
|---|---|
| `weights_step53014.pt` … `weights_step61170.pt` | the five checkpoints (not when the run stopped with a non-finite loss) |
| `config.json`, `log.jsonl`, `mid4_inputs.json` | the run's settings, log and inputs |
| `outside_cache.json`, `token_sample.npz` | how the token cache was made, and the tokens of 8 frames for our check |
| `runs/` | the row's checks, benchmarks, `r.json` or `m.json` or `devices.json` and `f2c_vbench.json` (F2c), `c.json` (F2c), `early.json`, `precision.json`, `run.json`, `status.json` if it stopped |
| `env.txt` | Python, torch, CUDA, cuDNN, card names and memory, driver |
| `SHA256SUMS` | sha256 of every file above |

In the text files the script writes your folders as `$DINO_WORK`, `$DATASET_DIR` and `$HOME`. Before you upload, open the text files and check that they hold no token, e-mail address or path of yours.

Upload the folder as [OUTSIDE_RUNS.md](OUTSIDE_RUNS.md) says (a pull request on `hanbin5/ptc-mech-runs` with `path_in_repo='runs/<folder name>'`, or your own public repository), and write in the issue only where the files are and the sha256 of `SHA256SUMS`.

## What we check when the files arrive

- `config.json` and `mid4_inputs.json` against our reference run: only the row's own fields, your paths, the time and the card may differ (V-out-recipe)
- the token sample within 1e-2 (relative) of our tokens of the same frames (V-out-token)
- the checkpoints load into our evaluation and the log has no non-finite value (V-out-ckpt)

We evaluate every row on our RTX 3090 Ti. The card you used is kept in the run records only.
