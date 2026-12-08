# PT-C on cloth sizes: does a token predictor keep an out-of-range cloth size better than DINO-WM?

A cloth (FleX, the `cloth_sim` data of this repository) is moved by an arm. The world models are trained on some cloth sizes and are asked to roll out cloths of sizes they did not see. DINO-WM's predictor tends to move the predicted cloth size back toward the training range. PT-C is a predictor on the same frozen DINOv2 patch tokens: each of the 196 tokens is a state q with a momentum p, and a free-form transformer predicts the change (dq, dp). This folder holds the code, the reports and the design and result documents of the PT-C line of experiments.

## Experiments

| Folder in `docs/` | Question | Main verdict (the words of its `result.md`) |
|---|---|---|
| `20261130_lc6_patch` (LC6-patch) | Which predictor form on the 196 patch tokens passes the in-range gate when trained on nine sizes (0.26 to 2.48)? Hamiltonian forms A and B, free form C; patch (PT) and mean-token (PV) inputs | H-gate: false; the Hamiltonian forms PT-A and PT-B do not pass the in-range gate. H-form: true; of the six arms only PT-C passes the gate (10 of 10 run-checkpoints) (result.md 3) |
| `20261202_ptc_recipe_split` (recipe split) | Does PT-C's self-fed 7-step loss, or its (q, p) input, explain its behaviour at 0.10x? | H-loss: false (three seeds), in the opposite direction: with teacher forcing the 0.10x cloth keeps its size better. H-p: true, one seed (preliminary) (result.md 1) |
| `20261206_cloth_mid4_ptc` (mid4, seed 0) | Trained on four sizes (0.60, 0.80, 1.25, 1.60), does PT-C keep the out-of-range sizes better than DINO-WM trained on the same four? | H-mid4: undecided; only one of the two sizes (2.48x) is marked "PT-C better" (result.md 1) |
| `20261207_cloth_mid4_followup` (mid4 follow-up) | The same with PT-C seeds 1 and 2; and a row M (DINO-WM's ViT predictor trained the PT-C way) to split the gain into the training recipe and the form | H-big: true (two seeds; seed 0 points the same way) (result.md 1.1). H-share: undecided (three seeds) (result.md 3.1) |
| same folder, Part 3 (mid2) | Both rows trained on two sizes (0.80, 1.25), and the difference across 9 → 4 → 2 training sizes | No verdict; description only (result.md 7–9). The direction differs by step and size (see the root README) |

The quantity is u: for an out-of-range size, the part of the size difference (in log cloth pixels, rollout steps 4 to 12, a shared decoder) that the rollout moves back toward the training range, divided by that difference. u = 0 keeps the size, u = 1 moves it all the way to the edge of the range. D = u(DINO-WM) − u(PT-C); a positive D means PT-C keeps the size better. For mid4 and the follow-up, "PT-C better" needs D ≥ 0.10, a bootstrap band above 0 (10,000 episode resamples) and PT-C's u below every base seed value (mid4 design 6.2); the other designs use their own thresholds (see each design.md).

The full tables are in the reports below and in each `result.md`.

## Reports

| Folder in `reports/` | Report | Made by |
|---|---|---|
| `lc6_patch_stage3/` | LC6-patch gates, out-of-range quantities, hypothesis marks (`lc6p_values.json`, `lc6p_tables.md`) | `work/results/lc6_patch/lc6p_report.py` |
| `ptc_recipe_split/` | recipe split (`rs_v4_values.json`, `rs_v4_tables.md`) | `work/results/ptc_split/rs_report_v4.py` |
| `cloth_mid4/` | mid4 seed 0 (`m4_values.json`, `m4_tables.md`) | `work/results/cloth_mid4/m4_report.py` |
| `cloth_mid4_followup_part1/` | follow-up Part 1: C seeds 0 to 2 against the base (`m4f1_values.json`, `m4f1_tables.md`) | `work/results/cloth_mid4/m4_report_f_p1.py` |
| `cloth_mid4_followup/` | follow-up Parts 1 and 2: C and M, D_way and D_form, H-share (`m4f_values.json`, `m4f_tables.md`) | `work/results/cloth_mid4/m4_report_f.py` |
| `cloth_mid2/` | follow-up Part 3: inside mid2 and Δg across 9 → 4 → 2 (`m2_values.json`, `m2_tables.md`) | `work/results/cloth_mid2/m2_report_v2.py` |

In the reports and in `docs/`, the machine's working folder is written as `$DINO_WORK`. In `docs/20261202_ptc_recipe_split/design.md` section 3, two host names were replaced by "two lab RTX 3060 hosts". Nothing else was changed.

## Code

`work/` mirrors the layout under one working folder, `$DINO_WORK`. The code is the code that produced the results, copied byte for byte. Each folder has `SHA256SUMS_*` files, the `README_*.md` of each version and the tests (`tests/`, CPU).

| Path | Content |
|---|---|
| `work/results/lc6_patch/` | LC6-patch: evaluation tokens and the shared decoder pair (stage 0), the six arms and their training (`lc6p_models.py`, `lc6p_train.py`, stage 1), evaluation and report (stage 3), videos |
| `work/results/ptc_split/` | recipe split: teacher-forcing arms R-TF and R-TF-q (`rs_models.py`, `rs_train.py`, `rs_eval.py`, `rs_report_v4.py`), videos code |
| `work/results/cloth_mid4/` | mid4: inputs (`m4_prep.py`), PT-C training on the mid4 list (`m4_train.py`, seed argument `m4_train_v2.py`), DINO-WM mid4 read again (`m4_dino_eval.py`), the row M (`m4_mmodel_v2.py`, `m4_mtrain_v2.py`, `m4_meval.py`), reports, videos, run scripts |
| `work/results/cloth_mid2/` | Part 3: the mid2 inputs chosen from the mid4 cache (`m2_prep.py`), the B-mid2 command and checks (`m2_checks.py`), B-mid2 merge and evaluation (`m2_dino_eval.py`), the report (`m2_report_v2.py`; `m2_report.py` is version 1), videos, run scripts (`run_m2_c.sh`, `run_m2_b.sh`, `run_m2_eval_v2.sh`) |
| `work/results/ptc_mech/` | PT-C mechanism (design `20261208_ptc_mechanism`), training code of the rows so far: E5 (DINO-WM with history 4, `pm_e5.py`; tokens from a disk file, `pm_e5_mm.py`; on a larger outside card, `pm_e5_out.py` and `run_pm_e5_outside.sh`, see [OUTSIDE_RUNS.md](OUTSIDE_RUNS.md)), E3 (PT-C without p, `pm_e3.py`), F2a and F2b (PT-B with a velocity-dependent force, `pm_f2.py`); the inputs E5 reads are in `work/runs/` (the slim checkpoint and the mid4 training list); the design is [docs/20261208_ptc_mechanism/design.md](docs/20261208_ptc_mechanism/design.md) |
| `work/results/…` (other folders) | files the code above imports: `lehami_cloth/` (sets, evaluation, analysis; `lc_convert.py` and `lc_prep.py` make the frame files and the real pixel counts from the data), `lehami_lcfs/`, `lehami_phyworld/lh_common.py` (the loss), `video_tools/`, `size_dynamics/videos_onestep/`, `lehami_diss/dh_models.py` (the base of F2), `lab/size_law/`, `lab/fixed_token/`, `colab_seeds/`, `rollout_quality/`, `uwm_jepa_phyworld/common.py`, `phyworld/` |
| `work/runs/lab/size_law/train/out/` | the nine-size training list (`train_cloth_sim_h1f5_all9lr_split.json`), read by `lehami_cloth/lc_convert.py` |
| `work/thread0-clothsize/` | the DINO-WM files the code needs that differ from `main` or are not on it (branch `hanbin5/cloth-size-exp`, not pushed: commit `c082eb6` plus its uncommitted changes to `repro/colab/predictor_long.py` and `predictor_multi.py`, and `repro/eval/cloth_size_eval2.py`; `repro/colab/ckpt_tools.py` merges the trained DINO-WM states into evaluation checkpoints) |

Notes on the copied files:

- `SHA256SUMS_stage3` and `SHA256SUMS_stage3_v2` in `lc6_patch/` list older versions of `lc6p_report.py`, its test and its README; `SHA256SUMS_stage3_v3` is the version that made the report.
- Some files have the machine's working folder written in them; see [Paths](#paths).
- `lehami_diss/` holds only `dh_models.py` (the base of F2). Its `SHA256SUMS` also lists the other files of that folder; check the copy with `SHA256SUMS_branch` (or `sha256sum -c --ignore-missing SHA256SUMS`).
- `lehami_phyworld/lh_common.py` imports LeWM modules (`jepa`, `module`, `stable_pretraining`) only in functions the cloth code does not call.

## Setup

1. `export DINO_WORK=<a working folder>` and copy `work/results` into `$DINO_WORK/results`.
2. DINO-WM code: check out `main` of this repository as `$DINO_WORK/thread0-clothsize`, then copy `work/thread0-clothsize/*` over it. Make the DINO-WM environment as in `repro/README.md` (`$DINO_WORK/envs/dino_wm`, torch 2.3.0+cu121). Every script sources `thread0-clothsize/repro/env.sh`.
3. LeHami: clone [rominay/LeHami](https://github.com/rominay/LeHami) at commit `f90a3b1` into `$DINO_WORK/lehami` (Apache-2.0; not copied here). `lc6p_models.py` imports its `ham_flow.py`.
4. Data and stored files are not in this branch. They are on Hugging Face; [Stored files](#stored-files-on-hugging-face) says where to put them.
   - The training data of the size runs is the dataset [hanbin5/cloth-sim](https://huggingface.co/datasets/hanbin5/cloth-sim), at `$DATASET_DIR/cloth_sim`.
   - The evaluation sets outside its nine sizes (`cloth_sim_ladder`, `cloth_sim_pairs`, `cloth_sim_pairs_42` of `lehami_cloth/lc_common.py`) are the dataset [hanbin5/cloth-sim-eval](https://huggingface.co/datasets/hanbin5/cloth-sim-eval).
   - The DINO-WM checkpoints of the nine-size and four-size runs (`$DINO_TRAIN/outputs/train_cloth_sim_h1f5_*`) are in [hanbin5/dino-wm-cloth-size](https://huggingface.co/hanbin5/dino-wm-cloth-size).
   - The PT-C, M, R-TF, R-TF-q and B-mid2 weights, the shared decoders, the token statistics, the real pixel counts and the evaluation outputs are in [hanbin5/ptc-cloth](https://huggingface.co/hanbin5/ptc-cloth).
   - The token caches (`data_ssd/lc6_patch`, `data_ssd/cloth_mid4`) are not stored. The scripts make them from the data.
   - `lehami_cloth/lc_convert.py` makes `data_ssd/lehami_cloth/all9_train.h5` (the frames of the nine-size training list). `lehami_cloth/lc_prep.py` then makes `data_ssd/lehami_cloth/eval_sets.h5` and `runs/lehami_cloth/prep/counts.npz` (the real cloth pixel counts; the file the reports read is stored as `eval_inputs/counts.npz`).

### Stored files on Hugging Face

Put the files at the paths the code reads. `$DINO_TRAIN` is `$DINO_WORK/train_runs` (`repro/env.sh`).

| Hugging Face | Local path |
|---|---|
| [hanbin5/ptc-cloth](https://huggingface.co/hanbin5/ptc-cloth): `lc6_patch/`, `ptc_split/PTTF_s1`, `PTTF_s2`, `PTTFQ_s1`, `PTTFQ_s2`, `cloth_mid4/`, `cloth_mid2/PTC_s0/` | `$DINO_WORK/train_runs/` and the same path, for example `lc6_patch/PTC_s0/` at `$DINO_WORK/train_runs/lc6_patch/PTC_s0/` |
| `cloth_mid2/B-mid2/outputs/<run>/` | `$DINO_TRAIN/outputs/<run>/` |
| `cloth_mid2/B-mid2/predictor_multi/` | `cmd.json` and `v_cmd_b2.json` at `$DINO_WORK/runs/cloth_mid2/b_train/`, the `.jsonl` log and the split file at `$DINO_WORK/runs/cloth_mid2/b_train/out/` |
| `stats/lc6_patch/` | `token_stats.npz` and its json at `$DINO_WORK/data_ssd/lc6_patch/`, `all9_train.json` at `$DINO_WORK/data_ssd/lehami_cloth/` |
| `stats/cloth_mid4/`, `stats/cloth_mid2/` | `$DINO_WORK/data_ssd/cloth_mid4/`, `$DINO_WORK/data_ssd/cloth_mid2/` |
| `eval_inputs/counts.npz` | `$DINO_WORK/runs/lehami_cloth/prep/counts.npz` |
| `eval_inputs/vread.npz`, `vread.json` | `$DINO_WORK/runs/lc6_patch/stage0/` |
| `eval/lehami_cloth/dino_all9lr.npz` | `$DINO_WORK/runs/lehami_cloth/eval/dino_all9lr.npz` |
| `eval/<folder>/` (the other folders) | `$DINO_WORK/runs/<folder>/`, for example `eval/cloth_mid4/eval/` at `$DINO_WORK/runs/cloth_mid4/eval/` |
| `ptc_split/seed0_colab_a100/` | a folder of its own. These runs were trained on a Colab VM (`PTC_s0` there is not the LC6-patch PT-C seed 0 of `lc6_patch/PTC_s0`). `rs_report_v4.py` takes the folders of seed 0 as arguments (`ptc_split/README_v4.md`) |
| [hanbin5/cloth-sim-eval](https://huggingface.co/datasets/hanbin5/cloth-sim-eval): `cloth_sim_ladder/`, `cloth_sim_pairs/`, `cloth_sim_pairs_42/` | `$DATASET_DIR/` and the same folder name |

With the evaluation outputs (`eval/`, `eval_inputs/`) at these paths, the report scripts make the reports without a GPU. The weights are needed only to run the evaluations again.

### Paths

- Most files set their working folder as `ROOT = LP_ROOT or DINO_WORK or <the folder two or three levels above the file>`. With `DINO_WORK` set (or the files at `$DINO_WORK/results/…`) nothing else is needed.
- `lehami_phyworld/lh_common.py` reads `LH_ROOT` (line 24); set `LH_ROOT=$DINO_WORK`.
- These files have the working folder written in the code and no variable or argument for it. Change the line to your `$DINO_WORK`, or make a link from that path to `$DINO_WORK`:
  - `results/lab/size_law/analyze_n3.py` line 31
  - `results/lab/size_law/n4_extra.py` line 28
  - `results/lab/size_law/large_42/ls_common.py` line 25
  - `results/lehami_cloth/lc_analyze.py` line 51
  - `results/lehami_cloth/lc_convert.py` line 28
  - `results/lehami_cloth/lc_eval.py` line 34
  - `results/lehami_cloth/lc_prep.py` line 30
  - `results/lehami_cloth/videos/make_cloth_videos.py` line 33
  - `results/uwm_jepa_phyworld/common.py` line 13
- Data paths written in the code: `results/lehami_cloth/lc_common.py` line 21 (`DATA`, the cloth data root), `results/lehami_cloth/lc_convert.py` line 34 (`DATA`, the `cloth_sim` folder), `results/cloth_mid4/m4_prep.py` line 53 (`CLOTH`), `results/lab/size_law/large_42/ls_common.py` line 30 (`OLD_PAIRS_ROOT`). `ls_common.py` line 31 reads `LS_PAIRS_ROOT`, `lab/fixed_token/ft_common.py` reads `FT_DATA` and `FT_ROOT`. `results/ptc_mech/pm_e5.py` line 39 (`DATA`, the data root) reads `PM_DATA`; `run_pm_e5_outside.sh` sets it from `DATASET_DIR`.
- `results/ptc_split/README_v4.md` line 92 and the usage lines of `lc_convert.py` (15, 16) and `lc_prep.py` (13) show the path only in example commands.
- The slim checkpoint `work/runs/cloth_size/slim/cloth_sim_slim.pt` keeps two paths of the machine in its config: `ckpt_base_path` (`/home/hanbin5/Research/machine/train_runs`) and the data path (`/data/dinowm/data/cloth_sim`). The trainer does not use them: the data root comes from the command (`predictor_long.remap`).
- The files were not changed, so that their sha256 stays the one the reports record.

## Runs

Each run script has its usage at the top. In order:

```bash
# LC6-patch (nine sizes): stage 0 (evaluation tokens, shared decoders, DINO-WM rows), stage 1 (training), stage 3 (evaluation, report)
bash $DINO_WORK/results/lc6_patch/run_stage0.sh
bash $DINO_WORK/results/lc6_patch/run_stage1_v3.sh   # one seed and card per call, see its header
bash $DINO_WORK/results/lc6_patch/run_stage3.sh
# mid4: inputs and PT-C seed 0, evaluation and report
bash $DINO_WORK/results/cloth_mid4/run_m4_stage1.sh
bash $DINO_WORK/results/cloth_mid4/run_m4_stage2.sh
# mid4 follow-up: PT-C seeds 1 and 2, the row M (checks once, then seeds 0 to 2), evaluation, reports, videos
bash $DINO_WORK/results/cloth_mid4/run_m4_c_seed.sh 1
bash $DINO_WORK/results/cloth_mid4/run_m4_m_seed_v2.sh checks
bash $DINO_WORK/results/cloth_mid4/run_m4_m_seed_v2.sh 0
bash $DINO_WORK/results/cloth_mid4/run_m4_f_eval.sh eval all
bash $DINO_WORK/results/cloth_mid4/run_m4_f_eval.sh report
python $DINO_WORK/results/cloth_mid4/m4_report_f_p1.py --part 1
# Part 3 (mid2): C-mid2 and B-mid2 training (GPU 1, RTX 3090), then merge, evaluation (RTX 3090 Ti), report, videos
bash $DINO_WORK/results/cloth_mid2/run_m2_c.sh
bash $DINO_WORK/results/cloth_mid2/run_m2_b.sh
bash $DINO_WORK/results/cloth_mid2/run_m2_eval_v2.sh merge
bash $DINO_WORK/results/cloth_mid2/run_m2_eval_v2.sh eval
bash $DINO_WORK/results/cloth_mid2/run_m2_eval_v2.sh report
```

The recipe split runs are described in `work/results/ptc_split/README_v4.md`.

### Training settings and GPU memory

| Row | Predictor | Batch, clip | Steps | Precision | Peak GPU memory (torch) | Card memory (nvidia-smi) | Time per step |
|---|---|---|---|---|---|---|---|
| PT-C (LC6-patch, mid4, follow-up) | free form C on 196 tokens (q, p) | 8, 13 frames (7 self-fed steps) | 61,170 | fp32 | 3.70 GiB | 4,501 MiB (mid4 seed 0, RTX 3090 Ti) | 0.154–0.165 s |
| M (follow-up) | DINO-WM's ViT predictor (19,964,562 parameters), PT-C's recipe | 8, 13 frames (7 self-fed steps) | 61,170 | fp32 | 3.62 GiB | – | 0.144–0.155 s |

The peak is `torch.cuda.max_memory_allocated` from the training logs (`gpu_peak_gib`). The time per step is the mean of the logs (RTX 3090 Ti and RTX 3090). DINO-WM mid4 was trained earlier with `repro/colab/predictor_multi.py` (batch 24, 61,875 steps, TF32 and bf16 autocast). This precision difference is part of D_way (base against M), not of D_form (M against PT-C) (follow-up result.md 3.5).

## Licenses of the sources

- `work/results/lehami_phyworld/lh_common.py` holds a modified copy of the loss of [rominay/LeHami](https://github.com/rominay/LeHami) (commit `f90a3b1`, Apache License 2.0). Its license and NOTICE are in `LICENSES/`.
- The PT-C models use LeHami's `ham_flow.py` from the clone (not copied).
- No license has been chosen for the other code.
