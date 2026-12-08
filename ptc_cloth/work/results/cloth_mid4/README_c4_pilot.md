# C4 cloth-mid4 pilot and numerical diagnostics

This branch adds a small CPU runner for the existing C4 model. The original PT-C route is unchanged. C4 still uses a query-anchored rank-3 local quadratic chart, 24 training neighbors, ridge 0.001, four observed frames, and **two fixed RK4 substeps** on the unit path interval. The q head sets the path; corrected p is an independent state transported along it. No Christoffel clipping, damping, fallback, step-size adaptation, or objective change. See `../lc6_patch/c4_vendor/scene_physics/` for `research/covariant_geometry.py` (`QuadraticChart`, `TrainingLatentGeometry`), `research/covariant_transport.py` and `baselines/ptc_geometry_coupled.py`.

## Install and test

Use Python 3.12 and the CPU package pins. From a fresh checkout of this branch:

```bash
SRC="$PWD"
RECIPE="$SRC/ptc_cloth/work/results/cloth_mid4"
python3.12 -m venv .venv
source .venv/bin/activate
# On Linux use the CPU PyTorch wheel; on macOS omit this line.
# python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r "$RECIPE/c4_pilot_requirements.txt"

export DINO_WORK="$SRC/../c4-work"
git -C "$SRC" cat-file -e '11ba48858e7c437bd66448fb1e4f99975c71ca9e^{commit}' ||
  git -C "$SRC" fetch origin 11ba48858e7c437bd66448fb1e4f99975c71ca9e
mkdir -p "$DINO_WORK"
git -C "$SRC" worktree add --detach "$DINO_WORK/thread0-clothsize" 11ba48858e7c437bd66448fb1e4f99975c71ca9e
cp -a "$SRC/ptc_cloth/work/." "$DINO_WORK/"
git clone https://github.com/rominay/LeHami.git "$DINO_WORK/lehami"
git -C "$DINO_WORK/lehami" checkout --detach f90a3b1c405793616e286529a6f5533d70e4c91e

export C4_SMOKE_DINO="$DINO_WORK/thread0-clothsize" C4_SMOKE_LEHAMI="$DINO_WORK/lehami"
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 python -B -m pytest -q \
  "$SRC/ptc_cloth/work/results/lc6_patch/tests/c4_pilot" \
  "$SRC/ptc_cloth/work/results/lc6_patch/tests/test_lc6p_c4_stability.py" \
  "$SRC/ptc_cloth/work/results/lc6_patch/tests/test_lc6p_c4_bank.py" \
  "$SRC/ptc_cloth/work/results/lc6_patch/tests/test_lc6p_c4_compare.py" \
  "$SRC/ptc_cloth/work/results/lc6_patch/tests/test_lc6p_c4_integration.py"
```

The DINO-WM checkout supplies the native ViT backbone; the runner consumes frozen DINOv2 tokens from disk and never loads the vision encoder or an RGB decoder. The two pinned source checkouts are sufficient for the tests; no cloth data or weights are required for them.

## Run the small config on native cloth-mid4 tokens

Stage the original mid4 cache, training actions, token stats, `evaltok`, `counts.npz` and `eval_sets.h5` in the native `DINO_WORK` layout described in [Issue #14](https://github.com/jongmin-s-multicore/thread0/issues/14); confirm original dataset and action provenance before treating the results as native. The runner reads the cache in place. It selects the first two eligible start-0 training episodes per configured size, the next episode per size for validation, and two episodes per configured evaluation set in the native verified order, including `pr420/a420` (4.2×). Only the 8 training episodes contribute to chart fitting. With seed 0 and batch 1 the pilot uses the original 16 + 112 update learning-rate phases without resetting AdamW. This cache-based cohort is a smoke, not necessarily the historical pilot cohort or a full-scale OOD result.

Validation episodes are held out of the optimizer and chart bank, not the original global mid4 normalization. This preserves the native preprocessing and is not an independent normalization holdout.

```bash
MID4="$DINO_WORK/results/cloth_mid4"
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 python -I "$MID4/m4_c4_pilot.py" \
  --config "$MID4/c4_pilot_mid4.json" --work-root "$DINO_WORK" \
  --out "$DINO_WORK/runs/cloth_mid4/c4-pilot"
```

The output holds a CPU C4 checkpoint, loss history, per-episode teacher and open-loop forecast errors, input/implementation identities, and separate numerical diagnostics. Use a new `--out` directory for each run. This is not the 61,170-update launcher (see [full native port](README_c4_port.md)).

## Reproduce the historical 128-update pilot

Run the same command with a fresh output directory and `--token-bundle "$PILOT_TOKENS" --reference-checkpoint "$PILOT_C4_WEIGHTS"`, pointing to the exact historical input bundle and update-128 reference from the maintainer. No training state is loaded from the reference. The NPZ must be non-pickled: Unicode `ids` and `splits` in original order, `q` float32 `[N,13,75264]` (normalized tokens, patch-major/channel-last), `actions` float32 `[N,13,30]` (five normalized 6D rows per step), with the original 8 train / 4 validation / 8 test episode identities. Use `train` and `validation` as the first two role labels; preserve the original test labels. The reference check compares each trained tensor, not the serialization bytes. Exact equality is a same-stack check, not guaranteed across Torch versions and CPU architectures. The historical token bundle and model weights are **not** in Git; a newly selected cache subset is not an exact replay. No RGB scores are reproduced by this token-only runner.

## Numerical diagnostics

`diagnostics_validation_{000,016,064,128}.json` records the same held-out validation clip at each checkpoint, even if a later update fails. `diagnostics.json` includes those rows and the final test diagnostics. Neither path changes the rollout used for training.

- **RK4 step halving:** compare endpoint q and p for `h=1/2` vs `h=1/4`, with the same chart, corrected p and head outputs. `dt_halving_*` refers to the unit path interval, not original frame time. The finer path is diagnostic only.
- **Metric conditioning:** report condition number of `G=JᵀJ` and the smallest eigenvalue over the same coarse RK4 stages and endpoint; not the design matrix condition number of the fit. Large condition numbers or small minimum eigenvalues can make the metric solve sensitive.
- **Geodesic speed:** measure `||Jη||` at start and endpoint of the same path. This is path speed in latent coordinates, not physical velocity or a claim about internal p.
- **Transport norm:** compare `||Jw||` at the start **after** the learned correction with its transported norm at the endpoint; do not compare across chart changes or treat `p=dq/dt`. Zero inputs are handled separately from relative drift.

Treat nonfinite stages as failures rather than modifying Γ. Retain the diagnostic values, plus the bank/episode identities, when judging the same-seed A/C4 differences on held-out cloth splits.
