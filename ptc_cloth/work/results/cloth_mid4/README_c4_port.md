# C4 mode for native PT-C-mid4

Use Python 3.10 or newer for C4 (the pinned solver uses `zip(strict=True)`); use the same Python/PyTorch stack for the comparison.

The historical A checkpoint must have its original `config.json` and `mid4_inputs.json` alongside the weights for matched comparison. The port will not infer a missing action-mapping receipt from the current cache.
This port is based on native `thread0` commit `9ffa169c9aaae8a485bdae666254d63c065ae591`. The original route still uses `--kind PT --arm C` (Euclidean updates). Add `--c4` to train the geometric variant. C4 starts with the same seeded Transformer and action encoder, retains the original q/p heads and native loss, and replaces only phase initialization and state evolution. The geometric code under `../lc6_patch/c4_vendor/` is copied byte-for-byte from the validated pilot.

## Inputs and geometry

Use the native mid4 setup and verified original token/action/normalization archives. `m4_train.py` and `m4_eval.py` use the usual mid4 paths under `DINO_WORK` (or the native `M4_*` overrides). The C4 bank opens this same cache read-only. It uses rows of actual optimization clips and removes all episodes touched by the native internal validation clips, before any smoke-only truncation of validation. The input and row manifest determines bank identity; training, resume and evaluation reconstruct it from the current native asset layout. C4 uses 24 neighbors, rank 3, ridge 0.001 and two shared RK4 substeps. No validation/test observation or future frame is inserted into the bank or used as a chart query for a predicted state.

The exact search streams normalized cache chunks on CPU, retaining only the best neighbors and fetching a small neighborhood to fit the chart. This bounds memory, not full-scale throughput. Profile wall time and device memory on authenticated assets before launching the 61,170-update recipe; the CPU fixtures are not performance estimates. Compare the geometry path only to the original native model's score on the same frames. C4 phase is an independent dynamical state, not the velocity of the q trajectory.

## Native commands (not run on the full cache by this port)

Start from the pinned, prepared native DINO-WM/LeHami layout with this checkout's `ptc_cloth/work/results` and the same assets for both arms. Use a fresh C4 output directory. The adapter never infers training mode from a directory name.

```bash
cd "$DINO_WORK/thread0-clothsize"
source repro/env.sh
export LP_ROOT="$DINO_WORK" LH_ROOT="$DINO_WORK" DINO_WM_SDPA=0
mid4="$DINO_WORK/results/cloth_mid4"
run="$DINO_WORK/train_runs/cloth_mid4/C4_s0"
python -I "$mid4/m4_train_v2.py" train --c4 --seed 0 --out "$run"
# Continue a stopped C4 run from its own optimizer checkpoint:
python -I "$mid4/m4_train_v2.py" train --c4 --seed 0 --out "$run" --resume
```

The original batch size, clip length, seven self-fed training targets, and optimizer schedule are unchanged. C4 checkpoint metadata binds mode, solver source, training split and cache identity. Resume rejects missing `last.pt` or a mismatched run. `--stop_after N` is an interruption boundary for a smoke or scheduled stop; it does not change the planned total steps or stretch the schedule. A public PT-C endpoint state dict is not a C4 resume or inference checkpoint. Repeat for seeds 1/2 and the released comparison checkpoints after the real-asset smoke and resource gate.

```bash
# Replay A to calculate full-patch normalized latent rollout MSE; older public
# NPZs have teacher MSE and mean tokens but do not have rollout token MSE.
mkdir -p "$DINO_WORK/runs/cloth_mid4/c4_comparison"
evaldir="$DINO_WORK/runs/cloth_mid4/c4_comparison"
python -I "$mid4/m4_eval.py" --run "$DINO_WORK/train_runs/cloth_mid4/PTC_s0" --step 61170 \
  --out "$evaldir/A_s0_61170.npz" --latent-mse
python -I "$mid4/m4_eval.py" --run "$run" --step 61170 --out "$evaldir/C4_s0_61170.npz"
python -I "$DINO_WORK/results/lc6_patch/lc6p_c4_compare.py" \
  --baseline "$evaldir/A_s0_61170.npz" --c4 "$evaldir/C4_s0_61170.npz" \
  --out "$evaldir/paired_s0_61170.json"
```

Native evaluation still uses the shared D0/D1 decoding and the same episode order. C4 eval reconstructs and verifies the saved bank before restoring its mode-bound endpoint weights. The paired reader requires identical input hashes, seeds, checkpoint step and horizon alignment; reports teacher and rollout MSE separately, per set and episode. It does not classify image masks as measured physical tracks.

## CPU integration smoke (generated native-format data, not a cloth result)

From this checkout, in a local Python environment with PyTorch, NumPy, h5py, einops, pytest and the baseline model's import dependencies, point `C4_SMOKE_DINO` at the pinned `thread0-clothsize` overlay and `C4_SMOKE_LEHAMI` at the pinned LeHami checkout. Run:

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 python -B -m pytest -q \
  ptc_cloth/work/results/lc6_patch/tests/test_lc6p_c4_bank.py \
  ptc_cloth/work/results/lc6_patch/tests/test_lc6p_c4_compare.py \
  ptc_cloth/work/results/lc6_patch/tests/test_lc6p_c4_integration.py
```

The end-to-end smoke requires those two dependency paths. It exercises the true native loss, optimizer/sampler, mode-bound save/load, interrupted versus uninterrupted continuation, and C4 open-loop/teacher paths. The restart fixture uses a reduced native ViT core and generated cache and checks full native seeded parameter parity separately. It cannot validate real evaluation archives, decoder outputs, production GPU behavior, or full-scale run time.
