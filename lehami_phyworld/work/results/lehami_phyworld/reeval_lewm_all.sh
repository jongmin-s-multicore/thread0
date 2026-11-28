#!/usr/bin/env bash
# LH-P: the three LeWM PhyWorld checkpoints (epoch 10 of run1, run2, run3) rolled out from the context frames 1..3
# (first predicted frame 4), cross-fit readouts as the stored files. No training; about 3 minutes per checkpoint on a GPU.
#   bash results/lehami_phyworld/reeval_lewm_all.sh                 # context 1 for run1..run3
#   LH_CONTEXT=0 LH_RUNS="1" bash results/lehami_phyworld/reeval_lewm_all.sh   # check (f): the original context, run1
# Output: runs/lehami_phyworld/lewm_reeval/reeval_run<k>_ctx<c>.{npz,json}; the encoded embeddings are kept in lewm_reeval/cache (ctx 0 and ctx 1 of a run share them)
set -euo pipefail
ROOT=${LH_ROOT:-$DINO_WORK}
PY=$ROOT/le-wm/.venv/bin/python
CODE=$ROOT/results/lehami_phyworld
OUT=$ROOT/runs/lehami_phyworld/lewm_reeval
CTX=${LH_CONTEXT:-1}
DEV=${LH_DEVICE:-cuda}
mkdir -p "$OUT"
declare -A CK=(
  [1]="$ROOT/train_runs/lewm_phyworld/home/checkpoints/lewm_phyworld_parabola"
  [2]="$ROOT/train_runs/lewm_phyworld/home/checkpoints/lewm_phyworld_parabola_s1"
  [3]="$ROOT/train_runs/lewm_phyworld/home/checkpoints/lewm_phyworld_parabola_s2")
declare -A ST=(
  [1]="$ROOT/results/lewm_phyworld/eval/eval_weights_epoch_10.npz"
  [2]="$ROOT/results/lewm_phyworld/seed_1/eval/eval_weights_epoch_10.npz"
  [3]="$ROOT/results/lewm_phyworld/seed_2/eval/eval_weights_epoch_10.npz")
for K in ${LH_RUNS:-1 2 3}; do
  if [ -f "$OUT/reeval_run${K}_ctx${CTX}.json" ]; then echo "run$K ctx$CTX done already"; continue; fi
  $PY -I "$CODE/reeval_lewm.py" --run "${CK[$K]}" --weights "${CK[$K]}/weights_epoch_10.pt" --stored "${ST[$K]}" \
      --out "$OUT" --tag "run$K" --context-start "$CTX" --device "$DEV" --threads "${LH_THREADS:-8}" --cache-dir "$OUT/cache" 2>&1 | tee -a "$OUT/reeval_run${K}_ctx${CTX}.log"
done
echo "reeval done $(date -u +%FT%TZ)"
