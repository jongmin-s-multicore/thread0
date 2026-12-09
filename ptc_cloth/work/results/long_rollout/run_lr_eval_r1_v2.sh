#!/bin/bash
# run_lr_eval_r1_v2.sh: R1 long rollout of seeds 1, 2 (lr_eval_r1_v2.py; Lab 2026-12-09; Coder2). One GPU, one after the other.
#   1  seed 0 again with the new code -> <OUT>/r1_v2_check/R1_s0.npz, compared with the stored <OUT>/eval/R1_s0.npz (sha256 e24c8c50, read only)
#      -> r1_v2_check/s0_check.json. Not passed: stop, seeds 1 and 2 are not run.
#   2  seeds 1, 2 -> <OUT>/eval/R1_s<k>.npz (a file that exists is skipped, never overwritten). A V-repro false is written in the file and the chain goes on
#      (the Engineer reads it), as run_lr_eval.sh does.
# Markers: <OUT>/R1V2_DONE or R1V2_FAILED ("<rc> <UTC> ..."). OUT = runs/long_rollout.
# usage (tmux; card 0 is the 3090 Ti that made R1_s0.npz):
#   tmux new -d -s lr-r1v2 'CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 bash $DINO_WORK/results/long_rollout/run_lr_eval_r1_v2.sh 2>&1 | tee -a $DINO_WORK/runs/long_rollout/eval_r1_v2.log'
# Settings: LR_WORKERS (8), LR_PY (python).
ROOT=${LR_ROOT:-$DINO_WORK}
OUT=${LR_RUNS:-$ROOT/runs/long_rollout}
LR=$ROOT/results/long_rollout
EV=$LR/lr_eval_r1_v2.py
REF=$OUT/eval/R1_s0.npz
CHK=$OUT/r1_v2_check
say() { echo "$(date -u +%FT%TZ) $*"; }
fail() { echo "$1 $(date -u +%FT%TZ) $2" > "$OUT/R1V2_FAILED"; say "FAILED: $2"; exit "$1"; }
mkdir -p "$OUT/eval" "$CHK" || exit 2
for s in SHA256SUMS_lr_eval SHA256SUMS_lr_eval_r1 SHA256SUMS_lr_eval_r1_v2; do
  (cd $LR && sha256sum -c --quiet $s) || fail 6 "code differs from $s"
done
[ "$(sha256sum $REF | cut -c1-8)" = e24c8c50 ] || fail 6 "R1_s0.npz is not e24c8c50"
if [ -z "${LR_SKIP_ENV:-}" ]; then cd $ROOT/thread0-clothsize && source repro/env.sh > /dev/null 2>&1; fi
PYBIN=${LR_PY:-python}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
say "run_lr_eval_r1_v2: GPU ${CUDA_VISIBLE_DEVICES-unset}, lr_eval_r1_v2.py $(sha256sum $EV | cut -c1-16)"
if [ ! -e "$CHK/R1_s0.npz" ]; then
  $PYBIN $EV --seed 0 --workers "${LR_WORKERS:-8}" --out "$CHK/R1_s0.npz" || fail 1 "seed 0 evaluation"
fi
$PYBIN $EV --compare "$CHK/R1_s0.npz" "$REF" --out_json "$CHK/s0_check.json" || fail 3 "seed 0 differs from R1_s0.npz (see r1_v2_check/s0_check.json)"
for k in 1 2; do
  if [ -e "$OUT/eval/R1_s$k.npz" ]; then say "R1_s$k: exists, skipped"; continue; fi
  $PYBIN $EV --seed $k --workers "${LR_WORKERS:-8}" || fail 1 "seed $k evaluation"
done
echo "0 $(date -u +%FT%TZ)" > "$OUT/R1V2_DONE"
say "done"
