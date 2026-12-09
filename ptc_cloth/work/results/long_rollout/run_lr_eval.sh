#!/bin/bash
# run_lr_eval.sh: the long-rollout evaluation chain (design results/lab/design/20261208_long_rollout/design.md 3-7, 12, 14; lr_eval.py). Coder0, 2026-12-08.
#   prep    tokens, Real and Enc-Dec px, metadata.pt, V-token, V-gen, clip medians -> data_ssd/long_rollout, runs/long_rollout/prep.json (GPU)
#   eval    the rows of LR_ROWS (default "C:0 C:1 C:2 B:1 B:2 B:3 M:0 M:1 M:2") one after the other on this GPU -> runs/long_rollout/eval/<ROW>_s<k>.npz; a file that
#           exists is skipped; a V-repro false is written in the file and the chain goes on (the Engineer reads it)
#   report  design 4-6 values and marks (CPU) -> runs/long_rollout/report/
#   video   design 7 videos (CPU) -> runs/long_rollout/videos/
#   all     prep, eval, report, video
# Markers: runs/long_rollout/<MODE>_DONE ("<rc> <UTC>") or <MODE>_FAILED.
# usage (tmux): tmux new -d -s lr-eval 'CUDA_VISIBLE_DEVICES=0 bash $DINO_WORK/results/long_rollout/run_lr_eval.sh all 2>&1 | tee -a $DINO_WORK/runs/long_rollout/eval.log'
# Settings: LR_DATA (the generation folder), LR_ROWS, LR_N (the generation N, for the status), LR_WORKERS (8), LR_PY (python).
ROOT=${LR_ROOT:-$DINO_WORK}
MODE=${1:-}
OUT=${LR_RUNS:-$ROOT/runs/long_rollout}
ROWS=${LR_ROWS:-"C:0 C:1 C:2 B:1 B:2 B:3 M:0 M:1 M:2"}
EV=$ROOT/results/long_rollout/lr_eval.py
say() { echo "$(date -u +%FT%TZ) $*"; }
case $MODE in prep|eval|report|video|all) ;; *) echo "usage: run_lr_eval.sh prep|eval|report|video|all"; exit 2 ;; esac
mkdir -p "$OUT/eval" || exit 2
if [ -z "${LR_SKIP_ENV:-}" ]; then cd $ROOT/thread0-clothsize && source repro/env.sh > /dev/null 2>&1; fi
PYBIN=${LR_PY:-python}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
step() {  # name, command...
  local name=$1; shift
  if [ -e "$OUT/${name}_DONE" ]; then say "$name: done before, skipped"; return 0; fi
  say "$name start"
  "$@"
  local rc=$?
  if [ $rc -ne 0 ]; then echo "$rc $(date -u +%FT%TZ)" > "$OUT/${name}_FAILED"; say "$name FAILED rc $rc"; exit 1; fi
  echo "0 $(date -u +%FT%TZ)" > "$OUT/${name}_DONE"
  say "$name done"
}
do_eval() {
  for rk in $ROWS; do
    r=${rk%%:*}; k=${rk##*:}
    if [ -e "$OUT/eval/${r}_s${k}.npz" ]; then say "eval ${r}_s${k}: exists, skipped"; continue; fi
    $PYBIN $EV eval --row "$r" --seed "$k" --workers "${LR_WORKERS:-8}" || return 1
  done
}
say "run_lr_eval $MODE: GPU ${CUDA_VISIBLE_DEVICES-unset}, data ${LR_DATA:-default}, rows $ROWS, lr_eval.py $(sha256sum $EV | cut -c1-16)"
[ "$MODE" = prep ] || [ "$MODE" = all ] && step PREP $PYBIN $EV prep --workers "${LR_WORKERS:-8}" --n "${LR_N:-50}"
[ "$MODE" = eval ] || [ "$MODE" = all ] && step EVAL do_eval
[ "$MODE" = report ] || [ "$MODE" = all ] && step REPORT env CUDA_VISIBLE_DEVICES= $PYBIN $EV report
[ "$MODE" = video ] || [ "$MODE" = all ] && step VIDEO env CUDA_VISIBLE_DEVICES= $PYBIN $EV video
exit 0
