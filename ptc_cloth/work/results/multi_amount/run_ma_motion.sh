#!/bin/bash
# design 39 (multi-amount, sand_sim): the rollout of PT-C single and multi (seed 0, e26-e30) once more with ma_eval_v3.py, for the motion m(W) only
# (descriptive; Coder1 2026-12-09). The verdict files are not touched: outputs go to <MA_RUNS>/motion/eval/, with prep and decoder as relative links to
# <MA_RUNS>/{prep,decoder}. Same machine, env and cwd as the evaluation (run_ma_eval_v8.sh). Existing files are skipped.
#   CUDA_VISIBLE_DEVICES=<g> bash $DINO_WORK/results/multi_amount/run_ma_motion.sh
# Env: DINO_WORK (or LP_ROOT), MA_RUNS (the seed-0 sand folder), MA_TRAIN, MA_PY. Markers <MA_RUNS>/motion_DONE / motion_FAILED.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
export MA_ENV=sand
D=$(cd "$(dirname "$0")" && pwd)
R=${LP_ROOT:-${DINO_WORK:?set DINO_WORK or LP_ROOT}}
export LP_ROOT=$R
RUNS=${MA_RUNS:-$R/runs/multi_amount/sand}
TR=${MA_TRAIN:-$R/train_runs/multi_amount}
export MA_TRAIN=$TR
PY=${MA_PY:-python}
OUT=$RUNS/motion
WHY=""
fail() { WHY=$1; echo "failed: $1"; exit 1; }
on_exit() {
  local rc=$?
  [ $rc -eq 0 ] && return 0
  echo "$(date -u +%FT%TZ) motion rc $rc $WHY" > "$RUNS/motion_FAILED"
  echo "ma motion failed rc $rc"
}
trap on_exit EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM
(cd "$D" && sha256sum -c --quiet SHA256SUMS_ma_eval_v8 && sha256sum -c --quiet SHA256SUMS_ma_report_tf) || fail "sha256 of results/multi_amount"
for d in prep decoder; do [ -d "$RUNS/$d" ] || fail "no $RUNS/$d (the seed-0 prep and encdec)"; done
mkdir -p "$OUT/eval"
for d in prep decoder; do [ -e "$OUT/$d" ] || ln -s "../$d" "$OUT/$d"; done
echo "ma motion start $(date -u +%FT%TZ) host $(hostname) GPU ${CUDA_VISIBLE_DEVICES:-none}"
for cell in multi single; do
  [ -e "$TR/PTC_sand_${cell}_s0/TRAIN_DONE" ] || fail "no TRAIN_DONE for PTC_$cell"
  for ck in e30 e29 e28 e27 e26; do
    [ -e "$OUT/eval/PTC_${cell}_${ck}.npz" ] && continue
    MA_RUNS="$OUT" $PY "$D/ma_eval_v3.py" eval --row PTC_$cell --ckpt $ck --seed 0 ${MA_EVAL_ARGS:-}
  done
done
date -u +%FT%TZ > "$RUNS/motion_DONE"
echo "ma motion done $(date -u +%FT%TZ)"
