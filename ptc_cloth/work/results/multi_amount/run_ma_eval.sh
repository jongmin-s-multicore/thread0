#!/bin/bash
# sand_sim multi-amount: evaluation and report (design results/lab/design/20261209_multi_amount, 4, 12, 18, 23; ma_eval.py, ma_report.py; Coder1 2026-12-08).
# Run every stage on ONE machine (the same prep and encdec must feed every row). cwd thread0-clothsize with repro/env.sh sourced, then:
#   CUDA_VISIBLE_DEVICES=<g> bash $DINO_WORK/results/multi_amount/run_ma_eval.sh <stage>
#   prep      tokens, real pixels, edge of every test episode (no decoder)
#   encdec    the measurement decoder's pixels and V-decode (needs train_runs/multi_amount/sand_decoder/decoder.pt)
#   rows      every row-checkpoint with the decoder: PT-C e26-e30 of the runs with TRAIN_DONE, DINO-WM e14, e15 of the weights present; existing files are skipped
#   tokens    the same without the decoder (design 23; only if there is no decoder by 03:00Z)
#   report    ma_report.py -> runs/multi_amount/sand/report/
# Env: DINO_WORK (or LP_ROOT), SAND_RAW, SAND_STORE, MA_RUNS, MA_TRAIN, MA_DEC, MA_PY (default python). Markers $MA_RUNS/<stage>_DONE / <stage>_FAILED.
set -euo pipefail
STAGE=${1:?stage: prep | encdec | rows | tokens | report}
D=$(cd "$(dirname "$0")" && pwd)
R=${LP_ROOT:-${DINO_WORK:?set DINO_WORK or LP_ROOT}}
export LP_ROOT=$R
RUNS=${MA_RUNS:-$R/runs/multi_amount/sand}
TR=${MA_TRAIN:-$R/train_runs/multi_amount}
PY=${MA_PY:-python}
mkdir -p "$RUNS/eval"
fail() { echo "$(date -u +%FT%TZ) $1" > "$RUNS/${STAGE}_FAILED"; echo "failed: $1"; exit 1; }
trap 'fail "line $LINENO"' ERR
(cd "$D" && sha256sum -c --quiet SHA256SUMS_ma_eval) || fail "sha256 of results/multi_amount"
echo "ma $STAGE start $(date -u +%FT%TZ) host $(hostname) GPU ${CUDA_VISIBLE_DEVICES:-none}"
rows() {
  local extra=$1 suffix=$2
  for cell in multi single; do
    for kind in PTC DINOWM; do
      if [ $kind = PTC ]; then
        [ -e "$TR/PTC_sand_${cell}_s0/TRAIN_DONE" ] || { echo "skip PTC_$cell (no TRAIN_DONE)"; continue; }
        cks="e30 e29 e28 e27 e26"
      else
        cks=""
        for e in 15 14; do [ -e "$TR/DINOWM_sand_$cell/train_sand_sim_h1f5_${cell}_s0_ep$e.pt" ] && cks="$cks e$e" || echo "skip DINOWM_$cell e$e (no weights)"; done
      fi
      for ck in $cks; do
        [ -e "$RUNS/eval/${kind}_${cell}_${ck}${suffix}.npz" ] && continue
        $PY -B "$D/ma_eval.py" eval --row ${kind}_$cell --ckpt $ck $extra ${MA_EVAL_ARGS:-}
      done
    done
  done
}
case $STAGE in
  prep) $PY -B "$D/ma_eval.py" prep ${MA_PREP_ARGS:-} ;;
  encdec) $PY -B "$D/ma_eval.py" encdec ;;
  rows) rows "" "" ;;
  tokens) rows "--tokens_only" "_tok" ;;
  report) CUDA_VISIBLE_DEVICES= $PY -B "$D/ma_report.py" --runs "$RUNS" ;;
  *) fail "unknown stage" ;;
esac
date -u +%FT%TZ > "$RUNS/${STAGE}_DONE"
echo "ma $STAGE done $(date -u +%FT%TZ)"
