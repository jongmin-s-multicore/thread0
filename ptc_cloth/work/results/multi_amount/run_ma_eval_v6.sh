#!/bin/bash
# sand_sim multi-amount: evaluation and report (design results/lab/design/20261209_multi_amount, 4, 12, 18, 23; ma_eval.py, ma_report_v4.py; Coder1 2026-12-08).
# v2 of run_ma_eval.sh (Engineer 2026-12-08): the script is the first argument of $MA_PY, so that results/ptc_other/py_with_stubs.sh can stand in for python
# on a host without mujoco_py / gym (MA_PY=<that wrapper> PO_STUB_REAL_PY=<the env's python>). The python files are the passed ones.
# v3 (Lab 2026-12-08): every nonzero end, also inside the rows loop, writes <stage>_FAILED with the stage name and the exit code (an EXIT trap).
# v4 (Engineer 2026-12-08): the report stage runs ma_report_v2.py. Nothing else changes.
# v5 (design 28, 29): the report stage runs ma_report_v3.py. Nothing else changes.
# v6 (design 33): the report stage runs ma_report_v4.py. Nothing else changes.
# Run every stage on ONE machine (the same prep and encdec must feed every row). cwd thread0-clothsize with repro/env.sh sourced, then:
#   CUDA_VISIBLE_DEVICES=<g> bash $DINO_WORK/results/multi_amount/run_ma_eval_v6.sh <stage>
#   prep      tokens, real pixels, edge of every test episode (no decoder)
#   encdec    the measurement decoder's pixels and V-decode (needs train_runs/multi_amount/sand_decoder/decoder.pt)
#   rows      every row-checkpoint with the decoder: PT-C e26-e30 of the runs with TRAIN_DONE, DINO-WM e14, e15 of the weights present; existing files are skipped
#   tokens    the same without the decoder (design 23; only if there is no decoder by 03:00Z)
#   report    ma_report_v4.py -> runs/multi_amount/sand/report/
# Env: DINO_WORK (or LP_ROOT), SAND_RAW, SAND_STORE, MA_RUNS, MA_TRAIN, MA_DEC, MA_PY (default python). Markers $MA_RUNS/<stage>_DONE / <stage>_FAILED.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
STAGE=${1:?stage: prep | encdec | rows | tokens | report}
D=$(cd "$(dirname "$0")" && pwd)
R=${LP_ROOT:-${DINO_WORK:?set DINO_WORK or LP_ROOT}}
export LP_ROOT=$R
RUNS=${MA_RUNS:-$R/runs/multi_amount/sand}
TR=${MA_TRAIN:-$R/train_runs/multi_amount}
PY=${MA_PY:-python}
mkdir -p "$RUNS/eval"
WHY=""
fail() { WHY=$1; echo "failed: $1"; exit 1; }
on_exit() {
  local rc=$?
  [ $rc -eq 0 ] && return 0
  echo "$(date -u +%FT%TZ) stage $STAGE rc $rc $WHY" > "$RUNS/${STAGE}_FAILED"
  echo "ma $STAGE failed rc $rc"
}
trap on_exit EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM
(cd "$D" && sha256sum -c --quiet SHA256SUMS_ma_eval && sha256sum -c --quiet SHA256SUMS_ma_eval_v6) || fail "sha256 of results/multi_amount"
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
        $PY "$D/ma_eval.py" eval --row ${kind}_$cell --ckpt $ck $extra ${MA_EVAL_ARGS:-}
      done
    done
  done
}
case $STAGE in
  prep) $PY "$D/ma_eval.py" prep ${MA_PREP_ARGS:-} ;;
  encdec) $PY "$D/ma_eval.py" encdec ;;
  rows) rows "" "" ;;
  tokens) rows "--tokens_only" "_tok" ;;
  report) CUDA_VISIBLE_DEVICES= $PY "$D/ma_report_v4.py" --runs "$RUNS" ;;
  *) fail "unknown stage" ;;
esac
date -u +%FT%TZ > "$RUNS/${STAGE}_DONE"
echo "ma $STAGE done $(date -u +%FT%TZ)"
