#!/bin/bash
# multi-amount: evaluation and report of one training seed, sand_sim or water_sim (Lab 2026-12-09; Coder1). v8 of run_ma_eval.sh.
# v8: the rows / tokens stages also evaluate PT-C-TF (PTCTF_<env>_<cell>_s<seed> with TRAIN_DONE) with ma_eval_v3.py; PT-C and DINO-WM still use ma_eval_v2.py;
# the report is unchanged and does not read the PTCTF files. A host with PTCTF rows needs results/ptc_split/rs_models.py.
# From v6: the second argument is the training seed (default 0) and MA_ENV is sand (default) or water. Seed 0 uses v6's folders, names and markers. Seed k
# (k >= 1): rows PTC_<env>_<cell>_s<k> and DINOWM_<env>_<cell>_s<k>; outputs in <MA_RUNS>/seed<k>/ (eval/, report/; prep and decoder are relative links to
# the seed-0 folders: the same test set and measurement decoder); markers <MA_RUNS>/<stage>_s<k>_DONE / _FAILED. prep and encdec are shared: seed 0 only.
# Run every stage and every seed on ONE machine. cwd thread0-clothsize with repro/env.sh sourced, then:
#   CUDA_VISIBLE_DEVICES=<g> bash $DINO_WORK/results/multi_amount/run_ma_eval_v8.sh <stage> [seed]
#   prep      tokens, real pixels, edge of every test episode (no decoder)
#   encdec    the measurement decoder's pixels and V-decode by design 34 (needs <MA_TRAIN>/<env>_decoder/decoder.pt)
#   rows      every row-checkpoint of the seed with the decoder: PT-C e26-e30 of the runs with TRAIN_DONE, DINO-WM e14, e15 of the weights present; existing
#             files are skipped
#   tokens    the same without the decoder (design 23)
#   report    sand: ma_report_v4.py -> <seed folder>/report/ (one seed). water: no report script yet (stops)
# On a host without mujoco_py / gym: MA_PY=results/ptc_other/py_with_stubs.sh PO_STUB_REAL_PY=<the env's python>.
# Env: DINO_WORK (or LP_ROOT), MA_ENV, MA_RAW / MA_STORE (or SAND_RAW / SAND_STORE for sand), MA_RUNS, MA_TRAIN, MA_DEC, MA_TRAIN_MODULE, MA_PY (default python).
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
STAGE=${1:?stage: prep | encdec | rows | tokens | report}
SEED=${2:-0}
[[ $SEED =~ ^(0|[1-9][0-9]*)$ ]] || { echo "seed must be a whole number without leading zeros: $SEED"; exit 2; }
export MA_ENV=${MA_ENV:-sand}
case $MA_ENV in sand|water) ;; *) echo "MA_ENV is sand or water: $MA_ENV"; exit 2 ;; esac
D=$(cd "$(dirname "$0")" && pwd)
R=${LP_ROOT:-${DINO_WORK:?set DINO_WORK or LP_ROOT}}
export LP_ROOT=$R
RUNS=${MA_RUNS:-$R/runs/multi_amount/$MA_ENV}
export MA_RUNS=$RUNS
if [ "$SEED" = 0 ]; then SDIR=$RUNS; DSUF=; MARK=$STAGE; else SDIR=$RUNS/seed$SEED; DSUF=_s$SEED; MARK=${STAGE}_s$SEED; fi
TR=${MA_TRAIN:-$R/train_runs/multi_amount}
export MA_TRAIN=$TR
PY=${MA_PY:-python}
mkdir -p "$SDIR/eval"
WHY=""
fail() { WHY=$1; echo "failed: $1"; exit 1; }
on_exit() {
  local rc=$?
  [ $rc -eq 0 ] && return 0
  echo "$(date -u +%FT%TZ) stage $STAGE seed $SEED rc $rc $WHY" > "$RUNS/${MARK}_FAILED"
  echo "ma $STAGE failed rc $rc"
}
trap on_exit EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM
(cd "$D" && sha256sum -c --quiet SHA256SUMS_ma_eval && sha256sum -c --quiet SHA256SUMS_ma_eval_v6 && sha256sum -c --quiet SHA256SUMS_ma_eval_v7 && sha256sum -c --quiet SHA256SUMS_ma_eval_v8) || fail "sha256 of results/multi_amount"
echo "ma $MA_ENV seed $SEED $STAGE start $(date -u +%FT%TZ) host $(hostname) GPU ${CUDA_VISIBLE_DEVICES:-none}"
case $STAGE in prep|encdec) [ "$SEED" = 0 ] || fail "$STAGE is shared by the seeds: run it without a seed" ;; esac
if [ "$SEED" != 0 ]; then
  for d in prep decoder; do
    [ -d "$RUNS/$d" ] || { case $STAGE in tokens) [ $d = decoder ] && continue ;; esac; fail "no $RUNS/$d (run the seed-0 prep and encdec first)"; }
    [ -e "$SDIR/$d" ] || ln -s "../$d" "$SDIR/$d"
  done
fi
rows() {
  local extra=$1 suffix=$2
  for cell in multi single; do
    for kind in PTC DINOWM PTCTF; do
      script=ma_eval_v2.py
      if [ $kind != DINOWM ]; then
        [ -e "$TR/${kind}_${MA_ENV}_${cell}_s$SEED/TRAIN_DONE" ] || { echo "skip ${kind}_$cell (no TRAIN_DONE)"; continue; }
        cks="e30 e29 e28 e27 e26"
        [ $kind = PTCTF ] && script=ma_eval_v3.py
      else
        cks=""
        for e in 15 14; do [ -e "$TR/DINOWM_${MA_ENV}_$cell$DSUF/train_${MA_ENV}_sim_h1f5_${cell}_s${SEED}_ep$e.pt" ] && cks="$cks e$e" || echo "skip DINOWM_$cell e$e (no weights)"; done
      fi
      for ck in $cks; do
        [ -e "$SDIR/eval/${kind}_${cell}_${ck}${suffix}.npz" ] && continue
        $PY "$D/$script" eval --row ${kind}_$cell --ckpt $ck --seed $SEED $extra ${MA_EVAL_ARGS:-}
      done
    done
  done
}
case $STAGE in
  prep) $PY "$D/ma_eval_v2.py" prep ${MA_PREP_ARGS:-} ;;
  encdec) $PY "$D/ma_eval_v2.py" encdec ;;
  rows) rows "" "" ;;
  tokens) rows "--tokens_only" "_tok" ;;
  report) [ "$MA_ENV" = sand ] || fail "no report script for $MA_ENV yet (ma_report_v4 is written for sand_sim)"
    CUDA_VISIBLE_DEVICES= $PY "$D/ma_report_v4.py" --runs "$SDIR" ;;
  *) fail "unknown stage" ;;
esac
date -u +%FT%TZ > "$RUNS/${MARK}_DONE"
echo "ma $MA_ENV seed $SEED $STAGE done $(date -u +%FT%TZ)"
