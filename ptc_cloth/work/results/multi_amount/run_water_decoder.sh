#!/bin/bash
# water_sim measurement decoder (water_decoder.py; design 20261209_multi_amount 4.1, 19.2; Lab 2026-12-09; Coder2). Run by Hardware in tmux, one GPU, on
# the host that has the water splits (host2):
#   CUDA_VISIBLE_DEVICES=<g> bash results/multi_amount/run_water_decoder.sh
# The decoder cache from <MA_RAW>/<a>_dec (skipped when <MA_STORE>/dec/DEC_DONE is there), then the training (resumes from last.pt)
# -> <MA_TRAIN>/water_decoder/decoder.pt, train.json, DECODER_DONE. About 2 h on the 3090 Ti (cloth's decoder; sand's took 5.4 h on a 3060).
# V-decode (design 34) is written by "run_ma_eval_v7.sh encdec" with MA_ENV=water, not here.
# Paths: DINO_WORK (default: two levels up), MA_RAW, MA_STORE, MA_TRAIN (ma_eval_v2's defaults), WD_PY. WD_NO_ENV=1 does not source repro/env.sh.
# A failure writes <MA_TRAIN>/water_decoder/STOP (exit 3).
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
[ $# = 0 ] || { echo "no arguments: $*"; exit 2; }
D=$(cd "$(dirname "$0")" && pwd)
R=${DINO_WORK:-$(cd "$D/../.." && pwd)}
export DINO_WORK=$R
[ "${MA_ENV:-water}" = water ] || { echo "MA_ENV is ${MA_ENV}: this runner is for water_sim"; exit 2; }
export MA_ENV=water
STORE=${MA_STORE:-$R/data_ssd/water_sim_train}
TRAIN=${MA_TRAIN:-$R/train_runs/multi_amount}
export MA_STORE=$STORE MA_TRAIN=$TRAIN
OUT=$TRAIN/water_decoder
PY=${WD_PY:-$R/envs/dino_wm/bin/python}
mkdir -p $OUT
stop() { echo "$1" > $OUT/STOP; echo "stop: $1"; exit 3; }
echo "water decoder start $(date -u +%FT%TZ) host $(hostname) GPU ${CUDA_VISIBLE_DEVICES:-none}"
(cd $D && sha256sum -c --quiet SHA256SUMS_water_decoder SHA256SUMS_sand_decoder) || stop "code sha256 (water, sand decoder)"
(cd $R/results/sand_sim && sha256sum -c --quiet SHA256SUMS_sand_prep) || stop "code sha256 (sand_prep)"
(cd $R/results/lc6_patch && sha256sum -c --quiet SHA256SUMS_stage0 SHA256SUMS_stage3_v3) || stop "lc6_patch sha256"
if [ "${WD_NO_ENV:-}" != 1 ]; then cd $R/thread0-clothsize; set +u; source repro/env.sh > /dev/null 2>&1; set -u; fi
if [ ! -e $STORE/dec/DEC_DONE ]; then
  [ ! -e $STORE/dec/dec_tokens.npy ] && [ ! -e $STORE/dec/index.json ] || stop "$STORE/dec holds an unfinished cache: move it away"
  mkdir -p $STORE/dec
  $PY $D/water_decoder.py cache ${WD_CACHE_ARGS:-} || stop "cache failed"
fi
if [ ! -e $OUT/DECODER_DONE ]; then
  RES=""; [ -e $OUT/train_frames.json ] && RES="--resume"
  $PY $D/water_decoder.py train $RES ${WD_ARGS:-} || stop "training failed"
fi
[ -e $OUT/DECODER_DONE ] || stop "no DECODER_DONE"
echo "water decoder done $(date -u +%FT%TZ)"
