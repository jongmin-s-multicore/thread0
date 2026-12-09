#!/bin/bash
# water_sim measurement decoder, v2 of run_water_decoder.sh (Coder2 2026-12-09): the decoder cache is Coder0's (results/water_sim: "run_water_train.sh multi dec",
# water_prep.py dec). This runner never makes a cache: without <MA_STORE>/dec/DEC_DONE it stops. It also checks --n_dec (150) episodes per decoder split.
# Run by Hardware in tmux, one GPU:
#   CUDA_VISIBLE_DEVICES=<g> bash results/multi_amount/run_water_decoder_v2.sh
# -> <MA_TRAIN>/water_decoder/decoder.pt, train.json, DECODER_DONE (resumes from last.pt). About 2 h on the 3090 Ti (cloth's decoder; sand's took 5.4 h on a 3060).
# V-decode (design 34) is written by "run_ma_eval_v7.sh encdec" with MA_ENV=water, not here.
# Paths: DINO_WORK (default: two levels up), MA_STORE (default <root>/data_ssd/water_sim_train: the same folder as water_prep's WATER_STORE), MA_RAW,
# MA_TRAIN, WD_PY, WD_N_DEC (150). WD_NO_ENV=1 does not source repro/env.sh. If WATER_STORE is set it must be the same folder as MA_STORE.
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
if [ -n "${WATER_STORE:-}" ] && [ "$(realpath -m "$WATER_STORE")" != "$(realpath -m "$STORE")" ]; then echo "WATER_STORE and MA_STORE differ"; exit 2; fi
mkdir -p $OUT
stop() { echo "$1" > $OUT/STOP; echo "stop: $1"; exit 3; }
echo "water decoder start $(date -u +%FT%TZ) host $(hostname) GPU ${CUDA_VISIBLE_DEVICES:-none}"
(cd $D && sha256sum -c --quiet SHA256SUMS_water_decoder SHA256SUMS_water_decoder_v2 SHA256SUMS_sand_decoder) || stop "code sha256 (water, sand decoder)"
(cd $R/results/sand_sim && sha256sum -c --quiet SHA256SUMS_sand_prep) || stop "code sha256 (sand_prep)"
(cd $R/results/lc6_patch && sha256sum -c --quiet SHA256SUMS_stage0 SHA256SUMS_stage3_v3) || stop "lc6_patch sha256"
if [ "${WD_NO_ENV:-}" != 1 ]; then cd $R/thread0-clothsize; set +u; source repro/env.sh > /dev/null 2>&1; set -u; fi
[ -e $STORE/dec/DEC_DONE ] || stop "no $STORE/dec/DEC_DONE (make it with results/water_sim/run_water_train.sh multi dec)"
$PY - $STORE/dec/index.json ${WD_N_DEC:-150} <<'PY' || stop "the cache does not hold ${WD_N_DEC:-150} episodes per decoder split"
import collections, json, sys
n = collections.Counter(e["split"] for e in json.load(open(sys.argv[1]))["episodes"])
want = {f"a{x:03d}_dec": int(sys.argv[2]) for x in (50, 75, 100, 125, 150, 200, 300)}
sys.exit(0 if dict(n) == want else 1)
PY
if [ ! -e $OUT/DECODER_DONE ]; then
  RES=""; [ -e $OUT/train_frames.json ] && RES="--resume"
  $PY $D/water_decoder.py train $RES ${WD_ARGS:-} || stop "training failed"
fi
[ -e $OUT/DECODER_DONE ] || stop "no DECODER_DONE"
echo "water decoder done $(date -u +%FT%TZ)"
