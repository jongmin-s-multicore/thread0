#!/bin/bash
# run_water_train.sh: one water_sim row from the generated splits to training, with a training seed (Lab 2026-12-09; Coder0). A copy of
# results/sand_sim/run_sand_train_v2.sh (passed) with the water_sim names (diff the two files; design 20261209_multi_amount 3; water_prep.py, water_train.py).
#   run_water_train.sh <single|multi> <ptc|dino|prep|dec> [seed]     seed: the third argument, else WT_SEED, else 0
#     prep  roots -> actions -> (ptc inputs) cache -> stats; slim (DINO-WM)           (cache needs the GPU)
#     ptc   PT-C training (prep first)      -> train_runs/multi_amount/PTC_water_<row>_s<seed>
#     dino  DINO-WM training (prep first)   -> train_runs/multi_amount/DINOWM_water_<row> (seed 0), DINOWM_water_<row>_s<seed> (other seeds)
#     dec   the decoder cache               -> <STORE>/dec            (row argument ignored; needs the seven <amount>_dec splits)
# Each prep step is skipped when its output exists. prep and dec do not depend on the seed.
# Markers <ROOT>/runs/water_sim/train/<ROW>_<WHAT>_DONE or _FAILED; ptc and dino with a seed other than 0: <ROW>_<WHAT>_s<seed>_DONE or _FAILED.
# Settings: WT_ROOT ($DINO_WORK), WATER_RAW (generated splits, <ROOT>/data_ssd/water_sim), WATER_STORE (<ROOT>/data_ssd/water_sim_train),
#   WT_PY (python), WT_SKIP_ENV=1 (do not source thread0-clothsize/repro/env.sh), WT_REDUCED=1 (600 / 200 x 3; not used unless Lab says so).
#   WS_* variables belong to the water generator and are not read here.
# usage: tmux new -d -s water-ptc-multi 'CUDA_VISIBLE_DEVICES=0 bash <root>/results/water_sim/run_water_train.sh multi ptc 2>&1 | tee -a <log>'
ROOT=${WT_ROOT:-$DINO_WORK}
ROW=${1:-}; WHAT=${2:-}; SEED=${3:-${WT_SEED:-0}}
case $ROW in single|multi) ;; *) echo "usage: run_water_train.sh single|multi ptc|dino|prep|dec [seed]"; exit 2 ;; esac
case $WHAT in ptc|dino|prep|dec) ;; *) echo "usage: run_water_train.sh single|multi ptc|dino|prep|dec [seed]"; exit 2 ;; esac
[[ $SEED =~ ^(0|[1-9][0-9]*)$ ]] || { echo "seed must be a whole number without leading zeros: $SEED"; exit 2; }
OUT=$ROOT/runs/water_sim/train; mkdir -p "$OUT"
export WATER_STORE=${WATER_STORE:-$ROOT/data_ssd/water_sim_train}
STORE=$WATER_STORE
if [ -z "${WT_SKIP_ENV:-}" ]; then cd $ROOT/thread0-clothsize && source repro/env.sh > /dev/null 2>&1; fi
PYBIN=${WT_PY:-python}
SD=$ROOT/results/water_sim
RED=(); [ -n "${WT_REDUCED:-}" ] && RED=(--reduced)
say() { echo "$(date -u +%FT%TZ) $*"; }
MARK=$OUT/${ROW}_${WHAT}
DSUF=
if [ "$SEED" != 0 ]; then case $WHAT in ptc|dino) MARK=${MARK}_s$SEED; DSUF=_s$SEED ;; esac; fi
fail() { say "FAILED: $*"; echo "1 $(date -u +%FT%TZ) $*" > "${MARK}_FAILED"; exit 1; }
step() { local out=$1; shift; if [ -e "$out" ]; then say "$out exists: skipped"; else say "$*"; "$@" || fail "$*"; fi; }
say "run_water_train $ROW $WHAT seed $SEED: GPU ${CUDA_VISIBLE_DEVICES-unset}, store $STORE, code $(sha256sum $SD/water_prep.py $SD/water_train.py | cut -c1-16 | tr '\n' ' ')"
case $WHAT in
dec) step "$STORE/dec/DEC_DONE" $PYBIN $SD/water_prep.py dec ;;
prep)
  step "$STORE/roots/water_$ROW/ind_train/metadata.pt" $PYBIN $SD/water_prep.py roots --row $ROW "${RED[@]}"
  step "$STORE/$ROW/water_actions.h5" $PYBIN $SD/water_prep.py actions --row $ROW
  step "$STORE/$ROW/cache/CACHE_DONE" $PYBIN $SD/water_prep.py cache --row $ROW
  step "$STORE/$ROW/token_stats.npz" $PYBIN $SD/water_train.py stats --row $ROW
  step "$STORE/$ROW/slim.pt" $PYBIN $SD/water_prep.py slim --row $ROW ;;
ptc)
  [ -e "$STORE/$ROW/token_stats.npz" ] || fail "run prep first"
  RUN=$ROOT/train_runs/multi_amount/PTC_water_${ROW}_s$SEED
  RESUME=(); [ -e "$RUN/last.pt" ] && RESUME=(--resume)
  $PYBIN $SD/water_train.py train --row $ROW --kind PT --arm C --seed $SEED --batch 8 --clip 13 --out "$RUN" "${RESUME[@]}" || fail "PT-C training" ;;
dino)
  [ -e "$STORE/$ROW/slim.pt" ] || fail "run prep first"
  cd $ROOT/thread0-clothsize && $PYBIN repro/colab/predictor_multi.py $STORE/$ROW/slim.pt $STORE/roots $ROOT/train_runs/multi_amount/DINOWM_water_$ROW$DSUF \
    --seeds $SEED --devices cuda:0 --token_devices cuda:0,cpu --tf32 --amp --workers 8 --epochs 14,15 --ref_epoch_steps 4125 --val_every 5 --held_out_max 0 --tag $ROW \
    || fail "DINO-WM training" ;;
esac
echo "0 $(date -u +%FT%TZ)" > "${MARK}_DONE"
say "done"
