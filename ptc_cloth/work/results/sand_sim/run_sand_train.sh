#!/bin/bash
# run_sand_train.sh: one sand_sim row from the generated splits to training (design 20261209_multi_amount 3; sand_prep.py, sand_train.py). Coder0, 2026-12-08.
#   run_sand_train.sh <single|multi> <ptc|dino|prep|dec>
#     prep  roots -> actions -> (ptc inputs) cache -> stats; slim (DINO-WM)           (cache needs the GPU)
#     ptc   PT-C training (prep first)      -> train_runs/multi_amount/PTC_sand_<row>_s0
#     dino  DINO-WM training (prep first)   -> train_runs/multi_amount/DINOWM_sand_<row>
#     dec   the decoder cache (Coder2)      -> <STORE>/dec            (row argument ignored)
# Each prep step is skipped when its output exists. Markers <ROOT>/runs/sand_sim/train/<ROW>_<WHAT>_DONE or _FAILED.
# Settings: SS_ROOT ($DINO_WORK), SAND_RAW (generated splits), SAND_STORE (<ROOT>/data_ssd/sand_sim_train), SS_PY (python), SS_REDUCED=1
#   (600 / 200 x 3, design 14.2), SS_SKIP_ENV=1 (do not source thread0-clothsize/repro/env.sh).
# usage: tmux new -d -s sand-ptc-multi 'CUDA_VISIBLE_DEVICES=0 bash <root>/results/sand_sim/run_sand_train.sh multi ptc 2>&1 | tee -a <log>'
ROOT=${SS_ROOT:-$DINO_WORK}
ROW=${1:-}; WHAT=${2:-}
case $ROW in single|multi) ;; *) echo "usage: run_sand_train.sh single|multi ptc|dino|prep|dec"; exit 2 ;; esac
case $WHAT in ptc|dino|prep|dec) ;; *) echo "usage: run_sand_train.sh single|multi ptc|dino|prep|dec"; exit 2 ;; esac
OUT=$ROOT/runs/sand_sim/train; mkdir -p "$OUT"
export SAND_STORE=${SAND_STORE:-$ROOT/data_ssd/sand_sim_train}
STORE=$SAND_STORE
if [ -z "${SS_SKIP_ENV:-}" ]; then cd $ROOT/thread0-clothsize && source repro/env.sh > /dev/null 2>&1; fi
PYBIN=${SS_PY:-python}
SD=$ROOT/results/sand_sim
RED=(); [ -n "${SS_REDUCED:-}" ] && RED=(--reduced)
say() { echo "$(date -u +%FT%TZ) $*"; }
MARK=$OUT/${ROW}_${WHAT}
fail() { say "FAILED: $*"; echo "1 $(date -u +%FT%TZ) $*" > "${MARK}_FAILED"; exit 1; }
step() { local out=$1; shift; if [ -e "$out" ]; then say "$out exists: skipped"; else say "$*"; "$@" || fail "$*"; fi; }
say "run_sand_train $ROW $WHAT: GPU ${CUDA_VISIBLE_DEVICES-unset}, store $STORE, code $(sha256sum $SD/sand_prep.py $SD/sand_train.py | cut -c1-16 | tr '\n' ' ')"
case $WHAT in
dec) step "$STORE/dec/DEC_DONE" $PYBIN $SD/sand_prep.py dec ;;
prep)
  step "$STORE/roots/sand_$ROW/ind_train/metadata.pt" $PYBIN $SD/sand_prep.py roots --row $ROW "${RED[@]}"
  step "$STORE/$ROW/sand_actions.h5" $PYBIN $SD/sand_prep.py actions --row $ROW
  step "$STORE/$ROW/cache/CACHE_DONE" $PYBIN $SD/sand_prep.py cache --row $ROW
  step "$STORE/$ROW/token_stats.npz" $PYBIN $SD/sand_train.py stats --row $ROW
  step "$STORE/$ROW/slim.pt" $PYBIN $SD/sand_prep.py slim --row $ROW ;;
ptc)
  [ -e "$STORE/$ROW/token_stats.npz" ] || fail "run prep first"
  RUN=$ROOT/train_runs/multi_amount/PTC_sand_${ROW}_s0
  RESUME=(); [ -e "$RUN/last.pt" ] && RESUME=(--resume)
  $PYBIN $SD/sand_train.py train --row $ROW --kind PT --arm C --seed 0 --batch 8 --clip 13 --out "$RUN" "${RESUME[@]}" || fail "PT-C training" ;;
dino)
  [ -e "$STORE/$ROW/slim.pt" ] || fail "run prep first"
  cd $ROOT/thread0-clothsize && $PYBIN repro/colab/predictor_multi.py $STORE/$ROW/slim.pt $STORE/roots $ROOT/train_runs/multi_amount/DINOWM_sand_$ROW \
    --seeds 0 --devices cuda:0 --token_devices cuda:0,cpu --tf32 --amp --workers 8 --epochs 14,15 --ref_epoch_steps 4125 --val_every 5 --held_out_max 0 --tag $ROW \
    || fail "DINO-WM training" ;;
esac
echo "0 $(date -u +%FT%TZ)" > "${MARK}_DONE"
say "done"
