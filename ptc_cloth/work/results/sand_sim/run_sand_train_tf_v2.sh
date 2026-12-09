#!/bin/bash
# run_sand_train_tf_v2.sh: run_sand_train_tf.sh with sand_train_tf_v2.py (V-pair checks momentum_weight's value; Designer 2026-12-09; Coder0).
# The sand_sim row PT-C-TF (PT-C's network, teacher forcing).
#   run_sand_train_tf_v2.sh <single|multi> [seed]          seed: the second argument, else SS_SEED, else 0
# Needs the row's PT-C inputs of run_sand_train.sh prep (<STORE>/<row>/{cache, token_stats.npz, sand_actions.h5, .json}) and, for V-pair, config.json and
# sand_inputs.json of the sand PT-C run of the same row and seed (default train_runs/multi_amount/PTC_sand_<row>_s<seed>; SS_PTC_REF=<folder> for a copy).
# Steps: 1 info and V-tf on the CPU (skipped when passed); then a 500-step bench -> bench.json (skipped when it exists); 2 training -> train_runs/multi_amount/PTCTF_sand_<row>_s<seed> (--resume from last.pt); as soon as
#   config.json is written: V-pair; a failure stops the training. A non-finite loss is not run again.
# Markers <ROOT>/runs/sand_sim/train/<row>_ptctf_{DONE,FAILED,DIVERGED}; a seed other than 0: <row>_ptctf_s<seed>_*. Check files in <ROOT>/runs/sand_sim/train_tf/<row>_s<seed>/.
# Settings as run_sand_train.sh: SS_ROOT, SAND_STORE, SS_PY, SS_SKIP_ENV=1 (then cwd is thread0-clothsize with the env set).
# usage: tmux new -d -s sand-ptctf-multi 'CUDA_VISIBLE_DEVICES=0 bash <root>/results/sand_sim/run_sand_train_tf_v2.sh multi 0 2>&1 | tee -a <log>'
ROOT=${SS_ROOT:-$DINO_WORK}
ROW=${1:-}; SEED=${2:-${SS_SEED:-0}}
case $ROW in single|multi) ;; *) echo "usage: run_sand_train_tf_v2.sh single|multi [seed]"; exit 2 ;; esac
[[ $SEED =~ ^(0|[1-9][0-9]*)$ ]] || { echo "seed must be a whole number without leading zeros: $SEED"; exit 2; }
OUT=$ROOT/runs/sand_sim/train; CHK=$ROOT/runs/sand_sim/train_tf/${ROW}_s$SEED; mkdir -p "$OUT" "$CHK"
export SAND_STORE=${SAND_STORE:-$ROOT/data_ssd/sand_sim_train}
STORE=$SAND_STORE
if [ -z "${SS_SKIP_ENV:-}" ]; then cd $ROOT/thread0-clothsize && source repro/env.sh > /dev/null 2>&1; fi
PYBIN=${SS_PY:-python}
SD=$ROOT/results/sand_sim
RUN=$ROOT/train_runs/multi_amount/PTCTF_sand_${ROW}_s$SEED
REF=${SS_PTC_REF:-$ROOT/train_runs/multi_amount/PTC_sand_${ROW}_s$SEED}
MARK=$OUT/${ROW}_ptctf; [ "$SEED" != 0 ] && MARK=${MARK}_s$SEED
say() { echo "$(date -u +%FT%TZ) $*"; }
fail() { say "FAILED: $*"; echo "1 $(date -u +%FT%TZ) $*" > "${MARK}_FAILED"; exit 1; }
passed() { grep -q '"passed": true' "$1"; }
[ -e "${MARK}_DONE" ] && { say "done already"; exit 0; }
[ -e "${MARK}_DIVERGED" ] && { say "diverged (not run again)"; exit 2; }
say "run_sand_train_tf_v2 $ROW seed $SEED: GPU ${CUDA_VISIBLE_DEVICES-unset}, store $STORE, code $(sha256sum $SD/sand_train_tf_v2.py $SD/sand_train_tf.py $SD/sand_train.py | cut -c1-16 | tr '\n' ' ')"
(cd "$ROOT/results/ptc_split" && grep -E ' (rs_train|rs_models)\.py$' SHA256SUMS | sha256sum -c - > /dev/null) || fail "rs_train.py / rs_models.py sha256"
[ -e "$STORE/$ROW/token_stats.npz" ] || fail "run prep first (run_sand_train.sh $ROW prep)"
[ -e "$REF/config.json" ] && [ -e "$REF/sand_inputs.json" ] || fail "no config.json and sand_inputs.json of the PT-C run for V-pair: $REF (SS_PTC_REF)"
for c in info vtf; do
  f=$CHK/$c.json; [ $c = vtf ] && f=$CHK/v_tf.json
  extra=(); [ $c = info ] && extra=(--seed $SEED)
  if ! { [ -e "$f" ] && passed "$f"; }; then
    [ -e "$f" ] && fail "$c did not pass before ($f)"
    say "1 $c"
    CUDA_VISIBLE_DEVICES= $PYBIN $SD/sand_train_tf_v2.py $c --row $ROW "${extra[@]}" --out "$f" || fail "$c"
  fi
  passed "$f" || fail "$c not passed ($f)"
done
if [ ! -e "$CHK/bench.json" ]; then
  say "1 bench"
  $PYBIN $SD/sand_train_tf_v2.py bench --row $ROW --steps 500 --out "$CHK/bench.json" || fail "bench"
fi
if [ ! -e "$RUN/TRAIN_DONE" ]; then
  RESUME=(); [ -e "$RUN/last.pt" ] && RESUME=(--resume)
  say "2 training -> $RUN ${RESUME[*]}"
  $PYBIN $SD/sand_train_tf_v2.py train --row $ROW --kind PT --arm TF --seed $SEED --batch 8 --clip 13 --out "$RUN" "${RESUME[@]}" &
  pid=$!
  trap 'kill $pid 2>/dev/null' INT TERM HUP
  if [ ! -e "$CHK/v_pair.json" ]; then
    until [ -e "$RUN/config.json" ] || ! kill -0 $pid 2>/dev/null; do sleep ${SS_POLL:-5}; done
    if [ -e "$RUN/config.json" ]; then
      CUDA_VISIBLE_DEVICES= $PYBIN $SD/sand_train_tf_v2.py vpair --run "$RUN" --ref "$REF" --out "$CHK/v_pair.json"; vs=$?
      if [ $vs -ne 0 ]; then kill $pid 2>/dev/null; wait $pid; fail "V-pair (rc $vs, see $CHK/v_pair.json)"; fi
    fi
  fi
  wait $pid; rc=$?
  if [ $rc -ne 0 ] && [ -e "$RUN/NONFINITE" ]; then
    say "diverged"; date -u +%FT%TZ > "${MARK}_DIVERGED"; exit 2
  fi
  [ $rc -eq 0 ] || fail "PT-C-TF training rc $rc"
fi
if [ ! -e "$CHK/v_pair.json" ]; then
  CUDA_VISIBLE_DEVICES= $PYBIN $SD/sand_train_tf_v2.py vpair --run "$RUN" --ref "$REF" --out "$CHK/v_pair.json" || fail "V-pair"
fi
passed "$CHK/v_pair.json" || fail "V-pair not passed ($CHK/v_pair.json)"
echo "0 $(date -u +%FT%TZ)" > "${MARK}_DONE"
say "done"
