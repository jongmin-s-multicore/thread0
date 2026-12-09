#!/usr/bin/env bash
# PT-C mechanism, rows R1 / R1b seed S (teacher forcing on mid4; design results/lab/design/20261208_ptc_mechanism/design.md 27.1, 27.5, 27.6, 93670f55; Lab and
# Designer 2026-12-08; Coder). Uses the mid4 inputs of cloth mid4 stage 1 as C did.
# Run by Hardware in tmux on GPU 0 (an RTX 3090 Ti, 27.5; another card stops the script):
#   tmux new -d -s pm-r1-s0 'CUDA_VISIBLE_DEVICES=0 bash $DINO_WORK/results/ptc_mech/run_pm_r1.sh R1 0 2>&1 | tee -a $DINO_WORK/runs/ptc_mech/r1_s0/train.log'
# Steps (each skipped when its output exists):
#   0 sha256 of the code (SHA256SUMS_pm_r1; ptc_split's rs_train.py and rs_models.py lines of SHA256SUMS; cloth_mid4 SHA256SUMS_m4_stage1; lc6_patch stage0 /
#     stage1); the card
#   1 pm_r1.py info and vtf (V-tf) on the CPU, shared by both rows -> runs/ptc_mech/r1/{info,v_tf}.json; both must pass
#   2 bench, 500 steps of the row's arm -> bench.json
#   3 training -> train_runs/ptc_mech/<ROW>_s<S>; as soon as config.json is written: pm_r1.py vpair (R1 against C mid4, R1b against E3 of the seed) -> v_pair.json;
#     a failure stops the training. A non-finite loss is not run again (a diverged run fails the gate) -> status.json, R1_DIVERGED. A run stopped by the host
#     resumes from last.pt when the script is started again.
# Markers in runs/ptc_mech/<row lowercase>_s<S>/: R1_DONE, R1_DIVERGED, R1_FAILED (with the step).
set -u
ROW=${1:?row R1 or R1b}
SEED=${2:?seed}
case "$ROW" in R1|R1b) ;; *) echo "row must be R1 or R1b" >&2; exit 1 ;; esac
case "$SEED" in ''|*[!0-9]*) echo "seed must be a number" >&2; exit 1 ;; esac
W=${DINO_WORK:?DINO_WORK not set}
HERE=$W/results/ptc_mech
LOW=$(echo "$ROW" | tr 'A-Z' 'a-z')
OUT=$W/runs/ptc_mech/${LOW}_s$SEED
SH=$W/runs/ptc_mech/r1
RUN=$W/train_runs/ptc_mech/${ROW}_s$SEED
PY=${PM_PY:-python}
CARD=${PM_R1_CARD:-NVIDIA GeForce RTX 3090 Ti}
mkdir -p "$OUT" "$SH"
fail() { echo "[$(date -u +%FT%TZ)] FAILED: $1"; echo "$1" > "$OUT/R1_FAILED"; exit 1; }
log() { echo "[$(date -u +%FT%TZ)] [$ROW s$SEED] $*"; }
[ -e "$OUT/R1_DONE" ] && { log "done already"; exit 0; }
[ -e "$OUT/R1_DIVERGED" ] && { log "diverged (counts as a failed gate)"; exit 2; }
cd "$W/thread0-clothsize" || fail "no thread0-clothsize"
# shellcheck disable=SC1091
source repro/env.sh >/dev/null 2>&1 || fail "repro/env.sh"
export OMP_NUM_THREADS=8
(cd "$HERE" && sha256sum -c SHA256SUMS_pm_r1 >/dev/null) || fail "0 sha256"
(cd "$W/results/ptc_split" && grep -E ' (rs_train|rs_models)\.py$' SHA256SUMS | sha256sum -c - >/dev/null) || fail "0 rs_train.py / rs_models.py sha256"
(cd "$W/results/cloth_mid4" && sha256sum -c SHA256SUMS_m4_stage1 >/dev/null) || fail "0 cloth_mid4 sha256"
(cd "$W/results/lc6_patch" && sha256sum -c SHA256SUMS_stage1 SHA256SUMS_stage0 >/dev/null) || fail "0 lc6_patch sha256"
[ -e "$W/runs/cloth_mid4/stage1/STAGE1_DONE" ] || fail "0 the mid4 inputs (runs/cloth_mid4/stage1/STAGE1_DONE) are not there"
REF=$W/train_runs/cloth_mid4/PTC_s$SEED; [ "$ROW" = R1b ] && REF=$W/train_runs/ptc_mech/E3_s$SEED
[ -e "$REF/config.json" ] || fail "0 no $REF/config.json (V-pair's reference)"
gpu=$($PY -c "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')")
[ "$gpu" = "$CARD" ] || fail "0 the training card must be '$CARD' (27.5); card: $gpu"
log "card: $gpu (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-})"
passed() { $PY -c "import json, sys; sys.exit(0 if json.load(open(sys.argv[1]))['passed'] else 1)" "$1"; }
for c in info vtf; do
  f=$SH/$c.json; [ "$c" = vtf ] && f=$SH/v_tf.json
  [ -e "$f" ] || { CUDA_VISIBLE_DEVICES= $PY -I "$HERE/pm_r1.py" $c --out "$f" || fail "1 $c"; }
  passed "$f" || fail "1 $c not passed ($f)"
done
if [ ! -e "$OUT/bench.json" ]; then
  log "2 bench"
  $PY -I "$HERE/pm_r1.py" bench --row "$ROW" --steps 500 --out "$OUT/bench.json" || fail "2 bench"
fi
if [ ! -e "$RUN/TRAIN_DONE" ]; then
  log "3 training"
  R=""; [ -e "$RUN/last.pt" ] && R=--resume
  $PY -I "$HERE/pm_r1.py" train --row "$ROW" --seed "$SEED" $R &
  pid=$!
  if [ ! -e "$OUT/v_pair.json" ]; then
    until [ -e "$RUN/config.json" ] || ! kill -0 $pid 2>/dev/null; do sleep 5; done
    if [ -e "$RUN/config.json" ]; then
      CUDA_VISIBLE_DEVICES= $PY -I "$HERE/pm_r1.py" vpair --run "$RUN" --out "$OUT/v_pair.json"; vs=$?
      if [ $vs -ne 0 ]; then kill $pid 2>/dev/null; wait $pid; fail "3 V-pair (rc $vs, see $OUT/v_pair.json)"; fi
    fi
  fi
  wait $pid; rc=$?
  if [ $rc -ne 0 ] && [ -e "$RUN/NONFINITE" ]; then
    echo "{\"diverged\": [\"${ROW}_s$SEED\"], \"rule\": \"a non-finite loss fails the gate\"}" > "$OUT/status.json"
    log "diverged"; date -u +%FT%TZ > "$OUT/R1_DIVERGED"; exit 2
  fi
  [ $rc -eq 0 ] || fail "3 training rc $rc"
fi
[ -e "$OUT/v_pair.json" ] || { CUDA_VISIBLE_DEVICES= $PY -I "$HERE/pm_r1.py" vpair --run "$RUN" --out "$OUT/v_pair.json" || fail "3 V-pair"; }
date -u +%FT%TZ > "$OUT/R1_DONE"
log "$ROW seed $SEED done"
