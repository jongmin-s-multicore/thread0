#!/usr/bin/env bash
# PT-C mechanism, rows F2a / F2b seed S (PT-B with a velocity-dependent force, trained as C; design results/lab/design/20261208_ptc_mechanism/design.md 14.3,
# 14.5, 14.6, 9e5a33c5; Lab and Designer 2026-12-08; Coder). Uses the mid4 inputs of cloth mid4 stage 1 (runs/cloth_mid4/stage1/STAGE1_DONE) as C did.
# Run by Hardware in tmux; the card per design 14.5 (F2b: GPU 0, RTX 3090 Ti; F2a: GPU 1, RTX 3090; another card stops the script):
#   tmux new -d -s pm-f2b-s0 'CUDA_VISIBLE_DEVICES=0 bash $DINO_WORK/results/ptc_mech/run_pm_f2.sh F2b 0 2>&1 | tee -a $DINO_WORK/runs/ptc_mech/f2b_s0/train.log'
#   tmux new -d -s pm-f2a-s0 'CUDA_VISIBLE_DEVICES=1 bash $DINO_WORK/results/ptc_mech/run_pm_f2.sh F2a 0 2>&1 | tee -a $DINO_WORK/runs/ptc_mech/f2a_s0/train.log'
# Steps (each is skipped when its output exists):
#   0 sha256 of the code (SHA256SUMS_pm_f2, cloth_mid4's SHA256SUMS_m4_stage1, lehami_diss's SHA256SUMS, lc6_patch's SHA256SUMS_stage1 / stage0); the card
#   1 pm_f2.py info, vreduce, vgamma on the CPU (shared by both arms) -> runs/ptc_mech/f2/{info,v_reduce,v_gamma}.json; all must pass
#   2 bench, 200 steps of the arm -> bench.json; design 14.5: projected hours > 24 -> F2_OVERTIME, the training does not start (tell Lab; the batch is not changed)
#   3 training -> train_runs/ptc_mech/<ARM>_s<S>; as soon as config.json is written: pm_f2.py vone against C mid4 of the seed (v_one.json), a failure stops
#     the training. A non-finite loss is not run again (design 14.3: a diverged run fails the gate) -> status.json, F2_DIVERGED. A run stopped by the host
#     resumes from last.pt when the script is started again.
# Markers in runs/ptc_mech/<arm lowercase>_s<S>/: F2_DONE, F2_OVERTIME, F2_DIVERGED, F2_FAILED (with the step).
set -u
ARM=${1:?arm F2a or F2b}
SEED=${2:?seed (0, 1, ...)}
case "$ARM" in F2a) CARD0="NVIDIA GeForce RTX 3090" ;; F2b) CARD0="NVIDIA GeForce RTX 3090 Ti" ;; *) echo "arm must be F2a or F2b" >&2; exit 1 ;; esac
case "$SEED" in ''|*[!0-9]*) echo "seed must be a number" >&2; exit 1 ;; esac
W=${DINO_WORK:?DINO_WORK not set}
HERE=$W/results/ptc_mech
LOW=$(echo "$ARM" | tr 'A-Z' 'a-z')
OUT=$W/runs/ptc_mech/${LOW}_s$SEED
SH=$W/runs/ptc_mech/f2
RUN=$W/train_runs/ptc_mech/${ARM}_s$SEED
PY=${PM_PY:-python}
CARD=${PM_F2_CARD:-$CARD0}
mkdir -p "$OUT" "$SH"
fail() { echo "[$(date -u +%FT%TZ)] FAILED: $1"; echo "$1" > "$OUT/F2_FAILED"; exit 1; }
log() { echo "[$(date -u +%FT%TZ)] [$ARM s$SEED] $*"; }
[ -e "$OUT/F2_DONE" ] && { log "done already"; exit 0; }
[ -e "$OUT/F2_DIVERGED" ] && { log "diverged (counts as a failed gate)"; exit 2; }
[ -e "$OUT/F2_OVERTIME" ] && { log "bench over 24 hours: waits for Lab (remove F2_OVERTIME only on Lab's word)"; exit 3; }
cd "$W/thread0-clothsize" || fail "no thread0-clothsize"
# shellcheck disable=SC1091
source repro/env.sh >/dev/null 2>&1 || fail "repro/env.sh"
export OMP_NUM_THREADS=8

(cd "$HERE" && sha256sum -c SHA256SUMS_pm_f2 >/dev/null) || fail "0 sha256"
(cd "$W/results/cloth_mid4" && sha256sum -c SHA256SUMS_m4_stage1 >/dev/null) || fail "0 cloth_mid4 sha256"
(cd "$W/results/lehami_diss" && grep ' dh_models.py$' SHA256SUMS | sha256sum -c - >/dev/null) || fail "0 dh_models.py sha256"
(cd "$W/results/lc6_patch" && sha256sum -c SHA256SUMS_stage1 SHA256SUMS_stage0 >/dev/null) || fail "0 lc6_patch sha256"
[ -e "$W/runs/cloth_mid4/stage1/STAGE1_DONE" ] || fail "0 the mid4 inputs (runs/cloth_mid4/stage1/STAGE1_DONE) are not there"
[ -e "$W/train_runs/cloth_mid4/PTC_s$SEED/config.json" ] || fail "0 no train_runs/cloth_mid4/PTC_s$SEED/config.json (V-one-change's reference)"
gpu=$($PY -c "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')")
[ "$gpu" = "$CARD" ] || fail "0 the training card of $ARM must be '$CARD' (design 14.5); card: $gpu"
log "card: $gpu (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-})"
passed() { $PY -c "import json, sys; sys.exit(0 if json.load(open(sys.argv[1]))['passed'] else 1)" "$1"; }

for c in info vreduce vgamma; do
  f=$SH/$c.json
  [ -e "$f" ] || { CUDA_VISIBLE_DEVICES= $PY -I "$HERE/pm_f2.py" $c --out "$f" || fail "1 $c"; }
  passed "$f" || fail "1 $c not passed ($f)"
done
if [ ! -e "$OUT/bench.json" ]; then
  log "2 bench ($ARM)"
  $PY -I "$HERE/pm_f2.py" bench --arm "$ARM" --batch 8 --clip 13 --steps 200 --out "$OUT/bench.json" || fail "2 bench"
fi
hours=$($PY -c "import json, sys; print(json.load(open(sys.argv[1]))['projected_hours'])" "$OUT/bench.json") || fail "2 read bench"
log "bench: projected $hours hours"
if $PY -c "import sys; sys.exit(0 if float(sys.argv[1]) > 24 else 1)" "$hours"; then
  date -u +%FT%TZ > "$OUT/F2_OVERTIME"; log "projected hours > 24: not started (design 14.5; tell Lab)"; exit 3
fi

if [ ! -e "$RUN/TRAIN_DONE" ]; then
  log "3 training"
  R=""; [ -e "$RUN/last.pt" ] && R=--resume
  $PY -I "$HERE/pm_f2.py" train --arm "$ARM" --seed "$SEED" $R &
  pid=$!
  if [ ! -e "$OUT/v_one.json" ]; then
    until [ -e "$RUN/config.json" ] || ! kill -0 $pid 2>/dev/null; do sleep 5; done
    if [ -e "$RUN/config.json" ]; then
      CUDA_VISIBLE_DEVICES= $PY -I "$HERE/pm_f2.py" vone --run "$RUN" --out "$OUT/v_one.json"; vs=$?
      if [ $vs -ne 0 ]; then kill $pid 2>/dev/null; wait $pid; fail "3 V-one-change (rc $vs, see $OUT/v_one.json)"; fi
    fi
  fi
  wait $pid; rc=$?
  if [ $rc -ne 0 ] && [ -e "$RUN/NONFINITE" ]; then
    echo "{\"diverged\": [\"${ARM}_s$SEED\"], \"rule\": \"a non-finite loss fails the gate (design 14.3)\"}" > "$OUT/status.json"
    log "diverged"; date -u +%FT%TZ > "$OUT/F2_DIVERGED"; exit 2
  fi
  [ $rc -eq 0 ] || fail "3 training rc $rc"
fi
[ -e "$OUT/v_one.json" ] || { CUDA_VISIBLE_DEVICES= $PY -I "$HERE/pm_f2.py" vone --run "$RUN" --out "$OUT/v_one.json" || fail "3 V-one-change"; }
date -u +%FT%TZ > "$OUT/F2_DONE"
log "$ARM seed $SEED done"
