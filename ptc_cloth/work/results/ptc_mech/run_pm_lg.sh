#!/usr/bin/env bash
# PT-C mechanism, row LG seed S (design results/lab/design/20261208_ptc_mechanism/design.md 34, 35; Lab, Designer 2026-12-08; Coder). Uses the mid4 inputs of
# cloth mid4 stage 1 as C did. Run by Hardware in tmux on the RTX 3090 Ti (34.4: GPU 0, after R1b, before T1-p8):
#   tmux new -d -s pm-lg-s0 'CUDA_VISIBLE_DEVICES=0 bash $DINO_WORK/results/ptc_mech/run_pm_lg.sh 0 2>&1 | tee -a $DINO_WORK/runs/ptc_mech/lg_s0/train.log'
# Steps (each skipped when its output exists):
#   0 sha256 of the code (SHA256SUMS_pm_lg, SHA256SUMS_pm_f2, lehami_diss dh_models.py, cloth_mid4 SHA256SUMS_m4_stage1, lc6_patch stage0 / stage1); the card
#   1 pm_lg.py info, vreduce (V-reduce-LG) and vel (V-EL) on the CPU -> runs/ptc_mech/lg/{info,v_reduce,v_el}.json; all must pass
#   2 r (34.4): bench (500 steps) at r = 16, then 4, then 0; the first whose 61,170 steps take <= 48 hours -> runs/ptc_mech/lg_s<S>/r.json
#     {"r", "skipped": false, "bench", "limit_hours", "rule"}; a bench that fails (e.g. out of memory) counts as not within; none -> r.json {"r": null,
#     "skipped": true} and LG_SKIPPED (tell Lab; 35: no verdict). V-spd of the initial model at that r -> lg_s<S>/v_spd_init.json (must pass).
#   3 training (PM_LG_R = r) -> train_runs/ptc_mech/LG_s<S>; as soon as config.json is written: pm_lg.py vpair (V-pair-LG against C mid4 of the seed)
#     -> lg_s<S>/v_pair.json; a failure stops the training (LG_VPAIR_FAILED, LG_FAILED). A non-finite loss is not run again (a diverged run fails the gate)
#     -> lg_s<S>/status.json {"diverged": ["LG_s<S>"]}, LG_DIVERGED. A run stopped by the host resumes from last.pt when the script is started again.
#   4 V-spd of the five checkpoints (100 sample frames each) -> lg_s<S>/v_spd_e26..e30.json; a failure writes LG_VSPD_FAILED and stops (no LG_DONE)
# Markers in runs/ptc_mech/lg_s<S>/: LG_DONE, LG_SKIPPED, LG_DIVERGED, LG_FAILED (with the step), LG_VPAIR_FAILED, LG_VSPD_FAILED.
set -u
SEED=${1:?seed}
case "$SEED" in ''|*[!0-9]*) echo "seed must be a number" >&2; exit 1 ;; esac
W=${DINO_WORK:?DINO_WORK not set}
HERE=$W/results/ptc_mech
OUT=$W/runs/ptc_mech/lg_s$SEED
SH=$W/runs/ptc_mech/lg
RJ=$OUT/r.json
RUN=$W/train_runs/ptc_mech/LG_s$SEED
PY=${PM_PY:-python}
LIMIT_H=${PM_LG_LIMIT_H:-48}
mkdir -p "$OUT" "$SH"
fail() { echo "[$(date -u +%FT%TZ)] FAILED: $1"; echo "$1" > "$OUT/LG_FAILED"; exit 1; }
log() { echo "[$(date -u +%FT%TZ)] [LG s$SEED] $*"; }
[ -e "$OUT/LG_DONE" ] && { log "done already"; exit 0; }
[ -e "$OUT/LG_DIVERGED" ] && { log "diverged (counts as a failed gate)"; exit 2; }
[ -e "$OUT/LG_SKIPPED" ] && { log "skipped: no r within $LIMIT_H hours (34.4; tell Lab)"; exit 3; }
[ -e "$OUT/LG_VPAIR_FAILED" ] && { log "V-pair failed before (LG_VPAIR_FAILED): not trained again; tell Engineer"; exit 1; }
cd "$W/thread0-clothsize" || fail "no thread0-clothsize"
# shellcheck disable=SC1091
source repro/env.sh >/dev/null 2>&1 || fail "repro/env.sh"
export OMP_NUM_THREADS=8
(cd "$HERE" && sha256sum -c SHA256SUMS_pm_lg SHA256SUMS_pm_f2 >/dev/null) || fail "0 sha256"
(cd "$W/results/lehami_diss" && grep ' dh_models.py$' SHA256SUMS | sha256sum -c - >/dev/null) || fail "0 dh_models.py sha256"
(cd "$W/results/cloth_mid4" && sha256sum -c SHA256SUMS_m4_stage1 >/dev/null) || fail "0 cloth_mid4 sha256"
(cd "$W/results/lc6_patch" && sha256sum -c SHA256SUMS_stage1 SHA256SUMS_stage0 >/dev/null) || fail "0 lc6_patch sha256"
[ -e "$W/runs/cloth_mid4/stage1/STAGE1_DONE" ] || fail "0 the mid4 inputs (runs/cloth_mid4/stage1/STAGE1_DONE) are not there"
gpu=$($PY -c "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')")
case "$gpu" in *"3090 Ti"*) ;; *) fail "0 LG trains on the RTX 3090 Ti (34.4); card: $gpu" ;; esac
log "card: $gpu (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-})"
passed() { $PY -c "import json, sys; sys.exit(0 if json.load(open(sys.argv[1]))['passed'] else 1)" "$1"; }
hours() { $PY -c "import json, sys; print(json.load(open(sys.argv[1]))['projected_hours'])" "$1"; }
within() { $PY -c "import sys; sys.exit(0 if float(sys.argv[1]) <= float(sys.argv[2]) else 1)" "$1" "$LIMIT_H"; }
for c in info vreduce vel; do
  f=$SH/$c.json; [ "$c" = vreduce ] && f=$SH/v_reduce.json; [ "$c" = vel ] && f=$SH/v_el.json
  [ -e "$f" ] || { CUDA_VISIBLE_DEVICES= $PY -I "$HERE/pm_lg.py" $c --out "$f" || fail "1 $c"; }
  passed "$f" || fail "1 $c not passed ($f)"
done
if [ ! -e "$RJ" ]; then
  R=""; CHOSEN=""
  for r in 16 4 0; do
    f=$OUT/bench_r$r.json
    [ -e "$f" ] || PM_LG_R=$r $PY -I "$HERE/pm_lg.py" bench --steps ${PM_LG_BENCH_STEPS:-500} --out "$f" || log "bench r=$r failed (counts as not within)"
    if [ -e "$f" ]; then h=$(hours "$f"); log "bench r=$r: $h hours"; if within "$h"; then R=$r; CHOSEN=$f; break; fi; fi
  done
  if [ -z "$R" ]; then
    echo "{\"r\": null, \"skipped\": true, \"limit_hours\": $LIMIT_H, \"rule\": \"design 34.4\"}" > "$RJ"
    date -u +%FT%TZ > "$OUT/LG_SKIPPED"; log "no r within $LIMIT_H hours: LG not run (34.4; tell Lab)"; exit 3
  fi
  echo "{\"r\": $R, \"skipped\": false, \"bench\": \"$CHOSEN\", \"limit_hours\": $LIMIT_H, \"rule\": \"design 34.4\"}" > "$RJ"
fi
R=$($PY -c "import json, sys; r = json.load(open(sys.argv[1]))['r']; print('' if r is None else r)" "$RJ")
[ -n "$R" ] || { date -u +%FT%TZ > "$OUT/LG_SKIPPED"; log "r.json says skipped"; exit 3; }
export PM_LG_R=$R
log "r = $R"
[ -e "$OUT/v_spd_init.json" ] || { $PY -I "$HERE/pm_lg.py" vspd --init --r "$R" --out "$OUT/v_spd_init.json" || fail "2 V-spd of the initial model"; }
passed "$OUT/v_spd_init.json" || fail "2 V-spd of the initial model not passed"
if [ ! -e "$RUN/TRAIN_DONE" ]; then
  log "3 training"
  RES=""; [ -e "$RUN/last.pt" ] && RES=--resume
  $PY -I "$HERE/pm_lg.py" train --seed "$SEED" $RES &
  pid=$!
  if [ ! -e "$OUT/v_pair.json" ]; then
    until [ -e "$RUN/config.json" ] || ! kill -0 $pid 2>/dev/null; do sleep 5; done
    if [ -e "$RUN/config.json" ]; then
      CUDA_VISIBLE_DEVICES= $PY -I "$HERE/pm_lg.py" vpair --run "$RUN" --out "$OUT/v_pair.json"; vs=$?
      if [ $vs -ne 0 ]; then kill $pid 2>/dev/null; wait $pid; date -u +%FT%TZ > "$OUT/LG_VPAIR_FAILED"; fail "3 V-pair-LG (rc $vs, see $OUT/v_pair.json; the training was stopped)"; fi
    fi
  fi
  wait $pid; rc=$?
  if [ $rc -ne 0 ] && [ -e "$RUN/NONFINITE" ]; then
    echo "{\"diverged\": [\"LG_s$SEED\"], \"rule\": \"a non-finite loss fails the gate\"}" > "$OUT/status.json"
    log "diverged"; date -u +%FT%TZ > "$OUT/LG_DIVERGED"; exit 2
  fi
  [ $rc -eq 0 ] || fail "3 training rc $rc"
fi
[ -e "$OUT/v_pair.json" ] || { CUDA_VISIBLE_DEVICES= $PY -I "$HERE/pm_lg.py" vpair --run "$RUN" --out "$OUT/v_pair.json" || { date -u +%FT%TZ > "$OUT/LG_VPAIR_FAILED"; fail "3 V-pair-LG"; }; }
for ks in 26:53014 27:55053 28:57092 29:59131 30:61170; do
  k=${ks%%:*}; s=${ks##*:}
  f=$OUT/v_spd_e$k.json
  [ -e "$f" ] || $PY -I "$HERE/pm_lg.py" vspd --run "$RUN" --step "$s" --out "$f"
  if ! passed "$f"; then date -u +%FT%TZ > "$OUT/LG_VSPD_FAILED"; fail "4 V-spd e$k not passed ($f)"; fi
done
date -u +%FT%TZ > "$OUT/LG_DONE"
log "LG seed $SEED done (r = $R)"
