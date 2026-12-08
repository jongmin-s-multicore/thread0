#!/usr/bin/env bash
# PT-C mechanism, row F2c seed S (F2b with the Gamma term limited; design results/lab/design/20261208_ptc_mechanism/design.md 37, de14bab1; Lab and Designer
# 2026-12-08; Coder). Uses the mid4 inputs of cloth mid4 stage 1 as C did. Run by Hardware in tmux on GPU 0, the RTX 3090 Ti (37.1, 37.6: after R1 and R1b):
#   tmux new -d -s pm-f2c-s0 'CUDA_VISIBLE_DEVICES=0 bash $DINO_WORK/results/ptc_mech/run_pm_f2c.sh 0 1,2 2>&1 | tee -a $DINO_WORK/runs/ptc_mech/f2c_s0/train.log'
# The second argument is the devices (37.2: "1,2" by default; "1,2,3" when the F2b diagnosis rule adds device 3: Lab / Engineer decide; an argument only).
# Steps (each skipped when its output exists):
#   0 sha256 of the code (SHA256SUMS_pm_f2c, SHA256SUMS_pm_f2, lehami_diss dh_models.py, cloth_mid4 SHA256SUMS_m4_stage1, lc6_patch stage0 / stage1); the card;
#     the mid4 inputs; F2b seed S's config (V-pair's reference)
#   1 c.json (CPU): pm_f2c.py c -> runs/ptc_mech/f2c_s<S>/c.json, then V-c -> v_c.json; both must pass
#   2 pm_f2c.py info, vreduce (V-reduce-F2c), vramp (V-ramp), vcap (V-cap, design 39) on the CPU -> runs/ptc_mech/f2c/{info,v_reduce,v_ramp,v_cap}.json; all must pass
#   3 V-bench-F2c (37.2): 500 steps with the devices and lambda held at 1 -> bench_d<devices>.json. Not finite and device 3 not in the devices: again with device 3
#     added; finite -> device 3 is used. Still not finite -> F2C_SKIPPED ("하지 않음 (bench 발산)", tell Lab). The devices used and why -> devices.json.
#   4 training (PM_F2C_DEVICES from devices.json) -> train_runs/ptc_mech/F2c_s<S>; as soon as config.json is written: pm_f2c.py vpair (against F2b of the seed)
#     -> v_pair.json; a failure stops the training (F2C_VPAIR_FAILED, F2C_FAILED). A non-finite loss is not run again (37.2: counts as a failed gate)
#     -> status.json {"diverged": ["F2c_s<S>"]}, F2C_DIVERGED. A run stopped by the host resumes from last.pt when the script is started again.
#   5 the limit statistics (37.3) of the five checkpoints -> gamma_e26..e30.json
# Markers in runs/ptc_mech/f2c_s<S>/: F2C_DONE, F2C_SKIPPED, F2C_DIVERGED, F2C_FAILED (with the step), F2C_VPAIR_FAILED.
set -u
SEED=${1:?seed}
DEV0=${2:-1,2}
case "$SEED" in ''|*[!0-9]*) echo "seed must be a number" >&2; exit 1 ;; esac
case "$DEV0" in 1,2|1,2,3) ;; *) echo "devices must be 1,2 or 1,2,3 (37.2)" >&2; exit 1 ;; esac
W=${DINO_WORK:?DINO_WORK not set}
HERE=$W/results/ptc_mech
OUT=$W/runs/ptc_mech/f2c_s$SEED
SH=$W/runs/ptc_mech/f2c
RUN=$W/train_runs/ptc_mech/F2c_s$SEED
PY=${PM_PY:-python}
export PM_F2C_C_FILE=$OUT/c.json
mkdir -p "$OUT" "$SH"
fail() { echo "[$(date -u +%FT%TZ)] FAILED: $1"; echo "$1" > "$OUT/F2C_FAILED"; exit 1; }
log() { echo "[$(date -u +%FT%TZ)] [F2c s$SEED] $*"; }
[ -e "$OUT/F2C_DONE" ] && { log "done already"; exit 0; }
[ -e "$OUT/F2C_DIVERGED" ] && { log "diverged (counts as a failed gate)"; exit 2; }
[ -e "$OUT/F2C_SKIPPED" ] && { log "skipped: the bench was not finite with device 3 either (37.2; tell Lab)"; exit 3; }
[ -e "$OUT/F2C_VPAIR_FAILED" ] && { log "V-pair failed before: not trained again; tell Engineer"; exit 1; }
cd "$W/thread0-clothsize" || fail "no thread0-clothsize"
# shellcheck disable=SC1091
source repro/env.sh >/dev/null 2>&1 || fail "repro/env.sh"
export OMP_NUM_THREADS=8
(cd "$HERE" && sha256sum -c SHA256SUMS_pm_f2c SHA256SUMS_pm_f2 >/dev/null) || fail "0 sha256"
(cd "$W/results/lehami_diss" && grep ' dh_models.py$' SHA256SUMS | sha256sum -c - >/dev/null) || fail "0 dh_models.py sha256"
(cd "$W/results/cloth_mid4" && sha256sum -c SHA256SUMS_m4_stage1 >/dev/null) || fail "0 cloth_mid4 sha256"
(cd "$W/results/lc6_patch" && sha256sum -c SHA256SUMS_stage1 SHA256SUMS_stage0 >/dev/null) || fail "0 lc6_patch sha256"
[ -e "$W/runs/cloth_mid4/stage1/STAGE1_DONE" ] || fail "0 the mid4 inputs (runs/cloth_mid4/stage1/STAGE1_DONE) are not there"
[ -e "$W/train_runs/ptc_mech/F2b_s$SEED/config.json" ] || fail "0 no train_runs/ptc_mech/F2b_s$SEED/config.json (V-pair's reference)"
gpu=$($PY -c "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')")
case "$gpu" in *"3090 Ti"*) ;; *) fail "0 F2c trains on the RTX 3090 Ti (37.1); card: $gpu" ;; esac
log "card: $gpu (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-})"
passed() { $PY -c "import json, sys; sys.exit(0 if json.load(open(sys.argv[1]))['passed'] else 1)" "$1"; }
finite() { $PY -c "import json, sys; sys.exit(0 if json.load(open(sys.argv[1])).get('finite') else 1)" "$1"; }
[ -e "$OUT/c.json" ] || { CUDA_VISIBLE_DEVICES= $PY -I "$HERE/pm_f2c.py" c --out "$OUT/c.json" || fail "1 c.json"; }
passed "$OUT/c.json" || fail "1 c.json not passed"
[ -e "$OUT/v_c.json" ] || { CUDA_VISIBLE_DEVICES= $PY -I "$HERE/pm_f2c.py" vc --out "$OUT/v_c.json" || fail "1 V-c"; }
passed "$OUT/v_c.json" || fail "1 V-c not passed"
for c in info vreduce vramp vcap; do
  f=$SH/$c.json; [ "$c" = vreduce ] && f=$SH/v_reduce.json; [ "$c" = vramp ] && f=$SH/v_ramp.json; [ "$c" = vcap ] && f=$SH/v_cap.json
  [ -e "$f" ] || { CUDA_VISIBLE_DEVICES= $PY -I "$HERE/pm_f2c.py" $c --out "$f" || fail "2 $c"; }
  passed "$f" || fail "2 $c not passed ($f)"
done
if [ ! -e "$OUT/devices.json" ]; then
  B0=$OUT/bench_d${DEV0//,/}.json
  [ -e "$B0" ] || { PM_F2C_DEVICES=$DEV0 $PY -I "$HERE/pm_f2c.py" bench --steps ${PM_F2C_BENCH_STEPS:-500} --out "$B0" || fail "3 bench (devices $DEV0)"; }
  if finite "$B0"; then
    echo "{\"devices\": [${DEV0}], \"why\": \"the argument (37.2); V-bench-F2c finite\", \"bench\": \"$B0\"}" > "$OUT/devices.json"
  elif [ "$DEV0" = "1,2" ]; then
    B1=$OUT/bench_d123.json
    [ -e "$B1" ] || { PM_F2C_DEVICES=1,2,3 $PY -I "$HERE/pm_f2c.py" bench --steps ${PM_F2C_BENCH_STEPS:-500} --out "$B1" || fail "3 bench (devices 1,2,3)"; }
    if finite "$B1"; then
      echo "{\"devices\": [1, 2, 3], \"why\": \"V-bench-F2c not finite with 1,2; finite with device 3 added (37.2)\", \"bench\": \"$B1\"}" > "$OUT/devices.json"
    else
      echo "{\"skipped\": true, \"why\": \"V-bench-F2c not finite with 1,2 nor with 1,2,3 (37.2): 하지 않음 (bench 발산)\"}" > "$OUT/devices.json"
    fi
  else
    echo "{\"skipped\": true, \"why\": \"V-bench-F2c not finite with 1,2,3 (37.2): 하지 않음 (bench 발산)\"}" > "$OUT/devices.json"
  fi
fi
DEV=$($PY -c "import json, sys; j = json.load(open(sys.argv[1])); print('' if j.get('skipped') else ','.join(str(x) for x in j['devices']))" "$OUT/devices.json")
[ -n "$DEV" ] || { date -u +%FT%TZ > "$OUT/F2C_SKIPPED"; log "bench not finite: F2c not run (37.2; tell Lab)"; exit 3; }
export PM_F2C_DEVICES=$DEV
log "devices $DEV"
if [ ! -e "$RUN/TRAIN_DONE" ]; then
  log "4 training"
  RES=""; [ -e "$RUN/last.pt" ] && RES=--resume
  $PY -I "$HERE/pm_f2c.py" train --seed "$SEED" $RES &
  pid=$!
  if [ ! -e "$OUT/v_pair.json" ]; then
    until [ -e "$RUN/config.json" ] || ! kill -0 $pid 2>/dev/null; do sleep 5; done
    if [ -e "$RUN/config.json" ]; then
      CUDA_VISIBLE_DEVICES= $PY -I "$HERE/pm_f2c.py" vpair --run "$RUN" --out "$OUT/v_pair.json"; vs=$?
      if [ $vs -ne 0 ]; then kill $pid 2>/dev/null; wait $pid; date -u +%FT%TZ > "$OUT/F2C_VPAIR_FAILED"; fail "4 V-pair-F2c (rc $vs, see $OUT/v_pair.json; the training was stopped)"; fi
    fi
  fi
  wait $pid; rc=$?
  if [ $rc -ne 0 ] && [ -e "$RUN/NONFINITE" ]; then
    echo "{\"diverged\": [\"F2c_s$SEED\"], \"rule\": \"a non-finite loss fails the gate (37.2)\"}" > "$OUT/status.json"
    log "diverged"; date -u +%FT%TZ > "$OUT/F2C_DIVERGED"; exit 2
  fi
  [ $rc -eq 0 ] || fail "4 training rc $rc"
fi
[ -e "$OUT/v_pair.json" ] || { CUDA_VISIBLE_DEVICES= $PY -I "$HERE/pm_f2c.py" vpair --run "$RUN" --out "$OUT/v_pair.json" || { date -u +%FT%TZ > "$OUT/F2C_VPAIR_FAILED"; fail "4 V-pair-F2c"; }; }
for ks in 26:53014 27:55053 28:57092 29:59131 30:61170; do
  k=${ks%%:*}; s=${ks##*:}
  f=$OUT/gamma_e$k.json
  [ -e "$f" ] || $PY -I "$HERE/pm_f2c.py" gstats --run "$RUN" --step "$s" --out "$f" || fail "5 gstats e$k"
done
date -u +%FT%TZ > "$OUT/F2C_DONE"
log "F2c seed $SEED done (devices $DEV)"
