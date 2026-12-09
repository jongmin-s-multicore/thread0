#!/usr/bin/env bash
# PT-C mechanism, rows T1q1, T1q8, T1p8 seed S, second version of run_pm_t1.sh (Engineer 2026-12-08, 27: V-pair as soon as config.json is written and a
# failure stops the run; a missing pair leaves a marker). run_pm_t1.sh (passed, SHA256SUMS_pm_t1 8f59122a) is not changed.
# First version's header:
# PT-C mechanism, rows T1q1, T1q8, T1p8 seed S (design results/lab/design/20261208_ptc_mechanism/design.md 16.1, 16.3, 16.6; Lab and Designer 2026-12-08;
# Coder). Uses the mid4 inputs of cloth mid4 stage 1 as C did. Run by Hardware in tmux; the card per 16.3 (T1q1: GPU 1, an RTX 3090; T1q8 and T1p8: the card
# that is free first, an RTX 3090 or 3090 Ti; recorded):
#   tmux new -d -s pm-t1q1-s0 'CUDA_VISIBLE_DEVICES=1 bash $DINO_WORK/results/ptc_mech/run_pm_t1_v2.sh T1q1 0 2>&1 | tee -a $DINO_WORK/runs/ptc_mech/t1q1_s0/train.log'
# Steps (each skipped when its output exists):
#   0 sha256 of the code (SHA256SUMS_pm_t1, SHA256SUMS_pm_f2, lehami_diss dh_models.py, cloth_mid4 SHA256SUMS_m4_stage1, lc6_patch stage0 / stage1); the card
#   1 pm_t1.py info and vsub (V-substep) on the CPU, shared by the rows -> runs/ptc_mech/t1/{info,v_sub}.json; both must pass
#   2 m (16.3): T1q8 benches m = 8, 4, 2 (500 steps; with gradient checkpointing when the plain bench fails) and takes the first m whose 61,170 steps take
#     <= 48 hours -> runs/ptc_mech/t1q8_s0/m.json; none: T1_SKIPPED (tell Lab). T1p8 waits for m.json and benches that m (the same checkpointing rule).
#     T1q1 benches m = 1.
#   3 training -> train_runs/ptc_mech/<ROW>_s<S> (--ckpt when the chosen bench needed it). A non-finite loss is not run again (16.2: a diverged run fails the
#     gate) -> status.json, T1_DIVERGED. A run stopped by the host resumes from last.pt when the script is started again.
#   4 V-pair (16.6), second version: T1q8 against T1q1, T1p8 against F2a -> v_pair.json.
#     - as soon as the run's config.json is written (as E6 and R1), when the pair's config.json is there: a failure kills the training, writes
#       T1_VPAIR_FAILED and T1_FAILED and stops (no T1_DONE).
#     - the pair's config.json is not there: a log line and the marker T1_VPAIR_PENDING (the pair's path); the training goes on. After the training the check
#       is tried again; still no pair: T1_DONE is written with T1_VPAIR_PENDING kept. Started again later (T1_DONE and T1_VPAIR_PENDING present), the script
#       runs only the V-pair when the pair's config.json is there (pass: T1_VPAIR_PENDING removed; fail: T1_VPAIR_FAILED, exit 1).
#     T1q1 has no pair.
# Markers in runs/ptc_mech/<row lowercase>_s<S>/: T1_DONE, T1_SKIPPED, T1_DIVERGED, T1_FAILED (with the step), T1_VPAIR_FAILED, T1_VPAIR_PENDING.
set -u
ROW=${1:?row T1q1, T1q8 or T1p8}
SEED=${2:?seed}
case "$ROW" in T1q1|T1q8|T1p8) ;; *) echo "row must be T1q1, T1q8 or T1p8" >&2; exit 1 ;; esac
case "$SEED" in ''|*[!0-9]*) echo "seed must be a number" >&2; exit 1 ;; esac
W=${DINO_WORK:?DINO_WORK not set}
HERE=$W/results/ptc_mech
LOW=$(echo "$ROW" | tr 'A-Z' 'a-z')
OUT=$W/runs/ptc_mech/${LOW}_s$SEED
SH=$W/runs/ptc_mech/t1
MJ=$W/runs/ptc_mech/t1q8_s$SEED/m.json
RUN=$W/train_runs/ptc_mech/${ROW}_s$SEED
PY=${PM_PY:-python}
LIMIT_H=${PM_T1_LIMIT_H:-48}
mkdir -p "$OUT" "$SH"
case "$ROW" in T1q8) PAIR=$W/train_runs/ptc_mech/T1q1_s$SEED ;; T1p8) PAIR=$W/train_runs/ptc_mech/F2a_s$SEED ;; *) PAIR="" ;; esac
fail() { echo "[$(date -u +%FT%TZ)] FAILED: $1"; echo "$1" > "$OUT/T1_FAILED"; exit 1; }
log() { echo "[$(date -u +%FT%TZ)] [$ROW s$SEED] $*"; }
[ -e "$OUT/T1_DIVERGED" ] && { log "diverged (16.2: counts as a failed gate)"; exit 2; }
[ -e "$OUT/T1_SKIPPED" ] && { log "skipped: no m within $LIMIT_H hours (16.3; tell Lab)"; exit 3; }
cd "$W/thread0-clothsize" || fail "no thread0-clothsize"
# shellcheck disable=SC1091
source repro/env.sh >/dev/null 2>&1 || fail "repro/env.sh"
export OMP_NUM_THREADS=8
(cd "$HERE" && sha256sum -c SHA256SUMS_pm_t1 SHA256SUMS_pm_t1_v2 SHA256SUMS_pm_f2 >/dev/null) || fail "0 sha256"
(cd "$W/results/lehami_diss" && grep ' dh_models.py$' SHA256SUMS | sha256sum -c - >/dev/null) || fail "0 dh_models.py sha256"
(cd "$W/results/cloth_mid4" && sha256sum -c SHA256SUMS_m4_stage1 >/dev/null) || fail "0 cloth_mid4 sha256"
(cd "$W/results/lc6_patch" && sha256sum -c SHA256SUMS_stage1 SHA256SUMS_stage0 >/dev/null) || fail "0 lc6_patch sha256"
[ -e "$W/runs/cloth_mid4/stage1/STAGE1_DONE" ] || fail "0 the mid4 inputs (runs/cloth_mid4/stage1/STAGE1_DONE) are not there"
vpair() {  # runs pm_t1.py vpair against the pair; 0 pass, 1 fail, 2 no pair config
  [ -n "$PAIR" ] || return 0
  if [ ! -e "$PAIR/config.json" ]; then
    log "V-pair waits: no $PAIR/config.json (T1_VPAIR_PENDING)"; echo "$PAIR" > "$OUT/T1_VPAIR_PENDING"; return 2
  fi
  CUDA_VISIBLE_DEVICES= $PY -I "$HERE/pm_t1.py" vpair --a "$PAIR" --b "$RUN" --out "$OUT/v_pair.json"; local vs=$?
  if [ $vs -ne 0 ]; then log "V-pair failed (rc $vs, see $OUT/v_pair.json)"; date -u +%FT%TZ > "$OUT/T1_VPAIR_FAILED"; return 1; fi
  rm -f "$OUT/T1_VPAIR_PENDING"; log "V-pair passed against $PAIR"; return 0
}
if [ -e "$OUT/T1_DONE" ]; then
  if [ -e "$OUT/T1_VPAIR_PENDING" ] && [ ! -e "$OUT/v_pair.json" ]; then
    vpair; vs=$?
    [ $vs -eq 1 ] && exit 1
  fi
  log "done already"; exit 0
fi
[ -e "$OUT/T1_VPAIR_FAILED" ] && { log "V-pair failed before (T1_VPAIR_FAILED): not trained again; tell Engineer"; exit 1; }
gpu=$($PY -c "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')")
case "$ROW:$gpu" in "T1q1:NVIDIA GeForce RTX 3090") ;; T1q8:"NVIDIA GeForce RTX 3090"|T1q8:"NVIDIA GeForce RTX 3090 Ti"|T1p8:"NVIDIA GeForce RTX 3090"|T1p8:"NVIDIA GeForce RTX 3090 Ti") ;;
  *) fail "0 the training card of $ROW must be an RTX 3090 (T1q1) or an RTX 3090 / 3090 Ti (T1q8, T1p8; 16.3); card: $gpu" ;; esac
log "card: $gpu (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-})"
passed() { $PY -c "import json, sys; sys.exit(0 if json.load(open(sys.argv[1]))['passed'] else 1)" "$1"; }
hours() { $PY -c "import json, sys; print(json.load(open(sys.argv[1]))['projected_hours'])" "$1"; }
within() { $PY -c "import sys; sys.exit(0 if float(sys.argv[1]) <= float(sys.argv[2]) else 1)" "$1" "$LIMIT_H"; }
for c in info vsub; do
  f=$SH/$c.json; [ "$c" = vsub ] && f=$SH/v_sub.json
  [ -e "$f" ] || { CUDA_VISIBLE_DEVICES= $PY -I "$HERE/pm_t1.py" $c --out "$f" || fail "1 $c"; }
  passed "$f" || fail "1 $c not passed ($f)"
done
bench() {  # $1 = m; writes $OUT/bench_m$1.json (plain) or bench_m$1_ckpt.json; echoes the file and the checkpointing flag
  local f=$OUT/bench_m$1.json fc=$OUT/bench_m$1_ckpt.json
  if [ ! -e "$f" ] && [ ! -e "$fc" ]; then
    $PY -I "$HERE/pm_t1.py" bench --row "$ROW" --m "$1" --steps 500 --out "$f" >&2 || { log "bench m=$1 failed without checkpointing; again with it" >&2;
      $PY -I "$HERE/pm_t1.py" bench --row "$ROW" --m "$1" --ckpt --steps 500 --out "$fc" >&2 || fail "2 bench m=$1 failed with checkpointing too"; }
  fi
  if [ -e "$f" ]; then echo "$f 0"; else echo "$fc 1"; fi
}
case "$ROW" in
  T1q1) read -r BF CK < <(bench 1); M=1 ;;
  T1q8)
    if [ ! -e "$MJ" ]; then
      M=""; CHOSEN=""
      for m in 8 4 2; do
        read -r BF CK < <(bench "$m"); h=$(hours "$BF"); log "bench m=$m: $h hours (checkpointing $CK)"
        if within "$h"; then M=$m; CHOSEN="$BF"; break; fi
      done
      if [ -z "$M" ]; then date -u +%FT%TZ > "$OUT/T1_SKIPPED"; log "no m within $LIMIT_H hours: T1q8 and T1p8 not run (16.3; tell Lab)"; exit 3; fi
      echo "{\"m\": $M, \"checkpointing\": $([ "$CK" = 1 ] && echo true || echo false), \"bench\": \"$CHOSEN\", \"limit_hours\": $LIMIT_H, \"rule\": \"design 16.3\"}" > "$MJ"
    fi
    M=$($PY -c "import json, sys; print(json.load(open(sys.argv[1]))['m'])" "$MJ"); read -r BF CK < <(bench "$M") ;;
  T1p8)
    [ -e "$MJ" ] || fail "2 no $MJ: T1p8 waits for T1q8's bench (16.3)"
    M=$($PY -c "import json, sys; print(json.load(open(sys.argv[1]))['m'])" "$MJ"); read -r BF CK < <(bench "$M") ;;
esac
log "m = $M; checkpointing $CK; bench $(hours "$BF") hours"
export PM_T1_M=$M
if [ ! -e "$RUN/TRAIN_DONE" ]; then
  log "3 training"
  R=""; [ -e "$RUN/last.pt" ] && R=--resume
  C=""; [ "$CK" = 1 ] && C=--ckpt
  $PY -I "$HERE/pm_t1.py" train --row "$ROW" --seed "$SEED" --m "$M" $C $R &
  pid=$!
  if [ -n "$PAIR" ] && [ ! -e "$OUT/v_pair.json" ]; then
    until [ -e "$RUN/config.json" ] || ! kill -0 $pid 2>/dev/null; do sleep 5; done
    if [ -e "$RUN/config.json" ]; then
      vpair; vs=$?
      if [ $vs -eq 1 ]; then kill $pid 2>/dev/null; wait $pid; fail "4 V-pair (see $OUT/v_pair.json; the training was stopped)"; fi
    fi
  fi
  wait $pid; rc=$?
  if [ $rc -ne 0 ] && [ -e "$RUN/NONFINITE" ]; then
    echo "{\"diverged\": [\"${ROW}_s$SEED\"], \"rule\": \"a non-finite loss fails the gate (design 16.2)\"}" > "$OUT/status.json"
    log "diverged"; date -u +%FT%TZ > "$OUT/T1_DIVERGED"; exit 2
  fi
  [ $rc -eq 0 ] || fail "3 training rc $rc"
fi
if [ -n "$PAIR" ] && [ ! -e "$OUT/v_pair.json" ]; then
  vpair; vs=$?
  [ $vs -eq 1 ] && fail "4 V-pair (see $OUT/v_pair.json)"
  [ $vs -eq 2 ] && log "T1_DONE with T1_VPAIR_PENDING: start this script again when $PAIR/config.json is there"
fi
date -u +%FT%TZ > "$OUT/T1_DONE"
log "$ROW seed $SEED done"
