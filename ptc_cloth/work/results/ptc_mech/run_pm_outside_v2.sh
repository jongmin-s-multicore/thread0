#!/usr/bin/env bash
# PT-C mechanism, v2 of run_pm_outside.sh (Engineer V of 46e27070: F2c's c.json is checked against the shipped inputs.json before every F2c step;
# the V-bench uses pm_f2c_v2.py bench (the last step's loss terms recorded) and pm_outside_v2.py f2cdev writes devices.json with "attempts" (Analyst) and the
# V-bench record f2c_vbench.json (design 47, Designer), both 2026-12-08). The rest is run_pm_outside.sh unchanged.
# One row of design 44.2 on a card outside this machine: F2c, LG, T1q8, T1p8 (seed 0), E3, E6 (seed 1) (design
# results/lab/design/20261208_ptc_mechanism/design.md 20, 44, 45; ptc_cloth/OUTSIDE_RUNS_v2.md; Lab and Designer 2026-12-08; Coder). One card. Run from anywhere:
#   DINO_WORK=<work folder> DATASET_DIR=<folder holding cloth_sim/> PM_PY=<python> RUN_ID=<your id> CUDA_VISIBLE_DEVICES=0 \
#     bash $DINO_WORK/results/ptc_mech/run_pm_outside_v2.sh <ROW> [<F2c devices: 1,2 or 1,2,3>] 2>&1 | tee -a $DINO_WORK/runs/ptc_mech/outside_<ROW>.log
# One row at a time, in the order F2c, LG, T1q8, T1p8, E3, E6 (44.2; T1p8 needs T1q8's m.json). F2c's devices come from the F2b diagnosis (design 38; Lab writes
# them in the issue); the default is 1,2.
# Steps (each skipped when its output exists):
#   0 sha256 of the code (SHA256SUMS_pm_outside and _v2, the row's SHA256SUMS, cloth_mid4 SHA256SUMS_m4_stage1, lc6_patch stage0 / stage1, lehami_diss dh_models.py);
#     the data; one card; the shipped folder $DINO_WORK/outside_refs (inputs.json)
#   1 pm_outside.py prep (once for every row): the mid4 inputs in $DINO_WORK/data_ssd/cloth_mid4 (the copied files and the tokens encoded on this card)
#   2 the row's CPU checks (as on this machine)
#   3 the row's bench on this card (44.2: m and r are chosen on the card that trains): LG r = 16, 4, 0 and T1q8 m = 8, 4, 2 by the 48-hour rule; T1p8 takes
#     T1q8's m; F2c V-bench-F2c (lambda 1; not finite -> device 3 added once; still not finite -> F2C_SKIPPED); E3, E6 a recorded bench
#   4 the training through pm_outside.py run (TF32 off: precision.json); as soon as config.json is written, pm_outside.py early (V-recipe against the shipped
#     reference config); a failure stops the training. A non-finite loss is not run again (a diverged run fails the gate): status.json {"diverged": [...]}.
#   5 LG only: V-spd of the five checkpoints. run.json (card, driver, torch, CUDA, seconds), then pm_outside.py pack -> $DINO_WORK/upload/runs/<ROW>_s<S>_<card>_<RUN_ID>/
# Markers in $DINO_WORK/runs/ptc_mech/<row lowercase>_s<S>/: OUT_DONE, OUT_SKIPPED, OUT_DIVERGED, OUT_FAILED (with the step).
set -u
ROW=${1:?row F2c, LG, T1q8, T1p8, E3 or E6}
case "$ROW" in F2c|LG|T1q8|T1p8) SEED=0 ;; E3|E6) SEED=1 ;; *) echo "row must be F2c, LG, T1q8, T1p8, E3 or E6" >&2; exit 1 ;; esac
DEV0=${2:-1,2}
case "$DEV0" in 1,2|1,2,3) ;; *) echo "F2c devices must be 1,2 or 1,2,3" >&2; exit 1 ;; esac
W=${DINO_WORK:?set DINO_WORK}
D=${DATASET_DIR:?set DATASET_DIR (the folder that holds cloth_sim/)}
ID=${RUN_ID:?set RUN_ID (letters, digits, - or _; no e-mail address)}
case "$ID" in *[!A-Za-z0-9_-]*|'') echo "RUN_ID: letters, digits, - or _ only" >&2; exit 1 ;; esac
HERE=$W/results/ptc_mech
REFS=${PM_OUT_REFS:-$W/outside_refs}
LOW=$(echo "$ROW" | tr 'A-Z' 'a-z')
OUT=$W/runs/ptc_mech/${LOW}_s$SEED
RUN=$W/train_runs/ptc_mech/${ROW}_s$SEED
PY=${PM_PY:-python}
LIMIT_H=${PM_OUT_LIMIT_H:-48}
export FT_DATA=$D PM_DATA=$D M4_DATA=${M4_DATA:-$W/data_ssd/cloth_mid4}
mkdir -p "$OUT"
T0=$(date +%s)
fail() { echo "[$(date -u +%FT%TZ)] FAILED: $1"; echo "$1" > "$OUT/OUT_FAILED"; exit 1; }
log() { echo "[$(date -u +%FT%TZ)] [$ROW s$SEED outside] $*"; }
[ -e "$OUT/OUT_DONE" ] && { log "done already (the upload folder is under $W/upload/runs)"; exit 0; }
[ -e "$OUT/OUT_DIVERGED" ] && { log "diverged (counts as a failed gate; the upload folder is under $W/upload/runs)"; exit 2; }
[ -e "$OUT/OUT_SKIPPED" ] && { log "skipped (see $OUT); tell us in the issue"; exit 3; }
cd "$W/thread0-clothsize" || fail "0 no $W/thread0-clothsize (OUTSIDE_RUNS_v2.md, setup)"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
case "$ROW" in F2c) SUMS="SHA256SUMS_pm_f2c SHA256SUMS_pm_f2" ;; LG) SUMS="SHA256SUMS_pm_lg SHA256SUMS_pm_f2" ;; T1*) SUMS="SHA256SUMS_pm_t1 SHA256SUMS_pm_f2" ;;
  E3) SUMS="SHA256SUMS_pm_train1" ;; E6) SUMS="SHA256SUMS_pm_e6" ;; esac
(cd "$HERE" && sha256sum -c SHA256SUMS_pm_outside SHA256SUMS_pm_outside_v2 $SUMS >/dev/null) || fail "0 sha256 of results/ptc_mech (copy the files unchanged)"
(cd "$W/results/cloth_mid4" && sha256sum -c SHA256SUMS_m4_stage1 >/dev/null) || fail "0 sha256 of results/cloth_mid4"
[ "$ROW" = E6 ] && { (cd "$W/results/cloth_mid4" && sha256sum -c SHA256SUMS_m4_m SHA256SUMS_m4_m_v2 >/dev/null) || fail "0 sha256 of results/cloth_mid4 (M)"; }
(cd "$W/results/lc6_patch" && sha256sum -c SHA256SUMS_stage0 SHA256SUMS_stage1 >/dev/null) || fail "0 sha256 of results/lc6_patch"
(cd "$W/results/lehami_diss" && grep ' dh_models.py$' SHA256SUMS | sha256sum -c - >/dev/null) || fail "0 sha256 of dh_models.py"
[ -e "$REFS/inputs.json" ] || fail "0 no $REFS/inputs.json (copy ptc_cloth/work/outside_refs to \$DINO_WORK/outside_refs)"
for s in a060_train a080_train a125_train a160_train ind_train; do
  [ -e "$D/cloth_sim/$s/metadata.pt" ] || fail "0 no $D/cloth_sim/$s/metadata.pt (download the dataset hanbin5/cloth-sim into $D/cloth_sim)"
done
probe=$($PY -c "import torch; p = torch.cuda.get_device_properties(0); print(torch.cuda.device_count(), torch.cuda.get_device_name(0), p.total_memory // 2**30, torch.__version__, sep='|')") \
  || fail "0 torch cannot see a CUDA card"
IFS='|' read -r NCARD CARD MEM TORCHV <<< "$probe"
[ "$NCARD" = 1 ] || fail "0 $NCARD cards visible: set CUDA_VISIBLE_DEVICES to one card (batch 8 on one card)"
log "card: $CARD, $MEM GiB; torch $TORCHV"
[ -e "$M4_DATA/cache/CACHE_DONE" ] || { log "1 prep (mid4 inputs, tokens on this card)"; $PY -I "$HERE/pm_outside.py" prep --refdir "$REFS" || fail "1 prep"; }
PR() { $PY -I "$HERE/pm_outside.py" run --record "$OUT" -- "$@"; }
CPU() { CUDA_VISIBLE_DEVICES= $PY -I "$HERE/pm_outside.py" run -- "$@"; }
passed() { $PY -c "import json, sys; d = json.load(open(sys.argv[1])); sys.exit(0 if d.get('passed', d.get('shared_equal')) else 1)" "$1"; }
finite() { $PY -c "import json, sys; sys.exit(0 if json.load(open(sys.argv[1])).get('finite') else 1)" "$1"; }
hours() { $PY -c "import json, sys; print(json.load(open(sys.argv[1]))['projected_hours'])" "$1"; }
within() { $PY -c "import sys; sys.exit(0 if float(sys.argv[1]) <= float(sys.argv[2]) else 1)" "$1" "$LIMIT_H"; }
check() {  # check <json> <module> <cmd> [args...]: run a CPU check once, it must pass
  local f=$1; shift
  [ -e "$f" ] || { CPU "$@" --out "$f" || fail "2 $2 $3"; }
  passed "$f" || fail "2 $2 $3 not passed ($f)"
}
TRAIN=(); ENVS=()
case "$ROW" in
  F2c)
    mkdir -p "$W/runs/ptc_mech/f2c"
    [ -e "$OUT/c.json" ] || cp "$REFS/f2c_c.json" "$OUT/c.json"
    $PY -I "$HERE/pm_outside_v2.py" csha --refdir "$REFS" --name f2c_c.json --file "$OUT/c.json" || fail "2 c.json is not the shipped f2c_c.json (inputs.json sha256)"
    export PM_F2C_C_FILE=$OUT/c.json
    for c in info vreduce vramp vcap; do check "$W/runs/ptc_mech/f2c/$c.json" "$HERE/pm_f2c.py" $c; done
    if [ ! -e "$OUT/devices.json" ]; then
      B0=$OUT/bench_d${DEV0//,/}.json; BS=("$B0")
      [ -e "$B0" ] || { PM_F2C_DEVICES=$DEV0 PR "$HERE/pm_f2c_v2.py" bench --steps 500 --out "$B0" || fail "3 bench (devices $DEV0)"; }
      if ! finite "$B0" && [ "$DEV0" = 1,2 ]; then
        B1=$OUT/bench_d123.json; BS+=("$B1")
        [ -e "$B1" ] || { PM_F2C_DEVICES=1,2,3 PR "$HERE/pm_f2c_v2.py" bench --steps 500 --out "$B1" || fail "3 bench (devices 1,2,3)"; }
      fi
      CUDA_VISIBLE_DEVICES= $PY -I "$HERE/pm_outside_v2.py" f2cdev --dir "$OUT" --diag "$DEV0" "${BS[@]}" || fail "3 devices.json, f2c_vbench.json"
    fi
    DEV=$($PY -c "import json, sys; j = json.load(open(sys.argv[1])); print('' if j.get('skipped') else ','.join(str(x) for x in j['devices']))" "$OUT/devices.json")
    [ -n "$DEV" ] || { date -u +%FT%TZ > "$OUT/OUT_SKIPPED"; log "F2c: the bench was not finite (37.2); tell us in the issue"; exit 3; }
    ENVS=(PM_F2C_DEVICES=$DEV); TRAIN=("$HERE/pm_f2c.py" train --seed "$SEED") ;;
  LG)
    mkdir -p "$W/runs/ptc_mech/lg"
    check "$W/runs/ptc_mech/lg/info.json" "$HERE/pm_lg.py" info; check "$W/runs/ptc_mech/lg/v_reduce.json" "$HERE/pm_lg.py" vreduce
    check "$W/runs/ptc_mech/lg/v_el.json" "$HERE/pm_lg.py" vel
    if [ ! -e "$OUT/r.json" ]; then
      R=""
      for r in 16 4 0; do
        f=$OUT/bench_r$r.json
        [ -e "$f" ] || PM_LG_R=$r PR "$HERE/pm_lg.py" bench --steps 500 --out "$f" || log "bench r=$r failed (counts as not within)"
        if [ -e "$f" ]; then h=$(hours "$f"); log "bench r=$r: $h hours"; if within "$h"; then R=$r; break; fi; fi
      done
      if [ -z "$R" ]; then echo "{\"r\": null, \"skipped\": true, \"limit_hours\": $LIMIT_H, \"rule\": \"design 34.4, 44.2\"}" > "$OUT/r.json"
      else echo "{\"r\": $R, \"skipped\": false, \"limit_hours\": $LIMIT_H, \"rule\": \"design 34.4, 44.2 (bench on the training card)\"}" > "$OUT/r.json"; fi
    fi
    R=$($PY -c "import json, sys; r = json.load(open(sys.argv[1]))['r']; print('' if r is None else r)" "$OUT/r.json")
    [ -n "$R" ] || { date -u +%FT%TZ > "$OUT/OUT_SKIPPED"; log "LG: no r within $LIMIT_H hours (34.4)"; exit 3; }
    [ -e "$OUT/v_spd_init.json" ] || { PM_LG_R=$R PR "$HERE/pm_lg.py" vspd --init --r "$R" --out "$OUT/v_spd_init.json" || fail "3 V-spd init"; }
    passed "$OUT/v_spd_init.json" || fail "3 V-spd init not passed"
    ENVS=(PM_LG_R=$R); TRAIN=("$HERE/pm_lg.py" train --seed "$SEED") ;;
  T1q8|T1p8)
    mkdir -p "$W/runs/ptc_mech/t1"
    check "$W/runs/ptc_mech/t1/info.json" "$HERE/pm_t1.py" info; check "$W/runs/ptc_mech/t1/v_sub.json" "$HERE/pm_t1.py" vsub
    MJ=$W/runs/ptc_mech/t1q8_s$SEED/m.json
    bench() {  # bench <m> -> "<file> <ckpt 0/1>"
      local f=$OUT/bench_m$1.json fc=$OUT/bench_m$1_ckpt.json
      if [ ! -e "$f" ] && [ ! -e "$fc" ]; then
        PR "$HERE/pm_t1.py" bench --row "$ROW" --m "$1" --steps 500 --out "$f" >&2 || { log "bench m=$1 failed; again with checkpointing" >&2;
          PR "$HERE/pm_t1.py" bench --row "$ROW" --m "$1" --ckpt --steps 500 --out "$fc" >&2 || fail "3 bench m=$1 failed with checkpointing too"; }
      fi
      if [ -e "$f" ]; then echo "$f 0"; else echo "$fc 1"; fi
    }
    if [ "$ROW" = T1q8 ] && [ ! -e "$MJ" ]; then
      M=""
      for m in 8 4 2; do
        read -r BF CK < <(bench "$m"); h=$(hours "$BF"); log "bench m=$m: $h hours (checkpointing $CK)"
        if within "$h"; then M=$m; break; fi
      done
      if [ -z "$M" ]; then date -u +%FT%TZ > "$OUT/OUT_SKIPPED"; log "T1: no m within $LIMIT_H hours (16.3)"; exit 3; fi
      echo "{\"m\": $M, \"checkpointing\": $([ "$CK" = 1 ] && echo true || echo false), \"limit_hours\": $LIMIT_H, \"rule\": \"design 16.3, 44.2 (bench on the training card)\"}" > "$MJ"
    fi
    [ -e "$MJ" ] || fail "3 no $MJ: T1p8 waits for T1q8's bench (16.3)"
    M=$($PY -c "import json, sys; print(json.load(open(sys.argv[1]))['m'])" "$MJ")
    read -r BF CK < <(bench "$M")
    C=""; [ "$CK" = 1 ] && C=--ckpt
    ENVS=(PM_T1_M=$M); TRAIN=("$HERE/pm_t1.py" train --row "$ROW" --seed "$SEED" --m "$M" $C) ;;
  E3)
    check "$OUT/info.json" "$HERE/pm_e3.py" info --seed "$SEED"; check "$OUT/v_nop.json" "$HERE/pm_e3.py" vnop
    [ -e "$OUT/bench.json" ] || { PR "$HERE/pm_e3.py" bench --batch 8 --clip 13 --steps 500 --out "$OUT/bench.json" || fail "3 bench"; }
    TRAIN=("$HERE/pm_e3.py" train --seed "$SEED") ;;
  E6)
    check "$OUT/info.json" "$HERE/pm_e6.py" info --seed "$SEED"; check "$OUT/v_delta.json" "$HERE/pm_e6.py" vdelta
    [ -e "$OUT/bench.json" ] || { PR "$HERE/pm_e6.py" bench --batch 8 --clip 13 --steps 500 --out "$OUT/bench.json" || fail "3 bench"; }
    TRAIN=("$HERE/pm_e6.py" train --seed "$SEED") ;;
esac
if [ ! -e "$RUN/TRAIN_DONE" ]; then
  log "4 training"
  RES=""; [ -e "$RUN/last.pt" ] && RES=--resume
  env "${ENVS[@]}" $PY -I "$HERE/pm_outside.py" run --record "$OUT" -- "${TRAIN[@]}" $RES &
  pid=$!
  if [ ! -e "$OUT/early.json" ]; then
    until [ -e "$RUN/config.json" ] || ! kill -0 $pid 2>/dev/null; do sleep 5; done
    if [ -e "$RUN/config.json" ]; then
      CUDA_VISIBLE_DEVICES= $PY -I "$HERE/pm_outside.py" early --row "$ROW" --seed "$SEED" --refdir "$REFS" --out "$OUT/early.json"; vs=$?
      if [ $vs -ne 0 ]; then kill $pid 2>/dev/null; wait $pid; fail "4 V-recipe at the start (rc $vs, see $OUT/early.json; the training was stopped)"; fi
    fi
  fi
  wait $pid; rc=$?
  if [ $rc -ne 0 ] && [ -e "$RUN/NONFINITE" ]; then
    echo "{\"diverged\": [\"${ROW}_s$SEED\"], \"rule\": \"a non-finite loss fails the gate\"}" > "$OUT/status.json"
    date -u +%FT%TZ > "$OUT/OUT_DIVERGED"; log "diverged"
  else
    [ $rc -eq 0 ] || fail "4 training rc $rc (a CUDA out-of-memory: tell us in the issue)"
  fi
fi
if [ "$ROW" = LG ] && [ ! -e "$OUT/OUT_DIVERGED" ]; then
  for ks in 26:53014 27:55053 28:57092 29:59131 30:61170; do
    k=${ks%%:*}; s=${ks##*:}
    [ -e "$OUT/v_spd_e$k.json" ] || PM_LG_R=$R PR "$HERE/pm_lg.py" vspd --run "$RUN" --step "$s" --out "$OUT/v_spd_e$k.json" || fail "5 V-spd e$k"
  done
fi
[ -e "$OUT/run.json" ] || $PY -c "
import json, subprocess, sys, time, torch
d = subprocess.run(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip()
json.dump({'row': sys.argv[1], 'seed': int(sys.argv[2]), 'card': torch.cuda.get_device_name(0), 'driver': d, 'torch': torch.__version__, 'cuda': torch.version.cuda,
           'seconds_since_start_of_this_call': int(time.time()) - int(sys.argv[3]), 'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())},
          open(sys.argv[4], 'w'), indent=1)" "$ROW" "$SEED" "$T0" "$OUT/run.json"
SAFE=$(echo "$CARD" | tr -c 'A-Za-z0-9\n' '-' | sed 's/--*/-/g; s/^-//; s/-$//')
UP=$W/upload/runs/${ROW}_s${SEED}_${SAFE}_$ID
[ -e "$UP/SHA256SUMS" ] || { $PY -I "$HERE/pm_outside.py" pack --row "$ROW" --seed "$SEED" --out "$UP" || fail "5 pack"; }
[ -e "$OUT/OUT_DIVERGED" ] && exit 2
date -u +%FT%TZ > "$OUT/OUT_DONE"
log "done; upload folder $UP (check it for tokens, e-mail addresses and paths, then upload as OUTSIDE_RUNS_v2.md says)"
