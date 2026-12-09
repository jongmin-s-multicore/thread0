#!/bin/bash
# water_sim: generate the dataset with gen_v4 (unchanged), version S of design 20261209_multi_amount 1.4 (Coder1 2026-12-08; Lab 2026-12-08).
# FleX uses the GPU (simulation and rendering), about 1-2 GB per worker. Resumable: a finished episode is skipped, run the same command again.
# usage (in tmux): WS_ROOT=<root> bash <root>/results/water_sim/gen_run/run_water_gen.sh
#   WS_ROOT     holds results/water_sim/{gen_v4,gen_run} and runs/water_sim/pybullet_dep
#   WS_FLEX     patched PyFleX (pyflex_build/*.so) and bin/ffmpeg (default $HOME/labwork/flex); WS_PY python with numpy, Pillow, torch (default $WS_ROOT/envs/dino_wm/bin/python)
#   WS_DATA     the dataset folder (default $WS_ROOT/data_ssd/water_sim); WS_OUT logs, checks, markers (default $WS_ROOT/runs/water_sim/gen_S)
#   WS_WORKERS  FleX processes (default 1; keep 1 on a host that trains); WS_CHUNK episodes after which a process is restarted (default 100)
#   WS_NEED_MB  free GPU memory needed to start (default 2500; 0 skips the check); EGL_GPU the card (default 0)
# Order: train (a075, a100, a150), then test (276 frames), then dec; inside a kind the splits grow together, WS_CHUNK episodes at a time.
# Stop: touch $WS_OUT/STOP -> stops before the next process (marker GEN_STOPPED); killing the session is also safe. Remove STOP to run again.
# End: every split has its number of episodes, metadata.pt (merge_meta.py), check_water.py per kind -> $WS_OUT/check_<kind>/; marker GEN_DONE or GEN_FAILED.
set -u
WS_ROOT=${WS_ROOT:?set WS_ROOT}
FLEX=${WS_FLEX:-$HOME/labwork/flex}
PY=${WS_PY:-$WS_ROOT/envs/dino_wm/bin/python}
DATA=${WS_DATA:-$WS_ROOT/data_ssd/water_sim}
OUT=${WS_OUT:-$WS_ROOT/runs/water_sim/gen_S}
HERE=$WS_ROOT/results/water_sim/gen_run
GEN=$WS_ROOT/results/water_sim/gen_v4
DEP=$WS_ROOT/runs/water_sim/pybullet_dep
NW=${WS_WORKERS:-1}
CHUNK=${WS_CHUNK:-100}
NEED=${WS_NEED_MB:-2500}
export EGL_GPU=${EGL_GPU:-0}
mkdir -p "$OUT" "$DATA"
rm -f "$OUT/GEN_FAILED" "$OUT/GEN_STOPPED"
log() { echo "$(date -u +%FT%TZ) $1" | tee -a "$OUT/steps.txt"; }
fail() { echo "$(date -u +%FT%TZ) $1" > "$OUT/GEN_FAILED"; log "FAILED: $1"; exit 1; }
[ -e "$OUT/GEN_DONE" ] && { echo "$OUT/GEN_DONE exists: nothing to do"; exit 0; }
(cd "$HERE" && sha256sum -c --quiet SHA256SUMS_gen_run) || fail "sha256 of gen_run"
(cd "$GEN" && sha256sum -c --quiet SHA256SUMS_water_gen) || fail "sha256 of gen_v4"
(cd "$DEP" && sha256sum -c --quiet SHA256SUMS) || fail "sha256 of the pybullet files"
echo "1718f52fb4d9e40e1d663107e6374c4ecfdfdd5a2ef284580e6d433ee77b00e4  $FLEX/pyflex_build/pyflex.cpython-39-x86_64-linux-gnu.so" | sha256sum -c --quiet || fail "not the patched PyFleX"
[ -x "$FLEX/bin/ffmpeg" ] || fail "no ffmpeg in $FLEX/bin"
code=$(sha256sum "$GEN/SHA256SUMS_water_gen" | cut -d' ' -f1)
if [ -e "$DATA/gen_code.sha256" ]; then [ "$(cat "$DATA/gen_code.sha256")" = "$code" ] || fail "$DATA was made by another generator"; else echo "$code" > "$DATA/gen_code.sha256"; fi
[ "$(df --output=avail -BG "$DATA" | tail -1 | tr -dc 0-9)" -ge "${WS_NEED_GB:-10}" ] || fail "less than ${WS_NEED_GB:-10} GB free for $DATA"
if [ "$NEED" -gt 0 ]; then
  free=$(nvidia-smi -i "$EGL_GPU" --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  [ "$free" -ge "$NEED" ] || fail "GPU $EGL_GPU has $free MiB free, needs $NEED"
fi
export PYTHONPATH=$FLEX/pyflex_build:$DEP:$GEN PYFLEXROOT=${PYFLEXROOT:-$FLEX} FFMPEG=$FLEX/bin/ffmpeg OMP_NUM_THREADS=4 WS_DRAW_MESH=1
unset DISPLAY
counts=$("$PY" -s -B -c 'import gen_dataset as G; [print(s, n) for s, n in G.SIZES_S.items()]' 2>>"$OUT/log_main.txt") || fail "cannot read the split sizes"
log "start host $(hostname) GPU $EGL_GPU workers $NW chunk $CHUNK data $DATA"
if command -v nvidia-smi > /dev/null && [ "$NEED" -gt 0 ]; then
  ( while true; do echo "$(date -u +%FT%TZ) $(nvidia-smi -i "$EGL_GPU" --query-gpu=memory.used,utilization.gpu --format=csv,noheader)"; sleep 60; done ) >> "$OUT/gpu_mem.log" 2>/dev/null &
  SAMPLER=$!
  trap 'kill $SAMPLER 2>/dev/null' EXIT
fi
stop_check() { if [ -e "$OUT/STOP" ]; then date -u +%FT%TZ > "$OUT/GEN_STOPPED"; log "stopped (STOP file)"; exit 3; fi; }
one() {  # split, number of episodes the split should have after this call
  local split=$1 n=$2 w pids="" rc=0
  for ((w = 0; w < NW; w++)); do
    "$PY" -s -B "$GEN/gen_dataset.py" "$DATA" --splits "$split" --n "$n" --worker "$w" --workers "$NW" >> "$OUT/log_w$w.txt" 2>&1 &
    pids="$pids $!"
  done
  for p in $pids; do wait "$p" || rc=1; done
  [ "$rc" = 0 ] || fail "gen $split up to $n (see $OUT/log_w*.txt)"
}
have() { ls "$DATA/$1/.meta" 2>/dev/null | grep -c '\.json$'; }
for kind in train test dec; do
  splits=$(echo "$counts" | awk -v k="_$kind" 'index($1, k) {print $1}')
  max=$(echo "$counts" | awk -v k="_$kind" 'index($1, k) && $2 > m {m = $2} END {print m}')
  for ((upto = CHUNK; upto < max + CHUNK; upto += CHUNK)); do
    for split in $splits; do
      count=$(echo "$counts" | awk -v s="$split" '$1 == s {print $2}')
      n=$((upto < count ? upto : count))
      [ "$(have "$split")" -ge "$n" ] && continue
      stop_check
      one "$split" "$n"
      log "$split $(have "$split")/$count"
    done
  done
done
bad=$(echo "$counts" | while read -r s n; do h=$(have "$s"); [ "$h" = "$n" ] || echo "$s $h/$n"; done)
[ -z "$bad" ] || fail "episode counts: $bad"
"$PY" -s -B "$GEN/merge_meta.py" "$DATA" >> "$OUT/log_main.txt" 2>&1 || fail "merge_meta"
for kind in train test dec; do
  "$PY" -s -B "$GEN/check_water.py" "$DATA" "$OUT/check_$kind" --split_kind "$kind" >> "$OUT/log_main.txt" 2>&1 || fail "check_water $kind"
done
date -u +%FT%TZ > "$OUT/GEN_DONE"
log "done"
