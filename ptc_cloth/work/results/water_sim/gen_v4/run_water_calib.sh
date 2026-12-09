#!/bin/bash
# water_sim calibration v4 (Coder1 2026-12-08; gen_v4: tilt rate <= 0.8 deg, tilt start frames 4-10 (design 24 step 1)): 20 episodes (65 frames) of every amount, drawn once as points and once as a fluid surface, then check_water.py
# (V-amount, V-pour, V-mask, view sheets). 140 episodes (surface only), about 4 minutes on an RTX 3060, GPU memory below 2 GB. Calibration data is not the dataset.
# usage on host0 (Hardware): WS_ROOT=$HOME/labwork/root bash $HOME/labwork/root/results/water_sim/gen_v4/run_water_calib.sh
#   WS_ROOT holds results/water_sim/gen_v4 (copied) and runs/water_sim/pybullet_dep; WS_FLEX (default $HOME/labwork/flex): patched PyFleX, bin/ffmpeg
#   WS_PY (default $WS_ROOT/envs/dino_wm/bin/python); WS_OUT (default $WS_ROOT/runs/water_sim/calib_v4, refused if it exists); WS_N (20)
# Result: $WS_OUT/{points,surface}/ (data), $WS_OUT/check_{points,surface}/ (check.json, view_*.png), log_*.txt, marker CALIB_DONE or CALIB_FAILED.
set -u
WS_ROOT=${WS_ROOT:?set WS_ROOT}
FLEX=${WS_FLEX:-$HOME/labwork/flex}
PY=${WS_PY:-$WS_ROOT/envs/dino_wm/bin/python}
OUT=${WS_OUT:-$WS_ROOT/runs/water_sim/calib_v4}
HERE=$WS_ROOT/results/water_sim/gen_v4
DEP=$WS_ROOT/runs/water_sim/pybullet_dep
N=${WS_N:-20}
[ -e "$OUT" ] && { echo "$OUT exists"; exit 2; }
mkdir -p "$OUT"
fail() { echo "1 $(date -u +%FT%TZ) $1" > "$OUT/CALIB_FAILED"; echo "$1"; exit 1; }
(cd "$HERE" && sha256sum -c --quiet SHA256SUMS_water_gen) || fail "sha256 of the generator"
(cd "$DEP" && sha256sum -c --quiet SHA256SUMS) || fail "sha256 of the pybullet files"
echo "1718f52fb4d9e40e1d663107e6374c4ecfdfdd5a2ef284580e6d433ee77b00e4  $FLEX/pyflex_build/pyflex.cpython-39-x86_64-linux-gnu.so" | sha256sum -c --quiet || fail "not the patched PyFleX"
[ -x "$FLEX/bin/ffmpeg" ] || fail "no ffmpeg in $FLEX/bin"
export PYTHONPATH=$FLEX/pyflex_build:$DEP PYFLEXROOT=${PYFLEXROOT:-$FLEX} EGL_GPU=${EGL_GPU:-0} FFMPEG=$FLEX/bin/ffmpeg OMP_NUM_THREADS=4
unset DISPLAY
SPLITS=a050_dec,a075_dec,a100_dec,a125_dec,a150_dec,a200_dec,a300_dec
nvidia-smi --query-gpu=index,name,memory.used --format=csv > "$OUT/gpu.txt"
for mode in surface; do
  m=1
  WS_DRAW_MESH=$m "$PY" -s -B "$HERE/gen_dataset.py" "$OUT/$mode" --splits $SPLITS --n "$N" > "$OUT/log_$mode.txt" 2>&1 || fail "gen $mode: $(tail -3 "$OUT/log_$mode.txt")"
  "$PY" -s -B "$HERE/check_water.py" "$OUT/$mode" "$OUT/check_$mode" >> "$OUT/log_$mode.txt" 2>&1 || fail "check $mode"
done
echo "0 $(date -u +%FT%TZ)" > "$OUT/CALIB_DONE"
