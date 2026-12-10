#!/bin/bash
# (v3: gen_wacwm_v3.py = v2 + look, fill, settle, cam and position fixes of the Engineer's GPU smoke (water_sim.md 25); modes tunefill, settle, look added; WA_CONFIG may be wacwm_cfg_v3.json) # run_gen_wacwm_v3.sh: runs gen_wacwm_v3.py (the water data matched to the ACWM Pour Water scene; design results/lab/design/20261209_water_acwm_match; Coder0 2026-12-09).
# Modes (every output in $WA_OUT = $WA_ROOT/runs/water_sim/acwm_match):
#   colors     V-color: one 1.0x frame 0 against the ACWM colours; WA_TUNE=1 adjusts the water and table colours (up to 4 rounds) -> $WA_OUT/colors/colors.json, colors_cfg.json (later modes read it through AM_COLORS)
#   smoke      WA_PER frame-0 episodes of every amount (6), WA_NPOS positions of 1.0x (20) and two full episodes (1.0x, 2.25x): V-amount, V-mask, V-count, V-cup, V-cam, V-color, V-pos, V-action,
#              the overflow medians and the far amount, frame PNGs -> $WA_OUT/smoke/checks.json
#   calibrate  C1, C2, C3 for the solver steps per frame WA_S ("1 2 4") on 20 ACWM episodes (actions and fill fractions in wacwm_acwm_c.json) -> $WA_OUT/cal/calibrate.json (chosen_S)
#   bench      seconds per episode (simulation + mp4 encoding) at 1.0x, 2.25x and 3.0x, projected hours of all splits (WA_PER episodes each, 2) -> $WA_OUT/bench_S<S>/bench.json
#   scene      chosen_scene.json into $WA_OUT from WA_CAL (calibrate.json) and WA_SMOKE (the smoke's checks.json)
#   gen        WA_WORKERS (2) workers with claim files over WA_SPLITS (all) into WA_DATA with the config WA_CONFIG; then status and merge; marker $WA_OUT/GEN_DONE_<host>_<tag> or GEN_FAILED_<host>_<tag>
#   tunefill   v3: rows_scale so that the 1.0x probe fill is within 2 % of 0.3999 -> $OUT/tunefill/tune_fill.json, cfg_fill.json (WA_PER 6)
#   settle     v3: the shortest settle (WA_SETTLES "60 120 180 240 300") with frames 0-3 water pixels changing <= 2 % in every amount -> $OUT/settle/settle.json, cfg_settle.json (WA_PER 4)
#   look       v3: one 1.0x frame 0 with the config's light (light_dir, light_fov): every colour region against the ACWM's -> $WA_LOOK_OUT (default $OUT/look)/look.json, look_frame0.png (one process per setting)
#   stats      CPU, on the machine with the ACWM files: wacwm_acwm_c.json (the file is in the bundle already)
# The solver steps per frame: WA_S1 (bench, gen) sets cfg "S" through a config file written next to the output: set WA_CONFIG to a json {"S": 4, ...} (calibrate chooses S).
# Settings: WA_ROOT ($DINO_WORK), WA_DATA ($DATA/data/water_acwm), WA_OUT, WA_PY (the dino_wm python), WA_PYFLEX ($WA_ROOT/tools/pyflex_cloth/PyFleX), WA_ACWM (ACWM pour_water folder),
#   WA_CONFIG, WA_SPLITS, WA_N, WA_WORKERS, WA_TAG, WA_PER, WA_NPOS, WA_S. ffmpeg must be on PATH.
# usage: tmux new -d -s water-acwm-smoke 'CUDA_VISIBLE_DEVICES=1 bash <root>/results/water_sim/acwm_match/run_gen_wacwm_v3.sh smoke 2>&1 | tee -a <log>'
ROOT=${WA_ROOT:-$DINO_WORK}
MODE=${1:-}
DATA=${WA_DATA:-$DATA/data/water_acwm}
OUT=${WA_OUT:-$ROOT/runs/water_sim/acwm_match}
PYBIN=${WA_PY:-$ROOT/envs/dino_wm/bin/python}
PF=${WA_PYFLEX:-$ROOT/tools/pyflex_cloth/PyFleX}
GEN=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/gen_wacwm_v3.py
NW=${WA_WORKERS:-2}
case $MODE in colors|smoke|calibrate|bench|scene|gen|stats|tunefill|settle|look) ;; *) echo "usage: run_gen_wacwm_v3.sh colors|smoke|calibrate|bench|scene|gen|stats|tunefill|settle|look"; exit 2 ;; esac
say() { echo "$(date -u +%FT%TZ) $*"; }
export PYFLEXROOT=$PF PYTHONPATH=$PF/bindings/build OMP_NUM_THREADS=1
unset DISPLAY
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export EGL_GPU=${EGL_GPU:-${CUDA_VISIBLE_DEVICES%%,*}}; export EGL_GPU=${EGL_GPU:-0}
TAG=${WA_TAG:-gpu$EGL_GPU}
if [ "$MODE" != stats ]; then
  command -v ffmpeg > /dev/null || { say "no ffmpeg"; exit 2; }
  ls "$PF"/bindings/build/pyflex*.so > /dev/null 2>&1 || { say "no pyflex build in $PF"; exit 2; }
fi
mkdir -p "$OUT" || exit 2
[ -e "$OUT/colors/colors_cfg.json" ] && [ -z "${WA_CONFIG:-}" ] && export AM_COLORS=${AM_COLORS:-$OUT/colors/colors_cfg.json}
say "run_gen_wacwm $MODE: GPU $EGL_GPU, data $DATA, out $OUT, gen_wacwm_v3.py $(sha256sum $GEN | cut -c1-16), config ${WA_CONFIG:-${AM_COLORS:-default}}"
CFG=(); [ -n "${WA_CONFIG:-}" ] && CFG=(--config "$WA_CONFIG")
case $MODE in
stats) exec $PYBIN $GEN "$OUT" --acwm_stats "${CFG[@]}" ;;
tunefill) exec $PYBIN $GEN "$OUT/tunefill" --tune_fill --per "${WA_PER:-6}" "${CFG[@]}" ;;
settle) read -r -a ST <<< "${WA_SETTLES:-60 120 180 240 300}"; exec $PYBIN $GEN "$OUT/settle" --sweep_settle --per "${WA_PER:-4}" --settles "${ST[@]}" "${CFG[@]}" ;;
look) exec $PYBIN $GEN "${WA_LOOK_OUT:-$OUT/look}" --look "${CFG[@]}" ;;
colors) TUNE=(); [ -n "${WA_TUNE:-}" ] && TUNE=(--tune); exec $PYBIN $GEN "$OUT/colors" --colors "${TUNE[@]}" "${CFG[@]}" ;;
smoke) exec $PYBIN $GEN "$OUT/smoke" --smoke --per "${WA_PER:-6}" --n_pos "${WA_NPOS:-20}" "${CFG[@]}" ;;
calibrate) read -r -a SS <<< "${WA_S:-1 2 4}"; exec $PYBIN $GEN "$OUT/cal" --calibrate --S "${SS[@]}" "${CFG[@]}" ;;
bench) B=$OUT/bench_$(basename "${WA_CONFIG:-default}" .json); mkdir -p "$B"; exec $PYBIN $GEN "$B" --bench --per "${WA_PER:-2}" "${CFG[@]}" ;;
scene)
  [ -n "${WA_CAL:-}" ] && [ -n "${WA_SMOKE:-}" ] || { say "WA_CAL and WA_SMOKE are required"; exit 2; }
  exec $PYBIN $GEN "$OUT" --write_scene --calibrate_file "$WA_CAL" --smoke_checks "$WA_SMOKE" "${CFG[@]}" ;;
gen)
  HOST=$(hostname)
  MARK_OK=$OUT/GEN_DONE_${HOST}_$TAG; MARK_BAD=$OUT/GEN_FAILED_${HOST}_$TAG
  if [ -e "$MARK_OK" ] || [ -e "$MARK_BAD" ]; then say "$MARK_OK or $MARK_BAD exists: move it away to start again"; exit 2; fi
  fail() { say "FAILED: $*"; echo "1 $(date -u +%FT%TZ) $*" > "$MARK_BAD"; exit 1; }
  EXTRA=("${CFG[@]}")
  [ -n "${WA_SPLITS:-}" ] && EXTRA+=(--splits "$WA_SPLITS")
  [ -n "${WA_N:-}" ] && EXTRA+=(--n "$WA_N")
  mkdir -p "$DATA" || fail "cannot make $DATA"
  pids=()
  for w in $(seq 1 $NW); do
    $PYBIN $GEN "$DATA" "${EXTRA[@]}" --claim --name "${HOST}_${TAG}w$w" > "$OUT/worker_${HOST}_${TAG}w$w.log" 2>&1 &
    pids+=($!)
  done
  bad=0
  for p in "${pids[@]}"; do wait "$p" || bad=$((bad + 1)); done
  $PYBIN $GEN "$DATA" "${EXTRA[@]}" --status > "$OUT/status_${HOST}_$TAG.json" || fail status
  [ "$bad" -eq 0 ] || fail "$bad worker(s) ended with an error (see $OUT/worker_*.log)"
  left=$($PYBIN -c "import json,sys; print(sum(v['asked']-v['made'] for v in json.load(open(sys.argv[1])).values()))" "$OUT/status_${HOST}_$TAG.json")
  state=partial
  if [ "$left" = 0 ]; then
    $PYBIN $GEN "$DATA" "${EXTRA[@]}" --merge > "$OUT/merge_${HOST}_$TAG.json" || fail merge
    state=complete
  fi
  echo "0 $(date -u +%FT%TZ) $state" > "$MARK_OK"
  say "done: $state (left $left)" ;;
esac
