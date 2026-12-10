#!/bin/bash
# (v9: the contact gate also records the pairs dropped in the 20 paired episodes (n_kept, dropped_episodes, stability warning below 18) ) # (v8: the paired comparison of the 20 calibration episodes by the paired differences, design 30.2 (a) after the Engineer V of v7; modes as v7) # run_gen_acwm_v9.sh: run_gen_acwm_v5.sh with gen_acwm_v9.py (one Sim per process in the smoke; the V of v4 and v5 failed there: pyflex.init twice, rc 134; design 22: friction 1.0, no pair). v5: V-handoff in the smoke, the decoder split of the amount 2.5 (design 21). v4: run_gen_acwm_v3.sh with gen_acwm_v4.py (friction_settle: the friction of the settling phase, the rest of the episode with "friction"; the grid sides at most 1 apart;
# design 20261209_sand_acwm_match 18, 19). Modes as v3's; for the friction check run c1 with SA_CONFIG = a config with friction_settle 1.0 and friction 0.25 or 0.5.
# v2: run_gen_acwm.sh with gen_acwm_v9.py (friction, colours, V-color, the second calibration stage, bench of every pair; design 12).
# Coder0, 2026-12-09. The modes of run_gen_acwm.sh keep their meaning; changed and new ones:
#   colors     V-color: one 1.0x episode, the rendered median colours of the sand and the table against the targets (10 per channel) -> $SA_OUT/colors.json;
#              SA_TUNE=1: adjust the colours (up to 6 rounds) -> $SA_OUT/colors_cfg.json; every later mode reads it through AM_COLORS when it exists
#   vcam       V-cam (design 2.3): table corners and board centre of a red-table render against the projection      -> $SA_OUT/vcam/v_cam.json
#   contactgate v7, design 30.2 / 32: the contact gate of the scene SA_CONFIG: the paired 20 calibration episodes and SA_PER (100) episodes per amount, E_c and F_c against the ACWM original's -> $SA_CG_OUT (default $OUT/contactgate)/contact_gate.json; rc 3 when a gate fails
#   smoke      SA_PER episodes per amount (8 amounts): V-amount, V-mask, V-settle, V-count, V-action, frame PNGs     -> $SA_OUT/smoke/checks.json
#   calibrate  design 2.2: for SA_RADII x SA_LAYERS, nx1 tuned to the 4,719 px target, then C1, C2, C3 on the 20 ACWM ind_train episodes
#              (default_rng(0)) -> $SA_OUT/cal/calibrate_r<r>.json, cfg_r<r>_L<L>.json, r<r>_L<L>_ep<i>.png (original on top, ours below)
#   settle     design 16: the shortest settling length (solver steps, the same for every amount) with frame 0-3 change <= 2 % -> $SA_OUT/settle/settle.json, cfg_settle.json (SA_CONFIG, SA_PER 4)
#   tuneamt    design 16: nx per amount so that the settled area is the amount times 3.3453 (2.2: 7.15/3.35) -> $SA_OUT/tuneamt/cfg_amt.json, tune_amounts.json (SA_CONFIG = cfg_settle.json)
#   c1         design 16: C1, C2, C3 of the config on the 20 ACWM episodes (1.0x changed) -> $SA_OUT/c1/c1.json; rc 3 if C1 is outside 1.07-1.52 (do not generate)
#   scene      write chosen_scene.json (radius, layers, friction_settle, friction_push, C1_median, path) into $SA_OUT from SA_CONFIG and SA_C1 (a c1.json); SA_PATH 19.1 or 19.2, SA_SMOKE (the smoke's checks.json: the overlap shares and its sha256 go in)
#   calibrate2 design 12, the friction stage: the pair SA_BASE_CONFIG (a cfg_r<r>_L<L>.json of calibrate) with SA_FRICTIONS ("0.25 0.5 1.0"): nx1 tuned again, C1, C2, C3 -> $SA_OUT/cal2/
#   benchall   bench.json of every $SA_CFG_DIR/cfg_*.json (default $SA_OUT/cal; SA_PER episodes per amount, 2) -> $SA_OUT/benchall/bench_<cfg>.json
#   bench      generation time per amount of the config SA_CONFIG (SA_PER episodes each) and the projected hours   -> $SA_OUT/bench_<name>/bench.json
#   gen        SA_WORKERS (2) workers with claim files over SA_SPLITS (all 8 amounts' splits) into SA_DATA with the config SA_CONFIG; then status and merge;
#              marker $SA_OUT/GEN_DONE_<host>_<tag> ("0 <UTC> complete|partial") or GEN_FAILED_<host>_<tag>
# The GPU is the one in CUDA_VISIBLE_DEVICES (EGL_GPU the same); about 1 GB of GPU memory per worker. It does not touch the PyFleX build.
# Settings: SA_ROOT ($DINO_WORK), SA_DATA ($DATA/data/sand_acwm), SA_OUT ($SA_ROOT/runs/sand_sim/acwm_match), SA_SPLITS, SA_N (per split), SA_FULL=1,
#   SA_WORKERS, SA_TAG, SA_PER (20 for smoke, 3 for bench), SA_RADII ("0.075 0.05 0.035"), SA_LAYERS ("1 2 3 5"), SA_NX1 ("24 36 52", the start guess of nx1 per radius),
#   SA_CONFIG (json {"radius", "layers", "nx1"}), SA_PY (the dino_wm python), SA_PYFLEX ($SA_ROOT/tools/pyflex_sand/PyFleX). ffmpeg must be on PATH.
# usage: tmux new -d -s sand-acwm-cal 'CUDA_VISIBLE_DEVICES=1 bash <root>/results/sand_sim/acwm_match/run_gen_acwm_v9.sh calibrate 2>&1 | tee -a <log>'
ROOT=${SA_ROOT:-$DINO_WORK}
MODE=${1:-}
DATA=${SA_DATA:-$DATA/data/sand_acwm}
OUT=${SA_OUT:-$ROOT/runs/sand_sim/acwm_match}
PYBIN=${SA_PY:-$ROOT/envs/dino_wm/bin/python}
PF=${SA_PYFLEX:-$ROOT/tools/pyflex_sand/PyFleX}
GEN=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/gen_acwm_v9.py
NW=${SA_WORKERS:-2}
case $MODE in colors|vcam|smoke|calibrate|calibrate2|benchall|bench|settle|tuneamt|c1|scene|gen|contactgate) ;; *) echo "usage: run_gen_acwm_v9.sh colors|vcam|smoke|calibrate|calibrate2|benchall|bench|settle|tuneamt|c1|scene|gen|contactgate"; exit 2 ;; esac
say() { echo "$(date -u +%FT%TZ) $*"; }
export PYFLEXROOT=$PF PYTHONPATH=$PF/bindings/build OMP_NUM_THREADS=1
unset DISPLAY
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export EGL_GPU=${EGL_GPU:-${CUDA_VISIBLE_DEVICES%%,*}}; export EGL_GPU=${EGL_GPU:-0}
TAG=${SA_TAG:-gpu$EGL_GPU}
command -v ffmpeg > /dev/null || { say "no ffmpeg"; exit 2; }
ls "$PF"/bindings/build/pyflex*.so > /dev/null 2>&1 || { say "no pyflex build in $PF"; exit 2; }
mkdir -p "$OUT" || exit 2
[ -e "$OUT/colors_cfg.json" ] && export AM_COLORS=${AM_COLORS:-$OUT/colors_cfg.json}
say "run_gen_acwm_v9 $MODE: GPU $EGL_GPU, data $DATA, out $OUT, gen_acwm_v9.py $(sha256sum $GEN | cut -c1-16), colors ${AM_COLORS:-default}, pyflex $(sha256sum "$PF"/bindings/build/pyflex*.so | cut -c1-16)"
CFG=(); [ -n "${SA_CONFIG:-}" ] && CFG=(--config "$SA_CONFIG")
case $MODE in
colors) TUNE=(); [ -n "${SA_TUNE:-}" ] && TUNE=(--tune); exec $PYBIN $GEN "$OUT" --colors "${TUNE[@]}" "${CFG[@]}" ;;
vcam) exec $PYBIN $GEN "$OUT/vcam" --vcam "${CFG[@]}" ;;
contactgate) [ -n "${SA_CONFIG:-}" ] || { say "SA_CONFIG is required"; exit 2; }; exec $PYBIN $GEN "${SA_CG_OUT:-$OUT/contactgate}" --contact_gate --config "$SA_CONFIG" --per "${SA_PER:-100}" ;;
smoke) exec $PYBIN $GEN "$OUT/smoke" --smoke --per "${SA_PER:-20}" "${CFG[@]}" ;;
bench) B=$OUT/bench_$(basename "${SA_CONFIG:-default}" .json); mkdir -p "$B"; exec $PYBIN $GEN "$B" --bench --per "${SA_PER:-3}" "${CFG[@]}" ;;
scene)
  [ -n "${SA_CONFIG:-}" ] && [ -n "${SA_C1:-}" ] || { say "SA_CONFIG and SA_C1 are required"; exit 2; }
  SM=(); [ -n "${SA_SMOKE:-}" ] && SM=(--smoke_checks "$SA_SMOKE")
  exec $PYBIN $GEN "$OUT" --write_scene --config "$SA_CONFIG" --c1_file "$SA_C1" --path "${SA_PATH:-19.1}" "${SM[@]}" ;;
settle|tuneamt|c1)
  [ -n "${SA_CONFIG:-}" ] || { say "SA_CONFIG is required"; exit 2; }
  case $MODE in
    settle) exec $PYBIN $GEN "$OUT/settle" --sweep_settle --config "$SA_CONFIG" --per "${SA_PER:-4}" ;;
    tuneamt) exec $PYBIN $GEN "$OUT/tuneamt" --tune_amounts --config "$SA_CONFIG" --per "${SA_PER:-4}" ;;
    c1) exec $PYBIN $GEN "$OUT/c1" --c1 --config "$SA_CONFIG" ;;
  esac ;;
calibrate2)
  [ -n "${SA_BASE_CONFIG:-}" ] || { say "SA_BASE_CONFIG is required"; exit 2; }
  read -r -a FR <<< "${SA_FRICTIONS:-0.25 0.5 1.0}"
  exec $PYBIN $GEN "$OUT/cal2" --calibrate2 --base_config "$SA_BASE_CONFIG" --frictions "${FR[@]}" ;;
benchall) exec $PYBIN $GEN "$OUT/benchall" --benchall --cfg_dir "${SA_CFG_DIR:-$OUT/cal}" --per "${SA_PER:-2}" ;;
calibrate)
  mkdir -p "$OUT/cal"
  read -r -a RADII <<< "${SA_RADII:-0.075 0.05 0.035}"; read -r -a NX1 <<< "${SA_NX1:-24 36 52}"; read -r -a LAYERS <<< "${SA_LAYERS:-1 2 3 5}"
  for k in "${!RADII[@]}"; do
    [ -e "$OUT/cal/calibrate_r${RADII[$k]}.json" ] && { say "r ${RADII[$k]} exists: skipped"; continue; }
    $PYBIN $GEN "$OUT/cal" --calibrate --radius "${RADII[$k]}" --nx1 "${NX1[$k]}" --layers "${LAYERS[@]}" || { say "FAILED r ${RADII[$k]}"; exit 1; }
  done
  say "calibrate done" ;;
gen)
  HOST=$(hostname)
  MARK_OK=$OUT/GEN_DONE_${HOST}_$TAG; MARK_BAD=$OUT/GEN_FAILED_${HOST}_$TAG
  if [ -e "$MARK_OK" ] || [ -e "$MARK_BAD" ]; then say "$MARK_OK or $MARK_BAD exists: move it away to start again"; exit 2; fi
  fail() { say "FAILED: $*"; echo "1 $(date -u +%FT%TZ) $*" > "$MARK_BAD"; exit 1; }
  [ -n "${SA_CONFIG:-}" ] || fail "SA_CONFIG (the calibrated geometry) is required"
  EXTRA=("${CFG[@]}")
  [ -n "${SA_FULL:-}" ] && EXTRA+=(--full)
  [ -n "${SA_SPLITS:-}" ] && EXTRA+=(--splits "$SA_SPLITS")
  [ -n "${SA_N:-}" ] && EXTRA+=(--n "$SA_N")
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
