#!/bin/bash
# run_gen_sand_v3.sh: run_gen_sand.sh (passed) calling gen_sand_v3.py of its own folder (start radius 2.75, design 19.1). Coder0, 2026-12-08.
#   sweep  gen_sand.py --sweep into $SS_OUT/sweep -> sweep.json (the smallest settle passing V-collapse and V-settle; design 19.1)
#   smoke  gen_sand.py --smoke (per amount SS_PER episodes) into $SS_OUT/smoke -> checks.json
#   gen    SS_WORKERS (2) workers with claim files over SS_SPLITS (all 17) into SS_DATA; then status and merge (metadata.pt per split that is complete);
#          marker $SS_OUT/GEN_DONE_<host>_<tag> ("0 <UTC> complete|partial") or GEN_FAILED_<host>_<tag>
# Two instances (other GPU, same data folder) share the claim files; different hosts must take different SS_SPLITS.
# Settings: SS_ROOT ($DINO_WORK), SS_DATA ($DATA/data/sand_sim), SS_OUT ($SS_ROOT/runs/sand_sim/gen), SS_SPLITS, SS_N (per split,
#   default the S counts; SS_FULL=1 for the full counts), SS_WORKERS, SS_TAG (gpu index), SS_PER (20), SS_PY (python of the dino_wm env),
#   SS_PYFLEX ($SS_ROOT/tools/pyflex_sand/PyFleX), SS_SETTLE (gen_sand's default), SS_JITTER (jitter fraction, default 0.2). ffmpeg must be on PATH.
# usage: tmux new -d -s sand-gen 'CUDA_VISIBLE_DEVICES=0 EGL_GPU=0 bash <root>/results/sand_sim/run_gen_sand.sh gen 2>&1 | tee -a <log>'
ROOT=${SS_ROOT:-$DINO_WORK}
MODE=${1:-}
DATA=${SS_DATA:-$DATA/data/sand_sim}
OUT=${SS_OUT:-$ROOT/runs/sand_sim/gen}
PYBIN=${SS_PY:-$ROOT/envs/dino_wm/bin/python}
PF=${SS_PYFLEX:-$ROOT/tools/pyflex_sand/PyFleX}
GEN=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/gen_sand_v3.py
NW=${SS_WORKERS:-2}
case $MODE in sweep|smoke|gen) ;; *) echo "usage: run_gen_sand.sh sweep|smoke|gen"; exit 2 ;; esac
say() { echo "$(date -u +%FT%TZ) $*"; }
export PYFLEXROOT=$PF PYTHONPATH=$PF/bindings/build OMP_NUM_THREADS=1
unset DISPLAY
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export EGL_GPU=${EGL_GPU:-${CUDA_VISIBLE_DEVICES%%,*}}; export EGL_GPU=${EGL_GPU:-0}
TAG=${SS_TAG:-gpu$EGL_GPU}
command -v ffmpeg > /dev/null || { say "no ffmpeg"; exit 2; }
ls "$PF"/bindings/build/pyflex*.so > /dev/null 2>&1 || { say "no pyflex build in $PF"; exit 2; }
mkdir -p "$OUT" || exit 2
say "run_gen_sand $MODE: GPU $EGL_GPU, data $DATA, out $OUT, gen_sand.py $(sha256sum $GEN | cut -c1-16), pyflex $(sha256sum "$PF"/bindings/build/pyflex*.so | cut -c1-16)"
SHAPE=()
[ -n "${SS_SETTLE:-}" ] && SHAPE+=(--settle "$SS_SETTLE")
[ -n "${SS_JITTER:-}" ] && SHAPE+=(--jitter_frac "$SS_JITTER")
if [ "$MODE" = sweep ]; then
  exec $PYBIN $GEN "$OUT/sweep" --sweep "${SHAPE[@]}"
fi
if [ "$MODE" = smoke ]; then
  exec $PYBIN $GEN "$OUT/smoke" --smoke --per "${SS_PER:-20}" "${SHAPE[@]}"
fi
HOST=$(hostname)
MARK_OK=$OUT/GEN_DONE_${HOST}_$TAG; MARK_BAD=$OUT/GEN_FAILED_${HOST}_$TAG
if [ -e "$MARK_OK" ] || [ -e "$MARK_BAD" ]; then say "$MARK_OK or $MARK_BAD exists: move it away to start again"; exit 2; fi
fail() { say "FAILED: $*"; echo "1 $(date -u +%FT%TZ) $*" > "$MARK_BAD"; exit 1; }
EXTRA=("${SHAPE[@]}")
[ -n "${SS_FULL:-}" ] && EXTRA+=(--full)
[ -n "${SS_SPLITS:-}" ] && EXTRA+=(--splits "$SS_SPLITS")
[ -n "${SS_N:-}" ] && EXTRA+=(--n "$SS_N")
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
say "done: $state (left $left)"
