#!/bin/bash
# run_gen_long.sh: the long cloth episodes (design results/lab/design/20261208_long_rollout/design.md 2, 13; gen_long.py). Coder, 2026-12-08.
# Modes (first argument):
#   bench   gen_long.py --bench: LR_BENCH_N (5) episodes of a010 and a420 into a NEW folder $LR_OUT/bench_gpu<G> (one worker), bench.json (seconds per episode per size)
#   gen     0 preconditions (ffmpeg, the seed check: rc 1 stops), 1 LR_WORKERS (3) workers with claim files over LR_SIZES (nine) x LR_N (50) into LR_DATA,
#           2 status.json (made, unstable, unread over 30 %, median clip fraction per size). Markers $LR_OUT/GEN_DONE_gpu<G> ("<rc> <UTC> complete|partial") or GEN_FAILED_gpu<G>.
#           Two instances on two GPUs share the work through the claim files (start each with its own CUDA_VISIBLE_DEVICES / EGL_GPU).
# A stopped run is restarted with the same command (finished episodes are skipped); first remove the claim files of unfinished episodes with
#   LR_CLEAN_CLAIMS=1 (only when NO worker of any instance runs).
# Settings: LR_DATA ($DATA/data/cloth_sim_long/gen), LR_OUT ($ROOT/runs/long_rollout/gen), LR_N (50), LR_SIZES (the nine), LR_WORKERS (3),
#   LR_SCALES (runs/lab/size_law/s0/ladder_scale_r0.json: the s of a010 and a420 of ln1/a010 and pr420/a420), LR_BENCH_N (5).
# usage (tmux, CUDA_VISIBLE_DEVICES set):
#   tmux new -d -s lr-bench 'CUDA_VISIBLE_DEVICES=0 bash $DINO_WORK/results/long_rollout/run_gen_long.sh bench 2>&1 | tee -a <log>'
#   tmux new -d -s lr-gen0  'CUDA_VISIBLE_DEVICES=0 LR_N=<N from the bench> bash $DINO_WORK/results/long_rollout/run_gen_long.sh gen 2>&1 | tee -a <log>'
ROOT=${LR_ROOT:-$DINO_WORK}
MODE=${1:-}
DATA=${LR_DATA:-$DATA/data/cloth_sim_long/gen}
OUT=${LR_OUT:-$ROOT/runs/long_rollout/gen}
N=${LR_N:-50}
SIZES=${LR_SIZES:-a010,a026,a040,a060,ind,a160,a200,a248,a420}
NW=${LR_WORKERS:-3}
SCALES=${LR_SCALES:-$ROOT/runs/lab/size_law/s0/ladder_scale_r0.json}
GEN=$ROOT/results/long_rollout/gen_long.py
PYBIN=${LR_PY:-python}
say() { echo "$(date -u +%FT%TZ) $*"; }
case $MODE in bench|gen) ;; *) echo "usage: run_gen_long.sh bench|gen"; exit 2 ;; esac
mkdir -p "$OUT" || exit 2
EGL_GPU_CALLER=${EGL_GPU:-}
if [ -z "${LR_SKIP_ENV:-}" ]; then
  cd $ROOT/thread0-clothsim && source repro/env.sh > /dev/null 2>&1
  export PYTHONPATH=$ROOT/tools/pyflex_cloth/PyFleX/bindings/build
fi
export OMP_NUM_THREADS=1; unset DISPLAY
export CUDA_DEVICE_ORDER=PCI_BUS_ID
EGL_GPU=${EGL_GPU_CALLER:-${CUDA_VISIBLE_DEVICES%%,*}}; export EGL_GPU=${EGL_GPU:-0}
G=$EGL_GPU
command -v ffmpeg > /dev/null || { say "no ffmpeg"; exit 2; }
say "run_gen_long $MODE: GPU $G, data $DATA, out $OUT, n $N, sizes $SIZES, workers $NW, python $(command -v $PYBIN), gen_long.py $(sha256sum $GEN | cut -c1-16)"

if [ "$MODE" = bench ]; then
  B=$OUT/bench_gpu$G
  if [ -e "$B/bench.json" ]; then say "$B/bench.json exists: nothing is started"; exit 2; fi
  mkdir -p "$B"
  $PYBIN $GEN "$B" --bench --scales "$SCALES" --sizes a010,a420 --n "${LR_BENCH_N:-5}"
  rc=$?
  say "bench rc $rc: $B/bench.json"
  exit $rc
fi

MARK_OK=$OUT/GEN_DONE_gpu$G; MARK_BAD=$OUT/GEN_FAILED_gpu$G
if [ -e "$MARK_OK" ] || [ -e "$MARK_BAD" ]; then say "$MARK_OK or $MARK_BAD exists: an earlier start (move the marker away to start again)"; exit 2; fi
fail() { say "FAILED: $*"; echo "1 $(date -u +%FT%TZ) $*" > "$MARK_BAD"; exit 1; }
mkdir -p "$DATA" || fail "cannot make $DATA"
if [ -n "${LR_CLEAN_CLAIMS:-}" ]; then $PYBIN $GEN "$DATA" --clean_claims --sizes "$SIZES" --n "$N" || fail "clean_claims"; fi
$PYBIN $GEN "$DATA" --check_seeds --sizes "$SIZES" --n "$N" > "$OUT/seeds_gpu$G.json" || fail "the seed check (overlap, see $OUT/seeds_gpu$G.json)"
say "seed check passed"
pids=()
for w in $(seq 1 $NW); do
  $PYBIN $GEN "$DATA" --scales "$SCALES" --sizes "$SIZES" --n "$N" --claim --name "g${G}w$w" --log "$OUT/gen_log_g${G}w$w.jsonl" > "$OUT/worker_g${G}w$w.log" 2>&1 &
  pids+=($!)
done
rcs=0
for p in "${pids[@]}"; do wait "$p" || rcs=$((rcs + 1)); done
$PYBIN $GEN "$DATA" --status --sizes "$SIZES" --n "$N" > "$OUT/status_gpu$G.json" || fail "status"
[ "$rcs" -eq 0 ] || fail "$rcs worker(s) ended with an error (see $OUT/worker_g${G}w*.log)"
left=$($PYBIN -c "import json,sys; print(sum(v['to_do'] for v in json.load(open(sys.argv[1])).values()))" "$OUT/status_gpu$G.json")
state=partial; [ "$left" = 0 ] && state=complete
echo "0 $(date -u +%FT%TZ) $state" > "$MARK_OK"
say "done: $state (to do $left), $OUT/status_gpu$G.json"
