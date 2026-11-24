#!/bin/bash
# law_s1_gen: S1 of the size conservation law test, the generation of the test data (design results/lab/design/20261119_size_conservation_law/design.md 6 and 10; Engineer's criteria "S1: test data").
# Coder [5749ca], 2026-11-19. Start it AFTER S0 and after the Designer has written the chosen rungs into design.md section 10 (the Engineer's "시간 순서"); it reads the rungs from values/rungs.json.
# One instance = FleX workers on one GPU that take episodes through claim files in the data folder. Several instances (one per GPU, each with its own CUDA_VISIBLE_DEVICES) work on the same data
# together; a restarted instance goes on where the files end (finished episodes are skipped). Only ONE instance cleans stale claims (LAW_CLEAN_CLAIMS=1, first start only: it removes the claims of
# unfinished episodes, so no instance may be running at that moment).
# The units: for every chosen rung r of values/rungs.json: r:test:100:1+3 (r:test:100:1 when the rung has no usable n3), and the three sizes of the training range a026, ind, a248: <size>:test:100:1+3
# (Designer, design 6 of 2026-11-19 05:19:24Z). Per unit one episode i exists for n1 and n3 from one reset (same x0, other actions). Up to 6 rungs: 1,800 simulated episodes.
# Then run_law_s1_check.sh (merge, verify_dataset.py, s1_check.py).
# usage (clean environment, CUDA_VISIBLE_DEVICES set; all paths are absolute):
#   bash ${DINO_WORK:?set DINO_WORK}/results/lab/gpuq/submit.sh coder law_s1_gen_gpu0 4000 0 bash -c 'LAW_CLEAN_CLAIMS=1 bash ${DINO_WORK:?set DINO_WORK}/results/lab/size_law/run_law_s1_gen.sh'
#   bash ${DINO_WORK:?set DINO_WORK}/results/lab/gpuq/submit.sh coder law_s1_gen_gpu1 4000 0 bash ${DINO_WORK:?set DINO_WORK}/results/lab/size_law/run_law_s1_gen.sh
# Settings: LAW_DATA, LAW_VALUES_DIR (results/lab/size_law/values), LAW_S1_OUT (runs/lab/size_law/s1), LAW_WORKERS (3), LAW_N (100), LAW_NAME (instance name, default g<GPU>), LAW_RUNGS (a comma list: it replaces
# rungs.json, e.g. a020,a010,a300; every rung gets n1 and n3), LAW_CLEAN_CLAIMS. rc 0 = every worker rc 0; the marker S1_GEN_DONE_<name> ("<rc> <UTC>") is written last.
ROOT=${DINO_WORK:?set DINO_WORK}
DATA=${LAW_DATA:-${DATASET_DIR:-${DINO_WORK:?set DINO_WORK}/data}/cloth_sim_ladder}
RES=$ROOT/results/lab/size_law
VALUES=${LAW_VALUES_DIR:-$RES/values}
S1=${LAW_S1_OUT:-$ROOT/runs/lab/size_law/s1}
CODE=$ROOT/thread0/repro/cloth_sim
NW=${LAW_WORKERS:-3}
N=${LAW_N:-100}
say() { echo "$(date -u +%FT%TZ) $*"; }
mkdir -p "$S1" || exit 2
cd $ROOT/thread0 && source repro/env.sh > /dev/null 2>&1
export PYTHONPATH=$ROOT/tools/pyflex_cloth/PyFleX/bindings/build
export OMP_NUM_THREADS=1; unset DISPLAY
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export EGL_GPU=${EGL_GPU:-${CUDA_VISIBLE_DEVICES%%,*}}
NAME=${LAW_NAME:-g${EGL_GPU:-0}}
# the units and the scales file (the one stage0.json names) from rungs.json
UNITS=$(python - <<PY
import json, os
n = $N
if os.environ.get("LAW_RUNGS"):
    rungs = {r: True for r in os.environ["LAW_RUNGS"].split(",") if r}
else:
    d = json.load(open("$VALUES/rungs.json"))
    rungs = {r: bool(d[s]["n3_usable"].get(r)) for s in ("small", "large") for r in d[s]["rungs"]}
u = [f"{r}:test:{n}:" + ("1+3" if n3 else "1") for r, n3 in rungs.items()] + [f"{b}:test:{n}:1+3" for b in ("a026", "ind", "a248")]
print(",".join(u))
PY
)
SCALES=$(python -c "import json; print(json.load(open('$VALUES/stage0.json'))['scales_file'])")
say "law_s1_gen $NAME start: GPU ${EGL_GPU:-?} (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-unset}), workers $NW, data $DATA"
say "units: $UNITS"
say "scales: $SCALES (sha256 $(sha256sum $SCALES | cut -c1-16))"
[ -n "$UNITS" ] && [ -f "$SCALES" ] || { say "FAILED: no units or no scales file"; echo "1 $(date -u +%FT%TZ)" > $S1/S1_GEN_FAILED_$NAME; exit 1; }
[ -e $S1/cloth_sim_listing_before.txt ] || find ${DATASET_DIR:-${DINO_WORK:?set DINO_WORK}/data}/cloth_sim -maxdepth 2 -printf '%P %s %T@\n' 2>/dev/null | sort > $S1/cloth_sim_listing_before.txt
echo "$UNITS" > $S1/units.txt
python $CODE/gen_ladder.py $DATA --units $UNITS --check_seeds > $S1/seeds_$NAME.json 2> $S1/seeds_$NAME.err
rc=$?; [ $rc = 0 ] || { say "FAILED: seed check rc $rc (see $S1/seeds_$NAME.json)"; echo "$rc $(date -u +%FT%TZ)" > $S1/S1_GEN_FAILED_$NAME; exit 1; }
if [ "${LAW_CLEAN_CLAIMS:-0}" = 1 ]; then python $CODE/gen_ladder.py $DATA --units $UNITS --clean_claims || exit 1; fi
pids=()
for i in $(seq 1 $NW); do
  python $CODE/gen_ladder.py $DATA --units $UNITS --scales $SCALES --claim --name s1${NAME}w$i > "$S1/gen_${NAME}_w$i.log" 2>&1 &
  pids+=($!)
  sleep 2
done
rc=0
for p in "${pids[@]}"; do wait $p || rc=$?; done
tail -n 2 "$S1"/gen_${NAME}_w*.log | cut -c1-200
echo "$rc $(date -u +%FT%TZ)" > $S1/S1_GEN_DONE_$NAME
say "law_s1_gen $NAME end rc $rc"
exit $rc
