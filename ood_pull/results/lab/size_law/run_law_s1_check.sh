#!/bin/bash
# law_s1_check: S1 of the size conservation law test after run_law_s1_gen.sh (every instance has finished): merge the splits, verify_dataset.py (65 frames of 512x512, keys), s1_check.py (counts, pairs, seeds,
# S0f again on the test data) -> values/s1.json. Coder [5749ca], 2026-11-19. Needs one GPU for the decoder (about 2 GB, a few minutes). Not started before every law_s1_gen instance wrote its S1_GEN_DONE_<name> with rc 0.
# usage: bash ${DINO_WORK:?set DINO_WORK}/results/lab/gpuq/submit.sh coder law_s1_check 3000 0 bash ${DINO_WORK:?set DINO_WORK}/results/lab/size_law/run_law_s1_check.sh
# Settings as in run_law_s1_gen.sh (LAW_DATA, LAW_VALUES_DIR, LAW_S1_OUT, LAW_N, LAW_RUNGS). The marker S1_DONE ("<rc> <UTC>") is written last; S1_FAILED when a step failed.
ROOT=${DINO_WORK:?set DINO_WORK}
DATA=${LAW_DATA:-${DATASET_DIR:-${DINO_WORK:?set DINO_WORK}/data}/cloth_sim_ladder}
RES=$ROOT/results/lab/size_law
VALUES=${LAW_VALUES_DIR:-$RES/values}
S1=${LAW_S1_OUT:-$ROOT/runs/lab/size_law/s1}
CODE=$ROOT/thread0/repro/cloth_sim
N=${LAW_N:-100}
say() { echo "$(date -u +%FT%TZ) $*"; }
fail() { say "FAILED: $*"; echo "1 $(date -u +%FT%TZ) $*" > "$S1/S1_FAILED"; exit 1; }
[ -d "$S1" ] || { say "$S1 does not exist: run run_law_s1_gen.sh first"; exit 2; }
[ -e "$VALUES/s1.json" ] && fail "$VALUES/s1.json exists (move it away: it is the record of one run)"
for f in $S1/S1_GEN_DONE_*; do [ -e "$f" ] || fail "no S1_GEN_DONE_* marker"; [ "$(cut -d' ' -f1 $f)" = 0 ] || fail "$f says rc $(cut -d' ' -f1 $f)"; done
cd $ROOT/thread0 && source repro/env.sh > /dev/null 2>&1
export PYTHONPATH=$ROOT/tools/pyflex_cloth/PyFleX/bindings/build
export OMP_NUM_THREADS=2; unset DISPLAY
export CUDA_DEVICE_ORDER=PCI_BUS_ID
UNITS=$(cat $S1/units.txt)
SPLITS=$(python - <<PY
print(",".join(f"{u.split(':')[0]}_test_n{k}" for u in "$UNITS".split(",") for k in u.split(":")[3].split("+")))
PY
)
SIZES=$(python -c "print(','.join(u.split(':')[0] for u in '$UNITS'.split(',')))")
run() { local name=$1; shift; "$@" > "$S1/$name.log" 2>&1; local rc=$?; say "$name rc $rc"; tail -n 3 "$S1/$name.log" | cut -c1-240; [ $rc = 0 ] || fail "$name rc $rc (log $S1/$name.log)"; }
say "law_s1_check start: data $DATA, splits $SPLITS"
run 1_merge python $CODE/gen_ladder.py $DATA --units $UNITS --merge
run 2_verify python $CODE/verify_dataset.py $DATA --splits $SPLITS --ref ${SPLITS%%,*} --workers 4 --out $S1/verify.json
run 3_s1_check python $RES/s1_check.py --root $DATA --rungs $VALUES/rungs.json --stage0 $VALUES/stage0.json --verify $S1/verify.json --sizes $SIZES --n $N --device cuda --out $VALUES/s1.json
find ${DATASET_DIR:-${DINO_WORK:?set DINO_WORK}/data}/cloth_sim -maxdepth 2 -printf '%P %s %T@\n' 2>/dev/null | sort > $S1/cloth_sim_listing_after.txt
cmp -s $S1/cloth_sim_listing_before.txt $S1/cloth_sim_listing_after.txt && say "the cloth_sim listing is unchanged" || fail "the cloth_sim listing changed"
echo "0 $(date -u +%FT%TZ)" > "$S1/S1_DONE"
say "law_s1_check end rc 0: $VALUES/s1.json"
exit 0
