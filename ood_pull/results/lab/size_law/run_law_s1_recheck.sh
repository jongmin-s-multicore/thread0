#!/bin/bash
# law_s1_recheck: s1.json again with the pair rule of design 6 (2026-11-20, Lab [635b11]; Coder). Only step 3 of run_law_s1_check.sh: s1_check.py (counts, pairs, seeds, S0f again) on the data that exists (the merge and
# the format check were done by run_law_s1_check.sh). The result goes to values/s1_new.json; the first version is kept as values/s1_first.json; whoever replaces values/s1.json does it by hand after reading the comparison
# (runs/lab/size_law/analysis_dev/s1fix/compare_s1.py <first> <new>). Device: cpu by default (the Coder uses no GPU); S1_DEVICE=cuda for the same device as the first version.
# usage: tmux new -d -s s1-recheck "bash ${DINO_WORK:?set DINO_WORK}/results/lab/size_law/run_law_s1_recheck.sh 2>&1 | tee ${DINO_WORK:?set DINO_WORK}/runs/lab/size_law/s1/recheck.log"
ROOT=${DINO_WORK:?set DINO_WORK}
RES=$ROOT/results/lab/size_law
VALUES=${LAW_VALUES_DIR:-$RES/values}
S1=${LAW_S1_OUT:-$ROOT/runs/lab/size_law/s1}
DEV=${S1_DEVICE:-cpu}
say() { echo "$(date -u +%FT%TZ) $*"; }
[ -e "$VALUES/s1_first.json" ] || { say "FAILED: $VALUES/s1_first.json (the first version) does not exist"; exit 2; }
cd $ROOT/thread0 && source repro/env.sh > /dev/null 2>&1
export PYTHONPATH=$ROOT/tools/pyflex_cloth/PyFleX/bindings/build
export OMP_NUM_THREADS=${S1_THREADS:-4}; unset DISPLAY
export CUDA_DEVICE_ORDER=PCI_BUS_ID
[ "$DEV" = cpu ] && export CUDA_VISIBLE_DEVICES=
UNITS=$(cat $S1/units.txt)
SIZES=$(python -c "print(','.join(u.split(':')[0] for u in '$UNITS'.split(',')))")
say "law_s1_recheck start: sizes $SIZES, device $DEV"
python $RES/s1_check.py --root ${LAW_DATA:-${DATASET_DIR:-${DINO_WORK:?set DINO_WORK}/data}/cloth_sim_ladder} --rungs $VALUES/rungs.json --stage0 $VALUES/stage0.json --verify $S1/verify.json --sizes $SIZES --n ${LAW_N:-100} --device $DEV \
   --first_json $VALUES/s1_first.json --revision_note "Pair rule of s1_check.py changed to design 6: a pair is the same first state (raw frame 0 identical), px3_raw (cloth pixels of frame 3) is a value and no condition. Lab [635b11] 2026-11-20. In the first version 9 of 300 pairs failed by px3_raw (a020: 5, 24, 25, 26; a026: 20, 36; a248: 13, 47, 49; difference 1 pixel, raw frame 0 equal in all 300) and the n3 of a020 was dropped. This version was made on the $DEV. Device numbers of S0f differ from the first version (cuda) by at most 1.1e-3 relative, no pass flag changed except the pairs." \
   --out $VALUES/s1_new.json
rc=$?
find ${DATASET_DIR:-${DINO_WORK:?set DINO_WORK}/data}/cloth_sim -maxdepth 2 -printf '%P %s %T@\n' 2>/dev/null | LC_ALL=C.UTF-8 sort > $S1/cloth_sim_listing_after_recheck.txt
cmp -s $S1/cloth_sim_listing_before.txt $S1/cloth_sim_listing_after_recheck.txt && say "the cloth_sim listing is unchanged" || say "WARNING: the cloth_sim listing changed"
echo "$rc $(date -u +%FT%TZ)" > $S1/S1_RECHECK_DONE
say "law_s1_recheck end rc $rc: $VALUES/s1_new.json"
exit $rc
