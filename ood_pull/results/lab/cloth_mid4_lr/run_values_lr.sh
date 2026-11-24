#!/bin/bash
# Values chain of the runs with the learning rate lowered (design 20261119_cloth_mid4_lr_schedule, 7, 9 and 11 CS4; Coder 2026-11-19). CPU, minutes. A new file; the values of the 30-epoch test (values/longer.json) and its scripts are not changed.
#   v0  preconditions: for the four seeds the training is done (train/DRIVER_DONE_mid4_s<seed> rc 0, train/check/run_<run>.json pass, train/check/lr_<run>.json with VS2 pass), the evaluation is done (leval/EVAL_DONE_mid4S_s<seed> rc 0, part_mid4S_s<seed> and
#      part_vs4_s<seed> with rc 0 and npz), values/vs4_s<seed>.json exists (VS4: its pass is a value, not a precondition), values/vs3.json passes, values/command_compare.json passes (CS2), and the 30-epoch test's four constant parts exist
#   v1  analyze_lr.py (complete: a missing label ends it): the values of design 7 and 9 -> values/lr.json, values/lr_run.json, tables_lr.md, figures/*.png. Arithmetic only: the verdict sentences are the Designer's (result.md)
#   v2  the self test of analyze_lr.py (the hand inputs of the design: equal arms, half the error, signs; the input where only VS5 fails; incomplete windows; thresholds)
#   v3  recompute_lr_independent.py: every number of the decision values recomputed from the parts with its own code and compared with values/lr.json (1e-9) -> values/lr_recompute.json
#   v4  the self test of recompute_lr_independent.py (independence, mutations of lr.json that must be found, the hand inputs derived independently)
# ML_VALUES_PARTIAL=1 runs v1 with --allow_partial and skips v0 (the values of what exists; v3 then compares what it can: use it only to look). Marker LVALUES_DONE (or LVALUES_FAILED) in runs/lab/cloth_mid4_lr/lvalues/.
# usage: tmux new -d -s lr-values "env -i HOME=$HOME PATH=/usr/local/bin:/usr/bin:/bin LANG=C.UTF-8 bash results/lab/cloth_mid4_lr/run_values_lr.sh 2>&1 | tee -a runs/lab/cloth_mid4_lr/lvalues.log"
STAGE=lvalues
export MS_OUT=${MS_OUT:-${DINO_WORK:?set DINO_WORK}/runs/lab/cloth_mid4_lr}
export MS_RESULTS=${MS_RESULTS:-${DINO_WORK:?set DINO_WORK}/results/lab/cloth_mid4_lr}
. ${DINO_WORK:?set DINO_WORK}/results/lab/cloth_multisize/ms_chain_lib.sh
RESL=$ROOT/results/lab/cloth_mid4_lr
OLD=${ML_OLD_DIR:-$ROOT/runs/lab/cloth_mid4_longer}
chain_init
EVAL=$MS_OUT/leval/eval; CHK=$DIR/check; TRAIN=$MS_OUT/train
export TMPDIR=${TMPDIR:-$DIR/tmp}; mkdir -p $TMPDIR    # the self tests write large temporary parts: never /tmp (tmpfs with a quota)
PARTIAL=${ML_VALUES_PARTIAL:-0}
preconditions() {
  local ok=0 s run
  [ "$PARTIAL" = 1 ] && { say "ML_VALUES_PARTIAL=1: the preconditions are not checked"; return 0; }
  for s in 0 1 2 3; do
    run=mid4_s$s
    [ "$(cut -d' ' -f1 $TRAIN/DRIVER_DONE_$run 2>/dev/null)" = 0 ] || { say "training $run: $TRAIN/DRIVER_DONE_$run has no rc 0"; ok=1; }
    $LABPY -c "import json, sys; sys.exit(0 if json.load(open('$TRAIN/check/run_$run.json')).get('pass') is True else 1)" 2>/dev/null || { say "training $run: check/run_$run.json is missing or does not say pass"; ok=1; }
    $LABPY -c "import json, sys; sys.exit(0 if json.load(open('$TRAIN/check/lr_$run.json'))['vs2']['pass'] is True else 1)" 2>/dev/null || { say "training $run: check/lr_$run.json is missing or VS2 did not pass"; ok=1; }
    [ "$(cut -d' ' -f1 $MS_OUT/leval/EVAL_DONE_mid4S_s$s 2>/dev/null)" = 0 ] || { say "evaluation of seed $s: leval/EVAL_DONE_mid4S_s$s has no rc 0"; ok=1; }
    for p in mid4S_s$s vs4_s$s; do
      [ "$(cat $EVAL/part_$p.rc 2>/dev/null)" = 0 ] && [ -f $EVAL/part_$p.npz ] || { say "part_$p has no rc 0 or no npz"; ok=1; }
    done
    [ -f $MS_RESULTS/values/vs4_s$s.json ] || { say "missing $MS_RESULTS/values/vs4_s$s.json (VS4)"; ok=1; }
    [ -f $OLD/leval/eval/part_mid4_s$s.npz ] || { say "missing the constant part $OLD/leval/eval/part_mid4_s$s.npz"; ok=1; }
  done
  for f in vs3 command_compare; do
    $LABPY -c "import json, sys; sys.exit(0 if json.load(open('$MS_RESULTS/values/$f.json')).get('pass') is True else 1)" 2>/dev/null || { say "$MS_RESULTS/values/$f.json is missing or does not say pass"; ok=1; }
  done
  return $ok
}
analyze() {
  local extra=(); [ "$PARTIAL" = 1 ] && extra+=(--allow_partial)
  $LABPY $RESL/analyze_lr.py --parts_dir $EVAL --constant_parts_dir $OLD/leval/eval --train_dir $TRAIN --constant_train_dir $OLD/train --out_dir $MS_RESULTS "${extra[@]}" > $CHK/analyze_lr.log 2>&1; local rc=$?
  tail -n 2 $CHK/analyze_lr.log | cut -c1-400; return $rc
}
selftest() { $LABPY $RESL/analyze_lr.py --selftest > $CHK/selftest_lr.log 2>&1; local rc=$?; tail -n 1 $CHK/selftest_lr.log; return $rc; }
recompute() {
  $LABPY $RESL/recompute_lr_independent.py --lr_json $MS_RESULTS/values/lr.json --parts_dir $EVAL --constant_parts_dir $OLD/leval/eval --train_dir $TRAIN --out $MS_RESULTS/values/lr_recompute.json > $CHK/recompute_lr.log 2>&1; local rc=$?
  tail -n 1 $CHK/recompute_lr.log | cut -c1-500; return $rc
}
recompute_selftest() { $LABPY $RESL/recompute_lr_independent.py --selftest > $CHK/selftest_recompute_lr.log 2>&1; local rc=$?; tail -n 1 $CHK/selftest_recompute_lr.log; return $rc; }
step v0_preconditions preconditions
step v1_analyze analyze
step v2_selftest selftest
step v3_recompute recompute
step v4_recompute_selftest recompute_selftest
chain_done
