#!/bin/bash
# Values of test B (design 20261112_cloth_mid4_seeds03, 9 and 11 CB3). CPU, seconds. A new file. Coder, 2026-11-12.
#   v0  preconditions: the evaluation chain is done (beval/BEVAL_DONE, part_b03.npz with rc 0)
#   v1  analyze_b.py: VB1, u_law, E1 share v, size classes, E1 classes, H-B1 / H-B2 / H-B0 arithmetic, Real / Enc->Dec / copy rows, the reference columns seed 1, 2 and their check against stage2.json,
#       the training values (VB2b, VB3b, steps) -> values/b.json (no time stamp), values/b_run.json, tables_b.md
#   v2  the self test of analyze_b.py (hand-made inputs: Delta of equal episodes, a plain-loop bootstrap with a stream per size, classes, v)
# The verdict sentences are the Designer's (result.md): nothing here writes one. Marker BVALUES_DONE (or BVALUES_FAILED) in runs/lab/cloth_mid4_seeds03/bvalues/.
# usage: tmux new -d -s b3-values "env -i HOME=$HOME PATH=/usr/local/bin:/usr/bin:/bin LANG=C.UTF-8 bash results/lab/cloth_mid4_seeds03/run_values_b.sh 2>&1 | tee -a runs/lab/cloth_mid4_seeds03/bvalues.log"
STAGE=bvalues
export MS_OUT=${MS_OUT:-${DINO_WORK:?set DINO_WORK}/runs/lab/cloth_mid4_seeds03}
export MS_RESULTS=${MS_RESULTS:-${DINO_WORK:?set DINO_WORK}/results/lab/cloth_mid4_seeds03}
. ${DINO_WORK:?set DINO_WORK}/results/lab/cloth_multisize/ms_chain_lib.sh
RESB=$ROOT/results/lab/cloth_mid4_seeds03
chain_init
EVAL=$MS_OUT/beval/eval; CHK=$DIR/check
preconditions() {
  local ok=0
  [ -f $MS_OUT/beval/BEVAL_DONE ] || { say "the evaluation chain is not done (beval/BEVAL_DONE)"; ok=1; }
  [ "$(cat $EVAL/part_b03.rc 2>/dev/null)" = 0 ] && [ -f $EVAL/part_b03.npz ] || { say "part_b03 has no rc 0 or no npz"; ok=1; }
  return $ok
}
analyze() { $LABPY $RESB/analyze_b.py --b_part $EVAL/part_b03.npz --out_dir $MS_RESULTS --train_dir $MS_OUT/train > $CHK/analyze_b.log 2>&1; local rc=$?; tail -n 2 $CHK/analyze_b.log | cut -c1-300; return $rc; }
selftest() { $LABPY $RESB/analyze_b.py --selftest > $CHK/selftest_b.log 2>&1; local rc=$?; tail -n 1 $CHK/selftest_b.log; return $rc; }
step v0_preconditions preconditions
step v1_analyze analyze
step v2_selftest selftest
chain_done
