#!/bin/bash
# Edition g (Coder 2026-11-18, Lab's request: two evaluation GPUs, the training place of every run): run_values_l.sh (not changed) with analyze_longer_g.py (and its self test) in v1 and v2, and v0 asking for the
# VL4 record of every GPU that evaluated a run part (values/vl4.json: GPU 0, values/vl4_gpu1.json: GPU 1, by the GPU name of the part). Jobs: the seven of run_values_l.sh, plus ctrl_gpu1 when leval/EVAL_DONE_ctrl_gpu1 exists.
# Values of the 30-epoch runs (design 20261118_cloth_mid4_longer, 7, 9 and 11 CL3, CL4). CPU, minutes. A new file; run_eval.sh runs a partial version of step v1 after every run job. Coder, 2026-11-18.
#   v0  preconditions: the seven evaluation jobs are done (leval/EVAL_DONE_ctrl, _mid4_s0 ... _all9_s2, each with rc 0 and its part with rc 0), values/vl4.json exists (VL4)
#   v1  analyze_longer_g.py (complete: a missing label ends it): VL1-VL6 values, D, dP, r_D, r_F, in-range counts, rerun control, hypothesis arithmetic, H-L3 classes, all9 values, untrained gap, episode-count gap,
#       Real / Enc->Dec / copy rows -> values/longer.json, values/longer_run.json, tables_longer.md, figures/*.png
#   v2  the self test of analyze_longer_g.py (hand-made inputs: equal epochs, half error, thresholds, incomplete windows; test B's part against b.json; stand-in parts end to end)
#   v3  extract_losses_v2.py: the second edition of the loss table (results/lab/analysis/loss_table/loss_table_v2.json and .md: the five old rows unchanged, mid4_30 and all9 rows, untrained gap)
# The verdict sentences are the Designer's (result.md): nothing here writes one. Marker LVALUES_DONE (or LVALUES_FAILED) in runs/lab/cloth_mid4_longer/lvalues/.
# usage: tmux new -d -s ml-values "env -i HOME=$HOME PATH=/usr/local/bin:/usr/bin:/bin LANG=C.UTF-8 bash results/lab/cloth_mid4_longer/run_values_g.sh 2>&1 | tee -a runs/lab/cloth_mid4_longer/lvalues.log"
#   ML_VALUES_PARTIAL=1 runs v1 with --allow_partial and skips the preconditions (the values of what exists); ML_VALUES_JOBS (default "ctrl mid4_s0 mid4_s3 all9_s1 all9_s2 mid4_s1 mid4_s2").
STAGE=lvalues
export MS_OUT=${MS_OUT:-${DINO_WORK:?set DINO_WORK}/runs/lab/cloth_mid4_longer}
export MS_RESULTS=${MS_RESULTS:-${DINO_WORK:?set DINO_WORK}/results/lab/cloth_mid4_longer}
. ${DINO_WORK:?set DINO_WORK}/results/lab/cloth_multisize/ms_chain_lib.sh
RESL=$ROOT/results/lab/cloth_mid4_longer
LT=$ROOT/results/lab/analysis/loss_table; LT_OUT=${ML_LT_OUT:-$LT}   # ML_LT_OUT: another output folder of the loss table (a test)
chain_init
EVAL=$MS_OUT/leval/eval; CHK=$DIR/check; TRAIN=$MS_OUT/train
JOBS=${ML_VALUES_JOBS:-"ctrl mid4_s0 mid4_s3 all9_s1 all9_s2 mid4_s1 mid4_s2"}
[ -z "${ML_VALUES_JOBS:-}" ] && [ -f $MS_OUT/leval/EVAL_DONE_ctrl_gpu1 ] && JOBS="$JOBS ctrl_gpu1"
PARTIAL=${ML_VALUES_PARTIAL:-0}
preconditions() {
  local ok=0 j
  [ "$PARTIAL" = 1 ] && { say "ML_VALUES_PARTIAL=1: the preconditions are not checked"; return 0; }
  for j in $JOBS; do
    [ "$(cut -d' ' -f1 $MS_OUT/leval/EVAL_DONE_$j 2>/dev/null)" = 0 ] || { say "evaluation job $j: leval/EVAL_DONE_$j has no rc 0"; ok=1; }
    [ "$(cat $EVAL/part_$j.rc 2>/dev/null)" = 0 ] && [ -f $EVAL/part_$j.npz ] || { say "part_$j has no rc 0 or no npz"; ok=1; }
  done
  # VL4: every GPU that evaluated a run part has its record (values/vl4.json: GPU 0, values/vl4_gpu1.json: GPU 1), found by the GPU name of the control part in the record
  $LABPY - $EVAL $MS_RESULTS/values <<'EOF' || ok=1
import glob, json, os, sys
import numpy as np
eval_dir, vdir = sys.argv[1:3]
gpus = {}
for p in sorted(glob.glob(f"{eval_dir}/part_mid4_s*.npz") + glob.glob(f"{eval_dir}/part_all9_s*.npz")):
    gpus.setdefault(json.loads(str(np.load(p)["meta"])).get("gpu_name"), []).append(os.path.basename(p))
rec = {}
for p in sorted(glob.glob(f"{vdir}/vl4*.json")):
    rec[((json.load(open(p)).get("parts") or [{}])[0]).get("gpu_name")] = os.path.basename(p)
bad = [g for g in gpus if g not in rec]
print("evaluation GPUs of the run parts:", gpus, "| VL4 records:", rec)
for g in bad:
    print("no VL4 record for", g)
sys.exit(1 if bad else 0)
EOF
  return $ok
}
analyze() {
  local extra=(); [ "$PARTIAL" = 1 ] && extra+=(--allow_partial)
  $LABPY $RESL/analyze_longer_g.py --parts_dir $EVAL --train_dir $TRAIN --out_dir $MS_RESULTS "${extra[@]}" > $CHK/analyze_longer_g.log 2>&1; local rc=$?; tail -n 2 $CHK/analyze_longer_g.log | cut -c1-300; return $rc
}
selftest() { $LABPY $RESL/analyze_longer_g.py --selftest > $CHK/selftest_longer_g.log 2>&1; local rc=$?; tail -n 1 $CHK/selftest_longer_g.log; return $rc; }
loss_table() {
  cd $ROOT && env PYTHONDONTWRITEBYTECODE=1 $ROOT/envs/dino_wm/bin/python $LT/extract_losses_v2.py --out_dir $LT_OUT --longer_json $MS_RESULTS/values/longer.json --train_dir $TRAIN > $CHK/loss_table_v2.log 2>&1; local rc=$?; tail -n 4 $CHK/loss_table_v2.log | cut -c1-300; return $rc
}
step v0_preconditions preconditions
step v1_analyze analyze
step v2_selftest selftest
step v3_loss_table loss_table
chain_done
