#!/bin/bash
# CA6 of the action-OOD test (design 20261112_cloth_action_ood 9.3 and 11, CA6; request CA5): evaluation of mid4 seeds 0 and 3 of test B (ep14, ep15) on the new splits, after B's training. Coder, 2026-11-12.
#   b0  preconditions: the training of test B is done (runs/lab/cloth_mid4_seeds03/train/TRAIN_DONE), the merged evaluation checkpoints model_14.pth and model_15.pth of train_cloth_sim_h1f5_mid4_s0 and _s3
#       exist (run_eval_b.sh of test B makes them), A2 is done
#   b1  part_mid4_b03: four labels (mid4_s0_e14, mid4_s0_e15, mid4_s3_e14, mid4_s3_e15) on ind_n<k> and a125_n<k>, 100 episodes, no ahead5. One GPU job (about 15 minutes).
#   b2  check_eval_a.py on the part -> values/a2b_check.json
# The values of this part go to analyze_a.py as the separate field seed03_b (no class, no hypothesis). Marker A2B_DONE (or A2B_FAILED) in runs/lab/cloth_action_ood/a2b/.
# usage: tmux new -d -s ao-a2b "env -i HOME=$HOME PATH=/usr/local/bin:/usr/bin:/bin LANG=C.UTF-8 bash results/lab/cloth_action_ood/run_a2_b03.sh 2>&1 | tee -a runs/lab/cloth_action_ood/a2b.log"
STAGE=a2b
. ${DINO_WORK:?set DINO_WORK}/results/lab/cloth_action_ood/ao_chain_lib.sh
chain_init
cd $ROOT/thread0 && . repro/env.sh > /dev/null; cd $ROOT
EVAL=$MS_OUT/eval; CHK=$DIR/check; mkdir -p $EVAL
WRAP=$AO/run_ao_eval_v1.sh
SIZES_MID4="$(splits_of ind),$(splits_of a125)"
MODELS="mid4_s0_e14=${BASE}_mid4_s0:14,mid4_s0_e15=${BASE}_mid4_s0:15,mid4_s3_e14=${BASE}_mid4_s3:14,mid4_s3_e15=${BASE}_mid4_s3:15"
TRAIN_B=${AO_TRAIN_B:-$ROOT/runs/lab/cloth_mid4_seeds03/train}
preconditions() {
  local ok=0 s e
  wait_resources "${MS_GPU%%,*}" $AO_NEED_MB_EVAL $AO_RAM_GB_EVAL || ok=1
  [ -f $TRAIN_B/TRAIN_DONE ] || { say "the training of test B is not done ($TRAIN_B/TRAIN_DONE)"; ok=1; }
  [ -f $MS_OUT/a2/A2_DONE ] || { say "A2 is not done (a2/A2_DONE)"; ok=1; }
  for s in 0 3; do for e in 14 15; do [ -f $DINO_TRAIN/outputs/${BASE}_mid4_s$s/checkpoints/model_$e.pth ] || { say "missing evaluation checkpoint ${BASE}_mid4_s$s model_$e.pth"; ok=1; }; done; done
  return $ok
}
eval_b03() { MS_NEED_MB=$AO_NEED_MB_EVAL queue_job ao_eval_mid4_b03 $EVAL/part_mid4_b03.rc bash $WRAP $EVAL/part_mid4_b03.npz "$MODELS" --sizes $SIZES_MID4 --no_ahead5 --device $DEV; }
checks() {
  [ "$(cat $EVAL/part_mid4_b03.rc 2>/dev/null)" = 0 ] || { say "part_mid4_b03 has no rc 0"; return 1; }
  $PYTORCH $AO/check_eval_a.py $EVAL/part_mid4_b03.npz --ks $AO_KS --counts "$AO_COUNTS" --rc_dir $EVAL --out $MS_RESULTS/values/a2b_check.json > $CHK/check_eval_a.log 2>&1; local rc=$?; tail -n 3 $CHK/check_eval_a.log | cut -c1-250; return $rc
}
step b0_preconditions preconditions
step b1_eval_mid4_b03 eval_b03
step b2_checks checks
chain_done
