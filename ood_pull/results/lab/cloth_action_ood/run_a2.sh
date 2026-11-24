#!/bin/bash
# A2 of the action-OOD test (design 20261112_cloth_action_ood, 10; request CA5): evaluation of the existing arms and mid4 on the new splits. Coder, 2026-11-12.
#   2a  preconditions: A1 done (or the data folder has the splits), the checkpoints of every label exist (train_runs/outputs/<name>/checkpoints/model_<ep>.pth), cloth_size_eval2.py is the
#       file of the Engineer's record (sha256 55be0000...)
#   2b  the CA3 check on the evaluation device: eval_ood.py against the unchanged cloth_size_eval2.py on the first 2 episodes of <size>_n1 (ca3_check.py --mode real; GPU: the same device for both runs)
#   2c  four parts of the existing arms: part_ind_only, part_ind_a026, part_ind_a248, part_ref (the six run-checkpoints ep10, ep15 of the seeds 0, 1, 2 of the arm, the splits ind_n<k>: with AO_KS=1,3
#       ind_n1 100 and ind_n3 200 episodes, no ahead5) and part_mid4 (mid4 seeds 1, 2 x ep10, ep15 on ind_n<k> and a125_n<k>: 700 episodes). The same labels and checkpoints as Stage 0 and 2 of the multisize test. Each part is one GPU job (about 11-16 minutes).
#   2d  check_eval_a.py: the new keys (PC2 of the multisize test), completeness, labels and checkpoints as in Stage 0 and 2 -> values/a2_check.json
# Output: runs/lab/cloth_action_ood/eval/<part>.npz (+ .rc, .log, .npz.wrapper.json). Every step is logged with its rc; the marker A2_DONE (or A2_FAILED) is in runs/lab/cloth_action_ood/a2/.
# usage: tmux new -d -s ao-a2 "env -i HOME=$HOME PATH=/usr/local/bin:/usr/bin:/bin LANG=C.UTF-8 bash results/lab/cloth_action_ood/run_a2.sh 2>&1 | tee -a runs/lab/cloth_action_ood/a2.log"
#   GPU: MS_GPU=0 (direct mode) or MS_MODE=queue. AO_KS is taken from the data folder when it is not set. MS_UNTIL is not offered: the stage is short.
STAGE=a2
. ${DINO_WORK:?set DINO_WORK}/results/lab/cloth_action_ood/ao_chain_lib.sh
chain_init
cd $ROOT/thread0 && . repro/env.sh > /dev/null; cd $ROOT
EVAL=$MS_OUT/eval; CHK=$DIR/check; mkdir -p $EVAL
WRAP=${AO_EVAL_WRAP:-$AO/run_ao_eval_v1.sh}   # a test of the chain replaces it by a stand-in that makes a part without the evaluation (AO_EVAL_WRAP)
eargs=(); [ "$MAXEPS" != 0 ] && eargs+=(--max_eps $MAXEPS)
[ "$AO_SMOKE" = 1 ] && eargs+=(--data_root $AO_DATA)
SIZES_IND=$(splits_of ind); SIZES_MID4="$SIZES_IND,$(splits_of a125)"
m() { echo "$1_e10=$2:10,$1_e15=$2:15"; }
declare -A PART SIZES
PART[ind_only]="$(m s0 $BASE),$(m s1 ${BASE}_ind_s1),$(m s2 ${BASE}_ind_s2)"
PART[ind_a026]="$(m a026 ${BASE}_a026),$(m a026_s1 ${BASE}_a026_s1),$(m a026_s2 ${BASE}_a026_s2)"
PART[ind_a248]="$(m a248 ${BASE}_a248),$(m a248_s1 ${BASE}_a248_s1),$(m a248_s2 ${BASE}_a248_s2)"
PART[ref]="$(m a026a248 ${BASE}_a026a248),$(m a026a248_s1 ${BASE}_a026a248_s1),$(m a026a248_s2 ${BASE}_a026a248_s2)"
PART[mid4]="mid4_s1_e10=${BASE}_mid4_s1:10,mid4_s1_e15=${BASE}_mid4_s1:15,mid4_s2_e10=${BASE}_mid4_s2:10,mid4_s2_e15=${BASE}_mid4_s2:15"
for p in ind_only ind_a026 ind_a248 ref; do SIZES[$p]=$SIZES_IND; done; SIZES[mid4]=$SIZES_MID4
PARTS="ind_only ind_a026 ind_a248 ref mid4"
if [ "$AO_SMOKE" = 1 ]; then PART=([smoke]="s0_e15=$BASE:15"); SIZES=([smoke]=$SIZES_IND); PARTS="smoke"; fi

preconditions() {
  local ok=0 p spec name ep
  wait_resources "${MS_GPU%%,*}" $AO_NEED_MB_EVAL $AO_RAM_GB_EVAL || ok=1
  [ -d $AO_DATA ] || { say "data folder $AO_DATA missing"; ok=1; }
  for z in ${AO_SIZES//,/ }; do for sp in $(splits_of $z | tr ',' ' '); do [ -f $AO_DATA/${sp}_test/metadata.pt ] || { say "split $sp has no metadata.pt"; ok=1; }; done; done
  [ "$AO_SMOKE" = 1 ] || [ -f $MS_OUT/a1/A1_DONE ] || { say "A1 is not done (a1/A1_DONE)"; ok=1; }
  for p in $PARTS; do for spec in ${PART[$p]//,/ }; do
    name=${spec#*=}; name=${name%:*}; ep=${spec##*:}
    [ -f $DINO_TRAIN/outputs/$name/checkpoints/model_$ep.pth ] || { say "missing checkpoint $name model_$ep.pth (label ${spec%%=*})"; ok=1; }
  done; done
  sha256sum $ROOT/thread0/repro/eval/cloth_size_eval2.py | grep -q '^55be0000' || { say "cloth_size_eval2.py is not the file of the Engineer's record (55be0000...)"; ok=1; }
  return $ok
}
ca3() {
  local mode=real; [ "$AO_SMOKE" = 1 ] && mode=alias
  CUDA_VISIBLE_DEVICES=$MS_GPU $PYTORCH $AO/ca3_check.py --mode $mode --device $DEV --out $CHK/ca3_check_$mode.json --scratch $CHK/ca3_$mode > $CHK/ca3_check.log 2>&1; local rc=$?; tail -n 2 $CHK/ca3_check.log | cut -c1-250; return $rc
}
eval_part() { MS_NEED_MB=$AO_NEED_MB_EVAL queue_job ao_eval_$1 $EVAL/part_$1.rc bash $WRAP $EVAL/part_$1.npz "${PART[$1]}" --sizes ${SIZES[$1]} --no_ahead5 "${eargs[@]}" --device $DEV; }
checks() {
  local files="" p; for p in $PARTS; do files="$files $EVAL/part_$p.npz"; [ "$(cat $EVAL/part_$p.rc 2>/dev/null)" = 0 ] || { say "part $p has no rc 0"; return 1; }; done
  local extra=(); [ "$MAXEPS" != 0 ] && extra+=(--max_eps $MAXEPS)
  $PYTORCH $AO/check_eval_a.py $files --ks $AO_KS --counts "$AO_COUNTS" --rc_dir $EVAL --out $MS_RESULTS/values/a2_check.json "${extra[@]}" > $CHK/check_eval_a.log 2>&1; local rc=$?; tail -n 3 $CHK/check_eval_a.log | cut -c1-250; return $rc
}

step 2a_preconditions preconditions
if [ "${AO_SKIP_CA3:-0}" = 1 ]; then say "2b_ca3_check skipped (AO_SKIP_CA3=1, a test of the chain)"; else step 2b_ca3_check ca3; fi
for p in $PARTS; do step 2c_eval_$p eval_part $p; done
step 2d_checks checks
chain_done
