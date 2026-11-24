#!/bin/bash
# A'2 of test A' (design 20261112_cloth_action_ood_prime, 5 and 10; request CP2): evaluation of the existing arms and mid4 (seeds 1, 2 and the seeds 0, 3 of test B) on the splits of A'. Coder, 2026-11-12.
#   2a  preconditions: A'1 done (ap1/AP1_DONE) and its data check passed (values/ap1_check.json, pass true: VA4, VA6), the splits have metadata.pt, the checkpoints of every label exist
#       (train_runs/outputs/<name>/checkpoints/model_<ep>.pth; for the seeds 0 and 3 of test B the merged evaluation checkpoints, after TRAIN_DONE), cloth_size_eval2.py is the file of the
#       Engineer's record (sha256 55be0000...), GPU memory and RAM free (a bounded wait of AO_WAIT_S s)
#   2b  the CA3 check on the evaluation device: eval_ood.py against the unchanged cloth_size_eval2.py on the first 2 episodes of ind_n1 (ca3_check_ap.py --mode real; the same device for both runs)
#   2c  six parts, each one GPU job (eval_ood.py --data_root the A' folder, no ahead5), the same labels and checkpoints as in test A, Stage 0 and Stage 2:
#       part_ind_only, part_ind_a026, part_ind_a248, part_ref (the six run-checkpoints ep10, ep15 of the seeds 0, 1, 2 of the arm; splits ind_n1 100 and ind_n3 500 episodes; about 8 minutes each),
#       part_mid4 (mid4 seeds 1, 2 x ep10, ep15; splits ind_n1, ind_n3, a125_n1, a125_n3: 1,150 episodes; about 12 minutes),
#       part_mid4_b03 (mid4 seeds 0, 3 of test B x ep14, ep15; the same four splits; about 12 minutes)
#   2d  check_eval_ap.py (= check_eval_a.py with the token identity rule of the Engineer's criteria) on all parts: the new keys (PC2 of the multisize test), completeness (--counts of A'), labels and checkpoints
#       as in Stage 0 and 2 -> values/ap2_check.json. A cell that does not pass the token identity (1e-4) but has at most 4 float32 rounding units (residual / (2^-24 (|z1| + |z1/copy| + 2|zb| + |zc|)),
#       "float32 rounding, the denominator is near 0") does not make this step rc 1; a cell above 4 units does. Every such cell (part, split, label, episode, step, the four values, the residual in
#       absolute value, relative to z1/copy and in units) is in the json and in the log; no value is removed.
# Output: runs/lab/cloth_action_ood_prime/eval/<part>.npz (+ .rc, .log, .npz.wrapper.json). Every step is logged with its rc; steps.txt lists "<step> <rc> <seconds>"; the marker AP2_DONE (or AP2_FAILED)
# is in runs/lab/cloth_action_ood_prime/ap2/. About 58 minutes on GPU 0 (test A: 1,800 model-episodes in 251 s, 2,800 in 436 s). A part that fails stops the chain (the parts that are done stay).
# usage: tmux new -d -s ap-a2 "env -i HOME=$HOME PATH=/usr/local/bin:/usr/bin:/bin LANG=C.UTF-8 bash results/lab/cloth_action_ood/run_ap2.sh 2>&1 | tee -a runs/lab/cloth_action_ood_prime/ap2.log"
#   GPU: MS_GPU=0 (direct mode) or MS_MODE=queue (jobs ap_eval_<part>). AP_PARTS="ind_only mid4" runs some parts only; AP_TEST_PART="s0_e15=train_cloth_sim_h1f5:15" runs one part "test" (tests of the chain).
STAGE=ap2
. ${DINO_WORK:?set DINO_WORK}/results/lab/cloth_action_ood/ap_chain_lib.sh
chain_init
cd $ROOT/thread0 && . repro/env.sh > /dev/null; cd $ROOT
EVAL=$MS_OUT/eval; CHK=$DIR/check; mkdir -p $EVAL
WRAP=${AO_EVAL_WRAP:-$AO/run_ao_eval_v1.sh}   # a test of the chain replaces it by a stand-in that makes a part without the evaluation (AO_EVAL_WRAP)
eargs=(--data_root $AO_DATA); [ "$MAXEPS" != 0 ] && eargs+=(--max_eps $MAXEPS)
SIZES_IND=$(splits_of ind); SIZES_MID4="$SIZES_IND,$(splits_of a125)"
TRAIN_B=${AO_TRAIN_B:-$ROOT/runs/lab/cloth_mid4_seeds03/train}
m() { echo "$1_e10=$2:10,$1_e15=$2:15"; }
declare -A PART SIZES
PART[ind_only]="$(m s0 $BASE),$(m s1 ${BASE}_ind_s1),$(m s2 ${BASE}_ind_s2)"
PART[ind_a026]="$(m a026 ${BASE}_a026),$(m a026_s1 ${BASE}_a026_s1),$(m a026_s2 ${BASE}_a026_s2)"
PART[ind_a248]="$(m a248 ${BASE}_a248),$(m a248_s1 ${BASE}_a248_s1),$(m a248_s2 ${BASE}_a248_s2)"
PART[ref]="$(m a026a248 ${BASE}_a026a248),$(m a026a248_s1 ${BASE}_a026a248_s1),$(m a026a248_s2 ${BASE}_a026a248_s2)"
PART[mid4]="mid4_s1_e10=${BASE}_mid4_s1:10,mid4_s1_e15=${BASE}_mid4_s1:15,mid4_s2_e10=${BASE}_mid4_s2:10,mid4_s2_e15=${BASE}_mid4_s2:15"
PART[mid4_b03]="mid4_s0_e14=${BASE}_mid4_s0:14,mid4_s0_e15=${BASE}_mid4_s0:15,mid4_s3_e14=${BASE}_mid4_s3:14,mid4_s3_e15=${BASE}_mid4_s3:15"
for p in ind_only ind_a026 ind_a248 ref; do SIZES[$p]=$SIZES_IND; done; SIZES[mid4]=$SIZES_MID4; SIZES[mid4_b03]=$SIZES_MID4
PARTS=${AP_PARTS:-"ind_only ind_a026 ind_a248 ref mid4 mid4_b03"}
if [ -n "${AP_TEST_PART:-}" ]; then PART[test]="$AP_TEST_PART"; SIZES[test]=$SIZES_IND; PARTS=test; fi   # a test of the chain: one part "test" with the model spec label=name:epoch given in AP_TEST_PART

preconditions() {
  local ok=0 p spec name ep z sp
  wait_resources "${MS_GPU%%,*}" $AO_NEED_MB_EVAL $AO_RAM_GB_EVAL || ok=1
  [ -f $MS_OUT/ap1/AP1_DONE ] || { say "A'1 is not done (ap1/AP1_DONE)"; ok=1; }
  $PYTORCH -c "import json,sys; d=json.load(open('$MS_RESULTS/values/ap1_check.json')); sys.exit(0 if d['pass'] else 1)" 2> /dev/null || { say "the data check of A'1 (values/ap1_check.json) is missing or did not pass"; ok=1; }
  [ -d $AO_DATA ] || { say "data folder $AO_DATA missing"; ok=1; }
  for z in ${AO_SIZES//,/ }; do for sp in $(splits_of $z | tr ',' ' '); do [ -f $AO_DATA/${sp}_test/metadata.pt ] || { say "split $sp has no metadata.pt"; ok=1; }; done; done
  case " $PARTS " in *" mid4_b03 "*) [ -f $TRAIN_B/TRAIN_DONE ] || { say "the training of test B is not done ($TRAIN_B/TRAIN_DONE)"; ok=1; } ;; esac
  for p in $PARTS; do for spec in ${PART[$p]//,/ }; do
    name=${spec#*=}; name=${name%:*}; ep=${spec##*:}
    [ -f $DINO_TRAIN/outputs/$name/checkpoints/model_$ep.pth ] || { say "missing checkpoint $name model_$ep.pth (label ${spec%%=*})"; ok=1; }
  done; done
  sha256sum $ROOT/thread0/repro/eval/cloth_size_eval2.py | grep -q '^55be0000' || { say "cloth_size_eval2.py is not the file of the Engineer's record (55be0000...)"; ok=1; }
  return $ok
}
ca3() {
  CUDA_VISIBLE_DEVICES=$MS_GPU $PYTORCH $AO/ca3_check_ap.py --mode real --device $DEV --data_root $AO_DATA --out $CHK/ca3_check_real.json --scratch $CHK/ca3_real > $CHK/ca3_check.log 2>&1; local rc=$?; tail -n 2 $CHK/ca3_check.log | cut -c1-250; return $rc
}
eval_part() { MS_NEED_MB=$AO_NEED_MB_EVAL queue_job ap_eval_$1 $EVAL/part_$1.rc bash $WRAP $EVAL/part_$1.npz "${PART[$1]}" --sizes ${SIZES[$1]} --no_ahead5 "${eargs[@]}" --device $DEV; }
checks() {
  local files="" p; for p in $PARTS; do files="$files $EVAL/part_$p.npz"; [ "$(cat $EVAL/part_$p.rc 2>/dev/null)" = 0 ] || { say "part $p has no rc 0"; return 1; }; done
  local extra=(); [ "$MAXEPS" != 0 ] && extra+=(--max_eps $MAXEPS)
  $PYTORCH $AO/check_eval_ap.py $files --ks $AO_KS --counts "$AO_COUNTS" --rc_dir $EVAL --out $MS_RESULTS/values/ap2_check.json "${extra[@]}" > $CHK/check_eval_ap.log 2>&1; local rc=$?; command grep "token identity cell\|false flags" $CHK/check_eval_ap.log | cut -c1-330; tail -n 2 $CHK/check_eval_ap.log | cut -c1-250; return $rc
}

step 2a_preconditions preconditions
if [ "${AO_SKIP_CA3:-0}" = 1 ]; then say "2b_ca3_check skipped (AO_SKIP_CA3=1, a test of the chain)"; else step 2b_ca3_check ca3; fi
for p in $PARTS; do step 2c_eval_$p eval_part $p; done
step 2d_checks checks
chain_done
