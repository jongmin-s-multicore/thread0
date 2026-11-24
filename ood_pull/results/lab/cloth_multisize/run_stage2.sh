#!/bin/bash
# Stage 2 of the cloth multisize experiment (design 20261112_cloth_multisize, section 10; request C4): evaluation of mid4 and the values of all arms. Coder, 2026-11-12.
#   2a  preconditions: STAGE1_DONE, the four Stage 0 parts, the training states runs/lab/cloth_multisize/train/mid4_s12/out/<model>_ep{10,15}.pt
#   2b  merge the ep10 and ep15 states of mid4 seeds 1 and 2 into evaluation-format checkpoints (repro/colab/ckpt_tools.py merge). CPU, minutes.
#   2c  evaluation part mid4: four models (mid4_s1_e10, mid4_s1_e15, mid4_s2_e10, mid4_s2_e15), nine sizes, 100 episodes, without ahead5. GPU job ms_eval1_mid4.
#   2d  values: check_eval.py new on the part, analyze_ms.py stage2 on the four Stage 0 parts and the mid4 part (values/stage2.json, tables_stage2.md, cells), the training
#       logs of the old runs and of mid4 (V5).
# Environment variables as in run_stage0.sh (MS_MODE, MS_GPU, MS_NEED_MB, MS_DEVICE, MS_OUT, MS_RESULTS), and two more (Engineer's request of 2026-11-12: the evaluation follows
# Stage 1 at once, the values step waits for the check of C5). Both unset: the chain is the whole Stage 2 as before.
#   MS_UNTIL=<step>  the chain ends with rc 0 after that step (2a_preconditions, 2b_merge_mid4, 2c_eval_mid4 or 2d_values = the whole chain). After 2c_eval_mid4 the marker
#                    $MS_OUT/stage2/STAGE2_EVAL_DONE is written, after 2a or 2b the marker STAGE2_UNTIL_<step>. STAGE2_DONE is not written: Stage 2 is not done.
#   MS_FROM=<step>   the chain starts at that step. The steps before it do not run; their lines are taken from the steps.txt of the previous run, and the chain refuses to start
#                    (rc 1, nothing changed) when one of them has no line with rc 0 there. MS_FROM=2d_values runs the values step alone and writes STAGE2_DONE when it passes.
#   A wrong step name or MS_FROM after MS_UNTIL ends with rc 2 before anything is changed.
#   markers: a run removes STAGE2_DONE, STAGE2_FAILED and STAGE2_UNTIL_*, and STAGE2_EVAL_DONE when it runs 2c.
#
# usage: tmux new -d -s ms-stage2 "env -i HOME=$HOME PATH=/usr/local/bin:/usr/bin:/bin LANG=C.UTF-8 bash results/lab/cloth_multisize/run_stage2.sh 2>&1 | tee -a runs/lab/cloth_multisize/stage2.log"
#   the evaluation only:  MS_UNTIL=2c_eval_mid4 bash results/lab/cloth_multisize/run_stage2.sh     the values step later:  MS_FROM=2d_values bash results/lab/cloth_multisize/run_stage2.sh
STAGE=stage2
. ${DINO_WORK:?set DINO_WORK}/results/lab/cloth_multisize/ms_chain_lib.sh
ORDER=(2a_preconditions 2b_merge_mid4 2c_eval_mid4 2d_values)
LAST=$(( ${#ORDER[@]} - 1 )); FROM_I=0; UNTIL_I=$LAST
idx_of() { local i; for i in "${!ORDER[@]}"; do [ "${ORDER[$i]}" = "$1" ] && { echo $i; return 0; }; done; return 1; }
if [ -n "${MS_FROM:-}" ]; then FROM_I=$(idx_of "$MS_FROM") || { say "MS_FROM=$MS_FROM is not a step of Stage 2 (${ORDER[*]})"; exit 2; }; fi
if [ -n "${MS_UNTIL:-}" ]; then UNTIL_I=$(idx_of "$MS_UNTIL") || { say "MS_UNTIL=$MS_UNTIL is not a step of Stage 2 (${ORDER[*]})"; exit 2; }; fi
[ $FROM_I -le $UNTIL_I ] || { say "MS_FROM=$MS_FROM comes after MS_UNTIL=$MS_UNTIL"; exit 2; }
PREV_STEPS=$(cat $MS_OUT/$STAGE/steps.txt 2>/dev/null)   # the previous run; chain_init empties the file
CARRY=()
for ((i = 0; i < FROM_I; i++)); do  # the steps before MS_FROM must have rc 0 in the previous run, their lines are carried over
  line=$(awk -v n=${ORDER[$i]} '$1 == n && $2 == 0 {l = $0} END {print l}' <<< "$PREV_STEPS")
  [ -n "$line" ] || { say "MS_FROM=$MS_FROM: $MS_OUT/$STAGE/steps.txt has no line with rc 0 for ${ORDER[$i]}, run the earlier steps first (nothing was changed)"; exit 1; }
  CARRY+=("$line")
done
chain_init
for line in "${CARRY[@]}"; do echo "$line" >> $STEPS; done
rm -f $DIR/STAGE2_UNTIL_*; [ $FROM_I -le $(idx_of 2c_eval_mid4) ] && rm -f $DIR/STAGE2_EVAL_DONE
[ -z "${MS_FROM:-}${MS_UNTIL:-}" ] || say "MS_FROM=${MS_FROM:-} (first step ${ORDER[$FROM_I]}), MS_UNTIL=${MS_UNTIL:-} (last step ${ORDER[$UNTIL_I]}), ${#CARRY[@]} step line(s) carried over from the previous run"
cd $ROOT/thread0 && . repro/env.sh > /dev/null; cd $ROOT
BASE=train_cloth_sim_h1f5; RUNS=$ROOT/runs/cloth_size; DEV=${MS_DEVICE:-cuda}
TRAIN=$MS_OUT/train/mid4_s12; EVAL=$DIR/eval; CHK=$DIR/check; S0=$MS_OUT/stage0/eval
WRAP=$RES/run_ms_eval_v1.sh
MODELS="mid4_s1_e10=${BASE}_mid4_s1:10,mid4_s1_e15=${BASE}_mid4_s1:15,mid4_s2_e10=${BASE}_mid4_s2:10,mid4_s2_e15=${BASE}_mid4_s2:15"
PARTS0="ind_only ind_a026 ind_a248 ref"

preconditions() {
  local ok=0 p s e
  [ "$(cut -d' ' -f1 $TRAIN/DRIVER_DONE 2>/dev/null)" = 0 ] && [ -f $MS_OUT/stage1/STAGE1_DONE ] || { say "Stage 1 is not done (STAGE1_DONE, DRIVER_DONE rc 0)"; ok=1; }
  for p in $PARTS0; do [ "$(cat $S0/part_$p.rc 2>/dev/null)" = 0 ] && [ -f $S0/part_$p.npz ] || { say "Stage 0 part $p missing"; ok=1; }; done
  for s in 1 2; do for e in 10 15; do [ -f $TRAIN/out/${BASE}_mid4_s${s}_ep$e.pt ] || { say "missing training state mid4 s$s ep$e"; ok=1; }; done; done
  return $ok
}

merges() {
  cd $ROOT/thread0 || return 1
  local s e
  for s in 1 2; do for e in 10 15; do
    python repro/colab/ckpt_tools.py merge $DINO_TRAIN $BASE $TRAIN/out/${BASE}_mid4_s${s}_ep$e.pt ${BASE}_mid4_s$s 2>&1 | grep "^wrote" || return 1
  done; done
}

eval_mid4() { queue_job ms_eval1_mid4 $EVAL/part_mid4.rc bash $WRAP $EVAL/part_mid4.npz "$MODELS" --sizes ${MS_SIZES:-a026,a040,a060,a080,ind,a125,a160,a200,a248} --no_ahead5 --device $DEV; }

values() {
  local files="" p
  for p in $PARTS0; do files="$files $S0/part_$p.npz"; done
  [ "$(cat $EVAL/part_mid4.rc 2>/dev/null)" = 0 ] || { say "part mid4 has no rc 0"; return 1; }
  $LABPY $RES/check_eval.py new $EVAL/part_mid4.npz --out $CHK/new_keys.json || return 1
  $LABPY $RES/analyze_ms.py stage2 $files $EVAL/part_mid4.npz --out_dir $MS_RESULTS --train_logs $RUNS $TRAIN
}

run_step() {  # run_step <step name> <command...>: not run before MS_FROM; the chain ends with a marker after MS_UNTIL
  local name=$1 i; i=$(idx_of $name)
  [ $i -ge $FROM_I ] || { say "STEP $name skipped (MS_FROM=$MS_FROM, its line comes from the previous run)"; return 0; }
  step "$@"
  if [ $i = $UNTIL_I ] && [ $UNTIL_I != $LAST ]; then
    local mark=$DIR/STAGE2_UNTIL_$name
    [ $name = 2c_eval_mid4 ] && mark=$DIR/STAGE2_EVAL_DONE
    echo "$(date -u +%FT%TZ) steps $(wc -l < $STEPS) all rc 0, ended after $name (MS_UNTIL=$MS_UNTIL), STAGE2_DONE is not written" > $mark
    say "STAGE2 ended after $name (MS_UNTIL): marker $mark; the rest runs with MS_FROM=${ORDER[$((i + 1))]}"
    exit 0
  fi
  return 0
}

run_step 2a_preconditions preconditions
run_step 2b_merge_mid4 merges
run_step 2c_eval_mid4 eval_mid4
run_step 2d_values values
chain_done
