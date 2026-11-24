#!/bin/bash
# Evaluation chain of the 30-epoch runs for EITHER GPU (design 20261118_cloth_mid4_longer, 10 L2 and 11 CL2; Coder 2026-11-18, request of Hardware for Lab: "GPU 1 VL4", both GPUs evaluate from about 18:53 UTC).
# run_eval_g.sh is run_eval.sh (sha256 ab5e5d0d..., not changed: a chain on GPU 0 may be running it) with these differences; on GPU 0 (MS_GPU=0) it gives the same names, files and steps as run_eval.sh:
#   - MS_GPU other than 0 (GPU 1, the RTX 3090 of the stored values): every name of the control job and of the GPU-wide files gets the suffix _gpu<N>: part_ctrl_gpu1.npz (+ .rc, .log), job name ml_eval_ctrl_gpu1,
#     EVAL_DONE_ctrl_gpu1, check/new_keys_ctrl_gpu1.json, check/complete_ctrl_gpu1.json, check/vl4_gpu1.log, values/vl4_gpu1.json (the VL4 record of GPU 1; values/vl4.json stays that of GPU 0), NOTIFY_LAB_VL4_gpu1;
#     the chain's own files steps_gpu1.txt, LEVAL_DONE_gpu1, LEVAL_FAILED_gpu1 (two chains, one per GPU, do not overwrite each other's steps and markers). Parts of runs are named by the run as before
#     (part_mid4_s1.npz ...): one run is evaluated on one GPU only.
#   - the run jobs on ANY GPU need the VL4 record of THEIR GPU with "pass": true (values/vl4.json on GPU 0 as before, values/vl4_gpu1.json on GPU 1; run the ctrl job on that GPU first: ML_EVAL_JOBS=ctrl).
#     ML_SKIP_VL4=1 skips it. The run_eval.sh condition was on GPU 0 only.
#   - the per-job values step (analyze_longer_g.py, else analyze_longer.py) runs under flock (two chains may finish jobs at the same time) and logs to check/analyze_longer<suffix>.log. analyze_longer.py reads part_ctrl.npz and values/vl4.json only
#     (GPU 0); analyze_longer_g.py (Lab's request of 2026-11-18) compares a run with the control part of the GPU that evaluated it and lists the GPU of every part.
# The rest of this header is run_eval.sh's. A new file: run_eval_b.sh of test B and run_ms_eval_v1.sh / cloth_size_eval2.py are not changed.
# Jobs (ML_EVAL_JOBS, default "ctrl mid4:0 mid4:3 all9:1 all9:2 mid4:1 mid4:2", Hardware's names ml_eval_ctrl, ml_eval_s<seed>, ml_eval_all9_s<seed>; one job per start: ML_EVAL_JOBS=mid4:0):
#   ctrl       the six original checkpoints (mid4 seed 0 and 3 epoch 14 and 15, seed 1 and 2 epoch 15; the train_runs/outputs/train_cloth_sim_h1f5_mid4_s<seed> folders of test B and Stage 2) evaluated on the
#              evaluation GPU: labels mid4_s0_e14 ... mid4_s2_e15, part_ctrl.npz (6 labels). VL4: vl4_check_l.py compares their P_roll, P_1, u_law, v with the stored values (tolerance 0.01). A part that does not pass
#              writes NOTIFY_LAB_VL4 ("evaluate on GPU 1: MS_GPU=1") and the later jobs on GPU 0 refuse to start (values/vl4.json must say pass); the chain itself ends with rc 0.
#   mid4:<s>   run mid4 seed s: 13 checkpoints (epochs 10-15, 20, 25-30), labels mid4L_s<s>_e<epoch>, merged model train_cloth_sim_h1f5_mid4L_s<s>, part_mid4_s<s>.npz (11,700 model-episodes)
#   all9:<s>   run all9 seed s: labels all9_s<s>_e<epoch>, merged model train_cloth_sim_h1f5_all9_s<s>, part_all9_s<s>.npz
# Steps of a run job:   e2a_<job>_preconditions   the training of the run is done (train/DRIVER_DONE_<run> with rc 0 and check/run_<run>.json pass), its 13 training states exist, the base model checkpoint exists,
#                                                  cloth_size_eval2.py has the sha256 of Stage 2 (55be0000...), VL4 passed when the evaluation GPU is GPU 0 (ML_SKIP_VL4=1 skips that), 4,000 MiB of GPU
#                                                  memory and 8 GB RAM are free (waits up to AO_WAIT_S, 3600 s)
#                       e2b_<job>_merge          ckpt_tools.py merge (unchanged) of the 13 states into train_runs/outputs/<merged model>/checkpoints/model_<epoch>.pth. New folders: no existing checkpoint is touched. CPU, minutes.
#                       e2c_<job>_merge_check    merge_check_l.py: trained tensors equal the training state bit by bit, frozen tensors equal the base model, epoch, names (the PC5 check)
#                       e2d_<job>_eval           the part: 13 labels, nine sizes of cloth_sim, 100 episodes, --no_ahead5, the unchanged cloth_size_eval2.py through run_ms_eval_v1.sh. One GPU job, about 29 minutes.
#                       e2e_<job>_checks         check_eval.py new (the keys of Appendix A.2) and check_complete_l.py (labels, nine sizes, 100 episodes, the same episode names as Stage 0, GPU name, checkpoint table, rc)
#                       e2f_<job>_values         analyze_longer.py --allow_partial: the values of every part that exists (CPU, seconds; skipped with a note when the file is not there). The values of all runs: run_values_l.sh.
# Steps of the ctrl job: e2a_ctrl_preconditions, e2d_ctrl_eval, e2e_ctrl_checks, e2g_ctrl_vl4.
# Output: runs/lab/cloth_mid4_longer/leval/eval/part_<job>.npz (+ .rc, .log), leval/check/*.json, values/vl4.json, DRIVER_DONE-like markers leval/EVAL_DONE_<job> ("<rc> <UTC>"), leval/jobs_done.txt. Every step is logged
# with its rc; steps.txt lists "<step> <rc> <seconds>" of this start; the marker LEVAL_DONE (or LEVAL_FAILED) is in runs/lab/cloth_mid4_longer/leval/ (rewritten by every start: with one job per start read EVAL_DONE_<job>).
# GPU: MS_GPU, else the CUDA_VISIBLE_DEVICES of the lab queue, else 0 (the evaluation GPU of the design: RTX 3090 Ti; the training is on GPU 1). The GPU name that check_complete_l.py expects is that of the GPU MS_GPU.
# usage: tmux new -d -s ml-eval "env -i HOME=$HOME PATH=/usr/local/bin:/usr/bin:/bin LANG=C.UTF-8 MS_GPU=0 ML_EVAL_JOBS=ctrl bash results/lab/cloth_mid4_longer/run_eval.sh 2>&1 | tee -a runs/lab/cloth_mid4_longer/leval.log"
#   GPU 1 (this file): tmux new -d -s ml-eval-g1 "env -i HOME=$HOME PATH=/usr/local/bin:/usr/bin:/bin LANG=C.UTF-8 MS_GPU=1 ML_EVAL_JOBS=ctrl bash results/lab/cloth_mid4_longer/run_eval_g.sh 2>&1 | tee -a runs/lab/cloth_mid4_longer/leval_gpu1.log"
#   then the run jobs of GPU 1 (ML_EVAL_JOBS=mid4:1, ...): they look at values/vl4_gpu1.json.
#   Environment variables as in run_eval_b.sh: MS_MODE (direct or queue), MS_GPU, MS_DEVICE, MS_MAX_EPS (a smoke run: the first N episodes), MS_SIZES; MS_OUT (default runs/lab/cloth_mid4_longer), MS_RESULTS (default results/lab/cloth_mid4_longer).
#   MS_TRAIN_OUT: the folder of the training states (default $MS_OUT/train/out). ML_EVAL_EPOCHS (10,11,12,13,14,15,20,25,26,27,28,29,30). ML_SKIP_VL4=1, ML_SKIP_TRAIN_CHECK=1 (a test). MS_DRY=1 prints the commands and ends.
STAGE=leval
export MS_OUT=${MS_OUT:-${DINO_WORK:?set DINO_WORK}/runs/lab/cloth_mid4_longer}
export MS_RESULTS=${MS_RESULTS:-${DINO_WORK:?set DINO_WORK}/results/lab/cloth_mid4_longer}
. ${DINO_WORK:?set DINO_WORK}/results/lab/cloth_multisize/ms_chain_lib.sh
RESL=$ROOT/results/lab/cloth_mid4_longer
DEV=${MS_DEVICE:-cuda}; MAXEPS=${MS_MAX_EPS:-0}; SIZES=${MS_SIZES:-a026,a040,a060,a080,ind,a125,a160,a200,a248}
BASE=train_cloth_sim_h1f5
. ${DINO_WORK:?set DINO_WORK}/results/lab/cloth_action_ood/wait_resources.sh
export MS_GPU=${MS_GPU:-${CUDA_VISIBLE_DEVICES:-0}}
G=${MS_GPU%%,*}; SFX=""; [ "$G" != 0 ] && SFX="_gpu$G"   # GPU 0: the names of run_eval.sh; another GPU: a suffix on the GPU-wide names
VL4_JSON=$MS_RESULTS/values/vl4$SFX.json
TRAIN=$MS_OUT/train; TRAIN_OUT=${MS_TRAIN_OUT:-$TRAIN/out}
WRAP=$RES/run_ms_eval_v1.sh
JOBS=${ML_EVAL_JOBS:-"ctrl mid4:0 mid4:3 all9:1 all9:2 mid4:1 mid4:2"}
EVAL_EPOCHS=${ML_EVAL_EPOCHS:-10,11,12,13,14,15,20,25,26,27,28,29,30}
eargs=(); [ "$MAXEPS" != 0 ] && eargs+=(--max_eps $MAXEPS)
tag_of() { echo "${1%%:*}"; }
seed_of() { echo "${1##*:}"; }
name_of() { if [ "$1" = ctrl ]; then echo ctrl$SFX; else echo "$(tag_of $1)_s$(seed_of $1)"; fi; }   # mid4:0 -> mid4_s0; ctrl -> ctrl (GPU 0) or ctrl_gpu1
label_prefix() { case $(tag_of $1) in mid4) echo mid4L ;; all9) echo all9 ;; esac; }              # the label and merged-model tag of a run
merged_of() { echo "${BASE}_$(label_prefix $1)_s$(seed_of $1)"; }                                 # train_cloth_sim_h1f5_mid4L_s0
state_of() { echo "$TRAIN_OUT/${BASE}_$(tag_of $1)_s$(seed_of $1)_ep$2.pt"; }                      # the training state of the run at an epoch
models_of() {  # <job> -> label=model:epoch,...
  if [ "$1" = ctrl ]; then
    echo "mid4_s0_e14=${BASE}_mid4_s0:14,mid4_s0_e15=${BASE}_mid4_s0:15,mid4_s3_e14=${BASE}_mid4_s3:14,mid4_s3_e15=${BASE}_mid4_s3:15,mid4_s1_e15=${BASE}_mid4_s1:15,mid4_s2_e15=${BASE}_mid4_s2:15"
  else
    local out="" e; for e in ${EVAL_EPOCHS//,/ }; do out="$out,$(label_prefix $1)_s$(seed_of $1)_e$e=$(merged_of $1):$e"; done; echo "${out#,}"
  fi
}
gpu_expect() { nvidia-smi --query-gpu=name --format=csv,noheader -i ${MS_GPU%%,*} 2>/dev/null | head -n1 | sed 's/^NVIDIA GeForce //'; }
if [ "${MS_DRY:-0}" = 1 ]; then
  echo "MS_DRY=1, nothing is started. Jobs: $JOBS (GPU MS_GPU=${MS_GPU-unset}, expected GPU name '$(gpu_expect)', MS_MODE=${MS_MODE:-direct}; control part part_$(name_of ctrl).npz, VL4 record $VL4_JSON, steps steps$SFX.txt)"
  for j in $JOBS; do
    echo "== $j: merge $([ $j = ctrl ] && echo none || echo "ckpt_tools.py merge $DINO_TRAIN $BASE $(state_of $j '<epoch>') $(merged_of $j)  for epochs $EVAL_EPOCHS")"
    echo "   evaluation: bash $WRAP $MS_OUT/leval/eval/part_$(name_of $j).npz \"$(models_of $j)\" --sizes $SIZES --no_ahead5 ${eargs[*]} --device $DEV"
  done
  exit 0
fi
if [ -z "$SFX" ]; then chain_init; else   # another GPU: its own steps file and markers (chain_init of the library rewrites steps.txt and the markers of the chain of GPU 0)
  DIR=$MS_OUT/$STAGE; mkdir -p $DIR/eval $DIR/check $MS_RESULTS/values
  STEPS=$DIR/steps$SFX.txt; MARK_DONE=$DIR/${STAGE^^}_DONE$SFX; MARK_FAILED=$DIR/${STAGE^^}_FAILED$SFX
  rm -f $MARK_DONE $MARK_FAILED; : > $STEPS
  say "$STAGE chain start on GPU $G: out $MS_OUT, results $MS_RESULTS, mode ${MS_MODE:-direct}, device ${MS_DEVICE:-cuda}, max_eps ${MS_MAX_EPS:-all}, user $(whoami), host $(hostname)"
  say "code: work tree thread0 $(git -C $ROOT/thread0 rev-parse --short HEAD), lab $(git -C $ROOT/results/lab rev-parse --short HEAD)"
fi
cd $ROOT/thread0 && . repro/env.sh > /dev/null; cd $ROOT
EVAL=$DIR/eval; CHK=$DIR/check; EXPECT_GPU=${ML_EXPECT_GPU-$(gpu_expect)}   # ML_EXPECT_GPU="" skips the GPU-name check (a CPU smoke run)

preconditions() {  # preconditions <job>
  local j=$1 ok=0 e name; name=$(name_of $j)
  wait_resources "${MS_GPU%%,*}" 4000 8 || ok=1
  say "the evaluation GPU is ${MS_GPU} ($EXPECT_GPU)"
  [ -f $DINO_TRAIN/outputs/$BASE/checkpoints/model_latest.pth ] || { say "missing the base model checkpoint"; ok=1; }
  sha256sum $ROOT/thread0/repro/eval/cloth_size_eval2.py | grep -q '^55be0000' || { say "cloth_size_eval2.py is not the file of Stage 2 (55be0000...)"; ok=1; }
  [ -f $WRAP ] || { say "missing $WRAP"; ok=1; }
  if [ "$j" = ctrl ]; then
    for e in "mid4_s0:14" "mid4_s0:15" "mid4_s3:14" "mid4_s3:15" "mid4_s1:15" "mid4_s2:15"; do
      [ -f $DINO_TRAIN/outputs/${BASE}_${e%%:*}/checkpoints/model_${e##*:}.pth ] || { say "missing the original checkpoint ${BASE}_${e%%:*} epoch ${e##*:}"; ok=1; }
    done
    return $ok
  fi
  if [ "${ML_SKIP_TRAIN_CHECK:-0}" != 1 ]; then
    [ "$(cut -d' ' -f1 $TRAIN/DRIVER_DONE_$name 2>/dev/null)" = 0 ] || { say "run $name: $TRAIN/DRIVER_DONE_$name has no rc 0"; ok=1; }
    $LABPY -c "import json, sys; sys.exit(0 if json.load(open('$TRAIN/check/run_$name.json')).get('pass') is True else 1)" 2>/dev/null || { say "run $name: $TRAIN/check/run_$name.json is missing or does not say pass"; ok=1; }
  fi
  for e in ${EVAL_EPOCHS//,/ }; do [ -f $(state_of $j $e) ] || { say "missing the training state of $name epoch $e: $(state_of $j $e)"; ok=1; }; done
  if [ "${ML_SKIP_VL4:-0}" != 1 ]; then   # the VL4 record of THIS GPU (run_eval.sh asked for it on GPU 0 only)
    if [ "$G" = 0 ]; then local hint="evaluate on GPU 1 (MS_GPU=1) after its VL4, tell Lab"; else local hint="run the ctrl job on GPU $G first (MS_GPU=$G ML_EVAL_JOBS=ctrl), tell Lab if it does not pass"; fi
    $LABPY -c "import json, sys; sys.exit(0 if json.load(open('$VL4_JSON')).get('pass') is True else 1)" 2>/dev/null || { say "VL4 of GPU $G has not passed ($VL4_JSON): $hint"; ok=1; }
  fi
  return $ok
}
merges() {  # merges <job>
  local j=$1 e; cd $ROOT/thread0 || return 1
  for e in ${EVAL_EPOCHS//,/ }; do
    python repro/colab/ckpt_tools.py merge $DINO_TRAIN $BASE $(state_of $j $e) $(merged_of $j) 2>&1 | grep "^wrote" || return 1
  done
}
merge_check() { cd $ROOT/thread0 && python $RESL/merge_check_l.py --run $1 --epochs $EVAL_EPOCHS --ckpt_base $DINO_TRAIN --train_out $TRAIN_OUT --out $CHK/merge_check_$(name_of $1).json; }
eval_part() { local n; n=$(name_of $1); queue_job ml_eval_$n $EVAL/part_$n.rc bash $WRAP $EVAL/part_$n.npz "$(models_of $1)" --sizes $SIZES --no_ahead5 "${eargs[@]}" --device $DEV; }
checks() {  # checks <job>
  local n; n=$(name_of $1)
  [ "$(cat $EVAL/part_$n.rc 2>/dev/null)" = 0 ] || { say "part $n has no rc 0"; return 1; }
  $LABPY $RES/check_eval.py new $EVAL/part_$n.npz --out $CHK/new_keys_$n.json || return 1
  local extra=(); [ "$MAXEPS" != 0 ] && extra+=(--max_eps $MAXEPS)
  $LABPY $RESL/check_complete_l.py $EVAL/part_$n.npz --job $1 --rc $EVAL/part_$n.rc --expect_gpu "$EXPECT_GPU" --sizes $SIZES --epochs $EVAL_EPOCHS --out $CHK/complete_$n.json "${extra[@]}"
}
vl4() {  # VL4 of the evaluation GPU: a part that does not pass is a finding for Lab, not a failed chain
  $LABPY $RESL/vl4_check_l.py --parts $EVAL/part_$(name_of ctrl).npz --out $VL4_JSON > $CHK/vl4$SFX.log 2>&1; local rc=$?
  tail -n 2 $CHK/vl4$SFX.log | cut -c1-300
  if [ $rc != 0 ]; then
    if [ "$G" = 0 ]; then echo "VL4 did not pass (rc $rc), $(date -u +%FT%TZ): evaluate the new checkpoints on GPU 1 (MS_GPU=1, RTX 3090) and tell Lab; see $VL4_JSON" > $DIR/NOTIFY_LAB_VL4
    else echo "VL4 did not pass on GPU $G (rc $rc), $(date -u +%FT%TZ): tell Lab; see $VL4_JSON" > $DIR/NOTIFY_LAB_VL4$SFX; fi
    say "NOTIFY LAB: VL4 did not pass: the evaluation GPU ${MS_GPU} gives other values than the stored ones (RTX 3090); record $VL4_JSON"
  else
    rm -f $DIR/NOTIFY_LAB_VL4$SFX
    say "VL4 of GPU $G passed ($VL4_JSON)"
  fi
  return 0
}
values() {
  local A=analyze_longer_g.py; [ -f $RESL/$A ] || A=analyze_longer.py   # edition g knows the two evaluation GPUs (control part and VL4 record per GPU) and writes the training place
  [ -f $RESL/$A ] || { say "analyze_longer.py is not there yet: the values step is skipped"; return 0; }
  flock $DIR/values.lock $LABPY $RESL/$A --allow_partial --parts_dir $EVAL --train_dir $TRAIN --out_dir $MS_RESULTS > $CHK/analyze_longer$SFX.log 2>&1; local rc=$?; tail -n 2 $CHK/analyze_longer$SFX.log | cut -c1-300; return $rc
}
job_done() { echo "$1 $(date -u +%FT%TZ)" >> $DIR/jobs_done.txt; }

for j in $JOBS; do
  n=$(name_of $j)
  step e2a_${n}_preconditions preconditions $j
  if [ "$j" != ctrl ]; then
    step e2b_${n}_merge merges $j
    step e2c_${n}_merge_check merge_check $j
  fi
  step e2d_${n}_eval eval_part $j
  step e2e_${n}_checks checks $j
  if [ "$j" = ctrl ]; then step e2g_${n}_vl4 vl4; else step e2f_${n}_values values; fi
  echo "0 $(date -u +%FT%TZ)" > $DIR/EVAL_DONE_$n
  job_done $n
done
chain_done
