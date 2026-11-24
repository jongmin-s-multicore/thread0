#!/bin/bash
# Evaluation chain of the runs with the learning rate lowered, ONE seed per start (design 20261119_cloth_mid4_lr_schedule, 5, 9.1 VS4 and VS6, 10 L2 and 11 CS3; Coder 2026-11-19).
# A new file: run_eval_g.sh of the 30-epoch test (results/lab/cloth_mid4_longer), cloth_size_eval2.py (sha256 55be0000...), run_ms_eval_v1.sh, check_eval.py, merge_check_l.py and check_complete_l.py are not changed (used as they are).
# This chain is run_eval_g.sh with these differences only:
#   - the evaluation GPU is the one of the constant run of the seed (design 5): seeds 0 and 3 on GPU 0 (RTX 3090 Ti), seeds 1 and 2 on GPU 1 (RTX 3090). MS_GPU is derived from the seed; a job on another GPU is refused
#     (ML_ALLOW_OTHER_GPU=1 for a smoke run). Markers and steps carry the suffix _gpu<N> (two chains, one per GPU, do not overwrite each other).
#   - the checkpoints are those of the lowered run: the training states runs/lab/cloth_mid4_lr/train/out/train_cloth_sim_h1f5_mid4_s<seed>_ep<E>.pt for the epochs 20, 25, 26, 27, 28, 29, 30 (design 5: seven per seed), merged for
#     evaluation as train_runs/outputs/train_cloth_sim_h1f5_mid4S_s<seed>/checkpoints/model_<E>.pth (new folders), labels mid4S_s<seed>_e<E>, part_mid4S_s<seed>.npz (63,000 model-episodes: 7 labels x 9 sizes x 100 episodes).
#     When VS1 did not pass for the seed (check/lr_mid4_s<seed>.json, vs1.pass false) the epochs 10-15 are evaluated too (design 9.1: "그 seed 의 epoch 10-15 도 평가한다"). ML_EVAL_EPOCHS overrides the list.
#   - VS4 first (design 9.1): the constant run's epoch-30 checkpoint of the seed (its merged checkpoint of the 30-epoch test, train_cloth_sim_h1f5_mid4L_s<seed>/checkpoints/model_30.pth) is evaluated again on the same GPU, label
#     mid4L_s<seed>_e30, part_vs4_s<seed>.npz, and vs4_check_lr.py compares its P_roll, P_1 and u_law with the stored values (longer.json and the 30-epoch test's part) within 1e-6: values/vs4_s<seed>.json.
#     A VS4 that does not pass writes NOTIFY_LAB_VS4_s<seed> and the chain goes on (design 9.1: the two arms' checkpoints are then evaluated again on one GPU; Lab decides).
#   - no control job (VL4 of the 30-epoch test is replaced by VS4) and no values step per job: the values of all runs are run_values_lr.sh, after the four seeds.
# Steps of a job mid4:<seed> (e2a ... e2g, as run_eval_g.sh):
#   e2a_<n>_preconditions  the training of the run is done (train/DRIVER_DONE_mid4_s<seed> with rc 0, check/run_mid4_s<seed>.json pass, check/lr_mid4_s<seed>.json with vs2.pass true: VS1 may be false), the training states of the
#                          evaluation epochs exist, the constant run's merged checkpoint of epoch 30 exists, the base model checkpoint exists, cloth_size_eval2.py has the sha256 of Stage 2 (55be0000...), the evaluation GPU is the
#                          seed's, 4,000 MiB of GPU memory and 8 GB RAM are free (waits up to AO_WAIT_S, 3600 s)
#   e2b_<n>_vs4_eval       the part_vs4_s<seed>.npz: one label, nine sizes, 100 episodes (about 2 minutes)
#   e2c_<n>_vs4_check      check_eval.py, check_complete_l.py and vs4_check_lr.py (VS4)
#   e2d_<n>_merge          ckpt_tools.py merge (unchanged) of the training states into train_runs/outputs/<merged model>/checkpoints/model_<epoch>.pth. New folders: no existing checkpoint is touched. CPU, minutes.
#   e2e_<n>_merge_check    merge_check_l.py --merged_tag mid4S: trained tensors equal the training state bit by bit, frozen tensors equal the base model, epoch, names (the PC5 check)
#   e2f_<n>_eval           the part: the labels of the seed, nine sizes of cloth_sim, 100 episodes, --no_ahead5, the unchanged cloth_size_eval2.py through run_ms_eval_v1.sh (about 14 minutes for 7 labels)
#   e2g_<n>_checks         check_eval.py (the keys of Appendix A.2) and check_complete_l.py (labels, nine sizes, 100 episodes, the same episode names as Stage 0, GPU name, checkpoint table, rc)
# Output: runs/lab/cloth_mid4_lr/leval/eval/part_mid4S_s<seed>.npz and part_vs4_s<seed>.npz (+ .rc, .log), leval/check/*.json, values/vs4_s<seed>.json, markers leval/EVAL_DONE_mid4S_s<seed> ("<rc> <UTC>"), leval/jobs_done.txt,
# NOTIFY_LAB_VS4_s<seed>. Every step is logged with its rc; steps_gpu<N>.txt lists "<step> <rc> <seconds>"; the marker LEVAL_DONE_gpu<N> (or LEVAL_FAILED_gpu<N>) is rewritten by every start: with one job per start read EVAL_DONE_<n>.
# usage (GPU 0 for seeds 0 and 3, GPU 1 for seeds 1 and 2; the GPU is derived from the seed):
#   tmux new -d -s lr-eval-s0 "env -i HOME=$HOME PATH=/usr/local/bin:/usr/bin:/bin LANG=C.UTF-8 ML_EVAL_JOBS=mid4:0 bash results/lab/cloth_mid4_lr/run_eval_lr.sh 2>&1 | tee -a runs/lab/cloth_mid4_lr/leval_gpu0.log"
#   Environment variables as in run_eval_g.sh: MS_MODE (direct or queue), MS_GPU, MS_DEVICE, MS_MAX_EPS (a smoke run: the first N episodes), MS_SIZES; MS_OUT (default runs/lab/cloth_mid4_lr), MS_RESULTS (default results/lab/cloth_mid4_lr).
#   MS_TRAIN_OUT: the folder of the training states (default $MS_OUT/train/out). ML_LABEL_TAG (a smoke run only: mid4S is the design), ML_EVAL_EPOCHS, ML_SKIP_TRAIN_CHECK=1 (a test), ML_ALLOW_OTHER_GPU=1 (a test), ML_OLD_DIR (the 30-epoch test's runs folder), MS_DRY=1 prints the commands and ends.
STAGE=leval
export MS_OUT=${MS_OUT:-${DINO_WORK:?set DINO_WORK}/runs/lab/cloth_mid4_lr}
export MS_RESULTS=${MS_RESULTS:-${DINO_WORK:?set DINO_WORK}/results/lab/cloth_mid4_lr}
. ${DINO_WORK:?set DINO_WORK}/results/lab/cloth_multisize/ms_chain_lib.sh
RESL=$ROOT/results/lab/cloth_mid4_lr
RESO=$ROOT/results/lab/cloth_mid4_longer
OLD=${ML_OLD_DIR:-$ROOT/runs/lab/cloth_mid4_longer}
DEV=${MS_DEVICE:-cuda}; MAXEPS=${MS_MAX_EPS:-0}; SIZES=${MS_SIZES:-a026,a040,a060,a080,ind,a125,a160,a200,a248}
BASE=train_cloth_sim_h1f5
. ${DINO_WORK:?set DINO_WORK}/results/lab/cloth_action_ood/wait_resources.sh
JOBS=${ML_EVAL_JOBS:-"mid4:0"}
tag_of() { echo "${1%%:*}"; }
seed_of() { echo "${1##*:}"; }
gpu_of_seed() { case $1 in 0|3) echo 0 ;; 1|2) echo 1 ;; *) echo none ;; esac; }          # the evaluation GPU of the constant run of the seed (design 5)
first_job=${JOBS%% *}
export MS_GPU=${MS_GPU:-$(gpu_of_seed $(seed_of $first_job))}
G=${MS_GPU%%,*}; SFX="_gpu$G"
TRAIN=$MS_OUT/train; TRAIN_OUT=${MS_TRAIN_OUT:-$TRAIN/out}
WRAP=$RES/run_ms_eval_v1.sh
LABEL_TAG=${ML_LABEL_TAG:-mid4S}                                 # the label and merged-model tag of the lowered runs (design 11 CS3: mid4S); another one only for a smoke run
name_of() { echo "${LABEL_TAG}_s$(seed_of $1)"; }               # mid4:0 -> mid4S_s0 (labels, the merged model, the part)
run_of() { echo "mid4_s$(seed_of $1)"; }                        # the training run: mid4_s0
merged_of() { echo "${BASE}_${LABEL_TAG}_s$(seed_of $1)"; }     # train_cloth_sim_h1f5_mid4S_s0
old_merged_of() { echo "${BASE}_mid4L_s$(seed_of $1)"; }        # the merged checkpoints of the constant run (made by the evaluation chain of the 30-epoch test)
state_of() { echo "$TRAIN_OUT/${BASE}_mid4_s$(seed_of $1)_ep$2.pt"; }
vs4_label() { echo "mid4L_s$(seed_of $1)_e30"; }
epochs_of() {  # <job> -> the epochs to evaluate: 20, 25-30; with 10-15 too when VS1 did not pass for the seed (design 9.1)
  if [ -n "${ML_EVAL_EPOCHS:-}" ]; then echo $ML_EVAL_EPOCHS; return; fi
  local f=$TRAIN/check/lr_$(run_of $1).json
  if [ -f $f ] && $LABPY -c "import json, sys; sys.exit(0 if json.load(open('$f'))['vs1']['pass'] is False else 1)" 2>/dev/null; then echo 10,11,12,13,14,15,20,25,26,27,28,29,30; else echo 20,25,26,27,28,29,30; fi
}
labels_of() { local e out=""; for e in ${1//,/ }; do out="$out,$(name_of $2)_e$e"; done; echo "${out#,}"; }   # <epochs> <job> -> mid4S_s0_e20,...
models_of() {  # <job> -> label=model:epoch,...
  local out="" e; for e in $(epochs_of $1 | tr ',' ' '); do out="$out,$(name_of $1)_e$e=$(merged_of $1):$e"; done; echo "${out#,}"
}
gpu_expect() { nvidia-smi --query-gpu=name --format=csv,noheader -i $G 2>/dev/null | head -n1 | sed 's/^NVIDIA GeForce //'; }
eargs=(); [ "$MAXEPS" != 0 ] && eargs+=(--max_eps $MAXEPS)
if [ "${MS_DRY:-0}" = 1 ]; then
  echo "MS_DRY=1, nothing is started. Jobs: $JOBS (evaluation GPU $G, expected GPU name '$(gpu_expect)', MS_MODE=${MS_MODE:-direct}; steps steps$SFX.txt)"
  for j in $JOBS; do
    echo "== $j: gpu of the seed $(gpu_of_seed $(seed_of $j)); VS4: bash $WRAP $MS_OUT/leval/eval/part_vs4_s$(seed_of $j).npz \"$(vs4_label $j)=$(old_merged_of $j):30\" --sizes $SIZES --no_ahead5 ${eargs[*]} --device $DEV"
    echo "   merge: ckpt_tools.py merge $DINO_TRAIN $BASE $(state_of $j '<epoch>') $(merged_of $j)  for epochs $(epochs_of $j)"
    echo "   evaluation: bash $WRAP $MS_OUT/leval/eval/part_$(name_of $j).npz \"$(models_of $j)\" --sizes $SIZES --no_ahead5 ${eargs[*]} --device $DEV"
  done
  exit 0
fi
STAGE_DIR=$MS_OUT/$STAGE; DIR=$STAGE_DIR; mkdir -p $DIR/eval $DIR/check $MS_RESULTS/values   # the files of this GPU's chain carry the suffix _gpu<N>
STEPS=$DIR/steps$SFX.txt; MARK_DONE=$DIR/${STAGE^^}_DONE$SFX; MARK_FAILED=$DIR/${STAGE^^}_FAILED$SFX
rm -f $MARK_DONE $MARK_FAILED; : > $STEPS
say "$STAGE chain start on GPU $G: out $MS_OUT, results $MS_RESULTS, mode ${MS_MODE:-direct}, device ${MS_DEVICE:-cuda}, max_eps ${MS_MAX_EPS:-all}, user $(whoami), host $(hostname)"
say "code: work tree thread0 $(git -C $ROOT/thread0 rev-parse --short HEAD), lab $(git -C $ROOT/results/lab rev-parse --short HEAD); cloth_size_eval2.py sha256 $(sha256sum $ROOT/thread0/repro/eval/cloth_size_eval2.py | cut -c1-16)...; this chain sha256 $(sha256sum $0 | cut -c1-16)..."
cd $ROOT/thread0 && . repro/env.sh > /dev/null; cd $ROOT
EVAL=$DIR/eval; CHK=$DIR/check; EXPECT_GPU=${ML_EXPECT_GPU-$(gpu_expect)}   # ML_EXPECT_GPU="" skips the GPU-name check (a CPU smoke run)

preconditions() {  # preconditions <job>
  local j=$1 ok=0 e s name run; name=$(name_of $j); run=$(run_of $j); s=$(seed_of $j)
  [ "$(tag_of $j)" = mid4 ] && [ "$(gpu_of_seed $s)" != none ] || { say "job $j: not one of mid4:0..3"; return 1; }
  if [ "$(gpu_of_seed $s)" != "$G" ] && [ "${ML_ALLOW_OTHER_GPU:-0}" != 1 ]; then
    say "job $j: the constant run of seed $s was evaluated on GPU $(gpu_of_seed $s) (design 5); MS_GPU is $G: the evaluation of the two arms must be on the same GPU. ML_ALLOW_OTHER_GPU=1 is for a test only"; return 1
  fi
  wait_resources "$G" 4000 8 || ok=1
  say "the evaluation GPU is ${G} ($EXPECT_GPU)"
  [ -f $DINO_TRAIN/outputs/$BASE/checkpoints/model_latest.pth ] || { say "missing the base model checkpoint"; ok=1; }
  sha256sum $ROOT/thread0/repro/eval/cloth_size_eval2.py | grep -q '^55be0000' || { say "cloth_size_eval2.py is not the file of Stage 2 (55be0000...)"; ok=1; }
  [ -f $WRAP ] || { say "missing $WRAP"; ok=1; }
  [ -f $DINO_TRAIN/outputs/$(old_merged_of $j)/checkpoints/model_30.pth ] || { say "missing the constant run's merged checkpoint $DINO_TRAIN/outputs/$(old_merged_of $j)/checkpoints/model_30.pth (VS4 evaluates it again)"; ok=1; }
  if [ "${ML_SKIP_TRAIN_CHECK:-0}" != 1 ]; then
    [ "$(cut -d' ' -f1 $TRAIN/DRIVER_DONE_$run 2>/dev/null)" = 0 ] || { say "run $run: $TRAIN/DRIVER_DONE_$run has no rc 0"; ok=1; }
    $LABPY -c "import json, sys; sys.exit(0 if json.load(open('$TRAIN/check/run_$run.json')).get('pass') is True else 1)" 2>/dev/null || { say "run $run: $TRAIN/check/run_$run.json is missing or does not say pass"; ok=1; }
    $LABPY -c "import json, sys; sys.exit(0 if json.load(open('$TRAIN/check/lr_$run.json'))['vs2']['pass'] is True else 1)" 2>/dev/null || { say "run $run: $TRAIN/check/lr_$run.json is missing or VS2 did not pass"; ok=1; }
  fi
  for e in $(epochs_of $j | tr ',' ' '); do [ -f $(state_of $j $e) ] || { say "missing the training state of $run epoch $e: $(state_of $j $e)"; ok=1; }; done
  say "evaluation epochs of $name: $(epochs_of $j)"
  return $ok
}
vs4_eval() {  # the constant run's epoch-30 checkpoint evaluated again on the evaluation GPU
  local s; s=$(seed_of $1)
  queue_job lr_vs4_s$s $EVAL/part_vs4_s$s.rc bash $WRAP $EVAL/part_vs4_s$s.npz "$(vs4_label $1)=$(old_merged_of $1):30" --sizes $SIZES --no_ahead5 "${eargs[@]}" --device $DEV
}
vs4_check() {  # VS4: a part that does not pass is a finding for Lab, not a failed chain
  local s p extra=(); s=$(seed_of $1); p=$EVAL/part_vs4_s$s
  [ "$(cat $p.rc 2>/dev/null)" = 0 ] || { say "part vs4_s$s has no rc 0"; return 1; }
  $LABPY $RES/check_eval.py new $p.npz --out $CHK/new_keys_vs4_s$s.json || return 1
  [ "$MAXEPS" != 0 ] && extra+=(--max_eps $MAXEPS)
  $LABPY $RESO/check_complete_l.py $p.npz --job $1 --rc $p.rc --expect_gpu "$EXPECT_GPU" --sizes $SIZES --labels $(vs4_label $1) --out $CHK/complete_vs4_s$s.json "${extra[@]}" || return 1
  python $RESL/vs4_check_lr.py --seed $s --part $p.npz --stored_part $OLD/leval/eval/part_mid4_s$s.npz --out $MS_RESULTS/values/vs4_s$s.json > $CHK/vs4_s$s.log 2>&1; local rc=$?
  tail -n 2 $CHK/vs4_s$s.log | cut -c1-400
  if [ $rc != 0 ]; then
    echo "VS4 did not pass for seed $s on GPU $G (rc $rc), $(date -u +%FT%TZ): the evaluation of the constant run's epoch 30 is not the stored one; evaluate the checkpoints of both arms again on one GPU and tell Lab; see $MS_RESULTS/values/vs4_s$s.json" > $DIR/NOTIFY_LAB_VS4_s$s
    say "NOTIFY LAB: VS4 did not pass for seed $s ($MS_RESULTS/values/vs4_s$s.json)"
  else
    rm -f $DIR/NOTIFY_LAB_VS4_s$s
    say "VS4 of seed $s passed ($MS_RESULTS/values/vs4_s$s.json)"
  fi
  return 0
}
merges() {  # merges <job>
  local j=$1 e; cd $ROOT/thread0 || return 1
  for e in $(epochs_of $j | tr ',' ' '); do
    python repro/colab/ckpt_tools.py merge $DINO_TRAIN $BASE $(state_of $j $e) $(merged_of $j) 2>&1 | grep "^wrote" || return 1
  done
}
merge_check() { cd $ROOT/thread0 && python $RESO/merge_check_l.py --run $1 --epochs $(epochs_of $1) --ckpt_base $DINO_TRAIN --train_out $TRAIN_OUT --merged_tag $LABEL_TAG --out $CHK/merge_check_$(name_of $1).json; }
eval_part() { local n s; n=$(name_of $1); s=$(seed_of $1); queue_job lr_eval_s$s $EVAL/part_$n.rc bash $WRAP $EVAL/part_$n.npz "$(models_of $1)" --sizes $SIZES --no_ahead5 "${eargs[@]}" --device $DEV; }
checks() {  # checks <job>
  local n; n=$(name_of $1)
  [ "$(cat $EVAL/part_$n.rc 2>/dev/null)" = 0 ] || { say "part $n has no rc 0"; return 1; }
  $LABPY $RES/check_eval.py new $EVAL/part_$n.npz --out $CHK/new_keys_$n.json || return 1
  local extra=(); [ "$MAXEPS" != 0 ] && extra+=(--max_eps $MAXEPS)
  $LABPY $RESO/check_complete_l.py $EVAL/part_$n.npz --job $1 --rc $EVAL/part_$n.rc --expect_gpu "$EXPECT_GPU" --sizes $SIZES --labels $(labels_of $(epochs_of $1) $1) --out $CHK/complete_$n.json "${extra[@]}"
}
job_done() { echo "$1 $(date -u +%FT%TZ)" >> $DIR/jobs_done.txt; }

for j in $JOBS; do
  n=$(name_of $j)
  step e2a_${n}_preconditions preconditions $j
  step e2b_${n}_vs4_eval vs4_eval $j
  step e2c_${n}_vs4_check vs4_check $j
  step e2d_${n}_merge merges $j
  step e2e_${n}_merge_check merge_check $j
  step e2f_${n}_eval eval_part $j
  step e2g_${n}_checks checks $j
  echo "0 $(date -u +%FT%TZ)" > $DIR/EVAL_DONE_$n
  job_done $n
done
chain_done
