#!/bin/bash
# Training chain of the runs with the learning rate lowered in the second half, ONE run per process (design 20261119_cloth_mid4_lr_schedule, sections 5, 9.1, 10 and 11, requests CS1 and CS2; Coder 2026-11-19).
# A new file: run_train.sh of the 30-epoch test (results/lab/cloth_mid4_longer, sha256 8fa0eaa6...), predictor_multi.py and the helper scripts watch_train_l.py, check_split_l.py and verify_run_l.py are not changed
# (the helper scripts are used as they are, from results/lab/cloth_mid4_longer). This chain is run_train.sh with these differences only:
#   - the trainer is repro/colab/predictor_multi_lr.py (predictor_multi.py plus --lr_drop_epoch and --lr_drop_factor, results/lab/cloth_mid4_lr/predictor_multi_lr.py.diff) and the command ends with
#     --lr_drop_epoch 16 --lr_drop_factor 0.1; the output folder is runs/lab/cloth_mid4_lr/train/ (out/, split/, check/). Every other word of the command is run_train.sh's (check_lr_command.py compares them word by word).
#   - only the mid4 runs 0-3 (no all9). Default runs: ML_RUNS="mid4:0 mid4:3" (design 10: seed 0, then seed 3, one after the other on GPU 1; seeds 1 and 2 are run_train_lr_pair.sh).
#   - 1a is VS3 (values/vs3.json from vs3_check_lr.py: pass, on the trainer that runs now) instead of VL2. 1b also needs the checkpoints of the 30-epoch run for VS1. 1c also needs the training list to equal the list of the 30-epoch run byte for byte.
#   - a live VS2 check next to the VL1 watcher (watch_lr_l.py: every epoch record has the learning rates of the design; the first one that has not stops the training) and, after the training, 1e: check_lr_run.py (VS1: the
#     training states of the epochs 5, 10, 14, 15 equal those of the same run of the 30-epoch test in every tensor; VS2: the learning rates of all 30 epochs and steps_total 123,750). The result is check/lr_<run>.json.
# One local GPU (GPU 1, RTX 3090, as the constant run of seeds 0 and 3), the runs ONE AFTER THE OTHER, one process per run (each encodes the data, about 6.5 minutes), tokens split cuda:0 and RAM (RAM 26 GB).
# The training command (as run_train.sh, after python <trainer> <slim> <data root> <out>):
#   --seeds S --devices cuda:0 --token_devices cuda:0,cpu --tf32 --amp --workers 8 --epochs 5,10,11,...,30 --ref_epoch_steps 4125 --val_every 5 --bench 200 --held_out_max 0 --val_splits <nine test splits> --val_max 20
#   --tag mid4 --extra_split a060_train,a080_train,a125_train,a160_train --extra_train all:mod40=0.1.....18 --base_train none   (950 episodes of each of four sizes: 3,800)   --lr_drop_epoch 16 --lr_drop_factor 0.1
# Steps:
#   1a_vs3           VS3 has run and passed on the trainer that runs now (values/vs3.json "pass": true, the sha256 of predictor_multi_lr.py in it is the file's). A failure ends the chain before the GPU is touched
#                    (design: "학습을 시작하지 않고 Lab 에게 알린다"). ML_SKIP_VS3=1 skips it (a test).
#   1b_preconditions GPU MS_GPU (default 1) has MS_GPU_NEED_MB free (default 21000 MiB), RAM available >= MS_RAM_GB (default 26), the inputs exist, every run is mid4:0..3, the checkpoints of the 30-epoch run at the VS1
#                    epochs exist, and no output of a run exists yet (predictor_multi_lr.py appends to its log: a second start would mix two runs). ML_MOVE_OLD=1 moves the files of such a run to train/old_<UTC>/ and goes on. GPU 0 is not read.
#   1b2_lr_base      train/lr_base.json: predictor_lr and action_encoder_lr of the slim file's config (the base of VS2).
#   1c_split_mid4    predictor_multi_lr.py --list_only into train/split/mid4/ and check_split_l.py (the episode lists made again from the dataset files; counts against the design: 3,800), and the list equals the list of the 30-epoch
#                    run (runs/lab/cloth_mid4_longer/train/split/mid4/train_cloth_sim_h1f5_mid4_split.json) byte for byte. ML_SKIP_SPLIT_CHECK=1 skips both checks (a smoke run).
#   1d_train_<run>   the training of one run on GPU MS_GPU with the watcher watch_train_l.py (VL1, speed) and watch_lr_l.py (VS2), then verify_run_l.py (22 weights files with sha256, the log, the split list equal to the listed one).
#   1e_lr_check_<run> check_lr_run.py: VS1 and VS2 at the end (see above). VS1 failing writes NOTIFY_LAB_VS1_<run> and the chain goes on (design 9.1); VS2 failing writes NOTIFY_LAB_VS2_<run> and ends the chain.
# Watcher rules (watch_train_l.py): STOP when the epoch-0 validation loss differs from the original run of the seed by more than 1e-4 relative (VL1: seed 0 2.979112507906827, seed 1 2.964103942524303, seed 2 2.9582587465806442,
# seed 3 2.9645595297379925: the validation set and the initial weights are the same as the 30-epoch run's) and NOTIFY_LAB_VL1_<run> is written; STOP when the epoch speed is below 8 step/s after 10 minutes.
# watch_lr_l.py: STOP at the first epoch record whose lr_predictor or lr_action_encoder is not the config value (epochs 1-15) or 0.1 times it (epochs 16-30); STOPPED_BY_WATCHER_VS2_<run> (json) is written.
# Markers in runs/lab/cloth_mid4_lr/train/: DRIVER_DONE_<run> ("<rc> <UTC>"), DRIVER_DONE after the last run of this start or a failed one, TRAIN_DONE when every step had rc 0 and TRAIN_FAILED (name, rc, time) otherwise;
# STOPPED_BY_WATCHER_<run> (VL1 or speed, json), STOPPED_BY_WATCHER_VS2_<run> (json), NOTIFY_LAB_VL1_<run>, NOTIFY_LAB_VS1_<run>, NOTIFY_LAB_VS2_<run>. Every start of this script rewrites steps.txt, TRAIN_DONE and TRAIN_FAILED:
# with one job per run read the DRIVER_DONE_<run> files and check/lr_<run>.json.
# Output: train/out/ (train_<run>.log, <model>_mid4_s<seed>.jsonl with lr_predictor and lr_action_encoder per epoch, _ep5.pt, _ep10.pt ... _ep30.pt, _best.pt, <model>_mid4_split.json), train/split/, train/check/ (run_<run>.json:
# verify_run_l.py; lr_<run>.json: VS1 and VS2), train/lr_base.json, train/vl_checks_<run>.json, train/place_<run>.json (where and with what software the run trained: GPU, token GPU, torch, precision), train/lr_watch_<run>.json, watch_train_<run>.log, watch_lr_<run>.log, steps.txt.
# Other settings: MS_DRY=1 prints the commands and ends without a marker; MS_FORCE=1 logs the resources and goes on; ML_EPOCHS (5,10,...,30); ML_TRAIN_SCRIPT (a test replaces the trainer); ML_REF_DIR (the 30-epoch training folder);
# ML_EXTRA_ARGS (appended to the command: a smoke run); ML_LR_DROP_EPOCH and ML_LR_DROP_FACTOR (a smoke run only: 16 and 0.1 are the design); ML_STEPS_PER_EPOCH (4125, for verify_run_l.py and check_lr_run.py); ML_VL1_TOL (1e-4);
# ML_VL1_ACTION (stop; note = write NOTIFY_LAB_VL1 and go on); MS_WATCH_POLL (30 s), MS_WATCH_AFTER_MIN (10); MS_OUT (runs/lab/cloth_mid4_lr), MS_RESULTS (results/lab/cloth_mid4_lr).
#
# usage (GPU 1 must be free: no queue job on it, e.g. results/lab/gpuq/q/RESERVE_GPU1 while it runs; tell Hardware about the RAM, the training holds about 26 GB):
#   tmux new -d -s lr-train "env -i HOME=$HOME PATH=/usr/local/bin:/usr/bin:/bin LANG=C.UTF-8 ML_RUNS=mid4:0 bash results/lab/cloth_mid4_lr/run_train_lr.sh 2>&1 | tee -a runs/lab/cloth_mid4_lr/train.log"
STAGE=train
export MS_OUT=${MS_OUT:-${DINO_WORK:?set DINO_WORK}/runs/lab/cloth_mid4_lr}
export MS_RESULTS=${MS_RESULTS:-${DINO_WORK:?set DINO_WORK}/results/lab/cloth_mid4_lr}
. ${DINO_WORK:?set DINO_WORK}/results/lab/cloth_multisize/ms_chain_lib.sh
RESL=$ROOT/results/lab/cloth_mid4_lr
RESO=$ROOT/results/lab/cloth_mid4_longer
REF=${ML_REF_DIR:-$ROOT/runs/lab/cloth_mid4_longer/train}
cd $ROOT/thread0 && . repro/env.sh > /dev/null; cd $ROOT
SLIM=$ROOT/runs/cloth_size/slim/cloth_sim_slim.pt
TRAIN=$MS_OUT/train; OUT=$TRAIN/out; CHK=$TRAIN/check; mkdir -p $OUT $CHK $TRAIN/split
BASE=train_cloth_sim_h1f5
GPU=${MS_GPU:-1}
RUNS=${ML_RUNS:-"mid4:0 mid4:3"}
EPOCHS=${ML_EPOCHS:-5,$(seq -s, 10 30)}
TRAIN_SCRIPT=${ML_TRAIN_SCRIPT:-repro/colab/predictor_multi_lr.py}
TRAIN_ABS=$(cd $ROOT/thread0 && readlink -f $TRAIN_SCRIPT)   # the trainer's path as a file (TRAIN_SCRIPT is relative to thread0)
. $RESL/lr_chain_lib.sh
VAL="--held_out_max 0 --val_splits a026_test,a040_test,a060_test,a080_test,ind_test,a125_test,a160_test,a200_test,a248_test --val_max 20"
COMMON="--devices cuda:0 --token_devices cuda:0,cpu --tf32 --amp --workers 8 --epochs $EPOCHS --ref_epoch_steps 4125 --val_every 5 --bench 200 $VAL"
rule() { echo "mod$1=$(seq -s. 0 $(($2 - 1)))"; }       # rule 40 19 -> mod40=0.1.2.....18
tag_of() { echo "${1%%:*}"; }
seed_of() { echo "${1##*:}"; }
name_of() { echo "$(tag_of $1)_s$(seed_of $1)"; }       # mid4:0 -> mid4_s0
model_of() { echo "${BASE}_$(name_of $1)"; }            # train_cloth_sim_h1f5_mid4_s0 (the names predictor_multi_lr.py gives its files)
data_args() {  # <tag> -> the data arguments of that tag (this chain trains the mid4 runs only)
  case $1 in
    mid4) echo "--tag mid4 --extra_split a060_train,a080_train,a125_train,a160_train --extra_train all:$(rule 40 19) --base_train none" ;;
    *) echo "unknown tag $1" >&2; return 1 ;;
  esac
}
cmd_of() { echo "python $TRAIN_SCRIPT $SLIM $DATASET_DIR $OUT --seeds $(seed_of $1) $COMMON $(data_args $(tag_of $1)) --lr_drop_epoch $LR_DROP_EPOCH --lr_drop_factor $LR_DROP_FACTOR ${ML_EXTRA_ARGS:-}" | sed 's/ *$//'; }
vl1_ref() {  # the epoch-0 val_z_visual_loss of the original run of the seed (the 30-epoch test's VL1)
  case $(seed_of $1) in 0) echo 2.979112507906827 ;; 1) echo 2.964103942524303 ;; 2) echo 2.9582587465806442 ;; 3) echo 2.9645595297379925 ;; esac
}
vl1_ref_log() {  # the log of that original run (the mid4 run of the seed in test B or Stage 2)
  case $(seed_of $1) in
    0|3) echo $ROOT/runs/lab/cloth_mid4_seeds03/train/out/${BASE}_mid4_s$(seed_of $1).jsonl ;;
    *) echo $ROOT/runs/lab/cloth_multisize/train/mid4_s12/out/${BASE}_mid4_s$(seed_of $1).jsonl ;;
  esac
}
watch_args_of() {
  echo "--log $OUT/$(model_of $1).jsonl --run $(name_of $1) --vl1 $(vl1_ref $1) --vl1_tol ${ML_VL1_TOL:-1e-4} --vl1_action ${ML_VL1_ACTION:-stop} --vl1_ref_jsonl $(vl1_ref_log $1)" \
       "--poll_s ${MS_WATCH_POLL:-30} --after_min ${MS_WATCH_AFTER_MIN:-10} --notify_dir $TRAIN --summary_file $TRAIN/vl_checks_$(name_of $1).json"
}
tags_of_runs() { local r t seen=" "; for r in $RUNS; do t=$(tag_of $r); case $seen in *" $t "*) ;; *) seen="$seen$t "; echo $t ;; esac; done; }
first_seed_of_tag() { local r; for r in $RUNS; do [ "$(tag_of $r)" = "$1" ] && { seed_of $r; return; }; done; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID

if [ "${MS_DRY:-0}" = 1 ]; then
  echo "MS_DRY=1, nothing is started. The steps: 1a_vs3, 1b_preconditions, 1b2_lr_base, 1c_split_<tag> ($(tags_of_runs | tr '\n' ' ')), then per run one training, the finished-state check and 1e_lr_check, the runs one after the other (CUDA_VISIBLE_DEVICES=$GPU CUDA_DEVICE_ORDER=PCI_BUS_ID):"
  for r in $RUNS; do
    echo "cd $ROOT/thread0 && $(cmd_of $r)   # watch_train_l.py $(watch_args_of $r) --pid <pid> --stop_file $TRAIN/STOPPED_BY_WATCHER_$(name_of $r)"
    echo "   # watch_lr_l.py $(lr_watch_args_of $r) --pid <pid> --stop_file $TRAIN/STOPPED_BY_WATCHER_VS2_$(name_of $r)"
  done
  for t in $(tags_of_runs); do echo "split list: cd $ROOT/thread0 && python $TRAIN_SCRIPT $SLIM $DATASET_DIR $TRAIN/split/$t --seeds $(first_seed_of_tag $t) $COMMON $(data_args $t) --lr_drop_epoch $LR_DROP_EPOCH --lr_drop_factor $LR_DROP_FACTOR --list_only"; done
  exit 0
fi
chain_init
say "trainer $TRAIN_SCRIPT sha256 $(sha256sum $TRAIN_ABS | cut -c1-64); predictor_multi.py sha256 $(sha256sum $ROOT/thread0/repro/colab/predictor_multi.py | cut -c1-64); this chain sha256 $(sha256sum $0 | cut -c1-16)...; lr drop epoch $LR_DROP_EPOCH factor $LR_DROP_FACTOR"

preconditions() {
  local ok=0 hard=0 free name r t s  # ok: the resources (MS_FORCE=1 goes on); hard: missing inputs, an unknown run, outputs of an earlier start (MS_FORCE=1 does not change these)
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $GPU 2>/dev/null | head -n1)
  name=$(nvidia-smi --query-gpu=name --format=csv,noheader -i $GPU 2>/dev/null | head -n1)
  say "GPU $GPU (${name:-unknown}) memory free ${free:-unknown} MiB, needs ${MS_GPU_NEED_MB:-21000}; GPU 0 is not used"
  [ -n "$free" ] && [ "$free" -ge ${MS_GPU_NEED_MB:-21000} ] || ok=1
  local avail; avail=$(free -g | awk '/^Mem:/ {print $7}')
  say "RAM available ${avail} GB, needs ${MS_RAM_GB:-26}"
  [ "$avail" -ge ${MS_RAM_GB:-26} ] || ok=1
  [ -f $SLIM ] || { say "missing $SLIM"; hard=1; }
  [ -d $DATASET_DIR/cloth_sim ] || { say "missing $DATASET_DIR/cloth_sim"; hard=1; }
  [ -f $TRAIN_ABS ] || { say "missing the trainer $TRAIN_ABS"; hard=1; }
  for r in $RUNS; do
    t=$(tag_of $r); s=$(seed_of $r)
    case "$t:$s" in mid4:[0-3]) ;; *) say "run $r: not one of mid4:0..3 (VL1 has no reference for another one; this test has no all9 run)"; hard=1; continue ;; esac
    ref_checkpoints_exist $r || hard=1
    if ls $OUT/$(model_of $r)[._]* > /dev/null 2>&1 || ls $OUT/train_$(name_of $r).log > /dev/null 2>&1; then
      if [ "${ML_MOVE_OLD:-0}" = 1 ]; then
        local old=$TRAIN/old_$(date -u +%Y%m%dT%H%M%SZ); mkdir -p $old
        mv $OUT/$(model_of $r)[._]* $OUT/train_$(name_of $r).log $old/ 2>/dev/null
        mv $TRAIN/DRIVER_DONE_$(name_of $r) $TRAIN/STOPPED_BY_WATCHER_$(name_of $r) $TRAIN/STOPPED_BY_WATCHER_VS2_$(name_of $r) $TRAIN/NOTIFY_LAB_VL1_$(name_of $r) $TRAIN/NOTIFY_LAB_VS1_$(name_of $r) $TRAIN/NOTIFY_LAB_VS2_$(name_of $r) \
           $TRAIN/vl_checks_$(name_of $r).json $TRAIN/place_$(name_of $r).json $TRAIN/lr_watch_$(name_of $r).json $TRAIN/watch_train_$(name_of $r).log $TRAIN/watch_lr_$(name_of $r).log $CHK/run_$(name_of $r).json $CHK/lr_$(name_of $r).json $old/ 2>/dev/null
        say "run $r: the files of an earlier start are moved to $old (ML_MOVE_OLD=1)"
      else
        say "run $r: outputs exist in $OUT ($(model_of $r)...): predictor_multi_lr.py appends to its log; move them (ML_MOVE_OLD=1 does it) and start again"
        hard=1
      fi
    fi
    say "run $r command: $(cmd_of $r)"; say "run $r watcher: $(watch_args_of $r)"; say "run $r lr watcher: $(lr_watch_args_of $r)"
  done
  [ $hard = 0 ] || return 1
  [ "${MS_FORCE:-0}" = 1 ] && return 0
  return $ok
}

split_check() {  # split_check <tag>: the list of the run's training episodes, written by --list_only (no GPU), checked against the dataset files and against the list of the 30-epoch run
  local tag=$1 d=$TRAIN/split/$1 seed ref=$REF/split/$1/${BASE}_$1_split.json
  seed=$(first_seed_of_tag $tag); mkdir -p $d
  cd $ROOT/thread0 || return 1
  env CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 python $TRAIN_SCRIPT $SLIM $DATASET_DIR $d --seeds $seed $COMMON $(data_args $tag) --lr_drop_epoch $LR_DROP_EPOCH --lr_drop_factor $LR_DROP_FACTOR ${ML_EXTRA_ARGS:-} --list_only > $d/list_only.log 2>&1 || { tail -n 5 $d/list_only.log | cut -c1-250; return 1; }
  grep -E "^(base split|extra split|list only)" $d/list_only.log | cut -c1-220
  if [ "${ML_SKIP_SPLIT_CHECK:-0}" = 1 ]; then say "split check skipped (ML_SKIP_SPLIT_CHECK=1, a smoke run)"; return 0; fi
  env CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 python $RESO/check_split_l.py $d/${BASE}_${tag}_split.json --tag $tag --out $CHK/split_$tag.json | tail -n 3
  local rc=${PIPESTATUS[0]}
  [ "$rc" = 0 ] || return $rc
  $LABPY -c "import json; d=json.load(open('$CHK/split_$tag.json')); print('NOTE design counts met:', d['design_counts_met'], '| total', d['total']['in_lists'], 'design', d['total']['design'])"
  [ -f $ref ] || { say "missing the list of the 30-epoch run: $ref"; return 1; }
  cmp -s $d/${BASE}_${tag}_split.json $ref || { say "the training list differs from the list of the 30-epoch run ($ref): not started; tell Lab"; return 1; }
  say "the training list equals the list of the 30-epoch run ($ref, sha256 $(sha256sum $ref | cut -c1-12)...)"
  return 0
}

train_one() {  # train_one <tag>:<seed>: one process on GPU $GPU and its two watchers; the marker DRIVER_DONE_<run>; then the finished-state check
  local run=$1 name model
  name=$(name_of $run); model=$(model_of $run)
  cd $ROOT/thread0 || return 1
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  rm -f $TRAIN/STOPPED_BY_WATCHER_$name $TRAIN/STOPPED_BY_WATCHER_VS2_$name $TRAIN/NOTIFY_LAB_VL1_$name
  place_json $name cuda:0 $GPU $GPU "$(cmd_of $run)" $TRAIN/place_$name.json
  env CUDA_VISIBLE_DEVICES=$GPU CUDA_DEVICE_ORDER=PCI_BUS_ID $(cmd_of $run) > $OUT/train_$name.log 2>&1 &
  local tp=$!
  $LABPY $RESO/watch_train_l.py --pid $tp $(watch_args_of $run) --stop_file $TRAIN/STOPPED_BY_WATCHER_$name > $TRAIN/watch_train_$name.log 2>&1 &
  local wp=$!
  $LABPY $RESL/watch_lr_l.py --pid $tp $(lr_watch_args_of $run) --stop_file $TRAIN/STOPPED_BY_WATCHER_VS2_$name > $TRAIN/watch_lr_$name.log 2>&1 &
  local lp=$!
  wait $tp; local rc=$?
  wait $wp 2>/dev/null  # the watcher looks once more when the process has ended and writes vl_checks_<run>.json
  wait $lp 2>/dev/null
  echo "$rc $(date -u +%FT%TZ)" > $TRAIN/DRIVER_DONE_$name
  [ "$run" = "${RUNS##* }" ] || [ "$rc" != 0 ] && echo "$rc $(date -u +%FT%TZ)" > $TRAIN/DRIVER_DONE
  say "training of $name ended with rc $rc"
  [ -f $TRAIN/NOTIFY_LAB_VL1_$name ] && say "NOTIFY LAB: VL1, $(tr -d '\n' < $TRAIN/NOTIFY_LAB_VL1_$name | cut -c1-300)"
  [ -f $TRAIN/STOPPED_BY_WATCHER_VS2_$name ] && { say "NOTIFY LAB: VS2, stopped by the learning-rate watcher: $(tr -d '\n' < $TRAIN/STOPPED_BY_WATCHER_VS2_$name | cut -c1-400)"; return 3; }
  [ -f $TRAIN/STOPPED_BY_WATCHER_$name ] && { say "stopped by the watcher: $(tr -d '\n' < $TRAIN/STOPPED_BY_WATCHER_$name | cut -c1-300)"; return 3; }
  [ "$rc" = 0 ] || return $rc
  env PYTHONDONTWRITEBYTECODE=1 python $RESO/verify_run_l.py --out_dir $OUT --model $model --split_json ${BASE}_$(tag_of $run)_split.json --split_ref $TRAIN/split/$(tag_of $run)/${BASE}_$(tag_of $run)_split.json \
    --epochs $EPOCHS --steps_per_epoch ${ML_STEPS_PER_EPOCH:-4125} --out $CHK/run_$name.json | tail -n 2
  return ${PIPESTATUS[0]}
}

step 1a_vs3 vs3
step 1b_preconditions preconditions
step 1b2_lr_base lr_base
for t in $(tags_of_runs); do step 1c_split_$t split_check $t; done
for r in $RUNS; do
  step 1d_train_$(name_of $r) train_one $r
  step 1e_lr_check_$(name_of $r) lr_check $r
done
chain_done
