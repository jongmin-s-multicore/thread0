#!/bin/bash
# Training chain of the 30-epoch runs (design 20261118_cloth_mid4_longer, sections 5, 9.1 and 10; requests CL1 and CL1b, Coder 2026-11-18). A new file: run_train.sh of test B (results/lab/cloth_mid4_seeds03),
# watch_train_b.py and predictor_multi.py are not changed.
# One local GPU (GPU 1, RTX 3090: the four mid4 runs of Stage 1 and test B trained there), the runs ONE AFTER THE OTHER, one process per run (each encodes the data, about 6.5 minutes).
# The training command is the one of test B's run_train.sh with --epochs 5,10,11,...,30 (22 checkpoints) and, for all9, the data arguments of CL1b:
#   python repro/colab/predictor_multi.py <slim> <data root> <out> --seeds S --devices cuda:0 --token_devices cuda:0,cpu --tf32 --amp --workers 8 --epochs 5,10,11,...,30 --ref_epoch_steps 4125
#          --val_every 5 --bench 200 --held_out_max 0 --val_splits <nine test splits> --val_max 20 <data arguments>
#   mid4  --tag mid4 --extra_split a060_train,a080_train,a125_train,a160_train --extra_train all:mod40=0.1.....18 --base_train none         (950 episodes of each of four sizes: 3,800)
#   all9  --tag all9 --extra_split a026_train,...,a248_train (eight) --extra_train all:mod100=0.1.....20 --base_train mod100=0.1.....22     (420 episodes of each extra split; the base split ind_train with the
#         rule 0..22: 421 episodes. The rule 0..20 gave 387 (first version of this file, sha256 aa6a65a5): 33 of its 420 episodes are in the 200-episode validation set that never trains. Designer's
#         decision 2026-11-18 14:35:10 UTC, design 6 and CL1b: ind 421, the other eight 420, total 3,781)
# Runs: ML_RUNS, a list of <tag>:<seed> (default: the order of design section 10: "mid4:0 mid4:3 all9:1 all9:2 mid4:1 mid4:2"). Hardware's job table has one job per run: ML_RUNS=mid4:0 and so on.
# Steps:
#   1a_vl2           VL2 (vl2_milestone_check.py, CPU) has run and passed: values/vl2.json "pass": true. A failure ends the chain before the GPU is touched (design: "학습을 시작하지 않고 Lab 에게 알린다").
#                    ML_SKIP_VL2=1 skips it (a test).
#   1b_preconditions GPU MS_GPU (default 1) has MS_GPU_NEED_MB free (default 21000 MiB), RAM available >= MS_RAM_GB (default 26), the inputs exist, every run has a known tag and seed, and no output of a run
#                    exists yet (predictor_multi.py appends to its log: a second start would mix two runs). ML_MOVE_OLD=1 moves the files of such a run to train/old_<UTC>/ and goes on. GPU 0 is not read.
#   1c_split_<tag>   for every tag of the runs: predictor_multi.py --list_only into train/split/<tag>/ and check_split_l.py (the episode lists made again from the dataset files; counts against the design are
#                    reported: all9 gives ind_train 421 and 420 for each of the eight others, 3,781). A list that does not equal the expected one ends the chain.
#   1d_train_<tag>_s<seed>  the training of one run on GPU MS_GPU with its watcher watch_train_l.py, then verify_run_l.py (22 weights files with sha256, the log, the split list equal to the listed one).
# Watcher rules (watch_train_l.py): STOP when the epoch-0 validation loss (val_z_visual_loss) differs from the original run of the seed by more than 1e-4 relative (VL1: seed 0 2.979112507906827, seed 1
# 2.964103942524303, seed 2 2.9582587465806442, seed 3 2.9645595297379925; all9 seeds 1 and 2 use the values of the same seed: the validation set and the initial weights are the same) and NOTIFY_LAB_VL1_<run>
# is written; STOP when the epoch speed is below 8 step/s after 10 minutes (as test B). The summary train/vl_checks_<run>.json holds the epoch-0 loss, the relative difference to the original run and the
# comparison of all eleven epoch-0 validation losses (the base set and the nine sizes) with the original run of the seed: whether the validation set is the same. A run that fails or is stopped ends the chain.
# Markers in runs/lab/cloth_mid4_longer/train/: DRIVER_DONE_<run> ("<rc> <UTC>"), DRIVER_DONE after the last run of this start or a failed one, TRAIN_DONE when every step had rc 0 and TRAIN_FAILED
# (name, rc, time) otherwise; STOPPED_BY_WATCHER_<run> (json: rule and values); NOTIFY_LAB_VL1_<run> (json). Every start of this script rewrites steps.txt, TRAIN_DONE and TRAIN_FAILED: with one job per
# run read the DRIVER_DONE_<run> files; check/run_<run>.json is the finished-state check of one run.
# Output: train/out/ (train_<run>.log, <model>_<tag>_s<seed>.jsonl, _ep5.pt, _ep10.pt ... _ep30.pt, _best.pt, <model>_<tag>_split.json), train/split/, train/check/, watch_train_<run>.log, steps.txt.
# Other settings: MS_DRY=1 prints the commands and ends without a marker; MS_FORCE=1 logs the preconditions and goes on; ML_EPOCHS (5,10,...,30); ML_TRAIN_SCRIPT (a test replaces it); ML_VL1_TOL (1e-4);
# ML_VL1_ACTION (stop; note = write NOTIFY_LAB_VL1 and go on); MS_WATCH_POLL (30 s), MS_WATCH_AFTER_MIN (10); MS_OUT (runs/lab/cloth_mid4_longer), MS_RESULTS (results/lab/cloth_mid4_longer).
#
# usage (GPU 1 must be free: no queue job on it, e.g. results/lab/gpuq/q/RESERVE_GPU1 while it runs; tell Hardware about the RAM, the training holds about 26 GB):
#   tmux new -d -s ml-train "env -i HOME=$HOME PATH=/usr/local/bin:/usr/bin:/bin LANG=C.UTF-8 ML_RUNS=mid4:0 bash results/lab/cloth_mid4_longer/run_train.sh 2>&1 | tee -a runs/lab/cloth_mid4_longer/train.log"
STAGE=train
export MS_OUT=${MS_OUT:-${DINO_WORK:?set DINO_WORK}/runs/lab/cloth_mid4_longer}
export MS_RESULTS=${MS_RESULTS:-${DINO_WORK:?set DINO_WORK}/results/lab/cloth_mid4_longer}
. ${DINO_WORK:?set DINO_WORK}/results/lab/cloth_multisize/ms_chain_lib.sh
RESL=$ROOT/results/lab/cloth_mid4_longer
cd $ROOT/thread0 && . repro/env.sh > /dev/null; cd $ROOT
SLIM=$ROOT/runs/cloth_size/slim/cloth_sim_slim.pt
TRAIN=$MS_OUT/train; OUT=$TRAIN/out; CHK=$TRAIN/check; mkdir -p $OUT $CHK $TRAIN/split
BASE=train_cloth_sim_h1f5
GPU=${MS_GPU:-1}
RUNS=${ML_RUNS:-"mid4:0 mid4:3 all9:1 all9:2 mid4:1 mid4:2"}
EPOCHS=${ML_EPOCHS:-5,$(seq -s, 10 30)}
TRAIN_SCRIPT=${ML_TRAIN_SCRIPT:-repro/colab/predictor_multi.py}
VAL="--held_out_max 0 --val_splits a026_test,a040_test,a060_test,a080_test,ind_test,a125_test,a160_test,a200_test,a248_test --val_max 20"
COMMON="--devices cuda:0 --token_devices cuda:0,cpu --tf32 --amp --workers 8 --epochs $EPOCHS --ref_epoch_steps 4125 --val_every 5 --bench 200 $VAL"
rule() { echo "mod$1=$(seq -s. 0 $(($2 - 1)))"; }       # rule 40 19 -> mod40=0.1.2.....18
tag_of() { echo "${1%%:*}"; }
seed_of() { echo "${1##*:}"; }
name_of() { echo "$(tag_of $1)_s$(seed_of $1)"; }       # mid4:0 -> mid4_s0
model_of() { echo "${BASE}_$(name_of $1)"; }            # train_cloth_sim_h1f5_mid4_s0 (the names predictor_multi.py gives its files)
data_args() {  # <tag> -> the data arguments of that tag
  case $1 in
    mid4) echo "--tag mid4 --extra_split a060_train,a080_train,a125_train,a160_train --extra_train all:$(rule 40 19) --base_train none" ;;
    all9) echo "--tag all9 --extra_split a026_train,a040_train,a060_train,a080_train,a125_train,a160_train,a200_train,a248_train --extra_train all:$(rule 100 21) --base_train $(rule 100 23)" ;;  # ind: 0..22 (421), the eight others 0..20 (420)
    *) echo "unknown tag $1" >&2; return 1 ;;
  esac
}
cmd_of() { echo "python $TRAIN_SCRIPT $SLIM $DATASET_DIR $OUT --seeds $(seed_of $1) $COMMON $(data_args $(tag_of $1))"; }
vl1_ref() {  # the epoch-0 val_z_visual_loss of the original run of the seed (design 9.1 VL1)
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
  echo "MS_DRY=1, nothing is started. The steps: 1a_vl2, 1b_preconditions, 1c_split_<tag> ($(tags_of_runs | tr '\n' ' ')), then one training per run, one after the other (CUDA_VISIBLE_DEVICES=$GPU CUDA_DEVICE_ORDER=PCI_BUS_ID):"
  for r in $RUNS; do
    echo "cd $ROOT/thread0 && $(cmd_of $r)   # watch_train_l.py $(watch_args_of $r) --pid <pid> --stop_file $TRAIN/STOPPED_BY_WATCHER_$(name_of $r)"
  done
  for t in $(tags_of_runs); do echo "split list: cd $ROOT/thread0 && python $TRAIN_SCRIPT $SLIM $DATASET_DIR $TRAIN/split/$t --seeds $(first_seed_of_tag $t) $COMMON $(data_args $t) --list_only"; done
  exit 0
fi
chain_init

vl2() {  # VL2 passed (CPU check, before any GPU work)
  [ "${ML_SKIP_VL2:-0}" = 1 ] && { say "VL2 not required (ML_SKIP_VL2=1)"; return 0; }
  local f=$MS_RESULTS/values/vl2.json
  [ -f $f ] || { say "missing $f: VL2 (vl2_milestone_check.py) has not run; the training is not started; tell Lab"; return 1; }
  if $LABPY -c "import json, sys; sys.exit(0 if json.load(open('$f')).get('pass') is True else 1)"; then say "VL2 passed ($f)"; return 0; fi
  say "VL2 did not pass ($f): the training is not started; tell Lab"
  return 1
}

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
  for r in $RUNS; do
    t=$(tag_of $r); s=$(seed_of $r)
    case "$t:$s" in mid4:[0-3]|all9:[12]) ;; *) say "run $r: not one of mid4:0..3, all9:1, all9:2 (VL1 has no reference for another one)"; hard=1; continue ;; esac
    if ls $OUT/$(model_of $r)[._]* > /dev/null 2>&1 || ls $OUT/train_$(name_of $r).log > /dev/null 2>&1; then
      if [ "${ML_MOVE_OLD:-0}" = 1 ]; then
        local old=$TRAIN/old_$(date -u +%Y%m%dT%H%M%SZ); mkdir -p $old
        mv $OUT/$(model_of $r)[._]* $OUT/train_$(name_of $r).log $old/ 2>/dev/null
        mv $TRAIN/DRIVER_DONE_$(name_of $r) $TRAIN/STOPPED_BY_WATCHER_$(name_of $r) $TRAIN/NOTIFY_LAB_VL1_$(name_of $r) $TRAIN/vl_checks_$(name_of $r).json $TRAIN/watch_train_$(name_of $r).log $CHK/run_$(name_of $r).json $old/ 2>/dev/null
        say "run $r: the files of an earlier start are moved to $old (ML_MOVE_OLD=1)"
      else
        say "run $r: outputs exist in $OUT ($(model_of $r)...): predictor_multi.py appends to its log; move them (ML_MOVE_OLD=1 does it) and start again"
        hard=1
      fi
    fi
    say "run $r command: $(cmd_of $r)"; say "run $r watcher: $(watch_args_of $r)"
  done
  [ $hard = 0 ] || return 1
  [ "${MS_FORCE:-0}" = 1 ] && return 0
  return $ok
}

split_check() {  # split_check <tag>: the list of the run's training episodes, written by --list_only (no GPU), and checked against the dataset files
  local tag=$1 d=$TRAIN/split/$1 seed
  seed=$(first_seed_of_tag $tag); mkdir -p $d
  cd $ROOT/thread0 || return 1
  env CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 python $TRAIN_SCRIPT $SLIM $DATASET_DIR $d --seeds $seed $COMMON $(data_args $tag) --list_only > $d/list_only.log 2>&1 || { tail -n 5 $d/list_only.log | cut -c1-250; return 1; }
  grep -E "^(base split|extra split|list only)" $d/list_only.log | cut -c1-220
  env CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 python $RESL/check_split_l.py $d/${BASE}_${tag}_split.json --tag $tag --out $CHK/split_$tag.json | tail -n 3
  local rc=${PIPESTATUS[0]}
  [ "$rc" = 0 ] || return $rc
  $LABPY -c "import json; d=json.load(open('$CHK/split_$tag.json')); print('NOTE design counts met:', d['design_counts_met'], '| total', d['total']['in_lists'], 'design', d['total']['design'], '| ind_train', d['per_split']['ind_train']['in_list'], 'design', d['per_split']['ind_train']['design'])"
  return 0
}

train_one() {  # train_one <tag>:<seed>: one process on GPU $GPU and its watcher; the marker DRIVER_DONE_<run>; then the finished-state check
  local run=$1 name model
  name=$(name_of $run); model=$(model_of $run)
  cd $ROOT/thread0 || return 1
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  rm -f $TRAIN/STOPPED_BY_WATCHER_$name $TRAIN/NOTIFY_LAB_VL1_$name
  env CUDA_VISIBLE_DEVICES=$GPU CUDA_DEVICE_ORDER=PCI_BUS_ID $(cmd_of $run) > $OUT/train_$name.log 2>&1 &
  local tp=$!
  $LABPY $RESL/watch_train_l.py --pid $tp $(watch_args_of $run) --stop_file $TRAIN/STOPPED_BY_WATCHER_$name > $TRAIN/watch_train_$name.log 2>&1 &
  local wp=$!
  wait $tp; local rc=$?
  wait $wp 2>/dev/null  # the watcher looks once more when the process has ended and writes vl_checks_<run>.json
  echo "$rc $(date -u +%FT%TZ)" > $TRAIN/DRIVER_DONE_$name
  [ "$run" = "${RUNS##* }" ] || [ "$rc" != 0 ] && echo "$rc $(date -u +%FT%TZ)" > $TRAIN/DRIVER_DONE
  say "training of $name ended with rc $rc"
  [ -f $TRAIN/NOTIFY_LAB_VL1_$name ] && say "NOTIFY LAB: VL1, $(tr -d '\n' < $TRAIN/NOTIFY_LAB_VL1_$name | cut -c1-300)"
  [ -f $TRAIN/STOPPED_BY_WATCHER_$name ] && { say "stopped by the watcher: $(tr -d '\n' < $TRAIN/STOPPED_BY_WATCHER_$name | cut -c1-300)"; return 3; }
  [ "$rc" = 0 ] || return $rc
  env PYTHONDONTWRITEBYTECODE=1 python $RESL/verify_run_l.py --out_dir $OUT --model $model --split_json ${BASE}_$(tag_of $run)_split.json --split_ref $TRAIN/split/$(tag_of $run)/${BASE}_$(tag_of $run)_split.json \
    --epochs $EPOCHS --out $CHK/run_$name.json | tail -n 2
  return ${PIPESTATUS[0]}
}

step 1a_vl2 vl2
step 1b_preconditions preconditions
for t in $(tags_of_runs); do step 1c_split_$t split_check $t; done
for r in $RUNS; do step 1d_train_$(name_of $r) train_one $r; done
chain_done
