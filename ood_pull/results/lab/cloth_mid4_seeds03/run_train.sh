#!/bin/bash
# Training chain of mid4 seeds 0 and 3 (design 20261112_cloth_mid4_seeds03, sections 5, 9.1 and 10; request CB1, Coder 2026-11-12). A new file: run_stage1.sh (seeds 1 and 2) is not changed.
# One local GPU (GPU 1, RTX 3090: the seeds 1 and 2 of Stage 1 trained there), the seeds ONE AFTER THE OTHER, one process per seed (each encodes the data, about 6.5 minutes).
# The training command is the one of run_stage1.sh with --epochs 5,10,14,15 (ep14 is added: the verdict uses ep14 and ep15, ep10 is a description) and --seeds <seed>:
#   python repro/colab/predictor_multi.py <slim> <data root> <out> --seeds S --devices cuda:0 --token_devices cuda:0,cpu --tf32 --amp --workers 8 --epochs 5,10,14,15 --ref_epoch_steps 4125
#          --val_every 5 --bench 200 --held_out_max 0 --val_splits <nine test splits> --val_max 20 --tag mid4 --extra_split a060_train,a080_train,a125_train,a160_train
#          --extra_train all:mod40=0.1.2.....18 --base_train none            (the 3,800 training episodes of a060, a080, a125, a160; ind_train is left out)
# Steps:
#   1a_vb2a          VB2a on the CPU before any training (vb2a_init_tensors.py): the initial tensors of seed 0 that predictor_multi.py and predictor_long.py build are bit-equal, and the
#                    tensors of seed 3 differ from seeds 0, 1, 2. A failure ends the chain before the GPU is touched (design: "학습을 시작하지 않고 Lab 에게 알린다"). MS_SKIP_VB2A=1 skips it.
#   1b_preconditions GPU MS_GPU (default 1) has MS_GPU_NEED_MB free (default 21000 MiB), RAM available >= MS_RAM_GB (default 26), the inputs exist. GPU 0 is not read and not used.
#   1c_train_seed0, 1d_train_seed3   (MS_SEEDS, default "0 3"): the training of one seed on GPU MS_GPU with its watcher watch_train_b.py.
# Watcher rules (watch_train_b.py): STOP when the epoch speed is below 8 step/s after 10 minutes, and for seed 3 (VB3) when its epoch-0 validation loss is within 1e-3 (RELATIVE: the design
# text of 17:20:34 UTC) of 2.979112, 2.964104 or 2.958259 (the seeds 0, 1, 2: then the seed was not applied; MS_VB3_MODE=abs reads 1e-3 as an absolute difference; MS_VB3_ACTION=note
# writes NOTIFY_LAB_VB3 and does not stop). The three values lie 0.002-0.007 apart (relative), so a seed that IS applied can land within 1e-3 of one of them by chance (see the report).
# NOTE only (the training goes on, the file NOTIFY_LAB_VB2b says it): VB2b, the epoch-0 loss of seed 0
# differs from the reference 2.979112 (the reference run was on a Colab L4) by more than 1e-4 relative. For seed 3 the loss is only recorded. A seed that fails or is stopped ends the
# chain: the next seed is not started. After every seed vb_checks_s<seed>.json holds its epoch-0 loss, the VB2b and VB3 values and the speed.
# Markers in runs/lab/cloth_mid4_seeds03/train/: DRIVER_DONE_s<seed> ("<rc> <UTC>") per seed, DRIVER_DONE after the last seed or a failed one, TRAIN_DONE when every step had rc 0 and
# TRAIN_FAILED (name, rc, time) otherwise; STOPPED_BY_WATCHER (json: rule and values) when the watcher stopped a training; NOTIFY_LAB_VB2b / NOTIFY_LAB_VB3 (json) for Lab.
# Output: train/out/ (train_s<seed>.log, <model>_mid4_s<seed>.jsonl, _ep5.pt, _ep10.pt, _ep14.pt, _ep15.pt, _best.pt, <model>_mid4_split.json), watch_train_s<seed>.log, steps.txt.
# Other settings: MS_DRY=1 prints the commands and ends without a marker; MS_FORCE=1 logs the preconditions and goes on; MS_SEEDS; MS_EPOCHS (5,10,14,15); MS_TRAIN_SCRIPT (a test replaces it);
# MS_VB2A_SCRIPT (a test replaces it), MS_VB2B_REF (0:2.979112), MS_VB3_SEEDS (3), MS_VB3_REFS (2.979112,2.964104,2.958259), MS_VB3_TOL (1e-3), MS_VB3_MODE (rel), MS_VB3_ACTION (stop; note = write NOTIFY_LAB_VB3 and go on),
# MS_WATCH_POLL (30 s), MS_WATCH_AFTER_MIN (10), MS_OUT (runs/lab/cloth_mid4_seeds03), MS_C1_OPT (--base_train none).
#
# usage (GPU 1 must be free: no queue job on it, e.g. results/lab/gpuq/q/RESERVE_GPU1 while it runs):
#   tmux new -d -s b3-train "env -i HOME=$HOME PATH=/usr/local/bin:/usr/bin:/bin LANG=C.UTF-8 bash results/lab/cloth_mid4_seeds03/run_train.sh 2>&1 | tee -a runs/lab/cloth_mid4_seeds03/train.log"
STAGE=train
export MS_OUT=${MS_OUT:-${DINO_WORK:?set DINO_WORK}/runs/lab/cloth_mid4_seeds03}
export MS_RESULTS=${MS_RESULTS:-${DINO_WORK:?set DINO_WORK}/results/lab/cloth_mid4_seeds03}
. ${DINO_WORK:?set DINO_WORK}/results/lab/cloth_multisize/ms_chain_lib.sh
RESB=$ROOT/results/lab/cloth_mid4_seeds03
cd $ROOT/thread0 && . repro/env.sh > /dev/null; cd $ROOT
SLIM=$ROOT/runs/cloth_size/slim/cloth_sim_slim.pt
TRAIN=$MS_OUT/train; OUT=$TRAIN/out; mkdir -p $OUT
GPU=${MS_GPU:-1}; SEEDS=${MS_SEEDS:-"0 3"}; C1_OPT=${MS_C1_OPT:---base_train none}; EPOCHS=${MS_EPOCHS:-5,10,14,15}
TRAIN_SCRIPT=${MS_TRAIN_SCRIPT:-repro/colab/predictor_multi.py}
VB2B_REF=${MS_VB2B_REF:-0:2.979112}; VB3_SEEDS=${MS_VB3_SEEDS:-3}; VB3_REFS=${MS_VB3_REFS:-2.979112,2.964104,2.958259}
VB3_TOL=${MS_VB3_TOL:-1e-3}; VB3_MODE=${MS_VB3_MODE:-rel}; VB3_ACTION=${MS_VB3_ACTION:-stop}
VAL="--held_out_max 0 --val_splits a026_test,a040_test,a060_test,a080_test,ind_test,a125_test,a160_test,a200_test,a248_test --val_max 20"
COMMON="--devices cuda:0 --token_devices cuda:0,cpu --tf32 --amp --workers 8 --epochs $EPOCHS --ref_epoch_steps 4125 --val_every 5 --bench 200 $VAL"
EXTRA_TRAIN="all:mod40=$(seq -s. 0 18)"
cmd_of() { echo "python $TRAIN_SCRIPT $SLIM $DATASET_DIR $OUT --seeds $1 $COMMON --tag mid4 --extra_split a060_train,a080_train,a125_train,a160_train --extra_train $EXTRA_TRAIN $C1_OPT"; }
in_list() { local x; for x in $2; do [ "$x" = "$1" ] && return 0; done; return 1; }
vb2b_of() { local x; for x in ${VB2B_REF//,/ }; do [ "${x%%:*}" = "$1" ] && echo "$x"; done; }
watch_args_of() {  # the rules of the watcher for one seed
  local seed=$1 a
  a="--only_seed $seed --poll_s ${MS_WATCH_POLL:-30} --after_min ${MS_WATCH_AFTER_MIN:-10} --vb3_tol $VB3_TOL --vb3_mode $VB3_MODE --vb3_action $VB3_ACTION --notify_dir $TRAIN --summary_file $TRAIN/vb_checks_s$seed.json"
  local r; r=$(vb2b_of $seed); [ -n "$r" ] && a="$a --vb2b $r"
  in_list $seed "$VB3_SEEDS" && a="$a --vb3 $seed:$VB3_REFS"
  echo "$a"
}
export CUDA_DEVICE_ORDER=PCI_BUS_ID

if [ "${MS_DRY:-0}" = 1 ]; then
  echo "MS_DRY=1, nothing is started. The steps: 1a_vb2a (CPU, ${MS_SKIP_VB2A:+skipped by MS_SKIP_VB2A}), 1b_preconditions, then one training per seed (one after the other, CUDA_VISIBLE_DEVICES=$GPU CUDA_DEVICE_ORDER=PCI_BUS_ID):"
  for s in $SEEDS; do echo "cd $ROOT/thread0 && $(cmd_of $s)   # watch_train_b.py $OUT $(watch_args_of $s) --pid <pid> --stop_file $TRAIN/STOPPED_BY_WATCHER"; done
  exit 0
fi
chain_init

vb2a() {  # the initial tensors, CPU only, before any GPU work
  [ "${MS_SKIP_VB2A:-0}" = 1 ] && { say "VB2a skipped (MS_SKIP_VB2A=1)"; return 0; }
  ( cd $ROOT/thread0 && env CUDA_VISIBLE_DEVICES= python ${MS_VB2A_SCRIPT:-$RESB/vb2a_init_tensors.py} --out $MS_RESULTS/values/vb2a.json ) > $TRAIN/vb2a.log 2>&1
  local rc=$?
  tail -n 6 $TRAIN/vb2a.log | cut -c1-220
  [ $rc = 0 ] || say "VB2a failed (rc $rc): the training is not started; tell Lab"
  return $rc
}

preconditions() {
  local ok=0 free name
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $GPU 2>/dev/null | head -n1)
  name=$(nvidia-smi --query-gpu=name --format=csv,noheader -i $GPU 2>/dev/null | head -n1)
  say "GPU $GPU (${name:-unknown}) memory free ${free:-unknown} MiB, needs ${MS_GPU_NEED_MB:-21000}; GPU 0 is not used"
  [ -n "$free" ] && [ "$free" -ge ${MS_GPU_NEED_MB:-21000} ] || ok=1
  local avail; avail=$(free -g | awk '/^Mem:/ {print $7}')
  say "RAM available ${avail} GB, needs ${MS_RAM_GB:-26}"
  [ "$avail" -ge ${MS_RAM_GB:-26} ] || ok=1
  [ -f $SLIM ] || { say "missing $SLIM"; ok=1; }
  [ -d $DATASET_DIR/cloth_sim ] || { say "missing $DATASET_DIR/cloth_sim"; ok=1; }
  for s in $SEEDS; do say "seed $s command: $(cmd_of $s)"; say "seed $s watcher: $(watch_args_of $s)"; done
  [ "${MS_FORCE:-0}" = 1 ] && return 0
  return $ok
}

train_seed() {  # train_seed <seed>: one process on GPU $GPU and its watcher; the marker DRIVER_DONE_s<seed>
  local seed=$1
  cd $ROOT/thread0 || return 1
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  [ "$seed" = "${SEEDS%% *}" ] && rm -f $TRAIN/STOPPED_BY_WATCHER $TRAIN/NOTIFY_LAB_VB2b $TRAIN/NOTIFY_LAB_VB3
  env CUDA_VISIBLE_DEVICES=$GPU CUDA_DEVICE_ORDER=PCI_BUS_ID $(cmd_of $seed) > $OUT/train_s$seed.log 2>&1 &
  local tp=$!
  $LABPY $RESB/watch_train_b.py $OUT --pid $tp $(watch_args_of $seed) --stop_file $TRAIN/STOPPED_BY_WATCHER > $TRAIN/watch_train_s$seed.log 2>&1 &
  local wp=$!
  wait $tp; local rc=$?
  wait $wp 2>/dev/null  # the watcher looks once more when the process has ended and writes vb_checks_s<seed>.json
  echo "$rc $(date -u +%FT%TZ)" > $TRAIN/DRIVER_DONE_s$seed
  { [ "$rc" != 0 ] || [ "$seed" = "${SEEDS##* }" ]; } && echo "$rc $(date -u +%FT%TZ)" > $TRAIN/DRIVER_DONE
  say "training of seed $seed ended with rc $rc"
  [ -f $TRAIN/NOTIFY_LAB_VB2b ] && say "NOTIFY LAB: VB2b, $(tr -d '\n' < $TRAIN/NOTIFY_LAB_VB2b | cut -c1-300)"
  [ -f $TRAIN/STOPPED_BY_WATCHER ] && { say "stopped by the watcher: $(tr -d '\n' < $TRAIN/STOPPED_BY_WATCHER | cut -c1-300)"; return 3; }
  return $rc
}

step 1a_vb2a vb2a
step 1b_preconditions preconditions
LETTERS=(c d e f g h)
n=0
for s in $SEEDS; do
  step 1${LETTERS[$n]}_train_seed$s train_seed $s   # 1c_train_seed0, 1d_train_seed3
  n=$((n + 1))
done
chain_done
