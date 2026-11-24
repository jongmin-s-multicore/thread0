#!/bin/bash
# Stage 1 of the cloth multisize experiment (design 20261112_cloth_multisize, section 10; request C4): training of mid4, seeds 1 and 2 ONE AFTER THE OTHER on ONE local GPU.
# Coder, 2026-11-12; changed the same day on Lab's resource rule: GPU 1 (RTX 3090) only, GPU 0 belongs to another experiment, the seeds do not run together.
# C1 is written (thread0/repro/colab/predictor_long.py and predictor_multi.py): --base_train none leaves the ind_train training episodes out (MS_C1_OPT, default
# --base_train none). The training tokens of the 3,800 episodes are 34.6 GB (17.3 GB per half) and do not fit one 24 GB GPU: predictor_multi.py keeps half of them on the GPU and
# half in RAM (--token_devices cuda:0,cpu), one seed per process, so the chain starts one process per seed (each encodes the data, about 6.5 minutes).
#   1a       preconditions: GPU MS_GPU (default 1) has MS_GPU_NEED_MB free (default 21000 MiB; the design counts about 20 GB: 17.3 GB tokens and the model), RAM available >=
#            MS_RAM_GB (default 26 = 17.3 GB tokens + 3.6 GB validation tokens + the process), the inputs exist. GPU 0 is not read and not used.
#   1b, 1c   seed 1, then seed 2 (MS_SEEDS): the training command of tools/colab/clothsize/local_multi.sh with --tag mid4, --extra_split a060_train,a080_train,a125_train,a160_train,
#            --extra_train all:mod40=0.1.2.....18 and the C1 option, with CUDA_VISIBLE_DEVICES=MS_GPU and CUDA_DEVICE_ORDER=PCI_BUS_ID (the index is the nvidia-smi index); output
#            runs/lab/cloth_multisize/train/mid4_s12/out/ (train_s<seed>.log, <model>_mid4_s<seed>.jsonl and _ep<N>.pt, the split file <model>_mid4_split.json is written by each
#            process, the same content). watch_train.py runs beside each process and stops it when the epoch-0 loss of its seed differs from the reference by more than 1e-4 (V5) or the
#            speed is below 8 step/s after 10 minutes (design table of stop conditions). The log has one speed per seed from --bench 200: the real step with the batch gathered from
#            the token halves (predictor_multi.py measures no other speed; the repeated GPU batch and the loader alone of AGENTS.md 3.4 are measured by predictor_long.py only).
#            A seed that fails or is stopped ends the chain: the next seed is not started.
# Markers in train/mid4_s12/: DRIVER_DONE_s<seed> (rc, UTC) per seed, DRIVER_DONE (rc, UTC) after the last seed or after a failed one. The marker STAGE1_DONE exists when both
# trainings ended with rc 0 and the watcher stopped none; STAGE1_FAILED otherwise (the stop file STOPPED_BY_WATCHER has the reason).
# Other settings: MS_DRY=1 prints the two commands and ends without a marker, MS_FORCE=1 logs the preconditions and goes on, MS_SEEDS="1 2", MS_TRAIN_SCRIPT (default
# repro/colab/predictor_multi.py; a test replaces it), MS_REF="1:2.964104,2:2.958259" (V5 references of the existing mixed arms), MS_WATCH_POLL (30 s) and
# MS_WATCH_AFTER_MIN (10 minutes) of the watcher.
#
# usage (GPU 1 must be free: no queue job on it, e.g. results/lab/gpuq/q/RESERVE_GPU1 while it runs):
#   tmux new -d -s ms-stage1 "env -i HOME=$HOME PATH=/usr/local/bin:/usr/bin:/bin LANG=C.UTF-8 bash results/lab/cloth_multisize/run_stage1.sh 2>&1 | tee -a runs/lab/cloth_multisize/stage1.log"
STAGE=stage1
. ${DINO_WORK:?set DINO_WORK}/results/lab/cloth_multisize/ms_chain_lib.sh
cd $ROOT/thread0 && . repro/env.sh > /dev/null; cd $ROOT
SLIM=$ROOT/runs/cloth_size/slim/cloth_sim_slim.pt
TRAIN=$MS_OUT/train/mid4_s12; OUT=$TRAIN/out; mkdir -p $OUT
GPU=${MS_GPU:-1}; SEEDS=${MS_SEEDS:-"1 2"}; C1_OPT=${MS_C1_OPT:---base_train none}
TRAIN_SCRIPT=${MS_TRAIN_SCRIPT:-repro/colab/predictor_multi.py}
REF=${MS_REF:-1:2.964104,2:2.958259}
VAL="--held_out_max 0 --val_splits a026_test,a040_test,a060_test,a080_test,ind_test,a125_test,a160_test,a200_test,a248_test --val_max 20"
COMMON="--devices cuda:0 --token_devices cuda:0,cpu --tf32 --amp --workers 8 --epochs 5,10,15 --ref_epoch_steps 4125 --val_every 5 --bench 200 $VAL"
EXTRA_TRAIN="all:mod40=$(seq -s. 0 18)"
cmd_of() { echo "python $TRAIN_SCRIPT $SLIM $DATASET_DIR $OUT --seeds $1 $COMMON --tag mid4 --extra_split a060_train,a080_train,a125_train,a160_train --extra_train $EXTRA_TRAIN $C1_OPT"; }
ref_of() { local x; for x in ${REF//,/ }; do [ "${x%%:*}" = "$1" ] && echo "$x"; done; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID

if [ "${MS_DRY:-0}" = 1 ]; then
  echo "MS_DRY=1, nothing is started. The training commands would be (one after the other, CUDA_VISIBLE_DEVICES=$GPU CUDA_DEVICE_ORDER=PCI_BUS_ID, watcher --expected per seed):"
  for s in $SEEDS; do echo "cd $ROOT/thread0 && $(cmd_of $s)   # watch_train.py --expected $(ref_of $s)"; done
  exit 0
fi
chain_init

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
  for s in $SEEDS; do say "seed $s command: $(cmd_of $s)"; done
  [ "${MS_FORCE:-0}" = 1 ] && return 0
  return $ok
}

train_seed() {  # train_seed <seed>: one process on GPU $GPU and its watcher; the marker DRIVER_DONE_s<seed>
  local seed=$1 ref; ref=$(ref_of $seed)
  cd $ROOT/thread0 || return 1
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  [ "$seed" = "${SEEDS%% *}" ] && rm -f $DIR/STOPPED_BY_WATCHER
  env CUDA_VISIBLE_DEVICES=$GPU CUDA_DEVICE_ORDER=PCI_BUS_ID $(cmd_of $seed) > $OUT/train_s$seed.log 2>&1 &
  local tp=$!
  $LABPY $RES/watch_train.py $OUT --pid $tp ${ref:+--expected $ref} --poll_s ${MS_WATCH_POLL:-30} --after_min ${MS_WATCH_AFTER_MIN:-10} --stop_file $DIR/STOPPED_BY_WATCHER > $DIR/watch_train_s$seed.log 2>&1 &
  local wp=$!
  wait $tp; local rc=$?
  kill $wp 2>/dev/null; wait $wp 2>/dev/null
  echo "$rc $(date -u +%FT%TZ)" > $TRAIN/DRIVER_DONE_s$seed
  { [ "$rc" != 0 ] || [ "$seed" = "${SEEDS##* }" ]; } && echo "$rc $(date -u +%FT%TZ)" > $TRAIN/DRIVER_DONE
  say "training of seed $seed ended with rc $rc"
  [ -f $DIR/STOPPED_BY_WATCHER ] && { say "stopped by the watcher: $(tr -d '\n' < $DIR/STOPPED_BY_WATCHER | cut -c1-300)"; return 3; }
  return $rc
}

step 1a_preconditions preconditions
LETTERS=(b c d e f g)
n=0
for s in $SEEDS; do
  step 1${LETTERS[$n]}_train_seed$s train_seed $s   # 1b_train_seed1, 1c_train_seed2
  n=$((n + 1))
done
chain_done
