#!/bin/bash
# Local: the mixed cloth-size runs (jobs.json b, c, d) again with seeds 1 and 2, two seeds per process on the two GPUs
# (repro/colab/predictor_multi.py: one token cache split over both GPUs, one thread per seed). Same settings as the L4 runs
# (pred_common of jobs.json without --tokens_cpu, --resume, --state_every). Pairs run one after the other.
# Markers: runs/cloth_size/<job>_s12/DRIVER_DONE (rc) and ALL_DONE.
# usage: tmux new -d -s cs-seeds "env -i HOME=$HOME PATH=/usr/local/bin:/usr/bin:/bin bash tools/colab/clothsize/local_multi.sh 2>&1 | tee runs/cloth_size/seeds.log"
ROOT=${DINO_WORK:?set DINO_WORK}; R=$ROOT/runs/cloth_size
cd $ROOT/thread0 && source repro/env.sh > /dev/null
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
VAL="--held_out_max 0 --val_splits a026_test,a040_test,a060_test,a080_test,ind_test,a125_test,a160_test,a200_test,a248_test --val_max 20"
COMMON="--seeds 1,2 --devices cuda:0,cuda:1 --tf32 --amp --workers 8 --epochs 5,10,15 --ref_epoch_steps 4125 --val_every 5 --bench 200 $VAL"
for spec in "b a026 a026_train all:all" "c a248 a248_train all:all" "d a026a248 a026_train,a248_train all:even"; do
  set -- $spec
  J=$1; TAG=$2; L=$R/${J}_s12; mkdir -p $L/out
  [ -f $L/DRIVER_DONE ] && [ "$(cut -d' ' -f1 $L/DRIVER_DONE)" = 0 ] && { echo "[$(date -u +%T)] $J seeds 1,2 already done"; continue; }
  echo "[$(date -u +%T)] $J seeds 1,2 ($TAG, $3 $4) on cuda:0,cuda:1, code $(git rev-parse --short HEAD)"
  python repro/colab/predictor_multi.py $R/slim/cloth_sim_slim.pt $DATASET_DIR $L/out $COMMON --tag $TAG --extra_split $3 --extra_train $4 > $L/out/train.log 2>&1
  rc=$?
  grep "^{" $L/out/train.log | grep '"epoch": 15' | cut -c1-200
  echo "$rc $(date -u +%FT%TZ)" > $L/DRIVER_DONE
  echo "[$(date -u +%T)] DRIVER DONE ${J}_s12 rc=$rc"
done
echo "$(date -u +%FT%TZ)" > $R/seeds_ALL_DONE
echo "[$(date -u +%T)] ALL DONE"
