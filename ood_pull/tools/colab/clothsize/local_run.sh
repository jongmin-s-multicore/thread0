#!/bin/bash
# Local GPU run of one ind-only predictor job of jobs.json (Colab allows three GPU sessions at a time, so the small runs go here).
# Same command as on the L4 (pred_common + the job's args), except: tokens on the GPU (no --tokens_cpu; two runs with tokens in RAM do
# not fit the 46 GB of this machine), data from $DATASET_DIR/cloth_sim, 8 loader workers. Same markers as driver.sh (DRIVER_DONE / FAILED).
# usage: tmux new -d -s cs-<job> "env -i HOME=$HOME PATH=/usr/local/bin:/usr/bin:/bin bash tools/colab/clothsize/local_run.sh <job> <gpu> 2>&1 | tee runs/cloth_size/<job>/driver.log"
J=$1; G=$2
ROOT=${DINO_WORK:?set DINO_WORK}; T=$ROOT/tools/colab/clothsize; L=$ROOT/runs/cloth_size/$J; mkdir -p $L/out
rm -f $L/FAILED $L/DRIVER_DONE
cd $ROOT/thread0 && source repro/env.sh > /dev/null
ARGS=$(python3 -c "
import json; c = json.load(open('$T/jobs.json')); j = c['jobs']['$J']
print(c['pred_common'].replace('/content/up/slim.pt /content/data /content/out', '$ROOT/runs/cloth_size/slim/cloth_sim_slim.pt $DATASET_DIR $L/out').replace(' --tokens_cpu', '').replace('--workers 10', '--workers 8'), j['args'])")
export CUDA_VISIBLE_DEVICES=$G OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "[$(date -u +%T)] $J on local GPU $G ($(nvidia-smi -i $G --query-gpu=name --format=csv,noheader)), code $(git rev-parse --short HEAD)"
echo "[$(date -u +%T)] python $ARGS"
python $ARGS > $L/out/train.log 2>&1
rc=$?
grep "^{" $L/out/train.log | tail -2 | cut -c1-300
echo "$rc $(date -u +%FT%TZ)" > $L/DRIVER_DONE
echo "[$(date -u +%T)] DRIVER DONE $J rc=$rc"
