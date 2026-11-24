#!/bin/bash
# Colab allows three GPU sessions at a time on this account. Start job <next> when job <after> has finished (its driver stopped
# its session and wrote DRIVER_DONE or FAILED).
# usage: tmux new -d -s cs-queue-<next> "bash tools/colab/clothsize/queue.sh <after> <next> 2>&1 | tee runs/cloth_size/queue_<next>.log"
A=$1; N=$2
ROOT=${DINO_WORK:?set DINO_WORK}; R=$ROOT/runs/cloth_size
until [ -f $R/$A/DRIVER_DONE ] || [ -f $R/$A/FAILED ]; do sleep 30; done
echo "[$(date -u +%T)] $A finished ($(cat $R/$A/DRIVER_DONE $R/$A/FAILED 2>/dev/null)), starting $N"
mkdir -p $R/$N
cd $ROOT && bash tools/colab/clothsize/driver.sh $N 2>&1 | tee $R/$N/driver.log
