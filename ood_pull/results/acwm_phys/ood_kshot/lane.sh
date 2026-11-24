#!/bin/bash
# 한 GPU 에서 k 를 순서대로 하나씩 학습한다.
# usage: tmux new -d -s ood_kshot -n laneA "env -i HOME=$HOME PATH=/usr/local/bin:/usr/bin:/bin TOKENS_CPU=1 bash <this> 0 1 4 16 2>&1 | tee runs/ood_kshot/laneA.log"
#        tmux new-window -t ood_kshot -n laneB "env -i HOME=$HOME PATH=/usr/local/bin:/usr/bin:/bin bash <this> 1 2 8 2>&1 | tee runs/ood_kshot/laneB.log"
G=$1; shift
for K in "$@"; do bash ${DINO_WORK:?set DINO_WORK}/results/acwm_phys/ood_kshot/run.sh $K $G; done
echo "lane GPU $G finished: $*"
