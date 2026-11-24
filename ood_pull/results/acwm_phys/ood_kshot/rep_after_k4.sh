#!/bin/bash
# GPU 0 이 k=4 를 끝내면 k=4 를 seed 1 로 한 번 더 학습한다 (학습 사이의 흔들림을 k > 0 에서도 재려고).
R=${DINO_WORK:?set DINO_WORK}/runs/ood_kshot
until [ -f $R/k4/DONE ] || [ -f $R/k4/FAILED ]; do sleep 15; done
sleep 20
SEED=1 TOKENS_CPU=1 bash ${DINO_WORK:?set DINO_WORK}/results/acwm_phys/ood_kshot/run.sh 4 0
