#!/bin/bash
# GPU 1 이 k=8 을 끝내면 k=16 을 바로 시작한다 (lane A 의 k=16 은 run.sh 의 잠금 때문에 건너뛴다).
R=${DINO_WORK:?set DINO_WORK}/runs/ood_kshot
until [ -f $R/k8/DONE ] || [ -f $R/k8/FAILED ]; do sleep 15; done
bash ${DINO_WORK:?set DINO_WORK}/results/acwm_phys/ood_kshot/run.sh 16 1
