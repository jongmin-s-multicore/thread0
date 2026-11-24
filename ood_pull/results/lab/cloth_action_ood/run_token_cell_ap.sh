#!/bin/bash
# CPU only: token_identity_cell_ap.py (token_identity_cell.py on the data and parts of A') with the environment of thread0/repro/env.sh (DINO_TRAIN, hydra configs) and no GPU (CUDA_VISIBLE_DEVICES empty).
# usage: bash results/lab/cloth_action_ood/run_token_cell_ap.sh [arguments of token_identity_cell_ap.py]
ROOT=${DINO_WORK:?set DINO_WORK}
cd $ROOT/thread0 && source repro/env.sh > /dev/null
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${OMP_NUM_THREADS:-4} OMP_WAIT_POLICY=PASSIVE
echo "token_identity_cell start $(date -u +%FT%TZ)"
exec python $ROOT/results/lab/cloth_action_ood/token_identity_cell_ap.py "$@"
