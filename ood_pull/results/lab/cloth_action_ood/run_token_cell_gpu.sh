#!/bin/bash
# One GPU job of about a minute (to be started by Hardware; the Coder does not run GPU jobs): token_identity_cell.py with --device cuda. One episode (the cell of the largest token identity residual
# of part_mid4.npz, mid4_s1_e15, a125_n3) and the model mid4_s1_e15 (and the first model of the part for the encoder, as in the evaluation); the tokens come from the GPU as in the evaluation.
# Use the GPU of the A2 evaluation (the RTX 3090 Ti, GPU 0): the evaluation says that the same checkpoints on the same GPU type give the same numbers. The output records the GPU name of the part and of this run,
# and whether the f32 variant (the operations of cloth_size_eval2.py on the GPU) equals the stored values of the 12 steps.
# usage: CUDA_VISIBLE_DEVICES=0 bash results/lab/cloth_action_ood/run_token_cell_gpu.sh [more arguments of token_identity_cell.py]   (the queue gives a clean environment and CUDA_VISIBLE_DEVICES)
# Output: results/lab/cloth_action_ood/values/token_identity_cell_gpu.json; the log goes to stdout.
ROOT=${DINO_WORK:?set DINO_WORK}
cd $ROOT/thread0 && source repro/env.sh > /dev/null
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${OMP_NUM_THREADS:-4} OMP_WAIT_POLICY=PASSIVE
echo "token_identity_cell (cuda) start $(date -u +%FT%TZ); CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-unset}; $(nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader 2>/dev/null | tr '\n' ';')"
exec python $ROOT/results/lab/cloth_action_ood/token_identity_cell.py --device cuda --out $ROOT/results/lab/cloth_action_ood/values/token_identity_cell_gpu.json "$@"
