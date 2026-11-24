#!/bin/bash
# One evaluation job of the action-OOD test (design 20261112_cloth_action_ood, A2; request CA3 and CA5): the wrapper that the lab GPU queue or a chain runs. Coder, 2026-11-12.
# Version 1. A running job reads this file, so a change goes into a run_ao_eval_v2.sh, never into this one.
# The queue gives a clean environment (HOME, PATH, LANG) and CUDA_VISIBLE_DEVICES and starts in the work root.
#
# usage: bash run_ao_eval_v1.sh <out.npz> <label=name:epoch,...> [more arguments of eval_ood.py / cloth_size_eval2.py: --sizes ind_n1,ind_n2,ind_n3, --max_eps, --no_ahead5, --device, --data_root]
#   e.g. bash results/lab/cloth_action_ood/run_ao_eval_v1.sh runs/lab/cloth_action_ood/eval/part_ind_only.npz s0_e10=train_cloth_sim_h1f5:10,s0_e15=train_cloth_sim_h1f5:15 --sizes ind_n1,ind_n2,ind_n3 --no_ahead5
# The log gets the device (nvidia-smi names), the code state and the start time before the evaluation prints.
ROOT=${DINO_WORK:?set DINO_WORK}
OUT=$1; MODELS=$2; shift 2
case $OUT in /*) ;; *) OUT=$ROOT/$OUT ;; esac
cd $ROOT/thread0 && source repro/env.sh > /dev/null
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${OMP_NUM_THREADS:-4} OMP_WAIT_POLICY=PASSIVE
echo "ao_eval start $(date -u +%FT%TZ) out $OUT"
echo "device: CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-unset}; $(nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader 2>/dev/null | tr '\n' ';')"
echo "code: thread0 $(git rev-parse --short HEAD), cloth_size_eval2.py sha256 $(sha256sum repro/eval/cloth_size_eval2.py | cut -c1-12), eval_ood.py sha256 $(sha256sum $ROOT/results/lab/cloth_action_ood/eval_ood.py | cut -c1-12)"
exec python $ROOT/results/lab/cloth_action_ood/eval_ood.py "$OUT" --models "$MODELS" "$@"
