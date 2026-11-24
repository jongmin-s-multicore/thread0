#!/bin/bash
# One evaluation part of the size conservation law test (design 20261119_size_conservation_law, CC3 and CC4): the wrapper that the lab GPU queue or the chain run_eval_law.sh runs; Coder, 2026-11-19.
# Version 1. A running job reads this file, so a change goes into a run_law_eval_v2.sh, never into this one. It is run_ms_eval_v1.sh (results/lab/cloth_multisize, not changed) for cloth_size_eval3.py.
# The queue gives a clean environment (HOME, PATH, LANG) and CUDA_VISIBLE_DEVICES and starts in the work root.
#
# usage: bash run_law_eval_v1.sh <out.npz> <label=name:epoch,...> [more arguments of repro/eval/cloth_size_eval3.py: --sizes, --root, --split_fmt, --start_step, --max_eps, --no_ahead5, --device]
#   e.g. bash run_law_eval_v1.sh runs/lab/size_law/eval/part_ind_s0_ln1.npz ind_s0_e10=train_cloth_sim_h1f5:10,ind_s0_e15=train_cloth_sim_h1f5:15 --sizes a020,a010 --root ${DATASET_DIR:-${DINO_WORK:?set DINO_WORK}/data}/cloth_sim_ladder \
#            --split_fmt '{size}_test_n1' --no_ahead5
# The log gets the device (nvidia-smi names), the code state and the start time before the evaluation prints.
ROOT=${DINO_WORK:?set DINO_WORK}
OUT=$1; MODELS=$2; shift 2
case $OUT in /*) ;; *) OUT=$ROOT/$OUT ;; esac
cd $ROOT/thread0 && source repro/env.sh > /dev/null
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${OMP_NUM_THREADS:-4} OMP_WAIT_POLICY=PASSIVE
echo "law_eval start $(date -u +%FT%TZ) out $OUT"
echo "device: CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-unset}; $(nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader 2>/dev/null | tr '\n' ';')"
echo "code: thread0 $(git rev-parse --short HEAD), cloth_size_eval3.py sha256 $(sha256sum repro/eval/cloth_size_eval3.py | cut -c1-12), cloth_size_eval2.py sha256 $(sha256sum repro/eval/cloth_size_eval2.py | cut -c1-12), DINO_TRAIN=$DINO_TRAIN"
exec python repro/eval/cloth_size_eval3.py "$OUT" --models "$MODELS" "$@"
