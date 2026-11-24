#!/bin/bash
# The generation job of the action-OOD test (design 20261112_cloth_action_ood, A1; request CA5): FleX workers on one GPU share the episodes through claim files. Coder, 2026-11-12.
# Version 1. A running job reads this file, so a change goes into a run_ao_gen_v2.sh, never into this one.
# The lab queue or a chain runs it with a clean environment (HOME, PATH, LANG), CUDA_VISIBLE_DEVICES set and the work root as the start folder.
#
# usage: bash run_ao_gen_v1.sh <out dir> <number of workers> [arguments of gen_dataset_ood.py: --sizes ind,a125 --ks 1,2,3 --n 100 ...]
#   e.g. CUDA_VISIBLE_DEVICES=0 bash results/lab/cloth_action_ood/run_ao_gen_v1.sh ${DATASET_DIR:-${DINO_WORK:?set DINO_WORK}/data}/cloth_sim_action_ood 3 --sizes ind,a125 --ks 1,2,3
# Needs pyflex and a GPU (EGL_GPU is the first index of CUDA_VISIBLE_DEVICES unless set). Claims of unfinished episodes of an earlier run are removed first (no other worker may be running).
# rc = the largest rc of the workers. Logs: <out dir>/gen_<worker>.log and the log of gen_dataset_ood.py <out dir>/gen_log_<worker>.jsonl.
ROOT=${DINO_WORK:?set DINO_WORK}
OUT=$1; NW=$2; shift 2
cd $ROOT/thread0 && source repro/env.sh > /dev/null 2>&1
export PYTHONPATH=$ROOT/tools/pyflex_cloth/PyFleX/bindings/build
export OMP_NUM_THREADS=1; unset DISPLAY
export EGL_GPU=${EGL_GPU:-${CUDA_VISIBLE_DEVICES%%,*}}
CODE=$ROOT/thread0/repro/cloth_sim
mkdir -p "$OUT"
echo "ao_gen start $(date -u +%FT%TZ) out $OUT workers $NW CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-unset} EGL_GPU=$EGL_GPU"
echo "device: $(nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader 2>/dev/null | tr '\n' ';')"
echo "code: thread0 $(git rev-parse --short HEAD), actions_ood.py sha256 $(sha256sum $CODE/actions_ood.py | cut -c1-12), gen_dataset_ood.py sha256 $(sha256sum $CODE/gen_dataset_ood.py | cut -c1-12)"
python $CODE/gen_dataset_ood.py "$OUT" --clean_claims "$@" || exit 1
pids=()
for i in $(seq 1 $NW); do
  python $CODE/gen_dataset_ood.py "$OUT" --claim --name aog${EGL_GPU}w$i "$@" > "$OUT/gen_aog${EGL_GPU}w$i.log" 2>&1 &
  pids+=($!)
  sleep 2
done
rc=0
for p in "${pids[@]}"; do wait $p || rc=$?; done
echo "ao_gen end $(date -u +%FT%TZ) rc $rc"
tail -n 2 "$OUT"/gen_aog*.log | cut -c1-200
exit $rc
