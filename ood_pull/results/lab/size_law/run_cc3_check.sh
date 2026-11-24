#!/bin/bash
# CC3 small checks on the CPU (Coder 2026-11-19): cloth_size_eval2.py and cloth_size_eval3.py (--start_step 0 and --start_step 4) on the same 5 episodes of a026_test and the same checkpoint (ind only seed 0 epoch 15,
# train_cloth_sim_h1f5, DINO_TRAIN = train_runs), --device cpu, all keys (no --no_ahead5), then check_cc3.py. Outputs in runs/lab/size_law/check/cc3/. About 3 minutes.
# usage: tmux new -d -s cc3 "bash ${DINO_WORK:?set DINO_WORK}/results/lab/size_law/run_cc3_check.sh 2>&1 | tee ${DINO_WORK:?set DINO_WORK}/runs/lab/size_law/check/cc3/run_cc3_check.log"
ROOT=${DINO_WORK:?set DINO_WORK}
O=$ROOT/runs/lab/size_law/check/cc3
mkdir -p $O
cd $ROOT/thread0 && . repro/env.sh > /dev/null
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} MKL_NUM_THREADS=${OMP_NUM_THREADS:-8} OMP_WAIT_POLICY=PASSIVE CUDA_VISIBLE_DEVICES=
say() { echo "[$(date -u +%FT%TZ)] $*"; }
say "DINO_TRAIN=$DINO_TRAIN"
say "eval2 sha256 $(sha256sum repro/eval/cloth_size_eval2.py | cut -c1-64)"
say "eval3 sha256 $(sha256sum repro/eval/cloth_size_eval3.py | cut -c1-64)"
say "checkpoint sha256 $(sha256sum $DINO_TRAIN/outputs/train_cloth_sim_h1f5/checkpoints/model_15.pth | cut -c1-64)"
M=ind_s0_e15=train_cloth_sim_h1f5:15
for v in old new0 new4; do rm -f $O/$v.npz; done
say "eval2 (old)"
python repro/eval/cloth_size_eval2.py $O/old.npz --models $M --sizes a026 --max_eps 5 --device cpu > $O/old.log 2>&1; echo "rc $?" | tee -a $O/old.log | tail -n 1
say "eval3 --start_step 0"
python repro/eval/cloth_size_eval3.py $O/new0.npz --models $M --sizes a026 --max_eps 5 --device cpu --start_step 0 > $O/new0.log 2>&1; echo "rc $?" | tee -a $O/new0.log | tail -n 1
say "eval3 --start_step 4"
python repro/eval/cloth_size_eval3.py $O/new4.npz --models $M --sizes a026 --max_eps 5 --device cpu --start_step 4 > $O/new4.log 2>&1; echo "rc $?" | tee -a $O/new4.log | tail -n 1
say "check_cc3.py"
python $ROOT/results/lab/size_law/check_cc3.py --old $O/old.npz --new0 $O/new0.npz --new4 $O/new4.npz --out $O/check_cc3.json
echo "rc $?"
