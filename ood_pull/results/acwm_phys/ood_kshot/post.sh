#!/bin/bash
# run.sh 의 학습 (k = 1, 2, 4, 8, 16) 이 모두 끝나면 모델을 같은 episode 에서 rollout 으로 비교한다.
# usage: tmux new-window -t ood_kshot -n post "env -i HOME=$HOME PATH=/usr/local/bin:/usr/bin:/bin bash <this> 2>&1 | tee runs/ood_kshot/post.log"
ROOT=${DINO_WORK:?set DINO_WORK}
R=$ROOT/runs/ood_kshot; RES=$ROOT/results/acwm_phys/ood_kshot
KS="1 2 4 8 16 4_s1"
finished() { [ -f $R/k$1/DONE ] || [ -f $R/k$1/FAILED ]; }
all_finished() { for k in $KS; do finished $k || return 1; done; }
until all_finished; do sleep 20; done
MODELS=orig,ctrl,small,prev,large,large_s1
for k in $KS; do [ -f $R/k$k/DONE ] && MODELS=$MODELS,kshot$k; done  # 4_s1 -> kshot4_s1
echo "[$(date -u +%T)] all runs finished, comparing: $MODELS"
cd $ROOT/thread0 && source repro/env.sh
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE
CUDA_VISIBLE_DEVICES=1 python $RES/curves.py $RES/curves.npz --models $MODELS > $R/curves.log 2>&1 || { echo "FAILED curves" | tee $R/POST_FAILED; exit 1; }
python3 -I $RES/analyze_k.py $RES/curves.npz $RES > $R/analyze.log 2>&1 || { echo "FAILED analyze" | tee $R/POST_FAILED; exit 1; }
python3 -I $RES/make_fig_k.py $RES/kshot.json $RES >> $R/analyze.log 2>&1 || { echo "FAILED figure" | tee $R/POST_FAILED; exit 1; }
echo "POST DONE $(date -u +%FT%TZ)" | tee $R/POST_DONE
