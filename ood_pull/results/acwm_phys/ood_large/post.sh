#!/bin/bash
# run.sh 의 두 학습(large, large_s1)이 끝나면 여섯 모델(orig, ctrl, small, prev, large, large_s1)을 같은 에피소드에서 rollout 으로 비교한다.
# usage: tmux new-window -t ood_large -n post "env -i HOME=$HOME PATH=/usr/local/bin:/usr/bin:/bin bash <this> 2>&1 | tee runs/ood_large/post.log"
ROOT=${DINO_WORK:?set DINO_WORK}
R=$ROOT/runs/ood_large; RES=$ROOT/results/acwm_phys/ood_large
finished() { [ -f $R/$1/DONE ] || [ -f $R/$1/FAILED ]; }
until finished large && finished large_s1; do sleep 20; done
if [ -f $R/large/FAILED ] || [ -f $R/large_s1/FAILED ]; then echo "a training run failed, no comparison"; exit 1; fi
echo "[$(date -u +%T)] both runs done, comparing the models"
cd $ROOT/thread0 && source repro/env.sh
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE
CUDA_VISIBLE_DEVICES=0 python $RES/curves.py $RES/curves.npz > $R/curves.log 2>&1 || { echo "FAILED curves" | tee $R/POST_FAILED; exit 1; }
python3 -I $RES/analyze.py $RES/curves.npz $RES > $R/analyze.log 2>&1 || { echo "FAILED analyze" | tee $R/POST_FAILED; exit 1; }
python3 -I $RES/make_fig.py $RES/results.json $RES/fig_curves.png >> $R/analyze.log 2>&1 || { echo "FAILED figure" | tee $R/POST_FAILED; exit 1; }
echo "POST DONE $(date -u +%FT%TZ)" | tee $R/POST_DONE
