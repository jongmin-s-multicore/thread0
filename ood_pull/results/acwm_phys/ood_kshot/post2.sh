#!/bin/bash
# k=25 재학습과 k=16 seed 1 이 끝난 뒤 모든 모델을 다시 비교한다 (post.sh 와 같고 모델 목록만 다르다).
ROOT=${DINO_WORK:?set DINO_WORK}
R=$ROOT/runs/ood_kshot; RES=$ROOT/results/acwm_phys/ood_kshot
MODELS=orig,ctrl,small,prev,large,large_s1,kshot1,kshot2,kshot4,kshot8,kshot16,kshot4_s1,kshot16_s1,kshot25
cd $ROOT/thread0 && source repro/env.sh
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE
CUDA_VISIBLE_DEVICES=1 python $RES/curves.py $RES/curves.npz --models $MODELS > $R/curves2.log 2>&1 || { echo "FAILED curves" | tee $R/POST2_FAILED; exit 1; }
python3 -I $RES/analyze_k.py $RES/curves.npz $RES > $R/analyze2.log 2>&1 || { echo "FAILED analyze" | tee $R/POST2_FAILED; exit 1; }
python3 -I $RES/make_fig_k.py $RES/kshot.json $RES >> $R/analyze2.log 2>&1 || { echo "FAILED figure" | tee $R/POST2_FAILED; exit 1; }
echo "POST2 DONE $(date -u +%FT%TZ)" | tee $R/POST2_DONE
