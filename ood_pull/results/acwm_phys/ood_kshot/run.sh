#!/bin/bash
# Cloth Move: InD + larger 25 에 smaller 를 k 개 섞어 학습하고, 학습에 없던 smaller (홀수 25) 의 정확도가 k 에 따라 얼마나 오르는지 본다.
#   학습 episode: InD 1,800 + OoD larger 25 (짝수 번호) + OoD smaller k 개 (번호가 작은 짝수부터: 00000, 00002, ...). seed 0.
#   k = 0 은 results/acwm_phys/ood_large 의 large (seed 0, 1), k = 25 는 results/acwm_phys/ood_small 의 prev (smaller 25 + larger 25) 이다.
# 설정은 ood_small, ood_large 와 같다: predictor_long.py --from_scratch, 15 epoch, batch 24, TF32 + bfloat16 autocast.
#
# usage: bash run.sh <k> <gpu>      (TOKENS_CPU=1: DINOv2 token 을 RAM 에 둔다, GPU 를 다른 작업과 나눠 쓸 때)
K=$1; G=$2
SEED=${SEED:-0}; SUF=""; [ "$SEED" != 0 ] && SUF="_s$SEED"   # SEED=1 trains a replicate (model kshot<k>_s1, runs/ood_kshot/k<k>_s1)
ROOT=${DINO_WORK:?set DINO_WORK}
mkdir -p $ROOT/runs/ood_kshot && { mkdir $ROOT/runs/ood_kshot/lock$K$SUF 2>/dev/null || { echo "k=$K$SUF was started elsewhere, skipping"; exit 0; }; }   # one start per k (lane.sh and a manual start do not collide)
OUT=$ROOT/runs/ood_kshot/k$K$SUF; RES=$ROOT/results/acwm_phys/ood_kshot
mkdir -p $OUT $RES
cd $ROOT/thread0 && source repro/env.sh
TAG=kshot$K$SUF; NAME=train_cloth_h1f5_$TAG
RULE="larger:even,smaller:evenlt$((2 * K))"
EXTRA=""; [ -n "$TOKENS_CPU" ] && EXTRA="--tokens_cpu"
PREV=$ROOT/runs/colab_acwm_long/ood/train_cloth_h1f5_oodmix_split.json
export CUDA_VISIBLE_DEVICES=$G OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
fail() { echo "FAILED at $1 $(date -u +%FT%TZ)" | tee $OUT/FAILED; exit 1; }
echo "[$(date -u +%T)] k=$K seed $SEED on GPU $G: $NAME, extra_train=$RULE ${EXTRA:-}"

python $RES/train_k.py $ROOT/runs/colab_acwm_long/ood/cloth_slim_cfg.pt $DATASET_DIR/acwm_phys $OUT \
  --extra_split ood_test --extra_train $RULE --seed $SEED --workers 8 --tf32 --amp --epochs 5,10,15 --from_scratch --tag $TAG $EXTRA > $OUT/train.log 2>&1 || fail train
echo "[$(date -u +%T)] training done"

for e in 5 10 15; do
  python repro/colab/ckpt_tools.py merge $DINO_TRAIN train_cloth_h1f5 $OUT/${NAME}_ep$e.pt $NAME 2>&1 | grep "^wrote" || fail merge$e
done

# 이전 실험들의 평가와 같은 episode: InD test 100, OoD smaller 25 + larger 25 (홀수 번호). 이 모델에게 학습에 없던 것이다.
python repro/eval/trend_acwm_phys.py $DINO_TRAIN $NAME $RES/${TAG}_common25.json --epochs 5,10,15 --held_out $PREV 2>&1 | grep "^epoch\|Error\|Traceback"

echo "DONE $(date -u +%FT%TZ)" | tee $OUT/DONE
