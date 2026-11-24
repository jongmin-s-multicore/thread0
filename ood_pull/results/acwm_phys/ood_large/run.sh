#!/bin/bash
# Cloth Move: 큰 천 + 중간 천(InD) 만 학습에 넣고 작은 천을 예측하는지 본다 (results/acwm_phys/ood_small 의 반대 방향).
#   large    : InD 1,800 + OoD larger 25 (짝수 번호). OoD smaller 50 개는 학습에 넣지 않는다. seed 0.
#   large_s1 : 같은 학습, seed 1 (초기값과 batch 순서만 다르다).
# 설정은 ood_small 과 같다: predictor_long.py --from_scratch, 15 epoch, batch 24, TF32 + bfloat16 autocast.
# InD 만 학습한 대조군(ctrl)은 ood_small 의 것을 쓴다 (train_cloth_h1f5_indctl, 같은 코드·정밀도·seed 0).
#
# GPU 를 다른 작업과 나눠 쓸 때는 TOKENS_CPU=1 을 붙인다 (22.7 GB 대신 약 3 GB). usage: tmux new -d -s ood_large -n large "env -i HOME=$HOME PATH=/usr/local/bin:/usr/bin:/bin bash <this> large 0 2>&1 | tee runs/ood_large/large.log"
#        tmux new-window -t ood_large -n large_s1 "env -i HOME=$HOME PATH=/usr/local/bin:/usr/bin:/bin bash <this> large_s1 1 2>&1 | tee runs/ood_large/large_s1.log"
V=$1; G=$2
ROOT=${DINO_WORK:?set DINO_WORK}
OUT=$ROOT/runs/ood_large/$V; RES=$ROOT/results/acwm_phys/ood_large
mkdir -p $OUT $RES
cd $ROOT/thread0 && source repro/env.sh
case $V in
  large)    TAG=oodlarge;    SEED=0 ;;
  large_s1) TAG=oodlarge_s1; SEED=1 ;;
  *) echo "unknown variant $V"; exit 2 ;;
esac
RULE=larger:even
EXTRA=""; [ -n "$TOKENS_CPU" ] && EXTRA="--tokens_cpu"   # TOKENS_CPU=1: DINOv2 tokens stay in RAM (GPU shared with other jobs)
NAME=train_cloth_h1f5_$TAG
PREV=$ROOT/runs/colab_acwm_long/ood/train_cloth_h1f5_oodmix_split.json
export CUDA_VISIBLE_DEVICES=$G OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
fail() { echo "FAILED at $1 $(date -u +%FT%TZ)" | tee $OUT/FAILED; exit 1; }
echo "[$(date -u +%T)] $V on GPU $G: $NAME, extra_train=$RULE, seed $SEED ${EXTRA:-}"

python repro/colab/predictor_long.py $ROOT/runs/colab_acwm_long/ood/cloth_slim_cfg.pt $DATASET_DIR/acwm_phys $OUT \
  --extra_split ood_test --extra_train $RULE --seed $SEED --workers 8 --tf32 --amp --epochs 5,10,15 --from_scratch --tag $TAG $EXTRA > $OUT/train.log 2>&1 || fail train
echo "[$(date -u +%T)] training done"

for e in 5 10 15; do
  python repro/colab/ckpt_tools.py merge $DINO_TRAIN train_cloth_h1f5 $OUT/${NAME}_ep$e.pt $NAME 2>&1 | grep "^wrote" || fail merge$e
done

# 이전 InD+OoD 실행의 평가와 같은 에피소드: InD test 100, OoD smaller 25 + larger 25 (홀수 번호)
python repro/eval/trend_acwm_phys.py $DINO_TRAIN $NAME $RES/${TAG}_common25.json --epochs 5,10,15 --held_out $PREV 2>&1 | grep "^epoch\|Error\|Traceback"
# 이 모델에게 학습에 없던 OoD 전부 (smaller 50 + larger 홀수 25)
python repro/eval/trend_acwm_phys.py $DINO_TRAIN $NAME $RES/${TAG}_own.json --epochs 5,10,15 --sets ood_test --held_out $OUT/${NAME}_split.json 2>&1 | grep "^epoch\|Error\|Traceback"

echo "DONE $(date -u +%FT%TZ)" | tee $OUT/DONE
