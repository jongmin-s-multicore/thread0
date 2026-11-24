#!/bin/bash
# Cloth-size experiment, after the training runs (tools/colab/clothsize: L4 drivers and local runs, markers in runs/cloth_size/<job>/).
#   stage 1 (dec, a0, a1, a2 done): base model train_cloth_sim_h1f5 = predictor of a0 (ind only, seed 0) + decoder of dec (ckpt_tools build),
#           ind-only seeds 1 and 2 merged with the same decoder; evaluation on the nine test sizes; tables and figures   -> POST1_DONE
#   stage 2 (b, c, d done): the three mixed models merged and evaluated on the same episodes; tables and figures for all six -> POST_DONE
# usage: tmux new -d -s cs-post "env -i HOME=$HOME PATH=/usr/local/bin:/usr/bin:/bin bash results/cloth_sim_exp/post.sh 2>&1 | tee runs/cloth_size/post.log"
ROOT=${DINO_WORK:?set DINO_WORK}; R=$ROOT/runs/cloth_size; RES=$ROOT/results/cloth_sim_exp
cd $ROOT/thread0 && source repro/env.sh > /dev/null
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE
SLIM=$R/slim/cloth_sim_slim.pt; BASE=train_cloth_sim_h1f5
say() { echo "[$(date -u +%T)] $*"; }
fail() { say "FAILED: $*"; echo "$* $(date -u +%FT%TZ)" > $R/POST_FAILED; exit 1; }
finished() { [ -f $R/$1/DRIVER_DONE ] || [ -f $R/$1/FAILED ]; }
ok() { [ -f $R/$1/DRIVER_DONE ] && [ "$(cut -d' ' -f1 $R/$1/DRIVER_DONE)" = 0 ]; }
rm -f $R/POST_FAILED
SIZES1="a026,a040,a060,a080,ind"; SIZES2="a125,a160,a200,a248"

evaluate() {  # evaluate <out prefix> <models>: the nine sizes in two processes (one per GPU), then one npz
  CUDA_VISIBLE_DEVICES=1 python repro/eval/cloth_size_eval.py $1_p1.npz --models $2 --sizes $SIZES1 > $1_p1.log 2>&1 &
  local p1=$!
  CUDA_VISIBLE_DEVICES=0 python repro/eval/cloth_size_eval.py $1_p2.npz --models $2 --sizes $SIZES2 > $1_p2.log 2>&1
  local rc2=$?
  wait $p1; local rc1=$?
  [ $rc1 = 0 ] && [ $rc2 = 0 ] || return 1
  python3 -I $RES/merge_npz.py $1.npz $1_p1.npz $1_p2.npz
}

# ---------------- stage 1
if [ ! -f $R/POST1_DONE ]; then
  until finished dec && finished a0 && finished a1 && finished a2; do sleep 30; done
  for j in dec a0 a1 a2; do ok $j || fail "job $j did not finish cleanly ($(cat $R/$j/DRIVER_DONE $R/$j/FAILED 2>/dev/null))"; done
  say "stage 1: dec, a0, a1, a2 done"
  DEC=$R/dec/out/${BASE}_dec_dec_best.pt
  [ -f $DEC ] || fail "no decoder weights $DEC"
  for e in 5 10 15; do
    python repro/colab/ckpt_tools.py build $SLIM $R/a0/out/${BASE}_ind_s0_ep$e.pt $DEC $DINO_TRAIN $BASE 2>&1 | grep "^wrote" || fail "build ep$e"
  done
  cp $DINO_TRAIN/outputs/$BASE/checkpoints/model_15.pth $DINO_TRAIN/outputs/$BASE/checkpoints/model_latest.pth
  for j in a1 a2; do
    tag=$(python3 -c "import json; print(json.load(open('$ROOT/tools/colab/clothsize/jobs.json'))['jobs']['$j']['args'].split('--tag ')[1].split()[0])")
    for e in 5 10 15; do
      python repro/colab/ckpt_tools.py merge $DINO_TRAIN $BASE $R/$j/out/${BASE}_${tag}_ep$e.pt ${BASE}_$tag 2>&1 | grep "^wrote" || fail "merge $j ep$e"
    done
  done
  say "checkpoints built, evaluating the ind-only models"
  evaluate $RES/eval_ind "s0=$BASE:15,s1=${BASE}_ind_s1:15,s2=${BASE}_ind_s2:15" || fail "evaluation (stage 1)"
  python3 -I $RES/analyze.py $RES/eval_ind.npz $RES $R > $R/analyze1.log 2>&1 || fail "analysis (stage 1)"
  python3 -I $RES/make_fig.py $RES/results.json $RES >> $R/analyze1.log 2>&1 || fail "figures (stage 1)"
  echo "$(date -u +%FT%TZ)" > $R/POST1_DONE
  say "POST1 DONE"
fi

# ---------------- stage 2
until finished b && finished c && finished d; do sleep 30; done
for j in b c d; do ok $j || fail "job $j did not finish cleanly ($(cat $R/$j/DRIVER_DONE $R/$j/FAILED 2>/dev/null))"; done
say "stage 2: b, c, d done"
for j in b c d; do
  tag=$(python3 -c "import json; print(json.load(open('$ROOT/tools/colab/clothsize/jobs.json'))['jobs']['$j']['args'].split('--tag ')[1].split()[0])")
  for e in 5 10 15; do
    python repro/colab/ckpt_tools.py merge $DINO_TRAIN $BASE $R/$j/out/${BASE}_${tag}_ep$e.pt ${BASE}_$tag 2>&1 | grep "^wrote" || fail "merge $j ep$e"
  done
done
evaluate $RES/eval_mix "a026=${BASE}_a026:15,a248=${BASE}_a248:15,a026a248=${BASE}_a026a248:15" || fail "evaluation (stage 2)"
python3 -I $RES/merge_npz.py $RES/eval_all.npz $RES/eval_ind.npz $RES/eval_mix.npz || fail "merge of the two evaluations"
python3 -I $RES/analyze.py $RES/eval_all.npz $RES $R > $R/analyze2.log 2>&1 || fail "analysis (stage 2)"
python3 -I $RES/make_fig.py $RES/results.json $RES >> $R/analyze2.log 2>&1 || fail "figures (stage 2)"
echo "$(date -u +%FT%TZ)" > $R/POST_DONE
say "POST DONE"
