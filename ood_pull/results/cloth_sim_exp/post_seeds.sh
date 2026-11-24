#!/bin/bash
# Cloth-size experiment, seeds 1 and 2 of the mixed runs (tools/colab/clothsize/local_multi.sh, markers runs/cloth_size/<job>_s12/).
# After all three pairs: put each epoch-15 predictor into a checkpoint with the shared decoder (ckpt_tools merge), evaluate the six
# models on the nine test sizes (same episodes as eval_all.npz), join the two evaluations, tables and figures with three runs per
# configuration (analyze_seeds.py, make_fig_seeds.py).   -> runs/cloth_size/POST_SEEDS_DONE
# usage: tmux new -d -s cs-post-seeds "env -i HOME=$HOME PATH=/usr/local/bin:/usr/bin:/bin bash results/cloth_sim_exp/post_seeds.sh 2>&1 | tee runs/cloth_size/post_seeds.log"
ROOT=${DINO_WORK:?set DINO_WORK}; R=$ROOT/runs/cloth_size; RES=$ROOT/results/cloth_sim_exp
cd $ROOT/thread0 && source repro/env.sh > /dev/null
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE
BASE=train_cloth_sim_h1f5
say() { echo "[$(date -u +%T)] $*"; }
fail() { say "FAILED: $*"; echo "$* $(date -u +%FT%TZ)" > $R/POST_SEEDS_FAILED; exit 1; }
rm -f $R/POST_SEEDS_FAILED
until [ -f $R/seeds_ALL_DONE ]; do sleep 30; done
for j in b c d; do [ "$(cut -d' ' -f1 $R/${j}_s12/DRIVER_DONE 2>/dev/null)" = 0 ] || fail "pair $j did not finish cleanly"; done
say "seed runs done, merging"
MODELS=""
for spec in "b a026" "c a248" "d a026a248"; do
  set -- $spec
  for s in 1 2; do
    python repro/colab/ckpt_tools.py merge $DINO_TRAIN $BASE $R/$1_s12/out/${BASE}_$2_s${s}_ep15.pt ${BASE}_$2_s$s 2>&1 | grep "^wrote" || fail "merge $2 s$s"
    MODELS="$MODELS,$2_s$s=${BASE}_$2_s$s:15"
  done
done
MODELS=${MODELS#,}
say "evaluating $MODELS"
CUDA_VISIBLE_DEVICES=1 python repro/eval/cloth_size_eval.py $RES/eval_seeds_p1.npz --models $MODELS --sizes a026,a040,a060,a080,ind > $RES/eval_seeds_p1.log 2>&1 &
P1=$!
CUDA_VISIBLE_DEVICES=0 python repro/eval/cloth_size_eval.py $RES/eval_seeds_p2.npz --models $MODELS --sizes a125,a160,a200,a248 > $RES/eval_seeds_p2.log 2>&1 || fail "evaluation part 2"
wait $P1 || fail "evaluation part 1"
python3 -I $RES/merge_npz.py $RES/eval_seeds.npz $RES/eval_seeds_p1.npz $RES/eval_seeds_p2.npz || fail "merge of the parts"
python3 -I $RES/merge_npz.py $RES/eval_all_seeds.npz $RES/eval_all.npz $RES/eval_seeds.npz || fail "merge with eval_all"
python3 -I $RES/analyze_seeds.py $RES/eval_all_seeds.npz $RES $R > $R/analyze_seeds.log 2>&1 || fail "analysis"
python3 -I $RES/make_fig_seeds.py $RES/results_seeds.json $RES >> $R/analyze_seeds.log 2>&1 || fail "figures"
echo "$(date -u +%FT%TZ)" > $R/POST_SEEDS_DONE
say "POST SEEDS DONE"
