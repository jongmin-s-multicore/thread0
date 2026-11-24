#!/bin/bash
# Evaluation chain of test B (design 20261112_cloth_mid4_seeds03, 10 B2 and 11 CB2): mid4 seeds 0 and 3 after their training. A new file; run_stage2.sh is not changed. Coder, 2026-11-12.
#   b2a  preconditions: the training chain is done (train/TRAIN_DONE, DRIVER_DONE_s0 and _s3 with rc 0), the training states <model>_mid4_s<seed>_ep{10,14,15}.pt exist, the base model checkpoint exists,
#        cloth_size_eval2.py has the sha256 of Stage 2 (55be0000...), run_ms_eval_v1.sh exists
#   b2b  merge the ep10, ep14 and ep15 states of both seeds into evaluation-format checkpoints (repro/colab/ckpt_tools.py merge, unchanged). CPU, minutes.
#        Writes train_runs/outputs/train_cloth_sim_h1f5_mid4_s0 and _s3 (new folders; no existing checkpoint is touched).
#   b2c  merge_check_b.py: trained tensors equal the training state bit by bit, frozen tensors equal the base model, epoch, names (the PC5 check of the multisize test)
#   b2d  evaluation part b03: six models (mid4_s0_e10, _e14, _e15, mid4_s3_e10, _e14, _e15), the nine sizes of cloth_sim, 100 episodes, without ahead5, with the unchanged cloth_size_eval2.py
#        through run_ms_eval_v1.sh. One GPU job (about 32-36 minutes), GPU 1 (RTX 3090, as the training and Stage 0).
#   b2e  check_eval.py new (the keys of Appendix A.2, PC2 of the multisize test) and check_complete_b.py (labels, nine sizes, 100 episodes, the same episode names as Stage 0, GPU name, checkpoint table, rc)
#   b2f  the values (CB3, CPU, seconds): analyze_b.py -> values/b.json, tables_b.md (the same step as run_values_b.sh; Hardware's request of 2026-11-12: merge, evaluation and values in one chain)
#   b2g  the self test of analyze_b.py
# Output: runs/lab/cloth_mid4_seeds03/beval/eval/part_b03.npz (+ .rc, .log), beval/check/*.json, values/b.json, tables_b.md. Every step is logged with its rc; steps.txt lists "<step> <rc> <seconds>"; the marker
# BEVAL_DONE (or BEVAL_FAILED) is in runs/lab/cloth_mid4_seeds03/beval/. run_values_b.sh runs the values step alone.
# GPU: MS_GPU, else the CUDA_VISIBLE_DEVICES of the lab queue, else 1 (the GPU of test B). At the start the chain waits up to AO_WAIT_S (3600 s) for 4,000 MiB of GPU memory and 8 GB of RAM.
# usage: tmux new -d -s b3-eval "env -i HOME=$HOME PATH=/usr/local/bin:/usr/bin:/bin LANG=C.UTF-8 MS_GPU=1 bash results/lab/cloth_mid4_seeds03/run_eval_b.sh 2>&1 | tee -a runs/lab/cloth_mid4_seeds03/beval.log"
#   Environment variables as in run_stage0.sh: MS_MODE (direct or queue), MS_GPU, MS_DEVICE, MS_MAX_EPS, MS_SIZES; MS_OUT (default runs/lab/cloth_mid4_seeds03), MS_RESULTS (default results/lab/cloth_mid4_seeds03).
#   MS_TRAIN_OUT: the folder of the training states (default $MS_OUT/train/out). MS_DRY=1 prints the commands and ends.
STAGE=beval
export MS_OUT=${MS_OUT:-${DINO_WORK:?set DINO_WORK}/runs/lab/cloth_mid4_seeds03}
export MS_RESULTS=${MS_RESULTS:-${DINO_WORK:?set DINO_WORK}/results/lab/cloth_mid4_seeds03}
. ${DINO_WORK:?set DINO_WORK}/results/lab/cloth_multisize/ms_chain_lib.sh
RESB=$ROOT/results/lab/cloth_mid4_seeds03
DEV=${MS_DEVICE:-cuda}; MAXEPS=${MS_MAX_EPS:-0}; SIZES=${MS_SIZES:-a026,a040,a060,a080,ind,a125,a160,a200,a248}
BASE=train_cloth_sim_h1f5
. ${DINO_WORK:?set DINO_WORK}/results/lab/cloth_action_ood/wait_resources.sh
export MS_GPU=${MS_GPU:-${CUDA_VISIBLE_DEVICES:-1}}
TRAIN=$MS_OUT/train; TRAIN_OUT=${MS_TRAIN_OUT:-$TRAIN/out}
WRAP=$RES/run_ms_eval_v1.sh
m3() { echo "mid4_s$1_e10=${BASE}_mid4_s$1:10,mid4_s$1_e14=${BASE}_mid4_s$1:14,mid4_s$1_e15=${BASE}_mid4_s$1:15"; }
MODELS="$(m3 0),$(m3 3)"
eargs=(); [ "$MAXEPS" != 0 ] && eargs+=(--max_eps $MAXEPS)
if [ "${MS_DRY:-0}" = 1 ]; then
  echo "MS_DRY=1, nothing is started. Steps: b2a_preconditions, b2b_merge (ckpt_tools.py merge x 6), b2c_merge_check, b2d_eval, b2e_checks, b2f_values, b2g_selftest"
  echo "evaluation: bash $WRAP $MS_OUT/beval/eval/part_b03.npz \"$MODELS\" --sizes $SIZES --no_ahead5 ${eargs[*]} --device $DEV   (GPU MS_GPU=${MS_GPU-unset}, MS_MODE=${MS_MODE:-direct})"
  exit 0
fi
chain_init
cd $ROOT/thread0 && . repro/env.sh > /dev/null; cd $ROOT
EVAL=$DIR/eval; CHK=$DIR/check

preconditions() {
  local ok=0 s e
  wait_resources "${MS_GPU%%,*}" 4000 8 || ok=1
  [ -f $TRAIN/TRAIN_DONE ] || { say "the training chain is not done ($TRAIN/TRAIN_DONE)"; ok=1; }
  for s in 0 3; do
    [ "$(cut -d' ' -f1 $TRAIN/DRIVER_DONE_s$s 2>/dev/null)" = 0 ] || { say "seed $s: DRIVER_DONE_s$s has no rc 0"; ok=1; }
    for e in 10 14 15; do [ -f $TRAIN_OUT/${BASE}_mid4_s${s}_ep$e.pt ] || { say "missing training state mid4 s$s ep$e in $TRAIN_OUT"; ok=1; }; done
  done
  [ -f $DINO_TRAIN/outputs/$BASE/checkpoints/model_latest.pth ] || { say "missing the base model checkpoint"; ok=1; }
  sha256sum $ROOT/thread0/repro/eval/cloth_size_eval2.py | grep -q '^55be0000' || { say "cloth_size_eval2.py is not the file of Stage 2 (55be0000...)"; ok=1; }
  [ -f $WRAP ] || { say "missing $WRAP"; ok=1; }
  return $ok
}
merges() {
  cd $ROOT/thread0 || return 1
  local s e
  for s in 0 3; do for e in 10 14 15; do
    python repro/colab/ckpt_tools.py merge $DINO_TRAIN $BASE $TRAIN_OUT/${BASE}_mid4_s${s}_ep$e.pt ${BASE}_mid4_s$s 2>&1 | grep "^wrote" || return 1
  done; done
}
merge_check() { cd $ROOT/thread0 && python $RESB/merge_check_b.py --ckpt_base $DINO_TRAIN --train_out $TRAIN_OUT --out $CHK/merge_check_b.json; }
eval_b() { queue_job ms_eval_b3 $EVAL/part_b03.rc bash $WRAP $EVAL/part_b03.npz "$MODELS" --sizes $SIZES --no_ahead5 "${eargs[@]}" --device $DEV; }
checks() {
  [ "$(cat $EVAL/part_b03.rc 2>/dev/null)" = 0 ] || { say "part b03 has no rc 0"; return 1; }
  $LABPY $RES/check_eval.py new $EVAL/part_b03.npz --out $CHK/new_keys.json || return 1
  local extra=(); [ "$MAXEPS" != 0 ] && extra+=(--max_eps $MAXEPS)
  $LABPY $RESB/check_complete_b.py $EVAL/part_b03.npz --rc $EVAL/part_b03.rc --out $CHK/complete_b.json "${extra[@]}"
}
values() { $LABPY $RESB/analyze_b.py --b_part $EVAL/part_b03.npz --out_dir $MS_RESULTS --train_dir $TRAIN > $CHK/analyze_b.log 2>&1; local rc=$?; tail -n 2 $CHK/analyze_b.log | cut -c1-300; return $rc; }
selftest() { $LABPY $RESB/analyze_b.py --selftest > $CHK/selftest_b.log 2>&1; local rc=$?; tail -n 1 $CHK/selftest_b.log; return $rc; }
step b2a_preconditions preconditions
step b2b_merge merges
step b2c_merge_check merge_check
step b2d_eval eval_b
step b2e_checks checks
step b2f_values values
step b2g_selftest selftest
chain_done
