#!/bin/bash
# Stage 0 of the cloth multisize experiment (design 20261112_cloth_multisize, section 10; request C4). No training. Coder, 2026-11-12.
#   0a  selftest of the measures (CPU, seconds)
#   0b  merge the ep10 states of the six seed-1 and seed-2 mixed runs into evaluation-format checkpoints (repro/colab/ckpt_tools.py merge, as post_seeds.sh does for
#       ep15) and check them (merge_check.py, PC5). CPU, minutes. Writes train_runs/outputs/<run>/checkpoints/model_10.pth (new files).
#   0c  the PC1 comparison first (models s0_e15 and a026a248_s1_e15, nine sizes, 10 episodes, with ahead5; check_eval.py old and new; the chain stops when a cell on
#       the same GPU type differs), then the four evaluation parts, one per arm with six models each (ep10 and ep15 of the three seeds), nine sizes, 100 episodes,
#       without ahead5. GPU jobs: ms_eval0_pc1, ms_eval0_<arm>, each within 2 h by the estimate of design section 10.
#   0d  values: check_eval.py new and old on the parts (PC2, PC7 cells), analyze_ms.py stage0 (values/stage0.json, tables_stage0.md, tables_stage0_cells.json)
# Every step is logged with its rc; steps.txt lists "<step> <rc> <seconds>"; the marker STAGE0_DONE (or STAGE0_FAILED) is in <out>/stage0/.
#
# usage (from the work root; the GPU steps need a GPU that nobody else uses, or the queue):
#   tmux new -d -s ms-stage0 "env -i HOME=$HOME PATH=/usr/local/bin:/usr/bin:/bin LANG=C.UTF-8 bash results/lab/cloth_multisize/run_stage0.sh 2>&1 | tee -a runs/lab/cloth_multisize/stage0.log"
# Environment variables (all optional):
#   MS_MODE      direct (default: the chain runs the GPU jobs one after the other, on the GPU MS_GPU) or queue (submit.sh, wait for runs/lab/gpuq/<id>.rc)
#   MS_GPU       CUDA_VISIBLE_DEVICES of the GPU jobs in direct mode      MS_NEED_MB  GPU memory declared to the queue (default 20000)
#   MS_DEVICE    cuda (default) or cpu          MS_MAX_EPS  first N episodes of every size in the parts (default all 100)       MS_SIZES  comma list of sizes (default all nine)
#   MS_SMOKE=1   small run for the check of the chain: models s0_e15 and a026a248_s1_e15 only, one part, 2 episodes, sizes ind and a248, on the CPU; the merge of 0b goes to
#                a scratch checkpoint folder. It needs MS_OUT, MS_RESULTS and MS_CKPT_BASE set to scratch folders (the chain refuses to run otherwise).
#   MS_OUT (default runs/lab/cloth_multisize), MS_RESULTS (default results/lab/cloth_multisize), MS_CKPT_BASE (default $DINO_TRAIN)
STAGE=stage0
. ${DINO_WORK:?set DINO_WORK}/results/lab/cloth_multisize/ms_chain_lib.sh
SMOKE=${MS_SMOKE:-0}
if [ "$SMOKE" = 1 ]; then
  if [ -z "${MS_CKPT_BASE:-}" ] || [ "$MS_OUT" = "$ROOT/runs/lab/cloth_multisize" ] || [ "$MS_RESULTS" = "$RES" ]; then
    echo "MS_SMOKE=1 needs MS_OUT, MS_RESULTS and MS_CKPT_BASE set to scratch folders"; exit 2
  fi
  export MS_DEVICE=${MS_DEVICE:-cpu} MS_MAX_EPS=${MS_MAX_EPS:-2} MS_SIZES=${MS_SIZES:-ind,a248}
  export CUDA_VISIBLE_DEVICES=
fi
DEV=${MS_DEVICE:-cuda}; MAXEPS=${MS_MAX_EPS:-0}; SIZES=${MS_SIZES:-a026,a040,a060,a080,ind,a125,a160,a200,a248}
BASE=train_cloth_sim_h1f5; RUNS=$ROOT/runs/cloth_size
WRAP=$RES/run_ms_eval_v1.sh
chain_init
cd $ROOT/thread0 && . repro/env.sh > /dev/null; cd $ROOT
CKPT_BASE=${MS_CKPT_BASE:-$DINO_TRAIN}
EVAL=$DIR/eval; CHK=$DIR/check
eargs=(); [ "$MAXEPS" != 0 ] && eargs+=(--max_eps $MAXEPS)

# models of the four parts: ep10 and ep15 of the three seeds of one arm
m() { echo "$1_e10=$2:10,$1_e15=$2:15"; }
declare -A PART
PART[ind_only]="$(m s0 $BASE),$(m s1 ${BASE}_ind_s1),$(m s2 ${BASE}_ind_s2)"
PART[ind_a026]="$(m a026 ${BASE}_a026),$(m a026_s1 ${BASE}_a026_s1),$(m a026_s2 ${BASE}_a026_s2)"
PART[ind_a248]="$(m a248 ${BASE}_a248),$(m a248_s1 ${BASE}_a248_s1),$(m a248_s2 ${BASE}_a248_s2)"
PART[ref]="$(m a026a248 ${BASE}_a026a248),$(m a026a248_s1 ${BASE}_a026a248_s1),$(m a026a248_s2 ${BASE}_a026a248_s2)"
PARTS="ind_only ind_a026 ind_a248 ref"
PC1_MODELS="s0_e15=$BASE:15,a026a248_s1_e15=${BASE}_a026a248_s1:15"
PC1_EPS=10
if [ "$SMOKE" = 1 ]; then PART=([smoke]="$PC1_MODELS"); PARTS="smoke"; PC1_EPS=$MAXEPS; fi

selftest() { $LABPY $RES/selftest_ms.py $CHK/selftest_ms.json; }

prepare_scratch() {  # smoke only: a scratch checkpoint folder that links the real checkpoints and receives the merged model_10 files
  mkdir -p $CKPT_BASE/outputs; ln -sfn $DINO_TRAIN/outputs/$BASE $CKPT_BASE/outputs/$BASE
  for tag in a026 a248 a026a248; do for s in 1 2; do
    n=${BASE}_${tag}_s$s; mkdir -p $CKPT_BASE/outputs/$n/checkpoints
    ln -sfn $DINO_TRAIN/outputs/$n/checkpoints/model_15.pth $CKPT_BASE/outputs/$n/checkpoints/model_15.pth; ln -sfn $DINO_TRAIN/outputs/$n/hydra.yaml $CKPT_BASE/outputs/$n/hydra.yaml
  done; done
}

merges() {
  [ "$SMOKE" = 1 ] && prepare_scratch
  cd $ROOT/thread0 || return 1
  local spec s n
  for spec in "b a026" "c a248" "d a026a248"; do
    set -- $spec
    for s in 1 2; do
      n=${BASE}_$2_s$s
      python repro/colab/ckpt_tools.py merge $CKPT_BASE $BASE $RUNS/$1_s12/out/${n}_ep10.pt $n 2>&1 | grep "^wrote" || return 1
    done
  done
  python $RES/merge_check.py --ckpt_base $CKPT_BASE --runs_dir $RUNS --out $CHK/merge_check.json
}

pc1_eval() { queue_job ms_eval0_pc1 $EVAL/pc1.rc bash $WRAP $EVAL/pc1.npz "$PC1_MODELS" --sizes $SIZES --max_eps $PC1_EPS --device $DEV; }
pc1_check() {
  $LABPY $RES/check_eval.py new $EVAL/pc1.npz --out $CHK/pc1_new.json || return 1
  $LABPY $RES/check_eval.py old $EVAL/pc1.npz --out $CHK/pc1_old.json; local rc=$?
  [ $rc = 3 ] && { say "PC1-b aggregates of a size made on another GPU type differ by more than 2e-4: listed in pc1_old.json, not a stop (Engineer PC1-b)"; return 0; }
  return $rc
}

eval_part() { queue_job ms_eval0_$1 $EVAL/part_$1.rc bash $WRAP $EVAL/part_$1.npz "${PART[$1]}" --sizes $SIZES --no_ahead5 "${eargs[@]}" --device $DEV; }

values() {
  local files=""; for p in $PARTS; do files="$files $EVAL/part_$p.npz"; done
  for p in $PARTS; do [ "$(cat $EVAL/part_$p.rc 2>/dev/null)" = 0 ] || { say "part $p has no rc 0"; return 1; }; done
  $LABPY $RES/check_eval.py new $files --out $CHK/new_keys.json || return 1
  $LABPY $RES/check_eval.py old $files --out $CHK/old_keys_cells.json; local rc=$?; [ $rc = 0 ] || [ $rc = 3 ] || return $rc
  $LABPY $RES/analyze_ms.py stage0 $files --out_dir $MS_RESULTS --train_logs $RUNS
}

step 0a_selftest selftest
step 0b_merge_ep10 merges
step 0c_pc1_eval pc1_eval
step 0c_pc1_check pc1_check
for p in $PARTS; do step 0c_eval_$p eval_part $p; done
step 0d_values values
chain_done
