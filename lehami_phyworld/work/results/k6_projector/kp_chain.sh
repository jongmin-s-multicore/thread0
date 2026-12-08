#!/bin/bash
# K6 projector arms: chain for one arm and seed (design results/lab/design/20261203_k6_projector/design.md 3, 10, 11.3, 12; Coder 2026-12-03). Run in tmux on GPU 1:
#   tmux new -d -s kp-REF0 'CUDA_VISIBLE_DEVICES=1 bash $DINO_WORK/results/k6_projector/kp_chain.sh REF 0 2>&1 | tee -a $DINO_WORK/runs/k6_projector/chain_REF0.log'
# args: ARM (REF | NP | NS | RP | LP) SEED (0 | 1). Steps (a step whose output exists is skipped):
#   (1) bench 200 steps (bench.json; stop when the run would take more than KP_MAX_HOURS hours, default 2), (2) training (kp_train.py, --resume when last.pt
#   exists), (3) divergence (11.3): when the training stops with NONFINITE, the folder is moved to <run>_div1 and the run starts again from step 0 once; when
#   it stops again, DIVERGED is written in the run folder and the chain ends (the report counts the seed as failing S, "학습 발산"), (4) evaluation of step
#   61,170 (kp_eval.py), (5) CHAIN_DONE.
# The report (CPU, after the ten runs): CUDA_VISIBLE_DEVICES= le-wm/.venv/bin/python -I results/k6_projector/kp_report.py
set -uo pipefail
ARM=$1; SEED=$2
case $ARM in REF|NP|NS|RP|LP) ;; *) echo "arm must be REF NP NS RP LP"; exit 2 ;; esac
R=${LH_ROOT:-$DINO_WORK}
D=$R/results/k6_projector
PY=$R/le-wm/.venv/bin/python
NAME=kp_${ARM}_s${SEED}
RUN=$R/train_runs/k6_projector/$NAME
LOG=$R/runs/k6_projector/$NAME
MAXH=${KP_MAX_HOURS:-2}
mkdir -p $LOG
echo "chain $NAME start $(date -u +%FT%TZ) GPU ${CUDA_VISIBLE_DEVICES:-?}"
if [ -e $RUN/DIVERGED ]; then echo "$RUN has DIVERGED: nothing to do"; exit 0; fi
if [ ! -e $RUN/TRAIN_DONE ]; then
  if [ ! -e $LOG/bench.json ]; then
    $PY -I $D/kp_train.py --kp-arm $ARM --seed $SEED --bench 200 --bench-out $LOG/bench.json || { echo "bench failed"; exit 4; }
  fi
  H=$($PY -I -c "import json; print(json.load(open('$LOG/bench.json'))['hours_for_run'])")
  if ! $PY -I -c "import sys; sys.exit(0 if float('$H') <= float('$MAXH') else 1)"; then
    echo "bench: $H h > $MAXH h, stop"; exit 3
  fi
  for TRY in 1 2; do
    RES=""; [ -e $RUN/last.pt ] && RES="--resume"
    $PY -I $D/kp_train.py --kp-arm $ARM --seed $SEED $RES
    RC=$?
    [ -e $RUN/TRAIN_DONE ] && break
    if [ -e $RUN/NONFINITE ]; then
      if [ $TRY = 1 ]; then
        if [ -e ${RUN}_div1 ]; then echo "${RUN}_div1 exists: stop"; exit 5; fi
        mv $RUN ${RUN}_div1
        echo "non-finite loss: moved to ${RUN}_div1, again from step 0 $(date -u +%FT%TZ)"
        continue
      fi
      date -u +%FT%TZ > $RUN/DIVERGED
      echo "non-finite loss twice: DIVERGED"
      date -u +%FT%TZ > $LOG/CHAIN_DONE
      exit 0
    fi
    echo "training stopped (rc $RC) without TRAIN_DONE or NONFINITE: stop"; exit 6
  done
  [ -e $RUN/TRAIN_DONE ] || { echo "no TRAIN_DONE after two tries: stop"; exit 7; }
fi
S=61170
if [ ! -e $LOG/eval_step$S/eval_step${S}_kp.json ]; then
  $PY -I $D/kp_eval.py $RUN $RUN/weights_step$S.pt $LOG/eval_step$S --tag step$S > $LOG/eval_step$S.log 2>&1 || { echo "evaluation failed (see $LOG/eval_step$S.log)"; exit 8; }
fi
date -u +%FT%TZ > $LOG/CHAIN_DONE
echo "chain $NAME done $(date -u +%FT%TZ)"
