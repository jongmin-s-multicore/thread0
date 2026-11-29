#!/bin/bash
# K6 chain for one input, arm and seed (notes/lehami.md "## K6"; Coder 2026-11-29). Run in tmux on one GPU, e.g.
#   tmux new -d -s k6-clsA0 'CUDA_VISIBLE_DEVICES=0 bash $DINO_WORK/results/lehami_phyworld/chain_k6.sh cls A 0 2>&1 | tee -a $DINO_WORK/runs/lehami_phyworld/chain_k6_cls_A0.log'
# args: INPUT (cls | patchmean) ARM (A | B) SEED (0 | 1). Steps (a step whose output exists is skipped):
#   (1) the real-frame readout of the input feature alone (k6_k0.py --input-only, once per input), (2) bench 200 steps (stop when the run would take more than
#   LH_MAX_HOURS hours, default 2), (3) training (train_k6.py, --resume when last.pt exists), (4) evaluation of steps 30,000 and 61,170 (eval_k6.py),
#   (5) K0 readout of q and of the input feature at both steps (k6_k0.py), (6) CHAIN_DONE.
# The report (CPU, after the runs): CUDA_VISIBLE_DEVICES= le-wm/.venv/bin/python -I results/lehami_phyworld/k6_report.py --out results/lehami_phyworld/k6_report
set -euo pipefail
INP=$1; ARM=$2; SEED=$3
case $INP in cls) TAG=cls ;; patchmean) TAG=mean ;; *) echo "input must be cls or patchmean"; exit 2 ;; esac
R=${LH_ROOT:-$DINO_WORK}
D=$R/results/lehami_phyworld
PY=$R/le-wm/.venv/bin/python
NAME=k6_${TAG}_arm${ARM}_s${SEED}
RUN=$R/train_runs/lehami_phyworld/$NAME
LOG=$R/runs/lehami_phyworld/$NAME
K0=$R/runs/lehami_phyworld/k6_k0
MAXH=${LH_MAX_HOURS:-2}
mkdir -p $LOG $K0
echo "chain $NAME start $(date -u +%FT%TZ) GPU ${CUDA_VISIBLE_DEVICES:-?}"
[ -f $K0/k0_K6input_$TAG.json ] || $PY -I $D/k6_k0.py --out $K0 --input-only $INP
if [ ! -f $RUN/TRAIN_DONE ]; then
  if [ ! -f $LOG/bench.json ]; then
    $PY -I $D/train_k6.py --input $INP --arm $ARM --seed $SEED --bench 200 --bench-out $LOG/bench.json
  fi
  H=$($PY -I -c "import json; print(json.load(open('$LOG/bench.json'))['hours_for_run'])")
  if $PY -I -c "import sys; sys.exit(0 if float('$H') <= float('$MAXH') else 1)"; then :; else
    echo "bench: $H h > $MAXH h, stop (Lab approves a longer run with LH_MAX_HOURS)"; exit 3
  fi
  RES=""; [ -f $RUN/last.pt ] && RES="--resume"
  $PY -I $D/train_k6.py --input $INP --arm $ARM --seed $SEED $RES
fi
for S in 30000 61170; do
  [ -f $LOG/eval_step$S/eval_step${S}_cf.json ] || $PY -I $D/eval_k6.py $RUN $RUN/weights_step$S.pt $LOG/eval_step$S --tag step$S > $LOG/eval_step$S.log 2>&1
done
$PY -I $D/k6_k0.py --out $K0 --ckpt K6_${TAG}${ARM}${SEED}_30000 $RUN $RUN/weights_step30000.pt --ckpt K6_${TAG}${ARM}${SEED}_61170 $RUN $RUN/weights_step61170.pt > $LOG/k0.log 2>&1
date -u +%FT%TZ > $LOG/CHAIN_DONE
echo "chain $NAME done $(date -u +%FT%TZ)"
