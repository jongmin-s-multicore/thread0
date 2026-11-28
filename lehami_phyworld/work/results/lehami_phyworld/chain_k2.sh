#!/usr/bin/env bash
# LH-P K2: one run of arm A, B or C that starts from the encoder of LeWM run1 (notes/lehami.md, "K2"). Everything else is LH-P's.
# Steps: (1) the step-0 check on this GPU (k2_check_step0.py: strict encoder transfer, other initial weights equal build_model, the CLS of the
# K2 encoder equals LeWM run1's on the same frames), the chain stops when it fails; (2) the bench of the three speeds and the 6-hour stop
# of chain_lehami.sh; (3) training with --init-encoder; (4) eval_lehami.py of the weights of step 30,000 and 61,170; (5) k0_readout.py (unchanged)
# on both checkpoints, on the same GPU as their evaluation (the K0 notes read a checkpoint on the GPU kind of its stored evaluation).
#   tmux new -d -s k2-A0 'CUDA_VISIBLE_DEVICES=0 bash results/lehami_phyworld/chain_k2.sh A 0 2>&1 | tee -a runs/lehami_phyworld/chain_k2_A0.log'
#   extra arguments go to train_lehami.py (e.g. --workers 6, --resume after an interruption)
# Writes train_runs/lehami_phyworld/k2_arm<A>_s<seed>/ (config.json with init_encoder, GPU and host; weights; log.jsonl; TRAIN_DONE),
# runs/lehami_phyworld/k2_arm<A>_s<seed>/ (step0_check.json, bench.json, train.log, eval_step<N>/, CHAIN_DONE) and
# runs/lehami_phyworld/k2_k0/ (k0_K2_<A><seed>_<N>.json and .npz). The table: k2_report.py (README_k2.md).
# Test hooks: LH_K2_TAG=_test (a suffix of the folder names) LH_K2_K0OUT=<dir> LH_DEVICE=cpu LH_BENCH=0 LH_EVAL_STEPS="4" LH_EVAL_ARGS="--fit-videos 64 --max-eval 8 --device cpu" LH_K0_ARGS="--fit-videos 64 --max-eval 8"
set -euo pipefail
ARM=${1:?arm A|B|C}
SEED=${2:?seed}
shift 2
ROOT=${LH_ROOT:-$DINO_WORK}
PY=$ROOT/le-wm/.venv/bin/python
CODE=$ROOT/results/lehami_phyworld
NAME=k2_arm${ARM}_s${SEED}${LH_K2_TAG:-}
RUN=$ROOT/train_runs/lehami_phyworld/$NAME
LOG=$ROOT/runs/lehami_phyworld/$NAME
K0OUT=${LH_K2_K0OUT:-$ROOT/runs/lehami_phyworld/k2_k0}
INIT=${LH_K2_INIT:-$ROOT/train_runs/lewm_phyworld/home/checkpoints/lewm_phyworld_parabola/weights_epoch_10.pt}
DEV=${LH_DEVICE:-cuda}
mkdir -p "$LOG" "$K0OUT"
echo "chain $NAME start $(date -u +%FT%TZ)  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}  init encoder $INIT"
if [ ! -f "$RUN/TRAIN_DONE" ]; then
  if [ ! -f "$LOG/step0_check.json" ] && [ ! -f "$RUN/config.json" ]; then
    $PY -I "$CODE/k2_check_step0.py" --arm "$ARM" --seed "$SEED" --weights "$INIT" --device "$DEV" --out "$LOG/step0_check.json" 2>&1 | tee -a "$LOG/step0_check.log"
    if ! $PY -I -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))['passed'] else 1)" "$LOG/step0_check.json"; then
      echo "STOP: the step-0 check failed (see $LOG/step0_check.json). Tell Lab: LeHami and Lab."
      exit 4
    fi
  fi
  if [ "${LH_BENCH:-200}" != "0" ] && [ ! -f "$RUN/config.json" ] && [ ! -f "$LOG/bench.json" ]; then
    $PY -I "$CODE/train_lehami.py" --arm "$ARM" --seed "$SEED" --init-encoder "$INIT" --device "$DEV" --bench "${LH_BENCH:-200}" --bench-out "$LOG/bench.json" "$@" 2>&1 | tee -a "$LOG/bench.log"
    if $PY -I -c "import json,sys; h=json.load(open(sys.argv[1]))['projected_hours']; print('bench projects %.2f h for the whole run (limit %s h)' % (h, sys.argv[2])); sys.exit(0 if h <= float(sys.argv[2]) else 1)" "$LOG/bench.json" "${LH_MAX_HOURS:-6}"; then :; else
      echo "STOP: the projected time is above ${LH_MAX_HOURS:-6} h. Tell Lab: LeHami and Lab; LH_MAX_HOURS=99 starts it anyway."
      exit 3
    fi
  fi
  $PY -I "$CODE/train_lehami.py" --arm "$ARM" --seed "$SEED" --init-encoder "$INIT" --out "$RUN" --device "$DEV" "$@" 2>&1 | tee -a "$LOG/train.log"
fi
for S in ${LH_EVAL_STEPS:-30000 61170}; do
  if [ ! -f "$RUN/weights_step$S.pt" ]; then echo "no weights_step$S.pt"; continue; fi
  if [ -f "$LOG/eval_step$S/eval_step${S}_cf.npz" ]; then echo "eval step $S done already"; else
    $PY -I "$CODE/eval_lehami.py" "$RUN" "$RUN/weights_step$S.pt" "$LOG/eval_step$S" --tag "step$S" --device "$DEV" ${LH_EVAL_ARGS:-} 2>&1 | tee -a "$LOG/eval_step$S.log"
  fi
  # the K0 readout of this checkpoint (CLS before the projector and q), on the same GPU as the evaluation; k0_readout.py skips a name that is done
  $PY -I "$CODE/k0_readout.py" --out "$K0OUT" --ckpt "K2_${ARM}${SEED}_$S" "$RUN" "$RUN/weights_step$S.pt" --device "$DEV" ${LH_K0_ARGS:-} 2>&1 | tee -a "$LOG/k0_step$S.log"
done
date -u +%FT%TZ > "$LOG/CHAIN_DONE"
echo "chain $NAME done $(date -u +%FT%TZ)"
