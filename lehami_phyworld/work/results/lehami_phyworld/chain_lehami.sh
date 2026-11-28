#!/usr/bin/env bash
# LH-P: one run of arm A, B or C. Train (61,170 steps), then evaluate the weights of step 30,000 and 61,170.
#   tmux new -d -s lhp-A0 'bash results/lehami_phyworld/chain_lehami.sh A 0 2>&1 | tee -a runs/lehami_phyworld/chain_A0.log'
#   extra arguments go to train_lehami.py, e.g. --workers 6, --resume (after an interruption)
# Writes train_runs/lehami_phyworld/arm<A>_s<seed>/ (config, weights, log.jsonl) and runs/lehami_phyworld/arm<A>_s<seed>/
# (train.log, eval_step<N>/eval_step<N>{,_cf}.npz and .json, CHAIN_DONE). A finished step is not repeated.
# The GPU is chosen with CUDA_VISIBLE_DEVICES inside the tmux command (README_code.md, section 3).
# Before training a bench of LH_BENCH steps (default 200, 0 = skip) runs with the same arguments; its projected hours go to
# runs/lehami_phyworld/<name>/bench.json, and the chain stops (exit 3) when they are above LH_MAX_HOURS (default 6).
# Test hooks: LH_EVAL_STEPS="4" LH_EVAL_ARGS="--fit-videos 64 --max-eval 8 --device cpu".
set -euo pipefail
ARM=${1:?arm A|B|C}
SEED=${2:?seed}
shift 2
ROOT=${LH_ROOT:-$DINO_WORK}
PY=$ROOT/le-wm/.venv/bin/python
CODE=$ROOT/results/lehami_phyworld
NAME=arm${ARM}_s${SEED}
RUN=$ROOT/train_runs/lehami_phyworld/$NAME
LOG=$ROOT/runs/lehami_phyworld/$NAME
mkdir -p "$LOG"
echo "chain $NAME start $(date -u +%FT%TZ)"
if [ ! -f "$RUN/TRAIN_DONE" ]; then
  # the three speeds first (AGENTS.md 3.4); stop before training when the projected time is above LH_MAX_HOURS
  if [ "${LH_BENCH:-200}" != "0" ] && [ ! -f "$RUN/config.json" ] && [ ! -f "$LOG/bench.json" ]; then
    $PY -I "$CODE/train_lehami.py" --arm "$ARM" --seed "$SEED" --bench "${LH_BENCH:-200}" --bench-out "$LOG/bench.json" "$@" 2>&1 | tee -a "$LOG/bench.log"
    if $PY -I -c "import json,sys; h=json.load(open(sys.argv[1]))['projected_hours']; print('bench projects %.2f h for the whole run (limit %s h)' % (h, sys.argv[2])); sys.exit(0 if h <= float(sys.argv[2]) else 1)" "$LOG/bench.json" "${LH_MAX_HOURS:-6}"; then :; else
      echo "STOP: the projected time is above ${LH_MAX_HOURS:-6} h. Tell Lab: LeHami and Lab; LH_MAX_HOURS=99 starts it anyway."
      exit 3
    fi
  fi
  $PY -I "$CODE/train_lehami.py" --arm "$ARM" --seed "$SEED" --out "$RUN" "$@" 2>&1 | tee -a "$LOG/train.log"
fi
for S in ${LH_EVAL_STEPS:-30000 61170}; do
  if [ ! -f "$RUN/weights_step$S.pt" ]; then echo "no weights_step$S.pt"; continue; fi
  if [ -f "$LOG/eval_step$S/eval_step${S}_cf.npz" ]; then echo "eval step $S done already"; continue; fi
  $PY -I "$CODE/eval_lehami.py" "$RUN" "$RUN/weights_step$S.pt" "$LOG/eval_step$S" --tag "step$S" ${LH_EVAL_ARGS:-} 2>&1 | tee -a "$LOG/eval_step$S.log"
done
date -u +%FT%TZ > "$LOG/CHAIN_DONE"
echo "chain $NAME done $(date -u +%FT%TZ)"
