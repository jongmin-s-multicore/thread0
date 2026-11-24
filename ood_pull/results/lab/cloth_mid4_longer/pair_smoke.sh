#!/bin/bash
# GPU smoke test of the pair chain (request of Hardware for Lab, 2026-11-18: "--max_episodes 8 의 짧은 실행에서 seed 마다 epoch-0 loss 가 single 판과 같은지"; Coder). Hardware runs it when both GPUs are free (about 6 GB
# each, a few minutes). It does NOT touch runs/lab/cloth_mid4_longer/train (everything goes to $PS_OUT = runs/lab/cloth_mid4_longer_pairtest).
#   A  run_train_pair.sh with a small arguments tail: ML_EXTRA_ARGS="--max_episodes 8 --ref_epoch_steps 20" (a later option wins in argparse), ML_EPOCHS=5,10, ML_SKIP_VL2=1, ML_SKIP_SPLIT_CHECK=1 (the list is cut),
#     ML_VL1_ACTION=note (the validation set of 8 episodes is cut: the epoch-0 loss differs from the original run), ML_STEPS_PER_EPOCH=20, MS_GPU_NEED_MB=6000. Seeds 1 and 2 on cuda:0 and cuda:1 in ONE process.
#   B  the SINGLE command of run_train.sh for each seed (read from the params file that step A made: train/pair/params_*.json "single_cmd") with the same tail, one process per seed, seed 1 on GPU 0 and seed 2
#     on GPU 1 at the same time (CUDA_VISIBLE_DEVICES=<g>, --devices cuda:0 --token_devices cuda:0,cpu as run_train.sh runs them): the same GPU as the pair run of that seed, so the comparison is GPU for GPU.
#   C  compare_pair_single.py: epoch 0 (the validation losses of the initial weights: bit for bit?) and every later epoch of both seeds -> $PS_OUT/pair_vs_single.json.
# usage (no other job on GPU 0 or GPU 1):
#   tmux new -d -s ml-pair-smoke "env -i HOME=$HOME PATH=/usr/local/bin:/usr/bin:/bin LANG=C.UTF-8 bash results/lab/cloth_mid4_longer/pair_smoke.sh 2>&1 | tee -a runs/lab/cloth_mid4_longer_pairtest.log"
# Settings (the last four lines of step A pass ML_TRAIN_SCRIPT, MS_FORCE, FAKE_MODE, FAKE_SLEEP on: a test with a fake predictor): PS_OUT, PS_EXTRA ("--max_episodes 8 --ref_epoch_steps 20"), PS_EPOCHS (5,10), PS_STEPS (20: steps per epoch of PS_EXTRA), PS_NEED_MB (6000), PS_RUNS ("mid4:1 mid4:2").
ROOT=${DINO_WORK:?set DINO_WORK}
RESL=$ROOT/results/lab/cloth_mid4_longer
LABPY="$ROOT/le-wm/.venv/bin/python -I -B"
PS_OUT=${PS_OUT:-$ROOT/runs/lab/cloth_mid4_longer_pairtest}
EXTRA=${PS_EXTRA:-"--max_episodes 8 --ref_epoch_steps 20"}
EPOCHS=${PS_EPOCHS:-5,10}
RUNS=${PS_RUNS:-"mid4:1 mid4:2"}
say() { echo "[$(date -u +%FT%TZ)] $*"; }
mkdir -p $PS_OUT
[ -e $PS_OUT/pair ] && { say "$PS_OUT/pair exists: move or delete it first (a smoke run appends to nothing)"; exit 2; }
set -u
say "A: the pair chain with a small tail (log $PS_OUT/pair.log)"
env -i HOME=$HOME PATH=/usr/local/bin:/usr/bin:/bin LANG=C.UTF-8 MS_OUT=$PS_OUT/pair ML_PAIR_RUNS="$RUNS" ML_SKIP_VL2=1 ML_SKIP_SPLIT_CHECK=1 ML_VL1_ACTION=note ML_EPOCHS=$EPOCHS ML_EXTRA_ARGS="$EXTRA" \
  ML_STEPS_PER_EPOCH=${PS_STEPS:-20} MS_GPU_NEED_MB=${PS_NEED_MB:-6000} MS_RAM_GB=4 MS_WATCH_POLL=10 ${ML_TRAIN_SCRIPT:+ML_TRAIN_SCRIPT=$ML_TRAIN_SCRIPT} ${MS_FORCE:+MS_FORCE=$MS_FORCE} ${FAKE_MODE:+FAKE_MODE=$FAKE_MODE} ${FAKE_SLEEP:+FAKE_SLEEP=$FAKE_SLEEP} \
  bash $RESL/run_train_pair.sh > $PS_OUT/pair.log 2>&1
rc_pair=$?
say "A: rc $rc_pair; $(tail -n 2 $PS_OUT/pair.log | cut -c1-200 | tr '\n' ' ')"
P=$(ls $PS_OUT/pair/train/pair/params_*.json 2>/dev/null | head -n1)
[ -n "$P" ] || { say "no params file: the pair chain did not get to its command"; exit 1; }
pj() { $LABPY -c "import json, sys; d = json.load(open('$P')); print(eval(sys.argv[1]))" "$1"; }
declare -A RC
pids=()
for n in $(pj "' '.join(d['names'])"); do
  g=$(pj "d['cuda_devices']['$n'].split(':')[1]")
  out=$PS_OUT/single_$n/out; mkdir -p $out
  c=$(pj "d['single_cmd']['$n']"); c=${c//$PS_OUT\/pair\/train\/out/$out}
  say "B: single $n on GPU $g: $c $EXTRA"
  ( cd $ROOT/thread0 && . repro/env.sh > /dev/null && export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    && env CUDA_VISIBLE_DEVICES=$g CUDA_DEVICE_ORDER=PCI_BUS_ID $c $EXTRA > $PS_OUT/single_$n.log 2>&1 ) &
  pids+=($!)
done
rc_single=0
for p in "${pids[@]}"; do wait $p || rc_single=1; done
say "B: the single runs ended (rc $rc_single)"
args=(); for n in $(pj "' '.join(d['names'])"); do args+=(--single $n=$PS_OUT/single_$n/out); done
$LABPY $RESL/compare_pair_single.py --pair_out $PS_OUT/pair/train/out "${args[@]}" --out $PS_OUT/pair_vs_single.json
say "C: $PS_OUT/pair_vs_single.json"
for n in $(pj "' '.join(d['names'])"); do echo "gpu of $n in the watcher record: $($LABPY -c "import json; d = json.load(open('$PS_OUT/pair/train/vl_checks_$n.json')); print((d.get('gpu') or {}).get('name'))")"; done
[ "$rc_pair" = 0 ] && [ "$rc_single" = 0 ]
