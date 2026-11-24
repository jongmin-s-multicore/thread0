#!/bin/bash
# Two-seed training chain of the 30-epoch mid4 runs: seeds 1 and 2 in ONE process on the TWO local GPUs (design 20261118_cloth_mid4_longer, request of Hardware for Lab, 2026-11-18, user: "gpu 1개가 놀고 있는
# 거 아니야?"; Coder). A new file: run_train.sh (sha256 8fa0eaa6...), predictor_multi.py, watch_train_l.py and verify_run_l.py are not changed; run_train.sh stays the chain of the one-GPU runs.
# Seed 1 trains on cuda:0 = GPU 0 (RTX 3090 Ti), seed 2 on cuda:1 = GPU 1 (RTX 3090) (CUDA_VISIBLE_DEVICES=0,1 CUDA_DEVICE_ORDER=PCI_BUS_ID), the same arrangement as the original two-seed arms.
# The command is NOT written down again: pair_command.py runs `MS_DRY=1 ML_RUNS=<run> bash run_train.sh` for both runs and builds the pair command from those two lines. The differences to the single command are
# exactly --seeds 1,2, --devices cuda:0,cuda:1 and --token_devices cuda:0,cuda:1 (ML_PAIR_TOKEN_DEVICES=none leaves the option out; predictor_multi.py then puts the tokens on --devices, the same): the training
# tokens (17.3 GB) split over the two GPUs, the validation tokens in RAM. pair_command.py compares word by word and the chain does not start when it finds another difference. MS_DRY=1 prints the commands.
# Steps (run_train.sh's, adapted):
#   1a_vl2           VL2 has passed (values/vl2.json "pass": true), as in run_train.sh (ML_SKIP_VL2=1 skips it: a test).
#   1a2_pair_command pair_command.py -> train/pair/params_<run1>_<run2>.json and ..._compare.txt (the comparison above).
#   1b_preconditions GPU 0 and GPU 1 each have MS_GPU_NEED_MB free (default 21000 MiB), RAM available >= MS_RAM_GB (default 8: the tokens are on the GPUs), inputs exist, the runs are mid4:<0-3> or all9:<1,2> with
#                    one tag and two seeds, no output of either run exists (ML_MOVE_OLD=1 moves the files of both to train/old_<UTC>/). MS_FORCE=1 logs the resources and goes on.
#   1c_split_<tag>   the training list is made with the PAIR command (--list_only, no GPU) into train/split/<tag>_pair/, checked by check_split_l.py (design counts), and must equal train/split/<tag>/ (made by
#                    run_train.sh) byte for byte when that exists (it is not rewritten: a verify of a running single chain may read it). ML_SKIP_SPLIT_CHECK=1 skips the check (a smoke run: --max_episodes cuts the list).
#   1d_train_<run1>_<run2>  the process (log train/out/train_<tag>_s<seed1>s<seed2>.log) and one watcher per seed (watch_train_p.py = watch_train_l.py plus the GPU record), then verify_run_l.py for each seed.
# Watchers (the arguments of run_train.sh, one per seed): VL1 STOP when the epoch-0 validation loss differs from the original run of the seed by more than 1e-4 relative (seed 1 2.964103942524303, seed 2
# 2.9582587465806442) and NOTIFY_LAB_VL1_<run>; STOP when the epoch speed of the seed is below 8 step/s after 10 minutes. The two seeds are ONE process: a stop of one seed stops both (SIGTERM, then SIGKILL).
# train/vl_checks_<run>.json holds, as for the single runs, the epoch-0 loss, the relative difference and the comparison of the eleven validation losses, plus "gpu": the GPU of that seed (train/gpu_<run>.json:
# cuda device, GPU index, name, uuid, PCI bus id, memory, driver). A seed's record says which GPU kind trained it.
# Markers in runs/lab/cloth_mid4_longer/train/ as run_train.sh writes them: DRIVER_DONE_<run1> and DRIVER_DONE_<run2> ("<rc of the process> <UTC>", the same rc: one process), DRIVER_DONE, check/run_<run>.json
# (verify_run_l.py: 22 weights files with sha256, the log, the split list), STOPPED_BY_WATCHER_<run>, NOTIFY_LAB_VL1_<run>, TRAIN_DONE / TRAIN_FAILED, steps.txt (rewritten by every start, as in run_train.sh).
# Output: train/out/ (<model>_<tag>_s<seed>.jsonl, _ep5.pt ... _ep30.pt, _best.pt of each seed; <model>_<tag>_split.json once), train/pair/, train/gpu_<run>.json, train/watch_train_<run>.log.
# Settings: ML_PAIR_RUNS ("mid4:1 mid4:2"), ML_PAIR_TOKEN_DEVICES (cuda:0,cuda:1 | none), ML_EPOCHS, ML_TRAIN_SCRIPT (a test replaces it), ML_VL1_TOL, ML_VL1_ACTION (stop|note), MS_WATCH_POLL, MS_WATCH_AFTER_MIN,
# MS_OUT, MS_RESULTS, MS_GPU_NEED_MB, MS_RAM_GB, MS_FORCE, MS_DRY, ML_MOVE_OLD, ML_SKIP_VL2. A smoke run (pair_smoke.sh): ML_EXTRA_ARGS appends arguments to the pair command (a later --max_episodes 8 or
# --ref_epoch_steps 20 wins in argparse), ML_STEPS_PER_EPOCH (4125) for verify_run_l.py.
#
# usage (GPU 0 and GPU 1 must be free: no eval job on GPU 0, no training on GPU 1; tell Hardware about the 8 GB RAM):
#   tmux new -d -s ml-train-pair "env -i HOME=$HOME PATH=/usr/local/bin:/usr/bin:/bin LANG=C.UTF-8 bash results/lab/cloth_mid4_longer/run_train_pair.sh 2>&1 | tee -a runs/lab/cloth_mid4_longer/train_pair.log"
STAGE=train
export MS_OUT=${MS_OUT:-${DINO_WORK:?set DINO_WORK}/runs/lab/cloth_mid4_longer}
export MS_RESULTS=${MS_RESULTS:-${DINO_WORK:?set DINO_WORK}/results/lab/cloth_mid4_longer}
. ${DINO_WORK:?set DINO_WORK}/results/lab/cloth_multisize/ms_chain_lib.sh
RESL=$ROOT/results/lab/cloth_mid4_longer
cd $ROOT/thread0 && . repro/env.sh > /dev/null; cd $ROOT
SLIM=$ROOT/runs/cloth_size/slim/cloth_sim_slim.pt
TRAIN=$MS_OUT/train; OUT=$TRAIN/out; CHK=$TRAIN/check; PAIR=$TRAIN/pair; mkdir -p $OUT $CHK $TRAIN/split $PAIR
BASE=train_cloth_sim_h1f5
RUNS=${ML_PAIR_RUNS:-"mid4:1 mid4:2"}
read -r R1 R2 R3 <<< "$RUNS"
EPOCHS=${ML_EPOCHS:-5,$(seq -s, 10 30)}
TD=${ML_PAIR_TOKEN_DEVICES:-cuda:0,cuda:1}
tag_of() { echo "${1%%:*}"; }
seed_of() { echo "${1##*:}"; }
name_of() { echo "$(tag_of $1)_s$(seed_of $1)"; }       # mid4:1 -> mid4_s1
model_of() { echo "${BASE}_$(name_of $1)"; }            # train_cloth_sim_h1f5_mid4_s1
TAG=$(tag_of $R1); N1=$(name_of $R1); N2=$(name_of $R2); S1=$(seed_of $R1); S2=$(seed_of $R2)
PARAMS=$PAIR/params_${N1}_${N2}.json
LOGP=$OUT/train_${TAG}_s${S1}s${S2}.log
export CUDA_DEVICE_ORDER=PCI_BUS_ID
pj() { $LABPY -c "import json, sys; d = json.load(open('$PARAMS')); print(eval(sys.argv[1]))" "$1"; }   # a value of the params file (the expressions are fixed ones of this script)

if [ "${MS_DRY:-0}" = 1 ]; then
  echo "MS_DRY=1, nothing is started. The steps: 1a_vl2, 1a2_pair_command, 1b_preconditions (GPU 0 and GPU 1: ${MS_GPU_NEED_MB:-21000} MiB free each, RAM ${MS_RAM_GB:-8} GB), 1c_split_$TAG, 1d_train_${N1}_${N2} (one process on both GPUs):"
  $LABPY $RESL/pair_command.py --runs "$RUNS" --token_devices "$TD" --extra "${ML_EXTRA_ARGS:-}" --dry
  exit $?
fi
chain_init

vl2() {  # VL2 passed (CPU check, before any GPU work)
  [ "${ML_SKIP_VL2:-0}" = 1 ] && { say "VL2 not required (ML_SKIP_VL2=1)"; return 0; }
  local f=$MS_RESULTS/values/vl2.json
  [ -f $f ] || { say "missing $f: VL2 (vl2_milestone_check.py) has not run; the training is not started; tell Lab"; return 1; }
  if $LABPY -c "import json, sys; sys.exit(0 if json.load(open('$f')).get('pass') is True else 1)"; then say "VL2 passed ($f)"; return 0; fi
  say "VL2 did not pass ($f): the training is not started; tell Lab"
  return 1
}

pair_command() {  # the pair command from run_train.sh, compared word by word
  [ -n "$R2" ] && [ -z "$R3" ] || { say "ML_PAIR_RUNS must name exactly two runs: '$RUNS'"; return 1; }
  $LABPY $RESL/pair_command.py --runs "$RUNS" --token_devices "$TD" --extra "${ML_EXTRA_ARGS:-}" --out $PARAMS --compare_out ${PARAMS%.json}_compare.txt | cut -c1-400
  local rc=${PIPESTATUS[0]}
  [ "$rc" = 0 ] || { say "the pair command differs from the single command of run_train.sh in more than --seeds, --devices, --token_devices (or run_train.sh could not be read): not started"; return 1; }
  say "pair command: $(pj "d['pair_cmd']")"
  say "the comparison is in ${PARAMS%.json}_compare.txt"
}

preconditions() {
  local ok=0 hard=0 g free name r t s need=${MS_GPU_NEED_MB:-21000}  # ok: the resources (MS_FORCE=1 goes on); hard: missing inputs, an unknown run, outputs of an earlier start
  for g in 0 1; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $g 2>/dev/null | head -n1)
    name=$(nvidia-smi --query-gpu=name --format=csv,noheader -i $g 2>/dev/null | head -n1)
    say "GPU $g (${name:-unknown}) memory free ${free:-unknown} MiB, needs $need"
    [ -n "$free" ] && [ "$free" -ge $need ] || ok=1
  done
  local avail; avail=$(free -g | awk '/^Mem:/ {print $7}')
  say "RAM available ${avail} GB, needs ${MS_RAM_GB:-8}"
  [ "$avail" -ge ${MS_RAM_GB:-8} ] || ok=1
  [ -f $SLIM ] || { say "missing $SLIM"; hard=1; }
  [ -d $DATASET_DIR/cloth_sim ] || { say "missing $DATASET_DIR/cloth_sim"; hard=1; }
  [ "$(tag_of $R1)" = "$(tag_of $R2)" ] && [ "$S1" != "$S2" ] || { say "the two runs need one tag and two seeds: $RUNS"; hard=1; }
  for r in $R1 $R2; do
    t=$(tag_of $r); s=$(seed_of $r)
    case "$t:$s" in mid4:[0-3]|all9:[12]) ;; *) say "run $r: not one of mid4:0..3, all9:1, all9:2 (VL1 has no reference for another one)"; hard=1; continue ;; esac
    if ls $OUT/$(model_of $r)[._]* > /dev/null 2>&1 || ls $OUT/train_$(name_of $r).log > /dev/null 2>&1 || ls $OUT/train_${TAG}_s${S1}s${S2}.log > /dev/null 2>&1; then
      if [ "${ML_MOVE_OLD:-0}" = 1 ]; then
        local old=$TRAIN/old_$(date -u +%Y%m%dT%H%M%SZ); mkdir -p $old
        mv $OUT/$(model_of $r)[._]* $OUT/train_$(name_of $r).log $OUT/train_${TAG}_s${S1}s${S2}.log $old/ 2>/dev/null
        mv $TRAIN/DRIVER_DONE_$(name_of $r) $TRAIN/STOPPED_BY_WATCHER_$(name_of $r) $TRAIN/NOTIFY_LAB_VL1_$(name_of $r) $TRAIN/vl_checks_$(name_of $r).json $TRAIN/watch_train_$(name_of $r).log $TRAIN/gpu_$(name_of $r).json $CHK/run_$(name_of $r).json $old/ 2>/dev/null
        say "run $r: the files of an earlier start are moved to $old (ML_MOVE_OLD=1)"
      else
        say "run $r: outputs exist in $OUT ($(model_of $r)... or the log of the pair): predictor_multi.py appends to its log; move them (ML_MOVE_OLD=1 does it) and start again"
        hard=1
      fi
    fi
  done
  [ $hard = 0 ] || return 1
  [ "${MS_FORCE:-0}" = 1 ] && return 0
  return $ok
}

split_check_pair() {  # the training list of the pair command, checked against the dataset files and against the list of the single runs
  local d=$TRAIN/split/${TAG}_pair ref=$TRAIN/split/$TAG/${BASE}_${TAG}_split.json c
  mkdir -p $d; cd $ROOT/thread0 || return 1
  c=$(pj "d['pair_cmd']"); c=${c//$OUT/$d}
  env CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 $c --list_only > $d/list_only.log 2>&1 || { tail -n 5 $d/list_only.log | cut -c1-250; return 1; }
  grep -E "^(base split|extra split|list only)" $d/list_only.log | cut -c1-220
  if [ "${ML_SKIP_SPLIT_CHECK:-0}" = 1 ]; then say "split check skipped (ML_SKIP_SPLIT_CHECK=1, a smoke run)"; return 0; fi
  env CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 python $RESL/check_split_l.py $d/${BASE}_${TAG}_split.json --tag $TAG --out $CHK/split_${TAG}_pair.json | tail -n 3
  local rc=${PIPESTATUS[0]}
  [ "$rc" = 0 ] || return $rc
  if [ -f $ref ]; then
    cmp -s $d/${BASE}_${TAG}_split.json $ref || { say "the list of the pair command differs from the list of the single runs ($ref)"; return 1; }
    say "the list of the pair command equals the list of the single runs ($ref)"
  fi
  $LABPY -c "import json; d=json.load(open('$CHK/split_${TAG}_pair.json')); print('NOTE design counts met:', d['design_counts_met'], '| total', d['total']['in_lists'], 'design', d['total']['design'])"
  return 0
}

gpu_json() {  # gpu_json <cuda device> <gpu index> <file>: the GPU of one seed, for the record of its watcher
  local line; line=$(nvidia-smi --query-gpu=name,uuid,pci.bus_id,memory.total,driver_version --format=csv,noheader,nounits -i $2 2>/dev/null | head -n1)
  $LABPY -c "
import json, sys, time
f = [x.strip() for x in sys.argv[3].split(',')] + [None] * 5
json.dump({'cuda_device': sys.argv[1], 'gpu_index': int(sys.argv[2]), 'name': f[0], 'uuid': f[1], 'pci_bus_id': f[2], 'memory_total_mib': f[3], 'driver_version': f[4],
           'CUDA_VISIBLE_DEVICES': '0,1', 'CUDA_DEVICE_ORDER': 'PCI_BUS_ID', 'made_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}, open(sys.argv[4], 'w'), indent=1)" "$1" "$2" "$line" "$3"
}

train_pair() {  # one process on both GPUs, one watcher per seed, the markers DRIVER_DONE_<run>, then the finished-state check of each seed
  local c tp wp1 wp2 rc n s vrc=0 ref
  c=$(pj "d['pair_cmd']")
  cd $ROOT/thread0 || return 1
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  rm -f $TRAIN/STOPPED_BY_WATCHER_$N1 $TRAIN/NOTIFY_LAB_VL1_$N1 $TRAIN/STOPPED_BY_WATCHER_$N2 $TRAIN/NOTIFY_LAB_VL1_$N2
  gpu_json cuda:0 0 $TRAIN/gpu_$N1.json; gpu_json cuda:1 1 $TRAIN/gpu_$N2.json
  say "$N1 trains on $(pj "d['cuda_devices']['$N1']") = GPU $($LABPY -c "import json; print(json.load(open('$TRAIN/gpu_$N1.json'))['name'])"), $N2 on $(pj "d['cuda_devices']['$N2']") = GPU $($LABPY -c "import json; print(json.load(open('$TRAIN/gpu_$N2.json'))['name'])")"
  env CUDA_VISIBLE_DEVICES=0,1 CUDA_DEVICE_ORDER=PCI_BUS_ID $c > $LOGP 2>&1 &
  tp=$!
  $LABPY $RESL/watch_train_p.py --pid $tp $(pj "d['watch']['$N1']") --gpu_file $TRAIN/gpu_$N1.json --stop_file $TRAIN/STOPPED_BY_WATCHER_$N1 > $TRAIN/watch_train_$N1.log 2>&1 &
  wp1=$!
  $LABPY $RESL/watch_train_p.py --pid $tp $(pj "d['watch']['$N2']") --gpu_file $TRAIN/gpu_$N2.json --stop_file $TRAIN/STOPPED_BY_WATCHER_$N2 > $TRAIN/watch_train_$N2.log 2>&1 &
  wp2=$!
  wait $tp; rc=$?
  wait $wp1 2>/dev/null; wait $wp2 2>/dev/null  # each watcher looks once more when the process has ended and writes vl_checks_<run>.json
  for n in $N1 $N2; do echo "$rc $(date -u +%FT%TZ)" > $TRAIN/DRIVER_DONE_$n; done
  echo "$rc $(date -u +%FT%TZ)" > $TRAIN/DRIVER_DONE
  say "training of $N1 and $N2 ended with rc $rc"
  for n in $N1 $N2; do [ -f $TRAIN/NOTIFY_LAB_VL1_$n ] && say "NOTIFY LAB: VL1 ($n), $(tr -d '\n' < $TRAIN/NOTIFY_LAB_VL1_$n | cut -c1-300)"; done
  for n in $N1 $N2; do [ -f $TRAIN/STOPPED_BY_WATCHER_$n ] && { say "stopped by the watcher of $n (both seeds are one process): $(tr -d '\n' < $TRAIN/STOPPED_BY_WATCHER_$n | cut -c1-300)"; rc=3; }; done
  [ "$rc" = 0 ] || return $rc
  ref=$TRAIN/split/$TAG/${BASE}_${TAG}_split.json; [ -f $ref ] || ref=$TRAIN/split/${TAG}_pair/${BASE}_${TAG}_split.json
  for r in $R1 $R2; do
    n=$(name_of $r)
    env PYTHONDONTWRITEBYTECODE=1 python $RESL/verify_run_l.py --out_dir $OUT --model $(model_of $r) --split_json ${BASE}_${TAG}_split.json --split_ref $ref \
      --epochs $EPOCHS --steps_per_epoch ${ML_STEPS_PER_EPOCH:-4125} --out $CHK/run_$n.json | tail -n 2
    [ ${PIPESTATUS[0]} = 0 ] || vrc=1
  done
  return $vrc
}

step 1a_vl2 vl2
step 1a2_pair_command pair_command
step 1b_preconditions preconditions
step 1c_split_$TAG split_check_pair
step 1d_train_${N1}_${N2} train_pair
chain_done
