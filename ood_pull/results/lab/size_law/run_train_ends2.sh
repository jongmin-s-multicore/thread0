#!/bin/bash
# Two-seed training chain of the ends2 model: DINO-WM trained on the two end sizes 0.26 and 2.48 only (design results/lab/design/20261119_size_conservation_law/design.md 14.5, 14.7 and 14.8 CC6; Engineer's
# criteria results/lab/shared/engineer/20261119_size_conservation_law.md "ends2", E-L0 and E-L1; Coder 2026-11-19). Seeds 1 and 2 in ONE process on the TWO local GPUs, 30 epochs, the recipe of the 30-epoch mid4 runs.
# A new file. Nothing of the 30-epoch test is changed: run_train.sh, run_train_pair.sh, pair_command.py, predictor_multi.py, watch_train_p.py, verify_run_l.py, check_split_l.py and ms_chain_lib.sh are used as they are
# (the helper scripts by absolute path). The Cloth learning-rate chain files are not used.
# The command is NOT written down a second time: pair_command_ends2.py makes it from the pair command of the 30-epoch test (runs/lab/cloth_mid4_longer/train/pair/params_mid4_s1_mid4_s2.json, sha256 cb401348...)
# with exactly four words replaced: the output folder (runs/lab/size_law/train/out), --tag ends2, --extra_split a026_train,a248_train, --extra_train all:mod40=0.1.....37 (38 of 40 residues: 1,900 episodes of each of
# the two sizes, 3,800 in all; --base_train none stays). Everything else is the 30-epoch word: the trainer repro/colab/predictor_multi.py (sha256 d0a42d7f...), --seeds 1,2 --devices cuda:0,cuda:1
# --token_devices cuda:0,cuda:1 --tf32 --amp --workers 8 --epochs 5,10,...,30 --ref_epoch_steps 4125 --val_every 5 --bench 200 --held_out_max 0 --val_splits <the nine tests> --val_max 20. check_ends2_command.py
# compares the printed command (MS_DRY=1) with the 30-epoch command word by word.
# Seed 1 trains on cuda:0 = GPU 0 (RTX 3090 Ti), seed 2 on cuda:1 = GPU 1 (RTX 3090) (CUDA_VISIBLE_DEVICES=0,1 CUDA_DEVICE_ORDER=PCI_BUS_ID), as the mid4 seeds 1 and 2 of the 30-epoch test. The training tokens (17.3 GB)
# are split over the two GPUs (--token_devices cuda:0,cuda:1) and made on cuda:0 (the first of --devices); the validation tokens are in RAM (RAM 8 GB).
# Steps:
#   1a_trainer_vl2   the trainer is the 30-epoch test's: predictor_multi.py, predictor_long.py and the slim file have the sha256 that the VL2 record of the 30-epoch test (values/vl2.json of cloth_mid4_longer, "pass": true)
#                    names (ML_SKIP_VL2=1 skips it: a test).
#   1a2_pair_command pair_command_ends2.py -> train/pair/params_ends2_s1_ends2_s2.json and ..._compare.txt (the command and the comparison with the 30-epoch command). The chain does not start when the differences are not the four.
#   1b_preconditions GPU 0 and GPU 1 each have MS_GPU_NEED_MB free (default 21000 MiB), RAM available >= MS_RAM_GB (default 8: the tokens are on the GPUs), inputs exist, the runs are ends2:1 and ends2:2, no output of either
#                    run exists (ML_MOVE_OLD=1 moves the files of both to train/old_<UTC>/). MS_FORCE=1 logs the resources and goes on (the missing inputs and old outputs still stop the chain).
#   1c_split_ends2   the training list is made with the PAIR command (--list_only, no GPU, CPU) into train/split/ends2_pair/ and checked by check_split_ends2.py: 3,800 episodes (a026_train 1,900 and a248_train 1,900, the
#                    residues 0-37 of 40, ind_train none), the lists equal the ones made again from the dataset files, no overlap with the validation episodes (the base validation set of 200 and the nine test splits) by name
#                    and by seed. ML_SKIP_SPLIT_CHECK=1 skips the check (a smoke run: the list is cut by --max_episodes).
#   1d_train_ends2_s1_ends2_s2  the process (log train/out/train_ends2_s1s2.log) and one VL1 watcher per seed (watch_train_p.py of the 30-epoch test: --vl1 = the epoch-0 validation loss of the original run of the seed, seed 1
#                    2.964103942524303, seed 2 2.9582587465806442, relative 1e-4, VE1), then verify_run_l.py for each seed (22 weights files with sha256, the log with steps_total 123,750 at epoch 30, the split list equal to the one of
#                    1c byte for byte).
# Watchers: VL1 STOP when the epoch-0 validation loss differs from the reference by more than 1e-4 relative: the file STOPPED_BY_WATCHER_<run> and NOTIFY_LAB_VL1_<run> are written, the process gets SIGTERM (then SIGKILL after
# 30 s), the chain ends with rc 3 and the marker TRAIN_FAILED. The two seeds are ONE process: a stop of one seed stops both. The watcher also stops the run when the epoch speed is below 8 step/s after 10 minutes.
# train/vl_checks_<run>.json holds the epoch-0 loss, the relative difference and the comparison of the eleven epoch-0 validation losses with the original run of the seed, plus "gpu" (train/gpu_<run>.json). train/place_<run>.json
# says where and with what software the run trained (training GPU, token GPU, torch, precision: the Engineer's "학습 장소").
# Markers in runs/lab/size_law/train/: DRIVER_DONE_ends2_s1 and DRIVER_DONE_ends2_s2 ("<rc of the process> <UTC>", the same rc: one process), DRIVER_DONE, check/run_<run>.json (verify_run_l.py), STOPPED_BY_WATCHER_<run>,
# NOTIFY_LAB_VL1_<run>, TRAIN_DONE / TRAIN_FAILED, steps.txt (rewritten by every start).
# Output: train/out/ (<model>_ends2_s<seed>.jsonl, _ep5.pt ... _ep30.pt, _best.pt of each seed, <model>_ends2_split.json once), train/pair/, train/split/ends2_pair/, train/check/, train/gpu_<run>.json, train/place_<run>.json,
# train/watch_train_<run>.log, train/steps.txt. <model> is train_cloth_sim_h1f5.
# No path in this file depends on the current directory or on $0: the chain's own path is made absolute before the first cd (readlink -f of BASH_SOURCE), every helper is called by absolute path.
# Settings: ML_PAIR_RUNS ("ends2:1 ends2:2"), ML_PAIR_TOKEN_DEVICES (cuda:0,cuda:1: the real run; another value is for a smoke run), ML_EPOCHS, ML_TRAIN_SCRIPT (a test replaces the trainer), ML_VL1_TOL, ML_VL1_ACTION (stop|note), MS_WATCH_POLL, MS_WATCH_AFTER_MIN,
# MS_OUT, MS_RESULTS, MS_GPU_NEED_MB, MS_RAM_GB, MS_FORCE, MS_DRY, ML_MOVE_OLD, ML_SKIP_VL2. A smoke run: ML_EXTRA_ARGS appends arguments to the command (a later --max_episodes 8 or --ref_epoch_steps 20 wins in argparse),
# ML_STEPS_PER_EPOCH (4125) for verify_run_l.py, ML_SKIP_SPLIT_CHECK=1. ML_STOP_BEFORE_TRAIN=1 runs the steps 1a-1c and ends before 1d (a preflight with the real trainer and the real list: no process is started; give it a
# scratch MS_OUT; it writes PREFLIGHT_DONE, not TRAIN_DONE). ends2_smoke.sh runs the chain with a fake trainer (CPU).
#
# usage (GPU 0 and GPU 1 must be free: no eval job on GPU 0, no training on GPU 1; tell Hardware about the 8 GB RAM; the Cloth learning-rate test has to be finished):
#   tmux new -d -s size-ends2 "env -i HOME=$HOME PATH=/usr/local/bin:/usr/bin:/bin LANG=C.UTF-8 bash ${DINO_WORK:?set DINO_WORK}/results/lab/size_law/run_train_ends2.sh 2>&1 | tee -a ${DINO_WORK:?set DINO_WORK}/runs/lab/size_law/train_ends2.log"
# print the command without starting anything:
#   env -i HOME=$HOME PATH=/usr/local/bin:/usr/bin:/bin LANG=C.UTF-8 MS_DRY=1 bash ${DINO_WORK:?set DINO_WORK}/results/lab/size_law/run_train_ends2.sh
STAGE=train
START_CWD=$PWD   # for the log only
CHAIN_ABS=$(readlink -f "${BASH_SOURCE[0]}" 2>/dev/null || echo "${BASH_SOURCE[0]}")   # the chain's path as a file, made before any cd ($0 can be a relative path)
export MS_OUT=${MS_OUT:-${DINO_WORK:?set DINO_WORK}/runs/lab/size_law}
export MS_RESULTS=${MS_RESULTS:-${DINO_WORK:?set DINO_WORK}/results/lab/size_law}
. ${DINO_WORK:?set DINO_WORK}/results/lab/cloth_multisize/ms_chain_lib.sh
RESN=$ROOT/results/lab/size_law
RESO=$ROOT/results/lab/cloth_mid4_longer
cd $ROOT/thread0 && . repro/env.sh > /dev/null; cd $ROOT
SLIM=$ROOT/runs/cloth_size/slim/cloth_sim_slim.pt
TRAIN=$MS_OUT/train; OUT=$TRAIN/out; CHK=$TRAIN/check; PAIR=$TRAIN/pair
BASE=train_cloth_sim_h1f5
RUNS=${ML_PAIR_RUNS:-"ends2:1 ends2:2"}
read -r R1 R2 R3 <<< "$RUNS"
EPOCHS=${ML_EPOCHS:-5,$(seq -s, 10 30)}
TD=${ML_PAIR_TOKEN_DEVICES:-cuda:0,cuda:1}
TRAIN_SCRIPT=${ML_TRAIN_SCRIPT:-repro/colab/predictor_multi.py}
TRAIN_ABS=$(cd $ROOT/thread0 && readlink -f $TRAIN_SCRIPT)   # the trainer's path as a file (TRAIN_SCRIPT is relative to thread0)
TRAINER_SHA=d0a42d7f6479e9f90e9953756ba28839adb80d582d0716ca4676a93f62943afe   # predictor_multi.py of the 30-epoch test (Engineer's before-list: d0a42d7f...)
tag_of() { echo "${1%%:*}"; }
seed_of() { echo "${1##*:}"; }
name_of() { echo "$(tag_of $1)_s$(seed_of $1)"; }       # ends2:1 -> ends2_s1
model_of() { echo "${BASE}_$(name_of $1)"; }            # train_cloth_sim_h1f5_ends2_s1 (the names predictor_multi.py gives its files)
TAG=$(tag_of $R1); N1=$(name_of $R1); N2=$(name_of $R2); S1=$(seed_of $R1); S2=$(seed_of $R2)
PARAMS=$PAIR/params_${N1}_${N2}.json
LOGP=$OUT/train_${TAG}_s${S1}s${S2}.log
export CUDA_DEVICE_ORDER=PCI_BUS_ID
pj() { $LABPY -c "import json, sys; d = json.load(open('$PARAMS')); print(eval(sys.argv[1]))" "$1"; }   # a value of the params file (the expressions are fixed ones of this script)
pair_args() { echo "--runs \"$RUNS\" --train_dir $TRAIN --trainer $TRAIN_SCRIPT --token_devices $TD --extra \"${ML_EXTRA_ARGS:-}\" --vl1_tol ${ML_VL1_TOL:-1e-4} --vl1_action ${ML_VL1_ACTION:-stop} --poll_s ${MS_WATCH_POLL:-30} --after_min ${MS_WATCH_AFTER_MIN:-10}"; }

if [ "${MS_DRY:-0}" = 1 ]; then
  echo "MS_DRY=1, nothing is started. The steps: 1a_trainer_vl2, 1a2_pair_command, 1b_preconditions (GPU 0 and GPU 1: ${MS_GPU_NEED_MB:-21000} MiB free each, RAM ${MS_RAM_GB:-8} GB), 1c_split_$TAG, 1d_train_${N1}_${N2} (one process on both GPUs):"
  eval $LABPY $RESN/pair_command_ends2.py $(pair_args) --dry
  exit $?
fi
mkdir -p $OUT $CHK $TRAIN/split $PAIR
chain_init
say "chain $CHAIN_ABS sha256 $(sha256sum $CHAIN_ABS | cut -c1-16)...; trainer $TRAIN_ABS sha256 $(sha256sum $TRAIN_ABS | cut -c1-16)...; cwd at the start $START_CWD (the chain does not use it)"

trainer_vl2() {  # the trainer is the file of the 30-epoch test, and the VL2 record of that test (CPU check of the new epoch list) names the same files
  [ "${ML_SKIP_VL2:-0}" = 1 ] && { say "trainer and VL2 not required (ML_SKIP_VL2=1)"; return 0; }
  local f=$RESO/values/vl2.json
  [ -f $f ] || { say "missing $f: VL2 of the 30-epoch test; the training is not started; tell Lab"; return 1; }
  $LABPY - "$f" "$ROOT/thread0/repro/colab/predictor_multi.py" "$ROOT/thread0/repro/colab/predictor_long.py" "$SLIM" "$TRAINER_SHA" "$TRAIN_ABS" <<'PY'
import hashlib, json, sys
f, pm, pl, slim, want, trainer = sys.argv[1:7]
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
d = json.load(open(f))
bad = []
if d.get("pass") is not True:
    bad.append("pass is not true")
for key, path in (("predictor_multi", pm), ("predictor_long", pl), ("slim", slim)):
    if d.get("files", {}).get(key, {}).get("sha256") != sha(path):
        bad.append(f"{key}: the file now is not the file VL2 ran on")
if sha(pm) != want:
    bad.append("predictor_multi.py is not the file of the 30-epoch test (" + want[:8] + "...)")
if sha(trainer) != want:
    bad.append("the trainer that will run (" + trainer + ") is not predictor_multi.py of the 30-epoch test")
if bad:
    print("VL2 record " + f + ": " + "; ".join(bad))
    sys.exit(1)
print("trainer = predictor_multi.py of the 30-epoch test (sha256 " + want[:12] + "...), VL2 passed (" + f + ", made " + str(d.get("made_utc")) + ") on the same predictor_multi.py, predictor_long.py and slim file")
PY
  local rc=$?
  [ $rc = 0 ] || say "the trainer is not the 30-epoch test's or VL2 did not pass: the training is not started; tell Lab"
  return $rc
}

pair_command() {  # the ends2 pair command, made from the 30-epoch pair command and compared word by word
  [ -n "$R2" ] && [ -z "$R3" ] || { say "ML_PAIR_RUNS must name exactly two runs: '$RUNS'"; return 1; }
  eval $LABPY $RESN/pair_command_ends2.py $(pair_args) --out $PARAMS --compare_out ${PARAMS%.json}_compare.txt | cut -c1-500
  local rc=${PIPESTATUS[0]}
  [ "$rc" = 0 ] || { say "the ends2 command differs from the 30-epoch pair command in more than the output folder, --tag, --extra_split and --extra_train (or the 30-epoch files could not be read): not started"; return 1; }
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
  [ -f $TRAIN_ABS ] || { say "missing the trainer $TRAIN_ABS"; hard=1; }
  [ "$(tag_of $R1)" = "$(tag_of $R2)" ] && [ "$S1" != "$S2" ] || { say "the two runs need one tag and two seeds: $RUNS"; hard=1; }
  for r in $R1 $R2; do
    t=$(tag_of $r); s=$(seed_of $r)
    case "$t:$s" in ends2:[12]) ;; *) say "run $r: not ends2:1 or ends2:2 (VL1 has a reference for seeds 1 and 2 only)"; hard=1; continue ;; esac
    if ls $OUT/$(model_of $r)[._]* > /dev/null 2>&1 || ls $OUT/train_$(name_of $r).log > /dev/null 2>&1 || ls $OUT/train_${TAG}_s${S1}s${S2}.log > /dev/null 2>&1; then
      if [ "${ML_MOVE_OLD:-0}" = 1 ]; then
        local old=$TRAIN/old_$(date -u +%Y%m%dT%H%M%SZ); mkdir -p $old
        mv $OUT/$(model_of $r)[._]* $OUT/train_$(name_of $r).log $OUT/train_${TAG}_s${S1}s${S2}.log $old/ 2>/dev/null
        mv $TRAIN/DRIVER_DONE_$(name_of $r) $TRAIN/STOPPED_BY_WATCHER_$(name_of $r) $TRAIN/NOTIFY_LAB_VL1_$(name_of $r) $TRAIN/vl_checks_$(name_of $r).json $TRAIN/place_$(name_of $r).json \
           $TRAIN/watch_train_$(name_of $r).log $TRAIN/gpu_$(name_of $r).json $CHK/run_$(name_of $r).json $old/ 2>/dev/null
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

split_check_pair() {  # the training list of the pair command (the list the training will use), checked against the dataset files and the validation episodes
  local d=$TRAIN/split/${TAG}_pair c
  mkdir -p $d; cd $ROOT/thread0 || return 1
  c=$(pj "d['pair_cmd']"); c=${c//$OUT/$d}
  env CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 $c --list_only > $d/list_only.log 2>&1 || { tail -n 5 $d/list_only.log | cut -c1-250; return 1; }
  grep -E "^(base split|extra split|list only)" $d/list_only.log | cut -c1-220
  if [ "${ML_SKIP_SPLIT_CHECK:-0}" = 1 ]; then say "split check skipped (ML_SKIP_SPLIT_CHECK=1, a smoke run)"; return 0; fi
  env CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 python $RESN/check_split_ends2.py $d/${BASE}_${TAG}_split.json --params $PARAMS --out $CHK/split_${TAG}_pair.json | tail -n 14
  return ${PIPESTATUS[0]}
}

gpu_json() {  # gpu_json <cuda device> <gpu index> <file>: the GPU of one seed, for the record of its watcher
  local line; line=$(nvidia-smi --query-gpu=name,uuid,pci.bus_id,memory.total,driver_version --format=csv,noheader,nounits -i $2 2>/dev/null | head -n1)
  $LABPY -c "
import json, sys, time
f = [x.strip() for x in sys.argv[3].split(',')] + [None] * 5
json.dump({'cuda_device': sys.argv[1], 'gpu_index': int(sys.argv[2]), 'name': f[0], 'uuid': f[1], 'pci_bus_id': f[2], 'memory_total_mib': f[3], 'driver_version': f[4],
           'CUDA_VISIBLE_DEVICES': '0,1', 'CUDA_DEVICE_ORDER': 'PCI_BUS_ID', 'made_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}, open(sys.argv[4], 'w'), indent=1)" "$1" "$2" "$line" "$3"
}

place_json() {  # place_json <run name> <cuda device of the run> <gpu index of the run> <gpu index that makes the tokens> <command> <file>: where and with what software a run trains (the Engineer's "학습 장소")
  local name=$1 dev=$2 gi=$3 tgi=$4 cmd=$5 out=$6 line tline
  line=$(nvidia-smi --query-gpu=name,uuid,pci.bus_id,memory.total,driver_version --format=csv,noheader,nounits -i $gi 2>/dev/null | head -n1)
  tline=$(nvidia-smi --query-gpu=name,uuid,pci.bus_id,memory.total,driver_version --format=csv,noheader,nounits -i $tgi 2>/dev/null | head -n1)
  env CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 python - "$name" "$dev" "$gi" "$tgi" "$line" "$tline" "$cmd" "$out" "$TRAIN_ABS" "$CHAIN_ABS" <<'PY'
import hashlib, json, os, platform, socket, sys, time
name, dev, gi, tgi, line, tline, cmd, out, trainer, chain = sys.argv[1:11]
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest() if os.path.isfile(p) else None   # a missing file is a null, not a failure of the record
def gpu(l, idx):
    f = [x.strip() for x in l.split(",")] + [None] * 5
    return {"gpu_index": int(idx), "name": f[0], "uuid": f[1], "pci_bus_id": f[2], "memory_total_mib": f[3], "driver_version": f[4]}
import torch, torchvision
words = cmd.split()
d = {"run": name, "made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "host": socket.gethostname(), "chain": {"path": chain, "sha256": sha(chain)}, "trainer": {"path": trainer, "sha256": sha(trainer)},
     "command": cmd, "cuda_device_of_the_run": dev, "training_gpu": gpu(line, gi), "token_gpu": gpu(tline, tgi),
     "token_gpu_rule": "predictor_multi.py builds the encoder on the first device of --devices and encodes every split with it (--token_devices says where the tokens are kept)",
     "precision": {"tf32": "--tf32" in words, "bf16_autocast": "--amp" in words, "source": "the options --tf32 and --amp of the command"},
     "software": {"python": platform.python_version(), "torch": torch.__version__, "torchvision": torchvision.__version__, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version()}}
json.dump(d, open(out, "w"), indent=1)
print("place of " + name + ": GPU " + str(gi) + " " + str(d["training_gpu"]["name"]) + ", tokens on GPU " + str(tgi) + ", torch " + torch.__version__ + " written to " + out)
PY
  local rc=$?
  [ $rc = 0 ] || say "NOTE: the place record of $name could not be written (rc $rc): $out is missing, the training goes on without it"
  return $rc
}

train_pair() {  # one process on both GPUs, one VL1 watcher per seed, the markers DRIVER_DONE_<run>, then the finished-state check of each seed
  local c tp wp1 wp2 rc n vrc=0 ref r
  c=$(pj "d['pair_cmd']")
  cd $ROOT/thread0 || return 1
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  rm -f $TRAIN/STOPPED_BY_WATCHER_$N1 $TRAIN/NOTIFY_LAB_VL1_$N1 $TRAIN/STOPPED_BY_WATCHER_$N2 $TRAIN/NOTIFY_LAB_VL1_$N2
  gpu_json cuda:0 0 $TRAIN/gpu_$N1.json; gpu_json cuda:1 1 $TRAIN/gpu_$N2.json
  place_json $N1 cuda:0 0 0 "$c" $TRAIN/place_$N1.json; place_json $N2 cuda:1 1 0 "$c" $TRAIN/place_$N2.json   # the tokens are made on cuda:0 = GPU 0 (the first of --devices)
  say "$N1 trains on $(pj "d['cuda_devices']['$N1']") = GPU $($LABPY -c "import json; print(json.load(open('$TRAIN/gpu_$N1.json'))['name'])"), $N2 on $(pj "d['cuda_devices']['$N2']") = GPU $($LABPY -c "import json; print(json.load(open('$TRAIN/gpu_$N2.json'))['name'])")"
  env CUDA_VISIBLE_DEVICES=0,1 CUDA_DEVICE_ORDER=PCI_BUS_ID $c > $LOGP 2>&1 &
  tp=$!
  $LABPY $RESO/watch_train_p.py --pid $tp $(pj "d['watch']['$N1']") --gpu_file $TRAIN/gpu_$N1.json --stop_file $TRAIN/STOPPED_BY_WATCHER_$N1 > $TRAIN/watch_train_$N1.log 2>&1 &
  wp1=$!
  $LABPY $RESO/watch_train_p.py --pid $tp $(pj "d['watch']['$N2']") --gpu_file $TRAIN/gpu_$N2.json --stop_file $TRAIN/STOPPED_BY_WATCHER_$N2 > $TRAIN/watch_train_$N2.log 2>&1 &
  wp2=$!
  wait $tp; rc=$?
  wait $wp1 2>/dev/null; wait $wp2 2>/dev/null  # each watcher looks once more when the process has ended and writes vl_checks_<run>.json
  for n in $N1 $N2; do echo "$rc $(date -u +%FT%TZ)" > $TRAIN/DRIVER_DONE_$n; done
  echo "$rc $(date -u +%FT%TZ)" > $TRAIN/DRIVER_DONE
  say "training of $N1 and $N2 ended with rc $rc"
  for n in $N1 $N2; do [ -f $TRAIN/NOTIFY_LAB_VL1_$n ] && say "NOTIFY LAB: VL1 ($n), $(tr -d '\n' < $TRAIN/NOTIFY_LAB_VL1_$n | cut -c1-300)"; done
  for n in $N1 $N2; do [ -f $TRAIN/STOPPED_BY_WATCHER_$n ] && { say "stopped by the watcher of $n (both seeds are one process): $(tr -d '\n' < $TRAIN/STOPPED_BY_WATCHER_$n | cut -c1-300)"; rc=3; }; done
  [ "$rc" = 0 ] || return $rc
  ref=$TRAIN/split/${TAG}_pair/${BASE}_${TAG}_split.json   # the list that 1c made and checked; the run's own list must equal it byte for byte
  for r in $R1 $R2; do
    n=$(name_of $r)
    env PYTHONDONTWRITEBYTECODE=1 python $RESO/verify_run_l.py --out_dir $OUT --model $(model_of $r) --split_json ${BASE}_${TAG}_split.json --split_ref $ref \
      --epochs $EPOCHS --steps_per_epoch ${ML_STEPS_PER_EPOCH:-4125} --out $CHK/run_$n.json | tail -n 2
    [ ${PIPESTATUS[0]} = 0 ] || vrc=1
  done
  return $vrc
}

step 1a_trainer_vl2 trainer_vl2
step 1a2_pair_command pair_command
step 1b_preconditions preconditions
step 1c_split_$TAG split_check_pair
if [ "${ML_STOP_BEFORE_TRAIN:-0}" = 1 ]; then  # a preflight: the steps 1a-1c with the real trainer, the real GPU and RAM numbers and the real list, no process is started (use a scratch MS_OUT)
  echo "$(date -u +%FT%TZ) steps $(wc -l < $STEPS) all rc 0, no training started" > $TRAIN/PREFLIGHT_DONE
  say "ML_STOP_BEFORE_TRAIN=1: the steps 1a-1c passed, the training is not started (marker $TRAIN/PREFLIGHT_DONE)"
  exit 0
fi
step 1d_train_${N1}_${N2} train_pair
chain_done
