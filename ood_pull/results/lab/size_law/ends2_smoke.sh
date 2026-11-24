#!/bin/bash
# CPU smoke test of run_train_ends2.sh with a fake trainer (CC6 small checks; Coder 2026-11-19). No GPU process is started: the fake trainer (fake_trainer_ends2.py) writes the files of a training in about 10 seconds and the
# chain's other steps (the command, the preconditions, the real --list_only and its check, the watchers, verify_run_l.py, the markers, the place record) run for real. It never touches runs/lab/size_law/train:
# every scenario has its own MS_OUT below $PS (default runs/lab/size_law_smoke). GPU 0 and GPU 1 are only asked for their free memory (nvidia-smi --query).
# Scenarios (the expected result is checked and printed; the exit code is 0 when every one is as expected):
#   preflight  the REAL trainer, ML_STOP_BEFORE_TRAIN=1: the steps 1a-1c pass (trainer = the 30-epoch trainer and VL2, the command, the preconditions with MS_FORCE=1, the real list and its check) and no process is started
#   good       fake trainer with the right epoch-0 losses, started with a RELATIVE path from the work root: rc 0, TRAIN_DONE, both seeds verified (22 weights files, steps_total), no stop marker, place records with the chain's sha256
#   abs        the same, started from / with the absolute path: the result does not depend on the current directory
#   rel2       the same, started from the folder of the chain with the path ./run_train_ends2.sh ($0 is relative and the chain changes directory several times)
#   bad2       FAKE_BAD_VL1=2: the epoch-0 loss of seed 2 is 0.1 % off: the VL1 watcher of seed 2 stops the process, STOPPED_BY_WATCHER_ends2_s2 and NOTIFY_LAB_VL1_ends2_s2 are written, rc 3, TRAIN_FAILED
#   bad1       FAKE_BAD_VL1=1: the same for seed 1
#   fakevl2    the fake trainer without ML_SKIP_VL2: step 1a refuses (the trainer is not the 30-epoch trainer)
#   again      a copy of the finished `good` run started again: step 1b refuses (outputs of an earlier start exist), nothing is started
#   gpu        MS_GPU_NEED_MB=900000 without MS_FORCE: step 1b refuses (GPU memory)
#   ram        MS_RAM_GB=9999 without MS_FORCE: step 1b refuses (RAM)
#   dry        MS_DRY=1: the command is printed and nothing is created
# usage: bash ${DINO_WORK:?set DINO_WORK}/results/lab/size_law/ends2_smoke.sh      (about 4 minutes; log lines to stdout, details in $PS/<scenario>.log)
ROOT=${DINO_WORK:?set DINO_WORK}
RESN=$ROOT/results/lab/size_law
CHAIN=$RESN/run_train_ends2.sh
FAKE=$RESN/fake_trainer_ends2.py
PS=${PS_OUT:-$ROOT/runs/lab/size_law_smoke}
PY="$ROOT/le-wm/.venv/bin/python -I -B"
say() { echo "[$(date -u +%FT%TZ)] $*"; }
for n in preflight good abs rel2 bad2 bad1 fakevl2 again gpu ram dry; do [ -e $PS/$n ] && { say "$PS/$n exists: move or delete it first"; exit 2; }; done
mkdir -p $PS
NBAD=0
# chain <scenario> <cwd> <chain path as given> [VAR=value ...]: one start of the chain in a clean environment, rc in $PS/<scenario>.rc
chain() {
  local n=$1 cwd=$2 path=$3; shift 3
  ( cd $cwd && env -i HOME=$HOME PATH=/usr/local/bin:/usr/bin:/bin LANG=C.UTF-8 MS_OUT=$PS/$n MS_WATCH_POLL=2 "$@" bash $path > $PS/$n.log 2>&1 ); echo $? > $PS/$n.rc
}
rc_of() { cat $PS/$1.rc; }
# expect <scenario> <description> <python expression over j=...>: prints ok / BAD
pj() { $PY -c "
import json, os, sys, hashlib
P = '$PS/$1/train'
def J(f): return json.load(open(P + '/' + f))
def T(f): return open(P + '/' + f).read()
def E(f): return os.path.exists(P + '/' + f)
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
print(bool($2))" 2>&1 | tail -n 1; }
expect() {  # expect <scenario> <description> <python expression>
  local r; r=$(pj "$1" "$3")
  if [ "$r" = True ]; then say "  ok   [$1] $2"; else say "  BAD  [$1] $2 (got: $r)"; NBAD=$((NBAD + 1)); fi
}
expect_rc() {  # expect_rc <scenario> <description> <expected rc or 'nonzero'>
  local rc; rc=$(rc_of $1)
  if { [ "$3" = nonzero ] && [ "$rc" != 0 ]; } || [ "$rc" = "$3" ]; then say "  ok   [$1] $2 (rc $rc)"; else say "  BAD  [$1] $2 (rc $rc, expected $3)"; NBAD=$((NBAD + 1)); fi
}
expect_log() {  # expect_log <scenario> <description> <grep pattern in the log>
  if grep -q -E "$3" $PS/$1.log; then say "  ok   [$1] $2"; else say "  BAD  [$1] $2 (no line matches: $3)"; NBAD=$((NBAD + 1)); fi
}
expect_no_log() {
  if grep -q -E "$3" $PS/$1.log; then say "  BAD  [$1] $2 (a line matches: $3)"; NBAD=$((NBAD + 1)); else say "  ok   [$1] $2"; fi
}
FAKEENV="ML_TRAIN_SCRIPT=$FAKE ML_SKIP_VL2=1 MS_FORCE=1 FAKE_SLEEP=0.2"
CHAIN_SHA=$(sha256sum $CHAIN | cut -d' ' -f1)

say "preflight: the real trainer, steps 1a-1c only"
chain preflight $ROOT results/lab/size_law/run_train_ends2.sh MS_FORCE=1 ML_STOP_BEFORE_TRAIN=1
expect_rc preflight "the chain ended with rc 0" 0
expect_log preflight "step 1a: trainer = the 30-epoch predictor_multi.py and VL2 passed" "trainer = predictor_multi.py of the 30-epoch test .*VL2 passed"
expect preflight "steps 1a, 1a2, 1b, 1c_split_ends2 all rc 0 and nothing else" "[l.split()[:2] for l in T('steps.txt').splitlines()] == [['1a_trainer_vl2', '0'], ['1a2_pair_command', '0'], ['1b_preconditions', '0'], ['1c_split_ends2', '0']]"
expect preflight "the split check passed (3,800 episodes, no overlap)" "J('check/split_ends2_pair.json')['pass'] is True and J('check/split_ends2_pair.json')['total']['in_lists'] == 3800"
expect preflight "no training output: train/out has no file, no DRIVER_DONE, no gpu or place record" "not os.listdir(P + '/out') and not E('DRIVER_DONE') and not E('gpu_ends2_s1.json') and not E('place_ends2_s1.json') and E('PREFLIGHT_DONE') and not E('TRAIN_DONE')"
expect preflight "params file: the command has the four differences only" "J('pair/params_ends2_s1_ends2_s2.json')['only_the_four_differences'] is True and J('pair/params_ends2_s1_ends2_s2.json')['watch_equal_apart_from_names'] is True"

say "good: fake trainer, right losses, relative start path from the work root"
chain good $ROOT results/lab/size_law/run_train_ends2.sh $FAKEENV
expect_rc good "the chain ended with rc 0" 0
expect good "TRAIN_DONE written, no TRAIN_FAILED" "E('TRAIN_DONE') and not E('TRAIN_FAILED')"
expect good "DRIVER_DONE_ends2_s1, _s2 and DRIVER_DONE have rc 0" "all(T(f).split()[0] == '0' for f in ('DRIVER_DONE_ends2_s1', 'DRIVER_DONE_ends2_s2', 'DRIVER_DONE'))"
expect good "no STOPPED_BY_WATCHER and no NOTIFY_LAB_VL1 file" "not any(E(f) for f in ('STOPPED_BY_WATCHER_ends2_s1', 'STOPPED_BY_WATCHER_ends2_s2', 'NOTIFY_LAB_VL1_ends2_s1', 'NOTIFY_LAB_VL1_ends2_s2'))"
expect good "verify_run_l.py: both seeds pass, 22 weights files each, steps_total 4125 x 30, the list equals the list of step 1c" "all(J('check/run_ends2_s%d.json' % s)['pass'] is True for s in (1, 2))"
expect good "VL1: relative difference of the epoch-0 loss within 1e-4 and the eleven validation losses all within it (both seeds)" "all(J('vl_checks_ends2_s%d.json' % s)['vl1']['above_tolerance'] is False and J('vl_checks_ends2_s%d.json' % s)['validation_losses_epoch0']['all_within_tolerance'] is True for s in (1, 2))"
expect good "the watcher records name the GPU of each seed (gpu_ends2_s1.json cuda:0 GPU 0, gpu_ends2_s2.json cuda:1 GPU 1)" "J('gpu_ends2_s1.json')['gpu_index'] == 0 and J('gpu_ends2_s2.json')['gpu_index'] == 1 and J('vl_checks_ends2_s2.json')['gpu']['cuda_device'] == 'cuda:1'"
expect good "place records: chain path and sha256 present and equal to the file's (the relative start path), token GPU 0, tf32 and amp" "all(J('place_ends2_s%d.json' % s)['chain']['sha256'] == '$CHAIN_SHA' and J('place_ends2_s%d.json' % s)['chain']['path'] == '$CHAIN' and J('place_ends2_s%d.json' % s)['token_gpu']['gpu_index'] == 0 and J('place_ends2_s%d.json' % s)['precision']['tf32'] and J('place_ends2_s%d.json' % s)['precision']['bf16_autocast'] for s in (1, 2))"
expect good "the run's list equals the list of step 1c byte for byte" "open(P + '/out/train_cloth_sim_h1f5_ends2_split.json', 'rb').read() == open(P + '/split/ends2_pair/train_cloth_sim_h1f5_ends2_split.json', 'rb').read()"

say "abs: the same, started from / with the absolute path"
chain abs / $CHAIN $FAKEENV
expect_rc abs "the chain ended with rc 0" 0
expect abs "TRAIN_DONE, both seeds verified, place records with the chain's sha256 and path" "E('TRAIN_DONE') and all(J('check/run_ends2_s%d.json' % s)['pass'] is True and J('place_ends2_s%d.json' % s)['chain']['sha256'] == '$CHAIN_SHA' for s in (1, 2))"

say "rel2: the same, started from the folder of the chain with ./run_train_ends2.sh"
chain rel2 $RESN ./run_train_ends2.sh $FAKEENV
expect_rc rel2 "the chain ended with rc 0" 0
expect rel2 "TRAIN_DONE, both seeds verified, place records with the chain's sha256 and path" "E('TRAIN_DONE') and all(J('check/run_ends2_s%d.json' % s)['pass'] is True and J('place_ends2_s%d.json' % s)['chain']['sha256'] == '$CHAIN_SHA' and J('place_ends2_s%d.json' % s)['chain']['path'] == '$CHAIN' for s in (1, 2))"

say "bad2: the epoch-0 loss of seed 2 is 0.1 % off"
chain bad2 $ROOT results/lab/size_law/run_train_ends2.sh $FAKEENV FAKE_SLEEP=0.5 FAKE_BAD_VL1=2
expect_rc bad2 "the chain failed (rc 3: stopped by the watcher)" 3
expect bad2 "STOPPED_BY_WATCHER_ends2_s2 and NOTIFY_LAB_VL1_ends2_s2 are written, none for seed 1" "E('STOPPED_BY_WATCHER_ends2_s2') and E('NOTIFY_LAB_VL1_ends2_s2') and not E('STOPPED_BY_WATCHER_ends2_s1') and not E('NOTIFY_LAB_VL1_ends2_s1')"
expect bad2 "the stop file names the rule VL1 and a relative difference above 1e-4" "J('STOPPED_BY_WATCHER_ends2_s2')['violations'][0]['rule'] == 'VL1' and J('STOPPED_BY_WATCHER_ends2_s2')['violations'][0]['relative_difference'] > 1e-4"
expect bad2 "the process was stopped before epoch 30 (fewer than 31 records in the log of seed 2) and TRAIN_FAILED is written" "len(T('out/train_cloth_sim_h1f5_ends2_s2.jsonl').splitlines()) < 31 and E('TRAIN_FAILED') and not E('TRAIN_DONE')"
expect bad2 "verify_run_l.py did not run (no check/run_ends2_s2.json)" "not E('check/run_ends2_s2.json')"
expect_log bad2 "the chain log says NOTIFY LAB: VL1 (ends2_s2)" "NOTIFY LAB: VL1 \(ends2_s2\)"

say "bad1: the epoch-0 loss of seed 1 is 0.1 % off"
chain bad1 $ROOT results/lab/size_law/run_train_ends2.sh $FAKEENV FAKE_SLEEP=0.5 FAKE_BAD_VL1=1
expect_rc bad1 "the chain failed (rc 3)" 3
expect bad1 "STOPPED_BY_WATCHER_ends2_s1 and NOTIFY_LAB_VL1_ends2_s1 are written, none for seed 2" "E('STOPPED_BY_WATCHER_ends2_s1') and E('NOTIFY_LAB_VL1_ends2_s1') and not E('STOPPED_BY_WATCHER_ends2_s2') and not E('NOTIFY_LAB_VL1_ends2_s2')"

say "fakevl2: the fake trainer without ML_SKIP_VL2"
chain fakevl2 $ROOT results/lab/size_law/run_train_ends2.sh ML_TRAIN_SCRIPT=$FAKE MS_FORCE=1
expect_rc fakevl2 "the chain refused (rc 1)" 1
expect_log fakevl2 "step 1a says the trainer is not the 30-epoch trainer" "is not predictor_multi.py of the 30-epoch test"
expect fakevl2 "nothing was started: steps.txt has the one failed step, no pair params file, TRAIN_FAILED" "T('steps.txt').split()[:2] == ['1a_trainer_vl2', '1'] and not E('pair/params_ends2_s1_ends2_s2.json') and E('TRAIN_FAILED')"

say "again: the finished run good started again (copy)"
cp -a $PS/good $PS/again
chain again $ROOT results/lab/size_law/run_train_ends2.sh $FAKEENV
expect_rc again "the chain refused (rc 1)" 1
expect_log again "step 1b says outputs exist" "outputs exist in .*train/out"
expect_no_log again "no training was started" "training of ends2_s1 and ends2_s2 ended"
expect again "the earlier outputs are untouched (the log of seed 1 has 31 records)" "len(T('out/train_cloth_sim_h1f5_ends2_s1.jsonl').splitlines()) == 31"

say "gpu: MS_GPU_NEED_MB=900000, no MS_FORCE"
chain gpu $ROOT results/lab/size_law/run_train_ends2.sh ML_TRAIN_SCRIPT=$FAKE ML_SKIP_VL2=1 MS_GPU_NEED_MB=900000
expect_rc gpu "the chain refused (rc 1)" 1
expect_log gpu "step 1b reports the free GPU memory against the need" "GPU 0 .* memory free [0-9]+ MiB, needs 900000"
expect gpu "nothing was started: no out file, TRAIN_FAILED" "not os.listdir(P + '/out') and E('TRAIN_FAILED') and not E('DRIVER_DONE')"

say "ram: MS_RAM_GB=9999, no MS_FORCE (and MS_GPU_NEED_MB=1)"
chain ram $ROOT results/lab/size_law/run_train_ends2.sh ML_TRAIN_SCRIPT=$FAKE ML_SKIP_VL2=1 MS_GPU_NEED_MB=1 MS_RAM_GB=9999
expect_rc ram "the chain refused (rc 1)" 1
expect_log ram "step 1b reports the RAM against the need" "RAM available [0-9]+ GB, needs 9999"
expect ram "nothing was started: no out file, TRAIN_FAILED" "not os.listdir(P + '/out') and E('TRAIN_FAILED') and not E('DRIVER_DONE')"

say "dry: MS_DRY=1 prints the command and creates nothing"
( cd / && env -i HOME=$HOME PATH=/usr/local/bin:/usr/bin:/bin LANG=C.UTF-8 MS_DRY=1 MS_OUT=$PS/dry bash $CHAIN > $PS/dry.log 2>&1 ); echo $? > $PS/dry.rc
expect_rc dry "rc 0" 0
expect_log dry "the command line is printed (python repro/colab/predictor_multi.py ... --tag ends2 ...)" "^cd .*thread0 && env CUDA_VISIBLE_DEVICES=0,1 CUDA_DEVICE_ORDER=PCI_BUS_ID python repro/colab/predictor_multi.py .* --tag ends2 --extra_split a026_train,a248_train .* --base_train none"
[ ! -e $PS/dry ] && say "  ok   [dry] no folder created ($PS/dry does not exist)" || { say "  BAD  [dry] $PS/dry was created"; NBAD=$((NBAD + 1)); }
say "smoke test done: $NBAD expectations not met"
[ $NBAD = 0 ]
