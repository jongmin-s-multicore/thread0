#!/bin/bash
# CPU smoke test of run_eval_law.sh (CC4, CC7 small checks; Coder 2026-11-19). The chain runs to the end on the CPU (MS_DEVICE=cpu, 2 episodes per split, no GPU) with the REAL checkpoints of the 30-epoch test (read only), a FAKE ladder data root
# and fake ends2 training states, all below $PS (default runs/lab/size_law_eval_smoke). Nothing is written to runs/lab/size_law/eval, to train_runs or to the ladder root: DINO_TRAIN is a scratch folder whose model folders are links to the
# real ones (so the merge of the fake ends2 states writes into the scratch folder only), the ladder root is a folder of links to cloth_sim test splits (a020_test_n1 -> a060_test, ...: 2 episodes are enough), the VL4 records are fake files.
# What it shows (each is checked; the exit code is 0 when all are as expected):
#   main      one start of all four jobs (all9, mid4L, ind, ends2; one seed, one epoch each, ends2 with the epochs 15 and 30): rc 0, every part passes check_complete_law.py, the markers EVAL_DONE_<job>, the merge and its check
#             for ends2, parts with start step 4 hold NaN at the steps 0-4, the GPU name "cpu" is in every part, no ends2 folder in the real train_runs
#   rerun     one part deleted, the same job started again: only that part is evaluated, the others are skipped, complete again
#   abs       the job ind started from / with the absolute path: the chain does not depend on the current directory
#   vl4fail   a VL4 record that does not pass: the chain refuses before any part, nothing is evaluated
#   norungs   no rung list: the chain ends with rc 2 and says so
#   dry       MS_DRY=1 prints the plan and the commands and creates nothing; without s1.json the rungs file is used, with s1.json its final list; LAW_RUNGS with LAW_N3_RUNGS overrides
#   fallback  no s1.json: the job ind with the rungs of rungs.json (a020, a015, a350: written by select_rungs.py from a fake stage0.json)
#   empty     an s1.json with no rung on either side: the chain ends with rc 2 (no fallback to rungs.json)
#   unit      test_law_plan.py: the rung resolution with hand-made rungs.json and s1.json (one rung without n3, S1 drops a rung, the overrides, the errors)
#   negative  check_complete_law.py on copies of the parts of `main`: a part missing, an unreadable file, other episode names, another start step, a label missing, another GPU (no VL4 record), another script sha256, another data root,
#             another n3 set (the ladder n3 part must have the rungs with n3 only), a rung that S1 dropped expected again
#             each is found (the check fails for that reason)
# usage: bash ${DINO_WORK:?set DINO_WORK}/results/lab/size_law/law_eval_smoke.sh      (about 12 minutes; use tmux: tmux new -d -s law-smoke "bash ... 2>&1 | tee runs/lab/size_law/check/law_eval_smoke.log")
ROOT=${DINO_WORK:?set DINO_WORK}
RESN=$ROOT/results/lab/size_law
CHAIN=$RESN/run_eval_law.sh
PS=${PS_OUT:-$ROOT/runs/lab/size_law_eval_smoke}
PY="$ROOT/le-wm/.venv/bin/python -I -B"
say() { echo "[$(date -u +%FT%TZ)] $*"; }
[ -e $PS ] && { say "$PS exists: move or delete it first"; exit 2; }
mkdir -p $PS/dino_train/outputs $PS/ladder $PS/vl4 $PS/vl4_bad $PS/train/out
NBAD=0
# ---- the scratch world
for m in train_cloth_sim_h1f5 train_cloth_sim_h1f5_all9_s1 train_cloth_sim_h1f5_mid4L_s0 train_cloth_sim_h1f5_ind_s1 train_cloth_sim_h1f5_mid4_s1; do ln -s $ROOT/train_runs/outputs/$m $PS/dino_train/outputs/$m; done
CS=${DATASET_DIR:-${DINO_WORK:?set DINO_WORK}/data}/cloth_sim
ln -s $CS/a060_test $PS/ladder/a020_test_n1; ln -s $CS/a080_test $PS/ladder/a020_test_n3; ln -s $CS/a040_test $PS/ladder/a015_test_n1   # a015 has no n3 split
ln -s $CS/a200_test $PS/ladder/a350_test_n1; ln -s $CS/a160_test $PS/ladder/a350_test_n3
for s in a026 ind a248; do ln -s $CS/${s}_test $PS/ladder/${s}_test_n1; ln -s $CS/${s}_test $PS/ladder/${s}_test_n3; done
echo '{"pass": true, "note": "fake VL4 record of the smoke test"}' > $PS/vl4/vl4.json
echo '{"pass": false, "note": "fake VL4 record that does not pass"}' > $PS/vl4_bad/vl4.json
# rungs.json: select_rungs.py's own main on a FAKE stage0.json (candidates a020, a015, a350 pass; n3 for a020 and a350): small a020, a015, large a350, n3_usable a015 false
$PY -c "
import json, sys
sys.path.insert(0, '$RESN')
import select_rungs as SR
names = SR.SIDES['small']['all'] + SR.SIDES['large']['all']
json.dump({'rule': 'fake stage0 of the smoke test', 'candidates': {n: {'candidate_passes': n in ('a020', 'a015', 'a350'), 'n3_usable': n in ('a020', 'a350')} for n in names}}, open('$PS/stage0_fake.json', 'w'))
sys.exit(SR.main(['$PS/stage0_fake.json', '$PS/rungs.json']))
" > /dev/null || { say "could not make the fake rungs.json"; exit 1; }
# s1.json by hand (the format of s1_check.py): S1 dropped a015 (S0f on its test data) and removed the n3 of a350: the final rungs are a020 (with n3) and a350 (n1 only)
cat > $PS/s1.json <<'JSON'
{"made_by": "s1_check.py (hand-made for the smoke test)", "rungs_after_s1": {"small": {"rungs": ["a020"], "dropped_by_s1": ["a015"], "n3_usable_after_s1": {"a020": true}},
 "large": {"rungs": ["a350"], "dropped_by_s1": [], "n3_usable_after_s1": {"a350": false}}}}
JSON
echo '{"rungs_after_s1": {"small": {"rungs": [], "dropped_by_s1": ["a020"], "n3_usable_after_s1": {}}, "large": {"rungs": [], "dropped_by_s1": ["a350"], "n3_usable_after_s1": {}}}}' > $PS/s1_empty.json
say "fake ends2 training states (the modules of all9 seed 1 epoch 30; epoch 15 with one tensor changed)"
( cd $ROOT/thread0 && . repro/env.sh > /dev/null && env CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 python - $ROOT/train_runs/outputs/train_cloth_sim_h1f5_all9_s1/checkpoints/model_30.pth $PS/train/out <<'PY'
import sys, torch
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
for ep in (15, 30):
    st = {k: {n: t.clone() for n, t in ck[k].state_dict().items()} for k in ("predictor", "action_encoder", "proprio_encoder")}
    if ep == 15:
        n = next(n for n, t in st["predictor"].items() if t.dtype.is_floating_point)
        st["predictor"][n] = st["predictor"][n] + 1e-3
    st["epoch"] = ep
    torch.save(st, f"{sys.argv[2]}/train_cloth_sim_h1f5_ends2_s1_ep{ep}.pt")
print("fake states written")
PY
) || { say "could not make the fake states"; exit 1; }
BASEENV="HOME=$HOME PATH=/usr/local/bin:/usr/bin:/bin LANG=C.UTF-8 DINO_TRAIN=$PS/dino_train LAW_LADDER_ROOT=$PS/ladder LAW_S1_FILE=$PS/s1.json LAW_RUNGS_FILE=$PS/rungs.json MS_DEVICE=cpu MS_GPU= MS_MAX_EPS=2 ML_EXPECT_GPU= ML_SKIP_TRAIN_CHECK=1 MS_TRAIN_OUT=$PS/train/out MS_FORCE=1 OMP_NUM_THREADS=6 MS_WATCH_POLL=2"
SMALL="LAW_SEEDS_ALL9=1 LAW_EPOCHS_ALL9=30 LAW_SEEDS_MID4L=0 LAW_EPOCHS_MID4L=30 LAW_SEEDS_IND=1 LAW_EPOCHS_IND=15 LAW_SEEDS_ENDS2=1 LAW_EPOCHS_ENDS2_LADDER=30 LAW_EPOCHS_ENDS2_NINE=15,30"
chain() {  # chain <scenario> <cwd> <chain path as given> [VAR=value ...]: one start of the chain in a clean environment, rc in $PS/<scenario>.rc
  local n=$1 cwd=$2 path=$3; shift 3
  ( cd $cwd && env -i $BASEENV MS_OUT=$PS/$n "$@" bash $path > $PS/$n.log 2>&1 ); echo $? > $PS/$n.rc
}
rc_of() { cat $PS/$1.rc; }
pj() { $PY -c "
import json, os, sys, hashlib
import numpy as np
E = '$PS/$1/eval'
def J(f): return json.load(open(E + '/' + f))
def T(f): return open(E + '/' + f).read()
def X(f): return os.path.exists(E + '/' + f)
def Z(f): return np.load(E + '/' + f)
def M(f): return json.loads(str(Z(f)['meta']))
print(bool($2))" 2>&1 | tail -n 1; }
expect() { local r; r=$(pj "$1" "$3"); if [ "$r" = True ]; then say "  ok   [$1] $2"; else say "  BAD  [$1] $2 (got: $r)"; NBAD=$((NBAD + 1)); fi; }
expect_rc() { local rc; rc=$(rc_of $1); if { [ "$3" = nonzero ] && [ "$rc" != 0 ]; } || [ "$rc" = "$3" ]; then say "  ok   [$1] $2 (rc $rc)"; else say "  BAD  [$1] $2 (rc $rc, expected $3)"; NBAD=$((NBAD + 1)); fi; }
expect_log() { if grep -q -E "$3" $PS/$1.log; then say "  ok   [$1] $2"; else say "  BAD  [$1] $2 (no line matches: $3)"; NBAD=$((NBAD + 1)); fi; }
expect_cnt() {  # expect_cnt <scenario> <description> <pattern> <count>
  local n; n=$(grep -c -E "$3" $PS/$1.log); if [ "$n" = "$4" ]; then say "  ok   [$1] $2 ($n)"; else say "  BAD  [$1] $2 (found $n, expected $4)"; NBAD=$((NBAD + 1)); fi
}
ENV_SHA=$(sha256sum $RESN/run_eval_law.sh | cut -c1-12)
say "smoke test of run_eval_law.sh ($ENV_SHA...), scratch world $PS"

say "main: all four jobs, relative start path from the work root"
chain main $ROOT results/lab/size_law/run_eval_law.sh $SMALL ML_EVAL_JOBS="all9 mid4L ind ends2" ML_SKIP_VL4= VL4_DIR=$PS/vl4
expect_rc main "the chain ended with rc 0" 0
expect main "EVAL_DONE for the four jobs" "all(X('EVAL_DONE_' + j) for j in ('all9', 'mid4L', 'ind', 'ends2')) and not [f for f in os.listdir(E) if f.startswith('EVAL_FAILED')]"
expect main "the parts of the plan are there (6 + 1 + 1 + 2 parts, each with its rc 0)" "sorted(f for f in os.listdir(E) if f.endswith('.npz')) == sorted('part_%s.npz' % p for p in ('all9_s1_ln1', 'all9_s1_ln3', 'all9_s1_ln1s4', 'all9_s1_bn1', 'all9_s1_bn1s4', 'all9_s1_bn3', 'mid4L_s0_ln1', 'ind_s1_ln1', 'ends2_s1_ln1', 'ends2_s1_nine')) and all(T(f) .strip() == '0' for f in os.listdir(E) if f.endswith('.rc'))"
expect main "check_complete_law.py of every job passes (complete_law_<job>.json complete true)" "all(J('check/complete_law_%s.json' % j)['complete'] is True for j in ('all9', 'mid4L', 'ind', 'ends2'))"
expect main "labels: all9_s1_e30, mid4L_s0_e30, ind_s1_e15, ends2_s1_e15 and e30 (the nine-size part), ends2_s1_e30 (ladder)" "sorted(M('part_all9_s1_ln1.npz')['models']) == ['all9_s1_e30'] and sorted(M('part_mid4L_s0_ln1.npz')['models']) == ['mid4L_s0_e30'] and sorted(M('part_ind_s1_ln1.npz')['models']) == ['ind_s1_e15'] and sorted(M('part_ends2_s1_nine.npz')['models']) == ['ends2_s1_e15', 'ends2_s1_e30'] and sorted(M('part_ends2_s1_ln1.npz')['models']) == ['ends2_s1_e30']"
expect main "the rungs come from s1.json (a020, a350; a015 was dropped by S1); only a020 has n3: the ladder n3 part has the size a020 only, the n1 parts have a020 and a350, the baselines the three in-range sizes; the nine-size part the nine sizes; 2 episodes each, the episode names equal those of the split" "M('part_all9_s1_ln1.npz')['sizes'] == ['a020', 'a350'] and M('part_all9_s1_ln3.npz')['sizes'] == ['a020'] and M('part_all9_s1_ln1s4.npz')['sizes'] == ['a020', 'a350'] and M('part_all9_s1_bn3.npz')['sizes'] == ['a026', 'ind', 'a248'] and M('part_all9_s1_bn1.npz')['sizes'] == ['a026', 'ind', 'a248'] and len(M('part_ends2_s1_nine.npz')['sizes']) == 9 and M('part_ends2_s1_ln1.npz')['sizes'] == ['a020', 'a350'] and list(Z('part_all9_s1_ln1.npz')['a020/names']) == ['episode_00000.mp4', 'episode_00001.mp4'] and len(Z('part_ends2_s1_nine.npz')['a125/kf']) == 2"
expect main "no part has the dropped rung a015, and no part has a350 in the ladder n3 condition (a350 has no n3 after S1)" "not any(k.startswith('a015/') for f in os.listdir(E) if f.endswith('.npz') for k in Z(f).files) and not any(k.startswith('a350/') for k in Z('part_all9_s1_ln3.npz').files)"
expect main "the V-complete record names the rungs, the n3 rungs and the source (s1.json)" "J('check/complete_law_all9.json')['rungs'] == ['a020', 'a350'] and J('check/complete_law_all9.json')['n3_rungs'] == ['a020'] and 's1.json' in J('check/complete_law_all9.json')['rungs_source'] and 'dropped by S1: a015' in J('check/complete_law_all9.json')['rungs_source']"
expect main "the V-complete record says which list compared the checkpoint sha256 (before_list: the Engineer's file, or none)" "set(J('check/complete_law_all9.json')['checkpoint_sha256_compared_with']) == {'before_list', 'merge_check', 'none'} and all(r['checkpoint_sha256_compared_with'] for r in J('check/complete_law_all9.json')['parts'])"
expect_log main "the chain log names the rungs, the rungs with n3 and the source" "rungs a020,a350, rungs with n3 a020, rungs from s1.json"
expect main "the part meta holds the start step (0 for ln1, ln3, bn1, bn3, 4 for ln1s4 and bn1s4), the root, the split format, the GPU name cpu, the eval3 script and its sha256" "[M('part_all9_s1_%s.npz' % c)['start_step'] for c in ('ln1', 'ln3', 'ln1s4', 'bn1', 'bn1s4', 'bn3')] == [0, 0, 4, 0, 4, 0] and M('part_all9_s1_ln3.npz')['split_fmt'] == '{size}_test_n3' and M('part_all9_s1_ln3.npz')['root'] == '$PS/ladder' and M('part_all9_s1_ln1.npz')['gpu_name'] == 'cpu' and M('part_all9_s1_ln1.npz')['script'] == 'cloth_size_eval3.py' and M('part_ends2_s1_nine.npz')['script'] == 'cloth_size_eval2.py' and M('part_ends2_s1_nine.npz')['script_sha256'].startswith('55be0000')"
expect main "start-4 parts: px is NaN at the steps 0-4 and finite at the steps 5-12; start-0 parts: finite everywhere" "np.isnan(Z('part_all9_s1_ln1s4.npz')['a020/px/all9_s1_e30'][:, :5]).all() and np.isfinite(Z('part_all9_s1_ln1s4.npz')['a020/px/all9_s1_e30'][:, 5:]).all() and np.isfinite(Z('part_all9_s1_ln1.npz')['a020/px/all9_s1_e30']).all()"
expect main "ends2: merged checkpoints for the epochs 15 and 30 are in the scratch DINO_TRAIN and the merge check passes (trained tensors equal the state, frozen equal the base)" "os.path.exists('$PS/dino_train/outputs/train_cloth_sim_h1f5_ends2_s1/checkpoints/model_15.pth') and os.path.exists('$PS/dino_train/outputs/train_cloth_sim_h1f5_ends2_s1/checkpoints/model_30.pth') and J('check/merge_check_ends2_s1.json')['pass'] is True"
expect main "no ends2 folder in the real train_runs/outputs" "not [d for d in os.listdir('$ROOT/train_runs/outputs') if 'ends2' in d]"
expect main "the checkpoint table of a part has path and sha256 of the checkpoint of the label" "M('part_ind_s1_ln1.npz')['checkpoints']['ind_s1_e15']['path'] == '$PS/dino_train/outputs/train_cloth_sim_h1f5_ind_s1/checkpoints/model_15.pth' and len(M('part_ind_s1_ln1.npz')['checkpoints']['ind_s1_e15']['sha256']) == 64"
expect main "the steps file has every step with rc 0" "all(l.split()[1] == '0' for l in T('steps_all9+mid4L+ind+ends2.txt').splitlines()) and len(T('steps_all9+mid4L+ind+ends2.txt').splitlines()) == 30"
cp -a $PS/main/eval $PS/main_eval_copy   # for the negative controls below

say "rerun: the part all9_s1_ln3 deleted, the job all9 started again"
rm -f $PS/main/eval/part_all9_s1_ln3.npz $PS/main/eval/part_all9_s1_ln3.rc
SHA_BEFORE=$(sha256sum $PS/main/eval/part_all9_s1_ln1.npz | cut -c1-16)
chain main $ROOT results/lab/size_law/run_eval_law.sh $SMALL ML_EVAL_JOBS=all9 ML_SKIP_VL4= VL4_DIR=$PS/vl4
cp $PS/main.log $PS/rerun.log; echo $(cat $PS/main.rc) > $PS/rerun.rc
expect_rc rerun "the chain ended with rc 0" 0
expect_cnt rerun "five parts skipped (there and complete)" "part all9_s1_(ln1|ln1s4|bn1|bn1s4|bn3) is there and complete: skipped" 5
expect_cnt rerun "one part evaluated (the part all9_s1_ln3 only)" "^wrote .*part_all9_s1_" 1
expect_log rerun "that part is all9_s1_ln3" "^wrote .*part_all9_s1_ln3.npz"
expect main "the part all9_s1_ln3 is back and the job is complete; a skipped part is unchanged" "X('part_all9_s1_ln3.npz') and J('check/complete_law_all9.json')['complete'] is True and True"
[ "$(sha256sum $PS/main/eval/part_all9_s1_ln1.npz | cut -c1-16)" = "$SHA_BEFORE" ] && say "  ok   [rerun] the skipped part part_all9_s1_ln1.npz is unchanged" || { say "  BAD  [rerun] part_all9_s1_ln1.npz changed"; NBAD=$((NBAD + 1)); }

say "abs: the job ind started from / with the absolute path (the chain does not depend on the current directory)"
chain abs / $CHAIN $SMALL ML_EVAL_JOBS=ind ML_SKIP_VL4= VL4_DIR=$PS/vl4
expect_rc abs "the chain ended with rc 0" 0
expect abs "the part is there and the job is complete" "X('part_ind_s1_ln1.npz') and J('check/complete_law_ind.json')['complete'] is True and X('EVAL_DONE_ind')"

say "vl4fail: a VL4 record that does not pass"
chain vl4fail $ROOT results/lab/size_law/run_eval_law.sh $SMALL ML_EVAL_JOBS=ind ML_SKIP_VL4= VL4_DIR=$PS/vl4_bad
expect_rc vl4fail "the chain refused (rc 1)" 1
expect_log vl4fail "the precondition names the VL4 record" "VL4 of the evaluation GPU has not passed"
expect vl4fail "nothing was evaluated (no npz)" "not [f for f in os.listdir(E) if f.endswith('.npz')] and X('EVAL_FAILED_ind')"

say "norungs: neither LAW_RUNGS nor a rungs file"
chain norungs $ROOT results/lab/size_law/run_eval_law.sh ML_EVAL_JOBS=ind ML_SKIP_VL4=1 LAW_S1_FILE=$PS/none_s1.json LAW_RUNGS_FILE=$PS/none.json
expect_rc norungs "the chain ended with rc 2" 2
expect_log norungs "it says that there is no rung list" "no rung list \(law_plan.py resolve failed"

say "dry: MS_DRY=1, the rungs from a rungs file"
( cd / && env -i $BASEENV $SMALL MS_OUT=$PS/dry LAW_S1_FILE=$PS/none_s1.json LAW_RUNGS_FILE=$PS/rungs.json MS_DRY=1 ML_EVAL_JOBS="all9 ends2" bash $CHAIN > $PS/dry.log 2>&1 ); echo $? > $PS/dry.rc
expect_rc dry "rc 0" 0
expect_log dry "no s1.json: the rungs of rungs.json are used (a020, a015, a350) and a015 has no n3 (n3: a020, a350)" "rungs a020,a015,a350, with n3: a020,a350 \(from rungs.json"
expect_log dry "the ladder n3 part of all9 has the sizes a020, a350 only" "part all9_s1_ln3 \(1 labels, sizes a020,a350\)"
expect_log dry "the ladder n1 part has the three rungs" "part all9_s1_ln1 \(1 labels, sizes a020,a015,a350\)"
expect_log dry "the plan lists the parts and the merge of ends2" "part ends2_s1_nine .*run_ms_eval_v1.sh"
[ ! -e $PS/dry ] && say "  ok   [dry] no folder created" || { say "  BAD  [dry] $PS/dry was created"; NBAD=$((NBAD + 1)); }
( cd / && env -i $BASEENV $SMALL MS_OUT=$PS/dry_s1 MS_DRY=1 ML_EVAL_JOBS="all9" bash $CHAIN > $PS/dry_s1.log 2>&1 ); echo $? > $PS/dry_s1.rc
expect_rc dry_s1 "dry with s1.json: rc 0" 0
expect_log dry_s1 "s1.json is used before rungs.json: rungs a020, a350 and n3 a020" "rungs a020,a350, with n3: a020 \(from s1.json"
expect_log dry_s1 "the ladder n3 part has the size a020 only" "part all9_s1_ln3 \(1 labels, sizes a020\)"
( cd / && env -i $BASEENV $SMALL MS_OUT=$PS/dry_ov LAW_RUNGS=a020,a015,a350 LAW_N3_RUNGS=a020 MS_DRY=1 ML_EVAL_JOBS="all9" bash $CHAIN > $PS/dry_ov.log 2>&1 ); echo $? > $PS/dry_ov.rc
expect_rc dry_ov "dry with LAW_RUNGS and LAW_N3_RUNGS: rc 0" 0
expect_log dry_ov "the override wins over s1.json: rungs a020, a015, a350; n3 a020 only" "rungs a020,a015,a350, with n3: a020 \(from LAW_RUNGS and LAW_N3_RUNGS"
expect_log dry_ov "the ladder n3 part has the size a020 only" "part all9_s1_ln3 \(1 labels, sizes a020\)"
( cd / && env -i $BASEENV $SMALL MS_OUT=$PS/dry_all LAW_RUNGS=a020,a350 MS_DRY=1 ML_EVAL_JOBS="all9" bash $CHAIN > $PS/dry_all.log 2>&1 ); echo $? > $PS/dry_all.rc
expect_log dry_all "LAW_RUNGS alone: every rung has n3" "rungs a020,a350, with n3: a020,a350 \(from LAW_RUNGS \(every rung has n3\)"
( cd / && env -i $BASEENV $SMALL MS_OUT=$PS/dry_bad LAW_RUNGS=a020 LAW_N3_RUNGS=a350 MS_DRY=1 ML_EVAL_JOBS="all9" bash $CHAIN > $PS/dry_bad.log 2>&1 ); echo $? > $PS/dry_bad.rc
expect_rc dry_bad "LAW_N3_RUNGS that is not a subset of LAW_RUNGS: rc 2" 2

say "fallback: no s1.json, the job ind with the rungs of rungs.json (a020, a015, a350)"
chain fallback $ROOT results/lab/size_law/run_eval_law.sh $SMALL ML_EVAL_JOBS=ind ML_SKIP_VL4= VL4_DIR=$PS/vl4 LAW_S1_FILE=$PS/none_s1.json
expect_rc fallback "the chain ended with rc 0" 0
expect fallback "the part has the three rungs of rungs.json and the job is complete (rungs_source: rungs.json)" "M('part_ind_s1_ln1.npz')['sizes'] == ['a020', 'a015', 'a350'] and J('check/complete_law_ind.json')['complete'] is True and 'rungs.json' in J('check/complete_law_ind.json')['rungs_source'] and J('check/complete_law_ind.json')['n3_rungs'] == ['a020', 'a350']"

say "empty: an s1.json with no rung on either side (rungs.json exists)"
chain empty $ROOT results/lab/size_law/run_eval_law.sh $SMALL ML_EVAL_JOBS=ind ML_SKIP_VL4=1 LAW_S1_FILE=$PS/s1_empty.json
expect_rc empty "the chain ended with rc 2" 2
expect_log empty "it says that no rung is left and does not use rungs.json" "no rung is left"
expect empty "nothing was evaluated" "not os.path.exists(E)"

say "unit: test_law_plan.py (hand-made rungs.json from select_rungs.py and s1.json)"
python3 $RESN/test_law_plan.py --work $PS/law_plan_test > $PS/unit.log 2>&1; echo $? > $PS/unit.rc
expect_rc unit "all cases of the rung resolution are as expected" 0
expect_log unit "the last line says so" "all cases as expected"

say "negative: check_complete_law.py on changed copies of the parts of main"
NEG=$PS/neg; mkdir -p $NEG
CCARGS="--arms all9 --max_eps 2 --allow_cpu --eval3_sha 0ef5d08a8ec7 --vl4_dir $PS/vl4"
CCENV="LAW_RUNGS=a020,a350 LAW_N3_RUNGS=a020 LAW_SEEDS_ALL9=1 LAW_EPOCHS_ALL9=30 LAW_LADDER_ROOT=$PS/ladder DINO_TRAIN=$PS/dino_train"   # the plan of the smoke run (one seed, one epoch) and where its data and checkpoints are
neg() {  # neg <name> <description> <python statements that change the copy at $D> [expected phrase]
  local n=$1 d=$2 py=$3 phrase=$4 out rc
  rm -rf $NEG/$n; cp -a $PS/main_eval_copy $NEG/$n
  $PY -c "
import json, os, numpy as np
D = '$NEG/$n'
def load(f):
    z = np.load(D + '/' + f); return {k: z[k] for k in z.files}
def save(f, d): np.savez_compressed(D + '/' + f, **d)
$py"
  out=$(env $CCENV $PY $RESN/check_complete_law.py $CCARGS --eval_dir $NEG/$n --out $NEG/$n.json 2>&1); rc=$?
  if [ $rc != 0 ] && echo "$out" | grep -q -E "$phrase"; then say "  ok   [negative] $d: found ($phrase)"; else say "  BAD  [negative] $d (rc $rc; $(echo "$out" | grep FAIL | head -n 2 | cut -c1-200))"; NBAD=$((NBAD + 1)); fi
}
env $CCENV $PY $RESN/check_complete_law.py $CCARGS --eval_dir $PS/main_eval_copy --out $NEG/good.json > $NEG/good.log 2>&1 && say "  ok   [negative] the unchanged copy passes (6 parts)" || { say "  BAD  [negative] the unchanged copy does not pass: $(tail -n 3 $NEG/good.log | cut -c1-200)"; NBAD=$((NBAD + 1)); }
neg missing "a part is missing" "os.remove(D + '/part_all9_s1_bn3.npz'); os.remove(D + '/part_all9_s1_bn3.rc')" "FAIL all9_s1_bn3: the part file does not exist"
neg broken "an unreadable file" "open(D + '/part_all9_s1_ln1.npz', 'wb').write(b'not an npz')" "FAIL all9_s1_ln1: the part file cannot be read"
neg rcfail "rc not 0" "open(D + '/part_all9_s1_ln3.rc', 'w').write('1')" "FAIL all9_s1_ln3: check failed: rc_is_0"
neg names "other episode names" "d = load('part_all9_s1_ln1.npz'); d['a020/names'] = np.array(['episode_00005.mp4', 'episode_00006.mp4']); save('part_all9_s1_ln1.npz', d)" "FAIL all9_s1_ln1: names of a020: not the first 2 episode files"
neg start "another start step in the meta" "d = load('part_all9_s1_ln1s4.npz'); m = json.loads(str(d['meta'])); m['start_step'] = 0; d['meta'] = np.array(json.dumps(m)); save('part_all9_s1_ln1s4.npz', d)" "FAIL all9_s1_ln1s4: check failed: start_step_is_the_condition's"
neg label "a label missing (not the labels of the plan)" "d = load('part_all9_s1_bn1.npz'); m = json.loads(str(d['meta'])); m['models'] = {}; d['meta'] = np.array(json.dumps(m)); save('part_all9_s1_bn1.npz', d)" "FAIL all9_s1_bn1: check failed: labels_equal_plan"
neg gpu "another GPU (no VL4 record)" "d = load('part_all9_s1_bn1s4.npz'); m = json.loads(str(d['meta'])); m['gpu_name'] = 'NVIDIA GeForce RTX 4090'; d['meta'] = np.array(json.dumps(m)); save('part_all9_s1_bn1s4.npz', d)" "FAIL all9_s1_bn1s4: GPU 'NVIDIA GeForce RTX 4090': the VL4 record"
neg sha "another script sha256" "d = load('part_all9_s1_ln3.npz'); m = json.loads(str(d['meta'])); m['script_sha256'] = '0' * 64; d['meta'] = np.array(json.dumps(m)); save('part_all9_s1_ln3.npz', d)" "FAIL all9_s1_ln3: check failed: script_is_the_checked_version"
neg root "another data root in the meta" "d = load('part_all9_s1_bn3.npz'); m = json.loads(str(d['meta'])); m['root'] = '${DATASET_DIR:-${DINO_WORK:?set DINO_WORK}/data}/cloth_sim'; d['meta'] = np.array(json.dumps(m)); save('part_all9_s1_bn3.npz', d)" "FAIL all9_s1_bn3: check failed: data_root_and_split_format_are_the_plan's"
neg px "a start-4 part whose px is finite at step 2 (the rollout was not started at step 4)" "d = load('part_all9_s1_bn1s4.npz'); d['ind/px/all9_s1_e30'] = np.where(np.isnan(d['ind/px/all9_s1_e30']), 1.0, d['ind/px/all9_s1_e30']); save('part_all9_s1_bn1s4.npz', d)" "FAIL all9_s1_bn1s4: check failed: px_pattern_is_the_start_steps"
neg_env() {  # neg_env <name> <description> <environment words that replace the plan of the check> <expected phrase>: the unchanged copy, another plan
  local n=$1 d=$2 e=$3 phrase=$4 out rc
  out=$(env $CCENV $e $PY $RESN/check_complete_law.py $CCARGS --eval_dir $PS/main_eval_copy --out $NEG/$n.json 2>&1); rc=$?
  if [ $rc != 0 ] && echo "$out" | grep -q -E "$phrase"; then say "  ok   [negative] $d: found ($phrase)"; else say "  BAD  [negative] $d (rc $rc; $(echo "$out" | grep FAIL | head -n 2 | cut -c1-200))"; NBAD=$((NBAD + 1)); fi
}
neg_env n3set "the parts were made with n3 for a020 only; the check expects n3 for a350 too (LAW_N3_RUNGS=a020,a350)" "LAW_N3_RUNGS=a020,a350" "FAIL all9_s1_ln3: check failed: sizes_equal_plan"
neg_env dropped "a rung that S1 dropped (a015) is expected again (LAW_RUNGS=a020,a015,a350)" "LAW_RUNGS=a020,a015,a350 LAW_N3_RUNGS=a020" "FAIL all9_s1_ln1: check failed: sizes_equal_plan"
say "smoke test done: $NBAD expectations not met"
[ $NBAD = 0 ]
