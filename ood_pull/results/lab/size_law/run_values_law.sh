#!/bin/bash
# Values chain of the size conservation law test (design 20261119_size_conservation_law 11 CC5 and 14.8 CC8, spec results/lab/size_law/ANALYSIS_SPEC.md 0, 1.3, 12 and 15, v2.6; Coder 2026-11-20). CPU, minutes. A new file:
# the evaluation parts, the values of the other stages and the older tests are only read. The functions say, chain_init, step and chain_done are those of results/lab/cloth_multisize/ms_chain_lib.sh (same log lines,
# same steps.txt, same markers), written into this file because the library names its markers after the stage, runs python with -I (a script that imports its sibling law_report.py needs its own folder on the
# path) and uses four threads.
#   v0  preconditions: the evaluation folder holds every part of the plan (the record <eval>/check/complete_law.json of check_complete_law.py says complete, its eval_dir is this folder, no part is newer than the
#       record), the VL4 records vl4.json and vl4_gpu1.json exist, longer.json exists, the training place records place_ends2_s1.json and place_ends2_s2.json exist, the three scripts exist. A LAW_FRAME0_JSON that was given must exist. pairs_frame0_law.py must exist when v0b is going to run it.
#       LAW_RUN_COMPLETE_CHECK=1 runs check_complete_law.py first when the record is missing.
#   v0b pairs_frame0_law.py (spec 1.3, choice C32): values/pairs_frame0.json, the difference of the decoded first frames of the n1 and n3 videos of every pair, read from the mp4 files of LAW_LADDER_ROOT (cv2). It runs
#       every time (it is deterministic: a second run gives the same bytes), unless LAW_FRAME0_JSON is given: that file is then used as it is and nothing is made. A LAW_LADDER_ROOT that is not a directory gives a NOTE
#       and the chain goes on without the program (a file $VALUES/pairs_frame0.json that is already there is still used). An exit code other than 0 (a folder is missing, the numbers of episodes differ, a video
#       cannot be decoded) ends the chain FAILED at v0b like any other step.
#   v1  analyze_law.py (spec 0): values/law.json, values/law_run.json, tables_law.md (through law_report.py), figures/*.png. It gets --frame0_json $FRAME0 when that file exists. Exit 0: checks_pass true. Exit 1: a check
#       failed (the json is written). Exit 2: an input error. Exit 3 is the chain's own: law.json, tables_law.md or one of the two figures was not written by this run.
#   v2  analyze_law.py --selftest --tmp_dir $TMPDIR/selftest_law (the fake parts of the selftest go into the tmp/ of this chain, not into the default folder of the script under runs/lab/size_law)
#   v3  recompute_law_independent.py (the arguments of spec 0, and --frame0_json $FRAME0 when that file exists): values/law_recompute.json, every leaf of the scope compared with values/law.json (1e-9)
#   v4  recompute_law_independent.py --selftest
# Marker LAWVALUES_DONE (or LAWVALUES_FAILED: step name, rc, time) in <runs>/lab/size_law/lvalues/, with steps.txt (step, rc, seconds), check/<step>.log and tmp/ (TMPDIR, never /tmp). The steps are v0_preconditions,
# v0b_frame0, v1_analyze, v2_selftest, v3_recompute and v4_recompute_selftest (v0b_frame0 is in steps.txt also when it makes nothing: rc 0).
# Every path can be moved (the tests of the scripts use a scratch folder): LAW_RUNS_DIR (the runs folder of this test, markers and logs go to <LAW_RUNS_DIR>/lvalues), LAW_EVAL_DIR, LAW_VALUES_DIR, LAW_OUT_DIR (tables_law.md and
# figures/), LAW_LONGER_JSON, LAW_VL4_DIR, LAW_TRAIN_DIR, LAW_COMPLETE_JSON, LAW_CODE_DIR (the four scripts), LAW_PYTHON, LAW_TMPDIR. The rungs: LAW_RUNGS and LAW_N3_RUNGS (as in law_plan.py, they are passed on as --rungs and
# --n3_rungs), else the scripts take the list of the parts. LAW_S1_FILE and LAW_RUNGS_FILE follow LAW_VALUES_DIR unless set. The defaults are the real folders: never start the chain on a test without moving them.
# The decoded frame 0 of the pairs (v0b): LAW_FRAME0_JSON (the json of pairs_frame0_law.py, default $VALUES/pairs_frame0.json; when you give it, v0b makes nothing and the file must exist), LAW_LADDER_ROOT (the ladder
# data folder with <size>_test_n1 and <size>_test_n3, default ${DATASET_DIR:-${DINO_WORK:?set DINO_WORK}/data}/cloth_sim_ladder) and LAW_PY_FRAME0 (the python of pairs_frame0_law.py, default LAW_PYTHON: it needs cv2, 5.0.0 in le-wm/.venv).
# usage: tmux new -d -s law-values "env -i HOME=$HOME PATH=/usr/local/bin:/usr/bin:/bin LANG=C.UTF-8 bash ${DINO_WORK:?set DINO_WORK}/results/lab/size_law/run_values_law.sh 2>&1 | tee -a ${DINO_WORK:?set DINO_WORK}/runs/lab/size_law/lvalues.log"
ROOT=${DINO_WORK:?set DINO_WORK}
STAGE=lvalues
CODE=${LAW_CODE_DIR:-$ROOT/results/lab/size_law}
RUNS=${LAW_RUNS_DIR:-$ROOT/runs/lab/size_law}
EVAL=${LAW_EVAL_DIR:-$RUNS/eval}
VALUES=${LAW_VALUES_DIR:-$ROOT/results/lab/size_law/values}
OUT=${LAW_OUT_DIR:-$ROOT/results/lab/size_law}
LONGER=${LAW_LONGER_JSON:-$ROOT/results/lab/cloth_mid4_longer/values/longer.json}
VL4=${LAW_VL4_DIR:-$ROOT/results/lab/cloth_mid4_longer/values}
TRAIN=${LAW_TRAIN_DIR:-$RUNS/train}
COMPLETE=${LAW_COMPLETE_JSON:-$EVAL/check/complete_law.json}
PY=${LAW_PYTHON:-$ROOT/le-wm/.venv/bin/python}
LADDER=${LAW_LADDER_ROOT:-${DATASET_DIR:-${DINO_WORK:?set DINO_WORK}/data}/cloth_sim_ladder}
FRAME0=${LAW_FRAME0_JSON:-$VALUES/pairs_frame0.json}                                                                                  # LAW_FRAME0_JSON not set (or empty): v0b makes this file
PY_FRAME0=${LAW_PY_FRAME0:-$PY}
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 OMP_WAIT_POLICY=PASSIVE PYTHONDONTWRITEBYTECODE=1  # CPU only, shared machine: two threads
export LAW_S1_FILE=${LAW_S1_FILE:-$VALUES/s1.json} LAW_RUNGS_FILE=${LAW_RUNGS_FILE:-$VALUES/rungs.json}                              # law_plan.py reads these two when no rung list is given: never the real ones of a moved chain
RUNG_ARGS=()
[ -n "${LAW_RUNGS:-}" ] && RUNG_ARGS+=(--rungs "$LAW_RUNGS")
[ -n "${LAW_RUNGS:-}" ] && [ -n "${LAW_N3_RUNGS:-}" ] && RUNG_ARGS+=(--n3_rungs "$LAW_N3_RUNGS")

say() { echo "[$(date -u +%FT%TZ)] $*"; }

chain_init() {
  DIR=$RUNS/$STAGE; CHK=$DIR/check; STEPS=$DIR/steps.txt
  MARK_DONE=$DIR/LAWVALUES_DONE; MARK_FAILED=$DIR/LAWVALUES_FAILED
  mkdir -p $CHK $VALUES $OUT || { echo "cannot make $CHK, $VALUES or $OUT"; exit 2; }
  export TMPDIR=${LAW_TMPDIR:-$DIR/tmp}; mkdir -p $TMPDIR    # the self tests write large temporary parts: never /tmp (tmpfs with a quota)
  rm -f $MARK_DONE $MARK_FAILED; : > $STEPS
  say "law values chain start: runs $DIR, eval $EVAL, values $VALUES, out $OUT, longer $LONGER, vl4 $VL4, train $TRAIN, complete $COMPLETE, user $(whoami), host $(hostname)"
  say "code $CODE: $(for f in analyze_law.py law_report.py recompute_law_independent.py pairs_frame0_law.py; do [ -f $CODE/$f ] && echo -n "$f $(sha256sum $CODE/$f | cut -c1-12) "; done), lab $(git -C $ROOT/results/lab rev-parse --short HEAD 2>/dev/null)"
  if [ -n "${LAW_FRAME0_JSON:-}" ]; then say "frame0: LAW_FRAME0_JSON=$FRAME0 is given (v0b makes nothing), ladder $LADDER, python $PY_FRAME0"; else say "frame0: LAW_FRAME0_JSON is not given: v0b makes $FRAME0 from the ladder $LADDER with python $PY_FRAME0 (a ladder that is not a directory: a NOTE and no program)"; fi
  if [ -n "${LAW_RUNGS:-}" ]; then say "rungs: LAW_RUNGS=$LAW_RUNGS, LAW_N3_RUNGS=${LAW_N3_RUNGS:-(not set: every rung has n3)}"; else say "rungs: no list given, the scripts take the list of the parts"; fi
}

step() {  # step <name> <command...>
  local name=$1; shift
  say "STEP $name START"
  local t0; t0=$(date +%s)
  "$@"; local rc=$?
  echo "$name $rc $(( $(date +%s) - t0 ))" >> $STEPS
  say "STEP $name rc=$rc"
  if [ $rc != 0 ]; then
    echo "$name rc=$rc $(date -u +%FT%TZ)" > $MARK_FAILED
    say "LAWVALUES FAILED at $name"
    exit $rc
  fi
}

chain_done() {
  local bad; bad=$(awk '$2 != 0' $STEPS | wc -l)
  [ "$bad" = 0 ] || { echo "steps with rc != 0: $bad $(date -u +%FT%TZ)" > $MARK_FAILED; say "LAWVALUES FAILED"; exit 1; }
  echo "$(date -u +%FT%TZ) steps $(wc -l < $STEPS) all rc 0" > $MARK_DONE
  say "LAWVALUES DONE"
}

preconditions() {
  local ok=0 f newer
  for f in analyze_law.py law_report.py recompute_law_independent.py; do
    [ -f $CODE/$f ] || { say "missing $CODE/$f"; ok=1; }
  done
  if [ -n "${LAW_FRAME0_JSON:-}" ]; then
    [ -f "$FRAME0" ] || { say "LAW_FRAME0_JSON $FRAME0 does not exist"; ok=1; }
  elif [ -d "$LADDER" ]; then
    [ -f $CODE/pairs_frame0_law.py ] || { say "missing $CODE/pairs_frame0_law.py"; ok=1; }
  fi
  [ -d $EVAL ] || { say "no evaluation folder $EVAL"; return 1; }
  if [ ! -f $COMPLETE ] && [ "${LAW_RUN_COMPLETE_CHECK:-0}" = 1 ]; then
    say "no record $COMPLETE: check_complete_law.py runs first (LAW_RUN_COMPLETE_CHECK=1)"
    local extra=(); [ -n "${LAW_EVAL3_SHA:-}" ] && extra+=(--eval3_sha "$LAW_EVAL3_SHA")
    mkdir -p $(dirname $COMPLETE)
    $PY $CODE/check_complete_law.py --eval_dir $EVAL --vl4_dir $VL4 --quiet --out $COMPLETE "${RUNG_ARGS[@]}" "${extra[@]}" > $CHK/check_complete_law.log 2>&1
    say "check_complete_law.py rc=$?: $(tail -n 1 $CHK/check_complete_law.log | cut -c1-300)"
  fi
  [ -f $COMPLETE ] || { say "no record $COMPLETE of check_complete_law.py (run it with --out, or start the chain with LAW_RUN_COMPLETE_CHECK=1)"; return 1; }
  newer=$(find $EVAL/ -maxdepth 1 -name 'part_*.npz' -newer $COMPLETE | head -n 3 | tr '\n' ' ')   # the trailing slash follows a link to the folder
  [ -z "$newer" ] || { say "the record $COMPLETE is older than: $newer"; ok=1; }
  $PY - "$COMPLETE" "$EVAL" "$VL4" "$LONGER" "$TRAIN" <<'PYEOF' || ok=1
import json, os, sys
complete, eval_dir, vl4_dir, longer, train = sys.argv[1:6]
bad = []


def load(path, what):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception as e:
        bad.append(f"{what}: {path} cannot be read ({type(e).__name__})")
        return None


c = load(complete, "V-complete record")
if isinstance(c, dict):
    n, ok, failed = c.get("parts_expected"), c.get("parts_pass"), c.get("parts_failed")
    if c.get("complete") is not True:
        bad.append(f"V-complete record: complete {c.get('complete')}, parts_pass {ok} of {n}, parts_failed {failed[:5] if isinstance(failed, list) else failed}")
    elif not (isinstance(n, int) and not isinstance(n, bool) and n > 0 and ok == n):
        bad.append(f"V-complete record: parts_expected {n}, parts_pass {ok}")
    d = c.get("eval_dir")
    if isinstance(d, str) and os.path.isabs(d) and os.path.realpath(d) != os.path.realpath(eval_dir):
        bad.append(f"V-complete record: it is the record of {d}, not of {eval_dir}")
    print(f"V-complete record: complete {c.get('complete')}, {c.get('parts_pass')} of {c.get('parts_expected')} parts pass")
for name in ("vl4.json", "vl4_gpu1.json"):
    r = load(os.path.join(vl4_dir, name), "VL4 record")
    if isinstance(r, dict):
        print(f"VL4 record {name}: pass {r.get('pass')}")
load(longer, "longer.json")
for sd in (1, 2):
    load(os.path.join(train, f"place_ends2_s{sd}.json"), "training place")
for b in bad:
    print("PRECONDITION FAILED: " + b)
sys.exit(1 if bad else 0)
PYEOF
  return $ok
}

frame0() {  # v0b: the json of the decoded frame 0 of the pairs, from the mp4 files of the ladder (a given LAW_FRAME0_JSON is used as it is, a missing ladder folder is a NOTE)
  if [ -n "${LAW_FRAME0_JSON:-}" ]; then
    say "v0b: LAW_FRAME0_JSON $FRAME0 is given: pairs_frame0_law.py does not run"
  elif [ ! -d "$LADDER" ]; then
    say "NOTE: $LADDER (LAW_LADDER_ROOT) is not a directory: pairs_frame0_law.py does not run; $( [ -f "$FRAME0" ] && echo "the file $FRAME0 that is already there is used" || echo "there is no $FRAME0, so the decoded frame 0 cells of the delta0 table are null")"
  else
    $PY_FRAME0 $CODE/pairs_frame0_law.py --root $LADDER --out $FRAME0 > $CHK/pairs_frame0_law.log 2>&1; local rc=$?
    tail -n 1 $CHK/pairs_frame0_law.log | cut -c1-500
    [ $rc = 0 ] || return $rc
  fi
  return 0
}
frame0_args() {  # frame0_args <step>: --frame0_json $FRAME0 for v1 and v3, only when the file exists (without it the cells of the decoded frame 0 are null)
  FRAME0_ARGS=()
  [ -f "$FRAME0" ] && FRAME0_ARGS=(--frame0_json "$FRAME0")
  say "frame0: $( [ -f "$FRAME0" ] && echo "$1 gets --frame0_json $FRAME0" || echo "no file $FRAME0: $1 runs without --frame0_json")"
}

analyze() {
  local f; touch $CHK/v1_start
  frame0_args v1
  $PY $CODE/analyze_law.py --eval_dir $EVAL --values_dir $VALUES --out_dir $OUT --longer_json $LONGER --vl4_dir $VL4 --train_dir $TRAIN --complete_json $COMPLETE "${RUNG_ARGS[@]}" "${FRAME0_ARGS[@]}" > $CHK/analyze_law.log 2>&1; local rc=$?
  tail -n 2 $CHK/analyze_law.log | cut -c1-600
  if [ $rc = 0 ]; then  # analyze_law.py goes on without tables and figures when law_report.py cannot be imported or fails: the chain wants them
    for f in $VALUES/law.json $OUT/tables_law.md $OUT/figures/fig_law_g_distance.png $OUT/figures/fig_law_pk_farthest.png; do
      { [ -s $f ] && [ $f -nt $CHK/v1_start ]; } || { say "v1: $f was not written by this run (law_report.py failed? see $CHK/analyze_law.log)"; rc=3; }
    done
  fi
  return $rc
}
selftest() { $PY $CODE/analyze_law.py --selftest --tmp_dir $TMPDIR/selftest_law > $CHK/selftest_law.log 2>&1; local rc=$?; tail -n 1 $CHK/selftest_law.log | cut -c1-500; return $rc; }
recompute() {
  frame0_args v3
  $PY $CODE/recompute_law_independent.py --law_json $VALUES/law.json --eval_dir $EVAL --values_dir $VALUES --longer_json $LONGER --vl4_dir $VL4 --train_dir $TRAIN "${RUNG_ARGS[@]}" "${FRAME0_ARGS[@]}" --out $VALUES/law_recompute.json > $CHK/recompute_law.log 2>&1; local rc=$?
  tail -n 1 $CHK/recompute_law.log | cut -c1-500; return $rc
}
recompute_selftest() { $PY $CODE/recompute_law_independent.py --selftest > $CHK/selftest_recompute_law.log 2>&1; local rc=$?; tail -n 1 $CHK/selftest_recompute_law.log | cut -c1-500; return $rc; }

chain_init
step v0_preconditions preconditions
step v0b_frame0 frame0
step v1_analyze analyze
step v2_selftest selftest
step v3_recompute recompute
step v4_recompute_selftest recompute_selftest
chain_done
