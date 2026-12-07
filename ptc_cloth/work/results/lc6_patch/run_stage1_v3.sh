#!/bin/bash
# LC6-patch Stage 1 and 2, version 3 (Coder 2026-12-01): run_stage1.sh (passed, not changed) with step (1) calling lc6p_tier_v3.py (one process per tier,
# design 15's memory.free condition; exit 4 = a tier not judged because another process used the card: the chain stops, start it again after that work).
# LC6P_TIER_ONLY=1 ends the chain after step (1) (Lab: the tier step runs without the guard; the chain is then started again under the guard and skips (1)).
# Nothing else differs. Below: version 1's header.
# LC6-patch Stage 1 and 2: the bench, the tier, the data checks and the six arms of one seed on one card (design 9, 14; Coder 2026-11-30). dino_wm env, cwd
# thread0-clothsize. Stage 0 must be done (STAGE0_DONE: the cache and the token statistics). One chain per card (design 9: seed 0 on GPU 1, seed 1 on GPU 0):
#   tmux new -d -s lc6p-s1-seed0 'CUDA_VISIBLE_DEVICES=1 bash $DINO_WORK/results/lc6_patch/run_stage1_v3.sh 0 2>&1 | tee -a $DINO_WORK/runs/lc6_patch/stage1/run_seed0.log'
#   tmux new -d -s lc6p-s1-seed1 'CUDA_VISIBLE_DEVICES=0 bash $DINO_WORK/results/lc6_patch/run_stage1_v3.sh 1 2>&1 | tee -a $DINO_WORK/runs/lc6_patch/stage1/run_seed1.log'
# Steps (a step whose output exists is skipped; the chain can be started again; a stopped arm resumes from its last.pt):
#   (1) the tier rule on this card (lc6p_train.py tier, PT-A, 100 steps per tier) -> stage1/tier_seed<S>.json. The card should have no other job (the speeds decide the tier).
#   (2) seed 0's chain waits for both cards' files and writes stage1/tier.json (lc6p_train.py combine: the larger tier number, design 9) and stage1/plan_check.json
#       (lc6p_check_plan.py, CPU: the action pairing, both seeds' batch plans, the whole token cache); seed 1's chain waits for them.
#       No fitting tier on a card -> TIER_NONE, a failed check -> PLAN_FAIL; both chains stop and no arm starts (Lab is told with the bench values).
#   (3) the arms in the design's order (9, "card 마다"): PV-A, PV-B, PV-C, PT-C, PT-A, PT-B, each to train_runs/lc6_patch/<kind><arm>_s<S> (lc6p_train.py train, 61,170
#       steps). A non-finite loss (NONFINITE): the run moves to <out>_try1 and starts again from the start once; a second stop is 학습 발산 and the chain goes on
#       with the next arm (Engineer A7; stage1/run_status_seed<S>.json). Any other failure (a NaN action in the loss steps included) stops the chain.
#   (4) stage1/ARMS_DONE_seed<S> when the six arms of the seed are done or diverged.
# Env: LC6P_RUNS (runs/lc6_patch), LC6P_TRAIN_RUNS (train_runs/lc6_patch), LC6P_WORKERS (6), LC6P_LIMIT_HOURS (24), LC6P_TIER_ARGS, LC6P_TRAIN_ARGS (tests only).
set -euo pipefail
S=${1:?seed 0 or 1}
[ "$S" = 0 ] || [ "$S" = 1 ] || { echo "seed must be 0 or 1"; exit 2; }
R=${LP_ROOT:-${DINO_WORK:?set LP_ROOT or DINO_WORK}}
D=$R/results/lc6_patch
RUNS=${LC6P_RUNS:-$R/runs/lc6_patch}
TR=${LC6P_TRAIN_RUNS:-$R/train_runs/lc6_patch}
W=${LC6P_WORKERS:-6}
S1=$RUNS/stage1
mkdir -p $S1 $TR
echo "lc6p stage1 (v3) seed $S start $(date -u +%FT%TZ) GPU ${CUDA_VISIBLE_DEVICES:-none}"
[ -e $RUNS/stage0/STAGE0_DONE ] || { echo "Stage 0 is not done ($RUNS/stage0/STAGE0_DONE missing)"; exit 2; }
cd $R/thread0-clothsize
set +u; source repro/env.sh; set -u
nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader -i ${CUDA_VISIBLE_DEVICES:-0} || true

# (1) the tier rule on this card
if [ ! -e $S1/tier_seed$S.json ]; then
  rc=0
  python $D/lc6p_tier_v3.py --out $S1/tier_seed$S.json --limit_hours ${LC6P_LIMIT_HOURS:-24} --workers $W ${LC6P_TIER_ARGS:-} || rc=$?
  if [ $rc -eq 3 ]; then date -u +%FT%TZ > $S1/TIER_NONE; echo "no tier fits on this card (seed $S): stop, tell Lab"; exit 3; fi
  [ $rc -eq 0 ] || exit $rc
fi
if [ "${LC6P_TIER_ONLY:-0}" = 1 ]; then echo "tier step only (LC6P_TIER_ONLY=1): end $(date -u +%FT%TZ)"; exit 0; fi

# (2) one tier for both cards, the data checks
stop_if_failed() {
  if [ -e $S1/TIER_NONE ] || [ -e $S1/PLAN_FAIL ]; then echo "stop: $(ls $S1 | grep -E '^(TIER_NONE|PLAN_FAIL)$' | tr '\n' ' ')"; exit 3; fi
}
if [ "$S" = 0 ]; then
  until [ -e $S1/tier_seed1.json ]; do stop_if_failed; sleep 60; done
  stop_if_failed
  if [ ! -e $S1/tier.json ]; then
    rc=0
    python $D/lc6p_train.py combine --tiers $S1/tier_seed0.json $S1/tier_seed1.json --out $S1/tier.json || rc=$?
    if [ $rc -ne 0 ]; then date -u +%FT%TZ > $S1/TIER_NONE; exit 3; fi
  fi
  if [ ! -e $S1/plan_check.json ]; then
    rc=0
    CUDA_VISIBLE_DEVICES= python $D/lc6p_check_plan.py --tier $S1/tier.json --out $S1/plan_check.json || rc=$?
    if [ $rc -ne 0 ]; then date -u +%FT%TZ > $S1/PLAN_FAIL; echo "the data checks failed: stop, tell Lab and the Engineer"; exit 3; fi
  fi
  date -u +%FT%TZ > $S1/PLAN_OK
else
  until [ -e $S1/PLAN_OK ]; do stop_if_failed; sleep 60; done
fi
read B T < <(python -c "import json; c = json.load(open('$S1/tier.json'))['chosen']; print(c['batch'], c['clip'])")
echo "tier: batch $B, clip $T (seed $S) $(date -u +%FT%TZ)"

# (3) the six arms of this seed. Engineer A7: a run stopped by a non-finite loss is moved to <out>_try1 and trained again from the start once with the same settings;
# a second stop is '학습 발산'. Both are written to stage1/run_status_seed<S>.json (LP-1 v2's form: diverged [{arm, kind, seed, step, first_run_step}],
# first_run_stopped [{arm, kind, seed, step}]; the report reads the two seeds' files).
status() {  # status <first_run_stopped|diverged> <kind> <arm> <dir of the stopped run> [<dir of the first run>]
  python - "$S1/run_status_seed$S.json" "$@" "$S" <<'PY'
import json, re, sys
from pathlib import Path
f, what, kind, arm, d = sys.argv[1:6]
first, seed = (sys.argv[6], sys.argv[7]) if len(sys.argv) == 8 else (None, sys.argv[6])
step = lambda p: int(re.search(r"step (\d+)", (Path(p) / "NONFINITE").read_text()).group(1))
st = json.load(open(f)) if Path(f).exists() else {"diverged": [], "first_run_stopped": []}
e = {"arm": f"{kind}-{arm}", "kind": kind, "seed": int(seed), "step": step(d)}
if first:
    e["first_run_step"] = step(first)
if not any(x["arm"] == e["arm"] and x["seed"] == e["seed"] for x in st[what]):
    st[what].append(e)
    Path(f + ".tmp").write_text(json.dumps(st, indent=1) + "\n")
    Path(f + ".tmp").replace(f)
PY
}
for ka in PV:A PV:B PV:C PT:C PT:A PT:B; do
  K=${ka%%:*}; A=${ka##*:}
  O=$TR/${K}${A}_s$S
  O1=${O}_try1
  while true; do
    if [ -e $O/TRAIN_DONE ]; then echo "skip $K-$A seed $S (done)"; break; fi
    if [ -e $O/NONFINITE ]; then
      if [ -e $O1 ]; then
        status diverged $K $A $O $O1
        echo "$K-$A seed $S: stopped again ($(cat $O/NONFINITE)): 학습 발산, next arm"; break
      fi
      mv $O $O1
      status first_run_stopped $K $A $O1
      echo "$K-$A seed $S: first run stopped ($(cat $O1/NONFINITE)), moved to $O1; again from the start"
    fi
    RES=""
    [ -e $O/config.json ] && RES="--resume"
    echo "train $K-$A seed $S $RES $(date -u +%FT%TZ)"
    rc=0
    python $D/lc6p_train.py train --kind $K --arm $A --seed $S --batch $B --clip $T --out $O --workers $W $RES ${LC6P_TRAIN_ARGS:-} || rc=$?
    if [ $rc -ne 0 ] && [ ! -e $O/NONFINITE ]; then echo "$K-$A seed $S failed (rc $rc): stop"; exit $rc; fi
  done
done
date -u +%FT%TZ > $S1/ARMS_DONE_seed$S
echo "lc6p stage1 seed $S done $(date -u +%FT%TZ)"
