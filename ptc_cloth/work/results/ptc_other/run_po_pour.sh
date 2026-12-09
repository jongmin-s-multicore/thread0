#!/bin/bash
# PT-C on other datasets, ACWM-Phys Pour Water: the inputs, the checks and the training of PT-C (pour) on an RTX 3060 host (design
# results/lab/design/20261208_ptc_other_datasets/design.md 16 and 17, with 3, 6, 12.2.3; Lab 2026-12-08; Coder 2 2026-12-08). Follows run_po_sand_v2.sh (passed,
# not changed); the evaluation of the two rows is run_po_pour_eval.sh. The LC6-patch files (results/lc6_patch) are called unchanged; po_pour.py makes the inputs,
# po_pour_train.py swaps them in. Run by Hardware in tmux:
#   tmux new -d -s po-pour 'PO_ROOT=.. PO_POUR_STORE=.. PO_POUR_DATA=.. PO_POUR_BASE=.. PO_RUNS=.. PO_TRAIN_RUNS=.. PO_PY=.. FT_REPO_CLOTH=.. LP_ROOT=.. \
#     TORCH_HOME=.. CUDA_VISIBLE_DEVICES=0 bash <code root>/results/ptc_other/run_po_pour.sh 0 2>&1 | tee -a <log>'
# Paths (environment): PO_ROOT the code root (results/, thread0-clothsize/); PO_POUR_STORE the inputs (split, actions, cache about 40 GB, statistics);
#   PO_POUR_DATA ACWM-Phys particle/pour_water (ind_train, ind_test, ood_test; else hydra.yaml's data_path); PO_POUR_BASE the baseline run folder with hydra.yaml
#   (default <root>/train_runs/outputs/train_pw_h1f5); PO_RUNS (default <root>/runs/ptc_other), PO_TRAIN_RUNS (default <root>/train_runs/ptc_other);
#   FT_REPO_CLOTH the DINO-WM checkout; LP_ROOT the root lc6p_common reads; TORCH_HOME the DINOv2 hub cache; PO_PY the python.
#   PO_POUR_STARTS the raw clip starts per episode, default 240 = raw 0-239 (design 17, Q1).
# Before it (Hardware) in PO_IN (default PO_RUNS/pour/in), copied from the lab machine:
#   pour_vtoken_ref.npz      po_pour.py vtoken-pick --out pour_vtoken_ref.npz run on the lab machine (design 17: the reference is made there), with its .json
#   m4_PTC_s0_config.json    train_runs/cloth_mid4/PTC_s0/config.json of the lab machine (V-recipe's reference)
# Steps (a step whose output exists is skipped; the chain can be started again). A failed check writes PO_RUNS/pour/STOP_<what> and stops (exit 3):
#   0 sha256: lc6_patch SHA256SUMS_stage0, _stage1_v3; ptc_other SHA256SUMS_po_pour; the PO_IN files
#   1 po_pour.py split (CPU) -> STORE/split.json     2 po_pour.py actions (CPU) -> STORE/pour_actions.h5
#   3 po_pour.py cache (GPU) -> STORE/cache (an interrupted cache goes on with --resume_cache)
#   4 lc6p_stats.py stats on that cache (CPU, unchanged code) -> STORE/token_stats.npz
#   5 V-token: po_pour.py vtoken-pick (this card), vtoken against pour_vtoken_ref.npz (relative 1e-2) -> pour/vtoken.json
#   6 V-list and the pairing: po_pour.py vlist, pairing -> pour/vlist.json, pour/pairing.json
#   7 bench: po_pour_bench.py (PT-C, batch 8, clip 13, 500 steps) -> pour/bench_c.json; a bench that fails stops the chain with STOP_bench
#   8 per seed (default 0): po_pour_train.py train --kind PT --arm C --seed S --batch 8 --clip 13 -> PO_TRAIN_RUNS/PTC_pour_s<S>. As soon as config.json is
#     written: po_pour.py vrecipe against m4_PTC_s0_config.json -> pour/vrecipe_s<S>.json; a failure stops the training and the chain. A non-finite loss: the run
#     moves to PTC_pour_s<S>_try1 and starts again once; a second stop is 학습 발산 (pour/run_status_s<S>.json).
#   pour/POUR_TRAIN_DONE at the end.
set -euo pipefail
SEEDS=${*:-0}
D=$(cd "$(dirname "$0")" && pwd)
LC=${PO_LC6P_CODE:-$(cd "$D/../lc6_patch" && pwd)}
PY=${PO_PY:-python}
R=${PO_ROOT:-${DINO_WORK:?set PO_ROOT or DINO_WORK}}
export PO_ROOT=$R
export PO_POUR_STORE=${PO_POUR_STORE:-$R/data_ssd/ptc_other/pour}
export PO_POUR_STARTS=${PO_POUR_STARTS:-240}
STORE=$PO_POUR_STORE
RUNS=${PO_RUNS:-$R/runs/ptc_other}
TR=${PO_TRAIN_RUNS:-$R/train_runs/ptc_other}
O=$RUNS/pour
IN=${PO_IN:-$O/in}
mkdir -p $O $TR $STORE
echo "po pour start $(date -u +%FT%TZ) host $(hostname) GPU ${CUDA_VISIBLE_DEVICES:-none} seeds $SEEDS starts $PO_POUR_STARTS"
jget() { $PY -c "
import json, sys
v = json.load(open(sys.argv[1]))
for k in sys.argv[2:]:
    v = v[k]
print(v)" "$@"; }
stop() { echo "$2" > $O/STOP_$1; echo "stop: $2"; exit 3; }
for s in $SEEDS; do case "$s" in ''|*[!0-9]*) echo "seeds must be numbers" >&2; exit 1 ;; esac; done
(cd $LC && sha256sum -c --quiet SHA256SUMS_stage0 SHA256SUMS_stage1_v3) || stop code "lc6_patch sha256"
(cd $D && sha256sum -c --quiet SHA256SUMS_po_pour) || stop code "ptc_other SHA256SUMS_po_pour"
for f in pour_vtoken_ref.npz m4_PTC_s0_config.json; do [ -e $IN/$f ] || stop inputs "$IN/$f is not here"; done
[ -e $STORE/split.json ] || CUDA_VISIBLE_DEVICES= $PY -I $D/po_pour.py split
[ -e $STORE/pour_actions.h5 ] || CUDA_VISIBLE_DEVICES= $PY -I $D/po_pour.py actions ${PO_PREP_ARGS:-}
if [ ! -e $STORE/cache/CACHE_DONE ]; then
  RC=""; [ -e $STORE/cache/index.partial.json ] && RC="--resume_cache"
  $PY -I $D/po_pour.py cache --workers ${PO_WORKERS:-6} $RC ${PO_PREP_ARGS:-} ${PO_CACHE_ARGS:-}
fi
[ -e $STORE/token_stats.npz ] || LC6P_CACHE=$STORE/cache CUDA_VISIBLE_DEVICES= $PY -I $LC/lc6p_stats.py stats --out $STORE/token_stats.npz
[ -e $O/vtoken_host.npz ] || $PY -I $D/po_pour.py vtoken-pick --out $O/vtoken_host.npz ${PO_PICK_ARGS:-}
[ -e $O/vtoken.json ] || { $PY -I $D/po_pour.py vtoken --host $O/vtoken_host.npz --ref $IN/pour_vtoken_ref.npz --out $O/vtoken.json || true; }
[ "$(jget $O/vtoken.json passed)" = "True" ] || stop vtoken "V-token not passed (pour/vtoken.json): make the tokens again; a second failure goes to Lab"
[ -e $O/vlist.json ] || { CUDA_VISIBLE_DEVICES= $PY -I $D/po_pour.py vlist --out $O/vlist.json ${PO_PREP_ARGS:-} || true; }
[ "$(jget $O/vlist.json passed)" = "True" ] || stop vlist "V-list not passed (pour/vlist.json)"
[ -e $O/pairing.json ] || { CUDA_VISIBLE_DEVICES= $PY -I $D/po_pour.py pairing --out $O/pairing.json ${PO_PREP_ARGS:-} || true; }
[ "$(jget $O/pairing.json passed)" = "True" ] || stop pairing "the action pairing not passed (pour/pairing.json)"
[ -e $O/bench_c.json ] || $PY -I $D/po_pour_bench.py --batch 8 --clip 13 --steps ${PO_BENCH_STEPS:-500} --out $O/bench_c.json --workers ${PO_WORKERS:-6} ${PO_BENCH_ARGS:-} \
  || stop bench "the PT-C bench failed (e.g. out of memory): batch 8, clip 13 does not run on this card; tell Lab (pour/bench_c.json missing)"
echo "inputs and checks done $(date -u +%FT%TZ): V-token, V-list, pairing, bench"
status() {  # status <first_run_stopped|diverged> <seed> <dir>
  $PY - "$O/run_status_s$2.json" "$1" "$2" "$3" <<'PY'
import json, re, sys
from pathlib import Path
f, what, seed, d = sys.argv[1:5]
st = json.load(open(f)) if Path(f).exists() else {"diverged": [], "first_run_stopped": []}
e = {"arm": "PT-C (pour)", "seed": int(seed), "step": int(re.search(r"step (\d+)", (Path(d) / "NONFINITE").read_text()).group(1))}
if e not in st[what]:
    st[what].append(e)
    Path(f + ".tmp").write_text(json.dumps(st, indent=1) + "\n")
    Path(f + ".tmp").replace(f)
PY
}
for S in $SEEDS; do
  RUN=$TR/PTC_pour_s$S
  RUN1=${RUN}_try1
  while true; do
    if [ -e $RUN/TRAIN_DONE ]; then echo "PT-C (pour) seed $S trained"; break; fi
    if [ -e $RUN/NONFINITE ]; then
      if [ -e $RUN1 ]; then status diverged $S $RUN; echo "PT-C (pour) seed $S stopped again: 학습 발산"; break; fi
      mv $RUN $RUN1; [ -e $O/vrecipe_s$S.json ] && mv $O/vrecipe_s$S.json $O/vrecipe_s${S}_try1.json
      status first_run_stopped $S $RUN1; echo "PT-C (pour) seed $S first run stopped, moved to $RUN1; again from the start"
    fi
    if [ -e $O/vrecipe_s$S.json ] && [ "$(jget $O/vrecipe_s$S.json passed)" != "True" ]; then stop vrecipe_s$S "V-recipe of seed $S failed before (pour/vrecipe_s$S.json)"; fi
    RES=""; [ -e $RUN/config.json ] && RES="--resume"
    echo "train PT-C (pour) seed $S $RES $(date -u +%FT%TZ)"
    $PY -I $D/po_pour_train.py train --kind PT --arm C --seed $S --batch 8 --clip 13 --out $RUN --workers ${PO_WORKERS:-6} $RES ${PO_TRAIN_ARGS:-} &
    pid=$!
    if [ ! -e $O/vrecipe_s$S.json ]; then
      until [ -e $RUN/config.json ] || ! kill -0 $pid 2>/dev/null; do sleep 5; done
      if [ -e $RUN/config.json ]; then
        vs=0; CUDA_VISIBLE_DEVICES= $PY -I $D/po_pour.py vrecipe --run $RUN --ref-config $IN/m4_PTC_s0_config.json --out $O/vrecipe_s$S.json || vs=$?
        if [ $vs -ne 0 ]; then kill $pid 2>/dev/null || true; wait $pid || true; stop vrecipe_s$S "V-recipe of seed $S not passed (pour/vrecipe_s$S.json); the training was stopped"; fi
      fi
    fi
    rc=0; wait $pid || rc=$?
    if [ $rc -ne 0 ] && [ ! -e $RUN/NONFINITE ]; then echo "PT-C (pour) seed $S failed (rc $rc): stop"; exit $rc; fi
  done
done
date -u +%FT%TZ > $O/POUR_TRAIN_DONE
echo "po pour done $(date -u +%FT%TZ)"
