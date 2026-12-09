#!/bin/bash
# PT-C on other datasets, ACWM-Phys Pour Water: the evaluation of the two rows on one card (design results/lab/design/20261208_ptc_other_datasets/
# design.md 16.3, 16.5, 17, 19; po_pour_eval.py; Lab 2026-12-08; Coder 2 2026-12-08). Follows run_po_sand_eval.sh (passed, not changed). Run by Hardware in tmux
# after the PT-C pour training, with the DINO-WM env sourced (plan.py and eval_pour_water.py import it):
#   tmux new -d -s po-pour-eval 'cd <root>/thread0-clothsize && source repro/env.sh && PO_ROOT=.. PO_POUR_STORE=.. PO_POUR_DATA=.. PO_POUR_BASE=.. PO_RUNS=.. \
#     PO_TRAIN_RUNS=.. PO_PY=.. FT_REPO_CLOTH=.. LP_ROOT=.. TORCH_HOME=.. CUDA_VISIBLE_DEVICES=0 bash <code root>/results/ptc_other/run_po_pour_eval.sh 0 2>&1 | tee -a <log>'
# Paths: as run_po_pour.sh; PO_POUR_OCT the October M3 fills results/pour_water/h1f5_ep6.json (default PO_IN/h1f5_ep6.json when there, else
# PO_ROOT/results/pour_water/h1f5_ep6.json; copied from the lab machine). PO_POUR_STARTS (default 240) is only read by po_pour_train.swap(). Argument: the seed (0).
# Steps (a step whose output exists is skipped; a failed check writes PO_RUNS/pour/STOP_<what> and stops, exit 3):
#   0 sha256: ptc_other SHA256SUMS_po_pour, _po_pour_eval; lc6_patch SHA256SUMS_stage0, _stage1_v3
#   1 V-repro: po_pour_eval.py vrepro -> pour/vrepro.json; not passed -> STOP_vrepro (design 6: fix before reading)
#   2 the baseline: po_pour_eval.py eval --row DINOWM -> pour/eval/DINOWM_pour.npz (steps 1-2 need no PT-C run: they can run before the training ends)
#   3 PT-C: the five checkpoints 53,014 .. 61,170 of PO_TRAIN_RUNS/PTC_pour_s<S> -> pour/eval/PTC_pour_s<S>_e26..30.npz (a run without TRAIN_DONE stops:
#     STOP_train; a diverged run (pour/run_status_s<S>.json) is not evaluated: POUR_EVAL_DIVERGED_s<S>)
#   pour/POUR_EVAL_DONE at the end.
set -euo pipefail
S=${1:-0}
D=$(cd "$(dirname "$0")" && pwd)
LC=${PO_LC6P_CODE:-$(cd "$D/../lc6_patch" && pwd)}
PY=${PO_PY:-python}
R=${PO_ROOT:-${DINO_WORK:?set PO_ROOT or DINO_WORK}}
export PO_ROOT=$R
export PO_POUR_STORE=${PO_POUR_STORE:-$R/data_ssd/ptc_other/pour}
export PO_POUR_STARTS=${PO_POUR_STARTS:-240}
RUNS=${PO_RUNS:-$R/runs/ptc_other}
TR=${PO_TRAIN_RUNS:-$R/train_runs/ptc_other}
O=$RUNS/pour
IN=${PO_IN:-$O/in}
[ -e "$IN/h1f5_ep6.json" ] && export PO_POUR_OCT=${PO_POUR_OCT:-$IN/h1f5_ep6.json}
mkdir -p $O/eval
echo "po pour eval start $(date -u +%FT%TZ) host $(hostname) GPU ${CUDA_VISIBLE_DEVICES:-none} seed $S"
stop() { echo "$2" > $O/STOP_$1; echo "stop: $2"; exit 3; }
case "$S" in ''|*[!0-9]*) echo "seed must be a number" >&2; exit 1 ;; esac
(cd $D && sha256sum -c --quiet SHA256SUMS_po_pour SHA256SUMS_po_pour_eval) || stop code "ptc_other sha256"
(cd $LC && sha256sum -c --quiet SHA256SUMS_stage0 SHA256SUMS_stage1_v3) || stop code "lc6_patch sha256"
RUN=$TR/PTC_pour_s$S
# a diverged seed = a non-empty "diverged" list (the file also exists after a first stop that was trained again; run_po_sand_eval.sh's grep matched the key then)
if [ -e $O/run_status_s$S.json ] && $PY -c "import json, sys; sys.exit(0 if json.load(open(sys.argv[1]))['diverged'] else 1)" $O/run_status_s$S.json; then
  date -u +%FT%TZ > $O/POUR_EVAL_DIVERGED_s$S
fi
[ -e $O/vrepro.json ] || { $PY $D/po_pour_eval.py vrepro --out $O/vrepro.json ${PO_EVAL_ARGS:-} || true; }
$PY -c "import json, sys; sys.exit(0 if json.load(open(sys.argv[1]))['passed'] else 1)" $O/vrepro.json || stop vrepro "V-repro not passed ($O/vrepro.json)"
[ -e $O/eval/DINOWM_pour.npz ] || $PY $D/po_pour_eval.py eval --row DINOWM --out $O/eval/DINOWM_pour.npz ${PO_EVAL_ARGS:-}
if [ ! -e $O/POUR_EVAL_DIVERGED_s$S ]; then
  [ -e $RUN/TRAIN_DONE ] || stop train "$RUN has no TRAIN_DONE"
  for ks in 26:53014 27:55053 28:57092 29:59131 30:61170; do
    k=${ks%%:*}; st=${ks##*:}
    o=$O/eval/PTC_pour_s${S}_e$k.npz
    [ -e $o ] || $PY $D/po_pour_eval.py eval --row PTC --run $RUN --step $st --out $o ${PO_EVAL_ARGS:-}
  done
fi
date -u +%FT%TZ > $O/POUR_EVAL_DONE
echo "po pour eval done $(date -u +%FT%TZ)"
