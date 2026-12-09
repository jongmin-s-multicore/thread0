#!/bin/bash
# PT-C on other datasets, ACWM-Phys Push Sand: the evaluation of the two rows on one card (design results/lab/design/20261208_ptc_other_datasets/
# design.md 4.1, 6, 12, 15, 18; po_sand_eval.py; Lab 2026-12-08; Coder2). Run by Hardware in tmux after the PT-C sand training:
#   tmux new -d -s po-sand-eval 'PO_ROOT=.. PO_SAND_STORE=.. PO_SAND_DATA=.. PO_SAND_BASE=.. PO_RUNS=.. PO_TRAIN_RUNS=.. PO_PY=.. FT_REPO_CLOTH=.. LP_ROOT=.. \
#     TORCH_HOME=.. CUDA_VISIBLE_DEVICES=0 bash <code root>/results/ptc_other/run_po_sand_eval_v2.sh 0 2>&1 | tee -a <log>'
# v2 of run_po_sand_eval.sh (passed, SHA256SUMS_po_sand_eval 70b3e55c, not changed). One change (Lab 2026-12-08, found by Coder1): v1 read the run status
#   with `grep -q diverged`, which also matches {"diverged": [], ...}, the file run_po_sand_v2.sh writes when only the first run stopped; a seed trained
#   again after one stop was then skipped as diverged. v2 reads sand/run_status_s<S>.json as json: the seed is diverged only when the "diverged" list is
#   not empty. No file -> not diverged. A file that is not json or has no "diverged" list -> STOP_status (exit 3). A SAND_EVAL_DIVERGED_s<S> that v1 wrote
#   while the list is empty is moved to SAND_EVAL_DIVERGED_s<S>.v1 (kept, not deleted) and the PT-C checkpoints are evaluated.
# Everything else as v1:
# Paths: as run_po_sand_v2.sh; PO_SAND_QUANT the October values results/acwm_phys/sand_h1f5_quant.json (default PO_IN/sand_h1f5_quant.json when there, else
# PO_ROOT/results/acwm_phys/sand_h1f5_quant.json; copied from the lab machine). Argument: the PT-C seed (0).
# Steps (a step whose output exists is skipped; a failed check writes PO_RUNS/sand/STOP_<what> and stops, exit 3):
#   0 sha256: ptc_other SHA256SUMS_po_sand, _po_sand_v2, _po_sand_eval, _po_sand_eval_v2; lc6_patch SHA256SUMS_stage0, _stage1_v3; the run's TRAIN_DONE
#   1 V-repro (12.2.1): po_sand_eval.py vrepro -> sand/vrepro.json; not passed -> STOP_vrepro (design 6: fix before reading)
#   2 the baseline: po_sand_eval.py eval --row DINOWM -> sand/eval/DINOWM_sand.npz
#   3 PT-C: the five checkpoints 53,014 .. 61,170 of PO_TRAIN_RUNS/PTC_sand_s<S> -> sand/eval/PTC_sand_s<S>_e26..30.npz (a run without TRAIN_DONE stops:
#     STOP_train; a diverged run (above) is not evaluated: SAND_EVAL_DIVERGED_s<S>)
#   sand/SAND_EVAL_DONE at the end.
set -euo pipefail
S=${1:-0}
D=$(cd "$(dirname "$0")" && pwd)
LC=${PO_LC6P_CODE:-$(cd "$D/../lc6_patch" && pwd)}
PY=${PO_PY:-python}
R=${PO_ROOT:-${DINO_WORK:?set PO_ROOT or DINO_WORK}}
export PO_ROOT=$R
export PO_SAND_STORE=${PO_SAND_STORE:-$R/data_ssd/ptc_other/sand}
RUNS=${PO_RUNS:-$R/runs/ptc_other}
TR=${PO_TRAIN_RUNS:-$R/train_runs/ptc_other}
O=$RUNS/sand
IN=${PO_IN:-$O/in}
[ -e "$IN/sand_h1f5_quant.json" ] && export PO_SAND_QUANT=${PO_SAND_QUANT:-$IN/sand_h1f5_quant.json}
mkdir -p $O/eval
echo "po sand eval v2 start $(date -u +%FT%TZ) host $(hostname) GPU ${CUDA_VISIBLE_DEVICES:-none} seed $S"
stop() { echo "$2" > $O/STOP_$1; echo "stop: $2"; exit 3; }
case "$S" in ''|*[!0-9]*) echo "seed must be a number" >&2; exit 1 ;; esac
(cd $D && sha256sum -c --quiet SHA256SUMS_po_sand SHA256SUMS_po_sand_v2 SHA256SUMS_po_sand_eval SHA256SUMS_po_sand_eval_v2) || stop code "ptc_other sha256"
(cd $LC && sha256sum -c --quiet SHA256SUMS_stage0 SHA256SUMS_stage1_v3) || stop code "lc6_patch sha256"
RUN=$TR/PTC_sand_s$S
ST=$O/run_status_s$S.json
DIV=0
if [ -e $ST ]; then
  # exit 0: the "diverged" list is not empty; 1: empty; 2: not json or no "diverged" list
  rc=0; $PY -c '
import json, sys
try:
    d = json.load(open(sys.argv[1]))["diverged"]
except Exception:
    sys.exit(2)
sys.exit(2 if not isinstance(d, list) else (0 if d else 1))' $ST || rc=$?
  case $rc in
    0) DIV=1 ;;
    1) DIV=0 ;;
    *) stop status "$ST is not json or has no \"diverged\" list" ;;
  esac
fi
if [ $DIV = 1 ]; then
  [ -e $O/SAND_EVAL_DIVERGED_s$S ] || date -u +%FT%TZ > $O/SAND_EVAL_DIVERGED_s$S
elif [ -e $O/SAND_EVAL_DIVERGED_s$S ]; then
  mv $O/SAND_EVAL_DIVERGED_s$S $O/SAND_EVAL_DIVERGED_s$S.v1
  echo "SAND_EVAL_DIVERGED_s$S was written by v1 while the diverged list is empty: moved to SAND_EVAL_DIVERGED_s$S.v1"
fi
[ -e $O/vrepro.json ] || { $PY $D/po_sand_eval.py vrepro --out $O/vrepro.json ${PO_EVAL_ARGS:-} || true; }
$PY -c "import json, sys; sys.exit(0 if json.load(open(sys.argv[1]))['passed'] else 1)" $O/vrepro.json || stop vrepro "V-repro not passed ($O/vrepro.json)"
[ -e $O/eval/DINOWM_sand.npz ] || $PY $D/po_sand_eval.py eval --row DINOWM --out $O/eval/DINOWM_sand.npz ${PO_EVAL_ARGS:-}
if [ $DIV = 0 ]; then
  [ -e $RUN/TRAIN_DONE ] || stop train "$RUN has no TRAIN_DONE"
  for ks in 26:53014 27:55053 28:57092 29:59131 30:61170; do
    k=${ks%%:*}; st=${ks##*:}
    o=$O/eval/PTC_sand_s${S}_e$k.npz
    [ -e $o ] || $PY $D/po_sand_eval.py eval --row PTC --run $RUN --step $st --out $o ${PO_EVAL_ARGS:-}
  done
fi
date -u +%FT%TZ > $O/SAND_EVAL_DONE
echo "po sand eval v2 done $(date -u +%FT%TZ)"
