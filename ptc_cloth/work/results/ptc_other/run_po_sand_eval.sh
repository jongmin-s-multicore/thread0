#!/bin/bash
# PT-C on other datasets, ACWM-Phys Push Sand: the evaluation of the two rows on host1's card (design results/lab/design/20261208_ptc_other_datasets/
# design.md 4.1, 6, 12, 15; po_sand_eval.py; Lab 2026-12-08; Coder). The same card for both rows (design 2). Run by Hardware in tmux after the PT-C sand training:
#   tmux new -d -s po-sand-eval 'PO_ROOT=.. PO_SAND_STORE=.. PO_SAND_DATA=.. PO_SAND_BASE=.. PO_RUNS=.. PO_TRAIN_RUNS=.. PO_PY=.. FT_REPO_CLOTH=.. LP_ROOT=.. \
#     TORCH_HOME=.. CUDA_VISIBLE_DEVICES=0 bash <code root>/results/ptc_other/run_po_sand_eval.sh 0 2>&1 | tee -a <log>'
# Paths: as run_po_sand_v2.sh; PO_SAND_QUANT the October values results/acwm_phys/sand_h1f5_quant.json (default PO_IN/sand_h1f5_quant.json when there, else
# PO_ROOT/results/acwm_phys/sand_h1f5_quant.json; copied from the lab machine). Argument: the PT-C seed (0).
# Steps (a step whose output exists is skipped; a failed check writes PO_RUNS/sand/STOP_<what> and stops, exit 3):
#   0 sha256: ptc_other SHA256SUMS_po_sand, _po_sand_v2, _po_sand_eval; lc6_patch SHA256SUMS_stage0, _stage1_v3; the run's TRAIN_DONE
#   1 V-repro (12.2.1): po_sand_eval.py vrepro -> sand/vrepro.json; not passed -> STOP_vrepro (design 6: fix before reading)
#   2 the baseline: po_sand_eval.py eval --row DINOWM -> sand/eval/DINOWM_sand.npz
#   3 PT-C: the five checkpoints 53,014 .. 61,170 of PO_TRAIN_RUNS/PTC_sand_s<S> -> sand/eval/PTC_sand_s<S>_e26..30.npz (a run without TRAIN_DONE stops:
#     STOP_train; a diverged run (sand/run_status_s<S>.json) is not evaluated: SAND_EVAL_DIVERGED_s<S>)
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
echo "po sand eval start $(date -u +%FT%TZ) host $(hostname) GPU ${CUDA_VISIBLE_DEVICES:-none} seed $S"
stop() { echo "$2" > $O/STOP_$1; echo "stop: $2"; exit 3; }
case "$S" in ''|*[!0-9]*) echo "seed must be a number" >&2; exit 1 ;; esac
(cd $D && sha256sum -c --quiet SHA256SUMS_po_sand SHA256SUMS_po_sand_v2 SHA256SUMS_po_sand_eval) || stop code "ptc_other sha256"
(cd $LC && sha256sum -c --quiet SHA256SUMS_stage0 SHA256SUMS_stage1_v3) || stop code "lc6_patch sha256"
RUN=$TR/PTC_sand_s$S
if [ -e $O/run_status_s$S.json ] && grep -q diverged $O/run_status_s$S.json; then date -u +%FT%TZ > $O/SAND_EVAL_DIVERGED_s$S; fi
[ -e $O/vrepro.json ] || { $PY $D/po_sand_eval.py vrepro --out $O/vrepro.json ${PO_EVAL_ARGS:-} || true; }
$PY -c "import json, sys; sys.exit(0 if json.load(open(sys.argv[1]))['passed'] else 1)" $O/vrepro.json || stop vrepro "V-repro not passed ($O/vrepro.json)"
[ -e $O/eval/DINOWM_sand.npz ] || $PY $D/po_sand_eval.py eval --row DINOWM --out $O/eval/DINOWM_sand.npz ${PO_EVAL_ARGS:-}
if [ ! -e $O/SAND_EVAL_DIVERGED_s$S ]; then
  [ -e $RUN/TRAIN_DONE ] || stop train "$RUN has no TRAIN_DONE"
  for ks in 26:53014 27:55053 28:57092 29:59131 30:61170; do
    k=${ks%%:*}; st=${ks##*:}
    o=$O/eval/PTC_sand_s${S}_e$k.npz
    [ -e $o ] || $PY $D/po_sand_eval.py eval --row PTC --run $RUN --step $st --out $o ${PO_EVAL_ARGS:-}
  done
fi
date -u +%FT%TZ > $O/SAND_EVAL_DONE
echo "po sand eval done $(date -u +%FT%TZ)"
