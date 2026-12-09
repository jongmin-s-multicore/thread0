#!/bin/bash
# Push Sand rollout token error (po_sand_zroll.py; Lab 2026-12-08; Coder2). Run by Hardware on the host of the passed Push Sand evaluation (host0), the same
# card, with the same environment variables as run_po_sand_eval_v2.sh (PO_ROOT, PO_SAND_STORE, PO_SAND_DATA, PO_SAND_BASE, PO_RUNS, PO_TRAIN_RUNS, PO_PY,
# FT_REPO_CLOTH, LP_ROOT, TORCH_HOME, CUDA_VISIBLE_DEVICES; py_with_stubs.sh as PO_PY if the host uses it):
#   tmux new -d -s po-sand-zroll '<env> bash <code root>/results/ptc_other/run_po_sand_zroll.sh 0 2>&1 | tee -a <log>'
# Needs the stored evaluation PO_RUNS/sand/eval/{DINOWM_sand,PTC_sand_s<S>_e26..30}.npz. Output PO_RUNS/sand/zroll/*.npz and values.json; end mark
# sand/ZROLL_DONE; a failed check or a code file that differs writes sand/STOP_zroll_<what> and stops (exit 3). Existing outputs are skipped.
set -euo pipefail
S=${1:-0}
D=$(cd "$(dirname "$0")" && pwd)
PY=${PO_PY:-python}
R=${PO_ROOT:-${DINO_WORK:?set PO_ROOT or DINO_WORK}}
export PO_ROOT=$R
export PO_SAND_STORE=${PO_SAND_STORE:-$R/data_ssd/ptc_other/sand}
RUNS=${PO_RUNS:-$R/runs/ptc_other}
TR=${PO_TRAIN_RUNS:-$R/train_runs/ptc_other}
O=$RUNS/sand
mkdir -p $O/zroll
echo "po sand zroll start $(date -u +%FT%TZ) host $(hostname) GPU ${CUDA_VISIBLE_DEVICES:-none} seed $S"
stop() { echo "$2" > $O/STOP_zroll_$1; echo "stop: $2"; exit 3; }
case "$S" in ''|*[!0-9]*) echo "seed must be a number" >&2; exit 1 ;; esac
(cd $D && sha256sum -c --quiet SHA256SUMS_po_sand SHA256SUMS_po_sand_v2 SHA256SUMS_po_sand_eval SHA256SUMS_po_sand_zroll) || stop code "ptc_other sha256"
for l in DINOWM_sand PTC_sand_s${S}_e26 PTC_sand_s${S}_e27 PTC_sand_s${S}_e28 PTC_sand_s${S}_e29 PTC_sand_s${S}_e30; do
  [ -e $O/eval/$l.npz ] || stop eval "no stored evaluation $O/eval/$l.npz"
done
[ -e $O/zroll/DINOWM_sand.npz ] || $PY $D/po_sand_zroll.py eval --row DINOWM --out $O/zroll/DINOWM_sand.npz ${PO_ZROLL_ARGS:-} || stop check "DINOWM: check or run failed"
for ks in 26:53014 27:55053 28:57092 29:59131 30:61170; do
  k=${ks%%:*}; st=${ks##*:}
  o=$O/zroll/PTC_sand_s${S}_e$k.npz
  [ -e $o ] || $PY $D/po_sand_zroll.py eval --row PTC --run $TR/PTC_sand_s$S --step $st --out $o ${PO_ZROLL_ARGS:-} || stop check "PTC e$k: check or run failed"
done
[ -e $O/zroll/values.json ] || $PY $D/po_sand_zroll.py report --seed $S --out $O/zroll/values.json || stop report "report failed"
date -u +%FT%TZ > $O/ZROLL_DONE
echo "po sand zroll done $(date -u +%FT%TZ)"
