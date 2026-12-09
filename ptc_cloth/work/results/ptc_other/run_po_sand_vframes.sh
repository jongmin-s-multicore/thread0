#!/bin/bash
# Push Sand video frames (po_sand_vframes.py; Lab 2026-12-08; Coder2). Run by Hardware on the host of the passed Push Sand evaluation (host0), the same card,
# with the same environment variables as run_po_sand_eval_v2.sh (py_with_stubs.sh as PO_PY if the host uses it). Argument none (PT-C seed 0).
#   tmux new -d -s po-sand-vframes '<env> bash <code root>/results/ptc_other/run_po_sand_vframes.sh 2>&1 | tee -a <log>'
# Output PO_RUNS/sand/vframes/frames.npz and frames.npz.sha256 (copy both back); end mark sand/VFRAMES_DONE; a failed check writes sand/STOP_vframes.
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd)
PY=${PO_PY:-python}
R=${PO_ROOT:-${DINO_WORK:?set PO_ROOT or DINO_WORK}}
export PO_ROOT=$R
export PO_SAND_STORE=${PO_SAND_STORE:-$R/data_ssd/ptc_other/sand}
RUNS=${PO_RUNS:-$R/runs/ptc_other}
TR=${PO_TRAIN_RUNS:-$R/train_runs/ptc_other}
O=$RUNS/sand
mkdir -p $O/vframes
echo "po sand vframes start $(date -u +%FT%TZ) host $(hostname) GPU ${CUDA_VISIBLE_DEVICES:-none}"
stop() { echo "$1" > $O/STOP_vframes; echo "stop: $1"; exit 3; }
(cd $D && sha256sum -c --quiet SHA256SUMS_po_sand SHA256SUMS_po_sand_v2 SHA256SUMS_po_sand_eval SHA256SUMS_po_sand_videos) || stop "ptc_other sha256"
[ -e $O/vframes/frames.npz ] || $PY $D/po_sand_vframes.py --run $TR/PTC_sand_s0 --out $O/vframes/frames.npz ${PO_VF_ARGS:-} || stop "frames: check or run failed"
date -u +%FT%TZ > $O/VFRAMES_DONE
echo "po sand vframes done $(date -u +%FT%TZ)"
