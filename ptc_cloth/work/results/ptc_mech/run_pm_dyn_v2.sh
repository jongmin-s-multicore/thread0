#!/bin/bash
# Version 2 of run_pm_dyn.sh (not changed): runs pm_dyn_v2.py (Designer 2026-12-08: p_int = the step's p'), outputs runs/ptc_mech/dyn_v2.
# PT-C dynamics (plan results/lab/design/20261208_ptc_dynamics/plan.md ebdc8fa8; pm_dyn.py; Coder1 2026-12-08). CPU only, one process at a time, each under an
# 8 GB memory scope (Lab's rule 12-08). Run by Hardware in tmux from thread0-clothsize with repro/env.sh sourced:
#   tmux new -d -s pm-dyn 'cd <root>/thread0-clothsize && source repro/env.sh && bash <root>/results/ptc_mech/run_pm_dyn_v2.sh 2>&1 | tee -a <root>/runs/ptc_mech/dyn_v2/run.log'
# Steps (a row whose npz exists is skipped; a failed check stops the chain, exit 3): sha256 (SHA256SUMS_pm_dyn, SHA256SUMS_pm_p); roll C_s0, C_s1, C_s2, then
# B_s2, B_s3, M_s0, M_s1, M_s2 (E5 / the MSE table); summary -> runs/ptc_mech/dyn/summary.json; runs/ptc_mech/dyn/DYN_DONE at the end.
# Environment: PM_DYN_OUT (default <root>/runs/ptc_mech/dyn), PM_PY (default <root>/envs/dino_wm/bin/python), PM_DYN_THREADS (8), PM_DYN_WORKERS (4).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
W=$(cd "$HERE/../.." && pwd)
OUT=${PM_DYN_OUT:-$W/runs/ptc_mech/dyn_v2}
PY=${PM_PY:-$W/envs/dino_wm/bin/python}
mkdir -p "$OUT"
log() { echo "[$(date -u +%FT%TZ)] $*"; }
(cd "$HERE" && sha256sum -c --quiet SHA256SUMS_pm_dyn_v2 SHA256SUMS_pm_p) || { log "FAILED: sha256"; exit 3; }
run() { CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=${PM_DYN_THREADS:-8} OMP_WAIT_POLICY=PASSIVE systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 \
  --setenv=PATH="$PATH" --setenv=LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}" --setenv=PYTHONPATH="${PYTHONPATH:-}" --setenv=PM_DYN_OUT="$OUT" "$PY" -I -B "$HERE/pm_dyn_v2.py" "$@"; }
for r in C_s0 C_s1 C_s2 B_s2 B_s3 M_s0 M_s1 M_s2; do
  if [ -e "$OUT/$r.npz" ]; then log "$r done before"; continue; fi
  log "roll $r"
  rc=0; run roll --row "$r" --threads "${PM_DYN_THREADS:-8}" --workers "${PM_DYN_WORKERS:-4}" || rc=$?
  [ $rc -eq 0 ] || { log "FAILED: roll $r (rc $rc, $OUT/$r.json)"; exit 3; }
done
[ -e "$OUT/summary.json" ] || run summary || { log "FAILED: summary"; exit 3; }
date -u +%FT%TZ > "$OUT/DYN_DONE"
log "done"
