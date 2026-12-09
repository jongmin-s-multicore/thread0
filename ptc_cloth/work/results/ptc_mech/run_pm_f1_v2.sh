#!/usr/bin/env bash
# PT-C mechanism, F1 v2 (design 14.2, 17.3, 49, 50: u = the actions of steps k - 1 and k; pm_f1_v2.py over the passed pm_f1.py; Coder 2026-12-08). CPU only, one job at a time under the 8 GB cap (design 30). Run in tmux:
#   tmux new -d -s pm_f1 'bash results/ptc_mech/run_pm_f1_v2.sh 2>&1 | tee -a runs/ptc_mech/f1_v2/run.log'
# Steps (each skipped when its output exists): V-sg, mid4, nine, parabola (only when f1_store/train_tokens_300_399.npy is there; otherwise
# F1_PARABOLA_WAIT and the script stops after nine), diff (after mid4 and parabola). Marker F1_DONE at the end; F1_FAILED with the step on a failure.
set -u
W=${DINO_WORK:-$DINO_WORK}
cd "$W" || exit 1
OUT=$W/runs/ptc_mech/f1_v2
mkdir -p "$OUT"
PY=${PM_PY:-$W/envs/dino_wm/bin/python}
TH=${PM_F1_THREADS:-8}
fail() { echo "[$(date -u +%FT%TZ)] FAILED: $1"; echo "$1" > "$OUT/F1_FAILED"; exit 1; }
log() { echo "[$(date -u +%FT%TZ)] [F1] $*"; }
(cd results/ptc_mech && sha256sum -c --quiet SHA256SUMS_pm_f1 SHA256SUMS_pm_f1_v2) || fail "0 sha256 of results/ptc_mech (SHA256SUMS_pm_f1, _v2)"
CAP=(systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0)
J() { CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=$TH "${CAP[@]}" env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=$TH DINO_WORK="$W" $PY -I "$W/results/ptc_mech/pm_f1_v2.py" "$@"; }
[ -e "$OUT/v_sg.json" ] || { J vsg || fail "1 V-sg"; }
for c in mid4 nine; do
  [ -e "$OUT/$c.json" ] || { log "$c"; J run --cond "$c" --threads "$TH" || fail "2 $c"; }
done
if [ ! -e "$OUT/parabola.json" ]; then
  if [ ! -e "$W/data_ssd/pw_patch/solver_xfer/host4/pw/f1_store/train_tokens_300_399.npy" ]; then
    date -u +%FT%TZ > "$OUT/F1_PARABOLA_WAIT"; log "parabola waits for the train tokens 300-399 (Hardware); run again when they are there"; exit 0
  fi
  rm -f "$OUT/F1_PARABOLA_WAIT"
  log parabola; J run --cond parabola --threads "$TH" || fail "3 parabola"
fi
[ -e "$OUT/diff.json" ] || { J diff || fail "4 diff"; }
date -u +%FT%TZ > "$OUT/F1_DONE"; log done
