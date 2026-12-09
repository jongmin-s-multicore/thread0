#!/usr/bin/env bash
# H-pview v3 (design 20261208_ptc_pview 2-4, 6, 12, 14; pm_pview_v3.py over v2 and v1: 40 then 80 passes, the explained ratio; Coder 2026-12-08). CPU only, one job at a time in a systemd scope
# (MemoryMax 8G, no swap). Run by Hardware in tmux on this machine (cloth inputs):
#   tmux new -d -s pm-pview 'DINO_WORK=$PWD bash results/ptc_mech/run_pm_pview_v3.sh 2>&1 | tee -a runs/ptc_mech/pview/run.log'
# Steps (a step whose output exists is skipped): prep (data_ssd/ptc_pview/prep.json) -> fit (runs/ptc_mech/pview/probe.json) -> roll (only after P's
# runs/ptc_mech/p/P_DONE; else PVIEW_ROLL_WAIT and the script ends after video) -> video. Markers in runs/ptc_mech/pview/: PVIEW_DONE, PVIEW_FAILED (step).
# Environment: PM_PVIEW_THREADS (default 8), PM_PY.
set -u
W=${DINO_WORK:?DINO_WORK not set}
HERE=$W/results/ptc_mech
O=$W/runs/ptc_mech/pview
ST=$W/data_ssd/ptc_pview
PY=${PM_PY:-$W/envs/dino_wm/bin/python}
TH=${PM_PVIEW_THREADS:-8}
mkdir -p "$O"
fail() { echo "[$(date -u +%FT%TZ)] FAILED: $1"; echo "$1" > "$O/PVIEW_FAILED"; exit 1; }
cd "$W/thread0-clothsize" || fail "no thread0-clothsize"
# shellcheck disable=SC1091
source repro/env.sh >/dev/null 2>&1 || fail "repro/env.sh"
(cd "$HERE" && sha256sum -c --quiet SHA256SUMS_pm_pview SHA256SUMS_pm_pview_v2 SHA256SUMS_pm_pview_v3) || fail "sha256 of the code (SHA256SUMS_pm_pview, _v2, _v3)"
(cd "$W/results/lc6_patch" && sha256sum -c --quiet SHA256SUMS_stage0 SHA256SUMS_stage1 SHA256SUMS_stage3_v3) || fail "lc6_patch sha256"
(cd "$W/results/cloth_mid4" && sha256sum -c --quiet SHA256SUMS_m4_stage1) || fail "cloth_mid4 sha256"
(cd "$W/results/lehami_cloth" && grep -E " (lc_common|lc_eval)\.py$" SHA256SUMS | sha256sum -c --quiet -) || fail "lehami_cloth lc_common, lc_eval sha256"
J() {  # J <done file> <command>
  [ -e "$1" ] && { echo "skip $2 (done)"; return 0; }
  echo "[$(date -u +%FT%TZ)] $2"
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=$TH systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 \
    env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=$TH DINO_WORK="$W" $PY -I "$HERE/pm_pview_v3.py" "$2" --threads "$TH" || fail "$2"
}
J "$ST/prep.json" prep
J "$O/probe.json" fit
if [ -e "$W/runs/ptc_mech/p/P_DONE" ]; then rm -f "$O/PVIEW_ROLL_WAIT"; J "$O/rollout.json" roll
else date -u +%FT%TZ > "$O/PVIEW_ROLL_WAIT"; echo "roll waits for P (runs/ptc_mech/p/P_DONE); run again then"; fi
J "$O/video/frames.json" video
[ -e "$O/rollout.json" ] && date -u +%FT%TZ > "$O/PVIEW_DONE"
echo "[$(date -u +%FT%TZ)] pview done"
