#!/usr/bin/env bash
# PT-C mechanism, CPU rows E1, E7, T2 on stored checkpoints (pm_cpu.py; design 3.3, 4.2, 4.4, 13, 16.4, 17.2; Coder 2026-12-08). Run by Hardware in tmux on this
# machine while the GPUs train; Hardware chooses when (Lab 2026-12-08: RAM rule). Each job runs alone in a systemd scope with MemoryMax (default 8G) and no swap.
#   tmux new -d -s pm-cpu 'bash $DINO_WORK/results/ptc_mech/run_pm_cpu.sh [e1|e7|t2|all] 2>&1 | tee -a $DINO_WORK/runs/ptc_mech/cpu/run.log'
# Jobs, in order (a job whose json exists is skipped): vjac; e1 C0 C1 C2 B1 B2 B3 M0 M1 M2; e7 R C0 C1 C2 B1 B2 B3 M0 M1 M2; t2 the nine rows.
# Environment: PM_CPU_THREADS (default 8), PM_CPU_MEM (default 8G), PM_PY. A failed job writes runs/ptc_mech/cpu/CPU_FAILED (with the job) and stops.
# Marker runs/ptc_mech/cpu/CPU_<what>_DONE at the end.
set -u
WHAT=${1:-all}
W=${DINO_WORK:?DINO_WORK not set}
HERE=$W/results/ptc_mech
O=$W/runs/ptc_mech/cpu
PY=${PM_PY:-python}
TH=${PM_CPU_THREADS:-8}
MEM=${PM_CPU_MEM:-8G}
mkdir -p "$O"
fail() { echo "[$(date -u +%FT%TZ)] FAILED: $1"; echo "$1" > "$O/CPU_FAILED"; exit 1; }
cd "$W/thread0-clothsize" || fail "no thread0-clothsize"
# shellcheck disable=SC1091
source repro/env.sh >/dev/null 2>&1 || fail "repro/env.sh"
(cd "$HERE" && sha256sum -c SHA256SUMS_pm_cpu >/dev/null) || fail "sha256 of the code (SHA256SUMS_pm_cpu)"
(cd "$W/results/cloth_mid4" && sha256sum -c SHA256SUMS_m4_stage1 SHA256SUMS_m4_m_v2 SHA256SUMS_m4_m >/dev/null) || fail "cloth_mid4 sha256"
(cd "$W/results/lc6_patch" && sha256sum -c SHA256SUMS_stage0 SHA256SUMS_stage1 SHA256SUMS_stage3_v3 >/dev/null) || fail "lc6_patch sha256"
job() {  # job <json> <args...>
  local f=$1; shift
  [ -e "$f" ] && { echo "skip $* (done)"; return 0; }
  echo "[$(date -u +%FT%TZ)] $*"
  CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=$MEM -p MemorySwapMax=0 --setenv=DINO_WORK=$W --setenv=DINO_TRAIN="$DINO_TRAIN" \
    --setenv=OMP_NUM_THREADS=$TH $PY -I "$HERE/pm_cpu.py" "$@" || fail "$*"
}
job "$O/vjac.json" vjac --out "$O/vjac.json"
ROWS="C:0 C:1 C:2 B:1 B:2 B:3 M:0 M:1 M:2"
for w in e1 e7 t2; do
  case "$WHAT" in all|$w) ;; *) continue ;; esac
  [ "$w" = e7 ] && job "$O/e7/R.json" e7 --row R --threads "$TH"
  for rs in $ROWS; do
    r=${rs%%:*}; s=${rs##*:}
    job "$O/$w/${r}_s$s.json" $w --row "$r" --seed "$s" --threads "$TH"
  done
  date -u +%FT%TZ > "$O/CPU_${w}_DONE"
done
echo "[$(date -u +%FT%TZ)] done ($WHAT)"
