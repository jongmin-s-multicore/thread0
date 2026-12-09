#!/usr/bin/env bash
# PT-C mechanism, candidate P v4 = run_pm_p_v2.sh with V-rerun through pm_p_v4.py (R-TF seed 2's stored evaluation in eval_s2_rtx3090, recipe split 16.1);
# design 29, 51, 52; pm_p_roll.py, pm_p.py, pm_p_v2.py passed and unchanged;
# Coder 2026-12-08). CPU only. Run by Hardware in tmux, alone (no other CPU job):
#   tmux new -d -s pm-p 'bash $DINO_WORK/results/ptc_mech/run_pm_p_v4.sh 2>&1 | tee -a $DINO_WORK/runs/ptc_mech/p/run.log'
# Each job runs alone in a systemd scope with MemoryMax (default 8G) and no swap; a job whose output exists is skipped, so a rerun goes on from there.
# Order: V-accel; V-oracle (B_s1, M_s0, C_s0, two episodes; a failure stops before any rollout); the rollouts of the nine mid4 rows and the eight nine-size
# rows (tokens, p, px); V-rerun of design 52 -> v_rerun_v2.json (a row that fails its conditions 2 or 3 is not read: M1-M3 write it as "읽지 못함 (check:
# V-rerun)" and go on; condition 1 alone is written); probe mid4, probe nine (V-probe is recorded, not a stop); M1; M2; M3's oracle rollouts of the
# readable rows among B_s1..3, M_s0..2, C_s0..2 with probe_mid4_w.npy; M3. Markers in runs/ptc_mech/p/: P_DONE, P_FAILED (with the job).
# Environment: PM_P_THREADS (default 8), PM_P_WORKERS (decoder counting processes, default 4), PM_P_MEM (default 8G), PM_PY.
set -u
W=${DINO_WORK:?DINO_WORK not set}
HERE=$W/results/ptc_mech
O=$W/runs/ptc_mech/p
PY=${PM_PY:-$W/envs/dino_wm/bin/python}
TH=${PM_P_THREADS:-8}
WK=${PM_P_WORKERS:-4}
MEM=${PM_P_MEM:-8G}
mkdir -p "$O"
fail() { echo "[$(date -u +%FT%TZ)] FAILED: $1"; echo "$1" > "$O/P_FAILED"; exit 1; }
cd "$W/thread0-clothsize" || fail "no thread0-clothsize"
# shellcheck disable=SC1091
source repro/env.sh >/dev/null 2>&1 || fail "repro/env.sh"
(cd "$HERE" && sha256sum -c SHA256SUMS_pm_p SHA256SUMS_pm_p_v2 SHA256SUMS_pm_p_v4 SHA256SUMS_pm_cpu >/dev/null) || fail "sha256 of the code (SHA256SUMS_pm_p, _v2, _v4, SHA256SUMS_pm_cpu)"
(cd "$W/results/cloth_mid4" && sha256sum -c SHA256SUMS_m4_stage1 SHA256SUMS_m4_m_v2 SHA256SUMS_m4_m SHA256SUMS_m4_stage2 >/dev/null) || fail "cloth_mid4 sha256"
(cd "$W/results/lc6_patch" && sha256sum -c SHA256SUMS_stage0 SHA256SUMS_stage1 SHA256SUMS_stage3_v3 >/dev/null) || fail "lc6_patch sha256"
(cd "$W/results/ptc_split" && sha256sum -c SHA256SUMS >/dev/null) || fail "ptc_split sha256"
run() {  # run <done-file> <script> <args...>
  local f=$1 s=$2; shift 2
  [ -e "$f" ] && { echo "skip $s $* (done)"; return 0; }
  echo "[$(date -u +%FT%TZ)] $s $*"
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=$TH systemd-run --user --scope -q -p MemoryMax=$MEM -p MemorySwapMax=0 \
    env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=$TH DINO_WORK="$W" $PY -I "$HERE/$s" "$@" || fail "$s $*"
}
run "$O/v_accel.json" pm_p.py vaccel
run "$O/v_oracle.json" pm_p_roll.py voracle --threads "$TH"
for r in B_s1 B_s2 B_s3 M_s0 M_s1 M_s2 C_s0 C_s1 C_s2; do run "$O/roll_$r.json" pm_p_roll.py roll --cond mid4 --row "$r" --threads "$TH" --workers "$WK"; done
for r in all9lr_s1 all9lr_s2 PTC9_s0 PTC9_s1 RTF_s0 RTF_s1 RTF_s2 RTFq_s1; do run "$O/roll_$r.json" pm_p_roll.py roll --cond nine --row "$r" --threads "$TH" --workers "$WK"; done
run "$O/v_rerun_v2.json" pm_p_v4.py vrerun2
for c in mid4 nine; do run "$O/probe_$c.json" pm_p.py probe --cond "$c"; done
run "$O/m1.json" pm_p_v2.py m1
run "$O/m2.json" pm_p_v2.py m2
OR=$(CUDA_VISIBLE_DEVICES= DINO_WORK="$W" $PY -I "$HERE/pm_p_v2.py" oracles) || fail "the readable rows"
for r in $OR; do run "$O/m3/$r.json" pm_p_roll.py oracle --row "$r" --w "$O/probe_mid4_w.npy" --threads "$TH" --workers "$WK"; done
run "$O/m3.json" pm_p_v2.py m3
date -u +%FT%TZ > "$O/P_DONE"; echo "[$(date -u +%FT%TZ)] P done"
