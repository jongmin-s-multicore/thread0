#!/usr/bin/env bash
# PushT planning, PT-C against D-eq: evaluation (design results/lab/design/20261206_pusht_planning_ptc/design.md, 5-9, 15, 16; Coder 2026-12-06).
# Run by Hardware in tmux, one stage per call, after the trainings (it waits for runs/pusht_planning_ptc/stage1/STAGE1_DONE or PTC_DIVERGED):
#   tmux new -d -s pp-prep 'CUDA_VISIBLE_DEVICES=1 bash $DINO_WORK/results/pusht_planning_ptc/run_pp_eval.sh prep 2>&1 | tee -a $DINO_WORK/runs/pusht_planning_ptc/eval_prep.log'
#   tmux new -d -s pp-A    'CUDA_VISIBLE_DEVICES=1 bash $DINO_WORK/results/pusht_planning_ptc/run_pp_eval.sh A 2>&1 | tee -a $DINO_WORK/runs/pusht_planning_ptc/eval_A.log'
#   (B, C and report the same way; design 7: the two rows of a cell run in one call, so on one card; cells may use different cards)
# Stages (each output is skipped when it exists):
#   prep    goal files A, B, C and A10 (the first 10 of A, for V-pub) (CPU); V-ptc on the trained PT-C; V-pub: plan.py (wrapped, re-seeded) and pp_plan.py --row pub
#           --exact on A10, compared (stops if not equal); open-loop errors (6.5)
#   A       cell A (d 25, horizon 5, MPC up to 10): D-eq, PT-C, then the history control (D-eq with one frame)
#   B       cell B (d 50, horizon 10, MPC up to 3): D-eq, PT-C (not run when PT-C diverged, design 7)
#   C       cell C (d 75, horizon 15, MPC up to 2): only when a row of cell B has >= 3 successes (design 7), else C_SKIPPED
#   report  pp_report.py (CPU), then pp_videos.py (CPU)
# Planning environment as the public runs: DINO_WM_ROLLOUT_CHUNK (150, .claude/env.local.sh), DINO_WM_SDPA=1, DINO_WM_SKIP_SOLVED=1 (pp_plan.py always skips
# solved episodes; plan.py needs the variable for V-pub).
# Markers in runs/pusht_planning_ptc/: PREP_DONE, CELL_<X>_DONE, C_SKIPPED, REPORT_DONE, EVAL_FAILED (with the stage).
set -u
STAGE=${1:?stage: prep, A, B, C or report}
W=${DINO_WORK:?DINO_WORK not set}
HERE=$W/results/pusht_planning_ptc
R=$W/runs/pusht_planning_ptc
TG=$R/targets
PL=$R/plan
TR=$W/train_runs/pusht_planning_ptc
PY=$W/envs/dino_wm/bin/python
mkdir -p "$TG" "$PL" "$R/checks" "$R/vpub" "$R/openloop"
log() { echo "[$(date -u +%FT%TZ)] [$STAGE] $*"; }
fail() { log "FAILED: $1"; echo "$STAGE: $1" > "$R/EVAL_FAILED"; exit 1; }
cd "$W/thread0-pusht-lh" || fail "no thread0-pusht-lh"
source repro/env.sh >/dev/null 2>&1 || fail "repro/env.sh"
export DINO_WM_SDPA=1 DINO_WM_SKIP_SOLVED=1 OMP_NUM_THREADS=8
(cd "$HERE" && sha256sum -c SHA256SUMS_pp_eval SHA256SUMS_pp_train >/dev/null) || fail "sha256"
until [ -e "$R/stage1/STAGE1_DONE" ] || [ -e "$R/stage1/PTC_DIVERGED" ]; do
  [ -e "$R/stage1/STAGE1_FAILED" ] && fail "the training failed"
  sleep 60
done
DIV=0; [ -e "$R/stage1/PTC_DIVERGED" ] && DIV=1
gpu=$($PY -c "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')")
log "card: $gpu (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}); PT-C diverged: $DIV"

plan() {  # cell row max_iter
  local out="$PL/$1_$2"
  [ -e "$out/plan.json" ] && return 0
  log "plan $1 $2"
  $PY -I "$HERE/pp_plan.py" --row "$2" --targets "$TG/targets_$1.pkl" --max_iter "$3" --out "$out" || fail "plan $1 $2"
}

case "$STAGE" in
  prep)
    for c in A B C; do
      [ -e "$TG/targets_$c.pkl" ] || { log "targets $c"; CUDA_VISIBLE_DEVICES= $PY -I "$HERE/pp_targets.py" --cell $c || fail "targets $c"; }
    done
    [ -e "$TG/targets_A10.pkl" ] || { CUDA_VISIBLE_DEVICES= $PY -I "$HERE/pp_targets.py" --cell A --n 10 --out "$TG/targets_A10.pkl" || fail "targets A10"; }
    if [ $DIV -eq 0 ] && [ ! -e "$R/checks/v_ptc.json" ]; then
      log "V-ptc"; $PY -I "$HERE/pp_check_eval.py" vptc --out "$R/checks/v_ptc.json" || fail "V-ptc"
    fi
    [ -e "$R/vpub/ref/vpub_ref.pkl" ] || { log "V-pub ref (plan.py)"; $PY -I "$HERE/pp_vpub.py" ref --targets "$TG/targets_A10.pkl" --out "$R/vpub/ref" || fail "V-pub ref"; }
    [ -e "$R/vpub/mine/plan.json" ] || { log "V-pub mine"; $PY -I "$HERE/pp_plan.py" --row pub --exact --targets "$TG/targets_A10.pkl" --max_iter 10 --out "$R/vpub/mine" || fail "V-pub mine"; }
    [ -e "$R/vpub/v_pub.json" ] || { CUDA_VISIBLE_DEVICES= $PY -I "$HERE/pp_vpub.py" compare --ref "$R/vpub/ref" --mine "$R/vpub/mine" --out "$R/vpub/v_pub.json" || fail "V-pub not equal"; }
    rows=deq,pub; [ $DIV -eq 0 ] && rows=deq,ptc,pub
    [ -e "$R/openloop/openloop.json" ] || { log "open-loop"; $PY -I "$HERE/pp_openloop.py" --rows $rows --out "$R/openloop/openloop.json" || fail "open-loop"; }
    date -u +%FT%TZ > "$R/PREP_DONE" ;;
  A)
    [ -e "$R/PREP_DONE" ] || fail "prep is not done"
    plan A deq 10
    [ $DIV -eq 0 ] && plan A ptc 10
    plan A deq1 10
    date -u +%FT%TZ > "$R/CELL_A_DONE" ;;
  B)
    [ -e "$R/PREP_DONE" ] || fail "prep is not done"
    [ $DIV -eq 1 ] && { log "PT-C diverged: cell B is not run (design 7)"; exit 0; }
    plan B deq 3
    plan B ptc 3
    date -u +%FT%TZ > "$R/CELL_B_DONE" ;;
  C)
    [ -e "$R/CELL_B_DONE" ] || fail "cell B is not done"
    ok=$($PY -c "import numpy as np; print(int(max(np.load('$PL/B_deq/plan.npz')['success'].sum(), np.load('$PL/B_ptc/plan.npz')['success'].sum()) >= 3))")
    if [ "$ok" != "1" ]; then log "no row of cell B has 3 successes: cell C is not run (design 7)"; date -u +%FT%TZ > "$R/C_SKIPPED"; exit 0; fi
    plan C deq 2
    plan C ptc 2
    date -u +%FT%TZ > "$R/CELL_C_DONE" ;;
  report)
    [ -e "$R/CELL_A_DONE" ] || fail "cell A is not done"
    [ -e "$R/report/pp_values.json" ] || { CUDA_VISIBLE_DEVICES= $PY -I "$HERE/pp_report.py" --out "$R/report" || fail "report"; }
    [ -e "$HERE/videos/videos.json" ] || { CUDA_VISIBLE_DEVICES= $PY -I "$HERE/pp_videos.py" --out "$HERE/videos" || fail "videos"; }
    date -u +%FT%TZ > "$R/REPORT_DONE" ;;
  *) fail "unknown stage $STAGE" ;;
esac
log "done"
