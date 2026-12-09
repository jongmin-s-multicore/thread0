#!/usr/bin/env bash
# PushT planning, PT-C against DINO-WM: Stage 0 checks and the two trainings (design results/lab/design/20261206_pusht_planning_ptc/design.md, 3, 4, 7, 8, 15;
# Coder 2026-12-06). Run by Hardware in tmux on one card; both rows are trained on that card one after the other (design 7: the two rows on the same card):
#   tmux new -d -s pp-train 'CUDA_VISIBLE_DEVICES=1 bash $DINO_WORK/results/pusht_planning_ptc/run_pp_train.sh 2>&1 | tee -a $DINO_WORK/runs/pusht_planning_ptc/train.log'
# Steps (each is skipped when its output exists, so the script can be started again; a stopped training continues from its last.pt):
#   0 sha256 of the code (SHA256SUMS_pp_train)
#   1 pp_stats.py (CPU)                        -> data_ssd/pusht_planning_ptc/stats.npz
#   2 V-cache, V-deq-loss (pp_check_train.py)  -> runs/pusht_planning_ptc/stage0/v_cache.json, v_deq_loss.json; stops if one fails
#   3 bench of both rows, 500 steps            -> runs/pusht_planning_ptc/stage0/bench_deq.json, bench_ptc.json (AGENTS.md 3.4 speeds, peak memory)
#   4 D-eq training (49,701 steps)             -> train_runs/pusht_planning_ptc/DEQ_s0; a non-finite loss stops the script (STAGE1_FAILED)
#   5 PT-C training (61,170 steps)             -> train_runs/pusht_planning_ptc/PTC_s0; refused on another card kind than D-eq's; a non-finite loss: the folder
#     moves to PTC_s0_try1 and the run starts once more; a second one: runs/pusht_planning_ptc/stage1/status.json {"diverged": ["PTC_s0"]} (design 4)
# Markers in runs/pusht_planning_ptc/stage1/: TRAIN_DONE_DEQ, TRAIN_DONE_PTC, STAGE1_DONE, PTC_DIVERGED, STAGE1_FAILED (with the step).
set -u
W=${DINO_WORK:?DINO_WORK not set}
HERE=$W/results/pusht_planning_ptc
S0=$W/runs/pusht_planning_ptc/stage0
S1=$W/runs/pusht_planning_ptc/stage1
TR=$W/train_runs/pusht_planning_ptc
PY=$W/envs/dino_wm/bin/python
mkdir -p "$S0" "$S1"
log() { echo "[$(date -u +%FT%TZ)] $*"; }
fail() { log "FAILED: $1"; echo "$1" > "$S1/STAGE1_FAILED"; exit 1; }
[ -e "$S1/STAGE1_DONE" ] && { log "done already"; exit 0; }
cd "$W/thread0-pusht-lh" || fail "no thread0-pusht-lh"
source repro/env.sh >/dev/null 2>&1 || fail "repro/env.sh"
unset DINO_WM_SDPA
export OMP_NUM_THREADS=8
log "0 code check"
(cd "$HERE" && sha256sum -c SHA256SUMS_pp_train) || fail "0 sha256"
gpu=$($PY -c "import torch; print(torch.cuda.get_device_name(0))") || fail "0 no GPU"
log "card: $gpu (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-})"

[ -e "$W/data_ssd/pusht_planning_ptc/stats.npz" ] || { log "1 stats"; CUDA_VISIBLE_DEVICES= $PY -I "$HERE/pp_stats.py" || fail "1 stats"; }
[ -e "$S0/v_cache.json" ] || { log "2 V-cache"; $PY -I "$HERE/pp_check_train.py" vcache --out "$S0/v_cache.json" || fail "2 V-cache"; }
[ -e "$S0/v_deq_loss.json" ] || { log "2 V-deq-loss"; $PY -I "$HERE/pp_check_train.py" deqloss --out "$S0/v_deq_loss.json" || fail "2 V-deq-loss"; }
for f in v_cache v_deq_loss; do
  $PY -c "import json,sys; sys.exit(0 if json.load(open('$S0/$f.json'))['passed'] else 1)" || fail "2 $f did not pass"
done
for row in deq ptc; do
  [ -e "$S0/bench_$row.json" ] || { log "3 bench $row"; $PY -I "$HERE/pp_train.py" bench --row $row --steps 500 --out "$S0/bench_$row.json" || fail "3 bench $row"; }
done

train() {  # row out [--resume]
  $PY -I "$HERE/pp_train.py" train --row "$1" --out "$2" $3
}
resume_flag() { [ -e "$1/last.pt" ] && echo --resume || echo ""; }

if [ ! -e "$TR/DEQ_s0/TRAIN_DONE" ]; then
  log "4 D-eq training"
  train deq "$TR/DEQ_s0" "$(resume_flag "$TR/DEQ_s0")" || fail "4 D-eq training (see $TR/DEQ_s0)"
fi
date -u +%FT%TZ > "$S1/TRAIN_DONE_DEQ"

if [ ! -e "$TR/PTC_s0/TRAIN_DONE" ]; then
  want=$($PY -c "import json; print(json.load(open('$TR/DEQ_s0/config.json'))['device'].get('gpu'))")
  [ "$want" = "$gpu" ] || fail "5 PT-C must be trained on the card kind of D-eq ($want), not $gpu"
  log "5 PT-C training"
  train ptc "$TR/PTC_s0" "$(resume_flag "$TR/PTC_s0")"
  rc=$?
  if [ $rc -ne 0 ] && [ -e "$TR/PTC_s0/NONFINITE" ] && [ ! -e "$TR/PTC_s0_try1" ]; then
    log "non-finite loss: PT-C starts once more (first try kept in PTC_s0_try1)"
    mv "$TR/PTC_s0" "$TR/PTC_s0_try1"
    train ptc "$TR/PTC_s0" ""
    rc=$?
  fi
  if [ $rc -ne 0 ] && [ -e "$TR/PTC_s0/NONFINITE" ] && [ -e "$TR/PTC_s0_try1" ]; then
    echo '{"diverged": ["PTC_s0"], "rule": "two non-finite runs (design 4)"}' > "$S1/status.json"
    date -u +%FT%TZ > "$S1/PTC_DIVERGED"; log "PT-C diverged twice"; exit 2
  fi
  [ $rc -eq 0 ] || fail "5 PT-C training rc $rc"
fi
date -u +%FT%TZ > "$S1/TRAIN_DONE_PTC"
date -u +%FT%TZ > "$S1/STAGE1_DONE"
log "stage 1 done"
