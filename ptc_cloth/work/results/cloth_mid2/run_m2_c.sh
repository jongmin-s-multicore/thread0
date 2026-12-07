#!/usr/bin/env bash
# cloth mid2, C-mid2 (PT-C on the mid2 list; design results/lab/design/20261207_cloth_mid4_followup/design.md 17.1-17.3, 17.6, 1c9ccd2f; Lab 2026-12-07; Coder).
# The passed m4_train_v2.py (SHA256SUMS_m4_c_seed 62f90ab6) and m4_train.py are run unchanged; only the environment that holds the list changes:
#   M4_DATA=data_ssd/cloth_mid2 (cache = the mid2 index with links to the mid4 token file, token_stats.npz of the mid2 rows), M4_ACTIONS=.../mid2_actions.h5,
#   M4_TRAIN_ROOT=train_runs/cloth_mid2 (the run is train_runs/cloth_mid2/PTC_s0, seed 0).
# Run by Hardware in tmux on GPU 1 (an RTX 3090, design 17.6; another card stops the script):
#   tmux new -d -s m2-c 'CUDA_VISIBLE_DEVICES=1 bash $DINO_WORK/results/cloth_mid2/run_m2_c.sh 2>&1 | tee -a $DINO_WORK/runs/cloth_mid2/stage1/train.log'
# Steps (each skipped when its output exists):
#   0 sha256 of the code (SHA256SUMS_m2_train, SHA256SUMS_m4_c_seed, SHA256SUMS_m4_stage1, lc6_patch stage0 / stage1); the card
#   1 m2_prep.py all (CPU): mid2 list, actions, cache index and links, statistics, V-list-2      -> data_ssd/cloth_mid2/
#   2 bench, 500 steps of PT arm C (m4_train_v2.py bench)                                           -> runs/cloth_mid2/stage1/bench.json
#   3 training (m4_train_v2.py train --seed 0)                                                      -> train_runs/cloth_mid2/PTC_s0
#     as soon as its config.json is written: V-seed-C2 against train_runs/cloth_mid4/PTC_s0 (m2_checks.py vseed2 -> runs/cloth_mid2/stage1/v_seed_c2.json); a failed
#     check stops the training. A non-finite loss: the folder moves to PTC_s0_try1 and the run starts once more; a second one: runs/cloth_mid2/stage1/status.json
#     {"diverged": ["PTC_s0"]}, STAGE1_DIVERGED (design 8).
# Markers in runs/cloth_mid2/stage1/: STAGE1_DONE, STAGE1_DIVERGED, STAGE1_FAILED (with the step).
set -u
W=${DINO_WORK:?DINO_WORK not set}
HERE=$W/results/cloth_mid2
M4=$W/results/cloth_mid4
OUT=$W/runs/cloth_mid2/stage1
export M4_DATA=$W/data_ssd/cloth_mid2 M4_ACTIONS=$W/data_ssd/cloth_mid2/mid2_actions.h5 M4_TRAIN_ROOT=$W/train_runs/cloth_mid2
RUN=$M4_TRAIN_ROOT/PTC_s0
PY=${M2_PY:-python}
CARD=${M2_TRAIN_CARD:-NVIDIA GeForce RTX 3090}
mkdir -p "$OUT"
fail() { echo "[$(date -u +%FT%TZ)] FAILED: $1"; echo "$1" > "$OUT/STAGE1_FAILED"; exit 1; }
log() { echo "[$(date -u +%FT%TZ)] [C-mid2] $*"; }
[ -e "$OUT/STAGE1_DONE" ] && { log "done already"; exit 0; }
cd "$W/thread0-clothsize" || fail "no thread0-clothsize"
# shellcheck disable=SC1091
source repro/env.sh >/dev/null 2>&1 || fail "repro/env.sh"
export OMP_NUM_THREADS=8
log "0 code check"
(cd "$HERE" && sha256sum -c SHA256SUMS_m2_train >/dev/null) || fail "0 sha256 (cloth_mid2)"
(cd "$M4" && sha256sum -c SHA256SUMS_m4_c_seed SHA256SUMS_m4_stage1 >/dev/null) || fail "0 sha256 (cloth_mid4)"
(cd "$W/results/lc6_patch" && sha256sum -c SHA256SUMS_stage1 SHA256SUMS_stage0 >/dev/null) || fail "0 lc6_patch sha256"
[ -e "$W/train_runs/cloth_mid4/PTC_s0/config.json" ] || fail "0 no train_runs/cloth_mid4/PTC_s0/config.json (V-seed-C2's reference)"
gpu=$($PY -c "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')")
[ "$gpu" = "$CARD" ] || fail "0 the training card must be '$CARD' (design 17.6); card: $gpu"
log "card: $gpu (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-})"

log "1 prep"
CUDA_VISIBLE_DEVICES= $PY -I "$HERE/m2_prep.py" all || fail "1 prep (see data_ssd/cloth_mid2)"
if [ ! -e "$OUT/bench.json" ]; then
  log "2 bench (PT arm C)"
  $PY -I "$M4/m4_train_v2.py" bench --kind PT --arm C --batch 8 --clip 13 --steps 500 --out "$OUT/bench.json" || fail "2 bench"
fi

train() {
  $PY -I "$M4/m4_train_v2.py" train --seed 0 $1 &
  local pid=$! vs=0
  if [ ! -e "$OUT/v_seed_c2.json" ]; then
    until [ -e "$RUN/config.json" ] || ! kill -0 $pid 2>/dev/null; do sleep 5; done
    if [ -e "$RUN/config.json" ]; then
      CUDA_VISIBLE_DEVICES= $PY -I "$HERE/m2_checks.py" vseed2 --run "$RUN" --out "$OUT/v_seed_c2.json"; vs=$?
      if [ $vs -ne 0 ]; then kill $pid 2>/dev/null; wait $pid; fail "3 V-seed-C2 (rc $vs, see $OUT/v_seed_c2.json)"; fi
    fi
  fi
  wait $pid
}
if [ ! -e "$RUN/TRAIN_DONE" ]; then
  log "3 training"
  if [ -e "$RUN/last.pt" ]; then train --resume; else train ""; fi
  rc=$?
  if [ $rc -ne 0 ] && [ -e "$RUN/NONFINITE" ] && [ ! -e "${RUN}_try1" ]; then
    log "non-finite loss: the run starts once more (the first try is kept in ${RUN}_try1)"
    mv "$RUN" "${RUN}_try1"
    mv "$OUT/v_seed_c2.json" "$OUT/v_seed_c2_try1.json" 2>/dev/null
    train ""
    rc=$?
  fi
  if [ $rc -ne 0 ] && [ -e "$RUN/NONFINITE" ] && [ -e "${RUN}_try1" ]; then
    echo '{"diverged": ["PTC_s0"], "rule": "two non-finite runs (design 8)"}' > "$OUT/status.json"
    log "diverged twice"; date -u +%FT%TZ > "$OUT/STAGE1_DIVERGED"; exit 2
  fi
  [ $rc -eq 0 ] || fail "3 training rc $rc"
fi
[ -e "$OUT/v_seed_c2.json" ] || { CUDA_VISIBLE_DEVICES= $PY -I "$HERE/m2_checks.py" vseed2 --run "$RUN" --out "$OUT/v_seed_c2.json" || fail "3 V-seed-C2"; }
date -u +%FT%TZ > "$OUT/STAGE1_DONE"
log "C-mid2 done"
