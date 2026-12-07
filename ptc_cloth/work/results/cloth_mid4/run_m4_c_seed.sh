#!/usr/bin/env bash
# cloth mid4 follow-up, Part 1: training of PT-C mid4 seed S (design results/lab/design/20261207_cloth_mid4_followup/design.md, 3, 7, 8; Lab 2026-12-07;
# Coder). The passed run_m4_stage1.sh (SHA256SUMS_m4_stage1 bf51f619) is not changed: its inputs (actions, cache, stats, V-cache) are made already
# (runs/cloth_mid4/stage1/STAGE1_DONE) and are used as they are; this script runs only its steps 5 and 6 for another seed, with the outputs named _s<S>.
# Run by Hardware in tmux, the card per design 7.3 (C seed 1 on GPU 1, C seed 2 on GPU 0):
#   tmux new -d -s m4-c-s1 'CUDA_VISIBLE_DEVICES=1 bash $DINO_WORK/results/cloth_mid4/run_m4_c_seed.sh 1 2>&1 | tee -a $DINO_WORK/runs/cloth_mid4/stage1_s1/train.log'
# Steps (each is skipped when its output exists, so the script can be started again):
#   0 sha256 of the code (SHA256SUMS_m4_c_seed, SHA256SUMS_m4_stage1, lc6_patch's SHA256SUMS_stage0 / stage1); the inputs of stage 1 are there
#   1 bench, 500 steps of PT arm C (the training's arm; m4_train_v2.py bench)  -> runs/cloth_mid4/stage1_s<S>/bench.json
#   2 training of PT-C seed S                                                  -> train_runs/cloth_mid4/PTC_s<S>
#     as soon as its config.json is written: V-seed against PTC_s0 (m4_train_v2.py vseed -> runs/cloth_mid4/stage1_s<S>/v_seed.json); a failed V-seed stops
#     the training (STAGE1_FAILED). A non-finite loss: the folder moves to PTC_s<S>_try1 and the run starts once more; a second non-finite loss:
#     runs/cloth_mid4/stage1_s<S>/status.json {"diverged": ["PTC_s<S>"]} (design 8: "학습 발산").
# Seed 0 is the passed run and is refused here; its check (design 8: config and the first 200 steps' loss equal on the same card) is m4_train_v2.py check200.
# Markers in runs/cloth_mid4/stage1_s<S>/: STAGE1_DONE, STAGE1_DIVERGED, STAGE1_FAILED (with the step).
set -u
SEED=${1:?seed (1, 2, ...)}
case "$SEED" in ''|*[!0-9]*) echo "seed must be a number" >&2; exit 1 ;; esac
[ "$SEED" -eq 0 ] && { echo "seed 0 is the passed run (train_runs/cloth_mid4/PTC_s0); its check is m4_train_v2.py check200" >&2; exit 1; }
W=${DINO_WORK:?DINO_WORK not set}
HERE=$W/results/cloth_mid4
OUT=$W/runs/cloth_mid4/stage1_s$SEED
RUN=$W/train_runs/cloth_mid4/PTC_s$SEED
PY=${M4_PY:-python}
mkdir -p "$OUT"
fail() { echo "[$(date -u +%FT%TZ)] FAILED: $1"; echo "$1" > "$OUT/STAGE1_FAILED"; exit 1; }
log() { echo "[$(date -u +%FT%TZ)] [s$SEED] $*"; }
[ -e "$OUT/STAGE1_DONE" ] && { log "done already"; exit 0; }
cd "$W/thread0-clothsize" || fail "no thread0-clothsize"
# shellcheck disable=SC1091
source repro/env.sh >/dev/null 2>&1 || fail "repro/env.sh"
export OMP_NUM_THREADS=8

log "0 code check"
(cd "$HERE" && sha256sum -c SHA256SUMS_m4_c_seed SHA256SUMS_m4_stage1 >/dev/null) || fail "0 sha256"
(cd "$W/results/lc6_patch" && sha256sum -c SHA256SUMS_stage1 SHA256SUMS_stage0 >/dev/null) || fail "0 lc6_patch sha256"
[ -e "$W/runs/cloth_mid4/stage1/STAGE1_DONE" ] || fail "0 the inputs of stage 1 (runs/cloth_mid4/stage1/STAGE1_DONE) are not there"
[ -e "$W/train_runs/cloth_mid4/PTC_s0/config.json" ] || fail "0 no PTC_s0/config.json (V-seed's reference)"
gpu=$($PY -c "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')")
log "card: $gpu (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-})"

if [ ! -e "$OUT/bench.json" ]; then
  log "1 bench (PT arm C)"
  $PY -I "$HERE/m4_train_v2.py" bench --kind PT --arm C --batch 8 --clip 13 --steps 500 --out "$OUT/bench.json" || fail "1 bench"
fi

train() {  # $1 = --resume or empty; V-seed as soon as config.json is there
  $PY -I "$HERE/m4_train_v2.py" train --seed "$SEED" $1 &
  local pid=$! vs=0
  if [ ! -e "$OUT/v_seed.json" ]; then
    until [ -e "$RUN/config.json" ] || ! kill -0 $pid 2>/dev/null; do sleep 5; done
    if [ -e "$RUN/config.json" ]; then
      CUDA_VISIBLE_DEVICES= $PY -I "$HERE/m4_train_v2.py" vseed --run "$RUN" --out "$OUT/v_seed.json"; vs=$?
      if [ $vs -ne 0 ]; then kill $pid 2>/dev/null; wait $pid; fail "2 V-seed (rc $vs, see $OUT/v_seed.json)"; fi
    fi
  fi
  wait $pid
}
if [ ! -e "$RUN/TRAIN_DONE" ]; then
  log "2 training"
  if [ -e "$RUN/last.pt" ]; then train --resume; else train ""; fi
  rc=$?
  if [ $rc -ne 0 ] && [ -e "$RUN/NONFINITE" ] && [ ! -e "${RUN}_try1" ]; then
    log "non-finite loss: the run starts once more (the first try is kept in ${RUN}_try1)"
    mv "$RUN" "${RUN}_try1"
    mv "$OUT/v_seed.json" "$OUT/v_seed_try1.json" 2>/dev/null
    train ""
    rc=$?
  fi
  if [ $rc -ne 0 ] && [ -e "$RUN/NONFINITE" ] && [ -e "${RUN}_try1" ]; then
    echo "{\"diverged\": [\"PTC_s$SEED\"], \"rule\": \"two non-finite runs (design 8, mid4 design 4)\"}" > "$OUT/status.json"
    log "diverged twice"; date -u +%FT%TZ > "$OUT/STAGE1_DIVERGED"; exit 2
  fi
  [ $rc -eq 0 ] || fail "2 training rc $rc"
fi
[ -e "$OUT/v_seed.json" ] || { CUDA_VISIBLE_DEVICES= $PY -I "$HERE/m4_train_v2.py" vseed --run "$RUN" --out "$OUT/v_seed.json" || fail "2 V-seed"; }
date -u +%FT%TZ > "$OUT/STAGE1_DONE"
log "stage 1 of seed $SEED done"
