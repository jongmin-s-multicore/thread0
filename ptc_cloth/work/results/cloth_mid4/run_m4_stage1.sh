#!/usr/bin/env bash
# cloth mid4 PT-C, stage 1: the training inputs, the checks and the training (design results/lab/design/20261206_cloth_mid4_ptc/design.md, 4, 7, 11; Coder 2026-12-06).
# Run by Hardware in tmux, on the card picked for the whole cloth mid4 run (cache, training and both evaluations on one card kind, V-card). The cache and
# V-cache steps need an RTX 3090 Ti (the card kind of the LC6-patch cache whose 800 episodes are copied), so the run is meant for GPU 0:
#   tmux new -d -s m4-stage1 'CUDA_VISIBLE_DEVICES=0 bash $DINO_WORK/results/cloth_mid4/run_m4_stage1.sh 2>&1 | tee -a $DINO_WORK/runs/cloth_mid4/stage1/stage1.log'
# Steps (each is skipped when its output exists, so the script can be started again):
#   0 sha256 check of the code (SHA256SUMS_m4_stage1)
#   1 m4_prep.py actions (CPU)                 -> data_ssd/cloth_mid4/mid4_actions.h5/.json, V-list must pass
#   2 m4_prep.py cache (GPU, RTX 3090 Ti)      -> data_ssd/cloth_mid4/cache, V-list must pass
#   3 lc6p_stats.py stats on that cache (CPU)  -> data_ssd/cloth_mid4/token_stats.npz
#   4 m4_prep.py vcache (GPU, RTX 3090 Ti)     -> runs/cloth_mid4/stage1/v_cache.json; stops unless the re-encoded sample and every copied episode are bit equal
#   5 bench, 500 steps of PT-C                 -> runs/cloth_mid4/stage1/bench.json (AGENTS.md 3.4: real, one-batch, loader-only speeds; peak memory)
#   6 training of PT-C seed 0                  -> train_runs/cloth_mid4/PTC_s0; a non-finite loss: the folder moves to PTC_s0_try1 and the run starts once
#     more; a second non-finite loss: runs/cloth_mid4/stage1/status.json {"diverged": ["PTC_s0"]} (design 4: "학습 발산")
# Markers in runs/cloth_mid4/stage1/: STAGE1_DONE (trained), STAGE1_DIVERGED, STAGE1_FAILED (with the step).
set -u
W=${DINO_WORK:?DINO_WORK not set}
HERE=$W/results/cloth_mid4
OUT=$W/runs/cloth_mid4/stage1
DATA=$W/data_ssd/cloth_mid4
RUN=$W/train_runs/cloth_mid4/PTC_s0
mkdir -p "$OUT"
fail() { echo "[$(date -u +%FT%TZ)] FAILED: $1"; echo "$1" > "$OUT/STAGE1_FAILED"; exit 1; }
log() { echo "[$(date -u +%FT%TZ)] $*"; }
[ -e "$OUT/STAGE1_DONE" ] && { log "stage 1 is done"; exit 0; }
cd "$W/thread0-clothsize" || fail "no thread0-clothsize"
source repro/env.sh >/dev/null 2>&1 || fail "repro/env.sh"
export OMP_NUM_THREADS=8

log "0 code check"
(cd "$HERE" && sha256sum -c SHA256SUMS_m4_stage1) || fail "0 sha256"
(cd "$W/results/lc6_patch" && sha256sum -c SHA256SUMS_stage1 SHA256SUMS_stage0 >/dev/null) || fail "0 lc6_patch sha256"
gpu=$(python -c "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')")
log "card: $gpu (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-})"

if [ ! -e "$DATA/mid4_actions.h5" ]; then
  log "1 actions"
  python -I "$HERE/m4_prep.py" actions || fail "1 actions"
fi
if [ ! -e "$DATA/cache/CACHE_DONE" ]; then
  case "$gpu" in *"3090 Ti"*) ;; *) fail "2 the cache must be made on an RTX 3090 Ti (card: $gpu)";; esac
  log "2 cache"
  python -I "$HERE/m4_prep.py" cache --device cuda --workers 8 || fail "2 cache"
fi
if [ ! -e "$DATA/token_stats.npz" ]; then
  log "3 stats"
  LC6P_CACHE="$DATA/cache" CUDA_VISIBLE_DEVICES= python -I "$W/results/lc6_patch/lc6p_stats.py" stats --out "$DATA/token_stats.npz" || fail "3 stats"
fi
if [ ! -e "$OUT/v_cache.json" ]; then
  case "$gpu" in *"3090 Ti"*) ;; *) fail "4 V-cache must run on an RTX 3090 Ti (card: $gpu)";; esac
  log "4 V-cache"
  python -I "$HERE/m4_prep.py" vcache --device cuda --out "$OUT/v_cache.json" || fail "4 vcache"
fi
python - "$OUT/v_cache.json" <<'EOF' || fail "4 V-cache not bit equal (see v_cache.json)"
import json, sys
r = json.load(open(sys.argv[1]))
sys.exit(0 if r["bit_equal"] and r["copied_bit_equal"] else 1)
EOF
if [ ! -e "$OUT/bench.json" ]; then
  log "5 bench"
  python -I "$HERE/m4_train.py" bench --batch 8 --clip 13 --steps 500 --out "$OUT/bench.json" || fail "5 bench"
fi

train() {
  python -I "$HERE/m4_train.py" train --kind PT --arm C --seed 0 --batch 8 --clip 13 --out "$RUN" $1
}
if [ ! -e "$RUN/TRAIN_DONE" ]; then
  log "6 training"
  if [ -e "$RUN/last.pt" ]; then train --resume; else train ""; fi
  rc=$?
  if [ $rc -ne 0 ] && [ -e "$RUN/NONFINITE" ] && [ ! -e "${RUN}_try1" ]; then
    log "non-finite loss: the run starts once more (the first try is kept in ${RUN}_try1)"
    mv "$RUN" "${RUN}_try1"
    train ""
    rc=$?
  fi
  if [ $rc -ne 0 ] && [ -e "$RUN/NONFINITE" ] && [ -e "${RUN}_try1" ]; then
    echo '{"diverged": ["PTC_s0"], "rule": "two non-finite runs (design 4, LC6-patch 3.5)"}' > "$OUT/status.json"
    log "diverged twice"; date -u +%FT%TZ > "$OUT/STAGE1_DIVERGED"; exit 2
  fi
  [ $rc -eq 0 ] || fail "6 training rc $rc"
fi
date -u +%FT%TZ > "$OUT/STAGE1_DONE"
log "stage 1 done"
