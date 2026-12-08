#!/usr/bin/env bash
# PT-C mechanism, row E3 seed S (PT-C without p, trained as C; design results/lab/design/20261208_ptc_mechanism/design.md 3.2, 5.2, 6.1, 7, 786b0fe2;
# Lab and Designer 2026-12-08; Coder). Uses the mid4 inputs of cloth mid4 stage 1 (runs/cloth_mid4/stage1/STAGE1_DONE) as C did.
# Run by Hardware in tmux on GPU 0 (an RTX 3090 Ti, C seed 0's card, design 6.1; another card stops the script):
#   tmux new -d -s pm-e3-s0 'CUDA_VISIBLE_DEVICES=0 bash $DINO_WORK/results/ptc_mech/run_pm_e3.sh 0 2>&1 | tee -a $DINO_WORK/runs/ptc_mech/e3_s0/train.log'
# Steps (each is skipped when its output exists, so the script can be started again):
#   0 sha256 of the code (SHA256SUMS_pm_train1, cloth_mid4's SHA256SUMS_m4_stage1, ptc_split's rs_models.py (SHA256SUMS), lc6_patch's SHA256SUMS_stage1 / stage0); the card
#   1 pm_e3.py info (parameter counts; the shared tensors of E3 and C equal for the seed) and vnop (V-nop) on the CPU   -> info.json, v_nop.json
#   2 bench, 500 steps of arm E3                                                                                          -> bench.json
#   3 training of E3 seed S -> train_runs/ptc_mech/E3_s<S>; as soon as config.json is written: pm_e3.py vone against train_runs/cloth_mid4/PTC_s<S>
#     (V-one-change -> v_one.json); a failed V-one-change stops the training. A non-finite loss (lc6p_train's NONFINITE) is not run again: design 5.2 counts a
#     diverged run as a failed gate -> status.json {"diverged": ["E3_s<S>"]}, E3_DIVERGED. A run stopped by the host (no NONFINITE) resumes from last.pt when
#     the script is started again.
# Markers in runs/ptc_mech/e3_s<S>/: E3_DONE, E3_DIVERGED, E3_FAILED (with the step).
set -u
SEED=${1:?seed (0, 1, ...)}
case "$SEED" in ''|*[!0-9]*) echo "seed must be a number" >&2; exit 1 ;; esac
W=${DINO_WORK:?DINO_WORK not set}
HERE=$W/results/ptc_mech
OUT=$W/runs/ptc_mech/e3_s$SEED
RUN=$W/train_runs/ptc_mech/E3_s$SEED
PY=${PM_PY:-python}
CARD=${PM_E3_CARD:-NVIDIA GeForce RTX 3090 Ti}
mkdir -p "$OUT"
fail() { echo "[$(date -u +%FT%TZ)] FAILED: $1"; echo "$1" > "$OUT/E3_FAILED"; exit 1; }
log() { echo "[$(date -u +%FT%TZ)] [E3 s$SEED] $*"; }
[ -e "$OUT/E3_DONE" ] && { log "done already"; exit 0; }
[ -e "$OUT/E3_DIVERGED" ] && { log "diverged (design 5.2: counts as a failed gate)"; exit 2; }
cd "$W/thread0-clothsize" || fail "no thread0-clothsize"
# shellcheck disable=SC1091
source repro/env.sh >/dev/null 2>&1 || fail "repro/env.sh"
export OMP_NUM_THREADS=8

(cd "$HERE" && sha256sum -c SHA256SUMS_pm_train1 >/dev/null) || fail "0 sha256"
(cd "$W/results/cloth_mid4" && sha256sum -c SHA256SUMS_m4_stage1 >/dev/null) || fail "0 cloth_mid4 sha256"
(cd "$W/results/ptc_split" && grep ' rs_models.py$' SHA256SUMS | sha256sum -c - >/dev/null) || fail "0 rs_models.py sha256"
(cd "$W/results/lc6_patch" && sha256sum -c SHA256SUMS_stage1 SHA256SUMS_stage0 >/dev/null) || fail "0 lc6_patch sha256"
[ -e "$W/runs/cloth_mid4/stage1/STAGE1_DONE" ] || fail "0 the mid4 inputs (runs/cloth_mid4/stage1/STAGE1_DONE) are not there"
[ -e "$W/train_runs/cloth_mid4/PTC_s$SEED/config.json" ] || fail "0 no train_runs/cloth_mid4/PTC_s$SEED/config.json (V-one-change's reference)"
gpu=$($PY -c "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')")
[ "$gpu" = "$CARD" ] || fail "0 the training card must be '$CARD' (design 6.1); card: $gpu"
log "card: $gpu (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-})"
passed() { $PY -c "import json, sys; d = json.load(open(sys.argv[1])); sys.exit(0 if d.get('passed', d.get('shared_equal')) else 1)" "$1"; }

[ -e "$OUT/info.json" ] || { CUDA_VISIBLE_DEVICES= $PY -I "$HERE/pm_e3.py" info --seed "$SEED" --out "$OUT/info.json" || fail "1 info (shared tensors)"; }
[ -e "$OUT/v_nop.json" ] || { CUDA_VISIBLE_DEVICES= $PY -I "$HERE/pm_e3.py" vnop --out "$OUT/v_nop.json" || fail "1 V-nop"; }
passed "$OUT/info.json" || fail "1 the shared tensors of E3 and C differ"
passed "$OUT/v_nop.json" || fail "1 V-nop not passed"
if [ ! -e "$OUT/bench.json" ]; then
  log "2 bench (arm E3)"
  $PY -I "$HERE/pm_e3.py" bench --batch 8 --clip 13 --steps 500 --out "$OUT/bench.json" || fail "2 bench"
fi

if [ ! -e "$RUN/TRAIN_DONE" ]; then
  log "3 training"
  R=""; [ -e "$RUN/last.pt" ] && R=--resume
  $PY -I "$HERE/pm_e3.py" train --seed "$SEED" $R &
  pid=$!
  if [ ! -e "$OUT/v_one.json" ]; then
    until [ -e "$RUN/config.json" ] || ! kill -0 $pid 2>/dev/null; do sleep 5; done
    if [ -e "$RUN/config.json" ]; then
      CUDA_VISIBLE_DEVICES= $PY -I "$HERE/pm_e3.py" vone --run "$RUN" --out "$OUT/v_one.json"; vs=$?
      if [ $vs -ne 0 ]; then kill $pid 2>/dev/null; wait $pid; fail "3 V-one-change (rc $vs, see $OUT/v_one.json)"; fi
    fi
  fi
  wait $pid; rc=$?
  if [ $rc -ne 0 ] && [ -e "$RUN/NONFINITE" ]; then
    echo "{\"diverged\": [\"E3_s$SEED\"], \"rule\": \"a non-finite loss counts as a failed gate (design 5.2)\"}" > "$OUT/status.json"
    log "diverged"; date -u +%FT%TZ > "$OUT/E3_DIVERGED"; exit 2
  fi
  [ $rc -eq 0 ] || fail "3 training rc $rc"
fi
[ -e "$OUT/v_one.json" ] || { CUDA_VISIBLE_DEVICES= $PY -I "$HERE/pm_e3.py" vone --run "$RUN" --out "$OUT/v_one.json" || fail "3 V-one-change"; }
date -u +%FT%TZ > "$OUT/E3_DONE"
log "E3 seed $SEED done"
