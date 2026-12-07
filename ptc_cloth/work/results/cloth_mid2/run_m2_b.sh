#!/usr/bin/env bash
# cloth mid2, B-mid2 (DINO-WM on the mid2 list with B's trainer and command; design results/lab/design/20261207_cloth_mid4_followup/design.md 17.2, 17.3, 17.6,
# 1c9ccd2f; Lab 2026-12-07; Coder). thread0-clothsize/repro/colab/predictor_multi.py is run as B ran it (runs/lab/cloth_mid4_seeds03/train.log "seed 0 command")
# with the out folder, --extra_split a080_train,a125_train and --tag mid2 changed (m2_checks.py bcmd builds the command; nothing else is typed here).
# Run by Hardware in tmux on GPU 1 (an RTX 3090, design 17.6; another card stops the script; the command's --devices cuda:0 is the visible card):
#   tmux new -d -s m2-b 'CUDA_VISIBLE_DEVICES=1 bash $DINO_WORK/results/cloth_mid2/run_m2_b.sh 2>&1 | tee -a $DINO_WORK/runs/cloth_mid2/b_train/train.log'
# B's command keeps the training tokens on cuda:0 and in RAM (--token_devices cuda:0,cpu); B's chain waited for 26 GB of free RAM. The mid2 tokens are about half
# of mid4's (1,900 episodes); Hardware checks the free RAM before the start.
# Steps (each skipped when its output exists):
#   0 sha256 of the code (SHA256SUMS_m2_train); the card
#   1 m2_checks.py bcmd -> runs/cloth_mid2/b_train/cmd.json (V-cmd-B2 part 1: only the out folder, --extra_split, --tag differ; the trainer's sha256 and times)
#   2 the command with --list_only (no tokens) -> out/train_cloth_sim_h1f5_mid2_split.json; m2_checks.py blist -> v_cmd_b2.json (V-cmd-B2 part 2: the a080 and a125
#     lists equal the mid4 split file's); both parts must pass
#   3 the command (bench 200 steps, then 61,875 steps; weights out/train_cloth_sim_h1f5_mid2_s0_ep{5,10,14,15}.pt: ep14 = step 57,750, ep15 = 61,875, design 17.2)
# Markers in runs/cloth_mid2/b_train/: BTRAIN_DONE, BTRAIN_FAILED (with the step).
set -u
W=${DINO_WORK:?DINO_WORK not set}
HERE=$W/results/cloth_mid2
B=$W/runs/cloth_mid2/b_train
PY=${M2_PY:-python}
CARD=${M2_TRAIN_CARD:-NVIDIA GeForce RTX 3090}
mkdir -p "$B"
fail() { echo "[$(date -u +%FT%TZ)] FAILED: $1"; echo "$1" > "$B/BTRAIN_FAILED"; exit 1; }
log() { echo "[$(date -u +%FT%TZ)] [B-mid2] $*"; }
[ -e "$B/BTRAIN_DONE" ] && { log "done already"; exit 0; }
cd "$W/thread0-clothsize" || fail "no thread0-clothsize"
# shellcheck disable=SC1091
source repro/env.sh >/dev/null 2>&1 || fail "repro/env.sh"
export OMP_NUM_THREADS=8
(cd "$HERE" && sha256sum -c SHA256SUMS_m2_train >/dev/null) || fail "0 sha256"
gpu=$($PY -c "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')")
[ "$gpu" = "$CARD" ] || fail "0 the training card must be '$CARD' (design 17.6); card: $gpu"
log "card: $gpu (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-})"
[ -e "$B/cmd.json" ] || { CUDA_VISIBLE_DEVICES= $PY -I "$HERE/m2_checks.py" bcmd --out "$B" || fail "1 V-cmd-B2 part 1 (see cmd.json)"; }
mapfile -t ARGV < <($PY -c "import json, sys; print('\n'.join(json.load(open(sys.argv[1]))['argv']))" "$B/cmd.json") || fail "1 read cmd.json"
[ "${ARGV[0]}" = python ] || fail "1 the command does not start with python"
SPLITF=$B/out/train_cloth_sim_h1f5_mid2_split.json
if [ ! -e "$B/v_cmd_b2.json" ]; then
  log "2 list only"
  mkdir -p "$B/out"
  $PY "${ARGV[@]:1}" --list_only || fail "2 --list_only"
  CUDA_VISIBLE_DEVICES= $PY -I "$HERE/m2_checks.py" blist --split "$SPLITF" --out "$B/v_cmd_b2.json" || fail "2 V-cmd-B2 part 2 (see v_cmd_b2.json)"
  mv "$SPLITF" "$B/list_only_split.json"
fi
$PY -c "import json, sys; sys.exit(0 if json.load(open(sys.argv[1]))['passed'] else 1)" "$B/v_cmd_b2.json" || fail "2 V-cmd-B2 part 2 not passed"
if [ ! -e "$B/out/train_cloth_sim_h1f5_mid2_s0_ep15.pt" ]; then
  log "3 training: ${ARGV[*]}"
  $PY "${ARGV[@]:1}" || fail "3 training rc $?"
fi
cmp -s "$SPLITF" "$B/list_only_split.json" || fail "3 the training's split file differs from the --list_only one"
for e in 14 15; do [ -e "$B/out/train_cloth_sim_h1f5_mid2_s0_ep$e.pt" ] || fail "3 no epoch $e weights"; done
date -u +%FT%TZ > "$B/BTRAIN_DONE"
log "B-mid2 done"
