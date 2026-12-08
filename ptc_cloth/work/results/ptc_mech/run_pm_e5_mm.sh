#!/usr/bin/env bash
# PT-C mechanism, row E5, version 2: B's command with history 4, the training tokens in a float16 file on disk (pm_e5_mm.py; Lab 2026-12-08; design
# results/lab/design/20261208_ptc_mechanism/design.md 3.2, 6.1, 7 V-hist, 15; Coder). Version 1 (run_pm_e5.sh, passed, not changed) stopped with a CUDA OOM:
# B's command keeps 17.3 GB of tokens on the GPU. The recipe (batch, precision, windows, seed, batch order) is not changed.
# Run by Hardware in tmux on GPU 1 (an RTX 3090, design 6.1; another card stops the script):
#   tmux new -d -s pm-e5mm 'CUDA_VISIBLE_DEVICES=1 bash $DINO_WORK/results/ptc_mech/run_pm_e5_mm.sh 2>&1 | tee -a $DINO_WORK/runs/ptc_mech/e5_mm/train.log'
# Disk: the token file is 34.1 GiB (3,800 episodes x 64 frames x 196 x 384 float16) under runs/ptc_mech/e5_mm/tokens; the script needs 40 GiB free unless the
# file is complete already. RAM: the file is read through the page cache (nothing pinned); the validation tokens take 3.6 GB.
# Steps (each skipped when its output exists):
#   0 sha256 of the code (SHA256SUMS_pm_e5_mm, SHA256SUMS_pm_train1, cloth_mid2's SHA256SUMS_m2_train); the card; the free disk
#   1 pm_e5.py (version 1, passed) slim -> slim_h4.json (V-hist part 1), cmd -> cmd.json (V-hist part 2), windows -> windows.json (V-hist part 4), params
#   2 the command with --list_only -> list_only_split.json; pm_e5.py vlist -> v_list.json (V-hist part 3)
#   3 pm_e5_mm.py train: tokens to the disk file (or reused), V-mm (tokens/v_mm.json; a failure stops: V_MM_FAILED), predictor_multi.py's bench (200 steps,
#     the line {"bench_steps": ...} in train.log) and 61,875 steps; weights out/train_cloth_sim_h1f5_mid4h4_s0_ep{5,10,14,15}.pt
# Markers in runs/ptc_mech/e5_mm/: E5_DONE, E5_FAILED (with the step).
set -u
W=${DINO_WORK:?DINO_WORK not set}
HERE=$W/results/ptc_mech
B=$W/runs/ptc_mech/e5_mm
PY=${PM_PY:-python}
CARD=${PM_E5_CARD:-NVIDIA GeForce RTX 3090}
mkdir -p "$B"
fail() { echo "[$(date -u +%FT%TZ)] FAILED: $1"; echo "$1" > "$B/E5_FAILED"; exit 1; }
log() { echo "[$(date -u +%FT%TZ)] [E5 v2] $*"; }
[ -e "$B/E5_DONE" ] && { log "done already"; exit 0; }
cd "$W/thread0-clothsize" || fail "no thread0-clothsize"
# shellcheck disable=SC1091
source repro/env.sh >/dev/null 2>&1 || fail "repro/env.sh"
export OMP_NUM_THREADS=8
(cd "$HERE" && sha256sum -c SHA256SUMS_pm_e5_mm SHA256SUMS_pm_train1 >/dev/null) || fail "0 sha256"
(cd "$W/results/cloth_mid2" && sha256sum -c SHA256SUMS_m2_train >/dev/null) || fail "0 sha256 of m2_checks.py"
gpu=$($PY -c "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')")
[ "$gpu" = "$CARD" ] || fail "0 the training card must be '$CARD' (design 6.1); card: $gpu"
log "card: $gpu (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-})"
complete=$($PY -c "import json, sys; print(int(bool(json.load(open(sys.argv[1])).get('complete'))))" "$B/tokens/tokens.json" 2>/dev/null || echo 0)
if [ "$complete" != 1 ]; then
  free=$(df -B1G --output=avail "$B" | tail -1 | tr -d ' ')
  [ "$free" -ge 40 ] || fail "0 $free GiB free under $B; the token file needs 34.1 GiB (40 asked)"
fi
ok() { $PY -c "import json, sys; sys.exit(0 if json.load(open(sys.argv[1]))['$2'] else 1)" "$1"; }
[ -e "$B/slim_h4.json" ] || { CUDA_VISIBLE_DEVICES= $PY -I "$HERE/pm_e5.py" slim --out "$B" || fail "1 V-hist part 1 (slim_h4.json)"; }
ok "$B/slim_h4.json" passed || fail "1 V-hist part 1 not passed"
[ -e "$B/cmd.json" ] || { CUDA_VISIBLE_DEVICES= $PY -I "$HERE/pm_e5.py" cmd --out "$B" || fail "1 V-hist part 2 (cmd.json)"; }
$PY -c "import json, sys; sys.exit(0 if json.load(open(sys.argv[1]))['V-hist part 2']['passed'] else 1)" "$B/cmd.json" || fail "1 V-hist part 2 not passed"
[ -e "$B/windows.json" ] || { CUDA_VISIBLE_DEVICES= $PY -I "$HERE/pm_e5.py" windows --out "$B/windows.json" || fail "1 V-hist part 4 (windows.json)"; }
[ -e "$B/params.json" ] || { CUDA_VISIBLE_DEVICES= $PY "$HERE/pm_e5.py" params --slim "$B/cloth_sim_slim_h4.pt" --out "$B/params.json" || fail "1 params"; }
mapfile -t ARGV < <($PY -c "import json, sys; print('\n'.join(json.load(open(sys.argv[1]))['argv']))" "$B/cmd.json") || fail "1 read cmd.json"
[ "${ARGV[0]}" = python ] || fail "1 the command does not start with python"
SPLITF=$B/out/train_cloth_sim_h1f5_mid4h4_split.json
if [ ! -e "$B/v_list.json" ]; then
  log "2 list only"
  mkdir -p "$B/out"
  CUDA_VISIBLE_DEVICES= $PY "${ARGV[@]:1}" --list_only || fail "2 --list_only"
  mv "$SPLITF" "$B/list_only_split.json" || fail "2 no list file"
  CUDA_VISIBLE_DEVICES= $PY -I "$HERE/pm_e5.py" vlist --split "$B/list_only_split.json" --out "$B/v_list.json" || fail "2 V-hist part 3 (v_list.json)"
fi
ok "$B/v_list.json" passed || fail "2 V-hist part 3 not passed"
[ -e "$B/tokens/V_MM_FAILED" ] && fail "3 V-mm failed before (tokens/v_mm.json); tell the Coder"
if [ ! -e "$B/out/train_cloth_sim_h1f5_mid4h4_s0_ep15.pt" ]; then
  [ -e "$B/out/train_cloth_sim_h1f5_mid4h4_s0.jsonl" ] && mv "$B/out/train_cloth_sim_h1f5_mid4h4_s0.jsonl" "$B/out/train_cloth_sim_h1f5_mid4h4_s0.jsonl.try_$(date -u +%Y%m%dT%H%M%SZ)"
  log "3 training: pm_e5_mm.py train (${ARGV[*]})"
  $PY "$HERE/pm_e5_mm.py" train --cmd "$B/cmd.json" --tokens "$B/tokens" || fail "3 training rc $?"
fi
cmp -s "$SPLITF" "$B/list_only_split.json" || fail "3 the training's split file differs from the --list_only one"
for e in 14 15; do [ -e "$B/out/train_cloth_sim_h1f5_mid4h4_s0_ep$e.pt" ] || fail "3 no epoch $e weights"; done
date -u +%FT%TZ > "$B/E5_DONE"
log "E5 done"
