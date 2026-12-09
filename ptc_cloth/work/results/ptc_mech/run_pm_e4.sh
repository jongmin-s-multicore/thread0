#!/usr/bin/env bash
# PT-C mechanism, row E4 (the October 3 x 3 local-conv predictor with B's trainer and command; design results/lab/design/20261208_ptc_mechanism/design.md 3.2,
# 6.1, 7 V-conv, 9e5a33c5; Lab and Designer 2026-12-08; Coder). predictor_multi.py (not changed) runs B's seed-0 command with a slim copy whose predictor target is
# pm_e4.conv_predictor (pm_e4.py slim / cmd build them; nothing is typed here).
# Run by Hardware in tmux on GPU 1 (an RTX 3090, design 6.1, E5's card; another card stops the script):
#   tmux new -d -s pm-e4 'CUDA_VISIBLE_DEVICES=1 bash $DINO_WORK/results/ptc_mech/run_pm_e4.sh 2>&1 | tee -a $DINO_WORK/runs/ptc_mech/e4_train/train.log'
# Tokens: PM_E4_TOKENS=disk (default: the disk file of pm_e5_mm.make_disk_encode_split under runs/ptc_mech/e4_train/tokens, 34.1 GiB, V-mm on every start; the
# E5 v1 OOM showed that B's placement leaves little room on 24 GB) or PM_E4_TOKENS=b (B's --token_devices cuda:0,cpu). Only the place differs, not the values.
# Steps (each skipped when its output exists):
#   0 sha256 of the code (SHA256SUMS_pm_e4, SHA256SUMS_pm_train1, SHA256SUMS_pm_e5_mm; cloth_mid2's SHA256SUMS_m2_train); the card; the free disk (disk tokens)
#   1 pm_e4.py slim -> slim_conv.json, cmd -> cmd.json (V-one-change of config and command), params -> params.json, vconv -> v_conv.json (V-conv)
#   2 the command with --list_only -> list_only_split.json; pm_e5.py vlist -> v_list.json (the training list equals B's mid4 list)
#   3 pm_e4.py train: predictor_multi's bench (200 steps) and 61,875 steps; weights out/train_cloth_sim_h1f5_mid4conv_s0_ep{5,10,14,15}.pt
# Markers in runs/ptc_mech/e4_train/: E4_DONE, E4_FAILED (with the step).
set -u
W=${DINO_WORK:?DINO_WORK not set}
HERE=$W/results/ptc_mech
B=$W/runs/ptc_mech/e4_train
PY=${PM_PY:-python}
CARD=${PM_E4_CARD:-NVIDIA GeForce RTX 3090}
TOK=${PM_E4_TOKENS:-disk}
mkdir -p "$B"
fail() { echo "[$(date -u +%FT%TZ)] FAILED: $1"; echo "$1" > "$B/E4_FAILED"; exit 1; }
log() { echo "[$(date -u +%FT%TZ)] [E4] $*"; }
[ -e "$B/E4_DONE" ] && { log "done already"; exit 0; }
case "$TOK" in disk|b) ;; *) fail "0 PM_E4_TOKENS must be disk or b" ;; esac
cd "$W/thread0-clothsize" || fail "no thread0-clothsize"
# shellcheck disable=SC1091
source repro/env.sh >/dev/null 2>&1 || fail "repro/env.sh"
export OMP_NUM_THREADS=8
(cd "$HERE" && sha256sum -c SHA256SUMS_pm_e4 SHA256SUMS_pm_train1 SHA256SUMS_pm_e5_mm >/dev/null) || fail "0 sha256"
(cd "$W/results/cloth_mid2" && sha256sum -c SHA256SUMS_m2_train >/dev/null) || fail "0 sha256 of m2_checks.py"
gpu=$($PY -c "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')")
[ "$gpu" = "$CARD" ] || fail "0 the training card must be '$CARD' (design 6.1); card: $gpu"
log "card: $gpu (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}); tokens: $TOK"
if [ "$TOK" = disk ]; then
  complete=$($PY -c "import json, sys; print(int(bool(json.load(open(sys.argv[1])).get('complete'))))" "$B/tokens/tokens.json" 2>/dev/null || echo 0)
  if [ "$complete" != 1 ]; then
    free=$(df -B1G --output=avail "$B" | tail -1 | tr -d ' ')
    [ "$free" -ge 40 ] || fail "0 $free GiB free under $B; the token file needs 34.1 GiB (40 asked)"
  fi
fi
ok() { $PY -c "import json, sys; d = json.load(open(sys.argv[1])); sys.exit(0 if d$2 else 1)" "$1"; }
[ -e "$B/slim_conv.json" ] || { CUDA_VISIBLE_DEVICES= $PY -I "$HERE/pm_e4.py" slim --out "$B" || fail "1 config check (slim_conv.json)"; }
ok "$B/slim_conv.json" "['passed']" || fail "1 config check not passed"
[ -e "$B/cmd.json" ] || { CUDA_VISIBLE_DEVICES= $PY -I "$HERE/pm_e4.py" cmd --out "$B" || fail "1 command check (cmd.json)"; }
ok "$B/cmd.json" "['V-one-change command']['passed']" || fail "1 command check not passed"
[ -e "$B/params.json" ] || { CUDA_VISIBLE_DEVICES= $PY "$HERE/pm_e4.py" params --slim "$B/cloth_sim_slim_conv.pt" --out "$B/params.json" || fail "1 params"; }
[ -e "$B/v_conv.json" ] || { CUDA_VISIBLE_DEVICES= $PY "$HERE/pm_e4.py" vconv --out "$B/v_conv.json" || fail "1 V-conv"; }
ok "$B/v_conv.json" "['passed']" || fail "1 V-conv not passed"
mapfile -t ARGV < <($PY -c "import json, sys; print('\n'.join(json.load(open(sys.argv[1]))['argv']))" "$B/cmd.json") || fail "1 read cmd.json"
[ "${ARGV[0]}" = python ] || fail "1 the command does not start with python"
SPLITF=$B/out/train_cloth_sim_h1f5_mid4conv_split.json
if [ ! -e "$B/v_list.json" ]; then
  log "2 list only"
  mkdir -p "$B/out"
  CUDA_VISIBLE_DEVICES= PYTHONPATH="$HERE${PYTHONPATH:+:$PYTHONPATH}" $PY "${ARGV[@]:1}" --list_only || fail "2 --list_only"
  mv "$SPLITF" "$B/list_only_split.json" || fail "2 no list file"
  CUDA_VISIBLE_DEVICES= $PY -I "$HERE/pm_e5.py" vlist --split "$B/list_only_split.json" --out "$B/v_list.json" || fail "2 list check (v_list.json)"
fi
ok "$B/v_list.json" "['passed']" || fail "2 list check not passed"
[ -e "$B/tokens/V_MM_FAILED" ] && fail "3 V-mm failed before (tokens/v_mm.json); tell the Coder"
if [ ! -e "$B/out/train_cloth_sim_h1f5_mid4conv_s0_ep15.pt" ]; then
  [ -e "$B/out/train_cloth_sim_h1f5_mid4conv_s0.jsonl" ] && mv "$B/out/train_cloth_sim_h1f5_mid4conv_s0.jsonl" "$B/out/train_cloth_sim_h1f5_mid4conv_s0.jsonl.try_$(date -u +%Y%m%dT%H%M%SZ)"
  log "3 training (${ARGV[*]})"
  if [ "$TOK" = disk ]; then $PY "$HERE/pm_e4.py" train --cmd "$B/cmd.json" --disk_tokens "$B/tokens" || fail "3 training rc $?"
  else $PY "$HERE/pm_e4.py" train --cmd "$B/cmd.json" || fail "3 training rc $?"; fi
fi
cmp -s "$SPLITF" "$B/list_only_split.json" || fail "3 the training's split file differs from the --list_only one"
for e in 14 15; do [ -e "$B/out/train_cloth_sim_h1f5_mid4conv_s0_ep$e.pt" ] || fail "3 no epoch $e weights"; done
date -u +%FT%TZ > "$B/E4_DONE"
log "E4 done"
