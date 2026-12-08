#!/usr/bin/env bash
# PT-C mechanism, row E5 on a card outside this machine (design results/lab/design/20261208_ptc_mechanism/design.md 20; ptc_cloth/OUTSIDE_RUNS.md of the
# branch hanbin5/ptc-cloth; Lab 2026-12-08; Coder). One card, CUDA_VISIBLE_DEVICES set to it. Run from anywhere:
#   DINO_WORK=<work folder> DATASET_DIR=<folder holding cloth_sim/> PM_PY=<python> RUN_ID=<your id> CUDA_VISIBLE_DEVICES=0 \
#     bash $DINO_WORK/results/ptc_mech/run_pm_e5_outside.sh 2>&1 | tee -a $DINO_WORK/runs/ptc_mech/e5_out/train.log
# PM_TOKEN_DEVICES: where predictor_multi keeps the training tokens (34.6 GB of float16). Default cuda:0,cpu (B's: half on the card, half in host RAM; a 40-48 GB
# card and 32 GB of free host RAM); cuda:0 on an 80 GB card (all on the card). Only the place changes, not the values (design 20.1).
# Steps (each skipped when its output exists):
#   0 sha256 of the code (results/ptc_mech SHA256SUMS_pm_train1, SHA256SUMS_pm_e5_out; results/cloth_mid2 SHA256SUMS_m2_train); the data; the card
#   1 pm_e5_out.py prep: the reference files from the templates with your paths
#   2 pm_e5.py slim, cmd, windows, params (V-hist parts 1, 2, 4)
#   3 the command with --list_only; pm_e5.py vlist (V-hist part 3)
#   4 pm_e5_out.py train: the training (bench 200 steps, then 61,875 steps), token_sample.npz, init.json, run.json
#   5 pm_e5_out.py pack -> $DINO_WORK/upload/runs/E5_<card>_<RUN_ID>/ with SHA256SUMS (upload it as OUTSIDE_RUNS.md says)
# Markers in $DINO_WORK/runs/ptc_mech/e5_out/: E5_DONE, E5_FAILED (with the step).
set -u
W=${DINO_WORK:?set DINO_WORK}
D=${DATASET_DIR:?set DATASET_DIR (the folder that holds cloth_sim/)}
ID=${RUN_ID:?set RUN_ID (letters, digits, - or _; no e-mail address)}
case "$ID" in *[!A-Za-z0-9_-]*|'') echo "RUN_ID: letters, digits, - or _ only" >&2; exit 1 ;; esac
HERE=$W/results/ptc_mech
E=$W/runs/ptc_mech/e5_out
PY=${PM_PY:-python}
TOKDEV=${PM_TOKEN_DEVICES:-cuda:0,cpu}
mkdir -p "$E"
fail() { echo "[$(date -u +%FT%TZ)] FAILED: $1"; echo "$1" > "$E/E5_FAILED"; exit 1; }
log() { echo "[$(date -u +%FT%TZ)] [E5 outside] $*"; }
[ -e "$E/E5_DONE" ] && { log "done already (the upload folder is under $W/upload/runs)"; exit 0; }
cd "$W/thread0-clothsize" || fail "0 no $W/thread0-clothsize (OUTSIDE_RUNS.md, setup)"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
(cd "$HERE" && sha256sum -c SHA256SUMS_pm_train1 SHA256SUMS_pm_e5_out >/dev/null) || fail "0 sha256 of results/ptc_mech (copy the files unchanged)"
(cd "$W/results/cloth_mid2" && sha256sum -c SHA256SUMS_m2_train >/dev/null) || fail "0 sha256 of results/cloth_mid2"
for s in a060_train a080_train a125_train a160_train ind_train ind_test; do
  [ -e "$D/cloth_sim/$s/metadata.pt" ] || fail "0 no $D/cloth_sim/$s/metadata.pt (download the dataset hanbin5/cloth-sim into $D/cloth_sim)"
done
probe=$($PY -c "import torch; p = torch.cuda.get_device_properties(0); print(torch.cuda.device_count(), torch.cuda.get_device_name(0), p.total_memory // 2**30, torch.__version__, sep='|')") \
  || fail "0 torch cannot see a CUDA card"
IFS='|' read -r NCARD CARD MEM TORCHV <<< "$probe"
[ "$NCARD" = 1 ] || fail "0 $NCARD cards visible: set CUDA_VISIBLE_DEVICES to one card (design 20.1: batch 24 on one card)"
log "card: $CARD, $MEM GiB; torch $TORCHV; tokens on $TOKDEV"
case "$TOKDEV" in cuda:0,cpu|cuda:0) ;; *) fail "0 PM_TOKEN_DEVICES must be cuda:0,cpu or cuda:0" ;; esac
export PM_B_LOG=$E/ref/train.log PM_B_TRAIN_LOG=$E/ref/train_s0.log PM_DATA=$D
[ -e "$E/ref/prep.json" ] || { $PY -I "$HERE/pm_e5_out.py" prep --ref "$E/ref" || fail "1 prep"; }
ok() { $PY -c "import json, sys; sys.exit(0 if json.load(open(sys.argv[1]))['$2'] else 1)" "$1"; }
[ -e "$E/slim_h4.json" ] || { CUDA_VISIBLE_DEVICES= $PY -I "$HERE/pm_e5.py" slim --out "$E" || fail "2 V-hist part 1 (slim_h4.json)"; }
ok "$E/slim_h4.json" passed || fail "2 V-hist part 1 not passed"
if [ ! -e "$E/cmd.json" ]; then
  if [ "$TOKDEV" = "cuda:0,cpu" ]; then CUDA_VISIBLE_DEVICES= $PY -I "$HERE/pm_e5.py" cmd --out "$E" || fail "2 V-hist part 2 (cmd.json)"
  else CUDA_VISIBLE_DEVICES= $PY -I "$HERE/pm_e5.py" cmd --out "$E" --token_devices "$TOKDEV" || fail "2 V-hist part 2 (cmd.json)"; fi
fi
$PY -c "import json, sys; sys.exit(0 if json.load(open(sys.argv[1]))['V-hist part 2']['passed'] else 1)" "$E/cmd.json" || fail "2 V-hist part 2 not passed"
[ -e "$E/windows.json" ] || { CUDA_VISIBLE_DEVICES= $PY -I "$HERE/pm_e5.py" windows --out "$E/windows.json" || fail "2 V-hist part 4 (windows.json)"; }
[ -e "$E/params.json" ] || { CUDA_VISIBLE_DEVICES= $PY "$HERE/pm_e5.py" params --slim "$E/cloth_sim_slim_h4.pt" --out "$E/params.json" || fail "2 params"; }
mapfile -t ARGV < <($PY -c "import json, sys; print('\n'.join(json.load(open(sys.argv[1]))['argv']))" "$E/cmd.json") || fail "2 read cmd.json"
SPLITF=$E/out/train_cloth_sim_h1f5_mid4h4_split.json
if [ ! -e "$E/v_list.json" ]; then
  log "3 list only"
  mkdir -p "$E/out"
  CUDA_VISIBLE_DEVICES= $PY "${ARGV[@]:1}" --list_only || fail "3 --list_only"
  mv "$SPLITF" "$E/list_only_split.json" || fail "3 no list file"
  CUDA_VISIBLE_DEVICES= $PY -I "$HERE/pm_e5.py" vlist --split "$E/list_only_split.json" --out "$E/v_list.json" || fail "3 V-hist part 3 (v_list.json)"
fi
ok "$E/v_list.json" passed || fail "3 V-hist part 3 not passed"
if [ ! -e "$E/out/train_cloth_sim_h1f5_mid4h4_s0_ep15.pt" ]; then
  [ -e "$E/out/train_cloth_sim_h1f5_mid4h4_s0.jsonl" ] && mv "$E/out/train_cloth_sim_h1f5_mid4h4_s0.jsonl" "$E/out/train_cloth_sim_h1f5_mid4h4_s0.jsonl.try_$(date -u +%Y%m%dT%H%M%SZ)"
  log "4 training"
  $PY "$HERE/pm_e5_out.py" train --cmd "$E/cmd.json" --run "$E" || fail "4 training rc $? (a CUDA out-of-memory: see OUTSIDE_RUNS.md, card and token place)"
fi
cmp -s "$SPLITF" "$E/list_only_split.json" || fail "4 the training's split file differs from the --list_only one"
SAFE=$(echo "$CARD" | tr -c 'A-Za-z0-9\n' '-' | sed 's/--*/-/g; s/^-//; s/-$//')
UP=$W/upload/runs/E5_${SAFE}_$ID
[ -e "$UP/SHA256SUMS" ] || { $PY -I "$HERE/pm_e5_out.py" pack --run "$E" --out "$UP" || fail "5 pack"; }
date -u +%FT%TZ > "$E/E5_DONE"
log "E5 done; upload folder $UP (check it for tokens, e-mail addresses and paths, then upload as OUTSIDE_RUNS.md says)"
