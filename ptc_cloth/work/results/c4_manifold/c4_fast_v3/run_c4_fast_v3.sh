#!/usr/bin/env bash
# C4 Option A v3 outside / Colab G4 runner (GPU Stage 1+2 + CPU Stage 3 exact 64->24 re-rank;
# design results/lab/design/20261209_c4_manifold/design.md 6, 8, 11; Lab 2026-12-09; Coder2).
# Passed c4_fast (4182de8d), c4_fast_v2 (e3991e6f), and pinned C4 files (fc3fca0b) are untouched.
#
# Usage (96 GB GPU: PRO 6000 or Colab G4):
#   DINO_WORK=<c4 work folder> C4_PY=<python 3.12 with torch 2.7.1 cuda> RUN_ID=<id> CUDA_VISIBLE_DEVICES=0 \
#     bash $DINO_WORK/results/c4_manifold/c4_fast_v3/run_c4_fast_v3.sh <profile|train>
set -euo pipefail

MODE=${1:?usage: run_c4_fast_v3.sh <profile|train>}
case "$MODE" in profile|train) ;; *) echo "mode must be profile or train: $MODE" >&2; exit 2 ;; esac

W=${DINO_WORK:?set DINO_WORK (the C4 work root holding results/, thread0-clothsize/, lehami/)}
PY=${C4_PY:-python}
ID=${RUN_ID:-local}
case "$ID" in *[!A-Za-z0-9_-]*|'') echo "RUN_ID: letters, digits, - or _ only" >&2; exit 2 ;; esac

FAST3_DIR=$(cd "$(dirname "$0")" && pwd)
FAST2_DIR=$(cd "$FAST3_DIR/../c4_fast_v2" && pwd)
FAST1_DIR=$(cd "$FAST3_DIR/../c4_fast" && pwd)
OUT=${C4_OUT_DIR:-$W/runs/cloth_mid4/c4_fast_v3_s0}
RUN=${C4_TRAIN_DIR:-$W/train_runs/cloth_mid4/PTC_C4_s0}
REFS=${PM_OUT_REFS:-$W/outside_refs}
CAND_M=${C4_CAND_M:-2048}
GEMM_CHUNK=${C4_GEMM_CHUNK:-8192}
CPU_M=${C4_CPU_M:-64}
WORKERS=${C4_WORKERS:-6}
export M4_DATA=${M4_DATA:-$W/data_ssd/cloth_mid4}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-6}
export PYTHONDONTWRITEBYTECODE=1

mkdir -p "$OUT"
T0=$(date +%s)
log() { echo "[$(date -u +%FT%TZ)] [C4-fast-v3 $MODE] $*"; }
fail() { log "FAILED: $1"; echo "$1" > "$OUT/OUT_FAILED"; exit 1; }

[ -e "$OUT/OUT_DONE" ] && [ "$MODE" = train ] && { log "already OUT_DONE"; exit 0; }
[ -e "$OUT/OUT_STOPPED" ] && [ "$MODE" = train ] && { log "already OUT_STOPPED (diverged or numerical stop)"; exit 2; }

(cd "$FAST1_DIR" && sha256sum -c --quiet SHA256SUMS_c4_fast) || fail "0 SHA256SUMS_c4_fast mismatch"
(cd "$FAST2_DIR" && sha256sum -c --quiet SHA256SUMS_c4_fast_v2) || fail "0 SHA256SUMS_c4_fast_v2 mismatch"
(cd "$FAST3_DIR" && sha256sum -c --quiet SHA256SUMS_c4_fast_v3) || fail "0 SHA256SUMS_c4_fast_v3 mismatch"

probe=$($PY -c "import sys, torch; assert sys.version_info >= (3, 10), sys.version; p = torch.cuda.get_device_properties(0); print(torch.cuda.device_count(), torch.cuda.get_device_name(0), p.total_memory // 2**30, torch.__version__, sep='|')") \
  || fail "0 Python >= 3.10 with visible CUDA GPU required"
IFS='|' read -r NCARD CARD MEM TORCHV <<< "$probe"
[ "$NCARD" = 1 ] || fail "0 $NCARD GPUs visible; set CUDA_VISIBLE_DEVICES to 1 card"
log "card: $CARD (${MEM} GiB), torch $TORCHV, cand_m=$CAND_M, gemm_chunk=$GEMM_CHUNK, cpu_m=$CPU_M"

if [ ! -e "$M4_DATA/cache/CACHE_DONE" ]; then
  D=${DATASET_DIR:?cache missing at $M4_DATA/cache/CACHE_DONE; set DATASET_DIR holding cloth_sim/ and outside_refs/}
  [ -e "$REFS/inputs.json" ] || fail "1 no $REFS/inputs.json"
  PPY=${PREP_PY:-$PY}
  log "1 building mid4 token cache in $M4_DATA via pm_outside.py prep"
  (cd "$W/thread0-clothsize" && FT_DATA=$D PM_DATA=$D DINO_WORK=$W $PPY -I "$W/results/ptc_mech/pm_outside.py" prep --refdir "$REFS" --workers "$WORKERS") \
    || fail "1 pm_outside.py prep"
fi

passed_json() { $PY -c "import json, sys; sys.exit(0 if json.load(open(sys.argv[1])).get('passed') is True else 1)" "$1"; }

# Step 2: V-exact-bank v3 on the 64 pinned real mid4 evaluation queries (0.60, 1.00, 1.60, 4.2x) + 4 steps
if [ ! -e "$OUT/v_exact_bank.json" ]; then
  log "2 V-exact-bank v3 (64 pinned real mid4 queries + Stage 3 CPU exact re-rank + 4 training steps)"
  $PY -I "$FAST3_DIR/c4_fast_run_v3.py" vexact --work_root "$W" --device cuda --bank_device cuda \
    --cand_m "$CAND_M" --gemm_chunk "$GEMM_CHUNK" --cpu_m "$CPU_M" \
    --queries_npz "$FAST2_DIR/vexact_queries64.npz" \
    --steps 4 --batch 8 --out "$OUT/v_exact_bank.json" || fail "2 V-exact-bank v3 failed (see $OUT/v_exact_bank.json)"
fi
passed_json "$OUT/v_exact_bank.json" || fail "2 v_exact_bank.json not passed"

# Step 3: V-hook v3 (design 8: first 400 steps bit-identical loss with 200-step hook ON vs OFF)
if [ ! -e "$OUT/v_hook.json" ]; then
  log "3 V-hook v3 (400 steps, hook ON vs OFF bit-identical check)"
  $PY -I "$FAST3_DIR/c4_fast_run_v3.py" vhook --work_root "$W" --device cuda \
    --cand_m "$CAND_M" --gemm_chunk "$GEMM_CHUNK" --cpu_m "$CPU_M" \
    --steps 400 --log_every 200 --diag_every 200 --batch 8 --scratch_dir "$OUT/_vhook_scratch" --out "$OUT/v_hook.json" \
    || fail "3 V-hook v3 failed"
fi
passed_json "$OUT/v_hook.json" || fail "3 v_hook.json not passed"

# Step 4: 10-step GPU profile (design 11.2)
if [ ! -e "$OUT/profile.json" ]; then
  log "4 10-step GPU profile"
  $PY -I "$FAST3_DIR/c4_fast_run_v3.py" profile --work_root "$W" --device cuda --bank_device cuda \
    --cand_m "$CAND_M" --gemm_chunk "$GEMM_CHUNK" --cpu_m "$CPU_M" \
    --steps 10 --batch 8 --workers "$WORKERS" --out "$OUT/profile.json" \
    || fail "4 profile failed"
fi

if [ "$MODE" = profile ]; then
  date -u +%FT%TZ > "$OUT/PROFILE_DONE"
  log "profile complete -> $OUT/profile.json (V-exact-bank v3 and V-hook v3 passed)"
  exit 0
fi

# Mode == train: enforce 48-hour rule first (design 11.2)
$PY -c "import json, sys; d = json.load(open(sys.argv[1])); sys.exit(0 if d.get('within_48_hours') is True else 1)" "$OUT/profile.json" \
  || { date -u +%FT%TZ > "$OUT/OUT_SKIPPED_48H"; log "projected hours exceed 48h in $OUT/profile.json; stopping per design 11.2"; exit 3; }

if [ ! -e "$RUN/TRAIN_DONE" ]; then
  RES=""
  [ -e "$RUN/last.pt" ] && [ -e "$RUN/config.json" ] && RES="--resume"
  log "5 full C4 seed 0 training ($RES)"
  set +e
  $PY -I "$FAST3_DIR/c4_fast_run_v3.py" train --work_root "$W" --out "$RUN" --records_dir "$OUT" \
    --seed 0 --batch 8 --steps 61170 --cand_m "$CAND_M" --gemm_chunk "$GEMM_CHUNK" --cpu_m "$CPU_M" \
    --workers "$WORKERS" --device cuda --bank_device cuda $RES
  rc=$?
  set -e
  if [ "$rc" -eq 2 ]; then
    date -u +%FT%TZ > "$OUT/OUT_STOPPED"
    log "training stopped by design 1.3 rule (status.json written)"
  elif [ "$rc" -ne 0 ]; then
    fail "5 training exited with rc $rc"
  fi
fi

REF_DIR=${C4_REF_PTC_S0:-$W/train_runs/cloth_mid4/PTC_s0}
if [ -e "$REF_DIR/config.json" ] && [ -e "$REF_DIR/mid4_inputs.json" ] && [ ! -e "$OUT/v_recipe.json" ]; then
  CUDA_VISIBLE_DEVICES= $PY -I "$FAST3_DIR/c4_fast_run_v3.py" vrecipe --run "$RUN" --ref "$REF_DIR" --out "$OUT/v_recipe.json" \
    || fail "6 V-recipe failed"
fi

[ -e "$OUT/run.json" ] || $PY -c "
import json, subprocess, sys, time, torch
d = subprocess.run(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip()
json.dump({'row': 'PTC_C4', 'seed': 0, 'card': torch.cuda.get_device_name(0), 'driver': d, 'torch': torch.__version__,
           'cuda': torch.version.cuda, 'cand_m': int(sys.argv[4]), 'gemm_chunk': int(sys.argv[5]), 'cpu_m': int(sys.argv[6]),
           'seconds_since_start': int(time.time()) - int(sys.argv[1]),
           'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}, open(sys.argv[2], 'w'), indent=1)
" "$T0" "$OUT/run.json" "$ID" "$CAND_M" "$GEMM_CHUNK" "$CPU_M"

SAFE=$(echo "$CARD" | tr -c 'A-Za-z0-9\n' '-' | sed 's/--*/-/g; s/^-//; s/-$//')
UP=$W/upload/runs/PTC_C4_s0_${SAFE}_$ID
if [ ! -e "$UP/SHA256SUMS" ]; then
  TSAMP=""; [ -e "$M4_DATA/token_sample.npz" ] && TSAMP="--token_sample $M4_DATA/token_sample.npz"
  OCACHE=""; [ -e "$M4_DATA/outside_cache.json" ] && OCACHE="--outside_cache $M4_DATA/outside_cache.json"
  CUDA_VISIBLE_DEVICES= $PY -I "$FAST3_DIR/c4_fast_run_v3.py" pack --run "$RUN" --records_dir "$OUT" --out "$UP" $TSAMP $OCACHE \
    || fail "7 pack failed"
fi

if [ -e "$OUT/OUT_STOPPED" ]; then
  exit 2
fi
date -u +%FT%TZ > "$OUT/OUT_DONE"
log "done; packed output in $UP"
