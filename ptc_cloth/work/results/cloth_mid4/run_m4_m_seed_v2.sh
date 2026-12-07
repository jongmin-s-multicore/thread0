#!/usr/bin/env bash
# cloth mid4 follow-up, Part 2, version 2: the row M (DINO-WM's predictor trained the PT-C way; design results/lab/design/20261207_cloth_mid4_followup/design.md,
# 5.1, 7, 8, 13.3, 14.3; Lab 2026-12-07; Coder). Version 1 (run_m4_m_seed.sh, SHA256SUMS_m4_m 56556759) is not changed and not used: design 14.3 puts
# proprio_encoder(0) into every step of M's training and evaluation (m4_mtrain_v2.py / m4_mmodel_v2.py). The steps, names and markers are version 1's.
# Run by Hardware in tmux.
#   checks  once, on GPU 0 (RTX 3090 Ti, design 13.3): runs/cloth_mid4/mtrain_checks/ info.json (parameter counts, B's proprio), v_loss.json (V-loss-M, CPU),
#           v_form.json (V-form-M, B = mid4 s1 epoch 15, nine/ind rows 0-7 and nine/a248 rows 0-3, steps 4 and 8, 1e-5); CHECKS_DONE when both pass
#     tmux new -d -s m4-m-checks 'CUDA_VISIBLE_DEVICES=0 bash $DINO_WORK/results/cloth_mid4/run_m4_m_seed_v2.sh checks 2>&1 | tee -a $DINO_WORK/runs/cloth_mid4/mtrain_checks.log'
#   S       training of M seed S (0, 1, 2) on the card of the C run of the same seed (design 7.2), after CHECKS_DONE and once the C run of seed S has its
#           config.json (V-way-M's reference):
#     tmux new -d -s m4-m-s0 'CUDA_VISIBLE_DEVICES=0 bash $DINO_WORK/results/cloth_mid4/run_m4_m_seed_v2.sh 0 2>&1 | tee -a $DINO_WORK/runs/cloth_mid4/mtrain_s0/train.log'
#     1 bench, 500 steps of M (m4_mtrain_v2.py bench)            -> runs/cloth_mid4/mtrain_s<S>/bench.json
#     2 training                                              -> train_runs/cloth_mid4/M_s<S>
#       as soon as its config.json is written: V-way-M against train_runs/cloth_mid4/PTC_s<S> (and V-order) -> mtrain_s<S>/v_way.json; a failed V-way-M stops
#       the training (MTRAIN_FAILED). A non-finite loss: the folder moves to M_s<S>_try1 and the run starts once more; a second one:
#       mtrain_s<S>/status.json {"diverged": ["M_s<S>"]} (design 8, "학습 발산"), MTRAIN_DIVERGED.
# Markers: runs/cloth_mid4/mtrain_checks/CHECKS_DONE, CHECKS_FAILED; runs/cloth_mid4/mtrain_s<S>/MTRAIN_DONE, MTRAIN_DIVERGED, MTRAIN_FAILED.
set -u
WHAT=${1:?checks or a seed}
W=${DINO_WORK:?DINO_WORK not set}
HERE=$W/results/cloth_mid4
CK=$W/runs/cloth_mid4/mtrain_checks
PY=${M4_PY:-python}
log() { echo "[$(date -u +%FT%TZ)] [M $WHAT] $*"; }
cd "$W/thread0-clothsize" || { echo "no thread0-clothsize" >&2; exit 1; }
# shellcheck disable=SC1091
source repro/env.sh >/dev/null 2>&1 || { echo "repro/env.sh" >&2; exit 1; }
export OMP_NUM_THREADS=8
sums() {
  (cd "$HERE" && sha256sum -c SHA256SUMS_m4_m_v2 SHA256SUMS_m4_m SHA256SUMS_m4_stage1 >/dev/null) || return 1
  (cd "$W/results/lc6_patch" && sha256sum -c SHA256SUMS_stage1 SHA256SUMS_stage0 >/dev/null) || return 1
}
gpu=$($PY -c "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')")

if [ "$WHAT" = checks ]; then
  mkdir -p "$CK"
  cfail() { log "FAILED: $1"; echo "$1" > "$CK/CHECKS_FAILED"; exit 1; }
  sums || cfail "sha256 of the code"
  case "$gpu" in *"3090 Ti"*) ;; *) cfail "V-form-M runs on an RTX 3090 Ti (design 13.3); card: $gpu" ;; esac
  log "card: $gpu (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-})"
  [ -e "$CK/info.json" ] || $PY -I "$HERE/m4_mtrain_v2.py" info --out "$CK/info.json" --device cuda || cfail "info"
  [ -e "$CK/v_loss.json" ] || CUDA_VISIBLE_DEVICES= $PY -I "$HERE/m4_mtrain_v2.py" vloss --out "$CK/v_loss.json" || cfail "V-loss-M"
  [ -e "$CK/v_form.json" ] || $PY -I "$HERE/m4_mtrain_v2.py" vform --out "$CK/v_form.json" --device cuda || cfail "V-form-M"
  $PY - "$CK" <<'EOF' || cfail "a check did not pass (see the json files)"
import json, sys
d = sys.argv[1]
ok = all(json.load(open(f"{d}/{f}"))["passed"] for f in ("v_loss.json", "v_form.json")) and json.load(open(f"{d}/info.json")).get("parameters_equal") is True
sys.exit(0 if ok else 1)
EOF
  date -u +%FT%TZ > "$CK/CHECKS_DONE"; log "checks done"; exit 0
fi

SEED=$WHAT
case "$SEED" in ''|*[!0-9]*) echo "a seed (0, 1, 2) or checks" >&2; exit 1 ;; esac
OUT=$W/runs/cloth_mid4/mtrain_s$SEED
RUN=$W/train_runs/cloth_mid4/M_s$SEED
CREF=$W/train_runs/cloth_mid4/PTC_s$SEED
mkdir -p "$OUT"
fail() { log "FAILED: $1"; echo "$1" > "$OUT/MTRAIN_FAILED"; exit 1; }
[ -e "$OUT/MTRAIN_DONE" ] && { log "done already"; exit 0; }
sums || fail "0 sha256 of the code"
[ -e "$CK/CHECKS_DONE" ] || fail "0 the checks (V-loss-M, V-form-M) have not passed: run this script with 'checks' first"
[ -e "$W/runs/cloth_mid4/stage1/STAGE1_DONE" ] || fail "0 the inputs of stage 1 are not there"
[ -e "$CREF/config.json" ] || fail "0 no $CREF/config.json (V-way-M compares with the C run of the same seed)"
log "card: $gpu (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}); C seed $SEED trained on $($PY -c "import json; print(json.load(open('$CREF/config.json'))['device'].get('gpu'))")"

if [ ! -e "$OUT/bench.json" ]; then
  log "1 bench (M)"
  $PY -I "$HERE/m4_mtrain_v2.py" bench --batch 8 --clip 13 --steps 500 --out "$OUT/bench.json" || fail "1 bench"
fi

train() {
  $PY -I "$HERE/m4_mtrain_v2.py" train --seed "$SEED" $1 &
  local pid=$! vw=0
  if [ ! -e "$OUT/v_way.json" ]; then
    until [ -e "$RUN/config.json" ] || ! kill -0 $pid 2>/dev/null; do sleep 5; done
    if [ -e "$RUN/config.json" ]; then
      CUDA_VISIBLE_DEVICES= $PY -I "$HERE/m4_mtrain_v2.py" vway --run "$RUN" --out "$OUT/v_way.json"; vw=$?
      if [ $vw -ne 0 ]; then kill $pid 2>/dev/null; wait $pid; fail "2 V-way-M (rc $vw, see $OUT/v_way.json)"; fi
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
    mv "$OUT/v_way.json" "$OUT/v_way_try1.json" 2>/dev/null
    train ""
    rc=$?
  fi
  if [ $rc -ne 0 ] && [ -e "$RUN/NONFINITE" ] && [ -e "${RUN}_try1" ]; then
    echo "{\"diverged\": [\"M_s$SEED\"], \"rule\": \"two non-finite runs (design 8)\"}" > "$OUT/status.json"
    log "diverged twice"; date -u +%FT%TZ > "$OUT/MTRAIN_DIVERGED"; exit 2
  fi
  [ $rc -eq 0 ] || fail "2 training rc $rc"
fi
[ -e "$OUT/v_way.json" ] || { CUDA_VISIBLE_DEVICES= $PY -I "$HERE/m4_mtrain_v2.py" vway --run "$RUN" --out "$OUT/v_way.json" || fail "2 V-way-M"; }
date -u +%FT%TZ > "$OUT/MTRAIN_DONE"
log "M seed $SEED done"
