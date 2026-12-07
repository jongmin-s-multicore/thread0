#!/usr/bin/env bash
# cloth mid4, stage 2: PT-C-mid4 evaluation, DINO-WM mid4 read again, report, videos (design results/lab/design/20261206_cloth_mid4_ptc/design.md, 5-8, 13, 14;
# Coder 2026-12-06). Run by Hardware after stage 1, on the card kind PT-C-mid4 was trained on (V-card; the script stops on another kind):
#   tmux new -d -s m4-stage2 'CUDA_VISIBLE_DEVICES=0 bash $DINO_WORK/results/cloth_mid4/run_m4_stage2.sh 2>&1 | tee -a $DINO_WORK/runs/cloth_mid4/stage2.log'
# Steps (each is skipped when its output exists):
#   0 sha256 of the code (SHA256SUMS_m4_stage2, SHA256SUMS_m4_stage1) and of the passed files it imports
#   1 waits for runs/cloth_mid4/stage1/STAGE1_DONE or STAGE1_DIVERGED (a diverged PT-C is not evaluated; the report writes "학습 발산")
#   2 m4_eval.py for steps 53,014 .. 61,170 (GPU)        -> runs/cloth_mid4/eval/PTC_s0_e26..e30.npz
#   3 m4_dino_eval.py, seven run-checkpoints (GPU)       -> runs/cloth_mid4/eval/dino_mid4.npz, .json
#   4 m4_report.py (CPU)                                 -> runs/cloth_mid4/report/m4_values.json, m4_tables.md
#   5 m4_videos.py (CPU, 6 threads)                      -> results/cloth_mid4/videos_seed0 (skipped when PT-C diverged)
# Markers in runs/cloth_mid4/: EVAL_DONE, REPORT_DONE, STAGE2_DONE, STAGE2_FAILED (with the step).
set -u
W=${DINO_WORK:?DINO_WORK not set}
HERE=$W/results/cloth_mid4
R=$W/runs/cloth_mid4
EV=$R/eval
RUN=$W/train_runs/cloth_mid4/PTC_s0
mkdir -p "$EV"
log() { echo "[$(date -u +%FT%TZ)] $*"; }
fail() { log "FAILED: $1"; echo "$1" > "$R/STAGE2_FAILED"; exit 1; }
[ -e "$R/STAGE2_DONE" ] && { log "done already"; exit 0; }
cd "$W/thread0-clothsize" || fail "no thread0-clothsize"
source repro/env.sh >/dev/null 2>&1 || fail "repro/env.sh"
export OMP_NUM_THREADS=8
log "0 code check"
(cd "$HERE" && sha256sum -c SHA256SUMS_m4_stage2 SHA256SUMS_m4_stage1 >/dev/null) || fail "0 sha256"
(cd "$W/results/lc6_patch" && sha256sum -c SHA256SUMS_stage0 SHA256SUMS_stage1 SHA256SUMS_stage3_v3 SHA256SUMS_videos >/dev/null) || fail "0 lc6_patch sha256"
(cd "$W/results/video_tools" && sha256sum -c SHA256SUMS >/dev/null) || fail "0 video_tools sha256"
(cd "$W/results/size_dynamics/videos_onestep" && sha256sum -c SHA256SUMS >/dev/null) || fail "0 onestep_videos sha256"
log "1 waiting for stage 1"
until [ -e "$R/stage1/STAGE1_DONE" ] || [ -e "$R/stage1/STAGE1_DIVERGED" ]; do
  [ -e "$R/stage1/STAGE1_FAILED" ] && fail "1 stage 1 failed"
  sleep 60
done
gpu=$(python -c "import torch; print(torch.cuda.get_device_name(0))") || fail "no GPU"
if [ -e "$R/stage1/STAGE1_DONE" ]; then
  want=$(python -c "import json; print(json.load(open('$RUN/config.json'))['device'].get('gpu'))")
  [ "$want" = "$gpu" ] || fail "2 V-card: PT-C-mid4 was trained on $want, this card is $gpu"
  for s in 53014:26 55053:27 57092:28 59131:29 61170:30; do
    st=${s%%:*}; k=${s##*:}
    if [ ! -e "$EV/PTC_s0_e$k.npz" ]; then
      log "2 PT-C-mid4 evaluation step $st"
      python -I "$HERE/m4_eval.py" --run "$RUN" --step "$st" --out "$EV/PTC_s0_e$k.npz" --bs 20 --workers 8 || fail "2 eval step $st"
    fi
  done
fi
if [ ! -e "$EV/dino_mid4.json" ]; then
  log "3 DINO-WM mid4 read again"
  python -I "$HERE/m4_dino_eval.py" --out "$EV" --workers 8 || fail "3 dino eval"
fi
date -u +%FT%TZ > "$R/EVAL_DONE"
if [ ! -e "$R/report/m4_values.json" ]; then
  log "4 report"
  CUDA_VISIBLE_DEVICES= python -I "$HERE/m4_report.py" --out "$R/report" || fail "4 report"
fi
date -u +%FT%TZ > "$R/REPORT_DONE"
if [ -e "$R/stage1/STAGE1_DONE" ] && [ ! -e "$HERE/videos_seed0/videos.json" ]; then
  log "5 videos"
  CUDA_VISIBLE_DEVICES= python -I "$HERE/m4_videos.py" --out "$HERE/videos_seed0" --threads 6 || fail "5 videos"
fi
date -u +%FT%TZ > "$R/STAGE2_DONE"
log "stage 2 done"
