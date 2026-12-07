#!/usr/bin/env bash
# Version 2 of run_m2_eval.sh: the report stage runs m2_report_v2.py (Engineer 29); everything else is version 1's.
# cloth mid2: merge of B-mid2, the evaluations, the report and the videos (design results/lab/design/20261207_cloth_mid4_followup/design.md 17.2-17.7, 18.3,
# 1c9ccd2f; Lab 2026-12-07; Coder). Run by Hardware in tmux after the trainings (runs/cloth_mid2/stage1/STAGE1_DONE, runs/cloth_mid2/b_train/BTRAIN_DONE):
#   merge   (CPU) ckpt_tools.py merge (unchanged) of out/train_cloth_sim_h1f5_mid2_s0_ep{14,15}.pt into train_runs/outputs/train_cloth_sim_h1f5_mid2_s0 (the own
#           decoder from the base model, as for mid4), then m2_dino_eval.py merge_check -> runs/cloth_mid2/eval/merge_check_b2.json
#   eval    (GPU, RTX 3090 Ti only, 17.6) C-mid2 steps 53,014 .. 61,170 with the passed m4_eval.py and the mid2 environment -> runs/cloth_mid2/eval/PTC_s0_e26..30.npz;
#           B-mid2 with m2_dino_eval.py eval -> runs/cloth_mid2/eval/dino_mid2.npz / .json. A diverged C-mid2 (stage1/status.json) is not evaluated.
#     tmux new -d -s m2-eval 'CUDA_VISIBLE_DEVICES=0 bash $DINO_WORK/results/cloth_mid2/run_m2_eval.sh eval 2>&1 | tee -a $DINO_WORK/runs/cloth_mid2/eval.log'
#   report  (CPU) m2_report_v2.py (version 2: the gates of every condition, 18) -> runs/cloth_mid2/report/m2_values.json, m2_tables.md
#   videos  (CPU, 6 threads) m2_videos.py -> results/cloth_mid2/videos_s0
# The mid2 environment (M4_DATA, M4_ACTIONS, M4_TRAIN_ROOT) is set here for every stage.
# Markers in runs/cloth_mid2/: MERGE_DONE, EVAL_DONE, REPORT_DONE, VIDEOS_DONE, M2_FAILED (with the stage).
set -u
STAGE=${1:?merge, eval, report or videos}
W=${DINO_WORK:?DINO_WORK not set}
HERE=$W/results/cloth_mid2
M4=$W/results/cloth_mid4
R=$W/runs/cloth_mid2
EV=$R/eval
PY=${M2_PY:-python}
export M4_DATA=$W/data_ssd/cloth_mid2 M4_ACTIONS=$W/data_ssd/cloth_mid2/mid2_actions.h5 M4_TRAIN_ROOT=$W/train_runs/cloth_mid2
RUN=$M4_TRAIN_ROOT/PTC_s0
BOUT=$R/b_train/out
log() { echo "[$(date -u +%FT%TZ)] [$STAGE] $*"; }
fail() { log "FAILED: $1"; echo "$STAGE: $1" > "$R/M2_FAILED"; exit 1; }
mkdir -p "$EV"
cd "$W/thread0-clothsize" || fail "no thread0-clothsize"
# shellcheck disable=SC1091
source repro/env.sh >/dev/null 2>&1 || fail "repro/env.sh"
export OMP_NUM_THREADS=8
(cd "$HERE" && sha256sum -c SHA256SUMS_m2_eval_v2 SHA256SUMS_m2_eval SHA256SUMS_m2_train >/dev/null) || fail "sha256 (cloth_mid2)"
(cd "$M4" && sha256sum -c SHA256SUMS_m4_stage2 SHA256SUMS_m4_stage1 SHA256SUMS_m4_f >/dev/null) || fail "sha256 (cloth_mid4)"
(cd "$W/results/lc6_patch" && sha256sum -c SHA256SUMS_stage0 SHA256SUMS_stage1 SHA256SUMS_stage3_v3 SHA256SUMS_videos >/dev/null) || fail "lc6_patch sha256"
(cd "$W/results/video_tools" && sha256sum -c SHA256SUMS >/dev/null) || fail "video_tools sha256"
(cd "$W/results/size_dynamics/videos_onestep" && sha256sum -c SHA256SUMS >/dev/null) || fail "onestep_videos sha256"

case "$STAGE" in
  merge)
    [ -e "$R/b_train/BTRAIN_DONE" ] || fail "B-mid2 is not trained (b_train/BTRAIN_DONE)"
    for e in 14 15; do
      if [ ! -e "$DINO_TRAIN/outputs/train_cloth_sim_h1f5_mid2_s0/checkpoints/model_$e.pth" ]; then
        log "merge epoch $e"
        CUDA_VISIBLE_DEVICES= $PY repro/colab/ckpt_tools.py merge "$DINO_TRAIN" train_cloth_sim_h1f5 "$BOUT/train_cloth_sim_h1f5_mid2_s0_ep$e.pt" \
          train_cloth_sim_h1f5_mid2_s0 || fail "merge epoch $e"
      fi
    done
    [ -e "$EV/merge_check_b2.json" ] || { CUDA_VISIBLE_DEVICES= $PY -I "$HERE/m2_dino_eval.py" merge_check --out "$EV/merge_check_b2.json" || fail "merge check"; }
    date -u +%FT%TZ > "$R/MERGE_DONE" ;;
  eval)
    [ -e "$R/MERGE_DONE" ] || fail "merge is not done"
    gpu=$($PY -c "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')")
    case "$gpu" in *"3090 Ti"*) ;; *) fail "the evaluations run on an RTX 3090 Ti (design 17.6); card: $gpu" ;; esac
    log "card: $gpu (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-})"
    if [ -e "$R/stage1/STAGE1_DIVERGED" ]; then
      log "C-mid2 diverged: not evaluated"
    else
      [ -e "$RUN/TRAIN_DONE" ] || fail "C-mid2 is not trained ($RUN/TRAIN_DONE)"
      for s in 53014:26 55053:27 57092:28 59131:29 61170:30; do
        st=${s%%:*}; k=${s##*:}
        if [ ! -e "$EV/PTC_s0_e$k.npz" ]; then
          log "C-mid2 step $st"
          $PY -I "$M4/m4_eval.py" --run "$RUN" --step "$st" --out "$EV/PTC_s0_e$k.npz" --bs 20 --workers 8 || fail "C-mid2 step $st"
        fi
      done
    fi
    if [ ! -e "$EV/dino_mid2.json" ]; then
      log "B-mid2"
      $PY -I "$HERE/m2_dino_eval.py" eval --out "$EV" --workers 8 || fail "B-mid2"
    fi
    date -u +%FT%TZ > "$R/EVAL_DONE" ;;
  report)
    [ -e "$R/EVAL_DONE" ] || fail "eval is not done"
    [ -e "$R/report/m2_values.json" ] || { CUDA_VISIBLE_DEVICES= $PY -I "$HERE/m2_report_v2.py" --out "$R/report" || fail "report"; }
    date -u +%FT%TZ > "$R/REPORT_DONE" ;;
  videos)
    [ -e "$R/EVAL_DONE" ] || fail "eval is not done"
    [ -e "$HERE/videos_s0/videos.json" ] || { CUDA_VISIBLE_DEVICES= $PY -I "$HERE/m2_videos.py" --out "$HERE/videos_s0" --threads 6 || fail "videos"; }
    date -u +%FT%TZ > "$R/VIDEOS_DONE" ;;
  *) fail "unknown stage $STAGE" ;;
esac
log "done"
