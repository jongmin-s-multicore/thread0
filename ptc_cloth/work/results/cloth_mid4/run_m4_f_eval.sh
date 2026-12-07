#!/usr/bin/env bash
# cloth mid4 follow-up: evaluation of C seeds 1, 2 and M seeds 0, 1, 2, the report and the videos (design results/lab/design/20261207_cloth_mid4_followup/
# design.md, 3, 5, 7.2, 8, 9, 13; Lab 2026-12-07; Coder). Run by Hardware in tmux:
#   eval ROW...  (GPU, RTX 3090 Ti only, design 7.2) ROW = C1, C2, M0, M1, M2 (or "all"): for every finished run, steps 53,014 .. 61,170 ->
#                runs/cloth_mid4/eval/PTC_s<k>_e26..e30.npz (m4_eval.py, passed) or M_s<k>_e26..e30.npz (m4_meval.py); a diverged run (its status.json) is
#                skipped; a run without TRAIN_DONE stops the stage. Marker runs/cloth_mid4/EVAL_F_<ROW>_DONE.
#     tmux new -d -s m4f-eval 'CUDA_VISIBLE_DEVICES=0 bash $DINO_WORK/results/cloth_mid4/run_m4_f_eval.sh eval C1 M0 M1 2>&1 | tee -a $DINO_WORK/runs/cloth_mid4/eval_f.log'
#   report       (CPU) m4_report_f.py -> runs/cloth_mid4/report_f/m4f_values.json, m4f_tables.md; REPORT_F_DONE
#   videos       (CPU, 6 threads) m4_videos_f.py -> results/cloth_mid4/videos_followup (seed 1 of M and C, else seed 0); VIDEOS_F_DONE
# Seed 0 of C is the passed evaluation (PTC_s0_e26..30.npz) and is not run again. The base B is the passed dino_mid4.npz (design 2).
# Markers in runs/cloth_mid4/: EVAL_F_<ROW>_DONE, REPORT_F_DONE, VIDEOS_F_DONE, F_FAILED (with the stage).
set -u
STAGE=${1:?eval, report or videos}
shift
W=${DINO_WORK:?DINO_WORK not set}
HERE=$W/results/cloth_mid4
R=$W/runs/cloth_mid4
EV=$R/eval
TR=$W/train_runs/cloth_mid4
PY=${M4_PY:-python}
log() { echo "[$(date -u +%FT%TZ)] [$STAGE] $*"; }
fail() { log "FAILED: $1"; echo "$STAGE: $1" > "$R/F_FAILED"; exit 1; }
cd "$W/thread0-clothsize" || fail "no thread0-clothsize"
# shellcheck disable=SC1091
source repro/env.sh >/dev/null 2>&1 || fail "repro/env.sh"
export OMP_NUM_THREADS=8
(cd "$HERE" && sha256sum -c SHA256SUMS_m4_f SHA256SUMS_m4_m_v2 SHA256SUMS_m4_m SHA256SUMS_m4_stage2 SHA256SUMS_m4_stage1 >/dev/null) || fail "sha256 of the code"
(cd "$W/results/lc6_patch" && sha256sum -c SHA256SUMS_stage0 SHA256SUMS_stage1 SHA256SUMS_stage3_v3 SHA256SUMS_videos >/dev/null) || fail "lc6_patch sha256"
(cd "$W/results/video_tools" && sha256sum -c SHA256SUMS >/dev/null) || fail "video_tools sha256"
(cd "$W/results/size_dynamics/videos_onestep" && sha256sum -c SHA256SUMS >/dev/null) || fail "onestep_videos sha256"
mkdir -p "$EV"

case "$STAGE" in
  eval)
    gpu=$($PY -c "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')")
    case "$gpu" in *"3090 Ti"*) ;; *) fail "the evaluations run on an RTX 3090 Ti (design 7.2); card: $gpu" ;; esac
    log "card: $gpu (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-})"
    rows="$*"; [ "$rows" = all ] && rows="C1 C2 M0 M1 M2"
    [ -n "$rows" ] || fail "no row given (C1, C2, M0, M1, M2 or all)"
    for row in $rows; do
      case "$row" in
        C1|C2) k=${row#C}; run=$TR/PTC_s$k; pre=PTC_s$k; st=$R/stage1_s$k/status.json; prog=m4_eval.py ;;
        M0|M1|M2) k=${row#M}; run=$TR/M_s$k; pre=M_s$k; st=$R/mtrain_s$k/status.json; prog=m4_meval.py ;;
        *) fail "unknown row $row" ;;
      esac
      if [ -e "$st" ] && $PY -c "import json, sys; sys.exit(0 if '$pre' in json.load(open('$st')).get('diverged', []) else 1)"; then
        log "$row diverged ($st): not evaluated"; date -u +%FT%TZ > "$R/EVAL_F_${row}_DONE"; continue
      fi
      [ -e "$run/TRAIN_DONE" ] || fail "$row: no $run/TRAIN_DONE"
      for s in 53014:26 55053:27 57092:28 59131:29 61170:30; do
        stp=${s%%:*}; j=${s##*:}
        if [ ! -e "$EV/${pre}_e$j.npz" ]; then
          log "$row step $stp"
          $PY -I "$HERE/$prog" --run "$run" --step "$stp" --out "$EV/${pre}_e$j.npz" --bs 20 --workers 8 || fail "$row step $stp"
        fi
      done
      date -u +%FT%TZ > "$R/EVAL_F_${row}_DONE"
    done ;;
  report)
    [ -e "$R/report_f/m4f_values.json" ] || { CUDA_VISIBLE_DEVICES= $PY -I "$HERE/m4_report_f.py" --out "$R/report_f" || fail "report"; }
    date -u +%FT%TZ > "$R/REPORT_F_DONE" ;;
  videos)
    [ -e "$HERE/videos_followup/videos.json" ] || { CUDA_VISIBLE_DEVICES= $PY -I "$HERE/m4_videos_f.py" --out "$HERE/videos_followup" --threads 6 || fail "videos"; }
    date -u +%FT%TZ > "$R/VIDEOS_F_DONE" ;;
  *) fail "unknown stage $STAGE" ;;
esac
log "done"
