#!/bin/bash
# sand_sim videos (ma_video_frames.py, ma_video.py; Lab 2026-12-09; Coder2).
#   CUDA_VISIBLE_DEVICES=<g> bash $DINO_WORK/results/multi_amount/run_ma_video.sh frames    on the host that evaluated seed 0 (GPU, about 5-10 min);
#                                                                                            cwd thread0-clothsize with repro/env.sh sourced
#   bash $DINO_WORK/results/multi_amount/run_ma_video.sh video                               any machine with the four frames files (CPU)
# Env as run_ma_eval_v6.sh: DINO_WORK (or LP_ROOT), SAND_RAW, SAND_STORE, MA_RUNS, MA_TRAIN, MA_DEC, MA_PY (the script is its first argument, so that
# results/ptc_other/py_with_stubs.sh can stand in: MA_PY=<that wrapper> PO_STUB_REAL_PY=<the env's python>). MA_VIDEO_OUT (default <MA_RUNS>/videos).
# Markers <out>/<stage>_DONE / <stage>_FAILED. The evaluation's files are only read.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
STAGE=${1:?stage: frames | video}
case $STAGE in frames|video) ;; *) echo "stage is frames or video: $STAGE"; exit 2 ;; esac
D=$(cd "$(dirname "$0")" && pwd)
R=${LP_ROOT:-${DINO_WORK:?set DINO_WORK or LP_ROOT}}
export LP_ROOT=$R
RUNS=${MA_RUNS:-$R/runs/multi_amount/sand}
OUT=${MA_VIDEO_OUT:-$RUNS/videos}
PY=${MA_PY:-python}
mkdir -p "$OUT/frames"
WHY=""
fail() { WHY=$1; echo "failed: $1"; exit 1; }
on_exit() {
  local rc=$?
  [ $rc -eq 0 ] && return 0
  echo "$(date -u +%FT%TZ) stage $STAGE rc $rc $WHY" > "$OUT/${STAGE}_FAILED"
  echo "ma video $STAGE failed rc $rc"
}
trap on_exit EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM
(cd "$D" && sha256sum -c --quiet SHA256SUMS_ma_video && sha256sum -c --quiet SHA256SUMS_ma_eval && sha256sum -c --quiet SHA256SUMS_ma_vdecode_v2) || fail "sha256 of results/multi_amount"
(cd "$R/results/ptc_other" && sha256sum -c --quiet SHA256SUMS_po_sand_videos) || fail "sha256 of results/ptc_other"
echo "ma video $STAGE start $(date -u +%FT%TZ) host $(hostname) GPU ${CUDA_VISIBLE_DEVICES:-none}"
if [ $STAGE = frames ]; then
  for row in DINOWM_single DINOWM_multi PTC_single PTC_multi; do
    [ -e "$OUT/frames/frames_$row.npz.sha256" ] && continue
    $PY "$D/ma_video_frames.py" --row $row --out "$OUT/frames" ${MA_VIDEO_ARGS:-} || fail "frames of $row"
  done
else
  CUDA_VISIBLE_DEVICES= $PY "$D/ma_video.py" --frames "$OUT/frames" --out "$OUT" || fail "video"
fi
date -u +%FT%TZ > "$OUT/${STAGE}_DONE"
echo "ma video $STAGE done $(date -u +%FT%TZ)"
