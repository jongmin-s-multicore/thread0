#!/bin/bash
# sand_sim measurement decoder training (sand_decoder.py; design 20261209_multi_amount 4.1, 14.2, 19.2; Lab 2026-12-08; Coder2). Run by Hardware in tmux on
# this machine's GPU 0 after D2-cloth, once Coder0's decoder cache is finished (<SD_STORE>/dec/DEC_DONE):
#   tmux new -d -s sand-dec 'CUDA_VISIBLE_DEVICES=0 bash results/multi_amount/run_sand_decoder.sh 2>&1 | tee -a runs/multi_amount/sand_decoder.log'
# Paths: DINO_WORK (default: two levels up), SD_STORE (default data_ssd/sand_sim_train), SD_OUT (default train_runs/multi_amount/sand_decoder), SD_PY.
# The training resumes from last.pt if it is there. About 2 h on the 3090 Ti (cloth's decoder). A failure writes STOP in SD_OUT (exit 3).
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd)
R=${DINO_WORK:-$(cd "$D/../.." && pwd)}
export DINO_WORK=$R
STORE=${SD_STORE:-$R/data_ssd/sand_sim_train}
OUT=${SD_OUT:-$R/train_runs/multi_amount/sand_decoder}
PY=${SD_PY:-$R/envs/dino_wm/bin/python}
mkdir -p $OUT $R/runs/multi_amount
stop() { echo "$1" > $OUT/STOP; echo "stop: $1"; exit 3; }
echo "sand decoder start $(date -u +%FT%TZ) host $(hostname) GPU ${CUDA_VISIBLE_DEVICES:-none}"
(cd $D && sha256sum -c --quiet SHA256SUMS_sand_decoder) || stop "code sha256"
(cd $R/results/lc6_patch && sha256sum -c --quiet SHA256SUMS_stage0 SHA256SUMS_stage3_v3) || stop "lc6_patch sha256"
[ -e $STORE/dec/DEC_DONE ] || stop "no $STORE/dec/DEC_DONE"
if [ "${SD_NO_ENV:-}" != 1 ]; then cd $R/thread0-clothsize; set +u; source repro/env.sh > /dev/null 2>&1; set -u; fi
if [ ! -e $OUT/DECODER_DONE ]; then
  RES=""; [ -e $OUT/train_frames.json ] && RES="--resume"
  $PY $D/sand_decoder.py --store $STORE --out $OUT $RES ${SD_ARGS:-} || stop "training failed"
fi
[ -e $OUT/DECODER_DONE ] || stop "no DECODER_DONE"
echo "sand decoder done $(date -u +%FT%TZ)"
