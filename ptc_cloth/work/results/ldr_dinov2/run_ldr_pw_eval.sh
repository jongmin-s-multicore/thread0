#!/bin/bash
# LDR PhyWorld evaluation (ldr_pw_eval.py; design 20261208_ldr_dinov2 4.1; Lab 2026-12-08; Coder2). Run by Hardware in tmux on host1, one card:
#   tmux new -d -s ldr-eval 'PW_ROOT=.. LH_ROOT=.. PW_DATA=.. PW_STORE=.. PW_RUNS=.. PW_DEC=.. PW_DINO=.. TORCH_HOME=.. PW_PY=.. LDR_D2_UNITS=.. \
#     LDR_RUNS=.. LDR_D2_RUN=.. LDR_D1_RUN=.. CUDA_VISIBLE_DEVICES=0 bash <code root>/results/ldr_dinov2/run_ldr_pw_eval.sh D1 D2 2>&1 | tee -a <log>'
# Arguments: the rows to evaluate now (D1, D2, D2TF), in order; run again later with D2TF. Inputs: PW_STORE eval_tokens.npy, eval_mean.npy, train_mean.npy,
# train_tokens.npy (D1's V-kp), token_stats.npz (PT-C's), PW_RUNS/stage0/real_recon.npz of this host; LDR_<ROW>_RUN = the run folder (weights, config.json).
# Output: LDR_RUNS/eval/<ROW>_s2_e26..30_{dec,probe,e1,video}.npz; D1 also LDR_RUNS/D1_s2_{vkp,vdec}.json; LDR_RUNS/EVAL_DONE_<ROW>. A failure writes
# LDR_RUNS/STOP_eval_<ROW> (exit 3). Existing outputs are skipped.
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd)
PY=${PW_PY:-python}
R=${PW_ROOT:-$(cd "$D/../.." && pwd)}
export PW_ROOT=$R PYTHONDONTWRITEBYTECODE=1
LR=${LDR_RUNS:-$R/runs/ldr/pw}
PWC=${PO_PW_CODE:-$D/../pw_patch}
mkdir -p $LR/eval
[ $# -ge 1 ] || { echo "usage: $0 ROW..." >&2; exit 1; }
stop() { echo "$2" > $LR/STOP_eval_$1; echo "stop: $2"; exit 3; }
echo "ldr pw eval start $(date -u +%FT%TZ) host $(hostname) GPU ${CUDA_VISIBLE_DEVICES:-none} rows $*"
(cd $D && sha256sum -c --quiet SHA256SUMS_ldr_pw_eval SHA256SUMS_ldr_d2 SHA256SUMS_ldr_d1) || stop code "ldr sha256"
(cd $PWC && sha256sum -c --quiet SHA256SUMS_stage1_v2) || stop code "pw_patch sha256"
for ROW in "$@"; do
  case $ROW in D1|D2|D2TF) ;; *) echo "unknown row $ROW" >&2; exit 1 ;; esac
  V=LDR_${ROW}_RUN
  RUN=${!V:?set $V to the run folder of $ROW}
  [ -e $RUN/weights_step61170.pt ] || stop $ROW "no weights_step61170.pt in $RUN"
  if [ $ROW = D1 ]; then
    [ -e $LR/D1_s2_vkp.json ] || $PY $D/ldr_pw_eval.py vkp --run $RUN --out $LR/D1_s2_vkp.json ${LDR_VKP_ARGS:-} || stop $ROW "V-kp failed to run"
    [ -e $LR/D1_s2_vdec.json ] || $PY $D/ldr_pw_eval.py vdec --run $RUN --out $LR/D1_s2_vdec.json ${LDR_VDEC_ARGS:-} || stop $ROW "V-dec failed to run"
  fi
  $PY $D/ldr_pw_eval.py eval --run $RUN --out $LR/eval ${LDR_EVAL_ARGS:-} || stop $ROW "evaluation failed"
  date -u +%FT%TZ > $LR/EVAL_DONE_$ROW
  echo "evaluated $ROW $(date -u +%FT%TZ)"
done
echo "ldr pw eval done $(date -u +%FT%TZ)"
