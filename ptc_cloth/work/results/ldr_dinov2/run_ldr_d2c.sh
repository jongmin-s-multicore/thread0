#!/bin/bash
# D2-cloth (LDR's rollout with PT-C's network on the mid4 tokens): training, checks and evaluation (ldr_d2_cloth.py; design 20261208_ldr_dinov2 3.1, 3.5, 4.3,
# 15.2; the user's request, Lab 2026-12-08; Coder2). Run by Hardware in tmux on this machine's GPU 0:
#   tmux new -d -s ldr-d2c 'CUDA_VISIBLE_DEVICES=0 bash results/ldr_dinov2/run_ldr_d2c.sh 2>&1 | tee -a runs/ldr/d2_cloth/run.log'
# The units file runs/ldr/d2_cloth/d2_cloth_units.json (made on CPU, checked by the Engineer before training) must be there. A step whose output exists is
# skipped. Steps: sha256 -> V-init -> train (--resume if config.json is there; a NONFINITE stop is retried once from the start, the first run kept as
# D2c_s0_try1; a second stop writes DIVERGED and ends) -> V-recipe -> eval, vframe, vframe_eye of the five checkpoints -> D2C_DONE. Failures write
# runs/ldr/d2_cloth/STOP_<what> (exit 3).
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd)
R=${DINO_WORK:-$(cd "$D/../.." && pwd)}
export DINO_WORK=$R PYTHONDONTWRITEBYTECODE=1
RUNS=${LDR_CLOTH_RUNS:-$R/runs/ldr/d2_cloth}
TRAIN=${LDR_CLOTH_TRAIN:-$R/train_runs/ldr/D2c_s0}
PY=${LDR_PY:-$R/envs/dino_wm/bin/python}
mkdir -p $RUNS
stop() { echo "$2" > $RUNS/STOP_$1; echo "stop: $2"; exit 3; }
echo "ldr d2c start $(date -u +%FT%TZ) host $(hostname) GPU ${CUDA_VISIBLE_DEVICES:-none}"
(cd $D && sha256sum -c --quiet SHA256SUMS_ldr_d2c SHA256SUMS_ldr_d2) || stop code "ldr sha256"
(cd $R/results/ptc_mech && sha256sum -c --quiet SHA256SUMS_pm_eval SHA256SUMS_pm_eval_v2 SHA256SUMS_pm_eval_v3) || stop code "pm_eval sha256"
(cd $R/results/lc6_patch && sha256sum -c --quiet SHA256SUMS_stage0 SHA256SUMS_stage1_v3 SHA256SUMS_stage3_v3) || stop code "lc6_patch sha256"
(cd $R/results/cloth_mid4 && sha256sum -c --quiet SHA256SUMS_m4_stage1) || stop code "cloth_mid4 sha256"
[ -e $RUNS/d2_cloth_units.json ] || stop units "no $RUNS/d2_cloth_units.json"
if [ "${LDR_NO_ENV:-}" != 1 ]; then cd $R/thread0-clothsize; set +u; source repro/env.sh > /dev/null 2>&1; set -u; fi
L=$D/ldr_d2_cloth.py
[ -e $RUNS/v_init.json ] || CUDA_VISIBLE_DEVICES= $PY $L vinit || stop vinit "V-init failed"
$PY -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))['passed'] else 1)" $RUNS/v_init.json || stop vinit "V-init not passed"
while [ ! -e $TRAIN/TRAIN_DONE ]; do
  if [ -e $TRAIN/NONFINITE ]; then
    [ -e ${TRAIN}_try1 ] && { date -u +%FT%TZ > $RUNS/DIVERGED; echo "D2-cloth stopped twice: 학습 발산"; exit 0; }
    mv $TRAIN ${TRAIN}_try1
    echo "first run not finite; again from the start"
  fi
  RES=""; [ -e $TRAIN/config.json ] && RES="--resume"
  echo "train $RES $(date -u +%FT%TZ)"
  if ! $PY $L train --seed 0 --out $TRAIN $RES ${LDR_TRAIN_ARGS:-}; then
    [ -e $TRAIN/NONFINITE ] || stop train "the training stopped (not a non-finite loss)"
  fi
done
echo "trained $(date -u +%FT%TZ)"
[ -e $RUNS/v_recipe.json ] || CUDA_VISIBLE_DEVICES= $PY $L vrecipe --run $TRAIN || stop vrecipe "V-recipe failed"
$PY -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))['passed'] else 1)" $RUNS/v_recipe.json || stop vrecipe "V-recipe not passed"
for ks in 26:53014 27:55053 28:57092 29:59131 30:61170; do
  k=${ks%%:*}; s=${ks##*:}
  [ -e $RUNS/eval/D2c_s0_e$k.npz ] || $PY $L eval --run $TRAIN --step $s --out $RUNS/eval/D2c_s0_e$k.npz ${LDR_EVAL_ARGS:-} || stop eval "eval e$k"
  [ -e $RUNS/vframe/D2c_s0_e$k.json ] || $PY $L vframe --run $TRAIN --step $s --out $RUNS/vframe --png $RUNS/vframe_png/e$k ${LDR_EVAL_ARGS:-} || stop vframe "vframe e$k"
  [ -e $RUNS/vframe_eye/D2c_s0_e$k ] || $PY $L vframe_eye --run $TRAIN --step $s --out $RUNS/vframe_eye || stop vframe_eye "vframe_eye e$k"
  echo "evaluated e$k $(date -u +%FT%TZ)"
done
date -u +%FT%TZ > $RUNS/D2C_DONE
echo "ldr d2c done $(date -u +%FT%TZ)"
