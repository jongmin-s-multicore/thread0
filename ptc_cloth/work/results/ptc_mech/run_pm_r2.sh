#!/usr/bin/env bash
# PT-C mechanism, R2 (design results/lab/design/20261208_ptc_mechanism/design.md 27.4, 27.5, 28; recipe split 16.2, 16.3; Coder 2026-12-08). The recipe
# split's code (rs_eval.py, rs_train.py; passed, unchanged) on one card of this machine. Run by Hardware in tmux, the card in CUDA_VISIBLE_DEVICES:
#   tmux new -d -s pm-r2 'CUDA_VISIBLE_DEVICES=0 bash $DINO_WORK/results/ptc_mech/run_pm_r2.sh s0 2>&1 | tee -a $DINO_WORK/runs/ptc_mech/r2/run.log'
# Parts (argument s0, s3 or all; s3's two runs train and evaluate on the same card, 27.4):
#   s0  seed 0's R-TF and R-TF-q, ten checkpoints, evaluated here (28): V-ckpt (pm_r2.py vckpt: sha256 of the Colab A100 fetch copy against
#       ptc_split_s0_weights.sha256, loads, finite; must pass) -> rs_eval.py of each -> runs/ptc_split/eval_s0_here/<ARM>_s0_e<k>.npz; V-env (pm_r2.py venv)
#       of the seven with an A100 file (R-TF e26-e30, R-TF-q e26, e27) -> runs/ptc_mech/r2/venv_<ARM>_s0_e<k>.json; a failure stops (STOP_venv, 16.3).
#       Marker R2_S0_DONE.
#   s3  R-TF then R-TF-q seed 3: rs_train.py train --kind PT --arm TF|TFQ --seed 3 --batch 8 --clip 13 -> train_runs/ptc_split/PTTF_s3, PTTFQ_s3 (a
#       non-finite loss: moved to _try1 and started again once; a second stop is 학습 발산: DIVERGED_<ARM>_s3, the next arm goes on); then rs_eval.py of its
#       five checkpoints -> runs/ptc_split/eval/<ARM>_s3_e<k>.npz. Marker R2_S3_DONE.
# A step whose output exists is skipped. Markers and records in runs/ptc_mech/r2/.
set -u
PART=${1:-all}
W=${DINO_WORK:?DINO_WORK not set}
HERE=$W/results/ptc_mech
O=$W/runs/ptc_mech/r2
PY=${PM_PY:-$W/envs/dino_wm/bin/python}
FETCH=$W/runs/lab/hardware/colab/ss/out_ptc_s0_20261203T204218Z/tree$DINO_WORK
E0=$W/runs/ptc_split/eval_s0_here
mkdir -p "$O" "$E0"
stop() { echo "[$(date -u +%FT%TZ)] STOP: $2"; echo "$2" > "$O/STOP_$1"; exit 3; }
cd "$W/thread0-clothsize" || stop setup "no thread0-clothsize"
# shellcheck disable=SC1091
source repro/env.sh >/dev/null 2>&1 || stop setup "repro/env.sh"
(cd "$HERE" && sha256sum -c --quiet SHA256SUMS_pm_r2) || stop code "SHA256SUMS_pm_r2"
(cd "$W/results/ptc_split" && sha256sum -c --quiet SHA256SUMS SHA256SUMS_v2 SHA256SUMS_v3 SHA256SUMS_v4) || stop code "ptc_split sha256"
(cd "$W/results/colab_seeds" && sha256sum -c --quiet SHA256SUMS) || stop code "colab_seeds sha256 (venv_compare)"
(cd "$W/results/lc6_patch" && sha256sum -c --quiet SHA256SUMS_stage0 SHA256SUMS_stage1 SHA256SUMS_stage3_v3) || stop code "lc6_patch sha256"
nvidia-smi --query-gpu=name --format=csv,noheader -i "${CUDA_VISIBLE_DEVICES:-0}" > "$O/card_$PART.txt" 2>/dev/null || true
STEPS="53014:26 55053:27 57092:28 59131:29 61170:30"
ev() {  # ev <run dir> <step> <out npz>
  [ -e "$3" ] && { echo "skip eval $3"; return 0; }
  echo "[$(date -u +%FT%TZ)] eval $1 step $2 -> $3"
  $PY "$W/results/ptc_split/rs_eval.py" --run "$1" --step "$2" --out "$3" --device cuda --bs 20 --workers 8 || stop "eval_$(basename "$3" .npz)" "rs_eval failed for $1 $2"
}
if [ "$PART" = s0 ] || [ "$PART" = all ]; then
  [ -e "$O/v_ckpt_s0.json" ] || CUDA_VISIBLE_DEVICES= $PY -I "$HERE/pm_r2.py" vckpt --out "$O/v_ckpt_s0.json" || true
  $PY -c "import json, sys; sys.exit(0 if json.load(open(sys.argv[1]))['passed'] else 1)" "$O/v_ckpt_s0.json" || stop vckpt "V-ckpt of seed 0 not passed"
  for arm in PTTF PTTFQ; do
    for sk in $STEPS; do ev "$FETCH/train_runs/ptc_split/${arm}_s0" "${sk%%:*}" "$E0/${arm}_s0_e${sk##*:}.npz"; done
  done
  for pair in PTTF:26 PTTF:27 PTTF:28 PTTF:29 PTTF:30 PTTFQ:26 PTTFQ:27; do
    arm=${pair%%:*}; k=${pair##*:}; f=$O/venv_${arm}_s0_e$k.json
    [ -e "$f" ] || CUDA_VISIBLE_DEVICES= $PY -I "$HERE/pm_r2.py" venv --arm "$arm" --seed 0 --k "$k" --vm "$E0/${arm}_s0_e$k.npz" \
      --stored "$FETCH/runs/ptc_split/eval/${arm}_s0_e$k.npz" --out "$f" || true
    $PY -c "import json, sys; sys.exit(0 if json.load(open(sys.argv[1]))['passed'] else 1)" "$f" || stop venv "V-env not passed: $f (16.3: stop, tell Lab)"
  done
  date -u +%FT%TZ > "$O/R2_S0_DONE"
fi
if [ "$PART" = s3 ] || [ "$PART" = all ]; then
  for arm in TF TFQ; do
    RUN=$W/train_runs/ptc_split/PT${arm}_s3
    RUN1=${RUN}_try1
    DIV=0
    while true; do
      [ -e "$RUN/TRAIN_DONE" ] && break
      if [ -e "$RUN/NONFINITE" ]; then
        if [ -e "$RUN1" ]; then DIV=1; date -u +%FT%TZ > "$O/DIVERGED_PT${arm}_s3"; echo "PT${arm}_s3 stopped again: 학습 발산"; break; fi
        mv "$RUN" "$RUN1"; echo "PT${arm}_s3 first run stopped, moved to $RUN1"
      fi
      RES=""; [ -e "$RUN/config.json" ] && RES="--resume"
      echo "[$(date -u +%FT%TZ)] train PT${arm}_s3 $RES"
      rc=0; $PY "$W/results/ptc_split/rs_train.py" train --kind PT --arm "$arm" --seed 3 --batch 8 --clip 13 --out "$RUN" $RES || rc=$?
      [ $rc -ne 0 ] && [ ! -e "$RUN/NONFINITE" ] && stop "train_PT${arm}_s3" "rs_train failed (rc $rc)"
    done
    [ $DIV = 1 ] && continue
    for sk in $STEPS; do ev "$RUN" "${sk%%:*}" "$W/runs/ptc_split/eval/PT${arm}_s3_e${sk##*:}.npz"; done
  done
  date -u +%FT%TZ > "$O/R2_S3_DONE"
fi
echo "[$(date -u +%FT%TZ)] R2 $PART done"
