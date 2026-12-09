#!/usr/bin/env bash
# Version 5 of run_pm_eval_v4.sh (passed, SHA256SUMS_pm_eval_v4, not changed): only the card check differs (Lab 2026-12-08 ~13:00Z, the user's words
# (사용자 요청)): with PM_ANY_CARD=1 the RTX 3090 Ti check is skipped and the card is appended to
# runs/ptc_mech/any_card.log (UTC, stage and arguments, card, CUDA_VISIBLE_DEVICES); without it (the default) the check is the same as v4. Coder1 2026-12-08.
# The header of v4 follows.
# PT-C mechanism: evaluation, version 4 (pm_eval_v4.py over the passed v3, v2, v1: the rows LG and F2c, LG's |U| record, E2; design 4.3, 13.1, 34, 36, 37,
# 54 and the earlier sections; design results/lab/design/20261208_ptc_mechanism/design.md 4.1, 6.1, 14.3, 16.1, 16.6;
# Lab 2026-12-08; Coder). Run by Hardware in tmux on the RTX 3090 Ti (design 6.1: every evaluation on that card; another card stops the script):
#   eval ROW SEED     (GPU) the five checkpoints 53,014 .. 61,170 of train_runs/ptc_mech/<ROW>_s<SEED> -> runs/ptc_mech/eval/<ROW>_s<SEED>_e26..e30.npz
#                     ROW = E3, E6, F2a, F2b, T1q1, T1q8, T1p8, R1, R1b, LG, F2c (F2c: devices and c.json from its config, pm_eval_v4). A diverged run (status.json) is skipped (EVAL_<ROW>_s<SEED>_DIVERGED); a run without
#                     TRAIN_DONE stops the stage. Marker runs/ptc_mech/EVAL_<ROW>_s<SEED>_DONE.
#   vframe ROW SEED   (GPU) V-frame of the same five checkpoints -> runs/ptc_mech/vframe/<ROW>_s<SEED>_e26..e30.{npz,json}; the PNGs of the last checkpoint
#                     -> runs/ptc_mech/vframe_png/<ROW>_s<SEED>_e30/ (a folder apart from the numbers). Marker runs/ptc_mech/VFRAME_<ROW>_s<SEED>_DONE.
#   vsample           (GPU or CPU) the plain frames of the V-frame code check (design 23-24: sample A Enc-Dec, sample B LC6-patch PT-B s0 e30) ->
#                     runs/ptc_mech/vcheck_frames/{A,B}/*.png and vsample.json; the Engineer counts the cloth pieces by eye from them
#   vsample_c         (GPU or CPU) sample C (design 26): plain rollout frames of LC6-patch PT-B / PT-A s0, s1 e30 -> runs/ptc_mech/vcheck_frames/C, C_sheets,
#                     vsample_c.json
#   vcheck HA HB HC   (CPU) the code's counts of those PNGs against the eye-count files of A, B and C -> runs/ptc_mech/vframe/v_check.json (passed: all equal)
#   collect           (CPU) runs/ptc_mech/vframe/components.{npz,json}
#   vframe_eye ROW SEED  (GPU) design 32: the eye-check frames of the five checkpoints (row 0 of 1.00, 0.60, 1.60 at steps 6, 9, 12, model and Enc-Dec) ->
#                     runs/ptc_mech/vframe_eye/<ROW>_s<SEED>_e26..e30/ (PNGs, frames.json with their sha256; apart from eval/ and vframe/).
#                     Marker runs/ptc_mech/VFRAME_EYE_<ROW>_s<SEED>_DONE.
#   eye_read ROW SEED A B  (CPU) the two locked records (design 33: the Engineer's results/lab/shared/engineer/vframe_eye2_<ROW>_s<SEED>.json and the Analyst's
#                     results/lab/analysis/ptc_mechanism/vframe_eye.json) -> runs/ptc_mech/vframe_eye/<ROW>_s<SEED>_eye.json (design 32 passes, 33 agreement)
#   tmux new -d -s pm-eval-e3 'CUDA_VISIBLE_DEVICES=0 bash $DINO_WORK/results/ptc_mech/run_pm_eval.sh eval E3 0 2>&1 | tee -a $DINO_WORK/runs/ptc_mech/eval.log'
#   unorm SEED        (GPU) LG's |U| (design 36) of the five checkpoints and of the initial weights -> runs/ptc_mech/lg_s<SEED>/u_norm_e26..30.json,
#                     u_norm_init.json. Marker runs/ptc_mech/UNORM_LG_s<SEED>_DONE.
#   e2 SEED           (GPU) E2 (4.3) of C mid4 seed SEED: swap and shuffle at the five checkpoints -> runs/ptc_mech/e2/C_s<SEED>_<v>_e26..30.npz, .e2.json,
#                     and their ln sum px (54) .lnp.json. Marker runs/ptc_mech/E2_C_s<SEED>_DONE.
# Markers in runs/ptc_mech/: the ones above and EVAL_FAILED (with the stage).
set -u
STAGE=${1:?eval, vframe, vframe_eye, eye_read, vsample, vsample_c, vcheck, collect, unorm or e2}
ARGS_ALL="$*"
shift
W=${DINO_WORK:?DINO_WORK not set}
HERE=$W/results/ptc_mech
R=$W/runs/ptc_mech
PY=${PM_PY:-python}
log() { echo "[$(date -u +%FT%TZ)] [$STAGE $*] $1"; }
fail() { echo "[$(date -u +%FT%TZ)] [$STAGE] FAILED: $1"; echo "$STAGE: $1" > "$R/EVAL_FAILED"; exit 1; }
mkdir -p "$R"
cd "$W/thread0-clothsize" || fail "no thread0-clothsize"
# shellcheck disable=SC1091
source repro/env.sh >/dev/null 2>&1 || fail "repro/env.sh"
export OMP_NUM_THREADS=8
(cd "$HERE" && sha256sum -c SHA256SUMS_pm_eval_v5 SHA256SUMS_pm_eval_v4 SHA256SUMS_pm_eval_v3 SHA256SUMS_pm_eval_v2 SHA256SUMS_pm_eval SHA256SUMS_pm_train1 SHA256SUMS_pm_f2 SHA256SUMS_pm_e6 >/dev/null) || fail "sha256 of the code"
(cd "$W/results/cloth_mid4" && sha256sum -c SHA256SUMS_m4_m_v2 SHA256SUMS_m4_m SHA256SUMS_m4_stage1 >/dev/null) || fail "cloth_mid4 sha256"
(cd "$W/results/lc6_patch" && sha256sum -c SHA256SUMS_stage0 SHA256SUMS_stage1 SHA256SUMS_stage3_v3 >/dev/null) || fail "lc6_patch sha256"
card() {
  local gpu
  gpu=$($PY -c "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')")
  if [ "${PM_ANY_CARD:-}" = 1 ]; then
    echo "$(date -u +%FT%TZ) run_pm_eval_v5.sh $STAGE ${ARGS_ALL:-} card: $gpu CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-} (PM_ANY_CARD=1)" >> "$R/any_card.log"
  else
    case "$gpu" in *"3090 Ti"*) ;; *) fail "the evaluations run on an RTX 3090 Ti (design 6.1); card: $gpu" ;; esac
  fi
  echo "[$(date -u +%FT%TZ)] card: $gpu (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}${PM_ANY_CARD:+, PM_ANY_CARD=$PM_ANY_CARD})"
}
STEPS="26:53014 27:55053 28:57092 29:59131 30:61170"
runof() {  # ROW SEED -> the training folder and the status folder
  local low
  low=$(echo "$1" | tr 'A-Z' 'a-z')
  RUN=$W/train_runs/ptc_mech/${1}_s$2
  ST=$R/${low}_s$2
}
case "$STAGE" in
  eval|vframe|vframe_eye)
    ROW=${1:?row}; SEED=${2:?seed}
    case "$ROW" in E3|E6|F2a|F2b|T1q1|T1q8|T1p8|R1|R1b|LG|F2c) ;; *) fail "unknown row $ROW" ;; esac
    case "$ROW" in LG) (cd "$HERE" && sha256sum -c SHA256SUMS_pm_lg >/dev/null) || fail "sha256 of the LG code (SHA256SUMS_pm_lg)" ;;
      F2c) (cd "$HERE" && sha256sum -c SHA256SUMS_pm_f2c >/dev/null) || fail "sha256 of the F2c code (SHA256SUMS_pm_f2c)" ;; esac
    case "$ROW" in T1*) (cd "$HERE" && sha256sum -c SHA256SUMS_pm_t1 >/dev/null) || fail "sha256 of the T1 code (SHA256SUMS_pm_t1)" ;; esac
    case "$ROW" in R1*) (cd "$HERE" && sha256sum -c SHA256SUMS_pm_r1 >/dev/null) || fail "sha256 of the R1 code (SHA256SUMS_pm_r1)"
      (cd "$W/results/ptc_split" && grep -E ' (rs_train|rs_models)\.py$' SHA256SUMS | sha256sum -c - >/dev/null) || fail "rs_train / rs_models sha256" ;; esac
    case "$SEED" in ''|*[!0-9]*) fail "seed must be a number" ;; esac
    card
    runof "$ROW" "$SEED"
    TAGU=$(echo "$STAGE" | tr 'a-z' 'A-Z')
    if [ -e "$ST/status.json" ]; then
      date -u +%FT%TZ > "$R/${TAGU}_${ROW}_s${SEED}_DIVERGED"; echo "diverged (status.json): not evaluated"; exit 0
    fi
    [ -e "$RUN/TRAIN_DONE" ] || fail "$RUN has no TRAIN_DONE"
    for ks in $STEPS; do
      k=${ks%%:*}; s=${ks##*:}
      if [ "$STAGE" = eval ]; then
        o=$R/eval/${ROW}_s${SEED}_e$k.npz
        [ -e "$o" ] || { $PY -I "$HERE/pm_eval_v4.py" eval --row "$ROW" --run "$RUN" --step "$s" --out "$o" || fail "eval $ROW s$SEED e$k"; }
      elif [ "$STAGE" = vframe_eye ]; then
        o=$R/vframe_eye/${ROW}_s${SEED}_e$k/frames.json
        [ -e "$o" ] || { $PY -I "$HERE/pm_eval_v4.py" vframe_eye --row "$ROW" --run "$RUN" --step "$s" --out "$R/vframe_eye" || fail "vframe_eye $ROW s$SEED e$k"; }
      else
        o=$R/vframe/${ROW}_s${SEED}_e$k.json
        png=""; [ "$k" = 30 ] && png=$R/vframe_png/${ROW}_s${SEED}_e30
        [ -e "$o" ] || { $PY -I "$HERE/pm_eval_v4.py" vframe --row "$ROW" --run "$RUN" --step "$s" --out_dir "$R/vframe" ${png:+--png "$png"} || fail "vframe $ROW s$SEED e$k"; }
      fi
    done
    date -u +%FT%TZ > "$R/${TAGU}_${ROW}_s${SEED}_DONE" ;;
  unorm)
    SEED=${1:?seed}
    (cd "$HERE" && sha256sum -c SHA256SUMS_pm_lg >/dev/null) || fail "sha256 of the LG code (SHA256SUMS_pm_lg)"
    card
    runof LG "$SEED"
    [ -e "$RUN/TRAIN_DONE" ] || fail "$RUN has no TRAIN_DONE"
    mkdir -p "$ST"
    [ -e "$ST/u_norm_init.json" ] || { $PY -I "$HERE/pm_eval_v4.py" unorm --init --run "$RUN" --out "$ST/u_norm_init.json" || fail "unorm init"; }
    for ks in $STEPS; do
      k=${ks%%:*}; s=${ks##*:}
      [ -e "$ST/u_norm_e$k.json" ] || { $PY -I "$HERE/pm_eval_v4.py" unorm --run "$RUN" --step "$s" --out "$ST/u_norm_e$k.json" || fail "unorm e$k"; }
    done
    date -u +%FT%TZ > "$R/UNORM_LG_s${SEED}_DONE" ;;
  e2)
    SEED=${1:?seed}
    card
    mkdir -p "$R/e2"
    for v in swap shuffle; do
      for ks in $STEPS; do
        k=${ks%%:*}; s=${ks##*:}
        o=$R/e2/C_s${SEED}_${v}_e$k.npz
        [ -e "$o" ] || { $PY -I "$HERE/pm_eval_v4.py" e2 --variant "$v" --seed "$SEED" --step "$s" --out "$o" || fail "e2 $v s$SEED e$k"; }
        [ -e "${o%.npz}.lnp.json" ] || { CUDA_VISIBLE_DEVICES= $PY -I "$HERE/pm_eval_v4.py" lnp --e2 "$o" || fail "lnp $v s$SEED e$k"; }
      done
    done
    date -u +%FT%TZ > "$R/E2_C_s${SEED}_DONE" ;;
  eye_read)
    ROW=${1:?row}; SEED=${2:?seed}; A=${3:?the first locked record}; B=${4:?the second locked record}
    CUDA_VISIBLE_DEVICES= $PY -I "$HERE/pm_eval_v4.py" eye_read --row "$ROW" --seed "$SEED" --a "$A" --b "$B" --out "$R/vframe_eye/${ROW}_s${SEED}_eye.json" \
      || fail "eye_read $ROW s$SEED" ;;
  vsample)
    [ -e "$R/vcheck_frames/vsample.json" ] || $PY -I "$HERE/pm_eval_v4.py" vsample --out "$R/vcheck_frames" || fail "vsample" ;;
  vsample_c)
    [ -e "$R/vcheck_frames/vsample_c.json" ] || $PY -I "$HERE/pm_eval_v4.py" vsample_c --out "$R/vcheck_frames" || fail "vsample_c" ;;
  vcheck)
    HA=${1:?the eye-count file of sample A}; HB=${2:?the eye-count file of sample B}; HC=${3:?the eye-count file of sample C}
    CUDA_VISIBLE_DEVICES= $PY -I "$HERE/pm_eval_v4.py" vcheck --sample_dir "$R/vcheck_frames" --human_a "$HA" --human_b "$HB" --human_c "$HC" --out "$R/vframe/v_check.json" \
      || fail "vcheck (see $R/vframe/v_check.json)" ;;
  collect)
    CUDA_VISIBLE_DEVICES= $PY -I "$HERE/pm_eval_v4.py" collect --dir "$R/vframe" || fail "collect" ;;
  *) fail "unknown stage $STAGE" ;;
esac
echo "[$(date -u +%FT%TZ)] [$STAGE] done"
