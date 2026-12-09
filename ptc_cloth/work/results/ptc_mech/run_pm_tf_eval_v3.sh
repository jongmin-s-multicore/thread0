#!/usr/bin/env bash
# Version 3 of run_pm_tf_eval_v2.sh (passed, SHA256SUMS_pm_tf_eval_v2, not changed): only the card check of the eval stage differs (Lab 2026-12-08
# ~13:00Z, the user's words (사용자 요청)): with PM_ANY_CARD=1 the RTX 3090 Ti check is skipped and the card
# is appended to runs/ptc_mech/any_card.log (UTC, stage and arguments, card, CUDA_VISIBLE_DEVICES); without it (the default) the check is the same as v2.
# Coder1 2026-12-08. The header of v2 follows.
# Version 2 of run_pm_tf_eval.sh (passed, not changed): pm_tf_eval_v2.py (the outside E5's slim = runs/ptc_mech/e5_train/cloth_sim_slim_h4.pt, checked by sha256).
# PT-C mechanism: evaluation of the teacher-forcing rows E5, E4 and the outside E5 (pm_tf_eval_v2.py; design results/lab/design/20261208_ptc_mechanism/design.md
# 4.1, 6.1, 15, 20.5; Lab 2026-12-08; Coder). Run by Hardware in tmux; eval on the RTX 3090 Ti (6.1; another card stops the script):
#   build ROW VERSION [STATES_DIR]        (CPU) the evaluation checkpoints of the row-version (E5 mm, E5 out with the outside upload folder, E4 local) ->
#                                          $DINO_TRAIN/outputs/<name>/checkpoints/model_{14,15}.pth; runs/ptc_mech/tf_build/build_<ROW>_<VERSION>.json (must pass)
#   eval ROW VERSION LABEL [STATES_DIR]   (GPU) -> runs/ptc_mech/eval/tf/<LABEL>.npz / .json (LABEL = E5, E5alt or E4; E5 and E5alt as eval/e5_choice.json says)
#   collect                               (CPU) runs/ptc_mech/eval/dino_pm.npz / .json
#   choice CHOSEN CARD TORCH [ALT CARD TORCH] BY   (CPU) runs/ptc_mech/eval/e5_choice.json (the Engineer's choice, design 20.5)
#   tmux new -d -s pm-tf-e4 'CUDA_VISIBLE_DEVICES=0 bash $DINO_WORK/results/ptc_mech/run_pm_tf_eval.sh eval E4 local E4 2>&1 | tee -a $DINO_WORK/runs/ptc_mech/tf_eval.log'
# A run that has no E5_DONE / E4_DONE marker (or, for the outside version, no SHA256SUMS in its folder) stops build. Markers: runs/ptc_mech/TF_<STAGE>_<LABEL>_DONE,
# TF_FAILED (with the stage).
set -u
STAGE=${1:?build, eval, collect or choice}
shift
W=${DINO_WORK:?DINO_WORK not set}
HERE=$W/results/ptc_mech
R=$W/runs/ptc_mech
PY=${PM_PY:-python}
fail() { echo "[$(date -u +%FT%TZ)] [$STAGE] FAILED: $1"; echo "$STAGE: $1" > "$R/TF_FAILED"; exit 1; }
log() { echo "[$(date -u +%FT%TZ)] [$STAGE] $*"; }
mkdir -p "$R"
cd "$W/thread0-clothsize" || fail "no thread0-clothsize"
# shellcheck disable=SC1091
source repro/env.sh >/dev/null 2>&1 || fail "repro/env.sh"
export OMP_NUM_THREADS=8
(cd "$HERE" && sha256sum -c SHA256SUMS_pm_tf_eval_v3 SHA256SUMS_pm_tf_eval_v2 SHA256SUMS_pm_tf_eval SHA256SUMS_pm_e4 SHA256SUMS_pm_train1 >/dev/null) || fail "sha256 of the code"
(cd "$W/results/cloth_mid4" && sha256sum -c SHA256SUMS_m4_stage1 SHA256SUMS_m4_stage2 >/dev/null) || fail "cloth_mid4 sha256"
(cd "$W/results/lc6_patch" && sha256sum -c SHA256SUMS_stage0 >/dev/null) || fail "lc6_patch sha256"
done_of() {  # ROW VERSION [STATES_DIR]
  case "$1:$2" in
    E5:mm) [ -e "$R/e5_mm/E5_DONE" ] || fail "no runs/ptc_mech/e5_mm/E5_DONE" ;;
    E4:local) [ -e "$R/e4_train/E4_DONE" ] || fail "no runs/ptc_mech/e4_train/E4_DONE" ;;
    E5:out) [ -n "${3:-}" ] && [ -e "$3/SHA256SUMS" ] || fail "the outside version needs its upload folder with SHA256SUMS"; (cd "$3" && sha256sum -c --quiet SHA256SUMS) || fail "sha256 of the upload folder" ;;
    *) fail "unknown row-version $1 $2" ;;
  esac
}
case "$STAGE" in
  build)
    ROW=${1:?row}; VER=${2:?version}; SD=${3:-}
    done_of "$ROW" "$VER" "$SD"
    J=$R/tf_build/build_${ROW}_${VER}.json
    [ -e "$J" ] || CUDA_VISIBLE_DEVICES= $PY "$HERE/pm_tf_eval_v2.py" build --row "$ROW" --version "$VER" ${SD:+--states_dir "$SD"} || fail "build $ROW $VER"
    $PY -c "import json, sys; sys.exit(0 if json.load(open(sys.argv[1]))['passed'] else 1)" "$J" || fail "build check $ROW $VER not passed ($J)"
    date -u +%FT%TZ > "$R/TF_BUILD_${ROW}_${VER}_DONE" ;;
  eval)
    ROW=${1:?row}; VER=${2:?version}; LAB=${3:?label}; SD=${4:-}
    gpu=$($PY -c "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')")
    if [ "${PM_ANY_CARD:-}" = 1 ]; then
      echo "$(date -u +%FT%TZ) run_pm_tf_eval_v3.sh $STAGE $ROW $VER $LAB card: $gpu CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-} (PM_ANY_CARD=1)" >> "$R/any_card.log"
    else
      case "$gpu" in *"3090 Ti"*) ;; *) fail "the evaluations run on an RTX 3090 Ti (design 6.1); card: $gpu" ;; esac
    fi
    log "card: $gpu (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}${PM_ANY_CARD:+, PM_ANY_CARD=$PM_ANY_CARD})"
    [ -e "$R/TF_BUILD_${ROW}_${VER}_DONE" ] || fail "build $ROW $VER first"
    case "$LAB" in E5|E5alt)
      [ -e "$R/eval/e5_choice.json" ] || fail "E5 / E5alt need eval/e5_choice.json (design 20.5: the Engineer chooses before any value is read)"
      want=$($PY -c "import json, sys; print(json.load(open(sys.argv[1]))['labels'].get(sys.argv[2]) or '')" "$R/eval/e5_choice.json" "$LAB")
      [ "$want" = "$VER" ] || fail "e5_choice.json gives $LAB to version '$want', not '$VER'" ;;
    esac
    [ -e "$R/eval/tf/$LAB.npz" ] || $PY "$HERE/pm_tf_eval_v2.py" eval --row "$ROW" --version "$VER" --label "$LAB" --out "$R/eval/tf" ${SD:+--states_dir "$SD"} || fail "eval $LAB"
    date -u +%FT%TZ > "$R/TF_EVAL_${LAB}_DONE" ;;
  collect)
    CUDA_VISIBLE_DEVICES= $PY -I "$HERE/pm_tf_eval_v2.py" collect --dir "$R/eval" || fail "collect" ;;
  choice)
    CH=${1:?chosen}; CC=${2:?chosen card}; CT=${3:?chosen torch}
    if [ $# -ge 7 ]; then AL=$4; AC=$5; AT=$6; BY=$7; else AL=""; AC=""; AT=""; BY=${4:?by}; fi
    CUDA_VISIBLE_DEVICES= $PY -I "$HERE/pm_tf_eval_v2.py" choice --dir "$R/eval" --chosen "$CH" --chosen_card "$CC" --chosen_torch "$CT" \
      ${AL:+--alt "$AL" --alt_card "$AC" --alt_torch "$AT"} --by "$BY" || fail "choice" ;;
  *) fail "unknown stage $STAGE" ;;
esac
log "done"
