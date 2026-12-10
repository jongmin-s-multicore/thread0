#!/usr/bin/env bash
# PushT planning, PT-C against D-eq: version 4 = version 3 (SHA256SUMS_pp_eval_v3, passed, not changed) with the report's videos through pp_videos_v2.py
# (the goal files by sha256 on this machine instead of the planning host's path; Hardware 12:02Z, Lab 2026-12-08). Version 3's header:
# PushT planning, PT-C against D-eq, on the RTX 3060 of the remote hosts: version 3 of run_pp_eval.sh (design results/lab/design/20261206_pusht_planning_ptc/
# design.md section 18, 647f8ce8; Lab 2026-12-07; Coder). Version 3 = the passed version 2 (SHA256SUMS_pp_eval_v2 540e7008, not changed) with one change:
# V-ptc on a host reads the 8 clips from an npz made on this machine (stage vclips, pp_vptc_npz.py; Engineer pusht 12, Lab), not the 68 GB token cache.
# The passed run_pp_eval.sh (SHA256SUMS_pp_eval 1b98c5be) is not changed; this file calls the same
# passed python files with the same command lines. What is new: the RUNS folder and the row are arguments, the interpreter comes from PP_PY or an env file,
# every stage that plans checks the card kind and torch, every row gets a host.json, V-host (18.4) and the card check before the report (18.1).
#
# usage: bash run_pp_eval_v3.sh RUNS STAGE [ROW | DIR ...]
#   RUNS   the output folder, e.g. $DINO_WORK/runs/pusht_planning_ptc_3060 (never the old runs/pusht_planning_ptc, design 18.2)
#   STAGE  link            (CPU) RUNS/targets, stage1, openloop, vpub become links to the old folder's (PP_OLD, default $DINO_WORK/runs/pusht_planning_ptc,
#                          which must have PREP_DONE); the goal files' sha256 must be this machine's. Writes RUNS/LINK_DONE.
#          vclips          (CPU, this machine only: it reads the token cache) pp_vptc_npz.py extract -> RUNS/vptc_clips/vptc_clips.npz and .json (the 8 V-ptc
#                          clips of pp_check_eval.py). Copy RUNS/vptc_clips to every host with RUNS.
#          vhost           (GPU) V-host on this host (18.4): RUNS/vhost/<host>/versions.json (driver, torch, CUDA), v_ptc.json (V-ptc again, 1e-4, on the
#                          clips of RUNS/vptc_clips, whose npz must have the sha256 written in its json; pp_vptc_npz.py vptc = pp_check_eval's computation),
#                          pub/ (pp_plan.py --row pub --exact on targets_A10, max_iter 10: V-pub's first 10 episodes). Writes RUNS/vhost/<host>/VHOST_DONE.
#          vcompare DIR... (CPU) V-host (1) over the hosts' pub folders: RUNS/vhost/v_host.json; ROWS_MAY_SPLIT (exit 0) or ROWS_ONE_HOST (exit 3).
#          A ROW | B ROW | C ROW   (GPU) one row of one cell: A: deq, ptc, deq1 (MPC up to 10); B: deq, ptc (3); C: deq, ptc (2). Output RUNS/plan/<cell>_<row>
#                          (plan.npz, plan.json as before, plus host.json). C first reads RUNS/plan/B_deq and B_ptc (a row with >= 3 successes, design 7),
#                          else writes RUNS/C_SKIPPED. CELL_<X>_DONE when every row of the cell is in RUNS/plan.
#          report          (CPU) the card check (every row's host.json: card kind PP_CARD, chunk PP_CHUNK, torch 2.3.0+cu121; RUNS/cards.json), then
#                          pp_report.py (RUNS/report) and pp_videos.py (results/pusht_planning_ptc/videos_<name of RUNS>), all inputs from RUNS.
# environment:
#   PP_ENV_FILE  sourced first when set (a host's file may set DINO_WORK, PP_PY, PP_REPO, DINO_CKPT, PP_TRAIN, PP_STATS, PP_PUB, PP_CACHE, ...)
#   PP_PY        the interpreter (default $DINO_WORK/envs/dino_wm/bin/python; on the remote hosts $HOST_WORK/pusht/envs/dino_wm_pusht/bin/python)
#   PP_CARD      the card kind every planning stage must see (default "RTX 3060"; design 18.1)
#   PP_CHUNK     DINO_WM_ROLLOUT_CHUNK for every row and host (default 150, the value of the old runs; Hardware sets one value if 12 GB needs another)
# Run by Hardware in tmux, one row per call, e.g.
#   tmux new -d -s pp3060-A-deq 'CUDA_VISIBLE_DEVICES=0 PP_ENV_FILE=$HOST_WORK/pusht/pp_env.sh bash .../run_pp_eval_v2.sh $RUNS A deq 2>&1 | tee -a $RUNS/eval_A_deq.log'
# A row that did not finish runs again from the beginning on the same host (pp_plan.py writes its files only at the end; design 18.4).
# Markers in RUNS: LINK_DONE, CELL_<X>_DONE, C_SKIPPED, REPORT_DONE, EVAL_FAILED (with the stage).
set -u
RUNS_ARG=${1:?RUNS folder}
STAGE=${2:?stage: link, vclips, vhost, vcompare, A, B, C or report}
shift 2
if [ -n "${PP_ENV_FILE:-}" ]; then
  # shellcheck disable=SC1090
  . "$PP_ENV_FILE" || { echo "PP_ENV_FILE $PP_ENV_FILE failed" >&2; exit 1; }
fi
W=${DINO_WORK:?DINO_WORK not set}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
mkdir -p "$RUNS_ARG" || { echo "cannot make $RUNS_ARG" >&2; exit 1; }
R=$(cd "$RUNS_ARG" && pwd -P)
OLD=${PP_OLD:-$W/runs/pusht_planning_ptc}
PY=${PP_PY:-$W/envs/dino_wm/bin/python}
CARD=${PP_CARD:-RTX 3060}
CHUNK=${PP_CHUNK:-150}
TORCH=2.3.0+cu121
REPO=${PP_REPO:-$W/thread0-pusht-lh}
HOST=$(hostname -s)
TG=$R/targets
PL=$R/plan
log() { echo "[$(date -u +%FT%TZ)] [$HOST] [$STAGE ${ARGS:-}] $*"; }
fail() { log "FAILED: $1"; echo "$STAGE ${ARGS:-}: $1" > "$R/EVAL_FAILED"; exit 1; }
ARGS="$*"
[ -e "$OLD" ] && [ "$(cd "$OLD" && pwd -P)" = "$R" ] && fail "RUNS is the old folder $OLD (design 18.2: a new folder)"
[ -x "$PY" ] || fail "no interpreter $PY (PP_PY)"
cd "$REPO" || fail "no repo $REPO"
# shellcheck disable=SC1091
source repro/env.sh >/dev/null 2>&1 || fail "repro/env.sh"
export DINO_WM_SDPA=1 DINO_WM_SKIP_SOLVED=1 OMP_NUM_THREADS=8 DINO_WM_ROLLOUT_CHUNK=$CHUNK PP_RUNS=$R
(cd "$HERE" && sha256sum -c SHA256SUMS_pp_eval SHA256SUMS_pp_train SHA256SUMS_pp_eval_v2 SHA256SUMS_pp_eval_v3 SHA256SUMS_pp_eval_v4 >/dev/null) || fail "sha256 of the code"
TR=${PP_TRAIN:-$W/train_runs/pusht_planning_ptc}
PUBD=${PP_PUB:-${DINO_CKPT:-$W/checkpoints}/outputs/pusht}
STATS=${PP_STATS:-$W/data_ssd/pusht_planning_ptc/stats.npz}

# the inputs of this machine's runs (design 18.1: same sha); the goal files are checked through RUNS/targets
INPUTS="94c05620796ba052ab557f1d8b8c777733e7d6c8b3d8f856cef6fd210d896a3f  $TR/DEQ_s0/weights_step49701.pt
82e4c0ebd1563cdeed61cbbcaf543f06cc55b041644b4d3bcd5025e359cdd6da  $TR/PTC_s0/weights_step61170.pt
e909f0cec958fc0b49a79f2e85730ae6b5f83dee61a224705f91883eb3bb74c5  $PUBD/checkpoints/model_latest.pth
e4d7f21b85c778ab8b83c0bb83bc7625fdfb193a6a0619fef25f4a2afd7f8049  $PUBD/hydra.yaml
477d8107db050b6183791b717c5aa6221145064752e1a96dd043dd5735c68fd5  $STATS"
TARGETS="8129ab9b0b005d843ed02afa60c4729287f1f4a4fc14a45851dd036a6d8ca6fe  $TG/targets_A.pkl
74d8a0fe51b4fc6ff5ff71b52ac671f72a64dadab8b780183db3b39178f9d40f  $TG/targets_A.pkl.json
eaa44fe1532215e1ee1fe8c5666c35e15350bd3e26d27c37693ccc1c9215e10f  $TG/targets_A10.pkl
512ee4ba107cf91a65377b75972cacaaee281503bcb802adc22c4692e3588168  $TG/targets_A10.pkl.json
0af791a8f7892b28d4cc1b833acc370a158f6d27d0b08123a0f2df8b73e0817f  $TG/targets_B.pkl
f826b377da1d004bc12e94f097fdac3462750f9fa7b34e3105d96ae7d98aeae0  $TG/targets_B.pkl.json
6a981b75e12815d79dd5be2159254130f4722de66281d1eeb7e27be98a7132bb  $TG/targets_C.pkl
9453a5cd042669ca4b2130f7cebf3eddb179d7a0f88cd26f030c80e9b59a2c56  $TG/targets_C.pkl.json"
check_targets() { echo "$TARGETS" | sha256sum -c --quiet - >/dev/null 2>&1 || fail "sha256 of the goal files in $TG"; }

ready() {  # every planning stage: link done, goal files, weights, torch, card
  [ -e "$R/LINK_DONE" ] || fail "link is not done"
  check_targets
  echo "$INPUTS" | sha256sum -c --quiet - >/dev/null 2>&1 || fail "sha256 of the weights, public checkpoint or stats (design 18.1)"
  local probe
  probe=$($PY -c "import torch; print(torch.__version__); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')") || fail "torch probe"
  local tv=${probe%%$'\n'*} gpu=${probe#*$'\n'}
  [ "$tv" = "$TORCH" ] || fail "torch $tv, not $TORCH (design 18.1: do not start, tell Lab)"
  case "$gpu" in *"$CARD"*) ;; *) fail "card '$gpu' is not $CARD (design 18.1)" ;; esac
  log "card: $gpu (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}); torch $tv; chunk $DINO_WM_ROLLOUT_CHUNK; PT-C diverged: $DIV"
}
DIV=0
div_state() {
  [ -e "$R/stage1/STAGE1_DONE" ] || [ -e "$R/stage1/PTC_DIVERGED" ] || fail "no STAGE1_DONE / PTC_DIVERGED in $R/stage1"
  [ -e "$R/stage1/PTC_DIVERGED" ] && DIV=1
  return 0
}
host_json() {  # $1 = a finished run folder
  [ -e "$1/host.json" ] || $PY -I "$HERE/pp_vhost.py" versions --out "$1/host.json" >/dev/null || fail "host.json of $1"
}
iters() { case "$1" in A) echo 10 ;; B) echo 3 ;; C) echo 2 ;; esac; }
rows_of() { case "$1" in A) echo "deq ptc deq1" ;; B|C) echo "deq ptc" ;; esac; }
plan() {  # cell row: the same pp_plan.py command line as run_pp_eval.sh's plan()
  local out="$PL/$1_$2"
  if [ -e "$out/plan.json" ]; then log "$1 $2 exists"; host_json "$out"; return 0; fi
  log "plan $1 $2"
  $PY -I "$HERE/pp_plan.py" --row "$2" --targets "$TG/targets_$1.pkl" --max_iter "$3" --out "$out" || fail "plan $1 $2"
  host_json "$out"
}
cell_done() {
  local r
  for r in $(rows_of "$1"); do
    [ "$DIV" -eq 1 ] && [ "$r" = ptc ] && continue
    [ -e "$PL/$1_$r/plan.json" ] || return 0
  done
  date -u +%FT%TZ > "$R/CELL_$1_DONE"
}

case "$STAGE" in
  link)
    [ -e "$OLD/PREP_DONE" ] || fail "no $OLD/PREP_DONE"
    for d in targets stage1 openloop vpub; do
      [ -e "$OLD/$d" ] || fail "no $OLD/$d"
      if [ -L "$R/$d" ]; then
        [ "$(readlink -f "$R/$d")" = "$(readlink -f "$OLD/$d")" ] || fail "$R/$d links elsewhere"
      elif [ -e "$R/$d" ]; then
        fail "$R/$d exists and is not a link"
      else
        ln -s "$(cd "$OLD/$d" && pwd -P)" "$R/$d" || fail "link $d"
      fi
    done
    check_targets
    date -u +%FT%TZ > "$R/LINK_DONE" ;;
  vclips)
    [ -e "$R/LINK_DONE" ] || fail "link is not done"
    VC=$R/vptc_clips/vptc_clips.npz
    [ -e "$VC" ] || { log "V-ptc clips"; CUDA_VISIBLE_DEVICES= $PY -I "$HERE/pp_vptc_npz.py" extract --out "$VC" || fail "V-ptc clips"; } ;;
  vhost)
    div_state; ready
    VC=$R/vptc_clips/vptc_clips.npz
    if [ $DIV -eq 0 ]; then
      [ -e "$VC" ] && [ -e "${VC%.npz}.json" ] || fail "no $VC (run the stage vclips on this machine and copy RUNS/vptc_clips here)"
      want=$($PY -c "import json, sys; print(json.load(open(sys.argv[1]))['npz_sha256'])" "${VC%.npz}.json") || fail "the json of $VC"
      echo "$want  $VC" | sha256sum -c --quiet - >/dev/null 2>&1 || fail "sha256 of $VC differs from its json"
    fi
    H=$R/vhost/$HOST
    mkdir -p "$H"
    [ -e "$H/versions.json" ] || $PY -I "$HERE/pp_vhost.py" versions --out "$H/versions.json" || fail "versions"
    if [ $DIV -eq 0 ] && [ ! -e "$H/v_ptc.json" ]; then
      log "V-ptc"; $PY -I "$HERE/pp_vptc_npz.py" vptc --clips_npz "$VC" --out "$H/v_ptc.json" || fail "V-ptc"
    fi
    if [ ! -e "$H/pub/plan.json" ]; then
      log "V-host pub"; $PY -I "$HERE/pp_plan.py" --row pub --exact --targets "$TG/targets_A10.pkl" --max_iter 10 --out "$H/pub" || fail "V-host pub"
    fi
    host_json "$H/pub"
    date -u +%FT%TZ > "$H/VHOST_DONE" ;;
  vcompare)
    [ $# -ge 2 ] || fail "vcompare needs two pub folders or more"
    CUDA_VISIBLE_DEVICES= $PY -I "$HERE/pp_vhost.py" compare --dirs "$@" --out "$R/vhost/v_host.json"; rc=$?
    case $rc in
      0) date -u +%FT%TZ > "$R/vhost/ROWS_MAY_SPLIT" ;;
      3) date -u +%FT%TZ > "$R/vhost/ROWS_ONE_HOST"; log "success differs between hosts: the rows of a cell run on one host (18.4)"; exit 3 ;;
      *) fail "V-host compare did not run (rc $rc)" ;;
    esac ;;
  A|B|C)
    ROW=${1:?row: deq, ptc or deq1 (A only)}
    case " $(rows_of "$STAGE") " in *" $ROW "*) ;; *) fail "cell $STAGE has no row $ROW" ;; esac
    div_state
    if [ $DIV -eq 1 ] && { [ "$ROW" = ptc ] || [ "$STAGE" != A ]; }; then
      log "PT-C diverged: cell $STAGE row $ROW is not run (design 7)"; exit 0
    fi
    if [ "$STAGE" = C ]; then
      ok=$(CUDA_VISIBLE_DEVICES= $PY -I "$HERE/pp_vhost.py" cgate --plan "$PL") || fail "cell B is not complete in $PL"
      if [ "$ok" != "1" ]; then
        log "no row of cell B has 3 successes: cell C is not run (design 7)"; date -u +%FT%TZ > "$R/C_SKIPPED"; exit 0
      fi
    fi
    ready
    plan "$STAGE" "$ROW" "$(iters "$STAGE")"
    cell_done "$STAGE" ;;
  report)
    div_state
    [ -e "$R/CELL_A_DONE" ] || fail "cell A is not done"
    [ -e "$R/LINK_DONE" ] || fail "link is not done"
    check_targets
    CUDA_VISIBLE_DEVICES= $PY -I "$HERE/pp_vhost.py" cards --plan "$PL" --card "$CARD" --chunk "$CHUNK" --torch "$TORCH" --out "$R/cards.json" \
      || fail "the rows were not planned on one card kind, chunk and torch (design 18.1)"
    [ -e "$R/report/pp_values.json" ] || { CUDA_VISIBLE_DEVICES= $PY -I "$HERE/pp_report.py" --out "$R/report" --plan "$PL" --targets "$TG" \
      --status "$R/stage1/status.json" --openloop "$R/openloop/openloop.json" --vpub "$R/vpub/v_pub.json" --train "$TR" || fail "report"; }
    V=$HERE/videos_$(basename "$R")
    [ -e "$V/videos.json" ] || { CUDA_VISIBLE_DEVICES= $PY -I "$HERE/pp_videos_v2.py" --out "$V" --plan "$PL" --targets_dir "$R/targets" || fail "videos"; }
    date -u +%FT%TZ > "$R/REPORT_DONE" ;;
  *) fail "unknown stage $STAGE" ;;
esac
log "done"
