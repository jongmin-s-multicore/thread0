#!/bin/bash
# PT-C on other datasets, PhyWorld: PW-patch's PT-C (tier 2: batch 4, clip 14, 61,170 steps, fp32) for new seeds on host2 with tokens made on host2 by
# PW-patch's code (design results/lab/design/20261208_ptc_other_datasets/design.md 2, 3, 5, 6, 12.2.3; Lab 2026-12-08; Coder 2026-12-08). PW-patch's passed
# files (results/pw_patch) are called unchanged; the new checks are po_pw.py. The host's dino_wm env, GPU (host2's RTX 3060). Run by Hardware in tmux:
#   tmux new -d -s po-pw 'PW_ROOT=.. LH_ROOT=.. PW_DATA=.. PW_STORE=.. PW_RUNS=.. PW_TRAIN_RUNS=.. PW_PY=.. CUDA_VISIBLE_DEVICES=0 \
#     bash <code root>/results/ptc_other/run_po_pw.sh 2 3 2>&1 | tee -a <log>'
# Paths: PW-patch's variables (pw_common.py: PW_ROOT, PW_DATA, PW_STORE, PW_RUNS, PW_TRAIN_RUNS, PW_DEC, PW_DINO, PW_THREAD0, LH_ROOT, TORCH_HOME), PW_PY.
# Before it (Hardware) in PO_IN (default PW_RUNS/other/in), copied from host4 / the lab machine:
#   host4_vtoken.npz      po_pw.py vtoken-pick --out host4_vtoken.npz run on host4 (PW-patch's eval_tokens.npy)
#   host4_token_stats.npz host4's PW_STORE/token_stats.npz (PW-patch's statistics)
#   PTC_s0_config.json     PW-patch PT-C seed 0's config.json (lab machine: runs/pw_patch/combined_train_runs/PTC_s0/config.json)
#   host4_stage0_v2.json  host4's stage0/stage0_v2.json (lab machine: runs/pw_patch/host4/stage0/stage0_v2.json)
# Steps (a step whose output exists is skipped; the chain can be started again). A failed check writes PW_RUNS/other/STOP_<what> and stops (exit 3):
#   0 sha256 of the code: pw_patch SHA256SUMS_stage0, _stage0_v2, _stage1_v2, _stage1_v3, _stage3_v3; ptc_other SHA256SUMS_po_pw; the PO_IN files present
#   1 PW-patch Stage 0 on this host: run_stage0.sh (pw_tokens.py --store-train: eval and train tokens, about 150 GB on PW_STORE; real_recon.npz; probe; pw_dino.py
#     = DINO-WM steps 40,000-60,000 on this card; pw_stage0.py), then pw_stage0_v2.py; stage0_v2.json "stop" must be false
#   2 V-token: po_pw.py vtoken-pick on this host's eval tokens, vtoken against host4_vtoken.npz (relative 1e-2) -> other/vtoken.json
#   3 statistics: po_pw.py stats (host4's token_stats.npz in place of this host's, its sha256 = PT-C seed 0's stats sha256) -> other/stats.json
#   4 V-repro: po_pw.py vrepro (DINO-WM step 60,000 one step ID and fast, this host vs host4, within 0.02) -> other/vrepro.json
#   5 bench: pw_train.py bench (PT-A, the heaviest arm, batch 4, clip 14, stored tokens, 100 steps) -> other/bench.json; peak <= 10.8 GiB (PW-patch's rule)
#   6 per seed, in the order given: pw_train.py train --kind PT --arm C --seed S --batch 4 --clip 14 --tokens stored -> PW_TRAIN_RUNS/PTC_s<S>.
#     As soon as config.json is written: po_pw.py vrecipe against PTC_s0_config.json -> other/vrecipe_s<S>.json; a failure stops the training and the chain.
#     A non-finite loss: the run moves to PTC_s<S>_try1 and starts again once; a second stop is 학습 발산 (other/run_status_s<S>.json), the next seed goes on.
#     Then pw_eval_v2.py (five checkpoints, the decoder, the probe) -> PW_RUNS/eval; other/EVAL_DONE_s<S>.
#   other/PO_PW_DONE at the end.
set -euo pipefail
SEEDS=${*:-2 3}
D=$(cd "$(dirname "$0")" && pwd)
PWC=${PO_PW_CODE:-$(cd "$D/../pw_patch" && pwd)}
PY=${PW_PY:-python}
R=${PW_ROOT:-${DINO_WORK:?set PW_ROOT or DINO_WORK}}
RUNS=${PW_RUNS:-$R/runs/pw_patch}
TR=${PW_TRAIN_RUNS:-$R/train_runs/pw_patch}
O=$RUNS/other
IN=${PO_IN:-$O/in}
B=4; T=14
mkdir -p $O $TR
echo "po pw start $(date -u +%FT%TZ) host $(hostname) GPU ${CUDA_VISIBLE_DEVICES:-none} seeds $SEEDS"
jget() { $PY -c "
import json, sys
v = json.load(open(sys.argv[1]))
for k in sys.argv[2:]:
    v = v[k]
print(v)" "$@"; }
stop() { echo "$2" > $O/STOP_$1; echo "stop: $2"; exit 3; }
for s in $SEEDS; do case "$s" in ''|*[!0-9]*) echo "seeds must be numbers" >&2; exit 1 ;; 0|1) echo "seeds 0 and 1 are PW-patch's runs" >&2; exit 1 ;; esac; done
(cd $PWC && sha256sum -c --quiet SHA256SUMS_stage0 SHA256SUMS_stage0_v2 SHA256SUMS_stage1_v2 SHA256SUMS_stage1_v3 SHA256SUMS_stage3_v3) || stop code "pw_patch sha256"
(cd $D && sha256sum -c --quiet SHA256SUMS_po_pw) || stop code "ptc_other SHA256SUMS_po_pw"
for f in host4_vtoken.npz host4_token_stats.npz PTC_s0_config.json host4_stage0_v2.json; do [ -e $IN/$f ] || stop inputs "$IN/$f is not here"; done
if [ ! -e $RUNS/stage0/stage0_v2.json ]; then
  [ -e $RUNS/stage0/STAGE0_DONE ] || bash $PWC/run_stage0.sh
  CUDA_VISIBLE_DEVICES= $PY -I $PWC/pw_stage0_v2.py
fi
[ "$(jget $RUNS/stage0/stage0_v2.json stop stop)" = "False" ] || stop stage0 "stage0_v2.json says stop (V-read-D or V-ref of this host)"
[ -e $O/vtoken_host.npz ] || $PY -I $D/po_pw.py vtoken-pick --out $O/vtoken_host.npz
[ -e $O/vtoken.json ] || { $PY -I $D/po_pw.py vtoken --host $O/vtoken_host.npz --ref $IN/host4_vtoken.npz --out $O/vtoken.json || true; }
[ "$(jget $O/vtoken.json passed)" = "True" ] || stop vtoken "V-token not passed (other/vtoken.json): make the tokens again; a second failure goes to Lab"
[ -e $O/stats.json ] || { $PY -I $D/po_pw.py stats --ref-stats $IN/host4_token_stats.npz --ref-config $IN/PTC_s0_config.json --out $O/stats.json || true; }
[ "$(jget $O/stats.json passed)" = "True" ] || stop stats "PW-patch's statistics not in place (other/stats.json)"
[ -e $O/vrepro.json ] || { CUDA_VISIBLE_DEVICES= $PY -I $D/po_pw.py vrepro --host $RUNS/stage0/stage0_v2.json --ref $IN/host4_stage0_v2.json --out $O/vrepro.json || true; }
[ "$(jget $O/vrepro.json passed)" = "True" ] || stop vrepro "V-repro not passed (other/vrepro.json)"
[ -e $O/bench.json ] || $PY -I $PWC/pw_train.py bench --batch $B --clip $T --tokens stored --out $O/bench.json --workers ${PW_WORKERS:-6} ${PO_BENCH_ARGS:-}
$PY -c "
import json, sys
r = json.load(open(sys.argv[1]))
sys.exit(0 if 'error' not in r and r.get('peak_gib') is not None and r['peak_gib'] <= 10.8 else 1)" $O/bench.json || stop bench "tier 2 does not fit this card (other/bench.json)"
echo "checks passed $(date -u +%FT%TZ): V-token, statistics, V-repro, bench"
status() {  # status <first_run_stopped|diverged> <seed> <dir>
  $PY - "$O/run_status_s$2.json" "$1" "$2" "$3" <<'PY'
import json, re, sys
from pathlib import Path
f, what, seed, d = sys.argv[1:5]
st = json.load(open(f)) if Path(f).exists() else {"diverged": [], "first_run_stopped": []}
e = {"arm": "PT-C", "seed": int(seed), "step": int(re.search(r"step (\d+)", (Path(d) / "NONFINITE").read_text()).group(1))}
if e not in st[what]:
    st[what].append(e)
    Path(f + ".tmp").write_text(json.dumps(st, indent=1) + "\n")
    Path(f + ".tmp").replace(f)
PY
}
for S in $SEEDS; do
  RUN=$TR/PTC_s$S
  RUN1=${RUN}_try1
  DIVERGED=0
  while true; do
    if [ -e $RUN/TRAIN_DONE ]; then echo "PT-C seed $S trained"; break; fi
    if [ -e $RUN/NONFINITE ]; then
      if [ -e $RUN1 ]; then status diverged $S $RUN; echo "PT-C seed $S stopped again: 학습 발산"; DIVERGED=1; break; fi
      mv $RUN $RUN1; [ -e $O/vrecipe_s$S.json ] && mv $O/vrecipe_s$S.json $O/vrecipe_s${S}_try1.json
      status first_run_stopped $S $RUN1; echo "PT-C seed $S first run stopped, moved to $RUN1; again from the start"
    fi
    if [ -e $O/vrecipe_s$S.json ] && [ "$(jget $O/vrecipe_s$S.json passed)" != "True" ]; then stop vrecipe_s$S "V-recipe of seed $S failed before (other/vrecipe_s$S.json)"; fi
    RES=""; [ -e $RUN/config.json ] && RES="--resume"
    echo "train PT-C seed $S $RES $(date -u +%FT%TZ)"
    $PY -I $PWC/pw_train.py train --kind PT --arm C --seed $S --batch $B --clip $T --tokens stored --out $RUN --workers ${PW_WORKERS:-6} $RES ${PO_TRAIN_ARGS:-} &
    pid=$!
    if [ ! -e $O/vrecipe_s$S.json ]; then
      until [ -e $RUN/config.json ] || ! kill -0 $pid 2>/dev/null; do sleep 5; done
      if [ -e $RUN/config.json ]; then
        vs=0; CUDA_VISIBLE_DEVICES= $PY -I $D/po_pw.py vrecipe --run $RUN --ref-config $IN/PTC_s0_config.json --out $O/vrecipe_s$S.json || vs=$?
        if [ $vs -ne 0 ]; then kill $pid 2>/dev/null || true; wait $pid || true; stop vrecipe_s$S "V-recipe of seed $S not passed (other/vrecipe_s$S.json); the training was stopped"; fi
      fi
    fi
    rc=0; wait $pid || rc=$?
    if [ $rc -ne 0 ] && [ ! -e $RUN/NONFINITE ]; then echo "PT-C seed $S failed (rc $rc): stop"; exit $rc; fi
  done
  [ -e $O/vrecipe_s$S.json ] || { CUDA_VISIBLE_DEVICES= $PY -I $D/po_pw.py vrecipe --run $RUN --ref-config $IN/PTC_s0_config.json --out $O/vrecipe_s$S.json || stop vrecipe_s$S "V-recipe of seed $S not passed"; }
  if [ $DIVERGED = 0 ] && [ ! -e $O/EVAL_DONE_s$S ]; then
    $PY -I $PWC/pw_eval_v2.py --run $RUN --out $RUNS/eval --bs ${PW_EVAL_BS:-8} ${PO_EVAL_ARGS:-}
    date -u +%FT%TZ > $O/EVAL_DONE_s$S
  fi
done
date -u +%FT%TZ > $O/PO_PW_DONE
echo "po pw done $(date -u +%FT%TZ)"
