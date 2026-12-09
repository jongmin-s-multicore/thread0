#!/bin/bash
# LDR on frozen DINOv2, PhyWorld rows D2, D2-TF (and D2-raw when the card is free) on host2's RTX 3060, after PT-C seeds 2 and 3 of the other-datasets chain
# (design results/lab/design/20261208_ldr_dinov2/design.md 3.1, 3.3, 3.5, 9, 13.4, 15; Lab 2026-12-08; Coder 2026-12-08). The PW-patch store of host2 (its
# own tokens, host4's statistics: other-datasets run_po_pw.sh) and PW-patch's trainer (passed, unchanged) through ldr_d2.py. Run by Hardware in tmux:
#   tmux new -d -s ldr-pw 'PW_ROOT=.. LH_ROOT=.. PW_DATA=.. PW_STORE=.. PW_RUNS=.. PW_TRAIN_RUNS=.. PW_PY=.. CUDA_VISIBLE_DEVICES=0 \
#     bash <code root>/results/ldr_dinov2/run_ldr_pw.sh 2 D2 D2TF 2>&1 | tee -a <log>'
# Arguments: the seed (2: PT-C seed 2 is the pair), then the rows in order (D2, D2TF, D2raw).
# Paths: PW-patch's (pw_common), PW_PY; LDR_RUNS (default PW_ROOT/runs/ldr/pw) for this chain's files; LDR_D2_UNITS (default PW_ROOT/runs/ldr/d2_units.json).
# Steps (a step whose output exists is skipped; a failed check writes LDR_RUNS/STOP_<what> and stops, exit 3):
#   0 sha256: pw_patch SHA256SUMS_stage0, _stage0_v2, _stage1_v2, _stage1_v3, _stage3_v3; ldr_dinov2 SHA256SUMS_ldr_d2; PT-C seed S's config.json in
#     PW_TRAIN_RUNS/PTC_s<S> (V-recipe's reference; written by run_po_pw.sh on this host)
#   1 units (CPU): ldr_d2.py units --seed S -> LDR_D2_UNITS (15.2: A, kappa_0 = 0.3 A); must pass
#   2 V-init-D2, V-fd, V-tf (CPU) -> LDR_RUNS/{v_init,v_fd,v_tf}.json; all must pass
#   3 bench of the first row (the trained arm, batch 4, clip 14, 500 steps) -> LDR_RUNS/bench_<row>.json; a failed bench stops the chain (STOP_bench)
#   4 per row: ldr_d2.py train --kind PT --arm <row> --seed S --batch 4 --clip 14 --tokens stored -> PW_TRAIN_RUNS/<row>_s<S>. As soon as config.json is
#     written: V-recipe-D2 against PT-C seed S -> LDR_RUNS/vrecipe_<row>_s<S>.json; a failure stops the training and the chain. A non-finite loss: the run moves
#     to <row>_s<S>_try1 and starts again once; a second stop is 학습 발산 (LDR_RUNS/run_status_<row>_s<S>.json), the next row goes on (PW-patch 3.5).
#     LDR_RUNS/TRAIN_DONE_<row>_s<S> (or DIVERGED_<row>_s<S>) at the end of each row; LDR_RUNS/LDR_PW_TRAIN_DONE at the end. The evaluation is a later file.
set -euo pipefail
S=${1:?seed}
shift
ROWS=${*:-D2 D2TF}
D=$(cd "$(dirname "$0")" && pwd)
PWC=${PO_PW_CODE:-$(cd "$D/../pw_patch" && pwd)}
PY=${PW_PY:-python}
R=${PW_ROOT:-${DINO_WORK:?set PW_ROOT or DINO_WORK}}
TR=${PW_TRAIN_RUNS:-$R/train_runs/pw_patch}
LR=${LDR_RUNS:-$R/runs/ldr/pw}
export LDR_D2_UNITS=${LDR_D2_UNITS:-$R/runs/ldr/d2_units.json}
mkdir -p $LR $TR
echo "ldr pw start $(date -u +%FT%TZ) host $(hostname) GPU ${CUDA_VISIBLE_DEVICES:-none} seed $S rows $ROWS"
jget() { $PY -c "
import json, sys
v = json.load(open(sys.argv[1]))
for k in sys.argv[2:]:
    v = v[k]
print(v)" "$@"; }
stop() { echo "$2" > $LR/STOP_$1; echo "stop: $2"; exit 3; }
case "$S" in ''|*[!0-9]*) echo "seed must be a number" >&2; exit 1 ;; esac
for r in $ROWS; do case "$r" in D2|D2TF|D2raw) ;; *) echo "rows are D2, D2TF, D2raw" >&2; exit 1 ;; esac; done
(cd $PWC && sha256sum -c --quiet SHA256SUMS_stage0 SHA256SUMS_stage0_v2 SHA256SUMS_stage1_v2 SHA256SUMS_stage1_v3 SHA256SUMS_stage3_v3) || stop code "pw_patch sha256"
(cd $D && sha256sum -c --quiet SHA256SUMS_ldr_d2) || stop code "ldr_dinov2 SHA256SUMS_ldr_d2"
REF=$TR/PTC_s$S/config.json
[ -e $REF ] || stop inputs "$REF (PT-C seed $S, V-recipe's reference) is not here"
if [ ! -e $LDR_D2_UNITS ]; then CUDA_VISIBLE_DEVICES= $PY -I $D/ldr_d2.py units --seed $S --out $LDR_D2_UNITS ${LDR_UNITS_ARGS:-} || true; fi
[ "$(jget $LDR_D2_UNITS passed)" = "True" ] || stop units "d2_units.json not passed"
for c in vinit vfd vtf; do
  f=$LR/v_${c#v}.json
  [ -e $f ] || { CUDA_VISIBLE_DEVICES= $PY -I $D/ldr_d2.py $c --out $f ${LDR_CHECK_ARGS:-} || true; }
  [ "$(jget $f passed)" = "True" ] || stop $c "$c not passed ($f)"
done
FIRST=${ROWS%% *}
[ -e $LR/bench_$FIRST.json ] || $PY -I $D/ldr_d2.py dbench --arm $FIRST --steps ${LDR_BENCH_STEPS:-500} --out $LR/bench_$FIRST.json --workers ${PW_WORKERS:-6} ${LDR_BENCH_ARGS:-} \
  || stop bench "the bench of $FIRST failed (e.g. out of memory): tier 2 does not run on this card; tell Lab"
echo "checks done $(date -u +%FT%TZ): units, V-init-D2, V-fd, V-tf, bench"
status() {  # status <first_run_stopped|diverged> <label> <dir>
  $PY - "$LR/run_status_$2.json" "$1" "$2" "$3" <<'PY'
import json, re, sys
from pathlib import Path
f, what, label, d = sys.argv[1:5]
st = json.load(open(f)) if Path(f).exists() else {"diverged": [], "first_run_stopped": []}
e = {"run": label, "step": int(re.search(r"step (\d+)", (Path(d) / "NONFINITE").read_text()).group(1))}
if e not in st[what]:
    st[what].append(e)
    Path(f + ".tmp").write_text(json.dumps(st, indent=1) + "\n")
    Path(f + ".tmp").replace(f)
PY
}
for ROW in $ROWS; do
  L=${ROW}_s$S
  RUN=$TR/$L
  RUN1=${RUN}_try1
  DIV=0
  while true; do
    if [ -e $RUN/TRAIN_DONE ]; then echo "$L trained"; break; fi
    if [ -e $RUN/NONFINITE ]; then
      if [ -e $RUN1 ]; then status diverged $L $RUN; echo "$L stopped again: 학습 발산"; DIV=1; break; fi
      mv $RUN $RUN1; [ -e $LR/vrecipe_$L.json ] && mv $LR/vrecipe_$L.json $LR/vrecipe_${L}_try1.json
      status first_run_stopped $L $RUN1; echo "$L first run stopped, moved to $RUN1; again from the start"
    fi
    if [ -e $LR/vrecipe_$L.json ] && [ "$(jget $LR/vrecipe_$L.json passed)" != "True" ]; then stop vrecipe_$L "V-recipe of $L failed before"; fi
    RES=""; [ -e $RUN/config.json ] && RES="--resume"
    echo "train $L $RES $(date -u +%FT%TZ)"
    $PY -I $D/ldr_d2.py train --kind PT --arm $ROW --seed $S --batch 4 --clip 14 --tokens stored --out $RUN --workers ${PW_WORKERS:-6} $RES ${LDR_TRAIN_ARGS:-} &
    pid=$!
    if [ ! -e $LR/vrecipe_$L.json ]; then
      until [ -e $RUN/config.json ] || ! kill -0 $pid 2>/dev/null; do sleep 5; done
      if [ -e $RUN/config.json ]; then
        vs=0; CUDA_VISIBLE_DEVICES= $PY -I $D/ldr_d2.py vrecipe --run $RUN --ref-config $REF --out $LR/vrecipe_$L.json || vs=$?
        if [ $vs -ne 0 ]; then kill $pid 2>/dev/null || true; wait $pid || true; stop vrecipe_$L "V-recipe of $L not passed (vrecipe_$L.json); the training was stopped"; fi
      fi
    fi
    rc=0; wait $pid || rc=$?
    if [ $rc -ne 0 ] && [ ! -e $RUN/NONFINITE ]; then echo "$L failed (rc $rc): stop"; exit $rc; fi
  done
  if [ $DIV = 1 ]; then date -u +%FT%TZ > $LR/DIVERGED_$L; else date -u +%FT%TZ > $LR/TRAIN_DONE_$L; fi
done
date -u +%FT%TZ > $LR/LDR_PW_TRAIN_DONE
echo "ldr pw done $(date -u +%FT%TZ)"
