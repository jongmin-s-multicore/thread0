#!/bin/bash
# LDR on frozen DINOv2, PhyWorld row D1 on host1's RTX 3060 (after Push Sand and L0; design results/lab/design/20261208_ldr_dinov2/design.md 3.2, 3.5, 8,
# 9, 15.4, 15.5; Lab 2026-12-08; Coder 2026-12-08). PW-patch's trainer (passed, unchanged) through ldr_d1.py; host1 has the PhyWorld h5 and no token file,
# so the tokens are made from the frames during training (--tokens on-the-fly, design 8) unless LDR_D1_TOKENS=stored. Run by Hardware in tmux:
#   tmux new -d -s ldr-d1 'PW_ROOT=.. LH_ROOT=.. PW_DATA=.. PW_STORE=.. PW_RUNS=.. PW_TRAIN_RUNS=.. PW_PY=.. CUDA_VISIBLE_DEVICES=0 \
#     bash <code root>/results/ldr_dinov2/run_ldr_d1.sh 2 2>&1 | tee -a <log>'
# Argument: the seed (2, as D2). Paths: PW-patch's (pw_common), PW_PY; LDR_RUNS (default PW_ROOT/runs/ldr/pw).
# Steps (a step whose output exists is skipped; a failed check writes LDR_RUNS/STOP_<what> and stops, exit 3):
#   0 sha256: pw_patch SHA256SUMS_stage0, _stage0_v2, _stage1_v2, _stage1_v3, _stage3_v3; ldr_dinov2 SHA256SUMS_ldr_d2 and SHA256SUMS_ldr_d1
#   1 V-init-D1, V-gauss, V-sa (CPU) -> LDR_RUNS/d1_{vinit,vgauss,vsa}.json; all must pass
#   2 bench (D1, batch 4, clip 14, 500 steps, the token source) -> LDR_RUNS/bench_D1.json; a failed bench stops (STOP_bench_D1)
#   3 ldr_d1.py train --kind PT --arm D1 --seed S --batch 4 --clip 14 --tokens <source> -> PW_TRAIN_RUNS/D1_s<S>. A non-finite loss: the run moves to
#     D1_s<S>_try1 and starts again once; a second stop is 학습 발산 (LDR_RUNS/run_status_D1_s<S>.json, DIVERGED_D1_s<S>), PW-patch 3.5.
#     LDR_RUNS/TRAIN_DONE_D1_s<S> at the end. The evaluation is a later file.
set -euo pipefail
S=${1:?seed}
D=$(cd "$(dirname "$0")" && pwd)
PWC=${PO_PW_CODE:-$(cd "$D/../pw_patch" && pwd)}
PY=${PW_PY:-python}
R=${PW_ROOT:-${DINO_WORK:?set PW_ROOT or DINO_WORK}}
TR=${PW_TRAIN_RUNS:-$R/train_runs/pw_patch}
LR=${LDR_RUNS:-$R/runs/ldr/pw}
TOK=${LDR_D1_TOKENS:-on-the-fly}
mkdir -p $LR $TR
echo "ldr d1 start $(date -u +%FT%TZ) host $(hostname) GPU ${CUDA_VISIBLE_DEVICES:-none} seed $S tokens $TOK"
jget() { $PY -c "
import json, sys
v = json.load(open(sys.argv[1]))
for k in sys.argv[2:]:
    v = v[k]
print(v)" "$@"; }
stop() { echo "$2" > $LR/STOP_$1; echo "stop: $2"; exit 3; }
case "$S" in ''|*[!0-9]*) echo "seed must be a number" >&2; exit 1 ;; esac
case "$TOK" in stored|on-the-fly) ;; *) echo "LDR_D1_TOKENS is stored or on-the-fly" >&2; exit 1 ;; esac
(cd $PWC && sha256sum -c --quiet SHA256SUMS_stage0 SHA256SUMS_stage0_v2 SHA256SUMS_stage1_v2 SHA256SUMS_stage1_v3 SHA256SUMS_stage3_v3) || stop code "pw_patch sha256"
(cd $D && sha256sum -c --quiet SHA256SUMS_ldr_d2 SHA256SUMS_ldr_d1) || stop code "ldr_dinov2 SHA256SUMS_ldr_d2, SHA256SUMS_ldr_d1"
for c in vinit vgauss vsa; do
  f=$LR/d1_$c.json
  [ -e $f ] || { CUDA_VISIBLE_DEVICES= $PY -I $D/ldr_d1.py $c --out $f || true; }
  [ "$(jget $f passed)" = "True" ] || stop d1_$c "$c not passed ($f)"
done
[ -e $LR/bench_D1.json ] || $PY -I $D/ldr_d1.py dbench --tokens $TOK --steps ${LDR_BENCH_STEPS:-500} --out $LR/bench_D1.json --workers ${PW_WORKERS:-6} ${LDR_BENCH_ARGS:-} \
  || stop bench_D1 "the bench of D1 failed (e.g. out of memory): tier 2 does not run on this card; tell Lab"
echo "checks done $(date -u +%FT%TZ): V-init-D1, V-gauss, V-sa, bench"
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
L=D1_s$S
RUN=$TR/$L
RUN1=${RUN}_try1
DIV=0
while true; do
  if [ -e $RUN/TRAIN_DONE ]; then echo "$L trained"; break; fi
  if [ -e $RUN/NONFINITE ]; then
    if [ -e $RUN1 ]; then status diverged $L $RUN; echo "$L stopped again: 학습 발산"; DIV=1; break; fi
    mv $RUN $RUN1
    status first_run_stopped $L $RUN1; echo "$L first run stopped, moved to $RUN1; again from the start"
  fi
  RES=""; [ -e $RUN/config.json ] && RES="--resume"
  echo "train $L $RES $(date -u +%FT%TZ)"
  rc=0; $PY -I $D/ldr_d1.py train --kind PT --arm D1 --seed $S --batch 4 --clip 14 --tokens $TOK --out $RUN --workers ${PW_WORKERS:-6} $RES ${LDR_TRAIN_ARGS:-} || rc=$?
  if [ $rc -ne 0 ] && [ ! -e $RUN/NONFINITE ]; then echo "$L failed (rc $rc): stop"; exit $rc; fi
done
if [ $DIV = 1 ]; then date -u +%FT%TZ > $LR/DIVERGED_$L; else date -u +%FT%TZ > $LR/TRAIN_DONE_$L; fi
echo "ldr d1 done $(date -u +%FT%TZ)"
