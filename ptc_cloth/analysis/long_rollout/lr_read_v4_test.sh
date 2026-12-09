#!/bin/bash
# Analyst: test of lr_read_v4.py design-17 block (no new values). Usage: bash lr_read_v4_test.sh SCRATCH_DIR
# Case 1 (real): the real runs/long_rollout (R1_s1, R1_s2 absent) -> output equals version 3 except the new "R1 (17, 서술)" key; R1 seed 0 only.
# Case 2 (three): a scratch RUNS of symlinks with R1_s1.npz and R1_s2.npz pointing to R1_s0.npz -> three kept seeds where seed 0 passes G-long,
#   marks against C and B, the bias note, "표시 없음" where C's window is not read.
set -e
ROOT=$DINO_WORK; H=$(cd "$(dirname "$0")" && pwd); W=$1; rm -rf "$W"; mkdir -p "$W/runs/eval"; cd "$ROOT"
P=$ROOT/envs/dino_wm/bin/python; G=results/lab/analysis/ptc_mechanism/pm_r1seeds_20261209T015017Z.json
CUDA_VISIBLE_DEVICES= $P -I $H/lr_read_v4.py runs/long_rollout data_ssd/long_rollout $W/o_real.json --r1-gate $G
for f in runs/long_rollout/eval/*.npz; do ln -s "$(realpath $f)" "$W/runs/eval/"; done
for f in prep.json prep_clip_v2.json; do ln -s "$(realpath runs/long_rollout/$f)" "$W/runs/$f"; done
ln -s "$(realpath runs/long_rollout/eval/R1_s0.npz)" "$W/runs/eval/R1_s1.npz"; ln -s "$(realpath runs/long_rollout/eval/R1_s0.npz)" "$W/runs/eval/R1_s2.npz"
CUDA_VISIBLE_DEVICES= $P -I $H/lr_read_v4.py "$W/runs" data_ssd/long_rollout $W/o_three.json --r1-gate $G --draws 500 --now 2026-12-09T03:00:00Z
python3 - "$W" <<'PY'
import json,sys
W=sys.argv[1]
R=json.load(open(f'{W}/o_real.json')); O=json.load(open('results/lab/analysis/long_rollout/lr_read_20261208T163753Z.json'))
print('real: keys differing from v3 output:', sorted(k for k in set(R)|set(O) if k not in ('meta','inputs_sha256') and R.get(k)!=O.get(k)))
print('real seed state:', R['R1 (17, 서술)']['seed state'])
T=json.load(open(f'{W}/o_three.json'))['R1 (17, 서술)']
for s,w in (('a420','W1'),('a420','W2'),('a420','W3')):
    x=T['rows'][s][w]; print(s,w,x.get('kept seeds'),x.get('tag'),{k:x[k]['mark'] for k in ('C - R1','B - R1') if k in x})
PY
