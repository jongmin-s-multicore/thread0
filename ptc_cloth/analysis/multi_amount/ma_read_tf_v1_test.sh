#!/bin/bash
# Analyst: synthetic tests of ma_read_tf_v1.py (no real values). Usage: bash ma_read_tf_v1_test.sh SCRATCH_DIR
# Expected: nomore: H-TF-sand multi and single 거짓 (다르지 않다), H-width-TF 참, 17 해당 없음; more_b: H-TF-sand (single) 참 with the b caveat only,
# 17 True; more_m: 참 with the m caveat only, 17 True; more_none: 참 without caveats, 17 False; tfgate: H-TF-sand (multi) and H-width-TF 읽지 않음
# (PT-C-TF multi 의 gate), 13 False; missing: 읽지 못함 (PT-C-TF … 없음), 13 읽지 못함; nomove: record problem (exit 3); pairmove: as nomore plus the
# pair m and the R-bar relative difference (pair files are not the same draws as the verdict files: the line is only written, not tested to be <= 1e-3).
set -u
H=$(cd "$(dirname "$0")" && pwd); W=$1; mkdir -p "$W"; cd "$W"
P=$DINO_WORK/envs/dino_wm/bin/python
for m in nomore more_b more_m more_none tfgate missing nomove pairmove; do rm -rf d_$m p_$m
  if [ $m = pairmove ]; then CUDA_VISIBLE_DEVICES= $P -I $H/ma_read_tf_v1_mk.py d_$m nomore p_$m; extra="--pair-move p_$m"
  else CUDA_VISIBLE_DEVICES= $P -I $H/ma_read_tf_v1_mk.py d_$m $m; extra=""; fi
  CUDA_VISIBLE_DEVICES= $P -I $H/ma_read_tf_v1.py d_$m o_$m.json $extra --draws 400 > /dev/null; echo "rc $m $?"; done
python3 -c "
import json
for m in ['nomore','more_b','more_m','more_none','tfgate','missing','nomove','pairmove']:
    R=json.load(open(f'o_{m}.json'))
    print('==', m, R['row_state'])
    print('  V', R['verdicts']); print('  S single', R['sentences'].get('H-TF-sand (single)')); print('  P', R['predictions']); print('  prob', R['record_problems'][:3])
R=json.load(open('o_pairmove.json')); print('pair m', {r: (v if isinstance(v,str) else {k: v[k] for k in ('R-bar a200 W1 relative difference to the verdict files','within 1e-3')}) for r,v in R['m (38.3)']['pair PT-C (39, 서술)'].items()})
R=json.load(open('o_more_b.json')); print('b more_b PTCTF_single a100', R['b (38.3)']['PTCTF_single']['a100'], 'PTC_single', R['b (38.3)']['PTC_single']['a100'])
R=json.load(open('o_more_m.json')); print('m more_m PTCTF_single a200', R['m (38.3)']['PT-C-TF']['PTCTF_single']['a200']); print('copy a200', R['copy (38.3, 서술)']['a200'])
"
