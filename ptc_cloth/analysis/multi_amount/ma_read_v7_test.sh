#!/bin/bash
# Analyst: synthetic tests of ma_read_v7.py (no real values). Usage: bash ma_read_v7_test.sh SCRATCH_DIR
# Expected (design 36.2): base: H-width both 참, H-model 거짓 or 가르지 못함 by the synthetic gap (PT-C multi 0.85 vs DINO-WM multi 0.80: D 0.05);
# cancel: H-model a200 W1 가르지 못함 (per-seed differences +-0.12 although D is near 0); s1gate: H-width (PT-C) and H-model carry "PT-C multi 의 seed 1 은 gate" and are read from seed 0 of PT-C multi; split: H-width (PT-C) 가르지 못함 by the seed condition (seed 1 multi 0.32 < single 0.35); H-width (DINO-WM) stays 참 (0.32 > single 0.30)
# ; same: H-model 다르지 않다 -> 거짓; missing: DINO-WM verdicts 읽지 못함 (seed 1 없음); metaseed: record problem (exit 3);
# water: verdicts as base with the water sentence, clip median 0.2; v1fail: 읽지 못함 (V-decode); glong: W3 of DINO-WM verdicts read from seed 0 with
# the G-long note; nometa (v7, design 37): water meta without decoder.vdecode, vdecode.json passed -> decoder done, verdicts as water; bothgate: PT-C verdicts 읽지 않음 (PT-C multi 의 gate).
set -u
H=$(cd "$(dirname "$0")" && pwd); W=$1; mkdir -p "$W"; cd "$W"
P=$DINO_WORK/envs/dino_wm/bin/python
for m in base s1gate split same cancel missing metaseed water v1fail nometa glong bothgate; do rm -rf r_$m; CUDA_VISIBLE_DEVICES= $P -I $H/ma_read_v7_mk.py r_$m $m
  env=sand; case $m in water|v1fail|nometa) env=water;; esac
  CUDA_VISIBLE_DEVICES= $P -I $H/ma_read_v7.py o_$m.json --seed0 r_$m/s0 --seed1 r_$m/s1 --env $env --draws 400; echo "rc $m $?"; done
python3 -c "
import json
for m in ['base','s1gate','split','same','cancel','missing','metaseed','water','v1fail','nometa','glong','bothgate']:
    R=json.load(open(f'o_{m}.json'))
    print('==', m, R['row_state'], R['meta_notes']['decoder']['state'] if 'meta_notes' in R else None)
    print('  V', R['verdicts']); print('  P', R['predictions']); print('  prob', R['record_problems'])
    c=R.get('comparisons',{}).get('H-width (DINO-WM)',{}).get('a200',{})
    print('  HwD a200', {w: (round(c[w]['D'],3) if 'D' in c[w] else None, c[w]['mark'], c[w].get('notes')) for w in c})
    c=R.get('comparisons',{}).get('H-width (PT-C)',{}).get('a200',{})
    print('  HwP a200 W1', c.get('W1',{}).get('mark'), c.get('W1',{}).get('seeds_X'), c.get('W1',{}).get('notes'))
print(json.load(open('o_water.json'))['clip_median']['a200'])
c=json.load(open('o_cancel.json'))['comparisons']['H-model']['a200']['W1']; print('cancel', round(c['D'],3), round(c['lo'],3), round(c['hi'],3), c['mark'], {k: round(v['D'],3) for k,v in c['per_seed (서술)'].items()})
c=json.load(open('o_split.json'))['comparisons']['H-width (PT-C)']['a200']['W1']; print('split', round(c['D'],3), round(c['lo'],3), c['mark'], c['seeds_X'], c['seeds_Y'])
print(json.load(open('o_s1gate.json'))['sentences']['H-width (PT-C)'])
print(json.load(open('o_water.json'))['sentences']['H-model'])
print('nometa decoder', json.load(open('o_nometa.json'))['meta_notes']['decoder'])
print('water decoder', json.load(open('o_water.json'))['meta_notes']['decoder'])
"
