#!/bin/bash
# Analyst: synthetic tests of ma_read_v5.py (no real values). Usage: bash ma_read_v5_test.sh SCRATCH_DIR
# Cases: base (all pass), g3fail (PT-C G3 fails), declate (decoder V-decode after 03:00Z), tok (_tok files only), late (one PT-C multi file after 04:00Z),
# tokearly (_tok files, reading before 03:00Z); design 27: enczero (a200 P_EncDec 0 at 6 W1 steps), trainzero (a150 the same), rollzero (PT-C multi
# P_roll 0 at one a100 step in all five checkpoints); design 28-30: g1tool (a150 Enc-Dec 0.85 of Real), ordergate (PT-C G3 fails and a150 P_EncDec 0:
# gate is written before tool), rollone (PT-C multi P_roll 0 at one a100 step in one checkpoint: ∞ 1/9). Expected verdicts are printed by the last python line and listed in the Analyst's message.
set -e
H=$(cd "$(dirname "$0")" && pwd); W=$1; mkdir -p "$W"; cd "$W"
P=$DINO_WORK/envs/dino_wm/bin/python
for m in base g3fail declate tok enczero trainzero rollzero g1tool ordergate rollone vd1false v2ok v2late v2fail; do rm -rf d_$m; CUDA_VISIBLE_DEVICES= $P -I $H/ma_read_v5_mk.py d_$m $m; touch -d '2026-12-09T02:30:00Z' d_$m/eval/*.npz
  CUDA_VISIBLE_DEVICES= $P -I $H/ma_read_v5.py d_$m o_$m.json --now 2026-12-09T04:30:00Z --draws 500; done
rm -rf d_late; CUDA_VISIBLE_DEVICES= $P -I $H/ma_read_v5_mk.py d_late base; touch -d '2026-12-09T02:30:00Z' d_late/eval/*.npz
touch -d '2026-12-09T04:10:00Z' d_late/eval/PTC_multi_e30.npz
CUDA_VISIBLE_DEVICES= $P -I $H/ma_read_v5.py d_late o_late.json --now 2026-12-09T04:30:00Z --draws 500
CUDA_VISIBLE_DEVICES= $P -I $H/ma_read_v5.py d_tok o_tokearly.json --now 2026-12-09T02:40:00Z --draws 500
python3 -c "
import json
for m in ['base','g3fail','declate','tok','late','tokearly','enczero','trainzero','rollzero','g1tool','ordergate','rollone','vd1false','v2ok','v2late','v2fail']:
    R=json.load(open(f'o_{m}.json')); print(m, R.get('pixel_files'), R.get('row_state'), R['verdicts'], R.get('amounts_tool (27, 28)'), (R.get('e_a') or {}).get('PTC_multi', {}).get('a100'), R['record_problems'])"
# design 34 (v5): vd1false (first V-decode false, no v2), v2ok (v2 passed 02:30Z), v2late (v2 passed 03:20Z), v2fail (v2 false)
# design 31 (v4): g1tool cells by row role
python3 -c "
import json
R=json.load(open('o_g1tool.json'))
print('g1tool e_a a150', {r: R['e_a'][r]['a150'] for r in R['e_a']})
print('g1tool single PT-C vs DINO-WM a150', {w: R['comparisons']['single PT-C vs DINO-WM']['a150'][w]['mark'] for w in ('W1','W2','W3')})
print('g1tool H-width (PT-C) a150', {w: R['comparisons']['H-width (PT-C)']['a150'][w]['mark'] for w in ('W1','W2','W3')})"
