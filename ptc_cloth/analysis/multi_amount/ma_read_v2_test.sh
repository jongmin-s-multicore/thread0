#!/bin/bash
# Analyst: synthetic tests of ma_read_v2.py (no real values). Usage: bash ma_read_v2_test.sh SCRATCH_DIR
# Cases: base (all pass), g3fail (PT-C G3 fails), declate (decoder V-decode after 03:00Z), tok (_tok files only), late (one PT-C multi file after 04:00Z),
# tokearly (_tok files, reading before 03:00Z); design 27: enczero (a200 P_EncDec 0 at 6 W1 steps), trainzero (a150 the same), rollzero (PT-C multi
# P_roll 0 at one a100 step). Expected verdicts are printed by the last python line and listed in the Analyst's message.
set -e
H=$(cd "$(dirname "$0")" && pwd); W=$1; mkdir -p "$W"; cd "$W"
P=$DINO_WORK/envs/dino_wm/bin/python
for m in base g3fail declate tok enczero trainzero rollzero; do rm -rf d_$m; CUDA_VISIBLE_DEVICES= $P -I $H/ma_read_v2_mk.py d_$m $m; touch -d '2026-12-09T02:30:00Z' d_$m/eval/*.npz
  CUDA_VISIBLE_DEVICES= $P -I $H/ma_read_v2.py d_$m o_$m.json --now 2026-12-09T04:30:00Z --draws 500; done
rm -rf d_late; CUDA_VISIBLE_DEVICES= $P -I $H/ma_read_v2_mk.py d_late base; touch -d '2026-12-09T02:30:00Z' d_late/eval/*.npz
touch -d '2026-12-09T04:10:00Z' d_late/eval/PTC_multi_e30.npz
CUDA_VISIBLE_DEVICES= $P -I $H/ma_read_v2.py d_late o_late.json --now 2026-12-09T04:30:00Z --draws 500
CUDA_VISIBLE_DEVICES= $P -I $H/ma_read_v2.py d_tok o_tokearly.json --now 2026-12-09T02:40:00Z --draws 500
python3 -c "
import json
for m in ['base','g3fail','declate','tok','late','tokearly','enczero','trainzero','rollzero']:
    R=json.load(open(f'o_{m}.json')); print(m, R.get('pixel_files'), R.get('row_state'), R['verdicts'], R.get('amounts_tool (27)'), R['record_problems'])"
