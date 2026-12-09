#!/bin/bash
# Analyst: branch tests of ldr_read_v6.py without any D2 seed-0 value. Usage: bash ldr_read_v6_test.sh SCRATCH_DIR
# A scratch RUNS tree links the existing evaluation files the Analyst has already read (seed 2 rows, PT-C seeds 0 and 2, DINO-WM) and puts other
# files in the D2 seed-0 slot:
#   same     D2_s0 <- PT-C s0 files (passes gate; vs PT-C s0 identical videos -> 다르지 않다 -> H-D2 거짓 with the seed-0 mark)
#   fail     D2_s0 <- D2 s2 files (gate S 0/5 -> H-D2 거짓 "두 seed 모두", H-D1, H-TF 가르지 못함)
#   d1       D2_s0 <- D1 s2 files (passes gate; rollout mark 가르지 못함 -> H-D2 거짓 stays with the narrative branch). The 더 따라간다 branch
#            (H-D2 가르지 못함, seeds split) is not reached by any existing file; it is checked by reading the code.
#   missing  no D2_s0 files -> 읽지 못함
#   diverged DIVERGED_D2_s0 marker -> H-D2 거짓 (학습 발산)
#   vpairno  --vpair with passed false -> 읽지 못함 (check: V-pair-D2s0)
# Prints only marks, verdicts, predictions and record problems (no values).
set -u
H=$(cd "$(dirname "$0")" && pwd); W=$1; mkdir -p "$W"; cd "$W"
M=$DINO_WORK; R=$M/runs
P=$M/envs/dino_wm/bin/python
mk() {  # $1 case dir, $2 source label for D2_s0 (or none)
  rm -rf $1; mkdir -p $1/ldr/pw/eval $1/ptc_other/pw/eval $1/ptc_other/pw/stage1 $1/ptc_other/pw/stage0 $1/pw_patch/combined/eval
  for f in $R/ldr/pw/eval/*_s2_e*_dec.npz; do ln -s $f $1/ldr/pw/eval/; done
  for f in v_code.json D1_s2_vkp.json D1_s2_vdec.json; do ln -s $R/ldr/pw/$f $1/ldr/pw/; done
  for f in $R/ldr/pw/run_status_*_s2.json; do [ -e "$f" ] && ln -s $f $1/ldr/pw/; done
  for f in $R/ptc_other/pw/eval/PTC_s2_e*_dec.npz; do ln -s $f $1/ptc_other/pw/eval/; done
  ln -s $R/ptc_other/pw/stage1/run_status_seed2.json $1/ptc_other/pw/stage1/
  ln -s $R/ptc_other/pw/stage0/dino_step60000.npz $1/ptc_other/pw/stage0/
  for f in $R/pw_patch/combined/eval/PTC_s0_e*_dec.npz; do ln -s $f $1/pw_patch/combined/eval/; done
  for k in 26 27 28 29 30; do
    case $2 in
      ptc0) ln -s $R/pw_patch/combined/eval/PTC_s0_e${k}_dec.npz $1/ldr/pw/eval/D2_s0_e${k}_dec.npz;;
      d2s2) ln -s $R/ldr/pw/eval/D2_s2_e${k}_dec.npz $1/ldr/pw/eval/D2_s0_e${k}_dec.npz;;
      d1s2) ln -s $R/ldr/pw/eval/D1_s2_e${k}_dec.npz $1/ldr/pw/eval/D2_s0_e${k}_dec.npz;;
    esac
  done
}
echo '{"passed": true}' > vp_yes.json; echo '{"passed": false}' > vp_no.json
mk c_same ptc0; mk c_fail d2s2; mk c_d1 d1s2; mk c_missing none; mk c_diverged ptc0; touch c_diverged/ldr/pw/DIVERGED_D2_s0; mk c_vpairno ptc0
for c in same fail d1 missing diverged vpairno; do vp=vp_yes.json; [ $c = vpairno ] && vp=vp_no.json
  CUDA_VISIBLE_DEVICES= $P -I $H/ldr_read_v6.py c_$c o_$c.json --vpair $vp --draws 300 > /dev/null; echo "rc $c $?"; done
python3 -c "
import json
for c in ['same','fail','d1','missing','diverged','vpairno']:
    R=json.load(open(f'o_{c}.json'))
    print('==', c, 'D2s0', {k: R['D2 seed 0'].get(k) for k in ('state','pass')}, 'roll mark', R['D2 seed 0 vs PT-C seed 0']['roll'].get('mark'))
    print('  V', R['verdicts (두 seed, 22.2)']); print('  S', R['sentences']); print('  P', R['predictions']); print('  prob', R['record_problems'])
    print('  seed2', R['seed 2 (version 5)']['verdicts'])
"
