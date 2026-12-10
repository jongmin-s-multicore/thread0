#!/bin/bash
# run_wacwm_look.sh: the light search for the water scene (gen_wacwm_v3 --look, one process per setting; Coder0 2026-12-09). For every (light direction, light fov) of the lists it writes a config
# (WA_BASE_CONFIG with light_dir / light_fov), renders one 1.0x frame 0 and keeps look.json and the PNG in $WA_OUT/look/<name>/. The setting whose regions (background, floor band rows, three table
# regions, water) are all within 10 per channel of the ACWM frames (255 / 243, 243, 240: the original is flat) passes: "passed" true in look.json. Needs a GPU (CUDA_VISIBLE_DEVICES).
# usage: CUDA_VISIBLE_DEVICES=0 WA_BASE_CONFIG=results/water_sim/acwm_match/wacwm_cfg_v3.json bash results/water_sim/acwm_match/run_wacwm_look.sh
#   WA_LIGHT_DIRS ("0.1,5,0.1 0,5,0.2 0,10,0" : x,y,z), WA_LIGHT_FOVS ("70 100 120 150")
ROOT=${WA_ROOT:-$DINO_WORK}
OUT=${WA_OUT:-$ROOT/runs/water_sim/acwm_match}
HERE=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
BASE=${WA_BASE_CONFIG:-$HERE/wacwm_cfg_v3.json}
PYBIN=${WA_PY:-$ROOT/envs/dino_wm/bin/python}
mkdir -p "$OUT/look/cfg"
for d in ${WA_LIGHT_DIRS:-0.1,5,0.1 0,5,0.2 0,10,0}; do
  for f in ${WA_LIGHT_FOVS:-70 100 120 150}; do
    name=d${d//,/_}_f$f
    [ -e "$OUT/look/$name/look.json" ] && { echo "$name exists: skipped"; continue; }
    $PYBIN - "$BASE" "$OUT/look/cfg/$name.json" "$d" "$f" <<'PY'
import json, sys
base, out, d, f = sys.argv[1:]
cfg = json.load(open(base))
cfg.update(light_dir=[float(v) for v in d.split(",")], light_fov=float(f))
json.dump(cfg, open(out, "w"))
PY
    WA_CONFIG="$OUT/look/cfg/$name.json" WA_LOOK_OUT="$OUT/look/$name" bash "$HERE/run_gen_wacwm_v3.sh" look 2>&1 | tail -1
  done
done
