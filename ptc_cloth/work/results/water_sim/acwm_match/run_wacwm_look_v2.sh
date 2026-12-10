#!/bin/bash
# run_wacwm_look_v2.sh: light search for the water scene (gen_wacwm_v4 --look, one process per setting; Coder0 2026-12-09).
# Default WA_LIGHT_DIRS starts with camera-side +z directions (0,5,3.5 and 0,5,2.5) so the front face of the water block reaches target B=218 without clipping.
# usage: CUDA_VISIBLE_DEVICES=0 WA_BASE_CONFIG=results/water_sim/acwm_match/wacwm_cfg_v4.json bash results/water_sim/acwm_match/run_wacwm_look_v2.sh
ROOT=${WA_ROOT:-$DINO_WORK}
OUT=${WA_OUT:-$ROOT/runs/water_sim/acwm_match}
HERE=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
BASE=${WA_BASE_CONFIG:-$HERE/wacwm_cfg_v4.json}
PYBIN=${WA_PY:-$ROOT/envs/dino_wm/bin/python}
mkdir -p "$OUT/look/cfg"
for d in ${WA_LIGHT_DIRS:-0,5,3.5 0,5,2.5 0.1,5,0.1 0,5,0.2 0,10,0}; do
  for f in ${WA_LIGHT_FOVS:-100 120 70 150}; do
    name=d${d//,/_}_f$f
    [ -e "$OUT/look/$name/look.json" ] && { echo "$name exists: skipped"; continue; }
    $PYBIN - "$BASE" "$OUT/look/cfg/$name.json" "$d" "$f" <<'PY'
import json, sys
base, out, d, f = sys.argv[1:]
cfg = json.load(open(base))
cfg.update(light_dir=[float(v) for v in d.split(",")], light_fov=float(f))
json.dump(cfg, open(out, "w"))
PY
    WA_CONFIG="$OUT/look/cfg/$name.json" WA_LOOK_OUT="$OUT/look/$name" bash "$HERE/run_gen_wacwm_v4.sh" look 2>&1 | tail -1
  done
done
