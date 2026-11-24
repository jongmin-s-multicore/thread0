#!/bin/bash
# CC1 small check on the GPU (size conservation law test, design results/lab/design/20261119_size_conservation_law/design.md 11, CC1; Engineer's criteria "CC1 짝 (run)"). Coder [5749ca], 2026-11-19.
# One FleX job, about 3 minutes, GPU memory about 1.5 GB (one FleX process, a small cloth), nothing is written outside OUT.
#   1_seeds   gen_ladder.py --check_seeds: the seeds a full run can use against the seeds stored in cloth_sim and cloth_sim_action_ood (rc 1 on an overlap)
#   2_fit     fit_ladder_s.py for the candidate a020 with 3 episodes per evaluation and at most one step after the first correction (a test of the code path, not the fit of S0)
#   3_gen     gen_ladder.py: two episodes of a020 as pilot pairs (n1 and n3, every k in every attempt)
#   4_merge   gen_ladder.py --merge -> <split>/metadata.pt
#   5_verify  verify_dataset.py (cloth_sim, not changed): 65 frames of 512x512, keys, cloth pixels at frame 3
#   6_pair    check_pair_small.py: frame 0 of n1 and n3 is the same pixel for pixel in both episodes (max abs difference 0), the same x0, seed, size and attempt, other action seeds, noise scales 1 and 3
# The result is OUT/cc1_small.json ("pass" and the six rc) and OUT/pair_small.json; the marker OUT/CC1_SMALL_DONE ("<rc> <UTC>") is written last.
# The lab queue runs it with a clean environment (HOME, PATH, LANG), CUDA_VISIBLE_DEVICES set and the work root as the start folder:
#   bash results/lab/gpuq/submit.sh coder cc1_small 1500 0 bash ${DINO_WORK:?set DINO_WORK}/results/lab/size_law/run_cc1_small.sh
# (OUT can be changed with CC1_OUT; run it again after removing OUT or with another CC1_OUT: an existing OUT/data stops the job.)
ROOT=${DINO_WORK:?set DINO_WORK}
OUT=${CC1_OUT:-$ROOT/runs/lab/size_law/check/cc1_small}
CODE=$ROOT/thread0/repro/cloth_sim
CHK=$ROOT/results/lab/size_law
say() { echo "$(date -u +%FT%TZ) $*"; }
if [ -e "$OUT/data" ]; then say "$OUT/data exists: remove it or set CC1_OUT; nothing is started"; exit 2; fi
mkdir -p "$OUT" || exit 2
cd $ROOT/thread0 && source repro/env.sh > /dev/null 2>&1
export PYTHONPATH=$ROOT/tools/pyflex_cloth/PyFleX/bindings/build
export OMP_NUM_THREADS=1; unset DISPLAY
export EGL_GPU=${EGL_GPU:-${CUDA_VISIBLE_DEVICES%%,*}}
say "cc1_small start, CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-unset} EGL_GPU=$EGL_GPU, python $(which python)"
say "device: $(nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader 2>/dev/null | tr '\n' ';')"
say "code sha256: $(cd $CODE && sha256sum cloth_env_ladder.py fit_ladder_s.py gen_ladder.py cloth_env.py actions_ood.py | cut -c1-12 | tr '\n' ' ') $(cd $CHK && sha256sum check_pair_small.py | cut -c1-12)"
declare -A RC
run() {  # run <name> <command...>: the log is OUT/<name>.log, the rc is taken first
  local name=$1; shift
  "$@" > "$OUT/$name.log" 2>&1
  local rc=$?
  RC[$name]=$rc
  say "$name rc $rc"
  tail -n 3 "$OUT/$name.log" | cut -c1-240
  return $rc
}
run 1_seeds python $CODE/gen_ladder.py $OUT/data --units a020:pilot:2:1+3 --check_seeds
run 2_fit python $CODE/fit_ladder_s.py $OUT/scales_a020.json --names a020 --n 3 --max_iter 1
run 3_gen python $CODE/gen_ladder.py $OUT/data --units a020:pilot:2:1+3 --scales $OUT/scales_a020.json --name c1
run 4_merge python $CODE/gen_ladder.py $OUT/data --units a020:pilot:2:1+3 --merge
run 5_verify python $CODE/verify_dataset.py $OUT/data --splits a020_pilot_n1,a020_pilot_n3 --ref a020_pilot_n1 --workers 2 --out $OUT/verify.json
run 6_pair python $CHK/check_pair_small.py $OUT/data a020 $OUT/pair_small.json
rc=0
for k in 1_seeds 2_fit 3_gen 4_merge 5_verify 6_pair; do [ "${RC[$k]:-9}" = 0 ] || rc=1; done
python - <<EOF
import json
json.dump({"made_by": "run_cc1_small.sh", "rc": {k: v for k, v in sorted({$(for k in "${!RC[@]}"; do printf '"%s": %s, ' "$k" "${RC[$k]}"; done)}.items())}, "pass": $([ $rc = 0 ] && echo True || echo False), "out": "$OUT"}, open("$OUT/cc1_small.json", "w"), indent=1)
EOF
echo "$rc $(date -u +%FT%TZ)" > "$OUT/CC1_SMALL_DONE"
say "cc1_small end rc $rc"
exit $rc
