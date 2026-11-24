#!/bin/bash
# the sha256 of the CC1 and CC2 files (README.md "Files"), written to SHA256SUMS_cc12.txt; run after the last edit
cd ${DINO_WORK:?set DINO_WORK}
sha256sum thread0/repro/cloth_sim/cloth_env_ladder.py thread0/repro/cloth_sim/fit_ladder_s.py thread0/repro/cloth_sim/gen_ladder.py \
  results/lab/size_law/stage0_check.py results/lab/size_law/select_rungs.py results/lab/size_law/run_law_s0.sh results/lab/size_law/run_cc1_small.sh results/lab/size_law/check_pair_small.py \
  results/lab/size_law/test_gen_ladder_cpu.py results/lab/size_law/check_stage0_independence.py results/lab/size_law/run_law_s1_gen.sh results/lab/size_law/run_law_s1_check.sh results/lab/size_law/s1_check.py results/lab/size_law/README.md > results/lab/size_law/SHA256SUMS_cc12.txt
cat results/lab/size_law/SHA256SUMS_cc12.txt | cut -c1-16,65-
