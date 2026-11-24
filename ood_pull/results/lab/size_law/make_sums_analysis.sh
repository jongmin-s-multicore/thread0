#!/bin/bash
# the sha256 of the analysis files (README_analysis.md "Files"), written to SHA256SUMS_analysis.txt; run after the last edit
cd ${DINO_WORK:?set DINO_WORK}
sha256sum results/lab/size_law/ANALYSIS_SPEC.md results/lab/size_law/analyze_law.py results/lab/size_law/law_report.py results/lab/size_law/recompute_law_independent.py \
  results/lab/size_law/pairs_frame0_law.py results/lab/size_law/law_synth.py results/lab/size_law/run_values_law.sh results/lab/size_law/fig_frames_law.py \
  results/lab/size_law/make_sums_analysis.sh results/lab/size_law/README_analysis.md > results/lab/size_law/SHA256SUMS_analysis.txt
cat results/lab/size_law/SHA256SUMS_analysis.txt | cut -c1-16,65-
