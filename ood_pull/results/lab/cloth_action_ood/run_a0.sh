#!/bin/bash
# A0 of the action-OOD test (design 20261112_cloth_action_ood, 10; request CA5). CPU only, seconds. Coder, 2026-11-12.
#   0a  the self tests of a0.py and of the analysis (analyze_a.py --selftest: synthetic parts with known answers)
#   0b  a0.py: training ranges, the choice of the noise scale k (A0a), s(M-in) and N_s (A0b) -> results/lab/cloth_action_ood/a0.json, a0_tables.md
#   0c  ca1_checks.py: the checks of the sampler and the generator (fake simulator) -> ca1_checks.json
# Every step is logged with its rc; steps.txt lists "<step> <rc> <seconds>"; the marker A0_DONE (or A0_FAILED) is in runs/lab/cloth_action_ood/a0/.
# usage: tmux new -d -s ao-a0 "env -i HOME=$HOME PATH=/usr/local/bin:/usr/bin:/bin LANG=C.UTF-8 bash results/lab/cloth_action_ood/run_a0.sh 2>&1 | tee -a runs/lab/cloth_action_ood/a0.log"
STAGE=a0
. ${DINO_WORK:?set DINO_WORK}/results/lab/cloth_action_ood/ao_chain_lib.sh
chain_init
selftests() { $PYTORCH $AO/a0.py --selftest > $DIR/check/a0_selftest.log 2>&1 && $PYTORCH $AO/analyze_a.py --selftest > $DIR/check/analyze_selftest.log 2>&1; local rc=$?; tail -n 1 $DIR/check/analyze_selftest.log; return $rc; }
a0() { $PYTORCH $AO/a0.py --out $MS_RESULTS/a0.json 2>&1 | tee $DIR/check/a0.log | tail -n 4 | cut -c1-300; return ${PIPESTATUS[0]}; }
ca1() { $PYTORCH $AO/ca1_checks.py --out $MS_RESULTS/ca1_checks.json > $DIR/check/ca1_checks.log 2>&1; local rc=$?; tail -n 1 $DIR/check/ca1_checks.log; return $rc; }
step 0a_selftests selftests
step 0b_a0 a0
step 0c_ca1_checks ca1
chain_done
