#!/bin/bash
# A3 of the action-OOD test (design 20261112_cloth_action_ood, 7, 9 and 10; request CA5): values, tables and the independent recomputation. CPU, minutes. Coder, 2026-11-12.
#   3a  preconditions: A2 done (the five parts with rc 0), a0.json
#   3b  analyze_a.py on every eval/*.npz (a part_mid4_b03.npz, when it exists, goes into the separate field seed03_b) -> values/a.json, tables_a.md
#   3c  ao_recompute.py: s_b(M-in), s_b(M-out), rho_b, gain_b(M-hi), gain_b(M-out), gamma_b and the pair counts of two run-checkpoints (s0_e15 on ind, mid4_s1_e15 on a125) from the npz and the metadata
#       with plain loops (it does not call analyze_a.py), compared with a.json (counts equal, values within 1e-9) -> recompute.json
# Marker A3_DONE (or A3_FAILED) in runs/lab/cloth_action_ood/a3/. The verdict sentences are the Designer's: nothing here writes one.
# usage: tmux new -d -s ao-a3 "env -i HOME=$HOME PATH=/usr/local/bin:/usr/bin:/bin LANG=C.UTF-8 bash results/lab/cloth_action_ood/run_a3.sh 2>&1 | tee -a runs/lab/cloth_action_ood/a3.log"
STAGE=a3
. ${DINO_WORK:?set DINO_WORK}/results/lab/cloth_action_ood/ao_chain_lib.sh
chain_init
EVAL=$MS_OUT/eval; CHK=$DIR/check
DATA_ARG=(--data_root $AO_DATA)
CASES=${AO_RECOMPUTE_CASES:-s0_e15:ind,mid4_s1_e15:a125}; [ "$AO_SMOKE" = 1 ] && CASES=s0_e15:ind
preconditions() {
  local ok=0 p
  for p in ind_only ind_a026 ind_a248 ref mid4; do [ "$AO_SMOKE" = 1 ] && p=smoke; [ "$(cat $EVAL/part_$p.rc 2>/dev/null)" = 0 ] && [ -f $EVAL/part_$p.npz ] || { say "part $p has no rc 0 or no npz"; ok=1; }; done
  [ -f $MS_RESULTS/a0.json ] || { say "a0.json missing"; ok=1; }
  [ -f $EVAL/part_mid4_b03.npz ] && say "part_mid4_b03.npz is there: its values go into seed03_b" || say "no part_mid4_b03.npz yet: seed03_b stays empty"
  return $ok
}
analyze() { $PYTORCH $AO/analyze_a.py --parts $EVAL/part_*.npz --out_dir $MS_RESULTS --a0 $MS_RESULTS/a0.json "${DATA_ARG[@]}" > $CHK/analyze_a.log 2>&1; local rc=$?; tail -n 3 $CHK/analyze_a.log | cut -c1-250; return $rc; }
recompute() { $PYTORCH $AO/ao_recompute.py --a_json $MS_RESULTS/values/a.json --parts_glob "$EVAL/part_*.npz" --data_root $AO_DATA --a0 $MS_RESULTS/a0.json --cases $CASES --out $MS_RESULTS/values/recompute.json > $CHK/recompute.log 2>&1; local rc=$?; tail -n 3 $CHK/recompute.log | cut -c1-250; return $rc; }
step 3a_preconditions preconditions
step 3b_analyze analyze
step 3c_recompute recompute
chain_done
