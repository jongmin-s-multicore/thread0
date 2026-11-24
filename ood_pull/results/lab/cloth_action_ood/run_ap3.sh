#!/bin/bash
# A'3 of test A' (design 20261112_cloth_action_ood_prime, 7, 9 and 10; request CP3): values, tables and the independent recomputation. CPU, minutes. Coder, 2026-11-12.
#   3a  preconditions: the six parts of A'2 with rc 0 (AP_PARTS lists the parts: a test of the chain runs some), a0.json, values/ap1_check.json (VA6 is copied from it when it exists)
#   3b  analyze_ap.py on every eval/part_*.npz (mid4 seeds 0 and 3, part_mid4_b03, go into the separate field seed03_b) -> values/ap.json, tables_ap.md
#   3c  ap_recompute.py: the values of three run-checkpoints (the cases of AP_RECOMPUTE_CASES, default s0_e15 on ind, mid4_s1_e15 on a125, mid4_s2_e10 on ind) from the npz and the metadata with plain loops (it does not
#       call analyze_ap.py): rho and gamma of the cloth centre and of the blue ball with their intervals, the keep counts, the dropped blue pairs with the E1 ratio, the Real cloth step; compared with ap.json
#       (counts equal, values within 1e-9) -> values/recompute_ap.json
# Marker AP3_DONE (or AP3_FAILED) in runs/lab/cloth_action_ood_prime/ap3/. The verdict sentences are the Designer's: nothing here writes one.
# usage: tmux new -d -s ap-a3 "env -i HOME=$HOME PATH=/usr/local/bin:/usr/bin:/bin LANG=C.UTF-8 bash results/lab/cloth_action_ood/run_ap3.sh 2>&1 | tee -a runs/lab/cloth_action_ood_prime/ap3.log"
STAGE=ap3
. ${DINO_WORK:?set DINO_WORK}/results/lab/cloth_action_ood/ap_chain_lib.sh
chain_init
EVAL=$MS_OUT/eval; CHK=$DIR/check
PARTS=${AP_PARTS:-"ind_only ind_a026 ind_a248 ref mid4 mid4_b03"}
CASES=${AP_RECOMPUTE_CASES:-s0_e15:ind,mid4_s1_e15:a125,mid4_s2_e10:ind}
preconditions() {
  local ok=0 p
  for p in $PARTS; do [ "$(cat $EVAL/part_$p.rc 2>/dev/null)" = 0 ] && [ -f $EVAL/part_$p.npz ] || { say "part $p has no rc 0 or no npz"; ok=1; }; done
  [ -f $MS_RESULTS/a0.json ] || { say "a0.json missing"; ok=1; }
  [ -f $MS_RESULTS/values/ap1_check.json ] && say "values/ap1_check.json is there: VA6 is copied from it" || say "no values/ap1_check.json: VA6 stays empty"
  return $ok
}
analyze() {
  local files="" p; for p in $PARTS; do files="$files $EVAL/part_$p.npz"; done
  $PYTORCH $AP/analyze_ap.py --parts $files --out_dir $MS_RESULTS --a0 $MS_RESULTS/a0.json --data_root $AO_DATA --ap1_check $MS_RESULTS/values/ap1_check.json > $CHK/analyze_ap.log 2>&1; local rc=$?; tail -n 3 $CHK/analyze_ap.log | cut -c1-250; return $rc
}
recompute() { $PYTORCH $AP/ap_recompute.py --ap_json $MS_RESULTS/values/ap.json --parts_glob "$EVAL/part_*.npz" --data_root $AO_DATA --a0 $MS_RESULTS/a0.json --cases $CASES --out $MS_RESULTS/values/recompute_ap.json > $CHK/recompute.log 2>&1; local rc=$?; tail -n 4 $CHK/recompute.log | cut -c1-250; return $rc; }
step 3a_preconditions preconditions
step 3b_analyze analyze
step 3c_recompute recompute
chain_done
