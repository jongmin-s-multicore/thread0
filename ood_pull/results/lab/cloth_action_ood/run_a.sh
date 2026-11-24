#!/bin/bash
# The whole action-OOD chain as one job (Hardware's request of 2026-11-12: one command for the lab queue): A0, A1, A2, A3 one after the other, each stage with its own steps.txt, rc lines and marker
# (runs/lab/cloth_action_ood/<stage>/). It stops at the first stage that fails and writes the marker runs/lab/cloth_action_ood/A_DONE (or A_FAILED, with the stage). CA6 (run_a2_b03.sh) is not in it: it needs the
# training and evaluation of test B and is run afterwards. The stages are also run apart (run_a0.sh ... run_a3.sh); a stage that is done is left out by AO_FROM=<a1|a2|a3> (default: a1 when A0 is done, else a0).
# usage: bash results/lab/cloth_action_ood/run_a.sh        (the lab queue: HOME, PATH, LANG, CUDA_VISIBLE_DEVICES; the scales and episodes of the design A0c are the defaults; GPU 0)
ROOT=${DINO_WORK:?set DINO_WORK}
AO=$ROOT/results/lab/cloth_action_ood
OUT=${MS_OUT:-$ROOT/runs/lab/cloth_action_ood}
mkdir -p $OUT
rm -f $OUT/A_DONE $OUT/A_FAILED
# A0 is done (runs/lab/cloth_action_ood/a0/A0_DONE and a0.json) and the Designer and the Engineer cite the hash of a0.json: the chain starts at a1 then. AO_FROM=a0 runs A0 again (the numbers are the same, a0.json gets a new time stamp).
if [ -z "${AO_FROM:-}" ]; then if [ -f $OUT/a0/A0_DONE ] && [ -f $AO/a0.json ]; then FROM=a1; else FROM=a0; fi; else FROM=$AO_FROM; fi
run=0
for st in a0 a1 a2 a3; do
  [ "$st" = "$FROM" ] && run=1
  [ $run = 1 ] || { echo "[$(date -u +%FT%TZ)] stage $st left out (AO_FROM=$FROM)"; continue; }
  echo "[$(date -u +%FT%TZ)] stage $st start"
  bash $AO/run_$st.sh; rc=$?
  echo "[$(date -u +%FT%TZ)] stage $st rc=$rc"
  [ $rc = 0 ] || { echo "$st rc=$rc $(date -u +%FT%TZ)" > $OUT/A_FAILED; exit $rc; }
done
echo "$(date -u +%FT%TZ) stages $FROM..a3 all rc 0" > $OUT/A_DONE
echo "[$(date -u +%FT%TZ)] A DONE"
