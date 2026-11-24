# Shared definitions of run_ap1.sh, run_ap2.sh and run_ap3.sh (test A', design results/lab/design/20261112_cloth_action_ood_prime/design.md; request CP1-CP3). Coder, 2026-11-12.
# Sourced after STAGE is set. Test A' uses the chain library of test A (ao_chain_lib.sh: step, say, chain_init, chain_done, queue_job, wait_resources, the checkpoint names) with its own folders and settings:
#   MS_OUT        runs/lab/cloth_action_ood_prime   (stage folders ap1, ap2, ap3 with steps.txt, check/ and the markers AP1_DONE / AP1_FAILED, ...; eval/ holds the parts)
#   MS_RESULTS    results/lab/cloth_action_ood      (new names: values/ap1_check.json, values/ap2_check.json, values/ap.json, tables_ap.md, values/recompute_ap.json; the files of test A are not touched)
#   AO_DATA       ${DATASET_DIR:-${DINO_WORK:?set DINO_WORK}/data}/cloth_sim_action_ood_prime
#   AO_KS 1,3     AO_COUNTS ind_n1:100,ind_n3:500,a125_n1:100,a125_n3:450 (design 6)       AP_SEED_BASE 40000000 (design 6)
#   AP_PREV_DATA  ${DATASET_DIR:-${DINO_WORK:?set DINO_WORK}/data}/cloth_sim_action_ood (the data of test A: its seeds must not be used)      AP_OLD_DATA  ${DATASET_DIR:-${DINO_WORK:?set DINO_WORK}/data}/cloth_sim
#   AP_GEN_SHA_ACTIONS, AP_GEN_SHA_GEN  prefixes of the sha256 of actions_ood.py and gen_dataset_ood.py: the generator of test A, not changed (design 6; the values of the record of test A)
# The other settings (AO_GPU, AO_WORKERS, AO_WAIT_S, AO_NEED_MB_*, AO_RAM_GB_*, MS_MODE, MS_GPU, MS_DEVICE, MS_MAX_EPS, AO_GEN_WRAP, AO_EVAL_WRAP) are those of ao_chain_lib.sh and the chains of test A.
# Do not edit it while a chain runs: write a new file.
ROOT=${DINO_WORK:?set DINO_WORK}
export MS_OUT=${MS_OUT:-$ROOT/runs/lab/cloth_action_ood_prime}
AO_DATA=${AO_DATA:-${DATASET_DIR:-${DINO_WORK:?set DINO_WORK}/data}/cloth_sim_action_ood_prime}
AO_KS=${AO_KS:-1,3}
AO_COUNTS=${AO_COUNTS-ind_n1:100,ind_n3:500,a125_n1:100,a125_n3:450}
. $ROOT/results/lab/cloth_action_ood/ao_chain_lib.sh
AP=$AO
AP_SEED_BASE=${AP_SEED_BASE:-40000000}
AP_OLD_DATA=${AP_OLD_DATA:-${DATASET_DIR:-${DINO_WORK:?set DINO_WORK}/data}/cloth_sim}
AP_PREV_DATA=${AP_PREV_DATA:-${DATASET_DIR:-${DINO_WORK:?set DINO_WORK}/data}/cloth_sim_action_ood}
AP_GEN_SHA_ACTIONS=${AP_GEN_SHA_ACTIONS:-29d7c136}
AP_GEN_SHA_GEN=${AP_GEN_SHA_GEN:-1e92bb51}
if [ "$AO_SMOKE" = 1 ]; then
  echo "AO_SMOKE is not offered by the chains of test A' (the stand-ins are AO_GEN_WRAP and AO_EVAL_WRAP, with MS_OUT, MS_RESULTS and AO_DATA in scratch folders)"; exit 2
fi
