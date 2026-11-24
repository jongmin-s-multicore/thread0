#!/bin/bash
# A'0 and A'1 of test A' (design 20261112_cloth_action_ood_prime, 6 and 10; request CP1): the seed checks and the generation of the splits <size>_n<k>_test in a new folder. Coder, 2026-11-12.
#   1a  seeds (A'0): gen_dataset_ood.py --check_seeds is run once for cloth_sim and once for the data of test A (--existing): the seeds the planned episodes can use (all attempts) overlap none of the seeds stored
#       there, the offsets are 44,000,000 (ind) and 45,000,000 (a125), the folders were read (ap_seed_expect.py)
#   1b  preconditions: a0.json, the generator of test A is unchanged (actions_ood.py and gen_dataset_ood.py have the hashes AP_GEN_SHA_*), the GPU (MS_GPU, else the CUDA_VISIBLE_DEVICES of the queue,
#       else AO_GPU) has AO_NEED_MB_GEN MiB free and RAM AO_RAM_GB_GEN GB (a bounded wait of AO_WAIT_S s), the listings of cloth_sim and of the data of test A and the hashes of the existing files are recorded
#   1c  generation: one job (the queue job ap_gen, or directly) = AO_WORKERS FleX workers on one GPU, claim files, all k of one episode in one task (run_ao_gen_v1.sh of test A, unchanged)
#       with --seed_base 40000000 --ks 1,3 --counts ind_n1:100,ind_n3:500,a125_n1:100,a125_n3:450 into AO_DATA (default ${DATASET_DIR:-${DINO_WORK:?set DINO_WORK}/data}/cloth_sim_action_ood_prime)
#   1d  merge_meta.py (unchanged) -> <split>/metadata.pt            1e  verify_dataset.py (unchanged): videos, keys, 65 frames of 512x512, no problems
#   1f  check_ood_data_ap.py: the episodes of every split, keys, VA4 (same seed, x0, attempts for the episodes that n1 and n3 share; the seeds against cloth_sim and the data of test A), the seed formula,
#       the noise relation and VA6 (the blue M-out pairs of the n3 splits at least 0.8 x expected: 836, 506.4, 520) -> values/ap1_check.json. A failed VA4 or VA6 makes this step rc 1: the chain stops before
#       the evaluation (design 10)
#   1g  the listings of cloth_sim and of the data of test A and the existing files are unchanged
# About 47 minutes with three workers (1,150 episodes; test A: 700 episodes in 1,730 s).
# Every step is logged with its rc; steps.txt lists "<step> <rc> <seconds>"; the marker AP1_DONE (or AP1_FAILED) is in runs/lab/cloth_action_ood_prime/ap1/.
# usage: tmux new -d -s ap-a1 "env -i HOME=$HOME PATH=/usr/local/bin:/usr/bin:/bin LANG=C.UTF-8 AO_GPU=0 bash results/lab/cloth_action_ood/run_ap1.sh 2>&1 | tee -a runs/lab/cloth_action_ood_prime/ap1.log"
#   (the GPU: AO_GPU=0 in direct mode, or MS_MODE=queue with the lab queue (job ap_gen); AO_WORKERS=3)
STAGE=ap1
. ${DINO_WORK:?set DINO_WORK}/results/lab/cloth_action_ood/ap_chain_lib.sh
chain_init
say "scales AO_KS=$AO_KS, episodes per split AO_COUNTS=${AO_COUNTS:-100 each}, sizes $AO_SIZES, seed base $AP_SEED_BASE, data folder $AO_DATA, seeds of $AP_OLD_DATA and $AP_PREV_DATA must not be used"
CODE=$ROOT/thread0/repro/cloth_sim; CHK=$DIR/check
SPLITS=$(test_splits | sed 's/_test//g'); SPLIT_DIRS=$(test_splits | tr ',' ' ')
GEN_ARGS="--sizes $AO_SIZES --ks $AO_KS --n 100${AO_COUNTS:+ --counts $AO_COUNTS} --seed_base $AP_SEED_BASE"
EXISTING_FILES="$CODE/actions.py $CODE/gen_dataset.py $CODE/merge_meta.py $CODE/verify_dataset.py $CODE/cloth_env.py $CODE/actions_ood.py $CODE/gen_dataset_ood.py
  $ROOT/thread0/repro/eval/cloth_size_eval.py $ROOT/thread0/repro/eval/cloth_size_eval2.py
  $AO/ao_lib.py $AO/analyze_a.py $AO/ao_chain_lib.sh $AO/wait_resources.sh $AO/run_ao_gen_v1.sh $AO/run_ao_eval_v1.sh $AO/eval_ood.py $AO/check_eval_a.py $AO/ca3_check.py $AO/a0.json"
listing() { find $AP_OLD_DATA -maxdepth 2 -printf '%P %s %T@\n' 2>/dev/null | sort; }
listing_a() { find $AP_PREV_DATA -maxdepth 2 -printf '%P %s %T@\n' 2>/dev/null | sort; }

seeds() {  # gen_dataset_ood.py imports cloth_env, which imports pyflex at the top: an empty module stands in on the CPU (the seed check does not simulate)
  local rc=0 name root
  for name in cloth_sim cloth_sim_action_ood; do
    case $name in cloth_sim) root=$AP_OLD_DATA ;; *) root=$AP_PREV_DATA ;; esac
    $PYTORCH -c "import sys, types; sys.modules.setdefault('pyflex', types.ModuleType('pyflex')); sys.path.insert(0, '$CODE'); import gen_dataset_ood as G; sys.exit(G.main(sys.argv[1:]))" $AO_DATA --check_seeds $GEN_ARGS --existing $root > $CHK/seeds_$name.json 2> $CHK/seeds_$name.err || { say "gen_dataset_ood.py --check_seeds --existing $root: rc $?"; rc=1; }
  done
  $PYTORCH $AO/ap_seed_expect.py $CHK/seeds_cloth_sim.json $CHK/seeds_cloth_sim_action_ood.json --sizes $AO_SIZES --ks $AO_KS --counts "$AO_COUNTS" --seed_base $AP_SEED_BASE --out $CHK/seeds_expect.json || rc=1
  return $rc
}
preconditions() {
  local ok=0
  [ -f $MS_RESULTS/a0.json ] || { say "a0.json is missing ($MS_RESULTS/a0.json)"; ok=1; }
  sha256sum $CODE/actions_ood.py | grep -q "^$AP_GEN_SHA_ACTIONS" || { say "actions_ood.py is not the generator of test A ($AP_GEN_SHA_ACTIONS...)"; ok=1; }
  sha256sum $CODE/gen_dataset_ood.py | grep -q "^$AP_GEN_SHA_GEN" || { say "gen_dataset_ood.py is not the generator of test A ($AP_GEN_SHA_GEN...)"; ok=1; }
  [ -d $AP_PREV_DATA ] || { say "the data of test A ($AP_PREV_DATA) is missing"; ok=1; }
  listing > $CHK/cloth_sim_listing_before.txt; listing_a > $CHK/test_a_listing_before.txt
  sha256sum $CHK/cloth_sim_listing_before.txt $CHK/test_a_listing_before.txt | cut -c1-16; wc -l < $CHK/cloth_sim_listing_before.txt; wc -l < $CHK/test_a_listing_before.txt
  sha256sum $EXISTING_FILES > $CHK/existing_files_sha256_before.txt
  wait_resources "${MS_GPU%%,*}" $AO_NEED_MB_GEN $AO_RAM_GB_GEN || ok=1
  command -v ffmpeg > /dev/null || { say "ffmpeg is missing"; ok=1; }
  return $ok
}
generate() { MS_NEED_MB=$AO_NEED_MB_GEN queue_job ap_gen $DIR/gen.rc bash ${AO_GEN_WRAP:-$AO/run_ao_gen_v1.sh} $AO_DATA $AO_WORKERS $GEN_ARGS; }   # AO_GEN_WRAP: a test of the chain replaces the FleX job
merge() { cd $CODE && $PYTORCH merge_meta.py $AO_DATA $SPLIT_DIRS > $CHK/merge.log 2>&1; local rc=$?; tail -n 6 $CHK/merge.log; return $rc; }
verify() { cd $CODE && $PYTORCH verify_dataset.py $AO_DATA --splits $(echo $SPLIT_DIRS | tr ' ' ',') --ref ind_n1_test --workers 8 --out $CHK/verify.json > $CHK/verify.log 2>&1; local rc=$?; tail -n 3 $CHK/verify.log | cut -c1-300; return $rc; }
data_check() {
  $PYTORCH $AO/check_ood_data_ap.py --root $AO_DATA --existing $AP_OLD_DATA --existing $AP_PREV_DATA --sizes $AO_SIZES --ks $AO_KS --counts "$AO_COUNTS" --seed_base $AP_SEED_BASE --va6_enforce ${AP_VA6_ENFORCE:-1} \
    --out $MS_RESULTS/values/ap1_check.json > $CHK/data_check.log 2>&1; local rc=$?; tail -n 12 $CHK/data_check.log | cut -c1-250; return $rc
}
unchanged() {
  listing > $CHK/cloth_sim_listing_after.txt; listing_a > $CHK/test_a_listing_after.txt
  cmp -s $CHK/cloth_sim_listing_before.txt $CHK/cloth_sim_listing_after.txt || { say "the cloth_sim listing changed"; return 1; }
  cmp -s $CHK/test_a_listing_before.txt $CHK/test_a_listing_after.txt || { say "the listing of the data of test A changed"; return 1; }
  sha256sum -c --quiet $CHK/existing_files_sha256_before.txt || { say "an existing file changed"; return 1; }
  say "the listings of cloth_sim and of the data of test A and the $(wc -l < $CHK/existing_files_sha256_before.txt) existing files are unchanged"
}

step 1a_seeds seeds
step 1b_preconditions preconditions
step 1c_generate generate
step 1d_merge merge
step 1e_verify verify
step 1f_data_check data_check
step 1g_unchanged unchanged
chain_done
