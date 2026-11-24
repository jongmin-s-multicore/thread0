#!/bin/bash
# A1 of the action-OOD test (design 20261112_cloth_action_ood, 6 and 10; request CA5): generation of the test splits <size>_n<k>_test. Coder, 2026-11-12.
#   1a  seeds: the seeds the new splits can use (all attempts) do not overlap the seeds stored in cloth_sim (gen_dataset_ood.py --check_seeds)
#   1b  preconditions: A0 done (a0.json), the GPU (MS_GPU, else the CUDA_VISIBLE_DEVICES of the queue, else AO_GPU) has AO_NEED_MB_GEN MiB free and RAM AO_RAM_GB_GEN GB (a bounded wait of AO_WAIT_S s),
#       the existing cloth_sim listing and the hashes of the existing code files are recorded
#   1c  generation: one job (the queue job ao_gen, or directly) = AO_WORKERS FleX workers on one GPU, claim files, all k of one episode in one task (run_ao_gen_v1.sh)
#   1d  merge_meta.py (unchanged) -> <split>/metadata.pt            1e  verify_dataset.py (unchanged): videos, keys, 65 frames of 512x512, no problems
#   1f  check_ood_data.py: the episodes of every split, keys, VA4 (same seed, x0, attempts for the episodes that the splits of a size share), seed overlap 0, noise relation, preview of VA3
#       and of the clipped split of the M-out pairs -> values/a1_check.json
#   1g  the cloth_sim listing and the existing code files are unchanged
# AO_KS (the scales the Designer chose, A0c) defaults to 1,3. With AO_KS=1,3 the splits are ind_n1 100, ind_n3 200, a125_n1 100, a125_n3 300 episodes (AO_COUNTS).
# About 27 minutes with three workers (700 episodes, 0.43 episode/s).
# Every step is logged with its rc; steps.txt lists "<step> <rc> <seconds>"; the marker A1_DONE (or A1_FAILED) is in runs/lab/cloth_action_ood/a1/.
# usage: tmux new -d -s ao-a1 "env -i HOME=$HOME PATH=/usr/local/bin:/usr/bin:/bin LANG=C.UTF-8 AO_KS=1,3 AO_GPU=0 bash results/lab/cloth_action_ood/run_a1.sh 2>&1 | tee -a runs/lab/cloth_action_ood/a1.log"
#   (the GPU: AO_GPU=0 in direct mode, or MS_MODE=queue with the lab queue; AO_WORKERS=3)
STAGE=a1
. ${DINO_WORK:?set DINO_WORK}/results/lab/cloth_action_ood/ao_chain_lib.sh
chain_init
say "scales AO_KS=$AO_KS (given: ${AO_KS_GIVEN:-no, the default of the design A0c}), episodes per split AO_COUNTS=${AO_COUNTS:-100 each}, sizes $AO_SIZES, data folder $AO_DATA"
CODE=$ROOT/thread0/repro/cloth_sim; CHK=$DIR/check
SPLITS=$(test_splits | sed 's/_test//g'); SPLIT_DIRS=$(test_splits | tr ',' ' ')
GEN_ARGS="--sizes $AO_SIZES --ks $AO_KS --n 100${AO_COUNTS:+ --counts $AO_COUNTS}"
CODE_FILES="$CODE/actions.py $CODE/gen_dataset.py $CODE/merge_meta.py $CODE/verify_dataset.py $CODE/cloth_env.py $ROOT/thread0/repro/eval/cloth_size_eval.py $ROOT/thread0/repro/eval/cloth_size_eval2.py"
listing() { find ${DATASET_DIR:-${DINO_WORK:?set DINO_WORK}/data}/cloth_sim -maxdepth 2 -printf '%P %s %T@\n' 2>/dev/null | sort; }

seeds() {  # gen_dataset_ood.py imports cloth_env, which imports pyflex at the top: an empty module stands in on the CPU (the seed check does not simulate)
  $PYTORCH -c "import sys, types; sys.modules.setdefault('pyflex', types.ModuleType('pyflex')); sys.path.insert(0, '$CODE'); import gen_dataset_ood as G; sys.exit(G.main(sys.argv[1:]))" $AO_DATA --check_seeds $GEN_ARGS > $CHK/seeds.json 2> $CHK/seeds.err; local rc=$?; $PYTORCH -c "import json; d=json.load(open('$CHK/seeds.json')); print({k: d[k] for k in ('existing_seeds','candidate_seeds','candidate_overlap_with_existing','offsets')})"; return $rc; }
preconditions() {
  local ok=0
  [ -f $MS_RESULTS/a0.json ] || { say "a0.json is missing: run run_a0.sh first"; ok=1; }
  listing > $CHK/cloth_sim_listing_before.txt; sha256sum $CHK/cloth_sim_listing_before.txt | cut -c1-16; wc -l < $CHK/cloth_sim_listing_before.txt
  sha256sum $CODE_FILES > $CHK/existing_code_sha256_before.txt
  if [ "$AO_SMOKE" != 1 ]; then
    wait_resources "${MS_GPU%%,*}" $AO_NEED_MB_GEN $AO_RAM_GB_GEN || ok=1
    command -v ffmpeg > /dev/null || { say "ffmpeg is missing"; ok=1; }
  fi
  return $ok
}
generate() { MS_NEED_MB=$AO_NEED_MB_GEN queue_job ao_gen $DIR/gen.rc bash ${AO_GEN_WRAP:-$AO/run_ao_gen_v1.sh} $AO_DATA $AO_WORKERS $GEN_ARGS; }   # AO_GEN_WRAP: a test of the chain replaces the FleX job
merge() { cd $CODE && $PYTORCH merge_meta.py $AO_DATA $SPLIT_DIRS > $CHK/merge.log 2>&1; local rc=$?; tail -n 6 $CHK/merge.log; return $rc; }
verify() { cd $CODE && $PYTORCH verify_dataset.py $AO_DATA --splits $(echo $SPLIT_DIRS | tr ' ' ',') --ref ind_n1_test --workers 8 --out $CHK/verify.json > $CHK/verify.log 2>&1; local rc=$?; tail -n 3 $CHK/verify.log | cut -c1-300; return $rc; }
data_check() { $PYTORCH $AO/check_ood_data.py --root $AO_DATA --sizes $AO_SIZES --ks $AO_KS --counts "$AO_COUNTS" --out $MS_RESULTS/values/a1_check.json > $CHK/data_check.log 2>&1; local rc=$?; tail -n 5 $CHK/data_check.log; return $rc; }
unchanged() {
  listing > $CHK/cloth_sim_listing_after.txt
  cmp -s $CHK/cloth_sim_listing_before.txt $CHK/cloth_sim_listing_after.txt || { say "the cloth_sim listing changed"; return 1; }
  sha256sum -c --quiet $CHK/existing_code_sha256_before.txt || { say "an existing code file changed"; return 1; }
  say "cloth_sim listing and the seven existing code files are unchanged"
}
alias_data() {  # smoke only: the splits n1..n3 of ind are links to ind_test (the files of cloth_sim are read, not written)
  local k; mkdir -p $AO_DATA; for k in $(ks_list); do ln -sfn ${DATASET_DIR:-${DINO_WORK:?set DINO_WORK}/data}/cloth_sim/ind_test $AO_DATA/ind_n${k}_test; done; ls $AO_DATA
}

step 1a_seeds seeds
step 1b_preconditions preconditions
if [ "$AO_SMOKE" = 1 ]; then
  step 1c_alias_data_smoke alias_data
else
  step 1c_generate generate
  step 1d_merge merge
  step 1e_verify verify
  step 1f_data_check data_check
fi
step 1g_unchanged unchanged
chain_done
