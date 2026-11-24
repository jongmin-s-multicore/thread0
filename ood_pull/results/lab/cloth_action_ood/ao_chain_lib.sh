# Shared definitions of run_a0.sh ... run_a3.sh and run_a2_b03.sh (action-OOD test, design 20261112_cloth_action_ood, request CA5). Coder, 2026-11-12.
# Sourced after STAGE is set. It sets the output folders of the test (MS_OUT = runs/lab/cloth_action_ood, MS_RESULTS = results/lab/cloth_action_ood), reads the chain library of the
# multisize test (step, say, chain_init, chain_done, queue_job; markers <out>/<stage>/<STAGE>_DONE or _FAILED, steps.txt) and defines the settings of this test.
# Do not edit it while a chain runs: write a new file.
#   AO_KS       noise scales of the splits <size>_n<k>_test, e.g. 1,2,3 (k = 1 must be one of them). Default 1,3 (the Designer's choice, A0c); the stages after the generation take it from the data folder when it is not set.
#   AO_SIZES    sizes (default ind,a125)         AO_DATA  the data folder (default ${DATASET_DIR:-${DINO_WORK:?set DINO_WORK}/data}/cloth_sim_action_ood)
#   AO_COUNTS   episodes of single splits, e.g. ind_n1:100,ind_n3:200,a125_n1:100,a125_n3:300 (the default for AO_KS=1,3; the other splits have 100)
#   AO_GPU      GPU index of the GPU jobs in direct mode when neither MS_GPU nor the CUDA_VISIBLE_DEVICES of the queue is set (default 0)       AO_WORKERS  FleX workers of the generation (default 3)
#   AO_WAIT_S   a job waits up to this many seconds (default 3600) for free GPU memory and RAM before its precondition fails (AO_NEED_MB_GEN, AO_NEED_MB_EVAL, AO_RAM_GB_GEN 4, AO_RAM_GB_EVAL 8)
#   AO_SMOKE=1  small run of the whole chain (CPU, the splits n1..n3 are links to ind_test, one model, 2 episodes): needs MS_OUT, MS_RESULTS and AO_DATA set to scratch folders
#   MS_MODE (direct or queue), MS_GPU, MS_DEVICE (cuda or cpu), MS_MAX_EPS as in run_stage0.sh
ROOT=${DINO_WORK:?set DINO_WORK}
AO=$ROOT/results/lab/cloth_action_ood
export MS_OUT=${MS_OUT:-$ROOT/runs/lab/cloth_action_ood}
export MS_RESULTS=${MS_RESULTS:-$AO}
. $ROOT/results/lab/cloth_multisize/ms_chain_lib.sh
PYTORCH="$ROOT/envs/dino_wm/bin/python -B"     # numpy, torch, cv2 (the training environment) for the CPU steps
AO_SMOKE=${AO_SMOKE:-0}
AO_DATA=${AO_DATA:-${DATASET_DIR:-${DINO_WORK:?set DINO_WORK}/data}/cloth_sim_action_ood}
AO_SIZES=${AO_SIZES:-ind,a125}
AO_KS_GIVEN=${AO_KS:-}
norm_ks() { $PYTORCH -c "import sys; print(','.join(format(float(k), 'g') for k in sys.argv[1].split(',')))" "$1"; }
if [ -n "$AO_KS_GIVEN" ]; then
  AO_KS=$(norm_ks "$AO_KS_GIVEN") || { echo "AO_KS is not a comma list of numbers"; exit 2; }
elif ls -d $AO_DATA/ind_n*_test > /dev/null 2>&1; then   # evaluation and analysis: the scales that the data folder has
  AO_KS=$(ls -d $AO_DATA/ind_n*_test | sed 's/.*ind_n\(.*\)_test/\1/' | sort -g | paste -sd,)
else
  AO_KS=1,3   # the Designer's decision of 2026-11-12 18:03:22 UTC (A0c in the design): k = 3 only, n1 as the control
fi
# the design of 2026-11-12 18:03:22 UTC (A0c): k = 3 only, ind_n1 100, ind_n3 200, a125_n1 100, a125_n3 300 episodes. AO_COUNTS="ind_n1:100,ind_n3:200,..." sets the episodes of single splits (the others have 100).
if [ -z "${AO_COUNTS-}" ] && [ "$AO_KS" = "1,3" ] && [ "$AO_SIZES" = "ind,a125" ]; then AO_COUNTS="ind_n1:100,ind_n3:200,a125_n1:100,a125_n3:300"; fi
AO_COUNTS=${AO_COUNTS-}
AO_GPU=${AO_GPU:-0}; AO_WORKERS=${AO_WORKERS:-3}
. $AO/wait_resources.sh
AO_WAIT_S=${AO_WAIT_S:-3600}; AO_RAM_GB_GEN=${AO_RAM_GB_GEN:-4}; AO_RAM_GB_EVAL=${AO_RAM_GB_EVAL:-8}
# the GPU of the GPU jobs: MS_GPU, else the CUDA_VISIBLE_DEVICES that the lab queue gave, else AO_GPU (0)
export MS_GPU=${MS_GPU:-${CUDA_VISIBLE_DEVICES:-$AO_GPU}}
AO_NEED_MB_GEN=${AO_NEED_MB_GEN:-2500}; AO_NEED_MB_EVAL=${AO_NEED_MB_EVAL:-4000}
BASE=train_cloth_sim_h1f5
if [ "$AO_SMOKE" = 1 ]; then
  if [ "$MS_OUT" = "$ROOT/runs/lab/cloth_action_ood" ] || [ "$MS_RESULTS" = "$AO" ] || [ "$AO_DATA" = "${DATASET_DIR:-${DINO_WORK:?set DINO_WORK}/data}/cloth_sim_action_ood" ]; then
    echo "AO_SMOKE=1 needs MS_OUT, MS_RESULTS and AO_DATA set to scratch folders"; exit 2
  fi
  export MS_DEVICE=${MS_DEVICE:-cpu} MS_MAX_EPS=${MS_MAX_EPS:-2} CUDA_VISIBLE_DEVICES=
  AO_SIZES=ind; AO_KS=1,3; AO_COUNTS=
fi
DEV=${MS_DEVICE:-cuda}; MAXEPS=${MS_MAX_EPS:-0}
ks_list() { echo ${AO_KS//,/ }; }
splits_of() {  # splits_of <size> -> ind_n1,ind_n2,...
  local z=$1 k out=""; for k in $(ks_list); do out="$out,${z}_n$k"; done; echo ${out#,}
}
test_splits() {  # the names of the data splits of every size: ind_n1_test,ind_n2_test,...
  local z k out=""; for z in ${AO_SIZES//,/ }; do for k in $(ks_list); do out="$out,${z}_n${k}_test"; done; done; echo ${out#,}
}
gpu_free_mb() { gpu_free_mib "$@"; }
