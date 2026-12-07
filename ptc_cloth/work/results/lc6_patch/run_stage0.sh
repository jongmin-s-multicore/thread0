#!/bin/bash
# LC6-patch Stage 0 (design 8; Coder 2026-11-30), whole chain on one GPU (dino_wm env, cwd thread0-clothsize). No arm is trained.
#   tmux new -d -s lc6p-s0 'CUDA_VISIBLE_DEVICES=<GPU> bash $DINO_WORK/results/lc6_patch/run_stage0.sh 2>&1 | tee -a $DINO_WORK/runs/lc6_patch/stage0/run.log'
# Steps (a step whose output exists is skipped; the chain can be started again):
#   (1) token cache: results/lab/fixed_token/train_cloth.py cache <LC6P_CACHE> (unchanged; GPU, about 37 GB on data_ssd)
#   (2) statistics (lc6p_stats.py stats, CPU) and the V-cache sample (lc6p_stats.py vcache, GPU)
#   (3) evaluation-set tokens (lc6p_evaltok.py, GPU)
#   (4) the decoder pair D_0, D_1 (lc6p_decoder.py, GPU, 40,000 steps each)
#   (5) V-read-D (lc6p_vread.py), (6) DINO-WM all9-lr at c = 4 with both decoders (lc6p_dino_eval.py), (7) the Stage 0 report (lc6p_stage0.py, CPU)
# The DINO-WM all9-lr row should run on the card kind of LC's dino_all9lr.npz (RTX 3090 Ti = GPU 0) for its z_real check to be bit equal; elsewhere the check gives
# the largest difference. Env: LC6P_CACHE, LC6P_STATS, LC6P_EVTOK, LC6P_DEC, LC6P_RUNS (paths), LC6P_DEVICE (cuda), LC6P_WORKERS; tests: LC6P_CACHE_ARGS,
# LC6P_TEST_ARGS (--max_eps N), LC6P_DEC_ARGS (--steps N --max_eps N), LC6P_DINO_ARGS (--models N).
set -euo pipefail
R=${LP_ROOT:-${DINO_WORK:?set LP_ROOT or DINO_WORK}}
D=$R/results/lc6_patch
CACHE=${LC6P_CACHE:-$R/data_ssd/lc6_patch/cache}
RUNS=${LC6P_RUNS:-$R/runs/lc6_patch}
DEC=${LC6P_DEC:-$R/train_runs/lc6_patch/decoders}
EVTOK=${LC6P_EVTOK:-$R/data_ssd/lc6_patch/evaltok}
STATS=${LC6P_STATS:-$R/data_ssd/lc6_patch/token_stats.npz}
DV="--device ${LC6P_DEVICE:-cuda}"
mkdir -p $RUNS/stage0 $(dirname $CACHE)
echo "lc6p stage0 start $(date -u +%FT%TZ) GPU ${CUDA_VISIBLE_DEVICES:-none}"
cd $R/thread0-clothsize
set +u; source repro/env.sh; set -u
[ -f $CACHE/CACHE_DONE ] || python $R/results/lab/fixed_token/train_cloth.py cache $CACHE $DV --workers ${LC6P_WORKERS:-8} ${LC6P_CACHE_ARGS:-}
[ -f $STATS ] || CUDA_VISIBLE_DEVICES= python $D/lc6p_stats.py stats
[ -f $RUNS/stage0/v_cache.json ] || python $D/lc6p_stats.py vcache $DV --out $RUNS/stage0/v_cache.json
[ -f $EVTOK/index.json ] || python $D/lc6p_evaltok.py $DV --workers ${LC6P_WORKERS:-4} ${LC6P_TEST_ARGS:-}
for p in 0 1; do
  [ -f $DEC/D$p/decoder.pt ] || python $D/lc6p_decoder.py --parity $p $DV --workers ${LC6P_WORKERS:-6} ${LC6P_DEC_ARGS:-}
done
[ -f $RUNS/stage0/vread.json ] || python $D/lc6p_vread.py $DV --workers ${LC6P_WORKERS:-8} ${LC6P_TEST_ARGS:-}
[ -f $RUNS/stage0/dino_c4.json ] || python $D/lc6p_dino_eval.py $DV --workers ${LC6P_WORKERS:-8} ${LC6P_TEST_ARGS:-} ${LC6P_DINO_ARGS:-}
[ -f $RUNS/stage0/stage0.json ] || CUDA_VISIBLE_DEVICES= python $D/lc6p_stage0.py --stage0 $RUNS/stage0
date -u +%FT%TZ > $RUNS/stage0/STAGE0_DONE
echo "lc6p stage0 done $(date -u +%FT%TZ)"
