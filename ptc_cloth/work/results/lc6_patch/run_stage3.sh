#!/bin/bash
# LC6-patch Stage 3: evaluation of the six arms of one seed on the card that trained them (design 3.5, 5; Engineer A6, E1, E2; Coder 2026-11-30), then the report.
# dino_wm env, cwd thread0-clothsize. Needs stage1/ARMS_DONE_seed<S> (the chain of run_stage1.sh) and Stage 0's decoders and evaluation tokens.
#   tmux new -d -s lc6p-s3-seed0 'CUDA_VISIBLE_DEVICES=1 bash $DINO_WORK/results/lc6_patch/run_stage3.sh eval 0 2>&1 | tee -a $DINO_WORK/runs/lc6_patch/stage3/eval_seed0.log'
#   tmux new -d -s lc6p-s3-seed1 'CUDA_VISIBLE_DEVICES=0 bash $DINO_WORK/results/lc6_patch/run_stage3.sh eval 1 2>&1 | tee -a $DINO_WORK/runs/lc6_patch/stage3/eval_seed1.log'
#   then (CPU, after EVAL_DONE_seed0 and EVAL_DONE_seed1): bash $DINO_WORK/results/lc6_patch/run_stage3.sh report
# eval <S>: for PV-A, PV-B, PV-C, PT-C, PT-A, PT-B and the checkpoints 53,014 .. 61,170: lc6p_eval.py -> runs/lc6_patch/eval/<kind><arm>_s<S>_e<k>.npz (a file that
#   exists is skipped). A run that diverged twice (stage1/run_status_seed<S>.json "diverged") is not evaluated. A missing weights file of a run that did not diverge
#   stops the chain. The batch is fixed (--bs 20): the values of a batch of another size differ in the last bits. stage3/EVAL_DONE_seed<S> at the end.
# report: lc6p_report.py (CPU) -> results/lc6_patch/out/lc6p_values.json, lc6p_tables.md; stage3/REPORT_DONE.
set -euo pipefail
R=${LP_ROOT:-${DINO_WORK:?set LP_ROOT or DINO_WORK}}
D=$R/results/lc6_patch
RUNS=${LC6P_RUNS:-$R/runs/lc6_patch}
TR=${LC6P_TRAIN_RUNS:-$R/train_runs/lc6_patch}
MODE=${1:?eval <seed> | report}
mkdir -p $RUNS/stage3 $RUNS/eval
cd $R/thread0-clothsize
set +u; source repro/env.sh; set -u
echo "lc6p stage3 $* start $(date -u +%FT%TZ) GPU ${CUDA_VISIBLE_DEVICES:-none}"
if [ "$MODE" = eval ]; then
  S=${2:?seed}
  [ -e $RUNS/stage1/ARMS_DONE_seed$S ] || { echo "stage1/ARMS_DONE_seed$S missing: the arms of seed $S are not done"; exit 2; }
  for ka in PV:A PV:B PV:C PT:C PT:A PT:B; do
    K=${ka%%:*}; A=${ka##*:}
    if [ -e $RUNS/stage1/run_status_seed$S.json ] && python -c "import json,sys; j=json.load(open('$RUNS/stage1/run_status_seed$S.json')); sys.exit(0 if any(d['arm']=='$K-$A' for d in j.get('diverged', [])) else 1)"; then
      echo "skip $K-$A seed $S: 학습 발산 (run_status)"; continue
    fi
    for st in 53014 55053 57092 59131 61170; do
      k=$(( (st * 30 + 30585) / 61170 ))
      O=$RUNS/eval/${K}${A}_s${S}_e$k.npz
      [ -e $O ] && continue
      [ -e $TR/${K}${A}_s$S/weights_step$st.pt ] || { echo "missing $TR/${K}${A}_s$S/weights_step$st.pt: stop"; exit 3; }
      python $D/lc6p_eval.py --run $TR/${K}${A}_s$S --step $st --out $O --bs 20 --workers ${LC6P_WORKERS:-8} ${LC6P_EVAL_ARGS:-}
    done
  done
  date -u +%FT%TZ > $RUNS/stage3/EVAL_DONE_seed$S
elif [ "$MODE" = report ]; then
  [ -e $RUNS/stage3/EVAL_DONE_seed0 ] && [ -e $RUNS/stage3/EVAL_DONE_seed1 ] || { echo "both EVAL_DONE files are needed"; exit 2; }
  CUDA_VISIBLE_DEVICES= python $D/lc6p_report.py --runs $RUNS ${LC6P_REPORT_ARGS:-}
  date -u +%FT%TZ > $RUNS/stage3/REPORT_DONE
else
  echo "mode: eval <seed> | report"; exit 2
fi
echo "lc6p stage3 $* done $(date -u +%FT%TZ)"
