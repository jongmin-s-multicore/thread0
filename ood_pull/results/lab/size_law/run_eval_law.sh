#!/bin/bash
# Evaluation chain of the size conservation law test (design results/lab/design/20261119_size_conservation_law/design.md 5, 6, 10, 11 CC3, CC4, CC7 and 14.7, 14.8; Engineer's criteria results/lab/shared/engineer/
# 20261119_size_conservation_law.md "L0 CC3, CC4", "S2: evaluation" and "ends2 E-L2"; Coder 2026-11-19). A new file. Nothing of the 30-epoch test is changed (run_eval_g.sh, run_ms_eval_v1.sh, cloth_size_eval2.py, ckpt_tools.py,
# merge_check_l.py, the checkpoints). The evaluation reads checkpoints; it writes into runs/lab/size_law/eval/ only (and, for ends2, new folders train_runs/outputs/train_cloth_sim_h1f5_ends2_s<seed>/).
# One start = one job = one arm (Hardware's names: law_eval_all9, law_eval_mid4, law_eval_ind, law_eval_ends2): ML_EVAL_JOBS="all9" (also mid4L, ind, ends2; several arms in one start are allowed, one after the other).
# The plan is law_plan.py's (the same file that check_complete_law.py reads): per arm, seed and condition ONE PART runs/lab/size_law/eval/part_<arm>_s<seed>_<cond>.npz with one label <arm>_s<seed>_e<epoch> per epoch:
#   all9   seeds 1, 2, epochs 26-30 (10 run-checkpoints), conditions ln1 (ladder n1), ln3 (ladder n3), ln1s4 (ladder n1, the rollout starts at the real frame of model step 4), bn1, bn1s4, bn3 (the same three for the
#          in-range sizes 0.26, 1.00, 2.48: new splits a026_test_n*, ind_test_n*, a248_test_n* of the ladder root)                                  12 parts
#   mid4L  seeds 0-3, epochs 26-30 (20), condition ln1                                                                                                  4 parts
#   ind    seeds 0-2, epochs 10, 15 (6; seed 0 is train_cloth_sim_h1f5, seeds 1, 2 train_cloth_sim_h1f5_ind_s<seed>), condition ln1                    3 parts
#   ends2  seeds 1, 2: ln1 for epochs 26-30 and nine (the nine sizes of cloth_sim, cloth_size_eval2.py, as the 30-epoch test) for the epochs 15, 26-30   4 parts
#          before the parts the chain merges the training states of runs/lab/size_law/train/out into evaluation checkpoints and checks the merge (the 30-epoch test's tools, unchanged): ckpt_tools.py merge into
#          train_runs/outputs/train_cloth_sim_h1f5_ends2_s<seed>/checkpoints/model_<epoch>.pth (new folders), merge_check_l.py --merged_tag ends2: the predictor, action encoder and proprio encoder tensors equal the training state
#          bit for bit, the encoder and decoder tensors equal the base model (train_cloth_sim_h1f5 model_latest.pth = model_15.pth, sha256 5cd86df8...), the epoch is right (the L2 check of the 30-epoch test)
# The ladder conditions use cloth_size_eval3.py (the L0-checked version) with --root ${DATASET_DIR:-${DINO_WORK:?set DINO_WORK}/data}/cloth_sim_ladder --split_fmt '{size}_test_n1' (n3: '{size}_test_n3') [--start_step 4] --no_ahead5; the nine-size part uses the unchanged
# cloth_size_eval2.py through run_ms_eval_v1.sh of the 30-epoch test. A part is one GPU job through the lab queue (MS_MODE=queue) or directly (default). Every part's meta holds the GPU name, the script sha256, the checkpoint table
# (path, bytes, sha256), the start step and the split folders with the sha256 of their metadata.pt.
# The rungs and the rungs that have a ladder n3 split (law_plan.py resolve shows what the chain uses; the first that exists is used): LAW_RUNGS="a020,a015,a010,a300,a350,a500" with LAW_N3_RUNGS (the subset that has n3, "none" for no
# rung; not set: every rung has n3); else results/lab/size_law/values/s1.json (LAW_S1_FILE; the FINAL list after S1: "rungs_after_s1", S1 can drop a rung and remove the n3 of a rung); else values/rungs.json (LAW_RUNGS_FILE; the Stage 0
# choice, only when s1.json does not exist). The ladder n3 condition (ln3) has the rungs with n3 only; a rung without n3 has the n1 conditions only. The chain resolves the lists once, logs the source and exports LAW_RUNGS,
# LAW_N3_RUNGS and LAW_RUNGS_SOURCE for every later call (the plan and check_complete_law.py).
# Steps of a job:
#   e3a_<job>_preconditions  the GPU memory (4,000 MiB) and RAM (8 GB) are free (waits up to AO_WAIT_S, 3600 s); the VL4 record of the evaluation GPU passes (values/vl4.json for GPU 0, vl4_gpu1.json for GPU 1 of the 30-epoch test: V-gpu;
#                            ML_SKIP_VL4=1 skips it: a test); cloth_size_eval3.py has the sha256 of the L0 check (EVAL3_SHA below) and cloth_size_eval2.py 55be0000...; the data of every split of the job exist; the checkpoints
#                            exist (ends2: the training of both seeds is done: train/DRIVER_DONE_ends2_s<seed> rc 0 and train/check/run_ends2_s<seed>.json pass, the training states exist; ML_SKIP_TRAIN_CHECK=1 skips that)
#   e3b_ends2_merge, e3c_ends2_s<seed>_merge_check   (ends2 only)
#   e3d_<part>_eval          the part (skipped when the part is already there and complete: a start again evaluates only what is missing or fails the check)
#   e3e_<part>_check         check_complete_law.py --only <part> --expect_gpu <the evaluation GPU>: labels, sizes, 100 episodes, names, script, data, GPU with a passing VL4 record, checkpoints, NaN pattern
#   e3z_<job>_complete       check_complete_law.py for the whole job (V-complete): every part of the plan, check/complete_law_<job>.json. The marker eval/EVAL_DONE_<job> is written when it passes.
# After all jobs: python results/lab/size_law/check_complete_law.py --out runs/lab/size_law/eval/check/complete_law.json checks every arm together (V-complete of the test; episode names are compared between all parts).
# Output: runs/lab/size_law/eval/ part_<name>.npz (+ .rc, .log), check/complete_<name>.json, check/complete_law_<job>.json, check/merge_check_ends2_s<seed>.json, steps_<jobs>.txt, EVAL_DONE_<job> ("<rc> <UTC>"), EVAL_FAILED_<jobs>,
# jobs_done.txt. Every step is logged with its rc.
# GPU: MS_GPU, else the CUDA_VISIBLE_DEVICES of the lab queue, else 0 (GPU 0 = RTX 3090 Ti, GPU 1 = RTX 3090: CUDA_DEVICE_ORDER=PCI_BUS_ID). The design puts all9 and ind on GPU 0, mid4L and ends2 on GPU 1; the two chains can run at the same time.
# No path in this file depends on the current directory or on $0 (the chain's own path is made absolute first).
# Settings: ML_EVAL_JOBS, MS_GPU, MS_MODE (direct|queue), MS_DEVICE (cuda|cpu), MS_MAX_EPS (a smoke run: the first N episodes of every split; without it every part has the first 100 episodes of each split), LAW_RUNGS, LAW_RUNGS_FILE, LAW_LADDER_ROOT, LAW_SEEDS_<ARM>, LAW_EPOCHS_<ARM>
# (ends2: LAW_EPOCHS_ENDS2_LADDER, LAW_EPOCHS_ENDS2_NINE), LAW_CONDS_<ARM> (a rerun of single parts; a smoke run), MS_OUT (runs/lab/size_law), MS_RESULTS, MS_TRAIN_OUT (runs/lab/size_law/train/out), VL4_DIR (the values folder of the 30-epoch test),
# ML_SKIP_VL4=1, ML_SKIP_TRAIN_CHECK=1, ML_EXPECT_GPU ("" skips the GPU-name check: a CPU smoke run), LAW_EVAL3_SHA (the pinned prefix), MS_FORCE=1 (the resource wait returns at once), MS_DRY=1 (prints the plan and the commands and ends).
# usage (GPU 0; tell Hardware: 4 GB GPU memory, 8 GB RAM):
#   tmux new -d -s law-eval-all9 "env -i HOME=$HOME PATH=/usr/local/bin:/usr/bin:/bin LANG=C.UTF-8 MS_GPU=0 ML_EVAL_JOBS=all9 bash ${DINO_WORK:?set DINO_WORK}/results/lab/size_law/run_eval_law.sh 2>&1 | tee -a ${DINO_WORK:?set DINO_WORK}/runs/lab/size_law/eval_all9.log"
#   GPU 1: MS_GPU=1 ML_EVAL_JOBS=mid4L (and ends2). The rungs: add LAW_RUNGS="a020,a015,a010,a300,a350,a500" or leave the rungs file to the chain.
STAGE=eval
START_CWD=$PWD   # for the log only
CHAIN_ABS=$(readlink -f "${BASH_SOURCE[0]}" 2>/dev/null || echo "${BASH_SOURCE[0]}")
export MS_OUT=${MS_OUT:-${DINO_WORK:?set DINO_WORK}/runs/lab/size_law}
export MS_RESULTS=${MS_RESULTS:-${DINO_WORK:?set DINO_WORK}/results/lab/size_law}
. ${DINO_WORK:?set DINO_WORK}/results/lab/cloth_multisize/ms_chain_lib.sh
. $ROOT/results/lab/cloth_action_ood/wait_resources.sh
RESN=$ROOT/results/lab/size_law
RESO=$ROOT/results/lab/cloth_mid4_longer
cd $ROOT/thread0 && . repro/env.sh > /dev/null; cd $ROOT
export CUDA_DEVICE_ORDER=PCI_BUS_ID
BASE=train_cloth_sim_h1f5
DEV=${MS_DEVICE:-cuda}; MAXEPS=${MS_MAX_EPS:-0}
export MS_GPU=${MS_GPU-${CUDA_VISIBLE_DEVICES:-0}}
G=${MS_GPU%%,*}; SFX=""; [ -n "$G" ] && [ "$G" != 0 ] && SFX="_gpu$G"   # the VL4 record of GPU 0 is values/vl4.json, of another GPU values/vl4_gpu<N>.json
JOBS=${ML_EVAL_JOBS:-"all9 mid4L ind ends2"}
JOBTAG=$(echo $JOBS | tr ' ' '+')
EVAL=$MS_OUT/eval; CHK=$EVAL/check
TRAIN=$MS_OUT/train; TRAIN_OUT=${MS_TRAIN_OUT:-$TRAIN/out}
VL4_DIR=${VL4_DIR:-$RESO/values}
EVAL3=$ROOT/thread0/repro/eval/cloth_size_eval3.py
EVAL2=$ROOT/thread0/repro/eval/cloth_size_eval2.py
EVAL3_SHA=${LAW_EVAL3_SHA:-0ef5d08a8ec7}   # the sha256 prefix of cloth_size_eval3.py that L0 checked (Engineer); a change of the file needs a new L0 and a new prefix here
EVAL2_SHA=55be0000
WRAP3=$RESN/run_law_eval_v1.sh
WRAP2=$ROOT/results/lab/cloth_multisize/run_ms_eval_v1.sh
export LAW_LADDER_ROOT=${LAW_LADDER_ROOT:-${DATASET_DIR:-${DINO_WORK:?set DINO_WORK}/data}/cloth_sim_ladder}
EPS=${MAXEPS/#0/100}   # 100 episodes of every split (the design's n; a split with more episodes is cut to the first 100); MS_MAX_EPS gives fewer for a smoke run
eargs=(--max_eps $EPS)
ccargs=(--eval_dir $EVAL --vl4_dir $VL4_DIR --eval3_sha $EVAL3_SHA --eval2_sha $EVAL2_SHA --max_eps $EPS)
[ "$DEV" = cpu ] && ccargs+=(--allow_cpu)
gpu_expect() { nvidia-smi --query-gpu=name --format=csv,noheader -i ${MS_GPU%%,*} 2>/dev/null | head -n1 | sed 's/^NVIDIA GeForce //'; }
EXPECT_GPU=${ML_EXPECT_GPU-$(gpu_expect)}   # ML_EXPECT_GPU="" skips the GPU-name check (a CPU smoke run)
arm_of() { case $1 in mid4|mid4L) echo mid4L ;; all9|ind|ends2) echo $1 ;; *) echo "unknown job $1" >&2; return 1 ;; esac; }
if ! RES=$($LABPY $RESN/law_plan.py resolve); then echo "no rung list (law_plan.py resolve failed, see the line above): set LAW_RUNGS (and LAW_N3_RUNGS), or write $RESN/values/s1.json (after S1) or $RESN/values/rungs.json (after Stage 0)"; exit 2; fi
IFS='|' read -r RUNGS N3 RSRC <<< "$RES"   # the rungs, the rungs with a ladder n3 split (none: no rung), where they come from
export LAW_RUNGS=$RUNGS LAW_N3_RUNGS=$N3 LAW_RUNGS_SOURCE="$RSRC"
plan_lines() { $LABPY $RESN/law_plan.py parts --arm $1 --rungs "$RUNGS" --n3 "$N3"; }
plan_field() { local f=$1 line=$2 a; IFS='|' read -r -a a <<< "$line"; echo "${a[$f]}"; }   # 0 name 1 arm 2 seed 3 cond 4 models 5 sizes 6 root 7 split_fmt 8 start 9 script 10 n_labels 11 epochs
part_command() {  # <plan line> -> the command words of the part (without the queue)
  local line=$1 name models sizes root fmt start script
  name=$(plan_field 0 "$line"); models=$(plan_field 4 "$line"); sizes=$(plan_field 5 "$line"); root=$(plan_field 6 "$line"); fmt=$(plan_field 7 "$line"); start=$(plan_field 8 "$line"); script=$(plan_field 9 "$line")
  if [ "$script" = eval2 ]; then echo "bash $WRAP2 $EVAL/part_$name.npz \"$models\" --sizes $sizes --no_ahead5 ${eargs[*]} --device $DEV"
  else echo "bash $WRAP3 $EVAL/part_$name.npz \"$models\" --sizes $sizes --root $root --split_fmt '$fmt' --start_step $start --no_ahead5 ${eargs[*]} --device $DEV"; fi
}
if [ "${MS_DRY:-0}" = 1 ]; then
  echo "MS_DRY=1, nothing is started. Jobs: $JOBS; GPU MS_GPU=${MS_GPU-unset} (expected name '$EXPECT_GPU', VL4 record $VL4_DIR/vl4$SFX.json), device $DEV, MS_MODE=${MS_MODE:-direct}; rungs $RUNGS, with n3: $N3 (from $RSRC); ladder root $LAW_LADDER_ROOT; eval3 sha256 prefix $EVAL3_SHA"
  for j in $JOBS; do
    arm=$(arm_of $j) || exit 1
    echo "== job $j (arm $arm): run-checkpoints and parts of the plan"
    if [ "$arm" = ends2 ]; then
      for s in $($LABPY $RESN/law_plan.py seeds --arm ends2); do
        echo "   merge ends2 seed $s, epochs $($LABPY $RESN/law_plan.py epochs --arm ends2): python repro/colab/ckpt_tools.py merge $DINO_TRAIN $BASE $TRAIN_OUT/${BASE}_ends2_s${s}_ep<epoch>.pt ${BASE}_ends2_s$s; merge_check_l.py --run ends2:$s --merged_tag ends2"
      done
    fi
    while IFS= read -r line <&3; do echo "   part $(plan_field 0 "$line") ($(plan_field 10 "$line") labels, sizes $(plan_field 5 "$line")): $(part_command "$line")"; done 3< <(plan_lines $arm)
  done
  exit 0
fi
mkdir -p $EVAL $CHK
STEPS=$EVAL/steps_$JOBTAG.txt; MARK_DONE=$EVAL/EVAL_DONE_$JOBTAG; MARK_FAILED=$EVAL/EVAL_FAILED_$JOBTAG   # the library's step() and chain_done() use these three names
rm -f $MARK_DONE $MARK_FAILED; : > $STEPS
say "$STAGE chain start: jobs $JOBS, out $MS_OUT, GPU ${MS_GPU:-none} ($EXPECT_GPU), mode ${MS_MODE:-direct}, device $DEV, max_eps ${MAXEPS}, rungs $RUNGS, rungs with n3 $N3, rungs from $RSRC, user $(whoami), host $(hostname), cwd at the start $START_CWD (the chain does not use it)"
say "code: work tree thread0 $(git -C $ROOT/thread0 rev-parse --short HEAD), lab $(git -C $ROOT/results/lab rev-parse --short HEAD); chain $CHAIN_ABS sha256 $(sha256sum $CHAIN_ABS | cut -c1-16)...; eval3 sha256 $(sha256sum $EVAL3 | cut -c1-16)...; eval2 sha256 $(sha256sum $EVAL2 | cut -c1-16)..."
if [ "$DEV" = cpu ]; then AO_SMOKE=1; export AO_SMOKE; fi

preconditions() {  # preconditions <arm>
  local arm=$1 ok=0 line name e s m models root fmt sizes seen=" " key
  if [ "$DEV" = cpu ]; then wait_resources "" 0 4 || ok=1; else wait_resources "${G:-0}" 4000 8 || ok=1; fi
  say "the evaluation GPU is ${MS_GPU:-none} ($EXPECT_GPU)"
  if [ "${ML_SKIP_VL4:-0}" != 1 ]; then   # V-gpu: only a GPU whose VL4 record passes evaluates
    $LABPY -c "import json, sys; sys.exit(0 if json.load(open('$VL4_DIR/vl4$SFX.json')).get('pass') is True else 1)" 2>/dev/null || { say "VL4 of the evaluation GPU has not passed ($VL4_DIR/vl4$SFX.json): no evaluation on this GPU, tell Lab"; ok=1; }
  fi
  sha256sum $EVAL3 | grep -q "^$EVAL3_SHA" || { say "cloth_size_eval3.py is not the file of the L0 check ($EVAL3_SHA...)"; ok=1; }
  sha256sum $EVAL2 | grep -q "^$EVAL2_SHA" || { say "cloth_size_eval2.py is not the file of the 30-epoch test ($EVAL2_SHA...)"; ok=1; }
  [ -f $WRAP3 ] && [ -f $WRAP2 ] || { say "missing $WRAP3 or $WRAP2"; ok=1; }
  [ -f $DINO_TRAIN/outputs/$BASE/checkpoints/model_latest.pth ] || { say "missing the base model checkpoint"; ok=1; }
  while IFS= read -r line <&3; do   # the data of every split and the checkpoints of every label
    root=$(plan_field 6 "$line"); fmt=$(plan_field 7 "$line")
    for s in $(plan_field 5 "$line" | tr ',' ' '); do
      key="$root/${fmt//\{size\}/$s}"
      case $seen in *" $key "*) ;; *) seen="$seen$key "; [ -f $key/metadata.pt ] || { say "missing the data of the split $key (metadata.pt)"; ok=1; } ;; esac
    done
    if [ "$arm" != ends2 ]; then
      models=$(plan_field 4 "$line")
      for m in ${models//,/ }; do
        m=${m#*=}; [ -f $DINO_TRAIN/outputs/${m%%:*}/checkpoints/model_${m##*:}.pth ] || { say "missing the checkpoint ${m%%:*} epoch ${m##*:}"; ok=1; }
      done
    fi
  done 3< <(plan_lines $arm)
  if [ "$arm" = ends2 ]; then
    for s in $($LABPY $RESN/law_plan.py seeds --arm ends2); do
      if [ "${ML_SKIP_TRAIN_CHECK:-0}" != 1 ]; then
        [ "$(cut -d' ' -f1 $TRAIN/DRIVER_DONE_ends2_s$s 2>/dev/null)" = 0 ] || { say "run ends2_s$s: $TRAIN/DRIVER_DONE_ends2_s$s has no rc 0"; ok=1; }
        $LABPY -c "import json, sys; sys.exit(0 if json.load(open('$TRAIN/check/run_ends2_s$s.json')).get('pass') is True else 1)" 2>/dev/null || { say "run ends2_s$s: $TRAIN/check/run_ends2_s$s.json is missing or does not say pass"; ok=1; }
      fi
      for e in $($LABPY $RESN/law_plan.py epochs --arm ends2); do
        [ -f $TRAIN_OUT/${BASE}_ends2_s${s}_ep$e.pt ] || [ -f $DINO_TRAIN/outputs/${BASE}_ends2_s$s/checkpoints/model_$e.pth ] || { say "missing the training state of ends2_s$s epoch $e: $TRAIN_OUT/${BASE}_ends2_s${s}_ep$e.pt"; ok=1; }
      done
    done
  fi
  return $ok
}
merges() {  # ends2: the training states into evaluation checkpoints (new folders; an existing merged file is kept)
  local s e out; cd $ROOT/thread0 || return 1
  for s in $($LABPY $RESN/law_plan.py seeds --arm ends2); do
    for e in $($LABPY $RESN/law_plan.py epochs --arm ends2); do
      out=$DINO_TRAIN/outputs/${BASE}_ends2_s$s/checkpoints/model_$e.pth
      if [ -f $out ]; then say "merged checkpoint exists, kept: $out"; continue; fi
      python repro/colab/ckpt_tools.py merge $DINO_TRAIN $BASE $TRAIN_OUT/${BASE}_ends2_s${s}_ep$e.pt ${BASE}_ends2_s$s 2>&1 | grep "^wrote" || return 1
    done
  done
}
merge_check() {  # merge_check <seed>
  cd $ROOT/thread0 && python $RESO/merge_check_l.py --run ends2:$1 --merged_tag ends2 --epochs $($LABPY $RESN/law_plan.py epochs --arm ends2 | tr ' ' ',') --ckpt_base $DINO_TRAIN --train_out $TRAIN_OUT --out $CHK/merge_check_ends2_s$1.json
}
part_complete() {  # part_complete <arm> <part name>: the part is there and passes the check (the check on its own, no GPU)
  $LABPY $RESN/check_complete_law.py "${ccargs[@]}" --arms $1 --rungs "$RUNGS" --n3_rungs "$N3" --only $2 --quiet > /dev/null 2>&1
}
eval_part() {  # eval_part <plan line>
  local line=$1 name arm models sizes root fmt start script
  name=$(plan_field 0 "$line"); arm=$(plan_field 1 "$line"); models=$(plan_field 4 "$line"); sizes=$(plan_field 5 "$line"); root=$(plan_field 6 "$line"); fmt=$(plan_field 7 "$line"); start=$(plan_field 8 "$line"); script=$(plan_field 9 "$line")
  if part_complete $arm $name && [ "$(cat $EVAL/part_$name.rc 2>/dev/null)" = 0 ]; then say "part $name is there and complete: skipped"; return 0; fi
  rm -f $EVAL/part_$name.npz $EVAL/part_$name.rc
  if [ "$script" = eval2 ]; then
    queue_job ml_eval_$name $EVAL/part_$name.rc bash $WRAP2 $EVAL/part_$name.npz "$models" --sizes $sizes --no_ahead5 "${eargs[@]}" --device $DEV
  else
    queue_job ml_eval_$name $EVAL/part_$name.rc bash $WRAP3 $EVAL/part_$name.npz "$models" --sizes $sizes --root $root --split_fmt "$fmt" --start_step $start --no_ahead5 "${eargs[@]}" --device $DEV
  fi
}
part_check() {  # part_check <plan line>: the part against the plan, on the GPU of this chain
  local line=$1 name arm; name=$(plan_field 0 "$line"); arm=$(plan_field 1 "$line")
  [ "$(cat $EVAL/part_$name.rc 2>/dev/null)" = 0 ] || { say "part $name has no rc 0"; return 1; }
  $LABPY $RESN/check_complete_law.py "${ccargs[@]}" --arms $arm --rungs "$RUNGS" --n3_rungs "$N3" --only $name --expect_gpu "$EXPECT_GPU" --out $CHK/complete_$name.json | tail -n 3
  return ${PIPESTATUS[0]}
}
job_complete() {  # job_complete <arm>: V-complete of the whole job
  $LABPY $RESN/check_complete_law.py "${ccargs[@]}" --arms $1 --rungs "$RUNGS" --n3_rungs "$N3" --out $CHK/complete_law_$2.json | tail -n 6
  return ${PIPESTATUS[0]}
}
job_done() { echo "$1 $(date -u +%FT%TZ)" >> $EVAL/jobs_done.txt; }

for j in $JOBS; do
  arm=$(arm_of $j) || exit 1
  [ "$(plan_lines $arm | wc -l)" -gt 0 ] || { say "the plan of $arm is empty or could not be made (law_plan.py)"; echo "plan of $arm rc=1 $(date -u +%FT%TZ)" > $MARK_FAILED; exit 1; }
  step e3a_${j}_preconditions preconditions $arm
  if [ "$arm" = ends2 ]; then
    step e3b_ends2_merge merges
    for s in $($LABPY $RESN/law_plan.py seeds --arm ends2); do step e3c_ends2_s${s}_merge_check merge_check $s; done
  fi
  while IFS= read -r line <&3; do
    name=$(plan_field 0 "$line")
    step e3d_${name}_eval eval_part "$line"
    step e3e_${name}_check part_check "$line"
  done 3< <(plan_lines $arm)
  step e3z_${j}_complete job_complete $arm $j
  echo "0 $(date -u +%FT%TZ)" > $EVAL/EVAL_DONE_$j
  job_done $j
done
chain_done
