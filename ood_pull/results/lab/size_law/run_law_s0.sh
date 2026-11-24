#!/bin/bash
# law_s0: Stage 0 of the size conservation law test (design results/lab/design/20261119_size_conservation_law/design.md 9.1 and 10; Engineer's criteria "S0: Stage 0"). Coder [5749ca], 2026-11-19.
# One job on ONE local GPU (FleX workers, then the decoder of Stage 0), about 30-40 minutes, GPU memory about 4 GB (three FleX workers), RAM 4 GB. It writes into the new data folder
# ${DATASET_DIR:-${DINO_WORK:?set DINO_WORK}/data}/cloth_sim_ladder (pilot splits) and into runs/lab/size_law/s0/; the files of cloth_sim and every existing code file are only read.
#   0_preconditions  the data folder and the output folder are new (an earlier start stops the job), GPU memory free, ffmpeg, the cloth_sim listing and the code sha256 are recorded
#   1_fit            fit_ladder_s.py: s of the eight candidates (the method of calib/tune_family.py) -> s0/ladder_scale_r0.json
#   2_seeds          gen_ladder.py --check_seeds on every split of S0 and S1 (rc 1 on an overlap with the seeds of cloth_sim or of the action-OOD data)
#   3_pilot_r1       gen_ladder.py: 20 pilot episodes of n1 and of n3 for every candidate (the same reset, other actions), three workers with claim files; --merge; verify_dataset.py
#   4_stage0_r1      stage0_check.py: S0a-S0f of every candidate -> s0/stage0_round1.json
#   5_refit          candidates whose S0a failed (the pilot mean of frame 3 is not within 3 % of the target): fit_ladder_s.py --refit (one correction step from the pilot mean) -> s0/ladder_scale_r1.json,
#                    their pilot splits are moved to <data>/_round1/ and made again with the new s (step 3_pilot_r2: same commands). A candidate that fails S0a again is dropped by stage0_check.py
#   6_stage0         stage0_check.py with the final s and --earlier stage0_round1.json -> results/lab/size_law/values/stage0.json (rule per_k, the Designer's decision of 2026-11-19 05:34:56Z)
#   7_rungs          select_rungs.py: the rung choice of design 9.1 from stage0.json only -> results/lab/size_law/values/rungs.json
#   8_unchanged      the cloth_sim listing is the same as before
# The result: values/stage0.json and values/rungs.json, s0/s0_summary.json, the marker s0/S0_DONE ("<rc> <UTC>", written last) or s0/S0_FAILED, and s0/S0_NO_RUNG when no candidate passed on either side
# (that is a result: tell Lab, design 10). The chosen rungs are printed in the last lines.
# Not done here (other people): the Designer writes the chosen rungs into design.md section 10 before S1 starts; Hardware tells Lab and the Designer the result.
# usage (the lab queue runs it with a clean environment (HOME, PATH, LANG) and CUDA_VISIBLE_DEVICES set; the start folder does not matter, every path is absolute):
#   bash ${DINO_WORK:?set DINO_WORK}/results/lab/gpuq/submit.sh coder law_s0 4000 0 bash ${DINO_WORK:?set DINO_WORK}/results/lab/size_law/run_law_s0.sh
# Settings (environment): LAW_DATA (${DATASET_DIR:-${DINO_WORK:?set DINO_WORK}/data}/cloth_sim_ladder), LAW_S0_OUT (runs/lab/size_law/s0), LAW_WORKERS (3), LAW_PILOT_N (20), LAW_NAMES (the eight candidates), LAW_RULE (per_k),
# LAW_NEED_MB (4000: the free GPU memory the start waits for, up to LAW_WAIT_S = 600 s), LAW_VALUES_DIR (results/lab/size_law/values), LAW_FIT_ARGS (extra arguments of fit_ladder_s.py: a test of the refit sets --max_iter 0, which keeps the first guess of s and so
# fails S0a for a020), LAW_SKIP_GPU_CHECK=1 (a test).
# A small test of the whole job (about 5 minutes, one worker, GPU memory below 3 GB): LAW_NAMES=a020,a500 LAW_PILOT_N=3 LAW_WORKERS=1 LAW_NEED_MB=2500 LAW_DATA=<new folder> LAW_S0_OUT=<new folder> LAW_VALUES_DIR=<new folder>.
ROOT=${DINO_WORK:?set DINO_WORK}
DATA=${LAW_DATA:-${DATASET_DIR:-${DINO_WORK:?set DINO_WORK}/data}/cloth_sim_ladder}
S0=${LAW_S0_OUT:-$ROOT/runs/lab/size_law/s0}
RES=$ROOT/results/lab/size_law
VALUES=${LAW_VALUES_DIR:-$RES/values}   # stage0.json and rungs.json (a test sets another folder)
CODE=$ROOT/thread0/repro/cloth_sim
NW=${LAW_WORKERS:-3}
PILOT_N=${LAW_PILOT_N:-20}
NAMES=${LAW_NAMES:-a020,a015,a012,a010,a300,a350,a420,a500}
RULE=${LAW_RULE:-per_k}
NEED=${LAW_NEED_MB:-4000}
say() { echo "$(date -u +%FT%TZ) $*"; }
fail() { say "FAILED: $*"; echo "1 $(date -u +%FT%TZ) $*" > "$S0/S0_FAILED"; exit 1; }
mkdir -p "$ROOT/runs/lab/size_law" || exit 2
if [ -e "$S0" ]; then say "$S0 exists: an earlier start (or a test) left it; move it away or set LAW_S0_OUT. Nothing is started."; exit 2; fi
mkdir -p "$S0" "$VALUES" || exit 2
[ -e "$VALUES/stage0.json" ] && fail "$VALUES/stage0.json exists (move it away: the file is the record of one run)"
cd $ROOT/thread0 && source repro/env.sh > /dev/null 2>&1
export PYTHONPATH=$ROOT/tools/pyflex_cloth/PyFleX/bindings/build
export OMP_NUM_THREADS=1; unset DISPLAY
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export EGL_GPU=${EGL_GPU:-${CUDA_VISIBLE_DEVICES%%,*}}
GPU=${EGL_GPU:-0}
STEPS=$S0/steps.txt
t_start=$(date +%s)
run() {  # run <name> <command...>: log S0/<name>.log, the rc is taken first, a failure stops the job
  local name=$1; shift
  local t0=$(date +%s)
  "$@" > "$S0/$name.log" 2>&1
  local rc=$?
  echo "$name $rc $(( $(date +%s) - t0 ))" >> $STEPS
  say "$name rc $rc ($(( $(date +%s) - t0 )) s)"
  tail -n 3 "$S0/$name.log" | cut -c1-240
  [ $rc = 0 ] || fail "$name rc $rc (log $S0/$name.log)"
}
say "law_s0 start: GPU $GPU (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-unset} EGL_GPU=$EGL_GPU), workers $NW, pilot $PILOT_N, candidates $NAMES, rule $RULE, data $DATA, out $S0, python $(which python)"
say "device: $(nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader 2>/dev/null | tr '\n' ';')"

# ---------------------------------------------------------------- 0 preconditions
if [ -e "$DATA" ] && [ -n "$(ls -A $DATA 2>/dev/null)" ]; then fail "$DATA exists and is not empty: the data folder of S0 is new"; fi
command -v ffmpeg > /dev/null || fail "ffmpeg is missing"
if [ "${LAW_SKIP_GPU_CHECK:-0}" != 1 ]; then
  waited=0
  while true; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i ${CUDA_VISIBLE_DEVICES%%,*} 2>/dev/null | head -n1)
    [ -n "$free" ] && [ "$free" -ge $NEED ] && break
    [ $waited -ge ${LAW_WAIT_S:-600} ] && fail "GPU ${CUDA_VISIBLE_DEVICES%%,*} has ${free:-unknown} MiB free, needs $NEED"
    sleep 20; waited=$((waited + 20))
  done
  say "GPU memory free ${free} MiB (needs $NEED)"
fi
find ${DATASET_DIR:-${DINO_WORK:?set DINO_WORK}/data}/cloth_sim -maxdepth 2 -printf '%P %s %T@\n' 2>/dev/null | sort > $S0/cloth_sim_listing_before.txt
say "cloth_sim listing: $(wc -l < $S0/cloth_sim_listing_before.txt) entries, sha256 $(sha256sum $S0/cloth_sim_listing_before.txt | cut -c1-16)"
CODE_FILES="$CODE/cloth_env_ladder.py $CODE/fit_ladder_s.py $CODE/gen_ladder.py $CODE/cloth_env.py $CODE/actions.py $CODE/actions_ood.py $CODE/gen_dataset.py $CODE/measure.py $CODE/verify_dataset.py $RES/stage0_check.py $RES/select_rungs.py $ROOT/thread0/repro/eval/cloth_size_eval.py $ROOT/thread0/repro/eval/cloth_size_eval2.py"
sha256sum $CODE_FILES > $S0/code_sha256.txt
say "code sha256 (first 12): $(cut -c1-12 $S0/code_sha256.txt | tr '\n' ' ')"
echo "0_preconditions 0 $(( $(date +%s) - t_start ))" >> $STEPS

# ---------------------------------------------------------------- 1 fit, 2 seeds
run 1_fit python $CODE/fit_ladder_s.py $S0/ladder_scale_r0.json --names $NAMES $LAW_FIT_ARGS
SEED_UNITS=$(for n in ${NAMES//,/ }; do printf '%s:pilot:%s:1+3,%s:test:100:1+3,' $n $PILOT_N $n; done; printf 'a026:test:100:1+3,ind:test:100:1+3,a248:test:100:1+3')
run 2_seeds python $CODE/gen_ladder.py $DATA --units $SEED_UNITS --check_seeds

# ---------------------------------------------------------------- 3 pilot generation (a function: round 1 for every candidate, round 2 for the refitted ones)
gen_pilot() {  # gen_pilot <round> <comma separated names> <scales json>
  local round=$1 names=$2 scales=$3 units pids=() w rc=0
  units=$(for n in ${names//,/ }; do printf '%s:pilot:%s:1+3,' $n $PILOT_N; done); units=${units%,}
  python $CODE/gen_ladder.py $DATA --units $units --clean_claims || return 1
  for w in $(seq 1 $NW); do
    python $CODE/gen_ladder.py $DATA --units $units --scales $scales --claim --name p${round}w$w > "$S0/gen_p${round}_w$w.log" 2>&1 &
    pids+=($!)
    sleep 2
  done
  for p in "${pids[@]}"; do wait $p || rc=$?; done
  [ $rc = 0 ] || return $rc
  python $CODE/gen_ladder.py $DATA --units $units --merge || return 1
  python $CODE/verify_dataset.py $DATA --splits $(for n in ${names//,/ }; do printf '%s_pilot_n1,%s_pilot_n3,' $n $n; done | sed 's/,$//') --ref ${names%%,*}_pilot_n1 --workers 4 --out $S0/verify_r$round.json || return 1
}
run 3_pilot_r1 gen_pilot 1 $NAMES $S0/ladder_scale_r0.json

# ---------------------------------------------------------------- 4 Stage 0, round 1
S0CHECK="python $RES/stage0_check.py --root $DATA --pilot_n $PILOT_N --device cuda --rule $RULE"
run 4_stage0_r1 $S0CHECK --names $NAMES --scales $S0/ladder_scale_r0.json --out $S0/stage0_round1.json

# ---------------------------------------------------------------- 5 refit the candidates whose S0a failed, make their pilots again
REFIT=$(python - <<EOF
import json
d = json.load(open("$S0/stage0_round1.json"))["candidates"]
bad = [n for n, c in d.items() if c.get("s0a") and not c["s0a"]["pass"]]
json.dump({n: d[n]["s0a"]["mean_px_frame3_n1"] for n in bad}, open("$S0/measured_r1.json", "w"))
print(",".join(bad))
EOF
)
FINAL_SCALES=$S0/ladder_scale_r0.json
EARLIER=""
if [ -n "$REFIT" ]; then
  say "S0a failed for: $REFIT: s is fitted again from the pilot mean and the pilots are made again"
  run 5_refit python $CODE/fit_ladder_s.py $S0/ladder_scale_r1.json --refit $S0/ladder_scale_r0.json --measured $S0/measured_r1.json --names $REFIT
  mkdir -p $DATA/_round1
  for n in ${REFIT//,/ }; do mv $DATA/${n}_pilot_n1 $DATA/${n}_pilot_n3 $DATA/_round1/ || fail "could not move the pilot splits of $n"; done
  run 5b_pilot_r2 gen_pilot 2 $REFIT $S0/ladder_scale_r1.json
  FINAL_SCALES=$S0/ladder_scale_r1.json
  EARLIER="--earlier $S0/stage0_round1.json"
else
  echo "5_refit 0 0 (nothing to fit again)" >> $STEPS
  say "S0a passed for every candidate: no refit"
fi

# ---------------------------------------------------------------- 6 Stage 0 (the record), 7 rungs, 8 unchanged
run 6_stage0 $S0CHECK --names $NAMES --scales $FINAL_SCALES $EARLIER --out $VALUES/stage0.json
run 7_rungs python $RES/select_rungs.py $VALUES/stage0.json $VALUES/rungs.json
find ${DATASET_DIR:-${DINO_WORK:?set DINO_WORK}/data}/cloth_sim -maxdepth 2 -printf '%P %s %T@\n' 2>/dev/null | sort > $S0/cloth_sim_listing_after.txt
cmp -s $S0/cloth_sim_listing_before.txt $S0/cloth_sim_listing_after.txt && say "the cloth_sim listing is unchanged" || fail "the cloth_sim listing changed"
sha256sum -c --quiet $S0/code_sha256.txt && say "the code files are unchanged" || fail "a code file changed"
echo "8_unchanged 0 0" >> $STEPS
python - <<EOF
import json
d = json.load(open("$VALUES/stage0.json"))
r = json.load(open("$VALUES/rungs.json"))
c = d["candidates"]
json.dump({"made_by": "run_law_s0.sh", "rule": d.get("rule"), "refitted": "$REFIT".split(",") if "$REFIT" else [], "scales": "$FINAL_SCALES",
           "candidates": {n: {"passes": v.get("candidate_passes"), "n3_usable": v.get("n3_usable"), "failed": v.get("failed"), "failed_n3_only": v.get("failed_n3_only"), "s": v.get("scale_s"), "s0a_ratio": (v.get("s0a") or {}).get("ratio")} for n, v in c.items()},
           "rungs": {s: r[s]["rungs"] for s in ("small", "large")}, "h_law_sides": r["h_law_sides"], "h_range_sides": r["h_range_sides"], "both_sides_empty": r["both_sides_empty"]}, open("$S0/s0_summary.json", "w"), indent=1)
EOF
say "rungs: $(python -c "import json; r=json.load(open('$VALUES/rungs.json')); print({s: r[s]['rungs'] for s in ('small','large')}, 'H-law sides', r['h_law_sides'], 'H-range sides', r['h_range_sides'])")"
if python -c "import json, sys; sys.exit(0 if json.load(open('$VALUES/rungs.json'))['both_sides_empty'] else 1)"; then
  echo "$(date -u +%FT%TZ) no candidate passed Stage 0 on either side: tell Lab, the design is looked at again (design 10)" > "$S0/S0_NO_RUNG"
  say "NOTIFY LAB: S0_NO_RUNG: no candidate passed Stage 0 on either side"
fi
say "summary $S0/s0_summary.json, stage0 $VALUES/stage0.json, rungs $VALUES/rungs.json, $(( $(date +%s) - t_start )) s"
echo "0 $(date -u +%FT%TZ)" > "$S0/S0_DONE"
say "law_s0 end rc 0"
exit 0
