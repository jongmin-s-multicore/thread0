# Shared functions of run_stage0.sh, run_stage1.sh and run_stage2.sh (cloth multisize experiment, design 20261112_cloth_multisize, request C4). Coder, 2026-11-12.
# Sourced by the stage scripts (bash reads a sourced file once, but do not edit it while a chain is running: write a new file).
# A stage script sets STAGE (stage0, stage1, stage2), then calls chain_init, then step <name> <command...> for every step.
#   step      logs "STEP <name> START" and "STEP <name> rc=<n>" with a UTC time, appends "<name> <rc> <seconds>" to <stage dir>/steps.txt, and stops the chain with the marker
#             <STAGE>_FAILED (name, rc, time) when the rc is not 0. The marker <STAGE>_DONE is written by chain_done when every step had rc 0.
#   queue_job runs one GPU job through the lab queue (results/lab/gpuq/submit.sh) and waits for its rc file, or runs it directly (MS_MODE=direct).

ROOT=${DINO_WORK:?set DINO_WORK}
RES=$ROOT/results/lab/cloth_multisize
LABPY="$ROOT/le-wm/.venv/bin/python -I -B"
export MS_OUT=${MS_OUT:-$ROOT/runs/lab/cloth_multisize}              # logs, npz files, rc files, markers
export MS_RESULTS=${MS_RESULTS:-$RES}                                 # values/<stage>.json and tables_<stage>.md
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${OMP_NUM_THREADS:-4} OPENBLAS_NUM_THREADS=${OMP_NUM_THREADS:-4} OMP_WAIT_POLICY=PASSIVE  # shared CPU: 4 threads

say() { echo "[$(date -u +%FT%TZ)] $*"; }

chain_init() {
  DIR=$MS_OUT/$STAGE; mkdir -p $DIR/eval $DIR/check $MS_RESULTS/values
  STEPS=$DIR/steps.txt; MARK_DONE=$DIR/${STAGE^^}_DONE; MARK_FAILED=$DIR/${STAGE^^}_FAILED
  rm -f $MARK_DONE $MARK_FAILED; : > $STEPS
  say "$STAGE chain start: out $MS_OUT, results $MS_RESULTS, mode ${MS_MODE:-direct}, device ${MS_DEVICE:-cuda}, max_eps ${MS_MAX_EPS:-all}, smoke ${MS_SMOKE:-0}, user $(whoami), host $(hostname)"
  say "code: work tree thread0 $(git -C $ROOT/thread0 rev-parse --short HEAD), lab $(git -C $ROOT/results/lab rev-parse --short HEAD)"
}

step() {  # step <name> <command...>
  local name=$1; shift
  say "STEP $name START"
  local t0; t0=$(date +%s)
  "$@"; local rc=$?
  echo "$name $rc $(( $(date +%s) - t0 ))" >> $STEPS
  say "STEP $name rc=$rc"
  if [ $rc != 0 ]; then
    echo "$name rc=$rc $(date -u +%FT%TZ)" > $MARK_FAILED
    say "${STAGE^^} FAILED at $name"
    exit $rc
  fi
}

chain_done() {
  local bad; bad=$(awk '$2 != 0' $STEPS | wc -l)
  [ "$bad" = 0 ] || { echo "steps with rc != 0: $bad $(date -u +%FT%TZ)" > $MARK_FAILED; say "${STAGE^^} FAILED"; exit 1; }
  echo "$(date -u +%FT%TZ) steps $(wc -l < $STEPS) all rc 0" > $MARK_DONE
  say "${STAGE^^} DONE"
}

queue_job() {  # queue_job <job name> <rc file> <command...>: through the lab queue (MS_MODE=queue) or directly (default)
  local name=$1 rcf=$2; shift 2
  if [ "${MS_MODE:-direct}" = queue ]; then
    local id; id=$(bash $ROOT/results/lab/gpuq/submit.sh coder $name ${MS_NEED_MB:-20000} 1 "$@") || return 1
    say "queued $name as $id, log runs/lab/gpuq/$id.log"
    echo "$id" > $rcf.queue_id
    local waited=0
    until [ -f $ROOT/runs/lab/gpuq/$id.rc ]; do sleep 60; waited=$((waited + 60)); [ $waited -le ${MS_WAIT_S:-28800} ] || { say "no rc file of $id after ${MS_WAIT_S:-28800} s"; return 1; }; done
    cp $ROOT/runs/lab/gpuq/$id.rc $rcf; cp $ROOT/runs/lab/gpuq/$id.log ${rcf%.rc}.log 2>/dev/null
    return "$(cat $rcf)"
  else
    if [ -n "${MS_GPU-}" ]; then CUDA_VISIBLE_DEVICES=$MS_GPU "$@" > ${rcf%.rc}.log 2>&1; else "$@" > ${rcf%.rc}.log 2>&1; fi
    local rc=$?
    echo $rc > $rcf
    tail -n 3 ${rcf%.rc}.log | cut -c1-200
    return $rc
  fi
}
