#!/bin/bash
# Local (tmux): one job of the cloth-size experiment (jobs.json) on its own Colab L4 session cs-<job>.
# Opens the session (colab_new.sh: L4 + Hugging Face login), checks the GPU, uploads the code tar, the slim and the job,
# starts vm_job.py with `colab exec` in the background and polls /content/out every minute (the exec stream can stop while the
# VM job goes on, AGENTS.md 3.5). After /content/out/DONE: downloads the weights and logs (not the *_state.pt files), records
# `colab usage`, stops the session. Markers in runs/cloth_size/<job>/: DRIVER_DONE (rc of the VM job) or FAILED.
# usage: tmux new -d -s cs-<job> "bash tools/colab/clothsize/driver.sh <job> 2>&1 | tee runs/cloth_size/<job>/driver.log"
J=$1; S=cs-$J
ROOT=${DINO_WORK:?set DINO_WORK}; T=$ROOT/tools/colab/clothsize; L=$ROOT/runs/cloth_size/$J; mkdir -p $L/out
CODE=$(ls -t $ROOT/runs/cloth_size/code/code_*.tar.gz | head -1)
SLIM=$ROOT/runs/cloth_size/slim/cloth_sim_slim.pt
say() { echo "[$(date -u +%T)] $*"; }
up() { for i in 1 2 3; do timeout 900 colab upload -s $S "$1" "$2" < /dev/null > /dev/null 2>&1 && return 0; sleep 5; done; say "upload failed: $1"; return 1; }
fetch() { for i in 1 2 3; do timeout 1800 colab download -s $S "$1" "$2" < /dev/null 2>&1 | tail -1 | grep -q Downloaded && return 0; sleep 5; done; say "FAILED to fetch $1"; return 1; }
alive() { for i in 1 2 3; do colab sessions < /dev/null 2>/dev/null | grep -q "\[$S\]" && return 0; sleep 10; done; return 1; }
fail() { say "FAILED: $*"; echo "$* $(date -u +%FT%TZ)" > $L/FAILED; exit 1; }
rm -f $L/FAILED $L/DRIVER_DONE

python3 - "$T/jobs.json" "$J" "$L/job.json" <<'PY' || fail "no job $J"
import json, sys
c = json.load(open(sys.argv[1])); j = c["jobs"][sys.argv[2]]
cmd = j.get("cmd") or f"{c['pred_common']} {j['args']}"
splits = j["splits"] + ([] if "cmd" in j else c["tests"])
json.dump({"name": sys.argv[2], "env": c["env"], "cmd": cmd, "splits": splits}, open(sys.argv[3], "w"), indent=1)
PY
say "job $J: $(python3 -c "import json; print(json.load(open('$L/job.json'))['cmd'])")"
say "code $(basename $CODE), slim $(sha256sum $SLIM | cut -c1-16)"
colab usage < /dev/null 2>&1 | tee $L/usage_start.txt
$ROOT/tools/colab/colab_new.sh -s $S --gpu L4 2>&1 | tee $L/session_new.log
alive || fail "no session $S"
for i in 1 2 3; do  # the first exec can lose its websocket and hang (cs-dec 2026-10-23); retry with a timeout
  echo "import os, subprocess; [os.makedirs(d, exist_ok=True) for d in ('/content/up', '/content/out')]; print(subprocess.run('nvidia-smi --query-gpu=name --format=csv,noheader', shell=True, capture_output=True, text=True).stdout)" | timeout 180 colab exec -s $S > $L/gpu.txt 2>&1
  grep -q "L4" $L/gpu.txt && break
  say "GPU check failed (try $i): $(grep -v '^\s*$' $L/gpu.txt | tail -1 | cut -c1-150)"; sleep 15
done
cat $L/gpu.txt
grep -q "L4" $L/gpu.txt || { colab stop -s $S < /dev/null; fail "GPU is not an L4"; }
up $CODE /content/up/code.tar.gz && up $SLIM /content/up/slim.pt && up $L/job.json /content/up/job.json || { colab stop -s $S < /dev/null; fail "upload"; }
colab exec -s $S --timeout 72000 -f $T/vm_job.py > $L/vm_job.log 2>&1 < /dev/null &
EXEC=$!
say "VM job started (exec pid $EXEC)"
t0=$(date +%s)
while true; do
  sleep 60
  alive || fail "session $S is gone"
  LS=$(colab ls -s $S /content/out < /dev/null 2>/dev/null)
  for f in $(echo "$LS" | grep -o '[A-Za-z0-9_.]*\.jsonl' | sort -u); do fetch /content/out/$f $L/out/$f > /dev/null; done
  last=$(cat $L/out/*.jsonl 2>/dev/null | tail -1 | cut -c1-260)
  say "${last:-$(grep -v '^\s*$' $L/vm_job.log | tail -1 | cut -c1-200)}"
  echo "$LS" | grep -qx "DONE" && break
  [ $(( $(date +%s) - t0 )) -gt 64800 ] && fail "no DONE after 18 h (session $S left running)"
done
fetch /content/out/DONE $L/out/DONE
rc=$(cut -d' ' -f1 $L/out/DONE)
for f in $(colab ls -s $S /content/out < /dev/null 2>/dev/null | grep -v "_state.pt$\|^DONE$"); do
  [ -f $L/out/$f ] && [[ $f != *.jsonl ]] && [[ $f != train.log ]] && continue
  fetch /content/out/$f $L/out/$f && say "fetched $f"
done
colab usage < /dev/null 2>&1 | tee $L/usage_end.txt
colab stop -s $S < /dev/null; kill $EXEC 2>/dev/null
colab sessions < /dev/null
echo "$rc $(date -u +%FT%TZ)" > $L/DRIVER_DONE
say "DRIVER DONE $J rc=$rc"
