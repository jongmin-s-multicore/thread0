#!/bin/bash
# Smoke test of run_values_lr.sh with stand-in inputs (Coder 2026-11-19, CS4 small check): the lowered arm is a copy of the constant arm (stand-in parts), the training and evaluation markers and records are written by this script,
# VS3 and the command comparison are copies of the real records, VS4 is the real vs4_check_lr.py on the stored parts (self-comparison). Expected: chain rc 0, the five steps rc 0, values/lr.json, tables_lr.md, two figures,
# values/lr_recompute.json with pass true and 0 mismatches; and a second run with one precondition missing must end at v0 without writing a values file.
# usage: bash results/lab/cloth_mid4_lr/smoke/run_values_smoke.sh   (about 4 minutes)
ROOT=${DINO_WORK:?set DINO_WORK}
S=${SMOKE_DIR:-$ROOT/runs/lab/cloth_mid4_lr_smoke}/values
R=$ROOT/results/lab/cloth_mid4_lr
PY=$ROOT/envs/dino_wm/bin/python
rm -rf $S; mkdir -p $S/leval/eval $S/train/check $S/results/values
env -i HOME=$HOME PATH=$ROOT/envs/dino_wm/bin:/usr/bin:/bin CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 TMPDIR=$ROOT/runs/lab/cloth_mid4_lr/tmp $PY -I -B - $S $R <<'PYS'
import glob, json, os, shutil, subprocess, sys
S, R = sys.argv[1:3]
sys.path.insert(0, R)
import analyze_lr as A
parts = A.make_lowered_parts(f"{S}/leval/eval", lambda s, e, size, kind, a, ref, real: a)
for s in range(4):
    open(f"{S}/leval/eval/part_mid4S_s{s}.rc", "w").write("0\n")
    open(f"{S}/leval/eval/part_vs4_s{s}.rc", "w").write("0\n")
    open(f"{S}/leval/eval/part_vs4_s{s}.npz", "w").write("")
    open(f"{S}/leval/EVAL_DONE_mid4S_s{s}", "w").write("0 2026-11-19T00:00:00Z\n")
    open(f"{S}/train/DRIVER_DONE_mid4_s{s}", "w").write("0 2026-11-19T00:00:00Z\n")
    json.dump({"pass": True, "checks": {"n_checkpoints": 22}}, open(f"{S}/train/check/run_mid4_s{s}.json", "w"))
    json.dump({"vs1": {"pass": True, "per_epoch": {}}, "vs2": {"pass": True, "steps_total_last_epoch": 123750, "n_epochs_ok": 30, "per_epoch": {}}}, open(f"{S}/train/check/lr_mid4_s{s}.json", "w"))
    r = subprocess.run([sys.executable, "-I", "-B", f"{R}/vs4_check_lr.py", "--seed", str(s), "--part", f"${DINO_WORK:?set DINO_WORK}/runs/lab/cloth_mid4_longer/leval/eval/part_mid4_s{s}.npz", "--out", f"{S}/results/values/vs4_s{s}.json"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
for f in ("vs3", "command_compare"):
    shutil.copy(f"{R}/values/{f}.json", f"{S}/results/values/{f}.json")
print("inputs written")
PYS
run_chain() { env -i HOME=$HOME PATH=/usr/local/bin:/usr/bin:/bin LANG=C.UTF-8 MS_OUT=$S MS_RESULTS=$S/results "$@" bash $R/run_values_lr.sh > $S/chain_$1.log 2>&1; echo $?; }
rc1=$(env -i HOME=$HOME PATH=/usr/local/bin:/usr/bin:/bin LANG=C.UTF-8 MS_OUT=$S MS_RESULTS=$S/results bash $R/run_values_lr.sh > $S/chain1.log 2>&1; echo $?)
echo "chain 1 rc $rc1" | tee $S/rcs.txt
mv $S/results/values/lr.json $S/lr_first.json 2>/dev/null
rm -f $S/leval/EVAL_DONE_mid4S_s2
rc2=$(env -i HOME=$HOME PATH=/usr/local/bin:/usr/bin:/bin LANG=C.UTF-8 MS_OUT=$S MS_RESULTS=$S/results bash $R/run_values_lr.sh > $S/chain2.log 2>&1; echo $?)
echo "chain 2 rc $rc2" | tee -a $S/rcs.txt
python3 -I -B - $S <<'PYV'
import json, os, sys
S = sys.argv[1]
rcs = {l.split()[1]: int(l.split()[-1]) for l in open(f"{S}/rcs.txt")}
res = []
chk = lambda what, ok: res.append((what, bool(ok)))
steps1 = open(f"{S}/lvalues/steps.txt").read() if os.path.exists(f"{S}/lvalues/steps.txt") else ""
chk("chain 1 rc 0", rcs["1"] == 0)
chk("chain 1: lr.json (moved to lr_first.json), tables_lr.md and two figures written", os.path.exists(f"{S}/lr_first.json") and os.path.exists(f"{S}/results/tables_lr.md") and len([f for f in os.listdir(f"{S}/results/figures")]) == 2)
rec = json.load(open(f"{S}/results/values/lr_recompute.json")) if os.path.exists(f"{S}/results/values/lr_recompute.json") else None
chk("chain 1: lr_recompute.json pass with 0 over tolerance and 0 missing", rec and rec["pass"] is True and rec["counts"]["over_tolerance"] == 0 and rec["counts"]["missing_in_json"] == 0 and rec["counts"]["missing_in_recompute"] == 0 and rec["counts"]["recomputed"] > 5000)
log1 = open(f"{S}/chain1.log").read()
chk("chain 1: the five steps ran with rc 0 and LVALUES_DONE", all(f"rc=0" in l for l in [x for x in log1.splitlines() if "STEP" in x and "rc=" in x]) and "LVALUES DONE" in log1 and sum(1 for x in log1.splitlines() if "STEP" in x and "rc=0" in x) == 5)
chk("chain 2 (EVAL_DONE of seed 2 missing): rc != 0 at v0 and no lr.json written", rcs["2"] != 0 and "EVAL_DONE_mid4S_s2 has no rc 0" in open(f"{S}/chain2.log").read() and not os.path.exists(f"{S}/results/values/lr.json") and "v1_analyze" not in open(f"{S}/chain2.log").read())
for a, ok in res:
    print(f"{'ok  ' if ok else 'FAIL'} {a}")
print("ALL AS EXPECTED" if all(o for _, o in res) else "SOME NOT AS EXPECTED")
sys.exit(0 if all(o for _, o in res) else 1)
PYV
