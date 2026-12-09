"""Test of run_po_sand_eval_v2.sh (the Push Sand evaluation runner, v2: the run status read as json; design 4.1, 6, 12, 18; Lab 2026-12-08; Coder2). CPU, a
fake python for po_sand_eval.py (writes the output names and logs each call), so no model and no data are read. po_sand_eval.py is the passed file
(SHA256SUMS_po_sand_eval 70b3e55c) and is not tested again here. Outputs in a temporary folder. No result value is printed.
  1 SHA256SUMS_po_sand_eval_v2 holds the three new files; the passed sets (po_sand, po_sand_v2, po_sand_eval) unchanged; bash -n; the code lines of v1 that
    v2 drops are only the sha256 line, the grep line, the DIVERGED-marker test and the two echo lines (nothing else changed)
  2 v1 with {"diverged": [], "first_run_stopped": [..]} and TRAIN_DONE: skips PT-C (the fault v2 fixes; shows the test case hits it)
  3 v2 runner cases (calls logged by the fake python, exit code, markers):
    nofile    no run status, TRAIN_DONE                        -> vrepro, DINOWM, PT-C 53,014 .. 61,170, SAND_EVAL_DONE, no DIVERGED marker
    empty     diverged [] and first_run_stopped [one], TRAIN_DONE -> the same as nofile
    diverged  diverged [one], no TRAIN_DONE                    -> vrepro, DINOWM, SAND_EVAL_DIVERGED_s0, SAND_EVAL_DONE, exit 0
    stale     diverged [] and a SAND_EVAL_DIVERGED_s0 from v1   -> marker moved to .v1, the same as nofile
    badjson   the file is not json                             -> STOP_status, exit 3, nothing called
    nolist    json without "diverged"                          -> STOP_status, exit 3, nothing called
    vrepro    V-repro not passed                               -> STOP_vrepro, exit 3, only vrepro called
    train     no run status, no TRAIN_DONE                     -> STOP_train, exit 3, vrepro and DINOWM called
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
         envs/dino_wm/bin/python results/ptc_other/tests/test_po_sand_eval_v2.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PO = HERE.parent
ROOT = PO.parents[1]
PY = ROOT / "envs" / "dino_wm" / "bin" / "python"
base = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
TD = Path(tempfile.mkdtemp(prefix="po_sand_eval_v2_", dir=base))
FAILS, N = [], [0]
PTC = [f"eval PTC{s}" for s in (53014, 55053, 57092, 59131, 61170)]
FULL = ["vrepro ", "eval DINOWM"] + PTC
STOPPED = {"arm": "PT-C (sand)", "seed": 0, "step": 1234}


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-500:]})" if info and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def code_lines(p):
    return [l.strip() for l in open(p) if l.strip() and not l.lstrip().startswith("#")]


def t1():
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_po_sand_eval_v2", "SHA256SUMS_po_sand_eval", "SHA256SUMS_po_sand", "SHA256SUMS_po_sand_v2"],
                       cwd=PO, capture_output=True, text=True)
    check("1 sha256 of the v2 set and the passed sets", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(PO / "SHA256SUMS_po_sand_eval_v2") if l.strip()}
    check("1 SHA256SUMS_po_sand_eval_v2 files", names == {"run_po_sand_eval_v2.sh", "tests/test_po_sand_eval_v2.py", "README_po_sand_eval_v2.md"}, names)
    check("1 bash -n", subprocess.run(["bash", "-n", str(PO / "run_po_sand_eval_v2.sh")]).returncode == 0)
    v2 = set(code_lines(PO / "run_po_sand_eval_v2.sh"))
    gone = [l for l in code_lines(PO / "run_po_sand_eval.sh") if l not in v2]
    want = [
        'echo "po sand eval start $(date -u +%FT%TZ) host $(hostname) GPU ${CUDA_VISIBLE_DEVICES:-none} seed $S"',
        '(cd $D && sha256sum -c --quiet SHA256SUMS_po_sand SHA256SUMS_po_sand_v2 SHA256SUMS_po_sand_eval) || stop code "ptc_other sha256"',
        'if [ -e $O/run_status_s$S.json ] && grep -q diverged $O/run_status_s$S.json; then date -u +%FT%TZ > $O/SAND_EVAL_DIVERGED_s$S; fi',
        'if [ ! -e $O/SAND_EVAL_DIVERGED_s$S ]; then',
        'echo "po sand eval done $(date -u +%FT%TZ)"',
    ]
    check("1 v1 code lines dropped in v2 are only the expected five", gone == want, gone)


FAKE = r'''#!/bin/bash
if [ "${1##*/}" = po_sand_eval.py ]; then
  cmd=$2; shift 2; declare -A A; while [ $# -gt 0 ]; do case "$1" in --*) A[${1#--}]=$2; shift 2 ;; *) shift ;; esac; done
  echo "$cmd ${A[row]:-}${A[step]:-}" >> "$FAKE_LOG"
  case "$cmd" in
    vrepro) echo "{\"passed\": ${FAKE_VREPRO:-true}}" > "${A[out]}"; exit 0 ;;
    eval) echo x > "${A[out]}"; exit 0 ;;
  esac
fi
exec __PY__ "$@"
'''


def case(name, runner, status=None, train_done=True, stale=False, extra=None):
    """runs one runner case in its own folders; returns (exit code, logged calls, sand output folder, stdout + stderr)"""
    runs, trs = TD / f"r_{name}", TD / f"t_{name}"
    o = runs / "sand"
    o.mkdir(parents=True)
    (trs / "PTC_sand_s0").mkdir(parents=True)
    if train_done:
        (trs / "PTC_sand_s0" / "TRAIN_DONE").write_text("x")
    if status is not None:
        (o / "run_status_s0.json").write_text(status if isinstance(status, str) else json.dumps(status, indent=1) + "\n")
    if stale:
        (o / "SAND_EVAL_DIVERGED_s0").write_text("x")
    log = TD / f"log_{name}"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PO_ROOT=str(ROOT), PO_PY=str(TD / "fakepy"), PO_RUNS=str(runs), PO_TRAIN_RUNS=str(trs),
               PO_IN=str(TD / f"in_{name}"), FAKE_LOG=str(log), **(extra or {}))
    p = subprocess.run(["bash", str(PO / runner), "0"], capture_output=True, text=True, env=env)
    L = log.read_text().split("\n")[:-1] if log.exists() else []
    return p.returncode, L, o, p.stdout[-300:] + p.stderr[-300:]


def t2_3():
    fake = TD / "fakepy"
    fake.write_text(FAKE.replace("__PY__", str(PY)))
    fake.chmod(0o755)
    empty = {"diverged": [], "first_run_stopped": [STOPPED]}
    rc, L, o, out = case("v1_empty", "run_po_sand_eval.sh", status=empty)
    check("2 v1 skips PT-C on an empty diverged list (the fault)", rc == 0 and L == ["vrepro ", "eval DINOWM"] and (o / "SAND_EVAL_DIVERGED_s0").exists(),
          (rc, L, out))

    def full(rc, L, o):
        return rc == 0 and L == FULL and (o / "SAND_EVAL_DONE").exists() and not (o / "SAND_EVAL_DIVERGED_s0").exists()

    rc, L, o, out = case("nofile", "run_po_sand_eval_v2.sh")
    check("3 v2 nofile: full evaluation", full(rc, L, o), (rc, L, out))
    rc, L, o, out = case("empty", "run_po_sand_eval_v2.sh", status=empty)
    check("3 v2 empty: full evaluation", full(rc, L, o), (rc, L, out))
    rc, L, o, out = case("diverged", "run_po_sand_eval_v2.sh", status={"diverged": [STOPPED], "first_run_stopped": [STOPPED]}, train_done=False)
    check("3 v2 diverged: baseline only, DIVERGED marker, DONE",
          rc == 0 and L == ["vrepro ", "eval DINOWM"] and (o / "SAND_EVAL_DIVERGED_s0").exists() and (o / "SAND_EVAL_DONE").exists(), (rc, L, out))
    rc, L, o, out = case("stale", "run_po_sand_eval_v2.sh", status=empty, stale=True)
    check("3 v2 stale: v1 marker moved to .v1, full evaluation", full(rc, L, o) and (o / "SAND_EVAL_DIVERGED_s0.v1").exists(), (rc, L, out))
    for name, st in (("badjson", "not json\n"), ("nolist", {"first_run_stopped": []})):
        rc, L, o, out = case(name, "run_po_sand_eval_v2.sh", status=st)
        check(f"3 v2 {name}: STOP_status, nothing called",
              rc == 3 and L == [] and (o / "STOP_status").exists() and not (o / "SAND_EVAL_DONE").exists(), (rc, L, out))
    rc, L, o, out = case("vrepro", "run_po_sand_eval_v2.sh", status=empty, extra={"FAKE_VREPRO": "false"})
    check("3 v2 vrepro: STOP_vrepro", rc == 3 and L == ["vrepro "] and (o / "STOP_vrepro").exists() and not (o / "SAND_EVAL_DONE").exists(), (rc, L, out))
    rc, L, o, out = case("train", "run_po_sand_eval_v2.sh", train_done=False)
    check("3 v2 train: STOP_train after the baseline",
          rc == 3 and L == ["vrepro ", "eval DINOWM"] and (o / "STOP_train").exists() and not (o / "SAND_EVAL_DONE").exists(), (rc, L, out))


try:
    for t in (t1, t2_3):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
