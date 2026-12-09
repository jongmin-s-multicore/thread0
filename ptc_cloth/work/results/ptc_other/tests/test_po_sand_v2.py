"""Test of the second version of the Push Sand chain (po_sand_bench.py, run_po_sand_v2.sh; Hardware and Lab 2026-12-08: the first chain benched PT-A, which ran out
of memory on the RTX 3060; Coder 2026-12-08). CPU, small (3 training episodes). Outputs in a temporary folder. No result value is read.
  1 SHA256SUMS_po_sand (passed, 4742a1fb) unchanged; SHA256SUMS_po_sand_v2 holds the new files; bash -n; run_po_sand_v2.sh differs from run_po_sand.sh only in
    comment lines, the sha line and the bench line
  2 the bench arm equals the training arm (Lab): po_sand_bench.py on the CPU (1 step, batch 2) writes kind PT, arm C; the runner's training line trains
    --kind PT --arm C; the bench's model has the trained arm's parameter count (cloth C - 100)
  3 run_po_sand_v2.sh with a fake python for po_sand_bench.py and po_sand_train.py: seed 0 -> bench_c.json from po_sand_bench (no bench.json), then training,
    SAND_TRAIN_DONE; a store whose earlier steps are done is not made again; a failed bench -> STOP_bench, nothing trained
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -p MemoryMax=8G python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python \
         results/ptc_other/tests/test_po_sand_v2.py
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PO = HERE.parent
ROOT = PO.parents[1]
PY = ROOT / "envs" / "dino_wm" / "bin" / "python"
REPO = ROOT / "thread0-clothsize"
REF_C = ROOT / "train_runs" / "cloth_mid4" / "PTC_s0" / "config.json"
base = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
TD = Path(tempfile.mkdtemp(prefix="po_sand_v2_", dir=base))
STORE = TD / "store"
FAILS, N = [], [0]
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4", PO_ROOT=str(ROOT), PO_SAND_STORE=str(STORE), DINO_WORK=str(ROOT))


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-700:]})" if info and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def run(args, env=None):
    p = subprocess.run([str(PY)] + [str(x) for x in args], cwd=REPO, capture_output=True, text=True, env=env or ENV)
    return p.returncode, p.stdout + p.stderr


def load(p):
    return json.load(open(p))


def t1():
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_po_sand", "SHA256SUMS_po_sand_v2"], cwd=PO, capture_output=True, text=True)
    check("1 SHA256SUMS_po_sand, _v2", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(PO / "SHA256SUMS_po_sand_v2") if l.strip()}
    check("1 SHA256SUMS_po_sand_v2 files", names == {"po_sand_bench.py", "run_po_sand_v2.sh", "tests/test_po_sand_v2.py", "README_po_sand_v2.md"}, names)
    check("1 bash -n run_po_sand_v2.sh", subprocess.run(["bash", "-n", str(PO / "run_po_sand_v2.sh")]).returncode == 0)
    import difflib
    a = [l for l in open(PO / "run_po_sand.sh").read().split("\n") if not l.startswith("#")]
    b = [l for l in open(PO / "run_po_sand_v2.sh").read().split("\n") if not l.startswith("#")]
    d = list(difflib.ndiff(a, b))
    removed = [l[2:] for l in d if l.startswith("- ")]
    added = [l[2:] for l in d if l.startswith("+ ")]
    ok = (len(removed) == 2 and "SHA256SUMS_po_sand)" in removed[0] and "po_sand_train.py bench" in removed[1] and len(added) == 3
          and "SHA256SUMS_po_sand_v2" in added[0] and "po_sand_bench.py" in added[1] and "stop bench" in added[2])
    check("1 the runner changes only the sha and the bench lines", ok, (removed, added))


def t2():
    for cmd in (["split"], ["actions", "--max_episodes", "3"], ["cache", "--max_episodes", "3", "--device", "cpu", "--workers", "0"]):
        rc, out = run(["-I", PO / "po_sand.py"] + cmd)
        if rc != 0:
            check(f"2 prep {cmd[0]}", False, out[-300:])
            return
    rc, out = run(["-I", ROOT / "results/lc6_patch/lc6p_stats.py", "stats", "--out", STORE / "token_stats.npz"], env=dict(ENV, LC6P_CACHE=str(STORE / "cache")))
    rc, out = run(["-I", PO / "po_sand_bench.py", "--out", TD / "bench_c.json", "--batch", "2", "--steps", "1", "--workers", "0", "--device", "cpu"])
    b = load(TD / "bench_c.json") if (TD / "bench_c.json").exists() else {}
    train_line = [l for l in open(PO / "run_po_sand_v2.sh") if "po_sand_train.py train" in l]
    m = re.search(r"--kind (\S+) --arm (\S+)", train_line[0]) if train_line else None
    check("2 the bench arm equals the training arm", rc == 0 and m is not None and (b.get("kind"), b.get("arm")) == (m.group(1), m.group(2)) == ("PT", "C"),
          (b.get("kind"), b.get("arm"), m.groups() if m else None, out[-300:]))
    PAR = r'''
import sys, json
sys.path.insert(0, sys.argv[1])
import po_sand_train as T
P, LT, M = T.swap()
m = LT.M.build("PT", "C", 12345)
print("RESULT " + json.dumps(sum(p.numel() for p in m.parameters())))
'''
    (TD / "par.py").write_text(PAR)
    rc, out = run([TD / "par.py", PO])
    line = [l for l in out.split("\n") if l.startswith("RESULT ")]
    n = json.loads(line[-1][7:]) if line else None
    check("2 the bench model is the trained arm (cloth C - 100 parameters)", n == load(REF_C)["parameters"] - 100, (n, out[-200:]))


FAKE = r'''#!__PY__
import json, os, sys, time
from pathlib import Path
REAL = "__PY__"
a = sys.argv[1:]
if len(a) >= 2 and a[0] == "-I" and Path(a[1]).name in ("po_sand_bench.py", "po_sand_train.py"):
    rest = a[2:]
    arg = lambda k: rest[rest.index(k) + 1]
    log = open(Path(os.environ["PO_RUNS"]) / "calls.log", "a")
    if Path(a[1]).name == "po_sand_bench.py":
        if os.environ.get("FAKE_BENCH_FAIL"):
            log.write("bench fail\n"); sys.exit(1)
        Path(arg("--out")).write_text(json.dumps({"kind": "PT", "arm": "C", "peak_gib": 3.7})); log.write("bench C\n"); sys.exit(0)
    if rest[0] == "bench":
        log.write("old bench\n"); sys.exit(1)
    out = Path(arg("--out")); out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(Path(a[1]).parent))
    import po_sand_train as T
    inp = T.inputs_record()
    (out / "sand_inputs.json").write_text(json.dumps(inp))
    c = json.load(open(os.environ["PO_IN"] + "/m4_PTC_s0_config.json"))
    c.update(seed=int(arg("--seed")), started_utc="x", parameters=c["parameters"] - 100, cache_index_sha256=inp["cache_index_sha256"], stats_sha256=inp["stats_sha256"])
    (out / "config.json").write_text(json.dumps(c)); log.write("train " + arg("--seed") + "\n"); log.flush()
    time.sleep(8)
    (out / "TRAIN_DONE").write_text("x"); sys.exit(0)
os.execv(REAL, [REAL] + a)
'''


def t3():
    w = TD / "chain"
    inn = w / "runs" / "sand" / "in"
    inn.mkdir(parents=True)
    st = w / "store"
    shutil.copytree(STORE, st)
    shutil.copy(REF_C, inn / "m4_PTC_s0_config.json")
    fake = w / "fakepy"
    fake.write_text(FAKE.replace("__PY__", str(PY)))
    fake.chmod(0o755)
    env = dict(ENV, PO_SAND_STORE=str(st), PO_RUNS=str(w / "runs"), PO_TRAIN_RUNS=str(w / "train_runs"), PO_IN=str(inn), PO_PY=str(fake), PO_WORKERS="0",
               PO_PREP_ARGS="--max_episodes 3", PO_CACHE_ARGS="--device cpu", PO_PICK_ARGS="--device cpu")
    rc, out = run(["-I", PO / "po_sand.py", "vtoken-pick", "--out", inn / "sand_vtoken_ref.npz", "--device", "cpu"], env=env)
    if rc != 0:
        check("3 reference pick", False, out[-300:])
        return
    before = {p.name: p.stat().st_mtime for p in st.rglob("*") if p.is_file()}
    p = subprocess.run(["bash", str(PO / "run_po_sand_v2.sh"), "0"], capture_output=True, text=True, env=env, cwd=str(REPO))
    o = w / "runs" / "sand"
    calls = (w / "runs" / "calls.log").read_text().split("\n")[:-1] if (w / "runs" / "calls.log").exists() else []
    after = {p.name: p.stat().st_mtime for p in st.rglob("*") if p.is_file() and p.name in before}
    check("3 chain v2: bench_c.json from po_sand_bench, then training", p.returncode == 0 and (o / "bench_c.json").exists() and not (o / "bench.json").exists()
          and calls == ["bench C", "train 0"] and (o / "SAND_TRAIN_DONE").exists(), (p.returncode, calls, p.stdout[-500:] + p.stderr[-300:]))
    check("3 the store's earlier steps are not made again", before == after, sorted(k for k in before if before[k] != after.get(k))[:5])
    w2 = TD / "chain_fail"
    shutil.copytree(w, w2, symlinks=True, ignore=shutil.ignore_patterns("train_runs", "calls.log", "bench_c.json", "SAND_TRAIN_DONE", "vrecipe_s0.json"))
    env2 = dict(env, PO_SAND_STORE=str(w2 / "store"), PO_RUNS=str(w2 / "runs"), PO_TRAIN_RUNS=str(w2 / "train_runs"), PO_IN=str(w2 / "runs/sand/in"),
                PO_PY=str(w2 / "fakepy"), FAKE_BENCH_FAIL="1")
    p = subprocess.run(["bash", str(PO / "run_po_sand_v2.sh"), "0"], capture_output=True, text=True, env=env2, cwd=str(REPO))
    calls2 = (w2 / "runs" / "calls.log").read_text().split("\n")[:-1] if (w2 / "runs" / "calls.log").exists() else []
    check("3 a failed bench stops the chain (STOP_bench), nothing trained", p.returncode == 3 and (w2 / "runs/sand/STOP_bench").exists() and calls2 == ["bench fail"],
          (p.returncode, calls2, p.stdout[-300:]))


try:
    for t in (t1, t2, t3):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
