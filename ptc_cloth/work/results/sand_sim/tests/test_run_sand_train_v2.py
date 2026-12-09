"""Test of run_sand_train_v2.sh (Coder0 2026-12-09). CPU, no torch: a fake root, and a fake python (SS_PY) that records its working folder and arguments and
writes a small file where the real trainer would write. Outputs in a temporary folder.
  1 SHA256SUMS_sand_train_v2 and SHA256SUMS_sand_prep hold their files; bash -n
  2 seed 0 (no argument, "0", SS_SEED=0): for both rows and ptc, dino, prep, dec the recorded commands, working folders and marker names equal the old runner's;
    also with last.pt present (--resume) and with prep outputs present (skipped)
  3 seed 1: only the seed values and the run folders differ from seed 0; markers <ROW>_<WHAT>_s1_*; every file of a finished seed 0 stays unchanged
  4 a failing trainer at seed 1 writes <ROW>_<WHAT>_s1_FAILED only; SS_SEED=2 works and the argument wins over SS_SEED; prep and dec ignore the seed
  5 bad seeds (-1, 01, a, "0,1") exit 2 before anything is run
usage: python3 results/lab/shared/coder/run_test_clean.py -- python3 results/sand_sim/tests/test_run_sand_train_v2.py
"""
import hashlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path

SS = Path(__file__).resolve().parent.parent
TD = Path(tempfile.mkdtemp(prefix="sand_v2_", dir=os.environ.get("TMPDIR") or None))
FAILS, N = [], [0]
FAKE = '''#!/usr/bin/env python3
import os, sys
from pathlib import Path
a = sys.argv[1:]
root = os.environ["SS_ROOT"]
with open(os.environ["FAKE_LOG"], "a") as f:
    f.write(os.path.relpath(os.getcwd(), root) + "|" + " ".join(x.replace(root, "R") for x in a) + "\\n")
if os.environ.get("FAKE_FAIL"):
    sys.exit(3)
def put(p, text):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True); p.write_text(text)
if "train" in a and "--out" in a:
    put(Path(a[a.index("--out") + 1]) / "last.pt", " ".join(a))
elif a and a[0].endswith("predictor_multi.py"):
    s, row = a[a.index("--seeds") + 1], a[a.index("--tag") + 1]
    put(Path(a[3]) / f"train_sand_sim_h1f5_{row}_s{s}_ep15.pt", " ".join(a))
    put(Path(a[3]) / f"train_sand_sim_h1f5_{row}_split.json", "seed " + s)
'''


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-900:]})" if info and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def make_root(name, prepared=True):
    r = TD / name
    (r / "thread0-clothsize").mkdir(parents=True)
    sd = r / "results" / "sand_sim"
    sd.mkdir(parents=True)
    for f in ("sand_prep.py", "sand_train.py"):
        (sd / f).write_text("# placeholder\n")
    (r / "fake_python").write_text(FAKE)
    (r / "fake_python").chmod(0o755)
    if prepared:
        for row in ("single", "multi"):
            (r / "store" / row).mkdir(parents=True)
            for f in ("token_stats.npz", "slim.pt"):
                (r / "store" / row / f).write_text("x")
    return r


def run(r, script, args, tag="log", **extra):
    log = r / f"{tag}.txt"
    log.write_text("")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("SS_", "SAND_"))}
    env.update(SS_ROOT=str(r), SAND_STORE=str(r / "store"), SS_PY=str(r / "fake_python"), SS_SKIP_ENV="1", FAKE_LOG=str(log), **extra)
    p = subprocess.run(["bash", str(SS / script), *args], capture_output=True, text=True, env=env, cwd=r / "thread0-clothsize")
    return p, log.read_text().splitlines()


def markers(r):
    d = r / "runs" / "sand_sim" / "train"
    return sorted(f.name for f in d.iterdir()) if d.exists() else []


def snapshot(r):
    out = {}
    for sub in ("train_runs", "runs"):
        for f in sorted((r / sub).rglob("*")):
            if f.is_file():
                out[str(f.relative_to(r))] = (hashlib.sha256(f.read_bytes()).hexdigest(), f.stat().st_mtime_ns)
    return out


def t1():
    for s in ("SHA256SUMS_sand_train_v2", "SHA256SUMS_sand_prep"):
        p = subprocess.run(["sha256sum", "-c", s], cwd=SS, capture_output=True, text=True)
        check(f"1 {s}", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(SS / "SHA256SUMS_sand_train_v2") if l.strip()}
    check("1 files", names == {"run_sand_train_v2.sh", "tests/test_run_sand_train_v2.py", "README_sand_train_v2.md"}, names)
    check("1 bash -n", subprocess.run(["bash", "-n", str(SS / "run_sand_train_v2.sh")]).returncode == 0)


def t2():
    n, bad = 0, []
    for row in ("single", "multi"):
        for what in ("ptc", "dino", "prep", "dec"):
            for state in ("fresh", "again", "unprepared"):
                if state == "unprepared" and what != "prep":
                    continue
                got = {}
                for k, (script, args, env) in enumerate((("run_sand_train.sh", [], {}), ("run_sand_train_v2.sh", [], {}), ("run_sand_train_v2.sh", ["0"], {}),
                                                          ("run_sand_train_v2.sh", [], {"SS_SEED": "0"}))):
                    r = make_root(f"t2_{row}_{what}_{state}_{k}", prepared=state != "unprepared")
                    if state == "again":                       # a second call: last.pt of the first one is there, prep outputs are there
                        run(r, script, [row, what, *args], tag="first", **env)
                    p, lines = run(r, script, [row, what, *args], **env)
                    got[k] = (p.returncode, lines, markers(r))
                n += 1
                if not (got[0] == got[1] == got[2] == got[3] and got[0][0] == 0 and got[0][2] == [f"{row}_{what}_DONE"]):
                    bad.append((row, what, state, got))
    check(f"2 seed 0 equals the old runner: commands, folders, markers ({n} cases)", not bad, bad[:1])
    r = make_root("t2_resume")
    run(r, "run_sand_train_v2.sh", ["multi", "ptc"], tag="first")
    _, lines = run(r, "run_sand_train_v2.sh", ["multi", "ptc"])
    check("2 the second ptc call of seed 0 has --resume", len(lines) == 1 and lines[0].endswith("--resume"), lines)


def t3():
    r = make_root("t3")
    first = {}
    for row in ("single", "multi"):
        for what in ("ptc", "dino"):
            first[row, what] = run(r, "run_sand_train_v2.sh", [row, what])[1]
    before = snapshot(r)
    cmds_ok = True
    for row in ("single", "multi"):
        for what in ("ptc", "dino"):
            p, lines = run(r, "run_sand_train_v2.sh", [row, what, "1"])
            if what == "ptc":
                want = [l.replace("--seed 0 ", "--seed 1 ").replace(f"PTC_sand_{row}_s0", f"PTC_sand_{row}_s1") for l in first[row, what]]
            else:
                want = [l.replace("--seeds 0 ", "--seeds 1 ").replace(f"DINOWM_sand_{row} ", f"DINOWM_sand_{row}_s1 ") for l in first[row, what]]
            cmds_ok &= p.returncode == 0 and lines == want and lines != first[row, what]
    check("3 seed 1: only the seed and the run folder differ (no --resume from seed 0's last.pt)", cmds_ok, lines)
    after = snapshot(r)
    check("3 every file of seed 0 is unchanged after seed 1", all(after.get(k) == v for k, v in before.items()),
          [k for k, v in before.items() if after.get(k) != v])
    m = markers(r)
    check("3 markers of both seeds", m == sorted([f"{row}_{w}{s}_DONE" for row in ("single", "multi") for w in ("ptc", "dino") for s in ("", "_s1")]), m)
    new = sorted({str(Path(k).parent) for k in set(after) - set(before) if k.startswith("train_runs")})
    check("3 seed 1 run folders", new == sorted(f"train_runs/multi_amount/{x}" for x in
                                                ("PTC_sand_single_s1", "PTC_sand_multi_s1", "DINOWM_sand_single_s1", "DINOWM_sand_multi_s1")), new)


def t4():
    r = make_root("t4")
    p, _ = run(r, "run_sand_train_v2.sh", ["multi", "dino", "1"], FAKE_FAIL="1")
    check("4 a failure at seed 1 writes multi_dino_s1_FAILED only", p.returncode == 1 and markers(r) == ["multi_dino_s1_FAILED"], markers(r))
    r = make_root("t4b")
    p, lines = run(r, "run_sand_train_v2.sh", ["multi", "ptc"], SS_SEED="2")
    check("4 SS_SEED=2", p.returncode == 0 and "--seed 2 " in lines[0] and "PTC_sand_multi_s2" in lines[0] and markers(r) == ["multi_ptc_s2_DONE"], lines)
    p, lines = run(r, "run_sand_train_v2.sh", ["single", "ptc", "3"], SS_SEED="2")
    check("4 the argument wins over SS_SEED", p.returncode == 0 and "--seed 3 " in lines[0] and "PTC_sand_single_s3" in lines[0], lines)
    ok = True
    for what in ("prep", "dec"):
        a, b = make_root(f"t4_{what}0", prepared=False), make_root(f"t4_{what}1", prepared=False)
        (pa, la), (pb, lb) = run(a, "run_sand_train_v2.sh", ["multi", what]), run(b, "run_sand_train_v2.sh", ["multi", what, "1"])
        ok &= pa.returncode == pb.returncode == 0 and la == lb and markers(a) == markers(b) == [f"multi_{what}_DONE"]
    check("4 prep and dec ignore the seed", ok)


def t5():
    ok = True
    for k, s in enumerate(("-1", "01", "a", "0,1")):
        r = make_root(f"t5_{k}")
        p, lines = run(r, "run_sand_train_v2.sh", ["multi", "ptc", s])
        ok &= p.returncode == 2 and not lines and not markers(r)
    check("5 bad seeds exit 2, nothing is run", ok)


for t in (t1, t2, t3, t4, t5):
    t()
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; failed: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
