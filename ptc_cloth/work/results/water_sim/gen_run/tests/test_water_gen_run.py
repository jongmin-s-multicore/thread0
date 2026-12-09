"""test of run_water_gen.sh with a stand-in for the python generator calls (no FleX, no GPU; Coder1 2026-12-08)"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUN = HERE.parent
ROOT = HERE.parents[3]
FAILS, N = [], [0]


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-600:]})" if not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


FAKE = r'''#!REALPY
import json, os, subprocess, sys
args = [a for a in sys.argv[1:] if a not in ("-s", "-B")]
log = open(os.environ["FAKE_LOG"], "a")
if args[0] == "-c":
    os.execv("REALPY", ["REALPY", "-s", "-B"] + args)
script = os.path.basename(args[0])
log.write(script + " " + " ".join(args[1:]) + "\n")
if script == "gen_dataset.py":
    a = args[1:]
    data, split, n, w, k = a[0], a[a.index("--splits") + 1], int(a[a.index("--n") + 1]), int(a[a.index("--worker") + 1]), int(a[a.index("--workers") + 1])
    if os.environ.get("FAKE_FAIL") == split:
        sys.exit(1)
    os.makedirs(f"{data}/{split}/.meta", exist_ok=True)
    made = 0
    for i in range(n):
        p = f"{data}/{split}/.meta/episode_{i:05d}.json"
        if i % k == w and not os.path.exists(p):
            open(p, "w").write("{}")
            made += 1
    log.write(f"made {split} {made}\n")
    stop = os.environ.get("FAKE_STOP_AFTER")
    if stop == split:
        open(os.environ["FAKE_STOP_FILE"], "w").write("x")
'''

with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR") or None) as td:
    T = Path(td)
    (T / "root" / "results" / "water_sim").mkdir(parents=True)
    (T / "root" / "runs" / "water_sim").mkdir(parents=True)
    os.symlink(ROOT / "results" / "water_sim" / "gen_v4", T / "root" / "results" / "water_sim" / "gen_v4")
    os.symlink(RUN, T / "root" / "results" / "water_sim" / "gen_run")
    os.symlink(ROOT / "runs" / "water_sim" / "pybullet_dep", T / "root" / "runs" / "water_sim" / "pybullet_dep")
    (T / "flex" / "bin").mkdir(parents=True)
    (T / "flex" / "pyflex_build").mkdir()
    os.symlink(ROOT / "tools" / "pyflex_cloth" / "PyFleX" / "bindings" / "build" / "pyflex.cpython-39-x86_64-linux-gnu.so", T / "flex" / "pyflex_build" / "pyflex.cpython-39-x86_64-linux-gnu.so")
    (T / "flex" / "bin" / "ffmpeg").write_text("#!/bin/sh\n")
    (T / "flex" / "bin" / "ffmpeg").chmod(0o755)
    fake = T / "fakepy"
    fake.write_text(FAKE.replace("REALPY", sys.executable))
    fake.chmod(0o755)

    def run(name, **extra):
        env = dict(os.environ, WS_ROOT=str(T / "root"), WS_FLEX=str(T / "flex"), WS_PY=str(fake), WS_DATA=str(T / name / "data"), WS_OUT=str(T / name / "out"),
                   WS_NEED_MB="0", WS_NEED_GB="0", FAKE_LOG=str(T / f"{name}.log"), FAKE_STOP_FILE=str(T / name / "out" / "STOP"))
        env.update(extra)
        r = subprocess.run(["bash", str(T / "root" / "results" / "water_sim" / "gen_run" / "run_water_gen.sh")], env=env, capture_output=True, text=True)
        calls = (T / f"{name}.log").read_text().split("\n") if (T / f"{name}.log").exists() else []
        return r, T / name / "out", T / name / "data", calls

    have = lambda d, s: len(list((d / s / ".meta").glob("*.json")))  # noqa: E731
    r, out, data, calls = run("full")
    gens = [c for c in calls if c.startswith("gen_dataset.py")]
    check("1 done with every split count", r.returncode == 0 and (out / "GEN_DONE").exists() and have(data, "a100_train") == 900 and have(data, "a075_train") == 300
          and have(data, "a150_train") == 300 and have(data, "a300_test") == 50 and have(data, "a050_dec") == 150, r.stdout[-400:] + r.stderr[-400:])
    order = [c.split("--splits ")[1].split()[0].split("_")[1] for c in gens]
    check("1 order train, then test, then dec", order == sorted(order, key=["train", "test", "dec"].index), order)
    first = [c.split("--splits ")[1].split()[0] for c in gens[:6]]
    check("1 train splits grow together (100 each before the next 100); a process makes at most 100 episodes", set(first[:3]) == {"a075_train", "a100_train", "a150_train"}
          and first[3:6] == first[:3] and max(int(c.split()[-1]) for c in calls if c.startswith("made")) <= 100, first)
    check("1 merge once, check_water for three kinds", sum(c.startswith("merge_meta.py") for c in calls) == 1 and [c.split("--split_kind ")[1] for c in calls if c.startswith("check_water.py")] == ["train", "test", "dec"])
    n_before = len(gens)
    r, out, data, calls = run("full")
    check("1 a second run does nothing", r.returncode == 0 and len([c for c in calls if c.startswith("gen_dataset.py")]) == n_before)

    r, out, data, calls = run("stop", FAKE_STOP_AFTER="a075_train")
    check("2 STOP file: stops before the next process, marker GEN_STOPPED", r.returncode == 3 and (out / "GEN_STOPPED").exists() and not (out / "GEN_DONE").exists()
          and sum(c.startswith("gen_dataset.py") for c in calls) == 1, calls[:6])
    os.remove(out / "STOP")
    r, out, data, calls = run("stop")
    check("2 resume completes and skips what exists", r.returncode == 0 and (out / "GEN_DONE").exists() and not (out / "GEN_STOPPED").exists() and have(data, "a100_train") == 900
          and sum(int(c.split()[-1]) for c in calls if c.startswith("made a100_train")) == 900)

    r, out, data, calls = run("fail", FAKE_FAIL="a075_train")
    check("3 a failing generator -> GEN_FAILED", r.returncode == 1 and (out / "GEN_FAILED").exists() and not (out / "GEN_DONE").exists(), r.stdout[-300:])
    (data / "gen_code.sha256").write_text("other\n")
    r, out, data, calls = run("fail")
    check("3 data of another generator is refused", r.returncode == 1 and "another generator" in (out / "GEN_FAILED").read_text())

    r, out, data, calls = run("two", WS_WORKERS="2")
    check("4 two workers: counts complete", r.returncode == 0 and have(data, "a100_train") == 900 and have(data, "a125_dec") == 150
          and any("--worker 1 --workers 2" in c for c in calls))
    r, out, data, calls = run("disk", WS_NEED_GB="1000000")
    check("4 too little disk -> GEN_FAILED before generating", r.returncode == 1 and not any(c.startswith("gen_dataset.py") for c in calls))
check("5 bash -n", subprocess.run(["bash", "-n", str(RUN / "run_water_gen.sh")]).returncode == 0)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
raise SystemExit(1 if FAILS else 0)
