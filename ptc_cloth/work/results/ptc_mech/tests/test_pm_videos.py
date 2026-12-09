"""Test of the mechanism videos (pm_videos.py; design results/lab/design/20261208_ptc_mechanism/design.md 8; Coder 2026-12-08). CPU, small: one episode
per board, drawn from the stored evaluation files. Outputs in a temporary folder. No result value is printed.
  1 SHA256SUMS_pm_videos holds the three files
  2 row_panels: the order of design 8; a row whose label is not in dino_pm.npz goes to "missing" with its reason; an empty pm_runs folder leaves E3-E5 missing
  3 e2_panels stops when an E2 file's meta pair_sha256 differs from the C file
  4 one episode per board: videos.json (boards rows and e2, panels, missing, checkpoints, not_drawn 2.48x), one mp4 and three PNGs per board, the PNGs equal
    to their arrays, the GT px equal to counts.npz, every check key present; a second run into the same folder stops (never overwritten)
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
         envs/dino_wm/bin/python results/ptc_mech/tests/test_pm_videos.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PM = HERE.parent
ROOT = PM.parents[1]
PY = ROOT / "envs" / "dino_wm" / "bin" / "python"
REPO = ROOT / "thread0-clothsize"
base = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
TD = Path(tempfile.mkdtemp(prefix="pm_videos_", dir=base))
FAILS, N = [], [0]
ORDER = ["DINO-WM mid4 (B)", "M", "PT-C mid4 (C)", "E3 (C without p)", "E6 (M, delta out)", "E4 (local conv)", "E5 (history 4)"]


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-500:]})" if info and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def sourced_env():
    p = subprocess.run(["bash", "-c", "source repro/env.sh >/dev/null 2>&1; env -0"], cwd=REPO, capture_output=True)
    env = dict(kv.split("=", 1) for kv in p.stdout.decode().split("\0") if "=" in kv)
    env.update(CUDA_VISIBLE_DEVICES="", DINO_WORK=str(ROOT), OMP_NUM_THREADS="4")
    return env


ENV = sourced_env()


def run(args, code=None):
    cmd = [str(PY)] + (["-c", code] if code else []) + [str(x) for x in args]
    return subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, env=ENV)


def res(p):
    line = [l for l in p.stdout.split("\n") if l.startswith("RESULT ")]
    return json.loads(line[-1][7:]) if line else {}


def t1():
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_pm_videos"], cwd=PM, capture_output=True, text=True)
    check("1 SHA256SUMS_pm_videos", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(PM / "SHA256SUMS_pm_videos") if l.strip()}
    check("1 SHA256SUMS_pm_videos files", names == {"pm_videos.py", "tests/test_pm_videos.py", "README_pm_videos.md"}, names)


PANELS = r'''
import json, sys
sys.path.insert(0, sys.argv[1])
import pm_videos as V
b, km, kc = V.seeds_of(V.OLD_VIDEOS)
arms, missing = V.row_panels(V.MID4_EVAL, V.PM_RUNS, b, km, kc)
names = [a.name for a in arms] + list(missing)
e4 = "E4 (local conv)" in missing
arms2, missing2 = V.row_panels(V.MID4_EVAL, sys.argv[2], b, km, kc)
print("RESULT " + json.dumps({"names": names, "present": [a.name for a in arms], "e4_missing": e4, "e4_reason": missing.get("E4 (local conv)", ""),
                              "empty_missing": sorted(missing2), "empty_present": [a.name for a in arms2]}))
'''


def t2():
    empty = TD / "empty_runs"
    empty.mkdir()
    r = res(run([PM, empty], PANELS))
    order = [n for n in ORDER if n in r.get("present", [])]
    check("2 present panels keep the order of design 8", r.get("present") == order and set(r.get("names", [])) == set(ORDER), r)
    check("2 a row without its label goes to missing with a reason", (not r.get("e4_missing")) or "video_tokens" in r.get("e4_reason", ""), r)
    check("2 empty pm_runs: E3, E6, E4, E5 missing, B, M, C present", r.get("empty_present") == ORDER[:3] and set(r.get("empty_missing", [])) == set(ORDER[3:]), r)


def t3():
    fake = TD / "fake_runs" / "e2"
    fake.mkdir(parents=True)
    np.savez(fake / "C_s1_swap_e30.npz", meta=np.array(json.dumps({"pair_sha256": "0" * 64})), **{"video_tokens/pr420/a420/0": np.zeros((13, 196, 384), np.float16)})
    code = r'''
import sys
sys.path.insert(0, sys.argv[1])
import pm_videos as V
try:
    V.e2_panels(V.MID4_EVAL, sys.argv[2])
    print("RESULT {\"stopped\": false}")
except SystemExit as e:
    print("RESULT {\"stopped\": true, \"pair\": %s}" % ("true" if "pair_sha256" in str(e) else "false"))
'''
    r = res(run([PM, TD / "fake_runs"], code))
    check("3 e2_panels stops on a pair_sha256 that differs", r.get("stopped") is True and r.get("pair") is True, r)


def t4():
    out = TD / "out"
    p = run([PM / "pm_videos.py", "--out", out, "--threads", 4, "--max_eps", 1])
    vj = out / "videos.json"
    check("4 run exits 0 and writes videos.json", p.returncode == 0 and vj.exists(), p.stderr[-600:])
    if not vj.exists():
        return
    V = json.load(open(vj))
    ok = set(V["boards"]) == {"rows", "e2"} and "nine/a248" in V["not_drawn"] and V["pngs_all_equal"] is True and V["gt_px_equal_counts_all"] is True
    check("4 videos.json boards, not_drawn, PNG and GT checks", ok, sorted(V))
    for bd, n in (("rows", None), ("e2", 3)):
        B = V["boards"][bd]
        pn = B["panels"][1:]
        ok = (B["panels"][0] == "GT" and (n is None or len(pn) == n) and set(B["checkpoints"]) == set(pn) and len(B["videos"]) == 1
              and len(list((out / bd).glob("*.mp4"))) == 2 and len(list((out / bd / "png").glob("*.png"))) == 3
              and all({"roll_mean_rel_max", "px_steps_differ", "frames_0_3_equal_eval_tokens"} <= set(B["videos"][0]["checks"][x]) for x in pn))
        check(f"4 board {bd}: panels, one video + grid, three PNGs, check keys", ok, (B["panels"], list(B["missing"])))
    if "rows" in V["boards"]:
        check("4 rows board panels in design order", V["boards"]["rows"]["panels"][1:] == [x for x in ORDER if x in V["boards"]["rows"]["panels"]])
    check("4 README.md written", (out / "README.md").exists())
    p2 = run([PM / "pm_videos.py", "--out", out, "--max_eps", 1])
    check("4 a second run into the same folder stops", p2.returncode != 0 and "never overwritten" in (p2.stderr + p2.stdout), p2.stderr[-300:])


try:
    for t in (t1, t2, t3, t4):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
