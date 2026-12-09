"""Test of the v2 mid4 paper figures with the R-TF row (r1row.py, fig_size_readout_v2.py, fig_u_k_v2.py; Paper 2026-12-08; Coder2). CPU, temporary folder.
Only pass / fail is printed.
  1 SHA256SUMS_paper_mid4_v2 holds the new files; the passed v1 set (SHA256SUMS_paper_mid4) and the passed mid4 report sets unchanged
  2 checked_files: the five R1 files have the sha256 of Hardware's list; a list with a changed hash stops
  3 figure 1 v2: the other rows equal the v1 figure's json exactly; r1_check passed; R-TF has the 11 sizes; R-TF in range equals exp(mean ln(roll/enc-dec
    sums)) computed here from the npz and vread.npz; out of range u = g / d equals the Designer's r1_calc.json (u of R1 at 4.2, 2.00, 2.48) within 1e-9
  4 figure 3 v2: the other rows equal the v1 json; R-TF u(k) for 4.2 and 2.48 equals -ln(sum roll / sum enc-dec) / d per step computed here
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
         envs/dino_wm/bin/python results/paper_figures/mid4/tests/test_figs_v2.py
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
FIG = HERE.parent
ROOT = FIG.parents[2]
PY = ROOT / "envs" / "dino_wm" / "bin" / "python"
R1DIR = ROOT / "runs" / "ptc_mech" / "eval"
VREAD = ROOT / "runs" / "lc6_patch" / "stage0" / "vread.npz"
DCALC = ROOT / "results" / "lab" / "design" / "20261208_ptc_mechanism" / "designer_calc" / "r1_calc.json"
M4F = ROOT / "runs" / "cloth_mid4" / "report_f" / "m4f_values.json"
LABEL = "R-TF (PT-C form, teacher forcing; seed 0)"
base = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
TD = Path(tempfile.mkdtemp(prefix="paper_mid4_v2_", dir=base))
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="", DINO_WORK=str(ROOT), OMP_NUM_THREADS="4")
FAILS, N = [], [0]
IN = {"nine/a060": "0.6", "nine/a080": "0.8", "nine/ind": "1", "nine/a125": "1.25", "nine/a160": "1.6"}


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-500:]})" if info and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def run(script, args):
    return subprocess.run([str(PY), str(FIG / script)] + [str(a) for a in args], capture_output=True, text=True, env=ENV, cwd=str(ROOT))


def t1():
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_paper_mid4_v2", "SHA256SUMS_paper_mid4"], cwd=FIG, capture_output=True, text=True)
    check("1 sha256 of the v2 set and the passed v1 set", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(FIG / "SHA256SUMS_paper_mid4_v2") if l.strip()}
    check("1 SHA256SUMS_paper_mid4_v2 files", names == {"r1row.py", "fig_size_readout_v2.py", "fig_u_k_v2.py", "tests/test_figs_v2.py", "README_v2.md"}, names)
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_m4_stage2", "SHA256SUMS_m4_f"], cwd=ROOT / "results" / "cloth_mid4", capture_output=True, text=True)
    check("1 the passed mid4 report sets unchanged", p.returncode == 0)


def t2():
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import r1row as R\n"
            "assert len(R.checked_files()) == 5\n"
            "from pathlib import Path\n"
            "bad = Path(sys.argv[2]); bad.write_text(open(R.SHALIST).read().replace('fc50f1e1', 'fc50f1e0')); R.SHALIST = bad\n"
            "try:\n    R.checked_files(); print('RESULT no-stop')\nexcept SystemExit:\n    print('RESULT stopped')\n")
    p = subprocess.run([str(PY), "-c", code, str(FIG), str(TD / "bad.sha256")], capture_output=True, text=True, env=ENV, cwd=str(ROOT))
    check("2 the R1 files match the list; a changed hash stops", p.returncode == 0 and "RESULT stopped" in p.stdout, p.stderr[-300:])


def g_sums(s, side):
    """-/+ ln(sum roll / sum enc-dec) over episodes per step, mean over the five checkpoints (own computation)"""
    v = np.load(VREAD, allow_pickle=False)
    sg = 1.0 if side == "small" else -1.0
    out = []
    for j in (26, 27, 28, 29, 30):
        z = np.load(R1DIR / f"R1_s0_e{j}.npz", allow_pickle=False)
        out.append([sg * np.log(z[f"px/roll/{s}"][:, k].sum() / v[f"px_pair/{s}"][:, k].sum()) for k in range(4, 13)])
    return np.mean(out, 0)


def t3():
    p0 = run("fig_size_readout.py", ["--out", TD / "v1"])
    p = run("fig_size_readout_v2.py", ["--out", TD / "v2"])
    ok = p0.returncode == 0 and p.returncode == 0 and (TD / "v2.png").exists() and (TD / "v2.pdf").exists()
    check("3 figure 1 v2 written", ok, p.stderr[-400:])
    if not ok:
        return
    a, b = json.load(open(TD / "v1.json")), json.load(open(TD / "v2.json"))
    check("3 the other rows equal the v1 figure", a["rows"] == b["rows"])
    check("3 r1_check passed", b["r1_check"]["passed"] is True)
    row = b[LABEL]
    check("3 R-TF has the 11 sizes", len(row) == 11, sorted(row))
    v = np.load(VREAD, allow_pickle=False)
    bad = []
    for s, x in IN.items():
        lv = []
        for j in (26, 27, 28, 29, 30):
            z = np.load(R1DIR / f"R1_s0_e{j}.npz", allow_pickle=False)
            lv.append(np.log(z[f"px/roll/{s}"][:, 4:13].sum() / v[f"px_pair/{s}"][:, 4:13].sum()))
        if abs(row[x]["value"] - np.exp(np.mean(lv))) > 1e-9:
            bad.append(s)
    check("3 R-TF in range equals the own computation", bad == [], bad)
    dc, V = json.load(open(DCALC))["C"]["sizes"], json.load(open(M4F))
    bad = []
    for s, x in (("pr420/a420", "4.2"), ("nine/a200", "2"), ("nine/a248", "2.48")):
        u = row[x]["g"] / V["sizes"][s]["d"]["value"]
        if abs(u - dc[s]["R1"]["u"]["value"]) > 1e-9:
            bad.append(s)
    check("3 R-TF u at 4.2, 2.00, 2.48 equals the Designer's r1_calc.json", bad == [], bad)


def t4():
    p0 = run("fig_u_k.py", ["--out", TD / "u1"])
    p = run("fig_u_k_v2.py", ["--out", TD / "u2"])
    ok = p0.returncode == 0 and p.returncode == 0 and (TD / "u2.png").exists() and (TD / "u2.pdf").exists()
    check("4 figure 3 v2 written", ok, p.stderr[-400:])
    if not ok:
        return
    a, b = json.load(open(TD / "u1.json")), json.load(open(TD / "u2.json"))
    check("4 the other rows equal the v1 figure", all(a["panels"][s]["rows"] == b["panels"][s]["rows"] for s in ("a420", "a248")))
    bad = []
    for short, s in (("a420", "pr420/a420"), ("a248", "nine/a248")):
        P = b["panels"][short]
        want = g_sums(s, "large") / P["d"]
        if len(P[LABEL]) != 9 or np.max(np.abs(np.array(P[LABEL]) - want)) > 1e-9:
            bad.append(short)
    check("4 R-TF u(k) equals the own computation", bad == [], bad)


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
