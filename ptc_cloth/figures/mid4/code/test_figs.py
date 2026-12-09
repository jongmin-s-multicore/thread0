"""Test of the cloth mid4 paper figures (fig_size_readout.py, fig_u_k.py; Paper's request through Lab 2026-12-08; Coder2). CPU, outputs in a temporary folder.
Only pass / fail is printed (a failing check prints labels, never a value).
  1 SHA256SUMS_paper_mid4 holds the five files; the passed mid4 report sets (SHA256SUMS_m4_stage2, SHA256SUMS_m4_f) unchanged
  2 figure 1: png, pdf, json written; every seed value and interval in the json equals exp(+-g_roll) of m4f_values.json computed here, every in-range seed value
    equals exp(mean ln(P_roll / P_EncDec)) of the gate labels, the row means are the means of the seed g; the json holds the sha256 of m4f_values.json;
    an --extra row with a matching source sha256 is drawn and recorded, one with a wrong sha256 stops the script; a second run on the same --out stops
  3 figure 3 (mid4): the g_by_step check passed for both sizes with the 12 labels (C seed 0 e26-e30 and the 7 DINO-WM labels); u(k) has 9 steps per seed;
    C seed 0's u(k) x d equals the mean of the stored g_by_step PTC_e26..e30 (computed here from runs/cloth_mid4/report/m4_values.json); the input sha256
    list holds every evaluation file
  4 figure 3 (long) on a made-up report_v2 values.json (u_k of 50 steps for C, M, B seeds): kmax 50, the row means equal the seed means
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
         envs/dino_wm/bin/python results/paper_figures/mid4/tests/test_figs.py
"""
import hashlib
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
M4F = ROOT / "runs" / "cloth_mid4" / "report_f" / "m4f_values.json"
OLD = ROOT / "runs" / "cloth_mid4" / "report" / "m4_values.json"
base = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
TD = Path(tempfile.mkdtemp(prefix="paper_mid4_", dir=base))
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="", DINO_WORK=str(ROOT), OMP_NUM_THREADS="4")
FAILS, N = [], [0]
TOL = 1e-12


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-500:]})" if info and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def run(script, args):
    return subprocess.run([str(PY), str(FIG / script)] + [str(a) for a in args], capture_output=True, text=True, env=ENV, cwd=str(ROOT))


def t1():
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_paper_mid4"], cwd=FIG, capture_output=True, text=True)
    check("1 SHA256SUMS_paper_mid4", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(FIG / "SHA256SUMS_paper_mid4") if l.strip()}
    check("1 SHA256SUMS_paper_mid4 files", names == {"figcommon.py", "fig_size_readout.py", "fig_u_k.py", "tests/test_figs.py", "README.md"}, names)
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_m4_stage2", "SHA256SUMS_m4_f"], cwd=ROOT / "results" / "cloth_mid4", capture_output=True, text=True)
    check("1 the passed mid4 report sets unchanged", p.returncode == 0, p.stdout[-300:] + p.stderr[-300:])


def t2():
    out = TD / "f1"
    p = run("fig_size_readout.py", ["--out", out])
    ok = p.returncode == 0 and all(out.with_suffix(x).exists() for x in (".png", ".pdf", ".json"))
    check("2 figure 1 written (png, pdf, json)", ok, p.stderr[-400:])
    if not ok:
        return
    J, V = json.load(open(out.with_suffix(".json"))), json.load(open(M4F))
    check("2 json records the sha256 of m4f_values.json", J["sources"]["m4f_values.json"]["sha256"] == sha(M4F))
    name = {"B": "DINO-WM", "M": "M (DINO-WM + PT-C recipe)", "C": "PT-C"}
    bad = []
    for s, rec in V["sizes"].items():
        side, x = rec["side"], f"{float(rec['size']):g}"
        sg = 1.0 if side == "small" else -1.0
        for r in ("B", "M", "C"):
            row = J["rows"][name[r]][x]
            for k, p_ in row["seeds"].items():
                b = rec["base_g_roll"]["DINO-WM seeds"][k] if r == "B" else rec["seeds"][k][f"{r}_g_roll"]
                ends = sorted([np.exp(sg * b["lo"]), np.exp(sg * b["hi"])])
                if abs(p_["value"] - np.exp(sg * b["value"])) > TOL or abs(p_["lo"] - ends[0]) > TOL or abs(p_["hi"] - ends[1]) > TOL:
                    bad.append(f"{r} {s} seed {k}")
            gm = np.mean([(rec["base_g_roll"]["DINO-WM seeds"][k] if r == "B" else rec["seeds"][k][f"{r}_g_roll"])["value"] for k in row["seeds"]])
            if abs(row["mean"] - np.exp(sg * gm)) > TOL:
                bad.append(f"{r} {s} mean")
    for s, x in {"nine/a060": "0.6", "nine/a080": "0.8", "nine/ind": "1", "nine/a125": "1.25", "nine/a160": "1.6"}.items():
        for r in ("B", "M", "C"):
            for k, p_ in J["rows"][name[r]][x]["seeds"].items():
                g = V["gate"]
                want = np.exp(np.mean([np.log(g[l]["sets"][s]["P_roll"] / g[l]["sets"][s]["P_EncDec"]) for l in p_["labels"]]))
                pre = {"B": f"mid4_s{k}_", "C": f"C_s{k}_", "M": f"M_s{k}_"}[r]
                if abs(p_["value"] - want) > TOL or not all(l.startswith(pre) for l in p_["labels"]) or len(p_["labels"]) != len([l for l in g if l.startswith(pre)]):
                    bad.append(f"{r} {s} seed {k}")
    check("2 figure 1 values equal the ones computed here from m4f_values.json", bad == [], bad[:10])
    check("2 seeds: PT-C and M 0-2, DINO-WM the base seeds", J["seeds"] == {"PT-C": ["0", "1", "2"], "M": ["0", "1", "2"], "DINO-WM": [str(k) for k in V["base_seeds"]]},
          J["seeds"])
    src = TD / "made_up_source.txt"
    src.write_text("made-up source\n")
    ex = TD / "extra.json"
    ex.write_text(json.dumps({"label": "made-up row", "points": {"1.00": {"value": 1.0, "lo": 0.95, "hi": 1.05}, "4.2": {"value": 0.9, "lo": None, "hi": None}},
                              "source": {"path": str(src), "sha256": sha(src)}}))
    p = run("fig_size_readout.py", ["--out", TD / "f1x", "--extra", ex])
    ok = p.returncode == 0 and json.load(open((TD / "f1x").with_suffix(".json")))["extra"][0]["label"] == "made-up row"
    check("2 --extra with a matching sha256 is drawn and recorded", ok, p.stderr[-300:])
    ex2 = TD / "extra_bad.json"
    ex2.write_text(json.dumps({"label": "bad", "points": {"1.00": {"value": 1.0}}, "source": {"path": str(src), "sha256": "0" * 64}}))
    p = run("fig_size_readout.py", ["--out", TD / "f1y", "--extra", ex2])
    check("2 --extra with a wrong sha256 stops", p.returncode != 0 and not (TD / "f1y.png").exists(), p.returncode)
    p = run("fig_size_readout.py", ["--out", out])
    check("2 a second run on the same --out stops (never overwritten)", p.returncode != 0, p.returncode)


def t3():
    out = TD / "f3"
    p = run("fig_u_k.py", ["--out", out])
    ok = p.returncode == 0 and all(out.with_suffix(x).exists() for x in (".png", ".pdf", ".json"))
    check("3 figure 3 (mid4) written", ok, p.stderr[-400:])
    if not ok:
        return
    J, old = json.load(open(out.with_suffix(".json"))), json.load(open(OLD))
    c = J["g_by_step_check"]
    check("3 g_by_step check passed for 4.2 and 2.48 with 12 labels",
          set(c) == {"a420", "a248"} and all(v["passed"] and len(v["labels"]) == 12 and v["max_abs_diff"] <= 1e-9 for v in c.values()), {k: v.get("passed") for k, v in c.items()})
    bad = []
    for short, s in (("a420", "pr420/a420"), ("a248", "nine/a248")):
        P = J["panels"][short]
        for nm, rec in P["rows"].items():
            if any(len(v) != 9 for v in rec["seeds"].values()) or len(rec["mean"]) != 9:
                bad.append(f"{short} {nm} length")
        st = old["sizes"][s]["g_by_step"]
        want = np.mean([st[f"PTC_e{j}"]["roll"] for j in (26, 27, 28, 29, 30)], 0)
        got = np.array(P["rows"]["PT-C"]["seeds"]["0"]) * P["d"]
        if np.max(np.abs(got - want)) > 1e-9:
            bad.append(f"{short} C seed 0")
    check("3 u(k) has 9 steps; C seed 0's u(k) x d = the mean of the stored g_by_step PTC_e26..30", bad == [], bad)
    ev = ROOT / "runs" / "cloth_mid4" / "eval"
    need = {str(p) for p in ev.glob("*_s*_e*.npz")} | {str(ev / "dino_mid4.npz")}
    check("3 the input sha256 list holds every evaluation file", need <= set(J["inputs_sha256"]), sorted(need - set(J["inputs_sha256"]))[:5])


def t4():
    rng = np.random.default_rng(0)
    rows = {f"{r}_s{k}": {"u_k": [float(x) for x in rng.normal(size=50)]} for r, ks in (("C", (0, 1, 2)), ("M", (0, 1, 2)), ("B", (1, 2, 3))) for k in ks}
    vals = TD / "values.json"
    vals.write_text(json.dumps({"sizes": {"a420": {"rows": rows}, "a248": {"rows": rows}}}))
    out = TD / "f3l"
    p = run("fig_u_k.py", ["--source", "long", "--kmax", 50, "--long-values", vals, "--out", out])
    ok = p.returncode == 0 and out.with_suffix(".png").exists()
    check("4 figure 3 (long, made-up values) written", ok, p.stderr[-400:])
    if not ok:
        return
    J = json.load(open(out.with_suffix(".json")))
    good = J["kmax"] == 50
    for nm, r, ks in (("PT-C", "C", (0, 1, 2)), ("M (DINO-WM + PT-C recipe)", "M", (0, 1, 2)), ("DINO-WM", "B", (1, 2, 3))):
        m = J["panels"]["a420"]["rows"][nm]["mean"]
        good &= np.allclose(m, np.mean([rows[f"{r}_s{k}"]["u_k"] for k in ks], 0), atol=1e-12, rtol=0)
    check("4 kmax 50 and the row means equal the seed means", bool(good))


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
