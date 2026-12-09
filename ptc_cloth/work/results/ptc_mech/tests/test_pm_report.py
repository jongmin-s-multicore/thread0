"""Test of the PT-C mechanism report, marks part (pm_report.py; design results/lab/design/20261208_ptc_mechanism/design.md 4.1, 13.4, 14.3, 16.1; Coder
2026-12-08). CPU. No value of a new run exists or is read: made-up new-row files are copies of the stored C, M and B evaluation files (whose values are already
known), in a temporary runs folder (run_test_clean.py, disk).
  1 the passed files used are unchanged (cloth_mid4 SHA256SUMS_m4_stage2, SHA256SUMS_m4_f); SHA256SUMS_pm_report holds the new files
  2 mark(): the four words at their thresholds (-0.10 / 0.10 with the interval end and the seed range; |D| < 0.05 inside the seed range; otherwise undecided)
  3 report on made-up rows: E3 = copies of C seed 0's five files, E6 = copies of M seed 1's, F2a = copies of C seed 2's with V-frame files (two fail),
    F2b = copies of C seed 1's with an evaluation card other than the 3090 Ti, T1q1 = C seed 0's with a status.json (diverged), E5 = B seed 2's two labels in a
    dino_pm.npz, E4 missing:
    - E3's D_vs_ref equals u(C seed 0) - u(C) from m4_report.oor_draws with the same draws (value and interval), at the three sizes; the mark follows mark()
    - E6 refers to M, E5 to B, F2a/F2b/T1 to C; E3 and E6 also carry D_vs_C
    - F2a is not read: gate count 3 of 5 with V-frame, 5 without ("gate 의 수는 넘었으나 V-frame 에서 실패"); with components.json auto_used false F2a is read
    - F2b not read (V-card); T1q1 not read (학습 발산); E4 not read (파일 없음); T1q8 and T1p8 not read (파일 없음)
    - the references' seed values: B uses seeds 1, 2, 3; C and M seeds 0-2
  4 the report is never overwritten; tables.md lists every row
usage: CUDA_VISIBLE_DEVICES= python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python results/ptc_mech/tests/test_pm_report.py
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
MID4 = ROOT / "runs/cloth_mid4/eval"
base = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
TD = Path(tempfile.mkdtemp(prefix="pm_report_", dir=base))
FAILS, N = [], [0]
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="", DINO_WORK=str(ROOT), OMP_NUM_THREADS="4")
sys.path.insert(0, str(PM))
sys.path.insert(0, str(ROOT / "results/cloth_mid4"))


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-600:]})" if info and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def t1():
    for d, files in ((ROOT / "results/cloth_mid4", ["SHA256SUMS_m4_stage2", "SHA256SUMS_m4_f"]), (PM, ["SHA256SUMS_pm_report"])):
        p = subprocess.run(["sha256sum", "-c"] + files, cwd=d, capture_output=True, text=True)
        check(f"1 {d.name} {' '.join(files)}", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(PM / "SHA256SUMS_pm_report") if l.strip()}
    check("1 SHA256SUMS_pm_report files", names == {"pm_report.py", "tests/test_pm_report.py", "README_pm_report.md"}, names)


def t2():
    import pm_report as X
    b = lambda v, lo, hi: {"value": v, "lo": lo, "hi": hi}
    seeds = [0.30, 0.32, 0.34]
    r = [X.mark(b(-0.12, -0.2, -0.01), 0.20, seeds), X.mark(b(-0.12, -0.2, 0.01), 0.20, seeds), X.mark(b(-0.12, -0.2, -0.01), 0.31, seeds),
         X.mark(b(0.12, 0.01, 0.2), 0.45, seeds), X.mark(b(0.12, -0.01, 0.2), 0.45, seeds), X.mark(b(0.04, -0.1, 0.1), 0.33, seeds),
         X.mark(b(0.04, -0.1, 0.1), 0.36, seeds), X.mark(b(0.07, -0.1, 0.2), 0.33, seeds), X.mark(b(None, None, None), 0.33, seeds)]
    want = [X.LESS, X.UNDEC, X.UNDEC, X.MORE, X.UNDEC, X.SAME, X.UNDEC, X.UNDEC, X.UNDEC]
    check("2 mark()", r == want, r)


def copy_self(row, src, ev, card=None):
    for j in (26, 27, 28, 29, 30):
        z = dict(np.load(MID4 / f"{src}_e{j}.npz", allow_pickle=False))
        if card:
            m = json.loads(str(z["meta"]))
            m["device"]["gpu"] = card
            z["meta"] = np.array(json.dumps(m))
        np.savez(ev / f"{row}_s0_e{j}.npz", **z)


def t3_4():
    pr = TD / "runs"
    ev = pr / "eval"
    ev.mkdir(parents=True)
    copy_self("E3", "PTC_s0", ev)
    copy_self("E6", "M_s1", ev)
    copy_self("F2a", "PTC_s2", ev)
    copy_self("F2b", "PTC_s1", ev, card="NVIDIA GeForce RTX 3090")
    copy_self("T1q1", "PTC_s0", ev)
    (pr / "t1q1_s0").mkdir()
    (pr / "t1q1_s0/status.json").write_text(json.dumps({"diverged": ["T1q1_s0"]}))
    vf = pr / "vframe"
    vf.mkdir()
    for j in (26, 27, 28, 29, 30):
        (vf / f"F2a_s0_e{j}.json").write_text(json.dumps({"label": f"F2a_s0_e{j}", "passed": j not in (27, 29), "share": 0.0, "frames": 90}))
    dz = np.load(MID4 / "dino_mid4.npz", allow_pickle=False)
    arr = {k: dz[k] for k in dz.files if not k.startswith(("px/roll_shared/", "px/one_shared/", "z1_std/mid4", "z1/mid4", "px/roll_own/", "px/one_own/",
                                                             "px/recon_own/", "roll_mean/", "video_tokens/"))}
    for new, old in (("E5_s0_e14", "mid4_s2_e14"), ("E5_s0_e15", "mid4_s2_e15")):
        for k in dz.files:
            for pre in ("px/roll_shared/", "px/one_shared/", "z1_std/"):
                if k.startswith(f"{pre}{old}/"):
                    arr[k.replace(f"{pre}{old}/", f"{pre}{new}/")] = dz[k]
    np.savez(ev / "dino_pm.npz", **arr)
    (ev / "dino_pm.json").write_text(json.dumps({"device": {"gpu": "NVIDIA GeForce RTX 3090 Ti"}}))
    out = TD / "report"
    p = subprocess.run([str(PY), str(PM / "pm_report.py"), "--out", str(out), "--pm_runs", str(pr)], capture_output=True, text=True, env=ENV)
    check("3 report ran", p.returncode == 0 and (out / "values.json").exists(), p.stdout[-400:] + p.stderr[-800:])
    if not (out / "values.json").exists():
        return
    V = json.load(open(out / "values.json"))
    import m4_report as R
    import m4_report_f as F
    D = F.load(str(MID4), np.load(ROOT / "runs/lc6_patch/stage0/vread.npz", allow_pickle=False), np.load(ROOT / "runs/lehami_cloth/prep/counts.npz", allow_pickle=False))
    ok_all = True
    for s, name in (("pr420/a420", "4.2"), ("nine/a200", "2.00"), ("nine/a248", "2.48")):
        clabs = {k: [F.lab_c(k, j) for j in R.KS] for k in (0, 1, 2)}
        dr = R.oor_draws(D, s, [l for v in clabs.values() for l in v])
        sv = {k: np.mean([dr[l]["u_roll"] for l in v], 0) for k, v in clabs.items()}
        ref = np.mean(list(sv.values()), 0)
        want = R.band(sv[0] - ref)
        got = V["sizes"][s]["rows"]["E3"]["D_vs_ref"]
        same = all(abs(got[k] - want[k]) < 1e-12 for k in ("value", "lo", "hi"))
        ok_all = ok_all and same
        import pm_report as X
        m = X.mark(want, R.fl(sv[0][0]), [R.fl(v[0]) for v in sv.values()])
        ok_all = ok_all and V["marks"]["E3"][name] == m
    check("3 E3's D and mark equal C seed 0 minus C (same draws)", ok_all)
    rows = V["rows"]
    check("3 references", rows["E3"]["reference"] == "C" and rows["E6"]["reference"] == "M" and rows["E5"]["reference"] == "B" and rows["F2a"]["reference"] == "C"
          and "D_vs_C" in V["sizes"]["pr420/a420"]["rows"]["E6"] and "D_vs_C" in V["sizes"]["pr420/a420"]["rows"]["E3"], {r: rows[r]["reference"] for r in rows})
    f2a = rows["F2a"]
    check("3 F2a not read: V-frame", not f2a["read"] and f2a["gate_count"] == 3 and f2a["gate_count_without_vframe"] == 5 and "V-frame 에서 실패" in f2a["reason"], f2a.get("reason"))
    check("3 F2b not read: V-card", not rows["F2b"]["read"] and "V-card" in rows["F2b"]["reason"], rows["F2b"].get("reason"))
    check("3 T1q1 not read: divergence", not rows["T1q1"]["read"] and "발산" in rows["T1q1"]["reason"], rows["T1q1"].get("reason"))
    check("3 E4, T1q8, T1p8 not read: files", all(not rows[r]["read"] and rows[r]["reason"] == "파일 없음" for r in ("E4", "T1q8", "T1p8")))
    check("3 E3, E6, E5 read", all(rows[r]["read"] for r in ("E3", "E6", "E5")), {r: rows[r].get("reason") for r in ("E3", "E6", "E5")})
    check("3 not-read rows marked as such", all(V["marks"][r]["4.2"].startswith("읽지 않음") for r in ("F2a", "F2b", "T1q1", "E4")), V["marks"])
    ref = V["sizes"]["pr420/a420"]["references"]
    check("3 reference seeds", sorted(ref["B"]["seeds"]) == ["1", "2", "3"] and sorted(ref["C"]["seeds"]) == ["0", "1", "2"] and sorted(ref["M"]["seeds"]) == ["0", "1", "2"],
          {k: list(v["seeds"]) for k, v in ref.items()})
    (vf / "components.json").write_text(json.dumps({"labels": {}, "auto_used": False}))
    out2 = TD / "report2"
    p = subprocess.run([str(PY), str(PM / "pm_report.py"), "--out", str(out2), "--pm_runs", str(pr)], capture_output=True, text=True, env=ENV)
    V2 = json.load(open(out2 / "values.json")) if (out2 / "values.json").exists() else {}
    check("3 auto_used false: F2a read without the automatic V-frame", p.returncode == 0 and V2.get("rows", {}).get("F2a", {}).get("read") is True, p.stderr[-300:])
    p = subprocess.run([str(PY), str(PM / "pm_report.py"), "--out", str(out), "--pm_runs", str(pr)], capture_output=True, text=True, env=ENV)
    check("4 never overwritten", p.returncode != 0 and "never overwritten" in p.stderr, p.stderr[-200:])
    t = (out / "tables.md").read_text()
    check("4 tables.md lists every row", all(f"| {r} |" in t for r in ("E3", "E6", "F2a", "F2b", "T1q1", "T1q8", "T1p8", "E5", "E4")))


try:
    for t in (t1, t2, t3_4):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
