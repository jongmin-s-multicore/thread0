"""Test of candidate P (pm_p_roll.py, pm_p.py, run_pm_p.sh; design 29, 51; Coder 2026-12-08). CPU, small (one or two episodes). No result value is
printed (keys, shapes, flags only).
  1 SHA256SUMS_pm_p holds the new files; the passed sets it uses are unchanged; bash -n
  2 V-accel passes; on a quartic the second difference is not 2c (the check can fail)
  3 V-oracle (B_s1, M_s0, C_s0, one episode) passes: the replacement with the model's own value is the plain rollout bit for bit
  4 roll, two episodes: C_s0 (mid4) and all9lr_s1, PTC9_s0, RTF_s0 (its sha256 list checked), RTFq_s1 (nine): tokens (2, 13, 196, 384) float32 with frames
    0-3 equal to the real standardized tokens, pmom for the C-kind rows only (frame 3 = the context p, 0-2 NaN), px (2, 13) with 0-3 NaN, roll_<row>.json
  5 C_s0's rollout equals pm_cpu.rollout (passed, E7's) on the same episodes (bit for bit)
  6 vrerun writes the rows that exist with rel_max, passed, n_cells per set and marks the others missing
  7 probe mid4 (4 rows per set): w (196, 384) of unit length, json keys, lambda in the grid, V-probe keys
  8 the oracle for C_s0 (one episode) with that w, then m1, m2, m3 on the subset (C_s0; RTF_s0 with a nine probe of 4 rows): json keys, per-seed npz
    keys and shapes, sigma -1 only for a010, the "seeds" field
  9 the oracle's random directions are unit, orthogonal to w and to each other (1e-10), and the same twice
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
         envs/dino_wm/bin/python results/ptc_mech/tests/test_pm_p.py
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
TD = Path(tempfile.mkdtemp(prefix="pm_p_", dir=base))
OUTD = TD / "p"
FAILS, N = [], [0]


def sourced_env():
    p = subprocess.run(["bash", "-c", "source repro/env.sh >/dev/null 2>&1; env -0"], cwd=REPO, capture_output=True)
    env = dict(kv.split("=", 1) for kv in p.stdout.decode().split("\0") if "=" in kv)
    env.update(CUDA_VISIBLE_DEVICES="", DINO_WORK=str(ROOT), OMP_NUM_THREADS="4", PM_P_OUT=str(OUTD))
    return env


ENV = sourced_env()


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-500:]})" if info and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def run(args, py_code=None):
    cmd = [str(PY)] + ([ "-c", py_code] if py_code else []) + [str(x) for x in args]
    p = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, env=ENV)
    return p.returncode, p.stdout + p.stderr


def t1():
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_pm_p", "SHA256SUMS_pm_cpu"], cwd=PM, capture_output=True, text=True)
    check("1 sha256 of SHA256SUMS_pm_p and pm_cpu", p.returncode == 0, p.stdout[-300:] + p.stderr)
    names = {l.split()[1] for l in open(PM / "SHA256SUMS_pm_p") if l.strip()}
    check("1 SHA256SUMS_pm_p files", names == {"pm_p_roll.py", "pm_p.py", "run_pm_p.sh", "tests/test_pm_p.py", "README_pm_p.md"}, names)
    check("1 bash -n", subprocess.run(["bash", "-n", str(PM / "run_pm_p.sh")]).returncode == 0)


def t2():
    rc, out = run([PM / "pm_p.py", "vaccel"])
    j = json.load(open(OUTD / "v_accel.json")) if (OUTD / "v_accel.json").exists() else {}
    check("2 V-accel passes", rc == 0 and j.get("passed") is True, out[-300:])
    sys.path.insert(0, str(PM))
    import pm_p as PP
    t = np.arange(13, dtype=np.float64)[None, :, None]
    a = PP.accel_proj(t ** 4 * np.ones((1, 1, 3)), np.ones(3), False)
    check("2 a quartic's second difference is not constant (the check can fail)", float(np.nanstd(a[:, 4:])) > 1e-3)


def t3():
    rc, out = run([PM / "pm_p_roll.py", "voracle", "--max_eps", 1, "--threads", 4, "--out", TD / "v_oracle.json"])
    j = json.load(open(TD / "v_oracle.json")) if (TD / "v_oracle.json").exists() else {}
    check("3 V-oracle passes (B_s1, M_s0, C_s0)", rc == 0 and j.get("passed") is True and set(j.get("rows", {})) == {"B_s1", "M_s0", "C_s0"}, out[-400:])


def t4_5():
    for cond, row in (("mid4", "C_s0"), ("nine", "all9lr_s1"), ("nine", "PTC9_s0"), ("nine", "RTF_s0"), ("nine", "RTFq_s1")):
        rc, out = run([PM / "pm_p_roll.py", "roll", "--cond", cond, "--row", row, "--max_eps", 2, "--threads", 4, "--workers", 2, "--out", OUTD])
        ok = rc == 0 and (OUTD / f"roll_{row}.json").exists()
        info = out[-400:]
        if ok:
            ck = row.split("_s")[0] in ("C", "PTC9", "RTF")
            for lab in json.load(open(OUTD / f"roll_{row}.json"))["sets"]:
                z = np.load(OUTD / "tokens" / row / f"{lab}.npy")
                px = np.load(OUTD / "px" / row / f"{lab}.npy")
                ok &= z.shape == (2, 13, 196, 384) and z.dtype == np.float32 and px.shape == (2, 13) and bool(np.isnan(px[:, :4]).all())
                ok &= bool(np.isfinite(px[:, 4:]).all()) and bool(np.isfinite(z).all())
                pm = OUTD / "pmom" / row / f"{lab}.npy"
                if ck:
                    p = np.load(pm)
                    ok &= bool(np.isnan(p[:, :3]).all() and np.isfinite(p[:, 3:]).all())
                else:
                    ok &= not pm.exists()
        check(f"4 roll {row} ({cond}): files, shapes, NaN layout", ok, info)
    code = r'''
import sys, json, numpy as np
sys.path.insert(0, sys.argv[1])
import pm_p_roll as R
R.setup("mid4")
import pm_cpu as PC
row = R.Row("C_s0")
x, raw, names, num = R.load_set("pr420/a420", 2)
A = row.actions("pr420/a420", names, raw)
z, pm = R.rollout(row, x, A)
zc, _ = PC.rollout(row.impl, x, A)
st = np.load(sys.argv[2])
print(json.dumps({"same_as_pm_cpu": bool((z[:, 4:] == zc).all()), "frames03_real": bool(np.array_equal(st[:, :4], x[:, :4].numpy())),
                  "stored_equal": bool(np.array_equal(st, z.numpy()))}))
'''
    rc, out = run([PM, OUTD / "tokens" / "C_s0" / "a420.npy"], py_code=code)
    try:
        r = json.loads(out.strip().split("\n")[-1])
    except (ValueError, IndexError):
        r = {}
    check("5 C_s0 rollout = pm_cpu.rollout; stored tokens = the rollout; frames 0-3 real", rc == 0 and all(r.get(k) for k in ("same_as_pm_cpu", "frames03_real",
          "stored_equal")), out[-400:])


def t6():
    rc, out = run([PM / "pm_p_roll.py", "vrerun", "--out", OUTD])
    j = json.load(open(OUTD / "v_rerun.json")) if (OUTD / "v_rerun.json").exists() else {}
    rows = j.get("rows", {})
    have = {"C_s0", "all9lr_s1", "PTC9_s0", "RTF_s0", "RTFq_s1"}
    ok = all(set(rows.get(r, {})) and all({"rel_max", "passed", "n_cells"} <= set(v) for v in rows[r].values()) for r in have)
    ok &= all(rows.get(r, {}).get("missing") for r in rows if r not in have) and j.get("passed") is False
    check("6 vrerun: rows present with keys, the rest missing", ok and rc == 3, (rc, sorted(rows)[:4], out[-200:]))


def t7_9():
    for cond in ("mid4", "nine"):
        rc, out = run([PM / "pm_p.py", "probe", "--cond", cond, "--max_rows", 4])
        j = json.load(open(OUTD / f"probe_{cond}.json")) if (OUTD / f"probe_{cond}.json").exists() else {}
        w = np.load(OUTD / f"probe_{cond}_w.npy") if (OUTD / f"probe_{cond}_w.npy").exists() else np.zeros(1)
        ok = (rc == 0 and w.shape == (196, 384) and abs(float(np.linalg.norm(w)) - 1) < 1e-10 and j.get("pca_k") == 64 and j.get("lambda") in [10.0 ** e for e in range(-3, 4)]
              and {"r2_heldout", "slope_out", "time_corr_median", "passed1", "passed2", "passed3", "passed"} <= set(j.get("v_probe", {}))
              and len(j.get("set_means", {})) == (4 if cond == "mid4" else 3))
        check(f"7 probe {cond} (4 rows): w unit, keys", ok, (rc, sorted(j), out[-300:]))
    rc, out = run([PM / "pm_p_roll.py", "oracle", "--row", "C_s0", "--w", OUTD / "probe_mid4_w.npy", "--max_eps", 1, "--threads", 4, "--workers", 2, "--out", OUTD])
    z = np.load(OUTD / "m3" / "C_s0.npz") if (OUTD / "m3" / "C_s0.npz").exists() else {}
    want = {f"px/{v}/{s}" for v in ["orig", "w"] + [f"r{i}" for i in range(5)] for s in ("a420", "ind")} | {"z1/orig/ind", "z1/w/ind", "z1/copy/ind"}
    check("8 oracle C_s0: npz keys", rc == 0 and set(z.keys() if hasattr(z, "keys") else []) == want, out[-300:])
    code = r'''
import sys, json, numpy as np
sys.path.insert(0, sys.argv[1])
import pm_p as P
P.PR.ROWS = {"mid4": ["C_s0"], "nine": ["RTF_s0"]}
P.SEEDS = {"C": [0], "RTF": [0]}
assert P.cmd_m1(None) == 0 and P.cmd_m2(None) == 0 and P.cmd_m3(None) == 0
m1, m2, m3 = (json.load(open(P.OUT / f)) for f in ("m1.json", "m2.json", "m3.json"))
z = np.load(P.OUT / "m1_C_s0.npz")
zr = np.load(P.OUT / "m1_RTF_s0.npz")
ok_npz = all(z[f"{k}/{s}"].shape == (2, 13) and np.isnan(z[f"{k}/{s}"][:, :4]).all() for k in ("phi", "a_real_w", "a_model_w") for s in ("ind", "a200", "a248", "a420"))
ok_npz &= all(f"phi/{s}" in zr for s in ("ind", "a420", "a010"))
print(json.dumps({"m1": sorted(m1), "rows": sorted(m1["rows"]), "row_keys": sorted(m1["rows"]["C"]["a420"]), "sigma": m1["sigma"], "ks": sorted(m1["k_spring"].get("C", {})),
                  "m2": sorted(m2["rows"]["C"]["a420"]), "m3": sorted(m3["rows"]["C"]), "npz": ok_npz, "seeds": m1["seeds"]}))
'''
    rc, out = run([PM, OUTD], py_code=code)
    try:
        r = json.loads(out.strip().split("\n")[-1])
    except (ValueError, IndexError):
        r = {}
    ok = (rc == 0 and r.get("rows") == ["C", "RTF"] and r.get("row_keys") == ["ci", "episodes", "phi_tilde"] and r.get("npz")
          and {k for k, v in r.get("sigma", {}).items() if v == -1} == {"a010"} and r.get("ks") == ["k", "points", "r2"]
          and r.get("m2") == ["beta_ci", "beta_median", "beta_per_episode", "rho_median", "rho_per_episode"]
          and {"u_orig", "u_w", "du_w", "u_r", "du_r_mean", "e_ind_before", "e_ind_after_w", "E1_before", "E1_after_w"} <= set(r.get("m3", []))
          and r.get("seeds") == {"C": [0], "RTF": [0]})
    check("8 m1, m2, m3 on the subset: keys, sigma, npz shapes, seeds", ok, (r, out[-400:]))
    sys.path.insert(0, str(PM))
    import pm_p_roll as R
    w = np.load(OUTD / "probe_mid4_w.npy")
    a, b = R.random_dirs(w), R.random_dirs(w)
    M = np.concatenate([w.reshape(1, -1) / np.linalg.norm(w), a.reshape(5, -1)])
    check("9 random directions: unit, orthogonal to w and each other, repeatable", np.abs(M @ M.T - np.eye(6)).max() < 1e-10 and np.array_equal(a, b))


try:
    for t in (t1, t2, t3, t4_5, t6, t7_9):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
