"""Test of F1 v2 (pm_f1_v2.py, run_pm_f1_v2.sh; design 50; Coder 2026-12-08). CPU. No result value is printed (keys, shapes, flags).
  1 SHA256SUMS_pm_f1_v2 holds the new files; SHA256SUMS_pm_f1 unchanged; bash -n; pm_f1's functions used by fit / evaluate are the v2 ones
  2 u = [PCA8(step k - 1), PCA8(step k)]: on an episode with known actions, the u columns of the sample at frame k equal the projections of a[k - 1] and
    a[k] (exact); every token of a frame has the same u
  3 feature counts: cloth 424 / 440 / 576, parabola (no action) 152 / 168 / 304
  4 the Gram ridge equals an explicit solution with the v2 samples (CV errors, lambda, beta relative 1e-8; intercept absolute 1e-8)
  5 the output folder is runs/ptc_mech/f1_v2 by default (pm_f1's f1 is not used); vsg and diff default there
  6 real data, small (mid4 10 fit / 2 per key; parabola 5 / 2): json keys, features {424, 440, 576} and {152, 168, 304}, u_rule, u_columns, version,
    code_sha256 of both files, npz u_axes (30, 8)
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
         envs/dino_wm/bin/python results/ptc_mech/tests/test_pm_f1_v2.py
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
sys.path.insert(0, str(PM))
import pm_f1_v2 as V  # noqa: E402

F = V.F
base = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
TD = Path(tempfile.mkdtemp(prefix="pm_f1_v2_", dir=base))
FAILS, N = [], [0]


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-400:]})" if info and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def rel(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-300))


def run(args):
    e = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4")
    p = subprocess.run([str(PY)] + [str(x) for x in args], capture_output=True, text=True, env=e, cwd=ROOT)
    return p.returncode, p.stdout + p.stderr


def synth(E, seed, T=13, ntok=5, d=16):
    rng = np.random.default_rng(seed)
    eps = [(rng.normal(size=(T, ntok, d)).cumsum(0).astype(np.float32) * 0.1, rng.normal(size=(12, 30)).astype(np.float32)) for _ in range(E)]
    return F.Source("s", list(range(E)), lambda i: eps[i], {"episodes": [f"s/{i}" for i in range(E)]})


def t1():
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_pm_f1_v2", "SHA256SUMS_pm_f1"], cwd=PM, capture_output=True, text=True)
    check("1 sha256 of the v2 set and the passed pm_f1 set", p.returncode == 0, p.stdout[-300:] + p.stderr)
    names = {l.split()[1] for l in open(PM / "SHA256SUMS_pm_f1_v2") if l.strip()}
    check("1 SHA256SUMS_pm_f1_v2 files", names == {"pm_f1_v2.py", "run_pm_f1_v2.sh", "tests/test_pm_f1_v2.py", "README_pm_f1_v2.md"}, names)
    check("1 bash -n", subprocess.run(["bash", "-n", str(PM / "run_pm_f1_v2.sh")]).returncode == 0)
    check("1 fit / evaluate use the v2 samples", F.episode_samples is V.episode_samples)


def t2_3():
    T, ntok, d = 13, 5, 16
    rng = np.random.default_rng(1)
    x = rng.normal(size=(T, ntok, d)).astype(np.float32)
    a = np.arange(12 * 30, dtype=np.float64).reshape(12, 30) ** 0.5
    P = {"mean": np.zeros(d), "axes": np.eye(d)[:, :16], "umean": np.ones(30), "uaxes": rng.normal(size=(30, 8))}
    X, Y, cols = V.episode_samples(x, a, P)
    # u columns sit right after q (16) in pm_f1.features' order: q, u, q⊗q, q⊗u
    u = X[:, 16:32].reshape(T - 4, ntok, 16)
    want = np.stack([np.concatenate([(a[k - 1] - 1) @ P["uaxes"], (a[k] - 1) @ P["uaxes"]]) for k in range(2, T - 2)])
    check("2 u = [PCA8(step k - 1), PCA8(step k)] exactly", rel(u[:, 0], want) < 1e-12 and bool(np.all(u == u[:, :1])))
    check("3 cloth feature counts 424 / 440 / 576", [len(cols["a"]), len(cols["a1"]), len(cols["b"])] == [424, 440, 576])
    _, _, cp = V.episode_samples(x, None, P)
    check("3 parabola feature counts 152 / 168 / 304", [len(cp["a"]), len(cp["a1"]), len(cp["b"])] == [152, 168, 304])


def t4():
    src = synth(15, 2)
    m = F.fit(src, log=lambda *_: None)
    Xs, Ys, fold = [], [], []
    for i in range(len(src)):
        X, Y, cols = V.episode_samples(*src.load(i), m["P"])
        Xs.append(X)
        Ys.append(Y)
        fold += [i % 5] * len(X)
    X, Y, fold = np.concatenate(Xs), np.concatenate(Ys), np.array(fold)
    mu, sd, my, sy = X.mean(0), X.std(0), Y.mean(0), Y.std(0)
    worst, same = 0.0, True
    for v, c in cols.items():
        Z, Yz = (X[:, c] - mu[c]) / sd[c], (Y - my) / sy

        def fw(mask, lam):
            zm, ym = Z[mask].mean(0), Yz[mask].mean(0)
            Zc, Yc = Z[mask] - zm, Yz[mask] - ym
            b = np.linalg.solve(Zc.T @ Zc / len(Zc) + lam * np.eye(len(c)), Zc.T @ Yc / len(Zc))
            return b, ym - zm @ b
        cv = []
        for lam in F.LAMBDAS:
            t = 0.0
            for f in range(5):
                b, b0 = fw(fold != f, lam)
                r = Yz[fold == f] - Z[fold == f] @ b - b0
                t += float((r * r).sum())
            cv.append(t)
        best = F.LAMBDAS[int(np.argmin(cv))]
        b, b0 = fw(np.ones(len(Z), bool), best)
        same &= best == m["lambda"][v]
        worst = max(worst, rel(m["cv_sse"][v], cv), rel(m["beta"][v], b), float(np.abs(m["intercept"][v] - b0).max()) * 1e0)
    check("4 Gram ridge = explicit with the v2 samples", same and worst < 1e-8, (same, worst))


def t5():
    check("5 default output folder runs/ptc_mech/f1_v2", F.OUT == F.ROOT / "runs" / "ptc_mech" / "f1_v2" or "PM_F1_OUT" in os.environ)
    rc, out = run([PM / "pm_f1_v2.py", "vsg", "--out", TD / "v_sg.json"])
    check("5 vsg through v2", rc == 0 and json.load(open(TD / "v_sg.json"))["passed"] is True, out[-200:])


def t6():
    for cond, mf, mv, vals, feats, ucols in (("mid4", 10, 2, ("in_range", "x4.2"), {"a": 424, "a1": 440, "b": 576}, 16),
                                               ("parabola", 5, 2, ("ID",), {"a": 152, "a1": 168, "b": 304}, 0)):
        od = TD / f"real_{cond}"
        rc, out = run([PM / "pm_f1_v2.py", "run", "--cond", cond, "--max_fit", mf, "--max_val", mv, "--threads", 4, "--out_dir", od])
        j = json.load(open(od / f"{cond}.json")) if (od / f"{cond}.json").exists() else {}
        z = np.load(od / f"{cond}.npz") if (od / f"{cond}.npz").exists() else {}
        ok = (rc == 0 and j.get("features") == feats and j.get("u_columns") == ucols and "u_rule" in j and j.get("version", "").startswith("pm_f1_v2")
              and {"pm_f1.py", "pm_f1_v2.py"} <= set(j.get("code_sha256", {})) and set(j.get("values", {})) == set(vals)
              and (("u_axes" in z and z["u_axes"].shape == (30, 8)) if ucols else "u_axes" not in z))
        check(f"6 {cond} small through v2: keys, features, u fields", ok, (rc, sorted(j), out[-300:]))


try:
    for t in (t1, t2_3, t4, t5, t6):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
