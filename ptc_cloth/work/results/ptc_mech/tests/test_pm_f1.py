"""Test of F1 (pm_f1.py; design 14.2, 14.6, 17.3-17.5; Coder 2026-12-08). CPU. No result value is printed (keys, shapes, flags).
  1 V-sg: the command passes on a quadratic; sg() of a quartic is not exact (the check can fail)
  2 features: the column counts of (a), (a'), (b) with and without actions (cloth 288 / 304 / 440, parabola 152 / 168 / 304), (a) inside (a') inside (b)
  3 ridge from the Gram sums against an explicit solution on synthetic episodes: the CV errors per lambda, the chosen lambda, the coefficients
    (relative 1e-8) and intercepts (absolute 1e-8; they are near 0 on the whole fit set), and R^2 on value episodes
  4 V-ridge / V-pca: the fit is a function of the fit episodes only: two value sources that differ give the same fit (lambda, beta, PCA, shares), and
    evaluate() does not change the model; folds are the fit list's place modulo 5
  5 bootstrap: each draw holds E episodes; unit weights give the set's own R^2; default_rng(0) draws are the same twice
  6 synthetic dynamics: a velocity-squared term in the true acceleration gives dR2_vel above 0.05; without it dR2_vel below 0.02
  7 real data, small (mid4 10 fit / 2 per value key; nine 18 / 1; parabola 5 / 2 when the 300-399 piece is not needed): json and npz keys and shapes,
    no fit / value overlap, sizes and splits as in 14.2, the action and token statistics files recorded
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
         envs/dino_wm/bin/python results/ptc_mech/tests/test_pm_f1.py
"""
import copy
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
import pm_f1 as F  # noqa: E402

base = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
TD = Path(tempfile.mkdtemp(prefix="pm_f1_", dir=base))
FAILS, N = [], [0]


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-400:]})" if info and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def rel(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-300))


def run(args, env=None):
    e = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4")
    e.update(env or {})
    p = subprocess.run([str(PY)] + [str(x) for x in args], capture_output=True, text=True, env=e, cwd=ROOT)
    return p.returncode, p.stdout + p.stderr


def synth_source(label, E, T=13, ntok=6, d=16, act=True, seed=0, vel=0.0, shift=0.0):
    """episodes from x_{t+1} = 2 x_t - x_{t-1} + acc: a spring, damping, the action, and vel times a velocity-squared term (velocity clipped to [-1, 1])"""
    rng = np.random.default_rng(seed)
    Wr = np.random.default_rng(100).normal(size=(d, d)) * 0.02
    W = 0.08 * np.eye(d) + (Wr + Wr.T) / 2
    Q = np.random.default_rng(101).normal(size=(d, d, d)) / d
    Bu = np.random.default_rng(102).normal(size=(30, d)) * 0.05
    eps = []
    for e in range(E):
        x = np.zeros((T, ntok, d))
        x[0] = rng.normal(size=(ntok, d))
        x[1] = x[0] + rng.normal(size=(ntok, d)) * 0.3
        a = rng.normal(size=(12, 30)).astype(np.float32) if act else None
        for t in range(1, T - 1):
            v = np.clip(x[t] - x[t - 1], -1, 1)
            acc = -x[t] @ W - 0.1 * v + vel * np.einsum("ni,nj,ijk->nk", v, v, Q) + (a[min(t, 11)] @ Bu if act else 0)
            x[t + 1] = 2 * x[t] - x[t - 1] + acc + rng.normal(size=(ntok, d)) * 0.003
        eps.append(((x + shift).astype(np.float32), a))
    return F.Source(label, list(range(E)), lambda i: eps[i], {"episodes": [f"{label}/{i}" for i in range(E)]})


def explicit(src, model):
    """the same fit by explicit matrices"""
    P = model["P"]
    Xs, Ys, fold = [], [], []
    for i in range(len(src)):
        x, a = src.load(i)
        X, Y, cols = F.episode_samples(x, a, P)
        Xs.append(X)
        Ys.append(Y)
        fold += [i % F.NFOLD] * X.shape[0]
    X, Y, fold = np.concatenate(Xs), np.concatenate(Ys), np.array(fold)
    m, s = X.mean(0), X.std(0)
    my, sy = Y.mean(0), Y.std(0)
    out = {"fmean": m, "fstd": s, "lambda": {}, "cv": {}, "beta": {}, "b0": {}}
    for v, c in cols.items():
        Z, Yz = (X[:, c] - m[c]) / s[c], (Y - my) / sy

        def fitw(mask, lam):
            Zt, Yt = Z[mask], Yz[mask]
            zm, ym = Zt.mean(0), Yt.mean(0)
            Zc, Yc = Zt - zm, Yt - ym
            n = len(Zt)
            b = np.linalg.solve(Zc.T @ Zc / n + lam * np.eye(len(c)), Zc.T @ Yc / n)
            return b, ym - zm @ b
        cv = []
        for lam in F.LAMBDAS:
            tot = 0.0
            for f in range(F.NFOLD):
                b, b0 = fitw(fold != f, lam)
                r = Yz[fold == f] - Z[fold == f] @ b - b0
                tot += float((r * r).sum())
            cv.append(tot)
        best = F.LAMBDAS[int(np.argmin(cv))]
        b, b0 = fitw(np.ones(len(Z), bool), best)
        out["lambda"][v], out["cv"][v], out["beta"][v], out["b0"][v] = best, cv, b, b0
    return out


def explicit_r2(src, model):
    P = model["P"]
    res = {}
    Xs, Ys = zip(*[F.episode_samples(*src.load(i), P)[:2] for i in range(len(src))])
    X, Y = np.concatenate(Xs), np.concatenate(Ys)
    Yz = (Y - P["ymean"]) / P["ystd"]
    for v, c in model["cols"].items():
        Z = (X[:, c] - P["fmean"][c]) / P["fstd"][c]
        r = Yz - Z @ model["beta"][v] - model["intercept"][v]
        res[v] = 1 - (r * r).sum() / ((Yz - Yz.mean(0)) ** 2).sum()
    return res


def t1():
    rc, out = run([PM / "pm_f1.py", "vsg", "--out", TD / "v_sg.json"])
    j = json.load(open(TD / "v_sg.json")) if (TD / "v_sg.json").exists() else {}
    check("1 V-sg command passes", rc == 0 and j.get("passed") is True, out[-200:])
    t = np.arange(13, dtype=np.float64)[:, None]
    _, qdd = F.sg(t ** 4)
    check("1 sg of a quartic is not exact (the check can fail)", rel(qdd, 12 * t[2:11] ** 2) > 1e-3)


def t2():
    q, qd, u = np.ones((3, 16)), np.ones((3, 16)), np.ones((3, 8))
    _, c = F.features(q, qd, u)
    _, cp = F.features(q, qd, None)
    ok = [len(c["a"]), len(c["a1"]), len(c["b"])] == [288, 304, 440] and [len(cp["a"]), len(cp["a1"]), len(cp["b"])] == [152, 168, 304]
    nest = set(c["a"]) <= set(c["a1"]) <= set(c["b"]) and set(cp["a"]) <= set(cp["a1"]) <= set(cp["b"])
    check("2 feature counts and nesting", ok and nest, (len(c["a"]), len(c["a1"]), len(c["b"]), len(cp["a"])))


def t3_4():
    fit_src = synth_source("fit", 15, seed=1, vel=1.0)
    model = F.fit(fit_src, log=lambda *_: None)
    ex = explicit(fit_src, model)
    worst = max(max(rel(model["cv_sse"][v], ex["cv"][v]), rel(model["beta"][v], ex["beta"][v]), float(np.abs(model["intercept"][v] - ex["b0"][v]).max()))
                for v in model["cols"])
    same_lam = all(model["lambda"][v] == ex["lambda"][v] for v in model["cols"])
    check("3 ridge from Gram sums = explicit (CV errors, lambda, beta, intercept)", worst < 1e-8 and same_lam
          and rel(model["P"]["fmean"], ex["fmean"]) < 1e-10 and rel(model["P"]["fstd"], ex["fstd"]) < 1e-8, (worst, same_lam))
    val = synth_source("val", 6, seed=2, vel=1.0)
    st = F.evaluate(model, val)
    r = F.r2_from(st)
    er = explicit_r2(val, model)
    check("3 R^2 from per-episode sums = explicit", max(abs(float(r[v][0]) - er[v]) for v in er) < 1e-10)
    before = copy.deepcopy({v: model["beta"][v] for v in model["beta"]})
    F.evaluate(model, synth_source("val2", 4, seed=9, vel=0.0, shift=5.0))
    check("4 evaluate() leaves the model unchanged", all(np.array_equal(before[v], model["beta"][v]) for v in before))
    m2 = F.fit(synth_source("fit", 15, seed=1, vel=1.0), log=lambda *_: None)
    check("4 V-ridge / V-pca: the same fit episodes give the same fit whatever the value set",
          all(np.array_equal(model["beta"][v], m2["beta"][v]) and model["lambda"][v] == m2["lambda"][v] for v in model["cols"])
          and np.array_equal(model["P"]["axes"], m2["P"]["axes"]) and model["P"]["token_share"] == m2["P"]["token_share"]
          and model["P"]["qdd_share"] == m2["P"]["qdd_share"])
    src = open(PM / "pm_f1.py").read()
    check("4 folds are the fit list's place modulo 5", "f = i % NFOLD" in src)


def t5():
    st = F.evaluate(F.fit(synth_source("fit", 12, seed=3), log=lambda *_: None), synth_source("val", 7, seed=4))
    rng = np.random.default_rng(0)
    idx = rng.integers(0, 7, size=(F.BOOT, 7))
    w = np.stack([np.bincount(r, minlength=7) for r in idx[:50]])
    check("5 each draw holds E episodes", bool(np.all(w.sum(1) == 7)))
    one = F.r2_from(st, np.ones((1, 7)))
    own = F.r2_from(st)
    check("5 unit weights give the set's own R^2", all(float(one[v][0]) == float(own[v][0]) for v in own))
    b1, b2 = F.bootstrap(st), F.bootstrap(st)
    check("5 bootstrap repeats bit-equal", all(np.array_equal(b1[v], b2[v]) for v in b1))


def t6():
    def d_of(vel):
        m = F.fit(synth_source("fit", 20, seed=5, vel=vel), log=lambda *_: None)
        r = F.r2_from(F.evaluate(m, synth_source("val", 10, seed=6, vel=vel)))
        return float(r["b"][0] - r["a1"][0])
    check("6 velocity-squared term present -> dR2_vel > 0.05", d_of(1.0) > 0.05)
    check("6 velocity-squared term absent -> dR2_vel < 0.02", d_of(0.0) < 0.02)


def real(cond, mf, mv, want_val):
    od = TD / f"real_{cond}"
    rc, out = run([PM / "pm_f1.py", "run", "--cond", cond, "--max_fit", mf, "--max_val", mv, "--threads", 4, "--out_dir", od])
    j = json.load(open(od / f"{cond}.json")) if (od / f"{cond}.json").exists() else {}
    z = np.load(od / f"{cond}.npz") if (od / f"{cond}.npz").exists() else {}
    keys = {"cond", "fit", "fit_episodes", "fit_samples", "lambda", "cv_sse", "features", "pca", "gate_17_3", "overlap_fit_value", "values", "code_sha256"}
    vk = {"episodes", "samples", "R2_a", "R2_a1", "R2_b", "dR2_vel", "ci95", "bootstrap", "meta"}
    ok = (rc == 0 and keys <= set(j) and set(j["values"]) == set(want_val) and all(vk <= set(j["values"][v]) for v in want_val)
          and j["overlap_fit_value"] == [] and z["pca_axes"].shape == (384, 16) and all(z[f"{v}/boot_dR2_vel"].shape == (F.BOOT,) for v in want_val)
          and all(z[f"beta/{v}"].shape[1] == 16 for v in ("a", "a1", "b")))
    return ok, j, z, out


def t7():
    ok, j, z, out = real("mid4", 10, 2, ("in_range", "x4.2"))
    fe = j.get("fit", {}).get("episodes", [])
    sizes_ok = all(e.split("_train/")[0] in F.MID4_SIZES for e in fe) and j.get("fit", {}).get("per_size") == 100
    vals = j.get("values", {}).get("in_range", {}).get("meta", {}).get("episodes", [])
    check("7 mid4 small: keys, shapes, no overlap, train vs test splits", ok and sizes_ok and len(fe) == 10 and all("_test/" in e for e in vals)
          and j["features"] == {"a": 288, "a1": 304, "b": 440} and z["u_axes"].shape == (30, 8), (sorted(j), out[-300:]))
    check("7 mid4 records the statistics files", str(F.M4 / "token_stats.npz") == j.get("fit", {}).get("stats")
          and j["values"]["in_range"]["meta"]["stats_sha256"] == j["fit"]["stats_sha256"])
    ok, j, z, out = real("nine", 18, 1, ("nine", "x4.2"))
    check("7 nine small: keys, shapes, nine value keys", ok and len(j["values"]["nine"]["meta"]["keys"]) == 9 and j["fit"]["per_size"] == 45, out[-300:])
    ok, j, z, out = real("parabola", 5, 2, ("ID",))
    check("7 parabola small: keys, shapes, no action features", ok and j["features"] == {"a": 152, "a1": 168, "b": 304} and "u_axes" not in z
          and len(j["values"]["ID"]["meta"]["videos"]) == 2, out[-300:])


try:
    for t in (t1, t2, t3_4, t5, t6, t7):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
