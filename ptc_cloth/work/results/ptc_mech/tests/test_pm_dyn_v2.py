"""Test of pm_dyn_v2.py and run_pm_dyn_v2.sh (version 2: p_int = the step's p', p_in kept; Designer 2026-12-08; Coder1). Version 1's test, with:
  1 SHA256SUMS_pm_dyn_v2 and SHA256SUMS_pm_dyn (version 1, unchanged); 2 e1 keys npin, nvgprev, dpinvgprev, vsum (.., 4);
  3 independently: e1/ol/ind/np = |p'| of the orig loop (the step's output), npin = |p entering|, e1/tf/ind/np = |p'| of the TF step, nvgprev =
    |p_causal_last(x_{f-4..f-1})|, fit = the sums of v_pred . p' etc. from the orig loop; 6 summary has p_in-v_GT_prev.
Version 1's description:
Test of pm_dyn.py and run_pm_dyn.sh (PT-C dynamics, plan ebdc8fa8; Coder1 2026-12-08). CPU, two episodes per set, the real checkpoints (C_s0, B_s2) and
evaluation tokens; outputs in a temporary folder. No result value is printed (only pass flags, keys and shapes).
  1 SHA256SUMS_pm_dyn holds the new files; SHA256SUMS_pm_p (passed) unchanged; bash -n run_pm_dyn.sh
  2 roll C_s0 --max_eps 2 (all seven sets): exit 0; json checks vhook, vzero, vsg, vorig, vcopy true (vhook_p recorded, not required with 2 episodes);
    every key of the docstring for every set and condition with its shape; frames 0-3 NaN and 4-12 finite in mse/*; sgreal = 4, 3, 2, 1, 0, 0, 0, 0, 0
  3 independent recomputation (written here, not with pm_dyn's functions) on nine/ind, 2 episodes:
      pers0: a loop that feeds p = 0 at every step -> the same mse/pers0 (bit equal)
      sg: a loop with lehami p_causal_last of the last four frames of its own column -> mse/sg bit equal
      astep5_m1: the model's p, times -1 at step 5 only -> mse/astep5_m1 bit equal
      init0: the start p 0 -> mse/init0 bit equal
      copy3 = (x_3 - x_f)^2; e1/ol nvg = |p_causal_last(x_{f-3..f})| per token; tf orig mse = the one step from the real p
  4 negative controls: the orig rollout's p_in is not all 0 (V-zero would fail on it); a rollout with one token of q changed by 1e-3 is not bit equal to
    pm_p_roll.rollout (V-hook would fail)
  5 roll B_s2 --max_eps 2: mse/orig, copy3, copy1 for every set; no C keys
  6 summary on that folder (C_s0, B_s2): E1 (ol, tf; ID, OOD, sets; all, early, middle, late; three pairs), fit (c, R2), E2_E3_E4 (conditions, tf, persistence,
    E3, E4 window, u_a420 for orig / pers0 / sg), E5 for both rows, C_seed_mean_range; every number finite
  7 run_pm_dyn.sh with a fake python: rolls the eight rows in order, then summary, DYN_DONE; a failing roll stops with exit 3
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
         envs/dino_wm/bin/python -I results/ptc_mech/tests/test_pm_dyn_v2.py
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
TD = Path(tempfile.mkdtemp(prefix="pm_dyn_v2_", dir=os.environ.get("TMPDIR") or tempfile.gettempdir()))
OUT = TD / "dyn"
FAILS, N = [], [0]
SETS = ("ind", "a060", "a160", "a010", "a026", "a248", "a420")


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-600:]})" if info and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def sourced_env():
    p = subprocess.run(["bash", "-c", "source repro/env.sh >/dev/null 2>&1; env -0"], cwd=REPO, capture_output=True)
    env = dict(kv.split("=", 1) for kv in p.stdout.decode().split("\0") if "=" in kv)
    env.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="8", PM_DYN_OUT=str(OUT))
    return env


ENV = sourced_env()


def run(args, code=None, env=None):
    cmd = [str(PY), "-I", "-B"] + (["-c", code] if code else []) + [str(x) for x in args]
    return subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, env=env or ENV)


def t1():
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_pm_dyn_v2", "SHA256SUMS_pm_dyn", "SHA256SUMS_pm_p"], cwd=PM, capture_output=True, text=True)
    check("1 sha256 (pm_dyn_v2, pm_dyn, pm_p)", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(PM / "SHA256SUMS_pm_dyn_v2") if l.strip()}
    check("1 SHA256SUMS_pm_dyn_v2 files", names == {"pm_dyn_v2.py", "run_pm_dyn_v2.sh", "tests/test_pm_dyn_v2.py", "README_pm_dyn_v2.md"}, names)
    check("1 bash -n", subprocess.run(["bash", "-n", str(PM / "run_pm_dyn_v2.sh")]).returncode == 0)


def t2():
    p = run([PM / "pm_dyn_v2.py", "roll", "--row", "C_s0", "--max_eps", 2, "--workers", 1, "--out", OUT])
    j = json.load(open(OUT / "C_s0.json")) if (OUT / "C_s0.json").exists() else {}
    ps = j.get("passed", {})
    check("2 roll C_s0: exit 0, checks", p.returncode == 0 and all(ps.get(k) is True for k in ("vhook", "vzero", "vsg", "vorig", "vcopy")) and ps.get("vhook_p") is None,
          (p.returncode, ps, p.stderr[-400:]))
    if not (OUT / "C_s0.npz").exists():
        return
    z = np.load(OUT / "C_s0.npz")
    sys.path.insert(0, str(PM))
    conds = ["orig", "init0", "pers0", "ainit_m1", "ainit_0p5", "ainit_2", "astep5_m1", "astep5_0", "astep5_0p5", "astep5_2", "sg"]
    want = []
    for s in SETS:
        want += [f"copy3/{s}", f"copy1/{s}", f"fit/{s}", f"fitsum/{s}"] + [f"mse/{c}/{s}" for c in conds] + [f"mse_tf/{m}/{s}" for m in ("orig", "zero")]
        want += [f"vsum/ol/{c}/{s}" for c in conds] + [f"vsum/tf/{m}/{s}" for m in ("orig", "zero")]
        want += [f"e1/{m}/{s}/{q}" for m in ("ol", "tf") for q in ("np", "nvp", "nvg", "dpvp", "dpvg", "dvpvg", "npin", "nvgprev", "dpinvgprev")]
        want += [f"e3/{c}/{s}/disp" for c in conds] + [f"e3/{c}/{s}/{q}" for c in conds if c != "orig" for q in ("cosd", "dev")]
    want += [f"px/{c}/a420" for c in ("orig", "pers0", "sg")] + ["sgreal"]
    missing = [k for k in want if k not in z.files]
    check("2 every key", not missing, missing[:5])
    shp = all(z[k].shape == (2, 13) for k in z.files if k.startswith(("mse", "copy", "px/")) or (k.startswith("e3/")))
    shp &= all(z[k].shape == (2, 13, 196) for k in z.files if k.startswith("e1/")) and all(z[k].shape == (2, 13, 4) for k in z.files if k.startswith("vsum/"))
    shp &= all(z[k].shape == (4,) for k in z.files if k.startswith("fit/")) and all(z[k].shape == (384,) for k in z.files if k.startswith("fitsum/"))
    check("2 shapes", bool(shp))
    nan_ok = all(np.isnan(z[k][:, :4]).all() and np.isfinite(z[k][:, 4:]).all() for k in z.files if k.startswith(("mse/", "mse_tf/", "copy3/")))
    check("2 frames 0-3 NaN, 4-12 finite (mse, copy3)", bool(nan_ok))
    check("2 sgreal", list(z["sgreal"][4:]) == [4, 3, 2, 1, 0, 0, 0, 0, 0] and np.isnan(z["sgreal"][:4]).all())


INDEP = r'''
import sys, json, numpy as np
sys.path.insert(0, sys.argv[1])
import pm_p_roll as PR
PR.setup("mid4")
import torch
from lehami.derivative import p_causal_last
torch.set_num_threads(8)
row = PR.Row("C_s0")
x, raw, names, num = PR.load_set("nine/ind", 2)
A = row.actions("nine/ind", names, raw)
z = np.load(sys.argv[2])
m = row.impl.model
def step(q, p, a):
    b = q.shape[0]
    o = m.predictor(torch.cat([q.reshape(b, -1), p.reshape(b, -1)], -1).unsqueeze(1), a.reshape(b, 1, -1), None)[:, 0]
    d = 196 * 384
    return o[:, :d].reshape(b, 196, 384), o[:, d:].reshape(b, 196, 384)
def SG(w):
    b = w.shape[0]
    return p_causal_last(w.reshape(b, 4, -1).float()).reshape(b, 196, 384)
def ms(col):
    out = np.full((2, 13), np.nan)
    for f in range(4, 13):
        out[:, f] = ((col[f] - x[:, f]) ** 2).mean((-2, -1)).double().numpy()
    return out
res = {}
PS, PI = {}, {}
def loop(rule, p0scale=1.0, keep=False):
    col = {f: x[:, f] for f in range(4)}
    q, p = x[:, 3], SG(x[:, :4]) * p0scale
    with torch.no_grad():
        for k in range(1, 10):
            f = 3 + k
            pin = rule(k, f, col, p)
            q, p = step(q, pin, A[:, f - 1])
            col[f] = q
            if keep:
                PS[f], PI[f] = p, pin
    return col
orig = loop(lambda k, f, c, p: p, keep=True)
ok_np = ok_npin = ok_prev = True
S_vp = S_pp = 0.0
for f in range(4, 13):
    ok_np &= bool(np.array_equal(PS[f].norm(dim=-1).numpy(), z["e1/ol/ind/np"][:, f]))
    ok_npin &= bool(np.array_equal(PI[f].norm(dim=-1).numpy(), z["e1/ol/ind/npin"][:, f]))
    ok_prev &= bool(np.array_equal(SG(x[:, f - 4: f]).norm(dim=-1).numpy(), z["e1/ol/ind/nvgprev"][:, f]))
    vp = SG(torch.stack([orig[f - 3], orig[f - 2], orig[f - 1], orig[f]], 1)).double()
    S_vp += float((vp * PS[f].double()).sum()); S_pp += float((PS[f].double() ** 2).sum())
res["np_is_pprime"], res["npin"], res["nvgprev"] = ok_np, ok_npin, ok_prev
res["fit_sums"] = bool(abs(S_vp - z["fit/ind"][0]) <= 1e-9 * abs(S_vp) and abs(S_pp - z["fit/ind"][1]) <= 1e-9 * abs(S_pp))
okt = True
with torch.no_grad():
    for f in range(4, 13):
        _, pp = step(x[:, f - 1], SG(x[:, f - 4: f]), A[:, f - 1])
        okt &= bool(np.array_equal(pp.norm(dim=-1).numpy(), z["e1/tf/ind/np"][:, f]))
res["tf_np_is_pprime"] = okt
r = {}
r["pers0"] = loop(lambda k, f, c, p: torch.zeros_like(p))
r["sg"] = loop(lambda k, f, c, p: SG(torch.stack([c[f - 4], c[f - 3], c[f - 2], c[f - 1]], 1)))
r["astep5_m1"] = loop(lambda k, f, c, p: -p if k == 5 else p)
r["init0"] = loop(lambda k, f, c, p: p, 0.0)
for k_, col in r.items():
    res[k_] = bool(np.array_equal(ms(col), z[f"mse/{k_}/ind"], equal_nan=True))
c3 = np.full((2, 13), np.nan)
for f in range(4, 13):
    c3[:, f] = ((x[:, 3] - x[:, f]) ** 2).mean((-2, -1)).double().numpy()
res["copy3"] = bool(np.array_equal(c3, z["copy3/ind"], equal_nan=True))
ok = True
for f in range(4, 13):
    nv = SG(x[:, f - 3: f + 1]).norm(dim=-1).numpy()
    ok &= bool(np.array_equal(nv, z["e1/ol/ind/nvg"][:, f]))
res["nvg"] = ok
tf = np.full((2, 13), np.nan)
with torch.no_grad():
    for f in range(4, 13):
        qh, _ = step(x[:, f - 1], SG(x[:, f - 4: f]), A[:, f - 1])
        tf[:, f] = ((qh - x[:, f]) ** 2).mean((-2, -1)).double().numpy()
res["tf_orig"] = bool(np.array_equal(tf, z["mse_tf/orig/ind"], equal_nan=True))
# negative controls
import pm_dyn_v2 as D
zz, pin, pout = D.roll(row, x, A, "orig")
res["neg_vzero"] = not bool((pin[:, 4:] == 0).all())
x2 = x.clone(); x2[0, 3, 0, 0] += 1e-3
z0, _ = PR.rollout(row, x, A)
z2, _ = PR.rollout(row, x2, A)
res["neg_vhook"] = not bool(torch.equal(z2, z0))
print("RESULT " + json.dumps(res))
'''


def t3_4():
    if not (OUT / "C_s0.npz").exists():
        check("3 independent recomputation (no npz)", False)
        return
    p = run([PM, OUT / "C_s0.npz"], INDEP)
    line = [l for l in p.stdout.split("\n") if l.startswith("RESULT ")]
    r = json.loads(line[-1][7:]) if line else {}
    for k in ("pers0", "sg", "astep5_m1", "init0", "copy3", "nvg", "tf_orig", "np_is_pprime", "npin", "nvgprev", "fit_sums", "tf_np_is_pprime"):
        check(f"3 independent: {k}", r.get(k) is True, (p.returncode, r, p.stderr[-300:]))
    for k in ("neg_vzero", "neg_vhook"):
        check(f"4 negative control: {k}", r.get(k) is True, (p.returncode, r))


def t5():
    p = run([PM / "pm_dyn_v2.py", "roll", "--row", "B_s2", "--max_eps", 2, "--workers", 1, "--out", OUT])
    z = np.load(OUT / "B_s2.npz") if (OUT / "B_s2.npz").exists() else None
    ok = p.returncode == 0 and z is not None and all(f"{k}/{s}" in z.files for k in ("mse/orig", "copy3", "copy1") for s in SETS)
    ok = ok and not any(k.startswith(("e1/", "e3/", "vsum/", "px/")) for k in z.files)
    check("5 roll B_s2: keys", bool(ok), (p.returncode, p.stderr[-400:]))


def finite(o):
    if isinstance(o, dict):
        return all(finite(v) for v in o.values())
    if isinstance(o, list):
        return all(finite(v) for v in o)
    if isinstance(o, float):
        return bool(np.isfinite(o))
    return True


def t6():
    p = run([PM / "pm_dyn_v2.py", "summary", "--out", OUT])
    j = json.load(open(OUT / "summary.json")) if (OUT / "summary.json").exists() else {}
    e1 = j.get("E1", {}).get("C_s0", {})
    ok = p.returncode == 0 and set(j.get("E5", {})) == {"C_s0", "B_s2"} and "C_seed_mean_range" in j
    ok = ok and all(f"{g}/{ph}" in e1.get(m, {}) for m in ("ol", "tf") for g in ("ID", "OOD") + SETS for ph in ("all", "early", "middle", "late"))
    ok = ok and all(k in e1.get("ol", {}).get("ID/all", {}) for k in ("p_int-v_pred", "p_int-v_GT", "v_pred-v_GT", "p_in-v_GT_prev", "excluded_fraction"))
    ok = ok and all(k in e1.get("fit", {}) for k in ("c", "R2_ID", "R2_OOD_with_ID_c"))
    e2 = j.get("E2_E3_E4", {}).get("C_s0", {})
    ok = ok and all(k in e2.get("ID", {}) for k in ("orig", "init0", "pers0", "sg", "tf_orig", "tf_zero", "persistence"))
    ok = ok and set(e2.get("u_a420", {})) == {"orig", "pers0", "sg"} and "E3" in e2 and "E4_real_frames_in_window" in e2
    check("6 summary: keys", bool(ok), (p.returncode, p.stderr[-400:]))
    check("6 summary: every number finite", finite(j))


FAKE = r'''#!/bin/bash
[ "$1" = -I ] && shift; [ "$1" = -B ] && shift
if [ "${1##*/}" = pm_dyn_v2.py ]; then
  cmd=$2; shift 2; row=""; while [ $# -gt 0 ]; do [ "$1" = --row ] && row=$2; shift; done
  echo "$cmd $row" >> "$FAKE_LOG"
  if [ "$cmd" = roll ]; then [ "$row" = "${FAKE_FAIL:-none}" ] && exit 3; echo x > "$PM_DYN_OUT/$row.npz"; fi
  [ "$cmd" = summary ] && echo '{}' > "$PM_DYN_OUT/summary.json"
  exit 0
fi
exit 9
'''


def t7():
    fake = TD / "fakepy"
    fake.write_text(FAKE)
    fake.chmod(0o755)
    rows = ["C_s0", "C_s1", "C_s2", "B_s2", "B_s3", "M_s0", "M_s1", "M_s2"]
    for name, extra in (("ok", {}), ("fail", {"FAKE_FAIL": "C_s1"})):
        o = TD / f"chain_{name}"
        o.mkdir()
        env = dict(ENV, PM_PY=str(fake), PM_DYN_OUT=str(o), FAKE_LOG=str(TD / f"log_{name}"), **extra)
        p = subprocess.run(["bash", str(PM / "run_pm_dyn_v2.sh")], capture_output=True, text=True, env=env, cwd=str(REPO))
        L = (TD / f"log_{name}").read_text().split("\n")[:-1] if (TD / f"log_{name}").exists() else []
        if name == "ok":
            ok = p.returncode == 0 and L == [f"roll {r}" for r in rows] + ["summary "] and (o / "DYN_DONE").exists()
        else:
            ok = p.returncode == 3 and L == ["roll C_s0", "roll C_s1"] and not (o / "DYN_DONE").exists()
        check(f"7 runner: {name}", bool(ok), (p.returncode, L, p.stdout[-300:], p.stderr[-300:]))


try:
    for t in (t1, t2, t3_4, t5, t6, t7):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
raise SystemExit(1 if FAILS else 0)
