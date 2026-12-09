"""Test of the CPU rows E1, E7, T2 (pm_cpu.py, run_pm_cpu.sh; design 3.3, 4.2, 4.4, 13, 16.4, 17.2; Coder 2026-12-08). CPU, small (1-2 episodes, four torch threads),
the real checkpoints and evaluation tokens. No result value is printed: checks print only ok / FAIL and, on failure, shapes or differences of the code paths.
  1 the passed files used are unchanged (cloth_mid4 SHA256SUMS_m4_stage1, _m4_m_v2, _m4_m; lc6_patch stage0 / stage1 / stage3_v3); SHA256SUMS_pm_cpu holds the
    new files; bash -n run_pm_cpu.sh
  2 the one-step functions equal the evaluation paths on the first episode of nine/ind, frames 4..12: C against lc6p_eval.run_batch's one step (after
    m4_train.swap), M against m4_mmodel_v2.run_batch's one step, B against its own rollout (cloth_size_eval.ahead, n = 1) mapped to C's standardized space;
    relative 1e-5; and C's rollout (pm_cpu.rollout) against run_batch's rollout
  3 V-jac passes; two E1 runs of the same episode (C seed 0, x1.00) give bit-equal J2 arrays; the neighbourhood of a corner, an edge and an inner output
    token has 4, 6 and 9 tokens
  4 e1 / e7 / t2 / e7 R write the keys and shapes of the README (1-2 episodes); a second run is refused (never overwritten)
  5 V-real (17.4): R's per-episode cos(Δq, p) equals the same quantity computed apart in numpy (float64) from the real tokens and p_interp_series
    (1e-3: pm_cpu works in float32)
  6 run_pm_cpu.sh with a fake python for pm_cpu.py: the job order, skip when done, CPU_FAILED on a failing job
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -p MemoryMax=8G python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python \
         results/ptc_mech/tests/test_pm_cpu.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PM = HERE.parent
ROOT = PM.parents[1]
PY = ROOT / "envs" / "dino_wm" / "bin" / "python"
REPO = ROOT / "thread0-clothsize"
base = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
TD = Path(tempfile.mkdtemp(prefix="pm_cpu_", dir=base))
FAILS, N = [], [0]


def sourced_env():
    p = subprocess.run(["bash", "-c", "source repro/env.sh >/dev/null 2>&1; env -0"], cwd=REPO, capture_output=True)
    env = dict(kv.split("=", 1) for kv in p.stdout.decode().split("\0") if "=" in kv)
    env.update(CUDA_VISIBLE_DEVICES="", DINO_WORK=str(ROOT), OMP_NUM_THREADS="4", PM_CPU_OUT=str(TD / "out"))
    return env


ENV = sourced_env()


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-600:]})" if info and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def run(args, env=None):
    p = subprocess.run([str(PY)] + [str(x) for x in args], cwd=REPO, capture_output=True, text=True, env=env or ENV)
    return p.returncode, p.stdout + p.stderr


def t1():
    for d, files in ((ROOT / "results/cloth_mid4", ["SHA256SUMS_m4_stage1", "SHA256SUMS_m4_m_v2", "SHA256SUMS_m4_m"]),
                     (ROOT / "results/lc6_patch", ["SHA256SUMS_stage0", "SHA256SUMS_stage1", "SHA256SUMS_stage3_v3"]), (PM, ["SHA256SUMS_pm_cpu"])):
        p = subprocess.run(["sha256sum", "-c"] + files, cwd=d, capture_output=True, text=True)
        check(f"1 {d.name} {' '.join(files)}", p.returncode == 0, p.stdout[-300:] + p.stderr)
    names = {l.split()[1] for l in open(PM / "SHA256SUMS_pm_cpu") if l.strip()}
    check("1 SHA256SUMS_pm_cpu files", names == {"pm_cpu.py", "run_pm_cpu.sh", "tests/test_pm_cpu.py", "README_pm_cpu.md"}, names)
    check("1 bash -n run_pm_cpu.sh", subprocess.run(["bash", "-n", str(PM / "run_pm_cpu.sh")]).returncode == 0)


PATHS = r'''
import json, sys, torch
torch.set_num_threads(4)
sys.path.insert(0, sys.argv[1])
import pm_cpu as K
P, LT, MM, E = K.setup()
x, raw, names = K.load_set("nine/ind", 1)
res = {}
def rel(a, b):
    return float((a - b).abs().max() / b.abs().max())
with torch.no_grad():
    for row, seed in (("C", 0), ("M", 0)):
        r = K.Row(row, seed)
        A = r.actions("nine/ind", names, raw)
        Z = x.reshape(1, 13, -1)
        roll, one = (MM.run_batch if row == "M" else E.run_batch)(r.model, Z, A)
        ones = []
        for k in range(4, 13):
            p = r.p_ctx(x[:, k - 4:k]) if row == "C" else None
            ones.append(r.step(x[:, k - 1], p, A[:, k - 1])[0].reshape(1, -1))
        res[f"{row}_one"] = rel(torch.stack(ones, 1), one)
        z, _ = K.rollout(r, x, A)
        res[f"{row}_roll"] = rel(z.reshape(1, 9, -1), roll)
    r = K.Row("B", 1)
    A = r.actions("nine/ind", names, raw)
    from cloth_size_eval import ahead
    raw_tok = x * r.sd + r.mu
    ones, refs = [], []
    for k in range(4, 13):
        z0 = raw_tok[:, k - 1]
        zz = torch.cat([z0[:, None]], 1)
        # B's own rollout from the encoded frame k - 1 (no encoder here: _rollout's lines after encode)
        m = r.model
        prop = m.encode_proprio(torch.zeros(1, 1, 1))
        act = m.encode_act(A[:, k - 1][:, None])
        enc = torch.cat([z0[:, None], prop.unsqueeze(2).expand(1, 1, 196, prop.shape[-1]).repeat(1, 1, 1, m.num_proprio_repeat),
                         act.unsqueeze(2).expand(1, 1, 196, act.shape[-1]).repeat(1, 1, 1, m.num_action_repeat)], 3)
        pred = m.predict(enc[:, -m.num_hist:])[:, -1:]
        obs, _ = m.separate_emb(pred)
        refs.append((obs["visual"][:, 0] - r.mu) / r.sd)
        ones.append(r.step(x[:, k - 1], None, A[:, k - 1])[0])
    res["B_one"] = rel(torch.stack(ones, 1), torch.stack(refs, 1))
print("RESULT " + json.dumps(res))
'''


def t2():
    (TD / "paths.py").write_text(PATHS)
    rc, out = run([TD / "paths.py", PM])
    line = [l for l in out.split("\n") if l.startswith("RESULT ")]
    r = json.loads(line[-1][7:]) if line else {}
    for k in ("C_one", "C_roll", "M_one", "M_roll", "B_one"):
        check(f"2 {k} equals the evaluation path (1e-5)", rc == 0 and k in r and r[k] <= 1e-5, (k, r.get(k), out[-300:]))


TWICE = r'''
import json, sys, numpy as np, torch
torch.set_num_threads(4)
sys.path.insert(0, sys.argv[1])
import pm_cpu as K
K.setup()
x, raw, names = K.load_set("nine/ind", 1)
r = K.Row("C", 0)
A = r.actions("nine/ind", names, raw)
d = K.directions()
a1 = K.j2_episode(r, x[0, :4], A[0, 3], d, 49)
a2 = K.j2_episode(r, x[0, :4], A[0, 3], d, 25)
nb = [len(K.neighbours(i)) for i in (0, 2 * 14 + 0, 6 * 14 + 6)]
print("RESULT " + json.dumps({"q_equal": bool(np.array_equal(a1[0], a2[0])), "p_equal": bool(np.array_equal(a1[1], a2[1])), "nb": nb,
                              "shape": list(a1[0].shape), "finite": bool(np.isfinite(a1[0]).all() and np.isfinite(a1[1]).all())}))
'''


def t3():
    rc, out = run([PM / "pm_cpu.py", "vjac", "--out", TD / "vjac.json"])
    check("3 V-jac", rc == 0 and json.load(open(TD / "vjac.json"))["passed"], out[-200:])
    (TD / "twice.py").write_text(TWICE)
    rc, out = run([TD / "twice.py", PM])
    line = [l for l in out.split("\n") if l.startswith("RESULT ")]
    r = json.loads(line[-1][7:]) if line else {}
    check("3 two E1 runs bit-equal (chunks 49 and 25)", rc == 0 and r.get("q_equal") and r.get("p_equal") and r.get("finite"), (r, out[-300:]))
    check("3 neighbourhoods 4, 6, 9 and J2 (49, 196)", r.get("nb") == [4, 6, 9] and r.get("shape") == [49, 196], r)


def keys(npz):
    import numpy as np
    z = np.load(npz)
    return {k: list(z[k].shape) for k in z.files}


def t4_5():
    import numpy as np
    jobs = [("e1", "C", 0, 1), ("e1", "B", 1, 1), ("e1", "M", 0, 1), ("e7", "C", 0, 2), ("e7", "M", 0, 2), ("e7", "B", 1, 2), ("t2", "C", 0, 2), ("t2", "B", 1, 2)]
    for cmd, row, seed, n in jobs:
        rc, out = run([PM / "pm_cpu.py", cmd, "--row", row, "--seed", seed, "--max_eps", n, "--threads", 4])
        f = TD / "out" / cmd / f"{row}_s{seed}.npz"
        k = keys(f) if f.exists() else {}
        sets = ("x1.00", "x2.48", "x4.2")
        if cmd == "e1":
            want = {**{f"J2q/{s}": [n, 49, 196] for s in sets}, **{f"LS/{s}": [n] for s in sets}}
            if row == "C":
                want.update({**{f"J2p/{s}": [n, 49, 196] for s in sets}, **{f"P/{s}": [n] for s in sets}})
        elif cmd == "e7":
            want = {f"cont/{s}": [n] for s in sets}
            if row == "C":
                want.update({**{f"cos_qp/{s}": [n] for s in sets}, **{f"ratio/{s}": [n] for s in sets}})
        else:
            want = {**{f"e1/{s}": [n, 8] for s in sets}, **{f"e2/{s}": [n, 8] for s in sets}}
        j = json.load(open(f.with_suffix(".json"))) if f.with_suffix(".json").exists() else {}
        check(f"4 {cmd} {row} s{seed} keys and shapes", rc == 0 and k == want and "checkpoint" in j and "peak_rss_gib" in j, (sorted(set(k) ^ set(want))[:6], out[-300:]))
    rc, out = run([PM / "pm_cpu.py", "e7", "--row", "C", "--seed", 0, "--max_eps", 2, "--threads", 4])
    check("4 a second run is refused", rc != 0 and "never overwritten" in out, out[-200:])
    rc, out = run([PM / "pm_cpu.py", "e7", "--row", "R", "--max_eps", 2, "--threads", 4])
    f = TD / "out" / "e7" / "R.npz"
    check("4 e7 R keys", rc == 0 and f.exists() and set(keys(f)) == {f"{q}/{s}" for q in ("cont", "cos_qp", "ratio") for s in ("x1.00", "x2.48", "x4.2")}, out[-300:])
    VR = r'''
import json, sys, numpy as np, torch
sys.path.insert(0, sys.argv[1])
import pm_cpu as K
K.setup()
from lehami.derivative import p_interp_series
x, raw, names = K.load_set("pr420/a420", 2)
p = p_interp_series(x.reshape(2, 13, -1).float(), 1.0).reshape(2, 13, 196, 384).numpy().astype(np.float64)
xn = x.numpy().astype(np.float64)
dq = xn[:, 4:] - xn[:, 3:12]
pin = p[:, 3:12]
c = (dq * pin).sum(-1) / np.maximum(np.linalg.norm(dq, axis=-1) * np.linalg.norm(pin, axis=-1), 1e-12)
z = np.load(sys.argv[2])
print("RESULT " + json.dumps({"diff": float(np.abs(np.median(c.reshape(2, -1), 1) - z["cos_qp/x4.2"]).max())}))
'''
    (TD / "vr.py").write_text(VR)
    rc, out = run([TD / "vr.py", PM, f])
    line = [l for l in out.split("\n") if l.startswith("RESULT ")]
    r = json.loads(line[-1][7:]) if line else {}
    check("5 V-real: R's cos(Δq, p) equals the numpy float64 recomputation (1e-3: pm_cpu computes in float32)", rc == 0 and r.get("diff", 1) <= 1e-3, (r, out[-300:]))


FAKE = '''#!/usr/bin/env bash
if [ "$1" = "-I" ] && [ "${2##*/}" = pm_cpu.py ]; then
  cmd=$3; shift 3
  echo "$cmd $*" >> "$DINO_WORK/calls.log"
  [ -n "${FAKE_FAIL:-}" ] && [ "$cmd" = e7 ] && exit 2
  if [ "$cmd" = vjac ]; then out=$2; else row=$2; seed=${4:-}; out=$DINO_WORK/runs/ptc_mech/cpu/$cmd/${row}_s$seed.json; [ "$row" = R ] && out=$DINO_WORK/runs/ptc_mech/cpu/e7/R.json; fi
  mkdir -p "$(dirname "$out")"; echo '{}' > "$out"; exit 0
fi
exec __PY__ "$@"
'''


def t6():
    fake = TD / "fakepy"
    fake.write_text(FAKE.replace("__PY__", str(PY)))
    fake.chmod(0o755)
    w = TD / "w"
    (w / "results").mkdir(parents=True)
    for name in ("ptc_mech", "cloth_mid4", "lc6_patch"):
        os.symlink(ROOT / "results" / name, w / "results" / name)
    os.symlink(REPO, w / "thread0-clothsize")
    env = dict(ENV, DINO_WORK=str(w), PM_PY=str(fake))
    p = subprocess.run(["bash", str(PM / "run_pm_cpu.sh"), "all"], capture_output=True, text=True, env=env)
    calls = (w / "calls.log").read_text().split("\n")[:-1] if (w / "calls.log").exists() else []
    order = [c.split()[0] + (":" + c.split()[2] + c.split()[4] if c.split()[0] != "vjac" and "R" != c.split()[2] else ":" + (c.split()[2] if c.split()[0] != "vjac" else "")) for c in calls]
    want = ["vjac:"] + [f"e1:{r}" for r in ("C0", "C1", "C2", "B1", "B2", "B3", "M0", "M1", "M2")] + ["e7:R"] + \
        [f"e7:{r}" for r in ("C0", "C1", "C2", "B1", "B2", "B3", "M0", "M1", "M2")] + [f"t2:{r}" for r in ("C0", "C1", "C2", "B1", "B2", "B3", "M0", "M1", "M2")]
    check("6 runner: job order and done markers", p.returncode == 0 and order == want and all((w / f"runs/ptc_mech/cpu/CPU_{x}_DONE").exists() for x in ("e1", "e7", "t2")),
          (order[:5], p.stdout[-300:] + p.stderr[-300:]))
    p = subprocess.run(["bash", str(PM / "run_pm_cpu.sh"), "all"], capture_output=True, text=True, env=env)
    check("6 runner: a second start skips every job", p.returncode == 0 and len((w / "calls.log").read_text().split("\n")[:-1]) == len(calls), p.stdout[-200:])
    w2 = TD / "w2"
    shutil.copytree(w, w2, symlinks=True, ignore=shutil.ignore_patterns("runs", "calls.log"))
    p = subprocess.run(["bash", str(PM / "run_pm_cpu.sh"), "e7"], capture_output=True, text=True, env=dict(env, DINO_WORK=str(w2), FAKE_FAIL="1"))
    check("6 runner: a failing job writes CPU_FAILED and stops", p.returncode == 1 and (w2 / "runs/ptc_mech/cpu/CPU_FAILED").exists(), p.stdout[-200:])


try:
    for t in (t1, t2, t3, t4_5, t6):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
