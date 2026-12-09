"""Test of the LDR PhyWorld evaluation (ldr_pw_eval.py, run_ldr_pw_eval.sh; design 20261208_ldr_dinov2 3.1-3.3, 4.1; Coder2 2026-12-08). CPU, a made-up store
(random tokens of 12 evaluation and 40 training videos, params and positions taken from the real npz files) and made-up runs (initial weights of seed 2, small
random output layers, saved as step 61,170). The real measurement decoder is used. No result value is printed.
  1 SHA256SUMS_ldr_pw_eval holds the new files; the passed ldr_d2, ldr_d1 and PW-patch sets unchanged; bash -n
  2 predict: for D2 and D1 the first rollout step (frames 1, 2, 3) equals the one step of frame 4; D2's one step of frame t equals the design's two lines
    computed apart from t-3..t-1; D1's equals the head states, one state step and the decoder with q_ref = t-1 computed apart
  3 eval D2 and D1 (--max-videos 12 --fit-videos 40): files D2_s2_e30_{dec,probe,e1,video}.npz and D1_s2_...; pw_report.judge reads the dec files
  4 vkp and vdec on the D1 run: json with passed (true or false) and the gate numbers' keys
  5 a D2 run whose config records another units sha256 stops
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
         envs/dino_wm/bin/python results/ldr_dinov2/tests/test_ldr_pw_eval.py
"""
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LD = HERE.parent
ROOT = LD.parents[1]
PY = ROOT / "envs" / "dino_wm" / "bin" / "python"
PWC = ROOT / "results" / "pw_patch"
base = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
TD = Path(tempfile.mkdtemp(prefix="ldr_pw_eval_", dir=base))
FAILS, N = [], [0]
N_EVAL, N_FIT = 12, 40


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-600:]})" if info and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4", DINO_WORK=str(ROOT), PW_ROOT=str(ROOT), PW_DATA=str(TD / "data"),
           PW_STORE=str(TD / "store"), PW_RUNS=str(TD / "pwruns"), LDR_D2_UNITS=str(TD / "d2_units.json"), TORCH_HOME=str(ROOT / "torch_home"),
           PYTHONDONTWRITEBYTECODE="1")


def run(args, code=None, env=None, timeout=1500):
    cmd = [str(PY)] + (["-c", code] if code else []) + [str(x) for x in args]
    return subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, env=env or ENV, timeout=timeout)


def res(p):
    line = [l for l in p.stdout.split("\n") if l.startswith("RESULT ")]
    return json.loads(line[-1][7:]) if line else {"rc": p.returncode, "stderr": p.stderr[-600:]}


def make_inputs():
    (TD / "data").mkdir()
    (TD / "store").mkdir()
    (TD / "pwruns" / "stage0").mkdir(parents=True)
    ev = np.load(ROOT / "data_ssd" / "lewm_phyworld" / "parabola_eval.npz")
    tr = np.load(ROOT / "data_ssd" / "lewm_phyworld" / "parabola_train.npz")
    v = ev["params"][:, 1]
    r = ev["params"][:, 0]
    mid = (r >= 0.7) & (r <= 1.5)
    ids = np.concatenate([np.where(mid & (v >= 1) & (v <= 4))[0][:6], np.where(mid & (v > 4))[0][:6]])
    np.savez(TD / "data" / "parabola_eval.npz", params=ev["params"][ids], positions=ev["positions"][ids])
    np.savez(TD / "data" / "parabola_train.npz", params=tr["params"][:N_FIT], positions=tr["positions"][:N_FIT])
    for s in ("train", "eval"):
        (TD / "data" / f"parabola_{s}.h5").write_bytes(b"")
    rng = np.random.default_rng(0)
    for name, n in (("eval", N_EVAL), ("train", N_FIT)):
        tok = rng.standard_normal((n, 32, 196, 384)).astype(np.float16)
        np.save(TD / "store" / f"{name}_tokens.npy", tok)
        np.save(TD / "store" / f"{name}_mean.npy", tok.astype(np.float32).mean(2))
    np.savez(TD / "store" / "token_stats.npz", token_mean=np.zeros(384, np.float32), token_std=np.ones(384, np.float32),
             mean_mean=np.zeros(384, np.float32), mean_std=np.ones(384, np.float32))
    stats = np.zeros((N_EVAL, 32, 8), np.float32)
    P = ev["positions"][ids]
    stats[..., 0] = 400.0
    stats[..., 1] = 22.0 * P[..., 0]
    stats[..., 2] = 224 - 22.0 * P[..., 1]
    stats[..., 4] = 400.0
    np.savez(TD / "pwruns" / "stage0" / "real_recon.npz", params=ev["params"][ids], positions=P, stats_real=stats, stats_recon=stats)
    (TD / "d2_units.json").write_text(json.dumps({"A": 1.2, "kappa_0": 0.36}))


MAKE = r'''
import hashlib, json, os, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, sys.argv[2])
import torch
import ldr_d1 as D1, ldr_d2 as D2
for arm in ("D2", "D1"):
    mod = D1 if arm == "D1" else D2
    mod.modules()
    m = mod.build("PT", arm, 2)
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        out = m.decoder.out if arm == "D1" else m.predictor.out
        out.weight.copy_(torch.randn(out.weight.shape, generator=g) * 1e-3)
    run = Path(sys.argv[3]) / f"{arm}_s2"; run.mkdir(parents=True)
    torch.save(m.state_dict(), run / "weights_step61170.pt")
    cfg = {"kind": "PT", "arm": arm, "seed": 2}
    if arm == "D2":
        cfg["ldr"] = {"units": {"sha256": hashlib.sha256(open(os.environ["LDR_D2_UNITS"], "rb").read()).hexdigest()}}
    (run / "config.json").write_text(json.dumps(cfg))
print("RESULT " + json.dumps({"ok": True}))
'''

PRED = r'''
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, sys.argv[2])
import torch
import ldr_pw_eval as E
torch.manual_seed(0)
q = torch.randn(1, 14, 196, 384)
out = {}
for arm in ("D2", "D1"):
    m, cfg, _ = E.load_model(Path(sys.argv[3]) / f"{arm}_s2", torch.device("cpu"))
    with torch.no_grad():
        one, roll = E.predict(m, q.reshape(1, 14, -1), torch.device("cpu"), 1)
        one, roll = one.reshape(1, 14, 196, 384), roll.reshape(1, 14, 196, 384)
        t = 9
        if arm == "D2":
            s, v, a = q[:, t - 1], q[:, t - 1] - q[:, t - 2], q[:, t - 1] - 2 * q[:, t - 2] + q[:, t - 3]
            k = torch.nn.functional.softplus(m.log_kappa)
            a0 = a ** 3 / (a ** 2 + k ** 2)
            v = v + a0 + m.width * torch.tanh(m.predictor(s, v, m.embed(torch.zeros(1, 1, 1))))
            ref = s + v
        else:
            S = m.state(q)
            s, v, a = S[:, t - 1], S[:, t - 1] - S[:, t - 2], S[:, t - 1] - 2 * S[:, t - 2] + S[:, t - 3]
            k = torch.nn.functional.softplus(m.log_kappa)
            a0 = a ** 3 / (a ** 2 + k ** 2)
            v = v + a0 + 0.5 * torch.tanh(m.f(torch.cat([s, v], -1)))
            ref = m.decode(q[:, t - 1], S[:, t - 1], s + v)
        rel = lambda x, y: float((x - y).abs().max() / y.abs().max())
        out[arm] = {"first": rel(roll[:, 4], one[:, 4]) <= 1e-6, "apart": rel(one[:, t], ref) <= 1e-5,
                    "nan": bool(torch.isnan(one[:, :4]).all() and torch.equal(roll[:, :4], q[:, :4]) and torch.isfinite(roll[:, 4:]).all())}
print("RESULT " + json.dumps(out))
'''

JUDGE = r'''
import json, sys
sys.path.insert(0, sys.argv[1])
import pw_common as P
import pw_report as R
MR = P.phy()["MR"]
out = {}
for f in sys.argv[2:]:
    j = R.judge(MR.analyse(f))
    out[f] = {"S": isinstance(j["S"], bool), "class": isinstance(j["class"], str)}
print("RESULT " + json.dumps(out))
'''


def t1():
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_ldr_pw_eval", "SHA256SUMS_ldr_d2", "SHA256SUMS_ldr_d1"], cwd=LD, capture_output=True, text=True)
    check("1 sha256 of the new set and the passed ldr_d2 and ldr_d1 sets", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(LD / "SHA256SUMS_ldr_pw_eval") if l.strip()}
    check("1 SHA256SUMS_ldr_pw_eval files", names == {"ldr_pw_eval.py", "run_ldr_pw_eval.sh", "tests/test_ldr_pw_eval.py", "README_ldr_pw_eval.md"}, names)
    p = subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS_stage1_v2"], cwd=PWC, capture_output=True, text=True)
    check("1 PW-patch's passed set unchanged", p.returncode == 0, p.stdout[-300:] + p.stderr[-300:])
    check("1 bash -n", subprocess.run(["bash", "-n", str(LD / "run_ldr_pw_eval.sh")]).returncode == 0)


def t2_5():
    make_inputs()
    r = res(run([LD, PWC, TD / "train"], MAKE))
    check("2 made-up D2 and D1 runs", r.get("ok") is True, r)
    r = res(run([LD, PWC, TD / "train"], PRED))
    for arm in ("D2", "D1"):
        x = r.get(arm, {})
        check(f"2 {arm}: first rollout step = one step of frame 4; one step = computed apart; layout", x.get("first") and x.get("apart") and x.get("nan"), r)
    decs = []
    for arm in ("D2", "D1"):
        out = TD / "ldr" / "eval"
        p = run([LD / "ldr_pw_eval.py", "eval", "--run", TD / "train" / f"{arm}_s2", "--out", out, "--device", "cpu", "--steps", "61170", "--max-videos", N_EVAL,
                 "--fit-videos", N_FIT, "--chunk", 6, "--bs", 2])
        files = [out / f"{arm}_s2_e30_{k}.npz" for k in ("dec", "probe", "e1", "video")]
        check(f"3 eval {arm}: the four files with the Analyst's names", p.returncode == 0 and all(f.exists() for f in files), (p.returncode, p.stderr[-600:]))
        decs.append(files[0])
    if all(f.exists() for f in decs):
        r = res(run([PWC] + decs, JUDGE))
        check("3 pw_report.judge reads both dec files", all(v.get("S") and v.get("class") for k, v in r.items()) and len(r) == 2, r)
    for name in ("vkp", "vdec"):
        out = TD / "ldr" / f"D1_s2_{name}.json"
        args = [LD / "ldr_pw_eval.py", name, "--run", TD / "train" / "D1_s2", "--out", out, "--device", "cpu", "--max_videos", N_EVAL, "--bs", 2]
        if name == "vkp":
            args += ["--fit_videos", N_FIT]
        p = run(args)
        ok = p.returncode == 0 and out.exists()
        if ok:
            j = json.load(open(out))
            ok = isinstance(j["passed"], bool) and "fast" in j and ("gate" in j if name == "vkp" else "G1" in j)
        check(f"4 {name}: written with passed", ok, (p.returncode, p.stderr[-600:]))
    run_dir = TD / "train" / "D2_s2"
    cfg = json.load(open(run_dir / "config.json"))
    cfg["ldr"]["units"]["sha256"] = "0" * 64
    (run_dir / "config.json").write_text(json.dumps(cfg))
    p = run([LD / "ldr_pw_eval.py", "eval", "--run", run_dir, "--out", TD / "bad", "--device", "cpu", "--steps", "61170", "--max-videos", N_EVAL, "--fit-videos", N_FIT])
    check("5 another units sha256 stops", p.returncode != 0 and not list((TD / "bad").glob("*_dec.npz")), p.returncode)


try:
    for t in (t1, t2_5):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
