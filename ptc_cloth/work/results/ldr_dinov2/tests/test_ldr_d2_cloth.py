"""Test of D2-cloth (ldr_d2_cloth.py, run_ldr_d2c.sh; design 20261208_ldr_dinov2 3.1, 3.5, 4.3, 15.2; Coder2 2026-12-08). CPU, lab machine, temporary folder. The
public LDR code is called (the user's choice in the Coder2 session). No result value of a trained model is printed (only pass / fail).
  1 SHA256SUMS_ldr_d2c holds the new files; the passed ldr_d2 set unchanged; bash -n
  2 V-code for cloth (float64, random q and actions, a fixed nonzero output Linear, (A, 0.3 A) from the units file): ldr_d2_cloth.rollout (LDR.rollout) of
    7 and 9 steps and its one step equal ldr_d2's rollout and one_step (passed, written from the design) within relative 1e-6; the file called is the
    V-code's model.py and the LDR repository has no new file
  3 the model against C's seed 0: action embedding, core and input Linear bit-equal; the output Linear is 0 and 384 wide; kappa = kappa_0; width = A
  4 d2c_loss on a real mid4 batch with random output weights equals an independent computation (the design's lines from frames 1-3, targets 4-10); the
    gradient reaches the output Linear, the core, the action embedding and log_kappa
  5 a training of 2 steps (batch 2, 4 clips) through the lc6p_train command: config.json records the row, A, kappa_0, the units and the public code; the
    keys that differ from C mid4 seed 0's config are the row's, the test's size keys and time / device; the weights load
  6 eval, vframe, vframe_eye of that run's weights (named as step 61,170) with --max_eps 2 on CPU: the files are written, eval has the C files' keys
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
         envs/dino_wm/bin/python results/ldr_dinov2/tests/test_ldr_d2_cloth.py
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
LD = HERE.parent
ROOT = LD.parents[1]
PY = ROOT / "envs" / "dino_wm" / "bin" / "python"
REPO = ROOT / "thread0-clothsize"
UNITS = ROOT / "runs" / "ldr" / "d2_cloth" / "d2_cloth_units.json"
base = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
TD = Path(tempfile.mkdtemp(prefix="ldr_d2c_", dir=base))
FAILS, N = [], [0]


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-600:]})" if info and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def sourced_env():
    p = subprocess.run(["bash", "-c", "source repro/env.sh >/dev/null 2>&1; env -0"], cwd=REPO, capture_output=True)
    env = dict(kv.split("=", 1) for kv in p.stdout.decode().split("\0") if "=" in kv)
    env.update(CUDA_VISIBLE_DEVICES="", DINO_WORK=str(ROOT), OMP_NUM_THREADS="4", PYTHONDONTWRITEBYTECODE="1", LDR_CLOTH_RUNS=str(TD / "runs"),
               LDR_CLOTH_UNITS=str(UNITS), LDR_CLOTH_TRAIN=str(TD / "train" / "D2c_s0"))
    return env


ENV = sourced_env()


def run(args, code=None, env=None, timeout=1500):
    cmd = [str(PY)] + (["-c", code] if code else []) + [str(x) for x in args]
    return subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, env=env or ENV, timeout=timeout)


def res(p):
    line = [l for l in p.stdout.split("\n") if l.startswith("RESULT ")]
    return json.loads(line[-1][7:]) if line else {"rc": p.returncode, "stderr": p.stderr[-600:]}


def ldr_listing():
    return sorted(str(p.relative_to(ROOT / "LDR")) for p in (ROOT / "LDR").rglob("*") if ".git" not in p.parts)


def t1():
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_ldr_d2c", "SHA256SUMS_ldr_d2"], cwd=LD, capture_output=True, text=True)
    check("1 sha256 of the new set and the passed ldr_d2 set", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(LD / "SHA256SUMS_ldr_d2c") if l.strip()}
    check("1 SHA256SUMS_ldr_d2c files", names == {"ldr_d2_cloth.py", "run_ldr_d2c.sh", "tests/test_ldr_d2_cloth.py", "README_ldr_d2c.md"}, names)
    check("1 bash -n", subprocess.run(["bash", "-n", str(LD / "run_ldr_d2c.sh")]).returncode == 0)


HEAD = r'''
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import ldr_d2_cloth as L
torch, nn, P, LT, M = L.modules()
'''

VCODE = HEAD + r'''
import ldr_d2 as D2
D2._S["torch"] = torch
torch.manual_seed(5)
A_, k0, _ = L.units_values()
m = L.build("PT", "D2c", 0).double().eval()
g = torch.Generator().manual_seed(11)
with torch.no_grad():
    m.predictor.out.weight.copy_(torch.randn(m.predictor.out.weight.shape, generator=g, dtype=torch.float64) * 1e-2)
    q = torch.randn(1, 13, 196, 384, generator=g, dtype=torch.float64)
    emb = torch.randn(1, 13, 10, generator=g, dtype=torch.float64)


class Ref:                      # what ldr_d2.rollout / one_step read: kappa(), embed(), step()
    def kappa(self):
        return torch.nn.functional.softplus(m.log_kappa)

    def embed(self, a):
        return a

    def step(self, s, v, a0, e):
        v = v + a0 + m.width * torch.tanh(m.predictor(s, v, e))
        return s + v, v


rel = lambda a, b: float((a - b).abs().max() / b.abs().max())
with torch.no_grad():
    r7 = rel(L.rollout(m, q, emb, 4, 7), D2.rollout(Ref(), q, emb, 4, 7)[0])
    r9 = rel(L.rollout(m, q, emb, 4, 9), D2.rollout(Ref(), q, emb, 4, 9)[0])
    r1 = max(rel(L.rollout(m, q, emb, k, 1)[:, 0], D2.one_step(Ref(), q, emb, k)) for k in range(4, 13))
print("RESULT " + json.dumps({"ok": bool(max(r7, r9, r1) <= 1e-6), "same_width": m.width == A_,
                              "file": str(Path(sys.modules["ldr.model"].__file__).resolve()) == str((L.LDR_REPO / "ldr" / "model.py").resolve())}))
'''

MODEL = HEAD + r'''
mc = M.build("PT", "C", 0).state_dict()
m = L.build("PT", "D2c", 0)
md = m.state_dict()
keys = [k for k in mc if k.startswith(("action_encoder.", "predictor.core.", "predictor.inp."))]
A_, k0, _ = L.units_values()
print("RESULT " + json.dumps({"shared": bool(keys) and all(torch.equal(mc[k], md[k]) for k in keys), "n": len(keys),
                              "out0": bool((m.predictor.out.weight == 0).all() and (m.predictor.out.bias == 0).all() and m.predictor.out.out_features == 384),
                              "kappa": abs(float(torch.nn.functional.softplus(m.log_kappa)) - k0) <= 1e-6 * k0, "width": m.width == A_}))
'''

LOSS = HEAD + r'''
import ldr_d2 as D2
P_, LT_ = L.setup()
x, act = L.real_batch(1)
m = L.build("PT", "D2c", 0)
g = torch.Generator().manual_seed(2)
with torch.no_grad():
    m.predictor.out.weight.copy_(torch.randn(m.predictor.out.weight.shape, generator=g) * 1e-2)
out = L.d2c_loss(m, None, x, act, encode=lambda f: f)
q = x.reshape(1, 13, 196, -1).float()
with torch.no_grad():
    emb = m.action_encoder(act.float())
    s, v = q[:, 3], q[:, 3] - q[:, 2]
    a = q[:, 3] - 2 * q[:, 2] + q[:, 1]
    k = torch.nn.functional.softplus(m.log_kappa)
    a0 = a ** 3 / (a ** 2 + k ** 2)
    terms = []
    for f in range(4, 11):
        v = v + a0 + m.width * torch.tanh(m.predictor(s, v, emb[:, f - 1: f]))
        s = s + v
        terms.append(((s - q[:, f]) ** 2).mean())
    ref = float(torch.stack(terms).mean())
out["loss"].backward()
gr = lambda p: p.grad is not None and bool((p.grad != 0).any())
print("RESULT " + json.dumps({"loss": abs(float(out["loss"]) - ref) <= 1e-5 * ref, "keys": all(k in out for k in LT_.C.LOG_KEYS),
                              "grad": gr(m.predictor.out.weight) and gr(m.log_kappa) and gr(next(m.action_encoder.parameters()))
                              and any(gr(p) for p in m.predictor.core.parameters())}))
'''


def t2_4():
    before = ldr_listing()
    r = res(run([LD], VCODE))
    check("2 V-code cloth: rollout and one step = ldr_d2's within 1e-6 (float64)", r.get("ok") is True and r.get("same_width") is True, r)
    check("2 the V-code's model.py is called and the LDR repository is unchanged", r.get("file") is True and ldr_listing() == before, r)
    r = res(run([LD], MODEL))
    check("3 shared tensors = C's, output Linear 0 (384), kappa_0, width A", r.get("shared") and r.get("out0") and r.get("kappa") and r.get("width"), r)
    r = res(run([LD], LOSS))
    check("4 d2c_loss = the independent computation; the gradient reaches out, core, action embedding, log_kappa", r.get("loss") and r.get("keys") and r.get("grad"), r)


def t5_6():
    out = TD / "train" / "D2c_s0"
    p = run([LD / "ldr_d2_cloth.py", "train", "--seed", 0, "--out", out, "--device", "cpu", "--batch", 2, "--max_clips", 4, "--steps", 2, "--ckpt_steps", "2",
             "--log_every", 1, "--val_every", 0, "--save_every", 0, "--val_batches", 1, "--workers", 0])
    ok = p.returncode == 0 and (out / "TRAIN_DONE").exists() and (out / "config.json").exists()
    check("5 two training steps through lc6p_train", ok, (p.returncode, p.stderr[-600:]))
    if not ok:
        return
    c = json.load(open(out / "config.json"))
    r = json.load(open(ROOT / "train_runs" / "cloth_mid4" / "PTC_s0" / "config.json"))
    diff = {k for k in set(c) | set(r) if c.get(k) != r.get(k)}
    test_keys = {"batch", "steps", "ckpt_steps", "max_clips", "train_clips", "val_clips"}
    allowed = {"arm", "parameters", "code_sha256", "row", "ldr", "started_utc", "device", "host"} | test_keys
    changed = [k for k in r["code_sha256"] if c["code_sha256"].get(k) != r["code_sha256"][k]]
    check("5 config: row, ldr (A, units, public code); only the expected keys differ from C's; C's code files unchanged",
          c.get("arm") == "D2c" and c["ldr"]["width"] == json.load(open(UNITS))["A"] and c["ldr"]["public_code"]["model_py_sha256"] and diff <= allowed and not changed,
          (sorted(diff - allowed), changed))
    shutil.copy(out / "weights_step2.pt", out / "weights_step61170.pt")
    p = run([LD / "ldr_d2_cloth.py", "eval", "--run", out, "--step", 61170, "--device", "cpu", "--max_eps", 2])
    f = TD / "runs" / "eval" / "D2c_s0_e30.npz"
    ok = p.returncode == 0 and f.exists()
    if ok:
        z = np.load(f)
        c_file = np.load(ROOT / "runs" / "cloth_mid4" / "eval" / "PTC_s0_e30.npz")
        kind = lambda k: k.rsplit("/", 2)[0] if k.count("/") > 1 else k
        ok = {kind(k) for k in z.files} == {kind(k) for k in c_file.files} and z["px/roll/pr420/a420"].shape[1] == 13
    check("6 eval of the D2c weights: C files' keys", ok, (p.returncode, p.stderr[-600:]))
    p = run([LD / "ldr_d2_cloth.py", "vframe", "--run", out, "--step", 61170, "--device", "cpu", "--max_eps", 2])
    check("6 vframe written", p.returncode == 0 and (TD / "runs" / "vframe" / "D2c_s0_e30.json").exists(), (p.returncode, p.stderr[-400:]))
    p = run([LD / "ldr_d2_cloth.py", "vframe_eye", "--run", out, "--step", 61170, "--device", "cpu"])
    check("6 vframe_eye written", p.returncode == 0 and (TD / "runs" / "vframe_eye" / "D2c_s0_e30" / "frames.json").exists(), (p.returncode, p.stderr[-400:]))


try:
    for t in (t1, t2_4, t5_6):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
