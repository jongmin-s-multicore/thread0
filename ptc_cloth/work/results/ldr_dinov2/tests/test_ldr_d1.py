"""Test of D1 (ldr_d1.py, run_ldr_d1.sh; design results/lab/design/20261208_ldr_dinov2/design.md 3.2, 3.5, 9, 15.4, 15.5; Coder 2026-12-08). CPU, small:
a made-up PW-patch store (4 videos of 32 frames, as test_ldr_d2.py), batch 2, 2 steps, no DataLoader workers. Outputs in a temporary folder. No result value
is read.
  1 sha256: pw_patch sets and SHA256SUMS_ldr_d2 unchanged; SHA256SUMS_ldr_d1 holds the new files; bash -n run_ldr_d1.sh
  2 V-init-D1, V-gauss, V-sa pass; vcode refuses to run (the public code waits for the user's approval)
  3 the model: f's last layer 0, the decoder's output Linear 0, kappa 0.15, width 0.5, log_kappa 0-d, the decoder core has 2 blocks of 8 heads, lc6p_models
    CORE_KW unchanged after the build, the head Linear(384, 16), seeds 2 and 2 give the same weights
  4 the loss: L_lat sends a gradient to the head through s_hat and none through the target (15.5); the three terms are in the dict; the gradient is finite
  5 training 2 steps of D1 (stored tokens) through pw_train: TRAIN_DONE, config.json has the row and the ldr fields and ldr_d1.py's sha256
  6 run_ldr_d1.sh with a fake python for ldr_d1.py train / dbench (the checks real): D1 -> TRAIN_DONE_D1_s2; a failed bench -> STOP_bench_D1, nothing trained;
    a non-finite loss twice -> DIVERGED_D1_s2 and run_status_D1_s2.json
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
         envs/dino_wm/bin/python results/ldr_dinov2/tests/test_ldr_d1.py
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
PWC = ROOT / "results" / "pw_patch"
PY = ROOT / "envs" / "dino_wm" / "bin" / "python"
base = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
TD = Path(tempfile.mkdtemp(prefix="ldr_d1_", dir=base))
FAILS, N = [], [0]
STORE = TD / "store"
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4", PW_ROOT=str(ROOT), PW_STORE=str(STORE), PW_RUNS=str(TD / "runs"),
           PW_TRAIN_RUNS=str(TD / "tr"))
ARGS = ["--seed", "2", "--batch", "2", "--clip", "14", "--tokens", "stored", "--steps", "2", "--ckpt_steps", "2", "--device", "cpu", "--workers", "0",
        "--max_videos", "4", "--max_clips", "8", "--log_every", "1", "--val_every", "1000", "--val_batches", "1", "--save_every", "1000", "--no_sha"]


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-600:]})" if info and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def run(args, env=None):
    p = subprocess.run([str(PY)] + [str(x) for x in args], cwd=str(ROOT), capture_output=True, text=True, env=env or ENV)
    return p.returncode, p.stdout + p.stderr


def load(p):
    return json.load(open(p))


def make_store(st):
    st.mkdir(parents=True)
    rng = np.random.default_rng(0)
    x = np.lib.format.open_memmap(st / "train_tokens.npy", mode="w+", dtype=np.float16, shape=(4, 32, 196, 384))
    b = rng.standard_normal((196, 384)).astype(np.float32)
    for v in range(4):
        d = 0.02 * rng.standard_normal((1, 384)).astype(np.float32)
        for t in range(32):
            x[v, t] = (b + d * t + 0.05 * rng.standard_normal((196, 384))).astype(np.float16)
    x.flush()
    np.savez(st / "token_stats.npz", token_mean=np.zeros(384), token_std=np.ones(384), mean_mean=np.zeros(384), mean_std=np.ones(384))


def t1():
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_stage0", "SHA256SUMS_stage0_v2", "SHA256SUMS_stage1_v2", "SHA256SUMS_stage1_v3", "SHA256SUMS_stage3_v3"],
                       cwd=PWC, capture_output=True, text=True)
    check("1 pw_patch sha256", p.returncode == 0, p.stdout[-300:])
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_ldr_d2", "SHA256SUMS_ldr_d1"], cwd=LD, capture_output=True, text=True)
    check("1 SHA256SUMS_ldr_d2 unchanged, SHA256SUMS_ldr_d1", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(LD / "SHA256SUMS_ldr_d1") if l.strip()}
    check("1 SHA256SUMS_ldr_d1 files", names == {"ldr_d1.py", "run_ldr_d1.sh", "tests/test_ldr_d1.py", "README_ldr_d1.md"}, names)
    check("1 bash -n run_ldr_d1.sh", subprocess.run(["bash", "-n", str(LD / "run_ldr_d1.sh")]).returncode == 0)


def t2():
    for c in ("vinit", "vgauss", "vsa"):
        rc, out = run(["-I", LD / "ldr_d1.py", c, "--out", TD / f"{c}.json"])
        check(f"2 {c}", rc == 0 and (TD / f"{c}.json").exists() and load(TD / f"{c}.json")["passed"], out[-300:])
    rc, out = run(["-I", LD / "ldr_d1.py", "vcode"])
    check("2 vcode refuses (waits for the approval)", rc != 0 and "approval" in out, out[-200:])


MODEL = r'''
import json, sys
sys.path.insert(0, sys.argv[1])
import ldr_d1 as L
L.setup()
import torch
torch_, nn, PM, M = L.modules()
kw0 = dict(PM.M.CORE_KW)
m = L.build("PT", "D1", 2)
m2 = L.build("PT", "D1", 2)
import models.vit as vit
blocks = [b for b in m.decoder.core.modules() if isinstance(b, vit.Attention)]
same = all(torch.equal(a, b) for a, b in zip(m.state_dict().values(), m2.state_dict().values()))
out = {"f_zero": bool((m.f[-1].weight == 0).all() and (m.f[-1].bias == 0).all()), "dec_zero": bool((m.decoder.out.weight == 0).all() and (m.decoder.out.bias == 0).all()),
       "kappa": float(m.kappa()), "width": m.width, "log_kappa_dim": m.log_kappa.dim(), "attn_blocks": len(blocks), "heads": [b.heads for b in blocks],
       "core_kw_same": dict(PM.M.CORE_KW) == kw0, "head": list(m.head.weight.shape), "same_seed_same": same}
# the loss: L_lat's gradient path (15.5)
torch.manual_seed(0)
q = torch.randn(2, 14, 196, 384)
S = m.state(q)
shat, _ = L.rollout_s(m, S, 4, 8)
lat = torch.nn.functional.mse_loss(shat[:, 0], S[:, 4].detach())
g = torch.autograd.grad(lat, m.head.weight, allow_unused=True)[0]
lat2 = torch.nn.functional.mse_loss(shat[:, 0].detach(), S[:, 4].detach())
out["lat_grad_head"] = bool(g is not None and g.abs().sum() > 0)
out["lat_target_stopped"] = not lat2.requires_grad
d = L.d1_loss(m, None, q, torch.zeros(2, 14, 1))
d["loss"].backward()
out["terms"] = sorted(k for k in d if k != "terms")
out["finite_grad"] = all(torch.isfinite(p.grad).all().item() for p in m.parameters() if p.grad is not None)
print("RESULT " + json.dumps(out))
'''


def t3_4():
    (TD / "model.py").write_text(MODEL)
    rc, out = run([TD / "model.py", LD])
    line = [l for l in out.split("\n") if l.startswith("RESULT ")]
    m = json.loads(line[-1][7:]) if line else {}
    ok = (m.get("f_zero") and m.get("dec_zero") and abs(m.get("kappa", 0) - 0.15) < 1e-6 and m.get("width") == 0.5 and m.get("log_kappa_dim") == 0
          and m.get("attn_blocks") == 2 and m.get("heads") == [8, 8] and m.get("core_kw_same") and m.get("head") == [16, 384] and m.get("same_seed_same"))
    check("3 the model's start", bool(ok), (m, out[-300:]))
    ok = m.get("lat_grad_head") and m.get("lat_target_stopped") and {"loss", "pred_loss", "pos_loss", "mom_loss"} <= set(m.get("terms", [])) and m.get("finite_grad")
    check("4 the loss: L_lat's gradient reaches the head through s_hat; target stopped; finite gradients", bool(ok), m)


def t5():
    make_store(STORE)
    rc, out = run(["-I", LD / "ldr_d1.py", "train", "--kind", "PT", "--arm", "D1", "--out", TD / "tr" / "D1_s2"] + ARGS)
    c = load(TD / "tr" / "D1_s2" / "config.json") if (TD / "tr" / "D1_s2" / "config.json").exists() else {}
    check("5 train D1 (2 steps)", rc == 0 and (TD / "tr" / "D1_s2" / "TRAIN_DONE").exists() and "ldr" in c and c.get("row", "").startswith("D1")
          and "ldr_d1.py" in c.get("code_sha256", {}), out[-400:])


FAKE = r'''#!/bin/bash
orig=("$@")
if [ "$1" = "-I" ] && [ "${2##*/}" = ldr_d1.py ]; then
  cmd=$3; shift 3
  declare -A A; while [ $# -gt 0 ]; do case "$1" in --resume) A[resume]=1; shift ;; --*) A[${1#--}]=$2; shift 2 ;; *) shift ;; esac; done
  case "$cmd" in
    dbench) [ -n "${FAKE_BENCH_FAIL:-}" ] && exit 1; echo '{"finite": true}' > "${A[out]}"; exit 0 ;;
    train) echo "train" >> "$FAKE_LOG"; mkdir -p "${A[out]}"; echo '{}' > "${A[out]}/config.json"
           if [ -n "${FAKE_NONFINITE:-}" ]; then echo "non-finite loss at step 7" > "${A[out]}/NONFINITE"; exit 1; fi
           date > "${A[out]}/TRAIN_DONE"; exit 0 ;;
  esac
fi
exec __PY__ "${orig[@]}"
'''


def t6():
    fake = TD / "fakepy"
    fake.write_text(FAKE.replace("__PY__", str(PY)))
    fake.chmod(0o755)
    for name, extra, want in (("ok", {}, "TRAIN_DONE_D1_s2"), ("bench", {"FAKE_BENCH_FAIL": "1"}, "STOP_bench_D1"), ("div", {"FAKE_NONFINITE": "1"}, "DIVERGED_D1_s2")):
        lr, tr = TD / f"lr_{name}", TD / f"tr_{name}"
        env = dict(ENV, PW_PY=str(fake), LDR_RUNS=str(lr), PW_TRAIN_RUNS=str(tr), FAKE_LOG=str(TD / f"log_{name}"), **extra)
        if name != "ok":
            lr.mkdir(parents=True)
            for c in ("vinit", "vgauss", "vsa"):
                shutil.copy(TD / f"{c}.json", lr / f"d1_{c}.json")
        p = subprocess.run(["bash", str(LD / "run_ldr_d1.sh"), "2"], capture_output=True, text=True, env=env)
        trained = (TD / f"log_{name}").exists()
        ok = (lr / want).exists()
        if name == "bench":
            ok &= p.returncode == 3 and not trained
        if name == "div":
            ok &= (lr / "run_status_D1_s2.json").exists() and not (lr / "TRAIN_DONE_D1_s2").exists() and (tr / "D1_s2_try1").exists()
        check(f"6 run_ldr_d1.sh: {name} -> {want}", ok, (p.returncode, p.stdout[-300:], p.stderr[-300:]))


try:
    for t in (t1, t2, t3_4, t5, t6):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
