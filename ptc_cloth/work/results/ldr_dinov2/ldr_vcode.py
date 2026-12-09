"""V-code of the LDR rows (design results/lab/design/20261208_ldr_dinov2/design.md 9, 15.6; the user's approval in the Coder session, 2026-12-08; Coder0).
CPU, float64. It calls the public LDR code (repository LDR/, commit recorded) unchanged: no line of it is copied here and no file of it is edited; bytecode is not
written into the repository. Only the instance attributes of one LDR object are set at run time (its weights, kappa, accel_scale, sizes and, for D2, its
_residual method), as 15.6 asks.

Our side: results/ldr_dinov2/ldr_d1.py (rollout_s, D1Model) and ldr_d2.py (rollout, one_step, D2Model), both passed and imported unchanged.
D1  our f (random weights in every layer, so the residual is not 0) is loaded into LDR's g (same Sequential shape), our log_kappa into LDR's; accel_scale = 0.5
    (D1's width). The same random s0, s1, s2 (B, 16, 3): our rollout_s from frames 0-2 against LDR.rollout of c_cond = [s0, s1, s2], 29 steps.
D2  per (width, kappa_0) in ((0.5, 0.15) [D2-raw], (1.7, 0.51)): our D2Model (196 tokens, 384), LDR with accel_scale = width and our log_kappa; its n_kp, cdim =
    196, 384 and its _residual replaced on the instance:
      f0    f = 0: our D2Model at its initial weights (the output Linear is 0) against LDR with _residual = 0
      f     a fixed nonzero f(s, v) = tanh-free linear map per component (our predictor replaced on the instance by it, LDR's _residual = width tanh(f)): rollouts of
            10 steps from frames 1-3 and one_step at frame 4 (LDR.rollout n = 1)
Passed: every relative difference max|ours - LDR| / max|LDR| <= 1e-6.
Output (never overwritten): <--out, default runs/ldr/pw/v_code.json> {"D1": {..., "passed"}, "D2": {..., "passed"}, "passed", "ldr_commit", "ldr_model_sha256",
  "code_sha256", "device", "dtype", "utc"}.
usage: CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 python $DINO_WORK/results/ldr_dinov2/ldr_vcode.py [--out ...] [--ldr $DINO_WORK/LDR]
"""
import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("DINO_WORK") or HERE.parents[1])
sys.path.insert(0, str(HERE))
TOL = 1e-6
D2_CASES = ((0.5, 0.15), (1.7, 0.51))


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rel(ours, ref):
    return float(((ours - ref).abs().max() / ref.abs().max()).item())


def load_ldr(path):
    sys.path.insert(0, str(path))
    from ldr.model import LDR
    return LDR


def v_d1(LDR, torch, d1, n=29, seed=0):
    torch.manual_seed(seed)
    m = d1.model_class()(0).double()
    with torch.no_grad():
        for p in m.f.parameters():
            p.copy_(torch.randn_like(p) * 0.3)
    ldr = LDR(n_kp=16, accel_scale=m.width, kappa_init=0.15).double()
    ldr.g.load_state_dict(m.f.state_dict())
    with torch.no_grad():
        ldr.log_kappa.copy_(m.log_kappa)
    S = torch.randn(3, 3, 48, dtype=torch.float64) * 0.4
    with torch.no_grad():
        ours, _ = d1.rollout_s(m, S, 3, n)
        ref = ldr.rollout(S.reshape(3, 3, 16, 3), n=n).reshape(3, n, 48)
        res0 = m.width * torch.tanh(m.f(torch.cat([S[:, 2], S[:, 2] - S[:, 1]], -1)))
    r = rel(ours, ref)
    return {"rel": r, "steps": n, "residual_nonzero": bool(res0.abs().max() > 1e-3), "kappa": float(m.kappa()), "width": m.width, "passed": bool(r <= TOL)}


def v_d2(LDR, torch, d2, seed=0, n=10):
    torch.manual_seed(seed)
    out = {}
    for width, kappa0 in D2_CASES:
        m = d2.model_class()("D2", 0, width, kappa0).double()
        m.embed = lambda act, _m=m: _m.action_encoder(act.double())     # instance override: the passed embed casts to float32; every other tensor is float64
        ldr = LDR(n_kp=16, accel_scale=width, kappa_init=0.15).double()
        ldr.n_kp, ldr.cdim = 196, 384
        with torch.no_grad():
            ldr.log_kappa.copy_(m.log_kappa)
        q = torch.randn(1, 4 + n, 196, 384, dtype=torch.float64)
        q[:, 1:4] = q[:, 1:2] + 0.3 * q[:, 1:4]                       # conditioning frames with small second differences (the gate acts)
        action = torch.randn(1, 4 + n, 1, dtype=torch.float64)
        rec = {"kappa": float(m.kappa()), "width": width}
        with torch.no_grad():
            ldr._residual = lambda s, v: torch.zeros_like(s)
            ours, _ = d2.rollout(m, q, action, 4, n)
            ref = ldr.rollout(q[:, 1:4], n=n)
            rec["rel_f0"] = rel(ours, ref)
            a = torch.randn(384, dtype=torch.float64) * 0.5
            b = torch.randn(384, dtype=torch.float64) * 0.5
            c = torch.randn(384, dtype=torch.float64) * 0.5

            class Fixed(torch.nn.Module):
                def forward(self, s, v, e):
                    return a * s + b * v + c
            m.predictor = Fixed()
            ldr._residual = lambda s, v: (width * torch.tanh(a * s.reshape(s.shape[0], 196, 384) + b * v.reshape(s.shape[0], 196, 384) + c)).reshape(s.shape)
            ours, _ = d2.rollout(m, q, action, 4, n)
            ref = ldr.rollout(q[:, 1:4], n=n)
            rec["rel_f"] = rel(ours, ref)
            one = d2.one_step(m, q, action, 4)
            rec["rel_one_step"] = rel(one, ldr.rollout(q[:, 1:4], n=1)[:, 0])
            rec["residual_nonzero"] = bool((width * torch.tanh(c)).abs().max() > 1e-3)
        rec["passed"] = bool(max(rec["rel_f0"], rec["rel_f"], rec["rel_one_step"]) <= TOL)
        out[f"width{width}_kappa{kappa0}"] = rec
    out["steps"] = n
    out["passed"] = all(v["passed"] for v in out.values() if isinstance(v, dict))
    return out


def run(ldr_dir):
    import torch
    torch.set_num_threads(8)
    import ldr_d1 as d1
    import ldr_d2 as d2
    d2.modules()
    d1.modules()
    LDR = load_ldr(ldr_dir)
    res = {"D1": v_d1(LDR, torch, d1), "D2": v_d2(LDR, torch, d2)}
    res["passed"] = bool(res["D1"]["passed"] and res["D2"]["passed"])
    commit = subprocess.run(["git", "-C", str(ldr_dir), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() or None
    status = subprocess.run(["git", "-C", str(ldr_dir), "status", "--porcelain"], capture_output=True, text=True).stdout.strip()
    res.update(ldr_commit=commit, ldr_worktree_clean=(status == ""), ldr_model_sha256=sha256(Path(ldr_dir) / "ldr" / "model.py"),
               code_sha256={f: sha256(HERE / f) for f in ("ldr_vcode.py", "ldr_d1.py", "ldr_d2.py")}, device="cpu", dtype="float64",
               torch=torch.__version__, tol=TOL, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    ap.add_argument("--out", default=str(ROOT / "runs" / "ldr" / "pw" / "v_code.json"))
    ap.add_argument("--ldr", default=str(ROOT / "LDR"))
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    res = run(a.ldr)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(f"wrote {out} (D1 passed {res['D1']['passed']}, D2 passed {res['D2']['passed']})", flush=True)
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
