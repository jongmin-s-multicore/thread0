"""PT-C mechanism, F1 v2: u = the actions of the two steps around frame k (design results/lab/design/20261208_ptc_mechanism/design.md 50, which replaces
49.1; 49.2-49.5 and 14.2, 17.3 unchanged; Engineer's point, Lab 2026-12-08; Coder). pm_f1.py (passed, SHA256SUMS_pm_f1 6af3f7dc) is used unchanged; this
file only changes the action input of a sample and the output folder.

  u (cloth) at frame k = [the action of model step k - 1 (raw 5k - 5 .. 5k - 1, entering frame k), the action of model step k (raw 5k .. 5k + 4, leaving
  frame k)], each 30-d action reduced by the same 8 principal axes (one action PCA on the fit episodes' steps 0..11, 49.3) -> 16 columns.
  Features: (a) q (16), u (16), q⊗q upper triangle (136), q⊗u (256) = 424; (a') + q dot = 440; (b) + q dot ⊗ q dot upper triangle = 576 (577 with the
  intercept). Frames k = 2 .. T-3 as before, so step k - 1 >= 1 always exists. Parabola has no action and is the same as in pm_f1.
  Output folder: runs/ptc_mech/f1_v2/ (pm_f1's runs/ptc_mech/f1/ is not written or read; design 50: v1 outputs are not used). The json gains
  "u_rule" and "u_columns"; code_sha256 holds pm_f1.py and pm_f1_v2.py.
Commands as pm_f1.py: run --cond mid4|nine|parabola, vsg, diff.
usage: CUDA_VISIBLE_DEVICES= python results/ptc_mech/pm_f1_v2.py run --cond mid4 [--threads 8]
"""
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("pm_f1", HERE / "pm_f1.py")
F = importlib.util.module_from_spec(_spec)
sys.modules["pm_f1"] = F
_spec.loader.exec_module(F)
F.OUT = Path(os.environ.get("PM_F1_OUT") or F.ROOT / "runs" / "ptc_mech" / "f1_v2")
U_RULE = "u at frame k = [PCA8(action of step k - 1), PCA8(action of step k)], one action PCA (fit episodes' steps 0..11) for both steps (design 50)"


def episode_samples(x, a, P):
    """pm_f1.episode_samples with u = [step k - 1, step k] (16 columns)"""
    T = x.shape[0]
    q = (x.reshape(T, -1, x.shape[-1]) - P["mean"]) @ P["axes"]
    qd, qdd = F.sg(q)
    qc = q[2: T - 2]
    n_tok = q.shape[1]
    u = None
    if a is not None:
        steps = np.arange(2, T - 2)
        proj = lambda s: (a[s] - P["umean"]) @ P["uaxes"]                     # (T-4, 8)
        uk = np.concatenate([proj(steps - 1), proj(steps)], 1)                # (T-4, 16)
        u = np.repeat(uk[:, None, :], n_tok, 1).reshape(-1, uk.shape[1])
    X, cols = F.features(qc.reshape(-1, F.K), qd.reshape(-1, F.K), u)
    return X, qdd.reshape(-1, F.K), cols


F.episode_samples = episode_samples


def cmd_run(a):
    rc = F.cmd_run(a)
    out_dir = Path(a.out_dir) if a.out_dir else F.OUT
    fj = out_dir / f"{a.cond}.json"
    rec = json.load(open(fj))
    rec["u_rule"] = U_RULE if a.cond != "parabola" else "no action (parabola)"
    rec["u_columns"] = 2 * F.KU if a.cond != "parabola" else 0
    rec["code_sha256"] = dict(rec.get("code_sha256", {}), **{"pm_f1_v2.py": F.sha256(__file__)})
    rec["version"] = "pm_f1_v2 (design 50)"
    F.write_json(fj, rec)
    return rc


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["run"]:
        import argparse
        ap = argparse.ArgumentParser(prog="pm_f1_v2.py run")
        ap.add_argument("--cond", required=True, choices=("mid4", "nine", "parabola"))
        ap.add_argument("--threads", type=int, default=8)
        ap.add_argument("--max_fit", type=int, default=0)
        ap.add_argument("--max_val", type=int, default=0)
        ap.add_argument("--out_dir", default="")
        return cmd_run(ap.parse_args(argv[1:]))
    if argv[:1] == ["vsg"] and "--out" not in argv:
        argv += ["--out", str(F.OUT / "v_sg.json")]
    if argv[:1] == ["diff"] and "--out" not in argv:
        argv += ["--out", str(F.OUT / "diff.json")]
    return F.main(argv)


if __name__ == "__main__":
    sys.exit(main())
