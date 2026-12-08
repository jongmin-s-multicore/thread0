"""F2c bench v2: pm_f2c.py bench, with the loss terms of the bench's last step added to the record (design results/lab/design/20261208_ptc_mechanism/design.md
37.2, 47; Designer 2026-12-08: the V-bench record keeps the loss value and whether it is finite; Coder). dino_wm env. pm_f2c.py is used unchanged.

lc6p_train.bench's "finite" is torch.isfinite of the vector of the last step_fn call (the loss terms of C.LOG_KEYS and the grad norm). This module wraps
lc6p_train.step_fn after pm_f2c.setup() so that vector is kept, and adds to the bench json:
  last_step: {<LOG_KEY>: float, ..., "grad_norm": float} (the vector "finite" was computed from; NaN and inf written as the strings "nan", "inf", "-inf")
  last_step_of: what the vector is
No other step value is read during the bench (no extra synchronization), so the bench's step times are those of pm_f2c.py bench.
usage (run_pm_outside_v2.sh; env as for pm_f2c.py):
  PM_F2C_DEVICES=1,2 python results/ptc_mech/pm_f2c_v2.py bench --steps 500 --out <json>
"""
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("pm_f2c", HERE / "pm_f2c.py")
F = importlib.util.module_from_spec(_spec)
sys.modules["pm_f2c"] = F
_spec.loader.exec_module(F)


def num(x):
    return x if math.isfinite(x) else str(x)


def cmd_bench(a):
    os.environ["PM_F2C_LAMBDA1"] = "1"
    P, LT = F.setup()
    base = LT.step_fn
    last = {}

    def step_fn(model, opt, x, act):
        r = base(model, opt, x, act)
        last["v"] = r
        return r
    LT.step_fn = step_fn
    try:
        rc = F.cmd_bench(a)
    finally:
        LT.step_fn = base
    out = Path(a.out)
    rec = json.load(open(out))
    keys = tuple(LT.C.LOG_KEYS) + ("grad_norm",)
    vals = [float(x) for x in last["v"].cpu().tolist()] if "v" in last else []
    rec["last_step"] = {k: num(v) for k, v in zip(keys, vals)}
    rec["last_step_of"] = "the loss terms (lc6p_common LOG_KEYS) and grad norm of the bench's last step; 'finite' is computed from this vector"
    rec["code_sha256"] = dict(rec.get("code_sha256", {}), **{"pm_f2c_v2.py": F.sha256(__file__)})
    tmp = out.with_suffix(".tmp")
    P.write_json(tmp, rec)
    os.replace(tmp, out)
    return rc


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] != ["bench"]:
        raise SystemExit("pm_f2c_v2.py: only the command bench (every other command: pm_f2c.py)")
    import argparse
    ap = argparse.ArgumentParser(prog="pm_f2c_v2.py bench")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--clip", type=int, default=13)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    return cmd_bench(ap.parse_args(argv[1:]))


if __name__ == "__main__":
    sys.exit(main())
