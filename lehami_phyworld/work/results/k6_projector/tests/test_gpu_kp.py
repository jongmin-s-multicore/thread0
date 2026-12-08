"""K6 projector: short GPU test (Engineer B9; Coder 2026-12-03). Hardware runs it once on the card of the runs (GPU 1, RTX 3090). le-wm env.
The real stored features, 20 steps per arm with K6's recipe options otherwise (bf16 autocast on CUDA), in a temporary folder that is removed at the end.
The training and evaluation output goes to the temporary log only; this prints ok / FAIL lines and nothing of the values.
  1. the five arms train 20 steps on CUDA: config device = the card's name, optimizer_check (RP: 0 projector parameters in AdamW), weights finite;
     RP kp_done V-frozen True (bf16 autocast leaves the frozen projector bit-equal)
  2. kp_eval of NP and RP on CUDA (20 fit, 8 eval videos): files written, _kp.json gpu = the card's name; NP q_real bit-equal to the standardized token mean
  CUDA_VISIBLE_DEVICES=1 python3 results/lab/shared/coder/run_test_clean.py -- le-wm/.venv/bin/python -I results/k6_projector/tests/test_gpu_kp.py
"""
import contextlib
import io
import json
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import kp_models as KM  # noqa: E402

K, C = KM.K, KM.C
FAILS, N = [], [0]
TD = Path(tempfile.mkdtemp(prefix="kp_gpu_"))


def check(name, cond, detail=""):
    N[0] += 1
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail else ""), flush=True)
    if not cond:
        FAILS.append(name)


def quiet(fn, *a):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        try:
            return fn(*a)
        finally:
            (TD / "log.txt").open("a").write(buf.getvalue())


def main():
    import kp_eval as KE
    import kp_train as KT
    assert torch.cuda.is_available(), "run on a GPU"
    name = torch.cuda.get_device_name(0)
    try:
        ok, det = True, []
        for a in KM.ARMS:
            out = TD / f"run_{a}"
            quiet(KT.main, ["--kp-arm", a, "--seed", "0", "--out", str(out), "--steps", "20", "--ckpt-steps", "10", "--device", "cuda", "--log-every", "10",
                            "--val-every", "0", "--save-every", "0"])
            cfg = json.load(open(out / "config.json"))
            done = json.load(open(out / "kp_done.json"))
            oc = cfg["optimizer_check"]
            good = cfg["device"] == name and cfg["precision"] == "bf16" and all(v["finite"] for v in done["weights"].values()) and (out / "TRAIN_DONE").exists()
            good &= oc["projector_in_optimizer"] == 0 if a in ("RP", "NP") else oc["projector_in_optimizer"] == oc["projector_parameters"] > 0
            if a == "RP":
                good &= done["V-frozen"] is True
            ok &= good
            if not good:
                det.append(a)
        check("1. five arms, 20 steps on CUDA bf16: card name, optimizer check, finite weights, RP V-frozen", ok, ", ".join(det))
        ok = True
        for a in ("NP", "RP"):
            out, ev = TD / f"run_{a}", TD / f"ev_{a}"
            rc = quiet(KE.main, [str(out), str(out / "weights_step20.pt"), str(ev), "--tag", "step20", "--fit-videos", "20", "--max-eval", "8", "--device", "cuda"])
            torch.set_grad_enabled(True)
            kp = json.load(open(ev / "eval_step20_kp.json"))
            ok &= rc == 0 and kp["gpu"] == name and (ev / "eval_step20_cf.npz").exists()
            if a == "NP":
                st = np.load(out / "stats.npz")
                z = np.load(ev / "eval_step20.npz")
                ok &= np.array_equal(z["q_real"], K.standardized(K.load_feature("eval", "patchmean")[:8], st["mu"], st["sd"]))
        check("2. kp_eval of NP and RP on CUDA: files, gpu name, NP q_real = standardized token mean", ok)
    finally:
        shutil.rmtree(TD, ignore_errors=True)
    print(f"{N[0] - len(FAILS)}/{N[0]} ok on {name}" + (f"; FAILED: {FAILS}" if FAILS else ""), flush=True)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
