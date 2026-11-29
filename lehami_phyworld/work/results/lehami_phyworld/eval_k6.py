"""K6 evaluation of one checkpoint (notes/lehami.md "## K6"; Coder 2026-11-29): eval_lehami.py's main with the encoder replaced by the stored features.

  python -I results/lehami_phyworld/eval_k6.py <run dir> <weights .pt> <out dir> [--tag NAME] [--fit-videos 3000] [--max-eval 0] [--device cuda]

Copied from eval_lehami.main (eval_lehami.py, eval_phyworld.py and readout_cf.py are imported unchanged): the model is k6_common.build_model(arm) with the strict
state dict; the real q of a video = projector(standardized stored feature) (k6_common.Features.q_embed with the run's stats.npz) instead of
eval_phyworld.Encoder on the frames. One step (eval_lehami.onestep_lh: frame t from the real t-4..t-1), rollout (eval_lehami.rollout_lh: anchor = the real
frames 0..3), p (eval_lehami.real_momentum), eval_phyworld.run_eval (3,000 ID fit videos, ID-fit probes, the 1,056 eval videos), readout_cf.cross_fit and
eval_lehami.cross_fit_p are those of eval_lehami.py. The files have its keys: <out>/eval_<tag>.npz, .json, eval_<tag>_cf.npz, _cf.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import k6_common as K  # noqa: E402
import lh_common as C  # noqa: E402
import eval_lehami as EL  # noqa: E402  (also patches eval_phyworld.MLP.predict for empty folds, as eval_lehami.py does)

EP, RC = EL.EP, EL.RC


def load_run(run, weights, dev):
    cfg = json.loads((Path(run) / "config.json").read_text())
    assert cfg.get("k6"), f"{run} is not a K6 run"
    model = K.build_model(cfg["arm"])
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    st = np.load(Path(run) / "stats.npz")
    return model.to(dev).eval(), cfg, st["mu"], st["sd"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("weights")
    ap.add_argument("out")
    ap.add_argument("--tag", default="")
    ap.add_argument("--fit-videos", type=int, default=3000)
    ap.add_argument("--max-eval", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--feat-train", default=str(K.FEAT["train"]))
    ap.add_argument("--feat-eval", default=str(K.FEAT["eval"]))
    a = ap.parse_args(argv)
    torch.set_grad_enabled(False)
    torch.set_num_threads(a.threads)
    dev = torch.device(a.device)
    tag = a.tag or Path(a.weights).stem
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:6.0f} s] {m}", flush=True)  # noqa: E731

    model, cfg, mu, sd = load_run(a.run, a.weights, dev)
    feats = K.Features(cfg["input"], mu, sd, {"train": a.feat_train, "eval": a.feat_eval})
    stash = {}

    def onestep(model_, E, dev_, bs=4096):
        Q, P = EL.onestep_lh(model_, E, dev_)
        stash["p_onestep"], stash["q_onestep"], stash["q_real"] = P, Q, E
        return Q

    def rollout(model_, E, dev_, bs=1024):
        Q, P = EL.rollout_lh(model_, E, dev_)
        stash["p_rollout"], stash["q_rollout"] = P, Q
        return Q

    old = EP.onestep, EP.rollout
    EP.onestep, EP.rollout = onestep, rollout
    try:
        res, check = EP.run_eval(model, feats.q_embed(model, dev), dev, log, a.fit_videos, a.max_eval, str(K.H5["train"]), str(K.H5["eval"]), keep_fit=True)
    finally:
        EP.onestep, EP.rollout = old
    Ef = res["emb_fit"]
    res["p_real"] = EL.real_momentum(stash["q_real"])
    res["p_onestep"] = stash["p_onestep"].numpy().astype(np.float32)
    res["p_rollout"] = stash["p_rollout"].numpy().astype(np.float32)
    for k in ("real", "onestep", "rollout"):
        res[f"q_{k}"] = stash[f"q_{k}"].numpy().astype(np.float32)
    np.savez_compressed(out / f"eval_{tag}.npz", **res)
    meta = {"run": str(Path(a.run).resolve()), "weights": str(Path(a.weights).resolve()), "arm": cfg["arm"], "seed": cfg["seed"], "input": cfg["input"],
            "weights_sha256": C.sha256_of(a.weights, 16), "fit_videos": int(len(res["fit_videos"])), "eval_videos": int(len(res["params"])),
            "check": check, "seconds": round(time.time() - t0), "torch": torch.__version__, "host": __import__("socket").gethostname(), "gpu": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
            "convention": {"first_predicted_frame": EL.FIRST, "onestep": "frame t from real frames t-4..t-1", "rollout": "anchor frame 3 (real frames 0..3), step k = frame 3 + k",
                           "real_q": "projector(standardized stored DINOv2 feature)"},
            "features": {"train": a.feat_train, "eval": a.feat_eval, "key": cfg["input"]},
            "code_sha256": {f: C.sha256_of(C.HERE / f, 16) for f in ("eval_k6.py", "k6_common.py", "eval_lehami.py", "lh_common.py")}}
    (out / f"eval_{tag}.json").write_text(json.dumps(meta, indent=1, default=float))
    log("evaluation written (readout check values are in the json)")
    cf, fold, check_cf = RC.cross_fit(res, Ef, dev, log)
    Pf = EL.real_momentum(torch.from_numpy(Ef))
    vcf, check_p = EL.cross_fit_p(res, Pf, fold, dev, log)
    np.savez_compressed(out / f"eval_{tag}_cf.npz", fold=fold, **cf, **vcf)
    meta_cf = {"run": meta["run"], "weights": meta["weights"], "eval": str((out / f"eval_{tag}.npz").resolve()), "check_real_frames": check_cf,
               "check_p_probe_real_frames": check_p, "seconds": round(time.time() - t0)}
    (out / f"eval_{tag}_cf.json").write_text(json.dumps(meta_cf, indent=1, default=float))
    log("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
