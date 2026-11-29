"""K6 readout of the real frames (K0's form; notes/lehami.md "## K6": "K0 의 readout (입력 feature 와 q)"; Coder 2026-11-29).

  python -I results/lehami_phyworld/k6_k0.py --out <dir> --ckpt NAME RUN_DIR WEIGHTS [--ckpt ...] [--device cuda]
  python -I results/lehami_phyworld/k6_k0.py --out <dir> --input-only cls|patchmean [--device cuda]     # the input feature alone, before any training

Two features per checkpoint, each through K0's real-frame path unchanged (k0_readout.read_feature: eval_phyworld.run_eval with the predictions NaN, then
readout_cf.cross_fit; k0_readout.feature_values with DINO-WM's real-frame mask): "proj" = q (the projector output, the latent of the K6 evaluation) and
"input" = the standardized stored DINOv2 feature (384) the projector reads (the run's stats.npz). --input-only reads "input" with the stats of the training
features (the same stats every run of that input writes) and needs no checkpoint: the narrative item of the K6 plan (G1: fast mean >= 4.7 and fast slope >= 0.7,
S: ID slope >= 0.8 of the real-frame readout of the input feature).
Writes <out>/k0_<NAME>.json (feature values, GPU, host, sha256) and k0_<NAME>.npz (the probe outputs). --input-only writes k0_K6input_<cls|mean>.json / .npz.
"""
import argparse
import json
import socket
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import k6_common as K  # noqa: E402
import lh_common as C  # noqa: E402
import k0_readout as KR  # noqa: E402
import eval_k6 as EK  # noqa: E402
import make_report as MR  # noqa: E402

FEATS = ("proj", "input")


def read(name, feats, model, dev, a, out, D, extra):
    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:6.0f} s] {name}: {m}", flush=True)  # noqa: E731
    embeds = {"input": feats.input_embed()}
    if model is not None:
        embeds["proj"] = feats.q_embed(model, dev)
    values, arrays = {}, {}
    for f, emb in embeds.items():
        log(f"reading {f}")
        res, check, cf, fold, check_cf = KR.read_feature(model, emb, dev, log, a.fit_videos, a.max_eval, str(K.H5["train"]), str(K.H5["eval"]))
        n = len(res["params"])
        assert np.allclose(res["params"], D["params"][:n]), "different eval videos than the DINO-WM file"
        values[f] = KR.feature_values(res, check, cf, check_cf, D["ok"]["real"][:n])
        for k in KR.PROBE_KEYS:
            arrays[f"{f}_{k}"] = res[k]
        for k in KR.CF_KEYS:
            arrays[f"{f}_{k}"] = cf[k]
        arrays["fold"], arrays["fit_videos"] = fold, res["fit_videos"]
        arrays[f"{f}_real"] = np.asarray(res["emb_real"] if f == "input" else emb(str(K.H5["eval"]), np.arange(n)), np.float32)   # proj_real: k0_table.compare_one
        if f == "proj":
            arrays["proj_fit"] = np.asarray(res["emb_fit"], np.float32)
    np.savez_compressed(out / f"k0_{name}.npz", **arrays)
    dev_name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"
    meta = {"name": name, "features": values, "gpu": dev_name, "host": socket.gethostname(), "torch": torch.__version__,
            "kind": "k6", "protocol": {"fit_videos": a.fit_videos, "eval_videos": a.max_eval or 1056, "eval_video_ids": None, "full": a.fit_videos == 3000 and not a.max_eval},
            "code_sha256": {f: C.sha256_of(C.HERE / f, 16) for f in ("k6_k0.py", "k6_common.py", "k0_readout.py", "eval_k6.py")}, "seconds": round(time.time() - t0), **extra}
    K.write_json(out / f"k0_{name}.json", meta)
    log("done (values in the json)")
    return meta


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", nargs=3, action="append", default=[], metavar=("NAME", "RUN_DIR", "WEIGHTS"))
    ap.add_argument("--input-only", choices=K.INPUTS)
    ap.add_argument("--fit-videos", type=int, default=3000)
    ap.add_argument("--max-eval", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--dinowm", default=str(C.ROOT / "results" / "phyworld" / "main" / "eval_step60000.npz"))
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    torch.set_grad_enabled(False)
    torch.set_num_threads(a.threads)
    dev = torch.device(a.device)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    D = MR.analyse(a.dinowm)
    if a.input_only:
        name = f"K6input_{K.TAG[a.input_only]}"
        if (out / f"k0_{name}.json").exists() and not a.force:
            print(f"{name}: done already", flush=True)
            return 0
        mu, sd = K.stats(K.load_feature("train", a.input_only))
        read(name, K.Features(a.input_only, mu, sd), None, dev, a, out, D, {"input": a.input_only, "stats": "of the training features"})
    for name, run, weights in a.ckpt:
        if (out / f"k0_{name}.json").exists() and not a.force:
            print(f"{name}: done already", flush=True)
            continue
        model, cfg, mu, sd = EK.load_run(run, weights, dev)
        read(name, K.Features(cfg["input"], mu, sd), model, dev, a, out, D,
             {"input": cfg["input"], "arm": cfg["arm"], "seed": cfg["seed"], "run": str(Path(run).resolve()), "weights": str(Path(weights).resolve()),
              "weights_step": int(Path(weights).stem.replace("weights_step", "")) if Path(weights).stem.startswith("weights_step") else None,
              "weights_sha256": C.sha256_of(weights)})
        del model
    return 0


if __name__ == "__main__":
    sys.exit(main())
