"""K2 step-0 check (notes/lehami.md, "K2": the start check). Run it on the device the training uses, before the training.

  python -I results/lehami_phyworld/k2_check_step0.py --arm A --seed 0 [--weights <LeWM weights .pt>] [--device cuda] [--videos 4] [--out step0_check.json]

What it builds is what train_lehami.py --init-encoder builds: lh_common.build_model(arm, seed), then init_encoder_from(model, weights). It checks
  1. the transfer is strict: every encoder key of the LeWM file is a key of the model's encoder and the other way round, same shapes and dtypes
     (init_encoder_from raises otherwise), keys outside the encoder are not copied;
  2. the encoder of the K2 model equals the encoder of the LeWM model of that file (every tensor, bit for bit);
  3. the other modules (projector, action encoder, predictor) of the K2 model equal those of a second build_model(arm, seed), bit for bit;
  4. on this device, for the frames of the first --videos eval videos, the CLS token of the K2 encoder equals the CLS token of the LeWM
     model (bit for bit) (the same preprocessing, float32, eval mode).
Writes the result as json (GPU name, host, torch, sha256 of the file and of the code) and exits with 1 when a check fails.
"""
import argparse
import json
import socket
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h5py  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import lh_common as C  # noqa: E402
import eval_phyworld as EP  # noqa: E402  (le-wm-phyworld/phyworld)


def other_modules_equal(model, ref):
    """the state of model and ref outside the encoder: (all equal, number of tensors compared, the keys that differ)"""
    a, b = model.state_dict(), ref.state_dict()
    keys = [k for k in b if not k.startswith("encoder.")]
    diff = [k for k in keys if k not in a or not torch.equal(a[k], b[k])] + [k for k in a if not k.startswith("encoder.") and k not in b]
    return not diff, len(keys), diff


def encoders_equal(a, b):
    sa, sb = a.encoder.state_dict(), b.encoder.state_dict()
    diff = [k for k in sa if k not in sb or not torch.equal(sa[k], sb[k])] + [k for k in sb if k not in sa]
    return not diff, len(sa), diff


@torch.no_grad()
def cls_of(model, prep, u8, dev, bs=256):
    """CLS tokens (n, 192), float32 on the CPU, of uint8 frames (n, 224, 224, 3) in eval mode"""
    model.eval()
    out = []
    for s in range(0, len(u8), bs):
        pix = prep({"pixels": torch.from_numpy(u8[s : s + bs]).permute(0, 3, 1, 2)})["pixels"].to(dev)
        out.append(C.vit_cls(model, pix).float().cpu())
    return torch.cat(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True, choices=C.ARMS)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--weights", default=str(C.LEWM_RUN1_WEIGHTS), help="the LeWM weights file of the start (default: run1, K0's run1)")
    ap.add_argument("--lewm-run", default=None, help="the folder with the config.json of that LeWM run (default: the folder of --weights)")
    ap.add_argument("--sha256", default=C.LEWM_RUN1_SHA256, help="sha256 (prefix) that file must have; empty = do not check")
    ap.add_argument("--eval-h5", default=str(EP.DATA / "parabola_eval.h5"))
    ap.add_argument("--videos", type=int, default=4, help="eval videos (32 frames each) whose CLS are compared")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", default=None, help="json file for the result")
    a = ap.parse_args(argv)
    torch.set_grad_enabled(False)
    dev = torch.device(a.device)
    if dev.type == "cpu":
        torch.set_num_threads(a.threads)
    res = {"arm": a.arm, "seed": a.seed, "gpu": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu", "host": socket.gethostname(), "device": str(dev),
           "torch": torch.__version__, "weights": str(Path(a.weights).resolve()),
           "code_sha256": {f: C.sha256_of(C.HERE / f) for f in ("k2_check_step0.py", "lh_common.py")}}
    model = C.build_model(a.arm, seed=a.seed)
    ref = C.build_model(a.arm, seed=a.seed)  # the LH-P initial weights of this arm and seed, untouched
    rec = C.init_encoder_from(model, a.weights, a.sha256 or None)
    res["init_encoder"] = rec
    ok_o, n_o, d_o = other_modules_equal(model, ref)
    res["other_modules_equal_to_build_model"] = {"equal": ok_o, "tensors": n_o, "different": d_o}
    lewm = EP.load_model(a.lewm_run or Path(a.weights).parent, a.weights, torch.device("cpu"))
    ok_e, n_e, d_e = encoders_equal(model, lewm)
    res["encoder_equal_to_lewm"] = {"equal": ok_e, "tensors": n_e, "different": d_e}
    model, lewm = model.to(dev), lewm.to(dev)
    enc = EP.Encoder(lewm, dev)
    with h5py.File(a.eval_h5, "r") as f:
        u8 = np.ascontiguousarray(f["pixels"][: a.videos * EP.T])
    c_k2, c_lewm = cls_of(model, enc.prep, u8, dev), cls_of(lewm, enc.prep, u8, dev)
    res["cls"] = {"frames": int(len(u8)), "dim": int(c_k2.shape[1]), "equal": bool(torch.equal(c_k2, c_lewm)), "max_abs_diff": float((c_k2 - c_lewm).abs().max())}
    res["passed"] = bool(ok_o and ok_e and res["cls"]["equal"] and res["cls"]["dim"] == C.ENC_DIM and rec["keys_not_copied"] > 0)
    text = json.dumps(res, indent=1)
    if a.out:
        Path(a.out).write_text(text)
    print(f"K2 step 0, arm {a.arm} seed {a.seed} on {res['gpu']} ({res['host']}): {rec['encoder_tensors']} encoder tensors transferred (file sha256 {rec['weights_sha256'][:16]}, "
          f"encoder sha256 {rec['encoder_sha256'][:16]}), {rec['keys_not_copied']} keys outside the encoder not copied; encoder equals LeWM's: {ok_e}; "
          f"projector, action encoder, predictor equal build_model: {ok_o}; CLS of {res['cls']['frames']} frames equal LeWM's: {res['cls']['equal']} "
          f"(max |diff| {res['cls']['max_abs_diff']:.3g}) -> {'PASSED' if res['passed'] else 'FAILED'}", flush=True)
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
