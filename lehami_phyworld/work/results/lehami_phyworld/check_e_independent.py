"""Check (e), second half: some entries of an eval file recomputed by hand, from the model and the frames.

  python -I results/lehami_phyworld/check_e_independent.py <run dir with config.json> <weights .pt> <eval npz of eval_lehami.py> [--videos 2]

For the first videos of the eval file (the video ids are in eval_video_ids when --eval-videos was used): encode the 32 frames
again, build the one-step state of frames 4, 9, 12, 31 (q_(t-1) and the causal SG of q_(t-4..t-1) with the weights written out
here) and the 10-step rollout from the anchor, call the predictor, and compare with q_real, q_onestep and q_rollout (frame 13)
of the file. All differences must be below 1e-5 (float32, same device). Exit code 1 otherwise.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h5py  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import eval_lehami as E  # noqa: E402

WC = np.array([0.45, -0.85, -0.65, 1.05])  # causal SG, frames t-3..t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("weights")
    ap.add_argument("eval_npz")
    ap.add_argument("--videos", type=int, default=2)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    dev = torch.device(a.device)
    model, _ = E.load_run(a.run, a.weights, dev)
    L = np.load(a.eval_npz)
    ids = L["eval_video_ids"] if "eval_video_ids" in L.files else np.arange(len(L["params"]))
    enc = E.EP.Encoder(model, dev)
    with h5py.File(E.EP.DATA / "parabola_eval.h5", "r") as f:
        z = [enc(f["pixels"][int(v) * 32 : (int(v) + 1) * 32]).numpy().astype(np.float64) for v in ids[: a.videos]]
    act = model.action_encoder(torch.zeros(1, 1, 1, device=dev))
    d = z[0].shape[-1]
    w_q = w1 = w2 = 0.0
    for i, zi in enumerate(z):
        w_q = max(w_q, float(np.abs(zi - L["q_real"][i]).max()))
        for t in (4, 9, 12, 31):
            win = zi[t - 4 : t]
            st = torch.from_numpy(np.concatenate([win[-1], (WC[:, None] * win).sum(0)])).float().view(1, 1, -1).to(dev)
            out = model.predictor(st, act, None)[0, 0].detach().cpu().numpy()
            w1 = max(w1, float(np.abs(out[:d] - L["q_onestep"][i, t]).max()))
        st = torch.from_numpy(np.concatenate([zi[3], (WC[:, None] * zi[:4]).sum(0)])).float().view(1, 1, -1).to(dev)
        for _ in range(10):
            st = model.predictor(st, act, None).detach()
        w2 = max(w2, float(np.abs(st[0, 0, :d].cpu().numpy() - L["q_rollout"][i, 13]).max()))
    print(f"{len(z)} videos: q_real vs encode {w_q:.1e}, q_onestep (frames 4, 9, 12, 31) vs by hand {w1:.1e}, q_rollout frame 13 (k = 10) vs 10 steps by hand {w2:.1e}")
    sys.exit(0 if max(w_q, w1, w2) < 1e-5 else 1)


if __name__ == "__main__":
    main()
