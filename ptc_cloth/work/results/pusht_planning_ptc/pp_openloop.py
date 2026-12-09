"""PushT planning: open-loop latent error of D-eq, PT-C and D-pub (design 6.5, narrative; Coder 2026-12-06). dino_wm env, GPU (CPU for tests).

The formula of repro/eval/pusht_openloop_error.py (thread0-pusht-lh): on the 21 validation trajectories, the model is given real frames once and then rolled with the
trajectory's own actions (later frames are never encoded again); at every model step (5 env steps) the predicted visual and proprio latents are compared with the
encoded real frames (MSE over patches and dimensions), averaged over the trajectories long enough. Here every row gets the number of real frames it was trained
with (design 6.5): PT-C 4 (raw 0, 5, 10, 15), D-eq 3 and D-pub 3 (raw 5, 10, 15; the public model was trained with history 3). The last given frame is raw 15 for
every row, so the rows are compared on the same real frames: model step k is raw 15 + 5k. Reported steps: 1, 5, 10, 15 (5, 25, 50, 75 env steps), and every step.
Frames: the validation trajectories' frames and transform (PushTDataset.get_frames), encoded by the public model's encode_obs (every row's encoder, V-obj); actions:
the dataset's normalized actions joined per model step. The rows' rollouts are pp_plan.Models.rollout_from (the planning path).
usage: python results/pusht_planning_ptc/pp_openloop.py --out runs/pusht_planning_ptc/openloop/openloop.json [--device cuda]
Never overwritten.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pp_common as P  # noqa: E402

LAST, REPORT = 15, (1, 5, 10, 15)
ROWS = {"ptc": (0, 5, 10, 15), "deq": (5, 10, 15), "pub": (5, 10, 15)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--rows", default="deq,ptc,pub")
    ap.add_argument("--max_traj", type=int, default=0)
    ap.add_argument("--ptc_run", default=str(P.TRAIN / "PTC_s0"))
    ap.add_argument("--deq_run", default=str(P.TRAIN / "DEQ_s0"))
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    import hydra
    import torch
    import pp_plan as PL
    from einops import rearrange
    t0 = time.time()
    dev = torch.device(a.device)
    cfg = P.public_cfg()
    from datasets.pusht_dset import PushTDataset
    ds = PushTDataset(data_path=str(P.DATA / "val"), transform=hydra.utils.instantiate(cfg.env.dataset.transform))
    n_tr = a.max_traj or len(ds)
    res = {}
    for row in a.rows.split(","):
        M = PL.Models(row, a.ptc_run if row == "ptc" else a.deq_run, dev)
        per = []
        for i in range(n_tr):
            L = int(ds.get_seq_length(i))
            K = (L - 1 - LAST) // P.FS                        # model steps after raw 15 with a real frame
            raws = list(range(0, LAST + P.FS * K + 1, P.FS))
            obs, act, _, _ = ds.get_frames(i, list(range(L)))
            vis, pro = obs["visual"][raws], obs["proprio"][raws]
            with torch.no_grad():
                z = M.encode({"visual": vis[None].to(dev), "proprio": pro[None].to(dev)})
            hist = [r // P.FS for r in ROWS[row]]
            zh = {k: v[:, hist] for k, v in z.items()}
            steps = act[: (LAST // P.FS + K) * P.FS]
            sa = rearrange(steps, "(t f) d -> t (f d)", f=P.FS)       # model-step actions of raw 0, 5, ...
            a_hist = sa[hist[:-1]][None].to(dev) if row in ("deq", "pub") and len(hist) > 1 else None
            plan_a = sa[LAST // P.FS: LAST // P.FS + K][None].to(dev)
            with torch.no_grad():
                pred = M.rollout_from(zh, a_hist, plan_a)            # D-pub: the VWorldModel path with its 2 history actions
            pv, pp = pred["visual"][0], pred["proprio"][0]
            if row != "ptc":
                pv, pp = pv[len(hist):], pp[len(hist):]           # VWorldModel's rollout returns the given frames too
            rv, rp = z["visual"][0, LAST // P.FS + 1:], z["proprio"][0, LAST // P.FS + 1:]
            n = min(len(pv), len(rv))
            per.append({"K": n, "visual": ((pv[:n] - rv[:n]) ** 2).flatten(1).mean(1).cpu().numpy(), "proprio": ((pp[:n] - rp[:n]) ** 2).mean(1).cpu().numpy()})
        maxk = max(d["K"] for d in per)
        by = []
        for k in range(1, maxk + 1):
            dd = [d for d in per if d["K"] >= k]
            by.append({"model_step": k, "env_steps": P.FS * k, "n": len(dd), "visual_mse": float(np.mean([d["visual"][k - 1] for d in dd])),
                       "proprio_mse": float(np.mean([d["proprio"][k - 1] for d in dd]))})
        res[row] = {"history_raw_frames": list(ROWS[row]), "report": {str(k): by[k - 1] for k in REPORT if k <= len(by)}, "by_step": by,
                    "weights": str(M.weights) if M.weights else str(P.PUB / "checkpoints" / "model_latest.pth")}
        del M
    P.write_json(out, {"rows": res, "trajectories": n_tr, "last_given_raw_frame": LAST, "device": P.device_record(a.device),
                       "code_sha256": {f: P.sha256(HERE / f) for f in ("pp_openloop.py", "pp_plan.py")}, "seconds": round(time.time() - t0, 1)})
    print(f"wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
