"""Push Sand videos, step 1: the drawn frames (design results/lab/design/20261208_ptc_other_datasets/design.md 7; Lab 2026-12-08, the user's request
"Push Sand Table 및 영상"; Coder2). dino_wm env, GPU of the evaluation (host0), cwd thread0-clothsize with repro/env.sh sourced.

The passed po_sand_eval.py (SHA256SUMS_po_sand_eval 70b3e55c) is imported unchanged: baseline, episodes, frames_actions, the encoder and the same rollout /
one-step calls. Episodes: the first 3 of ind_test and the first 5 of ood_test in the dataset's order (all inside the first 100 that the evaluation and the
two analyses used; no value is read to choose them). PT-C = seed 0 at step 61,170 (e30). Every predicted frame and every real context frame is drawn by the
baseline DINO-WM run's decoder (the evaluation's decoder); GT is the real frame itself (224, the dataset transform).
Frames of the 13 model steps (raw 0, 5, ..., 60):
  gt              the real frames
  dino_roll       steps 0-3: Enc-Dec of the real frame; 4-12: DINO-WM rollout from the real frame 3
  ptc_roll        steps 0-3: Enc-Dec of the real frame (PT-C's cache tokens); 4-12: PT-C rollout from the real frames 0-3
  dino_one / ptc_one   steps 0-3 as above; 4-12: the one-step prediction from the real frame(s) before the step
Writes <PO_RUNS>/sand/vframes/frames.npz (uint8 (8, 13, 224, 224, 3) per key, plus group, episode names, meta json) with its sha256 beside; never overwritten.
The episodes are run as the first batch of 10 of each split, as the evaluation ran them (bs 10), and the picked ones are taken from it, so that the
numbers are the evaluation's. Check: the sand pixel counts of the drawn rollout and one-step frames equal the stored evaluation's px/roll and px/one of the same
episodes (e30 and DINOWM) within 1 pixel per frame (same card); else nothing is written, exit 3. Only counts of frames, paths and pass / fail are printed.
usage: python results/ptc_other/po_sand_vframes.py --run <PO_TRAIN_RUNS>/PTC_sand_s0 [--device cuda]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import po_sand_eval as SE  # noqa: E402  (passed, unchanged)

PS, ROOT, RUNS = SE.PS, SE.ROOT, SE.RUNS
PICK = {"ind": 3, "ood": 5}
K = 13
STEP, EPOCH_PTC = 61170, 30
PX_TOL = 1.0
KEYS = ("gt", "dino_roll", "ptc_roll", "dino_one", "ptc_one")


def decode_u8(model, z_raw, dev):
    """raw tokens (b, T, 196, 384) -> uint8 frames (b, T, 224, 224, 3) by the baseline's decoder (the same call and batch shape as po_sand_eval.count)"""
    import torch
    from cloth_size_eval import to_u8
    b, T = z_raw.shape[:2]
    with torch.no_grad():
        pd = model.proprio_encoder.emb_dim if hasattr(model.proprio_encoder, "emb_dim") else 10
        img = model.decode_obs({"visual": z_raw.to(dev).float(), "proprio": torch.zeros(b, T, pd, device=dev)})[0]["visual"]
    u8 = to_u8(img.reshape(b * T, *img.shape[2:]).cpu())
    return np.asarray(u8).reshape(b, T, *np.asarray(u8).shape[1:])


def sand_px(frames_u8):
    from eval_acwm_phys_quant import measure
    return np.array([measure(SE.ENV, f)[0]["sand"][0] for f in frames_u8], np.float64)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--epoch", type=int, default=18)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--bs", type=int, default=10)
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    import torch
    torch.set_num_threads(a.threads)
    dev = torch.device(a.device)
    sys.path.insert(0, os.path.join(PS.repo(), "repro", "eval"))
    from cloth_size_eval import to_u8
    bm, bcfg, bck = SE.baseline(dev, a.epoch)
    import po_sand_train as PT
    PT.swap()
    sys.path.insert(0, str(ROOT / "results" / "lc6_patch"))
    import lc6p_train as TR
    sys.path.insert(0, str(ROOT / "results" / "lehami_cloth"))
    import lc_eval as LE
    run = Path(a.run)
    rcfg = json.load(open(run / "config.json"))
    assert rcfg["seed"] == 0, "the videos use seed 0"
    model = TR.M.build(rcfg["kind"], rcfg["arm"], None)
    w = run / f"weights_step{STEP}.pt"
    model.load_state_dict(torch.load(w, map_location="cpu", weights_only=True), strict=True)
    model = model.to(dev).eval()
    P, enc, resize = PS.encoder(dev)
    st_path = PS.STORE / "token_stats.npz"
    s = np.load(st_path)
    mu = torch.as_tensor(s["token_mean"], dtype=torch.float32, device=dev)
    sd = torch.as_tensor(s["token_std"], dtype=torch.float32, device=dev)
    out = SE.fresh(Path(a.out) if a.out else RUNS / "sand" / "vframes" / "frames.npz")
    stored = {n: np.load(RUNS / "sand" / "eval" / f"{n}.npz", allow_pickle=False) for n in ("DINOWM_sand", f"PTC_sand_s0_e{EPOCH_PTC}")}
    frames = {k: [] for k in KEYS}
    groups, names, check = [], [], {"tol_px": PX_TOL, "max_abs_px_diff": {}}
    t0 = time.time()
    for g, split in SE.GROUPS.items():
        base, idxs = SE.episodes(bcfg, split, a.bs)
        b = len(idxs)
        got = [base.video_names[i] for i in idxs]
        assert got == [str(x) for x in stored["DINOWM_sand"][f"episodes/{g}"][:b]], f"{g}: the episodes differ from the stored evaluation"
        fa = [SE.frames_actions(base, i) for i in idxs]
        vis = torch.stack([f[0] for f in fa])
        act = torch.stack([f[1] for f in fa]).to(dev)
        with torch.no_grad():
            zb = bm.encode_obs({"visual": vis.to(dev), "proprio": torch.zeros(b, K, 1, device=dev)})["visual"]              # (b, 13, 196, 384)
            z_r, _ = bm.rollout({"visual": vis[:, 3:4].to(dev), "proprio": torch.zeros(b, 1, 1, device=dev)}, act[:, 3:12])
            dr = z_r["visual"][:, 1:10]
            do = torch.stack([bm.rollout({"visual": vis[:, k - 1:k].to(dev), "proprio": torch.zeros(b, 1, 1, device=dev)}, act[:, k - 1:k])[0]["visual"][:, 1]
                              for k in range(4, K)], 1)
            tok = torch.stack([P.encode(enc, resize, vis[j], dev).to(dev) for j in range(b)]).float()
            Z = ((tok - mu) / sd).reshape(b, K, -1)
            A = model.action_encoder(act)
            roll = LE.forward("lehami", model, Z[:, :4], A, 3, 9)
            one = torch.stack([LE.forward("lehami", model, Z[:, k - 4:k], A, k - 1, 1)[:, -1] for k in range(4, K)], 1)
            pr = roll.reshape(b, 9, 196, -1) * sd + mu
            po = one.reshape(b, 9, 196, -1) * sd + mu
        ctx_d, ctx_p = decode_u8(bm, zb[:, :4], dev), decode_u8(bm, tok[:, :4], dev)
        pred = {"dino_roll": (decode_u8(bm, dr, dev), ctx_d, "roll", "DINOWM_sand"), "dino_one": (decode_u8(bm, do, dev), ctx_d, "one", "DINOWM_sand"),
                "ptc_roll": (decode_u8(bm, pr, dev), ctx_p, "roll", f"PTC_sand_s0_e{EPOCH_PTC}"),
                "ptc_one": (decode_u8(bm, po, dev), ctx_p, "one", f"PTC_sand_s0_e{EPOCH_PTC}")}
        for j in range(PICK[g]):
            frames["gt"].append(np.asarray(to_u8(vis[j])))
            for name, (img, ctx, key, st) in pred.items():
                d = float(np.max(np.abs(sand_px(img[j]) - stored[st][f"px/{key}/{g}"][j, 4:])))
                check["max_abs_px_diff"][name] = max(d, check["max_abs_px_diff"].get(name, 0.0))
                frames[name].append(np.concatenate([ctx[j], img[j]], 0))
            groups.append(g)
            names.append(got[j])
        print(f"{g}: {PICK[g]} of the first {b} episodes ({time.time() - t0:.0f} s)", flush=True)
    check["passed"] = bool(all(v <= PX_TOL for v in check["max_abs_px_diff"].values()))
    print(f"check against the stored evaluation's px (roll, one): passed {check['passed']}", flush=True)
    if not check["passed"]:
        return 3
    meta = {"what": "Push Sand video frames (design 7)", "pick": PICK, "ptc": {"seed": 0, "step": STEP, "weights_sha256": SE.sha256(w)},
            "batch": a.bs, "baseline": {"path": str(bck), "sha256": SE.sha256(bck)}, "statistics_sha256": SE.sha256(st_path), "check": check,
            "stored_sha256": {n: SE.sha256(RUNS / "sand" / "eval" / f"{n}.npz") for n in stored}, "device": PS.device_record(dev),
            "code_sha256": {"po_sand_vframes.py": SE.sha256(__file__), "po_sand_eval.py": SE.sha256(SE.__file__)}}
    np.savez_compressed(str(out) + ".tmp.npz", group=np.array(groups), episode=np.array(names), meta=np.array(json.dumps(meta)),
                        **{k: np.stack(v) for k, v in frames.items()})
    os.replace(str(out) + ".tmp.npz", out)
    Path(str(out) + ".sha256").write_text(f"{SE.sha256(out)}  {out.name}\n")
    print(f"wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
