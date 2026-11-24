#!/usr/bin/env python3
"""Stage 0 of the size conservation law test: the six checks S0a-S0f of design 9.1 on the pilot data of the ladder candidates (design results/lab/design/20261119_size_conservation_law/design.md 9.1; request CC2).
Data and measurement checks only: the script reads the output of the generator (gen_ladder.py: mp4, .meta, metadata.pt, .status.json) and uses the frozen encoder and the decoder of a checkpoint. It never calls the
predictor: the checkpoint is loaded, the entry "predictor" is dropped at once, and the model is built with predictor=None (models.visual_world_model.VWorldModel allows it). Nothing in the script reads a model
prediction, and the rung choice (select_rungs.py) reads stage0.json only.

For every candidate (default the eight of cloth_env_ladder.LADDER_AREA) with the splits <name>_pilot_n1 and <name>_pilot_n3 (20 episodes each) in --root:
  S0a area      mean cloth pixels of frame 3 (decoded mp4 frame, 512x512, measure.cloth_pixels, the n1 episodes; the n3 episodes have the same frame 3, written too) / (AREA * 14159.2375): pass when within 3 %.
  S0b stable    per k (n1 and n3 apart): the fraction of the pilot episodes whose first attempt was unstable for that k (.meta "attempts"[0]) or that no attempt made stable (.status.json "exhausted"):
                pass when <= 10 % and none was exhausted (10 attempts). A candidate that passes for n1 and fails for n3 is usable without n3 (n3_usable false).
  S0c in frame  fraction of the pilot episodes (n1 and n3 pooled) in which the cloth mask touches the outer pixel row or column of the 512x512 frame in any of the 65 decoded frames: pass when <= 5 %.
  S0d visible   (design 9.1 as changed by the Designer, 2026-11-19 05:40:56Z) at the model steps 0-12 (the frames 0, 5, ..., 60), Real cloth pixels at 224x224 (the dataset transform of the evaluation, the HSV
                rule of eval_acwm_phys_quant.measure): the mean over the pilot episodes of every step is >= 150, and the (episode, step) cells with fewer than 50 pixels are at most 10 % of all cells. n1 and
                n3 apart (and pooled). The smallest count over all 65 frames of all episodes is written as a value only (min_px_224_all_frames_value_only), it is not used.
  S0e held      largest distance between a gripper ball centre and the cloth corner it holds over all frames (.meta held_dist_max): pass when <= 0.02, or when every pilot episode has held_by_structure
                (the corner is a particle of infinite mass that cloth_env.step moves with the ball: the distance is a constant offset, written as min and max); the note says which of the two.
  S0f readout   P_EncDec of the encoder -> decoder of the Real frames: step k (1-12) the mean over the pilot episodes of the decoded cloth pixels / the same mean of the Real frames (the definition of P(k); not
                a mean of per-episode ratios), and the ratio of the sums over the steps 1-12 (the definition of P_roll of the 30-epoch test, ms_lib.size_error_rows): pass when the sum is in 0.90-1.10 and
                every step is in 0.85-1.15 (both ends included). The range of the per-episode ratios (episode_step_ratio_range, episode_sum_ratio_range) is written as a value only.

Which episodes the checks S0c-S0f judge (--rule): `pooled` = the 40 pilot episodes of n1 and n3 together (the literal reading of "per candidate"); `per_k` = n1 and n3 apart: the rung is judged by n1
(S0a-S0f of the n1 pilot) and its n3 is usable when n3 also passes S0b-S0f (the reading of S0b extended to the other checks; the Designer's decision is in design.md section 9.1). The file has the values and flags
of n1, n3 and pooled in both cases and says which rule made candidate_passes and n3_usable.
Thresholds are the constants THRESH below, written into stage0.json. Pass flags only: the file has no verdict sentence.

usage (cwd anywhere; the python of thread0 with `source repro/env.sh`; DINO_TRAIN set):
  python stage0_check.py --root $DATASET_DIR/cloth_sim_ladder --names a020,a015,... --scales runs/lab/size_law/s0/ladder_scale.json --out results/lab/size_law/values/stage0.json [--device cuda] [--earlier stage0_round1.json]
  python stage0_check.py --existing $DATASET_DIR/cloth_sim:a248_test --max_eps 10 --out small.json       S0f on the first 10 episodes of an existing split (the small check of CC2: P_EncDec of
                                                                                                             a248_test is 0.971 in the 30-epoch test)
  --rule per_k|pooled   how candidate_passes and n3_usable are made from the flags (default per_k)
  --pilot_n 20      the number of pilot episodes that were asked for (the S0b fraction counts the episodes that no attempt made stable)
  --checkpoint train_cloth_sim_h1f5:15   <name>:<epoch> under $DINO_TRAIN/outputs; only the encoder, decoder and the encoders of proprio and action are used
  --earlier f.json  the stage0.json of an earlier round (s was fitted again): its S0a result is written as s0a_history
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = os.environ["DINO_WORK"]
CLOTHSIZE = f"{ROOT}/thread0"
CLOTHSIM = f"{ROOT}/thread0/repro/cloth_sim"
HERE = os.path.dirname(os.path.abspath(__file__))

# design 9.1 (literally): the conditions of the six checks
THRESH = {
    "s0a_area_rel": 0.03,  # |mean px at frame 3 / target - 1| <= 3 %
    "s0b_redrawn_max": 0.10,  # redrawn episodes <= 10 %, and none without a stable attempt in 10 attempts (n1 and n3 apart)
    "s0c_edge_max": 0.05,  # episodes in which the cloth mask touches the edge of the picture <= 5 %
    "s0d_step_mean_min": 150,  # at every model step 0-12 the mean over the pilot episodes of the Real cloth pixels (224x224) >= 150
    "s0d_cell_min": 50,  # an (episode, step) cell with fewer Real cloth pixels than this counts as dark ...
    "s0d_cell_fraction_max": 0.10,  # ... and the dark cells are at most 10 % of all cells
    "s0e_dist_max": 0.02,  # gripper ball - held corner <= 0.02 in every frame (or held by structure)
    "s0f_sum": [0.90, 1.10],  # P_EncDec over the steps 1-12, both ends included
    "s0f_step": [0.85, 1.15],  # P_EncDec of every step 1-12, both ends included
}
STEPS = list(range(1, 13))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def setup_imports():
    """the eval scripts of thread0 expect cwd = the repo root and repro/eval on the path"""
    os.chdir(CLOTHSIZE)
    sys.path.insert(0, CLOTHSIZE)
    sys.path.insert(0, os.path.join(CLOTHSIZE, "repro", "eval"))
    sys.path.insert(0, CLOTHSIM)


def load_enc_dec(name, epoch, dev):
    """the checkpoint of $DINO_TRAIN/outputs/<name> -> (model with encoder and decoder only, cfg, path). The predictor is dropped at once and never used (predictor=None)."""
    import hydra
    from omegaconf import OmegaConf
    d = Path(os.environ["DINO_TRAIN"]) / "outputs" / name
    cfg = OmegaConf.load(d / "hydra.yaml")
    path = d / "checkpoints" / f"model_{epoch}.pth"
    ck = torch.load(path, map_location=dev, weights_only=False)
    ck.pop("predictor", None)
    m = {k: v.to(dev) for k, v in ck.items() if k in ("encoder", "decoder", "proprio_encoder", "action_encoder")}
    if "encoder" not in m:
        m["encoder"] = hydra.utils.instantiate(cfg.encoder).to(dev)
    model = hydra.utils.instantiate(cfg.model, encoder=m["encoder"], proprio_encoder=m["proprio_encoder"], action_encoder=m["action_encoder"], predictor=None, decoder=m["decoder"],
                                    proprio_dim=cfg.proprio_emb_dim, action_dim=cfg.action_emb_dim, concat_dim=cfg.concat_dim, num_action_repeat=cfg.num_action_repeat,
                                    num_proprio_repeat=cfg.num_proprio_repeat)
    model.to(dev)
    model.eval()
    assert model.predictor is None
    return model, cfg, str(path)


def mp4_frames(path):
    cap = cv2.VideoCapture(path)
    out = []
    while True:
        ok, im = cap.read()
        if not ok:
            break
        out.append(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
    cap.release()
    return out


def touches_edge(mask):
    return bool(mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any())


@torch.no_grad()
def real_and_recon(model, cfg, root, split, dev, max_eps=0):
    """per episode of the split: cloth px of the Real model frames (13), of the encoder -> decoder of them (13), and of ALL 65 Real frames at 224x224 (the dataset transform of the evaluation)
    -> arrays (n, 13), (n, 13), list of (65,) arrays, episode names"""
    import hydra
    from datasets.acwm_phys_dset import ACWMPhysDataset
    from eval_acwm_phys import OBS_HW, Episode
    from cloth_size_eval import cloth, to_u8
    f, hw = cfg.num_hist * 0 + cfg.frameskip, OBS_HW["cloth_sim"]
    ds = cfg.env.dataset
    tf = hydra.utils.instantiate(ds.transform)
    kw = dict(normalize_action=cfg.normalize_action, action_dims=list(ds.action_dims), action_format=ds.action_format)
    train = ACWMPhysDataset(ds.data_path, "ind_train", **kw)  # the action statistics of the models (not used by this script's numbers)
    d = ACWMPhysDataset(root, split, transform=tf, action_stats=(train.action_mean, train.action_std), **kw)
    n = len(d.video_names) if not max_eps else min(max_eps, len(d.video_names))
    real, rec, allpx = [], [], []
    for e in range(n):
        ep = Episode(d, e, tf, hw)
        kf = min(len(ep.act) // f, (ep.n_obs - 1) // f) + 1
        fo = ep.vis[: f * (kf - 1) + 1 : f]  # (kf, 3, 224, 224)
        z = model.encode_obs({"visual": fo[None].to(dev), "proprio": torch.zeros(1, kf, 1, device=dev)})
        x = model.decode_obs(z)[0]["visual"][0]
        real.append(cloth(to_u8(fo))[0])
        rec.append(cloth(to_u8(x))[0])
        allpx.append(cloth(to_u8(ep.vis))[0])
    K = max(len(r) for r in real)
    pad = lambda rows: np.stack([np.concatenate([r, np.full(K - len(r), np.nan)]) for r in rows])
    return pad(real), pad(rec), allpx, [d.video_names[e] for e in range(n)]


def p_encdec(real, rec):
    """step ratios P(k) = mean_e rec[e, k] / mean_e real[e, k] for k = 1..12 and the ratio of the sums over the steps 1-12 (P_roll of the 30-epoch test)"""
    steps = [float(np.nanmean(rec[:, k]) / np.nanmean(real[:, k])) for k in STEPS]
    total = float(np.nansum(rec[:, 1:13]) / np.nansum(real[:, 1:13]))
    return {"sum_ratio": total, "step_ratios": steps, "min_step_ratio": min(steps), "max_step_ratio": max(steps), "episodes": int(len(real))}


def s0f_result(real, rec):
    r = p_encdec(real, rec)
    with np.errstate(divide="ignore", invalid="ignore"):
        per = rec[:, 1:13] / real[:, 1:13]  # per-episode, per-step ratios (a value only)
        per_sum = np.nansum(rec[:, 1:13], axis=1) / np.nansum(real[:, 1:13], axis=1)
    r["episode_step_ratio_range"] = [float(np.nanmin(per)), float(np.nanmax(per))]
    r["episode_sum_ratio_range"] = [float(np.nanmin(per_sum)), float(np.nanmax(per_sum))]
    lo, hi = THRESH["s0f_sum"]
    slo, shi = THRESH["s0f_step"]
    r["pass"] = bool(lo <= r["sum_ratio"] <= hi and all(slo <= x <= shi for x in r["step_ratios"]))
    return r


def read_meta(root, split):
    p = os.path.join(root, split, "metadata.pt")
    return torch.load(p, map_location="cpu", weights_only=True) if os.path.exists(p) else []


def read_status(root, split):
    p = os.path.join(root, split, ".status.json")
    return json.load(open(p)) if os.path.exists(p) else {}


def candidate(root, name, model, cfg, dev, pilot_n, scales, earlier, max_eps=0, rule="per_k"):
    import cloth_env_ladder as L
    from measure import cloth_mask, cloth_pixels
    out = {"name": name, "area": L.LADDER_AREA[name], "target_px": L.target_pixels(name)}
    if scales and name in scales:
        out["scale_s"], out["n_refits"], out["scale_history"] = scales[name].get("s"), scales[name].get("n_refits"), scales[name].get("history")
    splits = {k: f"{name}_pilot_n{k}" for k in (1, 3)}
    metas = {k: read_meta(root, sp) for k, sp in splits.items()}
    stat = {k: read_status(root, sp) for k, sp in splits.items()}
    out["episodes"] = {f"n{k}": len(m) for k, m in metas.items()}
    out["pilot_n_asked"] = pilot_n
    if max_eps:
        metas = {k: m[:max_eps] for k, m in metas.items()}
    if min(len(m) for m in metas.values()) == 0:
        out.update(pass_flags={}, candidate_passes=False, n3_usable=False, note="a pilot split has no episode (metadata.pt missing or empty)")
        return out
    # decoded 512x512 frames: S0a (frame 3) and S0c (the edge)
    px3, edge = {1: [], 3: []}, {1: [], 3: []}
    for k, sp in splits.items():
        for rec in metas[k]:
            fr = mp4_frames(os.path.join(root, sp, rec["video_path"]))
            assert len(fr) == 65, f"{sp}/{rec['video_path']}: {len(fr)} frames"
            px3[k].append(cloth_pixels(fr[3]))
            edge[k].append(any(touches_edge(cloth_mask(im)) for im in fr))
    # S0a
    mean1, mean3 = float(np.mean(px3[1])), float(np.mean(px3[3]))
    ratio = mean1 / out["target_px"]
    out["s0a"] = {"mean_px_frame3_n1": mean1, "mean_px_frame3_n3": mean3, "target_px": out["target_px"], "ratio": ratio, "limit": THRESH["s0a_area_rel"], "pass": bool(abs(ratio - 1) <= THRESH["s0a_area_rel"]),
                  "raw_px3_mean_n1_from_meta": float(np.mean([r["px3_raw"] for r in metas[1]]))}
    if earlier and name in earlier.get("candidates", {}):
        e = earlier["candidates"][name]
        out["s0a_history"] = [{"round_file": earlier.get("_file"), "ratio": e.get("s0a", {}).get("ratio"), "pass": e.get("s0a", {}).get("pass"), "scale_s": e.get("scale_s")}] + e.get("s0a_history", [])
    # S0b
    out["s0b"] = {}
    for k in (1, 3):
        redrawn = sum(1 for r in metas[k] if r["attempts"][0]["ok"].get(str(k)) is False)
        exhausted = len(stat[k].get("exhausted", {}))
        denom = max(pilot_n, len(metas[k]) + exhausted) if not max_eps else len(metas[k]) + exhausted
        frac = (redrawn + exhausted) / denom
        out["s0b"][f"n{k}"] = {"episodes_made": len(metas[k]), "redrawn_first_attempt_unstable": redrawn, "exhausted_10_attempts": exhausted, "fraction_redrawn_or_exhausted": frac,
                               "limit": THRESH["s0b_redrawn_max"], "pass": bool(frac <= THRESH["s0b_redrawn_max"] and exhausted == 0)}
    # S0c
    n_edge = {k: int(sum(edge[k])) for k in (1, 3)}
    n_all = len(edge[1]) + len(edge[3])
    fr = {k: n_edge[k] / len(edge[k]) for k in (1, 3)}
    out["s0c"] = {"episodes_touching_edge_n1": n_edge[1], "episodes_touching_edge_n3": n_edge[3], "episodes": n_all, "fraction": (n_edge[1] + n_edge[3]) / n_all, "fraction_n1": fr[1], "fraction_n3": fr[3],
                  "limit": THRESH["s0c_edge_max"], "pass": bool((n_edge[1] + n_edge[3]) / n_all <= THRESH["s0c_edge_max"]), "pass_n1": bool(fr[1] <= THRESH["s0c_edge_max"]), "pass_n3": bool(fr[3] <= THRESH["s0c_edge_max"])}
    # S0e
    allm = metas[1] + metas[3]
    dmax = max(max(r["held_dist_max"]) for r in allm)
    dmin = min(min(r["held_dist_min"]) for r in allm)
    structural = all(bool(r["held_by_structure"]) for r in allm)
    e_ok = {k: bool(max(max(r["held_dist_max"]) for r in metas[k]) <= THRESH["s0e_dist_max"] or all(bool(r["held_by_structure"]) for r in metas[k])) for k in (1, 3)}
    out["s0e"] = {"max_distance": float(dmax), "min_distance": float(dmin), "limit": THRESH["s0e_dist_max"], "held_by_structure_episodes": int(sum(bool(r["held_by_structure"]) for r in allm)), "episodes": len(allm),
                  "pass": bool(dmax <= THRESH["s0e_dist_max"] or structural), "pass_n1": e_ok[1], "pass_n3": e_ok[3],
                  "note": ("the distance is below the limit" if dmax <= THRESH["s0e_dist_max"] else
                           ("held by structure: the held corner is a particle of infinite mass that cloth_env.step moves with the ball, so the distance is the constant offset (max - min of the distance per episode < 1e-4 in "
                            "every episode); counted as passed (design 9.1 S0e)" if structural else "not held by structure and above the limit"))}
    # S0d and S0f: the dataset of the evaluation, the encoder and the decoder
    r1, c1, a1, _ = real_and_recon(model, cfg, root, splits[1], dev, max_eps)
    r3, c3, a3, _ = real_and_recon(model, cfg, root, splits[3], dev, max_eps)
    def s0d_of(real, allpx):
        step_means = [float(np.nanmean(real[:, k])) for k in range(real.shape[1])]
        cells = real[np.isfinite(real)]
        frac = float((cells < THRESH["s0d_cell_min"]).mean())
        return {"step_means": step_means, "min_step_mean": min(step_means), "fraction_cells_below_min": frac, "cells": int(cells.size), "episodes": int(len(real)),
                "min_px_224_all_frames_value_only": float(min(float(np.min(x)) for x in allpx)),
                "pass": bool(min(step_means) >= THRESH["s0d_step_mean_min"] and frac <= THRESH["s0d_cell_fraction_max"])}
    K0 = min(r1.shape[1], r3.shape[1])
    d1, d3, dp = s0d_of(r1, a1), s0d_of(r3, a3), s0d_of(np.concatenate([r1[:, :K0], r3[:, :K0]]), a1 + a3)
    out["s0d"] = {"n1": d1, "n3": d3, "pooled": dp, "limit_step_mean": THRESH["s0d_step_mean_min"], "limit_cell_min": THRESH["s0d_cell_min"], "limit_cell_fraction": THRESH["s0d_cell_fraction_max"],
                  "pass": dp["pass"], "pass_n1": d1["pass"], "pass_n3": d3["pass"]}
    K = min(r1.shape[1], r3.shape[1])
    out["s0f"] = {"basis": "pilot n1 and n3 pooled", **s0f_result(np.concatenate([r1[:, :K], r3[:, :K]]), np.concatenate([c1[:, :K], c3[:, :K]])),
                  "limit_sum": THRESH["s0f_sum"], "limit_step": THRESH["s0f_step"], "n1": s0f_result(r1, c1), "n3": s0f_result(r3, c3)}
    f1, f3 = out["s0f"]["n1"]["pass"], out["s0f"]["n3"]["pass"]
    out["pass_flags"] = {"s0a": out["s0a"]["pass"], "s0b_n1": out["s0b"]["n1"]["pass"], "s0b_n3": out["s0b"]["n3"]["pass"], "s0c": out["s0c"]["pass"], "s0c_n1": out["s0c"]["pass_n1"], "s0c_n3": out["s0c"]["pass_n3"],
                         "s0d": out["s0d"]["pass"], "s0d_n1": out["s0d"]["pass_n1"], "s0d_n3": out["s0d"]["pass_n3"], "s0e": out["s0e"]["pass"], "s0e_n1": out["s0e"]["pass_n1"], "s0e_n3": out["s0e"]["pass_n3"],
                         "s0f": out["s0f"]["pass"], "s0f_n1": f1, "s0f_n3": f3}
    pf = out["pass_flags"]
    out["rule"] = rule
    if rule == "pooled":
        need1 = ["s0a", "s0b_n1", "s0c", "s0d", "s0e", "s0f"]
        need3 = ["s0b_n3"]
    else:
        need1 = ["s0a", "s0b_n1", "s0c_n1", "s0d_n1", "s0e_n1", "s0f_n1"]
        need3 = ["s0b_n3", "s0c_n3", "s0d_n3", "s0e_n3", "s0f_n3"]
    out["candidate_passes"] = bool(all(pf[k] for k in need1))
    out["n3_usable"] = bool(out["candidate_passes"] and all(pf[k] for k in need3))
    out["failed"] = [k for k in need1 if not pf[k]]
    out["failed_n3_only"] = [k for k in need3 if not pf[k]] if out["candidate_passes"] else []
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default=os.environ.get("DATASET_DIR", os.environ["DINO_WORK"] + "/data") + "/cloth_sim_ladder")
    ap.add_argument("--names", default="a020,a015,a012,a010,a300,a350,a420,a500")
    ap.add_argument("--scales", default="")
    ap.add_argument("--earlier", default="")
    ap.add_argument("--pilot_n", type=int, default=20)
    ap.add_argument("--max_eps", type=int, default=0)
    ap.add_argument("--rule", choices=("per_k", "pooled"), default="per_k")
    ap.add_argument("--checkpoint", default="train_cloth_sim_h1f5:15")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--existing", default="", help="<data root>:<split> of an existing split: only S0f on its first --max_eps episodes (the small check)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    setup_imports()
    t0 = time.time()
    name, epoch = args.checkpoint.split(":")
    dev = args.device
    model, cfg, ckpt_path = load_enc_dec(name, int(epoch), dev)
    env = {"torch": torch.__version__, "device": dev, "gpu_name": torch.cuda.get_device_name(0) if dev.startswith("cuda") else "cpu", "python": sys.version.split()[0]}
    doc = {"made_by": "stage0_check.py", "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "script": os.path.basename(__file__), "script_sha256": sha256(__file__), "environment": env,
           "checkpoint": {"name": name, "epoch": int(epoch), "path": ckpt_path, "sha256": sha256(ckpt_path), "used": "encoder, decoder, proprio_encoder, action_encoder; the predictor is dropped after loading and never called"},
           "thresholds": THRESH, "steps": STEPS, "rule": args.rule}
    if args.existing:
        eroot, split = args.existing.split(":")
        real, rec, allpx, names = real_and_recon(model, cfg, eroot, split, dev, args.max_eps)
        doc.update({"mode": "existing split, S0f only", "root": eroot, "split": split, "episodes": len(names), "episode_names": names, "s0f": s0f_result(real, rec)})
    else:
        scales = json.load(open(args.scales))["names"] if args.scales else None
        earlier = None
        if args.earlier:
            earlier = json.load(open(args.earlier))
            earlier["_file"] = args.earlier
        doc.update({"root": args.root, "pilot_n": args.pilot_n, "scales_file": args.scales or None, "scales_file_sha256": sha256(args.scales) if args.scales else None, "earlier_round": args.earlier or None,
                    "candidates": {}})
        for nm in [x for x in args.names.split(",") if x]:
            t1 = time.time()
            doc["candidates"][nm] = candidate(args.root, nm, model, cfg, dev, args.pilot_n, scales, earlier, args.max_eps, args.rule)
            c = doc["candidates"][nm]
            print(f"{nm}: " + ", ".join(f"{k} {'ok' if v else 'FAIL'}" for k, v in c.get("pass_flags", {}).items()) + f" | rule {args.rule} candidate_passes {c.get('candidate_passes')} n3_usable {c.get('n3_usable')} ({time.time() - t1:.0f} s)", flush=True)
    doc["seconds"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp = args.out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(doc, f, indent=1)
    os.replace(tmp, args.out)
    print("wrote", args.out)
    if args.existing:
        s = doc["s0f"]
        print(f"S0f on {doc['split']} ({doc['episodes']} episodes): sum ratio {s['sum_ratio']:.4f}, steps {s['min_step_ratio']:.3f}-{s['max_step_ratio']:.3f}, pass {s['pass']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
