"""contact_reach.py: does the board reach the sand pile? Actions only (no particles, no model value; CPU). Coder0 2026-12-09, for Lab's contact count (first look; the contact definition is Designer's).
For three board-path laws: the ACWM original Push Sand ind_train (poses from the 64 x 7 metadata actions), our sand_acwm law (gen_acwm.board_path) and the sand_sim law (gen_sand.board_path):
per episode the smallest distance over the 64 frames between the board plate (the 1.412 x 0.05 footprint, 31 points along its long axis) and the pile's footprint (an axis-aligned square of half side
hs about the table centre: 0.95 for the 1.0x ACWM pile whose settled area is 3.35 = 1.83 squared; 1.05 for sand_sim's 28-particle side). Output: shares of episodes whose board comes within
0 (inside the footprint), 0.075 (one particle radius), 0.2, 0.5 of the pile; the median of that distance; the share of frames within 0.075; the start radius, the start heading error (angle between the
board's face direction and the direction to the pile centre) and the first straight push's direction error. The ACWM pile's centre and size are also read from frame 0 of the first --n_frames episodes (the sand mask
back-projected onto the table plane).
usage: python contact_reach.py [--n_ours 2000] [--n_frames0 100] [--out out/contact_reach.json]"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import gen_acwm as B  # noqa: E402
import gen_sand as GS  # noqa: E402

PLATE_HALF = 0.706
S = np.linspace(-PLATE_HALF, PLATE_HALF, 31)
ORIG = Path("$DATA/data/acwm_phys/particle/push_sand")


def plate_dist(poses, hs):
    """(frames,) distance of the plate to the square |x|, |z| <= hs; poses (frames, 3) x, z, yaw (the plate's long axis (cos yaw, -sin yaw) in (x, z))"""
    x, z, yaw = poses[:, 0:1], poses[:, 1:2], poses[:, 2:3]
    px = x + np.cos(yaw) * S[None]
    pz = z - np.sin(yaw) * S[None]
    return np.hypot(np.maximum(np.abs(px) - hs, 0), np.maximum(np.abs(pz) - hs, 0)).min(1)


def first_push(poses):
    """direction (angle in the x-z plane) of the first straight move of the board centre (frames where the centre moves > 1e-4), and the frame it starts"""
    d = np.diff(poses[:, :2], axis=0)
    sp = np.linalg.norm(d, axis=1)
    mv = np.nonzero(sp > 1e-4)[0]
    if len(mv) == 0:
        return None
    i = mv[0]
    return float(np.arctan2(d[i, 1], d[i, 0])), int(i)


def stats(P, hs):
    mins, fr, r0, herr, perr = [], [], [], [], []
    for p in P:
        d = plate_dist(p, hs)
        mins.append(d.min())
        fr.append(float((d <= 0.075).mean()))
        r0.append(float(np.linalg.norm(p[0, :2])))
        face = np.arctan2(np.cos(p[0, 2]), np.sin(p[0, 2]))             # the face normal (sin yaw, cos yaw) as an angle in (x, z)
        to_pile = np.arctan2(-p[0, 1], -p[0, 0])
        herr.append(abs(float(B.wrap(face - to_pile))))
        fp = first_push(p)
        if fp is not None:
            perr.append(abs(float(B.wrap(fp[0] - np.arctan2(-p[fp[1], 1], -p[fp[1], 0])))))
    m = np.array(mins)
    q = lambda a: [round(float(v), 3) for v in np.quantile(a, [0.1, 0.5, 0.9])]
    return {"episodes": len(P), "pile_half_side": hs, "share_min_dist_le": {str(t): round(float((m <= t).mean()), 3) for t in (0.0, 0.075, 0.2, 0.5)}, "min_dist_median": round(float(np.median(m)), 3),
            "share_of_frames_within_0.075_mean": round(float(np.mean(fr)), 3), "start_radius_q10_50_90": q(r0), "start_face_error_deg_q10_50_90": [round(float(np.degrees(v)), 1) for v in np.quantile(herr, [.1, .5, .9])],
            "first_push_error_deg_q10_50_90": [round(float(np.degrees(v)), 1) for v in np.quantile(perr, [.1, .5, .9])] if perr else None}


def pile_from_frames(n):
    import decord
    import torch
    m = torch.load(ORIG / "ind_train" / "metadata.pt", map_location="cpu", weights_only=False)
    r, u, fw = B.cam_axes()
    out = []
    for e in range(min(n, len(m))):
        f = decord.VideoReader(str(ORIG / "ind_train" / m[e]["video_path"]), num_threads=1)[0].asnumpy()
        ys, xs = np.nonzero(B.sand_mask(f))
        if len(xs) < 50:
            continue
        x, y = xs.astype(float), ys.astype(float)
        d = fw[None] + ((x - B.W / 2) / B.FOCAL)[:, None] * r + (-(y - B.H / 2) / B.FOCAL)[:, None] * u
        pt = B.CAM_POS + ((B.TABLE_TOP - B.CAM_POS[1]) / d[:, 1])[:, None] * d
        out.append({"cx": float(np.median(pt[:, 0])), "cz": float(np.median(pt[:, 2])), "hx": float(np.quantile(np.abs(pt[:, 0] - np.median(pt[:, 0])), .9)),
                    "hz": float(np.quantile(np.abs(pt[:, 2] - np.median(pt[:, 2])), .9)), "area": B.plane_area(B.sand_mask(f))})
    a = lambda k: np.array([o[k] for o in out])
    return {"episodes": len(out), "centre_x_median": float(np.median(a("cx"))), "centre_z_median": float(np.median(a("cz"))), "centre_offset_q10_50_90": [round(float(v), 3) for v in np.quantile(np.hypot(a("cx"), a("cz")), [.1, .5, .9])],
            "half_extent_q90_x_z_median": [round(float(np.median(a("hx"))), 3), round(float(np.median(a("hz"))), 3)], "area_median": round(float(np.median(a("area"))), 3)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_ours", type=int, default=2000)
    ap.add_argument("--n_frames0", type=int, default=100)
    ap.add_argument("--out", default=str(HERE / "out" / "contact_reach.json"))
    a = ap.parse_args(argv)
    import torch
    m = torch.load(ORIG / "ind_train" / "metadata.pt", map_location="cpu", weights_only=False)
    P_orig = np.array([B.poses_from_original(e["actions"]) for e in m])
    P_ours = np.array([B.board_path(np.random.default_rng(i)) for i in range(a.n_ours)])
    P_sim = np.array([GS.board_path(np.random.default_rng(i), 65)[:64] for i in range(a.n_ours)])
    res = {"acwm_original_ind_train": stats(P_orig, 0.95), "ours_sand_acwm_law": stats(P_ours, 0.95), "sand_sim_law": stats(P_sim, 1.05),
           "acwm_pile_from_frame0": pile_from_frames(a.n_frames0)}
    res["note"] = "actions only: the board's footprint against a square pile of the stated half side about the table centre; not a contact count (that needs the particles / the sand mask)"
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
