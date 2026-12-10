"""contact_count.py: does the plate touch the sand? One counter for the ACWM original Push Sand, our sand_acwm and sand_sim (Granular) frames (design 20261209_sand_acwm_match 31 (30.1 with
delta 0.1 and an area rule), multi-amount 41; Coder0 2026-12-09; CPU, no model value).
Contact frame: with the plate's pose of that frame (the action's x, z, yaw), the sand pixels (the frame's sand mask, each pixel centre back-projected onto the table's top plane y = table_y, the scene's
camera) that lie within DELTA = 0.1 of the plate's front face (a segment of the plate's full width, 0.5 x thickness in front of the plate's centre along the face normal (sin yaw, cos yaw)) have a summed
world area (each pixel's footprint on the plane) of at least A_MIN = 0.02. Contact episode: at least EP_MIN = 3 contact frames. E_c = the share of contact episodes (also E_c1: at least 1 contact frame,
described); F_c = the mean over episodes of (contact frames / frames).
Kept per frame, so that another (delta, A_min) can be read: area_005 and area_01 (the summed area within 0.05 and 0.1) and px_01 (the pixel count within 0.1). `summary_for(rows, delta, a_min)` reads them.
Limits: the sand's height shifts the back-projected point away from the camera (pitch -52 deg in the ACWM scene, a pile up to 0.4 high: up to about 0.3); the plate hides sand behind it.
Scenes: "acwm" (survey 3.1 camera, 512 x 304, table top 0.5, plate half width 0.706 and thickness 0.05, the sky-blue sand mask) for the original and for sand_acwm; "sand_sim" (gen_sand.py's camera
(4.5, 5.5, 4.5), yaw 45, pitch -40, 512 x 512, fov 45, the floor y = 0, plate half width 0.4 and thickness 0.1, its HSV sand mask).
usage: python contact_count.py original --split ind_train --n 200 --out out/contact_original_ind_train.json   (ACWM files, decord)
       python contact_count.py episodes --scene acwm --root <data> --splits a100_test,... --out file.json       (our mp4 + .meta poses; --scene sand_sim for sand_sim; --max N per split)"""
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

DELTA, A_MIN, EP_MIN = 0.1, 0.02, 3
DELTAS = (0.05, 0.1)
ORIG = Path("$DATA/data/acwm_phys/particle/push_sand")


def _axes(yaw, pitch):
    fwd = np.array([-np.sin(yaw) * np.cos(pitch), np.sin(pitch), -np.cos(yaw) * np.cos(pitch)])
    right = np.array([np.cos(yaw), 0.0, -np.sin(yaw)])
    return right, np.cross(right, fwd), fwd


SCENES = {
    "acwm": dict(W=B.W, H=B.H, focal=B.FOCAL, cam=B.CAM_POS, axes=_axes(B.CAM_YAW, B.CAM_PITCH), table_y=B.TABLE_TOP, half=float(B.BOARD_HALF[0]), thick=2 * float(B.BOARD_HALF[2]), mask=B.sand_mask),
    "sand_sim": dict(W=GS.IMG, H=GS.IMG, focal=(GS.IMG / 2) / np.tan(np.deg2rad(22.5)), cam=GS.CAM_POS, axes=_axes(float(GS.CAM_ANGLE[0]), float(GS.CAM_ANGLE[1])), table_y=0.0,
                  half=float(GS.HALF[0]), thick=2 * float(GS.HALF[2]), mask=GS.sand_mask),
}


def plane_points(mask, sc):
    """(n, 2) x, z of the mask's pixel centres back-projected onto the plane y = table_y, and (n,) the footprint area of each pixel on the plane"""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return np.zeros((0, 2)), np.zeros(0)
    r, u, fw = sc["axes"]

    def on(x, y):
        d = fw[None] + ((x - sc["W"] / 2) / sc["focal"])[:, None] * r + (-(y - sc["H"] / 2) / sc["focal"])[:, None] * u
        return sc["cam"] + ((sc["table_y"] - sc["cam"][1]) / d[:, 1])[:, None] * d
    x, y = xs.astype(float) + 0.5, ys.astype(float) + 0.5
    c = on(x, y)
    area = np.linalg.norm(np.cross(on(x + .5, y) - on(x - .5, y), on(x, y + .5) - on(x, y - .5)), axis=1)
    return c[:, [0, 2]], area


def face_distance(q, pose, sc):
    """distance of the points q (n, 2) to the plate's front face at pose (x, z, yaw): a segment of the plate's width, 0.5 x thickness in front of the plate's centre"""
    x, z, yaw = pose
    n = np.array([np.sin(yaw), np.cos(yaw)])
    a = np.array([np.cos(yaw), -np.sin(yaw)])
    c = np.array([x, z]) + n * (sc["thick"] / 2)
    t = np.clip((q - c) @ a, -sc["half"], sc["half"])
    return np.linalg.norm(q - (c + t[:, None] * a[None]), axis=1)


def near_sand(frames, poses, scene="acwm"):
    """per frame the sand near the plate's front face: summed pixel area within 0.05 and within 0.1, and the pixel count within 0.1; frames (T, H, W, 3) uint8, poses (T, 3)"""
    sc = SCENES[scene]
    a05, a1, p1 = [], [], []
    for f, p in zip(frames, poses):
        q, ar = plane_points(sc["mask"](f), sc)
        if len(q) == 0:
            a05.append(0.0), a1.append(0.0), p1.append(0)
            continue
        d = face_distance(q, p, sc)
        a05.append(float(ar[d <= 0.05].sum())), a1.append(float(ar[d <= 0.1].sum())), p1.append(int((d <= 0.1).sum()))
    return {"area_005": a05, "area_01": a1, "px_01": p1}


def episode_stats(near, delta=DELTA, a_min=A_MIN, window=None):
    """window = (first frame, last frame) inclusive in raw frames, or None for every frame (W1 of the multi-amount design: model steps 4-12 = raw frames 20-60 at frameskip 5)"""
    area = np.asarray(near["area_005" if delta <= 0.05 else "area_01"])
    if window is not None:
        area = area[window[0]: window[1] + 1]
    cf = int((area >= a_min).sum())
    return {"contact_frames": cf, "frames": int(len(area)), "contact_share": cf / len(area) if len(area) else 0.0, "contact_episode": bool(cf >= EP_MIN), "contact_episode_ge1": bool(cf >= 1)}


def summary(per_episode):
    """E_c, E_c1 (at least one contact frame, described) and F_c of a list of episode_stats dicts, with the binomial standard error of E_c and the standard error of the mean of F_c"""
    per_episode = [d for d in per_episode if d["frames"] > 0]               # an episode shorter than the window has no frame in it
    if not per_episode:
        return None
    e = np.array([d["contact_episode"] for d in per_episode], float)
    e1 = np.array([d["contact_episode_ge1"] for d in per_episode], float)
    f = np.array([d["contact_share"] for d in per_episode], float)
    n = len(e)
    return {"episodes": n, "E_c": float(e.mean()), "E_c_se": float(np.sqrt(e.mean() * (1 - e.mean()) / n)), "E_c1": float(e1.mean()), "F_c": float(f.mean()),
            "F_c_se": float(f.std(ddof=1) / np.sqrt(n)) if n > 1 else None}


def summary_for(rows, delta=DELTA, a_min=A_MIN, window=None):
    return summary([{**r, **episode_stats(r["near"], delta, a_min, window)} for r in rows])


W1 = (20, 60)


def sensitivity(rows):
    return {f"delta_{d}_amin_{a}": summary_for(rows, d, a) for d in DELTAS for a in (0.0, 0.005, 0.02, 0.1)}


def read_frames(path):
    import decord
    v = decord.VideoReader(str(path), num_threads=1)
    return v.get_batch(list(range(len(v)))).asnumpy()


def cmd_original(a):
    import torch
    m = torch.load(ORIG / a.split / "metadata.pt", map_location="cpu", weights_only=False)
    idx = list(range(min(a.n, len(m)))) if not a.indices else [int(i) for i in a.indices.split(",")]
    rows = []
    for e in idx:
        poses = B.poses_from_original(m[e]["actions"])
        near = near_sand(read_frames(ORIG / a.split / m[e]["video_path"]), poses, "acwm")
        rows.append({"episode": e, "near": near, **episode_stats(near)})
    res = {"what": "ACWM original Push Sand", "split": a.split, "scene": "acwm", "delta": DELTA, "a_min": A_MIN, "episode_min_frames": EP_MIN, "summary": summary(rows),
           "summary_w1": summary_for(rows, window=W1), "w1_frames": list(W1), "sensitivity": sensitivity(rows), "episodes": rows}
    json.dump(res, open(a.out, "w"))
    print(json.dumps({k: res[k] for k in ("split", "summary", "summary_w1", "sensitivity")}, indent=1))
    return 0


def cmd_episodes(a):
    """our (or sand_sim's) generated episodes: <root>/<split>/episode_%05d.mp4 and .meta/episode_%05d.json (poses (T, 3), particles_on_board / touch_counts if present)"""
    import glob
    res = {"what": f"generated episodes ({a.scene})", "scene": a.scene, "root": str(a.root), "delta": DELTA, "a_min": A_MIN, "episode_min_frames": EP_MIN, "w1_frames": list(W1), "splits": {}}
    for sp in a.splits.split(","):
        files = sorted(glob.glob(str(Path(a.root) / sp / ".meta" / "episode_*.json")))[: a.max or None]
        rows = []
        for f in files:
            meta = json.load(open(f))
            poses = np.array(meta["poses"])
            fr = read_frames(Path(a.root) / sp / meta["video_path"])
            T = min(len(fr), len(poses))
            near = near_sand(fr[:T], poses[:T], a.scene)
            row = {"episode": meta["video_path"], "near": near, **episode_stats(near)}
            key = "particles_on_board" if "particles_on_board" in meta else "touch_counts" if "touch_counts" in meta else None
            if key:
                pc = np.array(meta[key])[:T]
                cf = np.asarray(near["area_01"]) >= A_MIN
                row["particle_rule"] = {"key": key, **{f"frames_ge_{k}": int((pc >= k).sum()) for k in (1, 10)}, "episode_ge_10": bool((pc >= 10).sum() >= EP_MIN),
                                        "agree_with_pixel_rule_ge10": float(((pc >= 10) == cf).mean()), "agree_with_pixel_rule_ge1": float(((pc >= 1) == cf).mean())}
            rows.append(row)
        res["splits"][sp] = {"summary": summary(rows) if rows else None, "summary_w1": summary_for(rows, window=W1) if rows else None,
                             "particle_rule_E_c_ge10": float(np.mean([r["particle_rule"]["episode_ge_10"] for r in rows if "particle_rule" in r])) if any("particle_rule" in r for r in rows) else None,
                             "frame_agreement_pixel_vs_particle_ge10": float(np.mean([r["particle_rule"]["agree_with_pixel_rule_ge10"] for r in rows if "particle_rule" in r])) if any("particle_rule" in r for r in rows) else None,
                             "frame_agreement_pixel_vs_particle_ge1": float(np.mean([r["particle_rule"]["agree_with_pixel_rule_ge1"] for r in rows if "particle_rule" in r])) if any("particle_rule" in r for r in rows) else None,
                             "sensitivity": sensitivity(rows) if rows else None, "episodes": rows}
        print(sp, json.dumps(res["splits"][sp]["summary"]), flush=True)
    json.dump(res, open(a.out, "w"))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("original")
    o.add_argument("--split", default="ind_train")
    o.add_argument("--n", type=int, default=200)
    o.add_argument("--indices", default="")
    o.add_argument("--out", required=True)
    e = sub.add_parser("episodes")
    e.add_argument("--scene", choices=tuple(SCENES), default="acwm")
    e.add_argument("--root", required=True)
    e.add_argument("--splits", required=True)
    e.add_argument("--max", type=int, default=0)
    e.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return cmd_original(a) if a.cmd == "original" else cmd_episodes(a)


if __name__ == "__main__":
    sys.exit(main())
