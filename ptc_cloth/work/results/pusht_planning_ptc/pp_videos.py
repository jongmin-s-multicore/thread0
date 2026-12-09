"""PushT planning videos: Goal | DINO-WM (D-eq) plan | PT-C plan (design 9; Coder 2026-12-06). dino_wm env, CPU (the PushT env). Pictures only; no verdict uses them.

Panels, 224 px each, butted, small labels (label_box and write_mp4 of results/lehami_phyworld/videos/make_videos.py, imported unchanged):
  Goal      the goal frame of the episode (obs_g of the goal file), held still
  DINO-WM   the env frames of D-eq's executed actions (pp_plan.py plan.npz "actions", normalized model-step actions) replayed in the env from the start state with
            the episode's seed (99 k + 1), every env step; an episode that succeeded stops at its success step (action_len x 5) and holds that frame
  PT-C      the same with PT-C's actions
  These are the real env frames (no prediction is drawn). The label gives success or failure; the shorter panel holds its last frame.
Episodes (design 9): the first 12 of cell A, the first 12 of cell B, the first 8 of cell C when it was run (the goal files' order, fixed before the evaluation).
Checks (videos.json): the replayed end state equals plan.npz end_state (largest |difference|), the Goal panel equals obs_g.
Format: 12 fps (plan.py's video rate), the last frame held 1 s, half_speed/ (each frame twice), grid.mp4 (the cell's videos stacked), and a PNG of every episode's
  last frame (lossless, read back equal, sha256).
usage: CUDA_VISIBLE_DEVICES= python results/pusht_planning_ptc/pp_videos.py --out results/pusht_planning_ptc/videos [--plan runs/pusht_planning_ptc/plan]
Outputs (never overwritten: an existing videos.json stops the run).
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pp_common as P  # noqa: E402

sys.path.insert(0, str(P.ROOT / "results" / "lehami_phyworld" / "videos"))
import make_videos as MV  # noqa: E402

FIRST = {"A": 12, "B": 12, "C": 8}
ROWS = (("deq", "DINO-WM (D-eq)"), ("ptc", "PT-C"))


def replay(e, state_0, seed, actions, action_len):
    """env frames (t, 224, 224, 3) and the end state of normalized model-step actions (T, 10), stopped at action_len x 5"""
    from datasets.pusht_dset import ACTION_MEAN, ACTION_STD
    raw = actions.reshape(-1, P.FS, 2).reshape(-1, 2) * ACTION_STD.numpy() + ACTION_MEAN.numpy()
    if np.isfinite(action_len):
        raw = raw[: int(action_len) * P.FS]
    obses, states = e.rollout(seed, state_0, raw)
    return obses["visual"], states[-1]


def save_png(img, path):
    import cv2
    import hashlib
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 3])
    back = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    return bool(np.array_equal(back, img)), hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    ap.add_argument("--out", required=True)
    ap.add_argument("--plan", default=str(P.RUNS / "plan"))
    ap.add_argument("--first", default=None, help="tests: json {cell: count}")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if (out / "videos.json").exists():
        raise SystemExit(f"{out}/videos.json exists: never overwritten")
    import gym
    import env  # noqa: F401
    MV.FPS, MV.HOLD = 12, 12
    first = json.loads(a.first) if a.first else FIRST
    e = gym.make("pusht", with_velocity=True, with_target=True).unwrapped
    (out / "half_speed").mkdir(parents=True, exist_ok=True)
    vids, pngs = [], {}
    for cell, k_first in first.items():
        dirs = {r: Path(a.plan) / f"{cell}_{r}" for r, _ in ROWS}
        if not all((d / "plan.json").exists() for d in dirs.values()):
            continue
        plans = {r: np.load(d / "plan.npz") for r, d in dirs.items()}
        pj = {r: json.load(open(d / "plan.json")) for r, d in dirs.items()}
        tg = pickle.load(open(pj["deq"]["targets"], "rb"))
        assert pj["deq"]["targets_sha256"] == pj["ptc"]["targets_sha256"]
        grid = []
        for k in range(min(k_first, len(tg["state_0"]))):
            goal = tg["obs_g"]["visual"][k, 0]
            frames, rec = {}, {"cell": cell, "episode": k, "trajectory": int(tg["demo_idx"][k]), "start": int(tg["demo_offset"][k]), "d": int(tg["d"])}
            for r, name in ROWS:
                fr, end = replay(e, tg["state_0"][k], 99 * k + 1, plans[r]["actions"][k], plans[r]["action_len"][k])
                frames[r] = fr
                rec[r] = {"success": bool(plans[r]["success"][k]), "frames": int(len(fr)),
                          "end_state_max_abs_vs_plan": float(np.abs(end - plans[r]["end_state"][k]).max())}
            T = max(len(f) for f in frames.values())
            rows = []
            for t in range(T):
                parts = [MV.label_box(goal, ["Goal", f"cell {cell}, {tg['d']} steps"])]
                for r, name in ROWS:
                    f = frames[r][min(t, len(frames[r]) - 1)]
                    parts.append(MV.label_box(f, [name, "success" if rec[r]["success"] else "failure"]))
                rows.append(np.concatenate(parts, 1))
            stem = f"{cell}_ep{k:02d}"
            MV.write_mp4(rows, str(out / f"{stem}.mp4"))
            MV.write_mp4(rows, str(out / "half_speed" / f"{stem}.mp4"), repeat=2)
            eq, sh = save_png(rows[-1], out / "png" / f"{stem}_last.png")
            pngs[f"png/{stem}_last.png"] = {"sha256": sh, "equal": eq}
            rec["video"] = f"{stem}.mp4"
            vids.append(rec)
            grid.append(rows)
            print(f"[{cell} {k}] {stem}", flush=True)
        if grid:
            T = max(len(g) for g in grid)
            g_rows = [np.concatenate([g[min(t, len(g) - 1)] for g in grid], 0) for t in range(T)]
            MV.write_mp4(g_rows, str(out / f"grid_{cell}.mp4"))
            MV.write_mp4(g_rows, str(out / "half_speed" / f"grid_{cell}.mp4"), repeat=2)
    res = {"videos": vids, "panels": ["Goal"] + [n for _, n in ROWS], "fps": MV.FPS, "hold_frames": MV.HOLD, "pngs": pngs,
           "pngs_all_equal": bool(pngs) and all(v["equal"] for v in pngs.values()),
           "end_state_max_abs_vs_plan": max([v[r]["end_state_max_abs_vs_plan"] for v in vids for r, _ in ROWS], default=None),
           "code_sha256": {"pp_videos.py": P.sha256(__file__), "make_videos.py": P.sha256(MV.__file__)}}
    P.write_json(out / "videos.json", res)
    print(f"wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
