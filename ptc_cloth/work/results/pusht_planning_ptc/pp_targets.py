"""PushT planning: the goal files of cells A, B, C (design 5.2, 15.4 b; Coder 2026-12-06). dino_wm env, CPU (the PushT env).

Episodes: (start, goal) pairs on the 21 validation trajectories. For a cell with goal distance d and n episodes:
  eligible trajectories: start indices 15 .. len - 1 - d exist (a trajectory too short for the cell is left out of it, design 5.2)
  counts: n // m per eligible trajectory, the remainder n % m to trajectories drawn without replacement (m = eligible count)
  starts: per trajectory, drawn without replacement from 15 .. len - 1 - d
  order: a permutation of all the cell's episodes. All draws from one numpy default_rng(99) per cell, in this order.
Pairs as repro/eval/pusht_segment_targets.py (and plan.py goal_source dset): start from the dataset state at the start index, replay the trajectory's next d actions
  in the env with the episode's seed 99 j + 1 (j = the episode index, = plan.py's eval seed); obs_0 / state_0 the first, obs_g / state_g the last.
History before the start (design 5.1, 15.4 b): the validation states at start - 15, - 10, - 5 put into the env (env.prepare with the episode's seed) and rendered;
  the proprio of those frames is the dataset's (agent x, y, vx, vy = state dims 0, 1, 5, 6, raw); the dataset's normalized actions of start - 15 .. start - 1.
  V-hist (b): the start state rendered the same way must equal obs_0 (largest pixel difference recorded).
File (plan.py's goal_source=file keys, so plan.py reads it unchanged): obs_0, obs_g {visual (n, 1, 224, 224, 3) uint8, proprio (n, 1, 4)}, state_0, state_g (n, 7),
  gt_actions None, goal_H (the planner horizon in model steps: d / 5); extra keys: cell, d, demo_idx, demo_offset, eval_seed, hist_obs {visual (n, 3, ...),
  proprio (n, 3, 4)} (start - 15, - 10, - 5), hist_state (n, 3, 7), hist_actions (n, 15, 2) normalized, v_hist_render_max_abs.
usage (cwd anywhere): CUDA_VISIBLE_DEVICES= python results/pusht_planning_ptc/pp_targets.py --cell A [--out runs/pusht_planning_ptc/targets/targets_A.pkl]
  writes the pickle and <out>.json (the list, counts, sha256). Never overwritten.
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

CELLS = {"A": (25, 50), "B": (50, 30), "C": (75, 20)}
SEED, HIST0 = 99, 15
HIST_OFF = (15, 10, 5)


def draw(seq_len, d, n, seed=SEED):
    """-> [(traj, start)] in the cell's order and the eligible trajectories"""
    rng = np.random.default_rng(seed)
    elig = [i for i, L in enumerate(seq_len) if int(L) - 1 - d >= HIST0]
    m = len(elig)
    cnt = {i: n // m for i in elig}
    for i in rng.choice(elig, n % m, replace=False):
        cnt[int(i)] += 1
    eps = []
    for i in elig:
        if cnt[i]:
            starts = rng.choice(np.arange(HIST0, int(seq_len[i]) - d), cnt[i], replace=False)
            eps += [(int(i), int(s)) for s in starts]
    order = rng.permutation(len(eps))
    return [eps[k] for k in order], elig


def make(cell, n=None):
    import gym
    import env  # noqa: F401  (registers pusht)
    d, n0 = CELLS[cell]
    n = n or n0
    tr = P.Traj("valid")
    eps, elig = draw(tr.seq_len, d, n0)
    eps = eps[:n]
    e = gym.make("pusht", with_velocity=True, with_target=True).unwrapped
    amean, astd = tr.action_mean, tr.action_std
    rec = {k: [] for k in ("obs_0", "obs_g", "state_0", "state_g", "hist_v", "hist_p", "hist_s", "hist_a", "v_hist")}
    for j, (i, s) in enumerate(eps):
        seed = SEED * j + 1
        s0 = tr.states[i, s].astype(np.float64)
        act = tr.actions[i, s: s + d] * astd + amean
        obses, states = e.rollout(seed, s0, act)
        rec["obs_0"].append({k: v[:1] for k, v in obses.items()})
        rec["obs_g"].append({k: v[-1:] for k, v in obses.items()})
        rec["state_0"].append(s0)
        rec["state_g"].append(states[-1])
        hv, hp, hs = [], [], []
        for off in HIST_OFF:
            st = tr.states[i, s - off].astype(np.float64)
            o, _ = e.prepare(seed, st)
            hv.append(o["visual"])
            hp.append(st[[0, 1, 5, 6]].astype(np.float32))
            hs.append(st.astype(np.float32))
        o0, _ = e.prepare(seed, s0)
        rec["v_hist"].append(float(np.abs(o0["visual"].astype(np.int16) - obses["visual"][0].astype(np.int16)).max()))
        rec["hist_v"].append(np.stack(hv))
        rec["hist_p"].append(np.stack(hp))
        rec["hist_s"].append(np.stack(hs))
        rec["hist_a"].append(tr.actions[i, s - HIST0: s].astype(np.float32))
    stack = lambda L: {k: np.stack([o[k] for o in L]) for k in L[0]}
    tg = {"obs_0": stack(rec["obs_0"]), "obs_g": stack(rec["obs_g"]), "state_0": np.stack(rec["state_0"]).astype(np.float32),
          "state_g": np.stack(rec["state_g"]).astype(np.float32), "gt_actions": None, "goal_H": d // P.FS,
          "cell": cell, "d": d, "demo_idx": [i for i, _ in eps], "demo_offset": [s for _, s in eps], "eval_seed": [SEED * j + 1 for j in range(len(eps))],
          "hist_obs": {"visual": np.stack(rec["hist_v"]), "proprio": np.stack(rec["hist_p"])}, "hist_state": np.stack(rec["hist_s"]),
          "hist_actions": np.stack(rec["hist_a"]), "hist_offsets": list(HIST_OFF), "v_hist_render_max_abs": rec["v_hist"]}
    return tg, elig


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    ap.add_argument("--cell", required=True, choices=sorted(CELLS))
    ap.add_argument("--out", default=None)
    ap.add_argument("--n", type=int, default=0, help="tests: the first n episodes of the cell's list")
    a = ap.parse_args(argv)
    out = Path(a.out or P.RUNS / "targets" / f"targets_{a.cell}.pkl")
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    tg, elig = make(a.cell, a.n or None)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(str(out) + ".tmp", "wb") as f:
        pickle.dump(tg, f)
    Path(str(out) + ".tmp").replace(out)
    per = {}
    for i in tg["demo_idx"]:
        per[i] = per.get(i, 0) + 1
    P.write_json(str(out) + ".json", {"cell": a.cell, "d": tg["d"], "goal_H": tg["goal_H"], "n": len(tg["demo_idx"]), "eligible_trajectories": elig,
                                      "per_trajectory": {str(k): v for k, v in sorted(per.items())}, "episodes": list(zip(tg["demo_idx"], tg["demo_offset"])),
                                      "eval_seed": tg["eval_seed"], "v_hist_render_max_abs": max(tg["v_hist_render_max_abs"]), "sha256": P.sha256(out),
                                      "seed": SEED, "code_sha256": P.sha256(__file__)})
    print(f"wrote {out}: {len(tg['demo_idx'])} episodes on {len(per)} trajectories, V-hist render max abs {max(tg['v_hist_render_max_abs'])}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
