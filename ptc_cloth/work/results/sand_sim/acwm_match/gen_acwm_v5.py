#!/usr/bin/env python3
"""gen_acwm_v5.py: gen_acwm_v4.py (SHA256SUMS_gen_acwm_v4 b82cc0cc, sent for V, imported unchanged) plus design 20261209_sand_acwm_match 21 (Designer 2026-12-09; Coder0):
  - V-handoff: when the settling friction differs from the push friction the scene is made again with the settled positions put back (v4). The largest difference of any particle between the
    positions just before the scene was made again and just after the positions were put back is recorded per episode ("handoff_max_diff", None when no hand-over happens) and the smoke
    puts the largest per amount in checks.json "V-handoff" (every amount; threshold 0.1 r = 0.0075 at r 0.075; passed when every episode is within it, or when the config has no hand-over);
  - a250_dec: the amount 2.5 also gets a decoder split of 150 episodes (design 21), so the splits are the nine amounts' test and decoder splits.
Everything else is v4's / v3's / v2's / v1's.
usage: as gen_acwm_v4.py
"""
import json
import sys
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gen_acwm_v4 as V4  # noqa: E402

V3, V, B = V4.V3, V4.V, V4.B
B.S_COUNTS["a250_dec"] = 150
HANDOFF_FRACTION = 0.1


class Sim(V4.Sim):
    def reset(self, amount, seed, jitter_frac=B.JITTER_FRAC):
        self.handoff = None                                  # set by the first board() call of the episode, kept until the next reset
        return super().reset(amount, seed, jitter_frac)

    def board(self, pose, prev=None):
        had = self._switch is not None
        keep = np.asarray(self.pf.get_positions(), np.float32).reshape(-1, 4)[:, :3].copy() if had else None
        out = super().board(pose, prev)
        if had:
            new = np.asarray(self.pf.get_positions(), np.float32).reshape(-1, 4)[:, :3]
            self.handoff = float(np.abs(new - keep).max()) if new.shape == keep.shape else float("inf")
        return out


_prev_run_episode = B.run_episode


def run_episode(sim, amount, seed, **kw):
    frames, rec, ok, ms = _prev_run_episode(sim, amount, seed, **kw)
    rec["handoff_max_diff"] = getattr(sim, "handoff", None)
    return frames, rec, ok, ms


B.Sim, V4.Sim, V3.Sim, V.Sim, B.run_episode = Sim, Sim, Sim, Sim, run_episode


def smoke_cmd(a):
    rc = V4.smoke_cmd(a)
    f = Path(a.out) / "checks.json"
    res = json.load(open(f))
    cfg = B.load_cfg(a.config)
    limit = HANDOFF_FRACTION * cfg["radius"]
    sim = Sim(cfg)
    tm = B.table_mask()
    per, applicable = {}, cfg.get("friction_settle") is not None and float(cfg["friction_settle"]) != float(cfg.get("friction", 1.0))
    for name, amt in B.AMOUNTS:
        d = [B.run_episode(sim, amt, B.seed_of(f"{name}_test", i), poses=V3._FAR, tmask=tm)[1]["handoff_max_diff"] for i in range(a.n_far)]
        per[name] = None if not applicable else float(max(d))
    res["V-handoff"] = {"rule": "largest position difference of any particle between just before the scene is made again and just after the positions are put back <= 0.1 r (design 21)",
                        "applicable": bool(applicable), "limit": limit, "max_diff_per_amount": per, "passed": bool((not applicable) or all(v <= limit for v in per.values()))}
    res["code_sha256_v5"] = B.sha256(__file__)
    B.write_json(str(f), res)
    print(json.dumps({"V-handoff": res["V-handoff"]["passed"]}), flush=True)
    return rc


def main(argv=None):
    import argparse
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(allow_abbrev=False, add_help=False)
    ap.add_argument("out")
    ap.add_argument("--config", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--per", type=int, default=None)
    ap.add_argument("--n_far", type=int, default=4)
    ap.add_argument("--n_overlap", type=int, default=50)
    a, rest = ap.parse_known_args(argv)
    if a.smoke:
        return smoke_cmd(types.SimpleNamespace(out=a.out, config=a.config, per=(a.per or 20), n_far=a.n_far, n_overlap=a.n_overlap))
    return V4.main(argv)


if __name__ == "__main__":
    sys.exit(main())
