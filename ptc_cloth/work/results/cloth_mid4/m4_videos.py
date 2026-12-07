"""cloth mid4 videos: GT | DINO-WM mid4 | PT-C mid4 (design results/lab/design/20261206_cloth_mid4_ptc/design.md, e28e65c2, 8; Coder 2026-12-06). dino_wm env, cwd
thread0-clothsize with repro/env.sh sourced, CPU (CUDA_VISIBLE_DEVICES=). Pictures only; no verdict uses them.

results/video_tools/vt_cloth.py (make: rollout and one-step versions, the one-step change row, PNG of steps 4, 8, 12 with sha256, half_speed/, grid.mp4, 3 fps,
small labels, the shared decoder pair D_(n mod 2)) is imported unchanged, after m4_train.swap() so that the PT-C panel is standardized with the mid4 statistics and its
actions with the mid4 raw-action file (the run's config.json record is checked by vt_cloth's _BuiltPT).
Panels:
  DINO-WM mid4  epoch 15 of one seed (design 8): among the seeds the report uses (m4_values.json seeds_used), the one whose seed value of the rollout u at 2.48 is the
                middle one (sorted; with an even number the lower of the two middle ones). frames 0-3 its encode_obs of the real frames, 4-12 lcfs_dino_eval.rollout_c4
                (rollout) or cloth_size_eval.ahead one steps (onestep), the lines of lc6p_videos.DinoArm / onestep_videos.OneDino with this checkpoint.
                Checks: the rollout's mean token at steps 4-12 against dino_mid4.npz roll_mean (relative), the steps whose drawn px differ from px/roll_shared;
                one step: z1 (raw tokens, steps 4-12, summed) against dino_mid4.npz z1 (relative <= 1e-3) and px/one_shared.
  PT-C mid4     train_runs/cloth_mid4/PTC_s0 weights_step61170 (vt_cloth.PTRef with lc6p_models.build); checks against runs/cloth_mid4/eval/PTC_s0_e30.npz.
Episodes (design 8): rows 0 and 50 of the six out-of-range sets (nine/a040, nine/a026, ln1/a010, nine/a200, nine/a248, pr420/a420) and row 0 of nine/a060, nine/ind,
  nine/a160.
usage (cwd thread0-clothsize, env sourced): CUDA_VISIBLE_DEVICES= python -I $DINO_WORK/results/cloth_mid4/m4_videos.py [--out results/cloth_mid4/videos_seed0]
       [--values runs/cloth_mid4/report/m4_values.json] [--threads 6]
Outputs (never overwritten): vt_cloth's layout in --out, plus the chosen seed in videos.json "checkpoints".
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m4_train as MT  # noqa: E402

SETS = (("nine/a040", "OoD", "0.40x", (0, 50)), ("nine/a026", "OoD", "0.26x", (0, 50)), ("ln1/a010", "OoD", "0.10x", (0, 50)),
        ("nine/a200", "OoD", "2.00x", (0, 50)), ("nine/a248", "OoD", "2.48x", (0, 50)), ("pr420/a420", "OoD", "4.2x", (0, 50)),
        ("nine/a060", "InD", "0.60x", (0,)), ("nine/ind", "InD (not trained)", "1.0x", (0,)), ("nine/a160", "InD", "1.60x", (0,)))
STEP = 61170


def video_seed(values):
    """design 8: the used seed whose rollout-u seed value at 2.48 is the middle one (lower middle for an even count)"""
    V = json.load(open(values))
    used = V["seeds_used"] or V["seeds"]
    sv = V["sizes"]["nine/a248"]["u_roll"]["DINO-WM seeds"]
    order = sorted(used, key=lambda s: (sv[str(s)]["value"] if str(s) in sv else sv[s]["value"], s))
    return order[(len(order) - 1) // 2], {"used": used, "order_by_u_248": order, "rule": "middle seed value of the rollout u at 2.48 (lower middle if even)"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    ap.add_argument("--out", default=str(HERE / "videos_seed0"))
    ap.add_argument("--values", default=str(MT.ROOT / "runs" / "cloth_mid4" / "report" / "m4_values.json"))
    ap.add_argument("--eval", default=str(MT.ROOT / "runs" / "cloth_mid4" / "eval"))
    ap.add_argument("--run", default=str(MT.ROOT / "train_runs" / "cloth_mid4" / "PTC_s0"))
    ap.add_argument("--seed", type=int, default=None, help="tests only: the DINO-WM seed instead of the rule")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--sets", default=None, help="tests only: json list of the sets")
    a = ap.parse_args(argv)
    P, _ = MT.swap()
    sys.path.insert(0, str(P.ROOT / "results" / "video_tools"))
    import vt_cloth as VT
    import lc6p_models as LM
    OV, torch = VT.OV, VT.torch
    if a.seed is None:
        seed, why = video_seed(a.values)
    else:
        seed, why = a.seed, {"rule": "given (test)"}
    name = f"train_cloth_sim_h1f5_mid4_s{seed}"
    lab = f"mid4_s{seed}_e15"
    dev = torch.device("cpu")

    class MidDino(OV.OneDino):
        """lc6p_videos.DinoArm's lines with the mid4 checkpoint (epoch 15 of the chosen seed) and dino_mid4.npz as the stored evaluation"""

        def __init__(self):
            import hydra
            P.dino_env()
            sys.path.insert(0, str(P.ROOT / "results" / "lehami_lcfs"))
            from cloth_size_eval import load_model
            from datasets.acwm_phys_dset import ACWMPhysDataset
            import lcfs_dino_eval as LF
            self.LF, self.dev = LF, dev
            dj = json.load(open(Path(a.eval) / "dino_mid4.json"))
            self.path = os.path.join(os.environ["DINO_TRAIN"], "outputs", name, "checkpoints", "model_15.pth")
            self.sha = P.sha256(self.path)
            if self.sha != dj["checkpoints"][lab]["sha256"]:
                raise SystemExit(f"{self.path}: sha256 differs from dino_mid4.json")
            self.model, cfg = load_model(name, 15, dev)
            assert cfg.num_hist == 1 and cfg.frameskip == 5
            ds = cfg.env.dataset
            self.tf = hydra.utils.instantiate(ds.transform)
            self.kw = dict(normalize_action=cfg.normalize_action, action_dims=list(ds.action_dims), action_format=ds.action_format)
            self.train = ACWMPhysDataset(ds.data_path, "ind_train", **self.kw)
            self.DS = ACWMPhysDataset
            self.ds = {}
            self.stored = np.load(Path(a.eval) / "dino_mid4.npz", allow_pickle=False)

    class DinoPanel:
        name = "DINO-WM mid4"

        def __init__(self):
            self.a = MidDino()

        def roll(self, c):
            return self.a.tokens(c.key, c.name), {}

        def one(self, c):
            t, z1, y, o = self.a.onestep(c.key, c.name, c.tok13, c.com)
            return t, {"z1": z1}

        def check(self, ver, c, toks, px, extra):
            st = self.a.stored
            if ver == "rollout":
                return {"roll_mean_rel_max": VT.LV.rel_max(toks[4:].mean(1), st[f"roll_mean/{lab}/{c.key}"][c.row, 4:]),
                        "px_steps_differ": int(np.sum(np.asarray(px[4:]) != np.asarray(st[f"px/roll_shared/{lab}/{c.key}"][c.row, 4:])))}
            r = VT.rel_sum(extra["z1"], st[f"z1/{lab}/{c.key}"][c.row, 4:])
            return {"z1_rel": r, "passed": bool(r is not None and r <= VT.TOL),
                    "px_steps_differ": int(np.sum(np.asarray(px[4:]) != np.asarray(st[f"px/one_shared/{lab}/{c.key}"][c.row, 4:])))}

        def record(self):
            return {"label": lab, "path": self.a.path, "sha256": self.a.sha, "seed_choice": why}

    ptc = VT.PTRef("PT-C mid4", "C", dev, run=a.run, stored=str(Path(a.eval) / "PTC_s0_e30.npz"), builder=LM.build)
    sets = SETS if a.sets is None else [tuple(x[:3]) + (tuple(x[3]),) for x in json.loads(a.sets)]
    res = VT.make([DinoPanel(), ptc], a.out, "cloth mid4: GT | DINO-WM mid4 | PT-C mid4 (seed 하나, 예비)", threads=a.threads, sets=sets,
                  code={"m4_videos.py": P.sha256(__file__), "m4_train.py": P.sha256(MT.__file__)})
    return 0 if res else 1


if __name__ == "__main__":
    sys.exit(main())
