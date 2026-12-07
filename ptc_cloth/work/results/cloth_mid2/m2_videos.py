"""cloth mid2 videos: GT | DINO-WM mid2 | PT-C mid2 (design results/lab/design/20261207_cloth_mid4_followup/design.md 17.7, 1c9ccd2f; Lab 2026-12-07; Coder).
dino_wm env, cwd thread0-clothsize with repro/env.sh sourced, M4_DATA=data_ssd/cloth_mid2 and M4_ACTIONS set, CPU (CUDA_VISIBLE_DEVICES=). Pictures only.

results/video_tools/vt_cloth.py (make; passed, unchanged) after m4_train.swap() with the mid2 environment (the PT-C panel standardized with the C-mid2 statistics,
its actions z-scored with the mid2 rows, checked against the run's config.json by vt_cloth's _BuiltPT). The DINO-WM panel follows m4_videos.py's lines (passed;
its classes live inside its main, so they are written again here) with B-mid2 epoch 15 (step 61,875) and dino_mid2.npz as the stored evaluation.
PT-C panel: train_runs/cloth_mid2/PTC_s0 weights_step61170 (vt_cloth.PTRef with lc6p_models.build), checks against runs/cloth_mid2/eval/PTC_s0_e30.npz.
Episodes (17.7 = the earlier design 8 with mid2's ranges): rows 0 and 50 of the out-of-range sets nine/a060 (0.60x), nine/a040, nine/a026, ln1/a010, nine/a160 (1.60x),
nine/a200, nine/a248, pr420/a420, and row 0 of nine/a080 (0.80x), nine/ind (1.0x, not trained), nine/a125 (1.25x). Labels in English.
File names carry the seed: every mp4 and png is renamed <stem>_s0<ext> (m4_videos_f.seed_names, passed), with the paths in videos.json and README.md.
usage (cwd thread0-clothsize, env sourced, mid2 environment): CUDA_VISIBLE_DEVICES= python -I $DINO_WORK/results/cloth_mid2/m2_videos.py
       [--out results/cloth_mid2/videos_s0] [--threads 6]
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("LP_ROOT") or os.environ.get("DINO_WORK") or HERE.parents[1])
sys.path.insert(0, str(ROOT / "results" / "cloth_mid4"))
import m4_train as MT  # noqa: E402
import m4_videos_f as VF  # noqa: E402  (seed_names)

SETS = (("nine/a060", "OoD", "0.60x", (0, 50)), ("nine/a040", "OoD", "0.40x", (0, 50)), ("nine/a026", "OoD", "0.26x", (0, 50)), ("ln1/a010", "OoD", "0.10x", (0, 50)),
        ("nine/a160", "OoD", "1.60x", (0, 50)), ("nine/a200", "OoD", "2.00x", (0, 50)), ("nine/a248", "OoD", "2.48x", (0, 50)), ("pr420/a420", "OoD", "4.2x", (0, 50)),
        ("nine/a080", "InD", "0.80x", (0,)), ("nine/ind", "InD (not trained)", "1.0x", (0,)), ("nine/a125", "InD", "1.25x", (0,)))
NAME, EP, LAB = "train_cloth_sim_h1f5_mid2_s0", 15, "mid2_s0_e15"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    ap.add_argument("--out", default=str(HERE / "videos_s0"))
    ap.add_argument("--eval", default=str(ROOT / "runs" / "cloth_mid2" / "eval"))
    ap.add_argument("--run", default=str(ROOT / "train_runs" / "cloth_mid2" / "PTC_s0"))
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--sets", default=None, help="tests only: json list of the sets")
    a = ap.parse_args(argv)
    if not os.environ.get("M4_DATA", "").rstrip("/").endswith("cloth_mid2"):
        raise SystemExit("M4_DATA must be data_ssd/cloth_mid2")
    if (Path(a.out) / "videos.json").exists():
        raise SystemExit(f"{a.out}/videos.json exists: never overwritten")
    P, _ = MT.swap()
    sys.path.insert(0, str(P.ROOT / "results" / "video_tools"))
    import vt_cloth as VT
    import lc6p_models as LM
    OV, torch = VT.OV, VT.torch
    dev = torch.device("cpu")

    class MidDino(OV.OneDino):
        """m4_videos.py's MidDino with the B-mid2 checkpoint and dino_mid2.npz as the stored evaluation"""

        def __init__(self):
            import hydra
            P.dino_env()
            sys.path.insert(0, str(P.ROOT / "results" / "lehami_lcfs"))
            from cloth_size_eval import load_model
            from datasets.acwm_phys_dset import ACWMPhysDataset
            import lcfs_dino_eval as LF
            self.LF, self.dev = LF, dev
            dj = json.load(open(Path(a.eval) / "dino_mid2.json"))
            self.path = os.path.join(os.environ["DINO_TRAIN"], "outputs", NAME, "checkpoints", f"model_{EP}.pth")
            self.sha = P.sha256(self.path)
            if self.sha != dj["checkpoints"][LAB]["sha256"]:
                raise SystemExit(f"{self.path}: sha256 differs from dino_mid2.json")
            self.model, cfg = load_model(NAME, EP, dev)
            assert cfg.num_hist == 1 and cfg.frameskip == 5
            ds = cfg.env.dataset
            self.tf = hydra.utils.instantiate(ds.transform)
            self.kw = dict(normalize_action=cfg.normalize_action, action_dims=list(ds.action_dims), action_format=ds.action_format)
            self.train = ACWMPhysDataset(ds.data_path, "ind_train", **self.kw)
            self.DS = ACWMPhysDataset
            self.ds = {}
            self.stored = np.load(Path(a.eval) / "dino_mid2.npz", allow_pickle=False)

    class DinoPanel:
        name = "DINO-WM mid2"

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
                return {"roll_mean_rel_max": VT.LV.rel_max(toks[4:].mean(1), st[f"roll_mean/{LAB}/{c.key}"][c.row, 4:]),
                        "px_steps_differ": int(np.sum(np.asarray(px[4:]) != np.asarray(st[f"px/roll_shared/{LAB}/{c.key}"][c.row, 4:])))}
            r = VT.rel_sum(extra["z1"], st[f"z1/{LAB}/{c.key}"][c.row, 4:])
            return {"z1_rel": r, "passed": bool(r is not None and r <= VT.TOL),
                    "px_steps_differ": int(np.sum(np.asarray(px[4:]) != np.asarray(st[f"px/one_shared/{LAB}/{c.key}"][c.row, 4:])))}

        def record(self):
            return {"label": LAB, "path": self.a.path, "sha256": self.a.sha}

    ptc = VT.PTRef("PT-C mid2", "C", dev, run=a.run, stored=str(Path(a.eval) / "PTC_s0_e30.npz"), builder=LM.build)
    sets = SETS if a.sets is None else [tuple(x[:3]) + (tuple(x[3]),) for x in json.loads(a.sets)]
    res = VT.make([DinoPanel(), ptc], a.out, "cloth mid2: GT | DINO-WM mid2 | PT-C mid2 (seed 0, narrative)", threads=a.threads, sets=sets,
                  code={"m2_videos.py": P.sha256(__file__), "m4_train.py": P.sha256(MT.__file__), "m4_videos_f.py": P.sha256(VF.__file__)})
    vj = Path(a.out) / "videos.json"
    V = json.load(open(vj))
    V["seeds"] = {"DINO-WM mid2": 0, "PT-C mid2": 0}
    vj.write_text(json.dumps(V, indent=1, ensure_ascii=False, default=str))
    VF.seed_names(a.out, "_s0")
    return 0 if res else 1


if __name__ == "__main__":
    sys.exit(main())
