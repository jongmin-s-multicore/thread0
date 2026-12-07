"""cloth mid4 follow-up videos: GT | DINO-WM mid4 (B) | M | PT-C mid4 (C) (design results/lab/design/20261207_cloth_mid4_followup/design.md, 9; Lab 2026-12-07;
Coder). dino_wm env, cwd thread0-clothsize with repro/env.sh sourced, CPU (CUDA_VISIBLE_DEVICES=). Pictures only; no verdict uses them.

results/video_tools/vt_cloth.py (make: rollout and one-step versions, PNG of steps 4, 8, 12 with sha256, half_speed/, grid.mp4, 3 fps, small labels, the shared
decoder pair D_(n mod 2)) is imported unchanged, after m4_mtrain_v2.setup() (m4_train.swap: the mid4 statistics and action file; lc6p_models.build gives MModel for
arm M). The B panel follows m4_videos.py's lines (passed, not changed; its classes live inside its main, so they are written again here).
Panels (labels in English):
  DINO-WM mid4 (B)  epoch 15 of the seed of the earlier videos (results/cloth_mid4/videos_seed0/videos.json "checkpoints", mid4_s2_e15: design 9); checks against
                    dino_mid4.npz as in m4_videos.py
  M                 train_runs/cloth_mid4/M_s<k> weights_step61170 (m4_mmodel_v2.run_batch: the rollout from the real frame 3, the one step from the real frame k - 1);
                    checks against runs/cloth_mid4/eval/M_s<k>_e30.npz (roll_mean, px, z1)
  PT-C mid4 (C)     train_runs/cloth_mid4/PTC_s<k> weights_step61170 (vt_cloth.PTRef with lc6p_models.build); checks against PTC_s<k>_e30.npz
  k = 1 (seed 0 when the seed-1 run of M or C has no step 61,170 or no evaluation file; design 9).
Episodes (design 9 = the earlier design 8): rows 0 and 50 of the six out-of-range sets and row 0 of nine/a060, nine/ind, nine/a160.
File names carry the seeds: every mp4 and png is renamed <stem>_Bs<b>_MCs<k><ext> and every path in videos.json and README.md follows (designs 13.5 / 19.5's rule).
usage (cwd thread0-clothsize, env sourced): CUDA_VISIBLE_DEVICES= python -I $DINO_WORK/results/cloth_mid4/m4_videos_f.py [--out results/cloth_mid4/videos_followup]
       [--seed 1] [--threads 6]
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m4_mtrain_v2 as T  # noqa: E402  (version 2: proprio_encoder(0) at every step, design 14.3)

MT = T.MT
SETS = (("nine/a040", "OoD", "0.40x", (0, 50)), ("nine/a026", "OoD", "0.26x", (0, 50)), ("ln1/a010", "OoD", "0.10x", (0, 50)),
        ("nine/a200", "OoD", "2.00x", (0, 50)), ("nine/a248", "OoD", "2.48x", (0, 50)), ("pr420/a420", "OoD", "4.2x", (0, 50)),
        ("nine/a060", "InD", "0.60x", (0,)), ("nine/ind", "InD (not trained)", "1.0x", (0,)), ("nine/a160", "InD", "1.60x", (0,)))
STEP = 61170


def b_seed(old_videos):
    """design 9: the B seed of the earlier videos (videos_seed0/videos.json checkpoints 'DINO-WM mid4' label mid4_s<b>_e15)"""
    lab = json.load(open(old_videos))["checkpoints"]["DINO-WM mid4"]["label"]
    assert lab.startswith("mid4_s") and lab.endswith("_e15"), lab
    return int(lab[len("mid4_s"):].split("_")[0])


def mc_seed(want, train, ev):
    """the seed of the M and C panels: want (1) when both runs have step 61,170 and both evaluation files, else 0"""
    ok = all((Path(train) / f"{r}_s{want}" / f"weights_step{STEP}.pt").exists() for r in ("M", "PTC")) and \
        all((Path(ev) / f"{r}_s{want}_e30.npz").exists() for r in ("M", "PTC"))
    return (want, "given") if ok else (0, f"seed {want} has no step {STEP} or no evaluation file for M or C (design 9: seed 0)")


def seed_names(out, suffix):
    """rename every mp4 / png under out to <stem><suffix><ext>; rewrite the paths in videos.json and README.md"""
    out = Path(out)
    ren = {}
    for p in sorted(out.rglob("*")):
        if p.suffix in (".mp4", ".png") and p.is_file():
            q = p.with_name(p.stem + suffix + p.suffix)
            os.replace(p, q)
            ren[str(p.relative_to(out))] = str(q.relative_to(out))
    abs_ren = {str(out / a): str(out / b) for a, b in ren.items()}
    base = {Path(a).name: Path(b).name for a, b in ren.items()}       # vt_cloth writes the bare video name per episode ("video")

    def one(x):
        if x in ren:
            return ren[x]
        if x in abs_ren:
            return abs_ren[x]
        if "/" not in x and x in base:
            return base[x]
        for a, b in ren.items():
            if x.endswith("/" + a):
                return x[: -len(a)] + b
        return x

    def fix(x):
        if isinstance(x, dict):
            return {(one(k) if isinstance(k, str) else k): fix(v) for k, v in x.items()}
        if isinstance(x, list):
            return [fix(v) for v in x]
        if isinstance(x, str):
            return one(x)
        return x
    vj = out / "videos.json"
    V = fix(json.load(open(vj)))
    V["seed_in_file_names"] = {"suffix": suffix, "renamed": len(ren)}
    vj.write_text(json.dumps(V, indent=1, ensure_ascii=False, default=str))
    rd = out / "README.md"
    if rd.exists():
        txt = rd.read_text()
        for a, b in sorted(ren.items(), key=lambda kv: -len(kv[0])):
            txt = txt.replace(a, b)
        rd.write_text(txt)
    return ren


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    ap.add_argument("--out", default=str(HERE / "videos_followup"))
    ap.add_argument("--eval", default=str(MT.ROOT / "runs" / "cloth_mid4" / "eval"))
    ap.add_argument("--train", default=str(MT.ROOT / "train_runs" / "cloth_mid4"))
    ap.add_argument("--old_videos", default=str(HERE / "videos_seed0" / "videos.json"))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--sets", default=None, help="tests only: json list of the sets")
    a = ap.parse_args(argv)
    if (Path(a.out) / "videos.json").exists():
        raise SystemExit(f"{a.out}/videos.json exists: never overwritten")
    P, LT, MM = T.setup()
    sys.path.insert(0, str(P.ROOT / "results" / "video_tools"))
    import vt_cloth as VT
    import lc6p_models as LM
    OV, torch, EV = VT.OV, VT.torch, VT.EV
    bs = b_seed(a.old_videos)
    k, why_k = mc_seed(a.seed, a.train, a.eval)
    name, lab = f"train_cloth_sim_h1f5_mid4_s{bs}", f"mid4_s{bs}_e15"
    dev = torch.device("cpu")

    class MidDino(OV.OneDino):
        """m4_videos.py's MidDino: lc6p_videos.DinoArm's lines with the mid4 checkpoint and dino_mid4.npz as the stored evaluation"""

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
        name = "DINO-WM mid4 (B)"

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
            return {"label": lab, "path": self.a.path, "sha256": self.a.sha, "seed_choice": "the seed of videos_seed0 (design 9)"}

    class MOne(VT._BuiltPT):
        """the M run's rollout and one step (m4_mmodel_v2.run_batch), returned as vt_cloth's PT arms return them"""

        @torch.no_grad()
        def _run(self, tok13, raw_act):
            Z = self.st(torch.from_numpy(np.ascontiguousarray(tok13))[None].to(self.dev)).reshape(1, 13, -1)
            A = self.model.action_encoder(EV.fs_actions(raw_act[None], self.mean, self.std).to(self.dev))
            roll, one = MM.run_batch(self.model, Z, A)
            return Z, roll, one

        def tokens(self, tok13, raw_act):
            _, roll, _ = self._run(tok13, raw_act)
            back = (roll.reshape(9, P.N_PATCH, P.VIS) * self.st.sd + self.st.mu).float().cpu().numpy()
            return np.concatenate([np.asarray(tok13[:4], np.float32), back])

        def onestep(self, tok13, raw_act):
            Z, _, one = self._run(tok13, raw_act)
            z1 = ((one - Z[:, 4:]) ** 2).mean(-1).double().cpu().numpy()[0]
            back = (one.reshape(9, P.N_PATCH, P.VIS) * self.st.sd + self.st.mu).float().cpu().numpy()
            return np.concatenate([np.asarray(tok13[:4], np.float32), back]), z1, Z.cpu(), one.cpu()

    mpan = VT.PTRef("M", MM.ARM, dev, run=str(Path(a.train) / f"M_s{k}"), stored=str(Path(a.eval) / f"M_s{k}_e30.npz"), builder=LM.build)
    mpan.a.__class__ = MOne
    cpan = VT.PTRef("PT-C mid4 (C)", "C", dev, run=str(Path(a.train) / f"PTC_s{k}"), stored=str(Path(a.eval) / f"PTC_s{k}_e30.npz"), builder=LM.build)
    sets = SETS if a.sets is None else [tuple(x[:3]) + (tuple(x[3]),) for x in json.loads(a.sets)]
    res = VT.make([DinoPanel(), mpan, cpan], a.out, f"cloth mid4 follow-up: GT | DINO-WM mid4 (B, seed {bs}) | M (seed {k}) | PT-C mid4 (C, seed {k})",
                  threads=a.threads, sets=sets, code={"m4_videos_f.py": P.sha256(__file__), "m4_mmodel_v2.py": P.sha256(MM.__file__),
                                                      "m4_mtrain_v2.py": P.sha256(T.__file__), "m4_train.py": P.sha256(MT.__file__)})
    vj = Path(a.out) / "videos.json"
    V = json.load(open(vj))
    V["seeds"] = {"B": bs, "M": k, "C": k, "M_C_rule": why_k}
    vj.write_text(json.dumps(V, indent=1, ensure_ascii=False, default=str))
    seed_names(a.out, f"_Bs{bs}_MCs{k}")
    return 0 if res else 1


if __name__ == "__main__":
    sys.exit(main())
