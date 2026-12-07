"""LC6-patch cloth videos: GT | DINO-WM all9-lr | PT-A | PT-B | PT-C (LeHami's request for the user, 2026-12-03; Engineer's check list
results/lab/shared/engineer/20261203_lc6p_videos.md V1-V6; Coder 2026-12-03). dino_wm env, cwd thread0-clothsize with repro/env.sh sourced, CPU (CUDA_VISIBLE_DEVICES=)
or a GPU (--device). Pictures only; no verdict uses them. The passed LC6-patch files and the LC-long video code are imported unchanged.

Episodes: the LC videos' rule (results/lehami_cloth/videos/make_cloth_videos.py SETS and ROWS, imported unchanged): nine/ind (InD 1.0x), ln1/a010 (OoD 0.10x),
  pr420/a420 (OoD 4.2x), rows 0 and 50 of each set (the six episodes of results/lehami_lclong/decoder_stage/videos_seed0).
Panels, 224 px each, butted:
  GT        the real frames (eval_sets.h5 pixels at raw 5k, k = 0..12)
  DINO-WM all9-lr   all9-lr seed 1 e30 (runs/lc6_patch/stage0/dino_c4.json "all9lr_s1_e30", sha256 checked), cloth_size_eval.load_model; frames 0-3 = its encode_obs of
            the real frames, frames 4-12 = lcfs_dino_eval.rollout_c4 (from the real frame 3, actions of steps 3..11; lc6p_dino_eval's rollout)
  PT-A, PT-B, PT-C  LC6-patch seed 0 e30 (train_runs/lc6_patch/PT<arm>_s0/weights_step61170.pt): lc6p_eval's rollout (the evaluation tokens standardized as in training,
            lc_eval.forward("lehami", model, Z[:, :4], A, 3, 9), turned back with q x token_std + token_mean); frames 0-3 = the real evaluation tokens
  every model panel is drawn by LC6-patch's shared decoder pair: episode number n by D_(n mod 2) (lc6p_decoder.load_decoder, lc6p_vread.draw), as lc6p_eval.
Format (the LC videos' rules): 13 frames at 3 fps, the last held 1 s (make_videos.write_mp4), half_speed/ (repeat 2), grid.mp4 (row 0 of each set, stacked), small
  labels; a border on the model panel with the smallest mean over steps 4..12 of |ln(model cloth px / real cloth px)| (the score in the README table, counts below 1
  taken as 1).
Checks written to videos.json: V3 the GT panel's cloth px = counts.npz px/<set> of the episode; V5 the sha256 of every checkpoint and decoder; V6 per episode and model
  the largest relative difference of the rollout's mean token at steps 4..12 to the stored evaluation's roll_mean (PT: runs/lc6_patch/eval/<label>.npz; DINO-WM:
  stage0/dino_c4.npz roll_mean/all9lr_s1_e30/<set>) and the number of steps whose drawn cloth px differs from the stored px/roll (px/roll_shared for DINO-WM), with
  the device of this run (the stored files were made on the training card).
Outputs (never overwritten: an existing videos.json stops the run): <out>/*.mp4, half_speed/*.mp4, grid.mp4, videos.json, README.md.
usage (cwd thread0-clothsize, env sourced): CUDA_VISIBLE_DEVICES= python -I $DINO_WORK/results/lc6_patch/lc6p_videos.py [--out results/lc6_patch/videos_seed0]
       [--threads 6] [--device cpu]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("LP_ROOT") or os.environ.get("DINO_WORK") or HERE.parents[1])
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "results" / "lehami_cloth" / "videos"))
import lc6p_eval as EV  # noqa: E402  (lc6p_train, lc6p_models, lc6p_common, lc_eval)
import make_cloth_videos as MC  # noqa: E402  (SETS, ROWS, FPS, HOLD, cloth_px; make_videos, lc_common)

TR, M, P, torch = EV.TR, EV.M, EV.P, EV.torch
MV, L = MC.MV, MC.L
PANELS = ("DINO-WM all9-lr", "PT-A", "PT-B", "PT-C")
DINO_LABEL = "all9lr_s1_e30"
STEP = 61170


def score412(px_m, px_r):
    """mean over steps 4..12 of |ln(px_model / px_real)|, counts below 1 taken as 1"""
    m, r = np.maximum(np.asarray(px_m, float)[4:13], 1.0), np.maximum(np.asarray(px_r, float)[4:13], 1.0)
    return float(np.mean(np.abs(np.log(m / r))))


def rel_max(mine, ref):
    a, b = np.asarray(mine, np.float64), np.asarray(ref, np.float64)
    return float(np.max(np.linalg.norm(a - b, axis=-1) / np.linalg.norm(b, axis=-1)))


def strip(gt, imgs, gt_label, best_panel):
    rows = []
    for t in range(13):
        row = [MV.label_box(gt[t], gt_label)]
        for p in PANELS:
            img = imgs[p][t]
            if p == best_panel:
                img = MV.border(img)
            row.append(MV.label_box(img, [p]))
        rows.append(np.concatenate(row, 1))
    return rows


class PTArm:
    def __init__(self, arm, runs, dev):
        run = Path(runs) / f"PT{arm}_s0"
        cfg = json.load(open(run / "config.json"))
        assert cfg["kind"] == "PT" and cfg["arm"] == arm and int(cfg["seed"]) == 0
        self.label = EV.label_of(cfg, STEP)
        self.w = run / f"weights_step{STEP}.pt"
        self.model = M.build("PT", arm, None)
        self.model.load_state_dict(torch.load(self.w, map_location="cpu", weights_only=True), strict=True)
        self.model = self.model.to(dev).eval()
        _, _, rec = TR.action_table()
        if not (rec["mean"] == cfg["action"]["mean"] and rec["std"] == cfg["action"]["std"]):
            raise SystemExit("the action statistics differ from the run's config.json record")
        self.mean, self.std = torch.tensor(rec["mean"]), torch.tensor(rec["std"])
        self.st = TR.Standardize("PT", dev)
        self.dev = dev
        self.stored = np.load(P.RUNS / "eval" / f"{self.label}.npz", allow_pickle=False)

    @torch.no_grad()
    def tokens(self, tok13, raw_act):
        """tok13 float16 (13, 196, 384), raw_act (65, 6) -> float32 (13, 196, 384): real 0-3, the rollout 4-12 turned back"""
        Z = self.st(torch.from_numpy(np.ascontiguousarray(tok13))[None].to(self.dev)).reshape(1, 13, -1)
        A = self.model.action_encoder(EV.fs_actions(raw_act[None], self.mean, self.std).to(self.dev))
        roll = EV.LE.forward("lehami", self.model, Z[:, :4], A, 3, 9)
        back = (roll.reshape(9, P.N_PATCH, P.VIS) * self.st.sd + self.st.mu).float().cpu().numpy()
        return np.concatenate([np.asarray(tok13[:4], np.float32), back])


class DinoArm:
    def __init__(self, dev):
        import hydra
        P.dino_env()
        sys.path.insert(0, str(ROOT / "results" / "lehami_lcfs"))
        from cloth_size_eval import load_model
        from datasets.acwm_phys_dset import ACWMPhysDataset
        import lcfs_dino_eval as LF
        self.LF, self.dev = LF, dev
        dj = json.load(open(P.RUNS / "stage0" / "dino_c4.json"))
        name, ep = dj["models"][DINO_LABEL][0], int(dj["models"][DINO_LABEL][1])
        self.path = os.path.join(os.environ["DINO_TRAIN"], "outputs", name, "checkpoints", f"model_{ep}.pth")
        self.sha = P.sha256(self.path)
        if self.sha != dj["checkpoints"][DINO_LABEL]["sha256"]:
            raise SystemExit(f"{self.path}: sha256 differs from dino_c4.json")
        self.model, cfg = load_model(name, ep, dev)
        assert cfg.num_hist == 1 and cfg.frameskip == 5
        ds = cfg.env.dataset
        self.tf = hydra.utils.instantiate(ds.transform)
        self.kw = dict(normalize_action=cfg.normalize_action, action_dims=list(ds.action_dims), action_format=ds.action_format)
        self.train = ACWMPhysDataset(ds.data_path, "ind_train", **self.kw)
        self.DS = ACWMPhysDataset
        self.ds = {}
        self.stored = np.load(P.RUNS / "stage0" / "dino_c4.npz", allow_pickle=False)

    @torch.no_grad()
    def tokens(self, key, name):
        from eval_acwm_phys import Episode, OBS_HW
        if key not in self.ds:
            root, split = P.L.SETS[key]
            self.ds[key] = self.DS(root, split, transform=self.tf, action_stats=(self.train.action_mean, self.train.action_std), **self.kw)
        d = self.ds[key]
        epi = Episode(d, d.video_names.index(name), self.tf, OBS_HW["cloth_sim"])
        fo, fa = epi.vis[:61:5], epi.act[:60].reshape(12, -1)
        zr = self.model.encode_obs({"visual": fo[None].to(self.dev), "proprio": torch.zeros(1, 13, 1, device=self.dev)})["visual"][0]
        v = self.LF.rollout_c4(self.model, fo, fa, self.dev)[1:]
        return torch.cat([zr[:4], v]).float().cpu().numpy()


def main(argv=None, objects=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    ap.add_argument("--out", default=str(HERE / "videos_seed0"))
    ap.add_argument("--runs", default=str(P.ROOT / "train_runs" / "lc6_patch"))
    ap.add_argument("--dec_dir", default=str(P.DEC))
    ap.add_argument("--eval_h5", default=MC.EVAL_H5)
    ap.add_argument("--counts", default=MC.COUNTS)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args(argv)
    out = Path(a.out)
    if (out / "videos.json").exists():
        raise SystemExit(f"{out}/videos.json exists: the videos are never overwritten (choose another --out)")
    torch.set_num_threads(a.threads)
    dev = torch.device(a.device)
    P.dino_env()
    import h5py
    import lc6p_decoder as D
    import lc6p_vread as VR
    if objects is None:
        from cloth_size_eval2 import objects
    MV.FPS, MV.HOLD = MC.FPS, MC.HOLD
    t0 = time.time()
    decs = {q: D.load_decoder(Path(a.dec_dir) / f"D{q}" / "decoder.pt", dev) for q in (0, 1)}
    pts = {f"PT-{arm}": PTArm(arm, a.runs, dev) for arm in "ABC"}
    dino = DinoArm(dev)
    ev = json.load(open(P.EVTOK / "index.json"))
    counts = np.load(a.counts, allow_pickle=False)
    out.mkdir(parents=True, exist_ok=True)
    (out / "half_speed").mkdir(exist_ok=True)
    vids, grid = [], []
    with h5py.File(a.eval_h5, "r") as eh:
        for key, rng_txt, size in MC.SETS:
            names = [x.decode() for x in eh[key + "/names"][:]]
            if ev["sets"][key]["names"] != names[: len(ev["sets"][key]["names"])]:
                raise SystemExit(f"{key}: the token index names differ from eval_sets.h5")
            tokf = np.load(P.EVTOK / ev["sets"][key]["file"], mmap_mode="r")
            for r in MC.ROWS:
                num = int(ev["sets"][key]["numbers"][r])
                q = num % 2
                gt = eh[key + "/pixels"][r * L.T_RAW: (r + 1) * L.T_RAW][L.RAW5]
                raw_act = eh[key + "/action"][r * L.T_RAW: (r + 1) * L.T_RAW]
                tok13 = np.asarray(tokf[r][P.L.RAW5])
                toks = {p: arm.tokens(tok13, raw_act) for p, arm in pts.items()}
                toks["DINO-WM all9-lr"] = dino.tokens(key, names[r])
                imgs = {p: VR.draw(decs[q], toks[p], dev) for p in PANELS}
                px_real = MC.cloth_px(gt, objects)
                px = {p: MC.cloth_px(imgs[p], objects) for p in PANELS}
                sc = {p: score412(px[p], px_real) for p in PANELS}
                bp = min(PANELS, key=lambda p: (sc[p], PANELS.index(p)))
                v6 = {}
                for p in PANELS:
                    if p.startswith("PT"):
                        st_rm, st_px = pts[p].stored[f"roll_mean/{key}"][r, 4:], pts[p].stored[f"px/roll/{key}"][r, 4:]
                    else:
                        st_rm, st_px = dino.stored[f"roll_mean/{DINO_LABEL}/{key}"][r, 4:], dino.stored[f"px/roll_shared/{DINO_LABEL}/{key}"][r, 4:]
                    v6[p] = {"roll_mean_rel_max": rel_max(toks[p][4:].mean(1), st_rm), "px_steps_differ": int(np.sum(np.asarray(px[p][4:]) != np.asarray(st_px)))}
                frames = strip(gt, imgs, ["GT", f"{rng_txt} {size}"], bp)
                stem = f"{key.split('/')[1]}_{os.path.splitext(names[r])[0]}"
                MV.write_mp4(frames, str(out / f"{stem}.mp4"))
                MV.write_mp4(frames, str(out / "half_speed" / f"{stem}.mp4"), repeat=2)
                if r == MC.ROWS[0]:
                    grid.append(frames)
                vids.append({"video": f"{stem}.mp4", "set": key, "range": rng_txt, "size": size, "row": r, "episode": names[r], "episode_number": num,
                             "decoder_parity": q, "border": bp, "score_mean_abs_ln_px_ratio_steps_4_12": sc, "px_real": px_real.tolist(),
                             "gt_px_equal_counts": bool(np.array_equal(px_real, np.asarray(counts[f"px/{key}"][r], float))),
                             "px": {p: v.tolist() for p, v in px.items()}, "V6": v6})
                print(f"[{key}/{r}] {stem} {time.time() - t0:.0f}s", flush=True)
    g = [np.concatenate([grid[i][t] for i in range(len(grid))], 0) for t in range(13)]
    MV.write_mp4(g, str(out / "grid.mp4"))
    MV.write_mp4(g, str(out / "half_speed" / "grid.mp4"), repeat=2)
    res = {"videos": vids, "panels": ["GT"] + list(PANELS), "fps": MC.FPS, "hold_frames": MC.HOLD, "device": str(dev),
           "checkpoints": {**{p: {"label": arm.label, "path": str(arm.w), "sha256": P.sha256(arm.w)} for p, arm in pts.items()},
                           "DINO-WM all9-lr": {"label": DINO_LABEL, "note": "all9-lr seed 1 e30", "path": dino.path, "sha256": dino.sha}},
           "decoders": {f"D{q}": P.sha256(Path(a.dec_dir) / f"D{q}" / "decoder.pt") for q in (0, 1)},
           "gt_px_equal_counts_all": all(v["gt_px_equal_counts"] for v in vids),
           "code_sha256": {"lc6p_videos.py": P.sha256(__file__), "lc6p_eval.py": P.sha256(EV.__file__), "make_cloth_videos.py": P.sha256(MC.__file__),
                           "make_videos.py": P.sha256(MV.__file__), "lc6p_vread.py": P.sha256(VR.__file__)},
           "seconds": round(time.time() - t0, 1)}
    (out / "videos.json").write_text(json.dumps(res, indent=1))
    (out / "README.md").write_text(readme(res))
    print(f"wrote {out}", flush=True)
    return 0


def readme(V_):
    L_ = ["# LC6-patch cloth videos (seed 0 e30)", "",
          "Panels: GT | DINO-WM all9-lr | PT-A (MLP T) | PT-B (quadratic T) | PT-C (free 꼴), 224 px 씩. `lc6p_videos.py` 로 만들었다. 판정에 쓰지 않는 그림이다.", "",
          "- PT-A, PT-B, PT-C: LC6-patch seed 0, e30 (61,170 step). rollout 은 LC6-patch 평가와 같다 (실제 model frame 0–3, 자기 출력으로 step 4–12, frameskip 5).",
          "- DINO-WM all9-lr: all9-lr seed 1 e30 (all9-lr 은 seed 1, 2 만 있다). 평가와 같게 history 1 로 실제 frame 3 에서 step 4–12 를 낸다.",
          "- 모든 model 칸은 LC6-patch 의 함께 쓰는 decoder 쌍으로 그린다. episode 번호 n 은 D_(n mod 2) 가 그린다. frame 0–3 은 실제 token 을 그린 것이다.",
          f"- 13 frame 을 {V_['fps']} fps 로 보이고, 끝 frame 은 1 초 둔다. `half_speed/` 는 반 속도, `grid.mp4` 는 set 마다 row 0 영상을 쌓은 것이다.",
          "- 테두리: step 4–12 에서 |ln(model 천 px ÷ 실제 천 px)| 평균이 가장 작은 model 칸.", "",
          "| video | set | " + " | ".join(V_["panels"][1:]) + " | 테두리 |", "|---|---|" + "---|" * (len(V_["panels"]) - 1) + "---|"]
    for v in V_["videos"]:
        L_.append(f"| `{v['video']}` | {v['range']} {v['size']} | " + " | ".join(f"{v['score_mean_abs_ln_px_ratio_steps_4_12'][p]:.3f}" for p in V_["panels"][1:])
                  + f" | {v['border']} |")
    L_ += ["", "숫자: step 4–12 의 |ln(model 천 px ÷ 실제 천 px)| 평균 (1 보다 작은 수는 1 로 둠).", ""]
    return "\n".join(L_) + "\n"


if __name__ == "__main__":
    sys.exit(main())
