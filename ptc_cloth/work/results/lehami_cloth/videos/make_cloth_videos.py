"""LC cloth comparison videos: GT | DINO-WM (all9-lr) | LeWM | LeHami A | LeHami B (LeHami's request 2026-11-28, the user's "Cloth도 비교용 영상 보내줘"; Coder 2026-11-28).
dino_wm env, cwd = thread0-clothsize (for cloth_size_eval2.objects, the size test's cloth pixel count), CPU.

Panels (224 px each, no gaps; label_box, border and write_mp4 of results/lehami_phyworld/videos/make_videos.py, imported unchanged):
  GT        the real frames raw 0, 5, ..., 60 of data_ssd/lehami_cloth/eval_sets.h5 (the frames the LC evaluation encoded); label "GT · <range> <size>x"
  DINO-WM   all9-lr seed 1, epoch 30 (runs/lehami_cloth/videos/dino_frames.npz of dino_frames.py: its rollout from step 0, drawn by its own decoder)
  LeWM, LeHami A, LeHami B   the LC run-checkpoints LeWM_s0_e30, K5A_s0_e30, K5B_s0_e30 (seed 0, last checkpoint; K5 = LeWM seed 0's encoder frozen): their
            stored LC rollout latents z_roll (runs/lehami_cloth/eval/<label>.npz; LeWM from the real raw 0-2, LeHami from the real raw 0-3, self-fed at the raw
            frame interval, read at raw 5k; step 0 = the real frame's z) drawn by the run-checkpoint's measurement decoder (train_vdec.py). The decoder draws the
            video only; it is not used for any verdict (measure.md 2.1).
Videos (rule fixed before any value): sets nine/ind (InD 1.0x), ln1/a010 (OoD 0.10x), pr420/a420 (OoD 4.2x), rows 0 and 50 of each set (dino_frames.py ROWS);
  13 frames (steps 0-12) at 3 fps (the earlier cloth comparison videos), the last frame held 1 s; half_speed/: every frame twice, the hold 2 s.
  grid.mp4: the row-0 video of every set, stacked (InD, 0.10x, 4.2x).
Border (rule fixed before any value): per video, the model panel with the smallest mean over steps 1-12 of |ln(px_model / px_real)| has a 3 px border
  (#1f6f78) in every frame; px = cloth pixels of cloth_size_eval2.objects on the 224 px uint8 frame (the size test's measure); px_real = the GT frame's count; a
  count below 1 is taken as 1 (ln of 0); a tie goes to the first panel in the order above.
Decoder share (Engineer 20261128_lehami_cloth_check.md 5): the measurement decoders learned in-range frames only, so drawing a 0.10x or 4.2x cloth can
  pull the size by itself. For LeWM, LeHami A and B the same score is also given for the decoder drawn from the real frames' z (z_real, steps 1-12), next to
  the model's score in the README table (decoder share; not used for the border).
Checks (in videos.json): the GT counts equal runs/lehami_cloth/prep/counts.npz; the GT frames against dino_frames.npz's real frames (largest |difference|);
  dino_frames.py's checks; the decoders' train.json (alignment check passed).
Writes results/lehami_cloth/videos/*.mp4, half_speed/*.mp4, videos.json, README.md.
usage (cwd thread0-clothsize, env sourced): python /home/hanbin5/Research/machine/results/lehami_cloth/videos/make_cloth_videos.py [--out DIR] [--half_speed]
"""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = "/home/hanbin5/Research/machine"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "results/lehami_cloth"))
sys.path.insert(0, os.path.join(ROOT, "results/lehami_phyworld/videos"))
sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "repro", "eval"))
import make_videos as MV  # noqa: E402
import vdec as V  # noqa: E402
import lc_common as L  # noqa: E402

SETS = (("nine/ind", "InD", "1.0x"), ("ln1/a010", "OoD", "0.10x"), ("pr420/a420", "OoD", "4.2x"))
ROWS = (0, 50)
MODELS = (("LeWM", "LeWM_s0_e30"), ("LeHami A", "K5A_s0_e30"), ("LeHami B", "K5B_s0_e30"))
PANELS = ("DINO-WM",) + tuple(m for m, _ in MODELS)
FPS, HOLD = 3, 3
EVAL_DIR = os.path.join(ROOT, "runs/lehami_cloth/eval")
DEC_DIR = os.path.join(ROOT, "train_runs/lehami_cloth/video_decoders")
DINO = os.path.join(ROOT, "runs/lehami_cloth/videos/dino_frames.npz")
EVAL_H5 = os.path.join(ROOT, "data_ssd/lehami_cloth/eval_sets.h5")
COUNTS = os.path.join(ROOT, "runs/lehami_cloth/prep/counts.npz")


def cloth_px(frames, objects):
    return np.asarray(objects(np.ascontiguousarray(frames))[0]["px"], float)


def score(px_m, px_r):
    """mean over steps 1-12 of |ln(px_model / px_real)|, counts below 1 taken as 1"""
    m, r = np.maximum(np.asarray(px_m, float)[1:13], 1.0), np.maximum(np.asarray(px_r, float)[1:13], 1.0)
    return float(np.mean(np.abs(np.log(m / r))))


def best(scores):
    """the first panel (PANELS order) with the smallest score"""
    return min(PANELS, key=lambda p: (scores[p], PANELS.index(p)))


def strip(gt, imgs, gt_label, best_panel):
    """13 rows of [GT | DINO-WM | LeWM | LeHami A | LeHami B]"""
    rows = []
    for t in range(13):
        row = [MV.label_box(gt[t], [gt_label])]
        for p in PANELS:
            img = imgs[p][t]
            if p == best_panel:
                img = MV.border(img)
            row.append(MV.label_box(img, [p]))
        rows.append(np.concatenate(row, 1))
    return rows


def main(argv=None, objects=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=HERE)
    ap.add_argument("--half_speed", action="store_true")
    ap.add_argument("--dino", default=DINO)
    ap.add_argument("--eval_dir", default=EVAL_DIR)
    ap.add_argument("--dec_dir", default=DEC_DIR)
    ap.add_argument("--eval_h5", default=EVAL_H5)
    ap.add_argument("--counts", default=COUNTS)
    a = ap.parse_args(argv)
    if os.path.exists(os.path.join(a.out, "videos.json")):
        raise SystemExit(f"{a.out}/videos.json exists: the videos are never overwritten (choose another --out)")
    if objects is None:
        from cloth_size_eval2 import objects  # the size test's measure (dino_wm env, cwd = thread0-clothsize)
    import h5py
    t0 = time.time()
    MV.FPS, MV.HOLD = FPS, HOLD
    dz = np.load(a.dino, allow_pickle=False)
    dmeta = json.loads(str(dz["meta"]))
    counts = np.load(a.counts, allow_pickle=False)
    decs, zroll, dec_info = {}, {}, {}
    for p, lab in MODELS:
        decs[p] = V.load(os.path.join(a.dec_dir, lab, "decoder.pt"))
        info = json.load(open(os.path.join(a.dec_dir, lab, "train.json")))
        dec_info[p] = {"label": lab, "best_epoch": info["best_epoch"], "best_val_mse": info["best_val_mse"], "alignment_passed": info["check_alignment"]["passed"],
                       "decoder_sha256": info["decoder_sha256"]}
        zroll[p] = np.load(os.path.join(a.eval_dir, f"{lab}.npz"), allow_pickle=False)
    os.makedirs(a.out, exist_ok=True)
    if a.half_speed:
        os.makedirs(os.path.join(a.out, "half_speed"), exist_ok=True)
    vids, checks, grid = [], {}, []
    with h5py.File(a.eval_h5, "r") as eh:
        for key, rng_txt, size in SETS:
            names = [x.decode() for x in eh[key + "/names"][:]]
            for r in ROWS:
                tag = f"{key}/{r}"
                gt = eh[key + "/pixels"][r * L.T_RAW: (r + 1) * L.T_RAW][L.RAW5]
                imgs = {"DINO-WM": dz[f"dino/{tag}"]}
                recon = {}
                for p, lab in MODELS:
                    imgs[p] = V.decode(decs[p], zroll[p][f"z_roll/{key}"][r])
                    recon[p] = V.decode(decs[p], zroll[p][f"z_real/{key}"][r])
                px_real = cloth_px(gt, objects)
                px = {p: cloth_px(imgs[p], objects) for p in PANELS}
                px_recon = {p: cloth_px(recon[p], objects) for p, _ in MODELS}
                sc = {p: score(px[p], px_real) for p in PANELS}
                sc_dec = {p: score(px_recon[p], px_real) for p, _ in MODELS}
                bp = best(sc)
                gt_label = ["GT", f"{rng_txt} {size}"]                       # "GT · InD 1.0x"
                frames = strip(gt, imgs, gt_label, bp)
                stem = f"{key.split('/')[1]}_{os.path.splitext(names[r])[0]}"
                MV.write_mp4(frames, os.path.join(a.out, stem + ".mp4"))
                if a.half_speed:
                    MV.write_mp4(frames, os.path.join(a.out, "half_speed", stem + ".mp4"), repeat=2)
                if r == ROWS[0]:
                    grid.append(frames)
                checks[tag] = {"gt_px_equal_counts": bool(np.array_equal(px_real, counts[f"px/{key}"][r])),
                               "gt_vs_dino_real_max_abs": int(np.abs(gt.astype(int) - dz[f"real/{tag}"].astype(int)).max())}
                vids.append({"video": stem + ".mp4", "set": key, "range": rng_txt, "size": size, "row": r, "episode": names[r], "border": bp,
                             "score_mean_abs_ln_px_ratio_steps_1_12": sc, "score_decoder_on_real_z": sc_dec, "px_real": px_real.tolist(), "px": {p: v.tolist() for p, v in px.items()},
                             "px_decoder_on_real_z": {p: v.tolist() for p, v in px_recon.items()}})
                print(f"[{tag}] {stem} border {bp} {time.time() - t0:.0f}s", flush=True)
    g = [np.concatenate([grid[i][t] for i in range(len(grid))], 0) for t in range(13)]
    MV.write_mp4(g, os.path.join(a.out, "grid.mp4"))
    if a.half_speed:
        MV.write_mp4(g, os.path.join(a.out, "half_speed", "grid.mp4"), repeat=2)
    out = {"videos": vids, "grid": [v["video"] for v in vids if v["row"] == ROWS[0]], "panels": ["GT"] + list(PANELS), "fps": FPS, "hold_frames": HOLD,
           "half_speed": bool(a.half_speed), "decoders": dec_info, "dino": {k: dmeta[k] for k in ("model", "label", "checkpoint", "checks")}, "checks": checks,
           "border_rule": "smallest mean over steps 1-12 of |ln(px_model / px_real)| (counts below 1 taken as 1), ties to the first panel",
           "code_sha256": {f: MV.sha256(os.path.join(HERE, f)) for f in ("make_cloth_videos.py", "vdec.py", "train_vdec.py", "dino_frames.py")},
           "make_videos_sha256": MV.sha256(MV.__file__), "seconds": round(time.time() - t0, 1)}
    with open(os.path.join(a.out, "videos.json"), "w") as f:
        json.dump(out, f, indent=1)
    with open(os.path.join(a.out, "README.md"), "w") as f:
        f.write(readme(out))
    return 0


def readme(V_):
    L_ = ["# LC cloth comparison videos", "",
          "Panels: GT | DINO-WM (all9-lr) | LeWM | LeHami A | LeHami B, 224 px each. Made by `make_cloth_videos.py` (code: `vdec.py`, `train_vdec.py`, `dino_frames.py`).", "",
          "- GT: the real frames at raw 0, 5, ..., 60 (steps 0-12). The label gives the range and the cloth size.",
          f"- DINO-WM: all9-lr seed 1, epoch 30 ({V_['dino']['model']}), its rollout from step 0 drawn by its own decoder (the size test's path).",
          "- LeWM, LeHami A, LeHami B: the LC run-checkpoints of seed 0 at the last checkpoint (30 of 30). LeHami is the K5 setting (LeWM seed 0's encoder, frozen). "
          "The rollout is the LC evaluation's: LeWM from the real raw frames 0-2, LeHami from the real raw frames 0-3, self-fed at the raw frame interval, shown at raw 5k.",
          "- LeWM and LeHami have no decoder. Each run-checkpoint got a measurement decoder (latent to 224 px frame, trained on the real frames of the all9 training list at raw 5k "
          "and their four 16-px shifts, MSE; `train_vdec.py`). **The decoders only draw these videos. No verdict uses them** (measure.md 2.1).",
          "- Episodes (rule fixed before any value): rows 0 and 50 of each set (InD 1.0x `ind_test`, OoD 0.10x `a010_test_n1`, OoD 4.2x the K set of `pairs_42`). "
          "In the K set row 0 is episode_00004 (its list has no episode 0).",
          f"- 13 frames at {V_['fps']} fps, the last frame held 1 s. `half_speed/`: the same videos at half speed. `grid.mp4`: the row-0 video of each set, stacked.",
          "- Border (rule fixed before any value): the model panel with the smallest mean over steps 1-12 of |ln(model cloth px / real cloth px)|. The cloth px are counted on "
          "the drawn 224 px frames with the size test's measure (counts below 1 taken as 1).", "",
          "| video | set | DINO-WM | " + " | ".join(f"{p} | {p} decoder" for p, _ in MODELS) + " | border |", "|---|---|---|" + "---|---|" * len(MODELS) + "---|"]
    for v in V_["videos"]:
        s, sd = v["score_mean_abs_ln_px_ratio_steps_1_12"], v["score_decoder_on_real_z"]
        L_.append(f"| `{v['video']}` | {v['range']} {v['size']} | {s['DINO-WM']:.3f} | " + " | ".join(f"{s[p]:.3f} | {sd[p]:.3f}" for p, _ in MODELS) + f" | {v['border']} |")
    L_ += ["", "Numbers: mean over steps 1-12 of |ln(model px / real px)| (0 = the model's cloth has the real size in every frame).",
           "The \"decoder\" columns are the same number for the measurement decoder drawing the real frames' latents (no prediction): how much of the model's number the "
           "decoder alone gives. The decoders learned in-range frames only, so at 0.10x and 4.2x they can change the size by themselves. The border uses the model columns.", "",
           "Decoders (validation MSE of the held-out training episodes 95-99 of every size, [0, 1] RGB):", ""]
    for p, d in V_["decoders"].items():
        L_.append(f"- {p} ({d['label']}): epoch {d['best_epoch']}, MSE {d['best_val_mse']:.5f}")
    return "\n".join(L_) + "\n"


if __name__ == "__main__":
    sys.exit(main())
