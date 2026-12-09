"""LDR on frozen DINOv2, row L0: the public LDR checkpoint, evaluated per clip (design results/lab/design/20261208_ldr_dinov2/design.md 3.4, 9, 13.1-13.3,
88ce5eb2; Lab and Designer 2026-12-08; Coder). The LDR env (LDR/.venv: torch 2.4.0, imageio + imageio-ffmpeg, opencv, pandas, h5py; the release's
environment.yml pins); GPU or CPU.

The LDR code (https://github.com/adobe-research/LDR, commit ccf4bda8a43a22a289cf6fb2a5f138b48b9e31ce, Adobe Research License: noncommercial research only) is
imported from its own checkout (--ldr_repo) and never changed or copied here (design 12.3).
Driver (13.1): the checkpoint is opened with torch.load(weights_only=True) and loaded into ldr.build_ldr(num_pred=29, width=256, accel_scale=0.5, n_kp=16,
  warp_flow_res=64, kappa_init=0.15) (eval.py's own weights_only=False load is not used). Per clip, in evaluate_split's order: the mp4 decoded with imageio
  (ffmpeg), bilinear resize when the size differs, eval.gen (unchanged), the ground truth y flipped to 10 - y, ldr.metrics.evaluate_xy(mode='all') (unchanged),
  the clip's pos = abs_x_err_avg + abs_y_err_avg and eval.rad_single (unchanged). The paper-style summary (id_pos, ood_pos, id_rad, ood_rad: nanmean of the
  clips, as evaluate_split) comes from the same clips (V-L0-sha). The same evaluate_xy also reads the decoded ground-truth frames (V-read-L0).
Positions per clip (32 frames): evaluate_xy keeps frames >= 3 with the ground-truth ball fully in view (its own rule, recomputed here from the simulator
  positions to place its x_pos values); other frames are NaN. Velocities (13.2): v_k = (x[3 + k] - x[2 + k]) / 0.1, k = 1..10 (k = 1 is frame 3 -> 4, k = 10 is
  frame 12 -> 13); NaN when either frame is not kept or the prediction's mask is empty (ldr.metrics puts x = 10 then; such frames are counted).
a0: the keypoints of frames 0-2 by the model's own encoder (LDR._enc_seq, unchanged), a0_raw = c2 - 2 c1 + c0 (48), for the 360 clips and for the first
  --a0_train_n clips of their training file when given; kappa = softplus(log_kappa) (a scalar parameter).
Outputs (--out_dir, never overwritten): l0_clips.npz, l0_a0.npz, l0_meta.json; "report" -> l0_report.json (13.2-13.3, 3.4).
l0_clips.npz (360 clips in splits/parabola.json's order):
  clip_group (str), clip_index, is_id; init (360, 2) = (radius, horizontal velocity) from init_streams; v_gt_x = init[:, 1]
  x_pred, x_gt_read, x_gt_sim (360, 32): ball x in the rollout frames, in the decoded ground-truth frames (both by evaluate_xy) and the simulator's
  v_pred_x, v_gt_read_x, v_gt_sim_x (360, 10): v_k as above; empty_pred (360, 32) bool: prediction frames with an empty mask (x = 10)
  eval_abs_pos, eval_rad (360,): the clip's pos and radius error (unsigned); eval_x_vel (360, 31): evaluate_xy's x_vel as returned, NaN padded
usage: LDR/.venv/bin/python results/ldr_dinov2/ldr_l0.py eval --ckpt <256x256/single_task/parabola.pt> --eval_data <eval/parabola.hdf5>
           --split <splits/parabola.json> --out_dir runs/ldr/l0 [--train_data <train/parabola.hdf5>] [--a0_train_n 1000] [--device cuda] [--ldr_repo DIR]
       LDR/.venv/bin/python results/ldr_dinov2/ldr_l0.py report --out_dir runs/ldr/l0
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("LDR_ROOT") or os.environ.get("DINO_WORK") or HERE.parents[1])
COMMIT = "ccf4bda8a43a22a289cf6fb2a5f138b48b9e31ce"
ARCH = dict(num_pred=29, width=256, accel_scale=0.5, n_kp=16, warp_flow_res=64, kappa_init=0.15)      # 13.1
T, K, DT, NC = 32, 10, 0.1, 3
EMPTY_X = 10.0                                    # ldr.metrics' x for an empty mask (13.2)
AUTHORS_OOD_POS = 0.040                           # 9 V-L0-sha
TRAIN_END, FAST, SLOW = 4.0, 4.0, 1.0             # 3.4, 13.2: their training range [1, 4]
PULL_MARGIN, FOLLOW_MARGIN = 0.33, 0.55           # 3.4
MIN_K = 3                                         # 13.2: a clip needs at least three usable k


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def write_json(path, rec):
    path = Path(path)
    if path.exists():
        raise SystemExit(f"{path} exists: never overwritten")
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(rec, indent=1, ensure_ascii=False, default=float) + "\n")
    os.replace(tmp, path)


def ldr_modules(repo):
    repo = str(Path(repo).resolve())
    if repo not in sys.path:
        sys.path.insert(0, repo)
    import importlib
    E = importlib.import_module("eval")
    from ldr import metrics as MT
    from ldr import build_ldr
    return E, MT, build_ldr


def load_model(build_ldr, ckpt, dev):
    """13.1: weights_only=True, then build_ldr(ARCH) and load_state_dict"""
    import torch
    ck = torch.load(ckpt, map_location="cpu", weights_only=True)
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
    model = build_ldr(**ARCH)
    model.load_state_dict(sd, strict=True)
    return model.to(dev).eval(), ck, sd


def kept_frames(gt, r, world):
    """evaluate_xy's rule: frames >= 3 with the ball fully in view (the simulator position)"""
    return [i for i in range(len(gt)) if i >= NC and gt[i, 0] - r >= 0 and gt[i, 0] + r <= world and gt[i, 1] - r >= 0 and gt[i, 1] + r <= world]


def velocities(x, bad=None):
    """v_k = (x[3 + k] - x[2 + k]) / 0.1, k = 1..10; NaN when either frame is NaN or marked bad"""
    v = np.full(K, np.nan)
    for k in range(1, K + 1):
        a, b = 2 + k, 3 + k
        if b < len(x) and np.isfinite(x[a]) and np.isfinite(x[b]) and not (bad is not None and (bad[a] or bad[b])):
            v[k - 1] = (x[b] - x[a]) / DT
    return v


def decode(raw, img_size):
    """uint8 frames (T, S, S, 3) and the model input in [-1, 1] (T, 3, S, S): evaluate_split's decoding and bilinear resize"""
    import imageio.v3 as iio
    import torch
    fr = iio.imread(raw.tobytes(), index=None, format_hint=".mp4")
    ft = torch.from_numpy(fr.astype(np.float32)).permute(0, 3, 1, 2) / 127.5 - 1.0
    if ft.shape[-1] != img_size:
        ft = torch.nn.functional.interpolate(ft, size=(img_size, img_size), mode="bilinear", align_corners=False)
        fr = ((ft + 1) * 127.5).clamp(0, 255).byte().permute(0, 2, 3, 1).numpy()
    return fr, ft


def place(dst, idx, values):
    v = np.asarray(values, float).reshape(-1)
    if len(v) != len(idx):
        raise SystemExit(f"evaluate_xy returned {len(v)} positions for {len(idx)} kept frames")
    dst[idx] = v


def cmd_eval(a):
    import h5py
    import torch
    out = Path(a.out_dir)
    if (out / "l0_meta.json").exists():
        raise SystemExit(f"{out}/l0_meta.json exists: never overwritten")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    commit = subprocess.run(["git", "-C", str(a.ldr_repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if commit != COMMIT:
        raise SystemExit(f"the LDR checkout is at {commit!r}, not {COMMIT}")
    dirty = subprocess.run(["git", "-C", str(a.ldr_repo), "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.strip()
    if dirty:
        raise SystemExit(f"the LDR checkout has changes: {dirty[:200]}")
    E, MT, build_ldr = ldr_modules(a.ldr_repo)
    dev = a.device
    torch.manual_seed(42)
    np.random.seed(42)
    model, ck, sd = load_model(build_ldr, a.ckpt, dev)
    split = json.load(open(a.split))
    if a.max_clips:
        split = [s for s in split if s[2]][: a.max_clips] + [s for s in split if not s[2]][: a.max_clips]
    n = len(split)
    arr = {k: np.full((n, T), np.nan) for k in ("x_pred", "x_gt_read", "x_gt_sim")}
    arr["empty_pred"] = np.zeros((n, T), bool)
    arr["eval_x_vel"] = np.full((n, T - 1), np.nan)
    arr["eval_abs_pos"], arr["eval_rad"] = np.full(n, np.nan), np.full(n, np.nan)
    init_a, a0_eval, skipped = np.full((n, 2), np.nan), np.full((n, 48), np.nan), []
    world = float(MT.WORLD_SCALE)
    with h5py.File(a.eval_data, "r") as f:
        for i, (gk, li, is_id) in enumerate(split):
            try:
                fr, ft = decode(f["video_streams"][gk][li], a.img_size)
                roll = E.gen(model, ft, fr, NC, dev)
                gt = np.array(f["position_streams"][gk][li], dtype=np.float64)
                gt[..., 1] = world - gt[..., 1]
                init = np.array(f["init_streams"][gk][li], dtype=np.float64)
                m = min(len(roll), len(gt))
                ret = MT.evaluate_xy(roll[:m], gt[:m], init, mode="all")
                rad = E.rad_single(roll[:m], gt[:m], float(init[0]))
                gret = MT.evaluate_xy(fr[:m], gt[:m], init, mode="all")
            except Exception as e:  # noqa: BLE001  (evaluate_split skips such clips too)
                skipped.append([gk, int(li), repr(e)[:200]])
                continue
            init_a[i] = init[:2]
            idx = kept_frames(gt[:m], float(init[0]), world)
            place(arr["x_pred"][i], idx, ret["x_pos"])
            place(arr["x_gt_read"][i], idx, gret["x_pos"])
            arr["x_gt_sim"][i, idx] = gt[idx, 0]
            arr["empty_pred"][i] = np.isclose(arr["x_pred"][i], EMPTY_X)
            xv = np.asarray(ret["x_vel"], float).reshape(-1)
            arr["eval_x_vel"][i, : len(xv)] = xv
            arr["eval_abs_pos"][i] = float(ret["abs_x_err_avg"] + ret["abs_y_err_avg"])
            arr["eval_rad"][i] = rad
            with torch.no_grad():
                c = model._enc_seq(ft[None, :NC].to(dev)).reshape(NC, -1).double().cpu().numpy()
            a0_eval[i] = c[2] - 2 * c[1] + c[0]
            if i % 40 == 0:
                print(f"L0 clip {i}/{n} {time.time() - t0:.0f}s", flush=True)
    arr["v_pred_x"] = np.stack([velocities(arr["x_pred"][i], arr["empty_pred"][i]) for i in range(n)])
    arr["v_gt_read_x"] = np.stack([velocities(arr["x_gt_read"][i], np.isclose(arr["x_gt_read"][i], EMPTY_X)) for i in range(n)])
    arr["v_gt_sim_x"] = np.stack([velocities(arr["x_gt_sim"][i]) for i in range(n)])
    is_id = np.array([bool(s[2]) for s in split])
    np.savez(out / "l0_clips.tmp.npz", clip_group=np.array([s[0] for s in split]), clip_index=np.array([int(s[1]) for s in split]), is_id=is_id,
             init=init_a, v_gt_x=init_a[:, 1], **arr)
    os.replace(out / "l0_clips.tmp.npz", out / "l0_clips.npz")
    mean = lambda x: float(np.nanmean(x)) if np.isfinite(x).any() else float("nan")
    summary = {"task": "parabola", "img_size": a.img_size, "n_id": int((is_id & np.isfinite(arr["eval_abs_pos"])).sum()),
               "n_ood": int((~is_id & np.isfinite(arr["eval_abs_pos"])).sum()), "id_pos": round(mean(arr["eval_abs_pos"][is_id]), 4),
               "ood_pos": round(mean(arr["eval_abs_pos"][~is_id]), 4), "id_rad": round(mean(arr["eval_rad"][is_id]), 4), "ood_rad": round(mean(arr["eval_rad"][~is_id]), 4),
               "rule": "evaluate_split's: nanmean of the clips' pos and rad, rounded to 4 places"}
    a0_train = np.zeros((0, 48))
    if a.train_data and a.a0_train_n:
        rows = []
        with h5py.File(a.train_data, "r") as f:
            g = f["video_streams"]
            for gk in sorted(g):
                for li in range(len(g[gk])):
                    if len(rows) >= a.a0_train_n:
                        break
                    _, ft = decode(g[gk][li], a.img_size)
                    with torch.no_grad():
                        c = model._enc_seq(ft[None, :NC].to(dev)).reshape(NC, -1).double().cpu().numpy()
                    rows.append(c[2] - 2 * c[1] + c[0])
        a0_train = np.stack(rows) if rows else a0_train
    kappa = float(torch.nn.functional.softplus(sd["log_kappa"].float()))
    np.savez(out / "l0_a0.npz", a0_raw_eval=a0_eval, a0_raw_train=a0_train, kappa=np.array(kappa))
    gpu = torch.cuda.get_device_name(0) if str(dev).startswith("cuda") and torch.cuda.is_available() else None
    import imageio
    rec = {"what": "LDR L0 (design 3.4, 13.1-13.3): the public checkpoint, per clip, by the driver", "ldr_repo": str(Path(a.ldr_repo).resolve()), "commit": commit,
           "license": "Adobe Research License (noncommercial research only); the LDR code is imported, not copied",
           "code_sha256": {**{p: sha256(Path(a.ldr_repo) / p) for p in ("eval.py", "ldr/metrics.py", "ldr/model.py")}, "ldr_l0.py": sha256(__file__)},
           "arch": ARCH, "ckpt": str(a.ckpt), "ckpt_sha256": sha256(a.ckpt), "ckpt_step": int(ck["step"]) if isinstance(ck, dict) and "step" in ck else None,
           "eval_data": str(a.eval_data), "eval_data_sha256": sha256(a.eval_data), "split": str(a.split), "split_sha256": sha256(a.split),
           "train_data": str(a.train_data) if a.train_data else None, "train_data_sha256": sha256(a.train_data) if a.train_data else None,
           "a0_train_clips": int(len(a0_train)), "img_size": a.img_size, "num_cond": NC, "seed": 42, "device": str(dev), "gpu": gpu, "torch": torch.__version__,
           "imageio": imageio.__version__, "eval_summary": summary, "kappa": kappa, "kappa_shape": "scalar (ldr/model.py log_kappa)", "clips": n, "skipped": skipped,
           "empty_pred_frames": int(arr["empty_pred"].sum()), "max_clips": a.max_clips,
           "velocity": "v_k = (x[3 + k] - x[2 + k]) / 0.1, k = 1..10 (design 13.2)", "utc": now(), "seconds": round(time.time() - t0, 1)}
    write_json(out / "l0_meta.json", rec)
    print(f"L0: {n} clips, skipped {len(skipped)}, {time.time() - t0:.0f}s -> {out}", flush=True)
    return 0


def ols_slope(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 2 or np.var(x[ok]) == 0:
        return None
    return float(np.polyfit(x[ok], y[ok], 1)[0])


def side_values(v, sgn):
    """per clip: the mean of the usable k of v * sign(v_GT), NaN with fewer than MIN_K usable k; and the k = 10 value"""
    s = v * sgn[:, None]
    usable = np.isfinite(s).sum(1)
    m = np.where(usable >= MIN_K, np.nanmean(np.where(np.isfinite(s), s, np.nan), axis=1) if s.size else np.nan, np.nan)
    return m, s[:, -1], usable


def report(z, meta, a0):
    vgt = z["v_gt_x"]
    sgn = np.sign(vgt)
    sides = {"fast": np.abs(vgt) > FAST, "slow": np.abs(vgt) < SLOW, "in_range": (np.abs(vgt) >= SLOW) & (np.abs(vgt) <= FAST)}
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        pred, k10, usable = side_values(z["v_pred_x"], sgn)
        read, _, _ = side_values(z["v_gt_read_x"], sgn)
        sim, _, _ = side_values(z["v_gt_sim_x"], sgn)
    rep = {"rule": "design 3.4, 13.2-13.3: v * sign(v_GT); sides by |init[1]|: fast > 4, slow < 1, in range 1-4; a clip needs >= 3 usable k; a side with fewer "
                   "usable clips than half is 읽지 않음 (화면 밖)", "sides": {}, "V-read-L0": {}}
    ok_read = True
    for s, msk in sides.items():
        g = np.abs(vgt[msk])
        use = msk & np.isfinite(pred)
        use10 = msk & np.isfinite(k10)
        rec = {"clips": int(msk.sum()), "ood_clips": int((msk & ~z["is_id"]).sum()), "usable_clips": int(use.sum()),
               "excluded_fewer_than_3_k": int((msk & ~np.isfinite(pred)).sum()), "k10_clips": int(use10.sum()), "excluded_no_k10": int((msk & ~np.isfinite(k10)).sum()),
               "gt_mean": float(np.mean(g)) if msk.any() else None,
               "pred_mean": float(np.mean(pred[use])) if use.any() else None, "pred_slope": ols_slope(np.abs(vgt[use]), pred[use]) if use.any() else None,
               "pred_k10_mean": float(np.mean(k10[use10])) if use10.any() else None}
        rec["read"] = bool(msk.any() and use.sum() >= 0.5 * msk.sum())
        if s == "fast":
            if not rec["read"]:
                rec["class"] = "읽지 않음 (화면 밖)"
            else:
                gm = float(np.mean(np.abs(vgt[use])))
                pulled = rec["pred_mean"] <= TRAIN_END + PULL_MARGIN and rec["pred_slope"] is not None and rec["pred_slope"] <= 0.3
                follows = rec["pred_mean"] >= gm - FOLLOW_MARGIN and rec["pred_slope"] is not None and rec["pred_slope"] >= 0.5
                rec["class"] = "pulled" if pulled else "follows" if follows else "between"
                rec["class_thresholds"] = {"pulled_mean_max": TRAIN_END + PULL_MARGIN, "pulled_slope_max": 0.3, "follows_mean_min": gm - FOLLOW_MARGIN,
                                           "follows_slope_min": 0.5, "gt_mean_of_usable_clips": gm}
        rep["sides"][s] = rec
        if msk.any():
            ur = msk & np.isfinite(read) & np.isfinite(sim)
            us = msk & np.isfinite(sim)
            d = float(abs(np.mean(read[ur]) - np.mean(sim[ur]))) if ur.any() else None
            sl = ols_slope(sim[ur], read[ur]) if ur.any() else None
            d_init = float(abs(np.mean(sim[us]) - np.mean(np.abs(vgt[us])))) if us.any() else None
            r = {"read_mean": float(np.mean(read[ur])) if ur.any() else None, "sim_mean": float(np.mean(sim[ur])) if ur.any() else None, "abs_diff_read_sim": d,
                 "slope_read_on_sim": sl, "sim_vs_init_abs_diff": d_init}
            r["passed_read"] = bool(d is not None and d <= 0.05 and sl is not None and 0.95 <= sl <= 1.05)
            r["passed_units"] = bool(d_init is not None and d_init <= 0.05)
            r["passed"] = r["passed_read"] and r["passed_units"]
            rep["V-read-L0"][s] = r
            ok_read = ok_read and r["passed"]
    rep["V-read-L0"]["passed"] = bool(ok_read)
    rep["V-read-L0"]["rule"] = ("per side: (3.4) |mean(GT frames read by metrics.py) - mean(simulator velocity)| <= 0.05 and the OLS slope of read on simulator "
                                "in 0.95-1.05; (13.3) |mean(simulator position velocity) - mean(|init[1]|)| <= 0.05; both, else L0 is 읽지 않음 (도구)")
    ood = meta["eval_summary"]["ood_pos"]
    rep["V-L0-sha"] = {"ckpt_sha256": meta["ckpt_sha256"], "eval_data_sha256": meta["eval_data_sha256"], "ood_pos": ood, "authors": AUTHORS_OOD_POS,
                       "within_0.01": bool(ood is not None and np.isfinite(ood) and abs(ood - AUTHORS_OOD_POS) <= 0.01)}
    rep["empty_pred_frames"] = int(z["empty_pred"].sum())
    rep["kappa"] = meta.get("kappa")
    for k in ("a0_raw_eval", "a0_raw_train"):
        x = np.abs(a0[k])
        x = x[np.isfinite(x)]
        rep[f"{k}_abs"] = {"values": int(x.size), "median": float(np.median(x)) if x.size else None, "p90": float(np.percentile(x, 90)) if x.size else None,
                           "share_below_kappa": float(np.mean(x < rep["kappa"])) if x.size and rep["kappa"] is not None else None}
    return rep


def cmd_report(a):
    out = Path(a.out_dir)
    rep = report(np.load(out / "l0_clips.npz"), json.load(open(out / "l0_meta.json")), np.load(out / "l0_a0.npz"))
    rep["utc"], rep["code_sha256"] = now(), sha256(__file__)
    write_json(out / "l0_report.json", rep)
    print(f"L0 report -> {out / 'l0_report.json'}", flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eval")
    e.add_argument("--ckpt", required=True)
    e.add_argument("--eval_data", required=True)
    e.add_argument("--split", required=True)
    e.add_argument("--out_dir", required=True)
    e.add_argument("--train_data", default=None)
    e.add_argument("--a0_train_n", type=int, default=1000)
    e.add_argument("--img_size", type=int, default=256)
    e.add_argument("--device", default="cuda")
    e.add_argument("--ldr_repo", default=str(ROOT / "LDR"))
    e.add_argument("--max_clips", type=int, default=0, help="tests: the first N ID and N OOD clips")
    r = sub.add_parser("report")
    r.add_argument("--out_dir", required=True)
    a = ap.parse_args(argv)
    return cmd_eval(a) if a.cmd == "eval" else cmd_report(a)


if __name__ == "__main__":
    sys.exit(main())
