"""Rollout videos GT | DINO-WM | DINOv2+LeHami A | DINOv2+LeHami B | LeWM | LeWM+LeHami A | LeWM+LeHami B on PhyWorld parabola eval videos (request of Lab: LeHami
from the user, 2026-11-28; seven panels 2026-11-29, the user's "DINOv2에 LeHami 붙인 실험 결과로 ... 영상도 다시 만들어" through Lab: LeHami; Coder). CPU only; the
stored evaluation files are only read, no model is run.

Panels (224 px, butted, a small black box with a white name in the top-left corner, results/camera_motion/single_to_moving_videos.py label_box; no title or caption):
  GT        the real frames of data_ssd/lewm_phyworld/parabola_eval.h5 (pixels, 32 frames per video; the file eval_lehami.py reads).
  DINO-WM   results/phyworld/main/eval_step60000.npz stats_rollout (decoder frames, 224 px): area, cx, cy of the red mask. Context: real frames 0-2; from frame 3 a red
            disc at (cx, cy) with radius sqrt(area / pi) px; no disc where the predicted mask is empty (area 0).
  LeWM      results/lewm_phyworld/eval/eval_weights_epoch_10.npz (run1) xy_mlp_rollout, r_ridge_rollout (world units). Context: real frames 0-2; from frame 3 a disc.
  DINOv2+LeHami A, B  K6 with the patch-mean input (LeHami on DINO-WM's frozen DINOv2, the mean of its patch tokens): runs/lehami_phyworld/k6_mean_arm{A,B}_s0/
            eval_step61170/eval_step61170.npz, the same keys. Context: real frames 0-3; from frame 4 a disc.
  LeWM+LeHami A, B  (named "LeHami A, B" before 2026-11-29) runs/lehami_phyworld/k2_arm{A,B}_s0/eval_step61170/eval_step61170.npz, the same keys. Context: real
            frames 0-3; from frame 4 a disc.
  A disc: white background (the PhyWorld background, 255), red (253, 0, 0) as the real ball, anti-aliased. World -> pixel: x_px = a_x x + b_x, y_px = a_y y + b_y and
  r_px = k_r r, fitted here on the GT frames (red-mask centroid and area against positions and the true radius, frames whose mask does not touch the border); the fit
  residuals are written to videos.json and the README.
Labels (2026-11-28 second version, the user's request through Lab: LeHami): the GT panel reads "GT · InD" / "GT · OoD slow" / "GT · OoD fast" and the true horizontal
  velocity "v 5.60" (params, world units / s); a model panel has its name and, on a second line of the same box, the horizontal velocity of that frame:
  from the first predicted frame on, v(t) = (x(t) - x(t-1)) * 10 fps (world units / s, the evaluation's definition) with x the panel's own positions: LeWM and
  LeHami the xy_mlp_rollout readout (the frame before the first predicted one is the context frame's readout, as stored), DINO-WM the decoder centroid / a_x
  (a_x from DINO-WM's real-frame fit; the frame before the first predicted one is the encoder -> decoder frame 2, as make_report.py). As in the evaluation, a
  velocity is shown only where the real ball is wholly inside the image at t and t - 1 (DINO-WM's real-frame mask: area > 0 and no border contact, the "ins" of
  report_lehami.py); DINO-WM also needs a non-empty predicted mask without border contact at t and t - 1. Elsewhere "v -" (also where the disc is not drawn). In the context frames the true velocity of the real
  frame, (positions x(t) - x(t-1)) * 10, and at frame 0 the true velocity of params. The middle dot is drawn as a small disc (the Hershey font has no "·").
Border (2026-11-28 third version, the user's "잘 나온 결과는 테두리로 강조" through Lab: LeHami; a rule, not a choice by eye): per video, the model panel whose
  predicted ball centre is nearest to the GT ball centre on average gets a 3 px border (#1f6f78) inside the panel for the whole video. The mean pixel distance
  is taken over the frames 4-31 (every model predicts) where the real ball is wholly inside the image (DINO-WM's real-frame mask, as for the velocity) and
  that model's ball is drawn (DINO-WM: non-empty predicted mask; LeWM, LeHami: the disc not wholly outside the panel). GT centre = the calibrated positions
  (a_x x + b_x, a_y y + b_y); model centres = the drawn disc centres. Equal means (exactly) -> all of them. The means are in videos.json (best_panel).
--half_speed: also writes every video at half speed to <out>/half_speed/ (each frame twice at 10 fps, the hold 2 s), the same names.
Videos: in each velocity group (ID, slow, fast) of the radius-ID videos (make_report.groups: radius 0.7-1.5, velocity slow < 1 <= ID <= 4 < fast), the video whose true
  velocity is nearest to the 25 / 50 / 75 % quantile (np.quantile, linear; ties: the lowest index) -> <group>_<q>_v<index>.mp4; and grid_50.mp4, the three 50 % videos
  stacked (ID, slow, fast). 32 frames at 10 fps (the data's), then the last frame held 1 s.
usage: CUDA_VISIBLE_DEVICES= le-wm/.venv/bin/python -I results/lehami_phyworld/videos/make_videos.py [--out results/lehami_phyworld/videos]
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

import cv2
import h5py
import numpy as np

ROOT = os.environ["DINO_WORK"]
H5 = os.path.join(ROOT, "data_ssd/lewm_phyworld/parabola_eval.h5")
DINO = os.path.join(ROOT, "results/phyworld/main/eval_step60000.npz")
LEWM = os.path.join(ROOT, "results/lewm_phyworld/eval/eval_weights_epoch_10.npz")
LEHAMI = {f"LeWM+LeHami {a}": os.path.join(ROOT, f"runs/lehami_phyworld/k2_arm{a}_s0/eval_step61170/eval_step61170.npz") for a in ("A", "B")}
K6 = {f"DINOv2+LeHami {a}": os.path.join(ROOT, f"runs/lehami_phyworld/k6_mean_arm{a}_s0/eval_step61170/eval_step61170.npz") for a in ("A", "B")}
T, PX, FPS, HOLD = 32, 224, 10, 10
RED, WHITE = (253, 0, 0), 255
START = {"DINO-WM": 3, "DINOv2+LeHami A": 4, "DINOv2+LeHami B": 4, "LeWM": 3, "LeWM+LeHami A": 4, "LeWM+LeHami B": 4}   # the panel order after GT
QS = (25, 50, 75)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def label_box(img, lines):
    """black box with white text in the top-left corner (the formula of results/camera_motion/single_to_moving_videos.py label_box), one line per item of
    `lines`; a line is a list of words joined by a small drawn middle dot"""
    img = np.ascontiguousarray(img).copy()
    ph = img.shape[0]
    scale, thick, pad = ph / 500, max(1, round(ph / 224)), max(2, round(ph / 112))
    font = cv2.FONT_HERSHEY_SIMPLEX
    lines = [ln if isinstance(ln, (list, tuple)) else [ln] for ln in ([lines] if isinstance(lines, str) else lines)]
    (sw, _), _ = cv2.getTextSize(" ", font, scale, thick)
    (_, th), base = cv2.getTextSize("Hg", font, scale, thick)
    dot = 2 * sw + 2
    widths = [sum(cv2.getTextSize(w, font, scale, thick)[0][0] for w in ln) + dot * (len(ln) - 1) for ln in lines]
    lh = th + base + pad
    cv2.rectangle(img, (0, 0), (max(widths) + 2 * pad, len(lines) * lh + pad), (0, 0, 0), -1)
    for i, ln in enumerate(lines):
        x, y = pad, pad + th + i * lh
        for j, w in enumerate(ln):
            if j:
                cv2.circle(img, (x + dot // 2, y - th // 2), max(1, thick), (255, 255, 255), -1, cv2.LINE_AA)
                x += dot
            cv2.putText(img, w, (x, y), font, scale, (255, 255, 255), thick, cv2.LINE_AA)
            x += cv2.getTextSize(w, font, scale, thick)[0][0]
    return img


def vtext(v):
    return "v -" if v is None or not np.isfinite(v) else f"v {v:.2f}"


def visible(cx, cy, r):
    return bool(np.isfinite(cx) and np.isfinite(cy) and np.isfinite(r) and r > 0 and cx + r > 0 and cx - r < PX and cy + r > 0 and cy - r < PX)


def red_mask(fr):
    f = fr.astype(np.int16)
    return (f[..., 0] > 150) & (f[..., 1] < 100) & (f[..., 2] < 100)


def calibrate(pix, pos, radius):
    """fit world -> pixel on the GT frames: centroid of the red mask against positions (frames whose mask has >= 6 pixels and does not touch the border)"""
    cx, cy, area, ok = [], [], [], []
    for i in range(0, len(pix), 2048):
        m = red_mask(pix[i: i + 2048])
        a = m.sum((1, 2))
        yy, xx = np.mgrid[:PX, :PX]
        with np.errstate(all="ignore"):
            cx.append((m * xx).sum((1, 2)) / a)
            cy.append((m * yy).sum((1, 2)) / a)
        edge = m[:, 0].any(1) | m[:, -1].any(1) | m[:, :, 0].any(1) | m[:, :, -1].any(1)
        area.append(a)
        ok.append((a >= 6) & ~edge)
    cx, cy, area, ok = (np.concatenate(v) for v in (cx, cy, area, ok))
    X, Y = pos[..., 0].ravel(), pos[..., 1].ravel()
    ax, bx = np.polyfit(X[ok], cx[ok], 1)
    ay, by = np.polyfit(Y[ok], cy[ok], 1)
    rr = np.repeat(radius, T)
    k_r = float(np.median(np.sqrt(area[ok] / np.pi) / rr[ok]))
    rx, ry = cx[ok] - (ax * X[ok] + bx), cy[ok] - (ay * Y[ok] + by)
    return {"a_x": float(ax), "b_x": float(bx), "a_y": float(ay), "b_y": float(by), "k_r": k_r, "frames_used": int(ok.sum()),
            "residual_px": {"x_rms": float(np.sqrt((rx ** 2).mean())), "y_rms": float(np.sqrt((ry ** 2).mean())), "x_max_abs": float(np.abs(rx).max()), "y_max_abs": float(np.abs(ry).max())},
            "radius_ratio_rms": float(np.sqrt(((np.sqrt(area[ok] / np.pi) / (k_r * rr[ok]) - 1) ** 2).mean()))}


def disc(cx, cy, r):
    img = np.full((PX, PX, 3), WHITE, np.uint8)
    if np.isfinite(cx) and np.isfinite(cy) and np.isfinite(r) and r > 0:
        s = 4  # sub-pixel position (cv2 shift)
        cv2.circle(img, (int(round(cx * 2 ** s)), int(round(cy * 2 ** s))), int(round(r * 2 ** s)), RED, -1, cv2.LINE_AA, s)
    return img


def select(params):
    r, v = params[:, 0].round(4), params[:, 1].round(4)
    rid = (r >= 0.7) & (r <= 1.5)
    grp = np.where(v < 1.0, "slow", np.where(v > 4.0, "fast", "id"))
    out = {}
    for g in ("id", "slow", "fast"):
        idx = np.where(rid & (grp == g))[0]
        for q in QS:
            target = np.quantile(params[idx, 1], q / 100)
            d = np.abs(params[idx, 1] - target)
            j = idx[np.flatnonzero(d == d.min())[0]]
            out[(g, q)] = {"video": int(j), "velocity": float(params[j, 1]), "radius": float(params[j, 0]), "quantile_value": float(target), "group_videos": int(len(idx))}
    return out


GROUP_TEXT = {"id": "InD", "slow": "OoD slow", "fast": "OoD fast"}


def velocities(v, M, cal, pos, params):
    """per panel the horizontal velocity of every frame (world units / s), None where it is not shown (the evaluation's masks)"""
    ins = M["inside"][v]
    true = np.empty(T)
    true[0] = params[v, 1]
    true[1:] = np.diff(pos[v, :, 0]) * 10
    out = {}
    for name, st in START.items():
        vel = [float(true[t]) for t in range(st)]
        if name == "DINO-WM":
            d = M["dino"][v]
            a = d[:, 0]
            rc = M["dino_recon"][v, st - 1]
            prev_cx, prev_ok = rc[1], bool(ins[st - 1] and rc[0] > 0 and rc[3] == 0)
            for t in range(st, T):
                ok = bool(ins[t] and np.isfinite(a[t]) and a[t] > 0 and d[t, 3] == 0)
                vel.append(float((d[t, 1] - prev_cx) / M["dino_ax"] * 10) if ok and prev_ok else None)
                prev_cx, prev_ok = d[t, 1], ok
        else:
            xy, rw = M[name]["xy"][v], M[name]["r"][v, :, 0]
            for t in range(st, T):
                shown = visible(cal["a_x"] * xy[t, 0] + cal["b_x"], cal["a_y"] * xy[t, 1] + cal["b_y"], cal["k_r"] * rw[t])
                vel.append(float((xy[t, 0] - xy[t - 1, 0]) * 10) if shown and ins[t] and ins[t - 1] else None)
        out[name] = vel
    return out


BORDER, BORDER_PX = (31, 111, 120), 3   # #1f6f78
BEST_FRAMES = range(4, T)


def centres(v, M, cal):
    """the drawn disc centre (px) of every model and frame, NaN where no disc is drawn"""
    out = {}
    for name, st in START.items():
        c = np.full((T, 2), np.nan)
        for t in range(st, T):
            if name == "DINO-WM":
                a = M["dino"][v, t, 0]
                if np.isfinite(a) and a > 0:
                    c[t] = M["dino"][v, t, 1:3]
            else:
                xy, rw = M[name]["xy"][v, t], M[name]["r"][v, t, 0]
                cx, cy, r = cal["a_x"] * xy[0] + cal["b_x"], cal["a_y"] * xy[1] + cal["b_y"], cal["k_r"] * rw
                if visible(cx, cy, r):
                    c[t] = (cx, cy)
        out[name] = c
    return out


def best_panel(v, M, cal, pos):
    """the model(s) with the smallest mean centre distance to GT over frames 4-31 with the real ball wholly inside and that model's disc drawn"""
    gt = np.stack([cal["a_x"] * pos[v, :, 0] + cal["b_x"], cal["a_y"] * pos[v, :, 1] + cal["b_y"]], 1)
    ins = M["inside"][v]
    C = centres(v, M, cal)
    mean, frames = {}, {}
    for name, c in C.items():
        ts = [t for t in BEST_FRAMES if ins[t] and np.isfinite(c[t]).all()]
        frames[name] = len(ts)
        mean[name] = float(np.mean([np.hypot(*(c[t] - gt[t])) for t in ts])) if ts else None
    have = {k: x for k, x in mean.items() if x is not None}
    lo = min(have.values()) if have else None
    best = sorted(k for k, x in have.items() if x == lo)
    return {"best": best, "mean_distance_px": mean, "frames_used": frames}


def border(img):
    img = img.copy()
    b = BORDER_PX
    img[:b], img[-b:], img[:, :b], img[:, -b:] = BORDER, BORDER, BORDER, BORDER
    return img


def panels(v, gt, M, cal, group, pos, params, best=()):
    """the 32 rows (5 panels each) of one video"""
    frames, missing = [], {k: 0 for k in START}
    vel = velocities(v, M, cal, pos, params)
    gt_label = [["GT", GROUP_TEXT[group], vtext(params[v, 1])]]
    for t in range(T):
        row = [label_box(gt[t], gt_label)]
        for name in START:
            if t < START[name]:
                img = gt[t]
            elif name == "DINO-WM":
                a, cx, cy = M["dino"][v, t, 0], M["dino"][v, t, 1], M["dino"][v, t, 2]
                r = np.sqrt(a / np.pi) if np.isfinite(a) and a > 0 else np.nan
                img = disc(cx, cy, r)
                missing[name] += int(not np.isfinite(r))
            else:
                xy, rw = M[name]["xy"][v, t], M[name]["r"][v, t, 0]
                img = disc(cal["a_x"] * xy[0] + cal["b_x"], cal["a_y"] * xy[1] + cal["b_y"], cal["k_r"] * rw)
                missing[name] += int(not (np.isfinite(xy).all() and np.isfinite(rw) and rw > 0))
            if name in best:
                img = border(img)
            row.append(label_box(img, [name, vtext(vel[name][t])]))
        frames.append(np.concatenate(row, 1))
    return frames, missing, vel


def write_mp4(frames, path, repeat=1):
    """frames at FPS, each written `repeat` times (2 = half speed), then the last frame held HOLD * repeat frames"""
    if os.path.exists(path):
        os.replace(path, path + ".prev")   # the earlier version is kept next to it until the new one is written
    H, W = frames[0].shape[:2]
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "16",
           "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart", path]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames + [frames[-1]] * HOLD:
        for _ in range(repeat):
            p.stdin.write(np.ascontiguousarray(f).tobytes())
    p.stdin.close()
    if p.wait():
        raise SystemExit(f"ffmpeg failed for {path}")
    if os.path.exists(path + ".prev"):
        os.remove(path + ".prev")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(ROOT, "results/lehami_phyworld/videos"))
    ap.add_argument("--half_speed", action="store_true", help="also write the videos at half speed to <out>/half_speed/")
    a = ap.parse_args(argv)
    t0 = time.time()
    ins = [H5, DINO, LEWM, *K6.values(), *LEHAMI.values()]
    E = np.load(LEWM)
    params, pos = E["params"], E["positions"]
    D = np.load(DINO)
    for p in [DINO, *K6.values(), *LEHAMI.values()]:
        assert np.array_equal(np.load(p)["params"], params), f"{p}: other eval videos"
    sr = D["stats_real"].astype(np.float64)
    inside = (sr[..., 0] > 0) & (sr[..., 3] == 0)
    dino_ax = float(np.polyfit(pos[..., 0][inside], sr[..., 1][inside], 1)[0])
    M = {"inside": inside, "dino": D["stats_rollout"].astype(np.float64), "dino_recon": D["stats_recon"].astype(np.float64), "dino_ax": dino_ax, "LeWM": {"xy": E["xy_mlp_rollout"].astype(np.float64), "r": E["r_ridge_rollout"].astype(np.float64)}}
    for name, p in {**K6, **LEHAMI}.items():
        z = np.load(p)
        M[name] = {"xy": z["xy_mlp_rollout"].astype(np.float64), "r": z["r_ridge_rollout"].astype(np.float64)}
    with h5py.File(H5, "r") as f:
        pix = f["pixels"]
        assert pix.shape[0] == len(params) * T
        cal = calibrate(pix[:], pos, params[:, 0])
        sel = select(params)
        written, rows = {}, {}
        for (g, q), s in sel.items():
            v = s["video"]
            gt = pix[v * T: (v + 1) * T]
            bp = best_panel(v, M, cal, pos)
            frames, missing, vel = panels(v, gt, M, cal, g, pos, params, best=bp["best"])
            name = f"{g}_{q}_v{v}.mp4"
            write_mp4(frames, os.path.join(a.out, name))
            if a.half_speed:
                os.makedirs(os.path.join(a.out, "half_speed"), exist_ok=True)
                write_mp4(frames, os.path.join(a.out, "half_speed", name), repeat=2)
            written[name] = {**s, "best_panel": bp, "frames_without_disc": missing, "velocity_labels": vel}
            if q == 50:
                rows[g] = frames
        grid = [np.concatenate([rows[g][t] for g in ("id", "slow", "fast")], 0) for t in range(T)]
        write_mp4(grid, os.path.join(a.out, "grid_50.mp4"))
        if a.half_speed:
            write_mp4(grid, os.path.join(a.out, "half_speed", "grid_50.mp4"), repeat=2)
    dino_cal = {}
    sr = D["stats_real"].astype(np.float64)
    inside = (sr[..., 0] > 0) & (sr[..., 3] == 0)
    dino_cal["a_x"], dino_cal["b_x"] = (float(c) for c in np.polyfit(pos[..., 0][inside], sr[..., 1][inside], 1))
    dino_cal["a_y"], dino_cal["b_y"] = (float(c) for c in np.polyfit(pos[..., 1][inside], sr[..., 2][inside], 1))
    rec = {"made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "calibration_gt_frames": cal, "dino_wm_real_frame_fit": dino_cal, "start_frame": START, "border": {"color": "#1f6f78", "px": BORDER_PX, "frames": [BEST_FRAMES.start, BEST_FRAMES.stop - 1]},
           "half_speed": bool(a.half_speed),
           "videos": written, "grid_50": [sel[(g, 50)]["video"] for g in ("id", "slow", "fast")], "fps": FPS, "frames": T, "hold_frames": HOLD,
           "inputs_sha256": {p: sha256(p) for p in ins}, "script_sha256": sha256(os.path.abspath(__file__)), "seconds": round(time.time() - t0, 1)}
    with open(os.path.join(a.out, "videos.json"), "w") as f:
        json.dump(rec, f, indent=1)
    print(json.dumps({"calibration": cal, "dino_real_fit": dino_cal, "videos": list(written)}, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
