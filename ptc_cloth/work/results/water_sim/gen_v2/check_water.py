"""Checks of water_sim from the .meta json of a data folder (design 5, 10.3, 12): V-amount, V-pour, V-mask, plus a view sheet for V-view.
usage: python check_water.py <data root> <out dir> [--split_kind dec]   (needs numpy, Pillow; ffmpeg for the sheet)

V-amount: n_pour = 13 * 13 * layers, and the mean water_px of frame 0 rises with the amount.
V-pour: per amount, the share of episodes where the poured particles reach 20 % of n_pour by raw frame 60 (model step 12) >= 0.90, and the median share settled outside
both vessels at frame 64 < 0.05. check.json also reports every share outside both vessels (settled + in the air) at frames 60 and 64 and its verdict.
V-mask: per amount, for the cup (cup_px against in_cup) and the box (box_px against poured), the correlation over the frames of the
episodes pooled >= 0.9.
It writes <out>/check.json and <out>/view_<amount>.png (frames 0, 20, 40, 60 of the first four episodes)."""
import argparse
import glob
import json
import os
import subprocess

import numpy as np

FRAME_END = 60


def load(split_dir):
    return [json.load(open(f)) for f in sorted(glob.glob(os.path.join(split_dir, ".meta", "episode_*.json")))]


def check_amount(recs):
    n_pour = {r["n_pour"] for r in recs}
    poured = np.array([r["poured"][FRAME_END] / r["n_pour"] for r in recs])
    spilled = np.array([r["spilled"][64] / r["n_pour"] for r in recs])
    outside = {f: float(np.median([(r["spilled"][f] + r["in_air"][f]) / r["n_pour"] for r in recs])) for f in (FRAME_END, 64)}
    cup_px = np.concatenate([r["cup_px"][:65] for r in recs])
    box_px = np.concatenate([r["box_px"][:65] for r in recs])
    cup_n = np.concatenate([r["in_cup"][:65] for r in recs])
    box_n = np.concatenate([r["poured"][:65] for r in recs])
    corr = lambda a, b: float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 0 and np.std(b) > 0 else float("nan")  # noqa: E731
    return dict(episodes=len(recs), n_pour=sorted(n_pour), px0=float(np.mean([r["water_px"][0] for r in recs])),
                pour_share_20=float(np.mean(poured >= 0.2)), poured_median=float(np.median(poured)), spilled_median=float(np.median(spilled)), outside_median_f60=outside[FRAME_END], outside_median_f64=outside[64],
                box_out_max=int(max(r["box_out"][FRAME_END] for r in recs)), corr_cup=corr(cup_px, cup_n), corr_box=corr(box_px, box_n))


def view_sheet(split_dir, path, ffmpeg):
    from PIL import Image  # noqa: PLC0415
    rows = []
    for i in range(4):
        mp4 = os.path.join(split_dir, f"episode_{i:05d}.mp4")
        if not os.path.exists(mp4):
            break
        raw = subprocess.run([ffmpeg, "-loglevel", "error", "-i", mp4, "-vf", "select='eq(n,0)+eq(n,20)+eq(n,40)+eq(n,60)'", "-vsync", "0", "-f", "rawvideo",
                              "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
        fr = np.frombuffer(raw, np.uint8).reshape(-1, 512, 512, 3)
        rows.append(np.concatenate(list(fr), 1))
    if rows:
        img = Image.fromarray(np.concatenate(rows, 0))
        img.resize((img.width // 2, img.height // 2)).save(path)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("out")
    ap.add_argument("--split_kind", default="dec")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    res = {}
    for d in sorted(glob.glob(os.path.join(args.root, f"a*_{args.split_kind}"))):
        amount = os.path.basename(d).split("_")[0]
        recs = load(d)
        if recs:
            res[amount] = check_amount(recs)
            view_sheet(d, os.path.join(args.out, f"view_{amount}.png"), os.environ.get("FFMPEG", "ffmpeg"))
    px = [res[a]["px0"] for a in sorted(res)]
    verdict = dict(V_amount=bool(all(len(res[a]["n_pour"]) == 1 and res[a]["n_pour"][0] == 169 * round(int(a[1:]) / 100 * 12) for a in res) and all(np.diff(px) > 0)),
                   V_pour={a: bool(res[a]["pour_share_20"] >= 0.9 and res[a]["spilled_median"] < 0.05) for a in res},
                   V_pour_all_outside_f60={a: bool(res[a]["pour_share_20"] >= 0.9 and res[a]["outside_median_f60"] < 0.05) for a in res},
                   V_mask={a: bool(res[a]["corr_cup"] >= 0.9 and res[a]["corr_box"] >= 0.9) for a in res})
    with open(os.path.join(args.out, "check.json"), "w") as f:
        json.dump(dict(per_amount=res, verdict=verdict), f, indent=1)
    for a in res:
        r = res[a]
        print(f"{a}: n {r['episodes']}, px0 {r['px0']:.0f}, poured>=20% {r['pour_share_20']:.2f}, poured med {r['poured_median']:.2f}, spilled med {r['spilled_median']:.3f}, outside f60 {r['outside_median_f60']:.3f} f64 {r['outside_median_f64']:.3f}, "
              f"box_out max {r['box_out_max']}, corr cup {r['corr_cup']:.3f} box {r['corr_box']:.3f}")
    print("verdict", verdict)


if __name__ == "__main__":
    main()
