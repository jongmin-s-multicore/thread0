"""Checks of water_sim from the .meta json of a data folder (design 5, 10.3, 12, 16, 17, 22): V-amount, V-pour, V-mask, plus a view sheet for V-view.
usage: python check_water.py <data root> <out dir> [--split_kind dec]   (needs numpy, Pillow; ffmpeg for the sheet)

V-amount: n_pour = 13 * 13 * layers, and the mean water_px of frame 0 rises with the amount.
V-pour (17), per amount, per episode: line 1 = the poured particles at raw frame 60 > 20 % of n_pour; line 2 = at raw frame 64 the water outside both vessels at
y <= 1.92 ("spilled") < 5 % of n_pour. An amount passes when each line holds in >= 90 % of its episodes.
V-mask (22): (1) the total screen water pixels: the mean over episodes at raw frame 3 and at frame 60 rises with the amount, and its correlation with n_pour
over the amounts is >= 0.9 at both frames; (2) per amount the correlation of box_px with poured over the frames 0-64 >= 0.9. The cup's correlation (cup_px with
in_cup) is narrative. Every share outside both vessels at frames 60 and 64 is narrative.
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


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1]) if len(a) > 1 and np.std(a) > 0 and np.std(b) > 0 else float("nan")


def check_amount(recs):
    got = [r["poured"][FRAME_END] > 0.2 * r["n_pour"] for r in recs]
    dry = [r["spilled"][64] < 0.05 * r["n_pour"] for r in recs]
    poured = np.array([r["poured"][FRAME_END] / r["n_pour"] for r in recs])
    spilled = np.array([r["spilled"][64] / r["n_pour"] for r in recs])
    outside = {f: float(np.median([(r["spilled"][f] + r["in_air"][f]) / r["n_pour"] for r in recs])) for f in (FRAME_END, 64)}
    cat = lambda k: np.concatenate([r[k][:65] for r in recs])  # noqa: E731
    return dict(episodes=len(recs), n_pour=sorted({r["n_pour"] for r in recs}), px0=float(np.mean([r["water_px"][0] for r in recs])),
                px3=float(np.mean([r["water_px"][3] for r in recs])), px60=float(np.mean([r["water_px"][FRAME_END] for r in recs])),
                line1_share=float(np.mean(got)), line2_share=float(np.mean(dry)), both_share=float(np.mean([a and b for a, b in zip(got, dry)])),
                poured_median=float(np.median(poured)), spilled_median=float(np.median(spilled)), outside_median_f60=outside[FRAME_END], outside_median_f64=outside[64],
                box_out_max=int(max(r["box_out"][FRAME_END] for r in recs)), corr_cup=corr(cat("cup_px"), cat("in_cup")), corr_box=corr(cat("box_px"), cat("poured")))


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
    order = sorted(res)
    px0 = [res[a]["px0"] for a in order]
    n_pour = [res[a]["n_pour"][0] for a in order]
    total = {f: dict(rises=bool(all(np.diff([res[a][f"px{f}"] for a in order]) > 0)), corr=corr([res[a][f"px{f}"] for a in order], n_pour)) for f in (3, 60)}
    verdict = dict(V_amount=bool(all(len(res[a]["n_pour"]) == 1 and res[a]["n_pour"][0] == 169 * round(int(a[1:]) / 100 * 12) for a in res) and all(np.diff(px0) > 0)),
                   V_pour={a: bool(res[a]["line1_share"] >= 0.9 and res[a]["line2_share"] >= 0.9) for a in res},
                   V_mask_total={f"frame{f}": bool(t["rises"] and t["corr"] >= 0.9) for f, t in total.items()},
                   V_mask_box={a: bool(res[a]["corr_box"] >= 0.9) for a in res})
    with open(os.path.join(args.out, "check.json"), "w") as f:
        json.dump(dict(per_amount=res, total=total, verdict=verdict), f, indent=1)
    for a in res:
        r = res[a]
        print(f"{a}: n {r['episodes']}, px0 {r['px0']:.0f}, line1 {r['line1_share']:.2f}, line2 {r['line2_share']:.2f}, poured med {r['poured_median']:.2f}, "
              f"spilled med {r['spilled_median']:.3f}, outside f60 {r['outside_median_f60']:.3f} f64 {r['outside_median_f64']:.3f}, box_out max {r['box_out_max']}, "
              f"corr cup {r['corr_cup']:.3f} box {r['corr_box']:.3f}")
    print("total", total)
    print("verdict", verdict)


if __name__ == "__main__":
    main()
