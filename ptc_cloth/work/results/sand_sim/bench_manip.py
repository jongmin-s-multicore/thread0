"""sand_sim estimate (Coder0, 2026-12-08): the GranularManip scene (yz_GranularManip, scene 18) in the patched PyFleX copy tools/pyflex_sand. A bench only.
Per case (scale of the sand box): scene_params [scale, -scale/2, 0, -scale/2, 1, 1, radius] (the box centred on the origin), settle 60 steps, one episode of
64 control steps; each step moves a box pusher (half edges 0.05 x 0.9 x 0.4, centre height 0.9, y-rotation fixed per push) and runs one pyflex.step, then
renders 224 x 224. Writes the particle number, the seconds of the episode and of the settle, and the sand pixels (the sand colour (0.805, 0.702, 0.401):
HSV hue 12-32, saturation 70-200, value > 80 on RGB) of the first and last frame, plus the two frames as PNG. A GPU is needed (EGL).
usage: PYTHONPATH=$DINO_WORK/tools/pyflex_sand/PyFleX/bindings/build PYFLEXROOT=$DINO_WORK/tools/pyflex_sand/PyFleX python bench_manip.py --out <dir>
"""
import argparse
import json
import os
import time

import cv2
import numpy as np
import pyflex


def sand_px(rgb):
    hsv = cv2.cvtColor(np.asarray(rgb, np.uint8), cv2.COLOR_RGB2HSV)
    return int(((hsv[..., 0] >= 12) & (hsv[..., 0] <= 32) & (hsv[..., 1] >= 70) & (hsv[..., 1] <= 200) & (hsv[..., 2] > 80)).sum())


def frame(w):
    return np.asarray(pyflex.render(render_depth=True)).reshape(w, w, 5)[..., :3].astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--scales", default="1.19,1.5,2.16")
    ap.add_argument("--radius", type=float, default=0.075)
    ap.add_argument("--steps", type=int, default=64)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if os.path.exists(os.path.join(a.out, "bench.json")):
        raise SystemExit("bench.json exists")
    W = 224
    pyflex.set_screenWidth(W)
    pyflex.set_screenHeight(W)
    pyflex.set_light_dir(np.array([0.1, 5.0, 0.1]))
    pyflex.set_light_fov(70.0)
    pyflex.init(True)
    res = {"radius": a.radius, "steps": a.steps, "cases": {}}
    for scale in [float(x) for x in a.scales.split(",")]:
        t0 = time.time()
        pyflex.set_scene(18, np.array([scale, -scale / 2, 0.0, -scale / 2, 1.0, 1.0, a.radius], np.float32))
        pyflex.set_camPos(np.array([4.5, 5.5, 4.5]))
        pyflex.set_camAngle(np.array([np.deg2rad(45.0), -np.deg2rad(40.0), 0.0]))
        half = np.array([0.05, 0.9, 0.4])
        quat = np.array([0.0, 0.0, 0.0, 1.0])
        pyflex.add_box(half, np.array([3.0, 0.9, 0.0]), quat, 0, np.ones(3) * 0.6)
        for _ in range(60):
            pyflex.step()
        t_settle = time.time() - t0
        first = frame(W)
        t1 = time.time()
        rng = np.random.default_rng(0)
        for push in range(4):
            ang = rng.uniform(0, 2 * np.pi)
            q = np.array([0.0, np.sin(-ang / 2), 0.0, np.cos(-ang / 2)])
            prev = np.array([1.8 * np.cos(ang), 0.9, 1.8 * np.sin(ang)])
            for i in range(a.steps // 4):
                d = 1.8 - 0.15 * (i + 1)
                cur = np.array([d * np.cos(ang), 0.9, d * np.sin(ang)])
                states = np.zeros((1, 14))
                states[0, :3], states[0, 3:6], states[0, 6:10], states[0, 10:] = cur, prev, q, q
                pyflex.set_shape_states(states)
                pyflex.step()
                last = frame(W)
                prev = cur
        t_ep = time.time() - t1
        n = int(pyflex.get_n_particles())
        res["cases"][str(scale)] = {"particles": n, "settle_s": round(t_settle, 2), "episode_s": round(t_ep, 2), "sand_px_first": sand_px(first), "sand_px_last": sand_px(last)}
        cv2.imwrite(os.path.join(a.out, f"scale{scale}_first.png"), first[..., ::-1])
        cv2.imwrite(os.path.join(a.out, f"scale{scale}_last.png"), last[..., ::-1])
        print(scale, res["cases"][str(scale)], flush=True)
    json.dump(res, open(os.path.join(a.out, "bench.json"), "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
