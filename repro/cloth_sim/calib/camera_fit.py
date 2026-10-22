"""Fit the FleX camera to the checkerboard floor of the ACWM Cloth Move videos.

FleX draws a floor with a checkerboard of 1 world unit per tile (dark tile when floor(x) + floor(z) is even; dark = 0.75 x light). The model below ray-casts the
floor for a camera (position, yaw, pitch; roll 0; vertical fov 45 deg) and is checked against real FleX renders (`verify`). `fit` runs differential evolution on the
tile map of the ACWM background (median of frame 0 over episodes, from acwm_measure.py) with the cloth, balls, sphere and its shadow masked out; `refine` polishes the
result at full resolution. The checkerboard has a symmetry lattice (shifts by (1, 1), (1, -1), (2, 0), (0, 2) give the same floor), so the fit returns a camera up to
that lattice; (1.5, 1.5, 1.5) is the member whose view axis meets the floor next to the origin, where the sphere is.

  python camera_fit.py verify                      (needs pyflex)
  python camera_fit.py fit <calib dir> [seed]      -> <calib dir>/camfit_best_<seed>.json
  python camera_fit.py refine <calib dir>
Result used by cloth_env.py: pos (1.5, 1.5, 1.5), yaw 45 deg, pitch -30.51 deg (the camera looks at the sphere centre (0, 0.25, 0)), floor brightness error 1 grey level.
"""
import json
import os
import sys

import cv2
import numpy as np

F = 2.4142135  # projection matrix [0, 0] = [1, 1] for the 45 deg vertical fov


def rot(angle, axis):
    u = np.asarray(axis, float)
    u = u / np.linalg.norm(u)
    c, s = np.cos(angle), np.sin(angle)
    x, y, z = u
    return np.array([[x*x*(1-c)+c, x*y*(1-c)-z*s, x*z*(1-c)+y*s], [x*y*(1-c)+z*s, y*y*(1-c)+c, y*z*(1-c)-x*s], [x*z*(1-c)-y*s, y*z*(1-c)+x*s, z*z*(1-c)+c]])


def view_rot(yaw, pitch):
    """rotation part of FleX's view matrix for camAngle = (yaw, pitch, 0)"""
    return rot(-yaw, [0, 1, 0]) @ rot(-pitch, [np.cos(-yaw), 0, np.sin(-yaw)])


def dark_mask(pos, yaw, pitch, n=128):
    """(dark tile mask, valid mask) of the floor seen from a camera, n x n pixels"""
    R = view_rot(yaw, pitch)
    c = (np.arange(n) + 0.5) / n * 2 - 1
    ndc_x, ndc_y = np.meshgrid(c, -c)
    d_w = np.stack([ndc_x / F, ndc_y / F, -np.ones_like(ndc_x)], -1) @ R
    t = -pos[1] / np.where(d_w[..., 1] < -1e-6, d_w[..., 1], np.nan)
    hit = pos[None, None, :] + t[..., None] * d_w
    return ((np.floor(hit[..., 0]) + np.floor(hit[..., 2])) % 2 == 0) & np.isfinite(t) & (t > 0), np.isfinite(t) & (t > 0)


def reference(calib):
    ref = cv2.imread(f"{calib}/ind_f0_median.png")
    std = cv2.imread(f"{calib}/ind_f0_std.png", 0)
    dark = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY).astype(float) < 229.0  # light tile 244, dark tile 214
    bad = cv2.dilate((std > 6).astype(np.uint8), np.ones((25, 25), np.uint8))
    cv2.circle(bad, (252, 262), 100, 1, -1)  # sphere and its shadow
    return dark, bad == 0


def main():
    mode = sys.argv[1]
    if mode == "verify":
        os.environ.pop("DISPLAY", None)
        import pyflex

        pyflex.set_screenWidth(512)
        pyflex.set_screenHeight(512)
        pyflex.init(True)
        z0 = np.array([0])
        pyflex.set_scene(29, np.array([50.0, 0.05, 50.0, 2, 2, 1.0, 0.5, 1.0, 0.1, 0.00625, 1, 0, 0.6, 1.0, 0.6], dtype=np.float32), z0, z0, z0, z0, z0, 0)
        rng = np.random.default_rng(0)
        for k in range(6):
            pos = np.array([rng.uniform(-2, 2), rng.uniform(0.6, 3), rng.uniform(-2, 2)])
            yaw, pitch = rng.uniform(-np.pi, np.pi), -rng.uniform(0.3, 1.2)
            pyflex.set_camPos(pos)
            pyflex.set_camAngle(np.array([yaw, pitch, 0.0]))
            pyflex.step()
            g = pyflex.render(draw_objects=0, draw_shadow=0).reshape(512, 512, 4)[..., :3].mean(-1).astype(np.uint8)
            thr, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            m, v = dark_mask(pos, yaw, pitch, 512)
            print(k, "mismatch", round(float(((g < thr) != m)[v].mean()), 4))
        return
    from scipy.optimize import differential_evolution, minimize

    calib = sys.argv[2]
    dark_ref, valid_ref = reference(calib)
    if mode == "fit":
        seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
        n = 64
        dk = cv2.resize(dark_ref.astype(np.uint8), (n, n), interpolation=cv2.INTER_NEAREST).astype(bool)
        vd = cv2.resize(valid_ref.astype(np.uint8), (n, n), interpolation=cv2.INTER_NEAREST).astype(bool)

        def loss(p):
            m, v = dark_mask(np.array(p[:3]), p[3], p[4], n)
            return float(((m != dk) | ~v)[vd].mean())

        r = differential_evolution(loss, [(-4, 4), (0.4, 5.0), (-4, 4), (-np.pi, np.pi), (-1.45, -0.1)], seed=seed, popsize=30, maxiter=250, tol=1e-7, mutation=(0.4, 1.0), recombination=0.8, polish=False)
        print(seed, round(r.fun, 4), np.round(r.x, 3))
        json.dump([(r.fun, r.x.tolist())], open(f"{calib}/camfit_best_{seed}.json", "w"))
    elif mode == "refine":
        def loss(p):
            m, v = dark_mask(np.array(p[:3]), p[3], p[4], 512)
            return float(((m != dark_ref) | ~v)[valid_ref].mean())

        for f in sorted(os.listdir(calib)):
            if f.startswith("camfit_best_"):
                st = json.load(open(f"{calib}/{f}"))[0][1]
                r = minimize(loss, st, method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-7, maxiter=1500, initial_simplex=np.array(st) + np.vstack([np.zeros(5), np.diag([0.02, 0.02, 0.02, 0.003, 0.003])])))
                print(f, round(r.fun, 5), np.round(r.x, 4), "yaw deg", round(np.degrees(r.x[3]), 2), "pitch deg", round(np.degrees(r.x[4]), 2))


if __name__ == "__main__":
    main()
