"""Fit the white sphere (x, z, radius, resting on the floor) to the ACWM background with FleX renders (camera and light as in cloth_env.py).
Image: median of frame 0 of the small-cloth episodes (acwm_measure.py), pixels that move between episodes masked out.
  python sphere_fit.py <calib dir>      (needs the patched pyflex build)
Result: centre (0, 0.25, 0), radius 0.25 (loss 0.7 grey levels)."""
import os
import sys

import cv2
import numpy as np

os.environ.pop("DISPLAY", None)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pyflex  # noqa: E402
from cloth_env import CAM_PITCH, CAM_POS, CAM_YAW, LIGHT_FOV  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

calib = sys.argv[1]
pyflex.set_screenWidth(512)
pyflex.set_screenHeight(512)
pyflex.set_light_fov(LIGHT_FOV)
pyflex.init(True)
z0 = np.array([0])
ref = cv2.imread(f"{calib}/small_f0_median.png")
std = cv2.imread(f"{calib}/small_f0_std.png", 0)
gray = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY).astype(float)
bad = cv2.dilate((std > 5).astype(np.uint8), np.ones((15, 15), np.uint8))
yy, xx = np.mgrid[0:512, 0:512]
region = ((xx - 252) ** 2 + (yy - 262) ** 2 < 110**2) & (bad == 0)


def render(x, z, r):
    pyflex.set_scene(29, np.array([0.0, 0.4, 0.0, 4, 4, 1.0, 0.5, 1.0, 0.1, 0.00625, 1, 0, 0.6, 1.0, 0.6], dtype=np.float32), z0, z0, z0, z0, z0, 0)
    pyflex.add_sphere(float(r), np.array([x, r, z], dtype=np.float32), np.array([0, 0, 0, 1], dtype=np.float32), np.array([0.9] * 3, dtype=np.float32))
    pyflex.set_camPos(CAM_POS)
    pyflex.set_camAngle(np.array([CAM_YAW, CAM_PITCH, 0.0], dtype=np.float32))
    pyflex.step()
    return pyflex.render(render_depth=False).reshape(512, 512, 4)[..., :3]


loss = lambda p: float(np.abs(render(*p).mean(-1) - gray)[region].mean())
res = minimize(loss, [0.0, 0.0, 0.25], method="Nelder-Mead", options=dict(xatol=2e-4, fatol=1e-3, maxiter=250, initial_simplex=np.array([[0, 0, 0.25], [0.03, 0, 0.25], [0, 0.03, 0.25], [0, 0, 0.27]])))
print("x, z, radius", np.round(res.x, 4), "loss", round(res.fun, 3))
