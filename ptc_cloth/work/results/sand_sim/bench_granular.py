"""sand_sim estimate (Coder0, 2026-12-08): how long a Granular push takes per amount of sand. A bench only; not the generator.
thread0's FlexEnvWrapper("granular") (dino_wm env, PyFleX with by_granular, a GPU for the EGL rendering), with obj_params.area set per case. Per area:
reset, then PUSHES pushes of env.sample_deform_actions' kind (each push = env.step_multiple with one action, which also renders the frames the dataset keeps);
the seconds of every push, the number of particles, and the sand pixels (hue 5-30, saturation > 120, value > 60 on the RGB frame) of the first and last frame.
Output: <out>.json. usage (cwd thread0, `source repro/env.sh`, a GPU):
  python $DINO_WORK/results/sand_sim/bench_granular.py --out $DINO_WORK/runs/sand_sim/bench_granular.json [--areas 2,5,8] [--pushes 4]
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np


def sand_px(rgb):
    hsv = cv2.cvtColor(np.asarray(rgb, np.uint8), cv2.COLOR_RGB2HSV)
    return int(((hsv[..., 0] >= 5) & (hsv[..., 0] <= 30) & (hsv[..., 1] > 120) & (hsv[..., 2] > 60)).sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--areas", default="2,5,8")
    ap.add_argument("--pushes", type=int, default=4)
    a = ap.parse_args()
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists")
    sys.path.insert(0, os.getcwd())
    from env.deformable_env.FlexEnvWrapper import FlexEnvWrapper, BASE_DIR
    from env.deformable_env.src.sim.sim_env.flex_env import FlexEnv
    from env.deformable_env.src.sim.utils import load_yaml

    class Env(FlexEnvWrapper):                       # the wrapper's methods with a changed area (its own __init__ reads the yaml only)
        def __init__(self, config):
            FlexEnv.__init__(self, config=config)
            self.action_dim = 4

    res = {"areas": {}, "host": os.uname().nodename}
    for area in [float(x) for x in a.areas.split(",")]:
        cfg = load_yaml(os.path.join(BASE_DIR, "conf/env/granular.yaml"))
        cfg["dataset"]["obj_params"]["area"] = area
        t_init = time.time()
        env = Env(cfg)
        t_init = time.time() - t_init
        env.seed(0)
        t0 = time.time()
        imgs, parts, eefs = env.reset(save_data=True)
        t_reset = time.time() - t0
        first = np.asarray(imgs[-1][env.camera_view][..., :3][..., ::-1], np.uint8)
        times, last, tries = [], first, 0
        while len(times) < a.pushes and tries < 20:
            tries += 1
            action = env.sample_deform_actions()
            if action is None:
                continue
            t1 = time.time()
            ob = env.step_multiple(action[None])[0]
            times.append(round(time.time() - t1, 2))
            last = np.asarray(ob["visual"][-1], np.uint8)
        res["areas"][str(area)] = {"particles": int(np.asarray(parts[-1]).shape[0]), "init_s": round(t_init, 1), "reset_s": round(t_reset, 1), "push_s": times,
                                   "push_s_mean": round(float(np.mean(times)), 2) if times else None, "sand_px_first": sand_px(first), "sand_px_last": sand_px(last)}
        print(area, res["areas"][str(area)], flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
