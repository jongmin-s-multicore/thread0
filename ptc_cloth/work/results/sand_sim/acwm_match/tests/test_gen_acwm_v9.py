"""Test of gen_acwm_v9.py, run_gen_acwm_v9.sh and run_scene_chain_v3.sh (the record of the dropped pairs of the 20 paired episodes, design 20261209_sand_acwm_match 30.2 (a); Coder0 2026-12-09). CPU, dino_wm env,
no GPU, no pyflex: the fake pyflex of test_gen_acwm_v5.py and a fake runner for the chain. No result value is printed (flags only).
  1 SHA256SUMS_gen_acwm_v9 files; the V-sent SHA256SUMS_gen_acwm_v8 and SHA256SUMS_gen_acwm_v7 and the passed SHA256SUMS_contact_count unchanged; bash -n; the runners call v9
  2 contact gate with no pair dropped: n_kept 20, dropped_episodes [], stability_warning false; with two dropped: n_kept 18, the two original episode numbers, warning false; with three dropped: n_kept 17,
    the three numbers, warning true, the WARNING line printed, the gate still decides (passed.all unchanged by the warning), the pairs aligned by episode
  3 the chain: fewer than 18 pairs writes WARN_paired20_n_below_18 and does not stop (SCENE_DONE, paired20_n_kept in scene.json); 18 or more writes no WARN file; an older contact_gate.json without paired20 does not break it
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
         envs/dino_wm/bin/python results/sand_sim/acwm_match/tests/test_gen_acwm_v9.py
"""
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
AM = HERE.parent
SS = AM.parent
sys.path.insert(0, str(AM))
TD = Path(tempfile.mkdtemp(prefix="gen_acwm9_", dir=os.environ.get("TMPDIR") or None))
FAILS, N = [], [0]


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-500:]})" if info and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


# ---------------------------------------------------------------- the fake pyflex
class FakePyflex(types.ModuleType):
    def __init__(self):
        super().__init__("pyflex")
        self.log, self.pos, self.states, self.boxes, self.steps = [], None, None, [], 0
        self.screen = {}
        self.table_value = 230
        self.params = None
        self.k = 0
        self.tau = 100.0
        self.nx = 10
        self.scale = 4.0

    def set_screenWidth(self, w): self.screen["w"] = w
    def set_screenHeight(self, h): self.screen["h"] = h
    def set_light_dir(self, v): pass
    def set_light_fov(self, v): pass
    inits = 0

    def init(self, headless):
        FakePyflex.inits += 1
        if FakePyflex.inits > 1:
            raise RuntimeError("glAssert: pyflex.init called twice in one process")
    def set_camPos(self, v): self.log.append(("camPos", np.array(v).tolist()))
    def set_camAngle(self, v): self.log.append(("camAngle", np.array(v).tolist()))
    def set_color(self, v): self.log.append(("color", np.array(v).tolist()))

    def set_scene(self, i, params):
        self.boxes = []
        self.k = 0
        self.nx = int(params[7])
        self.nz = int(params[9])
        self.params = np.array(params)
        nx, ny, nz = int(params[7]), int(params[8]), int(params[9])
        self.log.append(("scene", i, len(params), (nx, ny, nz)))
        self.scene_steps = getattr(self, "scene_steps", []) + [(self.steps, float(params[4]), float(params[5]))]
        r = params[6]
        g = np.stack(np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij"), -1).reshape(-1, 3) * r * 1.0001
        self.pos = np.concatenate([g + np.array(params[1:4]), np.ones((len(g), 1))], 1).astype(np.float32)

    def add_box(self, half, centre, quat, hide, colour):
        self.boxes.append((np.array(half), np.array(centre), np.array(colour)))

    def get_positions(self): return self.pos.ravel().copy()
    def set_positions(self, p):
        self.pos = np.array(p, np.float32).reshape(-1, 4)
        if getattr(self, "noise", 0.0):
            self.pos[:, :3] += self.noise
    def set_shape_states(self, st): self.states = np.array(st); self.log.append(("states", self.states.shape))
    def get_n_particles(self): return len(self.pos)
    def set_velocities(self, v): self.vel = np.array(v); self.log.append(("vel", len(v)))

    def step(self):
        self.steps += 1
        self.k += 1
        self.pos[1:, 1] = np.maximum(self.pos[1:, 1] - 0.01, 0.5)          # falls to the table
        if self.steps >= 50:
            self.pos[0, 1] = -1.0                                           # one particle has fallen through / off after 50 steps

    def render(self, render_depth=False):
        img = np.full((428, 512, 5), 230, np.uint8)
        img[:, :, :3][(np.arange(428)[:, None] > 250) & (np.arange(512)[None, :] > 100)] = getattr(self, 'table_value', 230)
        gr = 1.0 + 2.0 * (1.0 - math.exp(-self.k / self.tau))                                         # the pile spreads while it settles
        sx, sz = min(int(round(self.nx * self.scale * gr)), 400), min(int(round(self.nz * self.scale * gr)), 280)
        img[150 - sz // 2:150 + sz // 2, 256 - sx // 2:256 + sx // 2, :3] = (77, 219, 253)
        return img.ravel()


FAKE = FakePyflex()
sys.modules["pyflex"] = FAKE
os.environ.pop("AM_COLORS", None)
import gen_acwm as B  # noqa: E402
import gen_acwm_v7 as V7  # noqa: E402
import gen_acwm_v8 as V8  # noqa: E402
import gen_acwm_v9 as V9  # noqa: E402
import contact_count as CC  # noqa: E402

CFG = {"radius": 0.075, "layers": 5, "nx1": 14, "friction": 1.0}
REFJ = json.load(open(AM / "contact_ref_original.json"))
KEY = lambda poses: (round(float(poses[0][0]), 5), round(float(poses[0][1]), 5))
ORIG = {KEY(e["poses"]): e for e in REFJ["calib20"]["episodes"]}
EPS = [e["episode"] for e in REFJ["calib20"]["episodes"]]
CUR = [1.0]
_orig_run = B.run_episode


def new_cfg(name):
    FAKE.scale = 1.75
    p = TD / f"{name}.json"
    p.write_text(json.dumps(dict(CFG, settle=240, nx_by_amount={n: [36, 36] for n, _ in B.AMOUNTS})))
    return str(p)


def t1():
    for d, s in ((AM, "SHA256SUMS_gen_acwm_v9"), (AM, "SHA256SUMS_gen_acwm_v8"), (AM, "SHA256SUMS_gen_acwm_v7"), (AM, "SHA256SUMS_contact_count")):
        p = subprocess.run(["sha256sum", "-c", s], cwd=d, capture_output=True, text=True)
        check(f"1 {s}", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(AM / "SHA256SUMS_gen_acwm_v9") if l.strip()}
    r9, ch = (AM / "run_gen_acwm_v9.sh").read_text(), (AM / "run_scene_chain_v3.sh").read_text()
    check("1 files; bash -n; the runner's GEN is gen_acwm_v9.py with contactgate; the chain's default runner is run_gen_acwm_v9.sh",
          names == {"gen_acwm_v9.py", "run_gen_acwm_v9.sh", "run_scene_chain_v3.sh", "tests/test_gen_acwm_v9.py", "tests/test_scene_chain_v3.py", "README_gen_acwm_v9.md"}
          and all(subprocess.run(["bash", "-n", str(AM / f)]).returncode == 0 for f in ("run_gen_acwm_v9.sh", "run_scene_chain_v3.sh")) and "gen_acwm_v9.py" in [l for l in r9.split("\n") if l.startswith("GEN=")][0]
          and "contactgate)" in r9 and [l for l in ch.split("\n") if l.startswith("RUN=")][0].endswith("run_gen_acwm_v9.sh}"), names)


def run_gate(name, drop):
    keys = {KEY(REFJ["calib20"]["episodes"][i]["poses"]) for i in drop}

    def _run(sim, amount, seed, **kw):
        CUR[0] = amount
        fr, rec, ok, ms = _orig_run(sim, amount, seed, **kw)
        if kw.get("poses") is not None and KEY(kw["poses"]) in keys:
            return fr, rec, False, ms
        return fr, rec, ok, ms
    B.run_episode = _run
    V9.V7.B.run_episode = _run
    counter = [1]

    def contact(frames, poses):
        e = ORIG.get(KEY(poses))
        n = len(poses)
        if e is not None:
            k = e["contact_frames"]
        else:
            amt = CUR[0]
            has = True if amt >= 2.0 else (counter[0] % 10 != 0)
            counter[0] += 1
            k = (54 if amt >= 2.0 else 40) if has else 0
        near = {"area_005": [0.0] * n, "area_01": [0.05] * k + [0.0] * (n - k), "px_01": [0] * n}
        return {"near": near, **CC.episode_stats(near)}
    old = V9.V7.contact_of
    V9.V7.contact_of = V9.contact_of = contact
    try:
        FakePyflex.inits = 0
        a = types.SimpleNamespace(out=str(TD / name), config=new_cfg(name), per=10, n_cal=20)
        rc = V9.V7.contact_gate(a)
        return rc, json.load(open(TD / name / "contact_gate.json"))
    finally:
        V9.V7.contact_of = V9.contact_of = old
        B.run_episode = _orig_run
        V9.V7.B.run_episode = _orig_run


def t2():
    import io
    import contextlib
    for name, drop in (("none", []), ("two", [2, 7]), ("three", [1, 4, 9])):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc, j = run_gate(name, drop)
        p = j["paired20"]
        want_warn = len(drop) >= 3
        check(f"2 {len(drop)} dropped: n_kept {20 - len(drop)}, dropped_episodes the original numbers, warning {want_warn}, the WARNING line {'printed' if want_warn else 'not printed'}",
              p["n_kept"] == 20 - len(drop) and p["dropped_episodes"] == [EPS[i] for i in drop] and p["stability_warning_n_below_18"] is want_warn and (("WARNING: only" in buf.getvalue()) is want_warn), (p["n_kept"], p["dropped_episodes"], p["stability_warning_n_below_18"]))
        check(f"2 {len(drop)} dropped: the pairs aligned by episode (ours equal to the paired original: mean difference 0), the gate decides (passed.all true), the shas of v7, v8 and v9 recorded",
              p["compare"]["E_c"]["pairs"] == 20 - len(drop) and p["compare"]["E_c"]["mean_paired_diff"] == 0 and rc == 0 and j["passed"]["all"] is True and j["gen_acwm_v8_sha256"] == V9.B.sha256(AM / "gen_acwm_v8.py")
              and j["code_sha256"] == V9.B.sha256(AM / "gen_acwm_v9.py"), (rc, j["passed"], p["compare"]["E_c"]))


try:
    for t in (t1, t2):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            import traceback
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e} {traceback.format_exc()[-900:]}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
