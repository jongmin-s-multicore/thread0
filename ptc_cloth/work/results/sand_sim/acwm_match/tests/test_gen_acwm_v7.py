"""Test of gen_acwm_v7.py and run_gen_acwm_v7.sh (the contact gate, design 20261209_sand_acwm_match 30.2 / 32; Coder0 2026-12-09). CPU, dino_wm env, no GPU, no pyflex: the fake pyflex of
test_gen_acwm_v5.py (its init raises at a second call). No result value is printed (flags only).
  1 SHA256SUMS_gen_acwm_v7 files; the V-passed SHA256SUMS_gen_acwm_v6 and SHA256SUMS_contact_count unchanged; bash -n; the runner calls gen_acwm_v7.py and has contactgate; contact_ref_original.json
    (calib20 with 20 episodes' poses (64, 3), ind_train200, ood_test100)
  2 compare: ours >= original passes; below the original but within 2 x (the standard errors added) passes; below by more fails; E_c and F_c both needed
  3 C2: a rise of 0.18 passes, 0.10 and 0.26 pass (edges), 0.05 and 0.30 fail
  4 roundtrip: the frames through the generation's mp4 and back have the same shape and the sand mask differs by under 2 % of its pixels; particle_agreement arithmetic
  5 --contact_gate end to end on the fake: pyflex.init once, contact_gate.json keys (paired20, amounts for every amount, C1 for training and judged amounts, C2, the particle agreement), nothing written
    elsewhere, an existing contact_gate.json refuses; with a made-up contact (amount dependent) all gates pass and the exit code is 0, with no contact the gates fail and the exit code is 3
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
         envs/dino_wm/bin/python results/sand_sim/acwm_match/tests/test_gen_acwm_v7.py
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
TD = Path(tempfile.mkdtemp(prefix="gen_acwm7_", dir=os.environ.get("TMPDIR") or None))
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
import contact_count as CC  # noqa: E402

CFG = {"radius": 0.075, "layers": 5, "nx1": 14, "friction": 0.25}


CFG = {"radius": 0.075, "layers": 5, "nx1": 14, "friction": 1.0}


def new_cfg(name):
    FAKE.scale = 1.75
    p = TD / f"{name}.json"
    p.write_text(json.dumps(dict(CFG, settle=240, nx_by_amount={n: [36, 36] for n, _ in B.AMOUNTS})))
    return str(p)


CUR = [1.0]
_orig_run = B.run_episode


def _run(sim, amount, seed, **kw):
    CUR[0] = amount
    return _orig_run(sim, amount, seed, **kw)


B.run_episode = _run
V7.B.run_episode = _run


def t1():
    for d, s in ((AM, "SHA256SUMS_gen_acwm_v7"), (AM, "SHA256SUMS_gen_acwm_v6"), (AM, "SHA256SUMS_contact_count")):
        p = subprocess.run(["sha256sum", "-c", s], cwd=d, capture_output=True, text=True)
        check(f"1 {s}", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(AM / "SHA256SUMS_gen_acwm_v7") if l.strip()}
    t = (AM / "run_gen_acwm_v7.sh").read_text()
    check("1 files; bash -n; the runner calls gen_acwm_v7.py and has contactgate", names == {"gen_acwm_v7.py", "run_gen_acwm_v7.sh", "contact_ref_original.json", "tests/test_gen_acwm_v7.py", "README_gen_acwm_v7.md"}
          and subprocess.run(["bash", "-n", str(AM / "run_gen_acwm_v7.sh")]).returncode == 0 and "gen_acwm_v7.py" in [l for l in t.split("\n") if l.startswith("GEN=")][0] and "contactgate)" in t, names)
    r = json.load(open(AM / "contact_ref_original.json"))
    check("1 contact_ref_original.json: 20 calibration episodes with (64, 3) poses; the three summaries (E_c 0.900 / 0.810 / 0.990)", len(r["calib20"]["episodes"]) == 20 and np.array(r["calib20"]["episodes"][0]["poses"]).shape == (64, 3)
          and abs(r["calib20"]["summary"]["E_c"] - 0.9) < 1e-9 and abs(r["ind_train200"]["summary"]["E_c"] - 0.81) < 1e-9 and abs(r["ood_test100"]["summary"]["E_c"] - 0.99) < 1e-9)


def t2_4():
    o = {"E_c": 0.85, "E_c_se": 0.03, "F_c": 0.50, "F_c_se": 0.02}
    c = V7.compare(o, 0.81, 0.028, 0.488, 0.023)
    check("2 ours above the original on E_c and F_c: passes", c["passed"] and c["E_c"]["diff"] > 0 and c["F_c"]["diff"] > 0, c)
    c = V7.compare(dict(o, E_c=0.76), 0.81, 0.028, 0.488, 0.023)
    check("2 E_c 0.05 below, tolerance 2 x (0.03 + 0.028) = 0.116: passes", c["E_c"]["passed"] and abs(c["E_c"]["tolerance"] - 0.116) < 1e-9 and c["passed"], c)
    c = V7.compare(dict(o, E_c=0.60), 0.81, 0.028, 0.488, 0.023)
    check("2 E_c 0.21 below: fails, and so the comparison fails", c["E_c"]["passed"] is False and c["passed"] is False, c)
    c = V7.compare(dict(o, F_c=0.30), 0.81, 0.028, 0.488, 0.023)
    check("2 F_c 0.188 below (tolerance 0.086): fails although E_c passes", c["E_c"]["passed"] and c["F_c"]["passed"] is False and c["passed"] is False, c)
    check("3 C2: rise 0.18 passes; 0.10 and 0.26 pass; 0.05 and 0.30 fail", [V7.c2(0.5, 0.5 + r)["passed"] for r in (0.18, 0.10, 0.26, 0.05, 0.30)] == [True, True, True, False, False])
    f = np.full((304, 512, 3), 150, np.uint8)
    f[100:200, 100:300] = (20, 160, 240)
    f[120:140, 150:160] = (160, 60, 60)
    frames = np.stack([f] * 8)
    rt = V7.roundtrip(frames)
    m0, m1 = B.sand_mask(frames[0]), B.sand_mask(rt[0])
    check("4 roundtrip: same shape (8, 304, 512, 3); the sand mask differs by under 2 % of its pixels", rt.shape == frames.shape and (m0 ^ m1).sum() < 0.02 * m0.sum(), (rt.shape, int((m0 ^ m1).sum()), int(m0.sum())))
    recs = [{"particles_on_board": [0, 12, 15, 11, 0]}, {"particles_on_board": [0, 0, 0, 0, 0]}]
    rows = [{"near": {"area_01": [0, 0.05, 0.05, 0.05, 0]}}, {"near": {"area_01": [0, 0.05, 0, 0, 0]}}]
    check("4 particle_agreement: the first episode agrees on 5 of 5 frames, the second on 4 of 5: 0.9", abs(V7.particle_agreement(recs, rows) - 0.9) < 1e-9)


def t5():
    cfg = new_cfg("g")
    out = TD / "cg"
    FakePyflex.inits = 0
    # no contact in the fake (the plate is far from the made-up sand): the gates fail
    a = types.SimpleNamespace(out=str(out), config=cfg, per=2, n_cal=2)
    rc = V7.contact_gate(a)
    j = json.load(open(out / "contact_gate.json"))
    keys = {"paired20", "amounts", "C1_training_amounts", "C1_judged_amounts", "C2", "passed", "particle_rule_agreement_min", "code_sha256", "contact_count_sha256", "reference_sha256"}
    check("5 contact_gate on the fake: init once, the keys, an amount block for every amount, C1 for the training (a075 a100 a150) and judged (a200 a220) amounts, rc 3 and passed.all false without contact",
          FakePyflex.inits == 1 and keys <= set(j) and set(j["amounts"]) == {n for n, _ in B.AMOUNTS} and set(j["C1_training_amounts"]) == {"a075", "a100", "a150"} and set(j["C1_judged_amounts"]) == {"a200", "a220"}
          and rc == 3 and j["passed"]["all"] is False and j["reference_sha256"] == B.sha256(V7.REF) and j["paired20"]["summary"]["episodes"] == 2, (rc, j["passed"]))
    check("5 an existing contact_gate.json refuses", _raises(lambda: V7.contact_gate(a)))
    # a made-up, amount dependent contact: every gate passes
    def fake_contact(frames, poses):
        amt = CUR[0]
        n = len(poses)
        k = 38 if amt >= 2.0 else 30 if amt == 1.0 else 30
        near = {"area_005": [0.0] * n, "area_01": [0.05] * k + [0.0] * (n - k), "px_01": [0] * n}
        return {"near": near, **CC.episode_stats(near)}
    FAKE_CONTACT_ORIG, V7.contact_of = V7.contact_of, fake_contact
    try:
        # amounts below 2.0 : contact in 9 of 10 episodes (the 10th has none) - made through the episode counter
        counter = [0]
        def fake_contact2(frames, poses):
            amt = CUR[0]
            counter[0] += 1
            has = True if amt >= 2.0 else (counter[0] % 10 != 0)
            n = len(poses)
            k = (54 if amt >= 2.0 else 40) if has else 0
            near = {"area_005": [0.0] * n, "area_01": [0.05] * k + [0.0] * (n - k), "px_01": [0] * n}
            return {"near": near, **CC.episode_stats(near)}
        V7.contact_of = fake_contact2
        FakePyflex.inits = 0
        a2 = types.SimpleNamespace(out=str(TD / "cg2"), config=cfg, per=10, n_cal=20)
        rc2 = V7.contact_gate(a2)
        j2 = json.load(open(TD / "cg2" / "contact_gate.json"))
    finally:
        V7.contact_of = FAKE_CONTACT_ORIG
    check("5 with a made-up contact (E_c 0.9 below 2.0x, 1.0 at 2.0x and 2.2x; F_c above the original's): the paired, training, judged and C2 gates pass and the exit code is 0", rc2 == 0 and j2["passed"]["all"] is True
          and abs(j2["C2"]["rise"] - (1.0 - j2["amounts"]["a100"]["summary"]["E_c"])) < 1e-9, (rc2, j2["passed"], j2["C2"]["rise"]))


def _raises(f):
    try:
        f()
    except BaseException:
        return True
    return False


try:
    for t in (t1, t2_4, t5):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            import traceback
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e} {traceback.format_exc()[-800:]}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
