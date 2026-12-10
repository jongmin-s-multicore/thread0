"""Test of gen_acwm_v8.py and run_gen_acwm_v8.sh, run_scene_chain_v2.sh (the paired comparison of the 20 calibration episodes, design 20261209_sand_acwm_match 30.2 (a); the Engineer's V of v7, sand_acwm.md 19;
Coder0 2026-12-09). CPU, dino_wm env, no GPU, no pyflex: the fake pyflex of test_gen_acwm_v5.py. No result value is printed (flags only).
  1 SHA256SUMS_gen_acwm_v8 files; the passed SHA256SUMS_contact_count and the v7 files (SHA256SUMS_gen_acwm_v7, sent for V) unchanged; bash -n of the two scripts; the runners call v8; the chain calls the v8 runner
  2 paired_compare: all differences 0 passes; ours better passes; a mean difference inside 2 x sd / sqrt(n) passes; outside fails; E_c and F_c are both needed; no pairs fails
  3 a pair that fails in the simulation drops out together with its original: 19 pairs, the pairs aligned by episode (ours equal to the original gives a mean difference 0)
  4 (b) keeps the sum of the two standard errors: the tolerance of a training amount is 2 x (ours se + the original's se); the result records the sha of gen_acwm_v7.py
  5 end to end on the fake: made-up contact equal to the original on the paired episodes and amount dependent elsewhere: all gates pass and the exit code is 0
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
         envs/dino_wm/bin/python results/sand_sim/acwm_match/tests/test_gen_acwm_v8.py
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
TD = Path(tempfile.mkdtemp(prefix="gen_acwm8_", dir=os.environ.get("TMPDIR") or None))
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
import contact_count as CC  # noqa: E402

CFG = {"radius": 0.075, "layers": 5, "nx1": 14, "friction": 1.0}
REFJ = json.load(open(AM / "contact_ref_original.json"))
KEY = lambda poses: (round(float(poses[0][0]), 5), round(float(poses[0][1]), 5))
ORIG = {KEY(e["poses"]): e for e in REFJ["calib20"]["episodes"]}
CUR = [1.0]
_orig_run = B.run_episode


def new_cfg(name):
    FAKE.scale = 1.75
    p = TD / f"{name}.json"
    p.write_text(json.dumps(dict(CFG, settle=240, nx_by_amount={n: [36, 36] for n, _ in B.AMOUNTS})))
    return str(p)


def _raises(f):
    try:
        f()
    except BaseException:
        return True
    return False


def t1():
    for d, s in ((AM, "SHA256SUMS_gen_acwm_v8"), (AM, "SHA256SUMS_contact_count"), (AM, "SHA256SUMS_gen_acwm_v7"), (AM, "SHA256SUMS_gen_acwm_v6")):
        p = subprocess.run(["sha256sum", "-c", s], cwd=d, capture_output=True, text=True)
        check(f"1 {s}", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(AM / "SHA256SUMS_gen_acwm_v8") if l.strip()}
    r8, ch = (AM / "run_gen_acwm_v8.sh").read_text(), (AM / "run_scene_chain_v2.sh").read_text()
    check("1 files; bash -n; the v8 runner's GEN is gen_acwm_v8.py with contactgate; the chain's default runner is run_gen_acwm_v8.sh",
          names == {"gen_acwm_v8.py", "run_gen_acwm_v8.sh", "run_scene_chain_v2.sh", "tests/test_gen_acwm_v8.py", "README_gen_acwm_v8.md"}
          and all(subprocess.run(["bash", "-n", str(AM / f)]).returncode == 0 for f in ("run_gen_acwm_v8.sh", "run_scene_chain_v2.sh")) and "gen_acwm_v8.py" in [l for l in r8.split("\n") if l.startswith("GEN=")][0]
          and "contactgate)" in r8 and [l for l in ch.split("\n") if l.startswith("RUN=")][0].endswith("run_gen_acwm_v8.sh}"), names)


def rows_of(vals):
    return [{"contact_episode": bool(v), "contact_share": float(s)} for v, s in vals]


def t2():
    n = 20
    orig = rows_of([(i % 5 != 0, 0.5) for i in range(n)])
    same = V8.paired_compare(orig, orig)
    check("2 all differences 0: mean 0, sd 0, passes", same["passed"] and same["E_c"]["mean_paired_diff"] == 0 and same["F_c"]["passed"], same)
    better = V8.paired_compare(rows_of([(True, 0.6)] * n), orig)
    check("2 ours above the original on every pair: passes", better["passed"] and better["E_c"]["mean_paired_diff"] > 0, better)
    ours = rows_of([(i % 5 != 0 and i != 1, 0.5) for i in range(n)])        # one pair worse in E_c: mean -0.05, sd 0.224
    r = V8.paired_compare(ours, orig)
    check("2 one pair worse (mean -0.05, sd 0.224, tolerance 2 x 0.224 / sqrt(20) = 0.1): passes", r["E_c"]["passed"] and abs(r["E_c"]["mean_paired_diff"] + 0.05) < 1e-9 and abs(r["E_c"]["tolerance"] - 0.1) < 0.001, r["E_c"])
    worse = rows_of([(i % 5 != 0 and i % 4 != 1, 0.5) for i in range(n)])    # 3 episodes worse: mean -0.15
    r2 = V8.paired_compare(worse, orig)
    d2 = np.array([float(o["contact_episode"]) - float(w["contact_episode"]) for o, w in zip(orig, worse)]) * -1
    check("2 several pairs worse: the mean, the sd and the tolerance are the formulas (mean d, sd with ddof 1, 2 sd / sqrt(20)) and passed follows them", abs(r2["E_c"]["mean_paired_diff"] - d2.mean()) < 1e-12
          and abs(r2["E_c"]["sd"] - d2.std(ddof=1)) < 1e-12 and abs(r2["E_c"]["tolerance"] - 2 * d2.std(ddof=1) / np.sqrt(20)) < 1e-12 and r2["E_c"]["passed"] == bool(d2.mean() >= 0 or abs(d2.mean()) <= 2 * d2.std(ddof=1) / np.sqrt(20)), r2["E_c"])
    bad = rows_of([(i % 5 != 0 and i % 2 == 0, 0.5) for i in range(n)])      # 8 pairs worse: mean -0.4, sd 0.5 -> tolerance 0.224
    r3 = V8.paired_compare(bad, orig)
    check("2 mean -0.4 outside 2 x sd / sqrt(n): fails; the whole comparison fails", r3["E_c"]["passed"] is False and r3["passed"] is False, r3["E_c"])
    fl = V8.paired_compare(rows_of([(i % 5 != 0, 0.1 if i % 2 else 0.5) for i in range(n)]), orig)
    check("2 E_c equal but the frame share worse on half the episodes (mean -0.2, sd about 0.21): F_c outside 2 x sd / sqrt(n)? the comparison needs both", fl["E_c"]["passed"] and fl["passed"] == fl["F_c"]["passed"], fl["F_c"])
    none = V8.paired_compare([], [])
    check("2 no pairs: fails", none["passed"] is False and none["E_c"]["pairs"] == 0)


def t3_5():
    cfg = new_cfg("g")

    def fake_run_factory(skip_idx):
        skip_key = KEY(REFJ["calib20"]["episodes"][skip_idx]["poses"])

        def _run(sim, amount, seed, **kw):
            CUR[0] = amount
            if "poses" in kw and kw["poses"] is not None and KEY(kw["poses"]) == skip_key:
                frames, rec, ok, ms = _orig_run(sim, amount, seed, **kw)
                return frames, rec, False, ms                          # this episode fails in the simulation
            return _orig_run(sim, amount, seed, **kw)
        return _run
    B.run_episode = fake_run_factory(3)
    V7.B.run_episode = B.run_episode

    def equal_to_original(frames, poses):
        e = ORIG.get(KEY(poses))
        n = len(poses)
        if e is not None:
            k = e["contact_frames"]
            near = {"area_005": [0.0] * n, "area_01": [0.05] * k + [0.0] * (n - k), "px_01": [0] * n}
            return {"near": near, **CC.episode_stats(near)}
        amt = CUR[0]
        has = True if amt >= 2.0 else (counter[0] % 10 != 0)
        counter[0] += 1
        k = (54 if amt >= 2.0 else 40) if has else 0
        near = {"area_005": [0.0] * n, "area_01": [0.05] * k + [0.0] * (n - k), "px_01": [0] * n}
        return {"near": near, **CC.episode_stats(near)}
    counter = [1]
    orig_contact = V7.contact_of
    V7.contact_of = V8.contact_of = equal_to_original
    try:
        FakePyflex.inits = 0
        a = types.SimpleNamespace(out=str(TD / "cg"), config=cfg, per=10, n_cal=20)
        rc = V7.contact_gate(a)
        j = json.load(open(TD / "cg" / "contact_gate.json"))
    finally:
        V7.contact_of = V8.contact_of = orig_contact
        B.run_episode = _orig_run
        V7.B.run_episode = _orig_run
    pc = j["paired20"]["compare"]
    check("3 the episode 3 fails in the simulation: 19 pairs in E_c and F_c, ours equal to the paired original (mean difference 0, the pairs aligned by episode), passed", pc["E_c"]["pairs"] == 19 and pc["F_c"]["pairs"] == 19
          and pc["E_c"]["mean_paired_diff"] == 0 and pc["F_c"]["mean_paired_diff"] == 0 and pc["passed"] and j["paired20"]["summary"]["episodes"] == 19, pc)
    c = j["C1_training_amounts"]["a100"]["E_c"]
    s = j["amounts"]["a100"]["summary"]
    ref = REFJ["ind_train200"]["summary"]
    check("4 (b) keeps the sum of the two standard errors: tolerance = 2 x (ours se + 0.0277)", abs(c["tolerance"] - 2 * (s["E_c_se"] + ref["E_c_se"])) < 1e-9 and "mean_paired_diff" not in c, c)
    check("4 the result records the sha of gen_acwm_v7.py and of gen_acwm_v8.py", j["gen_acwm_v7_sha256"] == V8.B.sha256(AM / "gen_acwm_v7.py") and j["code_sha256"] == V8.B.sha256(AM / "gen_acwm_v8.py"))
    check("5 end to end: init once; the paired, training, judged and C2 gates pass and the exit code is 0", FakePyflex.inits == 1 and rc == 0 and j["passed"]["all"] is True, (rc, j["passed"], j["C2"]["rise"]))
    check("5 an existing contact_gate.json refuses", _raises(lambda: V7.contact_gate(a)))


try:
    for t in (t1, t2, t3_5):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            import traceback
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e} {traceback.format_exc()[-900:]}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
