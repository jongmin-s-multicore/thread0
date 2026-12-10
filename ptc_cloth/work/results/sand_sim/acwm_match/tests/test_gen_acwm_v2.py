"""Test of gen_acwm_v2.py and run_gen_acwm_v2.sh (design 20261209_sand_acwm_match 12; Coder0 2026-12-09). CPU, dino_wm env, no GPU, no pyflex: the fake pyflex of test_gen_acwm.py.
Outputs in a temporary folder. No result value is printed (flags only).
  1 SHA256SUMS_gen_acwm_v2, SHA256SUMS_gen_acwm (v1, unchanged), gen_sand.py v2 unchanged; bash -n
  2 friction: the config key (default 1.0, v3's) reaches set_scene's parameters 4 and 5; a config with 0.5 gives 0.5 for both; the episode record has "friction"
  3 colours: the config's sand_color / table_color reach set_color / the table box; $AM_COLORS is used when the config has none; the config wins; the defaults are gen_acwm's constants
  4 --colors (V-color): passes when the rendered medians are within 10 of the targets and writes colors.json; fails (rc 3) and writes passed false otherwise; --tune moves the colours
    towards the targets, at most 6 rounds, and writes colors_cfg.json
  5 --calibrate2 (the friction stage) on 2 ACWM ind_train episodes with the fake sim: calibrate2_r<r>_L<L>.json with every friction, cfg_r<r>_L<L>_f<f>.json (radius, layers, nx1, friction),
    C1 / C2 / C3 keys, png files
  6 --benchall: one bench_<cfg>.json per cfg_*.json
  7 generation with the v2 module: episode json has friction and the colours; the claim files
  8 run_gen_acwm_v2.sh: modes, AM_COLORS from colors_cfg.json, calibrate2 and benchall need their settings (fake python)
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
         envs/dino_wm/bin/python results/sand_sim/acwm_match/tests/test_gen_acwm_v2.py
"""
import json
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
TD = Path(tempfile.mkdtemp(prefix="gen_acwm2_", dir=os.environ.get("TMPDIR") or None))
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

    def set_screenWidth(self, w): self.screen["w"] = w
    def set_screenHeight(self, h): self.screen["h"] = h
    def set_light_dir(self, v): pass
    def set_light_fov(self, v): pass
    def init(self, headless): pass
    def set_camPos(self, v): self.log.append(("camPos", np.array(v).tolist()))
    def set_camAngle(self, v): self.log.append(("camAngle", np.array(v).tolist()))
    def set_color(self, v): self.log.append(("color", np.array(v).tolist()))

    def set_scene(self, i, params):
        self.boxes = []
        self.params = np.array(params)
        nx, ny, nz = int(params[7]), int(params[8]), int(params[9])
        self.log.append(("scene", i, len(params), (nx, ny, nz)))
        r = params[6]
        g = np.stack(np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij"), -1).reshape(-1, 3) * r * 1.0001
        self.pos = np.concatenate([g + np.array(params[1:4]), np.ones((len(g), 1))], 1).astype(np.float32)

    def add_box(self, half, centre, quat, hide, colour):
        self.boxes.append((np.array(half), np.array(centre), np.array(colour)))

    def get_positions(self): return self.pos.ravel().copy()
    def set_positions(self, p): self.pos = np.array(p, np.float32).reshape(-1, 4)
    def set_shape_states(self, st): self.states = np.array(st); self.log.append(("states", self.states.shape))
    def get_n_particles(self): return len(self.pos)

    def step(self):
        self.steps += 1
        self.pos[1:, 1] = np.maximum(self.pos[1:, 1] - 0.01, 0.5)          # falls to the table
        if self.steps >= 50:
            self.pos[0, 1] = -1.0                                           # one particle has fallen through / off after 50 steps

    def render(self, render_depth=False):
        img = np.full((428, 512, 5), 230, np.uint8)
        img[100:140, 200:260, :3] = (77, 219, 253)
        img[:, :, :3][(np.arange(428)[:, None] > 250) & (np.arange(512)[None, :] > 100)] = getattr(self, 'table_value', 230)
        img[100:140, 200:260, :3] = (77, 219, 253)
        return img.ravel()


FAKE = FakePyflex()
sys.modules["pyflex"] = FAKE
os.environ.pop("AM_COLORS", None)
import gen_acwm as B  # noqa: E402
import gen_acwm_v2 as V  # noqa: E402
import gen_sand as G  # noqa: E402


def scene_params():
    return FAKE.params


def t1():
    for d, s in ((AM, "SHA256SUMS_gen_acwm_v2"), (AM, "SHA256SUMS_gen_acwm"), (SS, "SHA256SUMS_gen_sand_v2")):
        p = subprocess.run(["sha256sum", "-c", s], cwd=d, capture_output=True, text=True)
        check(f"1 {s}", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(AM / "SHA256SUMS_gen_acwm_v2") if l.strip()}
    check("1 files; bash -n", names == {"gen_acwm_v2.py", "run_gen_acwm_v2.sh", "tests/test_gen_acwm_v2.py", "README_gen_acwm_v2.md"}
          and subprocess.run(["bash", "-n", str(AM / "run_gen_acwm_v2.sh")]).returncode == 0, names)


def t2():
    check("2 default config has friction 1.0", B.load_cfg(None)["friction"] == 1.0)
    sim = B.Sim({"radius": 0.05, "layers": 2, "nx1": 8})
    sim.reset(1.0, 1)
    p = scene_params()
    check("2 default: parameters 4 and 5 are 1.0, the radius is parameter 6", p[4] == 1.0 and p[5] == 1.0 and abs(p[6] - 0.05) < 1e-6 and len(p) == 11)
    sim.cfg = {"radius": 0.05, "layers": 2, "nx1": 8, "friction": 0.5}
    sim.reset(1.0, 1)
    p = scene_params()
    check("2 friction 0.5: parameters 4 and 5 are 0.5, the rest unchanged", p[4] == 0.5 and p[5] == 0.5 and abs(p[6] - 0.05) < 1e-6 and p[7] == 8 and p[8] == 2)
    f = TD / "cfg.json"
    f.write_text(json.dumps({"radius": 0.035, "layers": 3, "nx1": 20, "friction": 0.25}))
    c = B.load_cfg(str(f))
    check("2 load_cfg reads friction from a file", c["friction"] == 0.25 and c["radius"] == 0.035)
    _, rec, ok, _ = B.run_episode(B.Sim(c), 1.0, 5, settle=2)
    check("2 the record has friction", rec["friction"] == 0.25 and ok)


def t3():
    sim = B.Sim({"radius": 0.05, "layers": 1, "nx1": 4})
    sim.reset(1.0, 1)
    check("3 defaults are gen_acwm's constants", np.allclose([k for k in FAKE.log if k[0] == "color"][-1][1], [0.0, *V.DEF_SAND]))
    sim.cfg = {"radius": 0.05, "layers": 1, "nx1": 4, "sand_color": [0.1, 0.2, 0.3], "table_color": [0.4, 0.5, 0.6]}
    sim.reset(1.0, 1)
    colour = [k for k in FAKE.log if k[0] == "color"][-1][1]
    check("3 the config's colours reach set_color and the table box", np.allclose(colour, [0, 0.1, 0.2, 0.3]) and np.allclose(FAKE.boxes[0][2], [0.4, 0.5, 0.6]))
    e = TD / "colors_cfg.json"
    e.write_text(json.dumps({"sand_color": [0.7, 0.8, 0.9], "table_color": [0.6, 0.6, 0.6]}))
    os.environ["AM_COLORS"] = str(e)
    sim.cfg = {"radius": 0.05, "layers": 1, "nx1": 4}
    sim.reset(1.0, 1)
    colour = [k for k in FAKE.log if k[0] == "color"][-1][1]
    check("3 $AM_COLORS is used when the config has none", np.allclose(colour, [0, 0.7, 0.8, 0.9]) and np.allclose(FAKE.boxes[0][2], [0.6, 0.6, 0.6]))
    sim.cfg = {"radius": 0.05, "layers": 1, "nx1": 4, "sand_color": [0.1, 0.2, 0.3]}
    sim.reset(1.0, 1)
    colour = [k for k in FAKE.log if k[0] == "color"][-1][1]
    check("3 the config wins over $AM_COLORS (sand) and $AM_COLORS fills the table", np.allclose(colour, [0, 0.1, 0.2, 0.3]) and np.allclose(FAKE.boxes[0][2], [0.6, 0.6, 0.6]))
    os.environ.pop("AM_COLORS")
    sim.cfg = {"radius": 0.05, "layers": 1, "nx1": 4}
    sim.reset(1.0, 1)
    colour = [k for k in FAKE.log if k[0] == "color"][-1][1]
    check("3 after coloured configs a config without colours is back to the defaults", np.allclose(colour, [0, *V.DEF_SAND]) and np.allclose(FAKE.boxes[0][2], V.DEF_TABLE))


def args(**kw):
    d = dict(out=str(TD / "o"), config=None, per=1, colors=True, tune=False)
    d.update(kw)
    return types.SimpleNamespace(**d)


def t4():
    FAKE.table_value = 230
    rc = V.colors_cmd(args(out=str(TD / "c1")))
    j = json.load(open(TD / "c1" / "colors.json"))
    check("4 V-color passes within 10 of the targets", rc == 0 and j["passed"] is True and j["tolerance"] == 10.0 and j["rounds"] == 1)
    FAKE.table_value = 150
    rc = V.colors_cmd(args(out=str(TD / "c2")))
    j = json.load(open(TD / "c2" / "colors.json"))
    check("4 V-color fails (rc 3) when the table is far from the target", rc == 3 and j["passed"] is False)
    rc = V.colors_cmd(args(out=str(TD / "c3"), tune=True))
    j = json.load(open(TD / "c3" / "colors_cfg.json"))
    t0 = list(V.DEF_TABLE)
    check("4 --tune: 6 rounds at most, the table colour moves towards the (unresponsive) target, colors_cfg.json written", rc == 3 and j["rounds"] == 6 and all(a > b for a, b in zip(j["table_color"], t0)) and j["passed"] is False)
    FAKE.table_value = 230


def t5():
    base = TD / "base.json"
    base.write_text(json.dumps({"radius": 0.05, "layers": 2, "nx1": 20}))
    o = TD / "cal2"
    a = types.SimpleNamespace(out=str(o), base_config=str(base), frictions=[0.5, 1.0])
    V.calibrate2(a, n_episodes=2)
    j = json.load(open(o / "calibrate2_r0.05_L2.json"))
    keys = {"nx1", "px_tuned", "n_particles", "ok", "px0_median", "px0_within_10pct", "C1_median", "C1_q05_q95", "C1_in_range_1.07_1.52", "C2_mean", "C3_share_gt5pct", "seconds_per_episode_64f"}
    c = json.load(open(o / "cfg_r0.05_L2_f0.5.json"))
    check("5 calibrate2: one entry per friction with the stage-1 keys, 2 episodes", set(j["frictions"]) == {"0.5", "1.0"} and keys <= set(j["frictions"]["0.5"]) and len(j["episodes"]) == 2
          and j["base"] == {"radius": 0.05, "layers": 2, "nx1": 20})
    check("5 the cfg files hold radius, layers, nx1 (tuned) and friction; png written", c["friction"] == 0.5 and c["radius"] == 0.05 and c["layers"] == 2 and c["nx1"] == j["frictions"]["0.5"]["nx1"]
          and (o / "cfg_r0.05_L2_f1.0.json").exists() and len(list(o.glob("*.png"))) >= 2)


def t6():
    d = TD / "cfgs"
    d.mkdir()
    for n in ("cfg_a", "cfg_b"):
        (d / f"{n}.json").write_text(json.dumps({"radius": 0.05, "layers": 1, "nx1": 6}))
    o = TD / "ba"
    V.benchall(types.SimpleNamespace(out=str(o), config=None, per=1, cfg_dir=str(d)))
    j = json.load(open(o / "bench_cfg_a.json"))
    check("6 benchall: one bench file per cfg; eight amounts timed; projected hours", sorted(p.name for p in o.glob("bench_*.json")) == ["bench_cfg_a.json", "bench_cfg_b.json"]
          and len(j["seconds_per_episode"]) == 8 and "projected_hours_S_one_worker" in j and j["cfg"]["layers"] == 1)


def t7():
    out = TD / "gen"
    c = TD / "gcfg.json"
    c.write_text(json.dumps({"radius": 0.05, "layers": 1, "nx1": 6, "friction": 0.5, "sand_color": [0.1, 0.5, 0.9]}))
    a = types.SimpleNamespace(out=str(out), claim=True, name="w1", config=str(c))
    B.generate(a, ["a075_train"], {"a075_train": 2})
    r = json.load(open(out / "a075_train" / ".meta" / "episode_00001.json"))
    check("7 generate: the episode json has friction 0.5 and the colours; the claim files are there", r["friction"] == 0.5 and r["sand_color"] == [0.1, 0.5, 0.9] and r["amount"] == 0.75
          and sorted(os.listdir(out / ".claim")) == ["a075_train_00000", "a075_train_00001"])


def t8():
    out = TD / "run"
    py = TD / "fakepy"
    py.write_text("#!/usr/bin/env python3\nimport os, sys\nopen(os.environ['FAKE_LOG'], 'a').write(' '.join(sys.argv[1:]) + '|' + os.environ.get('AM_COLORS', '-') + '\\n')\n")
    py.chmod(0o755)
    (TD / "pf" / "bindings" / "build").mkdir(parents=True)
    (TD / "pf" / "bindings" / "build" / "pyflex.cpython-39.so").write_text("x")
    log = TD / "fake.log"
    log.write_text("")
    env = dict(os.environ, SA_ROOT=str(TD), SA_OUT=str(out), SA_PY=str(py), SA_PYFLEX=str(TD / "pf"), FAKE_LOG=str(log), CUDA_VISIBLE_DEVICES="0")
    def run(mode, **kw):
        return subprocess.run(["bash", str(AM / "run_gen_acwm_v2.sh"), mode], capture_output=True, text=True, env=dict(env, **kw))
    p = run("colors", SA_TUNE="1")
    line1 = log.read_text().strip().split("\n")[-1]
    check("8 colors with SA_TUNE passes --tune; no colors_cfg.json yet so no AM_COLORS", p.returncode == 0 and "--colors --tune" in line1 and line1.endswith("|-"), p.stdout + p.stderr)
    out.mkdir(parents=True, exist_ok=True)
    (out / "colors_cfg.json").write_text("{}")
    run("smoke")
    line2 = log.read_text().strip().split("\n")[-1]
    check("8 AM_COLORS points to colors_cfg.json once it exists", line2.endswith(f"|{out}/colors_cfg.json") and "--smoke" in line2, line2)
    check("8 calibrate2 needs SA_BASE_CONFIG; benchall passes the cfg dir", run("calibrate2").returncode == 2 and run("calibrate2", SA_BASE_CONFIG="/x/cfg.json").returncode == 0
          and "--calibrate2 --base_config /x/cfg.json --frictions 0.25 0.5 1.0" in log.read_text() and run("benchall").returncode == 0 and f"--benchall --cfg_dir {out}/cal" in log.read_text())
    check("8 gen needs SA_CONFIG", run("gen", SA_DATA=str(TD / "data")).returncode == 1 and any(f.startswith("GEN_FAILED") for f in os.listdir(out)))


try:
    for t in (t1, t2, t3, t4, t5, t6, t7, t8):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            import traceback
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e} {traceback.format_exc()[-400:]}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
