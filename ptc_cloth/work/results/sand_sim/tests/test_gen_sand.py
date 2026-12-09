"""Test of gen_sand.py and run_gen_sand.sh (design results/lab/design/20261209_multi_amount, 11, 12; Coder0 2026-12-08). CPU only: pyflex is replaced by a fake
module (a few particles near the centre, a frame with sand-coloured pixels). Needs ffmpeg and torch (dino_wm env). No value of a real run is printed.
  1 SHA256SUMS_gen_sand holds the files; bash -n
  2 amounts: dims within 2 % of amount x 8,000; S counts (1.4) and --full doubles; splits and seeds distinct; 65 / 276 frames, 3 / 13 pushes
  3 board path: first REST + 1 poses still at radius 1.8; per-frame move <= 0.117 (< clip 0.16), turn <= 4.5 deg; the move direction equals the yaw
    (atan2(vx, vz)); the action is the pose difference
  4 touches counts particles inside the board box expanded by the radius, in the board's frame
  5 generate (fake pyflex, 2 episodes of a100_train, 1 of a050_test): mp4 + json keys, length 65 / 276, actions (T, 3), poses (frames, 3); an unstable
    first attempt is redrawn with seed + 10,000; a second run skips; --status; merge writes metadata.pt (weights_only load, actions float32 tensor)
  7 height_diff_p99: a block fails the V-collapse (3) limit, a cone passes
  6 the sand mask counts the sand colour and not the floor grey or the board grey
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
         envs/dino_wm/bin/python results/sand_sim/tests/test_gen_sand.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SS = HERE.parent
ROOT = SS.parents[1]
PY = ROOT / "envs" / "dino_wm" / "bin" / "python"
base = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
TD = Path(tempfile.mkdtemp(prefix="gen_sand_", dir=base))
FAILS, N = [], [0]
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2")


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-600:]})" if info and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def run(code, args=()):
    p = subprocess.run([str(PY), "-c", code] + [str(x) for x in args], capture_output=True, text=True, env=ENV, cwd=str(TD))
    line = [l for l in p.stdout.split("\n") if l.startswith("RESULT ")]
    return json.loads(line[-1][7:]) if line else {"stderr": p.stderr[-800:]}


def t1():
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_gen_sand_v2"], cwd=SS, capture_output=True, text=True)
    check("1 SHA256SUMS_gen_sand_v2", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(SS / "SHA256SUMS_gen_sand_v2") if l.strip()}
    check("1 files", names == {"gen_sand.py", "run_gen_sand.sh", "tests/test_gen_sand.py", "README_gen_sand.md"}, names)
    check("1 bash -n", subprocess.run(["bash", "-n", str(SS / "run_gen_sand.sh")]).returncode == 0)


T24 = r'''
import json, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
import gen_sand as G
am = all(abs(np.prod(d) / (a * G.BASE_N) - 1) <= 0.02 and abs((d[1] / np.sqrt(d[0] * d[2])) / (10 / 28) - 1) <= 0.053 for _, a, d in G.AMOUNTS)
c = G.counts(False)
cnt = (c["a100_train"] == 900 and c["a075_train"] == 300 and c["a150_train"] == 300 and all(c[f"{n}_test"] == 50 and c[f"{n}_dec"] == 150 for n, _, _ in G.AMOUNTS)
       and G.counts(True)["a100_train"] == 1800 and len(c) == 17)
seeds = [G.seed_of(s, i, k) for s in c for i in (0, 1, c[s] - 1) for k in (0, 9)]
frames = G.FRAMES == {"train": 65, "dec": 65, "test": 276} and G.PUSHES == {65: 3, 276: 13}
still, step_ok, dir_ok, act_ok = True, True, True, True
for i in range(60):
    for nf in (65, 276):
        p = G.board_path(np.random.default_rng(i), nf)
        a = G.actions_of(p)
        still = still and p.shape == (nf, 3) and np.allclose(p[: G.REST + 1], p[0]) and abs(np.hypot(p[0, 0], p[0, 1]) - 2.3) < 1e-9
        mv = np.hypot(a[:, 0], a[:, 1])
        step_ok = step_ok and mv.max() <= 0.117 + 1e-6 and mv.max() < G.CLIP and np.abs(a[:, 2]).max() <= np.deg2rad(4.5) + 1e-6
        m = mv > 1e-3
        yaw = p[1:, 2][m]
        dir_ok = dir_ok and np.abs(G.wrap(np.arctan2(a[m, 0], a[m, 1]) - yaw)).max() < 1e-3
        act_ok = act_ok and np.allclose(a[:, :2], np.diff(p[:, :2], axis=0), atol=1e-6)
pos = np.array([[0.0, 0.9, 0.1], [0.35, 0.9, 0.0], [0.6, 0.9, 0.0], [0.0, 0.9, 0.3], [0.0, 3.0, 0.0]])
t0 = G.touches(pos, 0.0, 0.0, 0.0)
t90 = G.touches(pos, 0.0, 0.0, np.pi / 2)
import numpy as _np
order = G.tasks_of(["a100_dec", "a100_test", "a100_train", "a075_train"], {"a100_dec": 2, "a100_test": 2, "a100_train": 3, "a075_train": 2})
want = [("a100_train", 0), ("a075_train", 0), ("a100_train", 1), ("a075_train", 1), ("a100_train", 2), ("a100_test", 0), ("a100_test", 1), ("a100_dec", 0), ("a100_dec", 1)]
V = _np.eye(4); P = _np.eye(4); P[3, 3] = 1.0
inside = G.in_view(_np.array([[0.2, -0.3, 0.0], [0.9, 0.9, 0.0]]), V.T.ravel(), P.T.ravel())
outside = G.in_view(_np.array([[0.2, -0.3, 0.0], [1.2, 0.0, 0.0]]), V.T.ravel(), P.T.ravel())
print("RESULT " + json.dumps({"am": bool(am), "cnt": bool(cnt), "seeds": len(set(seeds)) == len(seeds), "frames": bool(frames), "still": bool(still),
                              "step": bool(step_ok), "dir": bool(dir_ok), "act": bool(act_ok), "t0": t0, "t90": t90, "order": order == want, "view": [inside, outside]}))
'''


def t2_4():
    r = run(T24, [SS])
    check("2 dims within 2 % of amount x 7,840 with the height / base ratio", r.get("am") is True, r)
    check("2 S counts, --full, 17 splits", r.get("cnt") is True, r)
    check("2 seeds distinct; frames and pushes", r.get("seeds") is True and r.get("frames") is True, r)
    check("3 still start at radius 2.3", r.get("still") is True, r)
    check("3 move <= 0.117, turn <= 4.5 deg; move direction = yaw; action = pose difference", r.get("step") and r.get("dir") and r.get("act"), r)
    # board at yaw 0: half extents x 0.4, z 0.05 (+ radius 0.075): the points (0, .9, .1), (.35, .9, 0) count; yaw 90 deg swaps the axes: (0, .9, .1), (0, .9, .3)
    check("4 order of work: train, test, dec; number first; in_view", r.get("order") is True and r.get("view") == [True, False], r)
    check("4 touches in the board frame", r.get("t0") == 2 and r.get("t90") == 2, r)


FAKE = r'''
import json, os, sys, types
import numpy as np
sys.path.insert(0, sys.argv[1])
td = sys.argv[2]
pf = types.ModuleType("pyflex")
state = {"n": 0, "calls": 0, "bad": False}
pf.set_screenWidth = pf.set_screenHeight = pf.set_light_dir = pf.set_light_fov = pf.init = pf.set_camPos = pf.set_camAngle = pf.add_box = pf.set_shape_states = lambda *a, **k: None
def set_scene(idx, params):
    state["pos"] = None
    state["n"] = int(params[7]) * int(params[8]) * int(params[9]); state["calls"] += 1
pf.set_scene = set_scene
def step(): pass
pf.step = step
def get_positions():
    if state.get("pos") is None:
        p = np.zeros((20, 4)); p[:, 0] = np.linspace(-0.2, 0.2, 20); p[:, 1] = 0.1
    else:
        p = state["pos"].copy()
    if state["bad"] and state["calls"] == 1:
        p[0, 0] = np.nan
    return p.ravel()
pf.get_positions = get_positions
def set_positions(x):
    state["pos"] = np.asarray(x, float).reshape(-1, 4).copy(); state["jit"] = float(np.abs(state["pos"][:, 2]).max())
pf.set_positions = set_positions
pf.get_n_particles = lambda: state["n"]
def render(render_depth=True):
    f = np.full((512, 512, 5), 220, np.float32); f[100:140, 100:150, :3] = (165, 156, 124)
    return f.ravel()
pf.render = render
pf.__file__ = __file__ if "__file__" in dir() else os.path.join(td, "fake_pyflex.so")
open(os.path.join(td, "fake_pyflex.so"), "w").write("x")
pf.__file__ = os.path.join(td, "fake_pyflex.so")
sys.modules["pyflex"] = pf
import gen_sand as G
G.IMG_N = None
out = os.path.join(td, "gen")
state["bad"] = True
assert G.main([out, "--splits", "a100_train", "--n", "2"]) == 0
state["bad"] = False
assert G.main([out, "--splits", "a050_test", "--n", "1"]) == 0
j0 = json.load(open(os.path.join(out, "a100_train", ".meta", "episode_00000.json")))
j1 = json.load(open(os.path.join(out, "a050_test", ".meta", "episode_00000.json")))
need = {"video_path", "actions", "poses", "length", "seed", "attempt", "amount", "n_particles", "dims", "settle_steps", "steps_per_frame",
        "settle_speed_f3", "collapse_disp", "height_diff_p99", "jitter_frac", "start_r", "touch_fraction", "touch_counts", "pile_f0", "start_overlap", "px_f0", "px_f3", "px_last", "pyflex_so_sha256", "gen_utc", "t_s"}
retry = j0["attempt"] == 1 and j0["seed"] == G.seed_of("a100_train", 0, 1)
before = state["calls"]
assert G.main([out, "--splits", "a100_train", "--n", "2"]) == 0
skipped = state["calls"] == before
st = G.status(out, ["a100_train", "a050_test"], {"a100_train": 2, "a050_test": 1})
merged = G.merge(out, ["a100_train", "a050_test"])
import torch
m = torch.load(os.path.join(out, "a100_train", "metadata.pt"), map_location="cpu", weights_only=True)
import decord
vr = decord.VideoReader(os.path.join(out, "a050_test", "episode_00000.mp4"))
print("RESULT " + json.dumps({"keys": sorted(need - set(j0)) + sorted(need - set(j1)), "len": [j0["length"], j1["length"], len(vr), list(vr[0].shape)],
                              "shape": [np.shape(j0["actions"]), np.shape(j1["actions"]), np.shape(j1["poses"])], "amount": [j0["amount"], j0["n_particles"], j1["amount"], j1["n_particles"]],
                              "retry": bool(retry), "skipped": bool(skipped), "st": st, "merged": merged, "act_t": str(m[0]["actions"].dtype), "paths": [e["video_path"] for e in m]}))
'''


def t5():
    r = run(FAKE, [SS, TD])
    check("5 json keys", r.get("keys") == [], r)
    check("5 frames 65 / 276, video 512 x 512", r.get("len") == [65, 276, 276, [512, 512, 3]], r)
    check("5 actions (T, 3), poses (frames, 3)", r.get("shape") == [[64, 3], [275, 3], [276, 3]], r)
    check("5 amount and particle count", r.get("amount") == [1.0, 7840, 0.5, 3872], r)
    check("5 unstable first attempt redrawn with seed + 10,000; second run skips", r.get("retry") is True and r.get("skipped") is True, r)
    check("5 status and merge; metadata.pt weights_only, float32 actions, names in order",
          r.get("st") == {"a100_train": {"asked": 2, "made": 2}, "a050_test": {"asked": 1, "made": 1}} and r.get("merged") == {"a100_train": 2, "a050_test": 1}
          and r.get("act_t") == "torch.float32" and r.get("paths") == ["episode_00000.mp4", "episode_00001.mp4"], r)


def t7():
    code = r'''
import json, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
import gen_sand as G
x = np.arange(-0.6, 0.6, 0.075); X, Z = np.meshgrid(x, x)
blk = np.array([[a, h, b] for a, b in zip(X.ravel(), Z.ravel()) for h in np.arange(0.075, 0.7, 0.075)])
r = np.hypot(X, Z).ravel()
cone = np.array([[a, h, b] for a, b, rr in zip(X.ravel(), Z.ravel(), r) for h in np.arange(0.0375, max(0.04, 0.45 * (1 - rr / 0.6)), 0.075)])
print("RESULT " + json.dumps({"block": G.height_diff_p99(blk), "cone": G.height_diff_p99(cone), "max": G.HEIGHT_DIFF_MAX, "cell": G.CELL}))
'''
    r = run(code, [SS])
    check("7 V-collapse (3): a block with vertical faces fails, a cone passes; cell 0.15, limit 0.225",
          r.get("block", 0) >= r.get("max", 9) > r.get("cone", 9) and abs(r.get("cell", 0) - 0.15) < 1e-12 and abs(r.get("max", 0) - 0.225) < 1e-12, r)


def t6():
    code = r'''
import json, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
import gen_sand as G
img = np.zeros((4, 4, 3), np.uint8)
img[0] = (165, 156, 124); img[1] = (220, 220, 220); img[2] = (66, 66, 66); img[3] = (255, 241, 191)
m = G.sand_mask(img)
print("RESULT " + json.dumps({"rows": [int(m[i].sum()) for i in range(4)]}))
'''
    r = run(code, [SS])
    check("6 mask: sand colours yes, floor and board grey no", r.get("rows") == [4, 0, 0, 4], r)


try:
    for t in (t1, t2_4, t5, t6, t7):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
