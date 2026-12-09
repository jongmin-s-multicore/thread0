"""Test of the long-episode generation (gen_long.py, run_gen_long.sh; design results/lab/design/20261208_long_rollout/design.md 2, 13; Coder 2026-12-08). CPU only:
the FleX environment is replaced by a fake one (no pyflex, no GPU). Outputs in a temporary folder. No result value is printed.
  1 SHA256SUMS_gen_long holds the four files; bash -n
  2 --vact: the first 64 steps of sample_long are actions_ood.sample_parts of the same stream, bit for bit (100 seeds)
  3 seeds: 90,000,000 + 100,000 * s_idx + i; check_seeds counts an overlap with a stored seed and a stored file with a wrong seed (rc 1)
  4 order of work: the number i of every size before i + 1, design 2's first group (ind, a160, a420, a010) first
  5 generate with the fake env (LR_N_ACT 20): every episode has mp4 and json with the keys, length n + 1, actions (n, 8), the seed and x0 rule; an unstable
    episode gets only an .unstable json (no second attempt); a second run skips everything; status counts made / unstable and marks a size over 30 % unread
  6 clean_claims removes the claim of an unfinished episode only
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
         envs/dino_wm/bin/python results/long_rollout/tests/test_gen_long.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
LR = HERE.parent
ROOT = LR.parents[1]
PY = ROOT / "envs" / "dino_wm" / "bin" / "python"
base = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
TD = Path(tempfile.mkdtemp(prefix="gen_long_", dir=base))
FAILS, N = [], [0]
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="", DINO_WORK=str(ROOT), OMP_NUM_THREADS="2")


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-500:]})" if info and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def run(code, args=(), env=None):
    return subprocess.run([str(PY), "-c", code] + [str(x) for x in args], capture_output=True, text=True, env=env or ENV, cwd=str(TD))


def res(p):
    line = [l for l in p.stdout.split("\n") if l.startswith("RESULT ")]
    return json.loads(line[-1][7:]) if line else {}


def t1():
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_gen_long"], cwd=LR, capture_output=True, text=True)
    check("1 SHA256SUMS_gen_long", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(LR / "SHA256SUMS_gen_long") if l.strip()}
    check("1 SHA256SUMS_gen_long files", names == {"gen_long.py", "run_gen_long.sh", "tests/test_gen_long.py", "README_gen_long.md"}, names)
    check("1 bash -n", subprocess.run(["bash", "-n", str(LR / "run_gen_long.sh")]).returncode == 0)


def t2():
    p = subprocess.run([str(PY), str(LR / "gen_long.py"), "--vact", "--n_check", "100"], capture_output=True, text=True, env=ENV)
    r = json.loads(p.stdout.strip().split("\n")[-1]) if p.stdout.strip() else {}
    check("2 --vact: first 64 steps equal actions_ood.sample_parts (100 seeds)", p.returncode == 0 and r.get("passed") is True and r.get("checked") == 100, p.stderr[-300:])


SEEDS = r'''
import json, os, sys
sys.path.insert(0, sys.argv[1])
import gen_long as G
td = sys.argv[2]
form = all(G.reset_seed(s, i) == 90_000_000 + 100_000 * k + i for k, s in enumerate(G.SIZE_ORDER) for i in (0, 7, 49))
old = os.path.join(td, "old", "x_test", ".meta"); os.makedirs(old, exist_ok=True)
json.dump({"seed": G.reset_seed("a420", 3)}, open(os.path.join(old, "episode_00000.json"), "w"))
new = os.path.join(td, "newdata"); os.makedirs(os.path.join(new, "ind_long", ".meta"), exist_ok=True)
json.dump({"seed": 123, "size": "ind"}, open(os.path.join(new, "ind_long", ".meta", "episode_00002.json"), "w"))
r = G.check_seeds(new, list(G.SIZE_ORDER), 10, existing=(os.path.join(td, "old"),))
r0 = G.check_seeds(os.path.join(td, "none"), list(G.SIZE_ORDER), 10, existing=(os.path.join(td, "empty"),))
print("RESULT " + json.dumps({"form": form, "overlap": r["existing"][os.path.join(td, "old")]["overlap_with_candidates"], "wrong": r["new_stored_with_a_wrong_seed"],
                              "total": G.overlap_of(r), "clean": G.overlap_of(r0), "missing_root_listed": r0["existing_roots_missing"] == [os.path.join(td, "empty")]}))
'''


def t3():
    r = res(run(SEEDS, [LR, TD]))
    check("3 seed formula", r.get("form") is True, r)
    check("3 check_seeds: one overlap and one wrong stored seed counted", r.get("overlap") == 1 and r.get("wrong") == 1 and r.get("total") == 2, r)
    check("3 check_seeds: no overlap without stored seeds; a missing root is listed", r.get("clean") == 0 and r.get("missing_root_listed") is True, r)


def t4():
    code = r'''
import json, sys
sys.path.insert(0, sys.argv[1])
import gen_long as G
t = G.tasks_of(["a010", "ind", "a420", "a026", "a160"], 3)
print("RESULT " + json.dumps({"t": t}))
'''
    r = res(run(code, [LR]))
    want = [[s, i] for i in range(3) for s in ("ind", "a160", "a420", "a010", "a026")]
    check("4 order of work: number first, first group first", r.get("t") == want, r)


FAKE = r'''
import json, os, sys, types
import numpy as np
sys.path.insert(0, sys.argv[1])
td, bad_seed = sys.argv[2], int(sys.argv[3])
ce = types.ModuleType("cloth_env"); ce.N_FRAMES = 65
ce.SIZES = {s: {"x0": (0.29, 0.44), "width": 0.609} for s in ("a010", "a026", "a040", "a060", "ind", "a160", "a200", "a248")}
ce.ball_start = lambda size: (0.616, -0.318, 0.306)
class Env:
    info = {"cloth_dimx": 10, "cloth_dimy": 12}
    def reset(self, seed, size, x0): self.seed, self.t, self.fail = seed, 0, ""
    def render(self): return np.zeros((8, 8, 3), np.uint8)
    def step(self, a): self.t += 1; return np.full((8, 8, 3), self.t % 255, np.uint8)
    def healthy(self):
        if self.seed == bad_seed and self.t >= 5:
            self.fail = "nan"; return False
        return True
ce.ClothMoveEnv = Env
cl = types.ModuleType("cloth_env_ladder")
cl.load_scales = lambda p: {"a010": 0.3464, "a420": 1.8635}
def reg(d):
    for k in d: ce.SIZES[k] = {"x0": (0.29, 0.44), "width": 0.609 * d[k]}
cl.register = reg
gd = types.ModuleType("gen_dataset")
def wv(path, frames):
    open(path, "wb").write(np.ascontiguousarray(frames).tobytes()[:64])
gd.write_video = wv
gl = types.ModuleType("gen_ladder"); gl.action_seed = lambda seed, k: [int(seed), 17, int(round(10 * k))]
sys.modules.update(cloth_env=ce, cloth_env_ladder=cl, gen_dataset=gd, gen_ladder=gl)
import gen_long as G
out = os.path.join(td, "gen")
argv = [out, "--scales", "x.json", "--sizes", "ind,a420", "--n", "3", "--claim", "--name", "t1"]
assert G.main(argv) == 0
import glob
metas = sorted(glob.glob(os.path.join(out, "*_long", ".meta", "*.json")))
unst = sorted(glob.glob(os.path.join(out, "*_long", ".unstable", "*.json")))
keys_ok, len_ok, seed_ok = True, True, True
need = {"video_path", "actions", "commanded_actions", "length", "n_steps", "seed", "action_seed", "x0", "size", "s_idx", "number", "scale_s", "cloth_dimx",
        "cloth_dimy", "n_attempts", "clipped_steps", "clipped_steps_first64", "clip_fraction", "gen_worker", "gen_host", "gen_utc", "t_sim_s", "t_enc_s"}
for f in metas:
    j = json.load(open(f))
    keys_ok = keys_ok and need <= set(j)
    len_ok = len_ok and j["length"] == G.N_ACT + 1 and np.asarray(j["actions"]).shape == (G.N_ACT, 8)
    x0 = float(np.random.default_rng(j["seed"]).uniform(0.29, 0.44))
    seed_ok = seed_ok and j["seed"] == G.reset_seed(j["size"], j["number"]) and abs(j["x0"] - round(x0, 5)) < 1e-9
    mp4 = os.path.join(os.path.dirname(os.path.dirname(f)), j["video_path"])
    keys_ok = keys_ok and os.path.exists(mp4)
u = [json.load(open(f)) for f in unst]
assert G.main(argv) == 0
st = G.status(out, ["ind", "a420"], 3)
print("RESULT " + json.dumps({"metas": len(metas), "unstable": [(x["size"], x["number"], x["fail_step"]) for x in u], "keys": keys_ok, "len": len_ok, "seed": seed_ok,
                              "st": {k: [v["made"], v["unstable"], v["to_do"], v["unread_generation"]] for k, v in st.items()},
                              "unstable_has_no_video": not glob.glob(os.path.join(out, "a420_long", "episode_00001.mp4"))}))
'''


def t5():
    env = dict(ENV, LR_N_ACT="20")
    bad = 90_000_000 + 100_000 * 8 + 1                 # a420 number 1
    r = res(run(FAKE, [LR, TD, bad], env))
    check("5 five episodes written, one unstable at its step (no second attempt)", r.get("metas") == 5 and r.get("unstable") == [["a420", 1, 5]], r)
    check("5 json keys, video file, length n + 1, actions (n, 8)", r.get("keys") is True and r.get("len") is True, r)
    check("5 seed and x0 rule", r.get("seed") is True, r)
    check("5 status: made, unstable, to do; a420 unread (1 of 3 > 30 %)", r.get("st") == {"ind": [3, 0, 0, False], "a420": [2, 1, 0, True]}, r)
    check("5 the unstable episode has no video", r.get("unstable_has_no_video") is True, r)


def t6():
    code = r'''
import json, os, sys
sys.path.insert(0, sys.argv[1])
import gen_long as G
out = os.path.join(sys.argv[2], "cc"); cd = os.path.join(out, ".claim"); os.makedirs(cd)
for i in (0, 1):
    open(os.path.join(cd, f"ind_long_episode_{i:05d}"), "w").close()
d, mp4, meta = G.paths(out, "ind", 0); os.makedirs(os.path.dirname(meta)); open(mp4, "w").close(); open(meta, "w").close()
n = G.clean_claims(out, ["ind"], 2)
print("RESULT " + json.dumps({"n": n, "left": sorted(os.listdir(cd))}))
'''
    r = res(run(code, [LR, TD]))
    check("6 clean_claims removes only the unfinished claim", r.get("n") == 1 and r.get("left") == ["ind_long_episode_00000"], r)


try:
    for t in (t1, t2, t3, t4, t5, t6):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
