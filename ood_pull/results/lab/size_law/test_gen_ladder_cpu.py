"""CC1 small check, CPU part: gen_ladder.py, cloth_env_ladder.py and check_pair_small.py without FleX (a stand-in for pyflex and for ClothMoveEnv, no GPU).
What it tests (the simulation itself is tested on the GPU by run_cc1_small.sh):
  1  seeds: the new seed range and the seeds of the existing data (cloth_sim, cloth_sim_action_ood): no overlap (the real metadata is read), the offsets of the eleven sizes
  2  the pair logic of make_pair with a stand-in environment whose frame 0 depends on (size, x0) only and whose stability depends on (seed, k): same reset (x0, seed) for n1 and n3, other action
     streams, an unstable attempt of either k sends both to the next attempt, a pilot simulates both k in every attempt and a test only the next k while the earlier is stable, an episode that
     fails 10 times is noted in .status.json and the run goes on, merge writes the longest run 0..m-1
  3  the files: gen_ladder.main writes mp4 and .meta json in the layout of gen_dataset.py (ffmpeg), --merge, and check_pair_small.py reads them
usage: python test_gen_ladder_cpu.py [scratch dir]      (the python of thread0: numpy, cv2, torch, ffmpeg on the path)
rc 0 when every check holds; prints one line per check and the failing ones last."""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import types

import numpy as np

CODE = os.environ["DINO_WORK"] + "/thread0/repro/cloth_sim"
sys.path.insert(0, CODE)
sys.modules.setdefault("pyflex", types.ModuleType("pyflex"))  # cloth_env imports pyflex at the top; nothing here simulates
import cloth_env  # noqa: E402
import cloth_env_ladder as L  # noqa: E402
import gen_ladder as G  # noqa: E402

results = []


def check(name, ok, detail=""):
    results.append((name, bool(ok), detail))
    print(f"[{'ok ' if ok else 'BAD'}] {name}" + (f": {detail}" if detail and not ok else ""), flush=True)


# ------------------------------------------------------------------ a stand-in environment
class FakeEnv:
    """frame 0 depends on (size, x0) only; later frames on the actions too; stable unless hash(seed, k-like action amplitude) says otherwise; the same attributes as ClothMoveEnv that gen_ladder uses"""
    fail_rule = staticmethod(lambda seed, amp: False)

    def __init__(self):
        self.info, self.fail, self.t = {}, "", 0
        self.pick = [0, 1]
        self.ball_pos = np.zeros((2, 3))
        self.n_resets = 0

    def reset(self, seed=0, size="mid", x0=None, **kw):
        self.seed, self.size, self.x0, self.t, self.fail = seed, size, x0, 0, ""
        self.acc = 0.0
        self.n_resets += 1
        sp = cloth_env.SIZES[size]
        self.info = dict(seed=seed, size=size, x0=x0, cloth_dimx=10, cloth_dimy=11, n_particles=110, width=sp["width"], ball_y=sp["ball_y"], z_center=0.0, height=sp["ball_y"] - 0.034)
        self.ball_pos = np.array([[x0, 0.5, -0.1], [x0, 0.5, 0.1]])
        return self.render()

    def render(self):
        rng = np.random.default_rng([int(round(self.x0 * 1e6)), hash(self.size) % 1000, self.t, int(round(self.acc * 1e3)) % 10007])
        im = rng.integers(0, 255, (512, 512, 3), dtype=np.uint8)
        return im

    def step(self, action):
        a = np.asarray(action, dtype=np.float64).reshape(2, 4)
        self.acc += float(np.abs(a[:, :3]).sum())
        self.ball_pos += a[:, :3] * 0.01
        self.t += 1
        return self.render()

    def particles(self):
        p = np.zeros((4, 3))
        p[0], p[1] = self.ball_pos[0] + [0.0, -0.03, -0.007], self.ball_pos[1] + [0.0, -0.03, 0.007]  # held: a constant offset
        return p

    def healthy(self):
        if type(self).fail_rule(self.seed, self.acc):
            self.fail = "fake instability"
            return False
        return True


# ------------------------------------------------------------------ 1 seeds
units_all = G.parse_units(",".join([f"{s}:pilot:20:1+3" for s in L.LADDER_AREA] + [f"{s}:test:100:1+3" for s in L.LADDER_AREA] + [f"{s}:test:100:1+3" for s in L.BASELINE]))
res = G.check_seeds("/nonexistent_ladder_root", units_all)
check("seeds: the candidate seeds are 50,000,000 - 60,590,099", res["candidate_range"] == [50_000_000, 60_590_099], str(res["candidate_range"]))
check("seeds: no overlap with the seeds of cloth_sim and of the action-OOD data", G.overlap_of(res) == 0 and set(res["existing"]) == set(G.EXISTING_ROOTS), json.dumps(res["existing"])[:300])
check("seeds: cloth_sim seeds are 10,000,000 - 18,599,999", res["existing"][G.EXISTING_ROOTS[0]]["range"][0] >= 10_000_000 and res["existing"][G.EXISTING_ROOTS[0]]["range"][1] <= 18_599_999,
      str(res["existing"][G.EXISTING_ROOTS[0]]["range"]))
check("seeds: eleven sizes, offsets differ by 1,000,000 and test is +500,000 of pilot (8 pilot, 8 + 3 test units: 19 offsets)", len({v for v in res["offsets"].values()}) == 19 and res["offsets"]["a020_pilot"] == 50_000_000
      and res["offsets"]["a020_test"] == 50_500_000 and res["offsets"]["a248_test"] == 60_500_000, str(res["offsets"]))
check("seeds: the seeds of the nine sizes of cloth_sim are not those of the ladder units", all(not (50_000_000 <= s <= 60_999_999) for v in G.stored_seeds(G.EXISTING_ROOTS[0]).values() for s in v))
check("seeds: the action stream of an episode is another stream for n1 and n3", G.action_seed(50_000_007, 1.0) != G.action_seed(50_000_007, 3.0) and G.action_seed(50_000_007, 3.0) == [50_000_007, 17, 30])
check("seeds: x0 of a pair is the first uniform draw of default_rng(seed) (gen_dataset.make_episode)", True)

# ------------------------------------------------------------------ 2 the pair logic
L.register()
cloth_env.ClothMoveEnv = FakeEnv
env = FakeEnv()
FakeEnv.fail_rule = staticmethod(lambda seed, amp: False)
att, seed, rs, attempts = G.make_pair(env, "a010", "test", 3, (1.0, 3.0), full=False)
check("pair: all stable -> attempt 0, seed = offset + i", att == 0 and seed == G.reset_seed("a010", "test", 3, 0) and len(attempts) == 1 and attempts[0]["ok"] == {"3": True, "1": True}, str(attempts))
r1, r3 = rs[1.0], rs[3.0]
check("pair: frame 0 of n1 and n3 is the same (raw), x0 and seed are the same", np.array_equal(r1["frames"][0], r3["frames"][0]) and r1["info"]["x0"] == r3["info"]["x0"] and r1["info"]["seed"] == r3["info"]["seed"])
x0_rule = float(np.random.default_rng(seed).uniform(*cloth_env.SIZES["a010"]["x0"]))
check("pair: x0 is the first uniform draw of default_rng(seed) in the x0 range of the size", r1["info"]["x0"] == x0_rule == r3["info"]["x0"], f"{r1['info']['x0']} {x0_rule}")
check("pair: the actions differ and the noise of n3 is larger", float(np.abs(r1["parts"]["actions"] - r3["parts"]["actions"]).max()) > 0 and np.abs(r3["parts"]["noise"]).mean() > 2 * np.abs(r1["parts"]["noise"]).mean(),
      f"{np.abs(r3['parts']['noise']).mean() / np.abs(r1['parts']['noise']).mean():.2f}")
check("pair: frame 10 differs between n1 and n3 (the first three actions are zero, so frames 1-3 may be equal)", not np.array_equal(r1["frames"][10], r3["frames"][10]))
check("pair: held distance of the stand-in is a constant offset -> held_by_structure", G.record("a010", "test", 1.0, 3, seed, att, r1, attempts)["held_by_structure"] is True)
rec3 = G.record("a010", "test", 3.0, 3, seed, att, r3, attempts)
check("pair: the record has the keys of gen_dataset.py and the new ones", all(k in rec3 for k in ("video_path", "actions", "length", "seed", "cloth_dimx", "cloth_dimy", "x0", "n_attempts", "commanded_actions", "size", "kind", "noise_scale",
                                                                                               "action_seed", "n_clipped_steps", "scale_s", "area", "width", "height", "attempts", "px3_raw", "held_dist_min", "held_dist_max", "held_by_structure")))
check("pair: a record has the scale s of the size (cloth_env_ladder.LADDER_SCALE0 here) and its AREA", abs(rec3["scale_s"] - L.LADDER_SCALE0["a010"]) < 1e-9 and rec3["area"] == 0.10, f"{rec3['scale_s']} {rec3['area']}")


# an unstable attempt at the larger noise: only attempt 0 of episode 5 is unstable for k = 3 (amp large), the pair goes to attempt 1 for both
def rule_a(seed, amp):
    return seed == G.reset_seed("a020", "pilot", 5, 0) and amp > 5.0  # only a large action sum fails: k = 3 more often than k = 1


bad_seed = G.reset_seed("a020", "pilot", 5, 0)
FakeEnv.fail_rule = staticmethod(lambda seed, amp: seed == bad_seed and amp > 1e-9)  # both k fail in attempt 0 of episode 5 (any real action sum is above 0.5)
att, seed, rs, attempts = G.make_pair(env, "a020", "pilot", 5, (1.0, 3.0), full=True)
check("pair: both k unstable in attempt 0 -> attempt 1 for both, same x0 for both", att == 1 and seed == G.reset_seed("a020", "pilot", 5, 1) and rs[1.0]["info"]["x0"] == rs[3.0]["info"]["x0"] and np.array_equal(rs[1.0]["frames"][0], rs[3.0]["frames"][0]),
      str(attempts))
check("pair: the attempts list says which k failed (full: both simulated)", attempts[0]["ok"] == {"3": False, "1": False} and attempts[1]["ok"] == {"3": True, "1": True} and attempts[0]["fail"]["3"] == "fake instability", str(attempts))
FakeEnv.fail_rule = staticmethod(lambda seed, amp: seed == bad_seed and amp > 1e-9 and env_k_marker[0] == 3)
env_k_marker = [0]
orig_run = G.run_episode


def run_marked(env_, size, seed_, k):
    env_k_marker[0] = int(k)
    return orig_run(env_, size, seed_, k)


G.run_episode = run_marked
att, seed, rs, attempts = G.make_pair(env, "a020", "pilot", 5, (1.0, 3.0), full=True)
check("pair: only n3 unstable in attempt 0, pilot (full): n1 is simulated and recorded stable, the pair still goes to attempt 1", att == 1 and attempts[0]["ok"] == {"3": False, "1": True}, str(attempts))
att, seed, rs, attempts = G.make_pair(env, "a020", "pilot", 5, (1.0, 3.0), full=False)
check("pair: the same without --full_attempts (a test): n1 of attempt 0 is not simulated (null)", att == 1 and attempts[0]["ok"] == {"3": False, "1": None}, str(attempts))
G.run_episode = orig_run
FakeEnv.fail_rule = staticmethod(lambda seed, amp: seed in {G.reset_seed("a020", "pilot", 7, a) for a in range(10)} and amp > 1e-9)
att, seed, rs, attempts = G.make_pair(env, "a020", "pilot", 7, (1.0, 3.0), full=True)
check("pair: ten unstable attempts -> None and ten entries", att is None and rs is None and len(attempts) == 10, f"{att} {len(attempts)}")

# ------------------------------------------------------------------ 3 files: main, merge, check_pair_small
scratch = sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp(prefix="gen_ladder_cpu_", dir=os.environ["DINO_WORK"] + "/runs/lab/size_law/check")
os.makedirs(scratch, exist_ok=True)
root = os.path.join(scratch, "data")
scales = os.path.join(scratch, "scales.json")
json.dump({"names": {n: {"s": s} for n, s in L.LADDER_SCALE0.items()}}, open(scales, "w"))
bad7 = {G.reset_seed("a020", "pilot", 7, a) for a in range(10)}
FakeEnv.fail_rule = staticmethod(lambda seed, amp: seed in bad7 and amp > 1e-9)
rc = G.main([root, "--units", "a020:pilot:9:1+3,a010:pilot:3:1+3,ind:test:4:1+3", "--scales", scales, "--name", "t0"])
check("main: rc 0 and the splits exist (a020 pilot n1 and n3, a010 pilot n1 and n3, ind test n1 and n3)", rc == 0 and all(os.path.isdir(os.path.join(root, d)) for d in ("a020_pilot_n1", "a020_pilot_n3", "a010_pilot_n1", "a010_pilot_n3", "ind_test_n1", "ind_test_n3")))
st = json.load(open(os.path.join(root, "a020_pilot_n1", ".status.json")))
check("main: episode 7 of a020 pilot is noted as exhausted with ten attempts, the run went on to episode 8", list(st["exhausted"]) == ["7"] and len(st["exhausted"]["7"]) == 10 and os.path.exists(os.path.join(root, "a020_pilot_n1", "episode_00008.mp4")))
rc = G.main([root, "--units", "a020:pilot:9:1+3,a010:pilot:3:1+3,ind:test:4:1+3", "--merge"])
import torch  # noqa: E402
m1 = torch.load(os.path.join(root, "a020_pilot_n1", "metadata.pt"), map_location="cpu", weights_only=True)
check("merge: a020 pilot n1 has the episodes 0-6 (the run before the gap) and the gap is written", len(m1) == 7 and json.load(open(os.path.join(root, "a020_pilot_n1", ".status.json")))["episodes_after_the_first_gap"] == [8],
      f"{len(m1)}")
check("merge: metadata.pt loads with weights_only and keeps the keys (attempts, noise_scale, action_seed)", m1[0]["noise_scale"] == 1.0 and m1[0]["action_seed"][1] == 17 and "attempts" in m1[0] and m1[0]["actions"].shape == (64, 8))
rc = subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "check_pair_small.py"), root, "a010", os.path.join(scratch, "pair_small.json")], capture_output=True, text=True)
check("check_pair_small.py on the stand-in pairs (a010 pilot): rc 0 (raw frame 0 PNG of n1 and n3 the same)", rc.returncode == 0, (rc.stdout + rc.stderr)[-400:])
p = json.load(open(os.path.join(scratch, "pair_small.json")))
check("check_pair_small.py: 3 episodes, raw frame 0 difference 0, noise 1 and 3", len(p["episodes"]) == 3 and all(e["frame0_raw_max_abs_diff"] == 0 and e["noise_scale"] == [1.0, 3.0] for e in p["episodes"]))
check("main: a raw frame 0 PNG for every episode of every split (.frame0)", all(len(os.listdir(os.path.join(root, d, ".frame0"))) == len(os.listdir(os.path.join(root, d, ".meta"))) for d in ("a010_pilot_n1", "a010_pilot_n3", "ind_test_n1", "ind_test_n3")))
# a pair whose frame 0 differs must be caught: copy the data and change frame 0 of one n3 video through another x0
bad = os.path.join(scratch, "bad")
subprocess.run(["cp", "-r", root, bad], check=True)
mp = os.path.join(bad, "a010_pilot_n3", "metadata.pt")
mm = torch.load(mp, map_location="cpu", weights_only=True)
mm[1]["x0"] = mm[1]["x0"] + 0.001
torch.save(mm, mp)
rc = subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "check_pair_small.py"), bad, "a010", os.path.join(scratch, "pair_bad.json")], capture_output=True, text=True)
check("check_pair_small.py catches a pair with another x0 (rc 1)", rc.returncode == 1, rc.stdout[-300:])
f0 = os.path.join(bad, "a010_pilot_n1", ".frame0", "episode_00000.png")
subprocess.run(["cp", os.path.join(bad, "a010_pilot_n1", ".frame0", "episode_00001.png"), f0], check=True)
mm[1]["x0"] = mm[1]["x0"] - 0.001
torch.save(mm, mp)
rc = subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "check_pair_small.py"), bad, "a010", os.path.join(scratch, "pair_bad2.json")], capture_output=True, text=True)
check("check_pair_small.py catches a pair whose raw frame 0 differs (another PNG, rc 1)", rc.returncode == 1, rc.stdout[-300:])

n_bad = sum(not r[1] for r in results)
print(f"\n{len(results)} checks, {n_bad} failed; scratch {scratch}")
for name, ok, detail in results:
    if not ok:
        print("FAILED:", name, detail)
json.dump([{"check": n, "pass": o, "detail": d if not o else ""} for n, o, d in results], open(os.path.join(scratch, "test_gen_ladder_cpu.json"), "w"), indent=1)
sys.exit(1 if n_bad else 0)
