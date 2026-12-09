"""Test of sand_prep.py and sand_train.py (design 20261209_multi_amount; Coder0 2026-12-08). CPU, dino_wm env, cwd thread0-clothsize: made-up raw splits
(65-frame 64 x 64 mp4, (64, 3) actions), two episodes per split. Outputs in a temporary folder. No result value is printed.
  1 SHA256SUMS_sand_prep holds the files
  2 roots / vlist / actions for both rows: symlinked episodes, metadata.pt (float32 (64, 3), source fields), V-list passed, h5 layout and json episodes
  3 cache (CPU DINOv2): train_tokens (E x 65, 196, 384) float16, train_actions (E x 64, 3) = the dataset's normalized actions, index fields, CACHE_DONE
  4 slim: predictor_multi.py --list_only accepts it (action statistics equal, training list = every episode)
  5 stats and PT-C: sand_train stats; sand_train train 3 steps on CPU writes config.json (parameters, action mean/std) and sand_inputs.json
  6 dino_model: a freshly built model's weights saved in predictor_multi's form load strictly, and rollout from one frame of tokens with 9 actions gives (1, 10)
    frames
  7 dec: dec_tokens (14 x 13, 196, 384), dec_frames uint8 (.., 224, 224, 3), index (amount order a050 first), DEC_DONE
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
         envs/dino_wm/bin/python results/sand_sim/tests/test_sand_prep.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SS = HERE.parent
ROOT = SS.parents[1]
PY = ROOT / "envs" / "dino_wm" / "bin" / "python"
REPO = ROOT / "thread0-clothsize"
base = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
TD = Path(tempfile.mkdtemp(prefix="sand_prep_", dir=base))
RAW, STORE = TD / "raw", TD / "store"
FAILS, N = [], [0]


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-700:]})" if info and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def sourced_env():
    p = subprocess.run(["bash", "-c", "source repro/env.sh >/dev/null 2>&1; env -0"], cwd=REPO, capture_output=True)
    env = dict(kv.split("=", 1) for kv in p.stdout.decode().split("\0") if "=" in kv)
    env.update(CUDA_VISIBLE_DEVICES="", DINO_WORK=str(ROOT), OMP_NUM_THREADS="8", SAND_RAW=str(RAW), SAND_STORE=str(STORE))
    return env


ENV = sourced_env()


def run(args, code=None):
    cmd = [str(PY)] + (["-c", code] if code else []) + [str(x) for x in args]
    return subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, env=ENV)


def res(p):
    line = [l for l in p.stdout.split("\n") if l.startswith("RESULT ")]
    return json.loads(line[-1][7:]) if line else {"stderr": p.stderr[-800:]}


def make_raw():
    import torch
    rng = np.random.default_rng(0)
    sizes = {"a050": 0.5, "a075": 0.75, "a100": 1.0, "a125": 1.25, "a150": 1.5, "a200": 2.0, "a300": 3.0}
    splits = [f"{s}_train" for s in ("a075", "a100", "a150")] + [f"{s}_dec" for s in sizes]
    for sp in splits:
        d = RAW / sp
        d.mkdir(parents=True)
        recs = []
        for i in range(3 if sp == "a100_train" else 2):
            fr = np.full((65, 64, 64, 3), 200, np.uint8)
            for t in range(65):
                fr[t, 20:40, 10 + t // 3: 30 + t // 3] = (165, 156, 124)
            cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "64x64", "-r", "16", "-i", "-", "-c:v", "libx264",
                   "-pix_fmt", "yuv420p", str(d / f"episode_{i:05d}.mp4")]
            subprocess.run(cmd, input=fr.tobytes(), check=True)
            recs.append({"video_path": f"episode_{i:05d}.mp4", "actions": torch.from_numpy(rng.normal(size=(64, 3)).astype(np.float32) * 0.05), "length": 65,
                         "amount": sizes[sp.split("_")[0]], "n_particles": 100, "seed": i})
        torch.save(recs, d / "metadata.pt")


def t1():
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_sand_prep"], cwd=SS, capture_output=True, text=True)
    check("1 SHA256SUMS_sand_prep", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(SS / "SHA256SUMS_sand_prep") if l.strip()}
    check("1 files", names == {"sand_prep.py", "sand_train.py", "run_sand_train.sh", "tests/test_sand_prep.py", "README_sand_train.md"}, names)
    check("1 bash -n", subprocess.run(["bash", "-n", str(SS / "run_sand_train.sh")]).returncode == 0)


def prep(*args):
    return run([SS / "sand_prep.py", *args])


def t2():
    make_raw()
    r = [prep("roots", "--row", "single", "--max_eps", 3), prep("roots", "--row", "multi", "--max_eps", 2), prep("vlist")]
    r += [prep("actions", "--row", "single"), prep("actions", "--row", "multi")]
    check("2 roots, vlist, actions exit 0", all(p.returncode == 0 for p in r), "".join(p.stderr[-200:] for p in r if p.returncode))
    code = r'''
import json, sys, torch, h5py, numpy as np
from pathlib import Path
st = Path(sys.argv[1])
m = torch.load(st / "roots/sand_multi/ind_train/metadata.pt", weights_only=True)
s = torch.load(st / "roots/sand_single/ind_train/metadata.pt", weights_only=True)
j = json.load(open(st / "multi/sand_actions.json"))
with h5py.File(st / "multi/sand_actions.h5") as h:
    act, off = h["action"][:], h["ep_offset"][:]
print("RESULT " + json.dumps({"n": [len(s), len(m)], "sym": (st / "roots/sand_multi/ind_train/episode_00000.mp4").is_symlink(),
    "src": [r["source_split"] for r in m], "dt": str(m[0]["actions"].dtype), "vl": json.load(open(st / "v_list.json"))["passed"],
    "h5": [list(act.shape), bool(np.isnan(act[64]).all()), off.tolist()[:3]], "ep": [e["split"] for e in j["episodes"]][:2],
    "eq": bool(np.array_equal(act[:64], m[0]["actions"].numpy()))}))
'''
    x = res(run([STORE], code))
    check("2 roots: 3 / 6 episodes, symlinks, sources, float32; V-list passed", x.get("n") == [3, 6] and x.get("sym") is True and x.get("dt") == "torch.float32"
          and x.get("src") == ["a075_train"] * 2 + ["a100_train"] * 2 + ["a150_train"] * 2 and x.get("vl") is True, x)
    check("2 h5: (E x 65, 3), last row NaN, offsets, actions equal metadata, json episodes ind_train", x.get("h5") == [[390, 3], True, [0, 65, 130]]
          and x.get("eq") is True and x.get("ep") == ["ind_train", "ind_train"], x)


def t3_4():
    p = prep("cache", "--row", "single", "--device", "cpu", "--workers", 0)
    check("3 cache exits 0", p.returncode == 0, p.stderr[-600:])
    code = r'''
import json, sys, numpy as np, torch
from pathlib import Path
st = Path(sys.argv[1])
tk = np.load(st / "single/cache/train_tokens.npy", mmap_mode="r")
a = np.load(st / "single/cache/train_actions.npy")
j = json.load(open(st / "single/cache/index.json"))
m = torch.load(st / "roots/sand_single/ind_train/metadata.pt", weights_only=True)
allA = torch.cat([r["actions"] for r in m])
want = ((allA - allA.mean(0)) / (allA.std(0) + 1e-6)).numpy()
print("RESULT " + json.dumps({"tk": [list(tk.shape), str(tk.dtype)], "a": bool(np.allclose(a, want, atol=1e-5)), "ep": j["sets"]["train"]["episodes"][1],
                              "done": (st / "single/cache/CACHE_DONE").exists()}))
'''
    x = res(run([STORE], code))
    check("3 tokens (195, 196, 384) float16; actions normalized; index fields; CACHE_DONE", x.get("tk") == [[195, 196, 384], "float16"] and x.get("a") is True
          and {"split", "name", "offset", "n_obs", "a_offset", "n_act"} <= set(x.get("ep", {})) and x.get("done") is True, x)
    p = prep("slim", "--row", "single")
    check("4 slim exits 0", p.returncode == 0, p.stderr[-600:])
    p = run(["repro/colab/predictor_multi.py", STORE / "single/slim.pt", STORE / "roots", TD / "dino", "--seeds", "0", "--devices", "cpu", "--tag", "single",
             "--list_only", "--held_out_max", "0"])
    ok = p.returncode == 0 and "list only: 3 training episodes" in p.stdout
    check("4 predictor_multi --list_only accepts the slim (3 training episodes)", ok, p.stdout[-300:] + p.stderr[-500:])


def t5():
    p = run([SS / "sand_train.py", "stats", "--row", "single"])
    check("5 stats", p.returncode == 0 and (STORE / "single/token_stats.npz").exists(), p.stderr[-600:])
    out = TD / "ptc"
    p = run([SS / "sand_train.py", "train", "--row", "single", "--kind", "PT", "--arm", "C", "--seed", "0", "--batch", "2", "--clip", "13", "--steps", "3",
             "--ckpt_steps", "3", "--out", out, "--device", "cpu", "--workers", "0", "--val_every", "1000", "--save_every", "1000", "--log_every", "1"])
    cfg = json.load(open(out / "config.json")) if (out / "config.json").exists() else {}
    check("5 PT-C 3 steps: config.json, weights, sand_inputs.json", p.returncode == 0 and "mean" in cfg.get("action", {}) and len(cfg["action"]["mean"]) == 3
          and (out / "weights_step3.pt").exists() and (out / "sand_inputs.json").exists(), p.stderr[-900:])


def t6():
    code = r'''
import json, sys, torch, hydra
from pathlib import Path
from omegaconf import OmegaConf
sys.path.insert(0, sys.argv[1])
import sand_train as ST
sys.path.insert(0, str(ST.SP.LC6P))
import lc6p_common as P
P.dino_env()
S = torch.load(ST.paths("single")["slim"], map_location="cpu", weights_only=False)
cfg = OmegaConf.create(S["cfg"])
torch.manual_seed(1)
pe = hydra.utils.instantiate(cfg.proprio_encoder, in_chans=1, emb_dim=cfg.proprio_emb_dim)
ae = hydra.utils.instantiate(cfg.action_encoder, in_chans=15, emb_dim=cfg.action_emb_dim)
pr = ST.predictor(cfg, cfg.num_hist, 384, "cpu")
w = Path(sys.argv[2]) / "w.pt"
torch.save({"predictor": pr.state_dict(), "action_encoder": ae.state_dict(), "proprio_encoder": pe.state_dict(), "epoch": 15}, w)
m, am, asd = ST.dino_model("single", w, "cpu")
same = all(torch.equal(a, b) for a, b in zip(pr.state_dict().values(), m.predictor.state_dict().values()))
with torch.no_grad():
    z, _ = m.rollout({"visual": torch.randn(1, 1, 196, 384), "proprio": torch.zeros(1, 1, 1)}, torch.zeros(1, 9, 15))
print("RESULT " + json.dumps({"shape": list(z["visual"].shape), "stats": [len(am), len(asd)], "same": same, "train_mode": m.predictor.training}))
'''
    x = res(run([SS, TD], code))
    check("6 dino_model returns the model in eval mode with the saved weights and rolls out (1, 10, 196, 384)",
          x.get("shape") == [1, 10, 196, 384] and x.get("stats") == [3, 3] and x.get("same") is True and x.get("train_mode") is False, x)


def t7():
    p = prep("dec", "--device", "cpu", "--workers", 0, "--max_eps", 1)
    check("7 dec exits 0", p.returncode == 0, p.stderr[-600:])
    if p.returncode:
        return
    j = json.load(open(STORE / "dec/index.json"))
    tk = np.load(STORE / "dec/dec_tokens.npy", mmap_mode="r")
    fr = np.load(STORE / "dec/dec_frames.npy", mmap_mode="r")
    check("7 shapes, order, DEC_DONE", tk.shape == (91, 196, 384) and fr.shape == (91, 224, 224, 3) and fr.dtype == np.uint8
          and [e["split"] for e in j["episodes"]][:2] == ["a050_dec", "a075_dec"] and j["frames_raw"][-1] == 60 and (STORE / "dec/DEC_DONE").exists(), (tk.shape, fr.shape))


try:
    for t in (t1, t2, t3_4, t5, t6, t7):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
