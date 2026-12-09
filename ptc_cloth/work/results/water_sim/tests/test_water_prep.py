"""Test of water_prep.py, water_train.py and run_water_train.sh (design 20261209_multi_amount; Coder0 2026-12-09). CPU, dino_wm env, cwd thread0-clothsize:
made-up raw splits (65-frame 64 x 64 mp4, (64, 3) actions), two or three episodes per split. Outputs in a temporary folder. No result value is printed.
  1 SHA256SUMS_water_train holds the files; water_prep (code), water_train (code) and the runner body equal the passed sand files after the name changes
  2 roots / vlist / actions for both rows: symlinked episodes, metadata.pt (float32 (64, 3), source fields), V-list passed, h5 layout and json episodes
  3 cache (CPU DINOv2) and slim: token shapes, normalized actions, index fields, CACHE_DONE; predictor_multi.py --list_only accepts the slim
  5 stats and PT-C: water_train stats; train 3 steps on CPU writes config.json, weights and water_inputs.json
  6 dino_model: weights in predictor_multi's form load strictly; rollout from one frame with 9 actions gives (1, 10) frames; model_name train_water_sim_h1f5
  7 dec: shapes, amount order, DEC_DONE
  8 the runner: "multi prep" with the real prep on the made-up splits (cache on the CPU) makes every output, and a second call skips every step
  9 the runner: the commands of ptc and dino equal the sand v2 runner's after the name changes, for seeds 0 and 1 (fake python)
  10 ma_eval_v2.py with MA_ENV=water: its training module, STORE, RAW and run folder names are the ones used here; its PTC and DINOWM rows load the
     made-up run (CPU)
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
         envs/dino_wm/bin/python results/water_sim/tests/test_water_prep.py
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
TD = Path(tempfile.mkdtemp(prefix="water_prep_", dir=base))
RAW, STORE = TD / "raw", TD / "store"
SAND = ROOT / "results" / "sand_sim"
FAILS, N = [], [0]


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-700:]})" if info and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def sourced_env():
    p = subprocess.run(["bash", "-c", "source repro/env.sh >/dev/null 2>&1; env -0"], cwd=REPO, capture_output=True)
    env = dict(kv.split("=", 1) for kv in p.stdout.decode().split("\0") if "=" in kv)
    env.update(CUDA_VISIBLE_DEVICES="", DINO_WORK=str(ROOT), OMP_NUM_THREADS="8", WATER_RAW=str(RAW), WATER_STORE=str(STORE))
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
                fr[t, 20:40, 10 + t // 3: 30 + t // 3] = (60, 120, 220)
            cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "64x64", "-r", "16", "-i", "-", "-c:v", "libx264",
                   "-pix_fmt", "yuv420p", str(d / f"episode_{i:05d}.mp4")]
            subprocess.run(cmd, input=fr.tobytes(), check=True)
            recs.append({"video_path": f"episode_{i:05d}.mp4", "actions": torch.from_numpy(rng.normal(size=(64, 3)).astype(np.float32) * 0.05), "length": 65,
                         "amount": sizes[sp.split("_")[0]], "n_particles": 100, "seed": i})
        torch.save(recs, d / "metadata.pt")


NAMES = (("run_sand_train_v2.sh", "run_water_train.sh"), ("run_sand_train_v2 ", "run_water_train "), ("sand_sim", "water_sim"), ("sand_prep", "water_prep"),
         ("sand_train.py", "water_train.py"), ("sand_actions", "water_actions"), ("sand_inputs", "water_inputs"), ("roots/sand_", "roots/water_"),
         ('f"sand_{row}"', 'f"water_{row}"'), ("PTC_sand_", "PTC_water_"), ("DINOWM_sand_", "DINOWM_water_"), ("train_sand_", "train_water_"),
         ("SAND_ROOT", "WATER_ROOT"), ("SAND_RAW", "WATER_RAW"), ("SAND_STORE", "WATER_STORE"), ("SS_", "WT_"))


def renamed(text):
    for old, new in NAMES:
        text = text.replace(old, new)
    return text


def after(path, mark):
    t = Path(path).read_text()
    return t[t.index(mark):]


def t1():
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_water_train"], cwd=SS, capture_output=True, text=True)
    check("1 SHA256SUMS_water_train", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(SS / "SHA256SUMS_water_train") if l.strip()}
    check("1 files", names == {"water_prep.py", "water_train.py", "run_water_train.sh", "tests/test_water_prep.py", "README_water_train.md"}, names)
    check("1 bash -n", subprocess.run(["bash", "-n", str(SS / "run_water_train.sh")]).returncode == 0)
    import difflib
    d = lambda x, y: [l for l in difflib.unified_diff(x.split("\n"), y.split("\n"), lineterm="", n=0) if l[:1] in "+-" and l[:3] not in ("+++", "---")]
    sp = renamed(after(SAND / "sand_prep.py", "import argparse"))
    sp = sp.replace('os.environ.get("WATER_RAW") or "$DATA/data/water_sim"', 'os.environ.get("WATER_RAW") or ROOT / "data_ssd" / "water_sim"')
    sp = sp.replace('"dyaw"', '"dtheta"').replace('c["env"]["name"] = "sand_sim"', 'c["env"]["name"] = "water_sim"')
    x = d(sp, after(SS / "water_prep.py", "import argparse"))
    check("1 water_prep code = sand_prep code with the names (and the RAW default, dtheta)", not x, x[:6])
    x = d(renamed(after(SAND / "sand_train.py", "import json")), after(SS / "water_train.py", "import json"))
    check("1 water_train code = sand_train code with the names", not x, x[:6])
    x = d(renamed(after(SAND / "run_sand_train_v2.sh", "ROOT=${")), after(SS / "run_water_train.sh", "ROOT=${"))
    check("1 runner body = run_sand_train_v2 body with the names", not x, x[:6])


def prep(*args):
    return run([SS / "water_prep.py", *args])


def t2():
    make_raw()
    r = [prep("roots", "--row", "single", "--max_eps", 3), prep("roots", "--row", "multi", "--max_eps", 2), prep("vlist")]
    r += [prep("actions", "--row", "single"), prep("actions", "--row", "multi")]
    check("2 roots, vlist, actions exit 0", all(p.returncode == 0 for p in r), "".join(p.stderr[-200:] for p in r if p.returncode))
    code = r'''
import json, sys, torch, h5py, numpy as np
from pathlib import Path
st = Path(sys.argv[1])
m = torch.load(st / "roots/water_multi/ind_train/metadata.pt", weights_only=True)
s = torch.load(st / "roots/water_single/ind_train/metadata.pt", weights_only=True)
j = json.load(open(st / "multi/water_actions.json"))
with h5py.File(st / "multi/water_actions.h5") as h:
    act, off = h["action"][:], h["ep_offset"][:]
print("RESULT " + json.dumps({"n": [len(s), len(m)], "sym": (st / "roots/water_multi/ind_train/episode_00000.mp4").is_symlink(),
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
m = torch.load(st / "roots/water_single/ind_train/metadata.pt", weights_only=True)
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
    p = run([SS / "water_train.py", "stats", "--row", "single"])
    check("5 stats", p.returncode == 0 and (STORE / "single/token_stats.npz").exists(), p.stderr[-600:])
    out = TD / "ptc"
    p = run([SS / "water_train.py", "train", "--row", "single", "--kind", "PT", "--arm", "C", "--seed", "0", "--batch", "2", "--clip", "13", "--steps", "3",
             "--ckpt_steps", "3", "--out", out, "--device", "cpu", "--workers", "0", "--val_every", "1000", "--save_every", "1000", "--log_every", "1"])
    cfg = json.load(open(out / "config.json")) if (out / "config.json").exists() else {}
    check("5 PT-C 3 steps: config.json, weights, water_inputs.json", p.returncode == 0 and "mean" in cfg.get("action", {}) and len(cfg["action"]["mean"]) == 3
          and (out / "weights_step3.pt").exists() and (out / "water_inputs.json").exists(), p.stderr[-900:])


def t6():
    code = r'''
import json, sys, torch, hydra
from pathlib import Path
from omegaconf import OmegaConf
sys.path.insert(0, sys.argv[1])
import water_train as ST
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
print("RESULT " + json.dumps({"shape": list(z["visual"].shape), "stats": [len(am), len(asd)], "same": same, "train_mode": m.predictor.training, "name": S["model_name"]}))
'''
    x = res(run([SS, TD], code))
    check("6 dino_model returns the model in eval mode with the saved weights and rolls out (1, 10, 196, 384)",
          x.get("shape") == [1, 10, 196, 384] and x.get("stats") == [3, 3] and x.get("same") is True and x.get("train_mode") is False and x.get("name") == "train_water_sim_h1f5", x)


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


def shim(path, body):
    path.write_text("#!/usr/bin/env python3\n" + body)
    path.chmod(0o755)
    return path


def runner(script, args, **extra):
    env = {k: v for k, v in ENV.items() if not k.startswith(("SS_", "WT_", "SAND_", "WATER_"))}
    env.update(extra)
    return subprocess.run(["bash", str(script), *args], cwd=REPO, capture_output=True, text=True, env=env)


def t8():
    st = TD / "store8"
    py = shim(TD / "py_cpu", f'import os, sys\na = sys.argv[1:]\nif "cache" in a:\n    a += ["--device", "cpu", "--workers", "0"]\n'
                             f'if a[0].endswith("water_prep.py") and "roots" in a:\n    a += ["--max_eps", "2"]\nos.execv("{PY}", ["{PY}"] + a)\n')
    kw = dict(WT_ROOT=str(TD / "root8"), WATER_RAW=str(RAW), WATER_STORE=str(st), WT_PY=str(py), WT_SKIP_ENV="1")
    (TD / "root8/results").mkdir(parents=True)
    (TD / "root8/results/water_sim").symlink_to(SS)
    kw["DINO_WORK"] = str(ROOT)
    p = runner(SS / "run_water_train.sh", ["multi", "prep"], **kw)
    outs = ["roots/water_multi/ind_train/metadata.pt", "multi/water_actions.h5", "multi/cache/CACHE_DONE", "multi/token_stats.npz", "multi/slim.pt"]
    mark = TD / "root8/runs/water_sim/train/multi_prep_DONE"
    check("8 multi prep makes every output", p.returncode == 0 and all((st / o).exists() for o in outs) and mark.exists(), p.stdout[-300:] + p.stderr[-600:])
    p = runner(SS / "run_water_train.sh", ["multi", "prep"], **kw)
    check("8 a second call skips every step", p.returncode == 0 and p.stdout.count("exists: skipped") == 5, p.stdout[-600:] + p.stderr[-300:])


def t9():
    got = {}
    for name, script, pre, st_var in (("sand", SAND / "run_sand_train_v2.sh", "SS_", "SAND_STORE"), ("water", SS / "run_water_train.sh", "WT_", "WATER_STORE")):
        root = TD / f"root9_{name}"
        (root / "thread0-clothsize").mkdir(parents=True)
        (root / "results" / f"{name}_sim").mkdir(parents=True)
        for f in ("prep", "train"):
            (root / "results" / f"{name}_sim" / f"{name}_{f}.py").write_text("#\n")
        for row in ("single", "multi"):
            (root / "store" / row).mkdir(parents=True)
            for f in ("token_stats.npz", "slim.pt"):
                (root / "store" / row / f).write_text("x")
        log = root / "log.txt"
        py = shim(root / "fake", f'import sys\nopen("{log}", "a").write(" ".join(sys.argv[1:]).replace("{root}", "R") + "\\n")\n')
        rcs = []
        for row in ("single", "multi"):
            for what in ("ptc", "dino"):
                for seed in ("0", "1"):
                    kw = {pre + "ROOT": str(root), pre + "PY": str(py), pre + "SKIP_ENV": "1", st_var: str(root / "store")}
                    rcs.append(runner(script, [row, what, seed], **kw).returncode)
        marks = sorted(f.name for f in (root / "runs" / f"{name}_sim" / "train").iterdir())
        got[name] = (rcs, log.read_text(), marks)
    (rs, ls, ms), (rw, lw, mw) = got["sand"], got["water"]
    check("9 ptc and dino commands and markers equal the sand v2 runner's with the names (seeds 0, 1)", rs == rw == [0] * 8 and renamed(ls) == lw and ms == mw
          and len(lw.split("\n")) == 9 and "sand" not in lw, (rs, rw, lw[:300]))


def t10():
    import torch
    train = TD / "train10"
    run0 = train / "PTC_water_single_s0"
    run0.mkdir(parents=True)
    shutil.copy(TD / "ptc" / "config.json", run0 / "config.json")
    shutil.copy(TD / "ptc" / "weights_step3.pt", run0 / "weights_step61170.pt")
    (train / "DINOWM_water_single").mkdir()
    shutil.copy(TD / "w.pt", train / "DINOWM_water_single" / "train_water_sim_h1f5_single_s0_ep15.pt")
    code = r"""
import json, sys, torch
sys.path.insert(0, sys.argv[1])
import ma_eval_v2 as E
kind = sys.argv[2]
row = getattr(E, kind)("single", {"PTC": "e30", "DINOWM": "e15"}[kind], torch.device("cpu"))
ST = sys.modules["water_train"]
print("RESULT " + json.dumps({"st": str(E.ST_FILE), "mod": ST.__file__, "store": str(E.STORE), "store2": str(ST.SP.STORE),
    "dirs": [E.run_dir(k, c, s).name for k in ("PTC", "DINOWM") for c in ("single", "multi") for s in (0, 1)], "n": len(row.a_mean), "w": row.w.name}))
"""
    want = ["PTC_water_single_s0", "PTC_water_single_s1", "PTC_water_multi_s0", "PTC_water_multi_s1", "DINOWM_water_single", "DINOWM_water_single_s1",
            "DINOWM_water_multi", "DINOWM_water_multi_s1"]
    for kind, w in (("PTC", "weights_step61170.pt"), ("DINOWM", "train_water_sim_h1f5_single_s0_ep15.pt")):
        env = dict(ENV, MA_ENV="water", MA_STORE=str(STORE), MA_TRAIN=str(train))
        p = subprocess.run([str(PY), "-c", code, str(ROOT / "results" / "multi_amount"), kind], cwd=REPO, capture_output=True, text=True, env=env)
        x = res(p)
        check(f"10 ma_eval_v2 {kind} row loads the water run; names agree", p.returncode == 0 and x.get("dirs") == want and x.get("w") == w and x.get("n") == 3
              and x.get("st") == str(SS / "water_train.py") == x.get("mod") and x.get("store") == str(STORE) == x.get("store2"), x)
    code = r"""
import json, os, sys
os.environ.pop("WATER_STORE", None); os.environ.pop("WATER_RAW", None)
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, sys.argv[2])
import ma_eval_v2 as E, water_prep as W
print("RESULT " + json.dumps({"s": [str(E.STORE), str(W.STORE)], "r": [str(E.RAW_DIR), str(W.RAW)]}))
"""
    env = {k: v for k, v in ENV.items() if k not in ("WATER_STORE", "WATER_RAW", "MA_STORE", "MA_RAW")}
    env["MA_ENV"] = "water"
    x = res(subprocess.run([str(PY), "-c", code, str(ROOT / "results" / "multi_amount"), str(SS)], cwd=REPO, capture_output=True, text=True, env=env))
    check("10 default STORE and RAW agree with ma_eval_v2", x.get("s", [0, 1])[0] == x.get("s", [0, 1])[1] and x.get("r", [0, 1])[0] == x.get("r", [0, 1])[1], x)


try:
    for t in (t1, t2, t3_4, t5, t6, t7, t8, t9, t10):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
