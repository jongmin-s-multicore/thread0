"""end-to-end CPU test of ma_eval_v2.py (seed 0 equal to ma_eval.py, seed 1, water) with stand-ins for the training-side and lab modules (DINOv2 encoder, decoder, models), the real ACWMPhysDataset, the real
pixel and edge rules, small made videos. No result values. Coder1 2026-12-09.
usage: python tests/test_ma_eval_v2.py"""
import json
import os
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
FAILS, N = [], [0]


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-300:]})" if not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


SAND, GREY = np.array([160, 140, 100], np.uint8), np.array([128, 128, 128], np.uint8)


def mod(name, **kw):
    m = types.ModuleType(name)
    m.__dict__.update(kw)
    sys.modules[name] = m
    return m


def encode(enc, resize, vis, dev, bs=55):
    blue = torch.nn.functional.adaptive_avg_pool2d(vis[:, 2:3], 14).reshape(len(vis), 196, 1)
    return (-blue).repeat(1, 1, 384).half()


def draw(dec, tok, dev, bs=64):
    t = np.asarray(tok, np.float32).reshape(len(tok), 14, 14, 384).mean(-1)
    img = np.where((t > 0.1)[..., None], SAND, GREY)
    return np.repeat(np.repeat(img, 16, 1), 16, 2).astype(np.uint8)


CALLS = []


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))
        self.action_encoder = torch.nn.Identity()


def swap(row):
    assert "lc6p_common" not in sys.modules or sys.modules["lc6p_common"].__dict__.get("stub"), "swap after the lab modules"
    CALLS.append(("swap", row))
    return None, None, types.SimpleNamespace(build=lambda kind, arm, x: Model())


class Dino:
    def rollout(self, obs0, act):
        assert obs0["visual"].shape[1:] == (1, 196, 384) and obs0["proprio"].shape[1:] == (1, 1) and act.shape[2] == 15
        CALLS.append(("rollout", act.shape[1]))
        return {"visual": obs0["visual"].repeat(1, act.shape[1] + 1, 1, 1)}, None


mod("lc6p_common", stub=True, dino_env=lambda: sys.path.insert(0, str(ROOT / "thread0-clothsize")), encoder_and_resize=lambda cfg, dev: (None, None), encode=encode)
mod("lc6p_decoder", load_decoder=lambda p, dev: "dec")
mod("lc6p_vread", draw=draw)
mod("cloth_size_eval", to_u8=lambda x: ((x.permute(0, 2, 3, 1).numpy() + 1) * 127.5).round().clip(0, 255).astype(np.uint8))
mod("train_cloth", load_cfg=lambda: (None, None))
mod("sand_train", swap=swap, dino_model=lambda row, w, dev: (Dino(), [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]))
mod("lc_eval", forward=lambda kind, model, Zctx, A, s, n: (CALLS.append(("forward", s, n, A.shape[1], A.shape[2])), Zctx[:, -1:].repeat(1, n, 1))[1])

td = tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR") or None)
T = Path(td.name)
# test episodes: a sand square that grows with the amount and moves right by one pixel every 8 frames, 276 frames of 64 x 64
for a, side in (("a100", 20), ("a200", 30)):
    d = T / "raw" / f"{a}_test"
    d.mkdir(parents=True)
    meta = []
    for i in range(3):
        fr = np.tile(GREY, (276, 64, 64, 1))
        for t in range(276):
            x = 4 + i + t // 8
            fr[t, 20:20 + side, x:x + side] = SAND
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "64x64", "-r", "16", "-i", "-", "-c:v", "libx264", "-crf", "10",
                        "-pix_fmt", "yuv420p", str(d / f"episode_{i:05d}.mp4")], input=fr.tobytes(), check=True)
        meta.append(dict(video_path=f"episode_{i:05d}.mp4", actions=torch.randn(275, 3) * 0.05, length=276, seed=i))
    torch.save(meta, d / "metadata.pt")
for cell in ("single", "multi"):
    (T / "store" / cell).mkdir(parents=True)
    np.savez(T / "store" / cell / "token_stats.npz", token_mean=np.full(384, 0.02), token_std=np.full(384, 0.5))
    run = T / "train" / f"PTC_sand_{cell}_s0"
    run.mkdir(parents=True)
    json.dump({"kind": "PT", "arm": "C", "action": {"mean": [0, 0, 0], "std": [1, 1, 1]}}, open(run / "config.json", "w"))
    torch.save(Model().state_dict(), run / "weights_step61170.pt")
    (run / "TRAIN_DONE").write_text("x")
    dr = T / "train" / f"DINOWM_sand_{cell}"
    dr.mkdir()
    (dr / f"train_sand_sim_h1f5_{cell}_s0_ep15.pt").write_bytes(b"w")
(T / "train" / "sand_decoder").mkdir()
(T / "train" / "sand_decoder" / "decoder.pt").write_bytes(b"d")
os.environ.update(SAND_RAW=str(T / "raw"), SAND_STORE=str(T / "store"), MA_RUNS=str(T / "runs"), MA_TRAIN=str(T / "train"))

RAW2 = T / "raw"
for cell in ("single", "multi"):  # the seed-1 rows
    run = T / "train" / f"PTC_sand_{cell}_s1"
    run.mkdir()
    json.dump({"kind": "PT", "arm": "C", "action": {"mean": [0, 0, 0], "std": [1, 1, 1]}}, open(run / "config.json", "w"))
    torch.save(Model().state_dict(), run / "weights_step61170.pt")
    (run / "TRAIN_DONE").write_text("x")
    dr = T / "train" / f"DINOWM_sand_{cell}_s1"
    dr.mkdir()
    (dr / f"train_sand_sim_h1f5_{cell}_s1_ep15.pt").write_bytes(b"w1")
import importlib.util  # noqa: E402

import ma_eval as OLD  # noqa: E402

os.environ["MA_RUNS"] = str(T / "runs_v2")
import ma_eval_v2 as M  # noqa: E402


def both(argv):
    OLD.main(argv)
    M.main(argv)


def run_all(mod, seed=None, rows=("PTC_multi", "DINOWM_multi")):
    extra = [] if seed is None else ["--seed", str(seed)]
    for row in rows:
        mod.main(["eval", "--row", row, "--ckpt", "e30" if row.startswith("PTC") else "e15", "--device", "cpu", *extra])


def same(a, b):
    za, zb = dict(np.load(a)), dict(np.load(b))
    ma, mb = (json.loads(str(z.pop("meta"))) for z in (za, zb))
    arrays = set(za) == set(zb) and all(np.array_equal(za[k], zb[k], equal_nan=za[k].dtype.kind == "f") and za[k].dtype == zb[k].dtype for k in za)
    for m in (ma, mb):
        for k in ("utc", "eval_utc", "code_sha256", "prep_sha256"):
            m.pop(k, None)
        if isinstance(m.get("decoder"), dict):
            m["decoder"].pop("vdecode", None)
            m["decoder"].pop("trained_utc", None)
    return arrays and ma == mb, (sorted(set(za) ^ set(zb)), ma, mb)


both(["prep", "--device", "cpu"])
ok, info = same(T / "runs" / "prep" / "prep.npz", T / "runs_v2" / "prep" / "prep.npz")
check("seed 0 prep: every array and the meta as ma_eval.py", ok, info)
both(["encdec", "--device", "cpu"])
za, zb = (np.load(T / r / "prep" / "encdec.npz") for r in ("runs", "runs_v2"))
vd = json.load(open(T / "runs_v2" / "decoder" / "vdecode.json"))
check("encdec pixels as ma_eval.py; V-decode by design 34", all(np.array_equal(za[k], zb[k]) for k in za.files if k.startswith("px/")) and vd["passed"] and vd["rule"]["design"] == 34
      and len(vd["per_amount"]["a100"]) == 4 and vd["per_amount"]["a100"][0]["passes"], vd["rule"])
run_all(OLD, rows=("PTC_single", "PTC_multi", "DINOWM_single", "DINOWM_multi"))
run_all(M, rows=("PTC_single", "PTC_multi", "DINOWM_single", "DINOWM_multi"))
res = [same(T / "runs" / "eval" / p.name, p) for p in sorted((T / "runs_v2" / "eval").glob("*.npz"))]
check("seed 0 rows (without --seed): four files, every array and the meta as ma_eval.py", len(res) == 4 and all(r[0] for r in res), [r[1] for r in res if not r[0]][:1])
meta = json.loads(str(np.load(T / "runs_v2" / "eval" / "PTC_multi_e30.npz")["meta"]))
check("seed 0 meta: no seed or env key, the code named ma_eval_v2.py", "seed" not in meta and "env" not in meta and "ma_eval_v2.py" in meta["code_sha256"], meta["code_sha256"])
before = {p: p.stat().st_mtime_ns for p in (T / "runs_v2" / "eval").iterdir()}
run_all(M, seed=1)
z1 = dict(np.load(T / "runs_v2" / "seed1" / "eval" / "DINOWM_multi_e15.npz"))
m1, m1p = (json.loads(str(np.load(T / "runs_v2" / "seed1" / "eval" / f)["meta"])) for f in ("DINOWM_multi_e15.npz", "PTC_multi_e30.npz"))
check("seed 1 reads the seed-1 weights and writes under seed1/", m1["seed"] == 1 and m1["checkpoint"]["path"].endswith("DINOWM_sand_multi_s1/train_sand_sim_h1f5_multi_s1_ep15.pt")
      and m1p["checkpoint"]["path"].endswith("PTC_sand_multi_s1/weights_step61170.pt") and "px/roll/a200" in z1, (m1["checkpoint"], m1p["checkpoint"]))
check("seed 1 leaves every seed-0 file as it was", before == {p: p.stat().st_mtime_ns for p in (T / "runs_v2" / "eval").iterdir()}
      and (T / "runs_v2" / "seed1" / "eval" / "run_status_PTC_multi.json").exists())

# water: blue water, episodes whose stored actions are the trajectory law's, a loaded second instance of the module with MA_ENV=water
sys.path.insert(0, str(ROOT / "results" / "water_sim" / "gen_v5"))
W = M.water_env_module()
check("the water module loads without the robot's pybullet", "kuka_scene" not in sys.modules and hasattr(W, "trajectory"))
BLUE = np.array([135, 206, 250], np.uint8)
img = np.random.default_rng(0).integers(0, 256, (64, 64, 3)).astype(np.uint8)
check("water pixel rule equals water_env.water_mask", np.array_equal(M.water_mask(img), W.water_mask(img)) and M.water_mask(np.tile(BLUE, (2, 2, 1))).all()
      and not M.water_mask(np.tile(GREY, (2, 2, 1))).any())
for a, side in (("a100", 20), ("a200", 30)):
    d = T / "wraw" / f"{a}_test"
    d.mkdir(parents=True)
    meta = []
    for i in range(3):
        fr = np.tile(GREY, (276, 64, 64, 1))
        fr[:, 20:20 + side, 8 + i:8 + i + side] = BLUE
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "64x64", "-r", "16", "-i", "-", "-c:v", "libx264", "-crf", "10",
                        "-pix_fmt", "yuv420p", str(d / f"episode_{i:05d}.mp4")], input=fr.tobytes(), check=True)
        meta.append(dict(video_path=f"episode_{i:05d}.mp4", actions=torch.from_numpy(W.actions_of(*W.trajectory(100 + i, 276))), length=276, seed=100 + i))
    torch.save(meta, d / "metadata.pt")
for cell in ("single", "multi"):
    (T / "wstore" / cell).mkdir(parents=True)
    np.savez(T / "wstore" / cell / "token_stats.npz", token_mean=np.full(384, 0.02), token_std=np.full(384, 0.5))
run = T / "train" / "PTC_water_multi_s0"
run.mkdir()
json.dump({"kind": "PT", "arm": "C", "action": {"mean": [0, 0, 0], "std": [1, 1, 1]}}, open(run / "config.json", "w"))
torch.save(Model().state_dict(), run / "weights_step61170.pt")
(run / "TRAIN_DONE").write_text("x")
(T / "train" / "water_decoder").mkdir()
(T / "train" / "water_decoder" / "decoder.pt").write_bytes(b"wd")


def bluedraw(dec, tok, dev, bs=64):
    t = np.asarray(tok, np.float32).reshape(len(tok), 14, 14, 384).mean(-1)
    big = np.where((t < -0.1)[..., None], BLUE, GREY)
    return np.repeat(np.repeat(big, 16, 1), 16, 2).astype(np.uint8)


sys.modules["lc6p_vread"].draw = bluedraw
mod("water_train", swap=swap, dino_model=lambda row, w, dev: (Dino(), [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]))
os.environ.update(MA_ENV="water", MA_RAW=str(T / "wraw"), MA_STORE=str(T / "wstore"), MA_RUNS=str(T / "wruns"))  # SAND_RAW and SAND_STORE stay set
spec = importlib.util.spec_from_file_location("ma_eval_water", HERE.parent / "ma_eval_v2.py")
WM = importlib.util.module_from_spec(spec)
spec.loader.exec_module(WM)
check("water paths: not the sand variables; water names", WM.RAW_DIR == T / "wraw" and WM.STORE == T / "wstore" and WM.DEC == T / "train" / "water_decoder" / "decoder.pt"
      and WM.run_dir("DINOWM", "multi", 1).name == "DINOWM_water_multi_s1" and WM.TRAIN_MODULE == "water_train")
WM.main(["prep", "--device", "cpu"])
p = dict(np.load(T / "wruns" / "prep" / "prep.npz"))
xs = W.trajectory(101, 276)[0]
at = (xs <= W.LIM_X[0] + 1e-9) | (xs >= W.LIM_X[1] - 1e-9)
check("water prep: blue pixels counted, grows with the amount", p["px/real/a200"].mean() > 1.8 * p["px/real/a100"].mean() > 0, (p["px/real/a100"][0, :3], p["px/real/a200"][0, :3]))
check("water clip: per model step the share of its 20 solver steps with x at a limit", p["clip/a100"].dtype == np.float64 and p["clip/a100"].shape == (3, 55)
      and p["clip/a100"][1, 0] == at[0] and np.isclose(p["clip/a100"][1, 7], at[121:141].mean()) and np.isclose(p["clip/a100"][1, 54], at[1061:1081].mean()),
      (p["clip/a100"][1, :8], at[121:141].mean()))
try:
    WM.water_clip(999, torch.from_numpy(W.actions_of(*W.trajectory(100, 276))))
    check("water clip: actions of another seed stop", False)
except AssertionError:
    check("water clip: actions of another seed stop", True)
WM.main(["encdec", "--device", "cpu"])
run_all(WM, rows=("PTC_multi",))
z = dict(np.load(T / "wruns" / "eval" / "PTC_multi_e30.npz"))
meta = json.loads(str(z["meta"]))
check("water row: file with px, env in the meta, water_train named", meta["env"] == "water" and "water_train.py" in meta["code_sha256"] and np.isfinite(z["px/roll/a200"][:, 4:]).all()
      and meta["checkpoint"]["path"].endswith("PTC_water_multi_s0/weights_step61170.pt") and z["px/encdec/a200"].mean() > 0, meta["checkpoint"])
td.cleanup()
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
raise SystemExit(1 if FAILS else 0)
