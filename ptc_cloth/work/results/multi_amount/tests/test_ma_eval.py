"""end-to-end CPU test of ma_eval.py with stand-ins for the training-side and lab modules (DINOv2 encoder, decoder, models), the real ACWMPhysDataset, the real
sand mask and edge rule, small made videos; then ma_report on its files. No result values. Coder1 2026-12-08."""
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
import ma_eval as M  # noqa: E402
import ma_report as R  # noqa: E402

M.main(["prep", "--device", "cpu"])
p = dict(np.load(T / "runs" / "prep" / "prep.npz"))
check("prep: two amounts, real pixels grow with the amount, no decoder needed", json.loads(str(p["meta"]))["amounts"] == ["a100", "a200"]
      and p["px/real/a200"][:, 5].mean() > 1.8 * p["px/real/a100"][:, 5].mean() and p["px/real/a100"].shape == (3, 55), p["px/real/a100"][:, :3])
check("prep: tokens (n, 55, 196, 384) float16, clip all False", np.load(T / "runs" / "prep" / "tok_a100.npy").shape == (3, 55, 196, 384)
      and not p["clip/a200"].any())
check("prep: edge true once the moving square reaches the border", p["edge/a200"][:, -1].all() and not p["edge/a100"][:, 0].any(), p["edge/a200"][:, ::10])

# token-only evaluation without the decoder (design 23)
for row in ("PTC_multi", "DINOWM_multi"):
    ck = "e30" if row.startswith("PTC") else "e15"
    M.main(["eval", "--row", row, "--ckpt", ck, "--device", "cpu", "--tokens_only"])
z = dict(np.load(T / "runs" / "eval" / "PTC_multi_e30_tok.npz"))
check("tokens only: the Analyst's keys, no px/encdec, roll, one", {"tokret/a200", "tokmse/a200", "z1/a200", "z1copy/a200", "px/real/a200", "edge/a200", "clip/a200",
      "episodes/a200", "meta"} <= set(z) and not any(k.startswith(("px/encdec", "px/roll", "px/one")) for k in z) and "tokret/a100" not in z, sorted(z))
tok = np.load(T / "runs" / "prep" / "tok_a200.npy").astype(np.float64)
check("one-step windows keep the order (episode, step)", np.allclose(z["z1/a200"][1, 4:], z["z1copy/a200"][1, 4:], atol=1e-5) and not np.allclose(z["z1copy/a200"][0, 4:], z["z1copy/a200"][1, 4:]),
      (z["z1copy/a200"][0, 4:8], z["z1copy/a200"][1, 4:8]))
check("copy model: one step equals the previous real frame (z1 = z1copy), rollout = frame 3 (tokmse)", np.allclose(z["z1/a200"][:, 4:], z["z1copy/a200"][:, 4:], atol=1e-5)
      and np.allclose(z["tokmse/a200"][:, 4:], ((tok[:, 3:4] - tok[:, 4:]) ** 2).mean((-1, -2)), rtol=1e-4), z["z1/a200"][0, 4:8])
t1 = np.load(T / "runs" / "prep" / "tok_a100.npy").astype(np.float64)
ym, ym1 = tok.mean(0).reshape(55, -1), t1.mean(0).reshape(55, -1)
want = (((ym[3] - ym1[3]) * (ym[4:] - ym1[4:])).sum(1)) / ((ym[4:] - ym1[4:]) ** 2).sum(1)
check("tokret: the projection of design 23 on group means", np.allclose(z["tokret/a200"][4:], want, rtol=1e-4), (z["tokret/a200"][4:7], want[:3]))
check("PT-C: swap before the lab modules, rollout from frame 3 for 51 steps with (55, 15) actions, one-step windows with their own action",
      ("swap", "multi") in CALLS and ("forward", 3, 51, 55, 15) in CALLS and ("forward", 0, 1, 1, 15) in CALLS)
check("DINO-WM: rollout with 51 actions, one step with 1", ("rollout", 51) in CALLS and ("rollout", 1) in CALLS)

M.main(["encdec", "--device", "cpu"])
vd = json.load(open(T / "runs" / "decoder" / "vdecode.json"))
check("encdec and V-decode passed", vd["passed"] and set(vd["per_amount"]) == {"a100", "a200"} and len(vd["per_amount"]["a100"]) == 4, vd)
for cell in ("single", "multi"):
    M.main(["eval", "--row", f"PTC_{cell}", "--ckpt", "e30", "--device", "cpu"])
    M.main(["eval", "--row", f"DINOWM_{cell}", "--ckpt", "e15", "--device", "cpu"])
z = dict(np.load(T / "runs" / "eval" / "DINOWM_single_e15.npz"))
meta = json.loads(str(z["meta"]))
check("full file: px keys (n, 55), NaN only before frame 4", z["px/roll/a200"].shape == (3, 55) and np.isnan(z["px/roll/a200"][:, :4]).all()
      and np.isfinite(z["px/roll/a200"][:, 4:]).all() and z["px/encdec/a200"].shape == (3, 55), z["px/roll/a200"][0, :8])
check("meta: Analyst's fields", meta["px_unit"] == "224x224 pixel count" and meta["decoder"]["vdecode"]["passed"] and meta["decoder"]["trained_utc"]
      and meta["step_or_epoch"] == 15 and meta["reduction_step"] == 0 and meta["checkpoint"]["sha256"], meta)
st = json.load(open(T / "runs" / "eval" / "run_status_PTC_multi.json"))
check("run_status: train_finished_utc and eval_utc per checkpoint", st["train_finished_utc"] and set(st["eval_utc"]) == {"e30", "e30_tok"}, st)
try:
    M.main(["eval", "--row", "PTC_multi", "--ckpt", "e30", "--device", "cpu"])
    check("never overwritten", False)
except SystemExit:
    check("never overwritten", True)
R.main(["--runs", str(T / "runs")])
v = json.load(open(T / "runs" / "report" / "values.json"))
check("report reads these files (rows missing checkpoints -> not read; token part there)", all(s.startswith("읽지 않음") for s in v["verdicts"].values())
      and "a200" in v["tokens"]["W3"]["PTC_multi"], v["verdicts"])
td.cleanup()
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
raise SystemExit(1 if FAILS else 0)
