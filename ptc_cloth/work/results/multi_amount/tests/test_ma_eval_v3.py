"""end-to-end CPU test of ma_eval_v3.py (PT-C rows equal to ma_eval_v2.py; the PT-C-TF rows) with stand-ins for the training-side and lab modules (DINOv2 encoder, decoder, models), the real ACWMPhysDataset, the real
pixel and edge rules, small made videos. No result values. Coder1 2026-12-09.
usage: python tests/test_ma_eval_v3.py"""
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

import ma_report_v4 as R4  # noqa: E402

os.environ["MA_RUNS"] = str(T / "runs")
import ma_eval_v2 as V2  # noqa: E402

os.environ["MA_RUNS"] = str(T / "runs_v3")
import ma_eval_v3 as V3  # noqa: E402

TFCALLS = []


def tf_build(kind, arm, seed):
    TFCALLS.append((kind, arm, seed))
    return Model()


LCM = types.SimpleNamespace(build=lambda kind, arm, x: Model())


def swap2(row):
    CALLS.append(("swap", row))
    return None, None, LCM


mod("sand_train", swap=swap2, dino_model=lambda row, w, dev: (Dino(), [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]))
mod("rs_models", M=LCM, build=tf_build)
for cell in ("single", "multi"):
    run = T / "train" / f"PTCTF_sand_{cell}_s0"
    run.mkdir()
    json.dump({"kind": "PT", "arm": "TF", "action": {"mean": [0, 0, 0], "std": [1, 1, 1]}}, open(run / "config.json", "w"))
    torch.save(Model().state_dict(), run / "weights_step61170.pt")
    (run / "TRAIN_DONE").write_text("x")
for m in (V2, V3):
    m.main(["prep", "--device", "cpu"])
    m.main(["encdec", "--device", "cpu"])
V2.main(["eval", "--row", "PTC_multi", "--ckpt", "e30", "--device", "cpu"])
V3.main(["eval", "--row", "PTC_multi", "--ckpt", "e30", "--device", "cpu"])
V3.main(["eval", "--row", "PTCTF_multi", "--ckpt", "e30", "--device", "cpu"])
za, zb = (dict(np.load(T / r / "eval" / "PTC_multi_e30.npz")) for r in ("runs", "runs_v3"))
ma, mb = (json.loads(str(z.pop("meta"))) for z in (za, zb))
extra = {f"move/{w}/{x}" for w in ("pred", "real") for x in ("a100", "a200")}
check("PT-C row: every array of ma_eval_v2 unchanged; only move/* added", set(zb) - set(za) == extra and set(za) <= set(zb)
      and all(np.array_equal(za[k], zb[k], equal_nan=za[k].dtype.kind == "f") for k in za), set(zb) ^ set(za))
y = np.load(T / "runs_v3" / "prep" / "tok_a200.npy").astype(np.float64)
want_r = ((y[:, 4:] - y[:, 3:-1]) ** 2).sum((-2, -1))
mp, mr = zb["move/pred/a200"], zb["move/real/a200"]
check("move/real: squared frame-to-frame differences of the real tokens from frame 4", np.allclose(mr[:, 4:], want_r, rtol=1e-4, atol=1e-6) and np.isnan(mr[:, :4]).all() and want_r.max() > 0)
check("a prediction that stays at frame 3 has motion 0", np.allclose(mp[:, 4:], 0.0, atol=1e-6) and np.isnan(mp[:, :4]).all(), mp[0, 4:8])


class Exact:
    """a row whose rollout is the real tokens: motion ratio 1"""

    def __init__(self, cell, ckpt, dev, seed=0):
        self.w, self.step, self.train_done = T / "train" / "PTCTF_sand_multi_s0" / "weights_step61170.pt", 15, T / "none"

    def run(self, tok, raw, mu, sd):
        z = tok.float()
        return z[:, 4:], z[:, 4:], (z - mu) / sd


keep = V3.DINOWM
V3.DINOWM = Exact
V3.main(["eval", "--row", "DINOWM_multi", "--ckpt", "e15", "--device", "cpu"])
V3.DINOWM = keep
ze = np.load(T / "runs_v3" / "eval" / "DINOWM_multi_e15.npz")
check("a prediction equal to the real tokens has motion ratio 1", all(np.allclose(ze[f"move/pred/{x}"][:, 4:].sum(), ze[f"move/real/{x}"][:, 4:].sum(), rtol=1e-6) for x in ("a100", "a200")))
(T / "runs_v3" / "eval" / "DINOWM_multi_e15.npz").unlink()
check("PT-C row: meta as ma_eval_v2 but the code's name", set(ma) == set(mb) and ma["ptc_destandardized"] and mb["ptc_destandardized"] and "ma_eval_v3.py" in mb["code_sha256"]
      and "rs_models.py" not in mb["code_sha256"] and TFCALLS == [("PT", "TF", None)], (mb["code_sha256"], TFCALLS))
zt = dict(np.load(T / "runs_v3" / "eval" / "PTCTF_multi_e30.npz"))
mt = json.loads(str(zt.pop("meta")))
check("PT-C-TF row: its run folder, built by rs_models, read as PT-C (same arrays for the same network)", mt["row"] == "PTCTF_multi" and mt["ptc_destandardized"]
      and mt["checkpoint"]["path"].endswith("PTCTF_sand_multi_s0/weights_step61170.pt") and "rs_models.py" in mt["code_sha256"] and mt["step_or_epoch"] == 61170
      and set(zt) == set(zb) and all(np.array_equal(zt[k], zb[k], equal_nan=zt[k].dtype.kind == "f") for k in zt), mt)
check("run_status of the PT-C-TF row", json.load(open(T / "runs_v3" / "eval" / "run_status_PTCTF_multi.json"))["row"] == "PTCTF_multi")
check("the report's reader does not take the PT-C-TF files", sorted(R4.load(str(T / "runs_v3"))[0]) == ["PTC_multi"], sorted(R4.load(str(T / "runs_v3"))[0]))


def stops(f):
    try:
        f()
        return False
    except SystemExit:
        return True


json.dump({"kind": "PT", "arm": "C", "action": {"mean": [0, 0, 0], "std": [1, 1, 1]}}, open(T / "train" / "PTCTF_sand_single_s0" / "config.json", "w"))
check("a PTCTF folder with a C config stops", stops(lambda: V3.main(["eval", "--row", "PTCTF_single", "--ckpt", "e30", "--device", "cpu"])))
check("a DINO-WM checkpoint name on a PTCTF row stops", stops(lambda: V3.main(["eval", "--row", "PTCTF_multi", "--ckpt", "e15", "--device", "cpu"])))
td.cleanup()
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
raise SystemExit(1 if FAILS else 0)
