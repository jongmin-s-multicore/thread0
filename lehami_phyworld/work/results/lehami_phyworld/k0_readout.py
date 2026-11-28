"""K0 of LH-P (notes/lehami.md, section "K0: projector 앞 encoder 출력의 readout"): the real-frame readout of the encoder output
before the projector (the CLS token of the ViT-tiny, 192) next to the readout of the projector output (q of LeHami, 96; the
embedding of LeWM, 192), of the same checkpoint, in one process on one device. Nothing is trained and no predictor is used.

  python -I results/lehami_phyworld/k0_readout.py --out <dir> --ckpt NAME RUN_DIR WEIGHTS [--ckpt NAME RUN_DIR WEIGHTS ...]
         [--fit-videos 3000] [--max-eval 0] [--eval-videos 0,192,...] [--device cuda] [--threads 8] [--force]
  RUN_DIR holds config.json: an LH-P run folder (train_runs/lehami_phyworld/arm<A>_s<seed>, its config has "arm") or a LeWM
  PhyWorld run folder (the hydra config of train.py). WEIGHTS is the .pt file of the checkpoint. The checkpoints are read one
  after the other; a checkpoint with <out>/k0_<NAME>.json is skipped (--force reads it again).

What is read. One encoder pass over the frames gives both features: model.encode (encoder -> CLS token -> projector) as in
eval_lehami.py, with a forward pre-hook on the projector that keeps its input. So "proj" (the projector output: q of LeHami, the
embedding of LeWM) is the value of the LH-P evaluation and "cls" is the input of the same projector, from the same pass.
Each feature then goes through the real-frame path of the LH-P evaluation unchanged: eval_phyworld.run_eval (3,000 ID fit
videos, probes xy_ridge, xy_mlp, r_ridge fit on them, held-out check, the 1,056 eval videos) and readout_cf.cross_fit (same folds,
cross-fit MLP probes xy_cf, r_cf and the ridge r_cfridge). The predictions (one step, rollout) are NaN: run_eval is called with
stand-ins for eval_phyworld.onestep / rollout, so the predictor is never evaluated. The probe code is the one eval_lehami.py
imports (EL patches only the empty-fold case of MLP.predict).
Velocities. The real-frame columns of report_lehami.summarize, called as the report calls it (DINO-WM's real-frame mask `ins`,
frames 4..12): group mean of the per-video mean of the cross-fit velocity, and the slope of that value on the true velocity,
for the ID, slow and fast groups.

Writes <out>/k0_<NAME>.json (values, GPU name, host, weights sha256, code sha256, the GPU of the stored evaluation) and
<out>/k0_<NAME>.npz (the float32 real-frame features proj_real and cls_real of the eval videos, proj_fit = the fit-video features of
the projector output (the emb_fit of the evaluation), the probe outputs of both features, fold). The json is written last.
The log has no readout values (the held-out R2 lines of run_eval are replaced by a "fit done" line); the values are in the json.
The notes (2026-11-27 09:15Z) read every checkpoint on the GPU kind of its stored evaluation: A0, C0, run3 on the RTX 3090, B0, A1, B1,
C1, run1, run2 on the RTX 3090 Ti. The log says at the start of a checkpoint when the device is another kind (k0_all.sh picks by name).
"""
import argparse
import contextlib
import json
import os
import re
import socket
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import lh_common as C  # noqa: E402
import eval_lehami as EL  # noqa: E402  (imported for its MLP.predict patch and make_subset / load_run, as the LH-P evaluation)
import eval_phyworld as EP  # noqa: E402  (le-wm-phyworld/phyworld)
import readout_cf as RC  # noqa: E402
import report_lehami as RL  # noqa: E402
import make_report as MR  # noqa: E402  (results/phyworld)
import k0_table as KT  # noqa: E402  (no torch inside: the stored-evaluation lookup is shared with the table)

FEATURES = ("proj", "cls")  # reading order; "proj" is the value of the LH-P evaluation
FEATURE_TEXT = {"proj": "projector output (q of LeHami, embedding of LeWM)", "cls": "CLS token before the projector"}
CLS_DIM = C.ENC_DIM  # 192
FIRST = RL.FIRST  # first predicted frame of LH-P (4); the real-frame columns use the frames 4..12 (RL.ONE)
FULL_FIT, FULL_EVAL = 3000, 1056
PROBE_KEYS = ("xy_ridge_real", "xy_mlp_real", "r_ridge_real")
CF_KEYS = ("xy_cf_real", "r_cf_real", "r_cfridge_real")


# ---------------------------------------------------------------- the two features from one pass

class BothEncoder:
    """EP.Encoder (model.encode: encoder -> CLS token -> projector) that keeps the input of the projector as well.
    __call__(u8) returns (n, Dq + 192) float32 on the CPU: the projector output first, then the CLS token. EP.encode_videos takes
    it like any embedding. recompute_diff is |projector(grabbed CLS) - q| (max) of the first call: 0 when the grabbed tensor is
    the projector's input."""

    def __init__(self, model, dev):
        self.model, self.dev = model, dev
        self.enc = EP.Encoder(model, dev)
        self.grabbed = []
        self.armed = True
        self.dim_q = None
        self.recompute_diff = None
        self.handle = model.projector.register_forward_pre_hook(self._grab)

    def _grab(self, module, args):
        if self.armed:
            self.grabbed.append(args[0].detach().float().cpu())

    def close(self):
        self.handle.remove()

    @torch.no_grad()
    def __call__(self, u8):
        self.grabbed = []
        q = self.enc(u8)
        cls = torch.cat(self.grabbed)
        assert cls.dim() == 2 and cls.shape[0] == q.shape[0] and cls.shape[1] == CLS_DIM, \
            f"the projector input is not the (n, {CLS_DIM}) CLS token: {tuple(cls.shape)} for {q.shape[0]} frames"
        if self.recompute_diff is None:
            n = len(self.grabbed[0])
            self.armed = False  # the projector runs once more on the grabbed CLS of the first chunk, outside the hook
            try:
                again = self.model.projector(cls[:n].to(self.dev)).float().cpu()
            finally:
                self.armed = True
            self.recompute_diff = float((again - q[:n]).abs().max())
        self.dim_q = int(q.shape[1])
        return torch.cat([q, cls], -1)


class FeatureSource:
    """Encodes each (file, videos) once and hands out one feature at a time as the `embed` argument of EP.run_eval, so that both
    features of a checkpoint come from the same encoder pass."""

    def __init__(self, both):
        self.both = both
        self.store = {}

    def all(self, h5, vids):
        key = (str(h5), np.asarray(vids).tobytes())
        if key not in self.store:
            self.store[key] = EP.encode_videos(h5, vids, self.both)  # (n, T, Dq + 192)
        return self.store[key]

    def embed(self, feature):
        def f(h5, vids):
            z = self.all(h5, vids)
            dq = self.both.dim_q
            return (z[..., :dq] if feature == "proj" else z[..., dq:]).contiguous()
        return f


def _no_predictor(model, E, dev, bs=0):
    """stand-in for eval_phyworld.onestep / rollout: K0 reads real frames only, the predictions are NaN"""
    return torch.full_like(E, float("nan"))


@contextlib.contextmanager
def real_frames_only():
    old = EP.onestep, EP.rollout
    EP.onestep, EP.rollout = _no_predictor, _no_predictor
    try:
        yield
    finally:
        EP.onestep, EP.rollout = old


# ---------------------------------------------------------------- reading one feature

def quiet(log):
    """run_eval logs the held-out R2 of the probes and of the linear predictor. The K0 log keeps readout values out (they are in the json)."""
    def f(m):
        for label in ("probes", "linear predictor"):
            if m.startswith(label + " "):
                return log(f"{label} fit done (values in the json)")
        return log(m)
    return f


def read_feature(model, embed, dev, log, fit_videos, max_eval, train_h5, eval_h5):
    """the real-frame path of eval_lehami.py for one feature: run_eval, then cross_fit on its fit embeddings"""
    with real_frames_only():
        res, check = EP.run_eval(model, embed, dev, quiet(log), fit_videos, max_eval, train_h5, eval_h5, keep_fit=True)
    cf, fold, check_cf = RC.cross_fit(res, res["emb_fit"], dev, log)
    return res, check, cf, fold, check_cf


def real_columns(res, cf, ins):
    """the real-frame columns of report_lehami.summarize (called as report_lehami.py calls it) for the three velocity groups
    (videos, true velocity, real = group mean of the per-video mean over frames 4..12 of the cross-fit velocity, real_slope = OLS
    slope of that value on the true velocity), and the real-frame radius of the large / small radius groups"""
    L = {**res, **cf}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        A = RL.make_arrays(L, ins, first=FIRST)
        s = RL.summarize(A, A)  # the one-step and rollout columns are NaN here (no predictor) and are not used
    speeds = {g: {k: float(s[g][k]) for k in ("videos", "true", "real", "real_slope")} for g in ("ID", "slow", "fast")}
    radius = {g: {k: float(s[g][k]) for k in ("videos", "true", "real")} for g in ("large", "small")}
    return speeds, radius


def feature_values(res, check, cf, check_cf, ins):
    speeds, radius = real_columns(res, cf, ins)
    return {"dim": int(res["emb_real"].shape[-1]),
            "xy_ridge_held_out_r2": [float(v) for v in check["xy_ridge"]["held_out_r2"]],
            "xy_mlp_held_out_r2": [float(v) for v in check["xy_mlp"]["held_out_r2"]],
            "r_ridge_held_out_r2": [float(v) for v in check["r_ridge"]["held_out_r2"]],
            "ridge_alpha": {"xy_ridge": check["xy_ridge"]["alpha"], "r_ridge": check["r_ridge"]["alpha"]},
            "mlp_best_epoch": check["xy_mlp"]["best_epoch"],
            "eval_real_r2_id_fit_probes": check["eval_real"],
            "speeds": speeds, "radius_real": radius, "check_cf": check_cf}


# ---------------------------------------------------------------- checkpoint, videos, bookkeeping

def load_model(run, weights, dev):
    """(model in eval mode, config, kind): an LH-P run (config.json has "arm") through eval_lehami.load_run, a LeWM run through
    eval_phyworld.load_model, as reeval_lewm.py does"""
    cfg = json.loads((Path(run) / "config.json").read_text())
    if "arm" in cfg:
        model, cfg = EL.load_run(run, weights, dev)
        return model, cfg, "lehami"
    return EP.load_model(run, weights, dev), cfg, "lewm"


def video_overlap(train_h5, eval_h5, fit):
    """how many eval videos repeat a fit video (same positions, or same params) and whether the two files differ"""
    trz = np.load(Path(train_h5).with_suffix(".npz"))
    evz = np.load(Path(eval_h5).with_suffix(".npz"))
    pos_f = {np.asarray(trz["positions"][i], np.float32).tobytes() for i in fit}
    par_f = {np.asarray(trz["params"][i], np.float32).tobytes() for i in fit}
    n_pos = sum(np.asarray(p, np.float32).tobytes() in pos_f for p in evz["positions"])
    n_par = sum(np.asarray(p, np.float32).tobytes() in par_f for p in evz["params"])
    return {"train_h5": str(train_h5), "eval_h5": str(eval_h5), "same_file": bool(Path(train_h5).resolve() == Path(eval_h5).resolve()),
            "fit_videos_distinct": int(len(set(int(i) for i in fit))), "eval_videos_with_the_positions_of_a_fit_video": int(n_pos),
            "eval_videos_with_the_params_of_a_fit_video": int(n_par)}


def code_hashes():
    here = Path(__file__).resolve()
    files = {"k0_readout.py": here, "eval_lehami.py": C.HERE / "eval_lehami.py", "lh_common.py": C.HERE / "lh_common.py",
             "report_lehami.py": C.HERE / "report_lehami.py", "eval_phyworld.py": C.LEWM / "phyworld" / "eval_phyworld.py",
             "readout_cf.py": C.LEWM / "phyworld" / "readout_cf.py", "make_report.py": C.ROOT / "results" / "phyworld" / "make_report.py"}
    return {k: C.sha256_of(v) for k, v in files.items()}


def run_checkpoint(name, run, weights, a, D, dev, out):
    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:6.0f} s] {name}: {m}", flush=True)  # noqa: E731
    model, cfg, kind = load_model(run, weights, dev)
    dev_name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"
    step_m = re.search(r"weights_step(\d+)\.pt$", str(weights))
    step = int(step_m.group(1)) if step_m else None
    stored = KT.stored_eval_path(name, kind, cfg.get("arm"), cfg.get("seed"), step)
    stored_gpu = KT.stored_gpu(stored)
    same_gpu = None if stored_gpu is None else bool(stored_gpu == dev_name)
    log(f"device {dev_name}; the stored evaluation ({stored}) was made on {stored_gpu}")
    if same_gpu is False:
        log(f"WARNING: the note reads every checkpoint on the GPU kind of its stored evaluation ({stored_gpu}); this device is {dev_name}. "
            "k0_table.py will not pass rule 1 for this checkpoint (unless --allow-gpu-mismatch).")
    ids = [int(x) for x in a.eval_videos.split(",")] if a.eval_videos else None
    eval_h5 = str(EL.make_subset(ids, out / f"subset_{name}", Path(a.eval_h5))) if ids else a.eval_h5
    max_eval = 0 if ids else a.max_eval
    both = BothEncoder(model, dev)
    src = FeatureSource(both)
    per = {}
    try:
        for f in FEATURES:
            log(f"reading {f}: {FEATURE_TEXT[f]}")
            per[f] = read_feature(model, src.embed(f), dev, log, a.fit_videos, max_eval, a.train_h5, eval_h5)
    finally:
        both.close()
    res0, _, _, fold, _ = per["proj"]
    n_eval = len(res0["params"])
    idx = np.array(ids) if ids else np.arange(n_eval)
    assert np.allclose(res0["params"], D["params"][idx]), "different eval videos than the DINO-WM file"
    ins = D["ok"]["real"][idx]
    z_eval = src.all(eval_h5, np.arange(n_eval)).numpy()  # cache hit: (N, T, Dq + 192) float32
    dq = both.dim_q
    z_fit = src.all(a.train_h5, res0["fit_videos"]).numpy()  # cache hit: the fit videos run_eval encoded, (F, T, Dq + 192) float32
    arrays = {"params": res0["params"], "positions": res0["positions"], "fit_videos": res0["fit_videos"], "fold": fold,
              "proj_real": z_eval[..., :dq].astype(np.float32), "cls_real": z_eval[..., dq:].astype(np.float32),
              "proj_fit": z_fit[..., :dq].astype(np.float32)}  # proj_fit: the emb_fit of the evaluation (k0_table writes its difference to the stored emb_fit)
    features = {}
    for f in FEATURES:
        res, check, cf, _, check_cf = per[f]
        assert np.array_equal(np.asarray(res["fit_videos"]), np.asarray(res0["fit_videos"]))
        features[f] = feature_values(res, check, cf, check_cf, ins)
        for k in PROBE_KEYS:
            arrays[f"{f}_{k}"] = res[k]
        for k in CF_KEYS:
            arrays[f"{f}_{k}"] = cf[k]
    assert features["cls"]["dim"] == CLS_DIM and features["proj"]["dim"] == dq
    if ids:
        arrays["eval_video_ids"] = np.array(ids)
    np.savez_compressed(out / f"k0_{name}.npz", **arrays)
    full = bool(len(res0["fit_videos"]) == FULL_FIT and n_eval == FULL_EVAL and not ids)
    meta = {"name": name, "kind": kind, "arm": cfg.get("arm"), "seed": cfg.get("seed"), "weights_step": step,
            "run": str(Path(run).resolve()), "weights": str(Path(weights).resolve()), "weights_sha256": C.sha256_of(weights),
            "gpu": dev_name, "host": socket.gethostname(), "device": str(dev), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "stored_evaluation": {"path": str(stored) if stored else None, "gpu": stored_gpu, "same_gpu_kind": same_gpu},
            "torch": torch.__version__, "cuda": torch.version.cuda,
            "protocol": {"fit_videos": int(len(res0["fit_videos"])), "eval_videos": int(n_eval), "eval_video_ids": ids, "full": full,
                         "frames": "real frames only; velocity = cross-fit MLP probe, frames 4..12 (report_lehami.summarize, real columns)"},
            "dims": {"cls": CLS_DIM, "proj": int(dq)},
            "cls_is_projector_input": {"projector_recompute_max_abs_diff": both.recompute_diff,
                                       "encoder_hidden_size": getattr(getattr(model.encoder, "config", None), "hidden_size", None)},
            "videos": video_overlap(a.train_h5, eval_h5, res0["fit_videos"]),
            "features": features, "code_sha256": code_hashes(), "seconds": round(time.time() - t0)}
    (out / f"k0_{name}.json").write_text(json.dumps(meta, indent=1, default=float))
    log(f"done: {out / f'k0_{name}.json'} (readout values are in the json, not in this log)")
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", nargs=3, action="append", metavar=("NAME", "RUN_DIR", "WEIGHTS"), required=True)
    ap.add_argument("--fit-videos", type=int, default=FULL_FIT)
    ap.add_argument("--max-eval", type=int, default=0, help="first N eval videos only (test)")
    ap.add_argument("--eval-videos", default="", help="comma-separated eval video indices (test subset)")
    ap.add_argument("--train-h5", default=str(EP.DATA / "parabola_train.h5"))
    ap.add_argument("--eval-h5", default=str(EP.DATA / "parabola_eval.h5"))
    ap.add_argument("--dinowm", default=str(C.ROOT / "results" / "phyworld" / "main" / "eval_step60000.npz"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    torch.set_num_threads(a.threads)
    dev = torch.device(a.device)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    names = [c[0] for c in a.ckpt]
    assert len(set(names)) == len(names), f"names must differ: {names}"
    D = MR.analyse(a.dinowm)
    for name, run, weights in a.ckpt:
        if (out / f"k0_{name}.json").exists() and not a.force:
            print(f"{name}: k0_{name}.json exists, skipped (--force reads it again)", flush=True)
            continue
        run_checkpoint(name, run, weights, a, D, dev, out)
        if dev.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
