"""LC6-patch Stage 3: evaluation of one arm run-checkpoint (design 5.1, 5.2, 5.5; Engineer E1, E2; Coder 2026-11-30). dino_wm env, cwd = thread0-clothsize, GPU (CPU for
tests); counting on the CPU. Writes values to a file only; nothing is printed but progress and the path.

Model: native lc6p_models.build(kind, arm), or lc6p_c4 only when <run>/config.json explicitly saves c4=true. C4 restores and checks the saved source/bank
  identities and requires marked endpoint checkpoints; its labels include _C4. Native endpoints/labels remain the original e26..e30.
Frames: every lc_common.SETS key, the evaluation tokens of Stage 0 (lc6p_evaltok: the counts.npz episodes in order, float16), model frames raw 5k (k = 0..12),
  standardized as in training (lc6p_train.Standardize: PT per dimension, PV the mean token with the mean statistics) and flattened to (episodes, 13, n x 384).
Actions: the set's raw 6-d actions of eval_sets.h5 (names checked equal to counts.npz), z-scored with the training statistics (lc6p_train.action_table: all9_train.h5,
  the non-NaN rows, torch mean and Bessel std; checked equal to the run's config.json record), NaN -> 0, raw 5t .. 5t + 4 joined as "(n f) d" for model step t
  (the training clips' rule). action_encoder on all 13 steps (Conv1d of kernel 1: each step on its own).
Steps (design 5.1, LC-fs's lehami_fs): lc_eval.forward("lehami", ...) imported unchanged: (q, p) at the real model frame 3 from the real frames 0-3 (p = p_causal_last,
  float32), nine predictor steps with the actions of steps 3..11 -> frames 4..12 (rollout); one step k = 4..12: real k-4..k-1 -> k.
Per set (arrays (episodes, 13), NaN at steps 0-3 unless said):
  z1/<set>       mean over tokens and dimensions of (one step - real)^2 in the standardized latent (PT: 196 tokens; PV: the mean token), k = 4..12
  z1/copy/<set>  the same of (real k-1 - real k), k = 1..12 (E1 = z1 / copy over steps 4..12, n3_stats with steps 4..12)
  roll_mean/<set>, one_mean/<set> (episodes, 13, 384) float32: the mean token of the prediction turned back to token values (PT: the mean over the 196 de-standardized
                 tokens; PV: the de-standardized mean token); steps 0-3 of roll_mean = the real mean tokens (given frames)
  PT only: px/roll/<set>, px/one/<set>  the predicted tokens de-standardized (tok x std + mean, float32), drawn by the shared decoder D_(n mod 2) (lc6p_vread.draw, Stage 0
                 decoders) and counted by cloth_size_eval2.objects (lc6p_vread.count)
  video_tokens/<set>/<row> (13, n, 384) float16: the de-standardized rollout of rows 0 and 50 of nine/ind, ln1/a010, pr420/a420, steps 0-3 the real tokens
Checks in meta: the names of every set equal in counts.npz, the token index and eval_sets.h5; the action statistics equal the run's record; the weights' and inputs' sha256.
Output (never overwritten): <out> (default <RUNS>/eval/<label>.npz) with meta (json).
usage (cwd thread0-clothsize, env sourced): python results/lc6_patch/lc6p_eval.py --run train_runs/lc6_patch/PTA_s0 --step 61170 [--out FILE] [--device cuda]
         [--bs 20] [--workers 8] [--max_eps N (tests)]
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lc6p_train as TR  # noqa: E402  (lc6p_common, lc6p_models, lh_common, torch)

P, M, C, torch = TR.P, TR.M, TR.C, TR.torch
sys.path.insert(0, str(P.ROOT / "results" / "lehami_cloth"))

C4, T13 = 4, 13
VIDEO = {"nine/ind": (0, 50), "ln1/a010": (0, 50), "pr420/a420": (0, 50)}
KS = {round(s * 30 / TR.STEPS): s for s in TR.CKPTS}


def __getattr__(name):
    if name == "LE":
        # Existing native video consumers use EV.LE; importing this module for C4 must not import LeWM evaluation.
        import lc_eval
        globals()["LE"] = lc_eval
        return lc_eval
    raise AttributeError(name)


def restore_model(cfg, wpath, step, dev="cpu"):
    """Restore a saved endpoint without evaluation tokens, decoder assets, or future labels; return (model, bank-or-None)."""
    use_c4 = TR.c4_mode(cfg)
    if (use_c4 and step not in cfg["ckpt_steps"]) or (not use_c4 and step not in TR.CKPTS):
        raise SystemExit("evaluation step is not a configured endpoint")
    bank = TR.open_saved_c4_bank(cfg) if use_c4 else None
    weights = torch.load(wpath, map_location="cpu", weights_only=True)
    if use_c4:
        TR.check_c4_checkpoint(weights, cfg, step)
        import lc6p_c4
        model = lc6p_c4.build(TR, cfg["seed"])
        weights = weights["model"]
    else:
        if isinstance(weights, dict) and weights.get("c4") is True:
            raise SystemExit("native config cannot evaluate a C4 checkpoint")
        model = M.build(cfg["kind"], cfg["arm"], None)
    model.load_state_dict(weights, strict=True)
    return model.to(dev).eval(), bank


def label_of(cfg, step):
    if TR.c4_mode(cfg):
        if step not in cfg["ckpt_steps"]:
            raise SystemExit("C4 evaluation step is not a saved configured endpoint")
        epochs = {v: k for k, v in KS.items()}
        suffix = f"e{epochs[step]}" if step in epochs else f"step{step}"
        return f"{cfg['kind']}{cfg['arm']}_C4_s{cfg['seed']}_{suffix}"
    k = {v: k for k, v in KS.items()}[step]
    return f"{cfg['kind']}{cfg['arm']}_s{cfg['seed']}_e{k}"


def fs_actions(raw, mean, std):
    """raw (n, 65, 6) -> (n, 13, 30): z-scored per raw row, NaN -> 0, raw 5t .. 5t + 4 joined for model step t (13 x 5 = 65 rows)"""
    u = torch.nan_to_num((torch.from_numpy(np.asarray(raw, np.float32)) - mean) / std, 0.0)
    return u[:, : T13 * TR.FS].reshape(u.shape[0], T13, TR.FS * u.shape[2])


@torch.no_grad()
def run_batch(model, Z, A, bank=None):
    """Dimensionless Z (b,13,D); native A is embedded, explicit C4 bank requires raw normalized (b,13,30) commands.

    Both routes return (b,9,D) q for model frames 4..12 (raw 5k). No world/camera coordinates or future targets enter the C4 predictor.
    """
    if bank is not None:
        import lc6p_c4
        if A.shape[-1] != M.ACT_IN:
            raise ValueError("C4 run_batch requires raw normalized packed commands, not action embeddings")
        return lc6p_c4.predict(model, Z, A, bank)
    import lc_eval as LE
    roll = LE.forward("lehami", model, Z[:, :C4], A, C4 - 1, T13 - C4)
    one = torch.stack([LE.forward("lehami", model, Z[:, k - C4:k], A, k - 1, 1)[:, -1] for k in range(C4, T13)], 1)
    return roll, one


def comparison_recipe(run, cfg, action_record):
    """Use the original acquisition evidence, not an evaluator-time assertion of provenance."""
    from lc6p_c4_compare import TRAIN_KEYS
    mapping = cfg.get("train_action_mapping_sha256")
    if mapping is None:
        receipt = run / "mid4_inputs.json"
        if not receipt.is_file():
            raise SystemExit("matched latent comparison requires the original native mid4_inputs.json receipt")
        mapping = json.loads(receipt.read_text())["actions_json_sha256"]
    if mapping != P.sha256(P.TRAIN_JSON) or cfg["stats_sha256"] != P.sha256(P.STATS) or action_record != cfg["action"]:
        raise SystemExit("comparison inputs differ from the recorded training mapping, action table, or token stats")
    return {key: cfg[key] for key in TRAIN_KEYS} | {"action_episode_mapping_sha256": mapping}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--step", type=int, required=True, help="native: original full endpoints; C4: an endpoint recorded in saved config")
    ap.add_argument("--out", default=None)
    ap.add_argument("--dec_dir", default=str(P.DEC))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--bs", type=int, default=20)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max_eps", type=int, default=0)
    ap.add_argument("--latent-mse", action="store_true", help="also save latent rollout MSE as zroll/<set> (always enabled for C4)")
    a = ap.parse_args(argv)
    import h5py
    run = Path(a.run)
    cfg = json.load(open(run / "config.json"))
    use_c4 = TR.c4_mode(cfg)
    if not use_c4 and a.step not in TR.CKPTS:
        ap.error(f"native --step must be one of {TR.CKPTS}")
    label = label_of(cfg, a.step)
    out = Path(a.out or P.RUNS / "eval" / f"{label}.npz")
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    t0 = time.time()
    dev = torch.device(a.device)
    wpath = run / f"weights_step{a.step}.pt"
    model, bank = restore_model(cfg, wpath, a.step, dev)
    PT = cfg["kind"] == "PT"
    n_tok = P.N_PATCH if PT else 1
    _, _, rec = TR.action_table()
    mean, std = torch.tensor(rec["mean"]), torch.tensor(rec["std"])
    act_equal = rec["mean"] == cfg["action"]["mean"] and rec["std"] == cfg["action"]["std"]
    if not act_equal:
        raise SystemExit("the action statistics differ from the run's config.json record")
    comparison_training = comparison_recipe(run, cfg, rec) if use_c4 or a.latent_mse else None
    st = TR.Standardize(cfg["kind"], dev)
    ev = json.load(open(P.EVTOK / "index.json"))
    counts = np.load(P.COUNTS, allow_pickle=False)
    decs = {}
    if PT:
        P.dino_env()
        import lc6p_decoder as D
        import lc6p_vread as VR
        decs = {p: D.load_decoder(Path(a.dec_dir) / f"D{p}" / "decoder.pt", dev) for p in (0, 1)}
    pool = ProcessPoolExecutor(a.workers) if (PT and a.workers > 1) else None
    arr, names_ok = {}, {}
    try:
        with h5py.File(P.EVAL_H5, "r") as f:
            for key in P.L.SETS:
                names = [str(x) for x in counts[f"names/{key}"]]
                g = f[key]
                h5n = [x.decode() if isinstance(x, bytes) else str(x) for x in g["names"][:]]
                names_ok[key] = ev["sets"][key]["names"] == names and h5n[: len(names)] == names
                if not names_ok[key]:
                    raise SystemExit(f"{key}: the episode names differ between counts.npz, the token index and eval_sets.h5")
                n = min(a.max_eps, len(names)) if a.max_eps else len(names)
                num = np.array(ev["sets"][key]["numbers"][:n])
                tokf = np.load(P.EVTOK / ev["sets"][key]["file"], mmap_mode="r")
                raw_act = g["action"][: n * P.T_RAW].reshape(n, P.T_RAW, -1)
                z1, zc = np.full((n, T13), np.nan), np.full((n, T13), np.nan)
                rmean, omean = np.full((n, T13, M.VIS), np.nan, np.float32), np.full((n, T13, M.VIS), np.nan, np.float32)
                zroll = np.full((n, T13), np.nan) if use_c4 or a.latent_mse else None
                px = {"roll": np.full((n, T13), np.nan), "one": np.full((n, T13), np.nan)}
                for s in range(0, n, a.bs):
                    e = min(n, s + a.bs)
                    tok = torch.from_numpy(np.ascontiguousarray(tokf[s:e][:, P.L.RAW5])).to(dev)          # (b, 13, 196, 384) float16
                    x = st(tok)                                                                         # (b, 13, n_tok, 384)
                    b = x.shape[0]
                    Z = x.reshape(b, T13, -1)
                    raw_A = fs_actions(raw_act[s:e], mean, std).to(dev)
                    A = raw_A if use_c4 else model.action_encoder(raw_A)
                    roll, one = run_batch(model, Z, A, bank)
                    if zroll is not None:
                        zroll[s:e, C4:] = ((roll - Z[:, C4:]) ** 2).mean(-1).float().cpu().numpy()
                    z1[s:e, C4:] = ((one - Z[:, C4:]) ** 2).mean(-1).float().cpu().numpy()
                    zc[s:e, 1:] = ((Z[:, :-1] - Z[:, 1:]) ** 2).mean(-1).float().cpu().numpy()
                    back = lambda q: q.reshape(b, -1, n_tok, M.VIS) * st.sd + st.mu                     # token values (PT) or the mean token (PV)
                    rb, ob = back(roll), back(one)
                    rmean[s:e, :C4] = P.mean_token(tok[:, :C4]).cpu().numpy()
                    rmean[s:e, C4:] = rb.mean(2).float().cpu().numpy()
                    omean[s:e, C4:] = ob.mean(2).float().cpu().numpy()
                    if PT:
                        for q, t in (("roll", rb), ("one", ob)):
                            tt = t.float().cpu().numpy()
                            u8 = np.concatenate([VR.draw(decs[int(num[s + i]) % 2], tt[i], dev) for i in range(b)])
                            px[q][s:e, C4:] = VR.count(u8, pool).reshape(b, T13 - C4)
                        if key in VIDEO:
                            for r in VIDEO[key]:
                                if s <= r < e:
                                    v = torch.cat([tok[r - s, :C4].float(), rb[r - s]], 0)
                                    arr[f"video_tokens/{key}/{r}"] = v.half().cpu().numpy()
                arr[f"z1/{key}"], arr[f"z1/copy/{key}"] = z1, zc
                if zroll is not None:
                    arr[f"zroll/{key}"] = zroll
                arr[f"roll_mean/{key}"], arr[f"one_mean/{key}"] = rmean, omean
                if PT:
                    arr[f"px/roll/{key}"], arr[f"px/one/{key}"] = px["roll"], px["one"]
                print(f"{label} {key}: {n} episodes ({time.time() - t0:.0f} s)", flush=True)
    finally:
        if pool is not None:
            pool.shutdown()
    meta = {"label": label, "kind": cfg["kind"], "arm": cfg["arm"], "seed": cfg["seed"], "step": a.step, "run": str(run.resolve()), "weights_sha256": P.sha256(wpath),
            "train_config_sha256": P.sha256(run / "config.json"), "c": C4, "steps": list(range(C4, T13)), "action_stats_equal_config": act_equal, "names_equal": names_ok,
            "decoders_sha256": {p: P.sha256(Path(a.dec_dir) / f"D{p}" / "decoder.pt") for p in (0, 1)} if PT else None,
            "inputs_sha256": {"stats": P.sha256(P.STATS), "evaltok_index": P.sha256(P.EVTOK / "index.json"), "counts": P.sha256(P.COUNTS), "eval_h5": P.sha256(P.EVAL_H5)},
            "device": P.FC.device_record(a.device), "host": os.uname().nodename, "max_eps": a.max_eps, "torch": torch.__version__,
            "code_sha256": {f: P.sha256(Path(__file__).parent / f) for f in ("lc6p_eval.py", "lc6p_train.py", "lc6p_models.py", "lc6p_common.py", "lc6p_vread.py")}
            | ({"lc_eval.py": P.sha256(P.ROOT / "results" / "lehami_cloth" / "lc_eval.py")} if not use_c4 else {}), "seconds": round(time.time() - t0, 1)}
    if comparison_training is not None:
        meta["comparison_training"] = comparison_training
    if use_c4:
        meta |= {"c4": True, "c4_source": cfg["c4_source"], "c4_bank": cfg["c4_bank"]}
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(out) + ".tmp.npz"
    np.savez(tmp, meta=np.array(json.dumps(meta, default=str)), **arr)
    os.replace(tmp, out)
    print(f"wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
