"""LH-P comparison rows: re-evaluate a LeWM PhyWorld checkpoint with another rollout start (notes/lehami.md, "Evaluation").

The stored LeWM rollout starts from the real frames 0..2, so its first predicted frame is 3. LH-P's rollout starts from the
anchor frame 3 (first predicted frame 4, k = 10 is frame 13). With --context-start 1 the checkpoint is rolled out from the
real frames 1..3 (history 3, zero action) and frames 4..31 are predicted. Nothing is trained. The report takes the one-step
values from the stored eval file (frames 4..12); this script recomputes the one step too (emb_onestep in the output) so that
the whole path can be compared with the stored file (check f).

  python -I results/lehami_phyworld/reeval_lewm.py --run <LeWM run dir with config.json> --weights <weights_epoch_10.pt>
         --stored <stored eval npz, with _cf.npz next to it> --out <out dir> --tag run1 [--context-start 1] [--max-eval 0]
         [--device cuda] [--cache-dir <dir>]

Steps: encode the 3,000 ID fit videos and the eval videos with the checkpoint (float32; --cache-dir keeps them for the next
call with the same weights), recompute emb_onestep (frame t from the real t-3..t-1) and the rollout from the context, replace
both in the stored eval file, and run readout_cf.cross_fit again (same probe code, folds, seeds as the stored files).
Writes <out>/reeval_<tag>_ctx<k>.npz (emb_real, emb_onestep, emb_rollout, xy_cf_*, r_cf_*, r_cfridge_*, fold) and .json.
With --context-start 0 this is check (f): the original context must give the stored values. The json then lists the largest
absolute differences to the stored embeddings (float16, as stored) and cross-fit readouts, and the group means of the one step
(frames 4..12 and the old frames 3..12) and of the rollout (old k = 10, frame 12) from the stored and the recomputed readouts.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import lh_common as C  # noqa: E402
import eval_phyworld as EP  # noqa: E402
import readout_cf as RC  # noqa: E402
import report_lehami as RL  # noqa: E402
import report_phyworld as RP  # noqa: E402

T, H = EP.T, EP.H
KINDS = EP.KINDS


@torch.no_grad()
def rollout_ctx(model, E, dev, start, bs=1024):
    """frames start+3..T-1 predicted from the real frames start..start+2; frames before start+3 are the real ones"""
    out = []
    for s in range(0, len(E), bs):
        ctx = E[s : s + bs, start : start + H].to(dev)
        act = model.action_encoder(torch.zeros(len(ctx), H, 1, device=dev))
        for _ in range(T - start - H):
            ctx = torch.cat([ctx, model.predict(ctx[:, -H:], act)[:, -1:]], 1)
        if start:
            ctx = torch.cat([E[s : s + bs, :start].to(dev), ctx], 1)
        out.append(ctx.float().cpu())
    return torch.cat(out)


def group_values(L, ins):
    """group means of the one step (new frames 4..12 and old frames 3..12) and of the stored-convention rollout (k = 10 = frame 12)
    from an eval dict with the cross-fit keys"""
    A = RL.make_arrays(L, ins, first=3)
    out = {}
    for gname, b in (("ID", "id"), ("slow", "slow"), ("fast", "fast")):
        g = (A["rc"] == "id") & (A["vc"] == b)
        out[gname] = {"onestep_frames_4_12": float(np.nanmean(RC.MR.per_video(A["vx"]["onestep"], RL.ONE)[g])),
                      "onestep_frames_3_12": float(np.nanmean(RC.MR.per_video(A["vx"]["onestep"], RP.ONE)[g])),
                      "rollout_old_k10_frame12": float(np.nanmean(A["vx"]["rollout"][g, 10 + H - 1])),
                      "real_frames_4_12": float(np.nanmean(RC.MR.per_video(A["vx"]["recon"], RL.ONE)[g]))}
    return out


def encode_all(model, N, fit_ids, dev, cache, log):
    enc = EP.Encoder(model, dev)
    if cache and (cache / "E.npy").exists() and (cache / "Ef.npy").exists():
        log(f"embeddings from the cache {cache}")
        return torch.from_numpy(np.load(cache / "E.npy")), np.load(cache / "Ef.npy")
    E = EP.encode_videos(EP.DATA / "parabola_eval.h5", np.arange(N), enc)
    log(f"encoded {N} eval videos")
    Ef = EP.encode_videos(EP.DATA / "parabola_train.h5", fit_ids, enc).numpy()
    log(f"encoded {len(Ef)} ID fit videos")
    if cache:
        cache.mkdir(parents=True, exist_ok=True)
        np.save(cache / "E.npy", E.numpy())
        np.save(cache / "Ef.npy", Ef)
    return E, Ef


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--stored", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--context-start", type=int, default=1)
    ap.add_argument("--max-eval", type=int, default=0, help="first N eval videos only (test)")
    ap.add_argument("--fit-videos", type=int, default=0, help="first N of the stored fit videos only (test); 0 = all")
    ap.add_argument("--dinowm", default=str(C.ROOT / "results" / "phyworld" / "main" / "eval_step60000.npz"))
    ap.add_argument("--cache-dir", default="", help="keep / reuse the encoded embeddings here (a subfolder per weights file and size)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    torch.set_num_threads(a.threads)
    dev = torch.device(a.device)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:6.0f} s] {m}", flush=True)  # noqa: E731

    stored = Path(a.stored)
    L = dict(np.load(stored))
    Lc = dict(np.load(f"{stored.with_suffix('')}_cf.npz"))
    N = a.max_eval or len(L["params"])
    if a.fit_videos:
        L["fit_videos"] = L["fit_videos"][: a.fit_videos]
    L = {k: (v[:N] if k != "fit_videos" and getattr(v, "ndim", 0) >= 1 and len(v) == len(L["params"]) else v) for k, v in L.items()}
    model = EP.load_model(a.run, a.weights, dev)
    cache = Path(a.cache_dir) / f"{C.sha256_of(a.weights, 12)}_{N}_{len(L['fit_videos'])}" if a.cache_dir else None
    E, Ef = encode_all(model, N, L["fit_videos"], dev, cache, log)
    diff = float(np.abs(E.numpy() - L["emb_real"].astype(np.float32)).max())
    log(f"max |embedding - stored| = {diff:.4f} (the stored file is float16; the embeddings have std 1)")
    assert diff < 0.05, f"the stored eval file does not belong to these weights (max diff {diff})"

    R = rollout_ctx(model, E, dev, a.context_start)
    ONE = EP.onestep(model, E, dev)
    L_new = dict(L)
    L_new["emb_real"] = E.numpy().astype(np.float16)
    L_new["emb_onestep"] = ONE.numpy().astype(np.float16)
    L_new["emb_rollout"] = R.numpy().astype(np.float16)
    cf, fold, check = RC.cross_fit(L_new, Ef, dev, log)
    np.savez_compressed(out / f"reeval_{a.tag}_ctx{a.context_start}.npz", fold=fold, **cf,
                        **{f"emb_{k}": L_new[f"emb_{k}"] for k in ("real", "onestep", "rollout")})
    meta = {"run": str(Path(a.run).resolve()), "weights": str(Path(a.weights).resolve()), "stored": str(stored.resolve()),
            "context_start": a.context_start, "first_predicted_frame": a.context_start + H, "eval_videos": N, "fit_videos": int(len(Ef)),
            "eval_embedding_max_diff_to_stored": diff, "check_real_frames": check, "seconds": round(time.time() - t0),
            "gpu": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu", "torch": torch.__version__,
            "code_sha256": {"reeval_lewm.py": C.sha256_of(Path(__file__), 16), "eval_phyworld.py": C.sha256_of(C.LEWM / "phyworld" / "eval_phyworld.py", 16),
                            "readout_cf.py": C.sha256_of(C.LEWM / "phyworld" / "readout_cf.py", 16)}}
    if a.context_start == 0:
        # check (f): the original context against the stored values
        own = EP.rollout(model, E, dev)  # eval_phyworld's own rollout, same inputs
        f16 = lambda x: x.astype(np.float16)  # noqa: E731
        sr, so = L["emb_rollout"], L["emb_onestep"]
        meta["check_f"] = {
            "rollout_vs_eval_phyworld_rollout_max_abs": float((R - own).abs().max()),
            "emb_real_vs_stored_max_abs": diff,
            "emb_onestep_vs_stored_max_abs": float(np.abs(L_new["emb_onestep"].astype(np.float32)[:, H:] - so.astype(np.float32)[:, H:]).max()),
            "emb_onestep_vs_stored_equal_fraction": float((L_new["emb_onestep"][:, H:] == so[:, H:]).mean()),
            "emb_rollout_vs_stored_max_abs": float(np.abs(L_new["emb_rollout"].astype(np.float32) - sr.astype(np.float32)).max()),
            "emb_rollout_vs_stored_equal_fraction": float((L_new["emb_rollout"] == sr).mean()),
            "emb_abs_max_stored": float(np.abs(sr.astype(np.float32)).max()),
        }
        for k in ("xy_cf", "r_cf"):
            for kind in ("real", "onestep", "rollout"):
                x, y = cf[f"{k}_{kind}"], Lc[f"{k}_{kind}"][:N]
                m = np.isfinite(x) & np.isfinite(y)
                meta["check_f"][f"{k}_{kind}_max_abs_diff_to_stored"] = float(np.abs(x[m] - y[m]).max())
                meta["check_f"][f"{k}_{kind}_nan_pattern_equal"] = bool((np.isnan(x) == np.isnan(y)).all())
        D = RC.MR.analyse(a.dinowm)
        ins = D["ok"]["real"][:N]
        Ls = dict(L, **{k: v[:N] for k, v in Lc.items() if k != "fold"})
        Ln = dict(L_new, **cf)
        vs, vn = group_values(Ls, ins), group_values(Ln, ins)
        meta["check_f"]["group_values_stored"] = vs
        meta["check_f"]["group_values_recomputed"] = vn
        meta["check_f"]["group_value_differences"] = {g: {k: vn[g][k] - vs[g][k] for k in vs[g]} for g in vs}
    (out / f"reeval_{a.tag}_ctx{a.context_start}.json").write_text(json.dumps(meta, indent=1, default=float))
    log("done")


if __name__ == "__main__":
    main()
