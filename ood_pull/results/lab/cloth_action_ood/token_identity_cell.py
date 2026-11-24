"""The token identity residual of A2 (z1/<m> = z1/copy - 2 zb/<m> + zc/<m>; check_eval.py: |z1 - (cp - 2 zb + zc)| / cp <= 1e-4, cp = z1/copy) in four views. CPU only. Numbers, no verdict.
Request of Engineer, 2026-11-12 19:4x UTC. One (part, label, split); the default is part_mid4.npz, mid4_s1_e15, a125_n3 (the entry of a2_check.json with the false flag).

  1 cell       the cell with the largest relative residual of (label, split): episode, step, z1, z1/copy, zb, zc as stored (float32, printed as float64) and the residual (absolute, relative)
  2 counts     cells of that (label, split) with a relative residual over 1e-4, 1e-5, 1e-6, 1e-7; the largest residual without the top cell
  3 maxima     the largest relative residual of every (label, split) of the part (the same label in the other splits, the other labels in the same split) and of every A2 part
  4 recompute  the one episode of the cell on the CPU with the same functions as cloth_size_eval2.py (load_model, Episode, ahead, the dataset class that eval_ood.py swaps in): the tokens
               z_real (13 frames) and zhat (12 one-step predictions) in float32, then z1, cp, zb, zc of the 12 steps with
                 f32     the operations of cloth_size_eval2.py in float32 on the CPU (mean over patches and dims of float32 products)
                 f32/64  the float32 products of f32, summed in float64
                 f64     the float32 tokens converted to float64, products and mean in float64
               the identity residual of each (absolute, relative to cp), the error of each f32 quantity against f64, and the stored GPU values of the same cell for comparison
               (the CPU tokens differ from the GPU tokens by float32 rounding of the network, so the CPU f32 values equal the GPU values only to about that precision).
Run it with the environment of thread0/repro/env.sh. Without a GPU: bash results/lab/cloth_action_ood/run_token_cell.sh [arguments] (about 5 s). With --device cuda (one GPU job of
about a minute, run_token_cell_gpu.sh, to be started by Hardware) the tokens come from the GPU as in the evaluation: the f32 variant is then the operation of the evaluation on the GPU
(it should equal the stored values of the cell; max_abs_difference_f32_to_stored says how far it does), f32_cpu is the same float32 mean on the CPU, f32/64 and f64 start from the same tokens.
usage: python token_identity_cell.py [--part <npz>] [--label mid4_s1_e15] [--split a125_n3] [--episode N --step K] [--parts_glob <glob of the A2 parts>] [--out <json>] [--no_recompute]
       [--device cpu|cuda] [--threads 4]
"""
import argparse
import glob
import hashlib
import json
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import token_identity_diag as D  # noqa: E402  (cells_of: the residual as check_eval.py defines it)

ROOT = os.environ["DINO_WORK"]
REPO = f"{ROOT}/thread0"
NEW_DATA = os.environ.get("DATASET_DIR", os.environ["DINO_WORK"] + "/data") + "/cloth_sim_action_ood"
THRESHOLDS = (1e-4, 1e-5, 1e-6, 1e-7)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def stage_npz(z, label, split, parts_glob, episode=None, step=None):
    z1, cp, zb, zc, m, res, scale, rounding = D.cells_of(z, split, label)
    r = np.where(m, res, np.nan)
    if episode is None:
        e, k = np.unravel_index(np.nanargmax(r), r.shape)
    else:
        e, k = episode, step - 1
    stored = {n: float(z[f"{split}/{n}"][e, k + 1]) for n in (f"z1/{label}", "z1/copy", f"zb/{label}", f"zc/{label}")}
    absres = abs(stored[f"z1/{label}"] - (stored["z1/copy"] - 2 * stored[f"zb/{label}"] + stored[f"zc/{label}"]))
    top_removed = r.copy()
    top_removed[e, k] = np.nan
    cell = {"episode": int(e), "episode_name": str(z[f"{split}/names"][e]), "step": int(k + 1), "z1": stored[f"z1/{label}"], "z1_copy": stored["z1/copy"], "zb": stored[f"zb/{label}"], "zc": stored[f"zc/{label}"],
            "dtype_stored": str(z[f"{split}/z1/{label}"].dtype), "absolute_residual": absres, "relative_residual": absres / stored["z1/copy"], "relative_residual_check_eval": float(res[e, k]),
            "terms_over_cp": float(scale[e, k]), "residual_in_float32_roundings_of_the_terms": float(rounding[e, k])}
    counts = {"cells": int(m.sum()), **{f"over_{t:g}": int((m & (res > t)).sum()) for t in THRESHOLDS}, "largest_without_the_top_cell": float(np.nanmax(top_removed)),
              "second_largest_cell": None}
    j = np.unravel_index(np.nanargmax(top_removed), top_removed.shape)
    counts["second_largest_cell"] = {"episode": int(j[0]), "step": int(j[1] + 1), "relative_residual": float(top_removed[j]), "z1_copy": float(cp[j])}

    def table(z_, tag):
        meta = json.loads(str(z_["meta"]))
        out = {}
        for sp in sorted({k_.split("/")[0] for k_ in z_.files if k_.endswith("/kf")}):
            for lab in meta["models"]:
                *_, mm, rs, _, _ = D.cells_of(z_, sp, lab)
                rr = np.where(mm, rs, np.nan)
                out.setdefault(lab, {})[sp] = {"max": float(np.nanmax(rr)), "over_1e-4": int((mm & (rs > 1e-4)).sum()), "over_1e-5": int((mm & (rs > 1e-5)).sum()), "cells": int(mm.sum())}
        return out
    maxima = {os.path.basename(p): table(np.load(p), p) for p in sorted(glob.glob(parts_glob))}
    return cell, counts, maxima


def stage_recompute(zf, label, split, episode, step, threads, device):
    import torch
    os.chdir(REPO)  # cloth_size_eval2.py puts the working directory on sys.path and reads the hydra configs relative to it
    sys.dont_write_bytecode = True
    sys.path[:0] = [REPO, os.path.join(REPO, "repro", "eval")]
    import hydra
    import cloth_size_eval2 as E
    torch.set_num_threads(threads)
    new_split = re.compile(r"^(a\d{3}|ind)_n[0-9.]+_test$")
    orig = E.ACWMPhysDataset
    E.ACWMPhysDataset = lambda data_path, sp, *a, **kw: orig(NEW_DATA if new_split.match(sp) else data_path, sp, *a, **kw)  # as eval_ood.py
    meta = json.loads(str(zf["meta"]))
    name, epoch = meta["models"][label]
    first_label = next(iter(meta["models"]))
    ck_path = os.path.join(os.environ["DINO_TRAIN"], "outputs", name, "checkpoints", f"model_{epoch}.pth")
    out = {"device": device, "gpu_name": (torch.cuda.get_device_name(0) if device.startswith("cuda") else None), "gpu_name_of_the_part": meta.get("gpu_name"), "threads": threads, "torch": torch.__version__, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "label": label, "model": [name, int(epoch)], "first_label_of_the_part": first_label,
           "checkpoint": {"path": ck_path, "sha256": E.sha256(ck_path), "sha256_in_the_part": meta["checkpoints"][label]["sha256"]}}
    out["checkpoint"]["equal"] = out["checkpoint"]["sha256"] == out["checkpoint"]["sha256_in_the_part"]
    dev = device
    with torch.no_grad():
        model, cfg = E.load_model(name, int(epoch), dev)
        enc_model = model if first_label == label else E.load_model(meta["models"][first_label][0], int(meta["models"][first_label][1]), dev)[0]
        H, f, hw = cfg.num_hist, cfg.frameskip, E.OBS_HW["cloth_sim"]
        ds = cfg.env.dataset
        tf = hydra.utils.instantiate(ds.transform)
        kw = dict(normalize_action=cfg.normalize_action, action_dims=list(ds.action_dims), action_format=ds.action_format)
        train = E.ACWMPhysDataset(ds.data_path, "ind_train", **kw)
        d = E.ACWMPhysDataset(ds.data_path, f"{split}_test", transform=tf, action_stats=(train.action_mean, train.action_std), **kw)
        out["episode_name"] = d.video_names[episode]
        out["episode_name_equal_to_the_part"] = bool(out["episode_name"] == str(zf[f"{split}/names"][episode]))
        ep = E.Episode(d, episode, tf, hw)
        kf = min(len(ep.act) // f, (ep.n_obs - 1) // f) + 1
        fo = ep.vis[: f * (kf - 1) + 1 : f]
        fa = ep.act[: f * (kf - 1)].reshape(kf - 1, -1)
        zero = lambda b, t: torch.zeros(b, t, 1, device=dev)
        z_real = enc_model.encode_obs({"visual": fo[None].to(dev), "proprio": zero(1, kf)})
        out["max_abs_difference_of_z_real_between_the_first_model_and_the_label_model"] = 0.0 if enc_model is model else float((model.encode_obs({"visual": fo[None].to(dev), "proprio": zero(1, kf)})["visual"] - z_real["visual"]).abs().max())
        s0, zk = E.ahead(model, fo, fa, H, 1, dev)
        zr, zh = z_real["visual"][0], zk["visual"][:, 0]  # (kf, patches, dims), (kf - s0, patches, dims)
        out["tokens"] = {"z_real": list(zr.shape), "zhat": list(zh.shape), "dtype": str(zr.dtype), "kf": int(kf), "s0": int(s0)}

        def four(zh_, zr_, mean):
            zt_, prev_ = zr_[s0:], zr_[s0 - 1 : kf - 1]
            dp, dr = zh_ - prev_, zt_ - prev_
            return {"z1": mean((zh_ - zt_) ** 2), "cp": mean((zr_[1:] - zr_[:-1]) ** 2), "zb": mean(dp * dr), "zc": mean(dp * dp)}
        zh_c, zr_c = zh.cpu(), zr.cpu()  # the float32 tokens on the CPU
        v = {"f32": four(zh, zr, lambda t: t.mean((1, 2)))}  # the operations of cloth_size_eval2.py on the device of the run
        v["f32_cpu"] = four(zh_c, zr_c, lambda t: t.mean((1, 2)))  # the same float32 mean on the CPU (the same as f32 in a CPU run)
        v["f32/64"] = four(zh_c, zr_c, lambda t: t.double().mean((1, 2)))
        v["f64"] = four(zh_c.double(), zr_c.double(), lambda t: t.mean((1, 2)))
    v = {k: {q: t.double().cpu().numpy() for q, t in d_.items()} for k, d_ in v.items()}
    gpu = {q: zf[f"{split}/{n}"][episode, 1:13].astype(np.float64) for q, n in (("z1", f"z1/{label}"), ("cp", "z1/copy"), ("zb", f"zb/{label}"), ("zc", f"zc/{label}"))}
    v["gpu_stored"] = gpu
    i = step - 1
    out["max_abs_difference_f32_to_stored"] = {q: float(np.max(np.abs(v["f32"][q] - gpu[q]))) for q in ("z1", "cp", "zb", "zc")}
    out["f32_equals_stored_in_all_12_steps"] = bool(all(np.array_equal(v["f32"][q], gpu[q]) for q in ("z1", "cp", "zb", "zc")))

    def resid(d_):
        a = np.abs(d_["z1"] - (d_["cp"] - 2 * d_["zb"] + d_["zc"]))
        return a, a / d_["cp"]
    res = {}
    for k, d_ in v.items():
        a, rel = resid(d_)
        res[k] = {"values_at_the_cell": {q: float(d_[q][i]) for q in ("z1", "cp", "zb", "zc")}, "absolute_residual_at_the_cell": float(a[i]), "relative_residual_at_the_cell": float(rel[i]),
                  "relative_residual_by_step": [float(x) for x in rel], "largest_relative_residual_of_the_12_steps": float(rel.max()), "step_of_the_largest": int(rel.argmax() + 1)}
    out["variants"] = res
    out["error_of_f32_against_f64_at_the_cell"] = {q: {"absolute": float(v["f32"][q][i] - v["f64"][q][i]), "relative": float((v["f32"][q][i] - v["f64"][q][i]) / v["f64"][q][i])} for q in ("z1", "cp", "zb", "zc")}
    out["error_of_f32_against_f64_largest_over_the_12_steps"] = {q: float(np.max(np.abs(v["f32"][q] - v["f64"][q]) / np.abs(v["f64"][q]))) for q in ("z1", "cp", "zb", "zc")}
    out["gpu_stored_against_cpu_f64_at_the_cell"] = {q: {"absolute": float(gpu[q][i] - v["f64"][q][i]), "relative": float((gpu[q][i] - v["f64"][q][i]) / v["f64"][q][i])} for q in ("z1", "cp", "zb", "zc")}
    out["gpu_stored_against_cpu_f64_largest_relative_over_the_12_steps"] = {q: float(np.max(np.abs(gpu[q] - v["f64"][q]) / np.abs(v["f64"][q]))) for q in ("z1", "cp", "zb", "zc")}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--part", default=f"{ROOT}/runs/lab/cloth_action_ood/eval/part_mid4.npz")
    ap.add_argument("--label", default="mid4_s1_e15")
    ap.add_argument("--split", default="a125_n3")
    ap.add_argument("--episode", type=int, default=None)
    ap.add_argument("--step", type=int, default=None)
    ap.add_argument("--parts_glob", default=f"{ROOT}/runs/lab/cloth_action_ood/eval/part_*.npz")
    ap.add_argument("--out", default=f"{HERE}/values/token_identity_cell.json")
    ap.add_argument("--no_recompute", action="store_true")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    a = ap.parse_args()
    assert (a.episode is None) == (a.step is None), "--episode and --step go together"
    zf = np.load(a.part)
    cell, counts, maxima = stage_npz(zf, a.label, a.split, a.parts_glob, a.episode, a.step)
    res = {"made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "part": a.part, "part_sha256": sha256(a.part), "label": a.label, "split": a.split,
           "cell": cell, "counts_in_the_label_and_split": counts, "maxima_by_part_label_split": maxima}
    c = cell
    print(f"cell: {a.label} {a.split} episode {c['episode']} ({c['episode_name']}) step {c['step']}: z1 {c['z1']!r}  cp {c['z1_copy']!r}  zb {c['zb']!r}  zc {c['zc']!r}  "
          f"abs residual {c['absolute_residual']:.4e}  relative {c['relative_residual']:.6e}")
    print("counts:", json.dumps(counts))
    for p, labs in maxima.items():
        for lab, sps in labs.items():
            print(f"  {p} {lab}: " + ", ".join(f"{s} {v['max']:.3e} ({v['over_1e-4']}/{v['over_1e-5']})" for s, v in sps.items()))
    if not a.no_recompute:
        res["recompute"] = stage_recompute(zf, a.label, a.split, c["episode"], c["step"], a.threads, a.device)
        r = res["recompute"]
        print("recompute: checkpoint equal", r["checkpoint"]["equal"], "episode name equal", r["episode_name_equal_to_the_part"], "max |z_real(first) - z_real(label)|", r["max_abs_difference_of_z_real_between_the_first_model_and_the_label_model"])
        for k, d_ in r["variants"].items():
            print(f"  {k:11s}: z1 {d_['values_at_the_cell']['z1']:.9e} cp {d_['values_at_the_cell']['cp']:.9e} zb {d_['values_at_the_cell']['zb']:.9e} zc {d_['values_at_the_cell']['zc']:.9e}  "
                  f"abs residual {d_['absolute_residual_at_the_cell']:.3e}  relative {d_['relative_residual_at_the_cell']:.3e}  (largest of the 12 steps {d_['largest_relative_residual_of_the_12_steps']:.3e} at step {d_['step_of_the_largest']})")
        print("  f32 against f64 at the cell:", json.dumps(r["error_of_f32_against_f64_at_the_cell"]))
        print("  gpu stored against cpu f64 at the cell:", json.dumps(r["gpu_stored_against_cpu_f64_at_the_cell"]))
        print("  f32 equals the stored values in all 12 steps:", r["f32_equals_stored_in_all_12_steps"], "; max abs difference f32 to stored:", json.dumps(r["max_abs_difference_f32_to_stored"]))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out + ".tmp", "w") as f:
        json.dump(res, f, indent=1)
    os.replace(a.out + ".tmp", a.out)
    print("written", a.out)


if __name__ == "__main__":
    main()
