"""cloth mid4 PT-C: the inputs of the training (design results/lab/design/20261206_cloth_mid4_ptc/design.md, 61d991a2; 4, 7; Coder 2026-12-06). dino_wm env.

The LC6-patch trainer (results/lc6_patch/lc6p_train.py, passed, unchanged) reads three things that hold the nine-size list: the token cache (LC6P_CACHE), the token
statistics (LC6P_STATS) and the raw-action file all9_train.h5 / .json (lc6p_common.TRAIN_H5 / TRAIN_JSON). This file makes the mid4 versions of the cache and of
the raw-action file; the statistics are made by lc6p_stats.py stats with LC6P_CACHE set to the new cache (unchanged code).

Training list (V-list): runs/lab/cloth_mid4_seeds03/train/out/train_cloth_sim_h1f5_mid4_split.json, the file the DINO-WM mid4 seeds 0 and 3 wrote
  (runs/lab/cloth_multisize/train/mid4_s12/out/ has seeds 1 and 2's copy; the two are compared byte for byte): base_train (none: 0 episodes of ind_train), then
  splits.<size>_train.train in the order of extra_split (a060, a080, a125, a160). Checked: 950 per split, 3,800 in all, no repeat, every episode number mod 40 in
  0..18 (the file's remainders), and the counts equal summary.per_split.

actions  <M4_DATA>/mid4_actions.h5 (+ .json): the layout of results/lehami_cloth/lc_convert.py without the pixels: action (N, 6) float32, row t = frame t and the
         action from frame t to t + 1, dims 0, 1, 2, 4, 5, 6 of the raw metadata actions (ACWMPhysDataset action_format "raw"), the last row of an episode NaN;
         ep_idx, step_idx, ep_len, ep_offset. The json has the episodes (split, name) in the list order, the mean / std of the non-NaN rows (population std;
         lc6p_train.action_table makes its own z-score from the h5 at training time), V-list, the sha256 of the split files and of every metadata.pt, this code's sha256.
cache    <M4_DATA>/cache: train_tokens.npy (frames, 196, 384) float16, train_actions.npy, index.json, CACHE_DONE, the format of
         results/lab/fixed_token/train_cloth.py cmd_cache (the LC6-patch cache): the same cfg (cloth_sim_slim.pt), dataset transform, Resize 196, dinov2_vits14,
         .half(), batches of 256 frames (lc6p_common.encode), the action statistics of ind_train (checked against the slim's), train_actions.npy = the dataset's
         normalized actions. Episodes that are in the LC6-patch cache (same split and video name) are copied from it (design 4: not encoded again); their actions must
         equal the cache's bit for bit. Each episode's index entry has "source": "lc6_patch_cache" or "encoded". No valid set: lc6p_train reads only the train set.
vcache   design 7 V-cache: per size the first and the middle episode of the encoded ones and the first copied one, all 65 raw frames, encoded again by the evaluation
         path (lc6p_common.encode) and compared with the cache rows (cells that differ, largest |difference|), and every copied episode compared with the LC6-patch
         cache rows (must be bit equal). The re-encoded sample is bit equal only on the card kind that made the rows: the LC6-patch cache was made on an
         RTX 3090 Ti, so the cache and vcache commands are run on that card kind (GPU 0) for one card kind in the whole cache (a CPU re-encode of a GPU row differs
         in about half of the cells, up to 0.17, seen in the test).
usage (cwd thread0-clothsize, env sourced):
  python results/cloth_mid4/m4_prep.py actions [--workers 12]
  python results/cloth_mid4/m4_prep.py cache [--workers 8] [--device cuda]
  python results/cloth_mid4/m4_prep.py vcache --out runs/cloth_mid4/stage1/v_cache.json [--device cuda]
Test hook: --max_per_split N (actions, cache): the first N copied and the first N encoded episodes of every split (V-list is then recorded but not required).
Outputs are never overwritten.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("LP_ROOT") or os.environ.get("DINO_WORK") or HERE.parents[1])
LC6P = ROOT / "results" / "lc6_patch"
sys.path.insert(0, str(LC6P))
import lc6p_common as P  # noqa: E402

SPLIT = Path(os.environ.get("M4_SPLIT") or ROOT / "runs/lab/cloth_mid4_seeds03/train/out/train_cloth_sim_h1f5_mid4_split.json")
SPLIT_S12 = Path(os.environ.get("M4_SPLIT_S12") or ROOT / "runs/lab/cloth_multisize/train/mid4_s12/out/train_cloth_sim_h1f5_mid4_split.json")
M4_DATA = Path(os.environ.get("M4_DATA") or ROOT / "data_ssd" / "cloth_mid4")
OLD_CACHE = Path(os.environ.get("M4_OLD_CACHE") or ROOT / "data_ssd" / "lc6_patch" / "cache")
CLOTH = "/data/dinowm/data/cloth_sim"
DIMS = [0, 1, 2, 4, 5, 6]
T_RAW, PER_SPLIT, N_TOTAL, MOD, REMS = 65, 950, 3800, 40, tuple(range(19))


def actions_h5():
    return M4_DATA / "mid4_actions.h5"


def cache_dir():
    return M4_DATA / "cache"


def number(name):
    return int(name.split("_")[1].split(".")[0])          # episode_00410.mp4 -> 410


def training_list(path=SPLIT):
    """[(split, video name)] in the training order of the split file and the V-list record"""
    s = json.load(open(path))
    lst = [(s["base_train"]["split"], n) for n in s["base_train"]["train"]]
    for sp in s["extra_split"].split(","):
        lst += [(sp, n) for n in s["splits"][sp]["train"]]
    per = {}
    for sp, _ in lst:
        per[sp] = per.get(sp, 0) + 1
    want = {k: v for k, v in s["summary"]["per_split"].items() if v}
    mods = all(number(n) % MOD in REMS for _, n in lst)
    same12 = SPLIT_S12.exists() and P.sha256(SPLIT_S12) == P.sha256(path)
    rec = {"per_split": per, "total": len(lst), "unique": len(set(lst)) == len(lst), "counts_equal_summary": per == want,
           "all_950": sorted(per) == ["a060_train", "a080_train", "a125_train", "a160_train"] and all(v == PER_SPLIT for v in per.values()),
           "number_mod40_in_0_18": mods, "split_file": str(path), "split_file_sha256": P.sha256(path),
           "seeds12_split_file": str(SPLIT_S12), "seeds12_file_equal": same12}
    rec["passed"] = bool(rec["unique"] and rec["counts_equal_summary"] and rec["all_950"] and mods and len(lst) == N_TOTAL and same12)
    return lst, rec


def list_record(lst):
    """train_cloth.list_record's fields (the same sha256 formula), with this list's source"""
    h = hashlib.sha256("\n".join(f"{a}/{b}" for a, b in lst).encode()).hexdigest()
    per = {}
    for a, _ in lst:
        per[a] = per.get(a, 0) + 1
    return {"n": len(lst), "per_split": per, "sha256": h, "source": str(SPLIT)}


def old_index():
    idx = json.load(open(OLD_CACHE / "index.json"))
    return idx, {(e["split"], e["name"]): e for e in idx["sets"]["train"]["episodes"]}


def subset(lst, n, old):
    """test hook: the first n copied and the first n encoded episodes of every split, in list order"""
    cnt, keep = {}, []
    for sp, nm in lst:
        k = (sp, "copied" if (sp, nm) in old else "encoded")
        if cnt.get(k, 0) < n:
            keep.append((sp, nm))
            cnt[k] = cnt.get(k, 0) + 1
    return keep


def out_paths(a):
    tag = f"_test{a.max_per_split}" if getattr(a, "max_per_split", 0) else ""
    return tag


# ------------------------------------------------------------------------------------------------ raw actions
def cmd_actions(a):
    import h5py
    import torch
    sys.path.insert(0, str(Path(P.FC.REPO_CLOTH)))
    from datasets.acwm_phys_dset import ACWMPhysDataset
    out = M4_DATA / f"mid4_actions{out_paths(a)}.h5"
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    t0 = time.time()
    lst, vl = training_list()
    if a.max_per_split:
        lst = subset(lst, a.max_per_split, old_index()[1])
    E, N = len(lst), len(lst) * T_RAW
    act = np.full((N, len(DIMS)), np.nan, np.float32)
    ds = {}
    for e, (sp, nm) in enumerate(lst):
        if sp not in ds:
            ds[sp] = ACWMPhysDataset(CLOTH, sp, transform=None, action_format="raw")
        d = ds[sp]
        i = d.video_names.index(nm)
        assert int(d.n_obs[i]) == T_RAW, (sp, nm, d.n_obs[i])
        x = d.actions[i][:, DIMS].float().numpy()
        assert x.shape == (T_RAW - 1, len(DIMS)), (sp, nm, x.shape)
        act[e * T_RAW: e * T_RAW + T_RAW - 1] = x
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(out) + ".tmp"
    with h5py.File(tmp, "w") as h:
        cols = (("action", act), ("ep_idx", np.repeat(np.arange(E, dtype=np.int32), T_RAW)), ("step_idx", np.tile(np.arange(T_RAW, dtype=np.int64), E)),
                ("ep_len", np.full(E, T_RAW, np.int32)), ("ep_offset", np.arange(E, dtype=np.int64) * T_RAW))
        for k, v in cols:
            h.create_dataset(k, data=v)
    os.replace(tmp, out)
    ok = act[~np.isnan(act).any(1)]
    side = {"episodes": [{"split": sp, "name": n} for sp, n in lst], "action_dims": DIMS, "action_mean": ok.mean(0).tolist(), "action_std": ok.std(0).tolist(),
            "V-list": vl, "max_per_split": a.max_per_split, "h5_sha256": P.sha256(out),
            "metadata_sha256": {sp: P.sha256(os.path.join(CLOTH, sp, "metadata.pt")) for sp in sorted({s for s, _ in lst})},
            "layout": "results/lehami_cloth/lc_convert.py without pixels", "code_sha256": P.sha256(__file__), "torch": torch.__version__,
            "made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "seconds": round(time.time() - t0, 1)}
    P.write_json(str(out).replace(".h5", ".json"), side)
    print(f"wrote {out}: {E} episodes, V-list {'passed' if vl['passed'] else 'FAILED'}, {time.time() - t0:.0f}s", flush=True)
    return 0 if (vl["passed"] or a.max_per_split) else 1


# ------------------------------------------------------------------------------------------------ token cache
class LazyFrames:
    """(split, name) episodes -> (k, transformed frames (n_obs, 3, 224, 224)): predictor_long.Frames' __getitem__ (d.get_frames(i, range(n_obs))[0]["visual"]) on
    datasets made in the worker by train_cloth.make_dataset with the ind_train action statistics (the same call as in the main process)"""

    def __init__(self, items, mean, std):
        self.items, self.mean, self.std = list(items), list(mean), list(std)
        self._ds, self._cfg = {}, None

    def __len__(self):
        return len(self.items)

    def __getitem__(self, k):
        import torch
        TC = P.dino_env()
        if self._cfg is None:
            self._cfg = TC.load_cfg()[1]
        sp, nm = self.items[k]
        if sp not in self._ds:
            self._ds[sp] = TC.make_dataset(self._cfg, sp, (torch.tensor(self.mean), torch.tensor(self.std)))
        d = self._ds[sp]
        i = d.video_names.index(nm)
        return k, d.get_frames(i, range(int(d.n_obs[i])))[0]["visual"]


def cmd_cache(a):
    import torch
    TC = P.dino_env()
    cdir = M4_DATA / f"cache{out_paths(a)}"
    if (cdir / "index.json").exists() or (cdir / "train_tokens.npy").exists():
        raise SystemExit(f"{cdir} has a cache: never overwritten")
    t0 = time.time()
    S, cfg = TC.load_cfg()
    base = TC.make_dataset(cfg, "ind_train")
    assert torch.allclose(base.action_mean, S["action_mean"]) and torch.allclose(base.action_std, S["action_std"]), "action statistics differ from the slim's"
    stats = (base.action_mean, base.action_std)
    lst, vl = training_list()
    oidx, old = old_index()
    if a.max_per_split:
        lst = subset(lst, a.max_per_split, old)
    assert torch.allclose(torch.tensor(oidx["action_mean"]), base.action_mean) and torch.allclose(torch.tensor(oidx["action_std"]), base.action_std), \
        "the LC6-patch cache has other action statistics"
    dsets, eps = {}, []
    for sp, n in lst:
        if sp not in dsets:
            dsets[sp] = TC.make_dataset(cfg, sp, stats)
        d = dsets[sp]
        eps.append((d, d.video_names.index(n)))
    n_obs = [int(d.n_obs[i]) for d, i in eps]
    offs = np.concatenate([[0], np.cumsum(n_obs)[:-1]]).astype(np.int64)
    total = int(sum(n_obs))
    acts = [d.actions[i].numpy().astype(np.float32) for d, i in eps]
    a_offs = np.concatenate([[0], np.cumsum([len(x) for x in acts])[:-1]]).astype(np.int64)
    cdir.mkdir(parents=True, exist_ok=True)
    np.save(cdir / "train_actions.npy", np.concatenate(acts))
    mm = np.lib.format.open_memmap(cdir / "train_tokens.npy", mode="w+", dtype=np.float16, shape=(total, P.N_PATCH, P.VIS))
    otok = np.load(OLD_CACHE / "train_tokens.npy", mmap_mode="r")
    oact = np.load(OLD_CACHE / "train_actions.npy", mmap_mode="r")
    source, act_equal = [], True
    for k, (sp, n) in enumerate(lst):
        e = old.get((sp, n))
        if e is None:
            source.append("encoded")
            continue
        assert e["n_obs"] == n_obs[k] and e["n_act"] == len(acts[k]), (sp, n)
        act_equal &= bool(np.array_equal(np.asarray(oact[e["a_offset"]: e["a_offset"] + e["n_act"]]), acts[k]))
        mm[offs[k]: offs[k] + n_obs[k]] = otok[e["offset"]: e["offset"] + e["n_obs"]]
        source.append("lc6_patch_cache")
    if not act_equal:
        raise SystemExit("the actions of a copied episode differ from the LC6-patch cache's")
    enc_k = [k for k, s in enumerate(source) if s == "encoded"]
    dev = torch.device(a.device)
    enc, resize = P.encoder_and_resize(cfg, dev)
    # Spawned workers that get only (split, name) and make their datasets themselves (LazyFrames), and a batch that takes over 15 min stops the run. The test
    # runs hung with workers when TMPDIR was a long path: torch passes tensors between processes over an AF_UNIX socket made in TMPDIR, and the bind failed
    # ("AF_UNIX path too long") inside a worker, so the main process waited forever. Keep TMPDIR short (unset is /tmp).
    kw = dict(multiprocessing_context="spawn", timeout=900) if a.workers > 0 else {}
    lazy = LazyFrames([lst[k] for k in enc_k], base.action_mean.tolist(), base.action_std.tolist())
    loader = torch.utils.data.DataLoader(lazy, batch_size=None, shuffle=False, num_workers=a.workers, **kw)
    t1 = time.time()
    with torch.no_grad():
        for j, vis in loader:
            k = enc_k[j]
            z = P.encode(enc, resize, vis, dev).numpy()
            assert len(z) == n_obs[k]
            mm[offs[k]: offs[k] + len(z)] = z
            if j % 500 == 0:
                print(f"  encoded {j}/{len(enc_k)} episodes {time.time() - t1:.0f}s", flush=True)
    mm.flush()
    del mm
    index = {"made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "device": P.FC.device_record(a.device),
             "sets": {"train": {"episodes": [{"split": sp, "size": TC.size_of(sp), "name": n, "offset": int(o), "n_obs": int(no), "a_offset": int(ao),
                                              "n_act": int(len(x)), "source": s}
                                             for (sp, n), o, no, ao, x, s in zip(lst, offs, n_obs, a_offs, acts, source)], "frames": total}},
             "action_mean": base.action_mean.tolist(), "action_std": base.action_std.tolist(), "train_list": list_record(lst), "V-list": vl,
             "max_per_split": a.max_per_split, "copied": {"from": str(OLD_CACHE), "index_sha256": P.sha256(OLD_CACHE / "index.json"), "device": oidx.get("device"),
                                                          "episodes": source.count("lc6_patch_cache"), "actions_bit_equal": act_equal},
             "encoded_episodes": len(enc_k), "token_path": "cmd_cache's: slim cfg dataset transform, Resize(cfg.img_size // 16 x patch), dinov2 encoder, .half(), 256 per batch",
             "code_sha256": P.sha256(__file__), "seconds": round(time.time() - t0, 1)}
    P.write_json(cdir / "index.json", index)
    (cdir / "CACHE_DONE").write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ\n", time.gmtime()))
    print(f"cache done {cdir}: {len(lst)} episodes ({len(enc_k)} encoded, {len(lst) - len(enc_k)} copied), {total} frames, V-list "
          f"{'passed' if vl['passed'] else 'FAILED'}, {time.time() - t0:.0f}s", flush=True)
    return 0 if (vl["passed"] or a.max_per_split) else 1


def cmd_vcache(a):
    import torch
    TC = P.dino_env()
    from predictor_long import Frames
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    cdir = Path(a.cache) if a.cache else cache_dir()
    dev = torch.device(a.device)
    S, cfg = TC.load_cfg()
    base = TC.make_dataset(cfg, "ind_train")
    stats_ = (base.action_mean, base.action_std)
    idx = json.load(open(cdir / "index.json"))
    eps = idx["sets"]["train"]["episodes"]
    tok = np.load(cdir / "train_tokens.npy", mmap_mode="r")
    by = {}
    for e in eps:
        by.setdefault((e["size"], e["source"]), []).append(e)
    sample = []
    for size in sorted({e["size"] for e in eps}):
        enc_l = by.get((size, "encoded"), [])
        cop_l = by.get((size, "lc6_patch_cache"), [])
        sample += ([enc_l[0], enc_l[len(enc_l) // 2]] if enc_l else []) + (cop_l[:1])
    seen, uniq = set(), []
    for e in sample:
        if (e["split"], e["name"]) not in seen:
            seen.add((e["split"], e["name"]))
            uniq.append(e)
    enc, resize = P.encoder_and_resize(cfg, dev)
    dsets, rows = {}, []
    for e in uniq:
        if e["split"] not in dsets:
            dsets[e["split"]] = TC.make_dataset(cfg, e["split"], stats_)
        d = dsets[e["split"]]
        _, vis = next(iter(torch.utils.data.DataLoader(Frames([(d, d.video_names.index(e["name"]))]), batch_size=None, shuffle=False, num_workers=0)))
        z = P.encode(enc, resize, vis, dev).numpy()
        c = np.asarray(tok[e["offset"]: e["offset"] + e["n_obs"]])
        rows.append({"split": e["split"], "name": e["name"], "source": e["source"], "frames": int(len(z)), "cells_differ": int((z != c).sum()),
                     "max_abs": float(np.abs(z.astype(np.float32) - c.astype(np.float32)).max())})
    _, old = old_index()
    otok = np.load(OLD_CACHE / "train_tokens.npy", mmap_mode="r")
    copied_differ, copied_n = 0, 0
    for e in eps:
        if e["source"] != "lc6_patch_cache":
            continue
        o = old[(e["split"], e["name"])]
        copied_differ += int((np.asarray(tok[e["offset"]: e["offset"] + e["n_obs"]]) != np.asarray(otok[o["offset"]: o["offset"] + o["n_obs"]])).sum())
        copied_n += 1
    rec = {"sample": rows, "frames": sum(r["frames"] for r in rows), "cells_differ": sum(r["cells_differ"] for r in rows),
           "max_abs": max(r["max_abs"] for r in rows), "bit_equal": all(r["cells_differ"] == 0 for r in rows),
           "bit_equal_encoded": all(r["cells_differ"] == 0 for r in rows if r["source"] == "encoded"),
           "bit_equal_copied_sample": all(r["cells_differ"] == 0 for r in rows if r["source"] != "encoded"),
           "same_card_kind_as_cache": P.FC.device_record(a.device).get("gpu") == idx.get("device", {}).get("gpu"),
           "copied_episodes": copied_n, "copied_cells_differ_from_lc6_patch_cache": copied_differ, "copied_bit_equal": copied_differ == 0,
           "device": P.FC.device_record(a.device), "cache_device": idx.get("device"), "old_cache_device": idx.get("copied", {}).get("device"),
           "cache": str(cdir), "cache_index_sha256": P.sha256(cdir / "index.json"), "code_sha256": P.sha256(__file__)}
    P.write_json(out, rec)
    print(f"wrote {out}: re-encoded sample bit equal {rec['bit_equal']} ({rec['cells_differ']} cells differ), copied bit equal {rec['copied_bit_equal']}", flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("actions")
    s.add_argument("--max_per_split", type=int, default=0)
    c = sub.add_parser("cache")
    c.add_argument("--workers", type=int, default=8)
    c.add_argument("--device", default="cuda")
    c.add_argument("--max_per_split", type=int, default=0)
    v = sub.add_parser("vcache")
    v.add_argument("--out", required=True)
    v.add_argument("--device", default="cuda")
    v.add_argument("--cache", default=None)
    a = ap.parse_args(argv)
    return {"actions": cmd_actions, "cache": cmd_cache, "vcache": cmd_vcache}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
