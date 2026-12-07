"""cloth mid2 (cloth mid4 follow-up Part 3, design results/lab/design/20261207_cloth_mid4_followup/design.md section 17.1, 1c9ccd2f; Lab 2026-12-07; Coder):
the training inputs of C-mid2 chosen from the mid4 ones. numpy (+ h5py, torch for the mean token); CPU. Nothing is encoded and the token cache is not copied.

mid2 list: the episodes of the mid4 list (data_ssd/cloth_mid4/cache/index.json, af8deff4) whose split is a080_train or a125_train, in the mid4 order (950 + 950).
Commands (each writes into M2_DATA = data_ssd/cloth_mid2 and never overwrites):
  list     mid2_list.json: the episodes (split, name) and V-list-2's list part: 950 per size, the same names as the mid4 split file's a080 / a125 lists
           (runs/lab/cloth_mid4_seeds03/train/out/train_cloth_sim_h1f5_mid4_split.json, the file m4_prep read), every number mod 40 in 0..18, no repeat.
  actions  mid2_actions.h5 / .json: the rows of data_ssd/cloth_mid4/mid4_actions.h5 of those episodes in that order, the layout of m4_prep's (action, ep_idx, step_idx,
           ep_len, ep_offset); the json as m4_prep's with the mean / std (population) of the mid2 rows. lc6p_train.action_table z-scores these rows at training
           time, so the action normalization comes from the mid2 rows (17.1).
  cache    cache/: index.json = the mid4 index with sets.train.episodes kept for the mid2 episodes only (their offset, a_offset, n_obs, n_act unchanged) and
           sets.train.frames, train_list, V-list replaced; train_tokens.npy and train_actions.npy are symbolic links to the mid4 cache's files (17.1: "cache 를
           옮기거나 다시 내지 않는다"); CACHE_DONE. lc6p_train.Clips reads only the listed episodes' rows by their offsets.
  stats    token_stats.npz (+ .json): lc6p_stats.stats's arithmetic (float64 sums of the float16 values per chunk of 2,048 frames, population std; the mean token
           the same way) on the rows of the listed episodes in index order, so the result is the one lc6p_stats.stats gives on a cache holding only those rows.
  vlist    v_list2.json: V-list-2 (17.1): the list part again, and 64 frames drawn with default_rng(0) from the mid2 episodes read through the mid2 index against
           the same episode and frame read through the mid4 index from the mid4 cache file (bit equal); the cache files are the mid4 cache's (links resolved).
  all      list, actions, cache, stats, vlist in order (each skipped when its output exists).
usage (any cwd): python results/cloth_mid2/m2_prep.py all
Test hooks: M2_DATA, M2_MID4_DATA, M2_MID4_SPLIT (environment).
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("LP_ROOT") or os.environ.get("DINO_WORK") or HERE.parents[1])
M2 = Path(os.environ.get("M2_DATA") or ROOT / "data_ssd" / "cloth_mid2")
M4 = Path(os.environ.get("M2_MID4_DATA") or ROOT / "data_ssd" / "cloth_mid4")
SPLIT4 = Path(os.environ.get("M2_MID4_SPLIT") or ROOT / "runs/lab/cloth_mid4_seeds03/train/out/train_cloth_sim_h1f5_mid4_split.json")
SPLITS = ("a080_train", "a125_train")
PER_SIZE, MOD, REM = 950, 40, set(range(19))
CHUNK, VIS, NP = 2048, 384, 196


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=str))
    os.replace(tmp, path)


def fresh(p):
    if Path(p).exists() or Path(p).is_symlink():
        raise SystemExit(f"{p} exists: never overwritten")


def number(name):
    return int(re.search(r"(\d+)\.mp4$", name).group(1))


def mid4_index():
    return json.load(open(M4 / "cache" / "index.json"))


def mid2_episodes(idx4):
    return [e for e in idx4["sets"]["train"]["episodes"] if e["split"] in SPLITS]


def list_check(eps):
    s4 = json.load(open(SPLIT4))
    per = {sp: [e["name"] for e in eps if e["split"] == sp] for sp in SPLITS}
    want = {sp: list(s4["splits"][sp]["train"]) for sp in SPLITS}
    names = [(e["split"], e["name"]) for e in eps]
    return {"per_size": {sp: len(v) for sp, v in per.items()}, "equal_mid4_split_file": per == want, "split_file": str(SPLIT4), "split_file_sha256": sha256(SPLIT4),
            "no_repeat": len(set(names)) == len(names), "numbers_mod40_in_0_18": all(number(n) % MOD in REM for _, n in names),
            "order": "the mid4 list's order (a080 then a125)",
            "passed": all(len(v) == PER_SIZE for v in per.values()) and per == want and len(set(names)) == len(names)
            and all(number(n) % MOD in REM for _, n in names)}


def cmd_list(a):
    out = M2 / "mid2_list.json"
    fresh(out)
    idx4 = mid4_index()
    eps = mid2_episodes(idx4)
    rec = {"episodes": [{"split": e["split"], "name": e["name"]} for e in eps], "V-list-2 (list)": list_check(eps), "mid4_index_sha256": sha256(M4 / "cache" / "index.json"),
           "design": "17.1", "code_sha256": sha256(__file__), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    write_json(out, rec)
    print(f"mid2 list: {len(eps)} episodes, V-list-2 list part passed {rec['V-list-2 (list)']['passed']}", flush=True)
    return 0 if rec["V-list-2 (list)"]["passed"] else 3


def cmd_actions(a):
    import h5py
    out = M2 / "mid2_actions.h5"
    fresh(out)
    lst = [(e["split"], e["name"]) for e in json.load(open(M2 / "mid2_list.json"))["episodes"]]
    j4 = json.load(open(M4 / "mid4_actions.json"))
    pos = {(e["split"], e["name"]): i for i, e in enumerate(j4["episodes"])}
    with h5py.File(M4 / "mid4_actions.h5", "r") as f:
        act4, off4, len4 = f["action"][:], f["ep_offset"][:], f["ep_len"][:]
    parts, lens = [], []
    for k in lst:
        i = pos[k]
        parts.append(act4[off4[i]: off4[i] + len4[i]])
        lens.append(int(len4[i]))
    act = np.concatenate(parts)
    E = len(lst)
    lens = np.asarray(lens, np.int32)
    offs = np.concatenate([[0], np.cumsum(lens)[:-1]]).astype(np.int64)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(out) + ".tmp"
    with h5py.File(tmp, "w") as h:
        for k, v in (("action", act), ("ep_idx", np.repeat(np.arange(E, dtype=np.int32), lens)),
                     ("step_idx", np.concatenate([np.arange(n, dtype=np.int64) for n in lens])), ("ep_len", lens), ("ep_offset", offs)):
            h.create_dataset(k, data=v)
    os.replace(tmp, out)
    ok = act[~np.isnan(act).any(1)]
    side = {"episodes": [{"split": s, "name": n} for s, n in lst], "action_dims": j4["action_dims"], "action_mean": ok.mean(0).tolist(), "action_std": ok.std(0).tolist(),
            "V-list": json.load(open(M2 / "mid2_list.json"))["V-list-2 (list)"], "h5_sha256": sha256(out), "source": str(M4 / "mid4_actions.h5"),
            "source_sha256": sha256(M4 / "mid4_actions.h5"), "layout": "m4_prep.py actions (results/lehami_cloth/lc_convert.py without pixels)",
            "code_sha256": sha256(__file__), "made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    write_json(M2 / "mid2_actions.json", side)
    print(f"wrote {out}: {E} episodes", flush=True)
    return 0


def cmd_cache(a):
    c = M2 / "cache"
    fresh(c / "index.json")
    idx4 = mid4_index()
    eps = mid2_episodes(idx4)
    lst = [(e["split"], e["name"]) for e in json.load(open(M2 / "mid2_list.json"))["episodes"]]
    assert [(e["split"], e["name"]) for e in eps] == lst, "the mid2 list differs from the mid4 index's episodes"
    idx = {k: v for k, v in idx4.items()}
    idx["sets"] = {"train": {"episodes": eps, "frames": int(sum(e["n_obs"] for e in eps))}}
    idx["train_list"] = {"file": str(M2 / "mid2_list.json"), "sha256": sha256(M2 / "mid2_list.json"), "episodes": len(eps), "splits": list(SPLITS)}
    idx["V-list"] = json.load(open(M2 / "mid2_list.json"))["V-list-2 (list)"]
    idx["chosen_from"] = {"mid4_index": str(M4 / "cache" / "index.json"), "mid4_index_sha256": sha256(M4 / "cache" / "index.json"),
                          "rule": "17.1: the mid4 index's episodes of a080_train and a125_train, offsets unchanged; token and action files are links"}
    idx["code_sha256_mid2"] = sha256(__file__)
    c.mkdir(parents=True, exist_ok=True)
    for f in ("train_tokens.npy", "train_actions.npy"):
        fresh(c / f)
        os.symlink((M4 / "cache" / f).resolve(), c / f)
    write_json(c / "index.json", idx)
    (c / "CACHE_DONE").write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + "\n")
    print(f"wrote {c}: {len(eps)} episodes, {idx['sets']['train']['frames']} frames (links to the mid4 cache)", flush=True)
    return 0


def row_list(idx):
    return np.concatenate([np.arange(e["offset"], e["offset"] + e["n_obs"], dtype=np.int64) for e in idx["sets"]["train"]["episodes"]])


def stats_of(tok, rows, chunk=CHUNK):
    """lc6p_stats.stats's sums over tok[rows] taken in chunks of `chunk` rows of the row list"""
    import torch
    s1, s2, m1, m2 = np.zeros(VIS), np.zeros(VIS), np.zeros(VIS), np.zeros(VIS)
    n = len(rows)
    for s in range(0, n, chunk):
        r = rows[s:s + chunk]
        blk = np.asarray(tok[r[0]: r[-1] + 1]) if (np.diff(r) == 1).all() else np.asarray(tok[r])
        x = np.asarray(blk, np.float64).reshape(-1, VIS)
        s1 += x.sum(0)
        s2 += (x * x).sum(0)
        m = torch.from_numpy(np.array(blk)).float().mean(-2).numpy().astype(np.float64)    # lc6p_common.mean_token, then float64
        m1 += m.sum(0)
        m2 += (m * m).sum(0)
    tr = n * NP
    mu, mmu = s1 / tr, m1 / n
    sd, msd = np.sqrt(np.maximum(s2 / tr - mu * mu, 0.0)), np.sqrt(np.maximum(m2 / n - mmu * mmu, 0.0))
    return mu, sd, mmu, msd, n


def cmd_stats(a):
    out = M2 / "token_stats.npz"
    fresh(out)
    t0 = time.time()
    idx = json.load(open(M2 / "cache" / "index.json"))
    tok = np.load(M2 / "cache" / "train_tokens.npy", mmap_mode="r")
    rows = row_list(idx)
    mu, sd, mmu, msd, n = stats_of(tok, rows, a.chunk)
    np.savez(str(out) + ".tmp.npz", token_mean=mu, token_std=sd, mean_mean=mmu, mean_std=msd, frames=np.array(n))
    os.replace(str(out) + ".tmp.npz", out)
    write_json(str(out) + ".json", {"file": str(out), "sha256": sha256(out), "frames": int(n), "token_rows": int(n * NP),
                                    "accumulation": "lc6p_stats.stats's: float64 sums of float16 values per chunk of the row list, population std",
                                    "rows": "the mid2 index's episodes in index order", "chunk": a.chunk, "cache_index_sha256": sha256(M2 / "cache" / "index.json"),
                                    "seconds": round(time.time() - t0, 1), "code_sha256": sha256(__file__)})
    print(f"wrote {out} ({n} frames)", flush=True)
    return 0


def cmd_vlist(a):
    out = M2 / "v_list2.json"
    fresh(out)
    idx2, idx4 = json.load(open(M2 / "cache" / "index.json")), mid4_index()
    eps2 = idx2["sets"]["train"]["episodes"]
    at4 = {(e["split"], e["name"]): e for e in idx4["sets"]["train"]["episodes"]}
    t2 = np.load(M2 / "cache" / "train_tokens.npy", mmap_mode="r")
    t4 = np.load(M4 / "cache" / "train_tokens.npy", mmap_mode="r")
    rng = np.random.default_rng(0)
    pick = [(int(e), int(rng.integers(eps2[int(e)]["n_obs"]))) for e in rng.integers(len(eps2), size=a.frames)]
    diff = 0
    for e, f in pick:
        ep = eps2[e]
        e4 = at4[(ep["split"], ep["name"])]
        diff += int((np.asarray(t2[ep["offset"] + f]) != np.asarray(t4[e4["offset"] + f])).sum())
    lst = list_check([{"split": e["split"], "name": e["name"]} for e in eps2])
    links = {f: str((M2 / "cache" / f).resolve()) == str((M4 / "cache" / f).resolve()) for f in ("train_tokens.npy", "train_actions.npy")}
    rec = {"check": "V-list-2 (design 17.1)", "list": lst, "frames_checked": len(pick), "cells_differ": diff, "files_are_the_mid4_cache": links,
           "passed": bool(lst["passed"] and diff == 0 and all(links.values())), "code_sha256": sha256(__file__)}
    write_json(out, rec)
    print(f"V-list-2: passed {rec['passed']}", flush=True)
    return 0 if rec["passed"] else 3


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    ap.add_argument("cmd", choices=("list", "actions", "cache", "stats", "vlist", "all"))
    ap.add_argument("--chunk", type=int, default=CHUNK)
    ap.add_argument("--frames", type=int, default=64)
    a = ap.parse_args(argv)
    steps = {"list": (cmd_list, M2 / "mid2_list.json"), "actions": (cmd_actions, M2 / "mid2_actions.h5"), "cache": (cmd_cache, M2 / "cache" / "index.json"),
             "stats": (cmd_stats, M2 / "token_stats.npz"), "vlist": (cmd_vlist, M2 / "v_list2.json")}
    if a.cmd != "all":
        return steps[a.cmd][0](a)
    for name, (fn, done) in steps.items():
        if done.exists():
            continue
        rc = fn(a)
        if rc:
            return rc
    for name, f in (("list", M2 / "mid2_list.json"), ("vlist", M2 / "v_list2.json")):
        key = "V-list-2 (list)" if name == "list" else None
        r = json.load(open(f))
        if not (r[key]["passed"] if key else r["passed"]):
            print(f"{f}: not passed", file=sys.stderr)
            return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
