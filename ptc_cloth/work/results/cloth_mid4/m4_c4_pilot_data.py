"""Read a deterministic small native mid4 cohort, or external frozen pilot tensors."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch


_TOKEN_SHAPE = (13, 196 * 384)
_ACTION_SHAPE = (13, 30)


def _sha(path):
    with Path(path).open("rb") as stream:
        digest = sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def bootstrap(work_root, token_bundle):
    """Select native code before importing its shared path globals."""
    root = Path(work_root).resolve(strict=True)
    os.environ.update(LP_ROOT=str(root), LH_ROOT=str(root), DINO_WORK=str(root), DINO_WM_SDPA="0")
    for name in ("cloth_mid4", "lc6_patch"):
        sys.path.insert(0, str(root / "results" / name))
    if token_bundle is None:
        import m4_train
        return m4_train.swap()[1]
    import lc6p_train
    return lc6p_train


def _read_bundle(path):
    with np.load(path, allow_pickle=False) as archive:
        ids, splits, q, actions = (archive[k] for k in ("ids", "splits", "q", "actions"))
    if (ids.ndim != 1 or ids.shape != splits.shape or ids.dtype.kind != "U" or splits.dtype.kind != "U"
            or q.shape != (len(ids), *_TOKEN_SHAPE) or actions.shape != (len(ids), *_ACTION_SHAPE)
            or q.dtype != np.float32 or actions.dtype != np.float32):
        raise ValueError("expected Unicode ids/splits and normalized float32 q/actions in native frame layout")
    rows = [(name, split, torch.from_numpy(frames), torch.from_numpy(commands))
            for name, split, frames, commands in zip(ids.tolist(), splits.tolist(), q, actions, strict=True)]
    return rows, {"kind": "external_frozen_token_bundle", "bundle_sha256": _sha(path)}


def _native_rows(cohort):
    import h5py
    import lc6p_eval as ev
    import lc6p_train as native

    p = native.P
    ds = native.Clips(_TOKEN_SHAPE[0])
    standardize = native.Standardize("PT", "cpu")
    cpu = torch.device("cpu")
    rows = []
    training_ids = {(episode["split"], episode["name"]) for episode in ds.eps}
    per_train, per_val = cohort["train_per_size"], cohort["validation_per_size"]
    selected = dict.fromkeys(cohort["train_splits"], 0)
    for clip, (index, start) in enumerate(ds.clips):
        if start != 0:
            continue
        episode = ds.eps[index]
        source = episode["split"]
        if source not in selected or selected[source] >= per_train + per_val:
            continue
        group = "train" if selected[source] < per_train else "validation"
        q, action = native.prepare({key: value[None] for key, value in ds[clip].items()}, cpu, standardize)
        rows.append((f"{source}/{episode['name']}", group, q[0].flatten(1), action[0]))
        selected[source] += 1
    if any(count != per_train + per_val for count in selected.values()):
        raise ValueError(f"not enough disjoint native clips for the configured cohort: {selected}")

    index_path = p.EVTOK / "index.json"
    token_index = json.loads(index_path.read_text())["sets"]
    mean, sd = (torch.tensor(ds.act_rec[name], dtype=torch.float32) for name in ("mean", "std"))
    with np.load(p.COUNTS, allow_pickle=False) as counts, h5py.File(p.EVAL_H5, "r") as eval_h5:
        for key in cohort["eval_sets"]:
            names = counts[f"names/{key}"].tolist()
            group = eval_h5[key]
            h5_names = [x.decode() if isinstance(x, bytes) else str(x) for x in group["names"][:]]
            if token_index[key]["names"] != names or h5_names[:len(names)] != names:
                raise ValueError(f"{key}: native eval counts, HDF5 and token index order disagree")
            n = cohort["eval_per_set"]
            if len(names) < n:
                raise ValueError(f"{key}: too few evaluation episodes")
            source = p.L.SETS[key][1]
            if training_ids.intersection((source, name) for name in names[:n]):
                raise ValueError(f"{key}: evaluated episode also occurs in the training cache")
            tokens = np.load(p.EVTOK / token_index[key]["file"], mmap_mode="r", allow_pickle=False)
            if tokens.dtype != np.float16 or tokens.shape[1:] != (p.T_RAW, p.N_PATCH, p.VIS):
                raise ValueError(f"{key}: expected unnormalized native float16 raw-frame patch tokens")
            q = standardize(torch.from_numpy(np.ascontiguousarray(tokens[:n, p.L.RAW5]))).flatten(2)
            raw = group["action"][:n * p.T_RAW].reshape(n, p.T_RAW, -1)
            action = ev.fs_actions(raw, mean, sd)
            rows.extend((f"{source}/{name}", key, q[i], action[i]) for i, name in enumerate(names[:n]))
    identity = {"kind": "native_mid4_cache_subset", "cache_index_sha256": _sha(p.CACHE / "index.json"),
                "stats_sha256": _sha(p.STATS), "train_actions_sha256": ds.act_rec["file_sha256"],
                "train_mapping_sha256": _sha(p.TRAIN_JSON), "eval_token_index_sha256": _sha(index_path),
                "eval_counts_sha256": _sha(p.COUNTS)}
    return rows, identity


def load(config, work_root, token_bundle):
    """Return (train, validation, test, identity), retaining incoming row order."""
    rows, identity = _native_rows(config["cohort"]) if token_bundle is None else _read_bundle(token_bundle)
    train, validation, test = [], [], []
    by_split = {"train": train, "validation": validation}
    seen = set()
    digest = sha256()
    for name, split, q, action in rows:
        if (not name or not split or name in seen or q.shape != _TOKEN_SHAPE or action.shape != _ACTION_SHAPE
                or not torch.isfinite(q).all() or not torch.isfinite(action).all()):
            raise ValueError(f"duplicate episode identity or invalid native tensors: {name!r}")
        seen.add(name)
        digest.update(json.dumps([name, split], ensure_ascii=True, separators=(",", ":")).encode("ascii"))
        for tensor in (q, action):
            digest.update(memoryview(tensor.contiguous().numpy()).cast("B"))
        by_split.get(split, test).append((name, split, q, action))
    cohort = config["cohort"]
    if (len(train) != len(cohort["train_splits"]) * cohort["train_per_size"]
            or len(validation) != len(cohort["train_splits"]) * cohort["validation_per_size"] or not test):
        raise ValueError("input is not the configured small disjoint train/validation/held-out cohort")
    identity["ordered_episode_tensors_sha256"] = digest.hexdigest()
    return train, validation, test, identity
