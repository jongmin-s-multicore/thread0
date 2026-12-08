"""Read-only, CPU-mapped TRAIN bank for the isolated native C4 adapter.

A row is one complete native frame, flattened in patch-major/channel-minor
order: q[d] is dimensionless, d=0..(patches*channels-1). Native normalization is
EXACTLY torch ``(raw.float() - token_mean.float()) / token_std.float()`` before
flattening; neither NumPy arithmetic nor patch pooling is substituted. Native
model time is one frameskip interval, not seconds. These latents do not recover
positions in m, velocities in m/s, forces in N, a world z-up frame, or an OpenCV
camera frame (x right, y down, z forward).

For present q only, direct Euclidean cdist selects K=24 TRAIN frames, with ties
resolved by ascending GLOBAL cache row. The pinned QuadraticChart._fit_at_point
then fits its centered train-only normal graph
    g_q(s) = q + (U + L + B*t_q)s + (1/2) B[s,s],
with rank 3 and ridge 1e-3, exactly as TrainingLatentGeometry.chart_at_point.
No future observations, actions, states, masks, tracks, or theta are accepted.

Only integer row indices are retained. Raw/normalized features are materialized
in bounded CPU chunks; only the final 24 neighbors move to q's device/dtype.
Opening performs one sequential, bounded-memory SHA256 pass over the payload.
The portable identity contains content hashes, never paths/inodes/timestamps.
Process-local stat guards reject subsequent replacement or mutation of the
payload, index, or statistics. The cache is never opened writable.

Import through lc6p_c4, which installs and authenticates c4_vendor first.
"""
from __future__ import annotations

import hashlib
import json
import operator
from pathlib import Path

import numpy as np
import torch

from scene_physics.research.covariant_geometry import QuadraticChart


_K, _RANK, _RIDGE = 24, 3, 1e-3
_CHUNK_BYTES = 16 * 1024 * 1024
_MAX_CHUNK_ROWS = 64
_IDENTITY_VERSION = "lc6p-c4-train-bank-v1"


def _sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _stat(path):
    s = path.stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _integer_hash(values):
    # Fixed-width little-endian global row/clip indices, not platform int bytes.
    array = np.asarray(values, dtype="<i8")
    return hashlib.sha256(memoryview(array)).hexdigest()


def _indices(values, count, label):
    result = set()
    for value in values:
        if isinstance(value, (bool, np.bool_)):
            raise ValueError(f"{label} must contain integer clip indices")
        i = operator.index(value)
        if not 0 <= i < count:
            raise ValueError(f"{label} clip index out of range: {i}")
        result.add(i)
    return tuple(sorted(result))


def _episode_id(episode):
    # Never infer identity from a number, basename, size, or episode-list index.
    return episode["split"], episode["name"]


def _select_rows(ds, cache_episodes, frame_count, train, validation, frameskip):
    if ds.eps != cache_episodes:
        raise ValueError("dataset episodes differ from the native cache index")
    if ds.T < 1 or frameskip < 1:
        raise ValueError("native clip length and frameskip must be positive")
    ordered_episodes = sorted(range(len(ds.eps)), key=lambda i: ds.eps[i]["offset"])
    end = 0
    for i in ordered_episodes:
        ep = ds.eps[i]
        offset, length = operator.index(ep["offset"]), operator.index(ep["n_obs"])
        if offset < end or length < 1 or offset + length > frame_count:
            raise ValueError("native episode cache row intervals overlap or exceed the payload")
        end = offset + length

    def clip(index):
        e, start = map(operator.index, ds.clips[index])
        if (not 0 <= e < len(ds.eps) or start < 0
                or start + frameskip * (ds.T - 1) >= ds.eps[e]["n_obs"]):
            raise ValueError("native clip lies outside its episode")
        return e, start

    val_ids = {_episode_id(ds.eps[clip(i)[0]]) for i in validation}
    candidate = {}
    for i in train:
        e, start = clip(i)
        candidate.setdefault(e, set()).update(range(start, start + frameskip * ds.T, frameskip))
    excluded = {e for e in candidate if _episode_id(ds.eps[e]) in val_ids}
    eligible = set(candidate) - excluded
    row_count = sum(len(candidate[e]) for e in eligible)
    if row_count < _K:
        raise ValueError(f"C4 requires at least {_K} eligible TRAIN rows; found {row_count}")
    rows = np.fromiter(
        (ds.eps[e]["offset"] + t for e in ordered_episodes if e in eligible
         for t in sorted(candidate[e])),
        dtype="<i8", count=row_count,
    )
    rows.flags.writeable = False
    selection = {
        "sha256": _integer_hash(rows),
        "count": row_count,
        "episode_count": len({_episode_id(ds.eps[e]) for e in eligible}),
        "train_clip_count": len(train),
        "train_clip_indices_sha256": _integer_hash(train),
        "all_val_clip_count": len(validation),
        "all_val_clip_indices_sha256": _integer_hash(validation),
    }
    exclusions = {
        "validation_episode_count": len(val_ids),
        "excluded_training_episode_entries": len(excluded),
        "excluded_training_episode_count": len({_episode_id(ds.eps[e]) for e in excluded}),
        "excluded_training_clip_count": sum(clip(i)[0] in excluded for i in train),
        "excluded_training_row_count": sum(len(candidate[e]) for e in excluded),
    }
    return rows, {_episode_id(ds.eps[e]) for e in eligible}, selection, exclusions


def _reject_eval_overlap(native, training_ids):
    """Audit optional eval names, without making them inputs to bank identity.

    Native evaltok index.json stores {sets: {key: {names: [...]}}}. Physical
    split names are the SECOND element of lc_common.SETS[key], not the key:
    nine/s -> s_test; ln1/s and bn1/a026 -> s_test_n1;
    pr350/s and pr420/s -> s_pair_n1. Resolve the split with the actual native
    map and compare exact (split, name) identities, not logical eval-set keys.
    Names are not stripped, renumbered, or matched by basename.
    """
    path = Path(native.P.EVTOK) / "index.json"
    if not path.exists():
        return
    before = _stat(path)
    with path.open("r") as stream:
        index = json.load(stream)
    evaluation_ids = set()
    for key, record in index["sets"].items():
        split = native.P.L.SETS[key][1]
        evaluation_ids.update((split, name) for name in record["names"])
    if before != _stat(path):
        raise RuntimeError("evaluation names changed during the overlap audit")
    overlap = training_ids & evaluation_ids
    if overlap:
        raise ValueError(f"C4 TRAIN bank overlaps evaluation episode identities: {sorted(overlap)!r}")


class _NativeCacheBank:
    def __init__(self, native, ds, train_indices, all_val_indices):
        cache = Path(native.P.CACHE)
        paths = (cache / "index.json", Path(native.P.STATS), cache / "train_tokens.npy")
        self._guards = {path: _stat(path) for path in paths}
        index_path, stats_path, payload_path = paths
        with index_path.open("r") as stream:
            index = json.load(stream)
        self._tokens = np.load(payload_path, mmap_mode="r", allow_pickle=False)
        if (self._tokens.ndim != 3 or self._tokens.dtype != np.dtype("float16")
                or self._tokens.flags.writeable):
            raise ValueError("native tokens must be a read-only float16 [frames,patches,channels] mmap")
        self._dimension = int(np.prod(self._tokens.shape[1:]))
        if self._dimension < _RANK:
            raise ValueError("native complete-frame dimension is smaller than chart rank")
        with np.load(stats_path, allow_pickle=False) as stats:
            self._mu = torch.as_tensor(stats["token_mean"], dtype=torch.float32)
            self._sd = torch.as_tensor(stats["token_std"], dtype=torch.float32)
        if (self._mu.shape != (self._tokens.shape[-1],)
                or self._sd.shape != self._mu.shape
                or not bool(torch.isfinite(self._mu).all() and torch.isfinite(self._sd).all())
                or not bool((self._sd > 0).all())):
            raise ValueError("native per-channel token statistics must be finite with positive std")
        train = _indices(train_indices, len(ds.clips), "train_indices")
        validation = _indices(all_val_indices, len(ds.clips), "all_val_indices")
        self._rows, training_ids, selection, exclusions = _select_rows(
            ds, index["sets"]["train"]["episodes"], self._tokens.shape[0],
            train, validation, operator.index(native.FS),
        )
        _reject_eval_overlap(native, training_ids)
        # Account conservatively for a gathered fp16 row, three fp32 arithmetic
        # buffers, and an optional fp64 distance buffer. The final K-row gather
        # and O(D*r^2) pinned chart fit are additional, never bank-sized.
        row_bytes = self._dimension * (self._tokens.dtype.itemsize + 3 * 4 + 8)
        self._chunk_rows = min(_MAX_CHUNK_ROWS, _CHUNK_BYTES // row_bytes)
        if self._chunk_rows < 1:
            raise ValueError("one complete native frame exceeds the CPU chunk budget")
        identity = {
            "identity_version": _IDENTITY_VERSION,
            "cache_index_sha256": _sha256(index_path),
            "stats_sha256": _sha256(stats_path),
            "cache_payload": {
                "sha256": _sha256(payload_path),
                "size_bytes": self._guards[payload_path][2],
                "shape": list(self._tokens.shape),
                "dtype": self._tokens.dtype.str,
            },
            "row_selection": selection,
            "exclusions": exclusions,
            "configuration": {
                "neighbor_count": _K, "rank": _RANK, "ridge": _RIDGE,
                "frameskip": operator.index(native.FS), "clip": operator.index(ds.T),
                "normalization": "torch:(raw.float()-token_mean.float())/token_std.float()",
                "distance": "cpu:cdist:donot_use_mm_for_euclid_dist",
                "tie_order": "ascending_global_cache_row",
                "chart": "QuadraticChart._fit_at_point",
            },
        }
        self._assert_unchanged()
        identity["sha256"] = hashlib.sha256(_canonical(identity).encode("utf-8")).hexdigest()
        self._identity_json = _canonical(identity)

    def _assert_unchanged(self):
        for path, original in self._guards.items():
            if _stat(path) != original:
                raise RuntimeError(f"C4 cache changed after opening: {path.name}")

    @property
    def identity(self):
        """Return a JSON-serializable copy, independent of optional eval names."""
        self._assert_unchanged()
        return json.loads(self._identity_json)

    def _normalized(self, rows):
        # Fancy indexing gathers only the requested rows into writable RAM; do
        # not expose the read-only mmap through torch or cast the entire mmap.
        raw = torch.from_numpy(np.ascontiguousarray(self._tokens[rows]))
        return ((raw.float() - self._mu) / self._sd).reshape(len(rows), self._dimension)

    def _distances(self, q_cpu, rows):
        states = self._normalized(rows).to(dtype=q_cpu.dtype)
        return torch.cdist(q_cpu[None], states,
                           compute_mode="donot_use_mm_for_euclid_dist")[0]

    def _nearest_rows(self, q_cpu):
        best_distances = q_cpu.new_empty((0,))
        best_rows = np.empty((0,), dtype="<i8")
        for start in range(0, len(self._rows), self._chunk_rows):
            rows = self._rows[start:start + self._chunk_rows]
            distances = self._distances(q_cpu, rows)
            if not bool(torch.isfinite(distances).all()):
                raise ValueError("C4 selected TRAIN rows have nonfinite direct distances")
            candidates = torch.cat((best_distances, distances))
            candidate_rows = np.concatenate((best_rows, rows))
            keep = torch.argsort(candidates, stable=True)[:_K]
            # Earlier chunks have smaller global rows. Previous winners retain
            # ascending row order within ties; a stable merge therefore gives
            # exactly the same top K as one stable sort of the full TRAIN bank.
            best_distances = candidates[keep]
            best_rows = candidate_rows[keep.numpy()]
        return best_rows

    @torch.no_grad()
    def chart_at_point(self, q):
        """Fit at exact present q [D]; do not snap q or append it to TRAIN data."""
        if (not isinstance(q, torch.Tensor) or q.shape != (self._dimension,)
                or q.dtype not in (torch.float32, torch.float64)
                or not bool(torch.isfinite(q).all())):
            raise ValueError("q must be a finite float32/float64 complete native frame [D]")
        self._assert_unchanged()
        rows = self._nearest_rows(q.detach().to(device="cpu"))
        neighbors = self._normalized(rows).to(device=q.device, dtype=q.dtype)
        result = QuadraticChart._fit_at_point(q, neighbors, _RANK, _RIDGE)
        self._assert_unchanged()
        return result


def open_bank(native, ds, train_indices, all_val_indices):
    """Open one immutable training-only bank; never fetch dataset items.

    native is lc6p_train (P.CACHE/STATS/EVTOK/L.SETS, FS); ds is its Clips.
    train_indices MUST be the actual optimizer-selected subset, AFTER diagnostic
    --max_clips filtering. all_val_indices MUST be the full native validation
    split BEFORE any --max_clips or val_batches filtering. Every episode identity
    touched by that full split is excluded in its entirety, including duplicate
    cache entries. Eligible rows are only the union of start+FS*t, t=0..T-1,
    from selected training clips, not every raw frame of their episodes.

    Optional evaluation names only reject overlap; they neither supply fitting
    rows nor enter identity. Fewer than 24 eligible rows, invalid statistics,
    nonfinite selected rows, or rank-deficient neighborhoods fail explicitly.
    There is no unfiltered-bank, smaller-K, pooled-frame, or identity-chart fallback.
    """
    return _NativeCacheBank(native, ds, train_indices, all_val_indices)
