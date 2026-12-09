"""PushT planning: V-ptc on a host without the token cache (design 18.4 (2); Engineer pusht 12, Lab 2026-12-07; Coder). dino_wm env.

The passed pp_check_eval.py (SHA256SUMS_pp_eval) reads its 8 training clips from the token cache (68 GB) and the pusht_noise dataset through
pp_train.Items("ptc", "train", max_traj=200). This file splits that read from the check:
  extract  (this machine, CPU) the same Items, the same pick (default_rng(0).choice(len, clips, replace=False)); writes one npz with, per picked clip, the item's
           tok (float16), prop and action (NaN kept) as Items returns them, the item ids (trajectory, start), the pick and len(Items), and a json beside it with the
           sha256 of the cache index, the npz and this file.
  vptc     (any host) pp_check_eval.cmd_vptc unchanged, with pp_train.Items replaced by a stand-in that has the same length and returns the stored clips for the
           picked indices (any other index raises). The computation, the tolerance (1e-4) and the json written are pp_check_eval's.
The test (tests/test_pp_eval_v3.py) runs pp_check_eval.py on the cache and this file on the npz on this machine and compares the two json files (bit equal rows).
usage:
  CUDA_VISIBLE_DEVICES= python results/pusht_planning_ptc/pp_vptc_npz.py extract --out runs/pusht_planning_ptc/checks/vptc_clips.npz [--clips 8]
  python results/pusht_planning_ptc/pp_vptc_npz.py vptc --clips_npz runs/pusht_planning_ptc_3060/vptc_clips/vptc_clips.npz --out .../v_ptc.json
         [--run train_runs/pusht_planning_ptc/PTC_s0] [--device cuda] [--clips 8] [--init]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pp_common as P  # noqa: E402

KEYS = ("tok", "prop", "action")


def cmd_extract(a):
    import pp_train as T
    out = Path(a.out)
    if out.exists() or out.with_suffix(".json").exists():
        raise SystemExit(f"{out} exists: never overwritten")
    ds = T.Items("ptc", "train", max_traj=200)
    pick = np.random.default_rng(0).choice(len(ds), a.clips, replace=False)
    items = [ds[int(k)] for k in pick]
    arrs = {k: np.stack([it[k].numpy() for it in items]) for k in KEYS}
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp.npz")
    np.savez(tmp, pick=pick, n_items=np.int64(len(ds)), item_ids=np.array([ds.items[int(k)] for k in pick], dtype=np.int64), **arrs)
    tmp.replace(out)
    P.write_json(out.with_suffix(".json"), {"what": "the V-ptc clips of pp_check_eval.py (pp_train.Items ptc train max_traj 200, default_rng(0) pick)",
                                            "clips": int(a.clips), "n_items": len(ds), "dtypes": {k: str(v.dtype) for k, v in arrs.items()},
                                            "cache_index_sha256": P.sha256(P.CACHE / "index.json") if (P.CACHE / "index.json").exists() else None,
                                            "npz_sha256": P.sha256(out), "code_sha256": {f: P.sha256(HERE / f) for f in ("pp_vptc_npz.py", "pp_train.py", "pp_common.py")}})
    print(f"wrote {out}", flush=True)
    return 0


class StoredItems:
    """stands in for pp_train.Items("ptc", "train", max_traj=200): same length, the stored clips at the picked indices"""

    def __init__(self, path):
        import torch
        z = np.load(path, allow_pickle=False)
        self.n = int(z["n_items"])
        self.pick = [int(k) for k in z["pick"]]
        self.clips = {k: {key: torch.from_numpy(np.array(z[key][j])) for key in KEYS} for j, k in enumerate(self.pick)}
        self.items = {k: tuple(int(x) for x in z["item_ids"][j]) for j, k in enumerate(self.pick)}

    def __call__(self, row, split, max_traj=0):
        if (row, split, max_traj) != ("ptc", "train", 200):
            raise SystemExit(f"the stored clips are Items('ptc', 'train', 200), not {(row, split, max_traj)}")
        return self

    def __len__(self):
        return self.n

    def __getitem__(self, k):
        if int(k) not in self.clips:
            raise KeyError(f"clip {k} is not stored (stored: {self.pick})")
        return dict(self.clips[int(k)])


def cmd_vptc(a):
    import pp_train as T
    import pp_check_eval as CE
    st = StoredItems(a.clips_npz)
    if len(st.pick) != a.clips:
        raise SystemExit(f"the npz holds {len(st.pick)} clips, --clips is {a.clips}")
    T.Items = st
    return CE.cmd_vptc(a)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--out", required=True)
    e.add_argument("--clips", type=int, default=8)
    v = sub.add_parser("vptc")
    v.add_argument("--clips_npz", required=True)
    v.add_argument("--out", required=True)
    v.add_argument("--run", default=str(P.TRAIN / "PTC_s0"))
    v.add_argument("--device", default="cuda")
    v.add_argument("--clips", type=int, default=8)
    v.add_argument("--init", action="store_true", help="tests: seed-0 initial weights instead of a run")
    a = ap.parse_args(argv)
    return cmd_extract(a) if a.cmd == "extract" else cmd_vptc(a)


if __name__ == "__main__":
    sys.exit(main())
