"""Colab second seeds, V-env (runs on this machine): LC6-patch PT-C seed 1 e30 evaluated on the VM (its tokens, decoders, evaluation code) against the stored file
(design addenda 26.1 / 13.1: the nine sizes' e and E1 within 0.01, the 0.10x u_edge within 0.02; Coder 2026-12-03). CPU, dino_wm env.

Both files are read with lc6p_report's functions, unchanged: dec_parts (with this machine's LC6-patch Stage 0 vread.npz and counts.npz for both), then per file
  e and E1 of the nine in-range sizes: lc_analyze.in_range_gate(parts, label)["values"][size] (e = |g_roll|, E1), and
  u_edge at 0.10x: lc_analyze.small_side({(1, 30): (parts, label)})["a010"]["u_edge"]["labels"]["s1_e30"]["value"] (the run-checkpoint's value).
Pass: every |e_VM - e_stored| <= 0.01 and |E1_VM - E1_stored| <= 0.01 over the nine sizes, and |u_edge_VM - u_edge_stored| <= 0.02.
Output <out> (.json, never overwritten; the Engineer reads the values there). Printed: the path and "V-env passed" or "V-env FAILED" only (Hardware must not see
values).
usage: CUDA_VISIBLE_DEVICES= envs/dino_wm/bin/python -I results/colab_seeds/venv_compare.py --vm <VM PTC_s1_e30.npz> [--stored runs/lc6_patch/eval/PTC_s1_e30.npz]
       --out <json>
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("LP_ROOT") or os.environ.get("DINO_WORK") or HERE.parents[1])
sys.path.insert(0, str(ROOT / "results" / "lc6_patch"))
import lc6p_report as L6  # noqa: E402

TOL_E, TOL_U = 0.01, 0.02
ARM, SEED, K = "PTC", 1, 30


def values(path, vread, counts):
    E = dict(np.load(path, allow_pickle=False))
    lab = L6.LA.label_of(ARM, SEED, K)
    parts = L6.dec_parts(E, vread, counts, lab)
    g = L6.LA.in_range_gate(parts, lab)["values"]
    u = L6.LA.small_side({(SEED, K): (parts, lab)})["a010"]["u_edge"]
    return {"e": {s: v["e"] for s, v in g.items()}, "E1": {s: v["E1"] for s, v in g.items()}, "u_edge_a010": u}


def flat_u(u):
    """the run-checkpoint's value of small_side's u_edge tree: u["labels"]["s1_e30"]["value"]"""
    v = (u.get("labels") or {}).get(f"s{SEED}_e{K}") or {}
    return v.get("value")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vm", required=True)
    ap.add_argument("--stored", default=str(ROOT / "runs" / "lc6_patch" / "eval" / f"{ARM}_s{SEED}_e{K}.npz"))
    ap.add_argument("--lc6", default=str(ROOT / "runs" / "lc6_patch"))
    ap.add_argument("--counts", default=str(ROOT / "runs" / "lehami_cloth" / "prep" / "counts.npz"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    vread = dict(np.load(Path(a.lc6) / "stage0" / "vread.npz", allow_pickle=False))
    counts = dict(np.load(a.counts, allow_pickle=False))
    vm, st = values(a.vm, vread, counts), values(a.stored, vread, counts)
    de = {s: (None if vm["e"][s] is None or st["e"][s] is None else abs(vm["e"][s] - st["e"][s])) for s in st["e"]}
    d1 = {s: (None if vm["E1"][s] is None or st["E1"][s] is None else abs(vm["E1"][s] - st["E1"][s])) for s in st["E1"]}
    uv, us = flat_u(vm["u_edge_a010"]), flat_u(st["u_edge_a010"])
    du = None if uv is None or us is None else abs(uv - us)
    ok = all(v is not None and v <= TOL_E for v in de.values()) and all(v is not None and v <= TOL_E for v in d1.values()) and du is not None and du <= TOL_U
    meta_vm = json.loads(str(np.load(a.vm, allow_pickle=False)["meta"]))
    rec = {"design": "design addenda 26.1 / 13.1 (V-env)", "vm": str(a.vm), "stored": str(a.stored),
           "sha256": {k: hashlib.sha256(Path(p).read_bytes()).hexdigest() for k, p in (("vm", a.vm), ("stored", a.stored))},
           "vm_device": meta_vm.get("device"), "vm_torch": meta_vm.get("torch"), "tolerance": {"e": TOL_E, "E1": TOL_E, "u_edge_a010": TOL_U},
           "abs_diff": {"e": de, "E1": d1, "u_edge_a010": du}, "vm_values": {"e": vm["e"], "E1": vm["E1"], "u_edge_a010": uv},
           "stored_values": {"e": st["e"], "E1": st["E1"], "u_edge_a010": us}, "passed": bool(ok),
           "code_sha256": {"venv_compare.py": L6.R.sha256(__file__), "lc6p_report.py": L6.R.sha256(L6.__file__)}}
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, indent=1, default=float))
    os.replace(tmp, out)
    print(f"wrote {out}; V-env {'passed' if ok else 'FAILED'}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
