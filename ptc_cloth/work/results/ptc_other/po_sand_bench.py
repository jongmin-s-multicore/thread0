"""PT-C on ACWM-Phys Push Sand: the bench of the arm that is trained, PT-C (Hardware 2026-12-08: the first chain's bench ran lc6p_train's default arm PT-A
and ran out of memory on host1's RTX 3060 12 GB at batch 8, clip 13; Coder 2026-12-08). po_sand_train.py (passed, SHA256SUMS_po_sand 4742a1fb) is not changed:
this file uses its swap() (the Push Sand cache, statistics, actions, ACT_IN 20, the baseline's action normalization) and calls lc6p_train.bench with kind PT,
arm C (three speeds, the peak GPU memory, the projected hours of 61,170 steps; throwaway weights, seed 12345, as lc6p_train.bench).
For reference: cloth mid4 C seed 0 peaked at 3.7 GiB (train_runs/cloth_mid4/PTC_s0/log.jsonl, RTX 3090 Ti, batch 8, clip 13).
usage: python results/ptc_other/po_sand_bench.py --out runs/ptc_other/sand/bench_c.json [--batch 8] [--clip 13] [--steps 500] [--workers 6] [--device cuda]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import po_sand_train as T  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--clip", type=int, default=13)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    P, LT, _ = T.swap()
    import torch
    res = LT.bench(a.batch, a.clip, a.steps, torch.device(a.device), a.workers, kind="PT", arm="C")
    res["bench_of"] = "po_sand_bench.py: lc6p_train.bench with kind PT, arm C on the Push Sand inputs (po_sand_train.swap)"
    res["inputs"] = T.inputs_record()
    res["code_sha256"] = {"po_sand_bench.py": T.sha256(__file__), "po_sand_train.py": T.sha256(T.__file__), "lc6p_train.py": T.sha256(LT.__file__)}
    P.write_json(out, res)
    print(json.dumps({k: res.get(k) for k in ("kind", "arm", "batch", "clip", "steps", "real_step_s", "cached_step_s", "loader_batch_s", "peak_gib", "projected_hours")}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
