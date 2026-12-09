"""PT-C on ACWM-Phys Pour Water: the bench of the arm that is trained, PT-C (as po_sand_bench.py, passed, not changed; Coder 2 2026-12-08). Uses
po_pour_train.swap() (the Pour Water cache, statistics, actions, ACT_IN 10, the baseline's action normalization, the clip starts PO_POUR_STARTS) and calls
lc6p_train.bench with kind PT, arm C (three speeds, the peak GPU memory, the projected hours of 61,170 steps; throwaway weights, seed 12345, as lc6p_train.bench).
usage: PO_POUR_STARTS=240 python results/ptc_other/po_pour_bench.py --out runs/ptc_other/pour/bench_c.json [--batch 8] [--clip 13] [--steps 500] [--workers 6]
       [--device cuda]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import po_pour_train as T  # noqa: E402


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
    res["bench_of"] = "po_pour_bench.py: lc6p_train.bench with kind PT, arm C on the Pour Water inputs (po_pour_train.swap)"
    res["inputs"] = T.inputs_record()
    res["code_sha256"] = {"po_pour_bench.py": T.sha256(__file__), "po_pour_train.py": T.sha256(T.__file__), "lc6p_train.py": T.sha256(LT.__file__)}
    P.write_json(out, res)
    print(json.dumps({k: res.get(k) for k in ("kind", "arm", "batch", "clip", "steps", "real_step_s", "cached_step_s", "loader_batch_s", "peak_gib", "projected_hours")}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
