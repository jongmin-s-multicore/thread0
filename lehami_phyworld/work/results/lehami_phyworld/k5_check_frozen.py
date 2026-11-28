"""K5 frozen-encoder check (notes/lehami.md, "K5": the start check of the last checkpoint). CPU, torch.

  python -I results/lehami_phyworld/k5_check_frozen.py <run folder> [--weights <LeWM run1 weights .pt>] [--out frozen_check.json]

For every weights_step<N>.pt of a K5 run folder (train_lehami.py --init-encoder --freeze-encoder) it checks
  1. the encoder tensors equal the encoder tensors of the LeWM file (key set, dtype, shape and every value, bit for bit);
  2. config.json has freeze_encoder (requires_grad False, not in the optimizer, eval mode) and init_encoder with the sha256 of that file;
  3. the "encoder_check" lines of log.jsonl (one per checkpoint) say the encoder was the start encoder and in eval mode;
and that the last checkpoint (the largest N, which must be the run's last step) is among them. Writes json and exits with 1 when a check fails.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch  # noqa: E402

import lh_common as C  # noqa: E402


def encoder_of(sd):
    return {k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")}


def same(a, b):
    """(equal, number of tensors, keys that differ)"""
    if set(a) != set(b):
        return False, len(a), sorted(set(a) ^ set(b))[:5]
    bad = [k for k in sorted(a) if a[k].dtype != b[k].dtype or a[k].shape != b[k].shape or not torch.equal(a[k], b[k])]
    return not bad, len(a), bad[:5]


def check(run, weights):
    run, weights = Path(run), Path(weights)
    ref = encoder_of(torch.load(weights, map_location="cpu", weights_only=True))
    rec = {"run": str(run), "weights": str(weights), "weights_sha256": C.sha256_of(weights), "checkpoints": {}, "code_sha256": C.sha256_of(Path(__file__))}
    cfg = json.loads((run / "config.json").read_text()) if (run / "config.json").exists() else {}
    fz, ie = cfg.get("freeze_encoder") or {}, cfg.get("init_encoder") or {}
    rec["config"] = {"freeze_encoder": fz, "init_encoder_sha256": ie.get("weights_sha256"),
                     "passed": bool(fz.get("requires_grad") is False and fz.get("in_optimizer") is False and fz.get("eval_mode") is True
                                    and ie.get("weights_sha256") == rec["weights_sha256"])}
    steps = sorted(int(p.stem.replace("weights_step", "")) for p in run.glob("weights_step*.pt"))
    for st in steps:
        eq, n, bad = same(encoder_of(torch.load(run / f"weights_step{st}.pt", map_location="cpu", weights_only=True)), ref)
        rec["checkpoints"][str(st)] = {"encoder_equal_bit_for_bit": eq, "tensors": n, "differ": bad}
    logs = [json.loads(x) for x in (run / "log.jsonl").read_text().splitlines() if x.strip()] if (run / "log.jsonl").exists() else []
    ec = {str(r["step"]): r for r in logs if r.get("kind") == "encoder_check"}
    rec["log_encoder_check"] = {"passed": bool(steps and all(str(s) in ec and ec[str(s)]["same_as_start"] and not ec[str(s)]["encoder_training"] for s in steps)),
                                "steps": sorted(ec, key=int)}
    last = steps[-1] if steps else None
    rec["last_step"] = last
    rec["last_is_run_end"] = bool(last is not None and last == cfg.get("steps"))
    rec["passed"] = bool(steps and all(c["encoder_equal_bit_for_bit"] for c in rec["checkpoints"].values()) and rec["config"]["passed"]
                         and rec["log_encoder_check"]["passed"] and rec["last_is_run_end"])
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--weights", default=str(C.LEWM_RUN1_WEIGHTS))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rec = check(a.run, a.weights)
    txt = json.dumps(rec, indent=1)
    if a.out:
        Path(a.out).write_text(txt)
    print(txt)
    sys.exit(0 if rec["passed"] else 1)


if __name__ == "__main__":
    main()
