"""PT-C mechanism, R2: more seeds for H-p on the nine sizes with the recipe split's code (design results/lab/design/20261208_ptc_mechanism/design.md 27.4,
27.5, 28; recipe split design 16.2, 16.3; Lab 2026-12-08; Coder). CPU commands; the evaluations and trainings are rs_eval.py / rs_train.py (passed,
unchanged), run by run_pm_r2.sh.

  vckpt  V-ckpt and V-load (recipe split 16.2) for seed 0's R-TF and R-TF-q weights found in the Colab A100 fetch tree (read only): the sha256 of config.json
         and the five weights_step*.pt of PTTF_s0 and PTTFQ_s0 against runs/lab/hardware/hf_ptc/ptc_split_s0_weights.sha256 (59856cf7); each weight loads
         with torch.load(weights_only=True) and every tensor is finite -> runs/ptc_mech/r2/v_ckpt_s0.json
  venv   V-env (recipe split 16.3; design 28): one evaluation file of this machine against the A100 evaluation file of the same checkpoint, with
         results/colab_seeds/venv_compare.py (passed) whose label constants (ARM, SEED, K) are set for the call: the nine sizes' e and E1 within 0.01, the
         0.10x u_edge within 0.02. Printed: the path and passed / FAILED only.
usage: CUDA_VISIBLE_DEVICES= python results/ptc_mech/pm_r2.py vckpt --out runs/ptc_mech/r2/v_ckpt_s0.json
       CUDA_VISIBLE_DEVICES= python results/ptc_mech/pm_r2.py venv --arm PTTF --seed 0 --k 26 --vm <this machine's npz> --stored <A100 npz> --out <json>
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("LP_ROOT") or os.environ.get("DINO_WORK") or HERE.parents[1])
FETCH = ROOT / "runs/lab/hardware/colab/ss/out_ptc_s0_20261203T204218Z/tree$DINO_WORK"
RUNS0 = {"PTTF": FETCH / "train_runs/ptc_split/PTTF_s0", "PTTFQ": FETCH / "train_runs/ptc_split/PTTFQ_s0"}
A100_EVAL = FETCH / "runs/ptc_split/eval"
SUMS0 = ROOT / "runs/lab/hardware/hf_ptc/ptc_split_s0_weights.sha256"
STEPS = (53014, 55053, 57092, 59131, 61170)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def cmd_vckpt(a):
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    import torch
    want = {}
    for line in open(SUMS0):
        if line.strip():
            h, name = line.split(None, 1)
            want[name.strip().lstrip("*")] = h
    rec = {"check": "V-ckpt and V-load (recipe split 16.2) of seed 0's weights (Colab A100 fetch copy, read only)", "sums_file": str(SUMS0),
           "sums_sha256": sha256(SUMS0), "files": {}, "load": {}}
    ok = True
    for arm, run in RUNS0.items():
        for f in ["config.json"] + [f"weights_step{s}.pt" for s in STEPS]:
            name = f"{run.name}/{f}"
            got = sha256(run / f) if (run / f).exists() else None
            e = {"sha256": got, "listed": want.get(name), "equal": got is not None and got == want.get(name)}
            rec["files"][name] = e
            ok &= e["equal"]
            if f.endswith(".pt") and e["equal"]:
                sd = torch.load(run / f, map_location="cpu", weights_only=True)
                fin = all(torch.isfinite(t).all().item() for t in sd.values() if torch.is_tensor(t) and t.is_floating_point())
                rec["load"][name] = {"tensors": len(sd), "finite": bool(fin)}
                ok &= fin
    rec["passed"] = bool(ok)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, indent=1) + "\n")
    os.replace(tmp, out)
    print(f"wrote {out}; V-ckpt {'passed' if ok else 'FAILED'}", flush=True)
    return 0 if ok else 1


def cmd_venv(a):
    sys.path.insert(0, str(ROOT / "results" / "colab_seeds"))
    import venv_compare as VC
    VC.ARM, VC.SEED, VC.K = a.arm, a.seed, a.k
    return VC.main(["--vm", a.vm, "--stored", a.stored, "--out", a.out])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("vckpt")
    c.add_argument("--out", required=True)
    v = sub.add_parser("venv")
    v.add_argument("--arm", required=True, choices=("PTTF", "PTTFQ"))
    v.add_argument("--seed", type=int, required=True)
    v.add_argument("--k", type=int, required=True)
    v.add_argument("--vm", required=True)
    v.add_argument("--stored", required=True)
    v.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return {"vckpt": cmd_vckpt, "venv": cmd_venv}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
