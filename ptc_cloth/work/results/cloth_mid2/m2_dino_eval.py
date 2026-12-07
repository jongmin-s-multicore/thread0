"""cloth mid2: B-mid2 (DINO-WM mid2 seed 0) read at c = 4 by its own decoder and by the shared pair (design results/lab/design/20261207_cloth_mid4_followup/design.md
17.2-17.4, 1c9ccd2f; Lab 2026-12-07; Coder). dino_wm env, cwd = thread0-clothsize, GPU (RTX 3090 Ti, 17.6); counting on the CPU.

The passed results/cloth_mid4/m4_dino_eval.py (SHA256SUMS_m4_stage2) is run unchanged with three of its module names replaced:
  MODELS     {"mid2_s0_e14": (train_cloth_sim_h1f5_mid2_s0, 14), "mid2_s0_e15": (…, 15)}: the merged checkpoints of B-mid2 (step 57,750 and 61,875, 17.2)
  v_list_s2  mid4's check of the mid4L seed-2 checkpoint; not a mid2 check: replaced by a record saying so
  v_pred     the stored evaluations it compares with hold no mid2 checkpoint: replaced by a record saying so
It needs M4_DATA=data_ssd/cloth_mid2 in the environment (m4_train reads it at import): z1_std and z1_std/copy are then in the C-mid2 standardized space (17.4).
Its outputs (dino_mid4.npz / .json in a temporary folder) are moved to <out>/dino_mid2.npz / .json; the json gets "mid2" (design, labels, the merge check).
merge   before the reading: the checkpoints train_runs/outputs/train_cloth_sim_h1f5_mid2_s0/checkpoints/model_{14,15}.pth (ckpt_tools.py merge, unchanged, from the
        predictor_multi.py states runs/cloth_mid2/b_train/out/train_cloth_sim_h1f5_mid2_s0_ep{14,15}.pt): predictor, action and proprio encoder tensors equal the
        states' (torch.equal), epoch 14 / 15, the decoder equal the base model's (the own decoder, as for mid4).
usage (cwd thread0-clothsize, env sourced, M4_DATA set):
  python results/cloth_mid2/m2_dino_eval.py merge_check --out runs/cloth_mid2/eval/merge_check_b2.json
  python results/cloth_mid2/m2_dino_eval.py eval --out runs/cloth_mid2/eval [--device cuda] [--workers 8] [--max_eps N] [--models N]
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("LP_ROOT") or os.environ.get("DINO_WORK") or HERE.parents[1])
NAME, BASE = "train_cloth_sim_h1f5_mid2_s0", "train_cloth_sim_h1f5"
MODELS = {"mid2_s0_e14": (NAME, 14), "mid2_s0_e15": (NAME, 15)}
STATES = Path(os.environ.get("M2_B_OUT") or ROOT / "runs" / "cloth_mid2" / "b_train" / "out")


def need_env():
    d = os.environ.get("M4_DATA", "")
    if not d.rstrip("/").endswith("cloth_mid2"):
        raise SystemExit(f"M4_DATA must be data_ssd/cloth_mid2 (now {d!r}): z1_std is read in the C-mid2 standardized space")


def cmd_merge_check(a):
    import torch
    repo = str(Path(os.environ.get("LC6P_REPO") or ROOT / "thread0-clothsize"))
    if repo not in sys.path:
        sys.path.insert(0, repo)                       # the checkpoints hold pickled thread0 modules (models.*)
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    tr = Path(os.environ["DINO_TRAIN"]) / "outputs"
    base = torch.load(tr / BASE / "checkpoints" / "model_latest.pth", map_location="cpu", weights_only=False)
    rec, ok = {}, True
    for lab, (name, ep) in MODELS.items():
        ck = torch.load(tr / name / "checkpoints" / f"model_{ep}.pth", map_location="cpu", weights_only=False)
        st = torch.load(STATES / f"{name}_ep{ep}.pt", map_location="cpu")
        eq = {k: all(torch.equal(v, st[k][n]) for n, v in ck[k].state_dict().items()) and set(ck[k].state_dict()) == set(st[k])
              for k in ("predictor", "action_encoder", "proprio_encoder")}
        dec = all(torch.equal(v, base["decoder"].state_dict()[n]) for n, v in ck["decoder"].state_dict().items())
        r = {"tensors_equal_state": eq, "epoch": int(ck["epoch"]), "state_epoch": int(st["epoch"]), "decoder_equal_base": dec}
        r["passed"] = all(eq.values()) and int(ck["epoch"]) == ep == int(st["epoch"]) and dec
        rec[lab] = r
        ok &= r["passed"]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"check": "B-mid2 merge (17.2)", "models": rec, "passed": bool(ok)}, indent=1))
    print(f"merge check: passed {ok}", flush=True)
    return 0 if ok else 3


def cmd_eval(a):
    need_env()
    out = Path(a.out)
    for f in ("dino_mid2.npz", "dino_mid2.json"):
        if (out / f).exists():
            raise SystemExit(f"{out / f} exists: never overwritten")
    sys.path.insert(0, str(ROOT / "results" / "cloth_mid4"))
    import m4_dino_eval as DE
    DE.MODELS = dict(MODELS)
    DE.SEED_OF = {k: 0 for k in MODELS}
    DE.v_list_s2 = lambda train_dir: {"passed": True, "not_used": "mid4's mid4L seed-2 check; mid2 has no such run"}
    DE.v_pred = lambda P, arr, labs: {"passed": None, "not_used": "no stored evaluation holds the mid2 checkpoints"}
    tmp = out / ".dino_mid2_tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    argv = ["--out", str(tmp), "--device", a.device, "--workers", str(a.workers)] + (["--max_eps", str(a.max_eps)] if a.max_eps else []) \
        + (["--models", str(a.models)] if a.models else [])
    rc = DE.main(argv)
    if rc:
        return rc
    meta = json.load(open(tmp / "dino_mid4.json"))
    meta["mid2"] = {"design": "results/lab/design/20261207_cloth_mid4_followup/design.md 17 (1c9ccd2f)", "labels": list(MODELS),
                    "steps": {"mid2_s0_e14": 57750, "mid2_s0_e15": 61875}, "M4_DATA": os.environ["M4_DATA"],
                    "note": "written by m4_dino_eval.py (passed) with MODELS for mid2; meta 'design' is that file's own string"}
    os.replace(tmp / "dino_mid4.npz", out / "dino_mid2.npz")
    (out / "dino_mid2.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False, default=str))
    (tmp / "dino_mid4.json").unlink()
    tmp.rmdir()
    print(f"wrote {out / 'dino_mid2.npz'}", flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("merge_check")
    m.add_argument("--out", required=True)
    e = sub.add_parser("eval")
    e.add_argument("--out", required=True)
    e.add_argument("--device", default="cuda")
    e.add_argument("--workers", type=int, default=8)
    e.add_argument("--max_eps", type=int, default=0)
    e.add_argument("--models", type=int, default=0)
    a = ap.parse_args(argv)
    return cmd_merge_check(a) if a.cmd == "merge_check" else cmd_eval(a)


if __name__ == "__main__":
    sys.exit(main())
