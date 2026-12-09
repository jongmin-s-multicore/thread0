"""Analyst (2026-12-08), narrative only (Lab's request after the values, the user's question (사용자 요청)).
Push Sand rollout amount error per model step k = 4..12 from the passed evaluation files (runs/ptc_other/sand/eval/*.npz, Engineer record 35):
  err_real(k) = |px_roll - px_real| / px_real, err_encdec(k) = |px_roll - px_encdec| / px_encdec, per episode, then the mean over episodes;
  groups ind, ood; rows DINOWM, PTC e26..e30 and the PT-C mean (per episode, the mean of the five checkpoints' errors);
  paired difference PT-C mean - DINOWM over the same episodes; interval: per group and quantity a new default_rng(0), multinomial episode weights
  (10,000 draws), 2.5 / 97.5 percentiles; also the k = 4..12 average.
  One step: z1 / z1_copy per step (mean over episodes of the per-episode ratio), same rows.
Usage: CUDA_VISIBLE_DEVICES= envs/dino_wm/bin/python -I sand_rollout_err.py EVAL_DIR OUT_JSON
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

EV, OUT = Path(sys.argv[1]), Path(sys.argv[2])
KS = (26, 27, 28, 29, 30)
STEPS = list(range(4, 13))
labs = ["DINOWM_sand"] + [f"PTC_sand_s0_e{k}" for k in KS]
D, sha = {}, {}
for l in labs:
    f = EV / f"{l}.npz"
    sha[l] = hashlib.sha256(f.read_bytes()).hexdigest()
    z = np.load(f, allow_pickle=False)
    D[l] = {k: np.asarray(z[k], np.float64) for k in z.files if k != "meta" and not k.startswith("episodes")}
R = {"what": "narrative, after the values (Lab 2026-12-08, the user's question)", "inputs_sha256": sha, "steps": STEPS, "groups": {}}
DRAWS = 10000
for g in ("ind", "ood"):
    real, enc = D[labs[0]][f"px/real/{g}"], D[labs[0]][f"px/encdec/{g}"]
    n = real.shape[0]
    rec = {"n_episodes": n}
    for qname, ref in (("err_real", real), ("err_encdec", enc)):
        per = {l: np.abs(D[l][f"px/roll/{g}"][:, 4:13] - ref[:, 4:13]) / ref[:, 4:13] for l in labs}
        ptc = np.mean([per[l] for l in labs[1:]], axis=0)
        base = per[labs[0]]
        diff = ptc - base
        rng = np.random.default_rng(0)
        W = rng.multinomial(n, np.full(n, 1.0 / n), size=DRAWS).astype(np.float64) / n
        bd = W @ diff                       # (draws, 9)
        bavg = bd.mean(axis=1)
        rec[qname] = {
            "DINOWM": per[labs[0]].mean(0).tolist(),
            "PTC_ckpt": {l: per[l].mean(0).tolist() for l in labs[1:]},
            "PTC_mean": ptc.mean(0).tolist(),
            "diff_PTC_minus_DINOWM": diff.mean(0).tolist(),
            "diff_lo": np.percentile(bd, 2.5, axis=0).tolist(),
            "diff_hi": np.percentile(bd, 97.5, axis=0).tolist(),
            "avg_k4_12": {"DINOWM": float(base.mean()), "PTC_mean": float(ptc.mean()), "diff": float(diff.mean()),
                          "lo": float(np.percentile(bavg, 2.5)), "hi": float(np.percentile(bavg, 97.5))},
        }
    one = {}
    for l in labs:
        z1, cp = D[l][f"z1/{g}"][:, 4:13], D[l][f"z1/copy/{g}"][:, 4:13]
        one[l] = (z1 / cp).mean(0).tolist()
    one["PTC_mean"] = np.mean([one[l] for l in labs[1:]], axis=0).tolist()
    rec["one_step_z1_over_copy"] = one
    R["groups"][g] = rec
OUT.write_text(json.dumps(R, indent=1, ensure_ascii=False))
print("wrote", OUT)
