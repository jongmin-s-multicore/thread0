"""Analyst (2026-12-08): Push Sand table (Lab's request, the user's "Push Sand Table"). Values copied from passed outputs; one new quantity: the
paired PT-C - DINO-WM difference of the one-step z1 / copy (per step 4-12, per episode, then averaged; bootstrap over episodes, default_rng(0) per
group, 10,000 draws), from the same evaluation npz. Narrative, after the values.
Usage: python3 sand_table.py  (run from results/lab/analysis/ptc_other_datasets, numpy only)
"""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path("$DINO_WORK")
H = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
PO = Path("po_read_20261208T150054Z.json")
ER = Path("sand_rollout_err.json")
ZR = Path("zroll_values_81da2b6c.json")
EV = ROOT / "runs/ptc_other/sand/eval"
KS = (26, 27, 28, 29, 30)
labs = ["DINOWM_sand"] + [f"PTC_sand_s0_e{k}" for k in KS]
po, er, zr = json.load(open(PO)), json.load(open(ER)), json.load(open(ZR))
src = {str(PO): H(PO), str(ER): H(ER), str(ZR): H(ZR)}
src.update({f"runs/ptc_other/sand/eval/{l}.npz": H(EV / f"{l}.npz") for l in labs})
T = {"sources_sha256": src, "rows": {}, "diff": {}}
S = po["Push Sand"]
for i, l in enumerate(labs):
    row = {"gate": S["gate"][l]}
    row["Rbar_roll"] = S["rollout"]["Rbar_DINOWM"] if i == 0 else S["rollout"]["Rbar_PTC_ckpt"][l]
    for g in ("ind", "ood"):
        e = er["groups"][g]["err_real"]
        row[f"pix_err_{g}"] = float(np.mean(e["DINOWM"])) if i == 0 else float(np.mean(e["PTC_ckpt"][l]))
        z = zr["groups"][g]
        row[f"token_mse_{g}"] = z["DINOWM"]["zroll"] if i == 0 else z["PTC"]["zroll_checkpoints"][i - 1]
        row[f"one_{g}"] = float(np.mean(er["groups"][g]["one_step_z1_over_copy"][l]))
    T["rows"][l] = row
# PT-C mean row
pt = [T["rows"][l] for l in labs[1:]]
T["rows"]["PTC_mean"] = {"Rbar_roll": S["rollout"]["Rbar_PTC"],
                         **{k: float(np.mean([r[k] for r in pt])) for k in pt[0] if k not in ("gate", "Rbar_roll")},
                         "gate": f"{S['PTC_n_pass']}/5"}
# differences
T["diff"]["Rbar_roll"] = {k: S["rollout"][k] for k in ("D", "lo", "hi")}
for g in ("ind", "ood"):
    a = er["groups"][g]["err_real"]["avg_k4_12"]
    T["diff"][f"pix_err_{g}"] = {"D": a["diff"], "lo": a["lo"], "hi": a["hi"]}
    z = zr["groups"][g]["PTC_minus_DINOWM_zroll"]
    T["diff"][f"token_mse_{g}"] = {"D": z["value"], "lo": z["lo"], "hi": z["hi"]}
    per = {}
    for l in labs:
        f = np.load(EV / f"{l}.npz", allow_pickle=False)
        per[l] = np.asarray(f[f"z1/{g}"], np.float64)[:, 4:13] / np.asarray(f[f"z1/copy/{g}"], np.float64)[:, 4:13]
    d = (np.mean([per[l] for l in labs[1:]], 0) - per[labs[0]]).mean(1)   # per episode, k 4-12 mean
    n = d.shape[0]
    rng = np.random.default_rng(0)
    W = rng.multinomial(n, np.full(n, 1.0 / n), size=10000) / n
    b = W @ d
    T["diff"][f"one_{g}"] = {"D": float(d.mean()), "lo": float(np.percentile(b, 2.5)), "hi": float(np.percentile(b, 97.5))}
Path("sand_table.json").write_text(json.dumps(T, indent=1, ensure_ascii=False))
print("wrote sand_table.json")
