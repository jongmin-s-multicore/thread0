"""Cell-by-cell look at the token identity of the evaluation parts: z1/<m> = z1/copy - 2 zb/<m> + zc/<m> (steps 1-12; the PC2 check of results/lab/cloth_multisize/check_eval.py uses
|z1 - (cp - 2 zb + zc)| / cp <= 1e-4 with cp = z1/copy). CPU, numpy. Numbers only, no verdict. It writes nothing but its own json.

Per (part, split, label):
  cells, the largest relative residual (as check_eval.py), its 99.9 / 99 / 50 percentiles, the number of cells over 1e-4, the cell of the maximum (episode, step k, z1, cp, zb, zc),
  scale = (|cp| + 2|zb| + |zc| + |z1|) / cp: the size of the four terms relative to cp, and rounding = residual / (u * scale) with u = 2^-24 (float32 unit roundoff): the residual in units of
  "one rounding of the largest term", for the cell of the maximum residual and the largest value over the cells,
  the cells over 1e-4 by step k, and the same values over all cells of the part with cp below 1e-3 of its median (almost static real frames).
The zb, zc and z1 of cloth_size_eval2.py are float32 means over 256 patches x 384 dims (no autocast, no TF32 setting is made there).
usage: python results/lab/cloth_action_ood/token_identity_diag.py [--parts <glob>] [--baseline <glob of the Stage 0 and 2 parts>] [--out <json>]
"""
import argparse
import glob
import json
import os
import time

import numpy as np

ROOT = os.environ["DINO_WORK"]
U = 2.0 ** -24


def cells_of(z, split, label):
    z1, cp = z[f"{split}/z1/{label}"][:, 1:13].astype(np.float64), z[f"{split}/z1/copy"][:, 1:13].astype(np.float64)
    zb, zc = z[f"{split}/zb/{label}"][:, 1:13].astype(np.float64), z[f"{split}/zc/{label}"][:, 1:13].astype(np.float64)
    m = ~np.isnan(z1) & ~np.isnan(cp)
    with np.errstate(all="ignore"):
        res = np.abs(z1 - (cp - 2 * zb + zc)) / cp
        scale = (np.abs(cp) + 2 * np.abs(zb) + np.abs(zc) + np.abs(z1)) / cp
        rounding = res / (U * scale)
    return z1, cp, zb, zc, m, res, scale, rounding


def stats(z, split, label):
    z1, cp, zb, zc, m, res, scale, rounding = cells_of(z, split, label)
    r = np.where(m, res, np.nan)
    e, k = np.unravel_index(np.nanargmax(r), r.shape)
    over = m & (res > 1e-4)
    out = {"cells": int(m.sum()), "max_relative_residual": float(res[e, k]), "p99_9": float(np.nanpercentile(r, 99.9)), "p99": float(np.nanpercentile(r, 99)), "p50": float(np.nanpercentile(r, 50)),
           "cells_over_1e-4": int(over.sum()), "cp_zero_cells": int((m & (cp == 0)).sum()),
           "cell_of_max": {"episode": int(e), "step": int(k + 1), "z1": float(z1[e, k]), "cp": float(cp[e, k]), "zb": float(zb[e, k]), "zc": float(zc[e, k]), "scale": float(scale[e, k]), "rounding_units": float(rounding[e, k])},
           "max_rounding_units": float(np.nanmax(np.where(m, rounding, np.nan))),
           "over_1e-4_by_step": {str(s + 1): int(over[:, s].sum()) for s in range(12) if over[:, s].any()}}
    static = m & (cp < 1e-3 * np.nanmedian(np.where(m, cp, np.nan)))
    out["almost_static_cells"] = {"cells": int(static.sum()), "over_1e-4": int((static & over).sum()), "max_residual": float(np.nanmax(np.where(static, res, np.nan))) if static.any() else None}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--parts", default=f"{ROOT}/runs/lab/cloth_action_ood/eval/part_*.npz")
    ap.add_argument("--baseline", default=f"{ROOT}/runs/lab/cloth_multisize/stage[02]/eval/part_*.npz")
    ap.add_argument("--out", default=f"{ROOT}/results/lab/cloth_action_ood/values/token_identity_diag.json")
    a = ap.parse_args()
    res = {"made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "unit_roundoff": U, "parts": {}, "baseline": {}}
    for tag, pattern in (("parts", a.parts), ("baseline", a.baseline)):
        for p in sorted(glob.glob(pattern)):
            if os.path.basename(p).startswith("pc1"):
                continue
            z = np.load(p)
            meta = json.loads(str(z["meta"]))
            splits = sorted({k.split("/")[0] for k in z.files if k.endswith("/kf")})
            entry = res[tag].setdefault(p, {})
            for split in splits:
                for label in meta["models"]:
                    if f"{split}/zb/{label}" in z.files:
                        entry.setdefault(split, {})[label] = stats(z, split, label)
    for tag in ("parts", "baseline"):
        rows = [(p, s, l, v) for p, ps in res[tag].items() for s, ls in ps.items() for l, v in ls.items()]
        res[f"{tag}_summary"] = {"labels_checked": len(rows), "largest_residual": max((v["max_relative_residual"] for *_, v in rows), default=None), "cells": sum(v["cells"] for *_, v in rows),
                                 "cells_over_1e-4": sum(v["cells_over_1e-4"] for *_, v in rows), "largest_rounding_units": max((v["max_rounding_units"] for *_, v in rows), default=None)}
        print(tag, json.dumps(res[f"{tag}_summary"]))
    for p, s, l, v in sorted(((p, s, l, v) for p, ps in res["parts"].items() for s, ls in ps.items() for l, v in ls.items()), key=lambda t: -t[3]["max_relative_residual"])[:12]:
        c = v["cell_of_max"]
        print(f"{os.path.basename(p)} {s} {l}: max {v['max_relative_residual']:.3e} (p99.9 {v['p99_9']:.1e}, p50 {v['p50']:.1e}), cells over 1e-4 {v['cells_over_1e-4']}/{v['cells']}, cell e{c['episode']} step {c['step']}: "
              f"z1 {c['z1']:.4g} cp {c['cp']:.4g} zb {c['zb']:.4g} zc {c['zc']:.4g} scale {c['scale']:.3g} rounding units {c['rounding_units']:.3g}; largest rounding units over the cells {v['max_rounding_units']:.3g}")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out + ".tmp", "w") as f:
        json.dump(res, f, indent=1)
    os.replace(a.out + ".tmp", a.out)
    print("written", a.out)


if __name__ == "__main__":
    main()
