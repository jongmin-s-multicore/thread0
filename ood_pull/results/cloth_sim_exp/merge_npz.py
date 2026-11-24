"""Join npz files of cloth_size_eval.py (other sizes, or other models on the same episodes). Keys present in several files must be equal
(real and recon pixels, names, kf); the meta records are merged.

usage: python3 -I merge_npz.py <out.npz> <in1.npz> <in2.npz> [...]
"""
import json, sys
import numpy as np

out, ins = sys.argv[1], sys.argv[2:]
res, meta = {}, {"models": {}, "sizes": [], "parts": []}
for p in ins:
    z = np.load(p)
    m = json.loads(str(z["meta"]))
    meta["models"].update(m["models"])
    meta["sizes"] += [s for s in m["sizes"] if s not in meta["sizes"]]
    meta["parts"].append({"file": p, **{k: v for k, v in m.items() if k not in ("models", "sizes")}})
    for k in z.files:
        if k == "meta":
            continue
        v = z[k]
        if k in res:
            same = np.array_equal(res[k], v) if v.dtype.kind in "USO" or k.endswith("/kf") else np.allclose(res[k], v, equal_nan=True, rtol=0, atol=1e-6)
            assert same, f"{k} differs between the inputs"
        else:
            res[k] = v
for k in ("H", "frameskip", "hw"):
    meta[k] = meta["parts"][0].get(k)
res["meta"] = np.array(json.dumps(meta))
np.savez_compressed(out, **res)
print("wrote", out, len(res), "keys, models", list(meta["models"]), "sizes", meta["sizes"])
