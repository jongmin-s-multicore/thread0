"""synthetic sand_sim eval files for ma_read_v5 tests (no real values); v5 adds vd1false, v2ok, v2late, v2fail (design 34); v2 modes enczero, trainzero, rollzero (design 27); v3 adds g1tool, ordergate, rollone (28-30)"""
import json, sys
from pathlib import Path
import numpy as np
DS = Path(sys.argv[1]); mode = sys.argv[2] if len(sys.argv) > 2 else "base"
ev = DS / "eval"; ev.mkdir(parents=True, exist_ok=True)
AM = ["a050", "a075", "a100", "a125", "a150", "a200", "a300"]
n = 12
rng = np.random.default_rng(5)
base = {a: 4000 * int(a[1:]) / 100 + rng.normal(0, 80, (n, 55)) for a in AM}
ret = {"DINOWM_single": 0.3, "DINOWM_multi": 0.8, "PTC_single": 0.35, "PTC_multi": 0.85}
ck = {"PTC_single": [f"e{k}" for k in range(26, 31)], "PTC_multi": [f"e{k}" for k in range(26, 31)], "DINOWM_single": ["e14", "e15"], "DINOWM_multi": ["e14", "e15"]}
for r, cks in ck.items():
    for i, c in enumerate(cks):
        d = {}
        for a in AM:
            real = base[a]; enc = real * 1.0
            if mode == "enczero" and a == "a200":
                enc = enc.copy(); enc[:, 4:10] = 0
            if mode in ("trainzero", "ordergate") and a == "a150":
                enc = enc.copy(); enc[:, 4:10] = 0
            if mode == "g1tool" and a == "a150":
                enc = enc * 0.85
            roll = base["a100"] + ret[r] * (real - base["a100"]) + rng.normal(0, 5, (n, 55))
            roll[:, :4] = np.nan
            if mode == "rollzero" and r == "PTC_multi" and a == "a100":
                roll[:, 6] = 0
            if mode == "rollone" and r == "PTC_multi" and a == "a100" and i == 0:
                roll[:, 6] = 0
            one = base["a100"] + 0.9 * (real - base["a100"]); one[:, :4] = np.nan
            d[f"episodes/{a}"] = np.array([f"{a}_{j:03d}.mp4" for j in range(n)])
            d[f"px/real/{a}"], d[f"px/encdec/{a}"], d[f"px/roll/{a}"], d[f"px/one/{a}"] = real, enc, roll, one
            d[f"z1/{a}"] = np.full((n, 55), 0.5 if mode not in ("g3fail", "ordergate") or not r.startswith("PTC") else 0.95)
            d[f"z1copy/{a}"] = np.ones((n, 55))
            d[f"edge/{a}"] = np.zeros((n, 55), bool) | (a == "a300")
            d[f"clip/{a}"] = np.zeros((n, 55), bool)
            if a != "a100":
                d[f"tokret/{a}"] = np.full(55, ret[r])
            d[f"tokmse/{a}"] = np.full((n, 55), 0.1); d[f"tokmse/{a}"][:, :4] = np.nan
            if a != "a100":
                d[f"tokret/{a}"][:4] = np.nan
        dec = {"name": "dec", "sha256": "x" * 64, "fallback": False, "trained_utc": "2026-12-09T01:00:00Z",
               "vdecode": {"passed": mode not in ("vd1false", "v2ok", "v2late", "v2fail"), "utc": "2026-12-09T03:30:00Z" if mode == "declate" else "2026-12-09T01:10:00Z"}}
        d["meta"] = np.array(json.dumps({"row": r, "ckpt": c, "px_unit": "224x224 pixel count", "ptc_destandardized": True, "reduction_step": 0, "decoder": dec}))
        if mode == "tok":
            for q in ("encdec", "roll", "one"):
                for a in AM:
                    d.pop(f"px/{q}/{a}")
            d["meta"] = np.array(json.dumps({"row": r, "ckpt": c, "px_unit": "224x224 pixel count", "ptc_destandardized": True, "reduction_step": 0, "decoder": None}))
            np.savez(ev / f"{r}_{c}_tok.npz", **d)
        else:
            np.savez(ev / f"{r}_{c}.npz", **d)
    (ev / f"run_status_{r}.json").write_text(json.dumps({"train_finished_utc": "2026-12-09T02:00:00Z", "eval_utc": {c: "2026-12-09T02:30:00Z" for c in cks}}))

if mode != "tok":
    (DS / "decoder").mkdir(exist_ok=True)
    (DS / "decoder" / "vdecode.json").write_text(json.dumps({"passed": mode not in ("vd1false", "v2ok", "v2late", "v2fail"), "utc": "2026-12-09T03:30:00Z" if mode == "declate" else "2026-12-09T01:10:00Z", "per_amount": {}}))
    if mode in ("v2ok", "v2late", "v2fail"):
        (DS / "decoder" / "vdecode_v2.json").write_text(json.dumps({"passed": mode != "v2fail", "utc": "2026-12-09T03:20:00Z" if mode == "v2late" else "2026-12-09T02:30:00Z", "per_amount": {}}))
