"""synthetic two-seed eval folders for ma_read_v7 tests (v6 maker plus mode nometa: water, meta decoder without vdecode, vdecode.json passed) (no real values). Usage: ma_read_v6_mk.py ROOT MODE -> ROOT/s0, ROOT/s1 (s1/decoder links to s0).
modes: base (all pass, H-width clear, H-model small), s1gate (seed 1 PT-C multi G3 fails), split (seed 1 multi rows keep 0.32 at a200 only: seed condition fails),
same (PT-C and DINO-WM multi equal in both seeds: H-model 다르지 않다), cancel (H-model at a200: seed 0 +0.12, seed 1 -0.12: mean 0 but the per-seed condition fails), missing (no seed-1 DINO-WM files), metaseed (seed-1 meta without "seed"),
water (clip float, vdecode.json only), v1fail (water, vdecode false), glong (seed 1 DINO-WM multi fails G-long W3), bothgate (PT-C multi G3 fails in both)"""
import json, os, sys
from pathlib import Path
import numpy as np
ROOT = Path(sys.argv[1]); mode = sys.argv[2] if len(sys.argv) > 2 else "base"
AM = ["a050", "a075", "a100", "a125", "a150", "a200", "a300"]
n = 12
base_rng = np.random.default_rng(5)
base = {a: 4000 * int(a[1:]) / 100 + base_rng.normal(0, 80, (n, 55)) for a in AM}
ck = {"PTC_single": [f"e{k}" for k in range(26, 31)], "PTC_multi": [f"e{k}" for k in range(26, 31)], "DINOWM_single": ["e14", "e15"], "DINOWM_multi": ["e14", "e15"]}
water = mode in ("water", "v1fail", "nometa")
for s in (0, 1):
    DS = ROOT / f"s{s}"; ev = DS / "eval"; ev.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(10 + s)
    ret = {"DINOWM_single": 0.3, "DINOWM_multi": 0.8, "PTC_single": 0.35, "PTC_multi": 0.85}
    if mode == "same":
        ret["PTC_multi"] = 0.8

    def retf(r, a):
        """amount-specific retention: split and cancel change a200 only (training amounts keep passing the gate)"""
        if a == "a200" and mode == "split" and s == 1 and r in ("DINOWM_multi", "PTC_multi"):
            return 0.32
        if a == "a200" and mode == "cancel" and r == "PTC_multi":
            return 0.92 if s == 0 else 0.68
        if a == "a200" and mode == "cancel" and r == "DINOWM_multi":
            return 0.80
        return ret[r]
    for r, cks in ck.items():
        if mode == "missing" and s == 1 and r.startswith("DINOWM"):
            continue
        for i, c in enumerate(cks):
            d = {}
            for a in AM:
                real = base[a]; enc = real * 1.0
                roll = base["a100"] + retf(r, a) * (real - base["a100"]) + rng.normal(0, 5, (n, 55))
                if mode == "glong" and s == 1 and r == "DINOWM_multi" and a == "a100":
                    roll[:, 29:54] *= 1.5
                roll[:, :4] = np.nan
                one = base["a100"] + 0.9 * (real - base["a100"]); one[:, :4] = np.nan
                d[f"episodes/{a}"] = np.array([f"{a}_{j:03d}.mp4" for j in range(n)])
                d[f"px/real/{a}"], d[f"px/encdec/{a}"], d[f"px/roll/{a}"], d[f"px/one/{a}"] = real, enc, roll, one
                g3bad = r == "PTC_multi" and ((mode == "s1gate" and s == 1) or mode == "bothgate")
                d[f"z1/{a}"] = np.full((n, 55), 0.95 if g3bad else 0.5)
                d[f"z1copy/{a}"] = np.ones((n, 55))
                d[f"edge/{a}"] = np.zeros((n, 55), bool) | (a == "a300")
                d[f"clip/{a}"] = (np.full((n, 55), 0.2) if water else np.zeros((n, 55), bool))
                if a != "a100":
                    d[f"tokret/{a}"] = np.full(55, ret[r]); d[f"tokret/{a}"][:4] = np.nan
                d[f"tokmse/{a}"] = np.full((n, 55), 0.1); d[f"tokmse/{a}"][:, :4] = np.nan
            dec = {"name": "dec", "sha256": "x" * 64, "fallback": False, "trained_utc": "2026-12-09T01:00:00Z",
                   "vdecode": {"passed": bool(water and mode != "v1fail"), "utc": "2026-12-09T01:10:00Z"}}
            if mode == "nometa":
                dec = {k: v for k, v in dec.items() if k != "vdecode"}
            meta = {"row": r, "ckpt": c, "px_unit": "224x224 pixel count", "ptc_destandardized": True, "reduction_step": 0, "decoder": dec}
            if s > 0 and mode != "metaseed":
                meta["seed"] = s
            if water:
                meta["env"] = "water"
            d["meta"] = np.array(json.dumps(meta))
            np.savez(ev / f"{r}_{c}.npz", **d)
        (ev / f"run_status_{r}.json").write_text(json.dumps({"train_finished_utc": "2026-12-09T05:00:00Z", "eval_utc": {c: "2026-12-09T06:30:00Z" for c in cks}}))
    if s == 0:
        (DS / "decoder").mkdir(exist_ok=True)
        (DS / "decoder" / "vdecode.json").write_text(json.dumps({"passed": bool(water and mode != "v1fail"), "utc": "2026-12-09T01:10:00Z", "per_amount": {}}))
        if not water:
            (DS / "decoder" / "vdecode_v2.json").write_text(json.dumps({"passed": True, "utc": "2026-12-09T01:58:00Z", "per_amount": {}}))
    else:
        os.symlink("../s0/decoder", DS / "decoder")
