"""synthetic sand folder with six rows for ma_read_tf_v1 tests (no real values). Usage: ma_read_tf_v1_mk.py DS MODE [PAIRDIR]
modes: nomore (TF rows equal to their PT-C pairs), more_b (TF single keeps more at a200 and draws a100 5 % larger: b caveat), more_m (TF single keeps
more, TF moves 0.3 of real: m caveat), more_none (TF single keeps more, no caveat), tfgate (TF multi G3 fails), missing (no TF files), nomove (TF files
without move keys), pairmove (nomore plus PAIRDIR with the PT-C rows' move keys and the same px)"""
import json, sys
from pathlib import Path
import numpy as np
DS = Path(sys.argv[1]); mode = sys.argv[2]; PAIR = Path(sys.argv[3]) if len(sys.argv) > 3 else None
ev = DS / "eval"; ev.mkdir(parents=True, exist_ok=True)
AM = ["a050", "a075", "a100", "a125", "a150", "a200", "a300"]
n = 12
rng0 = np.random.default_rng(5)
base = {a: 4000 * int(a[1:]) / 100 + rng0.normal(0, 80, (n, 55)) for a in AM}
ret = {"DINOWM_single": 0.3, "DINOWM_multi": 0.8, "PTC_single": 0.35, "PTC_multi": 0.85, "PTCTF_single": 0.35, "PTCTF_multi": 0.85}
rows = {r: ([f"e{k}" for k in range(26, 31)] if r.startswith("PTC") else ["e14", "e15"]) for r in ret}
rng = np.random.default_rng(11)


def retf(r, a):
    if r == "PTCTF_single" and a == "a200" and mode in ("more_b", "more_m", "more_none"):
        return 0.60
    return ret[r]


def make(r, c, out, with_move):
    d = {}
    for a in AM:
        real = base[a]; enc = real * 1.0
        roll = base["a100"] + retf(r, a) * (real - base["a100"]) + rng.normal(0, 5, (n, 55))
        if mode == "more_b" and r == "PTCTF_single" and a == "a100":
            roll = roll * 1.05
        roll[:, :4] = np.nan
        one = base["a100"] + 0.9 * (real - base["a100"]); one[:, :4] = np.nan
        d[f"episodes/{a}"] = np.array([f"{a}_{j:03d}.mp4" for j in range(n)])
        d[f"px/real/{a}"], d[f"px/encdec/{a}"], d[f"px/roll/{a}"], d[f"px/one/{a}"] = real, enc, roll, one
        d[f"z1/{a}"] = np.full((n, 55), 0.95 if (mode == "tfgate" and r == "PTCTF_multi") else 0.5)
        d[f"z1copy/{a}"] = np.ones((n, 55))
        d[f"edge/{a}"] = np.zeros((n, 55), bool)
        d[f"clip/{a}"] = np.zeros((n, 55), bool)
        if a != "a100":
            d[f"tokret/{a}"] = np.full(55, ret[r]); d[f"tokret/{a}"][:4] = np.nan
        d[f"tokmse/{a}"] = np.full((n, 55), 0.1); d[f"tokmse/{a}"][:, :4] = np.nan
        if with_move:
            mr = np.full((n, 55), 2.0); mr[:, :4] = np.nan
            d[f"move/real/{a}"] = mr
            d[f"move/pred/{a}"] = mr * (0.3 if (mode == "more_m" and r.startswith("PTCTF")) else 1.0)
    dec = {"name": "dec", "sha256": "x" * 64, "fallback": False, "trained_utc": "2026-12-09T01:00:00Z", "vdecode": {"passed": False, "utc": "2026-12-09T01:10:00Z"}}
    cell = r.split("_")[1]
    path = f"/x/train_runs/multi_amount/PTCTF_sand_{cell}_s0/w.pt" if r.startswith("PTCTF") else f"/x/train_runs/multi_amount/{r}_s0/w.pt"
    d["meta"] = np.array(json.dumps({"row": r, "ckpt": c, "checkpoint": {"path": path, "sha256": "y"}, "px_unit": "224x224 pixel count",
                                     "ptc_destandardized": True, "reduction_step": 0, "decoder": dec}))
    np.savez(out / f"{r}_{c}.npz", **d)


for r, cks in rows.items():
    if mode == "missing" and r.startswith("PTCTF"):
        continue
    for c in cks:
        make(r, c, ev, r.startswith("PTCTF") and mode != "nomove")
    (ev / f"run_status_{r}.json").write_text(json.dumps({"train_finished_utc": "2026-12-09T05:00:00Z", "eval_utc": "2026-12-09T06:00:00Z"}))
(DS / "decoder").mkdir(exist_ok=True)
(DS / "decoder" / "vdecode.json").write_text(json.dumps({"passed": False, "utc": "2026-12-09T01:10:00Z"}))
(DS / "decoder" / "vdecode_v2.json").write_text(json.dumps({"passed": True, "utc": "2026-12-09T01:58:00Z"}))
if PAIR is not None:
    PAIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(11)
    for r in ("PTC_multi", "PTC_single"):
        for c in rows[r]:
            make(r, c, PAIR, True)
