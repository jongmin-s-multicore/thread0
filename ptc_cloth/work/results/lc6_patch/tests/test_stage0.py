"""Tests of the LC6-patch Stage 0 code (Coder 2026-11-30). dino_wm env, CPU; made-up tokens and pixel counts (no result value is read or printed).
  1. lc6p_decoder.Batches: the sizes are drawn uniformly, frames uniformly within the size; the same seed gives the same plan.
  2. lc6p_decoder.Frames on a made-up cache index and evaluation-token index: D_p learns every training-list episode and the out-of-range episodes with n mod 2 = 1 - p
     only; no nine/<size> test episode; the 2.48x partner sets count as a248.
  3. lc6p_stats.stats on a made-up float16 cache = numpy float64 over the same values (1e-12 relative), the mean-token statistics too.
  4. lc6p_stage0 on made-up arrays: rollout = real and one step = real with E1 0.4 -> V-ref passes (ten run-checkpoints); the own reading = the shared one -> V-bridge-D
     passes; an in-range set read at 0.8 -> V-read-D fails and the stop rule fires; a rollout of 1.3 x the real pixels in the middle sizes -> V-ref fails at G2.
  CUDA_VISIBLE_DEVICES= python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python -I results/lc6_patch/tests/test_stage0.py
"""
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("LP_ROOT") or os.environ.get("DINO_WORK") or HERE.parents[2])
TD = Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR") or str(ROOT / "runs")))
os.environ["LC6P_CACHE"], os.environ["LC6P_EVTOK"], os.environ["LC6P_STATS"] = str(TD / "cache"), str(TD / "evtok"), str(TD / "stats.npz")
sys.path.insert(0, str(HERE.parent))
import lc6p_common as P  # noqa: E402
import lc6p_decoder as D  # noqa: E402
import lc6p_stats as ST  # noqa: E402

FAILS, N = [], [0]


def check(name, cond, detail=""):
    N[0] += 1
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail else ""), flush=True)
    if not cond:
        FAILS.append(name)


class FakeFrames:
    def __init__(self):
        self.by_size = {"a": [(0, i, 0, 0) for i in range(10)], "b": [(0, 100 + i, 0, 0) for i in range(1000)], "c": [(1, 7, 0, 0)]}
        self.sizes = sorted(self.by_size)


def run():
    f = FakeFrames()
    plan = list(D.Batches(f, 64, 600, [0, 0]).plan())
    items = [it for b in plan for it in b]
    per = {s: sum(1 for it in items if it in f.by_size[s]) for s in f.sizes}
    again = list(D.Batches(f, 64, 600, [0, 0]).plan())
    check("Batches: each of three sizes about one third of the draws despite 10 / 1000 / 1 frames; the same seed gives the same plan",
          all(abs(v / len(items) - 1 / 3) < 0.02 for v in per.values()) and plan == again, str({k: round(v / len(items), 3) for k, v in per.items()}))
    # made-up indexes: 2 training episodes per size from all9_train.json, out-of-range sets with numbers 0..5
    j = json.load(open(P.TRAIN_JSON))
    eps, off = [], 0
    seen = {}
    for e in j["episodes"]:
        if seen.get(e["split"], 0) < 2:
            seen[e["split"]] = seen.get(e["split"], 0) + 1
            eps.append({"split": e["split"], "size": e["split"].split("_")[0], "name": e["name"], "offset": off, "n_obs": 65})
            off += 65
    (TD / "cache").mkdir(parents=True)
    json.dump({"sets": {"train": {"episodes": eps}}}, open(TD / "cache" / "index.json", "w"))
    (TD / "evtok").mkdir()
    sets = {k: {"file": f"{k.replace('/', '__')}_tokens.npy", "names": [f"episode_{i:05d}.mp4" for i in range(6)], "numbers": list(range(6))} for k in P.L.SETS}
    json.dump({"sets": sets}, open(TD / "evtok" / "index.json", "w"))
    ok = True
    for p in (0, 1):
        fr = D.Frames(p)
        oor = [x for x in fr.learned if x["source"] in P.L.OOR_FIT]
        ok &= all(int(x["name"][8:13]) % 2 == 1 - p for x in oor) and len(oor) == 3 * len(P.L.OOR_FIT)
        ok &= not any(x["source"].startswith("nine/") or x["source"] == "bn1/a026" for x in fr.learned)
        ok &= len([x for x in fr.learned if x["source"] not in P.L.OOR_FIT]) == len(eps)
        ok &= sum(1 for x in fr.learned if x["source"] in ("pr350/a248", "pr420/a248") and x["size"] == "a248") == 6
        ok &= set(fr.sizes) == set(P.SIZES14)
    check("Frames: every training episode, out-of-range episodes of parity 1 - p only, no test set, partner sets as a248, the 14 sizes", ok)
    rng = np.random.default_rng(0)
    tok = (rng.normal(size=(40, P.N_PATCH, P.VIS)) * 3 + 1).astype(np.float16)
    np.save(TD / "cache" / "train_tokens.npy", tok)
    ST.main(["stats", "--chunk", "7"])
    s = P.load_stats()
    x = tok.astype(np.float64).reshape(-1, P.VIS)
    import torch
    mt = P.mean_token(torch.from_numpy(tok)).numpy().astype(np.float64)          # the defined expression (torch float32 mean)
    check("stats: float64 mean and population std of the tokens and of the mean tokens (1e-12 relative)",
          np.allclose(s["token_mean"], x.mean(0), rtol=1e-12, atol=0) and np.allclose(s["token_std"], x.std(0), rtol=1e-10, atol=0)
          and np.allclose(s["mean_mean"], mt.mean(0), rtol=1e-12, atol=1e-15) and np.allclose(s["mean_std"], mt.std(0), rtol=1e-9, atol=1e-12))
    import lc6p_stage0 as S0
    counts = dict(np.load(P.COUNTS, allow_pickle=False))
    labs = [f"all9lr_s{sd}_e{k}" for sd in (1, 2) for k in range(26, 31)]

    def make(dirn, roll_factor=1.0, vread_factor=None):
        st = Path(dirn)
        st.mkdir(parents=True)
        arr, vr, vj = {}, {}, {"in_range_all_pass": True, "in_range_failing": [], "sets": {}}
        for key in P.L.SETS:
            real = np.asarray(counts[f"px/{key}"], np.float64)
            n = len(real)
            arr[f"px/real/{key}"] = real
            arr[f"z1/copy/{key}"] = np.full((n, 13), 1.0)
            vf = vread_factor if (vread_factor and key == "nine/a080") else 1.0
            vr[f"px_pair/{key}"] = real * vf
            vj["sets"][key] = {"P_EncDec": {"D0": vf, "D1": vf, "pair": vf}, "in_band": {"D0": 0.9 <= vf <= 1.1, "D1": 0.9 <= vf <= 1.1, "pair": 0.9 <= vf <= 1.1}}
            rf = roll_factor if key in ("nine/a060", "nine/ind") else 1.0
            for lab in labs:
                for q, fac in (("roll_shared", rf), ("one_shared", 1.0), ("roll_own", rf), ("one_own", 1.0)):
                    a_ = real * fac
                    a_[:, :4] = np.nan
                    arr[f"px/{q}/{lab}/{key}"] = a_
                arr[f"px/recon_own/{lab}/{key}"] = real * vf
                z1 = np.full((n, 13), np.nan)
                z1[:, 4:] = 0.4
                arr[f"z1/{lab}/{key}"] = z1
        if vread_factor:
            vj["in_range_all_pass"], vj["in_range_failing"] = False, ["nine/a080"]
        np.savez(st / "dino_c4.npz", **arr)
        np.savez(st / "vread.npz", **vr)
        json.dump(vj, open(st / "vread.json", "w"))
        json.dump({"models": {l: ["x", 0] for l in labs}, "checkpoints": {l: {"equal_lc": True} for l in labs},
                   "checks": {"zreal_vs_lc": {}, "encode_obs_vs_evaltok": {"x": 0.0}}}, open(st / "dino_c4.json", "w"))
        S0.main(["--stage0", str(st)])
        return json.load(open(st / "stage0.json"))

    o = make(TD / "s1")
    check("Stage 0 report: rollout = real, E1 0.4 -> V-ref passes (10, G1-G3); own = shared -> V-bridge-D passes; no stop",
          o["V-ref"]["passed"] and o["V-ref"]["run_checkpoints"] == 10 and o["V-bridge-D"]["passed"] and not o["stop"]["stop"])
    o2 = make(TD / "s2", vread_factor=0.8)
    check("an in-range set read at 0.8 -> V-read-D fails, V-ref fails at G1, the stop rule fires", o2["stop"]["stop"] and not o2["V-read-D"]["in_range_all_pass"]
          and not o2["V-ref"]["G1_all"])
    o3 = make(TD / "s3", roll_factor=1.3)
    check("a rollout 1.3 x the real pixels at 0.60x and 1.0x -> V-ref fails at G2 (G1, G3 hold), stop", not o3["V-ref"]["G2_all"] and o3["V-ref"]["G1_all"]
          and o3["V-ref"]["G3_all"] and o3["stop"]["stop"])
    try:
        S0.main(["--stage0", str(TD / "s1")])
        again = False
    except SystemExit as e:
        again = "never overwritten" in str(e)
    check("the report never overwrites", again)


def main():
    try:
        run()
    finally:
        shutil.rmtree(TD, ignore_errors=True)
    print(f"{N[0] - len(FAILS)}/{N[0]} ok" + (f"; FAILED: {FAILS}" if FAILS else ""), flush=True)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
