"""The measurement decoder of water_sim (multi-amount design results/lab/design/20261209_multi_amount/design.md 1.4, 4.1, 19.2; Lab 2026-12-09; Coder2).
dino_wm env, cwd thread0-clothsize with repro/env.sh sourced, GPU (CPU for tests).

The sand decoder's two steps, imported unchanged and pointed at water_sim:
  cache   sand_sim/sand_prep.cmd_dec (SHA256SUMS_sand_prep): the seven splits <MA_RAW>/<a>_dec, model frames raw 0, 5, .., 60 -> <MA_STORE>/dec/
          dec_tokens.npy, dec_frames.npy, index.json, DEC_DONE. Added here: every split is a water split (the records carry n_pour) with --n_dec episodes
          (150, design 1.4 S) of 65 frames and (64, 3) actions.
  train   multi_amount/sand_decoder.main (SHA256SUMS_sand_decoder 2828f834): one decoder, lc6p_decoder's recipe, 40,000 steps of batch 64, amounts drawn
          uniformly. Added here: the cache must hold only <a>_dec episodes, each with the amount of its split, from seven water splits. train.json says water_sim
          and gains "utc" (the end of training; ma_eval_v2 reads it) and this file's sha256.
Paths (ma_eval_v2's, never the SAND_* variables): MA_RAW (<root>/data_ssd/water_sim), MA_STORE (<root>/data_ssd/water_sim_train), MA_TRAIN
(<root>/train_runs/multi_amount); the decoder is <MA_TRAIN>/water_decoder/decoder.pt. Nothing is overwritten.
usage: python results/multi_amount/water_decoder.py cache [--workers 8] [--device cuda] [--n_dec 150]
       python results/multi_amount/water_decoder.py train [--resume] [--workers 6] [--device cuda]   (further arguments go to sand_decoder)
"""
import argparse
import json
import os
import sys
import time
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("LP_ROOT") or os.environ.get("DINO_WORK") or HERE.parents[1])
RAW = Path(os.environ.get("MA_RAW") or ROOT / "data_ssd" / "water_sim")
STORE = Path(os.environ.get("MA_STORE") or ROOT / "data_ssd" / "water_sim_train")
TRAIN = Path(os.environ.get("MA_TRAIN") or ROOT / "train_runs" / "multi_amount")
OUT = TRAIN / "water_decoder"
SPLITS = tuple(f"{a}_dec" for a in ("a050", "a075", "a100", "a125", "a150", "a200", "a300"))
T_RAW, N_ACT = 65, 64


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def amount_of(split):
    return int(split.split("_")[0][1:]) / 100


def check_splits(raw, n_dec):
    """the seven water decoder splits as gen_water + merge_meta make them"""
    import torch
    for split in SPLITS:
        p = Path(raw) / split / "metadata.pt"
        if not p.exists():
            raise SystemExit(f"{p} is missing")
        recs = torch.load(p, map_location="cpu", weights_only=True)
        if len(recs) != n_dec:
            raise SystemExit(f"{split}: {len(recs)} episodes, {n_dec} expected")
        for r in recs:
            if "n_pour" not in r:
                raise SystemExit(f"{split}: not a water_sim split (no n_pour)")
            if int(r["length"]) != T_RAW or tuple(r["actions"].shape) != (N_ACT, 3) or abs(float(r["amount"]) - amount_of(split)) > 1e-9:
                raise SystemExit(f"{split}/{r['video_path']}: not a 65-frame episode of amount {amount_of(split)} with (64, 3) actions")


def cmd_cache(rest):
    ap = argparse.ArgumentParser(prog="water_decoder.py cache", allow_abbrev=False)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n_dec", type=int, default=150)
    ap.add_argument("--max_eps", type=int, default=0, help="tests")
    a = ap.parse_args(rest)
    check_splits(RAW, a.n_dec)
    sys.path.insert(0, str(ROOT / "results" / "sand_sim"))
    import sand_prep as SP
    SP.RAW, SP.STORE = RAW, STORE
    return SP.cmd_dec(a)


def check_cache(store):
    """only decoder-split episodes of water_sim"""
    d = Path(store) / "dec"
    if not (d / "DEC_DONE").exists():
        raise SystemExit(f"{d}: no DEC_DONE (the cache is not finished)")
    idx = json.load(open(d / "index.json"))
    for e in idx["episodes"]:
        if e["split"] not in SPLITS or abs(float(e["amount"]) - amount_of(e["split"])) > 1e-9:
            raise SystemExit(f"{d}: {e['split']}/{e['name']} (amount {e['amount']}) is not a decoder-split episode of its amount")
    made = idx.get("metadata_sha256", {})
    if sorted(made) != sorted(SPLITS):
        raise SystemExit(f"{d}: the cache was not made from the seven decoder splits")
    # sand_sim has splits of the same names: when the raw splits are on this host, the cache must be theirs and they must be water
    if (RAW / SPLITS[0] / "metadata.pt").exists():
        import sand_prep as SP
        import torch
        for s in SPLITS:
            if SP.sha256(RAW / s / "metadata.pt") != made[s]:
                raise SystemExit(f"{d}: made from another {s} than {RAW / s}")
        if "n_pour" not in torch.load(RAW / SPLITS[0] / "metadata.pt", map_location="cpu", weights_only=True)[0]:
            raise SystemExit(f"{RAW}: not water_sim (no n_pour)")
        return "checked against the raw splits"
    if "sand" in str(d.resolve()).lower():
        raise SystemExit(f"{d}: a sand_sim folder")
    return "the raw splits are not on this host"


def cmd_train(rest):
    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(ROOT / "results" / "sand_sim"))
    note = check_cache(STORE)
    print(f"water decoder cache {STORE / 'dec'}: {note}", flush=True)
    import sand_decoder as SD
    P0 = SD.P
    view = types.SimpleNamespace(**vars(P0))

    def write_json(path, obj):
        if Path(path).name == "train.json":
            obj = {**obj, "what": "water_sim measurement decoder (design 4.1, 19.2)", "env": "water", "utc": utc(), "cache_check": note,
                   "code_sha256": {**obj["code_sha256"], "water_decoder.py": P0.sha256(__file__)}}
        return P0.write_json(path, obj)

    view.write_json = write_json
    SD.P = view
    return SD.main(["--store", str(STORE), "--out", str(OUT)] + list(rest))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ("cache", "train"):
        raise SystemExit("usage: water_decoder.py cache|train [...]")
    if any(x == "--store" or x.startswith("--store=") for x in argv):
        raise SystemExit("--store: set MA_STORE")
    return {"cache": cmd_cache, "train": cmd_train}[argv[0]](argv[1:])


if __name__ == "__main__":
    sys.exit(main())
