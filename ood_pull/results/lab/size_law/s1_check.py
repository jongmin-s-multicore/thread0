#!/usr/bin/env python3
"""S1 of the size conservation law test: the checks of the test data (design results/lab/design/20261119_size_conservation_law/design.md 6, 9.1 "test data (100 episode) 에서 S0f 를 다시 본다", 10;
Engineer's criteria "S1: test data"). Reads the output of gen_ladder.py (<root>/<size>_test_n<k>, merged) and values/rungs.json, writes values/s1.json: values and pass flags only, no verdict sentence.
  count     every expected split has 100 episodes (metadata.pt), none was left out (.status.json "exhausted"), the numbers of redrawn episodes (n_attempts > 1) are written
  pairs     for every index of every size that has n1 and n3: the raw frame 0 (.frame0 PNG) is the same pixel for pixel (max abs difference 0), x0, reset seed, cloth dimensions and n_attempts are
            the same, the noise scales are 1 and 3, the action seeds differ (the Engineer reads this result). px3_raw (the cloth pixel count of frame 3 of the raw render) is written as a value
            (px3_raw and px3_raw_diff per pair, px3_raw_differ per size) and is not a condition: design 6 defines a pair by the same first state (raw frame 0), and a pair that differs by one
            pixel at frame 3 is still a pair (revision 2026-11-20, Lab [635b11]; the first version of s1.json is kept as s1_first.json).
  seeds     every episode seed is inside the new range (50,000,000 - 60,999,999) and not one of the seeds stored in cloth_sim or in the action-OOD data (gen_ladder.check_seeds on the stored metadata)
  S0f       Enc -> Dec of the Real frames of every split like Stage 0 (stage0_check.py: P(k), k = 1-12, and the ratio of the sums; sum 0.90-1.10, every step 0.85-1.15): a ladder rung that fails S0f on its n1
            test split is dropped (rungs_after_s1), a rung whose n3 fails keeps n1 (n3_usable_after_s1). The sizes of the training range (a026, ind, a248) are the reference rows, nothing is dropped.
The file format (65 frames of 512x512, keys) is checked by verify_dataset.py in run_law_s1_check.sh (its json is named in --verify and its "problems" are copied).
usage: python s1_check.py --root $DATASET_DIR/cloth_sim_ladder --rungs values/rungs.json --stage0 values/stage0.json --out values/s1.json [--verify s1/verify.json] [--device cuda] [--n 100]
       [--sizes a020,a015,...]   (the sizes to check; default: the rungs of rungs.json and the three of the training range)
       [--revision_note TEXT --first_json values/s1_first.json]   (a new version of an earlier s1.json: the reason and the first version are written into "revision")"""
import argparse
import hashlib
import json
import os
import sys
import time

import cv2
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.environ["DINO_WORK"] + "/thread0/repro/cloth_sim")
import stage0_check as S0  # noqa: E402


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def px3_diff(a, b):
    """px3_raw of the n3 episode minus that of the n1 episode (None when one of them is not a number)"""
    try:
        return int(b) - int(a)
    except (TypeError, ValueError):
        return None


def pair_check(root, size, n):
    m1 = S0.read_meta(root, f"{size}_test_n1")
    m3 = S0.read_meta(root, f"{size}_test_n3")
    rows, ok = [], len(m1) == len(m3) == n
    for i, (a, b) in enumerate(zip(m1, m3)):
        p1 = cv2.imread(os.path.join(root, f"{size}_test_n1", ".frame0", f"episode_{i:05d}.png"), cv2.IMREAD_COLOR)
        p3 = cv2.imread(os.path.join(root, f"{size}_test_n3", ".frame0", f"episode_{i:05d}.png"), cv2.IMREAD_COLOR)
        d = int(np.abs(p1.astype(int) - p3.astype(int)).max()) if (p1 is not None and p3 is not None and p1.shape == p3.shape) else -1
        r = {"i": i, "frame0_raw_max_abs_diff": d, "px3_raw": [a["px3_raw"], b["px3_raw"]], "px3_raw_equal": a["px3_raw"] == b["px3_raw"], "px3_raw_diff": px3_diff(a["px3_raw"], b["px3_raw"]),
             "x0_equal": a["x0"] == b["x0"], "seed_equal": a["seed"] == b["seed"],
             "cloth_dim_equal": (a["cloth_dimx"], a["cloth_dimy"]) == (b["cloth_dimx"], b["cloth_dimy"]), "n_attempts_equal": a["n_attempts"] == b["n_attempts"],
             "noise_scales": [a["noise_scale"], b["noise_scale"]], "action_seeds_differ": a["action_seed"] != b["action_seed"]}
        r["pass"] = bool(d == 0 and r["x0_equal"] and r["seed_equal"] and r["cloth_dim_equal"] and r["n_attempts_equal"] and r["noise_scales"] == [1.0, 3.0] and r["action_seeds_differ"])  # px3_raw is a value, not a condition
        ok &= r["pass"]
        rows.append(r)
    differ = [r for r in rows if not r["px3_raw_equal"]]
    return {"pairs": len(rows), "pairs_passed": int(sum(r["pass"] for r in rows)), "max_raw_frame0_diff": max([r["frame0_raw_max_abs_diff"] for r in rows] or [None]), "failed_indices": [r["i"] for r in rows if not r["pass"]],
            "px3_raw_differ": {"pairs": len(differ), "indices": [r["i"] for r in differ], "max_abs_diff": max([abs(r["px3_raw_diff"]) for r in differ if r["px3_raw_diff"] is not None] or [None]),
                               "values": [{"i": r["i"], "px3_raw": r["px3_raw"], "diff": r["px3_raw_diff"]} for r in differ]},
            "rule": "pass: raw frame 0 identical, x0, reset seed, cloth dimensions and n_attempts equal, noise scales 1 and 3, action seeds differ. px3_raw is a value (design 6).", "pass": bool(ok)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default=os.environ.get("DATASET_DIR", os.environ["DINO_WORK"] + "/data") + "/cloth_sim_ladder")
    ap.add_argument("--rungs", required=True)
    ap.add_argument("--stage0", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--verify", default="")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--sizes", default="")
    ap.add_argument("--checkpoint", default="train_cloth_sim_h1f5:15")
    ap.add_argument("--revision_note", default="", help="why this s1.json replaces an earlier one (written into \"revision\")")
    ap.add_argument("--first_json", default="", help="the earlier s1.json that is kept (its sha256 and its script_sha256 are written into \"revision\")")
    args = ap.parse_args(argv)
    S0.setup_imports()
    import cloth_env_ladder as L
    import gen_ladder as G
    t0 = time.time()
    rungs = json.load(open(args.rungs))
    stage0 = json.load(open(args.stage0))
    chosen = {"small": rungs["small"]["rungs"], "large": rungs["large"]["rungs"]}
    ladder = chosen["small"] + chosen["large"]
    sizes = [x for x in args.sizes.split(",") if x] or ladder + list(L.BASELINE)
    n3_expected = {r: bool(rungs[side]["n3_usable"].get(r)) for side in ("small", "large") for r in chosen[side]}
    name, epoch = args.checkpoint.split(":")
    model, cfg, ckpt_path = S0.load_enc_dec(name, int(epoch), args.device)
    doc = {"made_by": "s1_check.py", "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "script_sha256": sha256(__file__), "root": args.root, "n": args.n,
           "rungs_file": args.rungs, "rungs_file_sha256": sha256(args.rungs), "stage0_file": args.stage0, "stage0_file_sha256": sha256(args.stage0), "sizes": sizes, "chosen_rungs": chosen,
           "environment": {"torch": torch.__version__, "device": args.device, "gpu_name": torch.cuda.get_device_name(0) if args.device.startswith("cuda") else "cpu"},
           "checkpoint": {"name": name, "epoch": int(epoch), "path": ckpt_path, "sha256": sha256(ckpt_path)}, "thresholds": S0.THRESH, "sizes_detail": {}}
    ks_of = {s: (1, 3) if (s in L.BASELINE or n3_expected.get(s)) else (1,) for s in sizes}
    # seeds: the stored seeds of the splits against the seeds of the existing data and the new range
    units = G.parse_units(",".join(f"{s}:test:{args.n}:{'+'.join(str(k) for k in ks_of[s])}" for s in sizes))
    seeds = G.check_seeds(args.root, units)
    doc["seeds"] = {**seeds, "pass": bool(G.overlap_of(seeds) == 0 and seeds["new_seeds_stored_outside_the_new_range"] == 0)}
    for s in sizes:
        d = {"ks": list(ks_of[s]), "splits": {}}
        for k in ks_of[s]:
            sp = L.split_name(s, "test", k)
            meta = S0.read_meta(args.root, sp)
            st = S0.read_status(args.root, sp)
            redrawn = int(sum(1 for r in meta if r["n_attempts"] > 1))
            d["splits"][f"n{k}"] = {"split": sp, "episodes": len(meta), "expected": args.n, "exhausted": len(st.get("exhausted", {})), "redrawn_episodes": redrawn, "episodes_with_gap_after": st.get("episodes_after_the_first_gap", []),
                                    "count_pass": bool(len(meta) == args.n and not st.get("exhausted") and not st.get("episodes_after_the_first_gap"))}
        d["pairs"] = pair_check(args.root, s, args.n) if len(ks_of[s]) == 2 else None
        # S0f again on the test data
        for k in ks_of[s]:
            sp = d["splits"][f"n{k}"]["split"]
            real, rec, allpx, names = S0.real_and_recon(model, cfg, args.root, sp, args.device, 0)
            d["splits"][f"n{k}"]["s0f"] = S0.s0f_result(real, rec)
            d["splits"][f"n{k}"]["min_real_px_224_all_frames"] = float(min(float(np.min(x)) for x in allpx))
        doc["sizes_detail"][s] = d
        print(f"{s}: " + ", ".join(f"n{k} {d['splits'][f'n{k}']['episodes']} eps S0f {'ok' if d['splits'][f'n{k}']['s0f']['pass'] else 'FAIL'} ({d['splits'][f'n{k}']['s0f']['sum_ratio']:.3f})" for k in ks_of[s])
              + (f", pairs {d['pairs']['pairs_passed']}/{d['pairs']['pairs']}" if d["pairs"] else ""), flush=True)
    # rungs after S1
    after = {}
    for side in ("small", "large"):
        keep = [r for r in chosen[side] if doc["sizes_detail"][r]["splits"]["n1"]["s0f"]["pass"] and doc["sizes_detail"][r]["splits"]["n1"]["count_pass"]]
        after[side] = {"rungs": keep, "dropped_by_s1": [r for r in chosen[side] if r not in keep],
                       "n3_usable_after_s1": {r: bool(n3_expected[r] and "n3" in doc["sizes_detail"][r]["splits"] and doc["sizes_detail"][r]["splits"]["n3"]["s0f"]["pass"]
                                                    and doc["sizes_detail"][r]["splits"]["n3"]["count_pass"] and doc["sizes_detail"][r]["pairs"] and doc["sizes_detail"][r]["pairs"]["pass"]) for r in keep}}
    doc["rungs_after_s1"] = after
    doc["revision"] = None
    if args.revision_note or args.first_json:
        first = json.load(open(args.first_json)) if args.first_json else {}
        doc["revision"] = {"time_utc": doc["time_utc"], "note": args.revision_note, "first_version": ({"file": os.path.basename(args.first_json), "sha256": sha256(args.first_json), "time_utc": first.get("time_utc"),
                           "script_sha256": first.get("script_sha256")} if args.first_json else None), "changed": "pair rule: px3_raw is a value, not a condition (design 6)"}
    doc["verify"] = None
    if args.verify:
        v = json.load(open(args.verify))
        doc["verify"] = {"file": args.verify, "sha256": sha256(args.verify), "problems": v.get("problems", v.get("summary", {}).get("problems")), "pass": not (v.get("problems") or [])}
    doc["pass_flags"] = {"counts": all(sp["count_pass"] for d in doc["sizes_detail"].values() for sp in d["splits"].values()),
                         "pairs": all(d["pairs"]["pass"] for d in doc["sizes_detail"].values() if d["pairs"]), "seeds": doc["seeds"]["pass"], "format": None if doc["verify"] is None else doc["verify"]["pass"]}
    doc["seconds"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp = args.out + ".tmp"
    json.dump(doc, open(tmp, "w"), indent=1)
    os.replace(tmp, args.out)
    print("pass flags", doc["pass_flags"], "| rungs after S1:", {s: after[s]["rungs"] for s in after}, "->", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
