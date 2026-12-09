"""PT-C on other datasets, PhyWorld part: the checks around PW-patch's code for the new seeds 2 and 3 on host2 (design
results/lab/design/20261208_ptc_other_datasets/design.md 2, 3, 6, 12.2.3; Coder 2026-12-08). PW-patch's passed files are imported, never changed.

  vtoken-pick  the V-token sample (12.2.3): eval videos ID 0-7 and fast 0-7 (pw_common.sample_eval_videos with 8 per group, the first two groups), frames
               0, 8, 16, 24 of each -> 64 frames (64, 196, 384) float16 from PW_STORE/eval_tokens.npy, with the video numbers, frames and the source file's
               sha256. Run on host2 (the host's new tokens) and on host4 (PW-patch's tokens; Hardware copies the file to host2).
  vtoken       host sample against host4's sample: per frame the relative error ||a - b|| / ||b|| (float32 of the float16 cells); passed when the largest
               is <= 1e-2 (design 6 V-token). The largest absolute cell difference is recorded beside it.
  stats        PW-patch's statistics (design 3: "표준화 통계: PW-patch 의 통계"): the host's token_stats.npz (made by pw_tokens.py) is moved to
               token_stats_host.npz and host4's copy is put in its place as token_stats.npz, after its sha256 is found equal to the stats sha256 in the
               reference config (PW-patch PT-C seed 0). The largest relative difference of token_mean and token_std (host vs host4) is recorded. Run once
               (a store whose token_stats_host.npz exists is checked only).
  vrecipe      a new run's config.json against PW-patch PT-C seed 0's (design 6 V-recipe): only seed, shared_tensors_sha256, start_checks, started_utc,
               tokens and device may differ (the keys in which PW-patch's seeds 0 and 1 differed, and the card); kind PT, arm C; the statistics' sha256 in
               tokens.stats equals the reference's; the start check passed; code_sha256 equal.
  vrepro       DINO-WM step 60,000 re-evaluated on the host (run_stage0.sh's pw_dino.py, pw_stage0_v2.py) against PW-patch's (host4's stage0_v2.json):
               the one-step velocity of ID and fast, |host - host4| <= 0.02 (design 6 V-repro); the stored October values (pw_stage0.STORED) beside it.
Each writes a json with "passed"; exit 0 when passed, 3 when not. Nothing but the paths and pass marks is printed.
usage: python results/ptc_other/po_pw.py vtoken-pick --out F | vtoken --host F --ref F --out F | stats --ref-stats F --ref-config F --out F
       | vrecipe --run DIR --ref-config F --out F | vrepro --host F --ref F --out F
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PW_CODE = Path(os.environ.get("PO_PW_CODE") or HERE.parent / "pw_patch")
sys.path.insert(0, str(PW_CODE))

FRAMES = (0, 8, 16, 24)          # 12.2.3
PER_GROUP = 8                    # ID 0-7 and fast 0-7
REL_MAX = 1e-2                   # design 6 V-token
VEL_MAX = 0.02                   # design 6 V-repro (velocity)
RECIPE_MAY_DIFFER = {"seed", "shared_tensors_sha256", "start_checks", "started_utc", "tokens", "device"}
DESIGN = "results/lab/design/20261208_ptc_other_datasets/design.md"


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def write(path, rec):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(rec, indent=1, ensure_ascii=False) + "\n")
    os.replace(tmp, path)
    print(f"{path}: passed {rec.get('passed')}", flush=True)
    return 0 if rec.get("passed") else 3


def sample_videos(params):
    import pw_common as P
    v = P.sample_eval_videos(params, per_group=PER_GROUP)
    return {"ID": v[:PER_GROUP], "fast": v[PER_GROUP:2 * PER_GROUP]}


def cmd_pick(a):
    import pw_common as P
    src = Path(a.tokens or P.STORE / "eval_tokens.npy")
    params = np.load(P.h5("eval").with_suffix(".npz"))["params"]
    vids = sample_videos(params)
    tok = np.load(src, mmap_mode="r")
    rows, cells = [], []
    for g in ("ID", "fast"):
        for v in vids[g]:
            for t in FRAMES:
                rows.append((g, int(v), t))
                cells.append(np.asarray(tok[v, t], dtype=np.float16))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(out) + ".tmp.npz", tokens=np.stack(cells), group=np.array([r[0] for r in rows]), video=np.array([r[1] for r in rows]),
             frame=np.array([r[2] for r in rows]))
    os.replace(str(out) + ".tmp.npz", out)
    rec = {"what": "V-token sample (design 12.2.3): ID and fast eval videos 0-7, frames 0, 8, 16, 24", "source": str(src.resolve()),
           "source_bytes": src.stat().st_size, "source_sha256": None if a.no_sha else sha256(src), "videos": vids, "frames": list(FRAMES),
           "sample": str(out), "sample_sha256": sha256(out), "host": os.uname().nodename, "utc": now(), "passed": True}
    return write(out.with_suffix(".json"), rec)


def cmd_vtoken(a):
    h, r = np.load(a.host), np.load(a.ref)
    same = all(np.array_equal(h[k], r[k]) for k in ("group", "video", "frame"))
    rec = {"rule": f"per frame ||host - host4|| / ||host4|| <= {REL_MAX} (float32 of the float16 cells; design 6 V-token)", "host": str(a.host),
           "host_sha256": sha256(a.host), "ref": str(a.ref), "ref_sha256": sha256(a.ref), "same_frames": bool(same), "utc": now()}
    if not same or h["tokens"].shape != r["tokens"].shape:
        rec["passed"] = False
        rec["error"] = "the two samples do not hold the same videos and frames"
        return write(a.out, rec)
    x, y = h["tokens"].astype(np.float32), r["tokens"].astype(np.float32)
    rel = np.linalg.norm((x - y).reshape(len(x), -1), axis=1) / np.linalg.norm(y.reshape(len(y), -1), axis=1)
    i = int(rel.argmax())
    rec.update({"frames": int(len(x)), "rel_max": float(rel.max()), "rel_mean": float(rel.mean()), "rel_max_at": {"group": str(h["group"][i]),
                "video": int(h["video"][i]), "frame": int(h["frame"][i])}, "abs_max": float(np.abs(x - y).max()), "bit_equal_frames": int(sum(np.array_equal(h["tokens"][j], r["tokens"][j]) for j in range(len(x)))),
                "per_group_rel_max": {g: float(rel[h["group"] == g].max()) for g in ("ID", "fast")}})
    rec["passed"] = bool(np.isfinite(rel).all() and rel.max() <= REL_MAX)
    return write(a.out, rec)


def cmd_stats(a):
    import pw_common as P
    store = Path(a.store or P.STORE)
    cur, host = store / "token_stats.npz", store / "token_stats_host.npz"
    ref_sha = json.load(open(a.ref_config))["tokens"]["stats"]["sha256"]
    rec = {"rule": "design 3: PW-patch's statistics; host4's token_stats.npz in place of the host's (kept as token_stats_host.npz)", "store": str(store),
           "ref_config": str(a.ref_config), "ref_stats_sha256": ref_sha, "utc": now()}
    if not host.exists():
        if sha256(a.ref_stats) != ref_sha:
            rec.update(passed=False, error=f"{a.ref_stats} sha256 differs from the reference config's stats sha256")
            return write(a.out, rec)
        os.replace(cur, host)
        shutil.copyfile(a.ref_stats, str(cur) + ".tmp")
        os.replace(str(cur) + ".tmp", cur)
    s_cur, s_host = sha256(cur), sha256(host)
    hs, rs = np.load(host), np.load(cur)
    diff = {}
    for k in ("token_mean", "token_std", "mean_mean", "mean_std"):
        if k in hs and k in rs:
            diff[k] = float(np.max(np.abs(hs[k] - rs[k]) / np.maximum(np.abs(rs[k]), 1e-12)))
    rec.update({"token_stats_sha256": s_cur, "token_stats_host_sha256": s_host, "host_vs_host4_rel_max": diff, "passed": s_cur == ref_sha})
    return write(a.out, rec)


def cmd_vrecipe(a):
    run = Path(a.run)
    c, r = json.load(open(run / "config.json")), json.load(open(a.ref_config))
    differ = sorted(k for k in set(c) | set(r) if c.get(k) != r.get(k))
    bad = [k for k in differ if k not in RECIPE_MAY_DIFFER]
    stats_ok = (c.get("tokens") or {}).get("stats", {}).get("sha256") == r["tokens"]["stats"]["sha256"]
    rec = {"rule": "design 6 V-recipe: only " + ", ".join(sorted(RECIPE_MAY_DIFFER)) + " differ from PW-patch PT-C seed 0; stats sha256 equal; start check passed",
           "run": str(run.resolve()), "config_sha256": sha256(run / "config.json"), "ref_config": str(a.ref_config), "ref_config_sha256": sha256(a.ref_config),
           "keys_differing": differ, "not_allowed": bad, "kind_arm": [c.get("kind"), c.get("arm")], "seed": c.get("seed"), "stats_sha256_equal": stats_ok,
           "start_check_passed": bool((c.get("start_checks") or {}).get("passed")), "utc": now()}
    rec["passed"] = bool(not bad and c.get("kind") == "PT" and c.get("arm") == "C" and stats_ok and rec["start_check_passed"])
    return write(a.out, rec)


def cmd_vrepro(a):
    import pw_stage0 as S0
    h, r = json.load(open(a.host)), json.load(open(a.ref))
    rec = {"rule": f"DINO-WM step 60,000 one step, |host - host4| <= {VEL_MAX} for ID and fast (design 6 V-repro)", "host": str(a.host), "host_sha256": sha256(a.host),
           "ref": str(a.ref), "ref_sha256": sha256(a.ref), "utc": now()}
    try:
        hs, rs = h["DINO-WM"]["60000"]["summary"], r["DINO-WM"]["60000"]["summary"]
    except (KeyError, TypeError):
        rec.update(passed=False, error="no DINO-WM step 60000 summary in one of the files")
        return write(a.out, rec)
    rows = {}
    for g in ("ID", "fast"):
        x, y = hs[g]["onestep"], rs[g]["onestep"]
        rows[g] = {"host": x, "host4": y, "diff": abs(x - y) if np.isfinite(x) and np.isfinite(y) else None, "october": S0.STORED[f"ref_{g}"],
                   "diff_october": abs(x - S0.STORED[f"ref_{g}"]) if np.isfinite(x) else None}
    rec["one_step"] = rows
    rec["max_diff"] = max((v["diff"] for v in rows.values() if v["diff"] is not None), default=None)
    rec["passed"] = bool(all(v["diff"] is not None and v["diff"] <= VEL_MAX for v in rows.values()))
    return write(a.out, rec)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("vtoken-pick")
    p.add_argument("--out", required=True)
    p.add_argument("--tokens", default=None, help="eval_tokens.npy (default PW_STORE/eval_tokens.npy)")
    p.add_argument("--no_sha", action="store_true", help="tests: no sha256 of the token file")
    p = sub.add_parser("vtoken")
    p.add_argument("--host", required=True)
    p.add_argument("--ref", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("stats")
    p.add_argument("--ref-stats", dest="ref_stats", required=True)
    p.add_argument("--ref-config", dest="ref_config", required=True)
    p.add_argument("--store", default=None)
    p.add_argument("--out", required=True)
    p = sub.add_parser("vrecipe")
    p.add_argument("--run", required=True)
    p.add_argument("--ref-config", dest="ref_config", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("vrepro")
    p.add_argument("--host", required=True)
    p.add_argument("--ref", required=True)
    p.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return {"vtoken-pick": cmd_pick, "vtoken": cmd_vtoken, "stats": cmd_stats, "vrecipe": cmd_vrecipe, "vrepro": cmd_vrepro}[a.command](a)


if __name__ == "__main__":
    sys.exit(main())
