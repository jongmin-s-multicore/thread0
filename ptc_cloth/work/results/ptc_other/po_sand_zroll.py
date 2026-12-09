"""Push Sand: the rollout token error of PT-C sand and the baseline DINO-WM (Lab 2026-12-08, the user's question whether the rollout error went down; Coder2).
A narrative quantity added after the verdict values were seen; it gives no mark. dino_wm env, GPU (the card of the passed evaluation), cwd thread0-clothsize
with repro/env.sh sourced.

The passed po_sand_eval.py (SHA256SUMS_po_sand_eval 70b3e55c) is imported unchanged: baseline, episodes, frames_actions, GROUPS, the encoder, the PT-C model
build and the rollout calls are the evaluation's (no decoder, no pixel count). Everything is in PT-C's standardized token space (the sand statistics), per
episode and step, mean over the 196 tokens and 384 channels of the squared difference:
  zroll/<g> (n, 13)   (rollout - real)^2 at steps 4-12 (the rollout from the real frames 0-3 for PT-C, from the real frame 3 for DINO-WM); steps 0-3 NaN
  z1/<g>    (n, 13)   (one step - real)^2, steps 4-12 (the stored z1's quantity)
  copy1/<g> (n, 13)   (real k-1 - real k)^2, steps 1-12 (the stored z1/copy's quantity)
  copy3/<g> (n, 13)   (real frame 3 - real k)^2, steps 4-12 (a prediction that holds frame 3)
Check (eval): the stored evaluation npz of the same label (<PO_RUNS>/sand/eval/<label>.npz) has the same episodes, checkpoint and statistics sha256, and
z1 and copy1 recomputed here equal its z1 and z1/copy within a relative 1e-6 at every episode and step; else nothing is written, exit 3 (the same card,
batch size and path as the evaluation give the same numbers, which shows that the rollout here is the evaluation's).
report: <PO_RUNS>/sand/zroll/values.json: per row and group the mean over episodes of the steps 4-12 mean of zroll, z1 and copy3, zroll / copy3, per step
means of zroll; PT-C = the mean over e26..e30 per episode; the paired difference PT-C - DINO-WM of zroll per group with an episode bootstrap
(default_rng(0), 10,000, 95 %, ind drawn first, then ood).
Outputs are never overwritten. Nothing but paths, counts and the check result is printed.
usage: python results/ptc_other/po_sand_zroll.py eval --row PTC --run train_runs/ptc_other/PTC_sand_s0 --step 61170
       python results/ptc_other/po_sand_zroll.py eval --row DINOWM
       python results/ptc_other/po_sand_zroll.py report
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import po_sand_eval as SE  # noqa: E402  (passed, unchanged)

PS, ROOT, RUNS = SE.PS, SE.ROOT, SE.RUNS
TOL = 1e-6
K = 13
LABELS_PTC = [f"PTC_sand_s{{s}}_e{k}" for k in (26, 27, 28, 29, 30)]
DRAWS = 10_000


def rel_max(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if a.shape != b.shape or not np.array_equal(np.isnan(a), np.isnan(b)):
        return float("inf")
    m = ~np.isnan(a)
    return float(np.max(np.abs(a[m] - b[m]) / np.maximum(np.abs(b[m]), 1e-12))) if m.any() else 0.0


def cmd_eval(a):
    import torch
    torch.set_num_threads(a.threads)
    dev = torch.device(a.device)
    bm, bcfg, bck = SE.baseline(dev, a.epoch)
    if a.row == "PTC":
        import po_sand_train as PT
        PT.swap()
        sys.path.insert(0, str(ROOT / "results" / "lc6_patch"))
        import lc6p_train as TR
        sys.path.insert(0, str(ROOT / "results" / "lehami_cloth"))
        import lc_eval as LE
        run = Path(a.run)
        rcfg = json.load(open(run / "config.json"))
        model = TR.M.build(rcfg["kind"], rcfg["arm"], None)
        w = run / f"weights_step{a.step}.pt"
        model.load_state_dict(torch.load(w, map_location="cpu", weights_only=True), strict=True)
        model = model.to(dev).eval()
        P, enc, resize = PS.encoder(dev)
        label = f"PTC_sand_s{rcfg['seed']}_e{SE.KS[a.step]}"
        ck = {"path": str(w), "sha256": SE.sha256(w)}
    else:
        label, ck = "DINOWM_sand", {"path": str(bck), "sha256": SE.sha256(bck)}
    stored_path = RUNS / "sand" / "eval" / f"{label}.npz"
    stored = np.load(stored_path, allow_pickle=False)
    smeta = json.loads(str(stored["meta"]))
    st_path = PS.STORE / "token_stats.npz"
    if smeta["checkpoint"]["sha256"] != ck["sha256"] or smeta["statistics"]["sha256"] != SE.sha256(st_path):
        raise SystemExit(f"{stored_path}: another checkpoint or statistics file than here")
    n_eps = smeta["episodes_per_group"]
    out = SE.fresh(Path(a.out) if a.out else RUNS / "sand" / "zroll" / f"{label}.npz")
    s = np.load(st_path)
    mu = torch.as_tensor(s["token_mean"], dtype=torch.float32, device=dev)
    sd = torch.as_tensor(s["token_std"], dtype=torch.float32, device=dev)
    arr, check = {}, {"tol": TOL, "stored": str(stored_path), "stored_sha256": SE.sha256(stored_path), "rel_max": {}}
    t0 = time.time()
    for g, split in SE.GROUPS.items():
        base, idxs = SE.episodes(bcfg, split, n_eps)
        n = len(idxs)
        names = np.array([base.video_names[i] for i in idxs])
        if not np.array_equal(names, stored[f"episodes/{g}"]):
            raise SystemExit(f"{g}: the episodes differ from {stored_path}")
        R = {k: np.full((n, K), np.nan) for k in ("zroll", "z1", "copy1", "copy3")}
        for s0 in range(0, n, a.bs):
            ii = idxs[s0: s0 + a.bs]
            fa = [SE.frames_actions(base, i) for i in ii]
            vis = torch.stack([f[0] for f in fa])
            act = torch.stack([f[1] for f in fa]).to(dev)
            b = vis.shape[0]
            with torch.no_grad():
                zb = bm.encode_obs({"visual": vis.to(dev), "proprio": torch.zeros(b, K, 1, device=dev)})["visual"]
            if a.row == "PTC":
                tok = torch.stack([P.encode(enc, resize, vis[j], dev).to(dev) for j in range(b)]).float()
                Z = ((tok - mu) / sd).reshape(b, K, -1)
                with torch.no_grad():
                    A = model.action_encoder(act)
                    roll = LE.forward("lehami", model, Z[:, :4], A, 3, 9)
                    one = torch.stack([LE.forward("lehami", model, Z[:, k - 4:k], A, k - 1, 1)[:, -1] for k in range(4, K)], 1)
                rstd = roll.reshape(b, 9, 196, -1)
                ostd = one.reshape(b, 9, 196, -1)
                zstd = Z.reshape(b, K, 196, -1)
            else:
                with torch.no_grad():
                    z_r, _ = bm.rollout({"visual": vis[:, 3:4].to(dev), "proprio": torch.zeros(b, 1, 1, device=dev)}, act[:, 3:12])
                    pr = z_r["visual"][:, 1:10]
                    po = torch.stack([bm.rollout({"visual": vis[:, k - 1:k].to(dev), "proprio": torch.zeros(b, 1, 1, device=dev)}, act[:, k - 1:k])[0]["visual"][:, 1]
                                      for k in range(4, K)], 1)
                zstd = (zb - mu) / sd
                rstd = (pr - mu) / sd
                ostd = (po - mu) / sd
            mse = lambda x, y: ((x - y) ** 2).mean((-2, -1)).double().cpu().numpy()
            R["zroll"][s0: s0 + b, 4:] = mse(rstd, zstd[:, 4:])
            R["z1"][s0: s0 + b, 4:] = mse(ostd, zstd[:, 4:])
            R["copy1"][s0: s0 + b, 1:] = mse(zstd[:, :-1], zstd[:, 1:])
            R["copy3"][s0: s0 + b, 4:] = mse(zstd[:, 3:4].expand_as(zstd[:, 4:]), zstd[:, 4:])
            print(f"{label} {g} {s0 + b}/{n} ({time.time() - t0:.0f} s)", flush=True)
        check["rel_max"][g] = {"z1": rel_max(R["z1"], stored[f"z1/{g}"]), "copy1": rel_max(R["copy1"], stored[f"z1/copy/{g}"])}
        arr[f"episodes/{g}"] = names
        for k in R:
            arr[f"{k}/{g}"] = R[k]
    check["passed"] = bool(all(v <= TOL for r in check["rel_max"].values() for v in r.values()))
    print(f"check {label}: z1 and copy1 against the stored evaluation passed {check['passed']} (largest relative difference "
          f"{max(v for r in check['rel_max'].values() for v in r.values()):.3g})", flush=True)
    if not check["passed"]:
        return 3
    meta = {"what": "Push Sand rollout token error (narrative)", "row": a.row, "label": label, "checkpoint": ck, "baseline": {"path": str(bck), "sha256": SE.sha256(bck)},
            "statistics": {"path": str(st_path), "sha256": SE.sha256(st_path)}, "episodes_per_group": n_eps, "check": check, "device": PS.device_record(dev),
            "seconds": round(time.time() - t0, 1), "code_sha256": {"po_sand_zroll.py": SE.sha256(__file__), "po_sand_eval.py": SE.sha256(SE.__file__)}}
    arr["meta"] = np.array(json.dumps(meta))
    np.savez(str(out) + ".tmp.npz", **arr)
    os.replace(str(out) + ".tmp.npz", out)
    print(f"wrote {out}", flush=True)
    return 0


def band(v):
    lo, hi = np.percentile(v[1:], [2.5, 97.5])
    return {"value": float(v[0]), "lo": float(lo), "hi": float(hi)}


def cmd_report(a):
    d = RUNS / "sand" / "zroll"
    out = SE.fresh(Path(a.out) if a.out else d / "values.json")
    files = {"DINOWM": [d / "DINOWM_sand.npz"], "PTC": [d / (l.format(s=a.seed) + ".npz") for l in LABELS_PTC]}
    Z = {r: [np.load(p, allow_pickle=False) for p in ps] for r, ps in files.items()}
    V = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "note": "narrative, added after the verdict values; no mark",
         "inputs_sha256": {str(p): SE.sha256(p) for ps in files.values() for p in ps}, "code_sha256": {"po_sand_zroll.py": SE.sha256(__file__)}, "groups": {}}
    rng = np.random.default_rng(0)
    for g in ("ind", "ood"):
        names = Z["DINOWM"][0][f"episodes/{g}"]
        for r in Z:
            for z in Z[r]:
                assert np.array_equal(z[f"episodes/{g}"], names), f"{g}: episodes differ"
        per = {r: {k: np.mean([z[f"{k}/{g}"][:, 4:] for z in Z[r]], 0) for k in ("zroll", "z1", "copy3")} for r in Z}   # (n, 9), checkpoints averaged
        n = len(names)
        W = np.ones((DRAWS + 1, n))
        W[1:] = rng.multinomial(n, np.full(n, 1.0 / n), size=DRAWS)
        G = {"episodes": n}
        for r in ("DINOWM", "PTC"):
            p = per[r]
            G[r] = {k: float(p[k].mean()) for k in p}
            G[r]["zroll_over_copy3"] = float(p["zroll"].mean() / p["copy3"].mean())
            G[r]["zroll_by_step"] = [float(x) for x in p["zroll"].mean(0)]
            G[r]["zroll_checkpoints"] = [float(z[f"zroll/{g}"][:, 4:].mean()) for z in Z[r]]
        diff = per["PTC"]["zroll"].mean(1) - per["DINOWM"]["zroll"].mean(1)
        G["PTC_minus_DINOWM_zroll"] = band((W @ diff) / n)
        V["groups"][g] = G
    out.write_text(json.dumps(V, indent=1) + "\n")
    print(f"wrote {out}", flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eval")
    e.add_argument("--row", required=True, choices=("PTC", "DINOWM"))
    e.add_argument("--run", default="")
    e.add_argument("--step", type=int, default=0)
    e.add_argument("--epoch", type=int, default=18)
    e.add_argument("--device", default="cuda")
    e.add_argument("--bs", type=int, default=10)
    e.add_argument("--threads", type=int, default=8)
    e.add_argument("--out", default="")
    r = sub.add_parser("report")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--out", default="")
    a = ap.parse_args(argv)
    if a.cmd == "eval" and a.row == "PTC" and not (a.run and a.step in SE.KS):
        raise SystemExit("PTC: --run and --step (53014 .. 61170) are required")
    return {"eval": cmd_eval, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
