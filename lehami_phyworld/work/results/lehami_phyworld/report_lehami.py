"""LH-P report: the numbers of the plan's table for the LeHami runs (arm A, B, C) next to the LeWM runs and DINO-WM
(notes/lehami.md, "Evaluation", "In-range gate", "Hypotheses, predictions and verdict rules").

  python -I results/lehami_phyworld/report_lehami.py --out <dir>
      --lehami A:0=<eval npz> B:0=<eval npz> C:0=<eval npz> [A:1=... ]
      --lewm run1=<stored eval npz>[,<reeval ctx1 npz>] run2=... run3=...
      [--dinowm results/phyworld/main/eval_step60000.npz] [--boot 10000]
  Each eval npz needs <stem>_cf.npz next to it (eval_lehami.py and readout_cf.py write both).
-> <out>/report.json (full precision), report.md

Definitions (the old report, le-wm-phyworld/phyworld/report_runs.py, with the first predicted frame moved from 3 to 4):
  readout      cross-fit MLP probe on q (xy_cf, r_cf). velocity = (x(t) - x(t-1)) * 10 fps, ball inside at t and t-1 (DINO-WM's
               real-frame mask, as the old report); groups from make_report.groups (velocity groups use radius-ID videos,
               radius groups use velocity-ID videos).
  one step     per video the mean over frames 4..12; group mean; slope = OLS of the per-video value on the true value in the group.
               LeHami: frame t from the real frames t-4..t-1. LeWM and DINO-WM: the stored one-step values (frame t from t-3..t-1).
  rollout k=10 frame 13, velocity read from the rollout (frame 13 minus frame 12 of the rollout). LeHami: anchor frame 3. LeWM:
               re-evaluated from the context frames 1..3 (reeval_lewm.py), the stored rollout (context 0..2) is NOT used when the
               re-evaluation file is given. DINO-WM: stored rollout, which starts from frame 2, so its k = 10 is frame 12 (marked).
  retention    r(t) = (group mean - ID mean) of the prediction / the same of the real-frame readout at frame t, over the videos with
               both values; one step: mean of r over k = 1..10 = frames 4..13; rollout: k = 10 = frame 13.
  p probe      eval_lehami.py: horizontal velocity read from p (v_cf_<kind>), same frames and groups.
  class        pulled: fast one step <= 4.3 and slope <= 0.3; follows: >= 4.7 and >= 0.5; else between.
  gate         1: fast real >= 4.7 and real slope >= 0.7; 2: ID one step in [2.30, 2.70] and ID slope >= 0.8.
  old values   LeWM and DINO-WM rows also have the old convention (frames 3..12, rollout k = 10 = frame 12 of the stored rollout) in
               report.json (old_convention) and in a reference table; they equal results/lewm_phyworld/runs/runs.json.
  bootstrap    video-level paired bootstrap of the per-video fast one step (mean over frames 4..12), 10,000 resamples, seed 0,
               95 % interval from the 2.5 and 97.5 percentiles (report_runs.boot): B - A and A - C per seed.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

import lh_common as C  # noqa: E402
import make_report as MR  # noqa: E402  (results/phyworld)
import report_runs as RR  # noqa: E402  (le-wm-phyworld/phyworld)

FIRST = C.FIRST_PRED  # 4
ONE = list(range(4, 13))  # one-step frames of the plan
K = list(range(1, 11))
KINDS3 = ("real", "onestep", "rollout")
OLD_ONE = list(range(3, 13))  # old convention: first predicted frame 3, one step = frames 3..12
OLD_RET = [2 + k for k in K]  # retention k = 1..10 = frames 3..12


def f(x, n=2):
    return "-" if x is None or not np.isfinite(x) else f"{x:.{n}f}"


def make_arrays(L, ins, xy="xy_cf", r="r_cf", first=FIRST, vkey="v_cf"):
    """velocity and radius arrays (N, T) of the kinds real / onestep / rollout from an eval dict with the readout keys.
    first: first predicted frame (earlier frames of onestep / rollout are not used). Same construction as
    report_phyworld.lewm_arrays, with `first` instead of the constant 3. Adds pv (velocity read from p) if v_cf_* exist."""
    N = len(L["params"])
    X = {k: np.asarray(L[f"{xy}_{k}"])[..., 0].astype(np.float64) for k in KINDS3}
    R = {k: np.asarray(L[f"{r}_{k}"])[..., 0].astype(np.float64) for k in KINDS3}
    both = ins.copy()
    both[:, 1:] &= ins[:, :-1]
    both[:, 0] = False
    T = X["real"].shape[1]

    def vel(cur, prev, t0):
        v = np.full((N, T), np.nan)
        v[:, 1:] = (cur[:, 1:] - prev[:, :-1]) * 10
        ok = both.copy()
        ok[:, :t0] = False
        return np.where(ok, v, np.nan)

    vx = {"recon": vel(X["real"], X["real"], 1), "onestep": vel(X["onestep"], X["real"], first), "rollout": vel(X["rollout"], X["rollout"], first)}
    rad = {"recon": np.where(ins, R["real"], np.nan)}
    for k in ("onestep", "rollout"):
        rr = np.where(ins, R[k], np.nan)
        rr[:, :first] = np.nan
        rad[k] = rr
    rc, vc = MR.groups(L["params"])
    A = {"params": L["params"], "rc": rc, "vc": vc, "vx": vx, "rad": rad}
    if f"{vkey}_onestep" in L:
        pv = {}
        for k in KINDS3:
            v = np.asarray(L[f"{vkey}_{k}"])[..., 0].astype(np.float64)
            ok = both.copy()
            if k != "real":
                ok[:, :first] = False
            pv[k] = np.where(ok, v, np.nan)
        A["pv"] = pv
    return A


def retention_frames(A, q, kind, g, frames):
    """r(t) of group mask g against the ID cell at the given frames (make_report.retention with explicit frames)"""
    ind = (A["rc"] == "id") & (A["vc"] == "id")
    out = []
    for t in frames:
        okb = ~np.isnan(q[kind][:, t]) & ~np.isnan(q["recon"][:, t])
        gi, ii = g & okb, ind & okb
        if gi.sum() < 10 or ii.sum() < 10:
            out.append(float("nan"))
            continue
        num = q[kind][gi, t].mean() - q[kind][ii, t].mean()
        den = q["recon"][gi, t].mean() - q["recon"][ii, t].mean()
        out.append(float(num / den))
    return out


def summarize(A1, A2, one_frames=ONE, k10=FIRST - 1 + 10, ret_frames=None):
    """group numbers of the plan. A1: arrays for the one-step and real-frame numbers, A2: arrays for the rollout numbers (the same
    object for LeHami runs; for LeWM A2 comes from the re-evaluation)."""
    ret_frames = ret_frames or [FIRST - 1 + k for k in K]
    nm = MR.nm
    s = {}
    for gname, b in (("ID", "id"), ("slow", "slow"), ("fast", "fast")):
        g = (A1["rc"] == "id") & (A1["vc"] == b)
        g2 = (A2["rc"] == "id") & (A2["vc"] == b)
        tv = A1["params"][g, 1]
        real = MR.per_video(A1["vx"]["recon"], one_frames)[g]
        one = MR.per_video(A1["vx"]["onestep"], one_frames)[g]
        roll = A2["vx"]["rollout"][g2, k10]
        row = {"videos": int(g.sum()), "true": float(tv.mean()), "real": float(nm(real)), "real_slope": MR.slope(tv, real),
               "onestep": float(nm(one)), "onestep_slope": MR.slope(tv, one), "rollout_k10": float(nm(roll)), "rollout_k10_videos": int((~np.isnan(roll)).sum())}
        if "pv" in A1:
            row["p_real"] = float(nm(MR.per_video(A1["pv"]["real"], one_frames)[g]))
            row["p_onestep"] = float(nm(MR.per_video(A1["pv"]["onestep"], one_frames)[g]))
            row["p_onestep_slope"] = MR.slope(tv, MR.per_video(A1["pv"]["onestep"], one_frames)[g])
        if "pv" in A2:
            row["p_rollout_k10"] = float(nm(A2["pv"]["rollout"][g2, k10]))
        s[gname] = row
    for gname, a in (("large", "large"), ("small", "small")):
        g = (A1["rc"] == a) & (A1["vc"] == "id")
        g2 = (A2["rc"] == a) & (A2["vc"] == "id")
        s[gname] = {"videos": int(g.sum()), "true": float(A1["params"][g, 0].mean()), "real": float(nm(MR.per_video(A1["rad"]["recon"], one_frames)[g])),
                    "onestep": float(nm(MR.per_video(A1["rad"]["onestep"], one_frames)[g])),
                    "retention_onestep": float(nm(np.array(retention_frames(A1, A1["rad"], "onestep", g, ret_frames)))),
                    "retention_rollout_k10": retention_frames(A2, A2["rad"], "rollout", g2, [k10])[0],
                    "retention_rollout_mean_k1_10": float(nm(np.array(retention_frames(A2, A2["rad"], "rollout", g2, ret_frames))))}
    return s


def classify(s):
    m, sl = s["fast"]["onestep"], s["fast"]["onestep_slope"]
    if m <= 4.3 and sl <= 0.3:
        return "pulled"
    if m >= 4.7 and sl >= 0.5:
        return "follows"
    return "between"


def gate(s):
    g1 = bool(s["fast"]["real"] >= 4.7 and s["fast"]["real_slope"] >= 0.7)
    g2 = bool(2.30 <= s["ID"]["onestep"] <= 2.70 and s["ID"]["onestep_slope"] >= 0.8)
    return {"real_frame_readout": g1, "id_one_step": g2, "passed": g1 and g2}


def fast_values(A, one_frames=ONE):
    g = (A["rc"] == "id") & (A["vc"] == "fast")
    return MR.per_video(A["vx"]["onestep"], one_frames)[g]


def load_eval(path):
    path = Path(path)
    L = dict(np.load(path))
    L.update({k: v for k, v in np.load(f"{path.with_suffix('')}_cf.npz").items()})
    return L


def table_rows(rows):
    h = ("| run | fast real | slope | ID one step | slope | gate | ID | slow | fast | slope | class | ID k=10 | slow k=10 | fast k=10 | "
         "large r ret. one step | k=10 | small r ret. one step | k=10 | fast one step from p | k=10 from p |")
    out = [h, "|" + "---|" * 20]
    for name, s, cl, gt in rows:
        out.append(f"| {name} | {f(s['fast']['real'])} | {f(s['fast']['real_slope'])} | {f(s['ID']['onestep'])} | {f(s['ID']['onestep_slope'])} | "
                   f"{'pass' if gt['passed'] else ('FAIL ' + ('1' if not gt['real_frame_readout'] else '') + ('2' if not gt['id_one_step'] else ''))} | "
                   f"{f(s['ID']['onestep'])} | {f(s['slow']['onestep'])} | {f(s['fast']['onestep'])} | {f(s['fast']['onestep_slope'])} | {cl} | "
                   f"{f(s['ID']['rollout_k10'])} | {f(s['slow']['rollout_k10'])} | {f(s['fast']['rollout_k10'])} | "
                   f"{f(s['large']['retention_onestep'])} | {f(s['large']['retention_rollout_k10'])} | {f(s['small']['retention_onestep'])} | {f(s['small']['retention_rollout_k10'])} | "
                   f"{f(s['fast'].get('p_onestep'))} | {f(s['fast'].get('p_rollout_k10'))} |")
    return out


def table_old(rows):
    out = ["| run | ID one step | slow | fast | fast slope | ID k=10 (frame 12) | slow k=10 | fast k=10 | large r ret. one step | small r ret. one step |", "|" + "---|" * 10]
    for name, s in rows:
        out.append(f"| {name} | {f(s['ID']['onestep'])} | {f(s['slow']['onestep'])} | {f(s['fast']['onestep'])} | {f(s['fast']['onestep_slope'])} | "
                   f"{f(s['ID']['rollout_k10'])} | {f(s['slow']['rollout_k10'])} | {f(s['fast']['rollout_k10'])} | "
                   f"{f(s['large']['retention_onestep'])} | {f(s['small']['retention_onestep'])} |")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lehami", nargs="*", default=[], help="ARM:SEED=eval npz")
    ap.add_argument("--lewm", nargs="*", default=[], help="NAME=stored eval npz[,re-evaluation npz of reeval_lewm.py (context 1)]")
    ap.add_argument("--dinowm", default=str(C.ROOT / "results" / "phyworld" / "main" / "eval_step60000.npz"))
    ap.add_argument("--boot", type=int, default=10000)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    D = MR.analyse(a.dinowm)
    ins = D["ok"]["real"]
    R = {"conventions": {"first_predicted_frame": FIRST, "one_step_frames": ONE, "rollout_k10_frame": FIRST - 1 + 10, "retention_steps_k": K,
                         "retention_frames": [FIRST - 1 + k for k in K], "bootstrap": {"resamples": a.boot, "seed": 0, "interval": "2.5 and 97.5 percentiles"},
                         "dinowm_rollout_note": "stored DINO-WM rollout starts from frame 2: its k = 10 is frame 12"},
         "inputs": {"dinowm": a.dinowm, "lehami": {}, "lewm": {}, "code_sha256": {"report_lehami.py": C.sha256_of(Path(__file__), 16)}},
         "dinowm": None, "lewm": {}, "lehami": {}, "compare": {}}
    rows, fast = [], {}

    sD = summarize(D, D, ret_frames=[FIRST - 1 + k for k in K], k10=12)
    sD_old = summarize(D, D, one_frames=OLD_ONE, k10=12, ret_frames=OLD_RET)
    R["dinowm"] = {"summary": sD, "class": classify(sD), "gate": gate(sD), "old_convention": sD_old}
    rows.append(("DINO-WM (rollout from frame 2)", sD, classify(sD), gate(sD)))
    old_rows = [("DINO-WM", sD_old)]

    for item in a.lewm:
        name, paths = item.split("=", 1)
        parts = paths.split(",")
        Ls = load_eval(parts[0])
        assert np.allclose(Ls["params"], D["params"]), "different eval videos"
        A1 = make_arrays(Ls, ins, first=3)
        R["inputs"]["lewm"][name] = {"stored": parts[0], "reeval": parts[1] if len(parts) > 1 else None}
        if len(parts) > 1:
            Lr = dict(np.load(parts[1]))
            Lr = {**{k: Ls[k] for k in ("params", "positions")}, **Lr}
            A2 = make_arrays(Lr, ins, first=FIRST)
            note = "rollout re-evaluated from the context frames 1..3"
        else:
            A2, note = make_arrays(Ls, ins, first=3), "stored rollout (context frames 0..2): k = 10 is frame 12"
        s = summarize(A1, A2, k10=FIRST - 1 + 10 if len(parts) > 1 else 12)
        s_old = summarize(A1, A1, one_frames=OLD_ONE, k10=12, ret_frames=OLD_RET)  # old convention, stored rollout: equals runs.json
        R["lewm"][name] = {"summary": s, "class": classify(s), "gate": gate(s), "note": note, "old_convention": s_old}
        rows.append((f"LeWM {name}" + ("" if len(parts) > 1 else " (stored rollout: k = 10 is frame 12)"), s, classify(s), gate(s)))
        old_rows.append((f"LeWM {name}", s_old))
        fast["LeWM " + name] = fast_values(A1)
    for item in a.lehami:
        key, path = item.split("=", 1)
        arm, seed = key.split(":")
        L = load_eval(path)
        assert np.allclose(L["params"], D["params"]), "different eval videos"
        A = make_arrays(L, ins, first=FIRST)
        s = summarize(A, A)
        name = f"{arm}_s{seed}"
        R["inputs"]["lehami"][name] = {"eval": path, "weights_sha256": json.loads(Path(path).with_suffix(".json").read_text()).get("weights_sha256")}
        R["lehami"][name] = {"summary": s, "class": classify(s), "gate": gate(s)}
        rows.append((f"LeHami {name}", s, classify(s), gate(s)))
        fast[name] = fast_values(A)
    seeds = sorted({k.split("_s")[1] for k in fast if "_s" in k and not k.startswith("LeWM")})
    for sd in seeds:
        c = {}
        for nm_, (x, y) in {"B-A": (f"B_s{sd}", f"A_s{sd}"), "A-C": (f"A_s{sd}", f"C_s{sd}")}.items():
            if x in fast and y in fast:
                c[nm_] = RR.boot(fast[x], fast[y], n=a.boot)
        R["compare"][f"seed{sd}"] = c

    (out / "report.json").write_text(json.dumps(R, indent=1, default=float))
    L_ = ["# LH-P: LeHami arms on PhyWorld parabola, next to LeWM and DINO-WM", "",
          "Definitions in `results/lehami_phyworld/report_lehami.py`. Velocity units/s; one step = frames 4-12; rollout k = 10 = frame 13; "
          "retention over frames 4-13 (one step) and frame 13 (rollout). Cross-fit probe on q. True: ID 2.50, slow 0.40, fast 5.25.", ""]
    L_ += table_rows(rows)
    L_ += ["", "## Reference: old convention of the LeWM report (first predicted frame 3)", "",
           "LeWM and DINO-WM one step = frames 3-12, retention = mean over k = 1..10 = frames 3-12, rollout k = 10 = frame 12 of the stored rollout "
           "(context frames 0-2). The values equal results/lewm_phyworld/runs/runs.json (cross-fit). The main table uses frames 4-12 and 4-13.", ""]
    L_ += table_old(old_rows)
    L_ += ["", "## Paired bootstrap of the fast one step (video level, 95 %)", "", "| seed | difference | mean | 95 % interval | videos |", "|---|---|---:|---|---:|"]
    for sd, c in R["compare"].items():
        for nm_, b in c.items():
            L_.append(f"| {sd} | {nm_} | {f(b['diff'], 3)} | [{f(b['lo'], 3)}, {f(b['hi'], 3)}] | {b['videos']} |")
    (out / "report.md").write_text("\n".join(L_) + "\n")
    print("\n".join(L_))


if __name__ == "__main__":
    main()
