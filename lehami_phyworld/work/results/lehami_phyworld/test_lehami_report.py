"""Checks of report_lehami.py (LH-P report).

 1. Regression: with the old conventions (first predicted frame 3, one step = frames 3..12, rollout k = 10 = frame 12) the
    functions reproduce the stored numbers of the old report (results/lewm_phyworld/runs/runs.json) for the three LeWM runs and
    DINO-WM: group means, slopes, rollout k = 10, radius retention, and the DINO-WM - LeWM paired bootstrap.
 2. Synthetic runs with known answers (perfect predictor, predictor pulled to the ID velocity) through the whole command line:
    one step, slopes, retention, class, gate, p-probe numbers, bootstrap of B - A and A - C.
usage: le-wm/.venv/bin/python -I results/lehami_phyworld/test_lehami_report.py
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

import lh_common as C  # noqa: E402
import make_report as MR  # noqa: E402
import report_lehami as RL  # noqa: E402
import report_runs as RR  # noqa: E402

N_OK = N_BAD = 0
ROOT = C.ROOT
DINO = ROOT / "results" / "phyworld" / "main" / "eval_step60000.npz"
OLD = {"run1": ROOT / "results/lewm_phyworld/eval/eval_weights_epoch_10.npz", "run2": ROOT / "results/lewm_phyworld/seed_1/eval/eval_weights_epoch_10.npz",
       "run3": ROOT / "results/lewm_phyworld/seed_2/eval/eval_weights_epoch_10.npz"}


def ok(cond, msg):
    global N_OK, N_BAD
    N_OK += bool(cond)
    N_BAD += not cond
    print(("ok   " if cond else "FAIL ") + msg, flush=True)


def close(a, b, tol=1e-9):
    return a == b or (a is not None and b is not None and np.isfinite(a) and np.isfinite(b) and abs(a - b) <= tol)


def regression():
    S = json.load(open(ROOT / "results/lewm_phyworld/runs/runs.json"))
    D = MR.analyse(str(DINO))
    ins = D["ok"]["real"]
    old_one = list(range(3, 13))
    old_ret = [2 + k for k in RL.K]
    sD = RL.summarize(D, D, one_frames=old_one, k10=12, ret_frames=old_ret)
    worst = 0.0
    refD = S["dinowm"]
    for g in ("ID", "slow", "fast"):
        for k in ("true", "real", "real_slope", "onestep", "onestep_slope", "rollout_k10"):
            worst = max(worst, abs(sD[g][k] - refD[g][k]))
    for g in ("large", "small"):
        for k in ("true", "real", "onestep", "retention_onestep"):
            worst = max(worst, abs(sD[g][k] - refD[g][k]))
    ok(worst < 1e-9, f"DINO-WM: the old-convention numbers equal runs.json (max |diff| {worst:.1e})")
    for run, path in OLD.items():
        L = RL.load_eval(path)
        A = RL.make_arrays(L, ins, first=3)
        s = RL.summarize(A, A, one_frames=old_one, k10=12, ret_frames=old_ret)
        ref = S["runs"][f"LeWM {run}"]["cross-fit"]
        worst = 0.0
        for g in ("ID", "slow", "fast"):
            for k in ("true", "real", "real_slope", "onestep", "onestep_slope", "rollout_k10"):
                worst = max(worst, abs(s[g][k] - ref[g][k]))
        for g in ("large", "small"):
            for k in ("true", "real", "onestep", "retention_onestep"):
                worst = max(worst, abs(s[g][k] - ref[g][k]))
        b = RR.boot(RL.fast_values(D, old_one), RL.fast_values(A, old_one))
        rb = S["bootstrap"][f"LeWM {run}"]["cross-fit"]["fast"]
        worst_b = max(abs(b[k] - rb[k]) for k in ("diff", "lo", "hi"))
        ok(worst < 1e-9 and worst_b < 1e-12, f"LeWM {run}: old-convention numbers equal runs.json (max |diff| {worst:.1e}), bootstrap equal ({worst_b:.1e}); fast one step {s['fast']['onestep']:.4f}")
        # retention_frames against make_report.retention
        g = (A["rc"] == "large") & (A["vc"] == "id")
        mine = RL.retention_frames(A, A["rad"], "rollout", g, [2 + k for k in range(1, 16)])
        ref_r = [x[0] for x in MR.retention(A, A["rad"], "rollout", g, list(range(1, 16)))]
        ok(np.allclose(mine, ref_r, equal_nan=True, atol=1e-12), f"LeWM {run}: retention_frames equals make_report.retention for k = 1..15")
        # new convention on the same stored data: frames 4..12, only plausibility
        sn = RL.summarize(A, A, k10=12)
        ok(abs(sn["fast"]["onestep"] - s["fast"]["onestep"]) < 0.5 and 0 < sn["large"]["retention_onestep"] < 1.5,
           f"LeWM {run}: new frames 4..12 give fast one step {sn['fast']['onestep']:.3f} (old frames 3..12: {s['fast']['onestep']:.3f})")
    return D


def synthetic_eval(kind, params, pos, first=4):
    """cf arrays of a synthetic run. kind: 'perfect' (readout = truth), 'pulled' (velocity forced to 2.5), 'half' (velocity = ID mean + half of the offset)"""
    N, T = pos.shape[:2]
    x, y = pos[..., 0].copy(), pos[..., 1].copy()
    v = params[:, 1]
    rad = np.repeat(params[:, :1], T, 1)
    vel = {"perfect": v, "pulled": np.full(N, 2.5), "half": 2.5 + 0.5 * (v - 2.5)}[kind]
    xy = lambda xx: np.stack([xx, y], -1).astype(np.float32)  # noqa: E731
    one = np.full((N, T), np.nan)
    one[:, first:] = x[:, first - 1 : -1] + vel[:, None] / 10
    roll = x.copy()
    for t in range(first, T):
        roll[:, t] = roll[:, t - 1] + vel / 10
    onestep_r = np.where(np.isnan(one), np.nan, rad)
    d = {"xy_cf_real": xy(x), "xy_cf_onestep": xy(np.where(np.isnan(one), 0, one)), "xy_cf_rollout": xy(roll),
         "r_cf_real": rad[..., None].astype(np.float32), "r_cf_onestep": np.where(np.isnan(one), np.nan, rad)[..., None].astype(np.float32),
         "r_cf_rollout": rad[..., None].astype(np.float32)}
    d["xy_cf_onestep"][:, :first] = np.nan
    # p probe: velocity at frame t read from p (perfect: the true velocity; pulled: 2.5)
    for k in ("real", "onestep", "rollout"):
        d[f"v_cf_{k}"] = np.repeat(vel[:, None], T, 1)[..., None].astype(np.float32)
    d["v_cf_real"] = np.repeat(v[:, None], T, 1)[..., None].astype(np.float32)
    return d


def synthetic_cli(D):
    ev = np.load(C.DATA / "parabola_eval.npz")
    params, pos = ev["params"], ev["positions"]
    tmp = Path(tempfile.mkdtemp(prefix="lh_report_test_"))
    runs = {"A:0": "perfect", "B:0": "half", "C:0": "pulled", "A:1": "perfect", "B:1": "perfect", "C:1": "half"}
    args = []
    for key, kind in runs.items():
        arm, seed = key.split(":")
        p = tmp / f"eval_{arm}{seed}.npz"
        np.savez(p, params=params, positions=pos)
        np.savez(tmp / f"eval_{arm}{seed}_cf.npz", **synthetic_eval(kind, params, pos))
        (tmp / f"eval_{arm}{seed}.json").write_text(json.dumps({"weights_sha256": f"fake{arm}{seed}"}))
        args.append(f"{key}={p}")
    out = tmp / "out"
    r = subprocess.run([sys.executable, "-I", str(Path(__file__).resolve().parent / "report_lehami.py"), "--out", str(out), "--boot", "2000",
                        "--lewm", f"run1={OLD['run1']}", "--lehami", *args], capture_output=True, text=True)
    ok(r.returncode == 0, f"report_lehami.py runs on synthetic eval files (rc {r.returncode}) {r.stderr[-300:] if r.returncode else ''}")
    R = json.loads((out / "report.json").read_text())
    a0, b0, c0 = (R["lehami"][f"{x}_s0"]["summary"] for x in "ABC")
    fast_ids = (D["rc"] == "id") & (D["vc"] == "fast")
    ok(close(a0["fast"]["onestep"], 5.25, 1e-6) and close(a0["fast"]["onestep_slope"], 1.0, 1e-6) and close(a0["ID"]["onestep"], 2.5, 1e-6) and close(a0["slow"]["onestep"], 0.4, 1e-6),
       f"perfect arm: one step ID {a0['ID']['onestep']:.4f}, slow {a0['slow']['onestep']:.4f}, fast {a0['fast']['onestep']:.4f}, slope {a0['fast']['onestep_slope']:.4f}")
    ins = D["ok"]["real"]
    valid13 = fast_ids & ins[:, 13] & ins[:, 12]  # the ball is inside at frames 12 and 13: only these videos have a velocity at frame 13
    exp13 = float(ev["params"][valid13, 1].mean())
    ok(close(a0["fast"]["rollout_k10"], exp13, 1e-6) and a0["fast"]["rollout_k10_videos"] == int(valid13.sum()) and close(a0["large"]["retention_onestep"], 1.0, 1e-6)
       and close(a0["large"]["retention_rollout_k10"], 1.0, 1e-6) and close(a0["small"]["retention_rollout_k10"], 1.0, 1e-6) and close(a0["large"]["retention_rollout_mean_k1_10"], 1.0, 1e-6),
       f"perfect arm: rollout k=10 {a0['fast']['rollout_k10']:.4f} over {a0['fast']['rollout_k10_videos']} fast videos still inside at frame 13 (true mean {exp13:.4f}), "
       f"radius retention {a0['large']['retention_onestep']:.4f} / {a0['large']['retention_rollout_k10']:.4f}")
    ok(R["lehami"]["A_s0"]["class"] == "follows" and R["lehami"]["A_s0"]["gate"]["passed"], "perfect arm: class follows, gate passed")
    ok(close(c0["fast"]["onestep"], 2.5, 1e-6) and close(c0["fast"]["onestep_slope"], 0.0, 1e-6) and R["lehami"]["C_s0"]["class"] == "pulled",
       f"pulled arm: fast one step {c0['fast']['onestep']:.4f}, slope {c0['fast']['onestep_slope']:.2e}, class {R['lehami']['C_s0']['class']}")
    ok(close(b0["fast"]["onestep"], 2.5 + 0.5 * (5.25 - 2.5), 1e-6) and R["lehami"]["B_s0"]["class"] == "between", f"half arm: fast one step {b0['fast']['onestep']:.4f}, class {R['lehami']['B_s0']['class']}")
    ok(close(a0["fast"]["p_onestep"], 5.25, 1e-6) and close(c0["fast"]["p_onestep"], 2.5, 1e-6) and close(a0["fast"]["p_real"], 5.25, 1e-6) and close(c0["fast"]["p_rollout_k10"], 2.5, 1e-6),
       "p probe numbers: fast one step 5.25 (perfect) and 2.5 (pulled), real-frame 5.25")
    ok(close(a0["large"]["retention_onestep"], 1.0, 1e-6) and close(c0["large"]["retention_onestep"], 1.0, 1e-6), "radius is read exactly in every synthetic arm, retention 1")
    cmp0 = R["compare"]["seed0"]
    # B - A: half arm - perfect arm = (3.875 - 5.25) per fast video (mean -1.375, no spread); A - C: 5.25 - 2.5 = 2.75
    ok(close(cmp0["B-A"]["diff"], -1.375, 1e-6) and close(cmp0["A-C"]["diff"], 2.75, 1e-6) and cmp0["A-C"]["videos"] == int(fast_ids.sum()) == 176,
       f"bootstrap seed 0: B-A {cmp0['B-A']['diff']:.4f} [{cmp0['B-A']['lo']:.4f}, {cmp0['B-A']['hi']:.4f}], A-C {cmp0['A-C']['diff']:.4f}, videos {cmp0['A-C']['videos']}")
    cmp1 = R["compare"]["seed1"]
    ok(close(cmp1["B-A"]["diff"], 0.0, 1e-9) and close(cmp1["B-A"]["lo"], 0.0, 1e-9) and close(cmp1["A-C"]["diff"], 5.25 - (2.5 + 0.5 * 2.75), 1e-6), "bootstrap seed 1: identical arms give 0 with a zero-width interval")
    md = (out / "report.md").read_text()
    ok("LeHami A_s0" in md and "B-A" in md and "pulled" in md, "report.md has the rows and the bootstrap table")
    # comparison rows: main columns on the new frames (one-step retention frames 4-13), the old convention (frames 3-12) as a reference that equals runs.json
    ref = json.load(open(ROOT / "results/lewm_phyworld/runs/runs.json"))
    lw, dn = R["lewm"]["run1"], R["dinowm"]
    old_ok = all(abs(lw["old_convention"][g][k] - ref["runs"]["LeWM run1"]["cross-fit"][g][k]) < 1e-9 for g in ("ID", "slow", "fast") for k in ("onestep", "onestep_slope", "rollout_k10")) and \
        all(abs(lw["old_convention"][g]["retention_onestep"] - ref["runs"]["LeWM run1"]["cross-fit"][g]["retention_onestep"]) < 1e-9 for g in ("large", "small")) and \
        all(abs(dn["old_convention"][g][k] - ref["dinowm"][g][k]) < 1e-9 for g in ("ID", "slow", "fast") for k in ("onestep", "rollout_k10")) and \
        all(abs(dn["old_convention"][g]["retention_onestep"] - ref["dinowm"][g]["retention_onestep"]) < 1e-9 for g in ("large", "small"))
    ok(old_ok, "LeWM run1 and DINO-WM old_convention values (frames 3-12) equal runs.json")
    ok(lw["summary"]["large"]["retention_onestep"] != lw["old_convention"]["large"]["retention_onestep"] and "Reference: old convention" in md,
       f"LeWM main column uses frames 4-13: large r retention one step {lw['summary']['large']['retention_onestep']:.4f} (old frames 3-12: {lw['old_convention']['large']['retention_onestep']:.4f}); reference table in report.md")
    return R


def main():
    print("== regression against the old report")
    D = regression()
    print("== synthetic runs through the command line")
    synthetic_cli(D)
    print(f"\n{N_OK} ok, {N_BAD} failed")
    sys.exit(1 if N_BAD else 0)


if __name__ == "__main__":
    main()
