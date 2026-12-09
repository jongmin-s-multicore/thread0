"""PushT planning: report of PT-C against D-eq (design 6, 7, 16; Coder 2026-12-06). numpy, CPU. Values and marks only; the verdict sentences are the Designer's.

Inputs: runs/pusht_planning_ptc/plan/<cell>_<row>/plan.npz, plan.json (pp_plan.py; cells A, B, C; rows ptc, deq; deq1 in cell A), the goal files' json (the
  trajectory of every episode), runs/pusht_planning_ptc/stage1/status.json (PT-C "학습 발산"), the open-loop json (pp_openloop.py), the training runs' config and log
  (wall-clock, GPU memory), V-pub json.
Quantities per cell (design 6.1): s_X = the share of successful episodes (plan.py's rule: once successful, design 16.2); Delta = s_PT-C - s_D-eq on the same episodes.
  Interval: trajectory bootstrap, a new numpy default_rng(0) per cell: the 21 validation trajectories are drawn with replacement and every episode of a drawn
  trajectory enters (with the draw's multiplicity); a draw without an episode of the cell is thrown away and replaced (design 16.3) until 10,000 draws are used; the
  number thrown away is written. 95 % percentile interval. The same draws give the interval of e = mean block end error (px) of PT-C - of D-eq (the end state:
  the success step or the last state).
Marks (6.2):  cell A: "PT-C 가 높다" Delta >= 0.10 and low end > 0; "DINO-WM 이 높다" Delta <= -0.10 and high end < 0; "다르지 않다" |Delta| < 0.10 and the
  interval inside -0.15 .. 0.15; cell B: the same with 0.20 and -0.20 .. 0.20 (|Delta| < 0.10 for "다르지 않다"); cell C: no mark. Otherwise "가르지 못함".
  "두 행 모두 상한 근처" when both rows are >= 0.90; "두 행 모두 닿지 못함" when both rows have <= 2 successes (the mark is then "가르지 못함").
Verdicts (6.3, 16.1): H-plan from cell B ("실행하지 않음" without B; 가르지 못함 when B has "두 행 모두 닿지 못함"); H-clear from A and B, or from A alone when B was
  not run or both rows did not reach the goals in B (then "칸 B 는 두 행 모두 닿지 못함" is attached). 6.4: D-eq below 0.50 in cell A -> "기준 model 이 덜 학습됨
  (공개 checkpoint 는 0.92)"; PT-C "학습 발산" -> 가르지 못함 (학습 발산). "명확한 개선" may be written only when H-clear is 참. Every mark carries "seed 하나 (예비)".
Controls (6.5, narrative): the history control (D-eq with one frame in cell A) and "history 가 기준을 바꾼다" when |s_D-eq1 - s_D-eq| >= 0.10; the recorded D-pub
  values (0.92 on the public 50 episodes; 17/20, 4/20, 0/20 at 25, 50, 75 steps); the open-loop errors; block-only success; success counts per MPC iteration;
  Stage 3 condition (cell B: a row with >= 3 successes).
Checks: the two rows of a cell on the same goal file and card kind (design 7), V-hist (episode 0's history frames), V-obj, V-pub (copied), inputs unchanged.
usage: python results/pusht_planning_ptc/pp_report.py --out runs/pusht_planning_ptc/report
Outputs (never overwritten): <out>/pp_values.json, <out>/pp_tables.md.
"""
import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pp_common as P  # noqa: E402

DRAWS, N_TRAJ = 10000, 21
THR = {"A": (0.10, 0.15), "B": (0.20, 0.20)}
HIGH, LOW, SAME, UNDEC = "PT-C 가 높다", "DINO-WM 이 높다", "다르지 않다", "가르지 못함"
CEIL, FLOOR = "두 행 모두 상한 근처", "두 행 모두 닿지 못함"
PUB_RECORD = {"A (50 episode, public protocol)": "0.92", "25 step": "17/20", "50 step (horizon 50)": "4/20", "75 step (horizon 75)": "0/20"}
LABEL = "seed 하나 (예비)"


def fl(x):
    x = None if x is None else float(x)
    return x if x is not None and np.isfinite(x) else None


def boot(traj, a, b, draws=DRAWS, n_traj=N_TRAJ):
    """trajectory bootstrap of mean(a) - mean(b) (paired episodes); -> point, lo, hi, thrown away"""
    rng = np.random.default_rng(0)
    traj = np.asarray(traj)
    idx = {t: np.nonzero(traj == t)[0] for t in range(n_traj)}
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    vals, thrown = [], 0
    while len(vals) < draws:
        pick = rng.integers(0, n_traj, n_traj)
        ep = np.concatenate([idx[t] for t in pick])
        if len(ep) == 0:
            thrown += 1
            continue
        vals.append(a[ep].mean() - b[ep].mean())
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {"value": fl(a.mean() - b.mean()), "lo": fl(lo), "hi": fl(hi), "draws": draws, "thrown_away": thrown}


def mark(cell, d, s_p, s_q, n_p, n_q):
    att = []
    if s_p >= 0.90 and s_q >= 0.90:
        att.append(CEIL)
    floor = n_p <= 2 and n_q <= 2
    if floor:
        att.append(FLOOR)
    if cell not in THR:
        return None, att, floor
    if floor:
        return UNDEC, att, floor
    t, band = THR[cell]
    v, lo, hi = d["value"], d["lo"], d["hi"]
    if v >= t and lo > 0:
        return HIGH, att, floor
    if v <= -t and hi < 0:
        return LOW, att, floor
    if abs(v) < 0.10 and lo >= -band and hi <= band:
        return SAME, att, floor
    return UNDEC, att, floor


def verdicts(cells, ptc_div, s_deq_A):
    notes = []
    if ptc_div:
        return {"H-plan": "가르지 못함 (학습 발산)", "H-clear": "가르지 못함 (학습 발산)", "notes": ["학습 발산"], "clear_improvement_words_allowed": False}
    A, B = cells.get("A"), cells.get("B")
    if B is None:
        hp = "실행하지 않음"
    elif B["floor"]:
        hp = "가르지 못함"
    elif B["mark"] == HIGH:
        hp = "참"
    elif B["mark"] in (LOW, SAME):
        hp = "거짓"
    else:
        hp = "가르지 못함"
    ma = A["mark"] if A else None
    if B is None or B["floor"]:
        if B is not None:
            notes.append("칸 B 는 두 행 모두 닿지 못함")
        hc = "참" if ma == HIGH else ("거짓" if ma in (SAME, LOW) else "가르지 못함")
    else:
        mb = B["mark"]
        if HIGH in (ma, mb) and LOW not in (ma, mb):
            hc = "참"
        elif ma in (SAME, LOW) and mb in (SAME, LOW):
            hc = "거짓"
        else:
            hc = "가르지 못함"
    if s_deq_A is not None and s_deq_A < 0.50:
        notes.append("기준 model 이 덜 학습됨 (공개 checkpoint 는 0.92)")
    return {"H-plan": hp, "H-clear": hc, "notes": notes, "clear_improvement_words_allowed": hc == "참"}


def load_plan(d):
    z = np.load(Path(d) / "plan.npz")
    return {k: z[k] for k in z.files}, json.load(open(Path(d) / "plan.json"))


def train_record(run):
    run = Path(run)
    if not (run / "config.json").exists():
        return None
    cfg = json.load(open(run / "config.json"))
    recs = [json.loads(x) for x in open(run / "log.jsonl")] if (run / "log.jsonl").exists() else []
    tr = [r for r in recs if r.get("kind") == "train"]
    return {"card": cfg["device"].get("gpu"), "steps": cfg["steps"], "batch": cfg["batch"], "frames_seen": cfg["frames_seen"],
            "gpu_peak_gib": max((r.get("gpu_peak_gib") or 0) for r in tr) if tr else None,
            "hours": round(sum(r["sec_per_step"] * 200 for r in tr) / 3600, 2) if tr else None, "done": (run / "TRAIN_DONE").exists()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    ap.add_argument("--out", required=True)
    ap.add_argument("--plan", default=str(P.RUNS / "plan"))
    ap.add_argument("--targets", default=str(P.RUNS / "targets"))
    ap.add_argument("--status", default=str(P.RUNS / "stage1" / "status.json"))
    ap.add_argument("--openloop", default=str(P.RUNS / "openloop" / "openloop.json"))
    ap.add_argument("--vpub", default=str(P.RUNS / "vpub" / "v_pub.json"))
    ap.add_argument("--train", default=str(P.TRAIN))
    a = ap.parse_args(argv)
    out = Path(a.out)
    for f in ("pp_values.json", "pp_tables.md"):
        if (out / f).exists():
            raise SystemExit(f"{out / f} exists: never overwritten")
    t0 = time.time()
    ins = sorted(glob.glob(str(Path(a.plan) / "*" / "plan.*"))) + sorted(glob.glob(str(Path(a.targets) / "*.json"))) + [p for p in (a.openloop, a.vpub) if os.path.exists(p)]
    before = {p: P.sha256(p) for p in ins}
    ptc_div = Path(a.status).exists() and "PTC_s0" in json.load(open(a.status)).get("diverged", [])
    cells, checks = {}, {"same_targets_and_card": {}, "V-hist": {}, "V-obj": {}}
    for cell in ("A", "B", "C"):
        dq, dp = Path(a.plan) / f"{cell}_deq", Path(a.plan) / f"{cell}_ptc"
        if not (dq / "plan.json").exists() or (not ptc_div and not (dp / "plan.json").exists()):
            continue
        q, qj = load_plan(dq)
        tj = json.load(open(Path(a.targets) / f"targets_{cell}.pkl.json"))
        traj = [e[0] for e in tj["episodes"]]
        rec = {"d": qj["d"], "horizon": qj["horizon"], "max_iter": qj["max_iter"], "n": qj["n"], "label": LABEL,
               "D-eq": {"successes": int(q["success"].sum()), "rate": fl(q["success"].mean()), "block_only_rate": fl(q["block_ok"].mean()),
                        "block_px_err_mean": fl(q["block_px_err"].mean()), "iteration_success_counts": qj["iteration_success_counts"], "seconds": qj["seconds"],
                        "card": qj["device"].get("gpu")}}
        checks["V-hist"][f"{cell}_deq"] = qj["V-hist_episode0"]
        checks["V-obj"][f"{cell}_deq"] = qj["V-obj_max_abs"]
        if not ptc_div:
            p, pj = load_plan(dp)
            assert pj["targets_sha256"] == qj["targets_sha256"] and pj["n"] == qj["n"], f"cell {cell}: the rows used other goal files"
            rec["PT-C"] = {"successes": int(p["success"].sum()), "rate": fl(p["success"].mean()), "block_only_rate": fl(p["block_ok"].mean()),
                           "block_px_err_mean": fl(p["block_px_err"].mean()), "iteration_success_counts": pj["iteration_success_counts"], "seconds": pj["seconds"],
                           "card": pj["device"].get("gpu")}
            rec["Delta"] = boot(traj, p["success"], q["success"])
            rec["e_block_px"] = boot(traj, p["block_px_err"], q["block_px_err"])
            m, att, floor = mark(cell, rec["Delta"], rec["PT-C"]["rate"], rec["D-eq"]["rate"], rec["PT-C"]["successes"], rec["D-eq"]["successes"])
            rec.update(mark=m, attachments=att, floor=floor)
            checks["same_targets_and_card"][cell] = {"same_targets": True, "same_card": pj["device"].get("gpu") == qj["device"].get("gpu")}
            checks["V-hist"][f"{cell}_ptc"] = pj["V-hist_episode0"]
            checks["V-obj"][f"{cell}_ptc"] = pj["V-obj_max_abs"]
        cells[cell] = rec
    s_deq_A = cells["A"]["D-eq"]["rate"] if "A" in cells else None
    V = {"cells": cells, "verdicts": verdicts(cells, ptc_div, s_deq_A), "ptc_diverged": bool(ptc_div), "label": LABEL}
    if (Path(a.plan) / "A_deq1" / "plan.json").exists() and "A" in cells:
        h, hj = load_plan(Path(a.plan) / "A_deq1")
        diff = float(h["success"].mean()) - s_deq_A
        V["history_control"] = {"D-eq one frame rate": fl(h["success"].mean()), "D-eq history rate": s_deq_A, "difference": fl(diff),
                                "history_changes_the_baseline": bool(abs(diff) >= 0.10), "card": hj["device"].get("gpu")}
    V["stage3_condition"] = bool("B" in cells and max(cells["B"]["D-eq"]["successes"], cells["B"].get("PT-C", {}).get("successes", 0)) >= 3)
    V["D-pub_recorded"] = PUB_RECORD
    V["openloop"] = json.load(open(a.openloop))["rows"] if os.path.exists(a.openloop) else None
    V["V-pub"] = json.load(open(a.vpub)) if os.path.exists(a.vpub) else None
    V["training"] = {"D-eq": train_record(Path(a.train) / "DEQ_s0"), "PT-C": train_record(Path(a.train) / "PTC_s0")}
    V["checks"] = checks
    V["design"] = P.DESIGN
    V["inputs_sha256"] = before
    V["inputs_unchanged"] = all(P.sha256(p) == h for p, h in before.items())
    V["code_sha256"] = P.sha256(__file__)
    V["seconds"] = round(time.time() - t0, 1)
    out.mkdir(parents=True, exist_ok=True)
    P.write_json(out / "pp_values.json", V)
    (out / "pp_tables.md").write_text(tables(V))
    print(f"wrote {out}/pp_values.json and pp_tables.md", flush=True)
    return 0


def tables(V):
    f = lambda b: "–" if not b or b.get("value") is None else f"{b['value']:.3f} [{b['lo']:.3f}, {b['hi']:.3f}]"
    L = [f"# PushT planning: PT-C against D-eq ({V['label']})", "", f"H-clear: **{V['verdicts']['H-clear']}**, H-plan: **{V['verdicts']['H-plan']}**"]
    if V["verdicts"]["notes"]:
        L.append("붙임: " + "; ".join(V["verdicts"]["notes"]))
    L += ["", "| cell | d | D-eq | PT-C | Delta | e (block px) | mark | 붙임 |", "|---|---|---|---|---|---|---|---|"]
    for c, r in V["cells"].items():
        p = r.get("PT-C", {})
        L.append(f"| {c} | {r['d']} | {r['D-eq']['successes']}/{r['n']} | {p.get('successes', '–')}/{r['n']} | {f(r.get('Delta'))} | {f(r.get('e_block_px'))} | "
                 f"{r.get('mark') or '–'} | {', '.join(r.get('attachments', [])) or '–'} |")
    if V.get("history_control"):
        h = V["history_control"]
        L += ["", f"history control (cell A): D-eq one frame {h['D-eq one frame rate']}, with history {h['D-eq history rate']}, changes the baseline: "
                  f"{h['history_changes_the_baseline']}"]
    L += ["", "D-pub (recorded, other episodes and history; no mark): " + ", ".join(f"{k} {v}" for k, v in V["D-pub_recorded"].items())]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    sys.exit(main())
