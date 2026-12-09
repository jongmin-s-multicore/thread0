"""PT-C mechanism: the marks of the new rows against their reference rows (design results/lab/design/20261208_ptc_mechanism/design.md 4.1, 13.4, 14.3, 16.1,
16.2, 20.4, 21; Lab 2026-12-08; Coder). numpy, CPU. Values and marks; the candidates' verdicts (5.2, 14.3, 16.5) also need the CPU rows (E1, E2, E7, F1, T2)
and come in the report's next version; the sentences of result.md are the Designer's.

The passed mid4 reports are imported unchanged and their quantities are used as they are (results/cloth_mid4/m4_report.py, SHA256SUMS_m4_stage2;
m4_report_f.py, SHA256SUMS_m4_f): u (rollout) = g / d with g = -ln(P_roll / P_EncDec) on the large side and d = |ln(R_s / R_edge)|, the gate 6.1 per
run-checkpoint (G1, G2, G3 on the five in-range sets), V-read-D, and the bootstrap of 13.1 (per out-of-range size a new default_rng(0), the out-of-range set
first, then its edge set; the same draws for every run-checkpoint of every row).
Rows:
  stored references (13.4): B = DINO-WM mid4 (runs/cloth_mid4/eval/dino_mid4.npz), seeds that pass the gate (1, 2, 3), seed value = the mean of the seed's
    checkpoints (seed 1: epoch 15; seeds 2, 3: epochs 14, 15), B's value = the mean of the seed values; C = PT-C mid4 seeds 0-2 and M seeds 0-2
    (runs/cloth_mid4/eval/PTC_s<k>_e26..30.npz, M_s<k>_e26..30.npz), seed value = the mean of the five checkpoints, value = the mean of the three.
  new rows (seed 0): self-fed E3, E6, F2a, F2b, T1q1, T1q8, T1p8 = the mean of runs/ptc_mech/eval/<ROW>_s0_e26..30.npz; teacher-forcing E5, E4 = the mean of the
    labels <ROW>_s0_e14, _e15 of runs/ptc_mech/eval/dino_pm.npz (E5 is the chosen version of eval/e5_choice.json, 20.5).
  A new row is read when every checkpoint file is there, the run did not diverge (status.json), every evaluation ran on an RTX 3090 Ti (V-card), and the gate
  passes: self-fed rows with >= 4 of 5 run-checkpoints, teacher-forcing rows with both (13.4). For F2a, F2b and the T1 rows a run-checkpoint passes only with
  V-frame as well (16.1: runs/ptc_mech/vframe/<label>.json; when components.json says auto_used false, the automatic part is not used and the eye check of the
  Analyst decides: the report then gives the gate count without V-frame and says so).
Reference of each row (3.2, 14.3, 16.1): E3 -> C, E6 -> M, E4 -> B, E5 -> B, F2a/F2b/T1q1/T1q8/T1p8 -> C. E3 and E6 are also written against C (narrative).
Marks (4.1), per size, rollout u: D_X = u(X) - u(ref), the interval from the draws of X minus the draws of the reference value (both from the same draws):
  "X 가 덜 옮긴다"  D_X <= -0.10, high end < 0, u(X) below every seed value of the reference
  "X 가 더 옮긴다"  D_X >= 0.10, low end > 0, u(X) above every seed value of the reference
  "다르지 않다"     |D_X| < 0.05 and u(X) between the smallest and largest seed value of the reference
  "가르지 못함"     otherwise; "읽지 않음 (<reason>)" when the row is not read (gate, divergence, missing files, V-card) or the size fails V-read-D.
Sizes: 4.2 (pr420/a420, the verdict size), 2.00 (nine/a200) and 2.48 (nine/a248) as narrative.
Notes written with the marks (21, 20.4): E4 also changes the position embedding (none) and the width (96, 0.55 x the parameters); E5's training card and torch.
usage: python results/ptc_mech/pm_report.py --out runs/ptc_mech/report
Outputs (never overwritten): <out>/values.json (marks, gates, values, narrative, checks) and <out>/tables.md.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("LP_ROOT") or os.environ.get("DINO_WORK") or HERE.parents[1])
sys.path.insert(0, str(ROOT / "results" / "cloth_mid4"))
import m4_report as R  # noqa: E402  (passed, SHA256SUMS_m4_stage2)
import m4_report_f as F  # noqa: E402  (passed, SHA256SUMS_m4_f)

MID4_EVAL = Path(os.environ.get("PM_MID4_EVAL") or ROOT / "runs" / "cloth_mid4" / "eval")
PM_RUNS = Path(os.environ.get("PM_RUNS") or ROOT / "runs" / "ptc_mech")
VREAD = Path(os.environ.get("PM_VREAD") or ROOT / "runs" / "lc6_patch" / "stage0" / "vread.npz")
COUNTS = Path(os.environ.get("PM_COUNTS") or ROOT / "runs" / "lehami_cloth" / "prep" / "counts.npz")
SELF = ("E3", "E6", "F2a", "F2b", "T1q1", "T1q8", "T1p8")
TF = ("E5", "E4")
REF = {"E3": "C", "E6": "M", "E4": "B", "E5": "B", "F2a": "C", "F2b": "C", "T1q1": "C", "T1q8": "C", "T1p8": "C"}
VFRAME_ROWS = ("F2a", "F2b", "T1q1", "T1q8", "T1p8")
SIZES = {"pr420/a420": "4.2", "nine/a200": "2.00", "nine/a248": "2.48"}
VERDICT_SIZE = "pr420/a420"
TF_KS = (14, 15)
LESS, MORE, SAME, UNDEC = "X 가 덜 옮긴다", "X 가 더 옮긴다", "다르지 않다", "가르지 못함"
NOTES = {"E4": "국소성 말고도 자리 embedding 이 없고 (자리를 옮겨도 같은 계산), 폭 96 의 통로로 parameter 가 B 의 0.55 배다 (설계 21절, 따라 바뀌는 칸)"}


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def lab_new(row, j, seed=0):
    return f"{row}_s{seed}_e{j}"


def load(args):
    """m4_report_f.load (B, C seeds 0-2, M seeds 0-2), then the new rows"""
    D = F.load(args.mid4_eval, np.load(args.vread, allow_pickle=False), np.load(args.counts, allow_pickle=False))
    files, missing = {}, {}
    ev = Path(args.pm_runs) / "eval"
    for row in SELF:
        for j in R.KS:
            p = ev / f"{row}_s0_e{j}.npz"
            files[lab_new(row, j)] = str(p)
            if not p.exists():
                missing.setdefault(row, []).append(p.name)
                continue
            z = np.load(p, allow_pickle=False)
            D.meta[lab_new(row, j)] = json.loads(str(z["meta"]))
            D.rows[lab_new(row, j)] = {s: {"roll": z[f"px/roll/{s}"], "one": z[f"px/one/{s}"], "z1": z[f"z1/{s}"], "copy": z[f"z1/copy/{s}"]} for s in D.real}
    dp = ev / "dino_pm.npz"
    dmeta = json.load(open(ev / "dino_pm.json")) if (ev / "dino_pm.json").exists() else {}
    dz = np.load(dp, allow_pickle=False) if dp.exists() else None
    for row in TF:
        for j in TF_KS:
            lab = lab_new(row, j)
            files[lab] = f"{dp}:{lab}"
            if dz is None or f"px/roll_shared/{lab}/{VERDICT_SIZE}" not in dz.files:
                missing.setdefault(row, []).append(lab)
                continue
            D.rows[lab] = {s: {"roll": dz[f"px/roll_shared/{lab}/{s}"], "one": dz[f"px/one_shared/{lab}/{s}"], "z1": dz[f"z1_std/{lab}/{s}"],
                               "copy": dz[f"z1_std/copy/{s}"]} for s in D.real}
            D.meta[lab] = {"device": (dmeta.get("device") or {}), "label": lab}
    return D, files, missing, dmeta


def diverged(row):
    st = Path(PM_RUNS_ARG[0]) / f"{row.lower()}_s0" / "status.json"
    if row in TF:
        st = Path(PM_RUNS_ARG[0]) / {"E5": "e5_mm", "E4": "e4_train"}[row] / "status.json"
    return st.exists() and f"{row}_s0" in json.load(open(st)).get("diverged", [])


PM_RUNS_ARG = [str(PM_RUNS)]


def card_ok(D, labs):
    gpus = {}
    for lab in labs:
        dev = (D.meta.get(lab) or {}).get("device") or {}
        gpus[lab] = dev.get("gpu") if isinstance(dev, dict) else None
    return all(g and "3090 Ti" in g for g in gpus.values()), gpus


def vframe_state(label, pm_runs):
    comp = Path(pm_runs) / "vframe" / "components.json"
    auto = True
    if comp.exists():
        auto = json.load(open(comp)).get("auto_used", True)
    js = Path(pm_runs) / "vframe" / f"{label}.json"
    if not auto:
        return None, "자동 부분을 쓰지 않음 (눈 확인은 Analyst)"
    if not js.exists():
        return False, "V-frame file 없음"
    return bool(json.load(open(js))["passed"]), None


def mark(D_b, u_x, seed_vals):
    v, lo, hi = D_b["value"], D_b["lo"], D_b["hi"]
    if None in (v, lo, hi, u_x) or not seed_vals:
        return UNDEC
    if v <= -0.10 and hi < 0 and all(u_x < x for x in seed_vals):
        return LESS
    if v >= 0.10 and lo > 0 and all(u_x > x for x in seed_vals):
        return MORE
    if abs(v) < 0.05 and min(seed_vals) <= u_x <= max(seed_vals):
        return SAME
    return UNDEC


def build(D, files, missing, dmeta, args):
    # references
    blabs = D.dlabs
    gate = {lab: R.in_range(D, lab) for lab in D.rows if lab in blabs or lab.startswith(("C_s", "M_s")) or lab.split("_s")[0] in SELF + TF}
    bseeds = sorted({int(l.split("_s")[1][0]) for l in blabs})
    bseed_labs = {s: [l for l in blabs if l.startswith(f"mid4_s{s}_")] for s in bseeds}
    bused = [s for s in bseeds if all(gate[l]["passes"] for l in bseed_labs[s])]
    ref_labs = {"B": {s: bseed_labs[s] for s in bused},
                "C": {k: [F.lab_c(k, j) for j in R.KS if F.lab_c(k, j) in D.rows] for k in F.SEEDS},
                "M": {k: [F.lab_m(k, j) for j in R.KS if F.lab_m(k, j) in D.rows] for k in F.SEEDS}}
    ref_gate = {"B": {"seeds": bseeds, "seeds_used": bused, "rule": "a seed is used when all its checkpoints pass (13.4: seeds 1, 2, 3)"},
                "C": {k: sum(gate[l]["passes"] for l in v) for k, v in ref_labs["C"].items()},
                "M": {k: sum(gate[l]["passes"] for l in v) for k, v in ref_labs["M"].items()}}
    # new rows: read or not
    rows = {}
    for row in SELF + TF:
        ks = R.KS if row in SELF else TF_KS
        labs = [lab_new(row, j) for j in ks]
        rec = {"reference": REF[row], "labels": labs, "files": {l: files.get(l) for l in labs}}
        if row in missing:
            rec.update(read=False, reason="파일 없음", missing=missing[row])
            rows[row] = rec
            continue
        if diverged(row):
            rec.update(read=False, reason=f"{row} 의 gate (학습 발산)")
            rows[row] = rec
            continue
        cok, gpus = card_ok(D, labs)
        rec["cards"] = gpus
        g = {l: dict(gate[l]) for l in labs}
        vf = {}
        for l in labs:
            if row in VFRAME_ROWS:
                v, note = vframe_state(l, args.pm_runs)
                vf[l] = {"passed": v, "note": note}
                g[l]["passes_with_vframe"] = bool(g[l]["passes"] and (v is None or v))
            else:
                g[l]["passes_with_vframe"] = g[l]["passes"]
        n_pass = sum(g[l]["passes_with_vframe"] for l in labs)
        need = 4 if row in SELF else len(labs)
        rec.update(gate={l: {k: g[l][k] for k in ("G1", "G2", "G3", "passes", "passes_with_vframe")} for l in labs}, vframe=vf or None,
                   gate_count=n_pass, gate_need=need, gate_count_without_vframe=sum(g[l]["passes"] for l in labs))
        if not cok:
            rec.update(read=False, reason="V-card (평가 card 가 RTX 3090 Ti 가 아님)")
        elif n_pass < need:
            vfail = row in VFRAME_ROWS and rec["gate_count_without_vframe"] >= need
            rec.update(read=False, reason=f"{row} 의 gate" + (" (gate 의 수는 넘었으나 V-frame 에서 실패)" if vfail else ""))
        else:
            rec.update(read=True, reason=None)
        rows[row] = rec
    # values and marks per size
    all_new = [l for row in rows for l in rows[row]["labels"] if l in D.rows]
    sizes, marks, narrative = {}, {}, {}
    for s, name in SIZES.items():
        dr = R.oor_draws(D, s, blabs + [l for v in ref_labs["C"].values() for l in v] + [l for v in ref_labs["M"].values() for l in v] + all_new)
        vread_ok = 0.90 <= float(dr[blabs[0]]["PE"][0]) <= 1.10
        seed_draws = {r: {k: np.mean([dr[l]["u_roll"] for l in labs_], 0) for k, labs_ in ref_labs[r].items() if labs_} for r in ("B", "C", "M")}
        ref_draws = {r: np.mean(list(v.values()), 0) for r, v in seed_draws.items()}
        rec = {"size": name, "d": R.band(dr["d"]), "P_EncDec": R.fl(dr[blabs[0]]["PE"][0]), "V-read-D": vread_ok,
               "references": {r: {"value": R.band(ref_draws[r]), "seeds": {k: R.fl(v[0]) for k, v in seed_draws[r].items()}} for r in ref_draws}, "rows": {}}
        for row, rr in rows.items():
            labs = [l for l in rr["labels"] if l in D.rows]
            if not labs:
                rec["rows"][row] = None
                marks.setdefault(row, {})[name] = f"읽지 않음 ({rr['reason']})"
                continue
            ux = np.mean([dr[l]["u_roll"] for l in labs], 0)
            ref = REF[row]
            Dx = ux - ref_draws[ref]
            out = {"u": R.band(ux), "D_vs_ref": R.band(Dx), "run_checkpoints": {l: R.fl(dr[l]["u_roll"][0]) for l in labs}}
            if row in ("E3", "E6"):
                out["D_vs_C"] = R.band(ux - ref_draws["C"])
            if not rr["read"]:
                m = f"읽지 않음 ({rr['reason']})"
            elif not vread_ok:
                m = R.NOREAD
            else:
                m = mark(out["D_vs_ref"], out["u"]["value"], list(rec["references"][ref]["seeds"].values()))
            out["mark"] = m
            rec["rows"][row] = out
            marks.setdefault(row, {})[name] = m
        sizes[s] = rec
    for row in rows:
        narrative[row] = {"note": NOTES.get(row)}
    if Path(args.pm_runs, "eval", "e5_choice.json").exists():
        narrative["E5"]["choice"] = json.load(open(Path(args.pm_runs) / "eval" / "e5_choice.json"))
    return {"marks": marks, "verdict_size": SIZES[VERDICT_SIZE], "rows": rows, "references": {"labels": {r: {str(k): v for k, v in ref_labs[r].items()} for r in ref_labs},
            "gate": ref_gate}, "sizes": sizes, "narrative": narrative, "verdicts": None,
            "verdicts_note": "후보 L, V, R, F, T 의 판정은 CPU 행 (E1, E2, E7, F1, T2) 이 나온 뒤 report 의 다음 판에서 낸다", "label": "seed 하나 (예비)",
            "mark_words": {"less": LESS, "more": MORE, "same": SAME, "undecided": UNDEC}}


def tables(V):
    L = ["# PT-C mechanism: marks (design 4.1; seed 0, preliminary)", "", "| row | ref | gate | " + " | ".join(f"{n} 배" for n in SIZES.values()) + " |",
         "|---|---|---|" + "---|" * len(SIZES)]
    for row, rr in V["rows"].items():
        g = f"{rr.get('gate_count', '-')}/{rr.get('gate_need', '-')}" if "gate_count" in rr else rr.get("reason") or "-"
        L.append(f"| {row} | {rr['reference']} | {g} | " + " | ".join(V["marks"].get(row, {}).get(n, "-") for n in SIZES.values()) + " |")
    L += ["", "D_X = u(X) - u(ref); 4.2 배가 판정 크기, 2.00 배와 2.48 배는 서술 (설계 4.1). 후보의 판정은 다음 판."]
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mid4_eval", default=str(MID4_EVAL))
    ap.add_argument("--pm_runs", default=str(PM_RUNS))
    ap.add_argument("--vread", default=str(VREAD))
    ap.add_argument("--counts", default=str(COUNTS))
    a = ap.parse_args(argv)
    out = Path(a.out)
    if (out / "values.json").exists():
        raise SystemExit(f"{out}/values.json exists: never overwritten")
    PM_RUNS_ARG[0] = a.pm_runs
    inputs = {p: R.sha256(p) for p in (a.vread, a.counts)}
    D, files, missing, dmeta = load(a)
    V = build(D, files, missing, dmeta, a)
    V["inputs_sha256"] = inputs
    V["inputs_unchanged"] = all(R.sha256(p) == h for p, h in inputs.items())
    V["code_sha256"] = {"pm_report.py": R.sha256(__file__), "m4_report.py": R.sha256(R.__file__), "m4_report_f.py": R.sha256(F.__file__)}
    V["utc"] = utc()
    out.mkdir(parents=True, exist_ok=True)
    (out / "values.json").write_text(json.dumps(V, indent=1, ensure_ascii=False))
    (out / "tables.md").write_text(tables(V))
    print(f"report: {out}/values.json", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
