"""multi-amount on sand_sim with PT-C-TF: the report of design results/lab/design/20261209_multi_amount 38, 39 (Lab 2026-12-09; Coder1). Seed 0.
usage: python ma_report_tf.py --runs <sand seed-0 folder> --out <dir> [--motion_runs <folder>]      (numpy only; never overwritten)
<runs>/eval holds the PT-C and DINO-WM files (ma_eval.py or ma_eval_v2.py) and the PTCTF files (ma_eval_v3.py).
Every quantity of the one-seed report is ma_report_v4's, called with the rows PTCTF_single and PTCTF_multi added (gate as PT-C: 4 of 5 checkpoints) and with
these pairs (X - Y) added to its own three:
  H-TF-sand (multi) = PTCTF multi - PTC multi; H-TF-sand (single) = PTCTF single - PTC single; H-width-TF = PTCTF multi - PTCTF single   (38.4: a200, W1)
  descriptive: PTCTF - DINO-WM of the same training amounts.
The verdict words here are this report's own computation; the sealed reader gives the lab's verdicts.
38.3: b_a(W) = mean over the window's steps of ln(P_roll / P_EncDec) (signed; steps without Enc-Dec sand left out; "-inf" when the rollout has none), per row,
  training amount and window, the mean of the checkpoints. Motion m_a(W) = sum move/pred / sum move/real over episodes and the window's steps, per checkpoint,
  then the mean; only files of ma_eval_v3 hold it.
39: --motion_runs = the second run of PT-C single and multi (run_ma_motion.sh, another folder): their m is read from it (descriptive); beside it the R of the
  second run against the R of the verdict files, per amount and window, and whether every one is within a relative 1e-3.
  Copy (frame 3 unchanged): its pixel count is Enc-Dec's at frame 3; R and e by the same code and bootstrap draws as the rows.
  Notes on the two H-TF-sand comparisons whose mark is "X keeps more": (b) in that window, PT-C-TF's b is > 0 and larger than the paired PT-C's on every
  training amount; (m) PT-C-TF's m(W1) is below 0.5 on a200 or on a training amount."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

import ma_report_v4 as R4

TF_ROWS = ("PTCTF_single", "PTCTF_multi")
TF_VERDICTS = {"H-TF-sand (multi)": ("PTCTF_multi", "PTC_multi"), "H-TF-sand (single)": ("PTCTF_single", "PTC_single"), "H-width-TF": ("PTCTF_multi", "PTCTF_single")}
EXTRA = {"PT-C-TF vs DINO-WM (multi)": ("PTCTF_multi", "DINOWM_multi"), "PT-C-TF vs DINO-WM (single)": ("PTCTF_single", "DINOWM_single")}
NOTE_B = "범위 안에서 크게 그리는 치우침과 가르지 않음"
NOTE_M = "덜 움직여 양이 남는 것과 가르지 않음"
M_LIMIT = 0.5
MOTION_ROWS = ("PTC_single", "PTC_multi")  # design 39
REL_LIMIT = 1e-3


def load(runs):
    """(full files, token files) of ma_report_v4.load, with the PTCTF files"""
    import glob
    import os
    import re
    full, tok = R4.load(runs)
    for p in sorted(glob.glob(str(Path(runs) / "eval" / "PTCTF_*.npz"))):
        m = re.fullmatch(r"PTCTF_(single|multi)_e(\d+)(_tok)?\.npz", os.path.basename(p))
        if m:
            row, ck = f"PTCTF_{m[1]}", int(m[2])
            z = dict(np.load(p, allow_pickle=False))
            if not m[3]:
                full.setdefault(row, {})[ck] = z
                tok.setdefault(row, {})[ck] = z
            else:
                tok.setdefault(row, {}).setdefault(ck, z)
    return full, tok


def build(files):
    """ma_report_v4.build with the PT-C-TF gate count and the added pairs; its module settings are put back"""
    keep = dict(R4.VERDICTS), dict(R4.NEED)
    R4.VERDICTS.update({**TF_VERDICTS, **EXTRA})
    R4.NEED["PTCTF"] = R4.NEED["PTC"]
    try:
        return R4.build(files)
    finally:
        R4.VERDICTS.clear()
        R4.VERDICTS.update(keep[0])
        R4.NEED.clear()
        R4.NEED.update(keep[1])


def b_of(cks, com, a, steps):
    """38.3 b of a row: mean of the checkpoints; None without a step, "-inf" when a rollout has no sand where Enc-Dec has"""
    steps = [k for k, zero in zip(steps, R4.ed_zero(com, a, steps)) if not zero]
    if not steps:
        return None
    vals = []
    for z in cks.values():
        p = z[f"px/roll/{a}"][:, steps].mean(0)
        if (p == 0).any():
            return "-inf"
        vals.append(float(np.mean(np.log(p / com[a][2][:, steps].mean(0)))))
    return float(np.mean(vals))


def m_of(cks, a, steps):
    """38.3 m of a row: per checkpoint sum pred / sum real over episodes and steps, then the mean; None without the keys"""
    vals = []
    for z in cks.values():
        if f"move/pred/{a}" not in z:
            return None
        num, den = float(z[f"move/pred/{a}"][:, steps].sum()), float(z[f"move/real/{a}"][:, steps].sum())
        if not (den > 0 and math.isfinite(num)):
            return None
        vals.append(num / den)
    return float(np.mean(vals)) if vals else None


def copy_part(com, amounts):
    """R and e of the copy of frame 3 (its pixels: Enc-Dec at frame 3)"""
    fake = {f"px/roll/{a}": np.repeat(com[a][2][:, 3:4], R4.T, axis=1) for a in amounts}
    W = {a: R4.weights_pair(len(com[a][0]), len(com[R4.REF][0])) for a in amounts if a != R4.REF}
    out = {}
    for w, steps in R4.WINDOWS.items():
        steps = list(steps)
        for a in amounts:
            rec = {"e": R4.e_amount(fake, com, a, steps)}
            if a != R4.REF:
                v, n = R4.retention({0: fake}, com, a, steps, W[a])
                rec["R"] = {"steps_used": n, **(R4.interval(v) if v is not None else {"value": None})}
            out.setdefault(w, {})[a] = rec
    return out


def notes(v, name, w, a):
    """the note lines of 38.3 for one comparison of an H-TF-sand pair"""
    x, y = TF_VERDICTS[name]
    c = v["comparisons"][name][w][a]
    if name == "H-width-TF" or c.get("mark") != R4.MORE or c.get("not_read"):
        return []
    trained = R4.TRAINED[x.split("_")[1]]
    out = []
    bx, by = ({t: v["b"].get(r, {}).get(t, {}).get(w) for t in trained} for r in (x, y))
    if all(isinstance(bx[t], float) and isinstance(by[t], float) and bx[t] > 0 and bx[t] > by[t] for t in trained):
        out.append(NOTE_B)
    ms = [v["m"].get(x, {}).get(t, {}).get("W1") for t in (R4.JUDGED, *trained)]
    if any(m is not None and m < M_LIMIT for m in ms):
        out.append(NOTE_M)
    elif any(m is None for m in ms):
        out.append("m 없음 (단서 읽지 못함)")
    return out


def motion_check(full, motion, com, amounts):
    """design 39: R of the second run against R of the verdict files (point values), per row, window and amount"""
    W = {a: R4.weights_pair(len(com[a][0]), len(com[R4.REF][0]), draws=0) for a in amounts if a != R4.REF}
    out, rels = {}, []
    for row in MOTION_ROWS:
        if row not in full or row not in motion:
            continue
        if sorted(motion[row]) != sorted(full[row]):
            raise SystemExit(f"{row}: the second run has checkpoints {sorted(motion[row])}, the verdict files {sorted(full[row])}")
        for w, steps in R4.WINDOWS.items():
            steps = list(steps)
            for a in W:
                one, two = (R4.retention(f[row], com, a, steps, W[a])[0] for f in (full, motion))
                if one is None:
                    continue
                x, y = float(one[0]), float(two[0])
                rel = abs(y - x) / abs(x) if x != 0 else (0.0 if y == 0 else float("inf"))
                rels.append(rel)
                out.setdefault(row, {}).setdefault(w, {})[a] = {"R_verdict": R4.fl(x), "R_second": R4.fl(y), "rel": R4.fl(rel)}
    worst = max(rels) if rels else None
    return {"per_row": out, "max_rel": R4.fl(worst), "within_1e-3": None if worst is None else bool(worst <= REL_LIMIT)}


def report(full, tok, motion=None):
    v = build(full)
    com = R4.common(full)
    amounts = v["amounts"]
    v["b"] = {row: {a: {w: b_of(cks, com, a, list(s)) for w, s in R4.WINDOWS.items()} for a in R4.TRAINED[row.split("_")[1]] if a in amounts}
              for row, cks in full.items()}
    motion = {row: cks for row, cks in (motion or {}).items() if row in MOTION_ROWS}
    if motion:
        R4.common({**{f"{r}#1": c for r, c in full.items()}, **{f"{r}#2": c for r, c in motion.items()}})  # the same test set and decoder
        v["motion_check"] = motion_check(full, motion, com, amounts)
    mfiles = {**full, **motion}
    v["m"] = {row: {a: {w: m_of(cks, a, list(s)) for w, s in R4.WINDOWS.items()} for a in amounts}
              for row, cks in mfiles.items() if any(f"move/pred/{R4.REF}" in z for z in cks.values())}
    v["copy"] = copy_part(com, amounts)
    for name in TF_VERDICTS:
        for w, per in v["comparisons"].get(name, {}).items():
            for a, c in per.items():
                c["notes"] = notes(v, name, w, a)
    verdicts = {}
    for name, (x, y) in TF_VERDICTS.items():
        s = v["verdicts"][name]
        if x not in full or y not in full:
            s = f"읽지 않음 ({', '.join(r for r in (x, y) if r not in full)} 없음)"
        else:
            extra = v["comparisons"][name]["W1"].get(R4.JUDGED, {}).get("notes", [])
            s += "".join(f"; {n}" for n in extra)
        verdicts[name] = s
    v["verdicts_one_seed"] = {k: s for k, s in v["verdicts"].items() if k not in TF_VERDICTS and k not in EXTRA}
    v["verdicts"] = verdicts
    v["tokens"] = R4.token_part(tok)
    return v


def f3(x):
    return "–" if x is None else x if isinstance(x, str) else f"{x:.3f}"


def tables(v):
    amounts = v["amounts"]
    others = [a for a in amounts if a != R4.REF]
    L = ["# sand_sim: PT-C-TF (design 38; seed 0, preliminary)", "", "Computed by this report (a200, W1); the lab's verdicts are the sealed reader's:", ""]
    L += [f"- {k}: {s}" for k, s in v["verdicts"].items()]
    L += ["", "## Gates", "", "| row | passing / checkpoints | passes |", "|---|---|---|"]
    L += [f"| {r} | {'–' if g.get('tool') else g['passing']} / {g['checkpoints']} | {R4.TOOL_GATE if g.get('tool') else g['passes']} |" for r, g in v["gate"].items()]
    for w, rows in v["R"].items():
        for px, title in (("roll", "rollout"), ("one", "one step")):
            L += ["", f"## R, {title}, {w}", "", "| row | " + " | ".join(others) + " |", "|---|" + "---|" * len(others)]
            for row, per in rows.items():
                L.append(f"| {row} | " + " | ".join(f"{f3(per[a][px]['value'])} [{f3(per[a][px].get('lo'))}, {f3(per[a][px].get('hi'))}]" for a in others) + " |")
        L += ["", f"## R, copy of frame 3, {w}", "", "| " + " | ".join(others) + " |", "|" + "---|" * len(others),
              "| " + " | ".join(f"{f3(v['copy'][w][a]['R']['value'])} [{f3(v['copy'][w][a]['R'].get('lo'))}, {f3(v['copy'][w][a]['R'].get('hi'))}]" for a in others) + " |"]
    L += ["", "## Comparisons (X − Y)", "", "| comparison | window | amount | D | interval | mark | notes | not read |", "|---|---|---|---|---|---|---|---|"]
    for name in (*TF_VERDICTS, *EXTRA):
        for w, per in v["comparisons"].get(name, {}).items():
            for a, c in per.items():
                why = c.get("not_read", []) + [f"{r} 의 gate {R4.TOOL_GATE}" for r in c.get("tool_gate", [])]
                L.append(f"| {name} | {w} | {a} | {f3(c.get('value'))} | [{f3(c.get('lo'))}, {f3(c.get('hi'))}] | {c.get('mark') or c.get('reason')} | "
                         f"{'; '.join(c.get('notes', []))} | {', '.join(why)} |")
    L += ["", "## e (rollout amount error)", "", "| row | window | " + " | ".join(amounts) + " |", "|---|---|" + "---|" * len(amounts)]
    for w in R4.WINDOWS:
        L += [f"| {r} | {w} | " + " | ".join(f3(per[a][w]) for a in amounts) + " |" for r, per in v["e"].items()]
        L.append(f"| copy of frame 3 | {w} | " + " | ".join(f3(v["copy"][w][a]["e"]) for a in amounts) + " |")
    L += ["", "## b: signed in-range bias, mean ln(P_roll / P_EncDec) on the training amounts", "", "| row | amount | W1 | W2 | W3 |", "|---|---|---|---|---|"]
    L += [f"| {r} | {a} | " + " | ".join(f3(c[w]) for w in R4.WINDOWS) + " |" for r, per in v["b"].items() for a, c in per.items()]
    L += ["", "## m: motion of the predicted tokens / motion of the real tokens (1 = as real, 0 = stays at frame 3)", "", "| row | amount | W1 | W2 | W3 |", "|---|---|---|---|---|"]
    L += [f"| {r} | {a} | " + " | ".join(f3(c[w]) for w in R4.WINDOWS) + " |" for r, per in v["m"].items() for a, c in per.items()]
    if "motion_check" in v:
        c = v["motion_check"]
        L += ["", f"## Second run of the PT-C rows for m (design 39): R against the verdict files, largest relative difference {c['max_rel']}, "
                  f"within 1e-3: {c['within_1e-3']}", "", "| row | window | amount | R (verdict files) | R (second run) | relative |", "|---|---|---|---|---|---|"]
        L += [f"| {r} | {w} | {a} | {f3(x['R_verdict'])} | {f3(x['R_second'])} | {x['rel']} |" for r, ws in c["per_row"].items() for w, per in ws.items() for a, x in per.items()]
    L += ["", "V-read (Enc-Dec / Real): " + ", ".join(f"{a} {f3(x)}" for a, x in v["v_read"].items())]
    return "\n".join(L) + "\n" + R4.token_tables(v["tokens"])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--motion_runs", default="")
    args = ap.parse_args(argv)
    out = Path(args.out)
    if (out / "values.json").exists() or (out / "tables.md").exists():
        raise SystemExit(f"{out} has a report: never overwritten")
    full, tok = load(args.runs)
    if not any(r in full for r in TF_ROWS):
        raise SystemExit(f"no PTCTF evaluation file under {args.runs}/eval")
    for row, cks in tok.items():
        for ck, z in cks.items():
            meta = json.loads(str(z["meta"])) if "meta" in z else {}
            if meta.get("seed", 0) or meta.get("env", "sand") != "sand":
                raise SystemExit(f"{row} e{ck}: not a seed-0 sand file")
    motion = load(args.motion_runs)[0] if args.motion_runs else None
    v = report(full, tok, motion)
    out.mkdir(parents=True, exist_ok=True)
    (out / "values.json").write_text(json.dumps(v, indent=1, ensure_ascii=False))
    (out / "tables.md").write_text(tables(v))
    print(f"wrote {out}/values.json, tables.md")


if __name__ == "__main__":
    main()
