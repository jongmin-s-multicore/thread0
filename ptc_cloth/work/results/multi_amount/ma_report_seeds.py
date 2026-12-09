"""multi-amount: descriptive tables over one or two training seeds, sand_sim or water_sim (design results/lab/design/20261209_multi_amount 4, 36.2, 36.3;
Lab 2026-12-09; Coder1). The verdicts are the sealed reader's (the Analyst): this report writes no mark and no verdict.
usage: python ma_report_seeds.py --env sand|water --seed0 <dir> [--seed1 <dir>] --out <dir> [--spill spill.json]      (numpy only; never overwritten)
  <dir> holds eval/<ROW>_e<k>.npz of ma_eval.py / ma_eval_v2.py (sand seed 0: runs/multi_amount/sand, seed 1: runs/multi_amount/sand/seed1).
Per seed every quantity is ma_report_v4's (imported, unchanged): gates, G-long, V-read, R, e, u, border and clip shares, token quantities.
Over the seeds (36.2): a row's value = the mean over the seeds that pass its gate (W2, W3: also G-long of that window) of the seed's R (checkpoint mean),
draw by draw with the same bootstrap draws for every row, seed and checkpoint (ma_report_v4.weights_pair). A seed whose gate the tool cannot read is left out
and named. D = value(X) - value(Y) with its interval; beside it the seed values of X and Y and the differences of the same seed numbers.
water: "모래" in the v4 texts reads "물"; --spill (ma_water_spill.py) adds the note of 36.3 for an amount whose fallen-water pixel share is over 1 %."""
import argparse
import json
from pathlib import Path

import numpy as np

import ma_report_v4 as R4

PAIRS = {**R4.VERDICTS, "single: PT-C vs DINO-WM": ("PTC_single", "DINOWM_single")}
SPILL_LIMIT = 0.01


def seed_files(folder, env, seed):
    full, tok = R4.load(folder)
    if not tok:
        raise SystemExit(f"no evaluation file under {folder}/eval")
    for row, cks in tok.items():
        for ck, z in cks.items():
            m = json.loads(str(z["meta"])) if "meta" in z else {}
            if m.get("env", "sand") != env or m.get("seed", 0) != seed:
                raise SystemExit(f"{folder}: {row} e{ck} is env {m.get('env', 'sand')} seed {m.get('seed', 0)}, not env {env} seed {seed}")
    return full, tok


def left_out(one, row, w):
    """why a seed does not enter the row's value in the window, or None; one = that seed's ma_report_v4.build"""
    g = one["gate"].get(row)
    if g is None:
        return "no files"
    if g["missing"]:
        return "checkpoints missing"
    if g.get("tool"):
        return "gate: 도구"
    if not g["passes"]:
        return "gate"
    if w != "W1" and not one["g_long"][row][w]["passes"]:
        return f"G-long {w}"
    return None


def combine(full, per):
    """full = {seed: {row: {ck: file}}}, per = {seed: build()} -> (rows table, draw vectors of the row values)"""
    com = R4.common({f"{row}#s{k}": cks for k, f in full.items() for row, cks in f.items()})  # one test set and decoder for all seeds
    amounts = [a for a in R4.AMOUNTS if a in com]
    W = {a: R4.weights_pair(len(com[a][0]), len(com[R4.REF][0])) for a in amounts if a != R4.REF}
    rows, draws = {}, {}
    for w, steps in R4.WINDOWS.items():
        steps = list(steps)
        for row in R4.ROWS:
            if not any(row in f for f in full.values()):
                continue
            why = {k: left_out(per[k], row, w) for k in full}
            for a in amounts:
                if a == R4.REF:
                    continue
                for px in ("roll", "one"):
                    v = {k: R4.retention(f[row], com, a, steps, W[a], px)[0] for k, f in full.items() if row in f}
                    used = [k for k in v if why[k] is None and v[k] is not None]
                    mean = np.mean([v[k] for k in used], 0) if used else None
                    draws[(w, row, a, px)] = (mean, {k: None if x is None else R4.fl(x[0]) for k, x in v.items()}, used)
                    rows.setdefault(w, {}).setdefault(row, {}).setdefault(a, {})[px] = {
                        "seeds_used": used, "left_out": {k: x for k, x in why.items() if x}, "per_seed": draws[(w, row, a, px)][1],
                        **(R4.interval(mean) if mean is not None else {"value": None})}
    return com, amounts, rows, draws


def comparisons(com, amounts, per, draws):
    out = {}
    v_read = per[min(per)]["v_read"]
    for name, (x, y) in PAIRS.items():
        for w in R4.WINDOWS:
            for a in amounts:
                if a == R4.REF:
                    continue
                cx, cy = draws.get((w, x, a, "roll")), draws.get((w, y, a, "roll"))
                c = {"X": x, "Y": y, "not_read": []}
                if cx is None or cy is None:
                    c["not_read"].append("row missing")
                else:
                    c.update(X_seeds=cx[1], Y_seeds=cy[1], X_used=cx[2], Y_used=cy[2],
                             same_seed={k: R4.fl(cx[1][k] - cy[1][k]) for k in cx[2] if k in cy[2]})
                    if cx[0] is not None and cy[0] is not None:
                        c.update(R4.interval(cx[0] - cy[0]))
                    else:
                        c["not_read"] += [f"{r}: no seed to read" for r, d in ((x, cx), (y, cy)) if d[0] is None]
                if v_read.get(a) is None or v_read[a] < 0.70:
                    c["not_read"].append("V-read")
                if R4.tool_unread(com, a):
                    c["not_read"].append("도구, P_EncDec 0")
                out.setdefault(name, {}).setdefault(w, {})[a] = c
    return out


def token_mean(toks):
    """{seed: token_part} -> {w: {row: {a: {quantity: {per_seed, mean}}}}} (36.2: the token narratives per seed and their mean)"""
    out = {}
    for k, tp in toks.items():
        for w, rows in tp.items():
            for row, per in rows.items():
                for a, c in per.items():
                    for q in ("E1", "tokret", "tokmse"):
                        out.setdefault(w, {}).setdefault(row, {}).setdefault(a, {}).setdefault(q, {"per_seed": {}})["per_seed"][k] = c[q]
    for rows in out.values():
        for per in rows.values():
            for qs in per.values():
                for d in qs.values():
                    vals = [x for x in d["per_seed"].values() if x is not None]
                    d["mean"] = float(np.mean(vals)) if vals else None
    return out


def spill_notes(spill):
    return {a: f"table 밖 물이 화면에 보임 (비 {s['share']:.3f}, {a}, 앞 {s['episodes']} episode 로 계산)" for a, s in spill.items()
            if s.get("share") is not None and s["share"] > SPILL_LIMIT}


def f3(x):
    return "–" if x is None else x if isinstance(x, str) else f"{x:.3f}"


def per_seed_text(d, used=None):
    return ", ".join(f"s{k} {f3(x)}" + ("" if used is None or k in used else " (뺌)") for k, x in d.items()) or "–"


def tables(v):
    env, seeds, amounts = v["env"], v["seeds"], v["amounts"]
    others = [a for a in amounts if a != R4.REF]
    L = [f"# {env}_sim: multi-amount, seeds {', '.join(map(str, seeds))} (descriptive tables; the verdicts are the sealed reader's)"]
    if v.get("spill_notes"):
        L += [""] + [f"- {s}" for s in v["spill_notes"].values()]
    L += ["", "## Gates per seed", "", "| row | " + " | ".join(f"seed {k}" for k in seeds) + " |", "|---|" + "---|" * len(seeds)]
    for row in R4.ROWS:
        cells = []
        for k in seeds:
            g = v["per_seed"][k]["gate"].get(row)
            cells.append("–" if g is None else "도구" if g.get("tool") else f"{g['passing']} / {g['checkpoints']} {'passes' if g['passes'] else 'fails'}")
        L.append(f"| {row} | " + " | ".join(cells) + " |")
    L += ["", "V-read (Enc-Dec / Real): " + ", ".join(f"{a} {f3(x)}" for a, x in v["per_seed"][seeds[0]]["v_read"].items())]
    for w, rows in v["rows"].items():
        for px, title in (("roll", "rollout"), ("one", "one step")):
            L += ["", f"## R, {title}, {w}: mean of the seeds used [95 %]", "", "| row | " + " | ".join(others) + " |", "|---|" + "---|" * len(others)]
            for row, per in rows.items():
                L.append(f"| {row} | " + " | ".join(f"{f3(per[a][px]['value'])} [{f3(per[a][px].get('lo'))}, {f3(per[a][px].get('hi'))}]" for a in others) + " |")
        L += ["", f"### {w}, rollout, per seed", "", "| row | " + " | ".join(others) + " |", "|---|" + "---|" * len(others)]
        L += [f"| {row} | " + " | ".join(per_seed_text(per[a]["roll"]["per_seed"], per[a]["roll"]["seeds_used"]) for a in others) + " |" for row, per in rows.items()]
    L += ["", "## Differences D = X − Y (rollout)", "", "| comparison | window | amount | D | interval | X per seed | Y per seed | same-seed X − Y | not read |",
          "|---|---|---|---|---|---|---|---|---|"]
    for name, ws in v["comparisons"].items():
        for w, per in ws.items():
            for a, c in per.items():
                L.append(f"| {name} | {w} | {a} | {f3(c.get('value'))} | [{f3(c.get('lo'))}, {f3(c.get('hi'))}] | {per_seed_text(c.get('X_seeds', {}), c.get('X_used'))} | "
                         f"{per_seed_text(c.get('Y_seeds', {}), c.get('Y_used'))} | {per_seed_text(c.get('same_seed', {}))} | {', '.join(c['not_read'])} |")
    L += ["", "## e (rollout amount error) per seed, W1", "", "| row | seed | " + " | ".join(amounts) + " |", "|---|---|" + "---|" * len(amounts)]
    for row in R4.ROWS:
        for k in seeds:
            e = v["per_seed"][k]["e"].get(row)
            if e is not None:
                L.append(f"| {row} | {k} | " + " | ".join(f3(e[a]["W1"]) for a in amounts) + " |")
    first = v["per_seed"][seeds[0]]
    L += ["", "## Share of frames at the image border / clipped actions (median over episodes)", ""]
    for w in R4.WINDOWS:
        L.append(f"- {w}: border " + ", ".join(f"{a} {f3(x)}" for a, x in first["edge_share"][w].items()) + "; clip " + ", ".join(f"{a} {f3(x)}" for a, x in first["clip_share"][w].items()))
    L += ["", "## Token quantities (design 23; per seed, mean)"]
    for w, rows in v["tokens"].items():
        L += ["", f"### {w}", "", "| row | amount | E1 | tokret | tokmse |", "|---|---|---|---|---|"]
        for row, per in rows.items():
            for a, qs in per.items():
                L.append(f"| {row} | {a} | " + " | ".join(f"{f3(qs[q]['mean'])} ({per_seed_text(qs[q]['per_seed'])})" for q in ("E1", "tokret", "tokmse")) + " |")
    text = "\n".join(L) + "\n"
    return text.replace("모래가", "물이") if env == "water" else text


def strip(one):
    """a seed's ma_report_v4.build without its marks and verdicts"""
    return {k: v for k, v in one.items() if k not in ("verdicts", "comparisons")}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", choices=["sand", "water"], required=True)
    ap.add_argument("--seed0", required=True)
    ap.add_argument("--seed1", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--spill", default="")
    args = ap.parse_args(argv)
    out = Path(args.out)
    if (out / "values.json").exists() or (out / "tables.md").exists():
        raise SystemExit(f"{out} has a report: never overwritten")
    if args.spill and args.env != "water":
        raise SystemExit("--spill is for water")
    folders = {0: args.seed0, **({1: args.seed1} if args.seed1 else {})}
    got = {k: seed_files(d, args.env, k) for k, d in folders.items()}
    full = {k: g[0] for k, g in got.items() if g[0]}
    if len(full) != len(folders):
        raise SystemExit(f"a seed has no full evaluation file: {sorted(set(folders) - set(full))}")
    per = {k: R4.build(f) for k, f in full.items()}
    com, amounts, rows, draws = combine(full, per)
    v = {"env": args.env, "seeds": sorted(full), "folders": {k: str(d) for k, d in folders.items()}, "amounts": amounts, "rows": rows,
         "comparisons": comparisons(com, amounts, per, draws), "tokens": token_mean({k: R4.token_part(got[k][1]) for k in full}),
         "per_seed": {k: strip(x) for k, x in per.items()}}
    if args.spill:
        spill = json.load(open(args.spill))["per_amount"]
        v["spill"], v["spill_notes"] = spill, spill_notes(spill)
    out.mkdir(parents=True, exist_ok=True)
    text = json.dumps(v, indent=1, ensure_ascii=False)
    (out / "values.json").write_text(text.replace("모래가", "물이") if args.env == "water" else text)
    (out / "tables.md").write_text(tables(v))
    print(f"wrote {out}/values.json, tables.md")


if __name__ == "__main__":
    main()
