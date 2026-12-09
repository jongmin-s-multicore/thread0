"""multi-amount training on sand_sim: the report (design results/lab/design/20261209_multi_amount/design.md 4, 12.1, 12.2, 14.2, 18, 27-33; Coder1 2026-12-08).
v2 (design 27, record 18 b of the Engineer): steps where a group mean P is 0 (ma_report.py stopped with a TypeError there).
  case 1, P_roll(a,k) = 0 with P_EncDec > 0: an infinite error. The checkpoint fails G2; the e cell of (row, a, window) reads "∞ (모래가 사라진 step n/N)",
  n = the window's steps where any checkpoint of the row has no sand, N = the window's steps. Per checkpoint counts: values.json roll_zero_steps.
  case 2, P_EncDec(a,k) = 0 (both 0 included): the measurement tool. The step is left out of e_a, G2 and r_a of every row (r_a also when P_EncDec(1.0,k)
  = 0, since the 1.0 group is in it); counts per window and amount: excluded_P_EncDec_0. Fewer than 4 steps of W1 left: the amount reads
  "읽지 않음 (도구, P_EncDec 0)"; if it is a training amount of a row, that row's gate is "읽지 않음 (도구)" (passes null, not a failure) and the
  verdicts with that row are 가르지 못함. G3, V-read and G-long (sums over the window) are as before.
v3 (design 28-31): G1 is a check of the measurement decoder, used on a row's training amounts only (single a100; multi a075, a100, a150). Its two sums
  leave out the case 2 steps. Outside 0.90-1.10: that row's gate is "읽지 않음 (도구)" (not a failure), its e cells of that amount read
  "읽지 않음 (도구, G1)" in every window, and the verdicts and comparisons with that row are 가르지 못함. For a row that does not train on the amount it is
  a test amount, read by V-read: no reason is put on the amount itself.
v4 (design 33): a row with a tool training amount and a G2 or G3 failure reads as gate first: the gate count is made with G2 and G3 of the row's other
  training amounts; not reached -> "읽지 않음 (<row> 의 gate)" (passes false), reached -> "읽지 않음 (도구)".
Reads the evaluation files <MA_RUNS>/eval/<ROW>_e<k>.npz (ma_eval.py) and writes <MA_RUNS>/report/{values.json, tables.md} (never overwritten). numpy only.

Rows: PTC_single, PTC_multi (checkpoints e26..e30), DINOWM_single, DINOWM_multi (two checkpoints). A row's value is the mean of its checkpoints, draw by draw.
Keys of a file: episodes/<a>, px/{real,encdec,roll,one}/<a> (n, 55) over model frames 0-54 (roll, one NaN at 0-3), z1/<a>, z1copy/<a> (n, 55), edge/<a>,
clip/<a> (n, 55) bool, tokmse/<a> (n, 55), tokret/<a> (55,) (a != a100), meta (json). A <ROW>_e<k>_tok.npz (ma_eval --tokens_only) has no px/encdec,
px/roll, px/one; the token quantities come from either kind of file, everything with pixels from the full files only. a = a050 a075 a100 a125 a150 a200 a300. real and encdec must be the same in every file (one measurement decoder).
Windows (12.2): W1 = k 1-9 = model frames 4-12 (the verdict), W2 = k 10-25 = 13-28, W3 = k 26-50 = 29-53.
Quantities (4.1): P = mean over the group's episodes of the pixel count; r_a(k) = (P_pred(a,k) - P_pred(1.0,k)) / (P_ED(a,k) - P_ED(1.0,k)); R_W(a) = mean of r_a
over the window's steps whose point |P_ED(a) - P_ED(1.0)| >= 256 px (fewer than 4 such steps: not read). e_a(W) = mean over k of |ln(P_roll(a,k) / P_ED(a,k))|.
Bootstrap (4.3): per amount a new default_rng(0), the group of a first and then the 1.0 group, 10,000 draws, the same draws for every row and checkpoint;
95 % percentile interval. Marks of D = R(X) - R(Y): more (D >= 0.10 and lo > 0), same (|D| < 0.05 and the interval inside +-0.10), less (D <= -0.10 and hi < 0),
else undecided.
Gates (4.2), per checkpoint, over the row's training amounts (single a100; multi a075 a100 a150): G1 sum ED / sum real (model 4-12) in 0.90-1.10; G2 e_a(W1)
<= 0.10; G3 E1 <= 0.80 (E1 = mean over episodes of mean z1[4..12] / mean z1copy[4..12]). PT-C passes with >= 4 of its 5 checkpoints, DINO-WM with both; a row
with fewer files than that is missing. V-read: per test amount sum ED / sum real (4-12) >= 0.70. G-long (12.2), W2 and W3: on a100, |ln(sum roll / sum ED)| over
the window <= 0.20, counted over checkpoints like the gate.
Verdicts (4.4, amount a200, window W1): H-width (DINO-WM) and (PT-C): D = R(multi) - R(single); H-model: D = R(PT-C multi) - R(DINO-WM multi). true = X keeps
more; false = same or less; else undecided; a row that fails its gate -> "읽지 않음"; V-read or the small difference of a200 -> "읽지 않음".
Narrative without the decoder (design 23): E1 of every test amount (W1, W2, W3), tokret (mean over the window's steps) and tokmse (mean over episodes and the
window's steps), each the mean over the row's checkpoints. Without any full file the verdicts are "읽지 않음 (측정 decoder 없음)".
Narrative: the marks of every other amount and of W2, W3, PT-C vs DINO-WM single, R of the one step, e_a, u_a(k) = g/d (g = -ln(P_roll/P_ED) above the training
range, + below; d = |ln(a / a_edge)|), the median share per episode of frames whose real sand touches the 2 px image border (> 0.50 adds the note of 18; W1 of
a200 or a100 over 0.50 adds it to the verdict sentences) and of clipped action steps."""
import argparse
import glob
import json
import os
import re
from pathlib import Path

import numpy as np

AMOUNTS = ("a050", "a075", "a100", "a125", "a150", "a200", "a300")
VALUE = {a: int(a[1:]) / 100 for a in AMOUNTS}
ROWS = ("PTC_single", "PTC_multi", "DINOWM_single", "DINOWM_multi")
TRAINED = {"single": ("a100",), "multi": ("a075", "a100", "a150")}
EDGE = {"single": (1.0, 1.0), "multi": (0.75, 1.5)}  # training range (lo, hi) in amounts
NEED = {"PTC": (4, 5), "DINOWM": (2, 2)}  # passing checkpoints needed, checkpoints expected
T = 55
WINDOWS = {"W1": range(4, 13), "W2": range(13, 29), "W3": range(29, 54)}
REF = "a100"
DRAWS = 10_000
MIN_DIFF, MIN_STEPS = 256.0, 4
MORE, SAME, LESS, UNDEC = "X keeps more", "no difference", "X keeps less", "undecided"
VERDICTS = {"H-width (DINO-WM)": ("DINOWM_multi", "DINOWM_single"), "H-width (PT-C)": ("PTC_multi", "PTC_single"), "H-model": ("PTC_multi", "DINOWM_multi")}
JUDGED = "a200"
TOOL = "읽지 않음 (도구, P_EncDec 0)"
TOOL_GATE = "읽지 않음 (도구)"
TOOL_G1 = "읽지 않음 (도구, G1)"


def fl(x):
    if x is None:
        return None
    x = float(x)
    return x if np.isfinite(x) else None


def kind(row):
    return row.split("_")[0], row.split("_")[1]


def load(runs):
    """(full files, token files): the token quantities of a checkpoint are taken from its full file when there is one"""
    full, tok = {}, {}
    for p in sorted(glob.glob(str(Path(runs) / "eval" / "*.npz"))):
        m = re.fullmatch(r"(PTC|DINOWM)_(single|multi)_e(\d+)(_tok)?\.npz", os.path.basename(p))
        if m:
            row, ck = f"{m[1]}_{m[2]}", int(m[3])
            z = dict(np.load(p, allow_pickle=False))
            if not m[4]:
                full.setdefault(row, {})[ck] = z
                tok.setdefault(row, {})[ck] = z
            else:
                tok.setdefault(row, {}).setdefault(ck, z)
    return full, tok


def token_part(tok):
    out = {}
    for row, cks in tok.items():
        for a in AMOUNTS:
            zs = [z for z in cks.values() if f"tokmse/{a}" in z]
            if not zs:
                continue
            for w, s in WINDOWS.items():
                s = list(s)
                with np.errstate(all="ignore"):
                    e1 = fl(np.mean([(z[f"z1/{a}"][:, s].mean(1) / z[f"z1copy/{a}"][:, s].mean(1)).mean() for z in zs]))
                rec = {"E1": e1, "tokmse": fl(np.mean([z[f"tokmse/{a}"][:, s].mean() for z in zs])),
                       "tokret": None if a == REF else fl(np.mean([z[f"tokret/{a}"][s].mean() for z in zs])), "checkpoints": len(zs)}
                out.setdefault(w, {}).setdefault(row, {})[a] = rec
    return out


def common(files):
    """episodes, real and ED of every amount; every file must agree (same test set, same measurement decoder)"""
    first = {}
    for row, cks in files.items():
        for ck, z in cks.items():
            for a in AMOUNTS:
                if f"episodes/{a}" not in z:
                    continue
                got = (z[f"episodes/{a}"], z[f"px/real/{a}"], z[f"px/encdec/{a}"])
                if a not in first:
                    first[a] = got
                elif not all(np.array_equal(x, y) for x, y in zip(first[a], got)):
                    raise SystemExit(f"{row} e{ck} {a}: episodes, real or encdec differ from the other files")
                assert got[1].shape == got[2].shape == (len(got[0]), T), (row, ck, a, got[1].shape)
    if REF not in first:
        raise SystemExit("no file holds the 1.0 group")
    return first


def weights_pair(n_s, n_e, draws=DRAWS):
    """as m4_report.weights_pair: a new default_rng(0), the amount's draws first, then the 1.0 group's; row 0 is the point value"""
    rng = np.random.default_rng(0)
    ws, we = np.ones((draws + 1, n_s)), np.ones((draws + 1, n_e))
    ws[1:] = rng.multinomial(n_s, np.full(n_s, 1.0 / n_s), size=draws)
    we[1:] = rng.multinomial(n_e, np.full(n_e, 1.0 / n_e), size=draws)
    return ws, we


def means(W, x, steps):
    """weighted group mean of x (n, T) at the steps -> (draws + 1, len(steps))"""
    v = np.asarray(x, np.float64)[:, steps]
    if not np.isfinite(v).all():
        raise SystemExit("a pixel count is not finite inside the window")
    return (W @ v) / v.shape[0]


def ed_zero(com, a, steps):
    """True at the steps where the group mean of Enc-Dec is 0 (design 27, case 2)"""
    return com[a][2][:, steps].mean(0) == 0


def tool_unread(com, a):
    w1 = list(WINDOWS["W1"])
    return bool(len(w1) - ed_zero(com, a, w1).sum() < MIN_STEPS)


def g1_of(com, a):
    """sum Enc-Dec / sum real over the W1 steps where Enc-Dec has sand (design 28)"""
    keep = [k for k, zero in zip(WINDOWS["W1"], ed_zero(com, a, list(WINDOWS["W1"]))) if not zero]
    if not keep:
        return None
    with np.errstate(all="ignore"):
        return fl(com[a][2][:, keep].sum() / com[a][1][:, keep].sum())


def tool_reason(com, a, trained=()):
    """why the measurement tool cannot read the amount for a row with these training amounts, or None"""
    if tool_unread(com, a):
        return TOOL
    if a in trained:
        g1 = g1_of(com, a)
        if g1 is None or not 0.90 <= g1 <= 1.10:
            return TOOL_G1
    return None


def roll_zero(z, com, a, steps):
    """steps with sand in Enc-Dec and none in the rollout (design 27, case 1)"""
    gone = (z[f"px/roll/{a}"][:, steps].mean(0) == 0) & ~ed_zero(com, a, steps)
    return [k for k, g in zip(steps, gone) if g]


def e_cell(cks, com, a, steps, trained):
    if tool_reason(com, a, trained):
        return tool_reason(com, a, trained)
    gone = {k for z in cks.values() for k in roll_zero(z, com, a, steps)}
    if gone:
        return f"∞ (모래가 사라진 step {len(gone)}/{len(steps)})"
    v = [e_amount(z, com, a, steps) for z in cks.values()]
    return None if any(x is None for x in v) else fl(np.mean(v))


def retention(files_row, com, a, steps, W, kind_px="roll"):
    """-> (draws + 1,) R of the row (mean over checkpoints) and the number of valid steps; None when fewer than MIN_STEPS"""
    ws, we = W
    d_ed = means(ws, com[a][2], steps) - means(we, com[REF][2], steps)
    valid = (np.abs(d_ed[0]) >= MIN_DIFF) & ~ed_zero(com, a, steps) & ~ed_zero(com, REF, steps)
    if valid.sum() < MIN_STEPS:
        return None, int(valid.sum())
    out = []
    for z in files_row.values():
        d_p = means(ws, z[f"px/{kind_px}/{a}"], steps) - means(we, z[f"px/{kind_px}/{REF}"], steps)
        with np.errstate(all="ignore"):
            out.append((d_p[:, valid] / d_ed[:, valid]).mean(1))
    return np.mean(out, 0), int(valid.sum())


def interval(v):
    d = v[1:][np.isfinite(v[1:])]
    lo, hi = np.percentile(d, [2.5, 97.5]) if len(d) else (np.nan, np.nan)
    return {"value": fl(v[0]), "lo": fl(lo), "hi": fl(hi), "nan_draws": int(len(v) - 1 - len(d))}


def mark(b):
    v, lo, hi = b["value"], b["lo"], b["hi"]
    if None in (v, lo, hi):
        return UNDEC
    if v >= 0.10 and lo > 0:
        return MORE
    if v <= -0.10 and hi < 0:
        return LESS
    if abs(v) < 0.05 and lo >= -0.10 and hi <= 0.10:
        return SAME
    return UNDEC


def e_amount(z, com, a, steps):
    """None: a step without sand in the rollout (case 1, infinite), or no step left (case 2)"""
    steps = [k for k, zero in zip(steps, ed_zero(com, a, steps)) if not zero]
    if not steps:
        return None
    with np.errstate(all="ignore"):
        return fl(np.mean(np.abs(np.log(z[f"px/roll/{a}"][:, steps].mean(0) / com[a][2][:, steps].mean(0)))))


def gate_ck(z, com, trained):
    w1 = list(WINDOWS["W1"])
    res = {}
    for a in trained:
        if a not in com:  # a trained amount without a test set: the gate cannot be read
            res[a] = {"passes": False, "missing": True}
            continue
        if tool_unread(com, a):
            res[a] = {"passes": None, "tool": True, "why": TOOL}
            continue
        g1 = g1_of(com, a)
        g2 = e_amount(z, com, a, w1)
        with np.errstate(all="ignore"):
            e1 = z[f"z1/{a}"][:, w1].mean(1) / z[f"z1copy/{a}"][:, w1].mean(1)
        g3 = fl(e1.mean())
        if tool_reason(com, a, trained):  # G1 outside the range: the decoder, not the model
            res[a] = {"G1": g1, "G2": g2, "G3": g3, "passes": None, "tool": True, "why": TOOL_G1}
            continue
        res[a] = {"G1": g1, "G2": g2, "G3": g3, "passes": bool(g2 is not None and g2 <= 0.10 and g3 is not None and g3 <= 0.80)}
    tool = any(r.get("tool", False) for r in res.values())
    rest = all(r["passes"] for r in res.values() if not r.get("tool"))
    return {"amounts": res, "passes": None if tool else rest, "tool": tool, "passes_without_tool": rest}


def count_rule(row, passes):
    need, expected = NEED[kind(row)[0]]
    return {"checkpoints": len(passes), "expected": expected, "passing": int(sum(passes)), "missing": len(passes) < expected,
            "passes": bool(len(passes) >= expected and sum(passes) >= need)}


def shares(com_key, files, a, steps):
    """median over episodes of the share of the window's frames that are True (edge, clip: the same in every file)"""
    z = next((z for cks in files.values() for z in cks.values() if f"{com_key}/{a}" in z), None)
    return None if z is None else fl(np.median(np.asarray(z[f"{com_key}/{a}"], np.float64)[:, steps].mean(1)))


def build(files):
    com = common(files)
    amounts = [a for a in AMOUNTS if a in com]
    W = {a: weights_pair(len(com[a][0]), len(com[REF][0])) for a in amounts if a != REF}
    out = {"amounts": amounts, "episodes": {a: len(com[a][0]) for a in amounts}}
    out["v_read"] = {a: fl(com[a][2][:, list(WINDOWS["W1"])].sum() / com[a][1][:, list(WINDOWS["W1"])].sum()) for a in amounts}
    out["gate"], out["g_long"] = {}, {}
    for row, cks in files.items():
        trained = TRAINED[kind(row)[1]]
        per = {f"e{k}": gate_ck(z, com, trained) for k, z in sorted(cks.items())}
        out["gate"][row] = {**count_rule(row, [bool(p["passes"]) for p in per.values()]), "per_checkpoint": per}
        if any(p["tool"] for p in per.values()):  # design 33: the gate comes first
            rest = count_rule(row, [p["passes_without_tool"] for p in per.values()])
            if rest["missing"] or rest["passes"]:
                out["gate"][row].update(passes=None, passing=None, tool=True)
            else:
                out["gate"][row] = {**rest, "per_checkpoint": per}
        for w in ("W2", "W3"):
            steps = list(WINDOWS[w])
            e = {f"e{k}": fl(abs(np.log(z[f"px/roll/{REF}"][:, steps].sum() / com[REF][2][:, steps].sum()))) for k, z in sorted(cks.items())}
            out["g_long"].setdefault(row, {})[w] = {**count_rule(row, [v is not None and v <= 0.20 for v in e.values()]), "e": e}
    out["R"], R_draws = {}, {}
    for w, steps in WINDOWS.items():
        steps = list(steps)
        for row, cks in files.items():
            for a in amounts:
                if a == REF:
                    continue
                for px in ("roll", "one"):
                    v, n = retention(cks, com, a, steps, W[a], px)
                    R_draws[(w, row, a, px)] = v
                    out["R"].setdefault(w, {}).setdefault(row, {}).setdefault(a, {})[px] = {"steps_used": n, **(interval(v) if v is not None else {"value": None})}
    out["e"] = {row: {a: {w: e_cell(cks, com, a, list(s), TRAINED[kind(row)[1]]) for w, s in WINDOWS.items()} for a in amounts} for row, cks in files.items()}
    out["excluded_P_EncDec_0"] = {w: {a: int(ed_zero(com, a, list(s)).sum()) for a in amounts} for w, s in WINDOWS.items()}
    out["tool_unread"] = [a for a in amounts if tool_unread(com, a)]
    out["g1"] = {a: g1_of(com, a) for a in TRAINED["multi"] if a in com}
    out["roll_zero_steps"] = {row: {a: {w: {f"e{k}": len(roll_zero(z, com, a, list(s))) for k, z in sorted(cks.items())} for w, s in WINDOWS.items()}
                                    for a in amounts} for row, cks in files.items()}
    out["u"] = {}
    for row, cks in files.items():
        lo, hi = EDGE[kind(row)[1]]
        for a in amounts:
            x = VALUE[a]
            if lo <= x <= hi:
                continue
            sign, d = (-1.0, np.log(x / hi)) if x > hi else (1.0, np.log(lo / x))
            with np.errstate(all="ignore"):
                curve = np.mean([sign * np.log(z[f"px/roll/{a}"][:, 4:54].mean(0) / com[a][2][:, 4:54].mean(0)) / d for z in cks.values()], 0)
            out["u"].setdefault(row, {})[a] = {"a_edge": hi if x > hi else lo, "k1_to_k50": [fl(v) for v in curve]}
    out["edge_share"] = {w: {a: shares("edge", files, a, list(s)) for a in amounts} for w, s in WINDOWS.items()}
    out["clip_share"] = {w: {a: shares("clip", files, a, list(s)) for a in amounts} for w, s in WINDOWS.items()}

    def compare(x, y, a, w, px="roll"):
        vx, vy = R_draws.get((w, x, a, px)), R_draws.get((w, y, a, px))
        if x not in files or y not in files:
            return {"mark": None, "reason": "row missing"}
        if vx is None or vy is None:
            return {"mark": None, "reason": TOOL if tool_unread(com, a) or tool_unread(com, REF) else "the real difference is small"}
        b = interval(vx - vy)
        return {**b, "mark": mark(b)}

    def reasons(x, y, a, w):
        """-> (reasons not to read, rows whose gate the tool cannot read)"""
        why, tool_rows = [], []
        for r in (x, y):
            g = out["gate"].get(r)
            if g is None or g["missing"]:
                why.append(f"{r} 없음")
            elif g.get("tool"):
                tool_rows.append(r)
                if w != "W1" and not out["g_long"][r][w]["passes"]:
                    why.append(f"{r} 의 범위 안 gate, {w}")
            elif not g["passes"]:
                why.append(f"{r} 의 gate")
            elif w != "W1" and not out["g_long"][r][w]["passes"]:
                why.append(f"{r} 의 범위 안 gate, {w}")
        if out["v_read"].get(a) is None or out["v_read"][a] < 0.70:
            why.append("V-read" if a in amounts else f"{a} 없음")
        if a in amounts and tool_unread(com, a):
            why.append("도구, P_EncDec 0")
        return why, tool_rows

    pairs = {**VERDICTS, "single: PT-C vs DINO-WM": ("PTC_single", "DINOWM_single")}
    out["comparisons"] = {}
    for name, (x, y) in pairs.items():
        for w in WINDOWS:
            for a in amounts:
                if a == REF:
                    continue
                c = compare(x, y, a, w)
                why, tool_rows = reasons(x, y, a, w)
                if why:
                    c["not_read"] = why
                if tool_rows:
                    c["tool_gate"] = tool_rows
                    if not why:
                        c["mark"] = UNDEC
                c["edge_note"] = out["edge_share"][w][a] is not None and out["edge_share"][w][a] > 0.50
                out["comparisons"].setdefault(name, {}).setdefault(w, {})[a] = c
                out["comparisons"][name][w][a]["one_step"] = compare(x, y, a, w, "one")
    out["verdicts"] = {}
    for name, (x, y) in VERDICTS.items():
        if JUDGED not in amounts:
            out["verdicts"][name] = f"읽지 않음 ({JUDGED} 없음)"
            continue
        c = out["comparisons"][name]["W1"][JUDGED]
        if c.get("not_read"):
            v = f"읽지 않음 ({', '.join(c['not_read'])})"
        elif c.get("tool_gate"):
            v = f"가르지 못함 ({', '.join(c['tool_gate'])} 의 gate {TOOL_GATE})"
        elif c.get("reason"):
            v = "읽지 않음 (실제의 차가 작음)"
        else:
            v = {MORE: "참", SAME: "거짓", LESS: "거짓", UNDEC: "가르지 못함"}[c["mark"]]
        notes = [f"화면 끝에 닿은 모래가 많다 (비 {out['edge_share']['W1'][a]:.2f}, {a})" for a in (JUDGED, REF)
                 if out["edge_share"]["W1"].get(a) is not None and out["edge_share"]["W1"][a] > 0.50]
        out["verdicts"][name] = v + ("; " + "; ".join(notes) if notes else "")
    return out


def token_tables(tp):
    f = lambda x: "–" if x is None else f"{x:.4f}"  # noqa: E731
    L = ["", "## Token quantities (design 23, no decoder, narrative)"]
    for w, rows in tp.items():
        L += ["", f"### {w}", "", "| row | amount | E1 | tokret | tokmse |", "|---|---|---|---|---|"]
        L += [f"| {r} | {a} | {f(c['E1'])} | {f(c['tokret'])} | {f(c['tokmse'])} |" for r, per in rows.items() for a, c in per.items()]
    return "\n".join(L) + "\n"


def tables(v):
    f = lambda x: "–" if x is None else x if isinstance(x, str) else f"{x:.3f}"  # noqa: E731
    L = ["# sand_sim: multi-amount report", "", "Verdicts (a200, W1, one seed):", ""]
    L += [f"- {k}: {s}" for k, s in v["verdicts"].items()]
    L += ["", "## Gates", "", "| row | passing / checkpoints | passes |", "|---|---|---|"]
    L += [f"| {r} | {'–' if g.get('tool') else g['passing']} / {g['checkpoints']} | {TOOL_GATE if g.get('tool') else g['passes']} |" for r, g in v["gate"].items()]
    L += ["", "V-read (Enc-Dec / Real): " + ", ".join(f"{a} {f(x)}" for a, x in v["v_read"].items())]
    for w, rows in v["R"].items():
        L += ["", f"## R, rollout, {w}", "", "| row | " + " | ".join(a for a in v["amounts"] if a != REF) + " |", "|---|" + "---|" * (len(v["amounts"]) - 1)]
        for row, per in rows.items():
            L.append(f"| {row} | " + " | ".join(f"{f(per[a]['roll']['value'])} [{f(per[a]['roll'].get('lo'))}, {f(per[a]['roll'].get('hi'))}]" for a in v["amounts"] if a != REF) + " |")
    L += ["", "## Comparisons (X − Y), W1–W3", "", "| comparison | window | amount | D | interval | mark | not read |", "|---|---|---|---|---|---|---|"]
    for name, ws in v["comparisons"].items():
        for w, per in ws.items():
            for a, c in per.items():
                L.append(f"| {name} | {w} | {a} | {f(c.get('value'))} | [{f(c.get('lo'))}, {f(c.get('hi'))}] | {c.get('mark') or c.get('reason')} | {', '.join(c.get('not_read', []) + [f'{r} 의 gate {TOOL_GATE}' for r in c.get('tool_gate', [])])} |")
    L += ["", "## e (rollout amount error), W1", "", "| row | " + " | ".join(v["amounts"]) + " |", "|---|" + "---|" * len(v["amounts"])]
    L += [f"| {r} | " + " | ".join(f(per[a]["W1"]) for a in v["amounts"]) + " |" for r, per in v["e"].items()]
    L += ["", "## Steps left out because Enc-Dec has no sand (P_EncDec 0)", ""]
    L += [f"- {w}: " + ", ".join(f"{a} {n}" for a, n in v["excluded_P_EncDec_0"][w].items()) for w in WINDOWS]
    L += ["", "## Share of frames: sand at the image border / clipped actions (median over episodes)", ""]
    for w in WINDOWS:
        L.append(f"- {w}: border " + ", ".join(f"{a} {f(x)}" for a, x in v["edge_share"][w].items()) + "; clip " + ", ".join(f"{a} {f(x)}" for a, x in v["clip_share"][w].items()))
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=os.environ.get("MA_RUNS") or str(Path(__file__).resolve().parents[2] / "runs" / "multi_amount" / "sand"))
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)
    out = Path(args.out or Path(args.runs) / "report")
    if (out / "values.json").exists() or (out / "tables.md").exists():
        raise SystemExit(f"{out} has a report: never overwritten")
    full, tok = load(args.runs)
    if not tok:
        raise SystemExit(f"no evaluation file under {args.runs}/eval")
    tp = token_part(tok)
    if full:
        v = build(full)
        text = tables(v)
    else:
        v = {"verdicts": {k: "읽지 않음 (측정 decoder 없음)" for k in VERDICTS}}
        text = "# sand_sim: multi-amount report (no measurement decoder)\n\n" + "".join(f"- {k}: {s}\n" for k, s in v["verdicts"].items())
    v["tokens"] = tp
    out.mkdir(parents=True, exist_ok=True)
    (out / "values.json").write_text(json.dumps(v, indent=1, ensure_ascii=False))
    (out / "tables.md").write_text(text + token_tables(tp))
    print(f"wrote {out}/values.json, tables.md")


if __name__ == "__main__":
    main()
