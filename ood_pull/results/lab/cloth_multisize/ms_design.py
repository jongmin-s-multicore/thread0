"""Reference numbers of the cloth multisize design (Appendix A.4 and sections 3.3, 3.4, 8, 9.1, 9.2, 9.4 of
results/lab/design/20261112_cloth_multisize/design.md), recomputed from results/cloth_sim_exp/results_seeds.json (ep15 values of the three existing
runs per configuration), and their comparison with the numbers the Designer wrote (check PC10). CPU, numpy only (Coder, 2026-11-12).

Formulas (A.4)
  R_s       sum over k = 1..12 of the episode mean of the Real cloth pixels of size s (results_seeds.json curves.<s>.real)
  P_bar(s)  mean of the three ind-only runs: size_ratio (rollout) and size_ratio_1 (one step)
  delta(s)  |ln(R_s / R_ind)|        pi(s) = ln P_bar(s) / ln(R_ind / R_s)
  pi_law    linear interpolation (np.interp, constant outside the nodes) of (delta, pi) over the four sizes of the same side:
            large side a125, a160, a200, a248 (edge a160), small side a080, a060, a040, a026 (edge a060)
  Q_law(s)  (R_edge / R_s) ** pi_law(|ln(R_s / R_edge)|)        for the sizes of mid4 beyond its range (a200, a248, a040, a026)
  kept / clamped thresholds of P: Q ** (1/3) and Q ** (2/3)     (u = ln P / ln Q <= 1/3 and >= 2/3)
  L(s)      mean E1 (z1_rel) of the three ind + a026 + a248 runs      D(s) = mean E1 of the three ind-only runs - L(s)       d(s) = |ln area(s)|
  D_law(s)  interpolation of (d, D) over the four same-side sizes at |ln(area(s) / area(edge))|; for the held-out ind the larger of the values at
            d = |ln 0.8| and |ln 1.25| (the neighbours a080 and a125 of mid4)
  E1 thresholds  in-range level L + D_law / 3, degraded L + 2 D_law / 3
  u of a run   ln P_run / ln P_bar (the pull that is left, 3.3); excess share = (E1 of the two-value arm - L) / (E1 of ind only - L)
"""
import re

import numpy as np

from ms_lib import AREA, SIZES

LARGE = ["a125", "a160", "a200", "a248"]
SMALL = ["a080", "a060", "a040", "a026"]
EDGE = {"a200": "a160", "a248": "a160", "a040": "a060", "a026": "a060"}
SIDE = {s: LARGE for s in ("a200", "a248")} | {s: SMALL for s in ("a040", "a026")}
OLD = {"ind_only": "ctrl", "ind_a026": "a026", "ind_a248": "a248", "ref": "a026a248"}  # arm -> configuration name in results_seeds.json
MID4_SIZES = ["a248", "a200", "a040", "a026"]  # the order of the 9.2 and 9.4 tables
NAME = {"a248": "2.48", "a200": "2.00", "a040": "0.40", "a026": "0.26", "ind": "1.00"}


def runs(old, size, arm, measure):
    return np.array(old["per_size"][size]["configs"][OLD[arm]][measure]["runs"], float)


def reference_numbers(old):
    """-> dict of everything the design tables hold, recomputed"""
    R = {s: float(np.sum(old["curves"][s]["real"][1:13])) for s in SIZES}
    Pbar = {s: float(np.mean(runs(old, s, "ind_only", "size_ratio"))) for s in SIZES}
    Pbar1 = {s: float(np.mean(runs(old, s, "ind_only", "size_ratio_1"))) for s in SIZES}
    delta = {s: abs(float(np.log(R[s] / R["ind"]))) for s in SIZES}
    pi = {s: float(np.log(Pbar[s]) / np.log(R["ind"] / R[s])) for s in SIZES if s != "ind"}
    pi1 = {s: float(np.log(Pbar1[s]) / np.log(R["ind"] / R[s])) for s in SIZES if s != "ind"}
    size_tab = {}
    for s in MID4_SIZES:
        t, side = EDGE[s], SIDE[s]
        d_edge = abs(float(np.log(R[s] / R[t])))
        out = {"edge": t, "distance_beyond_edge": d_edge, "drawn_at_edge_size": R[t] / R[s]}
        for tag, p in (("roll", pi), ("one", pi1)):
            pl = float(np.interp(d_edge, [delta[x] for x in side], [p[x] for x in side]))
            q = (R[t] / R[s]) ** pl
            out[f"pi_law_{tag}"], out[f"Q_law_{tag}"] = pl, q
            out[f"kept_{tag}"], out[f"clamped_{tag}"] = q ** (1 / 3), q ** (2 / 3)
        size_tab[s] = out
    L = {s: float(np.mean(runs(old, s, "ref", "z1_rel"))) for s in SIZES}
    D = {s: float(np.mean(runs(old, s, "ind_only", "z1_rel")) - L[s]) for s in SIZES}
    d = {s: abs(float(np.log(AREA[s]))) for s in SIZES}
    e1_tab = {}
    for s in MID4_SIZES:
        side = SIDE[s]
        dl = float(np.interp(abs(float(np.log(AREA[s] / AREA[EDGE[s]]))), [d[x] for x in side], [D[x] for x in side]))
        e1_tab[s] = {"L": L[s], "D_law": dl, "in_range_le": L[s] + dl / 3, "degraded_ge": L[s] + 2 * dl / 3}
    dl = max(float(np.interp(abs(float(np.log(0.8))), [d[x] for x in SMALL], [D[x] for x in SMALL])), float(np.interp(abs(float(np.log(1.25))), [d[x] for x in LARGE], [D[x] for x in LARGE])))
    e1_tab["ind"] = {"L": L["ind"], "D_law": dl, "in_range_le": L["ind"] + dl / 3, "degraded_ge": L["ind"] + 2 * dl / 3}
    # 3.3: u of the two-value arms beyond their range
    u = {}
    for arm, s in (("ind_a026", "a248"), ("ind_a248", "a026")):
        e_two, e_ind = float(np.mean(runs(old, s, arm, "z1_rel"))), float(np.mean(runs(old, s, "ind_only", "z1_rel")))
        u[f"{arm}@{s}"] = {"u_roll": [float(np.log(p) / np.log(Pbar[s])) for p in runs(old, s, arm, "size_ratio")],
                           "u_one": [float(np.log(p) / np.log(Pbar1[s])) for p in runs(old, s, arm, "size_ratio_1")],
                           "e1_excess_two_value": e_two - L[s], "e1_excess_ind_only": e_ind - L[s], "e1_excess_share": (e_two - L[s]) / (e_ind - L[s])}
    # 8: seed spread of the existing arms at ep15 (max - min of three runs) and the band between the two thresholds
    spread = {}
    for s in MID4_SIZES:
        for m, key in (("P_roll", "size_ratio"), ("P_1", "size_ratio_1"), ("E1", "z1_rel")):
            spread[f"{m}@{s}"] = {arm: float(np.ptp(runs(old, s, arm, key))) for arm in OLD}
            tab = size_tab[s]
            spread[f"{m}@{s}"]["band"] = (abs(tab["kept_roll"] - tab["clamped_roll"]) if m == "P_roll" else abs(tab["kept_one"] - tab["clamped_one"]) if m == "P_1"
                                          else e1_tab[s]["degraded_ge"] - e1_tab[s]["in_range_le"])
    # 3.4: E1 of the reference arm at the six sizes between its trained sizes against the line through the trained values in ln(area)
    xs = [np.log(AREA[s]) for s in ("a026", "ind", "a248")]
    ys = [L[s] for s in ("a026", "ind", "a248")]
    above = {s: L[s] - float(np.interp(np.log(AREA[s]), xs, ys)) for s in ("a040", "a060", "a080", "a125", "a160", "a200")}
    v4 = {s: L[s] + 0.03 for s in ("a060", "a080", "a125", "a160")}
    return {"R": R, "P_bar": Pbar, "P_bar_1": Pbar1, "delta": delta, "pi": pi, "pi_1": pi1, "size_table_9_2": size_tab, "L_ref_E1": L, "D_excess": D, "e1_table_9_4": e1_tab,
            "u_3_3": u, "in_range_level_two_value": {"a026": L["a026"], "a248": L["a248"]}, "spread_8": spread, "between_sizes_above_line_3_4": above, "v4_thresholds": v4}


# ---------------------------------------------------------------- the Designer's numbers ------------------------------------------------------
def _table(lines, heading):
    """cells of the rows of the first markdown table after a line that matches heading (header and separator rows left out)"""
    for i, l in enumerate(lines):
        if re.search(heading, l):
            j = i + 1
            while j < len(lines) and not lines[j].startswith("|"):
                j += 1
            rows = []
            while j < len(lines) and lines[j].startswith("|"):
                rows.append([c.strip() for c in lines[j].strip().strip("|").split("|")])
                j += 1
            return rows[2:]
    raise ValueError(f"no table after {heading!r}")


def _num(s):
    m = re.search(r"-?\d+(?:\.\d+)?", s.replace("−", "-"))
    return m.group(0)


def _tol(s):
    """half unit of the last digit written"""
    return 0.5 * 10.0 ** -(len(s.split(".")[1]) if "." in s else 0)


def designer_cells(text):
    """-> list of (name, designer string) for every number of the design that check PC10 recomputes"""
    lines, cells = text.split("\n"), []
    for r in _table(lines, r"^### 9\.2 Size"):
        s = {"2.48 (edge 1.60)": "a248", "2.00 (edge 1.60)": "a200", "0.40 (edge 0.60)": "a040", "0.26 (edge 0.60)": "a026"}[r[0]]
        for name, c in zip(("distance_beyond_edge", "drawn_at_edge_size", "Q_law_roll", "kept_roll", "clamped_roll", "Q_law_one", "kept_one", "clamped_one"), r[1:]):
            cells.append((f"9.2 {NAME[s]} {name}", f"size_table_9_2.{s}.{name}", _num(c)))
    for r in _table(lines, r"^### 9\.4 One-step error E1"):
        s = {"2.48": "a248", "2.00": "a200", "0.40": "a040", "0.26": "a026", "1.00, held out": "ind"}[r[0]]
        for name, c in zip(("L", "D_law", "in_range_le", "degraded_ge"), r[1:]):
            cells.append((f"9.4 {NAME[s]} {name}", f"e1_table_9_4.{s}.{name}", _num(c)))
    for r in _table(lines, r"^### 3\.3 Two training values"):
        arm, s = {"ind + a026, 2.48": ("ind_a026", "a248"), "ind + a248, 0.26": ("ind_a248", "a026")}[r[0]]
        for k, c in enumerate(re.findall(r"-?\d+\.\d+", r[1])):
            cells.append((f"3.3 {arm}@{s} u rollout seed {k}", f"u_3_3.{arm}@{s}.u_roll.{k}", c))
        for k, c in enumerate(re.findall(r"-?\d+\.\d+", r[2])):
            cells.append((f"3.3 {arm}@{s} u one step seed {k}", f"u_3_3.{arm}@{s}.u_one.{k}", c))
        cells.append((f"3.3 {arm}@{s} E1 excess share", f"u_3_3.{arm}@{s}.e1_excess_share", _num(r[3])))
    sec8 = [r for r in _table(lines, r"^## 8 Noise floor")]
    for r in sec8:
        m, s = re.fullmatch(r"(P_roll|P_1|E1), (\d\.\d\d)", r[0]).groups()
        s = {"2.48": "a248", "2.00": "a200", "0.40": "a040", "0.26": "a026"}[s]
        for arm, c in zip(("ind_only", "ind_a026", "ind_a248", "ref", "band"), r[1:]):
            cells.append((f"8 {m} {NAME[s]} {arm}", f"spread_8.{m}@{s}.{arm}", _num(c)))
    full = text
    m = re.search(r"\(0\.26 에서 (\d\.\d+), 2\.48 에서 (\d\.\d+), 세 run 평균\)\. ind only 의 초과분은 (\d\.\d+) 과 (\d\.\d+) 이고 두 값 arm 의 초과분은 (\d\.\d+) 과 (\d\.\d+) 이다", full)
    for name, path, c in zip(("level 0.26", "level 2.48", "ind-only excess 0.26", "ind-only excess 2.48", "two-value excess 0.26", "two-value excess 2.48"),
                             ("L_ref_E1.a026", "L_ref_E1.a248", "u_3_3.ind_a248@a026.e1_excess_ind_only", "u_3_3.ind_a026@a248.e1_excess_ind_only",
                              "u_3_3.ind_a248@a026.e1_excess_two_value", "u_3_3.ind_a026@a248.e1_excess_two_value"), m.groups()):
        cells.append((f"3.3 {name}", path, c))
    m = re.search(r"E1 이 기준 arm 의 값 \+ 0\.03 이하 \((\d\.\d+), (\d\.\d+), (\d\.\d+), (\d\.\d+)\)", full)
    for s, c in zip(("a060", "a080", "a125", "a160"), m.groups()):
        cells.append((f"9.1 V4 threshold {s}", f"v4_thresholds.{s}", c))
    m = re.search(r"로 이은 선보다 (\d\.\d+)–(\d\.\d+) 높다", full) or re.search(r"이은 선보다 (\d\.\d+)–(\d\.\d+) 높다", full)
    cells.append(("3.4 smallest excess over the line", "between_sizes_above_line_3_4.min", m.group(1)))
    cells.append(("3.4 largest excess over the line", "between_sizes_above_line_3_4.max", m.group(2)))
    return cells


def pick(d, path):
    for k in path.split("."):
        if k in ("min", "max") and isinstance(d, dict) and "a040" in d and k not in d:
            return (min if k == "min" else max)(d.values())
        d = d[int(k)] if isinstance(d, list) else d[k]
    return d


def compare_designer(text, ref):
    """rows {cell, path, designer, coder, abs_diff, tolerance, pass}: |coder - designer| <= half unit of the last digit the Designer wrote"""
    rows = []
    for name, path, s in designer_cells(text):
        v = float(pick(ref, path))
        tol = _tol(s)
        rows.append({"cell": name, "path": path, "designer": s, "coder": v, "abs_diff": abs(v - float(s)), "tolerance": tol, "pass": bool(abs(v - float(s)) <= tol + 1e-12)})
    return rows
