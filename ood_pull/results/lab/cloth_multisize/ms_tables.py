"""Tables 1-5 and 7 of A.7 and the tables 8 of A.8 of the design (Stage 0 fills 1-5) from values/<stage>.json, and the trace of every cell for check PC11 (Coder, 2026-11-12;
C5 added table 1e, the last two columns of 5c, tables 7a-7c and 8a-8d, appended after the old tables so that the cells of the old tables keep their numbers).

Every number in a table is taken from the json by a path and formatted with a fixed format ("{:.3f}"). After the markdown is written, the json is read from the
disk again, every cell is formatted a second time from its path, and the text found in the markdown file at the position of the cell is compared with it.
<stage>_cells.json (next to the values) holds: for every cell [table, row, column, text in the markdown, [json paths]], the number of cells and the number of
cells whose markdown text differs from the text formatted from the json (it must be 0).

Rows (A.7): table 2 has Real and Enc->Dec, table 3 Real, Enc->Dec and copy, table 4 Real and copy, every row of tables 2-4 has its case (T trained, I untrained
inside the trained range, B beyond the range, O another size of a model that saw one size). Real and the other reference rows have no case ("-").
Intervals are the 2.5 and 97.5 percentiles of the bootstrap draws (2,000 for ratios and slopes, 10,000 for means), n = 100 episodes per size.
Table 7 (A.7, curves): per step k = 1-12 for Real, Enc->Dec and every label at ep15 (the ep10 curves are in the json): 7a P per step, 7b G(k) with its interval, 7c centre error
of the cloth in px. Table 8 (A.8, no verdict): 8a distance to the reference arm of g1 and G (d = X - L, within / above / below), 8b gain of the largest and smallest displacement fifth,
8c blue-ball slopes, 8d beta, gamma and gamma - beta^2; rows Real, Enc->Dec, copy, the reference arm and ind only as the range (min to max) of their six run-checkpoints, and every mid4 run-checkpoint.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ms_lib as L  # noqa: E402

DASH = "-"


def get(doc, path):
    for k in path:
        doc = doc[k]
    return doc


def fnum(v, fmt):
    return DASH if v is None else fmt.format(v)


class Cell:
    """kind: const (text), num (path, fmt), band (path of {value, lo, hi}, fmt), str (path), pass (path of a boolean or null),
    numi (path of a list, index i), bandi (path of {value: [...], lo: [...], hi: [...]}, index i), range (path of a dict, keys (min, max): "min to max"),
    counts (path of a dict with n_within, n_above, n_below: "w / a / b", a dash where m > 0.25), side (path of a string or null), yesno (path of a boolean)"""

    def __init__(self, kind, path=None, fmt="{:.3f}", text=None, i=None, keys=("min", "max")):
        self.kind, self.path, self.fmt, self.const, self.i, self.keys = kind, path, fmt, text, i, keys

    def paths(self):
        j = lambda extra: ".".join(map(str, self.path + extra))
        if self.kind == "band":
            return [j([k]) for k in ("value", "lo", "hi")]
        if self.kind == "bandi":
            return [j([k, self.i]) for k in ("value", "lo", "hi")]
        if self.kind == "numi":
            return [j([self.i])]
        if self.kind == "range":
            return [j([k]) for k in self.keys]
        if self.kind == "counts":
            return [j([k]) for k in ("n_within", "n_above", "n_below", "m_gt_0_25")]
        return [] if self.kind == "const" else [j([])]

    def text(self, doc):
        if self.kind == "const":
            return self.const
        v = get(doc, self.path)
        if self.kind == "num":
            return fnum(v, self.fmt)
        if self.kind == "str":
            return str(v)
        if self.kind == "pass":
            return "n/a" if v is None else "true" if v else "FALSE"
        if self.kind == "yesno":
            return "yes" if v else "no"
        if self.kind == "side":
            return DASH if v is None else str(v)
        if self.kind == "numi":
            return fnum(v[self.i], self.fmt)
        if self.kind == "bandi":
            return DASH if v["value"][self.i] is None else f"{fnum(v['value'][self.i], self.fmt)} [{fnum(v['lo'][self.i], self.fmt)}, {fnum(v['hi'][self.i], self.fmt)}]"
        if self.kind == "range":
            lo, hi = v[self.keys[0]], v[self.keys[1]]
            return DASH if lo is None else f"{fnum(lo, self.fmt)} to {fnum(hi, self.fmt)}"
        if self.kind == "counts":
            return DASH if v["m_gt_0_25"] else f"{v['n_within']} / {v['n_above']} / {v['n_below']}"
        b = v
        return DASH if b["value"] is None else f"{fnum(b['value'], self.fmt)} [{fnum(b['lo'], self.fmt)}, {fnum(b['hi'], self.fmt)}]"


def C(text):
    return Cell("const", text=text)


class Table:
    def __init__(self, title, header, note=""):
        self.title, self.header, self.note, self.rows = title, header, note, []

    def add(self, *cells):
        assert len(cells) == len(self.header), (self.title, cells)
        self.rows.append([c if isinstance(c, Cell) else C(str(c)) for c in cells])


def label_order(doc):
    return sorted(doc["labels"], key=lambda l: (L.ARMS.index(doc["labels"][l]["arm"]), list(L.RUNS).index(doc["labels"][l]["run"]), doc["labels"][l]["epoch"]))


def size_cell(doc, s):
    return Cell("num", ["config", "area", s], "{:.2f}")


def build(doc):
    sizes, labels, T = doc["config"]["sizes"], label_order(doc), []
    idx = {c["name"].split(" ")[0]: i for i, c in enumerate(doc["checks"])}
    t1 = Table("Table 1: checks V1-V6 and the code checks (pass: true, FALSE, n/a = not evaluated)", ["check", "pass", "detail"])
    for i, c in enumerate(doc["checks"]):
        t1.add(Cell("str", ["checks", i, "name"]), Cell("pass", ["checks", i, "pass"]), Cell("str", ["checks", i, "detail"]))
    T.append(t1)
    i1 = idx["V1"]
    t = Table("Table 1b: V1, Enc->Dec centre of the cloth", ["size", "area", "g1", "G", "e", "missing one step", "missing rollout", "pass"])
    for s, v in (doc["checks"][i1]["values"] or {}).items():
        t.add(s, size_cell(doc, s), *[Cell("num", ["checks", i1, "values", s, k]) for k in ("g1", "G", "e", "missing_fraction_one_step", "missing_fraction_rollout")], Cell("pass", ["checks", i1, "values", s, "pass"]))
    T.append(t)
    i3 = idx["V3"]
    t = Table("Table 1c: V3, reference arm at its trained sizes (cloth)", ["size / run-checkpoint", "g1", "G", "pass"])
    for k in (doc["checks"][i3]["values"] or {}):
        t.add(k, *[Cell("num", ["checks", i3, "values", k, m]) for m in ("g1", "G")], Cell("pass", ["checks", i3, "values", k, "pass"]))
    T.append(t)
    i6 = idx["V6"]
    t = Table("Table 1d: V6, blue ball in Enc->Dec", ["size", "fraction visible", "g1_b", "G_b", "pass"])
    for s in (doc["checks"][i6]["values"] or {}):
        t.add(s, *[Cell("num", ["checks", i6, "values", s, k]) for k in ("fraction_visible", "g1_b", "G_b")], Cell("pass", ["checks", i6, "values", s, "pass"]))
    T.append(t)

    def rows_of(size):
        return [("Real", "-", "real", "-"), ("Enc->Dec", "-", "recon", "-"), ("copy", "-", "copy", "-")] + [
            (doc["labels"][l]["run"], f"e{doc['labels'][l]['epoch']}", l, doc["rows"][size][l]["case"]) for l in labels if l in doc["rows"][size]]

    t2 = Table("Table 2: size, P_roll (rollout steps 1-12), P_1 (one step, steps 2-12), u = ln P / ln P_bar (P_bar: mean of the three ind-only runs, ep15 of results_seeds.json)",
               ["size", "area", "row", "ckpt", "case", "P_roll", "P_1", "u rollout", "u one step"])
    t3 = Table("Table 3: motion of the cloth and of the blue ball: g1 (one step), G and e (rollout); missing = pairs without a centre (one step, rollout)",
               ["size", "area", "row", "ckpt", "case", "g1 cloth", "G cloth", "e cloth", "missing cloth", "g1 blue", "G blue", "e blue"])
    t4 = Table("Table 4: one-step error E1 = one-step latent MSE / copy, beta, gamma, and 1 - 2 beta + gamma (= sum z1 / sum z1/copy)", ["size", "area", "row", "ckpt", "case", "E1", "beta", "gamma", "1 - 2 beta + gamma"])
    for s in sizes:
        for name, ep, key, case in rows_of(s):
            base = ["rows", s, key]
            blk = doc["rows"][s][key]
            if key != "copy":
                t2.add(s, size_cell(doc, s), name, ep, case, *[Cell("band", base + [m]) if m in blk else C(DASH) for m in ("P_roll", "P_1", "u_ref_roll", "u_ref_one")])
            if "cloth" in blk:
                miss = f"{blk['cloth']['one_step_pairs']['missing']} / {blk['cloth']['rollout_pairs']['missing']}"
                t3.add(s, size_cell(doc, s), name, ep, case, Cell("band", base + ["cloth", "g1"]), Cell("band", base + ["cloth", "G"]), Cell("band", base + ["cloth", "e"]),
                       Cell("const", text=miss), Cell("band", base + ["blue", "g1"]), Cell("band", base + ["blue", "G"]), Cell("band", base + ["blue", "e"]))
            if key != "recon":
                t4.add(s, size_cell(doc, s), name, ep, case, *[Cell("band", base + [m]) if m in blk else C(DASH) for m in ("E1", "beta", "gamma", "pooled_E1")])
    T += [t2, t3, t4]
    t5 = Table("Table 5a: size (9.2): thresholds on P and the conditions that hold (arithmetic only, mid4 at its sizes beyond the range)", ["size / measure", "kept threshold", "clamped threshold", "n run-checkpoints", "cond kept", "cond clamped"])
    for k, v in doc["conditions"]["size_9_2"].items():
        t5.add(k, *[Cell("num", ["conditions", "size_9_2", k, m]) for m in ("kept_threshold", "clamped_threshold")], Cell("num", ["conditions", "size_9_2", k, "n_run_checkpoints"], "{:d}"),
               Cell("pass", ["conditions", "size_9_2", k, "cond_kept"]), Cell("pass", ["conditions", "size_9_2", k, "cond_clamped"]))
    T.append(t5)
    t5b = Table("Table 5b: one-step error (9.4): thresholds on E1 of mid4 and the conditions that hold", ["size", "in-range threshold", "degraded threshold", "n run-checkpoints", "cond in range", "cond degraded"])
    for k in doc["conditions"]["e1_9_4"]:
        t5b.add(k, *[Cell("num", ["conditions", "e1_9_4", k, m]) for m in ("in_range_threshold", "degraded_threshold")], Cell("num", ["conditions", "e1_9_4", k, "n_run_checkpoints"], "{:d}"),
                Cell("pass", ["conditions", "e1_9_4", k, "cond_in_range"]), Cell("pass", ["conditions", "e1_9_4", k, "cond_degraded"]))
    T.append(t5b)
    t5c = Table("Table 5c: motion (9.3): L, N, m of the reference arm and the conditions that hold (arithmetic only; blockers: m > 0.25, V1 failed at the size, V3 failed, more than 5 % missing pairs: the last column). "
                "The two columns \"without V3\" are the second column of the verdict table (A.8): the same arithmetic without the V3 blocker (the other blockers still block); they are no verdict",
                ["arm / size / X", "case", "L", "N", "m", "n run-checkpoints", "cond predicted", "cond not predicted", "blocked by m > 0.25", "blocked by V1", "blocked by V3",
                 "cond predicted without V3", "cond not predicted without V3", "blocked by missing pairs > 5 %"])
    for k, v in doc["conditions"]["motion_9_3"].items():
        p = ["conditions", "motion_9_3", k]
        t5c.add(k, v["case"], *[Cell("num", p + [m]) for m in ("L", "N", "m")], Cell("num", p + ["n_run_checkpoints"], "{:d}"), Cell("pass", p + ["cond_predicted"]), Cell("pass", p + ["cond_not_predicted"]),
                *[Cell("pass", p + ["blockers", b]) for b in ("m_gt_0_25", "v1_failed_at_size", "v3_failed")],
                Cell("pass", p + ["cond_predicted_without_v3"]), Cell("pass", p + ["cond_not_predicted_without_v3"]), Cell("pass", p + ["blockers", "missing_pairs_gt_5_percent"]))
    T.append(t5c)
    T += c5_tables(doc, sizes, labels)
    return T


def c5_tables(doc, sizes, labels):
    """C5: table 1e (V2 copy row, information), 7a-7c (curves of A.7), 8a-8d (A.8)"""
    T = []
    i2 = next(i for i, c in enumerate(doc["checks"]) if c["name"].startswith("V2 copy row"))
    t = Table("Table 1e: V2 copy row, cloth e (centre error of the copy over the real displacement, rollout; information since C5: inside 0.98-1.02?; outside 0.90-1.10 is reported to Lab, design 9.1)",
              ["size", "area", "copy e (cloth)", "in 0.98-1.02", "outside 0.90-1.10"])
    for s in doc["checks"][i2]["copy_e_cloth_flags"]:
        p = ["checks", i2, "copy_e_cloth_flags", s]
        t.add(s, size_cell(doc, s), Cell("num", p + ["value"]), Cell("yesno", p + ["in_0_98_1_02"]), Cell("yesno", p + ["outside_0_90_1_10"]))
    T.append(t)
    # ---- 7: curves of Real, Enc->Dec and the labels at ep15 ----
    steps = list(range(1, 13))
    ep15 = [l for l in labels if doc["labels"][l]["epoch"] == 15]
    head = ["size", "area", "row", "ckpt", "case"] + [f"k={k}" for k in steps]
    t7a = Table("Table 7a: P per step = mean over episodes of the cloth pixels at step k of the row / of Real, steps 1-12 (Real 1; Enc->Dec; labels at ep15, the ep10 curves are in the json)", head)
    t7b = Table("Table 7b: G(k) of the cloth centre per step with the 95 % interval (slope of the rollout centre displacement on the real one, step k; labels at ep15)", head)
    t7c = Table("Table 7c: centre error of the cloth per step, px (mean over the episodes with the centres present; Real 0; labels at ep15)", head)
    for s in sizes:
        for name, ep, key, case in [("Real", "-", "real", "-"), ("Enc->Dec", "-", "recon", "-")] + [(doc["labels"][l]["run"], "e15", l, doc["rows"][s][l]["case"]) for l in ep15 if l in doc["rows"][s]]:
            blk = doc["rows"][s][key]
            if "curves" in blk:
                t7a.add(s, size_cell(doc, s), name, ep, case, *[Cell("numi", ["rows", s, key, "curves", "P_k"], i=k) for k in steps])
            if "cloth" in blk:
                t7b.add(s, size_cell(doc, s), name, ep, case, *[Cell("bandi", ["rows", s, key, "cloth", "G_k"], i=k - 1) for k in steps])
                t7c.add(s, size_cell(doc, s), name, ep, case, *[Cell("numi", ["rows", s, key, "cloth", "centre_error_px_per_step"], "{:.2f}", i=k - 1) for k in steps])
    T += [t7a, t7b, t7c]
    # ---- 8: A.8, reported without a verdict ----
    a8 = doc.get("a8")
    if not a8:
        return T

    def rows8(s):
        """(row name, ckpt, case, label key or None, arm of a range row)"""
        r = [("Real", "-", "-", "real", None), ("Enc->Dec", "-", "-", "recon", None), ("copy", "-", "-", "copy", None)]
        for arm, name in (("ref", "reference arm (six)"), ("ind_only", "ind only (six)")):
            if arm in a8["ranges"][s]:
                r.append((name, "e10, e15", L.case_of(arm, s), None, arm))
        return r + [(doc["labels"][l]["run"], f"e{doc['labels'][l]['epoch']}", doc["rows"][s][l]["case"], l, None) for l in labels if doc["labels"][l]["arm"] == "mid4" and l in a8["rows"][s]]

    base = ["size", "area", "row", "ckpt", "case"]
    t8a = Table("Table 8a (A.8 value 1, no verdict): distance to the reference arm, d = X - L, X = g1 (one step) or G (rollout) of the cloth centre, side = within (|d| <= m), above, below with m of 9.3 "
                "(no side where m > 0.25). The rows of the arms give min to max of the six run-checkpoints and the numbers within / above / below (w / a / b)", base + ["g1", "d (g1)", "side (g1)", "G", "d (G)", "side (G)"])
    t8b = Table("Table 8b (A.8 value 2, no verdict): gain of the largest and of the smallest fifth of the one-step displacement |X| (groups: quintiles of the Real |X| of the size, the same for every row; "
                "interval: 2,000 episode draws with the groups fixed; the edges are in rows.<size>.real.cloth.gain_fifths.edges_px). 1 = moved as Real moved", base + ["gain, largest fifth", "gain, smallest fifth"])
    t8c = Table("Table 8c (A.8 value 3, no verdict): blue-ball slopes g1_b and G_b with d = X - L (L and m of motion_reference g1_b and G_b); V6 not passed: the Enc->Dec check V6 failed at the size",
                base + ["g1_b", "d (g1_b)", "side (g1_b)", "G_b", "d (G_b)", "side (G_b)", "V6"])
    t8d = Table("Table 8d (A.8 value 4, no verdict): beta, gamma and gamma - beta^2 (Real 1, 1, 0; copy 0, 0, 0; Enc->Dec has none); the rows of the arms give min to max of the six run-checkpoints", base + ["beta", "gamma", "gamma - beta^2"])
    for s in a8["sizes"]:
        for name, ep, case, key, arm in rows8(s):
            head = [s, size_cell(doc, s), name, ep, case]
            if key is not None:
                p = ["a8", "rows", s, key]
                t8a.add(*head, *[c for X in ("g1", "G") for c in (Cell("num", p + ["dist", X, "value"]), Cell("num", p + ["dist", X, "d"]), Cell("side", p + ["dist", X, "side"]))])
                g = ["rows", s, key, "cloth", "gain_fifths"]
                t8b.add(*head, Cell("band", g + ["largest"]), Cell("band", g + ["smallest"]))
                t8c.add(*head, *[c for X in ("g1_b", "G_b") for c in (Cell("num", p + ["blue", X, "value"]), Cell("num", p + ["blue", X, "d"]), Cell("side", p + ["blue", X, "side"]))],
                        Cell("side", p + ["blue", "v6_note"]))
                blk = doc["rows"][s][key]
                t8d.add(*head, *[Cell("band", ["rows", s, key, m]) if m in blk else C(DASH) for m in ("beta", "gamma", "gamma_minus_beta_sq")])
            else:
                p = ["a8", "ranges", s, arm]
                t8a.add(*head, *[c for X in ("g1", "G") for c in (Cell("range", p + [X]), Cell("range", p + [X], keys=("d_min", "d_max")), Cell("counts", p + [X]))])
                t8b.add(*head, Cell("range", p + ["gain_largest"]), Cell("range", p + ["gain_smallest"]))
                t8c.add(*head, *[c for X in ("g1_b", "G_b") for c in (Cell("range", p + [X]), Cell("range", p + [X], keys=("d_min", "d_max")), Cell("counts", p + [X]))],
                        Cell("side", ["a8", "rows", s, "real", "blue", "v6_note"]))
                t8d.add(*head, *[Cell("range", p + [m]) for m in ("beta", "gamma", "gamma_minus_beta_sq")])
    return T + [t8a, t8b, t8c, t8d]


def render(tables, doc, values_sha):
    lines = [f"Values: stage {doc['stage']}, values json sha256 {values_sha[:12]}, analysis script sha256 {doc['script_sha256'][:12]}. n = 100 episodes per size. Intervals: 95 % bootstrap over episodes.", ""]
    cells = []
    for ti, t in enumerate(tables, 1):
        lines += [f"### {t.title}", "", "| " + " | ".join(t.header) + " |", "|" + "---|" * len(t.header)]
        for ri, row in enumerate(t.rows):
            texts = [c.text(doc) for c in row]
            lines.append("| " + " | ".join(texts) + " |")
            for ci, (c, x) in enumerate(zip(row, texts)):
                cells.append([ti, ri, ci, x, c.paths()])
        lines.append("")
    return lines, cells


def parse_md(path):
    """[(table index, [row cells])] from the markdown written above"""
    tables, cur = [], None
    for line in open(path, encoding="utf-8").read().split("\n"):
        if line.startswith("### "):
            cur = []
            tables.append(cur)
        elif cur is not None and line.startswith("| ") and not line.startswith("| ---"):
            cur.append([c.strip() for c in line.strip()[1:-1].split(" | ")])
    return [t[1:] for t in tables]  # without the header row


def write_tables(json_path, md_path, cells_path):
    doc = json.load(open(json_path))
    tables = build(doc)
    lines, cells = render(tables, doc, L.sha256(json_path))
    with open(md_path + ".tmp", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    os.replace(md_path + ".tmp", md_path)
    # second pass: json read again from the disk, cells formatted again, markdown parsed again
    doc2 = json.load(open(json_path))
    md = parse_md(md_path)
    diff = []
    for ti, t in enumerate(build(doc2)):
        for ri, row in enumerate(t.rows):
            for ci, c in enumerate(row):
                if md[ti][ri][ci] != c.text(doc2):
                    diff.append([ti + 1, ri, ci, md[ti][ri][ci], c.text(doc2)])
    out = {"values_json": os.path.abspath(json_path), "values_sha256": L.sha256(json_path), "markdown": os.path.abspath(md_path),
           "n_tables": len(tables), "n_cells": len(cells), "n_cells_that_differ": len(diff), "differ": diff[:50], "cells": cells}
    with open(cells_path + ".tmp", "w") as f:
        json.dump(out, f)
    os.replace(cells_path + ".tmp", cells_path)
    print(f"ms_tables: {len(tables)} tables, {len(cells)} cells, {len(diff)} differ -> {md_path}")
    return len(diff)


if __name__ == "__main__":
    sys.exit(1 if write_tables(sys.argv[1], sys.argv[2], sys.argv[3]) else 0)
