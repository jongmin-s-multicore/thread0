"""Tables and figures of the size conservation law test.
Requests CC5 and CC8 of the design results/lab/design/20261119_size_conservation_law/design.md (sections 7, 9, 11 and 14.3-14.8). Specification results/lab/size_law/ANALYSIS_SPEC.md section 12, version 2.6. Coder, 2026-11-20.
CPU. The tables need only the standard library. The figures need matplotlib.

analyze_law.py calls two functions with the dict of law.json (spec 11).
    make_tables(doc) -> str                         the text of tables_law.md
    make_figures(doc, fig_dir) -> [file name, ...]  fig_law_g_distance.png and fig_law_pk_farthest.png, written into fig_dir (the base names are returned)
Both functions read only values of doc. Nothing is recomputed. The farthest rung of a side (spec 5) is hypotheses.sides.<side>.farthest, the farthest rung that passed V-neg. A side without such a rung gets
the rung with the largest rows.all9.ln1.<rung>.d (the first one in rungs.final on a tie), which is a selection among stored values.

Tables
  One cell is one json value, and a band is the three values value, lo and hi. Every table has a Source line with the json path, so a cell can be found with jq.
  A number has three decimals (f"{x:.3f}") and "-0.000" is written "0.000". A band is "v [lo, hi]". A null, a NaN and an infinity are an en dash. An empty cell is a value that does not exist
  for that row, for example a class on a seed row. A list is joined with commas and an empty list is "none". The VL4 differences (about 3e-4) are written with an exponent (2.80e-04)
  because three decimals would show 0.000. A string that holds an absolute path loses the folders. The text has no time, no sha256 and no sentence that gives a verdict. A mark is one
  of the words true, false and undetermined in its own cell. The same doc gives the same text byte for byte, because every loop runs over a list that the doc or this file fixes.
  Choice C16 (spec 3.1, 6, 9, 11.2-11.4): a row of n3 has the d of the Real cloth pixels of n3. The variant with the d of n1 is written beside it. Section 6.1 has one table with both d, the u of the arm
  and of the seeds with both d, and the class with both d (rows.all9.<ln3|bn3>.<size>.variant_d_n1, classes_variant_d_n1.ln3), then the class tables of the variant. Section 7 has the variant of H-law
  (hypotheses.h_law.variant_d_n1): its mark in the row below the mark of H-law, its class_ln3, true_part and false_part in columns beside those of the primary.
  A part that is missing leaves null cells in the doc (spec 2.4, 13). A null and a key that does not exist are the same dash. The list eval_gpu of section 9.2 has one name per seed part in seed order.
  Spec 12, v2.6 (choices C32 and C33): (1) The delta0 table of section 6 has the five numbers of conditions.delta0.<size>.decoded_frame0_difference (n_pairs, max_of_max, mean_of_max, mean_of_mean, max_of_mean, the
  difference of the decoded first frames of the n1 and n3 videos of a pair, 0-255, from values/pairs_frame0.json) in five columns. The entry is null when the file or the size is missing: five dashes.
  (2) The header says how to read the sign of g: outside the range g > 0 is a pull toward the range, for the in-range baseline sizes the sign is that of the nearer end (choice C4), with the example of ind.
  (3) The header has a line that describes figure 1 and says that its markers are shifted along d (the shift is in _draw_g_distance: 0.012 of the top end of the d axis, 0.024 more for the edge sizes). The figure itself
  has no such text and its pixels are those of the version before. (4) The header says that the VL4 difference cells are written in e-notation. These lines are fixed texts. They hold no value of the doc.
Figures (the plain paper style of the lab: Computer Modern, no title, no explanation text, panels butted with shared axes, small labels, a small legend)
  fig_law_g_distance.png   One panel per model (all9, mid4L, ind only, ends2). x is d, y is g. Circle: rollout. Square: one step. Filled: a size outside the range of the model (a rung).
                           Open: a size inside the range (the in-range baseline of all9). INK: small side. TEAL: large side. Whiskers are the bands. The INK line is Real (g = 0).
                           The GREY dashed rays are u = 1/3 and u = 2/3 (g = d/3 and g = 2d/3).
  fig_law_pk_farthest.png  One panel per side that has a rung, at the farthest rung of the side. x is the step k, y is P(k). Lines: Real 1, Enc→Dec, copy and the four models. A light band is the band of a model.
  A file is written to <name>.tmp and moved with os.replace. A text that cmr10 cannot draw stops the run, so no figure has a missing glyph. The PNG has no software or time entry,
  so the same doc gives the same bytes in the same environment.
usage (a table and the figures from an existing law.json, there are no default paths on purpose):
    python law_report.py --law_json <values_dir>/law.json --out_dir <folder> [--no_figures]
  It writes <folder>/tables_law.md and <folder>/figures/*.png. Exit code 0, or 2 when law.json cannot be read.
"""
import argparse
import json
import math
import numbers
import os
import re
import sys
import warnings

DASH = "–"
ARMS = ("all9", "mid4L", "ind", "ends2")
ARM_NAME = {"all9": "all9", "mid4L": "mid4L", "ind": "ind only", "ends2": "ends2"}
SIDES = ("small", "large")
LADDER_CONDS = ("ln1", "ln3", "ln1s4")
BASE_CONDS = ("bn1", "bn3", "bn1s4")
START4 = ("ln1s4", "bn1s4")
COND_KIND = {"ln1": "n1", "ln3": "n3", "ln1s4": "n1", "bn1": "n1", "bn1s4": "n1", "bn3": "n3", "nine": "old"}
COND_TEXT = {"ln1": "ln1 (ladder, n1, start step 0)", "ln3": "ln3 (ladder, n3, start step 0)", "ln1s4": "ln1s4 (ladder, n1, start step 4, steps 5-12)",
             "bn1": "bn1 (in-range baseline, n1, start step 0)", "bn3": "bn3 (in-range baseline, n3, start step 0)", "bn1s4": "bn1s4 (in-range baseline, n1, start step 4, steps 5-12)"}
BASELINE = ("a026", "ind", "a248")
CANDIDATES = ("a020", "a015", "a012", "a010", "a300", "a350", "a420", "a500")
THRESHOLDS = ("third", "two_thirds", "g_gap_true", "e1_true", "e1_false", "vneg_min", "delta0_share", "he_dg_true", "he_dg_false")
TRAIN_RUNS = ("all9_s1", "all9_s2", "mid4_s0", "mid4_s1", "mid4_s2", "mid4_s3", "ind_s0", "ind_s1", "ind_s2", "ends2_s1", "ends2_s2")
MEASURES_E = ("P_roll", "P_1", "E1", "g_end_roll", "u_end_roll", "g_end_one", "u_end_one")
FRAME0_KEYS = ("n_pairs", "max_of_max", "mean_of_max", "mean_of_mean", "max_of_mean")  # conditions.delta0.<size>.decoded_frame0_difference (spec 11.4)

NOTATION = [
    "- P_roll and P_1: predicted cloth pixels divided by Real cloth pixels, summed over the rollout steps 1-12 and over the one-step steps 2-12. With start step 4 the rollout steps are 5-12. PE is the same ratio for Enc→Dec.",
    "- g = sgn · ln(P / PE). The sign sgn is +1 on the small side and -1 on the large side. A size inside the range has the sgn of its nearer end of the range (choice C4).",
    "- Sign of g outside the range (a rung): g > 0 is a pull toward the range. On the small side P is larger than Enc→Dec, on the large side it is smaller. g < 0 is a move further out of the range.",
    "- Sign of g for the in-range baseline sizes (a026, ind, a248): the sign is that of the nearer end (choice C4), so g > 0 does not mean a pull toward the range. Example: the nearer end of ind is a248, so sgn is -1 and g > 0 means that P is smaller than Enc→Dec.",
    "- d = |ln(R_s / R_edge)|. R is the Real cloth pixel sum over steps 1-12 (d4 uses steps 5-12). u = g / d. A size that is its own edge has d = 0 and no u.",
    "- A row of n3 (ln3, bn3) has the d of the Real pixels of n3 (choice C16). The variant takes the d of the same size in n1 and keeps the draws of g. It is in section 6.1 and in the H-law tables of section 7.",
    "- E1 is the one-step latent error divided by the copy error. The copy row has E1 = 1 and the Real row has E1 = 0.",
    "- Class of a rung: kept when every u is at most 1/3 and both seed bands end at most 1/3. Clamped when every u is at least 2/3 and both seed bands start at least 2/3. Partial when every u and both seed bands lie between 1/3 and 2/3. Otherwise undetermined.",
    "- A seed value is the mean over the epochs of the seed, the arm value is the mean over the seeds, both draw by draw.",
    "- Figure fig_law_g_distance.png (g against d, one panel per model): the markers are shifted along d so that they do not overlap. A rollout marker is shifted by -0.012 and a one step marker by +0.012 of the top end of the d axis. "
    "A marker of an edge size (d = 0) is shifted by 0.024 more of it, to the left on the small side and to the right on the large side. The values in the tables are not shifted. The figure itself has no text about the shift.",
    "- The VL4 differences (the columns `VL4 largest abs diff` of section 9.2 and the column largest_abs_diff of the VL4 records in section 10) are small numbers. They are written in e-notation with three significant digits, for example 4.20e-07.",
]


# ------------------------------------------------------------------ cell formats ------------------------------------------------------------------
def _fin(x):
    return isinstance(x, numbers.Real) and not isinstance(x, bool) and math.isfinite(float(x))


def num(x, nd=3):
    """a number with nd decimals. Null, NaN, infinity and anything else that is not a number give an en dash. -0.000 is written 0.000"""
    if not _fin(x):
        return DASH
    s = f"{float(x):.{nd}f}"
    if s.startswith("-") and float(s) == 0.0:
        s = s[1:]
    return s


def ival(x):
    """an integer cell"""
    if isinstance(x, bool) or x is None:
        return DASH
    if isinstance(x, numbers.Integral):
        return str(int(x))
    if _fin(x) and float(x).is_integer():
        return str(int(x))
    return num(x)


def sci(x):
    """a small number in exponent form with three significant digits (the VL4 differences)"""
    return f"{float(x):.2e}" if _fin(x) else DASH


_PATH = re.compile(r"(?<![\w.:/-])/(?:[\w.@+~-]+/)+([\w.@+~-]+)")


def plain(s):
    """a string for a table cell: an absolute path loses its folders, line breaks and the table bar are removed or escaped"""
    s = str(s).replace("\r", " ").replace("\n", " ")
    return _PATH.sub(r"\1", s).replace("|", "\\|")


def txt(x):
    """a text cell: bool as true/false, null as a dash, a list joined with commas ("none" when empty), a number with three decimals"""
    if x is None:
        return DASH
    if isinstance(x, bool):
        return "true" if x else "false"
    if isinstance(x, numbers.Integral):
        return str(int(x))
    if isinstance(x, numbers.Real):
        return num(x)
    if isinstance(x, (list, tuple)):
        return ", ".join(txt(v) for v in x) if x else "none"
    if isinstance(x, dict):
        return ", ".join(f"{plain(k)}: {txt(x[k])}" for k in sorted(x, key=str)) if x else "none"
    return plain(x)


def band_text(b):
    """a band {value, lo, hi, nan_draws} as "v [lo, hi]". A band without a value is a dash. A bare number is a number"""
    if isinstance(b, dict):
        if not _fin(b.get("value")):
            return DASH
        return f"{num(b['value'])} [{num(b.get('lo'))}, {num(b.get('hi'))}]"
    return num(b)


class Doc:
    """reads the doc by key paths and writes a trace of every cell it formats: (json path, text). strict: a missing key is an error (for tests with a complete doc),
    otherwise a missing key and a null are the same, a dash."""

    def __init__(self, doc, strict=False):
        assert isinstance(doc, dict), "doc must be the dict of law.json"
        self.d, self.strict, self.trace = doc, strict, []

    def raw(self, *path):
        x = self.d
        for p in path:
            if isinstance(x, dict) and p in x:
                x = x[p]
            elif isinstance(x, (list, tuple)) and isinstance(p, int) and -len(x) <= p < len(x):
                x = x[p]
            else:
                if self.strict:
                    raise KeyError(".".join(str(q) for q in path))
                return None
        return x

    def _t(self, path, s):
        self.trace.append((".".join(str(q) for q in path), s))
        return s

    def f(self, *path):
        return self._t(path, num(self.raw(*path)))

    def i(self, *path):
        return self._t(path, ival(self.raw(*path)))

    def e(self, *path):
        return self._t(path, sci(self.raw(*path)))

    def t(self, *path):
        return self._t(path, txt(self.raw(*path)))

    def b(self, *path):
        return self._t(path, band_text(self.raw(*path)))

    def v(self, *path):
        """the value of a band only"""
        x = self.raw(*path)
        return self._t(path + ("value",), num(x.get("value") if isinstance(x, dict) else x))


def keys_of(x):
    """the keys of a dict, [] for anything else"""
    return list(x.keys()) if isinstance(x, dict) else []


def ordered(keys, order):
    """keys in the order of the list `order`, the others after them in text order"""
    pos = {}
    for i, k in enumerate(order):
        pos.setdefault(k, i)
    return sorted(keys, key=lambda k: (pos.get(k, len(pos)), str(k)))


def label_key(lab):
    m = re.search(r"_s(\d+)_e(\d+)$", str(lab))
    return (int(m.group(1)), int(m.group(2)), str(lab)) if m else (10 ** 9, 0, str(lab))


def short_label(lab):
    m = re.search(r"_s(\d+)_e(\d+)$", str(lab))
    return f"s{m.group(1)} e{m.group(2)}" if m else str(lab)


def num_key(k):
    return (0, int(k), "") if str(k).lstrip("-").isdigit() else (1, 0, str(k))


def table(out, headers, rows, source=None):
    """append a markdown table and its Source line to out. A table without a row gets one row that says none"""
    if source:
        out += [f"Source: {source}", ""]
    out.append("| " + " | ".join(headers) + " |")
    out.append("|" + "---|" * len(headers))
    if not rows:
        rows = [["none"] + [""] * (len(headers) - 1)]
    for r in rows:
        assert len(r) == len(headers), (headers, r)
        out.append("| " + " | ".join(r) + " |")
    out.append("")


# ------------------------------------------------------------------ the tables ------------------------------------------------------------------
class Tables:
    def __init__(self, doc, strict=False):
        self.g = Doc(doc, strict)
        self.out = []

    # ---- lists the sections need
    def rung_list(self, which="final"):
        x = self.g.raw("rungs", which)
        return [r for r in x if isinstance(r, str)] if isinstance(x, list) else []

    def size_order(self):
        x = self.g.raw("config", "size_order")
        return list(x) if isinstance(x, list) else []

    def seeds(self, arm, *path):
        """the seeds of an arm as strings: config.seeds[arm] when it exists, else the keys of the seeds dict at `path`"""
        s = self.g.raw("config", "seeds", arm)
        if isinstance(s, list) and s:
            return [str(x) for x in s]
        d = self.g.raw(*path, "seeds")
        return sorted(d, key=num_key) if isinstance(d, dict) else []

    def conds_of(self, arm, conds):
        rows = self.g.raw("rows", arm)
        return [c for c in conds if isinstance(rows, dict) and isinstance(rows.get(c), dict)]

    def sizes_of(self, arm, cond):
        """the sizes of a condition in the order of the doc's lists: rungs.final (ln1, ln1s4), rungs.n3 (ln3), a026 ind a248 (the baseline conditions)"""
        d = self.g.raw("rows", arm, cond)
        if not isinstance(d, dict):
            return []
        pref = {"ln1": self.rung_list("final"), "ln1s4": self.rung_list("final"), "ln3": self.rung_list("n3")}.get(cond, list(BASELINE))
        return ordered(d.keys(), pref + self.size_order())

    def farthest_by_d(self, side):
        """the rung of the side with the largest rows.all9.ln1.<rung>.d (the first one of rungs.final on a tie): a selection among stored values"""
        best = None
        for r in self.rung_list(side):
            d = self.g.raw("rows", "all9", "ln1", r, "d")
            if _fin(d) and (best is None or float(d) > best[0]):
                best = (float(d), r)
        return best[1] if best else None

    def farthest(self, side):
        """the farthest rung of the side (spec 5): hypotheses.sides.<side>.farthest, the farthest rung that passed V-neg. A side without such a rung gets the rung with the largest d"""
        v = self.g.raw("hypotheses", "sides", side, "farthest")
        return v if isinstance(v, str) else self.farthest_by_d(side)

    # ---- document
    def build(self):
        g, out = self.g, self.out
        out += ["# Size conservation law test: values of law.json", "",
                "Arithmetic only. The cells are values of `law.json`, not recomputed. A number has three decimals. A band is value [lo, hi]. A dash is a null. An empty cell is a value that does not exist for that row.",
                f"The bands are episode bootstrap bands with {g.i('config', 'draws')} draws (95 %).", ""]
        out += NOTATION + [""]
        out += ["Sections: 0 rungs, epochs, thresholds and Real pixel sums. 1 all9 ladder. 2 P(k) at the farthest rung. 3 all9 in-range baseline. 4 mid4L and ind only. 5 V-neg and V-trained. "
                "6 condition differences, delta0 and the n3 rows with the d of n1. 7 H-law, H-range and H-motion. 8 candidates and rungs. 9 ends2. 10 training places and evaluation parts. 11 checks.", ""]
        self.sec_config()
        self.sec_ladder()
        self.sec_farthest()
        self.sec_baseline()
        self.sec_other_arms()
        self.sec_vneg_vtrained()
        self.sec_conditions()
        self.sec_hypotheses()
        self.sec_candidates()
        self.sec_ends2()
        self.sec_places()
        self.sec_checks()
        return "\n".join(out).rstrip("\n") + "\n"

    # ---- 0 config
    def sec_config(self):
        g, out = self.g, self.out
        out += ["## 0 Rungs, epochs, thresholds and Real pixel sums", ""]
        rows = [[k, g.t("rungs", k)] for k in ("final", "n3", "small", "large")]
        table(out, ["list", "rungs"], rows, source="`rungs.<list>`")
        arms = [a for a in ARMS if isinstance(g.raw("config", "epochs", a), dict)]
        rows = []
        for a in arms:
            for c in ordered(keys_of(g.raw("config", "epochs", a)), list(LADDER_CONDS) + list(BASE_CONDS) + ["nine"]):
                rows.append([ARM_NAME[a], c, g.t("config", "epochs", a, c), g.t("config", "seeds", a)])
        d = g.raw("config", "epochs_described")
        for a in ARMS:
            if isinstance(d, dict) and isinstance(d.get(a), dict):
                for c in sorted(d[a]):
                    rows.append([ARM_NAME[a], c + " (described)", g.t("config", "epochs_described", a, c), g.t("config", "seeds", a)])
        table(out, ["model", "condition", "epochs", "seeds"], rows, source="`config.epochs.<arm>.<cond>`, `config.seeds.<arm>`")
        th = g.raw("config", "thresholds")
        table(out, ["threshold", "value"], [[k, g.f("config", "thresholds", k)] for k in (ordered(keys_of(th), list(THRESHOLDS)) if isinstance(th, dict) else list(THRESHOLDS))], source="`config.thresholds.<name>`")
        ref = g.raw("reference")
        rows = []
        for kind in ordered(keys_of(ref), ["n1", "n3", "old"]):
            for z in ordered(keys_of(ref[kind]), self.size_order()):
                rows.append([kind, z, g.i("reference", kind, z, "n"), g.f("reference", kind, z, "area"), g.f("reference", kind, z, "R"), g.f("reference", kind, z, "R4"), g.t("reference", kind, z, "part")])
        table(out, ["kind", "size", "n", "area", "R", "R4", "part"], rows,
              source="`reference.<kind>.<size>.<key>`. R is the Real cloth pixel sum over steps 1-12 averaged over the episodes, R4 over steps 5-12. The kinds are n1, n3 and old (the nine cloth_sim sizes)")

    # ---- model and reference tables shared by the sections 1, 3 and 4
    def ref_table(self, arm, cond, sizes, label="rung"):
        """two tables: the geometry of the sizes (side, sign, edge, R, d) and the readouts of Real, Enc→Dec and copy"""
        g, out = self.g, self.out
        s4 = cond in START4
        kind = COND_KIND[cond]
        sfx = "4" if s4 else ""
        hdr = [label, "area", "side", "sgn", "edge", "inside_range", "n", f"R{sfx}_s", f"R{sfx}_edge", f"R{sfx}_edge_kind", f"d{sfx}"]
        rows = []
        for r in sizes:
            b = ("rows", arm, cond, r)
            rows.append([r, g.f(*b, "area"), g.t(*b, "side"), g.i(*b, "sgn"), g.t(*b, "edge"), g.t(*b, "inside_range"), g.i("reference", kind, r, "n"), g.f(*b, f"R{sfx}_s"), g.f(*b, f"R{sfx}_edge"), g.t(*b, f"R{sfx}_edge_kind"), g.f(*b, f"d{sfx}")])
        table(out, hdr, rows, source=f"`rows.{arm}.{cond}.<{label}>.<key>` and `reference.{kind}.<{label}>.n`")
        if s4:
            hdr = [label, "Real P_roll", "Real g", "Enc→Dec P_roll"]
        else:
            hdr = [label, "Real P_roll", "Real P_1", "Real E1", "Real g", "Enc→Dec P_roll", "Enc→Dec P_1", "copy E1"]
        rows = []
        for r in sizes:
            b = ("rows", arm, cond, r)
            if s4:
                rows.append([r, g.v(*b, "real", "P_roll"), g.v(*b, "real", "g"), g.b(*b, "enc_dec", "P_roll")])
            else:
                rows.append([r, g.v(*b, "real", "P_roll"), g.v(*b, "real", "P_1"), g.v(*b, "real", "E1"), g.v(*b, "real", "g"), g.b(*b, "enc_dec", "P_roll"), g.b(*b, "enc_dec", "P_1"), g.v(*b, "copy", "E1")])
        table(out, hdr, rows, source=f"`rows.{arm}.{cond}.<{label}>.real.<key>`, `.enc_dec.<key>`, `.copy.E1`. Real and copy cells are the value of the band")

    def pk_ref_table(self, arm, cond, sizes, label="rung"):
        """P(k) of Enc→Dec and copy for every size, one row per step"""
        g, out = self.g, self.out
        s4 = cond in START4
        ks = range(5, 13) if s4 else range(1, 13)
        kinds = [("Enc→Dec", "enc_dec"), ("copy", "copy")] + ([("copy_from0", "copy_from0")] if s4 else [])
        hdr = ["k"] + [f"{r} {name}" for r in sizes for name, _ in kinds]
        rows = [[str(k)] + [g.b("rows", arm, cond, r, key, "P_k", str(k)) for r in sizes for _, key in kinds] for k in ks]
        table(out, hdr, rows, source=f"`rows.{arm}.{cond}.<{label}>.enc_dec.P_k.<k>`, `.copy.P_k.<k>`" + (". The copy of a start step 4 row is R(4) / R(k), taken from the frame at step 4. `.copy_from0.P_k.<k>` is R(0) / R(k)" if s4 else ""))

    def model_table(self, arm, cond, sizes, class_cond=None, label="rung"):
        """one row per size and scope (arm, then every seed). Class cells only on the arm row, from classes.<class_cond>"""
        g, out = self.g, self.out
        s4 = cond in START4
        seeds = self.seeds(arm, "rows", arm, cond, sizes[0] if sizes else "")
        cols = [("P_roll", "P_roll")] + ([] if s4 else [("P_1", "P_1")]) + [("g_roll", "g_roll"), ("u_roll", "u_roll")]
        if class_cond:
            cols += [("class roll", "@roll")]
        if not s4:
            cols += [("g_one", "g_one"), ("u_one", "u_one")]
            if class_cond:
                cols += [("class one", "@one")]
            cols += [("E1", "E1")]
        cols += [("drift_slope", "drift_slope")]
        hdr = [label, "scope"] + [h for h, _ in cols]
        rows = []
        for r in sizes:
            scopes = [("arm", ("arm",))] + [(f"seed {sd}", ("seeds", sd)) for sd in seeds]
            for name, sub in scopes:
                row = [r, name]
                for _, key in cols:
                    if key.startswith("@"):
                        row.append(g.t("classes", class_cond, r, key[1:], "class") if name == "arm" else "")
                    else:
                        row.append(g.b("rows", arm, cond, r, *sub, key))
                rows.append(row)
        src = f"`rows.{arm}.{cond}.<{label}>.arm.<measure>` and `.seeds.<seed>.<measure>`" + (f", class from `classes.{class_cond}.<{label}>.roll.class` and `.one.class`" if class_cond else "")
        table(out, hdr, rows, source=src)

    def class_tables(self, cond, sizes, root=None):
        """the class flags and the u values of the classes of `cond`. root is the json path of the classes of the condition: ("classes", cond) unless it is given
        (("classes_variant_d_n1", "ln3") for the variant of choice C16)"""
        g, out = self.g, self.out
        root = tuple(root) if root else ("classes", cond)
        where = ".".join(root)
        meas = ["roll"] + ([] if cond in START4 else ["one"])
        flags = ["all_finite", "all_le_third", "bands_hi_le_third", "all_ge_two_thirds", "bands_lo_ge_two_thirds", "all_in_middle", "bands_in_middle"]
        rows, vrows, labels = [], [], None
        for r in sizes:
            for m in meas:
                b = root + (r, m)
                rows.append([r, m, g.t(*b, "class")] + [g.t(*b, k) for k in flags])
                labs = g.raw(*b, "labels")
                if labels is None and isinstance(labs, list):
                    labels = labs
        n = len(labels) if labels else 10
        hdr_v = ["rung", "measure"] + (["u " + str(j + 1) for j in range(n)] if not labels else [short_label(x) for x in labels]) + ["seed 1 band", "seed 2 band"]
        for r in sizes:
            for m in meas:
                b = root + (r, m)
                vrows.append([r, m] + [g.f(*b, "values", j) for j in range(n)] + [g.b(*b, "seed_bands", "1"), g.b(*b, "seed_bands", "2")])
        table(out, ["rung", "measure", "class"] + flags, rows, source=f"`{where}.<rung>.<roll|one>.<key>`")
        table(out, hdr_v, vrows, source=f"`{where}.<rung>.<roll|one>.values.<j>` (u of each run-checkpoint, point value) and `.seed_bands.<seed>`")

    # ---- 1 all9 ladder
    def sec_ladder(self):
        out = self.out
        out += ["## 1 all9, ladder rungs", ""]
        if not self.conds_of("all9", LADDER_CONDS):
            out += ["none", ""]
        for j, cond in enumerate(self.conds_of("all9", LADDER_CONDS), 1):
            sizes = self.sizes_of("all9", cond)
            out += [f"### 1.{j} {COND_TEXT[cond]}", ""]
            self.ref_table("all9", cond, sizes)
            self.pk_ref_table("all9", cond, sizes)
            self.model_table("all9", cond, sizes, class_cond=cond)
            self.class_tables(cond, sizes)

    # ---- 2 P(k) at the farthest rung
    def sec_farthest(self):
        g, out = self.g, self.out
        out += ["## 2 P(k) at the farthest rung of each side", "",
                "The farthest rung of a side is `hypotheses.sides.<side>.farthest`, the farthest rung that passed V-neg. A side without such a rung gets the rung with the largest `rows.all9.ln1.<rung>.d`. "
                "Real is 1 at every step. Enc→Dec and copy are the rows of all9. The same values are drawn in the figure fig_law_pk_farthest.png.", ""]
        for side in SIDES:
            r = self.farthest(side)
            if r is None:
                out += [f"### {side} side: no rung", ""]
                continue
            out += [f"### {side} side: {r}", ""]
            if not isinstance(self.g.raw("hypotheses", "sides", side, "farthest"), str) and self.g.raw("hypotheses", "sides", side, "used") is False:
                out += [f"No rung of the {side} side passed V-neg (`hypotheses.sides.{side}.used`).", ""]
            hdr = ["k", "Real", "Enc→Dec", "copy", "all9", "mid4L", "ind only", "ends2"]
            rows = []
            for k in range(1, 13):
                k = str(k)
                rows.append([k, g.v("rows", "all9", "ln1", r, "real", "P_roll"), g.b("rows", "all9", "ln1", r, "enc_dec", "P_k", k), g.b("rows", "all9", "ln1", r, "copy", "P_k", k)]
                            + [g.b("rows", a, "ln1", r, "arm", "P_k", k) for a in ARMS])
            table(out, hdr, rows, source=f"`rows.<arm>.ln1.{r}.arm.P_k.<k>`, `rows.all9.ln1.{r}.enc_dec.P_k.<k>`, `rows.all9.ln1.{r}.copy.P_k.<k>`, Real from `rows.all9.ln1.{r}.real.P_roll`")
            v = self.farthest_by_d(side)
            if v is not None and v != r:
                out += [f"The rung with the largest d among all rungs of the {side} side is {v}.", ""]
                rows = [[str(k)] + [g.b("rows", a, "ln1", v, "arm", "P_k", str(k)) for a in ARMS] for k in range(1, 13)]
                table(out, ["k", "all9", "mid4L", "ind only", "ends2"], rows, source=f"`rows.<arm>.ln1.{v}.arm.P_k.<k>`")

    # ---- 3 baseline
    def sec_baseline(self):
        out = self.out
        out += ["## 3 all9, in-range baseline sizes", "",
                "Sizes inside the training range. The side, the edge and the sign follow the nearer edge. A size that is its own edge has d = 0 and no u. There is no class.", ""]
        if not self.conds_of("all9", BASE_CONDS):
            out += ["none", ""]
        for j, cond in enumerate(self.conds_of("all9", BASE_CONDS), 1):
            sizes = self.sizes_of("all9", cond)
            out += [f"### 3.{j} {COND_TEXT[cond]}", ""]
            self.ref_table("all9", cond, sizes, label="size")
            self.pk_ref_table("all9", cond, sizes, label="size")
            self.model_table("all9", cond, sizes, label="size")

    # ---- 4 mid4L and ind only
    def sec_other_arms(self):
        out = self.out
        out += ["## 4 mid4L and ind only, ladder rungs", "",
                "Each model has its own range edge, so d, the side and the sign differ from all9. There is no class.", ""]
        for j, arm in enumerate(("mid4L", "ind"), 1):
            if "ln1" not in self.conds_of(arm, ("ln1",)):
                out += [f"### 4.{j} {ARM_NAME[arm]}: no ln1 rows", ""]
                continue
            sizes = self.sizes_of(arm, "ln1")
            out += [f"### 4.{j} {ARM_NAME[arm]}", ""]
            self.ref_table(arm, "ln1", sizes)
            self.model_table(arm, "ln1", sizes)

    # ---- 5 V-neg and V-trained
    def sec_vneg_vtrained(self):
        g, out = self.g, self.out
        out += ["## 5 V-neg and V-trained", ""]
        rows = [[r, g.b("vneg", r, "u_ind"), g.t("vneg", r, "pass")] for r in self.rung_list("final")]
        table(out, ["rung", "u_ind (ind only, ln1, arm)", "pass"], rows, source="`vneg.<rung>.u_ind`, `vneg.<rung>.pass` (pass: the point value of u_ind is larger than 1/3)")
        vt = g.raw("vtrained")
        labels = sorted(vt.keys(), key=label_key) if isinstance(vt, dict) else []
        rows = []
        for lab in labels:
            sizes = ordered((vt[lab] or {}).keys(), list(BASELINE)) if isinstance(vt[lab], dict) else []
            for z in sizes:
                row = [lab, z]
                for m in ("P_roll", "P_1", "E1"):
                    row += [g.b("vtrained", lab, z, m, "this_test"), g.b("vtrained", lab, z, m, "longer")]
                rows.append(row)
        hdr = ["label", "size"] + [f"{m} {w}" for m in ("P_roll", "P_1", "E1") for w in ("this test", "30 epoch test")]
        table(out, hdr, rows, source="`vtrained.<label>.<size>.<measure>.this_test` (bn1 part of this test) and `.longer` (values/longer.json)")

    # ---- 6 conditions
    def sec_conditions(self):
        g, out = self.g, self.out
        out += ["## 6 Condition differences and delta0 (all9)", "",
                "g_roll differences are taken per seed and averaged over the two seeds, draw by draw. The in-range baseline rows are bn3 minus bn1 and bn1s4 minus bn1.", ""]
        seeds = self.seeds("all9")
        d = g.raw("conditions", "n3_minus_n1")
        sizes = ordered(d.keys(), self.rung_list("n3") + list(BASELINE)) if isinstance(d, dict) else []
        rows = [[z] + [g.b("conditions", "n3_minus_n1", z, "seeds", sd) for sd in seeds] + [g.b("conditions", "n3_minus_n1", z, "arm")] for z in sizes]
        table(out, ["size"] + [f"seed {sd}" for sd in seeds] + ["arm"], rows, source="`conditions.n3_minus_n1.<size>.seeds.<seed>`, `.arm` (g_roll of n3 minus g_roll of n1)")
        d = g.raw("conditions", "start4_minus_start0")
        sizes = ordered(d.keys(), self.rung_list("final") + list(BASELINE)) if isinstance(d, dict) else []
        rows = []
        for z in sizes:
            for var in ("first8", "same_steps", "full"):
                rows.append([z, var] + [g.b("conditions", "start4_minus_start0", z, var, "seeds", sd) for sd in seeds] + [g.b("conditions", "start4_minus_start0", z, var, "arm")])
        table(out, ["size", "variant"] + [f"seed {sd}" for sd in seeds] + ["arm"], rows,
              source="`conditions.start4_minus_start0.<size>.<variant>.seeds.<seed>`, `.arm`. first8: g_roll of ln1s4 (steps 5-12) minus g_roll of ln1 (steps 1-8). same_steps: minus g_roll of ln1 over steps 5-12. full: minus g_roll of ln1 over steps 1-12")
        d = g.raw("conditions", "delta0")
        sizes = ordered(d.keys(), self.rung_list("n3") + list(BASELINE)) if isinstance(d, dict) else []
        hdr = ["size", "delta0", "mean_abs_delta0", "abs_mean_delta0", "n3_minus_n1_arm", "n_valid_pairs", "flag_mean_abs", "flag_abs_mean", "recon n1 part", "recon n3 part"] + [f"frame0 {k}" for k in FRAME0_KEYS]
        rows = []
        for z in sizes:
            b = ("conditions", "delta0", z)
            rows.append([z, g.b(*b, "delta0"), g.b(*b, "mean_abs_delta0"), g.f(*b, "abs_mean_delta0"), g.f(*b, "n3_minus_n1_arm"), g.i(*b, "n_valid_pairs"), g.t(*b, "flag_mean_abs"), g.t(*b, "flag_abs_mean"),
                         g.t(*b, "recon_parts", "n1"), g.t(*b, "recon_parts", "n3")] + self.frame0_cells(*b, "decoded_frame0_difference"))
        table(out, hdr, rows, source="`conditions.delta0.<size>.<key>`. flag_mean_abs: mean_abs_delta0 value > 0.10 · |n3_minus_n1_arm|. flag_abs_mean: abs_mean_delta0 > 0.10 · |n3_minus_n1_arm|. "
                                     "The columns frame0 are `conditions.delta0.<size>.decoded_frame0_difference.<key>`: the difference |frame n1 - frame n3| of the decoded first frames of the n1 and n3 videos of a pair (0-255, all pixels and channels, "
                                     "from values/pairs_frame0.json). max_of_max and mean_of_max are the maximum and the mean over the pairs of the maximum difference of a pair. mean_of_mean and max_of_mean are the mean and the maximum over the pairs "
                                     "of the mean difference of a pair. A dash is a null: the file or the size is missing")
        self.sec_variant_d_n1()

    def frame0_cells(self, *base):
        """the five cells of conditions.delta0.<size>.decoded_frame0_difference: n_pairs as an integer, the four others with three decimals. An entry that is null (the file or the size is missing)
        gives five dashes. The dashes are traced under the paths of the five keys, as the cells of a dict would be"""
        g = self.g
        entry = g.raw(*base)
        cells = []
        for k in FRAME0_KEYS:
            if isinstance(entry, dict):
                cells.append(g.i(*base, k) if k == "n_pairs" else g.f(*base, k))
            else:
                cells.append(g._t(tuple(base) + (k,), DASH))
        return cells

    # ---- 6.1 the n3 rows with the d of n1 (variant of choice C16)
    def sec_variant_d_n1(self):
        """one table with the d of n3 and the d of n1, the u of the arm with both d and the class with both d (rungs.n3 of ln3, then the baseline sizes of bn3), a table of the seed values with both d,
        and the class tables of the variant. The class cells are empty on a bn3 row (no class for the baseline sizes, choice C20)."""
        g, out = self.g, self.out
        out += ["### 6.1 The n3 rows with the d of n1 (variant of choice C16)", "",
                "A row of n3 has the d of the Real cloth pixels of n3. The variant has the d of the same size in n1 (ln1 for the rows of ln3, bn1 for the rows of bn3). The draws of g are the same. Only d changes. "
                "A class cell is empty on a bn3 row.", ""]
        conds = [c for c in ("ln3", "bn3") if c in self.conds_of("all9", ("ln3", "bn3"))]
        rows = []
        for cond in conds:
            for r in self.sizes_of("all9", cond):
                b, v = ("rows", "all9", cond, r), ("rows", "all9", cond, r, "variant_d_n1")
                row = [r, cond, g.f(*b, "d"), g.f(*v, "d")]
                for m in ("roll", "one"):
                    cls = [g.t("classes", cond, r, m, "class"), g.t("classes_variant_d_n1", cond, r, m, "class")] if cond == "ln3" else ["", ""]
                    row += [g.b(*b, "arm", f"u_{m}"), g.b(*v, "arm", f"u_{m}")] + cls
                rows.append(row)
        hdr = ["size", "condition", "d of n3", "d of n1", "u_roll, d of n3", "u_roll, d of n1", "class roll, d of n3", "class roll, d of n1", "u_one, d of n3", "u_one, d of n1", "class one, d of n3", "class one, d of n1"]
        table(out, hdr, rows, source="`rows.all9.<ln3|bn3>.<size>.d`, `.variant_d_n1.d`, `.arm.u_roll`, `.variant_d_n1.arm.u_roll` (u_one the same), class from `classes.ln3.<size>.<roll|one>.class` and `classes_variant_d_n1.ln3.<size>.<roll|one>.class`")
        seeds = self.seeds("all9")
        rows = []
        for cond in conds:
            for r in self.sizes_of("all9", cond):
                for sd in seeds:
                    b, v = ("rows", "all9", cond, r, "seeds", sd), ("rows", "all9", cond, r, "variant_d_n1", "seeds", sd)
                    rows.append([r, cond, f"seed {sd}", g.b(*b, "u_roll"), g.b(*v, "u_roll"), g.b(*b, "u_one"), g.b(*v, "u_one")])
        table(out, ["size", "condition", "scope", "u_roll, d of n3", "u_roll, d of n1", "u_one, d of n3", "u_one, d of n1"], rows,
              source="`rows.all9.<ln3|bn3>.<size>.seeds.<seed>.u_roll` and `.variant_d_n1.seeds.<seed>.u_roll` (u_one the same)")
        sizes = self.sizes_of("all9", "ln3") if "ln3" in conds else []
        if sizes:
            out += ["Classes of ln3 with the d of n1:", ""]
            self.class_tables("ln3", sizes, root=("classes_variant_d_n1", "ln3"))

    # ---- 7 H-law, H-range, H-motion
    def mark_rows(self, items):
        """rows (name, mark, true_condition, false_condition) of the hypotheses in `items` = [(name, path)]"""
        g = self.g
        return [[name, g.t(*p, "mark"), g.t(*p, "true_condition"), g.t(*p, "false_condition")] for name, p in items]

    def sec_hypotheses(self):
        g, out = self.g, self.out
        out += ["## 7 H-law, H-range and H-motion: inputs and marks", ""]
        table(out, ["hypothesis", "mark", "true_condition", "false_condition"],
              self.mark_rows([("H-law", ("hypotheses", "h_law")), ("H-law, d of n1 (variant of choice C16)", ("hypotheses", "h_law", "variant_d_n1")), ("H-range", ("hypotheses", "h_range")),
                              ("H-motion", ("hypotheses", "h_motion")), ("H-motion, V-neg rungs only", ("hypotheses", "h_motion", "variant_vneg_pass_rungs_only"))]),
              source="`hypotheses.<h>.mark`, `.true_condition`, `.false_condition`, and the same keys of `hypotheses.h_law.variant_d_n1` and `hypotheses.h_motion.variant_vneg_pass_rungs_only`. The marks are the words true, false and undetermined")
        sides = [s for s in SIDES if isinstance(g.raw("hypotheses", "sides", s), dict)]
        rows = [[s] + [g.t("hypotheses", "sides", s, k) for k in ("rungs", "used_rungs", "used", "range_side", "farthest", "nearest")] for s in sides]
        table(out, ["side", "rungs", "used_rungs", "used", "range_side", "farthest", "nearest"], rows, source="`hypotheses.sides.<side>.<key>` (used_rungs are the rungs that passed V-neg)")
        rows = []
        for s in sides:
            for r in g.raw("hypotheses", "sides", s, "rungs") or []:
                rows.append([s, r, g.t("hypotheses", "sides", s, "vneg_pass", r), g.f("hypotheses", "sides", s, "d_ln1", r)])
        table(out, ["side", "rung", "vneg_pass", "d_ln1"], rows, source="`hypotheses.sides.<side>.vneg_pass.<rung>`, `.d_ln1.<rung>` (d_ln1 only for the used rungs)")
        # H-law, with the variant of choice C16 (the d of n1 for the n3 rows) beside the primary class_ln3, true_part and false_part
        out += [f"H-law: used sides {g.t('hypotheses', 'h_law', 'used_sides')}.", ""]
        base, var = ("hypotheses", "h_law", "per_side"), ("hypotheses", "h_law", "variant_d_n1", "per_side")
        hdr = ["side", "farthest", "class_ln1", "has_n3", "class_ln3", "class_ln3, d of n1", "class_ln1s4", "true_part", "true_part, d of n1", "false_part", "false_part, d of n1"]
        rows = [[s, g.t(*base, s, "farthest"), g.t(*base, s, "class_ln1"), g.t(*base, s, "has_n3"), g.t(*base, s, "class_ln3"), g.t(*var, s, "class_ln3"), g.t(*base, s, "class_ln1s4"),
                 g.t(*base, s, "true_part"), g.t(*var, s, "true_part"), g.t(*base, s, "false_part"), g.t(*var, s, "false_part")]
                for s in ordered(set(keys_of(g.raw(*base))) | set(keys_of(g.raw(*var))), list(SIDES))]
        table(out, hdr, rows, source="`hypotheses.h_law.per_side.<side>.<key>`. The columns with d of n1 are `hypotheses.h_law.variant_d_n1.per_side.<side>.class_ln3`, `.true_part` and `.false_part`")
        # H-range
        hr = g.raw("hypotheses", "h_range")
        out += [f"H-range: range sides {g.t('hypotheses', 'h_range', 'range_sides')}. h_law_true_condition {g.t('hypotheses', 'h_range', 'h_law_true_condition')}.", ""]
        ps = hr.get("per_side") if isinstance(hr, dict) else None
        seeds = self.seeds("all9")
        rows = []
        for s in ordered(keys_of(ps), list(SIDES)):
            b = ("hypotheses", "h_range", "per_side", s)
            rows.append([s, g.t(*b, "far"), g.t(*b, "near")] + [g.f(*b, k, sd) for k in ("g_far", "g_near", "diff") for sd in seeds]
                        + [g.t(*b, "both_diff_ge_gap"), g.t(*b, "both_diff_le_zero"), g.t(*b, "far_class_ln1"), g.t(*b, "far_class_partial_or_clamped")])
        hdr = ["side", "far", "near"] + [f"{k} seed {sd}" for k in ("g_far", "g_near", "diff") for sd in seeds] + ["both_diff_ge_gap", "both_diff_le_zero", "far_class_ln1", "far_class_partial_or_clamped"]
        table(out, hdr, rows, source="`hypotheses.h_range.per_side.<side>.<key>` (g values are point values of the seed values)")
        # H-motion
        for title, base in (("H-motion", ("hypotheses", "h_motion")), ("H-motion, V-neg rungs only", ("hypotheses", "h_motion", "variant_vneg_pass_rungs_only"))):
            pr = g.raw(*base, "per_rung")
            rows = [[r] + [g.f(*base, "per_rung", r, "e1_seed", sd) for sd in seeds] + [g.t(*base, "per_rung", r, "both_le_e1_true"), g.t(*base, "per_rung", r, "both_ge_e1_false")]
                    for r in ordered(keys_of(pr), self.rung_list("final"))]
            out += [f"{title}:", ""]
            table(out, ["rung"] + [f"E1 seed {sd}" for sd in seeds] + ["both_le_e1_true", "both_ge_e1_false"], rows, source="`" + ".".join(base) + ".per_rung.<rung>.<key>`")

    # ---- 8 candidates and rungs
    def sec_candidates(self):
        g, out = self.g, self.out
        out += ["## 8 Candidates and rungs", ""]
        hdr = ["candidate", "stage0_candidate_passes", "stage0_failed_n1", "stage0_failed_n3", "stage0_chosen", "in_final", "n3_in_final", "dropped_by_s1", "n3_dropped_by_s1", "s1_reason"]
        keys = ["stage0_candidate_passes", "stage0_failed_n1", "stage0_failed_n3", "stage0_chosen", "in_final", "n3_in_final", "dropped_by_s1", "n3_dropped_by_s1", "s1_reason"]
        cs = g.raw("rungs", "candidates")
        names = ordered((cs or {}).keys(), list(CANDIDATES)) if isinstance(cs, dict) else list(CANDIDATES)
        rows = [[c] + [g.t("rungs", "candidates", c, k) for k in keys] for c in names]
        table(out, hdr, rows, source="`rungs.candidates.<candidate>.<key>`. One row is one candidate")
        rows = [["final", g.t("rungs", "final")], ["n3", g.t("rungs", "n3")], ["small", g.t("rungs", "small")], ["large", g.t("rungs", "large")],
                ["source", g.t("rungs", "source")],
                ["plan rungs", g.t("rungs", "plan", "rungs")], ["plan n3", g.t("rungs", "plan", "n3")], ["plan source", g.t("rungs", "plan", "source")],
                ["stage0_selection_equals_rungs_json", g.t("rungs", "stage0_selection_equals_rungs_json")]]
        table(out, ["entry", "value"], rows, source="`rungs.<entry>` (final and n3 are the rungs that the evaluation used)")
        sel = g.raw("rungs", "stage0_selection")
        if isinstance(sel, dict):
            rows = []
            for s in SIDES:
                b = ("rungs", "stage0_selection", s)
                n3u = g.raw(*b, "n3_usable")
                rows.append([s, g.t(*b, "rungs"), g.t(*b, "n3_usable") if not isinstance(n3u, dict) else ", ".join(f"{r}: {g.t(*b, 'n3_usable', r)}" for r in sorted(n3u)), g.t(*b, "far_rung"), g.t(*b, "far_is_fallback")])
            table(out, ["side", "rungs", "n3_usable", "far_rung", "far_is_fallback"], rows, source="`rungs.stage0_selection.<side>.<key>` (the rule of the design applied to stage0.json)")
            out += [f"h_law_sides {g.t('rungs', 'stage0_selection', 'h_law_sides')}, h_range_sides {g.t('rungs', 'stage0_selection', 'h_range_sides')}, both_sides_empty {g.t('rungs', 'stage0_selection', 'both_sides_empty')}.", ""]
        else:
            out += ["stage0_selection: " + g.t("rungs", "stage0_selection") + ".", ""]

    # ---- 9 ends2
    def sec_ends2(self):
        g, out = self.g, self.out
        out += ["## 9 ends2 (trained on a026 and a248 only)", ""]
        nine = g.raw("ends2", "nine")
        sizes = ordered(keys_of(nine), self.size_order())
        seeds = self.seeds("ends2")
        out += ["### 9.1 Sizes inside the range that ends2 did not train", "",
                "u_end is the pull toward the nearer trained size e of the model, g_end / d_end. For a080 the end is chosen draw by draw. The seed rows are means over epochs 26-30 of the seed, the epoch 15 rows are one label.", ""]
        hdr = ["size", "e", "d_end", "d_end_to_a026", "d_end_to_a248", "n", "Real P_roll", "Real P_1", "Real E1", "Enc→Dec P_roll", "Enc→Dec P_1", "copy E1"]
        rows = []
        for z in sizes:
            b = ("ends2", "nine", z)
            rows.append([z, g.t(*b, "e"), g.f(*b, "d_end"), g.f(*b, "d_end_to_a026"), g.f(*b, "d_end_to_a248"), g.i("reference", "old", z, "n"), g.v(*b, "real", "P_roll"), g.v(*b, "real", "P_1"), g.v(*b, "real", "E1"),
                         g.b(*b, "enc_dec", "P_roll"), g.b(*b, "enc_dec", "P_1"), g.v(*b, "copy", "E1")])
        table(out, hdr, rows, source="`ends2.nine.<size>.<key>` and `reference.old.<size>.n`. Real and copy cells are the value of the band")
        hdr = ["k"] + [f"{z} {name}" for z in sizes for name in ("Enc→Dec", "copy")]
        rows = [[str(k)] + [g.b("ends2", "nine", z, key, "P_k", str(k)) for z in sizes for key in ("enc_dec", "copy")] for k in range(1, 13)]
        table(out, hdr, rows, source="`ends2.nine.<size>.enc_dec.P_k.<k>`, `ends2.nine.<size>.copy.P_k.<k>`")
        hdr = ["size", "scope"] + list(MEASURES_E)
        rows = []
        for z in sizes:
            for sd in seeds:
                rows.append([z, f"seed {sd}, epochs 26-30"] + [g.b("ends2", "nine", z, "seeds", sd, m) for m in MEASURES_E])
            for sd in seeds:
                rows.append([z, f"seed {sd}, epoch 15"] + [g.b("ends2", "nine", z, "epoch15", sd, m) for m in MEASURES_E])
        table(out, hdr, rows, source="`ends2.nine.<size>.seeds.<seed>.<measure>`, `ends2.nine.<size>.epoch15.<seed>.<measure>`")
        flags = ["all_finite", "all_abs_le_third", "bands_in_pm_third", "all_ge_third", "bands_lo_ge_third", "all_le_minus_third", "bands_hi_le_minus_third"]
        rows, vrows, labels = [], [], None
        for z in sizes:
            for m in ("roll", "one"):
                b = ("ends2", "nine", z, f"class_{m}")
                rows.append([z, m, g.t(*b, "class")] + [g.t(*b, k) for k in flags])
                labs = g.raw(*b, "labels")
                if labels is None and isinstance(labs, list):
                    labels = labs
        n = len(labels) if labels else 10
        table(out, ["size", "measure", "class"] + flags, rows, source="`ends2.nine.<size>.class_<roll|one>.<key>`")
        for z in sizes:
            for m in ("roll", "one"):
                b = ("ends2", "nine", z, f"class_{m}")
                vrows.append([z, m] + [g.f(*b, "values", j) for j in range(n)] + [g.b(*b, "seed_bands", "1"), g.b(*b, "seed_bands", "2")])
        table(out, ["size", "measure"] + (["u " + str(j + 1) for j in range(n)] if not labels else [short_label(x) for x in labels]) + ["seed 1 band", "seed 2 band"], vrows,
              source="`ends2.nine.<size>.class_<roll|one>.values.<j>` (u_end of each run-checkpoint, point value) and `.seed_bands.<seed>`")
        a080 = g.raw("ends2", "nine", "a080", "labels")
        if isinstance(a080, dict):
            rows = [[lab] + [g.t("ends2", "nine", "a080", "labels", lab, "end_roll"), g.f("ends2", "nine", "a080", "labels", lab, "u_end_roll", "value"), g.t("ends2", "nine", "a080", "labels", lab, "end_one"),
                             g.f("ends2", "nine", "a080", "labels", lab, "u_end_one", "value")] for lab in sorted(a080, key=label_key)]
            table(out, ["a080 label", "end_roll", "u_end_roll", "end_one", "u_end_one"], rows, source="`ends2.nine.a080.labels.<label>.<key>` (the end that the point value went to)")
        rows = [[z] + [g.f("ends2", "delta_e1", z, "seeds", sd) for sd in seeds] + [g.f("ends2", "delta_e1", z, "epoch15"), g.t("ends2", "delta_e1", z, "reference_trained")] for z in ordered(keys_of(g.raw("ends2", "delta_e1")), self.size_order())]
        table(out, ["size"] + [f"delta E1 seed {sd}" for sd in seeds] + ["delta E1 epoch 15 against ref", "reference_trained"], rows,
              source="`ends2.delta_e1.<size>.seeds.<seed>` (E1 of ends2 minus E1 of all9, same seed), `.epoch15` (E1 of ends2 at epoch 15 minus the mixed-arm E1 of longer.json), `.reference_trained`")
        # ---- 9.2 ladder
        out += ["### 9.2 ends2, ladder rungs", ""]
        sizes = self.sizes_of("ends2", "ln1")
        self.ref_table("ends2", "ln1", sizes)
        self.model_table("ends2", "ln1", sizes)
        dg = g.raw("ends2", "delta_g")
        rungs = ordered(keys_of(dg), self.rung_list("final"))
        gpus = sorted({k for r in rungs for k in keys_of((dg[r] or {}).get("vl4_largest_abs_diff") if isinstance(dg[r], dict) else None)})
        hdr = ["rung"] + [f"delta g seed {sd}" for sd in seeds] + ["eval GPU all9", "eval GPU ends2"] + [f"VL4 largest abs diff {x}" for x in gpus]
        rows = [[r] + [g.b("ends2", "delta_g", r, "seeds", sd) for sd in seeds] + [g.t("ends2", "delta_g", r, "eval_gpu", "all9"), g.t("ends2", "delta_g", r, "eval_gpu", "ends2")]
                + [g.e("ends2", "delta_g", r, "vl4_largest_abs_diff", x) for x in gpus] for r in rungs]
        table(out, hdr, rows, source="`ends2.delta_g.<rung>.seeds.<seed>` (g_roll of ends2 minus g_roll of all9, same seed), `.eval_gpu.<arm>` (one GPU name per seed part in seed order, a dash for a part that is missing), "
                                     "`.vl4_largest_abs_diff.<gpu>`")
        # ---- 9.3 VE3
        out += ["### 9.3 VE3: the trained sizes a026 and a248", ""]
        ve = g.raw("ends2", "ve3")
        rows = []
        for z in ordered(keys_of(ve), list(BASELINE)):
            scopes = [(f"seed {sd}, epochs 26-30", ("seeds", sd)) for sd in seeds]
            labs = ve[z].get("labels") if isinstance(ve[z], dict) else None
            scopes += [(lab, ("labels", lab)) for lab in sorted(keys_of(labs), key=label_key)]
            for name, sub in scopes:
                rows.append([z, name] + [g.b("ends2", "ve3", z, *sub, m) for m in ("P_1", "P_roll", "E1")])
        table(out, ["size", "scope", "P_1", "P_roll", "E1"], rows, source="`ends2.ve3.<size>.seeds.<seed>.<measure>`, `ends2.ve3.<size>.labels.<label>.<measure>`")
        # ---- 9.4 H-E
        out += ["### 9.4 H-E1, H-E2 and H-E3: inputs and marks", ""]
        table(out, ["hypothesis", "mark", "true_condition", "false_condition"],
              self.mark_rows([("H-E1", ("ends2", "h_e1")), ("H-E2", ("ends2", "h_e2")), ("H-E3", ("ends2", "h_e3")), ("H-E3, all final rungs", ("ends2", "h_e3", "variant_all_final_rungs"))]),
              source="`ends2.<h>.mark`, `.true_condition`, `.false_condition`")
        rows = [[z, g.t("ends2", "h_e1", "classes_roll", z)] for z in ordered(keys_of(g.raw("ends2", "h_e1", "classes_roll")), self.size_order())]
        out += [f"H-E1: n_middle_toward_or_away {g.i('ends2', 'h_e1', 'n_middle_toward_or_away')}.", ""]
        table(out, ["size", "rollout class"], rows, source="`ends2.h_e1.classes_roll.<size>`")
        rows = [[z] + [g.f("ends2", "h_e2", "u_end_roll_seed", z, sd) for sd in seeds] for z in ordered(keys_of(g.raw("ends2", "h_e2", "u_end_roll_seed")), self.size_order())]
        out += [f"H-E2: n_middle_both_ge_third {g.i('ends2', 'h_e2', 'n_middle_both_ge_third')}, all_middle_have_a_seed_lt_third {g.t('ends2', 'h_e2', 'all_middle_have_a_seed_lt_third')}.", ""]
        table(out, ["size"] + [f"u_end rollout seed {sd}" for sd in seeds], rows, source="`ends2.h_e2.u_end_roll_seed.<size>.<seed>` (point values of the seed values)")
        for title, base in (("H-E3", ("ends2", "h_e3")), ("H-E3, all final rungs", ("ends2", "h_e3", "variant_all_final_rungs"))):
            rows = [[s, g.t(*base, "per_side", s, "farthest")] + [g.f(*base, "per_side", s, "dg", sd) for sd in seeds] + [g.t(*base, "per_side", s, "both_abs_le_true"), g.t(*base, "per_side", s, "both_abs_ge_false")]
                    for s in ordered(keys_of(g.raw(*base, "per_side")), list(SIDES))]
            out += [f"{title}: used sides {g.t(*base, 'used_sides')}.", ""]
            table(out, ["side", "farthest"] + [f"dg seed {sd}" for sd in seeds] + ["both_abs_le_true", "both_abs_ge_false"], rows, source="`" + ".".join(base) + ".per_side.<side>.<key>`")

    # ---- 10 places
    def sec_places(self):
        g, out = self.g, self.out
        out += ["## 10 Training places and evaluation parts", ""]
        tp = g.raw("training_place")
        runs = ordered(tp.keys(), list(TRAIN_RUNS)) if isinstance(tp, dict) else []
        rows = [[r] + [g.t("training_place", r, k) for k in ("where", "gpu_name", "torch")] + [g.t("training_place", r, "precision", "tf32"), g.t("training_place", r, "precision", "bf16_autocast"), g.t("training_place", r, "source")] for r in runs]
        table(out, ["run", "where", "gpu_name", "torch", "tf32", "bf16_autocast", "source"], rows, source="`training_place.<run>.<key>`")
        parts = g.raw("inputs", "parts")
        names = sorted(parts.keys()) if isinstance(parts, dict) else []
        rows = [[p, g.t("inputs", "parts", p, "gpu_name"), g.t("inputs", "parts", p, "torch"), g.t("inputs", "parts", p, "script"), g.t("inputs", "parts", p, "start_step")] for p in names]
        table(out, ["part", "gpu_name", "torch", "script", "start_step"], rows, source="`inputs.parts.<part>.<key>`")
        vl = g.raw("inputs", "vl4")
        gpus = sorted(vl.keys()) if isinstance(vl, dict) else []
        rows = [[x, g.t("inputs", "vl4", x, "pass"), g.e("inputs", "vl4", x, "largest_abs_diff")] for x in gpus]
        table(out, ["VL4 record of the GPU", "pass", "largest_abs_diff"], rows, source="`inputs.vl4.<gpu>.<key>`")
        rows = [[k, g.t("inputs", "complete_law", k)] for k in ("complete", "parts_expected", "parts_pass", "parts_failed")]
        table(out, ["V-complete record", "value"], rows, source="`inputs.complete_law.<key>`")

    # ---- 11 checks
    def sec_checks(self):
        g, out = self.g, self.out
        out += ["## 11 Checks", "", f"checks_pass {g.t('checks_pass')}.", ""]
        ck = g.raw("checks")
        rows = [[c, g.t("checks", c, "pass"), g.t("checks", c, "detail")] for c in (ck.keys() if isinstance(ck, dict) else [])]
        table(out, ["check", "pass", "detail"], rows, source="`checks.<name>.pass`, `checks.<name>.detail`")


def make_tables(doc):
    """the text of tables_law.md for the dict `doc` of law.json"""
    return Tables(doc).build()


# ------------------------------------------------------------------ the figures ------------------------------------------------------------------
INK, GREY, LIGHT, TEAL, ORANGE = "#222222", "#8a8a8a", "#c8c8c8", "#1f6f78", "#b8672a"
DASHED, DOTTED, DASHDOT = (0, (4, 2)), (0, (1, 1.2)), (0, (6, 2, 1, 2))
DPI = 300
FIG_NAMES = ("fig_law_g_distance.png", "fig_law_pk_farthest.png")
RC = {"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True, "axes.unicode_minus": False, "font.size": 9,
      "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in", "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
      "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.4}
TEXT = {"→": r"$\to$", "–": "$-$", "−": "$-$", "×": r"$\times$"}


def T(s):
    """text for matplotlib: the characters that cmr10 lacks become mathtext"""
    for k, v in TEXT.items():
        s = s.replace(k, v)
    return s


def _band(doc, *path):
    """(value, lo, hi) of a band, each a float or None"""
    x = path and doc
    for p in path:
        x = x.get(p) if isinstance(x, dict) else None
    if not isinstance(x, dict):
        return None
    v, lo, hi = (x.get(k) for k in ("value", "lo", "hi"))
    f = lambda y: float(y) if _fin(y) else None
    return (f(v), f(lo), f(hi)) if f(v) is not None else None


def _dig(doc, *path):
    x = doc
    for p in path:
        x = x.get(p) if isinstance(x, dict) else None
    return x


def _size_order(doc):
    x = _dig(doc, "config", "size_order")
    return list(x) if isinstance(x, list) else []


def _farthest(doc, side):
    """the same rung as Tables.farthest: hypotheses.sides.<side>.farthest, else the rung of the side with the largest rows.all9.ln1.<rung>.d"""
    v = _dig(doc, "hypotheses", "sides", side, "farthest")
    if isinstance(v, str):
        return v
    best = None
    for r in (_dig(doc, "rungs", side) or []):
        d = _dig(doc, "rows", "all9", "ln1", r, "d")
        if _fin(d) and (best is None or float(d) > best[0]):
            best = (float(d), r)
    return best[1] if best else None


def _g_points(doc, arm):
    """the points of the panel of `arm`: dicts with x (d), measure, side, inside, value, lo, hi. Rungs (ln1) first, then the in-range baseline (bn1, all9 only)"""
    pts = []
    order = _size_order(doc)
    for cond in ("ln1", "bn1"):
        rows = _dig(doc, "rows", arm, cond)
        if not isinstance(rows, dict):
            continue
        keys = sorted(rows.keys(), key=lambda k: (order.index(k) if k in order else len(order), k))
        for size in keys:
            row = rows[size]
            d = _dig(row, "d")
            if not _fin(d):
                continue
            for measure in ("g_roll", "g_one"):
                b = _band(row, "arm", measure)
                if b is not None:
                    pts.append({"x": float(d), "measure": measure, "side": _dig(row, "side"), "inside": bool(_dig(row, "inside_range")), "value": b[0], "lo": b[1], "hi": b[2], "size": size})
    return pts


def _axes(fig, n, width, height, left, right, bottom, top):
    """n panels butted together (wspace 0) with shared axes. The margins are in inches"""
    axes = fig.subplots(1, n, sharex=True, sharey=True, gridspec_kw={"wspace": 0.0})
    fig.subplots_adjust(left=left / width, right=1.0 - right / width, bottom=bottom / height, top=1.0 - top / height)
    return [axes] if n == 1 else list(axes)


def _hide_first_xlabel(axes):
    """the x tick label near the left edge of a butted panel would touch the last label of its neighbour: it is hidden when its tick is within 10 % of the axis width from the edge"""
    for ax in axes[1:]:
        lo, hi = ax.get_xlim()
        ticks = [t for t in ax.get_xticks() if lo <= t <= hi]
        if ticks and (ticks[0] - lo) / (hi - lo) < 0.10:
            for lab, t in zip(ax.xaxis.get_majorticklabels(), ax.get_xticks()):
                if t == ticks[0]:
                    lab.set_visible(False)


def _draw_g_distance(doc, Figure):
    from matplotlib.lines import Line2D
    pts = {arm: _g_points(doc, arm) for arm in ARMS}
    xs = [p["x"] for a in pts.values() for p in a]
    top = max(math.ceil((max(xs) + 0.02) * 10) / 10 if xs else 1.0, 0.5)
    ys = [y for a in pts.values() for p in a for y in (p["value"], p["lo"], p["hi"]) if y is not None]
    ylo = min(ys + [0.0])
    yhi = max(ys + [2.0 / 3.0 * top])
    pad = 0.04 * (yhi - ylo)
    W, H = 7.0, 2.7
    fig = Figure(figsize=(W, H), dpi=DPI)
    axes = _axes(fig, len(ARMS), W, H, left=0.55, right=0.62, bottom=0.38, top=0.40)
    step = 0.5 if top > 1.2 else 0.25
    ticks = [round(i * step, 6) for i in range(int(top / step) + 1)]
    dx = 0.012 * top
    right = 1.04 * top
    for ax, arm in zip(axes, ARMS):
        ax.axhline(0.0, color=INK, lw=0.8, zorder=1)
        for u in (1.0 / 3.0, 2.0 / 3.0):
            ax.plot([0.0, right], [0.0, u * right], color=GREY, lw=0.8, ls=DASHED, zorder=1)
        for p in pts[arm]:
            color = TEAL if p["side"] == "large" else INK
            roll = p["measure"] == "g_roll"
            x = p["x"] + (-dx if roll else dx)
            if p["x"] == 0.0:  # the two edge sizes have d = 0: the sides are set apart
                x += 2.0 * dx if p["side"] == "large" else -2.0 * dx
            if p["lo"] is not None and p["hi"] is not None:
                ax.errorbar([x], [p["value"]], yerr=[[max(p["value"] - p["lo"], 0.0)], [max(p["hi"] - p["value"], 0.0)]], fmt="none", ecolor=color, elinewidth=0.7, capsize=1.5, capthick=0.7, zorder=2)
            ax.plot([x], [p["value"]], marker="o" if roll else "s", ms=4.2 if roll else 3.7, mfc="white" if p["inside"] else color, mec=color, mew=0.7, ls="none", color=color, zorder=3)
        ax.text(0.04, 0.965, T(ARM_NAME[arm]), transform=ax.transAxes, ha="left", va="top", fontsize=8)
        ax.set_xlim(-0.08 * top, right)
        ax.set_ylim(ylo - pad, yhi + pad)
        ax.set_xticks(ticks)
    _hide_first_xlabel(axes)
    last = axes[-1]
    for u, name in ((0.0, "Real"), (1.0 / 3.0, r"$u\,{=}\,1/3$"), (2.0 / 3.0, r"$u\,{=}\,2/3$")):
        last.annotate(name, xy=(right, u * right), xytext=(3, 0), textcoords="offset points", ha="left", va="center", fontsize=7, color=INK if u == 0.0 else GREY, annotation_clip=False)
    axes[0].set_ylabel("$g$", labelpad=2)
    fig.supxlabel("$d$", fontsize=9, y=0.0)
    mk = dict(ls="none", color=INK, ms=4.2, mew=0.7)
    handles = [Line2D([], [], marker="o", mfc=INK, **mk), Line2D([], [], marker="s", mfc=INK, **mk), Line2D([], [], marker="o", mfc="white", **mk), Line2D([], [], color=INK, lw=1.4), Line2D([], [], color=TEAL, lw=1.4)]
    names = ["rollout", "one step", "inside the range", "small side", "large side"]
    fig.legend(handles, names, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=5, frameon=False, handlelength=1.6, columnspacing=1.8)
    return fig


def _draw_pk_farthest(doc, Figure):
    from matplotlib.lines import Line2D
    panels = [(s, _farthest(doc, s)) for s in SIDES]
    panels = [(s, r) for s, r in panels if r is not None] or [(None, None)]
    n = len(panels)
    W, H = (7.0 if n > 1 else 4.2), 2.75
    fig = Figure(figsize=(W, H), dpi=DPI)
    axes = _axes(fig, n, W, H, left=0.62, right=0.14, bottom=0.38, top=0.55)
    styles = [("all9", dict(color=TEAL, ls="-", lw=1.2, marker="o", ms=3.0, mfc=TEAL, mew=0.7)), ("mid4L", dict(color=TEAL, ls=DASHED, lw=1.1, marker="o", ms=3.0, mfc="white", mew=0.7)),
              ("ind", dict(color=ORANGE, ls="-", lw=1.2, marker="s", ms=2.8, mfc=ORANGE, mew=0.7)), ("ends2", dict(color=ORANGE, ls=DASHED, lw=1.1, marker="s", ms=2.8, mfc="white", mew=0.7))]
    ks = list(range(1, 13))
    allv = []
    for ax, (side, r) in zip(axes, panels):
        if r is None:
            ax.text(0.5, 0.5, "none", transform=ax.transAxes, ha="center", va="center", fontsize=8)
            continue
        real = _band(doc, "rows", "all9", "ln1", r, "real", "P_roll")
        if real is not None:
            ax.axhline(real[0], color=INK, lw=1.0, zorder=2)
            allv.append(real[0])
        for key, kw in (("enc_dec", dict(color=INK, ls=DOTTED, lw=1.2)), ("copy", dict(color=GREY, ls=DASHDOT, lw=1.2))):
            ser = [_band(doc, "rows", "all9", "ln1", r, key, "P_k", str(k)) for k in ks]
            pairs = [(k, b[0]) for k, b in zip(ks, ser) if b is not None]
            if pairs:
                ax.plot([p[0] for p in pairs], [p[1] for p in pairs], zorder=2, **kw)
                allv += [p[1] for p in pairs]
        for arm, kw in styles:
            ser = [_band(doc, "rows", arm, "ln1", r, "arm", "P_k", str(k)) for k in ks]
            pairs = [(k, b[0]) for k, b in zip(ks, ser) if b is not None]
            if not pairs:
                continue
            band = [(k, b[1], b[2]) for k, b in zip(ks, ser) if b is not None and b[1] is not None and b[2] is not None]
            if len(band) > 1:
                ax.fill_between([p[0] for p in band], [p[1] for p in band], [p[2] for p in band], color=kw["color"], alpha=0.16, lw=0, zorder=1)
                allv += [p[1] for p in band] + [p[2] for p in band]
            ax.plot([p[0] for p in pairs], [p[1] for p in pairs], zorder=3, **kw)
            allv += [p[1] for p in pairs]
        ax.text(0.04, 0.965, T(f"{r} ({side} side)"), transform=ax.transAxes, ha="left", va="top", fontsize=8)
    lo, hi = (min(allv), max(allv)) if allv else (0.0, 1.0)
    span = hi - lo if hi > lo else 1.0
    for ax in axes:  # room above the data for the name of the rung
        ax.set_xlim(0.4, 12.6)
        ax.set_ylim(lo - 0.05 * span, hi + 0.16 * span)
        ax.set_xticks([2, 4, 6, 8, 10, 12])
    _hide_first_xlabel(axes)
    axes[0].set_ylabel("$P(k)$", labelpad=2)
    fig.supxlabel("$k$", fontsize=9, y=0.0)
    blank = Line2D([], [], ls="none", marker="none")
    line = [Line2D([], [], color=INK, lw=1.0), Line2D([], [], color=INK, lw=1.2, ls=DOTTED), Line2D([], [], color=GREY, lw=1.2, ls=DASHDOT)]
    model = [Line2D([], [], **kw) for _, kw in styles]
    # the legend fills its columns first: one column per pair, the lines in the upper row and the models in the lower row
    handles = [line[0], model[0], line[1], model[1], line[2], model[2], blank, model[3]]
    names = ["Real", "all9", T("Enc→Dec"), "mid4L", "copy", "ind only", "", "ends2"]
    fig.legend(handles, names, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False, handlelength=2.2, columnspacing=1.8)
    return fig


def make_figures(doc, fig_dir):
    """write fig_law_g_distance.png and fig_law_pk_farthest.png into fig_dir (each through <name>.tmp and os.replace) and return the base names of the files"""
    assert isinstance(doc, dict), "doc must be the dict of law.json"
    import matplotlib
    from matplotlib.figure import Figure
    os.makedirs(fig_dir, exist_ok=True)
    written = []
    with matplotlib.rc_context(RC):
        for name, draw in zip(FIG_NAMES, (_draw_g_distance, _draw_pk_farthest)):
            fig = draw(doc, Figure)
            tmp = os.path.join(fig_dir, name + ".tmp")
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                with open(tmp, "wb") as f:
                    fig.savefig(f, format="png", dpi=DPI, metadata={"Software": None})
            missing = sorted({str(w.message) for w in caught if "missing from" in str(w.message)})
            if missing:
                os.remove(tmp)
                raise AssertionError(f"{name}: glyphs that cmr10 cannot draw (write them through T): {missing}")
            os.replace(tmp, os.path.join(fig_dir, name))
            written.append(name)
    return written


# ------------------------------------------------------------------ command line ------------------------------------------------------------------
def _write_atomic(path, text):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(path + ".tmp", path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--law_json", required=True, help="law.json written by analyze_law.py (no default on purpose)")
    ap.add_argument("--out_dir", required=True, help="the folder for tables_law.md and figures/ (no default on purpose)")
    ap.add_argument("--no_figures", action="store_true")
    a = ap.parse_args(argv)
    try:
        with open(a.law_json) as f:
            doc = json.load(f)
        assert isinstance(doc, dict)
    except Exception as e:
        print(f"law_report.py: cannot read {a.law_json}: {e!r}", file=sys.stderr)
        return 2
    _write_atomic(os.path.join(a.out_dir, "tables_law.md"), make_tables(doc))
    names = [] if a.no_figures else make_figures(doc, os.path.join(a.out_dir, "figures"))
    print(f"law_report: wrote {os.path.join(a.out_dir, 'tables_law.md')}" + "".join(f" and figures/{n}" for n in names))
    return 0


if __name__ == "__main__":
    sys.exit(main())
