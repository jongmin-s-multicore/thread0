#!/usr/bin/env python3
"""Independent re-computation of the values of the size conservation law test.
Requests CC5 and CC8 of results/lab/design/20261119_size_conservation_law/design.md (sections 5-9, 11 and 14.3-14.8).
Criteria of the Engineer: results/lab/shared/engineer/20261119_size_conservation_law.md (rows "독립 다시 계산 script" and "CC5 분석 selftest", S3 and ends2).
Specification: results/lab/size_law/ANALYSIS_SPEC.md v2.7 (v2.1 with the choices C7 and C17 of the Designer, the variant of choice C16 and the clarifications of v2.3, the clarifications of v2.4: 1.2, 3.1, 8, 11.2, 15 and the choices C22 to C25,
C26 to C28 that write down what both programs do in corner cases, and v2.6: 1.1, 1.3, 8, 10.1, 11.4, 12, 14.4, 15 and the choices C29 to C33, and v2.7: 0, 1.1, 1.3, 8, 14.5, 15 and the choices C34 and C35), section 15.
Standard library and numpy only. It does not import analyze_law.py, law_report.py, ms_lib, law_plan, select_rungs, law_synth or any analyze_* module (independence_checks() reads this file's own imports and fails when one of them is there).
It was written from the specification and the design only. analyze_law.py and law_report.py were not opened.

What it does. From the evaluation parts (npz, <eval_dir>/part_<arm>_s<sd>_<cond>.npz) it recomputes with its own code
  the rung lists (spec 1.2) and the Real pixel sums R and R4 (2.1), the bootstrap weights (2.2) and the floating rules (2.3),
  for every arm, condition, rung and label the measures P_roll, PE_roll, P_1, PE_1, E1, g, u, P(k), g(k), drift slope and the condition-difference helpers (3), the Real, Enc->Dec and copy rows (3.4),
  the seed and arm values (4), the classes (6), V-neg and V-trained (7), the condition differences and delta0 (8), the conditions H-law, H-range, H-motion (9),
  the variant of choice C16 (u of the n3 rows with the d of the n1 rows: rows.all9.ln3.<size>.variant_d_n1, rows.all9.bn3.<size>.variant_d_n1, classes_variant_d_n1 and hypotheses.h_law.variant_d_n1, spec 6, 9, 11.2, 11.3 and 11.4),
  the decoded frame 0 difference of the pairs (conditions.delta0.<size>.decoded_frame0_difference, spec 11.4, choice C32, from pairs_frame0.json),
  the two-end model block (10: u_end, classes, delta E1, delta g, VE3, H-E1, H-E2, H-E3).
It then builds the same nested structure of leaves as values/law.json (spec 11) and compares every number, boolean and string in the scope with the stored json, leaf by leaf (|difference| <= 1e-9).
Scope: reference, rows, classes, classes_variant_d_n1, vneg, vtrained, conditions, hypotheses, ends2, rungs.final, rungs.n3, rungs.small, rungs.large (the list of spec 15 names classes_variant_d_n1 since v2.4).
The config is compared with this script's own constants item by item (config_checks).
Not compared: made_by, script, script_sha256, spec_sha256, inputs, rungs.source, rungs.plan, rungs.stage0_selection*, rungs.candidates, training_place, checks, checks_pass. The plan of the rungs (--rungs, --n3_rungs, LAW_RUNGS, s1.json, rungs.json),
the Stage 0 rule applied to stage0.json and the check rungs_equal_plan_and_part_sizes of spec 13 are made again from the parts and the json files and written to the output as rungs_check (information, it does not change pass).
Leaf rule: a list of scalars is one leaf (order and length compared), a list that holds a dict or a list is spread by index, the keys of a dict are compared as a set, null only equals null, a boolean only a boolean, numbers within 1e-9 (an integer and a float mix),
strings exactly. Leaves that are only on one side are counted.
No verdict sentence is written, only arithmetic and the marks true, false and undetermined.
Parts that are read (spec 1.1, 15). Only the 23 names of the table of 1.1 are read: all9 s1 s2 x (ln1 ln3 ln1s4 bn1 bn1s4 bn3) = 12, mid4L s0-s3 ln1 = 4, ind s0-s2 ln1 = 3, ends2 s1 s2 x (ln1 nine) = 4 (PLAN_PARTS). Every other file, also one named part_*.npz
(part_all9_s0_ln1.npz, part_all9_s2_nine.npz, part_ind_s0_ln3.npz, part_all9_s01_ln1.npz, ...), is not opened (v2.5 read every name that matched the pattern). A part of the plan that cannot be read (not an npz, a member that cannot be read,
a meta that is not a json object, no models), a size with 0 episodes, arrays of one size that do not have the same number of episodes or are not (episodes, 13 steps) end the run with exit code 2 and one line on stderr, nothing is written (spec 15, the analysis counts such a part as a missing part, C30).
Every exit code 2 of this program is one line without a traceback: an input error ("input error: ..."), an unexpected error ("error: <type>: ..."), a wrong command line. LAW_RECOMPUTE_TRACEBACK=1 prints the traceback of an unexpected error as well.
Readings where the specification is silent, as implemented here.
  reference.part and conditions.delta0.recon_parts hold the base name of the file.
  The sizes of a part are its meta sizes (the array keys when the meta has no list), a part has data for a size when it is listed and its arrays are there. Without any ln1 part rungs.final is the list of the plan (spec 1.2), and without a plan the run is an input error (exit code 2). rungs.n3 is [] without an ln3 part, the n3 of the plan is not used, also when there is no ln1 part either (v2.4).
  The variant d of an ln3 row is the d of the ln1 row of the same size, that of a bn3 row the d of the bn1 row (C25): the d that row made with its own end. It is null when that row does not exist (an n3 size that rungs.final does not have, also when the n1 reference table has the size)
  and when that d is not finite, and 0 when that d is 0. The variant u bands are null then.
  The g draws are those of the n3 row (its own sign), only d changes. The u of a seed and of the arm is the mean g divided by that d. h_law.variant_d_n1 has the four keys mark, per_side, true_condition and false_condition (no used_sides).
  ends2.delta_g eval_gpu lists the GPU name of the ln1 part of each seed of the arm in seed order (null for a missing part), vl4_largest_abs_diff has the keys RTX 3090 Ti and RTX 3090. h_e2.u_end_roll_seed has the five middle sizes.
  conditions.n3_minus_n1 and conditions.delta0 have one cell for every size of rungs.n3 and then every baseline size. An n3 size without an n1 row (rungs.final does not have it) keeps its key in n3_minus_n1 with null bands for the seeds and the arm (spec 8, v2.4).
  Its delta0 cell has null bands, no valid pair, null flags and recon_parts.n1 null (C28).
  C29: when the n1 part and the n3 part of one size do not have the same number of episodes (the two px/recon arrays differ in length) the delta0 cell is the same null cell (null bands, abs_mean_delta0 and both flags null, n_valid_pairs 0) and recon_parts names both parts. n3_minus_n1 and start4_minus_start0 are made from the values of section 3 as always,
  so n3_minus_n1_arm of that cell is the arm value of n3_minus_n1 of that size (the cell of C28 has no n3_minus_n1 value, so there it is null). The two weights of one size are those of its own number of episodes.
  C32: conditions.delta0.<size>.decoded_frame0_difference is made for every size of conditions.delta0 (also for a null cell, it does not depend on the parts) from <values_dir>/pairs_frame0.json (--frame0_json): {n_pairs = len(max_abs_diff), max_of_max, mean_of_max, mean_of_mean, max_of_mean}, null when the file or the size is not there, the two lists differ in length or are empty,
  or a value is not finite or numpy cannot read it as a number (a numeric string such as "3" and a bool are read as numbers, as in the analysis, C34). Sizes of the file that are not in conditions.delta0 are not used.
  A file that cannot be read as json, or whose json is not an object, is an input error (exit code 2, spec 0).
  With a missing part the keys stay and the cells are bands with all draws null. Rows exist for every planned condition and size, labels exist for every label of the configured epochs, labels outside them are ignored.
  An in-range size whose side cannot be decided because an R is missing has null side, edge, sgn, d. The farthest and nearest rung are null when a d is not finite. A used rung has a null d only when the R of the end of its side is not usable, so all used rungs of that side have one. H-range then has null far, near, g and diff with false flags, H-law has no class for that side and H-E3 a null farthest rung (the run does not stop). The size a080 of the nine part has e and d_end null.
  The end of a080 follows "L <= 0 is a026, else a248" literally (C31): when the point value of L is not finite the comparison is false, the end is a248 (end_roll, end_one) and the g_end and u_end values are null.
  The R of an end size counts as there when the kind has the size, also when it is not finite (then d is null, R_edge is null, R_edge_kind is that kind and there is no fall back to the kind old, spec 3.1 of v2.4). R_s and R4_s are the R and R4 of the reference also when the side cannot be decided.
Input: the parts, law.json, longer.json (V-trained, delta E1), the VL4 records vl4.json and vl4_gpu1.json (delta g), stage0.json, rungs.json and s1.json when they are there (the plan check), pairs_frame0.json when it is there. Nothing is changed or deleted.
Output: <values_dir>/law_recompute.json {pass, counts, largest_abs_diff, mismatches, missing_in_json, missing_in_recompute, config_checks, independence, inputs, made_utc, script_sha256, by_group, headline, rungs_check}.
Exit code 0 when pass, 1 when a leaf differs or is only on one side, 2 for an input error. The json is written to a .tmp file and moved into place.
usage: python recompute_law_independent.py [--law_json <values_dir>/law.json] [--eval_dir runs/lab/size_law/eval] [--values_dir results/lab/size_law/values] [--longer_json results/lab/cloth_mid4_longer/values/longer.json]
         [--vl4_dir results/lab/cloth_mid4_longer/values] [--train_dir runs/lab/size_law/train] [--frame0_json <values_dir>/pairs_frame0.json] [--rungs a020,.. --n3_rungs a020,..] [--out <values_dir>/law_recompute.json] [--selftest]
The selftest (a) checks the imports, (b) makes fake parts with its own generator, runs analyze_law.py on them and finds a changed number, a changed string, a removed key and a key added in scope (also in vtrained, vneg, rungs.n3, rungs.small, rungs.large, conditions), tolerates 1e-10,
and does the same for the leaves of the variant (changed, removed and added variant leaves, a law.json without the variant keys, also on a stand-in law.json made from this script's own output, which tests the comparison only),
(c) derives the hand inputs of spec 14.3 (items 1, 2, 3, 9, 10) by formula and compares them with this script's values, with n3 Real different from n1 Real for the variant, without any ln1 part, for the meta sizes and for the plan lists,
and (checks named c24 and b24) the corner cases of spec v2.4 on fake parts: an n3 size without an n1 row (null block, variant d of C25), NaN in px/real of ind or of an end in the kind n1 (R_s, R4_s, R_edge_kind), no ln3 part with and without ln1 parts,
the key list of conditions.n3_minus_n1 and conditions.delta0 (rungs.n3 plus the baseline sizes) in every scenario, and the same scenarios run through analyze_law.py (b24). The function v24_checks takes the module to test as an argument, so the c24 checks can be tried on an older copy of this file.
(d) the items B1 to B5 of spec 14.4 (checks named d26: classify_roll corners, rungs at the area 0.26 and 2.48, V-neg from the point value, a label that longer.json lacks, the scope of the comparison, the tolerance edges 1e-9 and 5e-9, an empty-list leaf,
main() on a changed law.json (exit codes 0, 1, 2, pass, missing_in_json, a missing config key) and the delta0 flags at equality through recompute()) and the checks of the clarifications of v2.6 (checks named c26 and b26: the 23 part names, C29, C30 with exit code 2 and one line,
C31, C32, the one-line exit code 2 for every kind of damage; b26 runs analyze_law.py on the same fake parts and compares). The function v26_checks takes the module and the path of the program to test as arguments, so these checks can be tried on an older copy of this file.
(e) the checks of fix round 3 (v2.7: c27, d27, b27): the members of a start-4 part that are not read are not looked at, a pairs_frame0.json that is not a json object is exit code 2, no part of the plan with a plan at hand is exit code 2, a part of the plan that is a dangling link is exit code 2,
and the delta0 flags with a negative n3 minus n1 and a negative delta0.
Environment: CPU only, TMPDIR (default runs/lab/size_law/tmp) holds the fake parts. The selftest creates no file outside that folder.
"""
import argparse
import ast
import glob
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import traceback

import numpy as np

ROOT = os.environ["DINO_WORK"]
HERE = os.path.dirname(os.path.abspath(__file__))
D_EVAL = f"{ROOT}/runs/lab/size_law/eval"
D_VALUES = f"{ROOT}/results/lab/size_law/values"
D_LONGER = f"{ROOT}/results/lab/cloth_mid4_longer/values/longer.json"
D_VL4 = f"{ROOT}/results/lab/cloth_mid4_longer/values"
D_TRAIN = f"{ROOT}/runs/lab/size_law/train"
TOL = 1e-9

SIZE_ORDER = ["a010", "a012", "a015", "a020", "a026", "a040", "a060", "a080", "ind", "a125", "a160", "a200", "a248", "a300", "a350", "a420", "a500"]
BASELINE = ["a026", "ind", "a248"]
NINE = ["a026", "a040", "a060", "a080", "ind", "a125", "a160", "a200", "a248"]
S_IN = ["a040", "a060", "a080", "ind", "a125", "a160", "a200"]
MIDDLE5 = ["a060", "a080", "ind", "a125", "a160"]
ARM_EDGES = {"all9": ("a026", "a248"), "mid4L": ("a060", "a160"), "ind": ("ind", "ind"), "ends2": ("a026", "a248")}
E2630 = [26, 27, 28, 29, 30]
ARM_CONDS = {"all9": ["ln1", "ln3", "ln1s4", "bn1", "bn1s4", "bn3"], "mid4L": ["ln1"], "ind": ["ln1"], "ends2": ["ln1"]}
EPOCHS = {"all9": {c: E2630 for c in ("ln1", "ln3", "ln1s4", "bn1", "bn1s4", "bn3")}, "mid4L": {"ln1": E2630}, "ind": {"ln1": [10, 15]}, "ends2": {"ln1": E2630, "nine": E2630}}
EPOCHS_DESCRIBED = {"ends2": {"nine": [15]}}
SEEDS = {"all9": [1, 2], "mid4L": [0, 1, 2, 3], "ind": [0, 1, 2], "ends2": [1, 2]}
COND_KIND = {"ln1": "n1", "ln3": "n3", "ln1s4": "n1", "bn1": "n1", "bn1s4": "n1", "bn3": "n3", "nine": "old"}
COND_START = {"ln1": 0, "ln3": 0, "ln1s4": 4, "bn1": 0, "bn1s4": 4, "bn3": 0, "nine": 0}
START0_OF = {"ln1": "ln1", "ln3": "ln3", "ln1s4": "ln1", "bn1": "bn1", "bn1s4": "bn1", "bn3": "bn3", "nine": "nine"}
BOOT_SEED, DRAWS = 0, 2000
THIRD, TWO_THIRDS = 1.0 / 3.0, 2.0 / 3.0
G_GAP_TRUE, E1_TRUE, E1_FALSE, VNEG_MIN, DELTA0_SHARE, HE_DG_TRUE, HE_DG_FALSE = 0.10, 0.80, 1.0, 1.0 / 3.0, 0.10, 0.10, 0.20
STEPS = {"roll": [1, 12], "one": [2, 12], "e1": [1, 12], "s4": [5, 12], "first8": [1, 8], "same_steps": [5, 12]}
K_ROLL, K_ONE, K_S4 = list(range(1, 13)), list(range(2, 13)), list(range(5, 13))
K_FIRST8 = list(range(1, 9))
PART_RE = re.compile(r"^part_(all9|mid4L|ind|ends2)_s(\d+)_(ln1|ln3|ln1s4|bn1|bn1s4|bn3|nine)\.npz$")
LABEL_RE = re.compile(r"^(all9|mid4L|ind|ends2)_s(\d+)_e(\d+)$")
# spec 1.1 and 15: the parts that are read are the 23 names of the table of 1.1 (all9 12, mid4L 4, ind 3, ends2 4), no other file of the folder is opened, also not a name that matches PART_RE
PLAN_PARTS = sorted(f"part_{arm}_s{sd}_{cond}.npz" for arm in ARM_CONDS for sd in SEEDS[arm] for cond in ARM_CONDS[arm] + (["nine"] if arm == "ends2" else []))
GPU_VL4_FILES = {"RTX 3090 Ti": "vl4.json", "RTX 3090": "vl4_gpu1.json"}


class InputError(Exception):
    """a file is missing or unreadable, or an array the recompute needs is not there (exit code 2)"""


# ------------------------------------------------------------------ small helpers ------------------------------------------------------------------
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def now_utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def area(size):
    """aNNN -> NNN / 100, ind -> 1.00 (spec 2.1)"""
    if size == "ind":
        return 1.0
    if not (isinstance(size, str) and re.fullmatch(r"a\d{3}", size)):
        raise InputError(f"not a size name: {size!r}")
    return int(size[1:]) / 100.0


def norm(x):
    """json-safe copy: numpy scalars to python, NaN and infinities to None, -0.0 to 0.0, keys to strings (spec 2.3 e)"""
    if x is None or isinstance(x, (bool, str)):
        return x
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        f = float(x)
        return (f + 0.0) if math.isfinite(f) else None
    if isinstance(x, dict):
        return {str(k): norm(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [norm(v) for v in x]
    if isinstance(x, np.ndarray):
        return norm(x.tolist())
    raise TypeError(f"cannot record {type(x).__name__}")


def is_num(x):
    return isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, (bool, np.bool_))


def fin(x):
    return x is not None and is_num(x) and math.isfinite(float(x))


def fnum(x):
    """a python float, NaN for None"""
    return math.nan if x is None else float(x)


def one_line(text, limit=400):
    """a text on one line (every message of an exit code 2 is one line, spec 15)"""
    return " ".join(str(text).split())[:limit]


# ------------------------------------------------------------------ the floating rules of spec 2.3 ------------------------------------------------------------------
def ln(x):
    """(a) ln of a value that is not finite or not positive is NaN"""
    x = np.asarray(x, dtype=float)
    ok = np.isfinite(x) & (x > 0.0)
    with np.errstate(all="ignore"):
        r = np.log(np.where(ok, x, 1.0))
    return np.where(ok, r, np.nan)


def div(a, b):
    """(b) a / b is NaN when b is 0 or a or b is not finite"""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b) & (b != 0.0)
    with np.errstate(all="ignore"):
        q = a / np.where(ok, b, 1.0)
    return np.where(ok, q, np.nan)


def wdot(W, v):
    """(c) W @ v: when v has a value that is not finite every draw (row 0 too) is NaN"""
    v = np.asarray(v, dtype=float)
    if not np.all(np.isfinite(v)):
        return np.full(W.shape[0], np.nan)
    return W @ v


def sw(W, x, ks):
    """Sw(x, ks) = sum over k in ks of W @ x[:, k] (a vector of 2001 values)"""
    acc = wdot(W, x[:, ks[0]])
    for k in ks[1:]:
        acc = acc + wdot(W, x[:, k])
    return acc


def nanmean_rows(x):
    """mean of the finite values of every row, NaN for a row without one (the nanmean of the e1 episode ratio, spec 3.2)"""
    m = np.isnan(x)
    cnt = (~m).sum(axis=1)
    tot = np.where(m, 0.0, x).sum(axis=1)
    return div(tot, cnt.astype(float))


def mean_draws(vs):
    """(d) the mean of draw vectors, draw by draw (NaN spreads, no nanmean)"""
    return np.mean(np.stack(list(vs)), axis=0)


_W = {}


def weights(size, n):
    """spec 2.2: rng = default_rng([0, index of the size in SIZE_ORDER, 2000]), W = ones((2001, n)), W[1:] = multinomial counts"""
    if size not in SIZE_ORDER:
        raise InputError(f"the size {size!r} is not one of the 17 sizes of the specification")
    if n < 1:
        raise InputError(f"the size {size} has no episode")
    if (size, n) not in _W:
        rng = np.random.default_rng([BOOT_SEED, SIZE_ORDER.index(size), DRAWS])
        W = np.ones((DRAWS + 1, n))
        W[1:] = rng.multinomial(n, np.full(n, 1.0 / n), size=DRAWS)
        _W[(size, n)] = W
    return _W[(size, n)]


def band(v):
    """value = v[0], 2.5 and 97.5 percentiles of the finite draws v[1:], NaN without a draw, the number of draws that are not finite"""
    v = np.asarray(v, dtype=float)
    assert v.shape == (DRAWS + 1,), f"a draw vector has {v.shape} values"
    d = v[1:][np.isfinite(v[1:])]
    lo, hi = (np.percentile(d, [2.5, 97.5]) if len(d) else (math.nan, math.nan))
    return {"value": float(v[0]), "lo": float(lo), "hi": float(hi), "nan_draws": int(DRAWS - len(d))}


def const_band(c):
    return {"value": float(c), "lo": float(c), "hi": float(c), "nan_draws": 0}


def nan_vec():
    return np.full(DRAWS + 1, np.nan)


NULL_BAND = {"value": None, "lo": None, "hi": None, "nan_draws": DRAWS}


# ------------------------------------------------------------------ reading the parts ------------------------------------------------------------------
class Part:
    """one evaluation part: meta (json text), arrays <size>/<key> of (episodes, 13 model steps), all read as float64"""

    def __init__(self, path):
        if not os.path.exists(path):
            raise InputError(f"part not found: {path}")
        self.path = os.path.abspath(path)
        self.base = os.path.basename(path)
        m = PART_RE.match(self.base)
        if not m or self.base not in PLAN_PARTS:
            raise InputError(f"not a part name of spec 1.1: {self.base}")
        self.arm, self.seed, self.cond = m.group(1), int(m.group(2)), m.group(3)
        self.name = self.base[len("part_"):-len(".npz")]
        try:
            self.z = np.load(self.path)
            self.files = list(self.z.files)
            self.meta = json.loads(str(self.z["meta"]))
        except Exception as e:
            raise InputError(f"part {path} cannot be read: {one_line(e)}")
        if not isinstance(self.meta, dict):
            raise InputError(f"{self.base}: the meta is not a json object")
        models = self.meta.get("models")
        if not isinstance(models, dict) or not models:
            raise InputError(f"{self.base}: no models in the meta")
        for lab in models:
            mm = LABEL_RE.match(lab)
            if not mm or mm.group(1) != self.arm or int(mm.group(2)) != self.seed:
                raise InputError(f"{self.base}: the label {lab} does not belong to this part")
        self.labels = sorted(models, key=lambda l: (int(LABEL_RE.match(l).group(2)), int(LABEL_RE.match(l).group(3))))
        on_file = [f[:-3] for f in self.files if f.endswith("/kf")]
        listed = self.meta.get("sizes")
        # spec 1.2: the sizes of a part are the meta sizes (the order of the evaluation), the array keys only when the meta has no list of sizes
        self.sizes = list(listed) if isinstance(listed, list) and all(isinstance(x, str) for x in listed) and len(set(listed)) == len(listed) else on_file
        self._have = set(self.sizes) & set(on_file)
        self.gpu = self.meta.get("gpu_name")
        self.sha256 = sha256_file(self.path)
        self._c = {}
        self._check_arrays()

    def _check_arrays(self):
        """spec 15: a size with 0 episodes and arrays of one size that do not have the same number of episodes make the part unreadable (exit code 2; the analysis counts such a part as a missing part, C30).
        Only the arrays this program reads are looked at. A start-0 part (and a nine part) is read for px/real, px/recon, z1/copy and the three arrays of each label of the epochs it uses (px, ahead1, z1), a start-4 part (ln1s4, bn1s4, spec 3.3)
        for px/real, px/recon and px/<label> only. A member that is not read is not looked at (so damage in an unread member of a start-4 part changes nothing, as in the analysis, v2.7)."""
        epochs = NINE_LABEL_EPOCHS if self.cond == "nine" else EPOCHS[self.arm][self.cond]
        labs = [l for l in self.labels if int(LABEL_RE.match(l).group(3)) in epochs]
        start4 = COND_START[self.cond] == 4
        keys_read = ["px/real", "px/recon"] + ([] if start4 else ["z1/copy"]) + [f"{pre}/{l}" for l in labs for pre in (("px",) if start4 else ("px", "ahead1", "z1"))]
        for size in self.sizes:
            if size not in self._have:
                continue
            first, n0 = None, None
            for key in keys_read:
                if not self.has(size, key):
                    continue
                a = self.arr(size, key)
                if a.shape[0] == 0:
                    raise InputError(f"{self.base}: the size {size} has 0 episodes ({size}/{key} has no row)")
                if n0 is None:
                    first, n0 = key, a.shape[0]
                elif a.shape[0] != n0:
                    raise InputError(f"{self.base}: the arrays of the size {size} do not fit together: {size}/{first} has {n0} episodes, {size}/{key} has {a.shape[0]}")

    def has(self, size, key):
        return f"{size}/{key}" in self.files

    def has_size(self, size):
        """the part has data for the size: the size is one of its sizes and its arrays are there"""
        return size in self._have

    def arr(self, size, key):
        k = (size, key)
        if k not in self._c:
            name = f"{size}/{key}"
            if name not in self.files:
                raise InputError(f"{self.base}: the array {name} is not there")
            try:
                a = np.asarray(self.z[name]).astype(np.float64)
            except Exception as e:
                raise InputError(f"{self.base}: the array {name} cannot be read: {one_line(e)}")
            if a.ndim != 2 or a.shape[1] != 13:
                raise InputError(f"{self.base}: the array {name} is not (episodes, 13 steps): {a.shape}")
            self._c[k] = a
        return self._c[k]

    def n(self, size):
        return int(self.arr(size, "px/real").shape[0])


def read_parts(eval_dir):
    """the parts of the plan (the 23 names of spec 1.1) that are in eval_dir, in file name order. Every other file of the folder is ignored and not opened (spec 15, v2.6)"""
    if not os.path.isdir(eval_dir):
        raise InputError(f"eval_dir not found: {eval_dir}")
    paths = [os.path.join(eval_dir, nm) for nm in PLAN_PARTS if os.path.lexists(os.path.join(eval_dir, nm))]
    if not paths:
        raise InputError(f"no part of the plan (spec 1.1) in {eval_dir}")
    return [Part(p) for p in paths]


def rung_lists(parts, plan=None):
    """spec 1.2: final = the sizes of the first ln1 part (file name order) in its own order, or the list of the plan when there is no ln1 part (parts_present is false then),
    n3 = those of the first ln3 part ([] without one), small < 0.26, large > 2.48"""
    ln1 = [p for p in parts if p.cond == "ln1"]
    if ln1:
        final = list(ln1[0].sizes)
    elif plan is not None:
        final = list(plan["rungs"])
    else:
        raise InputError("no ln1 part and no plan of the rungs (--rungs, LAW_RUNGS, s1.json, rungs.json): the rungs cannot be read")
    ln3 = [p for p in parts if p.cond == "ln3"]
    n3 = list(ln3[0].sizes) if ln3 else []
    return {"final": final, "n3": n3, "small": [r for r in final if area(r) < 0.26], "large": [r for r in final if area(r) > 2.48]}


def reference_tables(parts):
    """spec 2.1: R(size, kind) = (1 / n) sum over k = 1..12 and episodes of px/real, R4 the same for k = 5..12; from the first part (file name order) that has the (size, kind)"""
    tab = {"n1": {}, "n3": {}, "old": {}}
    for p in parts:
        kind = COND_KIND[p.cond]
        for s in p.sizes:
            if not p.has_size(s) or s in tab[kind]:
                continue
            real = p.arr(s, "px/real")
            n = real.shape[0]
            tab[kind][s] = {"n": int(n), "area": area(s), "R": float(real[:, 1:13].sum()) / n, "R4": float(real[:, 5:13].sum()) / n, "part": p.base}
    return tab


# ------------------------------------------------------------------ side, sign, distance (spec 3.1) ------------------------------------------------------------------
def distance(Rtab, kind, size, edge, which):
    """|ln(R_kind(size) / R_kind(edge))|, the edge from the kind old when the kind does not have it (choice C1). -> d, R_s, R_edge, kind of the edge (None when there is none)"""
    Rs = Rtab[kind][size][which] if size in Rtab[kind] else math.nan
    if edge is None:
        return math.nan, Rs, math.nan, None
    if edge in Rtab[kind]:
        Re, ek = Rtab[kind][edge][which], kind
    elif edge in Rtab["old"]:
        Re, ek = Rtab["old"][edge][which], "old"
    else:
        Re, ek = math.nan, None
    d = float(np.abs(ln(div(Rs, Re))))
    return d, Rs, Re, ek


def geometry(arm, cond0, size, Rtab):
    """side, edge, sgn, inside of the start-0 condition cond0 (spec 3.1)"""
    lo, hi = ARM_EDGES[arm]
    a = area(size)
    if a < area(lo):
        return "small", lo, 1, False
    if a > area(hi):
        return "large", hi, -1, False
    kind = COND_KIND[cond0]
    d_lo = distance(Rtab, kind, size, lo, "R")[0]
    d_hi = distance(Rtab, kind, size, hi, "R")[0]
    if not (math.isfinite(d_lo) and math.isfinite(d_hi)):
        return None, None, None, True
    if d_lo <= d_hi:
        return "small", lo, 1, True
    return "large", hi, -1, True


# ------------------------------------------------------------------ the measures of one label (spec 3.2, 3.3) ------------------------------------------------------------------
def lsq_slope(gk, ks):
    """least squares slope of g(k) over k, draw by draw: sum (k - kbar)(g_k - gbar) / sum (k - kbar)^2"""
    kbar = sum(ks) / len(ks)
    gbar = sum(gk[k] for k in ks) / len(ks)
    num = sum((k - kbar) * (gk[k] - gbar) for k in ks)
    den = sum((k - kbar) ** 2 for k in ks)
    return num / den


def g_of(P, PE, sgn):
    """sgn * ln(P / PE)"""
    return sgn * ln(div(P, PE))


def measures0(part, size, label, sgn, d):
    """the draw vectors of the start-0 measures of one label (spec 3.2)"""
    W = weights(size, part.n(size))
    real, recon, cp = part.arr(size, "px/real"), part.arr(size, "px/recon"), part.arr(size, "z1/copy")
    roll, one, z1 = part.arr(size, f"px/{label}"), part.arr(size, f"ahead1/{label}"), part.arr(size, f"z1/{label}")
    srl = sw(W, real, K_ROLL)
    P_roll, PE_roll = div(sw(W, roll, K_ROLL), srl), div(sw(W, recon, K_ROLL), srl)
    sro = sw(W, real, K_ONE)
    P_1, PE_1 = div(sw(W, one, K_ONE), sro), div(sw(W, recon, K_ONE), sro)
    e1ep = div(nanmean_rows(z1[:, 1:13]), nanmean_rows(cp[:, 1:13]))
    E1 = div(wdot(W, e1ep), W.sum(axis=1))
    g_roll, g_one = g_of(P_roll, PE_roll, sgn), g_of(P_1, PE_1, sgn)
    P_k, g_k = {}, {}
    for k in K_ROLL:
        rk = sw(W, real, [k])
        P_k[k] = div(sw(W, roll, [k]), rk)
        g_k[k] = g_of(P_k[k], div(sw(W, recon, [k]), rk), sgn)

    def g_steps(ks):
        r = sw(W, real, ks)
        return g_of(div(sw(W, roll, ks), r), div(sw(W, recon, ks), r), sgn)
    return {"P_roll": P_roll, "PE_roll": PE_roll, "P_1": P_1, "PE_1": PE_1, "E1": E1, "g_roll": g_roll, "g_one": g_one, "u_roll": div(g_roll, d), "u_one": div(g_one, d),
            "drift_slope": lsq_slope(g_k, K_ROLL), "g_roll_first8": g_steps(K_FIRST8), "g_roll_5to12": g_steps(K_S4), "P_k": P_k, "g_k": g_k}


def measures4(part, size, label, sgn, d4):
    """the draw vectors of the start-4 measures of one label (spec 3.3): steps 5..12 only"""
    W = weights(size, part.n(size))
    real, recon, roll = part.arr(size, "px/real"), part.arr(size, "px/recon"), part.arr(size, f"px/{label}")
    r = sw(W, real, K_S4)
    P_roll, PE_roll = div(sw(W, roll, K_S4), r), div(sw(W, recon, K_S4), r)
    g_roll = g_of(P_roll, PE_roll, sgn)
    P_k, g_k = {}, {}
    for k in K_S4:
        rk = sw(W, real, [k])
        P_k[k] = div(sw(W, roll, [k]), rk)
        g_k[k] = g_of(P_k[k], div(sw(W, recon, [k]), rk), sgn)
    return {"P_roll": P_roll, "PE_roll": PE_roll, "g_roll": g_roll, "u_roll": div(g_roll, d4), "drift_slope": lsq_slope(g_k, K_S4), "P_k": P_k, "g_k": g_k}


def null_M(start):
    ks = K_ROLL if start == 0 else K_S4
    names = ["P_roll", "PE_roll", "P_1", "PE_1", "E1", "g_roll", "g_one", "u_roll", "u_one", "drift_slope", "g_roll_first8", "g_roll_5to12"] if start == 0 else ["P_roll", "PE_roll", "g_roll", "u_roll", "drift_slope"]
    M = {n: nan_vec() for n in names}
    M["P_k"], M["g_k"] = {k: nan_vec() for k in ks}, {k: nan_vec() for k in ks}
    return M


def avg_M(Ms):
    """draw by draw mean of measure sets (spec 4)"""
    out = {}
    for key, v in Ms[0].items():
        if isinstance(v, dict):
            out[key] = {k: mean_draws(m[key][k] for m in Ms) for k in v}
        else:
            out[key] = mean_draws(m[key] for m in Ms)
    return out


def band_M(M):
    return {key: ({str(k): band(x) for k, x in v.items()} if isinstance(v, dict) else band(v)) for key, v in M.items()}


# ------------------------------------------------------------------ one row (spec 3, 4, 11.2) ------------------------------------------------------------------
def sizes_of_cond(cond, rungs):
    return list(rungs["final"]) if cond in ("ln1", "ln1s4") else list(rungs["n3"]) if cond == "ln3" else list(BASELINE)


def build_row(parts, arm, cond, size, rungs, Rtab, infos=None):
    """-> (row json, info). info keeps the small set of numbers that later steps need: label u point values, seed g draws and points.
    infos holds the info of the rows built so far (the n1 row of an n3 row is built before it), it gives the d of the variant of choice C16"""
    start = COND_START[cond]
    kind = COND_KIND[cond]
    mine = [p for p in parts if p.arm == arm and p.cond == cond]
    side, edge, sgn, inside = geometry(arm, START0_OF[cond], size, Rtab)
    sgn_val = math.nan if sgn is None else sgn
    which = "R" if start == 0 else "R4"
    d, Rs, Re, ek = distance(Rtab, kind, size, edge, which)
    row = {"area": area(size), "side": side, "edge": edge, "inside_range": inside, "sgn": sgn}
    if start == 0:
        row.update({"d": d, "R_s": Rs, "R_edge": Re, "R_edge_kind": ek})
    else:
        row.update({"d4": d, "R4_s": Rs, "R4_edge": Re, "R4_edge_kind": ek})
    # Real, Enc->Dec, copy rows from the first part of the arm that has the condition and the size
    ref = next((p for p in mine if p.has_size(size)), None)
    ks = K_ROLL if start == 0 else K_S4
    if ref is not None:
        W = weights(size, ref.n(size))
        real, recon = ref.arr(size, "px/real"), ref.arr(size, "px/recon")
        if start == 0:
            sr, so = sw(W, real, K_ROLL), sw(W, real, K_ONE)
            row["real"] = {"P_roll": const_band(1), "P_1": const_band(1), "E1": const_band(0), "g": const_band(0), "u": const_band(0)}
            row["enc_dec"] = {"P_roll": band(div(sw(W, recon, K_ROLL), sr)), "P_1": band(div(sw(W, recon, K_ONE), so)), "P_k": {str(k): band(div(sw(W, recon, [k]), sw(W, real, [k]))) for k in ks}}
            row["copy"] = {"P_k": {str(k): band(div(sw(W, real, [0]), sw(W, real, [k]))) for k in ks}, "E1": const_band(1)}
        else:
            sr = sw(W, real, K_S4)
            row["real"] = {"P_roll": const_band(1), "g": const_band(0), "u": const_band(0)}
            row["enc_dec"] = {"P_roll": band(div(sw(W, recon, K_S4), sr)), "P_k": {str(k): band(div(sw(W, recon, [k]), sw(W, real, [k]))) for k in ks}}
            row["copy"] = {"P_k": {str(k): band(div(sw(W, real, [4]), sw(W, real, [k]))) for k in ks}}
            row["copy_from0"] = {"P_k": {str(k): band(div(sw(W, real, [0]), sw(W, real, [k]))) for k in ks}}
    else:
        nb = lambda ks_: {str(k): dict(NULL_BAND) for k in ks_}
        row["real"] = ({"P_roll": const_band(1), "P_1": const_band(1), "E1": const_band(0), "g": const_band(0), "u": const_band(0)} if start == 0 else {"P_roll": const_band(1), "g": const_band(0), "u": const_band(0)})
        row["enc_dec"] = ({"P_roll": dict(NULL_BAND), "P_1": dict(NULL_BAND), "P_k": nb(ks)} if start == 0 else {"P_roll": dict(NULL_BAND), "P_k": nb(ks)})
        row["copy"] = ({"P_k": nb(ks), "E1": const_band(1)} if start == 0 else {"P_k": nb(ks)})
        if start == 4:
            row["copy_from0"] = {"P_k": nb(ks)}
    labels, seed_M = {}, {}
    for sd in SEEDS[arm]:
        p = next((q for q in mine if q.seed == sd and q.has_size(size)), None)
        per = {}
        if p is not None:
            for e in EPOCHS[arm][cond]:
                lab = f"{arm}_s{sd}_e{e}"
                if lab in p.labels:
                    per[lab] = measures0(p, size, lab, sgn_val, d) if start == 0 else measures4(p, size, lab, sgn_val, d)
        labels.update(per)
        Ms = [per.get(f"{arm}_s{sd}_e{e}") for e in EPOCHS[arm][cond]]
        seed_M[sd] = avg_M(Ms) if all(m is not None for m in Ms) else null_M(start)
    for sd in SEEDS[arm]:
        for e in EPOCHS[arm][cond]:
            labels.setdefault(f"{arm}_s{sd}_e{e}", null_M(start))
    arm_M = avg_M([seed_M[sd] for sd in SEEDS[arm]])
    label_order = sorted(labels, key=lambda l: (int(LABEL_RE.match(l).group(2)), int(LABEL_RE.match(l).group(3))))
    row["labels"] = {lab: band_M(labels[lab]) for lab in label_order}
    row["seeds"] = {str(sd): {"epochs": list(EPOCHS[arm][cond]), **band_M(seed_M[sd])} for sd in SEEDS[arm]}
    row["arm"] = {"seeds": list(SEEDS[arm]), **band_M(arm_M)}
    info = {"labels_u": {lab: {"u_roll": float(M["u_roll"][0]), "u_one": (float(M["u_one"][0]) if "u_one" in M else math.nan)} for lab, M in labels.items()},
            "seed_u_band": {sd: {"u_roll": band(seed_M[sd]["u_roll"]), "u_one": (band(seed_M[sd]["u_one"]) if "u_one" in seed_M[sd] else None)} for sd in SEEDS[arm]},
            "seed_draws": {sd: {k: seed_M[sd][k] for k in ("g_roll", "g_roll_first8", "g_roll_5to12") if k in seed_M[sd]} for sd in SEEDS[arm]},
            "seed_points": {sd: {"g_roll": float(seed_M[sd]["g_roll"][0]), "E1": (float(seed_M[sd]["E1"][0]) if "E1" in seed_M[sd] else math.nan)} for sd in SEEDS[arm]},
            "arm_u_roll_value": float(arm_M["u_roll"][0]), "d": d}
    if arm == "all9" and cond in ("ln3", "bn3"):
        # variant of choice C16 (spec 11.2, C25): the g draws of this row, divided by the d of the n1 row of the same size (ln1, for the baseline bn1), the d that row made with its own end.
        # Without that row (an n3 size that rungs.final does not have) the variant d is null, also when the n1 reference table has the size
        c1 = "ln1" if cond == "ln3" else "bn1"
        row1 = (infos or {}).get((arm, c1, size))
        d1 = row1["d"] if row1 is not None else math.nan
        vlab = {lab: {"u_roll": div(labels[lab]["g_roll"], d1), "u_one": div(labels[lab]["g_one"], d1)} for lab in label_order}
        vseed = {sd: {"u_roll": div(seed_M[sd]["g_roll"], d1), "u_one": div(seed_M[sd]["g_one"], d1)} for sd in SEEDS[arm]}
        varm = {"u_roll": div(arm_M["g_roll"], d1), "u_one": div(arm_M["g_one"], d1)}
        vseed_band = {sd: {k: band(v) for k, v in vseed[sd].items()} for sd in SEEDS[arm]}
        row["variant_d_n1"] = {"d": d1, "labels": {lab: {k: band(v) for k, v in vlab[lab].items()} for lab in label_order},
                               "seeds": {str(sd): vseed_band[sd] for sd in SEEDS[arm]}, "arm": {k: band(v) for k, v in varm.items()}}
        info["variant"] = {"d": d1, "labels_u": {lab: {k: float(v[0]) for k, v in vlab[lab].items()} for lab in label_order}, "seed_u_band": vseed_band}
    return row, info


# ------------------------------------------------------------------ classes (spec 6) and V-neg (7) ------------------------------------------------------------------
def classify_roll(values, seed_bands):
    """values: the ten u point values, seed_bands: (lo, hi) of the two seed bands. kept before clamped before partial, else undetermined"""
    vals = [float(v) for v in values]
    all_finite = all(math.isfinite(v) for v in vals) and all(math.isfinite(lo) and math.isfinite(hi) for lo, hi in seed_bands)
    a = {"all_finite": bool(all_finite),
         "all_le_third": bool(all(v <= THIRD for v in vals)), "bands_hi_le_third": bool(all(hi <= THIRD for lo, hi in seed_bands)),
         "all_ge_two_thirds": bool(all(v >= TWO_THIRDS for v in vals)), "bands_lo_ge_two_thirds": bool(all(lo >= TWO_THIRDS for lo, hi in seed_bands)),
         "all_in_middle": bool(all(THIRD <= v <= TWO_THIRDS for v in vals)), "bands_in_middle": bool(all(lo >= THIRD and hi <= TWO_THIRDS for lo, hi in seed_bands))}
    if not all_finite:
        cls = "undetermined"
    elif a["all_le_third"] and a["bands_hi_le_third"]:
        cls = "kept"
    elif a["all_ge_two_thirds"] and a["bands_lo_ge_two_thirds"]:
        cls = "clamped"
    elif a["all_in_middle"] and a["bands_in_middle"]:
        cls = "partial"
    else:
        cls = "undetermined"
    return cls, a


def classify_end(values, seed_bands):
    """spec 10.1: kept (all |u| <= 1/3 and both bands inside [-1/3, 1/3]), toward (all u >= 1/3, both band lo >= 1/3), away (all u <= -1/3, both band hi <= -1/3), else undetermined"""
    vals = [float(v) for v in values]
    all_finite = all(math.isfinite(v) for v in vals) and all(math.isfinite(lo) and math.isfinite(hi) for lo, hi in seed_bands)
    a = {"all_finite": bool(all_finite),
         "all_abs_le_third": bool(all(abs(v) <= THIRD for v in vals)), "bands_in_pm_third": bool(all(lo >= -THIRD and hi <= THIRD for lo, hi in seed_bands)),
         "all_ge_third": bool(all(v >= THIRD for v in vals)), "bands_lo_ge_third": bool(all(lo >= THIRD for lo, hi in seed_bands)),
         "all_le_minus_third": bool(all(v <= -THIRD for v in vals)), "bands_hi_le_minus_third": bool(all(hi <= -THIRD for lo, hi in seed_bands))}
    if not all_finite:
        cls = "undetermined"
    elif a["all_abs_le_third"] and a["bands_in_pm_third"]:
        cls = "kept"
    elif a["all_ge_third"] and a["bands_lo_ge_third"]:
        cls = "toward"
    elif a["all_le_minus_third"] and a["bands_hi_le_minus_third"]:
        cls = "away"
    else:
        cls = "undetermined"
    return cls, a


def vneg_pass(value):
    """pass = (u_ind value > 1/3), strictly, null when there is no value"""
    if value is None or not math.isfinite(float(value)):
        return None
    return bool(float(value) > VNEG_MIN)


def class_cell(labels, u_by_label, seed_bands, seeds, fn):
    """one C or CE cell. labels in (seed, epoch) order, u_by_label {label: u point}, seed_bands {sd: band dict}"""
    values = [u_by_label.get(l, math.nan) for l in labels]
    sb = [(fnum(seed_bands[sd]["lo"]), fnum(seed_bands[sd]["hi"])) for sd in seeds]
    cls, flags = fn(values, sb)
    return {"class": cls, "labels": list(labels), "values": [(v if math.isfinite(v) else None) for v in values], "seed_bands": {str(sd): seed_bands[sd] for sd in seeds}, **flags}


# ------------------------------------------------------------------ hypotheses (spec 9) ------------------------------------------------------------------
def mark_of(true_condition, false_condition):
    return "true" if true_condition else ("false" if false_condition else "undetermined")


def pick_far_near(used, d_of):
    """the farthest (largest d) and nearest (smallest d) of the rungs, the first one in the list on a tie. None for both when there is no rung or a d is not finite"""
    cand = list(used)
    if not cand or not all(fin(d_of.get(r)) for r in cand):
        return None, None
    far = cand[0]
    near = cand[0]
    for r in cand[1:]:
        if d_of[r] > d_of[far]:
            far = r
        if d_of[r] < d_of[near]:
            near = r
    return far, near


def h_law(sides, cls1, cls3, cls1s4, n3_rungs):
    used_sides = [s for s in ("small", "large") if sides[s]["used"]]
    per = {}
    for s in used_sides:
        far = sides[s]["farthest"]
        c1, c4 = cls1.get(far), cls1s4.get(far)
        has_n3 = far in n3_rungs
        c3 = cls3.get(far) if has_n3 else None
        per[s] = {"farthest": far, "class_ln1": c1, "has_n3": bool(has_n3), "class_ln3": c3, "class_ln1s4": c4,
                  "true_part": bool(c1 == "kept" and ((not has_n3) or c3 == "kept") and c4 == "kept"), "false_part": bool(c1 in ("partial", "clamped"))}
    t = bool(len(used_sides) >= 1 and all(per[s]["true_part"] for s in used_sides))
    f = bool(any(per[s]["false_part"] for s in used_sides))
    return {"mark": mark_of(t, f), "used_sides": used_sides, "per_side": per, "true_condition": t, "false_condition": f}


def h_range(sides, cls1, g_pts, h_law_true):
    """g_pts {rung: {sd: g_roll seed point value or None}}"""
    range_sides = [s for s in ("small", "large") if sides[s]["range_side"]]
    per = {}
    for s in range_sides:
        far, near = sides[s]["farthest"], sides[s]["nearest"]
        # the farthest and nearest rung are null when a d of the used rungs is not finite: the g values are null then
        gf = {str(sd): (g_pts[far][sd] if far is not None else None) for sd in SEEDS["all9"]}
        gn = {str(sd): (g_pts[near][sd] if near is not None else None) for sd in SEEDS["all9"]}
        diff = {k: (gf[k] - gn[k] if fin(gf[k]) and fin(gn[k]) else None) for k in gf}
        ge = bool(all(fin(v) and v >= G_GAP_TRUE for v in diff.values()))
        le = bool(all(fin(v) and v <= 0.0 for v in diff.values()))
        fc = cls1.get(far)
        per[s] = {"far": far, "near": near, "g_far": gf, "g_near": gn, "diff": diff, "both_diff_ge_gap": ge, "both_diff_le_zero": le, "far_class_ln1": fc, "far_class_partial_or_clamped": bool(fc in ("partial", "clamped"))}
    t = bool(len(range_sides) >= 1 and all(per[s]["both_diff_ge_gap"] and per[s]["far_class_partial_or_clamped"] for s in range_sides))
    f = bool(h_law_true or (len(range_sides) >= 1 and all(per[s]["both_diff_le_zero"] for s in range_sides)))
    return {"mark": mark_of(t, f), "range_sides": range_sides, "per_side": per, "h_law_true_condition": bool(h_law_true), "true_condition": t, "false_condition": f}


def h_motion_core(rungs, e1_pts):
    """e1_pts {rung: {sd: E1 seed point value}}"""
    per = {}
    for r in rungs:
        e = {str(sd): e1_pts[r][sd] for sd in SEEDS["all9"]}
        per[r] = {"e1_seed": e, "both_le_e1_true": bool(all(fin(v) and v <= E1_TRUE for v in e.values())), "both_ge_e1_false": bool(all(fin(v) and v >= E1_FALSE for v in e.values()))}
    t = bool(len(rungs) >= 1 and all(per[r]["both_le_e1_true"] for r in rungs))
    f = bool(any(per[r]["both_ge_e1_false"] for r in rungs))
    return {"mark": mark_of(t, f), "per_rung": per, "true_condition": t, "false_condition": f}


def h_motion(final, used_rungs, e1_pts):
    out = h_motion_core(final, e1_pts)
    out["variant_vneg_pass_rungs_only"] = h_motion_core(used_rungs, e1_pts)
    return out


def h_e1(classes_roll):
    """classes_roll {size: class} of the seven sizes"""
    n_mid = sum(1 for s in MIDDLE5 if classes_roll.get(s) in ("toward", "away"))
    t = bool(all(classes_roll.get(s) == "kept" for s in S_IN))
    f = bool(n_mid >= 2)
    return {"mark": mark_of(t, f), "classes_roll": dict(classes_roll), "n_middle_toward_or_away": int(n_mid), "true_condition": t, "false_condition": f}


def h_e2(u_seed):
    """u_seed {size: {sd: rollout u_end seed point value}} for the five middle sizes (or the seven)"""
    n_both = sum(1 for s in MIDDLE5 if all(fin(u_seed[s][sd]) and u_seed[s][sd] >= THIRD for sd in u_seed[s]))
    all_lt = bool(all(any(fin(u_seed[s][sd]) and u_seed[s][sd] < THIRD for sd in u_seed[s]) for s in MIDDLE5))
    t, f = bool(n_both >= 2), all_lt
    return {"mark": mark_of(t, f), "n_middle_both_ge_third": int(n_both), "all_middle_have_a_seed_lt_third": all_lt, "true_condition": t, "false_condition": f}


def h_e3_core(sides_far, dg_pts):
    """sides_far {side: farthest rung} for the used sides, dg_pts {rung: {sd: delta g point value}}"""
    per = {}
    for s, far in sides_far.items():
        dg = {str(sd): (dg_pts[far][sd] if far is not None else None) for sd in SEEDS["ends2"]}
        per[s] = {"farthest": far, "dg": dg, "both_abs_le_true": bool(all(fin(v) and abs(v) <= HE_DG_TRUE for v in dg.values())), "both_abs_ge_false": bool(all(fin(v) and abs(v) >= HE_DG_FALSE for v in dg.values()))}
    t = bool(len(per) >= 1 and all(per[s]["both_abs_le_true"] for s in per))
    f = bool(any(per[s]["both_abs_ge_false"] for s in per))
    return {"mark": mark_of(t, f), "used_sides": list(per), "per_side": per, "true_condition": t, "false_condition": f}


# ------------------------------------------------------------------ the two-end model (spec 10) ------------------------------------------------------------------
def ends2_label(part, size, label, d026, d248):
    """the draw vectors of the end model's measures of one label (spec 10.1): P and PE as in 3.2, L, g_end and u_end for the rollout and the one step"""
    W = weights(size, part.n(size))
    real, recon, cp = part.arr(size, "px/real"), part.arr(size, "px/recon"), part.arr(size, "z1/copy")
    roll, one, z1 = part.arr(size, f"px/{label}"), part.arr(size, f"ahead1/{label}"), part.arr(size, f"z1/{label}")
    srl, sro = sw(W, real, K_ROLL), sw(W, real, K_ONE)
    P_roll, PE_roll, P_1, PE_1 = div(sw(W, roll, K_ROLL), srl), div(sw(W, recon, K_ROLL), srl), div(sw(W, one, K_ONE), sro), div(sw(W, recon, K_ONE), sro)
    E1 = div(wdot(W, div(nanmean_rows(z1[:, 1:13]), nanmean_rows(cp[:, 1:13]))), W.sum(axis=1))
    out = {"P_roll": P_roll, "PE_roll": PE_roll, "P_1": P_1, "PE_1": PE_1, "E1": E1}
    ends = {}
    for tag, P, PE in (("roll", P_roll, PE_roll), ("one", P_1, PE_1)):
        L = ln(div(P, PE))
        with np.errstate(invalid="ignore"):
            if size == "a080":
                # spec 10.1 (C11, C31): the end is a026 where L <= 0 and a248 where it is not, the point value (draw 0) included. A value of L that is not finite fails the test (NaN <= 0 is false),
                # so the end is a248 and g_end and u_end are NaN there; the end is not null
                low = L <= 0.0
                g = np.where(low, -L, L)
                d = np.where(low, d026, d248)
                ends[tag] = "a026" if bool(low[0]) else "a248"
            else:
                toward_low = area(size) <= 0.80
                g = -L if toward_low else L
                d = d026 if toward_low else d248
        out[f"L_{tag}"] = L
        out[f"g_end_{tag}"] = g
        out[f"u_end_{tag}"] = div(g, d)
    return out, ends


NINE_LABEL_EPOCHS = EPOCHS_DESCRIBED["ends2"]["nine"] + EPOCHS["ends2"]["nine"]
EM_KEYS = ["P_roll", "PE_roll", "P_1", "PE_1", "E1", "L_roll", "L_one", "g_end_roll", "u_end_roll", "g_end_one", "u_end_one"]


def ends2_block(parts, Rtab, longer):
    nine = sorted((p for p in parts if p.arm == "ends2" and p.cond == "nine"), key=lambda p: p.base)
    out = {"nine": {}, "delta_e1": {}}
    info = {}
    ref_old = Rtab["old"]
    for size in S_IN:
        if size == "a080":
            e = None
        else:
            e = "a026" if area(size) < 0.80 else "a248"
        if size in ref_old and "a026" in ref_old and "a248" in ref_old:
            d026 = float(np.abs(ln(div(ref_old[size]["R"], ref_old["a026"]["R"]))))
            d248 = float(np.abs(ln(div(ref_old[size]["R"], ref_old["a248"]["R"]))))
        else:
            d026 = d248 = math.nan
        cell = {"e": e, "d_end": (None if e is None else (d026 if e == "a026" else d248)), "d_end_to_a026": d026, "d_end_to_a248": d248}
        ref = next((p for p in nine if p.has_size(size)), None)
        if ref is not None:
            W = weights(size, ref.n(size))
            real, recon = ref.arr(size, "px/real"), ref.arr(size, "px/recon")
            sr, so = sw(W, real, K_ROLL), sw(W, real, K_ONE)
            cell["real"] = {"P_roll": const_band(1), "P_1": const_band(1), "E1": const_band(0), "g": const_band(0), "u": const_band(0)}
            cell["enc_dec"] = {"P_roll": band(div(sw(W, recon, K_ROLL), sr)), "P_1": band(div(sw(W, recon, K_ONE), so)), "P_k": {str(k): band(div(sw(W, recon, [k]), sw(W, real, [k]))) for k in K_ROLL}}
            cell["copy"] = {"P_k": {str(k): band(div(sw(W, real, [0]), sw(W, real, [k]))) for k in K_ROLL}, "E1": const_band(1)}
        else:
            cell["real"] = {"P_roll": const_band(1), "P_1": const_band(1), "E1": const_band(0), "g": const_band(0), "u": const_band(0)}
            cell["enc_dec"] = {"P_roll": dict(NULL_BAND), "P_1": dict(NULL_BAND), "P_k": {str(k): dict(NULL_BAND) for k in K_ROLL}}
            cell["copy"] = {"P_k": {str(k): dict(NULL_BAND) for k in K_ROLL}, "E1": const_band(1)}
        per = {}
        ends_of = {}
        for sd in SEEDS["ends2"]:
            p = next((q for q in nine if q.seed == sd and q.has_size(size)), None)
            if p is not None:
                for ep in NINE_LABEL_EPOCHS:
                    lab = f"ends2_s{sd}_e{ep}"
                    if lab in p.labels:
                        per[lab], ends_of[lab] = ends2_label(p, size, lab, d026, d248)
        expected = [f"ends2_s{sd}_e{ep}" for sd in SEEDS["ends2"] for ep in NINE_LABEL_EPOCHS]
        labels_sorted = sorted(set(per) | set(expected), key=lambda l: (int(LABEL_RE.match(l).group(2)), int(LABEL_RE.match(l).group(3))))
        cell["labels"] = {}
        for lab in labels_sorted:
            if lab in per:
                cell["labels"][lab] = {**{k: band(per[lab][k]) for k in EM_KEYS}, "end_roll": ends_of[lab]["roll"] if size == "a080" else e, "end_one": ends_of[lab]["one"] if size == "a080" else e}
            else:
                cell["labels"][lab] = {**{k: dict(NULL_BAND) for k in EM_KEYS}, "end_roll": e, "end_one": e}
        seed_draws, seed_band = {}, {}
        cell["seeds"] = {}
        for sd in SEEDS["ends2"]:
            labs = [f"ends2_s{sd}_e{ep}" for ep in EPOCHS["ends2"]["nine"]]
            if all(l in per for l in labs):
                seed_draws[sd] = {k: mean_draws(per[l][k] for l in labs) for k in EM_KEYS}
            else:
                seed_draws[sd] = {k: nan_vec() for k in EM_KEYS}
            seed_band[sd] = {k: band(seed_draws[sd][k]) for k in EM_KEYS}
            cell["seeds"][str(sd)] = {"epochs": list(EPOCHS["ends2"]["nine"]), **seed_band[sd]}
        cell["epoch15"] = {}
        for sd in SEEDS["ends2"]:
            l15 = f"ends2_s{sd}_e15"
            cell["epoch15"][str(sd)] = {k: band(per[l15][k]) for k in EM_KEYS} if l15 in per else {k: dict(NULL_BAND) for k in EM_KEYS}
        labels10 = [f"ends2_s{sd}_e{ep}" for sd in SEEDS["ends2"] for ep in EPOCHS["ends2"]["nine"]]
        for tag in ("roll", "one"):
            u_by = {l: float(per[l][f"u_end_{tag}"][0]) for l in labels10 if l in per}
            cell[f"class_{tag}"] = class_cell(labels10, u_by, {sd: seed_band[sd][f"u_end_{tag}"] for sd in SEEDS["ends2"]}, SEEDS["ends2"], classify_end)
        out["nine"][size] = cell
        info[size] = {"u_end_roll_seed": {sd: float(seed_draws[sd]["u_end_roll"][0]) for sd in SEEDS["ends2"]}, "E1_seed": {sd: float(seed_draws[sd]["E1"][0]) for sd in SEEDS["ends2"]},
                      "E1_e15": {sd: (float(per[f"ends2_s{sd}_e15"]["E1"][0]) if f"ends2_s{sd}_e15" in per else math.nan) for sd in SEEDS["ends2"]}}
        # delta E1 (spec 10.1)
        cols = longer.get("columns", {}) if isinstance(longer, dict) else {}
        de = {}
        for sd in SEEDS["ends2"]:
            vals = []
            for ep in E2630:
                c = cols.get(f"all9_s{sd}_e{ep}", {}).get(size, {}).get("E1", {}) if isinstance(cols.get(f"all9_s{sd}_e{ep}"), dict) else {}
                vals.append(c.get("value") if isinstance(c, dict) else None)
            if all(fin(v) for v in vals) and fin(info[size]["E1_seed"][sd]):
                de[str(sd)] = info[size]["E1_seed"][sd] - float(np.mean(np.array(vals, dtype=float)))
            else:
                de[str(sd)] = None
        ref15 = None
        try:
            ref15 = longer["gaps"]["untrained_gap"]["ref"]["ep15"]["cells"][size]["metrics"]["E1"]["arm"]
        except (KeyError, TypeError):
            ref15 = None
        e15 = [info[size]["E1_e15"][sd] for sd in SEEDS["ends2"]]
        d15 = (float(np.mean(np.array(e15, dtype=float))) - float(ref15)) if (all(fin(v) for v in e15) and fin(ref15)) else None
        out["delta_e1"][size] = {"seeds": de, "epoch15": d15, "reference_trained": bool(size in BASELINE)}
    # VE3: the trained sizes a026 and a248 of the nine part
    ve3 = {}
    for size in ("a026", "a248"):
        per = {}
        for sd in SEEDS["ends2"]:
            p = next((q for q in nine if q.seed == sd and q.has_size(size)), None)
            if p is not None:
                for ep in NINE_LABEL_EPOCHS:
                    lab = f"ends2_s{sd}_e{ep}"
                    if lab in p.labels:
                        per[lab] = ends2_label(p, size, lab, math.nan, math.nan)[0]
        expected = [f"ends2_s{sd}_e{ep}" for sd in SEEDS["ends2"] for ep in NINE_LABEL_EPOCHS]
        labs_sorted = sorted(set(per) | set(expected), key=lambda l: (int(LABEL_RE.match(l).group(2)), int(LABEL_RE.match(l).group(3))))
        cellv = {"labels": {lab: {k: (band(per[lab][k]) if lab in per else dict(NULL_BAND)) for k in ("P_1", "P_roll", "E1")} for lab in labs_sorted}, "seeds": {}}
        for sd in SEEDS["ends2"]:
            labs = [f"ends2_s{sd}_e{ep}" for ep in EPOCHS["ends2"]["nine"]]
            cellv["seeds"][str(sd)] = {k: (band(mean_draws(per[l][k] for l in labs)) if all(l in per for l in labs) else dict(NULL_BAND)) for k in ("P_1", "P_roll", "E1")}
        ve3[size] = cellv
    out["ve3"] = ve3
    return out, info


# ------------------------------------------------------------------ the whole re-computation ------------------------------------------------------------------
def vl4_diffs(vl4_dir):
    out = {}
    for gpu, fn in GPU_VL4_FILES.items():
        path = os.path.join(vl4_dir, fn)
        v = None
        if os.path.exists(path):
            try:
                v = json.load(open(path)).get("largest_abs_diff_of_the_condition_measures", {}).get("diff")
            except (ValueError, AttributeError):
                v = None
        out[gpu] = float(v) if fin(v) else None
    return out


def frame0_cell(frame0, size):
    """spec 11.4 (C32): decoded_frame0_difference of one size from the content of pairs_frame0.json (spec 1.3): {n_pairs, max_of_max, mean_of_max, mean_of_mean, max_of_mean} of the two lists
    pairs.<size>.max_abs_diff and pairs.<size>.mean_abs_diff (read as float64), or None when the file is not there (frame0 is None), the size is not in it, the two lists differ in length, are empty, or a value is not finite"""
    try:
        cell = frame0["pairs"][size]
        mx = np.asarray(cell["max_abs_diff"], dtype=np.float64)
        mn = np.asarray(cell["mean_abs_diff"], dtype=np.float64)
    except (KeyError, TypeError, ValueError, IndexError, OverflowError):
        return None
    if mx.ndim != 1 or mn.ndim != 1 or mx.shape != mn.shape or mx.size == 0 or not (np.all(np.isfinite(mx)) and np.all(np.isfinite(mn))):
        return None
    with np.errstate(over="ignore"):  # a mean of values near the largest float overflows to inf: the leaf is null then (spec 11.4), without numpy's warning on stderr
        return {"n_pairs": int(mx.size), "max_of_max": float(np.max(mx)), "mean_of_max": float(np.mean(mx)), "mean_of_mean": float(np.mean(mn)), "max_of_mean": float(np.max(mn))}


def read_frame0(path):
    """pairs_frame0.json (spec 1.3, C32): the parsed json object, None when the file is not there. A file that cannot be read as json, or whose json is not an object (a list, a string, a number, null), is an input error (spec 0, v2.7)"""
    if not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            obj = json.load(f)
    except (ValueError, OSError) as e:
        raise InputError(f"pairs_frame0.json cannot be read: {path}: {one_line(e)}")
    if not isinstance(obj, dict):
        raise InputError(f"pairs_frame0.json is not a json object: {path}")
    return obj


def recompute(parts, longer, vl4_dir, plan=None, frame0=None):
    """the whole re-computation -> (V, rungs). frame0 is the parsed pairs_frame0.json or None (spec 11.4, C32)"""
    rungs = rung_lists(parts, plan)
    Rtab = reference_tables(parts)
    V = {"rungs": dict(rungs), "reference": {k: v for k, v in Rtab.items()}}
    rows, infos = {}, {}
    for arm, conds in ARM_CONDS.items():
        for cond in conds:
            sizes_here = sizes_of_cond(cond, rungs)
            if not sizes_here:
                continue
            for size in sizes_here:
                row, info = build_row(parts, arm, cond, size, rungs, Rtab, infos)
                rows.setdefault(arm, {}).setdefault(cond, {})[size] = row
                infos[(arm, cond, size)] = info
    V["rows"] = rows
    # classes (spec 6): all9, ln1 / ln3 / ln1s4
    labels10 = [f"all9_s{sd}_e{ep}" for sd in SEEDS["all9"] for ep in E2630]
    classes = {}
    for cond in ("ln1", "ln3", "ln1s4"):
        for size in sizes_of_cond(cond, rungs):
            inf = infos.get(("all9", cond, size))
            if inf is None:
                continue
            cell = {}
            u_roll = {l: inf["labels_u"][l]["u_roll"] for l in inf["labels_u"]}
            cell["roll"] = class_cell(labels10, u_roll, {sd: inf["seed_u_band"][sd]["u_roll"] for sd in SEEDS["all9"]}, SEEDS["all9"], classify_roll)
            if cond != "ln1s4":
                u_one = {l: inf["labels_u"][l]["u_one"] for l in inf["labels_u"]}
                cell["one"] = class_cell(labels10, u_one, {sd: inf["seed_u_band"][sd]["u_one"] for sd in SEEDS["all9"]}, SEEDS["all9"], classify_roll)
            classes.setdefault(cond, {})[size] = cell
    V["classes"] = classes
    # classes of the variant of choice C16 (spec 6, 11.3): ln3 only, u with the d of the n1 row of the same size
    classes_v = {"ln3": {}}
    for size in rungs["n3"]:
        inf = infos.get(("all9", "ln3", size))
        if inf is None or "variant" not in inf:
            continue
        vv = inf["variant"]
        classes_v["ln3"][size] = {tag: class_cell(labels10, {l: vv["labels_u"][l][f"u_{tag}"] for l in vv["labels_u"]}, {sd: vv["seed_u_band"][sd][f"u_{tag}"] for sd in SEEDS["all9"]}, SEEDS["all9"], classify_roll)
                                  for tag in ("roll", "one")}
    V["classes_variant_d_n1"] = classes_v
    # V-neg (7)
    vneg = {}
    for r in rungs["final"]:
        inf = infos.get(("ind", "ln1", r))
        if inf is None:
            vneg[r] = {"u_ind": dict(NULL_BAND), "pass": None}
        else:
            b = rows["ind"]["ln1"][r]["arm"]["u_roll"]
            vneg[r] = {"u_ind": b, "pass": vneg_pass(b["value"])}
    V["vneg"] = vneg
    # V-trained (7)
    cols = longer.get("columns", {}) if isinstance(longer, dict) else {}
    vt = {}
    for sd in SEEDS["all9"]:
        for ep in E2630:
            lab = f"all9_s{sd}_e{ep}"
            vt[lab] = {}
            for size in BASELINE:
                vt[lab][size] = {}
                for meas in ("P_roll", "P_1", "E1"):
                    this = rows.get("all9", {}).get("bn1", {}).get(size, {}).get("labels", {}).get(lab, {}).get(meas)
                    lg = cols.get(lab, {}).get(size, {}).get(meas) if isinstance(cols.get(lab), dict) and isinstance(cols[lab].get(size), dict) else None
                    longer_band = ({k: lg.get(k) for k in ("value", "lo", "hi", "nan_draws")} if isinstance(lg, dict) else None)
                    vt[lab][size][meas] = {"this_test": (this if this is not None else dict(NULL_BAND)), "longer": longer_band}
    V["vtrained"] = vt
    # condition differences and delta0 (8)
    cond_out = {"n3_minus_n1": {}, "start4_minus_start0": {}, "delta0": {}}
    n3_sizes = list(rungs["n3"]) + BASELINE
    s4_sizes = list(rungs["final"]) + BASELINE

    def diff_cell(a_draws, b_draws):
        """a, b: {sd: draws}. the seed differences a - b and their draw mean"""
        ds = {sd: a_draws[sd] - b_draws[sd] for sd in SEEDS["all9"]}
        return {"seeds": {str(sd): band(ds[sd]) for sd in SEEDS["all9"]}, "arm": band(mean_draws(ds[sd] for sd in SEEDS["all9"]))}

    def pair_conds(size, n3):
        return ("ln3", "ln1") if (size in rungs["n3"] and size not in BASELINE) else ("bn3", "bn1")
    for size in n3_sizes:
        c3, c1 = pair_conds(size, True)
        i3, i1 = infos.get(("all9", c3, size)), infos.get(("all9", c1, size))
        if i3 is None or i1 is None:  # a row does not exist (an n3 size that the ln1 rows do not have): the key stays and the bands are null (spec 8: the sizes are rungs.n3 and the baseline)
            cond_out["n3_minus_n1"][size] = {"seeds": {str(sd): dict(NULL_BAND) for sd in SEEDS["all9"]}, "arm": dict(NULL_BAND)}
            continue
        cond_out["n3_minus_n1"][size] = diff_cell({sd: i3["seed_draws"][sd]["g_roll"] for sd in SEEDS["all9"]}, {sd: i1["seed_draws"][sd]["g_roll"] for sd in SEEDS["all9"]})
    for size in s4_sizes:
        c4, c0 = ("ln1s4", "ln1") if size in rungs["final"] and size not in BASELINE else ("bn1s4", "bn1")
        i4, i0 = infos.get(("all9", c4, size)), infos.get(("all9", c0, size))
        if i4 is None or i0 is None:
            continue
        g4 = {sd: i4["seed_draws"][sd]["g_roll"] for sd in SEEDS["all9"]}
        cond_out["start4_minus_start0"][size] = {"first8": diff_cell(g4, {sd: i0["seed_draws"][sd]["g_roll_first8"] for sd in SEEDS["all9"]}),
                                                  "same_steps": diff_cell(g4, {sd: i0["seed_draws"][sd]["g_roll_5to12"] for sd in SEEDS["all9"]}),
                                                  "full": diff_cell(g4, {sd: i0["seed_draws"][sd]["g_roll"] for sd in SEEDS["all9"]})}
    for size in n3_sizes:
        c3, c1 = pair_conds(size, True)
        p1 = next((p for p in parts if p.arm == "all9" and p.cond == c1 and p.has_size(size)), None)
        p3 = next((p for p in parts if p.arm == "all9" and p.cond == c3 and p.has_size(size)), None)
        fr0 = frame0_cell(frame0, size)
        if p1 is None or p3 is None or p1.arr(size, "px/recon").shape[0] != p3.arr(size, "px/recon").shape[0]:
            # the null cell of C28 (a part is not there) and of C29 (the two parts do not have the same number of episodes, the pairs cannot be made): null bands, null flags, no valid pair, the names of the parts there are.
            # n3_minus_n1 and start4_minus_start0 are made from the values of section 3 as always (C29), so n3_minus_n1_arm is the value of the n3_minus_n1 cell of this size
            n3m1 = cond_out["n3_minus_n1"].get(size, {}).get("arm", {}).get("value")
            cond_out["delta0"][size] = {"delta0": dict(NULL_BAND), "mean_abs_delta0": dict(NULL_BAND), "abs_mean_delta0": None, "n3_minus_n1_arm": (n3m1 if fin(n3m1) else None), "n_valid_pairs": 0, "flag_mean_abs": None, "flag_abs_mean": None,
                                        "recon_parts": {"n1": (p1.base if p1 is not None else None), "n3": (p3.base if p3 is not None else None)}, "decoded_frame0_difference": fr0}
            continue
        W = weights(size, p1.n(size))
        a1, a3 = p1.arr(size, "px/recon")[:, 0], p3.arr(size, "px/recon")[:, 0]
        valid = ((a1 > 0.0) & (a3 > 0.0)).astype(float)
        with np.errstate(all="ignore"):
            d0 = np.where(valid > 0, np.log(np.where(valid > 0, a3, 1.0) / np.where(valid > 0, a1, 1.0)), 0.0)
        nv = W @ valid
        delta0 = div(W @ (valid * d0), nv)
        mad = div(W @ (valid * np.abs(d0)), nv)
        dd0 = band(delta0)
        n3m1 = cond_out["n3_minus_n1"][size]["arm"]["value"]
        abs_mean = abs(dd0["value"]) if fin(dd0["value"]) else None
        m_abs = band(mad)["value"]
        cond_out["delta0"][size] = {"delta0": dd0, "mean_abs_delta0": band(mad), "abs_mean_delta0": abs_mean, "n3_minus_n1_arm": (n3m1 if fin(n3m1) else None), "n_valid_pairs": int(valid.sum()),
                                    "flag_mean_abs": (bool(m_abs > DELTA0_SHARE * abs(n3m1)) if fin(m_abs) and fin(n3m1) else None),
                                    "flag_abs_mean": (bool(abs_mean > DELTA0_SHARE * abs(n3m1)) if fin(abs_mean) and fin(n3m1) else None),
                                    "recon_parts": {"n1": p1.base, "n3": p3.base}, "decoded_frame0_difference": fr0}
    V["conditions"] = cond_out
    # hypotheses (9)
    cls1 = {r: c["roll"]["class"] for r, c in classes.get("ln1", {}).items()}
    cls3 = {r: c["roll"]["class"] for r, c in classes.get("ln3", {}).items()}
    cls4 = {r: c["roll"]["class"] for r, c in classes.get("ln1s4", {}).items()}
    sides = {}
    for side in ("small", "large"):
        rs = list(rungs[side])
        vp = {r: vneg[r]["pass"] for r in rs}
        used = [r for r in rs if vp[r] is True]
        d_ln1 = {r: infos[("all9", "ln1", r)]["d"] if ("all9", "ln1", r) in infos else math.nan for r in used}
        far, near = pick_far_near(used, d_ln1)
        sides[side] = {"rungs": rs, "vneg_pass": vp, "used_rungs": used, "used": bool(len(used) >= 1), "range_side": bool(len(used) >= 2), "d_ln1": d_ln1, "farthest": far, "nearest": near}
    g_pts = {r: {sd: (infos[("all9", "ln1", r)]["seed_points"][sd]["g_roll"] if ("all9", "ln1", r) in infos else math.nan) for sd in SEEDS["all9"]} for r in rungs["final"]}
    e1_pts = {r: {sd: (infos[("all9", "ln1", r)]["seed_points"][sd]["E1"] if ("all9", "ln1", r) in infos else math.nan) for sd in SEEDS["all9"]} for r in rungs["final"]}
    hl = h_law(sides, cls1, cls3, cls4, rungs["n3"])
    # variant of choice C16 (spec 9): the same formula with the ln3 class of the variant (u with the d of the n1 row). Keys: mark, per_side, true_condition, false_condition
    cls3v = {r: c["roll"]["class"] for r, c in classes_v["ln3"].items()}
    hlv = h_law(sides, cls1, cls3v, cls4, rungs["n3"])
    hl["variant_d_n1"] = {k: hlv[k] for k in ("mark", "per_side", "true_condition", "false_condition")}
    used_all = [r for s in ("small", "large") for r in sides[s]["used_rungs"]]
    V["hypotheses"] = {"sides": sides, "h_law": hl, "h_range": h_range(sides, cls1, g_pts, hl["true_condition"]), "h_motion": h_motion(rungs["final"], used_all, e1_pts)}
    # the end model (10)
    e2, e2info = ends2_block(parts, Rtab, longer)
    def gpu_names(arm):
        out = []
        for sd in SEEDS[arm]:
            p = next((q for q in parts if q.arm == arm and q.cond == "ln1" and q.seed == sd), None)
            out.append(p.gpu if p is not None else None)
        return out
    gpu = {"all9": gpu_names("all9"), "ends2": gpu_names("ends2")}
    vl4 = vl4_diffs(vl4_dir)
    dg_draws, dg_pts, e2["delta_g"] = {}, {}, {}
    for r in rungs["final"]:
        ia, ie = infos.get(("all9", "ln1", r)), infos.get(("ends2", "ln1", r))
        if ia is None or ie is None:
            e2["delta_g"][r] = {"seeds": {str(sd): dict(NULL_BAND) for sd in SEEDS["ends2"]}, "eval_gpu": gpu, "vl4_largest_abs_diff": vl4}
            dg_pts[r] = {sd: math.nan for sd in SEEDS["ends2"]}
            continue
        ds = {sd: ie["seed_draws"][sd]["g_roll"] - ia["seed_draws"][sd]["g_roll"] for sd in SEEDS["ends2"]}
        e2["delta_g"][r] = {"seeds": {str(sd): band(ds[sd]) for sd in SEEDS["ends2"]}, "eval_gpu": gpu, "vl4_largest_abs_diff": vl4}
        dg_pts[r] = {sd: float(ds[sd][0]) for sd in SEEDS["ends2"]}
    e2["h_e1"] = h_e1({s: e2["nine"][s]["class_roll"]["class"] for s in S_IN})
    e2["h_e2"] = h_e2({s: e2info[s]["u_end_roll_seed"] for s in S_IN})
    e2["h_e2"]["u_end_roll_seed"] = {s: {str(sd): (v if fin(v) else None) for sd, v in e2info[s]["u_end_roll_seed"].items()} for s in MIDDLE5}
    far_of = {}
    for side in ("small", "large"):
        rs = rungs[side]
        d_of = {r: infos[("all9", "ln1", r)]["d"] for r in rs if ("all9", "ln1", r) in infos}
        if rs:
            far_of[side] = pick_far_near(rs, d_of)[0]
    he3 = h_e3_core({s: sides[s]["farthest"] for s in ("small", "large") if sides[s]["used"]}, dg_pts)
    he3["variant_all_final_rungs"] = h_e3_core(far_of, dg_pts)
    e2["h_e3"] = he3
    V["ends2"] = e2
    return norm(V), rungs


# ------------------------------------------------------------------ the comparison ------------------------------------------------------------------
SCOPE_TOP = ("reference", "rows", "classes", "classes_variant_d_n1", "vneg", "vtrained", "conditions", "hypotheses", "ends2")
SCOPE_RUNGS = ("final", "n3", "small", "large")


def in_scope(path):
    if not path:
        return False
    if path[0] in SCOPE_TOP:
        return True
    return path[0] == "rungs" and len(path) >= 2 and path[1] in SCOPE_RUNGS


def leaves(obj, prefix=()):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from leaves(v, prefix + (str(k),))
    elif isinstance(obj, list) and any(isinstance(x, (dict, list)) for x in obj):
        for i, v in enumerate(obj):
            yield from leaves(v, prefix + (str(i),))
    else:
        yield prefix, obj


def same(a, b, tol):
    """the leaf rule: null only with null, a boolean only with a boolean, numbers within tol, strings exactly, lists element by element. -> (equal, difference or None)"""
    if isinstance(a, bool) or isinstance(b, bool):
        return (isinstance(a, bool) and isinstance(b, bool) and a is b), None
    if a is None or b is None:
        return (a is None and b is None), None
    if is_num(a) and is_num(b):
        fa, fb = float(a), float(b)
        if math.isnan(fa) and math.isnan(fb):
            return True, 0.0
        d = abs(fa - fb)
        return bool(d <= tol), d
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return False, None
        worst = 0.0
        for x, y in zip(a, b):
            ok, d = same(x, y, tol)
            if not ok:
                return False, d
            worst = max(worst, d or 0.0)
        return True, worst
    if isinstance(a, str) and isinstance(b, str):
        return a == b, None
    return False, None


def compare(V, stored, tol=TOL):
    mine = {p: v for p, v in leaves(V) if in_scope(p)}
    theirs = {p: v for p, v in leaves(stored) if in_scope(p)}
    matched, over, worst = 0, [], (0.0, None)
    by_group = {}
    for p, v in mine.items():
        g = p[0] if p[0] != "rungs" else "rungs." + p[1]
        if g == "rows":
            g = f"rows.{p[1]}"
        by_group.setdefault(g, {"recomputed": 0, "matched": 0})["recomputed"] += 1
        if p not in theirs:
            continue
        ok, d = same(v, theirs[p], tol)
        if ok:
            matched += 1
            by_group[g]["matched"] += 1
        else:
            over.append({"path": ".".join(p), "recomputed": v, "stored": theirs[p]})
        if d is not None and d > worst[0]:
            worst = (d, ".".join(p))
    miss_json = [".".join(p) for p in mine if p not in theirs]
    miss_re = [".".join(p) for p in theirs if p not in mine]
    return {"counts": {"recomputed": len(mine), "stored_in_scope": len(theirs), "matched": matched, "over_tolerance": len(over), "missing_in_json": len(miss_json), "missing_in_recompute": len(miss_re)},
            "largest_abs_diff": {"value": worst[0], "path": worst[1]}, "mismatches": over[:25], "missing_in_json": miss_json[:25], "missing_in_recompute": miss_re[:25], "by_group": by_group, "tolerance": tol}


def my_config():
    return {"boot_seed": BOOT_SEED, "draws": DRAWS, "size_order": list(SIZE_ORDER), "size_area": {s: area(s) for s in SIZE_ORDER}, "arm_edges": {a: list(e) for a, e in ARM_EDGES.items()},
            "epochs": EPOCHS, "epochs_described": EPOCHS_DESCRIBED, "seeds": SEEDS, "steps": STEPS,
            "thresholds": {"third": THIRD, "two_thirds": TWO_THIRDS, "g_gap_true": G_GAP_TRUE, "e1_true": E1_TRUE, "e1_false": E1_FALSE, "vneg_min": VNEG_MIN, "delta0_share": DELTA0_SHARE, "he_dg_true": HE_DG_TRUE, "he_dg_false": HE_DG_FALSE}}


def deep_same(a, b, tol=1e-12):
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(deep_same(a[k], b[k], tol) for k in a)
    return same(norm(a), norm(b), tol)[0]


def config_checks(stored):
    cfg = stored.get("config") if isinstance(stored, dict) else None
    mine = norm(my_config())
    out = []
    for item, want in mine.items():
        got = cfg.get(item) if isinstance(cfg, dict) else None
        out.append({"item": item, "law_json": got, "independent": want, "pass": bool(got is not None and deep_same(got, want))})
    return out


# ------------------------------------------------------------------ the plan of the rungs and the Stage 0 rule (information) ------------------------------------------------------------------
def _codes(text):
    out = []
    for x in re.split(r"[ ,]+", (text or "").strip()):
        if x:
            if not re.fullmatch(r"a\d{3}", x):
                raise ValueError(f"not a rung code: {x}")
            out.append(x)
    return out


def _plan_ok(rungs, n3):
    """a plan needs at least one rung, no rung twice and an n3 list inside the rungs"""
    return bool(rungs) and len(set(rungs)) == len(rungs) and set(n3) <= set(rungs)


def plan_of(cli_rungs, cli_n3, values_dir):
    """the plan list in the order of the spec (1.2): --rungs/--n3_rungs, LAW_RUNGS/LAW_N3_RUNGS, s1.json rungs_after_s1, rungs.json. {rungs, n3, source} with the plain source names
    LAW_RUNGS, s1.json, rungs.json (spec 11.1), None when it cannot be made (an empty list, a rung twice, a file in another format)"""
    try:
        txt = cli_rungs if cli_rungs else os.environ.get("LAW_RUNGS", "")
        n3_txt = cli_n3 if cli_n3 is not None else os.environ.get("LAW_N3_RUNGS", "")
        if txt.strip():
            rungs = _codes(txt)
            t = n3_txt.strip()
            n3 = list(rungs) if t == "" else [] if t.lower() in ("none", "-") else _codes(t)
            return {"rungs": rungs, "n3": n3, "source": "LAW_RUNGS"} if _plan_ok(rungs, n3) else None
        if n3_txt.strip():
            return None
        s1, rf = os.path.join(values_dir, "s1.json"), os.path.join(values_dir, "rungs.json")
        if os.path.exists(s1):
            a = json.load(open(s1))["rungs_after_s1"]
            rungs = [r for sd in ("small", "large") for r in a[sd]["rungs"]]
            n3 = [r for sd in ("small", "large") for r in a[sd]["rungs"] if a[sd]["n3_usable_after_s1"].get(r) is True]
            src = "s1.json"
        elif os.path.exists(rf):
            d = json.load(open(rf))
            rungs = [r for sd in ("small", "large") for r in d[sd]["rungs"]]
            n3 = [r for sd in ("small", "large") for r in d[sd]["rungs"] if d[sd]["n3_usable"].get(r) is True]
            src = "rungs.json"
        else:
            return None
        if not all(isinstance(r, str) and re.fullmatch(r"a\d{3}", r) for r in rungs) or not _plan_ok(rungs, n3):
            return None
        return {"rungs": rungs, "n3": n3, "source": src}
    except (ValueError, KeyError, TypeError, OSError, AttributeError):
        return None


def stage0_rule(stage0):
    """the Stage 0 rule applied again (spec 1.2): small a020, a015 and a010 when it passed else a012, large a300, a350 and a500 when it passed else a420, only the ones that passed (candidate_passes is true)"""
    cands = stage0.get("candidates", {}) if isinstance(stage0, dict) else {}

    def passes(c):
        return isinstance(cands.get(c), dict) and cands[c].get("candidate_passes") is True

    def n3(c):
        return isinstance(cands.get(c), dict) and cands[c].get("n3_usable") is True
    out = {}
    for side, near, far, fb in (("small", ["a020", "a015"], "a010", "a012"), ("large", ["a300", "a350"], "a500", "a420")):
        f = far if passes(far) else fb
        rs = [c for c in near + [f] if passes(c)]
        out[side] = {"rungs": rs, "n3_usable": {c: n3(c) for c in rs}, "far_rung": f, "far_is_fallback": f == fb}
    out["h_law_sides"] = [s for s in ("small", "large") if len(out[s]["rungs"]) >= 1]
    out["h_range_sides"] = [s for s in ("small", "large") if len(out[s]["rungs"]) >= 2]
    out["both_sides_empty"] = not out["h_law_sides"]
    return out


def rungs_check(rungs, stored, plan, parts, values_dir):
    """information only (it does not change pass): the plan of the rungs against the part sizes, the plan source name, the Stage 0 rule applied again, and the check rungs_equal_plan_and_part_sizes of spec 13 made again"""
    info = {"final_from_parts": rungs["final"], "n3_from_parts": rungs["n3"]}
    info["plan"] = plan
    info["plan_equals_part_sizes"] = None if plan is None else bool(plan["rungs"] == rungs["final"] and plan["n3"] == rungs["n3"])
    # spec 13: the sizes of the ln1 and ln1s4 parts are rungs.final, those of the ln3 parts are rungs.n3, and the plan lists are the same lists in the same order
    parts_hold = bool(all(p.sizes == rungs["final"] for p in parts if p.cond in ("ln1", "ln1s4")) and all(p.sizes == rungs["n3"] for p in parts if p.cond == "ln3"))
    info["parts_hold_rungs"] = parts_hold
    mine_check = None if plan is None else bool(parts_hold and info["plan_equals_part_sizes"])
    info["rungs_equal_plan_and_part_sizes"] = mine_check
    sp = (stored.get("rungs", {}) or {}).get("plan") if isinstance(stored, dict) else None
    info["law_json_plan"] = sp
    info["law_json_plan_agrees"] = None if plan is None or not isinstance(sp, dict) else bool(sp.get("rungs") == plan["rungs"] and sp.get("n3") == plan["n3"])
    info["law_json_plan_source_agrees"] = None if plan is None or not isinstance(sp, dict) else bool(sp.get("source") == plan["source"])
    stored_chk = ((stored.get("checks", {}) or {}).get("rungs_equal_plan_and_part_sizes") or {}).get("pass") if isinstance(stored, dict) else None
    info["law_json_rungs_check"] = stored_chk
    info["law_json_rungs_check_agrees"] = None if mine_check is None or not isinstance(stored_chk, bool) else bool(stored_chk == mine_check)
    s0 = os.path.join(values_dir, "stage0.json")
    rj = os.path.join(values_dir, "rungs.json")
    sel = None
    if os.path.exists(s0):
        try:
            sel = stage0_rule(json.load(open(s0)))
        except (ValueError, OSError):
            sel = None
    info["stage0_rule_applied"] = sel
    eq = None
    if sel is not None and os.path.exists(rj):
        try:
            r = json.load(open(rj))
            eq = bool(all(r.get(s, {}).get("rungs") == sel[s]["rungs"] and r.get(s, {}).get("n3_usable") == sel[s]["n3_usable"] for s in ("small", "large"))
                      and r.get("h_law_sides") == sel["h_law_sides"] and r.get("h_range_sides") == sel["h_range_sides"] and r.get("both_sides_empty") == sel["both_sides_empty"])
        except (ValueError, OSError):
            eq = None
    info["stage0_rule_equals_rungs_json"] = eq
    stored_eq = (stored.get("rungs", {}) or {}).get("stage0_selection_equals_rungs_json") if isinstance(stored, dict) else None
    info["law_json_stage0_selection_equals_rungs_json"] = stored_eq
    flags = [info["plan_equals_part_sizes"], info["law_json_plan_agrees"], info["law_json_plan_source_agrees"], info["law_json_rungs_check_agrees"], info["stage0_rule_equals_rungs_json"],
             (None if stored_eq is None or eq is None else bool(stored_eq == eq))]
    info["pass"] = bool(not any(f is False for f in flags))
    return norm(info)


# ------------------------------------------------------------------ independence ------------------------------------------------------------------
ALLOWED_IMPORTS = {"argparse", "ast", "glob", "hashlib", "json", "math", "os", "re", "subprocess", "sys", "tempfile", "time", "traceback", "numpy"}
FORBIDDEN_MODULES = ("analyze_law", "law_report", "ms_lib", "law_plan", "select_rungs", "law_synth")


def imported_names(source):
    names = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            names.add((node.module or "").split(".")[0])
    return names


def is_forbidden(name):
    return name in FORBIDDEN_MODULES or name.startswith("analyze_")


def independence_checks(source=None):
    src = source if source is not None else open(os.path.abspath(__file__)).read()
    names = imported_names(src)
    forbidden = sorted(n for n in names if is_forbidden(n))
    not_allowed = sorted(n for n in names if n not in ALLOWED_IMPORTS)
    return {"imports": sorted(names), "forbidden_found": forbidden, "not_allowed": not_allowed, "pass": bool(not forbidden and not not_allowed)}


# ------------------------------------------------------------------ run ------------------------------------------------------------------
def read_json(path, what):
    if not os.path.exists(path):
        raise InputError(f"{what} not found: {path}")
    try:
        return json.load(open(path))
    except ValueError as e:
        raise InputError(f"{what} cannot be read: {path}: {e}")


def run_compare(a, tol=TOL):
    """a: namespace with eval_dir, law_json, longer_json, vl4_dir, values_dir, rungs, n3_rungs -> (report, V, parts)"""
    stored = read_json(a.law_json, "law json")
    longer = read_json(a.longer_json, "longer json")
    frame0_path = getattr(a, "frame0_json", None) or os.path.join(a.values_dir, "pairs_frame0.json")
    frame0 = read_frame0(frame0_path)
    parts = read_parts(a.eval_dir)
    plan = plan_of(a.rungs, a.n3_rungs, a.values_dir)
    V, rungs = recompute(parts, longer, a.vl4_dir, plan, frame0)
    rep = compare(V, norm(stored), tol)
    rep["config_checks"] = config_checks(stored)
    rep["independence"] = independence_checks()
    rep["rungs_check"] = rungs_check(rungs, stored, plan, parts, a.values_dir)
    h = V["hypotheses"]
    rep["headline"] = {"h_law": h["h_law"]["mark"], "h_law_variant_d_n1": h["h_law"]["variant_d_n1"]["mark"], "h_range": h["h_range"]["mark"], "h_motion": h["h_motion"]["mark"], "h_motion_variant": h["h_motion"]["variant_vneg_pass_rungs_only"]["mark"],
                       "h_e1": V["ends2"]["h_e1"]["mark"], "h_e2": V["ends2"]["h_e2"]["mark"], "h_e3": V["ends2"]["h_e3"]["mark"], "h_e3_variant_all_final": V["ends2"]["h_e3"]["variant_all_final_rungs"]["mark"],
                       "rungs_final": rungs["final"], "rungs_n3": rungs["n3"]}
    c = rep["counts"]
    rep["pass"] = bool(c["over_tolerance"] == 0 and c["missing_in_json"] == 0 and c["missing_in_recompute"] == 0 and c["recomputed"] > 0 and all(x["pass"] for x in rep["config_checks"]) and rep["independence"]["pass"])
    rep["inputs"] = {"law_json": {"path": os.path.abspath(a.law_json), "sha256": sha256_file(a.law_json)}, "longer_json": {"path": os.path.abspath(a.longer_json), "sha256": sha256_file(a.longer_json)},
                     "parts": {p.name: {"file": p.base, "sha256": p.sha256} for p in parts},
                     "frame0_json": ({"path": os.path.abspath(frame0_path), "sha256": sha256_file(frame0_path)} if os.path.exists(frame0_path) else None),
                     "vl4": {gpu: ({"file": fn, "sha256": sha256_file(os.path.join(a.vl4_dir, fn))} if os.path.exists(os.path.join(a.vl4_dir, fn)) else None) for gpu, fn in GPU_VL4_FILES.items()}}
    return rep, V, parts


def write_json_atomic(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump(norm(obj), f, indent=1, allow_nan=False)
    os.replace(path + ".tmp", path)


class OneLineParser(argparse.ArgumentParser):
    """a wrong command line ends with exit code 2 and one line on stderr (spec 15), not with the usage text"""

    def error(self, message):
        self.exit(2, f"{self.prog}: error: {one_line(message)}\n")


def main(argv=None):
    """the run: reads, recomputes, compares, writes <values_dir>/law_recompute.json. -> 0 when pass, 1 when a leaf differs or is only on one side. An input error is raised as InputError (cli() turns it into exit code 2)"""
    ap = OneLineParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--law_json", default=None)
    ap.add_argument("--eval_dir", default=D_EVAL)
    ap.add_argument("--values_dir", default=D_VALUES)
    ap.add_argument("--longer_json", default=D_LONGER)
    ap.add_argument("--vl4_dir", default=D_VL4)
    ap.add_argument("--train_dir", default=D_TRAIN)
    ap.add_argument("--frame0_json", default=None, help="pairs_frame0.json (default <values_dir>/pairs_frame0.json, spec 1.3, C32)")
    ap.add_argument("--rungs", default=None)
    ap.add_argument("--n3_rungs", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    a.law_json = a.law_json or os.path.join(a.values_dir, "law.json")
    out = a.out or os.path.join(a.values_dir, "law_recompute.json")
    t0 = time.time()
    rep, V, parts = run_compare(a)
    rep.update({"made_utc": now_utc(), "script": os.path.abspath(__file__), "script_sha256": sha256_file(os.path.abspath(__file__)), "elapsed_s": round(time.time() - t0, 1)})
    write_json_atomic(out, rep)
    c = rep["counts"]
    print(f"recompute_law_independent: {c['recomputed']} leaves recomputed, {c['matched']} equal those of law.json, {c['over_tolerance']} over {TOL:g}, {c['missing_in_json']} only here, {c['missing_in_recompute']} only in law.json; "
          f"largest difference {rep['largest_abs_diff']['value']:.2e}; config {all(x['pass'] for x in rep['config_checks'])}; independence {rep['independence']['pass']}; pass {rep['pass']}; written {out}")
    return 0 if rep["pass"] else 1


def cli(argv=None):
    """the program: main() with the exit code 2 for every input error and every unexpected error, and one line on stderr in each case, no traceback (spec 15).
    LAW_RECOMPUTE_TRACEBACK=1 prints the traceback of an unexpected error as well (for a bug of this program, not for an input)."""
    try:
        return main(argv)
    except InputError as e:
        print(f"input error: {one_line(e)}", file=sys.stderr)
        return 2
    except Exception as e:
        if os.environ.get("LAW_RECOMPUTE_TRACEBACK"):
            traceback.print_exc()
        print(f"error: {type(e).__name__}: {one_line(e)}", file=sys.stderr)
        return 2


# ------------------------------------------------------------------ the generator of fake parts (own code, for the selftest) ------------------------------------------------------------------
def nnn_of(size):
    return int(round(area(size) * 100))


def gen_real(size, kind, n, noisy):
    """px/real of a (size, kind): the same array in every part (spec 14.2 item 1: 10 * NNN everywhere, or noisy around it)"""
    if not noisy:
        return np.full((n, 13), 10.0 * nnn_of(size))
    rng = np.random.default_rng([11, SIZE_ORDER.index(size), {"n1": 1, "n3": 2, "old": 3}[kind]])
    return np.rint(10.0 * nnn_of(size) * rng.uniform(0.6, 1.3, (n, 13)))


def gen_R(arr, which="R"):
    n = arr.shape[0]
    return float(arr[:, 1:13].sum()) / n if which == "R" else float(arr[:, 5:13].sum()) / n


def gen_geo(arm, cond, size, reals):
    """sign and distance the generator uses (written separately from geometry() and distance() of the recompute)"""
    lo, hi = ARM_EDGES[arm]
    kind = COND_KIND[cond]
    k0 = COND_KIND[START0_OF[cond]]
    a = area(size)
    if a < area(lo):
        sgn, edge = 1, lo
    elif a > area(hi):
        sgn, edge = -1, hi
    else:
        dl = abs(math.log(gen_R(reals[(k0, size)]) / gen_R(reals[(k0, lo)])))
        dh = abs(math.log(gen_R(reals[(k0, size)]) / gen_R(reals[(k0, hi)])))
        sgn, edge = (1, lo) if dl <= dh else (-1, hi)
    which = "R" if COND_START[cond] == 0 else "R4"
    re_ = reals[(kind, edge)] if (kind, edge) in reals else reals[("old", edge)]
    return sgn, abs(math.log(gen_R(reals[(kind, size)], which) / gen_R(re_, which)))


def fake_parts(dst, final, n3, tfn, efn=None, gshift=None, n=100, noisy=True, recon_hook=None, gpus=None, drop=(), arms=None, torch_name="2.3.0+cu121", roll_hook=None, z1_hook=None, real_hook=None, copy_hook=None, epochs_override=None):
    """write fake parts into dst (own generator, spec 14.2). tfn(arm, sd, epoch, cond, size) -> (t_roll, t_one): the pull share u of the label (rollout and one step), so that roll = recon * exp(sgn * (t * d + shift) ) at the steps 1..12.
    For the size a080 of the nine part tfn gives the log ratios L literally. efn(arm, sd, epoch, cond, size) -> E (E1). gshift(arm, sd, epoch, cond, size) -> extra g added to the rollout. Returns the list of written file names."""
    os.makedirs(dst, exist_ok=True)
    gpus = gpus or {"all9": "NVIDIA GeForce RTX 3090 Ti", "mid4L": "NVIDIA GeForce RTX 3090", "ind": "NVIDIA GeForce RTX 3090 Ti", "ends2": "NVIDIA GeForce RTX 3090"}
    efn = efn or (lambda arm, sd, ep, cond, size: 0.5)
    gshift = gshift or (lambda arm, sd, ep, cond, size: 0.0)
    reals = {}
    for s in list(final) + BASELINE:
        reals[("n1", s)] = gen_real(s, "n1", n, noisy)
    for s in list(n3) + BASELINE:
        reals[("n3", s)] = gen_real(s, "n3", n, noisy)
    for s in NINE:
        reals[("old", s)] = gen_real(s, "old", n, noisy)
    if real_hook is not None:
        reals = {k: real_hook(k[0], k[1], v) for k, v in reals.items()}
    plan = []
    for arm in (arms or list(ARM_CONDS)):
        for sd in SEEDS[arm]:
            for cond in ARM_CONDS[arm] + (["nine"] if arm == "ends2" else []):
                if cond == "ln3" and not n3:
                    continue
                plan.append((arm, sd, cond))
    written = []
    for arm, sd, cond in plan:
        name = f"{arm}_s{sd}_{cond}"
        if name in drop:
            continue
        kind, start = COND_KIND[cond], COND_START[cond]
        sizes = list(final) if cond in ("ln1", "ln1s4") else list(n3) if cond == "ln3" else list(BASELINE) if cond.startswith("bn") else list(NINE)
        epochs = ([15] + E2630 if (arm == "ends2" and cond == "nine") else EPOCHS[arm][cond])
        if epochs_override and (arm, cond) in epochs_override:
            epochs = epochs_override[(arm, cond)]
        rng = np.random.default_rng([13, sd, sum(map(ord, name))])
        out = {}
        for size in sizes:
            real = reals[(kind, size)]
            recon = np.rint(real * (1.0 + 0.04 * rng.standard_normal(real.shape))) if True else real.copy()
            if recon_hook is not None:
                recon = recon_hook(name, size, recon)
            copy = np.full((n, 13), 4.0) if not noisy else rng.uniform(0.1, 0.7, (n, 13))
            copy[:, 0] = np.nan
            if copy_hook is not None:
                copy = copy_hook(name, size, copy)
            out[f"{size}/kf"] = np.full(n, 13)
            out[f"{size}/names"] = np.array([f"episode_{i:05d}.mp4" for i in range(n)])
            out[f"{size}/px/real"] = real
            out[f"{size}/px/recon"] = recon
            out[f"{size}/z1/copy"] = copy
            if cond == "nine":
                d026 = abs(math.log(gen_R(reals[("old", size)]) / gen_R(reals[("old", "a026")])))
                d248 = abs(math.log(gen_R(reals[("old", size)]) / gen_R(reals[("old", "a248")])))
            else:
                sgn, d = gen_geo(arm, cond, size, reals)
            for ep in epochs:
                lab = f"{arm}_s{sd}_e{ep}"
                tr, to = tfn(arm, sd, ep, cond, size)
                if cond == "nine":
                    if size == "a080":
                        lr_, lo_ = tr, to
                    else:
                        low = area(size) < 0.80
                        lr_, lo_ = (-tr * d026, -to * d026) if low else (tr * d248, to * d248)
                else:
                    sh = gshift(arm, sd, ep, cond, size)
                    lr_, lo_ = sgn * (tr * d + sh), sgn * (to * d)
                roll = recon * math.exp(lr_)
                roll[:, 0] = recon[:, 0]
                if roll_hook is not None:
                    roll = roll_hook(name, size, lab, roll)
                if start == 4:
                    roll[:, :5] = np.nan
                one = recon * math.exp(lo_)
                one[:, 0] = np.nan
                E = efn(arm, sd, ep, cond, size)
                z1 = E * copy * (1.0 if not noisy else np.exp(0.05 * rng.standard_normal(copy.shape)))
                if z1_hook is not None:
                    z1 = z1_hook(name, size, lab, z1)
                out[f"{size}/px/{lab}"] = roll
                out[f"{size}/ahead1/{lab}"] = one
                out[f"{size}/z1/{lab}"] = z1
        meta = {"models": {f"{arm}_s{sd}_e{ep}": [f"fake_{arm}_s{sd}", ep] for ep in epochs}, "sizes": sizes, "gpu_name": gpus[arm], "torch": torch_name,
                "script": "cloth_size_eval2.py" if cond == "nine" else "cloth_size_eval3.py", "script_sha256": "0" * 64}
        if cond != "nine":
            meta.update({"start_step": start, "splits": {s: f"{s}_test_{'n3' if kind == 'n3' else 'n1'}" for s in sizes}, "root": "/fake", "split_fmt": "{size}_test_n1", "metadata_sha256": {s: "0" * 64 for s in sizes}, "imported_scripts": {}})
        out["meta"] = np.array(json.dumps(meta))
        np.savez(os.path.join(dst, f"part_{name}.npz"), **out)
        written.append(f"part_{name}.npz")
    return written


def fake_inputs(dst, e1_all9=0.5):
    """the small json inputs of the analysis: longer.json (columns of all9 at the three in-range sizes, the places of the runs, the epoch-15 gap), the two VL4 records and the places of ends2"""
    os.makedirs(dst, exist_ok=True)
    bd = lambda v: {"value": v, "lo": v - 0.01, "hi": v + 0.01, "nan_draws": 0}
    cols = {}
    for sd in SEEDS["all9"]:
        for ep in E2630:
            cols[f"all9_s{sd}_e{ep}"] = {s: {"P_roll": bd(1.0 + 0.01 * sd), "P_1": bd(1.0 - 0.01 * sd), "E1": bd(e1_all9 + 0.001 * ep)} for s in BASELINE}
    place = {"where": "fake run", "gpu_name": "NVIDIA L4", "torch": "2.14.1+cu130", "precision": {"tf32": True, "bf16_autocast": True}}
    runs = {k: dict(place) for k in ("all9_s1", "all9_s2", "mid4_s0", "mid4_s1", "mid4_s2", "mid4_s3")}
    ind_only = {str(i): dict(place) for i in range(3)}
    ind_only["2"]["gpu_name"] = None
    ref15 = {"seeds": [0, 1, 2], "cells": {s: {"metrics": {"E1": {"arm": 0.45 + 0.01 * i, "all9": 0.44, "gap": 0.01}}} for i, s in enumerate(NINE)}}
    longer = {"columns": cols, "training_place": {"runs": runs, "first_version_arms": {"ind_only": ind_only}, "original_checkpoints": {}}, "gaps": {"untrained_gap": {"ref": {"ep15": ref15}}}}
    paths = {"longer": os.path.join(dst, "longer.json"), "vl4_dir": os.path.join(dst, "vl4"), "train_dir": os.path.join(dst, "train")}
    json.dump(longer, open(paths["longer"], "w"))
    os.makedirs(paths["vl4_dir"], exist_ok=True)
    os.makedirs(paths["train_dir"], exist_ok=True)
    json.dump({"pass": True, "largest_abs_diff_of_the_condition_measures": {"diff": 2.8e-4, "cell": "x"}}, open(os.path.join(paths["vl4_dir"], "vl4.json"), "w"))
    json.dump({"pass": True, "largest_abs_diff_of_the_condition_measures": {"diff": 2.4e-7, "cell": "y"}}, open(os.path.join(paths["vl4_dir"], "vl4_gpu1.json"), "w"))
    for sd in SEEDS["ends2"]:
        json.dump({"training_gpu": {"name": "NVIDIA GeForce RTX 3090" if sd == 2 else "NVIDIA GeForce RTX 3090 Ti"}, "software": {"torch": "2.3.0+cu121"}, "precision": {"tf32": True, "bf16_autocast": True}},
                  open(os.path.join(paths["train_dir"], f"place_ends2_s{sd}.json"), "w"))
    return paths


def random_t(arm, sd, ep, cond, size, salt=0):
    """a pull share in [0, 1.1] that depends on everything, for the scenarios"""
    r = np.random.default_rng([5, salt, sd, ep, sum(map(ord, arm + cond + size))])
    return float(r.uniform(0.0, 1.1)), float(r.uniform(0.0, 0.5))


def delta0_flag(abs_value, diff):
    """the flag of spec 8: strictly larger than 0.10 times |difference|"""
    if abs_value is None or diff is None:
        return None
    return bool(abs_value > DELTA0_SHARE * abs(diff))


def bump(band_, key, delta=1e-6):
    """add delta to a number of a stored band (a helper of the mutated copies of the selftest)"""
    band_[key] = band_[key] + delta


def strip_variant(s):
    """a law.json of the version before v2.3: no variant_d_n1 in the ln3 and bn3 rows, no classes_variant_d_n1, no variant_d_n1 in h_law"""
    for cond in ("ln3", "bn3"):
        for rw in s["rows"]["all9"][cond].values():
            rw.pop("variant_d_n1", None)
    s.pop("classes_variant_d_n1", None)
    s["hypotheses"]["h_law"].pop("variant_d_n1", None)


def variant_mutations():
    """mutated copies of law.json that change, remove or add a leaf of the variant of choice C16: name -> function that changes a stored dict in place"""
    vr = lambda s: s["rows"]["all9"]["ln3"]["a020"]["variant_d_n1"]
    cl = lambda s: s["classes_variant_d_n1"]["ln3"]["a020"]["roll"]

    def flip_part(s):
        ps = s["hypotheses"]["h_law"]["variant_d_n1"]["per_side"]
        k = next(iter(ps))
        ps[k]["true_part"] = not ps[k]["true_part"]

    def drop_ln3_variants(s):
        for rw in s["rows"]["all9"]["ln3"].values():
            rw.pop("variant_d_n1")
    return {"a variant u_roll of a seed + 1e-6": lambda s: bump(vr(s)["seeds"]["1"]["u_roll"], "value"),
            "a variant u_one interval end of a label + 1e-6": lambda s: bump(vr(s)["labels"]["all9_s1_e26"]["u_one"], "hi"),
            "a variant u_roll of the arm made null": lambda s: vr(s)["arm"]["u_roll"].__setitem__("value", None),
            "the variant d of a ladder row + 1e-6": lambda s: bump(vr(s), "d"),
            "the variant d of a baseline row (bn3 ind) + 1e-6": lambda s: bump(s["rows"]["all9"]["bn3"]["ind"]["variant_d_n1"], "d"),
            "a class of classes_variant_d_n1": lambda s: cl(s).__setitem__("class", "kept" if cl(s)["class"] != "kept" else "clamped"),
            "a value of classes_variant_d_n1 + 1e-6": lambda s: cl(s)["values"].__setitem__(0, cl(s)["values"][0] + 1e-6),
            "a seed band of classes_variant_d_n1 + 1e-6": lambda s: bump(s["classes_variant_d_n1"]["ln3"]["a350"]["one"]["seed_bands"]["2"], "lo"),
            "a boolean of classes_variant_d_n1 flipped": lambda s: cl(s).__setitem__("all_finite", not cl(s)["all_finite"]),
            "the mark of h_law.variant_d_n1": lambda s: s["hypotheses"]["h_law"]["variant_d_n1"].__setitem__("mark", "true" if s["hypotheses"]["h_law"]["variant_d_n1"]["mark"] != "true" else "false"),
            "true_condition of h_law.variant_d_n1 flipped": lambda s: s["hypotheses"]["h_law"]["variant_d_n1"].__setitem__("true_condition", not s["hypotheses"]["h_law"]["variant_d_n1"]["true_condition"]),
            "true_part of a side of h_law.variant_d_n1 flipped": flip_part,
            "a key added in a variant row": lambda s: vr(s).__setitem__("extra", 1.0),
            "a key added in classes_variant_d_n1": lambda s: s["classes_variant_d_n1"]["ln3"].__setitem__("a999", {"roll": {"class": "kept"}}),
            "variant_d_n1 removed from one row (bn3 ind)": lambda s: s["rows"]["all9"]["bn3"]["ind"].pop("variant_d_n1"),
            "variant_d_n1 removed from the ln3 rows": drop_ln3_variants,
            "classes_variant_d_n1 removed": lambda s: s.pop("classes_variant_d_n1"),
            "variant_d_n1 removed from h_law": lambda s: s["hypotheses"]["h_law"].pop("variant_d_n1")}


# ------------------------------------------------------------------ checks of the clarifications of spec v2.4 ------------------------------------------------------------------
def rewrite_meta_sizes(path, fn):
    """rewrite the list of sizes in the meta of one part, the arrays stay (a helper of the selftest)"""
    z = np.load(path)
    arrs = {k: z[k] for k in z.files}
    z.close()
    meta = json.loads(str(arrs["meta"]))
    meta["sizes"] = fn(list(meta["sizes"]))
    arrs["meta"] = np.array(json.dumps(meta))
    np.savez(path, **arrs)


def nan_hook(kind_, size_, step):
    """a real_hook of fake_parts: one NaN in px/real of the cell (kind_, size_) at the model step `step` (episode 2)"""
    def hook(kind, size, arr):
        if kind == kind_ and size == size_:
            arr = arr.copy()
            arr[2, step] = np.nan
        return arr
    return hook


NO_LN1_PARTS = ("all9_s1_ln1", "all9_s2_ln1", "mid4L_s0_ln1", "mid4L_s1_ln1", "mid4L_s2_ln1", "mid4L_s3_ln1", "ind_s0_ln1", "ind_s1_ln1", "ind_s2_ln1", "ends2_s1_ln1", "ends2_s2_ln1")


def v24_checks(check, tmp, impl):
    """checks of the corner cases that spec v2.4 clarifies, on fake parts of this file's generator.
    1.2: rungs.n3 is [] without an ln3 part (the n3 of the plan is not used, also without an ln1 part). 3.1: a reference entry that is there with an R that is not finite gives a NaN d of its own kind
    (no fall back to the kind old), R_s and R4_s are the R and R4 of the reference also when the side cannot be decided. 8: an n3 size without an n1 row keeps its key with null bands.
    11.2 with C25: the variant d is the d of the n1 row, null when that row does not exist.
    impl is the module that is tested: this module in the selftest, an older copy of the script when these checks are tried on it. Its read_parts, recompute, run_compare, InputError and NULL_BAND are used."""
    NB = impl.NULL_BAND
    inp = fake_inputs(os.path.join(tmp, "v24_in"))
    longer = json.load(open(inp["longer"]))
    final4 = ["a020", "a015", "a010", "a350"]
    plan4 = {"rungs": list(final4), "n3": ["a020", "a350"], "source": "LAW_RUNGS"}
    nb_cell = {"seeds": {"1": NB, "2": NB}, "arm": NB}
    scen = []

    def ok_of(fn):
        try:
            return bool(fn())
        except Exception as e:
            print("    exception in a check:", repr(e)[:200], flush=True)
            return False

    def t_c(arm, sd, ep, cond, size):
        return 0.3, 0.1

    def t_v(arm, sd, ep, cond, size):
        return (0.6, 0.1) if arm == "ind" else (0.3, 0.1)

    def shift(arm, sd, ep, cond, size):
        return 0.05 if cond in ("ln3", "bn3") else 0.0

    def make(name, final, n3, tfn, **kw):
        d_ = os.path.join(tmp, "v24_" + name)
        fake_parts(os.path.join(d_, "eval"), final, n3, tfn, **kw)
        return d_

    def run(d_, plan=None):
        try:
            V_, rg_ = impl.recompute(impl.read_parts(os.path.join(d_, "eval")), longer, inp["vl4_dir"], plan)
        except Exception as e:
            print("    exception in a recompute:", repr(e)[:200], flush=True)
            return None, None
        scen.append((os.path.basename(d_)[4:], V_))
        return V_, rg_

    def sg(V_, c, s, sd):
        return V_["rows"]["all9"][c][s]["seeds"][str(sd)]["g_roll"]["value"]

    def arm_diff(V_, c3, c1, s):
        return float(np.mean([sg(V_, c3, s, sd) - sg(V_, c1, s, sd) for sd in SEEDS["all9"]]))
    d500 = math.log(500 / 248.0)
    # ---- control: every n3 size is a rung of the ln1 rows
    V0, rg0 = run(make("norm", final4, ["a020", "a350"], t_c, noisy=False, gshift=shift, arms=["all9", "ind", "ends2"]))
    check("c24: control, every n3 size is a rung of the ln1 rows: the key list of n3_minus_n1 is rungs.n3 plus the baseline sizes and every cell is 0.05",
          ok_of(lambda: list(V0["conditions"]["n3_minus_n1"]) == ["a020", "a350"] + BASELINE and all(abs(c["arm"]["value"] - 0.05) < 1e-12 and abs(c["seeds"]["2"]["value"] - 0.05) < 1e-12 for c in V0["conditions"]["n3_minus_n1"].values())))
    # ---- spec 8: an n3 size without an n1 row
    n3x = ["a020", "a350", "a500"]
    V1, rg1 = run(make("null_hand", final4, n3x, t_c, noisy=False, gshift=shift, arms=["all9", "ind", "ends2"]))
    check("c24: null block, hand input (spec 8): a500 is in the ln3 parts and not in the ln1 parts, so rungs.n3 is a020 a350 a500 and rungs.final has no a500. n3_minus_n1 keeps the key a500 with null bands for seed 1, seed 2 and the arm, the other cells are 0.05, the key list is rungs.n3 plus the baseline sizes",
          ok_of(lambda: rg1["final"] == final4 and rg1["n3"] == n3x and list(V1["conditions"]["n3_minus_n1"]) == n3x + BASELINE and V1["conditions"]["n3_minus_n1"]["a500"] == nb_cell
                and all(abs(V1["conditions"]["n3_minus_n1"][s]["arm"]["value"] - 0.05) < 1e-12 for s in ["a020", "a350"] + BASELINE)))
    r500 = lambda: V1["rows"]["all9"]["ln3"]["a500"]
    check("c24: null block: the ln3 row of a500 keeps its own data (d from the n3 Real, u_roll = 0.3 + 0.05 / d, class partial, one step kept). Its variant d is null, its variant u bands and variant classes are null (C25, there is no n1 row)",
          ok_of(lambda: abs(r500()["d"] - d500) < 1e-12 and abs(r500()["arm"]["u_roll"]["value"] - (0.3 + 0.05 / d500)) < 1e-12 and V1["classes"]["ln3"]["a500"]["roll"]["class"] == "partial" and V1["classes"]["ln3"]["a500"]["one"]["class"] == "kept"
                and r500()["variant_d_n1"]["d"] is None and r500()["variant_d_n1"]["arm"]["u_roll"] == NB and r500()["variant_d_n1"]["arm"]["u_one"] == NB
                and all(b == NB for x in r500()["variant_d_n1"]["labels"].values() for b in x.values()) and all(b == NB for x in r500()["variant_d_n1"]["seeds"].values() for b in x.values())
                and V1["classes_variant_d_n1"]["ln3"]["a500"]["roll"]["class"] == "undetermined" and V1["classes_variant_d_n1"]["ln3"]["a500"]["roll"]["values"] == [None] * 10))
    check("c24: null block: the delta0 cell of a500 has null bands, no valid pair, no flags and no n1 part (recon_parts.n1 null, recon_parts.n3 the first ln3 part). The key list of delta0 is rungs.n3 plus the baseline and the cell of a020 has 100 valid pairs (reading of this script, spec 8 does not name delta0)",
          ok_of(lambda: (lambda c: c["delta0"] == NB and c["mean_abs_delta0"] == NB and c["abs_mean_delta0"] is None and c["n_valid_pairs"] == 0 and c["flag_mean_abs"] is None and c["flag_abs_mean"] is None and c["n3_minus_n1_arm"] is None
                         and c["recon_parts"] == {"n1": None, "n3": "part_all9_s1_ln3.npz"})(V1["conditions"]["delta0"]["a500"]) and list(V1["conditions"]["delta0"]) == n3x + BASELINE and V1["conditions"]["delta0"]["a020"]["n_valid_pairs"] == 100))
    n3r = ["a500", "a020", "a350", "a420"]
    V2, rg2 = run(make("null_rand", final4, n3r, random_t, noisy=True))
    check("c24: null block, fake parts of the generator with noise: two n3 sizes without an n1 row (a500 first in the list, a420 last) have null cells. The cell of every other size is the mean over the seeds of the g_roll seed values of ln3 minus ln1 (bn3 minus bn1 for the baseline). The key order is rungs.n3 and then the baseline",
          ok_of(lambda: rg2["n3"] == n3r and list(V2["conditions"]["n3_minus_n1"]) == n3r + BASELINE and V2["conditions"]["n3_minus_n1"]["a500"] == nb_cell and V2["conditions"]["n3_minus_n1"]["a420"] == nb_cell
                and all(abs(V2["conditions"]["n3_minus_n1"][s]["arm"]["value"] - arm_diff(V2, "ln3", "ln1", s)) < 1e-12 and abs(V2["conditions"]["n3_minus_n1"][s]["seeds"]["1"]["value"] - (sg(V2, "ln3", s, 1) - sg(V2, "ln1", s, 1))) < 1e-12 for s in ("a020", "a350"))
                and all(abs(V2["conditions"]["n3_minus_n1"][s]["arm"]["value"] - arm_diff(V2, "bn3", "bn1", s)) < 1e-12 for s in BASELINE) and all(fin(V2["conditions"]["n3_minus_n1"][s]["arm"]["lo"]) for s in ("a020", "a350"))))
    # ---- 11.2 with C25: the n1 reference table has the size (the ln1s4 parts list it) but there is no n1 row
    final5 = final4 + ["a500"]
    d3 = make("n3_in_s4", final5, n3x, t_c, noisy=False, gshift=shift, arms=["all9", "ind", "ends2"])
    for pth in sorted(glob.glob(os.path.join(d3, "eval", "part_*_ln1.npz"))):
        rewrite_meta_sizes(pth, lambda sz: [x for x in sz if x != "a500"])
    V3, rg3 = run(d3)
    r3 = lambda: V3["rows"]["all9"]["ln3"]["a500"]
    check("c24: variant d without an n1 row (C25): a500 is in the ln1s4 parts (the n1 reference table has it) and in the ln3 parts, not in the ln1 parts, so there is no ln1 row of a500. The variant d of the ln3 row is null, its variant u bands and variant class are null, the ln3 row keeps its own d",
          ok_of(lambda: rg3["final"] == final4 and rg3["n3"] == n3x and "a500" not in V3["rows"]["all9"]["ln1"] and V3["reference"]["n1"]["a500"]["part"] == "part_all9_s1_ln1s4.npz" and fin(V3["reference"]["n1"]["a500"]["R"])
                and r3()["variant_d_n1"]["d"] is None and r3()["variant_d_n1"]["arm"]["u_roll"] == NB and r3()["variant_d_n1"]["seeds"]["1"]["u_one"] == NB and V3["classes_variant_d_n1"]["ln3"]["a500"]["roll"]["class"] == "undetermined"
                and abs(r3()["d"] - d500) < 1e-12))
    check("c24: the same data: the n3_minus_n1 cell of a500 is a null block (key there, null bands) and the delta0 cell has no valid pair",
          ok_of(lambda: V3["conditions"]["n3_minus_n1"]["a500"] == nb_cell and list(V3["conditions"]["n3_minus_n1"]) == n3x + BASELINE and V3["conditions"]["delta0"]["a500"]["n_valid_pairs"] == 0))
    # ---- 1.2: a size that an ln3 part lists in its meta without arrays (the scenario size_extra of the lead)
    d4 = make("meta_extra", final4, ["a020", "a350"], random_t, noisy=True)
    rewrite_meta_sizes(os.path.join(d4, "eval", "part_all9_s1_ln3.npz"), lambda sz: sz + ["a500"])
    V4, rg4 = run(d4)
    check("c24: an ln3 part lists a500 in its meta without arrays (scenario size_extra): rungs.n3 has a500, the ln3 row of a500 is a null row, n3_minus_n1 and delta0 keep the key a500 (null bands), the key list is rungs.n3 plus the baseline",
          ok_of(lambda: rg4["n3"] == ["a020", "a350", "a500"] and V4["rows"]["all9"]["ln3"]["a500"]["arm"]["u_roll"] == NB and V4["rows"]["all9"]["ln3"]["a500"]["d"] is None
                and V4["conditions"]["n3_minus_n1"]["a500"] == nb_cell and list(V4["conditions"]["n3_minus_n1"]) == ["a020", "a350", "a500"] + BASELINE and list(V4["conditions"]["delta0"]) == ["a020", "a350", "a500"] + BASELINE))
    # ---- 3.1: NaN in px/real of the in-range size ind in the kind n1 (at the model step 4, so R is NaN and R4 is finite)
    V5, rg5 = run(make("nan_ind", final4, ["a020", "a350"], t_c, noisy=False, gshift=shift, real_hook=nan_hook("n1", "ind", 4)))
    check("c24: NaN in px/real of ind in the kind n1 (spec 3.1), reference: R of n1 ind is null, R4 is 80 * 100 (the NaN is at step 4), the kind old still has a finite R of ind (120 * 100)",
          ok_of(lambda: V5["reference"]["n1"]["ind"]["R"] is None and abs(V5["reference"]["n1"]["ind"]["R4"] - 80.0 * nnn_of("ind")) < 1e-9 and abs(V5["reference"]["old"]["ind"]["R"] - 120.0 * nnn_of("ind")) < 1e-9))
    rowi = lambda r: V5["rows"]["ind"]["ln1"][r]
    check("c24: NaN in n1 ind: the rows of the arm ind (end ind, kind n1) have d null, R_edge null and R_edge_kind n1 (no fall back to the kind old), R_s finite and a null u band. V-neg has a null band and a null pass for every rung",
          ok_of(lambda: all(rowi(r)["edge"] == "ind" and rowi(r)["d"] is None and rowi(r)["R_edge"] is None and rowi(r)["R_edge_kind"] == "n1" and abs(rowi(r)["R_s"] - 120.0 * nnn_of(r)) < 1e-9 and rowi(r)["arm"]["u_roll"] == NB and V5["vneg"][r] == {"u_ind": NB, "pass": None} for r in final4)))
    check("c24: NaN in n1 ind: other cells are not touched. mid4L takes its end from the kind old (d = ln 3 at a020), the all9 ladder has a finite d, the n3 baseline row of ind has end a248, side large and d = ln 2.48 from the n3 Real",
          ok_of(lambda: V5["rows"]["mid4L"]["ln1"]["a020"]["R_edge_kind"] == "old" and abs(V5["rows"]["mid4L"]["ln1"]["a020"]["d"] - math.log(3.0)) < 1e-12 and all(fin(V5["rows"]["all9"]["ln1"][r]["d"]) for r in final4)
                and V5["rows"]["all9"]["bn3"]["ind"]["edge"] == "a248" and V5["rows"]["all9"]["bn3"]["ind"]["side"] == "large" and abs(V5["rows"]["all9"]["bn3"]["ind"]["d"] - math.log(2.48)) < 1e-12))
    bi = lambda: V5["rows"]["all9"]["bn1"]["ind"]
    check("c24: NaN in n1 ind: the in-range row bn1 ind cannot decide its side. side, edge, sgn, d, R_s, R_edge and R_edge_kind are null, inside_range stays true, the u band is null",
          ok_of(lambda: bi()["side"] is None and bi()["edge"] is None and bi()["sgn"] is None and bi()["inside_range"] is True and bi()["d"] is None and bi()["R_s"] is None and bi()["R_edge"] is None and bi()["R_edge_kind"] is None and bi()["arm"]["u_roll"] == NB))
    b4 = lambda: V5["rows"]["all9"]["bn1s4"]["ind"]
    check("c24: NaN in n1 ind: R4_s of bn1s4 ind is the finite R4 of the reference (80 * 100) although the side cannot be decided (spec 3.1). side, d4, R4_edge and R4_edge_kind are null",
          ok_of(lambda: abs(b4()["R4_s"] - 80.0 * nnn_of("ind")) < 1e-9 and b4()["side"] is None and b4()["d4"] is None and b4()["R4_edge"] is None and b4()["R4_edge_kind"] is None and b4()["arm"]["u_roll"] == NB))
    b3 = lambda: V5["rows"]["all9"]["bn3"]["ind"]
    check("c24: NaN in n1 ind: the variant d of bn3 ind is null (the bn1 row has no d) and the variant u band is null, while the main u of the bn3 row is finite (C25)",
          ok_of(lambda: b3()["variant_d_n1"]["d"] is None and b3()["variant_d_n1"]["arm"]["u_roll"] == NB and fin(b3()["arm"]["u_roll"]["value"]) and abs(b3()["arm"]["u_roll"]["value"] - (0.3 + 0.05 / math.log(2.48))) < 1e-12))
    # NaN in the n1 R of an end of all9 and ends2
    V6, rg6 = run(make("nan_a026", final4, ["a020", "a350"], t_v, noisy=False, gshift=shift, real_hook=nan_hook("n1", "a026", 4)))
    check("c24: NaN in px/real of the end a026 in the kind n1: the small rungs of all9 and ends2 have d null, R_edge null and R_edge_kind n1 (no fall back to the kind old, which has a finite R of a026). The large rung keeps its d and its kind n1",
          ok_of(lambda: V6["reference"]["n1"]["a026"]["R"] is None and fin(V6["reference"]["old"]["a026"]["R"]) and all(V6["rows"][a]["ln1"][r]["edge"] == "a026" and V6["rows"][a]["ln1"][r]["d"] is None and V6["rows"][a]["ln1"][r]["R_edge"] is None and V6["rows"][a]["ln1"][r]["R_edge_kind"] == "n1" for a in ("all9", "ends2") for r in ("a020", "a015", "a010"))
                and abs(V6["rows"]["all9"]["ln1"]["a350"]["d"] - math.log(350 / 248.0)) < 1e-12 and V6["rows"]["all9"]["ln1"]["a350"]["R_edge_kind"] == "n1"))
    check("c24: NaN in n1 a026: R_s and R4_s are the R and R4 of the reference although the side cannot be decided. bn1 ind and bn1 a248 have side null and R_s = 120 * NNN, bn1s4 ind has side null, d4 null and R4_s = 80 * 100, the row of a026 itself has a null R_s",
          ok_of(lambda: all(V6["rows"]["all9"]["bn1"][s]["side"] is None and V6["rows"]["all9"]["bn1"][s]["edge"] is None and V6["rows"]["all9"]["bn1"][s]["sgn"] is None and V6["rows"]["all9"]["bn1"][s]["d"] is None and V6["rows"]["all9"]["bn1"][s]["R_edge"] is None and V6["rows"]["all9"]["bn1"][s]["R_edge_kind"] is None
                             and abs(V6["rows"]["all9"]["bn1"][s]["R_s"] - 120.0 * nnn_of(s)) < 1e-9 for s in ("ind", "a248"))
                and V6["rows"]["all9"]["bn1"]["a026"]["R_s"] is None and V6["rows"]["all9"]["bn1s4"]["ind"]["side"] is None and V6["rows"]["all9"]["bn1s4"]["ind"]["d4"] is None and abs(V6["rows"]["all9"]["bn1s4"]["ind"]["R4_s"] - 80.0 * nnn_of("ind")) < 1e-9
                and abs(V6["rows"]["all9"]["bn1s4"]["a248"]["R4_s"] - 80.0 * nnn_of("a248")) < 1e-9))
    sd6 = lambda sd_: V6["hypotheses"]["sides"][sd_]
    check("c24: NaN in n1 a026 with three used small rungs (V-neg passes, the d of every small rung is null): farthest and nearest are null and range_side is true, H-range has null far, near, g and diff with false flags, H-law has no farthest and no class, H-E3 has a null farthest and null dg. The large side keeps a350 with a finite d",
          ok_of(lambda: sd6("small")["used_rungs"] == ["a020", "a015", "a010"] and sd6("small")["range_side"] is True and len(sd6("small")["d_ln1"]) == 3 and all(v is None for v in sd6("small")["d_ln1"].values()) and sd6("small")["farthest"] is None and sd6("small")["nearest"] is None
                and V6["hypotheses"]["h_range"]["per_side"]["small"] == {"far": None, "near": None, "g_far": {"1": None, "2": None}, "g_near": {"1": None, "2": None}, "diff": {"1": None, "2": None}, "both_diff_ge_gap": False, "both_diff_le_zero": False, "far_class_ln1": None, "far_class_partial_or_clamped": False}
                and V6["hypotheses"]["h_law"]["per_side"]["small"]["farthest"] is None and V6["hypotheses"]["h_law"]["per_side"]["small"]["class_ln1"] is None
                and V6["ends2"]["h_e3"]["per_side"]["small"]["farthest"] is None and V6["ends2"]["h_e3"]["per_side"]["small"]["dg"] == {"1": None, "2": None}
                and sd6("large")["farthest"] == "a350" and fin(sd6("large")["d_ln1"]["a350"])))
    sdn = {"small": {"rungs": ["x", "y"], "vneg_pass": {}, "used_rungs": ["x", "y"], "used": True, "range_side": True, "d_ln1": {"x": None, "y": None}, "farthest": None, "nearest": None}, "large": {"used": False, "range_side": False, "farthest": None, "nearest": None}}
    check("c24: h_range with a null farthest and a null nearest rung does not stop: null g and diff, both flags false, mark undetermined",
          ok_of(lambda: (lambda hr: hr["per_side"]["small"]["g_far"] == {"1": None, "2": None} and hr["per_side"]["small"]["diff"] == {"1": None, "2": None} and hr["per_side"]["small"]["both_diff_ge_gap"] is False and hr["per_side"]["small"]["both_diff_le_zero"] is False and hr["mark"] == "undetermined")(impl.h_range(sdn, {}, {"x": {1: 0.0, 2: 0.0}, "y": {1: 0.1, 2: 0.1}}, False))))
    V7, rg7 = run(make("nan_ind_s7", final4, ["a020", "a350"], t_c, noisy=False, gshift=shift, real_hook=nan_hook("n1", "ind", 7), arms=["all9", "ind"]))
    check("c24: NaN in n1 ind at step 7 (inside R and R4): R and R4 of the reference are null, R_s of bn1 ind and R4_s of bn1s4 ind are null, d4 and R4_edge are null, the rows of the arm ind have d null and R_edge_kind n1",
          ok_of(lambda: V7["reference"]["n1"]["ind"]["R"] is None and V7["reference"]["n1"]["ind"]["R4"] is None and V7["rows"]["all9"]["bn1"]["ind"]["R_s"] is None and V7["rows"]["all9"]["bn1s4"]["ind"]["R4_s"] is None and V7["rows"]["all9"]["bn1s4"]["ind"]["d4"] is None
                and V7["rows"]["all9"]["bn1s4"]["ind"]["R4_edge"] is None and all(V7["rows"]["ind"]["ln1"][r]["d"] is None and V7["rows"]["ind"]["ln1"][r]["R_edge_kind"] == "n1" for r in final4)))
    # ---- 1.2: no ln3 part
    V8, rg8 = run(make("no_ln3", final4, [], t_v, noisy=False, gshift=shift), plan4)
    check("c24: no ln3 part (spec 1.2): rungs.n3 is [] and the n3 of the plan (a020 a350) is not used. There is no ln3 row, no class and no variant class, n3_minus_n1 and delta0 have the baseline sizes only (0.05), H-law has no n3 part (has_n3 false)",
          ok_of(lambda: rg8["n3"] == [] and V8["rungs"]["n3"] == [] and rg8["final"] == final4 and not V8["rows"]["all9"].get("ln3") and not V8["classes"].get("ln3") and not V8["classes_variant_d_n1"].get("ln3")
                and list(V8["conditions"]["n3_minus_n1"]) == BASELINE and list(V8["conditions"]["delta0"]) == BASELINE and all(abs(V8["conditions"]["n3_minus_n1"][s]["arm"]["value"] - 0.05) < 1e-12 for s in BASELINE)
                and len(V8["hypotheses"]["h_law"]["per_side"]) == 2 and all((not ps["has_n3"]) and ps["class_ln3"] is None for ps in V8["hypotheses"]["h_law"]["per_side"].values())))
    d9 = make("no_ln3_no_ln1", final4, [], t_v, noisy=False, gshift=shift, drop=NO_LN1_PARTS)
    V9, rg9 = run(d9, plan4)
    try:
        impl.recompute(impl.read_parts(os.path.join(d9, "eval")), longer, inp["vl4_dir"])
        refused = False
    except impl.InputError:
        refused = True
    except Exception:
        refused = False
    check("c24: neither an ln1 nor an ln3 part (spec 1.2): rungs.final is the list of the plan and rungs.n3 is [], not the n3 of the plan. small and large come from the plan list, n3_minus_n1 and delta0 have the baseline sizes only, and without a plan the run is an input error",
          ok_of(lambda: rg9["final"] == final4 and rg9["n3"] == [] and rg9["small"] == ["a020", "a015", "a010"] and rg9["large"] == ["a350"] and list(V9["conditions"]["n3_minus_n1"]) == BASELINE and list(V9["conditions"]["delta0"]) == BASELINE
                and not V9["rows"]["all9"].get("ln3") and refused))
    # ---- the key list in all of these scenarios
    bad = [nm for nm, V_ in scen if list(V_["conditions"]["n3_minus_n1"]) != list(V_["rungs"]["n3"]) + BASELINE or list(V_["conditions"]["delta0"]) != list(V_["rungs"]["n3"]) + BASELINE]
    check(f"c24: the key list of conditions.n3_minus_n1 and of conditions.delta0 equals rungs.n3 plus the baseline sizes in all {len(scen)} scenarios of these checks ({', '.join(nm for nm, _ in scen)})", not bad and len(scen) == 10)
    # ---- the same corner cases against analyze_law.py (it is run on the fake parts, the recompute is compared with its law.json)
    an = os.path.join(HERE, "analyze_law.py")
    if not os.path.exists(an):
        check("b24: analyze_law.py is there to run on the corner scenarios", False)
        return scen
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", OMP_WAIT_POLICY="PASSIVE")
    rungs_txt, n3_txt = ",".join(final4), "a020,a350"

    def analysed(d_):
        vals = os.path.join(d_, "values")
        cmd = [sys.executable, "-B", an, "--eval_dir", os.path.join(d_, "eval"), "--values_dir", vals, "--out_dir", os.path.join(d_, "out"), "--longer_json", inp["longer"], "--vl4_dir", inp["vl4_dir"],
               "--train_dir", inp["train_dir"], "--rungs", rungs_txt, "--n3_rungs", n3_txt, "--no_figures"]
        r = subprocess.run(cmd, capture_output=True, text=True, env=env)
        law = os.path.join(vals, "law.json")
        if r.returncode not in (0, 1) or not os.path.exists(law):
            print("    analyze_law.py stderr, last line:", (r.stderr.strip().splitlines() or [""])[-1][:300], flush=True)
            return None, None, None
        ns = argparse.Namespace(eval_dir=os.path.join(d_, "eval"), law_json=law, longer_json=inp["longer"], vl4_dir=inp["vl4_dir"], values_dir=vals, rungs=rungs_txt, n3_rungs=n3_txt)
        try:
            rep, Vb, _ = impl.run_compare(ns)
        except Exception as e:
            print("    exception in run_compare:", repr(e)[:200], flush=True)
            return None, law, None
        return rep, law, Vb

    def clean(rep):
        c = rep["counts"]
        return c["over_tolerance"] == 0 and c["missing_in_json"] == 0 and c["missing_in_recompute"] == 0 and c["recomputed"] > 3000 and c["matched"] == c["recomputed"] and rep["pass"]

    def mutant_found(law, fn, Vb):
        s = json.loads(open(law).read())
        fn(s)
        cc = impl.compare(Vb, norm(s))["counts"]
        return cc["over_tolerance"] + cc["missing_in_json"] + cc["missing_in_recompute"] > 0
    rep_n, law_n, Vb_n = analysed(os.path.join(tmp, "v24_null_rand"))
    check("b24: null block on the noisy fake parts (n3 sizes a500 and a420 without an n1 row): the law.json of analyze_law.py and the recompute agree on every leaf, n3_minus_n1 keeps the keys",
          ok_of(lambda: rep_n is not None and clean(rep_n) and rep_n["headline"]["rungs_n3"] == n3r))
    if law_n is not None and Vb_n is not None:
        nm = lambda s: s["conditions"]["n3_minus_n1"]
        check("b24: null block: a law.json without the key n3_minus_n1.a500 is found, a number in the null block of a420 is found, a change of 1e-10 in the cell of a020 is inside the tolerance",
              ok_of(lambda: mutant_found(law_n, lambda s: nm(s).pop("a500"), Vb_n) and mutant_found(law_n, lambda s: nm(s)["a420"]["arm"].__setitem__("value", 0.0), Vb_n)
                            and not mutant_found(law_n, lambda s: nm(s)["a020"]["arm"].__setitem__("value", nm(s)["a020"]["arm"]["value"] + 1e-10), Vb_n)))
    rep_i, law_i, _ = analysed(os.path.join(tmp, "v24_nan_ind"))
    check("b24: NaN in px/real of ind in the kind n1: the law.json of analyze_law.py and the recompute agree on every leaf (d null, R_edge null and R_edge_kind n1 of the arm ind, R4_s of bn1s4 ind, no side of bn1 ind)", ok_of(lambda: rep_i is not None and clean(rep_i)))
    rep_a, law_a, _ = analysed(os.path.join(tmp, "v24_nan_a026"))
    check("b24: NaN in px/real of a026 in the kind n1: the law.json of analyze_law.py and the recompute agree on every leaf (no fall back to the kind old, R_s of the rows without a side)", ok_of(lambda: rep_a is not None and clean(rep_a)))
    rep_9, law_9, _ = analysed(os.path.join(tmp, "v24_no_ln3_no_ln1"))
    check("b24: neither an ln1 nor an ln3 part (the plan gives rungs.final, rungs.n3 is []): the law.json of analyze_law.py and the recompute agree on every leaf", ok_of(lambda: rep_9 is not None and clean(rep_9) and rep_9["headline"]["rungs_n3"] == [] and rep_9["headline"]["rungs_final"] == final4))
    rep_8, law_8, _ = analysed(os.path.join(tmp, "v24_no_ln3"))
    check("b24: no ln3 part (ln1 parts there, the plan names n3 a020 and a350): the law.json of analyze_law.py and the recompute agree on every leaf, rungs.n3 is []", ok_of(lambda: rep_8 is not None and clean(rep_8) and rep_8["headline"]["rungs_n3"] == []))
    return scen


# ------------------------------------------------------------------ helpers of the checks of spec v2.6 ------------------------------------------------------------------
def part_arrays(path):
    """all members of an npz as a dict (a helper of the selftest)"""
    z = np.load(path)
    arrs = {k: z[k] for k in z.files}
    z.close()
    return arrs


def resize_size(path_in, path_out, size, n):
    """copy of a part in which all arrays of one size (kf and names too) have n episodes: cut, or the first row repeated"""
    arrs = part_arrays(path_in)
    for k in [k for k in arrs if k.startswith(size + "/")]:
        v = np.asarray(arrs[k])
        arrs[k] = v[:n] if n <= v.shape[0] else np.concatenate([v, np.repeat(v[:1], n - v.shape[0], axis=0)], axis=0)
    np.savez(path_out, **arrs)


def set_array(path_in, path_out, edits):
    """copy of a part in which the arrays of edits {key: function(old array) -> new array} are changed"""
    arrs = part_arrays(path_in)
    for k, fn in edits.items():
        arrs[k] = fn(arrs[k])
    np.savez(path_out, **arrs)


def set_meta(path_in, path_out, meta_obj):
    """copy of a part whose meta is the json text of meta_obj (a list, a number, null, ...)"""
    arrs = part_arrays(path_in)
    arrs["meta"] = np.array(json.dumps(meta_obj))
    np.savez(path_out, **arrs)


def copy_bytes(path_in, path_out, fn):
    """copy of a file whose bytes are fn(bytearray of the original)"""
    with open(path_in, "rb") as f:
        raw = bytearray(f.read())
    with open(path_out, "wb") as f:
        f.write(fn(raw))


def flip_member_byte(raw, member):
    """flips one byte inside the data of a member of an npz (the members are stored, not compressed) so that the CRC of that member fails when it is read"""
    pos = raw.find(b"PK\x03\x04")
    while pos >= 0:
        nlen = int.from_bytes(raw[pos + 26:pos + 28], "little")
        elen = int.from_bytes(raw[pos + 28:pos + 30], "little")
        if bytes(raw[pos + 30:pos + 30 + nlen]) == (member + ".npy").encode():
            raw[pos + 30 + nlen + elen + 128 + 16] ^= 0xFF
            return bytes(raw)
        pos = raw.find(b"PK\x03\x04", pos + 4)
    raise AssertionError(f"member {member} is not in the file")


def eval_with(base_eval, dst, changes=None, extra=None):
    """an eval folder of symbolic links to the parts of base_eval, where changes {part file name: function(path in, path out)} write another file instead of the link and extra {file name: function(path out)} add files"""
    os.makedirs(dst, exist_ok=True)
    changes, extra = changes or {}, extra or {}
    for f in sorted(os.listdir(base_eval)):
        if f in changes:
            changes[f](os.path.join(base_eval, f), os.path.join(dst, f))
        elif f not in extra:
            os.symlink(os.path.abspath(os.path.join(base_eval, f)), os.path.join(dst, f))
    for f, fn in extra.items():
        fn(os.path.join(dst, f))
    return dst


# ------------------------------------------------------------------ checks of the clarifications of spec v2.6 and the items B1 to B5 of spec 14.4 ------------------------------------------------------------------
def with_nan(v, i, j):
    """a copy of the array v with NaN at [i, j] (a helper of the selftest)"""
    v = np.array(v, dtype=float)
    v[i, j] = np.nan
    return v


def v26_checks(check, tmp, impl, prog):
    """checks of the clarifications of spec v2.6 (1.1 and 15: the 23 part names, C29, C30, C31, C32) and of the items B1 to B5 of spec 14.4, on fake parts of this file's generator.
    impl is the module that is tested: this module in the selftest, an older copy of the script when these checks are tried on it. prog is the path of its file: it is run as a program for the exit codes and the lines on stderr,
    and the analyze_law.py next to it makes the law.json of the checks named b26. Names: d26 = items B1 to B5 of 14.4, c26 = hand inputs, b26 = the same fake parts through analyze_law.py."""
    NB = impl.NULL_BAND
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", OMP_WAIT_POLICY="PASSIVE")
    for k in ("LAW_RECOMPUTE_TRACEBACK", "LAW_RUNGS", "LAW_N3_RUNGS"):
        env.pop(k, None)
    root = os.path.join(tmp, "v26")
    os.makedirs(root, exist_ok=True)
    inp = fake_inputs(os.path.join(root, "in"))
    longer = json.load(open(inp["longer"]))
    final4, n3x = ["a020", "a015", "a010", "a350"], ["a020", "a350"]
    rungs_txt, n3_txt = ",".join(final4), ",".join(n3x)
    T, TT = 1.0 / 3.0, 2.0 / 3.0

    def ok_of(fn):
        try:
            return bool(fn())
        except Exception as e:
            print("    exception in a check:", repr(e)[:200], flush=True)
            return False

    def rec(eval_dir, lg=None):
        """the recomputation of the module under test on an eval folder -> V"""
        return impl.recompute(impl.read_parts(eval_dir), longer if lg is None else lg, inp["vl4_dir"])[0]

    def safe(fn):
        try:
            return fn()
        except Exception as e:
            print("    the recomputation stopped:", repr(e)[:200], flush=True)
            return None

    def prog_run(args):
        r = subprocess.run([sys.executable, "-B", prog] + args, capture_output=True, text=True, env=env)
        return r.returncode, r.stdout, r.stderr

    # ---- the base scenario: all9, ind and ends2 parts of the generator (the a080 labels have L = -0.2, so their end is a026), n3 minus n1 is 0.05, the frame 0 of the n3 recon is exp(0.2) times that of the n1 recon
    def t_base(arm, sd, ep, cond, size):
        if cond == "nine" and size == "a080":
            return -0.2, -0.2
        return 0.3, 0.1

    def shift05(arm, sd, ep, cond, size):
        return 0.05 if cond in ("ln3", "bn3") else 0.0

    def hook0(name, size, recon):
        recon = recon.copy()
        if name.endswith("_ln3") or name.endswith("_bn3"):
            recon[:, 0] = 10.0 * nnn_of(size) * math.exp(0.2)
        elif name.endswith("_ln1") or name.endswith("_bn1"):
            recon[:, 0] = 10.0 * nnn_of(size)
        return recon
    base_eval = os.path.join(root, "base", "eval")
    fake_parts(base_eval, final4, n3x, t_base, noisy=False, gshift=shift05, recon_hook=hook0, arms=["all9", "ind", "ends2"])
    plan_names = sorted(os.listdir(base_eval))
    Vb = safe(lambda: rec(base_eval))

    # ================= c26 B-1: only the 23 names of spec 1.1 are read (spec 15)
    explicit = ([f"part_all9_s{s}_{c}.npz" for s in (1, 2) for c in ("ln1", "ln3", "ln1s4", "bn1", "bn1s4", "bn3")] + [f"part_mid4L_s{s}_ln1.npz" for s in (0, 1, 2, 3)]
                + [f"part_ind_s{s}_ln1.npz" for s in (0, 1, 2)] + [f"part_ends2_s{s}_{c}.npz" for s in (1, 2) for c in ("ln1", "nine")])
    check("c26 B-1: the list of part names that are read has the 23 names of spec 1.1 (all9 12, mid4L 4, ind 3, ends2 4) and no other", ok_of(lambda: len(explicit) == 23 and sorted(impl.PLAN_PARTS) == sorted(explicit)))

    def stray_copy(src):
        return lambda out: copy_bytes(os.path.join(base_eval, src), out, bytes)

    def stray_text(out):
        with open(out, "w") as f:
            f.write("this is not an npz file")
    strays = {"part_all9_s0_ln1.npz": stray_copy("part_all9_s1_ln1.npz"), "part_all9_s01_ln1.npz": stray_copy("part_all9_s1_ln1.npz"), "part_all9_s2_nine.npz": stray_copy("part_ends2_s2_nine.npz"),
              "part_ind_s0_ln3.npz": stray_copy("part_ind_s0_ln1.npz"), "part_all9_s3_ln1.npz": stray_copy("part_all9_s1_ln1.npz"), "part_all9_s0_bn1.npz": stray_text, "part_all9_s0_ln3.npz": os.makedirs,
              "Part_all9_s1_ln1.npz": stray_text, "part_all9_s1_ln1.npz.bak": stray_text, "part_foo_s9_ln1.npz": stray_text}
    d_stray = eval_with(base_eval, os.path.join(root, "strays", "eval"), extra=strays)
    check("c26 B-1: read_parts reads the parts of the plan and no other file: copies of real parts named part_all9_s0_ln1.npz, part_all9_s01_ln1.npz, part_all9_s2_nine.npz, part_ind_s0_ln3.npz and part_all9_s3_ln1.npz, an unreadable text file "
          "part_all9_s0_bn1.npz, a folder part_all9_s0_ln3.npz and three more names in the eval folder are not read (the list of parts is the one without them)", ok_of(lambda: [p.base for p in impl.read_parts(d_stray)] == plan_names))
    V_stray = safe(lambda: rec(d_stray))
    check("c26 B-1: the recomputation with those stray files in the folder equals the recomputation without them (reference.*.part, every leaf list, every value)", ok_of(lambda: V_stray is not None and Vb is not None and V_stray == Vb))

    # ================= c26 C29: the n1 part and the n3 part of one size with different numbers of episodes (spec 8)
    def cut(size, n):
        return lambda a, b: resize_size(a, b, size, n)
    d_c29 = eval_with(base_eval, os.path.join(root, "c29", "eval"), changes={"part_all9_s1_ln3.npz": cut("a350", 99), "part_all9_s1_bn3.npz": cut("ind", 101), "part_all9_s1_ln1.npz": cut("a020", 99)})
    V29 = safe(lambda: rec(d_c29))
    d029 = lambda s: V29["conditions"]["delta0"][s]
    c29 = (("a350", "part_all9_s1_ln1.npz", "part_all9_s1_ln3.npz"), ("ind", "part_all9_s1_bn1.npz", "part_all9_s1_bn3.npz"), ("a020", "part_all9_s1_ln1.npz", "part_all9_s1_ln3.npz"))
    check("c26 C29: sizes whose n1 and n3 parts differ in the number of episodes (a350: ln3 99 against 100, ind: bn3 101 against 100, a020: ln1 99 against 100) do not stop the recompute, and their delta0 cell is the null cell of C28: "
          "null bands, abs_mean_delta0 and both flags null, n_valid_pairs 0, recon_parts names both parts",
          ok_of(lambda: V29 is not None and all(d029(s)["delta0"] == NB and d029(s)["mean_abs_delta0"] == NB and d029(s)["abs_mean_delta0"] is None and d029(s)["flag_mean_abs"] is None and d029(s)["flag_abs_mean"] is None
                                                and d029(s)["n_valid_pairs"] == 0 and d029(s)["recon_parts"] == {"n1": a, "n3": b} for s, a, b in c29)))
    check("c26 C29: n3_minus_n1 of those sizes is made from the values of section 3 as always (0.05 in every cell), n3_minus_n1_arm of the delta0 cell is that value, and the key lists are rungs.n3 plus the baseline sizes",
          ok_of(lambda: V29 is not None and all(abs(V29["conditions"]["n3_minus_n1"][s]["arm"]["value"] - 0.05) < 1e-12 and abs(V29["conditions"]["n3_minus_n1"][s]["seeds"]["2"]["value"] - 0.05) < 1e-12 and abs(d029(s)["n3_minus_n1_arm"] - 0.05) < 1e-12 for s, _, _ in c29)
                        and list(V29["conditions"]["delta0"]) == n3x + BASELINE and list(V29["conditions"]["n3_minus_n1"]) == n3x + BASELINE))
    check("c26 C29: the sizes with equal numbers of episodes keep their delta0 cell (a026 and a248: delta0 = 0.2, 100 valid pairs, both flags true, the parts are the first all9 parts of kind n1 and n3)",
          ok_of(lambda: V29 is not None and all(abs(d029(s)["delta0"]["value"] - 0.2) < 1e-12 and d029(s)["n_valid_pairs"] == 100 and d029(s)["flag_mean_abs"] is True and d029(s)["flag_abs_mean"] is True
                                                and d029(s)["recon_parts"] == {"n1": "part_all9_s1_bn1.npz", "n3": "part_all9_s1_bn3.npz"} for s in ("a026", "a248"))))

    # ================= c26 C30: a part that cannot be read, a size with 0 episodes, arrays that do not fit: exit code 2, one line, no traceback, nothing written (spec 15)
    stub = os.path.join(root, "stub")
    os.makedirs(stub, exist_ok=True)
    stub_law = os.path.join(stub, "law.json")
    with open(stub_law, "w") as f:
        f.write("{}")
    stub_vals = os.path.join(stub, "values")
    os.makedirs(stub_vals, exist_ok=True)
    cnt = [0]

    def exit2(eval_dir, needle=None, extra=(), law=None):
        cnt[0] += 1
        out = os.path.join(stub, f"out_{cnt[0]}.json")
        rc, so, se = prog_run(["--law_json", law or stub_law, "--eval_dir", eval_dir, "--values_dir", stub_vals, "--longer_json", inp["longer"], "--vl4_dir", inp["vl4_dir"], "--train_dir", inp["train_dir"], "--out", out] + list(extra))
        lines = [ln for ln in se.splitlines() if ln.strip()]
        good = rc == 2 and len(lines) == 1 and "Traceback" not in se and not os.path.exists(out) and not os.path.exists(out + ".tmp") and (needle is None or needle in se)
        if not good:
            print(f"    exit code {rc} (2 is wanted), {len(lines)} lines on stderr (1 is wanted), first: {(lines or [''])[0][:200]}", flush=True)
        return good
    P1 = "part_all9_s1_ln1.npz"
    damages = [("a part that is not an npz file (the first 100 bytes of a part)", lambda a, b: copy_bytes(a, b, lambda raw: bytes(raw[:100]))),
               ("an empty part file", lambda a, b: copy_bytes(a, b, lambda raw: b"")),
               ("a size with 0 episodes (all arrays, kf and names of a020 in all9_s1_ln1 have no row)", lambda a, b: resize_size(a, b, "a020", 0)),
               ("arrays of one size that do not fit together (a020/px/recon has 99 rows, a020/px/real 100)", lambda a, b: set_array(a, b, {"a020/px/recon": lambda v: v[:99]})),
               ("a label array with another number of episodes (a020/ahead1/all9_s1_e26 has 101 rows)", lambda a, b: set_array(a, b, {"a020/ahead1/all9_s1_e26": lambda v: np.concatenate([v, v[:1]])})),
               ("a meta that is a json list", lambda a, b: set_meta(a, b, [1, 2])),
               ("a meta that is a json number", lambda a, b: set_meta(a, b, 7)),
               ("a meta that is json null", lambda a, b: set_meta(a, b, None)),
               ("an object array member (a020/px/real)", lambda a, b: set_array(a, b, {"a020/px/real": lambda v: np.array([None, 1.0, "x"], dtype=object)})),
               ("a member whose CRC fails (one byte of a020/px/recon is flipped)", lambda a, b: copy_bytes(a, b, lambda raw: flip_member_byte(raw, "a020/px/recon")))]
    for i, (what, fn) in enumerate(damages):
        d_ = eval_with(base_eval, os.path.join(root, "dmg", f"d{i}", "eval"), changes={P1: fn})
        check(f"c26 C30: {what}: the program ends with exit code 2 and one line on stderr that names the part, no traceback, nothing written", ok_of(lambda: exit2(d_, needle=P1)))
    d_zero_nine = eval_with(base_eval, os.path.join(root, "dmg", "zero_nine", "eval"), changes={"part_ends2_s1_nine.npz": cut("a080", 0)})
    check("c26 C30: a size with 0 episodes in a nine part (a080 of ends2_s1_nine): exit code 2, one line, no traceback", ok_of(lambda: exit2(d_zero_nine, needle="part_ends2_s1_nine.npz")))
    d_zero_bn = eval_with(base_eval, os.path.join(root, "dmg", "zero_bn", "eval"), changes={"part_all9_s2_bn3.npz": cut("ind", 0)})
    check("c26 C30: a size with 0 episodes in a baseline part (ind of all9_s2_bn3): exit code 2, one line, no traceback", ok_of(lambda: exit2(d_zero_bn, needle="part_all9_s2_bn3.npz")))
    def rename_size(a, b):
        arrs = part_arrays(a)
        arrs = {(("a999/" + k[len("a020/"):]) if k.startswith("a020/") else k): v for k, v in arrs.items()}
        meta = json.loads(str(arrs["meta"]))
        meta["sizes"] = ["a999" if x == "a020" else x for x in meta["sizes"]]
        arrs["meta"] = np.array(json.dumps(meta))
        np.savez(b, **arrs)
    d_a999 = eval_with(base_eval, os.path.join(root, "dmg", "a999", "eval"), changes={P1: rename_size})
    check("c26 C30: a size name that is not one of the 17 sizes of the specification (a999 in the arrays and in the meta of all9_s1_ln1): exit code 2 and one line that names the size and says it is not one of the 17 sizes, no traceback", ok_of(lambda: exit2(d_a999, needle="17 sizes") and exit2(d_a999, needle="a999")))

    def add_label(a, b):
        arrs = part_arrays(a)
        meta = json.loads(str(arrs["meta"]))
        meta["models"]["all9_s1_e99"] = ["fake_all9_s1", 99]
        for pre in ("px", "ahead1", "z1"):
            arrs[f"a020/{pre}/all9_s1_e99"] = np.zeros((50, 13))
        arrs["meta"] = np.array(json.dumps(meta))
        np.savez(b, **arrs)
    d_lab = eval_with(base_eval, os.path.join(root, "dmg", "label99", "eval"), changes={P1: add_label})
    V_lab = safe(lambda: rec(d_lab))
    check("c26 C30: the arrays of a label outside the configured epochs (all9_s1_e99 with 50 rows instead of 100) are not looked at: the recomputation equals the one without that label", ok_of(lambda: V_lab is not None and Vb is not None and V_lab == Vb))
    d_only_strays = os.path.join(root, "dmg", "only_strays", "eval")
    os.makedirs(d_only_strays, exist_ok=True)
    for nm in ("part_all9_s0_ln1.npz", "part_foo_s9_ln1.npz"):
        stray_text(os.path.join(d_only_strays, nm))
    check("c26 C30: an eval folder with no part of the plan (only the stray names part_all9_s0_ln1.npz and part_foo_s9_ln1.npz) is an input error: exit code 2, one line", ok_of(lambda: exit2(d_only_strays)))
    check("c26 C30: an eval folder that does not exist: exit code 2, one line", ok_of(lambda: exit2(os.path.join(root, "dmg", "no_such_folder"))))
    check("c26 C30: a law.json that does not exist: exit code 2, one line", ok_of(lambda: exit2(base_eval, law=os.path.join(root, "dmg", "no_such_law.json"))))
    bad_json = os.path.join(stub, "bad.json")
    with open(bad_json, "w") as f:
        f.write('{"pairs": ')
    check("c26 C30: a law.json that is cut off in the middle: exit code 2, one line", ok_of(lambda: exit2(base_eval, law=bad_json)))
    check("c26 C32: a pairs_frame0.json that cannot be read as json (--frame0_json): exit code 2, one line that names the file", ok_of(lambda: exit2(base_eval, needle="pairs_frame0.json", extra=["--frame0_json", bad_json])))
    check("c26 C30: a wrong command line (an option that does not exist): exit code 2 and one line, not the usage text", ok_of(lambda: exit2(base_eval, extra=["--no_such_option"])))

    def unexpected(env_tb):
        """cli() on an unexpected error (a ZeroDivisionError raised inside read_parts): exit code 2 and one line, the traceback only with LAW_RECOMPUTE_TRACEBACK"""
        saved, saved_err, saved_env = impl.read_parts, sys.stderr, os.environ.get("LAW_RECOMPUTE_TRACEBACK")
        buf = tempfile.TemporaryFile("w+")

        def boom(eval_dir):
            raise ZeroDivisionError("float division by zero")
        try:
            impl.read_parts = boom
            sys.stderr = buf
            if env_tb:
                os.environ["LAW_RECOMPUTE_TRACEBACK"] = "1"
            else:
                os.environ.pop("LAW_RECOMPUTE_TRACEBACK", None)
            rc = impl.cli(["--law_json", stub_law, "--eval_dir", base_eval, "--values_dir", stub_vals, "--longer_json", inp["longer"], "--vl4_dir", inp["vl4_dir"], "--out", os.path.join(stub, "out_unexpected.json")])
        finally:
            impl.read_parts, sys.stderr = saved, saved_err
            if saved_env is None:
                os.environ.pop("LAW_RECOMPUTE_TRACEBACK", None)
            else:
                os.environ["LAW_RECOMPUTE_TRACEBACK"] = saved_env
        buf.seek(0)
        text = buf.read()
        buf.close()
        return rc, text
    check("c26 C30: an unexpected error (a ZeroDivisionError inside the run) ends with exit code 2 and one line on stderr (error: ZeroDivisionError: ...), no traceback",
          ok_of(lambda: (lambda r: r[0] == 2 and len([ln for ln in r[1].splitlines() if ln.strip()]) == 1 and "Traceback" not in r[1] and "ZeroDivisionError" in r[1])(unexpected(False))))
    check("c26 C30: with LAW_RECOMPUTE_TRACEBACK=1 the traceback of an unexpected error is printed as well (exit code 2)", ok_of(lambda: (lambda r: r[0] == 2 and "Traceback" in r[1])(unexpected(True))))

    # ================= c26 C31: a080 with a point value of L that is not finite has the end a248 (spec 10.1)
    d_c31 = eval_with(base_eval, os.path.join(root, "c31", "eval"), changes={"part_ends2_s1_nine.npz": lambda a, b: set_array(a, b, {"a080/px/real": lambda v: with_nan(v, 2, 5)}),
                                                                         "part_ends2_s2_nine.npz": lambda a, b: set_array(a, b, {"a080/px/real": lambda v: with_nan(v, 2, 5)})})
    V31 = safe(lambda: rec(d_c31))
    check("c26 C31: NaN in px/real of a080 in both nine parts (L is NaN in every draw): the end_roll and end_one of all 12 labels are a248 (L <= 0 is false), the values of L, g_end and u_end are null, the end e of the cell is null",
          ok_of(lambda: V31 is not None and len(V31["ends2"]["nine"]["a080"]["labels"]) == 12 and all(c["end_roll"] == "a248" and c["end_one"] == "a248" and all(c[k]["value"] is None for k in ("L_roll", "L_one", "g_end_roll", "u_end_roll", "g_end_one", "u_end_one"))
                                                                                                       for c in V31["ends2"]["nine"]["a080"]["labels"].values()) and V31["ends2"]["nine"]["a080"]["e"] is None))
    d_c31b = eval_with(base_eval, os.path.join(root, "c31b", "eval"), changes={"part_ends2_s1_nine.npz": lambda a, b: set_array(a, b, {"a080/px/ends2_s1_e26": lambda v: with_nan(v, 3, 4)})})
    V31b = safe(lambda: rec(d_c31b))
    d026_080 = math.log(80 / 26.0)
    lb = lambda lab: V31b["ends2"]["nine"]["a080"]["labels"][lab]
    check("c26 C31: NaN in the rollout of one label of a080 (ends2_s1_e26): its end_roll is a248 and its u_end_roll is null, its end_one is a026 (L = -0.2) with u_end_one = 0.2 / ln(80 / 26), every other label has a026 twice and u_end_roll = 0.2 / ln(80 / 26)",
          ok_of(lambda: V31b is not None and lb("ends2_s1_e26")["end_roll"] == "a248" and lb("ends2_s1_e26")["u_end_roll"]["value"] is None and lb("ends2_s1_e26")["end_one"] == "a026" and abs(lb("ends2_s1_e26")["u_end_one"]["value"] - 0.2 / d026_080) < 1e-12
                        and all(lb(l)["end_roll"] == "a026" and lb(l)["end_one"] == "a026" and abs(lb(l)["u_end_roll"]["value"] - 0.2 / d026_080) < 1e-12 for l in V31b["ends2"]["nine"]["a080"]["labels"] if l != "ends2_s1_e26")))

    # ================= c26 C32: decoded_frame0_difference from pairs_frame0.json (spec 1.3, 11.4)
    f0 = {"made_by": "selftest", "root": "/fake", "pairs": {
        "a020": {"n1_split": "x", "n3_split": "y", "n_pairs": 3, "max_abs_diff": [4, 9, 6], "mean_abs_diff": [0.5, 1.5, 1.0]},
        "a350": {"n1_split": "x", "n3_split": "y", "n_pairs": 2, "max_abs_diff": [2, 3], "mean_abs_diff": [0.25, 0.75]},
        "a026": {"n1_split": "x", "n3_split": "y", "n_pairs": 2, "max_abs_diff": [float("nan"), 3], "mean_abs_diff": [0.25, 0.75]},
        "ind": {"n1_split": "x", "n3_split": "y", "n_pairs": 3, "max_abs_diff": [1, 2, 3], "mean_abs_diff": [0.5, 0.5]},
        "a248": {"n1_split": "x", "n3_split": "y", "n_pairs": 0, "max_abs_diff": [], "mean_abs_diff": []},
        "a015": {"n1_split": "x", "n3_split": "y", "n_pairs": 1, "max_abs_diff": [7], "mean_abs_diff": [3.0]}}}
    f0_path = os.path.join(root, "c32", "pairs_frame0.json")
    os.makedirs(os.path.dirname(f0_path), exist_ok=True)
    with open(f0_path, "w") as f:
        json.dump(f0, f)
    want_a020 = {"n_pairs": 3, "max_of_max": 9.0, "mean_of_max": (4 + 9 + 6) / 3.0, "mean_of_mean": (0.5 + 1.5 + 1.0) / 3.0, "max_of_mean": 1.5}
    want_a350 = {"n_pairs": 2, "max_of_max": 3.0, "mean_of_max": 2.5, "mean_of_mean": 0.5, "max_of_mean": 0.75}
    stand = norm(Vb) if Vb is not None else None
    stored32 = json.loads(json.dumps(stand)) if stand is not None else None
    if stored32 is not None:
        stored32["conditions"]["delta0"]["a020"]["decoded_frame0_difference"] = want_a020
        stored32["conditions"]["delta0"]["a350"]["decoded_frame0_difference"] = want_a350
        stored32["config"] = norm(impl.my_config())
    law32 = os.path.join(root, "c32", "law.json")
    with open(law32, "w") as f:
        json.dump(stored32, f)
    vals32 = os.path.join(root, "c32", "values_default")
    os.makedirs(vals32, exist_ok=True)
    with open(os.path.join(vals32, "pairs_frame0.json"), "w") as f:
        json.dump(f0, f)
    vals32_none = os.path.join(root, "c32", "values_none")
    os.makedirs(vals32_none, exist_ok=True)

    def ns32(values_dir, frame0_json):
        return argparse.Namespace(eval_dir=base_eval, law_json=law32, longer_json=inp["longer"], vl4_dir=inp["vl4_dir"], values_dir=values_dir, rungs=rungs_txt, n3_rungs=n3_txt, frame0_json=frame0_json)

    def clean_rep(rep):
        c = rep["counts"]
        return c["over_tolerance"] == 0 and c["missing_in_json"] == 0 and c["missing_in_recompute"] == 0 and c["recomputed"] > 3000 and c["matched"] == c["recomputed"] and rep["pass"]
    r32 = safe(lambda: impl.run_compare(ns32(vals32_none, f0_path)))
    dec = lambda s: r32[1]["conditions"]["delta0"][s]["decoded_frame0_difference"]
    check("c26 C32: pairs_frame0.json (--frame0_json) gives decoded_frame0_difference with exactly the five values n_pairs, max_of_max, mean_of_max, mean_of_mean, max_of_mean, by formula: a020 3, 9, 19/3, 1.0, 1.5 and a350 2, 3, 2.5, 0.5, 0.75; "
          "the law.json of the same numbers is clean (all leaves equal)", ok_of(lambda: r32 is not None and sorted(dec("a020")) == sorted(want_a020) and clean_rep(r32[0]) and all(abs(dec(s)[k] - w[k]) < 1e-12 for s, w in (("a020", want_a020), ("a350", want_a350)) for k in w)))
    check("c26 C32: a size that is not in the file, a size with a NaN, a size whose two lists differ in length and a size with empty lists give null (a026, ind, a248 here), a size of the file that is not a delta0 size (a015) is not used, the key list of delta0 stays rungs.n3 plus the baseline",
          ok_of(lambda: r32 is not None and all(dec(s) is None for s in ("a026", "ind", "a248")) and list(r32[1]["conditions"]["delta0"]) == n3x + BASELINE and "a015" not in r32[1]["conditions"]["delta0"]))
    check("c26 C32: the record inputs.frame0_json of the report holds the path and the sha256 of the file", ok_of(lambda: r32 is not None and r32[0]["inputs"]["frame0_json"]["sha256"] == sha256_file(f0_path) and r32[0]["inputs"]["frame0_json"]["path"] == os.path.abspath(f0_path)))
    r32d = safe(lambda: impl.run_compare(ns32(vals32, None)))
    check("c26 C32: without --frame0_json the file <values_dir>/pairs_frame0.json is read (the same law.json is clean)", ok_of(lambda: r32d is not None and clean_rep(r32d[0])))
    r32n = safe(lambda: impl.run_compare(ns32(vals32_none, None)))
    check("c26 C32: without the file every decoded_frame0_difference is null: the law.json with the two values differs in the leaves of a020 and a350 only (10 leaves only in law.json, the 2 null leaves of the recompute are not in law.json), inputs.frame0_json is null",
          ok_of(lambda: r32n is not None and r32n[0]["counts"]["missing_in_recompute"] == 10 and r32n[0]["counts"]["over_tolerance"] == 0 and r32n[0]["counts"]["missing_in_json"] == 2 and not r32n[0]["pass"] and r32n[0]["inputs"]["frame0_json"] is None))

    fc = impl.frame0_cell if hasattr(impl, "frame0_cell") else None
    check("c26 C32: frame0_cell on odd content: no file, no pairs, a size that is not there, a cell that is not an object, a list that is a string, 2-D lists, an infinity, lists of different length and empty lists give null; whole numbers and decimals give n_pairs as an integer and the five values as floats",
          ok_of(lambda: fc(None, "a020") is None and fc({"pairs": []}, "a020") is None and fc({"pairs": {}}, "a020") is None and fc({"pairs": {"a020": 5}}, "a020") is None
                        and fc({"pairs": {"a020": {"max_abs_diff": "x", "mean_abs_diff": [1.0]}}}, "a020") is None and fc({"pairs": {"a020": {"max_abs_diff": [[1, 2]], "mean_abs_diff": [[1.0, 2.0]]}}}, "a020") is None
                        and fc({"pairs": {"a020": {"max_abs_diff": [1, float("inf")], "mean_abs_diff": [1.0, 2.0]}}}, "a020") is None and fc({"pairs": {"a020": {"max_abs_diff": [1, 2], "mean_abs_diff": [1.0]}}}, "a020") is None
                        and fc({"pairs": {"a020": {"max_abs_diff": [], "mean_abs_diff": []}}}, "a020") is None and fc({"pairs": {"a020": {"mean_abs_diff": [1.0]}}}, "a020") is None
                        and fc({"pairs": {"a020": {"max_abs_diff": [5], "mean_abs_diff": [0.5]}}}, "a020") == {"n_pairs": 1, "max_of_max": 5.0, "mean_of_max": 5.0, "mean_of_mean": 0.5, "max_of_mean": 0.5}
                        and type(fc({"pairs": {"a020": {"max_abs_diff": [5], "mean_abs_diff": [0.5]}}}, "a020")["n_pairs"]) is int and type(fc({"pairs": {"a020": {"max_abs_diff": [5], "mean_abs_diff": [0.5]}}}, "a020")["max_of_max"]) is float))
    V29f = safe(lambda: impl.recompute(impl.read_parts(d_c29), longer, inp["vl4_dir"], None, f0)[0])
    d29f = lambda s_: V29f["conditions"]["delta0"][s_]
    check("c26 C32: decoded_frame0_difference does not depend on the parts: the null delta0 cells of C29 (a350 and a020 here, n1 and n3 parts with different numbers of episodes, 0 valid pairs) get the values of the file as well, "
          "and a026 (a cell with 100 valid pairs whose entry in the file has a NaN) is null",
          ok_of(lambda: V29f is not None and d29f("a020")["n_valid_pairs"] == 0 and d29f("a350")["n_valid_pairs"] == 0 and all(abs(d29f(s_)["decoded_frame0_difference"][k] - w[k]) < 1e-12 for s_, w in (("a020", want_a020), ("a350", want_a350)) for k in w)
                        and d29f("a026")["decoded_frame0_difference"] is None and d29f("a026")["n_valid_pairs"] == 100))

    # ================= d26 B1: the corners of classify_roll (literals), the rungs at the area 0.26 and 2.48, V-neg from the point value, a label that longer.json lacks
    cr = lambda v, b: impl.classify_roll(v, b)[0]
    check("d26 B1: classify_roll, values 2/3 and band [2/3, 2/3]: clamped (clamped is before partial)", ok_of(lambda: cr([TT] * 10, [(TT, TT)] * 2) == "clamped"))
    check("d26 B1: classify_roll, values 1/3 and band [1/3, 1/3]: kept (kept is before partial)", ok_of(lambda: cr([T] * 10, [(T, T)] * 2) == "kept"))
    check("d26 B1: classify_roll, values 0.5 and band [1/3, 2/3] (both ends exactly on the thresholds): partial", ok_of(lambda: cr([0.5] * 10, [(T, TT)] * 2) == "partial"))
    check("d26 B1: classify_roll, values 0.5 and band [0.3, 0.5] or [0.5, 0.7] (an end outside the middle): undetermined", ok_of(lambda: cr([0.5] * 10, [(0.3, 0.5)] * 2) == "undetermined" and cr([0.5] * 10, [(0.5, 0.7)] * 2) == "undetermined"))
    check("d26 B1: classify_roll, five values 1/3 and five 0.5 with band [1/3, 0.5]: partial", ok_of(lambda: cr([T] * 5 + [0.5] * 5, [(T, 0.5)] * 2) == "partial"))
    check("d26 B1: classify_roll, values 1/3 with the band [1/3, 0.5] (the band hi is above 1/3, so not kept; the values are in the middle at its lower edge): partial", ok_of(lambda: cr([T] * 10, [(T, 0.5)] * 2) == "partial"))
    check("d26 B1: classify_roll, values 0.5 with the band [0.4, 2/3] (hi exactly 2/3): partial", ok_of(lambda: cr([0.5] * 10, [(0.4, TT)] * 2) == "partial"))
    check("d26 B1: classify_roll, values 2/3 with the band [0.4, 2/3] (values and hi exactly 2/3): partial", ok_of(lambda: cr([TT] * 10, [(0.4, TT)] * 2) == "partial"))
    check("d26 B1: classify_roll, values 0.5 with the band [1/3, 0.6] (lo exactly 1/3): partial", ok_of(lambda: cr([0.5] * 10, [(T, 0.6)] * 2) == "partial"))
    check("d26 B1: classify_roll, all ten values in the middle but a seed band [0.2, 0.9] that leaves it: undetermined (the band conditions count)", ok_of(lambda: cr([0.5] * 10, [(0.2, 0.9)] * 2) == "undetermined" and cr([0.5] * 10, [(0.4, TT), (0.2, 0.9)]) == "undetermined"))

    class StubPart:
        def __init__(self, cond, sizes):
            self.cond, self.sizes = cond, sizes
    rl = safe(lambda: impl.rung_lists([StubPart("ln1", ["a026", "a020", "a015", "a010", "a248", "a300", "a350", "a500"]), StubPart("ln3", ["a020"])]))
    check("d26 B1: rungs.small has the rungs with an area below 0.26 and rungs.large those above 2.48: a026 (0.26) and a248 (2.48) are in rungs.final and in neither list",
          ok_of(lambda: rl["final"] == ["a026", "a020", "a015", "a010", "a248", "a300", "a350", "a500"] and rl["small"] == ["a020", "a015", "a010"] and rl["large"] == ["a300", "a350", "a500"] and rl["n3"] == ["a020"]))

    def t_vneg(arm, sd, ep, cond, size):
        return (0.35, 0.1) if arm == "ind" else (0.3, 0.1)

    def recon_const(name, size, recon):
        return np.full_like(recon, 10.0 * nnn_of(size))

    def spread_roll(name, size, lab, roll):
        if not name.startswith("ind_"):
            return roll
        roll = roll.copy()
        sig = np.where(np.arange(roll.shape[0]) % 2 == 0, 1.0, -1.0)[:, None]
        roll[:, 1:13] *= (1.0 + 0.5 * sig)
        return roll
    d_vn = os.path.join(root, "vneg", "eval")
    fake_parts(d_vn, final4, n3x, t_vneg, noisy=False, arms=["all9", "ind"], recon_hook=recon_const, roll_hook=spread_roll)
    Vn = safe(lambda: rec(d_vn))
    check("d26 B1: V-neg is decided on the point value: the u of the ind only arm is 0.35 at every rung (the point value, above 1/3) while the lower end of its interval is below 1/3 "
          "(roll = recon * exp(.) * (1 + 0.5 sign) with half the episodes of each sign keeps the point value and spreads the draws), so pass is true at every rung",
          ok_of(lambda: Vn is not None and all(abs(Vn["vneg"][r]["u_ind"]["value"] - 0.35) < 1e-9 and Vn["vneg"][r]["u_ind"]["lo"] < T < Vn["vneg"][r]["u_ind"]["value"] and Vn["vneg"][r]["pass"] is True for r in final4)))
    lg2 = json.loads(json.dumps(longer))
    del lg2["columns"]["all9_s2_e30"]
    del lg2["columns"]["all9_s1_e26"]["ind"]
    del lg2["columns"]["all9_s1_e27"]["a248"]["E1"]
    Vl = safe(lambda: rec(base_eval, lg2))
    vt = lambda lab, s, m: Vl["vtrained"][lab][s][m]
    check("d26 B1: a label that longer.json lacks (all9_s2_e30), a size that it lacks for a label (ind of all9_s1_e26) and a measure that it lacks (E1 of a248 for all9_s1_e27) give a null longer (not a null band) in vtrained, the band of this test is there, "
          "and a label that is there keeps its four numbers",
          ok_of(lambda: Vl is not None and all(vt("all9_s2_e30", s, m)["longer"] is None for s in BASELINE for m in ("P_roll", "P_1", "E1")) and all(vt("all9_s1_e26", "ind", m)["longer"] is None for m in ("P_roll", "P_1", "E1")) and vt("all9_s1_e27", "a248", "E1")["longer"] is None
                        and sorted(vt("all9_s1_e26", "a026", "P_roll")["longer"]) == ["hi", "lo", "nan_draws", "value"] and abs(vt("all9_s1_e26", "a026", "P_roll")["longer"]["value"] - 1.01) < 1e-12 and sorted(vt("all9_s2_e30", "a026", "P_roll")["this_test"]) == ["hi", "lo", "nan_draws", "value"]))

    # ================= d26 B2 and B3: the scope and the tolerance of the comparison
    def n_diff(mut, V_=None, stored_=None):
        s = json.loads(json.dumps(stored_ if stored_ is not None else stand))
        mut(s)
        c = impl.compare(V_ if V_ is not None else Vb, s)["counts"]
        return c["over_tolerance"] + c["missing_in_json"] + c["missing_in_recompute"]

    def bump_leaf(path, delta=1e-6):
        def mut(s):
            o = s
            for k in path[:-1]:
                o = o[k]
            o[path[-1]] = o[path[-1]] + delta
        return mut
    check("d26 B2: a changed leaf of vtrained (this_test value + 1e-6, longer lo + 1e-6) is found", ok_of(lambda: Vb is not None and n_diff(bump_leaf(["vtrained", "all9_s1_e26", "a026", "P_roll", "this_test", "value"])) > 0 and n_diff(bump_leaf(["vtrained", "all9_s2_e30", "a248", "E1", "longer", "lo"])) > 0))
    check("d26 B2: a changed leaf of vneg (u_ind value + 1e-6, pass flipped) is found", ok_of(lambda: Vb is not None and n_diff(bump_leaf(["vneg", "a020", "u_ind", "value"])) > 0 and n_diff(lambda s: s["vneg"]["a020"].__setitem__("pass", not s["vneg"]["a020"]["pass"])) > 0))
    check("d26 B2: rungs.n3 without its last element is found", ok_of(lambda: Vb is not None and n_diff(lambda s: s["rungs"].__setitem__("n3", s["rungs"]["n3"][:-1])) > 0))
    check("d26 B2: rungs.large without its last element and rungs.small without its last element are found", ok_of(lambda: Vb is not None and n_diff(lambda s: s["rungs"].__setitem__("large", s["rungs"]["large"][:-1])) > 0 and n_diff(lambda s: s["rungs"].__setitem__("small", s["rungs"]["small"][:-1])) > 0))
    check("d26 B2: a changed leaf of conditions (delta0 value, start4_minus_start0, n3_minus_n1) and a key added in vtrained and in vneg are found",
          ok_of(lambda: Vb is not None and n_diff(bump_leaf(["conditions", "delta0", "a020", "delta0", "value"])) > 0 and n_diff(bump_leaf(["conditions", "start4_minus_start0", "a020", "first8", "arm", "value"])) > 0 and n_diff(bump_leaf(["conditions", "n3_minus_n1", "a020", "seeds", "1", "value"])) > 0
                        and n_diff(lambda s: s["vtrained"].__setitem__("extra", {"a": 1.0})) > 0 and n_diff(lambda s: s["vneg"].__setitem__("a999", {"pass": True})) > 0))
    check("d26 B2: the unchanged stand-in law.json (this program's own output) is clean: 0 leaves over the tolerance, none on one side", ok_of(lambda: Vb is not None and n_diff(lambda s: None) == 0))
    lit = {"reference": {"n1": {"a020": {"R": 0.0}}}}
    cmp_lit = lambda stored_val: impl.compare(lit, {"reference": {"n1": {"a020": {"R": stored_val}}}})["counts"]
    check("d26 B3: a difference of exactly 1e-9 (0.0 against 1e-9) is inside the tolerance (over_tolerance 0, matched 1), 1e-10 as well", ok_of(lambda: cmp_lit(1e-9)["over_tolerance"] == 0 and cmp_lit(1e-9)["matched"] == 1 and cmp_lit(1e-10)["over_tolerance"] == 0))
    check("d26 B3: a difference of 5e-9 is over the tolerance (over_tolerance 1, matched 0), 2e-9 as well", ok_of(lambda: cmp_lit(5e-9)["over_tolerance"] == 1 and cmp_lit(5e-9)["matched"] == 0 and cmp_lit(2e-9)["over_tolerance"] == 1))
    check("d26 B3: the stand-in law.json with the g value of a Real row (0.0) stored as 1e-9 is clean, stored as 5e-9 it is not", ok_of(lambda: Vb is not None and n_diff(lambda s: s["rows"]["all9"]["ln1"]["a020"]["real"]["g"].__setitem__("value", 1e-9)) == 0
                                                                                                                       and n_diff(lambda s: s["rows"]["all9"]["ln1"]["a020"]["real"]["g"].__setitem__("value", 5e-9)) == 1))
    empty_mine = {"rungs": {"final": ["a020"], "n3": [], "small": ["a020"], "large": []}}
    gone = impl.compare(empty_mine, {"rungs": {"final": ["a020"], "small": ["a020"], "large": []}}) if hasattr(impl, "compare") else None
    check("d26 B3: a leaf that is an empty list (rungs.n3 = []) that is removed from law.json is counted in missing_in_json (1, the path is listed), and an empty list that is only in law.json is counted in missing_in_recompute",
          ok_of(lambda: gone["counts"]["missing_in_json"] == 1 and gone["missing_in_json"] == ["rungs.n3"] and gone["counts"]["over_tolerance"] == 0
                        and impl.compare({"rungs": {"final": ["a020"]}}, {"rungs": {"final": ["a020"], "n3": []}})["counts"]["missing_in_recompute"] == 1))

    # ================= d26 B4: main() on a law.json that differs: exit codes, pass, the lists of paths, the config check, an input error
    main_dir = os.path.join(root, "main")
    os.makedirs(main_dir, exist_ok=True)

    def main_run(mut, tag, **kw):
        s = json.loads(json.dumps(stand))
        s["config"] = norm(impl.my_config())
        if mut is not None:
            mut(s)
        law = os.path.join(main_dir, f"law_{tag}.json")
        with open(law, "w") as f:
            json.dump(s, f)
        out = os.path.join(main_dir, f"out_{tag}.json")
        rc = impl.main(["--law_json", law, "--eval_dir", base_eval, "--values_dir", stub_vals, "--longer_json", inp["longer"], "--vl4_dir", inp["vl4_dir"], "--train_dir", inp["train_dir"], "--rungs", rungs_txt, "--n3_rungs", n3_txt, "--out", out])
        return rc, json.load(open(out))
    m0 = safe(lambda: main_run(None, "same"))
    check("d26 B4: main() on the stand-in law.json of this program's own output: exit code 0, pass true, 0 leaves over, none on one side, the config equal", ok_of(lambda: m0 is not None and m0[0] == 0 and m0[1]["pass"] is True and m0[1]["counts"]["over_tolerance"] == 0 and m0[1]["counts"]["missing_in_json"] == 0
                                                                                                         and m0[1]["counts"]["missing_in_recompute"] == 0 and all(x["pass"] for x in m0[1]["config_checks"])))
    m1 = safe(lambda: main_run(bump_leaf(["rows", "all9", "ln1", "a020", "arm", "P_roll", "value"]), "bump"))
    check("d26 B4: main() on a law.json with one value + 1e-6: exit code 1, pass false, one leaf over the tolerance, its path is in mismatches", ok_of(lambda: m1 is not None and m1[0] == 1 and m1[1]["pass"] is False and m1[1]["counts"]["over_tolerance"] == 1
                                                                                                          and [m["path"] for m in m1[1]["mismatches"]] == ["rows.all9.ln1.a020.arm.P_roll.value"]))
    m2 = safe(lambda: main_run(lambda s: s["rows"]["all9"]["ln1"]["a020"]["arm"].pop("E1"), "key"))
    check("d26 B4: main() on a law.json with a key removed (rows.all9.ln1.a020.arm.E1): exit code 1, pass false, its leaves are in missing_in_json (4 of them, the paths are listed)",
          ok_of(lambda: m2 is not None and m2[0] == 1 and m2[1]["pass"] is False and m2[1]["counts"]["missing_in_json"] == 4 and m2[1]["counts"]["over_tolerance"] == 0 and "rows.all9.ln1.a020.arm.E1.value" in m2[1]["missing_in_json"]))
    m3 = safe(lambda: main_run(lambda s: s["config"]["thresholds"].pop("vneg_min"), "cfg"))
    check("d26 B4: main() on a law.json without the config item thresholds.vneg_min: exit code 1, pass false, the config check of the item thresholds is false, no leaf differs", ok_of(lambda: m3 is not None and m3[0] == 1 and m3[1]["pass"] is False and [x["item"] for x in m3[1]["config_checks"] if not x["pass"]] == ["thresholds"]
                                                                                                                       and m3[1]["counts"]["over_tolerance"] + m3[1]["counts"]["missing_in_json"] + m3[1]["counts"]["missing_in_recompute"] == 0))
    m4 = safe(lambda: main_run(lambda s: s["rows"]["all9"]["ln1"]["a020"]["real"]["g"].__setitem__("value", 1e-9), "edge"))
    check("d26 B4: main() on a law.json with a leaf that differs by exactly 1e-9: exit code 0 and pass true (inside the tolerance)", ok_of(lambda: m4 is not None and m4[0] == 0 and m4[1]["pass"] is True))
    m5 = safe(lambda: main_run(lambda s: s["rows"]["all9"]["ln1"]["a020"]["real"]["g"].__setitem__("value", 5e-9), "edge5"))
    check("d26 B4: main() on a law.json with a leaf that differs by 5e-9: exit code 1 and pass false", ok_of(lambda: m5 is not None and m5[0] == 1 and m5[1]["pass"] is False and m5[1]["counts"]["over_tolerance"] == 1))
    check("d26 B4: an input error (an eval folder that does not exist) ends the program with exit code 2", ok_of(lambda: exit2(os.path.join(root, "dmg", "no_such_folder_b4"))))
    check("d26 B4: a law.json without the key config (config_checks false for every item): exit code 1", ok_of(lambda: (lambda r: r[0] == 1 and r[1]["pass"] is False and not any(x["pass"] for x in r[1]["config_checks"]))(main_run(lambda s: s.pop("config"), "nocfg"))))

    # ================= d26 B5: the flags of delta0 through recompute(), at equality and without a valid pair
    def hook_zero(name, size, recon):
        recon = recon.copy()
        if name.endswith(("_ln1", "_ln3", "_bn1", "_bn3")):
            recon[:, 0] = 10.0 * nnn_of(size)
        if name.endswith("_ln3") and size == "a350":
            recon[:, 0] = 0.0
        if name.endswith("_bn3") and size == "ind":
            recon[:5, 0] = 0.0
        return recon
    d_zero = os.path.join(root, "zero", "eval")
    fake_parts(d_zero, final4, n3x, lambda arm, sd, ep, cond, size: (0.0, 0.0), noisy=False, recon_hook=hook_zero, arms=["all9"])
    Vz = safe(lambda: rec(d_zero))
    dz = lambda s: Vz["conditions"]["delta0"][s]
    check("d26 B5: with t = 0 everywhere and equal frame 0 in the n1 and n3 parts, mean |delta0| = 0.0 and n3 minus n1 = 0.0: 0.0 is not larger than 0.10 * 0.0, so both flags are false (a020, a026, a248), the 100 pairs are valid",
          ok_of(lambda: Vz is not None and all(dz(s)["flag_mean_abs"] is False and dz(s)["flag_abs_mean"] is False and dz(s)["abs_mean_delta0"] == 0.0 and dz(s)["mean_abs_delta0"]["value"] == 0.0 and dz(s)["n3_minus_n1_arm"] == 0.0 and dz(s)["n_valid_pairs"] == 100 for s in ("a020", "a026", "a248"))))
    check("d26 B5: pairs without a valid frame 0 (recon of the n3 part is 0 at a350): n_valid_pairs 0, null bands, abs_mean_delta0 and both flags null; five invalid pairs of 100 (ind in bn3) give n_valid_pairs 95, delta0 0.0 and flags false",
          ok_of(lambda: Vz is not None and dz("a350")["n_valid_pairs"] == 0 and dz("a350")["delta0"] == NB and dz("a350")["mean_abs_delta0"] == NB and dz("a350")["abs_mean_delta0"] is None and dz("a350")["flag_mean_abs"] is None and dz("a350")["flag_abs_mean"] is None
                        and dz("ind")["n_valid_pairs"] == 95 and dz("ind")["delta0"]["value"] == 0.0 and dz("ind")["flag_mean_abs"] is False and dz("ind")["flag_abs_mean"] is False))

    # ================= d27 B5 (v2.7): the flags with a negative n3 minus n1 and with a negative delta0 (the absolute values count)
    def hook_equal(name, size, recon):
        recon = recon.copy()
        if name.endswith(("_ln1", "_ln3", "_bn1", "_bn3")):
            recon[:, 0] = 10.0 * nnn_of(size)
        return recon

    def hook_below(name, size, recon):
        recon = recon.copy()
        if name.endswith(("_ln1", "_bn1")):
            recon[:, 0] = 10.0 * nnn_of(size)
        elif name.endswith(("_ln3", "_bn3")):
            recon[:, 0] = 10.0 * nnn_of(size) * math.exp(-0.2)
        return recon
    d_neg = os.path.join(root, "negative", "eval")
    fake_parts(d_neg, final4, n3x, lambda arm, sd, ep, cond, size: (0.0, 0.0), noisy=False, gshift=lambda arm, sd, ep, cond, size: -0.5 if cond in ("ln3", "bn3") else 0.0, recon_hook=hook_equal, arms=["all9"])
    Vn = safe(lambda: rec(d_neg))
    dn = lambda s: Vn["conditions"]["delta0"][s]
    check("d27 B5: n3 minus n1 = -0.5 (the n3 rollouts are 0.5 lower in g) with equal frame 0 in the n1 and n3 parts: mean |delta0| = 0.0 is not larger than 0.10 * |-0.5| = 0.05, so both flags are false (a020, a026, a248); the sign of n3 minus n1 does not count",
          ok_of(lambda: Vn is not None and all(abs(dn(s)["n3_minus_n1_arm"] + 0.5) < 1e-9 and dn(s)["mean_abs_delta0"]["value"] == 0.0 and dn(s)["flag_mean_abs"] is False and dn(s)["flag_abs_mean"] is False for s in ("a020", "a026", "a248"))))
    d_below = os.path.join(root, "below", "eval")
    fake_parts(d_below, final4, n3x, lambda arm, sd, ep, cond, size: (0.0, 0.0), noisy=False, gshift=shift05, recon_hook=hook_below, arms=["all9"])
    Vw = safe(lambda: rec(d_below))
    dw = lambda s: Vw["conditions"]["delta0"][s]
    check("d27 B5: delta0 = -0.2 (the frame 0 of the n3 recon is exp(-0.2) times that of the n1 recon) with n3 minus n1 = 0.05: delta0 is -0.2, mean |delta0| and |mean delta0| are +0.2 (the absolute values), both flags are true (0.2 > 0.10 * 0.05)",
          ok_of(lambda: Vw is not None and all(abs(dw(s)["delta0"]["value"] + 0.2) < 1e-9 and abs(dw(s)["abs_mean_delta0"] - 0.2) < 1e-9 and abs(dw(s)["mean_abs_delta0"]["value"] - 0.2) < 1e-9 and dw(s)["flag_mean_abs"] is True and dw(s)["flag_abs_mean"] is True
                                for s in ("a020", "a026", "a248"))))

    # ================= c27 (v2.7): a start-4 part is read for px/real, px/recon and px/<label> only, so damage in its other members is not looked at (spec 3.3, 15)
    s4_unread_ln = {"a020/z1/copy": lambda v: v[:99], "a020/ahead1/all9_s1_e26": lambda v: v[:, :12], "a020/z1/all9_s1_e27": lambda v: v.reshape(v.shape[0], v.shape[1], 1), "a350/z1/all9_s1_e30": lambda v: np.array([None, 1.0, "x"], dtype=object)}
    s4_unread_bn = {"a026/z1/copy": lambda v: v[:0], "ind/ahead1/all9_s2_e28": lambda v: v[:5]}
    d_s4 = eval_with(base_eval, os.path.join(root, "dmg", "s4_unread", "eval"), changes={"part_all9_s1_ln1s4.npz": lambda a, b: set_array(a, b, s4_unread_ln), "part_all9_s2_bn1s4.npz": lambda a, b: set_array(a, b, s4_unread_bn)})
    V_s4 = safe(lambda: rec(d_s4))
    check("c27 start 4: damage in the members of a start-4 part that are not read (z1/copy with 99 rows or 0 rows, ahead1 with 12 columns or with 5 rows, z1 as a 3-D array or as an object array, in all9_s1_ln1s4 and all9_s2_bn1s4) is not looked at: "
          "the recomputation equals the one of the undamaged parts", ok_of(lambda: V_s4 is not None and Vb is not None and V_s4 == Vb))
    d_s4r = eval_with(base_eval, os.path.join(root, "dmg", "s4_read", "eval"), changes={"part_all9_s1_ln1s4.npz": lambda a, b: set_array(a, b, {"a020/px/all9_s1_e28": lambda v: np.concatenate([v, v[:1]])})})
    check("c27 start 4: damage in a member of a start-4 part that is read (a020/px/all9_s1_e28 with 101 rows against 100) is exit code 2 with one line that names the part", ok_of(lambda: exit2(d_s4r, needle="part_all9_s1_ln1s4.npz")))
    d_s40 = eval_with(base_eval, os.path.join(root, "dmg", "s4_zero", "eval"), changes={"part_all9_s2_bn1s4.npz": cut("a248", 0)})
    check("c27 start 4: a size with 0 episodes in a start-4 part (a248 of all9_s2_bn1s4, all members) is exit code 2 with one line that names the part", ok_of(lambda: exit2(d_s40, needle="part_all9_s2_bn1s4.npz")))

    # ================= c27 C32 (v2.7): a pairs_frame0.json whose json is not an object is an input error, as in analyze_law.py
    for tag, txt in (("a list", "[1, 2, 3]"), ("a string", '"abc"'), ("a number", "7"), ("null", "null")):
        p_ = os.path.join(stub, "f0_" + tag.split()[-1] + ".json")
        with open(p_, "w") as f:
            f.write(txt)
        check(f"c27 C32: a pairs_frame0.json whose json is {tag} (not an object) is an input error: exit code 2 and one line that names the file, nothing written", ok_of(lambda: exit2(base_eval, needle="pairs_frame0.json", extra=["--frame0_json", p_])))

    def frame0_overflow():
        with np.errstate(over="raise"):  # a floating point error raised here means that frame0_cell does not handle the overflow of the mean itself
            return fc({"pairs": {"a020": {"max_abs_diff": [1e308, 1e308], "mean_abs_diff": [0.5, 1.5]}}}, "a020")
    check("c27 C32: frame0_cell on two values of 1e308: the mean of the maxima overflows to inf (the leaf is null in the json, spec 11.4) without an overflow warning, the other values are numbers",
          ok_of(lambda: (lambda r: r is not None and r["mean_of_max"] == float("inf") and r["max_of_max"] == 1e308 and r["mean_of_mean"] == 1.0 and r["n_pairs"] == 2)(frame0_overflow())))

    # ================= c27 C30 (v2.7): no part of the plan with a plan of the rungs at hand; a part of the plan that is a link to nothing
    check("c27 C30: an eval folder with no part of the plan, with a plan of the rungs at hand (--rungs, --n3_rungs): exit code 2 and one line that says there is no part of the plan (the run does not go on with the plan and without parts)",
          ok_of(lambda: exit2(d_only_strays, needle="no part of the plan", extra=["--rungs", rungs_txt, "--n3_rungs", n3_txt])))
    d_dangling = eval_with(base_eval, os.path.join(root, "dmg", "dangling", "eval"), changes={"part_ind_s2_ln1.npz": lambda a, b: os.symlink(os.path.join(root, "dmg", "no_such_part.npz"), b)})
    check("c27 C30: a part of the plan that is a symbolic link to a file that does not exist (part_ind_s2_ln1.npz) is exit code 2 with one line that names the part, it is not left out as if it were not there", ok_of(lambda: exit2(d_dangling, needle="part_ind_s2_ln1.npz")))

    # ================= b26: the same fake parts through analyze_law.py (the analysis of the same version of the specification)
    an = os.path.join(os.path.dirname(os.path.abspath(prog)), "analyze_law.py")
    if not os.path.exists(an):
        check("b26: analyze_law.py is there to run on the v2.6 scenarios", False)
        return
    nb26 = os.path.join(root, "b26", "base", "eval")
    fake_parts(nb26, final4, n3x, random_t, noisy=True, arms=["all9", "ind", "ends2"])

    def run_analysis(name, eval_dir, extra=()):
        """analyze_law.py on an eval folder -> (exit code, path of its law.json, stderr last line)"""
        d_ = os.path.join(root, "b26", name)
        vals = os.path.join(d_, "values")
        cmd = [sys.executable, "-B", an, "--eval_dir", eval_dir, "--values_dir", vals, "--out_dir", os.path.join(d_, "out"), "--longer_json", inp["longer"], "--vl4_dir", inp["vl4_dir"], "--train_dir", inp["train_dir"], "--rungs", rungs_txt, "--n3_rungs", n3_txt, "--no_figures"] + list(extra)
        r = subprocess.run(cmd, capture_output=True, text=True, env=env)
        return r.returncode, os.path.join(vals, "law.json"), (r.stderr.strip().splitlines() or [""])[-1][:300]

    def analysed(name, eval_dir, extra=()):
        rc, law, err = run_analysis(name, eval_dir, extra)
        vals = os.path.dirname(law)
        if rc not in (0, 1) or not os.path.exists(law):
            print("    analyze_law.py exit code", rc, "stderr, last line:", err, flush=True)
            return None, law, None
        ns = argparse.Namespace(eval_dir=eval_dir, law_json=law, longer_json=inp["longer"], vl4_dir=inp["vl4_dir"], values_dir=vals, rungs=rungs_txt, n3_rungs=n3_txt, frame0_json=(extra[extra.index("--frame0_json") + 1] if "--frame0_json" in extra else None))
        try:
            rep, Vx, _ = impl.run_compare(ns)
        except Exception as e:
            print("    exception in run_compare:", repr(e)[:200], flush=True)
            return None, law, None
        return rep, law, (rc, Vx)
    sl = lambda law: json.load(open(law))
    r_a = safe(lambda: analysed("strays", eval_with(nb26, os.path.join(root, "b26", "strays_eval"), extra=strays)))
    check("b26 B-1: stray files in the eval folder (part_all9_s0_ln1.npz, part_all9_s01_ln1.npz, part_all9_s2_nine.npz, part_ind_s0_ln3.npz, an unreadable text file, a folder with a plan-like name): the law.json of analyze_law.py and the recompute agree on every leaf",
          ok_of(lambda: r_a is not None and r_a[0] is not None and clean_rep(r_a[0])))
    dc29n = eval_with(nb26, os.path.join(root, "b26", "c29_eval"), changes={"part_all9_s1_ln3.npz": cut("a350", 99), "part_all9_s1_bn3.npz": cut("ind", 101), "part_all9_s1_ln1.npz": cut("a020", 99)})
    r_b = safe(lambda: analysed("c29", dc29n))
    check("b26 C29: different numbers of episodes in the n1 and n3 part of a350, ind and a020 (spec 8): analyze_law.py does not stop (exit code 1), its delta0 cells of those sizes are null cells (n_valid_pairs 0), and the recompute agrees with its law.json on every leaf",
          ok_of(lambda: r_b is not None and r_b[0] is not None and r_b[2][0] == 1 and clean_rep(r_b[0]) and all(sl(r_b[1])["conditions"]["delta0"][s]["n_valid_pairs"] == 0 and sl(r_b[1])["conditions"]["delta0"][s]["delta0"]["value"] is None for s in ("a350", "ind", "a020"))))
    d30 = eval_with(nb26, os.path.join(root, "b26", "c30_eval"), changes={"part_ind_s0_ln1.npz": cut("a020", 0)})
    rc30, law30, err30 = safe(lambda: run_analysis("c30", d30)) or (None, "", "")
    sl30 = sl(law30) if (rc30 in (0, 1) and os.path.exists(law30)) else None
    if sl30 is None:
        print("    analyze_law.py exit code", rc30, "stderr, last line:", err30, flush=True)
    check("b26 C30: a size with 0 episodes (a020 in part_ind_s0_ln1.npz): analyze_law.py counts the part as a missing part (exit code 1, law.json written, parts_present false with the part name ind_s0_ln1 in its detail)",
          ok_of(lambda: rc30 == 1 and sl30 is not None and sl30["checks"]["parts_present"]["pass"] is False and "ind_s0_ln1" in sl30["checks"]["parts_present"]["detail"] and sl30["checks_pass"] is False))
    check("b26 C30: the recompute on the same parts ends with exit code 2 and one line (spec 15), not with a traceback", ok_of(lambda: sl30 is not None and exit2(d30, needle="part_ind_s0_ln1.npz", law=law30)))

    def nan_a080_both(a, b):
        set_array(a, b, {"a080/px/real": lambda v: with_nan(v, 2, 5)})
    d31 = eval_with(nb26, os.path.join(root, "b26", "c31_eval"), changes={"part_ends2_s1_nine.npz": nan_a080_both, "part_ends2_s2_nine.npz": nan_a080_both})
    r_c = safe(lambda: analysed("c31", d31))
    check("b26 C31: NaN in px/real of a080 in the nine parts: analyze_law.py writes the end a248 (not null) in end_roll and end_one, and the recompute agrees with its law.json on every leaf",
          ok_of(lambda: r_c is not None and r_c[0] is not None and clean_rep(r_c[0]) and all(c["end_roll"] == "a248" and c["end_one"] == "a248" for c in sl(r_c[1])["ends2"]["nine"]["a080"]["labels"].values())))
    r_d = safe(lambda: analysed("c32", nb26, extra=("--frame0_json", f0_path)))
    check("b26 C32: pairs_frame0.json given to both programs: analyze_law.py writes decoded_frame0_difference (a020: 3 pairs, a350: 2 pairs, null for the sizes without a usable cell), and the recompute agrees with its law.json on every leaf",
          ok_of(lambda: r_d is not None and r_d[0] is not None and clean_rep(r_d[0]) and sl(r_d[1])["conditions"]["delta0"]["a020"]["decoded_frame0_difference"]["n_pairs"] == 3 and sl(r_d[1])["conditions"]["delta0"]["a350"]["decoded_frame0_difference"]["n_pairs"] == 2
                        and sl(r_d[1])["conditions"]["delta0"]["ind"]["decoded_frame0_difference"] is None))
    d_s4b = eval_with(nb26, os.path.join(root, "b26", "s4_unread_eval"), changes={"part_all9_s1_ln1s4.npz": lambda a, b: set_array(a, b, s4_unread_ln), "part_all9_s2_bn1s4.npz": lambda a, b: set_array(a, b, s4_unread_bn)})
    r_e = safe(lambda: analysed("s4_unread", d_s4b))
    check("b27 start 4: damage in the members of a start-4 part that are not read (the same edits as c27): analyze_law.py writes its law.json and the recompute agrees with it on every leaf (it does not stop with exit code 2)",
          ok_of(lambda: r_e is not None and r_e[0] is not None and clean_rep(r_e[0])))
    p_obj = os.path.join(root, "b26", "f0_list.json")
    with open(p_obj, "w") as f:
        f.write("[1, 2, 3]")
    rc_obj = safe(lambda: run_analysis("f0_list", nb26, extra=("--frame0_json", p_obj)))
    check("b27 C32: a pairs_frame0.json whose json is a list: analyze_law.py and the recompute both end with exit code 2", ok_of(lambda: rc_obj is not None and rc_obj[0] == 2 and exit2(nb26, needle="pairs_frame0.json", extra=["--frame0_json", p_obj])))


# ------------------------------------------------------------------ self test ------------------------------------------------------------------
def selftest():
    tmp_root = os.path.abspath(os.environ.get("TMPDIR") or os.path.join(ROOT, "runs/lab/size_law/tmp"))
    os.makedirs(tmp_root, exist_ok=True)
    n_ok, n_all = 0, 0
    here_before = sorted(os.listdir(HERE))

    def check(name, cond):
        nonlocal n_ok, n_all
        n_all += 1
        n_ok += int(bool(cond))
        print(f"{'ok  ' if cond else 'FAIL'} {name}", flush=True)
    me = open(os.path.abspath(__file__)).read()
    # (a) imports
    check("a: this file imports only the allowed modules and none of analyze_law, law_report, ms_lib, law_plan, select_rungs, law_synth, analyze_*", independence_checks()["pass"])
    for bad in ("import ms_lib", "from analyze_law import main", "import law_synth", "import law_plan", "import analyze_longer", "from select_rungs import select_rungs", "import law_report", "import scipy"):
        check(f"a: a copy with `{bad}` is refused", not independence_checks(me + "\n" + bad + "\n")["pass"])
    check("a: the whole file has no import of the forbidden modules (read from its own source)", not [n for n in imported_names(me) if is_forbidden(n)])
    with tempfile.TemporaryDirectory(dir=tmp_root) as tmp:
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", OMP_WAIT_POLICY="PASSIVE")
        # ---------------- (c) hand inputs derived by formula
        final = ["a020", "a015", "a012", "a010", "a300", "a350", "a420", "a500"]
        n3 = ["a015", "a010"]
        EPS = 1e-9
        t1 = {"a020": 0.0, "a015": 1.0, "a012": 0.5, "a010": 2.0 / 3.0 + EPS, "a300": 1.0 / 3.0 - EPS, "a350": 1.0 / 3.0 + EPS, "a420": 1.0 / 3.0 + EPS, "a500": 2.0 / 3.0 - EPS}
        t3 = {"a015": 2.0 / 3.0 - EPS, "a010": 2.0 / 3.0 + EPS}
        t_ind = {"a010": 1.0 / 3.0 - EPS, "a500": 1.0 / 3.0 + EPS}

        def t_hand(arm, sd, ep, cond, size):
            if cond == "nine":
                return 0.0, 0.0
            if arm == "ind":
                return t_ind.get(size, 0.6), 0.1
            if cond == "ln3":
                return t3[size], t3[size]
            if cond in ("bn1", "bn1s4", "bn3"):
                return 0.2, 0.1
            if arm != "all9":
                return t1.get(size, 0.0), 0.0
            if size == "a350" and sd == 1 and ep == 26 and cond == "ln1":
                return 1.0 / 3.0 - EPS, 1.0 / 3.0 - EPS
            if cond == "ln1s4":
                return 0.0, 0.0
            return t1[size], t1[size] / 2.0

        def e_hand(arm, sd, ep, cond, size):
            return 1.0 if (arm == "all9" and cond == "ln1" and size == "a300") else 0.5
        hd = os.path.join(tmp, "hand")
        def g_hand(arm, sd, ep, cond, size):
            return 0.25 if (arm == "ends2" and cond == "ln1" and size == "a012") else 0.0
        written = fake_parts(os.path.join(hd, "eval"), final, n3, t_hand, efn=e_hand, gshift=g_hand, noisy=False)
        inp = fake_inputs(os.path.join(hd, "in"))
        parts = read_parts(os.path.join(hd, "eval"))
        longer = json.load(open(inp["longer"]))
        V, rungs = recompute(parts, longer, inp["vl4_dir"])
        check(f"c: the fake parts ({len(written)}) are read, rungs.final {rungs['final']} rungs.n3 {rungs['n3']} small {rungs['small']} large {rungs['large']}",
              rungs["final"] == final and rungs["n3"] == n3 and rungs["small"] == ["a020", "a015", "a012", "a010"] and rungs["large"] == ["a300", "a350", "a420", "a500"])
        ref = V["reference"]
        check("c: R = 120 * NNN and R4 = 80 * NNN (Real 10 * NNN everywhere)", all(abs(ref["n1"][s]["R"] - 120.0 * nnn_of(s)) < 1e-9 and abs(ref["n1"][s]["R4"] - 80.0 * nnn_of(s)) < 1e-9 for s in ref["n1"]) and ref["n1"]["a020"]["part"] == "part_all9_s1_ln1.npz" and ref["old"]["a060"]["part"] == "part_ends2_s1_nine.npz")
        rw = V["rows"]
        d_ok = all(abs(rw["all9"]["ln1"][s]["d"] - abs(math.log(nnn_of(s) / (26.0 if area(s) < 1 else 248.0)))) < 1e-12 for s in final)
        check("c: d = |ln(NNN_s / NNN_edge)| for the ladder rows of all9, d4 the same at the start step 4", d_ok and all(abs(rw["all9"]["ln1s4"][s]["d4"] - rw["all9"]["ln1"][s]["d"]) < 1e-12 for s in final))
        check("c: mid4L takes the edge a060 or a160 from the kind old, ind takes ind", rw["mid4L"]["ln1"]["a020"]["edge"] == "a060" and rw["mid4L"]["ln1"]["a020"]["R_edge_kind"] == "old" and abs(rw["mid4L"]["ln1"]["a020"]["d"] - math.log(60 / 20.0)) < 1e-12
              and rw["mid4L"]["ln1"]["a350"]["edge"] == "a160" and rw["ind"]["ln1"]["a350"]["edge"] == "ind" and rw["ind"]["ln1"]["a350"]["R_edge_kind"] == "n1" and abs(rw["ind"]["ln1"]["a350"]["d"] - math.log(3.5)) < 1e-12)
        check("c: sign +1 below the range and -1 above it, side small and large", rw["all9"]["ln1"]["a020"]["sgn"] == 1 and rw["all9"]["ln1"]["a020"]["side"] == "small" and rw["all9"]["ln1"]["a350"]["sgn"] == -1 and rw["all9"]["ln1"]["a350"]["side"] == "large")
        ind_row = rw["all9"]["bn1"]["ind"]
        check("c: the in-range baseline ind takes the nearer end by R (a248: ln(2.48) = 0.908 < ln(1 / 0.26) = 1.347), a026 and a248 have d = 0 and a null u", ind_row["edge"] == "a248" and ind_row["sgn"] == -1 and ind_row["inside_range"] is True and abs(ind_row["d"] - math.log(2.48)) < 1e-12
              and rw["all9"]["bn1"]["a026"]["d"] == 0.0 and rw["all9"]["bn1"]["a026"]["arm"]["u_roll"] == NULL_BAND and rw["all9"]["bn1"]["a248"]["d"] == 0.0 and rw["all9"]["bn1"]["a248"]["sgn"] == -1)
        us = [rw["all9"]["ln1"]["a015"]["labels"][l]["u_roll"]["value"] for l in rw["all9"]["ln1"]["a015"]["labels"]]
        check("c: item 2, P at the ratio of the end size (t = 1): every u = 1 within 1e-12 in all draws, class clamped", all(abs(u - 1.0) < 1e-12 for u in us) and V["classes"]["ln1"]["a015"]["roll"]["class"] == "clamped"
              and abs(rw["all9"]["ln1"]["a015"]["arm"]["u_roll"]["lo"] - 1.0) < 1e-12 and abs(rw["all9"]["ln1"]["a015"]["arm"]["u_roll"]["hi"] - 1.0) < 1e-12)
        check("c: item 1, P equal to Enc->Dec (t = 0): g = u = 0 and class kept", abs(rw["all9"]["ln1"]["a020"]["arm"]["g_roll"]["value"]) < 1e-15 and abs(rw["all9"]["ln1"]["a020"]["arm"]["u_roll"]["value"]) < 1e-15 and V["classes"]["ln1"]["a020"]["roll"]["class"] == "kept")
        cl = V["classes"]
        check("c: item 3, t = 0.5 gives partial", cl["ln1"]["a012"]["roll"]["class"] == "partial")
        check("c: item 3, t = 1/3 - 1e-9 gives kept and t = 1/3 + 1e-9 gives partial", cl["ln1"]["a300"]["roll"]["class"] == "kept" and cl["ln1"]["a420"]["roll"]["class"] == "partial")
        check("c: item 3, one label at 1/3 - 1e-9 and nine at 1/3 + 1e-9 gives undetermined (a350)", cl["ln1"]["a350"]["roll"]["class"] == "undetermined" and cl["ln1"]["a350"]["roll"]["values"].count(None) == 0 and sum(1 for v in cl["ln1"]["a350"]["roll"]["values"] if v < THIRD) == 1)
        check("c: item 3, 2/3 - 1e-9 gives partial and 2/3 + 1e-9 gives clamped (ln1 a500, a010 and ln3 a015, a010)", cl["ln1"]["a500"]["roll"]["class"] == "partial" and cl["ln1"]["a010"]["roll"]["class"] == "clamped" and cl["ln3"]["a015"]["roll"]["class"] == "partial" and cl["ln3"]["a010"]["roll"]["class"] == "clamped")
        check("c: the classes of ln3 exist for rungs.n3 only and ln1s4 has no one-step class", sorted(cl["ln3"]) == sorted(n3) and sorted(cl["ln1s4"]) == sorted(final) and all("one" not in c for c in cl["ln1s4"].values()) and all(c["roll"]["class"] == "kept" for c in cl["ln1s4"].values()))
        check("c: the one step (t / 2 for all9 ln1) is classified separately", cl["ln1"]["a015"]["one"]["class"] == "partial" and cl["ln1"]["a020"]["one"]["class"] == "kept" and cl["ln1"]["a010"]["one"]["class"] == "partial")
        hy = V["hypotheses"]
        check("c: V-neg: ind u of 0.6 passes, 1/3 - 1e-9 (a010) does not pass and 1/3 + 1e-9 (a500) passes, the value is stored for every rung",
              V["vneg"]["a020"]["pass"] is True and abs(V["vneg"]["a020"]["u_ind"]["value"] - 0.6) < 1e-12 and V["vneg"]["a010"]["pass"] is False and V["vneg"]["a500"]["pass"] is True and abs(V["vneg"]["a010"]["u_ind"]["value"] - (1.0 / 3.0 - EPS)) < 1e-12)
        check("c: the rung that failed V-neg (a010) is not in used_rungs, vneg_pass keeps the value, the others are used", hy["sides"]["small"]["used_rungs"] == ["a020", "a015", "a012"] and hy["sides"]["small"]["vneg_pass"]["a010"] is False and hy["sides"]["large"]["used_rungs"] == ["a300", "a350", "a420", "a500"])
        check("c: farthest used rung is the one with the largest d (small a012 as a010 is left out, large a500), nearest the smallest d (a020, a300)", hy["sides"]["small"]["farthest"] == "a012" and hy["sides"]["small"]["nearest"] == "a020" and hy["sides"]["large"]["farthest"] == "a500" and hy["sides"]["large"]["nearest"] == "a300"
              and abs(hy["sides"]["small"]["d_ln1"]["a012"] - math.log(26 / 12.0)) < 1e-12 and "a010" not in hy["sides"]["small"]["d_ln1"])
        check("c: H-law uses the farthest used rungs (a012 partial, a500 partial): false_part true, mark false, has_n3 false for both", hy["h_law"]["mark"] == "false" and hy["h_law"]["per_side"]["small"]["class_ln1"] == "partial" and hy["h_law"]["per_side"]["large"]["class_ln1"] == "partial"
              and hy["h_law"]["per_side"]["small"]["has_n3"] is False and hy["h_law"]["per_side"]["small"]["class_ln3"] is None and hy["h_law"]["used_sides"] == ["small", "large"])
        g_far_s, g_near_s = 0.5 * math.log(26 / 12.0), 0.0
        g_far_l, g_near_l = (2.0 / 3.0 - EPS) * math.log(500 / 248.0), (1.0 / 3.0 - EPS) * math.log(300 / 248.0)
        hr = hy["h_range"]
        check("c: H-range per side: g_far - g_near by formula, both seeds at least 0.10, the far rungs are partial: true", hr["mark"] == "true" and hr["range_sides"] == ["small", "large"] and abs(hr["per_side"]["small"]["diff"]["1"] - (g_far_s - g_near_s)) < 1e-9
              and abs(hr["per_side"]["large"]["diff"]["2"] - (g_far_l - g_near_l)) < 1e-9 and hr["per_side"]["small"]["both_diff_ge_gap"] and hr["per_side"]["large"]["both_diff_ge_gap"] and hr["h_law_true_condition"] is False)
        hm = hy["h_motion"]
        check("c: H-motion: E1 1.0 in both seeds at a300 makes false_condition true and true_condition false (mark false), the V-neg variant keeps a300 and agrees; E1 0.5 elsewhere",
              hm["per_rung"]["a300"]["both_ge_e1_false"] is True and hm["per_rung"]["a300"]["e1_seed"]["1"] == 1.0 and hm["per_rung"]["a020"]["e1_seed"]["2"] == 0.5 and hm["per_rung"]["a020"]["both_le_e1_true"] is True and hm["mark"] == "false"
              and hm["variant_vneg_pass_rungs_only"]["mark"] == "false" and "a010" not in hm["variant_vneg_pass_rungs_only"]["per_rung"] and "a010" in hm["per_rung"])
        h3 = V["ends2"]["h_e3"]
        h3v = h3["variant_all_final_rungs"]
        check("c: H-E3 (spec v2.1, choice C7): the main reading uses the farthest used rungs (a012 and a500), delta g of a012 = 0.25 in both seeds: both_abs_ge_false, mark false",
              h3["used_sides"] == ["small", "large"] and h3["per_side"]["small"]["farthest"] == "a012" and all(abs(h3["per_side"]["small"]["dg"][k] - 0.25) < 1e-9 for k in ("1", "2")) and h3["per_side"]["small"]["both_abs_ge_false"] is True
              and h3["per_side"]["large"]["farthest"] == "a500" and h3["mark"] == "false")
        check("c: H-E3 variant_all_final_rungs uses the farthest final rungs (a010 and a500), delta g = 0 there, so the variant is true", h3v["used_sides"] == ["small", "large"] and h3v["per_side"]["small"]["farthest"] == "a010" and h3v["per_side"]["large"]["farthest"] == "a500"
              and all(abs(h3v["per_side"]["small"]["dg"][k]) < 1e-9 for k in ("1", "2")) and h3v["mark"] == "true" and h3v["true_condition"] is True and h3v["false_condition"] is False)
        check("c: delta g of the ladder is the ends2 minus the all9 seed value of g_roll (0.25 at a012, 0 elsewhere)", all(abs(V["ends2"]["delta_g"]["a012"]["seeds"][k]["value"] - 0.25) < 1e-9 for k in ("1", "2")) and all(abs(V["ends2"]["delta_g"][r]["seeds"]["1"]["value"]) < 1e-9 for r in ("a020", "a010", "a500"))
              and V["ends2"]["delta_g"]["a020"]["eval_gpu"] == {"all9": ["NVIDIA GeForce RTX 3090 Ti"] * 2, "ends2": ["NVIDIA GeForce RTX 3090"] * 2} and V["ends2"]["delta_g"]["a020"]["vl4_largest_abs_diff"] == {"RTX 3090 Ti": 2.8e-4, "RTX 3090": 2.4e-7})
        # the pure functions at the thresholds
        check("c: classify_roll at exactly 1/3 and 2/3 with literals (kept at 1/3, clamped at 2/3), one band hi 1e-9 above 1/3 is not kept",
              classify_roll([1.0 / 3.0] * 10, [(0.0, 1.0 / 3.0), (0.0, 1.0 / 3.0)])[0] == "kept" and classify_roll([2.0 / 3.0] * 10, [(2.0 / 3.0, 1.0), (2.0 / 3.0, 1.0)])[0] == "clamped"
              and classify_roll([1.0 / 3.0] * 10, [(0.0, 1.0 / 3.0 + 1e-9), (0.0, 1.0 / 3.0)])[0] != "kept")
        check("c: classify_end with u = 1/3 and bands in [-1/3, 1/3] is kept (kept first), toward at u = 1/3 with band lo 1/3, away at -1/3", classify_end([1.0 / 3.0] * 10, [(-THIRD, THIRD)] * 2)[0] == "kept"
              and classify_end([THIRD] * 10, [(THIRD, 0.9)] * 2)[0] == "toward" and classify_end([-THIRD] * 10, [(-0.9, -THIRD)] * 2)[0] == "away" and classify_end([0.5] * 10, [(THIRD, 0.9), (0.2, 0.9)])[0] == "undetermined")
        check("c: vneg_pass(1/3) is False and vneg_pass(1/3 + 1e-9) is True", vneg_pass(1.0 / 3.0) is False and vneg_pass(1.0 / 3.0 + 1e-9) is True and vneg_pass(None) is None)
        hm = h_motion(["a"], ["a"], {"a": {1: 0.80, 2: 0.80}})
        hm2 = h_motion(["a"], ["a"], {"a": {1: 1.0, 2: 1.0}})
        check("c: H-motion E1 0.80 in both seeds is true, 1.0 in both seeds is false", hm["mark"] == "true" and hm["per_rung"]["a"]["both_le_e1_true"] and hm2["mark"] == "false" and hm2["per_rung"]["a"]["both_ge_e1_false"])
        sd_ = {"small": {"rungs": ["x", "y"], "vneg_pass": {}, "used_rungs": ["x", "y"], "used": True, "range_side": True, "d_ln1": {}, "farthest": "y", "nearest": "x"}, "large": {"used": False, "range_side": False, "farthest": None, "nearest": None}}
        hr = h_range(sd_, {"y": "partial"}, {"x": {1: 0.0, 2: 0.0}, "y": {1: 0.10, 2: 0.10}}, False)
        check("c: H-range g_far = 0.10 and g_near = 0.0 gives both_diff_ge_gap and a true mark when the far rung is partial", hr["per_side"]["small"]["both_diff_ge_gap"] is True and hr["mark"] == "true")
        h3 = h_e3_core({"small": "y"}, {"y": {1: 0.10, 2: -0.10}})
        h3b = h_e3_core({"small": "y"}, {"y": {1: 0.20, 2: -0.20}})
        check("c: H-E3 with |dg| = 0.10 is true and with |dg| = 0.20 is false", h3["mark"] == "true" and h3b["mark"] == "false")
        he1 = h_e1({"a040": "kept", "a060": "toward", "a080": "kept", "ind": "kept", "a125": "kept", "a160": "kept", "a200": "kept"})
        he1b = h_e1({"a040": "kept", "a060": "toward", "a080": "kept", "ind": "away", "a125": "kept", "a160": "kept", "a200": "kept"})
        he1c = h_e1({s: "kept" for s in S_IN})
        check("c: H-E1 with one middle size toward is undetermined, with two it is false, with all seven kept it is true", he1["mark"] == "undetermined" and he1b["mark"] == "false" and he1c["mark"] == "true")
        he2 = h_e2({"a060": {1: 0.4, 2: 0.4}, "a080": {1: 1.0 / 3.0, 2: 1.0 / 3.0}, "ind": {1: 0.9, 2: 0.1}, "a125": {1: 0.1, 2: 0.1}, "a160": {1: 0.0, 2: 0.0}})
        check("c: H-E2 counts both seeds at least 1/3 (0.4 and exactly 1/3 count): two of five is true", he2["n_middle_both_ge_third"] == 2 and he2["mark"] == "true")
        check("c: delta0 flag is false when abs mean delta0 equals 0.10 * |difference| and true above it", delta0_flag(0.1 * 2.0, 2.0) is False and delta0_flag(0.1 * 2.0 + 1e-12, 2.0) is True and delta0_flag(None, 1.0) is None)
        # ends2 at t = 0
        e2 = V["ends2"]
        check("c: item 1 for ends2, P equal to Enc->Dec (t = 0): u_end = 0 and class kept for the seven sizes, rollout and one step", all(e2["nine"][s]["class_roll"]["class"] == "kept" and e2["nine"][s]["class_one"]["class"] == "kept" and abs(e2["nine"][s]["seeds"]["1"]["u_end_roll"]["value"]) < 1e-15 for s in S_IN) and e2["h_e1"]["mark"] == "true")
        check("c: a080 at t = 0 (L = 0 is not above 0) goes to a026", e2["nine"]["a080"]["labels"]["ends2_s1_e26"]["end_roll"] == "a026" and e2["nine"]["a080"]["e"] is None and e2["nine"]["a080"]["d_end"] is None)
        check("c: the nearer end e of the other sizes is by name (a040 a060 a026, ind a125 a160 a200 a248), d_end_to_a026 = |ln(NNN_s / 26)|", [e2["nine"][s]["e"] for s in S_IN] == ["a026", "a026", None, "a248", "a248", "a248", "a248"] and all(abs(e2["nine"][s]["d_end_to_a026"] - abs(math.log(nnn_of(s) / 26.0))) < 1e-12 and abs(e2["nine"][s]["d_end_to_a248"] - abs(math.log(nnn_of(s) / 248.0))) < 1e-12 for s in S_IN))
        # (c) item 2 for ends2, 9 (conditions), 10 (a080): own data sets
        pat2 = {"a040": 1.0, "a060": 1.0, "ind": 1.0, "a125": 1.0, "a160": 1.0, "a200": 1.0}

        def t_e2(arm, sd, ep, cond, size):
            if cond == "nine":
                if size == "a080":
                    return (-0.2, -0.2) if sd == 1 else (0.2, 0.2)
                return pat2.get(size, 0.0), 0.0
            return 0.3, 0.3
        def real_h(kind, size, arr):
            arr = arr.copy()
            arr[:, 0] *= 2.0
            arr[:, 4] *= 0.5
            return arr
        d2 = os.path.join(tmp, "hand2")
        fake_parts(os.path.join(d2, "eval"), final, n3, t_e2, noisy=False, arms=["all9", "ind", "ends2"], real_hook=real_h)
        V2, _ = recompute(read_parts(os.path.join(d2, "eval")), longer, inp["vl4_dir"])
        r40, r4s = V2["rows"]["all9"]["ln1"]["a020"], V2["rows"]["all9"]["ln1s4"]["a020"]
        check("c: copy rows (choice C17): start 0 gives P_k = R(0) / R(k) (real 0 is twice, real 4 half of the rest: 2.0, and 4.0 at k = 4); start 4 gives copy = real(4) / real(k) = 0.5 and copy_from0 = real(0) / real(k) = 2.0 for k = 5..12, no copy_hold",
              abs(r40["copy"]["P_k"]["1"]["value"] - 2.0) < 1e-12 and abs(r40["copy"]["P_k"]["4"]["value"] - 4.0) < 1e-12 and all(abs(r4s["copy"]["P_k"][str(k)]["value"] - 0.5) < 1e-12 and abs(r4s["copy_from0"]["P_k"][str(k)]["value"] - 2.0) < 1e-12 for k in range(5, 13))
              and "copy_hold" not in r4s and sorted(r4s["copy"]["P_k"]) == sorted(str(k) for k in range(5, 13)) and abs(r4s["d4"] - abs(math.log(20 / 26.0))) < 1e-12 and abs(r40["R_s"] - 115.0 * 20) < 1e-9 and abs(r4s["R4_s"] - 80.0 * 20) < 1e-9)
        n2 = V2["ends2"]["nine"]
        check("c: item 2 for ends2, P at the ratio of the nearer end (t = 1): u_end = 1 within 1e-12 and class toward", all(abs(n2[s]["seeds"]["2"]["u_end_roll"]["value"] - 1.0) < 1e-12 and n2[s]["class_roll"]["class"] == "toward" for s in pat2) and all(n2[s]["class_one"]["class"] == "kept" for s in pat2))
        d026_080, d248_080 = math.log(80 / 26.0), math.log(248 / 80.0)
        c80 = n2["a080"]["labels"]
        check("c: item 10, a080 with L = -0.2 goes to a026 (u_end = 0.2 / d026) and with L = +0.2 to a248 (u_end = 0.2 / d248), u_end >= 0 in every draw", c80["ends2_s1_e26"]["end_roll"] == "a026" and c80["ends2_s2_e26"]["end_roll"] == "a248"
              and abs(c80["ends2_s1_e26"]["u_end_roll"]["value"] - 0.2 / d026_080) < 1e-12 and abs(c80["ends2_s2_e26"]["u_end_roll"]["value"] - 0.2 / d248_080) < 1e-12
              and c80["ends2_s1_e26"]["u_end_roll"]["lo"] >= 0.0 and c80["ends2_s2_e26"]["u_end_roll"]["lo"] >= 0.0 and abs(c80["ends2_s1_e26"]["g_end_roll"]["value"] - 0.2) < 1e-12)
        check("c: item 10, the end a026 has the d = 0 rows: a026 in the ends2 ladder is not a rung, ind (baseline of all9) picks the nearer end by R", V2["rows"]["all9"]["bn1"]["ind"]["edge"] == "a248")
        # item 9: conditions
        def t_cond(arm, sd, ep, cond, size):
            return 0.3, 0.1

        def shift(arm, sd, ep, cond, size):
            return 0.05 if cond in ("ln3", "bn3") else 0.07 if cond in ("ln1s4", "bn1s4") else 0.0

        def hook(name, size, recon):
            if name.endswith("_ln3") or name.endswith("_bn3"):
                recon = recon.copy()
                recon[:, 0] = 10.0 * nnn_of(size) * math.exp(0.2)
            elif name.endswith("_ln1") or name.endswith("_bn1"):
                recon = recon.copy()
                recon[:, 0] = 10.0 * nnn_of(size)
            return recon
        d3 = os.path.join(tmp, "hand3")
        fake_parts(os.path.join(d3, "eval"), final, n3, t_cond, gshift=shift, noisy=False, recon_hook=hook, arms=["all9", "ind", "ends2"])
        V3, _ = recompute(read_parts(os.path.join(d3, "eval")), longer, inp["vl4_dir"])
        cd = V3["conditions"]
        check("c: item 9, roll_n3 = roll_n1 * exp(sgn * 0.05) gives n3_minus_n1 = 0.05 for the seeds and the arm (rungs.n3 and the baseline sizes)", sorted(cd["n3_minus_n1"]) == sorted(n3 + BASELINE) and all(abs(c["arm"]["value"] - 0.05) < 1e-12 and abs(c["seeds"]["1"]["value"] - 0.05) < 1e-12 and abs(c["seeds"]["2"]["lo"] - 0.05) < 1e-12 for c in cd["n3_minus_n1"].values()))
        check("c: item 9, the start-4 rollout shifted by 0.07 gives first8, same_steps and full = 0.07 (all rungs and baseline sizes)", sorted(cd["start4_minus_start0"]) == sorted(final + BASELINE) and all(abs(v[k]["arm"]["value"] - 0.07) < 1e-12 and abs(v[k]["seeds"]["2"]["value"] - 0.07) < 1e-12 for v in cd["start4_minus_start0"].values() for k in ("first8", "same_steps", "full")))
        d0 = cd["delta0"]
        check("c: item 9, recon_n3[:, 0] = recon_n1[:, 0] * exp(0.2) gives delta0 = 0.2, mean |delta0| = 0.2, 100 valid pairs, and the flags follow the strict rule", all(abs(d0[s]["delta0"]["value"] - 0.2) < 1e-12 and abs(d0[s]["mean_abs_delta0"]["value"] - 0.2) < 1e-12 and d0[s]["n_valid_pairs"] == 100
                                                                                        and d0[s]["flag_mean_abs"] is delta0_flag(0.2, d0[s]["n3_minus_n1_arm"]) and d0[s]["flag_abs_mean"] is True and d0[s]["decoded_frame0_difference"] is None for s in d0) and sorted(d0) == sorted(n3 + BASELINE))
        # variant of the choice C16 (spec 6, 9, 11.2, 11.3): the n3 Real is scaled by F, so the d of an n3 row differs from the d of the n1 row of the same size
        F3 = {"a015": math.exp(0.5 * math.log(26 / 15.0)), "a012": math.exp(-0.5 * math.log(26 / 12.0)), "a300": 300 / 248.0, "a350": 350 / 248.0, "a026": 1.0, "a248": 1.0, "ind": 1.2}
        final4, n34 = ["a020", "a015", "a012", "a300", "a350"], ["a015", "a012", "a300", "a350"]
        tv = {"a015": (0.9, 0.1), "a012": (0.25, 0.30), "a300": ((1.0 / 3.0 + EPS) / 2.0, 0.5), "a350": ((1.0 / 3.0 - EPS) / 2.0, 0.2)}

        def t_var(arm, sd, ep, cond, size):
            if arm == "ind":
                return 0.6, 0.1
            if cond == "ln3":
                return tv[size]
            if cond in ("bn1", "bn1s4", "bn3"):
                return 0.2, 0.1
            return 0.0, 0.0

        def real_v(kind, size, arr):
            return arr * F3[size] if kind == "n3" else arr
        edge_of = lambda sz: "a026" if area(sz) < 1.0 else "a248"
        dd = lambda sz, e, fs, fe: abs(math.log((nnn_of(sz) * fs) / (nnn_of(e) * fe)))
        d1v = {sz: dd(sz, edge_of(sz), 1.0, 1.0) for sz in final4}
        d3v = {sz: dd(sz, edge_of(sz), F3[sz], F3[edge_of(sz)]) for sz in n34}
        r_of = {sz: d3v[sz] / d1v[sz] for sz in n34}
        d4v = os.path.join(tmp, "hand4")
        fake_parts(os.path.join(d4v, "eval"), final4, n34, t_var, noisy=False, arms=["all9", "ind", "ends2"], real_hook=real_v)
        V4, _ = recompute(read_parts(os.path.join(d4v, "eval")), longer, inp["vl4_dir"])
        r4 = V4["rows"]["all9"]
        check("c: variant data: d of the n3 row over d of the n1 row is 0.5 (a015), 1.5 (a012), 2 (a300), 2 (a350) by formula", all(abs(r_of[sz] - r) < 1e-12 for sz, r in (("a015", 0.5), ("a012", 1.5), ("a300", 2.0), ("a350", 2.0))))
        has_v = [(a, c) for a, cs in V4["rows"].items() for c, rws in cs.items() if any("variant_d_n1" in rw_ for rw_ in rws.values())]
        vkeys = lambda rw_: sorted(rw_["variant_d_n1"]) == ["arm", "d", "labels", "seeds"] and sorted(rw_["variant_d_n1"]["arm"]) == ["u_one", "u_roll"] and all(sorted(x) == ["u_one", "u_roll"] for x in list(rw_["variant_d_n1"]["labels"].values()) + list(rw_["variant_d_n1"]["seeds"].values()))
        check("c: variant (C16): only the rows of ln3 and bn3 of all9 hold variant_d_n1, with the keys d, labels, seeds, arm and only u_roll and u_one in a label, a seed and the arm",
              has_v == [("all9", "ln3"), ("all9", "bn3")] and all(vkeys(rw_) for c in ("ln3", "bn3") for rw_ in r4[c].values()) and len(r4["ln3"]["a015"]["variant_d_n1"]["labels"]) == 10 and sorted(r4["ln3"]["a015"]["variant_d_n1"]["seeds"]) == ["1", "2"])
        check("c: variant d of an ln3 row is the d of the ln1 row of the same size (|ln(NNN_s / NNN_edge)|), the d of the row itself is |ln(NNN_s F_s / (NNN_e F_e))| and differs",
              all(abs(r4["ln3"][sz]["variant_d_n1"]["d"] - d1v[sz]) < 1e-12 and abs(r4["ln1"][sz]["d"] - d1v[sz]) < 1e-12 and abs(r4["ln3"][sz]["d"] - d3v[sz]) < 1e-12 and abs(r4["ln3"][sz]["d"] - r4["ln3"][sz]["variant_d_n1"]["d"]) > 0.05 for sz in n34))
        ok_u, ok_main = True, True
        for sz in n34:
            rw_ = r4["ln3"][sz]
            vv = rw_["variant_d_n1"]
            for key, t in (("u_roll", tv[sz][0]), ("u_one", tv[sz][1])):
                bs = [x[key] for x in vv["labels"].values()] + [x[key] for x in vv["seeds"].values()] + [vv["arm"][key]]
                ok_u = ok_u and all(abs(b["value"] - t * r_of[sz]) < 1e-12 and abs(b["lo"] - t * r_of[sz]) < 1e-12 and abs(b["hi"] - t * r_of[sz]) < 1e-12 and b["nan_draws"] == 0 for b in bs)
                ok_main = ok_main and all(abs(x[key]["value"] - t) < 1e-12 for x in list(rw_["labels"].values()) + list(rw_["seeds"].values()) + [rw_["arm"]])
        check("c: variant u_roll and u_one of every label, seed and the arm are t * d3 / d1 by formula (the g draws are those of the row, only d changes), the main u stays t", ok_u and ok_main)
        cv4, cm4 = V4["classes_variant_d_n1"], V4["classes"]["ln3"]
        check("c: classes_variant_d_n1 has ln3 for rungs.n3 with the keys roll and one. Rollout classes: a015 partial (0.45), a012 partial (0.375), a300 partial (1/3 + 1e-9), a350 kept (1/3 - 1e-9), the main classes are clamped, kept, kept, kept",
              sorted(cv4) == ["ln3"] and sorted(cv4["ln3"]) == sorted(n34) and all(sorted(c) == ["one", "roll"] for c in cv4["ln3"].values())
              and {sz: cv4["ln3"][sz]["roll"]["class"] for sz in n34} == {"a015": "partial", "a012": "partial", "a300": "partial", "a350": "kept"} and {sz: cm4[sz]["roll"]["class"] for sz in n34} == {"a015": "clamped", "a012": "kept", "a300": "kept", "a350": "kept"}
              and all(abs(v - tv[sz][0] * r_of[sz]) < 1e-12 for sz in n34 for v in cv4["ln3"][sz]["roll"]["values"]) and cv4["ln3"]["a015"]["roll"]["labels"] == cm4["a015"]["roll"]["labels"] and sorted(cv4["ln3"]["a015"]["roll"]["seed_bands"]) == ["1", "2"])
        check("c: classes_variant_d_n1 one step: a015 kept (0.05), a012 partial (0.45), a300 clamped (1.0), a350 partial (0.4), the main one step classes are kept, kept, partial, kept",
              {sz: cv4["ln3"][sz]["one"]["class"] for sz in n34} == {"a015": "kept", "a012": "partial", "a300": "clamped", "a350": "partial"} and {sz: cm4[sz]["one"]["class"] for sz in n34} == {"a015": "kept", "a012": "kept", "a300": "partial", "a350": "kept"})
        hl4 = V4["hypotheses"]["h_law"]
        check("c: H-law main is true (the farthest used rungs a012 and a350 are kept in ln1, ln3 and ln1s4), the variant has the keys mark, per_side, true_condition, false_condition and is undetermined (class_ln3 partial at a012, kept at a350)",
              hl4["mark"] == "true" and hl4["per_side"]["small"]["farthest"] == "a012" and hl4["per_side"]["large"]["farthest"] == "a350" and sorted(hl4["variant_d_n1"]) == ["false_condition", "mark", "per_side", "true_condition"]
              and hl4["variant_d_n1"]["mark"] == "undetermined" and hl4["variant_d_n1"]["true_condition"] is False and hl4["variant_d_n1"]["false_condition"] is False
              and hl4["variant_d_n1"]["per_side"]["small"]["class_ln3"] == "partial" and hl4["variant_d_n1"]["per_side"]["large"]["class_ln3"] == "kept" and hl4["per_side"]["small"]["class_ln3"] == "kept")
        d3_ind, d1_ind = math.log(248 / (100 * 1.2)), math.log(2.48)
        b3 = r4["bn3"]
        check("c: variant of the baseline bn3: ind has the d of bn1 (ln 2.48) while the row has ln(248 / 120), u = 0.2 d3 / d1. a026 and a248 have variant d 0.0 and a null u band",
              abs(b3["ind"]["d"] - d3_ind) < 1e-12 and abs(b3["ind"]["variant_d_n1"]["d"] - d1_ind) < 1e-12 and abs(r4["bn1"]["ind"]["d"] - d1_ind) < 1e-12 and abs(b3["ind"]["variant_d_n1"]["arm"]["u_roll"]["value"] - 0.2 * d3_ind / d1_ind) < 1e-12
              and abs(b3["ind"]["variant_d_n1"]["arm"]["u_one"]["value"] - 0.1 * d3_ind / d1_ind) < 1e-12 and abs(b3["ind"]["arm"]["u_roll"]["value"] - 0.2) < 1e-12
              and all(b3[sz]["variant_d_n1"]["d"] == 0.0 and b3[sz]["variant_d_n1"]["arm"]["u_roll"] == NULL_BAND and b3[sz]["variant_d_n1"]["labels"]["all9_s1_e26"]["u_one"] == NULL_BAND for sz in ("a026", "a248")))
        check("c: classes_variant_d_n1 is in the scope of the comparison, so are the variant leaves of the rows and of h_law", in_scope(("classes_variant_d_n1", "ln3", "a015", "roll", "class")) and in_scope(("rows", "all9", "ln3", "a015", "variant_d_n1", "d"))
              and in_scope(("hypotheses", "h_law", "variant_d_n1", "mark")) and not in_scope(("rungs", "plan", "source")) and not in_scope(("checks", "parts_present")))
        # spec 1.2 (v2.3): without any ln1 part rungs.final is the list of the plan, the cells of the missing parts are null bands, without a plan the rungs cannot be read
        dnl = os.path.join(tmp, "hand_no_ln1")
        no_ln1 = ("all9_s1_ln1", "all9_s2_ln1", "mid4L_s0_ln1", "mid4L_s1_ln1", "mid4L_s2_ln1", "mid4L_s3_ln1", "ind_s0_ln1", "ind_s1_ln1", "ind_s2_ln1", "ends2_s1_ln1", "ends2_s2_ln1")
        fake_parts(os.path.join(dnl, "eval"), final4, n34, t_var, noisy=False, arms=["all9", "ind", "ends2"], real_hook=real_v, drop=no_ln1)
        parts_nl = read_parts(os.path.join(dnl, "eval"))
        plan_nl = {"rungs": list(final4), "n3": list(n34), "source": "LAW_RUNGS"}
        Vnl, rg_nl = recompute(parts_nl, longer, inp["vl4_dir"], plan_nl)
        try:
            recompute(parts_nl, longer, inp["vl4_dir"])
            refused = False
        except InputError:
            refused = True
        check("c: no ln1 part: rungs.final is the list of the plan (small and large from it, n3 from the ln3 parts), the ln1 cells are null bands with their d from the other n1 parts, without a plan it is an input error",
              rg_nl["final"] == final4 and rg_nl["n3"] == n34 and rg_nl["small"] == ["a020", "a015", "a012"] and rg_nl["large"] == ["a300", "a350"] and refused and sorted(Vnl["rows"]["all9"]["ln1"]) == sorted(final4)
              and Vnl["rows"]["all9"]["ln1"]["a015"]["arm"]["u_roll"] == NULL_BAND and abs(Vnl["rows"]["all9"]["ln1"]["a015"]["d"] - d1v["a015"]) < 1e-12 and Vnl["rows"]["all9"]["ln3"]["a015"]["variant_d_n1"]["d"] is not None)
        # spec 1.2 (v2.3): the sizes of a part are its meta sizes, a size without arrays and a size with arrays that the meta does not list give no data (null cells), the rung lists follow the meta sizes
        dsz = os.path.join(tmp, "hand_sizes")
        fake_parts(os.path.join(dsz, "eval"), final4, n34, t_var, noisy=False, arms=["all9", "ind", "ends2"], real_hook=real_v)

        def rewrite_sizes(name, fn):
            pth = os.path.join(dsz, "eval", f"part_{name}.npz")
            z = np.load(pth)
            arrs = {k: z[k] for k in z.files}
            meta = json.loads(str(arrs["meta"]))
            meta["sizes"] = fn(list(meta["sizes"]))
            arrs["meta"] = np.array(json.dumps(meta))
            np.savez(pth, **arrs)
        rewrite_sizes("all9_s1_ln3", lambda sz: sz + ["a500"])
        rewrite_sizes("all9_s2_ln1s4", lambda sz: sz[:-1])
        rewrite_sizes("all9_s2_ln3", lambda sz: sz[::-1])
        Vsz, rg_sz = recompute(read_parts(os.path.join(dsz, "eval")), longer, inp["vl4_dir"])
        r_sz = Vsz["rows"]["all9"]
        check("c: meta sizes (spec 1.2): a size listed without arrays (a500 in all9_s1_ln3) is in rungs.n3 and has null cells, a size with arrays that the meta leaves out (a350 in all9_s2_ln1s4) has null cells for that seed only, rungs.final is not changed",
              rg_sz["final"] == final4 and rg_sz["n3"] == n34 + ["a500"] and r_sz["ln3"]["a500"]["arm"]["u_roll"] == NULL_BAND and r_sz["ln3"]["a500"]["variant_d_n1"]["arm"]["u_roll"] == NULL_BAND and r_sz["ln3"]["a500"]["d"] is None
              and r_sz["ln1s4"]["a350"]["labels"]["all9_s2_e26"]["P_roll"] == NULL_BAND and r_sz["ln1s4"]["a350"]["labels"]["all9_s1_e26"]["P_roll"]["nan_draws"] == 0 and r_sz["ln1s4"]["a350"]["seeds"]["2"]["g_roll"] == NULL_BAND
              and r_sz["ln1s4"]["a350"]["seeds"]["1"]["g_roll"]["nan_draws"] == 0 and r_sz["ln1s4"]["a020"]["labels"]["all9_s2_e26"]["P_roll"]["nan_draws"] == 0)
        check("c: the first ln3 part in file name order gives rungs.n3 in the order of its meta sizes (all9_s1_ln3), the order of the meta sizes of the later part all9_s2_ln3 (reversed) is not used", rg_sz["n3"][:4] == n34)
        # the plan of the rungs (spec 1.2, 11.1): --rungs/--n3_rungs and LAW_RUNGS first, then s1.json, then rungs.json, with the plain source names
        saved_env = {k: os.environ.pop(k, None) for k in ("LAW_RUNGS", "LAW_N3_RUNGS")}
        try:
            dpl = os.path.join(tmp, "plan_values")
            os.makedirs(dpl, exist_ok=True)
            p_cli = plan_of("a020,a015,a010", "a020", dpl)
            p_none = plan_of(None, None, dpl)
            json.dump({"small": {"rungs": ["a020", "a012"], "n3_usable": {"a020": True, "a012": False}}, "large": {"rungs": ["a300"], "n3_usable": {"a300": True}}}, open(os.path.join(dpl, "rungs.json"), "w"))
            p_rj = plan_of(None, None, dpl)
            json.dump({"rungs_after_s1": {"small": {"rungs": ["a020"], "dropped_by_s1": ["a012"], "n3_usable_after_s1": {"a020": False}}, "large": {"rungs": ["a300"], "dropped_by_s1": [], "n3_usable_after_s1": {"a300": True}}}}, open(os.path.join(dpl, "s1.json"), "w"))
            p_s1 = plan_of(None, None, dpl)
            p_twice = plan_of("a020,a020", None, dpl)
            p_bad_n3 = plan_of("a020,a015", "a300", dpl)
            os.environ["LAW_RUNGS"] = "a010,a350"
            p_env = plan_of(None, "none", dpl)
        finally:
            os.environ.pop("LAW_RUNGS", None)
            for k, v in saved_env.items():
                if v is not None:
                    os.environ[k] = v
        check("c: plan_of: --rungs/--n3_rungs gives source LAW_RUNGS (n3 as given), rungs.json gives source rungs.json, s1.json comes before rungs.json (source s1.json, the n3 of the rungs left usable), LAW_RUNGS from the environment with n3 none, a rung twice and an n3 outside the rungs give None, no input gives None",
              p_cli == {"rungs": ["a020", "a015", "a010"], "n3": ["a020"], "source": "LAW_RUNGS"} and p_none is None and p_rj == {"rungs": ["a020", "a012", "a300"], "n3": ["a020", "a300"], "source": "rungs.json"}
              and p_s1 == {"rungs": ["a020", "a300"], "n3": ["a300"], "source": "s1.json"} and p_twice is None and p_bad_n3 is None and p_env == {"rungs": ["a010", "a350"], "n3": [], "source": "LAW_RUNGS"})
        # the whole fake data set against a second run is the same
        V3b, _ = recompute(read_parts(os.path.join(d3, "eval")), longer, inp["vl4_dir"])
        check("c: two recomputations of the same parts give the same structure", V3 == V3b)
        # (c26, d26, b26) the clarifications of spec v2.6 and the items B1 to B5 of spec 14.4
        v26_checks(check, tmp, sys.modules[__name__], os.path.abspath(__file__))
        # (b) the analysis on fake parts of its own generator, mutated copies of law.json
        run = os.path.join(tmp, "scen")
        fake_parts(os.path.join(run, "eval"), ["a020", "a015", "a010", "a350"], ["a020", "a350"], random_t, noisy=True)
        inp_b = fake_inputs(os.path.join(run, "in"))
        an = os.path.join(HERE, "analyze_law.py")
        if not os.path.exists(an):
            check("b: analyze_law.py is there to run on the fake parts", False)
        else:
            cmd = [sys.executable, "-B", an, "--eval_dir", os.path.join(run, "eval"), "--values_dir", os.path.join(run, "values"), "--out_dir", os.path.join(run, "out"), "--longer_json", inp_b["longer"], "--vl4_dir", inp_b["vl4_dir"],
                   "--train_dir", inp_b["train_dir"], "--rungs", "a020,a015,a010,a350", "--n3_rungs", "a020,a350", "--no_figures"]
            r = subprocess.run(cmd, capture_output=True, text=True, env=env)
            law = os.path.join(run, "values", "law.json")
            if r.returncode not in (0, 1):
                print("    analyze_law.py stderr, last line:", (r.stderr.strip().splitlines() or [""])[-1][:300])
            check(f"b: analyze_law.py ran on the fake parts (exit code {r.returncode}) and wrote law.json", r.returncode in (0, 1) and os.path.exists(law))
            if os.path.exists(law):
                ns = argparse.Namespace(eval_dir=os.path.join(run, "eval"), law_json=law, longer_json=inp_b["longer"], vl4_dir=inp_b["vl4_dir"], values_dir=os.path.join(run, "values"), rungs="a020,a015,a010,a350", n3_rungs="a020,a350")
                rep, Vb, _ = run_compare(ns)
                c = rep["counts"]
                check(f"b: the unchanged law.json: {c['recomputed']} leaves recomputed, {c['matched']} equal, none over the tolerance, none missing on either side, config equal, independence", c["over_tolerance"] == 0 and c["missing_in_json"] == 0 and c["missing_in_recompute"] == 0 and c["recomputed"] > 3000 and c["matched"] == c["recomputed"]
                      and all(x["pass"] for x in rep["config_checks"]) and rep["pass"])
                stored = norm(json.load(open(law)))

                def mutated(fn):
                    s = json.loads(json.dumps(stored))
                    fn(s)
                    cc = compare(Vb, s)["counts"]
                    return cc["over_tolerance"] + cc["missing_in_json"] + cc["missing_in_recompute"]
                row = lambda s: s["rows"]["all9"]["ln1"]["a020"]
                muts = {"a number + 1e-6 (a seed value of g_roll)": lambda s: row(s)["seeds"]["1"]["g_roll"].__setitem__("value", row(s)["seeds"]["1"]["g_roll"]["value"] + 1e-6),
                        "an interval end + 1e-6": lambda s: row(s)["arm"]["P_roll"].__setitem__("hi", row(s)["arm"]["P_roll"]["hi"] + 1e-6),
                        "a drift slope + 1e-6": lambda s: row(s)["labels"]["all9_s1_e26"]["drift_slope"].__setitem__("value", row(s)["labels"]["all9_s1_e26"]["drift_slope"]["value"] + 1e-6),
                        "an integer count (nan_draws) + 1": lambda s: row(s)["arm"]["P_roll"].__setitem__("nan_draws", row(s)["arm"]["P_roll"]["nan_draws"] + 1),
                        "a string (a class)": lambda s: s["classes"]["ln1"]["a020"]["roll"].__setitem__("class", "kept" if s["classes"]["ln1"]["a020"]["roll"]["class"] != "kept" else "clamped"),
                        "a string (a mark)": lambda s: s["hypotheses"]["h_law"].__setitem__("mark", "true" if s["hypotheses"]["h_law"]["mark"] != "true" else "false"),
                        "a string (the side of a row)": lambda s: row(s).__setitem__("side", "large"),
                        "a boolean flipped": lambda s: s["hypotheses"]["h_motion"].__setitem__("true_condition", not s["hypotheses"]["h_motion"]["true_condition"]),
                        "a number made null": lambda s: row(s)["arm"]["g_roll"].__setitem__("value", None),
                        "a key removed in scope": lambda s: row(s)["arm"].pop("E1"),
                        "a whole subtree removed (ends2.delta_g)": lambda s: s["ends2"].pop("delta_g"),
                        "a key added in scope (rows)": lambda s: row(s).__setitem__("extra", {"a": 1.0}),
                        "a key added in scope (hypotheses)": lambda s: s["hypotheses"].__setitem__("h_extra", {"mark": "true"}),
                        "a list changed (class labels)": lambda s: s["classes"]["ln1"]["a020"]["roll"]["labels"].reverse(),
                        "a list value + 1e-6 (class values)": lambda s: s["classes"]["ln1"]["a020"]["roll"]["values"].__setitem__(0, s["classes"]["ln1"]["a020"]["roll"]["values"][0] + 1e-6),
                        "rungs.final changed": lambda s: s["rungs"]["final"].reverse(),
                        "a reference value + 1e-6": lambda s: s["reference"]["n1"]["a020"].__setitem__("R", s["reference"]["n1"]["a020"]["R"] + 1e-6),
                        "the part name of a reference": lambda s: s["reference"]["n1"]["a020"].__setitem__("part", "part_x.npz"),
                        "ends2 u_end + 1e-6": lambda s: s["ends2"]["nine"]["ind"]["seeds"]["1"]["u_end_roll"].__setitem__("value", s["ends2"]["nine"]["ind"]["seeds"]["1"]["u_end_roll"]["value"] + 1e-6),
                        "vtrained: a this_test value + 1e-6": lambda s: bump(s["vtrained"]["all9_s1_e26"]["a026"]["P_roll"]["this_test"], "value"),
                        "vtrained: a longer interval end + 1e-6": lambda s: bump(s["vtrained"]["all9_s2_e30"]["a248"]["E1"]["longer"], "hi"),
                        "vneg: a u_ind value + 1e-6": lambda s: bump(s["vneg"]["a020"]["u_ind"], "value"),
                        "vneg: a pass flag flipped": lambda s: s["vneg"]["a350"].__setitem__("pass", not s["vneg"]["a350"]["pass"]),
                        "rungs.n3 without its last element": lambda s: s["rungs"].__setitem__("n3", s["rungs"]["n3"][:-1]),
                        "rungs.small without its last element": lambda s: s["rungs"].__setitem__("small", s["rungs"]["small"][:-1]),
                        "rungs.large without its last element": lambda s: s["rungs"].__setitem__("large", s["rungs"]["large"][:-1]),
                        "conditions.delta0: a delta0 value + 1e-6": lambda s: bump(s["conditions"]["delta0"]["a020"]["delta0"], "value"),
                        "conditions.start4_minus_start0: a value + 1e-6": lambda s: bump(s["conditions"]["start4_minus_start0"]["a020"]["first8"]["arm"], "value"),
                        "conditions.n3_minus_n1: a seed value + 1e-6": lambda s: bump(s["conditions"]["n3_minus_n1"]["a350"]["seeds"]["2"], "value")}
                for k, fn in muts.items():
                    try:
                        found = mutated(fn) > 0
                    except Exception as e:
                        found = False
                        print("   ", k, repr(e))
                    check(f"b: mutation found: {k}", found)
                check("b: changes of 1e-10 (a value, an interval end, a list value) are inside the tolerance", mutated(lambda s: (row(s)["arm"]["g_roll"].__setitem__("value", row(s)["arm"]["g_roll"]["value"] + 1e-10),
                                                                                                               row(s)["arm"]["P_roll"].__setitem__("lo", row(s)["arm"]["P_roll"]["lo"] + 1e-10),
                                                                                                               s["classes"]["ln1"]["a020"]["roll"]["values"].__setitem__(0, s["classes"]["ln1"]["a020"]["roll"]["values"][0] + 1e-10))) == 0)
                bad_cfg = json.loads(json.dumps(stored))
                bad_cfg["config"]["thresholds"]["third"] = 0.34
                check("b: a changed threshold in the config of law.json is found by config_checks", not all(x["pass"] for x in config_checks(bad_cfg)))
                bad_cfg2 = json.loads(json.dumps(stored))
                bad_cfg2["config"]["epochs"]["all9"]["ln1"] = [26, 27, 28, 29]
                check("b: a changed epoch list in the config of law.json is found", not all(x["pass"] for x in config_checks(bad_cfg2)))
                # the variant of choice C16: mutated copies of the law.json of the analysis (b) and of a stand-in made from this script's own output (b0, it tests the comparison only)
                n_var = sum(1 for pth, _ in leaves(Vb) if in_scope(pth) and ("variant_d_n1" in pth or pth[0] == "classes_variant_d_n1"))

                def found_in(stored_x, fn):
                    s_ = json.loads(json.dumps(stored_x))
                    fn(s_)
                    cc = compare(Vb, s_)["counts"]
                    return cc["over_tolerance"] + cc["missing_in_json"] + cc["missing_in_recompute"]
                stand_in = norm(Vb)
                cc0 = compare(Vb, stand_in)["counts"]
                check(f"b0: the stand-in law.json (this script's own output) has {cc0['stored_in_scope']} leaves in scope, all equal, and {n_var} of them are variant leaves", cc0["over_tolerance"] == 0 and cc0["missing_in_json"] == 0 and cc0["missing_in_recompute"] == 0 and cc0["matched"] == cc0["recomputed"] and n_var > 100)
                for tag, stored_x, who in (("b", stored, "law.json of analyze_law.py"), ("b0", stand_in, "stand-in")):
                    for k, fn in variant_mutations().items():
                        try:
                            found = found_in(stored_x, fn) > 0
                        except Exception as e:
                            found = False
                            print("   ", tag, k, repr(e))
                        check(f"{tag}: variant mutation found ({who}): {k}", found)
                    try:
                        small = found_in(stored_x, lambda s_: (bump(s_["rows"]["all9"]["ln3"]["a020"]["variant_d_n1"]["arm"]["u_roll"], "value", 1e-10), bump(s_["rows"]["all9"]["ln3"]["a020"]["variant_d_n1"]["labels"]["all9_s1_e26"]["u_one"], "lo", 1e-10),
                                                               bump(s_["rows"]["all9"]["ln3"]["a020"]["variant_d_n1"], "d", 1e-10), s_["classes_variant_d_n1"]["ln3"]["a020"]["roll"]["values"].__setitem__(0, s_["classes_variant_d_n1"]["ln3"]["a020"]["roll"]["values"][0] + 1e-10)))
                    except Exception as e:
                        small = -1
                        print("   ", tag, repr(e))
                    check(f"{tag}: changes of 1e-10 in variant leaves (a u value, an interval end, d, a class value) are inside the tolerance ({who})", small == 0)
                    try:
                        s_ = json.loads(json.dumps(stored_x))
                        strip_variant(s_)
                        cc = compare(Vb, s_)["counts"]
                        gone = (cc["missing_in_json"], cc["over_tolerance"], cc["missing_in_recompute"])
                    except Exception as e:
                        gone = None
                        print("   ", tag, repr(e))
                    check(f"{tag}: a law.json without the variant keys ({who}): the {n_var} variant leaves are only in the recompute and nothing else differs", gone == (n_var, 0, 0))
        # the clarifications of spec v2.4 (1.2, 3.1, 8, 11.2 with C25): corner cases that real data does not have
        earlier = [("hand", V), ("hand2", V2), ("hand3", V3), ("variant", V4), ("no ln1", Vnl), ("meta sizes", Vsz)]
        check(f"c24: the key list of conditions.n3_minus_n1 equals rungs.n3 plus the baseline sizes in the earlier scenarios of this selftest ({', '.join(n for n, _ in earlier)})",
              all(list(V_["conditions"]["n3_minus_n1"]) == list(V_["rungs"]["n3"]) + BASELINE and list(V_["conditions"]["delta0"]) == list(V_["rungs"]["n3"]) + BASELINE for _, V_ in earlier))
        v24_checks(check, tmp, sys.modules[__name__])
    check(f"d26: the selftest created no file outside its tmp folder: the folder of the program has the same {len(here_before)} entries as at the start and the tmp folder of the run is removed", sorted(os.listdir(HERE)) == here_before and not os.path.exists(tmp))
    print(f"selftest: {n_ok} of {n_all} checks pass")
    return 0 if n_ok == n_all else 1


if __name__ == "__main__":
    sys.exit(cli())
