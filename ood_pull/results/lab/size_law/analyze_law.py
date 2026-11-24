#!/usr/bin/env python3
"""Values of the size conservation law test. This is the analysis core of CC5 and CC8 (design results/lab/design/20261119_size_conservation_law/design.md 5-9, 11, 14.3-14.8).
Specification: results/lab/size_law/ANALYSIS_SPEC.md v2.7 (v2.7: C34 numeric strings and bools in the lists of pairs_frame0.json are numbers, C35 inputs on which the two programs may differ, 14.5 more selftest items. C7: H-E3 on the V-neg rungs. C17: copy and copy_from0 of the start-4 rows. C16: d of an n3 row from the n3 Real, and the variant with the n1 d. v2.4: an entry whose R is not finite keeps its kind, R_s of a row without a side, an n3 size without an n1 row, rungs.n3 without an ln3 part, C22-C25. v2.5: C26-C28, the corner behaviors that both programs share. v2.6: C29 an n1 and an n3 part of one size with different episode counts, C30 an unreadable part and a part with a size of 0 episodes are missing parts, C31 the end of ends2 a080 when the point value of L is NaN is a248, C32 decoded_frame0_difference from pairs_frame0.json (--frame0_json), C33 the device fields of law_run.json and the NOTE line for optional inputs that are not found).
Pass criteria: results/lab/shared/engineer/20261119_size_conservation_law.md (L0 rows "CC5 분석 selftest" and "독립 다시 계산 script", S3, ends2 E-values).
The script uses numpy and the standard library. It imports law_plan.py and select_rungs.py of this folder. It does not import ms_lib.
It writes arithmetic and marks only. A mark is "true", "false" or "undetermined". No verdict sentence is written.
recompute_law_independent.py is the independent re-computation. It does not import this file, and this file does not read it.

Input (read only)
  <eval_dir>/part_<arm>_s<sd>_<cond>.npz. Arms: all9, mid4L, ind, ends2. Conditions: ln1, ln3, ln1s4, bn1, bn1s4, bn3, nine. Other files are ignored. Every array is cast to float64 on load.
  <values_dir>/stage0.json, rungs.json and s1.json may be missing. So may longer_json, <vl4_dir>/vl4.json and vl4_gpu1.json, <train_dir>/place_ends2_s<sd>.json, complete_json and frame0_json (<values_dir>/pairs_frame0.json, spec 1.3). A truncated json of these is an input error (exit code 2).
  The rungs (final, n3, small, large) are the sizes of the parts: the meta "sizes" of the first ln1 part and of the first ln3 part, in the order of the meta (spec 1.2). Without an ln3 part n3 is [] and the n3 of the plan is not used. A part whose meta sizes differ from the size keys of its arrays fails the check parts_present.
  The plan is only compared with them. It comes from --rungs and --n3_rungs, LAW_RUNGS and LAW_N3_RUNGS, s1.json or rungs.json, in the order of law_plan.resolve. Its source is the name LAW_RUNGS, s1.json or rungs.json (no path).
Definitions (spec 2-10)
  Bootstrap: one weight matrix W (2001 x n) per size. Its generator is default_rng([0, index of the size in SIZE_ORDER, 2000]). Row 0 is ones (the point value). Rows 1-2000 are multinomial counts.
  A band has the value, the 2.5 and 97.5 percentiles of the finite draws, and nan_draws.
  Float rules: ln of a value that is not finite or is <= 0 is NaN. a / b is NaN when b is 0 or a or b is not finite. W @ x is NaN in every draw when a used column has a NaN.
  Means over epochs and seeds are plain means, so NaN spreads. The json has null for NaN and inf, and 0.0 for -0.0.
  Row (arm, cond, size): side, edge, sgn (+1 small, -1 large) and the distance d = |ln(R_s / R_edge)|. R is the sum over steps 1-12 of the Real cloth pixels of the kind n1, n3 or old. The edge falls back to kind old only when its kind has no entry of that size (C1). An entry whose R is not finite keeps its kind: d is NaN, R_edge is null and R_edge_kind is that kind (spec 3.1). R_s is the R of the reference also when the side is not known.
  The d of an n3 row (ln3, bn3) comes from the n3 Real (C16, the Designer's choice). The row also holds the variant_d_n1: the d of the same size of the n1 row (ln1, bn1) and the u_roll and u_one that this d gives (labels, seeds, arm).
  The variant divides the same g draws by another d. It has a null band where that d is null or 0.
  A row holds P_roll, P_1, E1, g = sgn ln(P / P_EncDec), u = g / d, g(k) and the drift slope. They are given per label, per seed (mean of the epoch draws) and per arm (mean of the seed draws).
  A row also holds the Real, Enc->Dec and copy cells.
  Class (all9 ladder ln1, ln3, ln1s4, rollout and one step): kept, clamped, partial or undetermined from the ten u values and the two seed bands (classify_roll).
  classes_variant_d_n1 has the classes of ln3 from the variant u, by the same rule.
  V-neg: the ind only u is above 1/3 (vneg_pass). Then V-trained, the conditions (n3 - n1, start 4 - start 0, delta0), H-law, H-range and H-motion (h_law, h_range, h_motion).
  h_law.variant_d_n1 is h_law with the class of ln3 from classes_variant_d_n1 (the same function h_law).
  ends2 (nine part): d_end, g_end, u_end, the class kept, toward or away (classify_end), delta E1, VE3, delta g, H-E1, H-E2 and H-E3 (h_e1, h_e2, h_e3). Then the training places.
Checks (spec 13, fixed names): CHECK_NAMES lists the 15 names. A missing part is a failed check and null cells. The keys stay. A part that cannot be read (not an npz) and a part in which a size has 0 episodes are missing parts with a reason in the detail of parts_present (spec 1.1, C30).
  delta0 (spec 8): an n1 part and an n3 part of one size with different episode counts cannot be paired: the cell is the null cell of C28, recon_parts names both parts, episodes_100_each_size is false (C29).
  conditions.delta0.<size>.decoded_frame0_difference comes from <values_dir>/pairs_frame0.json when it exists (spec 1.3, 11.4, C32), else it is null.
Usage
  python analyze_law.py [--eval_dir runs/lab/size_law/eval] [--values_dir results/lab/size_law/values] [--out_dir results/lab/size_law]
        [--longer_json results/lab/cloth_mid4_longer/values/longer.json] [--vl4_dir results/lab/cloth_mid4_longer/values] [--train_dir runs/lab/size_law/train]
        [--complete_json <eval_dir>/check/complete_law.json] [--frame0_json <values_dir>/pairs_frame0.json] [--rungs a020,... --n3_rungs a020,...] [--no_figures]
  python analyze_law.py --selftest [--tmp_dir <folder for the fake data>] [--keep]
  The defaults are absolute paths of this machine. A test must pass every path.
Output: each file is written to <file>.tmp and moved with os.replace.
  <values_dir>/law.json has no time and no sha256 of an output. <values_dir>/law_run.json has the time, the versions, the device (device "cpu", torch_imported, cuda_visible_devices, omp_num_threads, C33) and the sha256 of the outputs.
  When a file cannot be written, the .tmp file of this run is removed.
  stdout: one summary line, and before it one NOTE line when an optional input file was not found (C33): NOTE: input not found: <names>; the cells that need them are null.
  The top-level keys of law.json (spec 11, in this order): made_by, script, script_sha256, spec_sha256, config, inputs, rungs, reference, rows, classes, classes_variant_d_n1, vneg, vtrained, conditions, hypotheses, ends2, training_place, checks, checks_pass.
  <out_dir>/tables_law.md and <out_dir>/figures/*.png are made by law_report.py when it can be imported. --no_figures leaves out the figures.
Exit code: 0 is json written and checks_pass true. 1 is json written and checks_pass false. 2 is an input error (no eval_dir, no part, an unreadable json), and nothing is written.
Two runs with the same input and command line give the same law.json and tables_law.md byte for byte.
--selftest (spec 14) runs under a guard that stops any open of the real values/stage0.json, rungs.json and s1.json. It builds fake parts with law_synth.py in a scratch folder and removes them at the end.
"""
import argparse
import builtins
import hashlib
import io
import json
import math
import os
import re
import sys
import time
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ["DINO_WORK"]
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import law_plan as LP  # noqa: E402  (the plan's rung resolution, only compared with the parts)
import select_rungs as SR  # noqa: E402  (the Stage 0 rule)

# ------------------------------------------------------------------ constants (spec 1, 2, 9, 10, 11) ------------------------------------------------------------------
BOOT_SEED, DRAWS, N_DEFAULT = 0, 2000, 100
SIZE_ORDER = ["a010", "a012", "a015", "a020", "a026", "a040", "a060", "a080", "ind", "a125", "a160", "a200", "a248", "a300", "a350", "a420", "a500"]
ARM_EDGES = {"all9": ("a026", "a248"), "mid4L": ("a060", "a160"), "ind": ("ind", "ind"), "ends2": ("a026", "a248")}
ARMS = ["all9", "mid4L", "ind", "ends2"]
SEEDS = {"all9": [1, 2], "mid4L": [0, 1, 2, 3], "ind": [0, 1, 2], "ends2": [1, 2]}
E2630 = [26, 27, 28, 29, 30]
CONDS = {"all9": ["ln1", "ln3", "ln1s4", "bn1", "bn1s4", "bn3"], "mid4L": ["ln1"], "ind": ["ln1"], "ends2": ["ln1", "nine"]}
EPOCHS = {"all9": {c: E2630 for c in CONDS["all9"]}, "mid4L": {"ln1": E2630}, "ind": {"ln1": [10, 15]}, "ends2": {"ln1": E2630, "nine": E2630}}
EPOCHS_DESCRIBED = {"ends2": {"nine": [15]}}
COND_KIND = {"ln1": "n1", "ln3": "n3", "ln1s4": "n1", "bn1": "n1", "bn1s4": "n1", "bn3": "n3", "nine": "old"}
COND_START = {"ln1": 0, "ln3": 0, "ln1s4": 4, "bn1": 0, "bn1s4": 4, "bn3": 0, "nine": 0}
BASELINE = ["a026", "ind", "a248"]
NINE = ["a026", "a040", "a060", "a080", "ind", "a125", "a160", "a200", "a248"]
S_IN = ["a040", "a060", "a080", "ind", "a125", "a160", "a200"]
MIDDLE5 = ["a060", "a080", "ind", "a125", "a160"]
NEAR_A026 = ["a040", "a060", "a080"]
CANDIDATES = ["a020", "a015", "a012", "a010", "a300", "a350", "a420", "a500"]
KINDS = ["n1", "n3", "old"]
THIRD, TWO_THIRDS = 1.0 / 3.0, 2.0 / 3.0
G_GAP_TRUE, E1_TRUE, E1_FALSE, VNEG_MIN, DELTA0_SHARE, HE_DG_TRUE, HE_DG_FALSE = 0.10, 0.80, 1.0, 1.0 / 3.0, 0.10, 0.10, 0.20
PLACE_ENDS2_WHERE = "local, one process with two seeds on two GPUs (run_train_ends2.sh)"
DEFAULTS = {"eval_dir": f"{ROOT}/runs/lab/size_law/eval", "values_dir": f"{ROOT}/results/lab/size_law/values", "out_dir": f"{ROOT}/results/lab/size_law",
            "longer_json": f"{ROOT}/results/lab/cloth_mid4_longer/values/longer.json", "vl4_dir": f"{ROOT}/results/lab/cloth_mid4_longer/values", "train_dir": f"{ROOT}/runs/lab/size_law/train"}
REAL_VALUES_DIR = DEFAULTS["values_dir"]
VL4_FILES = {"RTX 3090 Ti": "vl4.json", "RTX 3090": "vl4_gpu1.json"}
PART_FILE_RE = re.compile(r"part_(all9|mid4L|ind|ends2)_s(\d+)_(ln1|ln3|ln1s4|bn1|bn1s4|bn3|nine)\.npz")
LABEL_RE = re.compile(r"([A-Za-z0-9]+)_s(\d+)_e(\d+)")
M0_KEYS = ["P_roll", "PE_roll", "P_1", "PE_1", "E1", "g_roll", "g_one", "u_roll", "u_one", "drift_slope", "g_roll_first8", "g_roll_5to12"]
M4_KEYS = ["P_roll", "PE_roll", "g_roll", "u_roll", "drift_slope"]
EM_KEYS = ["P_roll", "PE_roll", "P_1", "PE_1", "E1", "L_roll", "L_one", "g_end_roll", "u_end_roll", "g_end_one", "u_end_one"]
STEPS = {"roll": [1, 12], "one": [2, 12], "e1": [1, 12], "s4": [5, 12], "first8": [1, 8], "same_steps": [5, 12]}
CHECK_NAMES = ["parts_present", "labels_complete", "episodes_100_each_size", "steps_13", "px_finite_used_steps", "px_real_equal_across_parts", "names_equal_across_parts", "pairs_index_equal",
               "reference_lookups_complete", "rungs_equal_plan_and_part_sizes", "stage0_selection_equals_rungs_json", "class_inputs_finite", "weights_row0_ones", "complete_law_complete", "h_marks_consistent"]


class InputError(Exception):
    """an input that cannot be used (exit code 2, nothing is written)"""


def area(size):
    """the area of a size name: aNNN -> NNN / 100, ind -> 1.00 (spec 2.1)"""
    return 1.0 if size == "ind" else int(size[1:]) / 100.0


AREA_LOW, AREA_HIGH = area("a026"), area("a248")


# ------------------------------------------------------------------ float rules, bootstrap, json (spec 2.2, 2.3, 2.4) ------------------------------------------------------------------
def fl(x):
    """a float for json (2.3 e). None, NaN, +inf and -inf become None. -0.0 becomes 0.0."""
    if x is None:
        return None
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x + 0.0 if math.isfinite(x) else None


def clean(o):
    """json-ready copy: str keys, python bool/int/float, NaN and inf -> None"""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return fl(o)
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    return o


def ln(x):
    """natural log (2.3 a). NaN when x is not finite or x <= 0."""
    x = np.asarray(x, dtype=np.float64)
    ok = np.isfinite(x) & (x > 0.0)
    with np.errstate(all="ignore"):
        return np.where(ok, np.log(np.where(ok, x, 1.0)), np.nan)


def div(a, b):
    """a / b (2.3 b). NaN when b == 0 or a or b is not finite."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    ok = np.isfinite(a) & np.isfinite(b) & (b != 0.0)
    with np.errstate(all="ignore"):
        return np.where(ok, a / np.where(ok, b, 1.0), np.nan)


def nanvec():
    return np.full(DRAWS + 1, np.nan)


def num(x):
    """None -> NaN, else float"""
    return float("nan") if x is None else float(x)


def finite(x):
    return x is not None and math.isfinite(float(x))


_W_CACHE = {}
_W_USED = set()


def weights(n, size):
    """(DRAWS + 1, n): row 0 ones, rows 1.. multinomial counts of a resample with replacement (2.2). The same matrix for every condition and model of a size."""
    key = (int(n), size)
    _W_USED.add(key)
    if key not in _W_CACHE:
        rng = np.random.default_rng([BOOT_SEED, SIZE_ORDER.index(size), DRAWS])
        W = np.ones((DRAWS + 1, int(n)))
        W[1:] = rng.multinomial(int(n), np.full(int(n), 1.0 / int(n)), size=DRAWS)
        _W_CACHE[key] = W
    return _W_CACHE[key]


def wmat(W, x):
    """W @ x for every column of x (n, m) (2.3 c). A column with a value that is not finite is NaN in every draw, row 0 included."""
    x = np.asarray(x, dtype=np.float64)
    bad = ~np.isfinite(x).all(axis=0)
    out = W @ np.where(np.isfinite(x), x, 0.0)
    out[:, bad] = np.nan
    return out


def sw(WX, ks):
    """Sw(x, ks) = sum over k in ks of W @ x[:, k], taken from WX = wmat(W, x). It is NaN when a used column is NaN."""
    return WX[:, list(ks)].sum(axis=1)


def wmean(W, x):
    """(W @ x) / W.sum(1) of a vector x (n,). NaN in every draw when x has a value that is not finite."""
    x = np.asarray(x, dtype=np.float64)
    if not np.isfinite(x).all():
        return nanvec()
    return (W @ x) / W.sum(axis=1)


def band(v):
    """BAND of a vector of draws (element 0 is the point value): value, lo, hi (2.5 and 97.5 percentiles of the finite draws, linear interpolation), nan_draws (2.2, 2.4)"""
    v = np.asarray(v, dtype=np.float64)
    d = v[1:][np.isfinite(v[1:])]
    lo, hi = np.percentile(d, [2.5, 97.5]) if len(d) else (np.nan, np.nan)
    return {"value": fl(v[0]), "lo": fl(lo), "hi": fl(hi), "nan_draws": int(len(v) - 1 - len(d))}


def const_band(c):
    return {"value": c, "lo": c, "hi": c, "nan_draws": 0}


def null_band():
    return {"value": None, "lo": None, "hi": None, "nan_draws": DRAWS}


def vmean(vs):
    """plain mean over a list of draw vectors (NaN spreads, 2.3 d)"""
    return np.mean(np.stack(vs, axis=0), axis=0)


def slope(gk, ks):
    """least squares slope of g_k on k, per draw: sum (k - kbar)(g_k - gbar) / sum (k - kbar)^2"""
    G = np.stack([gk[k] for k in ks], axis=1)
    k = np.asarray(ks, dtype=np.float64)
    kc = k - k.mean()
    return ((G - G.mean(axis=1, keepdims=True)) * kc[None, :]).sum(axis=1) / (kc ** 2).sum()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write(path, text):
    """write text to <path>.tmp and move it over path. When the writing or the move fails the .tmp file that this call made is removed (spec 0: the run leaves no .tmp file behind) and the error goes on."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    made = False
    try:
        with open(tmp, "w") as f:
            made = True
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        if made:
            try:
                os.remove(tmp)
            except OSError:
                pass
        raise


# ------------------------------------------------------------------ parts (spec 1.1) ------------------------------------------------------------------
def part_file(name):
    return f"part_{name}.npz"


def parse_label(label):
    m = LABEL_RE.fullmatch(label)
    return (m.group(1), int(m.group(2)), int(m.group(3))) if m else None


def plan_epochs(arm, cond):
    """the epochs a part of (arm, cond) holds: the epochs of the values and the described ones (ends2 nine: 15)"""
    return sorted(EPOCHS[arm][cond] + EPOCHS_DESCRIBED.get(arm, {}).get(cond, []))


def expected_part_names(n3_expected=True):
    return [f"{arm}_s{sd}_{cond}" for arm in ARMS for sd in SEEDS[arm] for cond in CONDS[arm] if n3_expected or cond != "ln3"]


class SizeData:
    """what every label of one size of one part shares: the weights and W @ real, W @ recon"""

    def __init__(self, n, size, real, recon):
        self.n, self.size = n, size
        self.W = weights(n, size)
        self.real, self.recon = real, recon
        self.WXr, self.WXc = wmat(self.W, real), wmat(self.W, recon)
        self._ed = {}

    def enc_dec(self, start):
        """Enc->Dec values (no label): PE_roll, PE_1 (start 0), PE_k, with the steps of the condition"""
        if start not in self._ed:
            ks = list(range(1, 13)) if start == 0 else list(range(5, 13))
            den = sw(self.WXr, ks)
            ed = {"PE_roll": div(sw(self.WXc, ks), den), "PE_k": {k: div(self.WXc[:, k], self.WXr[:, k]) for k in ks}}
            if start == 0:
                ed["PE_1"] = div(sw(self.WXc, range(2, 13)), sw(self.WXr, range(2, 13)))
            self._ed[start] = ed
        return self._ed[start]


class Part:
    """one evaluation part: the meta, the sizes, the labels and the arrays used by the analysis (float64). A part that cannot be read, and a part in which a size has 0 episodes (C30), has .error and no sizes.
    .rung_sizes is the list of the meta "sizes" (the sizes in the order of the evaluation, spec 1.2). .sizes are those of them that have arrays (the sizes that the values are made from).
    .size_issue is a text when the meta sizes and the size keys of the arrays are not the same set (the check parts_present fails), else None."""

    def __init__(self, name, path):
        m = re.fullmatch(r"(all9|mid4L|ind|ends2)_s(\d+)_(ln1|ln3|ln1s4|bn1|bn1s4|bn3|nine)", name)
        self.name, self.path, self.file = name, path, os.path.basename(path)
        self.arm, self.sd, self.cond = m.group(1), int(m.group(2)), m.group(3)
        self.kind, self.start = COND_KIND[self.cond], COND_START[self.cond]
        self.error, self.meta, self.sizes, self.labels = None, {}, [], []
        self.rung_sizes, self.size_issue = [], None
        self.arr, self.names, self.kf, self.n, self.problems = {}, {}, {}, {}, []
        self._sd = {}
        try:
            self._read()
        except InputError:
            raise
        except Exception as e:  # an unreadable file is a missing part with a reason, not a crash
            self.error = f"{type(e).__name__}: {e}"
            self.sizes, self.rung_sizes, self.size_issue, self.labels, self.arr, self.names, self.kf, self.n = [], [], None, [], {}, {}, {}, {}

    def _read(self):
        z = np.load(self.path, allow_pickle=False)
        files = set(z.files)
        self.meta = json.loads(str(z["meta"]))
        keys = [k[:-3] for k in z.files if k.endswith("/kf")]
        bad = [s for s in keys if s not in SIZE_ORDER]
        if bad:
            raise InputError(f"{self.file}: a size that is not in SIZE_ORDER: {bad}")
        ms = self.meta.get("sizes")
        meta_ok = isinstance(ms, list) and all(isinstance(s, str) and s in SIZE_ORDER for s in ms) and len(set(ms)) == len(ms)
        self.rung_sizes = list(ms) if meta_ok else list(keys)
        if not meta_ok:
            self.size_issue = f"the meta has no usable list of sizes ({ms!r}), the order of the array keys {keys} is used"
        elif set(ms) != set(keys):
            self.size_issue = f"the meta sizes {ms} differ from the size keys of the arrays {keys}"
        sizes = [s for s in self.rung_sizes if s in keys]
        self.sizes = sizes
        models = self.meta.get("models", {})
        labs = list(models)
        self.labels = sorted(labs, key=lambda l: (0, parse_label(l)[1], parse_label(l)[2], l) if parse_label(l) else (1, 0, 0, l))
        for size in sizes:
            kf = np.asarray(z[f"{size}/kf"]).astype(np.int64)
            n = len(kf)
            if n == 0:  # spec 1.1, C30: a size without an episode makes the part a missing part (the reason goes to the detail of parts_present)
                raise ValueError(f"the size {size} has 0 episodes")
            self.kf[size], self.n[size] = kf, n
            self.names[size] = [str(x) for x in z[f"{size}/names"]] if f"{size}/names" in files else None

            def grab(key):
                k = f"{size}/{key}"
                if k not in files:
                    self.problems.append(("missing", size, key, ""))
                    return np.full((n, 13), np.nan)
                a = np.asarray(z[k]).astype(np.float64)
                if a.ndim != 2 or a.shape[0] != n:
                    self.problems.append(("rows", size, key, str(a.shape)))
                    return np.full((n, 13), np.nan)
                if a.shape[1] != 13:
                    self.problems.append(("steps", size, key, str(a.shape)))
                    return np.full((n, 13), np.nan)
                return a
            self.arr[(size, "px/real")] = grab("px/real")
            self.arr[(size, "px/recon")] = grab("px/recon")
            if self.start == 0:
                self.arr[(size, "z1/copy")] = grab("z1/copy")
            for lab in self.labels:
                self.arr[(size, f"px/{lab}")] = grab(f"px/{lab}")
                if self.start == 0:
                    self.arr[(size, f"ahead1/{lab}")] = grab(f"ahead1/{lab}")
                    self.arr[(size, f"z1/{lab}")] = grab(f"z1/{lab}")

    @property
    def ok(self):
        return self.error is None

    def get(self, size, key):
        return self.arr[(size, key)]

    def size_data(self, size):
        if size not in self.sizes:
            return None
        if size not in self._sd:
            self._sd[size] = SizeData(self.n[size], size, self.get(size, "px/real"), self.get(size, "px/recon"))
        return self._sd[size]


def discover_parts(eval_dir):
    """{name: Part} of the files part_<arm>_s<sd>_<cond>.npz with a name of the plan. Other files are ignored."""
    found = {}
    for fn in sorted(os.listdir(eval_dir)):
        m = PART_FILE_RE.fullmatch(fn)
        if not m:
            continue
        arm, sd, cond = m.group(1), int(m.group(2)), m.group(3)
        name = f"{arm}_s{sd}_{cond}"
        if sd in SEEDS[arm] and cond in CONDS[arm] and fn == part_file(name):
            found[name] = Part(name, os.path.join(eval_dir, fn))
    return found


def parts_sorted(parts, pred):
    """the readable parts that satisfy pred, in file name order"""
    return sorted((p for p in parts.values() if p.ok and pred(p)), key=lambda p: p.file)


# ------------------------------------------------------------------ rungs, plan, Stage 0 (spec 1.2) ------------------------------------------------------------------
def rungs_from_parts(parts, plan):
    """-> final, n3, source (spec 1.2): the meta sizes of the first ln1 part (file name order) and of the first ln3 part, in the order of the meta. Without an ln1 part the plan's rungs are used. Without an ln3 part n3 is [] (the plan's n3 is not used)."""
    ln1 = parts_sorted(parts, lambda p: p.cond == "ln1")
    ln3 = parts_sorted(parts, lambda p: p.cond == "ln3")
    if ln1:
        final, source = list(ln1[0].rung_sizes), f"first ln1 part: {ln1[0].file}"
    elif plan:
        final, source = list(plan["rungs"]), "no ln1 part: the rungs of the plan"
    else:
        final, source = [], "no ln1 part and no plan"
    n3 = list(ln3[0].rung_sizes) if ln3 else []
    return final, n3, source


def resolve_plan(cli_rungs, cli_n3, values_dir):
    """-> (plan or None, error text or None). This is law_plan.resolve with the files of values_dir. The source is the name of the source without a path (spec 11.1): LAW_RUNGS (a list given with --rungs or LAW_RUNGS), s1.json or rungs.json."""
    s1, rf = os.path.join(values_dir, "s1.json"), os.path.join(values_dir, "rungs.json")
    saved = {k: os.environ.get(k) for k in ("LAW_S1_FILE", "LAW_RUNGS_FILE", "LAW_RUNGS_SOURCE")}
    os.environ["LAW_S1_FILE"], os.environ["LAW_RUNGS_FILE"] = s1, rf
    os.environ.pop("LAW_RUNGS_SOURCE", None)
    try:
        R = LP.resolve(cli_rungs, cli_n3)
        if (cli_rungs if cli_rungs else os.environ.get("LAW_RUNGS", "")).strip():
            src = "LAW_RUNGS"
        elif os.path.exists(s1):
            src = "s1.json"
        else:
            src = "rungs.json"
        return {"rungs": list(R["rungs"]), "n3": list(R["n3"]), "source": src}, None
    except Exception as e:  # FileNotFoundError, ValueError, a json that is not in the format of law_plan
        return None, f"{type(e).__name__}: {e}"
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def stage0_selection(stage0):
    """the Stage 0 rule applied to the content of stage0.json (select_rungs.select_rungs), reduced to the fields of spec 11.1"""
    s = SR.select_rungs(stage0)
    out = {side: {"rungs": list(s[side]["rungs"]), "n3_usable": {r: bool(v) for r, v in s[side]["n3_usable"].items()}, "far_rung": s[side]["far_rung"], "far_is_fallback": bool(s[side]["far_is_fallback"])} for side in ("small", "large")}
    out["h_law_sides"], out["h_range_sides"], out["both_sides_empty"] = list(s["h_law_sides"]), list(s["h_range_sides"]), bool(s["both_sides_empty"])
    return out


def selection_equals(sel, rungs_json):
    """True when the small and large rungs, n3_usable, h_law_sides, h_range_sides and both_sides_empty of sel equal those in the content of rungs.json. None when one of them is missing."""
    if sel is None or rungs_json is None:
        return None
    try:
        same = all(sel[side]["rungs"] == rungs_json[side]["rungs"] and sel[side]["n3_usable"] == rungs_json[side]["n3_usable"] for side in ("small", "large"))
        return bool(same and sel["h_law_sides"] == rungs_json["h_law_sides"] and sel["h_range_sides"] == rungs_json["h_range_sides"] and sel["both_sides_empty"] == rungs_json["both_sides_empty"])
    except (KeyError, TypeError):
        return False


def candidates_block(stage0, s1, final, n3):
    """rungs.candidates: one cell per candidate (11.1). A value is None where its file is missing."""
    chosen = None
    if stage0 is not None:
        sel = stage0_selection(stage0)
        chosen = set(sel["small"]["rungs"]) | set(sel["large"]["rungs"])
    after = s1.get("rungs_after_s1", {}) if isinstance(s1, dict) else {}
    out = {}
    for c in CANDIDATES:
        cell = {"stage0_candidate_passes": None, "stage0_failed_n1": None, "stage0_failed_n3": None, "stage0_chosen": None, "in_final": c in final, "n3_in_final": c in n3,
                "dropped_by_s1": None, "n3_dropped_by_s1": None, "s1_reason": None}
        if stage0 is not None:
            cs = stage0.get("candidates", {}).get(c) if isinstance(stage0.get("candidates"), dict) else None
            cs = cs if isinstance(cs, dict) else {}
            cell["stage0_candidate_passes"] = cs.get("candidate_passes") if isinstance(cs.get("candidate_passes"), bool) else None
            cell["stage0_failed_n1"] = list(cs["failed"]) if isinstance(cs.get("failed"), list) else None
            cell["stage0_failed_n3"] = list(cs["failed_n3_only"]) if isinstance(cs.get("failed_n3_only"), list) else None
            cell["stage0_chosen"] = c in chosen
        if s1 is not None:
            dropped = any(c in (after.get(side, {}).get("dropped_by_s1") or []) for side in ("small", "large"))
            usable = {}
            for side in ("small", "large"):
                usable.update(after.get(side, {}).get("n3_usable_after_s1") or {})
            detail = (s1.get("sizes_detail") or {}).get(c) or {}
            splits = detail.get("splits") or {}
            n3_checked = "n3" in splits
            n3_dropped = bool(n3_checked and usable.get(c) is not True)
            cell["dropped_by_s1"], cell["n3_dropped_by_s1"] = bool(dropped), n3_dropped
            reasons = []
            if dropped or n3_dropped:
                flags = [("n1_s0f", (splits.get("n1") or {}).get("s0f", {}).get("pass")), ("n1_count", (splits.get("n1") or {}).get("count_pass")),
                         ("n3_s0f", (splits.get("n3") or {}).get("s0f", {}).get("pass")), ("n3_count", (splits.get("n3") or {}).get("count_pass")), ("n3_pairs", (detail.get("pairs") or {}).get("pass"))]
                reasons = [name for name, v in flags if v is False]
            cell["s1_reason"] = reasons
        out[c] = cell
    return out


# ------------------------------------------------------------------ references, side, distance (spec 2.1, 3.1) ------------------------------------------------------------------
def build_reference(parts):
    """-> reference {kind: {size: {n, area, R, R4, part}}}. R = (1/n) sum_{k=1..12} sum_e px/real. R4 is the same sum for k = 5..12. The first part in file name order that has (size, kind) gives them."""
    ref = {k: {} for k in KINDS}
    for kind in KINDS:
        for size in SIZE_ORDER:
            ps = parts_sorted(parts, lambda p: p.kind == kind and size in p.sizes)
            if not ps:
                continue
            real = ps[0].get(size, "px/real")
            n = real.shape[0]
            with np.errstate(all="ignore"):
                ref[kind][size] = {"n": int(n), "area": area(size), "R": float(np.sum(real[:, 1:13]) / n), "R4": float(np.sum(real[:, 5:13]) / n), "part": ps[0].file}
    return ref


def ref_lookup(ref, size, kind, r4=False, fallback_old=False):
    """-> (R, kind used). NaN and None when there is no entry of that size. An entry whose R is not finite gives NaN and its kind (no fallback). The fallback to kind old is for end sizes that have no entry in the kind (C1, spec 3.1)."""
    key = "R4" if r4 else "R"
    for k in ([kind, "old"] if fallback_old and kind != "old" else [kind]):
        e = ref.get(k, {}).get(size)
        if e is not None:
            return e[key], k
    return float("nan"), None


def abs_ln_ratio(a, b):
    return float(np.abs(ln(div(a, b))))


def side_of(arm, size, ref, kind):
    """-> side, edge, sgn, inside, lookups_ok (3.1). Outside the arm's range the side follows the area. Inside it (the in-range baseline sizes) the nearer end by |ln(R ratio)| gives the side, and lo wins a tie (C4)."""
    lo, hi = ARM_EDGES[arm]
    a = area(size)
    if a < area(lo):
        return "small", lo, 1, False, True
    if a > area(hi):
        return "large", hi, -1, False, True
    Rs, _ = ref_lookup(ref, size, kind)
    Rlo, _ = ref_lookup(ref, lo, kind, fallback_old=True)
    Rhi, _ = ref_lookup(ref, hi, kind, fallback_old=True)
    dlo, dhi = abs_ln_ratio(Rs, Rlo), abs_ln_ratio(Rs, Rhi)
    if not (math.isfinite(dlo) and math.isfinite(dhi)):
        return None, None, None, True, False
    return ("small", lo, 1, True, True) if dlo <= dhi else ("large", hi, -1, True, True)


def distance(ref, size, edge, kind, start):
    """d (start 0) or d4 (start 4) = |ln(R_s / R_edge)| with the edge R of the kind or of kind old (3.1) -> d, R_s, R_edge, kind of R_edge. NaN for a value that is not finite or has no entry. The kind is None when there is no entry, and the kind of the entry when its R is not finite."""
    r4 = start == 4
    Rs, _ = ref_lookup(ref, size, kind, r4=r4)
    Re, ek = ref_lookup(ref, edge, kind, r4=r4, fallback_old=True)
    return abs_ln_ratio(Rs, Re), Rs, Re, ek


# ------------------------------------------------------------------ measures of a label (spec 3.2, 3.3) ------------------------------------------------------------------
def nan_M(start):
    """the measures of a label whose part is missing: every vector is NaN"""
    ks = list(range(1, 13)) if start == 0 else list(range(5, 13))
    M = {k: nanvec() for k in (M0_KEYS if start == 0 else M4_KEYS)}
    M["P_k"], M["g_k"] = {k: nanvec() for k in ks}, {k: nanvec() for k in ks}
    return M


def core0(sd, roll, one, z1, cp):
    """P_roll, PE_roll, P_1, PE_1, E1, P_k and W @ roll of a start-0 label (3.2)"""
    W, WXr, WXc = sd.W, sd.WXr, sd.WXc
    WXo, WX1 = wmat(W, roll), wmat(W, one)
    r1, r2 = list(range(1, 13)), list(range(2, 13))
    den1, den2 = sw(WXr, r1), sw(WXr, r2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        e1ep = div(np.nanmean(z1[:, 1:13], axis=1), np.nanmean(cp[:, 1:13], axis=1))
    return {"P_roll": div(sw(WXo, r1), den1), "PE_roll": div(sw(WXc, r1), den1), "P_1": div(sw(WX1, r2), den2), "PE_1": div(sw(WXc, r2), den2), "E1": wmean(W, e1ep),
            "P_k": {k: div(WXo[:, k], WXr[:, k]) for k in r1}, "WXo": WXo}


def sgn_f(sgn):
    return float("nan") if sgn is None else float(sgn)


def g_of(P, PE, sgn):
    return sgn_f(sgn) * ln(div(P, PE))


def measures0(sd, part, label, sgn, d):
    """M of a label of a start-0 part (3.2): the vectors of M0_KEYS, P_k and g_k"""
    size = sd.size
    c = core0(sd, part.get(size, f"px/{label}"), part.get(size, f"ahead1/{label}"), part.get(size, f"z1/{label}"), part.get(size, "z1/copy"))
    ed = sd.enc_dec(0)
    WXo, WXr, WXc = c.pop("WXo"), sd.WXr, sd.WXc
    M = {"P_roll": c["P_roll"], "PE_roll": c["PE_roll"], "P_1": c["P_1"], "PE_1": c["PE_1"], "E1": c["E1"]}
    M["g_roll"], M["g_one"] = g_of(c["P_roll"], c["PE_roll"], sgn), g_of(c["P_1"], c["PE_1"], sgn)
    M["u_roll"], M["u_one"] = div(M["g_roll"], d), div(M["g_one"], d)
    gk = {k: g_of(c["P_k"][k], ed["PE_k"][k], sgn) for k in range(1, 13)}
    M["drift_slope"] = slope(gk, list(range(1, 13)))
    for key, ks in (("g_roll_first8", range(1, 9)), ("g_roll_5to12", range(5, 13))):
        a, b = div(sw(WXo, ks), sw(WXr, ks)), div(sw(WXc, ks), sw(WXr, ks))
        M[key] = sgn_f(sgn) * ln(div(a, b))
    M["P_k"], M["g_k"] = c["P_k"], gk
    return M


def measures4(sd, part, label, sgn, d4):
    """M of a label of a start-4 part (3.3): steps 5-12 only"""
    size = sd.size
    ks = list(range(5, 13))
    WXo = wmat(sd.W, part.get(size, f"px/{label}"))
    den = sw(sd.WXr, ks)
    ed = sd.enc_dec(4)
    P_roll, PE_roll = div(sw(WXo, ks), den), ed["PE_roll"]
    M = {"P_roll": P_roll, "PE_roll": PE_roll, "g_roll": g_of(P_roll, PE_roll, sgn)}
    M["u_roll"] = div(M["g_roll"], d4)
    Pk = {k: div(WXo[:, k], sd.WXr[:, k]) for k in ks}
    gk = {k: g_of(Pk[k], ed["PE_k"][k], sgn) for k in ks}
    M["drift_slope"] = slope(gk, ks)
    M["P_k"], M["g_k"] = Pk, gk
    return M


def mean_M(Ms):
    """draw-wise mean of a list of M (2.3 d, 4): the seed value of its epochs, the arm value of its seeds"""
    out = {}
    for key in Ms[0]:
        if isinstance(Ms[0][key], dict):
            out[key] = {k: vmean([M[key][k] for M in Ms]) for k in Ms[0][key]}
        else:
            out[key] = vmean([M[key] for M in Ms])
    return out


def M_json(M):
    out = {}
    for key, v in M.items():
        out[key] = {str(k): band(x) for k, x in v.items()} if isinstance(v, dict) else band(v)
    return out


def encdec_copy_real(sd, start):
    """the real, enc_dec and copy cells of a Row from the first part of the arm (3.4), and copy_from0 for a start-4 row (C17). sd None gives null cells."""
    if start == 0:
        real = {"P_roll": const_band(1.0), "P_1": const_band(1.0), "E1": const_band(0.0), "g": const_band(0.0), "u": const_band(0.0)}
        ks = list(range(1, 13))
        if sd is None:
            return real, {"P_roll": null_band(), "P_1": null_band(), "P_k": {str(k): null_band() for k in ks}}, {"P_k": {str(k): null_band() for k in ks}, "E1": const_band(1.0)}, None
        ed = sd.enc_dec(0)
        enc = {"P_roll": band(ed["PE_roll"]), "P_1": band(ed["PE_1"]), "P_k": {str(k): band(ed["PE_k"][k]) for k in ks}}
        cp = {"P_k": {str(k): band(div(sd.WXr[:, 0], sd.WXr[:, k])) for k in ks}, "E1": const_band(1.0)}
        return real, enc, cp, None
    real = {"P_roll": const_band(1.0), "g": const_band(0.0), "u": const_band(0.0)}
    ks = list(range(5, 13))
    if sd is None:
        return real, {"P_roll": null_band(), "P_k": {str(k): null_band() for k in ks}}, {"P_k": {str(k): null_band() for k in ks}}, {"P_k": {str(k): null_band() for k in ks}}
    ed = sd.enc_dec(4)
    enc = {"P_roll": band(ed["PE_roll"]), "P_k": {str(k): band(ed["PE_k"][k]) for k in ks}}
    cp = {"P_k": {str(k): band(div(sd.WXr[:, 4], sd.WXr[:, k])) for k in ks}}  # C17: the frame that the rollout's copy holds, R(4) / R(k)
    from0 = {"P_k": {str(k): band(div(sd.WXr[:, 0], sd.WXr[:, k])) for k in ks}}  # the design's R(0) / R(k)
    return real, enc, cp, from0


class Ctx:
    """what the row builders share"""

    def __init__(self, parts, ref):
        self.parts, self.ref = parts, ref
        self.lookup_failures = []


def make_row(arm, cond, size, ctx):
    """-> (row json dict, row data) of rows.<arm>.<cond>.<size> (spec 3, 4, 11.2). A missing part gives NaN cells."""
    start, kind = COND_START[cond], COND_KIND[cond]
    parts = ctx.parts
    side, edge, sgn, inside, ok = side_of(arm, size, ctx.ref, kind)
    if not ok:
        ctx.lookup_failures.append(f"{arm}.{cond}.{size}: the R values for the side of an in-range size")
    if edge:
        d, Rs, Re, ek = distance(ctx.ref, size, edge, kind, start)
    else:  # the side is not known (the R of an in-range size is not finite): R_s is still R(s) of the reference (spec 3.1)
        Rs, _ = ref_lookup(ctx.ref, size, kind, r4=(start == 4))
        d, Re, ek = float("nan"), float("nan"), None
    if edge and not (math.isfinite(Rs) and math.isfinite(Re)):
        ctx.lookup_failures.append(f"{arm}.{cond}.{size}: R of {size if not math.isfinite(Rs) else edge} (kind {kind})")
    rp = parts_sorted(parts, lambda p: p.arm == arm and p.cond == cond and size in p.sizes)
    sd_ref = rp[0].size_data(size) if rp else None
    real, enc, cp, from0 = encdec_copy_real(sd_ref, start)
    labels, seeds, seed_M = {}, {}, {}
    for sdn in SEEDS[arm]:
        part = parts.get(f"{arm}_s{sdn}_{cond}")
        Ms = []
        for e in EPOCHS[arm][cond]:
            lab = f"{arm}_s{sdn}_e{e}"
            sdat = part.size_data(size) if part is not None and part.ok and lab in part.labels else None
            M = nan_M(start) if sdat is None else (measures0(sdat, part, lab, sgn, d) if start == 0 else measures4(sdat, part, lab, sgn, d))
            labels[lab] = M
            Ms.append(M)
        seed_M[sdn] = mean_M(Ms)
    arm_M = mean_M([seed_M[s] for s in SEEDS[arm]])
    dk = "d" if start == 0 else "d4"
    pre = "R" if start == 0 else "R4"
    row = {"area": area(size), "side": side, "edge": edge, "inside_range": inside, "sgn": sgn, dk: fl(d), f"{pre}_s": fl(Rs), f"{pre}_edge": fl(Re), f"{pre}_edge_kind": ek,
           "real": real, "enc_dec": enc, "copy": cp}
    if start == 4:
        row["copy_from0"] = from0
    row["labels"] = {lab: M_json(M) for lab, M in labels.items()}
    row["seeds"] = {str(s): {"epochs": list(EPOCHS[arm][cond]), **M_json(seed_M[s])} for s in SEEDS[arm]}
    row["arm"] = {"seeds": list(SEEDS[arm]), **M_json(arm_M)}
    data = {"side": side, "edge": edge, "sgn": sgn, "d": d, "labels": labels, "seeds": seed_M, "arm": arm_M}
    return row, data


def variant_d_n1(data3, d1):
    """the variant of C16 for an n3 row (spec 11.2): u_roll and u_one that the d of the same size of the n1 row (ln1, and bn1 for the baseline) gives.
    data3 is the row data of make_row. Its g_roll and g_one draws are kept and only d changes. The seed value is the mean of the epoch draws and the arm value is the mean of the seed draws, as in the row.
    d1 is NaN when the n1 row does not exist. A d that is NaN or 0 gives draws that are all NaN (a null band).
    -> (json, data): json {"d", "labels", "seeds", "arm"}, data the same with draw vectors"""
    lab = {l: {"u_roll": div(M["g_roll"], d1), "u_one": div(M["g_one"], d1)} for l, M in data3["labels"].items()}
    by_seed = {}
    for l in lab:
        by_seed.setdefault(parse_label(l)[1], []).append(l)
    seeds = {s: {k: vmean([lab[l][k] for l in ls]) for k in ("u_roll", "u_one")} for s, ls in sorted(by_seed.items())}
    arm_v = {k: vmean([seeds[s][k] for s in seeds]) for k in ("u_roll", "u_one")}
    bj = lambda cell: {k: band(v) for k, v in cell.items()}
    out = {"d": fl(d1), "labels": {l: bj(c) for l, c in lab.items()}, "seeds": {str(s): bj(c) for s, c in seeds.items()}, "arm": bj(arm_v)}
    return out, {"d": d1, "labels": lab, "seeds": seeds, "arm": arm_v}


# ------------------------------------------------------------------ classes, V-neg, hypotheses: pure functions (spec 6, 7, 9, 10.3) ------------------------------------------------------------------
def classify_roll(values, seed_bands):
    """class of the ten u values and the two seed bands (spec 6). values are numbers (None is NaN). seed_bands are (lo, hi) pairs. The result is the dict of the flags and the class.
    The class is "kept" first, then "clamped", then "partial", else "undetermined". It is "undetermined" when a value is not finite. The thresholds are exact: 1.0 / 3.0 and 2.0 / 3.0."""
    v = [num(x) for x in values]
    b = [(num(lo), num(hi)) for lo, hi in seed_bands]
    f = {"all_finite": bool(len(v) > 0 and len(b) > 0 and all(math.isfinite(x) for x in v) and all(math.isfinite(lo) and math.isfinite(hi) for lo, hi in b)),
         "all_le_third": bool(len(v) > 0 and all(x <= THIRD for x in v)), "bands_hi_le_third": bool(len(b) > 0 and all(hi <= THIRD for lo, hi in b)),
         "all_ge_two_thirds": bool(len(v) > 0 and all(x >= TWO_THIRDS for x in v)), "bands_lo_ge_two_thirds": bool(len(b) > 0 and all(lo >= TWO_THIRDS for lo, hi in b)),
         "all_in_middle": bool(len(v) > 0 and all(THIRD <= x <= TWO_THIRDS for x in v)), "bands_in_middle": bool(len(b) > 0 and all(lo >= THIRD and hi <= TWO_THIRDS for lo, hi in b))}
    if not f["all_finite"]:
        cls = "undetermined"
    elif f["all_le_third"] and f["bands_hi_le_third"]:
        cls = "kept"
    elif f["all_ge_two_thirds"] and f["bands_lo_ge_two_thirds"]:
        cls = "clamped"
    elif f["all_in_middle"] and f["bands_in_middle"]:
        cls = "partial"
    else:
        cls = "undetermined"
    return {"class": cls, **f}


def classify_end(values, seed_bands):
    """class of the ten u_end values and the two seed bands (spec 10.1): "kept" (all |u| <= 1/3 and the bands inside [-1/3, 1/3]), "toward" (all u >= 1/3, band lo >= 1/3), "away" (all u <= -1/3, band hi <= -1/3), else "undetermined"."""
    v = [num(x) for x in values]
    b = [(num(lo), num(hi)) for lo, hi in seed_bands]
    f = {"all_finite": bool(len(v) > 0 and len(b) > 0 and all(math.isfinite(x) for x in v) and all(math.isfinite(lo) and math.isfinite(hi) for lo, hi in b)),
         "all_abs_le_third": bool(len(v) > 0 and all(abs(x) <= THIRD for x in v)), "bands_in_pm_third": bool(len(b) > 0 and all(lo >= -THIRD and hi <= THIRD for lo, hi in b)),
         "all_ge_third": bool(len(v) > 0 and all(x >= THIRD for x in v)), "bands_lo_ge_third": bool(len(b) > 0 and all(lo >= THIRD for lo, hi in b)),
         "all_le_minus_third": bool(len(v) > 0 and all(x <= -THIRD for x in v)), "bands_hi_le_minus_third": bool(len(b) > 0 and all(hi <= -THIRD for lo, hi in b))}
    if not f["all_finite"]:
        cls = "undetermined"
    elif f["all_abs_le_third"] and f["bands_in_pm_third"]:
        cls = "kept"
    elif f["all_ge_third"] and f["bands_lo_ge_third"]:
        cls = "toward"
    elif f["all_le_minus_third"] and f["bands_hi_le_minus_third"]:
        cls = "away"
    else:
        cls = "undetermined"
    return {"class": cls, **f}


def vneg_pass(value):
    """V-neg (spec 7): True when the ind only u (point value of the three-seed mean) is strictly above 1/3, False when not, None when the value is not a finite number"""
    return None if not finite(value) else bool(float(value) > VNEG_MIN)


def mark_of(true_condition, false_condition):
    """"true" when the true condition holds, else "false" when the false condition holds, else "undetermined" (spec 9)"""
    return "true" if true_condition else ("false" if false_condition else "undetermined")


def _pair(d):
    return [d.get("1"), d.get("2")]


def h_law(used):
    """H-law (spec 9). used is {side: {"farthest", "class_ln1", "has_n3", "class_ln3", "class_ln1s4"}} for the used sides in the order small, large. The classes are strings, or None when unknown.
    -> {"mark", "used_sides", "per_side", "true_condition", "false_condition"}"""
    per = {}
    for side, u in used.items():
        has_n3 = bool(u.get("has_n3"))
        class_ln3 = u.get("class_ln3") if has_n3 else None
        true_part = bool(u.get("class_ln1") == "kept" and (not has_n3 or class_ln3 == "kept") and u.get("class_ln1s4") == "kept")
        false_part = bool(u.get("class_ln1") in ("partial", "clamped"))
        per[side] = {"farthest": u.get("farthest"), "class_ln1": u.get("class_ln1"), "has_n3": has_n3, "class_ln3": class_ln3, "class_ln1s4": u.get("class_ln1s4"), "true_part": true_part, "false_part": false_part}
    true_c = bool(len(per) >= 1 and all(p["true_part"] for p in per.values()))
    false_c = bool(any(p["false_part"] for p in per.values()))
    return {"mark": mark_of(true_c, false_c), "used_sides": list(per), "per_side": per, "true_condition": true_c, "false_condition": false_c}


def h_range(range_sides, h_law_true):
    """H-range (spec 9). range_sides: {side: {"far", "near", "g_far": {"1", "2"}, "g_near": {...}, "far_class_ln1"}} for the sides with two or more used rungs. g values are point values (None when unknown).
    -> {"mark", "range_sides", "per_side", "h_law_true_condition", "true_condition", "false_condition"}"""
    per = {}
    for side, r in range_sides.items():
        diff = {}
        for s in ("1", "2"):
            a, b = r["g_far"].get(s), r["g_near"].get(s)
            diff[s] = (float(a) - float(b)) if finite(a) and finite(b) else None
        ge = bool(all(finite(x) and x >= G_GAP_TRUE for x in diff.values()))
        le = bool(all(finite(x) and x <= 0 for x in diff.values()))
        pc = bool(r.get("far_class_ln1") in ("partial", "clamped"))
        per[side] = {"far": r["far"], "near": r["near"], "g_far": dict(r["g_far"]), "g_near": dict(r["g_near"]), "diff": diff, "both_diff_ge_gap": ge, "both_diff_le_zero": le,
                     "far_class_ln1": r.get("far_class_ln1"), "far_class_partial_or_clamped": pc}
    true_c = bool(len(per) >= 1 and all(p["both_diff_ge_gap"] and p["far_class_partial_or_clamped"] for p in per.values()))
    false_c = bool(h_law_true or (len(per) >= 1 and all(p["both_diff_le_zero"] for p in per.values())))
    return {"mark": mark_of(true_c, false_c), "range_sides": list(per), "per_side": per, "h_law_true_condition": bool(h_law_true), "true_condition": true_c, "false_condition": false_c}


def h_motion(e1_by_rung):
    """H-motion (spec 9). e1_by_rung: {rung: {"1": x, "2": y}} (the E1 seed values, None when unknown) -> {"mark", "per_rung", "true_condition", "false_condition"}"""
    per = {}
    for rung, e in e1_by_rung.items():
        pair = _pair(e)
        per[rung] = {"e1_seed": {"1": e.get("1"), "2": e.get("2")}, "both_le_e1_true": bool(all(finite(x) and x <= E1_TRUE for x in pair)), "both_ge_e1_false": bool(all(finite(x) and x >= E1_FALSE for x in pair))}
    true_c = bool(len(per) >= 1 and all(p["both_le_e1_true"] for p in per.values()))
    false_c = bool(any(p["both_ge_e1_false"] for p in per.values()))
    return {"mark": mark_of(true_c, false_c), "per_rung": per, "true_condition": true_c, "false_condition": false_c}


def h_e1(classes_roll):
    """H-E1 (spec 10.3). classes_roll: {size: class} of the seven sizes -> {"mark", "classes_roll", "n_middle_toward_or_away", "true_condition", "false_condition"}"""
    n = sum(1 for s in MIDDLE5 if classes_roll.get(s) in ("toward", "away"))
    true_c = bool(len(classes_roll) >= 1 and all(c == "kept" for c in classes_roll.values()))
    false_c = bool(n >= 2)
    return {"mark": mark_of(true_c, false_c), "classes_roll": dict(classes_roll), "n_middle_toward_or_away": int(n), "true_condition": true_c, "false_condition": false_c}


def h_e2(u_seed):
    """H-E2 (spec 10.3). u_seed: {size: {"1": x, "2": y}} of the five middle sizes (rollout u_end seed values, None when unknown)
    -> {"mark", "u_end_roll_seed", "n_middle_both_ge_third", "all_middle_have_a_seed_lt_third", "true_condition", "false_condition"}"""
    n = sum(1 for e in u_seed.values() if all(finite(x) and x >= THIRD for x in _pair(e)))
    allseed = bool(len(u_seed) >= 1 and all(any(finite(x) and x < THIRD for x in _pair(e)) for e in u_seed.values()))
    true_c, false_c = bool(n >= 2), allseed
    return {"mark": mark_of(true_c, false_c), "u_end_roll_seed": {s: {"1": e.get("1"), "2": e.get("2")} for s, e in u_seed.items()}, "n_middle_both_ge_third": int(n),
            "all_middle_have_a_seed_lt_third": allseed, "true_condition": true_c, "false_condition": false_c}


def h_e3(per_side):
    """H-E3 (spec 10.3). per_side: {side: {"farthest": rung, "dg": {"1": x, "2": y}}} for the used sides -> {"mark", "used_sides", "per_side", "true_condition", "false_condition"}"""
    per = {}
    for side, r in per_side.items():
        pair = _pair(r["dg"])
        per[side] = {"farthest": r.get("farthest"), "dg": {"1": r["dg"].get("1"), "2": r["dg"].get("2")}, "both_abs_le_true": bool(all(finite(x) and abs(x) <= HE_DG_TRUE for x in pair)),
                     "both_abs_ge_false": bool(all(finite(x) and abs(x) >= HE_DG_FALSE for x in pair))}
    true_c = bool(len(per) >= 1 and all(p["both_abs_le_true"] for p in per.values()))
    false_c = bool(any(p["both_abs_ge_false"] for p in per.values()))
    return {"mark": mark_of(true_c, false_c), "used_sides": list(per), "per_side": per, "true_condition": true_c, "false_condition": false_c}


def delta0_flag(x, diff):
    """the delta0 mark of spec 8: x > 0.10 * |diff|, strictly greater. None when x or diff is not a finite number."""
    return None if not (finite(x) and finite(diff)) else bool(float(x) > DELTA0_SHARE * abs(float(diff)))


def farthest_nearest(rungs, d_of):
    """-> farthest, nearest (spec 5). These are the rungs with the largest and the smallest d. The first in the order of rungs wins a tie. The result is (None, None) when there is no rung or a d is not finite, because the choice would not be known."""
    if not rungs or not all(finite(d_of(r)) for r in rungs):
        return None, None
    far = near = rungs[0]
    for r in rungs[1:]:
        if d_of(r) > d_of(far):
            far = r
        if d_of(r) < d_of(near):
            near = r
    return far, near


# ------------------------------------------------------------------ the document ------------------------------------------------------------------
def point(M, key):
    """the point value of a vector of M as a finite float or None"""
    v = M[key][0]
    return float(v) if math.isfinite(v) else None


def read_json_file(path):
    """-> (content, sha256) of an existing json file. The result is (None, None) when the file does not exist. InputError when it cannot be read."""
    if not path or not os.path.exists(path):
        return None, None
    try:
        with open(path) as f:
            data = json.load(f)
    except Exception as e:
        raise InputError(f"cannot read {path}: {type(e).__name__}: {e}")
    if not isinstance(data, dict):
        raise InputError(f"{path}: not a json object")
    return data, sha256_file(path)


def file_cell(path, sha):
    return {"file": os.path.abspath(path) if sha is not None else None, "sha256": sha}


def longer_band(longer, label, size, measure):
    try:
        b = longer["columns"][label][size][measure]
    except (KeyError, TypeError):
        return None
    if not isinstance(b, dict):
        return None
    return {"value": fl(b.get("value")), "lo": fl(b.get("lo")), "hi": fl(b.get("hi")), "nan_draws": b.get("nan_draws") if isinstance(b.get("nan_draws"), int) else None}


def training_place_block(longer, train_dir):
    """training_place (spec 11.6): the place of the training of every run"""
    out = {}

    def from_longer(rec, src):
        rec = rec if isinstance(rec, dict) else None
        pr = (rec or {}).get("precision") if isinstance((rec or {}).get("precision"), dict) else {}
        return {"where": (rec or {}).get("where"), "gpu_name": (rec or {}).get("gpu_name"), "torch": (rec or {}).get("torch"),
                "precision": {"tf32": pr.get("tf32") if isinstance(pr.get("tf32"), bool) else None, "bf16_autocast": pr.get("bf16_autocast") if isinstance(pr.get("bf16_autocast"), bool) else None}, "source": src}
    tp = (longer or {}).get("training_place", {}) if isinstance(longer, dict) else {}
    runs = tp.get("runs", {}) if isinstance(tp.get("runs"), dict) else {}
    first = (tp.get("first_version_arms", {}) or {}).get("ind_only", {}) if isinstance(tp.get("first_version_arms"), dict) else {}
    for r in ("all9_s1", "all9_s2"):
        out[r] = from_longer(runs.get(r), f"longer.json:training_place.runs.{r}")
    for k in range(4):
        out[f"mid4_s{k}"] = from_longer(runs.get(f"mid4_s{k}"), f"longer.json:training_place.runs.mid4_s{k}")
    for k in range(3):
        out[f"ind_s{k}"] = from_longer(first.get(str(k)), f"longer.json:training_place.first_version_arms.ind_only.{k}")
    for sdn in SEEDS["ends2"]:
        fn = f"place_ends2_s{sdn}.json"
        rec, _ = read_json_file(os.path.join(train_dir, fn)) if train_dir else (None, None)
        g = lambda *ks: _dig(rec, ks)
        out[f"ends2_s{sdn}"] = {"where": PLACE_ENDS2_WHERE if rec is not None else None, "gpu_name": g("training_gpu", "name"), "torch": g("software", "torch"),
                                "precision": {"tf32": g("precision", "tf32") if isinstance(g("precision", "tf32"), bool) else None,
                                              "bf16_autocast": g("precision", "bf16_autocast") if isinstance(g("precision", "bf16_autocast"), bool) else None}, "source": fn}
    return out


def _dig(d, keys):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def build_rows(parts, ref, final, n3):
    """rows.<arm>.<cond>.<size> -> (json, data) with the size lists of spec 11.2"""
    ctx = Ctx(parts, ref)
    rows, data = {}, {}
    size_list = {"ln1": final, "ln1s4": final, "ln3": n3, "bn1": BASELINE, "bn1s4": BASELINE, "bn3": BASELINE}
    for arm in ARMS:
        rows[arm], data[arm] = {}, {}
        for cond in CONDS[arm]:
            if cond == "nine":
                continue
            rows[arm][cond], data[arm][cond] = {}, {}
            for size in size_list[cond]:
                rows[arm][cond][size], data[arm][cond][size] = make_row(arm, cond, size, ctx)
    for cond, base in (("ln3", "ln1"), ("bn3", "bn1")):  # C16: the n3 rows also give u with the d of the same size of the n1 row
        for size in size_list[cond]:
            n1 = data["all9"][base].get(size)
            rows["all9"][cond][size]["variant_d_n1"], data["all9"][cond][size]["variant_d_n1"] = variant_d_n1(data["all9"][cond][size], n1["d"] if n1 is not None else float("nan"))
    return rows, data, ctx


def class_cell(lab_u, seed_u):
    """C of spec 11.3: the class of the ten label u vectors (point values) and the two seed u vectors (bands), and the flags it comes from (classify_roll)"""
    labs = list(lab_u)
    values = [fl(lab_u[lab][0]) for lab in labs]
    bands = [band(seed_u[s]) for s in SEEDS["all9"]]
    c = classify_roll(values, [(b["lo"], b["hi"]) for b in bands])
    return {"class": c["class"], "labels": labs, "values": values, "seed_bands": {str(s): b for s, b in zip(SEEDS["all9"], bands)}, **{k: v for k, v in c.items() if k != "class"}}


def class_blocks(RD, final, n3):
    """classes.<cond>.<rung>.roll|one of the all9 ladder conditions (spec 6) -> json dict and the classes of the farthest rungs"""
    out = {}
    for cond, sizes, keys in (("ln1", final, ("roll", "one")), ("ln3", n3, ("roll", "one")), ("ln1s4", final, ("roll",))):
        out[cond] = {}
        for size in sizes:
            dat = RD["all9"][cond][size]
            out[cond][size] = {}
            for key in keys:
                m = "u_roll" if key == "roll" else "u_one"
                out[cond][size][key] = class_cell({lab: dat["labels"][lab][m] for lab in dat["labels"]}, {s: dat["seeds"][s][m] for s in SEEDS["all9"]})
    return out


def class_variant_blocks(RD, n3):
    """classes_variant_d_n1.ln3.<rung>.roll|one (spec 6, 11.3): the class rule of classes.ln3 on the u of the variant_d_n1 (the d of the n1 row)"""
    out = {"ln3": {}}
    for size in n3:
        v = RD["all9"]["ln3"][size]["variant_d_n1"]
        out["ln3"][size] = {key: class_cell({lab: v["labels"][lab][m] for lab in v["labels"]}, {s: v["seeds"][s][m] for s in SEEDS["all9"]}) for key, m in (("roll", "u_roll"), ("one", "u_one"))}
    return out


def vneg_block(RD, final):
    out = {}
    for rung in final:
        b = band(RD["ind"]["ln1"][rung]["arm"]["u_roll"])
        out[rung] = {"u_ind": b, "pass": vneg_pass(b["value"])}
    return out


def vtrained_block(rows, longer):
    out = {}
    for sdn in SEEDS["all9"]:
        for e in EPOCHS["all9"]["bn1"]:
            lab = f"all9_s{sdn}_e{e}"
            out[lab] = {}
            for size in BASELINE:
                out[lab][size] = {}
                for m in ("P_roll", "P_1", "E1"):
                    out[lab][size][m] = {"this_test": rows["all9"]["bn1"][size]["labels"][lab][m], "longer": longer_band(longer, lab, size, m) if longer else None}
    return out


def frame0_difference(frame0, size):
    """decoded_frame0_difference of one size (spec 11.4, C32) from the content of pairs_frame0.json (spec 1.3, {"pairs": {size: {"max_abs_diff": [..], "mean_abs_diff": [..]}}}).
    -> {"n_pairs", "max_of_max", "mean_of_max", "mean_of_mean", "max_of_mean"} (float64), or None when there is no file (frame0 is None), no entry of this size, the two lists differ in length or are empty, a value is not finite
    or numpy cannot read it as a number (a numeric string such as "3" and a bool are read as numbers, C34)."""
    pairs = frame0.get("pairs") if isinstance(frame0, dict) else None
    entry = pairs.get(size) if isinstance(pairs, dict) else None
    if not isinstance(entry, dict):
        return None
    mx, mn = entry.get("max_abs_diff"), entry.get("mean_abs_diff")
    if not isinstance(mx, list) or not isinstance(mn, list) or len(mx) != len(mn) or len(mx) == 0:
        return None
    try:
        a, b = np.asarray(mx, dtype=np.float64), np.asarray(mn, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        return None
    if a.ndim != 1 or b.ndim != 1 or not (np.isfinite(a).all() and np.isfinite(b).all()):
        return None
    with np.errstate(over="ignore"):  # a mean of values near the largest float overflows to inf: the leaf is null then (spec 11.4), without numpy's warning on stderr
        return {"n_pairs": int(len(a)), "max_of_max": float(np.max(a)), "mean_of_max": float(np.mean(a)), "mean_of_mean": float(np.mean(b)), "max_of_mean": float(np.max(b))}


def conditions_block(RD, parts, final, n3, frame0=None):
    """n3_minus_n1, start4_minus_start0 and delta0 (spec 8). frame0 is the content of pairs_frame0.json or None (spec 1.3)."""
    seeds = SEEDS["all9"]
    n3_sizes, s4_sizes = list(n3) + BASELINE, list(final) + BASELINE
    out = {"n3_minus_n1": {}, "start4_minus_start0": {}, "delta0": {}}

    def diff_block(per_seed):
        return {"seeds": {str(s): band(v) for s, v in zip(seeds, per_seed)}, "arm": band(vmean(per_seed))}
    c3, c1, c4, c0 = ("ln3", "bn3"), ("ln1", "bn1"), ("ln1s4", "bn1s4"), ("ln1", "bn1")

    def g_roll_draws(cond, size, s):  # the g_roll draws of a seed value; NaN when the row does not exist (an n3 size that the ln1 rows do not have)
        row = RD["all9"][cond].get(size)
        return row["seeds"][s]["g_roll"] if row is not None else nanvec()
    for size in n3_sizes:
        i = 0 if size in n3 else 1
        out["n3_minus_n1"][size] = diff_block([g_roll_draws(c3[i], size, s) - g_roll_draws(c1[i], size, s) for s in seeds])
    for size in s4_sizes:
        i = 0 if size in final else 1
        out["start4_minus_start0"][size] = {}
        for var, key in (("first8", "g_roll_first8"), ("same_steps", "g_roll_5to12"), ("full", "g_roll")):
            out["start4_minus_start0"][size][var] = diff_block([RD["all9"][c4[i]][size]["seeds"][s]["g_roll"] - RD["all9"][c0[i]][size]["seeds"][s][key] for s in seeds])
    for size in n3_sizes:
        i = 0 if size in n3 else 1
        p1 = parts_sorted(parts, lambda p: p.arm == "all9" and p.cond == c1[i] and size in p.sizes)
        p3 = parts_sorted(parts, lambda p: p.arm == "all9" and p.cond == c3[i] and size in p.sizes)
        W = weights((p1[0].n[size] if p1 else (p3[0].n[size] if p3 else N_DEFAULT)), size)
        pair = None
        if p1 and p3:
            b, a = p1[0].get(size, "px/recon")[:, 0], p3[0].get(size, "px/recon")[:, 0]
            if len(a) == len(b):  # C29: an n1 part and an n3 part of one size with different episode counts have no pairs: the cell is the null cell of C28 (recon_parts still names both parts)
                pair = (a, b)
        if pair is not None:
            a, b = pair
            valid = (np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)).astype(np.float64)
            with np.errstate(all="ignore"):
                dl = np.where(valid > 0, np.log(np.where(valid > 0, a, 1.0) / np.where(valid > 0, b, 1.0)), 0.0)
            den = W @ valid
            d0, md = div(W @ (valid * dl), den), div(W @ (valid * np.abs(dl)), den)
            nv = int(round(float(valid.sum())))
        else:
            d0, md, nv = nanvec(), nanvec(), 0
        bd0, bmd = band(d0), band(md)
        amd = None if bd0["value"] is None else abs(bd0["value"])
        diff_arm = out["n3_minus_n1"][size]["arm"]["value"]
        out["delta0"][size] = {"delta0": bd0, "mean_abs_delta0": bmd, "abs_mean_delta0": amd, "n3_minus_n1_arm": diff_arm, "n_valid_pairs": nv,
                               "flag_mean_abs": delta0_flag(bmd["value"], diff_arm), "flag_abs_mean": delta0_flag(amd, diff_arm),
                               "recon_parts": {"n1": p1[0].file if p1 else None, "n3": p3[0].file if p3 else None}, "decoded_frame0_difference": frame0_difference(frame0, size)}
    return out


def hypotheses_block(RD, classes, classes_v, vneg, final, n3):
    """sides, h_law, h_range, h_motion (spec 5, 9) -> json, and the pieces H-E3 uses. classes_v is classes_variant_d_n1: h_law.variant_d_n1 is h_law with the class of ln3 taken from it."""
    d_of = lambda r: RD["all9"]["ln1"][r]["d"]
    sides = {}
    for side, pred in (("small", lambda r: area(r) < AREA_LOW), ("large", lambda r: area(r) > AREA_HIGH)):
        rungs = [r for r in final if pred(r)]
        vp = {r: vneg[r]["pass"] for r in rungs}
        used = [r for r in rungs if vp[r] is True]
        far, near = farthest_nearest(used, d_of)
        sides[side] = {"rungs": rungs, "vneg_pass": vp, "used_rungs": used, "used": len(used) >= 1, "range_side": len(used) >= 2, "d_ln1": {r: fl(d_of(r)) for r in used}, "farthest": far, "nearest": near}
    used_in = {}
    for side, s in sides.items():
        if s["used"]:
            f = s["farthest"]
            has_n3 = bool(f is not None and f in n3)
            used_in[side] = {"farthest": f, "class_ln1": classes["ln1"][f]["roll"]["class"] if f else None, "has_n3": has_n3,
                             "class_ln3": classes["ln3"][f]["roll"]["class"] if (f and has_n3) else None, "class_ln1s4": classes["ln1s4"][f]["roll"]["class"] if f else None}
    hl = h_law(used_in)
    used_in_v = {side: dict(u, class_ln3=(classes_v["ln3"][u["farthest"]]["roll"]["class"] if (u["farthest"] and u["has_n3"]) else None)) for side, u in used_in.items()}
    hv = h_law(used_in_v)  # C16: the same function, the class of ln3 from the variant u
    hl["variant_d_n1"] = {k: hv[k] for k in ("mark", "per_side", "true_condition", "false_condition")}
    gp = lambda r, s: point(RD["all9"]["ln1"][r]["seeds"][int(s)], "g_roll")
    range_in = {}
    for side, s in sides.items():
        if s["range_side"]:
            far, near = s["farthest"], s["nearest"]
            if far is None or near is None:  # a distance is not known: the side stays a range side and its condition cannot hold
                range_in[side] = {"far": None, "near": None, "g_far": {"1": None, "2": None}, "g_near": {"1": None, "2": None}, "far_class_ln1": None}
            else:
                range_in[side] = {"far": far, "near": near, "g_far": {"1": gp(far, "1"), "2": gp(far, "2")}, "g_near": {"1": gp(near, "1"), "2": gp(near, "2")}, "far_class_ln1": classes["ln1"][far]["roll"]["class"]}
    hr = h_range(range_in, hl["true_condition"])
    e1 = lambda r: {"1": point(RD["all9"]["ln1"][r]["seeds"][1], "E1"), "2": point(RD["all9"]["ln1"][r]["seeds"][2], "E1")}
    hm = h_motion({r: e1(r) for r in final})
    used_all = [r for side in ("small", "large") for r in sides[side]["used_rungs"]]
    hm["variant_vneg_pass_rungs_only"] = h_motion({r: e1(r) for r in used_all})
    return {"sides": sides, "h_law": hl, "h_range": hr, "h_motion": hm}


def ends2_block(parts, ref, RD, hyp, longer, final, vl4_cells):
    """the ends2 part of the document (spec 10, 11.5)"""
    out = {"nine": {}, "delta_e1": {}, "delta_g": {}, "ve3": {}}
    nine = {sdn: parts.get(f"ends2_s{sdn}_nine") for sdn in SEEDS["ends2"]}
    labels = [f"ends2_s{sdn}_e{e}" for sdn in SEEDS["ends2"] for e in plan_epochs("ends2", "nine")]
    judged = EPOCHS["ends2"]["nine"]
    lookups = []

    def label_base(size, lab, sdn):
        part = nine[sdn]
        sdat = part.size_data(size) if part is not None and part.ok and lab in part.labels else None
        if sdat is None:
            return None
        return core0(sdat, part.get(size, f"px/{lab}"), part.get(size, f"ahead1/{lab}"), part.get(size, f"z1/{lab}"), part.get(size, "z1/copy"))

    def end_values(L, size, d026, d248):
        """g_end and u_end of the draws of L (10.1) and the end of the point value"""
        if size == "a080":
            left = L <= 0.0
            g = np.where(left, -L, L)
            d = np.where(left, d026, d248)
            p = L[0]
            end = "a026" if p <= 0.0 else "a248"  # C31: a point value L that is NaN is not <= 0, so the end is a248 (its g_end and u_end are NaN, a null value in the band)
            return g, div(g, d), end
        if size in NEAR_A026:
            return -L, div(-L, d026), "a026"
        return L, div(L, d248), "a248"
    for size in S_IN:
        Rs, _ = ref_lookup(ref, size, "old")
        R26, _ = ref_lookup(ref, "a026", "old")
        R48, _ = ref_lookup(ref, "a248", "old")
        d026, d248 = abs_ln_ratio(Rs, R26), abs_ln_ratio(Rs, R48)
        for nm, v in (("R", Rs), ("a026", R26), ("a248", R48)):
            if not math.isfinite(v):
                lookups.append(f"ends2.nine.{size}: R of {size if nm == 'R' else nm} (kind old)")
        e = None if size == "a080" else ("a026" if size in NEAR_A026 else "a248")
        d_end = None if e is None else fl(d026 if e == "a026" else d248)
        EM, EMj = {}, {}
        for lab in labels:
            sdn = parse_label(lab)[1]
            c = label_base(size, lab, sdn)
            if c is None:
                M = {k: nanvec() for k in EM_KEYS}
                end_r = end_o = e
            else:
                Lr, Lo = ln(div(c["P_roll"], c["PE_roll"])), ln(div(c["P_1"], c["PE_1"]))
                gr, ur, end_r = end_values(Lr, size, d026, d248)
                go, uo, end_o = end_values(Lo, size, d026, d248)
                M = {"P_roll": c["P_roll"], "PE_roll": c["PE_roll"], "P_1": c["P_1"], "PE_1": c["PE_1"], "E1": c["E1"], "L_roll": Lr, "L_one": Lo, "g_end_roll": gr, "u_end_roll": ur, "g_end_one": go, "u_end_one": uo}
            EM[lab] = M
            EMj[lab] = {**M_json(M), "end_roll": end_r, "end_one": end_o}
        seeds_M = {sdn: mean_M([EM[f"ends2_s{sdn}_e{e_}"] for e_ in judged]) for sdn in SEEDS["ends2"]}
        sp = parts_sorted(parts, lambda p: p.arm == "ends2" and p.cond == "nine" and size in p.sizes)
        real, enc, cp, _ = encdec_copy_real(sp[0].size_data(size) if sp else None, 0)
        cls = {}
        for key, m in (("class_roll", "u_end_roll"), ("class_one", "u_end_one")):
            labs = [f"ends2_s{sdn}_e{e_}" for sdn in SEEDS["ends2"] for e_ in judged]
            values = [fl(EM[lab][m][0]) for lab in labs]
            bands = [band(seeds_M[sdn][m]) for sdn in SEEDS["ends2"]]
            c = classify_end(values, [(b["lo"], b["hi"]) for b in bands])
            cls[key] = {"class": c["class"], "labels": labs, "values": values, "seed_bands": {str(s): b for s, b in zip(SEEDS["ends2"], bands)}, **{k: v for k, v in c.items() if k != "class"}}
        out["nine"][size] = {"e": e, "d_end": d_end, "d_end_to_a026": fl(d026), "d_end_to_a248": fl(d248), "real": real, "enc_dec": enc, "copy": cp, "labels": EMj,
                             "seeds": {str(s): {"epochs": list(judged), **M_json(seeds_M[s])} for s in SEEDS["ends2"]},
                             "epoch15": {str(s): M_json(EM[f"ends2_s{s}_e15"]) for s in SEEDS["ends2"]}, "class_roll": cls["class_roll"], "class_one": cls["class_one"]}
        out["nine"][size]["_seed_M"], out["nine"][size]["_EM"] = seeds_M, EM
    # delta E1 (point values, spec 10.1)
    for size in S_IN:
        seeds_v, ref15 = {}, None
        for sdn in SEEDS["ends2"]:
            e1_e = point(out["nine"][size]["_seed_M"][sdn], "E1")
            vals = []
            for e_ in judged:
                b = longer_band(longer, f"all9_s{sdn}_e{e_}", size, "E1") if longer else None
                vals.append(b["value"] if b else None)
            seeds_v[str(sdn)] = fl(e1_e - float(np.mean(vals))) if finite(e1_e) and all(finite(x) for x in vals) else None
        try:
            ref15 = longer["gaps"]["untrained_gap"]["ref"]["ep15"]["cells"][size]["metrics"]["E1"]["arm"]
        except (KeyError, TypeError):
            ref15 = None
        m15 = [point(out["nine"][size]["_EM"][f"ends2_s{sdn}_e15"], "E1") for sdn in SEEDS["ends2"]]
        out["delta_e1"][size] = {"seeds": seeds_v, "epoch15": fl(float(np.mean(m15)) - float(ref15)) if all(finite(x) for x in m15) and finite(ref15) else None, "reference_trained": size in BASELINE}
    # VE3: a026 and a248 of the nine part
    for size in ("a026", "a248"):
        labs_j, seeds_M = {}, {}
        for sdn in SEEDS["ends2"]:
            Ms = []
            for e_ in plan_epochs("ends2", "nine"):
                lab = f"ends2_s{sdn}_e{e_}"
                c = label_base(size, lab, sdn)
                M = {"P_1": c["P_1"], "P_roll": c["P_roll"], "E1": c["E1"]} if c is not None else {k: nanvec() for k in ("P_1", "P_roll", "E1")}
                labs_j[lab] = M_json(M)
                if e_ in judged:
                    Ms.append(M)
            seeds_M[str(sdn)] = M_json(mean_M(Ms))
        out["ve3"][size] = {"labels": labs_j, "seeds": seeds_M}
    # delta g
    gp = lambda arm, r, s: RD[arm]["ln1"][r]["seeds"][s]["g_roll"]
    for rung in final:
        pa = [parts.get(f"all9_s{s}_ln1") for s in SEEDS["all9"]]
        pe = [parts.get(f"ends2_s{s}_ln1") for s in SEEDS["ends2"]]
        gpu = lambda p: (p.meta.get("gpu_name") if isinstance(p.meta.get("gpu_name"), str) else None) if (p is not None and p.ok) else None
        out["delta_g"][rung] = {"seeds": {str(s): band(gp("ends2", rung, s) - gp("all9", rung, s)) for s in SEEDS["ends2"]}, "eval_gpu": {"all9": [gpu(p) for p in pa], "ends2": [gpu(p) for p in pe]},
                                "vl4_largest_abs_diff": dict(vl4_cells)}
    # H-E1, H-E2, H-E3
    he1 = h_e1({s: out["nine"][s]["class_roll"]["class"] for s in S_IN})
    he2 = h_e2({s: {str(sdn): point(out["nine"][s]["_seed_M"][sdn], "u_end_roll") for sdn in SEEDS["ends2"]} for s in MIDDLE5})
    dg = lambda r: {str(s): out["delta_g"][r]["seeds"][str(s)]["value"] for s in SEEDS["ends2"]}
    d_of = lambda r: RD["all9"]["ln1"][r]["d"]
    main_in, var_in = {}, {}
    for side, pred in (("small", lambda r: area(r) < AREA_LOW), ("large", lambda r: area(r) > AREA_HIGH)):
        v = hyp["sides"][side]
        if v["used"]:  # C7: the sides and the farthest rung of H-law (V-neg passed)
            far = v["farthest"]
            main_in[side] = {"farthest": far, "dg": dg(far) if far else {"1": None, "2": None}}
        rungs = [r for r in final if pred(r)]
        if rungs:  # the variant: every final rung, the farthest by d
            far, _ = farthest_nearest(rungs, d_of)
            var_in[side] = {"farthest": far, "dg": dg(far) if far else {"1": None, "2": None}}
    he3 = h_e3(main_in)
    he3["variant_all_final_rungs"] = h_e3(var_in)
    out["h_e1"], out["h_e2"], out["h_e3"] = he1, he2, he3
    for s in S_IN:
        out["nine"][s].pop("_seed_M"), out["nine"][s].pop("_EM")
    return out, lookups


def vl4_block(vl4_dir):
    """inputs.vl4 and the largest differences by GPU name (spec 1.3)"""
    cells, largest = {}, {}
    for gpu, fn in VL4_FILES.items():
        data, sha = read_json_file(os.path.join(vl4_dir, fn)) if vl4_dir else (None, None)
        diff = _dig(data, ("largest_abs_diff_of_the_condition_measures", "diff"))
        cells[gpu] = {"file": fn if sha else None, "sha256": sha, "pass": data.get("pass") if (data and isinstance(data.get("pass"), bool)) else None, "largest_abs_diff": fl(diff) if finite(diff) else None}
        largest[gpu] = cells[gpu]["largest_abs_diff"]
    return cells, largest


def config_block():
    return {"boot_seed": BOOT_SEED, "draws": DRAWS, "size_order": list(SIZE_ORDER), "size_area": {s: area(s) for s in SIZE_ORDER}, "arm_edges": {a: list(e) for a, e in ARM_EDGES.items()},
            "epochs": {a: {c: list(e) for c, e in cs.items()} for a, cs in EPOCHS.items()}, "epochs_described": {a: {c: list(e) for c, e in cs.items()} for a, cs in EPOCHS_DESCRIBED.items()},
            "seeds": {a: list(s) for a, s in SEEDS.items()}, "steps": {k: list(v) for k, v in STEPS.items()},
            "thresholds": {"third": THIRD, "two_thirds": TWO_THIRDS, "g_gap_true": G_GAP_TRUE, "e1_true": E1_TRUE, "e1_false": E1_FALSE, "vneg_min": VNEG_MIN, "delta0_share": DELTA0_SHARE, "he_dg_true": HE_DG_TRUE, "he_dg_false": HE_DG_FALSE}}


# ------------------------------------------------------------------ checks (spec 13) ------------------------------------------------------------------
def used_steps(part, size, key):
    """the steps of an array that the analysis uses -> list of steps"""
    if key in ("px/real", "px/recon"):
        return list(range(13))
    if key == "z1/copy":
        return list(range(1, 13))
    head = key.split("/")[0]
    if head == "px":
        return list(range(1, 13)) if part.start == 0 else list(range(5, 13))
    if head == "ahead1":
        return list(range(2, 13))
    return list(range(1, 13))  # z1/<label>


def run_checks(parts, expected, rungs_info, ref, ctx, classes, ends2, hyp, plan, plan_error, stage0_eq, complete, Ws, ends2_lookups):
    checks = {}

    def put(name, ok, detail):
        checks[name] = {"pass": ok, "detail": detail}
    present = sorted(n for n, p in parts.items() if p.ok)
    missing = [n for n in expected if n not in parts]
    unreadable = sorted((n, p.error) for n, p in parts.items() if not p.ok)
    size_issue = sorted((n, p.size_issue) for n, p in parts.items() if p.ok and p.size_issue)
    put("parts_present", bool(not missing and not unreadable and not size_issue), f"{len([n for n in expected if n in present])} of {len(expected)} expected parts are present" + (f"; missing: {', '.join(missing)}" if missing else "") +
        (f"; unreadable: {', '.join(n + ' (' + e + ')' for n, e in unreadable)}" if unreadable else "") + (f"; not expected but present: {', '.join(sorted(set(present) - set(expected)))}" if set(present) - set(expected) else "") +
        (f"; sizes of the meta and of the arrays differ: {', '.join(n + ' (' + e + ')' for n, e in size_issue)}" if size_issue else ""))
    bad = []
    for n in present:
        p = parts[n]
        want = [f"{p.arm}_s{p.sd}_e{e}" for e in plan_epochs(p.arm, p.cond)]
        if p.labels != want:
            bad.append(f"{n}: has {p.labels}, expected {want}")
    put("labels_complete", not bad, "every part has the labels of its epoch list" if not bad else "; ".join(bad[:5]))
    bad_n, bad_s = [], []
    for n in present:
        p = parts[n]
        for size in p.sizes:
            nn = p.n[size]
            names = p.names[size]
            if nn != N_DEFAULT or names is None or len(names) != N_DEFAULT:
                bad_n.append(f"{n}/{size}: {nn} episodes, {None if names is None else len(names)} names")
            if not np.all(p.kf[size] == 13):
                bad_s.append(f"{n}/{size}: kf is not 13 for every episode")
        bad_n += [f"{n}/{q[1]}/{q[2]}: shape {q[3]}" for q in p.problems if q[0] == "rows"]
        bad_s += [f"{n}/{q[1]}/{q[2]}: shape {q[3]}" for q in p.problems if q[0] == "steps"]
    put("episodes_100_each_size", not bad_n, "every size of every part has 100 episodes and 100 names" if not bad_n else "; ".join(bad_n[:5]))
    put("steps_13", not bad_s, "kf is 13 and every array has 13 steps" if not bad_s else "; ".join(bad_s[:5]))
    nonfinite, n_arrays = [], 0
    for n in present:
        p = parts[n]
        for size in p.sizes:
            for (sz, key), a in p.arr.items():
                if sz != size:
                    continue
                if key in ("z1/copy",) and p.start != 0:
                    continue
                n_arrays += 1
                ks = used_steps(p, size, key)
                if not np.isfinite(a[:, ks]).all():
                    nonfinite.append(f"{n}/{size}/{key}")
        nonfinite += [f"{n}/{q[1]}/{q[2]} (missing)" for q in p.problems if q[0] == "missing"]
    put("px_finite_used_steps", not nonfinite, f"{n_arrays} arrays are finite at the used steps" if not nonfinite else f"{len(nonfinite)} arrays not finite or missing: " + ", ".join(nonfinite[:5]))
    bad_real, bad_names2 = [], []
    for kind in KINDS:
        for size in SIZE_ORDER:
            ps = parts_sorted(parts, lambda p: p.kind == kind and size in p.sizes)
            for q in ps[1:]:
                if q.get(size, "px/real").tobytes() != ps[0].get(size, "px/real").tobytes() or q.get(size, "px/real").shape != ps[0].get(size, "px/real").shape:
                    bad_real.append(f"{kind}/{size}: {q.file} differs from {ps[0].file}")
                if q.names[size] != ps[0].names[size]:
                    bad_names2.append(f"{kind}/{size}: {q.file} differs from {ps[0].file}")
    put("px_real_equal_across_parts", not bad_real, "px/real is bit for bit the same in every part with the same size and kind" if not bad_real else "; ".join(bad_real[:5]))
    put("names_equal_across_parts", not bad_names2, "the episode names of a split are the same in every part" if not bad_names2 else "; ".join(bad_names2[:5]))
    bad_pairs = []
    for size in SIZE_ORDER:
        a = parts_sorted(parts, lambda p: p.kind == "n1" and size in p.sizes)
        b = parts_sorted(parts, lambda p: p.kind == "n3" and size in p.sizes)
        if a and b and a[0].names[size] != b[0].names[size]:
            bad_pairs.append(f"{size}: names of {a[0].file} and {b[0].file} differ")
    put("pairs_index_equal", not bad_pairs, "n1 and n3 episodes with the same number have the same name" if not bad_pairs else "; ".join(bad_pairs[:5]))
    fails = list(ctx.lookup_failures) + list(ends2_lookups)
    put("reference_lookups_complete", not fails, "every distance found its R values" if not fails else f"{len(fails)} lookups failed: " + "; ".join(fails[:5]))
    final, n3 = rungs_info["final"], rungs_info["n3"]
    pb = []
    for n in present:
        p = parts[n]
        if p.cond in ("ln1", "ln1s4") and p.rung_sizes != final:
            pb.append(f"{n}: sizes {p.rung_sizes} differ from the rungs {final}")
        if p.cond == "ln3" and p.rung_sizes != n3:
            pb.append(f"{n}: sizes {p.rung_sizes} differ from the n3 rungs {n3}")
    if plan is not None and (plan["rungs"] != final or plan["n3"] != n3):
        pb.append(f"the plan ({plan['source']}) has rungs {plan['rungs']} and n3 {plan['n3']}; the parts have {final} and {n3}")
    put("rungs_equal_plan_and_part_sizes", not pb, ("the rungs and the n3 rungs of the parts are those of the plan" if plan is not None else f"the plan cannot be resolved ({plan_error}); the parts agree with each other") if not pb else "; ".join(pb[:5]))
    put("stage0_selection_equals_rungs_json", stage0_eq, "the Stage 0 rule applied to stage0.json gives the content of rungs.json" if stage0_eq else ("stage0.json or rungs.json is missing" if stage0_eq is None else "the Stage 0 rule applied to stage0.json differs from rungs.json"))
    nf = []
    for cond, d in classes.items():
        for size, c in d.items():
            for key, cb in c.items():
                if not cb["all_finite"]:
                    nf.append(f"all9.{cond}.{size}.{key}")
    for size, c in ends2["nine"].items():
        for key in ("class_roll", "class_one"):
            if not c[key]["all_finite"]:
                nf.append(f"ends2.nine.{size}.{key}")
    put("class_inputs_finite", not nf, "the u values and seed bands of every class are finite" if not nf else f"{len(nf)} classes have a value that is not finite: " + ", ".join(nf[:5]))
    ok_w = all(bool(np.all(W[0] == 1.0)) and bool(np.all(W.sum(axis=1) == W.shape[1])) for W in Ws)
    put("weights_row0_ones", ok_w, f"row 0 of the {len(Ws)} weight matrices is ones and every row sums to n" if ok_w else "a weight matrix has a row 0 that is not ones or a row that does not sum to n")
    put("complete_law_complete", complete["complete"], "complete_json: complete" if complete["complete"] else ("no complete_json" if complete["complete"] is None else f"complete_json: not complete, failed parts {complete['parts_failed']}"))
    both = []
    for name, h in (("h_law", hyp["h_law"]), ("h_law.variant", hyp["h_law"]["variant_d_n1"]), ("h_range", hyp["h_range"]), ("h_motion", hyp["h_motion"]), ("h_motion.variant", hyp["h_motion"]["variant_vneg_pass_rungs_only"]),
                    ("h_e1", ends2["h_e1"]), ("h_e2", ends2["h_e2"]), ("h_e3", ends2["h_e3"]), ("h_e3.variant", ends2["h_e3"]["variant_all_final_rungs"])):
        if h["true_condition"] and h["false_condition"]:
            both.append(name)
    put("h_marks_consistent", not both, "no H has its true and its false condition together" if not both else "true and false together: " + ", ".join(both))
    return {k: checks[k] for k in CHECK_NAMES}


def inputs_block(parts, eval_dir, stage0_cell, rungs_cell, s1_cell, longer_cell, complete, vl4_cells, frame0_cell=None):
    ib = {"eval_dir": os.path.abspath(eval_dir), "parts": {}}
    for name in sorted(parts, key=lambda n: part_file(n)):
        p = parts[name]
        if not p.ok:
            continue
        m = p.meta
        splits = m.get("splits") if isinstance(m.get("splits"), dict) else None
        ib["parts"][name] = {"file": p.file, "sha256": sha256_file(p.path), "gpu_name": m.get("gpu_name") if isinstance(m.get("gpu_name"), str) else None, "torch": m.get("torch") if isinstance(m.get("torch"), str) else None,
                             "script": m.get("script"), "script_sha256": m.get("script_sha256"), "start_step": p.start, "splits": splits, "labels": list(p.labels), "n_episodes": {s: int(p.n[s]) for s in p.sizes}}
    ib["stage0"], ib["rungs_json"], ib["s1_json"], ib["longer_json"] = stage0_cell, rungs_cell, s1_cell, longer_cell
    ib["complete_law"] = {k: complete[k] for k in ("file", "complete", "parts_expected", "parts_pass", "parts_failed")}
    ib["frame0_json"] = frame0_cell if frame0_cell is not None else {"file": None, "sha256": None}  # spec 11.1: the base name of pairs_frame0.json and its sha256, null when there is no such file
    ib["vl4"] = vl4_cells
    return ib


def complete_block(path):
    data, sha = read_json_file(path)
    if data is None:
        return {"file": None, "complete": None, "parts_expected": None, "parts_pass": None, "parts_failed": None}
    pe, pp, pf = data.get("parts_expected"), data.get("parts_pass"), data.get("parts_failed")
    return {"file": os.path.abspath(path), "complete": data.get("complete") if isinstance(data.get("complete"), bool) else None, "parts_expected": pe if isinstance(pe, int) else None,
            "parts_pass": pp if isinstance(pp, int) else None, "parts_failed": [str(x) for x in pf] if isinstance(pf, list) else None}


def not_found_names(longer_json, vl4_dir, train_dir, complete_path, frame0_path):
    """the base names of the optional input files that do not exist, in the order of the NOTE line (spec 0, C33): the longer_json file, vl4.json, vl4_gpu1.json, place_ends2_s1.json, place_ends2_s2.json, the complete_json file, the frame0_json file.
    stage0.json, rungs.json and s1.json are not in this list."""
    paths = [longer_json] + ([os.path.join(vl4_dir, fn) for fn in VL4_FILES.values()] if vl4_dir else []) + ([os.path.join(train_dir, f"place_ends2_s{sd}.json") for sd in SEEDS["ends2"]] if train_dir else []) + [complete_path, frame0_path]
    return [os.path.basename(p) for p in paths if p and not os.path.exists(p)]


def not_found_note(names):
    """the NOTE line of spec 0 (C33), None when no optional input file is missing"""
    return f"NOTE: input not found: {', '.join(names)}; the cells that need them are null" if names else None


def build_doc(eval_dir, values_dir, longer_json, vl4_dir, train_dir, complete_json=None, cli_rungs=None, cli_n3=None, frame0_json=None, notes=None):
    """-> the document of law.json (clean() makes it json-ready). It reads the files and writes nothing. frame0_json is the path of pairs_frame0.json (default <values_dir>/pairs_frame0.json, spec 1.3).
    notes is a list: the base names of the optional input files that were not found are appended to it (not_found_names), nothing is printed here."""
    if not os.path.isdir(eval_dir):
        raise InputError(f"eval_dir {eval_dir} is not a folder")
    _W_USED.clear()
    parts = discover_parts(eval_dir)
    if not parts:
        raise InputError(f"no part_<arm>_s<sd>_<cond>.npz of the plan in {eval_dir}")
    stage0, stage0_sha = read_json_file(os.path.join(values_dir, "stage0.json"))
    rungs_json, rungs_sha = read_json_file(os.path.join(values_dir, "rungs.json"))
    s1, s1_sha = read_json_file(os.path.join(values_dir, "s1.json"))
    longer, longer_sha = read_json_file(longer_json)
    complete_path = complete_json if complete_json else os.path.join(eval_dir, "check", "complete_law.json")
    frame0_path = frame0_json if frame0_json else os.path.join(values_dir, "pairs_frame0.json")
    if notes is not None:
        notes.extend(not_found_names(longer_json, vl4_dir, train_dir, complete_path, frame0_path))
    complete = complete_block(complete_path)
    frame0, frame0_sha = read_json_file(frame0_path)
    vl4_cells, vl4_largest = vl4_block(vl4_dir)
    plan, plan_error = resolve_plan(cli_rungs, cli_n3, values_dir)
    final, n3, source = rungs_from_parts(parts, plan)
    expected = expected_part_names(n3_expected=(bool(plan["n3"]) if plan else True))
    sel = stage0_selection(stage0) if stage0 is not None else None
    eq = selection_equals(sel, rungs_json)
    rungs = {"source": source, "final": final, "n3": n3, "small": [r for r in final if area(r) < AREA_LOW], "large": [r for r in final if area(r) > AREA_HIGH],
             "plan": plan, "stage0_selection": sel, "stage0_selection_equals_rungs_json": eq, "candidates": candidates_block(stage0, s1, final, n3)}
    ref = build_reference(parts)
    rows, RD, ctx = build_rows(parts, ref, final, n3)
    classes = class_blocks(RD, final, n3)
    classes_v = class_variant_blocks(RD, n3)
    vneg = vneg_block(RD, final)
    vtrained = vtrained_block(rows, longer)
    conditions = conditions_block(RD, parts, final, n3, frame0)
    hyp = hypotheses_block(RD, classes, classes_v, vneg, final, n3)
    ends2, e_lookups = ends2_block(parts, ref, RD, hyp, longer, final, vl4_largest)
    place = training_place_block(longer, train_dir)
    Ws = [weights(n, s) for (n, s) in sorted(_W_USED, key=lambda k: (SIZE_ORDER.index(k[1]), k[0]))]
    checks = run_checks(parts, expected, rungs, ref, ctx, classes, ends2, hyp, plan, plan_error, eq, complete, Ws, e_lookups)
    script = os.path.abspath(__file__)
    spec = os.path.join(HERE, "ANALYSIS_SPEC.md")
    doc = {"made_by": "analyze_law.py", "script": os.path.relpath(script, ROOT), "script_sha256": sha256_file(script), "spec_sha256": sha256_file(spec) if os.path.exists(spec) else None,
           "config": config_block(), "inputs": inputs_block(parts, eval_dir, file_cell(os.path.join(values_dir, "stage0.json"), stage0_sha), file_cell(os.path.join(values_dir, "rungs.json"), rungs_sha),
                                                            file_cell(os.path.join(values_dir, "s1.json"), s1_sha), file_cell(longer_json, longer_sha), complete, vl4_cells,
                                                            {"file": os.path.basename(frame0_path) if frame0_sha is not None else None, "sha256": frame0_sha}),
           "rungs": rungs, "reference": {k: ref[k] for k in KINDS}, "rows": rows, "classes": classes, "classes_variant_d_n1": classes_v, "vneg": vneg, "vtrained": vtrained, "conditions": conditions,
           "hypotheses": hyp, "ends2": ends2, "training_place": place, "checks": checks, "checks_pass": bool(all(c["pass"] is True or c["pass"] is None for c in checks.values()))}
    return clean(doc)


# ------------------------------------------------------------------ command line ------------------------------------------------------------------
def load_report():
    try:
        import law_report
        return law_report, None
    except Exception as e:  # not written yet, or broken: the values are the product
        return None, f"{type(e).__name__}: {e}"


def run(eval_dir, values_dir, out_dir, longer_json, vl4_dir, train_dir, complete_json=None, rungs=None, n3_rungs=None, figures=True, frame0_json=None, notes=None):
    """analysis, writing and exit code (spec 0). notes: see build_doc."""
    t0 = time.time()
    doc = build_doc(eval_dir, values_dir, longer_json, vl4_dir, train_dir, complete_json, rungs, n3_rungs, frame0_json, notes)
    text = json.dumps(doc, indent=1, allow_nan=False) + "\n"
    law_path = os.path.join(values_dir, "law.json")
    atomic_write(law_path, text)
    report = {"report": "not available", "tables": None, "figures": None}
    mod, err = load_report()
    if mod is not None:
        report["report"] = "available"
        try:
            md = mod.make_tables(json.loads(text))  # a fresh copy of the written document: a report cannot change what is written
            tpath = os.path.join(out_dir, "tables_law.md")
            atomic_write(tpath, md if md.endswith("\n") else md + "\n")
            report["tables"] = {"file": os.path.abspath(tpath), "sha256": sha256_file(tpath)}
        except Exception as e:
            report["tables"] = f"failed: {type(e).__name__}: {e}"
            print(f"tables not made: {e!r}", file=sys.stderr)
        if figures:
            try:
                fdir = os.path.join(out_dir, "figures")
                os.makedirs(fdir, exist_ok=True)
                report["figures"] = list(mod.make_figures(json.loads(text), fdir))
            except Exception as e:
                report["figures"] = f"failed: {type(e).__name__}: {e}"
                print(f"figures not made: {e!r}", file=sys.stderr)
        else:
            report["figures"] = "skipped (--no_figures)"
    else:
        print(f"law_report not available: {err}", file=sys.stderr)
    rc = 0 if doc["checks_pass"] else 1
    run_doc = {"made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "elapsed_s": round(time.time() - t0, 1), "python": sys.version.split()[0], "numpy": np.__version__,
               "device": "cpu", "torch_imported": "torch" in sys.modules, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
               "law_json": os.path.abspath(law_path), "law_json_sha256": hashlib.sha256(text.encode()).hexdigest(), "script_sha256": doc["script_sha256"], "checks_pass": doc["checks_pass"], "exit_code": rc,
               "failed_checks": [k for k, c in doc["checks"].items() if c["pass"] is False], **report, "report_import_error": err}
    atomic_write(os.path.join(values_dir, "law_run.json"), json.dumps(clean(run_doc), indent=1, allow_nan=False) + "\n")
    return rc, doc


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--eval_dir", default=DEFAULTS["eval_dir"])
    ap.add_argument("--values_dir", default=DEFAULTS["values_dir"])
    ap.add_argument("--out_dir", default=DEFAULTS["out_dir"])
    ap.add_argument("--longer_json", default=DEFAULTS["longer_json"])
    ap.add_argument("--vl4_dir", default=DEFAULTS["vl4_dir"])
    ap.add_argument("--train_dir", default=DEFAULTS["train_dir"])
    ap.add_argument("--complete_json", default=None)
    ap.add_argument("--frame0_json", default=None, help="pairs_frame0.json of pairs_frame0_law.py (spec 1.3, optional; default <values_dir>/pairs_frame0.json)")
    ap.add_argument("--rungs", default=None)
    ap.add_argument("--n3_rungs", default=None)
    ap.add_argument("--no_figures", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--tmp_dir", default=None, help="selftest only: the folder for the fake data (default runs/lab/size_law/selftest_tmp, removed at the end)")
    ap.add_argument("--keep", action="store_true", help="selftest only: keep the fake data")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest(a.tmp_dir, a.keep)
    notes = []
    try:
        rc, doc = run(a.eval_dir, a.values_dir, a.out_dir, a.longer_json, a.vl4_dir, a.train_dir, a.complete_json, a.rungs, a.n3_rungs, figures=not a.no_figures, frame0_json=a.frame0_json, notes=notes)
    except InputError as e:
        print(f"analyze_law.py: input error: {e}", file=sys.stderr)
        return 2
    except Exception:  # a failure inside the analysis writes nothing before the document is complete: exit code 2 with the traceback
        import traceback
        traceback.print_exc()
        print("analyze_law.py: the analysis failed before the document was complete", file=sys.stderr)
        return 2
    bad = [k for k, c in doc["checks"].items() if c["pass"] is False]
    h = doc["hypotheses"]
    if notes:  # C33: one line before the summary (the chain shows the last two lines of the log)
        print(not_found_note(notes))
    print(f"analyze_law: {len(doc['inputs']['parts'])} parts, rungs {doc['rungs']['final']} (n3 {doc['rungs']['n3']}); marks H-law {h['h_law']['mark']} (variant d_n1 {h['h_law']['variant_d_n1']['mark']}), H-range {h['h_range']['mark']}, H-motion {h['h_motion']['mark']}, "
          f"H-E1 {doc['ends2']['h_e1']['mark']}, H-E2 {doc['ends2']['h_e2']['mark']}, H-E3 {doc['ends2']['h_e3']['mark']}; checks_pass {doc['checks_pass']}" + (f" (failed: {', '.join(bad)})" if bad else "") + f"; written {a.values_dir}/law.json")
    return rc


# ------------------------------------------------------------------ selftest (spec 14) ------------------------------------------------------------------
class OpenGuard:
    """while active, opening or listing anything under a forbidden folder raises PermissionError (and is recorded in .blocked). The selftest runs under a guard for the real values folder (spec 14.3 item 13)."""

    def __init__(self, forbidden):
        self.forbidden = [os.path.realpath(f) for f in forbidden]
        self.blocked = []

    def check(self, path):
        try:
            rp = os.path.realpath(os.fspath(path))
        except TypeError:  # a file descriptor
            return
        for f in self.forbidden:
            if rp == f or rp.startswith(f + os.sep):
                self.blocked.append(rp)
                raise PermissionError(f"selftest guard: {rp} is under the forbidden folder {f}")

    def __enter__(self):
        self.saved = (builtins.open, io.open, os.open, os.listdir, os.scandir)
        saved, guard = self.saved, self

        def g_open(file, *a, **k):
            guard.check(file)
            return saved[0](file, *a, **k)

        def g_io_open(file, *a, **k):
            guard.check(file)
            return saved[1](file, *a, **k)

        def g_os_open(path, *a, **k):
            guard.check(path)
            return saved[2](path, *a, **k)

        def g_listdir(path=".", *a, **k):
            guard.check(path)
            return saved[3](path, *a, **k)

        def g_scandir(path=".", *a, **k):
            guard.check(path)
            return saved[4](path, *a, **k)
        builtins.open, io.open, os.open, os.listdir, os.scandir = g_open, g_io_open, g_os_open, g_listdir, g_scandir
        return self

    def __exit__(self, *exc):
        builtins.open, io.open, os.open, os.listdir, os.scandir = self.saved
        return False


def compare_tree(exp, got, path, errs, tol):
    """walk the expected tree (dicts, lists, numbers, strings, bools, None) and compare it with the same path in the document. A BAND in the document stands for its value. Extra keys of the document are not looked at."""
    if isinstance(exp, dict):
        if not isinstance(got, dict):
            errs.append(f"{path}: not a dict")
            return
        for k, v in exp.items():
            if k.startswith("frac_"):  # a helper of law_synth.py, not a key of the document
                continue
            if k.endswith("_band"):  # law_synth gives the band (value, lo, hi, nan_draws) of the measure that has the same name without _band
                if k[:-5] in got:
                    compare_tree(v, got[k[:-5]], f"{path}.{k[:-5]}", errs, tol)
                continue
            if k not in got:
                errs.append(f"{path}.{k}: missing")
            else:
                compare_tree(v, got[k], f"{path}.{k}", errs, tol)
        return
    if isinstance(exp, list):
        if not isinstance(got, list) or len(got) != len(exp):
            errs.append(f"{path}: list differs")
            return
        for i, (a, b) in enumerate(zip(exp, got)):
            compare_tree(a, b, f"{path}[{i}]", errs, tol)
        return
    if isinstance(got, dict) and "value" in got and "nan_draws" in got:
        got = got["value"]
    elif isinstance(got, dict) and "class" in got and isinstance(exp, str):
        got = got["class"]
    if exp is None:
        ok = got is None
    elif isinstance(exp, (bool, str)):
        ok = got == exp and type(got) == type(exp)
    else:
        ok = isinstance(got, (int, float)) and not isinstance(got, bool) and abs(float(got) - float(exp)) <= tol * max(1.0, abs(float(exp)))
    if not ok:
        errs.append(f"{path}: expected {exp!r}, got {got!r}"[:200])


def first_difference(a, b, path=""):
    """the path and the two values of the first difference of two json trees, for the message of a failed comparison. None when they are equal."""
    if isinstance(a, dict) and isinstance(b, dict):
        for k in a:
            if k not in b:
                return f"{path}.{k}: only in the first"
            r = first_difference(a[k], b[k], f"{path}.{k}")
            if r:
                return r
        for k in b:
            if k not in a:
                return f"{path}.{k}: only in the second"
        return None
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return f"{path}: lengths {len(a)} and {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            r = first_difference(x, y, f"{path}[{i}]")
            if r:
                return r
        return None
    return None if a == b else f"{path}: {a!r} and {b!r}"[:300]


def _no_warning(fn, pred):
    """True when fn() raises no warning (numpy's RuntimeWarnings included) and pred(its result) holds (a helper of the selftest, v2.7)"""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            r = fn()
        except Exception:
            return False
    return not caught and bool(pred(r))


def _selftest_pure(check):
    """the functions of the decisions with hand inputs (spec 14.1, items 4, 6, 7, 8 and the pure part of 5)"""
    ten = lambda x: [x] * 10
    third, two = 1.0 / 3.0, 2.0 / 3.0
    # item 4: the thresholds exactly, as float literals
    check("4 classify_roll: ten u and both band hi equal to 1.0 / 3.0 -> kept", classify_roll(ten(third), [(0.1, third), (0.1, third)])["class"] == "kept")
    check("4 classify_roll: a band hi 1e-9 above 1/3 -> not kept", classify_roll(ten(third), [(0.1, third), (0.1, third + 1e-9)])["class"] != "kept")
    check("4 classify_roll: ten u and both band lo equal to 2.0 / 3.0 -> clamped", classify_roll(ten(two), [(two, 0.9), (two, 0.9)])["class"] == "clamped")
    check("4 classify_roll: a band lo 1e-9 below 2/3 -> not clamped", classify_roll(ten(two), [(two, 0.9), (two - 1e-9, 0.9)])["class"] != "clamped")
    check("4 classify_roll: all u at 1/3 and the bands in [1/3, 2/3] -> kept before partial (kept first)", classify_roll(ten(third), [(third, third), (third, third)])["class"] == "kept")
    check("4 classify_roll: u in the middle and the bands in the middle -> partial", classify_roll(ten(0.5), [(0.4, 0.6), (0.45, 0.55)])["class"] == "partial")
    check("4 classify_roll: a value that is not finite or a band that is not finite -> undetermined", classify_roll([0.1] * 9 + [None], [(0.0, 0.2)] * 2)["class"] == "undetermined"
          and classify_roll(ten(0.1), [(0.0, 0.2), (float("nan"), 0.2)])["class"] == "undetermined")
    check("4 classify_roll: one value just above 1/3 breaks kept and partial needs the bands in the middle -> undetermined", classify_roll([0.1] * 9 + [third + 1e-9], [(0.0, 0.2)] * 2)["class"] == "undetermined")
    check("4 classify_end: all u 1/3 and the bands [-1/3, 1/3] -> kept (kept first)", classify_end(ten(third), [(-third, third), (-third, third)])["class"] == "kept")
    check("4 classify_end: all u 1/3 and the band lo at 1/3 -> toward", classify_end(ten(third), [(third, 0.9), (third, 0.9)])["class"] == "toward")
    check("4 classify_end: all u -1/3 and the band hi at -1/3 -> away; hi 1e-9 above -> undetermined", classify_end(ten(-third), [(-0.9, -third)] * 2)["class"] == "away"
          and classify_end(ten(-third), [(-0.9, -third), (-0.9, -third + 1e-9)])["class"] == "undetermined")
    # item 6: V-neg
    check("6 vneg_pass(1.0 / 3.0) is False and vneg_pass(1.0 / 3.0 + 1e-9) is True (strictly above)", vneg_pass(third) is False and vneg_pass(third + 1e-9) is True)
    check("6 vneg_pass(None) and vneg_pass(NaN) are None", vneg_pass(None) is None and vneg_pass(float("nan")) is None)
    # item 7: thresholds of H-range, H-motion, delta0, H-E3
    r = h_range({"small": {"far": "a010", "near": "a020", "g_far": {"1": 0.10, "2": 0.10}, "g_near": {"1": 0.0, "2": 0.0}, "far_class_ln1": "partial"}}, False)
    check("7 h_range: g_far 0.10 and g_near 0.0 -> both_diff_ge_gap, true condition", r["per_side"]["small"]["both_diff_ge_gap"] is True and r["true_condition"] is True and r["mark"] == "true")
    r = h_range({"small": {"far": "a010", "near": "a020", "g_far": {"1": 0.0, "2": -0.1}, "g_near": {"1": 0.0, "2": 0.0}, "far_class_ln1": "partial"}}, False)
    check("7 h_range: both differences <= 0 (0.0 counts) -> false condition", r["per_side"]["small"]["both_diff_le_zero"] is True and r["false_condition"] is True and r["mark"] == "false")
    r = h_range({"small": {"far": "a010", "near": "a020", "g_far": {"1": 0.3, "2": 0.3}, "g_near": {"1": 0.1, "2": 0.1}, "far_class_ln1": "kept"}}, True)
    check("7 h_range: H-law true makes the false condition", r["false_condition"] is True and r["true_condition"] is False and r["mark"] == "false")
    m = h_motion({"a010": {"1": 0.80, "2": 0.80}, "a020": {"1": 0.5, "2": 0.5}})
    check("7 h_motion: E1 0.80 in both seeds -> both_le_e1_true, true condition", m["per_rung"]["a010"]["both_le_e1_true"] is True and m["true_condition"] is True and m["mark"] == "true")
    m = h_motion({"a010": {"1": 1.0, "2": 1.0}, "a020": {"1": 0.5, "2": 0.5}})
    check("7 h_motion: E1 1.0 in both seeds -> both_ge_e1_false, false condition", m["per_rung"]["a010"]["both_ge_e1_false"] is True and m["false_condition"] is True and m["mark"] == "false")
    m = h_motion({"a010": {"1": 0.8000001, "2": 0.5}, "a020": {"1": 0.99, "2": 1.0}})
    check("7 h_motion: 0.8000001 and a pair 0.99, 1.0 -> undetermined", m["mark"] == "undetermined")
    x = 0.07
    check("7 delta0 mark: abs_mean_delta0 equal to 0.10 * |diff| -> False (strictly greater), a hair above -> True", delta0_flag(0.10 * abs(x), x) is False and delta0_flag(0.10 * abs(x) + 1e-12, x) is True and delta0_flag(None, x) is None)
    e = h_e3({"small": {"farthest": "a010", "dg": {"1": 0.10, "2": -0.10}}})
    check("7 h_e3: |dg| = 0.10 in both seeds -> true condition", e["per_side"]["small"]["both_abs_le_true"] is True and e["true_condition"] is True and e["mark"] == "true")
    e = h_e3({"small": {"farthest": "a010", "dg": {"1": 0.20, "2": -0.20}}})
    check("7 h_e3: |dg| = 0.20 in both seeds -> false condition", e["per_side"]["small"]["both_abs_ge_false"] is True and e["false_condition"] is True and e["mark"] == "false")
    check("7 h_e3: no used side -> undetermined", h_e3({})["mark"] == "undetermined")
    # item 8: H-E1, H-E2
    k7 = {s: "kept" for s in S_IN}
    check("8 h_e1: seven kept -> true", h_e1(k7)["mark"] == "true")
    one = dict(k7, a080="toward")
    check("8 h_e1: one of the five middle sizes toward -> undetermined", h_e1(one)["mark"] == "undetermined" and h_e1(one)["n_middle_toward_or_away"] == 1)
    two_ = dict(k7, a080="toward", a125="away")
    check("8 h_e1: two of the five middle sizes toward or away -> false", h_e1(two_)["mark"] == "false" and h_e1(two_)["n_middle_toward_or_away"] == 2)
    edge_only = dict(k7, a040="toward", a200="toward")
    check("8 h_e1: toward at the outer sizes (a040, a200) does not count -> undetermined", h_e1(edge_only)["mark"] == "undetermined")
    u = {s: {"1": 0.1, "2": 0.1} for s in MIDDLE5}
    check("8 h_e2: all five middle sizes have a seed below 1/3 -> false", h_e2(u)["mark"] == "false")
    u2 = dict(u, a060={"1": third, "2": 0.5}, a080={"1": 0.4, "2": third})
    check("8 h_e2: two sizes with both seeds >= 1/3 (1.0 / 3.0 counts) -> true", h_e2(u2)["mark"] == "true" and h_e2(u2)["n_middle_both_ge_third"] == 2)
    u3 = dict(u, a060={"1": 0.5, "2": 0.5})
    check("8 h_e2: one size with both seeds >= 1/3 and the others below -> undetermined", h_e2(u3)["mark"] == "undetermined")
    u4 = {s: {"1": 0.5, "2": 0.5} for s in MIDDLE5}
    check("8 h_e2: all above -> true", h_e2(u4)["mark"] == "true" and h_e2(u4)["all_middle_have_a_seed_lt_third"] is False)
    # the other H functions on hand classes (item 5 and 8 pieces)
    hl = h_law({"small": {"farthest": "a010", "class_ln1": "kept", "has_n3": False, "class_ln3": None, "class_ln1s4": "kept"}})
    check("5 h_law: kept at ln1 and ln1s4, no n3 at the farthest rung -> true", hl["mark"] == "true" and hl["per_side"]["small"]["true_part"] is True)
    hl = h_law({"small": {"farthest": "a010", "class_ln1": "kept", "has_n3": True, "class_ln3": "partial", "class_ln1s4": "kept"}})
    check("5 h_law: n3 not kept -> not true, and not false (ln1 kept)", hl["mark"] == "undetermined" and hl["per_side"]["small"]["true_part"] is False and hl["per_side"]["small"]["false_part"] is False)
    hl = h_law({"small": {"farthest": "a010", "class_ln1": "partial", "has_n3": False, "class_ln3": None, "class_ln1s4": "kept"}, "large": {"farthest": "a500", "class_ln1": "kept", "has_n3": False, "class_ln3": None, "class_ln1s4": "kept"}})
    check("5 h_law: one used side partial -> false, whatever the other side", hl["mark"] == "false")
    check("5 h_law: no used side -> undetermined", h_law({})["mark"] == "undetermined" and h_law({})["used_sides"] == [])
    check("5 mark_of: true wins when both conditions hold", mark_of(True, True) == "true")
    far, near = farthest_nearest(["a020", "a015", "a010"], {"a020": 0.26, "a015": 0.55, "a010": 0.96}.get)
    check("5 farthest_nearest: the largest and the smallest d", far == "a010" and near == "a020")
    far, near = farthest_nearest(["a020", "a015"], lambda r: 0.5)
    check("5 farthest_nearest: equal d -> the first rung of the list for both", far == "a020" and near == "a020")
    check("5 farthest_nearest: a d that is not finite -> (None, None)", farthest_nearest(["a020", "a015"], {"a020": 0.5, "a015": float("nan")}.get) == (None, None))
    # item 5: the Stage 0 rule on hand dicts, and the comparison with rungs.json
    from_fix = lambda passing, n3=(): {"candidates": {n: {"candidate_passes": n in passing, "n3_usable": n in n3} for n in CANDIDATES}}
    allp = set(CANDIDATES)
    s = stage0_selection(from_fix(allp, {"a020", "a300"}))
    check("5 Stage 0 rule: all pass -> small a020, a015, a010 and large a300, a350, a500; n3 follows the flag", s["small"]["rungs"] == ["a020", "a015", "a010"] and s["large"]["rungs"] == ["a300", "a350", "a500"]
          and s["small"]["n3_usable"] == {"a020": True, "a015": False, "a010": False} and s["h_range_sides"] == ["small", "large"])
    s = stage0_selection(from_fix(allp - {"a010"}))
    check("5 Stage 0 rule: a010 fails -> the far small rung is a012 (fallback)", s["small"]["rungs"] == ["a020", "a015", "a012"] and s["small"]["far_rung"] == "a012" and s["small"]["far_is_fallback"] is True)
    check("5 Stage 0 rule: a010 passes -> a010 is used and a012 is not", stage0_selection(from_fix(allp | {"a012"}))["small"]["rungs"] == ["a020", "a015", "a010"])
    s = stage0_selection(from_fix(allp - {"a500"}))
    check("5 Stage 0 rule: a500 fails -> a420", s["large"]["rungs"] == ["a300", "a350", "a420"])
    s = stage0_selection(from_fix({"a010"} | {"a300", "a350", "a500"}))
    check("5 Stage 0 rule: one small rung (a010 only) -> not a H-range side, still an H-law side", s["small"]["rungs"] == ["a010"] and s["h_range_sides"] == ["large"] and s["h_law_sides"] == ["small", "large"])
    s = stage0_selection(from_fix({"a300", "a350", "a500"}))
    check("5 Stage 0 rule: no small rung -> H-law on the large side only", s["small"]["rungs"] == [] and s["h_law_sides"] == ["large"] and s["both_sides_empty"] is False)
    check("5 Stage 0 rule: nothing passes -> both_sides_empty", stage0_selection(from_fix(set()))["both_sides_empty"] is True)
    sel = stage0_selection(from_fix(allp, {"a020"}))
    same = json.loads(json.dumps(sel))
    check("5 selection_equals: the same content -> True, a different n3 flag -> False, a missing file -> None", selection_equals(sel, same) is True
          and selection_equals(sel, dict(same, small=dict(same["small"], n3_usable={"a020": False, "a015": False, "a010": False}))) is False and selection_equals(sel, None) is None and selection_equals(None, same) is None)
    check("5 selection_equals: h_law_sides or both_sides_empty differ -> False", selection_equals(sel, dict(same, h_law_sides=["small"])) is False and selection_equals(sel, dict(same, both_sides_empty=True)) is False)
    # the float rules
    check("2.3 ln and div: ln(0) and ln(-1) are NaN, 1/0 and NaN/1 are NaN, -0.0 is written 0.0", np.isnan(ln(0.0)) and np.isnan(ln(-1.0)) and np.isnan(ln(float("inf"))) and np.isnan(div(1.0, 0.0)) and np.isnan(div(float("nan"), 1.0))
          and fl(-0.0) == 0.0 and str(fl(-0.0)) == "0.0" and fl(float("inf")) is None and fl(float("nan")) is None)
    x = np.zeros((4, 3))
    x[1, 1] = np.nan
    Wt = np.ones((5, 4))
    got = wmat(Wt, x)
    check("2.3 wmat: a column with a NaN is NaN in every draw, row 0 included; the other columns are sums", np.isnan(got[:, 1]).all() and (got[:, 0] == 0.0).all())
    v = np.array([1.0, 2.0, 3.0] + [np.nan] * 0)
    check("2.3 vmean spreads NaN (no nanmean)", np.isnan(vmean([np.array([1.0, np.nan]), np.array([2.0, 3.0])])[1]))
    b = band(np.full(DRAWS + 1, np.nan))
    check("2.4 a band of all NaN draws is {value null, lo null, hi null, nan_draws 2000}", b == {"value": None, "lo": None, "hi": None, "nan_draws": DRAWS})
    vv = np.linspace(0, 1, DRAWS + 1)
    bb = band(vv)
    check("2.2 band: lo and hi are the 2.5 and 97.5 percentiles of the draws (linear), value is the first element", bb["value"] == 0.0 and abs(bb["lo"] - float(np.percentile(vv[1:], 2.5))) < 1e-15 and abs(bb["hi"] - float(np.percentile(vv[1:], 97.5))) < 1e-15 and bb["nan_draws"] == 0)
    Wa = weights(100, "a026")
    rng = np.random.default_rng([0, SIZE_ORDER.index("a026"), 2000])
    check("2.2 weights: row 0 ones, rows 1.. the multinomial counts of default_rng([0, index in SIZE_ORDER, 2000]); the index of a026 is 4", SIZE_ORDER.index("a026") == 4 and (Wa[0] == 1.0).all()
          and (Wa[1:] == rng.multinomial(100, np.full(100, 0.01), size=2000)).all() and (Wa.sum(axis=1) == 100).all())

    # ---- spec 14.4 A1 (v2.6): the limits of the partial class and the order clamped before partial, as float literals (a part cannot be made to hit these values exactly, spec 14.1)
    third, two = 1.0 / 3.0, 2.0 / 3.0
    check("A1 classify_roll: ten u at 2.0 / 3.0 and both bands (2.0 / 3.0, 2.0 / 3.0) -> clamped (clamped comes before partial: the same input is also all in the middle)", classify_roll([two] * 10, [(two, two)] * 2)["class"] == "clamped")
    check("A1 classify_roll: ten u at 1.0 / 3.0 and both bands (1.0 / 3.0, 1.0 / 3.0) -> kept (kept comes before partial)", classify_roll([third] * 10, [(third, third)] * 2)["class"] == "kept")
    check("A1 classify_roll: ten u at 0.5 and both bands (1.0 / 3.0, 2.0 / 3.0), the two ends of the band exactly at the limits -> partial", classify_roll([0.5] * 10, [(third, two)] * 2)["class"] == "partial")
    check("A1 classify_roll: ten u at 0.5 and both bands (0.3, 0.5), or both bands (0.5, 0.7) (an end of the band outside the limits) -> undetermined", classify_roll([0.5] * 10, [(0.3, 0.5)] * 2)["class"] == "undetermined"
          and classify_roll([0.5] * 10, [(0.5, 0.7)] * 2)["class"] == "undetermined")
    check("A1 classify_roll: five u at 1.0 / 3.0 and five at 0.5 with both bands (1.0 / 3.0, 0.5) -> partial (u at the lower limit)", classify_roll([third] * 5 + [0.5] * 5, [(third, 0.5)] * 2)["class"] == "partial")
    check("A1 classify_roll: ten u at 1.0 / 3.0 with both bands (1.0 / 3.0, 0.5) -> partial (u at the lower limit and a band hi above 1/3, so not kept)", classify_roll([third] * 10, [(third, 0.5)] * 2)["class"] == "partial")
    check("A1 classify_roll: ten u at 2.0 / 3.0 with both bands (0.5, 2.0 / 3.0) -> partial (u at the upper limit and a band lo below 2/3, so not clamped)", classify_roll([two] * 10, [(0.5, two)] * 2)["class"] == "partial")
    check("A1 classify_roll: ten u at 0.5 with both bands (0.4, 2.0 / 3.0) -> partial (a band hi at the upper limit)", classify_roll([0.5] * 10, [(0.4, two)] * 2)["class"] == "partial")
    # ---- C32, C33 (v2.6): the pure functions with literal inputs
    ent = lambda mx, mn: {"pairs": {"a020": {"max_abs_diff": mx, "mean_abs_diff": mn}}}

    def f0_or_raised(x):  # a function that raises on an odd input is a failed check, not a crash of the whole selftest (v2.7)
        try:
            return frame0_difference(x, "a020")
        except Exception as e:
            return f"raised {type(e).__name__}"
    check("C32 frame0_difference: [3, 7, 5, 4] and [0.5, 1.5, 1.0, 0.0] give n_pairs 4, max of max 7.0, mean of max 4.75, mean of mean 0.75, max of mean 1.5", f0_or_raised(ent([3, 7, 5, 4], [0.5, 1.5, 1.0, 0.0])) == {"n_pairs": 4, "max_of_max": 7.0, "mean_of_max": 4.75, "mean_of_mean": 0.75, "max_of_mean": 1.5})
    check("C32 frame0_difference: no file (None), a size that is not in the file, lists of different lengths, empty lists, a value that is not finite (NaN, inf), a list that is not a list, an entry that is not a dict -> null",
          all(f0_or_raised(x) is None for x in (None, {}, {"pairs": {}}, {"pairs": []}, {"pairs": {"a026": {"max_abs_diff": [1], "mean_abs_diff": [1.0]}}}, ent([1, 2], [1.0]), ent([], []), ent([1, float("nan")], [1.0, 1.0]), ent([1, 2], [1.0, float("inf")]),
                                                ent(5, 5.0), ent([[1, 2]], [[1.0, 2.0]]), {"pairs": {"a020": [1, 2]}})))
    check("C32 frame0_difference: lists that are nested in one of the two lists only (the outer lengths are equal: [[1, 2], [3, 4]] with [0.5, 0.7], and [1, 2] with [[0.5], [0.7]]) -> null (each list must be flat)",
          all(f0_or_raised(x) is None for x in (ent([[1, 2], [3, 4]], [0.5, 0.7]), ent([1, 2], [[0.5], [0.7]]))))
    check("C32 frame0_difference: a mean that overflows (two values of 1e308) gives inf for mean_of_max and no warning on stderr; the other values are numbers (the leaf is null in the json, spec 11.4)",
          _no_warning(lambda: f0_or_raised(ent([1e308, 1e308], [0.5, 1.5])), lambda r: isinstance(r, dict) and r["mean_of_max"] == float("inf") and r["max_of_max"] == 1e308 and r["mean_of_mean"] == 1.0))
    check("C33 not_found_note: the names are joined with a comma and a space after 'NOTE: input not found: ', and nothing is written for an empty list", not_found_note(["a.json"]) == "NOTE: input not found: a.json; the cells that need them are null" and not_found_note([]) is None)


SELFTEST_TMP = f"{ROOT}/runs/lab/size_law/selftest_tmp"
VERDICT_PHRASES = ("is true", "is false", "참이다", "거짓이다", "가를 수 없음", "refuted", "is confirmed", "is supported")
LAW_ENV = ("LAW_RUNGS", "LAW_N3_RUNGS", "LAW_RUNGS_SOURCE", "LAW_S1_FILE", "LAW_RUNGS_FILE")


class _NoLawEnv:
    """no LAW_* variable of the shell reaches the plan during the selftest"""

    def __enter__(self):
        self.saved = {k: os.environ.pop(k, None) for k in LAW_ENV}
        return self

    def __exit__(self, *exc):
        for k, v in self.saved.items():
            if v is not None:
                os.environ[k] = v
        return False


def _paths(root):
    return {"eval_dir": f"{root}/eval", "values_dir": f"{root}/values", "out_dir": f"{root}/out", "longer_json": f"{root}/longer.json", "vl4_dir": f"{root}/vl4", "train_dir": f"{root}/train"}


def _run_root(root, **kw):
    kw.setdefault("figures", False)
    return run(**_paths(root), **kw)


def _failed(doc):
    return sorted(k for k, c in doc["checks"].items() if c["pass"] is False)


def _strip_paths(doc):
    """the document without the entries that hold a path (the jq deletions of spec 14.3 item 12), as a sorted json text"""
    d = json.loads(json.dumps(doc))
    d.pop("script", None)
    d["inputs"].pop("eval_dir", None)
    for p in d["inputs"]["parts"].values():
        p.pop("file", None)
    for k in ("stage0", "rungs_json", "s1_json", "longer_json", "complete_law"):
        d["inputs"][k].pop("file", None)
    d["rungs"].pop("source", None)
    for v in d["training_place"].values():
        v.pop("source", None)
    for v in d["checks"].values():
        v.pop("detail", None)
    return json.dumps(d, sort_keys=True)


def _edit_part(root, name, fn):
    """rewrite a part of a built root after fn(arrays) changed its arrays (hard links of the other parts stay untouched)"""
    path = f"{root}/eval/part_{name}.npz"
    z = np.load(path, allow_pickle=False)
    data = {k: np.array(z[k]) for k in z.files}
    fn(data)
    tmp = path + ".tmp.npz"
    np.savez(tmp, **data)
    os.replace(tmp, path)


def _edit_meta(data, fn):
    m = json.loads(str(data["meta"]))
    fn(m)
    data["meta"] = np.array(json.dumps(m))


def _link_copy(src, dst):
    import shutil
    shutil.copytree(src, dst, copy_function=os.link)


def _selftest_synth(check, tmp):
    """the part-level items of spec 14.3 with the fake parts of law_synth.py (it knows the exact answers)"""
    import shutil
    try:
        import law_synth as LS
    except Exception as e:
        check("law_synth.py can be imported", False, repr(e))
        return
    tolerance = 1e-12
    built = {}

    def build(name, scenario, **kw):
        root = os.path.join(tmp, name)
        kw.setdefault("full_keys", False)
        exp = LS.build(root, scenario, **kw)
        built[name] = (root, exp)
        return root, exp

    def compare(label, doc, exp, sections=("reference", "rows", "classes", "vneg", "vtrained", "conditions", "ends2")):
        errs, n = [], 0
        for sec in sections:
            if sec in exp and exp[sec] is not None and sec in doc:
                want = exp[sec]
                if sec == "rows":  # A law_synth of spec v2 has copy = R(0) / R(k) and copy_hold = R(4) / R(k) in a start-4 row. Spec v2.1 (C17) has copy = R(4) / R(k) and copy_from0 = R(0) / R(k).
                    want = json.loads(json.dumps(want))
                    for conds in want.values():
                        for rows_ in conds.values():
                            for row in rows_.values():
                                if "copy_hold" in row:
                                    row["copy_from0"], row["copy"] = row["copy"], row.pop("copy_hold")
                if sec == "ends2":  # law_synth gives the epoch 15 cells the end_roll and end_one of a label cell. Spec 11.5 types them EM, and the end marks are in the label cells only.
                    want = json.loads(json.dumps(want))
                    for ent in want["nine"].values():
                        for cell in ent["epoch15"].values():
                            cell.pop("end_roll", None)
                            cell.pop("end_one", None)
                    want["delta_g"] = {r: {"seeds": v} for r, v in want["delta_g"].items()}  # law_synth lists the two seeds directly
                compare_tree(want, doc[sec], sec, errs, max(float(exp.get("tolerance", tolerance)), 1e-12))
        for sec, got in (("rungs", doc["rungs"]), ("training_place", doc["training_place"]), ("vl4", doc["inputs"]["vl4"]), ("complete_law", doc["inputs"]["complete_law"])):
            if exp.get(sec) is not None:
                compare_tree(exp[sec], got, sec, errs, 1e-12)
        check(f"{label}: the values equal the exact answers of law_synth", not errs, "; ".join(errs[:3]) + (f" (+{len(errs) - 3} more)" if len(errs) > 3 else ""))
        return errs
    allk = lambda doc, cond, key: [doc["classes"][cond][r][key]["class"] for r in doc["classes"][cond]]
    # ---- items 1 and 2: every prediction equals Enc->Dec (u 0, kept), every prediction is the end size (u 1, clamped)
    root, exp = build("zero", "zero")
    rc, doc = _run_root(root)
    compare("1 zero", doc, exp)
    check_h_wiring(check, "1 zero", doc)
    check_schema(check, "1 zero", doc)
    rows = [doc["rows"]["all9"]["ln1"][r]["arm"] for r in doc["rungs"]["final"]]
    check("1 zero: g_roll and u_roll are 0 at every rung (arm value), g 0 in every draw", all(abs(a["g_roll"]["value"]) < 1e-12 and abs(a["u_roll"]["value"]) < 1e-12 and abs(a["u_roll"]["lo"]) < 1e-12 and abs(a["u_roll"]["hi"]) < 1e-12 for a in rows))
    check("1 zero: every class of the all9 ladder (rollout and one step, ln1, ln3, ln1s4) is kept", all(c == "kept" for cond in doc["classes"] for key in ("roll", "one") if key in next(iter(doc["classes"][cond].values())) for c in allk(doc, cond, key)))
    check("1 zero: ends2 u_end is 0 and the class is kept in every size, rollout and one step", all(abs(doc["ends2"]["nine"][s]["seeds"]["1"]["u_end_roll"]["value"]) < 1e-12 and doc["ends2"]["nine"][s]["class_roll"]["class"] == "kept" and doc["ends2"]["nine"][s]["class_one"]["class"] == "kept" for s in S_IN))
    check("1 zero: the checks pass and the exit code is 0", rc == 0 and doc["checks_pass"] is True, str(_failed(doc)))
    check("1 zero: the ind only model is also at Enc->Dec (u 0), so no rung passes V-neg: no used side, H-law and H-E3 undetermined; H-E1 true (seven kept), H-E2 false", doc["hypotheses"]["h_law"]["used_sides"] == [] and doc["hypotheses"]["h_law"]["mark"] == "undetermined"
          and doc["ends2"]["h_e3"]["mark"] == "undetermined" and doc["ends2"]["h_e1"]["mark"] == "true" and doc["ends2"]["h_e2"]["mark"] == "false")
    root, exp = build("clamp", "clamp")
    rc, doc = _run_root(root)
    compare("2 clamp", doc, exp)
    check_h_wiring(check, "2 clamp", doc)
    check("2 clamp: u_roll is 1 at every rung, class clamped for ln1, ln3, ln1s4 (rollout and one step)", all(abs(doc["rows"]["all9"]["ln1"][r]["arm"]["u_roll"]["value"] - 1.0) < 1e-12 for r in doc["rungs"]["final"])
          and all(c == "clamped" for cond in doc["classes"] for key in ("roll", "one") if key in next(iter(doc["classes"][cond].values())) for c in allk(doc, cond, key)))
    check("2 clamp: ends2 u_end is 1 and the class is toward in every size (rollout and one step)", all(abs(doc["ends2"]["nine"][s]["seeds"]["1"]["u_end_roll"]["value"] - 1.0) < 1e-12 and doc["ends2"]["nine"][s]["class_roll"]["class"] == "toward" and doc["ends2"]["nine"][s]["class_one"]["class"] == "toward" for s in S_IN))
    check("2 clamp: H-law is false (clamped at the farthest rung), H-E1 is false (five toward)", doc["hypotheses"]["h_law"]["mark"] == "false" and doc["ends2"]["h_e1"]["mark"] == "false")
    # ---- item 3: the middle, and the thresholds 1e-9 beside 1/3 and 2/3
    half = LS.make_scenario("zero")
    half["roll"] = lambda *a, **k: 0.5
    half["one"] = lambda *a, **k: 0.5
    half["end_roll"] = lambda *a, **k: 0.5
    half["end_one"] = lambda *a, **k: 0.5
    root, exp = build("half", half)
    rc, doc = _run_root(root)
    check("3 u = 0.5 everywhere: class partial at every rung (ln1, ln3, ln1s4, rollout)", all(c == "partial" for cond in doc["classes"] for c in allk(doc, cond, "roll")))
    root, exp = build("thr", "thresholds")
    rc, doc = _run_root(root)
    compare("3 thresholds", doc, exp)
    check_h_wiring(check, "3 thresholds", doc)
    cl = {r: doc["classes"]["ln1"][r]["roll"]["class"] for r in doc["classes"]["ln1"]}
    check("3 thresholds: u 1/3 - 1e-9 kept (a020), 1/3 + 1e-9 partial (a015), 2/3 - 1e-9 partial (a010), 2/3 + 1e-9 clamped (a300), one label 1/3 - 1e-9 and nine 1/3 + 1e-9 undetermined (a350)",
          cl["a020"] == "kept" and cl["a015"] == "partial" and cl["a010"] == "partial" and cl["a300"] == "clamped" and cl["a350"] == "undetermined", str(cl))
    check("3 thresholds: one label 2/3 + 1e-9 and nine 2/3 - 1e-9 is undetermined (a500)", cl["a500"] == "undetermined")
    check("3 thresholds: E1 0.8 - 1e-9 (a020) and 0.8 + 1e-9 (a015) are on the two sides of 0.80, 1 + 1e-9 (a010) and 1 - 1e-9 (a300) of 1.0",
          doc["hypotheses"]["h_motion"]["per_rung"]["a020"]["both_le_e1_true"] is True and doc["hypotheses"]["h_motion"]["per_rung"]["a015"]["both_le_e1_true"] is False
          and doc["hypotheses"]["h_motion"]["per_rung"]["a010"]["both_ge_e1_false"] is True and doc["hypotheses"]["h_motion"]["per_rung"]["a300"]["both_ge_e1_false"] is False)
    en = {s: doc["ends2"]["nine"][s]["class_roll"]["class"] for s in S_IN}
    check("3 thresholds (ends2): a040 u_end 1/3 - 1e-9 kept, a060 1/3 + 1e-9 toward, ind -1/3 - 1e-9 away, a125 -1/3 + 1e-9 kept, a160 one label below undetermined", en["a040"] == "kept" and en["a060"] == "toward" and en["ind"] == "away" and en["a125"] == "kept" and en["a160"] == "undetermined", str(en))
    vp = {r: doc["vneg"][r]["pass"] for r in doc["vneg"]}
    check("6 V-neg (thresholds): ind only 1/3 + 1e-9 passes (a015, a010, a350, a500), 1/3 - 1e-9 does not (a020, a300)", vp == {"a020": False, "a015": True, "a010": True, "a300": False, "a350": True, "a500": True}, str(vp))
    check("6 V-neg: the rungs that did not pass are not in used_rungs and their u_ind is in vneg", doc["hypotheses"]["sides"]["small"]["used_rungs"] == ["a015", "a010"] and doc["hypotheses"]["sides"]["large"]["used_rungs"] == ["a350", "a500"]
          and all(doc["vneg"][r]["u_ind"]["value"] is not None for r in doc["vneg"]))
    root, exp = build("gaps", "gaps")
    rc, doc = _run_root(root)
    compare("7 gaps", doc, exp)
    check_h_wiring(check, "7 gaps", doc)
    hr, e3 = doc["hypotheses"]["h_range"]["per_side"], doc["ends2"]["h_e3"]["per_side"]
    check("7 gaps (part level): g(a010) - g(a020) = 0.10 + 1e-9 and g(a500) - g(a300) = 0.10 - 1e-9: both_diff_ge_gap true on the small side and false on the large side", hr["small"]["both_diff_ge_gap"] is True and hr["large"]["both_diff_ge_gap"] is False
          and hr["small"]["far"] == "a010" and hr["large"]["far"] == "a500", json.dumps(hr)[:300])
    check("7 gaps (part level): |dg| = 0.10 + 1e-9 at a010 is not <= 0.10, |dg| = 0.20 + 1e-9 at a500 is >= 0.20 in both seeds: false condition of H-E3, mark false", e3["small"]["both_abs_le_true"] is False and e3["large"]["both_abs_ge_false"] is True and doc["ends2"]["h_e3"]["false_condition"] is True
          and doc["ends2"]["h_e3"]["mark"] == "false" and doc["ends2"]["h_e3"]["variant_all_final_rungs"]["mark"] == "false", json.dumps(e3)[:300])
    root, exp = build("a080draws", "a080_draws")
    rc, doc = _run_root(root)
    compare("10 a080_draws (the bands of u_end too)", doc, exp)
    a080 = doc["ends2"]["nine"]["a080"]
    check("10 a080 per draw: u_end >= 0 in every draw (band lo >= 0), the band of every label has a width (the draws pick different ends), the point value picks a026 (episode 0 dominates)",
          all(a080["labels"][l]["u_end_roll"]["lo"] >= 0.0 and a080["labels"][l]["u_end_roll"]["hi"] > a080["labels"][l]["u_end_roll"]["lo"] and a080["labels"][l]["end_roll"] == "a026" for l in a080["labels"]), json.dumps(a080["labels"]["ends2_s1_e26"]["u_end_roll"]))
    # ---- item 6 (v-neg scenario), item 5 (rung choices) and the mixed scenario (items 10 and 12)
    root, exp = build("vneg", "v-neg")
    rc, doc = _run_root(root)
    compare("6 v-neg", doc, exp)
    check_h_wiring(check, "6 v-neg", doc)
    sd = doc["hypotheses"]["sides"]
    check("6 v-neg: a020, a010, a350 are used; a015, a300, a500 are dropped from H-law and H-range (and listed in vneg)", sd["small"]["used_rungs"] == ["a020", "a010"] and sd["large"]["used_rungs"] == ["a350"]
          and doc["vneg"]["a015"]["pass"] is False and doc["vneg"]["a300"]["pass"] is False and doc["vneg"]["a500"]["pass"] is False and sd["small"]["farthest"] == "a010" and sd["large"]["farthest"] == "a350" and sd["large"]["range_side"] is False)
    root, exp = build("mixed", "mixed")
    rc, doc = _run_root(root)
    compare("10 mixed", doc, exp)
    check_h_wiring(check, "10 mixed", doc)
    check_schema(check, "10 mixed", doc)
    a080 = doc["ends2"]["nine"]["a080"]
    ends = {lab: a080["labels"][lab]["end_roll"] for lab in a080["labels"]}
    check("10 ends2 a080: L = -0.2 (even epoch) picks a026, L = +0.2 (odd epoch) picks a248, in every draw u_end >= 0 (band lo >= 0)",
          all(ends[l] == ("a026" if int(l.rsplit("_e", 1)[1]) % 2 == 0 else "a248") for l in ends if not l.endswith("_e15")) and all(a080["labels"][l]["u_end_roll"]["lo"] >= 0.0 for l in a080["labels"]) and a080["e"] is None and a080["d_end"] is None, str(ends))
    check("10 ends2 other sizes: the end is the end of the name area (a040, a060 -> a026; ind, a125, a160, a200 -> a248)", [doc["ends2"]["nine"][s]["e"] for s in S_IN] == ["a026", "a026", None, "a248", "a248", "a248", "a248"])
    bn = doc["rows"]["all9"]["bn1"]
    check("10 in-range baseline: ind takes the nearer end by R (a248), a026 and a248 have d = 0 and a null u band, no class is made for the baseline",
          bn["ind"]["edge"] == "a248" and bn["ind"]["side"] == "large" and bn["ind"]["sgn"] == -1 and bn["a026"]["d"] == 0.0 and bn["a026"]["arm"]["u_roll"] == null_band() and bn["a248"]["d"] == 0.0 and "bn1" not in doc["classes"])
    check("10 mixed: the checks pass (rc 0), the plan equals the parts, Stage 0 equals rungs.json", rc == 0 and doc["rungs"]["stage0_selection_equals_rungs_json"] is True and doc["checks"]["rungs_equal_plan_and_part_sizes"]["pass"] is True, str(_failed(doc)))
    doc_mixed, gpu_mixed = doc, exp["gpu"]
    vrows = [r for c in ("ln3", "bn3") for r in doc["rows"]["all9"][c].values()]
    check("C16 with the same Real for n1 and n3 (real = const) the variant is the row: variant d = d and every u band of the variant (labels, seeds, arm) equals the u band of the row. classes_variant_d_n1 equals classes.ln3",
          len(vrows) >= 6 and all(r["variant_d_n1"]["d"] == r["d"] and r["variant_d_n1"]["arm"] == {k: r["arm"][k] for k in ("u_roll", "u_one")} and all(r["variant_d_n1"]["labels"][l] == {k: r["labels"][l][k] for k in ("u_roll", "u_one")} for l in r["labels"])
                                  and all(r["variant_d_n1"]["seeds"][s_] == {k: r["seeds"][s_][k] for k in ("u_roll", "u_one")} for s_ in r["seeds"]) for r in vrows)
          and doc["classes_variant_d_n1"]["ln3"] == doc["classes"]["ln3"] and doc["hypotheses"]["h_law"]["variant_d_n1"]["mark"] == doc["hypotheses"]["h_law"]["mark"])
    check("10.2 delta_g: eval_gpu lists the GPU name of the part of each seed, in seed order, for all9 and for ends2", all(v["eval_gpu"] == {"all9": [gpu_mixed["all9"]] * 2, "ends2": [gpu_mixed["ends2"]] * 2} for v in doc["ends2"]["delta_g"].values())
          and list(doc["ends2"]["delta_g"]) == doc["rungs"]["final"], json.dumps(doc["ends2"]["delta_g"]["a020"]["eval_gpu"]))
    check("11.1 rungs.plan.source is the name of the source without a path (s1.json here) and n3_dropped_by_s1 is false for every candidate that S1 did not turn off", doc["rungs"]["plan"]["source"] == "s1.json"
          and all(c["n3_dropped_by_s1"] is False for c in doc["rungs"]["candidates"].values()))
    # ---- item 9: conditions
    root, exp = build("cond", "conditions")
    rc, doc = _run_root(root)
    compare("9 conditions", doc, exp)
    check_h_wiring(check, "9 conditions", doc)
    check_schema(check, "9 conditions", doc)
    c3 = doc["conditions"]["n3_minus_n1"]
    s4 = doc["conditions"]["start4_minus_start0"]
    d0 = doc["conditions"]["delta0"]
    check("9 n3 minus n1 = 0.05 in every size with n3 (rungs and baseline), both seeds and the arm", all(abs(c3[s]["arm"]["value"] - 0.05) < 1e-12 and all(abs(c3[s]["seeds"][k]["value"] - 0.05) < 1e-12 for k in ("1", "2")) for s in c3))
    check("9 start 4 minus start 0 = 0.07 in the three variants (first8, same_steps, full), every size", all(abs(s4[s][v]["arm"]["value"] - 0.07) < 1e-12 for s in s4 for v in ("first8", "same_steps", "full")))
    check("9 delta0 = 0.2 and the mark follows the strict rule: |delta0| 0.2 > 0.10 * 0.05", all(abs(d0[s]["delta0"]["value"] - 0.2) < 1e-12 and d0[s]["flag_mean_abs"] is True and d0[s]["flag_abs_mean"] is True and d0[s]["n_valid_pairs"] == 100 for s in d0))
    root, exp = build("pairs", "pairs")
    rc, doc = _run_root(root)
    compare("9 pairs", doc, exp)
    c3 = doc["conditions"]["n3_minus_n1"]
    check("9 pairs: n3 minus n1 is 0.05 in every draw (value = lo = hi) although the label bands are wide", all(c3[s]["arm"]["lo"] == c3[s]["arm"]["hi"] or abs(c3[s]["arm"]["hi"] - c3[s]["arm"]["lo"]) < 1e-12 for s in c3) and all(abs(c3[s]["arm"]["value"] - 0.05) < 1e-9 for s in c3)
          and doc["rows"]["all9"]["ln1"]["a020"]["arm"]["g_roll"]["hi"] - doc["rows"]["all9"]["ln1"]["a020"]["arm"]["g_roll"]["lo"] > 1e-3)
    # ---- item 5: rung choices (one side with one rung, no rung on a side, no n3 at the far rung, S1 dropped a rung, S1 mismatch)
    root, exp = build("onerung", "one_rung_side")
    rc, doc = _run_root(root)
    compare("5 one_rung_side", doc, exp)
    root, exp = build("onerung3", "one_rung_side", rungs=["a020", "a015", "a010", "a300"], n3=["a020"])
    rc, doc = _run_root(root)
    compare("5 one rung (a300, passes V-neg) on the large side", doc, exp)
    check_h_wiring(check, "5 one rung", doc)
    check("5 one rung on the large side: it is used for H-law and not for H-range", doc["hypotheses"]["sides"]["large"]["used_rungs"] == ["a300"] and doc["hypotheses"]["sides"]["large"]["range_side"] is False and "large" not in doc["hypotheses"]["h_range"]["range_sides"]
          and "large" in doc["hypotheses"]["h_law"]["used_sides"] and "small" in doc["hypotheses"]["h_range"]["range_sides"], str(doc["hypotheses"]["h_range"]["range_sides"]))
    root, exp = build("noside", "no_side")
    rc, doc = _run_root(root)
    compare("5 no_side", doc, exp)
    check_h_wiring(check, "5 no_side", doc)
    check("5 no large rung: H-law is judged on the small side only", doc["rungs"]["large"] == [] and doc["hypotheses"]["h_law"]["used_sides"] == ["small"] and doc["ends2"]["h_e3"]["used_sides"] == ["small"], str(doc["hypotheses"]["h_law"]["used_sides"]))
    root, exp = build("non3", "no_n3")
    rc, doc = _run_root(root)
    compare("5 no_n3", doc, exp)
    check_h_wiring(check, "5 no_n3", doc)
    check("5 no n3 at a010: rungs.n3 has a020 and a300 only, h_law has_n3 is False for a010", doc["rungs"]["n3"] == ["a020", "a300"] and doc["hypotheses"]["h_law"]["per_side"]["small"]["has_n3"] is (doc["hypotheses"]["h_law"]["per_side"]["small"]["farthest"] in ("a020", "a300")))
    root, exp = build("s1drop", "s1_drop")
    rc, doc = _run_root(root)
    compare("5 s1_drop", doc, exp)
    check_h_wiring(check, "5 s1_drop", doc)
    c = doc["rungs"]["candidates"]
    check("5 S1 dropped a015: the rungs are those of the parts, the candidate cell says dropped_by_s1 with a reason, the plan equals the parts", "a015" not in doc["rungs"]["final"] and c["a015"]["dropped_by_s1"] is True and len(c["a015"]["s1_reason"]) >= 1
          and c["a015"]["in_final"] is False and doc["checks"]["rungs_equal_plan_and_part_sizes"]["pass"] is True, str(c["a015"]))
    root, exp = build("s1mis", "s1_mismatch")
    rc, doc = _run_root(root)
    compare("5 s1_mismatch", doc, exp)
    check("5 S1 turned off the n3 of a020 but the parts have it: the rungs come from the parts, rungs_equal_plan_and_part_sizes is false and only that check fails", "a020" in doc["rungs"]["n3"] and doc["checks"]["rungs_equal_plan_and_part_sizes"]["pass"] is False
          and doc["rungs"]["candidates"]["a020"]["n3_in_final"] is True and doc["rungs"]["candidates"]["a020"]["n3_dropped_by_s1"] is True and _failed(doc) == ["rungs_equal_plan_and_part_sizes"], str(_failed(doc)))
    root, exp = build("ends2", "ends2")
    rc, doc = _run_root(root)
    compare("8 ends2", doc, exp)
    check_h_wiring(check, "8 ends2", doc)
    e3 = doc["ends2"]["h_e3"]
    sd_ = doc["hypotheses"]["sides"]
    dgx = exp["ends2"]["delta_g"]
    used_sides = [x for x in ("small", "large") if sd_[x]["used"]]
    var = e3["variant_all_final_rungs"]
    far_final = {"small": "a010", "large": "a500"}
    ok_main = e3["used_sides"] == used_sides and all(e3["per_side"][x]["farthest"] == sd_[x]["farthest"] and abs(e3["per_side"][x]["dg"]["1"] - dgx[sd_[x]["farthest"]]["1"]) < 1e-9 and abs(e3["per_side"][x]["dg"]["2"] - dgx[sd_[x]["farthest"]]["2"]) < 1e-9 for x in used_sides)
    ok_var = var["used_sides"] == ["small", "large"] and all(var["per_side"][x]["farthest"] == far_final[x] and abs(var["per_side"][x]["dg"]["1"] - dgx[far_final[x]]["1"]) < 1e-9 for x in ("small", "large"))
    check("8 ends2 scenario: H-E3 (C7) is on the V-neg sides and their farthest used rung (a015 small, a500 large: a010 did not pass V-neg), and the variant on every final rung (a010, a500); the dg are those of the exact answers", ok_main and ok_var
          and e3["per_side"]["small"]["farthest"] == "a015" and var["per_side"]["small"]["farthest"] == "a010", json.dumps(e3)[:400])
    marks = lambda h: (all(p["both_abs_le_true"] for p in h["per_side"].values()) and len(h["per_side"]) >= 1, any(p["both_abs_ge_false"] for p in h["per_side"].values()))
    check("8 ends2 scenario: the true and false conditions of H-E3 (main and variant) follow |dg| <= 0.10 and |dg| >= 0.20 of the numbers", marks(e3) == (e3["true_condition"], e3["false_condition"]) and marks(var) == (var["true_condition"], var["false_condition"])
          and var["per_side"]["small"]["both_abs_ge_false"] is True and var["false_condition"] is True and var["mark"] == "false", json.dumps(var)[:300])
    # ---- item 11: no verdict sentences in the json, and in the tables when law_report can be imported
    text = json.dumps(doc)
    check("11 no verdict sentence in the json", not any(p in text.lower() for p in VERDICT_PHRASES) and all(doc["hypotheses"][k]["mark"] in ("true", "false", "undetermined") for k in ("h_law", "h_range", "h_motion")))
    tp = os.path.join(root, "out", "tables_law.md")
    run_info = json.load(open(os.path.join(root, "values", "law_run.json")))
    if run_info["report"] == "available":
        check("11 law_report.make_tables wrote tables_law.md for the last scenario", isinstance(run_info["tables"], dict) and os.path.exists(tp), str(run_info["tables"]))
        t = open(tp).read() if os.path.exists(tp) else ""
        check("11 no verdict sentence in the tables", t != "" and not any(p in t.lower() for p in VERDICT_PHRASES))
    else:
        print("skip 11 tables: law_report.py is not available")
    # ---- item 12: determinism, and a run with other folders
    root, exp = built["mixed"]
    first = open(f"{root}/values/law.json", "rb").read()
    t_first = open(f"{root}/out/tables_law.md", "rb").read() if os.path.exists(f"{root}/out/tables_law.md") else None
    rc2, doc2 = _run_root(root)
    second = open(f"{root}/values/law.json", "rb").read()
    spec_moved = json.loads(first).get("spec_sha256") != doc2.get("spec_sha256")  # ANALYSIS_SPEC.md is an input: an edit between the two runs changes spec_sha256 and nothing else
    if spec_moved:
        print("skip 12 byte comparison: ANALYSIS_SPEC.md changed during the selftest")
    else:
        check("12 two runs on the same input: law.json is the same byte for byte", second == first, first_difference(json.loads(first), json.loads(second)) or "")
    if t_first is not None:
        check("12 two runs on the same input: tables_law.md is the same byte for byte", open(f"{root}/out/tables_law.md", "rb").read() == t_first)
    else:
        print("skip 12 tables: law_report.py is not available")
    alt = os.path.join(tmp, "mixed_alt")
    os.makedirs(f"{alt}/values")
    for fn in ("stage0.json", "rungs.json", "s1.json"):
        shutil.copy(f"{root}/values/{fn}", f"{alt}/values/{fn}")
    rc3, doc3 = run(f"{root}/eval", f"{alt}/values", f"{alt}/out", f"{root}/longer.json", f"{root}/vl4", f"{root}/train", complete_json=f"{root}/eval/check/complete_law.json", figures=False)
    if doc3.get("spec_sha256") != doc2.get("spec_sha256"):
        print("skip 12 other folders: ANALYSIS_SPEC.md changed during the selftest")
    else:
        check("12 a run with another values_dir and out_dir: the same document after the entries that hold a path are removed (the jq deletions of 14.3)", _strip_paths(doc3) == _strip_paths(doc2),
              first_difference(json.loads(_strip_paths(doc3)), json.loads(_strip_paths(doc2))) or "")
    # ---- exit codes and writing rules
    rc_dir = main(["--eval_dir", f"{tmp}/does_not_exist", "--values_dir", f"{tmp}/v_none", "--out_dir", f"{tmp}/o_none", "--longer_json", f"{tmp}/x.json", "--vl4_dir", f"{tmp}/x", "--train_dir", f"{tmp}/x"])
    os.makedirs(f"{tmp}/empty_eval", exist_ok=True)
    rc_none = main(["--eval_dir", f"{tmp}/empty_eval", "--values_dir", f"{tmp}/v_none", "--out_dir", f"{tmp}/o_none", "--longer_json", f"{tmp}/x.json", "--vl4_dir", f"{tmp}/x", "--train_dir", f"{tmp}/x"])
    check("0 no eval_dir and an eval_dir without a part give exit code 2 and write nothing", rc_dir == 2 and rc_none == 2 and not os.path.exists(f"{tmp}/v_none") and not os.path.exists(f"{tmp}/o_none"))
    # ---- negative controls on copies of the mixed root: one change, exactly the intended checks fail
    root, exp = built["mixed"]
    ctl = {}

    def control(name, fn, expect, **kw):
        dst = os.path.join(tmp, "ctl_" + name)
        _link_copy(root, dst)
        fn(dst)
        rc_, doc_ = _run_root(dst, **kw)
        got = _failed(doc_)
        check(f"neg {name}: exactly {expect} fail" + (" (exit code 1)" if expect else ""), got == sorted(expect) and (rc_ == (1 if expect else 0)), f"failed: {got}, rc {rc_}")
        ctl[name] = doc_
    control("px_real_one_number", lambda r: _edit_part(r, "all9_s2_ln1", lambda d: d["a020/px/real"].__setitem__((0, 3), d["a020/px/real"][0, 3] + 1.0)), ["px_real_equal_across_parts"])
    control("pair_names", lambda r: [_edit_part(r, n, lambda d: d["a020/names"].__setitem__(5, "episode_99999.mp4")) for n in ("all9_s1_ln3", "all9_s2_ln3")], ["pairs_index_equal"])
    control("part_missing", lambda r: os.remove(f"{r}/eval/part_all9_s2_ln3.npz"), ["class_inputs_finite", "parts_present"])
    control("nan_in_roll", lambda r: _edit_part(r, "all9_s1_ln1", lambda d: d["a020/px/all9_s1_e26"].__setitem__((2, 4), np.nan)), ["class_inputs_finite", "px_finite_used_steps"])
    control("label_dropped_from_meta", lambda r: _edit_part(r, "ind_s0_ln1", lambda d: _edit_meta(d, lambda m: m["models"].pop("ind_s0_e10"))), ["labels_complete"])
    control("kf_is_12", lambda r: _edit_part(r, "mid4L_s0_ln1", lambda d: d["a020/kf"].__setitem__(7, 12)), ["steps_13"])
    control("complete_json_not_complete", lambda r: atomic_write(f"{r}/eval/check/complete_law.json", json.dumps({"complete": False, "parts_expected": 23, "parts_pass": 22, "parts_failed": ["all9_s1_ln1"]})), ["complete_law_complete"])
    control("rungs_json_changed", lambda r: _rewrite_json(f"{r}/values/rungs.json", lambda d: d["small"].__setitem__("n3_usable", {k: not v for k, v in d["small"]["n3_usable"].items()})), ["stage0_selection_equals_rungs_json"])
    control("plan_n3_differs", lambda r: None, ["rungs_equal_plan_and_part_sizes"], rungs=",".join(doc["rungs"]["final"]), n3_rungs=",".join(sorted(set(doc["rungs"]["n3"]) | {doc["rungs"]["final"][1]}, key=doc["rungs"]["final"].index)))
    control("both_ends2_nine_parts_missing", lambda r: [os.remove(f"{r}/eval/part_ends2_s{k}_nine.npz") for k in (1, 2)], ["class_inputs_finite", "parts_present", "reference_lookups_complete"])
    check("11.1 rungs.plan.source is the name LAW_RUNGS when the list is given with --rungs (no path, no text)", ctl["plan_n3_differs"]["rungs"]["plan"]["source"] == "LAW_RUNGS")
    control("s1_json_removed", lambda r: os.remove(f"{r}/values/s1.json"), [])
    check("11.1 rungs.plan.source is rungs.json when there is no s1.json and no list. The plan is the Stage 0 choice and equals the parts", ctl["s1_json_removed"]["rungs"]["plan"]["source"] == "rungs.json" and ctl["s1_json_removed"]["rungs"]["plan"]["rungs"] == doc_mixed["rungs"]["final"]
          and all(c["dropped_by_s1"] is None and c["n3_dropped_by_s1"] is None for c in ctl["s1_json_removed"]["rungs"]["candidates"].values()))
    control("ends2_ladder_part_missing", lambda r: os.remove(f"{r}/eval/part_ends2_s2_ln1.npz"), ["parts_present"])
    check("10.2 delta_g: the eval_gpu of a missing part is null (the seed order stays)", all(v["eval_gpu"] == {"all9": [gpu_mixed["all9"]] * 2, "ends2": [gpu_mixed["ends2"], None]} for v in ctl["ends2_ladder_part_missing"]["ends2"]["delta_g"].values())
          and all(v["seeds"]["2"] == null_band() for v in ctl["ends2_ladder_part_missing"]["ends2"]["delta_g"].values()))
    control("mid4L_arm_missing", lambda r: [os.remove(f"{r}/eval/part_mid4L_s{k}_ln1.npz") for k in range(4)], ["parts_present"])
    mm = ctl["mid4L_arm_missing"]["rows"]["mid4L"]["ln1"]
    check("2.4 an arm whose parts are all missing keeps its keys: rows.mid4L.ln1 has every rung, the cells are null bands (labels, seeds, arm), the d of the row stays",
          list(mm) == doc_mixed["rungs"]["final"] and all(r["arm"]["u_roll"] == null_band() and r["arm"]["P_roll"] == null_band() and r["d"] is not None and all(c["u_roll"] == null_band() for c in r["labels"].values()) and list(r["labels"]) == list(doc_mixed["rows"]["mid4L"]["ln1"][k]["labels"])
              for k, r in mm.items()) and ctl["mid4L_arm_missing"]["rows"]["all9"] == doc_mixed["rows"]["all9"])
    control("meta_sizes_reversed_in_the_first_ln1_part", lambda r: _edit_part(r, "all9_s1_ln1", lambda d: _edit_meta(d, lambda m: m["sizes"].reverse())), ["rungs_equal_plan_and_part_sizes"])
    check("1.2 the rung list is the meta sizes of the first ln1 part, in the order of the meta (not the order of the array keys): reversed in the meta gives rungs.final reversed, and the other ln1 parts differ from it",
          ctl["meta_sizes_reversed_in_the_first_ln1_part"]["rungs"]["final"] == doc_mixed["rungs"]["final"][::-1] and "differ from the rungs" in ctl["meta_sizes_reversed_in_the_first_ln1_part"]["checks"]["rungs_equal_plan_and_part_sizes"]["detail"])
    control("meta_sizes_one_missing", lambda r: _edit_part(r, "all9_s2_ln1", lambda d: _edit_meta(d, lambda m: m["sizes"].remove("a015"))), ["class_inputs_finite", "parts_present", "rungs_equal_plan_and_part_sizes"])
    check("1.2 the meta sizes of a part differ from the size keys of its arrays: parts_present is false and says so (detail). rungs.final is that of the first part", ctl["meta_sizes_one_missing"]["rungs"]["final"] == doc_mixed["rungs"]["final"]
          and "sizes of the meta and of the arrays differ" in ctl["meta_sizes_one_missing"]["checks"]["parts_present"]["detail"] and "all9_s2_ln1" in ctl["meta_sizes_one_missing"]["checks"]["parts_present"]["detail"])
    control("meta_without_sizes", lambda r: _edit_part(r, "mid4L_s0_ln1", lambda d: _edit_meta(d, lambda m: m.pop("sizes"))), ["parts_present"])
    check("1.2 a meta without sizes: parts_present is false (detail), the order of the array keys is used for that part, every value is unchanged", "no usable list of sizes" in ctl["meta_without_sizes"]["checks"]["parts_present"]["detail"]
          and ctl["meta_without_sizes"]["rows"] == doc_mixed["rows"] and ctl["meta_without_sizes"]["rungs"]["final"] == doc_mixed["rungs"]["final"])
    check("neg a missing part gives null cells (keys present) and the exit code 1", ctl["part_missing"]["classes"]["ln3"]["a020"]["roll"]["values"][5] is None and ctl["part_missing"]["rows"]["all9"]["ln3"]["a020"]["seeds"]["2"]["u_roll"] == null_band()
          and ctl["part_missing"]["hypotheses"]["h_law"]["mark"] in ("true", "false", "undetermined"))
    # a decision that cannot be reached with data: the two checks that are true by construction are broken by a patched function
    saved_h, saved_w = globals()["h_law"], globals()["weights"]

    def both(used):
        out = saved_h(used)
        out["true_condition"], out["false_condition"] = True, True
        return out
    globals()["h_law"] = both
    try:
        _, doc_h = _run_root(root)
    finally:
        globals()["h_law"] = saved_h
    check("neg h_marks_consistent: an H with both conditions true fails exactly that check", _failed(doc_h) == ["h_marks_consistent"], str(_failed(doc_h)))

    def bad_weights(n, size):
        W = saved_w(n, size).copy()
        W[0, 0] = 2.0
        return W
    globals()["weights"] = bad_weights
    try:
        _, doc_w = _run_root(root)
    finally:
        globals()["weights"] = saved_w
    check("neg weights_row0_ones: a weight matrix with a row 0 that is not ones fails exactly that check", _failed(doc_w) == ["weights_row0_ones"], str(_failed(doc_w)))
    # n = 99 everywhere: only episodes_100_each_size fails
    root99, exp99 = build("n99", "zero", n=99)
    rc, doc99 = _run_root(root99)
    check("neg episodes_100_each_size: 99 episodes in every part fail exactly that check", _failed(doc99) == ["episodes_100_each_size"] and rc == 1, str(_failed(doc99)))


VARIANT_RUNGS = ["a020", "a015", "a010", "a300", "a350", "a500"]


def _variant_distances(LS, tmp, rungs):
    """{(cond, size): (d1, d3)} of the ln3 and bn3 sizes: the d of the n1 row and the d of the n3 row of a law_synth build with real = kinds (there the Real of the kind n3 differs from the Real of the kind n1).
    They are read from the exact answers of the build (expected), not from the analysis."""
    import shutil
    pre = os.path.join(tmp, "var_pre")
    e0 = LS.build(pre, "zero", rungs=rungs, n3=rungs, real="kinds", full_keys=False, arms=("all9",))
    shutil.rmtree(pre, ignore_errors=True)
    D = {}
    for cond, base, sizes in (("ln3", "ln1", rungs), ("bn3", "bn1", BASELINE)):
        for s in sizes:
            D[(cond, s)] = (float(e0["rows"]["all9"][base][s]["d"]), float(e0["rows"]["all9"][cond][s]["d"]))
    return D


def _variant_targets(D, no_flip=()):
    """the u that the fake n3 rows are made with (spec 14.2: g = t d3, so the u of the row is t). Roll: g = (d1 + d3) / 6, so that 1/3 lies between the u with d3 and the u with d1.
    One step: g = (d1 + d3) / 3, so that 2/3 lies between them. A (cond, size) in no_flip gets the roll target 0.10 (kept with both distances). -> {(cond, size): (t_roll, t_one)}"""
    return {k: (0.10 if k in no_flip else (d1 + d3) / (6.0 * d3), (d1 + d3) / (3.0 * d3)) for k, (d1, d3) in D.items() if d1 > 0.0 and d3 > 0.0}


def _variant_build(LS, tmp, name, rungs, T, spread=0.0):
    """a law_synth root with real = kinds and the n3 rows of all9 at the targets T (the other conditions at u 0, ind only at u 0.6 so that every rung passes V-neg)"""
    sc = LS.make_scenario("zero")
    sc["roll"] = lambda arm, cond, size, sd, ep: 0.6 if arm == "ind" else (T[(cond, size)][0] if arm == "all9" and (cond, size) in T else 0.0)
    sc["one"] = lambda arm, cond, size, sd, ep: T[(cond, size)][1] if arm == "all9" and (cond, size) in T else 0.0
    root = os.path.join(tmp, name)
    LS.build(root, sc, rungs=rungs, n3=rungs, real="kinds", full_keys=False, spread=spread)
    return root


def _variant_errors(doc, T, D, tol=1e-12):
    """the differences between the variant cells of a document and the closed forms of the fake data (spread 0): the d of the variant is the d of the n1 row (d1) and u_roll, u_one = t d3 / d1 in every label, seed and the arm (value, lo, hi). A list of texts."""
    errs = []
    for (cond, s), (t_roll, t_one) in T.items():
        d1, d3 = D[(cond, s)]
        row = doc["rows"]["all9"][cond][s]
        v = row.get("variant_d_n1")
        if v is None:
            errs.append(f"{cond}.{s}: no variant_d_n1")
            continue
        n1d = doc["rows"]["all9"]["ln1" if cond == "ln3" else "bn1"][s]["d"]
        if v["d"] != n1d or abs(v["d"] - d1) > tol:
            errs.append(f"{cond}.{s}: the variant d {v['d']} is not the d of the n1 row {n1d} (expected {d1})")
        cells = [(f"label {l}", c) for l, c in v["labels"].items()] + [(f"seed {sd}", c) for sd, c in v["seeds"].items()] + [("arm", v["arm"])]
        for where, c in cells:
            for key, t in (("u_roll", t_roll), ("u_one", t_one)):
                for f in ("value", "lo", "hi"):
                    x = c[key][f]
                    if x is None or abs(x - t * d3 / d1) > tol:
                        errs.append(f"{cond}.{s} {where} {key}.{f}: {x} instead of {t * d3 / d1}")
    return errs


def _variant_scaling_errors(doc, D, tol=1e-9):
    """with a spread the closed forms are not exact. Then the variant band is the band of the row times d3 / d1 (value, lo and hi), and nan_draws are equal: the g draws are the same and only d changes. A list of texts."""
    errs = []
    for (cond, s), (d1, d3) in D.items():
        if not (d1 > 0.0 and d3 > 0.0):
            continue
        row = doc["rows"]["all9"][cond][s]
        v = row["variant_d_n1"]
        pairs = [(row["labels"][l], v["labels"][l]) for l in v["labels"]] + [(row["seeds"][sd], v["seeds"][sd]) for sd in v["seeds"]] + [(row["arm"], v["arm"])]
        for p, q in pairs:
            for key in ("u_roll", "u_one"):
                for f in ("value", "lo", "hi"):
                    want = p[key][f] * d3 / d1
                    if q[key][f] is None or abs(q[key][f] - want) > tol * max(1.0, abs(want)):
                        errs.append(f"{cond}.{s} {key}.{f}: {q[key][f]} instead of {want}")
                if p[key]["nan_draws"] != q[key]["nan_draws"]:
                    errs.append(f"{cond}.{s} {key}.nan_draws: {q[key]['nan_draws']} and {p[key]['nan_draws']}")
    return errs


def _selftest_variant(check, tmp):
    """C16 (spec 6, 9, 11.2-11.4): the variant_d_n1 of the ln3 and bn3 rows, classes_variant_d_n1 and h_law.variant_d_n1. The fake parts are made with law_synth real = kinds: the Real of the kind n3 differs
    from the Real of the kind n1, so that the u with the n3 distance and the u with the n1 distance differ, and so do their classes."""
    try:
        import law_synth as LS
    except Exception as e:
        check("law_synth.py can be imported (the variant items)", False, repr(e))
        return
    rungs = VARIANT_RUNGS
    D = _variant_distances(LS, tmp, rungs)
    pos = {k: v for k, v in D.items() if v[0] > 0.0 and v[1] > 0.0}
    below, above = sorted(k for k, (d1, d3) in pos.items() if d3 < d1), sorted(k for k, (d1, d3) in pos.items() if d3 > d1)
    check("C16 fixture (real = kinds): the n3 distance differs from the n1 distance by more than 1e-3 (relative) in every size with d > 0, in both directions", all(abs(d3 / d1 - 1.0) > 1e-3 for d1, d3 in pos.values()) and len(below) >= 1 and len(above) >= 1,
          f"below {below}, above {above}")
    check("C16 fixture: the end sizes of the baseline (a026, a248) have d = 0 in both kinds", D[("bn3", "a026")] == (0.0, 0.0) and D[("bn3", "a248")] == (0.0, 0.0), str({k: v for k, v in D.items() if k[0] == "bn3"}))
    cls_of = lambda u: "kept" if u <= THIRD else ("clamped" if u >= TWO_THIRDS else "partial")
    TA = _variant_targets(D, no_flip={("ln3", "a500")})  # A: the farthest small rung flips (u with d3 kept, with d1 partial), the farthest large rung does not (kept in both)
    TB = _variant_targets(D, no_flip={("ln3", "a010")})  # B: the opposite
    docs = {}
    for name, T in (("A", TA), ("B", TB)):
        root = _variant_build(LS, tmp, f"var_{name}", rungs, T)
        rc, doc = _run_root(root)
        docs[name] = (root, doc, T)
        check(f"C16 {name}: the checks pass and the exit code is 0 (the fake data are complete)", rc == 0 and doc["checks_pass"] is True, str(_failed(doc)))
        check_schema(check, f"C16 {name}", doc)
        check_h_wiring(check, f"C16 {name}", doc)
        rows = doc["rows"]["all9"]
        check(f"C16 {name} (primary): the d of an n3 row is that of the n3 Real and its u_roll and u_one (arm value) are the targets", all(abs(rows[c][s]["d"] - D[(c, s)][1]) < 1e-12 and abs(rows[c][s]["arm"]["u_roll"]["value"] - T[(c, s)][0]) < 1e-12
                                                                                                                                    and abs(rows[c][s]["arm"]["u_one"]["value"] - T[(c, s)][1]) < 1e-12 for (c, s) in T))
        errs = _variant_errors(doc, T, D)
        check(f"C16 {name}: variant_d_n1 has the d of the n1 row of the same size (ln1, baseline bn1) and u_roll, u_one = g / d(n1) in every label, seed and the arm (value, lo, hi)", not errs, "; ".join(errs[:3]) + (f" (+{len(errs) - 3} more)" if len(errs) > 3 else ""))
        check(f"C16 {name}: the d of the variant differs from the d of its row in every size with d > 0, and the u of the variant differs from the u of the row", all(rows[c][s]["variant_d_n1"]["d"] != rows[c][s]["d"]
              and abs(rows[c][s]["variant_d_n1"]["arm"]["u_roll"]["value"] - rows[c][s]["arm"]["u_roll"]["value"]) > 1e-5 for (c, s) in T))
        check(f"C16 {name}: the g draws are those of the row: u(row) x d(n3) equals u(variant) x d(n1) in every label (value, lo, hi)", all(abs(rows[c][s]["labels"][l][k][f] * D[(c, s)][1] - rows[c][s]["variant_d_n1"]["labels"][l][k][f] * D[(c, s)][0]) < 1e-12
                                                                                                                                              for (c, s) in T for l in rows[c][s]["labels"] for k in ("u_roll", "u_one") for f in ("value", "lo", "hi")))
        zero = [rows["bn3"][s]["variant_d_n1"] for s in ("a026", "a248")]
        check(f"C16 {name}: the end sizes of the baseline (d = 0) have the variant d 0.0 and null u bands (the keys stay)", all(v["d"] == 0.0 and v["arm"]["u_roll"] == null_band() and v["arm"]["u_one"] == null_band()
              and all(c["u_roll"] == null_band() for c in v["labels"].values()) and all(c["u_one"] == null_band() for c in v["seeds"].values()) for v in zero))
        want = {s: {"row": (cls_of(T[("ln3", s)][0]), cls_of(T[("ln3", s)][1])), "var": (cls_of(T[("ln3", s)][0] * D[("ln3", s)][1] / D[("ln3", s)][0]), cls_of(T[("ln3", s)][1] * D[("ln3", s)][1] / D[("ln3", s)][0]))} for s in rungs}
        got = {s: {"row": (doc["classes"]["ln3"][s]["roll"]["class"], doc["classes"]["ln3"][s]["one"]["class"]), "var": (doc["classes_variant_d_n1"]["ln3"][s]["roll"]["class"], doc["classes_variant_d_n1"]["ln3"][s]["one"]["class"])} for s in rungs}
        check(f"C16 {name}: classes.ln3 and classes_variant_d_n1.ln3 (roll, one) are the classes of the thresholds 1/3 and 2/3 on the u with d(n3) and on the u with d(n1)", got == want, f"{got} against {want}")
        flips = [s for s in rungs if want[s]["row"][0] != want[s]["var"][0]]
        check(f"C16 {name}: the variant class differs from the class of the row in the roll of {len(flips)} rungs and in the one step of every rung (a variant that is not the primary)", len(flips) == len(rungs) - 1 and all(want[s]["row"][1] != want[s]["var"][1] for s in rungs), str(flips))
        check(f"C16 {name}: the classes of the variant have the flags of the class rule (ten labels, two seed bands) and the n3 rungs in order", list(doc["classes_variant_d_n1"]["ln3"]) == doc["rungs"]["n3"]
              and all(len(c["labels"]) == 10 and set(c["seed_bands"]) == {"1", "2"} for r in doc["classes_variant_d_n1"]["ln3"].values() for c in r.values()))
    # H-law with the variant: A flips the farthest small rung (main true, variant undetermined), B flips the farthest large rung (main undetermined, variant true)
    for name, small_ln3, large_ln3, marks in (("A", ("kept", "partial"), ("kept", "kept"), ("true", "undetermined")), ("B", ("kept", "kept"), ("partial", "kept"), ("undetermined", "true"))):
        hl = docs[name][1]["hypotheses"]["h_law"]
        hv = hl["variant_d_n1"]
        ps, pv = hl["per_side"], hv["per_side"]
        check(f"C16 {name}: H-law uses the class of ln3 of the n3 distance (small a010 {small_ln3[0]}, large a500 {large_ln3[0]}) and the variant the class with the n1 distance ({small_ln3[1]}, {large_ln3[1]}). The marks are {marks[0]} and {marks[1]}",
              ps["small"]["farthest"] == "a010" and ps["large"]["farthest"] == "a500" and ps["small"]["has_n3"] and ps["large"]["has_n3"] and (ps["small"]["class_ln3"], pv["small"]["class_ln3"]) == small_ln3
              and (ps["large"]["class_ln3"], pv["large"]["class_ln3"]) == large_ln3 and (hl["mark"], hv["mark"]) == marks, json.dumps(hv)[:300])
        check(f"C16 {name}: h_law.variant_d_n1 has the keys mark, per_side, true_condition, false_condition (no used_sides), and the same class_ln1 and class_ln1s4 as h_law",
              list(hv) == ["mark", "per_side", "true_condition", "false_condition"] and all(pv[s]["class_ln1"] == ps[s]["class_ln1"] and pv[s]["class_ln1s4"] == ps[s]["class_ln1s4"] and pv[s]["farthest"] == ps[s]["farthest"] for s in ps))
    # the negative controls of the comparison itself: a variant that uses the n3 distance, or that keeps the d of the row, is caught
    root, doc, T = docs["A"]
    wrong = json.loads(json.dumps(doc))
    for (c, s) in T:
        row = wrong["rows"]["all9"][c][s]
        for l in row["variant_d_n1"]["labels"]:
            row["variant_d_n1"]["labels"][l]["u_roll"] = row["labels"][l]["u_roll"]
    e1 = _variant_errors(wrong, T, D)
    wrong2 = json.loads(json.dumps(doc))
    for (c, s) in T:
        wrong2["rows"]["all9"][c][s]["variant_d_n1"]["d"] = wrong2["rows"]["all9"][c][s]["d"]
    e2 = _variant_errors(wrong2, T, D)
    wrong3 = json.loads(json.dumps(doc))
    for (c, s) in T:
        del wrong3["rows"]["all9"][c][s]["variant_d_n1"]
    e3 = _variant_errors(wrong3, T, D)
    check("C16 neg: a document whose variant u_roll is the u of the n3 distance, one whose variant d is the d of the row, and one without the variant are each caught by the comparison", len(e1) >= len(T) * 10 and len(e2) >= len(T) and len(e3) == len(T),
          f"{len(e1)} {len(e2)} {len(e3)}")
    # a patched function: a variant that is computed with the d of the n3 row (the primary reading) is caught by the same comparison, and its classes are those of the row
    saved_variant = globals()["variant_d_n1"]
    globals()["variant_d_n1"] = lambda data3, d1: saved_variant(data3, data3["d"])
    try:
        _, docP = _run_root(root)
    finally:
        globals()["variant_d_n1"] = saved_variant
    errs = _variant_errors(docP, T, D)
    check("C16 neg (patched function): a variant made with the d of the n3 row differs from the closed forms in every size, and its classes are those of the row (so the class comparison above would fail)",
          len(errs) >= len(T) * 10 and docP["classes_variant_d_n1"]["ln3"] == docP["classes"]["ln3"] and docP["classes_variant_d_n1"]["ln3"] != doc["classes_variant_d_n1"]["ln3"] and docP["rows"]["all9"]["ln3"]["a010"]["variant_d_n1"]["d"] == docP["rows"]["all9"]["ln3"]["a010"]["d"],
          f"{len(errs)}")
    # a spread: the closed forms are not exact, the variant band is the band of the row times d3 / d1
    rungsC = ["a020", "a010", "a300", "a500"]
    DC = {k: v for k, v in D.items() if k[0] == "bn3" or k[1] in rungsC}
    rootC = _variant_build(LS, tmp, "var_C", rungsC, _variant_targets(DC), spread=0.3)
    rc, docC = _run_root(rootC)
    errs = _variant_scaling_errors(docC, DC)
    arm = docC["rows"]["all9"]["ln3"]["a020"]["variant_d_n1"]["arm"]["u_roll"]
    check("C16 spread 0.3: the band of the variant is the band of the row times d(n3) / d(n1) (value, lo, hi), nan_draws are equal, in every label, seed and the arm. The bands have a width", not errs and arm["hi"] > arm["lo"] and rc == 0,
          "; ".join(errs[:3]))
    # no bn1 and bn1s4 part: there is no n1 R of the baseline sizes. The variant of bn3.ind has d null and null u bands (the keys stay) and the row keeps its own d.
    # The edge R of the ladder falls back to the kind old (C1), so the n1 d of the ladder rungs changes and the variant of ln3 follows the d of its ln1 row. The d of the ln3 row itself (n3 Real) stays.
    dst = os.path.join(tmp, "var_ctl_no_bn1")
    _link_copy(docs["A"][0], dst)
    for n in ("all9_s1_bn1", "all9_s2_bn1", "all9_s1_bn1s4", "all9_s2_bn1s4"):
        os.remove(f"{dst}/eval/part_{n}.npz")
    rc, docN = _run_root(dst)
    vi, l3N, l3A = docN["rows"]["all9"]["bn3"]["ind"], docN["rows"]["all9"]["ln3"]["a010"], docs["A"][1]["rows"]["all9"]["ln3"]["a010"]
    check("C16 neg (no n1 distance): without the bn1 parts the variant of bn3.ind has d null and null u bands, the row keeps its d and u. The exit code is 1 and only parts_present and reference_lookups_complete failed",
          vi["variant_d_n1"]["d"] is None and all(vi["variant_d_n1"]["arm"][k] == null_band() for k in ("u_roll", "u_one")) and vi["d"] is not None and vi["arm"]["u_roll"]["value"] is not None
          and rc == 1 and _failed(docN) == ["parts_present", "reference_lookups_complete"], f"{_failed(docN)} rc {rc}")
    check("C16 neg (n1 edge from kind old): the variant d of ln3.a010 is the d of the ln1 row of this document, which changed (edge R of kind old, C1), and the d of the ln3 row (n3 Real) did not change",
          l3N["variant_d_n1"]["d"] == docN["rows"]["all9"]["ln1"]["a010"]["d"] and l3N["variant_d_n1"]["d"] != l3A["variant_d_n1"]["d"] and l3N["d"] == l3A["d"], f"{l3N['variant_d_n1']['d']} {l3A['variant_d_n1']['d']} {l3N['d']} {l3A['d']}")


# ---- v2.4 corner cases: selftest block begin
# ------------------------------------------------------------------ corner cases of spec v2.4 (1.2, 3.1, 8, 11.2, C23-C25) ------------------------------------------------------------------
def _v24_ref(entries):
    """a hand-made reference dict {kind: {size: {n, area, R, R4, part}}} from {kind: {size: (R, R4)}}"""
    return {k: {s: {"n": 100, "area": area(s), "R": r, "R4": r4, "part": "hand.npz"} for s, (r, r4) in v.items()} for k, v in entries.items()}


def _v24_ref_lookup_before(ref, size, kind, r4=False, fallback_old=False):
    """ref_lookup as it was before v2.4 (an entry whose R is not finite was skipped). Only the negative control of the checks below uses it."""
    key = "R4" if r4 else "R"
    for k in ([kind, "old"] if fallback_old and kind != "old" else [kind]):
        e = ref.get(k, {}).get(size)
        if e is not None and math.isfinite(e[key]):
            return e[key], k
    return float("nan"), None


def _v24_lookup_cases():
    """-> [(name, bool)]: ref_lookup, distance and side_of on hand-made reference dicts (spec 3.1). An entry that exists keeps its kind, also when its R is NaN. Only a missing entry falls back to kind old (C1). The functions are
    looked up by their global names, so that the negative control can put the old ref_lookup in their place."""
    nan = float("nan")
    isn = lambda x: isinstance(x, float) and math.isnan(x)
    ref = _v24_ref({"n1": {"a020": (2400.0, 1600.0), "a026": (3120.0, 2080.0), "a040": (4800.0, nan), "ind": (nan, 8000.0), "a248": (29760.0, 19840.0)},
                    "old": {"a026": (3000.0, 2000.0), "a040": (4800.0, 3200.0), "a060": (7200.0, 4800.0), "ind": (12000.0, 8000.0), "a200": (nan, nan), "a248": (29760.0, 19840.0)}})
    out = []
    a, b = ref_lookup(ref, "ind", "n1", fallback_old=True), ref_lookup(ref, "ind", "n1")
    out.append(("v2.4 3.1 ref_lookup: an entry of kind n1 with R NaN and a finite entry of kind old gives (NaN, n1), with the fallback on and off", isn(a[0]) and a[1] == "n1" and isn(b[0]) and b[1] == "n1"))
    a, b, c = ref_lookup(ref, "ind", "n1", r4=True, fallback_old=True), ref_lookup(ref, "a040", "n1", r4=True, fallback_old=True), ref_lookup(ref, "a040", "n1", fallback_old=True)
    out.append(("v2.4 3.1 ref_lookup: with r4=True the key is R4: finite R4 beside a NaN R gives (R4, n1), and a NaN R4 gives (NaN, n1) although kind old has a finite R4", a == (8000.0, "n1") and isn(b[0]) and b[1] == "n1" and c == (4800.0, "n1")))
    a, b = ref_lookup(ref, "a060", "n1", fallback_old=True), ref_lookup(ref, "a060", "n1", r4=True, fallback_old=True)
    out.append(("v2.4 3.1 ref_lookup: no entry of the kind and a finite entry of kind old gives (value, old), for R and for R4", a == (7200.0, "old") and b == (4800.0, "old")))
    got = [ref_lookup(ref, "a500", "n1", fallback_old=True), ref_lookup(ref, "a500", "n1", r4=True, fallback_old=True), ref_lookup(ref, "a500", "n1"), ref_lookup(ref, "a060", "n1"), ref_lookup(ref, "a500", "n3", fallback_old=True)]
    out.append(("v2.4 3.1 ref_lookup: no entry anywhere gives (NaN, None), for R and R4, with the fallback off, and for a kind that is not in the dict", all(isn(r[0]) and r[1] is None for r in got)))
    a = ref_lookup(ref, "a200", "n1", fallback_old=True)
    out.append(("v2.4 3.1 ref_lookup: no entry of the kind and an entry of kind old with R NaN gives (NaN, old)", isn(a[0]) and a[1] == "old"))
    out.append(("v2.4 3.1 ref_lookup: a finite entry of the kind wins over kind old, and kind old can be asked for itself", ref_lookup(ref, "a026", "n1", fallback_old=True) == (3120.0, "n1")
                and ref_lookup(ref, "ind", "old") == (12000.0, "old") and ref_lookup(ref, "ind", "old", fallback_old=True) == (12000.0, "old")))
    d0, Rs0, Re0, ek0 = distance(ref, "a020", "ind", "n1", 0)
    d4, Rs4, Re4, ek4 = distance(ref, "a020", "ind", "n1", 4)
    dm, Rsm, Rem, ekm = distance(ref, "a020", "a060", "n1", 0)
    out.append(("v2.4 3.1 distance: an edge entry of kind n1 with R NaN gives d NaN, R_edge NaN and kind n1 (start 0) and a finite d4 from R4 (start 4); an edge with no entry of kind n1 takes kind old",
                isn(d0) and Rs0 == 2400.0 and isn(Re0) and ek0 == "n1" and abs(d4 - math.log(8000.0 / 1600.0)) < 1e-12 and Rs4 == 1600.0 and Re4 == 8000.0 and ek4 == "n1"
                and abs(dm - math.log(7200.0 / 2400.0)) < 1e-12 and Rem == 7200.0 and ekm == "old"))
    ref_edge_nan = _v24_ref({"n1": {"a026": (3120.0, 2080.0), "a040": (4800.0, 3200.0), "a248": (nan, 19840.0)}, "old": {"a248": (29760.0, 19840.0)}})
    ref_edge_missing = _v24_ref({"n1": {"a026": (3120.0, 2080.0), "a040": (4800.0, 3200.0)}, "old": {"a248": (29760.0, 19840.0)}})
    ref_complete = _v24_ref({"n1": {"a026": (3120.0, 2080.0), "a040": (4800.0, 3200.0), "a248": (29760.0, 19840.0)}})
    s_nan = side_of("all9", "ind", ref, "n1")  # R(ind) is NaN in kind n1
    s_edge_nan = side_of("all9", "a040", ref_edge_nan, "n1")  # R(a248) is NaN in kind n1 and finite in kind old
    s_fallback = side_of("all9", "a040", ref_edge_missing, "n1")  # a248 has no entry of kind n1
    s_complete = side_of("all9", "a040", ref_complete, "n1")
    out.append(("v2.4 3.1 side_of: an in-range size with R NaN, and one whose end has R NaN in its kind although kind old has it, get no side (lookup not ok); an end with no entry of the kind falls back to kind old",
                s_nan == (None, None, None, True, False) and s_edge_nan == (None, None, None, True, False) and s_complete == ("small", "a026", 1, True, True) and s_fallback == ("small", "a026", 1, True, True)))
    return out


def _v24_keys_only(check):
    """check_schema registers the key lists and the types. A row without a side has sgn null, so the types do not apply to the degenerate documents of this block: only the key lists are registered."""
    return lambda name, cond, detail="": check(name, cond, detail) if "the keys of the document" in name else None


def _v24_without_ind(doc):
    """rows, conditions and classes of a document without the cells that need the Real of kind n1 of the size ind: the ind arm, the ind rows of the baseline and the ind entries of the conditions"""
    rows = json.loads(json.dumps(doc["rows"]))
    rows.pop("ind")
    for cond in ("bn1", "bn1s4", "bn3"):
        rows["all9"][cond].pop("ind")
    conds = json.loads(json.dumps(doc["conditions"]))
    for k in ("n3_minus_n1", "start4_minus_start0", "delta0"):
        conds[k].pop("ind")
    return {"rows": rows, "conditions": conds, "classes": doc["classes"], "classes_variant_d_n1": doc["classes_variant_d_n1"]}


def _selftest_v24(check, tmp):
    """the corner cases of spec v2.4: a reference entry whose R is NaN (3.1), R_s of a row without a side (3.1), an n3 size without an n1 row (8, 11.2, C25) and rungs.n3 without an ln3 part (1.2)"""
    for name, ok in _v24_lookup_cases():
        check(name, ok)
    saved = globals()["ref_lookup"]
    globals()["ref_lookup"] = _v24_ref_lookup_before
    try:
        old_bad = [n for n, ok in _v24_lookup_cases() if not ok]
    finally:
        globals()["ref_lookup"] = saved
    now_bad = [n for n, ok in _v24_lookup_cases() if not ok]
    check("v2.4 neg (patched function): the ref_lookup of before v2.4 fails the cases with an entry whose R is NaN (ref_lookup R and R4, kind old NaN, distance, side_of) and passes the cases with a missing entry", len(old_bad) == 5 and not now_bad,
          f"{len(old_bad)} cases fail with the old function: {[n[5:40] for n in old_bad]}; with the current one: {now_bad}")
    try:
        import law_synth as LS
    except Exception as e:
        check("law_synth.py can be imported (the v2.4 items)", False, repr(e))
        return
    nb = null_band()

    def fixture_run(label, root, expect_rc, **kw):
        try:
            rc_, doc_ = _run_root(root, **kw)
        except Exception as e:  # a crash is a failed check. The other checks of the fixture are left out.
            check(f"{label}: the analysis finishes without an exception", False, f"{type(e).__name__}: {e}")
            return None
        check(f"{label}: the analysis finishes without an exception and the exit code is {expect_rc}", rc_ == expect_rc, f"rc {rc_}, failed {_failed(doc_)}")
        return doc_

    def report_ok(label, root):
        ri = json.load(open(os.path.join(root, "values", "law_run.json")))
        if ri["report"] == "available":
            check(f"{label}: law_report writes tables_law.md for this document (null cells, empty lists)", isinstance(ri["tables"], dict) and os.path.exists(os.path.join(root, "out", "tables_law.md")), str(ri["tables"]))
        else:
            print(f"skip {label} tables: law_report.py is not available")
    root0 = os.path.join(tmp, "v24_mixed")
    LS.build(root0, "mixed", full_keys=False)
    rc0, doc0 = _run_root(root0)
    final0, n30 = doc0["rungs"]["final"], doc0["rungs"]["n3"]
    check("v2.4 base (mixed, complete data): the checks pass and the exit code is 0", rc0 == 0 and doc0["checks_pass"] is True and n30 == ["a020", "a010", "a300"], str(_failed(doc0)))
    # ---- 3.1 (b): NaN in px/real of the n1 parts of the in-range baseline size ind, steps 1-3 only (R is NaN, R4 of the steps 5-12 is finite)
    rb = os.path.join(tmp, "v24_b")
    _link_copy(root0, rb)

    def nan_ind(d):
        a = d["ind/px/real"].copy()
        a[:, 1:4] = np.nan
        d["ind/px/real"] = a
    for n in ("all9_s1_bn1", "all9_s2_bn1", "all9_s1_bn1s4", "all9_s2_bn1s4"):
        _edit_part(rb, n, nan_ind)
    docb = fixture_run("v2.4 3.1 b (px/real of the n1 parts of ind is NaN at steps 1-3)", rb, 1)
    if docb is not None:
        rb_, r0_ = docb["reference"], doc0["reference"]
        check("v2.4 3.1 b: reference.n1.ind has R null and the finite R4 of the fixture without NaN, and reference.old.ind is as before",
              rb_["n1"]["ind"]["R"] is None and rb_["n1"]["ind"]["R4"] is not None and rb_["n1"]["ind"]["R4"] == r0_["n1"]["ind"]["R4"] and rb_["old"]["ind"] == r0_["old"]["ind"])
        ind_rows = docb["rows"]["ind"]["ln1"]
        check("v2.4 3.1 b: every row of the ind arm (its edge is ind) has d null, R_edge null and R_edge_kind n1 (no fallback to kind old); R_s, the side and g are kept and the u bands are null",
              list(ind_rows) == final0 and all(r["edge"] == "ind" and r["d"] is None and r["R_edge"] is None and r["R_edge_kind"] == "n1" and r["R_s"] is not None and r["side"] in ("small", "large") and r["arm"]["g_roll"]["value"] is not None
                                               and r["arm"]["u_roll"] == nb and r["arm"]["u_one"] == nb for r in ind_rows.values()), json.dumps({k: [v["d"], v["R_edge"], v["R_edge_kind"]] for k, v in ind_rows.items()})[:300])
        bn1, bs4 = docb["rows"]["all9"]["bn1"]["ind"], docb["rows"]["all9"]["bn1s4"]["ind"]
        check("v2.4 3.1 b: the in-range row bn1.ind has no side: side, edge, sgn, d, R_s, R_edge and R_edge_kind are null", bn1["inside_range"] is True and all(bn1[k] is None for k in ("side", "edge", "sgn", "d", "R_s", "R_edge", "R_edge_kind")))
        check("v2.4 3.1 b: the start 4 row bn1s4.ind has no side either, but R4_s is the R4 of the reference (finite): it equals reference.n1.ind.R4. d4, R4_edge and R4_edge_kind are null",
              bs4["R4_s"] is not None and bs4["R4_s"] == rb_["n1"]["ind"]["R4"] and all(bs4[k] is None for k in ("side", "edge", "sgn", "d4", "R4_edge", "R4_edge_kind")), str(bs4["R4_s"]))
        same, orig = _v24_without_ind(docb), _v24_without_ind(doc0)
        check("v2.4 3.1 b: the document is otherwise complete: every row of all9 (ln1, ln3, ln1s4 for every rung, the baseline rows a026 and a248), mid4L and ends2, the classes, and the conditions of the other sizes equal those of the fixture without NaN",
              same == orig, first_difference(same, orig) or "")
        vb, v0 = docb["rows"]["all9"]["bn3"]["ind"], doc0["rows"]["all9"]["bn3"]["ind"]
        check("v2.4 11.2 b: bn3.ind (kind n3, finite R) keeps its d and u, and its variant_d_n1 has d null and null u bands because the n1 row bn1.ind has no d (the variant of the fixture without NaN has a d)",
              vb["d"] is not None and vb["d"] == v0["d"] and vb["arm"]["u_roll"] == v0["arm"]["u_roll"] and vb["variant_d_n1"]["d"] is None and vb["variant_d_n1"]["arm"] == {"u_roll": nb, "u_one": nb} and v0["variant_d_n1"]["d"] is not None)
        det = docb["checks"]["reference_lookups_complete"]["detail"]
        check("v2.4 3.1 b: exactly px_finite_used_steps and reference_lookups_complete fail; the lookups that failed are the two in-range rows and the six rows of the ind arm", _failed(docb) == ["px_finite_used_steps", "reference_lookups_complete"]
              and det.startswith("8 lookups failed") and "all9.bn1.ind" in det and "all9.bn1s4.ind" in det and "ind.ln1.a020: R of ind (kind n1)" in det, det[:200])
        check("v2.4 3.1 b: V-neg has no value at any rung (the ind only u is null), so no side is used and H-law is undetermined",
              all(v["pass"] is None and v["u_ind"] == nb for v in docb["vneg"].values()) and docb["hypotheses"]["h_law"]["used_sides"] == [] and docb["hypotheses"]["h_law"]["mark"] == "undetermined")
        check_h_wiring(check, "v2.4 b", docb)
        check_schema(_v24_keys_only(check), "v2.4 b", docb)
        report_ok("v2.4 b", rb)
    # ---- 3.1 (b2): the same at the edge a026 of the n1 kind. The ladder rows of start 0 have no d, the rows of start 4 (R4) have one, and the in-range rows have no side but keep R_s
    rb2 = os.path.join(tmp, "v24_b2")
    _link_copy(root0, rb2)

    def nan_a026(d):
        a = d["a026/px/real"].copy()
        a[:, 1:4] = np.nan
        d["a026/px/real"] = a
    for n in ("all9_s1_bn1", "all9_s2_bn1", "all9_s1_bn1s4", "all9_s2_bn1s4"):
        _edit_part(rb2, n, nan_a026)
    docb2 = fixture_run("v2.4 3.1 b2 (px/real of the n1 parts of the edge a026 is NaN at steps 1-3)", rb2, 1)
    if docb2 is not None:
        n1b, rw, rw0 = docb2["reference"]["n1"], docb2["rows"], doc0["rows"]
        small, large = docb2["rungs"]["small"], docb2["rungs"]["large"]
        check("v2.4 3.1 b2: the start 0 rows of the small rungs of all9 and ends2 (edge a026) have d null, R_edge null and R_edge_kind n1, and keep R_s; the start 4 rows of all9 have a finite d4 with R4_edge = reference.n1.a026.R4 and kind n1",
              n1b["a026"]["R"] is None and n1b["a026"]["R4"] is not None and small == ["a020", "a015", "a010"]
              and all(rw[a]["ln1"][r]["edge"] == "a026" and rw[a]["ln1"][r]["d"] is None and rw[a]["ln1"][r]["R_edge"] is None and rw[a]["ln1"][r]["R_edge_kind"] == "n1" and rw[a]["ln1"][r]["R_s"] is not None for a in ("all9", "ends2") for r in small)
              and all(rw["all9"]["ln1s4"][r]["d4"] is not None and rw["all9"]["ln1s4"][r]["R4_edge"] == n1b["a026"]["R4"] and rw["all9"]["ln1s4"][r]["R4_edge_kind"] == "n1" for r in small))
        check("v2.4 3.1 b2: the ln3 rows use the n3 Real and keep d and u; their variant_d_n1 follows the n1 row: d null and null u bands for the small rungs, unchanged for the large rungs; mid4L (edges of kind old) and the large rungs of all9 are unchanged",
              all(rw["all9"]["ln3"][r]["d"] == rw0["all9"]["ln3"][r]["d"] and rw["all9"]["ln3"][r]["arm"] == rw0["all9"]["ln3"][r]["arm"] for r in docb2["rungs"]["n3"])
              and all(rw["all9"]["ln3"][r]["variant_d_n1"]["d"] is None and rw["all9"]["ln3"][r]["variant_d_n1"]["arm"] == {"u_roll": nb, "u_one": nb} for r in docb2["rungs"]["n3"] if r in small)
              and all(rw["all9"]["ln3"][r]["variant_d_n1"] == rw0["all9"]["ln3"][r]["variant_d_n1"] for r in docb2["rungs"]["n3"] if r in large)
              and rw["mid4L"] == rw0["mid4L"] and all(rw["all9"][c][r] == rw0["all9"][c][r] for c in ("ln1", "ln1s4") for r in large))
        bs = [(c, s_) for c in ("bn1", "bn1s4") for s_ in BASELINE]
        check("v2.4 3.1 b2: the in-range rows of kind n1 (a026, ind, a248; start 0 and start 4) have no side because the end a026 has no R; R_s and R4_s are those of the reference (a026 has R null and the others are finite); d, d4, R_edge and R_edge_kind are null; the rows of kind n3 are unchanged",
              all(rw["all9"][c][s_]["side"] is None and rw["all9"][c][s_]["edge"] is None and rw["all9"][c][s_]["sgn"] is None and rw["all9"][c][s_]["d" if c == "bn1" else "d4"] is None for c, s_ in bs)
              and all(rw["all9"]["bn1"][s_]["R_s"] == n1b[s_]["R"] and rw["all9"]["bn1s4"][s_]["R4_s"] == n1b[s_]["R4"] and n1b[s_]["R4"] is not None for s_ in BASELINE) and n1b["ind"]["R"] is not None and n1b["a248"]["R"] is not None
              and all(rw["all9"]["bn1"][s_][k] is None for s_ in BASELINE for k in ("R_edge", "R_edge_kind")) and all(rw["all9"]["bn1s4"][s_][k] is None for s_ in BASELINE for k in ("R4_edge", "R4_edge_kind"))
              and all(rw["all9"]["bn3"][s_]["d"] == rw0["all9"]["bn3"][s_]["d"] and rw["all9"]["bn3"][s_]["arm"] == rw0["all9"]["bn3"][s_]["arm"] for s_ in BASELINE), json.dumps({s_: rw["all9"]["bn1"][s_]["R_s"] for s_ in BASELINE}))
        check("v2.4 3.1 b2: exactly class_inputs_finite (the ln1 classes of the small rungs), px_finite_used_steps and reference_lookups_complete fail", _failed(docb2) == ["class_inputs_finite", "px_finite_used_steps", "reference_lookups_complete"], str(_failed(docb2)))
        hb = docb2["hypotheses"]
        check("v2.4 3.1 b2: the used small rungs have no d, so the farthest rung of that side is not known (null). The marks of H-law (and variant), H-range and H-E3 are true, false or undetermined and agree with their two conditions, and h_marks_consistent holds",
              hb["sides"]["small"]["used"] is True and hb["sides"]["small"]["farthest"] is None and all(h["mark"] in ("true", "false", "undetermined") and h["mark"] == mark_of(h["true_condition"], h["false_condition"])
                                                                                                      for h in (hb["h_law"], hb["h_law"]["variant_d_n1"], hb["h_range"], docb2["ends2"]["h_e3"])) and docb2["checks"]["h_marks_consistent"]["pass"] is True)
        check_schema(_v24_keys_only(check), "v2.4 b2", docb2)
    # ---- 8 and 11.2 (c1): the meta of the ln3 parts lists a size that no ln1 part has (a500), and there are no arrays for it
    base_c = os.path.join(tmp, "v24_c_base")
    LS.build(base_c, "mixed", full_keys=False, rungs=["a020", "a015", "a010", "a300", "a350"], n3=["a020", "a010", "a300"])
    rc_c, doc_c = _run_root(base_c)
    check("v2.4 base c (rungs a020 a015 a010 a300 a350, n3 a020 a010 a300): the checks pass and the exit code is 0", rc_c == 0 and doc_c["rungs"]["final"] == ["a020", "a015", "a010", "a300", "a350"] and doc_c["rungs"]["n3"] == ["a020", "a010", "a300"], str(_failed(doc_c)))
    rc1 = os.path.join(tmp, "v24_c1")
    _link_copy(base_c, rc1)
    for n in ("all9_s1_ln3", "all9_s2_ln3"):
        _edit_part(rc1, n, lambda d: _edit_meta(d, lambda m: m["sizes"].append("a500")))
    doc1 = fixture_run("v2.4 8 c1 (the ln3 meta lists a500, no ln1 part has it, no arrays for it)", rc1, 1)
    if doc1 is not None:
        c3 = doc1["conditions"]["n3_minus_n1"]
        check("v2.4 8 c1: rungs.n3 has a500 and rungs.final does not; conditions.n3_minus_n1 has the key of every n3 size and every baseline size, in this order", doc1["rungs"]["n3"] == ["a020", "a010", "a300", "a500"] and "a500" not in doc1["rungs"]["final"]
              and list(c3) == ["a020", "a010", "a300", "a500", "a026", "ind", "a248"], str(list(c3)))
        check("v2.4 8 c1: conditions.n3_minus_n1.a500 has null bands (value, lo, hi null, nan_draws 2000) for the arm and for both seeds", sorted(c3["a500"]) == ["arm", "seeds"] and list(c3["a500"]["seeds"]) == ["1", "2"] and c3["a500"]["arm"] == nb and all(b == nb for b in c3["a500"]["seeds"].values()), json.dumps(c3["a500"])[:200])
        check("v2.4 8 c1: the other sizes of n3_minus_n1 and delta0 are those of the fixture without the extra size", {s: c3[s] for s in c3 if s != "a500"} == doc_c["conditions"]["n3_minus_n1"] and {s: v for s, v in doc1["conditions"]["delta0"].items() if s != "a500"} == doc_c["conditions"]["delta0"])
        v = doc1["rows"]["all9"]["ln3"]["a500"]["variant_d_n1"]
        check("v2.4 11.2 c1: rows.all9.ln3.a500 exists and its variant_d_n1 has d null and null u bands in the ten labels, both seeds and the arm (no n1 row); the other n3 rows are those of the fixture without the extra size",
              list(doc1["rows"]["all9"]["ln3"]) == doc1["rungs"]["n3"] and v["d"] is None and len(v["labels"]) == 10 and all(c == {"u_roll": nb, "u_one": nb} for c in list(v["labels"].values()) + list(v["seeds"].values()) + [v["arm"]])
              and all(doc1["rows"]["all9"]["ln3"][s] == doc_c["rows"]["all9"]["ln3"][s] for s in ("a020", "a010", "a300")))
        k1, k2 = doc1["classes"]["ln3"]["a500"], doc1["classes_variant_d_n1"]["ln3"]["a500"]
        check("v2.4 6 c1: classes.ln3.a500 and classes_variant_d_n1.ln3.a500 exist and are undetermined (the values are not finite)", all(k[m]["class"] == "undetermined" and k[m]["all_finite"] is False for k in (k1, k2) for m in ("roll", "one")))
        dc = doc1["checks"]
        check("v2.4 13 c1: the checks that fail are class_inputs_finite, parts_present (the meta sizes differ from the array keys), reference_lookups_complete (the R of a500 of kind n3) and rungs_equal_plan_and_part_sizes (the plan has no n3 at a500)",
              _failed(doc1) == ["class_inputs_finite", "parts_present", "reference_lookups_complete", "rungs_equal_plan_and_part_sizes"] and "sizes of the meta and of the arrays differ" in dc["parts_present"]["detail"] and "all9.ln3.a500" in dc["reference_lookups_complete"]["detail"]
              and "a500" in dc["rungs_equal_plan_and_part_sizes"]["detail"], str({k: dc[k]["detail"][:80] for k in _failed(doc1)}))
        check_h_wiring(check, "v2.4 c1", doc1)
        check_schema(_v24_keys_only(check), "v2.4 c1", doc1)
        report_ok("v2.4 c1", rc1)
    # ---- 8 and 11.2 (c2): the same, but the ln3 parts have the arrays of a500 (the n3 row has a d and a u, the n1 side does not)
    src2 = os.path.join(tmp, "v24_c2_src")
    LS.build(src2, "mixed", full_keys=False, rungs=["a020", "a015", "a010", "a300", "a350", "a500"], n3=["a020", "a010", "a300", "a500"], arms=("all9",))
    rc2 = os.path.join(tmp, "v24_c2")
    _link_copy(base_c, rc2)
    for n in ("all9_s1_ln3", "all9_s2_ln3"):
        z = np.load(f"{src2}/eval/part_{n}.npz", allow_pickle=False)
        extra = {k: np.array(z[k]) for k in z.files if k.startswith("a500/")}
        _edit_part(rc2, n, lambda d, extra=extra: (d.update(extra), _edit_meta(d, lambda m: m["sizes"].append("a500"))))
    doc2 = fixture_run("v2.4 8 c2 (the ln3 parts have the arrays of a500, no ln1 part has it)", rc2, 1)
    if doc2 is not None:
        ref2 = doc2["reference"]["n3"]
        row = doc2["rows"]["all9"]["ln3"]["a500"]
        d_want = abs(math.log(ref2["a500"]["R"] / ref2["a248"]["R"]))
        check("v2.4 11.2 c2: rows.all9.ln3.a500 has the d of the n3 Real (|ln(R(a500) / R(a248))| of kind n3) and finite u; its variant_d_n1 has d null and null u bands (there is no n1 row), so the primary reading and the variant differ in exactly this cell",
              row["side"] == "large" and row["edge"] == "a248" and row["R_edge_kind"] == "n3" and row["d"] is not None and abs(row["d"] - d_want) < 1e-12 and row["arm"]["u_roll"]["value"] is not None and row["arm"]["u_one"]["value"] is not None
              and row["variant_d_n1"]["d"] is None and row["variant_d_n1"]["arm"] == {"u_roll": nb, "u_one": nb} and all(c == {"u_roll": nb, "u_one": nb} for c in row["variant_d_n1"]["labels"].values()))
        e0 = doc2["conditions"]["delta0"]["a500"]
        check("v2.4 8 c2: conditions.n3_minus_n1.a500 has null bands, and delta0.a500 has no pair (n_valid_pairs 0), null marks, recon_parts n1 null and n3 the first ln3 part", doc2["conditions"]["n3_minus_n1"]["a500"] == {"seeds": {"1": nb, "2": nb}, "arm": nb}
              and e0["n_valid_pairs"] == 0 and e0["flag_mean_abs"] is None and e0["flag_abs_mean"] is None and e0["n3_minus_n1_arm"] is None and e0["recon_parts"] == {"n1": None, "n3": "part_all9_s1_ln3.npz"}, json.dumps(e0)[:200])
        k1, k2 = doc2["classes"]["ln3"]["a500"]["roll"], doc2["classes_variant_d_n1"]["ln3"]["a500"]["roll"]
        check("v2.4 24 c2: classes.ln3.a500 has finite inputs, classes_variant_d_n1.ln3.a500 does not (undetermined), and the check class_inputs_finite does not look at the variant classes (C24)", k1["all_finite"] is True and k2["all_finite"] is False and k2["class"] == "undetermined"
              and doc2["checks"]["class_inputs_finite"]["pass"] is True)
        check("v2.4 13 c2: only rungs_equal_plan_and_part_sizes fails (the plan has no n3 at a500); the meta sizes and the array keys agree and the Real of kind n3 is the same in both seeds", _failed(doc2) == ["rungs_equal_plan_and_part_sizes"], str(_failed(doc2)))
        check_h_wiring(check, "v2.4 c2", doc2)
        check_schema(_v24_keys_only(check), "v2.4 c2", doc2)
        report_ok("v2.4 c2", rc2)
    # ---- 1.2 (d1): both ln3 parts are missing and the ln1 parts are there
    rd1 = os.path.join(tmp, "v24_d1")
    _link_copy(root0, rd1)
    for s in (1, 2):
        os.remove(f"{rd1}/eval/part_all9_s{s}_ln3.npz")
    docd1 = fixture_run("v2.4 1.2 d1 (no ln3 part, the ln1 parts are there)", rd1, 1)
    if docd1 is not None:
        check("v2.4 1.2 d1: rungs.n3 is [] (the plan has an n3 list and it is not used), rungs.final is the ln1 list; no ln3 rows, no ln3 classes, and n3_minus_n1 and delta0 have the baseline sizes only",
              docd1["rungs"]["n3"] == [] and docd1["rungs"]["final"] == final0 and docd1["rungs"]["plan"]["n3"] == n30 and docd1["rows"]["all9"]["ln3"] == {} and docd1["classes"]["ln3"] == {} and docd1["classes_variant_d_n1"] == {"ln3": {}}
              and list(docd1["conditions"]["n3_minus_n1"]) == BASELINE and list(docd1["conditions"]["delta0"]) == BASELINE and all(not p["has_n3"] for p in docd1["hypotheses"]["h_law"]["per_side"].values()), str(docd1["rungs"]["n3"]))
        check("v2.4 1.2 d1: only parts_present and rungs_equal_plan_and_part_sizes fail (the parts have no n3 and the plan has one)", _failed(docd1) == ["parts_present", "rungs_equal_plan_and_part_sizes"], str(_failed(docd1)))
        check_h_wiring(check, "v2.4 d1", docd1)
        check_schema(check, "v2.4 d1", docd1)
    # ---- 1.2 (d2): neither an ln1 nor an ln3 part, and a plan with an n3 list from --rungs and --n3_rungs (C23: the source is LAW_RUNGS)
    rd2 = os.path.join(tmp, "v24_d2")
    _link_copy(root0, rd2)
    for fn in sorted(os.listdir(f"{rd2}/eval")):
        if fn.endswith("_ln1.npz") or fn.endswith("_ln3.npz"):
            os.remove(f"{rd2}/eval/{fn}")
    docd2 = fixture_run("v2.4 1.2 d2 (no ln1 part and no ln3 part, the plan comes from --rungs and --n3_rungs)", rd2, 1, rungs=",".join(final0), n3_rungs=",".join(n30))
    if docd2 is not None:
        check("v2.4 1.2 d2: rungs.final is the list of the plan and rungs.n3 is [] (the n3 list of the plan is not used, also without an ln1 part); rungs.plan keeps the list given with its source LAW_RUNGS",
              docd2["rungs"]["final"] == final0 and docd2["rungs"]["source"] == "no ln1 part: the rungs of the plan" and docd2["rungs"]["n3"] == [] and docd2["rungs"]["plan"] == {"rungs": final0, "n3": n30, "source": "LAW_RUNGS"}
              and docd2["rungs"]["small"] == doc0["rungs"]["small"] and docd2["rungs"]["large"] == doc0["rungs"]["large"], json.dumps(docd2["rungs"]["final"]) + json.dumps(docd2["rungs"]["n3"]))
        check("v2.4 1.2 d2: no ln3 row, no ln3 class, n3_in_final is false for every candidate, and n3_minus_n1 has the baseline sizes only",
              docd2["rows"]["all9"]["ln3"] == {} and docd2["classes"]["ln3"] == {} and all(c["n3_in_final"] is False for c in docd2["rungs"]["candidates"].values()) and list(docd2["conditions"]["n3_minus_n1"]) == BASELINE)
        check("v2.4 1.2 d2: class_inputs_finite, parts_present and rungs_equal_plan_and_part_sizes fail (the parts have no n3 and the plan has one), and nothing else", _failed(docd2) == ["class_inputs_finite", "parts_present", "rungs_equal_plan_and_part_sizes"], str(_failed(docd2)))
        check_schema(_v24_keys_only(check), "v2.4 d2", docd2)
        report_ok("v2.4 d2", rd2)
    # ---- C25 (e): the near ends of bn1.ind and bn3.ind differ. The variant uses the d of the n1 row and the g of the n3 row (its sign)
    re_ = os.path.join(tmp, "v24_e")
    _link_copy(root0, re_)

    def scale_ind(d):
        d["ind/px/real"] = d["ind/px/real"] * 0.1
    for n in ("all9_s1_bn3", "all9_s2_bn3"):
        _edit_part(re_, n, scale_ind)
    doce = fixture_run("v2.4 C25 e (the Real of kind n3 of ind is 0.1 of before, so its near end is a026 and that of kind n1 stays a248)", re_, 0)
    if doce is not None:
        r1, r3 = doce["rows"]["all9"]["bn1"]["ind"], doce["rows"]["all9"]["bn3"]["ind"]
        vd = r3["variant_d_n1"]
        check("v2.4 C25 e: bn1.ind has the end a248 (sgn -1) and bn3.ind the end a026 (sgn +1); the variant d is the d of the n1 row, and the variant u times that d is the g of the n3 row (its sign), in the label, seed and arm values of u_roll and u_one",
              (r1["edge"], r1["sgn"], r3["edge"], r3["sgn"]) == ("a248", -1, "a026", 1) and vd["d"] == r1["d"] and r3["d"] != r1["d"] and abs(vd["arm"]["u_roll"]["value"] * vd["d"] - r3["arm"]["g_roll"]["value"]) < 1e-12 and abs(vd["arm"]["u_one"]["value"] * vd["d"] - r3["arm"]["g_one"]["value"]) < 1e-12
              and all(abs(vd["labels"][l]["u_roll"]["value"] * vd["d"] - r3["labels"][l]["g_roll"]["value"]) < 1e-12 for l in vd["labels"]) and all(abs(vd["seeds"][s_]["u_one"]["value"] * vd["d"] - r3["seeds"][s_]["g_one"]["value"]) < 1e-12 for s_ in vd["seeds"]),
              json.dumps([r1["edge"], r1["sgn"], r3["edge"], r3["sgn"], vd["d"], r1["d"], r3["d"]]))
# ---- v2.4 corner cases: selftest block end


# ---- v2.6 selftest block begin
# ------------------------------------------------------------------ spec v2.6: C29-C33 and the items A1-A5 of 14.4 ------------------------------------------------------------------
def _cut_episodes(size, n):
    """fn for _edit_part: every array of the size (the arrays, kf and names) keeps its first n rows"""
    def fn(d):
        for k in [k for k in d if k.startswith(size + "/")]:
            d[k] = d[k][:n]
    return fn


def _pad_episode(size):
    """fn for _edit_part: every array of the size (the arrays, kf and names) gets one more row, a copy of the last one (101 episodes)"""
    def fn(d):
        for k in [k for k in d if k.startswith(size + "/")]:
            d[k] = np.concatenate([d[k], d[k][-1:]], axis=0)
    return fn


def _nan_at(key, i, j):
    """fn for _edit_part: the value [i, j] of the array key is NaN"""
    def fn(d):
        a = d[key].copy()
        a[i, j] = np.nan
        d[key] = a
    return fn


def _replace_file(path, data):
    """a file of a built root is a hard link of the file of the base: it is removed, never written in place"""
    os.remove(path)
    with open(path, "wb") as f:
        f.write(data)


def _main_argv(root, *extra, values=None, out=None):
    """the command line of main() for a built root, with every path in the scratch folder (a default would read the real files). An option in extra comes last and wins."""
    p = _paths(root)
    return ["--eval_dir", p["eval_dir"], "--values_dir", values or p["values_dir"], "--out_dir", out or p["out_dir"], "--longer_json", p["longer_json"], "--vl4_dir", p["vl4_dir"], "--train_dir", p["train_dir"],
            "--complete_json", f"{root}/eval/check/complete_law.json", "--no_figures", *extra]


def _call_main(argv):
    """main(argv) with its stdout and stderr caught -> (exit code, stdout lines, stderr text)"""
    import contextlib
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = main(argv)
    return rc, out.getvalue().split("\n"), err.getvalue()


def _selftest_v26(check, tmp):
    """spec v2.6: C29 (an n1 and an n3 part of one size with different episode counts), C30 (an unreadable part, a part with a size of 0 episodes), C31 (the end of a080 when the point value of L is NaN),
    C32 (pairs_frame0.json), C33 (the device fields of law_run.json, the NOTE line), A-8 (no .tmp file left behind), and the items A1-A5 of spec 14.4 (the gaps that the mutation test found)"""
    import shutil
    import types
    try:
        import law_synth as LS
    except Exception as e:
        check("law_synth.py can be imported (the v2.6 items)", False, repr(e))
        return
    nb = null_band()

    def fixture_run(label, root, expect_rc, **kw):
        try:
            rc_, doc_ = _run_root(root, **kw)
        except Exception as e:  # a crash is a failed check. The other checks of the fixture are left out.
            check(f"{label}: the analysis finishes without an exception", False, f"{type(e).__name__}: {e}")
            return None
        check(f"{label}: the analysis finishes without an exception and the exit code is {expect_rc}", rc_ == expect_rc, f"rc {rc_}, failed {_failed(doc_)}")
        return doc_

    def report_ok(label, root):
        ri = json.load(open(os.path.join(root, "values", "law_run.json")))
        if ri["report"] == "available":
            check(f"{label}: law_report writes tables_law.md for this document (null cells)", isinstance(ri["tables"], dict) and os.path.exists(os.path.join(root, "out", "tables_law.md")), str(ri["tables"]))
        else:
            print(f"skip {label} tables: law_report.py is not available")
    base = os.path.join(tmp, "v26_base")
    LS.build(base, "mixed", seed=11, real="kinds", full_keys=False)
    rc0, doc0 = _run_root(base)
    check("v2.6 base (mixed, real kinds, complete data): the checks pass and the exit code is 0, rungs.n3 is a020, a010, a300", rc0 == 0 and doc0["checks_pass"] is True and doc0["rungs"]["n3"] == ["a020", "a010", "a300"], str(_failed(doc0)))
    # ---- C29 (spec 8, 13): an n1 part and an n3 part of one size with different episode counts
    null_cell = {"delta0": nb, "mean_abs_delta0": nb, "abs_mean_delta0": None, "n_valid_pairs": 0, "flag_mean_abs": None, "flag_abs_mean": None}
    d0_base = doc0["conditions"]["delta0"]
    for tag, part, size, edit, parts_of in (("b1", "all9_s1_ln3", "a300", _cut_episodes("a300", 99), ("part_all9_s1_ln1.npz", "part_all9_s1_ln3.npz")),
                                            ("b1b", "all9_s1_bn3", "ind", _pad_episode("ind"), ("part_all9_s1_bn1.npz", "part_all9_s1_bn3.npz")),
                                            ("b1c", "all9_s1_ln1", "a020", _cut_episodes("a020", 1), ("part_all9_s1_ln1.npz", "part_all9_s1_ln3.npz"))):
        root = os.path.join(tmp, f"v26_{tag}")
        _link_copy(base, root)
        _edit_part(root, part, edit)
        label = f"v2.6 C29 {tag} (the part {part} has {'99' if tag == 'b1' else ('101' if tag == 'b1b' else '1')} episodes of {size}, the partner part has 100)"
        doc = fixture_run(label, root, 1)
        if doc is None:
            continue
        cell = doc["conditions"]["delta0"][size]
        check(f"v2.6 C29 {tag}: delta0.{size} is the null cell of C28 (null bands, abs_mean_delta0 and both flags null, n_valid_pairs 0) and recon_parts names the n1 part and the n3 part", {k: cell[k] for k in null_cell} == null_cell and cell["recon_parts"] == {"n1": parts_of[0], "n3": parts_of[1]},
              json.dumps(cell)[:300])
        check(f"v2.6 C29 {tag}: the other sizes of delta0 are those of the complete fixture (the n3_minus_n1_arm of the cell is the value of 3, a number)", all(doc["conditions"]["delta0"][s] == d0_base[s] for s in d0_base if s != size)
              and isinstance(cell["n3_minus_n1_arm"], float) and doc["conditions"]["n3_minus_n1"][size]["arm"]["value"] == cell["n3_minus_n1_arm"] and doc["conditions"]["start4_minus_start0"].get(size) is not None)
        det = doc["checks"]["episodes_100_each_size"]
        check(f"v2.6 C29 {tag}: episodes_100_each_size is false and names {part}/{size}", det["pass"] is False and f"{part}/{size}" in det["detail"], det["detail"][:200])
        check_schema(_v24_keys_only(check), f"v2.6 C29 {tag}", doc)
        report_ok(f"v2.6 C29 {tag}", root)
    # ---- C32 in a null cell (spec 11.4, v2.7): the value of pairs_frame0.json is written also when the delta0 cell is the null cell of C28 or C29
    rn = os.path.join(tmp, "v26_c29_f0")
    _link_copy(base, rn)
    _edit_part(rn, "all9_s1_ln3", _cut_episodes("a300", 99))
    with open(f"{rn}/values/pairs_frame0.json", "w") as f:
        json.dump({"made_by": "selftest", "root": "none", "pairs": {"a300": {"n1_split": "x", "n3_split": "y", "n_pairs": 2, "max_abs_diff": [2, 6], "mean_abs_diff": [0.25, 0.75]}}}, f)
    docn = fixture_run("v2.7 C32 in a C29 null cell (a300 has 99 episodes in the n3 part, values/pairs_frame0.json has an entry for a300)", rn, 1)
    if docn is not None:
        cn = docn["conditions"]["delta0"]["a300"]
        check("v2.7 C32 in a C29 null cell: delta0.a300 is the null cell (n_valid_pairs 0, null bands) and its decoded_frame0_difference is the value of the file (n_pairs 2, max of max 6.0, mean of max 4.0, mean of mean 0.5, max of mean 0.75); the other sizes are null (no entry)",
              cn["n_valid_pairs"] == 0 and cn["delta0"] == nb and cn["decoded_frame0_difference"] == {"n_pairs": 2, "max_of_max": 6.0, "mean_of_max": 4.0, "mean_of_mean": 0.5, "max_of_mean": 0.75}
              and all(docn["conditions"]["delta0"][s]["decoded_frame0_difference"] is None for s in docn["conditions"]["delta0"] if s != "a300"), json.dumps(cn)[:300])
    # ---- C30 (spec 1.1): a part in which a size has 0 episodes and an unreadable part are missing parts
    rz = os.path.join(tmp, "v26_zero")
    _link_copy(base, rz)
    zero = (("all9_s1_ln1", "a020"), ("all9_s2_ln3", "a300"), ("all9_s1_bn1", "ind"), ("ind_s0_ln1", "a010"), ("ends2_s1_nine", "a080"))
    for part, size in zero:
        _edit_part(rz, part, _cut_episodes(size, 0))
    docz = fixture_run("v2.6 C30 zero (a size with 0 episodes in all9_s1_ln1, all9_s2_ln3, all9_s1_bn1, ind_s0_ln1 and ends2_s1_nine)", rz, 1)
    if docz is not None:
        det = docz["checks"]["parts_present"]["detail"]
        check("v2.6 C30 zero: parts_present is false and its detail names each of the five parts and the reason (0 episodes)", docz["checks"]["parts_present"]["pass"] is False and all(f"{p} (" in det and f"the size {s} has 0 episodes" in det for p, s in zero), det[:300])
        check("v2.6 C30 zero: the five parts are not in inputs.parts, the other 18 are", sorted(docz["inputs"]["parts"]) == sorted(n for n in doc0["inputs"]["parts"] if n not in dict(zero)) and len(docz["inputs"]["parts"]) == 18)
        r1, r2 = docz["rows"]["all9"]["ln1"]["a020"], doc0["rows"]["all9"]["ln1"]["a020"]
        check("v2.6 C30 zero: the cells that need all9_s1_ln1 are null (seed 1 and the arm of a020), the seed 2 cell is that of the complete fixture, and the class of a020 is undetermined",
              r1["seeds"]["1"]["u_roll"] == nb and r1["arm"]["u_roll"] == nb and r1["seeds"]["2"] == r2["seeds"]["2"] and docz["classes"]["ln1"]["a020"]["roll"]["class"] == "undetermined", json.dumps(r1["seeds"]["1"]["u_roll"]))
        e1, e0 = docz["ends2"]["nine"]["a080"], doc0["ends2"]["nine"]["a080"]
        check("v2.6 C30 zero: the cells of the nine part ends2_s1_nine are null (labels, seed 1 of a080) and those of seed 2 are those of the complete fixture",
              all(e1["labels"][l]["u_end_roll"] == nb for l in e1["labels"] if l.startswith("ends2_s1")) and e1["seeds"]["1"]["u_end_roll"] == nb and e1["seeds"]["2"] == e0["seeds"]["2"])
        report_ok("v2.6 C30 zero", rz)
    ru = os.path.join(tmp, "v26_unreadable")
    _link_copy(base, ru)
    with open(f"{base}/eval/part_ind_s2_ln1.npz", "rb") as f:
        head = f.read(200)
    np.savez(f"{ru}/eval/meta_less.tmp.npz", x=np.zeros(3))
    with open(f"{ru}/eval/meta_less.tmp.npz", "rb") as f:
        no_meta = f.read()
    os.remove(f"{ru}/eval/meta_less.tmp.npz")
    for part, data in (("mid4L_s1_ln1", b"this is not an npz file\n"), ("mid4L_s2_ln1", b""), ("ind_s2_ln1", head), ("mid4L_s3_ln1", no_meta)):
        _replace_file(f"{ru}/eval/part_{part}.npz", data)
    docu = fixture_run("v2.6 C30 unreadable (a text file, an empty file, a truncated npz and an npz without meta in place of four parts)", ru, 1)
    if docu is not None:
        det = docu["checks"]["parts_present"]["detail"]
        names = ("mid4L_s1_ln1", "mid4L_s2_ln1", "ind_s2_ln1", "mid4L_s3_ln1")
        check("v2.6 C30 unreadable: parts_present is false and its detail names the four parts and says unreadable", docu["checks"]["parts_present"]["pass"] is False and "unreadable" in det and all(f"{n} (" in det for n in names), det[:300])
        check("v2.6 C30 unreadable: the four parts are not in inputs.parts, the rows of all9 and the nine cells of ends2 are those of the complete fixture, the mid4L and ind arms have null cells",
              not any(n in docu["inputs"]["parts"] for n in names) and docu["rows"]["all9"] == doc0["rows"]["all9"] and docu["ends2"]["nine"] == doc0["ends2"]["nine"] and docu["rows"]["mid4L"]["ln1"]["a020"]["arm"]["u_roll"] == nb and docu["rows"]["ind"]["ln1"]["a020"]["arm"]["u_roll"] == nb)
        report_ok("v2.6 C30 unreadable", ru)
    # ---- C31 (spec 10.1): the end of a080 when the point value of L is NaN is a248, its g_end and u_end are null values
    rc1 = os.path.join(tmp, "v26_c1")
    _link_copy(base, rc1)
    for n in ("ends2_s1_nine", "ends2_s2_nine"):
        _edit_part(rc1, n, _nan_at("a080/px/real", 5, 5))
    docc = fixture_run("v2.6 C31 c1 (NaN in px/real of a080 in both nine parts: the point value of L is NaN in every label)", rc1, 1)
    if docc is not None:
        a = docc["ends2"]["nine"]["a080"]
        check("v2.6 C31 c1: end_roll and end_one are a248 in all 12 labels (L <= 0 is false for NaN), not null", len(a["labels"]) == 12 and all(c["end_roll"] == "a248" and c["end_one"] == "a248" for c in a["labels"].values()), json.dumps({l: [c["end_roll"], c["end_one"]] for l, c in list(a["labels"].items())[:3]}))
        check("v2.6 C31 c1: the point values of g_end and u_end (rollout and one step) of those labels are null, and the key e and d_end of a080 are null", all(c[k]["value"] is None for c in a["labels"].values() for k in ("g_end_roll", "u_end_roll", "g_end_one", "u_end_one"))
              and a["e"] is None and a["d_end"] is None)
        check("v2.6 C31 c1: the other sizes keep their ends (a040 a026, ind a248)", docc["ends2"]["nine"]["a040"]["labels"]["ends2_s1_e26"]["end_roll"] == "a026" and docc["ends2"]["nine"]["ind"]["labels"]["ends2_s1_e26"]["end_roll"] == "a248")
    rc2 = os.path.join(tmp, "v26_c1b")
    _link_copy(base, rc2)
    _edit_part(rc2, "ends2_s1_nine", _nan_at("a080/px/ends2_s1_e26", 5, 5))
    docd = fixture_run("v2.6 C31 c1b (NaN in the rollout of one label of a080: only the L of the rollout of that label is NaN)", rc2, 1)
    if docd is not None:
        a, a0 = docd["ends2"]["nine"]["a080"]["labels"], doc0["ends2"]["nine"]["a080"]["labels"]
        check("v2.6 C31 c1b: end_roll of the label is a248 (the complete fixture has a026 there: L = -0.2 at an even epoch), its end_one is that of the complete fixture, the other labels are as in the complete fixture",
              a0["ends2_s1_e26"]["end_roll"] == "a026" and a["ends2_s1_e26"]["end_roll"] == "a248" and a["ends2_s1_e26"]["end_one"] == a0["ends2_s1_e26"]["end_one"] and a["ends2_s1_e26"]["u_end_roll"]["value"] is None
              and all(a[l]["end_roll"] == a0[l]["end_roll"] and a[l]["end_one"] == a0[l]["end_one"] for l in a if l != "ends2_s1_e26"), json.dumps([a["ends2_s1_e26"]["end_roll"], a0["ends2_s1_e26"]["end_roll"], a["ends2_s1_e26"]["end_one"]]))
    # ---- C32 (spec 1.3, 11.4): pairs_frame0.json
    check("v2.6 C32 without a file: decoded_frame0_difference is null in every size of delta0 and inputs.frame0_json is {file null, sha256 null}", all(v["decoded_frame0_difference"] is None for v in d0_base.values()) and doc0["inputs"]["frame0_json"] == {"file": None, "sha256": None}
          and list(d0_base) == ["a020", "a010", "a300", "a026", "ind", "a248"], str(doc0["inputs"].get("frame0_json")))
    rf = os.path.join(tmp, "v26_frame0")
    _link_copy(base, rf)

    def entry(mx, mn):
        return {"n1_split": "n1_split_x", "n3_split": "n3_split_x", "n_pairs": len(mx), "max_abs_diff": mx, "mean_abs_diff": mn}
    f0 = {"made_by": "selftest", "root": "none", "pairs": {"a020": entry([3, 7, 5, 4], [0.5, 1.5, 1.0, 0.0]), "a026": entry([255], [12.5]), "a010": entry([1, 2, 3], [0.5, 0.5]), "ind": entry([], []), "a248": entry([1, 2], [0.5, float("nan")]),
                                "a015": entry([9, 9], [9.0, 9.0]), "a999": entry([1], [1.0])}}
    f0_path = f"{rf}/values/pairs_frame0.json"
    with open(f0_path, "w") as f:
        json.dump(f0, f)
    docf = fixture_run("v2.6 C32 (values/pairs_frame0.json with seven entries)", rf, 0)
    if docf is not None:
        df = docf["conditions"]["delta0"]
        want = {"a020": {"n_pairs": 4, "max_of_max": 7.0, "mean_of_max": 4.75, "mean_of_mean": 0.75, "max_of_mean": 1.5}, "a026": {"n_pairs": 1, "max_of_max": 255.0, "mean_of_max": 255.0, "mean_of_mean": 12.5, "max_of_mean": 12.5},
                "a010": None, "a300": None, "ind": None, "a248": None}
        got = {s: df[s]["decoded_frame0_difference"] for s in df}
        check("v2.6 C32: the five values of a size are n_pairs, max of the maxima, mean of the maxima, mean of the means and max of the means (a020 and a026); a size whose lists differ in length (a010), are empty (ind) or hold NaN (a248), and a size that is not in the file (a300) are null",
              got == want and all(isinstance(got[s]["n_pairs"], int) and not isinstance(got[s]["n_pairs"], bool) and all(isinstance(got[s][k], float) for k in ("max_of_max", "mean_of_max", "mean_of_mean", "max_of_mean")) for s in ("a020", "a026")), json.dumps(got)[:400])
        check("v2.6 C32: a size of the file that is not a size of delta0 (a015 is a rung without n3, a999) is not used", "a015" not in df and "a999" not in df and list(df) == list(d0_base))
        check("v2.6 C32: the key order of the cell is n_pairs, max_of_max, mean_of_max, mean_of_mean, max_of_mean", list(df["a020"]["decoded_frame0_difference"]) == ["n_pairs", "max_of_max", "mean_of_max", "mean_of_mean", "max_of_mean"])
        check("v2.6 C32: inputs.frame0_json is the base name and the sha256 of the file", docf["inputs"]["frame0_json"] == {"file": "pairs_frame0.json", "sha256": sha256_file(f0_path)}, str(docf["inputs"]["frame0_json"]))
        check("v2.6 C32: nothing else of the document changes (every other cell of delta0, rows, classes, hypotheses, ends2 and the checks are those of the run without the file)",
              all({k: v for k, v in df[s].items() if k != "decoded_frame0_difference"} == {k: v for k, v in d0_base[s].items() if k != "decoded_frame0_difference"} for s in df) and docf["rows"] == doc0["rows"] and docf["hypotheses"] == doc0["hypotheses"]
              and docf["ends2"] == doc0["ends2"] and docf["checks"] == doc0["checks"] and docf["classes"] == doc0["classes"])
        check_schema(check, "v2.6 C32", docf)
        report_ok("v2.6 C32", rf)
    f0b = {"made_by": "selftest", "root": "none", "pairs": {"a020": entry([9], [1.0])}}
    os.makedirs(f"{rf}/other")
    with open(f"{rf}/other/f0.json", "w") as f:
        json.dump(f0b, f)
    rc, lines, err = _call_main(_main_argv(rf, "--frame0_json", f"{rf}/other/f0.json"))
    try:
        dm = json.load(open(f"{rf}/values/law.json"))
    except Exception as e:
        dm = None
        check("v2.6 C32 --frame0_json: law.json can be read", False, repr(e))
    if dm is not None:
        df = dm["conditions"]["delta0"]
        check("v2.6 C32 --frame0_json: the file of the option is used, not <values_dir>/pairs_frame0.json: a020 has 1 pair (9, 9, 1, 1), a026 is null, inputs.frame0_json.file is f0.json", rc in (0, 1) and df["a020"]["decoded_frame0_difference"] == {"n_pairs": 1, "max_of_max": 9.0, "mean_of_max": 9.0, "mean_of_mean": 1.0, "max_of_mean": 1.0}
              and df["a026"]["decoded_frame0_difference"] is None and dm["inputs"]["frame0_json"] == {"file": "f0.json", "sha256": sha256_file(f"{rf}/other/f0.json")}, json.dumps(dm["inputs"]["frame0_json"]))
    for tag, text in (("truncated", '{"made_by": "selftest", "pairs": {"a020": {"max_abs_diff": [1, 2'), ("json list", "[1, 2, 3]")):
        bad = f"{rf}/other/bad.json"
        with open(bad, "w") as f:
            f.write(text)
        vfresh = os.path.join(tmp, "v26_f0_bad_values")
        shutil.rmtree(vfresh, ignore_errors=True)
        rc, lines, err = _call_main(_main_argv(rf, "--frame0_json", bad, values=vfresh))
        check(f"v2.6 C32: a {tag} frame0 json is an input error: exit code 2, a short message on stderr, nothing is written", rc == 2 and "input error" in err and "Traceback" not in err and not os.path.exists(vfresh), f"rc {rc}, {err[:150]}")
    # ---- C33 (spec 0): the device fields of law_run.json and the NOTE line
    rd = os.path.join(tmp, "v26_device")
    _link_copy(base, rd)
    saved_env = {k: os.environ.get(k) for k in ("CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS")}
    torch_before = sys.modules.get("torch")  # put back as it was when the check is done (a real torch module too, v2.7)
    runs, laws = [], []
    try:
        for env, torch_in in ((("", "2"), True), ((None, None), False)):
            for k, v in zip(("CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS"), env):
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
            if torch_in:
                sys.modules["torch"] = types.ModuleType("torch")
            else:
                sys.modules.pop("torch", None)
            _run_root(rd)
            runs.append(json.load(open(f"{rd}/values/law_run.json")))
            laws.append(open(f"{rd}/values/law.json", "rb").read())
    finally:
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        if torch_before is None:
            sys.modules.pop("torch", None)
        else:
            sys.modules["torch"] = torch_before
    dev = lambda r: [r.get("device"), r.get("torch_imported"), r.get("cuda_visible_devices"), r.get("omp_num_threads")]
    check("v2.6 C33 law_run.json: device is cpu, torch_imported tells whether torch is in sys.modules at the end (true with a module torch present, false without), cuda_visible_devices and omp_num_threads are the values of the environment variables (an empty string is a string) and null when they are not set",
          dev(runs[0]) == ["cpu", True, "", "2"] and dev(runs[1]) == ["cpu", False, None, None], f"{dev(runs[0])} {dev(runs[1])}")
    check("v2.6 C33: law.json does not depend on the device fields (the two runs with other environment variables give the same law.json byte for byte)", laws[0] == laws[1])
    rn = os.path.join(tmp, "v26_note")
    LS.build(rn, "mixed", seed=5, rungs="a020,a010,a300", n3="a020,a300", full_keys=False)
    rc, lines, err = _call_main(_main_argv(rn))
    check("v2.6 C33 NOTE: only pairs_frame0.json is missing (the frame0 file of the default place): one NOTE line, before the summary line, with the exact text of spec 0",
          lines[:1] == ["NOTE: input not found: pairs_frame0.json; the cells that need them are null"] and lines[1].startswith("analyze_law: ") and sum(1 for l in lines if l.startswith("NOTE")) == 1 and rc in (0, 1), str(lines[:2])[:300])
    with open(f"{rn}/values/pairs_frame0.json", "w") as f:
        json.dump(f0, f)
    rc, lines, err = _call_main(_main_argv(rn))
    check("v2.6 C33 NOTE: nothing is missing (stage0.json, rungs.json and s1.json exist): no NOTE line, the first line is the summary", not any(l.startswith("NOTE") for l in lines) and lines[0].startswith("analyze_law: "), str(lines[:2])[:300])
    os.remove(f"{rn}/eval/check/complete_law.json")
    for fn in ("vl4.json", "vl4_gpu1.json"):
        os.remove(f"{rn}/vl4/{fn}")
    for sd in (1, 2):
        os.remove(f"{rn}/train/place_ends2_s{sd}.json")
    shutil.rmtree(f"{rn}/values")
    rc, lines, err = _call_main(_main_argv(rn, "--longer_json", f"{rn}/my_longer.json", "--frame0_json", f"{rn}/f.json"))
    os.remove(f"{rn}/longer.json")
    rc2, lines2, err2 = _call_main(_main_argv(rn, "--complete_json", f"{rn}/c.json"))
    check("v2.6 C33 NOTE: the names are the base names of the files that were looked for and not found, in the order longer_json, vl4.json, vl4_gpu1.json, place_ends2_s1.json, place_ends2_s2.json, complete_json, frame0_json, joined with a comma and a space; stage0.json, rungs.json and s1.json (also missing) are not named",
          lines[0] == "NOTE: input not found: my_longer.json, vl4.json, vl4_gpu1.json, place_ends2_s1.json, place_ends2_s2.json, complete_law.json, f.json; the cells that need them are null"
          and lines2[0] == "NOTE: input not found: longer.json, vl4.json, vl4_gpu1.json, place_ends2_s1.json, place_ends2_s2.json, c.json, pairs_frame0.json; the cells that need them are null" and lines[1].startswith("analyze_law: "), f"{lines[:2]} {lines2[:1]}"[:500])
    check("v2.6 C33 NOTE: the exit code and the json are not changed by the missing files (the exit code is that of the checks: 0 or 1, never 2)", rc in (0, 1) and rc2 in (0, 1) and os.path.exists(f"{rn}/values/law.json"), f"{rc} {rc2}")
    check("v2.6 C33 not_found_note: a list of names gives the line of spec 0, an empty list gives None", not_found_note(["a.json", "b.json"]) == "NOTE: input not found: a.json, b.json; the cells that need them are null" and not_found_note([]) is None)
    # ---- A-8: the .tmp file of a write that failed is removed
    rt = os.path.join(tmp, "v26_tmpfiles")
    os.makedirs(f"{rt}/d")
    ok = False
    try:
        atomic_write(f"{rt}/d", "text")
    except OSError:
        ok = True
    atomic_write(f"{rt}/f.txt", "x")
    check("A-8 atomic_write: a move that fails (the target is a folder) raises the error and removes the .tmp file of this call; a write that works leaves no .tmp file", ok and not os.path.exists(f"{rt}/d.tmp") and open(f"{rt}/f.txt").read() == "x" and not os.path.exists(f"{rt}/f.txt.tmp"))
    ro = os.path.join(tmp, "v26_tmp_run")
    _link_copy(base, ro)
    shutil.rmtree(f"{ro}/out")
    os.makedirs(f"{ro}/out/tables_law.md")
    rc, lines, err = _call_main(_main_argv(ro))
    check("A-8 a run whose tables_law.md cannot be written (a folder is in the way): law.json and law_run.json are written, the message goes to stderr, the exit code is that of the checks, and no .tmp file is left in values or out",
          rc == 0 and os.path.exists(f"{ro}/values/law.json") and "tables not made" in err and not any(f.endswith(".tmp") for d in (f"{ro}/values", f"{ro}/out") for f in os.listdir(d)), f"rc {rc}, {sorted(os.listdir(f'{ro}/out'))}, {sorted(os.listdir(f'{ro}/values'))}")
    # ---- A2: V-neg is decided by the point value, not by the lower end of the band
    third = 1.0 / 3.0
    sc = LS.make_scenario("v-neg", 70)
    base_roll = sc["roll"]
    sc["roll"] = lambda arm, cond, size, sd, ep: (third - 0.012) if arm == "ind" else base_roll(arm, cond, size, sd, ep)
    rv = os.path.join(tmp, "v26_vneg_spread")
    LS.build(rv, sc, seed=70, real="noisy", spread=0.5, rungs="a020,a010,a300", n3="a020,a300", full_keys=False)
    docv = fixture_run("v2.6 A2 (ind only u 1/3 - 0.012 with a per-episode spread of 0.5)", rv, 0)
    if docv is not None:
        u = docv["vneg"]["a010"]["u_ind"]
        check("v2.6 A2 fixture: at a010 the point value of u_ind is above 1/3 and the lower end of its band is below 1/3", u["value"] is not None and u["lo"] is not None and u["lo"] < third < u["value"], json.dumps(u))
        check("v2.6 A2: V-neg decides with the point value: a010 passes (pass true, used) although the lower end of the band is below 1/3", docv["vneg"]["a010"]["pass"] is True and "a010" in docv["hypotheses"]["sides"]["small"]["used_rungs"], json.dumps(docv["vneg"]["a010"]["pass"]))
    # ---- A3: episodes_100_each_size when the arrays and kf have 99 rows and names has 100
    rn99 = os.path.join(tmp, "v26_n99_names100")
    LS.build(rn99, "mixed", seed=60, real="noisy", rungs="a020,a010,a300", n3="a020,a300", full_keys=False)
    for fn in sorted(os.listdir(f"{rn99}/eval")):
        if fn.startswith("part_") and fn.endswith(".npz"):
            _edit_part(rn99, fn[5:-4], lambda d: [d.__setitem__(k, d[k][:99]) for k in [k for k in d if k.startswith("a010/") and not k.endswith("/names")]])
    doc9 = fixture_run("v2.6 A3 (the arrays and kf of a010 have 99 rows in every part, names has 100)", rn99, 1)
    if doc9 is not None:
        check("v2.6 A3: episodes_100_each_size is false (99 episodes, 100 names) and it is the only check that fails", doc9["checks"]["episodes_100_each_size"]["pass"] is False and "a010: 99 episodes, 100 names" in doc9["checks"]["episodes_100_each_size"]["detail"] and _failed(doc9) == ["episodes_100_each_size"], str(_failed(doc9)))
    # ---- A4: NaN in the Real of the end a248 of kind old (the nine part of ends2) fails reference_lookups_complete
    rl = os.path.join(tmp, "v26_nan_old_a248")
    LS.build(rl, "zero", real="const", full_keys=False)
    for n in ("ends2_s1_nine", "ends2_s2_nine"):
        _edit_part(rl, n, _nan_at("a248/px/real", 2, 4))
    docl = fixture_run("v2.6 A4 (NaN in px/real of a248 in both nine parts, kind old)", rl, 1)
    if docl is not None:
        c = docl["checks"]["reference_lookups_complete"]
        check("v2.6 A4: reference_lookups_complete is false and its detail names the ends2 lookups of a248 (kind old); with px_finite_used_steps and class_inputs_finite these are the checks that fail",
              c["pass"] is False and "ends2.nine." in c["detail"] and "R of a248 (kind old)" in c["detail"] and _failed(docl) == ["class_inputs_finite", "px_finite_used_steps", "reference_lookups_complete"], f"{c} {_failed(docl)}")
    # ---- A5: leaves outside the scope of the recompute: inputs.parts.<name>.start_step, rungs.candidates.<c>.in_final, n3_in_final, n3_dropped_by_s1
    st = {n: p["start_step"] for n, p in doc0["inputs"]["parts"].items()}
    check("v2.6 A5 inputs.parts.<name>.start_step: 4 for ln1s4 and bn1s4, 0 for the other parts of eval3 (ln1, ln3, bn1, bn3), 0 for the nine parts (the start step of the condition: spec 1.1 and 14.4 A5, not null)",
          all(v == 4 for n, v in st.items() if n.endswith("_ln1s4") or n.endswith("_bn1s4")) and all(v == 0 for n, v in st.items() if n.split("_")[2] in ("ln1", "ln3", "bn1", "bn3")) and all(v == 0 and v is not None and not isinstance(v, bool) for n, v in st.items() if n.endswith("_nine"))
          and sum(1 for v in st.values() if v == 4) == 4 and len(st) == 23, json.dumps(st)[:300])
    final0, n30 = doc0["rungs"]["final"], doc0["rungs"]["n3"]
    cands = doc0["rungs"]["candidates"]
    check("v2.6 A5 rungs.candidates.<c>.in_final is whether c is in rungs.final and n3_in_final whether c is in rungs.n3, for the eight candidates (a015, a350 and a500 are final rungs without n3)",
          all(cands[c]["in_final"] is (c in final0) and cands[c]["n3_in_final"] is (c in n30) for c in CANDIDATES) and set(final0) - set(n30) >= {"a015", "a350", "a500"} and [c for c in CANDIDATES if cands[c]["in_final"]] == [c for c in CANDIDATES if c in final0], json.dumps({c: [v["in_final"], v["n3_in_final"]] for c, v in cands.items()}))
    rs = os.path.join(tmp, "v26_s1_n3_split")
    LS.build(rs, "s1_drop", seed=63, real="noisy", full_keys=False)
    with open(f"{rs}/values/s1.json") as f:
        s1 = json.load(f)
    sp = json.loads(json.dumps(s1["sizes_detail"]["a020"]["splits"]["n3"]))
    sp["s0f"]["pass"] = False
    s1["sizes_detail"]["a015"]["splits"]["n3"] = sp
    atomic_write(f"{rs}/values/s1.json", json.dumps(s1, indent=1))
    docs1 = fixture_run("v2.6 A5 (S1 dropped a015 and its n3 split is in s1.json, so a015 has an n3 split and no entry in n3_usable_after_s1)", rs, 0)
    if docs1 is not None:
        c = docs1["rungs"]["candidates"]
        check("v2.6 A5 rungs.candidates.a015: n3_dropped_by_s1 is true (S1 checked the n3 split and did not list it as usable), and false for the candidates that were not dropped; dropped_by_s1 is true for a015 only",
              c["a015"]["n3_dropped_by_s1"] is True and c["a015"]["dropped_by_s1"] is True and all(c[k]["n3_dropped_by_s1"] is False for k in c if k != "a015") and [k for k in c if c[k]["dropped_by_s1"]] == ["a015"], json.dumps({k: [v["dropped_by_s1"], v["n3_dropped_by_s1"]] for k, v in c.items()}))
# ---- v2.6 selftest block end


def rederive_h(doc):
    """the conditions of spec 9 and 10.3 (v2.1) from the numbers of the document by plain loops: a second reading of which rungs and sides feed which condition. -> {name: (true condition, false condition)}"""
    third = 1.0 / 3.0
    final, n3 = doc["rungs"]["final"], doc["rungs"]["n3"]
    al, e2 = doc["rows"]["all9"]["ln1"], doc["ends2"]
    d = {r: al[r]["d"] for r in final}
    gp = lambda r, k: al[r]["seeds"][str(k)]["g_roll"]["value"]
    e1 = lambda r, k: al[r]["seeds"][str(k)]["E1"]["value"]
    cls = lambda cond, r: doc["classes"][cond][r]["roll"]["class"]
    side_rungs = {"small": doc["rungs"]["small"], "large": doc["rungs"]["large"]}
    used = {}
    for side, rungs in side_rungs.items():
        u = [r for r in rungs if doc["vneg"][r]["u_ind"]["value"] is not None and doc["vneg"][r]["u_ind"]["value"] > third]
        used[side] = (u, max(u, key=lambda r: d[r]) if u else None, min(u, key=lambda r: d[r]) if u else None)
    out = {}
    parts = []
    for side, (u, far, near) in used.items():
        if u:
            has_n3 = far in n3
            parts.append((cls("ln1", far) == "kept" and (not has_n3 or cls("ln3", far) == "kept") and cls("ln1s4", far) == "kept", cls("ln1", far) in ("partial", "clamped")))
    law_t = len(parts) >= 1 and all(t for t, f in parts)
    out["h_law"] = (law_t, any(f for t, f in parts))
    cls_v = lambda r: doc["classes_variant_d_n1"]["ln3"][r]["roll"]["class"]  # C16: the class of ln3 from the variant u
    parts_v = []
    for side, (u, far, near) in used.items():
        if u:
            has_n3 = far in n3
            parts_v.append((cls("ln1", far) == "kept" and (not has_n3 or cls_v(far) == "kept") and cls("ln1s4", far) == "kept", cls("ln1", far) in ("partial", "clamped")))
    out["h_law.variant"] = (len(parts_v) >= 1 and all(t for t, f in parts_v), any(f for t, f in parts_v))
    rs = [(far, near) for (u, far, near) in used.values() if len(u) >= 2]
    out["h_range"] = (len(rs) >= 1 and all(all(gp(f_, k) - gp(n_, k) >= 0.10 for k in (1, 2)) and cls("ln1", f_) in ("partial", "clamped") for f_, n_ in rs),
                      law_t or (len(rs) >= 1 and all(all(gp(f_, k) - gp(n_, k) <= 0 for k in (1, 2)) for f_, n_ in rs)))
    motion = lambda rungs: (len(rungs) >= 1 and all(all(e1(r, k) <= 0.80 for k in (1, 2)) for r in rungs), any(all(e1(r, k) >= 1.0 for k in (1, 2)) for r in rungs))
    out["h_motion"] = motion(final)
    out["h_motion.variant"] = motion([r for side in ("small", "large") for r in used[side][0]])
    dg = lambda r, k: e2["delta_g"][r]["seeds"][str(k)]["value"]
    e3 = lambda fars: (len(fars) >= 1 and all(all(abs(dg(r, k)) <= 0.10 for k in (1, 2)) for r in fars), any(all(abs(dg(r, k)) >= 0.20 for k in (1, 2)) for r in fars))
    out["h_e3"] = e3([used[side][1] for side in ("small", "large") if used[side][0]])
    out["h_e3.variant"] = e3([max(side_rungs[side], key=lambda r: d[r]) for side in ("small", "large") if side_rungs[side]])
    k7 = {s_: e2["nine"][s_]["class_roll"]["class"] for s_ in S_IN}
    out["h_e1"] = (all(c == "kept" for c in k7.values()), sum(1 for s_ in MIDDLE5 if k7[s_] in ("toward", "away")) >= 2)
    uu = {s_: [e2["nine"][s_]["seeds"][str(k)]["u_end_roll"]["value"] for k in (1, 2)] for s_ in MIDDLE5}
    out["h_e2"] = (sum(1 for v in uu.values() if all(x >= third for x in v)) >= 2, all(any(x < third for x in v) for v in uu.values()))
    return out


SCHEMA = {
    "top": ["made_by", "script", "script_sha256", "spec_sha256", "config", "inputs", "rungs", "reference", "rows", "classes", "classes_variant_d_n1", "vneg", "vtrained", "conditions", "hypotheses", "ends2", "training_place", "checks", "checks_pass"],
    "row0": ["area", "side", "edge", "inside_range", "sgn", "d", "R_s", "R_edge", "R_edge_kind", "real", "enc_dec", "copy", "labels", "seeds", "arm"],
    "row0v": ["area", "side", "edge", "inside_range", "sgn", "d", "R_s", "R_edge", "R_edge_kind", "real", "enc_dec", "copy", "labels", "seeds", "arm", "variant_d_n1"],
    "variant": ["d", "labels", "seeds", "arm"], "variant_cell": ["u_roll", "u_one"],
    "row4": ["area", "side", "edge", "inside_range", "sgn", "d4", "R4_s", "R4_edge", "R4_edge_kind", "real", "enc_dec", "copy", "copy_from0", "labels", "seeds", "arm"],
    "M0": ["P_roll", "PE_roll", "P_1", "PE_1", "E1", "g_roll", "g_one", "u_roll", "u_one", "drift_slope", "g_roll_first8", "g_roll_5to12", "P_k", "g_k"],
    "M4": ["P_roll", "PE_roll", "g_roll", "u_roll", "drift_slope", "P_k", "g_k"],
    "real0": ["P_roll", "P_1", "E1", "g", "u"], "real4": ["P_roll", "g", "u"], "encdec0": ["P_roll", "P_1", "P_k"], "encdec4": ["P_roll", "P_k"], "copy0": ["P_k", "E1"], "copy4": ["P_k"],
    "C": ["class", "labels", "values", "seed_bands", "all_finite", "all_le_third", "bands_hi_le_third", "all_ge_two_thirds", "bands_lo_ge_two_thirds", "all_in_middle", "bands_in_middle"],
    "CE": ["class", "labels", "values", "seed_bands", "all_finite", "all_abs_le_third", "bands_in_pm_third", "all_ge_third", "bands_lo_ge_third", "all_le_minus_third", "bands_hi_le_minus_third"],
    "S": ["rungs", "vneg_pass", "used_rungs", "used", "range_side", "d_ln1", "farthest", "nearest"],
    "h_law": ["mark", "used_sides", "per_side", "true_condition", "false_condition", "variant_d_n1"], "h_law_variant": ["mark", "per_side", "true_condition", "false_condition"],
    "h_law_side": ["farthest", "class_ln1", "has_n3", "class_ln3", "class_ln1s4", "true_part", "false_part"],
    "ve3_size": ["labels", "seeds"], "ve3_cell": ["P_1", "P_roll", "E1"],
    "h_range": ["mark", "range_sides", "per_side", "h_law_true_condition", "true_condition", "false_condition"],
    "h_range_side": ["far", "near", "g_far", "g_near", "diff", "both_diff_ge_gap", "both_diff_le_zero", "far_class_ln1", "far_class_partial_or_clamped"],
    "h_motion": ["mark", "per_rung", "true_condition", "false_condition", "variant_vneg_pass_rungs_only"], "h_motion_rung": ["e1_seed", "both_le_e1_true", "both_ge_e1_false"], "h_motion_variant": ["mark", "per_rung", "true_condition", "false_condition"],
    "ends2": ["nine", "delta_e1", "delta_g", "ve3", "h_e1", "h_e2", "h_e3"],
    "nine": ["e", "d_end", "d_end_to_a026", "d_end_to_a248", "real", "enc_dec", "copy", "labels", "seeds", "epoch15", "class_roll", "class_one"],
    "EM": ["P_roll", "PE_roll", "P_1", "PE_1", "E1", "L_roll", "L_one", "g_end_roll", "u_end_roll", "g_end_one", "u_end_one"], "EM_label": ["P_roll", "PE_roll", "P_1", "PE_1", "E1", "L_roll", "L_one", "g_end_roll", "u_end_roll", "g_end_one", "u_end_one", "end_roll", "end_one"],
    "delta_g": ["seeds", "eval_gpu", "vl4_largest_abs_diff"], "delta_e1": ["seeds", "epoch15", "reference_trained"],
    "h_e1": ["mark", "classes_roll", "n_middle_toward_or_away", "true_condition", "false_condition"], "h_e2": ["mark", "u_end_roll_seed", "n_middle_both_ge_third", "all_middle_have_a_seed_lt_third", "true_condition", "false_condition"],
    "h_e3": ["mark", "used_sides", "per_side", "true_condition", "false_condition", "variant_all_final_rungs"], "h_e3_side": ["farthest", "dg", "both_abs_le_true", "both_abs_ge_false"], "h_e3_variant": ["mark", "used_sides", "per_side", "true_condition", "false_condition"],
    "delta0": ["delta0", "mean_abs_delta0", "abs_mean_delta0", "n3_minus_n1_arm", "n_valid_pairs", "flag_mean_abs", "flag_abs_mean", "recon_parts", "decoded_frame0_difference"],
    "frame0": ["n_pairs", "max_of_max", "mean_of_max", "mean_of_mean", "max_of_mean"],
    "band": ["value", "lo", "hi", "nan_draws"],
}


def check_schema(check, label, doc):
    """the key lists of spec 11 (names and order) in a document, and the types of the leaves of a band"""
    bad = []

    def keys(name, d, where):
        if list(d) != SCHEMA[name]:
            bad.append(f"{where}: {list(d)} instead of {SCHEMA[name]}")
    keys("top", doc, "top")
    for arm, conds in doc["rows"].items():
        for cond, sizes in conds.items():
            for size, row in sizes.items():
                st = 4 if cond in ("ln1s4", "bn1s4") else 0
                w = f"rows.{arm}.{cond}.{size}"
                has_variant = arm == "all9" and cond in ("ln3", "bn3")
                keys("row4" if st == 4 else ("row0v" if has_variant else "row0"), row, w)
                if has_variant:  # C16: the variant_d_n1 of an n3 row
                    v = row["variant_d_n1"]
                    keys("variant", v, w + ".variant_d_n1")
                    for lab, cell in v["labels"].items():
                        keys("variant_cell", cell, f"{w}.variant_d_n1.labels.{lab}")
                    for sd, cell in v["seeds"].items():
                        keys("variant_cell", cell, f"{w}.variant_d_n1.seeds.{sd}")
                    keys("variant_cell", v["arm"], w + ".variant_d_n1.arm")
                    keys("band", v["arm"]["u_roll"], w + ".variant_d_n1.band")
                keys("real4" if st == 4 else "real0", row["real"], w + ".real")
                keys("encdec4" if st == 4 else "encdec0", row["enc_dec"], w + ".enc_dec")
                keys("copy4" if st == 4 else "copy0", row["copy"], w + ".copy")
                for lab, M in row["labels"].items():
                    keys("M4" if st == 4 else "M0", M, f"{w}.labels.{lab}")
                for sd, M in row["seeds"].items():
                    keys("M4" if st == 4 else "M0", {k: v for k, v in M.items() if k != "epochs"}, f"{w}.seeds.{sd}")
                keys("M4" if st == 4 else "M0", {k: v for k, v in row["arm"].items() if k != "seeds"}, w + ".arm")
                for b in (row["arm"]["u_roll"], row["arm"]["P_k"][next(iter(row["arm"]["P_k"]))]):
                    keys("band", b, w + ".band")
    for cond, sizes in doc["classes"].items():
        for size, c in sizes.items():
            for key, cb in c.items():
                keys("C", cb, f"classes.{cond}.{size}.{key}")
    if list(doc["classes_variant_d_n1"]) != ["ln3"] or list(doc["classes_variant_d_n1"]["ln3"]) != list(doc["classes"]["ln3"]):
        bad.append(f"classes_variant_d_n1: {list(doc['classes_variant_d_n1'])} {list(doc['classes_variant_d_n1'].get('ln3', {}))} instead of ln3 with the rungs of classes.ln3")
    for size, c in doc["classes_variant_d_n1"]["ln3"].items():
        if list(c) != ["roll", "one"]:
            bad.append(f"classes_variant_d_n1.ln3.{size}: {list(c)} instead of ['roll', 'one']")
        for key, cb in c.items():
            keys("C", cb, f"classes_variant_d_n1.ln3.{size}.{key}")
    for side, v in doc["hypotheses"]["sides"].items():
        keys("S", v, f"hypotheses.sides.{side}")
    h = doc["hypotheses"]
    keys("h_law", h["h_law"], "h_law")
    for side, v in h["h_law"]["per_side"].items():
        keys("h_law_side", v, f"h_law.{side}")
    keys("h_law_variant", h["h_law"]["variant_d_n1"], "h_law.variant_d_n1")
    for side, v in h["h_law"]["variant_d_n1"]["per_side"].items():
        keys("h_law_side", v, f"h_law.variant_d_n1.{side}")
    keys("h_range", h["h_range"], "h_range")
    for side, v in h["h_range"]["per_side"].items():
        keys("h_range_side", v, f"h_range.{side}")
    keys("h_motion", h["h_motion"], "h_motion")
    for r, v in h["h_motion"]["per_rung"].items():
        keys("h_motion_rung", v, f"h_motion.{r}")
    keys("h_motion_variant", h["h_motion"]["variant_vneg_pass_rungs_only"], "h_motion.variant")
    e = doc["ends2"]
    keys("ends2", e, "ends2")
    for size, n in e["nine"].items():
        keys("nine", n, f"ends2.nine.{size}")
        for lab, M in n["labels"].items():
            keys("EM_label", M, f"ends2.nine.{size}.labels.{lab}")
        for sd, M in n["seeds"].items():
            keys("EM", {k: v for k, v in M.items() if k != "epochs"}, f"ends2.nine.{size}.seeds.{sd}")
        for sd, M in n["epoch15"].items():
            keys("EM", M, f"ends2.nine.{size}.epoch15.{sd}")
        keys("CE", n["class_roll"], f"ends2.nine.{size}.class_roll")
        keys("CE", n["class_one"], f"ends2.nine.{size}.class_one")
    for r, v in e["delta_g"].items():
        keys("delta_g", v, f"ends2.delta_g.{r}")
    for sz, v in e["delta_e1"].items():
        keys("delta_e1", v, f"ends2.delta_e1.{sz}")
    keys("h_e1", e["h_e1"], "h_e1")
    keys("h_e2", e["h_e2"], "h_e2")
    if list(e["h_e2"]["u_end_roll_seed"]) != MIDDLE5:  # spec 10.1: the five middle sizes only
        bad.append(f"h_e2.u_end_roll_seed: {list(e['h_e2']['u_end_roll_seed'])} instead of {MIDDLE5}")
    if list(e["ve3"]) != ["a026", "a248"]:
        bad.append(f"ve3: {list(e['ve3'])} instead of ['a026', 'a248']")
    labs12 = [f"ends2_s{sd}_e{ep}" for sd in SEEDS["ends2"] for ep in plan_epochs("ends2", "nine")]
    for size, v in e["ve3"].items():  # spec 10.1: 12 labels, and seeds with P_1, P_roll, E1 only (no epochs key)
        keys("ve3_size", v, f"ve3.{size}")
        if list(v["labels"]) != labs12:
            bad.append(f"ve3.{size}.labels: {list(v['labels'])} instead of {labs12}")
        for lab, cell in v["labels"].items():
            keys("ve3_cell", cell, f"ve3.{size}.labels.{lab}")
        if list(v["seeds"]) != ["1", "2"]:
            bad.append(f"ve3.{size}.seeds: {list(v['seeds'])} instead of ['1', '2']")
        for sd, cell in v["seeds"].items():
            keys("ve3_cell", cell, f"ve3.{size}.seeds.{sd}")
    keys("h_e3", e["h_e3"], "h_e3")
    keys("h_e3_variant", e["h_e3"]["variant_all_final_rungs"], "h_e3.variant")
    for side, v in e["h_e3"]["per_side"].items():
        keys("h_e3_side", v, f"h_e3.{side}")
    for sz, v in doc["conditions"]["delta0"].items():
        keys("delta0", v, f"conditions.delta0.{sz}")
        if v["decoded_frame0_difference"] is not None:
            keys("frame0", v["decoded_frame0_difference"], f"conditions.delta0.{sz}.decoded_frame0_difference")
    check(f"{label}: the keys of the document are those of spec 11 (names and order: rows, M, classes, hypotheses, ends2, conditions)", not bad, "; ".join(bad[:3]))
    types_ok = all(isinstance(b["nan_draws"], int) and not isinstance(b["nan_draws"], bool) for b in [doc["rows"]["all9"]["ln1"][doc["rungs"]["final"][0]]["arm"]["P_roll"]]) and isinstance(doc["config"]["draws"], int) and isinstance(doc["config"]["thresholds"]["third"], float) \
        and all(isinstance(r["sgn"], int) for conds in doc["rows"].values() for sizes in conds.values() for r in sizes.values()) and doc["checks_pass"] in (True, False)
    check(f"{label}: the types: nan_draws, draws and sgn are integers, the thresholds are floats", types_ok)


def check_h_wiring(check, label, doc):
    got = {"h_law": doc["hypotheses"]["h_law"], "h_law.variant": doc["hypotheses"]["h_law"]["variant_d_n1"], "h_range": doc["hypotheses"]["h_range"], "h_motion": doc["hypotheses"]["h_motion"], "h_motion.variant": doc["hypotheses"]["h_motion"]["variant_vneg_pass_rungs_only"],
           "h_e1": doc["ends2"]["h_e1"], "h_e2": doc["ends2"]["h_e2"], "h_e3": doc["ends2"]["h_e3"], "h_e3.variant": doc["ends2"]["h_e3"]["variant_all_final_rungs"]}
    want = rederive_h(doc)
    bad = [k for k in want if (got[k]["true_condition"], got[k]["false_condition"]) != want[k] or got[k]["mark"] != mark_of(*want[k])]
    check(f"{label}: the true and false conditions and the marks of H-law, H-range, H-motion (and variant), H-E1, H-E2, H-E3 (and variant) are those of a second reading of the numbers", not bad, f"{bad}: {[(k, (got[k]['true_condition'], got[k]['false_condition']), want[k]) for k in bad[:2]]}")


def _rewrite_json(path, fn):
    """change a json file by writing a new file over the name (the hard-linked original is not touched)"""
    d = json.load(open(path))
    fn(d)
    atomic_write(path, json.dumps(d))


def selftest(tmp_dir=None, keep=False):
    n_ok, n_all = 0, 0
    t0 = time.time()

    def check(name, cond, detail=""):
        nonlocal n_ok, n_all
        n_all += 1
        n_ok += int(bool(cond))
        print(f"{'ok  ' if cond else 'FAIL'} {name}" + (f": {detail}" if (not cond and detail) else ""), flush=True)
    import shutil
    base = tmp_dir or SELFTEST_TMP
    os.makedirs(base, exist_ok=True)
    tmp = os.path.join(base, f"run_{os.getpid()}")
    os.makedirs(tmp)
    try:
        with OpenGuard([REAL_VALUES_DIR]) as guard, _NoLawEnv():
            _selftest_pure(check)
            _selftest_synth(check, tmp)
            _selftest_variant(check, tmp)
            _selftest_v24(check, tmp)
            _selftest_v26(check, tmp)
        check("13 the selftest opened nothing under the real values folder (a guard on open, io.open, os.open, os.listdir, os.scandir)", guard.blocked == [], str(guard.blocked[:3]))
        # the guard itself: a folder of the scratch space stands for the real one, and an analysis that is pointed there is stopped
        trap = os.path.join(tmp, "trap")
        os.makedirs(trap)
        json.dump({"candidates": {}}, open(os.path.join(trap, "stage0.json"), "w"))
        with OpenGuard([trap]) as g2:
            try:
                read_json_file(os.path.join(trap, "stage0.json"))
                stopped = False
            except (PermissionError, InputError):
                stopped = True
            try:
                open(os.path.join(trap, "other.txt"), "w")
                stopped2 = False
            except PermissionError:
                stopped2 = True
        check("13 control: the guard stops an open of a file in a forbidden folder (so the test above can fail)", stopped and stopped2 and len(g2.blocked) >= 2 and os.path.exists(os.path.join(trap, "stage0.json")))
    finally:
        if not keep:
            shutil.rmtree(tmp, ignore_errors=True)
    print(f"selftest: {n_ok} of {n_all} checks pass ({time.time() - t0:.0f} s)")
    return 0 if n_ok == n_all else 1


if __name__ == "__main__":
    sys.exit(main())
