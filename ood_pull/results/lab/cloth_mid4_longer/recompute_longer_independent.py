#!/usr/bin/env python3
"""Independent recompute of the numbers of values/longer.json (Coder, 2026-11-18).

Design: results/lab/design/20261118_cloth_mid4_longer/design.md (7, 9, 11). Request: the Engineer's request 1, row "독립 다시 계산 (설계 11절)" of
results/lab/shared/engineer/20261118_cloth_mid4_longer.md. Notes for the reader: results/lab/cloth_mid4_longer/README_recompute.md.

What it does. It reads the evaluation parts (npz) that values/longer.json names in "inputs", recomputes with plain loops (math.fsum over python floats) P_roll, P_1, E1 and M-MSE of every
run-checkpoint at the nine sizes, then D, dP, D_W1, D_W2, F_W1, F_W2, r_D, r_F, the per-seed values and directions, the in-range counts per window, the hypothesis arithmetic (H-L1, H-L2, H-L0,
H-L1n, H-L2n), the same for the one-step measure P_1 (D_1, dP_1), the reference values of all9 (E1, validation loss, M-MSE, P_1, P_roll at epochs 10, 15, 30), the untrained gap, the episode-count gap,
the Real / Enc->Dec / copy rows and the values of VL5, and compares every number with values/longer.json: same number of values, |difference| <= 1e-9.
Point values only (the unweighted estimate, as the first row of the bootstrap weights of ms_lib); no interval is recomputed.

What it does not use. It does not import analyze_longer.py, analyze_longer_g.py, ms_lib, analyze_b, analyze_ms, ms_design or anything they import, and it does not call their functions. numpy is used
to read the npz files (np.load) and nowhere else: every measure is a plain python loop. The definitions come from the design and are written here again (A.2 of the multisize design: P_roll, P_1, E1, M-MSE).
The constants (windows, epochs, bounds, thresholds, seeds, sizes) are written here from the design and compared with the "config" of longer.json; they are not read from it.

Inputs (all named in longer.json): inputs.parts (the seven run and control parts), inputs.reference_parts (the Stage 0 and Stage 2 parts: Real / Enc->Dec / copy rows and the 15-epoch arms),
inputs.results_seeds_json (the E1 levels of VL5), the training logs (the validation losses; the logs of the 15-epoch arms are found under runs/cloth_size, runs/lab/cloth_multisize/train and
runs/lab/cloth_mid4_seeds03/train). The sha256 of every part is compared with the one longer.json recorded.

usage (CPU only; the lab rules ask for CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE):
  le-wm/.venv/bin/python -I -B results/lab/cloth_mid4_longer/recompute_longer_independent.py [--longer values/longer.json] [--out values/longer_recompute.json]
  le-wm/.venv/bin/python -I -B results/lab/cloth_mid4_longer/recompute_longer_independent.py --selftest [--work_dir DIR] [--no_mutation] [--keep]
Output: one json (--out). Top level: result (pass, counts, largest difference), checks (inputs, constants, independence), decision_values_recomputed (the numbers the verdict rules read, from the recompute),
groups (counts per group of numbers), inputs (files read, sha256), scope (what is and is not covered), run (time, versions), records (one line per number: path, recomputed, stored, abs_diff, ok).
Everything except "run" is the same for the same inputs.
Exit code: 0 PASS (counts agree, every |difference| <= 1e-9, every check passed), 1 FAIL, 2 the input is unusable (a file is missing or unreadable, an array is missing) or the script itself failed.
With --selftest: 0 when every item passes, 1 when one fails or raises (an exception inside an item is a FAIL line with the exception text, not a crash).
Threads: before numpy is imported the script sets OMP_NUM_THREADS, OPENBLAS_NUM_THREADS and MKL_NUM_THREADS to 4 and OMP_WAIT_POLICY to PASSIVE (the lab rules for CPU work), each only when it is not set already.
"""
import argparse
import copy
import glob
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

for _name, _value in (("OMP_NUM_THREADS", "4"), ("OPENBLAS_NUM_THREADS", "4"), ("MKL_NUM_THREADS", "4"), ("OMP_WAIT_POLICY", "PASSIVE")):   # shared machine: numpy would start 31 OpenBLAS threads here. Before the numpy import; a value that is set stays
    os.environ.setdefault(_name, _value)
try:
    import numpy as np  # np.load only: every measure below is a plain python loop
except ImportError as e:  # the system python has no numpy: say so with exit code 2 (an uncaught ImportError would give 1, the code of FAIL)
    sys.stderr.write(f"recompute_longer_independent: numpy is needed to read the npz files ({e}); use le-wm/.venv/bin/python\n")
    sys.exit(2)

ROOT = os.environ["DINO_WORK"]
LONGER_JSON = f"{ROOT}/results/lab/cloth_mid4_longer/values/longer.json"
OUT_JSON = f"{ROOT}/results/lab/cloth_mid4_longer/values/longer_recompute.json"
WORK_DIR = f"{ROOT}/runs/lab/cloth_mid4_longer/l3fix/recompute_work"   # never /tmp (the /tmp quota is nearly full)
OLD_LOG_ROOTS = [f"{ROOT}/runs/cloth_size", f"{ROOT}/runs/lab/cloth_multisize/train", f"{ROOT}/runs/lab/cloth_mid4_seeds03/train"]
STAGE2_JSON = f"{ROOT}/results/lab/cloth_multisize/values/stage2.json"
B_JSON = f"{ROOT}/results/lab/cloth_mid4_seeds03/values/b.json"
TOL = 1e-9

# ------------------------------------------------------------------ constants of the design (not read from longer.json) ------------------------------------------------------------------
SIZES = ["a026", "a040", "a060", "a080", "ind", "a125", "a160", "a200", "a248"]          # cloth area 0.26 ... 2.48 (design 2)
AREA = {"a026": 0.26, "a040": 0.40, "a060": 0.60, "a080": 0.80, "ind": 1.00, "a125": 1.25, "a160": 1.60, "a200": 2.00, "a248": 2.48}
MID4 = ["a060", "a080", "a125", "a160"]                                                  # the four trained sizes 0.60, 0.80, 1.25, 1.60
ROLL_STEPS = (1, 12)    # P_roll: sums over model steps k = 1..12 of the episode sums (A.2)
ONE_STEPS = (2, 12)     # P_1: steps k = 2..12
E1_STEPS = (1, 12)      # E1: per episode mean over k = 1..12 of z1 divided by the same of z1/copy, then the mean over episodes
MMSE_STEPS = (1, 12)    # M-MSE: mean over episodes of 1e3 x the mean over k = 1..12
EVAL_EPOCHS = [10, 11, 12, 13, 14, 15, 20, 25, 26, 27, 28, 29, 30]                       # design 5: evaluated epochs of every new run
WINDOWS = {"W1": [11, 12, 13, 14, 15], "W2": [26, 27, 28, 29, 30]}                       # design 7: D over the epochs, dP over the pairs 10->11 ... 14->15 and 25->26 ... 29->30
BOUNDS = (0.90, 1.10)                                                                    # design 7: in-range count, both ends included
R_TRUE, R_FALSE = 0.5, 0.8                                                               # design 9.2 (r <= 0.5 true, r >= 0.8 false; both ends included)
ARM_DEF = {"mid4": {"tag": "mid4L", "seeds": [0, 1, 2, 3], "sizes": MID4, "need": 3},    # H-L1, H-L2: at least three of four seeds down
           "all9": {"tag": "all9", "seeds": [1, 2], "sizes": SIZES, "need": 2}}          # H-L1n, H-L2n: both seeds down
REF_EPOCHS = (10, 15, 30)                                                                # design 7: reference values of all9
COUNT_GAP_EPOCHS = (15, 30)                                                              # design 7: episode-count gap at epochs 15 and 30
METRICS = ("E1", "val_loss", "M_MSE", "P_1", "P_roll")
VB1_P1, VB1_PROLL, E1_MARGIN = (0.95, 1.05), (0.90, 1.10), 0.03                         # test B design 9.1 (VB1): P_1 0.95-1.05, P_roll 0.90-1.10, E1 <= level of the reference arm + 0.03
LABEL_RE = re.compile(r"^(mid4L|all9)_s(\d+)_e(\d+)$")
OLD_ARMS = ("ind_only", "ind_a026", "ind_a248", "ref")                                   # the four 15-epoch arms of the multisize test
OLD_BASE = {"ind_only": "s", "ind_a026": "a026", "ind_a248": "a248", "ref": "a026a248"}
TRAINED = {"ind_only": ["ind"], "ind_a026": ["a026", "ind"], "ind_a248": ["ind", "a248"], "ref": ["a026", "ind", "a248"], "mid4": MID4}
OLD_SEEDS, OLD_EPOCHS = (0, 1, 2), (10, 15)


class InputError(Exception):
    """a file is missing or unreadable, or an array the recompute needs is not there (exit code 2)"""


# ------------------------------------------------------------------ small helpers ------------------------------------------------------------------
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def fsum(xs):
    """exactly rounded sum of python floats; NaN when a NaN is in it or when +inf and -inf meet"""
    try:
        return math.fsum(xs)
    except (ValueError, OverflowError):
        return math.nan


def div(a, b):
    """a / b with the answers of a float division in numpy (x / 0 is +-inf, 0 / 0 is NaN)"""
    try:
        return a / b
    except ZeroDivisionError:
        if a == 0 or math.isnan(a):
            return math.nan
        return math.copysign(math.inf, a) * math.copysign(1.0, b)


def mean(xs):
    return div(fsum(xs), len(xs))


def mean_or_none(xs):
    xs = [x for x in xs if x is not None]
    return mean(xs) if xs else None


def gap_of(a, b):
    """a - b; None when one of them is missing"""
    return None if a is None or b is None else a - b


def norm(x):
    """json-safe copy of a recomputed value: a non-finite float becomes None (as the values json does)"""
    if x is None or isinstance(x, (bool, int, str)):
        return x
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, (list, tuple)):
        return [norm(v) for v in x]
    raise TypeError(f"cannot record {type(x).__name__}")


def now_utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# ------------------------------------------------------------------ reading a part ------------------------------------------------------------------
class Part:
    """one evaluation part (npz of cloth_size_eval2.py): meta (json text) and arrays <size>/<kind>/<label>, each (episodes, 13 model steps) as lists of python floats"""

    def __init__(self, path):
        if not os.path.exists(path):
            raise InputError(f"part not found: {path}")
        self.path = os.path.abspath(path)
        self.sha256 = sha256_file(self.path)
        try:
            self.z = np.load(self.path)
            self.keys = set(self.z.files)
            self.meta = json.loads(str(self.z["meta"]))
        except Exception as e:  # a corrupt zip, no meta, no json
            raise InputError(f"part {path} cannot be read: {e!r}")
        self.labels = list(self.meta["models"])
        self.sizes = [s for s in SIZES if f"{s}/kf" in self.keys]
        self.gpu = self.meta.get("gpu_name")
        self._cache = {}

    def table(self, size, key, cache=False):
        name = f"{size}/{key}"
        if cache and name in self._cache:
            return self._cache[name]
        if name not in self.keys:
            raise InputError(f"{self.path}: the array {name} is not there")
        t = self.z[name].tolist()
        if not t or not isinstance(t[0], list) or any(len(r) < 13 for r in t):
            raise InputError(f"{self.path}: the array {name} is not (episodes, 13 steps)")
        if cache:
            self._cache[name] = t
        return t


# ------------------------------------------------------------------ the measures of one label and size (plain loops) ------------------------------------------------------------------
def total(rows, k0, k1):
    """sum over all episodes and the steps k0..k1 (both included)"""
    acc = []
    for row in rows:
        for k in range(k0, k1 + 1):
            acc.append(row[k])
    return fsum(acc)


def ratio_of_sums(num_rows, den_rows, steps):
    """P: (sum over episodes and steps of num) / (the same of den); the 1 / n of the episode means cancels"""
    return div(total(num_rows, *steps), total(den_rows, *steps))


def nan_mean(row, k0, k1):
    """mean of the cells k0..k1 of one episode that are not NaN (as numpy.nanmean); NaN when none is left"""
    vals = [row[k] for k in range(k0, k1 + 1) if not math.isnan(row[k])]
    return div(fsum(vals), len(vals)) if vals else math.nan


def e1_of(z1_rows, copy_rows):
    """E1: mean over episodes of (mean over steps of z1) / (mean over steps of z1/copy); the NaN cells of the two arrays are left out apart"""
    per_episode = [div(nan_mean(a, *E1_STEPS), nan_mean(b, *E1_STEPS)) for a, b in zip(z1_rows, copy_rows)]
    return div(fsum(per_episode), len(per_episode))


def mmse_of(rows):
    """M-MSE: mean over episodes of 1e3 x (mean over steps of mmse)"""
    per_episode = [1e3 * nan_mean(r, *MMSE_STEPS) for r in rows]
    return div(fsum(per_episode), len(per_episode))


def measures(part, size, label):
    px, real = part.table(size, f"px/{label}"), part.table(size, "px/real", cache=True)
    ahead1, z1 = part.table(size, f"ahead1/{label}"), part.table(size, f"z1/{label}")
    copy_rows, mmse = part.table(size, "z1/copy", cache=True), part.table(size, f"mmse/{label}")
    n = len(real)
    if not all(len(t) == n for t in (px, ahead1, z1, copy_rows, mmse)):
        raise InputError(f"{part.path}: {size}/{label}: the arrays have different numbers of episodes")
    return {"P_roll": ratio_of_sums(px, real, ROLL_STEPS), "P_1": ratio_of_sums(ahead1, real, ONE_STEPS), "E1": e1_of(z1, copy_rows), "M_MSE": mmse_of(mmse)}


def recompute_part(part):
    """{label: {size: {P_roll, P_1, E1, M_MSE}}} of every label of a part"""
    out = {}
    for label in part.labels:
        out[label] = {size: measures(part, size, label) for size in part.sizes}
    return out


def reference_rows(parts):
    """Real, Enc->Dec (recon) and copy rows of every size, from the first part (by path) that has the size: {size: {"part", "n", "real_P_roll", "real_P_1", "real_E1", "recon_P_roll", "recon_P_1", "copy_E1"}}.
    Real: the prediction is the real frame (ratio 1, error 0); copy: z1/copy divided by itself (1 where it is defined)."""
    out = {}
    for size in SIZES:
        cand = sorted((p for p in parts if size in p.sizes), key=lambda p: p.path)
        if not cand:
            continue
        p = cand[0]
        real, recon, copy_rows = p.table(size, "px/real"), p.table(size, "px/recon"), p.table(size, "z1/copy")
        out[size] = {"part": p.path, "n": len(real), "real_P_roll": ratio_of_sums(real, real, ROLL_STEPS), "real_P_1": ratio_of_sums(real, real, ONE_STEPS), "real_E1": 0.0,
                     "recon_P_roll": ratio_of_sums(recon, real, ROLL_STEPS), "recon_P_1": ratio_of_sums(recon, real, ONE_STEPS), "copy_E1": e1_of(copy_rows, copy_rows)}
    return out


# ------------------------------------------------------------------ the arithmetic of design 7 and 9.2 (pure functions of point values) ------------------------------------------------------------------
def series(P, run, e, sizes, kind):
    """D (kind "D") or dP (kind "F") of one run at epoch e: the mean over the sizes of |P - 1| or of |P(e) - P(e-1)|; None when an epoch or a size is missing. P[run][epoch][size] -> float"""
    table = P.get(run, {})
    if e not in table or any(s not in table[e] for s in sizes):
        return None
    if kind == "D":
        return mean([abs(table[e][s] - 1.0) for s in sizes])
    if (e - 1) not in table or any(s not in table[e - 1] for s in sizes):
        return None
    return mean([abs(table[e][s] - table[e - 1][s]) for s in sizes])


def window(P, runs, epochs, sizes, kind):
    """one window: values per run and epoch, mean per run (by_run), mean of all run-epoch values (overall), the (run, epoch) pairs that are missing"""
    per, missing = {r: {} for r in runs}, []
    for r in runs:
        for e in epochs:
            v = series(P, r, e, sizes, kind)
            if v is None:
                missing.append([r, e])
            else:
                per[r][e] = v
    allv = [per[r][e] for r in runs for e in epochs if e in per[r]]
    return {"per_run_epoch": per, "by_run": {r: (mean(list(per[r].values())) if per[r] else None) for r in runs}, "overall": (mean(allv) if allv else None), "n_values": len(allv),
            "missing": missing, "complete": not missing}


def ratio(num, den):
    """-> (ratio, defined). defined: both exist and the ratio is finite (a zero denominator gives no ratio)"""
    if num is None or den is None:
        return None, False
    r = div(num, den)
    return r, bool(math.isfinite(r))


def directions(w1, w2, runs):
    """per run: the W2 mean is below the W1 mean (strictly); None when a window lacks the run"""
    out = {}
    for r in runs:
        a, b = w1["by_run"].get(r), w2["by_run"].get(r)
        out[r] = None if a is None or b is None or not w1["complete"] or not w2["complete"] else bool(b < a)
    return out


def hypothesis(r, defined, dirs, need, complete):
    """the arithmetic of 9.2: true when r <= 0.5 and at least `need` runs went down; false when r >= 0.8; both None when a window is incomplete; both False when r is not defined"""
    n_down = sum(1 for v in dirs.values() if v is True)
    out = {"r": r if (r is not None and math.isfinite(r)) else None, "defined": bool(defined), "n_runs_down": n_down, "n_runs": len(dirs), "need_runs_down": need,
           "thresholds": {"true_at_most": R_TRUE, "false_at_least": R_FALSE}, "complete": bool(complete)}
    if not complete:
        out.update({"condition_true": None, "condition_false": None})
    elif not defined:
        out.update({"condition_true": False, "condition_false": False, "undefined": True})
    else:
        out.update({"condition_true": bool(r <= R_TRUE and n_down >= need), "condition_false": bool(r >= R_FALSE), "undefined": False})
    return out


def inrange_count(P, runs, epochs, sizes):
    """run-checkpoints of a window with the P of every size in 0.90-1.10 (both ends included): count, available, planned"""
    n_ok = n_av = 0
    for r in runs:
        for e in epochs:
            if e in P.get(r, {}) and all(s in P[r][e] for s in sizes):
                n_av += 1
                n_ok += int(all(BOUNDS[0] <= P[r][e][s] <= BOUNDS[1] for s in sizes))
    return {"count": n_ok, "available": n_av, "planned": len(runs) * len(epochs)}


def arm_arithmetic(P, runs, sizes, need):
    """everything of design 7 and 9.2 for one measure (P = P_roll or P_1 point values, P[run][epoch][size]) of one arm -> {"flat": {relative path: value}, "hypothesis": {"D": .., "F": ..}}"""
    flat, comp = {}, {}
    S = {}
    for kind in ("D", "F"):
        for w, eps in WINDOWS.items():
            sm = window(P, runs, eps, sizes, kind)
            S[(kind, w)] = sm
            comp[(kind, w)] = sm["complete"]
            pre = f"windows.{kind}_{w}"
            if sm["overall"] is None:
                flat[f"{pre}.overall"] = None
            else:
                flat[f"{pre}.overall.value"] = sm["overall"]
            for r in runs:
                if sm["by_run"][r] is None:
                    flat[f"{pre}.by_run.{r}"] = None
                else:
                    flat[f"{pre}.by_run.{r}.value"] = sm["by_run"][r]
                for e in sorted(sm["per_run_epoch"][r]):
                    flat[f"{pre}.per_run_epoch.{r}.{e}.value"] = sm["per_run_epoch"][r][e]
            flat[f"{pre}.n_values"] = sm["n_values"]
            flat[f"{pre}.complete"] = sm["complete"]
            flat[f"{pre}.missing"] = sm["missing"]
    hyp = {}
    for kind in ("D", "F"):
        r, ok = ratio(S[(kind, "W2")]["overall"], S[(kind, "W1")]["overall"])
        dirs = directions(S[(kind, "W1")], S[(kind, "W2")], runs)
        if r is not None and ok:
            flat[f"r_{kind}.band.value"] = r
        else:
            flat[f"r_{kind}.band"] = None
        flat[f"r_{kind}.defined"] = bool(ok)
        for run in runs:
            a, b = S[(kind, "W1")]["by_run"].get(run), S[(kind, "W2")]["by_run"].get(run)
            rr, rok = ratio(b, a)
            flat[f"r_{kind}.per_run.{run}"] = rr if (rr is not None and rok) else None
            flat[f"r_{kind}.per_run_direction_W2_below_W1.{run}"] = dirs[run]
        h = hypothesis(r, ok, dirs, need, comp[(kind, "W1")] and comp[(kind, "W2")])
        hyp[kind] = h
        for k in ("r", "defined", "n_runs_down", "n_runs", "need_runs_down", "complete", "condition_true", "condition_false", "undefined"):
            if k in h:
                flat[f"hypothesis_{kind}.{k}"] = h[k]
        flat[f"hypothesis_{kind}.thresholds.true_at_most"] = h["thresholds"]["true_at_most"]
        flat[f"hypothesis_{kind}.thresholds.false_at_least"] = h["thresholds"]["false_at_least"]
    for w, eps in WINDOWS.items():
        c = inrange_count(P, runs, eps, sizes)
        for k in ("count", "available", "planned"):
            flat[f"in_range.{w}.{k}"] = c[k]
    return {"flat": flat, "hypothesis": hyp}


def hypothesis_h_l0(h1, h2):
    """H-L0 (9.2): true when H-L1 and H-L2 are both false, false when H-L1 or H-L2 is true; None when a condition is unknown"""
    known = all(h["condition_true"] is not None for h in (h1, h2))
    return ((bool(h1["condition_false"] and h2["condition_false"]), bool(h1["condition_true"] or h2["condition_true"])) if known else (None, None))


# ------------------------------------------------------------------ training logs (validation losses) ------------------------------------------------------------------
def read_jsonl(path):
    out = []
    try:
        f = open(path)
    except OSError as e:
        raise InputError(f"training log not found: {path} ({e})")
    with f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    return out


def val_by_epoch(records):
    """{epoch: {size: val_<size>_test_z_visual_loss}} of the records that carry val_z_visual_loss; the last record of an epoch wins"""
    out = {}
    for r in records:
        if "val_z_visual_loss" in r:
            out[int(r["epoch"])] = {s: r.get(f"val_{s}_test_z_visual_loss") for s in SIZES}
    return out


def new_run_log(train_dir, tag, seed):
    return os.path.join(train_dir, "out", f"train_cloth_sim_h1f5_{tag}_s{seed}.jsonl")


def old_model(arm, seed):
    if arm == "ind_only":
        return f"train_cloth_sim_h1f5_ind_s{seed}"
    return f"train_cloth_sim_h1f5_{OLD_BASE[arm]}" + ("" if seed == 0 else f"_s{seed}")


def old_label(arm, seed, epoch):
    run = f"s{seed}" if arm == "ind_only" else (OLD_BASE[arm] if seed == 0 else f"{OLD_BASE[arm]}_s{seed}")
    return f"{run}_e{epoch}"


def old_run_log(model, roots):
    """the first jsonl file (roots in order, file names sorted) with a validation record of this model name -> (path, records)"""
    for root in roots:
        for f in sorted(glob.glob(os.path.join(root, "**", "*.jsonl"), recursive=True)):
            sel = [r for r in read_jsonl(f) if r.get("model") == model and "val_z_visual_loss" in r]
            if sel:
                return f, sel
    return None, []


def case_of(arm, size):
    """T trained size, O another size of a model that saw one size, I untrained size inside the trained range, B beyond the range (design 3.1)"""
    tr = TRAINED[arm]
    if size in tr:
        return "T"
    if len(tr) == 1:
        return "O"
    a = [AREA[s] for s in tr]
    return "I" if min(a) < AREA[size] < max(a) else "B"


# ------------------------------------------------------------------ the recompute ------------------------------------------------------------------
class Values:
    """path (as in longer.json, joined by '.') -> recomputed value"""

    def __init__(self):
        self.v = {}

    def put(self, path, value):
        if path in self.v:
            raise RuntimeError(f"the script recorded {path} twice")
        self.v[path] = norm(value)


def emit_columns(V, M):
    for label in sorted(M):
        for size, vals in M[label].items():
            for key in ("P_roll", "P_1", "E1", "M_MSE"):
                V.put(f"columns.{label}.{size}.{key}.value", vals[key])


def tables_from(M):
    """P[measure][run][epoch][size] of the run-checkpoints of the two arms (labels mid4L_s<seed>_e<epoch> and all9_s<seed>_e<epoch>)"""
    PT = {"P_roll": {}, "P_1": {}}
    for label, by_size in M.items():
        m = LABEL_RE.match(label)
        if not m:
            continue
        run, epoch = f"{m.group(1)}_s{m.group(2)}", int(m.group(3))
        for size, vals in by_size.items():
            for meas in PT:
                PT[meas].setdefault(run, {}).setdefault(epoch, {})[size] = vals[meas]
    return PT


def emit_arms(V, M):
    PT = tables_from(M)
    hyps = {}
    for arm, d in ARM_DEF.items():
        runs = [f"{d['tag']}_s{s}" for s in d["seeds"]]
        for meas in ("P_roll", "P_1"):
            res = arm_arithmetic(PT[meas], runs, d["sizes"], d["need"])
            for k, v in res["flat"].items():
                V.put(f"{arm}.{meas}.{k}", v)
            hyps[(arm, meas)] = res["hypothesis"]
    h0 = hypothesis_h_l0(hyps[("mid4", "P_roll")]["D"], hyps[("mid4", "P_roll")]["F"])
    V.put("mid4.hypothesis_H_L0.condition_true", h0[0])
    V.put("mid4.hypothesis_H_L0.condition_false", h0[1])


def emit_all9_reference(V, M, train_dir):
    """per size and seed: E1, validation loss, M-MSE, P_1, P_roll at epochs 10, 15, 30 and the mean of the seeds -> the seed means (needed by the gaps)"""
    vl = {s: val_by_epoch(read_jsonl(new_run_log(train_dir, "all9", s))) for s in ARM_DEF["all9"]["seeds"]}
    ref9 = {}
    for ep in REF_EPOCHS:
        ref9[ep] = {}
        for size in SIZES:
            per = {}
            for s in ARM_DEF["all9"]["seeds"]:
                lab = f"all9_s{s}_e{ep}"
                c = M.get(lab, {}).get(size)
                per[s] = {"E1": c["E1"] if c else None, "M_MSE": c["M_MSE"] if c else None, "P_1": c["P_1"] if c else None, "P_roll": c["P_roll"] if c else None, "val_loss": vl[s].get(ep, {}).get(size)}
                for m_ in ("E1", "M_MSE", "P_1", "P_roll"):
                    if per[s][m_] is not None:
                        V.put(f"all9_reference.ep{ep}.{size}.per_seed.{s}.{m_}.value", per[s][m_])
                    else:
                        V.put(f"all9_reference.ep{ep}.{size}.per_seed.{s}.{m_}", None)
                V.put(f"all9_reference.ep{ep}.{size}.per_seed.{s}.val_loss", per[s]["val_loss"])
            mean_ = {m_: mean_or_none([per[s][m_] for s in per]) for m_ in METRICS}
            for m_ in METRICS:
                V.put(f"all9_reference.ep{ep}.{size}.seed_mean.{m_}", mean_[m_])
            V.put(f"all9_reference.ep{ep}.{size}.n_seeds", sum(1 for s in per if per[s]["P_roll"] is not None))
            ref9[ep][size] = mean_
    return ref9


def old_arm_values(MR, roots, info):
    """seed means of the four 15-epoch arms at epochs 10 and 15 from the Stage 0 parts (E1, M-MSE, P_1, P_roll) and the training logs (validation loss): {arm: {ep: {"seeds", "sizes": {size: {metric: mean}}}}}"""
    out = {}
    logs = {}
    for arm in OLD_ARMS:
        for seed in OLD_SEEDS:
            path, recs = old_run_log(old_model(arm, seed), roots)
            logs[(arm, seed)] = val_by_epoch(recs)
            if path:
                info.append({"path": path, "sha256": sha256_file(path), "model": old_model(arm, seed), "records_with_validation": len(recs)})
    for arm in OLD_ARMS:
        out[arm] = {}
        for ep in OLD_EPOCHS:
            seeds = [s for s in OLD_SEEDS if old_label(arm, s, ep) in MR]
            row = {}
            for size in SIZES:
                cell = {}
                for m_ in ("E1", "M_MSE", "P_1", "P_roll"):
                    cell[m_] = mean_or_none([MR[old_label(arm, s, ep)][size][m_] for s in seeds if size in MR[old_label(arm, s, ep)]])
                cell["val_loss"] = mean_or_none([logs[(arm, s)].get(ep, {}).get(size) for s in seeds])
                row[size] = cell
            out[arm][ep] = {"seeds": seeds, "sizes": row}
    return out


def mid4_values(M, train_dir):
    """seed means of the 30-epoch mid4 run at epochs 10, 15, 30 (same keys as old_arm_values)"""
    vlm = {s: val_by_epoch(read_jsonl(new_run_log(train_dir, "mid4", s))) for s in ARM_DEF["mid4"]["seeds"]}
    out = {}
    for ep in REF_EPOCHS:
        seeds = [s for s in ARM_DEF["mid4"]["seeds"] if f"mid4L_s{s}_e{ep}" in M]
        row = {}
        for size in SIZES:
            cell = {m_: mean_or_none([M[f"mid4L_s{s}_e{ep}"][size][m_] for s in seeds if size in M[f"mid4L_s{s}_e{ep}"]]) for m_ in ("E1", "M_MSE", "P_1", "P_roll")}
            cell["val_loss"] = mean_or_none([vlm[s].get(ep, {}).get(size) for s in seeds])
            row[size] = cell
        out[ep] = {"seeds": seeds, "sizes": row}
    return out


def emit_gaps(V, ref9, old_vals, mid4_vals):
    """untrained gap: (value of an arm) - (all9 seed mean) at the same size and epoch; episode-count gap: (all9) - (mid4 30 epochs) at the four common sizes, epochs 15 and 30"""
    arms = dict(old_vals)
    arms["mid4_30"] = mid4_vals
    case_arm = {"ind_only": "ind_only", "ind_a026": "ind_a026", "ind_a248": "ind_a248", "ref": "ref", "mid4_30": "mid4"}
    for arm, byep in arms.items():
        for ep, d in byep.items():
            r9 = ref9.get(ep)
            if not r9:
                continue
            pre = f"gaps.untrained_gap.{arm}.ep{ep}"
            V.put(f"{pre}.seeds", d["seeds"])
            for size in SIZES:
                V.put(f"{pre}.cells.{size}.case", case_of(case_arm[arm], size))
                for m_ in METRICS:
                    a, b9 = d["sizes"][size][m_], r9[size][m_]
                    V.put(f"{pre}.cells.{size}.metrics.{m_}.arm", a)
                    V.put(f"{pre}.cells.{size}.metrics.{m_}.all9", b9)
                    V.put(f"{pre}.cells.{size}.metrics.{m_}.gap", gap_of(a, b9))
    for ep in COUNT_GAP_EPOCHS:
        r9 = ref9.get(ep)
        if not r9 or ep not in mid4_vals:
            continue
        for size in MID4:
            for m_ in METRICS:
                a9, a4 = r9[size][m_], mid4_vals[ep]["sizes"][size][m_]
                V.put(f"gaps.episode_count_gap.ep{ep}.{size}.{m_}.all9", a9)
                V.put(f"gaps.episode_count_gap.ep{ep}.{size}.{m_}.mid4", a4)
                V.put(f"gaps.episode_count_gap.ep{ep}.{size}.{m_}.gap", gap_of(a9, a4))


def emit_rows(V, rows):
    for size, r in rows.items():
        V.put(f"rows.{size}.real.P_roll.value", r["real_P_roll"])
        V.put(f"rows.{size}.real.P_1.value", r["real_P_1"])
        V.put(f"rows.{size}.real.E1.value", r["real_E1"])
        V.put(f"rows.{size}.recon.P_roll.value", r["recon_P_roll"])
        V.put(f"rows.{size}.recon.P_1.value", r["recon_P_1"])
        V.put(f"rows.{size}.copy.E1.value", r["copy_E1"])


def e1_levels(results_seeds_path):
    """L(size) = the mean of the three E1 values (z1_rel) of the reference arm (ind + a026 + a248) in results_seeds.json; the VL5 threshold of a trained size is L + 0.03"""
    try:
        old = json.load(open(results_seeds_path))
        return {s: mean([float(x) for x in old["per_size"][s]["configs"]["a026a248"]["z1_rel"]["runs"]]) for s in SIZES}
    except (OSError, KeyError, ValueError, TypeError) as e:
        raise InputError(f"results_seeds.json cannot be read for the E1 levels ({results_seeds_path}): {e!r}")


def emit_vl5(V, M, levels):
    """the values of test B's VB1 at the trained sizes (mid4: four sizes; all9: nine sizes, E1 only where a level exists) of every run-checkpoint of the two arms; no run-checkpoint is left out"""
    thr = {s: levels[s] + E1_MARGIN for s in MID4}
    n_rows = n_pass = 0
    pre = "checks.VL5_trained_sizes"
    for label in sorted(M):
        m = LABEL_RE.match(label)
        if not m:
            continue
        mid4 = m.group(1) == "mid4L"
        row_ok = True
        for s in (MID4 if mid4 else SIZES):
            e1, p1, pr = M[label][s]["E1"], M[label][s]["P_1"], M[label][s]["P_roll"]
            p1_ok, pr_ok = bool(VB1_P1[0] <= p1 <= VB1_P1[1]), bool(VB1_PROLL[0] <= pr <= VB1_PROLL[1])
            e1_ok = bool(e1 <= thr[s]) if s in thr else None
            ok = bool(p1_ok and pr_ok and (e1_ok is True if mid4 else e1_ok is not False))   # mid4: all three conditions; all9: E1 only where a level exists
            row_ok &= ok
            for k, v in (("E1", e1), ("E1_max", thr.get(s)), ("E1_ok", e1_ok), ("P_1", p1), ("P_1_ok", p1_ok), ("P_roll", pr), ("P_roll_ok", pr_ok), ("pass", ok)):
                V.put(f"{pre}.rows.{label}.{s}.{k}", v)
        V.put(f"{pre}.rows.{label}.pass", row_ok)
        n_rows += 1
        n_pass += int(row_ok)
    V.put(f"{pre}.n_pass", n_pass)
    V.put(f"{pre}.n_rows", n_rows)


def recompute(longer, train_dir=None, old_log_roots=None):
    """read the parts and logs named in longer.json["inputs"], recompute every number -> (Values, info). info: what was read (sha256), per-size episode counts, the recomputed label set"""
    inputs = longer.get("inputs") if isinstance(longer, dict) else None
    if not isinstance(inputs, dict) or not inputs.get("parts") or not inputs.get("reference_parts"):
        raise InputError("longer.json has no inputs.parts / inputs.reference_parts")
    roots = old_log_roots or OLD_LOG_ROOTS
    if train_dir is None:
        log = (((longer.get("checks") or {}).get("VL1_initial_state") or {}).get("runs") or {}).get("mid4_s0", {}).get("log")
        train_dir = os.path.dirname(os.path.dirname(log)) if log else f"{ROOT}/runs/lab/cloth_mid4_longer/train"
    info = {"parts": [], "reference_parts": [], "train_dir": train_dir, "train_logs": [], "old_logs": [], "episodes": {}}
    M, parts = {}, []
    for rec in inputs["parts"]:
        part = Part(rec["path"])
        parts.append(part)
        info["parts"].append({"path": part.path, "sha256": part.sha256, "sha256_in_longer_json": rec.get("sha256"), "gpu_name": part.gpu, "labels": len(part.labels), "sizes": part.sizes})
        for label, vals in recompute_part(part).items():
            if label in M:
                raise InputError(f"the label {label} is in two parts")
            M[label] = vals
        for size in part.sizes:
            info["episodes"][f"{os.path.basename(part.path)}:{size}"] = len(part.table(size, "px/real", cache=True))
    ref_parts, MR = [], {}
    for rec in inputs["reference_parts"]:
        part = Part(rec["path"])
        ref_parts.append(part)
        info["reference_parts"].append({"path": part.path, "sha256": part.sha256, "sha256_in_longer_json": rec.get("sha256"), "gpu_name": part.gpu, "labels": len(part.labels), "sizes": part.sizes})
        for label, vals in recompute_part(part).items():
            if label in MR:
                raise InputError(f"the label {label} is in two reference parts")
            MR[label] = vals
        for size in part.sizes:
            info["episodes"][f"{os.path.basename(part.path)}:{size}"] = len(part.table(size, "px/real", cache=True))
    info["labels"] = sorted(M)
    info["reference_labels"] = sorted(MR)
    V = Values()
    emit_columns(V, M)
    emit_arms(V, M)
    ref9 = emit_all9_reference(V, M, train_dir)
    for tag, seeds in (("all9", ARM_DEF["all9"]["seeds"]), ("mid4", ARM_DEF["mid4"]["seeds"])):
        for s in seeds:
            p = new_run_log(train_dir, tag, s)
            info["train_logs"].append({"path": p, "sha256": sha256_file(p)})
    old_vals = old_arm_values(MR, roots, info["old_logs"])
    emit_gaps(V, ref9, old_vals, mid4_values(M, train_dir))
    rows = reference_rows(ref_parts)
    emit_rows(V, rows)
    info["reference_rows"] = {s: {"part": os.path.basename(r["part"]), "n": r["n"]} for s, r in rows.items()}
    rs = inputs.get("results_seeds_json")
    if not rs or not os.path.exists(rs):
        raise InputError(f"results_seeds.json named in longer.json is not there: {rs}")
    info["results_seeds_json"] = {"path": rs, "sha256": sha256_file(rs)}
    emit_vl5(V, M, e1_levels(rs))
    return V, info, {"M": M, "MR": MR, "ref_parts": ref_parts}


# ------------------------------------------------------------------ the comparison with longer.json ------------------------------------------------------------------
def _rx(*pats):
    return re.compile("^(?:" + "|".join(pats) + ")$")


_ARM = r"(?:mid4|all9)\.(?:P_roll|P_1)"
_METRIC = r"(?:E1|val_loss|M_MSE|P_1|P_roll)"
SCOPE = _rx(
    r"columns\.[^.]+\.[^.]+\.(?:P_roll|P_1|E1|M_MSE)\.value",
    rf"{_ARM}\.windows\.[DF]_W[12]\.(?:overall(?:\.value)?|by_run\.[^.]+(?:\.value)?|per_run_epoch\.[^.]+\.[^.]+\.value|n_values|complete|missing)",
    rf"{_ARM}\.r_[DF]\.(?:band(?:\.value)?|defined|per_run\.[^.]+|per_run_direction_W2_below_W1\.[^.]+)",
    rf"{_ARM}\.hypothesis_[DF]\.(?:r|defined|n_runs_down|n_runs|need_runs_down|complete|condition_true|condition_false|undefined|thresholds\.true_at_most|thresholds\.false_at_least)",
    rf"{_ARM}\.in_range\.W[12]\.(?:count|available|planned)",
    r"mid4\.hypothesis_H_L0\.(?:condition_true|condition_false)",
    rf"all9_reference\.ep\d+\.[^.]+\.(?:per_seed\.\d+\.(?:(?:E1|M_MSE|P_1|P_roll)(?:\.value)?|val_loss)|seed_mean\.{_METRIC}|n_seeds)",
    rf"gaps\.untrained_gap\.[^.]+\.ep\d+\.(?:seeds|cells\.[^.]+\.(?:case|metrics\.{_METRIC}\.(?:arm|all9|gap)))",
    rf"gaps\.episode_count_gap\.ep\d+\.[^.]+\.{_METRIC}\.(?:all9|mid4|gap)",
    r"rows\.[^.]+\.(?:real\.(?:P_roll|P_1|E1)|recon\.(?:P_roll|P_1)|copy\.E1)\.value",
    r"checks\.VL5_trained_sizes\.(?:n_pass|n_rows|rows\.[^.]+\.(?:pass|[^.]+\.(?:E1|E1_max|E1_ok|P_1|P_1_ok|P_roll|P_roll_ok|pass)))",
)


def in_scope(path):
    return SCOPE.match(path) is not None


def group_of(path):
    p = path.split(".")
    return f"{p[0]}.{p[1]}" if p[0] in ("mid4", "all9", "gaps", "checks") and len(p) > 1 else p[0]


def leaves(obj, prefix=()):
    """(path tuple, value) of every leaf of a json object; a list is a leaf"""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from leaves(v, prefix + (str(k),))
    else:
        yield prefix, obj


def same(a, b, tol):
    """-> (ok, abs_diff). Numbers: |a - b| <= tol. Booleans, strings, lists, None: equal (abs_diff 0.0 or 1.0 for not equal); a bool is never equal to a number"""
    if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None or isinstance(a, (str, list)) or isinstance(b, (str, list)):
        ok = (type(a) is type(b)) and a == b
        return ok, (0.0 if ok else 1.0)
    d = abs(a - b)
    return bool(d <= tol), d


def compare(V, stored, tol=TOL):
    """compare every recomputed number with the stored one. -> dict of records, counts, groups"""
    S_all, S_scope = {}, {}
    for path, val in leaves(stored):
        key = ".".join(path)
        S_all[key] = val
        if in_scope(key):
            S_scope[key] = val
    records, missing_json, groups = [], [], {}

    def grp(path):
        return groups.setdefault(group_of(path), {"recomputed": 0, "stored_in_scope": 0, "matched": 0, "over_tolerance": 0, "missing_in_json": 0, "missing_in_recompute": 0, "largest_abs_diff": 0.0})
    for key, rec in V.v.items():
        if not in_scope(key):
            raise RuntimeError(f"the script recorded {key}, which no scope pattern names (a bug of the script)")
        g = grp(key)
        g["recomputed"] += 1
        if key not in S_all:
            missing_json.append(key)
            g["missing_in_json"] += 1
            continue
        ok, d = same(rec, S_all[key], tol)
        records.append({"path": key, "recomputed": rec, "stored": S_all[key], "abs_diff": d, "ok": ok})
        if ok:
            g["matched"] += 1
        else:
            g["over_tolerance"] += 1
        if not isinstance(rec, (bool, str, list)) and rec is not None and S_all[key] is not None and not isinstance(S_all[key], (bool, str, list)):
            g["largest_abs_diff"] = max(g["largest_abs_diff"], d)
    missing_rec = [k for k in S_scope if k not in V.v]
    for k in S_scope:
        grp(k)["stored_in_scope"] += 1
    for k in missing_rec:
        grp(k)["missing_in_recompute"] += 1
    numeric = [r for r in records if r["abs_diff"] is not None and not isinstance(r["recomputed"], (bool, str, list)) and r["recomputed"] is not None and not isinstance(r["stored"], (bool, str, list)) and r["stored"] is not None]
    worst = max(numeric, key=lambda r: r["abs_diff"]) if numeric else None
    counts = {"recomputed": len(V.v), "stored_in_scope": len(S_scope), "matched": sum(1 for r in records if r["ok"]), "missing_in_json": len(missing_json), "missing_in_recompute": len(missing_rec),
              "over_tolerance": sum(1 for r in records if not r["ok"])}
    top = sorted(numeric, key=lambda r: -r["abs_diff"])[:5]
    return {"records": records, "counts": counts, "groups": groups, "missing_in_json": missing_json, "missing_in_recompute": missing_rec,
            "largest_abs_diff": ({"value": worst["abs_diff"], "path": worst["path"]} if worst else {"value": None, "path": None}),
            "top_differences": [{"path": r["path"], "abs_diff": r["abs_diff"]} for r in top], "leaves_total": len(S_all), "stored_scope_keys": list(S_scope)}


def scope_report(stored):
    """what the recompute covers and what it leaves out: the number of leaves of longer.json in scope, and out of scope by top-level key"""
    total, inside, outside = 0, 0, {}
    for path, _ in leaves(stored):
        key = ".".join(path)
        total += 1
        if in_scope(key):
            inside += 1
        else:
            outside[path[0]] = outside.get(path[0], 0) + 1
    return {"leaves_total": total, "leaves_in_scope": inside, "leaves_out_of_scope_by_top_key": outside,
            "in_scope": ["columns.<label>.<size>.{P_roll, P_1, E1, M_MSE}.value (84 labels, nine sizes)",
                         "{mid4, all9}.{P_roll, P_1}: windows (overall, by_run, per_run_epoch values; n_values, complete, missing), r_D, r_F (value, defined, per_run, directions), hypothesis_D, hypothesis_F (r, counts, conditions, thresholds), in_range",
                         "mid4.hypothesis_H_L0", "all9_reference (per seed values, validation loss, seed means, n_seeds)", "gaps.untrained_gap, gaps.episode_count_gap (arm, all9, gap, case, seeds)",
                         "rows.<size>.{real.P_roll, real.P_1, real.E1, recon.P_roll, recon.P_1, copy.E1}.value", "checks.VL5_trained_sizes (E1, E1_max, P_1, P_roll, the ok flags, pass, n_pass, n_rows)"],
            "not_covered": ["lo, hi and nan_draws of every band (the bootstrap intervals)", "u_law_roll, u_law_one and v of columns and rows", "mid4.small_side_swings", "mid4.H_L3_and_classes (the classes need the epoch-30 intervals)",
                            "beta, gamma of rows", "evaluation, training_place, rerun_control (VL3), the other checks (VL1, VL2, VL4, VL6), training, config, inputs, labels (text and provenance)"]}


def design_config_checks(longer):
    """the constants of this script (from the design) against the config of longer.json"""
    cfg = (longer.get("config") or {}) if isinstance(longer, dict) else {}
    pairs = [("windows", {k: list(v) for k, v in WINDOWS.items()}, cfg.get("windows")), ("eval_epochs", EVAL_EPOCHS, cfg.get("eval_epochs")), ("bounds", list(BOUNDS), cfg.get("bounds")),
             ("r_thresholds", {"true_at_most": R_TRUE, "false_at_least": R_FALSE}, cfg.get("r_thresholds")), ("trained_sizes_mid4", MID4, cfg.get("trained_sizes_mid4")),
             ("trained_sizes_all9", SIZES, cfg.get("trained_sizes_all9")), ("seeds", {"mid4": ARM_DEF["mid4"]["seeds"], "all9": ARM_DEF["all9"]["seeds"]}, cfg.get("seeds"))]
    return [{"name": f"config.{k}: the design constant equals longer.json", "pass": bool(mine == theirs), "detail": {"design": mine, "longer_json": theirs}} for k, mine, theirs in pairs]


ALLOWED_IMPORTS = {"argparse", "ast", "copy", "glob", "hashlib", "json", "math", "os", "re", "shutil", "subprocess", "sys", "tempfile", "time", "traceback", "numpy"}
FORBIDDEN_MODULES = ("analyze_longer", "analyze_longer_g", "ms_lib", "analyze_b", "analyze_ms", "ms_design")


def imported_names(source):
    """the top-level module names of every import statement of a python source, and the use of __import__ or importlib"""
    import ast
    names = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            names.add((node.module or "").split(".")[0])
        elif isinstance(node, ast.Name) and node.id in ("__import__", "importlib"):
            names.add(node.id)
    return names


def independence_checks():
    """the script imports only the standard library and numpy (read from its own source), and none of the analysis modules is loaded in this process"""
    names = imported_names(open(os.path.abspath(__file__)).read())
    loaded = sorted(m for m in sys.modules if m.split(".")[0] in FORBIDDEN_MODULES)
    return [{"name": "the script imports only the standard library and numpy (its own import statements)", "pass": bool(names <= ALLOWED_IMPORTS), "detail": {"imports": sorted(names), "not allowed": sorted(names - ALLOWED_IMPORTS)}},
            {"name": "none of analyze_longer, analyze_longer_g, ms_lib, analyze_b, analyze_ms, ms_design is loaded in this process", "pass": bool(not loaded), "detail": {"loaded": loaded}}]


DECISION_KEYS = ("windows.D_W1.overall.value", "windows.D_W2.overall.value", "windows.F_W1.overall.value", "windows.F_W2.overall.value", "r_D.band.value", "r_F.band.value",
                 "hypothesis_D.n_runs_down", "hypothesis_F.n_runs_down", "in_range.W1.count", "in_range.W2.count", "hypothesis_D.condition_true", "hypothesis_D.condition_false", "hypothesis_F.condition_true", "hypothesis_F.condition_false")


def decision_values(V):
    """the recomputed numbers the verdict rules read (9.2): per arm and measure the window means, r_D, r_F, the number of runs down, the in-range counts and the conditions; H-L0 for mid4. A copy of numbers of the records, to be read at a glance."""
    out = {}
    for arm in ARM_DEF:
        for meas in ("P_roll", "P_1"):
            base = f"{arm}.{meas}"
            d = {k: V.v.get(f"{base}.{k}") for k in DECISION_KEYS}
            d["per_run_r_D"] = {r: V.v.get(f"{base}.r_D.per_run.{r}") for r in [f"{ARM_DEF[arm]['tag']}_s{s}" for s in ARM_DEF[arm]["seeds"]]}
            d["per_run_r_F"] = {r: V.v.get(f"{base}.r_F.per_run.{r}") for r in [f"{ARM_DEF[arm]['tag']}_s{s}" for s in ARM_DEF[arm]["seeds"]]}
            out[base] = d
    out["mid4.hypothesis_H_L0"] = {"condition_true": V.v.get("mid4.hypothesis_H_L0.condition_true"), "condition_false": V.v.get("mid4.hypothesis_H_L0.condition_false")}
    return out


def build_checks(longer, info, expected_n):
    checks = []
    for kind in ("parts", "reference_parts"):
        for p in info[kind]:
            checks.append({"name": f"sha256 of {os.path.basename(p['path'])} equals the one in longer.json", "pass": bool(p["sha256"] == p["sha256_in_longer_json"]), "detail": {"computed": p["sha256"][:16], "longer_json": (p["sha256_in_longer_json"] or "")[:16]}})
    checks += design_config_checks(longer)
    checks += independence_checks()
    lab_json = sorted((longer.get("labels") or {}))
    checks.append({"name": "the labels of the parts equal the labels of longer.json", "pass": bool(info["labels"] == lab_json), "detail": {"parts": len(info["labels"]), "longer_json": len(lab_json),
                   "only_in_parts": sorted(set(info["labels"]) - set(lab_json))[:10], "only_in_longer_json": sorted(set(lab_json) - set(info["labels"]))[:10]}})
    planned = [f"{d['tag']}_s{s}_e{e}" for d in ARM_DEF.values() for s in d["seeds"] for e in EVAL_EPOCHS]
    checks.append({"name": "every planned run-checkpoint (4 mid4 seeds and 2 all9 seeds x 13 epochs) is in the parts", "pass": bool(all(l in info["labels"] for l in planned)),
                   "detail": {"planned": len(planned), "missing": [l for l in planned if l not in info["labels"]][:10]}})
    checks.append({"name": "longer.json is complete (partial false, no missing label)", "pass": bool(longer.get("partial") is False and not longer.get("missing_labels")), "detail": {"partial": longer.get("partial"), "missing_labels": longer.get("missing_labels")}})
    bad = {k: n for k, n in info["episodes"].items() if n != expected_n}
    checks.append({"name": "the training logs of the twelve 15-epoch runs (four arms, seeds 0-2) were found", "pass": bool(len(info["old_logs"]) == len(OLD_ARMS) * len(OLD_SEEDS)),
                   "detail": {"found": len(info["old_logs"]), "expected": len(OLD_ARMS) * len(OLD_SEEDS)}})
    checks.append({"name": f"every array has {expected_n} episodes", "pass": bool(not bad), "detail": {"arrays_checked": len(info["episodes"]), "different": dict(list(bad.items())[:10])}})
    return checks


def run_compare(longer, train_dir=None, old_log_roots=None, tol=TOL, expected_n=100):
    """recompute and compare -> (report dict without the run block, Values, parts data)"""
    V, info, data = recompute(longer, train_dir, old_log_roots)
    cmp_ = compare(V, longer, tol)
    checks = build_checks(longer, info, expected_n)
    c = cmp_["counts"]
    ok_counts = bool(c["recomputed"] == c["stored_in_scope"] and c["missing_in_json"] == 0 and c["missing_in_recompute"] == 0 and c["over_tolerance"] == 0 and c["recomputed"] > 0)
    ok_checks = all(x["pass"] for x in checks)
    report = {"result": {"pass": bool(ok_counts and ok_checks), "exit_code": 0 if (ok_counts and ok_checks) else 1, "counts_agree_and_all_within_tolerance": ok_counts, "all_checks_pass": ok_checks, "tolerance": tol, "counts": c, "largest_abs_diff": cmp_["largest_abs_diff"],
                         "top_differences": cmp_["top_differences"], "missing_in_json": cmp_["missing_in_json"][:50], "missing_in_recompute": cmp_["missing_in_recompute"][:50]},
              "checks": checks, "decision_values_recomputed": decision_values(V), "groups": cmp_["groups"], "inputs": info, "scope": scope_report(longer), "records": cmp_["records"]}
    return report, V, data


def dumps_levels(obj, depth=0, flat_from=3):
    """json text: a dict or list is written one entry per line down to depth flat_from, a deeper one on a single line"""
    if depth >= flat_from or not isinstance(obj, (dict, list)) or not obj:
        return json.dumps(obj, allow_nan=False)
    pad, end = " " * (depth + 1), " " * depth
    if isinstance(obj, dict):
        return "{\n" + ",\n".join(f"{pad}{json.dumps(k)}: {dumps_levels(v, depth + 1, flat_from)}" for k, v in obj.items()) + f"\n{end}}}"
    return "[\n" + ",\n".join(f"{pad}{dumps_levels(v, depth + 1, flat_from)}" for v in obj) + f"\n{end}]"


def write_report(report, path, run):
    """the json file: the sections of the report, then "run" (time, versions) and "records" (one line per number)"""
    head = {k: v for k, v in report.items() if k != "records"}
    head["run"] = run
    text = dumps_levels(head)
    recs = ",\n".join(" " + json.dumps(r, allow_nan=False) for r in report["records"])
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path + ".tmp", "w") as f:
        f.write(text[:-2] + ',\n"records": [\n' + recs + "\n]\n}\n")
    os.replace(path + ".tmp", path)


def summary_line(report):
    r = report["result"]
    c = r["counts"]
    big = r["largest_abs_diff"]
    big_text = "n/a" if big["value"] is None else f"{big['value']:.3e} ({big['path']})"
    bad = [x["name"] for x in report["checks"] if not x["pass"]]
    return (f"recompute_longer_independent: {c['recomputed']} numbers recomputed, {c['stored_in_scope']} in the scope of longer.json, {c['matched']} matched, {c['missing_in_json']} missing in the json, "
            f"{c['missing_in_recompute']} missing in the recompute, {c['over_tolerance']} over {r['tolerance']:g}; largest |difference| {big_text}; "
            f"checks {len(report['checks']) - len(bad)} of {len(report['checks'])} pass{'' if not bad else ' (failed: ' + '; '.join(bad)[:300] + ')'}; {'PASS' if r['pass'] else 'FAIL'}")


# ------------------------------------------------------------------ the self test ------------------------------------------------------------------
class _Tally:
    """the counters of the self test. expect(cond, what) is one item. item(name) opens a block: an exception inside the block is one FAIL line that carries the exception text, and the next block runs.
    So a changed script makes the self test FAIL (exit code 1), it does not crash it (exit code 2). quiet: the lines are kept, not printed (the item that tests this class)"""

    def __init__(self, quiet=False):
        self.n, self.ok, self.quiet, self.lines = 0, True, quiet, []

    def say(self, line):
        self.lines.append(line)
        if not self.quiet:
            print(line)

    def expect(self, cond, what):
        self.n += 1
        self.ok = self.ok and bool(cond)
        self.say(("ok:   " if cond else "FAIL: ") + what)

    def item(self, name):
        return _Block(self, name)


class _Block:
    def __init__(self, tally, name):
        self.tally, self.name = tally, name

    def __enter__(self):
        return self

    def __exit__(self, etype, evalue, tb):
        if etype is None or not issubclass(etype, Exception):
            return False
        while tb.tb_next is not None:
            tb = tb.tb_next
        self.tally.n += 1
        self.tally.ok = False
        self.tally.say(f"FAIL: {self.name}: raised {evalue!r} (in {tb.tb_frame.f_code.co_name}, line {tb.tb_lineno})")
        return True


def write_part(path, labels, sizes, arrays, gpu="synthetic"):
    """a small part for the self test: arrays[(size, kind)] = array; meta lists the labels"""
    out = {"meta": np.array(json.dumps({"models": {l: ["m", 10] for l in labels}, "gpu_name": gpu}))}
    for size in sizes:
        n = len(arrays[(size, "px/real")])
        out[f"{size}/kf"] = np.arange(n)
    for (size, kind), a in arrays.items():
        out[f"{size}/{kind}"] = np.asarray(a, dtype=np.float64)
    np.savez(path, **out)


def selftest(work_dir, longer_path, mutation=True, keep=False):
    """-> exit code (0 all items pass, 1 one failed or raised). The files it writes (small parts, a copy of the script, json copies) are in a fresh folder under work_dir, removed at the end unless keep"""
    os.makedirs(work_dir, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix="recompute_selftest_", dir=work_dir)   # a fresh folder: nothing else in --work_dir is touched
    try:
        return _selftest(tmp, longer_path, mutation)
    except Exception as e:   # outside every block: still a FAIL line and exit code 1, not a crash
        print(f"FAIL: the self test itself raised {e!r}")
        return 1
    finally:
        if not keep:
            shutil.rmtree(tmp, ignore_errors=True)


def _selftest(work_dir, longer_path, mutation):
    T = _Tally()
    expect, item = T.expect, T.item
    print(f"selftest: files under {work_dir}")
    # ---- 1. a hand-made part with known P_roll, P_1, E1, M-MSE (three episodes; cells that must not enter are huge)
    with item("hand part"):
        n_ep = 3
        real = np.full((n_ep, 13), 1000.0)
        real[:, 0] = 5.0
        px = np.full((n_ep, 13), 1100.0)
        px[:, 0] = 1e9                       # step 0 must not enter P_roll
        ahead = np.full((n_ep, 13), 900.0)
        ahead[:, 0] = np.nan
        ahead[:, 1] = 1e9                    # step 1 must not enter P_1 (steps 2..12)
        copy_rows = np.array([[1.0], [10.0], [100.0]]) * np.ones((n_ep, 13))
        copy_rows[:, 0] = np.nan
        z1 = np.array([[0.3], [0.5], [0.7]]) * copy_rows
        z1[2, 5] = np.nan                    # a NaN cell is left out (episode 2 is constant, so E1 stays the same)
        mm = np.array([[0.01], [0.02], [0.03]]) * np.ones((n_ep, 13))
        mm[:, 0] = np.nan
        arr = {}
        for size, f_roll in (("a060", 1.0), ("ind", 0.8)):
            arr.update({(size, "px/real"): real, (size, "px/recon"): real * 1.02, (size, "z1/copy"): copy_rows, (size, "px/lab"): px * f_roll, (size, "ahead1/lab"): ahead * f_roll, (size, "z1/lab"): z1, (size, "mmse/lab"): mm})
        ptest = os.path.join(work_dir, "hand_part.npz")
        write_part(ptest, ["lab"], ["a060", "ind"], arr)
        part = Part(ptest)
        hand = recompute_part(part)["lab"]
        r1, r2 = hand["a060"], hand["ind"]
        expect(abs(r1["P_roll"] - 1.1) < 1e-13 and abs(r2["P_roll"] - 0.88) < 1e-13, f"hand part: P_roll = 1.1 and 0.88 from steps 1..12 only ({r1['P_roll']:.15f}, {r2['P_roll']:.15f})")
        expect(abs(r1["P_1"] - 0.9) < 1e-13 and abs(r2["P_1"] - 0.72) < 1e-13, f"hand part: P_1 = 0.9 and 0.72 from steps 2..12 only ({r1['P_1']:.15f}, {r2['P_1']:.15f})")
        expect(abs(r1["E1"] - 0.5) < 1e-13, f"hand part: E1 = mean of the per-episode ratios (0.3, 0.5, 0.7) = 0.5, not the pooled ratio 0.678 ({r1['E1']:.15f}); the NaN cell is left out")
        expect(abs(r1["M_MSE"] - 20.0) < 1e-12, f"hand part: M-MSE = 1e3 x mean of (0.01, 0.02, 0.03) = 20 ({r1['M_MSE']:.15f})")
        rr = reference_rows([part])["a060"]
        expect(rr["real_P_roll"] == 1.0 and rr["real_P_1"] == 1.0 and rr["real_E1"] == 0.0 and rr["copy_E1"] == 1.0 and abs(rr["recon_P_roll"] - 1.02) < 1e-13 and abs(rr["recon_P_1"] - 1.02) < 1e-13,
               "hand part: Real rows 1, 1, 0, copy E1 1, Enc->Dec 1.02")
    # ---- 2. the plain loops against numpy one-liners written for this test (random arrays with the NaN cells of the real parts)
    with item("random part"):
        rng = np.random.default_rng(7)
        shape = (100, 13)
        real = rng.uniform(900, 1100, shape)
        px = real * rng.uniform(0.8, 1.3, shape)
        ahead = real * rng.uniform(0.9, 1.1, shape)
        ahead[:, 0] = np.nan
        cp = rng.uniform(0.5, 2.0, shape)
        cp[:, 0] = np.nan
        z1 = cp * rng.uniform(0.2, 0.9, shape)
        z1[:, 0] = np.nan
        z1[3, 4], z1[40, 12], cp[8, 2] = np.nan, np.nan, np.nan
        mm = rng.uniform(0.001, 0.05, shape)
        mm[:, 0] = np.nan
        mm[10, 7] = np.nan
        pr = os.path.join(work_dir, "random_part.npz")
        write_part(pr, ["lab"], ["a060"], {("a060", "px/real"): real, ("a060", "px/lab"): px, ("a060", "ahead1/lab"): ahead, ("a060", "z1/lab"): z1, ("a060", "z1/copy"): cp, ("a060", "mmse/lab"): mm})
        got = recompute_part(Part(pr))["lab"]["a060"]
        want = {"P_roll": px[:, 1:13].sum() / real[:, 1:13].sum(), "P_1": ahead[:, 2:13].sum() / real[:, 2:13].sum(), "E1": np.mean(np.nanmean(z1[:, 1:13], 1) / np.nanmean(cp[:, 1:13], 1)), "M_MSE": np.mean(1e3 * np.nanmean(mm[:, 1:13], 1))}
        worst = max(abs(got[k] - want[k]) for k in want)
        expect(worst < 1e-12, f"random part (100 episodes, NaN cells): the four measures equal numpy one-liners (largest difference {worst:.1e})")
    # ---- 3. the arithmetic of the windows on hand inputs (point values)
    runs4 = ["r0", "r1", "r2", "r3"]

    def make(f, runs=runs4, sizes=MID4, epochs=EVAL_EPOCHS):
        return {r: {e: {s: f(r, e, s) for s in sizes} for e in epochs} for r in runs}
    with item("window arithmetic: all epochs equal"):
        a = arm_arithmetic(make(lambda r, e, s: 1.07), runs4, MID4, 3)["flat"]
        expect(abs(a["windows.F_W1.overall.value"]) < 1e-15 and abs(a["windows.F_W2.overall.value"]) < 1e-15, "all epochs equal: F_W1 = F_W2 = 0")
        expect(a["r_F.defined"] is False and a["r_F.band"] is None and a["hypothesis_F.undefined"] is True and a["hypothesis_F.condition_true"] is False and a["hypothesis_F.condition_false"] is False, "all epochs equal: r_F is not defined, neither condition")
        expect(abs(a["windows.D_W1.overall.value"] - 0.07) < 1e-12 and abs(a["r_D.band.value"] - 1.0) < 1e-12 and a["hypothesis_D.condition_true"] is False and a["hypothesis_D.condition_false"] is True, "all epochs equal: D = 0.07, r_D = 1, H-L1 false condition")
    with item("window arithmetic: r_D = 0.5"):
        a = arm_arithmetic(make(lambda r, e, s: 1.0 + (0.125 if e <= 15 else 0.0625)), runs4, MID4, 3)["flat"]
        expect(a["r_D.band.value"] == 0.5 and a["hypothesis_D.condition_true"] is True and a["hypothesis_D.condition_false"] is False and a["hypothesis_D.n_runs_down"] == 4, "W2 error half of W1: r_D = 0.5 (included), four runs down, true condition")
    with item("window arithmetic: r_D = 0.8"):
        a = arm_arithmetic(make(lambda r, e, s: 1.0 + (0.3125 if e <= 15 else 0.25)), runs4, MID4, 3)["flat"]
        expect(a["r_D.band.value"] == 0.8 and a["hypothesis_D.condition_false"] is True and a["hypothesis_D.condition_true"] is False, "r_D = 0.8: false condition (included)")
    with item("window arithmetic: r_D = 0.6"):
        a = arm_arithmetic(make(lambda r, e, s: 1.0 + (0.3125 if e <= 15 else 0.1875)), runs4, MID4, 3)["flat"]
        expect(abs(a["r_D.band.value"] - 0.6) < 1e-12 and a["hypothesis_D.condition_true"] is False and a["hypothesis_D.condition_false"] is False, "r_D = 0.6: neither condition")
    with item("window arithmetic: a run with equal windows"):
        a = arm_arithmetic(make(lambda r, e, s: 1.0 + (0.125 if e <= 15 else (0.125 if r == "r0" else 0.0))), runs4, MID4, 3)["flat"]
        expect(a["r_D.per_run_direction_W2_below_W1.r0"] is False and a["hypothesis_D.n_runs_down"] == 3 and a["r_D.band.value"] == 0.25 and a["hypothesis_D.condition_true"] is True, "a run with equal windows is not down (strict); three runs down, r_D = 0.25: true condition")
    with item("window arithmetic: two runs down only"):
        a = arm_arithmetic(make(lambda r, e, s: 1.0 + (0.125 if e <= 15 else (0.0 if r in ("r1", "r2") else 0.125))), runs4, MID4, 3)["flat"]
        expect(a["hypothesis_D.n_runs_down"] == 2 and a["r_D.band.value"] == 0.5 and a["hypothesis_D.condition_true"] is False, "r_D = 0.5 with two runs down only: the true condition fails")
    with item("window arithmetic: alternating series"):
        a = arm_arithmetic(make(lambda r, e, s: 1.0 + (0.02 * (-1) ** e if e <= 15 else 0.01 * (-1) ** e)), runs4, MID4, 3)["flat"]
        expect(abs(a["windows.F_W1.overall.value"] - 0.04) < 1e-12 and abs(a["windows.F_W2.overall.value"] - 0.02) < 1e-12 and abs(a["r_F.band.value"] - 0.5) < 1e-12 and a["windows.F_W1.n_values"] == 20, "alternating series: dP W1 0.04, W2 0.02, r_F 0.5, twenty values per window")
        expect(f"windows.F_W1.per_run_epoch.r0.11.value" in a and "windows.F_W1.per_run_epoch.r0.10.value" not in a and "windows.F_W2.per_run_epoch.r0.26.value" in a, "dP pairs: 10->11 ... 14->15 and 25->26 ... 29->30 (no value at epoch 10 or 25)")
    with item("window arithmetic: in-range counts, upper end"):
        a = arm_arithmetic(make(lambda r, e, s: 1.10 if (r == "r0" and e == 12) else (1.1000001 if (r == "r1" and e == 11) else 1.0)), runs4, MID4, 3)["flat"]
        expect(a["in_range.W1.count"] == 19 and a["in_range.W2.count"] == 20 and a["in_range.W1.available"] == 20 and a["in_range.W1.planned"] == 20, "in-range counts: 1.10 inside, 1.1000001 outside (19 of 20 in W1, 20 of 20 in W2)")
    with item("window arithmetic: in-range counts, both ends"):
        edge = {("r0", 12, "a060"): 0.90, ("r1", 11, "a080"): 0.8999999, ("r2", 27, "a125"): 1.10, ("r3", 28, "a160"): 1.1000001}   # one value in one size of one run-checkpoint each
        a = arm_arithmetic(make(lambda r, e, s: edge.get((r, e, s), 1.0)), runs4, MID4, 3)["flat"]
        expect(a["in_range.W1.count"] == 19 and a["in_range.W1.available"] == 20 and a["in_range.W2.count"] == 19 and a["in_range.W2.available"] == 20,
               "in-range counts at both ends: 0.90 inside and 0.8999999 outside (19 of 20 in W1), 1.10 inside and 1.1000001 outside (19 of 20 in W2)")
    with item("window arithmetic: all9 in-range"):
        a = arm_arithmetic(make(lambda r, e, s: 1.2 if s == "a248" else 1.0, runs=["q0", "q1"], sizes=SIZES), ["q0", "q1"], SIZES, 2)["flat"]
        expect(a["in_range.W1.count"] == 0 and a["in_range.W1.planned"] == 10, "all9: one size out of 0.90-1.10 makes the run-checkpoint not in range (planned 10)")
    with item("window arithmetic: a missing run-checkpoint"):
        P_inc = make(lambda r, e, s: 1.0 + (0.10 if e <= 15 else 0.05))
        del P_inc["r3"][27]
        res = arm_arithmetic(P_inc, runs4, MID4, 3)
        a = res["flat"]
        expect(a["hypothesis_D.condition_true"] is None and a["hypothesis_D.condition_false"] is None and a["windows.D_W2.complete"] is False and a["windows.D_W2.missing"] == [["r3", 27]] and "hypothesis_D.undefined" not in a,
               "a missing run-checkpoint: window incomplete, conditions None")
    with item("H-L0 from H-L1 and H-L2"):
        expect(hypothesis_h_l0({"condition_true": False, "condition_false": True}, {"condition_true": False, "condition_false": True}) == (True, False)
               and hypothesis_h_l0({"condition_true": True, "condition_false": False}, {"condition_true": False, "condition_false": False}) == (False, True)
               and hypothesis_h_l0({"condition_true": None, "condition_false": None}, {"condition_true": False, "condition_false": False}) == (None, None), "H-L0 from H-L1 and H-L2")
    with item("import scan"):
        expect(imported_names("import numpy as np\nfrom ms_lib import x\nimport analyze_ms.sub\nm = __import__('os')") == {"numpy", "ms_lib", "analyze_ms", "__import__"}
               and imported_names(open(os.path.abspath(__file__)).read()) <= ALLOWED_IMPORTS and all(x["pass"] for x in independence_checks()),
               "the import scan finds from-imports, dotted imports and __import__; this script imports only the standard library and numpy, and loads none of the analysis modules")

    # ---- 3b. the parts of the verdict rules that the real values do not move: H-L0 from P_roll, VL5, the block decision_values_recomputed (hand inputs; the real values give the same booleans or the same flags)
    def curve(a1, a2, c):
        """P - 1 of one run as a function of the epoch: +-a1 alternating up to epoch 15 (D_W1 = a1, dP_W1 = 2 a1), 0 at epoch 20, a2 + c (e - 25) from epoch 25 (D_W2 = a2 + 3 c, dP_W2 = c)"""
        return lambda e: (-1) ** e * a1 if e <= 15 else (0.0 if e < 25 else a2 + c * (e - 25))

    def hand_M(fr, f1):
        """the labels of both arms (every seed, every evaluated epoch, nine sizes) with P_roll = 1 + fr(arm, seed)(epoch) and P_1 = 1 + f1(arm, seed)(epoch)"""
        return {f"{d['tag']}_s{s}_e{e}": {z: {"P_roll": 1.0 + fr(arm, s)(e), "P_1": 1.0 + f1(arm, s)(e)} for z in SIZES} for arm, d in ARM_DEF.items() for s in d["seeds"] for e in EVAL_EPOCHS}
    with item("H-L0 is read from P_roll"):
        cond_false_both, cond_true_both = curve(0.05, 0.0, 0.1), curve(0.1, 0.02, 0.005)   # r_D 6.0 and r_F 1.0 (both >= 0.8) / r_D 0.35 and r_F 0.025 (both <= 0.5, every run down)
        for what, fr_, f1_, want_h0, want_roll in (("P_roll: H-L1 and H-L2 both false, P_1: both true", cond_false_both, cond_true_both, (True, False), (False, True)),
                                                    ("P_roll: H-L1 and H-L2 both true, P_1: both false", cond_true_both, cond_false_both, (False, True), (True, False))):
            V_ = Values()
            emit_arms(V_, hand_M(lambda arm, s: fr_, lambda arm, s: f1_))
            g = V_.v.get
            roll = (g("mid4.P_roll.hypothesis_D.condition_true"), g("mid4.P_roll.hypothesis_D.condition_false"), g("mid4.P_roll.hypothesis_F.condition_true"), g("mid4.P_roll.hypothesis_F.condition_false"))
            one = (g("mid4.P_1.hypothesis_D.condition_true"), g("mid4.P_1.hypothesis_D.condition_false"), g("mid4.P_1.hypothesis_F.condition_true"), g("mid4.P_1.hypothesis_F.condition_false"))
            expect(roll == (want_roll[0], want_roll[1], want_roll[0], want_roll[1]) and one == (want_roll[1], want_roll[0], want_roll[1], want_roll[0])
                   and (g("mid4.hypothesis_H_L0.condition_true"), g("mid4.hypothesis_H_L0.condition_false")) == want_h0,
                   f"H-L0 comes from the P_roll conditions, not the P_1 ones ({what}): H-L0 true {g('mid4.hypothesis_H_L0.condition_true')}, false {g('mid4.hypothesis_H_L0.condition_false')}")
    with item("VL5 rules"):
        levels = {"a026": 0.20, "a040": 0.25, "a060": 0.31, "a080": 0.42, "ind": 0.30, "a125": 0.53, "a160": 0.64, "a200": 0.35, "a248": 0.40}   # a different E1 level at every size: a wrong size is seen
        thr_ = {z: levels[z] + 0.03 for z in ("a060", "a080", "a125", "a160")}                                                                       # level + 0.03, as test B's VB1
        cases = {"mid4L_s0_e1": {("a060", "P_1"): 0.95, ("a060", "P_roll"): 0.90, ("a060", "E1"): thr_["a060"], ("a080", "P_1"): 1.05, ("a080", "P_roll"): 1.10, ("a080", "E1"): thr_["a080"],
                                 ("a125", "P_1"): 0.95, ("a125", "P_roll"): 1.10, ("a125", "E1"): thr_["a125"], ("a160", "P_1"): 1.05, ("a160", "P_roll"): 0.90, ("a160", "E1"): thr_["a160"]},
                 "mid4L_s0_e2": {("a060", "P_1"): 0.9499999, ("a060", "P_roll"): 0.8999999, ("a060", "E1"): thr_["a060"] + 1e-9, ("a080", "P_1"): 1.0500001, ("a080", "P_roll"): 1.1000001, ("a125", "E1"): thr_["a125"] + 1e-9},
                 "mid4L_s0_e3": {("a125", "E1"): thr_["a125"] + 0.1},
                 "mid4L_s0_e4": {("ind", "P_1"): 2.0, ("a026", "E1"): 99.0},
                 "all9_s1_e1": {**{(z, "E1"): 99.0 for z in ("a026", "a040", "ind", "a200", "a248")}, **{(z, "E1"): thr_[z] for z in thr_}},
                 "all9_s1_e2": {("a060", "E1"): thr_["a060"] + 0.1},
                 "all9_s1_e3": {("a248", "P_roll"): 1.2},
                 "all9_s1_e4": {("a026", "P_1"): 0.9}}
        M_ = {lab: {z: {"E1": levels[z], "P_1": 1.0, "P_roll": 1.0} for z in SIZES} for lab in cases}
        for lab, changes in cases.items():
            for (z, k), v in changes.items():
                M_[lab][z][k] = v
        V_ = Values()
        emit_vl5(V_, M_, levels)
        pre_ = "checks.VL5_trained_sizes."

        def cell(lab, z, k):
            return V_.v.get(f"{pre_}rows.{lab}.{z}.{k}", "no value")
        flags = lambda lab, z: tuple(cell(lab, z, k) for k in ("P_1_ok", "P_roll_ok", "E1_ok", "pass"))
        m4 = ("a060", "a080", "a125", "a160")
        expect(all(flags("mid4L_s0_e1", z) == (True, True, True, True) for z in m4) and V_.v[f"{pre_}rows.mid4L_s0_e1.pass"] is True and all(cell("mid4L_s0_e1", z, "E1_max") == levels[z] + 0.03 for z in m4),
               "VL5 mid4, every end just inside (P_1 0.95 and 1.05, P_roll 0.90 and 1.10, E1 = level + 0.03): every flag true, the row passes, E1_max = level + 0.03")
        expect(flags("mid4L_s0_e2", "a060") == (False, False, False, False) and flags("mid4L_s0_e2", "a080") == (False, False, True, False) and flags("mid4L_s0_e2", "a125") == (True, True, False, False)
               and flags("mid4L_s0_e2", "a160") == (True, True, True, True) and V_.v[f"{pre_}rows.mid4L_s0_e2.pass"] is False,
               "VL5 mid4, every end just outside (P_1 0.9499999 and 1.0500001, P_roll 0.8999999 and 1.1000001, E1 = threshold + 1e-9): each flag false at its own cell")
        expect([flags("mid4L_s0_e3", z) for z in m4] == [(True, True, True, True), (True, True, True, True), (True, True, False, False), (True, True, True, True)] and V_.v[f"{pre_}rows.mid4L_s0_e3.pass"] is False,
               "VL5 mid4: E1 over its threshold alone makes the size and the row fail (P_1 and P_roll inside)")
        expect(all(flags("mid4L_s0_e4", z) == (True, True, True, True) for z in m4) and V_.v[f"{pre_}rows.mid4L_s0_e4.pass"] is True and cell("mid4L_s0_e4", "ind", "P_1") == "no value" and cell("mid4L_s0_e4", "a026", "E1") == "no value",
               "VL5 mid4 reads the four trained sizes only (no row for ind or a026, whose values are outside)")
        nolevel = ("a026", "a040", "ind", "a200", "a248")
        expect(all(flags("all9_s1_e1", z) == (True, True, None, True) and cell("all9_s1_e1", z, "E1_max") is None for z in nolevel) and all(flags("all9_s1_e1", z) == (True, True, True, True) for z in m4) and V_.v[f"{pre_}rows.all9_s1_e1.pass"] is True,
               "VL5 all9: E1 is read at the four sizes with a level only (E1 99 at the five others: flag and threshold null, the size passes)")
        expect(flags("all9_s1_e2", "a060") == (True, True, False, False) and V_.v[f"{pre_}rows.all9_s1_e2.pass"] is False, "VL5 all9: E1 over its threshold at a size with a level fails the size and the row")
        expect(flags("all9_s1_e3", "a248") == (True, False, None, False) and flags("all9_s1_e4", "a026") == (False, True, None, False) and V_.v[f"{pre_}rows.all9_s1_e3.pass"] is False and V_.v[f"{pre_}rows.all9_s1_e4.pass"] is False,
               "VL5 all9: P_1 and P_roll are read at all nine sizes (P_roll 1.2 at a248 and P_1 0.9 at a026 fail)")
        expect(V_.v[f"{pre_}n_rows"] == 8 and V_.v[f"{pre_}n_pass"] == 3, f"VL5: n_rows {V_.v[f'{pre_}n_rows']} of 8, n_pass {V_.v[f'{pre_}n_pass']} of 3 (mid4 two, all9 one)")
    with item("decision_values_recomputed"):
        SEEDS_, KEYS_ = {"mid4": [0, 1, 2, 3], "all9": [1, 2]}, ["windows.D_W1.overall.value", "windows.D_W2.overall.value", "windows.F_W1.overall.value", "windows.F_W2.overall.value", "r_D.band.value", "r_F.band.value",
                                                                  "hypothesis_D.n_runs_down", "hypothesis_F.n_runs_down", "in_range.W1.count", "in_range.W2.count", "hypothesis_D.condition_true", "hypothesis_D.condition_false",
                                                                  "hypothesis_F.condition_true", "hypothesis_F.condition_false"]
        # (a1, a2 per run, c) of curve(); D_W1 = a1, D_W2 of a run = a2 + 3 c, dP_W1 = 2 a1, dP_W2 = c. One run of each block goes the other way in D (a2 large), so that D and dP differ in the counts of runs down and in the in-range counts
        pars = {("mid4", "P_roll"): (0.08, [0.03, 0.03, 0.03, 0.12], 0.01), ("mid4", "P_1"): (0.11, [0.02, 0.25, 0.02, 0.02], 0.015), ("all9", "P_roll"): (0.05, [0.01, 0.01], 0.002), ("all9", "P_1"): (0.06, [0.3, 0.02], 0.004)}
        need_ = {"mid4": 3, "all9": 2}
        V_ = Values()
        emit_arms(V_, hand_M(lambda arm, s: curve(pars[(arm, "P_roll")][0], pars[(arm, "P_roll")][1][SEEDS_[arm].index(s)], pars[(arm, "P_roll")][2]),
                             lambda arm, s: curve(pars[(arm, "P_1")][0], pars[(arm, "P_1")][1][SEEDS_[arm].index(s)], pars[(arm, "P_1")][2])))
        dv = decision_values(V_)
        bad, apart, some_in, some_down = [], [], [], []
        for (arm, meas), (a1, a2s, c) in pars.items():
            base_ = f"{arm}.{meas}"
            d2 = [a + 3 * c for a in a2s]
            want = {"windows.D_W1.overall.value": a1, "windows.D_W2.overall.value": sum(d2) / len(d2), "windows.F_W1.overall.value": 2 * a1, "windows.F_W2.overall.value": c, "hypothesis_D.n_runs_down": sum(1 for x in d2 if x < a1),
                    "hypothesis_F.n_runs_down": len(a2s) if c < 2 * a1 else 0, "in_range.W1.count": 5 * len(a2s) if a1 <= 0.10 else 0, "in_range.W2.count": 5 * sum(1 for a in a2s if a + 5 * c <= 0.10)}
            want["r_D.band.value"], want["r_F.band.value"] = want["windows.D_W2.overall.value"] / a1, c / (2 * a1)
            for kind, rk in (("D", "r_D.band.value"), ("F", "r_F.band.value")):
                want[f"hypothesis_{kind}.condition_true"] = bool(want[rk] <= 0.5 and want[f"hypothesis_{kind}.n_runs_down"] >= need_[arm])
                want[f"hypothesis_{kind}.condition_false"] = bool(want[rk] >= 0.8)
            runs_ = [f"{ARM_DEF[arm]['tag']}_s{s}" for s in SEEDS_[arm]]
            got_ = dv.get(base_, {})
            if set(got_) != set(KEYS_) | {"per_run_r_D", "per_run_r_F"}:
                bad.append((base_, "keys", sorted(set(got_) ^ (set(KEYS_) | {"per_run_r_D", "per_run_r_F"}))[:3]))
                continue
            for k in KEYS_:
                w, v = want[k], got_[k]
                if not ((v is w) if isinstance(w, bool) else (isinstance(v, (int, float)) and not isinstance(v, bool) and abs(v - w) <= 1e-12)):
                    bad.append((base_, k, v, w))
                if got_[k] != V_.v[f"{base_}.{k}"]:
                    bad.append((base_, k, "differs from the record of the same path"))
            for kind, per_run in (("D", [(a + 3 * c) / a1 for a in a2s]), ("F", [c / (2 * a1)] * len(a2s))):
                got_runs = got_[f"per_run_r_{kind}"]
                if list(got_runs) != runs_ or any(abs(got_runs[r] - w) > 1e-12 for r, w in zip(runs_, per_run)):
                    bad.append((base_, f"per_run_r_{kind}", got_runs, per_run))
            apart += [want["windows.D_W1.overall.value"] != want["windows.F_W1.overall.value"], want["windows.D_W2.overall.value"] != want["windows.F_W2.overall.value"], want["r_D.band.value"] != want["r_F.band.value"],
                      want["windows.D_W1.overall.value"] != want["windows.D_W2.overall.value"], want["windows.F_W1.overall.value"] != want["windows.F_W2.overall.value"]]
            some_in.append(want["in_range.W1.count"] != want["in_range.W2.count"])
            some_down.append(want["hypothesis_D.n_runs_down"] != want["hypothesis_F.n_runs_down"])
        expect(not bad and set(dv) == {"mid4.P_roll", "mid4.P_1", "all9.P_roll", "all9.P_1", "mid4.hypothesis_H_L0"}, "decision_values_recomputed on a hand input equals the closed forms (window means, r_D, r_F, runs down, in-range counts, conditions, r per run) and the records of the same paths" + ("" if not bad else f": {bad[:3]}"))
        expect(all(apart) and sum(some_in) >= 3 and sum(some_down) >= 3 and dv["mid4.hypothesis_H_L0"] == {"condition_true": False, "condition_false": True},
               "decision_values_recomputed: the hand input separates D from dP and W1 from W2 (window means, r_D and r_F in all four blocks; the in-range counts and the runs down in at least three), so a swap is seen; H-L0 of the mid4 P_roll block false / true")

    # ---- 4. the scope patterns and the comparison on a small json
    with item("scope and compare on a small json"):
        stored = {"columns": {"l": {"a060": {"P_roll": {"value": 1.0, "lo": 0.9, "hi": 1.1, "nan_draws": 0}, "u_law_roll": {"value": 0.3}}}}, "mid4": {"P_roll": {"in_range": {"W1": {"count": 12, "available": 20, "planned": 20}}, "runs": ["a"]}},
                  "gaps": {"untrained_gap": {"ref": {"ep10": {"seeds": [0, 1], "cells": {"a026": {"case": "T"}}}}}}, "labels": {"l": {"epoch": 10}}}
        keys = [".".join(p) for p, _ in leaves(stored)]
        inside = sorted(k for k in keys if in_scope(k))
        expect(inside == ["columns.l.a060.P_roll.value", "gaps.untrained_gap.ref.ep10.cells.a026.case", "gaps.untrained_gap.ref.ep10.seeds", "mid4.P_roll.in_range.W1.available", "mid4.P_roll.in_range.W1.count", "mid4.P_roll.in_range.W1.planned"],
               "scope: values, counts, case and seeds are in; lo, hi, nan_draws, u_law, runs and labels are out")
        Vm = Values()
        for k, v in (("columns.l.a060.P_roll.value", 1.0 + 4e-10), ("gaps.untrained_gap.ref.ep10.cells.a026.case", "T"), ("gaps.untrained_gap.ref.ep10.seeds", [0, 1]), ("mid4.P_roll.in_range.W1.available", 20),
                     ("mid4.P_roll.in_range.W1.count", 12), ("mid4.P_roll.in_range.W1.planned", 20)):
            Vm.put(k, v)
        c = compare(Vm, stored)
        expect(c["counts"] == {"recomputed": 6, "stored_in_scope": 6, "matched": 6, "missing_in_json": 0, "missing_in_recompute": 0, "over_tolerance": 0} and abs(c["largest_abs_diff"]["value"] - 4e-10) < 1e-15, "compare: 6 numbers, all matched (4e-10 is inside 1e-9)")
        Vm.v["columns.l.a060.P_roll.value"] = 1.0 + 2e-9
        c = compare(Vm, stored)
        expect(c["counts"]["over_tolerance"] == 1 and c["largest_abs_diff"]["path"] == "columns.l.a060.P_roll.value", "compare: a difference of 2e-9 is over the tolerance")
        Vm.v["columns.l.a060.P_roll.value"] = 1.0
        Vm.v["mid4.P_roll.in_range.W1.count"] = 13
        Vm.v["gaps.untrained_gap.ref.ep10.cells.a026.case"] = "I"
        Vm.v["gaps.untrained_gap.ref.ep10.seeds"] = [0, 2]
        c = compare(Vm, stored)
        expect(c["counts"]["over_tolerance"] == 3, "compare: a count, a string and a list that differ are over the tolerance")
        Vm.v["mid4.P_roll.in_range.W1.count"] = True
        expect(compare(Vm, stored)["counts"]["over_tolerance"] == 3 and same(True, 1, TOL) == (False, 1.0) and same(None, None, TOL) == (True, 0.0) and same(None, 0.0, TOL) == (False, 1.0), "compare: a bool is not a number, None equals None only")
        del Vm.v["mid4.P_roll.in_range.W1.count"]
        c = compare(Vm, stored)
        expect(c["counts"]["missing_in_recompute"] == 1 and c["missing_in_recompute"] == ["mid4.P_roll.in_range.W1.count"], "compare: a number of the json that is not recomputed is counted")
        Vm.put("mid4.P_roll.in_range.W2.count", 3)
        c = compare(Vm, stored)
        expect(c["counts"]["missing_in_json"] == 1 and c["missing_in_json"] == ["mid4.P_roll.in_range.W2.count"], "compare: a recomputed number that the json has not is counted")
    # ---- 5. the real inputs
    try:
        longer = json.load(open(longer_path))
    except (OSError, ValueError) as e:
        expect(False, f"longer.json cannot be read for the real-input checks: {e!r}")
        print(f"selftest: {T.n} checks, FAILED")
        return 1
    with item("real inputs against longer.json"):
        V, info, data = recompute(longer)
        rep = compare(V, longer)
        c = rep["counts"]
        expect(c["over_tolerance"] == 0 and c["missing_in_json"] == 0 and c["missing_in_recompute"] == 0 and c["recomputed"] == c["stored_in_scope"] and c["recomputed"] > 1000,
               f"real inputs against {os.path.basename(longer_path)}: {c['recomputed']} numbers, {c['matched']} matched, largest difference {rep['largest_abs_diff']['value']:.1e}")
    with item("constants of the design"):
        cfgs = design_config_checks(longer)
        expect(all(x["pass"] for x in cfgs), f"the constants of the design equal the config of longer.json ({len(cfgs)} items)")
    # test B (b.json) and Stage 2 (stage2.json): the same formulas on the stored values of earlier code
    with item("test B part (b.json)"):
        b = json.load(open(B_JSON))
        MB = recompute_part(Part(b["inputs"]["b_part"]["path"]))
        worst, cells = 0.0, 0
        for lab, by_size in b["columns"].items():
            for size, cc in by_size.items():
                for key in ("P_roll", "P_1", "E1"):
                    worst, cells = max(worst, abs(MB[lab][size][key] - cc[key]["value"])), cells + 1
        expect(cells == len(b["columns"]) * 9 * 3 and cells > 0 and worst <= TOL, f"test B part: P_roll, P_1, E1 of {len(b['columns'])} labels at nine sizes equal b.json ({cells} numbers, largest difference {worst:.1e})")
        ref, e1_level = b["reference"], b["reference"]["L_ref_E1"]
        worst, cells = 0.0, 0
        for lab, by_size in b["columns"].items():
            for size in ref["size_table_9_2"]:
                for key, tag, meas in (("u_law_roll", "Q_law_roll", "P_roll"), ("u_law_one", "Q_law_one", "P_1")):
                    u = math.log(MB[lab][size][meas]) / math.log(ref["size_table_9_2"][size][tag])
                    worst, cells = max(worst, abs(u - by_size[size][key]["value"])), cells + 1
            for size in ("a026", "a040", "ind", "a200", "a248"):
                tab = ref["e1_table_9_4"][size]
                if size == "ind":
                    shift = 0.5 * ((MB[lab]["a080"]["E1"] - e1_level["a080"]) + (MB[lab]["a125"]["E1"] - e1_level["a125"]))
                    v = (MB[lab]["ind"]["E1"] - (tab["L"] + shift)) / tab["D_law"]
                else:
                    v = (MB[lab][size]["E1"] - tab["L"]) / tab["D_law"]
                worst, cells = max(worst, abs(v - by_size[size]["v"]["value"])), cells + 1
        expect(cells == len(b["columns"]) * 13 and worst <= TOL, f"test B part: u_law (four sizes, rollout and one step) and v (five sizes) from the stored reference numbers equal b.json ({cells} numbers, largest difference {worst:.1e})")
    with item("Stage 2 parts (stage2.json) and results_seeds.json"):
        s2 = json.load(open(STAGE2_JSON))
        MS_, rows_parts, worst, cells = {}, [Part(p["path"]) for p in s2["inputs"]["parts"]], 0.0, 0
        for p in rows_parts:
            MS_.update(recompute_part(p))
        for size, by_label in s2["rows"].items():
            for lab, cell_ in by_label.items():
                if lab in ("real", "recon", "copy"):
                    continue
                for key in ("P_roll", "P_1", "E1", "M_MSE"):
                    worst, cells = max(worst, abs(MS_[lab][size][key] - cell_[key]["value"])), cells + 1
        rr = reference_rows(rows_parts)
        for size, by_label in s2["rows"].items():
            for key, mine in (("P_roll", rr[size]["recon_P_roll"]), ("P_1", rr[size]["recon_P_1"])):
                worst, cells = max(worst, abs(mine - by_label["recon"][key]["value"])), cells + 1
            worst, cells = max(worst, abs(rr[size]["copy_E1"] - by_label["copy"]["E1"]["value"]), abs(rr[size]["real_P_roll"] - by_label["real"]["P_roll"]["value"])), cells + 2
        expect(cells > 1000 and worst <= TOL, f"Stage 2 parts: P_roll, P_1, E1, M-MSE of {len(MS_)} labels at nine sizes and the Real / Enc->Dec / copy rows equal stage2.json ({cells} numbers, largest difference {worst:.1e})")
        # the oldest pipeline (results/cloth_sim_exp/analyze.py, values in results_seeds.json): the 15-epoch runs were evaluated again in Stage 0, so the agreement is to a few pixels, not to 1e-9
        old = json.load(open(longer["inputs"]["results_seeds_json"]))
        dev = {"P_roll": 0.0, "P_1": 0.0, "E1": 0.0, "M_MSE": 0.0}
        n_old = 0
        for arm, cfg in (("ind_only", "ctrl"), ("ind_a026", "a026"), ("ind_a248", "a248"), ("ref", "a026a248")):
            for seed in OLD_SEEDS:
                lab = old_label(arm, seed, 15)
                for size in SIZES:
                    for mine, key in (("P_roll", "size_ratio"), ("P_1", "size_ratio_1"), ("E1", "z1_rel"), ("M_MSE", "mmse")):
                        st = old["per_size"][size]["configs"][cfg][key]["runs"][seed]
                        dev[mine] = max(dev[mine], abs(MS_[lab][size][mine] - st) / (abs(st) if mine == "M_MSE" else 1.0))
                        n_old += 1
        expect(n_old == 4 * 3 * 9 * 4 and dev["P_roll"] <= 1e-4 and dev["P_1"] <= 1e-4 and dev["E1"] <= 1e-5 and dev["M_MSE"] <= 1e-4,
               f"the 15-epoch runs of the four old arms equal results_seeds.json of the first pipeline ({n_old} numbers; largest difference P_roll {dev['P_roll']:.1e}, P_1 {dev['P_1']:.1e}, E1 {dev['E1']:.1e}, M-MSE relative {dev['M_MSE']:.1e}; the bounds 1e-4, 1e-4, 1e-5, 1e-4 are looser than 1e-9 because that evaluation was run on another day)")
    # the comparison on the real values with one thing changed in a copy of longer.json: a changed value, the tolerance edge, a missing key, a key the recompute does not know, a key outside the scope

    def variant(edit):
        x = copy.deepcopy(longer)
        edit(x)
        r = compare(V, x)
        return r["counts"], r

    def at(x, path):
        for k in path[:-1]:
            x = x[k]
        return x, path[-1]

    def change(path, fn):
        def edit(x):
            d, k = at(x, path)
            d[k] = fn(d[k])
        return edit

    def delete(path):
        def edit(x):
            d, k = at(x, path)
            d.pop(k)
        return edit
    col = ("columns", "mid4L_s0_e30", "a060", "P_roll", "value")
    with item("a value changed by 1e-6"):
        cc, r_ = variant(change(col, lambda v: v + 1e-6))
        expect(cc["over_tolerance"] == 1 and r_["largest_abs_diff"]["path"] == ".".join(col) and abs(r_["largest_abs_diff"]["value"] - 1e-6) < 1e-9, "a value of longer.json changed by 1e-6: one number over the tolerance, found at its path")
    with item("a value changed by 5e-10"):
        cc, _ = variant(change(col, lambda v: v + 5e-10))
        expect(cc["over_tolerance"] == 0, "a value changed by 5e-10: inside the tolerance")
    with item("a hypothesis condition flipped"):
        cc, _ = variant(change(("mid4", "P_roll", "hypothesis_D", "condition_true"), lambda v: not v))
        expect(cc["over_tolerance"] == 1, "a hypothesis condition of longer.json flipped: one number over the tolerance")
    with item("an in-range count changed"):
        cc, _ = variant(change(("mid4", "P_roll", "in_range", "W1", "count"), lambda v: v + 1))
        expect(cc["over_tolerance"] == 1, "an in-range count of longer.json changed by one: found")
    with item("a case letter changed"):
        cc, _ = variant(change(("gaps", "untrained_gap", "ind_only", "ep10", "cells", "a026", "case"), lambda v: "T"))
        expect(cc["over_tolerance"] == 1, "a case letter of the untrained gap changed: found")
    with item("a validation loss replaced by null"):
        cc, _ = variant(change(("all9_reference", "ep15", "ind", "per_seed", "1", "val_loss"), lambda v: None))
        expect(cc["over_tolerance"] == 1, "a stored validation loss replaced by null: found")
    with item("a key deleted"):
        cc, r_ = variant(delete(("all9", "P_roll", "r_D", "band", "value")))
        expect(cc["missing_in_json"] == 1 and cc["missing_in_recompute"] == 0 and r_["missing_in_json"] == ["all9.P_roll.r_D.band.value"], "a key deleted from longer.json: one number missing in the json")
    with item("an unknown key in the scope"):
        cc, r_ = variant(change(("columns",), lambda d: dict(d, mid4L_s9_e99={"a060": {"P_roll": {"value": 1.0}}})))
        expect(cc["missing_in_recompute"] == 1 and r_["missing_in_recompute"] == ["columns.mid4L_s9_e99.a060.P_roll.value"], "a number in the scope that the recompute does not make: one number missing in the recompute")
    with item("a new key outside the scope"):
        cc, _ = variant(change(("columns", "mid4L_s0_e30", "a060"), lambda d: dict(d, new_field={"value": 5.0})))
        expect(cc["over_tolerance"] == 0 and cc["missing_in_recompute"] == 0, "a new key outside the scope (a later edition of longer.json) is not counted")
    # a part with a missing label: the arrays are gone but meta still lists the label (unusable input); the label is gone from meta as well (its numbers are missing in the recompute)
    with item("a part with a missing label"):
        src = next(p for p in longer["inputs"]["parts"] if p["path"].endswith("part_mid4_s0.npz"))
        z = np.load(src["path"])
        label = "mid4L_s0_e30"
        arrays = {k: z[k] for k in z.files if not k.endswith("/" + label)}
        meta = json.loads(str(z["meta"]))
        for tag, drop_meta in (("arrays_gone", False), ("label_gone", True)):
            m2 = copy.deepcopy(meta)
            if drop_meta:
                m2["models"].pop(label)
                m2.get("checkpoints", {}).pop(label, None)
            a2 = dict(arrays)
            a2["meta"] = np.array(json.dumps(m2))
            p2 = os.path.join(work_dir, f"part_mid4_s0_{tag}.npz")
            np.savez(p2, **a2)
            x = copy.deepcopy(longer)
            for rec in x["inputs"]["parts"]:
                if rec["path"] == src["path"]:
                    rec["path"], rec["sha256"] = p2, sha256_file(p2)
            if drop_meta:
                rep2, _, _ = run_compare(x)
                c2 = rep2["result"]["counts"]
                expect(rep2["result"]["pass"] is False and c2["missing_in_recompute"] > 0 and any(not ch["pass"] and "labels of the parts" in ch["name"] for ch in rep2["checks"]),
                       f"a part without the label {label}: FAIL, {c2['missing_in_recompute']} numbers missing in the recompute, the label check fails")
            else:
                try:
                    run_compare(x)
                    expect(False, "a part whose meta lists a label without its arrays: an InputError was expected")
                except InputError as e:
                    expect("is not there" in str(e), f"a part whose meta lists {label} without its arrays: unusable input ({str(e)[-60:]})")
            os.remove(p2)
    # the checks one by one: every check of build_checks fails alone when its input is wrong (so that no check can be dropped or read from the wrong key unseen)

    def failing(lng=longer, inf=None, n=100):
        return [ch["name"] for ch in build_checks(lng, info if inf is None else inf, n) if not ch["pass"]]
    with item("the checks of the real inputs"):
        base_checks = build_checks(longer, info, 100)
        expect(all(ch["pass"] for ch in base_checks) and len(base_checks) == len(info["parts"]) + len(info["reference_parts"]) + 14,
               f"the checks of the real inputs: {len(base_checks)} checks, all pass (one sha256 check per part, 7 constants of the design, 2 independence, 5 others)")
    with item("a wrong sha256 in longer.json"):
        bad = []
        for kind in ("reference_parts", "parts"):
            for i, p in enumerate(info[kind]):
                inf = copy.deepcopy(info)
                inf[kind][i]["sha256_in_longer_json"] = "0" * 64
                f = failing(inf=inf)
                if not (len(f) == 1 and "sha256" in f[0] and os.path.basename(p["path"]) in f[0]):
                    bad.append((kind, i, f[:2]))
        expect(not bad, f"checks: a wrong sha256 in longer.json fails exactly the check of that part, for each of the {len(info['parts']) + len(info['reference_parts'])} parts (inputs.parts and inputs.reference_parts)" + ("" if not bad else f": {bad[:2]}"))
    with item("a changed constant in the config of longer.json"):
        bad = []
        for key in ("windows", "eval_epochs", "bounds", "r_thresholds", "trained_sizes_mid4", "trained_sizes_all9", "seeds"):
            x = copy.deepcopy(longer)
            x["config"][key] = "changed"
            f = failing(lng=x)
            if not (len(f) == 1 and f[0].startswith(f"config.{key}:")):
                bad.append((key, f[:2]))
        expect(not bad, "checks: a changed config entry of longer.json fails exactly the check of that constant, for each of the 7" + ("" if not bad else f": {bad[:2]}"))
    with item("a partial edition, labels, run-checkpoints, logs, episodes"):
        bad = []
        for what, edit in (("partial true", lambda x: x.update(partial=True)), ("partial null", lambda x: x.update(partial=None)), ("missing_labels listed", lambda x: x.update(missing_labels=["mid4L_s0_e30"]))):
            x = copy.deepcopy(longer)
            edit(x)
            f = failing(lng=x)
            if not (len(f) == 1 and "is complete" in f[0]):
                bad.append((what, f[:2]))
        x = copy.deepcopy(longer)
        x["labels"].pop(sorted(x["labels"])[0])
        f = failing(lng=x)
        if not (len(f) == 1 and "labels of the parts" in f[0]):
            bad.append(("a label missing in longer.json", f[:2]))
        x = copy.deepcopy(longer)
        x["labels"]["mid4L_s9_e99"] = {"epoch": 99}
        f = failing(lng=x)
        if not (len(f) == 1 and "labels of the parts" in f[0]):
            bad.append(("a label more in longer.json", f[:2]))
        x, inf = copy.deepcopy(longer), copy.deepcopy(info)
        x["labels"].pop("mid4L_s0_e30")
        inf["labels"].remove("mid4L_s0_e30")
        f = failing(lng=x, inf=inf)
        if not (len(f) == 1 and "planned run-checkpoint" in f[0]):
            bad.append(("a planned run-checkpoint missing", f[:2]))
        inf = copy.deepcopy(info)
        inf["old_logs"] = inf["old_logs"][:-1]
        f = failing(inf=inf)
        if not (len(f) == 1 and "training logs" in f[0]):
            bad.append(("a 15-epoch log missing", f[:2]))
        f = failing(n=99)
        if not (len(f) == 1 and "every array has 99 episodes" in f[0]):
            bad.append(("episodes 99 expected", f[:2]))
        expect(not bad, "checks: partial (three ways), a label more or less in longer.json, a planned run-checkpoint missing, a 15-epoch log missing, a wrong episode count each fail exactly one check" + ("" if not bad else f": {bad[:2]}"))
    # ---- 6. exit codes of the command, the verdict of the command on real inputs with one thing changed, the thread limits, the class of this test, and mutations of this script
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4", OMP_WAIT_POLICY="PASSIVE")
    src_text = open(os.path.abspath(__file__)).read()

    def run_copy(text, tag, longer_arg):
        """run a copy of a script text on a longer.json -> (exit code, numbers that differ or are missing (-1: no output), the result block, the whole output json)"""
        mp, out_json = os.path.join(work_dir, f"{tag}.py"), os.path.join(work_dir, f"{tag}_out.json")
        with open(mp, "w") as f:
            f.write(text)
        cp = subprocess.run([sys.executable, "-I", "-B", mp, "--longer", longer_arg, "--out", out_json], capture_output=True, text=True, env=env)
        try:
            doc = json.load(open(out_json))
            res = doc["result"]
            found = res["counts"]["over_tolerance"] + res["counts"]["missing_in_json"] + res["counts"]["missing_in_recompute"]
        except (OSError, ValueError, KeyError):
            doc, res, found = None, None, -1
        for f in (mp, out_json):
            if os.path.exists(f):
                os.remove(f)
        return cp.returncode, found, res, doc
    with item("exit code 2"):
        bad_json = os.path.join(work_dir, "longer_bad_part.json")
        x = copy.deepcopy(longer)
        x["inputs"]["parts"][0]["path"] = os.path.join(work_dir, "no_such_part.npz")
        with open(bad_json, "w") as f:
            json.dump(x, f)
        rc_a = run_copy(src_text, "exit_code_missing_longer", os.path.join(work_dir, "no_such_longer.json"))[0]
        rc_b = run_copy(src_text, "exit_code_missing_part", bad_json)[0]
        expect(rc_a == 2 and rc_b == 2, f"exit code 2 when longer.json is not there ({rc_a}) or a part named in it is not there ({rc_b})")

    def verdict(tag, edit=None):
        """run the command on longer.json, or on a copy with one thing changed -> (exit code, result block, names of the failed checks, the whole output json)"""
        p = longer_path
        if edit is not None:
            x = copy.deepcopy(longer)
            edit(x)
            p = os.path.join(work_dir, f"longer_{tag}.json")
            with open(p, "w") as f:
                json.dump(x, f)
        rc, _, res, doc = run_copy(src_text, f"verdict_{tag}", p)
        if edit is not None:
            os.remove(p)
        return rc, res, ([ch["name"] for ch in doc["checks"] if not ch["pass"]] if doc else None), doc

    def only_counts(rc, res, failed, **want):
        """the verdict is FAIL with exit code 1 because of the counts: pass false, exit_code 1, the checks all pass, and the counts named in want"""
        return bool(rc == 1 and res and res["pass"] is False and res["exit_code"] == 1 and res["counts_agree_and_all_within_tolerance"] is False and res["all_checks_pass"] is True and failed == []
                    and all(res["counts"][k] == v for k, v in want.items()))

    def only_check(rc, res, failed, part_of_name):
        """the verdict is FAIL with exit code 1 because of one check: pass false, exit_code 1, the counts agree and match, exactly one check failed and its name has part_of_name"""
        return bool(rc == 1 and res and res["pass"] is False and res["exit_code"] == 1 and res["counts_agree_and_all_within_tolerance"] is True and res["all_checks_pass"] is False and failed is not None and len(failed) == 1 and part_of_name in failed[0])
    ctl = {}
    with item("verdict: unchanged"):
        rc, res, failed, doc = verdict("unchanged")
        ctl["doc"] = doc
        expect(rc == 0 and res and res["pass"] is True and res["exit_code"] == 0 and res["counts_agree_and_all_within_tolerance"] is True and res["all_checks_pass"] is True and failed == [] and res["counts"]["recomputed"] == res["counts"]["matched"] > 1000,
               f"verdict: the real inputs give exit code 0 and pass true ({res['counts']['matched'] if res else None} numbers matched, every check passes)")
    with item("verdict: a key deleted"):
        rc, res, failed, doc = verdict("deleted", delete(("all9", "P_roll", "r_D", "band", "value")))
        expect(only_counts(rc, res, failed, missing_in_json=1, missing_in_recompute=0, over_tolerance=0), f"verdict: a key deleted from longer.json gives pass false and exit code 1 (exit {rc}; missing in the json {res['counts']['missing_in_json'] if res else None})")
    with item("verdict: an extra key in the scope"):
        rc, res, failed, doc = verdict("extra", change(("columns",), lambda d: dict(d, mid4L_s9_e99={"a060": {"P_roll": {"value": 1.0}}})))
        expect(only_counts(rc, res, failed, missing_in_json=0, missing_in_recompute=1, over_tolerance=0), f"verdict: an extra number in the scope of longer.json gives pass false and exit code 1 (exit {rc}; missing in the recompute {res['counts']['missing_in_recompute'] if res else None})")
    with item("verdict: a value over the tolerance"):
        rc, res, failed, doc = verdict("over", change(col, lambda v: v + 1e-6))
        expect(only_counts(rc, res, failed, missing_in_json=0, missing_in_recompute=0, over_tolerance=1), f"verdict: a value changed by 1e-6 gives pass false and exit code 1 (exit {rc}; over the tolerance {res['counts']['over_tolerance'] if res else None})")
    with item("verdict: a wrong sha256"):
        rc, res, failed, doc = verdict("sha256", lambda x: x["inputs"]["parts"][0].update(sha256="0" * 64))
        expect(only_check(rc, res, failed, "sha256 of " + os.path.basename(longer["inputs"]["parts"][0]["path"])), f"verdict: a wrong sha256 of a part in longer.json gives pass false and exit code 1, the numbers all match (exit {rc}; failed {failed})")
    with item("verdict: a partial edition"):
        rc, res, failed, doc = verdict("partial", lambda x: x.update(partial=True))
        expect(only_check(rc, res, failed, "is complete"), f"verdict: a partial edition (partial true) gives pass false and exit code 1, the numbers all match (exit {rc}; failed {failed})")
    with item("verdict: a config mismatch"):
        rc, res, failed, doc = verdict("config", lambda x: x["config"].update(bounds=[0.9, 1.2]))
        expect(only_check(rc, res, failed, "config.bounds"), f"verdict: a config constant that differs from the design (bounds 0.9-1.2) gives pass false and exit code 1, the numbers all match (exit {rc}; failed {failed})")
    with item("verdict: a labels mismatch"):
        rc, res, failed, doc = verdict("labels", lambda x: x["labels"].pop(sorted(x["labels"])[0]))
        expect(only_check(rc, res, failed, "labels of the parts"), f"verdict: a label that longer.json lacks gives pass false and exit code 1, the numbers all match (exit {rc}; failed {failed})")
    # the block decision_values_recomputed of the real output against the records of the same output (the same paths), and r_D differs from r_F in every block of the real values
    with item("decision_values_recomputed in the real output"):
        doc = ctl["doc"]
        rec = {r["path"]: r["recomputed"] for r in doc["records"]}
        dvd = doc["decision_values_recomputed"]
        bases = [f"{arm}.{meas}" for arm in ("mid4", "all9") for meas in ("P_roll", "P_1")]
        runs_of = {"mid4": [f"mid4L_s{s}" for s in (0, 1, 2, 3)], "all9": ["all9_s1", "all9_s2"]}
        keys_ = ["windows.D_W1.overall.value", "windows.D_W2.overall.value", "windows.F_W1.overall.value", "windows.F_W2.overall.value", "r_D.band.value", "r_F.band.value", "hypothesis_D.n_runs_down", "hypothesis_F.n_runs_down",
                 "in_range.W1.count", "in_range.W2.count", "hypothesis_D.condition_true", "hypothesis_D.condition_false", "hypothesis_F.condition_true", "hypothesis_F.condition_false"]
        bad = []
        for base_ in bases:
            d = dvd.get(base_, {})
            if set(d) != set(keys_) | {"per_run_r_D", "per_run_r_F"}:
                bad.append((base_, "keys"))
                continue
            bad += [(base_, k) for k in keys_ if d[k] != rec[f"{base_}.{k}"]]
            for kind in ("D", "F"):
                bad += [(base_, f"r_{kind} of {r}") for r in runs_of[base_.split(".")[0]] if d[f"per_run_r_{kind}"].get(r) != rec[f"{base_}.r_{kind}.per_run.{r}"]]
        h0 = dvd.get("mid4.hypothesis_H_L0", {})
        bad += [("H-L0", k) for k in ("condition_true", "condition_false") if h0.get(k) != rec[f"mid4.hypothesis_H_L0.{k}"]]
        expect(not bad and set(dvd) == set(bases) | {"mid4.hypothesis_H_L0"} and all(dvd[b]["r_D.band.value"] != dvd[b]["r_F.band.value"] for b in bases),
               "decision_values_recomputed of the real output equals the records of the same paths (14 values and r per run in four blocks, H-L0), and r_D differs from r_F in every block" + ("" if not bad else f": {bad[:3]}"))
    with item("thread limits"):
        names = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_WAIT_POLICY")
        probe = ("import json, os, runpy, sys\n"
                 "runpy.run_path(sys.argv[1], run_name='probe')\n"
                 "t = [int(l.split()[1]) for l in open('/proc/self/status') if l.startswith('Threads:')][0]\n"
                 f"print(json.dumps({{'env': [os.environ.get(k) for k in {names!r}], 'threads': t}}))\n")
        clean = {k: v for k, v in os.environ.items() if k not in names}

        def probe_run(extra):
            out = subprocess.run([sys.executable, "-I", "-B", "-c", probe, os.path.abspath(__file__)], capture_output=True, text=True, env=dict(clean, **extra)).stdout.strip().splitlines()
            return json.loads(out[-1])
        got = probe_run({})
        expect(got["env"] == ["4", "4", "4", "PASSIVE"] and got["threads"] <= 8, f"thread limits: with none of the four variables set, loading the script sets them (4, 4, 4, PASSIVE) before numpy starts its threads (the process has {got['threads']} threads; without the limits numpy starts one OpenBLAS thread per core)")
        got2 = probe_run({"OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "3", "MKL_NUM_THREADS": "5", "OMP_WAIT_POLICY": "ACTIVE"})
        expect(got2["env"] == ["2", "3", "5", "ACTIVE"], f"thread limits: a value that is already set stays ({got2['env']})")
    with item("an exception inside a block"):
        probe_t = _Tally(quiet=True)
        with probe_t.item("probe block"):
            {}["hypothesis_F.undefined"]
        probe_t.expect(True, "the next item runs")
        expect(probe_t.n == 2 and probe_t.ok is False and probe_t.lines[0].startswith("FAIL: probe block: raised KeyError('hypothesis_F.undefined')") and probe_t.lines[1] == "ok:   the next item runs",
               "an exception inside a block of this self test is a FAIL line with the exception text (KeyError('hypothesis_F.undefined') as a window that is not complete gives), counted as an item, and the next item runs")
    if mutation:
        with item("control of the mutation runs"):
            rc0, found0, _, _ = run_copy(src_text, "control_unchanged", longer_path)
            expect(rc0 == 0 and found0 == 0, f"control of the mutation runs: the unchanged script in a copy gives exit {rc0} on the real inputs")
        # (name, text before the changed part, the part, its replacement): split so that the text to change is found once in the script (not in this list)
        muts = [("P_roll over steps 1..11 instead of 1..12", "ROLL_STEPS = (1, ", "12)", "11)"),
                ("P_1 over steps 1..12 instead of 2..12", "ONE_STEPS = (", "2, 12)", "1, 12)"),
                ("E1 over steps 1..11", "E1_STEPS = (1, ", "12)", "11)"),
                ("M-MSE over steps 2..12", "MMSE_STEPS = (", "1, 12)", "2, 12)"),
                ("D without the absolute value", "return mean([", "abs(table[e][s] - 1.0) for s in sizes])", "(table[e][s] - 1.0) for s in sizes])"),
                ("window W2 shifted by one epoch", '"W2": [', "26, 27, 28, 29, 30]", "25, 26, 27, 28, 29]"),
                ("in-range lower bound 0.92", "BOUNDS = (", "0.90, 1.10)", "0.92, 1.10)"),
                ("the gap with the other sign", "return None if a is None or b is None else ", "a - b", "b - a"),
                ("the direction of a run reversed", "else bool(", "b < a)", "b > a)"),
                ("the false threshold of r at 0.95 instead of 0.8", "R_TRUE, R_FALSE = 0.5, ", "0.8", "0.95")]
        for name, before, old, new in muts:
            with item(f"mutation '{name}'"):
                if src_text.count(before + old) != 1:
                    expect(False, f"mutation '{name}': the text to change is not found once in the script")
                else:
                    rc, found, _, _ = run_copy(src_text.replace(before + old, before + new), "mutated", longer_path)
                    expect(rc == 1 and found > 0, f"mutation '{name}': the real run FAILS (exit {rc}, {found} numbers differ or are missing)")
    print(f"selftest: {T.n} checks, {'all pass' if T.ok else 'FAILED'}")
    return 0 if T.ok else 1


# ------------------------------------------------------------------ main ------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--longer", default=LONGER_JSON, help="the values json to check")
    ap.add_argument("--out", default=OUT_JSON, help="the output json")
    ap.add_argument("--tol", type=float, default=TOL, help="largest |difference| of a number (default 1e-9)")
    ap.add_argument("--train_dir", default=None, help="folder of the training logs of the 30-epoch runs (default: the folder of the logs named in longer.json)")
    ap.add_argument("--old_log_roots", default=None, help="folders (comma separated) that hold the logs of the 15-epoch arms")
    ap.add_argument("--n_episodes", type=int, default=100, help="episodes per size that every array must have (design 6)")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--no_mutation", action="store_true", help="selftest without the mutation runs of this script")
    ap.add_argument("--work_dir", default=WORK_DIR, help="selftest: folder for the files it writes (default under runs/, not /tmp)")
    ap.add_argument("--keep", action="store_true", help="selftest: keep the files it wrote")
    a = ap.parse_args(argv)
    t0 = time.time()
    try:
        if a.selftest:
            return selftest(a.work_dir, a.longer, mutation=not a.no_mutation, keep=a.keep)
        try:
            longer = json.load(open(a.longer))
        except (OSError, ValueError) as e:
            raise InputError(f"{a.longer} cannot be read: {e!r}")
        report, _, _ = run_compare(longer, a.train_dir, a.old_log_roots.split(",") if a.old_log_roots else None, a.tol, a.n_episodes)
        run = {"made_utc": now_utc(), "elapsed_s": round(time.time() - t0, 1), "python": sys.version.split()[0], "numpy": np.__version__, "script": os.path.relpath(os.path.abspath(__file__), ROOT),
               "script_sha256": sha256_file(os.path.abspath(__file__)), "longer_json": os.path.abspath(a.longer), "longer_json_sha256": sha256_file(a.longer)}
        write_report(report, a.out, run)
        for g, v in report["groups"].items():
            print(f"  {g}: {v['recomputed']} recomputed, {v['stored_in_scope']} in longer.json, {v['matched']} matched, {v['over_tolerance']} over, {v['missing_in_json']} missing in the json, "
                  f"{v['missing_in_recompute']} missing in the recompute, largest |difference| {v['largest_abs_diff']:.2e}")
        print(summary_line(report))
        print(f"written {a.out}")
        return 0 if report["result"]["pass"] else 1
    except InputError as e:
        print(f"recompute_longer_independent: unusable input: {e}", file=sys.stderr)
        return 2
    except Exception as e:  # the script itself failed: no comparison result, so not an exit code of a comparison
        import traceback
        traceback.print_exc()
        print(f"recompute_longer_independent: the script failed: {e!r}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
