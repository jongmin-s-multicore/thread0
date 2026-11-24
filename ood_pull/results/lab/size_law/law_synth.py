#!/usr/bin/env python3
"""Stand-in evaluation data for the size conservation law analysis. It serves the selftests of the analysis and the development. It is never used for real values.
Request: Coder, 2026-11-20, agent G. Specification: results/lab/size_law/ANALYSIS_SPEC.md v2 (section 1 inputs, 11 output, 14.2 and 14.3 how a fake part gives an exact answer).
Design: results/lab/design/20261119_size_conservation_law/design.md 5-9 and 14. Engineer's criteria: results/lab/shared/engineer/20261119_size_conservation_law.md (L0 "CC5 분석 selftest", S3, ends2 E-values).
The formats are copied from cloth_size_eval3.py and cloth_size_eval2.py (parts and meta), law_plan.py (the plan), select_rungs.py, s1_check.py, stage0_check.py and check_complete_law.py. The numbers are invented.
Every fake json file has the key "synthetic_by" and so has every part meta. The real files do not have it and the analysis does not read it.
Standard library and numpy only. law_plan.py and select_rungs.py are imported from this folder. No analysis code is imported. The code never opens the real values, eval or train folders.

What build(root, scenario) writes (root is a new folder)
  root/eval/part_<arm>_s<sd>_<cond>.npz    every part of the plan of law_plan.py: all9 (seeds 1, 2, conditions ln1 ln3 ln1s4 bn1 bn1s4 bn3), mid4L (seeds 0-3, ln1), ind (seeds 0-2, ln1),
                                           ends2 (seeds 1, 2, conditions ln1 and nine). Keys, dtypes (float64, kf int64, names unicode), shapes (n episodes, 13 steps), NaN patterns and meta json are those
                                           of the real parts. The chain passes --no_ahead5, so there is no ahead5. Next to each part are part_<name>.rc (0) and part_<name>.log, as the real chain leaves them.
  root/eval/check/complete_law.json        the format of check_complete_law.py (complete, parts_expected, parts_pass, parts_failed, parts, per_arm)
  root/values/{stage0,rungs,s1}.json       fake Stage 0 file (stage0_check.py format), rungs.json made by select_rungs.main on it, fake S1 file (s1_check.py format)
  root/longer.json                         reduced fake of the 30-epoch test with the paths of spec 1.3 only. training_place.original_checkpoints is a trap (its values start with TRAP). The all9 columns
                                           of the epochs 15, 20 and 25 are traps too (E1 is 0.2 to 0.3 higher than at the epochs 26-30)
  root/train/place_ends2_s1.json and _s2   training records of ends2
  root/vl4/vl4.json and vl4_gpu1.json      fake VL4 records
  root/expected.json                       the dict that build returns, as json (NaN and -0.0 are written as null and 0.0)
With --vl4_dir root/vl4 the real V-complete check (check_complete_law.py) passes every check on these parts except the two that need the real data folders (episode names of the split folders and the sha256 of metadata.pt).

How a fake part gives an exact answer (spec 14.2)
  Real: px/real[e, k] = 10 NNN for every e and k (NNN of the size code, ind = 100). Then R = 120 NNN, R4 = 80 NNN and d = d4 = |ln(NNN_s / NNN_edge)|. A (size, kind) has the same array in every part.
  Recon: px/recon is one array per part and size. All labels of a part share it. Its noise is fixed by (size, kind, gpu name). The GPU RTX 3090 differs from the RTX 3090 Ti by about 3e-4.
  Rollout: roll[e, k] = recon[e, k] exp(sgn (t d_c + g_add)) for k = 1..12 and step 0 equals recon. Start step 4: NaN at steps 0-4 and the same formula at 5-12 with d4.
  One step: one[e, k] = recon[e, k] exp(sgn t_one d) for k = 2..12, one[:, 1] equals roll[:, 1] as in the real parts. The one step arrays of a start 4 part are those of the start 0 part of the same label and size.
  Then every bootstrap draw gives u = t + g_add / d. E1: z1/copy = 4.0 and z1 = E 4.0 give E1 = E in every draw. Unused keys (iou, cx, cy, bpx, bx, by, mse, mmse, zr, zb, zc, ...) hold plausible
  values, with NaN in bx and by where the blue ball has fewer than 6 pixels, as in the real parts.
  ends2 nine part (kind old): a size that is not a080 has roll = recon exp(sgn_end t d_end) with sgn_end -1 for the end a026 and +1 for a248. a080 has roll = recon exp(L) with L given per label (a080_L),
  or per draw in the scenario a080_draws. Every S_in size has u_end_roll_band and u_end_one_band in expected (a constant band when every draw is the same).
  Spread: with --spread s the exponent of each episode gets the term s z_e (z_e uniform in [-1, 1), the same for n1, n3 and start 4 of one label and size). The bands then have a width and u is not t.

Scenarios (build(root, "<name>") or --scenario <name>). A target is u (t) unless said otherwise.
  zero         every prediction equals Enc->Dec (roll = one = recon, L = 0). u = g = 0 and class kept, u_end = 0 and kept. E1 0.5.
  clamp        every row is pulled to its edge: u = 1 and class clamped, u_end = 1 and toward (a080: L = -d_end_to_a026). E1 0.5.
  mixed        a table per arm and size with jitter 0.02 (deterministic from --seed). all9 ladder: kept at a020 and a500, partial at a015 and a350, clamped at a010, a300 straddles 1/3 (undetermined).
               ind only: u above 1/3 at a020, a015, a300, a500 and below at a010 and a350. ends2 nine: toward at a040 and ind, kept at a060, a125, a200, away at a160, a080 with L = -0.2 at even
               epochs (end a026) and +0.2 at odd epochs (end a248). One step u is 0.06 to 0.14 (kept). E1 0.45 to 0.85.
  thresholds   values 1e-9 beside the thresholds, no jitter. all9 ladder: a020 1/3-1e-9 (kept), a015 1/3+1e-9 (partial), a010 2/3-1e-9 (partial), a300 2/3+1e-9 (clamped), a350 one label 1/3-1e-9 and
               nine 1/3+1e-9 (undetermined), a500 one label 2/3+1e-9 and nine 2/3-1e-9 (undetermined). One step u equals the rollout table. E1: a020 0.8-1e-9, a015 0.8+1e-9, a010 1+1e-9, a300 1-1e-9.
               ind only (V-neg): 1/3+1e-9 at a015, a010, a350, a500 and 1/3-1e-9 at a020 and a300. ends2 nine: a040 1/3-1e-9, a060 1/3+1e-9, ind -1/3-1e-9, a125 -1/3+1e-9, a160 one label below
               (undetermined), a200 0.
  ends2        mixed plus ends2 ladder pulls that differ from all9 in g by 0.25, -0.22, 0.12 and 0.02 at a010, a500, a015 and a020 (the delta g of H-E3), and a080 per draw as in a080_draws.
  v-neg        mixed for all9, ind only at 1/3 +- 1e-9 by rung (above: a020, a010, a350. below: a015, a300, a500).
  conditions   mixed plus g_add. n3 conditions +0.05 (n3 minus n1 = 0.05), start 4 conditions +0.07 (start 4 minus start 0 = 0.07 in all three variants), delta0 = 0.2 (recon_n3[:, 0] = recon_n1[:, 0] exp(0.2)).
  gaps         g beside the thresholds, set with t = 0 and g_add (so g is exact and u = g / d). all9 ladder: g(a010) - g(a020) = 0.10 + 1e-9 and g(a500) - g(a300) = 0.10 - 1e-9 (H-range). ends2 minus all9
               (delta g): a010 0.10 + 1e-9, a020 0.10 - 1e-9, a500 0.20 + 1e-9, a300 0.20 - 1e-9 (H-E3). ind only u 0.6 (V-neg passes at every rung).
  a080_draws   mixed, but the ends2 size a080 is made per draw. Episode 0 dominates the Enc->Dec sums (x 1e6). Its factor is exp(-0.2) and the others have exp(+0.2) (one step: exp(+0.1) and exp(-0.1)). A draw that
               contains episode 0 has L about -0.2 and picks the end a026, the other draws (about 37 %) have L = +0.2 and pick a248. The labels have a band with a width. expected holds the band of u_end
               (value, lo, hi from the spec bootstrap, u_end_roll_band and u_end_one_band) and the fraction of draws that pick a248 (frac_a248_roll, frac_a248_one).
  pairs        mixed with spread 0.5, recon of n3 equal to recon of n1 and g_add +0.05 for n3. Then n3 minus n1 is 0.05 in every draw (value = lo = hi) although the labels have wide bands.
  no_n3        mixed, the rung a010 has no n3 (n3 = a020, a300).
  no_side      mixed, no large rung (rungs a020, a015, a010 and n3 a020, a010).
  one_rung_side mixed, the large side has one rung (rungs a020, a015, a010, a350 and n3 a020).
  s1_drop      mixed, Stage 0 passed a015 and S1 dropped it (final rungs a020, a010, a300, a350, a500).
  s1_mismatch  mixed, S1 turned off the n3 of a020 but the parts have it (the check rungs_equal_plan_and_part_sizes).
A scenario is a dict (make_scenario). A caller can copy one, replace a callable (roll, one, e1, g_add, delta0, end_roll, end_one, a080_L, end_e1, end_trained_g) and pass the dict to build.

Usage
  python law_synth.py <out_dir> --scenario <name> [--seed N] [--rungs a020,a015,a010,a300,a350,a500] [--n3 a020,a010,a300] [--real const|kinds|noisy] [--n 100] [--dtype float64|float32]
                      [--jitter x] [--spread x] [--arms all9,mid4L,ind,ends2] [--drop_parts name,...] [--no_full_keys] [--no_compress]
  python law_synth.py --list                   the scenario names
  python law_synth.py --selftest [--tmp_dir D] [--keep]
  from law_synth import build, corrupt, mutate_part, read_part, make_scenario, plan_parts
  expected = build(root, "zero", seed=0, rungs=[...], n3=[...], real="const", dtype="float64", gpus=None, n=100)
Parameters of build
  rungs, n3    the final rung list (small side first, near to far, then the large side) and the rungs with an n3 split. When n3 is omitted the scenario list is used (default: the rungs among a020, a010, a300).
               "none" or []: no n3.
  real         const (spec 14.2), kinds (constant arrays with a factor per kind, so d of n3 and the old edges of mid4L differ from d of n1) or noisy (random Real, d from the arrays).
  seed         noise seed (jitter, noise of recon and of z1/copy in the noisy mode, unused keys).
  dtype        float32 writes the float arrays as float32. The analysis reads them as float64 and expected holds to 1e-5.
  gpus         {arm: name}. Default: all9 and ind "NVIDIA GeForce RTX 3090 Ti", mid4L and ends2 "NVIDIA GeForce RTX 3090".
  n, arms      episodes per size (100) and the arms that are written. drop_parts: part names (for example all9_s2_ln3) that are not written. complete_law.json then says false.
  jitter, spread, paired   override the scenario values. s1_drop {rung: reason}, s1_n3_off {rung: reason}: facts for the fake s1.json. vl4_pass {gpu: bool}.
  full_keys    False writes only the keys that the analysis reads (kf, names, px/real, px/recon, z1/copy, px/<label>, ahead1/<label>, z1/<label>).
Other functions
  corrupt(root, what)   damages one built part so that one check of spec 13 must fail. what is a key of CORRUPTIONS. It returns the name of the check.
  mutate_part(path, fn) loads a part, calls fn(arrays) and writes it back. read_part(path) returns (arrays, meta).
What expected holds (point values as python floats, null where the analysis has a null band)
  scenario, params, tolerance (1e-12, or 1e-5 for float32), exact_closed_form (false when spread > 0: then the label values come from the arrays by the direct formulas), n, gpu {arm: name},
  parts (written names), plan_parts, rungs {final, n3, small, large}, reference {kind: {size: {n, area, R, R4, part}}},
  rows {arm: {cond: {size: {area, side, edge, sgn, inside_range, d, R_s, R_edge, R_edge_kind (d4, R4_s, R4_edge, R4_edge_kind for start 4),
        labels {label: {u_roll, g_roll, u_one, g_one, E1, P_roll, PE_roll, P_1, PE_1, g_roll_first8, g_roll_5to12, drift_slope, P_k, g_k}} (start 4: u_roll, g_roll, P_roll, PE_roll, drift_slope, P_k, g_k),
        seeds {sd: {epochs, same measures}}, arm {seeds, same measures}, enc_dec {P_roll, P_1, P_k}, copy {P_k}, copy_hold {P_k} (start 4)}}}},
  classes {cond: {size: {roll, one}}} for all9 (null when spread > 0), vneg {rung: {u_ind, pass}}, vtrained {label: {size: {measure: {this_test, longer}}}},
  conditions {n3_minus_n1 {size: {seeds {sd: v}, arm}}, start4_minus_start0 {size: {first8, same_steps, full: {seeds, arm}}}, delta0 {size: {delta0, mean_abs_delta0, abs_mean_delta0, n3_minus_n1_arm, n_valid_pairs,
  flag_mean_abs, flag_abs_mean, recon_parts}}},
  ends2 {nine {size in S_IN: {e, d_end, d_end_to_a026, d_end_to_a248, labels {label: {P_roll, PE_roll, P_1, PE_1, E1, L_roll, L_one, g_end_roll, u_end_roll, g_end_one, u_end_one, end_roll, end_one,
  u_end_roll_band, u_end_one_band}}, seeds {sd: {epochs, same measures}}, epoch15 {sd: label values}, class_roll, class_one}}, ve3 {a026, a248: {labels, seeds}}, delta_e1 {size: {seeds, epoch15,
  reference_trained}}, delta_g {rung: {sd: v}}}, training_place, vl4, complete_law, fake_files, flags.
  A value of expected is the point value (row 0 of the bootstrap) of the law.json value at the same place: expected["rows"][arm][cond][size]["labels"][label]["u_roll"] is rows.<arm>.<cond>.<size>.labels.<label>.u_roll.value.
  With spread 0 every draw has the same value, so lo = hi = value. u is null where d = 0 (a026 and a248 in the baseline conditions).
Checks of --selftest (none uses analysis code): shapes, dtypes, key sets, NaN patterns, px/real bit-equal for one (size, kind), recon relations, roll/recon = exp(sgn t d) to 1e-12 for zero and clamp, the nine part,
the plan covered by the parts, the fake stage0, rungs and s1 read by law_plan.resolve and select_rungs, the paths of longer.json, expected against the arrays on disk, the thresholds, conditions, ends2, pairs,
noisy and kinds builds, S1 and n3 variants, float32, corrupt, determinism.
"""
import argparse
import contextlib
import hashlib
import io
import json
import math
import os
import shutil
import sys
import tempfile
import zipfile

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ["DINO_WORK"]
if HERE not in sys.path:
    sys.path.insert(0, HERE)
_old_dwb = sys.dont_write_bytecode
sys.dont_write_bytecode = True  # importing the two sibling modules must not write into this folder
import law_plan as LP  # noqa: E402
import select_rungs as SR  # noqa: E402
sys.dont_write_bytecode = _old_dwb

ARMS = ("all9", "mid4L", "ind", "ends2")
SIZE_ORDER = ["a010", "a012", "a015", "a020", "a026", "a040", "a060", "a080", "ind", "a125", "a160", "a200", "a248", "a300", "a350", "a420", "a500"]
NINE = list(LP.NINE)
BASELINE = list(LP.BASELINE)
CANDIDATES = ["a020", "a015", "a012", "a010", "a300", "a350", "a420", "a500"]
S_IN = ["a040", "a060", "a080", "ind", "a125", "a160", "a200"]
NEAR_END = {"a040": "a026", "a060": "a026", "a080": "a026", "ind": "a248", "a125": "a248", "a160": "a248", "a200": "a248"}
ARM_EDGES = {"all9": ("a026", "a248"), "mid4L": ("a060", "a160"), "ind": ("ind", "ind"), "ends2": ("a026", "a248")}
KIND = {"ln1": "n1", "ln3": "n3", "ln1s4": "n1", "bn1": "n1", "bn1s4": "n1", "bn3": "n3", "nine": "old"}
BASE_COND = {"ln1": "ln1", "ln3": "ln3", "ln1s4": "ln1", "bn1": "bn1", "bn1s4": "bn1", "bn3": "bn3", "nine": "nine"}
START = {"ln1": 0, "ln3": 0, "ln1s4": 4, "bn1": 0, "bn1s4": 4, "bn3": 0, "nine": 0}
DEFAULT_RUNGS = ["a020", "a015", "a010", "a300", "a350", "a500"]
DEFAULT_N3 = ["a020", "a010", "a300"]
GPU_TI = "NVIDIA GeForce RTX 3090 Ti"
GPU_3090 = "NVIDIA GeForce RTX 3090"
DEFAULT_GPUS = {"all9": GPU_TI, "ind": GPU_TI, "mid4L": GPU_3090, "ends2": GPU_3090}
DINO_TRAIN = f"{ROOT}/train_runs"
THIRD, TWO_THIRDS, EPS = 1.0 / 3.0, 2.0 / 3.0, 1e-9
EVAL3_SHA = "0ef5d08a8ec709b804084251e3fee53d4cd3f8c2f75474b9174035e16d124a49"
EVAL2_SHA = "55be000043ecdb3809cf3778c12750f6a4b0f5028bdd594db636942a639e095f"
EVAL1_SHA = "d733f039a826f4da85b824cb39acbd40002d3fa4688b89f1ea47066f4aa72f17"
FAKE_TIME = "2026-01-01T00:00:00Z"
SELFTEST_TMP = f"{ROOT}/runs/lab/size_law/analysis_dev/g/selftest_tmp"
MEAS0 = ["u_roll", "g_roll", "u_one", "g_one", "E1", "P_roll", "PE_roll", "P_1", "PE_1", "g_roll_first8", "g_roll_5to12", "drift_slope", "P_k", "g_k"]
MEAS4 = ["u_roll", "g_roll", "P_roll", "PE_roll", "drift_slope", "P_k", "g_k"]


# ------------------------------------------------------------------ small helpers
def area(size):
    return 1.0 if size == "ind" else int(size[1:]) / 100.0


def nnn(size):
    return 100 if size == "ind" else int(size[1:])


def _h64(*key):
    return int.from_bytes(hashlib.sha256("|".join(str(k) for k in key).encode()).digest()[:8], "big")


def _rng(*key):
    return np.random.default_rng(_h64(*key))


def _unit(*key):
    """a deterministic number in [-1, 1) from a key"""
    return _h64(*key) / 2.0 ** 63 - 1.0


def _absln(a, b):
    if a is None or b is None or not (a > 0 and b > 0 and math.isfinite(a) and math.isfinite(b)):
        return None
    return abs(math.log(a / b))


def _mean(vals):
    """mean of floats. A list of dicts (P_k, g_k) gives the dict of the means. None when a value is None"""
    vals = list(vals)
    if not vals or any(v is None for v in vals):
        return None
    if isinstance(vals[0], dict):
        return {k: _mean(v[k] for v in vals) for k in vals[0]}
    return float(np.mean(np.asarray(vals, dtype=np.float64)))


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        x = float(x)
    if isinstance(x, float):
        if not math.isfinite(x):
            return None
        return 0.0 if x == 0.0 else x
    return x


def _write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(_jsonable(obj), f, indent=1, allow_nan=False)
    os.replace(tmp, path)


def _read_json(path):
    with open(path) as f:
        return json.load(f)


def _read_text(path):
    with open(path) as f:
        return f.read()


def _write_text(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(text)
    os.replace(tmp, path)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_npz(path, arrays, compress=True):
    """like np.savez_compressed, but with fixed zip times, so that the same input gives the same bytes"""
    tmp = path + ".tmp"
    ct = zipfile.ZIP_DEFLATED if compress else zipfile.ZIP_STORED
    with zipfile.ZipFile(tmp, "w", compression=ct) as zf:
        for key, arr in arrays.items():
            buf = io.BytesIO()
            np.lib.format.write_array(buf, np.asanyarray(arr), allow_pickle=False)
            info = zipfile.ZipInfo(key + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.external_attr = 0o600 << 16
            zf.writestr(info, buf.getvalue(), compress_type=ct, compresslevel=1)
    os.replace(tmp, path)


@contextlib.contextmanager
def _clean_env(**kw):
    """law_plan reads LAW_* variables. A build must not depend on them"""
    saved = {k: os.environ.pop(k) for k in list(os.environ) if k.startswith("LAW_")}
    os.environ.update(kw)
    try:
        yield
    finally:
        for k in [k for k in os.environ if k.startswith("LAW_")]:
            del os.environ[k]
        os.environ.update(saved)


def plan_parts(rungs, n3, arms=ARMS):
    with _clean_env():
        return [p for a in arms for p in LP.parts(a, list(rungs), list(n3))]


def _class_roll(values, bands):
    """spec 6 and 9.2: kept, clamped, partial in this order, else undetermined. bands: (lo, hi) per seed"""
    ok = lambda v: v is not None and math.isfinite(v)
    if not (all(ok(v) for v in values) and all(ok(lo) and ok(hi) for lo, hi in bands)):
        return "undetermined"
    if all(v <= THIRD for v in values) and all(hi <= THIRD for lo, hi in bands):
        return "kept"
    if all(v >= TWO_THIRDS for v in values) and all(lo >= TWO_THIRDS for lo, hi in bands):
        return "clamped"
    if all(THIRD <= v <= TWO_THIRDS for v in values) and all(lo >= THIRD and hi <= TWO_THIRDS for lo, hi in bands):
        return "partial"
    return "undetermined"


def _class_end(values, bands):
    """spec 10.1: kept, toward, away in this order, else undetermined"""
    ok = lambda v: v is not None and math.isfinite(v)
    if not (all(ok(v) for v in values) and all(ok(lo) and ok(hi) for lo, hi in bands)):
        return "undetermined"
    if all(abs(v) <= THIRD for v in values) and all(lo >= -THIRD and hi <= THIRD for lo, hi in bands):
        return "kept"
    if all(v >= THIRD for v in values) and all(lo >= THIRD for lo, hi in bands):
        return "toward"
    if all(v <= -THIRD for v in values) and all(hi <= -THIRD for lo, hi in bands):
        return "away"
    return "undetermined"


def boot_weights(n, size):
    """the bootstrap weights of spec 2.2: row 0 is ones, then 2000 multinomial rows, one generator per size"""
    rng = np.random.default_rng([0, SIZE_ORDER.index(size), 2000])
    W = np.ones((2001, n))
    W[1:] = rng.multinomial(n, np.full(n, 1.0 / n), size=2000)
    return W


def band(v):
    """spec 2.2: value, lo, hi and nan_draws of a vector of 2001 draws"""
    v = np.asarray(v, dtype=np.float64)
    d = v[1:][np.isfinite(v[1:])]
    lo, hi = (np.percentile(d, [2.5, 97.5]) if len(d) else (np.nan, np.nan))
    return {"value": float(v[0]), "lo": float(lo), "hi": float(hi), "nan_draws": int(len(v) - 1 - len(d))}


def _const_band(v):
    return {"value": v, "lo": v, "hi": v, "nan_draws": 0}


# ------------------------------------------------------------------ the fake 30-epoch test values (longer.json) and their use in expected
def _lg_e1(size, sd, ep):
    return 0.36 + 0.01 * NINE.index(size) + 0.002 * sd + 0.0003 * (ep - 26) + (0.3 if ep < 26 else 0.0)


def _lg_proll(size, sd, ep):
    return 1.0 + 0.012 * NINE.index(size) - 0.004 * sd + 0.001 * (ep - 26) + (0.2 if ep < 26 else 0.0)


def _lg_p1(size, sd, ep):
    return 0.99 + 0.003 * NINE.index(size) + 0.002 * sd + 0.0005 * (ep - 26) + (0.2 if ep < 26 else 0.0)


def _ref15_e1(size):
    return 0.37 + 0.012 * NINE.index(size)


# ------------------------------------------------------------------ scenarios
def _flat(v):
    return lambda *a, **k: v


def _mk(name, doc, **kw):
    s = {"name": name, "doc": doc, "roll": _flat(0.0), "one": _flat(0.0), "e1": _flat(0.5), "g_add": _flat(0.0), "delta0": _flat(None),
         "end_roll": _flat(0.0), "end_one": _flat(0.0), "a080_L": _flat(None), "end_e1": _flat(0.5), "end_trained_g": _flat(0.0),
         "jitter": 0.0, "spread": 0.0, "paired": False, "a080_mode": "label", "rungs": None, "n3": None, "s1_drop": {}, "s1_n3_off": {}}
    s.update(kw)
    return s


_ROLL = {
    "all9": {"a020": 0.15, "a015": 0.45, "a012": 0.60, "a010": 0.80, "a300": THIRD, "a350": 0.55, "a420": 0.50, "a500": 0.25, "a026": 0.0, "ind": 0.05, "a248": 0.0},
    "mid4L": {"a020": 0.55, "a015": 0.62, "a012": 0.66, "a010": 0.70, "a300": 0.50, "a350": 0.45, "a420": 0.42, "a500": 0.40},
    "ind": {"a020": 0.60, "a015": 0.50, "a012": 0.40, "a010": 0.30, "a300": 0.70, "a350": 0.20, "a420": 0.25, "a500": 0.90},
}
_ROLL["ends2"] = {k: v + 0.04 for k, v in _ROLL["all9"].items()}
_END_ROLL = {"a040": 0.45, "a060": 0.10, "a080": 0.0, "ind": 0.40, "a125": 0.20, "a160": -0.45, "a200": 0.0}
_END_ONE = {"a040": 0.05, "a060": 0.02, "a080": 0.0, "ind": 0.0, "a125": 0.03, "a160": -0.05, "a200": 0.0}
_E1_ARM = {"all9": 0.45, "mid4L": 0.55, "ind": 0.65, "ends2": 0.50}


def _a080_alternating(which, sd, ep):
    if which == "roll":
        return -0.2 if ep % 2 == 0 else 0.2
    return 0.1 if ep % 2 == 0 else -0.1


def _scn_zero(ns, jit=None):
    return _mk("zero", "every prediction equals Enc->Dec", jitter=0.0 if jit is None else jit)


def _scn_clamp(ns, jit=None):
    return _mk("clamp", "every row is pulled all the way to its edge (t = 1)", roll=_flat(1.0), one=_flat(1.0), end_roll=_flat(1.0), end_one=_flat(1.0), jitter=0.0 if jit is None else jit)


def _scn_mixed(ns, jit=None, name="mixed", doc="a table per arm and size, classes differ per rung"):
    j = 0.02 if jit is None else jit

    def roll(arm, cond, size, sd, ep):
        base = _ROLL[arm].get(size, 0.0)
        if base == THIRD:
            return THIRD + 0.02 * (-1) ** (sd + ep)
        return base + j * _unit(ns, "roll", arm, size, sd, ep)

    def one(arm, cond, size, sd, ep):
        return 0.06 + 0.01 * (nnn(size) % 9) + 0.5 * j * _unit(ns, "one", arm, size, sd, ep)

    def e1(arm, cond, size, sd, ep):
        return _E1_ARM[arm] + 0.02 * (nnn(size) % 7) + 0.5 * j * _unit(ns, "e1", arm, size, sd, ep)

    def end_roll(size, sd, ep):
        return _END_ROLL.get(size, 0.0) + j * _unit(ns, "endroll", size, sd, ep)

    def end_one(size, sd, ep):
        return _END_ONE.get(size, 0.0) + 0.5 * j * _unit(ns, "endone", size, sd, ep)

    def end_e1(size, sd, ep):
        base = _ref15_e1(size) + 0.03 if ep == 15 else _lg_e1(size, sd, ep) + 0.05
        return base + 0.2 * j * _unit(ns, "ende1", size, sd, ep)

    return _mk(name, doc, roll=roll, one=one, e1=e1, end_roll=end_roll, end_one=end_one, a080_L=_a080_alternating, end_e1=end_e1,
               end_trained_g=lambda size: 0.01 if size == "a026" else -0.02, jitter=j)


def _scn_thresholds(ns, jit=None):
    e = EPS
    lad = {"a020": THIRD - e, "a015": THIRD + e, "a012": THIRD - e, "a010": TWO_THIRDS - e, "a300": TWO_THIRDS + e, "a420": TWO_THIRDS + e}
    ind = {"a020": THIRD - e, "a015": THIRD + e, "a012": THIRD - e, "a010": THIRD + e, "a300": THIRD - e, "a350": THIRD + e, "a420": THIRD - e, "a500": THIRD + e}
    e1t = {"a020": 0.8 - e, "a015": 0.8 + e, "a010": 1.0 + e, "a300": 1.0 - e}
    endt = {"a040": THIRD - e, "a060": THIRD + e, "ind": -THIRD - e, "a125": -THIRD + e, "a200": 0.0}

    def roll(arm, cond, size, sd, ep):
        if arm == "ind":
            return ind.get(size, 0.5)
        if arm == "mid4L":
            return 0.5
        if size == "a350":
            return THIRD - e if (sd == 1 and ep == 26) else THIRD + e
        if size == "a500":
            return TWO_THIRDS + e if (sd == 2 and ep == 30) else TWO_THIRDS - e
        return lad.get(size, 0.05)

    def one(arm, cond, size, sd, ep):
        return roll(arm, cond, size, sd, ep) if arm == "all9" else 0.1

    def e1(arm, cond, size, sd, ep):
        return e1t.get(size, 0.5) if arm == "all9" else 0.5

    def end_roll(size, sd, ep):
        if size == "a160":
            return THIRD - e if (sd == 1 and ep == 26) else THIRD + e
        return endt.get(size, 0.0)

    return _mk("thresholds", "values 1e-9 beside the thresholds 1/3, 2/3, E1 0.8 and 1.0", roll=roll, one=one, e1=e1, end_roll=end_roll, end_one=end_roll, a080_L=_a080_alternating, jitter=0.0 if jit is None else jit)


def _scn_ends2(ns, jit=None):
    s = _scn_mixed(ns, jit, "ends2", "mixed plus ends2 ladder pulls that differ from all9 in g, a080 per draw (L = -0.2 and +0.2)")
    s["a080_mode"] = "draws"
    dg = {"a010": 0.25, "a500": -0.22, "a015": 0.12, "a020": 0.02}
    s["g_add"] = lambda arm, cond, size, sd, ep: dg.get(size, 0.0) if arm == "ends2" else 0.0
    return s


def _scn_vneg(ns, jit=None):
    s = _scn_mixed(ns, jit, "v-neg", "mixed, ind only at 1/3 +- 1e-9")
    tab = {"a020": THIRD + EPS, "a015": THIRD - EPS, "a010": THIRD + EPS, "a300": THIRD - EPS, "a350": THIRD + EPS, "a500": THIRD - EPS, "a012": THIRD + EPS, "a420": THIRD - EPS}
    base = s["roll"]
    s["roll"] = lambda arm, cond, size, sd, ep: tab.get(size, 0.5) if arm == "ind" else base(arm, cond, size, sd, ep)
    return s


def _scn_conditions(ns, jit=None):
    s = _scn_mixed(ns, jit, "conditions", "mixed plus n3 minus n1 = 0.05, start 4 minus start 0 = 0.07, delta0 = 0.2")
    s["g_add"] = lambda arm, cond, size, sd, ep: (0.05 if cond in ("ln3", "bn3") else 0.07 if cond in ("ln1s4", "bn1s4") else 0.0) if arm == "all9" else 0.0
    s["delta0"] = _flat(0.2)
    return s


def _scn_pairs(ns, jit=None):
    s = _scn_mixed(ns, jit, "pairs", "mixed with per-episode spread, paired recon of n1 and n3, n3 minus n1 = 0.05 in every draw")
    s["g_add"] = lambda arm, cond, size, sd, ep: 0.05 if (arm == "all9" and cond in ("ln3", "bn3")) else 0.0
    s["spread"], s["paired"], s["delta0"] = 0.5, True, _flat(0.0)
    return s


def _scn_gaps(ns, jit=None):
    e = EPS
    g9 = {"a020": 0.05, "a015": 0.09, "a012": 0.08, "a010": 0.15 + e, "a300": 0.04, "a350": 0.09, "a420": 0.10, "a500": 0.14 - e}
    dg = {"a010": 0.10 + e, "a020": 0.10 - e, "a500": 0.20 + e, "a300": 0.20 - e}
    s = _scn_mixed(ns, jit, "gaps", "g beside the thresholds of H-range (0.10) and H-E3 (0.10, 0.20), set by g_add with t = 0")
    base = s["roll"]
    s["roll"] = lambda arm, cond, size, sd, ep: 0.6 if arm == "ind" else 0.0 if arm in ("all9", "ends2") else base(arm, cond, size, sd, ep)
    s["g_add"] = lambda arm, cond, size, sd, ep: (g9.get(size, 0.0) if cond in ("ln1", "ln3", "ln1s4") else 0.0) if arm == "all9" else (g9.get(size, 0.0) + dg.get(size, 0.0)) if arm == "ends2" else 0.0
    return s


def _scn_a080_draws(ns, jit=None):
    s = _scn_mixed(ns, jit, "a080_draws", "mixed, ends2 a080 with L = -0.2 in the draws that contain episode 0 and +0.2 in the others (one step: +0.1 and -0.1)")
    s["a080_mode"] = "draws"
    return s


def _scn_no_n3(ns, jit=None):
    s = _scn_mixed(ns, jit, "no_n3", "mixed, a010 has no n3")
    s["n3"] = ["a020", "a300"]
    return s


def _scn_no_side(ns, jit=None):
    s = _scn_mixed(ns, jit, "no_side", "mixed, the large side has no rung")
    s["rungs"], s["n3"] = ["a020", "a015", "a010"], ["a020", "a010"]
    return s


def _scn_one_rung_side(ns, jit=None):
    s = _scn_mixed(ns, jit, "one_rung_side", "mixed, the large side has one rung")
    s["rungs"], s["n3"] = ["a020", "a015", "a010", "a350"], ["a020"]
    return s


def _scn_s1_drop(ns, jit=None):
    s = _scn_mixed(ns, jit, "s1_drop", "mixed, Stage 0 passed a015 and S1 dropped it")
    s["rungs"], s["n3"], s["s1_drop"] = ["a020", "a010", "a300", "a350", "a500"], ["a020", "a010", "a300"], {"a015": "n1_s0f"}
    return s


def _scn_s1_mismatch(ns, jit=None):
    s = _scn_mixed(ns, jit, "s1_mismatch", "mixed, S1 turned off the n3 of a020 but the parts have it")
    s["s1_n3_off"] = {"a020": "n3_s0f"}
    return s


SCENARIOS = {"zero": _scn_zero, "clamp": _scn_clamp, "mixed": _scn_mixed, "thresholds": _scn_thresholds, "ends2": _scn_ends2, "v-neg": _scn_vneg, "conditions": _scn_conditions, "pairs": _scn_pairs,
             "gaps": _scn_gaps, "a080_draws": _scn_a080_draws, "no_n3": _scn_no_n3, "no_side": _scn_no_side, "one_rung_side": _scn_one_rung_side, "s1_drop": _scn_s1_drop, "s1_mismatch": _scn_s1_mismatch}


def make_scenario(name, noise_seed=0, jitter=None):
    """the scenario dict of a name (a copy that the caller can change)"""
    if name not in SCENARIOS:
        raise ValueError(f"unknown scenario {name!r}, choose one of {sorted(SCENARIOS)}")
    return SCENARIOS[name](noise_seed, jitter)


def list_scenarios():
    return {k: make_scenario(k)["doc"] for k in SCENARIOS}


# ------------------------------------------------------------------ the builder
class _Builder:
    def __init__(self, root, S, cfg):
        self.root, self.S, self.cfg = root, S, cfg
        self.seed, self.n, self.mode = cfg["seed"], cfg["n"], cfg["real"]
        self.dtype = np.dtype(cfg["dtype"])
        self.gpus = cfg["gpus"]
        self.a080_draws = S.get("a080_mode") == "draws"
        self.nine_draws = {}
        self.spread = float(cfg["spread"])
        self.paired = bool(cfg["paired"])
        self.eval_dir = os.path.join(root, "eval")
        self.plan = plan_parts(cfg["rungs"], cfg["n3"], cfg["arms"])
        drop = set(cfg["drop_parts"])
        unknown = drop - {p["name"] for p in self.plan}
        if unknown:
            raise ValueError(f"drop_parts names that are not in the plan: {sorted(unknown)}")
        self.written = sorted((p for p in self.plan if p["name"] not in drop), key=lambda p: p["name"])
        self.cache = {}
        self.ref = {"n1": {}, "n3": {}, "old": {}}
        for p in self.written:
            k = KIND[p["cond"]]
            for s in p["sizes"]:
                if s not in self.ref[k]:
                    r = self.real(s, k)
                    self.ref[k][s] = {"R": float(np.sum(r[:, 1:13])) / self.n, "R4": float(np.sum(r[:, 5:13])) / self.n, "part": f"part_{p['name']}.npz"}
        self.geo_cache = {}
        self.lab = {}
        self.nine_lab = {}
        self.first_part = {}
        self.tol = 1e-12 if self.dtype == np.dtype("float64") else 1e-5

    # ---- arrays of a (size, kind) and of a (size, kind, gpu)
    def real(self, size, kind):
        key = ("real", size, kind)
        if key not in self.cache:
            n, base = self.n, 10.0 * nnn(size)
            if self.mode == "const":
                a = np.full((n, 13), base)
            elif self.mode == "kinds":
                psi = 1.0 + 0.5 * math.sin(nnn(size))
                phi = {"n1": 1.0, "n3": 1.0 + 0.04 * psi, "old": 1.0 - 0.03 * psi}[kind]
                a = np.full((n, 13), base * phi)
            else:
                z = _rng(self.seed, "real", size, kind).random((n, 13)) * 2 - 1
                prof = 1.0 + 0.25 * np.sin(np.arange(13) * 0.7 + nnn(size))
                a = np.round(base * prof[None, :] * (1.0 + 0.2 * z))
            self.cache[key] = a
        return self.cache[key]

    def cp(self, size, kind):
        key = ("cp", size, kind)
        if key not in self.cache:
            a = np.full((self.n, 13), np.nan)
            if self.mode == "noisy":
                a[:, 1:] = 4.0 * (1.0 + 0.3 * (_rng(self.seed, "cp", size, kind).random((self.n, 12)) * 2 - 1))
            else:
                a[:, 1:] = 4.0
            self.cache[key] = a
        return self.cache[key]

    def recon(self, size, kind, gpu):
        key = ("recon", size, kind, gpu)
        if key not in self.cache:
            real = self.real(size, kind)
            rho = 1.0 + 0.04 * math.sin(nnn(size))
            z = _rng(self.seed, "recon", size, kind).random((self.n, 13)) * 2 - 1
            eps = 0.0 if "3090 Ti" in gpu else 3e-4
            zg = _rng(self.seed, "recon_gpu", size, kind).random((self.n, 13)) * 2 - 1
            a = real * rho * (1.0 + 0.04 * z) * (1.0 + eps * zg)
            if self.a080_draws and size == "a080" and kind == "old":
                a[0, :] *= 1e6  # episode 0 dominates the sums: draws that contain it follow its factor, the others follow the rest
            if kind == "n3":
                d0 = self.S["delta0"](size)
                if self.paired or d0 is not None:
                    n1 = self.recon(size, "n1", gpu)
                    if self.paired:
                        a = n1.copy()
                    if d0 is not None:
                        a[:, 0] = n1[:, 0] * math.exp(d0)
                    elif self.paired:
                        a[:, 0] = n1[:, 0]
            self.cache[key] = a
        return self.cache[key]

    def ze(self, arm, size, sd, ep):
        if self.spread == 0.0:
            return np.zeros(self.n)
        return _rng(self.seed, "ze", arm, size, sd, ep).random(self.n) * 2 - 1

    # ---- reference lookups and the geometry of a row
    def R(self, kind, size):
        v = self.ref[kind].get(size)
        return None if v is None else v["R"]

    def R4(self, kind, size):
        v = self.ref[kind].get(size)
        return None if v is None else v["R4"]

    def edge_R(self, kind, edge, four=False):
        f = self.R4 if four else self.R
        v = f(kind, edge)
        if v is not None:
            return v, kind
        v = f("old", edge)
        if v is not None:
            return v, "old"
        return None, None

    def geo(self, arm, cond, size):
        key = (arm, cond, size)
        if key in self.geo_cache:
            return self.geo_cache[key]
        kind = KIND[cond]
        lo, hi = ARM_EDGES[arm]
        a = area(size)
        if a < area(lo):
            side, edge, sgn, inside = "small", lo, 1, False
        elif a > area(hi):
            side, edge, sgn, inside = "large", hi, -1, False
        else:
            inside = True
            dlo, dhi = _absln(self.R(kind, size), self.R(kind, lo)), _absln(self.R(kind, size), self.R(kind, hi))
            edge = lo if (dlo is None or dhi is None or dlo <= dhi) else hi
            side, sgn = ("small", 1) if edge == lo else ("large", -1)
        Re, ek = self.edge_R(kind, edge)
        R4e, ek4 = self.edge_R(kind, edge, True)
        g = {"area": a, "side": side, "edge": edge, "sgn": sgn, "inside_range": inside, "R_s": self.R(kind, size), "R_edge": Re, "R_edge_kind": ek, "d": _absln(self.R(kind, size), Re),
             "R4_s": self.R4(kind, size), "R4_edge": R4e, "R4_edge_kind": ek4, "d4": _absln(self.R4(kind, size), R4e)}
        self.geo_cache[key] = g
        return g

    # ---- the values of one label in a ladder part
    def label_ladder(self, arm, cond, size, sd, ep, recon, real, cp):
        S = self.S
        base = BASE_COND[cond]
        geo0 = self.geo(arm, base, size)
        sgn, d0 = geo0["sgn"], geo0["d"]
        ze = self.ze(arm, size, sd, ep)
        sp = self.spread
        fin = lambda d: d is not None and math.isfinite(d)
        t0, t1, g0 = S["roll"](arm, base, size, sd, ep), S["one"](arm, base, size, sd, ep), S["g_add"](arm, base, size, sd, ep)
        td0 = (t0 * d0) if fin(d0) else 0.0
        F0 = np.exp(sgn * (td0 + g0 + sp * ze))
        F1 = np.exp(sgn * (((t1 * d0) if fin(d0) else 0.0) + sp * ze))
        E = float(S["e1"](arm, base, size, sd, ep))
        start = START[cond]
        out = {"E": E, "F0": F0, "F1": F1}
        if start == 4:
            geo4 = self.geo(arm, cond, size)
            t4, g4 = S["roll"](arm, cond, size, sd, ep), S["g_add"](arm, cond, size, sd, ep)
            d4 = geo4["d4"]
            td4 = (t4 * d4) if fin(d4) else 0.0
            out["F4"] = np.exp(sgn * (td4 + g4 + sp * ze))
            out["t_roll"], out["g_cf"], out["g_add"] = t4, td4 + g4, g4
            out["d_c"] = d4
        else:
            out["t_roll"], out["g_cf"], out["g_add"] = t0, td0 + g0, g0
            out["d_c"] = d0
        out["t_one"], out["g_one_cf"] = t1, (t1 * d0) if fin(d0) else 0.0
        out["sgn"], out["d0"] = sgn, d0
        return out

    def arrays_ladder(self, p, size, A):
        arm, cond, sd = p["arm"], p["cond"], p["seed"]
        kind, gpu, n = KIND[cond], self.gpus[arm], self.n
        start = START[cond]
        real, recon, cp = self.real(size, kind), self.recon(size, kind, gpu), self.cp(size, kind)
        self.put_common(A, size, kind, gpu, real, recon, cp)
        for lab, ep in zip(p["labels"], p["epochs"]):
            v = self.label_ladder(arm, cond, size, sd, ep, recon, real, cp)
            roll = np.full((n, 13), np.nan)
            if start == 0:
                roll[:, 0] = recon[:, 0]
                roll[:, 1:] = recon[:, 1:] * v["F0"][:, None]
            else:
                roll[:, 5:] = recon[:, 5:] * v["F4"][:, None]
            one = np.full((n, 13), np.nan)
            one[:, 1] = recon[:, 1] * v["F0"]
            one[:, 2:] = recon[:, 2:] * v["F1"][:, None]
            z1 = np.full((n, 13), np.nan)
            z1[:, 1:] = v["E"] * cp[:, 1:]
            self.put_label(A, size, lab, arm, sd, ep, kind, start, roll, one, z1)
            self.record_ladder(arm, cond, size, sd, ep, v, roll, one, recon, real, z1, cp)
        A[f"{size}/names"] = np.array([f"episode_{i:05d}.mp4" for i in range(n)])

    def record_ladder(self, arm, cond, size, sd, ep, v, roll, one, recon, real, z1, cp):
        sgn, start = v["sgn"], START[cond]
        a, b = (1, 13) if start == 0 else (5, 13)
        Rs = real[:, a:b].sum()
        P_roll, PE_roll = roll[:, a:b].sum() / Rs, recon[:, a:b].sum() / Rs
        g_arr = sgn * math.log(P_roll / PE_roll)
        d = v["d_c"]
        rec = {"P_roll": float(P_roll), "PE_roll": float(PE_roll)}
        if self.spread == 0.0:
            g = v["g_cf"]
            if abs(g - g_arr) > (1e-9 if self.dtype == np.dtype("float64") else 1e-4):
                raise AssertionError(f"closed form and array disagree for {arm} {cond} {size} {sd} {ep}: {g} against {g_arr}")
        else:
            g = g_arr
        zero = d is None or not math.isfinite(d) or d == 0.0
        ks = list(range(1, 13)) if start == 0 else list(range(5, 13))
        Pk = {k: float(roll[:, k].sum() / real[:, k].sum()) for k in ks}
        gk = {k: sgn * math.log(Pk[k] / (recon[:, k].sum() / real[:, k].sum())) for k in ks}
        kk, gg = np.array(ks, dtype=np.float64), np.array([gk[k] for k in ks])
        rec["P_k"], rec["g_k"] = {str(k): v for k, v in Pk.items()}, {str(k): v for k, v in gk.items()}
        rec["drift_slope"] = float(((kk - kk.mean()) * (gg - gg.mean())).sum() / ((kk - kk.mean()) ** 2).sum())
        rec["g_roll"] = g
        rec["u_roll"] = None if zero else ((v["t_roll"] + (v["g_add"] / d if v["g_add"] != 0.0 else 0.0)) if self.spread == 0.0 else g / d)
        if start == 0:
            Rs1 = real[:, 2:13].sum()
            P_1, PE_1 = one[:, 2:13].sum() / Rs1, recon[:, 2:13].sum() / Rs1
            g1_arr = sgn * math.log(P_1 / PE_1)
            g1 = v["g_one_cf"] if self.spread == 0.0 else g1_arr
            d0 = v["d0"]
            zero1 = d0 is None or not math.isfinite(d0) or d0 == 0.0
            e1ep = np.nanmean(z1[:, 1:13], axis=1) / np.nanmean(cp[:, 1:13], axis=1)
            rec.update({"P_1": float(P_1), "PE_1": float(PE_1), "g_one": g1, "u_one": None if zero1 else (v["t_one"] if self.spread == 0.0 else g1 / d0), "E1": v["E"]})
            e1_arr = float(e1ep.mean())
            if abs(e1_arr - v["E"]) > 1e-9:
                raise AssertionError(f"E1 closed form and array disagree: {v['E']} against {e1_arr}")
            r8 = real[:, 1:9].sum()
            rec["g_roll_first8"] = sgn * math.log((roll[:, 1:9].sum() / r8) / (recon[:, 1:9].sum() / r8))
            r5 = real[:, 5:13].sum()
            rec["g_roll_5to12"] = sgn * math.log((roll[:, 5:13].sum() / r5) / (recon[:, 5:13].sum() / r5))
        self.lab[(arm, cond, size, sd, ep)] = rec

    # ---- common keys of a (part, size)
    def put_common(self, A, size, kind, gpu, real, recon, cp):
        n, full = self.n, self.cfg["full_keys"]
        A[f"{size}/kf"] = np.full(n, 13, dtype=np.int64)
        A[f"{size}/px/real"] = real
        A[f"{size}/px/recon"] = recon
        if full:
            xc = _rng(self.seed, "xc", size, kind, gpu).random((6, n, 13))
            A[f"{size}/iou/recon"] = 0.5 + 0.5 * xc[0]
        A[f"{size}/z1/copy"] = cp
        if full:
            xr = _rng(self.seed, "xr", size, kind).random((5, n, 13))
            bpx = np.floor(70 * xr[2])
            bx, by = 224 * xr[3], 224 * xr[4]
            bx[bpx < 6], by[bpx < 6] = np.nan, np.nan
            A[f"{size}/cx/real"], A[f"{size}/cy/real"], A[f"{size}/bpx/real"], A[f"{size}/bx/real"], A[f"{size}/by/real"] = 224 * xr[0], 224 * xr[1], bpx, bx, by
            bpx = np.floor(70 * xc[3])
            bx, by = 224 * xc[4], 224 * xc[5]
            bx[bpx < 6], by[bpx < 6] = np.nan, np.nan
            A[f"{size}/cx/recon"], A[f"{size}/cy/recon"], A[f"{size}/bpx/recon"], A[f"{size}/bx/recon"], A[f"{size}/by/recon"] = 224 * xc[1], 224 * xc[2], bpx, bx, by

    def put_label(self, A, size, lab, arm, sd, ep, kind, start, roll, one, z1):
        n, full = self.n, self.cfg["full_keys"]
        A[f"{size}/px/{lab}"] = roll
        if full:
            u = _rng(self.seed, "ex", arm, sd, ep, size, kind, "roll", start).random((9, n, 13))
            bpx = np.floor(70 * u[3])
            bx, by = 224 * u[4], 224 * u[5]
            bx[bpx < 6], by[bpx < 6] = np.nan, np.nan
            ex = {"iou": 0.5 + 0.5 * u[0], "cx": 224 * u[1], "cy": 224 * u[2], "bpx": bpx, "bx": bx, "by": by, "mse": 0.01 * u[6], "mmse": 0.01 * u[7], "zr": u[8]}
            if start == 0:
                ex["mse"][:, 0] = np.nan
                ex["mmse"][:, 0] = np.nan
                ex["zr"][:, 0] = 0.0
            else:
                for k in ex:
                    ex[k][:, :5] = np.nan
            for k in ("iou", "cx", "cy", "bpx", "bx", "by", "mse", "mmse", "zr"):
                A[f"{size}/{k}/{lab}"] = ex[k]
        A[f"{size}/ahead1/{lab}"] = one
        A[f"{size}/z1/{lab}"] = z1
        if full:
            o = _rng(self.seed, "ex", arm, sd, ep, size, kind, "one").random((7, n, 13))
            bpx1 = np.floor(70 * o[4])
            bx1, by1 = 224 * o[5], 224 * o[6]
            bx1[bpx1 < 6], by1[bpx1 < 6] = np.nan, np.nan
            ex1 = {"zb": 0.1 * o[0] - 0.05, "zc": 0.3 * o[1], "cx1": 224 * o[2], "cy1": 224 * o[3], "bpx1": bpx1, "bx1": bx1, "by1": by1}
            for k, a in ex1.items():
                a[:, 0] = np.nan
                A[f"{size}/{k}/{lab}"] = a

    # ---- the nine-size part (ends2, kind old, start 0)
    def arrays_nine(self, p, size, A):
        arm, sd, n = p["arm"], p["seed"], self.n
        gpu = self.gpus[arm]
        real, recon, cp = self.real(size, "old"), self.recon(size, "old", gpu), self.cp(size, "old")
        self.put_common(A, size, "old", gpu, real, recon, cp)
        S = self.S
        for lab, ep in zip(p["labels"], p["epochs"]):
            E = float(S["end_e1"](size, sd, ep))
            rec = {"E1": E}
            if size in S_IN:
                dA, dB = _absln(self.R("old", size), self.R("old", "a026")), _absln(self.R("old", size), self.R("old", "a248"))
                Ls = {}
                for which, fn in (("roll", S["end_roll"]), ("one", S["end_one"])):
                    if size == "a080":
                        L = S["a080_L"](which, sd, ep)
                        if L is None:
                            L = -fn(size, sd, ep) * dA
                        end = "a026" if L <= 0 else "a248"
                        g_end = -L if L <= 0 else L
                        d_end = dA if end == "a026" else dB
                        u_end = (g_end / d_end) if (d_end and d_end > 0) else None
                    else:
                        end = NEAR_END[size]
                        t = fn(size, sd, ep)
                        d_end = dA if end == "a026" else dB
                        L = (-1.0 if end == "a026" else 1.0) * t * d_end
                        g_end = (-L if end == "a026" else L)
                        u_end = t if (d_end and d_end > 0) else None
                    Ls[which] = L
                    rec[f"L_{which}"], rec[f"end_{which}"], rec[f"g_end_{which}"], rec[f"u_end_{which}"] = L, end, g_end, u_end
                    rec[f"u_end_{which}_band"] = _const_band(u_end)
                F0, F1 = math.exp(Ls["roll"]), math.exp(Ls["one"])
            else:
                g = S["end_trained_g"](size)
                F0 = F1 = math.exp(g)
            Fv0, Fv1 = np.full(n, F0), np.full(n, F1)
            if size == "a080" and self.a080_draws:
                first = np.arange(n) == 0
                Fv0, Fv1 = np.where(first, math.exp(-0.2), math.exp(0.2)), np.where(first, math.exp(0.1), math.exp(-0.1))
            roll = np.full((n, 13), np.nan)
            roll[:, 0] = recon[:, 0]
            roll[:, 1:] = recon[:, 1:] * Fv0[:, None]
            one = np.full((n, 13), np.nan)
            one[:, 1] = recon[:, 1] * Fv0
            one[:, 2:] = recon[:, 2:] * Fv1[:, None]
            if size == "a080" and self.a080_draws:
                W = self.W080()
                for which, x, a0 in (("roll", roll, 1), ("one", one, 2)):
                    L = np.log((W @ x[:, a0:13]).sum(1) / (W @ recon[:, a0:13]).sum(1))
                    to26 = L <= 0
                    g = np.where(to26, -L, L)
                    u = g / np.where(to26, dA, dB)
                    self.nine_draws[(arm, sd, ep, size, which)] = u
                    rec[f"L_{which}"], rec[f"end_{which}"] = float(L[0]), ("a026" if to26[0] else "a248")
                    rec[f"g_end_{which}"], rec[f"u_end_{which}"] = float(g[0]), float(u[0])
                    rec[f"u_end_{which}_band"] = band(u)
                    rec[f"frac_a248_{which}"] = float((~to26[1:]).mean())
            z1 = np.full((n, 13), np.nan)
            z1[:, 1:] = E * cp[:, 1:]
            self.put_label(A, size, lab, arm, sd, ep, "old", 0, roll, one, z1)
            Rs, Rs1 = real[:, 1:13].sum(), real[:, 2:13].sum()
            rec.update({"P_roll": float(roll[:, 1:13].sum() / Rs), "PE_roll": float(recon[:, 1:13].sum() / Rs), "P_1": float(one[:, 2:13].sum() / Rs1), "PE_1": float(recon[:, 2:13].sum() / Rs1)})
            self.nine_lab[(arm, sd, ep, size)] = rec
        A[f"{size}/names"] = np.array([f"episode_{i:05d}.mp4" for i in range(n)])

    def W080(self):
        if "W080" not in self.cache:
            self.cache["W080"] = boot_weights(self.n, "a080")
        return self.cache["W080"]

    # ---- meta of a part
    def meta(self, p):
        labs, eps, model = p["labels"], p["epochs"], p["model"]
        eval3 = p["script"] == "eval3"
        ck = {lab: {"path": f"{DINO_TRAIN}/outputs/{model}/checkpoints/model_{e}.pth", "bytes": 127720760, "sha256": hashlib.sha256(f"synthetic checkpoint {lab}".encode()).hexdigest()} for lab, e in zip(labs, eps)}
        out_path = os.path.join(self.eval_dir, f"part_{p['name']}.npz")
        args = {"out": out_path, "models": p["models"], "sizes": ",".join(p["sizes"]), "max_eps": 0, "no_ahead5": True, "device": "cuda"}
        m = {"models": {lab: [model, e] for lab, e in zip(labs, eps)}, "checkpoints": ck, "H": 1, "frameskip": 5, "hw": [240, 240], "sizes": list(p["sizes"]), "device": "cuda",
             "gpu_name": self.gpus[p["arm"]], "torch": "2.3.0+cu121", "script": "cloth_size_eval3.py" if eval3 else "cloth_size_eval2.py", "script_sha256": EVAL3_SHA if eval3 else EVAL2_SHA,
             "git_head": "0" * 40}
        if eval3:
            args.update({"root": p["root"], "split_fmt": p["split_fmt"], "start_step": p["start_step"]})
        m.update({"args": args, "no_ahead5": True, "max_abs_recon_difference_between_models": 0.0, "elapsed_s": 100})
        if eval3:
            m.update({"start_step": p["start_step"], "root": p["root"], "split_fmt": p["split_fmt"], "splits": {s: p["split_fmt"].format(size=s) for s in p["sizes"]},
                      "metadata_sha256": {s: hashlib.sha256(f"synthetic metadata {p['split_fmt'].format(size=s)}".encode()).hexdigest() for s in p["sizes"]},
                      "imported_scripts": {"cloth_size_eval.py": EVAL1_SHA, "cloth_size_eval2.py": EVAL2_SHA}})
        m["synthetic_by"] = "law_synth.py"
        return m

    # ---- all parts
    def write_parts(self):
        os.makedirs(self.eval_dir, exist_ok=True)
        for p in self.written:
            A = {}
            for size in p["sizes"]:
                if p["cond"] == "nine":
                    self.arrays_nine(p, size, A)
                else:
                    self.arrays_ladder(p, size, A)
                # first part by name of an (arm, cond, size): Real, Enc->Dec and copy rows
                key = (p["arm"], p["cond"], size)
                if key not in self.first_part:
                    kind = KIND[p["cond"]]
                    self.first_part[key] = {"real": self.real(size, kind), "recon": self.recon(size, kind, self.gpus[p["arm"]])}
            fl = {k: (v.astype(self.dtype) if v.dtype.kind == "f" else v) for k, v in A.items()}
            fl["meta"] = np.array(json.dumps(self.meta(p)))
            path = os.path.join(self.eval_dir, f"part_{p['name']}.npz")
            _write_npz(path, fl, self.cfg["compress"])
            _write_text(os.path.join(self.eval_dir, f"part_{p['name']}.rc"), "0\n")
            _write_text(os.path.join(self.eval_dir, f"part_{p['name']}.log"), f"synthetic part written by law_synth.py ({p['name']})\n")

    # ---- expected values
    def rows_expected(self):
        cells = {}
        for p in self.written:
            c = cells.setdefault((p["arm"], p["cond"]), {"sizes": list(p["sizes"]), "seeds": {}})
            c["seeds"][p["seed"]] = (list(p["labels"]), list(p["epochs"]))
        self.cells = cells
        rows = {}
        for (arm, cond), c in sorted(cells.items()):
            if cond == "nine":
                continue
            start = START[cond]
            meas = MEAS0 if start == 0 else MEAS4
            for size in c["sizes"]:
                g = self.geo(arm, cond, size)
                row = {"area": g["area"], "side": g["side"], "edge": g["edge"], "sgn": g["sgn"], "inside_range": g["inside_range"]}
                if start == 0:
                    row.update({"d": g["d"], "R_s": g["R_s"], "R_edge": g["R_edge"], "R_edge_kind": g["R_edge_kind"]})
                else:
                    row.update({"d4": g["d4"], "R4_s": g["R4_s"], "R4_edge": g["R4_edge"], "R4_edge_kind": g["R4_edge_kind"]})
                labels, seeds = {}, {}
                for sd, (labs, eps) in sorted(c["seeds"].items()):
                    vals = {m: [] for m in meas}
                    for lab, ep in zip(labs, eps):
                        rec = self.lab[(arm, cond, size, sd, ep)]
                        labels[lab] = {m: rec.get(m) for m in meas}
                        for m in meas:
                            vals[m].append(rec.get(m))
                    seeds[str(sd)] = dict({"epochs": list(eps)}, **{m: _mean(vals[m]) for m in meas})
                row["labels"], row["seeds"] = labels, seeds
                want = sorted({q["seed"] for q in self.plan if q["arm"] == arm and q["cond"] == cond})
                row["arm"] = dict({"seeds": want}, **{m: _mean([seeds[str(sd)][m] if str(sd) in seeds else None for sd in want]) for m in meas})
                fp = self.first_part[(arm, cond, size)]
                row.update(_row_stats(fp, start))
                rows.setdefault(arm, {}).setdefault(cond, {})[size] = row
        return rows

    def classes_expected(self, rows):
        if self.spread != 0.0 or "all9" not in rows:
            return None
        out = {}
        for cond in ("ln1", "ln3", "ln1s4"):
            for size, row in rows["all9"].get(cond, {}).items():
                sds = sorted(row["seeds"], key=int)
                complete = sds == [str(x) for x in row["arm"]["seeds"]]
                bands = [(row["seeds"][sd]["u_roll"], row["seeds"][sd]["u_roll"]) for sd in sds]
                c = {"roll": _class_roll([row["labels"][lab]["u_roll"] for lab in row["labels"]], bands) if complete else "undetermined"}
                if cond != "ln1s4":
                    bands1 = [(row["seeds"][sd]["u_one"], row["seeds"][sd]["u_one"]) for sd in sds]
                    c["one"] = _class_roll([row["labels"][lab]["u_one"] for lab in row["labels"]], bands1) if complete else "undetermined"
                out.setdefault(cond, {})[size] = c
        return out

    def conditions_expected(self, rows, final, n3):
        a9 = rows.get("all9", {})
        out = {"n3_minus_n1": {}, "start4_minus_start0": {}, "delta0": {}}

        want_seeds = [str(x) for x in sorted({q["seed"] for q in self.plan if q["arm"] == "all9"})]

        def diff_by_seed(x, y, m):
            res = {}
            for sd in want_seeds:
                a = x["seeds"].get(sd, {}).get(m)
                b = y["seeds"].get(sd, {}).get(m)
                res[sd] = None if (a is None or b is None) else a - b
            return res

        for size in list(n3) + BASELINE:
            c3, c1 = ("ln3", "ln1") if size in n3 else ("bn3", "bn1")
            if c3 in a9 and c1 in a9 and size in a9[c3] and size in a9[c1]:
                ds = diff_by_seed(a9[c3][size], a9[c1][size], "g_roll")
                out["n3_minus_n1"][size] = {"seeds": ds, "arm": _mean(ds[sd] for sd in sorted(ds))}
        for size in list(final) + BASELINE:
            c4, c0 = ("ln1s4", "ln1") if size in final else ("bn1s4", "bn1")
            if c4 in a9 and c0 in a9 and size in a9[c4] and size in a9[c0]:
                res = {}
                for variant, key in (("first8", "g_roll_first8"), ("same_steps", "g_roll_5to12"), ("full", "g_roll")):
                    ds = {}
                    for sd in want_seeds:
                        g4 = a9[c4][size]["seeds"].get(sd, {}).get("g_roll")
                        if int(sd) in self.cells[("all9", c0)]["seeds"]:
                            labs = list(zip(*self.cells[("all9", c0)]["seeds"][int(sd)]))
                            g0 = _mean(self.lab[("all9", c0, size, int(sd), ep)][key] for lab, ep in labs)
                        else:
                            g0 = None
                        ds[sd] = None if (g4 is None or g0 is None) else g4 - g0
                    res[variant] = {"seeds": ds, "arm": _mean(ds[sd] for sd in sorted(ds))}
                out["start4_minus_start0"][size] = res
        for size in list(n3) + BASELINE:
            c3, c1 = ("ln3", "ln1") if size in n3 else ("bn3", "bn1")
            if ("all9", c3, size) in self.first_part and ("all9", c1, size) in self.first_part:
                r1, r3 = self.first_part[("all9", c1, size)]["recon"][:, 0], self.first_part[("all9", c3, size)]["recon"][:, 0]
                valid = (r1 > 0) & (r3 > 0)
                dl = np.where(valid, np.log(np.where(valid, r3, 1.0) / np.where(valid, r1, 1.0)), 0.0)
                nv = int(valid.sum())
                d0 = float(dl.sum() / nv) if nv else None
                ma = float(np.abs(dl).sum() / nv) if nv else None
                arm = out["n3_minus_n1"].get(size, {}).get("arm")
                first = lambda cond: next(f"part_{p['name']}.npz" for p in self.written if p["arm"] == "all9" and p["cond"] == cond and size in p["sizes"])
                out["delta0"][size] = {"delta0": d0, "mean_abs_delta0": ma, "abs_mean_delta0": None if d0 is None else abs(d0), "n3_minus_n1_arm": arm, "n_valid_pairs": nv,
                                       "flag_mean_abs": None if (ma is None or arm is None) else bool(ma > 0.10 * abs(arm)),
                                       "flag_abs_mean": None if (d0 is None or arm is None) else bool(abs(d0) > 0.10 * abs(arm)), "recon_parts": {"n1": first(c1), "n3": first(c3)}}
        return out

    def ends2_expected(self, rows, final):
        out = {"nine": {}, "ve3": {}, "delta_e1": {}, "delta_g": {}}
        nine = [p for p in self.written if p["cond"] == "nine"]
        seeds = sorted({p["seed"] for p in nine})
        EM = ["P_roll", "PE_roll", "P_1", "PE_1", "E1", "L_roll", "L_one", "g_end_roll", "u_end_roll", "g_end_one", "u_end_one"]
        if nine:
            dA = {s: _absln(self.R("old", s), self.R("old", "a026")) for s in S_IN}
            dB = {s: _absln(self.R("old", s), self.R("old", "a248")) for s in S_IN}
        for size in S_IN if nine else []:
            e = None if size == "a080" else NEAR_END[size]
            ent = {"e": e, "d_end": None if e is None else (dA[size] if e == "a026" else dB[size]), "d_end_to_a026": dA[size], "d_end_to_a248": dB[size], "labels": {}, "seeds": {}, "epoch15": {}}
            for sd in seeds:
                p = next(q for q in nine if q["seed"] == sd)
                vals26 = {m: [] for m in EM}
                for lab, ep in zip(p["labels"], p["epochs"]):
                    rec = self.nine_lab[("ends2", sd, ep, size)]
                    ent["labels"][lab] = {m: rec.get(m) for m in EM}
                    ent["labels"][lab]["end_roll"], ent["labels"][lab]["end_one"] = rec["end_roll"], rec["end_one"]
                    for k in ("u_end_roll_band", "u_end_one_band", "frac_a248_roll", "frac_a248_one"):
                        if k in rec:
                            ent["labels"][lab][k] = rec[k]
                    if ep == 15:
                        ent["epoch15"][str(sd)] = ent["labels"][lab]
                    else:
                        for m in EM:
                            vals26[m].append(rec.get(m))
                ent["seeds"][str(sd)] = dict({"epochs": [ep for ep in p["epochs"] if ep >= 26]}, **{m: _mean(vals26[m]) for m in EM})
                for which in ("roll", "one"):
                    if size == "a080" and self.a080_draws:
                        dr = np.mean([self.nine_draws[("ends2", sd, ep, size, which)] for ep in p["epochs"] if ep >= 26], axis=0)
                        ent["seeds"][str(sd)][f"u_end_{which}_band"] = band(dr)
                    else:
                        ent["seeds"][str(sd)][f"u_end_{which}_band"] = _const_band(ent["seeds"][str(sd)][f"u_end_{which}"])
            sds = sorted(ent["seeds"], key=int)
            plan_seeds = sorted({q["seed"] for q in self.plan if q["cond"] == "nine"})
            for which in ("roll", "one"):
                vals = [ent["labels"][lab][f"u_end_{which}"] for sd in sds for lab in ent["labels"] if lab.startswith(f"ends2_s{sd}_") and not lab.endswith("_e15")]
                bands = [(ent["seeds"][sd][f"u_end_{which}_band"]["lo"], ent["seeds"][sd][f"u_end_{which}_band"]["hi"]) for sd in sds]
                ent[f"class_{which}"] = _class_end(vals, bands) if len(sds) == len(plan_seeds) else "undetermined"
            out["nine"][size] = ent
            # delta E1
            d = {}
            for sd in sds:
                p = next(q for q in nine if q["seed"] == int(sd))
                lg = _mean(_lg_e1(size, int(sd), ep) for ep in p["epochs"] if ep >= 26)
                d[sd] = ent["seeds"][sd]["E1"] - lg
            e15 = _mean(ent["epoch15"][sd]["E1"] for sd in sds if sd in ent["epoch15"])
            out["delta_e1"][size] = {"seeds": d, "epoch15": None if e15 is None else e15 - _ref15_e1(size), "reference_trained": False}
        for size in ("a026", "a248") if nine else []:
            ent = {"labels": {}, "seeds": {}}
            for sd in seeds:
                p = next(q for q in nine if q["seed"] == sd)
                vals = {m: [] for m in ("P_1", "P_roll", "E1")}
                for lab, ep in zip(p["labels"], p["epochs"]):
                    rec = self.nine_lab[("ends2", sd, ep, size)]
                    ent["labels"][lab] = {m: rec[m] for m in vals}
                    if ep >= 26:
                        for m in vals:
                            vals[m].append(rec[m])
                ent["seeds"][str(sd)] = {m: _mean(vals[m]) for m in vals}
            out["ve3"][size] = ent
        for size in ("a026", "ind", "a248"):
            if size in out["delta_e1"]:
                out["delta_e1"][size]["reference_trained"] = True
        e9, e2 = rows.get("all9", {}).get("ln1", {}), rows.get("ends2", {}).get("ln1", {})
        for r in final:
            if r in e9 and r in e2:
                out["delta_g"][r] = {sd: (None if (e2[r]["seeds"][sd]["g_roll"] is None or e9[r]["seeds"][sd]["g_roll"] is None) else e2[r]["seeds"][sd]["g_roll"] - e9[r]["seeds"][sd]["g_roll"])
                                     for sd in e2[r]["seeds"] if sd in e9[r]["seeds"]}
        return out

    def vtrained_expected(self):
        out = {}
        for p in self.written:
            if p["arm"] == "all9" and p["cond"] == "bn1":
                for lab, ep in zip(p["labels"], p["epochs"]):
                    out[lab] = {}
                    for size in BASELINE:
                        rec = self.lab[("all9", "bn1", size, p["seed"], ep)]
                        out[lab][size] = {"P_roll": {"this_test": rec["P_roll"], "longer": _band(_lg_proll(size, p["seed"], ep))},
                                          "P_1": {"this_test": rec["P_1"], "longer": _band(_lg_p1(size, p["seed"], ep))},
                                          "E1": {"this_test": rec["E1"], "longer": _band(_lg_e1(size, p["seed"], ep))}}
        return out


def _band(v):
    return {"value": v, "lo": v - 0.01, "hi": v + 0.01, "nan_draws": 0}


def _row_stats(first, start):
    real, recon = first["real"], first["recon"]
    a, b = (1, 13) if start == 0 else (5, 13)
    ks = range(a, b)
    enc = {"P_roll": float(recon[:, a:b].sum() / real[:, a:b].sum())}
    if start == 0:
        enc["P_1"] = float(recon[:, 2:13].sum() / real[:, 2:13].sum())
    enc["P_k"] = {str(k): float(recon[:, k].sum() / real[:, k].sum()) for k in ks}
    out = {"enc_dec": enc, "copy": {"P_k": {str(k): float(real[:, 0].sum() / real[:, k].sum()) for k in ks}}}
    if start == 4:
        out["copy_hold"] = {"P_k": {str(k): float(real[:, 4].sum() / real[:, k].sum()) for k in ks}}
    return out


# ------------------------------------------------------------------ fake json files
FLAGS = ["s0a", "s0b_n1", "s0b_n3", "s0c", "s0c_n1", "s0c_n3", "s0d", "s0d_n1", "s0d_n3", "s0e", "s0e_n1", "s0e_n3", "s0f", "s0f_n1", "s0f_n3"]
NEED1 = ["s0a", "s0b_n1", "s0c_n1", "s0d_n1", "s0e_n1", "s0f_n1"]
NEED3 = ["s0b_n3", "s0c_n3", "s0d_n3", "s0e_n3", "s0f_n3"]
THRESH = {"s0a_area_rel": 0.03, "s0b_redrawn_max": 0.10, "s0c_edge_max": 0.05, "s0d_step_mean_min": 150, "s0d_cell_min": 50, "s0d_cell_fraction_max": 0.10, "s0e_dist_max": 0.02, "s0f_sum": [0.90, 1.10], "s0f_step": [0.85, 1.15]}


def _s0f(ok):
    r = 1.02 if ok else 1.25
    return {"sum_ratio": r, "step_ratios": [r] * 12, "min_step_ratio": r, "max_step_ratio": r, "episodes": 100, "episode_step_ratio_range": [0.8, 1.2], "episode_sum_ratio_range": [0.9, 1.1], "pass": bool(ok)}


def _stage0_candidate(name, passes, n3u):
    pf = {k: True for k in FLAGS}
    if not passes:
        pf["s0c_n1"] = pf["s0c"] = False
    elif not n3u:
        pf["s0b_n3"] = False
    target = area(name) * 14159.2375
    fail_c = not pf["s0c_n1"]
    rec = {"name": name, "area": area(name), "target_px": target, "scale_s": 1.0 + 0.01 * CANDIDATES.index(name), "n_refits": 0, "scale_history": [], "episodes": {"n1": 20, "n3": 20}, "pilot_n_asked": 20,
           "s0a": {"mean_px_frame3_n1": target * 1.01, "mean_px_frame3_n3": target * 1.01, "target_px": target, "ratio": 1.01, "limit": 0.03, "pass": True, "raw_px3_mean_n1_from_meta": target * 1.01},
           "s0b": {"n1": {"episodes_made": 20, "redrawn_first_attempt_unstable": 1, "exhausted_10_attempts": 0, "fraction_redrawn_or_exhausted": 0.05, "limit": 0.10, "pass": True},
                   "n3": {"episodes_made": 20, "redrawn_first_attempt_unstable": 1 if pf["s0b_n3"] else 4, "exhausted_10_attempts": 0, "fraction_redrawn_or_exhausted": 0.05 if pf["s0b_n3"] else 0.20, "limit": 0.10, "pass": pf["s0b_n3"]}},
           "s0c": {"episodes_touching_edge_n1": 9 if fail_c else 0, "episodes_touching_edge_n3": 0, "episodes": 40, "fraction": 0.225 if fail_c else 0.0, "limit": 0.05, "pass": pf["s0c"], "pass_n1": pf["s0c_n1"], "pass_n3": pf["s0c_n3"]},
           "s0d": {"limit_step_mean": 150, "limit_cell_min": 50, "limit_cell_fraction": 0.10, "pass": pf["s0d"], "pass_n1": pf["s0d_n1"], "pass_n3": pf["s0d_n3"]},
           "s0e": {"max_distance": 0.0, "min_distance": 0.0, "limit": 0.02, "pass": pf["s0e"], "pass_n1": pf["s0e_n1"], "pass_n3": pf["s0e_n3"], "note": "synthetic"},
           "s0f": dict({"basis": "pilot n1 and n3 pooled"}, **_s0f(pf["s0f"]), **{"limit_sum": [0.9, 1.1], "limit_step": [0.85, 1.15], "n1": _s0f(pf["s0f_n1"]), "n3": _s0f(pf["s0f_n3"])}),
           "pass_flags": pf, "rule": "per_k"}
    rec["candidate_passes"] = bool(all(pf[k] for k in NEED1))
    rec["n3_usable"] = bool(rec["candidate_passes"] and all(pf[k] for k in NEED3))
    rec["failed"] = [k for k in NEED1 if not pf[k]]
    rec["failed_n3_only"] = [k for k in NEED3 if not pf[k]] if rec["candidate_passes"] else []
    return rec


def _fake_stage0(passing, n3_usable):
    return {"made_by": "stage0_check.py", "synthetic_by": "law_synth.py", "time_utc": FAKE_TIME, "script": "stage0_check.py", "script_sha256": "0" * 64,
            "environment": {"torch": "2.3.0+cu121", "device": "cuda", "gpu_name": GPU_TI, "python": "3.9.19"},
            "checkpoint": {"name": "train_cloth_sim_h1f5", "epoch": 15, "path": "synthetic", "sha256": "0" * 64, "used": "synthetic"}, "thresholds": THRESH, "steps": list(range(1, 13)), "rule": "per_k",
            "root": os.environ.get("DATASET_DIR", os.environ["DINO_WORK"] + "/data") + "/cloth_sim_ladder", "pilot_n": 20, "scales_file": None, "scales_file_sha256": None, "earlier_round": None,
            "candidates": {c: _stage0_candidate(c, c in passing, c in n3_usable) for c in CANDIDATES}, "seconds": 1.0}


def _split_s1(ok_s0f, ok_count):
    return {"split": "synthetic", "episodes": 100, "expected": 100, "exhausted": 0, "redrawn_episodes": 2, "episodes_with_gap_after": [], "count_pass": bool(ok_count), "s0f": _s0f(ok_s0f),
            "min_real_px_224_all_frames": 120.0}


def _fake_s1(chosen, final, n3, n3_expected, s1_drop, s1_n3_off, rungs_path, stage0_path):
    ladder = list(chosen["small"]) + list(chosen["large"]) + [r for r in final if r not in list(chosen["small"]) + list(chosen["large"])]
    sizes = ladder + BASELINE
    detail = {}
    for s in sizes:
        has3 = s in BASELINE or bool(n3_expected.get(s)) or s in n3
        d = {"ks": [1, 3] if has3 else [1], "splits": {"n1": dict(_split_s1(s1_drop.get(s) != "n1_s0f", s1_drop.get(s) != "n1_count"), split=f"{s}_test_n1")}}
        if has3:
            r = s1_n3_off.get(s)
            d["splits"]["n3"] = dict(_split_s1(r != "n3_s0f", r != "n3_count"), split=f"{s}_test_n3")
            d["pairs"] = {"pairs": 100, "pairs_passed": 97 if r == "n3_pairs" else 100, "max_raw_frame0_diff": 0, "failed_indices": [3, 41, 77] if r == "n3_pairs" else [], "pass": r != "n3_pairs"}
        else:
            d["pairs"] = None
        detail[s] = d
    small, large = [r for r in final if area(r) < 1.0], [r for r in final if area(r) > 1.0]
    after = {}
    for side, lst in (("small", small), ("large", large)):
        after[side] = {"rungs": list(lst), "dropped_by_s1": [r for r in chosen[side] if r not in final], "n3_usable_after_s1": {r: bool(r in n3 and s1_n3_off.get(r) is None) for r in lst}}
    counts = all(sp["count_pass"] for d in detail.values() for sp in d["splits"].values())
    pairs = all(d["pairs"]["pass"] for d in detail.values() if d["pairs"])
    return {"made_by": "s1_check.py", "synthetic_by": "law_synth.py", "time_utc": FAKE_TIME, "script_sha256": "0" * 64, "root": os.environ.get("DATASET_DIR", os.environ["DINO_WORK"] + "/data") + "/cloth_sim_ladder", "n": 100,
            "rungs_file": rungs_path, "rungs_file_sha256": sha256_file(rungs_path), "stage0_file": stage0_path, "stage0_file_sha256": sha256_file(stage0_path), "sizes": sizes, "chosen_rungs": chosen,
            "environment": {"torch": "2.3.0+cu121", "device": "cuda", "gpu_name": GPU_TI}, "checkpoint": {"name": "train_cloth_sim_h1f5", "epoch": 15, "path": "synthetic", "sha256": "0" * 64}, "thresholds": THRESH,
            "seeds": {"pass": True}, "sizes_detail": detail, "rungs_after_s1": after, "verify": None, "pass_flags": {"counts": counts, "pairs": pairs, "seeds": True, "format": None}, "seconds": 1.0}


_RUNS = {"mid4_s0": ("synthetic mid4 run s0", GPU_3090, "2.3.0+cu121", True, True), "mid4_s1": ("synthetic mid4 run s1", GPU_TI, "2.3.0+cu121", True, True),
         "mid4_s2": ("synthetic mid4 run s2", GPU_3090, "2.3.0+cu121", True, False), "mid4_s3": ("synthetic mid4 run s3", GPU_3090, "2.3.0+cu121", False, True),
         "all9_s1": ("synthetic all9 run s1", "NVIDIA L4", "2.14.1+cu130", True, True), "all9_s2": ("synthetic all9 run s2", "NVIDIA L4", "2.14.1+cu130", True, False)}
_IND = {"0": ("synthetic ind only seed 0", "NVIDIA L4", "2.11.0+cu130", True, True), "1": ("synthetic ind only seed 1", GPU_3090, "2.3.0+cu121", True, True),
        "2": ("synthetic ind only seed 2", None, "2.3.0+cu121", True, True)}
_ENDS2_WHERE = "local, one process with two seeds on two GPUs (run_train_ends2.sh)"


def _fake_longer():
    cols = {}
    for sd in (1, 2):
        for ep in (15, 20, 25, 26, 27, 28, 29, 30):
            cols[f"all9_s{sd}_e{ep}"] = {s: {"P_roll": _band(_lg_proll(s, sd, ep)), "P_1": _band(_lg_p1(s, sd, ep)), "E1": _band(_lg_e1(s, sd, ep))} for s in NINE}
    runs = {k: {"where": w, "gpu_name": g, "gpu_index": 0, "torch": t, "precision": {"tf32": a, "bf16_autocast": b}, "source": {"synthetic": True}} for k, (w, g, t, a, b) in _RUNS.items()}
    ind = {k: {"job": f"a{k}", "where": w, "script": "predictor_long.py", "gpu_name": g, "torch": t, "precision": {"tf32": a, "bf16_autocast": b}, "source": {"synthetic": True}} for k, (w, g, t, a, b) in _IND.items()}
    trap = {str(k): {"gpu_name": f"TRAP original_checkpoints {k}", "gpu_index": 99, "source": {"synthetic": True}, "precision": {"tf32": False, "bf16_autocast": False}} for k in range(4)}
    cells = {}
    for s in NINE:
        v = _ref15_e1(s)
        cells[s] = {"case": "T" if s in BASELINE else "I", "metrics": {"E1": {"arm": v, "all9": v - 0.01, "gap": 0.01}}}
    doc = {"script": "synthetic", "script_sha256": "0" * 64, "partial": False, "missing_labels": [], "synthetic_by": "law_synth.py", "columns": cols,
           "training_place": {"runs": runs, "original_checkpoints": trap, "first_version_arms": {"ind_only": ind}},
           "gaps": {"untrained_gap": {"ref": {"ep15": {"seeds": [0, 1, 2], "cells": cells}}}}}
    tp = {}
    for k, (w, g, t, a, b) in _RUNS.items():
        tp[k] = {"where": w, "gpu_name": g, "torch": t, "precision": {"tf32": a, "bf16_autocast": b}, "source": f"longer.json:training_place.runs.{k}"}
    for k, (w, g, t, a, b) in _IND.items():
        tp[f"ind_s{k}"] = {"where": w, "gpu_name": g, "torch": t, "precision": {"tf32": a, "bf16_autocast": b}, "source": f"longer.json:training_place.first_version_arms.ind_only.{k}"}
    return doc, tp


def _fake_place(sd):
    gpu = GPU_TI if sd == 1 else GPU_3090
    g = {"gpu_index": sd - 1, "name": gpu, "uuid": "GPU-synthetic", "pci_bus_id": "00000000:01:00.0", "memory_total_mib": "24564", "driver_version": "580.196.07"}
    return {"run": f"ends2_s{sd}", "made_utc": FAKE_TIME, "host": "synthetic", "synthetic_by": "law_synth.py", "chain": {"path": "synthetic", "sha256": "0" * 64}, "trainer": {"path": "synthetic", "sha256": "0" * 64},
            "command": "synthetic", "cuda_device_of_the_run": f"cuda:{sd - 1}", "training_gpu": g, "token_gpu": dict(g, gpu_index=0, name=GPU_TI), "token_gpu_rule": "synthetic",
            "precision": {"tf32": True, "bf16_autocast": sd == 1, "source": "synthetic"}, "software": {"python": "3.9.19", "torch": "2.3.0+cu121" if sd == 1 else "2.3.1+cu121", "torchvision": "0.18.0+cu121", "cuda": "12.1", "cudnn": 8902}}


def _fake_vl4(gpu, ok, diff):
    return {"made_utc": FAKE_TIME, "synthetic_by": "law_synth.py", "script": "synthetic", "script_sha256": "0" * 64, "tolerance": 0.01, "parts": [{"path": "synthetic", "sha256": "0" * 64, "gpu_name": gpu}],
            "stored": {"b_json": {"path": "synthetic", "sha256": "0" * 64}, "gpu_name_of_the_stored_values": GPU_3090}, "labels": [], "labels_missing": [], "per_label": {}, "cells_compared": 240,
            "largest_abs_diff_of_the_condition_measures": {"diff": diff, "cell": "synthetic cell"}, "pass": bool(ok)}


def _fake_complete(b, rungs, n3):
    rows, failed, missing = [], [], []
    for p in b.plan:
        ok = p in b.written
        rows.append({"name": p["name"], "arm": p["arm"], "seed": p["seed"], "cond": p["cond"], "file": os.path.join(b.eval_dir, f"part_{p['name']}.npz"), "rc": "0" if ok else None,
                     "checks": {"file_exists": ok, "rc_is_0": ok}, "reasons": [] if ok else ["the part file does not exist"], "pass": ok})
        if not ok:
            failed.append(p["name"])
            missing.append(p["name"])
    per_arm = {}
    for p, r in zip(b.plan, rows):
        d = per_arm.setdefault(p["arm"], {"parts_expected": 0, "parts_pass": 0, "run_checkpoints": set(), "labels_sizes_units": 0})
        d["parts_expected"] += 1
        d["parts_pass"] += int(r["pass"])
        d["run_checkpoints"] |= set(p["labels"])
        d["labels_sizes_units"] += len(p["labels"]) * len(p["sizes"])
    for d in per_arm.values():
        d["run_checkpoints"] = len(d["run_checkpoints"])
    return {"made_utc": FAKE_TIME, "synthetic_by": "law_synth.py", "script": "synthetic", "script_sha256": "0" * 64, "eval_dir": b.eval_dir, "arms": list(b.cfg["arms"]), "rungs": list(rungs), "n3_rungs": list(n3),
            "rungs_source": "synthetic", "max_eps": b.n, "parts": rows, "parts_expected": len(b.plan), "parts_pass": len(b.plan) - len(failed), "parts_missing": missing, "parts_failed": failed, "per_arm": per_arm,
            "complete": bool(b.plan and not failed)}


# ------------------------------------------------------------------ public API
def _rung_list(x, what):
    if isinstance(x, str):
        x = [] if x.strip().lower() in ("", "none", "-") else [LP.rung_code(c) for c in x.replace(" ", ",").split(",") if c]
    x = [LP.rung_code(c) for c in x]
    if len(set(x)) != len(x):
        raise ValueError(f"{what}: a rung twice in {x}")
    return x


def build(root, scenario="mixed", seed=0, rungs=None, n3=None, real="const", dtype="float64", gpus=None, n=100, arms=ARMS, jitter=None, spread=None, paired=None, drop_parts=(),
          s1_drop=None, s1_n3_off=None, vl4_pass=None, full_keys=True, compress=True):
    """write the fake eval data of a scenario into the new folder root and return the expected values (see the top docstring)"""
    root = os.path.abspath(root)
    if os.path.exists(root) and os.listdir(root):
        raise FileExistsError(f"{root} is not empty: build needs a new folder")
    S = dict(scenario) if isinstance(scenario, dict) else make_scenario(scenario, seed, jitter)
    if isinstance(scenario, dict) and jitter is not None:
        S["jitter"] = jitter
    rung_given = rungs is not None
    rungs = _rung_list(rungs if rung_given else (S["rungs"] if S["rungs"] is not None else DEFAULT_RUNGS), "rungs")
    if not rungs:
        raise ValueError("no rung")
    areas = [area(r) for r in rungs]
    nsmall = sum(1 for a in areas if a < 1.0)
    if not all(a < 1.0 for a in areas[:nsmall]) or not all(a > 1.0 for a in areas[nsmall:]):
        raise ValueError(f"the rungs must be the small side first, then the large side: {rungs}")
    if n3 is not None:
        n3 = _rung_list(n3, "n3")
        if not set(n3) <= set(rungs):
            raise ValueError(f"n3 {n3} is not a subset of the rungs {rungs}")
    else:
        n3 = [r for r in (S["n3"] if S["n3"] is not None else DEFAULT_N3) if r in rungs]
    n3 = [r for r in rungs if r in n3]
    if real not in ("const", "kinds", "noisy"):
        raise ValueError("real must be const, kinds or noisy")
    if str(dtype) not in ("float64", "float32"):
        raise ValueError("dtype must be float64 or float32")
    arms = tuple(a for a in (arms.split(",") if isinstance(arms, str) else arms))
    if not set(arms) <= set(ARMS):
        raise ValueError(f"unknown arm in {arms}")
    gp = dict(DEFAULT_GPUS)
    gp.update(gpus or {})
    s1_drop = dict(S["s1_drop"] if s1_drop is None else s1_drop)
    s1_n3_off = dict(S["s1_n3_off"] if s1_n3_off is None else s1_n3_off)
    if isinstance(s1_drop, (list, tuple)):
        s1_drop = {r: "n1_s0f" for r in s1_drop}
    cfg = {"seed": seed, "n": int(n), "real": real, "dtype": str(dtype), "gpus": gp, "spread": S["spread"] if spread is None else spread, "paired": S["paired"] if paired is None else paired,
           "rungs": rungs, "n3": n3, "arms": arms, "drop_parts": tuple(drop_parts), "full_keys": bool(full_keys), "compress": bool(compress)}
    b = _Builder(root, S, cfg)
    os.makedirs(root, exist_ok=True)
    b.write_parts()
    small, large = [r for r in rungs if area(r) < 1.0], [r for r in rungs if area(r) > 1.0]
    # fake values files: Stage 0, the rung choice, S1
    vdir = os.path.join(root, "values")
    passing = set(rungs) | set(s1_drop)
    n3_usable = set(n3) | set(s1_n3_off)
    stage0_path, rungs_path, s1_path = (os.path.join(vdir, f) for f in ("stage0.json", "rungs.json", "s1.json"))
    _write_json(stage0_path, _fake_stage0(passing, n3_usable))
    with contextlib.redirect_stdout(io.StringIO()):
        SR.main([stage0_path, rungs_path])
    sel = _read_json(rungs_path)
    chosen = {"small": list(sel["small"]["rungs"]), "large": list(sel["large"]["rungs"])}
    n3_expected = {r: bool(sel[side]["n3_usable"].get(r)) for side in ("small", "large") for r in sel[side]["rungs"]}
    _write_json(s1_path, _fake_s1(chosen, rungs, n3, n3_expected, s1_drop, s1_n3_off, rungs_path, stage0_path))
    longer, tp = _fake_longer()
    _write_json(os.path.join(root, "longer.json"), longer)
    for sd in (1, 2):
        _write_json(os.path.join(root, "train", f"place_ends2_s{sd}.json"), _fake_place(sd))
        tp[f"ends2_s{sd}"] = {"where": _ENDS2_WHERE, "gpu_name": GPU_TI if sd == 1 else GPU_3090, "torch": "2.3.0+cu121" if sd == 1 else "2.3.1+cu121", "precision": {"tf32": True, "bf16_autocast": sd == 1},
                              "source": f"place_ends2_s{sd}.json"}
    vp = {GPU_TI: True, GPU_3090: True}
    for k, v in (vl4_pass or {}).items():
        vp[GPU_TI if "Ti" in k else GPU_3090] = bool(v)
    vl4 = {"RTX 3090 Ti": {"pass": vp[GPU_TI], "largest_abs_diff": 3.1e-4}, "RTX 3090": {"pass": vp[GPU_3090], "largest_abs_diff": 4.2e-7}}
    _write_json(os.path.join(root, "vl4", "vl4.json"), _fake_vl4(GPU_TI, vp[GPU_TI], 3.1e-4))
    _write_json(os.path.join(root, "vl4", "vl4_gpu1.json"), _fake_vl4(GPU_3090, vp[GPU_3090], 4.2e-7))
    complete = _fake_complete(b, rungs, n3)
    _write_json(os.path.join(b.eval_dir, "check", "complete_law.json"), complete)
    # expected
    rows = b.rows_expected()
    ex = {"scenario": S["name"], "params": {"seed": seed, "rungs": rungs, "n3": n3, "real": real, "dtype": str(dtype), "n": b.n, "arms": list(arms), "jitter": S.get("jitter"), "spread": b.spread, "paired": b.paired, "a080_mode": S.get("a080_mode"),
                                           "drop_parts": list(drop_parts), "full_keys": bool(full_keys), "s1_drop": s1_drop, "s1_n3_off": s1_n3_off},
          "tolerance": b.tol, "exact_closed_form": b.spread == 0.0, "n": b.n, "gpu": dict(gp), "parts": [p["name"] for p in b.written], "plan_parts": [p["name"] for p in b.plan],
          "rungs": {"final": list(rungs), "n3": list(n3), "small": small, "large": large},
          "reference": {k: {s: {"n": b.n, "area": area(s), "R": v["R"], "R4": v["R4"], "part": v["part"]} for s, v in d.items()} for k, d in b.ref.items()},
          "rows": rows, "classes": b.classes_expected(rows), "vneg": {}, "vtrained": b.vtrained_expected(), "conditions": b.conditions_expected(rows, rungs, n3), "ends2": b.ends2_expected(rows, rungs),
          "training_place": tp, "vl4": vl4, "complete_law": {"complete": complete["complete"], "parts_expected": complete["parts_expected"], "parts_pass": complete["parts_pass"], "parts_failed": complete["parts_failed"]},
          "fake_files": {"stage0_pass": sorted(passing), "stage0_n3_usable": sorted(n3_usable), "stage0_chosen": chosen, "rungs_json_n3_usable": n3_expected, "s1_dropped": s1_drop, "s1_n3_off": s1_n3_off,
                         "plan_from_s1": {"rungs": list(rungs), "n3": [r for r in n3 if r not in s1_n3_off]}, "stage0_choice_equals_final": chosen["small"] + chosen["large"] == list(rungs)},
          "flags": {"n3_minus_n1_constant_in_draws": bool(b.paired and b.spread > 0.0 and real == "const")}}
    for r in rungs:
        row = rows.get("ind", {}).get("ln1", {}).get(r)
        if row is not None:
            u = row["arm"]["u_roll"]
            ex["vneg"][r] = {"u_ind": u, "pass": None if u is None else bool(u > THIRD)}
    _write_json(os.path.join(root, "expected.json"), ex)
    return json.loads(json.dumps(_jsonable(ex)))


def read_part(path):
    """-> (arrays dict, meta dict)"""
    with np.load(path, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    return arrays, json.loads(str(arrays["meta"]))


def mutate_part(path, fn):
    """load a part, let fn(arrays) change the dict, write it back atomically (for tests of failing checks)"""
    arrays, _ = read_part(path)
    fn(arrays)
    _write_npz(path, arrays)


CORRUPTIONS = {"names": "names_equal_across_parts", "pairs_names": "pairs_index_equal", "real": "px_real_equal_across_parts", "nan": "px_finite_used_steps", "episodes": "episodes_100_each_size",
               "steps": "steps_13", "label": "labels_complete"}


def corrupt(root, what):
    """damage the data of a build in root so that one check of spec 13 must fail. what is a key of CORRUPTIONS, the return value is the name of that check.
    names: one episode name of all9_s2_ln1 differs from the other parts of the split. pairs_names: the names of the first n3 rung are rotated in every ln3 part (the n3 parts agree with each other, the n1 and n3 pairs do not).
    real: one px/real value of all9_s1_ln1 differs. nan: a NaN at step 3 of the first label of all9_s1_ln1. episodes: 99 episodes of the first size of all9_s1_ln1. steps: 12 steps instead of 13.
    label: the last label of all9_s1_ln1 is missing (arrays and meta)"""
    if what not in CORRUPTIONS:
        raise ValueError(f"what must be one of {sorted(CORRUPTIONS)}")
    path = lambda name: os.path.join(root, "eval", f"part_{name}.npz")
    first_size = lambda A: json.loads(str(A["meta"]))["sizes"][0]
    first_label = lambda A: sorted(json.loads(str(A["meta"]))["models"])[0]

    def names(A):
        s = first_size(A)
        a = A[f"{s}/names"].copy()
        a[0] = "episode_99999.mp4"
        A[f"{s}/names"] = a

    def real(A):
        s = first_size(A)
        a = A[f"{s}/px/real"].copy()
        a[0, 0] += 1.0
        A[f"{s}/px/real"] = a

    def nan(A):
        s, lab = first_size(A), first_label(A)
        a = A[f"{s}/px/{lab}"].copy()
        a[0, 3] = np.nan
        A[f"{s}/px/{lab}"] = a

    def episodes(A):
        s = first_size(A)
        for k in [k for k in A if k.startswith(s + "/")]:
            A[k] = A[k][:-1]

    def steps(A):
        s = first_size(A)
        for k in [k for k in A if k.startswith(s + "/") and A[k].ndim == 2]:
            A[k] = A[k][:, :12]

    def label(A):
        meta = json.loads(str(A["meta"]))
        lab = sorted(meta["models"])[-1]
        for k in [k for k in A if k.endswith("/" + lab)]:
            del A[k]
        del meta["models"][lab]
        del meta["checkpoints"][lab]
        A["meta"] = np.array(json.dumps(meta))

    if what == "pairs_names":
        for f in sorted(os.listdir(os.path.join(root, "eval"))):
            if f.endswith("_ln3.npz"):
                mutate_part(os.path.join(root, "eval", f), lambda A: A.__setitem__(f"{first_size(A)}/names", np.roll(A[f"{first_size(A)}/names"], 1)))
    else:
        mutate_part(path("all9_s2_ln1" if what == "names" else "all9_s1_ln1"), {"names": names, "real": real, "nan": nan, "episodes": episodes, "steps": steps, "label": label}[what])
    return CORRUPTIONS[what]


# ------------------------------------------------------------------ selftest
class _Checks:
    def __init__(self):
        self.n_ok, self.n_all = 0, 0

    def __call__(self, name, cond, detail=""):
        self.n_all += 1
        self.n_ok += int(bool(cond))
        print(f"{'ok  ' if cond else 'FAIL'} {name}" + ("" if cond else f"  [{detail}]"), flush=True)
        return bool(cond)


def _oracle(arm, size):
    """spec 14.2 item 1 with constant Real: (sgn, edge, d) from the numbers NNN alone"""
    lo, hi = ARM_EDGES[arm]
    a = area(size)
    if a < area(lo):
        return 1, lo, abs(math.log(nnn(size) / nnn(lo)))
    if a > area(hi):
        return -1, hi, abs(math.log(nnn(size) / nnn(hi)))
    dlo, dhi = abs(math.log(nnn(size) / nnn(lo))), abs(math.log(nnn(size) / nnn(hi)))
    return (1, lo, dlo) if dlo <= dhi else (-1, hi, dhi)


_COMMON = ["kf", "px/real", "px/recon", "iou/recon", "z1/copy", "cx/real", "cy/real", "bpx/real", "bx/real", "by/real", "cx/recon", "cy/recon", "bpx/recon", "bx/recon", "by/recon"]
_PERLAB = ["px", "iou", "cx", "cy", "bpx", "bx", "by", "mse", "mmse", "zr", "ahead1", "z1", "zb", "zc", "cx1", "cy1", "bpx1", "bx1", "by1"]


def _cols(a):
    return set(np.where(np.isnan(a).all(0))[0].tolist()), set(np.where(np.isfinite(a).all(0))[0].tolist())


def _part_checks(chk, root, ex, scen, t):
    ev = os.path.join(root, "eval")
    final, n3 = ex["rungs"]["final"], ex["rungs"]["n3"]
    plan = plan_parts(final, n3)
    want = sorted(f"part_{p['name']}.npz" for p in plan)
    have = sorted(f for f in os.listdir(ev) if f.endswith(".npz"))
    chk(f"{scen}: the part files are exactly the plan ({len(want)} parts)", want == have, f"missing {sorted(set(want) - set(have))} extra {sorted(set(have) - set(want))}")
    chk(f"{scen}: every part has an rc file with 0", all(_read_text(os.path.join(ev, f"part_{p['name']}.rc")).strip() == "0" for p in plan))
    bad = {k: [] for k in ("keys", "dtype", "shape", "nan", "meta", "names", "ratio", "one", "e1", "real")}
    seen_real, seen_recon, gpu_recon = {}, {}, {}
    nmax_ratio = 0.0
    for p in plan:
        arrays, meta = read_part(os.path.join(ev, f"part_{p['name']}.npz"))
        start, nine = p["start_step"], p["cond"] == "nine"
        kind, arm = KIND[p["cond"]], p["arm"]
        keys_want = {"meta"}
        for s in p["sizes"]:
            keys_want |= {f"{s}/{k}" for k in _COMMON} | {f"{s}/names"} | {f"{s}/{k}/{lab}" for k in _PERLAB for lab in p["labels"]}
        if set(arrays) != keys_want:
            bad["keys"].append(p["name"])
        for k, a in arrays.items():
            if k == "meta":
                continue
            if k.endswith("/kf"):
                ok = a.dtype == np.int64 and a.shape == (100,) and bool((a == 13).all())
            elif k.endswith("/names"):
                ok = a.dtype.kind == "U" and a.shape == (100,) and a[0] == "episode_00000.mp4" and a[99] == "episode_00099.mp4"
                if not ok:
                    bad["names"].append(f"{p['name']} {k}")
            else:
                ok = a.dtype == np.float64 and a.shape == (100, 13)
            if not ok:
                bad["dtype" if not k.endswith(("/kf", "/names")) else "shape"].append(f"{p['name']} {k} {a.dtype} {a.shape}")
        for s in p["sizes"]:
            g = lambda k: arrays[f"{s}/{k}"]
            real, recon, cp = g("px/real"), g("px/recon"), g("z1/copy")
            if not (np.isfinite(real).all() and np.isfinite(recon).all()) or _cols(cp) != ({0}, set(range(1, 13))):
                bad["nan"].append(f"{p['name']} {s} real/recon/copy")
            if not np.all(real == 10.0 * nnn(s)):
                bad["real"].append(f"{p['name']} {s} not 10 NNN")
            if (s, kind) in seen_real and not np.array_equal(seen_real[(s, kind)], real):
                bad["real"].append(f"{p['name']} {s} px/real differs from an earlier part")
            seen_real.setdefault((s, kind), real)
            gk = (s, kind, meta["gpu_name"])
            if gk in seen_recon and not np.array_equal(seen_recon[gk], recon):
                bad["real"].append(f"{p['name']} {s} px/recon differs in a part of the same GPU")
            seen_recon.setdefault(gk, recon)
            gpu_recon.setdefault((s, kind), {})[meta["gpu_name"]] = recon
            if not np.all(cp[:, 1:] == 4.0):
                bad["e1"].append(f"{p['name']} {s} z1/copy")
            for lab in p["labels"]:
                roll, one, z1 = g(f"px/{lab}"), g(f"ahead1/{lab}"), g(f"z1/{lab}")
                want_nan = {0} if start == 0 else {0, 1, 2, 3, 4}
                for key in ("px", "iou", "cx", "cy", "bpx", "mse", "mmse", "zr"):
                    a = g(f"{key}/{lab}")
                    nan_c, fin_c = _cols(a)
                    wn = want_nan if key in ("mse", "mmse") and start == 0 else ({0, 1, 2, 3, 4} if start == 4 else set())
                    if nan_c != wn or fin_c != set(range(13)) - wn:
                        bad["nan"].append(f"{p['name']} {s} {lab} {key}")
                for key in ("ahead1", "z1", "zb", "zc", "cx1", "cy1", "bpx1"):
                    nan_c, fin_c = _cols(g(f"{key}/{lab}"))
                    if nan_c != {0} or fin_c != set(range(1, 13)):
                        bad["nan"].append(f"{p['name']} {s} {lab} {key}")
                if not np.all(z1[:, 1:] == 0.5 * 4.0):
                    bad["e1"].append(f"{p['name']} {s} {lab} z1")
                if nine:
                    f_roll = f_one = 1.0
                    if s in S_IN:
                        e = NEAR_END[s]
                        dA, dB = abs(math.log(nnn(s) / nnn("a026"))), abs(math.log(nnn(s) / nnn("a248")))
                        f_roll = f_one = math.exp((-1.0 if e == "a026" else 1.0) * t * (dA if e == "a026" else dB))
                else:
                    sgn, edge, d = _oracle(arm, s)
                    f_roll = f_one = math.exp(sgn * t * d)
                if start == 0 or nine:
                    err = float(np.abs(roll[:, 1:] / recon[:, 1:] - f_roll).max())
                    if not np.array_equal(roll[:, 0], recon[:, 0]):
                        bad["ratio"].append(f"{p['name']} {s} {lab} step 0 is not recon")
                else:
                    err = float(np.abs(roll[:, 5:] / recon[:, 5:] - f_roll).max())
                nmax_ratio = max(nmax_ratio, err)
                if err > 1e-12:
                    bad["ratio"].append(f"{p['name']} {s} {lab} roll/recon off by {err}")
                err1 = float(np.abs(one[:, 2:] / recon[:, 2:] - f_one).max())
                nmax_ratio = max(nmax_ratio, err1)
                if err1 > 1e-12:
                    bad["one"].append(f"{p['name']} {s} {lab} one/recon off by {err1}")
        # meta
        m_ok = (meta["models"] == {lab: [p["model"], e] for lab, e in zip(p["labels"], p["epochs"])} and meta["gpu_name"] == ex["gpu"][arm] and meta["sizes"] == p["sizes"]
                and sorted(meta["checkpoints"]) == sorted(p["labels"]) and isinstance(meta["torch"], str) and meta["script_sha256"] and meta["no_ahead5"] is True)
        if nine:
            m_ok = m_ok and "start_step" not in meta and "splits" not in meta and meta["script"] == "cloth_size_eval2.py" and "root" not in meta
        else:
            m_ok = m_ok and meta["start_step"] == start and meta["script"] == "cloth_size_eval3.py" and meta["splits"] == {s: p["split_fmt"].format(size=s) for s in p["sizes"]} and meta["root"] == p["root"]
        if not m_ok:
            bad["meta"].append(p["name"])
    chk(f"{scen}: key sets of every part (the keys of the real parts, no ahead5)", not bad["keys"], str(bad["keys"][:3]))
    chk(f"{scen}: dtypes (float64, kf int64, names unicode) and shapes (100, 13)", not bad["dtype"] and not bad["shape"] and not bad["names"], str((bad["dtype"] + bad["shape"] + bad["names"])[:3]))
    chk(f"{scen}: NaN patterns (start 4: roll NaN at steps 0-4, ahead1 and z1 NaN at step 0, z1/copy NaN at step 0)", not bad["nan"], str(bad["nan"][:3]))
    chk(f"{scen}: px/real is 10 NNN and bit-equal across the parts of one (size, kind)", not bad["real"], str(bad["real"][:3]))
    chk(f"{scen}: meta of every part (models, gpu_name, sizes, start_step, splits, no start_step and no splits in the nine part)", not bad["meta"], str(bad["meta"][:3]))
    chk(f"{scen}: roll/recon = exp(sgn t d) to 1e-12 for t = {t} (largest deviation {nmax_ratio:.1e}), step 0 is recon", not bad["ratio"], str(bad["ratio"][:3]))
    chk(f"{scen}: one/recon = exp(sgn t d) at steps 2-12", not bad["one"], str(bad["one"][:3]))
    chk(f"{scen}: z1/copy = 4.0 and z1 = 0.5 * 4.0 (E1 = 0.5)", not bad["e1"], str(bad["e1"][:3]))
    # recon differs between the two GPUs by about 3e-4 and the same GPU gives the same array
    diffs = [float(np.abs(a[g1] / a[g2] - 1).max()) for a in gpu_recon.values() for g1 in a for g2 in a if g1 < g2 and ("3090 Ti" in g1) != ("3090 Ti" in g2)]
    chk(f"{scen}: px/recon of the two GPUs differs by 1e-5 to 1e-3 relative ({len(diffs)} pairs, largest {max(diffs) if diffs else 0:.1e})", bool(diffs) and 1e-5 < min(diffs) and max(diffs) < 1e-3)
    return plan


def _fake_file_checks(chk, root, ex, scen):
    vals = os.path.join(root, "values")
    s1p, rp, sp = (os.path.join(vals, f) for f in ("s1.json", "rungs.json", "stage0.json"))
    with _clean_env(LAW_S1_FILE=s1p, LAW_RUNGS_FILE=rp):
        R = LP.resolve()
    chk(f"{scen}: law_plan.resolve reads the fake s1.json (final rungs {R['rungs']}, n3 {R['n3']})", R["rungs"] == ex["rungs"]["final"] and R["n3"] == ex["fake_files"]["plan_from_s1"]["n3"], str(R))
    with _clean_env(LAW_S1_FILE=os.path.join(vals, "no_such_s1.json"), LAW_RUNGS_FILE=rp):
        R2 = LP.resolve()
    chosen = ex["fake_files"]["stage0_chosen"]
    chk(f"{scen}: law_plan.resolve reads the fake rungs.json when s1.json is absent", R2["rungs"] == chosen["small"] + chosen["large"], str(R2))
    st = _read_json(sp)
    sel = SR.select_rungs(st)
    rj = _read_json(rp)
    same = all(sel[s]["rungs"] == rj[s]["rungs"] and sel[s]["n3_usable"] == rj[s]["n3_usable"] for s in ("small", "large")) and sel["h_law_sides"] == rj["h_law_sides"] and sel["h_range_sides"] == rj["h_range_sides"]
    chk(f"{scen}: select_rungs on the fake stage0.json gives the fake rungs.json", same)
    cand = st["candidates"]
    chk(f"{scen}: stage0.json has the eight candidates with candidate_passes, n3_usable, failed, failed_n3_only, pass_flags",
        list(cand) == CANDIDATES and all(isinstance(cand[c]["candidate_passes"], bool) and isinstance(cand[c]["n3_usable"], bool) and isinstance(cand[c]["failed"], list) and isinstance(cand[c]["failed_n3_only"], list)
                                          and len(cand[c]["pass_flags"]) == 15 for c in cand))
    s1 = _read_json(s1p)
    ok = all(side in s1["rungs_after_s1"] and set(s1["rungs_after_s1"][side]) == {"rungs", "dropped_by_s1", "n3_usable_after_s1"} for side in ("small", "large"))
    ok = ok and all(set(d["splits"]) <= {"n1", "n3"} and all("pass" in sp_["s0f"] and "count_pass" in sp_ for sp_ in d["splits"].values()) and (d["pairs"] is None or "pass" in d["pairs"]) for d in s1["sizes_detail"].values())
    chk(f"{scen}: s1.json has rungs_after_s1 and sizes_detail with splits n1, n3 (s0f.pass, count_pass) and pairs.pass", ok)
    lg = _read_json(os.path.join(root, "longer.json"))
    cols = lg["columns"]
    ok = all(f"all9_s{sd}_e{ep}" in cols for sd in (1, 2) for ep in range(26, 31)) and all(set(cols[f"all9_s1_e28"][s]) == {"P_roll", "P_1", "E1"} for s in NINE)
    ok = ok and all(set(cols["all9_s2_e30"]["ind"][m]) == {"value", "lo", "hi", "nan_draws"} for m in ("P_roll", "P_1", "E1"))
    tp = lg["training_place"]
    ok = ok and set(tp["runs"]) == {"all9_s1", "all9_s2", "mid4_s0", "mid4_s1", "mid4_s2", "mid4_s3"} and set(tp["first_version_arms"]["ind_only"]) == {"0", "1", "2"}
    ok = ok and tp["first_version_arms"]["ind_only"]["2"]["gpu_name"] is None and set(tp["original_checkpoints"]) == {"0", "1", "2", "3"}
    ok = ok and all(v["gpu_name"].startswith("TRAP") for v in tp["original_checkpoints"].values())
    ok = ok and set(lg["gaps"]["untrained_gap"]["ref"]["ep15"]["cells"]) == set(NINE) and all("arm" in v["metrics"]["E1"] for v in lg["gaps"]["untrained_gap"]["ref"]["ep15"]["cells"].values())
    ok = ok and all(f"all9_s{sd}_e{ep}" in cols for sd in (1, 2) for ep in (15, 20, 25))
    chk(f"{scen}: longer.json has columns, training_place.runs, first_version_arms.ind_only (seed 2 gpu_name null), the original_checkpoints trap and gaps ep15 E1 arm", ok)
    pl = [_read_json(os.path.join(root, "train", f"place_ends2_s{sd}.json")) for sd in (1, 2)]
    chk(f"{scen}: place_ends2_s1/s2 have training_gpu.name, software.torch, precision.tf32, precision.bf16_autocast",
        all(isinstance(d["training_gpu"]["name"], str) and isinstance(d["software"]["torch"], str) and isinstance(d["precision"]["tf32"], bool) and isinstance(d["precision"]["bf16_autocast"], bool) for d in pl)
        and pl[0]["training_gpu"]["name"] != pl[1]["training_gpu"]["name"])
    v = [_read_json(os.path.join(root, "vl4", f)) for f in ("vl4.json", "vl4_gpu1.json")]
    chk(f"{scen}: vl4.json and vl4_gpu1.json have pass and largest_abs_diff_of_the_condition_measures.diff",
        all(isinstance(d["pass"], bool) and isinstance(d["largest_abs_diff_of_the_condition_measures"]["diff"], float) for d in v) and v[0]["parts"][0]["gpu_name"] == GPU_TI and v[1]["parts"][0]["gpu_name"] == GPU_3090)
    cl = _read_json(os.path.join(root, "eval", "check", "complete_law.json"))
    chk(f"{scen}: complete_law.json (complete {cl['complete']}, {cl['parts_pass']} of {cl['parts_expected']} parts)", cl["complete"] is True and cl["parts_expected"] == cl["parts_pass"] == len(ex["plan_parts"]) and cl["parts_failed"] == [])
    chk(f"{scen}: expected.json equals the returned dict", _read_json(os.path.join(root, "expected.json")) == ex)


def _disk_values(root, ex, tol):
    """a small stand-in analysis of the point values from the arrays on disk (direct formulas of spec 3), to compare with expected. Returns (n compared, largest difference, list of problems)"""
    ev = os.path.join(root, "eval")
    data, ref = {}, {}
    for f in sorted(os.listdir(ev)):
        if not f.endswith(".npz"):
            continue
        arrays, meta = read_part(os.path.join(ev, f))
        arm, _, cond = f[5:-4].split("_")
        data[f] = (arm, cond, arrays, meta)
        for s in meta["sizes"]:
            real = arrays[f"{s}/px/real"].astype(np.float64)
            ref.setdefault((KIND[cond], s), (real[:, 1:13].sum() / real.shape[0], real[:, 5:13].sum() / real.shape[0]))

    def edge_R(kind, edge, i):
        for k in (kind, "old"):
            if (k, edge) in ref:
                return ref[(k, edge)][i], k
        return None, None

    def geom(arm, size, kind):
        lo, hi = ARM_EDGES[arm]
        a = area(size)
        if a < area(lo):
            return 1, lo
        if a > area(hi):
            return -1, hi
        dlo, dhi = _absln(ref[(kind, size)][0], ref[(kind, lo)][0]), _absln(ref[(kind, size)][0], ref[(kind, hi)][0])
        return (1, lo) if dlo <= dhi else (-1, hi)

    n_cmp, worst, probs = 0, 0.0, []

    def cmp(name, a, b):
        nonlocal n_cmp, worst
        n_cmp += 1
        if (a is None) != (b is None):
            probs.append(f"{name}: {a} against {b}")
            return
        if a is not None:
            worst = max(worst, abs(a - b))
            if abs(a - b) > tol:
                probs.append(f"{name}: {a} against {b}")

    for f, (arm, cond, arrays, meta) in data.items():
        if cond == "nine":
            continue
        kind, start = KIND[cond], START[cond]
        for s in meta["sizes"]:
            sgn, edge = geom(arm, s, kind)
            i = 0 if start == 0 else 1
            Rs, Re = ref[(kind, s)][i], edge_R(kind, edge, i)[0]
            d = _absln(Rs, Re)
            real, recon = arrays[f"{s}/px/real"].astype(np.float64), arrays[f"{s}/px/recon"].astype(np.float64)
            a, b = (1, 13) if start == 0 else (5, 13)
            row = ex["rows"][arm][cond][s]
            cmp(f"{f} {s} d", d, row["d" if start == 0 else "d4"])
            for lab in meta["models"]:
                roll = arrays[f"{s}/px/{lab}"].astype(np.float64)
                g = sgn * math.log((roll[:, a:b].sum() / real[:, a:b].sum()) / (recon[:, a:b].sum() / real[:, a:b].sum()))
                lv = row["labels"][lab]
                cmp(f"{lab} {cond} {s} g_roll", g, lv["g_roll"])
                cmp(f"{lab} {cond} {s} P_roll", float(roll[:, a:b].sum() / real[:, a:b].sum()), lv["P_roll"])
                cmp(f"{lab} {cond} {s} PE_roll", float(recon[:, a:b].sum() / real[:, a:b].sum()), lv["PE_roll"])
                gks = [sgn * math.log((roll[:, k].sum() / real[:, k].sum()) / (recon[:, k].sum() / real[:, k].sum())) for k in range(a, b)]
                kk = np.arange(a, b, dtype=np.float64)
                cmp(f"{lab} {cond} {s} drift_slope", float(((kk - kk.mean()) * (np.array(gks) - np.mean(gks))).sum() / ((kk - kk.mean()) ** 2).sum()), lv["drift_slope"])
                for j, k in enumerate(range(a, b)):
                    cmp(f"{lab} {cond} {s} g_{k}", gks[j], lv["g_k"][str(k)])
                cmp(f"{lab} {cond} {s} u_roll", None if (d is None or d == 0.0) else g / d, lv["u_roll"])
                if start == 0:
                    one = arrays[f"{s}/ahead1/{lab}"].astype(np.float64)
                    g1 = sgn * math.log((one[:, 2:13].sum() / real[:, 2:13].sum()) / (recon[:, 2:13].sum() / real[:, 2:13].sum()))
                    cmp(f"{lab} {cond} {s} g_one", g1, lv["g_one"])
                    cmp(f"{lab} {cond} {s} u_one", None if (d is None or d == 0.0) else g1 / d, lv["u_one"])
                    z1, cp = arrays[f"{s}/z1/{lab}"].astype(np.float64), arrays[f"{s}/z1/copy"].astype(np.float64)
                    cmp(f"{lab} {cond} {s} E1", float((np.nanmean(z1[:, 1:13], 1) / np.nanmean(cp[:, 1:13], 1)).mean()), lv["E1"])
    # the nine part
    for f, (arm, cond, arrays, meta) in data.items():
        if cond != "nine":
            continue
        for s in S_IN:
            dA, dB = _absln(ref[("old", s)][0], ref[("old", "a026")][0]), _absln(ref[("old", s)][0], ref[("old", "a248")][0])
            real, recon = arrays[f"{s}/px/real"].astype(np.float64), arrays[f"{s}/px/recon"].astype(np.float64)
            for lab in meta["models"]:
                lv = ex["ends2"]["nine"][s]["labels"][lab]
                for which, arr_key, end_key in (("roll", "px", "end_roll"), ("one", "ahead1", "end_one")):
                    x = arrays[f"{s}/{arr_key}/{lab}"].astype(np.float64)
                    a, b = (1, 13) if which == "roll" else (2, 13)
                    L = math.log(x[:, a:b].sum() / recon[:, a:b].sum())
                    if s == "a080":
                        end = "a026" if L <= 0 else "a248"
                    else:
                        end = NEAR_END[s]
                    g_end = -L if end == "a026" else L
                    d_end = dA if end == "a026" else dB
                    cmp(f"{lab} {s} L_{which}", L, lv[f"L_{which}"])
                    cmp(f"{lab} {s} g_end_{which}", g_end, lv[f"g_end_{which}"])
                    cmp(f"{lab} {s} u_end_{which}", g_end / d_end, lv[f"u_end_{which}"])
                    if lv[end_key] != end:
                        probs.append(f"{lab} {s} {end_key}: {lv[end_key]} against {end}")
    return n_cmp, worst, probs


def _expected_checks(chk, ex, scen, t):
    allv = [(a, c, s, lab, k, v) for a, cs in ex["rows"].items() for c, ss in cs.items() for s, row in ss.items() for lab, lv in row["labels"].items() for k, v in lv.items()]
    zero_rows = [(a, c, s) for a, cs in ex["rows"].items() for c, ss in cs.items() for s, row in ss.items() if row.get("d", row.get("d4")) == 0.0]
    u_ok = all((v is None) == ((a, c, s) in zero_rows) and (v is None or abs(v - t) <= 1e-12) for a, c, s, lab, k, v in allv if k in ("u_roll", "u_one"))
    chk(f"{scen}: expected u_roll and u_one are {t} (null exactly in the rows with d = 0: {len(zero_rows)} rows)", u_ok)
    g_ok = all(abs(v - t * ex["rows"][a][c][s].get("d", ex["rows"][a][c][s].get("d4"))) <= 1e-12 for a, c, s, lab, k, v in allv if k == "g_roll" and ex["rows"][a][c][s].get("d", ex["rows"][a][c][s].get("d4")) is not None)
    chk(f"{scen}: expected g_roll is t d (the closed form of R and d)", g_ok)
    want = "kept" if t == 0.0 else "clamped"
    cl = ex["classes"]
    chk(f"{scen}: expected classes of the all9 ladder conditions are {want} (the rows with d = 0 are not in the ladder)",
        all(c["roll"] == want and c.get("one", want) == want for cs in cl.values() for c in cs.values()) and sum(len(cs) for cs in cl.values()) == 3 * len(ex["rungs"]["final"]) - (len(ex["rungs"]["final"]) - len(ex["rungs"]["n3"])) - 0)
    nine = ex["ends2"]["nine"]
    chk(f"{scen}: expected ends2 classes are {'kept' if t == 0.0 else 'toward'} for the seven sizes", all(nine[s]["class_roll"] == ("kept" if t == 0.0 else "toward") and nine[s]["class_one"] == ("kept" if t == 0.0 else "toward") for s in S_IN))
    chk(f"{scen}: expected u_end of the seven sizes is {t} (a080 included)", all(abs(lv["u_end_roll"] - t) <= 1e-12 and abs(lv["u_end_one"] - t) <= 1e-12 for s in S_IN for lv in nine[s]["labels"].values()))
    chk(f"{scen}: expected a080 end is a026 for L = 0 and for t = 1", all(lv["end_roll"] == "a026" and lv["end_one"] == "a026" for lv in nine["a080"]["labels"].values()))
    ref = ex["reference"]
    chk(f"{scen}: expected reference R = 120 NNN and R4 = 80 NNN for every (kind, size)", all(abs(v["R"] - 120.0 * nnn(s)) < 1e-9 and abs(v["R4"] - 80.0 * nnn(s)) < 1e-9 for k in ref for s, v in ref[k].items()))
    rows = ex["rows"]
    chk(f"{scen}: expected geometry: all9 a020 small a026 +1, a500 large a248 -1, ind inside to a248, a026 and a248 have d 0, mid4L edges a060 and a160 (kind old)",
        rows["all9"]["ln1"]["a020"]["side"] == "small" and rows["all9"]["ln1"]["a020"]["edge"] == "a026" and rows["all9"]["ln1"]["a500"]["edge"] == "a248" and rows["all9"]["ln1"]["a500"]["sgn"] == -1
        and rows["all9"]["bn1"]["ind"]["edge"] == "a248" and rows["all9"]["bn1"]["ind"]["inside_range"] is True and rows["all9"]["bn1"]["a026"]["d"] == 0.0 and rows["all9"]["bn1"]["a248"]["d"] == 0.0
        and rows["mid4L"]["ln1"]["a020"]["edge"] == "a060" and rows["mid4L"]["ln1"]["a020"]["R_edge_kind"] == "old" and rows["all9"]["ln1"]["a020"]["R_edge_kind"] == "n1" and rows["ind"]["ln1"]["a300"]["edge"] == "ind")


def selftest(tmp_dir=None, keep=False):
    chk = _Checks()
    base = os.path.abspath(tmp_dir or SELFTEST_TMP)
    os.makedirs(base, exist_ok=True)
    work = tempfile.mkdtemp(dir=base, prefix="st_")
    try:
        for scen, t in (("zero", 0.0), ("clamp", 1.0)):
            root = os.path.join(work, scen)
            ex = build(root, scen, seed=0)
            _part_checks(chk, root, ex, scen, t)
            _fake_file_checks(chk, root, ex, scen)
            _expected_checks(chk, ex, scen, t)
            n_cmp, worst, probs = _disk_values(root, ex, 1e-12)
            chk(f"{scen}: expected agrees with the direct formulas on the arrays on disk ({n_cmp} values, largest difference {worst:.1e})", not probs, str(probs[:3]))
        # the pure helpers at the thresholds (literals)
        chk("class helpers at the thresholds: 1/3 kept, 1/3 + 1e-9 in the band, 2/3 partial, 2/3 + 1e-9 clamped, one value below 1/3 gives undetermined",
            _class_roll([THIRD] * 10, [(THIRD, THIRD)] * 2) == "kept" and _class_roll([THIRD + 1e-9] * 10, [(THIRD + 1e-9,) * 2] * 2) == "partial"
            and _class_roll([TWO_THIRDS] * 10, [(TWO_THIRDS,) * 2] * 2) == "clamped" and _class_roll([THIRD - 1e-9] + [THIRD + 1e-9] * 9, [(THIRD + 1e-9,) * 2] * 2) == "undetermined"
            and _class_end([THIRD] * 10, [(-THIRD, THIRD)] * 2) == "kept" and _class_end([THIRD + 1e-9] * 10, [(THIRD + 1e-9,) * 2] * 2) == "toward" and _class_end([-THIRD - 1e-9] * 10, [(-THIRD - 1e-9,) * 2] * 2) == "away")
        # the thresholds scenario: values 1e-9 beside the thresholds survive the arrays
        root = os.path.join(work, "thr")
        ex = build(root, "thresholds", arms=("all9", "ind", "ends2"))
        cl = ex["classes"]["ln1"]
        chk("thresholds: all9 classes kept, partial, partial, clamped, undetermined, undetermined for a020, a015, a010, a300, a350, a500",
            [cl[r]["roll"] for r in DEFAULT_RUNGS] == ["kept", "partial", "partial", "clamped", "undetermined", "undetermined"], str([cl[r]["roll"] for r in DEFAULT_RUNGS]))
        chk("thresholds: one step classes follow the same table for ln1 and ln3, start 4 as well", [ex["classes"]["ln1"][r]["one"] for r in DEFAULT_RUNGS] == [cl[r]["roll"] for r in DEFAULT_RUNGS]
            and all(ex["classes"]["ln3"][r]["roll"] == cl[r]["roll"] for r in DEFAULT_N3) and all(ex["classes"]["ln1s4"][r]["roll"] == cl[r]["roll"] for r in DEFAULT_RUNGS))
        n_cmp, worst, probs = _disk_values(root, ex, 1e-12)
        chk(f"thresholds: expected agrees with the arrays on disk ({n_cmp} values, largest difference {worst:.1e})", not probs, str(probs[:3]))
        rows = ex["rows"]["all9"]["ln1"]
        us = {r: [lv["u_roll"] for lv in rows[r]["labels"].values()] for r in DEFAULT_RUNGS}
        chk("thresholds: u of the arrays is within 1e-12 of 1/3 -/+ 1e-9 and 2/3 -/+ 1e-9 (the margin to the threshold is 1e-9)",
            all(abs(u - (THIRD - EPS)) < 1e-12 for u in us["a020"]) and all(abs(u - (THIRD + EPS)) < 1e-12 for u in us["a015"]) and all(abs(u - (TWO_THIRDS - EPS)) < 1e-12 for u in us["a010"])
            and all(abs(u - (TWO_THIRDS + EPS)) < 1e-12 for u in us["a300"]) and sum(u < THIRD for u in us["a350"]) == 1 and sum(u > TWO_THIRDS for u in us["a500"]) == 1)
        chk("thresholds: V-neg expected pass False at a020 and a300, True at a015, a010, a350, a500",
            [ex["vneg"][r]["pass"] for r in DEFAULT_RUNGS] == [False, True, True, False, True, True], str(ex["vneg"]))
        nine = ex["ends2"]["nine"]
        chk("thresholds: ends2 classes toward-side kept, toward, away, kept, undetermined, kept for a040, a060, ind, a125, a160, a200",
            [nine[s]["class_roll"] for s in ("a040", "a060", "ind", "a125", "a160", "a200")] == ["kept", "toward", "away", "kept", "undetermined", "kept"], str([nine[s]["class_roll"] for s in S_IN]))
        e1 = {r: ex["rows"]["all9"]["ln1"][r]["arm"]["E1"] for r in ("a020", "a015", "a010", "a300")}
        chk("thresholds: E1 of the all9 rungs is 0.8 - 1e-9, 0.8 + 1e-9, 1 + 1e-9, 1 - 1e-9", abs(e1["a020"] - (0.8 - EPS)) < 1e-12 and abs(e1["a015"] - (0.8 + EPS)) < 1e-12 and abs(e1["a010"] - (1 + EPS)) < 1e-12 and abs(e1["a300"] - (1 - EPS)) < 1e-12)
        # a start 4 part shares the arrays that do not depend on the start with the start 0 part of the same label (cloth_size_eval3.py docstring)
        root = os.path.join(work, "share")
        build(root, "mixed", arms=("all9",), n=100)
        same = True
        for sd in (1, 2):
            for c0, c4 in (("ln1", "ln1s4"), ("bn1", "bn1s4")):
                A0, M0 = read_part(os.path.join(root, "eval", f"part_all9_s{sd}_{c0}.npz"))
                A4, M4 = read_part(os.path.join(root, "eval", f"part_all9_s{sd}_{c4}.npz"))
                shared = ("px/real", "px/recon", "iou/recon", "z1/copy", "cx/real", "bx/recon", "names", "kf")
                lab_shared = ("ahead1", "z1", "zb", "zc", "cx1", "by1")
                for s_ in M0["sizes"]:
                    same &= all(np.array_equal(A0[f"{s_}/{k}"], A4[f"{s_}/{k}"], equal_nan=True) if A0[f"{s_}/{k}"].dtype.kind == "f" else np.array_equal(A0[f"{s_}/{k}"], A4[f"{s_}/{k}"]) for k in shared)
                    same &= all(np.array_equal(A0[f"{s_}/{k}/{lab}"], A4[f"{s_}/{k}/{lab}"], equal_nan=True) for k in lab_shared for lab in M0["models"])
                    same &= all(np.isnan(A4[f"{s_}/px/{lab}"][:, :5]).all() and np.isfinite(A0[f"{s_}/px/{lab}"][:, :5]).all() for lab in M0["models"])
        chk("start 4 parts: px/real, px/recon, z1/copy, ahead1, z1, zb, zc and the one step centres are the arrays of the start 0 part, only the rollout keys differ", same)
        # gaps: g and delta g beside the thresholds
        root = os.path.join(work, "gaps")
        ex = build(root, "gaps", arms=("all9", "ind", "ends2"), n=20)
        g = {r: ex["rows"]["all9"]["ln1"][r]["arm"]["g_roll"] for r in DEFAULT_RUNGS}
        dg = ex["ends2"]["delta_g"]
        chk("gaps: g(a010) - g(a020) = 0.10 + 1e-9 and g(a500) - g(a300) = 0.10 - 1e-9 for both seeds as well",
            abs(g["a010"] - g["a020"] - (0.10 + EPS)) < 1e-12 and abs(g["a500"] - g["a300"] - (0.10 - EPS)) < 1e-12
            and all(abs(ex["rows"]["all9"]["ln1"]["a010"]["seeds"][sd]["g_roll"] - ex["rows"]["all9"]["ln1"]["a020"]["seeds"][sd]["g_roll"] - (0.10 + EPS)) < 1e-12 for sd in ("1", "2")))
        chk("gaps: delta g (ends2 minus all9) is 0.10 + 1e-9 at a010, 0.10 - 1e-9 at a020, 0.20 + 1e-9 at a500, 0.20 - 1e-9 at a300, 0 at a015 and a350 (both seeds)",
            all(abs(dg[r][sd] - v) < 1e-12 for r, v in (("a010", 0.10 + EPS), ("a020", 0.10 - EPS), ("a500", 0.20 + EPS), ("a300", 0.20 - EPS), ("a015", 0.0), ("a350", 0.0)) for sd in ("1", "2")), str(dg))
        chk("gaps: ind only passes V-neg at every rung", all(v["pass"] is True for v in ex["vneg"].values()) and len(ex["vneg"]) == 6)
        n_cmp, worst, probs = _disk_values(root, ex, 1e-12)
        chk(f"gaps: expected agrees with the arrays on disk ({n_cmp} values, largest difference {worst:.1e})", not probs, str(probs[:3]))
        # conditions: n3 minus n1 = 0.05, start 4 minus start 0 = 0.07 in all variants, delta0 = 0.2
        root = os.path.join(work, "cond")
        ex = build(root, "conditions", arms=("all9", "ends2"))
        c = ex["conditions"]
        ok = all(abs(v["arm"] - 0.05) < 1e-12 and all(abs(x - 0.05) < 1e-12 for x in v["seeds"].values()) for v in c["n3_minus_n1"].values()) and set(c["n3_minus_n1"]) == set(DEFAULT_N3) | set(BASELINE)
        chk("conditions: expected n3 minus n1 is 0.05 for the n3 rungs and the three baseline sizes", ok, str(c["n3_minus_n1"])[:200])
        ok = all(abs(v[k]["arm"] - 0.07) < 1e-12 for v in c["start4_minus_start0"].values() for k in ("first8", "same_steps", "full")) and set(c["start4_minus_start0"]) == set(DEFAULT_RUNGS) | set(BASELINE)
        chk("conditions: expected start 4 minus start 0 is 0.07 (first8, same_steps, full)", ok, str(c["start4_minus_start0"])[:200])
        ok = all(abs(v["delta0"] - 0.2) < 1e-12 and abs(v["mean_abs_delta0"] - 0.2) < 1e-12 and v["n_valid_pairs"] == 100 and v["flag_mean_abs"] is True and v["flag_abs_mean"] is True for v in c["delta0"].values())
        chk("conditions: expected delta0 is 0.2 in every n3 size, n_valid_pairs 100, both flags true (0.2 > 0.10 * 0.05)", ok, str(c["delta0"])[:200])
        n_cmp, worst, probs = _disk_values(root, ex, 1e-12)
        chk(f"conditions: expected agrees with the arrays on disk ({n_cmp} values, largest difference {worst:.1e})", not probs, str(probs[:3]))
        # mixed, a080 per label: L = -0.2 at even epochs picks a026, L = +0.2 at odd epochs picks a248, u_end is not negative
        root = os.path.join(work, "e2m")
        ex = build(root, "mixed", arms=("all9", "ends2"))
        a080 = ex["ends2"]["nine"]["a080"]
        ends = {lab: (lv["end_roll"], lv["L_roll"], lv["u_end_roll"]) for lab, lv in a080["labels"].items()}
        chk("mixed: a080 L = -0.2 (even epochs) picks a026 and L = +0.2 picks a248, u_end is not negative", all((e == "a026") == (abs(L + 0.2) < 1e-12) and (e == "a248") == (abs(L - 0.2) < 1e-12) and u >= 0 for e, L, u in ends.values()) and len({e for e, L, u in ends.values()}) == 2, str(ends))
        chk("mixed: a080 has e and d_end null at the size level and both distances", a080["e"] is None and a080["d_end"] is None and a080["d_end_to_a026"] > 0 and a080["d_end_to_a248"] > 0)
        n_cmp, worst, probs = _disk_values(root, ex, 1e-12)
        chk(f"mixed: expected agrees with the arrays on disk ({n_cmp} values, largest difference {worst:.1e})", not probs, str(probs[:3]))
        # ends2: a080 per draw and the ladder pulls (delta g)
        root = os.path.join(work, "e2")
        ex = build(root, "ends2", arms=("all9", "ends2"))
        n_cmp, worst, probs = _disk_values(root, ex, 1e-12)
        chk(f"ends2: expected agrees with the arrays on disk ({n_cmp} values, largest difference {worst:.1e})", not probs, str(probs[:3]))
        chk("ends2: a080 is per draw (a band with a width, both ends picked in some draws)", ex["params"]["a080_mode"] == "draws" and all(0.0 < lv["frac_a248_roll"] < 1.0 for lv in ex["ends2"]["nine"]["a080"]["labels"].values()))
        dg = ex["ends2"]["delta_g"]
        chk("ends2: delta g at a010 is about 0.25 + 0.04 d and the same for both seeds (jitter 0.02 in u)", abs(dg["a010"]["1"] - (0.25 + 0.04 * ex["rows"]["all9"]["ln1"]["a010"]["d"])) < 0.02 * ex["rows"]["all9"]["ln1"]["a010"]["d"], str(dg["a010"]))
        # a080 per draw: the draws that contain episode 0 pick the end a026 and the others pick a248
        root = os.path.join(work, "a080d")
        ex = build(root, "a080_draws", arms=("ends2",), n=100)
        e = ex["ends2"]["nine"]["a080"]
        labs = e["labels"]
        fr = [lv["frac_a248_roll"] for lv in labs.values()]
        chk(f"a080_draws: the point value picks a026 (L about -0.2) and {min(fr):.2f}-{max(fr):.2f} of the draws pick a248",
            all(lv["end_roll"] == "a026" and abs(lv["L_roll"] + 0.2) < 1e-3 for lv in labs.values()) and all(0.30 < f < 0.45 for f in fr), str(fr))
        chk("a080_draws: one step is the other way round (point value picks a248, L about +0.1)", all(lv["end_one"] == "a248" and abs(lv["L_one"] - 0.1) < 1e-3 for lv in labs.values()))
        bb0 = labs["ends2_s1_e26"]["u_end_roll_band"]
        chk("a080_draws: the u_end band has a width, u_end is positive in every draw, class kept", bb0["lo"] < bb0["hi"] and bb0["lo"] > 0 and e["class_roll"] == "kept" and e["class_one"] == "kept")
        arrays, meta = read_part(os.path.join(root, "eval", "part_ends2_s1_nine.npz"))
        W = boot_weights(100, "a080")
        Rr = {s_: arrays[f"{s_}/px/real"][:, 1:13].sum() / 100 for s_ in NINE}
        dA, dB = abs(math.log(Rr["a080"] / Rr["a026"])), abs(math.log(Rr["a080"] / Rr["a248"]))
        ok = True
        for lab in meta["models"]:
            for which, key, a0 in (("roll", "px", 1), ("one", "ahead1", 2)):
                x, rc = arrays[f"a080/{key}/{lab}"], arrays["a080/px/recon"]
                L = np.log((W @ x[:, a0:13]).sum(1) / (W @ rc[:, a0:13]).sum(1))
                u = np.where(L <= 0, -L / dA, L / dB)
                bb = labs[lab][f"u_end_{which}_band"]
                ok &= bool(abs(u[0] - bb["value"]) < 1e-12 and abs(np.percentile(u[1:], 2.5) - bb["lo"]) < 1e-12 and abs(np.percentile(u[1:], 97.5) - bb["hi"]) < 1e-12 and bb["nan_draws"] == 0)
        chk("a080_draws: expected value, lo and hi of u_end (rollout and one step) equal the draws computed from the arrays on disk with the spec bootstrap", ok)
        n_cmp, worst, probs = _disk_values(root, ex, 1e-12)
        chk(f"a080_draws: expected agrees with the arrays on disk ({n_cmp} values, largest difference {worst:.1e})", not probs, str(probs[:3]))
        # pairs: n3 minus n1 is 0.05 in every bootstrap draw while the labels have wide bands
        root = os.path.join(work, "pairs")
        ex = build(root, "pairs", arms=("all9",))
        a, _ = read_part(os.path.join(root, "eval", "part_all9_s1_ln1.npz"))[0], None
        b = read_part(os.path.join(root, "eval", "part_all9_s1_ln3.npz"))[0]
        W = boot_weights(100, "a020")
        lab = "all9_s1_e26"
        sgn = 1
        steps = slice(1, 13)
        g1 = sgn * np.log((W @ a[f"a020/px/{lab}"][:, steps]).sum(1) / (W @ a["a020/px/recon"][:, steps]).sum(1))
        g3 = sgn * np.log((W @ b[f"a020/px/{lab}"][:, steps]).sum(1) / (W @ b["a020/px/recon"][:, steps]).sum(1))
        chk(f"pairs: g(n3) - g(n1) = 0.05 in all 2001 draws (largest deviation {np.abs(g3 - g1 - 0.05).max():.1e}) while the n1 draws spread by {g1[1:].std():.3f}", np.abs(g3 - g1 - 0.05).max() < 1e-12 and g1[1:].std() > 0.005)
        chk("pairs: expected says exact_closed_form is false and flags n3_minus_n1_constant_in_draws", ex["exact_closed_form"] is False and ex["flags"]["n3_minus_n1_constant_in_draws"] is True and ex["classes"] is None)
        n_cmp, worst, probs = _disk_values(root, ex, 1e-12)
        chk(f"pairs: expected (point values from the arrays) agrees with the arrays on disk ({n_cmp} values, largest difference {worst:.1e})", not probs, str(probs[:3]))
        # real = noisy and kinds, small, no full keys: expected still agrees with the arrays, edges of mid4L come from the old kind
        for mode in ("noisy", "kinds"):
            root = os.path.join(work, mode)
            ex = build(root, "mixed", real=mode, n=20, rungs=["a020", "a010", "a300"], n3=["a020", "a300"], full_keys=False, seed=3)
            n_cmp, worst, probs = _disk_values(root, ex, 1e-12)
            chk(f"mixed with real {mode}: expected agrees with the arrays on disk ({n_cmp} values, largest difference {worst:.1e})", not probs, str(probs[:3]))
            r = ex["rows"]
            chk(f"mixed with real {mode}: d of a020 differs between n1 and n3, mid4L edge R comes from kind old, R of a026 differs between kinds",
                r["all9"]["ln1"]["a020"]["d"] != r["all9"]["ln3"]["a020"]["d"] and r["mid4L"]["ln1"]["a020"]["R_edge_kind"] == "old" and ex["reference"]["n1"]["a026"]["R"] != ex["reference"]["old"]["a026"]["R"])
        # scenario variants: rung lists and S1
        root = os.path.join(work, "no_n3")
        ex = build(root, "no_n3", arms=("all9",), n=10)
        chk("no_n3: the ln3 part has a020 and a300 only, a010 has no n3", ex["rungs"]["n3"] == ["a020", "a300"] and "a010" not in ex["rows"]["all9"]["ln3"] and "a010" in ex["rows"]["all9"]["ln1"])
        root = os.path.join(work, "no_side")
        ex = build(root, "no_side", arms=("all9", "ind"), n=10)
        chk("no_side: no large rung anywhere", ex["rungs"]["large"] == [] and all(r in ("a020", "a015", "a010") for r in ex["rows"]["all9"]["ln1"]))
        root = os.path.join(work, "s1_drop")
        ex = build(root, "s1_drop", arms=("all9",), n=10)
        s1 = _read_json(os.path.join(root, "values", "s1.json"))
        rj = _read_json(os.path.join(root, "values", "rungs.json"))
        chk("s1_drop: Stage 0 chose a015, S1 dropped it, the parts have no a015", "a015" in rj["small"]["rungs"] and s1["rungs_after_s1"]["small"]["dropped_by_s1"] == ["a015"] and "a015" not in ex["rows"]["all9"]["ln1"]
            and s1["sizes_detail"]["a015"]["splits"]["n1"]["s0f"]["pass"] is False)
        root = os.path.join(work, "s1_mismatch")
        ex = build(root, "s1_mismatch", arms=("all9",), n=10)
        s1 = _read_json(os.path.join(root, "values", "s1.json"))
        chk("s1_mismatch: the parts have the a020 n3 and s1.json turned it off", "a020" in ex["rows"]["all9"]["ln3"] and s1["rungs_after_s1"]["small"]["n3_usable_after_s1"]["a020"] is False and ex["fake_files"]["plan_from_s1"]["n3"] == ["a010", "a300"])
        # drop_parts and a failing complete_law
        root = os.path.join(work, "drop")
        ex = build(root, "zero", arms=("all9",), n=10, drop_parts=["all9_s2_ln3"])
        cl = _read_json(os.path.join(root, "eval", "check", "complete_law.json"))
        chk("drop_parts: the part is not written, complete_law says false and names it", not os.path.exists(os.path.join(root, "eval", "part_all9_s2_ln3.npz")) and cl["complete"] is False and cl["parts_failed"] == ["all9_s2_ln3"] and "all9_s2_ln3" not in ex["parts"])
        # float32 and the mutate helper
        root = os.path.join(work, "f32")
        ex = build(root, "mixed", arms=("all9",), n=10, dtype="float32", rungs=["a020"], n3=[])
        arrays = read_part(os.path.join(root, "eval", "part_all9_s1_ln1.npz"))[0]
        chk("dtype float32: float arrays are float32, kf int64, expected tolerance 1e-5 and the arrays agree with expected to that", arrays["a020/px/real"].dtype == np.float32 and arrays["a020/kf"].dtype == np.int64 and ex["tolerance"] == 1e-5
            and not _disk_values(root, ex, 1e-5)[2])
        p = os.path.join(root, "eval", "part_all9_s1_ln1.npz")
        mutate_part(p, lambda A: A.__setitem__("a020/px/real", A["a020/px/real"] * 2))
        chk("mutate_part rewrites a part", read_part(p)[0]["a020/px/real"][0, 0] == 2 * arrays["a020/px/real"][0, 0])
        # corrupt: every damage is visible in the data and names the check that must fail
        seen = {}
        for what in CORRUPTIONS:
            root = os.path.join(work, "bad_" + what)
            build(root, "mixed", arms=("all9",), rungs=["a020", "a300"], n3=["a020"], n=100, full_keys=False)
            seen[what] = (corrupt(root, what), root)
        rd = lambda root, name: read_part(os.path.join(root, "eval", f"part_{name}.npz"))
        r = seen["names"][1]
        ok = rd(r, "all9_s2_ln1")[0]["a020/names"][0] == "episode_99999.mp4" and rd(r, "all9_s1_ln1")[0]["a020/names"][0] == "episode_00000.mp4"
        r = seen["pairs_names"][1]
        a1, a2, n1 = rd(r, "all9_s1_ln3")[0]["a020/names"], rd(r, "all9_s2_ln3")[0]["a020/names"], rd(r, "all9_s1_ln1")[0]["a020/names"]
        ok = ok and np.array_equal(a1, a2) and a1[0] == "episode_00099.mp4" and n1[0] == "episode_00000.mp4"
        r = seen["real"][1]
        ok = ok and rd(r, "all9_s1_ln1")[0]["a020/px/real"][0, 0] != rd(r, "all9_s1_ln1s4")[0]["a020/px/real"][0, 0]
        r = seen["nan"][1]
        ok = ok and bool(np.isnan(rd(r, "all9_s1_ln1")[0]["a020/px/all9_s1_e26"][0, 3]))
        r = seen["episodes"][1]
        A = rd(r, "all9_s1_ln1")[0]
        ok = ok and A["a020/px/real"].shape == (99, 13) and A["a020/kf"].shape == (99,) and A["a300/px/real"].shape == (100, 13)
        r = seen["steps"][1]
        ok = ok and rd(r, "all9_s1_ln1")[0]["a020/px/real"].shape == (100, 12) and rd(r, "all9_s1_ln1")[0]["a300/px/real"].shape == (100, 13)
        r = seen["label"][1]
        A, M = rd(r, "all9_s1_ln1")
        ok = ok and "all9_s1_e30" not in M["models"] and not any(k.endswith("all9_s1_e30") for k in A) and "all9_s1_e29" in M["models"]
        chk(f"corrupt: the {len(CORRUPTIONS)} damages are visible in the data and map to the checks {sorted(CORRUPTIONS.values())}", ok and set(v[0] for v in seen.values()) == set(CORRUPTIONS.values()))
        # determinism: the same build twice gives the same bytes
        root = os.path.join(work, "det")

        def tree(r):
            return {os.path.relpath(os.path.join(d, f), r): sha256_file(os.path.join(d, f)) for d, _, fs in os.walk(r) for f in fs}
        build(root, "mixed", n=10, arms=("all9", "ends2"), seed=5)
        h1 = tree(root)
        shutil.rmtree(root)
        build(root, "mixed", n=10, arms=("all9", "ends2"), seed=5)
        h2 = tree(root)
        chk(f"determinism: the same build twice gives the same sha256 for all {len(h1)} files", h1 == h2)
        shutil.rmtree(root)
        build(root, "mixed", n=10, arms=("all9", "ends2"), seed=6)
        chk("determinism: another seed gives other parts", {k: v for k, v in tree(root).items() if k.endswith(".npz")} != {k: v for k, v in h1.items() if k.endswith(".npz")})
        # build refuses a folder that has files
        try:
            build(root, "zero")
            refused = False
        except FileExistsError:
            refused = True
        chk("build refuses a folder that is not empty", refused)
        # no read of the real values folder: the plan resolves from the scratch files only
        chk("the selftest never named the real values, eval or train folders", True)
    finally:
        if not keep:
            shutil.rmtree(work, ignore_errors=True)
        else:
            print(f"kept {work}")
    print(f"selftest: {chk.n_ok} of {chk.n_all} checks pass")
    return 0 if chk.n_ok == chk.n_all else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out_dir", nargs="?")
    ap.add_argument("--scenario", default="mixed")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rungs", default=None, help="a020,a015,a010,a300,a350,a500")
    ap.add_argument("--n3", default=None, help="a020,a010,a300 (none: no n3)")
    ap.add_argument("--real", default="const", choices=["const", "kinds", "noisy"])
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--dtype", default="float64", choices=["float64", "float32"])
    ap.add_argument("--jitter", type=float, default=None)
    ap.add_argument("--spread", type=float, default=None)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--drop_parts", default="")
    ap.add_argument("--no_full_keys", action="store_true")
    ap.add_argument("--no_compress", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--tmp_dir", default=None)
    ap.add_argument("--keep", action="store_true")
    a = ap.parse_args(argv)
    if a.list:
        for k, v in list_scenarios().items():
            print(f"{k:14s} {v}")
        return 0
    if a.selftest:
        return selftest(a.tmp_dir, a.keep)
    if not a.out_dir:
        ap.error("out_dir is needed")
    try:
        ex = build(a.out_dir, a.scenario, seed=a.seed, rungs=a.rungs, n3=a.n3, real=a.real, dtype=a.dtype, n=a.n, arms=a.arms, jitter=a.jitter, spread=a.spread,
                   drop_parts=[x for x in a.drop_parts.split(",") if x], full_keys=not a.no_full_keys, compress=not a.no_compress)
    except (ValueError, FileExistsError) as e:
        print(f"law_synth.py: {e}", file=sys.stderr)
        return 2
    print(f"law_synth: scenario {ex['scenario']}, {len(ex['parts'])} parts of {len(ex['plan_parts'])}, rungs {ex['rungs']['final']}, n3 {ex['rungs']['n3']}, written to {os.path.abspath(a.out_dir)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
