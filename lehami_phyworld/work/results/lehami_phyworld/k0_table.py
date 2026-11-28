"""K0 table (notes/lehami.md, section "K0: projector 앞 encoder 출력의 readout": judgement rules 1-5 and the two supplements of
2026-11-27 09:15Z and 09:20Z), from the files of k0_readout.py.

  python -I results/lehami_phyworld/k0_table.py --k0 <dir with k0_<NAME>.json> --out <dir>
         [--stored NAME=<LH-P eval npz> ...] [--value-tol 0.01] [--allow-gpu-mismatch] [--dinowm results/phyworld/main/eval_step60000.npz]
-> <out>/k0_report.md and k0_report.json (full precision). CPU only, torch is not imported: run it with CUDA_VISIBLE_DEVICES= .

The names of k0_readout.py are A0 B0 C0 A1 B1 C1 (LH-P arm and seed, step 61,170) and run1 run2 run3 (the LeWM runs). Sections:
  values   per checkpoint and feature (CLS = the input of the projector, q = its output; "embedding" for LeWM): held-out R2 of the
           ID-fit probes (xy_mlp x and y, r_ridge), and the real-frame velocities of report_lehami.summarize (fast mean, fast slope,
           ID mean, ID slope, slow mean).
  rule 1   the q (embedding) re-read by K0 against the stored evaluation file of the same weights (eval_step61170.npz + _cf.npz; LeWM:
           results/lewm_phyworld/.../eval_weights_epoch_10.npz). Passes when (a) the real-frame feature array is within one float16 step
           of the stored float16 array in every entry (steps counted on the float16 bit patterns, neighbouring values are one step), (b) fast mean, fast slope, ID mean, ID slope, the held-out R2 of r_ridge and the
           held-out R2 (x, y) of xy_mlp are within --value-tol (0.01) of the stored values, (c) the GPU kind is the one of the stored
           evaluation (--allow-gpu-mismatch skips this) and the weights are the same. Checked per checkpoint, for LeWM too. The
           difference to the stored emb_fit (LH-P) is written without a limit, as are the slow mean, the xy_ridge R2 and the xy_cf array.
           A checkpoint that does not pass has no place, values only; its arm has no place (rule 5).
  rule 2   LeWM control: the CLS of all three LeWM runs must pass G1 (fast mean >= 4.7 and fast slope >= 0.7) and S (ID slope >= 0.8),
           and the three runs must pass rule 1. No LeWM run read with the full protocol: the rule is not applied (said in the table).
           One or two read: not complete, no places. A LeWM run without rule 1: cannot be verified, values only.
  rules 3-4  G1 and S per checkpoint (point estimates): CLS passes and q does not -> projector and q side; both fail -> encoder side;
           both pass -> no failure to find; CLS fails and q passes -> not decided (values only). q is the re-read q. When the stored q
           and the re-read q differ in passing an item, that item has no place.
  rule 5   an arm gets a place only when its two seeds (0 and 1) give the same place; seed 0 alone or differing seeds: values only.
  hypotheses  H-K0a and H-K0b read as the note's paragraph "가설을 읽는 방식" says (written from the note only): per seed of arm A (A0, A1) a
           prediction condition and a refutation condition; "맞음" when both seeds meet the prediction, "반박" when both meet the refutation,
           else "가르지 못함". A condition of a checkpoint without rule 1, or one that uses an item written as values only (rule 4 supplement),
           cannot be judged and counts as not met. Without rule 2 (fail, cannot be verified, not complete) the answer is "가르지 못함".
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

import lh_common as C  # noqa: E402
import make_report as MR  # noqa: E402  (results/phyworld)
import report_lehami as RL  # noqa: E402

G1_FAST_MEAN, G1_FAST_SLOPE, S_ID_SLOPE = 4.7, 0.7, 0.8  # report_lehami.gate (real-frame readout) and rule 3 of the note
VALUE_TOL = 0.01  # rule 1 (supplement 09:15Z): the four real-frame values and the held-out R2 are within 0.01 of the stored values
F16_STEPS = 1  # rule 1: the feature array is within one float16 step (bit pattern, neighbouring values) of the stored float16 array
ORDER = ["A0", "B0", "C0", "A1", "B1", "C1", "run1", "run2", "run3"]
LEWM_STORED = {"run1": "results/lewm_phyworld/eval/eval_weights_epoch_10.npz", "run2": "results/lewm_phyworld/seed_1/eval/eval_weights_epoch_10.npz",
               "run3": "results/lewm_phyworld/seed_2/eval/eval_weights_epoch_10.npz"}
PLACE_TEXT = {"pq": "projector 와 q 쪽", "enc": "encoder 쪽", "none": "찾을 실패 없음", "undecided": "정하지 않음"}
GROUPS_CF = ("ID", "slow", "fast", "small r", "large r")
FEATS = ("cls", "proj")


def stored_eval_path(name, kind, arm, seed, step):
    """the stored evaluation npz of a checkpoint (LH-P: runs/lehami_phyworld/arm<A>_s<seed>/eval_step<step>/, LeWM: results/lewm_phyworld/)"""
    if kind == "lehami" and step is not None:
        return C.RUNS / f"arm{arm}_s{seed}" / f"eval_step{step}" / f"eval_step{step}.npz"
    if name in LEWM_STORED:
        return C.ROOT / LEWM_STORED[name]
    return None


def stored_gpu(path):
    """the GPU name in the json of a stored evaluation, or None"""
    if path is None or not Path(path).with_suffix(".json").exists():
        return None
    return json.loads(Path(path).with_suffix(".json").read_text()).get("gpu")


# ---------------------------------------------------------------- items and places (rules 3-5)

def _ge(x, thr):
    return bool(x is not None and np.isfinite(x) and x >= thr)


def g1_pass(sp):
    return _ge(sp["fast"]["real"], G1_FAST_MEAN) and _ge(sp["fast"]["real_slope"], G1_FAST_SLOPE)


def s_pass(sp):
    return _ge(sp["ID"]["real_slope"], S_ID_SLOPE)


def place_of(cls_ok, q_ok):
    """rule 4 for one checkpoint and one item"""
    if cls_ok and not q_ok:
        return "pq"
    if not cls_ok and not q_ok:
        return "enc"
    if cls_ok and q_ok:
        return "none"
    return "undecided"


def arm_place(places, reasons=None):
    """rule 5. places = {seed: key or None} (None: the checkpoint has no place), reasons = {seed: why not, or None when the seed was not read}.
    Returns (key or None, text)"""
    reasons = reasons or {}
    have = {s: p for s, p in places.items() if p is not None}
    if len(have) == 2:
        keys = set(have.values())
        if len(keys) == 1:
            k = keys.pop()
            return k, PLACE_TEXT[k]
        return None, "두 seed 가 다름: 값만"
    missing = [s for s, p in places.items() if p is None]
    if len(missing) == 2 and all(reasons.get(s) is None for s in missing):
        return None, "-"
    parts = [f"seed {s} 을 읽지 않음" if reasons.get(s) is None else f"seed {s} 에 자리가 없음 ({reasons[s]})" for s in missing]
    return None, "; ".join(parts) + ": 값만"


def control_status(js, cmp_):
    """rule 2 from the LeWM rows read with the full protocol: ('none' | 'unverified' | 'fail' | 'partial' | 'pass', per-run values).
    A run without rule 1 makes the control unverifiable, a run whose CLS misses G1 or S makes it fail (both whatever the other runs are),
    fewer than three runs read (all good so far) is not complete."""
    runs = {n: j for n, j in js.items() if n in LEWM_STORED and j["protocol"]["full"]}
    vals = {}
    for n, j in runs.items():
        sp = j["features"]["cls"]["speeds"]
        vals[n] = {"fast_mean": sp["fast"]["real"], "fast_slope": sp["fast"]["real_slope"], "id_slope": sp["ID"]["real_slope"],
                   "G1": g1_pass(sp), "S": s_pass(sp), "rule1": cmp_[n]["verdict"]}
    if not vals:
        return "none", vals
    if any(v["rule1"] != "pass" for v in vals.values()):
        return "unverified", vals
    if any(not (v["G1"] and v["S"]) for v in vals.values()):
        return "fail", vals
    if len(vals) < len(LEWM_STORED):
        return "partial", vals
    return "pass", vals


# ---------------------------------------------------------------- rule 1: the q re-read against the stored evaluation

def stored_speeds(path, ins_all):
    """the real-frame columns of the stored evaluation, computed with the same functions as k0_readout.real_columns"""
    L = RL.load_eval(path)
    A = RL.make_arrays(L, ins_all[: len(L["params"])], first=RL.FIRST)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = RL.summarize(A, A)
    return {g: {k: float(s[g][k]) for k in ("videos", "true", "real", "real_slope")} for g in ("ID", "slow", "fast")}


def eval_ids(j):
    ids = j["protocol"].get("eval_video_ids")
    return np.array(ids) if ids else np.arange(j["protocol"]["eval_videos"])


def f16_key(a16):
    """float16 values as integers that count float16 steps: the bit pattern in sign-magnitude order, so that neighbouring float16 values
    differ by 1 and +0 and -0 are the same (the key16 of the S0 criterion (f))"""
    u = np.asarray(a16, np.float16).view(np.uint16).astype(np.int64)
    mag = u & 0x7FFF
    return np.where(u >> 15, -mag, mag)


def f16_steps(a32, s16):
    """float16 steps between the float32 array a32 (rounded to float16) and the stored float16 array s16, entry by entry, counted on the
    bit patterns (neighbouring float16 values are one step). Returns (largest, entries beyond F16_STEPS, fraction of equal entries)"""
    st = np.abs(f16_key(np.asarray(a32).astype(np.float16)) - f16_key(s16))
    return int(st.max()), int((st > F16_STEPS).sum()), float((st == 0).mean())


def diff_row(kind, item, k0v, sv):
    """kind 'rule' (limit --value-tol) or 'info' (no limit)"""
    k0v, sv = float(k0v), float(sv)
    both_nan = np.isnan(k0v) and np.isnan(sv)
    return {"kind": kind, "item": item, "k0": k0v, "stored": sv, "diff": 0.0 if both_nan else k0v - sv}


def row_status(r, tol):
    if r["kind"] == "info":
        return "info"
    d = abs(r["diff"])
    return "within" if (not np.isnan(d) and d <= tol) else "differs"


def compare_one(j, k0_dir, override, ins_all, value_tol=VALUE_TOL, allow_gpu_mismatch=False):
    """rule 1 for one checkpoint: the array check, the rows (K0 vs stored), the information entries and a verdict"""
    out = {"name": j["name"], "stored": None, "rows": [], "array": None, "q_array": None, "cf_array": None, "fit_array": None, "weights": None,
           "gpu": {"k0": j["gpu"], "stored": None, "same": None}, "stored_pass": None, "reread_pass": None, "verdict": None, "why": None}
    sp = Path(override[j["name"]]) if j["name"] in override else stored_eval_path(j["name"], j["kind"], j.get("arm"), j.get("seed"), j.get("weights_step"))
    if sp is None or not sp.exists() or not sp.with_suffix(".json").exists() or not Path(f"{sp.with_suffix('')}_cf.json").exists():
        out["verdict"], out["why"] = "not comparable", "stored evaluation file not found"
        return out
    out["stored"] = str(sp)
    sj = json.loads(sp.with_suffix(".json").read_text())
    scf = json.loads(Path(f"{sp.with_suffix('')}_cf.json").read_text())
    out["gpu"]["stored"] = sj.get("gpu")
    out["gpu"]["same"] = bool(j["gpu"] == sj.get("gpu"))
    if "weights_sha256" in sj:  # LH-P eval json holds the first 16 hex characters of the sha256
        out["weights"] = {"k0": j["weights_sha256"][:16], "stored": sj["weights_sha256"], "same": bool(j["weights_sha256"][: len(sj["weights_sha256"])] == sj["weights_sha256"])}
    else:
        out["weights"] = {"k0": j["weights_sha256"][:16], "stored": None, "same": bool(Path(sj.get("weights", "")).resolve() == Path(j["weights"]).resolve()), "by": "path"}
    # the feature arrays: float16 steps (the criterion), float32 difference (information)
    z = np.load(k0_dir / f"k0_{j['name']}.npz")
    Ls = np.load(sp)
    ids = eval_ids(j)
    mx, n_out, eqf = f16_steps(z["proj_real"], Ls["emb_real"][ids])
    out["array"] = {"max_steps": mx, "entries_beyond": n_out, "equal_fraction": eqf, "entries": int(z["proj_real"].size)}
    if "q_real" in Ls.files:
        out["q_array"] = {"max_abs_diff": float(np.abs(z["proj_real"] - Ls["q_real"][ids]).max())}
    if "proj_fit" in z.files and "emb_fit" in Ls.files and np.array_equal(z["fit_videos"], Ls["fit_videos"]):
        d = np.abs(z["proj_fit"] - Ls["emb_fit"])
        out["fit_array"] = {"max_abs_diff": float(d.max()), "mean_abs_diff": float(d.mean()), "equal_fraction": float((z["proj_fit"] == Ls["emb_fit"]).mean())}
    ss = stored_speeds(sp, ins_all)
    out["stored_pass"] = {"G1": g1_pass(ss), "S": s_pass(ss)}
    out["reread_pass"] = {"G1": g1_pass(j["features"]["proj"]["speeds"]), "S": s_pass(j["features"]["proj"]["speeds"])}
    if not j["protocol"]["full"]:
        out["verdict"], out["why"] = "not comparable", "test run (not 3,000 fit and 1,056 eval videos): only the arrays are compared"
        return out
    f = j["features"]["proj"]
    ck = sj["check"]
    rows = [diff_row("rule", "velocity fast mean", f["speeds"]["fast"]["real"], ss["fast"]["real"]),
            diff_row("rule", "velocity fast slope", f["speeds"]["fast"]["real_slope"], ss["fast"]["real_slope"]),
            diff_row("rule", "velocity ID mean", f["speeds"]["ID"]["real"], ss["ID"]["real"]),
            diff_row("rule", "velocity ID slope", f["speeds"]["ID"]["real_slope"], ss["ID"]["real_slope"]),
            diff_row("rule", "r_ridge held-out R2", f["r_ridge_held_out_r2"][0], ck["r_ridge"]["held_out_r2"][0]),
            diff_row("rule", "xy_mlp held-out R2 x", f["xy_mlp_held_out_r2"][0], ck["xy_mlp"]["held_out_r2"][0]),
            diff_row("rule", "xy_mlp held-out R2 y", f["xy_mlp_held_out_r2"][1], ck["xy_mlp"]["held_out_r2"][1]),
            diff_row("info", "velocity slow mean", f["speeds"]["slow"]["real"], ss["slow"]["real"]),
            diff_row("info", "xy_ridge held-out R2 x", f["xy_ridge_held_out_r2"][0], ck["xy_ridge"]["held_out_r2"][0]),
            diff_row("info", "xy_ridge held-out R2 y", f["xy_ridge_held_out_r2"][1], ck["xy_ridge"]["held_out_r2"][1])]
    cf_d = [diff_row("info", f"r_cfridge {g}", f["check_cf"][g]["r_cfridge"], scf["check_real_frames"][g]["r_cfridge"]) for g in GROUPS_CF]
    worst = max(cf_d, key=lambda r: abs(r["diff"]))
    rows.append({**worst, "item": "r_cfridge, largest of the five groups (" + worst["item"].split(" ", 1)[1] + ")"})
    for r in rows:
        r["status"] = row_status(r, value_tol)
    out["rows"] = rows
    # the cross-fit velocity-probe outputs on the real frames (same folds as the stored file: full protocol only), information
    a0, a1 = z["proj_xy_cf_real"], np.load(f"{sp.with_suffix('')}_cf.npz")["xy_cf_real"][ids]
    m = np.isfinite(a0) & np.isfinite(a1)
    out["cf_array"] = {"xy_cf_real_max_abs_diff": float(np.abs(a0[m] - a1[m]).max()) if m.any() else float("nan"),
                       "nan_pattern_equal": bool((np.isnan(a0) == np.isnan(a1)).all())}
    bad = [r["item"] for r in rows if r["status"] == "differs"]
    if out["weights"]["same"] is False:
        out["verdict"], out["why"] = "FAIL", "the weights file differs from the one of the stored evaluation"
    elif not out["gpu"]["same"] and not allow_gpu_mismatch:
        out["verdict"], out["why"] = "not comparable", f"GPU kind differs: K0 {j['gpu']}, stored {sj.get('gpu')}"
    elif n_out:
        out["verdict"], out["why"] = "FAIL", f"{n_out} feature entries are beyond one float16 step (largest {mx:.1f} steps)"
    elif bad:
        out["verdict"], out["why"] = "FAIL", "beyond the limit: " + ", ".join(bad)
    else:
        out["verdict"], out["why"] = "pass", None
    return out


# ---------------------------------------------------------------- text

def fm(x, n=3):
    return "-" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{n}f}"


def fe(x, signed=True):
    return "-" if x is None or not np.isfinite(x) else (f"{x:+.1e}" if signed else f"{x:.1e}")


def yn(b):
    return "pass" if b else "FAIL"


def values_table(js):
    out = ["| checkpoint | feature | dim | x R2 | y R2 | r R2 | fast mean | fast slope | ID mean | ID slope | slow mean | G1 | S |", "|" + "---|" * 13]
    for n, j in js.items():
        for f in FEATS:
            v = j["features"][f]
            sp = v["speeds"]
            name = {"cls": "CLS", "proj": "embedding" if n in LEWM_STORED else "q"}[f]
            test = "" if j["protocol"]["full"] else " (test)"
            out.append(f"| {n}{test} | {name} | {v['dim']} | {fm(v['xy_mlp_held_out_r2'][0])} | {fm(v['xy_mlp_held_out_r2'][1])} | {fm(v['r_ridge_held_out_r2'][0])} | "
                       f"{fm(sp['fast']['real'])} | {fm(sp['fast']['real_slope'])} | {fm(sp['ID']['real'])} | {fm(sp['ID']['real_slope'])} | {fm(sp['slow']['real'])} | "
                       f"{yn(g1_pass(sp))} | {yn(s_pass(sp))} |")
    return out


def device_table(js):
    out = ["| checkpoint | host | GPU | torch | fit video | eval video | protocol | weights sha256 | seconds |", "|" + "---|" * 9]
    for n, j in js.items():
        p = j["protocol"]
        out.append(f"| {n} | {j['host']} | {j['gpu']} | {j['torch']} | {p['fit_videos']} | {p['eval_videos']} | {'full' if p['full'] else 'TEST'} | "
                   f"{j['weights_sha256'][:16]} | {j['seconds']} |")
    return out


def rule1_tables(cmp_, value_tol):
    head = ["| checkpoint | rule 1 | feature array: largest difference (float16 steps) | entries beyond one step | fit array vs emb_fit: largest difference | "
            "xy_cf array: largest difference | GPU (K0 / stored) | weights | note |", "|" + "---|" * 9]
    for n, c in cmp_.items():
        a, fa, cfa = c["array"], c["fit_array"], c["cf_array"]
        w = c["weights"]
        wt = "-" if w is None else ("same path" if w.get("same") and w.get("by") == "path" else "same sha256" if w.get("same") else "different")
        head.append(f"| {n} | {c['verdict']} | {fm(a['max_steps'], 1) if a else '-'} | {a['entries_beyond'] if a else '-'} of {a['entries'] if a else '-'} | "
                    f"{fe(fa['max_abs_diff'], False) if fa else '-'} | {fe(cfa['xy_cf_real_max_abs_diff'], False) if cfa else '-'} | "
                    f"{c['gpu']['k0']} / {c['gpu']['stored'] or '-'} | {wt} | {c['why'] or ''} |")
    det = ["", f"Values: K0 minus stored. Limit {value_tol:g} for the 'rule' items, none for the 'info' items.", "",
           "| checkpoint | item | K0 | stored | difference | limit | status |", "|" + "---|" * 7]
    for n, c in cmp_.items():
        for r in c["rows"]:
            lim = "-" if r["kind"] == "info" else f"{value_tol:g}"
            det.append(f"| {n} | {r['item']} | {fm(r['k0'], 4)} | {fm(r['stored'], 4)} | {fe(r['diff'])} | {lim} | {r['status']} |")
    return head + det


def build(js, k0_dir, override, ins_all, value_tol=VALUE_TOL, allow_gpu_mismatch=False):
    cmp_ = {n: compare_one(j, k0_dir, override, ins_all, value_tol, allow_gpu_mismatch) for n, j in js.items()}
    ctrl, ctrl_vals = control_status(js, cmp_)
    places = {}
    for n, j in js.items():
        if n in LEWM_STORED:
            continue
        sp = {f: j["features"][f]["speeds"] for f in FEATS}
        row = {"G1": {"cls": g1_pass(sp["cls"]), "q": g1_pass(sp["proj"])}, "S": {"cls": s_pass(sp["cls"]), "q": s_pass(sp["proj"])}}
        for item in ("G1", "S"):
            cell = row[item]
            c1 = cmp_[n]
            stored = c1["stored_pass"]  # None when the stored evaluation file was not found
            cell["stored_q"] = None if stored is None else stored[item]
            cell["same_q"] = None if stored is None else bool(stored[item] == cell["q"])
            if not j["protocol"]["full"]:
                cell.update(place=None, text="-", why="test run")
            elif c1["verdict"] != "pass":
                cell.update(place=None, text=f"정하지 않음 (규칙 1 {c1['verdict']}: 값만)", why=f"규칙 1 {c1['verdict']}")
            elif ctrl == "partial":
                cell.update(place=None, text="- (규칙 2: LeWM 대조가 끝나지 않음)", why="규칙 2 대조 미완")
            elif ctrl == "unverified":
                cell.update(place="undecided", text=PLACE_TEXT["undecided"] + " (규칙 2: LeWM 이 규칙 1 을 넘지 못해 확인할 수 없음, 값만)", why="규칙 2 확인할 수 없음")
            elif ctrl == "fail":
                cell.update(place="undecided", text=PLACE_TEXT["undecided"] + " (규칙 2: CLS readout 을 믿지 않음, 값만)", why="규칙 2 CLS 를 믿지 않음")
            elif c1["stored_pass"][item] != c1["reread_pass"][item]:
                cell.update(place="undecided", text=PLACE_TEXT["undecided"] + " (저장된 q 와 다시 읽은 q 의 통과가 다름, 값만)", why="저장된 q 와 다시 읽은 q 의 통과가 다름")
            else:
                p = place_of(cell["cls"], cell["q"])
                cell.update(place=p, text=PLACE_TEXT[p], why=None)
        places[n] = row
    arms = {}
    for arm in "ABC":
        for item in ("G1", "S"):
            seeds = {s: places.get(f"{arm}{s}", {}).get(item, {}).get("place") for s in (0, 1)}
            reasons = {s: places.get(f"{arm}{s}", {}).get(item, {}).get("why") for s in (0, 1)}
            key, text = arm_place(seeds, reasons)
            arms[f"{arm}:{item}"] = {"place": key, "text": text, "seeds": seeds}
    return cmp_, ctrl, ctrl_vals, places, arms


# ---------------------------------------------------------------- the hypotheses (note: "가설을 읽는 방식")
# Written from the note only (K0 section: the hypotheses H-K0a and H-K0b and the paragraph "가설을 읽는 방식", 09:29:40Z - 09:37:32Z).
# H-K0a, prediction: the CLS of A misses G1 in both seeds and its x R2 is below 0.9. Refutation: x R2 is 0.95 or more and the CLS passes G1.
# H-K0b, prediction: x R2 of the CLS is 0.95 or more, and G1 and S pass in the CLS and do not pass in q. Refutation: the CLS passes neither G1 nor S.
# Reading: every condition is looked at per seed (A0, A1); "맞음" when both seeds meet the prediction, "반박" when both meet the refutation,
# else "가르지 못함". x R2 = held-out R2 (x) of the ID-fit xy_mlp on the CLS. A condition of a checkpoint that did not pass rule 1, or one that
# uses an item (G1, S) written as values only by the supplement of rule 4, cannot be judged and counts as not met. When rule 2 is not passed
# (CLS fail, cannot be verified because a LeWM run missed rule 1, or the control is not complete) the answer is "가르지 못함" and the rule 2
# result is written next to it. Reading choices of this code: "G1 과 S 가 ... q 에서는 넘지 못한다" is read item by item (q misses G1 and
# q misses S); "하나만 넘지 못하면 ... 가르지 못함" (H-K0b refutation) is read as: the refutation needs both items missed in the CLS.

X_R2_BELOW, X_R2_FROM = 0.9, 0.95
RULE2_TEXT = {"pass": "통과", "fail": "CLS 가 G1 또는 S 를 넘지 못함", "unverified": "LeWM 이 규칙 1 을 넘지 못해 확인할 수 없음",
              "partial": "LeWM 대조가 끝나지 않음", "none": "LeWM 대조 없음 (적용하지 않음)"}


def _lt(x, thr):
    return bool(x is not None and np.isfinite(x) and x < thr)


def hyp_facts(name, j, c1):
    """what the conditions read from checkpoint `name` of arm A, or None when it was not read: the rule 1 verdict, the x R2 of the CLS, G1 and S
    of the CLS and of the re-read q, and the items written as values only (the stored q and the re-read q differ in passing the item)"""
    if j is None:
        return None
    fc, fq = j["features"]["cls"], j["features"]["proj"]
    stored = c1["stored_pass"]
    return {"name": name, "full": bool(j["protocol"]["full"]), "rule1": c1["verdict"], "x_r2": float(fc["xy_mlp_held_out_r2"][0]),
            "cls": {"G1": g1_pass(fc["speeds"]), "S": s_pass(fc["speeds"])}, "q": {"G1": g1_pass(fq["speeds"]), "S": s_pass(fq["speeds"])},
            "values_only": {it: bool(stored is not None and stored[it] != c1["reread_pass"][it]) for it in ("G1", "S")}}


def hyp_conditions(fa):
    """the four conditions of one checkpoint as lists of (text, holds, item used)"""
    x, c, q = fa["x_r2"], fa["cls"], fa["q"]
    return {("H-K0a", "prediction"): [("CLS 가 G1 을 넘지 못함", not c["G1"], "G1"), (f"CLS 의 x R2 < {X_R2_BELOW}", _lt(x, X_R2_BELOW), None)],
            ("H-K0a", "refutation"): [(f"CLS 의 x R2 ≥ {X_R2_FROM}", _ge(x, X_R2_FROM), None), ("CLS 가 G1 을 넘음", c["G1"], "G1")],
            ("H-K0b", "prediction"): [(f"CLS 의 x R2 ≥ {X_R2_FROM}", _ge(x, X_R2_FROM), None), ("CLS 가 G1 을 넘음", c["G1"], "G1"), ("CLS 가 S 를 넘음", c["S"], "S"),
                                      ("q 가 G1 을 넘지 못함", not q["G1"], "G1"), ("q 가 S 를 넘지 못함", not q["S"], "S")],
            ("H-K0b", "refutation"): [("CLS 가 G1 을 넘지 못함", not c["G1"], "G1"), ("CLS 가 S 를 넘지 못함", not c["S"], "S")]}


def hyp_status(fa, atoms):
    """'채움', '채우지 못함', '판정할 수 없음' (counts as not met) or '읽지 않음' (counts as not met)"""
    if fa is None:
        return "읽지 않음"
    if not fa["full"] or fa["rule1"] != "pass" or any(it is not None and fa["values_only"][it] for _, _, it in atoms):
        return "판정할 수 없음"
    return "채움" if all(h for _, h, _ in atoms) else "채우지 못함"


def hypotheses(js, cmp_, ctrl):
    """H-K0a and H-K0b of the note, from the checkpoints A0 and A1 (the rule 1 verdicts cmp_ and the rule 2 state ctrl of this table)"""
    facts = {f"A{s}": hyp_facts(f"A{s}", js.get(f"A{s}"), cmp_.get(f"A{s}")) for s in (0, 1)}
    out = {"rule2": ctrl, "rule2_text": RULE2_TEXT[ctrl], "seeds": facts, "thresholds": {"x_r2_below": X_R2_BELOW, "x_r2_from": X_R2_FROM}, "hypotheses": {}}
    for h in ("H-K0a", "H-K0b"):
        res = {}
        for kind in ("prediction", "refutation"):
            res[kind] = {a: (hyp_status(fa, hyp_conditions(fa)[(h, kind)]) if fa is not None else "읽지 않음") for a, fa in facts.items()}
        pred = all(v == "채움" for v in res["prediction"].values())
        ref = all(v == "채움" for v in res["refutation"].values())
        if ctrl in ("fail", "unverified", "partial"):
            verdict, why = "가르지 못함", f"규칙 2: {RULE2_TEXT[ctrl]}"
        elif pred and ref:
            verdict, why = "모순", "예측과 반박이 함께 채워짐 (code 의 오류)"
        elif pred:
            verdict, why = "맞음", None
        elif ref:
            verdict, why = "반박", None
        else:
            verdict, why = "가르지 못함", None
        out["hypotheses"][h] = {**res, "verdict": verdict, "why": why}
    return out


def hypothesis_md(hyp):
    fa = hyp["seeds"]
    L = ["", "## 가설 H-K0a, H-K0b: note 의 '가설을 읽는 방식'", "",
         "A 의 두 seed (A0, A1) 에서 예측과 반박을 각각 본다. 두 seed 모두 예측 조건을 채우면 맞음, 두 seed 모두 반박 조건을 채우면 반박, 그 밖은 가르지 못함이다. "
         "x R2 는 CLS 의 ID-fit xy_mlp held-out R2 의 x 이다. 규칙 1 을 넘지 못한 checkpoint 의 조건과 규칙 4 의 보충으로 값만 적는 항목이 들어간 조건은 "
         "판정할 수 없고 채우지 못한 것으로 센다. 규칙 2 를 넘지 못하면 (확인할 수 없을 때와 대조가 끝나지 않았을 때 포함) 가설도 판정하지 않고 가르지 못함이다.", "",
         f"- H-K0a 예측: CLS 가 G1 을 넘지 못하고 CLS 의 x R2 < {X_R2_BELOW}. 반박: CLS 의 x R2 ≥ {X_R2_FROM} 이고 CLS 가 G1 을 넘음.",
         f"- H-K0b 예측: CLS 의 x R2 ≥ {X_R2_FROM}, CLS 가 G1 과 S 를 넘고 q (다시 읽은 값) 는 G1 과 S 를 넘지 못함 (항목마다). 반박: CLS 가 G1 과 S 를 모두 넘지 못함.", "",
         "| seed | checkpoint 의 규칙 1 | CLS 의 x R2 | CLS G1 | CLS S | q G1 | q S | 값만 적는 항목 |", "|" + "---|" * 8]
    for a in ("A0", "A1"):
        f = fa[a]
        if f is None:
            L.append(f"| {a} | 읽지 않음 | - | - | - | - | - | - |")
            continue
        vo = [it for it in ("G1", "S") if f["values_only"][it]]
        L.append(f"| {a}{'' if f['full'] else ' (test)'} | {f['rule1']} | {fm(f['x_r2'])} | {yn(f['cls']['G1'])} | {yn(f['cls']['S'])} | {yn(f['q']['G1'])} | {yn(f['q']['S'])} | {', '.join(vo) or '-'} |")
    L += ["", f"규칙 2 의 결과: {hyp['rule2_text']}.", "",
          "| 가설 | 예측 (A0 / A1) | 반박 (A0 / A1) | 읽은 결과 | 비고 |", "|---|---|---|---|---|"]
    for h, r in hyp["hypotheses"].items():
        L.append(f"| {h} | {r['prediction']['A0']} / {r['prediction']['A1']} | {r['refutation']['A0']} / {r['refutation']['A1']} | {r['verdict']} | "
                 f"{r['why'] or ('규칙 2: ' + hyp['rule2_text'])} |")
    return L


def report_md(js, cmp_, ctrl, ctrl_vals, places, arms, a, hashes, hyp=None):
    L = ["# K0: projector 앞 encoder 출력의 readout", "",
         "규칙은 `notes/lehami.md` 의 'K0' 절 (판정 규칙 1-5, 규칙 보충 둘, 가설을 읽는 방식) 이다. 값은 `k0_readout.py` 의 출력이고 이 표는 `k0_table.py` 가 만든다. "
         f"G1 은 fast 평균 ≥ {G1_FAST_MEAN} 이고 fast slope ≥ {G1_FAST_SLOPE}, S 는 ID slope ≥ {S_ID_SLOPE} 이다 (점 추정). "
         "속도는 report_lehami.summarize 의 실제 frame 칸 (frame 4-12 의 평균, 단위 속도/초) 이다. ID, slow, fast 의 참값은 2.50, 0.40, 5.25 이다.", "",
         "## 장치와 입력", ""] + device_table(js)
    L += ["", "## 값: checkpoint × feature", "",
          "x R2, y R2 는 ID fit video 의 held-out video 에서 잰 xy_mlp 의 R2, r R2 는 r_ridge 의 R2 이다. "
          "q 는 LH-P 의 projector 출력 (96 차원), LeWM 은 embedding (projector 출력, 192 차원), CLS 는 projector 앞의 encoder 출력 (192 차원) 이다.", ""]
    L += values_table(js)
    L += ["", "## 규칙 1: 다시 읽은 q 와 LH-P 평가 file 의 저장값", "",
          "같은 weights 에서 K0 가 다시 읽은 q (LeWM 은 embedding) 를 저장된 평가 file 과 견준다. 통과 조건은 셋이다. 실제 frame 의 feature array 가 저장된 float16 array 와 "
          f"모든 칸에서 float16 한 칸 안이다. fast 평균, fast slope, ID 평균, ID slope, r_ridge 의 held-out R2, xy_mlp 의 held-out R2 (x, y) 가 저장값과 {a.value_tol:g} 안이다. "
          "GPU 종류가 저장된 평가와 같다" + (" (이번에는 `--allow-gpu-mismatch` 로 건너뜀)" if a.allow_gpu_mismatch else "") + ". "
          "통과하지 못한 checkpoint 는 그 checkpoint 만 자리를 정하지 않고 값만 적는다. LeWM 에도 같게 건다. "
          "저장된 emb_fit 과 다시 읽은 값의 차, slow 평균, xy_ridge 의 R2, xy_cf array 의 차는 한도 없이 적는다.", ""]
    L += rule1_tables(cmp_, a.value_tol)
    L += ["", "## 규칙 2: LeWM 대조", ""]
    if ctrl == "none":
        seen = [n for n in js if n in LEWM_STORED]
        L += ["전체 protocol (fit video 3,000 개, eval video 1,056 개) 로 읽은 LeWM run 이 없다" + (f" (읽은 것: {', '.join(seen)}, 모두 test run)" if seen else "")
              + ". 규칙 2 는 적용하지 않았고 아래 자리는 대조 없이 적었다."]
    else:
        L += ["| run | rule 1 | CLS fast mean | CLS fast slope | CLS ID slope | G1 | S |", "|---|---|---|---|---|---|---|"]
        for n, v in ctrl_vals.items():
            L.append(f"| {n} | {v['rule1']} | {fm(v['fast_mean'])} | {fm(v['fast_slope'])} | {fm(v['id_slope'])} | {yn(v['G1'])} | {yn(v['S'])} |")
        L += ["", {"pass": "세 run 이 규칙 1 을 넘었고 CLS 가 모두 G1 과 S 를 넘었다. CLS readout 을 믿는다.",
                   "fail": "한 run 이상에서 CLS 가 G1 이나 S 를 넘지 못했다. CLS readout 을 믿지 않고 자리를 정하지 않는다 (값만).",
                   "unverified": "LeWM run 하나 이상이 규칙 1 을 넘지 못해 규칙 2 를 확인할 수 없다. 자리를 정하지 않는다 (값만).",
                   "partial": "LeWM 세 run 이 모두 읽히지 않았다. 대조가 끝나지 않아 자리를 적지 않는다."}[ctrl]]
    L += ["", "## 규칙 3-4: checkpoint 별 자리", "",
          "q 는 K0 에서 다시 읽은 값이다. 항목마다 저장된 q 와 다시 읽은 q 의 통과가 같은지 적고, 다르면 그 항목은 자리를 정하지 않는다 (값만).", "",
          "| checkpoint | G1: CLS | G1: q (다시 읽음) | G1: q (저장) | G1: 통과가 같음 | G1 의 자리 | S: CLS | S: q (다시 읽음) | S: q (저장) | S: 통과가 같음 | S 의 자리 |",
          "|" + "---|" * 11]
    yes_no = lambda b: "-" if b is None else ("예" if b else "아니오")  # noqa: E731
    pf = lambda b: "-" if b is None else yn(b)  # noqa: E731
    for n, p in places.items():
        g, t = p["G1"], p["S"]
        L.append(f"| {n} | {yn(g['cls'])} | {yn(g['q'])} | {pf(g['stored_q'])} | {yes_no(g['same_q'])} | {g['text']} | "
                 f"{yn(t['cls'])} | {yn(t['q'])} | {pf(t['stored_q'])} | {yes_no(t['same_q'])} | {t['text']} |")
    L += ["", "## 규칙 5: arm 별 자리", "", "| arm | G1 | S |", "|---|---|---|"]
    for arm in "ABC":
        L.append(f"| {arm} | {arms[f'{arm}:G1']['text']} | {arms[f'{arm}:S']['text']} |")
    if hyp is not None:
        L += hypothesis_md(hyp)
    L += ["", "## 설정", "",
          f"- 한도: 실제 frame 값 넷, r_ridge 와 xy_mlp 의 held-out R2 는 {a.value_tol:g}, feature array 는 float16 {F16_STEPS} 칸.",
          f"- DINO-WM 의 실제 frame mask: `{a.dinowm}`.",
          "- 자리 (규칙 4): CLS 만 넘으면 projector 와 q 쪽, 둘 다 못 넘으면 encoder 쪽, 둘 다 넘으면 찾을 실패 없음, q 만 넘으면 정하지 않음. q 는 K0 에서 다시 읽은 값이다.",
          "- 가설 H-K0a, H-K0b 는 위의 가설 절에서 note 의 '가설을 읽는 방식' 에 따라 읽는다.",
          "- 입력 file 의 sha256 은 k0_report.json 에 있다.", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--k0", required=True, help="folder with k0_<NAME>.json (and .npz) of k0_readout.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stored", nargs="*", default=[], help="NAME=<stored LH-P eval npz> (default: runs/lehami_phyworld/arm<A>_s<seed>/eval_step<step>/..., LeWM: results/lewm_phyworld/...)")
    ap.add_argument("--value-tol", type=float, default=VALUE_TOL)
    ap.add_argument("--allow-gpu-mismatch", action="store_true", help="do not require the GPU kind of the stored evaluation")
    ap.add_argument("--dinowm", default=str(C.ROOT / "results" / "phyworld" / "main" / "eval_step60000.npz"))
    a = ap.parse_args()
    k0 = Path(a.k0)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    found = {p.stem[3:]: json.loads(p.read_text()) for p in sorted(k0.glob("k0_*.json"))}
    assert found, f"no k0_<NAME>.json in {k0}"
    names = [n for n in ORDER if n in found] + sorted(n for n in found if n not in ORDER)
    js = {n: found[n] for n in names}
    override = dict(s.split("=", 1) for s in a.stored)
    D = MR.analyse(a.dinowm)
    ins_all = D["ok"]["real"]
    cmp_, ctrl, ctrl_vals, places, arms = build(js, k0, override, ins_all, a.value_tol, a.allow_gpu_mismatch)
    hashes = {"k0_table.py": C.sha256_of(Path(__file__)), "report_lehami.py": C.sha256_of(C.HERE / "report_lehami.py"),
              **{f"k0_{n}.json": C.sha256_of(k0 / f"k0_{n}.json") for n in names}}
    hyp = hypotheses(js, cmp_, ctrl)
    md = report_md(js, cmp_, ctrl, ctrl_vals, places, arms, a, hashes, hyp)
    (out / "k0_report.md").write_text(md)
    R = {"thresholds": {"G1_fast_mean": G1_FAST_MEAN, "G1_fast_slope": G1_FAST_SLOPE, "S_id_slope": S_ID_SLOPE},
         "rule1_limits": {"value_tol": a.value_tol, "float16_steps": F16_STEPS, "allow_gpu_mismatch": a.allow_gpu_mismatch}, "dinowm": a.dinowm, "sha256": hashes,
         "k0": {n: {"features": {f: j["features"][f] for f in FEATS}, "gpu": j["gpu"], "host": j["host"], "protocol": j["protocol"]} for n, j in js.items()},
         "rule1": cmp_, "rule2": {"status": ctrl, "runs": ctrl_vals}, "places": places, "arms": arms, "hypotheses": hyp}
    (out / "k0_report.json").write_text(json.dumps(R, indent=1, default=float))
    print(md)


if __name__ == "__main__":
    main()
