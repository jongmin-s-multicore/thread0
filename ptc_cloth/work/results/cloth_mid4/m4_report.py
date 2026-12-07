"""cloth mid4: report of PT-C-mid4 against DINO-WM mid4 (design results/lab/design/20261206_cloth_mid4_ptc/design.md, e28e65c2: 5, 6, 7, 13, 14; Coder 2026-12-06).
numpy, CPU. Values and marks only; the verdict sentences are the Designer's.

Inputs: runs/cloth_mid4/eval/PTC_s0_e<26..30>.npz (m4_eval.py = lc6p_eval), runs/cloth_mid4/eval/dino_mid4.npz/.json (m4_dino_eval.py), the shared decoder's reading
  of the real tokens runs/lc6_patch/stage0/vread.npz (px_pair, the tool value P_EncDec), counts.npz (Real cloth pixels, names), runs/cloth_mid4/stage1/status.json
  (PT-C "학습 발산"), the training config (card), and for the narrative the nine-size rows (runs/lc6_patch/eval/PTC_s0_e*.npz, runs/lc6_patch/stage0/dino_c4.npz).
Steps 4..12 (model frames after the real frames 0..3). Sums over episodes and steps; bootstrap weights W (draws x episodes) are multinomial counts.
  P_roll = Sw(roll) / Sw(real), P_1 = Sw(one) / Sw(real), P_EncDec = Sw(px_pair) / Sw(real)   (shared decoder; own decoder for V-bridge-D: recon_own)
  e = |ln(P_roll / P_EncDec)|;  E1 = mean over episodes of nanmean(z1[i, 4:13]) / nanmean(copy[i, 4:13]) (results/lab/size_law/n3_stats.py with steps 4..12),
      z1 and copy in the PT-C-mid4 standardized space (PT-C: lc6p_eval's z1 with the mid4 statistics; DINO-WM: z1_std)
  R = (1/n) sum over episodes of the steps' Real pixels; d = |ln(R_s / R_edge)|, edge set nine/a060 (small side), nine/a160 (large side)
  g = ln(P / P_EncDec) on the small side, -ln(P / P_EncDec) on the large side; u = g / d; u_rel = (g(s) - g(edge)) / d
Bootstrap (design 5, 14.2): for every out-of-range size a new default_rng(0) draws 10,000 rows of W for the out-of-range set first, then for its edge set; d is
  computed in every draw; the same W for all twelve run-checkpoints (seven DINO-WM, five PT-C). 95 % percentile intervals. In-range quantities: point values.
Rows: PT-C-mid4 = the mean of its five checkpoints (draw by draw); DINO-WM mid4: seed value = the mean of the seed's checkpoints (s1 has one, design 14.1), the base
  value = the mean of the seed values of the seeds that pass the gate; the smallest and largest seed values are written.
Gate (6.1, per run-checkpoint, the five in-range sets): G1 P_EncDec in 0.90-1.10 on all five; G2 e <= 0.10 on a080, ind, a125 and <= 0.20 on a060, a160; G3 E1 <= 0.80
  on all five. PT-C passes with >= 4 of 5 checkpoints; a DINO-WM seed is used when all its checkpoints pass; fewer than 2 seeds -> the base row does not pass.
V-read-D: an out-of-range set is read only when its P_EncDec is in 0.90-1.10 (else "읽지 않음 (V-read-D)", 13.1).
Marks (6.2, rollout u; the same table for the one-step u as narrative): D_s = u_s(base) - u_s(PT-C):
  "PT-C 가 덜 당긴다"  D_s >= 0.10, low end > 0, PT-C's u below every used seed value
  "PT-C 가 더 당긴다"  D_s <= -0.10, high end < 0, PT-C's u above every used seed value
  "다르지 않다"        |D_s| < 0.05 and PT-C's u between the smallest and largest seed value
  "가르지 못함"        otherwise. Not given (values only) when PT-C or the base row fails the gate or PT-C diverged (13.2-13.4).
Class (6.1 note, 14): from the run-checkpoints' point u (base: every checkpoint of the used seeds): all <= 1/3 kept, all in (1/3, 2/3) partial, all >= 2/3 clamped,
  else 가를 수 없음 (negative u counts on the kept side). Not given when marks are not given.
H-mid4 (6.3, 13): 참 when 2.48 and 0.26 are both "덜 당긴다"; 거짓 when both are "다르지 않다" or "더 당긴다"; else 가르지 못함 ("한쪽만 (size)" when one of them is
  "덜 당긴다"; "(V-read-D)" when one of them is not read; the gate and divergence reasons of 13.2-13.4).
Narrative: g_roll(k), g_one(k) per step (2.48, 0.26, 4.2, 0.10); e and E1 of the in-range sets; E1 of the out-of-range sets; ln(E1_PT-C / E1_base) in range (1.00
  apart); u and u_rel of every size; the nine-size rows' g and u (same sets and d) at 2.48 and 0.26.
Checks: V-complete, V-card (PT-C training, PT-C evaluation and DINO-WM evaluation on one card kind), V-bridge-D (DINO-WM own vs shared decoder at 2.48, 0.26:
  |u_own - u_shared| <= 0.10 and the same class, per base value), V-pred and V-list from dino_mid4.json, inputs unchanged during the run.
usage: python results/cloth_mid4/m4_report.py --out runs/cloth_mid4/report [--eval runs/cloth_mid4/eval]
Outputs (never overwritten): <out>/m4_values.json, <out>/m4_tables.md.
"""
import argparse
import glob
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("LP_ROOT") or os.environ.get("DINO_WORK") or HERE.parents[1])
STEPS = list(range(4, 13))
DRAWS = 10000
IN = ["nine/a060", "nine/a080", "nine/ind", "nine/a125", "nine/a160"]
G2_TOL = {"nine/a060": 0.20, "nine/a080": 0.10, "nine/ind": 0.10, "nine/a125": 0.10, "nine/a160": 0.20}
OOR = {"nine/a040": ("small", "0.40"), "nine/a026": ("small", "0.26"), "ln1/a010": ("small", "0.10"),
       "nine/a200": ("large", "2.00"), "nine/a248": ("large", "2.48"), "pr420/a420": ("large", "4.2")}
EDGE = {"small": "nine/a060", "large": "nine/a160"}
H_SETS = ("nine/a248", "nine/a026")
STEP_SETS = ("nine/a248", "nine/a026", "pr420/a420", "ln1/a010")
KS = (26, 27, 28, 29, 30)
LESS, MORE, SAME, UNDEC = "PT-C 가 덜 당긴다", "PT-C 가 더 당긴다", "다르지 않다", "가르지 못함"
NOREAD = "읽지 않음 (V-read-D)"


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def fl(x):
    if x is None:
        return None
    x = float(x)
    return x if np.isfinite(x) else None


def band(v):
    v = np.asarray(v, np.float64)
    d = v[1:][np.isfinite(v[1:])]
    lo, hi = np.percentile(d, [2.5, 97.5]) if len(d) else (np.nan, np.nan)
    return {"value": fl(v[0]), "lo": fl(lo), "hi": fl(hi), "nan_draws": int(len(v) - 1 - len(d))}


def ln(x):
    x = np.asarray(x, np.float64)
    with np.errstate(all="ignore"):
        return np.where(np.isfinite(x) & (x > 0), np.log(np.where(x > 0, x, 1.0)), np.nan)


def div(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    with np.errstate(all="ignore"):
        return np.where(np.isfinite(a) & np.isfinite(b) & (b != 0), a / np.where(b != 0, b, 1.0), np.nan)


def sw(W, x):
    x = np.asarray(x, np.float64)[:, STEPS]
    if not np.isfinite(x).all():
        return np.full(W.shape[0], np.nan)
    return (W @ x).sum(1)


def weights_pair(n_s, n_e, draws=DRAWS):
    """design 14.2: a new default_rng(0); the out-of-range set's draws first, then the edge set's; row 0 is the point value (ones)"""
    rng = np.random.default_rng(0)
    Ws, We = np.ones((draws + 1, n_s)), np.ones((draws + 1, n_e))
    Ws[1:] = rng.multinomial(n_s, np.full(n_s, 1.0 / n_s), size=draws)
    We[1:] = rng.multinomial(n_e, np.full(n_e, 1.0 / n_e), size=draws)
    return Ws, We


def e1_of(z1, cp, W=None):
    with np.errstate(all="ignore"):
        e = np.nanmean(np.asarray(z1, np.float64)[:, STEPS], 1) / np.nanmean(np.asarray(cp, np.float64)[:, STEPS], 1)
    if not np.isfinite(e).all():
        return np.nan if W is None else np.full(W.shape[0], np.nan)
    return float(e.mean()) if W is None else (W @ e) / W.sum(1)


def cls(us):
    us = [u for u in us if u is not None]
    if not us or any(not np.isfinite(u) for u in us):
        return "가를 수 없음"
    if all(u <= 1 / 3 for u in us):
        return "kept"
    if all(1 / 3 < u < 2 / 3 for u in us):
        return "partial"
    if all(u >= 2 / 3 for u in us):
        return "clamped"
    return "가를 수 없음"


class Data:
    """per run-checkpoint (label) and set: roll, one, z1, copy arrays (n, 13); the tool's recon (px_pair) and real per set"""

    def __init__(self, eval_dir, vread, counts):
        self.real = {k: np.asarray(counts[f"px/{k}"], np.float64) for k in list(IN) + list(OOR)}
        self.names = {k: [str(x) for x in counts[f"names/{k}"]] for k in self.real}
        self.recon = {k: np.asarray(vread[f"px_pair/{k}"], np.float64) for k in self.real}
        self.rows, self.meta = {}, {}
        for k in KS:
            p = Path(eval_dir) / f"PTC_s0_e{k}.npz"
            if not p.exists():
                continue
            z = np.load(p, allow_pickle=False)
            lab = f"PTC_e{k}"
            self.meta[lab] = json.loads(str(z["meta"]))
            self.rows[lab] = {s: {"roll": z[f"px/roll/{s}"], "one": z[f"px/one/{s}"], "z1": z[f"z1/{s}"], "copy": z[f"z1/copy/{s}"]} for s in self.real}
        dz = np.load(Path(eval_dir) / "dino_mid4.npz", allow_pickle=False)
        self.dmeta = json.load(open(Path(eval_dir) / "dino_mid4.json"))
        self.dlabs = list(self.dmeta["models"])
        for lab in self.dlabs:
            self.rows[lab] = {s: {"roll": dz[f"px/roll_shared/{lab}/{s}"], "one": dz[f"px/one_shared/{lab}/{s}"], "z1": dz[f"z1_std/{lab}/{s}"],
                                  "copy": dz[f"z1_std/copy/{s}"], "roll_own": dz[f"px/roll_own/{lab}/{s}"], "recon_own": dz[f"px/recon_own/{lab}/{s}"]}
                              for s in self.real}
            for s in self.real:
                assert [str(x) for x in dz[f"names/{s}"]] == self.names[s], f"{lab} {s}: episode names differ from counts.npz"
                assert np.array_equal(np.asarray(dz[f"px/real/{s}"], np.float64), self.real[s]), f"{s}: Real pixels differ"


def complete(D, ptc_div):
    bad = []
    labs = ([] if ptc_div else [f"PTC_e{k}" for k in KS]) + D.dlabs
    for lab in labs:
        if lab not in D.rows:
            bad.append(f"{lab}: missing")
            continue
        for s in D.real:
            n = len(D.names[s])
            for q in ("roll", "one", "z1", "copy"):
                x = np.asarray(D.rows[lab][s][q], np.float64)
                if x.shape != (n, 13) or not np.isfinite(x[:, STEPS]).all():
                    bad.append(f"{lab} {s} {q}")
    return {"passed": not bad, "not_complete": bad}


def in_range(D, lab):
    """point values of the gate quantities of one run-checkpoint"""
    W1 = lambda s: np.ones((1, len(D.names[s])))
    out = {}
    for s in IN:
        r = D.rows[lab][s]
        PE = div(sw(W1(s), D.recon[s]), sw(W1(s), D.real[s]))[0]
        P = div(sw(W1(s), r["roll"]), sw(W1(s), D.real[s]))[0]
        P1 = div(sw(W1(s), r["one"]), sw(W1(s), D.real[s]))[0]
        out[s] = {"P_EncDec": fl(PE), "P_roll": fl(P), "P_1": fl(P1), "e": fl(abs(ln(div(P, PE)))), "E1": fl(e1_of(r["z1"], r["copy"]))}
    g1 = all(v["P_EncDec"] is not None and 0.90 <= v["P_EncDec"] <= 1.10 for v in out.values())
    g2 = all(v["e"] is not None and v["e"] <= G2_TOL[s] for s, v in out.items())
    g3 = all(v["E1"] is not None and v["E1"] <= 0.80 for v in out.values())
    return {"sets": out, "G1": g1, "G2": g2, "G3": g3, "passes": bool(g1 and g2 and g3)}


def oor_draws(D, s, labs, own=False):
    """per label: draws of g_roll, g_one, u_roll, u_one, u_rel (roll), E1 for an out-of-range set, with the design 14.2 draws; also d"""
    side, _ = OOR[s]
    e = EDGE[side]
    sgn = 1.0 if side == "small" else -1.0
    Ws, We = weights_pair(len(D.names[s]), len(D.names[e]))
    Rs = div(sw(Ws, D.real[s]), Ws.sum(1))
    Re = div(sw(We, D.real[e]), We.sum(1))
    d = np.abs(ln(div(Rs, Re)))
    out = {"d": d}
    for lab in labs:
        r, re_ = D.rows[lab][s], D.rows[lab][e]
        rec_s = r["recon_own"] if own else D.recon[s]
        rec_e = re_["recon_own"] if own else D.recon[e]
        roll_s = r["roll_own"] if own else r["roll"]
        roll_e = re_["roll_own"] if own else re_["roll"]
        PE_s, PE_e = div(sw(Ws, rec_s), sw(Ws, D.real[s])), div(sw(We, rec_e), sw(We, D.real[e]))
        g = sgn * ln(div(div(sw(Ws, roll_s), sw(Ws, D.real[s])), PE_s))
        g_e = sgn * ln(div(div(sw(We, roll_e), sw(We, D.real[e])), PE_e))
        rec = {"g_roll": g, "u_roll": div(g, d), "u_rel": div(g - g_e, d)}
        if not own:
            g1 = sgn * ln(div(div(sw(Ws, r["one"]), sw(Ws, D.real[s])), PE_s))
            rec.update(g_one=g1, u_one=div(g1, d), E1=e1_of(r["z1"], r["copy"], Ws), PE=PE_s)
        out[lab] = rec
    return out


def step_g(D, s, lab):
    side, _ = OOR[s]
    sgn = 1.0 if side == "small" else -1.0
    r = D.rows[lab][s]
    out = {}
    for q in ("roll", "one"):
        with np.errstate(all="ignore"):
            out[q] = [fl(sgn * np.log(np.asarray(r[q], np.float64)[:, k].sum() / D.recon[s][:, k].sum())) for k in STEPS]
    return out


def mark(D_b, u_ptc, seed_vals):
    v, lo, hi = D_b["value"], D_b["lo"], D_b["hi"]
    if None in (v, lo, hi, u_ptc) or not seed_vals:
        return UNDEC
    if v >= 0.10 and lo > 0 and all(u_ptc < x for x in seed_vals):
        return LESS
    if v <= -0.10 and hi < 0 and all(u_ptc > x for x in seed_vals):
        return MORE
    if abs(v) < 0.05 and min(seed_vals) <= u_ptc <= max(seed_vals):
        return SAME
    return UNDEC


def h_mid4(marks, reason):
    if reason:
        return f"가르지 못함 ({reason})"
    a, b = marks["nine/a248"], marks["nine/a026"]
    one_side = [OOR[s][1] for s in H_SETS if marks[s] == LESS]
    if NOREAD in (a, b):
        extra = f", 한쪽만 ({one_side[0]} 배)" if len(one_side) == 1 else ""
        return f"가르지 못함 (V-read-D){extra}"
    if a == LESS and b == LESS:
        return "참"
    if a in (SAME, MORE) and b in (SAME, MORE):
        return "거짓"
    if len(one_side) == 1:
        return f"가르지 못함, 한쪽만 ({one_side[0]} 배)"
    return "가르지 못함"


def build(D, ptc_div, status_path):
    ptc_labs = [] if ptc_div else [f"PTC_e{k}" for k in KS if f"PTC_e{k}" in D.rows]
    gate = {lab: in_range(D, lab) for lab in ptc_labs + D.dlabs}
    ptc_pass = (not ptc_div) and sum(gate[l]["passes"] for l in ptc_labs) >= 4
    seeds = sorted({int(l.split("_s")[1][0]) for l in D.dlabs})
    seed_labs = {s: [l for l in D.dlabs if l.startswith(f"mid4_s{s}_")] for s in seeds}
    used = [s for s in seeds if all(gate[l]["passes"] for l in seed_labs[s])]
    base_pass = len(used) >= 2
    reason = None
    if ptc_div:
        reason = "학습 발산"
    elif not ptc_pass:
        reason = "PT-C 가 범위 안 gate 를 넘지 못함"
    elif not base_pass:
        reason = "기준 행이 범위 안 gate 를 넘지 못함"
    base_seeds = used if base_pass else seeds          # 13.3: the narrative E1 uses all seeds when the base fails
    # in-range narrative: E1 per row
    def row_in(labs):
        return {s: {q: fl(np.mean([gate[l]["sets"][s][q] for l in labs])) for q in ("e", "E1", "P_roll", "P_1")} for s in IN} if labs else None
    base_in = {s: {q: fl(np.mean([np.mean([gate[l]["sets"][s][q] for l in seed_labs[sd]]) for sd in base_seeds])) for q in ("e", "E1", "P_roll", "P_1")} for s in IN}
    ptc_in = row_in(ptc_labs)
    ln_e1 = {s: fl(np.log(ptc_in[s]["E1"] / base_in[s]["E1"])) if ptc_in and ptc_in[s]["E1"] and base_in[s]["E1"] else None for s in IN}
    sizes, marks, marks_one, classes = {}, {}, {}, {"PT-C-mid4": {}, "DINO-WM mid4": {}}
    for s, (side, name) in OOR.items():
        dr = oor_draws(D, s, ptc_labs + D.dlabs)
        vread_ok = all(0.90 <= x <= 1.10 for x in [float(dr[D.dlabs[0]]["PE"][0])])
        rec = {"size": name, "side": side, "edge": EDGE[side], "d": band(dr["d"]), "P_EncDec": fl(dr[D.dlabs[0]]["PE"][0]), "V-read-D": vread_ok}
        seed_v = {}
        for q in ("u_roll", "u_one", "u_rel", "g_roll", "g_one", "E1"):
            sv = {sd: np.mean([dr[l][q] for l in seed_labs[sd]], 0) for sd in seeds}
            seed_v[q] = sv
            base = np.mean([sv[sd] for sd in base_seeds], 0)
            row = {"DINO-WM mid4": band(base), "DINO-WM seeds": {sd: band(sv[sd]) for sd in seeds},
                   "DINO-WM run-checkpoints": {l: fl(dr[l][q][0]) for l in D.dlabs}}
            if ptc_labs:
                pt = np.mean([dr[l][q] for l in ptc_labs], 0)
                row["PT-C-mid4"] = band(pt)
                row["PT-C run-checkpoints"] = {l: fl(dr[l][q][0]) for l in ptc_labs}
                if q in ("u_roll", "u_one", "u_rel"):
                    row["D"] = band(base - pt)
            rec[q] = row
        rec["seed_values_used"] = {q: [fl(seed_v[q][sd][0]) for sd in base_seeds] for q in ("u_roll", "u_one")}
        if s in STEP_SETS:
            rec["g_by_step"] = {"steps": STEPS, **{l: step_g(D, s, l) for l in ptc_labs + D.dlabs}}
        sizes[s] = rec
        if reason:
            marks[s] = marks_one[s] = None
            continue
        if not vread_ok:
            marks[s] = marks_one[s] = NOREAD
            continue
        marks[s] = mark(rec["u_roll"]["D"], rec["u_roll"]["PT-C-mid4"]["value"], rec["seed_values_used"]["u_roll"])
        marks_one[s] = mark(rec["u_one"]["D"], rec["u_one"]["PT-C-mid4"]["value"], rec["seed_values_used"]["u_one"])
        classes["PT-C-mid4"][s] = cls(list(rec["u_roll"]["PT-C run-checkpoints"].values()))
        classes["DINO-WM mid4"][s] = cls([rec["u_roll"]["DINO-WM run-checkpoints"][l] for sd in base_seeds for l in seed_labs[sd]])
    if reason:
        H = h_mid4(None, reason)
        classes = None
    else:
        H = h_mid4(marks, None)
    clear = (H == "참") and all(marks[s] != MORE for s in OOR if s not in H_SETS)
    bridge = {}
    if True:
        for s in H_SETS:
            own = oor_draws(D, s, D.dlabs, own=True)
            shared = oor_draws(D, s, D.dlabs)
            bo = float(np.mean([np.mean([own[l]["u_roll"][0] for l in seed_labs[sd]]) for sd in base_seeds]))
            bs = float(np.mean([np.mean([shared[l]["u_roll"][0] for l in seed_labs[sd]]) for sd in base_seeds]))
            co = cls([own[l]["u_roll"][0] for sd in base_seeds for l in seed_labs[sd]])
            cs = cls([shared[l]["u_roll"][0] for sd in base_seeds for l in seed_labs[sd]])
            bridge[s] = {"u_own": fl(bo), "u_shared": fl(bs), "class_own": co, "class_shared": cs, "passed": bool(abs(bo - bs) <= 0.10 and co == cs)}
    return {"gate": gate, "ptc_pass": ptc_pass, "ptc_passes_count": sum(gate[l]["passes"] for l in ptc_labs), "seeds": seeds, "seeds_used": used,
            "base_pass": base_pass, "reason_no_marks": reason, "sizes": sizes, "marks": marks, "marks_one_step": marks_one, "classes": classes, "H-mid4": H,
            "clear_improvement_words_allowed": bool(clear), "in_range_rows": {"PT-C-mid4": ptc_in, "DINO-WM mid4": base_in, "ln_E1_PTC_over_base": ln_e1,
                                                                                "base_seeds": base_seeds,
                                                                                "base_note": None if base_pass else "gate 를 넘지 못한 seed 를 넣음"},
            "V-bridge-D": bridge, "label": "seed 하나 (예비)", "ptc_status_file": str(status_path)}


def nine_size_rows(D, lc6p_eval, dino_c4):
    """narrative: the nine-size rows (PT-C seed 0 of LC6-patch, DINO-WM all9-lr) at 2.48 and 0.26, read the same way (shared decoder, same sets and d)"""
    out = {}
    rows = {}
    files = sorted(glob.glob(str(Path(lc6p_eval) / "PTC_s0_e*.npz")))
    if files:
        rows["PT-C all9 seed 0"] = []
        for f in files:
            z = np.load(f, allow_pickle=False)
            rows["PT-C all9 seed 0"].append({s: z[f"px/roll/{s}"] for s in list(H_SETS) + list(EDGE.values())})
    if Path(dino_c4).exists():
        z = np.load(dino_c4, allow_pickle=False)
        labs = sorted({k.split("/")[2] for k in z.files if k.startswith("px/roll_shared/")})
        rows["DINO-WM all9-lr"] = [{s: z[f"px/roll_shared/{l}/{s}"] for s in list(H_SETS) + list(EDGE.values())} for l in labs]
    for name, rcs in rows.items():
        out[name] = {}
        for s in H_SETS:
            side = OOR[s][0]
            e = EDGE[side]
            sgn = 1.0 if side == "small" else -1.0
            one = lambda x: np.asarray(x, np.float64)[:, STEPS].sum()
            d = abs(np.log(D.real[s][:, STEPS].sum(1).mean() / D.real[e][:, STEPS].sum(1).mean()))
            gs = [sgn * np.log(one(rc[s]) / one(D.recon[s])) for rc in rcs]
            out[name][s] = {"g_roll": fl(np.mean(gs)), "u_roll_mid4_d": fl(np.mean(gs) / d), "run_checkpoints": len(rcs)}
    return out


def tables(V):
    L = [f"# cloth mid4: PT-C-mid4 against DINO-WM mid4 ({V['label']})", "", f"H-mid4: **{V['H-mid4']}**", ""]
    L += ["## Gate", "", "| run-checkpoint | G1 | G2 | G3 | passes |", "|---|---|---|---|---|"]
    for l, g in V["gate"].items():
        L.append(f"| {l} | {g['G1']} | {g['G2']} | {g['G3']} | {g['passes']} |")
    L += ["", f"PT-C passes: {V['ptc_pass']} ({V['ptc_passes_count']} of 5). DINO-WM seeds used: {V['seeds_used']}.", ""]
    L += ["## Out-of-range sizes (rollout u)", "", "| size | d | PT-C-mid4 u | DINO-WM mid4 u | D | mark | one-step mark |", "|---|---|---|---|---|---|---|"]
    f = lambda b: "–" if b is None or b.get("value") is None else f"{b['value']:.3f} [{b['lo']:.3f}, {b['hi']:.3f}]"
    for s, r in V["sizes"].items():
        L.append(f"| {r['size']} | {f(r['d'])} | {f(r['u_roll'].get('PT-C-mid4'))} | {f(r['u_roll']['DINO-WM mid4'])} | {f(r['u_roll'].get('D'))} | "
                 f"{V['marks'][s] or '–'} | {V['marks_one_step'][s] or '–'} |")
    L += ["", "## In range", "", "| set | PT-C e | PT-C E1 | DINO-WM e | DINO-WM E1 | ln(E1 PT-C / E1 DINO-WM) |", "|---|---|---|---|---|---|"]
    ir = V["in_range_rows"]
    g = lambda x: "–" if x is None else f"{x:.3f}"
    for s in IN:
        p = ir["PT-C-mid4"][s] if ir["PT-C-mid4"] else {"e": None, "E1": None}
        b = ir["DINO-WM mid4"][s]
        L.append(f"| {s} | {g(p['e'])} | {g(p['E1'])} | {g(b['e'])} | {g(b['E1'])} | {g(ir['ln_E1_PTC_over_base'][s])} |")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    ap.add_argument("--out", required=True)
    ap.add_argument("--eval", default=str(ROOT / "runs" / "cloth_mid4" / "eval"))
    ap.add_argument("--vread", default=str(ROOT / "runs" / "lc6_patch" / "stage0" / "vread.npz"))
    ap.add_argument("--counts", default=str(ROOT / "runs" / "lehami_cloth" / "prep" / "counts.npz"))
    ap.add_argument("--status", default=str(ROOT / "runs" / "cloth_mid4" / "stage1" / "status.json"))
    ap.add_argument("--train_config", default=str(ROOT / "train_runs" / "cloth_mid4" / "PTC_s0" / "config.json"))
    ap.add_argument("--lc6p_eval", default=str(ROOT / "runs" / "lc6_patch" / "eval"))
    ap.add_argument("--dino_c4", default=str(ROOT / "runs" / "lc6_patch" / "stage0" / "dino_c4.npz"))
    a = ap.parse_args(argv)
    out = Path(a.out)
    for f in ("m4_values.json", "m4_tables.md"):
        if (out / f).exists():
            raise SystemExit(f"{out / f} exists: never overwritten")
    t0 = time.time()
    ins = sorted(glob.glob(str(Path(a.eval) / "*.npz"))) + sorted(glob.glob(str(Path(a.eval) / "*.json"))) + [a.vread, a.counts]
    before = {p: sha256(p) for p in ins if os.path.exists(p)}
    ptc_div = Path(a.status).exists() and "PTC_s0" in json.load(open(a.status)).get("diverged", [])
    D = Data(a.eval, np.load(a.vread, allow_pickle=False), np.load(a.counts, allow_pickle=False))
    V = build(D, ptc_div, a.status)
    V["V-complete"] = complete(D, ptc_div)
    cards = {"PT-C training": json.load(open(a.train_config))["device"].get("gpu") if Path(a.train_config).exists() else None,
             "PT-C evaluation": sorted({m["device"].get("gpu") for m in D.meta.values()}), "DINO-WM evaluation": D.dmeta["device"].get("gpu")}
    kinds = {cards["PT-C training"], cards["DINO-WM evaluation"], *cards["PT-C evaluation"]} - {None}
    V["V-card"] = {"cards": cards, "passed": len(kinds) == 1}
    V["V-pred"] = D.dmeta["checks"].get("V-pred")
    V["V-list_s2_epoch14"] = D.dmeta.get("V-list_s2_epoch14")
    V["nine_size_rows"] = nine_size_rows(D, a.lc6p_eval, a.dino_c4)
    V["design"] = "results/lab/design/20261206_cloth_mid4_ptc/design.md (e28e65c2)"
    V["inputs_sha256"] = before
    V["inputs_unchanged"] = all(sha256(p) == h for p, h in before.items())
    V["code_sha256"] = sha256(__file__)
    V["seconds"] = round(time.time() - t0, 1)
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "m4_values.json.tmp"
    tmp.write_text(json.dumps(V, indent=1, ensure_ascii=False, default=str))
    os.replace(tmp, out / "m4_values.json")
    (out / "m4_tables.md").write_text(tables(V))
    print(f"wrote {out / 'm4_values.json'} and m4_tables.md", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
