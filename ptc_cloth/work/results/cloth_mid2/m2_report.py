"""cloth mid2 report: Part 3 of the cloth mid4 follow-up (design results/lab/design/20261207_cloth_mid4_followup/design.md 17.4, 17.5, 18.3; Lab 2026-12-07; Coder).
numpy, CPU. Narrative only: no verdict.

Quantities are those of the passed results/cloth_mid4/m4_report.py (imported unchanged): P, P_EncDec, e, E1, R, d, g, u, u_rel, the gate, the band, sw / div / ln.
Part A, inside mid2 (17.4): the module tables of m4_report are set to mid2's before its functions are used:
  IN = nine/a080, nine/ind, nine/a125; G2 tolerance 0.20 on a080 and a125 (the edge sizes), 0.10 on ind; EDGE small nine/a080, large nine/a125;
  OOR = nine/a060 (0.60), nine/a040, nine/a026, ln1/a010 (small side), nine/a160 (1.60), nine/a200, nine/a248, pr420/a420 (large side).
  Rows: C-mid2 = the mean of runs/cloth_mid2/eval/PTC_s0_e26..30.npz (draw by draw; gate: >= 4 of 5 pass), B-mid2 = the mean of dino_mid2.npz's mid2_s0_e14 and
  mid2_s0_e15 (z1_std, the shared decoder's px; gate: both pass). m4_report.oor_draws gives the draws (13.1: per size a new default_rng(0), the out-of-range set
  first, then the edge set; the same rows for both). D2_s = u_s(B-mid2) - u_s(C-mid2) with its band; the 6.2 mark's names (17.4: one base seed, so no seed-range
  condition): "PT-C 가 덜 당긴다" D >= 0.10 and low end > 0, "PT-C 가 더 당긴다" D <= -0.10 and high end < 0, "다르지 않다" |D| < 0.05, else "가르지 못함";
  rollout (and one step beside). A row that fails the gate gets values only (no mark). V-read-D: a set with P_EncDec outside 0.90-1.10 is left out.
Part B, across 9 -> 4 -> 2 (17.5, 18.3): Δg_s = g_s(DINO-WM row) - g_s(PT-C row), g = ln(P / P_EncDec) on the small side and -ln(P / P_EncDec) on the large side.
  Conditions and rows:
    nine  DINO-WM all9-lr (runs/lc6_patch/stage0/dino_c4.npz px/{roll,one}_shared/all9lr_s{1,2}_e26..30: seed value = mean of the seed's five, row = mean of the
          two seed values), PT-C LC6-patch seed 0 (runs/lc6_patch/eval/PTC_s0_e26..30.npz)
    four  the mid4 base B (runs/cloth_mid4/eval/dino_mid4.npz: seeds 1-3 = mid4_s1_e15; mid4_s2_e14, mid4_s2_e15; mid4_s3_e14, mid4_s3_e15), C seed 0
          (runs/cloth_mid4/eval/PTC_s0_e26..30.npz); C seeds 1, 2 beside when their files are there
    two   B-mid2 (one seed, two checkpoints), C-mid2
  Sizes: 0.10 and 4.2 in all three conditions; 0.40, 0.26, 2.00, 2.48 in four and two; 0.60, 1.60 in two.
  Bands (18.3): for every condition, size and quantity (rollout, one step) a new default_rng(0) draws 10,000 multinomial weight rows over the out-of-range set's
  episodes only (no edge set); row 0 is the point value; the same weights for both rows of the condition; 95 % percentile band of every draw's Δg.
  Sentences (17.5, decided before the values), per size with all three conditions and per quantity:
    the sign of Δg changes between conditions -> "Δg 의 부호가 조건 사이에서 바뀐다" first;
    nine < four < two and low(two) > high(nine) -> "학습 크기를 좁힐수록 PT-C 와 DINO-WM 의 차가 크다 (서술, 조건마다 seed 하나, 세 점)";
    nine > four > two and high(two) < low(nine) -> "학습 크기를 좁힐수록 차가 작다 (서술, 조건마다 seed 하나, 세 점)";
    else "차의 순서가 크기를 좁힌 차례와 같지 않다" (not monotone) or "구간이 겹친다" (monotone, bands too close).
  Clues written with it (17.5 and the Coder's records): the training paths, precision, steps and cards of the rows.
Checks: V-complete (every row's files and sets), V-card (C-mid2 and B-mid2 evaluations on an RTX 3090 Ti; training cards listed), V-read-D, the inputs unchanged.
usage: python results/cloth_mid2/m2_report.py --out runs/cloth_mid2/report
Outputs (never overwritten): <out>/m2_values.json, <out>/m2_tables.md.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("LP_ROOT") or os.environ.get("DINO_WORK") or HERE.parents[1])
sys.path.insert(0, str(ROOT / "results" / "cloth_mid4"))
import m4_report as R  # noqa: E402

KS = (26, 27, 28, 29, 30)
IN2 = ["nine/a080", "nine/ind", "nine/a125"]
G2_2 = {"nine/a080": 0.20, "nine/ind": 0.10, "nine/a125": 0.20}
OOR2 = {"nine/a060": ("small", "0.60"), "nine/a040": ("small", "0.40"), "nine/a026": ("small", "0.26"), "ln1/a010": ("small", "0.10"),
        "nine/a160": ("large", "1.60"), "nine/a200": ("large", "2.00"), "nine/a248": ("large", "2.48"), "pr420/a420": ("large", "4.2")}
EDGE2 = {"small": "nine/a080", "large": "nine/a125"}
B2_LABS = ("mid2_s0_e14", "mid2_s0_e15")
B4_LABS = {1: ("mid4_s1_e15",), 2: ("mid4_s2_e14", "mid4_s2_e15"), 3: ("mid4_s3_e14", "mid4_s3_e15")}
SIDE = {s: v[0] for s, v in OOR2.items()}
COND_SIZES = {"ln1/a010": ("nine", "four", "two"), "pr420/a420": ("nine", "four", "two"), "nine/a040": ("four", "two"), "nine/a026": ("four", "two"),
              "nine/a200": ("four", "two"), "nine/a248": ("four", "two"), "nine/a060": ("two",), "nine/a160": ("two",)}
LESS, MORE, SAME, UNDEC = R.LESS, R.MORE, R.SAME, R.UNDEC
S_UP = "학습 크기를 좁힐수록 PT-C 와 DINO-WM 의 차가 크다 (서술, 조건마다 seed 하나, 세 점)"
S_DOWN = "학습 크기를 좁힐수록 차가 작다 (서술, 조건마다 seed 하나, 세 점)"
S_ORDER, S_OVER, S_SIGN = "차의 순서가 크기를 좁힌 차례와 같지 않다", "구간이 겹친다", "Δg 의 부호가 조건 사이에서 바뀐다"
CLUES = ["넷과 둘의 DINO-WM 행은 같은 thread0-clothsize/repro/colab/predictor_multi.py 와 정밀도 (TF32, bf16 autocast, --tf32 --amp) 로 61,875 step 학습했다",
         "아홉의 DINO-WM 행 (all9-lr) 은 predictor_multi_lr.py (lr 을 낮추는 판) 로 30 epoch (123,750 step) 학습했고, 정밀도는 TF32 와 bf16 autocast, 학습 card 는 "
         "RTX 3090 Ti 다 (runs/lab/size_law/train/place_all9lr_s{1,2}.json)",
         "넷의 B 는 seed 셋의 평균이고 둘의 B-mid2 는 seed 하나다",
         "학습 card: 아홉 PT-C RTX 3090, 넷 C seed 0 RTX 3090 Ti, 둘 RTX 3090",
         "조건마다 끝 크기와 범위 밖까지의 거리가 다르다; 이 차들이 Δg 에 함께 있다"]


def mid2_tables():
    """point m4_report's module tables at mid2 (used by in_range and oor_draws)"""
    R.IN, R.G2_TOL, R.OOR, R.EDGE = list(IN2), dict(G2_2), dict(OOR2), dict(EDGE2)


class Data2:
    """m4_report.Data's fields for the mid2 rows: real, names, recon per set; rows[label][set] = roll, one, z1, copy (B: z1_std, z1_std/copy, own decoder too)"""

    def __init__(self, ev, vread, counts, sets):
        self.real = {k: np.asarray(counts[f"px/{k}"], np.float64) for k in sets}
        self.names = {k: [str(x) for x in counts[f"names/{k}"]] for k in sets}
        self.recon = {k: np.asarray(vread[f"px_pair/{k}"], np.float64) for k in sets}
        self.rows, self.meta = {}, {}
        for k in KS:
            p = Path(ev) / f"PTC_s0_e{k}.npz"
            if p.exists():
                z = np.load(p, allow_pickle=False)
                lab = f"C2_e{k}"
                self.meta[lab] = json.loads(str(z["meta"]))
                self.rows[lab] = {s: {"roll": z[f"px/roll/{s}"], "one": z[f"px/one/{s}"], "z1": z[f"z1/{s}"], "copy": z[f"z1/copy/{s}"]} for s in sets}
        self.dlabs = []
        jp = Path(ev) / "dino_mid2.json"
        if jp.exists():
            dz = np.load(Path(ev) / "dino_mid2.npz", allow_pickle=False)
            self.dmeta = json.load(open(jp))
            self.dlabs = [l for l in B2_LABS if f"px/roll_shared/{l}/{sets[0]}" in dz.files]
            for lab in self.dlabs:
                self.rows[lab] = {s: {"roll": dz[f"px/roll_shared/{lab}/{s}"], "one": dz[f"px/one_shared/{lab}/{s}"], "z1": dz[f"z1_std/{lab}/{s}"],
                                      "copy": dz[f"z1_std/copy/{s}"]} for s in sets}
                for s in sets:
                    assert [str(x) for x in dz[f"names/{s}"]] == self.names[s], f"{lab} {s}: episode names differ from counts.npz"
        else:
            self.dmeta = None


def mark2(b):
    v, lo, hi = b["value"], b["lo"], b["hi"]
    if None in (v, lo, hi):
        return UNDEC
    if v >= 0.10 and lo > 0:
        return LESS
    if v <= -0.10 and hi < 0:
        return MORE
    if abs(v) < 0.05:
        return SAME
    return UNDEC


def part_a(D):
    c_labs = [f"C2_e{k}" for k in KS if f"C2_e{k}" in D.rows]
    gate = {l: R.in_range(D, l) for l in c_labs + D.dlabs}
    c_pass = len(c_labs) == 5 and sum(gate[l]["passes"] for l in c_labs) >= 4
    b_pass = len(D.dlabs) == 2 and all(gate[l]["passes"] for l in D.dlabs)
    sizes = {}
    for s, (side, name) in OOR2.items():
        if not (c_labs and D.dlabs):
            break
        dr = R.oor_draws(D, s, c_labs + D.dlabs)
        pe = float(dr[D.dlabs[0]]["PE"][0])
        rec = {"size": name, "side": side, "edge": EDGE2[side], "d": R.band(dr["d"]), "P_EncDec": R.fl(pe), "V-read-D": bool(0.90 <= pe <= 1.10)}
        for q in ("u_roll", "u_one", "u_rel", "g_roll", "g_one", "E1"):
            b = np.mean([dr[l][q] for l in D.dlabs], 0)
            c = np.mean([dr[l][q] for l in c_labs], 0)
            rec[q] = {"B-mid2": R.band(b), "C-mid2": R.band(c), "B-mid2 run-checkpoints": {l: R.fl(dr[l][q][0]) for l in D.dlabs},
                      "C-mid2 run-checkpoints": {l: R.fl(dr[l][q][0]) for l in c_labs}}
            if q in ("u_roll", "u_one"):
                rec[q]["D2"] = R.band(b - c)
        ok = c_pass and b_pass and rec["V-read-D"]
        rec["mark_roll"] = mark2(rec["u_roll"]["D2"]) if ok else (None if rec["V-read-D"] else R.NOREAD)
        rec["mark_one"] = mark2(rec["u_one"]["D2"]) if ok else (None if rec["V-read-D"] else R.NOREAD)
        sizes[s] = rec
    why = None if (c_pass and b_pass) else ", ".join(x for x, ok in (("C-mid2 이 범위 안 gate 를 넘지 못함", c_pass), ("B-mid2 가 범위 안 gate 를 넘지 못함", b_pass))
                                                     if not ok) + " (값만 적는다)"
    return {"gate": gate, "C-mid2_passes": sum(gate[l]["passes"] for l in c_labs), "C-mid2_pass": c_pass, "B-mid2_pass": b_pass, "marks_withheld": why,
            "sizes": sizes}


def g_draws(W, px, real, recon, side):
    """m4_report.oor_draws's g on one set with the weight rows W: sgn ln((Sw(px) / Sw(real)) / P_EncDec)"""
    sgn = 1.0 if side == "small" else -1.0
    PE = R.div(R.sw(W, recon), R.sw(W, real))
    return sgn * R.ln(R.div(R.div(R.sw(W, px), R.sw(W, real)), PE))


def weights_oor(n, draws=R.DRAWS):
    """18.3: a new default_rng(0), the out-of-range set's episodes only; row 0 = the point value"""
    rng = np.random.default_rng(0)
    W = np.ones((draws + 1, n))
    W[1:] = rng.multinomial(n, np.full(n, 1.0 / n), size=draws)
    return W


def row_g(W, groups, real, recon, side):
    """groups: [[px arrays of one seed's run-checkpoints], ...] -> mean over seeds of the seed means (m4_report's base rule), draw by draw"""
    return np.mean([np.mean([g_draws(W, px, real, recon, side) for px in grp], 0) for grp in groups], 0)


def load_conditions(a, sets, counts, vread):
    real = {s: np.asarray(counts[f"px/{s}"], np.float64) for s in sets}
    recon = {s: np.asarray(vread[f"px_pair/{s}"], np.float64) for s in sets}
    cond, files = {}, {}
    # nine
    dz = np.load(a.dino_c4, allow_pickle=False)
    lc = [np.load(Path(a.lc6p_eval) / f"PTC_s0_e{k}.npz", allow_pickle=False) for k in KS]
    files["nine"] = [a.dino_c4] + [str(Path(a.lc6p_eval) / f"PTC_s0_e{k}.npz") for k in KS]
    cond["nine"] = {"dino": {q: {s: [[dz[f"px/{q}_shared/all9lr_s{sd}_e{k}/{s}"] for k in KS] for sd in (1, 2)] for s in sets} for q in ("roll", "one")},
                    "ptc": {q: {s: [[z[f"px/{q}/{s}"] for z in lc]] for s in sets} for q in ("roll", "one")}}
    # four
    d4 = np.load(Path(a.eval4) / "dino_mid4.npz", allow_pickle=False)
    c4 = [np.load(Path(a.eval4) / f"PTC_s0_e{k}.npz", allow_pickle=False) for k in KS]
    files["four"] = [str(Path(a.eval4) / "dino_mid4.npz")] + [str(Path(a.eval4) / f"PTC_s0_e{k}.npz") for k in KS]
    cond["four"] = {"dino": {q: {s: [[d4[f"px/{q}_shared/{l}/{s}"] for l in labs] for labs in B4_LABS.values()] for s in sets} for q in ("roll", "one")},
                    "ptc": {q: {s: [[z[f"px/{q}/{s}"] for z in c4]] for s in sets} for q in ("roll", "one")}}
    side_c = {}
    for k in (1, 2):
        ps = [Path(a.eval4) / f"PTC_s{k}_e{j}.npz" for j in KS]
        if all(p.exists() for p in ps):
            zs = [np.load(p, allow_pickle=False) for p in ps]
            side_c[k] = {q: {s: [[z[f"px/{q}/{s}"] for z in zs]] for s in sets} for q in ("roll", "one")}
            files[f"four C s{k}"] = [str(p) for p in ps]
    # two
    d2p = Path(a.eval) / "dino_mid2.npz"
    c2 = [Path(a.eval) / f"PTC_s0_e{k}.npz" for k in KS]
    if d2p.exists() and all(p.exists() for p in c2):
        d2 = np.load(d2p, allow_pickle=False)
        zs = [np.load(p, allow_pickle=False) for p in c2]
        files["two"] = [str(d2p)] + [str(p) for p in c2]
        cond["two"] = {"dino": {q: {s: [[d2[f"px/{q}_shared/{l}/{s}"] for l in B2_LABS]] for s in sets} for q in ("roll", "one")},
                       "ptc": {q: {s: [[z[f"px/{q}/{s}"] for z in zs]] for s in sets} for q in ("roll", "one")}}
    return real, recon, cond, side_c, files


def part_b(real, recon, cond, side_c, vread_ok):
    out = {}
    for s, conds in COND_SIZES.items():
        side = SIDE[s]
        rec = {"size": OOR2[s][1], "side": side, "V-read-D": vread_ok[s], "conditions": list(conds)}
        if not vread_ok[s]:
            rec["left_out"] = R.NOREAD
            out[s] = rec
            continue
        for q, qn in (("roll", "rollout"), ("one", "one step")):
            rq = {}
            for c in conds:
                if c not in cond:
                    rq[c] = None
                    continue
                W = weights_oor(len(real[s]))                                   # 18.3: a new rng per condition, size and quantity
                gd = row_g(W, cond[c]["dino"][q][s], real[s], recon[s], side)
                gc = row_g(W, cond[c]["ptc"][q][s], real[s], recon[s], side)
                rq[c] = {"g_DINO-WM": R.band(gd), "g_PT-C": R.band(gc), "dg": R.band(gd - gc)}
            if "four" in conds:
                for k, sc in side_c.items():
                    W = weights_oor(len(real[s]))
                    gd = row_g(W, cond["four"]["dino"][q][s], real[s], recon[s], side)
                    gc = row_g(W, sc[q][s], real[s], recon[s], side)
                    rq[f"four (C seed {k}, beside)"] = {"g_PT-C": R.band(gc), "dg": R.band(gd - gc)}
            rec[qn] = rq
            if len(conds) == 3:
                rec[f"sentence ({qn})"] = sentence([rq.get(c) for c in conds])
        out[s] = rec
    return out


def sentence(rows):
    """17.5's words from the Δg bands of nine, four, two (None when a condition is missing)"""
    if any(r is None or r["dg"]["value"] is None for r in rows):
        return "읽지 않음 (조건의 값이 없음)"
    v = [r["dg"]["value"] for r in rows]
    lo = [r["dg"]["lo"] for r in rows]
    hi = [r["dg"]["hi"] for r in rows]
    parts = []
    if len({np.sign(x) for x in v}) > 1:
        parts.append(S_SIGN)
    if v[0] < v[1] < v[2]:
        parts.append(S_UP if lo[2] > hi[0] else S_OVER)
    elif v[0] > v[1] > v[2]:
        parts.append(S_DOWN if hi[2] < lo[0] else S_OVER)
    else:
        parts.append(S_ORDER)
    return ". ".join(parts)


def tables(V):
    f = lambda b: "–" if b is None or b.get("value") is None else f"{b['value']:.3f} [{b['lo']:.3f}, {b['hi']:.3f}]"   # noqa: E731
    A = V["part_A"]
    L = ["# cloth mid2 (Part 3, narrative)", "", f"C-mid2 gate: {A['C-mid2_pass']} ({A['C-mid2_passes']} of 5); B-mid2 gate: {A['B-mid2_pass']}",
         f"{A['marks_withheld'] or ''}", "", "## Inside mid2 (17.4)", "", "| size | d | C-mid2 u | B-mid2 u | D2 | mark | one-step mark |", "|---|---|---|---|---|---|---|"]
    for s, r in A["sizes"].items():
        L.append(f"| {r['size']} | {f(r['d'])} | {f(r['u_roll']['C-mid2'])} | {f(r['u_roll']['B-mid2'])} | {f(r['u_roll']['D2'])} | {r['mark_roll'] or '–'} | "
                 f"{r['mark_one'] or '–'} |")
    L += ["", "## Across 9 -> 4 -> 2 (17.5, Δg = g(DINO-WM) - g(PT-C))", "", "| size | quantity | nine | four | two | sentence |", "|---|---|---|---|---|---|"]
    for s, r in V["part_B"].items():
        if "left_out" in r:
            L.append(f"| {r['size']} | – | – | – | – | {r['left_out']} |")
            continue
        for qn in ("rollout", "one step"):
            rq = r[qn]
            cell = lambda c: f(rq[c]["dg"]) if rq.get(c) else "–"   # noqa: E731
            L.append(f"| {r['size']} | {qn} | {cell('nine')} | {cell('four')} | {cell('two')} | {r.get(f'sentence ({qn})', '–')} |")
    L += ["", "## Clues", ""] + [f"- {c}" for c in V["clues"]]
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    ap.add_argument("--out", required=True)
    ap.add_argument("--eval", default=str(ROOT / "runs" / "cloth_mid2" / "eval"))
    ap.add_argument("--eval4", default=str(ROOT / "runs" / "cloth_mid4" / "eval"))
    ap.add_argument("--lc6p_eval", default=str(ROOT / "runs" / "lc6_patch" / "eval"))
    ap.add_argument("--dino_c4", default=str(ROOT / "runs" / "lc6_patch" / "stage0" / "dino_c4.npz"))
    ap.add_argument("--vread", default=str(ROOT / "runs" / "lc6_patch" / "stage0" / "vread.npz"))
    ap.add_argument("--counts", default=str(ROOT / "runs" / "lehami_cloth" / "prep" / "counts.npz"))
    ap.add_argument("--train", default=str(ROOT / "train_runs" / "cloth_mid2"))
    ap.add_argument("--b_log", default=str(ROOT / "runs" / "cloth_mid2" / "b_train" / "train.log"))
    a = ap.parse_args(argv)
    out = Path(a.out)
    for f in ("m2_values.json", "m2_tables.md"):
        if (out / f).exists():
            raise SystemExit(f"{out / f} exists: never overwritten")
    t0 = time.time()
    mid2_tables()
    sets = list(IN2) + list(OOR2)
    vread, counts = np.load(a.vread, allow_pickle=False), np.load(a.counts, allow_pickle=False)
    D = Data2(a.eval, vread, counts, sets)
    A = part_a(D)
    real, recon, cond, side_c, files = load_conditions(a, sets, counts, vread)
    pe = {s: float(R.div(R.sw(np.ones((1, len(real[s]))), recon[s]), R.sw(np.ones((1, len(real[s]))), real[s]))[0]) for s in OOR2}
    vread_ok = {s: bool(0.90 <= v <= 1.10) for s, v in pe.items()}
    B = part_b(real, recon, cond, side_c, vread_ok)
    bad = []
    for lab in [f"C2_e{k}" for k in KS] + list(B2_LABS):
        if lab not in D.rows:
            bad.append(f"{lab}: missing")
            continue
        for s in sets:
            for q in ("roll", "one", "z1", "copy"):
                x = np.asarray(D.rows[lab][s][q], np.float64)
                if x.shape != (len(D.names[s]), 13) or not np.isfinite(x[:, R.STEPS]).all():
                    bad.append(f"{lab} {s} {q}")
    ev_cards = {l: m["device"].get("gpu") for l, m in D.meta.items()}
    if D.dmeta:
        ev_cards["B-mid2"] = D.dmeta["device"].get("gpu")
    cfgp = Path(a.train) / "PTC_s0" / "config.json"
    b_card = None
    if Path(a.b_log).exists():
        for line in open(a.b_log):
            if "[B-mid2] card: " in line:
                b_card = line.split("[B-mid2] card: ", 1)[1].split(" (")[0].strip()
    ins = sorted({p for v in files.values() for p in v} | {a.vread, a.counts, str(Path(a.eval) / "dino_mid2.json")})
    ins = [p for p in ins if os.path.exists(p)]
    before = {p: R.sha256(p) for p in ins}
    V = {"part_A": A, "part_B": B, "P_EncDec": pe, "V-read-D": vread_ok, "clues": CLUES,
         "V-complete": {"passed": not bad and "two" in cond, "not_complete": bad},
         "V-card": {"evaluation": ev_cards, "training": {"C-mid2": json.load(open(cfgp))["device"].get("gpu") if cfgp.exists() else None, "B-mid2": b_card},
                    "passed": bool(ev_cards) and all("3090 Ti" in (g or "") for g in ev_cards.values())},
         "rows": {"nine": "DINO-WM all9-lr s1, s2 e26-30; PT-C LC6-patch s0 e26-30", "four": "B mid4 seeds 1-3 (five run-checkpoints); C seed 0",
                  "two": "B-mid2 s0 e14, e15; C-mid2 s0 e26-30", "four C seeds beside": sorted(side_c)},
         "bootstrap": "18.3: default_rng(0) per condition, size and quantity; the out-of-range set only; 10,000 draws; row 0 = point value",
         "design": "results/lab/design/20261207_cloth_mid4_followup/design.md 17 (1c9ccd2f), 18.3", "inputs_sha256": before,
         "inputs_unchanged": all(R.sha256(p) == h for p, h in before.items()), "code_sha256": {"m2_report.py": R.sha256(__file__), "m4_report.py": R.sha256(R.__file__)},
         "seconds": round(time.time() - t0, 1)}
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "m2_values.json.tmp"
    tmp.write_text(json.dumps(V, indent=1, ensure_ascii=False, default=str))
    os.replace(tmp, out / "m2_values.json")
    (out / "m2_tables.md").write_text(tables(V))
    print(f"wrote {out / 'm2_values.json'} and m2_tables.md", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
