"""Analyst (2026-12-08, before any H-pview value), sealed reading of H-pview, VERSION 6 (= version 5 9dd87baf plus design 14, c9472fd0; replaces
version 5): probe.json "pca" {"q": {..., converged, min_cos, passes}, "p": {...}} is read (a missing "converged" is a record problem). When a PCA did not
converge, the marks that use an input built on it keep their value and get "PCA 는 근사 (수렴 못함, 마지막 두 pass 의 가장 작은 cos <min_cos>)": q PCA
-> inputs (a2), (d); p PCA -> (b), (d); so Q1 (b), Q2 (a2, b), Q3 (a2, d). The notes are written under "PCA notes (14)" and appended to the verdict
sentence for the marks the verdict uses (Q1, Q2). Nothing else changes. VERSION 5 (= version 4 9764b581 with the set keys of Coder's actual
output, Engineer's X94 on runs/lab/engineer_scratch/pview_x94/out; replaces version 4): every npz key uses the short set label itself (px/a060,
keep/a060, pxhat/<X>/a060, E_in/a060, n_tau/a060, real/px/ind, roll/pxhat/<X>/C_s<k>/ind), not nine/<s>, ln1/a010, pr420/a420 as the earlier notice
said. Nothing else changes. VERSION 4 (= version 3 ab101efe with Coder's final layout,
pm_pview ed5f0dd5; replaces version 3): (1) V-pos compares the shifted frames with the unshifted frame of the same CPU path, vpos/pxhat/<X>/0 (and
vpos/px/0 for the keep mask, px >= 6), over episodes not dropped; version 3 used the evaluation-token pxhat as the unshifted side (design 12: the V-pos
frames are re-encoded from the mp4). Missing vpos/*/0 is a record problem and that input's V-pos is "읽지 못함 (기록)" (pass None). (2) The 3.5 rollout narrative uses real/px/<s>: P_roll = sum roll pxhat /
sum real px and P_real = sum real pxhat / sum real px over the same rows and steps, u = g / d with d of this script (large sets); seeds marked
"읽지 못함" in rollout.json are left out and written. (3) q4.json "sets" is copied as narrative. Nothing else changes. VERSION 3 (= version 2 732ac785 with the prediction rule of the other
sealed readings, Engineer's note: predictions 3 and 4 are "읽지 못함" when the Q2 / Q3 mark is a "읽지 않음 (...)" text; 가르지 못함 stays false (the
predicted mark did not come); prediction 1 has no unread state. Nothing else changes). VERSION 2 (= version 1 e5a87b08 with design 13, d7ff82d6: when Q2 at
4.2x has no mark because (a2) or (b) fails V-read, "Q2 is not 더 옮긴다" holds and the verdict sentence gets "Q2 는 읽지 않음 (V-read)"; the narrative
verdict is the one without the Q4 area (13.3). Nothing else changes). VERSION 1. Design results/lab/design/20261208_ptc_pview/design.md (e1ff51c7,
section 12 dc61c34a): 3.2-3.4 (Q1-Q3), 4 (Q4), 5 (verdict); Q5 from the PT-C mechanism reading (pm_read v28+, E2["Q5 (54)"]["cell"], mechanism design 54).
Inputs (Coder layout 2026-12-08, runs/ptc_mech/pview/):
  probe.npz  px/<s> (100, 10) Real px of frames 3-12; keep/<s> (100, 10) bool (px >= 6); pxhat/<X>/<s> (100, 10), X in a, a2, b, c, d;
             vpos/px/<8|16>, vpos/pxhat/<X>/<8|16> (100, 10), vpos/dropped/<8|16> (100,) for the 0.10x set only.
  probe.json checks only: v_read, v_pos, v_leak{passed}, v_p{passed}, v_token{passed}; the "values", "D", "marks" fields are copied as narrative only.
  q4.npz     E_in/<s>, E_out/<s> (100,) episode means (NaN when no usable frame), nframes_in/<s>, nframes_out/<s> (100,), n_tau/<s> (100, 10).
  q4.json    tau, excluded_frames (copied); the summary fields are copied as narrative only.
  rollout.npz (3.5, narrative only, kept apart from the verdict): roll/pxhat/<b|a2>/C_s<k>/<s> (20, 9), real/pxhat/<b|a2>/<s> (20, 9).
Set labels <s>: a060 a080 ind a125 a160 (in range), a040 a026 a010 (small), a200 a248 a420 (large); the npz keys use nine/<s>, ln1/a010, pr420/a420.
This script's own (all over cells with keep true):
  P_X(s) = sum pxhat / sum px. V-read(X): the five in-range sets all in [0.90, 1.10] (my value; Coder's flag compared).
  R2_in(X) = 1 - sum (ln px - ln pxhat)^2 / sum (ln px - mean ln px)^2 over the five in-range sets' cells.
  d(s) = |ln(R_s / R_edge)|, R = sum of Real px over kept cells / episodes, edges a060 (small side), a160 (large side).
  g_X(s) = ln P_X(s) (small) or -ln P_X(s) (large); u_X(s) = g / d. D_qp = u_a2 - u_b, D_qd = u_a2 - u_d.
  Interval: per set one default_rng(0); multinomial episode weights for the set first, then for its edge set; the same weights for every input; P, R and
  d recomputed per draw; 10,000 draws; 95 %.
  V-pos(X) (0.10x): |ln(sum pxhat(shift) / sum pxhat(no shift))| <= 0.10 for 8 and 16 px, over kept cells of episodes not dropped. V-token failed -> every
  V-pos is "읽지 않음 (V-token)" (design 12).
  Q1: "p 로 읽힌다" = (b) passes V-read and R2_in(b) >= 0.80; "p 로 읽히지 않는다" = R2_in(b) < 0.50 or P_b outside [0.90, 1.10] in two or more
  in-range sets; else 가르지 못함.
  Q2 / Q3 at 4.2x (a420), only when both inputs pass V-read: 덜 옮긴다 = D >= 0.10 and lo > 0; 다르지 않다 = |D| < 0.05 and -0.10 < lo, hi < 0.10;
  더 옮긴다 = D <= -0.10 and hi < 0; else 가르지 못함. 0.10x (a010): the same marks as narrative, inputs passing V-pos only. (a) and (c) u: narrative.
  Q4 edge: per in-range set the mean of the finite episode E_in (E_out) and its interval (default_rng(0) per set and quantity, multinomial over the finite
  episodes, 10,000 draws); "가장자리에 몰린다" = all five in-range sets E_in >= 1.5 with lo > 1 and E_out >= 1.5 with lo > 1; "몰리지 않는다" = three
  or more in-range sets with E_in hi <= 1.2; else 가르지 못함.
  Q4 area: over the nine sets a026 a040 a060 a080 ind a125 a160 a200 a248, x = ln(mean px), y = ln(mean n_tau) over kept cells; sets with mean n_tau < 1
  left out and written; OLS with intercept; "넓이에 비례한다" = slope 0.8-1.2 and R2 >= 0.80; "비례하지 않는다" = slope < 0.5 or > 1.5 or R2 < 0.50;
  else 가르지 못함.
  Q5 = the mechanism reading's E2["Q5 (54)"]["cell"] (argument PM_JSON or "-" -> 읽지 못함).
  Checks: v_leak, v_p false -> 고친다 -> the verdict is "읽지 못함 (check: ...)"; a check record missing while probe.npz exists -> record problem.
  Verdict (5): 남는다 = Q1 읽힌다, Q4 몰린다, Q4 비례한다, Q5 "1.00 배 쪽", Q2 not "더 옮긴다"; 거짓 = Q1 읽히지 않는다 or Q4 몰리지 않는다 or Q5 "반대
  쪽"; else 가르지 못함. Narrative second verdict without the Q4 area condition. Sentence of 5 with "값을 본 뒤에 세운 가설".
  Predictions 1-8 (design 8); all 읽지 못함 when v_leak or v_p failed.
  Record problems (exit 3 after writing OUT): probe.npz present without probe.json, q4.npz or q4.json; a missing key for a set or input; a check missing.
Usage: CUDA_VISIBLE_DEVICES= envs/dino_wm/bin/python -I pv_read_v6.py PVIEW_DIR PM_JSON|- OUT_JSON [--draws N]. Prints only "wrote <path>".
"""
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

PV, PMJ, OUT = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
DRAWS = int(sys.argv[sys.argv.index("--draws") + 1]) if "--draws" in sys.argv else 10000
INR = ["a060", "a080", "ind", "a125", "a160"]
SMALL = ["a040", "a026", "a010"]
LARGE = ["a200", "a248", "a420"]
KEY = {s: s for s in INR + SMALL + LARGE}
XS = ["a", "a2", "b", "c", "d"]
AREA = ["a026", "a040", "a060", "a080", "ind", "a125", "a160", "a200", "a248"]
NR, UND = "읽지 못함", "가르지 못함"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def pct(x):
    x = np.asarray(x, np.float64)
    x = x[np.isfinite(x)]
    return (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))) if len(x) else (None, None)


def main():
    R = {"meta": {"script_sha256": sha(__file__), "version": 6, "design": "ptc_pview e1ff51c7 + 12 dc61c34a + 13 d7ff82d6 + 14 c9472fd0; mechanism 54 e47c98f7", "draws": DRAWS},
         "inputs": {}}
    bad = []
    need = {n: PV / n for n in ("probe.npz", "probe.json", "q4.npz", "q4.json")}
    present = {n: f.exists() for n, f in need.items()}
    if not any(present.values()):
        R["status"] = "출력 없음 (아직 돌지 않음)"
        OUT.write_text(json.dumps(R, indent=1, ensure_ascii=False))
        print("wrote", OUT)
        return
    for n_, ok in present.items():
        if not ok:
            bad.append(f"{n_} 없음")
        else:
            R["inputs"][n_] = sha(need[n_])
    if bad:
        R["record problems"] = bad
        OUT.write_text(json.dumps(R, indent=1, ensure_ascii=False))
        print("wrote", OUT)
        print("RECORD PROBLEM: " + "; ".join(bad), file=sys.stderr)
        sys.exit(3)
    z = dict(np.load(need["probe.npz"], allow_pickle=False))
    pj = json.load(open(need["probe.json"]))
    q4 = dict(np.load(need["q4.npz"], allow_pickle=False))
    q4j = json.load(open(need["q4.json"]))

    def g(k):
        if k not in z:
            bad.append(f"probe.npz 에 {k} 없음")
            return None
        return np.asarray(z[k], np.float64)

    px = {s: g(f"px/{KEY[s]}") for s in KEY}
    keep = {s: (np.asarray(z[f"keep/{KEY[s]}"], bool) if f"keep/{KEY[s]}" in z else None) for s in KEY}
    for s in KEY:
        if keep[s] is None:
            bad.append(f"probe.npz 에 keep/{KEY[s]} 없음")
    ph = {X: {s: g(f"pxhat/{X}/{KEY[s]}") for s in KEY} for X in XS}
    if bad:
        R["record problems"] = bad
        OUT.write_text(json.dumps(R, indent=1, ensure_ascii=False))
        print("wrote", OUT)
        print("RECORD PROBLEM: " + "; ".join(bad[:5]), file=sys.stderr)
        sys.exit(3)
    ne = {s: px[s].shape[0] for s in KEY}
    ep_px = {s: np.where(keep[s], px[s], 0).sum(1) for s in KEY}
    ep_ph = {X: {s: np.where(keep[s], ph[X][s], 0).sum(1) for s in KEY} for X in XS}
    # checks
    chk = {}
    for nm in ("v_leak", "v_p", "v_token"):
        v = (pj.get(nm) or {}).get("passed")
        if v is None:
            bad.append(f"probe.json 에 {nm}.passed 없음")
        chk[nm] = v
    R["checks (3.3, 12)"] = {**chk, "Coder v_read (서술)": {X: (pj.get("v_read") or {}).get(X, {}).get("passed") for X in XS},
                             "Coder v_pos (서술)": {X: (pj.get("v_pos") or {}).get(X, {}).get("passed") for X in XS}}
    # PCA convergence (design 14)
    pnote = {}
    for kk in ("q", "p"):
        pr = (pj.get("pca") or {}).get(kk) or {}
        if "converged" not in pr:
            bad.append(f"probe.json 에 pca.{kk}.converged 없음")
        elif pr.get("converged") is False:
            pnote[kk] = f"PCA 는 근사 (수렴 못함, 마지막 두 pass 의 가장 작은 cos {pr.get('min_cos')})"
    USES = {"a": [], "a2": ["q"], "b": ["p"], "c": [], "d": ["q", "p"]}
    mark_pca = {"Q1": ["b"], "Q2 (4.2x)": ["a2", "b"], "Q3 (4.2x)": ["a2", "d"]}
    pca_by_mark = {m: sorted({pnote[k] for X in xs for k in USES[X] if k in pnote}) for m, xs in mark_pca.items()}
    R["PCA notes (14)"] = {"converged": {kk: ((pj.get("pca") or {}).get(kk) or {}).get("converged") for kk in ("q", "p")},
                           "notes": pnote, "by mark": pca_by_mark}
    # P_X, V-read, R2_in
    P = {X: {s: float(ep_ph[X][s].sum() / ep_px[s].sum()) for s in KEY} for X in XS}
    vread = {X: all(0.90 <= P[X][s] <= 1.10 for s in INR) for X in XS}
    r2 = {}
    for X in XS:
        a_ = np.concatenate([np.log(px[s][keep[s]]) for s in INR])
        b_ = np.concatenate([np.log(ph[X][s][keep[s]]) for s in INR])
        r2[X] = float(1 - ((a_ - b_) ** 2).sum() / ((a_ - a_.mean()) ** 2).sum())
    R["V-read and R2 (3.2)"] = {"P_X": P, "V-read (this script)": vread, "R2_in": r2,
                                "V-read differs from Coder": {X: (R["checks (3.3, 12)"]["Coder v_read (서술)"][X] is not None and bool(R["checks (3.3, 12)"]["Coder v_read (서술)"][X]) != vread[X]) for X in XS}}
    # V-pos
    vpos = {}
    for X in XS:
        if chk.get("v_token") is False:
            vpos[X] = {"pass": None, "mark": "읽지 않음 (V-token)"}
            continue
        res = {}
        for sh in ("8", "16"):
            kk = (f"vpos/pxhat/{X}/{sh}", f"vpos/dropped/{sh}")
            if not all(k in z for k in kk):
                bad.append(f"probe.npz 에 {kk[0]} 또는 {kk[1]} 없음")
                res[sh] = None
                continue
            if f"vpos/pxhat/{X}/0" not in z or "vpos/px/0" not in z:
                bad.append(f"probe.npz 에 vpos/pxhat/{X}/0 또는 vpos/px/0 없음")
                res[sh] = None
                continue
            dr = np.asarray(z[f"vpos/dropped/{sh}"], bool)
            m = (np.asarray(z["vpos/px/0"], np.float64) >= 6) & ~dr[:, None]
            num = np.where(m, np.asarray(z[f"vpos/pxhat/{X}/{sh}"], np.float64), 0).sum()
            den = np.where(m, np.asarray(z[f"vpos/pxhat/{X}/0"], np.float64), 0).sum()
            res[sh] = float(abs(math.log(num / den))) if num > 0 and den > 0 else None
        if any(v is None for v in res.values()):
            vpos[X] = {"abs ln ratio": res, "pass": None, "mark": "읽지 못함 (기록: V-pos 의 배열 없음)"}
            continue
        ok = all(v <= 0.10 for v in res.values())
        vpos[X] = {"abs ln ratio": res, "pass": ok, "mark": None if ok else "읽지 않음 (V-pos) — 자리를 크기로 읽는다"}
    R["V-pos (3.3)"] = vpos
    # d, u, D with intervals
    edge = {s: ("a060" if s in SMALL else "a160") for s in SMALL + LARGE}
    vals, marks = {}, {}

    def mark_of(D, lo, hi):
        if D >= 0.10 and lo > 0:
            return "p 를 쓴 읽기가 덜 옮긴다"
        if abs(D) < 0.05 and lo > -0.10 and hi < 0.10:
            return "다르지 않다"
        if D <= -0.10 and hi < 0:
            return "p 를 쓴 읽기가 더 옮긴다"
        return UND

    for s in SMALL + LARGE:
        e_ = edge[s]
        rng = np.random.default_rng(0)
        Wo = rng.multinomial(ne[s], np.full(ne[s], 1 / ne[s]), size=DRAWS).astype(np.float64)
        We = rng.multinomial(ne[e_], np.full(ne[e_], 1 / ne[e_]), size=DRAWS).astype(np.float64)
        sg = 1.0 if s in SMALL else -1.0
        d0 = abs(math.log((ep_px[s].sum() / ne[s]) / (ep_px[e_].sum() / ne[e_])))
        dW = np.abs(np.log(((Wo @ ep_px[s]) / ne[s]) / ((We @ ep_px[e_]) / ne[e_])))
        u0 = {X: sg * math.log(P[X][s]) / d0 for X in XS}
        uW = {X: sg * np.log((Wo @ ep_ph[X][s]) / (Wo @ ep_px[s])) / dW for X in XS}
        rec = {"d": d0, "u": u0}
        for nm, (x1, x2) in (("D_qp (Q2)", ("a2", "b")), ("D_qd (Q3)", ("a2", "d"))):
            D = u0[x1] - u0[x2]
            lo, hi = pct(uW[x1] - uW[x2])
            if s == "a010":
                ok = vpos[x1]["pass"] and vpos[x2]["pass"]
                mk = mark_of(D, lo, hi) if ok else "읽지 않음 (V-pos 또는 V-token)"
            else:
                mk = mark_of(D, lo, hi) if (vread[x1] and vread[x2]) else "읽지 않음 (V-read)"
            rec[nm] = {"D": D, "lo": lo, "hi": hi, "mark": mk}
        vals[s] = rec
    R["out of range (3.2, 3.4)"] = vals
    Q2 = vals["a420"]["D_qp (Q2)"]["mark"]
    Q3 = vals["a420"]["D_qd (Q3)"]["mark"]
    if vread["b"] and r2["b"] >= 0.80:
        Q1 = "p 로 읽힌다"
    elif r2["b"] < 0.50 or sum(not (0.90 <= P["b"][s] <= 1.10) for s in INR) >= 2:
        Q1 = "p 로 읽히지 않는다"
    else:
        Q1 = UND
    # Q4
    eq = {}
    for s in INR:
        row = {}
        for qn in ("E_in", "E_out"):
            k_ = f"{qn}/{KEY[s]}"
            if k_ not in q4:
                bad.append(f"q4.npz 에 {k_} 없음")
                continue
            x = np.asarray(q4[k_], np.float64)
            x = x[np.isfinite(x)]
            rng = np.random.default_rng(0)
            W = rng.multinomial(len(x), np.full(len(x), 1 / len(x)), size=DRAWS).astype(np.float64) if len(x) else None
            lo, hi = pct((W @ x) / len(x)) if len(x) else (None, None)
            row[qn] = {"mean": float(x.mean()) if len(x) else None, "lo": lo, "hi": hi, "episodes": int(len(x))}
        eq[s] = row
    ok_e = all(eq[s].get(q, {}).get("mean") is not None and eq[s][q]["mean"] >= 1.5 and eq[s][q]["lo"] > 1 for s in INR for q in ("E_in", "E_out"))
    no_e = sum(1 for s in INR if eq[s].get("E_in", {}).get("hi") is not None and eq[s]["E_in"]["hi"] <= 1.2) >= 3
    Q4e = "가장자리에 몰린다" if ok_e else ("몰리지 않는다" if no_e else UND)
    pts, left = [], []
    for s in AREA:
        k_ = f"n_tau/{KEY[s]}"
        if k_ not in q4:
            bad.append(f"q4.npz 에 {k_} 없음")
            continue
        nt = np.asarray(q4[k_], np.float64)
        mn = float(nt[keep[s]].mean())
        mp = float(px[s][keep[s]].mean())
        if mn < 1:
            left.append(s)
            continue
        pts.append((s, math.log(mp), math.log(mn)))
    if len(pts) >= 3:
        xx, yy = np.array([p[1] for p in pts]), np.array([p[2] for p in pts])
        A = np.vstack([xx, np.ones_like(xx)]).T
        coef, *_ = np.linalg.lstsq(A, yy, rcond=None)
        slope = float(coef[0])
        fit = A @ coef
        r2a = float(1 - ((yy - fit) ** 2).sum() / ((yy - yy.mean()) ** 2).sum())
        Q4a = "넓이에 비례한다" if (0.8 <= slope <= 1.2 and r2a >= 0.80) else ("비례하지 않는다" if (slope < 0.5 or slope > 1.5 or r2a < 0.50) else UND)
    else:
        slope = r2a = None
        Q4a = UND
    R["Q4 (4)"] = {"edge": eq, "edge mark": Q4e, "area": {"points (set, ln mean px, ln mean n_tau)": pts, "left out (mean n_tau < 1)": left,
                                                           "slope": slope, "R2": r2a, "mark": Q4a},
                   "tau (Coder)": q4j.get("tau"), "excluded_frames (Coder)": q4j.get("excluded_frames")}
    # Q5
    if PMJ != "-" and Path(PMJ).exists():
        pm = json.load(open(PMJ))
        R["inputs"]["pm_read output"] = sha(PMJ)
        Q5 = ((pm.get("E2") or {}).get("Q5 (54)") or {}).get("cell") or NR
    else:
        Q5 = NR
    # verdict
    chk_fail = [nm for nm in ("v_leak", "v_p") if chk.get(nm) is False]
    marks = {"Q1": Q1, "Q2 (4.2x)": Q2, "Q3 (4.2x)": Q3, "Q4 edge": Q4e, "Q4 area": Q4a, "Q5": Q5}
    if chk_fail:
        V, S = NR, f"읽지 못함 (check: {', '.join(chk_fail)})"
        V2 = NR
    else:
        def verdict(use_area):
            if Q1 == "p 로 읽히지 않는다" or Q4e == "몰리지 않는다" or Q5 == "반대 쪽":
                return "거짓"
            if (Q1 == "p 로 읽힌다" and Q4e == "가장자리에 몰린다" and (Q4a == "넓이에 비례한다" or not use_area) and Q5 == "1.00 배 쪽"
                    and Q2 != "p 를 쓴 읽기가 더 옮긴다"):
                return "남는다"
            return UND
        V, V2 = verdict(True), verdict(False)
        if V == "남는다":
            S = "실제 frame 의 p 는 천의 범위를 담고, PT-C 의 E2 (가) 는 p 를 크기 쪽으로 쓴다는 읽기와 맞다 (cloth mid4, 저장 checkpoint, 값을 본 뒤에 세운 가설)"
        elif V == "거짓":
            why = [k for k, c in (("Q1", Q1 == "p 로 읽히지 않는다"), ("Q4 edge", Q4e == "몰리지 않는다"), ("Q5", Q5 == "반대 쪽")) if c]
            S = f"H-pview 는 {', '.join(why)} 과 맞지 않는다 (cloth mid4, 저장 checkpoint, 값을 본 뒤에 세운 가설)"
        else:
            S = "H-pview 는 가르지 못함 (cloth mid4, 저장 checkpoint, 값을 본 뒤에 세운 가설)" + (" (Q5 를 아직 읽지 못함)" if Q5 == NR else "")
    if V != NR and str(Q2).startswith("읽지 않음"):
        S += ". Q2 는 읽지 않음 (V-read)"
    for m_ in ("Q1", "Q2 (4.2x)"):
        if V != NR and pca_by_mark.get(m_):
            S += f". {m_.split()[0]} 의 " + "; ".join(pca_by_mark[m_])
    R["marks"] = marks
    R["verdict (5)"] = {"verdict": V, "sentence": S, "without Q4 area (13.3, 서술)": V2}
    R["Coder summary fields (서술만)"] = {"probe values": pj.get("values"), "probe D": pj.get("D"), "probe marks": pj.get("marks"), "q4 marks": q4j.get("marks")}
    # rollout narrative (3.5), kept apart
    rf = PV / "rollout.npz"
    if rf.exists():
        R["inputs"]["rollout.npz"] = sha(rf)
        rz = dict(np.load(rf, allow_pickle=False))
        rj = json.load(open(PV / "rollout.json")) if (PV / "rollout.json").exists() else {}
        rows_j = rj.get("rows") or {}
        roll, left_out = {}, []
        for k in (0, 1, 2):
            if isinstance(rows_j.get(f"C_s{k}"), str):
                left_out.append(f"C_s{k}: {rows_j[f'C_s{k}']}")
                continue
            for s in ("ind", "a200", "a248", "a420"):
                kp = f"real/px/{KEY[s]}"
                if kp not in rz:
                    continue
                rpx = np.nansum(np.asarray(rz[kp], np.float64))
                for X in ("b", "a2"):
                    kr, kq = f"roll/pxhat/{X}/C_s{k}/{KEY[s]}", f"real/pxhat/{X}/{KEY[s]}"
                    if kr in rz and kq in rz:
                        Pr = float(np.nansum(rz[kr]) / rpx)
                        Pq = float(np.nansum(rz[kq]) / rpx)
                        uu = (lambda P_: (-math.log(P_) / vals[s]["d"]) if s in LARGE else None)
                        roll[f"{X} C_s{k} {s}"] = {"P_roll": Pr, "P_real": Pq, "u_roll": uu(Pr), "u_real": uu(Pq)}
        for k in (0, 1, 2):
            for s in LARGE:
                a_, b_ = roll.get(f"a2 C_s{k} {s}"), roll.get(f"b C_s{k} {s}")
                if a_ and b_ and a_["u_roll"] is not None and b_["u_roll"] is not None:
                    roll[f"u_a2,roll - u_b,roll C_s{k} {s}"] = a_["u_roll"] - b_["u_roll"]
        R["rollout p (3.5, 서술, 판정에 쓰지 않음)"] = {"values": roll, "left out": left_out}
    R["Q4 (4)"]["sets (Coder q4.json, 서술)"] = q4j.get("sets")
    # predictions
    R["predictions (8)"] = {"1": Q1 == "p 로 읽힌다" if Q1 != UND else False, "2": vpos["b"]["pass"] if vpos["b"]["pass"] is not None else NR,
                            "3": NR if str(Q2).startswith("읽지") else Q2 == "p 를 쓴 읽기가 덜 옮긴다",
                            "4": NR if str(Q3).startswith("읽지") else Q3 == "p 를 쓴 읽기가 덜 옮긴다", "5": Q4e == "가장자리에 몰린다",
                            "6": Q4a == "넓이에 비례한다", "7": (Q5 == "1.00 배 쪽") if Q5 != NR else NR, "8": V == "남는다" if V != NR else NR}
    if chk_fail:
        R["predictions (8)"] = {k: NR for k in R["predictions (8)"]}
    R["record problems"] = bad
    OUT.write_text(json.dumps(R, indent=1, ensure_ascii=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    print("wrote", OUT)
    if bad:
        print("RECORD PROBLEM: " + "; ".join(bad[:5]), file=sys.stderr)
        sys.exit(3)


if __name__ == "__main__":
    main()
