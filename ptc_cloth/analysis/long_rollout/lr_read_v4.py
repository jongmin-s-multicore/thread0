"""VERSION 4 (= version 3 81e8616d plus design 17, 09475db2: R1 seeds 0-2 as a narrative row; replaces version 3; before any value of R1_s1 or R1_s2
long rollouts). H-long, the B vs C marks, the M narrative and every other part are version 3.
  Files: RUNS/eval/R1_s0.npz, R1_s1.npz, R1_s2.npz read like the row files (per file u, u(k), G-long); a missing key in an R1 file is not a record problem.
  Seed state (17.1): "읽지 않음 (기전 gate)" when the seed is not in R1_passing_seeds of --r1-gate (the mechanism reading pm_r1seeds_*.json, design 60);
    "마감 뒤" when its long-rollout file has mtime after 2026-12-09T04:00:00Z, or is missing when the reading time (--now, default the clock) is after it;
    "읽지 못함" when missing before it; else read.
  Per set and window (17.2): a read seed is kept when it passes G-long (|ln(sum roll / sum encdec)| at 1.00 <= 0.20) in that window. R1 value = mean of the
    kept seeds' u(W); 3 kept -> "(세 seed)", 2 -> "(두 seed, seed k 는 <G-long / 기전 gate / 마감 뒤 / 읽지 못함>)", 1 -> the value only "(seed 하나)", no
    interval or mark. b(W) at 1.00 = ln(sum roll / sum encdec) per seed (signed) and the mean of the kept seeds.
  Marks (17.3, narrative): with >= 2 kept seeds and the reference row read in that window, D = u_ref - u_R1 with ref C and B; interval from the same draws
    as the B - C bootstrap (per set default_rng(0), weights for the set then its edge set); 6's rule: "R1 이 덜 옮긴다" D >= 0.10, lo > 0, max u_R1 < min
    u_ref; "다르지 않다" |D| < 0.05 and -0.10 <= lo, hi <= 0.10; "R1 이 더 옮긴다" D <= -0.10, hi < 0, min u_R1 > max u_ref; else 가르지 못함. Reference
    row not read in that window -> values side by side, no mark. When every kept seed's b(W) > 0 and the mark is "R1 이 덜 옮긴다", the note "범위 안에서도
    천을 크게 그리는 치우침과 가르지 않음" is added.
VERSION 3 text follows.
VERSION 3 (= version 2 b023387f plus the Lab's decision 2026-12-08 after Engineer record 12; replaces version 2; before any long-rollout value): the
clip medians (design 14) are read from RUNS/prep_clip_v2.json (Coder0: the generation rule gen_long.clipped, float64 |actions - commanded| > 1e-12)
instead of prep.json's sizes.<set>.clip (float32, 1e-6, whose recount did not equal the json for one episode per size). Checks on the new file
(record problem, exit 3, when any fails): present; top and per-size raw_steps W1 15-59, W2 60-139, W3 140-264; per size recount_equals_json true,
dtype "float64", tol 1e-12, prep_sha256 equal to STORE/prep_<set>.npz, clipped (episodes x >= 265) giving the stored median_share (1e-12).
Everything else (generation status, V-gen, quantities, gates, marks, verdict, sentence) is version 2. Option --clip overrides the path.
VERSION 2 text follows.
VERSION 2 (= version 1 d65c1332 plus design 15, ca8271ae; replaces version 1; before any new-data value): d(k) uses episode means,
R_s(k) = sum_ep px_Real(k) / N_s (and in the bootstrap the weighted sum divided by the sum of the drawn weights), so unequal N between sizes (13 (다))
does not enter d. P_roll(k) is unchanged. A V-gen px failure adds the size's relative difference and its sample error (current set's CV of the
per-episode mean px over model frames 0-12, divided by sqrt N of the new set) beside "생성 설정의 차". The action V-gen reading is Coder0's flag (15).
VERSION 1 text follows.
Analyst sealed reading of the long-rollout design (results/lab/design/20261208_long_rollout/design.md, 3ea31b92: 2-6, 9, 12-14), written
2026-12-08 before any value of the new data or the long rollouts exists. It reads the evaluation arrays itself; the producer's tables are not read.
Names q = visual latent, p = dynamic latent (the user's names) appear only in prose.

Inputs (Coder0's lr_eval.py, SHA256SUMS_lr_eval; README_lr_eval.md):
  RUNS (runs/long_rollout)/eval/<ROW>_s<k>.npz for rows C (seeds 0, 1, 2), B (1, 2, 3), M (0, 1, 2) (R1_s0.npz read as narrative when present):
    px/roll/<set> (n, 56), model frames 0-55, NaN outside 4-53; k = 1..50 is model frame 3 + k = column 3 + k. Every row file of a set must have the same n.
  STORE (data_ssd/long_rollout)/prep_<set>.npz: px_real, px_encdec (n_prep, 56); the first n rows are used (lr_eval does the same).
  RUNS/prep.json: generation.<set> {asked, made, unstable, unread_generation, ...} (gen_long.status); sizes.<set>.clip {median_share {W1, W2, W3}, raw_steps,
    recount_equals_json} (lr_eval.clip_windows, Engineer record 4); sizes.<set>.V-gen_actions.passed (Coder's flag, narrative).
  --counts (runs/lehami_cloth/prep/counts.npz): px/<current set> for V-gen px. --m4f (runs/cloth_mid4/report_f/m4f_values.json): V-cont, C = mean of the
    three seeds' C_u_roll at pr420/a420, B = base_u_roll "DINO-WM mid4" (the same reading as lr_eval.vcont).
  Sets: a010 a026 a040 (small), a060 (small edge), ind (1.00x), a160 (large edge), a200 a248 a420 (large). A set without prep and eval is "만들지 않음".
Quantities (4): per row file and set, P_roll(k) = sum_ep roll(k) / sum_ep encdec(k); R_s(k) = sum_ep real(k); g(k) = ln P_roll(k) (small) or
  -ln P_roll(k) (large); d(k) = |ln(R_s(k) / R_edge(k))| with R_edge from a060 (small) or a160 (large) at the same k; windows W1 = k 1-9, W2 = 10-25,
  W3 = 26-50; u(W) = sum_{k in W} g(k) / sum_{k in W} d(k).
  Row value = mean over the row's kept seeds (12.2: G-long per seed; a seed failing G-long in W is left out of W; C and B need >= 2 kept seeds in W, else
  that row's W is "읽지 않음 (범위 안 gate, W)"; M likewise, narrative).
  Interval: per set one default_rng(0); multinomial episode weights (N draws over N episodes) for the out-of-range set first, then its edge set; the same
  weights for every row and seed; P, R, d recomputed per draw; 10,000 draws; 2.5 / 97.5 percentiles of D_W = u_B(W) - u_C(W).
Checks (5): V-read-long per set and window: sum_{ep, k in W} encdec / sum real in [0.90, 1.10]; V-real per set and window: share of (episode, k) cells
  with real >= 6 px is >= 0.90. Failing -> that set's W "읽지 않음 (V-read)" / "(V-real)". The edge set failing in W -> every set of that side in W is
  "읽지 않음 (끝 크기)" (12.3). G-long per row file and window: e(W) = |ln(sum_{ep, k in W} roll / sum encdec)| at ind <= 0.20.
  V-cont (narrative): W1 u_C, u_B at a420 beside the mid4 follow-up values (--m4f); |difference| > 0.10 -> note "새 data 의 W1 이 지금 data 와 다르다" (also
  added to the sentence; it does not stop the verdict).
  V-gen: mean Real px of model frames 0-12 per set vs the current set (counts.npz, same frames) within 10 %; the action statistics flag from prep.json; any
  failure -> verdict note "생성 설정의 차".
  Generation (13 (다)): unstable / asked > 0.30 (my value; prep.json's unread_generation must agree, else record problem) -> that set "읽지 않음 (생성)";
  for a420 or a160 -> H-long "가르지 못함 (생성)".
  Clip (14): prep.json's per-window median share (raw steps W1 15-59, W2 60-139, W3 140-264 checked; recount_equals_json must be true). W3 at a420 or a160
  > 0.50 -> sentence note "50 step 의 뒤쪽은 작업 공간의 끝에 닿은 움직임이 많다 (clip 비율 <value>)".
  Copy (narrative): frame 3's Enc-Dec px held, P(k) = sum px_encdec(frame 3) / sum px_encdec(frame 3 + k).
Marks (6, per window at a420): C 가 덜 옮긴다 = D >= 0.10, lo > 0, max u_C(kept seeds) < min u_B(kept seeds); 다르지 않다 = |D| < 0.05 and
  -0.10 <= lo, hi <= 0.10; C 가 더 옮긴다 = D <= -0.10, hi < 0, min u_C > max u_B; else 가르지 못함. The same marks for the other sizes as narrative.
H-long: W3 C 가 덜 옮긴다 -> 참 ("남는다"); 다르지 않다 -> 거짓 ("사라진다"); C 가 더 옮긴다 -> 거짓 ("뒤집힌다"); else or W3 not read -> 가르지 못함.
Sentence: "mid4 의 4.2 배 천에서, PT-C 가 DINO-WM 보다 천 크기를 덜 옮기는 차는 50 step 까지 <남는다 / 사라진다 / 뒤집힌다 / 가르지 못함> (새 cloth_sim 평가
  data, N episode, 저장 checkpoint 세 seed 씩)" + "25 step 까지는 <W2 mark>" + (W1 read and not "C 가 덜 옮긴다") "새 data 의 9 step 에서 차가 다시
  나오지 않았다" +
  left-out seeds + notes (clip, 생성 설정의 차).
Predictions (9; Analyst A1, A2): 1 W3 at a420 read; 2 W1 "C 가 덜 옮긴다"; 3 H-long 참; 4 "사라진다"; 5 B and C both pass G-long in W3 (all their seeds);
  A1 "뒤집힌다"; A2 ind passes V-read-long in W3.
Record problems (exit 3 after writing OUT): a row file without px/roll of a present set, shapes, non-finite roll in frames 4-53, different n between row
  files of a set, prep missing for an evaluated set, prep.json missing or without generation/clip fields, the unread flag or raw steps disagreeing.
Usage: CUDA_VISIBLE_DEVICES= envs/dino_wm/bin/python -I lr_read_v1.py RUNS STORE OUT_JSON [--m4f J] [--counts F] [--draws N (tests only)].
Prints only "wrote <path>".
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROWS = {"C": (0, 1, 2), "B": (1, 2, 3), "M": (0, 1, 2)}
SMALL = ["a010", "a026", "a040"]
LARGE = ["a200", "a248", "a420"]
EDGE = {"small": "a060", "large": "a160"}
ALL = SMALL + ["a060", "ind", "a160"] + LARGE
WIN = {"W1": (1, 9), "W2": (10, 25), "W3": (26, 50)}
RAW = {"W1": (15, 59), "W2": (60, 139), "W3": (140, 264)}
NR = "읽지 못함"
ROOT = Path("$DINO_WORK")
PROB = []


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def side(s):
    return "small" if s in SMALL else "large"


def kidx(w):
    a, b = WIN[w]
    return np.arange(a - 1, b)


def load_all(RUNS, STORE):
    """eval/<row>_s<k>.npz px/roll/<set> (n, 56), NaN outside model frames 4-53 -> columns 4..53 (k = 1..50); prep_<set>.npz px_real, px_encdec (n, 56)
    sliced to the n of the eval files (every row file of a set must have the same n)."""
    files, data, ref = {}, {}, {}
    names = [f"{r}_s{x}" for r, ss in ROWS.items() for x in ss] + ["R1_s0", "R1_s1", "R1_s2"]
    for n in names:
        p = RUNS / "eval" / f"{n}.npz"
        if p.exists():
            files[f"eval/{n}.npz"] = sha(p)
            z = np.load(p, allow_pickle=False)
            d = {}
            for k in z.files:
                if k.startswith("px/roll/"):
                    a = np.asarray(z[k], dtype=np.float64)
                    if a.ndim != 2 or a.shape[1] != 56:
                        PROB.append(f"{n}: {k} shape {a.shape}")
                        continue
                    if not np.all(np.isfinite(a[:, 4:54])):
                        PROB.append(f"{n}: {k} not finite in frames 4-53")
                    d[k] = a[:, 4:54]
            data[n] = d
    have = sorted({k.split("/")[-1] for d in data.values() for k in d})
    sets = []
    for s_ in ALL:
        pp = STORE / f"prep_{s_}.npz"
        if not pp.exists():
            if s_ in have:
                PROB.append(f"prep_{s_}.npz missing while eval files have {s_}")
            continue
        files[f"prep_{s_}.npz"] = sha(pp)
        z = np.load(pp, allow_pickle=False)
        real, enc = np.asarray(z["px_real"], np.float64), np.asarray(z["px_encdec"], np.float64)
        if real.shape != enc.shape or real.ndim != 2 or real.shape[1] != 56:
            PROB.append(f"prep_{s_}.npz shapes {real.shape} {enc.shape}")
            continue
        ns = {n: d[f"px/roll/{s_}"].shape[0] for n, d in data.items() if f"px/roll/{s_}" in d}
        if s_ not in have:
            ref[("real", s_)], ref[("encdec", s_)], ref[("real56", s_)] = real[:, 4:54], enc[:, 4:54], real
            ref[("enc56", s_)] = enc
            continue
        if len(set(ns.values())) != 1:
            PROB.append(f"{s_}: row files have different episode counts {ns}")
            continue
        n = list(ns.values())[0]
        if n > real.shape[0]:
            PROB.append(f"{s_}: eval has {n} episodes, prep has {real.shape[0]}")
            continue
        ref[("real", s_)], ref[("encdec", s_)] = real[:n, 4:54], enc[:n, 4:54]
        ref[("real56", s_)], ref[("enc56", s_)] = real[:n], enc[:n]
        sets.append(s_)
    for n, d in data.items():
        for s_ in sets:
            if f"px/roll/{s_}" not in d and not n.startswith("R1_"):
                PROB.append(f"{n}: key px/roll/{s_} missing")
    return files, data, ref, sets


def uwin(roll, enc, real, ereal, w, wt=None, wte=None):
    """u(W) with optional episode weights for the set (wt) and the edge set (wte)."""
    ki = kidx(w)
    if wt is None:
        wt = np.ones(roll.shape[0])
    if wte is None:
        wte = np.ones(ereal.shape[0])
    P = (wt @ roll[:, ki]) / (wt @ enc[:, ki])
    R = (wt @ real[:, ki]) / wt.sum()
    Re = (wte @ ereal[:, ki]) / wte.sum()
    d = np.abs(np.log(R / Re))
    return P, d


def gsign(s, P):
    return np.log(P) if side(s) == "small" else -np.log(P)


def mark6(D, lo, hi, uc, ub, de="C 가 덜 옮긴다", mo="C 가 더 옮긴다"):
    if not uc or not ub:
        return NR
    if D >= 0.10 and lo > 0 and max(uc) < min(ub):
        return de
    if abs(D) < 0.05 and -0.10 <= lo and hi <= 0.10:
        return "다르지 않다"
    if D <= -0.10 and hi < 0 and min(uc) > max(ub):
        return mo
    return "가르지 못함"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("store")
    ap.add_argument("out")
    ap.add_argument("--m4f", default=str(ROOT / "runs" / "cloth_mid4" / "report_f" / "m4f_values.json"))
    ap.add_argument("--counts", default=str(ROOT / "runs" / "lehami_cloth" / "prep" / "counts.npz"))
    ap.add_argument("--clip", default=None)
    ap.add_argument("--draws", type=int, default=10000)
    ap.add_argument("--r1-gate", default=None)
    ap.add_argument("--now", default=None)
    a = ap.parse_args()
    RUNS, STORE, OUT = Path(a.runs), Path(a.store), Path(a.out)
    R = {"meta": {"script_sha256": sha(__file__), "design": "long_rollout ca8271ae (2-6, 9, 12-15); clip file Lab 2026-12-08", "version": 4, "draws": a.draws}}
    files, data, ref, sets = load_all(RUNS, STORE)
    R["inputs_sha256"] = files
    pj = {}
    if (RUNS / "prep.json").exists():
        pj = json.load(open(RUNS / "prep.json"))
        files["prep.json"] = sha(RUNS / "prep.json")
    elif sets:
        PROB.append("prep.json missing")
    R["sets"] = {s: ("있음" if s in sets else "만들지 않음") for s in ALL}

    # generation (13 다) and clip (14) from prep.json (gen_long.status, lr_eval.clip_windows)
    gst = pj.get("generation") or {}
    R["generation status (서술)"] = gst
    gen_unread = {}
    for s_ in sets:
        info = gst.get(s_) or {}
        asked, uns = info.get("asked"), info.get("unstable")
        if asked is None or uns is None:
            PROB.append(f"prep.json generation: asked or unstable missing for {s_}")
            continue
        mine = bool(asked and uns / asked > 0.30)
        if mine != bool(info.get("unread_generation")):
            PROB.append(f"prep.json generation: unread_generation differs from unstable/asked for {s_}")
        if mine:
            gen_unread[s_] = f"읽지 않음 (생성): 불안정 {uns}/{asked}"
    R["generation (13)"] = {s_: gen_unread.get(s_, "읽음") for s_ in sets}
    # clip (14) from prep_clip_v2.json (version 3: the generation rule, float64 |d| > 1e-12; Lab 2026-12-08, Engineer record 12)
    clip = {}
    cp_ = Path(a.clip) if a.clip else RUNS / "prep_clip_v2.json"
    cj = {}
    if cp_.exists():
        files["prep_clip_v2.json"] = sha(cp_)
        cj = json.load(open(cp_))
    elif sets:
        PROB.append("prep_clip_v2.json missing")
    if cj:
        rs0 = {w: tuple(v) for w, v in (cj.get("raw_steps") or {}).items()}
        if rs0 != {w: tuple(v) for w, v in RAW.items()}:
            PROB.append("prep_clip_v2.json raw_steps differ from W1 15-59, W2 60-139, W3 140-264")
    for s_ in (sets if cj else []):
        c = (cj.get("sizes") or {}).get(s_) or {}
        ms = c.get("median_share") or {}
        if not ms or c.get("recount_equals_json") is not True:
            PROB.append(f"prep_clip_v2.json for {s_}: median_share missing or recount_equals_json not true")
            continue
        if c.get("dtype") != "float64" or c.get("tol") is None or abs(float(c["tol"]) - 1e-12) > 1e-18:
            PROB.append(f"prep_clip_v2.json for {s_}: rule is not float64, tol 1e-12")
        rs = {w: tuple(v) for w, v in (c.get("raw_steps") or {}).items()}
        if rs != {w: tuple(v) for w, v in RAW.items()}:
            PROB.append(f"prep_clip_v2.json raw_steps for {s_} differ")
        ps = (cj.get("prep_sha256") or {}).get(s_)
        if ps is None or ps != files.get(f"prep_{s_}.npz"):
            PROB.append(f"prep_clip_v2.json prep_sha256 for {s_} differs from STORE/prep_{s_}.npz")
        cl = np.asarray(c.get("clipped") or [], dtype=np.float64)
        if cl.ndim != 2 or cl.shape[0] != c.get("episodes") or cl.shape[1] < 265:
            PROB.append(f"prep_clip_v2.json clipped shape for {s_}: {cl.shape}")
        else:
            mine = {w: float(np.median(cl[:, lo:hi + 1].mean(axis=1))) for w, (lo, hi) in RAW.items()}
            if any(ms.get(w) is None or abs(mine[w] - float(ms[w])) > 1e-12 for w in WIN):
                PROB.append(f"prep_clip_v2.json median_share for {s_} differs from its clipped array")
        clip[s_] = {w: ms.get(w) for w in WIN}
    R["clip median (14)"] = clip

    # checks per set and window
    vread, vreal = {}, {}
    for s in sets:
        if ("real", s) not in ref or ("encdec", s) not in ref:
            continue
        enc, real = ref[("encdec", s)], ref[("real", s)]
        for w in WIN:
            ki = kidx(w)
            r = enc[:, ki].sum() / real[:, ki].sum()
            vread[(s, w)] = (float(r), bool(0.90 <= r <= 1.10))
            sh = float((real[:, ki] >= 6).mean())
            vreal[(s, w)] = (sh, bool(sh >= 0.90))
    R["V-read-long"] = {f"{s} {w}": {"ratio": v[0], "pass": v[1]} for (s, w), v in vread.items()}
    R["V-real"] = {f"{s} {w}": {"share >= 6 px": v[0], "pass": v[1]} for (s, w), v in vreal.items()}

    def set_state(s, w):
        if s in gen_unread:
            return gen_unread[s]
        e = EDGE[side(s)] if s in SMALL + LARGE else None
        for x, why in ((s, ""), (e, "끝 크기")):
            if x is None:
                continue
            if x not in sets:
                return "읽지 못함 (끝 크기 없음)" if why else "만들지 않음"
            if x in gen_unread:
                return "읽지 않음 (끝 크기)" if why else gen_unread[x]
            if (x, w) not in vread:
                return NR
            if not vread[(x, w)][1]:
                return "읽지 않음 (끝 크기)" if why else "읽지 않음 (V-read)"
            if not vreal[(x, w)][1]:
                return "읽지 않음 (끝 크기)" if why else "읽지 않음 (V-real)"
        return None

    # G-long per row file and window
    glong = {}
    for n, d in data.items():
        if n == "copy" or "ind" not in sets or f"px/roll/ind" not in d:
            continue
        for w in WIN:
            ki = kidx(w)
            e = abs(np.log(d["px/roll/ind"][:, ki].sum() / ref[("encdec", "ind")][:, ki].sum()))
            glong[(n, w)] = (float(e), bool(e <= 0.20))
    R["G-long"] = {f"{n} {w}": {"e": v[0], "pass": v[1]} for (n, w), v in glong.items()}

    def kept(row, w):
        ss = [s for s in ROWS[row] if f"{row}_s{s}" in data and glong.get((f"{row}_s{s}", w), (0, False))[1]]
        out = [s for s in ROWS[row] if s not in ss]
        return ss, out

    # u and marks
    U = {}
    rng_cache = {}
    for s in [x for x in SMALL + LARGE if x in sets]:
        e = EDGE[side(s)]
        rec = {}
        for w in WIN:
            st = set_state(s, w)
            if st is not None:
                rec[w] = {"state": st}
                continue
            pt = {}
            dpt = None
            for n, dd in data.items():
                if f"px/roll/{s}" not in dd:
                    continue
                P, d = uwin(dd[f"px/roll/{s}"], ref[("encdec", s)], ref[("real", s)], ref[("real", e)], w)
                pt[n] = float(gsign(s, P).sum() / d.sum())
                dpt = float(d.sum())
            rows = {}
            for row in ROWS:
                ss, out = kept(row, w)
                vals = [pt[f"{row}_s{x}"] for x in ss if f"{row}_s{x}" in pt]
                rows[row] = {"kept seeds": ss, "left out": {str(x): ("G-long" if f"{row}_s{x}" in data else "file 없음") for x in out},
                             "seed values": {str(x): pt[f"{row}_s{x}"] for x in ss if f"{row}_s{x}" in pt},
                             "u": float(np.mean(vals)) if len(vals) >= 2 else None,
                             "state": None if len(vals) >= 2 else f"읽지 않음 (범위 안 gate, {w})"}
            rec[w] = {"rows": rows, "per file u": pt, "sum d": dpt}
        U[s] = rec

    # bootstrap D_W = u_B - u_C (and M narrative) per set
    for s, rec in U.items():
        e = EDGE[side(s)]
        n1, n2 = ref[("real", s)].shape[0], ref[("real", e)].shape[0]
        rng = np.random.default_rng(0)
        W1s = rng.multinomial(n1, np.full(n1, 1.0 / n1), size=a.draws).astype(np.float64)
        W2s = rng.multinomial(n2, np.full(n2, 1.0 / n2), size=a.draws).astype(np.float64)
        for w, r in rec.items():
            if "rows" not in r:
                continue
            rows = r["rows"]
            if rows["C"]["u"] is None or rows["B"]["u"] is None:
                r["D (B - C)"] = {"mark": "읽지 않음 (범위 안 gate, %s)" % w}
            else:
                ki = kidx(w)
                enc, real, ereal = ref[("encdec", s)][:, ki], ref[("real", s)][:, ki], ref[("real", e)][:, ki]
                Ewt = W1s @ enc
                d = np.abs(np.log(((W1s @ real) / W1s.sum(1, keepdims=True)) / ((W2s @ ereal) / W2s.sum(1, keepdims=True)))).sum(axis=1)

                def ub(row):
                    acc = []
                    for x in rows[row]["kept seeds"]:
                        P = (W1s @ data[f"{row}_s{x}"][f"px/roll/{s}"][:, ki]) / Ewt
                        acc.append(gsign(s, P).sum(axis=1) / d)
                    return np.mean(acc, axis=0)

                bC, bB = ub("C"), ub("B")
                D = rows["B"]["u"] - rows["C"]["u"]
                lo, hi = np.percentile(bB - bC, [2.5, 97.5])
                r["D (B - C)"] = {"D": D, "lo": float(lo), "hi": float(hi),
                                  "mark": mark6(D, lo, hi, list(rows["C"]["seed values"].values()), list(rows["B"]["seed values"].values()))}
                if rows["M"]["u"] is not None:
                    bM = ub("M")
                    DM = rows["M"]["u"] - rows["C"]["u"]
                    lo2, hi2 = np.percentile(bM - bC, [2.5, 97.5])
                    r["D (M - C, 서술)"] = {"D": DM, "lo": float(lo2), "hi": float(hi2),
                                           "mark": mark6(DM, lo2, hi2, list(rows["C"]["seed values"].values()),
                                                         list(rows["M"]["seed values"].values()))}
    R["u and marks"] = U

    # R1 narrative row (design 17)
    import datetime as _dt
    DL = _dt.datetime(2026, 12, 9, 4, 0, tzinfo=_dt.timezone.utc)
    now = _dt.datetime.fromisoformat(a.now.replace("Z", "+00:00")) if a.now else _dt.datetime.now(_dt.timezone.utc)
    r1g = {}
    if a.r1_gate and Path(a.r1_gate).exists():
        files[Path(a.r1_gate).name] = sha(a.r1_gate)
        r1g = json.load(open(a.r1_gate))
    passing = set(int(x) for x in r1g.get("R1_passing_seeds", []))
    r1st = {}
    for sd in (0, 1, 2):
        f = RUNS / "eval" / f"R1_s{sd}.npz"
        if not r1g:
            r1st[sd] = NR + " (기전 gate 의 file 없음)"
        elif sd not in passing:
            r1st[sd] = "읽지 않음 (기전 gate)"
        elif not f.exists():
            r1st[sd] = "마감 뒤" if now > DL else NR
        elif _dt.datetime.fromtimestamp(f.stat().st_mtime, _dt.timezone.utc) > DL:
            r1st[sd] = "마감 뒤"
        else:
            r1st[sd] = "read"
    R1out = {"seed state": {str(k): v for k, v in r1st.items()}, "reading_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ")}
    bW = {}
    for sd in (0, 1, 2):
        n = f"R1_s{sd}"
        if r1st[sd] == "read" and n in data and "px/roll/ind" in data[n] and "ind" in sets:
            bW[sd] = {w: float(np.log(data[n]["px/roll/ind"][:, kidx(w)].sum() / ref[("encdec", "ind")][:, kidx(w)].sum())) for w in WIN}
    R1out["b(W) at 1.00 (seed)"] = {str(k): v for k, v in bW.items()}
    rows17 = {}
    for s, rec in U.items():
        e = EDGE[side(s)]
        n1, n2 = ref[("real", s)].shape[0], ref[("real", e)].shape[0]
        rng = np.random.default_rng(0)
        W1s = rng.multinomial(n1, np.full(n1, 1.0 / n1), size=a.draws).astype(np.float64)
        W2s = rng.multinomial(n2, np.full(n2, 1.0 / n2), size=a.draws).astype(np.float64)
        rows17[s] = {}
        for w, r in rec.items():
            if "rows" not in r:
                rows17[s][w] = {"state": r.get("state")}
                continue
            pt = r["per file u"]
            kept = [sd for sd in (0, 1, 2) if r1st[sd] == "read" and glong.get((f"R1_s{sd}", w), (0, False))[1] and f"R1_s{sd}" in pt]
            why = {str(sd): ("G-long" if r1st[sd] == "read" else r1st[sd]) for sd in (0, 1, 2) if sd not in kept}
            vals = {str(sd): pt[f"R1_s{sd}"] for sd in kept}
            out = {"kept seeds": kept, "left out": why, "seed values": vals,
                   "b(W) at 1.00 (kept seeds)": {str(sd): bW[sd][w] for sd in kept if sd in bW},
                   "b(W) mean": float(np.mean([bW[sd][w] for sd in kept if sd in bW])) if kept else None}
            tail = {3: "세 seed", 2: "두 seed, " + ", ".join(f"seed {k} 는 {v}" for k, v in why.items()), 1: "seed 하나"}.get(len(kept))
            out["tag"] = tail
            if not kept:
                out["u"] = None
                rows17[s][w] = out
                continue
            out["u"] = float(np.mean(list(vals.values())))
            if len(kept) >= 2:
                ki = kidx(w)
                enc, real, ereal = ref[("encdec", s)][:, ki], ref[("real", s)][:, ki], ref[("real", e)][:, ki]
                Ewt = W1s @ enc
                dd = np.abs(np.log(((W1s @ real) / W1s.sum(1, keepdims=True)) / ((W2s @ ereal) / W2s.sum(1, keepdims=True)))).sum(axis=1)

                def ubn(names):
                    acc = []
                    for nm in names:
                        P = (W1s @ data[nm][f"px/roll/{s}"][:, ki]) / Ewt
                        acc.append(gsign(s, P).sum(axis=1) / dd)
                    return np.mean(acc, axis=0)

                bR1 = ubn([f"R1_s{sd}" for sd in kept])
                for refrow in ("C", "B"):
                    rr = r["rows"][refrow]
                    if rr["u"] is None:
                        out[f"{refrow} - R1"] = {"u_ref": None, "ref seed values": rr["seed values"], "mark": f"표시 없음 ({refrow} 의 {w} 를 읽지 않음, 값만)"}
                        continue
                    bref = ubn([f"{refrow}_s{x}" for x in rr["kept seeds"]])
                    D = rr["u"] - out["u"]
                    lo, hi = np.percentile(bref - bR1, [2.5, 97.5])
                    mk = mark6(D, lo, hi, list(vals.values()), list(rr["seed values"].values()), de="R1 이 덜 옮긴다", mo="R1 이 더 옮긴다")
                    note = ("범위 안에서도 천을 크게 그리는 치우침과 가르지 않음" if mk == "R1 이 덜 옮긴다" and kept and all(bW.get(sd, {}).get(w, 0) > 0 for sd in kept) else None)
                    out[f"{refrow} - R1"] = {"u_ref": rr["u"], "D": float(D), "lo": float(lo), "hi": float(hi), "mark": mk, "note": note}
            rows17[s][w] = out
    R1out["rows"] = rows17
    R["R1 (17, 서술)"] = R1out

    # u(k) curves (narrative): per row mean over present files, k = 1..50
    curves = {}
    for s in [x for x in SMALL + LARGE if x in sets]:
        e = EDGE[side(s)]
        if ("real", e) not in ref:
            continue
        R_s, R_e = ref[("real", s)].mean(0), ref[("real", e)].mean(0)
        dk = np.abs(np.log(R_s / R_e))
        cs = {}
        for n, dd in data.items():
            if f"px/roll/{s}" in dd:
                P = dd[f"px/roll/{s}"].sum(0) / ref[("encdec", s)].sum(0)
                cs[n] = (gsign(s, P) / dk).tolist()
        curves[s] = {"d(k)": dk.tolist(), "u(k)": cs}
    for s_ in curves:
        e = EDGE[side(s_)]
        enc56 = ref[("enc56", s_)]
        P = enc56[:, 3].sum() / enc56[:, 4:54].sum(0)
        curves[s_]["u(k)"]["copy (frame 3 그대로, 서술)"] = (gsign(s_, P) / np.array(curves[s_]["d(k)"])).tolist()
    R["u(k) curves (서술)"] = curves
    if "a010" in sets and "a060" not in sets:
        R["0.10x g only (12.4)"] = True

    # verdict
    notes = []
    # V-gen (5, 13): mean Real px of model frames 0-12 vs the current set (counts.npz), action statistics from prep.json (Coder's flag, 서술)
    CUR = {"a010": "ln1/a010", "a420": "pr420/a420", **{x: f"nine/{x}" for x in ("a026", "a040", "a060", "ind", "a160", "a200", "a248")}}
    off = {}
    if Path(a.counts).exists() and sets:
        files["counts.npz"] = sha(a.counts)
        cz = np.load(a.counts, allow_pickle=False)
        for s_ in sets:
            m_new = float(ref[("real56", s_)][:, :13].mean())
            m_cur = float(np.asarray(cz[f"px/{CUR[s_]}"], np.float64)[:, :13].mean())
            act = (((pj.get("sizes") or {}).get(s_) or {}).get("V-gen_actions") or {}).get("passed")
            cur_ep = np.asarray(cz[f"px/{CUR[s_]}"], np.float64)[:, :13].mean(1)
            se = float(cur_ep.std(ddof=1) / cur_ep.mean() / np.sqrt(ref[("real56", s_)].shape[0]))
            off[s_] = {"new": m_new, "current": m_cur, "rel": m_new / m_cur - 1, "px pass": abs(m_new / m_cur - 1) <= 0.10,
                       "sample error (current CV / sqrt N, 15)": se, "actions pass (Coder, 서술)": act}
    R["V-gen"] = off
    if any((not v["px pass"]) or v["actions pass (Coder, 서술)"] is False for v in off.values()):
        bad = [f"{x} {v['rel']:+.2f} (표본 오차 {v['sample error (current CV / sqrt N, 15)']:.2f})" for x, v in off.items() if not v["px pass"]]
        notes.append("생성 설정의 차" + (" (" + ", ".join(bad) + ")" if bad else ""))
    marks = {}
    s = "a420"
    for w in WIN:
        if s not in U:
            marks[w] = "만들지 않음" if s not in sets else NR
            continue
        r = U[s][w]
        marks[w] = r.get("state") or r["D (B - C)"]["mark"]
    if Path(a.m4f).exists() and "a420" in U and "rows" in U["a420"]["W1"]:
        files["m4f_values.json"] = sha(a.m4f)
        o = (json.load(open(a.m4f)).get("sizes") or {}).get(CUR["a420"]) or {}
        cv = [o["seeds"][k_]["C_u_roll"]["value"] for k_ in sorted(o.get("seeds") or {}) if (o["seeds"][k_].get("C_u_roll") or {}).get("value") is not None]
        old_c = float(np.mean(cv)) if cv else None
        old_b = ((o.get("base_u_roll") or {}).get("DINO-WM mid4") or {}).get("value")
        rw = U["a420"]["W1"]["rows"]
        vc = {"new u_C": rw["C"]["u"], "new u_B": rw["B"]["u"], "mid4 u_C": old_c, "mid4 u_B": old_b, "note": None}
        if None not in (vc["new u_C"], vc["new u_B"], old_c, old_b) and (abs(vc["new u_C"] - old_c) > 0.10 or abs(vc["new u_B"] - old_b) > 0.10):
            vc["note"] = "새 data 의 W1 이 지금 data 와 다르다"
        R["V-cont (서술)"] = vc
    m3 = marks["W3"]
    if "a420" in gen_unread or "a160" in gen_unread:
        H = "가르지 못함 (생성)"
    elif m3 == "C 가 덜 옮긴다":
        H = "참"
    elif m3 == "다르지 않다":
        H = "거짓 (사라진다)"
    elif m3 == "C 가 더 옮긴다":
        H = "거짓 (뒤집힌다)"
    else:
        H = "가르지 못함"
    word = {"참": "남는다", "거짓 (사라진다)": "사라진다", "거짓 (뒤집힌다)": "뒤집힌다"}.get(H, H)
    nN = ref[("real", "a420")].shape[0] if ("real", "a420") in ref else None
    sent = f"mid4 의 4.2 배 천에서, PT-C 가 DINO-WM 보다 천 크기를 덜 옮기는 차는 50 step 까지 {word} (새 cloth_sim 평가 data, {nN} episode, 저장 checkpoint 세 seed 씩)"
    sent += f". 25 step 까지는 {marks['W2']}"
    if marks["W1"] in ("다르지 않다", "C 가 더 옮긴다", "가르지 못함"):
        sent += ". 새 data 의 9 step 에서 차가 다시 나오지 않았다"
    if "a420" in U and "rows" in U["a420"]["W3"]:
        lo_ = []
        for row in ("C", "B"):
            lo_ += [f"{row} seed {x} ({why})" for x, why in U["a420"]["W3"]["rows"][row]["left out"].items()]
        if lo_:
            sent += ". W3 에서 뺀 seed: " + ", ".join(lo_)
    cw = [clip[x]["W3"] for x in ("a420", "a160") if x in clip]
    if cw and max(cw) > 0.50:
        sent += f". 50 step 의 뒤쪽은 작업 공간의 끝에 닿은 움직임이 많다 (clip 비율 {max(cw):.2f})"
    if (R.get("V-cont (서술)") or {}).get("note"):
        sent += ". " + R["V-cont (서술)"]["note"]
    if notes:
        sent += ". " + ", ".join(notes)
    R["marks at 4.2x"] = marks
    R["H-long"] = {"verdict": H, "sentence": sent}

    # predictions
    p = {}
    p["1"] = marks["W3"] in ("C 가 덜 옮긴다", "다르지 않다", "C 가 더 옮긴다", "가르지 못함")
    p["2"] = marks["W1"] == "C 가 덜 옮긴다" if marks["W1"] not in (NR, "만들지 않음") and not marks["W1"].startswith("읽지") else NR
    dec = not H.startswith("가르지") or m3 == "가르지 못함"
    p["3"] = H == "참" if dec else NR
    p["4"] = H == "거짓 (사라진다)" if dec else NR
    p["A1"] = H == "거짓 (뒤집힌다)" if dec else NR
    allfiles = all(f"{r}_s{x}" in data for r in ("C", "B") for x in ROWS[r])
    p["5"] = all(glong.get((f"{r}_s{x}", "W3"), (0, False))[1] for r in ("C", "B") for x in ROWS[r]) if allfiles else NR
    p["A2"] = vread[("ind", "W3")][1] if ("ind", "W3") in vread else NR
    R["predictions (9, A1, A2)"] = p
    R["record problems"] = PROB
    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump(R, open(OUT, "w"), ensure_ascii=False, indent=1)
    print(f"wrote {OUT}")
    if PROB:
        print("RECORD PROBLEM: " + "; ".join(PROB[:5]), file=sys.stderr)
        sys.exit(3)


if __name__ == "__main__":
    main()
