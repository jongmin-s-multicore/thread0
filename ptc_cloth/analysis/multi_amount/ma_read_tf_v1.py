"""VERSION 1 of the teacher-forcing reader (design results/lab/design/20261209_multi_amount/design.md 38-39, df01ac09; written before any
PT-C-TF value). Analyst (2026-12-09).
Rows (seed 0, sand_sim, one folder DS = runs/multi_amount/sand): PTCTF_single, PTCTF_multi (new, e26-e30, Coder1's message 2026-12-09T03:0xZ:
  eval/PTCTF_<cell>_e<k>.npz, run_status_PTCTF_<cell>.json, meta "row" PTCTF_<cell>, checkpoint.path with "PTCTF_sand_<cell>_s0"), and the seed-0
  rows PTC_single, PTC_multi, DINOWM_single, DINOWM_multi of the same folder (read by version 5 before; read again here for the pairs).
No deadline (36.0). Measurement decoder as ma_read_v7 (vdecode_v2.json for sand; else vdecode.json); not passed -> verdicts "읽지 못함 (측정
  decoder 의 V-decode 를 넘지 못함)"; _tok files -> "읽지 못함 (측정 decoder 없음)".
Gate (4.2, 27-31, 33), V-read, small-difference columns, G-long (12.2, per row), R-bar, intervals and marks: version 5's rules unchanged (one seed;
  4.3 marks; per amount a new default_rng(0), weights for amount a then 1.0, the same weights for every row and checkpoint and window). No V-frame (38.2).
Comparisons (38.4; the verdict cell is a200 W1; the other amounts and windows are narrative):
  H-TF-sand (multi):  D = R(PTCTF_multi) - R(PTC_multi), X = "TF";  참 = "TF 가 더 지킨다", 거짓 = 다르지 않다 or "TF 가 덜 지킨다".
  H-TF-sand (single): D = R(PTCTF_single) - R(PTC_single), X = "TF".
  H-width-TF:         D = R(PTCTF_multi) - R(PTCTF_single), X = "multi".
  narrative: PT-C-TF vs DINO-WM (same training amounts), X = "PT-C-TF".
Caveats (38.3 as read by 39; only on the two TF - PT-C comparisons, never on H-width-TF; they do not block the verdict):
  b_a(W) = mean over the window's columns (P_EncDec-0 steps left out) of ln(P_roll(a,k) / P_EncDec(a,k)), P = episode mean, per checkpoint, row =
    mean over checkpoints; written for every row at its training amounts (and at every amount as narrative). Caveat 1 on a cell marked
    "TF 가 더 지킨다" in window W: b_TF(a, W) > 0 at every training amount a of the TF row and b_TF(a, W) > b_pair(a, W) at every such a ->
    "범위 안에서 크게 그리는 치우침과 가르지 않음".
  m_a(W) = sum over episodes and the window's columns of move/pred / sum of move/real (keys move/pred/<a>, move/real/<a>, (n, 55), NaN at 0-3), per
    checkpoint, row = mean over checkpoints; TF rows (and the pair rows when --pair-move DIR is given: DIR/PTC_<cell>_e<k>.npz with the same keys;
    narrative, with the relative difference of that folder's R-bar (a200, W1) to the verdict files' R-bar, 1e-3 line). Caveat 2 on a cell marked
    "TF 가 더 지킨다" (any window): m_TF(W1) < 0.5 at a200 or at any training amount of the TF row -> "덜 움직여 양이 남는 것과 가르지 않음".
  copy (narrative): P_copy(a, k) = episode mean of px/encdec/<a>[:, 3] for every k; R-bar of copy and e of copy (W1) with the same columns.
Sentence: "sand_sim 의 2 배 모래에서 teacher forcing 으로 학습한 PT-C (<양 셋|한 양>) 는 rollout loss 로 학습한 PT-C (<…>) 와 견주어 <mark> (seed
  하나, 예비[; caveats]). 25 step 까지는 <W2>, 50 step 까지는 <W3>"; H-width-TF: "… teacher forcing 으로 학습한 PT-C 는 양 셋으로 학습한 것이 한 양으로
  학습한 것과 견주어 <mark> …".
Predictions (predictions.md 13-17): 13 both TF rows "ok"; 14, 15, 16 the verdicts 참; 17 (Analyst's reading): over the two H-TF-sand verdict cells
  (a200 W1) marked "TF 가 더 지킨다", every such cell has at least one caveat -> True, some cell has none -> False; no such cell -> "해당 없음".
Record problems (exit 3 after writing OUT): version 5's shape, episode, real/encdec/edge/clip equality checks over all read files; a TF file whose meta
  row is not its row or whose checkpoint path lacks "PTCTF_sand_"; TF files without move keys; --pair-move files without them.
Usage: CUDA_VISIBLE_DEVICES= envs/dino_wm/bin/python -I ma_read_tf_v1.py DS OUT_JSON [--pair-move DIR] [--draws N (tests only)].
"""
import argparse
import datetime as dt
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

ROWS = {"PTC_single": 5, "PTC_multi": 5, "DINOWM_single": 2, "DINOWM_multi": 2, "PTCTF_single": 5, "PTCTF_multi": 5}
CKPTS = {r: ([f"e{k}" for k in range(26, 31)] if r.startswith("PTC") else ["e14", "e15"]) for r in ROWS}
TRAIN = {"single": ["a100"], "multi": ["a075", "a100", "a150"]}
AMTS = ["a050", "a075", "a100", "a125", "a150", "a200", "a300"]
WIN = {"W1": (4, 12), "W2": (13, 28), "W3": (29, 53)}
NR = "읽지 못함"
PATCH = 256.0
PROB = []
NAME = {"PTC_single": "PT-C single", "PTC_multi": "PT-C multi", "DINOWM_single": "DINO-WM single", "DINOWM_multi": "DINO-WM multi",
        "PTCTF_single": "PT-C-TF single", "PTCTF_multi": "PT-C-TF multi"}
COMP = {"H-TF-sand (multi)": ("PTCTF_multi", "PTC_multi", "TF"), "H-TF-sand (single)": ("PTCTF_single", "PTC_single", "TF"),
        "H-width-TF": ("PTCTF_multi", "PTCTF_single", "multi"),
        "PT-C-TF vs DINO-WM (multi, 서술)": ("PTCTF_multi", "DINOWM_multi", "PT-C-TF"),
        "PT-C-TF vs DINO-WM (single, 서술)": ("PTCTF_single", "DINOWM_single", "PT-C-TF")}
TFPAIR = {"H-TF-sand (multi)", "H-TF-sand (single)"}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def amt(a):
    return int(a[1:]) / 100.0


def cols(w):
    a, b = WIN[w]
    return np.arange(a, b + 1)


def mark(D, lo, hi, x):
    if not all(np.isfinite([D, lo, hi])):
        return "가르지 못함"
    if D >= 0.10 and lo > 0:
        return f"{x} 가 더 지킨다"
    if abs(D) < 0.05 and -0.10 <= lo and hi <= 0.10:
        return "다르지 않다"
    if D <= -0.10 and hi < 0:
        return f"{x} 가 덜 지킨다"
    return "가르지 못함"


def verdict(m, x):
    if m == f"{x} 가 더 지킨다":
        return "참"
    if m in ("다르지 않다", f"{x} 가 덜 지킨다"):
        return "거짓"
    return "가르지 못함" if m.startswith("가르지 못함") else m


def e_of(roll, enc, c):
    pr, pe = roll[:, c].mean(0), enc[:, c].mean(0)
    nv = int(np.sum(pr == 0))
    if nv:
        return float("inf"), nv
    return float(np.mean(np.abs(np.log(pr / pe)))), 0


def gate_ckpt(d, kind, zenc, tool_amt):
    out, ok, tool = {}, True, False
    for a in TRAIN[kind]:
        if a in tool_amt:
            out[a] = {"state": "읽지 않음 (도구)", "why": tool_amt[a]}
            tool = True
            continue
        c = np.array([k for k in cols("W1") if k not in zenc.get(a, set())])
        enc, roll = (np.asarray(d[f"px/{q}/{a}"], np.float64) for q in ("encdec", "roll"))
        e, nv = e_of(roll, enc, c)
        cw = cols("W1")
        z1, cp = np.asarray(d[f"z1/{a}"], np.float64), np.asarray(d[f"z1copy/{a}"], np.float64)
        with np.errstate(all="ignore"):
            e1v = np.nanmean(z1[:, cw], 1) / np.nanmean(cp[:, cw], 1)
        e1 = float(e1v.mean()) if np.isfinite(e1v).all() else float("nan")
        pz = bool(e <= 0.10 and np.isfinite(e1) and e1 <= 0.80)
        out[a] = {"G2_e": e, "G2_vanished_steps": nv, "G2_steps": int(len(c)), "G3_E1": e1, "passed": pz}
        ok = ok and pz
    out["passed_nontool"] = ok
    out["tool"] = tool
    return out


def wmean(W, X, c):
    if W is None:
        return X[:, c].mean(0)
    return (W @ X[:, c]) / X.shape[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ds")
    ap.add_argument("out")
    ap.add_argument("--pair-move", default=None)
    ap.add_argument("--draws", type=int, default=10000)
    A = ap.parse_args()
    DS, OUT = Path(A.ds), Path(A.out)
    R = {"meta": {"script_sha256": sha(__file__), "design": "multi_amount df01ac09 (38-39; 4.1-4.4, 12.2, 23, 27-37)", "version": "tf 1",
                  "draws": A.draws, "reading_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "dataset": "sand_sim", "seed": 0}}
    files = {}
    ev = DS / "eval"
    data, metas, kinds = {}, {}, {}
    for r in ROWS:
        ps = []
        for c in CKPTS[r]:
            full, tok = ev / f"{r}_{c}.npz", ev / f"{r}_{c}_tok.npz"
            if full.exists():
                ps.append((c, full, "full"))
            elif tok.exists():
                ps.append((c, tok, "tok"))
        stp = ev / f"run_status_{r}.json"
        if stp.exists():
            files[str(stp.relative_to(DS))] = sha(stp)
        rec = {"files": [p.name for _, p, _ in ps], "status": "ok" if len(ps) == len(CKPTS[r]) else "missing"}
        ck = {}
        if rec["status"] == "ok":
            for c, p, k in ps:
                lab = f"{r}_{c}"
                kinds[lab] = k
                files[str(p.relative_to(DS))] = sha(p)
                z = np.load(p, allow_pickle=False)
                d = {q: np.asarray(z[q]) for q in z.files if q != "meta"}
                try:
                    m = json.loads(str(z["meta"])) if "meta" in z.files else None
                except Exception:
                    m = None
                if not isinstance(m, dict):
                    PROB.append(f"{p.name}: meta missing or not json")
                elif r.startswith("PTCTF"):
                    if m.get("row") != r:
                        PROB.append(f"{p.name}: meta row {m.get('row')}")
                    cpth = (m.get("checkpoint") or {}).get("path", "") if isinstance(m.get("checkpoint"), dict) else str(m.get("checkpoint", ""))
                    if "PTCTF_sand_" not in cpth:
                        PROB.append(f"{p.name}: checkpoint path without PTCTF_sand_")
                metas[lab] = m
                ck[lab] = d
        rec["checkpoints"] = sorted(ck)
        data[r] = (rec, ck)
    R["inputs_sha256"] = files
    R["rows"] = {r: rec for r, (rec, _) in data.items()}

    # shapes and equality (version 5)
    present = None
    for r, (rec, ck) in data.items():
        for lab, d in ck.items():
            have = {a for a in AMTS if f"z1/{a}" in d}
            for a in ("a100", "a200"):
                if a not in have:
                    PROB.append(f"{lab}: {a} missing")
            present = have if present is None else present & have
            extra = sorted({k.split("/")[-1] for k in d if re.match(r".*/a\d{3}$", k)} - set(AMTS))
            if extra:
                PROB.append(f"{lab}: unknown amount keys {extra}")
    present = sorted(present or [], key=amt)
    ref = {}
    for r, (rec, ck) in data.items():
        for lab, d in ck.items():
            for a in present:
                need = ("px/real", "z1", "z1copy", "edge", "clip", "tokmse") + (("px/encdec", "px/roll", "px/one") if kinds[lab] == "full" else ())
                need = need + (("move/pred", "move/real") if r.startswith("PTCTF") else ())
                for q in need:
                    k = f"{q}/{a}"
                    if k not in d:
                        PROB.append(f"{lab}: {k} missing")
                    elif d[k].ndim != 2 or d[k].shape[1] != 55:
                        PROB.append(f"{lab}: {k} shape {d[k].shape}")
                if f"episodes/{a}" not in d:
                    PROB.append(f"{lab}: episodes/{a} missing")
                    continue
                if a not in ref:
                    ref[a] = {q: d[f"{q}/{a}"] for q in ("episodes", "px/real", "px/encdec", "edge", "clip") if f"{q}/{a}" in d}
                else:
                    if not np.array_equal(ref[a]["episodes"], d[f"episodes/{a}"]):
                        PROB.append(f"{lab}: episodes/{a} differ from the first file")
                    for q in ("px/real", "px/encdec"):
                        if q in ref[a] and f"{q}/{a}" in d and not np.allclose(ref[a][q], d[f"{q}/{a}"], rtol=1e-6, atol=0, equal_nan=True):
                            PROB.append(f"{lab}: {q}/{a} differs from the first file")
                        if q not in ref[a] and f"{q}/{a}" in d:
                            ref[a][q] = d[f"{q}/{a}"]
                    for q in ("edge", "clip"):
                        if q in ref[a] and f"{q}/{a}" in d and not np.array_equal(ref[a][q], d[f"{q}/{a}"]):
                            PROB.append(f"{lab}: {q}/{a} differs from the first file")
                if f"px/roll/{a}" in d and d[f"px/roll/{a}"].ndim == 2 and not np.all(np.isfinite(d[f"px/roll/{a}"][:, 4:55])):
                    PROB.append(f"{lab}: px/roll/{a} not finite in columns 4-54")
    zenc = {a: set(int(k) for k in np.where(np.asarray(ref[a]["px/encdec"], np.float64).mean(0) == 0)[0]) for a in present if "px/encdec" in ref[a]}
    tool_amt = {a: "P_EncDec 0" for a in zenc if len(set(cols("W1").tolist()) - zenc[a]) < 4}
    g1 = {}
    for a in ("a075", "a100", "a150"):
        if a in present and a not in tool_amt and "px/encdec" in ref[a]:
            c = [k for k in cols("W1") if k not in zenc.get(a, set())]
            g1[a] = float(np.asarray(ref[a]["px/encdec"], np.float64)[:, c].sum() / np.asarray(ref[a]["px/real"], np.float64)[:, c].sum())
            if not (0.90 <= g1[a] <= 1.10):
                tool_amt[a] = "G1"
    R["G1"], R["amounts_tool"] = g1, tool_amt
    ptool = {a for a, w in tool_amt.items() if w == "P_EncDec 0"}
    g1tool = {a for a, w in tool_amt.items() if w == "G1"}
    okl = [lab for r, (rec, ck) in data.items() if rec["status"] == "ok" for lab in ck]
    pix = bool(okl) and all(kinds[l] == "full" for l in okl)
    R["pixel_files"], R["amounts_present"] = pix, present

    # decoder (ma_read_v7)
    decs = set()
    for lab, m in metas.items():
        if isinstance(m, dict) and isinstance(m.get("decoder"), dict):
            dec = m["decoder"]
            vd = dec.get("vdecode") or {}
            decs.add((dec.get("sha256"), dec.get("trained_utc"), vd.get("passed"), vd.get("utc")))
            if dec.get("fallback"):
                PROB.append(f"{lab}: decoder.fallback true")
    if len({d[0] for d in decs}) > 1:
        PROB.append("decoder sha256 differs between files")
    v2p, v1p = DS / "decoder" / "vdecode_v2.json", DS / "decoder" / "vdecode.json"
    if v2p.exists():
        files["decoder/vdecode_v2.json"] = sha(v2p)
        v = json.load(open(v2p))
        vpass, used = v.get("passed"), "vdecode_v2.json (35)"
    elif v1p.exists():
        files["decoder/vdecode.json"] = sha(v1p)
        v = json.load(open(v1p))
        vpass, used = v.get("passed"), "vdecode.json (37)"
    else:
        vpass, used = (next(iter(decs))[2] if len(decs) == 1 else None), "meta"
    dec_state = "없음" if (not pix or not decs) else ("done" if vpass is True else "V-decode 를 넘지 못함")
    R["decoder"] = {"state": dec_state, "V-decode used": used, "passed": vpass}

    # gate
    gate, row_ok = {}, {}
    for r, (rec, ck) in data.items():
        kind = r.split("_")[1]
        if rec["status"] != "ok":
            row_ok[r] = "missing"
            continue
        if not pix:
            row_ok[r] = "tok"
            continue
        g = {lab: gate_ckpt(d, kind, zenc, tool_amt) for lab, d in ck.items()}
        n = sum(v["passed_nontool"] for v in g.values())
        gate[r] = {"checkpoints": g, "n_pass_nontool": n}
        row_ok[r] = "gate" if n < (4 if r.startswith("PTC") else 2) else ("도구" if any(v["tool"] for v in g.values()) else "ok")
    R["gate"], R["row_state"] = gate, row_ok

    def preds(V, p17):
        def pt(v):
            return v if v not in ("참", "거짓") else (v == "참")
        st = [row_ok.get(r) for r in ("PTCTF_single", "PTCTF_multi")]
        p13 = NR if any(s in ("missing", "tok") for s in st) else ("읽지 않음 (도구)" if "도구" in st else all(s == "ok" for s in st))
        return {"13 PT-C-TF two rows pass the gate": p13, "14 H-TF-sand (multi) 참": pt(V["H-TF-sand (multi)"]),
                "15 H-TF-sand (single) 참": pt(V["H-TF-sand (single)"]), "16 H-width-TF 참": pt(V["H-width-TF"]), "17 caveat on TF 가 더 지킨다 (verdict cells)": p17}

    if not pix:
        V = {h: f"{NR} (측정 decoder 없음)" for h in ("H-TF-sand (multi)", "H-TF-sand (single)", "H-width-TF")}
        R["verdicts"], R["sentences"], R["predictions"], R["record_problems"] = V, dict(V), preds(V, NR), PROB
        OUT.write_text(json.dumps(R, indent=1, ensure_ascii=False))
        print("wrote", OUT)
        sys.exit(3 if PROB else 0)

    vread, keep, keep_raw = {}, {}, {}
    for a in present:
        real, enc = np.asarray(ref[a]["px/real"], np.float64), np.asarray(ref[a]["px/encdec"], np.float64)
        vread[a] = {w: float(enc[:, cols(w)].sum() / real[:, cols(w)].sum()) for w in WIN}
        vread[a]["passed"] = vread[a]["W1"] >= 0.70
    e100 = np.asarray(ref["a100"]["px/encdec"], np.float64).mean(0)
    for a in present:
        if a == "a100":
            continue
        diff = np.abs(np.asarray(ref[a]["px/encdec"], np.float64).mean(0) - e100)
        zz = zenc.get(a, set()) | zenc.get("a100", set())
        keep[a] = {w: [int(c) for c in cols(w) if diff[c] >= PATCH and int(c) not in zz] for w in WIN}
        keep_raw[a] = {w: [int(c) for c in cols(w) if diff[c] >= PATCH] for w in WIN}
    R["V_read"], R["kept_columns"] = vread, keep
    glong = {}
    for r, (rec, ck) in data.items():
        if row_ok.get(r) not in ("ok", "gate", "도구"):
            continue
        per = {}
        for lab, d in ck.items():
            roll, enc = np.asarray(d["px/roll/a100"], np.float64), np.asarray(d["px/encdec/a100"], np.float64)
            per[lab] = {w: float(abs(np.log(roll[:, cols(w)].sum() / enc[:, cols(w)].sum()))) for w in WIN}
        need = 4 if r.startswith("PTC") else 2
        glong[r] = {"checkpoints": per, **{f"passed_{w}": sum(v[w] <= 0.20 for v in per.values()) >= need for w in ("W2", "W3")}}
    R["G_long"] = glong
    X = {r: {lab: {q: {a: np.asarray(d[f"px/{q}/{a}"], np.float64) for a in present} for q in ("roll", "one", "encdec")} for lab, d in ck.items()}
         for r, (rec, ck) in data.items() if rec["status"] == "ok"}

    def rbar_x(Xr, a, w, q, Wa, W1):
        kc = np.array(keep[a][w])
        vals = []
        for d in Xr.values():
            Pa, P1 = wmean(Wa, d[q][a], kc), wmean(W1, d[q]["a100"], kc)
            Ea, E1 = wmean(Wa, d["encdec"][a], kc), wmean(W1, d["encdec"]["a100"], kc)
            vals.append(((Pa - P1) / (Ea - E1)).mean(-1))
        return np.mean(vals, 0)

    def rbar(r, a, w, q, Wa, W1):
        return rbar_x(X[r], a, w, q, Wa, W1)

    def cellok(a, w):
        if not vread[a]["passed"]:
            return "읽지 않음 (V-read)"
        if len(keep_raw[a][w]) < 4:
            return "읽지 않음 (실제의 차가 작음)"
        if a in ptool:
            return "읽지 않음 (도구, P_EncDec 0)"
        if len(keep[a][w]) < 4:
            return f"읽지 않음 (도구, P_EncDec 0, {w})"
        return None

    # retention per row (narrative), b, m, copy
    ret, bb, mm = {}, {}, {}
    for r in X:
        kind = r.split("_")[1]
        ret[r], bb[r] = {}, {}
        for a in present:
            cz = {w: np.array([k for k in cols(w) if k not in zenc.get(a, set())]) for w in WIN}
            vals = {}
            for w in WIN:
                if len(cz[w]) == 0:
                    vals[w] = None
                    continue
                with np.errstate(all="ignore"):
                    vs = [float(np.mean(np.log(d["roll"][a][:, cz[w]].mean(0) / d["encdec"][a][:, cz[w]].mean(0)))) for d in X[r].values()]
                vals[w] = float(np.mean(vs))
            bb[r][a] = vals
            if a != "a100":
                ret[r][a] = {w: (cellok(a, w) or ("읽지 않음 (도구, G1)" if (a in g1tool and a in TRAIN[kind]) else
                                                 {"roll": float(rbar(r, a, w, "roll", None, None)), "one": float(rbar(r, a, w, "one", None, None))}))
                             for w in WIN}
    R["retention"], R["b (38.3)"] = ret, bb
    for r, (rec, ck) in data.items():
        if not r.startswith("PTCTF") or rec["status"] != "ok":
            continue
        mm[r] = {}
        for a in present:
            mm[r][a] = {}
            for w in WIN:
                v = []
                for d in ck.values():
                    if f"move/pred/{a}" in d and f"move/real/{a}" in d:
                        pr, re_ = np.asarray(d[f"move/pred/{a}"], np.float64)[:, cols(w)], np.asarray(d[f"move/real/{a}"], np.float64)[:, cols(w)]
                        v.append(float(np.nansum(pr) / np.nansum(re_)))
                mm[r][a][w] = float(np.mean(v)) if v else None
    pairm = None
    if A.pair_move:
        pairm = {}
        PD = Path(A.pair_move)
        for r in ("PTC_multi", "PTC_single"):
            ck2 = {}
            for c in CKPTS[r]:
                p = PD / f"{r}_{c}.npz"
                if p.exists():
                    files[f"pair_move/{p.name}"] = sha(p)
                    z = np.load(p, allow_pickle=False)
                    ck2[c] = {q: np.asarray(z[q]) for q in z.files if q != "meta"}
            if len(ck2) != 5:
                pairm[r] = NR
                continue
            mr = {}
            for a in present:
                mr[a] = {}
                for w in WIN:
                    v = []
                    for d in ck2.values():
                        if f"move/pred/{a}" not in d or f"move/real/{a}" not in d:
                            PROB.append(f"pair-move {r}: move keys missing at {a}")
                            continue
                        v.append(float(np.nansum(np.asarray(d[f"move/pred/{a}"], np.float64)[:, cols(w)]) /
                                       np.nansum(np.asarray(d[f"move/real/{a}"], np.float64)[:, cols(w)])))
                    mr[a][w] = float(np.mean(v)) if v else None
            rel = None
            if all(f"px/roll/{a}" in d for d in ck2.values() for a in ("a100", "a200")) and r in X:
                X2 = {c: {q: {a: np.asarray(d[f"px/{q}/{a}"], np.float64) for a in ("a100", "a200")} for q in ("roll", "encdec")} for c, d in ck2.items()}
                r2 = float(rbar_x(X2, "a200", "W1", "roll", None, None))
                r1 = float(rbar(r, "a200", "W1", "roll", None, None))
                rel = abs(r2 - r1) / abs(r1)
            mr["R-bar a200 W1 relative difference to the verdict files"] = rel
            mr["within 1e-3"] = (rel is not None and rel <= 1e-3)
            pairm[r] = mr
    R["m (38.3)"] = {"PT-C-TF": mm, "pair PT-C (39, 서술)": pairm}
    cp = {}
    for a in present:
        if a == "a100":
            continue
        enc = np.asarray(ref[a]["px/encdec"], np.float64)
        e1 = np.asarray(ref["a100"]["px/encdec"], np.float64)
        kc = np.array(keep[a]["W1"])
        pc_a, pc_1 = enc[:, 3].mean(), e1[:, 3].mean()
        r_copy = float(np.mean((pc_a - pc_1) / (enc[:, kc].mean(0) - e1[:, kc].mean(0)))) if len(kc) else None
        cz = np.array([k for k in cols("W1") if k not in zenc.get(a, set())])
        e_copy = float(np.mean(np.abs(np.log(pc_a / enc[:, cz].mean(0))))) if len(cz) else None
        cp[a] = {"R-bar W1": r_copy, "e W1": e_copy}
    R["copy (38.3, 서술)"] = cp

    # comparisons
    comp, pending = {}, []
    for name, (rx, ry, x) in COMP.items():
        comp[name] = {}
        for a in [b for b in present if b != "a100"]:
            comp[name][a] = {}
            for w in WIN:
                st = [row_ok.get(rx), row_ok.get(ry)]
                if any(s == "missing" for s in st):
                    comp[name][a][w] = {"mark": f"{NR} (" + ", ".join(f"{NAME[rr]} 없음" for rr in (rx, ry) if row_ok.get(rr) == "missing") + ")"}
                    continue
                bad = [NAME[rr] for rr in (rx, ry) if row_ok[rr] == "gate"]
                if bad:
                    comp[name][a][w] = {"mark": "읽지 않음 (" + ", ".join(f"{b} 의 gate" for b in bad) + ")"}
                    continue
                if w != "W1":
                    gl = [NAME[rr] for rr in (rx, ry) if not glong[rr][f"passed_{w}"]]
                    if gl:
                        comp[name][a][w] = {"mark": f"읽지 않음 (범위 안 gate, {w})", "rows": gl}
                        continue
                co = cellok(a, w)
                if co:
                    comp[name][a][w] = {"mark": co}
                    continue
                toolr = [NAME[rr] for rr in (rx, ry) if row_ok[rr] == "도구"]
                if toolr:
                    comp[name][a][w] = {"mark": "가르지 못함 (" + ", ".join(f"{b} 의 gate 읽지 않음 (도구)" for b in toolr) + ")"}
                    continue
                comp[name][a][w] = None
                pending.append((name, a, w))
    for a in [b for b in present if b != "a100"]:
        jobs = [p for p in pending if p[1] == a]
        if not jobs:
            continue
        rng = np.random.default_rng(0)
        na, n1 = ref[a]["px/real"].shape[0], ref["a100"]["px/real"].shape[0]
        Wa = rng.multinomial(na, np.full(na, 1.0 / na), size=A.draws).astype(np.float64)
        W1 = rng.multinomial(n1, np.full(n1, 1.0 / n1), size=A.draws).astype(np.float64)
        for name, _, w in jobs:
            rx, ry, x = COMP[name]
            D = float(rbar(rx, a, w, "roll", None, None) - rbar(ry, a, w, "roll", None, None))
            b = rbar(rx, a, w, "roll", Wa, W1) - rbar(ry, a, w, "roll", Wa, W1)
            lo, hi = float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))
            cell = {"D": D, "lo": lo, "hi": hi, "mark": mark(D, lo, hi, x)}
            if name in TFPAIR and cell["mark"] == "TF 가 더 지킨다":
                cv = []
                tr = TRAIN[rx.split("_")[1]]
                btf = [bb[rx][t][w] for t in tr]
                bpr = [bb[ry][t][w] for t in tr]
                if all(v is not None for v in btf + bpr) and all(v > 0 for v in btf) and all(v1 > v2 for v1, v2 in zip(btf, bpr)):
                    cv.append("범위 안에서 크게 그리는 치우침과 가르지 않음")
                mw = [mm.get(rx, {}).get(t, {}).get("W1") for t in ["a200"] + tr]
                if any(v is not None and v < 0.5 for v in mw):
                    cv.append("덜 움직여 양이 남는 것과 가르지 않음")
                cell["caveats (38.3)"] = cv
            comp[name][a][w] = cell
    R["comparisons"] = comp

    V, S = {}, {}
    lead = {"H-TF-sand (multi)": "teacher forcing 으로 학습한 PT-C (양 셋) 는 rollout loss 로 학습한 PT-C (양 셋) 와 견주어",
            "H-TF-sand (single)": "teacher forcing 으로 학습한 PT-C (한 양) 는 rollout loss 로 학습한 PT-C (한 양) 와 견주어",
            "H-width-TF": "teacher forcing 으로 학습한 PT-C 는 양 셋으로 학습한 것이 한 양으로 학습한 것과 견주어"}
    p17cells = []
    for h in lead:
        x = COMP[h][2]
        cell = comp[h]["a200"]["W1"] if "a200" in comp[h] else {"mark": NR}
        m1 = cell["mark"]
        V[h] = verdict(m1, x)
        if dec_state != "done":
            R.setdefault("marks_without_decoder", {})[h] = {"verdict": V[h], "mark": m1}
            V[h] = f"{NR} (측정 decoder 의 V-decode 를 넘지 못함)"
            m1 = V[h]
        cv = cell.get("caveats (38.3)", [])
        if h in TFPAIR and cell.get("mark") == "TF 가 더 지킨다" and dec_state == "done":
            p17cells.append(len(cv) > 0)
        tail = ", ".join([f"25 step 까지는 {comp[h]['a200']['W2']['mark']}", f"50 step 까지는 {comp[h]['a200']['W3']['mark']}"]) if "a200" in comp[h] else ""
        S[h] = f"sand_sim 의 2 배 모래에서 {lead[h]} {m1} (seed 하나, 예비" + "".join(f"; {c}" for c in cv) + "). " + tail
    p17 = (all(p17cells) if p17cells else "해당 없음 (판정 칸에 TF 가 더 지킨다 가 없음)")
    R["verdicts"], R["sentences"] = V, S
    R["predictions"] = preds(V, p17)
    R["record_problems"] = PROB
    OUT.write_text(json.dumps(R, indent=1, ensure_ascii=False))
    print("wrote", OUT)
    if PROB:
        sys.exit(3)


if __name__ == "__main__":
    main()
