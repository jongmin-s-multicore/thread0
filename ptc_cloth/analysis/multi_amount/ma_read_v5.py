"""VERSION 5 (= version 4 11718b6e plus design 34, 1e1b8a6a: the V-decode re-done with 34's threshold; replaces version 4; before any sand_sim value).
  When DS/decoder/vdecode_v2.json exists, its top-level "passed" and "utc" are the V-decode used for the decoder state: the decoder is "done" at
  max(meta.decoder.trained_utc, v2.utc) when v2.passed is true; 23's 03:00Z rule is unchanged. The first V-decode (meta.decoder.vdecode and
  decoder/vdecode.json) is copied as narrative and its meta-vs-json agreement check is kept. v2's decoder_sha256, when present, must equal the meta's
  decoder sha256 (else record problem). File and keys: Coder1 (ma_vdecode_v2 d9eb4baf). Without vdecode_v2.json the reading is version 4.
  Everything else is version 4.
VERSION 4 text follows.
VERSION 4 (= version 3 af7b13dd plus design 31, 8d89a495; replaces version 3; before any sand_sim value): G1 is read by the row's role.
  An amount whose G1 is outside 0.90-1.10 makes the gate "읽지 않음 (도구)" only for the rows that train it; its e-table and retention cells are
  "읽지 않음 (도구, G1)" only for those rows; for the rows that test it the cells keep their values (V-read applies). Comparisons do not get an amount
  reason from G1: a comparison with a training row is 가르지 못함 by that row's gate (tool), single PT-C vs single DINO-WM is read with V-read. An amount
  with too few W1 steps after P_EncDec 0 (design 27) stays an amount-level tool reason for every row.
VERSION 3 text follows.
VERSION 3 (= version 2 cf9e8fcf, Engineer passed for 27, plus design 28-30, 3775d1c9; replaces version 2; before any sand_sim value):
  G1 (4.2) drops the tool steps (P_EncDec 0) from both sums; it is a check of the measurement decoder, the same for every row. Its value outside
    0.90-1.10 makes that amount "읽지 않음 (도구, G1)" (every window) and, for a row that trains it, the row's gate "읽지 않음 (도구)"; G1 no longer
    fails a checkpoint (29: always, with or without tool steps). G1 is used for the training amounts only (a075, a100, a150; 29); test amounts
    (2.0 included) keep V-read (>= 0.70).
  A row's state: checkpoints passing G2 and G3 on its non-tool training amounts are counted first; fewer than the gate's number -> "gate"; else a tool
    training amount -> "도구"; else ok (28 5: a non-tool reason is written first).
  The "∞" cell of the e table (28 3, 30): n = steps of W1 where at least one checkpoint of the row has P_roll = 0, over the window's step count (9).
  Order of the marks of a comparison cell (28 5): 하지 않음 / 마감 / 읽지 못함, then the gate, G-long, V-read, small difference (on all steps), then the
    tool amount (P_EncDec 0 or G1), then a tool row ("가르지 못함 (… 의 gate 읽지 않음 (도구))"); a window whose steps left after dropping the tool steps
    are fewer than 4 (W2, W3) -> "읽지 않음 (도구, P_EncDec 0, W)".
VERSION 2 text follows.
VERSION 2 (= version 1 280856c8, Engineer passed, plus design 27, 666a8a57: steps where P is zero; replaces version 1; before any sand_sim value).
P is the group mean pixel per (checkpoint, amount, step); P_EncDec is the same for every row (one decoder, checked equal between files).
  P_EncDec(a, k) = 0 (tool): step k is left out of every row's e_a, G2 and r_a at amount a (and of r_a at every amount when P_EncDec(1.0, k) = 0);
    the number left out per amount and window is written. Fewer than 4 W1 steps left -> amount a is "읽지 않음 (도구, P_EncDec 0)" (every window and
    comparison); when a is a training amount of a row, that row's gate is "읽지 않음 (도구)" (not a gate failure) and a verdict it enters is 가르지 못함.
    Steps where both are 0 are read as this case.
  P_roll(a, k) = 0 with P_EncDec > 0 (sand vanished): |ln| is infinite and not left out; e_a = inf, G2 fails for that checkpoint; the e table writes
    "∞ (모래가 사라진 step <n>/<steps>)".
  G1, V-read, G-long, border, clip and the decoder-free narrative are unchanged.
VERSION 1 text follows.
Analyst sealed reading of the multi-amount design (results/lab/design/20261209_multi_amount/design.md, 43c66f29: 1.3, 2, 4, 12.2, 14.2, 18, 19.2, 23),
sand_sim, written 2026-12-08 before any sand_sim evaluation value exists. It reads the evaluation arrays itself and applies the design's rules; the
producer's report (report/values.json) is compared afterwards and is not read here. water_sim is after the deadline (14.2) and is not read by this version.
File layout: Coder1's message (2026-12-08T16:1xZ) and the Analyst's reply (meta fields, run_status files).

Inputs: DS (runs/multi_amount/sand)/eval/<ROW>_<ckpt>.npz, ROW in PTC_single, PTC_multi, DINOWM_single, DINOWM_multi; ckpt e26..e30 (PT-C), e14, e15
  (DINO-WM) (Coder1 message, 2026-12-08). Without the measurement decoder the file is <ROW>_<ckpt>_tok.npz with the same keys less px/encdec, px/roll, px/one
  and meta decoder null; the full file is used when both exist; full and _tok mixed within a row is a record problem. Any _tok file among the read rows ->
  no pixel reading (below).
  keys per amount <a> (a050 a075 a100 a125 a150 a200 a300; an amount without keys was not made or was dropped, 14.2 2):
  episodes/<a> (n,), px/{real,encdec,roll,one}/<a> (n, 55) model frames 0-54 (roll and one NaN at 0-3), z1/<a>, z1copy/<a> (n, 55), edge/<a> (n, 55; real mask
  touches the 2 px border at frame f), clip/<a> (n, 55; the action into frame f was clipped at the workspace edge), meta (json string).
  DS/eval/run_status_<ROW>.json: train_finished_utc (training end), eval_utc (one string, or {ckpt: utc}). Missing -> the file mtime is used.
  meta: px_unit "224x224 pixel count" (else record problem), ptc_destandardized, reduction_step, decoder {name, sha256, fallback (must be false, 23),
  trained_utc, vdecode {passed, utc}}; DS/decoder/vdecode.json {passed, utc} must agree with the meta (else record problem). Narrative keys (23):
  tokret/<a> (55,; no a100; NaN at 0-3), tokmse/<a> (n, 55; NaN at 0-3), both in the DINOv2 cache token space before standardisation.
Steps: k = 1..51 is model frame 3 + k = column 3 + k. Windows W1 = k 1-9 (columns 4-12, the verdict), W2 = k 10-25 (13-28), W3 = k 26-50 (29-53).
Rows (2): trained amounts single {a100}, multi {a075, a100, a150}. Row value = the mean over all its checkpoints (cloth mid4 m4_report, draw by draw).
Gate (4.2, per checkpoint, every trained amount of the row, columns 4-12): G1 sum_{ep,k} encdec / sum real in [0.90, 1.10]; G2 e_a = mean_k |ln(P_roll(a,k) /
  P_EncDec(a,k))| <= 0.10 with P = episode mean; G3 E1 = mean over episodes of nanmean(z1[4:13]) / nanmean(z1copy[4:13]) <= 0.80 (mid4 e1_of). PT-C passes with
  >= 4 of 5 checkpoints, DINO-WM with 2 of 2; a failing row -> "읽지 않음 (<row> 의 gate)" for every comparison it enters (all windows).
V-read (4.2): per test amount sum_{ep, k in W1} encdec / sum real >= 0.70, else that amount "읽지 않음 (V-read)" in every window (the ratio per window is narrative).
Quantities (4.1, 12.2): P_X(a,k) = episode mean of px/X/<a> column k. r_a(k) = (P_roll(a,k) - P_roll(1.0,k)) / (P_EncDec(a,k) - P_EncDec(1.0,k)); small-difference
  rule: columns with |P_EncDec(a,k) - P_EncDec(1.0,k)| < 256 px (one patch at 224) are left out for every row (point values decide), fewer than 4 left in a
  window -> that amount and window "읽지 않음 (실제의 차가 작음)". R-bar_W(a) = mean of r over the kept columns of W. One-step R-bar (px/one) is narrative.
  e_a (narrative) = mean over W1 columns of |ln(P_roll / P_EncDec)|. u_a(k) = g_a(k) / d_a, g = -ln(P_roll / P_EncDec) for a above the row's edge, +ln below,
  d_a = |ln(a / a_edge)|, a_edge = 1.0 (single), 0.75 or 1.5 (multi); amounts inside the training range have no u; per checkpoint, row = mean (narrative,
  not compared between rows).
G-long (12.2, windows W2 and W3): per checkpoint e(W) = |ln(sum_{ep, k in W} roll / sum encdec)| at 1.0 <= 0.20; a row passes W with the gate's counts
  (PT-C >= 4 of 5, DINO-WM 2 of 2), else that row's W is "읽지 않음 (범위 안 gate, W)" (Analyst's reading of 12.2 for several checkpoints). W1 value narrative.
Interval (4.3): per amount a new default_rng(0); multinomial weights (n draws over n episodes) for amount a first, then for 1.0; 10,000 draws; the same weights
  for every row, checkpoint and window; weighted means P recomputed per draw; 2.5 / 97.5 percentiles of D.
Marks (4.3): "X 가 더 지킨다" D >= 0.10 and lo > 0; "다르지 않다" |D| < 0.05 and -0.10 <= lo and hi <= 0.10; "X 가 덜 지킨다" D <= -0.10 and hi < 0; else 가르지 못함.
Verdicts (4.4, a200, W1): H-width (DINO-WM) D = R(DINOWM_multi) - R(DINOWM_single), X = multi; H-width (PT-C) the same with the PT-C rows; H-model
  D = R(PTC_multi) - R(DINOWM_multi), X = PT-C. 참 = "X 가 더 지킨다"; 거짓 = 다르지 않다 or "X 가 덜 지킨다"; 가르지 못함 otherwise. The same comparisons at
  W2, W3 and at a050, a125, a300 (and a075, a150) and single PT-C vs single DINO-WM are narrative.
Deadline (14.2 4): a row whose finished_utc or eval_utc is after 2026-12-09T04:00:00Z, or whose files are missing when the reading time is after it, is
  "마감 뒤"; a verdict it enters is "판정 없음 (마감)". Files missing before that time -> "읽지 못함".
Measurement decoder (19.2, 23): one decoder for every row; the 14.2 fallback is not used (a file with decoder.fallback true is a record problem). The decoder
  is "done" at max(trained_utc, vdecode.utc) with vdecode.passed true. Not done by 2026-12-09T03:00:00Z (or no px keys in the files after that time) -> the
  pixel verdicts (H-width, H-model) are "판정 없음 (마감)"; the rule-applied marks are still written as "after_deadline" when the px keys exist (23: the
  same rules after the deadline). Before that time without px keys -> "읽지 못함". With _tok files only the decoder-free narrative, border and clip are written.
Decoder-free narrative (23): E1 (4.2 method, columns 4-12) for every row and every test amount, and per window; tokret/<a> and tokmse/<a> copied and
  averaged per window (W1-W3) when present. They do not replace the verdicts.
Meta notes: reduction step (14.2; 3 -> W3 "하지 않음 (14.2 의 3)"), PT-C q destandardised (narrative copy).
Border (18) and clip (12.2): per amount and window, the median over episodes of the per-episode share of window columns with edge (clip) true. edge median
  > 0.50 -> note in that window's narrative "화면 끝에 닿은 모래가 많다 (비 <v>)"; at a100 or a200 in W1 also in the verdict sentence. clip median > 0.50 in W3 ->
  W3 note "작업 공간의 끝에 닿은 움직임이 많다 (clip 비율 <v>)".
Sentence: "sand_sim 의 2 배 모래에서 <subject> <mark-verb> (seed 하나, 예비, S 판)" with "25 step 까지는 <W2 mark>, 50 step 까지는 <W3 mark>" and notes.
Predictions (design 7; predictions.md): 1, 3, 4, 5, 8 are read; 2, 6, 7 (water_sim) "읽지 못함 (water_sim 은 마감 뒤)".
Record problems (exit 3 after writing OUT): shapes, episodes/<a> differing between files, real or encdec differing between files (rtol 1e-6), roll not finite in
  columns 4-54 of a present amount, checkpoint counts other than 5 / 2 for a finished row, a missing a100 or a200 in a present file, a bad meta.
Usage: CUDA_VISIBLE_DEVICES= envs/dino_wm/bin/python -I ma_read_v1.py DS OUT_JSON [--now ISO] [--draws N (tests only)]. Prints only "wrote <path>".
"""
import argparse
import datetime as dt
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

ROWS = {"PTC_single": 5, "PTC_multi": 5, "DINOWM_single": 2, "DINOWM_multi": 2}
CKPTS = {r: ([f"e{k}" for k in range(26, 31)] if r.startswith("PTC") else ["e14", "e15"]) for r in ROWS}
TRAIN = {"single": ["a100"], "multi": ["a075", "a100", "a150"]}
EDGE_LO, EDGE_HI = {"single": 1.0, "multi": 0.75}, {"single": 1.0, "multi": 1.5}
AMTS = ["a050", "a075", "a100", "a125", "a150", "a200", "a300"]
WIN = {"W1": (4, 12), "W2": (13, 28), "W3": (29, 53)}
DEADLINE = dt.datetime(2026, 12, 9, 4, 0, tzinfo=dt.timezone.utc)
DEC_DEADLINE = dt.datetime(2026, 12, 9, 3, 0, tzinfo=dt.timezone.utc)
NR, LATE = "읽지 못함", "판정 없음 (마감)"
PATCH = 256.0
PROB = []
NAME = {"PTC_single": "PT-C single", "PTC_multi": "PT-C multi", "DINOWM_single": "DINO-WM single", "DINOWM_multi": "DINO-WM multi"}
COMP = {"H-width (DINO-WM)": ("DINOWM_multi", "DINOWM_single", "multi"), "H-width (PT-C)": ("PTC_multi", "PTC_single", "multi"),
        "H-model": ("PTC_multi", "DINOWM_multi", "PT-C"), "single PT-C vs DINO-WM": ("PTC_single", "DINOWM_single", "PT-C")}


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


def utc(s):
    if s is None:
        return None
    return dt.datetime.fromisoformat(str(s).replace("Z", "+00:00"))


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


def load(DS, now):
    """per row: status (ok / 마감 뒤 / missing), checkpoints {label: {key: array}}, file kind per label (full / tok), meta per file"""
    ev = DS / "eval"
    rows, files, metas, kinds = {}, {}, {}, {}
    for r in ROWS:
        ps = []
        for c in CKPTS[r]:
            full, tok = ev / f"{r}_{c}.npz", ev / f"{r}_{c}_tok.npz"
            if full.exists():
                ps.append(full)
                kinds[f"{r}_{c}"] = "full"
            elif tok.exists():
                ps.append(tok)
                kinds[f"{r}_{c}"] = "tok"
        st_p = ev / f"run_status_{r}.json"
        st = json.load(open(st_p)) if st_p.exists() else {}
        if st_p.exists():
            files[str(st_p.relative_to(DS))] = sha(st_p)
        fin = utc(st.get("train_finished_utc"))
        ev_raw = st.get("eval_utc")
        evts = [utc(v) for v in (ev_raw.values() if isinstance(ev_raw, dict) else [ev_raw]) if v]
        evt = max(evts) if evts else None
        mt = [dt.datetime.fromtimestamp(p.stat().st_mtime, dt.timezone.utc) for p in ps]
        late = (fin is not None and fin > DEADLINE) or (evt is not None and evt > DEADLINE) or any(m > DEADLINE for m in mt)
        rec = {"files": [p.name for p in ps], "train_finished_utc": st.get("train_finished_utc"), "eval_utc": ev_raw,
               "file_mtime_max": max(mt).strftime("%Y-%m-%dT%H:%M:%SZ") if mt else None}
        if late:
            rec["status"] = "마감 뒤"
        elif len(ps) < len(CKPTS[r]):
            rec["status"] = "마감 뒤" if now > DEADLINE else "missing"
        else:
            rec["status"] = "ok"
        ck = {}
        if rec["status"] == "ok":
            ks = {kinds[f"{r}_{c}"] for c in CKPTS[r]}
            if len(ks) > 1:
                PROB.append(f"{r}: full and _tok files mixed")
            for p, c in zip(ps, CKPTS[r]):
                lab = f"{r}_{c}"
                files[str(p.relative_to(DS))] = sha(p)
                z = np.load(p, allow_pickle=False)
                d = {k: np.asarray(z[k]) for k in z.files if k != "meta"}
                try:
                    metas[lab] = json.loads(str(z["meta"])) if "meta" in z.files else None
                except Exception:
                    metas[lab] = None
                if metas[lab] is None:
                    PROB.append(f"{p.name}: meta missing or not json")
                ck[lab] = d
        rec["checkpoints"] = sorted(ck)
        rows[r] = (rec, ck)
    return rows, files, metas, kinds


def check_shapes(rows, kinds):
    """amounts present in every ok file; equal episodes, real, encdec between files; shapes; finite roll"""
    ok = {r: ck for r, (rec, ck) in rows.items() if rec["status"] == "ok"}
    present = None
    for r, ck in ok.items():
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
    for r, ck in ok.items():
        for lab, d in ck.items():
            for a in present:
                need = ("px/real", "z1", "z1copy", "edge", "clip", "tokmse") + (("px/encdec", "px/roll", "px/one") if kinds[lab] == "full" else ())
                for q in need:
                    k = f"{q}/{a}"
                    if k not in d:
                        PROB.append(f"{lab}: {k} missing")
                        continue
                    if d[k].ndim != 2 or d[k].shape[1] != 55:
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
                    for q in ("edge", "clip"):
                        if q in ref[a] and f"{q}/{a}" in d and not np.array_equal(ref[a][q], d[f"{q}/{a}"]):
                            PROB.append(f"{lab}: {q}/{a} differs from the first file")
                if f"px/roll/{a}" in d and d[f"px/roll/{a}"].ndim == 2 and not np.all(np.isfinite(d[f"px/roll/{a}"][:, 4:55])):
                    PROB.append(f"{lab}: px/roll/{a} not finite in columns 4-54")
    return present, ref


def e_of(roll, enc, c):
    """design 27: mean over the given steps of |ln(P_roll / P_EncDec)|; P_roll = 0 -> inf (not left out). Returns (e, n_vanished)."""
    pr, pe = roll[:, c].mean(0), enc[:, c].mean(0)
    nv = int(np.sum(pr == 0))
    if nv:
        return float("inf"), nv
    return float(np.mean(np.abs(np.log(pr / pe)))), 0


def gate_ckpt(d, kind, zenc, tool_amt):
    """G2 and G3 per training amount (design 27, 28); tool amounts are not gated here"""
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
    """weighted episode means of X[:, c]; W (draws, n) with rows summing to n, or None for the point value"""
    if W is None:
        return X[:, c].mean(0)
    return (W @ X[:, c]) / X.shape[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ds")
    ap.add_argument("out")
    ap.add_argument("--now", default=None)
    ap.add_argument("--draws", type=int, default=10000)
    A = ap.parse_args()
    DS, OUT = Path(A.ds), Path(A.out)
    now = utc(A.now) if A.now else dt.datetime.now(dt.timezone.utc)
    R = {"meta": {"script_sha256": sha(__file__), "design": "multi_amount 8d89a495 (1.3, 2, 4, 12.2, 14.2, 18, 19.2, 23, 27-31)", "version": 5, "draws": A.draws,
                  "reading_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "dataset": "sand_sim"}}
    rows, files, metas, kinds = load(DS, now)
    R["inputs_sha256"] = files
    R["rows"] = {r: rec for r, (rec, _) in rows.items()}
    present, ref = check_shapes(rows, kinds)
    zenc = {a: set(int(k) for k in np.where(np.asarray(ref[a]["px/encdec"], np.float64).mean(0) == 0)[0]) for a in present if "px/encdec" in ref[a]}
    R["P_EncDec_zero_steps (27)"] = {a: {w: int(len(zenc[a] & set(cols(w).tolist()))) for w in WIN} for a in zenc}
    tool_amt = {a: "P_EncDec 0" for a in zenc if len(set(cols("W1").tolist()) - zenc[a]) < 4}
    g1 = {}
    for a in ("a075", "a100", "a150"):
        if a in present and a not in tool_amt and "px/encdec" in ref[a]:
            c = [k for k in cols("W1") if k not in zenc.get(a, set())]
            g1[a] = float(np.asarray(ref[a]["px/encdec"], np.float64)[:, c].sum() / np.asarray(ref[a]["px/real"], np.float64)[:, c].sum())
            if not (0.90 <= g1[a] <= 1.10):
                tool_amt[a] = "G1"
    R["G1 (28, tool steps left out)"] = g1
    R["amounts_tool (27, 28)"] = {a: tool_amt[a] for a in sorted(tool_amt, key=amt)}
    ptool = {a for a, why in tool_amt.items() if why == "P_EncDec 0"}
    g1tool = {a for a, why in tool_amt.items() if why == "G1"}
    okl = [lab for r, (rec, ck) in rows.items() if rec["status"] == "ok" for lab in ck]
    pix = bool(okl) and all(kinds[l] == "full" for l in okl)
    R["pixel_files"] = pix
    R["amounts_present"] = present
    # meta notes
    red, units, destd, decs = set(), set(), set(), set()
    for lab, m in metas.items():
        if not isinstance(m, dict):
            continue
        red.add(m.get("reduction_step"))
        units.add(m.get("px_unit"))
        if lab.startswith("PTC"):
            destd.add(str(m.get("ptc_destandardized")))
        dec = m.get("decoder") or {}
        if dec.get("fallback"):
            PROB.append(f"{lab}: decoder.fallback true (design 23 removed the fallback)")
        vd = dec.get("vdecode") or {}
        decs.add((dec.get("sha256"), dec.get("trained_utc"), vd.get("passed"), vd.get("utc")))
    if metas and units != {"224x224 pixel count"}:
        PROB.append(f"meta px_unit {sorted(map(str, units))} (expected '224x224 pixel count')")
    if len(decs) > 1:
        PROB.append(f"decoder fields differ between files: {len(decs)} kinds")
    red = max([x for x in red if isinstance(x, int)], default=0)
    dec_done = None
    if len(decs) == 1:
        dsha, tr, vp, vu = next(iter(decs))
        if vp is True and tr and vu:
            dec_done = max(utc(tr), utc(vu))
    vj = DS / "decoder" / "vdecode.json"
    if vj.exists():
        files[str(vj.relative_to(DS))] = sha(vj)
        v = json.load(open(vj))
        if len(decs) == 1 and (v.get("passed"), v.get("utc")) != next(iter(decs))[2:]:
            PROB.append("decoder/vdecode.json passed/utc differ from the files' meta")
    v2j = DS / "decoder" / "vdecode_v2.json"
    v2rec = None
    if v2j.exists():
        files[str(v2j.relative_to(DS))] = sha(v2j)
        v2 = json.load(open(v2j))
        v2rec = {"passed": v2.get("passed"), "utc": v2.get("utc")}
        if not isinstance(v2rec["passed"], bool) or not v2rec["utc"]:
            PROB.append("decoder/vdecode_v2.json without a boolean passed and a utc")
        first = (next(iter(decs))[2:] if len(decs) == 1 else None)
        if len(decs) == 1 and v2.get("decoder_sha256") and next(iter(decs))[0] and v2["decoder_sha256"] != next(iter(decs))[0]:
            PROB.append("decoder/vdecode_v2.json decoder_sha256 differs from the files' meta decoder sha256")
        dec_done = None
        if len(decs) == 1:
            tr = next(iter(decs))[1]
            if v2rec["passed"] is True and tr and v2rec["utc"]:
                dec_done = max(utc(tr), utc(v2rec["utc"]))
        v2rec["first V-decode (서술)"] = {"passed": first[0], "utc": first[1]} if first else None
    dec_state = ("done" if dec_done is not None and dec_done <= DEC_DEADLINE else "late" if dec_done is not None
                 else ("late" if now > DEC_DEADLINE else "missing"))
    R["meta_notes"] = {"reduction_step": red, "ptc_destandardized": sorted(destd),
                       "decoder": {"done_utc": dec_done.strftime("%Y-%m-%dT%H:%M:%SZ") if dec_done else None, "state": dec_state,
                                   "deadline": "2026-12-09T03:00:00Z", "V-decode used": "vdecode_v2.json (34)" if v2rec else "meta (first)",
                                   "vdecode_v2": v2rec}}
    windows = ["W1", "W2"] if red >= 3 else ["W1", "W2", "W3"]

    # decoder-free narrative (23): E1 per row, amount, window; tokret, tokmse window means when present
    tokfree = {}
    for r, (rec, ck) in rows.items():
        if rec["status"] != "ok":
            continue
        tokfree[r] = {}
        for a in present:
            e = {}
            for w in WIN:
                c = cols(w)
                vals = []
                for d in ck.values():
                    z1, cp = np.asarray(d[f"z1/{a}"], np.float64), np.asarray(d[f"z1copy/{a}"], np.float64)
                    with np.errstate(all="ignore"):
                        v = np.nanmean(z1[:, c], 1) / np.nanmean(cp[:, c], 1)
                    vals.append(float(v.mean()) if np.isfinite(v).all() else float("nan"))
                e[w] = {"row_mean": float(np.mean(vals)), "checkpoints": vals}
            t = {"E1": e}
            if all(f"tokret/{a}" in d for d in ck.values()):
                tr = [np.asarray(d[f"tokret/{a}"], np.float64) for d in ck.values()]
                t["tokret"] = {w: float(np.mean([np.nanmean(x[cols(w)]) for x in tr])) for w in WIN}
            if all(f"tokmse/{a}" in d for d in ck.values()):
                tm = [np.asarray(d[f"tokmse/{a}"], np.float64) for d in ck.values()]
                t["tokmse"] = {w: float(np.mean([np.nanmean(x[:, cols(w)]) for x in tm])) for w in WIN}
            tokfree[r][a] = t
    R["decoder_free_narrative"] = tokfree


    # border (18) and clip (12.2): data facts, the same in full and _tok files
    border, clipm = {}, {}
    for a in present:
        border[a] = {w: float(np.median(np.asarray(ref[a]["edge"], bool)[:, cols(w)].mean(1))) for w in WIN} if "edge" in ref[a] else None
        clipm[a] = {w: float(np.median(np.asarray(ref[a]["clip"], bool)[:, cols(w)].mean(1))) for w in WIN} if "clip" in ref[a] else None
    R["border_median"], R["clip_median"] = border, clipm

    if not pix:
        # no pixel files (23): pixel verdicts are "판정 없음 (마감)" after 03:00Z, else "읽지 못함"; token narrative only
        st = LATE if (now > DEC_DEADLINE or dec_state == "late") else NR
        V = {h: st for h in ("H-width (DINO-WM)", "H-width (PT-C)", "H-model")}
        R["verdicts"] = V
        R["sentences"] = {h: (f"sand_sim: pixel 판정 없음 (마감), token 의 서술 값 (23)" if st == LATE else st) for h in V}
        R["row_state"] = {r: rec["status"] for r, (rec, _) in rows.items()}
        R["predictions"] = {"1 sand four rows pass the gate": st, "3 H-width (DINO-WM) 참": st, "4 H-width (PT-C) 참": st, "5 H-model 참": st,
                            "8 far amount made as 3.0": ("a300" in present) if present else NR,
                            "2, 6, 7 water_sim": "읽지 못함 (water_sim 은 마감 뒤)"}
        R["record_problems"] = PROB
        OUT.write_text(json.dumps(R, indent=1, ensure_ascii=False))
        print("wrote", OUT)
        sys.exit(3 if PROB else 0)

    # gate
    gate, row_ok = {}, {}
    for r, (rec, ck) in rows.items():
        kind = r.split("_")[1]
        if rec["status"] != "ok":
            row_ok[r] = rec["status"]
            continue
        g = {lab: gate_ckpt(d, kind, zenc, tool_amt) for lab, d in ck.items()}
        n = sum(v["passed_nontool"] for v in g.values())
        gate[r] = {"checkpoints": g, "n_pass_nontool": n}
        if n < (4 if r.startswith("PTC") else 2):
            row_ok[r] = "gate"
        elif any(v["tool"] for v in g.values()):
            row_ok[r] = "도구"
        else:
            row_ok[r] = "ok"
    R["gate"] = gate
    R["row_state"] = row_ok

    # V-read, border, clip, small-difference columns, G-long
    vread, keep, keep_raw = {}, {}, {}
    for a in present:
        real, enc = np.asarray(ref[a]["px/real"], np.float64), np.asarray(ref[a]["px/encdec"], np.float64)
        vread[a] = {w: float(enc[:, cols(w)].sum() / real[:, cols(w)].sum()) for w in WIN}
        vread[a]["passed"] = vread[a]["W1"] >= 0.70
    e100 = np.asarray(ref["a100"]["px/encdec"], np.float64).mean(0) if "a100" in ref else None
    for a in present:
        if a == "a100" or e100 is None:
            continue
        diff = np.abs(np.asarray(ref[a]["px/encdec"], np.float64).mean(0) - e100)
        zz = zenc.get(a, set()) | zenc.get("a100", set())
        keep[a] = {w: [int(c) for c in cols(w) if diff[c] >= PATCH and int(c) not in zz] for w in WIN}
        keep_raw[a] = {w: [int(c) for c in cols(w) if diff[c] >= PATCH] for w in WIN}
    R["V_read"], R["kept_columns"] = vread, keep
    glong = {}
    for r, (rec, ck) in rows.items():
        if row_ok.get(r) not in ("ok", "gate", "도구"):
            continue
        per = {}
        for lab, d in ck.items():
            roll, enc = np.asarray(d["px/roll/a100"], np.float64), np.asarray(d["px/encdec/a100"], np.float64)
            per[lab] = {w: float(abs(np.log(roll[:, cols(w)].sum() / enc[:, cols(w)].sum()))) for w in WIN}
        need = 4 if r.startswith("PTC") else 2
        glong[r] = {"checkpoints": per, **{f"passed_{w}": sum(v[w] <= 0.20 for v in per.values()) >= need for w in ("W2", "W3")}}
    R["G_long"] = glong

    # per-row arrays
    X = {r: {lab: {q: {a: np.asarray(d[f"px/{q}/{a}"], np.float64) for a in present} for q in ("roll", "one", "encdec")} for lab, d in ck.items()}
         for r, (rec, ck) in rows.items() if rec["status"] == "ok"}

    def rbar(r, a, w, q, Wa, W1):
        """row value (mean over checkpoints) of R-bar_W(a) for pred q, per draw (or point when W is None)"""
        kc = np.array(keep[a][w])
        vals = []
        for lab, d in X[r].items():
            Pa, P1 = wmean(Wa, d[q][a], kc), wmean(W1, d[q]["a100"], kc)
            Ea, E1 = wmean(Wa, d["encdec"][a], kc), wmean(W1, d["encdec"]["a100"], kc)
            vals.append(((Pa - P1) / (Ea - E1)).mean(-1))
        return np.mean(vals, 0)

    # retention, e_a, u(k)
    ret, ea, uk = {}, {}, {}
    for r in X:
        kind = r.split("_")[1]
        ret[r], ea[r], uk[r] = {}, {}, {}
        for a in present:
            c = cols("W1")
            cz = np.array([k for k in c if k not in zenc.get(a, set())])
            if a in g1tool and a in TRAIN[kind]:
                ea[r][a] = "읽지 않음 (도구, G1)"
            elif len(cz) == 0:
                ea[r][a] = "읽지 않음 (도구, P_EncDec 0)"
            else:
                ev = [e_of(d["roll"][a], d["encdec"][a], cz) for d in X[r].values()]
                van = sorted({int(k) for d in X[r].values() for k in cz if d["roll"][a][:, k].mean() == 0})
                ea[r][a] = (float(np.mean([x[0] for x in ev])) if not van else f"∞ (모래가 사라진 step {len(van)}/{len(c)})")
            if a != "a100":
                ret[r][a] = {w: ("읽지 않음 (도구, P_EncDec 0)" if a in ptool else
                                 "읽지 않음 (도구, G1)" if (a in g1tool and a in TRAIN[kind]) else
                                 "읽지 않음 (실제의 차가 작음)" if len(keep_raw[a][w]) < 4 else
                                 f"읽지 않음 (도구, P_EncDec 0, {w})" if len(keep[a][w]) < 4 else
                                 {"roll": float(rbar(r, a, w, "roll", None, None)), "one": float(rbar(r, a, w, "one", None, None))}) for w in WIN}
            av = amt(a)
            if EDGE_LO[kind] <= av <= EDGE_HI[kind]:      # inside the row's training range (edges included): no u
                continue
            edge = EDGE_HI[kind] if av > EDGE_HI[kind] else EDGE_LO[kind]
            dd = abs(np.log(av / edge))
            us = []
            for d in X[r].values():
                with np.errstate(all="ignore"):
                    g = np.log(d["roll"][a].mean(0) / d["encdec"][a].mean(0))
                g = -g if av > edge else g
                us.append(g[4:54] / dd)
            uk[r][a] = {"a_edge": edge, "u_k1_50": [float(v) for v in np.mean(us, 0)]}
    R["retention"], R["e_a"], R["u_k"] = ret, ea, uk

    # comparisons
    comp = {}
    for name, (rx, ry, x) in COMP.items():
        comp[name] = {}
        for a in [b for b in present if b != "a100"]:
            comp[name][a] = {}
            for w in WIN:
                if w not in windows:
                    comp[name][a][w] = {"mark": "하지 않음 (14.2 의 3)"}
                    continue
                st = [row_ok.get(rx), row_ok.get(ry)]
                if any(s == "마감 뒤" for s in st):
                    comp[name][a][w] = {"mark": LATE}
                    continue
                if any(s not in ("ok", "gate", "도구") for s in st):
                    comp[name][a][w] = {"mark": NR}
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
                if not vread[a]["passed"]:
                    comp[name][a][w] = {"mark": "읽지 않음 (V-read)"}
                    continue
                if len(keep_raw[a][w]) < 4:
                    comp[name][a][w] = {"mark": "읽지 않음 (실제의 차가 작음)"}
                    continue
                if a in ptool:
                    comp[name][a][w] = {"mark": "읽지 않음 (도구, P_EncDec 0)"}
                    continue
                if len(keep[a][w]) < 4:
                    comp[name][a][w] = {"mark": f"읽지 않음 (도구, P_EncDec 0, {w})"}
                    continue
                toolr = [NAME[rr] for rr in (rx, ry) if row_ok[rr] == "도구"]
                if toolr:
                    comp[name][a][w] = {"mark": "가르지 못함 (" + ", ".join(f"{b} 의 gate 읽지 않음 (도구)" for b in toolr) + ")"}
                    continue
                comp[name][a][w] = None   # filled below with the bootstrap
    for a in [b for b in present if b != "a100"]:
        rng = np.random.default_rng(0)
        na = ref[a]["px/real"].shape[0]
        n1 = ref["a100"]["px/real"].shape[0]
        Wa = rng.multinomial(na, np.full(na, 1.0 / na), size=A.draws).astype(np.float64)
        W1 = rng.multinomial(n1, np.full(n1, 1.0 / n1), size=A.draws).astype(np.float64)
        for name, (rx, ry, x) in COMP.items():
            for w in WIN:
                if comp[name][a][w] is not None:
                    continue
                D = float(rbar(rx, a, w, "roll", None, None) - rbar(ry, a, w, "roll", None, None))
                b = rbar(rx, a, w, "roll", Wa, W1) - rbar(ry, a, w, "roll", Wa, W1)
                lo, hi = float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))
                comp[name][a][w] = {"D": D, "lo": lo, "hi": hi, "mark": mark(D, lo, hi, x)}
    R["comparisons"] = comp

    # verdicts and sentences (a200, W1)
    V, S = {}, {}
    subj = {"H-width (DINO-WM)": ("양 셋으로 학습한 DINO-WM 은 한 양으로 학습한 DINO-WM 과 견주어", "multi"),
            "H-width (PT-C)": ("양 셋으로 학습한 PT-C 는 한 양으로 학습한 PT-C 와 견주어", "multi"),
            "H-model": ("양 셋으로 학습한 PT-C 는 양 셋으로 학습한 DINO-WM 과 견주어", "PT-C")}
    notes_common = ["S 판 (설계 1.4, 한계 3)"]
    if red:
        notes_common.append(f"14.2 의 줄이는 차례 {red} 단계")
    bnote = []
    for a in ("a100", "a200"):
        if border.get(a) and border[a]["W1"] > 0.50:
            bnote.append(f"{amt(a):.1f} 배에서 화면 끝에 닿은 모래가 많다 (비 {border[a]['W1']:.2f})")
    for h, (lead, x) in subj.items():
        if "a200" not in comp[h]:
            V[h] = NR if now <= DEADLINE else LATE
            S[h] = V[h]
            continue
        m1 = comp[h]["a200"]["W1"]["mark"]
        V[h] = verdict(m1, x)
        if dec_state != "done":
            R.setdefault("after_deadline", {})[h] = {"verdict": V[h], "mark": m1, "decoder_done_utc": R["meta_notes"]["decoder"]["done_utc"]}
            V[h] = LATE if dec_state == "late" else NR
            m1 = f"{V[h]} (측정 decoder 가 03:00Z 까지 없음, 23)" if dec_state == "late" else V[h]
        mw = {w: comp[h]["a200"][w]["mark"] for w in WIN}
        tail = ", ".join([f"25 step 까지는 {mw['W2']}", f"50 step 까지는 {mw['W3']}"])
        win_notes = []
        for w in ("W2", "W3"):
            if border.get("a200") and border["a200"][w] > 0.50:
                win_notes.append(f"{w}: 화면 끝에 닿은 모래가 많다 (비 {border['a200'][w]:.2f})")
        if clipm.get("a200") and clipm["a200"]["W3"] > 0.50:
            win_notes.append(f"W3: 작업 공간의 끝에 닿은 움직임이 많다 (clip 비율 {clipm['a200']['W3']:.2f})")
        S[h] = (f"sand_sim 의 2 배 모래에서 {lead} {m1} (seed 하나, 예비; " + "; ".join(notes_common + bnote) + "). " + tail
                + (" (" + "; ".join(win_notes) + ")" if win_notes else ""))
    R["verdicts"], R["sentences"] = V, S

    # predictions
    def ptrue(v):
        return v if v not in ("참", "거짓") else (v == "참")
    st4 = [row_ok.get(r) for r in ROWS]
    p1 = ((LATE if "마감 뒤" in st4 else NR) if any(s not in ("ok", "gate", "도구") for s in st4) else
          ("읽지 않음 (도구)" if "도구" in st4 else all(s == "ok" for s in st4)))
    R["predictions"] = {"1 sand four rows pass the gate": p1, "3 H-width (DINO-WM) 참": ptrue(V["H-width (DINO-WM)"]),
                        "4 H-width (PT-C) 참": ptrue(V["H-width (PT-C)"]), "5 H-model 참": ptrue(V["H-model"]),
                        "8 far amount made as 3.0": ("a300" in present) if present else NR,
                        "2, 6, 7 water_sim": "읽지 못함 (water_sim 은 마감 뒤)"}
    R["record_problems"] = PROB
    OUT.write_text(json.dumps(R, indent=1, ensure_ascii=False))
    print("wrote", OUT)
    if PROB:
        sys.exit(3)


if __name__ == "__main__":
    main()
