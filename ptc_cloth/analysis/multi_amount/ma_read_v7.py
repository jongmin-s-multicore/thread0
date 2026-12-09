"""VERSION 7 (= version 6 57583419, Engineer passed, plus design 37, 98542218: the water V-decode file; replaces version 6; before any seed-1 or
  water value). Without decoder/vdecode_v2.json the V-decode is decoder/vdecode.json itself ("passed" and "utc"; all present copies equal), not the
  meta's decoder.vdecode; the meta's vdecode, when present, must agree with the file (else record problem, as before). No vdecode file at all and no
  meta vdecode -> "없음". The decoder end time max(meta.decoder.trained_utc, V-decode utc) is written as narrative ("done_utc"). Version 6's sentence
  bracket is unchanged (the Engineer's wording note is handled in the reading record). Everything else is version 6.
VERSION 6 text follows.
VERSION 6 (= version 5 03646a6f read per seed, plus design 36, 993d2e2f: two seeds and water_sim; a new reader beside version 5, which stays the
  seed-0 sand reading; written before any seed-1 or water value).
Analyst (2026-12-09). Sealed reading of design results/lab/design/20261209_multi_amount/design.md 36.1-36.2 (with 4.1-4.4, 12.2, 18, 23, 27-35 unchanged).
Inputs (Coder1's message 2026-12-09T02:5xZ): --seed0 DIR and --seed1 DIR, each with the version-5 layout: DIR/eval/<ROW>_<ckpt>.npz (or _tok.npz),
  DIR/eval/run_status_<ROW>.json, DIR/decoder/vdecode.json, DIR/decoder/vdecode_v2.json (sand only; for seed 1 the decoder folder is a link to seed 0's).
  sand: --seed0 runs/multi_amount/sand --seed1 runs/multi_amount/sand/seed1; water: --env water --seed0 runs/multi_amount/water --seed1
  runs/multi_amount/water/seed1. The meta of a seed-k file (k > 0) has "seed": k, seed-0 files have no "seed" key or 0 (else record problem).
No deadline (36.0, the user's words through Lab: (사용자 요청)): no "마감 뒤" state, no 03:00Z / 04:00Z line, no file-mtime rule.
  Missing files are "읽지 못함 (seed <k> 의 <row> 없음)".
Measurement decoder (19.2, 23, 34, 35): one decoder for every row and seed (the meta decoder sha256 must be one value; else record problem). When
  decoder/vdecode_v2.json exists (in any seed folder; all present copies must have the same sha256) its "passed" is the V-decode; otherwise the meta's
  decoder.vdecode.passed (water: ma_eval_v2 writes vdecode.json with 34's threshold from the start, Coder1). V-decode passed -> "done"; false -> pixel
  verdicts "읽지 못함 (측정 decoder 의 V-decode 를 넘지 못함)"; _tok files or no decoder -> "읽지 못함 (측정 decoder 없음)". The rule-applied marks are
  still written under "marks_without_decoder" when px keys exist and the V-decode failed.
Per seed (version 5 unchanged): gate 4.2 per checkpoint and row (PT-C >= 4 of 5, DINO-WM 2 of 2; tool amounts 27-31, gate first 33), G-long 12.2 per seed
  and row (e(W) at 1.0 <= 0.20 with the gate's counts), R-bar_W(a) per seed and row = mean over the row's checkpoints of that seed, e_a, u(k), token
  narrative (23). V-read, small-difference columns, P_EncDec-0 steps and G1 come from the Real and Enc-Dec arrays, which must be the same in every file of
  every seed (episodes equal, real and encdec rtol 1e-6, edge and clip equal; else record problem).
Two seeds (36.2): a row's seeds for window W are the seeds whose row state is "ok" (gate passed, no tool) and, for W2 and W3, whose G-long passed for W.
  Row value = mean of R-bar over those seeds. A seed with state "gate" or "도구" is left out with the note "<row> 의 seed <k> 은 gate" (or "은 gate
  읽지 않음 (도구)"); a seed left out by G-long gets "<row> 의 seed <k> 은 G-long (W)". No seed left: the version-5 cell ("읽지 않음 (<row> 의 gate)",
  "가르지 못함 (<row> 의 gate 읽지 않음 (도구))", "읽지 않음 (범위 안 gate, W)").
  Interval: per amount a new default_rng(0), multinomial weights for amount a first, then for 1.0 (version 5); the same weights for every row, seed,
  checkpoint and window; D per draw = mean over X's seeds - mean over Y's seeds; 2.5 / 97.5 percentiles.
  Marks (4.3 plus the seed condition, 36.2): seed values vX, vY = point R-bar per seed of each row's seeds.
    "X 가 더 지킨다": D >= 0.10, lo > 0, min(vX) > max(vY).
    "X 가 덜 지킨다": D <= -0.10, hi < 0, max(vX) < min(vY).
    "다르지 않다": |D| < 0.05, -0.10 <= lo, hi <= 0.10, and |vX_k - vY_k| < 0.10 for every seed k that both rows keep.
    else 가르지 못함.
  Per-seed marks (version 5 rule on each common seed, same draws) are narrative ("per_seed").
Verdicts (4.4, a200, W1, two seeds): H-width (DINO-WM), H-width (PT-C), H-model; 참 / 거짓 / 가르지 못함 as version 5. Sentence:
  "<env>_sim 의 2 배 <모래|물>에서 <subject> <mark> (두 seed; S 판 (설계 1.4, 한계 3)[; notes]). 25 step 까지는 <W2>, 50 step 까지는 <W3>".
  The seed-0 verdict (version 5 output for sand) is not rewritten here.
Border (18) and clip (12.2) from seed 0's arrays (data facts); water's clip is a float share per step (Coder1), read with the same median rule.
  Notes: border median > 0.50 at a100 or a200 in W1 -> sentence; W2/W3 at a200 -> window note; clip median > 0.50 at a200 in W3 -> W3 note.
Not read by this version: 36.3's table-off water note (its record file is not given yet).
Predictions (predictions.md): sand 9 = seed 1's four rows all "ok"; 10, 11, 12 = the two-seed verdicts 참. water: 2 = seed 0's four rows all "ok" (the
  prediction was written for one seed), 6 = H-width (DINO-WM) 참, 7 = H-model 참 (two seeds).
Record problems (exit 3 after writing OUT): version 5's, plus seed meta, cross-seed array equality, decoder sha256 across seeds, vdecode_v2 copies differing.
Usage: CUDA_VISIBLE_DEVICES= envs/dino_wm/bin/python -I ma_read_v7.py OUT_JSON --seed0 DIR --seed1 DIR [--env sand|water] [--draws N (tests only)].
  Prints only "wrote <path>".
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
SEEDS = (0, 1)
NR = "읽지 못함"
PATCH = 256.0
PROB = []
NAME = {"PTC_single": "PT-C single", "PTC_multi": "PT-C multi", "DINOWM_single": "DINO-WM single", "DINOWM_multi": "DINO-WM multi"}
COMP = {"H-width (DINO-WM)": ("DINOWM_multi", "DINOWM_single", "multi"), "H-width (PT-C)": ("PTC_multi", "PTC_single", "multi"),
        "H-model": ("PTC_multi", "DINOWM_multi", "PT-C"), "single PT-C vs DINO-WM": ("PTC_single", "DINOWM_single", "PT-C")}
NOUN = {"sand": "모래", "water": "물"}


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


def mark1(D, lo, hi, x):
    """version 5 mark (one seed)"""
    if not all(np.isfinite([D, lo, hi])):
        return "가르지 못함"
    if D >= 0.10 and lo > 0:
        return f"{x} 가 더 지킨다"
    if abs(D) < 0.05 and -0.10 <= lo and hi <= 0.10:
        return "다르지 않다"
    if D <= -0.10 and hi < 0:
        return f"{x} 가 덜 지킨다"
    return "가르지 못함"


def mark2(D, lo, hi, x, vx, vy, pairs):
    """36.2: 4.3 thresholds plus the seed condition"""
    if not all(np.isfinite([D, lo, hi] + list(vx) + list(vy))):
        return "가르지 못함"
    if D >= 0.10 and lo > 0 and min(vx) > max(vy):
        return f"{x} 가 더 지킨다"
    if D <= -0.10 and hi < 0 and max(vx) < min(vy):
        return f"{x} 가 덜 지킨다"
    if abs(D) < 0.05 and -0.10 <= lo and hi <= 0.10 and all(abs(p) < 0.10 for p in pairs):
        return "다르지 않다"
    return "가르지 못함"


def verdict(m, x):
    if m == f"{x} 가 더 지킨다":
        return "참"
    if m in ("다르지 않다", f"{x} 가 덜 지킨다"):
        return "거짓"
    return "가르지 못함" if m.startswith("가르지 못함") else m


def load(s, DS, files):
    """one seed: per row (rec, {label: arrays}), metas, kinds; no deadline"""
    ev = DS / "eval"
    rows, metas, kinds = {}, {}, {}
    for r in ROWS:
        ps = []
        for c in CKPTS[r]:
            full, tok = ev / f"{r}_{c}.npz", ev / f"{r}_{c}_tok.npz"
            if full.exists():
                ps.append((c, full, "full"))
            elif tok.exists():
                ps.append((c, tok, "tok"))
        st_p = ev / f"run_status_{r}.json"
        st = json.load(open(st_p)) if st_p.exists() else {}
        if st_p.exists():
            files[f"seed{s}/{st_p.relative_to(DS)}"] = sha(st_p)
        rec = {"files": [p.name for _, p, _ in ps], "train_finished_utc": st.get("train_finished_utc"), "eval_utc": st.get("eval_utc"),
               "status": "ok" if len(ps) == len(CKPTS[r]) else "missing"}
        ck = {}
        if rec["status"] == "ok":
            if len({k for _, _, k in ps}) > 1:
                PROB.append(f"seed {s} {r}: full and _tok files mixed")
            for c, p, k in ps:
                lab = f"{r}_{c}"
                kinds[lab] = k
                files[f"seed{s}/{p.relative_to(DS)}"] = sha(p)
                z = np.load(p, allow_pickle=False)
                d = {q: np.asarray(z[q]) for q in z.files if q != "meta"}
                try:
                    m = json.loads(str(z["meta"])) if "meta" in z.files else None
                except Exception:
                    m = None
                if not isinstance(m, dict):
                    PROB.append(f"seed {s} {p.name}: meta missing or not json")
                else:
                    if int(m.get("seed", 0) or 0) != s:
                        PROB.append(f"seed {s} {p.name}: meta seed {m.get('seed')} (expected {s})")
                metas[lab] = m
                ck[lab] = d
        rec["checkpoints"] = sorted(ck)
        rows[r] = (rec, ck)
    return rows, metas, kinds


def check_shapes(data, kinds):
    """data: {seed: rows}; amounts present everywhere; equal episodes, real, encdec, edge, clip in every file of every seed"""
    present = None
    for s, rows in data.items():
        for r, (rec, ck) in rows.items():
            for lab, d in ck.items():
                have = {a for a in AMTS if f"z1/{a}" in d}
                for a in ("a100", "a200"):
                    if a not in have:
                        PROB.append(f"seed {s} {lab}: {a} missing")
                present = have if present is None else present & have
                extra = sorted({k.split("/")[-1] for k in d if re.match(r".*/a\d{3}$", k)} - set(AMTS))
                if extra:
                    PROB.append(f"seed {s} {lab}: unknown amount keys {extra}")
    present = sorted(present or [], key=amt)
    ref = {}
    for s, rows in data.items():
        for r, (rec, ck) in rows.items():
            for lab, d in ck.items():
                for a in present:
                    need = ("px/real", "z1", "z1copy", "edge", "clip", "tokmse") + (("px/encdec", "px/roll", "px/one") if kinds[s][lab] == "full" else ())
                    for q in need:
                        k = f"{q}/{a}"
                        if k not in d:
                            PROB.append(f"seed {s} {lab}: {k} missing")
                            continue
                        if d[k].ndim != 2 or d[k].shape[1] != 55:
                            PROB.append(f"seed {s} {lab}: {k} shape {d[k].shape}")
                    if f"episodes/{a}" not in d:
                        PROB.append(f"seed {s} {lab}: episodes/{a} missing")
                        continue
                    if a not in ref:
                        ref[a] = {q: d[f"{q}/{a}"] for q in ("episodes", "px/real", "px/encdec", "edge", "clip") if f"{q}/{a}" in d}
                    else:
                        if not np.array_equal(ref[a]["episodes"], d[f"episodes/{a}"]):
                            PROB.append(f"seed {s} {lab}: episodes/{a} differ from the first file")
                        for q in ("px/real", "px/encdec"):
                            if q in ref[a] and f"{q}/{a}" in d and not np.allclose(ref[a][q], d[f"{q}/{a}"], rtol=1e-6, atol=0, equal_nan=True):
                                PROB.append(f"seed {s} {lab}: {q}/{a} differs from the first file")
                            if q not in ref[a] and f"{q}/{a}" in d:
                                ref[a][q] = d[f"{q}/{a}"]
                        for q in ("edge", "clip"):
                            if q in ref[a] and f"{q}/{a}" in d and not np.array_equal(ref[a][q], d[f"{q}/{a}"]):
                                PROB.append(f"seed {s} {lab}: {q}/{a} differs from the first file")
                    if f"px/roll/{a}" in d and d[f"px/roll/{a}"].ndim == 2 and not np.all(np.isfinite(d[f"px/roll/{a}"][:, 4:55])):
                        PROB.append(f"seed {s} {lab}: px/roll/{a} not finite in columns 4-54")
    return present, ref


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
    ap.add_argument("out")
    ap.add_argument("--seed0", required=True)
    ap.add_argument("--seed1", required=True)
    ap.add_argument("--env", default="sand", choices=["sand", "water"])
    ap.add_argument("--draws", type=int, default=10000)
    A = ap.parse_args()
    OUT = Path(A.out)
    DSS = {0: Path(A.seed0), 1: Path(A.seed1)}
    env, noun = A.env, NOUN[A.env]
    R = {"meta": {"script_sha256": sha(__file__), "design": "multi_amount 98542218 (36.1-36.2, 37; 4.1-4.4, 12.2, 18, 23, 27-35)", "version": 7,
                  "draws": A.draws, "reading_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "dataset": f"{env}_sim",
                  "seed_dirs": {str(s): str(p) for s, p in DSS.items()}}}
    files, data, metas, kinds = {}, {}, {}, {}
    for s in SEEDS:
        data[s], metas[s], kinds[s] = load(s, DSS[s], files)
    R["inputs_sha256"] = files
    R["rows"] = {str(s): {r: rec for r, (rec, _) in data[s].items()} for s in SEEDS}
    present, ref = check_shapes(data, kinds)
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
    okl = [(s, lab) for s in SEEDS for r, (rec, ck) in data[s].items() if rec["status"] == "ok" for lab in ck]
    pix = bool(okl) and all(kinds[s][l] == "full" for s, l in okl)
    R["pixel_files"] = pix
    R["amounts_present"] = present

    # meta notes and decoder (no deadline)
    red, units, destd, decs = set(), set(), set(), set()
    for s in SEEDS:
        for lab, m in metas[s].items():
            if not isinstance(m, dict):
                continue
            red.add(m.get("reduction_step"))
            units.add(m.get("px_unit"))
            if lab.startswith("PTC"):
                destd.add(str(m.get("ptc_destandardized")))
            dec = m.get("decoder")
            if isinstance(dec, dict):
                if dec.get("fallback"):
                    PROB.append(f"seed {s} {lab}: decoder.fallback true (design 23 removed the fallback)")
                vd = dec.get("vdecode") or {}
                decs.add((dec.get("sha256"), dec.get("trained_utc"), vd.get("passed"), vd.get("utc")))
    if units and units != {"224x224 pixel count"}:
        PROB.append(f"meta px_unit {sorted(map(str, units))} (expected '224x224 pixel count')")
    if len({d[0] for d in decs}) > 1:
        PROB.append(f"decoder sha256 differs between files or seeds: {len({d[0] for d in decs})} kinds")
    if len(decs) > 1:
        PROB.append(f"decoder fields differ between files or seeds: {len(decs)} kinds")
    red = max([x for x in red if isinstance(x, int)], default=0)
    v1s, v2s = {}, {}
    for s in SEEDS:
        for nm, store in (("vdecode.json", v1s), ("vdecode_v2.json", v2s)):
            p = DSS[s] / "decoder" / nm
            if p.exists():
                files[f"seed{s}/decoder/{nm}"] = sha(p)
                store[s] = (sha(p), json.load(open(p)))
    for nm, store in (("vdecode.json", v1s), ("vdecode_v2.json", v2s)):
        if len({v[0] for v in store.values()}) > 1:
            PROB.append(f"decoder/{nm} differs between the seed folders")
    first = next(iter(decs))[2:] if len(decs) == 1 else None
    if v1s and first is not None and first != (None, None):
        v = next(iter(v1s.values()))[1]
        if (v.get("passed"), v.get("utc")) != first:
            PROB.append("decoder/vdecode.json passed/utc differ from the files' meta")
    vutc = None
    if v2s:
        v2 = next(iter(v2s.values()))[1]
        vpass, vutc = v2.get("passed"), v2.get("utc")
        if not isinstance(vpass, bool) or not v2.get("utc"):
            PROB.append("decoder/vdecode_v2.json without a boolean passed and a utc")
        if len(decs) == 1 and v2.get("decoder_sha256") and next(iter(decs))[0] and v2["decoder_sha256"] != next(iter(decs))[0]:
            PROB.append("decoder/vdecode_v2.json decoder_sha256 differs from the files' meta decoder sha256")
        used = "vdecode_v2.json (34, 35)"
    elif v1s:
        v1 = next(iter(v1s.values()))[1]
        vpass, vutc = v1.get("passed"), v1.get("utc")
        if not isinstance(vpass, bool) or not v1.get("utc"):
            PROB.append("decoder/vdecode.json without a boolean passed and a utc")
        used = "vdecode.json (37)"
    else:
        vpass = first[0] if first else None
        vutc = first[1] if first else None
        used = "meta decoder.vdecode (no vdecode file)"
    trs = {d[1] for d in decs if d[1]}
    done_utc = None
    if vpass is True and len(trs) == 1 and vutc:
        done_utc = max(str(next(iter(trs))), str(vutc))
    if not pix or not decs:
        dec_state = "없음"
    elif vpass is True:
        dec_state = "done"
    else:
        dec_state = "V-decode 를 넘지 못함"
    R["meta_notes"] = {"reduction_step": red, "ptc_destandardized": sorted(destd),
                       "decoder": {"state": dec_state, "V-decode used": used, "V-decode passed": vpass, "V-decode utc": vutc, "done_utc (서술)": done_utc,
                                   "first V-decode (서술)": {"passed": first[0], "utc": first[1]} if first else None}}
    windows = ["W1", "W2"] if red >= 3 else ["W1", "W2", "W3"]

    # decoder-free narrative (23): per seed and the mean of the seeds that have the row
    tokfree = {}
    for s in SEEDS:
        for r, (rec, ck) in data[s].items():
            if rec["status"] != "ok":
                continue
            tokfree.setdefault(r, {}).setdefault(f"seed{s}", {})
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
                    e[w] = float(np.mean(vals))
                t = {"E1": e}
                if all(f"tokret/{a}" in d for d in ck.values()):
                    tr = [np.asarray(d[f"tokret/{a}"], np.float64) for d in ck.values()]
                    t["tokret"] = {w: float(np.mean([np.nanmean(x[cols(w)]) for x in tr])) for w in WIN}
                if all(f"tokmse/{a}" in d for d in ck.values()):
                    tm = [np.asarray(d[f"tokmse/{a}"], np.float64) for d in ck.values()]
                    t["tokmse"] = {w: float(np.mean([np.nanmean(x[:, cols(w)]) for x in tm])) for w in WIN}
                tokfree[r][f"seed{s}"][a] = t
    for r, per in tokfree.items():
        ss = [k for k in per if k.startswith("seed")]
        per["mean"] = {a: {q: {w: float(np.mean([per[k][a][q][w] for k in ss])) for w in WIN}
                           for q in per[ss[0]][a] if all(q in per[k][a] for k in ss)} for a in present}
    R["decoder_free_narrative"] = tokfree

    # border (18) and clip (12.2): seed 0's arrays (checked equal across files and seeds)
    border, clipm = {}, {}
    for a in present:
        border[a] = {w: float(np.median(np.asarray(ref[a]["edge"], np.float64)[:, cols(w)].mean(1))) for w in WIN} if "edge" in ref[a] else None
        clipm[a] = {w: float(np.median(np.asarray(ref[a]["clip"], np.float64)[:, cols(w)].mean(1))) for w in WIN} if "clip" in ref[a] else None
    R["border_median"], R["clip_median"] = border, clipm

    # gate per seed
    gate, row_ok = {}, {}
    for s in SEEDS:
        gate[s], row_ok[s] = {}, {}
        for r, (rec, ck) in data[s].items():
            kind = r.split("_")[1]
            if rec["status"] != "ok":
                row_ok[s][r] = "missing"
                continue
            if not pix:
                row_ok[s][r] = "tok"
                continue
            g = {lab: gate_ckpt(d, kind, zenc, tool_amt) for lab, d in ck.items()}
            n = sum(v["passed_nontool"] for v in g.values())
            gate[s][r] = {"checkpoints": g, "n_pass_nontool": n}
            if n < (4 if r.startswith("PTC") else 2):
                row_ok[s][r] = "gate"
            elif any(v["tool"] for v in g.values()):
                row_ok[s][r] = "도구"
            else:
                row_ok[s][r] = "ok"
    R["gate"] = {str(s): gate[s] for s in SEEDS}
    R["row_state"] = {str(s): row_ok[s] for s in SEEDS}

    def finish_no_pixel(state):
        V = {h: state for h in ("H-width (DINO-WM)", "H-width (PT-C)", "H-model")}
        R["verdicts"], R["sentences"] = V, dict(V)
        R["predictions"] = preds(V)
        R["record_problems"] = PROB
        OUT.write_text(json.dumps(R, indent=1, ensure_ascii=False))
        print("wrote", OUT)
        sys.exit(3 if PROB else 0)

    def preds(V):
        def ptrue(v):
            return v if v not in ("참", "거짓") else (v == "참")

        def four(s):
            st = [row_ok[s].get(r) for r in ROWS]
            if any(x in ("missing", "tok") for x in st):
                return NR
            return "읽지 않음 (도구)" if "도구" in st else all(x == "ok" for x in st)
        if env == "sand":
            return {"9 sand seed 1 four rows pass the gate": four(1), "10 H-width (DINO-WM) 참 (두 seed)": ptrue(V["H-width (DINO-WM)"]),
                    "11 H-width (PT-C) 참 (두 seed)": ptrue(V["H-width (PT-C)"]), "12 H-model 참 (두 seed)": ptrue(V["H-model"])}
        return {"2 water four rows pass the gate (seed 0)": four(0), "6 water H-width (DINO-WM) 참 (두 seed)": ptrue(V["H-width (DINO-WM)"]),
                "7 water H-model 참 (두 seed)": ptrue(V["H-model"])}

    if not pix:
        finish_no_pixel(f"{NR} (측정 decoder 없음)")

    # V-read, small-difference columns (seed-independent), G-long per seed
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
    for s in SEEDS:
        glong[s] = {}
        for r, (rec, ck) in data[s].items():
            if row_ok[s].get(r) not in ("ok", "gate", "도구"):
                continue
            per = {}
            for lab, d in ck.items():
                roll, enc = np.asarray(d["px/roll/a100"], np.float64), np.asarray(d["px/encdec/a100"], np.float64)
                per[lab] = {w: float(abs(np.log(roll[:, cols(w)].sum() / enc[:, cols(w)].sum()))) for w in WIN}
            need = 4 if r.startswith("PTC") else 2
            glong[s][r] = {"checkpoints": per, **{f"passed_{w}": sum(v[w] <= 0.20 for v in per.values()) >= need for w in ("W2", "W3")}}
    R["G_long"] = {str(s): glong[s] for s in SEEDS}

    X = {s: {r: {lab: {q: {a: np.asarray(d[f"px/{q}/{a}"], np.float64) for a in present} for q in ("roll", "one", "encdec")} for lab, d in ck.items()}
             for r, (rec, ck) in data[s].items() if rec["status"] == "ok"} for s in SEEDS}

    def rbar(s, r, a, w, q, Wa, W1):
        kc = np.array(keep[a][w])
        vals = []
        for lab, d in X[s][r].items():
            Pa, P1 = wmean(Wa, d[q][a], kc), wmean(W1, d[q]["a100"], kc)
            Ea, E1 = wmean(Wa, d["encdec"][a], kc), wmean(W1, d["encdec"]["a100"], kc)
            vals.append(((Pa - P1) / (Ea - E1)).mean(-1))
        return np.mean(vals, 0)

    # retention, e_a, u(k) per seed (narrative) and seed means of retention over the "ok" seeds
    ret, ea, uk = {}, {}, {}
    for s in SEEDS:
        ret[s], ea[s], uk[s] = {}, {}, {}
        for r in X[s]:
            kind = r.split("_")[1]
            ret[s][r], ea[s][r], uk[s][r] = {}, {}, {}
            for a in present:
                c = cols("W1")
                cz = np.array([k for k in c if k not in zenc.get(a, set())])
                if a in g1tool and a in TRAIN[kind]:
                    ea[s][r][a] = "읽지 않음 (도구, G1)"
                elif len(cz) == 0:
                    ea[s][r][a] = "읽지 않음 (도구, P_EncDec 0)"
                else:
                    ev = [e_of(d["roll"][a], d["encdec"][a], cz) for d in X[s][r].values()]
                    van = sorted({int(k) for d in X[s][r].values() for k in cz if d["roll"][a][:, k].mean() == 0})
                    ea[s][r][a] = (float(np.mean([x[0] for x in ev])) if not van else f"∞ (사라진 step {len(van)}/{len(c)})")
                if a != "a100":
                    ret[s][r][a] = {w: ("읽지 않음 (도구, P_EncDec 0)" if a in ptool else
                                        "읽지 않음 (도구, G1)" if (a in g1tool and a in TRAIN[kind]) else
                                        "읽지 않음 (실제의 차가 작음)" if len(keep_raw[a][w]) < 4 else
                                        f"읽지 않음 (도구, P_EncDec 0, {w})" if len(keep[a][w]) < 4 else
                                        {"roll": float(rbar(s, r, a, w, "roll", None, None)), "one": float(rbar(s, r, a, w, "one", None, None))})
                                    for w in WIN}
                av = amt(a)
                if EDGE_LO[kind] <= av <= EDGE_HI[kind]:
                    continue
                edge = EDGE_HI[kind] if av > EDGE_HI[kind] else EDGE_LO[kind]
                dd = abs(np.log(av / edge))
                us = []
                for d in X[s][r].values():
                    with np.errstate(all="ignore"):
                        g = np.log(d["roll"][a].mean(0) / d["encdec"][a].mean(0))
                    g = -g if av > edge else g
                    us.append(g[4:54] / dd)
                uk[s][r][a] = {"a_edge": edge, "u_k1_50": [float(v) for v in np.mean(us, 0)]}
    R["retention"] = {str(s): ret[s] for s in SEEDS}
    R["e_a"] = {str(s): ea[s] for s in SEEDS}
    R["u_k"] = {str(s): uk[s] for s in SEEDS}

    def seeds_of(r, w):
        """(usable seeds, notes, empty-cell mark or None) for row r in window w"""
        st = {s: row_ok[s].get(r) for s in SEEDS}
        miss = [s for s in SEEDS if st[s] == "missing"]
        if miss:
            return [], [], f"{NR} (" + ", ".join(f"seed {s} 의 {NAME[r]} 없음" for s in miss) + ")"
        ok = [s for s in SEEDS if st[s] == "ok"]
        notes = [f"{NAME[r]} 의 seed {s} 은 gate" for s in SEEDS if st[s] == "gate"]
        notes += [f"{NAME[r]} 의 seed {s} 은 gate 읽지 않음 (도구)" for s in SEEDS if st[s] == "도구"]
        if not ok:
            if any(st[s] == "gate" for s in SEEDS):
                return [], notes, f"읽지 않음 ({NAME[r]} 의 gate)"
            return [], notes, f"가르지 못함 ({NAME[r]} 의 gate 읽지 않음 (도구))"
        if w != "W1":
            gl = [s for s in ok if not glong[s][r][f"passed_{w}"]]
            notes += [f"{NAME[r]} 의 seed {s} 은 G-long ({w})" for s in gl]
            ok = [s for s in ok if s not in gl]
            if not ok:
                return [], notes, f"읽지 않음 (범위 안 gate, {w})"
        return ok, notes, None

    comp, pending = {}, []
    for name, (rx, ry, x) in COMP.items():
        comp[name] = {}
        for a in [b for b in present if b != "a100"]:
            comp[name][a] = {}
            for w in WIN:
                if w not in windows:
                    comp[name][a][w] = {"mark": "하지 않음 (14.2 의 3)"}
                    continue
                sx, nx, ex = seeds_of(rx, w)
                sy, ny, ey = seeds_of(ry, w)
                empty = [e for e in (ex, ey) if e]
                if empty:
                    comp[name][a][w] = {"mark": empty[0] if len(empty) == 1 or empty[0] == empty[1] else empty[0] + "; " + empty[1],
                                        "notes": nx + ny}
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
                comp[name][a][w] = None
                pending.append((name, a, w, sx, sy, nx + ny))
    for a in [b for b in present if b != "a100"]:
        jobs = [p for p in pending if p[1] == a]
        if not jobs:
            continue
        rng = np.random.default_rng(0)
        na = ref[a]["px/real"].shape[0]
        n1 = ref["a100"]["px/real"].shape[0]
        Wa = rng.multinomial(na, np.full(na, 1.0 / na), size=A.draws).astype(np.float64)
        W1 = rng.multinomial(n1, np.full(n1, 1.0 / n1), size=A.draws).astype(np.float64)
        for name, _, w, sx, sy, notes in jobs:
            rx, ry, x = COMP[name]
            px = {s: float(rbar(s, rx, a, w, "roll", None, None)) for s in sx}
            py = {s: float(rbar(s, ry, a, w, "roll", None, None)) for s in sy}
            bx = {s: rbar(s, rx, a, w, "roll", Wa, W1) for s in sx}
            by = {s: rbar(s, ry, a, w, "roll", Wa, W1) for s in sy}
            D = float(np.mean(list(px.values())) - np.mean(list(py.values())))
            b = np.mean([bx[s] for s in sx], 0) - np.mean([by[s] for s in sy], 0)
            lo, hi = float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))
            common = [s for s in SEEDS if s in sx and s in sy]
            pairs = [px[s] - py[s] for s in common]
            per = {}
            for s in common:
                bs = bx[s] - by[s]
                l1, h1 = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
                per[f"seed{s}"] = {"D": px[s] - py[s], "lo": l1, "hi": h1, "mark": mark1(px[s] - py[s], l1, h1, x)}
            comp[name][a][w] = {"D": D, "lo": lo, "hi": hi, "mark": mark2(D, lo, hi, x, list(px.values()), list(py.values()), pairs),
                                "seeds_X": {f"seed{s}": v for s, v in px.items()}, "seeds_Y": {f"seed{s}": v for s, v in py.items()},
                                "per_seed (서술)": per, "notes": notes}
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
            bnote.append(f"{amt(a):.1f} 배에서 화면 끝에 닿은 {noun}이 많다 (비 {border[a]['W1']:.2f})".replace("모래이", "모래가"))
    for h, (lead, x) in subj.items():
        if "a200" not in comp[h]:
            V[h] = NR
            S[h] = NR
            continue
        cell = comp[h]["a200"]["W1"]
        m1 = cell["mark"]
        V[h] = verdict(m1, x)
        if dec_state != "done":
            R.setdefault("marks_without_decoder", {})[h] = {"verdict": V[h], "mark": m1}
            V[h] = f"{NR} (측정 decoder 의 V-decode 를 넘지 못함)"
            m1 = V[h]
        mw = {w: comp[h]["a200"][w]["mark"] for w in WIN}
        tail = ", ".join([f"25 step 까지는 {mw['W2']}", f"50 step 까지는 {mw['W3']}"])
        snotes = list(dict.fromkeys(cell.get("notes", [])))
        win_notes = []
        for w in ("W2", "W3"):
            if border.get("a200") and border["a200"][w] > 0.50:
                win_notes.append(f"{w}: 화면 끝에 닿은 {noun}이 많다 (비 {border['a200'][w]:.2f})".replace("모래이", "모래가"))
        if clipm.get("a200") and clipm["a200"]["W3"] > 0.50:
            win_notes.append(f"W3: 작업 공간의 끝에 닿은 움직임이 많다 (clip 비율 {clipm['a200']['W3']:.2f})")
        S[h] = (f"{env}_sim 의 2 배 {noun}에서 {lead} {m1} (두 seed; " + "; ".join(notes_common + snotes + bnote) + "). " + tail
                + (" (" + "; ".join(win_notes) + ")" if win_notes else ""))
    R["verdicts"], R["sentences"] = V, S
    R["predictions"] = preds(V)
    R["record_problems"] = PROB
    OUT.write_text(json.dumps(R, indent=1, ensure_ascii=False))
    print("wrote", OUT)
    if PROB:
        sys.exit(3)


if __name__ == "__main__":
    main()
