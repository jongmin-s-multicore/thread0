"""VERSION 2 (= version 1 1d699061, Engineer passed, plus the Engineer's two wording notes (record 110); before any R1 seed 1 or 2 value): the sentence
uses the verb form ("C 보다 덜 옮긴다 / 더 옮긴다", "C 와 다르지 않다", "C 와 가르지 못한다", otherwise the mark itself) instead of the mark with its own
subject, and "seed k 은/는" takes the particle of the digit (0, 1 -> 은; 2 -> 는). Nothing else changes.
VERSION 1 text follows.
Analyst sealed reading of the PT-C mechanism design section 60 (design.md ab98acc8: 60.1-60.4), written 2026-12-08 before any value of R1 seed 1
or seed 2. A companion of pm_read_v31.py (9cf7b9b3, passed, frozen): v31 is not changed and keeps every verdict (R stays 거짓, E4); this script writes
only the 60 narrative. It reuses v31's quantities: P = S(roll)/S(real) over model steps 4..12, P_EncDec = S(px_pair)/S(real) (lc6p_common COUNTS and
stage0/vread.npz), u (4.1) = sign * ln(P / P_EncDec) / |ln(R_s / R_edge)|, the gate G1-G3 per checkpoint (G2 thresholds of v31), the V-frame two eye counts
(32-33), and the 13.1 bootstrap (per size a new default_rng(0), multinomial weights for the size first, then its edge set; 10,000 draws; the same draws
for every row, seed and checkpoint; seed means per draw) -- the draws are the same as v31's rollout draws.

Rows: R1 seeds 0, 1, 2 at RUNS/eval/R1_s<k>_e26..e30.npz (divergence RUNS/r1_s<k>/R1_DIVERGED or status.json "diverged" naming R1_s<k>); stored C, M
(runs/cloth_mid4/eval/PTC_s<S>_e<k>.npz, M_s<S>_e<k>.npz, seeds 0-2) and B (dino_mid4.npz, v31's B_SEEDS). Eye counts: Analyst --eye file rows "R1" (seed 0),
"R1s1", "R1s2" ({"utc", "checkpoints": {"R1_s<k>_eNN": {"pass", ...}}}); Engineer <eye2-dir>/vframe_eye2_R1_s<k>.json ("locked_utc", same checkpoint keys).
Seed state (60.1, 60.3): "pass" = five files, no divergence, the two eye counts present and equal per checkpoint, >= 4 checkpoints passing gate and eye;
"gate" = read but fewer than 4; "발산" = divergence; "마감 뒤" = any file mtime or either eye time after 2026-12-09T04:00:00Z, or the seed not complete when
the reading time (--now, default the clock) is after it; "읽지 못함" = not complete before that time, or the two eye counts differ.
Three-seed reading (60.2, sizes 4.2 / 2.00 / 2.48 at pr420/a420, nine/a248, nine/a200; R1 vs C and R1 vs B):
  R1 value = mean over the passing seeds of the seed value (mean of its five checkpoints, draw by draw); ref value = mean of all its seeds (as v31).
  D = u_R1 - u_ref; interval 2.5 / 97.5 % of the drawn D. Two or more passing seeds: "R1 이 덜 옮긴다" D <= -0.10, hi < 0, max u_R1 (passing seeds) <
  min u_ref (seeds); "R1 이 더 옮긴다" D >= 0.10, lo > 0, min u_R1 > max u_ref; "다르지 않다" |D| < 0.05 and -0.10 <= lo, hi <= 0.10; else 가르지 못함.
  One passing seed: v31's 4.1 rule with the ref seed range (덜: D <= -0.10, hi < 0, u_R1 < every ref seed; 더: D >= 0.10, lo > 0, u_R1 > every ref seed;
  다르지 않다: |D| < 0.05 and u_R1 inside the ref seed range; else 가르지 못함). No passing seed -> "읽지 않음 (R1 의 gate)". P_EncDec of the size outside
  [0.90, 1.10] -> "읽지 않음 (V-read-D)".
  Sentence (60.2, 60.3): "R-TF (PT-C 꼴, teacher forcing) 는 4.2 배 천을 C 보다 <표시> (cloth mid4, <세 seed | 두 seed, seed k 는 <마감 뒤 / gate / 발산>
  | seed 하나, seed k 는 ...>)". Beside it (narrative): R's prediction "R1 이 C 보다 더 옮긴다" (27.3) and Paper's "R1 이 C 보다 덜 옮긴다". R's verdict
  is not changed (v31: 거짓, E4).
In-range bias b (60.4, narrative): per in-range set (0.60, 0.80, 1.00, 1.25, 1.60) and per checkpoint b = mean over k = 4..12 of
  ln(sum_ep roll_k / sum_ep px_pair_k) (= ln(P_roll(k) / P_EncDec(k)), signed, > 0 draws larger), seed value = mean of its checkpoints, also exp(b);
  rows R1 per seed (every seed with five files, whatever its gate), C, B, M per seed and the mean of their seeds; G2 (v31 thresholds) per checkpoint
  beside. Long rollout (60.4 last line, --long-runs/--long-store): per window W1 (k 1-9), W2 (10-25), W3 (26-50) at ind (1.00), b_W = mean over k in W of
  ln(sum_ep roll_k / sum_ep px_encdec_k) from <long-runs>/eval/<row>_s<k>.npz px/roll/ind (n, 56; k = column 3 + k) and <long-store>/prep_ind.npz px_encdec
  (first n rows), for every row file present (R1_s0 and the C, B, M seeds); narrative.
Usage: CUDA_VISIBLE_DEVICES= envs/dino_wm/bin/python -I pm_r1seeds_v1.py RUNS OUT_JSON --eye EYE [--eye2-dir D] [--now ISO] [--long-runs runs/long_rollout
  --long-store data_ssd/long_rollout] [--draws N (tests only)]. Prints only "wrote <path>". Record problems (exit 3 after writing): shapes, a seed with
  some but not five files before the deadline is not a problem (state 읽지 못함).
"""
import argparse
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "results" / "lc6_patch"))
import lc6p_common as P  # noqa: E402

C = slice(4, 13)
IN = ["nine/a060", "nine/a080", "nine/ind", "nine/a125", "nine/a160"]
OOR = {"pr420/a420": "large", "nine/a248": "large", "nine/a200": "large"}
SZ = {"nine/a200": "2.00", "nine/a248": "2.48", "pr420/a420": "4.2"}
EDGE = {"small": "nine/a060", "large": "nine/a160"}
G2T = {"nine/a060": 0.20, "nine/a080": 0.10, "nine/ind": 0.10, "nine/a125": 0.10, "nine/a160": 0.20}
KS = (26, 27, 28, 29, 30)
E4M = ROOT / "runs" / "cloth_mid4" / "eval"
B_SEEDS = {1: ["mid4_s1_e15"], 2: ["mid4_s2_e14", "mid4_s2_e15"], 3: ["mid4_s3_e14", "mid4_s3_e15"]}
DEADLINE = dt.datetime(2026, 12, 9, 4, 0, tzinfo=dt.timezone.utc)
WIN = {"W1": (1, 9), "W2": (10, 25), "W3": (26, 50)}
LESS, MORE, SAME, UND, NR = "R1 이 덜 옮긴다", "R1 이 더 옮긴다", "다르지 않다", "가르지 못함", "읽지 못함"
PROB = []


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def rs(a):
    return np.nansum(np.asarray(a, np.float64)[:, C], 1)


def e1err(z1, cp):
    z1, cp = np.asarray(z1, np.float64)[:, C], np.asarray(cp, np.float64)[:, C]
    r = np.nanmean(z1, 1) / np.nanmean(cp, 1)
    r = r[np.isfinite(r)]
    return float(r.mean()) if len(r) else None


def pct(x):
    x = np.asarray(x, np.float64)
    x = x[np.isfinite(x)]
    return (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))) if len(x) else (None, None)


def utc(s):
    return dt.datetime.fromisoformat(str(s).replace("Z", "+00:00")) if s else None


def iso(t):
    return t.strftime("%Y-%m-%dT%H:%M:%SZ") if t else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("out")
    ap.add_argument("--eye", required=True)
    ap.add_argument("--eye2-dir", default=None)
    ap.add_argument("--now", default=None)
    ap.add_argument("--long-runs", default=None)
    ap.add_argument("--long-store", default=None)
    ap.add_argument("--draws", type=int, default=10000)
    a = ap.parse_args()
    RUNS, OUT, DRAWS = Path(a.runs), Path(a.out), a.draws
    now = utc(a.now) if a.now else dt.datetime.now(dt.timezone.utc)
    ins = {}

    def reg(p):
        p = Path(p)
        if p.exists():
            q = p.resolve()
            ins[str(q.relative_to(ROOT)) if str(q).startswith(str(ROOT) + "/") else str(p)] = sha(p)
            return True
        return False

    counts = dict(np.load(P.COUNTS, allow_pickle=False))
    vread = dict(np.load(P.RUNS / "stage0" / "vread.npz", allow_pickle=False))
    reg(P.COUNTS)
    reg(P.RUNS / "stage0" / "vread.npz")
    sets = IN + list(OOR)
    R = {"meta": {"script_sha256": sha(__file__), "design": "ptc_mechanism ab98acc8 (60); quantities of pm_read_v31 9cf7b9b3", "version": 2,
                  "draws": DRAWS, "reading_utc": iso(now), "deadline": iso(DEADLINE)}}

    def load_c(files):
        out = {}
        for lab, f in files.items():
            z = np.load(f, allow_pickle=False)
            out[lab] = {s: {"roll": z[f"px/roll/{s}"], "z1": z[f"z1/{s}"], "cp": z[f"z1/copy/{s}"]} for s in sets}
        return out

    def load_d(f, labs):
        z = np.load(f, allow_pickle=False)
        return {lab: {s: {"roll": z[f"px/roll_shared/{lab}/{s}"], "z1": z[f"z1_std/{lab}/{s}"], "cp": z[f"z1_std/copy/{s}"]} for s in sets} for lab in labs}

    rows = {}
    dm4 = E4M / "dino_mid4.npz"
    reg(dm4)
    rows["B"] = {"labs": B_SEEDS, "data": load_d(dm4, [l for v in B_SEEDS.values() for l in v])}
    for name, pre in (("C", "PTC"), ("M", "M")):
        files = {f"{name}_s{s}_e{k}": E4M / f"{pre}_s{s}_e{k}.npz" for s in (0, 1, 2) for k in KS}
        for f in files.values():
            reg(f)
        rows[name] = {"labs": {s: [f"{name}_s{s}_e{k}" for k in KS] for s in (0, 1, 2)}, "data": load_c(files)}

    # R1 seeds
    eye1 = json.load(open(a.eye)) if reg(a.eye) else {}
    eye2_dir = Path(a.eye2_dir) if a.eye2_dir else ROOT / "results" / "lab" / "shared" / "engineer"
    seeds, r1data = {}, {}
    for sd in (0, 1, 2):
        files = {f"R1_s{sd}_e{k}": RUNS / "eval" / f"R1_s{sd}_e{k}.npz" for k in KS}
        have = [f for f in files.values() if f.exists()]
        for f in have:
            reg(f)
        d = RUNS / f"r1_s{sd}"
        div = (d / "R1_DIVERGED").exists()
        sj = d / "status.json"
        if sj.exists():
            reg(sj)
            div = div or f"R1_s{sd}" in json.load(open(sj)).get("diverged", [])
        mt = [dt.datetime.fromtimestamp(f.stat().st_mtime, dt.timezone.utc) for f in have]
        erow = "R1" if sd == 0 else f"R1s{sd}"
        e1 = eye1.get(erow, {})
        f2 = eye2_dir / f"vframe_eye2_R1_s{sd}.json"
        e2 = json.load(open(f2)) if reg(f2) else {}
        t1, t2 = utc(e1.get("utc")), utc(e2.get("locked_utc"))
        late = any(m > DEADLINE for m in mt) or (t1 is not None and t1 > DEADLINE) or (t2 is not None and t2 > DEADLINE)
        rec = {"files": len(have), "diverged": div, "file_mtime_max": iso(max(mt)) if mt else None, "analyst_eye_utc": iso(t1), "engineer_eye_locked_utc": iso(t2)}
        complete = len(have) == 5 and bool(e1.get("checkpoints")) and bool(e2.get("checkpoints"))
        if div:
            rec["state"] = "발산"
        elif late:
            rec["state"] = "마감 뒤"
        elif not complete:
            rec["state"] = "마감 뒤" if now > DEADLINE else NR
        else:
            rec["state"] = "read"
        if len(have) == 5 and not div:
            r1data[sd] = load_c(files)
        seeds[sd] = (rec, e1.get("checkpoints", {}), e2.get("checkpoints", {}))

    n = {s: len(rows["C"]["data"]["C_s0_e26"][s]["roll"]) for s in sets}
    rr = {s: rs(np.asarray(counts[f"px/{s}"], np.float64)[: n[s]]) for s in sets}
    rp = {s: rs(np.asarray(vread[f"px_pair/{s}"], np.float64)[: n[s]]) for s in sets}
    Penc = {s: float(rp[s].sum() / rr[s].sum()) for s in sets}
    R["P_EncDec"] = Penc

    def cut(x, s):
        return rs(x)[: n[s]]

    def gate_of(dd):
        g1 = all(0.90 <= Penc[s] <= 1.10 for s in IN)
        ee = {s: abs(np.log(cut(dd[s]["roll"], s).sum() / rr[s].sum() / Penc[s])) for s in IN}
        g2 = all(ee[s] <= G2T[s] for s in IN)
        e1v = {s: e1err(dd[s]["z1"], dd[s]["cp"]) for s in IN}
        g3 = all(e1v[s] is not None and e1v[s] <= 0.80 for s in IN)
        return {"G1": g1, "G2": bool(g2), "G3": g3, "e": {s: float(v) for s, v in ee.items()}, "E1err": e1v, "pass": bool(g1 and g2 and g3)}

    seed_rec = {}
    passing = []
    for sd, (rec, c1, c2) in seeds.items():
        if sd in r1data:
            labs = list(r1data[sd])
            g = {l: gate_of(r1data[sd][l]) for l in labs}
            rec["gate"] = g
            if rec["state"] == "read":
                p1 = {l: c1.get(l, {}).get("pass") for l in labs}
                p2 = {l: c2.get(l, {}).get("pass") for l in labs}
                if any(v is None for v in list(p1.values()) + list(p2.values())):
                    rec["state"] = NR
                    rec["note"] = "눈 확인 없음"
                elif any(bool(p1[l]) != bool(p2[l]) for l in labs):
                    rec["state"] = NR
                    rec["note"] = "두 눈 셈이 다름"
                else:
                    k = sum(bool(g[l]["pass"] and p1[l]) for l in labs)
                    rec["n_pass"] = k
                    rec["state"] = "pass" if k >= 4 else "gate"
        if rec["state"] == "pass":
            passing.append(sd)
        seed_rec[sd] = rec
    R["R1_seeds"] = {str(k): v for k, v in seed_rec.items()}
    R["R1_passing_seeds"] = passing

    def u_of(px, s, Wo=None, We=None):
        side = OOR[s]
        ed = EDGE[side]
        so = cut(px, s)
        if Wo is None:
            Ps, Qs, Rs, Re = so.sum() / rr[s].sum(), Penc[s], rr[s].mean(), rr[ed].mean()
        else:
            Ps = (Wo @ so) / (Wo @ rr[s])
            Qs = (Wo @ rp[s]) / (Wo @ rr[s])
            Rs, Re = (Wo @ rr[s]) / len(so), (We @ rr[ed]) / len(rr[ed])
        sg = 1.0 if side == "small" else -1.0
        return sg * np.log(Ps / Qs) / np.abs(np.log(Rs / Re))

    def seedvals(data, labsby, s, Wo=None, We=None):
        return {sd: np.mean([u_of(data[l][s]["roll"], s, Wo, We) for l in labs], 0) for sd, labs in labsby.items()}

    r1labs = {sd: list(r1data[sd]) for sd in passing}
    r1all = {}
    for sd in passing:
        r1all.update(r1data[sd])

    comp = {}
    for s in OOR:
        rng = np.random.default_rng(0)
        no, ne = n[s], len(rr[EDGE[OOR[s]]])
        Wo = rng.multinomial(no, np.full(no, 1 / no), size=DRAWS).astype(np.float64)
        We = rng.multinomial(ne, np.full(ne, 1 / ne), size=DRAWS).astype(np.float64)
        rec = {"size": SZ[s], "P_EncDec": Penc[s]}
        ref_pt = {r: seedvals(rows[r]["data"], rows[r]["labs"], s) for r in ("C", "B")}
        ref_bt = {r: np.mean(list(seedvals(rows[r]["data"], rows[r]["labs"], s, Wo, We).values()), 0) for r in ("C", "B")}
        rec["ref_seed_values"] = {r: {str(k): float(v) for k, v in ref_pt[r].items()} for r in ref_pt}
        if passing:
            r1pt = seedvals(r1all, r1labs, s)
            r1bt = np.mean(list(seedvals(r1all, r1labs, s, Wo, We).values()), 0)
            ur1 = float(np.mean(list(r1pt.values())))
            rec["R1"] = {"u": ur1, "seed_values": {str(k): float(v) for k, v in r1pt.items()}}
        for ref in ("C", "B"):
            key = f"R1 vs {ref}"
            if not passing:
                rec[key] = {"mark": "읽지 않음 (R1 의 gate)" if any(seed_rec[k]["state"] in ("gate", "발산") for k in seed_rec) else NR}
                continue
            uref = float(np.mean(list(ref_pt[ref].values())))
            D = ur1 - uref
            lo, hi = pct(r1bt - ref_bt[ref])
            rs_ = list(ref_pt[ref].values())
            us_ = list(r1pt.values())
            if not (0.90 <= Penc[s] <= 1.10):
                mk = "읽지 않음 (V-read-D)"
            elif len(passing) >= 2:
                if D <= -0.10 and hi < 0 and max(us_) < min(rs_):
                    mk = LESS
                elif D >= 0.10 and lo > 0 and min(us_) > max(rs_):
                    mk = MORE
                elif abs(D) < 0.05 and -0.10 <= lo and hi <= 0.10:
                    mk = SAME
                else:
                    mk = UND
            else:
                if D <= -0.10 and hi < 0 and all(ur1 < v for v in rs_):
                    mk = LESS
                elif D >= 0.10 and lo > 0 and all(ur1 > v for v in rs_):
                    mk = MORE
                elif abs(D) < 0.05 and min(rs_) <= ur1 <= max(rs_):
                    mk = SAME
                else:
                    mk = UND
            rec[key] = {"u_ref": uref, "D": float(D), "lo": lo, "hi": hi, "mark": mk, "rule": "two-or-more-seed (60.2)" if len(passing) >= 2 else "one seed (4.1, result 8.2)"}
        comp[SZ[s]] = rec
    R["rows_60.2"] = comp

    # sentence (60.2, 60.3)
    others = [k for k in (0, 1, 2) if k not in passing]
    why = {"마감 뒤": "마감 뒤", "gate": "gate", "발산": "발산", NR: "읽지 못함"}
    pt = {0: "은", 1: "은", 2: "는"}
    tail = ", ".join(f"seed {k} {pt[k]} {why.get(seed_rec[k]['state'], seed_rec[k]['state'])}" for k in others)
    tag = {3: "세 seed", 2: f"두 seed, {tail}", 1: f"seed 하나, {tail}"}.get(len(passing))
    m42 = comp["4.2"]["R1 vs C"]["mark"]
    pred = {LESS: "4.2 배 천을 C 보다 덜 옮긴다", MORE: "4.2 배 천을 C 보다 더 옮긴다", SAME: "4.2 배 천에서 C 와 다르지 않다",
            UND: "4.2 배 천에서 C 와 가르지 못한다"}.get(m42, f"4.2 배 천에서 C 와의 견줌은 {m42}")
    R["mark_60.2 (4.2, R1 vs C)"] = m42
    R["sentence_60.2"] = (f"R-TF (PT-C 꼴, teacher forcing) 는 {pred} (cloth mid4, {tag})" if tag else
                          f"R-TF (PT-C 꼴, teacher forcing) 는 {pred}")
    R["beside (서술)"] = {"R 의 예측 (27.3)": "R1 이 C 보다 더 옮긴다", "Paper 의 예측": "R1 이 C 보다 덜 옮긴다", "R 의 판정": "거짓 (E4, pm_read_v31; 60절은 바꾸지 않음)"}

    # b (60.4)
    bia = {}

    def b_of(dd):
        out = {}
        for s in IN:
            ro = np.asarray(dd[s]["roll"], np.float64)[: n[s]][:, C]
            pa = np.asarray(vread[f"px_pair/{s}"], np.float64)[: n[s]][:, C]
            out[s] = float(np.mean(np.log(np.nansum(ro, 0) / np.nansum(pa, 0))))
        return out

    for name, labsby, data in [("R1", {sd: list(r1data[sd]) for sd in r1data}, {l: v for sd in r1data for l, v in r1data[sd].items()}),
                               ("C", rows["C"]["labs"], rows["C"]["data"]), ("B", rows["B"]["labs"], rows["B"]["data"]), ("M", rows["M"]["labs"], rows["M"]["data"])]:
        per = {}
        for sd, labs in labsby.items():
            ck = {l: b_of(data[l]) for l in labs}
            g2 = {l: gate_of(data[l])["G2"] for l in labs}
            sv = {s: float(np.mean([ck[l][s] for l in labs])) for s in IN}
            per[str(sd)] = {"b": sv, "exp_b": {s: float(np.exp(v)) for s, v in sv.items()}, "checkpoints": ck, "G2": g2}
        if per:
            mean = {s: float(np.mean([p["b"][s] for p in per.values()])) for s in IN}
            bia[name] = {"seeds": per, "mean_over_seeds": mean, "exp_mean": {s: float(np.exp(v)) for s, v in mean.items()}}
    R["b_60.4"] = bia

    if a.long_runs and a.long_store:
        LR, LS = Path(a.long_runs), Path(a.long_store)
        pf = LS / "prep_ind.npz"
        lb = {}
        if reg(pf):
            enc = np.asarray(np.load(pf, allow_pickle=False)["px_encdec"], np.float64)
            for f in sorted((LR / "eval").glob("*_s*.npz")):
                z = np.load(f, allow_pickle=False)
                if "px/roll/ind" not in z.files:
                    continue
                reg(f)
                ro = np.asarray(z["px/roll/ind"], np.float64)
                e = enc[: ro.shape[0]]
                if ro.shape[1] != 56 or e.shape != ro.shape:
                    PROB.append(f"long {f.name}: shape {ro.shape} vs {e.shape}")
                    continue
                lb[f.stem] = {w: float(np.mean([np.log(np.nansum(ro[:, 3 + k]) / np.nansum(e[:, 3 + k])) for k in range(lo_, hi_ + 1)])) for w, (lo_, hi_) in WIN.items()}
        R["b_long_1.00 (60.4)"] = lb
    R["inputs_sha256"] = ins
    R["record_problems"] = PROB
    OUT.write_text(json.dumps(R, indent=1, ensure_ascii=False))
    print("wrote", OUT)
    if PROB:
        sys.exit(3)


if __name__ == "__main__":
    main()
