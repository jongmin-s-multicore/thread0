"""cloth mid4 follow-up: report of C (PT-C mid4, seeds 0, 1, 2) and M (DINO-WM's predictor trained the PT-C way, seeds 0, 1, 2) against the DINO-WM mid4 base
(design results/lab/design/20261207_cloth_mid4_followup/design.md, 3, 4, 5, 8, 13; Lab 2026-12-07; Coder). numpy, CPU. Values, marks and the sentences of
sections 4 and 5; the verdict text of result.md is the Designer's.

The passed m4_report.py (SHA256SUMS_m4_stage2) is imported unchanged; its quantities, gate, bootstrap and mark are used as they are:
  P, e, E1, R, d, g, u, u_rel; gate 6.1 per run-checkpoint (G1, G2, G3); V-read-D; the base row (DINO-WM mid4 seeds that pass, value = mean of seed values);
  m4_report.weights_pair per out-of-range size (13.1: a new default_rng(0), the out-of-range set first, then the edge set; the same draws for every
  run-checkpoint of every row and seed, so the seeds' intervals stand on the same episode draws).
Rows per seed k: C_s<k> = the mean of runs/cloth_mid4/eval/PTC_s<k>_e26..30.npz (draw by draw), M_s<k> = the mean of M_s<k>_e26..30.npz.
  A row is read when it has its five files, did not diverge (C: runs/cloth_mid4/stage1/status.json for seed 0, stage1_s<k>/status.json; M: mtrain_s<k>/status.json),
  passes the gate with >= 4 of 5, and the base passes.
Per seed and size (rollout u; the same with the one-step u as narrative):
  D_s    = u(base) - u(C)   mark of 6.2 (m4_report.mark): "PT-C 가 덜 당긴다", "PT-C 가 더 당긴다", "다르지 않다", "가르지 못함"
  D_way  = u(base) - u(M)   the same rule with M: "M 이 덜 당긴다", "M 이 더 당긴다", "다르지 않다", "가르지 못함" (5.2)
  D_form = u(M) - u(C)      "꼴이 덜 당긴다" (D >= 0.10, low end > 0), "꼴이 더 당긴다" (D <= -0.10, high end < 0), "다르지 않다" (|D| < 0.05 and the interval in
                            -0.10 .. 0.10), else "가르지 못함"; no seed-range condition (5.2)
  A size whose P_EncDec is outside 0.90-1.10: "읽지 않음 (V-read-D)".
Per seed: H-big (4.2: the three large sizes 2.00, 2.48, 4.2: all "덜 당긴다" -> 참; not all and >= 2 "다르지 않다" or "더 당긴다" -> 거짓; else 가르지 못함 with
  the count), H-mid4 (m4_report.h_mid4), H-share (5.3; read when C and M of the seed are read).
Seed sentences: 4.1 (three seeds), 4.3 (two seeds, one seed; the seeds left out and why), H-big's table of 4.2 on seeds 1 and 2 (seed 0 beside), 5.4's word from
  H-share's sentence ("(세 seed)", "(세 seed 가운데 둘, …)" and "(두 seed)" give the named word; design 15).
Narrative: the opposite marks (5.3), ln(E1_M / E1_B) and ln(E1_C / E1_M) on the five in-range sets per seed, the small side's sentences, the one-step marks.
Checks: V-complete; V-card (every C and M evaluation file on an RTX 3090 Ti; the training cards are listed); the V-seed and V-way-M records; 13.1: C seed 0's D_s
  bands and marks against the passed report runs/cloth_mid4/report/m4_values.json (equal); the inputs unchanged during the run.
usage: python results/cloth_mid4/m4_report_f.py --out runs/cloth_mid4/report_f [--eval runs/cloth_mid4/eval]
Outputs (never overwritten): <out>/m4f_values.json, <out>/m4f_tables.md.
"""
import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m4_report as R  # noqa: E402

ROOT = R.ROOT
SEEDS = (0, 1, 2)
BIG = ("nine/a200", "nine/a248", "pr420/a420")
SMALL = ("nine/a040", "nine/a026", "ln1/a010")
UNDEC, SAME = R.UNDEC, R.SAME
C_WORDS = {R.LESS: R.LESS, R.MORE: R.MORE, SAME: SAME, UNDEC: UNDEC}
W_LESS, W_MORE = "M 이 덜 당긴다", "M 이 더 당긴다"
F_LESS, F_MORE = "꼴이 덜 당긴다", "꼴이 더 당긴다"
NOREAD = R.NOREAD
WORD = {"학습 방식": "PT-C 의 학습 방식 (token 표준화, 자기 출력 7 step, 61,170 step 의 lr 5e-5 cosine, batch 8, fp32, dropout 0)",
        "꼴": "PT-C (q 와 p 의 state 와 그 predictor)", "둘 다": "PT-C 의 꼴과 학습 방식", None: "PT-C 의 recipe 로 학습한 model"}


def josa(k):
    return "는" if int(k) == 2 else "은"


def lab_c(k, j):
    return f"C_s{k}_e{j}"


def lab_m(k, j):
    return f"M_s{k}_e{j}"


def load(eval_dir, vread, counts):
    """m4_report.Data (DINO-WM rows and C seed 0 as PTC_e<j>), C seed 0 renamed, then C seeds 1, 2 and M seeds 0, 1, 2"""
    D = R.Data(eval_dir, vread, counts)
    for j in R.KS:
        if f"PTC_e{j}" in D.rows:
            D.rows[lab_c(0, j)] = D.rows.pop(f"PTC_e{j}")
            D.meta[lab_c(0, j)] = D.meta.pop(f"PTC_e{j}")
    files = {}
    for k in SEEDS:
        for j in R.KS:
            for lab, name in ((lab_c(k, j), f"PTC_s{k}_e{j}.npz"), (lab_m(k, j), f"M_s{k}_e{j}.npz")):
                p = Path(eval_dir) / name
                files[lab] = str(p)
                if lab in D.rows or not p.exists():
                    continue
                z = np.load(p, allow_pickle=False)
                D.meta[lab] = json.loads(str(z["meta"]))
                D.rows[lab] = {s: {"roll": z[f"px/roll/{s}"], "one": z[f"px/one/{s}"], "z1": z[f"z1/{s}"], "copy": z[f"z1/copy/{s}"]} for s in D.real}
    D.files = files
    return D


def diverged(path, name):
    return Path(path).exists() and name in json.load(open(path)).get("diverged", [])


def form_mark(b):
    v, lo, hi = b["value"], b["lo"], b["hi"]
    if None in (v, lo, hi):
        return UNDEC
    if v >= 0.10 and lo > 0:
        return F_LESS
    if v <= -0.10 and hi < 0:
        return F_MORE
    if abs(v) < 0.05 and lo >= -0.10 and hi <= 0.10:
        return SAME
    return UNDEC


def way_word(m):
    return {R.LESS: W_LESS, R.MORE: W_MORE}.get(m, m)


def h_big(marks):
    ms = [marks[s] for s in BIG]
    less = sum(m == R.LESS for m in ms)
    if less == 3:
        return "참"
    if sum(m in (SAME, R.MORE) for m in ms) >= 2:
        return "거짓"
    return f"가르지 못함 (덜 당긴다 {less} 크기)"


def h_share(way, form):
    wl = sum(way[s] == W_LESS for s in BIG)
    ws = sum(way[s] == SAME for s in BIG)
    fl_ = sum(form[s] == F_LESS for s in BIG)
    fs = sum(form[s] == SAME for s in BIG)
    if wl == 3 and fs >= 2 and fl_ == 0:
        return "학습 방식"
    if fl_ == 3 and ws >= 2 and wl == 0:
        return "꼴"
    if wl >= 2 and fl_ >= 2:
        return "둘 다"
    return UNDEC


def seeds_sentence(res, undec=UNDEC):
    """4.1 / 4.3: res {seed: ("read", X or undec) | ("unread", why)} -> the sentence"""
    read = {k: v for k, (t, v) in sorted(res.items()) if t == "read"}
    left = {k: v for k, (t, v) in sorted(res.items()) if t != "read"}
    tail = "" if not left else "; 뺀 seed: " + ", ".join(f"seed {k} ({w})" for k, w in left.items())
    dec = {k: v for k, v in read.items() if v != undec}
    if not read:
        return "읽지 않음" + (" (" + ", ".join(f"seed {k} {w}" for k, w in left.items()) + ")" if left else "")
    if len(set(dec.values())) > 1:
        body = ", ".join(f"seed {k} {josa(k)} {v}" for k, v in read.items())
        return (f"{undec} (seed 사이에 다름. {body})" if len(read) == 3 else f"{undec} (seed 사이에 다름)") + tail
    x = next(iter(dec.values())) if dec else None
    und = [k for k in read if read[k] == undec]
    if len(read) == 3:
        if len(dec) == 3:
            return f"{x} (세 seed)" + tail
        if len(dec) == 2:
            return f"{x} (세 seed 가운데 둘, seed {und[0]} {josa(und[0])} {undec})" + tail
        if len(dec) == 1:
            return f"{x} (seed 하나, 예비, 다른 두 seed 는 {undec})" + tail
        return f"{undec} (세 seed)" + tail
    if len(read) == 2:
        if len(dec) == 2:
            return f"{x} (두 seed)" + tail
        if len(dec) == 1:
            return f"{x} (seed 하나, 예비, seed {und[0]} {josa(und[0])} {undec})" + tail
        return f"{undec} (두 seed)" + tail
    k = next(iter(read))
    return f"{read[k]} (seed 하나, 예비)" + tail


def h_big_two(res1, res2, h0):
    """4.2's table on seeds 1 and 2: res = ("read", 참 / 거짓 / 가르지 못함 ...) or ("unread", why)"""
    def val(r):
        return r[1] if r[0] == "read" else None
    a, b = val(res1), val(res2)
    dec = lambda v: v in ("참", "거짓")   # noqa: E731
    s0 = "seed 0 도 같은 쪽" if h0 == "참" else f"seed 0 은 {h0}"
    if a is None and b is None:
        return f"읽지 않음 (seed 1 은 {res1[1]}, seed 2 는 {res2[1]})"
    if a is None or b is None:
        k, v, other = (2, b, res1[1]) if a is None else (1, a, res2[1])
        o = 1 if k == 2 else 2
        word = v if dec(v) else UNDEC
        return f"{word} (seed 하나, 예비, seed {o} {josa(o)} {other})"
    if dec(a) and dec(b):
        if a == b == "참":
            return f"참 (두 seed. {s0})"
        if a == b == "거짓":
            return "거짓 (두 seed)"
        return f"{UNDEC} (seed 사이에 다름)"
    if dec(a) or dec(b):
        k, v = (1, a) if dec(a) else (2, b)
        o = 2 if k == 1 else 1
        return f"{v} (seed 하나, 예비, seed {o} {josa(o)} {UNDEC})"
    return f"{UNDEC} (두 seed)"


def paper_word(sentence):
    """5.4 with 15 (59c349d2): "X (세 seed)", "X (세 seed 가운데 둘, seed k 는 가르지 못함)" and "X (두 seed)" give X's word (the sentence keeps its bracket);
    "seed 하나", "seed 사이에 다름", "가르지 못함" give the recipe word"""
    for x in ("학습 방식", "꼴", "둘 다"):
        if any(sentence.startswith(f"{x} ({t}") for t in ("세 seed)", "세 seed 가운데 둘,", "두 seed)")):
            return WORD[x], x
    return WORD[None], None


def build(D, args):
    labs_all = list(D.rows)
    gate = {lab: R.in_range(D, lab) for lab in labs_all}
    dl = D.dlabs
    dseeds = sorted({int(l.split("_s")[1][0]) for l in dl})
    seed_labs = {s: [l for l in dl if l.startswith(f"mid4_s{s}_")] for s in dseeds}
    used = [s for s in dseeds if all(gate[l]["passes"] for l in seed_labs[s])]
    base_pass = len(used) >= 2
    base_seeds = used if base_pass else dseeds
    rows = {}
    for k in SEEDS:
        for row, labf, st in (("C", lab_c, Path(args.status_c0) if k == 0 else Path(args.runs) / f"stage1_s{k}" / "status.json"),
                              ("M", lab_m, Path(args.runs) / f"mtrain_s{k}" / "status.json")):
            name = f"PTC_s{k}" if row == "C" else f"M_s{k}"
            labs = [labf(k, j) for j in R.KS if labf(k, j) in D.rows]
            div = diverged(st, name)
            npass = sum(gate[l]["passes"] for l in labs)
            why = None
            if div:
                why = "학습 발산"
            elif len(labs) < len(R.KS):
                why = "끝나지 못함"
            elif npass < 4:
                why = f"{'PT-C' if row == 'C' else 'M'} 이 범위 안 gate 를 넘지 못함"
            elif not base_pass:
                why = "기준 행이 범위 안 gate 를 넘지 못함"
            rows[(row, k)] = {"labs": labs, "diverged": div, "status_file": str(st), "gate_passes": npass, "unread": why}
    out_sizes = {}
    marks = {k: {"C": {}, "way": {}, "form": {}, "C_one": {}, "way_one": {}, "form_one": {}} for k in SEEDS}
    for s, (side, name) in R.OOR.items():
        present = [l for (row, k), r in rows.items() for l in r["labs"]]
        dr = R.oor_draws(D, s, present + dl)
        vread_ok = 0.90 <= float(dr[dl[0]]["PE"][0]) <= 1.10
        rec = {"size": name, "side": side, "edge": R.EDGE[side], "d": R.band(dr["d"]), "P_EncDec": R.fl(dr[dl[0]]["PE"][0]), "V-read-D": vread_ok, "seeds": {}}
        base, seed_vals = {}, {}
        for q in ("u_roll", "u_one", "u_rel", "g_roll", "g_one", "E1"):
            sv = {sd: np.mean([dr[l][q] for l in seed_labs[sd]], 0) for sd in dseeds}
            base[q] = np.mean([sv[sd] for sd in base_seeds], 0)
            seed_vals[q] = [R.fl(sv[sd][0]) for sd in base_seeds]
            rec[f"base_{q}"] = {"DINO-WM mid4": R.band(base[q]), "DINO-WM seeds": {sd: R.band(sv[sd]) for sd in dseeds}}
        rec["seed_values_used"] = {q: seed_vals[q] for q in ("u_roll", "u_one")}
        for k in SEEDS:
            rk = {}
            vals = {}
            for row in ("C", "M"):
                labs = rows[(row, k)]["labs"]
                if not labs:
                    continue
                for q in ("u_roll", "u_one", "u_rel", "g_roll", "g_one", "E1"):
                    vals[(row, q)] = np.mean([dr[l][q] for l in labs], 0)
                    rk[f"{row}_{q}"] = R.band(vals[(row, q)])
                rk[f"{row}_run_checkpoints_u_roll"] = {l: R.fl(dr[l]["u_roll"][0]) for l in labs}
                rk[f"{row}_class"] = R.cls(list(rk[f"{row}_run_checkpoints_u_roll"].values()))
            for q, sfx in (("u_roll", ""), ("u_one", "_one")):
                if ("C", q) in vals:
                    rk[f"D_s{sfx}"] = R.band(base[q] - vals[("C", q)])
                if ("M", q) in vals:
                    rk[f"D_way{sfx}"] = R.band(base[q] - vals[("M", q)])
                if ("C", q) in vals and ("M", q) in vals:
                    rk[f"D_form{sfx}"] = R.band(vals[("M", q)] - vals[("C", q)])
                cu, mu = rows[("C", k)]["unread"], rows[("M", k)]["unread"]
                mc = None if cu else (NOREAD if not vread_ok else R.mark(rk[f"D_s{sfx}"], rk[f"C_{q}"]["value"], seed_vals[q]))
                mw = None if mu else (NOREAD if not vread_ok else way_word(R.mark(rk[f"D_way{sfx}"], rk[f"M_{q}"]["value"], seed_vals[q])))
                mf = None if (cu or mu) else (NOREAD if not vread_ok else form_mark(rk[f"D_form{sfx}"]))
                marks[k]["C" + sfx][s], marks[k]["way" + sfx][s], marks[k]["form" + sfx][s] = mc, mw, mf
            rec["seeds"][k] = rk
        out_sizes[s] = rec
    per_seed, hb, hm, hs = {}, {}, {}, {}
    for k in SEEDS:
        cu, mu = rows[("C", k)]["unread"], rows[("M", k)]["unread"]
        hb[k] = ("unread", cu) if cu else ("read", h_big(marks[k]["C"]))
        hm[k] = ("unread", cu) if cu else ("read", R.h_mid4(marks[k]["C"], None))
        if cu or mu:
            hs[k] = ("unread", f"{'C' if cu else 'M'} 의 {cu or mu}")
        else:
            hs[k] = ("read", h_share(marks[k]["way"], marks[k]["form"]))
        opp = {s: {"D_way": marks[k]["way"][s], "D_form": marks[k]["form"][s]} for s in R.OOR
               if marks[k]["way"][s] == W_MORE or marks[k]["form"][s] == F_MORE}
        per_seed[k] = {"C": rows[("C", k)], "M": rows[("M", k)], "marks": marks[k], "H-big": hb[k], "H-mid4": hm[k], "H-share": hs[k], "opposite": opp}
    size_sent = {}
    for s in R.OOR:
        res = {k: (("unread", rows[("C", k)]["unread"]) if rows[("C", k)]["unread"] else ("read", marks[k]["C"][s])) for k in SEEDS}
        size_sent[s] = seeds_sentence(res)
    hmid4_vals = {k: (t, v if t == "unread" else ("참" if v == "참" else ("거짓" if v == "거짓" else UNDEC))) for k, (t, v) in hm.items()}
    hshare_sent = seeds_sentence(hs)
    word, word_key = paper_word(hshare_sent)
    hb0 = hb[0][1]
    hbig1 = (hb[1][0], hb[1][1] if hb[1][0] == "unread" else (hb[1][1] if hb[1][1] in ("참", "거짓") else UNDEC))
    hbig2 = (hb[2][0], hb[2][1] if hb[2][0] == "unread" else (hb[2][1] if hb[2][1] in ("참", "거짓") else UNDEC))
    in_rng = {}
    for k in SEEDS:
        def e1(labs, s):
            return float(np.mean([gate[l]["sets"][s]["E1"] for l in labs])) if labs else None
        bl = {s: float(np.mean([np.mean([gate[l]["sets"][s]["E1"] for l in seed_labs[sd]]) for sd in base_seeds])) for s in R.IN}
        cl, ml = rows[("C", k)]["labs"], rows[("M", k)]["labs"]
        in_rng[k] = {s: {"ln_E1_M_over_B": R.fl(np.log(e1(ml, s) / bl[s])) if ml else None,
                         "ln_E1_C_over_M": R.fl(np.log(e1(cl, s) / e1(ml, s))) if (ml and cl) else None} for s in R.IN}
    return {"gate": gate, "seeds_used": used, "base_pass": base_pass, "base_seeds": base_seeds, "rows": {f"{r}_s{k}": v for (r, k), v in rows.items()},
            "sizes": out_sizes, "per_seed": per_seed,
            "sentences": {"sizes_C": size_sent, "H-big": h_big_two(hbig1, hbig2, hb0), "H-big_seed0": hb0,
                          "H-mid4": seeds_sentence(hmid4_vals), "H-share": hshare_sent, "paper_word": word, "paper_word_key": word_key},
            "in_range_narrative": in_rng}


def check_seed0(V, old):
    """13.1: C seed 0's D_s (rollout and one step) and marks equal the passed report's"""
    if not Path(old).exists():
        return {"compared": False}
    O = json.load(open(old))
    diff = []
    for s in R.OOR:
        new = V["sizes"][s]["seeds"][0]
        for q, nk in (("u_roll", "D_s"), ("u_one", "D_s_one")):
            if O["sizes"][s][q].get("D") != new.get(nk):
                diff.append(f"{s} {nk}")
        if O["marks"].get(s) != V["per_seed"][0]["marks"]["C"].get(s):
            diff.append(f"{s} mark")
    return {"compared": True, "differ": diff, "passed": not diff}


def complete(D, V):
    bad = []
    for (key, r) in V["rows"].items():
        if r["diverged"]:
            continue
        for j in R.KS:
            lab = f"{key[0]}_s{key.split('_s')[1]}_e{j}"
            if lab not in D.rows:
                bad.append(f"{lab}: missing")
                continue
            for s in D.real:
                n = len(D.names[s])
                for q in ("roll", "one", "z1", "copy"):
                    x = np.asarray(D.rows[lab][s][q], np.float64)
                    if x.shape != (n, 13) or not np.isfinite(x[:, R.STEPS]).all():
                        bad.append(f"{lab} {s} {q}")
    return {"passed": not bad, "not_complete": bad}


def tables(V):
    f = lambda b: "–" if b is None or b.get("value") is None else f"{b['value']:.3f} [{b['lo']:.3f}, {b['hi']:.3f}]"   # noqa: E731
    S = V["sentences"]
    L = ["# cloth mid4 follow-up: C and M against DINO-WM mid4", "", f"H-big (seeds 1, 2): **{S['H-big']}** (seed 0: {S['H-big_seed0']})",
         f"H-mid4: **{S['H-mid4']}**", f"H-share: **{S['H-share']}** -> {S['paper_word']}", "", "## Sizes, C (4.1)", ""]
    for s, t in S["sizes_C"].items():
        L.append(f"- {R.OOR[s][1]} x: {t}")
    for k in SEEDS:
        ps = V["per_seed"][k]
        L += ["", f"## Seed {k}", "", f"C: {ps['C']['unread'] or 'read'}; M: {ps['M']['unread'] or 'read'}; H-big {ps['H-big']}; H-share {ps['H-share']}", "",
              "| size | D_s | mark | D_way | mark | D_form | mark |", "|---|---|---|---|---|---|---|"]
        for s, r in V["sizes"].items():
            rk = r["seeds"][k]
            m = ps["marks"]
            L.append(f"| {r['size']} | {f(rk.get('D_s'))} | {m['C'][s] or '–'} | {f(rk.get('D_way'))} | {m['way'][s] or '–'} | {f(rk.get('D_form'))} | "
                     f"{m['form'][s] or '–'} |")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    ap.add_argument("--out", required=True)
    ap.add_argument("--eval", default=str(ROOT / "runs" / "cloth_mid4" / "eval"))
    ap.add_argument("--runs", default=str(ROOT / "runs" / "cloth_mid4"))
    ap.add_argument("--train", default=str(ROOT / "train_runs" / "cloth_mid4"))
    ap.add_argument("--vread", default=str(ROOT / "runs" / "lc6_patch" / "stage0" / "vread.npz"))
    ap.add_argument("--counts", default=str(ROOT / "runs" / "lehami_cloth" / "prep" / "counts.npz"))
    ap.add_argument("--status_c0", default=str(ROOT / "runs" / "cloth_mid4" / "stage1" / "status.json"))
    ap.add_argument("--old_report", default=str(ROOT / "runs" / "cloth_mid4" / "report" / "m4_values.json"))
    a = ap.parse_args(argv)
    out = Path(a.out)
    for f in ("m4f_values.json", "m4f_tables.md"):
        if (out / f).exists():
            raise SystemExit(f"{out / f} exists: never overwritten")
    t0 = time.time()
    ins = sorted(glob.glob(str(Path(a.eval) / "*.npz"))) + sorted(glob.glob(str(Path(a.eval) / "*.json"))) + [a.vread, a.counts]
    before = {p: R.sha256(p) for p in ins if os.path.exists(p)}
    D = load(a.eval, np.load(a.vread, allow_pickle=False), np.load(a.counts, allow_pickle=False))
    V = build(D, a)
    V["V-complete"] = complete(D, V)
    ev_cards = {lab: m["device"].get("gpu") for lab, m in D.meta.items() if lab.startswith(("C_", "M_"))}
    tr_cards = {}
    for k in SEEDS:
        for name in (f"PTC_s{k}", f"M_s{k}"):
            p = Path(a.train) / name / "config.json"
            tr_cards[name] = json.load(open(p))["device"].get("gpu") if p.exists() else None
    V["V-card"] = {"evaluation": ev_cards, "training": tr_cards, "base_evaluation": D.dmeta["device"].get("gpu"),
                   "passed": all("3090 Ti" in (g or "") for g in list(ev_cards.values()) + [D.dmeta["device"].get("gpu")])}
    recs = {}
    for k in SEEDS:
        for name, p in ((f"V-seed C_s{k}", Path(a.runs) / f"stage1_s{k}" / "v_seed.json"), (f"V-way-M M_s{k}", Path(a.runs) / f"mtrain_s{k}" / "v_way.json")):
            recs[name] = json.load(open(p)).get("passed") if p.exists() else None
    V["V-seed_V-way_records"] = recs
    V["seed0_vs_passed_report"] = check_seed0(V, a.old_report)
    V["design"] = "results/lab/design/20261207_cloth_mid4_followup/design.md (3e8e6502 + 13, 14, 15)"
    V["inputs_sha256"] = before
    V["inputs_unchanged"] = all(R.sha256(p) == h for p, h in before.items())
    V["code_sha256"] = {"m4_report_f.py": R.sha256(__file__), "m4_report.py": R.sha256(R.__file__)}
    V["seconds"] = round(time.time() - t0, 1)
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "m4f_values.json.tmp"
    tmp.write_text(json.dumps(V, indent=1, ensure_ascii=False, default=str))
    os.replace(tmp, out / "m4f_values.json")
    (out / "m4f_tables.md").write_text(tables(V))
    print(f"wrote {out / 'm4f_values.json'} and m4f_tables.md", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
