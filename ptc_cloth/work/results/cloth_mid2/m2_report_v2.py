"""cloth mid2 report, version 2 (design results/lab/design/20261207_cloth_mid4_followup/design.md 17.4, 17.5, 18 (9ff023a9); Engineer 29, Lab 2026-12-07; Coder).
numpy, CPU. Narrative only. m2_report.py (version 1, with Engineer, not changed) is imported for part A (inside mid2, 17.4), the draws and g; part B follows 18:
  gates of every condition's rows (18.1, 18.4), each with the tool of its own design:
    nine  LC6-patch's gate (lc6p_report.dec_parts / lc6p_stage0.rows with lc_analyze.in_range_gate, passed files): the run-checkpoints that pass are used
          (18.1); the row "passes" when all its run-checkpoints pass (LC6-patch's rule: DINO-WM ten, PT-C seed 0 five)
    four  the mid4 gate (m4_report.in_range with mid4's tables): the base B = the DINO-WM mid4 seeds whose run-checkpoints all pass (Part 1's rule, >= 2 seeds),
          checked against seeds 1-3 (18.1); C seed 0 passes with >= 4 of 5 (and is the mean of its five)
    two   part A's C-mid2 (>= 4 of 5) and B-mid2 (both)
  a condition whose row fails: its Δg values get "(<row> 이 gate 를 넘지 못함)" and the rollout sentence is "적는 말 없음 (<조건> 조건의 행이 gate 를 넘지 못함)" (18.4)
  sentences on the rollout Δg only; the one step gets values and bands (18.5); the sign is the point value's, 0 is in neither side and written "0" (18.6)
  V-same-set (18.2): for every condition file, how its rows are known to be counts.npz's episodes in order: the stored names (dino_mid4 / dino_mid2), or
    lc6p_eval's meta ("names_equal" per set: counts.npz = token index = eval_sets.h5, max_eps 0, rows = episodes), or lc6p_dino_eval's rule (it walks
    counts.npz's names in order; its json has max_eps 0; rows = episodes: no names are stored, so this is the code's rule, written as such); px/real and
    P_EncDec of every condition are counts.npz's and vread.npz's (one file each), so they are equal and P_EncDec cancels in Δg.
  The bootstrap is 18.3's (m2_report.weights_oor: a new default_rng(0) per condition, size and quantity, the out-of-range set only).
usage: python results/cloth_mid2/m2_report_v2.py --out runs/cloth_mid2/report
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
sys.path.insert(0, str(HERE))
import m2_report as V1  # noqa: E402

R, ROOT, KS = V1.R, V1.ROOT, V1.KS
MID4_TABLES = (list(R.IN), dict(R.G2_TOL), dict(R.OOR), dict(R.EDGE))           # before V1.mid2_tables() changes them
COND_KO = {"nine": "아홉", "four": "넷", "two": "둘"}
NO_WORDS = "적는 말 없음 ({} 조건의 행이 gate 를 넘지 못함)"


def use_mid4_tables():
    R.IN, R.G2_TOL, R.OOR, R.EDGE = list(MID4_TABLES[0]), dict(MID4_TABLES[1]), dict(MID4_TABLES[2]), dict(MID4_TABLES[3])


def gates_nine(a, vread, counts):
    sys.path.insert(0, str(ROOT / "results" / "lc6_patch"))
    import lc6p_report as LR
    arr = dict(np.load(a.dino_c4, allow_pickle=False))
    dmeta = json.load(open(Path(a.dino_c4).with_suffix(".json")))
    per, _, _, _ = LR.S0.rows(arr, vread, dmeta, counts, "shared")
    dino = {}
    for (sd, k), (parts, lab) in per.items():
        g = LR.LA.in_range_gate(parts, lab)
        dino[f"all9lr_s{sd}_e{k}"] = {k2: g[k2] for k2 in ("G1", "G2", "G3", "passed")} | {"tool_label": lab}
    ptc = {}
    for k in KS:
        E = dict(np.load(Path(a.lc6p_eval) / f"PTC_s0_e{k}.npz", allow_pickle=False))
        lab = LR.LA.label_of("PTC", 0, k)
        g = LR.LA.in_range_gate(LR.dec_parts(E, vread, counts, lab), lab)
        ptc[f"PTC_s0_e{k}"] = {k2: g[k2] for k2 in ("G1", "G2", "G3", "passed")}
    return {"DINO-WM all9-lr": dino, "PT-C (아홉)": ptc, "tool": "lc6p_report.dec_parts / lc6p_stage0.rows + lc_analyze.in_range_gate (LC6-patch, passed)",
            "DINO-WM all9-lr_passes": all(v["passed"] for v in dino.values()) and len(dino) == 10, "PT-C (아홉)_passes": all(v["passed"] for v in ptc.values())}


def gates_four(a, vread, counts):
    use_mid4_tables()
    D = R.Data(a.eval4, vread, counts)
    labs = [l for l in D.dlabs]
    g = {l: R.in_range(D, l) for l in labs + [f"PTC_e{k}" for k in KS if f"PTC_e{k}" in D.rows]}
    seeds = sorted({int(l.split("_s")[1][0]) for l in labs})
    seed_labs = {s: [l for l in labs if l.startswith(f"mid4_s{s}_")] for s in seeds}
    used = [s for s in seeds if all(g[l]["passes"] for l in seed_labs[s])]
    c_n = sum(g[f"PTC_e{k}"]["passes"] for k in KS if f"PTC_e{k}" in g)
    return {"base": {l: {k2: g[l][k2] for k2 in ("G1", "G2", "G3", "passes")} for l in labs}, "C seed 0": {l: {k2: g[l][k2] for k2 in ("G1", "G2", "G3", "passes")}
                                                                                                         for l in g if l.startswith("PTC_e")},
            "seeds_used": used, "seed_labs": {s: seed_labs[s] for s in used}, "base_passes": len(used) >= 2, "seeds_used_equal_1_2_3": used == [1, 2, 3],
            "C seed 0_passes": c_n >= 4, "C seed 0_passing": c_n, "tool": "m4_report.in_range with mid4's tables (Part 1's gate)"}


def v_same_set(a, counts, sets):
    rec, ok = {}, True
    n = {s: len(counts[f"names/{s}"]) for s in sets}
    for f in [Path(a.eval4) / "dino_mid4.npz", Path(a.eval) / "dino_mid2.npz"]:
        if not f.exists():
            rec[str(f)] = {"method": "missing", "passed": False}
            ok = False
            continue
        z = np.load(f, allow_pickle=False)
        same = all([str(x) for x in z[f"names/{s}"]] == [str(x) for x in counts[f"names/{s}"]] for s in sets)
        rec[str(f)] = {"method": "stored names/<set> equal counts.npz's", "passed": bool(same)}
        ok &= same
    for f in [Path(a.lc6p_eval) / f"PTC_s0_e{k}.npz" for k in KS] + [Path(a.eval4) / f"PTC_s0_e{k}.npz" for k in KS] + [Path(a.eval) / f"PTC_s0_e{k}.npz" for k in KS]:
        if not f.exists():
            rec[str(f)] = {"method": "missing", "passed": False}
            ok = False
            continue
        z = np.load(f, allow_pickle=False)
        m = json.loads(str(z["meta"]))
        same = m.get("max_eps", 0) == 0 and all(m.get("names_equal", {}).get(s) is True and np.asarray(z[f"px/roll/{s}"]).shape[0] == n[s] for s in sets)
        rec[str(f)] = {"method": "lc6p_eval meta: names_equal (counts.npz = token index = eval_sets.h5) per set, max_eps 0, rows = episodes; lc6p_eval walks "
                                 "counts.npz's names in order", "passed": bool(same)}
        ok &= same
    dj = json.load(open(Path(a.dino_c4).with_suffix(".json")))
    z = np.load(a.dino_c4, allow_pickle=False)
    same = dj.get("max_eps", 0) == 0 and all(np.asarray(z[f"px/roll_shared/all9lr_s1_e26/{s}"]).shape[0] == n[s] for s in sets)
    rec[str(a.dino_c4)] = {"method": "the code's rule only: lc6p_dino_eval walks counts.npz's names in order (no names stored); json max_eps 0; rows = episodes",
                           "passed": bool(same), "rule_only": True}
    ok &= same
    return {"files": rec, "passed": bool(ok), "px_real_and_P_EncDec": "one counts.npz and one vread.npz for every condition: equal, P_EncDec cancels in Δg",
            "counts_sha256": R.sha256(a.counts), "vread_sha256": R.sha256(a.vread)}


def groups(a, gates9, gates4, sets):
    """the run-checkpoint groups of every condition and row (seed groups for DINO-WM), after the gates"""
    dz = np.load(a.dino_c4, allow_pickle=False)
    G = {}
    d9 = [[f"all9lr_s{sd}_e{k}" for k in KS if gates9["DINO-WM all9-lr"][f"all9lr_s{sd}_e{k}"]["passed"]] for sd in (1, 2)]
    d9 = [g for g in d9 if g]
    p9 = [f"PTC_s0_e{k}" for k in KS if gates9["PT-C (아홉)"][f"PTC_s0_e{k}"]["passed"]]
    lc = {k: np.load(Path(a.lc6p_eval) / f"PTC_s0_e{k}.npz", allow_pickle=False) for k in KS}
    G["nine"] = {"dino": {q: {s: [[dz[f"px/{q}_shared/{l}/{s}"] for l in grp] for grp in d9] for s in sets} for q in ("roll", "one")},
                 "ptc": {q: {s: [[lc[int(l[-2:])][f"px/{q}/{s}"] for l in p9]] for s in sets} for q in ("roll", "one")},
                 "labels": {"DINO-WM": d9, "PT-C": p9}}
    d4 = np.load(Path(a.eval4) / "dino_mid4.npz", allow_pickle=False)
    c4 = {k: np.load(Path(a.eval4) / f"PTC_s0_e{k}.npz", allow_pickle=False) for k in KS}
    b4 = [gates4["seed_labs"][s] for s in gates4["seeds_used"]]
    G["four"] = {"dino": {q: {s: [[d4[f"px/{q}_shared/{l}/{s}"] for l in grp] for grp in b4] for s in sets} for q in ("roll", "one")},
                 "ptc": {q: {s: [[c4[k][f"px/{q}/{s}"] for k in KS]] for s in sets} for q in ("roll", "one")}, "labels": {"DINO-WM": b4, "PT-C": "C seed 0 e26-30"}}
    side = {}
    for k in (1, 2):
        ps = [Path(a.eval4) / f"PTC_s{k}_e{j}.npz" for j in KS]
        if all(p.exists() for p in ps):
            zs = [np.load(p, allow_pickle=False) for p in ps]
            side[k] = {q: {s: [[z[f"px/{q}/{s}"] for z in zs]] for s in sets} for q in ("roll", "one")}
    d2p, c2 = Path(a.eval) / "dino_mid2.npz", [Path(a.eval) / f"PTC_s0_e{k}.npz" for k in KS]
    if d2p.exists() and all(p.exists() for p in c2):
        d2 = np.load(d2p, allow_pickle=False)
        zs = [np.load(p, allow_pickle=False) for p in c2]
        G["two"] = {"dino": {q: {s: [[d2[f"px/{q}_shared/{l}/{s}"] for l in V1.B2_LABS]] for s in sets} for q in ("roll", "one")},
                    "ptc": {q: {s: [[z[f"px/{q}/{s}"] for z in zs]] for s in sets} for q in ("roll", "one")}, "labels": {"DINO-WM": [list(V1.B2_LABS)], "PT-C": "C-mid2 e26-30"}}
    return G, side


def sign_word(v):
    return "0" if v == 0 else ("+" if v > 0 else "-")


def sentence_v2(rows):
    """17.5 with 18.6: the sign of the point values, 0 in neither side"""
    if any(r is None or r["dg"]["value"] is None for r in rows):
        return "읽지 않음 (조건의 값이 없음)"
    v = [r["dg"]["value"] for r in rows]
    lo, hi = [r["dg"]["lo"] for r in rows], [r["dg"]["hi"] for r in rows]
    parts = []
    if len({sign_word(x) for x in v if x != 0}) > 1:
        parts.append(V1.S_SIGN)
    if v[0] < v[1] < v[2]:
        parts.append(V1.S_UP if lo[2] > hi[0] else V1.S_OVER)
    elif v[0] > v[1] > v[2]:
        parts.append(V1.S_DOWN if hi[2] < lo[0] else V1.S_OVER)
    else:
        parts.append(V1.S_ORDER)
    return ". ".join(parts)


def part_b_v2(real, recon, G, side, vread_ok, fails):
    out = {}
    for s, conds in V1.COND_SIZES.items():
        sd_ = V1.SIDE[s]
        rec = {"size": V1.OOR2[s][1], "side": sd_, "V-read-D": vread_ok[s], "conditions": list(conds)}
        if not vread_ok[s]:
            rec["left_out"] = R.NOREAD
            out[s] = rec
            continue
        for q, qn in (("roll", "rollout"), ("one", "one step")):
            rq = {}
            for c in conds:
                if c not in G or not G[c]["dino"][q][s] or not G[c]["ptc"][q][s][0]:
                    rq[c] = None
                    continue
                W = V1.weights_oor(len(real[s]))
                gd = V1.row_g(W, G[c]["dino"][q][s], real[s], recon[s], sd_)
                gc = V1.row_g(W, G[c]["ptc"][q][s], real[s], recon[s], sd_)
                rq[c] = {"g_DINO-WM": R.band(gd), "g_PT-C": R.band(gc), "dg": R.band(gd - gc), "dg_sign": sign_word(R.band(gd - gc)["value"] or 0)}
                if fails[c]:
                    rq[c]["gate_note"] = "(" + ", ".join(f"{x} 이 gate 를 넘지 못함" for x in fails[c]) + ")"
            if "four" in conds and "four" in G:
                for k, sc in side.items():
                    W = V1.weights_oor(len(real[s]))
                    gd = V1.row_g(W, G["four"]["dino"][q][s], real[s], recon[s], sd_)
                    gc = V1.row_g(W, sc[q][s], real[s], recon[s], sd_)
                    rq[f"four (C seed {k}, beside)"] = {"g_PT-C": R.band(gc), "dg": R.band(gd - gc)}
            rec[qn] = rq
        if len(conds) == 3:
            bad = [COND_KO[c] for c in conds if fails[c]]
            rec["sentence (rollout)"] = NO_WORDS.format(", ".join(bad)) if bad else sentence_v2([rec["rollout"].get(c) for c in conds])
        out[s] = rec
    return out


def tables(V):
    f = lambda b: "–" if b is None or b.get("value") is None else f"{b['value']:.3f} [{b['lo']:.3f}, {b['hi']:.3f}]"   # noqa: E731
    A = V["part_A"]
    L = ["# cloth mid2 (Part 3, narrative), report version 2", "", f"C-mid2 gate: {A['C-mid2_pass']} ({A['C-mid2_passes']} of 5); B-mid2 gate: {A['B-mid2_pass']}",
         f"{A['marks_withheld'] or ''}", "", "## Gates of the conditions (18.1, 18.4)", ""]
    for c, fl_ in V["gate_fails"].items():
        L.append(f"- {COND_KO[c]}: {'모두 넘음' if not fl_ else ', '.join(fl_) + ' 이 gate 를 넘지 못함'}")
    L += ["", "## Inside mid2 (17.4)", "", "| size | d | C-mid2 u | B-mid2 u | D2 | mark | one-step mark |", "|---|---|---|---|---|---|---|"]
    for s, r in A["sizes"].items():
        L.append(f"| {r['size']} | {f(r['d'])} | {f(r['u_roll']['C-mid2'])} | {f(r['u_roll']['B-mid2'])} | {f(r['u_roll']['D2'])} | {r['mark_roll'] or '–'} | "
                 f"{r['mark_one'] or '–'} |")
    L += ["", "## Across 9 -> 4 -> 2 (17.5, Δg = g(DINO-WM) - g(PT-C))", "", "| size | quantity | nine | four | two | sentence (rollout only) |", "|---|---|---|---|---|---|"]
    for s, r in V["part_B"].items():
        if "left_out" in r:
            L.append(f"| {r['size']} | – | – | – | – | {r['left_out']} |")
            continue
        for qn in ("rollout", "one step"):
            rq = r[qn]
            cell = lambda c: (f(rq[c]["dg"]) + (" " + rq[c]["gate_note"] if rq[c].get("gate_note") else "")) if rq.get(c) else "–"   # noqa: E731
            sent = r.get("sentence (rollout)", "–") if qn == "rollout" else "–"
            L.append(f"| {r['size']} | {qn} | {cell('nine')} | {cell('four')} | {cell('two')} | {sent} |")
    L += ["", f"V-same-set: {V['V-same-set']['passed']}", "", "## Clues", ""] + [f"- {c}" for c in V["clues"]]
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
    vread, counts = np.load(a.vread, allow_pickle=False), np.load(a.counts, allow_pickle=False)
    g9 = gates_nine(a, vread, counts)
    g4 = gates_four(a, vread, counts)                                       # mid4's tables
    V1.mid2_tables()                                                        # then mid2's for part A
    sets = list(V1.IN2) + list(V1.OOR2)
    D = V1.Data2(a.eval, vread, counts, sets)
    A = V1.part_a(D)
    fails = {"nine": [x for x in ("DINO-WM all9-lr", "PT-C (아홉)") if not g9[f"{x}_passes"]],
             "four": [x for x, k in (("기준 B", "base_passes"), ("C seed 0", "C seed 0_passes")) if not g4[k]],
             "two": [x for x, k in (("C-mid2", "C-mid2_pass"), ("B-mid2", "B-mid2_pass")) if not A[k]]}
    real = {s: np.asarray(counts[f"px/{s}"], np.float64) for s in sets}
    recon = {s: np.asarray(vread[f"px_pair/{s}"], np.float64) for s in sets}
    pe = {s: float(R.div(R.sw(np.ones((1, len(real[s]))), recon[s]), R.sw(np.ones((1, len(real[s]))), real[s]))[0]) for s in V1.OOR2}
    vread_ok = {s: bool(0.90 <= v <= 1.10) for s, v in pe.items()}
    G, side = groups(a, g9, g4, sets)
    B = part_b_v2(real, recon, G, side, vread_ok, fails)
    vs = v_same_set(a, counts, [s for s in sets if s in V1.COND_SIZES])
    bad = []
    for lab in [f"C2_e{k}" for k in KS] + list(V1.B2_LABS):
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
    files = [a.dino_c4, str(Path(a.dino_c4).with_suffix(".json")), str(Path(a.eval4) / "dino_mid4.npz"), str(Path(a.eval) / "dino_mid2.npz"),
             str(Path(a.eval) / "dino_mid2.json"), a.vread, a.counts] + [str(Path(d) / f"PTC_s{s}_e{k}.npz") for d, s in ((a.lc6p_eval, 0), (a.eval4, 0), (a.eval4, 1),
                                                                                                                     (a.eval4, 2), (a.eval, 0)) for k in KS]
    before = {p: R.sha256(p) for p in sorted(set(files)) if os.path.exists(p)}
    V = {"report_version": 2, "part_A": A, "part_B": B, "gates": {"nine": g9, "four": g4}, "gate_fails": fails, "P_EncDec": pe, "V-read-D": vread_ok,
         "V-same-set": vs, "clues": V1.CLUES, "V-complete": {"passed": not bad and "two" in G, "not_complete": bad},
         "V-card": {"evaluation": ev_cards, "training": {"C-mid2": json.load(open(cfgp))["device"].get("gpu") if cfgp.exists() else None, "B-mid2": b_card},
                    "passed": bool(ev_cards) and all("3090 Ti" in (g or "") for g in ev_cards.values())},
         "rows": {c: G[c]["labels"] for c in G}, "four C seeds beside": sorted(side),
         "bootstrap": "18.3: default_rng(0) per condition, size and quantity; the out-of-range set only; 10,000 draws; row 0 = point value",
         "sentences": "18.5: rollout only; 18.6: the point value's sign, 0 in neither side",
         "design": "results/lab/design/20261207_cloth_mid4_followup/design.md 17 (1c9ccd2f), 18, 19 (9ff023a9)", "inputs_sha256": before,
         "inputs_unchanged": all(R.sha256(p) == h for p, h in before.items()),
         "code_sha256": {"m2_report_v2.py": R.sha256(__file__), "m2_report.py": R.sha256(V1.__file__), "m4_report.py": R.sha256(R.__file__)},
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
