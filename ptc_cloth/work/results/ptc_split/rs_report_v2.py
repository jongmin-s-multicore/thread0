"""PT-C recipe split: the report with one seed, v2 (design 11: seed 1 only, n = 5, D_1 >= max(0.15, 2 N_u) with N_u from
  runs/predictor_compare/one_seed_constants.json (pc_nconst.py), every mark "seed 하나 (예비)"; Coder 2026-12-03), on top of v1 (design results/lab/design/20261202_ptc_recipe_split/design.md 4, 5, 10; Engineer criteria C8; Coder 2026-12-02). CPU, dino_wm env.
Values to files only; nothing but paths is printed.

Inputs: PT-C's stored LC6-patch evaluation files (runs/lc6_patch/eval/PTC_s<seed>_e<k>.npz, design 10: used as they are) and the new arms' files of rs_eval.py
  (runs/ptc_split/eval/PTTF_*, PTTFQ_*); LC6-patch Stage 0 (vread.npz, vread.json, stage0.json, dino_c4.npz / .json) and counts.npz; diverged seeds from
  runs/lc6_patch/stage1/run_status_seed*.json (PT-C) and runs/ptc_split/stage1/run_status_seed*.json (the new arms; the LC6-patch rule, design 10).
Per arm (lc6p_report's functions, unchanged): dec_parts, dec_block, add_diverged, counts_of -> the gate (passes: all ten run-checkpoints pass G1-G3);
  seed_vals of the small side a010 u_edge and the large side a420 u_rel (seed value = the mean of the seed's five run-checkpoints).
Marks (5): split_mark(u_hi, u_lo): read only when both arms pass the gate and V-read-D passes on the sets (0.10x: ln1/a010; 4.2x: pr420/a420, pr420/a248);
  D = u(hi) - u(lo) per seed, N = the larger seed difference of the two arms, threshold max(0.15, 2N): 참 when D >= threshold in both seeds, 거짓 when D < 0.05 in
  both, else 가를 수 없음; D <= -threshold in both seeds adds the reverse sentence. H-loss: hi = R-TF, lo = PT-C ("teacher forcing 이 더 적게 당긴다");
  H-p: hi = R-TF-q, lo = R-TF ("q 만의 입력이 더 적게 당긴다"). The 4.2x side the same, narrative. V-ref G1 or G2 failing -> every mark 가를 수 없음 (LC6-patch).
Narrative: the judged classes of a010 u_edge and a420 u_rel per arm and of DINO-WM all9-lr (the same tool, lc6p_stage0.rows); whether R-TF-q's a010 class is
  all9-lr's.
Outputs (never overwritten): <out>/rs_values.json, rs_tables.md.
usage: CUDA_VISIBLE_DEVICES= python -I results/ptc_split/rs_report.py [--lc6 runs/lc6_patch] [--runs runs/ptc_split] [--out DIR]
"""
import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("LP_ROOT") or os.environ.get("DINO_WORK") or HERE.parents[1])
sys.path.insert(0, str(ROOT / "results" / "lc6_patch"))
import lc6p_report as L6  # noqa: E402

TRUE, FALSE, UNDET, NOTREAD = "참", "거짓", "가를 수 없음", "읽지 않음"
SEEDS = (1,)
PRELIM = "seed 하나 (예비)"
SIDE_KEY = {"0.10x u_edge": "a010_u_edge", "4.2x u_rel": "a420_u_rel"}
NAME = {"PTC": "PT-C", "PTTF": "R-TF", "PTTFQ": "R-TF-q"}
SIDES = {"0.10x u_edge": ("small", "a010", "u_edge", ("ln1/a010",)), "4.2x u_rel": ("large", "a420", "u_rel", ("pr420/a420", "pr420/a248"))}
HYP = {"H-loss": ("PTTF", "PTC", "teacher forcing 이 더 적게 당긴다"), "H-p": ("PTTFQ", "PTTF", "q 만의 입력이 더 적게 당긴다")}


def split_mark_one(u_hi, u_lo, pass_hi, pass_lo, reverse, n_u, names=("hi", "lo")):
    """one seed (design 11): u_* the seed's value; pass_*: the arm passes the gate in all five run-checkpoints; n_u the borrowed noise or None"""
    base = {"prelim": PRELIM, "u_hi": u_hi, "u_lo": u_lo, "N_u": n_u}
    if not (pass_hi and pass_lo):
        return dict(base, mark=NOTREAD, why="gate 를 넘지 못한 arm: " + ", ".join(n for n, p in zip(names, (pass_hi, pass_lo)) if not p))
    if u_hi is None or u_lo is None:
        return dict(base, mark=UNDET, why="seed 값이 없다")
    if n_u is None:
        return dict(base, mark=UNDET, why="N_u 가 없다 (pc_nconst)")
    D, thr = u_hi - u_lo, max(0.15, 2 * n_u)
    out = dict(base, D=D, threshold=thr, mark=TRUE if D >= thr else (FALSE if D < 0.05 else UNDET))
    if D <= -thr:
        out["reverse"] = reverse
    return out


def passes5(blk, seeds):
    g = blk.get("gate", {}).get("per_checkpoint", {})
    return len(g) == 5 * len(seeds) and all(bool(v.get("passed")) for v in g.values())


def split_mark(u_hi, u_lo, pass_hi, pass_lo, reverse, names=("hi", "lo")):
    """u_* {seed: value}; pass_*: the arm passes the gate (n = 10) -> mark of design 5"""
    if not (pass_hi and pass_lo):
        return {"mark": NOTREAD, "why": "gate 를 넘지 못한 arm: " + ", ".join(n for n, p in zip(names, (pass_hi, pass_lo)) if not p)}
    if not all(u_hi.get(s) is not None and u_lo.get(s) is not None for s in SEEDS):
        return {"mark": UNDET, "why": "seed 값이 없다", "u_hi": u_hi, "u_lo": u_lo}
    D = {s: u_hi[s] - u_lo[s] for s in SEEDS}
    N = max(abs(u_hi[0] - u_hi[1]), abs(u_lo[0] - u_lo[1]))
    thr = max(0.15, 2 * N)
    t, f = all(D[s] >= thr for s in SEEDS), all(D[s] < 0.05 for s in SEEDS)
    out = {"mark": TRUE if t else (FALSE if f else UNDET), "D": D, "N": N, "threshold": thr, "u_hi": u_hi, "u_lo": u_lo}
    if all(D[s] <= -thr for s in SEEDS):
        out["reverse"] = reverse
    return out


def diverged(paths, arm):
    out = set()
    for f in paths:
        for d in json.load(open(f)).get("diverged", []):
            if d["arm"].replace("-", "") == arm:
                out.add(int(d["seed"]))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    ap.add_argument("--lc6", default=str(ROOT / "runs" / "lc6_patch"))
    ap.add_argument("--runs", default=str(ROOT / "runs" / "ptc_split"))
    ap.add_argument("--counts", default=str(ROOT / "runs" / "lehami_cloth" / "prep" / "counts.npz"))
    ap.add_argument("--out", default=str(HERE / "out"))
    ap.add_argument("--const", default=str(ROOT / "runs" / "predictor_compare" / "one_seed_constants.json"))
    ap.add_argument("--seeds", default="1", help="the one seed of design 11")
    a = ap.parse_args(argv)
    global SEEDS
    SEEDS = tuple(int(x) for x in a.seeds.split(","))
    if len(SEEDS) != 1:
        raise SystemExit("v2 is the one-seed report (design 11): give one seed")
    S1 = SEEDS[0]
    const = json.load(open(a.const))
    out = Path(a.out)
    for f in ("rs_v2_values.json", "rs_v2_tables.md"):
        if (out / f).exists():
            raise SystemExit(f"{out / f} exists: never overwritten")
    lc6, runs = Path(a.lc6), Path(a.runs)
    st0 = lc6 / "stage0"
    counts = dict(np.load(a.counts, allow_pickle=False))
    vread = dict(np.load(st0 / "vread.npz", allow_pickle=False))
    vr_ok = {k: all(v["in_band"].values()) for k, v in json.load(open(st0 / "vread.json"))["sets"].items()}
    vref = json.load(open(st0 / "stage0.json"))["V-ref"]
    src = {"PTC": (lc6 / "eval", sorted(glob.glob(str(lc6 / "stage1" / "run_status_seed*.json")))),
           "PTTF": (runs / "eval", sorted(glob.glob(str(runs / "stage1" / "run_status_seed*.json")))),
           "PTTFQ": (runs / "eval", sorted(glob.glob(str(runs / "stage1" / "run_status_seed*.json"))))}
    ins = {"counts.npz": L6.R.sha256(a.counts), "vread.npz": L6.R.sha256(st0 / "vread.npz"), "stage0.json": L6.R.sha256(st0 / "stage0.json")}
    dec, nc, res = {}, {}, {"arms": {}, "marks": {}, "narrative": {}}
    for arm, (edir, st) in src.items():
        div = diverged(st, arm)
        files = {k_: v_ for k_, v_ in L6.read_runs(str(edir), arm, div).items() if k_[0] in SEEDS}
        need = {(s, k) for s in SEEDS if s not in div for k in L6.KS}
        if set(files) != need:
            raise SystemExit(f"{NAME[arm]}: files missing for {sorted(need - set(files))[:5]} (a seed that did not diverge needs all five)")
        per = {}
        for (sd, k), f in files.items():
            ins[Path(f).name] = L6.R.sha256(f)
            E = dict(np.load(f, allow_pickle=False))
            lab = L6.LA.label_of(arm, sd, k)
            per[(sd, k)] = (L6.dec_parts(E, vread, counts, lab), lab)
        dec[arm] = L6.add_diverged(L6.dec_block(per, vr_ok) if per else {}, arm, div & set(SEEDS))
        nc[arm] = dict(L6.counts_of(dec[arm]), passes=passes5(dec[arm], SEEDS))
        res["arms"][NAME[arm]] = {"counts": nc[arm], "diverged_seeds": sorted(div),
                                  "a010_u_edge_class": dec[arm].get("small", {}).get("a010", {}).get("judged_class"),
                                  "a420_u_rel_class": dec[arm].get("large", {}).get("a420", {}).get("judged_class")}
    gate_ok = bool(vref.get("G1_all")) and bool(vref.get("G2_all"))
    for hname, (hi, lo, rev) in HYP.items():
        for side, (q_side, size, q, sets) in SIDES.items():
            key = f"{hname} ({side})" + ("" if side.startswith("0.10") else " 서술")
            if not all(vr_ok.get(s, False) for s in sets):
                res["marks"][key] = {"mark": UNDET, "why": f"V-read-D fails on {sets}"}
                continue
            uh = L6.seed_vals(dec[hi][q_side], size, q) if dec[hi].get(q_side) else {}
            ul = L6.seed_vals(dec[lo][q_side], size, q) if dec[lo].get(q_side) else {}
            m = split_mark_one(uh.get(S1), ul.get(S1), nc[hi]["passes"], nc[lo]["passes"], rev, (const.get("N_u") or {}).get(SIDE_KEY[side]), (NAME[hi], NAME[lo]))
            if not gate_ok:
                m["mark_before_V-ref"], m["mark"], m["why_V-ref"] = m["mark"], UNDET, "V-ref 의 G1 이나 G2 실패: 가를 수 없음"
            res["marks"][key] = m
    arr = dict(np.load(st0 / "dino_c4.npz", allow_pickle=False))
    dmeta = json.load(open(st0 / "dino_c4.json"))
    per, _, _, _ = L6.S0.rows(arr, vread, dmeta, counts, "shared")
    dino = L6.dec_block(per, vr_ok)
    dcls = {"a010_u_edge_class": dino["small"]["a010"]["judged_class"], "a420_u_rel_class": dino["large"]["a420"]["judged_class"]}
    res["narrative"]["DINO-WM all9-lr (the same tool)"] = dcls
    res["narrative"]["R-TF-q a010 class = all9-lr's"] = res["arms"]["R-TF-q"]["a010_u_edge_class"] == dcls["a010_u_edge_class"]
    ins["one_seed_constants.json"] = L6.R.sha256(a.const)
    res["seeds"], res["constants"] = list(SEEDS), {"N_u": const.get("N_u")}
    res["inputs_sha256"] = ins
    res["code_sha256"] = {"rs_report_v2.py": L6.R.sha256(__file__), "lc6p_report.py": L6.R.sha256(L6.__file__)}
    out.mkdir(parents=True, exist_ok=True)
    fm = lambda x: "–" if x is None else (f"{x:.4g}" if isinstance(x, float) else str(x))  # noqa: E731
    L = ["# PT-C recipe split: values", "", "| arm | gate passes | G1 | G2 | G3 | 0.10x class | 4.2x class | diverged seeds |", "|---|---|---|---|---|---|---|---|"]
    for n_, v in res["arms"].items():
        c = v["counts"]
        L.append(f"| {n_} | {c['passes']} | {c['G1']} | {c['G2']} | {c['G3']} | {v['a010_u_edge_class']} | {v['a420_u_rel_class']} | {v['diverged_seeds']} |")
    L.append(f"| DINO-WM all9-lr | – | – | – | – | {dcls['a010_u_edge_class']} | {dcls['a420_u_rel_class']} | – |")
    L += ["", "## 표시", ""]
    for k, v in res["marks"].items():
        L.append(f"- {k}: {v['mark']} ({PRELIM})" + (f" ({v['why']})" if v.get("why") else "") + (f"; {v['reverse']}" if v.get("reverse") else "")
                 + (f"; D {fm(v['D'])}, 문턱 {fm(v['threshold'])}" if v.get("D") is not None else ""))
    for name, text in (("rs_v2_values.json", json.dumps(res, indent=1, ensure_ascii=False, default=str)), ("rs_v2_tables.md", "\n".join(L) + "\n")):
        tmp = out / (name + ".tmp")
        tmp.write_text(text)
        os.replace(tmp, out / name)
    print(f"wrote {out / 'rs_v2_values.json'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
