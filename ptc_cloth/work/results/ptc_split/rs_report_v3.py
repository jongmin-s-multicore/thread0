"""PT-C recipe split: the report with three seeds, v3 (design results/lab/design/20261202_ptc_recipe_split/design.md 14.2 and 15; Engineer criteria
results/lab/shared/engineer/20261202_ptc_recipe_split.md C3-1 .. C3-8; Coder 2026-12-03). v1 (rs_report.py) and v2 (rs_report_v2.py) are frozen and not used
here except through lc6p_report's functions (unchanged). CPU, dino_wm env. Values to files only; nothing but paths is printed.

Seeds and sources (C3-5): seed 0 = the Colab A100 VM (PT-C retrained there, R-TF, R-TF-q), seed 1 = this machine (PT-C = LC6-patch's evaluation files,
R-TF, R-TF-q of runs/ptc_split), seed 2 = the Colab L4 VM (PT-C, R-TF, R-TF-q). A Colab seed's folders are given per seed (--colab-lc6 S=DIR for PT-C,
--colab-runs S=DIR for R-TF / R-TF-q; each with eval/ and maybe stage1/); a Colab seed without folders is "끝나지 않음". cs_common.merge (results/colab_seeds,
passed) builds <out>/inputs with symbolic links and sources.json (every source path and sha256).
Per arm and seed (lc6p_report's functions): dec_block of the seed's five run-checkpoints -> the gate (all five pass G1-G3), the seed values of a010 u_edge
(0.10x) and a420 u_rel (4.2x), the seed's judged classes. A seed with 1-4 files stops (an incomplete fetch); a diverged seed (run_status, names "PT-TF" or
"R-TF" form) fails the gate.
Readable seeds per hypothesis (C3-3, design 15): both arms of the hypothesis pass the gate in the seed's five run-checkpoints; a Colab seed (0, 2) also needs its
V-token and V-env json (results/colab_seeds vt_compare / venv_compare, --vtoken S=JSON, --venv S=JSON) with "passed": true. Unread seeds are listed with why.
Marks (mark_seeds; D_s = u(hi) - u(lo) signed, per readable seed):
  3 seeds (14.2): N = max over the two arms of the mean of the three pairwise |differences| of the seed values; tau = max(0.15, 2N); 참 when D_s >= tau in two
          or more seeds and D_s < 0.05 in none; 거짓 when D_s < 0.05 in two or more and D_s >= tau in none; else 가를 수 없음.
  2 seeds (5, any two seeds): N = max over the two arms of |u(a) - u(b)|; 참 when both D >= tau, 거짓 when both D < 0.05, else 가를 수 없음.
  1 seed  (11): tau = max(0.15, 2 N_u) with N_u from runs/predictor_compare/one_seed_constants.json; 참 D >= tau, 거짓 D < 0.05; "seed 하나 (예비)".
  0 seeds: 읽지 않음.
  The reverse sentence: D_s <= -tau in two or more readable seeds and D_s > -0.05 in none (two seeds: both <= -tau; one seed: D <= -tau).
  PATHS maps the number of readable seeds to the rule (design 15: every finished and readable seed is used); it is the one place to change.
  H-loss: hi = R-TF, lo = PT-C; H-p: hi = R-TF-q, lo = R-TF. The 4.2x side the same, narrative. V-read-D failing on the side's sets -> 가를 수 없음;
  V-ref G1 or G2 failing -> every mark 가를 수 없음 (as v1).
Sentence (C3-6): per seed the card and torch from the evaluation meta, the fixed sentence of 14.2, and a note when the recorded card does not match it.
Narrative: per seed D_loss and D_p (0.10x and 4.2x, every seed with values, readable or not), per arm and seed the 0.10x / 4.2x classes, the arm's class over
its non-diverged seeds, PT-C's three seed values and LC6-patch's PT-C seed 0 (RTX 3090, runs/lc6_patch/eval, narrative only), DINO-WM all9-lr's classes.
Outputs (never overwritten): <out>/rs_v3_values.json, rs_v3_tables.md, <out>/inputs/.
usage: CUDA_VISIBLE_DEVICES= envs/dino_wm/bin/python -I results/ptc_split/rs_report_v3.py --colab-lc6 0=DIR --colab-runs 0=DIR --vtoken 0=JSON --venv 0=JSON
       [--colab-lc6 2=DIR --colab-runs 2=DIR --vtoken 2=JSON --venv 2=JSON] --out DIR
"""
import argparse
import itertools
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CODE = HERE.parent                                     # results/: code folders
ROOT = Path(os.environ.get("LP_ROOT") or os.environ.get("DINO_WORK") or HERE.parents[1])     # data root: runs/
sys.path.insert(0, str(CODE / "lc6_patch"))
sys.path.insert(0, str(CODE / "colab_seeds"))
import lc6p_report as L6  # noqa: E402
import cs_common as CS  # noqa: E402

TRUE, FALSE, UNDET, NOTREAD = "참", "거짓", "가를 수 없음", "읽지 않음"
PRELIM = "seed 하나 (예비)"
SEEDS = (0, 1, 2)
COLAB = (0, 2)
HERE_SEED = 1
PATHS = {3: "14.2 (세 seed)", 2: "5절 (두 seed)", 1: "11절 (seed 하나, 예비)"}
FIXED = "seed 0 은 Colab A100, seed 1 은 이 machine 의 RTX 3090 Ti, seed 2 는 Colab L4 에서 했다. 세 seed 의 card 가 모두 다르다."
CARD_WORD = {0: "A100", 1: "3090 Ti", 2: "L4"}
NAME = {"PTC": "PT-C", "PTTF": "R-TF", "PTTFQ": "R-TF-q"}
STATUS_NAMES = {"PTC": ("PT-C",), "PTTF": ("PT-TF", "R-TF"), "PTTFQ": ("PT-TFQ", "R-TF-q")}
SUB = {"PTC": "lc6", "PTTF": "runs", "PTTFQ": "runs"}
SIDES = {"0.10x u_edge": ("small", "a010", "u_edge", ("ln1/a010",), "a010_u_edge"),
         "4.2x u_rel": ("large", "a420", "u_rel", ("pr420/a420", "pr420/a248"), "a420_u_rel")}
HYP = {"H-loss": ("PTTF", "PTC", "teacher forcing 이 더 적게 당긴다"), "H-p": ("PTTFQ", "PTTF", "q 만의 입력이 더 적게 당긴다")}
ST0 = ("vread.npz", "vread.json", "stage0.json", "dino_c4.npz", "dino_c4.json")


def pair_mean(u, seeds):
    """mean of |u[a] - u[b]| over the pairs of seeds (one pair: the difference)"""
    pr = list(itertools.combinations(sorted(seeds), 2))
    return sum(abs(u[a] - u[b]) for a, b in pr) / len(pr)


def mark_seeds(u_hi, u_lo, read, reverse, n_u=None):
    """u_*: {seed: value or None}; read: the readable seeds of the hypothesis; n_u: the borrowed noise (one seed only) -> the mark (design 14.2, 5, 11, 15)"""
    read = sorted(read)
    k = len(read)
    out = {"read_seeds": read, "path": PATHS.get(k), "u_hi": {s: u_hi.get(s) for s in read}, "u_lo": {s: u_lo.get(s) for s in read}}
    if k == 0:
        return dict(out, mark=NOTREAD, why="읽는 seed 가 없다")
    if any(u_hi.get(s) is None or u_lo.get(s) is None for s in read):
        return dict(out, mark=UNDET, why="seed 값이 없다")
    D = {s: u_hi[s] - u_lo[s] for s in read}
    if k == 1:
        out["prelim"] = PRELIM
        if n_u is None:
            return dict(out, D=D, N_u=None, mark=UNDET, why="N_u 가 없다 (pc_nconst)")
        thr = max(0.15, 2 * n_u)
        d = D[read[0]]
        out.update(D=D, N_u=n_u, threshold=thr, mark=TRUE if d >= thr else (FALSE if d < 0.05 else UNDET))
        if d <= -thr:
            out["reverse"] = reverse
        return out
    N = max(pair_mean(u_hi, read), pair_mean(u_lo, read))
    thr = max(0.15, 2 * N)
    n_t, n_f = sum(D[s] >= thr for s in read), sum(D[s] < 0.05 for s in read)
    n_r, n_rx = sum(D[s] <= -thr for s in read), sum(D[s] > -0.05 for s in read)
    if k == 2:
        t, f, r = n_t == 2, n_f == 2, n_r == 2
    else:
        t, f, r = n_t >= 2 and n_f == 0, n_f >= 2 and n_t == 0, n_r >= 2 and n_rx == 0
    out.update(D=D, N=N, threshold=thr, mark=TRUE if t else (FALSE if f else UNDET))
    if r:
        out["reverse"] = reverse
    return out


def readable(seed, pass_hi, pass_lo, names, vchk):
    """(readable, why) of one seed for one hypothesis; vchk {seed: {"V-token": bool or None, "V-env": bool or None}}"""
    why = [f"{n} 가 그 seed 의 다섯 run-checkpoint 에서 gate 를 넘지 못함" for n, p in zip(names, (pass_hi, pass_lo)) if p is False]
    why += [f"{n} 의 file 없음 (끝나지 않음)" for n, p in zip(names, (pass_hi, pass_lo)) if p is None]
    if seed in COLAB:
        for k in ("V-token", "V-env"):
            v = vchk.get(seed, {}).get(k)
            if v is None:
                why.append(f"{k} 기록 없음")
            elif not v:
                why.append(f"{k} 실패")
    return not why, why


def pairs_arg(vals, what):
    out = {}
    for v in vals or []:
        s, _, p = v.partition("=")
        if not p or not s.isdigit() or int(s) not in COLAB:
            raise SystemExit(f"{what}: give S=PATH with S in {COLAB} ({v!r})")
        out[int(s)] = Path(p)
    return out


def vcheck(path):
    if path is None:
        return None
    if not Path(path).exists():
        raise SystemExit(f"missing input {path}")
    return bool(json.load(open(path)).get("passed"))


def diverged_of(src_root, seed, arm):
    ent, path = CS.status_entries(Path(src_root) / "stage1", seed, STATUS_NAMES[arm])
    return bool(ent), path


def arm_seed(eval_dir, arm, seed, div, vread, counts, vr_ok):
    """one arm and seed: None when no file (not finished); else gate pass, seed values, classes"""
    files = {k: f for k, f in L6.read_runs(str(eval_dir), arm, set()).items() if k[0] == seed}
    if div:
        return {"diverged": True, "passes": False, "files": sorted(Path(f).name for f in files.values())}, {}
    if not files:
        return None, {}
    if set(files) != {(seed, k) for k in L6.KS}:
        raise SystemExit(f"{NAME[arm]} seed {seed}: {len(files)} of five evaluation files (an incomplete fetch stops the report)")
    per = {}
    for (sd, k), f in files.items():
        lab = L6.LA.label_of(arm, sd, k)
        per[(sd, k)] = (L6.dec_parts(dict(np.load(f, allow_pickle=False)), vread, counts, lab), lab)
    blk = L6.dec_block(per, vr_ok)
    g = blk["gate"]["per_checkpoint"]
    rec = {"diverged": False, "passes": len(g) == 5 and all(bool(v["passed"]) for v in g.values()),
           "n_G1": sum(bool(v["G1"]) for v in g.values()), "n_G2": sum(bool(v["G2"]) for v in g.values()), "n_G3": sum(bool(v["G3"]) for v in g.values()),
           "a010_u_edge": L6.seed_vals(blk["small"], "a010", "u_edge").get(seed), "a420_u_rel": L6.seed_vals(blk["large"], "a420", "u_rel").get(seed),
           "a010_u_edge_class": blk["small"]["a010"]["judged_class"], "a420_u_rel_class": blk["large"]["a420"]["judged_class"],
           "cards": sorted({str(CS.card_of(f)) for f in files.values()})}
    return rec, per


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    ap.add_argument("--colab-lc6", action="append", help="S=DIR: the VM's LC6-patch-layout folder of seed S (eval/PTC_sS_e*.npz)")
    ap.add_argument("--colab-runs", action="append", help="S=DIR: the VM's ptc_split folder of seed S (eval/PTTF_sS_e*, PTTFQ_sS_e*)")
    ap.add_argument("--vtoken", action="append", help="S=JSON: vt_compare's output for the VM of seed S")
    ap.add_argument("--venv", action="append", help="S=JSON: venv_compare's output for the VM of seed S")
    ap.add_argument("--lc6", default=str(ROOT / "runs" / "lc6_patch"))
    ap.add_argument("--runs", default=str(ROOT / "runs" / "ptc_split"))
    ap.add_argument("--counts", default=str(ROOT / "runs" / "lehami_cloth" / "prep" / "counts.npz"))
    ap.add_argument("--const", default=str(ROOT / "runs" / "predictor_compare" / "one_seed_constants.json"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    for f in ("rs_v3_values.json", "rs_v3_tables.md"):
        if (out / f).exists():
            raise SystemExit(f"{out / f} exists: never overwritten")
    clc6, cruns = pairs_arg(a.colab_lc6, "--colab-lc6"), pairs_arg(a.colab_runs, "--colab-runs")
    vt, ve = pairs_arg(a.vtoken, "--vtoken"), pairs_arg(a.venv, "--venv")
    lc6, runs = Path(a.lc6), Path(a.runs)
    src = {(arm, 1): (lc6 if arm == "PTC" else runs) for arm in NAME}
    for s in COLAB:
        for arm in NAME:
            d = clc6.get(s) if arm == "PTC" else cruns.get(s)
            if d is not None:
                src[(arm, s)] = d
    rows = [(SUB[arm], arm, STATUS_NAMES[arm][0], s, d) for (arm, s), d in sorted(src.items(), key=lambda x: (x[0][1], x[0][0]))]
    merged = out / "inputs"
    CS.merge(merged, rows, [(lc6 / "stage0" / f, f"lc6/stage0/{f}") for f in ST0])
    st0 = merged / "lc6" / "stage0"
    counts = dict(np.load(a.counts, allow_pickle=False))
    vread = dict(np.load(st0 / "vread.npz", allow_pickle=False))
    vr_ok = {k: all(v["in_band"].values()) for k, v in json.load(open(st0 / "vread.json"))["sets"].items()}
    vref = json.load(open(st0 / "stage0.json"))["V-ref"]
    const = json.load(open(a.const))
    vchk = {s: {"V-token": vcheck(vt.get(s)), "V-env": vcheck(ve.get(s))} for s in COLAB}
    ins = {"counts.npz": CS.sha256(a.counts), "one_seed_constants.json": CS.sha256(a.const), "sources.json": CS.sha256(merged / "sources.json")}
    ins.update({f"{k} seed {s}": CS.sha256(p) for k, m in (("V-token", vt), ("V-env", ve)) for s, p in m.items()})
    res = {"seeds": list(SEEDS), "arms": {}, "marks": {}, "unread": {}, "narrative": {}, "status_files": {}}
    A = {}
    for arm in NAME:
        res["arms"][NAME[arm]] = {}
        for s in SEEDS:
            if (arm, s) not in src:
                A[(arm, s)] = None
                res["arms"][NAME[arm]][str(s)] = None
                continue
            div, spath = diverged_of(src[(arm, s)], s, arm)
            res["status_files"][f"{NAME[arm]} seed {s}"] = {"file": spath, "sha256": CS.sha256(spath) if spath else None}
            rec, _ = arm_seed(merged / SUB[arm] / "eval", arm, s, div, vread, counts, vr_ok)
            A[(arm, s)] = rec
            res["arms"][NAME[arm]][str(s)] = rec
    gate_ok = bool(vref.get("G1_all")) and bool(vref.get("G2_all"))
    for hname, (hi, lo, rev) in HYP.items():
        rd, unread = [], {}
        for s in SEEDS:
            rh, rl = A[(hi, s)], A[(lo, s)]
            ok, why = readable(s, None if rh is None else rh["passes"], None if rl is None else rl["passes"], (NAME[hi], NAME[lo]), vchk)
            if ok:
                rd.append(s)
            else:
                unread[str(s)] = why
        res["unread"][hname] = unread
        for side, (_, _, _, sets, key) in SIDES.items():
            mk = f"{hname} ({side})" + ("" if side.startswith("0.10") else " 서술")
            if not all(vr_ok.get(x, False) for x in sets):
                res["marks"][mk] = {"mark": UNDET, "why": f"V-read-D fails on {sets}", "read_seeds": rd}
                continue
            uh = {s: (A[(hi, s)] or {}).get(key) for s in SEEDS}
            ul = {s: (A[(lo, s)] or {}).get(key) for s in SEEDS}
            m = mark_seeds(uh, ul, rd, rev, (const.get("N_u") or {}).get(key))
            m["unread"] = unread
            if not gate_ok:
                m["mark_before_V-ref"], m["mark"], m["why_V-ref"] = m["mark"], UNDET, "V-ref 의 G1 이나 G2 실패: 가를 수 없음"
            res["marks"][mk] = m
    # narrative
    card_map = {**CS.cards(merged, "lc6", ["PTC"], SEEDS), **CS.cards(merged, "runs", ["PTTF", "PTTFQ"], SEEDS)}
    lines = [CS.seed_card_line(card_map, s) for s in SEEDS]
    mism = [s for s in SEEDS if CARD_WORD[s] not in lines[s] or "card 기록 없음" in lines[s] or "다름" in lines[s]]
    res["sentence"] = {"seed_lines": lines, "fixed": FIXED, "card_note": (f"기록된 card 가 고정 문장과 맞지 않는 seed: {mism}" if mism else None), "cards": card_map}
    dtab = {}
    for s in SEEDS:
        row = {}
        for hname, (hi, lo, _) in HYP.items():
            for side, (_, _, _, _, key) in SIDES.items():
                h_, l_ = (A[(hi, s)] or {}).get(key), (A[(lo, s)] or {}).get(key)
                row[f"{hname} D ({side})"] = None if h_ is None or l_ is None else h_ - l_
        dtab[str(s)] = row
    res["narrative"]["D per seed"] = dtab
    for arm in NAME:
        files = {k: f for k, f in L6.read_runs(str(merged / SUB[arm] / "eval"), arm, set()).items()
                 if A.get((arm, k[0])) is not None and not A[(arm, k[0])]["diverged"]}
        if files:
            per = {}
            for (sd, k), f in files.items():
                lab = L6.LA.label_of(arm, sd, k)
                per[(sd, k)] = (L6.dec_parts(dict(np.load(f, allow_pickle=False)), vread, counts, lab), lab)
            blk = L6.dec_block(per, vr_ok)
            res["narrative"][f"{NAME[arm]} class over its seeds {sorted({sd for sd, _ in per})}"] = {
                "a010_u_edge_class": blk["small"]["a010"]["judged_class"], "a420_u_rel_class": blk["large"]["a420"]["judged_class"]}
    old0, _ = arm_seed(lc6 / "eval", "PTC", 0, diverged_of(lc6, 0, "PTC")[0], vread, counts, vr_ok)
    res["narrative"]["LC6-patch PT-C seed 0 (RTX 3090, 서술)"] = old0
    for f in L6.read_runs(str(lc6 / "eval"), "PTC", set()).values():
        if "_s0_" in Path(f).name:
            ins[f"lc6_patch {Path(f).name}"] = CS.sha256(f)
    res["narrative"]["PT-C seed values"] = {str(s): {k: (A[("PTC", s)] or {}).get(k) for k in ("a010_u_edge", "a420_u_rel")} for s in SEEDS}
    arr = dict(np.load(st0 / "dino_c4.npz", allow_pickle=False))
    per, _, _, _ = L6.S0.rows(arr, vread, json.load(open(st0 / "dino_c4.json")), counts, "shared")
    dino = L6.dec_block(per, vr_ok)
    res["narrative"]["DINO-WM all9-lr (the same tool)"] = {"a010_u_edge_class": dino["small"]["a010"]["judged_class"],
                                                           "a420_u_rel_class": dino["large"]["a420"]["judged_class"]}
    res["vchecks"], res["paths_rule"] = vchk, PATHS
    res["inputs_sha256"] = ins
    res["code_sha256"] = {"rs_report_v3.py": CS.sha256(__file__), "lc6p_report.py": CS.sha256(L6.__file__), "cs_common.py": CS.sha256(CS.__file__)}
    out.mkdir(parents=True, exist_ok=True)
    fm = lambda x: "–" if x is None else (f"{x:.4g}" if isinstance(x, float) else str(x))  # noqa: E731
    L = ["# PT-C recipe split: three seeds (v3)", "", "## 판정", ""]
    for k, v in res["marks"].items():
        s_ = f"- {k}: {v['mark']}" + (f" ({v['prelim']})" if v.get("prelim") else "") + (f", 길 {v['path']}" if v.get("path") else "")
        s_ += f"; 읽은 seed {v.get('read_seeds')}"
        if v.get("why"):
            s_ += f" ({v['why']})"
        if v.get("reverse"):
            s_ += f"; {v['reverse']}"
        if v.get("D"):
            s_ += f"; D {{{', '.join(f'{s}: {fm(d)}' for s, d in v['D'].items())}}}, 문턱 {fm(v.get('threshold'))}"
        if v.get("unread"):
            s_ += "; 읽지 않은 seed: " + "; ".join(f"seed {s} ({', '.join(w)})" for s, w in v["unread"].items())
        if v.get("why_V-ref"):
            s_ += f"; {v['why_V-ref']}"
        L.append(s_)
    L += ["", "## seed 와 card", ""] + [f"- {x}" for x in lines] + [f"- {FIXED}"]
    if res["sentence"]["card_note"]:
        L.append(f"- {res['sentence']['card_note']}")
    L += ["", "## 서술: seed 마다", "", "| seed | arm | gate (다섯) | G1 | G2 | G3 | 0.10x u_edge | 0.10x class | 4.2x u_rel | 4.2x class |", "|---|---|---|---|---|---|---|---|---|---|"]
    for s in SEEDS:
        for arm in NAME:
            r = A[(arm, s)]
            if r is None:
                L.append(f"| {s} | {NAME[arm]} | 끝나지 않음 | – | – | – | – | – | – | – |")
            elif r["diverged"]:
                L.append(f"| {s} | {NAME[arm]} | 학습 발산 | – | – | – | – | – | – | – |")
            else:
                L.append(f"| {s} | {NAME[arm]} | {r['passes']} | {r['n_G1']} | {r['n_G2']} | {r['n_G3']} | {fm(r['a010_u_edge'])} | {r['a010_u_edge_class']} | "
                         f"{fm(r['a420_u_rel'])} | {r['a420_u_rel_class']} |")
    if old0:
        L.append(f"| 0 (LC6-patch, RTX 3090) | PT-C | {old0['passes']} | {old0.get('n_G1', '–')} | {old0.get('n_G2', '–')} | {old0.get('n_G3', '–')} | "
                 f"{fm(old0.get('a010_u_edge'))} | {old0.get('a010_u_edge_class', '–')} | {fm(old0.get('a420_u_rel'))} | {old0.get('a420_u_rel_class', '–')} |")
    L += ["", "| seed | " + " | ".join(dtab["0"].keys()) + " |", "|---" * (1 + len(dtab["0"])) + "|"]
    L += [f"| {s} | " + " | ".join(fm(v) for v in dtab[str(s)].values()) + " |" for s in SEEDS]
    L += ["", "## 서술: arm", ""]
    L += [f"- {k}: {json.dumps(v, ensure_ascii=False, default=str)}" for k, v in res["narrative"].items() if "class" in k or "DINO" in k]
    L += [f"- 입력의 출처: {merged / 'sources.json'}"]
    for name, text in (("rs_v3_values.json", json.dumps(res, indent=1, ensure_ascii=False, default=str)), ("rs_v3_tables.md", "\n".join(L) + "\n")):
        tmp = out / (name + ".tmp")
        tmp.write_text(text)
        os.replace(tmp, out / name)
    print(f"wrote {out / 'rs_v3_values.json'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
