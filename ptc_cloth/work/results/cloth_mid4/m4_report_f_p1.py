"""cloth mid4 follow-up: the Part 1 report alone (C and the DINO-WM mid4 base B; H-big, H-mid4, the small side), before Part 2 (design
results/lab/design/20261207_cloth_mid4_followup/design.md section 16, 73421077; Lab 2026-12-07; Coder). numpy, CPU.

The passed m4_report_f.py (SHA256SUMS_m4_f 0be3e41c) and m4_report.py are imported unchanged. Two things differ from m4_report_f.main:
  load    only C's evaluation files (PTC_s<k>_e26..30.npz) and the base's (dino_mid4.npz/.json) are opened. No M file (M_s<k>_e<j>.npz) is opened, listed or
          hashed, whatever the folder holds (Engineer, Lab 2026-12-07: GPU 0's chain evaluates C1 and M0 one after the other into the same folder).
  output  part1(V) of m4_report_f.build's result: the values and sentences of Part 1 only (design 16.2: C's gate, u, D_s with its band, the marks, 4's
          sentences; the base B). Nothing of M (D_way, D_form, H-share, the opposite marks, ln E1 with M) is written, and 5.4's word is left empty (16.4:
          "<5.4 의 말>" is chosen after Part 2's H-share).
Why the values equal the full report's Part 1: m4_report_f.build computes every row's values from its own files with draws that do not depend on which
rows are there (m4_report.weights_pair: a new default_rng(0) per size before any row, 13.1); the gate is per run-checkpoint; C's marks and 4's sentences use
only C and B. part1() is the same function for both reports; the test checks the bit equality (tests/test_m4_report_f_p1.py).
Checks: V-complete on the C rows only; V-card on C's evaluation files and the base (C's training cards listed); the V-seed records of C; 13.1 (C seed 0's
D_s and marks against the passed report runs/cloth_mid4/report/m4_values.json); the inputs unchanged during the run.
usage: python results/cloth_mid4/m4_report_f_p1.py --part 1 [--out runs/cloth_mid4/report_f_part1] [--eval runs/cloth_mid4/eval]   (--rows C is the same as --part 1)
Outputs (never overwritten): <out>/m4f1_values.json ("part1": the Part 1 values, then the checks), <out>/m4f1_tables.md.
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
import m4_report_f as RF  # noqa: E402

R, ROOT, SEEDS = RF.R, RF.ROOT, RF.SEEDS
WORD_NOTE = "Part 2 의 H-share 뒤에 정한다 (설계 16.4)"


def load_c(eval_dir, vread, counts):
    """m4_report_f.load without the M files: m4_report.Data (B and C seed 0), C seed 0 renamed, then C seeds 1, 2"""
    D = R.Data(eval_dir, vread, counts)
    for j in R.KS:
        if f"PTC_e{j}" in D.rows:
            D.rows[RF.lab_c(0, j)] = D.rows.pop(f"PTC_e{j}")
            D.meta[RF.lab_c(0, j)] = D.meta.pop(f"PTC_e{j}")
    files = {}
    for k in SEEDS:
        for j in R.KS:
            lab, p = RF.lab_c(k, j), Path(eval_dir) / f"PTC_s{k}_e{j}.npz"
            files[lab] = str(p)
            if lab in D.rows or not p.exists():
                continue
            z = np.load(p, allow_pickle=False)
            D.meta[lab] = json.loads(str(z["meta"]))
            D.rows[lab] = {s: {"roll": z[f"px/roll/{s}"], "one": z[f"px/one/{s}"], "z1": z[f"z1/{s}"], "copy": z[f"z1/copy/{s}"]} for s in D.real}
    D.files = files
    return D


def part1(V):
    """the Part 1 values of m4_report_f.build's result, after a json round trip (string keys); the same function for the full report and this one"""
    keep_lab = ("C_", "mid4_")
    sizes = {}
    for s, rec in V["sizes"].items():
        r = {k: v for k, v in rec.items() if k != "seeds"}
        r["seeds"] = {k: {kk: vv for kk, vv in rk.items() if kk.startswith(("C_", "D_s"))} for k, rk in rec["seeds"].items()}
        sizes[s] = r
    per_seed = {k: {"C": ps["C"], "marks": {"C": ps["marks"]["C"], "C_one": ps["marks"]["C_one"]}, "H-big": ps["H-big"], "H-mid4": ps["H-mid4"]}
                for k, ps in V["per_seed"].items()}
    S = V["sentences"]
    return {"gate": {k: v for k, v in V["gate"].items() if k.startswith(keep_lab)}, "seeds_used": V["seeds_used"], "base_pass": V["base_pass"],
            "base_seeds": V["base_seeds"], "rows": {k: v for k, v in V["rows"].items() if k.startswith("C_")}, "sizes": sizes, "per_seed": per_seed,
            "sentences": {"sizes_C": S["sizes_C"], "H-big": S["H-big"], "H-big_seed0": S["H-big_seed0"], "H-mid4": S["H-mid4"], "paper_word": None,
                          "paper_word_note": WORD_NOTE}}


def roundtrip(x):
    return json.loads(json.dumps(x, ensure_ascii=False, default=str))


def tables(P1):
    f = lambda b: "–" if b is None or b.get("value") is None else f"{b['value']:.3f} [{b['lo']:.3f}, {b['hi']:.3f}]"   # noqa: E731
    S = P1["sentences"]
    L = ["# cloth mid4 follow-up, Part 1: C against DINO-WM mid4", "", f"H-big (seeds 1, 2): **{S['H-big']}** (seed 0: {S['H-big_seed0']})",
         f"H-mid4: **{S['H-mid4']}**", f"5.4 의 말: <비움> ({WORD_NOTE})", "", "## Sizes, C (4.1)", ""]
    for s, t in S["sizes_C"].items():
        L.append(f"- {R.OOR[s][1]} x: {t}")
    for k, ps in P1["per_seed"].items():
        L += ["", f"## Seed {k}", "", f"C: {ps['C']['unread'] or 'read'}; H-big {ps['H-big']}; H-mid4 {ps['H-mid4']}", "",
              "| size | D_s | mark | one-step mark |", "|---|---|---|---|"]
        for s, r in P1["sizes"].items():
            rk = r["seeds"][k]
            L.append(f"| {r['size']} | {f(rk.get('D_s'))} | {ps['marks']['C'][s] or '–'} | {ps['marks']['C_one'][s] or '–'} |")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--part", type=int, choices=(1,))
    g.add_argument("--rows", choices=("C",))
    ap.add_argument("--out", default=str(ROOT / "runs" / "cloth_mid4" / "report_f_part1"))
    ap.add_argument("--eval", default=str(ROOT / "runs" / "cloth_mid4" / "eval"))
    ap.add_argument("--runs", default=str(ROOT / "runs" / "cloth_mid4"))
    ap.add_argument("--train", default=str(ROOT / "train_runs" / "cloth_mid4"))
    ap.add_argument("--vread", default=str(ROOT / "runs" / "lc6_patch" / "stage0" / "vread.npz"))
    ap.add_argument("--counts", default=str(ROOT / "runs" / "lehami_cloth" / "prep" / "counts.npz"))
    ap.add_argument("--status_c0", default=str(ROOT / "runs" / "cloth_mid4" / "stage1" / "status.json"))
    ap.add_argument("--old_report", default=str(ROOT / "runs" / "cloth_mid4" / "report" / "m4_values.json"))
    a = ap.parse_args(argv)
    out = Path(a.out)
    for f in ("m4f1_values.json", "m4f1_tables.md"):
        if (out / f).exists():
            raise SystemExit(f"{out / f} exists: never overwritten")
    t0 = time.time()
    ev = Path(a.eval)
    ins = sorted(glob.glob(str(ev / "PTC_s*_e*.npz"))) + [str(ev / "dino_mid4.npz"), str(ev / "dino_mid4.json"), a.vread, a.counts]
    before = {p: R.sha256(p) for p in ins if os.path.exists(p)}
    D = load_c(a.eval, np.load(a.vread, allow_pickle=False), np.load(a.counts, allow_pickle=False))
    V = RF.build(D, a)
    seed0 = RF.check_seed0(V, a.old_report)
    vc = RF.complete(D, {"rows": {k: v for k, v in V["rows"].items() if k.startswith("C_")}})
    P1 = part1(roundtrip(V))
    ev_cards = {lab: m["device"].get("gpu") for lab, m in D.meta.items() if lab.startswith("C_")}
    tr_cards = {}
    for k in SEEDS:
        p = Path(a.train) / f"PTC_s{k}" / "config.json"
        tr_cards[f"PTC_s{k}"] = json.load(open(p))["device"].get("gpu") if p.exists() else None
    recs = {}
    for k in SEEDS:
        p = Path(a.runs) / f"stage1_s{k}" / "v_seed.json"
        recs[f"V-seed C_s{k}"] = json.load(open(p)).get("passed") if p.exists() else None
    res = {"part": 1, "rows_read": "C and the base B (no M file opened)", "part1": P1, "V-complete": vc,
           "V-card": {"evaluation": ev_cards, "training": tr_cards, "base_evaluation": D.dmeta["device"].get("gpu"),
                      "passed": all("3090 Ti" in (gpu or "") for gpu in list(ev_cards.values()) + [D.dmeta["device"].get("gpu")])},
           "V-seed_records": recs, "seed0_vs_passed_report": seed0,
           "design": "results/lab/design/20261207_cloth_mid4_followup/design.md (3e8e6502 + 13-16; 16 = 73421077)",
           "inputs_sha256": before, "inputs_unchanged": all(R.sha256(p) == h for p, h in before.items()),
           "code_sha256": {"m4_report_f_p1.py": R.sha256(__file__), "m4_report_f.py": R.sha256(RF.__file__), "m4_report.py": R.sha256(R.__file__)},
           "seconds": round(time.time() - t0, 1)}
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "m4f1_values.json.tmp"
    tmp.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str))
    os.replace(tmp, out / "m4f1_values.json")
    (out / "m4f1_tables.md").write_text(tables(P1))
    print(f"wrote {out / 'm4f1_values.json'} and m4f1_tables.md", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
