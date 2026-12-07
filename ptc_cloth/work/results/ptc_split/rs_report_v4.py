"""PT-C recipe split: the report v4, seed 2 evaluated on this machine's GPU 1 (design results/lab/design/20261202_ptc_recipe_split/design.md 16, sha256
331b7f66468a0f7e, on top of 5, 11, 14.2 and 15; Coder 2026-12-05). rs_report_v3.py (frozen) is imported for mark_seeds, readable, arm_seed and diverged_of,
unchanged; the verdict rules and thresholds are those of v3. CPU, dino_wm env. Values to files only; nothing but paths is printed.

What changes against v3 (design 16):
  1. seed 2's values (gate, seed values, D, N) come only from the GPU 1 evaluation folders (--gpu1-lc6 DIR for PT-C, --gpu1-runs DIR for R-TF / R-TF-q; each
     with eval/<arm>_s2_e<k>.npz, maybe stage1/). The L4 files (--l4-lc6 DIR for PT-C s2, --l4-runs DIR for R-TF s2) never enter the verdict.
     Seed 2 is readable for a hypothesis when both arms pass the gate in their five GPU 1 run-checkpoints and
       - every L4 VM's V-token json (--vtoken2 JSON, one per VM that trained a seed-2 arm, repeatable) has "passed": true,
       - the 16.2 checks of both arms pass (--checks2 JSON written by the Engineer: {"V-ckpt": {arm: "sha" | "other" | false}, "V-load": {arm: true | false}}
         with arm in "PT-C", "R-TF", "R-TF-q"; "other" is the route of 16.2's last bullet; false for an arm when any of its five is not confirmed),
       - V-env on this machine (16.3) passes: over the ten pairs (PT-C s2 and R-TF s2, GPU 1 vs L4, same weights sha in the two metas) every |delta e| and
         |delta E1| of the nine sizes <= 0.01 and every |delta u_edge (0.10x)| <= 0.02; the report computes it from the files.
     An arm whose V-ckpt is false (or V-load false) is "읽지 않음 (checkpoint 를 확인하지 못함)" (or "V-load 실패"): its GPU 1 files are not read and a count
     of 1-4 files does not stop the report. Any other arm-seed with 1-4 files stops (an incomplete fetch), as v3.
  2. 16.4 table: per checkpoint of the ten, GPU 1 - L4: the largest |difference| among the nine sizes' e and E1, the 0.10x u_edge difference, the 4.2x u_rel
     difference (both signed), whether G1, G2, G3 and the gate agree on the two cards, whether the weights sha agree.
  3. D_loss,2 from the L4 files next to GPU 1's (0.10x u_edge, and 4.2x u_rel as narrative); the cell of each among >= tau, < 0.05, between (tau = the
     threshold of the H-loss 0.10x mark). Different cells and seed 2 read for H-loss -> the H-loss mark gets "seed 2 의 D_loss 는 평가 card 에 따라 칸이
     바뀐다". The mark itself is GPU 1's.
  4. c = the largest |0.10x u_edge difference| over the ten. D_loss,2 or D_p,2 (GPU 1, 0.10x) closer than c to a threshold (tau, 0.05, -tau, -0.05) gets
     "문턱 가까이 (card 의 차 안)" next to the value. A mark only; the verdict does not change.
  5. The card sentences of 16.5 replace 14.2's fixed sentence. Notes when the GPU 1 meta of seed 2 is not an RTX 3090 (non-Ti), when a seed-2 torch (GPU 1 or
     L4) is not 2.3.0, and when seed 0 / 1 do not match A100 / RTX 3090 Ti.
  R-TF-q s2 passed by the "other" route and seed 2 read for H-p -> the H-p marks get "R-TF-q s2 의 checkpoint 는 VM 쪽 sha 와 견주지 못했다".
  Seed 0 is as v3 (--colab-lc6 0=DIR --colab-runs 0=DIR --vtoken 0=JSON --venv 0=JSON); seed 1 is this machine's (runs/lc6_patch, runs/ptc_split).
Narrative: as v3, plus PT-C's seed 2 value from GPU 1 with the L4 value beside it, and seed 2's L4 D row.
Outputs (never overwritten): <out>/rs_v4_values.json, rs_v4_tables.md, <out>/inputs/ (GPU 1 and the other seeds), <out>/inputs_l4/ (the ten L4 files).
usage: CUDA_VISIBLE_DEVICES= envs/dino_wm/bin/python -I results/ptc_split/rs_report_v4.py --colab-lc6 0=DIR --colab-runs 0=DIR --vtoken 0=JSON --venv 0=JSON
       --gpu1-lc6 DIR --gpu1-runs DIR --l4-lc6 DIR --l4-runs DIR --vtoken2 JSON [--vtoken2 JSON ...] --checks2 JSON --out DIR
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rs_report_v3 as V3  # noqa: E402

L6, CS = V3.L6, V3.CS
ROOT = V3.ROOT
TRUE, FALSE, UNDET, NOTREAD = V3.TRUE, V3.FALSE, V3.UNDET, V3.NOTREAD
SEEDS, NAME, SUB, SIDES, HYP, ST0 = V3.SEEDS, V3.NAME, V3.SUB, V3.SIDES, V3.HYP, V3.ST0
S2 = 2
TOL_E, TOL_U = 0.01, 0.02
CARD_SENT = ("seed 0 은 Colab A100, seed 1 은 이 machine 의 RTX 3090 Ti 에서 했다. seed 2 는 Colab L4 에서 학습하고 이 machine 의 RTX 3090 에서 평가했다 "
             "(torch 는 둘 다 2.3.0). seed 2 의 평가는 학습과 다른 card 에서 했다.")
WHY_SENT = "seed 2 의 R-TF-q 평가를 받기 전에 L4 VM 이 없어졌다. Colab 을 쓰지 않기로 한 사용자의 결정 (2026-12-05) 으로 L4 에서 다시 평가하지 않았다."
CELL_NOTE = "seed 2 의 D_loss 는 평가 card 에 따라 칸이 바뀐다"
NEAR_NOTE = "문턱 가까이 (card 의 차 안)"
OTHER_NOTE = "R-TF-q s2 의 checkpoint 는 VM 쪽 sha 와 견주지 못했다"
CKPT_UNREAD = "읽지 않음 (checkpoint 를 확인하지 못함)"
L4_ARMS = ("PTC", "PTTF")                                  # the arms with L4 evaluation files (16.1)


def cell(d, tau):
    """14.2's cells of a signed D: '>= tau', '< 0.05', '사이' (None when D or tau is missing)"""
    if d is None or tau is None:
        return None
    return ">= tau" if d >= tau else ("< 0.05" if d < 0.05 else "사이")


def near(d, tau, c):
    """the thresholds (tau, 0.05, -tau, -0.05) that D is closer to than c (strictly); [] when c or D is missing"""
    if d is None or c is None:
        return []
    th = [("0.05", 0.05), ("-0.05", -0.05)] + ([("tau", tau), ("-tau", -tau)] if tau is not None else [])
    return [n for n, t in th if abs(d - t) < c]


def ckpt_values(f, arm, seed, k, vread, counts):
    """one evaluation file -> the nine sizes' e and E1, G1-G3 and the gate, 0.10x u_edge and 4.2x u_rel of the run-checkpoint, weights sha, card"""
    E = dict(np.load(f, allow_pickle=False))
    lab = L6.LA.label_of(arm, seed, k)
    parts = L6.dec_parts(E, vread, counts, lab)
    g = L6.LA.in_range_gate(parts, lab)
    key = f"s{seed}_e{k}"
    u = ((L6.LA.small_side({(seed, k): (parts, lab)})["a010"]["u_edge"].get("labels") or {}).get(key) or {}).get("value")
    r = ((L6.LA.large_side({(seed, k): (parts, lab)})["a420"]["u_rel"].get("labels") or {}).get(key) or {}).get("value")
    meta = json.loads(str(E["meta"])) if "meta" in E else {}
    return {"e": {s: v["e"] for s, v in g["values"].items()}, "E1": {s: v["E1"] for s, v in g["values"].items()},
            "G1": bool(g["G1"]), "G2": bool(g["G2"]), "G3": bool(g["G3"]), "passed": bool(g["passed"]), "a010_u_edge": u, "a420_u_rel": r,
            "weights_sha256": meta.get("weights_sha256"), "step": meta.get("step"), "card": list(CS.card_of(f))}


def sub_or_none(a, b):
    return None if a is None or b is None else a - b


def card_table(gpu1_eval, l4_eval, vread, counts):
    """16.4 per checkpoint of PT-C s2 and R-TF s2: GPU 1 - L4; V-env (16.3) over the ten; c"""
    rows, missing = {}, []
    for arm in L4_ARMS:
        g1 = {k[1]: f for k, f in L6.read_runs(str(gpu1_eval[arm]), arm, set()).items() if k[0] == S2}
        l4 = {k[1]: f for k, f in L6.read_runs(str(l4_eval[arm]), arm, set()).items() if k[0] == S2}
        for k in L6.KS:
            lab = f"{NAME[arm]} s2 e{k}"
            if k not in g1 or k not in l4:
                missing.append(lab + (" (GPU 1 file 없음)" if k not in g1 else "") + (" (L4 file 없음)" if k not in l4 else ""))
                continue
            a, b = ckpt_values(g1[k], arm, S2, k, vread, counts), ckpt_values(l4[k], arm, S2, k, vread, counts)
            de = {s: sub_or_none(a["e"][s], b["e"].get(s)) for s in a["e"]}
            d1 = {s: sub_or_none(a["E1"][s], b["E1"].get(s)) for s in a["E1"]}
            both = list(de.values()) + list(d1.values())
            mx = None if any(v is None for v in both) or not both else max(abs(v) for v in both)
            du, dr = sub_or_none(a["a010_u_edge"], b["a010_u_edge"]), sub_or_none(a["a420_u_rel"], b["a420_u_rel"])
            same_w = a["weights_sha256"] is not None and a["weights_sha256"] == b["weights_sha256"]
            rows[lab] = {"arm": NAME[arm], "epoch": k, "max_abs_e_E1": mx, "max_abs_e": None if mx is None else max(abs(v) for v in de.values()),
                         "max_abs_E1": None if mx is None else max(abs(v) for v in d1.values()), "d_a010_u_edge": du, "d_a420_u_rel": dr,
                         "same": {g: a[g] == b[g] for g in ("G1", "G2", "G3", "passed")}, "same_weights": same_w, "step": [a["step"], b["step"]],
                         "card_gpu1": a["card"], "card_l4": b["card"]}
    ok = (not missing and len(rows) == 2 * len(L6.KS)
          and all(r["same_weights"] and r["max_abs_e_E1"] is not None and r["max_abs_e_E1"] <= TOL_E and r["d_a010_u_edge"] is not None
                  and abs(r["d_a010_u_edge"]) <= TOL_U for r in rows.values()))
    du_all = [abs(r["d_a010_u_edge"]) for r in rows.values() if r["d_a010_u_edge"] is not None]
    return {"rows": rows, "missing": missing, "V-env": {"passed": bool(ok), "tolerance": {"e": TOL_E, "E1": TOL_E, "u_edge_a010": TOL_U},
                                                        "pairs": len(rows), "same_weights_all": all(r["same_weights"] for r in rows.values())},
            "c": max(du_all) if du_all else None, "c_pairs": len(du_all)}


def arm_checks(checks, arm):
    """(ok, why) of the 16.2 checks of one seed-2 arm; why is the arm's reason when not ok"""
    if checks is None:
        return False, "16.2 check 기록 없음"
    ck = (checks.get("V-ckpt") or {}).get(NAME[arm])
    ld = (checks.get("V-load") or {}).get(NAME[arm])
    if ck is False:
        return False, CKPT_UNREAD
    if ck not in ("sha", "other"):
        return False, "V-ckpt 기록 없음"
    if ld is False:
        return False, "V-load 실패"
    if ld is not True:
        return False, "V-load 기록 없음"
    return True, None


def readable2(rec_hi, rec_lo, names, arm_ok, vtoken2, venv_ok):
    """(readable, why) of seed 2 for one hypothesis (design 16.2, 16.3)"""
    why = []
    for rec, nm, (ok, w) in zip((rec_hi, rec_lo), names, arm_ok):
        if not ok:
            why.append(f"{nm} {w}")
        elif rec is None:
            why.append(f"{nm} 의 GPU 1 file 없음 (끝나지 않음)")
        elif rec.get("passes") is False:
            why.append(f"{nm} 가 그 seed 의 다섯 run-checkpoint 에서 gate 를 넘지 못함")
    if not vtoken2:
        why.append("V-token 기록 없음")
    elif not all(vtoken2.values()):
        why.append("V-token 실패 (" + ", ".join(p for p, v in vtoken2.items() if not v) + ")")
    if not venv_ok:
        why.append("V-env (이 machine) 실패")
    return not why, why


def seed0_arg(vals, what):
    out = {}
    for v in vals or []:
        s, _, p = v.partition("=")
        if not p or s != "0":
            raise SystemExit(f"{what}: give 0=PATH (seed 2 has its own arguments in v4) ({v!r})")
        out[0] = Path(p)
    return out


def card_notes(lines, card_map, l4_cards):
    notes = []
    if "A100" not in lines[0] or "card 기록 없음" in lines[0] or "다름" in lines[0]:
        notes.append("seed 0 의 기록된 card 가 A100 이 아니다")
    if "3090 Ti" not in lines[1] or "다름" in lines[1]:
        notes.append("seed 1 의 기록된 card 가 RTX 3090 Ti 가 아니다")
    g2 = {tuple(v) for arm in card_map.values() for v in arm.get(str(S2), [])}
    if not g2 or any(g is None or "RTX 3090" not in g or "3090 Ti" in g for g, _ in g2):
        notes.append("seed 2 의 GPU 1 평가 file 의 card 가 RTX 3090 이 아니다")
    for what, vals in (("GPU 1", g2), ("L4", {tuple(v) for v in l4_cards})):
        if any(t is None or not str(t).startswith("2.3.0") for _, t in vals):
            notes.append(f"seed 2 의 {what} 평가 file 의 torch 가 2.3.0 이 아니다")
    if any(g is None or "L4" not in g for g, _ in {tuple(v) for v in l4_cards}):
        notes.append("seed 2 의 L4 평가 file 의 card 가 L4 가 아니다")
    return notes


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    ap.add_argument("--colab-lc6", action="append", help="0=DIR: the A100 VM's LC6-patch-layout folder of seed 0")
    ap.add_argument("--colab-runs", action="append", help="0=DIR: the A100 VM's ptc_split folder of seed 0")
    ap.add_argument("--vtoken", action="append", help="0=JSON: vt_compare's output for seed 0's VM")
    ap.add_argument("--venv", action="append", help="0=JSON: venv_compare's output for seed 0's VM")
    ap.add_argument("--gpu1-lc6", help="GPU 1 folder with eval/PTC_s2_e*.npz (seed 2's PT-C, the verdict)")
    ap.add_argument("--gpu1-runs", help="GPU 1 folder with eval/PTTF_s2_e*.npz, PTTFQ_s2_e*.npz (seed 2's R-TF, R-TF-q, the verdict)")
    ap.add_argument("--l4-lc6", help="L4 folder with eval/PTC_s2_e*.npz (V-env and narrative only)")
    ap.add_argument("--l4-runs", help="L4 folder with eval/PTTF_s2_e*.npz (V-env and narrative only)")
    ap.add_argument("--vtoken2", action="append", help="JSON: one L4 VM's V-token record (vt_compare) for seed 2; one per VM, repeatable")
    ap.add_argument("--checks2", help="JSON: the Engineer's 16.2 checks of seed 2 (V-ckpt, V-load per arm)")
    ap.add_argument("--lc6", default=str(ROOT / "runs" / "lc6_patch"))
    ap.add_argument("--runs", default=str(ROOT / "runs" / "ptc_split"))
    ap.add_argument("--counts", default=str(ROOT / "runs" / "lehami_cloth" / "prep" / "counts.npz"))
    ap.add_argument("--const", default=str(ROOT / "runs" / "predictor_compare" / "one_seed_constants.json"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    for f in ("rs_v4_values.json", "rs_v4_tables.md"):
        if (out / f).exists():
            raise SystemExit(f"{out / f} exists: never overwritten")
    g1_given = [x for x in (a.gpu1_lc6, a.gpu1_runs) if x]
    if g1_given and not (a.gpu1_lc6 and a.gpu1_runs and a.l4_lc6 and a.l4_runs and a.checks2):
        raise SystemExit("seed 2 needs --gpu1-lc6, --gpu1-runs, --l4-lc6, --l4-runs and --checks2 together")
    clc6, cruns = seed0_arg(a.colab_lc6, "--colab-lc6"), seed0_arg(a.colab_runs, "--colab-runs")
    vt, ve = seed0_arg(a.vtoken, "--vtoken"), seed0_arg(a.venv, "--venv")
    lc6, runs = Path(a.lc6), Path(a.runs)
    src = {(arm, 1): (lc6 if arm == "PTC" else runs) for arm in NAME}
    for arm in NAME:
        d = clc6.get(0) if arm == "PTC" else cruns.get(0)
        if d is not None:
            src[(arm, 0)] = d
    checks = None
    if g1_given:
        checks = json.load(open(a.checks2))
    arm_ok = {arm: arm_checks(checks, arm) for arm in NAME}
    if g1_given:
        for arm in NAME:
            if arm_ok[arm][0]:
                src[(arm, S2)] = Path(a.gpu1_lc6 if arm == "PTC" else a.gpu1_runs)
    rows = [(SUB[arm], arm, V3.STATUS_NAMES[arm][0], s, d) for (arm, s), d in sorted(src.items(), key=lambda x: (x[0][1], x[0][0]))]
    merged = out / "inputs"
    CS.merge(merged, rows, [(lc6 / "stage0" / f, f"lc6/stage0/{f}") for f in ST0])
    merged_l4 = out / "inputs_l4"
    if g1_given:
        CS.merge(merged_l4, [(SUB[arm], arm, V3.STATUS_NAMES[arm][0], S2, Path(a.l4_lc6 if arm == "PTC" else a.l4_runs)) for arm in L4_ARMS])
        mg1 = out / "inputs_gpu1_l4pairs"                    # the GPU 1 files of the two L4 arms, linked even when their arm failed a 16.2 check
        CS.merge(mg1, [(SUB[arm], arm, V3.STATUS_NAMES[arm][0], S2, Path(a.gpu1_lc6 if arm == "PTC" else a.gpu1_runs)) for arm in L4_ARMS])
    st0 = merged / "lc6" / "stage0"
    counts = dict(np.load(a.counts, allow_pickle=False))
    vread = dict(np.load(st0 / "vread.npz", allow_pickle=False))
    vr_ok = {k: all(v["in_band"].values()) for k, v in json.load(open(st0 / "vread.json"))["sets"].items()}
    vref = json.load(open(st0 / "stage0.json"))["V-ref"]
    const = json.load(open(a.const))
    vchk = {0: {"V-token": V3.vcheck(vt.get(0)), "V-env": V3.vcheck(ve.get(0))}, S2: {}}
    vtoken2 = {str(p): V3.vcheck(p) for p in (a.vtoken2 or [])}
    ins = {"counts.npz": CS.sha256(a.counts), "one_seed_constants.json": CS.sha256(a.const), "sources.json": CS.sha256(merged / "sources.json")}
    ins.update({f"{k} seed 0": CS.sha256(p) for k, m in (("V-token", vt), ("V-env", ve)) for p in m.values()})
    ins.update({f"V-token seed 2 ({p})": CS.sha256(p) for p in (a.vtoken2 or [])})
    if g1_given:
        ins["checks2"] = CS.sha256(a.checks2)
        ins["sources_l4.json"] = CS.sha256(merged_l4 / "sources.json")
        ins["sources_gpu1_l4pairs.json"] = CS.sha256(mg1 / "sources.json")
    res = {"design": "20261202_ptc_recipe_split 16 (331b7f66468a0f7e)", "seeds": list(SEEDS), "arms": {}, "marks": {}, "unread": {}, "narrative": {},
           "status_files": {}, "seed2_checks": {NAME[k]: {"ok": v[0], "why": v[1]} for k, v in arm_ok.items()} if g1_given else None}
    A = {}
    for arm in NAME:
        res["arms"][NAME[arm]] = {}
        for s in SEEDS:
            if (arm, s) not in src:
                A[(arm, s)] = None
                res["arms"][NAME[arm]][str(s)] = ({"not_read": arm_ok[arm][1]} if s == S2 and g1_given else None)
                continue
            div, spath = V3.diverged_of(src[(arm, s)], s, arm)
            res["status_files"][f"{NAME[arm]} seed {s}"] = {"file": spath, "sha256": CS.sha256(spath) if spath else None}
            rec, _ = V3.arm_seed(merged / SUB[arm] / "eval", arm, s, div, vread, counts, vr_ok)
            A[(arm, s)] = rec
            res["arms"][NAME[arm]][str(s)] = rec
    # 16.3 / 16.4: GPU 1 vs L4 per checkpoint
    ct = None
    if g1_given:
        ct = card_table({arm: mg1 / SUB[arm] / "eval" for arm in L4_ARMS}, {arm: merged_l4 / SUB[arm] / "eval" for arm in L4_ARMS}, vread, counts)
        L4 = {arm: V3.arm_seed(merged_l4 / SUB[arm] / "eval", arm, S2, False, vread, counts, vr_ok)[0] for arm in L4_ARMS}
    else:
        L4 = {arm: None for arm in L4_ARMS}
    res["card_difference"] = ct
    venv2 = bool(ct and ct["V-env"]["passed"])
    vchk[S2] = {"V-token": (all(vtoken2.values()) if vtoken2 else None), "V-env (이 machine)": venv2 if g1_given else None}
    gate_ok = bool(vref.get("G1_all")) and bool(vref.get("G2_all"))
    for hname, (hi, lo, rev) in HYP.items():
        rd, unread = [], {}
        for s in SEEDS:
            rh, rl = A[(hi, s)], A[(lo, s)]
            if s == S2:
                if not g1_given:
                    ok, why = False, ["seed 2 의 GPU 1 평가 folder 를 주지 않음 (끝나지 않음)"]
                else:
                    ok, why = readable2(rh, rl, (NAME[hi], NAME[lo]), (arm_ok[hi], arm_ok[lo]), vtoken2, venv2)
            else:
                ok, why = V3.readable(s, None if rh is None else rh["passes"], None if rl is None else rl["passes"], (NAME[hi], NAME[lo]), vchk)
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
            m = V3.mark_seeds(uh, ul, rd, rev, (const.get("N_u") or {}).get(key))
            m["unread"] = unread
            notes = []
            if hname == "H-p" and S2 in rd and arm_ok["PTTFQ"][0] and (checks or {}).get("V-ckpt", {}).get("R-TF-q") == "other":
                notes.append(OTHER_NOTE)
            if not gate_ok:
                m["mark_before_V-ref"], m["mark"], m["why_V-ref"] = m["mark"], UNDET, "V-ref 의 G1 이나 G2 실패: 가를 수 없음"
            m["notes"] = notes
            res["marks"][mk] = m
    # 16.4: D_loss,2 on the two cards, cells, the threshold marks
    c = ct["c"] if ct else None
    d2 = {}
    for side, (_, _, _, _, key) in SIDES.items():
        mk = "H-loss (0.10x u_edge)" if side.startswith("0.10") else "H-loss (4.2x u_rel) 서술"
        tau = res["marks"].get(mk, {}).get("threshold")
        dg = sub_or_none((A[("PTTF", S2)] or {}).get(key), (A[("PTC", S2)] or {}).get(key))
        dl = sub_or_none((L4["PTTF"] or {}).get(key), (L4["PTC"] or {}).get(key))
        rec = {"D_loss,2 GPU 1": dg, "D_loss,2 L4": dl, "tau": tau, "cell GPU 1": cell(dg, tau), "cell L4": cell(dl, tau)}
        rec["same_cell"] = None if rec["cell GPU 1"] is None or rec["cell L4"] is None else rec["cell GPU 1"] == rec["cell L4"]
        d2[side] = rec
    res["narrative"]["D_loss,2 GPU 1 vs L4"] = d2
    m = res["marks"].get("H-loss (0.10x u_edge)", {})
    if d2["0.10x u_edge"]["same_cell"] is False and S2 in m.get("read_seeds", []):
        m.setdefault("notes", []).append(CELL_NOTE)
    nearby = {}
    for hname, (hi, lo, _) in HYP.items():
        mk = f"{hname} (0.10x u_edge)"
        tau = res["marks"].get(mk, {}).get("threshold")
        d = sub_or_none((A[(hi, S2)] or {}).get("a010_u_edge"), (A[(lo, S2)] or {}).get("a010_u_edge"))
        nb = near(d, tau, c)
        nearby[f"D_{'loss' if hname == 'H-loss' else 'p'},2"] = {"D": d, "tau": tau, "c": c, "near": nb, "mark": NEAR_NOTE if nb else None}
        if nb and mk in res["marks"]:
            res["marks"][mk].setdefault("near_threshold", {})[str(S2)] = f"{NEAR_NOTE}: {', '.join(nb)}"
    res["narrative"]["seed 2 near a threshold (c)"] = nearby
    # sentences
    card_map = {**CS.cards(merged, "lc6", ["PTC"], SEEDS), **CS.cards(merged, "runs", ["PTTF", "PTTFQ"], SEEDS)}
    lines = [CS.seed_card_line(card_map, s) for s in SEEDS]
    l4_cards = []
    if g1_given:
        l4_map = {**CS.cards(merged_l4, "lc6", ["PTC"], [S2]), **CS.cards(merged_l4, "runs", ["PTTF"], [S2])}
        l4_cards = [v for arm in l4_map.values() for v in arm.get(str(S2), [])]
        lines.append(CS.seed_card_line(l4_map, S2).replace("seed 2:", "seed 2 의 L4 평가 (PT-C, R-TF; 서술):"))
    notes = card_notes(lines, card_map, l4_cards) if g1_given else ["seed 2 의 GPU 1 평가 folder 를 주지 않음"]
    res["sentence"] = {"seed_lines": lines, "card": CARD_SENT, "why": WHY_SENT, "card_notes": notes, "cards": card_map}
    dtab = {}
    for s in SEEDS:
        row = {}
        for hname, (hi, lo, _) in HYP.items():
            for side, (_, _, _, _, key) in SIDES.items():
                row[f"{hname} D ({side})"] = sub_or_none((A[(hi, s)] or {}).get(key), (A[(lo, s)] or {}).get(key))
        dtab[str(s)] = row
    dtab["2 (L4, 서술)"] = {f"{hname} D ({side})": (sub_or_none((L4["PTTF"] or {}).get(key), (L4["PTC"] or {}).get(key)) if hname == "H-loss" else None)
                           for hname in HYP for side, (_, _, _, _, key) in SIDES.items()}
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
    old0, _ = V3.arm_seed(lc6 / "eval", "PTC", 0, V3.diverged_of(lc6, 0, "PTC")[0], vread, counts, vr_ok)
    res["narrative"]["LC6-patch PT-C seed 0 (RTX 3090, 서술)"] = old0
    for f in L6.read_runs(str(lc6 / "eval"), "PTC", set()).values():
        if "_s0_" in Path(f).name:
            ins[f"lc6_patch {Path(f).name}"] = CS.sha256(f)
    pv = {str(s): {k: (A[("PTC", s)] or {}).get(k) for k in ("a010_u_edge", "a420_u_rel")} for s in SEEDS}
    pv["2 (L4, 서술)"] = {k: (L4["PTC"] or {}).get(k) for k in ("a010_u_edge", "a420_u_rel")}
    res["narrative"]["PT-C seed values"] = pv
    res["narrative"]["L4 arms of seed 2 (서술)"] = {NAME[arm]: L4[arm] for arm in L4_ARMS}
    arr = dict(np.load(st0 / "dino_c4.npz", allow_pickle=False))
    per, _, _, _ = L6.S0.rows(arr, vread, json.load(open(st0 / "dino_c4.json")), counts, "shared")
    dino = L6.dec_block(per, vr_ok)
    res["narrative"]["DINO-WM all9-lr (the same tool)"] = {"a010_u_edge_class": dino["small"]["a010"]["judged_class"],
                                                           "a420_u_rel_class": dino["large"]["a420"]["judged_class"]}
    res["vchecks"], res["vtoken2"], res["paths_rule"] = vchk, vtoken2, V3.PATHS
    res["inputs_sha256"] = ins
    res["code_sha256"] = {"rs_report_v4.py": CS.sha256(__file__), "rs_report_v3.py": CS.sha256(V3.__file__), "lc6p_report.py": CS.sha256(L6.__file__),
                          "cs_common.py": CS.sha256(CS.__file__)}
    out.mkdir(parents=True, exist_ok=True)
    write(out, res, A, dtab, old0, lines)
    print(f"wrote {out / 'rs_v4_values.json'}", flush=True)
    return 0


def write(out, res, A, dtab, old0, lines):
    fm = lambda x: "–" if x is None else (f"{x:.4g}" if isinstance(x, float) else str(x))  # noqa: E731
    L = ["# PT-C recipe split: three seeds, seed 2 evaluated on GPU 1 (v4)", "", "## 판정", ""]
    for k, v in res["marks"].items():
        s_ = f"- {k}: {v['mark']}" + (f" ({v['prelim']})" if v.get("prelim") else "") + (f", 길 {v['path']}" if v.get("path") else "")
        s_ += f"; 읽은 seed {v.get('read_seeds')}"
        if v.get("why"):
            s_ += f" ({v['why']})"
        if v.get("reverse"):
            s_ += f"; {v['reverse']}"
        if v.get("D"):
            nb = v.get("near_threshold") or {}
            s_ += f"; D {{{', '.join(f'{s}: {fm(d)}' + (f' ({nb[str(s)]})' if str(s) in nb else '') for s, d in v['D'].items())}}}, 문턱 {fm(v.get('threshold'))}"
        for n in v.get("notes") or []:
            s_ += f"; {n}"
        if v.get("unread"):
            s_ += "; 읽지 않은 seed: " + "; ".join(f"seed {s} ({', '.join(w)})" for s, w in v["unread"].items())
        if v.get("why_V-ref"):
            s_ += f"; {v['why_V-ref']}"
        L.append(s_)
    L += ["", "## seed 와 card", ""] + [f"- {x}" for x in lines] + [f"- {CARD_SENT}", f"- {WHY_SENT}"]
    L += [f"- 맞지 않음: {n}" for n in res["sentence"]["card_notes"]]
    L += ["", "## seed 2: GPU 1 과 L4 의 평가 차 (서술, 16.4)", ""]
    ct = res["card_difference"]
    if ct:
        L += ["| checkpoint | e, E1 의 차 중 가장 큰 절댓값 | 0.10x u_edge 차 | 4.2x u_rel 차 | G1 같음 | G2 같음 | G3 같음 | gate 같음 | weights sha 같음 |",
              "|---|---|---|---|---|---|---|---|---|"]
        for lab, r in ct["rows"].items():
            L.append(f"| {lab} | {fm(r['max_abs_e_E1'])} | {fm(r['d_a010_u_edge'])} | {fm(r['d_a420_u_rel'])} | {r['same']['G1']} | {r['same']['G2']} | "
                     f"{r['same']['G3']} | {r['same']['passed']} | {r['same_weights']} |")
        L += [f"- 없는 짝: {', '.join(ct['missing'])}" if ct["missing"] else "- 열 짝이 모두 있다",
              f"- V-env (이 machine, 16.3): {'통과' if ct['V-env']['passed'] else '실패'} (e, E1 ≤ {TOL_E}, 0.10x u_edge ≤ {TOL_U})",
              f"- c (0.10x u_edge 차의 가장 큰 절댓값, 짝 {ct['c_pairs']}): {fm(ct['c'])}"]
        d2 = res["narrative"]["D_loss,2 GPU 1 vs L4"]
        L += ["", "| D_loss,2 | GPU 1 | L4 | 문턱 τ | 칸 GPU 1 | 칸 L4 | 같은 칸 |", "|---|---|---|---|---|---|---|"]
        for side, r in d2.items():
            L.append(f"| {side} | {fm(r['D_loss,2 GPU 1'])} | {fm(r['D_loss,2 L4'])} | {fm(r['tau'])} | {fm(r['cell GPU 1'])} | {fm(r['cell L4'])} | {fm(r['same_cell'])} |")
        L.append("- 4.2x 의 줄은 서술이다. 칸의 견줌과 판정 문장은 0.10x 의 H-loss 에만 쓴다.")
        for k, r in res["narrative"]["seed 2 near a threshold (c)"].items():
            L.append(f"- {k} = {fm(r['D'])}" + (f": {r['mark']} ({', '.join(r['near'])})" if r["mark"] else ": 문턱에서 c 보다 멀다 (또는 값 없음)"))
    else:
        L.append("- seed 2 의 GPU 1 평가 folder 를 주지 않았다")
    L += ["", "## 서술: seed 마다", "", "| seed | arm | gate (다섯) | G1 | G2 | G3 | 0.10x u_edge | 0.10x class | 4.2x u_rel | 4.2x class |", "|---|---|---|---|---|---|---|---|---|---|"]
    rows = [(str(s), arm, A[(arm, s)], res["arms"][NAME[arm]][str(s)]) for s in SEEDS for arm in NAME]
    for s, arm, r, raw in rows:
        if r is None:
            why = (raw or {}).get("not_read") if isinstance(raw, dict) else None
            L.append(f"| {s} | {NAME[arm]} | {why or '끝나지 않음'} | – | – | – | – | – | – | – |")
        elif r["diverged"]:
            L.append(f"| {s} | {NAME[arm]} | 학습 발산 | – | – | – | – | – | – | – |")
        else:
            L.append(f"| {s} | {NAME[arm]} | {r['passes']} | {r['n_G1']} | {r['n_G2']} | {r['n_G3']} | {fm(r['a010_u_edge'])} | {r['a010_u_edge_class']} | "
                     f"{fm(r['a420_u_rel'])} | {r['a420_u_rel_class']} |")
    for nm, r in res["narrative"]["L4 arms of seed 2 (서술)"].items():
        if r:
            L.append(f"| 2 (L4, 서술) | {nm} | {r['passes']} | {r['n_G1']} | {r['n_G2']} | {r['n_G3']} | {fm(r['a010_u_edge'])} | {r['a010_u_edge_class']} | "
                     f"{fm(r['a420_u_rel'])} | {r['a420_u_rel_class']} |")
    if old0:
        L.append(f"| 0 (LC6-patch, RTX 3090) | PT-C | {old0['passes']} | {old0.get('n_G1', '–')} | {old0.get('n_G2', '–')} | {old0.get('n_G3', '–')} | "
                 f"{fm(old0.get('a010_u_edge'))} | {old0.get('a010_u_edge_class', '–')} | {fm(old0.get('a420_u_rel'))} | {old0.get('a420_u_rel_class', '–')} |")
    keys = list(dtab["0"].keys())
    L += ["", "| seed | " + " | ".join(keys) + " |", "|---" * (1 + len(keys)) + "|"]
    L += [f"| {s} | " + " | ".join(fm(v) for v in r.values()) + " |" for s, r in dtab.items()]
    L += ["", "## 서술: arm", ""]
    L += [f"- {k}: {json.dumps(v, ensure_ascii=False, default=str)}" for k, v in res["narrative"].items() if "class" in k or "DINO" in k]
    L += [f"- 입력의 출처: {out / 'inputs' / 'sources.json'}" + (f", {out / 'inputs_l4' / 'sources.json'}" if res["card_difference"] else "")]
    for name, text in (("rs_v4_values.json", json.dumps(res, indent=1, ensure_ascii=False, default=str)), ("rs_v4_tables.md", "\n".join(L) + "\n")):
        tmp = out / (name + ".tmp")
        tmp.write_text(text)
        os.replace(tmp, out / name)


if __name__ == "__main__":
    sys.exit(main())
