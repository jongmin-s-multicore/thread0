#!/usr/bin/env python3
"""gen_acwm_v7.py: gen_acwm_v6.py (SHA256SUMS_gen_acwm_v6, V passed, imported unchanged) plus the contact gate of design 20261209_sand_acwm_match 30.2 / 32 (Designer 2026-12-09; Coder0): mode --contact_gate.
For a scene config (radius, layers, nx per amount, friction ...: the same SA_CONFIG as the other modes) it makes episodes, counts the contact with contact_count.py's rule (delta 0.1, A_min 0.02, contact
episode >= 3 contact frames; the frames go through the generation's mp4 encoding and back first, so that they are what a data file would give) and compares E_c and F_c with the ACWM original's
(contact_ref_original.json: the same rule on the original's frames):
  (a) the paired 20 calibration episodes (the original's actions, 1.0x): ours against 0.900 / 0.591;
  (b) our action law, --per episodes per amount (seeds of the <amount>_test split): the training amounts a075, a100, a150 against the original 1.0x (ind_train 200: 0.810 / 0.488), the judged amounts a200,
      a220 against the original 2.2x (ood_test 100: 0.990 / 0.799); the other amounts described;
  (c) C2: the rise of E_c from a100 to a220 within 0.10 of the original's (+0.18).
A comparison passes when ours - original >= 0 or |ours - original| <= 2 x (the standard errors added). Output <out>/contact_gate.json (the per-amount summaries, the verdicts, the particle-rule
agreement: frames with particles_on_board >= 10 against the pixel rule). Exit code 0 when C1 (a), C1 (b) and C2 all pass, else 3. Nothing is written to a data folder.
usage: SA_CONFIG=<scene config> run_gen_acwm_v7.sh contactgate [SA_PER 100]   or   python gen_acwm_v7.py <out> --contact_gate --config <cfg> [--per 100] [--n_cal 20]"""
import json
import os
import sys
import tempfile
import time
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gen_acwm_v6 as V6  # noqa: E402
import contact_count as CC  # noqa: E402

B = V6.B
REF = HERE / "contact_ref_original.json"
TRAIN_AMOUNTS, JUDGED_AMOUNTS = ("a075", "a100", "a150"), ("a200", "a220")
C2_ORIGINAL_RISE, C2_TOL = 0.18, 0.10


def roundtrip(frames):
    """the frames as a data file gives them: the generation's mp4 (B.write_video) and back"""
    with tempfile.TemporaryDirectory(prefix="cg_") as d:
        p = os.path.join(d, "e.mp4")
        B.write_video(p, frames)
        return CC.read_frames(p)


def contact_of(frames, poses):
    fr = roundtrip(frames)
    T = min(len(fr), len(poses))
    near = CC.near_sand(fr[:T], np.asarray(poses)[:T], "acwm")
    return {"near": near, **CC.episode_stats(near)}


def compare(ours, ref_E, ref_Ese, ref_F, ref_Fse):
    """pass when ours - original >= 0 or |ours - original| <= 2 x (the standard errors added), for E_c and for F_c"""
    out = {}
    for k, r, rse in (("E_c", ref_E, ref_Ese), ("F_c", ref_F, ref_Fse)):
        d = ours[k] - r
        se = (ours.get(k + "_se") or 0.0) + rse
        out[k] = {"ours": ours[k], "original": r, "diff": d, "tolerance": 2 * se, "passed": bool(d >= 0 or abs(d) <= 2 * se)}
    out["passed"] = bool(out["E_c"]["passed"] and out["F_c"]["passed"])
    return out


def c2(e_train, e_judged_2_2):
    rise = e_judged_2_2 - e_train
    return {"rule": f"the rise of E_c from a100 to a220 within {C2_TOL} of the original's {C2_ORIGINAL_RISE}", "rise": rise, "original_rise": C2_ORIGINAL_RISE, "passed": bool(abs(rise - C2_ORIGINAL_RISE) <= C2_TOL)}


def particle_agreement(recs, rows):
    g = []
    for rec, row in zip(recs, rows):
        pc = np.array(rec["particles_on_board"])
        cf = np.asarray(row["near"]["area_01"])[: len(pc)] >= CC.A_MIN
        g.append(float(((pc >= 10) == cf).mean()))
    return float(np.mean(g)) if g else None


def contact_gate(a):
    ref = json.load(open(REF))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "contact_gate.json").exists():
        raise SystemExit(f"{out}/contact_gate.json exists")
    cfg = B.load_cfg(a.config)
    sim = B.Sim(cfg)
    tm = B.table_mask()
    res = {"cfg": cfg, "per": a.per, "code_sha256": B.sha256(__file__), "contact_count_sha256": B.sha256(CC.__file__), "reference_sha256": B.sha256(REF), "delta": CC.DELTA, "a_min": CC.A_MIN, "amounts": {}}
    t0 = time.time()
    # (a) the paired 20 episodes
    rows, recs = [], []
    for e in ref["calib20"]["episodes"][: a.n_cal]:
        fr, rec, ok, _ = B.run_episode(sim, 1.0, B.seed_of("a100_test", 100000 + e["episode"]), poses=np.array(e["poses"]), tmask=tm)
        if not ok:
            continue
        rows.append(contact_of(fr, e["poses"]))
        recs.append(rec)
    s = CC.summary(rows)
    r = ref["calib20"]["summary"]
    res["paired20"] = {"summary": s, "summary_w1": CC.summary_for([{"near": x["near"], **x} for x in rows], window=CC.W1), "per_episode_contact": [x["contact_episode"] for x in rows],
                       "original_per_episode_contact": [x["contact_episode"] for x in ref["calib20"]["episodes"][: a.n_cal]], "compare": compare(s, r["E_c"], r["E_c_se"], r["F_c"], r["F_c_se"]),
                       "particle_pixel_agreement_ge10": particle_agreement(recs, rows)}
    print("paired20", json.dumps(res["paired20"]["summary"]), res["paired20"]["compare"]["passed"], flush=True)
    # (b) amounts
    per_amount = {}
    for name, amt in B.AMOUNTS:
        n = a.per if name in TRAIN_AMOUNTS + JUDGED_AMOUNTS else max(a.per // 2, 10)
        rows, recs = [], []
        for i in range(n):
            fr, rec, ok, _ = B.run_episode(sim, amt, B.seed_of(f"{name}_test", i), tmask=tm)
            if not ok:
                continue
            rows.append(contact_of(fr, rec["poses"]))
            recs.append(rec)
        s = CC.summary(rows)
        res["amounts"][name] = {"amount": amt, "summary": s, "summary_w1": CC.summary_for(rows, window=CC.W1), "particle_pixel_agreement_ge10": particle_agreement(recs, rows),
                                "episodes_contact": [x["contact_episode"] for x in rows], "seconds_so_far": round(time.time() - t0, 1)}
        per_amount[name] = s
        print(name, json.dumps(s), flush=True)
    ori_t, ori_j = ref["ind_train200"]["summary"], ref["ood_test100"]["summary"]
    res["C1_training_amounts"] = {n: compare(per_amount[n], ori_t["E_c"], ori_t["E_c_se"], ori_t["F_c"], ori_t["F_c_se"]) for n in TRAIN_AMOUNTS}
    res["C1_judged_amounts"] = {n: compare(per_amount[n], ori_j["E_c"], ori_j["E_c_se"], ori_j["F_c"], ori_j["F_c_se"]) for n in JUDGED_AMOUNTS}
    res["C2"] = c2(per_amount["a100"]["E_c"], per_amount["a220"]["E_c"])
    agree = [v["particle_pixel_agreement_ge10"] for v in res["amounts"].values() if v["particle_pixel_agreement_ge10"] is not None] + [res["paired20"]["particle_pixel_agreement_ge10"]]
    res["particle_rule_agreement_min"] = float(min(agree)) if agree else None
    res["particle_rule_below_0.8"] = bool(res["particle_rule_agreement_min"] is not None and res["particle_rule_agreement_min"] < 0.8)
    res["passed"] = {"C1_paired20": res["paired20"]["compare"]["passed"], "C1_training": all(v["passed"] for v in res["C1_training_amounts"].values()),
                     "C1_judged": all(v["passed"] for v in res["C1_judged_amounts"].values()), "C2": res["C2"]["passed"]}
    res["passed"]["all"] = bool(all(res["passed"].values()))
    B.write_json(str(out / "contact_gate.json"), res)
    print(json.dumps({"passed": res["passed"], "C2_rise": res["C2"]["rise"], "particle_rule_agreement_min": res["particle_rule_agreement_min"]}), flush=True)
    return 0 if res["passed"]["all"] else 3


def main(argv=None):
    import argparse
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(allow_abbrev=False, add_help=False)
    ap.add_argument("out")
    ap.add_argument("--config", default=None)
    ap.add_argument("--per", type=int, default=100)
    ap.add_argument("--n_cal", type=int, default=20)
    ap.add_argument("--contact_gate", action="store_true")
    a, rest = ap.parse_known_args(argv)
    if a.contact_gate:
        return contact_gate(a)
    return V6.main(argv)


if __name__ == "__main__":
    sys.exit(main())
