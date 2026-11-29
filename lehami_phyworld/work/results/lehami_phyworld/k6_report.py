"""K6 report and table (notes/lehami.md "## K6", sha256 469110b7eee78854 with the two addenda: judgement rules and hypotheses H-K6a, H-K6b; Coder 2026-11-29).

  python -I results/lehami_phyworld/k6_report.py --out <dir> [--k0 runs/lehami_phyworld/k6_k0]
-> <out>/k6_report.md and k6_report.json. CPU only: run it with CUDA_VISIBLE_DEVICES= .

Inputs by their default places (chain_k6.sh writes them): per run k6_<cls|mean>_arm<A|B>_s<0|1>
  runs/lehami_phyworld/<run>/eval_step61170/eval_step61170{,_cf}.npz (eval_k6.py, the judged step), train_runs/lehami_phyworld/<run>/config.json,
  <--k0>/k0_K6_<cls|mean><A|B><seed>_61170.json (k6_k0.py: q and the input feature), <--k0>/k0_K6input_<cls|mean>.json (the input feature alone).
Rows next to them: DINO-WM (report_lehami.py's row: its rollout starts from frame 2, so its k = 10 is frame 12) and frozen DINOv2 CLS + LeWM predictor, runs s0-s2
  (results/lewm_phyworld/frozen_dinov2/eval/eval_s<k>.npz with _cf.npz; built like report_lehami.py's LeWM rows without a re-evaluation: one step at the frames
  4..12 of the stored file, the stored rollout from the frames 0-2, k = 10 is frame 12).
Rules (the plan: LH-P's, unchanged): gate 1 real-frame fast mean >= 4.7 and slope >= 0.7, gate 2 ID one step in [2.30, 2.70] and slope >= 0.8 (report_lehami.gate);
  class pulled / follows / between of the fast one step (report_lehami.classify); an arm result needs the same result in both seeds (k2_report.arm_result).
  The arms are the four pairs CLS-A, CLS-B, mean-A, mean-B.
  H-K6a (per arm; LeHami's reading 2026-11-29, = Analyst's sealed reading k6_analyst_read.py 25258689): prediction = one or more arms pass the gate in both seeds
  (both seeds counted); an arm counts as "넘지 못함" when a counted seed of it misses the gate (an arm with an uncounted seed cannot meet "both seeds pass"; when
  its other seed passed, the arm is in neither group); refutation = all four arms count as "넘지 못함".
  H-K6b: read only when a B arm passes the gate in both seeds (the addendum of 00:12:22Z, section 2489b408). Prediction = every such B arm is "follows" in both
  seeds; refutation = every such B arm is "pulled" in both seeds; otherwise 가르지 못함. A B arm that passes in one seed only is not counted; that seed's class
  is written as a value.
Rule 2 / 재현 (the K6 section's addendum "재현" of 00:27:33Z, section 469110b7eee78854; as K5's rule 2): k0_table.compare_one of the K0 readout of q against K6's
  own evaluation file of the same checkpoint (GPU kind, arrays, the four real-frame values and the held-out R2 within k0_table.VALUE_TOL), per checkpoint (steps
  61,170 and 30,000). A run-seed whose step-61,170 verdict is not "pass" is counted in H-K6a and H-K6b neither as passing the gate nor as missing it (it meets
  no condition): the hypotheses read only the counted runs; the excluded runs are listed in the report.
  Prediction met -> 맞음, refutation met -> 반박, both -> 모순, else 가르지 못함.
Narrative (not a verdict): G1 (fast mean >= 4.7 and fast slope >= 0.7) and S (ID slope >= 0.8) of the real-frame readout of the input feature (k6_k0 --input-only)
  and, per run at step 61,170, of q and of the input feature (k0_table.g1_pass / s_pass).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

import k0_table as KT  # noqa: E402
import k2_report as K2  # noqa: E402
import k6_common as K  # noqa: E402
import lh_common as C  # noqa: E402
import make_report as MR  # noqa: E402
import report_lehami as RL  # noqa: E402

JUDGE = 61170
SEEDS = (0, 1)
ARMS = [(inp, arm) for inp in K.INPUTS for arm in ("A", "B")]
ARM_TEXT = {(i, a): f"{'CLS' if i == 'cls' else 'mean'}-{a}" for i, a in ARMS}
FROZEN = C.ROOT / "results" / "lewm_phyworld" / "frozen_dinov2" / "eval"


def eval_path(inp, arm, seed, step=JUDGE, runs=None):
    return Path(runs or C.RUNS) / K.run_name(inp, arm, seed) / f"eval_step{step}" / f"eval_step{step}.npz"


def ck_name(inp, arm, seed, step=JUDGE):
    return f"K6_{K.TAG[inp]}{arm}{seed}_{step}"


def verdict(pred, refu):
    return "맞음" if pred and not refu else "반박" if refu and not pred else ("모순" if pred and refu else "가르지 못함")


def hypothesis_a(results):
    """results = {(inp, arm, seed): (gate passed, class) or None}"""
    passed_both = [ARM_TEXT[k] for k in ARMS if all(results.get((*k, s)) and results[(*k, s)][0] for s in SEEDS)]
    all8 = all(results.get((*k, s)) is not None for k in ARMS for s in SEEDS)
    miss = [ARM_TEXT[k] for k in ARMS if any(results.get((*k, s)) is not None and not results[(*k, s)][0] for s in SEEDS)]
    p = {"text": "넷 가운데 하나 이상이 두 seed 모두 gate 를 넘음", "arms_meeting": passed_both, "met": len(passed_both) >= 1}
    neither = [ARM_TEXT[k] for k in ARMS if ARM_TEXT[k] not in passed_both and ARM_TEXT[k] not in miss]
    r = {"text": "넷 모두 '넘지 못함' (세는 seed 가운데 gate 를 넘지 못한 것이 있음)", "arms_meeting": miss, "arms_in_neither_group": neither, "met": bool(len(miss) == len(ARMS))}
    return {"all_eight_evaluated": all8, "prediction": p, "refutation": r, "verdict": verdict(p["met"], r["met"])}


def hypothesis_b(results):
    b_ok = [k for k in ARMS if k[1] == "B" and all(results.get((*k, s)) and results[(*k, s)][0] for s in SEEDS)]
    one = {ARM_TEXT[k]: {str(s): results[(*k, s)][1] for s in SEEDS if results.get((*k, s)) and results[(*k, s)][0]}
           for k in ARMS if k[1] == "B" and k not in b_ok and any(results.get((*k, s)) and results[(*k, s)][0] for s in SEEDS)}
    out = {"B_arms_passing_gate_both_seeds": [ARM_TEXT[k] for k in b_ok], "B_arms_one_seed_values_only": one}
    if not b_ok:
        out.update(readable=False, why="gate 를 넘은 B arm 이 없다 (읽지 않음)", verdict="읽지 않음",
                   prediction={"text": "gate 를 넘은 B arm 이 두 seed 모두 follows", "met": False}, refutation={"text": "두 seed 모두 pulled", "met": False})
        return out
    cls = {ARM_TEXT[k]: [results[(*k, s)][1] for s in SEEDS] for k in b_ok}
    p = all(all(c == "follows" for c in v) for v in cls.values())
    r = all(all(c == "pulled" for c in v) for v in cls.values())
    out.update(readable=True, classes=cls, prediction={"text": "gate 를 넘은 B arm 이 모두 두 seed 에서 follows", "met": bool(p)},
               refutation={"text": "gate 를 넘은 B arm 이 모두 두 seed 에서 pulled", "met": bool(r)}, verdict=verdict(p, r))
    return out


def items(speeds):
    return {"G1": bool(KT.g1_pass(speeds)), "S": bool(KT.s_pass(speeds)), "fast_mean": speeds["fast"]["real"], "fast_slope": speeds["fast"]["real_slope"],
            "id_slope": speeds["ID"]["real_slope"]}


def frozen_rows(ins, D):
    rows, R = [], {}
    for k in (0, 1, 2):
        p = FROZEN / f"eval_s{k}.npz"
        if not p.exists():
            continue
        Ls = RL.load_eval(p)
        assert np.allclose(Ls["params"], D["params"]), "different eval videos"
        A1 = RL.make_arrays(Ls, ins, first=3)
        s = RL.summarize(A1, A1, k10=12)
        R[f"s{k}"] = {"summary": s, "class": RL.classify(s), "gate": RL.gate(s), "path": str(p)}
        rows.append((f"frozen DINOv2 CLS + LeWM s{k} (stored rollout: k = 10 is frame 12)", s, RL.classify(s), RL.gate(s)))
    return rows, R


def build(k0_dir, D, runs_dir=None, frozen=True):
    ins = D["ok"]["real"]
    sD = RL.summarize(D, D, ret_frames=[RL.FIRST - 1 + k for k in RL.K], k10=12)
    rows = [("DINO-WM (rollout from frame 2)", sD, RL.classify(sD), RL.gate(sD))]
    fr_rows, fr = frozen_rows(ins, D) if frozen else ([], {})
    rows += fr_rows
    results, k6 = {}, {}
    for inp, arm in ARMS:
        for s in SEEDS:
            p = eval_path(inp, arm, s, runs=runs_dir)
            if p.exists():
                sm, cl, gt = K2.summarize_eval(p, ins)
                rows.append((f"K6 {ARM_TEXT[(inp, arm)]}_s{s}", sm, cl, gt))
                results[(inp, arm, s)] = (bool(gt["passed"]), cl)
                k6[f"{ARM_TEXT[(inp, arm)]}_s{s}"] = {"summary": sm, "class": cl, "gate": gt, "path": str(p)}
    arms = {ARM_TEXT[k]: K2.arm_result({s: results.get((*k, s)) for s in SEEDS}) for k in ARMS}
    k0 = {}
    for inp in K.INPUTS:
        j = K2.read_json(Path(k0_dir) / f"k0_K6input_{K.TAG[inp]}.json")
        k0[f"input {inp}"] = {"input": items(j["features"]["input"]["speeds"])} if j else None
    for inp, arm in ARMS:
        for s in SEEDS:
            j = K2.read_json(Path(k0_dir) / f"k0_{ck_name(inp, arm, s)}.json")
            k0[f"{ARM_TEXT[(inp, arm)]}_s{s}"] = {f: items(j["features"][f]["speeds"]) for f in ("proj", "input")} if j else None
    js = {}
    for inp, arm in ARMS:
        for s in SEEDS:
            for st in (JUDGE, 30000):
                j = K2.read_json(Path(k0_dir) / f"k0_{ck_name(inp, arm, s, st)}.json")
                if j:
                    js[j["name"]] = j
    override = {ck_name(inp, arm, s, st): str(eval_path(inp, arm, s, st, runs=runs_dir)) for inp, arm in ARMS for s in SEEDS for st in (JUDGE, 30000)}
    cmp_ = {n: KT.compare_one(j, Path(k0_dir), override, ins) for n, j in js.items() if n in override}
    counted, excluded = {}, []
    for (inp, arm, sd), v in results.items():
        c = cmp_.get(ck_name(inp, arm, sd))
        if c is not None and c["verdict"] == "pass":
            counted[(inp, arm, sd)] = v
        else:
            excluded.append({"run": f"{ARM_TEXT[(inp, arm)]}_s{sd}", "verdict": c["verdict"] if c else "no K0 readout", "why": c["why"] if c else None})
    return {"rule2": cmp_, "counted": counted, "excluded": excluded, "rows": rows, "results": results, "k6": k6, "frozen": fr, "dinowm": {"summary": sD, "class": RL.classify(sD), "gate": RL.gate(sD)}, "arms": arms,
            "k0": k0, "hyp_a": hypothesis_a(counted), "hyp_b": hypothesis_b(counted)}


def report_md(d):
    fm, yn = KT.fm, KT.yn
    L = ["# K6: DINO-WM 의 encoder (고정 DINOv2) 위의 LeHami predictor", "",
         "규칙은 `notes/lehami.md` 의 'K6' 절이다 (gate, class, arm 판정은 LH-P 그대로, 가설 H-K6a 와 H-K6b). 이 표는 `k6_report.py` 가 만든다. 판정 checkpoint 는 step 61,170 이다. "
         "입력은 고정 DINOv2 의 CLS 와 patch token 평균 (저장된 feature) 이다.", "", "## 행", "", "열의 뜻은 `report_lehami.py` 와 같다.", ""]
    L += RL.table_rows(d["rows"])
    L += ["", "## arm 의 결과 (두 seed 가 같을 때만)", "", "| arm | seed 0 | seed 1 | arm 의 결과 |", "|---|---|---|---|"]
    for k in ARMS:
        cells = [(f"gate {'통과' if d['results'][(*k, s)][0] else 'FAIL'}, {d['results'][(*k, s)][1]}" if (*k, s) in d["results"] else "-") for s in SEEDS]
        L.append(f"| {ARM_TEXT[k]} | " + " | ".join(cells) + f" | {d['arms'][ARM_TEXT[k]][1]} |")
    ha, hb = d["hyp_a"], d["hyp_b"]
    L += ["", "## 재현 (step 61,170) 과 가설에서 세는 run", "",
          "재현을 넘지 못한 run-seed 는 H-K6a, H-K6b 에서 gate 를 넘은 것으로도 넘지 못한 것으로도 세지 않는다 (덧붙임의 '재현')."]
    L += ["세지 않은 run: " + "; ".join(f"{e['run']} ({e['verdict']}{': ' + e['why'] if e['why'] else ''})" for e in d["excluded"]) + "." if d["excluded"] else "세지 않은 run: 없음."]
    L += ["", "## 가설 H-K6a", "", "| 예측 | 채운 arm | 채움 | 반박 | 채운 arm | 채움 | 읽은 결과 |", "|---|---|---|---|---|---|---|",
          f"| {ha['prediction']['text']} | {', '.join(ha['prediction']['arms_meeting']) or '-'} | {'예' if ha['prediction']['met'] else '아니오'} | {ha['refutation']['text']} | "
          f"{', '.join(ha['refutation']['arms_meeting']) or '-'} | {'예' if ha['refutation']['met'] else '아니오'} | {ha['verdict']} |", "",
          f"여덟 run 이 모두 평가되고 재현을 넘음: {'예' if ha['all_eight_evaluated'] else '아니오'} (값만). 어느 쪽에도 들지 않은 arm: {', '.join(ha['refutation']['arms_in_neither_group']) or '없음'}.", "", "## 가설 H-K6b", ""]
    if not hb["readable"]:
        L.append(f"{hb['why']}.")
    else:
        L += [f"gate 를 두 seed 모두 넘은 B arm: {', '.join(hb['B_arms_passing_gate_both_seeds'])}. class: "
              + "; ".join(f"{a} {', '.join(c)}" for a, c in hb["classes"].items()) + ".", "",
              f"예측 ({hb['prediction']['text']}): {'예' if hb['prediction']['met'] else '아니오'}. 반박 ({hb['refutation']['text']}): {'예' if hb['refutation']['met'] else '아니오'}. "
              f"읽은 결과: {hb['verdict']}."]
    if hb.get("B_arms_one_seed_values_only"):
        L += ["", "한 seed 만 gate 를 넘은 B arm (세지 않음, 값만): " + "; ".join(f"{a} seed {', '.join(f'{s} {c}' for s, c in v.items())}" for a, v in hb["B_arms_one_seed_values_only"].items()) + "."]
    L += ["", "## 규칙 2: 다시 읽은 q 와 K6 평가 file (K5 와 같은 꼴, 가설에는 쓰지 않음)", ""]
    L += KT.rule1_tables(d["rule2"], KT.VALUE_TOL) if d["rule2"] else ["K0 readout 이 없다."]
    L += ["", "## 서술: 실제 frame 의 readout (K0 의 꼴, 판정과 무관)", "",
          "G1 은 fast 평균 ≥ 4.7 이고 fast slope ≥ 0.7, S 는 ID slope ≥ 0.8 이다. input 은 projector 가 읽는 표준화한 DINOv2 feature (384), q 는 projector 출력 (96) 이다.", "",
          "| 행 | feature | fast 평균 | fast slope | ID slope | G1 | S |", "|---|---|---|---|---|---|---|"]
    for name, v in d["k0"].items():
        if v is None:
            L.append(f"| {name} | - | - | - | - | - | - |")
            continue
        for f, it in v.items():
            L.append(f"| {name} | {f} | {fm(it['fast_mean'])} | {fm(it['fast_slope'])} | {fm(it['id_slope'])} | {yn(it['G1'])} | {yn(it['S'])} |")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k0", default=str(C.RUNS / "k6_k0"))
    ap.add_argument("--runs", default=str(C.RUNS))
    ap.add_argument("--dinowm", default=str(C.ROOT / "results" / "phyworld" / "main" / "eval_step60000.npz"))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    D = MR.analyse(a.dinowm)
    d = build(a.k0, D, a.runs)
    (out / "k6_report.md").write_text(report_md(d))
    R = {"k6": d["k6"], "frozen_dinov2_lewm": d["frozen"], "dinowm": d["dinowm"], "arms": {k: {"result": None if v[0] is None else {"gate_passed": v[0][0], "class": v[0][1]}, "text": v[1]}
                                                                                          for k, v in d["arms"].items()},
         "H-K6a": d["hyp_a"], "H-K6b": d["hyp_b"], "k0": d["k0"], "rule2": d["rule2"], "excluded_from_hypotheses": d["excluded"], "counted_runs": [f"{ARM_TEXT[(i, a)]}_s{sd}" for (i, a, sd) in d["counted"]],
         "rule": "notes/lehami.md ## K6 (469110b7eee78854: the 00:12:22Z H-K6b addendum and the 00:27:33Z reproduction addendum)",
         "sha256": {f: C.sha256_of(C.HERE / f) for f in ("k6_report.py", "k6_common.py", "report_lehami.py", "k2_report.py", "k0_table.py")}}
    K.write_json(out / "k6_report.json", R)
    print(f"wrote {out}/k6_report.md and k6_report.json", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
