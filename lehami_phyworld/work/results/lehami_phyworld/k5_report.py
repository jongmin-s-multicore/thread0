"""K5 report and table (notes/lehami.md, "K5: LeWM run1 의 encoder 를 고정하고 LeHami predictor 만 학습": judgement rules 1-3, hypotheses H-K5a and H-K5b).

  python -I results/lehami_phyworld/k5_report.py --out <dir> [--k0 runs/lehami_phyworld/k5_k0] [--value-tol 0.01] [--allow-gpu-mismatch] [--boot 10000]
-> <out>/k5_report.md and k5_report.json (full precision). CPU only, torch is not imported: run it with CUDA_VISIBLE_DEVICES= .

Inputs by their default places (chain_k5.sh writes them): per run k5_arm<A>_s<seed> (A, B, C; seed 0 and 1)
  train_runs/lehami_phyworld/k5_arm<A>_s<seed>/config.json            training GPU, host, init_encoder, freeze_encoder
  runs/lehami_phyworld/k5_arm<A>_s<seed>/frozen_check.json            the frozen-encoder check of the chain
  runs/lehami_phyworld/k5_arm<A>_s<seed>/eval_step<N>/eval_step<N>{,_cf}.npz and .json    the evaluation (eval_lehami.py), steps 30,000 and 61,170
  <--k0>/k0_K5_<A><seed>_<N>.json and .npz                            the K0 readout (k0_readout.py): CLS before the projector and q
and, for the rows next to them, the LH-P and K2 evaluations of the same arm and seed (step 61,170) when they exist.

Rules (K5 numbering)
  rule 1     gate, class and arm result as in LH-P (an arm result needs the same result in both seeds), on the K5 evaluation of step 61,170.
  rule 2     reproduction: K0's rule 1 on the K5 evaluation file (k0_table.compare_one with the K5 file as the stored evaluation; the same limits
             as K2's rule 3). A checkpoint that does not pass is not read for rule 3 and the hypotheses count its conditions as not met.
  rule 3     place of a failure, for a checkpoint of step 61,170 that does not pass the gate: "projector·q 쪽" when the q readout of K0 misses G1
             (fast mean >= 4.7 and fast slope >= 0.7) or S (ID slope >= 0.8); "predictor 쪽" when the q readout passes both and the one step misses
             gate 2; otherwise "가를 수 없음" (q passes and gate 2 passes but gate 1 misses). The CLS items (G1, S) are written next to it: with the
             encoder fixed they are run1's.
  H-K5a      seed 0, step 61,170. Prediction: two or more arms pass gate 1 and gate 2. Refutation: all three arms miss gate 2. Counted as K2's
             hypotheses: only checkpoints that pass rule 2; "all three" needs all three to pass rule 2.
  H-K5b      read only when A and B pass the gate in both seeds (and rule 2): the video-level paired bootstrap of the fast one step B - A
             (report_runs.boot, 10,000 resamples, seed 0, 95 %), per seed. Prediction: both seeds' intervals above 0. Refutation: both below 0.
             Otherwise, or when not readable, 가르지 못함.
  Prediction met -> 맞음, refutation met -> 반박, both -> 모순, else 가르지 못함.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

import k0_table as KT  # noqa: E402
import k2_report as K2  # noqa: E402  (arm_result, x_r2, cls_items, read_json: unchanged)
import lh_common as C  # noqa: E402
import make_report as MR  # noqa: E402  (results/phyworld)
import report_lehami as RL  # noqa: E402
import report_runs as RR  # noqa: E402  (le-wm-phyworld/phyworld)

ARMS, SEEDS = K2.ARMS, K2.SEEDS
JUDGE, TREND = K2.JUDGE, K2.TREND
PLACE_Q, PLACE_P, PLACE_U, PLACE_OK, PLACE_NR = "projector·q 쪽", "predictor 쪽", "가를 수 없음", "gate 통과", "읽지 않음"


def ck_name(arm, seed, step):
    """the name of the K0 readout of a K5 checkpoint (chain_k5.sh): K5_<arm><seed>_<step>"""
    return f"K5_{arm}{seed}_{step}"


def run_dir(arm, seed):
    return C.TRAIN_RUNS / f"k5_arm{arm}_s{seed}"


def log_dir(arm, seed):
    return C.RUNS / f"k5_arm{arm}_s{seed}"


def eval_path(arm, seed, step, kind="k5"):
    pre = {"k5": "k5_", "k2": "k2_", "lhp": ""}[kind]
    return C.RUNS / f"{pre}arm{arm}_s{seed}" / f"eval_step{step}" / f"eval_step{step}.npz"


def q_items(j):
    sp = j["features"]["proj"]["speeds"]
    return {"G1": KT.g1_pass(sp), "S": KT.s_pass(sp)}


def place(gate, rule2, q):
    """rule 3 for one checkpoint: (place, failed q items)"""
    if gate is None:
        return "-", []
    if gate["passed"]:
        return PLACE_OK, []
    if rule2 != "pass":
        return PLACE_NR, []
    failed = [k for k in ("G1", "S") if not q[k]]
    if failed:
        return PLACE_Q, failed
    if not gate["id_one_step"]:
        return PLACE_P, []
    return PLACE_U, []


def verdict(pred, refu):
    return "맞음" if pred and not refu else "반박" if refu and not pred else ("모순" if pred and refu else "가르지 못함")


def hypothesis_a(facts):
    """facts = {arm: {"rule2": verdict, "gate": gate dict} or None} for seed 0, step 61,170"""
    ok2 = {a: bool(f and f["rule2"] == "pass" and f["gate"] is not None) for a, f in facts.items()}
    passed = [a for a in ARMS if ok2.get(a)]
    all3 = all(ok2.get(a) for a in ARMS)
    both = [a for a in passed if facts[a]["gate"]["real_frame_readout"] and facts[a]["gate"]["id_one_step"]]
    miss2 = [a for a in passed if not facts[a]["gate"]["id_one_step"]]
    p = {"text": "둘 이상의 arm 이 gate 1 과 gate 2 를 모두 넘음", "arms_meeting": both, "met": len(both) >= 2}
    r = {"text": "세 arm 모두 gate 2 를 넘지 못함", "arms_meeting": miss2, "met": bool(all3 and len(miss2) == 3)}
    return {"seed": 0, "passed_rule2": passed, "all_three_passed_rule2": all3, "prediction": p, "refutation": r, "verdict": verdict(p["met"], r["met"])}


def hypothesis_b(gate_ok, boots):
    """gate_ok = {(arm, seed): bool (gate passed and rule 2 passed)}; boots = {seed: boot dict of B - A or None}"""
    readable = all(gate_ok.get((a, s)) for a in ("A", "B") for s in SEEDS)
    out = {"readable": readable, "why": None if readable else "A 와 B 가 두 seed 모두에서 gate 를 넘고 규칙 2 를 넘어야 읽는다", "B_minus_A": {str(s): boots.get(s) for s in SEEDS}}
    if not readable or any(boots.get(s) is None for s in SEEDS):
        out.update(prediction={"text": "두 seed 모두 B − A 의 구간이 0 위", "met": False}, refutation={"text": "두 seed 모두 구간이 0 아래", "met": False}, verdict="가르지 못함")
        return out
    p = all(boots[s]["lo"] > 0 for s in SEEDS)
    r = all(boots[s]["hi"] < 0 for s in SEEDS)
    out.update(prediction={"text": "두 seed 모두 B − A 의 구간이 0 위", "met": bool(p)}, refutation={"text": "두 seed 모두 구간이 0 아래", "met": bool(r)}, verdict=verdict(p, r))
    return out


def load_k0(k0_dir):
    out = {}
    for p in sorted(Path(k0_dir).glob("k0_K5_*.json")):
        j = json.loads(p.read_text())
        out[j["name"]] = j
    return out


def eval_arrays(path, ins):
    L = RL.load_eval(path)
    return RL.make_arrays(L, ins[: len(L["params"])], first=RL.FIRST)


def build(k0_dir, ins, value_tol=KT.VALUE_TOL, allow_gpu_mismatch=False, boot=10000, only=None):
    js = load_k0(k0_dir)
    runs = [(a, s) for s in SEEDS for a in ARMS if (only is None or (a, s) in only) and (eval_path(a, s, JUDGE).exists() or ck_name(a, s, JUDGE) in js)]
    override = {ck_name(a, s, st): str(eval_path(a, s, st)) for a, s in runs for st in (JUDGE, TREND)}
    cmp_ = {n: KT.compare_one(j, Path(k0_dir), override, ins, value_tol, allow_gpu_mismatch) for n, j in js.items() if n in override}
    rows, results, gates, fast, info = [], {}, {}, {}, {}
    for a, s in runs:
        info[(a, s)] = {"config": K2.read_json(run_dir(a, s) / "config.json"), "eval": K2.read_json(eval_path(a, s, JUDGE).with_suffix(".json")),
                        "frozen": K2.read_json(log_dir(a, s) / "frozen_check.json")}
        for kind, label in (("lhp", "LH-P"), ("k2", "K2")):
            p = eval_path(a, s, JUDGE, kind)
            if p.exists():
                rows.append((f"{label} {a}_s{s}", *K2.summarize_eval(p, ins)))
        ev = eval_path(a, s, JUDGE)
        if ev.exists():
            A = eval_arrays(ev, ins)
            sm = RL.summarize(A, A)
            cl, gt = RL.classify(sm), RL.gate(sm)
            rows.append((f"K5 {a}_s{s}", sm, cl, gt))
            results[(a, s)], gates[(a, s)], fast[(a, s)] = (bool(gt["passed"]), cl), gt, RL.fast_values(A)
    places, trend = {}, {}
    for a, s in runs:
        n = ck_name(a, s, JUDGE)
        j = js.get(n)
        v2 = cmp_[n]["verdict"] if n in cmp_ else "not comparable"
        q = q_items(j) if j else {"G1": False, "S": False}
        cls = K2.cls_items(j) if j else {"G1": False, "S": False}
        pl, failed = place(gates.get((a, s)), v2, q)
        places[(a, s)] = {"rule2": v2, "q": q, "cls": cls, "place": pl, "q_failed": failed, "gate": gates.get((a, s))}
        j30 = js.get(ck_name(a, s, TREND))
        trend[(a, s)] = {"q": q_items(j30), "cls": K2.cls_items(j30)} if j30 else None
    facts = {a: ({"rule2": places[(a, 0)]["rule2"], "gate": gates.get((a, 0))} if (a, 0) in places else None) for a in ARMS}
    ha = hypothesis_a(facts)
    gate_ok = {k: bool(gates.get(k) and gates[k]["passed"] and places.get(k, {}).get("rule2") == "pass") for k in runs}
    boots = {s: (RR.boot(fast[("B", s)], fast[("A", s)], n=boot) if ("A", s) in fast and ("B", s) in fast else None) for s in SEEDS}
    hb = hypothesis_b(gate_ok, boots)
    arms = {a: K2.arm_result({s: results.get((a, s)) for s in SEEDS}) for a in ARMS}
    return {"js": js, "runs": runs, "cmp": cmp_, "info": info, "rows": rows, "places": places, "trend": trend, "hyp_a": ha, "hyp_b": hb, "arms": arms}


def fm(x, n=3):
    return KT.fm(x, n)


def report_md(d, a_):
    L = ["# K5: LeWM run1 의 encoder 를 고정한 LeHami", "",
         "규칙은 `notes/lehami.md` 의 'K5' 절이다 (판정 규칙 1-3, 가설 H-K5a 와 H-K5b). 값은 `chain_k5.sh` 가 낸 평가 file 과 K0 readout 이고 이 표는 `k5_report.py` 가 만든다. "
         "G1 은 fast 평균 ≥ 4.7 이고 fast slope ≥ 0.7, S 는 ID slope ≥ 0.8 (K0 의 문턱, 점 추정) 이다. 판정 checkpoint 는 step 61,170 이다.", "", "## 장치와 고정 확인", "",
         "| run | 학습 GPU | 학습 host | 평가 GPU | K0 readout GPU (host) 61,170 | 고정 확인 (모든 checkpoint 의 encoder = run1) |", "|---|---|---|---|---|---|"]
    for a, s in d["runs"]:
        i = d["info"][(a, s)]
        cfg, ev, fz = i["config"] or {}, i["eval"] or {}, i["frozen"]
        j = d["js"].get(ck_name(a, s, JUDGE))
        L.append(f"| K5 {a}_s{s} | {cfg.get('device', '-')} | {cfg.get('host', '-')} | {ev.get('gpu', '-')} | {(j['gpu'] + ' (' + j['host'] + ')') if j else '-'} | "
                 f"{'-' if fz is None else ('통과' if fz.get('passed') else 'FAIL')} |")
    L += ["", "## K5 의 행 (같은 arm 과 seed 의 LH-P, K2 행과 나란히)", "", "열의 뜻은 `report_lehami.py` 와 같다.", ""]
    L += RL.table_rows(d["rows"]) if d["rows"] else ["평가 file 이 없다."]
    L += ["", "## 값: checkpoint × feature (K0 의 꼴)", "", "q 는 projector 출력 (96 차원), CLS 는 projector 앞의 encoder 출력 (192 차원, 고정이므로 run1 의 CLS) 이다.", ""]
    L += KT.values_table(d["js"]) if d["js"] else ["K0 readout 이 없다."]
    L += ["", "## 규칙 2: 다시 읽은 q 와 K5 평가 file 의 저장값 (K0 의 규칙 1)", ""]
    L += KT.rule1_tables(d["cmp"], a_.value_tol) if d["cmp"] else ["K0 readout 이 없다."]
    L += ["", "## 규칙 3: 실패의 자리 (step 61,170)", "",
          "gate 를 넘지 못한 checkpoint 에서, q readout 이 G1 이나 S 를 넘지 못하면 'projector·q 쪽', q readout 은 넘는데 one step 이 gate 2 를 넘지 못하면 'predictor 쪽' 이다. "
          "규칙 2 를 넘지 못한 checkpoint 는 읽지 않는다. CLS 의 G1, S 는 고정된 run1 encoder 의 값이다.", "",
          "| run | 규칙 2 | gate (1, 2) | q G1 | q S | CLS G1 | CLS S | 자리 | q, CLS (30,000, 흐름) |", "|---|---|---|---|---|---|---|---|---|"]
    for a, s in d["runs"]:
        p = d["places"][(a, s)]
        g = p["gate"]
        gtxt = "-" if g is None else f"{KT.yn(g['real_frame_readout'])}, {KT.yn(g['id_one_step'])}"
        tr = d["trend"][(a, s)]
        ttxt = "-" if tr is None else f"q {KT.yn(tr['q']['G1'])}/{KT.yn(tr['q']['S'])}, CLS {KT.yn(tr['cls']['G1'])}/{KT.yn(tr['cls']['S'])}"
        L.append(f"| K5 {a}_s{s} | {p['rule2']} | {gtxt} | {KT.yn(p['q']['G1'])} | {KT.yn(p['q']['S'])} | {KT.yn(p['cls']['G1'])} | {KT.yn(p['cls']['S'])} | "
                 f"{p['place']}{' (' + ', '.join(p['q_failed']) + ')' if p['q_failed'] else ''} | {ttxt} |")
    L += ["", "## 규칙 1: gate, class, arm 의 결과 (LH-P 의 규칙)", "", "| arm | " + " | ".join(f"seed {s}" for s in SEEDS) + " | arm 의 결과 |", "|---|" + "---|" * (len(SEEDS) + 1)]
    for a in ARMS:
        cells = []
        for s in SEEDS:
            r = next((f"gate {'통과' if gt['passed'] else 'FAIL'}, {cl}" for name, sm, cl, gt in d["rows"] if name == f"K5 {a}_s{s}"), "-")
            cells.append(r)
        L.append(f"| {a} | " + " | ".join(cells) + f" | {d['arms'][a][1]} |")
    ha, hb = d["hyp_a"], d["hyp_b"]
    L += ["", "## 가설 H-K5a", "", f"seed 0, step 61,170. 규칙 2 를 넘은 arm: {', '.join(ha['passed_rule2']) or '없음'}.", "",
          "| 예측 | 채운 arm | 채움 | 반박 | 채운 arm | 채움 | 읽은 결과 |", "|---|---|---|---|---|---|---|",
          f"| {ha['prediction']['text']} | {', '.join(ha['prediction']['arms_meeting']) or '-'} | {'예' if ha['prediction']['met'] else '아니오'} | {ha['refutation']['text']} | "
          f"{', '.join(ha['refutation']['arms_meeting']) or '-'} | {'예' if ha['refutation']['met'] else '아니오'} | {ha['verdict']} |",
          "", "## 가설 H-K5b", "", "fast one step 의 B − A, video 단위 paired bootstrap (10,000 번, seed 0, 95 %)." + ("" if hb["readable"] else f" {hb['why']}."), "",
          "| seed | B − A | 95 % 구간 | video |", "|---|---|---|---|"]
    for s, b in hb["B_minus_A"].items():
        L.append(f"| {s} | {fm(b['diff']) if b else '-'} | {('[' + fm(b['lo']) + ', ' + fm(b['hi']) + ']') if b else '-'} | {b['videos'] if b else '-'} |")
    L += ["", f"예측 ({hb['prediction']['text']}): {'예' if hb['prediction']['met'] else '아니오'}. 반박 ({hb['refutation']['text']}): {'예' if hb['refutation']['met'] else '아니오'}. "
          f"읽은 결과: {hb['verdict']}.", "", "## 설정", "",
          f"- 규칙 2 의 한도: 실제 frame 값 넷, r_ridge 와 xy_mlp 의 held-out R2 는 {a_.value_tol:g}, feature array 는 float16 {KT.F16_STEPS} 칸 (bit pattern), GPU 종류가 같음, full protocol.",
          f"- DINO-WM 의 실제 frame mask: `{a_.dinowm}`.", "- K0 readout 의 json 에 있는 `stored_evaluation` 은 같은 arm 과 seed 의 LH-P 평가를 가리킨다 (k0_readout.py 의 기본 경로). 이 표의 규칙 2 는 K5 의 평가 file 을 저장값으로 쓴다.", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k0", default=str(C.RUNS / "k5_k0"))
    ap.add_argument("--value-tol", type=float, default=KT.VALUE_TOL)
    ap.add_argument("--allow-gpu-mismatch", action="store_true")
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--dinowm", default=str(C.ROOT / "results" / "phyworld" / "main" / "eval_step60000.npz"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ins = MR.analyse(a.dinowm)["ok"]["real"]
    d = build(a.k0, ins, a.value_tol, a.allow_gpu_mismatch, a.boot)
    md = report_md(d, a)
    (out / "k5_report.md").write_text(md)
    R = {"thresholds": {"G1_fast_mean": KT.G1_FAST_MEAN, "G1_fast_slope": KT.G1_FAST_SLOPE, "S_id_slope": KT.S_ID_SLOPE},
         "rule2_limits": {"value_tol": a.value_tol, "float16_steps": KT.F16_STEPS, "allow_gpu_mismatch": a.allow_gpu_mismatch},
         "rule2": d["cmp"], "rule3": {f"{ar}{s}": v for (ar, s), v in d["places"].items()}, "trend_30000": {f"{ar}{s}": v for (ar, s), v in d["trend"].items()},
         "H-K5a": d["hyp_a"], "H-K5b": d["hyp_b"], "frozen_check": {f"{ar}{s}": (i["frozen"] or {}).get("passed") for (ar, s), i in d["info"].items()},
         "arms": {ar: {"result": (None if v[0] is None else {"gate_passed": v[0][0], "class": v[0][1]}), "text": v[1]} for ar, v in d["arms"].items()},
         "k0": {n: {"features": {f: j["features"][f] for f in KT.FEATS}, "gpu": j["gpu"], "host": j["host"], "protocol": j["protocol"]} for n, j in d["js"].items()},
         "bootstrap": {"resamples": a.boot, "seed": 0, "function": "report_runs.boot"},
         "sha256": {"k5_report.py": C.sha256_of(Path(__file__)), "k2_report.py": C.sha256_of(C.HERE / "k2_report.py"), "k0_table.py": C.sha256_of(C.HERE / "k0_table.py"),
                    "report_lehami.py": C.sha256_of(C.HERE / "report_lehami.py")}}
    (out / "k5_report.json").write_text(json.dumps(R, indent=1, default=float))
    print(md)


if __name__ == "__main__":
    main()
