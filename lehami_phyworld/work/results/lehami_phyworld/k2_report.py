"""K2 report and table (notes/lehami.md, "K2: LeWM run1 의 encoder 로 시작": judgement rules 1-3, hypotheses H-K2a and H-K2b and how they are read).

  python -I results/lehami_phyworld/k2_report.py --out <dir> [--k0 runs/lehami_phyworld/k2_k0] [--value-tol 0.01] [--allow-gpu-mismatch]
-> <out>/k2_report.md and k2_report.json (full precision). CPU only, torch is not imported: run it with CUDA_VISIBLE_DEVICES= .

Inputs, all by their default places (chain_k2.sh writes them): per run k2_arm<A>_s<seed> (A, B, C; seed 0 and 1):
  train_runs/lehami_phyworld/k2_arm<A>_s<seed>/config.json            training GPU ("device"), "host", init_encoder (file, sha256, tensors)
  runs/lehami_phyworld/k2_arm<A>_s<seed>/eval_step<N>/eval_step<N>{,_cf}.npz and .json    the evaluation (eval_lehami.py), steps 30,000 and 61,170
  <--k0>/k0_K2_<A><seed>_<N>.json and .npz                            the K0 readout of that checkpoint (k0_readout.py): CLS before the projector and q
and, for the rows next to them, the LH-P evaluations runs/lehami_phyworld/arm<A>_s<seed>/eval_step61170/.

Sections
  devices    training GPU and host (config.json), evaluation GPU, K0 readout GPU and host of every checkpoint.
  rows       the report_lehami rows (gate, class) of the K2 runs at step 61,170 next to the LH-P rows of the same arm and seed.
  rule 3     K0's rule 1 on the K2 evaluation file: the q that k0_readout.py read again equals the q of the K2 evaluation (feature array within one
             float16 step on the bit patterns, the four real-frame values, r_ridge and xy_mlp R2 within --value-tol, the same GPU kind, full
             protocol, the same weights file). A checkpoint that does not pass is not read for rule 2 and its conditions count as not met.
  rule 2     encoder erased or not (K2's question): the CLS of the checkpoint at step 61,170 passes G1 (fast mean >= 4.7 and fast slope >= 0.7) and
             S (ID slope >= 0.8), K0's thresholds as point estimates: both -> "지우지 않음"; else "지움" with the items that fail. Step 30,000 is
             written as values for the course only.
  arms       gate, class and arm result as in LH-P (an arm result needs the same result in both seeds).
  hypotheses H-K2a (prediction: the CLS S misses in all three arms; refutation: it passes in two or more) and H-K2b (prediction: two or more arms
             have CLS x R2 >= 0.95 and pass S; refutation: all three arms have CLS x R2 below 0.9), read on the seed 0 checkpoints of step 61,170:
             "two or more" counts the checkpoints that passed rule 3 and meet the condition; "all three" needs all three to pass rule 3 and to meet it.
             Prediction met -> 맞음, refutation met -> 반박, else 가르지 못함. x R2 = held-out R2 (x) of the ID-fit xy_mlp on the CLS (as in K0).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

import k0_table as KT  # noqa: E402
import lh_common as C  # noqa: E402
import make_report as MR  # noqa: E402  (results/phyworld)
import report_lehami as RL  # noqa: E402

ARMS = ("A", "B", "C")
SEEDS = (0, 1)
JUDGE, TREND = 61170, 30000
X_R2_BELOW, X_R2_FROM = 0.9, 0.95
ERASE = {"none": "지우지 않음", "erased": "지움", "not_read": "읽지 않음"}


def ck_name(arm, seed, step):
    """the name of the K0 readout of a K2 checkpoint (chain_k2.sh): K2_<arm><seed>_<step>"""
    return f"K2_{arm}{seed}_{step}"


def run_dir(arm, seed):
    return C.TRAIN_RUNS / f"k2_arm{arm}_s{seed}"


def eval_path(arm, seed, step, k2=True):
    return C.RUNS / (f"k2_arm{arm}_s{seed}" if k2 else f"arm{arm}_s{seed}") / f"eval_step{step}" / f"eval_step{step}.npz"


def x_r2(j):
    """held-out R2 (x) of the ID-fit xy_mlp on the CLS of a K0 json"""
    return float(j["features"]["cls"]["xy_mlp_held_out_r2"][0])


def cls_items(j):
    sp = j["features"]["cls"]["speeds"]
    return {"G1": KT.g1_pass(sp), "S": KT.s_pass(sp)}


# ---------------------------------------------------------------- rule 2 (erased or not)

def erase_reading(items, rule3_verdict):
    """('none' | 'erased' | 'not_read', failed items) for one checkpoint at the judgement step"""
    if rule3_verdict != "pass":
        return "not_read", []
    failed = [k for k in ("G1", "S") if not items[k]]
    return ("erased" if failed else "none"), failed


# ---------------------------------------------------------------- hypotheses H-K2a, H-K2b

def hypotheses_k2(facts):
    """facts = {arm: {"rule3": verdict, "x_r2": float, "S": bool} or None} for the seed 0 checkpoints of the judgement step.
    Returns {"H-K2a": {...}, "H-K2b": {...}} with the conditions, their values and the verdict."""
    ok3 = {a: bool(f and f["rule3"] == "pass") for a, f in facts.items()}
    passed = [a for a in ARMS if ok3.get(a)]
    all3 = all(ok3.get(a) for a in ARMS)

    def meet(pred):
        return [a for a in passed if pred(facts[a])]

    s_miss = meet(lambda f: not f["S"])
    s_pass = meet(lambda f: f["S"])
    pos_ok = meet(lambda f: _ge(f["x_r2"], X_R2_FROM) and f["S"])
    pos_low = meet(lambda f: _lt(f["x_r2"], X_R2_BELOW))
    conds = {
        "H-K2a": {"prediction": {"text": "세 arm 모두 CLS 의 S 가 넘지 못함", "arms_meeting": s_miss, "met": bool(all3 and len(s_miss) == 3)},
                  "refutation": {"text": "둘 이상의 arm 에서 CLS 의 S 가 넘음", "arms_meeting": s_pass, "met": len(s_pass) >= 2}},
        "H-K2b": {"prediction": {"text": f"둘 이상의 arm 이 CLS 의 x R2 ≥ {X_R2_FROM} 이고 S 를 넘음", "arms_meeting": pos_ok, "met": len(pos_ok) >= 2},
                  "refutation": {"text": f"세 arm 모두 CLS 의 x R2 가 {X_R2_BELOW} 아래", "arms_meeting": pos_low, "met": bool(all3 and len(pos_low) == 3)}},
    }
    for h, c in conds.items():
        c["verdict"] = "맞음" if c["prediction"]["met"] and not c["refutation"]["met"] else "반박" if c["refutation"]["met"] and not c["prediction"]["met"] \
            else ("모순" if c["prediction"]["met"] and c["refutation"]["met"] else "가르지 못함")
    return {"seed": 0, "passed_rule3": passed, "all_three_passed_rule3": all3, "hypotheses": conds}


def _ge(x, thr):
    return bool(x is not None and np.isfinite(x) and x >= thr)


def _lt(x, thr):
    return bool(x is not None and np.isfinite(x) and x < thr)


# ---------------------------------------------------------------- arms (LH-P's judgement, the same in both seeds)

def arm_result(by_seed):
    """by_seed = {seed: (gate passed, class)}: the arm result needs the same result in the seeds that were read, and both seeds"""
    have = {s: v for s, v in by_seed.items() if v is not None}
    if len(have) < 2:
        return None, "seed 0 만 읽음: 값만" if have else "-"
    vals = set(have.values())
    if len(vals) == 1:
        g, c = vals.pop()
        return (g, c), f"gate {'통과' if g else '실패'}, {c}"
    return None, "두 seed 가 다름: 값만"


# ---------------------------------------------------------------- loading

def load_k0(k0_dir):
    out = {}
    for p in sorted(Path(k0_dir).glob("k0_K2_*.json")):
        j = json.loads(p.read_text())
        out[j["name"]] = j
    return out


def read_json(path):
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else None


def run_info(arm, seed):
    """config.json of a K2 run and the evaluation json of its judgement step: device columns"""
    cfg = read_json(run_dir(arm, seed) / "config.json")
    ev = read_json(eval_path(arm, seed, JUDGE).with_suffix(".json"))
    return {"config": cfg, "eval": ev}


def summarize_eval(path, ins):
    L = RL.load_eval(path)
    A = RL.make_arrays(L, ins[: len(L["params"])], first=RL.FIRST)
    s = RL.summarize(A, A)
    return s, RL.classify(s), RL.gate(s)


def build(k0_dir, ins, value_tol=KT.VALUE_TOL, allow_gpu_mismatch=False, only=None):
    """everything the report needs; `only` limits the runs ({(arm, seed)}) for tests"""
    js = load_k0(k0_dir)
    runs = [(a, s) for s in SEEDS for a in ARMS if (only is None or (a, s) in only) and (eval_path(a, s, JUDGE).exists() or ck_name(a, s, JUDGE) in js)]
    override = {ck_name(a, s, st): str(eval_path(a, s, st)) for a, s in runs for st in (JUDGE, TREND)}
    cmp_ = {n: KT.compare_one(j, Path(k0_dir), override, ins, value_tol, allow_gpu_mismatch) for n, j in js.items() if n in override}
    info = {(a, s): run_info(a, s) for a, s in runs}
    rows, results, erase, trend = [], {}, {}, {}
    for a, s in runs:
        lh = eval_path(a, s, JUDGE, k2=False)
        if lh.exists():
            rows.append((f"LH-P {a}_s{s}", *summarize_eval(lh, ins)))
        ev = eval_path(a, s, JUDGE)
        if ev.exists():
            sm, cl, gt = summarize_eval(ev, ins)
            rows.append((f"K2 {a}_s{s}", sm, cl, gt))
            results[(a, s)] = (bool(gt["passed"]), cl)
    for a, s in runs:
        n = ck_name(a, s, JUDGE)
        j = js.get(n)
        v3 = cmp_[n]["verdict"] if n in cmp_ else "not comparable"
        items = cls_items(j) if j else {"G1": False, "S": False}
        erase[(a, s)] = (*erase_reading(items, v3), items, v3)
        j30 = js.get(ck_name(a, s, TREND))
        trend[(a, s)] = {"G1": cls_items(j30)["G1"], "S": cls_items(j30)["S"], "x_r2": x_r2(j30)} if j30 else None
    facts = {a: ({"rule3": erase[(a, 0)][3], "x_r2": x_r2(js[ck_name(a, 0, JUDGE)]), "S": erase[(a, 0)][2]["S"]} if (a, 0) in erase and ck_name(a, 0, JUDGE) in js else None) for a in ARMS}
    hyp = hypotheses_k2(facts)
    arms = {a: arm_result({s: results.get((a, s)) for s in SEEDS}) for a in ARMS}
    return {"js": js, "runs": runs, "cmp": cmp_, "info": info, "rows": rows, "erase": erase, "trend": trend, "facts": facts, "hyp": hyp, "arms": arms}


# ---------------------------------------------------------------- text

def fm(x, n=3):
    return KT.fm(x, n)


def device_table(d):
    out = ["| run | 학습 GPU | 학습 host | 평가 GPU | K0 readout GPU (host) 61,170 | 시작 encoder (file sha256 앞 16 자, tensor 수) |", "|---|---|---|---|---|---|"]
    for a, s in d["runs"]:
        cfg, ev = d["info"][(a, s)]["config"], d["info"][(a, s)]["eval"]
        j = d["js"].get(ck_name(a, s, JUDGE))
        ie = (cfg or {}).get("init_encoder") or {}
        out.append(f"| K2 {a}_s{s} | {(cfg or {}).get('device', '-')} | {(cfg or {}).get('host', '-')} | {(ev or {}).get('gpu', '-')} | "
                   f"{(j['gpu'] + ' (' + j['host'] + ')') if j else '-'} | {str(ie.get('weights_sha256', '-'))[:16]}, {ie.get('encoder_tensors', '-')} |")
    return out


def report_md(d, a_):
    L = ["# K2: LeWM run1 의 encoder 로 시작한 LeHami", "",
         "규칙은 `notes/lehami.md` 의 'K2' 절이다 (판정 규칙 1-3, 가설 H-K2a 와 H-K2b, 읽는 방식과 LeHami 가 덧붙인 읽기 둘). 값은 `chain_k2.sh` 가 낸 평가 file 과 K0 readout 이고 "
         "이 표는 `k2_report.py` 가 만든다. G1 은 fast 평균 ≥ 4.7 이고 fast slope ≥ 0.7, S 는 ID slope ≥ 0.8 (K0 의 문턱, 점 추정) 이다. 판정 checkpoint 는 step 61,170 이다.", "",
         "## 장치", ""] + device_table(d)
    L += ["", "## K2 의 행 (LH-P 의 행과 나란히)", "", "LH-P 의 행은 같은 arm 과 seed 의 `runs/lehami_phyworld/arm<A>_s<seed>/eval_step61170` 이다. 열의 뜻은 `report_lehami.py` 와 같다.", ""]
    L += RL.table_rows(d["rows"]) if d["rows"] else ["평가 file 이 없다."]
    L += ["", "## 값: checkpoint × feature (K0 의 꼴)", "",
          "x R2, y R2 는 ID fit video 의 held-out video 에서 잰 xy_mlp 의 R2, r R2 는 r_ridge 의 R2 이다. q 는 projector 출력 (96 차원), CLS 는 projector 앞의 encoder 출력 (192 차원) 이다. "
          "속도는 실제 frame 의 cross-fit 읽기 (frame 4-12 의 평균) 이다. 이름의 `K2_<arm><seed>_<step>` 은 K0 readout 의 이름이다.", ""]
    L += KT.values_table(d["js"]) if d["js"] else ["K0 readout 이 없다."]
    L += ["", "## 규칙 3: 다시 읽은 q 와 K2 평가 file 의 저장값 (K0 의 규칙 1)", ""]
    if d["cmp"]:
        L += KT.rule1_tables(d["cmp"], a_.value_tol)
    else:
        L += ["K0 readout 이 없다."]
    L += ["", "## 규칙 2: encoder 의 지움", "",
          "step 61,170 의 CLS 가 G1 과 S 를 모두 넘으면 '지우지 않음', 하나라도 넘지 못하면 '지움' 이고 넘지 못한 항목을 적는다. 규칙 3 을 넘지 못한 checkpoint 는 읽지 않는다. "
          "step 30,000 의 값은 흐름으로만 적는다. arm 의 결론으로 적으려면 두 seed 가 같아야 한다.", "",
          "| run | 규칙 3 | CLS G1 | CLS S | CLS x R2 | 읽기 (61,170) | CLS G1, S, x R2 (30,000, 흐름) |", "|---|---|---|---|---|---|---|"]
    for a, s in d["runs"]:
        kind, failed, items, v3 = d["erase"][(a, s)]
        j = d["js"].get(ck_name(a, s, JUDGE))
        tr = d["trend"][(a, s)]
        trend = "-" if tr is None else f"{KT.yn(tr['G1'])}, {KT.yn(tr['S'])}, {fm(tr['x_r2'])}"
        L.append(f"| K2 {a}_s{s} | {v3} | {KT.yn(items['G1']) if j else '-'} | {KT.yn(items['S']) if j else '-'} | {fm(x_r2(j)) if j else '-'} | "
                 f"{ERASE[kind]}{' (넘지 못한 항목: ' + ', '.join(failed) + ')' if failed else ''} | {trend} |")
    L += ["", "## gate, class, arm 의 결과 (LH-P 의 규칙)", "", "| arm | " + " | ".join(f"seed {s}" for s in SEEDS) + " | arm 의 결과 |", "|---|" + "---|" * (len(SEEDS) + 1)]
    for a in ARMS:
        cells = []
        for s in SEEDS:
            r = None
            for name, sm, cl, gt in d["rows"]:
                if name == f"K2 {a}_s{s}":
                    r = f"gate {'통과' if gt['passed'] else 'FAIL'}, {cl}"
            cells.append(r or "-")
        L.append(f"| {a} | " + " | ".join(cells) + f" | {d['arms'][a][1]} |")
    h = d["hyp"]
    L += ["", "## 가설 H-K2a, H-K2b", "",
          "seed 0 의 세 checkpoint (step 61,170) 로 읽는다. 예측 조건을 채우면 맞음, 반박 조건을 채우면 반박, 그 밖은 가르지 못함이다. '둘 이상의 arm' 은 규칙 3 을 넘은 checkpoint 가운데 조건을 채운 것이 둘 이상일 때, "
          "'세 arm 모두' 는 셋이 모두 규칙 3 을 넘고 모두 조건을 채울 때 채운 것이다. 규칙 3 을 넘지 못한 checkpoint 가 들어간 조건은 채우지 못한 것으로 센다.", "",
          "| arm (seed 0) | 규칙 3 | CLS x R2 | CLS S |", "|---|---|---|---|"]
    for a in ARMS:
        f = d["facts"][a]
        L.append(f"| {a} | {f['rule3'] if f else '읽지 않음'} | {fm(f['x_r2']) if f else '-'} | {KT.yn(f['S']) if f else '-'} |")
    L += ["", f"규칙 3 을 넘은 arm: {', '.join(h['passed_rule3']) or '없음'}.", "", "| 가설 | 예측 | 채운 arm | 예측을 채움 | 반박 | 채운 arm | 반박을 채움 | 읽은 결과 |", "|---|---|---|---|---|---|---|---|"]
    for name, c in h["hypotheses"].items():
        p, r = c["prediction"], c["refutation"]
        L.append(f"| {name} | {p['text']} | {', '.join(p['arms_meeting']) or '-'} | {'예' if p['met'] else '아니오'} | {r['text']} | {', '.join(r['arms_meeting']) or '-'} | "
                 f"{'예' if r['met'] else '아니오'} | {c['verdict']} |")
    L += ["", "## 설정", "", f"- 규칙 3 의 한도: 실제 frame 값 넷, r_ridge 와 xy_mlp 의 held-out R2 는 {a_.value_tol:g}, feature array 는 float16 {KT.F16_STEPS} 칸 (bit pattern), GPU 종류가 같음, full protocol.",
          f"- DINO-WM 의 실제 frame mask: `{a_.dinowm}`.", "- K0 readout 의 json 에 있는 `stored_evaluation` 은 같은 arm 과 seed 의 LH-P 평가를 가리킨다 (k0_readout.py 의 기본 경로). 이 표의 규칙 3 은 K2 의 평가 file 을 저장값으로 쓴다.", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k0", default=str(C.RUNS / "k2_k0"))
    ap.add_argument("--value-tol", type=float, default=KT.VALUE_TOL)
    ap.add_argument("--allow-gpu-mismatch", action="store_true")
    ap.add_argument("--dinowm", default=str(C.ROOT / "results" / "phyworld" / "main" / "eval_step60000.npz"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ins = MR.analyse(a.dinowm)["ok"]["real"]
    d = build(a.k0, ins, a.value_tol, a.allow_gpu_mismatch)
    md = report_md(d, a)
    (out / "k2_report.md").write_text(md)
    R = {"thresholds": {"G1_fast_mean": KT.G1_FAST_MEAN, "G1_fast_slope": KT.G1_FAST_SLOPE, "S_id_slope": KT.S_ID_SLOPE, "x_r2_below": X_R2_BELOW, "x_r2_from": X_R2_FROM},
         "rule3_limits": {"value_tol": a.value_tol, "float16_steps": KT.F16_STEPS, "allow_gpu_mismatch": a.allow_gpu_mismatch},
         "rule3": d["cmp"], "erase": {f"{ar}{s}": {"reading": ERASE[v[0]], "failed": v[1], "items": v[2], "rule3": v[3]} for (ar, s), v in d["erase"].items()},
         "trend_30000": {f"{ar}{s}": v for (ar, s), v in d["trend"].items()}, "hypotheses": d["hyp"],
         "arms": {ar: {"result": (None if v[0] is None else {"gate_passed": v[0][0], "class": v[0][1]}), "text": v[1]} for ar, v in d["arms"].items()},
         "k0": {n: {"features": {f: j["features"][f] for f in KT.FEATS}, "gpu": j["gpu"], "host": j["host"], "protocol": j["protocol"]} for n, j in d["js"].items()},
         "sha256": {"k2_report.py": C.sha256_of(Path(__file__)), "k0_table.py": C.sha256_of(C.HERE / "k0_table.py"), "report_lehami.py": C.sha256_of(C.HERE / "report_lehami.py")}}
    (out / "k2_report.json").write_text(json.dumps(R, indent=1, default=float))
    print(md)


if __name__ == "__main__":
    main()
