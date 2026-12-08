"""K6 projector arms: the report with two seeds (design results/lab/design/20261203_k6_projector/design.md 4, 5, 10.2, 11, 12 (4425a6af); Coder 2026-12-03).
CPU, le-wm env: CUDA_VISIBLE_DEVICES= ... Values and marks to files only; nothing but the paths is printed.

Inputs: per arm X (REF, NP, NS, RP, LP) and seed s (0, 1): runs/k6_projector/kp_<X>_s<s>/eval_step61170/eval_step61170{,_cf}.npz (kp_eval.py) and
  train_runs/k6_projector/kp_<X>_s<s>/ (config.json, kp_done.json; DIVERGED = stopped twice with a non-finite loss, kp_chain.sh). The inside mask of the eval
  videos is k6_report's (make_report.analyse of results/phyworld/main/eval_step60000.npz, ok real). Stored K6 mean-B evaluations for V-repro:
  runs/lehami_phyworld/k6_mean_armB_s<s>/eval_step61170/eval_step61170.npz. Part 0 (narrative): runs/k6_projector/part0/part0_values.json when present.
Per run (report_lehami's functions, unchanged, as k2_report.summarize_eval): summarize, gate, classify.
  S = gate's id_one_step (ID one step mean in [2.30, 2.70] and ID slope >= 0.8); no readable-video rule (11.2): the videos with a value are written.
  class = classify (pulled / follows / between). A diverged run: S fails, class "학습 발산" (11.3).
d_s(X) = report_runs.boot(fast one-step video values of X, of REF of the seed; 10,000, seed 0): diff, lo, hi (95 %); none when no fast video has a
  value in both (then the seed is 같다 never, 나빠진다 only when S fails).
tau = max(0.3, 2 N_ref), N_ref = |fast one step mean of REF s0 - of REF s1| (10.2).
State of X: 같다 = in both seeds S and lo >= -tau and hi <= tau; 나빠진다 = in both seeds S fails or (diff <= -tau and hi < 0); else 가르지 못함.
Marks (12): V-ref (both REF pass S, neither diverged) failing -> every mark 판정하지 않음.
  H-proj   NP 나빠진다 -> 참; NP 같다 -> 거짓; else 가르지 못함
  H-learn  RP 같다 -> 거짓; RP 나빠진다 and NS 같다 -> 참 ("projector 의 학습이 몫이다"); RP 나빠진다 and NS 나빠진다 -> 가르지 못함 with "RP 의 결과에 SIGReg 의
           몫이 섞인다"; else 가르지 못함
  H-sig    NS 나빠진다 -> 참; NS 같다 -> 거짓; else 가르지 못함
  H-lin-proj  LP 같다 -> 참; LP 나빠진다 -> 거짓; else 가르지 못함
Checks (narrative): V-repro per seed (REF's fast and ID one step means within 0.02 of the stored K6 mean-B of the seed, when every REF config and eval ran on
  the stored run's GPU kind); V-frozen (RP's kp_done.json); the GPU names of every run (config) and evaluation (_kp.json).
Outputs (never overwritten): <out>/kp_values.json, kp_tables.md.
usage: CUDA_VISIBLE_DEVICES= le-wm/.venv/bin/python -I results/k6_projector/kp_report.py [--out runs/k6_projector/report] [--boot 10000]
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import kp_models as KM  # noqa: E402

K, C = KM.K, KM.C
import report_lehami as RL  # noqa: E402
import make_report as MR  # noqa: E402

RR = RL.RR
SEEDS, JUDGE, REPRO_TOL = (0, 1), 61170, 0.02
SAME, WORSE, UNDET, NOTJUDGED, TRUE, FALSE = "같다", "나빠진다", "가르지 못함", "판정하지 않음", "참", "거짓"
DIV = "학습 발산"
SIG_MIX = "RP 의 결과에 SIGReg 의 몫이 섞인다"
LEARN_TRUE = "projector 의 학습이 몫이다"


def read(path, ins):
    """summary, gate, class, the fast one-step video values, and the videos with a value per group"""
    L = RL.load_eval(path)
    A = RL.make_arrays(L, ins[: len(L["params"])], first=RL.FIRST)
    s = RL.summarize(A, A)
    cnt = {}
    for g, b in (("ID", "id"), ("fast", "fast")):
        m = (A["rc"] == "id") & (A["vc"] == b)
        v = MR.per_video(A["vx"]["onestep"], RL.ONE)[m]
        cnt[g] = {"videos": int(m.sum()), "with_value": int(np.isfinite(v).sum())}
    return {"summary": s, "gate": RL.gate(s), "class": RL.classify(s), "fast": RL.fast_values(A), "counts": cnt}


def tau_of(ref_fast_means):
    """ref_fast_means {0: m0, 1: m1} -> (N_ref, tau)"""
    n = abs(float(ref_fast_means[0]) - float(ref_fast_means[1]))
    return n, max(0.3, 2 * n)


def seed_same(S, d, tau):
    return bool(S and d is not None and d["lo"] >= -tau and d["hi"] <= tau)


def seed_worse(S, d, tau):
    return bool((not S) or (d is not None and d["diff"] <= -tau and d["hi"] < 0))


def state(per_seed, tau):
    """per_seed {seed: (S, d or None)}; both seeds needed"""
    if any(s not in per_seed for s in SEEDS):
        return UNDET
    if all(seed_same(*per_seed[s], tau) for s in SEEDS):
        return SAME
    if all(seed_worse(*per_seed[s], tau) for s in SEEDS):
        return WORSE
    return UNDET


def hypotheses(st, vref_ok):
    """st {arm: state}; -> {H: {mark, why?}}"""
    if not vref_ok:
        return {h: {"mark": NOTJUDGED, "why": "V-ref 실패: 같은 card 의 기준이 범위 안을 넘지 못함"} for h in ("H-proj", "H-learn", "H-sig", "H-lin-proj")}
    two = lambda x, t, f: {"mark": t} if x == WORSE else ({"mark": f} if x == SAME else {"mark": UNDET})  # noqa: E731
    out = {"H-proj": two(st["NP"], TRUE, FALSE), "H-sig": two(st["NS"], TRUE, FALSE)}
    lp = st["LP"]
    out["H-lin-proj"] = {"mark": TRUE} if lp == SAME else ({"mark": FALSE} if lp == WORSE else {"mark": UNDET})
    rp, ns = st["RP"], st["NS"]
    if rp == SAME:
        out["H-learn"] = {"mark": FALSE}
    elif rp == WORSE and ns == SAME:
        out["H-learn"] = {"mark": TRUE, "sentence": LEARN_TRUE}
    elif rp == WORSE and ns == WORSE:
        out["H-learn"] = {"mark": UNDET, "why": SIG_MIX}
    else:
        out["H-learn"] = {"mark": UNDET, "why": f"RP {rp}, NS {ns}"}
    return out


def gpu_kind(name):
    return (name or "").replace("NVIDIA ", "").strip()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(C.ROOT / "runs" / "k6_projector" / "report"))
    ap.add_argument("--runs", default=str(C.ROOT / "runs" / "k6_projector"))
    ap.add_argument("--train-runs", default=str(C.ROOT / "train_runs" / "k6_projector"))
    ap.add_argument("--k6-runs", default=str(C.RUNS))
    ap.add_argument("--k6-train-runs", default=str(C.TRAIN_RUNS))
    ap.add_argument("--dinowm", default=str(C.ROOT / "results" / "phyworld" / "main" / "eval_step60000.npz"))
    ap.add_argument("--part0", default=str(C.ROOT / "runs" / "k6_projector" / "part0" / "part0_values.json"))
    ap.add_argument("--boot", type=int, default=10000)
    a = ap.parse_args(argv)
    out = Path(a.out)
    for f in ("kp_values.json", "kp_tables.md"):
        if (out / f).exists():
            raise SystemExit(f"{out / f} exists: never overwritten")
    ins = MR.analyse(a.dinowm)["ok"]["real"]
    runs, tr = Path(a.runs), Path(a.train_runs)
    R, info = {}, {}
    for X in KM.ARMS:
        for s in SEEDS:
            name = f"kp_{X}_s{s}"
            rd = tr / name
            cfg = json.loads((rd / "config.json").read_text()) if (rd / "config.json").exists() else {}
            kpj = runs / name / f"eval_step{JUDGE}" / f"eval_step{JUDGE}_kp.json"
            info[name] = {"train_gpu": cfg.get("device"), "eval_gpu": json.loads(kpj.read_text())["gpu"] if kpj.exists() else None,
                          "kp_done": json.loads((rd / "kp_done.json").read_text()) if (rd / "kp_done.json").exists() else None}
            if (rd / "DIVERGED").exists():
                R[(X, s)] = {"diverged": True, "S": False, "class": DIV}
                continue
            p = runs / name / f"eval_step{JUDGE}" / f"eval_step{JUDGE}.npz"
            if not p.exists():
                raise SystemExit(f"{p} is missing (and {rd} has no DIVERGED)")
            r = read(p, ins)
            r.update(diverged=False, S=bool(r["gate"]["id_one_step"]), path=str(p), sha256=C.sha256_of(p, 16))
            R[(X, s)] = r
    vref_ok = all(not R[("REF", s)]["diverged"] and R[("REF", s)]["S"] for s in SEEDS)
    res = {"design": "results/lab/design/20261203_k6_projector/design.md (4425a6af)", "checkpoint": JUDGE, "V-ref": vref_ok, "runs": {}, "gpus": info}
    if all(not R[("REF", s)]["diverged"] for s in SEEDS):
        n_ref, tau = tau_of({s: R[("REF", s)]["summary"]["fast"]["onestep"] for s in SEEDS})
    else:
        n_ref, tau = None, None
    res["N_ref"], res["tau"] = n_ref, tau
    D, st = {}, {}
    for X in KM.ARMS:
        per = {}
        for s in SEEDS:
            r = R[(X, s)]
            d = None
            if X != "REF" and not r["diverged"] and not R[("REF", s)]["diverged"]:
                rf = R[("REF", s)]["fast"]
                if (np.isfinite(r["fast"]) & np.isfinite(rf)).any():
                    d = RR.boot(r["fast"], rf, n=a.boot)
            D[(X, s)] = d
            per[s] = (r["S"], d)
        if X != "REF":
            st[X] = state(per, tau) if tau is not None else UNDET
    res["states"] = st
    res["marks"] = hypotheses(st, vref_ok)
    repro = {}
    for s in SEEDS:
        p = Path(a.k6_runs) / f"k6_mean_armB_s{s}" / f"eval_step{JUDGE}" / f"eval_step{JUDGE}.npz"
        kc = Path(a.k6_train_runs) / f"k6_mean_armB_s{s}" / "config.json"
        r = R[("REF", s)]
        if not p.exists() or r["diverged"]:
            repro[str(s)] = {"read": False}
            continue
        k6 = read(p, ins)
        k6_gpu = json.loads(kc.read_text()).get("device") if kc.exists() else None
        nm = f"kp_REF_s{s}"
        same_kind = gpu_kind(k6_gpu) != "" and gpu_kind(info[nm]["train_gpu"]) == gpu_kind(k6_gpu) and gpu_kind(info[nm]["eval_gpu"]) == gpu_kind(k6_gpu)
        dfa = abs(r["summary"]["fast"]["onestep"] - k6["summary"]["fast"]["onestep"])
        dia = abs(r["summary"]["ID"]["onestep"] - k6["summary"]["ID"]["onestep"])
        repro[str(s)] = {"read": same_kind, "same_gpu_kind": same_kind, "k6_gpu": k6_gpu, "abs_diff_fast": dfa, "abs_diff_ID": dia,
                         "passed": bool(same_kind and dfa <= REPRO_TOL and dia <= REPRO_TOL), "k6_eval": str(p)}
    res["V-repro"] = repro
    rp_done = {s: (info[f"kp_RP_s{s}"]["kp_done"] or {}).get("V-frozen") for s in SEEDS}
    res["V-frozen"] = {str(s): v for s, v in rp_done.items()}
    for (X, s), r in R.items():
        row = {"diverged": r["diverged"], "S": r["S"], "class": r["class"]}
        if not r["diverged"]:
            sm = r["summary"]
            row.update(ID_onestep=sm["ID"]["onestep"], ID_slope=sm["ID"]["onestep_slope"], fast_onestep=sm["fast"]["onestep"], fast_slope=sm["fast"]["onestep_slope"],
                       slow_onestep=sm["slow"]["onestep"], small_onestep=sm["small"]["onestep"], large_onestep=sm["large"]["onestep"],
                       real_frame_gate=r["gate"]["real_frame_readout"], counts=r["counts"], eval=r["path"], eval_sha256=r["sha256"])
        row["d"] = D[(X, s)]
        res["runs"][f"{X}_s{s}"] = row
    p0 = Path(a.part0)
    res["part0"] = json.loads(p0.read_text()) if p0.exists() else None
    res["code_sha256"] = {f: C.sha256_of(HERE / f, 16) for f in ("kp_report.py", "kp_models.py")}
    res["code_sha256"]["report_lehami.py"] = C.sha256_of(Path(RL.__file__), 16)
    out.mkdir(parents=True, exist_ok=True)
    fm = lambda x: "-" if x is None or not np.isfinite(x) else f"{x:.2f}"  # noqa: E731
    L = ["# K6 projector arms (두 seed, step 61,170)", "", f"V-ref: {'통과' if vref_ok else '실패'}. N_ref {fm(n_ref)}, τ {fm(tau)}.", "",
         "| run | S | ID 평균 | ID 기울기 | class | fast 평균 | fast 기울기 | slow | small | large | ID 값 있는 video | fast 값 있는 video | d (X − REF) [95 %] |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for n_, r in res["runs"].items():
        if r["diverged"]:
            L.append(f"| {n_} | 실패 | - | - | {DIV} | - | - | - | - | - | - | - | - |")
            continue
        d = r["d"]
        ds = f"{fm(d['diff'])} [{fm(d['lo'])}, {fm(d['hi'])}] ({d['videos']} video)" if d else "-"
        c = r["counts"]
        L.append(f"| {n_} | {'통과' if r['S'] else '실패'} | {fm(r['ID_onestep'])} | {fm(r['ID_slope'])} | {r['class']} | {fm(r['fast_onestep'])} | {fm(r['fast_slope'])} | "
                 f"{fm(r['slow_onestep'])} | {fm(r['small_onestep'])} | {fm(r['large_onestep'])} | {c['ID']['with_value']}/{c['ID']['videos']} | "
                 f"{c['fast']['with_value']}/{c['fast']['videos']} | {ds} |")
    L += ["", "## arm 의 상태", "", "| arm | 상태 |", "|---|---|"] + [f"| {x} | {v} |" for x, v in st.items()]
    L += ["", "## 판정", "", "| 가설 | 판정 | 덧붙임 |", "|---|---|---|"]
    for h, m in res["marks"].items():
        L.append(f"| {h} | {m['mark']} | {m.get('sentence') or m.get('why') or ''} |")
    L += ["", "## 확인 (서술)", ""]
    for s, v in repro.items():
        L.append(f"- V-repro seed {s}: " + ("읽지 않음" if not v.get("read") else f"fast 차 {fm(v['abs_diff_fast'])}, ID 차 {fm(v['abs_diff_ID'])}, {'0.02 안' if v['passed'] else '0.02 밖'}")
                 + (f" (card 종류가 다름: K6 {v.get('k6_gpu')})" if "same_gpu_kind" in v and not v["same_gpu_kind"] else ""))
    L.append("- V-frozen (RP): " + ", ".join(f"seed {s} {v}" for s, v in res["V-frozen"].items()))
    L.append("- GPU: " + "; ".join(f"{n_} 학습 {v['train_gpu']}, 평가 {v['eval_gpu']}" for n_, v in info.items()))
    if res["part0"]:
        L += ["", "## Part 0 (저장된 K6, 서술)", "", "| run | s_p (fast) | R_q ID v_x | R_q fast v_x |", "|---|---|---|---|"]
        for n_, r in res["part0"]["runs"].items():
            L.append(f"| {n_} | {fm(r['s_p'])} | {fm(r['R_q']['ID']['vx'])} | {fm(r['R_q']['fast']['vx'])} |")
        L.append(f"\nH-lin: {res['part0']['H-lin']['mark']}")
    for name, text in (("kp_values.json", json.dumps(res, indent=1, ensure_ascii=False, default=float)), ("kp_tables.md", "\n".join(L) + "\n")):
        tmp = out / (name + ".tmp")
        tmp.write_text(text)
        os.replace(tmp, out / name)
    print(f"wrote {out / 'kp_values.json'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
