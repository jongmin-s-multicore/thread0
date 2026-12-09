"""VERSION 6 (design 22, c47be3eb: D2 with a second seed; a reader beside version 5, which it loads unchanged for the seed-2 facts; written before any
D2 seed-0 value).
Analyst (2026-12-09). Version 5 (ldr_read_v5.py, 7ea22d47, same folder) is loaded as a module and its phyworld() gives the seed-2 rows, the pair (PT-C
seed 0, because PT-C seed 2 failed gate S) and the seed-2 verdicts. This version adds the row D2 seed 0 and reads H-D2, H-D1, H-TF again by 22.2.
Inputs (Coder2's message 2026-12-09T02:5xZ): <RUNS>/ldr/pw/eval/D2_s0_e26..e30_dec.npz; divergence: <RUNS>/ldr/pw/DIVERGED_D2_s0 or a non-empty
  "diverged" in <RUNS>/ldr/pw/run_status_D2_s0.json (written only when training stopped); pair PT-C seed 0 <RUNS>/pw_patch/combined/eval/PTC_s0_e<k>_dec.npz;
  V-code: the D2 integrator must have passed (v_code.json, as version 4-5); V-pair-D2s0 (22.1, Engineer): --vpair FILE, a json with a boolean "passed"
  (the file name is given by the Engineer at the code check). Missing or not passed -> the two-seed reading is "읽지 못함 (check: V-pair-D2s0)".
Row D2 seed 0 (version 5's read_row and tools, unchanged): gate S per checkpoint (pw_report.judge "S"), the row passes with >= 4 of 5; class per
  checkpoint; fast one step (frames 4-12) and rollout k = 10 (frame 13) per video, the row's video value = nanmean over its five checkpoints.
Mark D2 s0 vs PT-C s0 (version 5's compare: RR.boot video-paired, default_rng(0), DRAWS): 더 따라간다 d >= 0.3 and lo > 0; 다르지 않다 |d| < 0.15
  and -0.3 < lo, hi < 0.3; 덜 따라간다 d <= -0.3 and hi < 0; else 가르지 못함; a row failing gate -> "읽지 않음 (<row> 의 gate)".
22.2 (seed 2 failed gate S, so H-D2 of version 5 is 거짓 by the gate; if version 5 gives another seed-2 state, that is a record problem and the
  two-seed reading is "읽지 못함 (seed 2 가 22.0 과 다름)"):
  D2 s0 fails gate S (or diverged): H-D2 거짓 with "(D2 는 두 seed 모두 gate S 를 넘지 못함)"; H-D1, H-TF 가르지 못함 (짝 D2 의 gate).
  D2 s0 passes: rollout mark vs PT-C s0
    더 따라간다 -> H-D2 가르지 못함 (seed 사이에 갈림: seed 2 는 gate 를 넘지 못함, seed 0 은 더 따라감);
    다르지 않다 / 덜 따라간다 -> H-D2 거짓 (sentence with the seed-0 mark);
    else (가르지 못함, or the pair not read) -> H-D2 거짓 stays, narrative "가르지 못함 (seed 0), gate (seed 2)".
    H-D1 가르지 못함 stays; D1 s2 - D2 s0 (roll, one) narrative ("seed 가 다름"). H-TF 가르지 못함 stays; D2-TF s2 - D2 s0 narrative.
  D2 s0 files missing -> 읽지 못함 for the two-seed reading (version 5's seed-2 verdicts are copied).
Narrative: D2 s0 classes and counts, fast one step and rollout k = 10 means, the same for PT-C s0 and DINO-WM; D2 s0 vs DINO-WM.
Predictions 11 (D2 s0 passes gate S) and 12 (passes and rollout 더 따라간다 vs PT-C s0).
Usage: CUDA_VISIBLE_DEVICES= envs/dino_wm/bin/python -I ldr_read_v6.py RUNS_DIR OUT_JSON --vpair FILE [--vcode F] [--draws N (tests only)].
  Prints only "wrote <path>". Run under the host memory cap.
"""
import argparse
import hashlib
import importlib.util
import json
import sys
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
KS = (26, 27, 28, 29, 30)
NR = "읽지 못함"
MORE, SAME, LESS, UND = "더 따라간다", "다르지 않다", "덜 따라간다", "가르지 못함"
TRUE, FALSE = "참", "거짓"
PROB = []


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def load_v5():
    p = HERE / "ldr_read_v5.py"
    spec = importlib.util.spec_from_file_location("ldr_read_v5", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m, sha(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("out")
    ap.add_argument("--vpair", required=True)
    ap.add_argument("--vcode", default=None)
    ap.add_argument("--draws", type=int, default=10000)
    a = ap.parse_args()
    RUNS, OUT = Path(a.runs), Path(a.out)
    ins = {}

    def reg(p):
        p = Path(p)
        if p.exists():
            q = p.resolve()
            ins[str(q.relative_to(ROOT)) if str(q).startswith(str(ROOT) + "/") else str(p)] = sha(p)
            return True
        return False

    v5, v5sha = load_v5()
    R = {"meta": {"script_sha256": sha(__file__), "design": "ldr c47be3eb (22); version 5 rules (88ce5eb2 4.1-4.2, 16, 18, 20, V-code L22)",
                  "version": 6, "draws": a.draws, "version5_sha256": v5sha}}
    vf = Path(a.vcode) if a.vcode else RUNS / "ldr" / "pw" / "v_code.json"
    vc = json.load(open(vf)) if reg(vf) else None
    top = bool(vc and vc.get("passed") is True)
    vc_ok = {"D2": top and (vc.get("D2") or {}).get("passed") is True, "D1": top and (vc.get("D1") or {}).get("passed") is True}
    pw = v5.phyworld(RUNS, a.draws, reg, vc_ok)
    R["seed 2 (version 5)"] = {"rows": pw["rows"], "pair": pw["pair"], "pair_note": pw["pair_note"], "verdicts": pw["verdicts"],
                               "H-D1 note": pw["H-D1 note"]}

    # tools as version 5
    sys.path.insert(0, str(ROOT / "results" / "pw_patch"))
    import pw_common as P  # noqa: E402
    import pw_report as PR  # noqa: E402
    ph = P.phy()
    MR, RL = ph["MR"], ph["RL"]

    def read_row(files, diverged):
        if diverged:
            return {"state": "학습 발산", "pass": False}
        if not all(Path(f).exists() for f in files):
            return {"state": NR}
        js, ones, rolls = [], [], []
        for f in files:
            reg(f)
            A = MR.analyse(str(f))
            j = PR.judge(A)
            js.append({"S": j["S"], "class": j["class"]})
            m = (A["rc"] == "id") & (A["vc"] == "fast")
            ones.append(MR.per_video(A["vx"]["onestep"], list(range(4, 13)))[m])
            rolls.append(MR.per_video(A["vx"]["rollout"], [13])[m])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            vo, vr = np.nanmean(np.stack(ones), 0), np.nanmean(np.stack(rolls), 0)
        nS = sum(x["S"] for x in js)
        return {"state": "읽음", "per_ckpt": js, "n_S": nS, "pass": nS >= 4, "n_follows": sum(x["class"] == "follows" for x in js), "one": vo, "roll": vr}

    def compare(x, y, nx, ny):
        out = {}
        for q in ("roll", "one"):
            if x.get("state") != "읽음" or y.get("state") != "읽음":
                out[q] = {"mark": NR}
                continue
            b = RL.RR.boot(x[q], y[q], n=a.draws, seed=0)
            d, lo, hi = b["diff"], b["lo"], b["hi"]
            if not x["pass"]:
                mk = f"읽지 않음 ({nx} 의 gate)"
            elif not y["pass"]:
                mk = f"읽지 않음 ({ny} 의 gate)"
            elif d >= 0.3 and lo > 0:
                mk = MORE
            elif abs(d) < 0.15 and lo > -0.3 and hi < 0.3:
                mk = SAME
            elif d <= -0.3 and hi < 0:
                mk = LESS
            else:
                mk = UND
            out[q] = {"d": d, "lo": lo, "hi": hi, "videos": b["videos"], "mark": mk}
        return out

    def diff_only(x, y):
        out = {}
        for q in ("roll", "one"):
            if x.get("state") != "읽음" or y.get("state") != "읽음":
                out[q] = NR
                continue
            b = RL.RR.boot(x[q], y[q], n=a.draws, seed=0)
            out[q] = {"d": b["diff"], "lo": b["lo"], "hi": b["hi"], "videos": b["videos"]}
        return out

    def summary(r):
        if r.get("state") != "읽음":
            return {"state": r.get("state")}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return {"state": "읽음", "n_S": r["n_S"], "pass": r["pass"], "classes": [x["class"] for x in r["per_ckpt"]],
                    "class_counts": {c: sum(x["class"] == c for x in r["per_ckpt"]) for c in ("follows", "between", "pulled")},
                    "fast_one_step_mean": float(np.nanmean(r["one"])), "fast_rollout_k10_mean": float(np.nanmean(r["roll"]))}

    ev = RUNS / "ldr" / "pw" / "eval"
    st = RUNS / "ldr" / "pw" / "run_status_D2_s0.json"
    div = (RUNS / "ldr" / "pw" / "DIVERGED_D2_s0").exists()
    if reg(st):
        div = div or bool(json.load(open(st)).get("diverged"))
    reg(RUNS / "ldr" / "pw" / "DIVERGED_D2_s0")
    if not vc_ok["D2"]:
        d2s0 = {"state": "읽지 못함 (check: V-code)"}
    else:
        d2s0 = read_row([ev / f"D2_s0_e{k}_dec.npz" for k in KS], div)
    pc0 = read_row([RUNS / "pw_patch" / "combined" / "eval" / f"PTC_s0_e{k}_dec.npz" for k in KS], False)
    vp = None
    if reg(a.vpair):
        try:
            vp = json.load(open(a.vpair)).get("passed")
        except Exception:
            vp = None
        if not isinstance(vp, bool):
            PROB.append("--vpair file without a boolean passed")
            vp = None
    R["V-pair-D2s0 (22.1)"] = {"file": a.vpair, "passed": vp}

    # seed-2 facts expected by 22.0
    s2 = pw["rows"].get("D2_s2", {})
    seed2_ok = (s2.get("state") == "읽음" and s2.get("pass") is False and pw["verdicts"]["H-D2"] == FALSE) or (s2.get("state") == "학습 발산")
    if not seed2_ok:
        PROB.append(f"seed 2 differs from 22.0: D2_s2 state {s2.get('state')}, pass {s2.get('pass')}, H-D2 {pw['verdicts']['H-D2']}")

    c0 = compare(d2s0, pc0, "D2 seed 0", "PT-C seed 0")
    D1, D2TF = pw["rows"].get("D1_s2"), pw["rows"].get("D2TF_s2")
    # version 5's rows dict drops the arrays; read D1 s2 and D2-TF s2 again for the narrative differences
    d1 = read_row([ev / f"D1_s2_e{k}_dec.npz" for k in KS], False) if vc_ok["D1"] else {"state": "읽지 못함 (check: V-code)"}
    dtf = read_row([ev / f"D2TF_s2_e{k}_dec.npz" for k in KS], False) if vc_ok["D2"] else {"state": "읽지 못함 (check: V-code)"}
    dfile = RUNS / "ptc_other" / "pw" / "stage0" / "dino_step60000.npz"
    dino = None
    if reg(dfile):
        Dd = MR.analyse(str(dfile))
        md = (Dd["rc"] == "id") & (Dd["vc"] == "fast")
        dino = {"one": MR.per_video(Dd["vx"]["onestep"], list(range(4, 13)))[md], "roll": MR.per_video(Dd["vx"]["rollout"], [13])[md], "pass": True, "state": "읽음"}

    V = {"H-D2": NR, "H-D1": NR, "H-TF": NR}
    S, notes = {}, {}
    tag = " (seed 둘, 예비)"
    if not seed2_ok:
        V = {h: f"{NR} (seed 2 가 22.0 과 다름)" for h in V}
    elif vp is not True:
        V = {h: f"{NR} (check: V-pair-D2s0)" for h in V}
    elif d2s0.get("state") not in ("읽음", "학습 발산"):
        V = {h: (d2s0.get("state") if str(d2s0.get("state", "")).startswith(NR) else NR) for h in V}
    elif d2s0.get("state") == "학습 발산" or not d2s0.get("pass"):
        V = {"H-D2": FALSE, "H-D1": UND, "H-TF": UND}
        why = "학습 발산" if d2s0.get("state") == "학습 발산" else f"gate S {d2s0.get('n_S')} / 5"
        S["H-D2"] = f"D2 (LDR 의 dynamics) 는 gate S 를 넘지 못했다 (D2 는 두 seed 모두 gate S 를 넘지 못함; seed 0 은 {why})" + tag
        S["H-D1"] = "H-D1 가르지 못함 (짝 D2 의 gate, 두 seed)"
        S["H-TF"] = "H-TF 가르지 못함 (짝 D2 의 gate, 두 seed)"
        notes["seed"] = "D2 가 두 seed 모두 gate S 를 넘지 못해 seed 의 운으로 보기 어렵다 (seed 둘, token file 도 다름 (22.1 한계))"
    else:
        m = c0["roll"]["mark"]
        if m == MORE:
            V["H-D2"] = UND
            S["H-D2"] = "H-D2 가르지 못함 (seed 사이에 갈림: seed 2 는 gate S 를 넘지 못함, seed 0 은 PT-C seed 0 보다 더 따라감)" + tag
        elif m in (SAME, LESS):
            V["H-D2"] = FALSE
            S["H-D2"] = f"H-D2 거짓 (두 seed 모두 참의 줄에 닿지 않음: seed 2 는 gate S, seed 0 은 PT-C seed 0 과 {m})" + tag
        else:
            V["H-D2"] = FALSE
            S["H-D2"] = "H-D2 거짓 (seed 2 의 gate 로; seed 0 은 참의 줄에 닿지 않음)" + tag
            notes["H-D2"] = f"{m} (seed 0), gate (seed 2)"
        V["H-D1"], V["H-TF"] = UND, UND
        S["H-D1"] = "H-D1 가르지 못함 (4.2 의 짝 D1 대 D2 는 seed 2 에서 D2 의 gate 로 읽히지 않음)"
        S["H-TF"] = "H-TF 가르지 못함 (D2-TF 는 seed 2 하나, 짝 D2 seed 2 의 gate)"
        notes["D1 s2 - D2 s0 (서술, seed 가 다름)"] = diff_only(d1, d2s0)
        notes["D2-TF s2 - D2 s0 (서술, seed 가 다름)"] = diff_only(dtf, d2s0)

    R["D2 seed 0"] = summary(d2s0)
    R["PT-C seed 0 (pair)"] = summary(pc0)
    if dino:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            R["DINO-WM (서술)"] = {"state": "읽음", "fast_one_step_mean": float(np.nanmean(dino["one"])), "fast_rollout_k10_mean": float(np.nanmean(dino["roll"]))}
    else:
        R["DINO-WM (서술)"] = {"state": NR}
    if dino and d2s0.get("state") == "읽음":
        R["D2 seed 0 vs DINO-WM (서술)"] = compare(d2s0, dino, "D2 seed 0", "DINO-WM")
    R["D2 seed 0 vs PT-C seed 0"] = c0
    R["verdicts (두 seed, 22.2)"] = V
    R["sentences"] = S
    R["notes"] = notes
    p11 = (False if d2s0.get("state") == "학습 발산" else bool(d2s0.get("pass"))) if d2s0.get("state") in ("읽음", "학습 발산") else NR
    p12 = NR if p11 == NR else (p11 is True and c0["roll"].get("mark") == MORE)
    R["predictions"] = {"11 D2 seed 0 passes gate S": p11, "12 D2 seed 0 passes and rollout 더 따라간다 vs PT-C seed 0": p12}
    R["record_problems"] = PROB
    R["inputs_sha256"] = ins
    OUT.write_text(json.dumps(R, indent=1, ensure_ascii=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    print("wrote", OUT)
    if PROB:
        sys.exit(3)


if __name__ == "__main__":
    main()
