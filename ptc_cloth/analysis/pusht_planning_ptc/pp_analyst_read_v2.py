"""Version 2 (2026-12-06, before any planning value): design 17 (d9520531). Prediction 7 reads the visual latent MSE at model step 10 (env 50 steps); the sum
visual + proprio and the proprio value are written beside, with a note when the sum gives another answer. Predictions 5 and 8 under a verdict "가르지 못함" are
False with the note "가르지 못함" beside. Everything else is version 1 (146bc0ab).
Version 1 text follows.
Analyst sealed reading of the PushT planning design, Part A (results/lab/design/20261206_pusht_planning_ptc/design.md, ac49e2be: 6, 7, 10, 14-16),
written 2026-12-06 before any planning value exists. Layout read from results/pusht_planning_ptc/README_pp_eval.md and pp_plan.py / pp_targets.py (output
keys; SHA256SUMS_pp_eval 1b98c5be, Engineer passed 2026-12-06T14:32:47Z). It never reads pp_values.json or pp_tables.md (the producer's report).

Inputs: <runs>/plan/<cell>_<row>/plan.npz (success, block_ok, block_px_err per episode) and plan.json (targets_sha256, n), rows ptc, deq (cells A, B, C) and deq1
  (cell A); <runs>/targets/targets_<cell>.pkl.json ("episodes": [trajectory, start] in the cell's order, "sha256"); <runs>/stage1/status.json ("PTC_s0" in
  "diverged" -> 학습 발산). Both rows of a cell must name the same goal file sha256 and the same n (else the cell is not read).
Quantities (6.1): s_X = mean(success); Delta = s_PT-C - s_D-eq on the same episodes. Interval: trajectory bootstrap, a new default_rng(0) per cell and quantity;
  21 indices drawn with replacement from the trajectories 0..20 (integers), every episode of a drawn trajectory enters with its multiplicity; a draw with no episode
  is thrown away and replaced until 10,000 draws are used (16.3); the number thrown away is written; 2.5 / 97.5 percentiles. The same rule for e = mean block end
  error (px) of PT-C - of D-eq (narrative).
Marks (6.2): A: Delta >= 0.10 and lo > 0 -> "PT-C 가 높다"; Delta <= -0.10 and hi < 0 -> "DINO-WM 이 높다"; |Delta| < 0.10 and -0.15 <= lo, hi <= 0.15 -> "다르지 않다";
  B: the same with 0.20 and +-0.20; C: no mark (values only). Otherwise "가르지 못함". Notes: both rows >= 0.90 -> "두 행 모두 상한 근처"; both rows with <= 2
  successes -> "두 행 모두 닿지 못함" and the mark is "가르지 못함".
Verdicts (6.3, 16.1): H-plan: B not run -> "실행하지 않음"; B with "닿지 못함" -> "가르지 못함"; B "PT-C 가 높다" -> 참; B "DINO-WM 이 높다" or "다르지 않다" -> 거짓;
  else 가르지 못함. H-clear: when B was run and has no floor note: 참 if (A or B is "PT-C 가 높다") and the other is not "DINO-WM 이 높다"; 거짓 if both are in
  ("다르지 않다", "DINO-WM 이 높다"); else 가르지 못함. When B was not run or has the floor note: from A alone (참 "PT-C 가 높다", 거짓 "다르지 않다" or
  "DINO-WM 이 높다", else 가르지 못함), with "칸 B 는 두 행 모두 닿지 못함" when the floor is the reason. 6.4: D-eq s(A) < 0.50 -> "기준 model 이 덜 학습됨 (공개
  checkpoint 는 0.92)"; PT-C 학습 발산 -> both verdicts "가르지 못함 (학습 발산)". "명확한 개선" allowed only when H-clear is 참.
History control (6.5, narrative): s_D-eq1(A) - s_D-eq(A); |diff| >= 0.10 -> "history 가 기준을 바꾼다".
Predictions (10): 1 PT-C does not diverge; 2 s_D-eq(A) >= 0.50 (and >= 0.85 beside); 3 s_PT-C(A) >= 0.50; 4 A mark "PT-C 가 높다"; 5 H-plan 참; 6 B has the floor note;
  7 the open-loop latent MSE at 50 env steps (model step 10) is smaller for PT-C than for D-eq, latent MSE = visual_mse + proprio_mse (the planning cost's
  form, alpha 1), from <runs>/openloop/openloop.json rows ptc and deq, by_step entry with model_step 10 (both visual and proprio written beside); 8 H-clear 참.
  Not run -> 읽지 못함; PT-C diverged -> 1 False and 3, 4, 5, 6, 7, 8 읽지 못함.
Usage: CUDA_VISIBLE_DEVICES= envs/dino_wm/bin/python -I pp_analyst_read.py RUNS_DIR OUT_JSON [OPENLOOP_JSON]. Prints only "wrote <path>".
"""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

RUNS, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OLJ = sys.argv[3] if len(sys.argv) > 3 else str(RUNS / "openloop" / "openloop.json")
DRAWS, NTRAJ = 10000, 21
THR = {"A": (0.10, 0.15), "B": (0.20, 0.20)}
HIGH, LOW, SAME, UND = "PT-C 가 높다", "DINO-WM 이 높다", "다르지 않다", "가르지 못함"
CEIL, FLOOR = "두 행 모두 상한 근처", "두 행 모두 닿지 못함"
NR = "읽지 못함"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def boot(traj, a, b):
    rng = np.random.default_rng(0)
    traj = np.asarray(traj)
    idx = {t: np.nonzero(traj == t)[0] for t in range(NTRAJ)}
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    vals, thrown = [], 0
    while len(vals) < DRAWS:
        pick = rng.integers(0, NTRAJ, NTRAJ)
        ep = np.concatenate([idx[t] for t in pick])
        if len(ep) == 0:
            thrown += 1
            continue
        vals.append(a[ep].mean() - b[ep].mean())
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {"value": float(a.mean() - b.mean()), "lo": float(lo), "hi": float(hi), "thrown_away": thrown}


def main():
    ins = {}
    st = RUNS / "stage1" / "status.json"
    div = st.exists() and "PTC_s0" in json.load(open(st)).get("diverged", [])
    R = {"meta": {"script_sha256": sha(__file__), "design": "d9520531 (Part A: 6, 7, 10, 14-17)", "version": 2, "tag": "seed 하나 (예비)"}, "PTC_diverged": bool(div)}
    cells = {}
    for cell in ("A", "B", "C"):
        dq, dp = RUNS / "plan" / f"{cell}_deq", RUNS / "plan" / f"{cell}_ptc"
        tj = RUNS / "targets" / f"targets_{cell}.pkl.json"
        if not (dq / "plan.npz").exists() or not tj.exists():
            continue
        T = json.load(open(tj))
        ins[f"targets_{cell}.pkl.json"] = sha(tj)
        traj = [int(e[0]) for e in T["episodes"]]
        q = np.load(dq / "plan.npz", allow_pickle=False)
        qj = json.load(open(dq / "plan.json"))
        ins[f"{cell}_deq/plan.npz"] = sha(dq / "plan.npz")
        rec = {"n": int(len(q["success"])), "D-eq": {"successes": int(q["success"].sum()), "rate": float(q["success"].mean()),
                                                      "block_only_rate": float(np.mean(q["block_ok"])), "block_px_err_mean": float(np.mean(q["block_px_err"]))}}
        if len(traj) != rec["n"]:
            rec["status"] = "episode 수가 목표 file 과 다름"
            cells[cell] = rec
            continue
        if not div and (dp / "plan.npz").exists():
            p = np.load(dp / "plan.npz", allow_pickle=False)
            pj = json.load(open(dp / "plan.json"))
            ins[f"{cell}_ptc/plan.npz"] = sha(dp / "plan.npz")
            if pj.get("targets_sha256") != qj.get("targets_sha256") or len(p["success"]) != rec["n"]:
                rec["status"] = "두 행의 목표 file 이 다름 (읽지 않음)"
                cells[cell] = rec
                continue
            rec["PT-C"] = {"successes": int(p["success"].sum()), "rate": float(p["success"].mean()),
                           "block_only_rate": float(np.mean(p["block_ok"])), "block_px_err_mean": float(np.mean(p["block_px_err"]))}
            D = boot(traj, p["success"], q["success"])
            rec["Delta"] = D
            rec["e_block_px"] = boot(traj, p["block_px_err"], q["block_px_err"])
            sp, sq, npp, nq = rec["PT-C"]["rate"], rec["D-eq"]["rate"], rec["PT-C"]["successes"], rec["D-eq"]["successes"]
            notes = []
            if sp >= 0.90 and sq >= 0.90:
                notes.append(CEIL)
            floor = npp <= 2 and nq <= 2
            if floor:
                notes.append(FLOOR)
            if cell == "C":
                mk = None
            elif floor:
                mk = UND
            else:
                t, band = THR[cell]
                v, lo, hi = D["value"], D["lo"], D["hi"]
                if v >= t and lo > 0:
                    mk = HIGH
                elif v <= -t and hi < 0:
                    mk = LOW
                elif abs(v) < 0.10 and lo >= -band and hi <= band:
                    mk = SAME
                else:
                    mk = UND
            rec["mark"], rec["notes"], rec["floor"] = mk, notes, floor
        cells[cell] = rec
    # history control
    d1 = RUNS / "plan" / "A_deq1" / "plan.npz"
    if d1.exists() and "A" in cells:
        h = np.load(d1, allow_pickle=False)
        ins["A_deq1/plan.npz"] = sha(d1)
        diff = float(h["success"].mean()) - cells["A"]["D-eq"]["rate"]
        R["history_control"] = {"D-eq one frame rate": float(h["success"].mean()), "difference": diff,
                                "note": "history 가 기준을 바꾼다" if abs(diff) >= 0.10 else None}
    R["cells"] = cells
    A, B = cells.get("A", {}), cells.get("B", {})
    mA, mB = A.get("mark"), B.get("mark")
    Bfloor = B.get("floor", False)
    if div:
        Hp = Hc = "가르지 못함 (학습 발산)"
    else:
        if not B or "mark" not in B:
            Hp = "실행하지 않음"
        elif Bfloor:
            Hp = UND
        elif mB == HIGH:
            Hp = "참"
        elif mB in (LOW, SAME):
            Hp = "거짓"
        else:
            Hp = UND
        if mA is None:
            Hc = "실행하지 않음"
        elif B and "mark" in B and not Bfloor:
            if HIGH in (mA, mB) and LOW not in (mA, mB):
                Hc = "참"
            elif mA in (SAME, LOW) and mB in (SAME, LOW):
                Hc = "거짓"
            else:
                Hc = UND
        else:
            Hc = "참" if mA == HIGH else ("거짓" if mA in (SAME, LOW) else UND)
            if Bfloor:
                Hc += " (칸 B 는 두 행 모두 닿지 못함)"
    R["H-plan"], R["H-clear"] = Hp, Hc
    R["baseline_note"] = "기준 model 이 덜 학습됨 (공개 checkpoint 는 0.92)" if A and A["D-eq"]["rate"] < 0.50 else None
    R["clear_improvement_allowed"] = Hc.startswith("참")
    p = {"1": (not div) if (RUNS / "stage1").exists() else NR}
    p["2"] = (A["D-eq"]["rate"] >= 0.50) if A else NR
    p["2 (>= 0.85)"] = (A["D-eq"]["rate"] >= 0.85) if A else NR
    p["3"] = NR if div or "PT-C" not in A else A["PT-C"]["rate"] >= 0.50
    p["4"] = NR if div or mA is None else mA == HIGH
    p["5"] = NR if div or Hp == "실행하지 않음" else Hp == "참"
    if p["5"] is False and Hp.startswith(UND):
        p["5 note"] = "가르지 못함"
    p["6"] = NR if div or "PT-C" not in B else bool(Bfloor)
    p["7"] = NR
    if OLJ and os.path.exists(OLJ) and not div:
        ins[os.path.basename(OLJ)] = sha(OLJ)
        rows_ = json.load(open(OLJ)).get("rows", {})
        ol = {}
        for r in ("ptc", "deq", "pub"):
            e = [x for x in rows_.get(r, {}).get("by_step", []) if x.get("model_step") == 10]
            if e:
                ol[r] = {"visual_mse": e[0]["visual_mse"], "proprio_mse": e[0]["proprio_mse"], "latent_mse": e[0]["visual_mse"] + e[0]["proprio_mse"], "n": e[0]["n"]}
        R["openloop_50_env_steps"] = ol
        if "ptc" in ol and "deq" in ol:
            p["7"] = ol["ptc"]["visual_mse"] < ol["deq"]["visual_mse"]
            alt = ol["ptc"]["latent_mse"] < ol["deq"]["latent_mse"]
            p["7 beside"] = {"visual+proprio": alt, "proprio": ol["ptc"]["proprio_mse"] < ol["deq"]["proprio_mse"],
                             "note": None if alt == p["7"] else "visual 과 visual+proprio 의 답이 다름"}
    p["8"] = NR if div or Hc == "실행하지 않음" else Hc.startswith("참")
    if p["8"] is False and Hc.startswith(UND):
        p["8 note"] = "가르지 못함"
    R["predictions"] = p
    R["inputs_sha256"] = ins
    OUT.write_text(json.dumps(R, indent=1, ensure_ascii=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
