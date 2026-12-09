"""Test of the PushT planning evaluation code (pp_targets.py, pp_plan.py, pp_vpub.py, pp_check_eval.py, pp_openloop.py, pp_report.py, pp_videos.py, run_pp_eval.sh;
Coder 2026-12-06). dino_wm env, CPU. Outputs under a temporary folder (run_test_clean.py). No model result is printed: flags, counts, differences.
  1. pp_targets: per-trajectory counts differ by at most 1, starts inside 15 .. len - 1 - d and distinct per trajectory, every eligible trajectory has an episode,
     the same list twice, --n keeps the first n episodes, plan.py's goal-file keys, V-hist render difference 0, never overwritten
  2. pp_plan with 2-step D-eq and PT-C runs (CPU; 8 samples, top 3, 2 opt steps, 2 MPC iterations, 2 episodes): rows deq, ptc, deq1 run; V-hist of episode 0:
     D-eq frames at -10, -5, 0 from the goal file then at 15, 20, 25 from the env, PT-C at -15 .. 0 then 10 .. 25; V-obj 0
  3. V-pub on the small settings: plan.py (wrapped) and pp_plan.py --row pub --exact give the same success, action_len, end state and actions on 3 episodes
  4. V-ptc with seed-0 initial weights passes (<= 1e-4)
  5. pp_openloop on 2 validation trajectories (rows deq, ptc, pub): steps 1 and 5 reported, finite
  6. pp_report on made-up plan files with known answers: marks (A: PT-C 가 높다 / 다르지 않다; B: thresholds 0.20), H-plan and H-clear (참, 거짓, B floor -> A alone
     with the note), the D-eq < 0.50 note, PT-C diverged, history control flag, ceiling attachment, bootstrap draws thrown away when the cell's episodes sit on few
     trajectories; never overwritten
  7. pp_videos on the plan outputs of 2 (cell A, 2 episodes): videos.json, replayed end state = plan.npz end_state, PNGs equal
  8. run_pp_eval.sh: bash -n, stages, sums
  (cwd anywhere, source thread0-pusht-lh/repro/env.sh) CUDA_VISIBLE_DEVICES= python3 $DINO_WORK/results/lab/shared/coder/run_test_clean.py -- $DINO_WORK/envs/dino_wm/bin/python -I $DINO_WORK/results/pusht_planning_ptc/tests/test_pp_eval.py
"""
import json
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PP = HERE.parent
sys.path.insert(0, str(PP))
FAILS, N = [], [0]
SMALL = ["--device", "cpu", "--samples", "8", "--topk", "3", "--opt_steps", "2"]


def check(name, cond, detail=""):
    N[0] += 1
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail else ""), flush=True)
    if not cond:
        FAILS.append(name)


def run(args, env):
    r = subprocess.run([sys.executable, "-I"] + [str(x) for x in args], capture_output=True, text=True, env=env, timeout=7200)
    return r.returncode, r.stdout[-3000:], r.stderr[-3000:]


def fake_plans(root, cell, traj, s_ptc, s_deq, n, gpu="X"):
    """plan dirs <root>/<cell>_<row> with given success arrays; targets json with the episodes' trajectories"""
    tg = root / "targets"
    tg.mkdir(parents=True, exist_ok=True)
    json.dump({"episodes": [[int(t), 20] for t in traj]}, open(tg / f"targets_{cell}.pkl.json", "w"))
    for row, s in (("ptc", s_ptc), ("deq", s_deq)):
        if s is None:
            continue
        d = root / "plan" / f"{cell}_{row}"
        d.mkdir(parents=True, exist_ok=True)
        s = np.asarray(s, bool)
        np.savez(d / "plan.npz", success=s, block_ok=s, block_px_err=np.where(s, 5.0, 40.0), action_len=np.where(s, 1.0, np.inf), end_state=np.zeros((n, 7)))
        json.dump({"d": 25, "horizon": 5, "max_iter": 10, "n": n, "iteration_success_counts": [int(s.sum())], "seconds": 1, "device": {"gpu": gpu},
                   "targets_sha256": "t", "V-hist_episode0": [], "V-obj_max_abs": {}}, open(d / "plan.json", "w"))


def main():
    td = Path(tempfile.mkdtemp())
    os.environ["PP_STATS"] = str(td / "stats.npz")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="8", PP_STATS=str(td / "stats.npz"), PP_TRAIN=str(td / "train"), PP_RUNS=str(td / "runs"),
               DINO_WM_SKIP_SOLVED="1")
    import pp_plan  # noqa: F401  (thread0-pusht-lh's modules first)
    import pp_common as P
    import pp_targets as TG

    ok = True
    tr = P.Traj("valid")
    for cell, (d, n) in TG.CELLS.items():
        eps, elig = TG.draw(tr.seq_len, d, n)
        eps2, _ = TG.draw(tr.seq_len, d, n)
        cnt = {i: 0 for i in elig}
        for i, s in eps:
            cnt[i] += 1
            ok &= 15 <= s <= int(tr.seq_len[i]) - 1 - d
        ok &= eps == eps2 and len(eps) == n and max(cnt.values()) - min(cnt.values()) <= 1 and min(cnt.values()) >= 1
        ok &= all(len({s for i2, s in eps if i2 == i}) == cnt[i] for i in elig)
    rc, o, e = run([PP / "pp_targets.py", "--cell", "A", "--n", "3", "--out", td / "tA.pkl"], env)
    ok &= rc == 0
    if rc == 0:
        tg = pickle.load(open(td / "tA.pkl", "rb"))
        full, _ = TG.draw(tr.seq_len, 25, 50)
        ok &= list(zip(tg["demo_idx"], tg["demo_offset"])) == full[:3] and max(tg["v_hist_render_max_abs"]) == 0.0
        ok &= all(k in tg for k in ("obs_0", "obs_g", "state_0", "state_g", "gt_actions", "goal_H")) and tg["goal_H"] == 5
        ok &= tg["obs_0"]["visual"].shape == (3, 1, 224, 224, 3) and tg["hist_obs"]["visual"].shape == (3, 3, 224, 224, 3) and tg["hist_actions"].shape == (3, 15, 2)
        rc2, _, e2 = run([PP / "pp_targets.py", "--cell", "A", "--n", "3", "--out", td / "tA.pkl"], env)
        ok &= rc2 != 0 and "never overwritten" in e2
    check("1. pp_targets: balance, ranges, determinism, --n prefix, plan.py keys, V-hist render, never overwritten", bool(ok), e[-300:] if rc else "")

    errs = []
    r = run([PP / "pp_stats.py", "--out", td / "stats.npz", "--max_traj", "30"], env)
    errs += [r[2][-300:]] if r[0] else []
    for row, steps in (("deq", P.DEQ_STEPS), ("ptc", P.PTC_STEPS)):
        out = td / "train" / ("DEQ_s0" if row == "deq" else "PTC_s0")
        r = run([PP / "pp_train.py", "train", "--row", row, "--out", out, "--device", "cpu", "--workers", "0", "--batch", "2", "--max_traj", "10", "--steps", "2",
                 "--ckpt_steps", "2", "--log_every", "1", "--val_every", "0", "--val_batches", "1", "--save_every", "0"], env)
        errs += [r[2][-300:]] if r[0] else []
        if (out / "weights_step2.pt").exists():
            shutil.copy(out / "weights_step2.pt", out / f"weights_step{steps}.pt")
    plan_root = td / "runs" / "plan"
    logs = {}
    for row in ("deq", "ptc", "deq1"):
        r = run([PP / "pp_plan.py", "--row", row, "--targets", td / "tA.pkl", "--max_iter", "2", "--n", "2", "--out", plan_root / f"A_{row}"] + SMALL, env)
        errs += [f"{row}: " + r[2][-400:]] if r[0] else []
        if r[0] == 0:
            logs[row] = json.load(open(plan_root / f"A_{row}" / "plan.json"))
    ok = not errs and len(logs) == 3
    if ok:
        vh = lambda row: [(x["times"], x["sources"]) for x in logs[row]["V-hist_episode0"]]
        dq, pt = vh("deq"), vh("ptc")
        ok &= dq[0][0] == [-10, -5, 0] and dq[0][1][:2] == ["goal file (validation state rendered)"] * 2 and dq[0][1][2] == "goal file obs_0"
        ok &= pt[0][0] == [-15, -10, -5, 0] and (len(dq) < 2 or (dq[1][0] == [15, 20, 25] and set(dq[1][1]) == {"env"}))
        ok &= len(pt) < 2 or (pt[1][0] == [10, 15, 20, 25] and set(pt[1][1]) == {"env"})
        ok &= vh("deq1")[0][0] == [0] and all(v == 0.0 for row in logs for v in logs[row]["V-obj_max_abs"].values())
        ok &= all(np.load(plan_root / f"A_{row}" / "plan.npz")["actions"].shape[0] == 2 for row in logs)
    check("2. pp_plan rows deq, ptc, deq1: V-hist frames and sources, V-obj 0", bool(ok), " | ".join(errs)[-800:])

    vt = td / "tV.pkl"
    run([PP / "pp_targets.py", "--cell", "A", "--n", "3", "--out", vt], env)
    r1 = run([PP / "pp_vpub.py", "ref", "--targets", vt, "--out", td / "vref", "--max_iter", "2", "--test_planner", "num_samples=8,topk=3,opt_steps=2"], env)
    r2 = run([PP / "pp_plan.py", "--row", "pub", "--exact", "--targets", vt, "--max_iter", "2", "--out", td / "vmine"] + SMALL, env)
    r3 = run([PP / "pp_vpub.py", "compare", "--ref", td / "vref", "--mine", td / "vmine", "--out", td / "v_pub.json"], env)
    ok = r1[0] == 0 and r2[0] == 0 and r3[0] == 0
    det = ""
    if ok:
        v = json.load(open(td / "v_pub.json"))
        ok &= v["passed"] and all(x["actions_max_abs"] == 0.0 for x in v["rows"])
        det = r3[1].strip().splitlines()[-1]
    check("3. V-pub (small settings): plan.py and pp_plan.py --exact equal per episode", bool(ok), det or (r1[2][-300:] + r2[2][-300:] + r3[2][-300:]))

    r = run([PP / "pp_check_eval.py", "vptc", "--init", "--device", "cpu", "--clips", "3", "--out", td / "checks" / "v_ptc.json"], env)
    check("4. V-ptc (seed-0 initial weights) passes", r[0] == 0 and json.load(open(td / "checks" / "v_ptc.json"))["passed"],
          r[1].strip().splitlines()[-1] if r[1].strip() else r[2][-300:])

    r = run([PP / "pp_openloop.py", "--out", td / "openloop.json", "--device", "cpu", "--max_traj", "2", "--rows", "deq,ptc,pub",
             "--ptc_run", td / "train" / "PTC_s0", "--deq_run", td / "train" / "DEQ_s0"], env)
    ok = r[0] == 0
    if ok:
        ol = json.load(open(td / "openloop.json"))["rows"]
        ok &= set(ol) == {"deq", "ptc", "pub"} and all(set(ol[k]["report"]) >= {"1", "5"} for k in ol)
        ok &= all(np.isfinite(ol[k]["report"][s]["visual_mse"]) and np.isfinite(ol[k]["report"][s]["proprio_mse"]) for k in ol for s in ("1", "5"))
    check("5. pp_openloop: rows, reported steps, finite", bool(ok), r[2][-400:] if r[0] else "")

    import pp_report as R
    ok, det = True, []
    rng = np.random.default_rng(5)
    trajA, trajB = np.arange(50) % 21, np.arange(30) % 21

    def rep(tag, A, B, deq1=None, div=False):
        root = td / f"rep_{tag}"
        fake_plans(root, "A", trajA, *A, 50)
        if B:
            fake_plans(root, "B", trajB, *B, 30)
        if deq1 is not None:
            fake_plans(root, "A", trajA, None, deq1, 50)
            shutil.move(str(root / "plan" / "A_deq"), str(root / "plan" / "A_deq_keep"))
            fake_plans(root, "A", trajA, None, A[1], 50)
            shutil.move(str(root / "plan" / "A_deq_keep"), str(root / "plan" / "A_deq1"))
        st = root / "status.json"
        if div:
            st.write_text(json.dumps({"diverged": ["PTC_s0"]}))
        r_ = run([PP / "pp_report.py", "--out", root / "out", "--plan", root / "plan", "--targets", root / "targets", "--status", st,
                  "--openloop", root / "none.json", "--vpub", root / "none.json", "--train", root / "none"], env)
        return json.load(open(root / "out" / "pp_values.json")) if r_[0] == 0 else {"error": r_[2][-500:]}

    s = lambda k, n: np.arange(n) < k
    V1 = rep("1", (s(45, 50), s(30, 50)), (s(20, 30), s(2, 30)))
    ok &= V1.get("cells", {}).get("A", {}).get("mark") == R.HIGH and V1["cells"]["B"]["mark"] == R.HIGH and V1["verdicts"]["H-plan"] == "참" \
        and V1["verdicts"]["H-clear"] == "참" and V1["verdicts"]["clear_improvement_words_allowed"]
    same = s(30, 50)
    V2 = rep("2", (same, same.copy()), (s(10, 30), s(10, 30)))
    ok &= V2.get("cells", {}).get("A", {}).get("mark") == R.SAME and V2["cells"]["B"]["mark"] == R.SAME and V2["verdicts"]["H-plan"] == "거짓" \
        and V2["verdicts"]["H-clear"] == "거짓"
    V3 = rep("3", (s(45, 50), s(30, 50)), (s(1, 30), s(2, 30)))
    ok &= V3.get("cells", {}).get("B", {}).get("floor") and V3["cells"]["B"]["mark"] == R.UNDEC and V3["verdicts"]["H-plan"] == "가르지 못함" \
        and V3["verdicts"]["H-clear"] == "참" and "칸 B 는 두 행 모두 닿지 못함" in V3["verdicts"]["notes"]
    V4 = rep("4", (s(20, 50), s(20, 50)), None, deq1=s(30, 50))
    ok &= V4.get("verdicts", {}).get("H-plan") == "실행하지 않음" and "기준 model 이 덜 학습됨 (공개 checkpoint 는 0.92)" in V4["verdicts"]["notes"] \
        and V4["history_control"]["history_changes_the_baseline"] and V4["cells"]["A"]["mark"] == R.SAME
    V5 = rep("5", (s(48, 50), s(46, 50)), None)
    ok &= R.CEIL in V5.get("cells", {}).get("A", {}).get("attachments", [])
    V6 = rep("6", (s(45, 50), s(30, 50)), None, div=True)
    ok &= V6.get("verdicts", {}).get("H-clear") == "가르지 못함 (학습 발산)" and "PT-C" not in V6["cells"]["A"]
    b = R.boot(np.zeros(10, int), np.ones(10), np.zeros(10))
    ok &= b["thrown_away"] > 0 and b["value"] == 1.0
    det = [V1.get("error", ""), V2.get("error", "")]
    rr = run([PP / "pp_report.py", "--out", td / "rep_1" / "out", "--plan", td / "rep_1" / "plan", "--targets", td / "rep_1" / "targets"], env)
    ok &= rr[0] != 0 and "never overwritten" in rr[2]
    check("6. pp_report on made-up plans: marks, H-plan, H-clear, notes, divergence, history control, ceiling, thrown draws, never overwritten", bool(ok),
          " ".join(x for x in det if x)[-600:])

    targets_dir = td / "runs" / "targets"
    r = run([PP / "pp_videos.py", "--out", td / "videos", "--plan", plan_root, "--first", json.dumps({"A": 2})], env)
    ok = r[0] == 0
    if ok:
        v = json.load(open(td / "videos" / "videos.json"))
        ok &= len(v["videos"]) == 2 and v["pngs_all_equal"] and v["end_state_max_abs_vs_plan"] == 0.0 and v["panels"] == ["Goal", "DINO-WM (D-eq)", "PT-C"]
    check("7. pp_videos: two episodes, replayed end state = plan.npz, PNGs", bool(ok), r[2][-400:] if r[0] else "")

    sh = PP / "run_pp_eval.sh"
    rb = subprocess.run(["bash", "-n", str(sh)], capture_output=True, text=True)
    sums = (PP / "SHA256SUMS_pp_eval").read_text() if (PP / "SHA256SUMS_pp_eval").exists() else ""
    txt = sh.read_text()
    ok = rb.returncode == 0 and all(f in sums for f in ("pp_targets.py", "pp_plan.py", "pp_vpub.py", "pp_check_eval.py", "pp_openloop.py", "pp_report.py", "pp_videos.py"))
    ok &= all(f in txt for f in ("prep)", "A)", "B)", "C)", "report)", "--exact", "C_SKIPPED", "DINO_WM_SKIP_SOLVED=1"))
    check("8. run_pp_eval.sh: bash -n, stages, sums", bool(ok), rb.stderr[-200:])
    print(f"{N[0] - len(FAILS)}/{N[0]} ok" + (f"; FAILED: {FAILS}" if FAILS else ""), flush=True)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
