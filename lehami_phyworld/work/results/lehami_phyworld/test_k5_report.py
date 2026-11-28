"""CPU tests of k5_report.py (notes/lehami.md, "K5"; Coder 2026-11-27). Made-up facts, and the stored LH-P evaluations as stand-ins for K5 files
(values already in the LH-P report); nothing of K5 is read.

  CUDA_VISIBLE_DEVICES= le-wm/.venv/bin/python -I results/lehami_phyworld/test_k5_report.py      (also run by test_k5.py, part E)

rule 3 (place of a failure) on every branch, H-K5a and H-K5b on made-up facts and bootstrap results, the bootstrap of report_runs on made-up per-video values,
and build / report_md / main with stand-in files (the K5 name finds its own K0 json and its own evaluation file).
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402

import k5_report as K5  # noqa: E402
import lh_common as C  # noqa: E402

N = [0, 0]


def ok(cond, msg):
    print(("ok   " if cond else "FAIL ") + msg, flush=True)
    N[0 if cond else 1] += 1


def g(g1, g2):
    return {"real_frame_readout": g1, "id_one_step": g2, "passed": g1 and g2}


def rules():
    Y, NQ = {"G1": True, "S": True}, {"G1": True, "S": False}
    ok(K5.place(g(True, True), "pass", NQ) == (K5.PLACE_OK, []), "rule 3: a checkpoint that passes the gate has no failure place")
    ok(K5.place(g(False, True), "FAIL", NQ) == (K5.PLACE_NR, []), "rule 3: rule 2 not passed -> not read")
    ok(K5.place(g(True, False), "pass", NQ) == (K5.PLACE_Q, ["S"]), "rule 3: q misses S -> projector·q side (with the item)")
    ok(K5.place(g(False, False), "pass", {"G1": False, "S": False}) == (K5.PLACE_Q, ["G1", "S"]), "rule 3: q misses G1 and S -> projector·q side, both items")
    ok(K5.place(g(True, False), "pass", Y) == (K5.PLACE_P, []), "rule 3: q passes both, gate 2 misses -> predictor side")
    ok(K5.place(g(False, True), "pass", Y) == (K5.PLACE_U, []), "rule 3: q passes, gate 2 passes, gate 1 misses -> 가를 수 없음")
    ok(K5.place(None, "pass", Y) == ("-", []), "rule 3: no evaluation -> '-'")
    f = lambda r2, gg: {"rule2": r2, "gate": gg}
    h = K5.hypothesis_a({"A": f("pass", g(True, True)), "B": f("pass", g(True, True)), "C": f("pass", g(False, False))})
    ok(h["verdict"] == "맞음" and h["prediction"]["arms_meeting"] == ["A", "B"], "H-K5a: A and B pass gates 1 and 2 -> 맞음")
    h = K5.hypothesis_a({"A": f("pass", g(True, False)), "B": f("pass", g(False, False)), "C": f("pass", g(True, False))})
    ok(h["verdict"] == "반박", "H-K5a: all three miss gate 2 -> 반박")
    h = K5.hypothesis_a({"A": f("pass", g(True, False)), "B": f("FAIL", g(False, False)), "C": f("pass", g(True, False))})
    ok(h["verdict"] == "가르지 못함" and not h["all_three_passed_rule2"], "H-K5a: one arm fails rule 2 -> 'all three' not met -> 가르지 못함")
    h = K5.hypothesis_a({"A": f("pass", g(True, True)), "B": f("FAIL", g(True, True)), "C": f("pass", g(False, True))})
    ok(h["verdict"] == "가르지 못함" and h["prediction"]["arms_meeting"] == ["A"], "H-K5a: a gate pass of an arm that failed rule 2 is not counted")
    allok = {(a, s): True for a in "ABC" for s in (0, 1)}
    up, down, mix = {"diff": 0.2, "lo": 0.1, "hi": 0.3, "videos": 9}, {"diff": -0.2, "lo": -0.3, "hi": -0.1, "videos": 9}, {"diff": 0.0, "lo": -0.1, "hi": 0.1, "videos": 9}
    ok(K5.hypothesis_b(allok, {0: up, 1: up})["verdict"] == "맞음", "H-K5b: both seeds above 0 -> 맞음")
    ok(K5.hypothesis_b(allok, {0: down, 1: down})["verdict"] == "반박", "H-K5b: both seeds below 0 -> 반박")
    ok(K5.hypothesis_b(allok, {0: up, 1: mix})["verdict"] == "가르지 못함", "H-K5b: one seed's interval holds 0 -> 가르지 못함")
    ok(K5.hypothesis_b({**allok, ("A", 1): False}, {0: up, 1: up})["verdict"] == "가르지 못함" and not K5.hypothesis_b({**allok, ("A", 1): False}, {0: up, 1: up})["readable"],
       "H-K5b: A misses the gate in seed 1 -> not readable, 가르지 못함")
    ok(K5.hypothesis_b(allok, {0: up, 1: None})["verdict"] == "가르지 못함", "H-K5b: seed 1 missing -> 가르지 못함")
    b = K5.RR.boot(np.array([1.0, 2.0, 3.0, np.nan]), np.array([0.5, 1.5, 2.5, 1.0]), n=200)
    ok(abs(b["diff"] - 0.5) < 1e-12 and b["videos"] == 3 and b["lo"] == b["hi"] == 0.5, "report_runs.boot: paired, NaN videos dropped, constant difference -> zero-width interval")


def report(tmp):
    import test_k2 as T2
    D = T2.MR.analyse(T2.DINOWM)
    ins = D["ok"]["real"]
    saved = (K5.eval_path, K5.run_dir, K5.log_dir, T2.K2.ck_name)
    lhp = lambda a, s, st: C.RUNS / f"arm{a}_s{s}" / f"eval_step{st}" / f"eval_step{st}.npz"
    K5.eval_path = lambda a, s, st, kind="k5": lhp(a, s, st) if kind in ("k5", "lhp") else Path("/nonexistent.npz")
    K5.run_dir = lambda a, s: C.TRAIN_RUNS / f"arm{a}_s{s}"
    K5.log_dir = lambda a, s: C.RUNS / f"arm{a}_s{s}"
    T2.K2.ck_name = K5.ck_name   # synth writes the K0 jsons under the K5 names
    try:
        d1 = tmp / "k0"
        T2.synth(d1, ins, {a: (0.98, T2.sp(5.2, 0.9, 0.99)) for a in "ABC"})
        d = K5.build(d1, ins, boot=200, only={("A", 0), ("B", 0), ("C", 0)})
        ok(all(d["cmp"][K5.ck_name(a, 0, 61170)]["verdict"] == "pass" for a in "ABC"), "rule 2: every stand-in checkpoint passes with the stored values as its q (the K5 name finds its own evaluation)")
        same = all(d["places"][(a, 0)]["place"] == K5.place(d["places"][(a, 0)]["gate"], d["places"][(a, 0)]["rule2"], d["places"][(a, 0)]["q"])[0] for a in "ABC")
        ok(same and all(d["places"][(a, 0)]["cls"] == {"G1": True, "S": True} for a in "ABC"), "rule 3 in build: the place follows the gate, rule 2 and the q items; CLS items from the K0 json")
        ok(d["hyp_b"]["verdict"] == "가르지 못함" and not d["hyp_b"]["readable"], "H-K5b with seed 0 only: not readable")
        ns = argparse.Namespace(value_tol=0.01, dinowm=T2.DINOWM, allow_gpu_mismatch=False)
        md = K5.report_md(d, ns)
        ok(all(s in md for s in ("## 장치와 고정 확인", "## K5 의 행", "## 규칙 2", "## 규칙 3", "## 규칙 1", "## 가설 H-K5a", "## 가설 H-K5b")) and "K5 A_s0" in md and "LH-P A_s0" in md,
           "the md has every section, the K5 rows next to the LH-P rows")
        T2.synth(tmp / "k0b", ins, {a: (0.98, T2.sp(5.2, 0.9, 0.99)) for a in "ABC"},
                 perturb={K5.ck_name("B", 0, 61170): lambda j: j["features"]["proj"]["speeds"]["fast"].__setitem__("real", j["features"]["proj"]["speeds"]["fast"]["real"] + 0.5)})
        dd = K5.build(tmp / "k0b", ins, boot=200, only={("A", 0), ("B", 0), ("C", 0)})
        ok(dd["cmp"][K5.ck_name("B", 0, 61170)]["verdict"] == "FAIL" and dd["places"][("B", 0)]["place"] in (K5.PLACE_NR, K5.PLACE_OK)
           and "B" not in dd["hyp_a"]["passed_rule2"], "a checkpoint whose q is not reproduced (rule 2 FAIL) is not read for rule 3 or H-K5a")
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
        code = ("import sys; from pathlib import Path; sys.path.insert(0, %r); import k5_report as K; import lh_common as C; "
                "K.eval_path = lambda a, s, st, kind='k5': (C.RUNS / f'arm{a}_s{s}' / f'eval_step{st}' / f'eval_step{st}.npz') if kind in ('k5', 'lhp') else Path('/nonexistent.npz'); "
                "K.run_dir = lambda a, s: C.TRAIN_RUNS / f'arm{a}_s{s}'; K.log_dir = lambda a, s: C.RUNS / f'arm{a}_s{s}'; "
                "sys.argv = ['k5_report.py', '--out', %r, '--k0', %r, '--boot', '200']; K.main()" % (str(HERE), str(tmp / "out"), str(d1)))
        r = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, env=env)
        R = json.loads((tmp / "out" / "k5_report.json").read_text()) if (tmp / "out" / "k5_report.json").exists() else {}
        ok(r.returncode == 0 and (tmp / "out" / "k5_report.md").exists() and set(R) >= {"rule2", "rule3", "H-K5a", "H-K5b", "arms", "frozen_check", "sha256"},
           f"k5_report.py runs and writes k5_report.md and k5_report.json (exit {r.returncode}) " + (r.stderr[-300:] if r.returncode else ""))
        ok(R.get("H-K5b", {}).get("B_minus_A", {}).get("1") is not None if (C.RUNS / "armA_s1").exists() and (C.RUNS / "armB_s1").exists() else True,
           "main with both seeds' stand-ins: the paired bootstrap B - A of seed 1 is there")
    finally:
        K5.eval_path, K5.run_dir, K5.log_dir, T2.K2.ck_name = saved


def run_all():
    N[0] = N[1] = 0
    rules()
    with tempfile.TemporaryDirectory(dir=str(C.RUNS)) as t:
        report(Path(t))
    return N[0], N[1]


if __name__ == "__main__":
    o, b = run_all()
    print(f"{o} ok, {b} failed")
    sys.exit(1 if b else 0)
