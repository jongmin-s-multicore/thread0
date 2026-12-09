"""More tests of the long-rollout report (lr_eval.py report and lr_eval_v2.py report; design results/lab/design/20261208_long_rollout/design.md 4-6, 12, 13, 14; Lab 2026-12-08;
Coder2, beside Coder0's tests/test_lr_eval.py, which covers the constants, clip_windows, vgen_actions and the large side's main path). CPU, made-up prep and
eval files (n 5-7 episodes) in a temporary folder, one folder per case (the report never overwrites). Only pass / fail is printed (a failing check prints its
made-up numbers, never a real run's).
Every case runs twice: version 1 (lr_eval.py, d(k) from the episode sums of Real px, design 4 as written) and version 2 (lr_eval_v2.py, Coder0, d(k) from the
episode means; used only if the Designer reads R_s as the mean). The two differ only when the two sets have different episode numbers (case 3).
  1 SHA256SUMS_lr_eval_more holds this file and its README; lr_eval.py and lr_eval_v2.py are the files of SHA256SUMS_lr_eval and SHA256SUMS_lr_eval_v2
  2 small side (a010 against the edge a060): g = +ln P_roll (the cloth grown toward the range gives g > 0 and u > 0); u(W) and D_B-C equal an independent
    computation; mark "C 가 덜 옮긴다"
  3 unequal episode numbers (a010 n 5, a060 n 7, ind 6; design 13 (다) drops unstable episodes): episodes and edge_episodes are written; the interval of D_B-C
    equals an independent bootstrap with a new default_rng(0), the out-of-range set drawn first, then the edge set (and differs from the edge-first order);
    d(k) is the log ratio of the Real px sums in version 1 and of the per-episode means in version 2 (with equal n, case 2, the two agree)
  4 B with one seed left after G-long in W3 (B s1, s2 fail on ind): B W3 "읽지 않음 (범위 안 gate, W3)" with seeds [3], and the a420 W3 mark is that reason; M needs
    one seed (M s0, s1 fail, M s2 is read)
  5 marks by window on a420: W1 u_C = u_B -> "다르지 않다"; W2 u_C > u_B for every seed pair -> "C 가 더 옮긴다"; W3 D = +0.3 but one C seed above every B
    seed -> "가르지 못함" (the nine-pair rule of design 12.1)
  6 V-read-long: a420's Enc-Dec 0.8 x Real in W2 -> V-read-long false, mark "읽지 않음 (V-read 나 V-real)"; a160's Enc-Dec 1.2 x Real in W3 -> a420 W3
    "읽지 않음 (끝 크기)"; W1 read
  7 V-cont without m4f_values.json: present false, and the report still runs; version 2 writes report_v2/values.json with "version" lr_eval_v2
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
         envs/dino_wm/bin/python results/long_rollout/tests/test_lr_eval_more.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
LR = HERE.parent
ROOT = LR.parents[1]
PY = ROOT / "envs" / "dino_wm" / "bin" / "python"
base = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
TD = Path(tempfile.mkdtemp(prefix="lr_eval_more_", dir=base))
FAILS, N = [], [0]


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-600:]})" if info and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def run_case(case, ver):
    d = TD / f"{case}_{ver}"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", DINO_WORK=str(ROOT), OMP_NUM_THREADS="2", LR_STORE=str(d / "store"), LR_RUNS=str(d / "runs"),
               LR_DATA=str(d / "data"), LR_M4F_VALUES=str(d / "m4f_values.json"))
    p = subprocess.run([str(PY), "-c", CODE, str(LR), case, ver], capture_output=True, text=True, env=env, cwd=str(TD))
    line = [l for l in p.stdout.split("\n") if l.startswith("RESULT ")]
    return json.loads(line[-1][7:]) if line else {"stderr": p.stderr[-800:]}


CODE = r'''
import json, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
import lr_eval as E
import lr_eval_v2 as E2
case, ver = sys.argv[2], sys.argv[3]
store, runs = E.LR_STORE, E.LR_RUNS
store.mkdir(parents=True); (runs / "eval").mkdir(parents=True)
K0, K1 = E.C4, E.C4 + E.H                     # model frames 4..53 = k 1..50
WIN = {w: (E.C4 - 1 + lo, E.C4 - 1 + hi + 1) for w, (lo, hi) in E.WINDOWS.items()}   # frame slices of the windows


def prep(s, real, encdec=None):
    real = np.asarray(real, float)
    n = len(real)
    np.savez(store / f"prep_{s}.npz", names=np.array([f"episode_{i:05d}.mp4" for i in range(n)]), numbers=np.arange(n), px_real=real,
             px_encdec=(real.copy() if encdec is None else encdec), raw_act=np.zeros((n, 276, 6), np.float32))


def flat(v, n):
    return np.full((n, 56), float(v))


def roll(base, factor_by_window):
    """rollout px = base x factor in each window's frames (NaN outside frames 4-53)"""
    px = np.full(base.shape, np.nan)
    for w, (a, b) in WIN.items():
        px[:, a:b] = base[:, a:b] * factor_by_window[w]
    return px


def write_eval(row, k, arr):
    np.savez(runs / "eval" / f"{row}_s{k}.npz", meta=np.array(json.dumps({"V-repro": {"passed": True}})), **arr)


def report():
    if ver == "v1":
        assert E.main(["report"]) == 0
        return json.load(open(runs / "report" / "values.json"))
    assert E2.main(["report"]) == 0
    assert not (runs / "report").exists()
    return json.load(open(runs / "report_v2" / "values.json"))


def draws(ns, ne, D, edge_first=False):
    rng = np.random.default_rng(0)
    Ws, We = np.ones((D + 1, ns)), np.ones((D + 1, ne))
    first, second = (We, Ws) if edge_first else (Ws, We)
    first[1:] = rng.multinomial(first.shape[1], np.full(first.shape[1], 1.0 / first.shape[1]), size=D)
    second[1:] = rng.multinomial(second.shape[1], np.full(second.shape[1], 1.0 / second.shape[1]), size=D)
    return Ws, We


out = {}
if case in ("small", "unequal"):
    ns, ne = (6, 6) if case == "small" else (5, 7)
    rs = 50.0 * (1 + 0.1 * np.arange(ns))            # a010 Real px per episode (constant over frames)
    re = 100.0 * (1 + 0.05 * np.arange(ne))          # a060
    prep("a010", np.repeat(rs[:, None], 56, 1)); prep("a060", np.repeat(re[:, None], 56, 1)); prep("ind", flat(200, 6))
    U = {"C": 0.3, "B": 0.6, "M": 0.45}
    L2 = np.log(2.0)
    for row, seeds in E.SEEDS.items():
        for k in seeds:
            f = {w: np.exp(U[row] * L2) for w in E.WINDOWS}          # grown toward the range: P = 2^u > 1
            write_eval(row, k, {"px/roll/a010": roll(np.repeat(rs[:, None], 56, 1), f), "px/roll/a060": roll(np.repeat(re[:, None], 56, 1), {w: 1.0 for w in E.WINDOWS}),
                                "px/roll/ind": roll(flat(200, 6), {w: 1.0 for w in E.WINDOWS})})
    V = report()
    r = V["sizes"]["a010"]
    g_pos = all(x is not None and x > 0 for row in E.SEEDS for k in E.SEEDS[row] for x in r["rows"][f"{row}_s{k}"]["g_k"])
    # independent: g = u ln 2 for every k; d = |ln(sum_w Rs / sum_w Re)| with the report's sums; u(W) = g / d
    def dd(Ws, We):
        if ver == "v1":
            return np.abs(np.log((Ws @ rs) / (We @ re)))
        return np.abs(np.log(((Ws @ rs) / Ws.sum(1)) / ((We @ re) / We.sum(1))))
    Ws, We = draws(ns, ne, E.DRAWS)
    d_sum = np.abs(np.log((Ws @ rs) / (We @ re)))
    d_ver = dd(Ws, We)
    uB, uC = U["B"] * L2 / d_ver, U["C"] * L2 / d_ver
    Dd = uB - uC
    lo, hi = np.percentile(Dd[1:], [2.5, 97.5])
    Wa, Wb = draws(ns, ne, E.DRAWS, edge_first=True)
    Dx = (U["B"] - U["C"]) * L2 / dd(Wa, Wb)
    lo2, hi2 = np.percentile(Dx[1:], [2.5, 97.5])
    got = r["D_B_minus_C"]["W1"]["D"]
    d_mean = abs(np.log(rs.mean() / re.mean()))
    out = {"g_pos": g_pos, "u_pos": all(r["rows"][f"C_s{k}"]["u"][w]["value"] > 0 for k in E.SEEDS["C"] for w in E.WINDOWS),
           "uC_eq": all(abs(r["rows"][f"C_s{k}"]["u"][w]["value"] - uC[0]) < 1e-9 for k in E.SEEDS["C"] for w in E.WINDOWS),
           "D_eq": bool(abs(got["value"] - Dd[0]) < 1e-9), "band_eq": bool(abs(got["lo"] - lo) < 1e-9 and abs(got["hi"] - hi) < 1e-9),
           "order_matters": bool(abs(lo - lo2) > 1e-6 or abs(hi - hi2) > 1e-6),
           "marks": V["marks"]["a010"], "episodes": [r["episodes"], r["edge_episodes"]],
           "d_is_mean_ratio": all(abs(x - d_mean) < 1e-9 for x in r["d_k"]), "d_is_sum_ratio": all(abs(x - d_sum[0]) < 1e-9 for x in r["d_k"])}
elif case in ("bseed", "marks", "vread"):
    n = 6
    real = {"a160": 300.0, "ind": 200.0, "a420": 600.0}
    for s, v in real.items():
        ed = None
        if case == "vread" and s == "a420":
            ed = flat(v, n); ed[:, slice(*WIN["W2"])] *= 0.8
        if case == "vread" and s == "a160":
            ed = flat(v, n); ed[:, slice(*WIN["W3"])] *= 1.2
        prep(s, flat(v, n), ed)
    d = np.log(2.0)
    if case == "marks":
        U = {("C", 0): (0.5, 0.8, 0.2), ("C", 1): (0.5, 0.8, 0.2), ("C", 2): (0.5, 0.8, 0.8),
             ("B", 1): (0.5, 0.5, 0.7), ("B", 2): (0.5, 0.5, 0.7), ("B", 3): (0.5, 0.5, 0.7)}
        U.update({("M", k): (0.5, 0.5, 0.5) for k in E.SEEDS["M"]})
    else:
        U = {(row, k): {"C": (0.5,) * 3, "B": (0.8,) * 3, "M": (0.6,) * 3}[row] for row in E.SEEDS for k in E.SEEDS[row]}
    for row, seeds in E.SEEDS.items():
        for k in seeds:
            u = dict(zip(E.WINDOWS, U[(row, k)]))
            ind_f = {w: 1.0 for w in E.WINDOWS}
            if case == "bseed" and (row, k) in (("B", 1), ("B", 2), ("M", 0), ("M", 1)):
                ind_f["W3"] = 2.0                                    # e = ln 2 > 0.20 on ind in W3
            ed420 = flat(600.0, n)
            if case == "vread":
                ed420[:, slice(*WIN["W2"])] *= 0.8
            write_eval(row, k, {"px/roll/a420": roll(ed420, {w: np.exp(-u[w] * d) for w in E.WINDOWS}),
                                "px/roll/a160": roll(flat(300.0, n), {w: 1.0 for w in E.WINDOWS}), "px/roll/ind": roll(flat(200.0, n), ind_f)})
    if case != "vread":
        seeds = {str(k): {"C_u_roll": {"value": 0.5}} for k in range(3)}
        json.dump({"sizes": {"pr420/a420": {"seeds": seeds, "base_u_roll": {"DINO-WM mid4": {"value": 0.8}}}}}, open(E.M4F_VALUES, "w"))
    V = report()
    r = V["sizes"]["a420"]
    out = {"marks": V["marks"]["a420"], "row_values": r["row_values"], "sets": V["checks"]["sets"], "D_M_W3": "W3" in r["D_M_minus_C"],
           "vcont_present": V["checks"]["V-cont"]["present"], "version": V.get("version")}
print("RESULT " + json.dumps(out))
'''


def t1():
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_lr_eval_more", "SHA256SUMS_lr_eval", "SHA256SUMS_lr_eval_v2"], cwd=LR, capture_output=True, text=True)
    check("1 sha256 of SHA256SUMS_lr_eval_more, _lr_eval and _lr_eval_v2", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(LR / "SHA256SUMS_lr_eval_more") if l.strip()}
    check("1 SHA256SUMS_lr_eval_more files", names == {"tests/test_lr_eval_more.py", "README_lr_eval_more.md"}, names)


def t2(v):
    r = run_case("small", v)
    check(f"2 {v} small side: g_k > 0 and u > 0 for every row-seed", r.get("g_pos") is True and r.get("u_pos") is True, r)
    check(f"2 {v} small side: u_C(W) and D_B-C equal the independent computation", r.get("uC_eq") is True and r.get("D_eq") is True, r)
    check(f"2 {v} small side: marks 'C 가 덜 옮긴다' in W1-W3", r.get("marks") == {w: "C 가 덜 옮긴다" for w in ("W1", "W2", "W3")}, r)
    check(f"2 {v} equal n: d(k) of sums and of means agree", r.get("d_is_mean_ratio") is True and r.get("d_is_sum_ratio") is True, r)


def t3(v):
    r = run_case("unequal", v)
    check(f"3 {v} unequal n: episodes 5, edge_episodes 7", r.get("episodes") == [5, 7], r)
    check(f"3 {v} unequal n: the D_B-C interval equals the bootstrap with the out-of-range set first",
          r.get("D_eq") is True and r.get("band_eq") is True and r.get("order_matters") is True, r)
    if v == "v1":
        check("3 v1 unequal n: d(k) is the log ratio of the Real px sums (not of the means)", r.get("d_is_sum_ratio") is True and r.get("d_is_mean_ratio") is False, r)
    else:
        check("3 v2 unequal n: d(k) is the log ratio of the per-episode mean Real px (not of the sums)",
              r.get("d_is_mean_ratio") is True and r.get("d_is_sum_ratio") is False, r)


def t4(v):
    r = run_case("bseed", v)
    rv = r.get("row_values", {})
    b3, m3 = rv.get("B", {}).get("W3", {}), rv.get("M", {}).get("W3", {})
    check(f"4 {v} B W3 unread with one seed left", b3.get("read") is False and b3.get("seeds") == [3] and b3.get("reason") == "읽지 않음 (범위 안 gate, W3)", r)
    check(f"4 {v} a420 W3 mark is the B reason; W1, W2 read", r.get("marks", {}).get("W3") == "읽지 않음 (범위 안 gate, W3)"
          and r.get("marks", {}).get("W1") == "C 가 덜 옮긴다" and r.get("marks", {}).get("W2") == "C 가 덜 옮긴다", r)
    check(f"4 {v} M W3 read on seed 2 alone (one seed is enough for M)", m3.get("read") is True and m3.get("seeds") == [2] and r.get("D_M_W3") is True, r)


def t5(v):
    r = run_case("marks", v)
    check(f"5 {v} marks: W1 다르지 않다, W2 C 가 더 옮긴다, W3 가르지 못함",
          r.get("marks") == {"W1": "다르지 않다", "W2": "C 가 더 옮긴다", "W3": "가르지 못함"}, r)


def t6_7(v):
    r = run_case("vread", v)
    s = r.get("sets", {})
    check(f"6 {v} V-read-long flags: a420 W2 false, a160 W3 false, a420 W1 true",
          s.get("a420", {}).get("W2", {}).get("V-read-long_passed") is False and s.get("a160", {}).get("W3", {}).get("V-read-long_passed") is False
          and s.get("a420", {}).get("W1", {}).get("V-read-long_passed") is True, r)
    check(f"6 {v} marks: W1 read, W2 읽지 않음 (V-read 나 V-real), W3 읽지 않음 (끝 크기)",
          r.get("marks") == {"W1": "C 가 덜 옮긴다", "W2": "읽지 않음 (V-read 나 V-real)", "W3": "읽지 않음 (끝 크기)"}, r)
    check(f"7 {v} V-cont without the file: present false", r.get("vcont_present") is False, r)
    check(f"7 {v} values.json version", r.get("version") == (None if v == "v1" else "lr_eval_v2"), r)


try:
    for t, args in [(t1, ())] + [(t, (v,)) for v in ("v1", "v2") for t in (t2, t3, t4, t5, t6_7)]:
        try:
            t(*args)
        except Exception as e:  # noqa: BLE001
            check(f"{t.__name__}{args} raised", False, f"{type(e).__name__}: {e}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
