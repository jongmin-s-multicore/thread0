"""Tests of rs_report_v3.py (the three-seed report; design 14.2 and 15, Engineer criteria C3-1 .. C3-8; Coder 2026-12-03). dino_wm env, CPU.
Made-up evaluation files only (the layout of test_rs.py 5b); no result value is printed or kept.
  1. mark_seeds by hand cases: three seeds (참 with two >= tau and none < 0.05; one < 0.05 blocks 참; 거짓 with two < 0.05 and none >= tau, a D <= -tau counted
     as < 0.05; 가를 수 없음; the reverse sentence and its block by a D > -0.05), N = (max - min) * 2/3 = the mean of the three pairs, the larger arm; tau =
     max(0.15, 2N); boundaries >= tau and < 0.05 exactly; two seeds (any two, both rule, N = the pair difference); one seed (N_u, "seed 하나 (예비)", N_u None);
     no seed -> 읽지 않음; a missing value -> 가를 수 없음
  2. mark_seeds against a separate rule written from the design's text on a grid around tau, 0.05, -tau, -0.05 (+-1e-9) and random values, 0-3 seeds
  3. readable: gate failing / missing files / Colab V-token, V-env missing or failed -> not read, with the reasons; seed 1 needs no V check
  4. the report end to end on made-up files: three seeds (equal arms -> D 0 -> 거짓, path 14.2); the values passed to the mark are the arms' seed values
     (offsets added per arm and seed give D and the mark of mark_seeds); seed 2 without folders -> two seeds (5), seed 2 "끝나지 않음"; V-env failed on seed 0
     -> seed 0 unread; R-TF seed 1 diverged ("PT-TF" in run_status) -> unread for both hypotheses; the card lines from the meta and the fixed sentence, a card
     note when the meta does not match; four files of a seed stop; never overwritten; sources.json lists the links
  (cwd thread0-clothsize, source repro/env.sh) CUDA_VISIBLE_DEVICES= python3 $DINO_WORK/results/lab/shared/coder/run_test_clean.py -- python -I $DINO_WORK/results/ptc_split/tests/test_rs_v3.py
"""
import itertools
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("LP_ROOT") or os.environ.get("DINO_WORK") or HERE.parents[2])
TD = Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR") or str(ROOT / "runs")))
for k, d in (("LC6P_EVTOK", "evtok"), ("LC6P_DEC", "dec"), ("LC6P_RUNS", "runs6"), ("LC6P_CACHE", "cache")):
    os.environ[k] = str(TD / d)
os.environ["LC6P_STATS"] = str(TD / "stats.npz")
sys.path.insert(0, str(HERE.parent))
import rs_report_v3 as V3  # noqa: E402

L6 = V3.L6
import lc6p_common as P  # noqa: E402

N, FAILS = [0], []
T_, F_, U_, NR = V3.TRUE, V3.FALSE, V3.UNDET, V3.NOTREAD


def check(name, cond, detail=""):
    N[0] += 1
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail else ""), flush=True)
    if not cond:
        FAILS.append(name)


def ms(hi, lo, read, n_u=None):
    return V3.mark_seeds(hi, lo, read, "rev", n_u)


def t1_hand():
    z = {0: 0.0, 1: 0.0, 2: 0.0}
    ok = ms({0: 0.5, 1: 0.5, 2: 0.0}, z, [0, 1, 2])["mark"] == U_          # N = 0.5*2/3 -> tau 0.667 > 0.5
    r = ms({0: 0.30, 1: 0.30, 2: 0.30}, z, [0, 1, 2])
    ok &= r["mark"] == T_ and abs(r["threshold"] - 0.15) < 1e-15 and r["path"] == V3.PATHS[3]
    ok &= ms({0: 0.30, 1: 0.30, 2: 0.29}, {0: 0, 1: 0, 2: 0}, [0, 1, 2])["mark"] == T_           # N 0.00667 -> tau 0.15
    ok &= ms({0: 0.30, 1: 0.30, 2: 0.10}, z, [0, 1, 2])["threshold"] > 0.26                       # N = 0.2*2/3
    hi = {0: 0.40, 1: 0.40, 2: 0.04}
    ok &= ms(hi, z, [0, 1, 2])["mark"] == U_                                                       # tau 0.48 > 0.40, one < 0.05: not 거짓 either
    hi = {0: 0.20, 1: 0.21, 2: 0.04}                                                               # N = 0.17*2/3 = 0.1133 -> tau 0.2267
    ok &= ms(hi, z, [0, 1, 2])["mark"] == U_
    ok &= ms({0: 0.0, 1: 0.01, 2: 0.2}, z, [0, 1, 2])["mark"] == F_                               # N 0.1333 tau 0.2667: two < 0.05, none >= tau
    r = ms({0: 0.0, 1: 0.01, 2: 0.3}, z, [0, 1, 2])                                                # N 0.2, tau 0.4: two < 0.05, none >= tau
    ok2 = r["mark"] == F_ and abs(r["N"] - 0.2) < 1e-12
    r = ms({0: -0.3, 1: -0.3, 2: -0.3}, z, [0, 1, 2])
    ok2 &= r["mark"] == F_ and r.get("reverse") == "rev"                                           # D <= -tau counts as < 0.05
    r = ms({0: -0.3, 1: -0.3, 2: 0.0}, {0: 0, 1: 0, 2: -0.04}, [0, 1, 2])                          # D_2 = 0.04 > -0.05: no reverse
    ok2 &= "reverse" not in r
    r = ms({0: 0.15, 1: 0.15, 2: 0.15}, z, [0, 1, 2])
    ok2 &= r["mark"] == T_                                                                          # boundary D = tau exactly
    r = ms({0: 0.05, 1: 0.05, 2: 0.05}, z, [0, 1, 2])
    ok2 &= r["mark"] == U_                                                                          # 0.05 is not < 0.05
    lo = {0: 0.0, 1: 0.3, 2: 0.0}
    r = ms({0: 0.0, 1: 0.0, 2: 0.0}, lo, [0, 1, 2])
    ok2 &= abs(r["N"] - 0.2) < 1e-12                                                                # the larger arm (lo)
    check("1a. three seeds: 참 / 거짓 / 가를 수 없음, N = mean of three pairs (larger arm), tau = max(0.15, 2N), signed D, reverse rule, boundaries", ok and ok2)
    r = ms({0: 0.4, 2: 0.4}, {0: 0.0, 2: 0.1}, [0, 2])
    ok = r["path"] == V3.PATHS[2] and abs(r["N"] - 0.1) < 1e-12 and abs(r["threshold"] - 0.2) < 1e-12 and r["mark"] == T_
    ok &= ms({1: 0.4, 2: 0.1}, {1: 0.0, 2: 0.0}, [1, 2])["mark"] == U_                              # N 0.3 -> tau 0.6
    ok &= ms({1: 0.0, 2: 0.0}, {1: 0.0, 2: 0.0}, [1, 2])["mark"] == F_
    r = ms({0: -0.3, 1: -0.3}, {0: 0.0, 1: 0.0}, [0, 1])
    ok &= r["mark"] == F_ and r.get("reverse") == "rev"
    check("1b. two seeds (any two): both rule, N = the pair difference", ok)
    r = ms({1: 0.5}, {1: 0.0}, [1], 0.1)
    ok = r["mark"] == T_ and r["prelim"] == V3.PRELIM and abs(r["threshold"] - 0.2) < 1e-12 and r["path"] == V3.PATHS[1]
    ok &= ms({2: 0.1}, {2: 0.0}, [2], 0.01)["mark"] == U_ and ms({2: 0.04}, {2: 0.0}, [2], 0.01)["mark"] == F_
    r = ms({2: -0.2}, {2: 0.0}, [2], 0.01)
    ok &= r["mark"] == F_ and r.get("reverse") == "rev"
    ok &= ms({1: 0.5}, {1: 0.0}, [1], None)["mark"] == U_
    ok &= ms({}, {}, [])["mark"] == NR and ms({0: None, 1: 0.1}, {0: 0, 1: 0}, [0, 1])["mark"] == U_
    check("1c. one seed (N_u, 예비, N_u None), no seed -> 읽지 않음, missing value -> 가를 수 없음", ok)


def ref_rule(hi, lo, read, n_u):
    """written from the design text (14.2, 5, 11) without V3's code"""
    if not read:
        return NR, False
    D = [hi[s] - lo[s] for s in read]
    if len(read) == 1:
        tau = max(0.15, 2 * n_u)
        return (T_ if D[0] >= tau else F_ if D[0] < 0.05 else U_), D[0] <= -tau
    def nn(u):
        v = [u[s] for s in read]
        return (max(v) - min(v)) * (2 / 3 if len(read) == 3 else 1)
    tau = max(0.15, 2 * max(nn(hi), nn(lo)))
    if len(read) == 2:
        return (T_ if all(d >= tau for d in D) else F_ if all(d < 0.05 for d in D) else U_), all(d <= -tau for d in D)
    up, low = sum(d >= tau for d in D), sum(d < 0.05 for d in D)
    rv = sum(d <= -tau for d in D) >= 2 and not any(d > -0.05 for d in D)
    return (T_ if up >= 2 and low == 0 else F_ if low >= 2 and up == 0 else U_), rv


def t2_grid():
    rng = np.random.default_rng(7)
    bad, n = [], 0
    eps = 1e-9
    cases = []
    for k in (0, 1, 2, 3):
        for read in itertools.combinations((0, 1, 2), k):
            for _ in range(400):
                lo = {s: float(rng.normal(0, 0.02)) for s in read}
                hi = {}
                # small spread so tau = 0.15 often; place D near the boundaries
                for s in read:
                    base = rng.choice([0.15, 0.05, -0.15, -0.05, 0.0, 0.3, -0.3, float(rng.normal(0, 0.3))])
                    hi[s] = lo[s] + float(base) + float(rng.choice([-eps, 0.0, eps, -2 * eps, 2 * eps]))
                cases.append((hi, lo, list(read), float(abs(rng.normal(0, 0.05)))))
            for _ in range(200):
                lo = {s: float(rng.normal(0, 0.3)) for s in read}
                hi = {s: float(rng.normal(0, 0.5)) for s in read}
                cases.append((hi, lo, list(read), float(abs(rng.normal(0, 0.2)))))
    for hi, lo, read, nu in cases:
        n += 1
        r = V3.mark_seeds(hi, lo, read, "rev", nu)
        want, rv = ref_rule(hi, lo, read, nu)
        # exact ties at tau can differ in the last bit between the two N formulas; skip only those within 1e-13 of tau
        if r["mark"] != want or bool(r.get("reverse")) != rv:
            tau = r.get("threshold")
            near = tau is not None and any(abs(abs(hi[s] - lo[s]) - tau) < 1e-13 for s in read)
            if not near:
                bad.append((hi, lo, read, r["mark"], want))
    check("2. mark_seeds = a rule written from the design text on a boundary grid (+-1e-9) and random values, 0-3 seeds", not bad, f"{len(bad)} of {n} differ")


def t3_readable():
    v_ok = {0: {"V-token": True, "V-env": True}, 2: {"V-token": True, "V-env": True}}
    ok = V3.readable(0, True, True, ("a", "b"), v_ok) == (True, [])
    ok &= V3.readable(1, True, True, ("a", "b"), {}) == (True, [])
    r = V3.readable(2, True, False, ("R-TF", "PT-C"), v_ok)
    ok &= not r[0] and "PT-C" in r[1][0]
    r = V3.readable(2, None, True, ("R-TF", "PT-C"), {2: {"V-token": None, "V-env": False}})
    ok &= not r[0] and any("끝나지 않음" in w for w in r[1]) and "V-token 기록 없음" in r[1] and "V-env 실패" in r[1]
    check("3. readable: gate, missing files, Colab V-token / V-env (seed 1 needs none), reasons", ok)


def made_up(base):
    counts = np.load(P.COUNTS, allow_pickle=False)
    Ls = P.L
    real = {k: np.asarray(counts[f"px/{k}"], np.float64) for k in Ls.SETS}
    rng = np.random.default_rng(0)
    st0 = base / "here" / "lc6" / "stage0"
    st0.mkdir(parents=True)
    np.savez(st0 / "vread.npz", **{f"px_pair/{k}": real[k] for k in Ls.SETS})
    json.dump({"sets": {k: {"in_band": {"D0": True, "D1": True, "pair": True}} for k in Ls.SETS}}, open(st0 / "vread.json", "w"))
    json.dump({"V-ref": {"G1_all": True, "G2_all": True, "G3_all": True}}, open(st0 / "stage0.json", "w"))
    np.savez(st0 / "dino_c4.npz", x=np.zeros(1))
    json.dump({}, open(st0 / "dino_c4.json", "w"))
    copy = {}
    for k in Ls.SETS:
        c = np.full((len(real[k]), 13), np.nan)
        c[:, 1:] = 0.5 + rng.random((len(real[k]), 12))
        copy[k] = c

    def fake(path, gpu):
        e = {}
        for key in Ls.SETS:
            n = len(real[key])
            z1 = 0.5 * copy[key]
            z1[:, :4] = np.nan
            px = real[key].copy()
            px[:, :4] = np.nan
            e.update({f"z1/{key}": z1, f"z1/copy/{key}": copy[key], f"px/roll/{key}": px, f"px/one/{key}": px,
                      f"roll_mean/{key}": np.zeros((n, 1), np.float32), f"one_mean/{key}": np.zeros((n, 1), np.float32)})
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, meta=np.array(json.dumps({"device": {"gpu": gpu}, "torch": "2.x", "weights_sha256": "x", "max_eps": 0})), **e)
    gpus = {0: "NVIDIA A100-SXM4-40GB", 1: "NVIDIA GeForce RTX 3090 Ti", 2: "NVIDIA L4"}
    roots = {1: base / "here", 0: base / "vm0", 2: base / "vm2"}
    for s, r in roots.items():
        for k in range(26, 31):
            fake(r / "lc6" / "eval" / f"PTC_s{s}_e{k}.npz", gpus[s])
            for arm in ("PTTF", "PTTFQ"):
                fake(r / "runs" / "eval" / f"{arm}_s{s}_e{k}.npz", gpus[s])
    for k in range(26, 31):
        fake(base / "here" / "lc6" / "eval" / f"PTC_s0_e{k}.npz", "NVIDIA GeForce RTX 3090")
    for s in (0, 2):
        for nm in ("vt", "ve"):
            json.dump({"passed": True}, open(base / f"{nm}{s}.json", "w"))
    per0 = {}
    vr = dict(np.load(st0 / "vread.npz"))
    for k in range(26, 31):
        lab = L6.LA.label_of("PTC", 1, k)
        per0[(1, k)] = (L6.dec_parts(dict(np.load(base / "here" / "lc6" / "eval" / f"PTC_s1_e{k}.npz")), vr, dict(counts), lab), lab)
    L6.S0.rows = lambda *a, **k: (per0, None, None, None)
    return roots


def args_for(base, seeds=(0, 2), venv_fail=None):
    a = ["--lc6", str(base / "here" / "lc6"), "--runs", str(base / "here" / "runs")]
    for s in seeds:
        a += ["--colab-lc6", f"{s}={base / f'vm{s}' / 'lc6'}", "--colab-runs", f"{s}={base / f'vm{s}' / 'runs'}",
              "--vtoken", f"{s}={base / f'vt{s}.json'}", "--venv", f"{s}={base / (f've{s}.json' if s != venv_fail else 've_fail.json')}"]
    return a


def t4_report():
    base = TD / "rep"
    made_up(base)
    json.dump({"N_u": {"a010_u_edge": 0.01, "a420_u_rel": 0.01}}, open(base / "const.json", "w"))
    json.dump({"passed": False}, open(base / "ve_fail.json", "w"))
    c = ["--const", str(base / "const.json")]
    V3.main(args_for(base) + c + ["--out", str(base / "o1")])
    j = json.load(open(base / "o1" / "rs_v3_values.json"))
    m = j["marks"]["H-loss (0.10x u_edge)"]
    ok = m["mark"] == F_ and m["path"] == V3.PATHS[3] and m["read_seeds"] == [0, 1, 2] and all(abs(v) < 1e-12 for v in m["D"].values())
    ok &= j["marks"]["H-p (0.10x u_edge)"]["mark"] == F_ and "H-loss (4.2x u_rel) 서술" in j["marks"]
    ok &= j["sentence"]["card_note"] is None and j["sentence"]["fixed"] == V3.FIXED and "L4" in j["sentence"]["seed_lines"][2]
    ok &= j["narrative"]["LC6-patch PT-C seed 0 (RTX 3090, 서술)"]["passes"] is True
    src = json.load(open(base / "o1" / "inputs" / "sources.json"))
    ok &= len(src["links"]) == 3 * 3 * 5 + len(V3.ST0)
    md = (base / "o1" / "rs_v3_tables.md").read_text()
    ok &= V3.FIXED in md and "14.2" in md
    check("4a. report: three seeds, equal arms -> D 0 -> 거짓 (14.2), cards and the fixed sentence, LC6-patch seed 0 narrative, sources", ok)
    # offsets per (arm, seed) flow into D and the mark
    off = {("PTC", 0): 0.0, ("PTC", 1): 0.01, ("PTC", 2): 0.0, ("PTTF", 0): 0.3, ("PTTF", 1): 0.31, ("PTTF", 2): 0.02,
           ("PTTFQ", 0): 0.3, ("PTTFQ", 1): 0.31, ("PTTFQ", 2): 0.02}
    real_arm_seed = V3.arm_seed

    def shifted(eval_dir, arm, seed, div, *k):
        rec, per = real_arm_seed(eval_dir, arm, seed, div, *k)
        if rec and not rec["diverged"]:                    # LC6-patch's seed 0 (narrative) also passes here with PT-C seed 0's offset 0
            rec = dict(rec, a010_u_edge=rec["a010_u_edge"] + off[(arm, seed)])
        return rec, per
    V3.arm_seed = shifted
    try:
        V3.main(args_for(base) + c + ["--out", str(base / "o2")])
    finally:
        V3.arm_seed = real_arm_seed
    j = json.load(open(base / "o2" / "rs_v3_values.json"))
    m = j["marks"]["H-loss (0.10x u_edge)"]
    want = {s: off[("PTTF", s)] - off[("PTC", s)] for s in (0, 1, 2)}
    ok = all(abs(m["D"][str(s)] - want[s]) < 1e-12 for s in (0, 1, 2))
    uh = {s: m["u_hi"][str(s)] for s in (0, 1, 2)}
    ul = {s: m["u_lo"][str(s)] for s in (0, 1, 2)}
    ok &= m["mark"] == V3.mark_seeds(uh, ul, [0, 1, 2], "x")["mark"]
    ok &= all(abs(j["narrative"]["D per seed"][str(s)]["H-loss D (0.10x u_edge)"] - want[s]) < 1e-12 for s in (0, 1, 2))
    check("4b. report: the arms' seed values reach the mark (offsets -> D, mark = mark_seeds), D per seed in the narrative", ok, json.dumps(m.get("D")))
    V3.main(args_for(base, seeds=(0,)) + c + ["--out", str(base / "o3")])
    j = json.load(open(base / "o3" / "rs_v3_values.json"))
    m = j["marks"]["H-loss (0.10x u_edge)"]
    ok = m["path"] == V3.PATHS[2] and m["read_seeds"] == [0, 1] and any("끝나지 않음" in w for w in m["unread"]["2"])
    ok &= j["arms"]["PT-C"]["2"] is None and "끝나지 않음" in (base / "o3" / "rs_v3_tables.md").read_text()
    V3.main(args_for(base, venv_fail=0) + c + ["--out", str(base / "o4")])
    j = json.load(open(base / "o4" / "rs_v3_values.json"))
    m = j["marks"]["H-p (0.10x u_edge)"]
    ok &= m["read_seeds"] == [1, 2] and "V-env 실패" in m["unread"]["0"]
    check("4c. report: seed 2 without folders -> two seeds (5), 끝나지 않음; V-env failed on seed 0 -> seed 0 unread", ok)
    (base / "here" / "runs" / "stage1").mkdir(parents=True)
    json.dump({"diverged": [{"arm": "PT-TF", "kind": "PT", "seed": 1, "step": 5}]}, open(base / "here" / "runs" / "stage1" / "run_status_seed1.json", "w"))
    for k in range(26, 31):
        os.remove(base / "here" / "runs" / "eval" / f"PTTF_s1_e{k}.npz")
    V3.main(args_for(base) + c + ["--out", str(base / "o5")])
    j = json.load(open(base / "o5" / "rs_v3_values.json"))
    ok = all(j["marks"][h]["read_seeds"] == [0, 2] and any("gate" in w for w in j["marks"][h]["unread"]["1"]) for h in ("H-loss (0.10x u_edge)", "H-p (0.10x u_edge)"))
    ok &= j["arms"]["R-TF"]["1"]["diverged"] is True and "학습 발산" in (base / "o5" / "rs_v3_tables.md").read_text()
    check("4d. report: R-TF seed 1 diverged (PT-TF in run_status) -> seed 1 unread for H-loss and H-p, two seeds left", ok)
    os.remove(base / "vm2" / "runs" / "eval" / "PTTFQ_s2_e27.npz")
    ok = True
    try:
        V3.main(args_for(base) + c + ["--out", str(base / "o6")])
        ok = False
    except SystemExit as e:
        ok &= "of five" in str(e)
    try:
        V3.main(args_for(base) + c + ["--out", str(base / "o1")])
        ok = False
    except SystemExit as e:
        ok &= "never overwritten" in str(e)
    for k in range(26, 31):
        f = base / "vm2" / "lc6" / "eval" / f"PTC_s2_e{k}.npz"
        z = dict(np.load(f))
        z["meta"] = np.array(json.dumps({"device": {"gpu": "NVIDIA A100-SXM4-40GB"}, "torch": "2.x"}))
        np.savez(f, **z)
    shutil.copy(base / "here" / "runs" / "eval" / "PTTFQ_s1_e26.npz", base / "vm2" / "runs" / "eval" / "PTTFQ_s2_e27.npz")
    V3.main(args_for(base) + c + ["--out", str(base / "o7")])
    j = json.load(open(base / "o7" / "rs_v3_values.json"))
    ok &= j["sentence"]["card_note"] is not None and "2" in j["sentence"]["card_note"]
    check("4e. report: four files of a seed stop; no overwrite; a card in the meta that does not match the fixed sentence gives a note", ok)


def main():
    try:
        for t in (t1_hand, t2_grid, t3_readable, t4_report):
            try:
                t()
            except (Exception, SystemExit) as e:  # noqa: BLE001
                import traceback
                traceback.print_exc()
                check(f"{t.__name__} raised {type(e).__name__}", False)
    finally:
        shutil.rmtree(TD, ignore_errors=True)
    print(f"{N[0] - len(FAILS)}/{N[0]} ok" + (f"; FAILED: {FAILS}" if FAILS else ""), flush=True)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
