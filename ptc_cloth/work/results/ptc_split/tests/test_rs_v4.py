"""Tests of rs_report_v4.py (seed 2 evaluated on GPU 1; design 16, sha256 331b7f66468a0f7e; Coder 2026-12-05). dino_wm env, CPU.
Made-up evaluation files only (the layout of test_rs_v3.py); no result value is printed or kept.
  1. cell and near by hand: the cells >= tau / < 0.05 / 사이 at their boundaries; near is strict (|D - t| < c) over tau, 0.05, -tau, -0.05; c None -> []
  2. GPU 1 files equal to the L4 files: three seeds read (14.2); the ten pairs present with zero differences, the same G1-G3, gate and weights; V-env passes;
     c = 0; the 16.5 sentences replace the 14.2 sentence; no card note; seed 2's line is the RTX 3090 and an L4 line is added; the L4 D row is in the narrative
  3. the verdict takes seed 2 from GPU 1 only: seed values set per (arm, seed, card) -> the marks' D of seed 2 are GPU 1's, D_loss,2 L4 is L4's; different
     cells -> the H-loss 0.10x mark carries the cell sentence; the same cell -> no sentence
  4. the 16.4 table against values computed separately (colab_seeds venv_compare.values for e, E1, u_edge; dec_block's seed value for u_rel) on GPU 1
     GPU 1 file; c = the largest |u_edge difference|; a value near 0.05 within c gets the threshold mark, one farther does not
  5. V-env fails when one pair's weights sha differ -> seed 2 unread "V-env (이 machine) 실패", two seeds (5)
  6. the 16.2 checks: R-TF-q V-ckpt false with four GPU 1 files -> no stop, H-p seed 2 "읽지 않음 (checkpoint 를 확인하지 못함)", H-loss still reads seed 2;
     "other" -> the H-p sentence; PT-C V-load false -> H-loss seed 2 unread; no V-token json / one failed -> unread; --checks2 missing -> stop;
     four R-TF files with V-ckpt "sha" -> stop; never overwritten; no GPU 1 folders -> seed 2 not finished, two seeds
  7. card notes: a GPU 1 meta of an RTX 3090 Ti or a torch 2.7.1 gives the notes
  (cwd thread0-clothsize, source repro/env.sh) CUDA_VISIBLE_DEVICES= python3 $DINO_WORK/results/lab/shared/coder/run_test_clean.py -- python -I $DINO_WORK/results/ptc_split/tests/test_rs_v4.py
"""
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
import rs_report_v4 as V4  # noqa: E402

V3, L6 = V4.V3, V4.L6
import lc6p_common as P  # noqa: E402
import venv_compare as CV  # noqa: E402

N, FAILS = [0], []
T_, F_, U_ = V3.TRUE, V3.FALSE, V3.UNDET
GPU = {0: "NVIDIA A100-SXM4-40GB", 1: "NVIDIA GeForce RTX 3090 Ti", "gpu1": "NVIDIA GeForce RTX 3090", "l4": "NVIDIA L4"}
TORCH = "2.3.0+cu121"
KS = list(range(26, 31))


def check(name, cond, detail=""):
    N[0] += 1
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail else ""), flush=True)
    if not cond:
        FAILS.append(name)


def t1_units():
    ok = V4.cell(0.15, 0.15) == ">= tau" and V4.cell(0.15 - 1e-12, 0.15) == "사이" and V4.cell(0.05, 0.15) == "사이"
    ok &= V4.cell(0.05 - 1e-12, 0.15) == "< 0.05" and V4.cell(-0.3, 0.15) == "< 0.05" and V4.cell(None, 0.15) is None and V4.cell(0.1, None) is None
    ok &= V4.near(0.06, 0.2, 0.02) == ["0.05"] and V4.near(0.07, 0.2, 0.02) == [] and V4.near(0.19, 0.2, 0.02) == ["tau"]
    ok &= V4.near(-0.04, 0.2, 0.02) == ["-0.05"] and V4.near(-0.21, 0.2, 0.02) == ["-tau"] and V4.near(0.1, 0.2, None) == []
    ok &= V4.near(0.06, None, 0.02) == ["0.05"] and V4.near(0.0, 0.15, 0.0) == []
    check("1. cell (>= tau, < 0.05, 사이) and near (strict, four thresholds, c None)", ok)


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

    def fake(path, gpu, wsha, scale=0.5, torch=TORCH, px_scale=1.0):
        e = {}
        for key in Ls.SETS:
            n = len(real[key])
            z1 = scale * copy[key]
            z1[:, :4] = np.nan
            px = real[key].copy() * px_scale
            px[:, :4] = np.nan
            e.update({f"z1/{key}": z1, f"z1/copy/{key}": copy[key], f"px/roll/{key}": px, f"px/one/{key}": px,
                      f"roll_mean/{key}": np.zeros((n, 1), np.float32), f"one_mean/{key}": np.zeros((n, 1), np.float32)})
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, meta=np.array(json.dumps({"device": {"gpu": gpu}, "torch": torch, "weights_sha256": wsha, "max_eps": 0})), **e)
    for s, r in ((1, base / "here"), (0, base / "vm0")):
        for k in KS:
            fake(r / "lc6" / "eval" / f"PTC_s{s}_e{k}.npz", GPU[s], f"w{s}PTC{k}")
            for arm in ("PTTF", "PTTFQ"):
                fake(r / "runs" / "eval" / f"{arm}_s{s}_e{k}.npz", GPU[s], f"w{s}{arm}{k}")
    for k in KS:
        fake(base / "here" / "lc6" / "eval" / f"PTC_s0_e{k}.npz", "NVIDIA GeForce RTX 3090", f"w0lc6{k}")
        fake(base / "gpu1" / "lc6" / "eval" / f"PTC_s2_e{k}.npz", GPU["gpu1"], f"w2PTC{k}")
        fake(base / "l4" / "lc6" / "eval" / f"PTC_s2_e{k}.npz", GPU["l4"], f"w2PTC{k}")
        for arm in ("PTTF", "PTTFQ"):
            fake(base / "gpu1" / "runs" / "eval" / f"{arm}_s2_e{k}.npz", GPU["gpu1"], f"w2{arm}{k}")
        fake(base / "l4" / "runs" / "eval" / f"PTTF_s2_e{k}.npz", GPU["l4"], f"w2PTTF{k}")
    for nm in ("vt0", "ve0", "vt2a", "vt2b"):
        json.dump({"passed": True}, open(base / f"{nm}.json", "w"))
    json.dump({"passed": False}, open(base / "vt2_fail.json", "w"))
    per0 = {}
    vr = dict(np.load(st0 / "vread.npz"))
    for k in KS:
        lab = L6.LA.label_of("PTC", 1, k)
        per0[(1, k)] = (L6.dec_parts(dict(np.load(base / "here" / "lc6" / "eval" / f"PTC_s1_e{k}.npz")), vr, dict(counts), lab), lab)
    L6.S0.rows = lambda *a, **k: (per0, None, None, None)
    json.dump({"N_u": {"a010_u_edge": 0.01, "a420_u_rel": 0.01}}, open(base / "const.json", "w"))
    return fake, dict(counts), vr


def checks(base, name, ckpt=None, load=None):
    c = {"V-ckpt": {"PT-C": "sha", "R-TF": "sha", "R-TF-q": "sha"}, "V-load": {"PT-C": True, "R-TF": True, "R-TF-q": True}}
    c["V-ckpt"].update(ckpt or {})
    c["V-load"].update(load or {})
    p = base / f"checks_{name}.json"
    json.dump(c, open(p, "w"))
    return p


def args(base, out, ck="ok", vt2=("vt2a", "vt2b"), gpu1=True):
    a = ["--lc6", str(base / "here" / "lc6"), "--runs", str(base / "here" / "runs"), "--const", str(base / "const.json"),
         "--colab-lc6", f"0={base / 'vm0' / 'lc6'}", "--colab-runs", f"0={base / 'vm0' / 'runs'}",
         "--vtoken", f"0={base / 'vt0.json'}", "--venv", f"0={base / 've0.json'}", "--out", str(base / out)]
    if gpu1:
        a += ["--gpu1-lc6", str(base / "gpu1" / "lc6"), "--gpu1-runs", str(base / "gpu1" / "runs"), "--l4-lc6", str(base / "l4" / "lc6"),
              "--l4-runs", str(base / "l4" / "runs")]
        if ck is not None:
            a += ["--checks2", str(base / f"checks_{ck}.json")]
        for v in vt2:
            a += ["--vtoken2", str(base / f"{v}.json")]
    return a


def run(base, out, **k):
    V4.main(args(base, out, **k))
    return json.load(open(base / out / "rs_v4_values.json")), (base / out / "rs_v4_tables.md").read_text()


def with_values(target, fn):
    """V3.arm_seed with a010_u_edge set per (arm, seed, 'gpu1' / 'l4' / 'main')"""
    real = V3.arm_seed

    def patched(eval_dir, arm, seed, div, *k):
        rec, per = real(eval_dir, arm, seed, div, *k)
        src = "l4" if "inputs_l4" in str(eval_dir) else ("main" if "inputs" in str(eval_dir) else None)
        if rec and not rec["diverged"] and src:
            key = (arm, seed, "gpu1" if (seed == 2 and src == "main") else src)
            if key in target:
                rec = dict(rec, a010_u_edge=target[key])
        return rec, per
    V3.arm_seed = patched
    try:
        return fn()
    finally:
        V3.arm_seed = real


def t2_equal(base):
    j, md = run(base, "o2")
    m = j["marks"]["H-loss (0.10x u_edge)"]
    ct = j["card_difference"]
    ok = m["mark"] == F_ and m["read_seeds"] == [0, 1, 2] and m["path"] == V3.PATHS[3]
    ok &= len(ct["rows"]) == 10 and not ct["missing"] and ct["V-env"]["passed"] and ct["c"] == 0.0 and ct["c_pairs"] == 10
    ok &= all(r["max_abs_e_E1"] == 0.0 and r["d_a010_u_edge"] == 0.0 and r["d_a420_u_rel"] == 0.0 and all(r["same"].values()) and r["same_weights"]
              for r in ct["rows"].values())
    ok &= j["sentence"]["card"] == V4.CARD_SENT and j["sentence"]["why"] == V4.WHY_SENT and j["sentence"]["card_notes"] == []
    ok &= V4.CARD_SENT in md and V4.WHY_SENT in md and V3.FIXED not in md
    ok &= "RTX 3090" in j["sentence"]["seed_lines"][2] and "3090 Ti" not in j["sentence"]["seed_lines"][2] and "NVIDIA L4" in j["sentence"]["seed_lines"][3]
    ok &= "2 (L4, 서술)" in j["narrative"]["D per seed"] and j["narrative"]["D_loss,2 GPU 1 vs L4"]["0.10x u_edge"]["same_cell"] is True
    ok &= V4.CELL_NOTE not in json.dumps(j, ensure_ascii=False) and all(not r["near"] for r in j["narrative"]["seed 2 near a threshold (c)"].values())
    ok &= len(json.load(open(base / "o2" / "inputs_l4" / "sources.json"))["links"]) == 10
    ok &= all(r["passes"] for r in j["narrative"]["L4 arms of seed 2 (서술)"].values())
    check("2. GPU 1 = L4: three seeds, ten pairs with zero differences, V-env passes, c = 0, the 16.5 sentences, seed lines, no notes", ok)


def t3_cells(base):
    tg = {("PTC", 0, "main"): 0.0, ("PTC", 1, "main"): 0.0, ("PTC", 2, "gpu1"): 0.0, ("PTC", 2, "l4"): 0.0,
          ("PTTF", 0, "main"): 0.3, ("PTTF", 1, "main"): 0.3, ("PTTF", 2, "gpu1"): 0.3, ("PTTF", 2, "l4"): 0.10,
          ("PTTFQ", 0, "main"): 0.3, ("PTTFQ", 1, "main"): 0.3, ("PTTFQ", 2, "gpu1"): 0.3}
    j, md = with_values(tg, lambda: run(base, "o3a"))
    m = j["marks"]["H-loss (0.10x u_edge)"]
    d2 = j["narrative"]["D_loss,2 GPU 1 vs L4"]["0.10x u_edge"]
    ok = m["mark"] == T_ and abs(m["D"]["2"] - 0.3) < 1e-12 and abs(d2["D_loss,2 GPU 1"] - 0.3) < 1e-12 and abs(d2["D_loss,2 L4"] - 0.10) < 1e-12
    ok &= d2["cell GPU 1"] == ">= tau" and d2["cell L4"] == "사이" and d2["same_cell"] is False and V4.CELL_NOTE in m["notes"] and V4.CELL_NOTE in md
    ok &= j["marks"]["H-p (0.10x u_edge)"]["mark"] == F_ and V4.CELL_NOTE not in j["marks"]["H-p (0.10x u_edge)"].get("notes", [])
    ok &= abs(j["narrative"]["PT-C seed values"]["2 (L4, 서술)"]["a010_u_edge"] - 0.0) < 1e-12
    tg[("PTTF", 2, "l4")] = 0.31
    j, _ = with_values(tg, lambda: run(base, "o3b"))
    m = j["marks"]["H-loss (0.10x u_edge)"]
    ok &= j["narrative"]["D_loss,2 GPU 1 vs L4"]["0.10x u_edge"]["same_cell"] is True and V4.CELL_NOTE not in m.get("notes", [])
    check("3. seed 2's D from GPU 1 only, D_loss,2 L4 from L4; different cells -> the H-loss sentence, the same cell -> none", ok)


def t4_table(base, fake, counts, vr):
    fake(base / "gpu1" / "lc6" / "eval" / "PTC_s2_e28.npz", GPU["gpu1"], "w2PTC28", scale=0.5005, px_scale=1.002)
    fake(base / "gpu1" / "runs" / "eval" / "PTTF_s2_e30.npz", GPU["gpu1"], "w2PTTF30", scale=0.4997, px_scale=0.999)
    j, md = run(base, "o4a")
    ct = j["card_difference"]
    ok = True
    bad = []
    for arm, k in (("PTC", 28), ("PTTF", 30)):
        sub = "lc6" if arm == "PTC" else "runs"
        CV.ARM, CV.SEED, CV.K = arm, 2, k
        g = CV.values(base / "gpu1" / sub / "eval" / f"{arm}_s2_e{k}.npz", vr, counts)
        l4 = CV.values(base / "l4" / sub / "eval" / f"{arm}_s2_e{k}.npz", vr, counts)
        want = max([abs(g["e"][s] - l4["e"][s]) for s in g["e"]] + [abs(g["E1"][s] - l4["E1"][s]) for s in g["E1"]])
        du = CV.flat_u(g["u_edge_a010"]) - CV.flat_u(l4["u_edge_a010"])
        ur = []
        for root in ("gpu1", "l4"):
            f = base / root / sub / "eval" / f"{arm}_s2_e{k}.npz"
            lab = L6.LA.label_of(arm, 2, k)
            blk = L6.dec_block({(2, k): (L6.dec_parts(dict(np.load(f)), vr, counts, lab), lab)}, {x: True for x in P.L.SETS})
            ur.append(L6.seed_vals(blk["large"], "a420", "u_rel")[2])
        r = ct["rows"][f"{V4.NAME[arm]} s2 e{k}"]
        for nm, c_ in (("e/E1", want > 0 and abs(r["max_abs_e_E1"] - want) <= 1e-12 * max(1.0, want)), ("u_edge", abs(r["d_a010_u_edge"] - du) <= 1e-12 and du != 0),
                       ("u_rel", abs(r["d_a420_u_rel"] - (ur[0] - ur[1])) <= 1e-12)):
            if not c_:
                bad.append(f"{arm} {nm}")
    cmax = max(abs(r["d_a010_u_edge"]) for r in ct["rows"].values())
    if not (ct["c"] == cmax and 0 < cmax < 0.05):
        bad.append("c" + (" (0 < c < 0.05 not met)" if ct["c"] == cmax else ""))
    want_venv = all(r["max_abs_e_E1"] <= 0.01 and abs(r["d_a010_u_edge"]) <= 0.02 for r in ct["rows"].values())
    if ct["V-env"]["passed"] != want_venv:
        bad.append("V-env")
    c = ct["c"]
    tg = {("PTC", s, src): 0.0 for s, src in ((0, "main"), (1, "main"), (2, "gpu1"), (2, "l4"))}
    tg.update({("PTTF", s, src): 0.3 for s, src in ((0, "main"), (1, "main"), (2, "gpu1"), (2, "l4"))})
    tg.update({("PTTFQ", 0, "main"): 0.3, ("PTTFQ", 1, "main"): 0.3, ("PTTFQ", 2, "gpu1"): 0.3 + 0.05 + c / 2})
    j, md = with_values(tg, lambda: run(base, "o4b"))
    nb = j["narrative"]["seed 2 near a threshold (c)"]
    if not (nb["D_p,2"]["near"] == ["0.05"] and nb["D_p,2"]["mark"] == V4.NEAR_NOTE and nb["D_loss,2"]["near"] == []):
        bad.append("near " + json.dumps({k: v["near"] for k, v in nb.items()}))
    if not (V4.NEAR_NOTE in j["marks"]["H-p (0.10x u_edge)"].get("near_threshold", {}).get("2", "") and "near_threshold" not in j["marks"]["H-loss (0.10x u_edge)"]
            and V4.NEAR_NOTE in md):
        bad.append("near mark")
    fake(base / "gpu1" / "lc6" / "eval" / "PTC_s2_e28.npz", GPU["gpu1"], "w2PTC28")
    fake(base / "gpu1" / "runs" / "eval" / "PTTF_s2_e30.npz", GPU["gpu1"], "w2PTTF30")
    check("4. 16.4 table = separately computed e/E1, u_edge, u_rel differences; c the largest; near 0.05 within c marked, far not", not bad, "; ".join(bad))


def t5_venv_fail(base, fake):
    fake(base / "gpu1" / "runs" / "eval" / "PTTF_s2_e29.npz", GPU["gpu1"], "w2PTTF29-other")
    j, _ = run(base, "o5")
    ct = j["card_difference"]
    ok = not ct["V-env"]["passed"] and ct["rows"]["R-TF s2 e29"]["same_weights"] is False and not ct["V-env"]["same_weights_all"]
    for h in ("H-loss (0.10x u_edge)", "H-p (0.10x u_edge)"):
        m = j["marks"][h]
        ok &= m["read_seeds"] == [0, 1] and m["path"] == V3.PATHS[2] and "V-env (이 machine) 실패" in m["unread"]["2"]
    fake(base / "gpu1" / "runs" / "eval" / "PTTF_s2_e29.npz", GPU["gpu1"], "w2PTTF29")
    check("5. a pair with other weights -> V-env fails -> seed 2 unread, two seeds (5)", ok)


def t6_checks(base):
    checks(base, "ok")
    checks(base, "q_false", ckpt={"R-TF-q": False})
    checks(base, "q_other", ckpt={"R-TF-q": "other"})
    checks(base, "c_load", load={"PT-C": False})
    q27 = base / "gpu1" / "runs" / "eval" / "PTTFQ_s2_e27.npz"
    keep = base / "keep_q27.npz"
    shutil.move(q27, keep)
    j, md = run(base, "o6a", ck="q_false")
    hp, hl = j["marks"]["H-p (0.10x u_edge)"], j["marks"]["H-loss (0.10x u_edge)"]
    ok = hp["read_seeds"] == [0, 1] and any(V4.CKPT_UNREAD in w for w in hp["unread"]["2"]) and hl["read_seeds"] == [0, 1, 2]
    ok &= j["arms"]["R-TF-q"]["2"] == {"not_read": V4.CKPT_UNREAD} and V4.CKPT_UNREAD in md
    shutil.move(keep, q27)
    j, _ = run(base, "o6b", ck="q_other")
    ok &= V4.OTHER_NOTE in j["marks"]["H-p (0.10x u_edge)"]["notes"] and V4.OTHER_NOTE in j["marks"]["H-p (4.2x u_rel) 서술"]["notes"]
    ok &= V4.OTHER_NOTE not in j["marks"]["H-loss (0.10x u_edge)"]["notes"]
    j, _ = run(base, "o6c")
    ok &= V4.OTHER_NOTE not in j["marks"]["H-p (0.10x u_edge)"]["notes"]
    j, _ = run(base, "o6d", ck="c_load")
    ok &= "PT-C V-load 실패" in j["marks"]["H-loss (0.10x u_edge)"]["unread"]["2"] and j["marks"]["H-p (0.10x u_edge)"]["read_seeds"] == [0, 1, 2]
    j, _ = run(base, "o6e", vt2=())
    ok &= "V-token 기록 없음" in j["marks"]["H-loss (0.10x u_edge)"]["unread"]["2"]
    j, _ = run(base, "o6f", vt2=("vt2a", "vt2_fail"))
    ok &= any(w.startswith("V-token 실패") for w in j["marks"]["H-p (0.10x u_edge)"]["unread"]["2"])
    j, md = run(base, "o6g", gpu1=False)
    m = j["marks"]["H-loss (0.10x u_edge)"]
    ok &= m["read_seeds"] == [0, 1] and "주지 않음" in m["unread"]["2"][0] and j["card_difference"] is None
    check("6a. 16.2 checks: V-ckpt false (four files, no stop), other -> H-p sentence, V-load false, V-token missing / failed, no GPU 1 folders", ok)
    ok = True
    for fn, word in ((lambda: V4.main(args(base, "o6h", ck=None)), "--checks2"), (lambda: V4.main(args(base, "o2")), "never overwritten")):
        try:
            fn()
            ok = False
        except SystemExit as e:
            ok &= word in str(e)
    t27 = base / "gpu1" / "runs" / "eval" / "PTTF_s2_e27.npz"
    shutil.move(t27, keep)
    try:
        V4.main(args(base, "o6i"))
        ok = False
    except SystemExit as e:
        ok &= "of five" in str(e)
    shutil.move(keep, t27)
    check("6b. --checks2 missing stops; four R-TF files with V-ckpt sha stop; never overwritten", ok)


def t7_cards(base, fake):
    fake(base / "gpu1" / "lc6" / "eval" / "PTC_s2_e26.npz", "NVIDIA GeForce RTX 3090 Ti", "w2PTC26", torch="2.7.1+cu128")
    j, md = run(base, "o7")
    n = j["sentence"]["card_notes"]
    ok = any("RTX 3090 이 아니다" in x for x in n) and any("GPU 1 평가 file 의 torch" in x for x in n) and not any("L4" in x for x in n)
    ok &= "맞지 않음" in md
    fake(base / "gpu1" / "lc6" / "eval" / "PTC_s2_e26.npz", GPU["gpu1"], "w2PTC26")
    check("7. card notes: GPU 1 meta RTX 3090 Ti and torch 2.7.1 noted", ok, json.dumps(n, ensure_ascii=False))


def main():
    try:
        t1_units()
        base = TD / "rep"
        fake, counts, vr = made_up(base)
        checks(base, "ok")
        for t in (lambda: t2_equal(base), lambda: t3_cells(base), lambda: t4_table(base, fake, counts, vr), lambda: t5_venv_fail(base, fake),
                  lambda: t6_checks(base), lambda: t7_cards(base, fake)):
            try:
                t()
            except (Exception, SystemExit) as e:  # noqa: BLE001
                import traceback
                traceback.print_exc()
                check(f"raised {type(e).__name__}", False)
    finally:
        shutil.rmtree(TD, ignore_errors=True)
    print(f"{N[0] - len(FAILS)}/{N[0]} ok" + (f"; FAILED: {FAILS}" if FAILS else ""), flush=True)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
