"""Tests of lc6p_report.py (Coder 2026-11-30). dino_wm env, CPU. Made-up evaluation files built from the counted Real pixels (counts.npz) and LC's DINO-WM token means
(dino_all9lr.npz) so that the outcome is known; no model result is read, printed or kept.
  1. end to end, scenario 1: PT-A and PT-C draw the real pixel counts (e = 0) with E1 0.5; PT-B draws 1.3 x (e = 0.26 > 0.10); PV-A, PV-C E1 0.5, PV-B E1 1.0.
     Expected: counts PT-A 10/10/10 passes, PT-B G2 0, PV-B G3 0; H-gate 참 (PT-A); H-token 참 (form B: PT-B G3 10, PV-B 0); H-form 거짓; H-out small and large for PT-A
     거짓 (D = 0 in both seeds); the judged classes of PT-A exist; V-complete; inputs unchanged; outputs never overwritten.
  2. scenario 2: PV-B seed 1 diverged (run_status_seed1.json, its files absent): PV-B counts 10 run-checkpoints with 5 diverged; H-token 가를 수 없음 with 학습 발산
     (form B not used; form A: PT-A 10, PV-A 10).
  5. scenario 4 (Engineer 7): PT-C seed 1 and PV-C seed 0 diverged -> their narrative entries '학습 발산'; a NaN pixel count at step 5 -> V-complete false.
  4. ProbeFitCache: a probe reading inside the cache equals the uncached one bit for bit; a second reading reuses the fits; the functions are restored.
  3. the marks by hand on made-up counts (hypotheses()): H-gate 거짓 (both arms n_G2 <= 5), H-form 참 (PT-C passes, A and B fail), H-token 거짓 with both sentences,
     V-ref G3 failing -> H-token 가를 수 없음 (mark_before 참), V-ref G2 failing -> H-gate, H-form 가를 수 없음; h_out: D >= max(0.15, 2N) in both seeds -> 참,
     the threshold grows with N, D <= -threshold -> the note "Hamiltonian arm 이 더 당긴다".
  CUDA_VISIBLE_DEVICES= python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python -I results/lc6_patch/tests/test_stage3_report.py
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
sys.path.insert(0, str(HERE.parent))
import lc6p_report as RP  # noqa: E402

L = RP.L
COUNTS = ROOT / "runs" / "lehami_cloth" / "prep" / "counts.npz"
LCD = ROOT / "runs" / "lehami_cloth" / "eval" / "dino_all9lr.npz"
FAILS, N = [], [0]


def check(name, cond, detail=""):
    N[0] += 1
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail else ""), flush=True)
    if not cond:
        FAILS.append(name)


def copy_arr(n, rng):
    c = np.full((n, 13), np.nan)
    c[:, 1:] = 0.5 + rng.random((n, 12))
    return c


def build(runs, spec, skip=()):
    """spec {arm: (px factor, E1 factor)}; skip {(arm, seed)} not written"""
    rng = np.random.default_rng(0)
    counts = np.load(COUNTS, allow_pickle=False)
    lcd = np.load(LCD, allow_pickle=False)
    st0 = runs / "stage0"
    st0.mkdir(parents=True)
    real = {k: np.asarray(counts[f"px/{k}"], np.float64) for k in L.SETS}
    copy = {k: copy_arr(len(real[k]), rng) for k in L.SETS}
    np.savez(st0 / "vread.npz", **{f"px_pair/{k}": real[k] for k in L.SETS})
    json.dump({"sets": {k: {"in_band": {"D0": True, "D1": True, "pair": True}, "P_EncDec": {"D0": 1.0, "D1": 1.0, "pair": 1.0}} for k in L.SETS},
               "in_range_all_pass": True}, open(st0 / "vread.json", "w"))
    json.dump({"V-ref": {"G1_all": True, "G2_all": True, "G3_all": True, "passed": True}}, open(st0 / "stage0.json", "w"))
    models = {f"all9lr_s{s}_e{k}": ["made_up", k] for s in (1, 2) for k in range(26, 31)}
    d = {}
    for lab in models:
        for k in L.SETS:
            d[f"px/roll_shared/{lab}/{k}"] = real[k].copy()
            d[f"px/one_shared/{lab}/{k}"] = real[k].copy()
            z1 = 0.5 * copy[k]
            z1[:, :4] = np.nan
            d[f"z1/{lab}/{k}"] = z1
    for k in L.SETS:
        d[f"px/real/{k}"] = real[k]
        d[f"z1/copy/{k}"] = copy[k]
    np.savez(st0 / "dino_c4.npz", **d)
    json.dump({"models": models}, open(st0 / "dino_c4.json", "w"))
    ev = runs / "eval"
    ev.mkdir()
    for arm, (fpx, fe) in spec.items():
        for sd in (0, 1):
            if (arm, sd) in skip:
                continue
            for k in range(26, 31):
                e = {}
                for key in L.SETS:
                    z1 = fe * copy[key]
                    z1[:, :4] = np.nan
                    e[f"z1/{key}"], e[f"z1/copy/{key}"] = z1, copy[key]
                    zr = np.asarray(lcd[f"z_real/{key}"], np.float32)
                    e[f"roll_mean/{key}"], e[f"one_mean/{key}"] = zr, zr
                    if arm.startswith("PT"):
                        px = fpx * real[key]
                        px[:, :4] = np.nan
                        e[f"px/roll/{key}"], e[f"px/one/{key}"] = px, px
                meta = {"max_eps": 0, "device": "made up", "weights_sha256": "x"}
                np.savez(ev / f"{arm}_s{sd}_e{k}.npz", meta=np.array(json.dumps(meta)), **e)


SPEC = {"PTA": (1.0, 0.5), "PTB": (1.3, 0.5), "PTC": (1.0, 0.5), "PVA": (1.0, 0.5), "PVB": (1.0, 1.0), "PVC": (1.0, 0.5)}


def scenario1():
    runs, out = TD / "s1", TD / "out1"
    build(runs, SPEC)
    rc = RP.main(["--runs", str(runs), "--out", str(out)])
    V = json.load(open(out / "lc6p_values.json"))
    c, H = V["counts"], V["hypotheses"]
    check("scenario 1: counts (PT-A 10/10/10 passes, PT-B G2 0 G3 10, PV-A G3 10 passes, PV-B G3 0)",
          rc == 0 and (c["PT-A"]["G1"], c["PT-A"]["G2"], c["PT-A"]["G3"], c["PT-A"]["passes"]) == (10, 10, 10, True) and c["PT-B"]["G2"] == 0 and c["PT-B"]["G3"] == 10
          and c["PV-A"]["passes"] and c["PV-B"]["G3"] == 0 and not c["PV-B"]["passes"], json.dumps({k: (v["G2"], v["G3"]) for k, v in c.items()}))
    check("scenario 1: H-gate 참 (PT-A), H-token 참, H-form 거짓", H["H-gate"]["mark"] == "참" and H["H-gate"]["arms_passing"] == ["PT-A"] and H["H-token"]["mark"] == "참"
          and H["H-form"]["mark"] == "거짓", json.dumps({k: v.get("mark") for k, v in H.items()}, ensure_ascii=False))
    hs, hl = H["H-out (small)"]["per_arm"]["PT-A"], H["H-out (large)"]["per_arm"]["PT-A"]
    check("scenario 1: H-out small and large for PT-A 거짓 (D = 0 in both seeds, threshold 0.15)", hs["mark"] == "거짓" and hl["mark"] == "거짓"
          and all(abs(x) < 1e-12 for x in list(hs["D"].values()) + list(hl["D"].values())) and abs(hs["threshold"] - 0.15) < 1e-12)
    cl = V["narrative"]["classes_of_gate_passing_rows"]
    check("scenario 1: judged classes of the gate-passing rows (PT-A, PT-C) are written; PT-B absent", set(cl) == {"PT-A", "PT-C"} and all(cl["PT-A"].values()))
    check("scenario 1: V-complete, inputs unchanged, the DINO-WM row passes (10/10), one probe fit for the 60 readings", V["checks"]["V-complete"] and V["checks"]["inputs_same_after"]
          and V["meta"]["probe_fits"]["fit_pair"] == 1
          and V["narrative"]["DINO-WM all9-lr (shared decoder)"]["gate"]["passes"])
    check("scenario 1: the probe readings exist (PV G1-G3 narrative, PT second reading)", set(V["narrative"]["probe reading (PV, G1-G3 narrative)"]) == {"PV-A", "PV-B", "PV-C"}
          and V["narrative"]["probe second reading (PT)"]["PT-A"]["run_checkpoints"] == 10)
    try:
        RP.main(["--runs", str(runs), "--out", str(out)])
        again = False
    except SystemExit as e:
        again = "never overwritten" in str(e)
    check("an existing report is not overwritten", again)


def scenario2():
    runs, out = TD / "s2", TD / "out2"
    build(runs, SPEC, skip={("PVB", 1)})
    (runs / "stage1").mkdir()
    json.dump({"diverged": [{"arm": "PV-B", "kind": "PV", "seed": 1, "step": 9, "first_run_step": 5}], "first_run_stopped": []}, open(runs / "stage1" / "run_status_seed1.json", "w"))
    RP.main(["--runs", str(runs), "--out", str(out)])
    V = json.load(open(out / "lc6p_values.json"))
    c, H = V["counts"]["PV-B"], V["hypotheses"]["H-token"]
    nd = sum(1 for v in V["probe"]["PV-B"]["gate"]["per_checkpoint"].values() if v.get("diverged"))
    check("scenario 2: PV-B seed 1 diverged: 10 run-checkpoints (5 diverged), G3 0; H-token 가를 수 없음 with 학습 발산, forms used [A]",
          c["run_checkpoints"] == 10 and nd == 5 and c["G3"] == 0 and H["mark"] == "가를 수 없음" and H["forms_used"] == ["A"] and any("학습 발산" in x for x in H["notes"])
          and V["checks"]["V-complete"], json.dumps(H, ensure_ascii=False))


def scenario4():
    """Engineer 7: PT-C seed 1 and PV-C seed 0 diverged -> their narrative entries are "학습 발산" (no values); a PT file with a NaN pixel count at step 5 ->
    V-complete false and the file's not_complete names it"""
    runs, out = TD / "s4", TD / "out4"
    build(runs, SPEC, skip={("PTC", 1), ("PVC", 0)})
    (runs / "stage1").mkdir()
    for sd, arm in ((1, "PT-C"), (0, "PV-C")):
        json.dump({"diverged": [{"arm": arm, "kind": arm[:2], "seed": sd, "step": 9, "first_run_step": 5}], "first_run_stopped": []},
                  open(runs / "stage1" / f"run_status_seed{sd}.json", "w"))
    f = runs / "eval" / "PTA_s0_e27.npz"
    E = dict(np.load(f, allow_pickle=False))
    E["px/roll/nine/ind"] = E["px/roll/nine/ind"].copy()
    E["px/roll/nine/ind"][3, 5] = np.nan
    np.savez(f, **E)
    RP.main(["--runs", str(runs), "--out", str(out)])
    V = json.load(open(out / "lc6p_values.json"))
    n = V["narrative"]
    fc = n["free form, token count (PT-C vs PV-C, n_G3)"]
    ok = fc == {"PT-C": "학습 발산", "PV-C": "학습 발산"} and n["probe second reading (PT)"]["PT-C"] == "학습 발산" and n["probe reading (PV, G1-G3 narrative)"]["PV-C"] == "학습 발산"
    ok &= n["e_median (decoder)"].get("PT-C", "학습 발산") == "학습 발산" and isinstance(n["probe reading (PV, G1-G3 narrative)"]["PV-A"], dict)
    check("scenario 4: PT-C s1 and PV-C s0 diverged -> their narrative entries are '학습 발산' without values; the other arms keep their values", ok,
          json.dumps(fc, ensure_ascii=False))
    md = (out / "lc6p_tables.md").read_text()
    row = [l for l in md.splitlines() if l.startswith("| PT-C |") and l.count("|") == 4]
    rowa = [l for l in md.splitlines() if l.startswith("| PT-A |") and l.count("|") == 4]
    check("scenario 4: the out-of-range classes table shows '학습 발산' for PT-C (no values of the remaining seed); PT-A keeps its values (Engineer 8)",
          row == ["| PT-C | 학습 발산 | 학습 발산 |"] and len(rowa) == 1 and "학습 발산" not in rowa[0], json.dumps(row, ensure_ascii=False))
    nc = V["complete"]["PTA"]["PTA_s0_e27"]
    check("scenario 4: a NaN pixel count at step 5 (PT-A s0 e27, nine/ind) -> that file is not complete, V-complete false", V["checks"]["V-complete"] is False
          and nc["complete"] is False and nc["not_complete"] == ["px/roll/nine/ind"])


def scenario3():
    def nc(g2, g3, passes):
        return {"run_checkpoints": 10, "G1": 10, "G2": g2, "G3": g3, "passes": passes}
    div = {a: set() for a in RP.ARMS}
    vref = {"G1_all": True, "G2_all": True, "G3_all": True}
    base = {"PTA": nc(3, 10, False), "PTB": nc(5, 10, False), "PTC": nc(10, 10, True), "PVA": nc(0, 10, True), "PVB": nc(0, 2, False), "PVC": nc(0, 10, True)}
    H = RP.hypotheses(base, {}, div, vref)
    check("by hand: H-gate 거짓 (both n_G2 <= 5), H-form 참 (PT-C passes, A and B fail), H-out 읽지 않음",
          H["H-gate"]["mark"] == "거짓" and H["H-form"]["mark"] == "참" and H["H-out (small)"]["mark"] == "읽지 않음")
    tok = dict(base, PTA=nc(10, 3, False), PTB=nc(10, 10, False), PVA=nc(0, 2, False), PVB=nc(0, 10, True))
    H = RP.hypotheses(tok, {}, div, vref)
    check("by hand: H-token 거짓 (A: PT G3 3; B: PV G3 10) with both sentences", H["H-token"]["mark"] == "거짓" and len(H["H-token"]["sentences"]) == 2)
    t = dict(base, PTB=nc(10, 10, False), PVB=nc(0, 2, False))
    H = RP.hypotheses(t, {}, div, dict(vref, G3_all=False))
    check("by hand: V-ref G3 failing -> H-token 가를 수 없음 (mark before V-ref 참)", H["H-token"]["mark"] == "가를 수 없음" and H["H-token"]["mark_before_V-ref"] == "참")
    H = RP.hypotheses(base, {}, div, dict(vref, G2_all=False))
    check("by hand: V-ref G2 failing -> H-gate, H-form 가를 수 없음", H["H-gate"]["mark"] == "가를 수 없음" and H["H-form"]["mark"] == "가를 수 없음"
          and H["H-gate"]["mark_before_V-ref"] == "거짓")
    def blk(u0, u1):
        tr = {"seeds": {"0": {"value": u0}, "1": {"value": u1}}}
        return {"small": {"a010": {"u_edge": tr}}, "V-read-D": {"ln1/a010": True}}
    r = RP.h_out({"PTC": blk(0.5, 0.45), "PTA": blk(0.2, 0.25)}, "PTA", "small", "a010", "u_edge", ("ln1/a010",))
    check("by hand: h_out D 0.30, 0.20, N 0.05 -> threshold 0.15, 참", r["mark"] == "참" and abs(r["threshold"] - 0.15) < 1e-12 and abs(r["N"] - 0.05) < 1e-12)
    r = RP.h_out({"PTC": blk(0.5, 0.2), "PTA": blk(0.2, 0.0)}, "PTA", "small", "a010", "u_edge", ("ln1/a010",))
    check("by hand: h_out N 0.30 -> threshold 0.60; D 0.30, 0.20 -> 가를 수 없음", r["mark"] == "가를 수 없음" and abs(r["threshold"] - 0.6) < 1e-12)
    r = RP.h_out({"PTC": blk(0.0, 0.0), "PTA": blk(0.4, 0.4)}, "PTA", "small", "a010", "u_edge", ("ln1/a010",))
    check("by hand: h_out D -0.40 in both seeds -> 거짓 with the note 'Hamiltonian arm 이 더 당긴다'", r["mark"] == "거짓" and r.get("note") == "Hamiltonian arm 이 더 당긴다")
    bad = {"PTC": blk(0.5, 0.45), "PTA": blk(0.2, 0.25)}
    bad["PTA"]["V-read-D"]["ln1/a010"] = False
    check("by hand: h_out with a V-read-D failure on the set -> 가를 수 없음", RP.h_out(bad, "PTA", "small", "a010", "u_edge", ("ln1/a010",))["mark"] == "가를 수 없음")


def same_tree(a, b):
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(same_tree(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(same_tree(x, y) for x, y in zip(a, b))
    if isinstance(a, np.ndarray):
        return np.array_equal(a, b, equal_nan=a.dtype.kind == "f")
    if isinstance(a, float) and np.isnan(a):
        return isinstance(b, float) and np.isnan(b)
    return a == b


def cache_check():
    """one probe reading without the cache = the same reading inside ProbeFitCache (parts and extras, NaN-aware bit equality); a second reading reuses the fits
    (one fit_pair, one in-range Ridge.fit); the originals are back after the context"""
    counts = dict(np.load(COUNTS, allow_pickle=False))
    lcd = dict(np.load(LCD, allow_pickle=False))
    rng = np.random.default_rng(4)
    Es = []
    for j in range(2):
        E = {}
        for key in L.SETS:
            zr = np.asarray(lcd[f"z_real/{key}"], np.float32)
            E[f"roll_mean/{key}"] = zr + rng.normal(0, 0.01, zr.shape).astype(np.float32)
            E[f"one_mean/{key}"] = zr
            c = copy_arr(len(zr), rng)
            E[f"z1/copy/{key}"], E[f"z1/{key}"] = c, 0.5 * c
        Es.append(E)
    p0, e0 = RP.LA.checkpoint_parts(RP.probe_E(Es[0], lcd, "PVA_s0_e26"), counts, "PVA_s0_e26", dino=True)
    orig = (RP.LA.fit_pair, RP.L.fit_rows, RP.L.Ridge)
    with RP.ProbeFitCache() as pc:
        p1, e1 = RP.LA.checkpoint_parts(RP.probe_E(Es[0], lcd, "PVA_s0_e26"), counts, "PVA_s0_e26", dino=True)
        p2, e2 = RP.LA.checkpoint_parts(RP.probe_E(Es[1], lcd, "PVA_s0_e27"), counts, "PVA_s0_e27", dino=True)
        calls = (pc.fit_pair_calls, pc.fit_calls)
    back = (RP.LA.fit_pair, RP.L.fit_rows, RP.L.Ridge) == orig
    check("ProbeFitCache: a reading inside the cache = the uncached reading (parts and extras, bit for bit)", same_tree(p0, p1) and same_tree(e0, e1))
    check("ProbeFitCache: the second reading reuses the fits (fit_pair once; Ridge.fit: the pair's two and the in-range probe's one); originals back", calls == (1, 3) and back,
          f"{calls}")


def main():
    try:
        scenario3()
        cache_check()
        scenario1()
        scenario2()
        scenario4()
    finally:
        shutil.rmtree(TD, ignore_errors=True)
    print(f"{N[0] - len(FAILS)}/{N[0]} ok" + (f"; FAILED: {FAILS}" if FAILS else ""), flush=True)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
