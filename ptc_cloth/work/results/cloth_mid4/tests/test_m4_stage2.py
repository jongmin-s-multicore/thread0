"""Test of the cloth mid4 stage 2 code (m4_eval.py, m4_dino_eval.py, m4_report.py, m4_videos.py, run_m4_stage2.sh; Coder 2026-12-06). dino_wm env, CPU, cwd
thread0-clothsize with repro/env.sh sourced. Outputs under a temporary folder (run_test_clean.py). No result value of a real model is printed: flags, counts,
differences.
  1. m4_eval on a 2-step PT-C run of a tiny mid4 cache (m4_prep, max 1 per split, CPU): lc6p_eval's keys and shapes for 2 episodes of every set, the mid4 statistics
     and raw-action file in meta (action statistics equal the run's config), --out required
  2. m4_dino_eval with the first two run-checkpoints (s0 e14, e15), 2 episodes per set: keys, z1_std = the standardized z1 recomputed from z1 where the statistics are
     replaced by ones (raw z1 = z1_std when std = 1 and mean = 0 is not testable here, so: z1_std / z1 lies between 1 / max(std)^2 and 1 / min(std)^2), V-list s2,
     V-pred rows present for both checkpoints; never overwritten
  3. m4_report on made-up evaluation files with known answers (real counts.npz pixels and the real tool reading px_pair; drawn = px_pair x a factor per run-checkpoint
     and set, so P / P_EncDec is the factor): u = g / d to 1e-9; case A H-mid4 참; case B 거짓 ("다르지 않다"); case C PT-C fails G3 -> no marks; case D PT-C
     "학습 발산"; case E one base seed passes -> 기준 행; V-bridge-D, V-card, classes; never overwritten
  4. m4_videos with --seed 0 on one episode (nine/a248 row 0): videos.json, checks present, PNGs equal
  5. run_m4_stage2.sh: bash -n, steps, sums
  (cwd thread0-clothsize, source repro/env.sh) CUDA_VISIBLE_DEVICES= python3 $DINO_WORK/results/lab/shared/coder/run_test_clean.py -- python -I $DINO_WORK/results/cloth_mid4/tests/test_m4_stage2.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
M4 = HERE.parent
ROOT = Path(os.environ.get("LP_ROOT") or os.environ.get("DINO_WORK") or M4.parents[1])
FAILS, N = [], [0]


def check(name, cond, detail=""):
    N[0] += 1
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail else ""), flush=True)
    if not cond:
        FAILS.append(name)


def run(args, env):
    r = subprocess.run([sys.executable, "-I"] + [str(x) for x in args], capture_output=True, text=True, env=env, timeout=7200)
    return r.returncode, r.stdout[-3000:], r.stderr[-3000:]


def make_inputs(td, env):
    """tiny mid4 inputs and a 2-step PT-C run whose weights stand in for step 61170"""
    errs = []
    for args in (["actions", "--max_per_split", "1"], ["cache", "--max_per_split", "1", "--device", "cpu", "--workers", "0"]):
        rc, o, e = run([M4 / "m4_prep.py"] + args, env)
        if rc:
            errs.append(e[-500:])
    cdir, h5 = td / "cache_test1", td / "mid4_actions_test1.h5"
    rc, o, e = run([ROOT / "results/lc6_patch/lc6p_stats.py", "stats", "--out", td / "token_stats.npz"], dict(env, LC6P_CACHE=str(cdir)))
    if rc:
        errs.append(e[-500:])
    env2 = dict(env, M4_CACHE=str(cdir), M4_STATS=str(td / "token_stats.npz"), M4_ACTIONS=str(h5))
    run_dir = td / "PTC_s0"
    rc, o, e = run([M4 / "m4_train.py", "train", "--kind", "PT", "--arm", "C", "--seed", "0", "--batch", "2", "--clip", "13", "--steps", "2", "--ckpt_steps", "2",
                    "--device", "cpu", "--workers", "0", "--log_every", "1", "--val_every", "0", "--val_batches", "1", "--save_every", "0", "--out", run_dir], env2)
    if rc:
        errs.append(e[-500:])
    else:
        shutil.copy(run_dir / "weights_step2.pt", run_dir / "weights_step61170.pt")
    return env2, run_dir, errs


def fake_eval(td, D_counts, vread, sets, u_ptc, u_dino, e1_ptc=0.5, e1_dino=0.5, gpu="X", tag="a", dino_labs=None):
    """made-up eval folder: drawn = px_pair x f with f chosen so that u is the given value (point); z1 / copy = E1"""
    import m4_report as R
    ev = td / f"fake_{tag}"
    ev.mkdir()
    ptc_labs = [f"PTC_e{k}" for k in R.KS]
    dino_labs = dino_labs or ["mid4_s0_e14", "mid4_s0_e15", "mid4_s1_e15", "mid4_s2_e14", "mid4_s2_e15", "mid4_s3_e14", "mid4_s3_e15"]
    real = {s: np.asarray(D_counts[f"px/{s}"], np.float64) for s in sets}
    recon = {s: np.asarray(vread[f"px_pair/{s}"], np.float64) for s in sets}

    def factor(s, u):
        if s in R.IN:
            return 1.0
        side = R.OOR[s][0]
        e = R.EDGE[side]
        d = abs(np.log(real[s][:, R.STEPS].sum(1).mean() / real[e][:, R.STEPS].sum(1).mean()))
        g = u * d
        return float(np.exp(g if side == "small" else -g))

    def arrs(s, u, e1):
        f = factor(s, u)
        n = real[s].shape[0]
        cp = np.ones((n, 13))
        return recon[s] * f, recon[s] * f, cp * e1, cp

    for i, k in enumerate(R.KS):
        out = {}
        for s in sets:
            roll, one, z1, cp = arrs(s, u_ptc(s, i), e1_ptc)
            out.update({f"px/roll/{s}": roll, f"px/one/{s}": one, f"z1/{s}": z1, f"z1/copy/{s}": cp})
        np.savez(ev / f"PTC_s0_e{k}.npz", meta=np.array(json.dumps({"device": {"gpu": gpu}})), **out)
    out = {}
    for s in sets:
        out[f"names/{s}"] = np.array([str(x) for x in D_counts[f"names/{s}"]])
        out[f"px/real/{s}"] = real[s]
        out[f"z1_std/copy/{s}"] = np.ones_like(real[s])
        for j, lab in enumerate(dino_labs):
            roll, one, z1, cp = arrs(s, u_dino(s, lab), e1_dino(lab) if callable(e1_dino) else e1_dino)
            out.update({f"px/roll_shared/{lab}/{s}": roll, f"px/one_shared/{lab}/{s}": one, f"z1_std/{lab}/{s}": z1,
                        f"px/roll_own/{lab}/{s}": roll, f"px/recon_own/{lab}/{s}": recon[s]})
    np.savez(ev / "dino_mid4.npz", **out)
    json.dump({"models": {l: ["x", 15] for l in dino_labs}, "checks": {"V-pred": {"passed": True}}, "device": {"gpu": gpu}, "V-list_s2_epoch14": {"passed": True}},
              open(ev / "dino_mid4.json", "w"))
    return ev


def main():
    td = Path(tempfile.mkdtemp())
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", M4_DATA=str(td), OMP_NUM_THREADS="8")
    sys.path.insert(0, str(M4))

    env2, run_dir, errs = make_inputs(td, env)
    ev1 = td / "eval"
    rc, o, e = run([M4 / "m4_eval.py", "--run", run_dir, "--step", "61170", "--out", ev1 / "PTC_s0_e30.npz", "--device", "cpu", "--workers", "1", "--bs", "2",
                    "--max_eps", "2"], env2)
    ok = not errs and rc == 0
    if ok:
        z = np.load(ev1 / "PTC_s0_e30.npz", allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        import m4_report as R
        sets = list(R.IN) + list(R.OOR)
        ok &= all(z[f"{q}/{s}"].shape == (2, 13) for s in sets for q in ("px/roll", "px/one", "z1", "z1/copy"))
        ok &= all(np.isfinite(z[f"{q}/{s}"][:, 4:]).all() for s in sets for q in ("px/roll", "px/one", "z1"))
        ok &= meta["action_stats_equal_config"] and meta["inputs_sha256"]["stats"] == R.sha256(td / "token_stats.npz")
    rc2, _, e2 = run([M4 / "m4_eval.py", "--run", run_dir, "--step", "61170"], env2)
    ok &= rc2 != 0 and "--out is required" in e2
    check("1. m4_eval: lc6p_eval keys and shapes, mid4 statistics and actions, --out required", bool(ok), " | ".join(errs)[-600:] + (e[-600:] if rc else ""))

    rc, o, e = run([M4 / "m4_dino_eval.py", "--out", ev1, "--device", "cpu", "--workers", "1", "--max_eps", "2", "--models", "2"], env2)
    ok = rc == 0
    vp = {}
    if ok:
        z = np.load(ev1 / "dino_mid4.npz", allow_pickle=False)
        m = json.load(open(ev1 / "dino_mid4.json"))
        st = np.load(td / "token_stats.npz")
        lo, hi = 1 / st["token_std"].max() ** 2, 1 / st["token_std"].min() ** 2
        labs = list(m["models"])
        ok &= labs == ["mid4_s0_e14", "mid4_s0_e15"] and m["V-list_s2_epoch14"]["passed"]
        for s in ("nine/a248", "ln1/a010"):
            for lab in labs:
                r = z[f"z1_std/{lab}/{s}"][:, 4:] / z[f"z1/{lab}/{s}"][:, 4:]
                ok &= bool(((r >= lo * (1 - 1e-6)) & (r <= hi * (1 + 1e-6))).all())
                ok &= z[f"px/roll_shared/{lab}/{s}"].shape == (2, 13) and z[f"px/roll_own/{lab}/{s}"].shape == (2, 13)
        vp = m["checks"]["V-pred"]
        ok &= all(f"{l}/nine/a248" in vp["rows"] for l in labs)
        rc3, _, e3 = run([M4 / "m4_dino_eval.py", "--out", ev1, "--device", "cpu", "--max_eps", "1", "--models", "1"], env2)
        ok &= rc3 != 0 and "never overwritten" in e3
    check("2. m4_dino_eval: keys, z1_std within the std bounds, V-list s2, V-pred rows, never overwritten", bool(ok),
          (e[-600:] if rc else f"V-pred max rel {vp.get('max_rel')}, stored on {vp.get('stored_gpu')}"))

    import m4_report as R
    counts = np.load(ROOT / "runs/lehami_cloth/prep/counts.npz", allow_pickle=False)
    vread = np.load(ROOT / "runs/lc6_patch/stage0/vread.npz", allow_pickle=False)
    sets = list(R.IN) + list(R.OOR)
    D0 = {s: np.asarray(counts[f"px/{s}"], np.float64) for s in sets}
    seed_u = {0: 0.48, 1: 0.52, 2: 0.50, 3: 0.54}
    sd = lambda lab: int(lab.split("_s")[1][0])
    ok, det = True, []
    # case A: PT-C 0.10 below every seed (0.48-0.54) -> 덜 당긴다 on every read size; H 참
    evA = fake_eval(td, counts, vread, sets, lambda s, i: 0.10, lambda s, lab: seed_u[sd(lab)], tag="A")
    st = td / "nostatus.json"
    rcA, _, eA = run([M4 / "m4_report.py", "--out", td / "repA", "--eval", evA, "--status", st, "--train_config", td / "none.json"], env)
    VA = json.load(open(td / "repA" / "m4_values.json")) if rcA == 0 else {}
    if VA:
        r = VA["sizes"]["nine/a248"]
        ok &= abs(r["u_roll"]["PT-C-mid4"]["value"] - 0.10) < 1e-9 and abs(r["u_roll"]["DINO-WM mid4"]["value"] - np.mean(list(seed_u.values()))) < 1e-9
        ok &= VA["ptc_pass"] and VA["base_pass"] and VA["seeds_used"] == [0, 1, 2, 3]
        read = {s: VA["sizes"][s]["V-read-D"] for s in R.OOR}
        ok &= all(VA["marks"][s] == (R.LESS if read[s] else R.NOREAD) for s in R.OOR)
        wantA = "참" if read["nine/a248"] and read["nine/a026"] else VA["H-mid4"]
        ok &= VA["H-mid4"] == wantA and VA["classes"]["PT-C-mid4"]["nine/a248"] == "kept" and VA["classes"]["DINO-WM mid4"]["nine/a248"] == "partial"
        ok &= all(VA["V-bridge-D"][s]["passed"] for s in R.H_SETS) and VA["V-card"]["passed"] and VA["V-complete"]["passed"]
        det.append(f"A {VA['H-mid4']}")
        rcA2, _, eA2 = run([M4 / "m4_report.py", "--out", td / "repA", "--eval", evA, "--status", st, "--train_config", td / "none.json"], env)
        ok &= rcA2 != 0 and "never overwritten" in eA2
    else:
        ok = False
        det.append(eA[-600:])
    # case B: PT-C = the base mean (0.51), seeds spread -> 다르지 않다; H 거짓
    evB = fake_eval(td, counts, vread, sets, lambda s, i: 0.51, lambda s, lab: seed_u[sd(lab)], tag="B")
    rcB, _, eB = run([M4 / "m4_report.py", "--out", td / "repB", "--eval", evB, "--status", st, "--train_config", td / "none.json"], env)
    VB = json.load(open(td / "repB" / "m4_values.json")) if rcB == 0 else {}
    if VB:
        read = {s: VB["sizes"][s]["V-read-D"] for s in R.OOR}
        ok &= all(VB["marks"][s] == (R.SAME if read[s] else R.NOREAD) for s in R.OOR)
        ok &= VB["H-mid4"] == ("거짓" if read["nine/a248"] and read["nine/a026"] else VB["H-mid4"])
        det.append(f"B {VB['H-mid4']}")
    else:
        ok = False
        det.append(eB[-300:])
    # case C: PT-C E1 0.9 > 0.80 -> fails G3 -> no marks, no classes
    evC = fake_eval(td, counts, vread, sets, lambda s, i: 0.10, lambda s, lab: seed_u[sd(lab)], e1_ptc=0.9, tag="C")
    rcC, _, eC = run([M4 / "m4_report.py", "--out", td / "repC", "--eval", evC, "--status", st, "--train_config", td / "none.json"], env)
    VC = json.load(open(td / "repC" / "m4_values.json")) if rcC == 0 else {}
    ok &= bool(VC) and not VC["ptc_pass"] and all(v is None for v in VC["marks"].values()) and VC["classes"] is None \
        and VC["H-mid4"] == "가르지 못함 (PT-C 가 범위 안 gate 를 넘지 못함)"
    # case D: PT-C diverged (status file)
    stD = td / "status_div.json"
    stD.write_text(json.dumps({"diverged": ["PTC_s0"]}))
    rcD, _, eD = run([M4 / "m4_report.py", "--out", td / "repD", "--eval", evA, "--status", stD, "--train_config", td / "none.json"], env)
    VD = json.load(open(td / "repD" / "m4_values.json")) if rcD == 0 else {}
    ok &= bool(VD) and VD["H-mid4"] == "가르지 못함 (학습 발산)" and "PT-C-mid4" not in VD["sizes"]["nine/a248"]["u_roll"]
    # case E: only seed 0 passes the gate (others E1 0.9) -> base row fails
    evE = fake_eval(td, counts, vread, sets, lambda s, i: 0.10, lambda s, lab: seed_u[sd(lab)], e1_dino=lambda lab: 0.5 if sd(lab) == 0 else 0.9, tag="E")
    rcE, _, eE = run([M4 / "m4_report.py", "--out", td / "repE", "--eval", evE, "--status", st, "--train_config", td / "none.json"], env)
    VE = json.load(open(td / "repE" / "m4_values.json")) if rcE == 0 else {}
    ok &= bool(VE) and VE["seeds_used"] == [0] and not VE["base_pass"] and VE["H-mid4"] == "가르지 못함 (기준 행이 범위 안 gate 를 넘지 못함)" \
        and VE["in_range_rows"]["base_note"] == "gate 를 넘지 못한 seed 를 넣음"
    # V-card: another card kind for DINO-WM
    evF = fake_eval(td, counts, vread, sets, lambda s, i: 0.10, lambda s, lab: seed_u[sd(lab)], tag="F")
    j = json.load(open(evF / "dino_mid4.json"))
    j["device"]["gpu"] = "Y"
    json.dump(j, open(evF / "dino_mid4.json", "w"))
    rcF, _, eF = run([M4 / "m4_report.py", "--out", td / "repF", "--eval", evF, "--status", st, "--train_config", td / "none.json"], env)
    ok &= rcF == 0 and not json.load(open(td / "repF" / "m4_values.json"))["V-card"]["passed"]
    check("3. m4_report on made-up files: u = g / d, H 참 / 거짓, gate, divergence, base row, V-bridge-D, V-card, classes, never overwritten", bool(ok),
          "; ".join(det) + (eC[-300:] if rcC else "") + (eD[-300:] if rcD else "") + (eE[-300:] if rcE else ""))

    rc, o, e = run([M4 / "m4_videos.py", "--out", td / "videos", "--eval", ev1, "--run", run_dir, "--seed", "0", "--threads", "8",
                    "--sets", json.dumps([["nine/a248", "OoD", "2.48x", [0]]])], env2)
    ok = rc == 0
    if ok:
        v = json.load(open(td / "videos" / "videos.json"))
        ok &= v["panels"] == ["GT", "DINO-WM mid4", "PT-C mid4"] and v["pngs_all_equal"] and len(v["videos"]) == 1
        c = v["videos"][0]
        ok &= set(c["rollout"]["checks"]) == {"DINO-WM mid4", "PT-C mid4"} and "z1_rel" in c["onestep"]["checks"]["DINO-WM mid4"]
        det = {p: (c["rollout"]["checks"][p].get("roll_mean_rel_max"), c["onestep"]["checks"][p].get("z1_rel")) for p in ("DINO-WM mid4", "PT-C mid4")}
    check("4. m4_videos: panels, one episode, checks, PNGs", bool(ok), e[-600:] if rc else str(det))

    sh = M4 / "run_m4_stage2.sh"
    r = subprocess.run(["bash", "-n", str(sh)], capture_output=True, text=True)
    sums = (M4 / "SHA256SUMS_m4_stage2").read_text() if (M4 / "SHA256SUMS_m4_stage2").exists() else ""
    txt = sh.read_text()
    ok = r.returncode == 0 and all(f in sums for f in ("m4_eval.py", "m4_dino_eval.py", "m4_report.py", "m4_videos.py"))
    ok &= all(f in txt for f in ("m4_eval.py\"", "m4_dino_eval.py\"", "m4_report.py\"", "m4_videos.py\"", "STAGE1_DIVERGED", "V-card"))
    check("5. run_m4_stage2.sh: bash -n, steps, sums", bool(ok), r.stderr[-200:])
    print(f"{N[0] - len(FAILS)}/{N[0]} ok" + (f"; FAILED: {FAILS}" if FAILS else ""), flush=True)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
