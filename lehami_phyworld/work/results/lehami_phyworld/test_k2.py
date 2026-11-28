"""Checks of the K2 code (notes/lehami.md, "K2"): lh_common.init_encoder_from, train_lehami.py --init-encoder, k2_check_step0.py,
chain_k2.sh and k2_report.py. CPU only: run with CUDA_VISIBLE_DEVICES= (no GPU is used).

 A  init_encoder_from on a LeWM-shaped weights file: the encoder values are replaced, the projector, action encoder and predictor stay the LH-P
    initial weights of the arm and seed (bit for bit, arms A, B, C), the transfer is strict (a missing, an extra, a reshaped or a retyped
    encoder key, a wrong file sha256 and a file without encoder keys all raise), tensors_sha256 follows the values.
 B  the default path is unchanged: train_lehami.py of before K2 (runs/lehami_phyworld/k2/orig, hashes in SHA256SUMS_lehami.txt) and the
    K2 build of it without --init-encoder give the same weights, log values and config (4 CPU steps).
 C  train_lehami.py --init-encoder (4 CPU steps): the run folder is k2_arm<A>_s<seed>, config.json has init_encoder (file sha256, tensors, encoder
    sha256) and host and otherwise the keys of the default config, the loss is finite, the weights differ from the default run's.
 D  k2_check_step0.py on CPU: strict transfer, encoder equal to LeWM run1's, other modules equal build_model, CLS of the same frames equal
    (bit for bit); and the two comparison functions find a changed tensor.
 E  k2_report.py: the conditions of H-K2a and H-K2b on made-up numbers ("two or more" counts the arms that passed rule 3, "all three" needs all
    three), rule 2 reading, arm results, and the whole report on a synthetic folder made from the stored LH-P evaluations (rule 3 passes with the
    stored values, a K2 name finds its own evaluation file).
 F  (--e2e) chain_k2.sh with the test hooks on CPU: step-0 check, training, evaluation and K0 readout of a tiny run; the K0 readout json of K2.
usage: le-wm/.venv/bin/python -I results/lehami_phyworld/test_k2.py [--e2e <out dir>]
The test prints pass or fail lines and values of the stored LH-P evaluations, never values read for K2.
"""
import argparse
import copy
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import k0_readout as K  # noqa: E402
import k0_table as KT  # noqa: E402
import k2_check_step0 as S0  # noqa: E402
import k2_report as K2  # noqa: E402
import lh_common as C  # noqa: E402
import make_report as MR  # noqa: E402
import report_lehami as RL  # noqa: E402

N_OK = N_BAD = 0
HERE = Path(__file__).resolve().parent
ORIG = C.ROOT / "runs" / "lehami_phyworld" / "k2" / "orig"
DINOWM = str(C.ROOT / "results" / "phyworld" / "main" / "eval_step60000.npz")


def ok(cond, msg):
    global N_OK, N_BAD
    N_OK += bool(cond)
    N_BAD += not cond
    print(("ok   " if cond else "FAIL ") + msg, flush=True)


# ---------------------------------------------------------------- A

def lewm_like_file(path, seed):
    """a weights file with the key layout of a LeWM JEPA state dict: encoder.* of an LH-P model of this seed, and keys outside the encoder"""
    m = C.build_model("A", seed=seed)
    sd = {f"encoder.{k}": v.clone() for k, v in m.encoder.state_dict().items()}
    sd.update({f"projector.{k}": v.clone() for k, v in m.projector.state_dict().items()})  # not copied
    sd["predictor.dummy"] = torch.zeros(3)
    torch.save(sd, path)
    return m, sd


def raises(f, *a, **k):
    try:
        f(*a, **k)
    except ValueError as e:
        return str(e)
    return None


def check_init(tmp):
    src, sd = lewm_like_file(tmp / "w.pt", seed=11)
    for arm in ("A", "B", "C"):
        m, ref = C.build_model(arm, seed=0), C.build_model(arm, seed=0)
        rec = C.init_encoder_from(m, tmp / "w.pt")
        enc_equal = all(torch.equal(m.encoder.state_dict()[k], src.encoder.state_dict()[k]) for k in src.encoder.state_dict())
        ok_o, n_o, d_o = S0.other_modules_equal(m, ref)
        changed = any(not torch.equal(m.encoder.state_dict()[k], ref.encoder.state_dict()[k]) for k in ref.encoder.state_dict())
        ok(enc_equal and ok_o and changed and n_o > 0, f"arm {arm}: encoder values replaced by the file's, the {n_o} other tensors equal build_model(arm, seed) bit for bit")
    ok(rec["encoder_tensors"] == len(src.encoder.state_dict()) and rec["keys_not_copied"] == len(sd) - rec["encoder_tensors"] and rec["keys_not_copied"] > 0
       and len(rec["encoder_sha256"]) == 64 and rec["weights_sha256"] == C.sha256_of(tmp / "w.pt"),
       f"the record: {rec['encoder_tensors']} encoder tensors, {rec['keys_not_copied']} keys not copied, file sha256 and encoder sha256")
    m = C.build_model("A", seed=0)
    ok(raises(C.init_encoder_from, m, tmp / "w.pt", "00000000") is not None and C.init_encoder_from(C.build_model("A", seed=0), tmp / "w.pt", C.sha256_of(tmp / "w.pt")[:12])
       and raises(C.init_encoder_from, m, tmp / "w.pt", C.sha256_of(tmp / "w.pt")[:12]) is None, "a wrong file sha256 raises, the right prefix passes")
    key = next(iter(sd))
    cases = {"missing key": {k: v for k, v in sd.items() if k != key},
             "extra key": {**sd, "encoder.extra.weight": torch.zeros(2)},
             "reshaped": {**sd, key: sd[key].reshape(-1)[:-1].clone() if sd[key].numel() > 1 else torch.zeros(5)},
             "retyped": {**sd, key: sd[key].to(torch.float16)},
             "no encoder keys": {k: v for k, v in sd.items() if not k.startswith("encoder.")}}
    for name, bad_sd in cases.items():
        torch.save(bad_sd, tmp / "bad.pt")
        mm = C.build_model("A", seed=0)
        before = {k: v.clone() for k, v in mm.encoder.state_dict().items()}
        msg = raises(C.init_encoder_from, mm, tmp / "bad.pt")
        untouched = all(torch.equal(mm.encoder.state_dict()[k], before[k]) for k in before)
        ok(msg is not None and untouched, f"strict: {name} -> {'raises' if msg else 'NO ERROR'} and the model is left as it was" + (f" ({msg[:60]}...)" if msg else ""))
    a, b = {"x": torch.arange(4.0), "y": torch.ones(2, 2)}, {"x": torch.arange(4.0), "y": torch.ones(2, 2)}
    ok(C.tensors_sha256(a) == C.tensors_sha256(b) and C.tensors_sha256(a) != C.tensors_sha256({**b, "y": torch.ones(2, 2) * 2}) and C.tensors_sha256(a) != C.tensors_sha256({"x": a["x"], "z": a["y"]}),
       "tensors_sha256: equal for equal tensors, different for another value or another name")


# ---------------------------------------------------------------- B and C

SMOKE = ["--steps", "4", "--ckpt-steps", "2,4", "--batch", "4", "--workers", "0", "--device", "cpu", "--precision", "fp32", "--threads", "8", "--max-clips", "64",
         "--log-every", "2", "--val-every", "100000", "--save-every", "100000", "--smoke-img-size", "56", "--val-batches", "2"]


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "8", **kw})


def train(script, out, extra=()):
    r = run([sys.executable, "-I", str(script), "--arm", "A", "--seed", "0", "--out", str(out), *SMOKE, *extra])
    return r


def log_values(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    skip = {"sec_per_step", "elapsed_s"}
    return [{k: v for k, v in r.items() if k not in skip} for r in rows]


def same_state(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def check_default_path_and_k2_run(tmp):
    if not (ORIG / "train_lehami.py").exists():
        ok(False, f"the LH-P files of before K2 are not in {ORIG}")
        return
    sums = dict(line.split()[::-1] for line in (HERE / "SHA256SUMS_lehami.txt").read_text().splitlines())
    ok(all(C.sha256_of(ORIG / f) == sums[f] for f in ("lh_common.py", "train_lehami.py")), "the saved LH-P files of before K2 have the hashes of SHA256SUMS_lehami.txt")
    r_old = train(ORIG / "train_lehami.py", tmp / "old")
    r_new = train(HERE / "train_lehami.py", tmp / "new")
    ok(r_old.returncode == 0 and r_new.returncode == 0, f"4 CPU steps with the LH-P file and with the K2 build (no --init-encoder) run (exit {r_old.returncode}, {r_new.returncode})"
       + ("" if r_old.returncode == 0 and r_new.returncode == 0 else " " + (r_old.stderr + r_new.stderr)[-300:]))
    if r_old.returncode or r_new.returncode:
        return
    for st in (2, 4):
        wo = torch.load(tmp / "old" / f"weights_step{st}.pt", map_location="cpu", weights_only=True)
        wn = torch.load(tmp / "new" / f"weights_step{st}.pt", map_location="cpu", weights_only=True)
        ok(same_state(wo, wn), f"default path: weights_step{st}.pt equal bit for bit ({len(wo)} tensors)")
    lo, ln = log_values(tmp / "old" / "log.jsonl"), log_values(tmp / "new" / "log.jsonl")
    ok(lo == ln and len(lo) >= 2, f"default path: log.jsonl values equal ({len(lo)} lines, without the time columns)")
    co, cn = json.loads((tmp / "old" / "config.json").read_text()), json.loads((tmp / "new" / "config.json").read_text())
    for c in (co, cn):
        c.pop("started_utc"), c.pop("code_sha256")
    ok(co == cn and "host" not in cn and "init_encoder" not in cn, "default path: config.json equal (except the start time and the code hashes), no K2 keys")
    # K2 run
    k2 = tmp / "k2_armA_s0"
    r = train(HERE / "train_lehami.py", k2, ["--init-encoder", str(C.LEWM_RUN1_WEIGHTS)])
    ok(r.returncode == 0 and "init encoder from" in r.stdout, f"train_lehami.py --init-encoder runs on CPU (exit {r.returncode}) " + ("" if r.returncode == 0 else r.stderr[-300:]))
    if r.returncode:
        return
    ck = json.loads((k2 / "config.json").read_text())
    ie = ck.pop("init_encoder")
    host = ck.pop("host")
    ck.pop("started_utc"), ck.pop("code_sha256")
    ok(ck == cn, "K2 config.json: the keys and values of the default config, plus init_encoder and host (without them it is equal)")
    ok(ie["weights_sha256"].startswith(C.LEWM_RUN1_SHA256) and ie["encoder_tensors"] == 198 and ie["keys_not_copied"] == 105 and len(ie["encoder_sha256"]) == 64 and host,
       f"K2 config.json: init_encoder = LeWM run1 file ({ie['weights_sha256'][:16]}), {ie['encoder_tensors']} tensors, {ie['keys_not_copied']} keys not copied; host {host}")
    wk = torch.load(k2 / "weights_step4.pt", map_location="cpu", weights_only=True)
    wn = torch.load(tmp / "new" / "weights_step4.pt", map_location="cpu", weights_only=True)
    lk = log_values(k2 / "log.jsonl")
    ok(not same_state(wk, wn) and all(np.isfinite([r[x] for x in ("loss", "pos_loss", "mom_loss", "sigreg_loss")]).all() for r in lk if r["kind"] == "train"),
       "K2 weights differ from the default run's (another encoder start) and the logged loss terms are finite")
    # the folder name without --out
    r = run([sys.executable, "-I", "-c", "import sys; sys.argv=['t','--arm','B','--seed','3','--init-encoder','x']; sys.path.insert(0, %r); import train_lehami as T; a=T.parse(); "
             "print(f\"{'k2_' if a.init_encoder else ''}arm{a.arm}_s{a.seed}\", a.init_encoder_sha256)" % str(HERE)])
    ok(r.stdout.split()[:1] == ["k2_armB_s3"] and r.stdout.split()[1] == C.LEWM_RUN1_SHA256, "the run name is k2_arm<A>_s<seed> with --init-encoder, and the default sha256 check is run1's")


# ---------------------------------------------------------------- D

def check_step0(tmp):
    r = run([sys.executable, "-I", str(HERE / "k2_check_step0.py"), "--arm", "B", "--seed", "1", "--device", "cpu", "--videos", "1", "--out", str(tmp / "s0.json")])
    res = json.loads((tmp / "s0.json").read_text()) if (tmp / "s0.json").exists() else {}
    ok(r.returncode == 0 and res.get("passed") is True and res["cls"]["equal"] and res["cls"]["frames"] == 32 and res["cls"]["dim"] == 192 and res["encoder_equal_to_lewm"]["equal"]
       and res["other_modules_equal_to_build_model"]["equal"] and res["init_encoder"]["weights_sha256"].startswith(C.LEWM_RUN1_SHA256) and res["gpu"] == "cpu" and res["host"],
       "k2_check_step0.py (arm B, seed 1, CPU): strict transfer, encoder and CLS of 32 frames equal LeWM run1's, other modules equal build_model; json has GPU, host, hashes")
    a, b = C.build_model("A", seed=0), C.build_model("A", seed=0)
    ok(S0.other_modules_equal(a, b)[0] and S0.encoders_equal(a, b)[0], "the comparison functions: two equal builds are equal")
    with torch.no_grad():
        b.projector.net[0].weight[0, 0] += 1e-6
        b.encoder.embeddings.cls_token[0, 0, 0] += 1e-6
    ok(not S0.other_modules_equal(a, b)[0] and not S0.encoders_equal(a, b)[0], "the comparison functions find a changed tensor of the projector and of the encoder")


# ---------------------------------------------------------------- E

def sp(fast, fslope, idslope):
    z = {"videos": 1, "true": 0.0, "real": 0.0, "real_slope": 0.0}
    return {"fast": {**z, "real": fast, "real_slope": fslope}, "ID": {**z, "real_slope": idslope}, "slow": dict(z)}


def check_hypotheses():
    f = lambda r3, x, s: {"rule3": r3, "x_r2": x, "S": s}  # noqa: E731
    P = "pass"
    v = lambda h: (h["hypotheses"]["H-K2a"]["verdict"], h["hypotheses"]["H-K2b"]["verdict"])  # noqa: E731
    h = K2.hypotheses_k2({"A": f(P, 0.5, False), "B": f(P, 0.6, False), "C": f(P, 0.7, False)})
    ok(v(h) == ("맞음", "반박"), f"S misses in all three, x R2 below 0.9 in all three -> H-K2a 맞음, H-K2b 반박 {v(h)}")
    h = K2.hypotheses_k2({"A": f(P, 0.97, True), "B": f(P, 0.96, True), "C": f(P, 0.5, False)})
    ok(v(h) == ("반박", "맞음"), f"S passes in two arms (x R2 high) -> H-K2a 반박, H-K2b 맞음 {v(h)}")
    h = K2.hypotheses_k2({"A": f(P, 0.97, True), "B": f(P, 0.5, False), "C": f(P, 0.5, False)})
    ok(v(h) == ("가르지 못함", "가르지 못함"), f"one arm passes S: neither a prediction nor a refutation {v(h)}")
    # "two or more": the checkpoints that passed rule 3 and meet the condition; a checkpoint without rule 3 does not count
    h = K2.hypotheses_k2({"A": f(P, 0.97, True), "B": f("FAIL", 0.97, True), "C": f(P, 0.5, False)})
    ok(v(h) == ("가르지 못함", "가르지 못함") and h["hypotheses"]["H-K2a"]["refutation"]["arms_meeting"] == ["A"], "two arms meet the condition but one of them failed rule 3: it counts one, not two")
    h = K2.hypotheses_k2({"A": f(P, 0.97, True), "B": f(P, 0.97, True), "C": f("FAIL", 0.1, False)})
    ok(v(h) == ("반박", "맞음"), "two arms that passed rule 3 meet 'two or more': the third arm without rule 3 does not matter")
    # "all three": all three must pass rule 3 and meet the condition
    h = K2.hypotheses_k2({"A": f(P, 0.5, False), "B": f(P, 0.5, False), "C": f("FAIL", 0.5, False)})
    ok(v(h) == ("가르지 못함", "가르지 못함") and not h["all_three_passed_rule3"], "S misses in the two arms that passed rule 3 and the third failed rule 3: 'all three' is not met")
    h = K2.hypotheses_k2({"A": f(P, 0.5, False), "B": f(P, 0.5, False), "C": None})
    ok(v(h) == ("가르지 못함", "가르지 못함"), "an arm that was not read counts as not met")
    # thresholds: x R2 0.95 or more, below 0.9
    h = K2.hypotheses_k2({"A": f(P, 0.8999, False), "B": f(P, 0.8999, False), "C": f(P, 0.8999, False)})
    h2 = K2.hypotheses_k2({"A": f(P, 0.9, False), "B": f(P, 0.9, False), "C": f(P, 0.9, False)})
    ok(h["hypotheses"]["H-K2b"]["refutation"]["met"] and not h2["hypotheses"]["H-K2b"]["refutation"]["met"], "x R2 'below 0.9' excludes 0.9 itself")
    h = K2.hypotheses_k2({"A": f(P, 0.95, True), "B": f(P, 0.95, True), "C": f(P, 0.9499, True)})
    ok(h["hypotheses"]["H-K2b"]["prediction"]["met"] and h["hypotheses"]["H-K2b"]["prediction"]["arms_meeting"] == ["A", "B"], "x R2 '0.95 or more' includes 0.95 (two arms are enough)")
    h = K2.hypotheses_k2({"A": f(P, float("nan"), True), "B": f(P, float("nan"), True), "C": f(P, float("nan"), False)})
    ok(not h["hypotheses"]["H-K2b"]["prediction"]["met"] and not h["hypotheses"]["H-K2b"]["refutation"]["met"], "a NaN x R2 meets no condition")
    # rule 2 and the arm result
    ok(K2.erase_reading({"G1": True, "S": True}, "pass") == ("none", []) and K2.erase_reading({"G1": True, "S": False}, "pass") == ("erased", ["S"])
       and K2.erase_reading({"G1": False, "S": False}, "pass") == ("erased", ["G1", "S"]) and K2.erase_reading({"G1": True, "S": True}, "FAIL")[0] == "not_read"
       and K2.erase_reading({"G1": True, "S": True}, "not comparable")[0] == "not_read", "rule 2: both pass -> not erased; a failed item -> erased with the items; no rule 3 -> not read")
    ok(K2.arm_result({0: (True, "follows"), 1: (True, "follows")})[0] == (True, "follows") and K2.arm_result({0: (True, "follows"), 1: (False, "follows")})[0] is None
       and K2.arm_result({0: (True, "follows"), 1: None})[0] is None and "seed 0 만" in K2.arm_result({0: (True, "follows"), 1: None})[1], "arm result: the same in both seeds, else values only")


def synth(folder, ins, cls_by_arm, perturb=None):
    """K0-like json and npz for K2_<A>0_<step> built from the stored LH-P evaluations (the stored values as the q of the K2 checkpoint)"""
    folder.mkdir(parents=True, exist_ok=True)
    for arm in "ABC":
        for st in (61170, 30000):
            path = C.RUNS / f"arm{arm}_s0" / f"eval_step{st}" / f"eval_step{st}.npz"
            L = RL.load_eval(path)
            sj = json.loads(path.with_suffix(".json").read_text())
            scf = json.loads(Path(f"{path.with_suffix('')}_cf.json").read_text())
            speeds, radius = K.real_columns(L, {}, ins[: len(L["params"])])
            proj = {"dim": 96, "xy_ridge_held_out_r2": sj["check"]["xy_ridge"]["held_out_r2"], "xy_mlp_held_out_r2": sj["check"]["xy_mlp"]["held_out_r2"],
                    "r_ridge_held_out_r2": sj["check"]["r_ridge"]["held_out_r2"], "speeds": speeds, "radius_real": radius, "check_cf": scf["check_real_frames"]}
            x, c_sp = cls_by_arm[arm]
            cls = {**copy.deepcopy(proj), "dim": 192, "xy_mlp_held_out_r2": [x, 0.9], "speeds": c_sp}
            name = K2.ck_name(arm, 0, st)
            j = {"name": name, "kind": "lehami", "arm": arm, "seed": 0, "weights_step": st, "weights": sj["weights"], "weights_sha256": sj["weights_sha256"].ljust(64, "0"), "gpu": sj["gpu"],
                 "host": "test", "torch": "t", "seconds": 1, "protocol": {"fit_videos": 3000, "eval_videos": 1056, "eval_video_ids": None, "full": True}, "features": {"cls": cls, "proj": proj}}
            if perturb and name in perturb:
                perturb[name](j)
            np.savez_compressed(folder / f"k0_{name}.npz", proj_real=L["q_real"], proj_xy_cf_real=L["xy_cf_real"], fit_videos=L["fit_videos"], proj_fit=L["emb_fit"])
            (folder / f"k0_{name}.json").write_text(json.dumps(j, default=float))


def check_report(tmp):
    D = MR.analyse(DINOWM)
    ins = D["ok"]["real"]
    good, poor = sp(5.2, 0.9, 0.99), sp(5.2, 0.9, 0.5)
    k2_eval, k2_run = K2.eval_path, K2.run_dir
    K2.eval_path = lambda a, s, st, k2=True: C.RUNS / f"arm{a}_s{s}" / f"eval_step{st}" / f"eval_step{st}.npz"  # stand-ins: the LH-P evaluations
    K2.run_dir = lambda a, s: C.TRAIN_RUNS / f"arm{a}_s{s}"
    try:
        d1 = tmp / "k0_good"
        synth(d1, ins, {a: (0.98, good) for a in "ABC"})
        ns = argparse.Namespace(value_tol=0.01, dinowm=DINOWM, allow_gpu_mismatch=False)
        d = K2.build(d1, ins, only={("A", 0), ("B", 0), ("C", 0)})
        ok(all(d["cmp"][K2.ck_name(a, 0, 61170)]["verdict"] == "pass" for a in "ABC"), "rule 3: every K2 checkpoint passes with the stored values as its q (the K2 name finds its own evaluation file)")
        ok(all(d["erase"][(a, 0)][0] == "none" for a in "ABC") and d["hyp"]["hypotheses"]["H-K2a"]["verdict"] == "반박" and d["hyp"]["hypotheses"]["H-K2b"]["verdict"] == "맞음",
           f"all CLS pass G1 and S with x R2 0.98: not erased in all arms, H-K2a {d['hyp']['hypotheses']['H-K2a']['verdict']}, H-K2b {d['hyp']['hypotheses']['H-K2b']['verdict']}")
        md = K2.report_md(d, ns)
        ok(all(s in md for s in ("## 장치", "## K2 의 행", "## 규칙 3", "## 규칙 2", "## gate, class, arm", "## 가설 H-K2a, H-K2b")) and "지우지 않음" in md and "LH-P A_s0" in md and "K2 A_s0" in md,
           "the md has the sections, the LH-P and K2 rows next to each other and the rule 2 reading")
        d2 = tmp / "k0_poor"
        synth(d2, ins, {"A": (0.5, poor), "B": (0.6, poor), "C": (0.7, poor)}, perturb={K2.ck_name("C", 0, 61170): lambda j: j["features"]["proj"]["speeds"]["fast"].__setitem__("real", j["features"]["proj"]["speeds"]["fast"]["real"] + 0.5)})
        dd = K2.build(d2, ins, only={("A", 0), ("B", 0), ("C", 0)})
        ok(dd["cmp"][K2.ck_name("C", 0, 61170)]["verdict"] == "FAIL" and dd["erase"][("C", 0)][0] == "not_read" and dd["erase"][("A", 0)][0] == "erased" and dd["erase"][("A", 0)][1] == ["S"],
           "an arm whose q was not reproduced (rule 3 FAIL) is not read for rule 2; the others are erased because S misses")
        ok(dd["hyp"]["hypotheses"]["H-K2a"]["verdict"] == "가르지 못함" and not dd["hyp"]["all_three_passed_rule3"], "'all three' conditions are not met with an arm that failed rule 3")
        # the script runs and writes md and json
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
        code = ("import sys; sys.path.insert(0, %r); import k2_report as K; import lh_common as C; "
                "K.eval_path = lambda a, s, st, k2=True: C.RUNS / f'arm{a}_s{s}' / f'eval_step{st}' / f'eval_step{st}.npz'; K.run_dir = lambda a, s: C.TRAIN_RUNS / f'arm{a}_s{s}'; "
                "sys.argv = ['k2_report.py', '--out', %r, '--k0', %r]; K.main()" % (str(HERE), str(tmp / "out"), str(d1)))
        r = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, env=env)
        R = json.loads((tmp / "out" / "k2_report.json").read_text()) if (tmp / "out" / "k2_report.json").exists() else {}
        ok(r.returncode == 0 and (tmp / "out" / "k2_report.md").exists() and set(R) >= {"rule3", "erase", "hypotheses", "arms", "sha256"} and R["hypotheses"]["hypotheses"]["H-K2b"]["verdict"] == "맞음",
           f"k2_report.py runs and writes k2_report.md and k2_report.json (exit {r.returncode}) " + (r.stderr[-300:] if r.returncode else ""))
    finally:
        K2.eval_path, K2.run_dir = k2_eval, k2_run


# ---------------------------------------------------------------- F

def check_e2e(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tag = "_test"
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "8", "LH_K2_TAG": tag, "LH_K2_K0OUT": str(out / "k0"), "LH_DEVICE": "cpu", "LH_BENCH": "0",
           "LH_EVAL_STEPS": "4", "LH_EVAL_ARGS": "--fit-videos 64 --max-eval 8 --device cpu", "LH_K0_ARGS": "--fit-videos 64 --max-eval 8"}
    run_dir = C.TRAIN_RUNS / f"k2_armA_s0{tag}"
    log_dir = C.RUNS / f"k2_armA_s0{tag}"
    for d in (run_dir, log_dir):
        if d.exists():
            subprocess.run(["rm", "-rf", str(d)])
    r = subprocess.run(["bash", str(HERE / "chain_k2.sh"), "A", "0", "--steps", "4", "--ckpt-steps", "4", "--batch", "4", "--workers", "0", "--precision", "fp32", "--threads", "8", "--max-clips", "64",
                        "--log-every", "2", "--val-every", "100000", "--save-every", "100000", "--smoke-img-size", "56", "--val-batches", "2"], capture_output=True, text=True, env=env)
    ok(r.returncode == 0 and "chain k2_armA_s0_test done" in r.stdout, f"chain_k2.sh (test hooks, CPU, 4 steps, 8 eval videos) runs to the end (exit {r.returncode}) " + ("" if r.returncode == 0 else r.stdout[-400:] + r.stderr[-400:]))
    s0 = json.loads((log_dir / "step0_check.json").read_text()) if (log_dir / "step0_check.json").exists() else {}
    ok(s0.get("passed") is True and (log_dir / "CHAIN_DONE").exists() and (run_dir / "TRAIN_DONE").exists() and (run_dir / "weights_step4.pt").exists()
       and (log_dir / "eval_step4" / "eval_step4_cf.npz").exists(), "the chain wrote the step-0 check (passed), the weights, TRAIN_DONE, the evaluation and CHAIN_DONE")
    kj = out / "k0" / "k0_K2_A0_4.json"
    kk = json.loads(kj.read_text()) if kj.exists() else {}
    ok(kk.get("kind") == "lehami" and kk.get("dims") == {"cls": 192, "proj": 96} and kk["code_sha256"]["k0_readout.py"] == C.sha256_of(HERE / "k0_readout.py"),
       "the K0 readout (k0_readout.py, not changed) of the K2 checkpoint is there: CLS 192 and q 96")
    ck = json.loads((run_dir / "config.json").read_text())
    ok("init_encoder" in ck and ck["host"], "config.json of the chain run has init_encoder and host")
    for d in (run_dir, log_dir):
        subprocess.run(["rm", "-rf", str(d)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e2e", default="", help="output folder for the chain run (F); without it F is skipped")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    torch.set_num_threads(8)
    with tempfile.TemporaryDirectory(dir=str(C.RUNS)) as t:
        t = Path(t)
        print("== A: init_encoder_from")
        check_init(t)
        print("== E: hypotheses and the report")
        check_hypotheses()
        check_report(t)
        print("== D: step 0")
        check_step0(t)
        print("== B, C: the default path and a K2 run")
        torch.set_grad_enabled(True)
        check_default_path_and_k2_run(t)
        torch.set_grad_enabled(False)
    if a.e2e:
        print("== F: chain_k2.sh")
        check_e2e(a.e2e)
    print(f"{N_OK} ok, {N_BAD} failed")
    sys.exit(1 if N_BAD else 0)


if __name__ == "__main__":
    main()
