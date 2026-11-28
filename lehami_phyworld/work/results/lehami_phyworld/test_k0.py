"""Checks of k0_readout.py, k0_table.py and k0_all.sh. CPU only: run with CUDA_VISIBLE_DEVICES= (no GPU is used).

 A  BothEncoder on random-weight models (LH-P arm A and C, and the LeWM config): "cls" is the CLS token of the encoder (computed here with
    lh_common.vit_cls on the same preprocessed frames), "proj" is model.encode()["emb"], projector(cls) = proj, chunks are joined in order,
    the hook is removed afterwards, a projector input that is not 192 wide stops the run.
 B  real_columns (the call into report_lehami.summarize) on the stored evaluation files of A0 .. C1 and LeWM run1 .. run3 gives the real
    columns of the stored reports to the last digit, with the one-step and rollout readouts replaced by NaN (K0 has no predictor).
 C  the rules of k0_table.py on made-up numbers: G1, S, places (rule 4), arm places (rule 5), LeWM control (rule 2), float16 steps.
 D  rule 1 of k0_table.py on a synthetic folder made from the stored evaluation files (limits 0.01 and one float16 step counted on bit patterns, GPU kind, weights,
    information items without a limit, the difference to emb_fit), and the places, arms and control of build() with stand-in verdicts
    (rule 1 fail, q pass differs from the stored q, LeWM without rule 1, LeWM CLS fail, no LeWM run, one seed), md and json of the script.
 H  the hypotheses section of k0_table.py (the note's "가설을 읽는 방식"): per-seed conditions, both seeds needed, rule 1 and the values-only items make a
    condition not judgeable (counted as not met), rule 2 states, thresholds 0.9 and 0.95, the reading choices for H-K0b.
 E  the 3,000 fit videos and the 1,056 eval videos do not repeat each other (positions, params, files).
 G  k0_all.sh: the checkpoints of each GPU kind and the GPU index by name (dry run, nothing is started).
 F  (--e2e) k0_readout.py and eval_lehami.py / eval_phyworld.run_eval on the same small input (64 fit videos, 8 eval videos, CPU): the "proj"
    arrays, proj_fit, probe outputs, cross-fit readouts, held-out R2 and check dicts are identical bit for bit, and the CLS dimension is 192.
usage: le-wm/.venv/bin/python -I results/lehami_phyworld/test_k0.py [--e2e <out dir>]
The test prints only pass or fail lines and values of the stored LH-P and LeWM evaluations (already in the reports), never values read by K0.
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

import lh_common as C  # noqa: E402
import k0_readout as K  # noqa: E402
import k0_table as KT  # noqa: E402
import make_report as MR  # noqa: E402
import eval_phyworld as EP  # noqa: E402
import report_lehami as RL  # noqa: E402

N_OK = N_BAD = 0
DINOWM = str(C.ROOT / "results" / "phyworld" / "main" / "eval_step60000.npz")


def ok(cond, msg):
    global N_OK, N_BAD
    N_OK += bool(cond)
    N_BAD += not cond
    print(("ok   " if cond else "FAIL ") + msg, flush=True)


# ---------------------------------------------------------------- A

def lewm_model():
    import hydra
    from omegaconf import OmegaConf

    cfg = json.loads((C.TRAIN_RUNS.parent / "lewm_phyworld" / "home" / "checkpoints" / "lewm_phyworld_parabola" / "config.json").read_text())
    return hydra.utils.instantiate(OmegaConf.create(cfg))


def check_encoder(label, model, n=20, bs=7):
    torch.manual_seed(0)
    model.eval()
    for m in model.modules():  # make the BatchNorm statistics differ from the default (0, 1)
        if isinstance(m, torch.nn.BatchNorm1d):
            m.running_mean.normal_(0, 0.5)
            m.running_var.uniform_(0.5, 2.0)
    dev = torch.device("cpu")
    u8 = np.random.RandomState(1).randint(0, 256, (n, 224, 224, 3)).astype(np.uint8)
    both = K.BothEncoder(model, dev)
    both.enc.bs = bs  # several chunks
    z = both(u8)
    q, cls = z[:, :-C.ENC_DIM], z[:, -C.ENC_DIM:]
    pix = both.enc.prep({"pixels": torch.from_numpy(u8).permute(0, 3, 1, 2)})["pixels"]
    with torch.no_grad():
        ref_cls = torch.cat([C.vit_cls(model, pix[s : s + bs]) for s in range(0, n, bs)])
        ref_q = torch.cat([model.projector(ref_cls[s : s + bs]) for s in range(0, n, bs)])
        enc_q = torch.cat([model.encode({"pixels": pix[s : s + bs].unsqueeze(0)})["emb"][0] for s in range(0, n, bs)])
    ok(cls.shape == (n, 192) and torch.equal(cls, ref_cls.float()), f"{label}: cls = the encoder's CLS token (lh_common.vit_cls), shape {tuple(cls.shape)}, all {n} frames in 3 chunks")
    ok(torch.equal(q, ref_q.float()) and torch.equal(q, enc_q.float()), f"{label}: proj = projector(cls) = model.encode()['emb']")
    ok(both.recompute_diff == 0.0 and both.dim_q == q.shape[1], f"{label}: projector recomputed on the grabbed CLS gives q again (max diff {both.recompute_diff}), dim of q {both.dim_q}")
    ok(not (q.shape == cls.shape and torch.equal(q, cls)), f"{label}: cls and proj are different tensors")
    both.close()
    ok(len(model.projector._forward_pre_hooks) == 0, f"{label}: the hook is removed after close()")

    class Stub(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.projector = torch.nn.Linear(64, 96)

        def encode(self, info):
            x = info["pixels"][0].flatten(1)[:, :64]  # (n, 64): the projector input is 64 wide
            return {"emb": self.projector(x).unsqueeze(0)}

    stub = Stub().eval()
    bad = K.BothEncoder(stub, dev)
    try:
        bad(u8[:4])
        stopped = False
    except AssertionError:
        stopped = True
    bad.close()
    ok(stopped, f"{label}: a projector input that is not the (n, 192) CLS token stops the run")


# ---------------------------------------------------------------- B

STORED = {f"{a}{s}": C.RUNS / f"arm{a}_s{s}" / "eval_step61170" / "eval_step61170.npz" for a in "ABC" for s in (0, 1)}
STORED.update({n: C.ROOT / p for n, p in KT.LEWM_STORED.items()})


def stored_report():
    r = json.loads((C.HERE / "report_step61170_s01" / "report.json").read_text())
    out = {}
    for k, v in r["lehami"].items():  # A_s0 -> A0
        out[f"{k[0]}{k[-1]}"] = v["summary"]
    for k, v in r["lewm"].items():
        out[k] = v["summary"]
    return out


def check_real_columns(ins_all):
    rep = stored_report()
    for name, path in STORED.items():
        L = RL.load_eval(path)
        N = len(L["params"])
        L2 = dict(L)
        for kind in ("onestep", "rollout"):  # K0: no predictor
            L2[f"xy_cf_{kind}"] = np.full_like(L["xy_cf_real"], np.nan)
            L2[f"r_cf_{kind}"] = np.full_like(L["r_cf_real"], np.nan)
        sp, rad = K.real_columns(L2, {}, ins_all[:N])
        worst = 0.0
        for g in ("ID", "slow", "fast"):
            for k in ("videos", "true", "real", "real_slope"):
                worst = max(worst, abs(sp[g][k] - rep[name][g][k]))
        ok(worst == 0.0, f"real columns of {name} (stored evaluation, NaN predictions) equal the stored report: largest difference {worst:.1e}")


# ---------------------------------------------------------------- C

def sp(fast, fslope, idslope):
    z = {"videos": 1, "true": 0.0, "real": 0.0, "real_slope": 0.0}
    return {"fast": {**z, "real": fast, "real_slope": fslope}, "ID": {**z, "real_slope": idslope}, "slow": dict(z)}


def fake(name, cls_sp, q_sp, kind=None, full=True):
    return {"name": name, "kind": kind or ("lewm" if name.startswith("run") else "lehami"), "protocol": {"full": full},
            "features": {"cls": {"speeds": cls_sp}, "proj": {"speeds": q_sp}}}


def check_rules():
    ok(KT.g1_pass(sp(4.7, 0.7, 0)) and not KT.g1_pass(sp(4.699, 0.7, 0)) and not KT.g1_pass(sp(4.7, 0.699, 0)) and not KT.g1_pass(sp(np.nan, 1, 0)),
       "G1: fast mean >= 4.7 and fast slope >= 0.7 (point estimates; NaN fails)")
    ok(KT.s_pass(sp(0, 0, 0.8)) and not KT.s_pass(sp(0, 0, 0.799)) and not KT.s_pass(sp(0, 0, np.nan)), "S: ID slope >= 0.8")
    ok([KT.place_of(True, False), KT.place_of(False, False), KT.place_of(True, True), KT.place_of(False, True)] == ["pq", "enc", "none", "undecided"],
       "rule 4: CLS pass / q fail -> projector and q; both fail -> encoder; both pass -> none to find; CLS fail / q pass -> not decided")
    ok(KT.arm_place({0: "pq", 1: "pq"}) == ("pq", "projector 와 q 쪽") and KT.arm_place({0: "pq", 1: "enc"}) == (None, "두 seed 가 다름: 값만")
       and KT.arm_place({0: "undecided", 1: "undecided"})[0] == "undecided" and KT.arm_place({0: None, 1: None}) == (None, "-"),
       "rule 5: same place in both seeds -> arm place; differing seeds -> values only; nothing read -> '-'")
    k, t = KT.arm_place({0: "pq", 1: None}, {0: None, 1: None})
    ok(k is None and t == "seed 1 을 읽지 않음: 값만", f"rule 5: seed 1 not read -> '{t}'")
    k, t = KT.arm_place({0: "pq", 1: None}, {0: None, 1: "규칙 1 FAIL"})
    ok(k is None and "seed 1 에 자리가 없음 (규칙 1 FAIL)" in t and "읽지 않음" not in t, f"rule 5: seed 1 read but no place (rule 1) -> '{t}'")

    good = {f"run{i}": fake(f"run{i}", sp(5.2, 0.9, 0.99), sp(5.2, 0.9, 0.99)) for i in (1, 2, 3)}
    passed = {n: {"verdict": "pass"} for n in good}
    ok(KT.control_status(good, passed)[0] == "pass", "rule 2: three LeWM runs with CLS passing G1 and S, rule 1 passed -> pass")
    bad = dict(good, run2=fake("run2", sp(5.2, 0.9, 0.79), sp(5.2, 0.9, 0.99)))
    ok(KT.control_status(bad, passed)[0] == "fail", "rule 2: one run below S -> fail")
    ok(KT.control_status(good, dict(passed, run3={"verdict": "FAIL"}))[0] == "unverified", "rule 2: a LeWM run without rule 1 -> cannot be verified")
    ok(KT.control_status({"run1": good["run1"], "run2": good["run2"]}, passed)[0] == "partial" and KT.control_status({}, {})[0] == "none", "rule 2: two runs -> partial, no run -> none")
    two = {"run1": good["run1"], "run2": bad["run2"]}
    ok(KT.control_status(two, passed)[0] == "fail" and KT.control_status({"run1": good["run1"], "run2": good["run2"]}, dict(passed, run2={"verdict": "FAIL"}))[0] == "unverified",
       "rule 2: with only two runs read, a CLS below S is already a fail and a run without rule 1 already makes the control unverifiable")
    ok(KT.control_status({n: fake(n, sp(5.2, 0.9, 0.99), sp(5.2, 0.9, 0.99), full=False) for n in good}, passed)[0] == "none", "rule 2: LeWM test runs do not count")

    one = np.float16(1.0)
    up1 = np.nextafter(one, np.float16(np.inf))
    up2 = np.nextafter(up1, np.float16(np.inf))
    zero = np.float16(0.0)
    arr = lambda x: np.array([x], np.float16)  # noqa: E731
    ok(KT.f16_steps(arr(one).astype(np.float32), arr(one)) == (0, 0, 1.0) and KT.f16_steps(arr(up1).astype(np.float32), arr(one))[:2] == (1, 0)
       and KT.f16_steps(arr(up2).astype(np.float32), arr(one))[:2] == (2, 1) and KT.f16_steps(arr(one).astype(np.float32), arr(up2))[:2] == (2, 1),
       "float16 steps (bit patterns): equal 0, one neighbour 1, two neighbours 2 (beyond), either direction")
    ok(KT.f16_steps(np.array([1e-9], np.float32), arr(zero))[1] == 0 and KT.f16_steps(arr(np.float16(-2.0)).astype(np.float32), arr(np.float16(2.0)))[1] == 1,
       "float16 steps: a value rounding to 0 is equal to 0; -2 against 2 is beyond")
    # the cases of the spacing definition that counted two steps as one: below a power of two, and across zero
    two = np.array([0x3FFE], np.uint16).view(np.float16)  # 1.998047, two bit patterns below 2.0
    twof = np.array([0x4000], np.uint16).view(np.float16)  # 2.0
    ok(KT.f16_steps(two.astype(np.float32), twof)[:2] == (2, 1) and KT.f16_steps(twof.astype(np.float32), two)[:2] == (2, 1)
       and KT.f16_steps(np.array([0x3FFF], np.uint16).view(np.float16).astype(np.float32), twof)[:2] == (1, 0),
       "float16 steps: 1.998047 and 2.0 are two steps apart across the power of two (the spacing at 2.0 would have counted one)")
    pos, neg = np.array([0x0001], np.uint16).view(np.float16), np.array([0x8001], np.uint16).view(np.float16)  # +/- the smallest subnormal
    ok(KT.f16_steps(pos.astype(np.float32), neg)[:2] == (2, 1) and KT.f16_steps(pos.astype(np.float32), arr(zero))[:2] == (1, 0)
       and KT.f16_steps(arr(np.float16(-0.0)).astype(np.float32), arr(zero))[:2] == (0, 0), "float16 steps: +smallest and -smallest are two steps apart (through 0), +0 and -0 are equal")


# ---------------------------------------------------------------- D

_PRE = {}


def pre(name, ins_all):
    """stored evaluation of `name`: the real columns (K0's call), the stored json and the arrays; read once"""
    if name not in _PRE:
        path = STORED[name]
        L = RL.load_eval(path)
        N = len(L["params"])
        speeds, radius = K.real_columns(L, {}, ins_all[:N])
        _PRE[name] = {"sj": json.loads(path.with_suffix(".json").read_text()), "scf": json.loads(Path(f"{path.with_suffix('')}_cf.json").read_text()),
                      "speeds": speeds, "radius": radius, "dim": int(L["emb_real"].shape[-1]),
                      "q": (L["q_real"] if "q_real" in L else L["emb_real"].astype(np.float32)), "xy_cf": L["xy_cf_real"], "fit_videos": L["fit_videos"],
                      "emb_fit": L.get("emb_fit")}
    return _PRE[name]


def synth_k0(folder, ins_all, cls_speeds, only=None, perturb=None, arrays_fn=None):
    """k0_<NAME>.json/.npz of the stored evaluations: the stored values as the 'proj' feature, the given CLS speeds. perturb[name](j) edits the
    json, arrays_fn[name](arrays) the npz arrays, before they are written"""
    folder.mkdir(parents=True, exist_ok=True)
    for name in STORED:
        if only and name not in only:
            continue
        P = pre(name, ins_all)
        sj, scf = P["sj"], P["scf"]
        arm = name[0] if name[0] in "ABC" else None
        proj = {"dim": P["dim"], "xy_ridge_held_out_r2": list(sj["check"]["xy_ridge"]["held_out_r2"]),
                "xy_mlp_held_out_r2": list(sj["check"]["xy_mlp"]["held_out_r2"]), "r_ridge_held_out_r2": list(sj["check"]["r_ridge"]["held_out_r2"]),
                "speeds": copy.deepcopy(P["speeds"]), "radius_real": P["radius"], "check_cf": copy.deepcopy(scf["check_real_frames"])}
        cls = copy.deepcopy(proj)
        cls["dim"] = 192
        cls["speeds"] = cls_speeds[name]
        j = {"name": name, "kind": "lehami" if arm else "lewm", "arm": arm, "seed": int(name[1]) if arm else None, "weights_step": 61170 if arm else None,
             "weights": sj["weights"], "weights_sha256": (sj.get("weights_sha256") or "0" * 16).ljust(64, "0"), "gpu": sj.get("gpu", "gpu"), "host": "test",
             "torch": "t", "seconds": 1, "protocol": {"fit_videos": 3000, "eval_videos": 1056, "eval_video_ids": None, "full": True},
             "features": {"cls": cls, "proj": proj}}
        arrays = {"proj_real": P["q"].copy(), "proj_xy_cf_real": P["xy_cf"].copy(), "fit_videos": P["fit_videos"]}
        if P["emb_fit"] is not None:
            arrays["proj_fit"] = P["emb_fit"].copy()
        if perturb and name in perturb:
            perturb[name](j)
        if arrays_fn and name in arrays_fn:
            arrays_fn[name](arrays)
        np.savez_compressed(folder / f"k0_{name}.npz", **arrays)
        (folder / f"k0_{name}.json").write_text(json.dumps(j, default=float))


def steps_up(x32, n_steps, mask):
    """x32 with the masked entries moved n_steps float16 steps up (as float32 values of float16 numbers)"""
    y = x32.astype(np.float16)
    for _ in range(n_steps):
        y = np.where(mask, np.nextafter(y, np.float16(np.inf)), y)
    return y.astype(np.float32)


def rule1(folder, name, ins_all, tol=0.01, allow=False):
    j = json.loads((folder / f"k0_{name}.json").read_text())
    return KT.compare_one(j, folder, {}, ins_all, tol, allow)


def set_item(path_keys, delta):
    def f(j):
        d = j["features"]["proj"]
        for k in path_keys[:-1]:
            d = d[k]
        d[path_keys[-1]] = d[path_keys[-1]] + delta
    return f


def check_rule1(ins_all, tmp):
    good = sp(5.2, 0.9, 0.99)
    cls_speeds = {n: good for n in STORED}
    d = tmp / "r1_ok"
    synth_k0(d, ins_all, cls_speeds)
    cmp_ = {n: rule1(d, n, ins_all) for n in KT.ORDER}
    ok(all(c["verdict"] == "pass" for c in cmp_.values()), "rule 1: every checkpoint passes with the stored values as 'proj' (" + ", ".join(f"{n}:{c['verdict']}" for n, c in cmp_.items()) + ")")
    ok(all(c["array"]["entries_beyond"] == 0 and c["array"]["max_steps"] == 0.0 for c in cmp_.values()), "rule 1: the feature array equals the stored float16 array in every entry")
    ok(all(c["fit_array"]["max_abs_diff"] == 0.0 for n, c in cmp_.items() if n[0] in "ABC") and all(c["fit_array"] is None for n, c in cmp_.items() if n.startswith("run")),
       "the difference to the stored emb_fit is written for LH-P (0 here) and absent for LeWM (the stored LeWM files have no emb_fit)")
    ok(all(c["gpu"]["same"] and c["stored_pass"] == c["reread_pass"] for c in cmp_.values()), "GPU kind equal, stored and re-read pass of G1 and S equal")
    items = [r["item"] for r in cmp_["A0"]["rows"] if r["kind"] == "rule"]
    ok(items == ["velocity fast mean", "velocity fast slope", "velocity ID mean", "velocity ID slope", "r_ridge held-out R2", "xy_mlp held-out R2 x", "xy_mlp held-out R2 y"],
       "rule 1 items: fast mean, fast slope, ID mean, ID slope, r_ridge held-out R2, xy_mlp held-out R2 x and y")
    info = {r["item"] for r in cmp_["A0"]["rows"] if r["kind"] == "info"}
    ok(len(info) == 4 and info >= {"velocity slow mean", "xy_ridge held-out R2 x", "xy_ridge held-out R2 y"} and any(i.startswith("r_cfridge") for i in info),
       "information items without a limit: slow mean, xy_ridge R2 x and y, r_cfridge")

    def case(label, expect, **kw):
        d2 = tmp / ("r1_" + "".join(ch if ch.isalnum() else "_" for ch in label)[:40])
        synth_k0(d2, ins_all, cls_speeds, only=["A0"], perturb=kw.get("perturb"), arrays_fn=kw.get("arrays_fn"))
        c = rule1(d2, "A0", ins_all, allow=kw.get("allow", False))
        ok(c["verdict"] == expect, f"rule 1: {label} -> {c['verdict']} (expected {expect}){'' if c['verdict'] == expect else ' ' + str(c['why'])}")
        return c

    case("r_ridge held-out R2 off by 0.02", "FAIL", perturb={"A0": set_item(["r_ridge_held_out_r2", 0], 0.02)})
    case("r_ridge held-out R2 off by 0.005", "pass", perturb={"A0": set_item(["r_ridge_held_out_r2", 0], 0.005)})
    c = case("xy_mlp held-out R2 x off by 0.02", "FAIL", perturb={"A0": set_item(["xy_mlp_held_out_r2", 0], 0.02)})
    ok("xy_mlp held-out R2 x" in c["why"], f"the reason names the item: {c['why']}")
    case("xy_mlp held-out R2 y off by 0.02", "FAIL", perturb={"A0": set_item(["xy_mlp_held_out_r2", 1], -0.02)})
    case("fast mean off by 0.02", "FAIL", perturb={"A0": set_item(["speeds", "fast", "real"], 0.02)})
    case("fast mean off by 0.005", "pass", perturb={"A0": set_item(["speeds", "fast", "real"], 0.005)})
    case("fast slope off by 0.02", "FAIL", perturb={"A0": set_item(["speeds", "fast", "real_slope"], -0.02)})
    case("ID mean off by 0.02", "FAIL", perturb={"A0": set_item(["speeds", "ID", "real"], 0.02)})
    case("ID slope off by 0.02", "FAIL", perturb={"A0": set_item(["speeds", "ID", "real_slope"], 0.02)})
    case("slow mean off by 0.5 (information)", "pass", perturb={"A0": set_item(["speeds", "slow", "real"], 0.5)})
    case("xy_ridge R2 off by 0.5 (information)", "pass", perturb={"A0": set_item(["xy_ridge_held_out_r2", 0], 0.5)})
    mask = lambda x: np.arange(x.size).reshape(x.shape) % 7 == 0  # noqa: E731
    case("some feature entries one float16 step up", "pass", arrays_fn={"A0": lambda a: a.__setitem__("proj_real", steps_up(a["proj_real"], 1, mask(a["proj_real"])))})
    c = case("some feature entries two float16 steps up", "FAIL", arrays_fn={"A0": lambda a: a.__setitem__("proj_real", steps_up(a["proj_real"], 2, mask(a["proj_real"])))})
    ok(c["array"]["entries_beyond"] > 0 and c["array"]["max_steps"] == 2.0, f"the array check counts the entries beyond one step: {c['array']['entries_beyond']} of {c['array']['entries']}, largest {c['array']['max_steps']} steps")
    c = case("fit array differs (information only)", "pass", arrays_fn={"A0": lambda a: a.__setitem__("proj_fit", a["proj_fit"] + 1e-3)})
    ok(abs(c["fit_array"]["max_abs_diff"] - 1e-3) < 1e-5, f"the fit array difference is written without a limit: {c['fit_array']['max_abs_diff']:.2e}")
    c = case("GPU kind differs", "not comparable", perturb={"A0": lambda j: j.__setitem__("gpu", "NVIDIA GeForce RTX 3090 Ti")})
    ok("GPU kind differs" in c["why"], f"the reason: {c['why']}")
    case("GPU kind differs, --allow-gpu-mismatch", "pass", perturb={"A0": lambda j: j.__setitem__("gpu", "NVIDIA GeForce RTX 3090 Ti")}, allow=True)
    case("another weights file", "FAIL", perturb={"A0": lambda j: j.__setitem__("weights_sha256", "ab" * 32)})
    case("test run (8 eval videos)", "not comparable", perturb={"A0": lambda j: j["protocol"].update(full=False)})


def stub_compare(verdicts=None, stored=None):
    """stand-in for k0_table.compare_one: the verdicts and the stored G1 / S passes are given, the re-read ones come from the json"""
    verdicts, stored = verdicts or {}, stored or {}

    def f(j, k0_dir, override, ins_all, value_tol=0.01, allow_gpu_mismatch=False):
        s = j["features"]["proj"]["speeds"]
        re_ = {"G1": KT.g1_pass(s), "S": KT.s_pass(s)}
        return {"name": j["name"], "verdict": verdicts.get(j["name"], "pass"), "stored_pass": stored.get(j["name"], re_), "reread_pass": re_}
    return f


def check_build():
    good, poor = sp(5.2, 0.9, 0.99), sp(3.0, 0.1, 0.5)
    qgood, qpoor = sp(5.0, 0.8, 0.9), sp(3.0, 0.1, 0.5)
    qs = {"A": qpoor, "B": qpoor, "C": qgood}  # made-up: q passes G1 and S only for arm C
    cls = {"A": good, "B": good, "C": poor}

    def js_for(names, lewm_cls=good):
        out = {}
        for n in names:
            out[n] = fake(n, lewm_cls if n.startswith("run") else cls[n[0]], good if n.startswith("run") else qs[n[0]])
        return out

    ALL = ["A0", "B0", "C0", "A1", "B1", "C1", "run1", "run2", "run3"]
    orig = KT.compare_one
    try:
        KT.compare_one = stub_compare()
        cmp_, ctrl, cv, pl, ar = KT.build(js_for(ALL), Path("."), {}, None)
        ok(ctrl == "pass" and pl["A0"]["G1"]["place"] == "pq" and pl["A0"]["S"]["place"] == "pq" and pl["C0"]["G1"]["place"] == "undecided" and pl["C0"]["S"]["place"] == "undecided",
           f"places (made-up numbers): CLS pass and q fail -> '{pl['A0']['G1']['text']}'; CLS fail and q pass -> '{pl['C0']['G1']['text']}'")
        ok(ar["A:G1"]["place"] == "pq" and ar["B:S"]["place"] == "pq" and ar["C:G1"]["place"] == "undecided", "arm places: both seeds equal -> the place: " + ", ".join(f"{k}={v['text']}" for k, v in ar.items()))
        # both pass -> none to find, both fail -> encoder (made-up)
        js = js_for(["A0", "B0", "A1", "B1"])
        js["A0"] = fake("A0", good, good)
        js["B0"] = fake("B0", poor, poor)
        js["A1"], js["B1"] = fake("A1", good, good), fake("B1", poor, poor)
        _, _, _, pl2, ar2 = KT.build(js, Path("."), {}, None)
        ok(pl2["A0"]["G1"]["place"] == "none" and pl2["B0"]["G1"]["place"] == "enc" and ar2["A:S"]["text"] == "찾을 실패 없음" and ar2["B:S"]["text"] == "encoder 쪽",
           "both pass -> 'no failure to find', both fail -> 'encoder side', and the arm text follows when the two seeds agree")
        ok(pl["A0"]["G1"]["stored_q"] is False and pl["A0"]["G1"]["same_q"] is True and pl["C0"]["S"]["stored_q"] is True and pl["C0"]["S"]["same_q"] is True,
           "each item has the stored q pass and whether it equals the re-read q pass")
        # rule 1 fail of A1
        KT.compare_one = stub_compare(verdicts={"A1": "FAIL"})
        _, ctrl, _, pl, ar = KT.build(js_for(ALL), Path("."), {}, None)
        ok(pl["A1"]["G1"]["place"] is None and pl["A1"]["G1"]["text"] == "정하지 않음 (규칙 1 FAIL: 값만)" and pl["A0"]["G1"]["place"] == "pq",
           f"rule 1 fail of A1: only A1 has no place ('{pl['A1']['G1']['text']}'), A0 keeps its place")
        ok(ar["A:G1"]["place"] is None and ar["A:G1"]["text"] == "seed 1 에 자리가 없음 (규칙 1 FAIL): 값만" and ar["B:G1"]["place"] == "pq",
           f"rule 5: arm A has no place, the text says why: '{ar['A:G1']['text']}'")
        # stored q and re-read q differ in G1 of A0
        KT.compare_one = stub_compare(stored={"A0": {"G1": True, "S": False}})
        _, _, _, pl, ar = KT.build(js_for(ALL), Path("."), {}, None)
        ok(pl["A0"]["G1"]["place"] == "undecided" and "저장된 q 와 다시 읽은 q" in pl["A0"]["G1"]["text"] and pl["A0"]["S"]["place"] == "pq",
           f"rule 4 supplement: stored q and re-read q differ in G1 -> '{pl['A0']['G1']['text']}', S unaffected")
        ok(pl["A0"]["G1"]["stored_q"] is True and pl["A0"]["G1"]["q"] is False and pl["A0"]["G1"]["same_q"] is False and pl["A0"]["S"]["same_q"] is True,
           "the table cells say that the stored q passes G1, the re-read q does not, and that the two differ (S: the same)")
        ok(ar["A:G1"]["place"] is None and ar["A:G1"]["text"] == "두 seed 가 다름: 값만" and ar["A:S"]["place"] == "pq",
           "rule 5: seed 0 not decided and seed 1 'projector and q' differ -> '" + ar["A:G1"]["text"] + "'; S still agrees")
        # LeWM without rule 1
        KT.compare_one = stub_compare(verdicts={"run2": "FAIL"})
        _, ctrl, _, pl, ar = KT.build(js_for(ALL), Path("."), {}, None)
        ok(ctrl == "unverified" and all(p[i]["place"] == "undecided" for p in pl.values() for i in ("G1", "S")), "a LeWM run without rule 1 -> rule 2 cannot be verified, every place 'not decided'")
        # LeWM CLS fails S
        KT.compare_one = stub_compare()
        _, ctrl, _, pl, ar = KT.build(js_for(ALL, lewm_cls=sp(5.2, 0.9, 0.5)), Path("."), {}, None)
        ok(ctrl == "fail" and all(p[i]["place"] == "undecided" for p in pl.values() for i in ("G1", "S")), "LeWM CLS below S -> CLS readout not trusted, every place 'not decided'")
        # seed 0 only, no LeWM
        _, ctrl, _, pl, ar = KT.build(js_for(["A0", "B0", "C0"]), Path("."), {}, None)
        ok(ctrl == "none" and pl["A0"]["G1"]["place"] == "pq" and ar["A:G1"]["place"] is None and ar["A:G1"]["text"] == "seed 1 을 읽지 않음: 값만",
           f"seed 0 only and no LeWM: places written, arm '{ar['A:G1']['text']}'")
        # two LeWM runs
        _, ctrl, _, pl, ar = KT.build(js_for(ALL[:6] + ["run1", "run2"]), Path("."), {}, None)
        ok(ctrl == "partial" and pl["A0"]["G1"]["place"] is None, "two LeWM runs: control not complete, no places")
        # test run
        js = js_for(["A0", "A1"])
        js["A0"]["protocol"]["full"] = False
        _, _, _, pl, _ = KT.build(js, Path("."), {}, None)
        ok(pl["A0"]["G1"]["place"] is None and pl["A0"]["G1"]["text"] == "-" and pl["A1"]["G1"]["place"] == "pq", "a test run has no place")
    finally:
        KT.compare_one = orig


def check_table_script(ins_all, tmp):
    good = sp(5.2, 0.9, 0.99)
    d = tmp / "table_ok"
    synth_k0(d, ins_all, {n: good for n in STORED})
    r = subprocess.run([sys.executable, "-I", str(C.HERE / "k0_table.py"), "--k0", str(d), "--out", str(tmp / "table_out")], capture_output=True, text=True)
    ok(r.returncode == 0 and (tmp / "table_out" / "k0_report.md").exists() and (tmp / "table_out" / "k0_report.json").exists(),
       f"k0_table.py runs on the synthetic folder (exit {r.returncode}) " + (r.stderr[-300:] if r.returncode else ""))
    R = json.loads((tmp / "table_out" / "k0_report.json").read_text())
    md = (tmp / "table_out" / "k0_report.md").read_text()
    ok(set(R) >= {"thresholds", "rule1_limits", "sha256", "rule1", "rule2", "places", "arms"} and R["rule2"]["status"] == "pass" and all(c["verdict"] == "pass" for c in R["rule1"].values()),
       "k0_report.json has the thresholds, limits, hashes, rules 1-5; rule 1 and rule 2 pass on the synthetic folder")
    ok("## 가설 H-K0a, H-K0b" in md and "G1: 통과가 같음" in md and set(R["hypotheses"]["hypotheses"]) == {"H-K0a", "H-K0b"} and R["hypotheses"]["rule2"] == "pass"
       and "xy_mlp_held_out_r2" in R["k0"]["A0"]["features"]["cls"], "the md has the hypothesis section and the stored-q columns; the json has the hypotheses and the full features")
    ok(all(s in md for s in ("## 규칙 1", "## 규칙 2", "## 규칙 3-4", "## 규칙 5", "projector 와 q 쪽")) and R["places"]["A0"]["G1"]["place"] == "pq"
       and R["places"]["A0"]["S"]["place"] == "pq", "the md has the sections; made-up CLS passes, the stored q of A0 fails G1 and S -> 'projector and q side'")


# ---------------------------------------------------------------- H

def spd(g1, s_):
    """speeds that give the wanted passes of G1 and S"""
    return sp(5.0 if g1 else 3.0, 0.8 if g1 else 0.1, 0.9 if s_ else 0.5)


def hj(name, x, cls, q, full=True):
    """K0 json stand-in of A0 / A1: x R2 of the CLS, (G1, S) passes of the CLS and of the re-read q"""
    return {"name": name, "kind": "lehami", "protocol": {"full": full},
            "features": {"cls": {"speeds": spd(*cls), "xy_mlp_held_out_r2": [x, 0.9]}, "proj": {"speeds": spd(*q), "xy_mlp_held_out_r2": [0.5, 0.5]}}}


def hc(j, verdict="pass", stored=None):
    re_ = {"G1": KT.g1_pass(j["features"]["proj"]["speeds"]), "S": KT.s_pass(j["features"]["proj"]["speeds"])}
    return {"verdict": verdict, "stored_pass": re_ if stored is None else stored, "reread_pass": re_}


def hyp(a0, a1, ctrl="pass", **kw):
    """KT.hypotheses on A0 and A1 given as (x, cls, q) tuples (None: not read); kw: v0, v1 (rule 1 verdicts), st0, st1 (stored passes), full1"""
    js, cmp_ = {}, {}
    for s_, t in ((0, a0), (1, a1)):
        if t is None:
            continue
        j = hj(f"A{s_}", t[0], t[1], t[2], full=kw.get(f"full{s_}", True))
        js[f"A{s_}"], cmp_[f"A{s_}"] = j, hc(j, kw.get(f"v{s_}", "pass"), kw.get(f"st{s_}"))
    return KT.hypotheses(js, cmp_, ctrl)


def verdicts(h):
    return h["hypotheses"]["H-K0a"]["verdict"], h["hypotheses"]["H-K0b"]["verdict"]


def check_hypotheses():
    F, T_ = (False, False), (True, True)
    # H-K0a predicted in both seeds: the CLS misses G1 and x R2 is below 0.9; the CLS passes S, so H-K0b is neither predicted nor refuted
    h = hyp((0.5, (False, True), (False, False)), (0.6, (False, True), (False, False)))
    ok(verdicts(h) == ("맞음", "가르지 못함") and h["hypotheses"]["H-K0a"]["prediction"] == {"A0": "채움", "A1": "채움"}, f"H-K0a predicted in both seeds -> {verdicts(h)}")
    # both seeds: CLS passes G1 and S, q misses both, x R2 0.95 or more: H-K0b predicted and H-K0a refuted
    h = hyp((0.97, T_, F), (0.96, T_, F))
    ok(verdicts(h) == ("반박", "맞음"), f"CLS good, q poor, x R2 high -> H-K0a refuted, H-K0b predicted {verdicts(h)}")
    # CLS misses G1 and S in both seeds, x R2 high: H-K0b refuted; H-K0a neither (x R2 not below 0.9, CLS does not pass G1)
    h = hyp((0.99, F, F), (0.99, F, F))
    ok(verdicts(h) == ("가르지 못함", "반박"), f"the CLS misses G1 and S in both seeds -> H-K0b refuted {verdicts(h)}")
    # only one item missed in the CLS: neither prediction nor refutation of H-K0b
    h = hyp((0.99, (False, True), F), (0.99, (False, True), F))
    ok(h["hypotheses"]["H-K0b"]["prediction"] == {"A0": "채우지 못함", "A1": "채우지 못함"} and h["hypotheses"]["H-K0b"]["refutation"] == {"A0": "채우지 못함", "A1": "채우지 못함"}
       and verdicts(h)[1] == "가르지 못함", "the CLS misses G1 only -> H-K0b: neither prediction nor refutation (note: 하나만 넘지 못하면 가르지 못함)")
    # one seed meets the prediction, the other does not
    h = hyp((0.5, (False, True), F), (0.97, T_, F))
    ok(verdicts(h) == ("가르지 못함", "가르지 못함") and h["hypotheses"]["H-K0a"]["prediction"] == {"A0": "채움", "A1": "채우지 못함"}, f"one seed predicts, the other does not -> {verdicts(h)}")
    # seed 1 not read, and a test run
    h = hyp((0.5, (False, True), F), None)
    ok(verdicts(h) == ("가르지 못함", "가르지 못함") and h["hypotheses"]["H-K0a"]["prediction"]["A1"] == "읽지 않음", "seed 1 not read -> '읽지 않음', 가르지 못함")
    h = hyp((0.5, (False, True), F), (0.6, (False, True), F), full1=False)
    ok(verdicts(h)[0] == "가르지 못함" and h["hypotheses"]["H-K0a"]["prediction"]["A1"] == "판정할 수 없음", "a test run is not judgeable -> counts as not met")
    # rule 1 of A1 not passed: its conditions cannot be judged and count as not met
    h = hyp((0.5, (False, True), F), (0.6, (False, True), F), v1="FAIL")
    ok(verdicts(h)[0] == "가르지 못함" and h["hypotheses"]["H-K0a"]["prediction"] == {"A0": "채움", "A1": "판정할 수 없음"}, f"rule 1 of A1 not passed -> its conditions '판정할 수 없음' -> {verdicts(h)}")
    h = hyp((0.5, (False, True), F), (0.6, (False, True), F), v1="not comparable")
    ok(h["hypotheses"]["H-K0a"]["prediction"]["A1"] == "판정할 수 없음", "'not comparable' (for example another GPU kind) is not a pass either")
    # values-only items (stored q and re-read q differ in passing): the G1 item of A0 -> H-K0a conditions (they use G1) and H-K0b conditions (they use G1) cannot be judged
    h = hyp((0.5, (False, True), (False, False)), (0.6, (False, True), (False, False)), st0={"G1": True, "S": False})
    ok(h["hypotheses"]["H-K0a"]["prediction"]["A0"] == "판정할 수 없음" and h["hypotheses"]["H-K0a"]["refutation"]["A0"] == "판정할 수 없음"
       and h["hypotheses"]["H-K0b"]["refutation"]["A0"] == "판정할 수 없음" and verdicts(h) == ("가르지 못함", "가르지 못함"),
       "the G1 item of A0 is values only -> every condition that uses G1 is not judgeable -> 가르지 못함")
    # the S item of A0 is values only: H-K0a does not use S and stays judgeable, H-K0b does
    h = hyp((0.5, (False, True), (False, False)), (0.6, (False, True), (False, False)), st0={"G1": False, "S": True})
    ok(h["hypotheses"]["H-K0a"]["prediction"] == {"A0": "채움", "A1": "채움"} and verdicts(h)[0] == "맞음"
       and h["hypotheses"]["H-K0b"]["prediction"]["A0"] == "판정할 수 없음" and h["hypotheses"]["H-K0b"]["refutation"]["A0"] == "판정할 수 없음",
       "the S item of A0 is values only -> H-K0a (no S in its conditions) is still read, the conditions of H-K0b are not judgeable")
    # rule 2 states: the answer is 가르지 못함 whatever the seeds say, and the rule 2 result is next to it
    for st, want in (("fail", "CLS 가 G1 또는 S 를 넘지 못함"), ("unverified", "확인할 수 없음"), ("partial", "끝나지 않음")):
        h = hyp((0.5, (False, True), F), (0.6, (False, True), F), ctrl=st)
        ok(verdicts(h) == ("가르지 못함", "가르지 못함") and want in h["hypotheses"]["H-K0a"]["why"] and h["hypotheses"]["H-K0a"]["prediction"] == {"A0": "채움", "A1": "채움"},
           f"rule 2 {st} -> 가르지 못함 ('{h['hypotheses']['H-K0a']['why']}'), the seed conditions are still listed")
    h = hyp((0.5, (False, True), F), (0.6, (False, True), F), ctrl="none")
    ok(verdicts(h)[0] == "맞음" and "대조 없음" in h["rule2_text"], "no LeWM control read: rule 2 is not applied, the hypothesis is read and the md says so")
    # thresholds: x R2 below 0.9 (0.9 itself is not below), 0.95 or more
    for x, pred_a, ref_a in ((0.8999, "채움", "채우지 못함"), (0.9, "채우지 못함", "채우지 못함"), (0.9499, "채우지 못함", "채우지 못함"), (0.95, "채우지 못함", "채움")):
        h = hyp((x, (False, True), F), (x, (False, True), F))
        a_pred = h["hypotheses"]["H-K0a"]["prediction"]["A0"]
        h2 = hyp((x, (True, True), F), (x, (True, True), F))
        a_ref = h2["hypotheses"]["H-K0a"]["refutation"]["A0"]
        ok(a_pred == pred_a and a_ref == ref_a, f"x R2 {x}: H-K0a prediction (CLS misses G1) {a_pred}, refutation (CLS passes G1) {a_ref}")
    h = hyp((float("nan"), (False, True), F), (float("nan"), (True, True), F))
    ok(h["hypotheses"]["H-K0a"]["prediction"]["A0"] == "채우지 못함" and h["hypotheses"]["H-K0a"]["refutation"]["A1"] == "채우지 못함", "a NaN x R2 meets no condition")
    # reading choice: H-K0b prediction needs q to miss G1 and S each
    h = hyp((0.97, T_, (False, True)), (0.97, T_, (False, True)))
    ok(h["hypotheses"]["H-K0b"]["prediction"] == {"A0": "채우지 못함", "A1": "채우지 못함"} and verdicts(h)[1] == "가르지 못함",
       "H-K0b prediction: q must miss G1 and S each (q passing S -> not met)")
    # the md section
    md = "\n".join(KT.hypothesis_md(hyp((0.5, (False, True), F), (0.6, (False, True), F))))
    ok("H-K0a" in md and "채움 / 채움" in md and "맞음" in md and "규칙 2 의 결과: 통과" in md, "the md lists the seeds, the statuses of both seeds, the reading and the rule 2 result")


# ---------------------------------------------------------------- E

def check_overlap():
    trz = np.load(Path(EP.DATA / "parabola_train.npz"))
    fit = np.sort(np.random.RandomState(0).choice(len(trz["params"]), 3000, replace=False))
    o = K.video_overlap(EP.DATA / "parabola_train.h5", EP.DATA / "parabola_eval.h5", fit)
    ok(o["fit_videos_distinct"] == 3000 and o["eval_videos_with_the_positions_of_a_fit_video"] == 0 and o["eval_videos_with_the_params_of_a_fit_video"] == 0 and not o["same_file"],
       f"fit videos (3,000, parabola_train.h5) and eval videos (1,056, parabola_eval.h5) do not repeat each other: {o}")


# ---------------------------------------------------------------- G

def check_runner():
    env = {**os.environ, "LH_K0_DRYRUN": "1"}
    env.pop("CUDA_VISIBLE_DEVICES", None)

    def dry(**kw):
        r = subprocess.run(["bash", str(C.HERE / "k0_all.sh")], capture_output=True, text=True, env={**env, **kw})
        return r.returncode, r.stdout.strip()

    def names(line):
        return [line.split("--ckpt ")[i].split(" ")[0] for i in range(1, line.count("--ckpt ") + 1)]

    rc, a = dry(LH_K0_KIND="3090", LH_DEVICE="cpu")
    rc2, b = dry(LH_K0_KIND="3090ti", LH_DEVICE="cpu")
    ok(rc == 0 and names(a) == ["A0", "C0", "run3"] and rc2 == 0 and names(b) == ["B0", "A1", "B1", "C1", "run1", "run2"], f"k0_all.sh: RTX 3090 -> {names(a)}, RTX 3090 Ti -> {names(b)}")
    smi = subprocess.run(["nvidia-smi", "--query-gpu=index,name", "--format=csv,noheader"], capture_output=True, text=True)
    if smi.returncode == 0 and smi.stdout.strip():
        gpus = [x.split(", ") for x in smi.stdout.strip().splitlines()]
        for kind, nm in (("3090", "NVIDIA GeForce RTX 3090"), ("3090ti", "NVIDIA GeForce RTX 3090 Ti")):
            want = [i for i, g in gpus if g == nm]
            rc, line = dry(LH_K0_KIND=kind)
            got = line.split(" ")[0] if rc == 0 else line
            ok(rc == 0 and want and got == f"CUDA_VISIBLE_DEVICES={want[0]}", f"k0_all.sh picks the GPU index by name for {nm}: {got} (nvidia-smi: {want})")
    rc, line = dry(LH_K0_NAMES="A0 X9")
    ok(rc == 2, "k0_all.sh: an unknown checkpoint name stops the script")
    rc, line = dry(LH_K0_NAMES="B0 A1", CUDA_VISIBLE_DEVICES="1")
    ok(rc == 0 and names(line) == ["B0", "A1"] and line.startswith("CUDA_VISIBLE_DEVICES=1 "), "k0_all.sh: LH_K0_NAMES and a given CUDA_VISIBLE_DEVICES are kept")


# ---------------------------------------------------------------- F

def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "8"})


def check_e2e(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    arm = C.TRAIN_RUNS / "armA_s0"
    r = run([py, "-I", str(C.HERE / "k0_readout.py"), "--out", str(out / "k0"), "--ckpt", "A0", str(arm), str(arm / "weights_step61170.pt"),
             "--fit-videos", "64", "--max-eval", "8", "--device", "cpu", "--threads", "8", "--force"])
    ok(r.returncode == 0, f"k0_readout.py A0 (64 fit, 8 eval videos, CPU) ran to the end (exit {r.returncode}) " + (r.stderr[-400:] if r.returncode else ""))
    ok("WARNING: the note reads every checkpoint on the GPU kind" in r.stdout, "the log warns that the device (cpu) is not the GPU kind of the stored evaluation")
    r = run([py, "-I", str(C.HERE / "eval_lehami.py"), str(arm), str(arm / "weights_step61170.pt"), str(out / "eval"), "--tag", "cmp", "--fit-videos", "64", "--max-eval", "8",
             "--device", "cpu", "--threads", "8"])
    ok(r.returncode == 0, f"eval_lehami.py on the same input ran (exit {r.returncode})")
    k = np.load(out / "k0" / "k0_A0.npz")
    e = np.load(out / "eval" / "eval_cmp.npz")
    c = np.load(out / "eval" / "eval_cmp_cf.npz")
    pairs = [("proj_real", e["q_real"]), ("proj_fit", e["emb_fit"]), ("proj_xy_ridge_real", e["xy_ridge_real"]), ("proj_xy_mlp_real", e["xy_mlp_real"]), ("proj_r_ridge_real", e["r_ridge_real"]),
             ("proj_xy_cf_real", c["xy_cf_real"]), ("proj_r_cf_real", c["r_cf_real"]), ("proj_r_cfridge_real", c["r_cfridge_real"]), ("fold", c["fold"]), ("fit_videos", e["fit_videos"])]
    ok(all(np.array_equal(k[a], b, equal_nan=True) for a, b in pairs), "A0: proj arrays, proj_fit (= emb_fit), probe outputs and cross-fit readouts equal those of eval_lehami.py bit for bit: " + ", ".join(a for a, _ in pairs))
    ok(k["proj_fit"].shape == (64, 32, 96) and k["proj_fit"].dtype == np.float32, f"A0: proj_fit {k['proj_fit'].shape} float32")
    kj = json.loads((out / "k0" / "k0_A0.json").read_text())
    ej = json.loads((out / "eval" / "eval_cmp.json").read_text())
    cj = json.loads((out / "eval" / "eval_cmp_cf.json").read_text())
    f = kj["features"]["proj"]
    ok(all(f[f"{n}_held_out_r2"] == ej["check"][n]["held_out_r2"] for n in ("xy_ridge", "xy_mlp", "r_ridge")) and f["eval_real_r2_id_fit_probes"] == ej["check"]["eval_real"]
       and json.dumps(f["check_cf"], sort_keys=True) == json.dumps(cj["check_real_frames"], sort_keys=True), "A0: held-out R2, eval-real R2 and the cross-fit check equal eval_lehami's json")
    ok(kj["dims"] == {"cls": 192, "proj": 96} and kj["cls_is_projector_input"]["projector_recompute_max_abs_diff"] == 0.0 and kj["cls_is_projector_input"]["encoder_hidden_size"] == 192,
       f"A0: json dims {kj['dims']}, projector recompute difference {kj['cls_is_projector_input']['projector_recompute_max_abs_diff']}, encoder hidden size 192")
    ok(kj["weights_sha256"][:16] == ej["weights_sha256"] and kj["gpu"] == "cpu" and kj["host"] and kj["protocol"]["full"] is False and set(kj["code_sha256"]) >= {"k0_readout.py", "report_lehami.py"},
       "A0: json has the weights sha256 (equal to eval_lehami's), gpu, host, code sha256, and marks the small run as not full")
    ok(kj["stored_evaluation"]["gpu"] == "NVIDIA GeForce RTX 3090" and kj["stored_evaluation"]["same_gpu_kind"] is False and kj["weights_step"] == 61170,
       f"A0: json names the GPU of the stored evaluation ({kj['stored_evaluation']['gpu']}) and that this run is another kind")
    ok(k["cls_real"].shape == (8, 32, 192) and k["proj_real"].shape == (8, 32, 96) and np.isfinite(k["cls_real"]).all(), "A0: cls_real (8, 32, 192) and proj_real (8, 32, 96) float32, finite")
    ok(not np.array_equal(k["cls_xy_mlp_real"], k["proj_xy_mlp_real"]), "A0: the CLS probes differ from the q probes")
    # LeWM: K0 'proj' against the standard path (eval_phyworld.run_eval with its own Encoder and predictions) in this process
    run1 = C.ROOT / "train_runs" / "lewm_phyworld" / "home" / "checkpoints" / "lewm_phyworld_parabola"
    r = run([py, "-I", str(C.HERE / "k0_readout.py"), "--out", str(out / "k0"), "--ckpt", "run1", str(run1), str(run1 / "weights_epoch_10.pt"),
             "--fit-videos", "64", "--max-eval", "8", "--device", "cpu", "--threads", "8", "--force"])
    ok(r.returncode == 0, f"k0_readout.py run1 (LeWM, small, CPU) ran to the end (exit {r.returncode}) " + (r.stderr[-400:] if r.returncode else ""))
    dev = torch.device("cpu")
    model = EP.load_model(run1, run1 / "weights_epoch_10.pt", dev)
    enc = EP.Encoder(model, dev)
    import readout_cf as RC
    res, check = EP.run_eval(model, lambda h5, v: EP.encode_videos(h5, v, enc), dev, lambda m: None, 64, 8, EP.DATA / "parabola_train.h5", EP.DATA / "parabola_eval.h5", keep_fit=True)
    cf, fold, check_cf = RC.cross_fit(res, res["emb_fit"], dev, lambda m: None)
    kl = np.load(out / "k0" / "k0_run1.npz")
    pairs = [("proj_real", res["emb_real"].astype(np.float32)), ("proj_fit", res["emb_fit"]), ("proj_xy_ridge_real", res["xy_ridge_real"]), ("proj_xy_mlp_real", res["xy_mlp_real"]),
             ("proj_r_ridge_real", res["r_ridge_real"]), ("proj_xy_cf_real", cf["xy_cf_real"]), ("proj_r_cf_real", cf["r_cf_real"]), ("proj_r_cfridge_real", cf["r_cfridge_real"])]
    # proj_real is float32 here, the standard path keeps float16 in the file: compare after the same rounding
    same = [np.array_equal(kl[a].astype(np.float16).astype(np.float32) if a == "proj_real" else kl[a], b, equal_nan=True) for a, b in pairs]
    ok(all(same), "run1 (LeWM): K0 'proj' arrays and proj_fit equal the standard eval_phyworld.run_eval + readout_cf.cross_fit path (real predictions included) bit for bit")
    kjl = json.loads((out / "k0" / "k0_run1.json").read_text())
    ok(kjl["kind"] == "lewm" and kjl["dims"] == {"cls": 192, "proj": 192} and kjl["cls_is_projector_input"]["projector_recompute_max_abs_diff"] == 0.0
       and kjl["stored_evaluation"]["gpu"] == "NVIDIA GeForce RTX 3090 Ti", f"run1 (LeWM): kind lewm, dims {kjl['dims']}, stored evaluation GPU {kjl['stored_evaluation']['gpu']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e2e", default="", help="output folder for the small end-to-end runs (F); without it F is skipped")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    torch.set_num_threads(8)
    print("== A: the two features of one pass")
    check_encoder("arm A", C.build_model("A", seed=0))
    check_encoder("arm C", C.build_model("C", seed=0))
    check_encoder("LeWM config", lewm_model())
    D = MR.analyse(DINOWM)
    ins_all = D["ok"]["real"]
    print("== B: real columns")
    check_real_columns(ins_all)
    print("== C: rules")
    check_rules()
    print("== D: table")
    orig = KT.stored_speeds
    memo = {}
    KT.stored_speeds = lambda path, ins: memo.setdefault(str(path), orig(path, ins))  # the stored files are read once in this test
    try:
        with tempfile.TemporaryDirectory(dir=str(C.RUNS / "k0")) as t:
            check_rule1(ins_all, Path(t))
            check_build()
            check_table_script(ins_all, Path(t))
    finally:
        KT.stored_speeds = orig
    print("== H: hypotheses")
    check_hypotheses()
    print("== E: overlap")
    check_overlap()
    print("== G: k0_all.sh")
    check_runner()
    if a.e2e:
        print("== F: end to end")
        check_e2e(a.e2e)
    print(f"{N_OK} ok, {N_BAD} failed")
    sys.exit(1 if N_BAD else 0)


if __name__ == "__main__":
    main()
