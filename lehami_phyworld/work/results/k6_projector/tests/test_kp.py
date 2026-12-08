"""Tests of the K6 projector code (design results/lab/design/20261203_k6_projector/design.md 4425a6af; Coder 2026-12-03). CPU, le-wm env. Made-up features, or
the real stored features read through untrained / few-step models; nothing computed here is a result and no value is printed.
  1. initial weights: K6's order per seed (0, 1): the action encoder bit-equal in the five arms and to K6 (k6_common.build_model "B"); REF = K6 mean-B in
     full; REF, NS, RP projector = the stored K6 mean-B config's projector_init_sha256 of the seed; LP's predictor = REF's; NP has no projector, q 384,
     action encoder 192; LP's projector Linear(384, 96)
  2. recipe (--config-only on the real features, all five arms, seed 0): the config differs from the stored K6 mean-B s0 config only in the allowed keys
     (host, device, torch, code, the kp keys; NP: latent q and parameters), sigreg_weight_used 0.25 / 0, optimizer_check (RP: no projector parameter in AdamW)
  3. training a few steps on made-up features (all five arms, seed 0): the batch order is the same in the five arms (and differs for seed 1); RP's
     projector state dict bit-equal before and after, in eval mode in model.train(), kp_done V-frozen True; REF, NS, LP projectors move; NS loss = pos + mom
     (no SIGReg), REF loss = pos + mom + 0.25 SIGReg; NP q in the loss bit-equal to the standardized features (V-np); a folder is not overwritten
  4. evaluation (kp_eval) of a two-step NP and RP model on the real stored features (20 fit, 8 eval videos): eval_k6's keys; NP q_real bit-equal to the
     standardized token mean (V-np); RP q_real = the frozen projector; no overwrite
  5. Part 0: truth / momentum frames and masks; measures on made-up linear data (s_p 1, c_p 1, R2 1); H-lin per seed and the mark (all branches);
     end to end on two-step made-up K6 runs (A and B, seeds 0 and 1) with the real features (20 fit, all eval videos); no overwrite
  6. report rules: tau, the state (같다, 나빠진다, 가르지 못함, missing seed), H-proj, H-learn (incl. the SIGReg sentence), H-sig, H-lin-proj, V-ref;
     end to end on copies of one evaluation (a DIVERGED run, V-repro read only on the same GPU kind); no overwrite
  CUDA_VISIBLE_DEVICES= python3 results/lab/shared/coder/run_test_clean.py -- le-wm/.venv/bin/python -I results/k6_projector/tests/test_kp.py
"""
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import kp_models as KM  # noqa: E402

K, C = KM.K, KM.C
torch.set_num_threads(4)
FAILS, N = [], [0]
TD = Path(tempfile.mkdtemp(prefix="kp_test_", dir=os.environ.get("KP_TEST_DIR") or None))


def check(name, cond, detail=""):
    N[0] += 1
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail else ""), flush=True)
    if not cond:
        FAILS.append(name)


def made_up_features(td, n_train=60, n_eval=10):
    os.makedirs(td, exist_ok=True)
    g = np.random.default_rng(1)
    paths = {}
    for s, n in (("train", n_train), ("eval", n_eval)):
        p = os.path.join(td, f"dinov2_{s}.npz")
        np.savez(p, cls=g.normal(size=(n, 32, 384)).astype(np.float16), patchmean=g.normal(size=(n, 32, 384)).astype(np.float16))
        paths[s] = p
    return paths


def t1_init():
    ok = True
    for s in (0, 1):
        ref = K.build_model("B", seed=s).state_dict()
        kc = json.load(open(C.TRAIN_RUNS / f"k6_mean_armB_s{s}" / "config.json"))["projector_init_sha256"]
        ms = {a: KM.build(a, seed=s) for a in KM.ARMS}
        sd = {a: m.state_dict() for a, m in ms.items()}
        for a in KM.ARMS:
            ok &= all(torch.equal(sd[a][k], ref[k]) for k in ref if k.startswith("action_encoder."))
            ok &= ms[a].projector_built_sha256 == kc
        ok &= set(sd["REF"]) == set(ref) and all(torch.equal(sd["REF"][k], ref[k]) for k in ref)
        for a in ("REF", "NS", "RP"):
            ok &= K.state_sha256(ms[a].projector.state_dict()) == kc
        ok &= all(torch.equal(v, sd["REF"][k]) for k, v in sd["LP"].items() if k.startswith("predictor."))
        ok &= isinstance(ms["LP"].projector, torch.nn.Linear) and tuple(ms["LP"].projector.weight.shape) == (96, 384)
        ok &= isinstance(ms["NP"].projector, torch.nn.Identity) and not any(k.startswith("projector.") for k in sd["NP"])
        ok &= ms["NP"].predictor.latent_dim == 384 and ms["NP"].action_encoder.embed[-1].out_features == 192
        ok &= (kc[:8] == ("2bb458e1" if s == 0 else "5ef3adef"))
    check("1. init order: action encoder equal in five arms and K6; REF = K6 mean-B; REF/NS/RP projector = K6 sha (2bb458e1, 5ef3adef); LP predictor = REF; NP 384", ok)


def t2_recipe():
    import kp_train as KT
    ok = True
    allowed = {"host", "device", "torch", "code_sha256", "kp_arm", "sigreg_weight_used", "latent_q", "projector_built_sha256", "parameters_total", "rp_bn",
               "act_emb_dim", "frozen_projector_parameters", "optimizer_check", "code_sha256_kp", "recipe_vs_k5", "recipe_vs_k6_meanB", "features"}
    det = []
    for a in KM.ARMS:
        out = TD / f"cfg_{a}"
        KT.main(["--kp-arm", a, "--seed", "0", "--out", str(out), "--device", "cpu", "--config-only"])
        cfg = json.load(open(out / "config.json"))
        diff = set(cfg["recipe_vs_k6_meanB"]["differences"])
        extra = diff - allowed - ({"parameters"} if a in ("NP", "RP", "LP") else set()) - ({"projector_init_sha256"} if a in ("NP", "LP") else set())
        if extra:
            det.append(f"{a}: {sorted(extra)}")
        k6 = json.load(open(C.TRAIN_RUNS / "k6_mean_armB_s0" / "config.json"))
        ok &= not extra and cfg["features"]["train_sha256"] == k6["features"]["train_sha256"] and cfg["features"]["stats_sha256"] == k6["features"]["stats_sha256"]
        ok &= cfg["sigreg_weight_used"] == (0.0 if a == "NS" else 0.25) and cfg["kp_arm"] == a and cfg["projector_built_sha256"] == k6["projector_init_sha256"]
        ok &= a in ("NP", "LP") or cfg["projector_init_sha256"] == k6["projector_init_sha256"]
        oc = cfg["optimizer_check"]
        ok &= oc["projector_in_optimizer"] == (0 if a in ("RP", "NP") else oc["projector_parameters"]) and (a != "RP" or oc["projector_parameters"] > 0)
        ok &= all(cfg[k] == k6[k] for k in ("steps", "batch", "lr", "wd", "clip_norm", "sched", "precision", "clip", "ckpt_steps", "input", "arm", "seed"))
    check("2. recipe: config = K6 mean-B s0 but allowed keys; same features and stats; SIGReg 0.25/0; RP projector not in AdamW", ok, "; ".join(det))


def t3_train():
    import kp_train as KT
    import train_k6 as T6
    fp = made_up_features(str(TD))
    seen = {}
    real = T6.batch_of

    def spy(Z, idx, dev):
        seen.setdefault(cur[0], []).append(list(idx))
        return real(Z, idx, dev)
    T6.batch_of = spy
    cur = [None]
    base = ["--steps", "4", "--ckpt-steps", "2", "--device", "cpu", "--log-every", "2", "--val-every", "0", "--batch", "4", "--feat-train", fp["train"],
            "--feat-eval", fp["eval"], "--no-clip-check", "--save-every", "0"]
    outs = {}
    try:
        for a in KM.ARMS:
            for s in (0, 1) if a == "REF" else (0,):
                cur[0] = (a, s)
                outs[(a, s)] = TD / f"run_{a}_s{s}"
                KT.main(["--kp-arm", a, "--seed", str(s), "--out", str(outs[(a, s)])] + base)
    finally:
        T6.batch_of = real
    ok = all(seen[(a, 0)][:4] == seen[("REF", 0)][:4] and len(seen[(a, 0)]) >= 4 for a in KM.ARMS) and seen[("REF", 1)][:4] != seen[("REF", 0)][:4]
    check("3a. batch order: the same in the five arms of a seed, other for seed 1", ok)
    init = KM.build("RP", seed=0).state_dict()
    w = torch.load(outs[("RP", 0)] / "weights_step4.pt", map_location="cpu", weights_only=True)
    done = json.load(open(outs[("RP", 0)] / "kp_done.json"))
    rp_eq = all(torch.equal(w[k], v) for k, v in init.items() if k.startswith("projector."))
    pred_moved = any(not torch.equal(w[k], v) for k, v in init.items() if k.startswith("predictor.") and v.is_floating_point())
    m = KM.build("RP", seed=0).train()
    check("3b. V-frozen: RP projector state bit-equal after training (BN buffers too), kp_done V-frozen, eval mode in train(), predictor moved",
          rp_eq and done["V-frozen"] and not m.projector.training and m.predictor.training and pred_moved)
    moved = True
    for a in ("REF", "NS", "LP"):
        i0 = KM.build(a, seed=0).state_dict()
        wa = torch.load(outs[(a, 0)] / "weights_step4.pt", map_location="cpu", weights_only=True)
        moved &= any(not torch.equal(wa[k], v) for k, v in i0.items() if k.startswith("projector.") and v.is_floating_point())
    check("3c. REF, NS, LP projectors are trained", moved)
    raw = np.load(fp["train"])["patchmean"]
    mu, sd = K.stats(raw)
    Z = torch.from_numpy(K.standardized(raw, mu, sd))
    x, act = T6.batch_of(Z, list(range(4)), torch.device("cpu"))
    sig = C.build_sigreg()
    ok = True
    for a in ("REF", "NS", "NP"):
        mdl = KM.build(a, seed=0)
        torch.manual_seed(5)
        o = C.lehami_loss(mdl, sig, x, act, encode=T6.ident, sigreg_weight=KM.SIGREG[a], diag=True)
        want = o["pos_loss"] + o["mom_loss"] + KM.SIGREG[a] * o["sigreg_loss"]
        ok &= torch.allclose(o["loss"], want) and (a != "NS" or torch.equal(o["loss"], o["pos_loss"] + o["mom_loss"]))
        if a == "NP":
            ok &= torch.equal(o["z"], x) and o["z"].shape[-1] == 384
    check("3d. loss: NS without SIGReg, REF and NP with 0.25; V-np in the loss (z = standardized features, 384)", ok)
    try:
        KT.main(["--kp-arm", "REF", "--seed", "0", "--out", str(outs[("REF", 0)])] + base)
        again = False
    except SystemExit as e:
        again = "config.json already" in str(e)
    check("3e. a run folder is not overwritten", again)
    return fp


def t4_eval():
    import kp_eval as KE
    import kp_train as KT
    fp = made_up_features(str(TD / "ev_feat"))
    ok = True
    for a in ("NP", "RP"):
        out = TD / f"evrun_{a}"
        KT.main(["--kp-arm", a, "--seed", "1", "--out", str(out), "--steps", "2", "--ckpt-steps", "2", "--device", "cpu", "--val-every", "0", "--batch", "4",
                 "--feat-train", fp["train"], "--no-clip-check", "--save-every", "0"])
        mu, sd = K.stats(K.load_feature("train", "patchmean"))
        np.savez(out / "stats.npz", mu=mu, sd=sd)   # the real features' stats, so that the real features are read standardized
        ev = TD / f"ev_{a}"
        rc = KE.main([str(out), str(out / "weights_step2.pt"), str(ev), "--tag", "step2", "--fit-videos", "20", "--max-eval", "8", "--device", "cpu"])
        torch.set_grad_enabled(True)   # eval_k6.main turns gradients off for the process
        z = np.load(ev / "eval_step2.npz")
        kp = json.load(open(ev / "eval_step2_kp.json"))
        stdm = K.standardized(K.load_feature("eval", "patchmean")[:8], mu, sd)
        ok &= rc == 0 and kp["kp_arm"] == a and {"q_real", "q_onestep", "p_real", "emb_fit", "params"} <= set(z.files) and (ev / "eval_step2_cf.npz").exists()
        if a == "NP":
            ok &= z["q_real"].shape == (8, 32, 384) and np.array_equal(z["q_real"], stdm)
        else:
            m = KM.build("RP", seed=1).eval()
            with torch.no_grad():
                q = m.projector(torch.from_numpy(stdm.reshape(-1, 384))).view(8, 32, 96).numpy()
            ok &= np.allclose(z["q_real"], q, atol=1e-6)
        try:
            KE.main([str(out), str(out / "weights_step2.pt"), str(ev), "--tag", "step2", "--fit-videos", "20", "--max-eval", "8", "--device", "cpu"])
            ok &= False
        except SystemExit as e:
            ok &= "never overwritten" in str(e)
        torch.set_grad_enabled(True)
    check("4. kp_eval: eval_k6's files; NP q_real bit-equal to the standardized token mean (V-np); RP q = the frozen projector; no overwrite", ok)


def t5_part0():
    import kp_part0 as P0
    import train_k6 as T6
    params = np.array([[1.0, 2.0, 5.0], [1.0, 4.0, 5.0]])
    pos = np.zeros((2, 32, 2))
    pos[:, :, 0] = np.arange(32)[None] * params[:, 1:2] / 10 + 1
    pos[:, :, 1] = 5
    pos[1, 7, 0] = 100.0    # video 1 leaves the frame at frame 7
    tr, ok_ = P0.truth(params, pos)
    ok = tr["vx"].shape == (2, 9) and np.allclose(tr["vx"][0], 2.0) and ok_[0].all() and not ok_[1, 3] and not ok_[1, 4] and ok_[1, 5]
    Q = torch.arange(32, dtype=torch.float32)[None, :, None].repeat(2, 1, 3)
    p = P0.momentum(Q)
    ok &= p.shape == (2, 9, 3) and np.allclose(p, 1.0, atol=1e-5)
    g = np.random.default_rng(0)
    nf, ne = 40, 30
    vf = g.uniform(1, 3, nf)
    ve = np.concatenate([g.uniform(1, 3, 20), g.uniform(4, 6, 10)])
    Wd = g.normal(size=(6, 4))
    Mo = np.linalg.qr(g.normal(size=(6, 6)))[0]

    def mk(v):
        n = len(v)
        x, y = g.uniform(0, 5, (n, 9)), g.uniform(0, 5, (n, 9))
        vx, vy = np.repeat(v[:, None], 9, 1), g.uniform(-1, 1, (n, 9))
        q = np.stack([x, y, vx, vy], -1) @ Wd.T
        z = np.concatenate([np.stack([vx, vy], -1), g.normal(size=(n, 9, 4))], -1)
        return q, z @ Mo.T, {"x": x, "y": y, "vx": vx, "vy": vy}
    qf, pf, tf = mk(vf)
    qe, pe, te = mk(ve)
    pe_params = np.stack([np.ones(ne), ve, np.ones(ne)], 1)
    import make_report as MRp
    orig = MRp.groups
    MRp.groups = lambda P: (np.array(["id"] * len(P)), np.where(P[:, 1] > 3.5, "fast", "id"))
    try:
        m = P0.measures(qf, pf, tf, np.ones((nf, 9), bool), qe, pe, te, np.ones((ne, 9), bool), pe_params)
    finally:
        MRp.groups = orig
    det = f"s_p-1 {m['s_p'] - 1:.1e}, c_p {m['c_p']:.4f}, R_q vx {m['R_q']['ID']['vx']:.4f}"   # made-up data only
    ok &= abs(m["s_p"] - 1) < 1e-2 and m["c_p"] > 0.98 and m["R_q"]["ID"]["vx"] > 0.999 and m["videos"] == {"ID": 20, "fast": 10}
    hl = [P0.h_lin_seed(0.5, 0.9) == "참", P0.h_lin_seed(0.9, 0.85) == "거짓", P0.h_lin_seed(0.5, 0.55) == "거짓", P0.h_lin_seed(0.7, 0.9) == "가르지 못함",
          P0.h_lin({0: "참", 1: "참"}) == "참", P0.h_lin({0: "거짓", 1: "거짓"}) == "거짓", P0.h_lin({0: "참", 1: "거짓"}) == "가르지 못함", P0.h_lin({0: "참"}) == "가르지 못함"]
    ok &= all(hl)
    check("5a. Part 0: truth frames/masks, causal p, measures on linear made-up data (s_p 1, c_p 1), H-lin branches", ok, det + " " + str(hl))
    fp = made_up_features(str(TD / "p0_feat"))
    tr_runs, ev_runs = TD / "p0_train", TD / "p0_eval"
    mu, sd = K.stats(K.load_feature("train", "patchmean"))
    for arm in ("A", "B"):
        for s in (0, 1):
            out = tr_runs / f"k6_mean_arm{arm}_s{s}"
            T6.main(["--input", "patchmean", "--arm", arm, "--seed", str(s), "--steps", "2", "--ckpt-steps", "2", "--device", "cpu", "--out", str(out),
                     "--val-every", "0", "--batch", "4", "--feat-train", fp["train"], "--no-clip-check", "--save-every", "0"])
            np.savez(out / "stats.npz", mu=mu, sd=sd)
            os.replace(out / "weights_step2.pt", out / "weights_step61170.pt")
    args = ["--out", str(TD / "p0_out"), "--train-runs", str(tr_runs), "--eval-runs", str(ev_runs), "--fit-videos", "20", "--max-eval", "0", "--threads", "4"]
    rc = P0.main(args)
    j = json.load(open(TD / "p0_out" / "part0_values.json"))
    ok = rc == 0 and set(j["runs"]) == {"mean-A_s0", "mean-A_s1", "mean-B_s0", "mean-B_s1"} and j["H-lin"]["mark"] in ("참", "거짓", "가르지 못함")
    ok &= all(np.isfinite(r["s_p"]) and r["videos"]["fast"] > 0 for r in j["runs"].values())
    ok &= j["fit_videos"] == 20 and j["eval_videos_with_fit_positions"] == 0 and all(r["checks"]["precision"].startswith("CPU float32") for r in j["runs"].values())
    try:
        P0.main(args)
        ok &= False
    except SystemExit as e:
        ok &= "never overwritten" in str(e)
    check("5b. Part 0 end to end (four made-up K6 runs, real features, 20 fit / all 1,056 eval): files, no fit/eval overlap, CPU fp32, no overwrite", ok)


def t6_report():
    import kp_report as R
    n, t = R.tau_of({0: 4.6, 1: 4.75})
    ok = abs(n - 0.15) < 1e-9 and abs(t - 0.3) < 1e-9 and R.tau_of({0: 4.0, 1: 4.5})[1] == 1.0 and R.tau_of({0: 4.0, 1: 4.1})[1] == 0.3
    d = lambda x, lo, hi: {"diff": x, "lo": lo, "hi": hi, "videos": 10}  # noqa: E731
    tau = 0.3
    ok &= R.state({0: (True, d(0.0, -0.2, 0.2)), 1: (True, d(0.1, -0.1, 0.29))}, tau) == R.SAME
    ok &= R.state({0: (True, d(0.0, -0.2, 0.2)), 1: (True, d(0.1, -0.1, 0.31))}, tau) == R.UNDET
    ok &= R.state({0: (False, d(0.0, -0.2, 0.2)), 1: (True, d(-0.4, -0.6, -0.1))}, tau) == R.WORSE
    ok &= R.state({0: (True, d(-0.4, -0.6, 0.01)), 1: (False, None)}, tau) == R.UNDET
    ok &= R.state({0: (False, None), 1: (False, None)}, tau) == R.WORSE and R.state({0: (True, d(0, -.1, .1))}, tau) == R.UNDET
    ok &= R.state({0: (True, d(-0.5, -0.7, -0.3)), 1: (True, d(-0.5, -0.7, -0.3))}, 0.6) == R.UNDET   # tau 0.6: -0.5 is inside
    S, W, U = R.SAME, R.WORSE, R.UNDET
    base = {"NP": S, "NS": S, "RP": S, "LP": S}
    h = lambda **kw: R.hypotheses(dict(base, **kw), True)  # noqa: E731
    ok &= h()["H-proj"]["mark"] == R.FALSE and h(NP=W)["H-proj"]["mark"] == R.TRUE and h(NP=U)["H-proj"]["mark"] == R.UNDET
    ok &= h(NS=W)["H-sig"]["mark"] == R.TRUE and h()["H-sig"]["mark"] == R.FALSE and h(NS=U)["H-sig"]["mark"] == R.UNDET
    ok &= h()["H-lin-proj"]["mark"] == R.TRUE and h(LP=W)["H-lin-proj"]["mark"] == R.FALSE and h(LP=U)["H-lin-proj"]["mark"] == R.UNDET
    ok &= h()["H-learn"]["mark"] == R.FALSE and h(NS=W)["H-learn"]["mark"] == R.FALSE
    ok &= h(RP=W)["H-learn"] == {"mark": R.TRUE, "sentence": R.LEARN_TRUE}
    ok &= h(RP=W, NS=W)["H-learn"] == {"mark": R.UNDET, "why": R.SIG_MIX}
    ok &= h(RP=W, NS=U)["H-learn"]["mark"] == R.UNDET and h(RP=U)["H-learn"]["mark"] == R.UNDET
    ok &= all(v["mark"] == R.NOTJUDGED for v in R.hypotheses(base, False).values())
    check("6a. report rules: tau, state (같다 / 나빠진다 / 가르지 못함 / one seed), H-proj, H-learn (SIGReg sentence), H-sig, H-lin-proj, V-ref", ok)
    src = TD / "ev_NP"
    if not (src / "eval_step2.npz").exists():
        check("6b. report end to end (needs test 4's evaluation)", False)
        return
    runs, trr = TD / "rp_runs", TD / "rp_train"
    for X in KM.ARMS:
        for s in (0, 1):
            nm = f"kp_{X}_s{s}"
            (trr / nm).mkdir(parents=True)
            json.dump({"device": "NVIDIA GeForce RTX 3090", "seed": s}, open(trr / nm / "config.json", "w"))
            if X == "NS" and s == 1:
                (trr / nm / "DIVERGED").write_text("x\n")
                continue
            e = runs / nm / "eval_step61170"
            e.mkdir(parents=True)
            shutil.copy(src / "eval_step2.npz", e / "eval_step61170.npz")
            shutil.copy(src / "eval_step2_cf.npz", e / "eval_step61170_cf.npz")
            json.dump({"gpu": "NVIDIA GeForce RTX 3090"}, open(e / "eval_step61170_kp.json", "w"))
    json.dump({"V-frozen": True}, open(trr / "kp_RP_s0" / "kp_done.json", "w"))
    k6r, k6t = TD / "rp_k6", TD / "rp_k6t"
    for s in (0, 1):
        e = k6r / f"k6_mean_armB_s{s}" / "eval_step61170"
        e.mkdir(parents=True)
        shutil.copy(src / "eval_step2.npz", e / "eval_step61170.npz")
        shutil.copy(src / "eval_step2_cf.npz", e / "eval_step61170_cf.npz")
        (k6t / f"k6_mean_armB_s{s}").mkdir(parents=True)
        json.dump({"device": "NVIDIA GeForce RTX 3090 Ti" if s else "NVIDIA GeForce RTX 3090"}, open(k6t / f"k6_mean_armB_s{s}" / "config.json", "w"))
    args = ["--out", str(TD / "rp_out"), "--runs", str(runs), "--train-runs", str(trr), "--k6-runs", str(k6r), "--k6-train-runs", str(k6t),
            "--part0", str(TD / "p0_out" / "part0_values.json"), "--boot", "200"]
    R.main(args)
    j = json.load(open(TD / "rp_out" / "kp_values.json"))
    md = (TD / "rp_out" / "kp_tables.md").read_text()
    fl = {"div": j["runs"]["NS_s1"]["diverged"] and j["runs"]["NS_s1"]["class"] == R.DIV, "states": set(j["states"]) == {"NP", "NS", "RP", "LP"},
          "d0": j["runs"]["NP_s0"]["d"] is None or j["runs"]["NP_s0"]["d"]["diff"] == 0.0, "tau": j["tau"] == 0.3,
          "nref": j["N_ref"] == 0.0 or not np.isfinite(j["N_ref"]),
          "repro": j["V-repro"]["0"]["read"] and not j["V-repro"]["1"]["read"], "frozen": j["V-frozen"]["0"] is True and j["V-frozen"]["1"] is None,
          "ns": j["states"]["NS"] == (R.UNDET if j["runs"]["NS_s0"]["S"] else R.WORSE),
          "vref": j["V-ref"] or all(m["mark"] == R.NOTJUDGED for m in j["marks"].values()),
          "md": "학습 발산" in md and "H-lin" in md and "V-repro seed 1: 읽지 않음" in md}
    ok = all(fl.values())
    try:
        R.main(args)
        ok &= False
    except SystemExit as e:
        ok &= "never overwritten" in str(e)
    check("6b. report end to end: DIVERGED -> S fails, 학습 발산; d 0 for copies; tau; V-repro only on the same GPU kind; V-frozen; no overwrite", ok,
          ", ".join(k for k, v in fl.items() if not v))


def main():
    try:
        for t in (t1_init, t2_recipe, t3_train, t4_eval, t5_part0, t6_report):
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
