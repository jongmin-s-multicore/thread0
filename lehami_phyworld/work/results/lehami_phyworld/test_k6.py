"""Tests of the K6 code (Coder 2026-11-29). CPU. No K6 value exists yet; the tests use made-up arrays, and for the code paths of training, evaluation and readout an
untrained model (or one trained a few steps on made-up features) on a few videos, written to a temporary folder. Nothing they compute is a result.

  CUDA_VISIBLE_DEVICES= le-wm/.venv/bin/python -I results/lehami_phyworld/test_k6.py
"""
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import k6_common as K  # noqa: E402
import lh_common as C  # noqa: E402

FAILS, N = [], [0]


def check(name, cond, detail=""):
    N[0] += 1
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail else ""), flush=True)
    if not cond:
        FAILS.append(name)


def common():
    g = np.random.default_rng(0)
    raw = (g.normal(size=(2500, 32, 6)) * [1, 2, 3, 0.5, 4, 1] + [0, 1, -2, 3, 0, 5]).astype(np.float16)
    mu, sd = K.stats(raw)
    x = raw.reshape(-1, 6).astype(np.float64)
    check("stats: per-dim mean and population std over all frames (chunks of 1,000 videos)", np.allclose(mu, x.mean(0), atol=1e-6) and np.allclose(sd, x.std(0), atol=1e-5)
          and mu.dtype == np.float32 and sd.dtype == np.float32)
    z = K.standardized(raw[:3], mu, sd)
    check("standardized: (float16 -> float32 - mu) / sd", z.dtype == np.float32 and np.array_equal(z, (raw[:3].astype(np.float32) - mu) / sd))
    v, fr = K.clip_windows([0, 18, 19, 570000 - 1])
    check("clip_windows: clip i = video i // 19, frames i % 19 .. + 13", list(v) == [0, 0, 1, 29999] and list(fr[1]) == list(range(18, 32)) and list(fr[2]) == list(range(14)))
    cc = K.check_clip_index()
    check("check_clip_index: the dataset's clip list is (i // 19, i % 19), 30,000 videos of 32 frames", cc["passed"] and cc["videos"] == 30000 and cc["clips"] == 570000, str(cc))
    check("split_of: train / eval h5, others refused", K.split_of(K.H5["train"]) == "train" and K.split_of("/x/parabola_eval.h5") == "eval")
    m = K.build_model("B", seed=0)
    keys = set(m.state_dict())
    check("build_model: no encoder tensors, projector input 384 -> 96", not any(k.startswith("encoder.") for k in keys) and m.projector(torch.zeros(4, 384)).shape == (4, 96))
    m2, m3 = K.build_model("B", seed=0), K.build_model("B", seed=0)   # fresh ones: the forward above updated m's BatchNorm statistics
    check("build_model: same seed -> same initial weights", all(torch.equal(a, b) for a, b in zip(m2.state_dict().values(), m3.state_dict().values())))
    mA, mB = K.build_model("A", seed=0), K.build_model("B", seed=0)
    check("build_model: lh_common.build_model's rule (ViT drawn first): the same seed gives arm A and B the same projector",
          K.state_sha256(mA.projector.state_dict()) == K.state_sha256(mB.projector.state_dict())
          and K.state_sha256(K.build_model("A", seed=1).projector.state_dict()) != K.state_sha256(mA.projector.state_dict()))
    import torch as _t
    _t.manual_seed(0)
    from module import MLP
    no_vit = MLP(input_dim=384, hidden_dim=2048, output_dim=96, norm_fn=_t.nn.BatchNorm1d)
    check("build_model: the ViT's random numbers are drawn before the projector", K.state_sha256(no_vit.state_dict()) != K.state_sha256(mA.projector.state_dict()))
    check("state_sha256: 0-dim tensors (BatchNorm num_batches_tracked) included", "num_batches_tracked" in str(list(mA.projector.state_dict())) and len(K.state_sha256(mA.projector.state_dict())) == 64)
    check("recipe_diff: only differing keys", K.recipe_diff({"a": 1, "b": 2, "c": 3}, {"a": 1, "b": 5, "d": 4}) == {"b": {"k6": 2, "k5": 5}, "c": {"k6": 3, "k5": None}, "d": {"k6": None, "k5": 4}})
    sig = C.build_sigreg()
    feats = torch.randn(4, 14, 384)
    out = C.lehami_loss(m, sig, feats, torch.zeros(4, 14, 1), encode=lambda t: t, diag=True)
    zq = m.projector(feats.reshape(-1, 384)).view(4, 14, -1)
    check("lehami_loss with encode = identity: z = projector(feature), finite loss", torch.allclose(out["z"], zq) and bool(torch.isfinite(out["loss"])))


def made_up_features(td, n_train=60, n_eval=10):
    g = np.random.default_rng(1)
    paths = {}
    for s, n in (("train", n_train), ("eval", n_eval)):
        p = os.path.join(td, f"dinov2_{s}.npz")
        np.savez(p, cls=g.normal(size=(n, 32, 384)).astype(np.float16), patchmean=g.normal(size=(n, 32, 384)).astype(np.float16))
        paths[s] = p
    return paths


def training():
    import train_k6 as TK
    with tempfile.TemporaryDirectory() as td:
        fp = made_up_features(td)
        out = os.path.join(td, "run")
        rc = TK.main(["--input", "cls", "--arm", "A", "--seed", "0", "--steps", "6", "--ckpt-steps", "3", "--device", "cpu", "--out", out, "--log-every", "3",
                      "--val-every", "0", "--val-batches", "2", "--batch", "4", "--feat-train", fp["train"], "--feat-eval", fp["eval"], "--no-clip-check", "--save-every", "3"])
        cfg = json.load(open(os.path.join(out, "config.json")))
        files = set(os.listdir(out))
        check("train_k6: weights at 3 and 6, stats.npz, config, log, TRAIN_DONE", rc == 0 and {"weights_step3.pt", "weights_step6.pt", "stats.npz", "log.jsonl", "TRAIN_DONE"} <= files
              and cfg["k6"] and cfg["input"] == "cls" and cfg["clips"] == 60 * 19, str(files))
        check("train_k6: start checks recorded (batch read bit for bit), projector init sha, recipe_vs_k5", cfg["start_checks"]["batch_read"]["passed"]
              and len(cfg["projector_init_sha256"]) == 64 and "recipe_vs_k5" in cfg)
        st = np.load(os.path.join(out, "stats.npz"))
        raw = np.load(fp["train"])["cls"]
        mu, sd = K.stats(raw)
        check("train_k6: stats.npz = stats of the training features", np.array_equal(st["mu"], mu) and np.array_equal(st["sd"], sd))
        import eval_k6 as EK
        model, cfg2, mu2, sd2 = EK.load_run(out, os.path.join(out, "weights_step6.pt"), torch.device("cpu"))
        w0 = K.build_model("A", seed=0).state_dict()
        moved = any(not torch.equal(w0[k], v) for k, v in model.state_dict().items() if v.dtype.is_floating_point)
        check("eval_k6.load_run: strict state dict, trained weights differ from the start", moved and np.array_equal(mu2, mu))
        tr, va = C.split_clips(60 * 19, 0)
        sam = iter(C.StepBatchSampler(tr, 4, 0, 0, 2))
        b1 = next(sam)
        x, act = TK.batch_of(torch.from_numpy(K.standardized(raw, mu, sd)), b1, torch.device("cpu"))
        v, fr = K.clip_windows(b1)
        want = K.standardized(raw, mu, sd)[v[:, None], fr]
        check("batch_of: the clip's standardized features, zero action", torch.equal(x, torch.from_numpy(want)) and act.abs().sum() == 0 and tuple(act.shape) == (4, 14, 1))
        try:
            TK.main(["--input", "cls", "--arm", "A", "--seed", "0", "--steps", "6", "--device", "cpu", "--out", out, "--feat-train", fp["train"], "--no-clip-check"])
            again = False
        except SystemExit as e:
            again = "config.json already" in str(e)
        check("train_k6: a finished run folder is not overwritten", again)


def evaluation():
    """eval_k6 and k6_k0 on the real stored features, with a 2-step model trained on made-up features: 20 fit videos, 8 eval videos, temp folder"""
    import train_k6 as TK
    import eval_k6 as EK
    import k6_k0 as K0
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "run")
        fp = made_up_features(td)
        TK.main(["--input", "patchmean", "--arm", "B", "--seed", "1", "--steps", "2", "--ckpt-steps", "2", "--device", "cpu", "--out", out, "--val-every", "0",
                 "--batch", "4", "--feat-train", fp["train"], "--no-clip-check", "--save-every", "0"])
        st = np.load(os.path.join(out, "stats.npz"))
        mu, sd = K.stats(K.load_feature("train", "patchmean"))
        np.savez(os.path.join(out, "stats.npz"), mu=mu, sd=sd)   # the real features' stats, so that the real features are read standardized
        ev = os.path.join(td, "eval")
        rc = EK.main([out, os.path.join(out, "weights_step2.pt"), ev, "--tag", "step2", "--fit-videos", "20", "--max-eval", "8", "--device", "cpu"])
        z = np.load(os.path.join(ev, "eval_step2.npz"))
        zc = np.load(os.path.join(ev, "eval_step2_cf.npz"))
        need = {"emb_real", "emb_onestep", "emb_rollout", "q_real", "q_onestep", "q_rollout", "p_real", "emb_fit", "xy_mlp_real", "params"}
        check("eval_k6: the keys of eval_lehami.py, 8 eval videos, q 96", rc == 0 and need <= set(z.files) and z["q_real"].shape == (8, 32, 96) and "xy_cf_rollout" in zc.files
              and "v_cf_real" in zc.files)
        model, cfg, mu2, sd2 = EK.load_run(out, os.path.join(out, "weights_step2.pt"), torch.device("cpu"))
        fe = K.Features("patchmean", mu2, sd2)
        q = fe.q_embed(model, torch.device("cpu"))(str(K.H5["eval"]), np.arange(8))
        check("eval_k6: real q = projector(standardized stored feature)", np.allclose(z["q_real"], q.numpy(), atol=1e-6) and np.isnan(z["q_onestep"][:, :4]).all()
              and np.isfinite(z["q_rollout"][:, 4:]).all())
        k0 = os.path.join(td, "k0")
        rc0 = K0.main(["--out", k0, "--ckpt", "K6_meanB1_2", out, os.path.join(out, "weights_step2.pt"), "--fit-videos", "20", "--max-eval", "8", "--device", "cpu"])
        j = json.load(open(os.path.join(k0, "k0_K6_meanB1_2.json")))
        check("k6_k0: q (96) and the input feature (384) read, speeds of the three groups", rc0 == 0 and j["features"]["proj"]["dim"] == 96 and j["features"]["input"]["dim"] == 384
              and set(j["features"]["input"]["speeds"]) == {"ID", "slow", "fast"})
        zk = np.load(os.path.join(k0, "k0_K6_meanB1_2.npz"))
        check("k6_k0: proj_real = the evaluation's real q (k0_table.compare_one input), proj_fit = its emb_fit", np.allclose(zk["proj_real"], z["q_real"], atol=1e-6)
              and np.array_equal(zk["proj_fit"], z["emb_fit"]) and j["kind"] == "k6" and j["weights_step"] == 2)
        rc1 = K0.main(["--out", k0, "--input-only", "cls", "--fit-videos", "20", "--max-eval", "8", "--device", "cpu"])
        j1 = json.load(open(os.path.join(k0, "k0_K6input_cls.json")))
        check("k6_k0 --input-only: the input feature alone, no checkpoint", rc1 == 0 and set(j1["features"]) == {"input"} and j1["features"]["input"]["dim"] == 384)
        # k6_report on these files: every run slot filled with the same small evaluation (structure only)
        import k6_report as KR
        import make_report as MR
        import shutil
        runs = os.path.join(td, "runs")
        for inp, arm in KR.ARMS:
            for s in KR.SEEDS:
                dst = Path(KR.eval_path(inp, arm, s, runs=runs)).parent
                dst.mkdir(parents=True)
                shutil.copy(os.path.join(ev, "eval_step2.npz"), dst / "eval_step61170.npz")
                shutil.copy(os.path.join(ev, "eval_step2_cf.npz"), dst / "eval_step61170_cf.npz")
        rr = os.path.join(td, "report")
        rc2 = KR.main(["--out", rr, "--k0", k0, "--runs", runs])
        R = json.load(open(os.path.join(rr, "k6_report.json")))
        md = open(os.path.join(rr, "k6_report.md")).read()
        check("k6_report: eight K6 rows, DINO-WM and frozen DINOv2 + LeWM rows, hypotheses, K0 narrative", rc2 == 0 and len(R["k6"]) == 8
              and "frozen DINOv2 CLS + LeWM s0" in md and "DINO-WM (rollout from frame 2)" in md and R["k0"]["input cls"] is not None and "## 가설 H-K6b" in md)
        check("k6_report: rule 2 table present (test run: not comparable)", "## 규칙 2" in md and isinstance(R["rule2"], dict))
        Dm = MR.analyse(str(C.ROOT / "results" / "phyworld" / "main" / "eval_step60000.npz"))
        check("재현: a run whose rule 2 is not 'pass' is not counted (all eight excluded in a test run), listed in the report",
              len(R["excluded_from_hypotheses"]) == 8 and R["counted_runs"] == [] and not R["H-K6a"]["all_eight_evaluated"] and R["H-K6a"]["verdict"] == "가르지 못함"
              and "세지 않은 run: " in md and "no K0 readout" in md, json.dumps({"n_ex": len(R["excluded_from_hypotheses"]), "counted": R["counted_runs"],
                                                                            "all8": R["H-K6a"]["all_eight_evaluated"], "v": R["H-K6a"]["verdict"]}, ensure_ascii=False))
        orig = KR.KT.compare_one
        KR.KT.compare_one = lambda j, *a_, **k_: {"verdict": "FAIL" if j["name"] == KR.ck_name("cls", "A", 1) else "pass", "why": "made up", "rows": [], "array": None,
                                                  "q_array": None, "cf_array": None, "fit_array": None, "weights": None, "gpu": {"k0": "x", "stored": "x", "same": True}}
        try:
            for inp, arm in KR.ARMS:      # a K0 json for every run at 61,170 (the made-up compare_one only reads the name)
                for sd in KR.SEEDS:
                    src = Path(k0) / "k0_K6_meanB1_2.json"
                    jj = json.loads(src.read_text())
                    jj["name"] = KR.ck_name(inp, arm, sd)
                    (Path(k0) / f"k0_{jj['name']}.json").write_text(json.dumps(jj))
            d = KR.build(k0, Dm, runs, frozen=False)
        finally:
            KR.KT.compare_one = orig
        check("재현: one run failing -> seven counted, that run listed", len(d["counted"]) == 7 and [e["run"] for e in d["excluded"]] == ["CLS-A_s1"]
              and not d["hyp_a"]["all_eight_evaluated"])
        import report_lehami as RL
        Dm = MR.analyse(str(C.ROOT / "results" / "phyworld" / "main" / "eval_step60000.npz"))
        sD = RL.summarize(Dm, Dm, ret_frames=[RL.FIRST - 1 + k for k in RL.K], k10=12)
        check("k6_report: the DINO-WM row is report_lehami's (same call, same file)", json.dumps(R["dinowm"]["summary"], sort_keys=True, default=float)
              == json.dumps(json.loads(json.dumps(sD, default=float)), sort_keys=True, default=float))


def rules():
    import k6_report as KR
    res = {(i, a, s): (False, "between") for i, a in KR.ARMS for s in KR.SEEDS}
    check("H-K6a: all eight miss -> 반박", KR.hypothesis_a(res)["verdict"] == "반박")
    r2 = dict(res)
    r2[("cls", "B", 0)] = r2[("cls", "B", 1)] = (True, "follows")
    check("H-K6a: one arm passes in both seeds -> 맞음", KR.hypothesis_a(r2)["verdict"] == "맞음")
    r3 = dict(res)
    r3[("cls", "A", 0)] = (True, "follows")
    check("H-K6a: one seed only -> neither (the arm misses in seed 1) -> 반박", KR.hypothesis_a(r3)["verdict"] == "반박")
    r4 = {k: v for k, v in r2.items() if k != ("patchmean", "A", 1)}
    check("H-K6a per arm: an uncounted seed whose other seed misses -> the arm 넘지 못함, refutation met", KR.hypothesis_a({k: v for k, v in res.items() if k != ("cls", "A", 1)})["verdict"] == "반박"
          and KR.hypothesis_a(r4)["verdict"] == "맞음")
    r9 = {k: v for k, v in res.items() if k != ("cls", "A", 1)}
    r9[("cls", "A", 0)] = (True, "follows")
    h9 = KR.hypothesis_a(r9)
    check("H-K6a per arm: an uncounted seed whose other seed passes -> the arm in neither group, 가르지 못함", h9["verdict"] == "가르지 못함"
          and h9["refutation"]["arms_in_neither_group"] == ["CLS-A"] and len(h9["refutation"]["arms_meeting"]) == 3)
    r10 = {k: v for k, v in res.items() if k[:2] != ("cls", "A")}
    check("H-K6a per arm: an arm with no counted seed is in neither group", KR.hypothesis_a(r10)["verdict"] == "가르지 못함")
    check("H-K6b: no B arm passing -> 읽지 않음", KR.hypothesis_b(res)["verdict"] == "읽지 않음")
    check("H-K6b: the passing B arm follows in both seeds -> 맞음", KR.hypothesis_b(r2)["verdict"] == "맞음")
    r5 = dict(r2)
    r5[("patchmean", "B", 0)] = r5[("patchmean", "B", 1)] = (True, "pulled")
    check("H-K6b: one B arm follows, the other pulled -> 가르지 못함", KR.hypothesis_b(r5)["verdict"] == "가르지 못함")
    r6 = dict(res)
    r6[("cls", "B", 0)] = r6[("cls", "B", 1)] = (True, "pulled")
    check("H-K6b: the passing B arm pulled in both seeds -> 반박", KR.hypothesis_b(r6)["verdict"] == "반박")
    r8 = dict(r2)
    r8[("patchmean", "B", 0)] = (True, "pulled")
    hb8 = KR.hypothesis_b(r8)
    check("H-K6b addendum: a B arm passing in one seed only is not counted, its class is a value", hb8["verdict"] == "맞음"
          and hb8["B_arms_one_seed_values_only"] == {"mean-B": {"0": "pulled"}})
    r7 = dict(res)
    r7[("cls", "B", 0)], r7[("cls", "B", 1)] = (True, "follows"), (True, "between")
    check("H-K6b: follows and between -> 가르지 못함", KR.hypothesis_b(r7)["verdict"] == "가르지 못함")


if __name__ == "__main__":
    torch.set_num_threads(8)
    common()
    rules()
    training()
    evaluation()
    print(f"{N[0] - len(FAILS)}/{N[0]} ok" + (f"; FAILED: {FAILS}" if FAILS else ""), flush=True)
    sys.exit(1 if FAILS else 0)
