"""Tests of the PT-C recipe split code (rs_models.py, rs_train.py, rs_eval.py, rs_report.py; design results/lab/design/20261202_ptc_recipe_split/design.md 2, 4, 5,
9, 10; Engineer criteria C1-C10; Coder 2026-12-02). dino_wm env, cwd thread0-clothsize with repro/env.sh sourced. Made-up tokens, cache, decoders and weights
(LC6-patch's tests' helpers); made-up evaluation files for the report. No result value is printed or kept.
  1. models: R-TF's initial weights = PT-C's of the seed (every tensor); R-TF-q's shared part (action embedding, core) = PT-C's; R-TF-q's Linear 394 -> 394 and
     394 -> 384; its q' does not depend on p and p is carried through
  2. loss: the frame-4 term of R-TF = PT-C's first lehami_loss step bit for bit (the same predictor input (q_3, causal SG of frames 0-3) and output, design 10);
     with an oracle predictor that returns the real (q_k, causal SG of k-3..k) the two losses are equal (the inputs differ only by the rollout); tf_loss = a hand loop
     (p target = lh_common.sg_momentum's p_interp_series); R-TF-q: loss = q MSE only, mom 0
  3. rs_train on a made-up cache (3 steps, CPU) for PT-C (arm C), R-TF, R-TF-q of seed 0: the configs' shared_tensors_sha256 are equal; the loss sees the same
     batches in the same order; the code record has rs_models.py, rs_train.py; the default --out is train_runs/ptc_split; bench writes its fields
  4. rs_eval: R-TF's files = lc6p_eval.py's for the same weights as arm C (every array bit for bit); R-TF-q's one step at k and rollout = q-only predictor by hand
     from the real frame k - 1 / frame 3; the code sidecar
  5. rs_report: split_mark every branch (gate not passed -> 읽지 않음, 참 with max(0.15, 2N), 거짓, 가를 수 없음, the reverse sentence, a missing seed); the report end to
     end on made-up files (all arms equal -> D = 0 -> 거짓; R-TF seed 1 diverged -> 읽지 않음; a missing file stops; never overwritten)
  6. GPU (only when a card is visible; Hardware runs it): R-TF and R-TF-q train 3 steps and rs_eval runs on the card, finite outputs
  (cwd thread0-clothsize, source repro/env.sh) CUDA_VISIBLE_DEVICES= python3 $DINO_WORK/results/lab/shared/coder/run_test_clean.py -- python -I $DINO_WORK/results/ptc_split/tests/test_rs.py
"""
import hashlib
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
for k, d in (("LC6P_EVTOK", "evtok"), ("LC6P_DEC", "dec"), ("LC6P_RUNS", "runs"), ("LC6P_CACHE", "cache")):
    os.environ[k] = str(TD / d)
os.environ["LC6P_STATS"] = str(TD / "stats.npz")
sys.path.insert(0, str(HERE.parent))
import rs_train as RS  # noqa: E402
import rs_models as RM  # noqa: E402

T1, torch = RS.T1, RS.torch
M0, C0, P = RS.M0, RS.C0, T1.P
torch.set_num_threads(6)
FAILS, N = [], [0]


def check(name, cond, detail=""):
    N[0] += 1
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail else ""), flush=True)
    if not cond:
        FAILS.append(name)


def t1_models():
    a, b, c = RM.build("PT", "C", 3), RM.build("PT", "TF", 3), RM.build("PT", "TFQ", 3)
    sa, sb = a.state_dict(), b.state_dict()
    ok = sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa) and b.arm == "TF"
    sh_a, sh_c = a.shared_state(), c.shared_state()
    ok &= sh_a.keys() == sh_c.keys() and all(torch.equal(sh_a[k], sh_c[k]) for k in sh_a)
    ok &= tuple(c.predictor.inp.weight.shape) == (394, 394) and tuple(c.predictor.out.weight.shape) == (384, 394)
    x = torch.randn(2, 1, 2 * 196 * 384)
    x2 = x.clone()
    x2[..., 196 * 384:] += 1.0
    e = torch.randn(2, 1, 10)
    with torch.no_grad():
        o1, o2 = c.predictor(x, e), c.predictor(x2, e)
    d = 196 * 384
    ok &= torch.equal(o1[..., :d], o2[..., :d]) and torch.equal(o1[..., d:], x[..., d:]) and not torch.equal(o1[..., :d], x[..., :d])
    check("1. R-TF init = PT-C (every tensor); R-TF-q shared part = PT-C; Linear 394->394, 394->384; q' does not read p, p carried through", ok)


class Recorder(torch.nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.inner, self.calls = inner, []

    def forward(self, x, c, h=None):
        o = self.inner(x, c, h)
        self.calls.append((x.detach().clone(), c.detach().clone(), o.detach().clone()))
        return o


class Oracle(torch.nn.Module):
    """returns the real (q_k, causal SG of frames k-3..k) for the input whose q is the real frame k - 1 (looked up in z)"""

    def __init__(self, z):
        super().__init__()
        from lehami.derivative import p_causal_last
        self.z = z
        self.pc = p_causal_last
        self.w = torch.nn.Parameter(torch.zeros(()))

    def forward(self, x, c, h=None):
        d = self.z.shape[-1]
        q = x[:, 0, :d]
        k = int(torch.argmin(((self.z - q[:, None]) ** 2).sum(-1).sum(0))) + 1
        out = torch.cat([self.z[:, k], self.pc(self.z[:, k - 3: k + 1].float(), C0.FD_DT)], -1)
        return (out + 0 * self.w)[:, None]


def t2_loss():
    torch.manual_seed(0)
    B, T, d = 2, 13, 196 * 384
    x = torch.randn(B, T, 196, 384) * 0.5
    act = torch.randn(B, T, 30)
    m = RM.build("PT", "TF", 0)
    m.predictor = Recorder(m.predictor)
    with torch.no_grad():
        C0.lehami_loss(m, T1.zero_sigreg, x, act, encode=lambda f: f)
        pc = list(m.predictor.calls)
        m.predictor.calls.clear()
        out_tf = RS.tf_loss(m, T1.zero_sigreg, x, act, encode=lambda f: f)
        tf = list(m.predictor.calls)
    z = x.reshape(B, T, -1)
    ok = all(torch.equal(pc[0][i], tf[0][i]) for i in range(3)) and len(pc) == len(tf) == 7
    ok &= torch.equal(torch.nn.functional.mse_loss(pc[0][2][:, 0, :d], z[:, 4]), torch.nn.functional.mse_loss(tf[0][2][:, 0, :d], z[:, 4]))
    check("2a. frame-4 term: R-TF's predictor input, output and q-loss term = PT-C's first lehami_loss step, bit for bit", ok)
    mo = RM.build("PT", "TF", 0)
    mo.predictor = Oracle(z)
    with torch.no_grad():
        l_pc = C0.lehami_loss(mo, T1.zero_sigreg, x, act, encode=lambda f: f)
        l_tf = RS.tf_loss(mo, T1.zero_sigreg, x, act, encode=lambda f: f)
    ok = all(torch.allclose(l_pc[k], l_tf[k], rtol=1e-6, atol=1e-9) for k in ("loss", "pos_loss", "mom_loss")) and float(l_tf["mom_loss"]) > 0
    from lehami.derivative import p_causal_last
    m2 = RM.build("PT", "TF", 1)
    with torch.no_grad():
        o = RS.tf_loss(m2, T1.zero_sigreg, x, act, encode=lambda f: f)
        p_ref, _ = C0.sg_momentum(z)
        pos = mom = 0.0
        for k in range(4, 11):
            qp = m2.predictor(torch.cat([z[:, k - 1], p_causal_last(z[:, k - 4:k].float(), C0.FD_DT)], -1)[:, None], m2.action_encoder(act[:, k - 1:k]), None)[:, 0]
            pos += torch.nn.functional.mse_loss(qp[:, :d], z[:, k])
            mom += torch.nn.functional.mse_loss(qp[:, d:], p_ref[:, k])
    ok &= torch.allclose(o["pos_loss"], pos / 7, rtol=1e-6) and torch.allclose(o["mom_loss"], mom / 7, rtol=1e-6) and torch.allclose(o["loss"], (pos + mom) / 7, rtol=1e-6)
    mq = RM.build("PT", "TFQ", 1)
    with torch.no_grad():
        oq = RS.tf_loss(mq, T1.zero_sigreg, x, act, encode=lambda f: f)
    ok &= float(oq["mom_loss"]) == 0.0 and torch.equal(oq["loss"], oq["pos_loss"])
    check("2b. oracle predictor: R-TF loss = PT-C loss; tf_loss = hand loop (p target p_interp_series); R-TF-q loss = q MSE only", ok)


def made_up_cache():
    j = json.load(open(P.TRAIN_JSON))
    eps, off = [], 0
    import h5py
    h5i = P.train_h5_index()
    acts, aoffs = [], 0
    with h5py.File(P.TRAIN_H5, "r") as f:
        h5off = f["ep_offset"][:]
        allact = f["action"][:]
        amean, astd = np.nanmean(allact, 0), np.nanstd(allact, 0)
        del allact
        for e in j["episodes"][:3]:
            hi = h5i[(e["split"], e["name"])]
            raw = f["action"][int(h5off[hi]): int(h5off[hi]) + 64]
            acts.append((raw - amean) / astd)
            eps.append({"split": e["split"], "size": e["split"].split("_")[0], "name": e["name"], "offset": off, "n_obs": 65, "a_offset": aoffs, "n_act": 64})
            off += 65
            aoffs += 64
    (TD / "cache").mkdir(parents=True)
    json.dump({"sets": {"train": {"episodes": eps}}, "action_mean": amean.tolist(), "action_std": astd.tolist()}, open(TD / "cache" / "index.json", "w"))
    np.save(TD / "cache" / "train_actions.npy", np.concatenate(acts).astype(np.float32))
    np.save(TD / "cache" / "train_tokens.npy", np.random.default_rng(0).normal(size=(off, 196, 384)).astype(np.float16))
    import lc6p_stats as ST
    ST.main(["stats", "--chunk", "50"])


def t3_train():
    made_up_cache()
    seen = {}
    orig = RS.dispatch_loss

    def rec(model, *a, **k):
        seen.setdefault(model.arm, []).append(hashlib.sha256(a[1].detach().cpu().numpy().tobytes()).hexdigest())
        return orig(model, *a, **k)
    RS.dispatch_loss = rec
    try:
        for arm in ("C", "TF", "TFQ"):
            RS.main(["train", "--kind", "PT", "--arm", arm, "--seed", "0", "--batch", "2", "--clip", "13", "--steps", "3", "--ckpt_steps", "3", "--out", str(TD / f"tr_{arm}"),
                     "--device", "cpu", "--workers", "0", "--log_every", "1", "--val_every", "0", "--val_batches", "1", "--save_every", "0"])
    finally:
        RS.dispatch_loss = orig
    cf = {a: json.load(open(TD / f"tr_{a}" / "config.json")) for a in ("C", "TF", "TFQ")}
    ok = len({c["shared_tensors_sha256"] for c in cf.values()}) == 1 and all((TD / f"tr_{a}" / "TRAIN_DONE").exists() for a in cf)
    ok &= seen["C"][:3] == seen["TF"][:3] == seen["TFQ"][:3] and len(seen["TF"]) >= 3
    ok &= all("rs_models.py" in c["code_sha256"] and "rs_train.py" in c["code_sha256"] for c in cf.values()) and cf["TFQ"]["arm"] == "TFQ"
    ok &= cf["TF"]["lr"] == 5e-5 and cf["TF"]["clip"] == 13 and cf["TF"]["precision"] == "fp32"
    argv = ["train", "--kind", "PT", "--arm", "TF", "--seed", "4"]
    T1_main = T1.main
    got = {}
    T1.main = lambda a: got.setdefault("argv", a) and 0
    try:
        RS.main(argv)
    finally:
        T1.main = T1_main
    ok &= got["argv"][-1] == str(P.ROOT / "train_runs" / "ptc_split" / "PTTF_s4")
    RS.main(["bench", "--arm", "TFQ", "--batch", "2", "--clip", "13", "--steps", "2", "--out", str(TD / "bench.json"), "--device", "cpu", "--workers", "0"])
    bj = json.load(open(TD / "bench.json"))
    ok &= bj["arm"] == "TFQ" and all(k in bj for k in ("real_step_s", "cached_step_s", "loader_batch_s", "projected_hours")) and bj["finite"]
    check("3. rs_train: shared sha equal for C, TF, TFQ; the same batches in the same order; code record; default out train_runs/ptc_split; bench", ok)


def made_up_stage0(n_eps=2):
    rng = np.random.default_rng(1)
    counts = np.load(P.COUNTS, allow_pickle=False)
    (TD / "evtok").mkdir()
    idx = {"sets": {}}
    for key in P.L.SETS:
        names = [str(x) for x in counts[f"names/{key}"]]
        f = f"{key.replace('/', '__')}_tokens.npy"
        np.save(TD / "evtok" / f, rng.normal(size=(n_eps, P.T_RAW, P.N_PATCH, P.VIS)).astype(np.float16))
        idx["sets"][key] = {"file": f, "names": names, "numbers": [int(P.L.ep_number(x)) for x in names]}
    json.dump(idx, open(TD / "evtok" / "index.json", "w"))
    P.dino_env()
    import lc6p_decoder as D
    for p in (0, 1):
        dec, _ = D.build_decoder("cpu")
        torch.manual_seed(10 + p)
        for prm in dec.parameters():
            prm.data.normal_(0, 0.02)
        (TD / "dec" / f"D{p}").mkdir(parents=True)
        torch.save({"state": dec.state_dict()}, TD / "dec" / f"D{p}" / "decoder.pt")


def run_dir(arm, m):
    r = TD / "evrun" / f"PT{arm}_s0"
    r.mkdir(parents=True)
    _, _, rec = T1.action_table()
    json.dump({"kind": "PT", "arm": arm, "seed": 0, "action": rec}, open(r / "config.json", "w"))
    torch.save(m.state_dict(), r / "weights_step61170.pt")
    return r


def t4_eval():
    made_up_stage0()
    import rs_eval as RE
    import lc6p_eval as EV0
    torch.manual_seed(5)
    mtf = RM.build("PT", "TF", 0)
    with torch.no_grad():
        for p in mtf.parameters():
            p.add_(0.01 * torch.randn_like(p))
    rc_, rt = run_dir("C", mtf), run_dir("TF", mtf)
    ev = ["--step", "61170", "--device", "cpu", "--workers", "0", "--bs", "2", "--max_eps", "2"]
    EV0.main(["--run", str(rc_), "--out", str(TD / "evC.npz")] + ev)
    RE.main(["--run", str(rt), "--out", str(TD / "evTF.npz")] + ev)
    a, b = np.load(TD / "evC.npz"), np.load(TD / "evTF.npz")
    ok = set(a.files) == set(b.files) and all(np.array_equal(a[k], b[k], equal_nan=True) for k in a.files if k != "meta")
    ok &= (TD / "evTF.code.json").exists()
    mq = RM.build("PT", "TFQ", 0)
    with torch.no_grad():
        for p in mq.parameters():
            p.add_(0.01 * torch.randn_like(p))
    rq = run_dir("TFQ", mq)
    RE.main(["--run", str(rq), "--out", str(TD / "evQ.npz")] + ev)
    q = np.load(TD / "evQ.npz")
    mq.eval()
    st = T1.Standardize("PT", "cpu")
    ev_idx = json.load(open(TD / "evtok" / "index.json"))
    tok = torch.from_numpy(np.ascontiguousarray(np.load(TD / "evtok" / ev_idx["sets"]["nine/ind"]["file"])[:1][:, P.L.RAW5]))
    Z = st(tok).reshape(1, 13, -1)
    import h5py
    _, _, rec = T1.action_table()
    with h5py.File(P.EVAL_H5, "r") as f:
        raw = f["nine/ind"]["action"][: P.T_RAW].reshape(1, P.T_RAW, -1)
    with torch.no_grad():
        A = mq.action_encoder(EV0.fs_actions(raw, torch.tensor(rec["mean"]), torch.tensor(rec["std"])))
        d = 196 * 384
        zero_p = torch.zeros(1, d)
        one5 = mq.predictor(torch.cat([Z[:, 4], zero_p], -1)[:, None], A[:, 4:5], None)[0, 0, :d]
        cur, rolls = Z[:, 3], []
        for k in range(4, 13):
            cur = mq.predictor(torch.cat([cur, zero_p], -1)[:, None], A[:, k - 1:k], None)[0, :, :d]
            rolls.append(cur)
    z1_5 = float(((one5 - Z[0, 5]) ** 2).mean())
    ok &= abs(q["z1/nine/ind"][0, 5] - z1_5) <= 1e-5 * max(1.0, z1_5)
    rm = (torch.stack(rolls, 1).reshape(1, 9, 196, 384) * st.sd + st.mu).mean(2)[0].numpy()
    ok &= np.allclose(q["roll_mean/nine/ind"][0, 4:], rm, rtol=1e-4, atol=1e-5)
    check("4. rs_eval: R-TF files = lc6p_eval's for the same weights (bit); R-TF-q one step (frame k-1) and rollout (frame 3) = q-only by hand; code sidecar", ok)


def t5_report():
    import rs_report as RR
    U = lambda a, b: {0: a, 1: b}  # noqa: E731
    sm = RR.split_mark
    ok = sm(U(0.5, 0.5), U(0.2, 0.2), True, True, "rev")["mark"] == RR.TRUE
    ok &= sm(U(0.5, 0.5), U(0.2, 0.2), False, True, "rev", ("R-TF", "PT-C"))["mark"] == RR.NOTREAD
    ok &= sm(U(0.5, 0.3), U(0.2, 0.2), True, True, "rev")["mark"] == RR.UNDET                 # N 0.2 -> threshold 0.4 > 0.1
    ok &= sm(U(0.24, 0.24), U(0.2, 0.2), True, True, "rev")["mark"] == RR.FALSE
    r = sm(U(0.0, 0.0), U(0.3, 0.3), True, True, "rev")
    ok &= r["mark"] == RR.FALSE and r.get("reverse") == "rev"
    ok &= sm({0: 0.5}, U(0.2, 0.2), True, True, "rev")["mark"] == RR.UNDET
    ok &= abs(sm(U(0.6, 0.5), U(0.2, 0.25), True, True, "r")["threshold"] - 0.2) < 1e-12
    check("5a. split_mark: 읽지 않음, 참, 가를 수 없음 (2N), 거짓, reverse sentence, missing seed, threshold max(0.15, 2N)", ok)
    import lc6p_report as L6
    base = TD / "rep"
    lc6, runs = base / "lc6", base / "runs"
    st0 = lc6 / "stage0"
    st0.mkdir(parents=True)
    counts = np.load(P.COUNTS, allow_pickle=False)
    L = P.L
    real = {k: np.asarray(counts[f"px/{k}"], np.float64) for k in L.SETS}
    rng = np.random.default_rng(0)
    np.savez(st0 / "vread.npz", **{f"px_pair/{k}": real[k] for k in L.SETS})
    json.dump({"sets": {k: {"in_band": {"D0": True, "D1": True, "pair": True}} for k in L.SETS}}, open(st0 / "vread.json", "w"))
    json.dump({"V-ref": {"G1_all": True, "G2_all": True, "G3_all": True}}, open(st0 / "stage0.json", "w"))
    np.savez(st0 / "dino_c4.npz", x=np.zeros(1))
    json.dump({}, open(st0 / "dino_c4.json", "w"))
    copy = {}
    for k in L.SETS:
        c = np.full((len(real[k]), 13), np.nan)
        c[:, 1:] = 0.5 + rng.random((len(real[k]), 12))
        copy[k] = c

    def fake(path):
        e = {}
        for key in L.SETS:
            n = len(real[key])
            z1 = 0.5 * copy[key]
            z1[:, :4] = np.nan
            px = real[key].copy()
            px[:, :4] = np.nan
            e.update({f"z1/{key}": z1, f"z1/copy/{key}": copy[key], f"px/roll/{key}": px, f"px/one/{key}": px,
                      f"roll_mean/{key}": np.zeros((n, 1), np.float32), f"one_mean/{key}": np.zeros((n, 1), np.float32)})
        np.savez(path, meta=np.array(json.dumps({"device": "made up", "weights_sha256": "x", "max_eps": 0})), **e)
    for d_, arms in ((lc6 / "eval", ("PTC",)), (runs / "eval", ("PTTF", "PTTFQ"))):
        d_.mkdir(parents=True)
        for arm in arms:
            for sd in (0, 1):
                for k in range(26, 31):
                    fake(d_ / f"{arm}_s{sd}_e{k}.npz")
    per0 = {}
    for k in range(26, 31):
        for sd in (0, 1):
            lab = L6.LA.label_of("PTC", sd, k)
            per0[(sd, k)] = (L6.dec_parts(dict(np.load(lc6 / "eval" / f"PTC_s{sd}_e{k}.npz")), dict(np.load(st0 / "vread.npz")), dict(counts), lab), lab)
    L6.S0.rows = lambda *a, **k: (per0, None, None, None)
    args = ["--lc6", str(lc6), "--runs", str(runs)]
    RR.main(args + ["--out", str(base / "o1")])
    j = json.load(open(base / "o1" / "rs_values.json"))
    ok = j["marks"]["H-loss (0.10x u_edge)"]["mark"] == RR.FALSE and j["marks"]["H-p (0.10x u_edge)"]["mark"] == RR.FALSE
    ok &= all(abs(v) < 1e-12 for v in j["marks"]["H-loss (0.10x u_edge)"]["D"].values()) and j["arms"]["R-TF"]["counts"]["passes"] is True
    ok &= "H-loss (4.2x u_rel) 서술" in j["marks"] and j["narrative"]["R-TF-q a010 class = all9-lr's"] is True
    (runs / "stage1").mkdir(parents=True)
    json.dump({"diverged": [{"arm": "PT-TF", "seed": 1}]}, open(runs / "stage1" / "run_status_seed1.json", "w"))
    for k in range(26, 31):
        os.remove(runs / "eval" / f"PTTF_s1_e{k}.npz")
    RR.main(args + ["--out", str(base / "o2")])
    j2 = json.load(open(base / "o2" / "rs_values.json"))
    ok &= j2["marks"]["H-loss (0.10x u_edge)"]["mark"] == RR.NOTREAD and j2["marks"]["H-p (0.10x u_edge)"]["mark"] == RR.NOTREAD
    os.remove(runs / "eval" / "PTTFQ_s0_e27.npz")
    try:
        RR.main(args + ["--out", str(base / "o3")])
        ok &= False
    except SystemExit as e:
        ok &= "missing" in str(e)
    try:
        RR.main(args + ["--out", str(base / "o1")])
        ok &= False
    except SystemExit as e:
        ok &= "never overwritten" in str(e)
    check("5b. report end to end: equal arms -> D 0 -> 거짓; R-TF seed 1 diverged -> 읽지 않음; a missing file stops; no overwrite", ok,
          "" if ok else json.dumps({k: v.get("mark") for k, v in j["marks"].items()}, ensure_ascii=False))


def t6_gpu():
    if not torch.cuda.is_available():
        print("skip 6: no GPU visible (Hardware: run again with CUDA_VISIBLE_DEVICES=<card>)", flush=True)
        return
    import rs_eval as RE
    ok = True
    for arm in ("TF", "TFQ"):
        out = TD / f"gpu_{arm}"
        RS.main(["train", "--kind", "PT", "--arm", arm, "--seed", "0", "--batch", "2", "--clip", "13", "--steps", "3", "--ckpt_steps", "3", "--out", str(out),
                 "--device", "cuda", "--workers", "0", "--log_every", "1", "--val_every", "0", "--val_batches", "1", "--save_every", "0"])
        lg = [json.loads(l) for l in open(out / "log.jsonl") if '"train"' in l]
        ok &= (out / "TRAIN_DONE").exists() and all(np.isfinite(r["loss"]) for r in lg)
        w = torch.load(out / "weights_step3.pt", map_location="cpu", weights_only=True)
        r = TD / "gpurun" / f"PT{arm}_s0"
        r.mkdir(parents=True)
        shutil.copy(out / "config.json", r / "config.json")
        torch.save(w, r / "weights_step61170.pt")
        RE.main(["--run", str(r), "--step", "61170", "--device", "cuda", "--workers", "0", "--bs", "2", "--max_eps", "2", "--out", str(TD / f"gpu_ev_{arm}.npz")])
        e = np.load(TD / f"gpu_ev_{arm}.npz")
        ok &= np.isfinite(e["z1/nine/ind"][:, 4:]).all() and np.isfinite(e["px/roll/ln1/a010"][:, 4:]).all()
    check("6. GPU: R-TF and R-TF-q train 3 steps and rs_eval runs on the card (finite)", ok)


def main():
    try:
        for t in (t1_models, t2_loss, t3_train, t4_eval, t5_report, t6_gpu):
            if os.environ.get("RS_ONLY") and t.__name__ not in os.environ["RS_ONLY"].split(","):
                continue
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
