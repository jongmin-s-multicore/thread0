"""LDR on frozen DINOv2: the PhyWorld evaluation of D2, D2-TF and D1 (design results/lab/design/20261208_ldr_dinov2/design.md 3.1-3.3, 4.1, 9; Lab 2026-12-08;
Coder2). dino_wm env, GPU (CPU for tests), PW-patch's paths (pw_common: PW_ROOT, PW_STORE, PW_DATA, PW_RUNS, PW_DEC, PW_DINO, LH_ROOT, TORCH_HOME).

PW-patch's passed evaluation (pw_eval_v2.py) is run with its own arguments, readings, probe and file layout; only the model, the two predictions and the file
labels are replaced (PW-patch's PT-C used the same code):
  model    ldr_d2.py (D2, D2TF: D2Model with width and kappa_0 from the units file whose sha256 the run's config records) or ldr_d1.py (D1), strict weights
  predict  one step of frame t = 4..13 from the real frames t-3, t-2, t-1; rollout from the real frames 1, 2, 3 to frames 4..13 (k = 10 is frame 13)
             D2 / D2TF: ldr_d2.rollout / one_step (no action)
             D1: s = head(q); rollout_s of s, each state drawn by D1's decoder with q_ref = frame 3, s_ref = s_3; one step: the state step from t-3..t-1,
                 decoded with q_ref = frame t-1, s_ref = s_{t-1}
  labels   D2_s<S>, D2TF_s<S>, D1_s<S> (the Analyst's ldr_read_v5 names): <out>/<label>_e26..30_{dec,probe,e1,video}.npz
No LDR public code is imported or run (D2 and D1 are the passed re-implementations; V-code is ldr_vcode.py's).
D1's checks (4.1), at step 61,170, written as <runs>/D1_s<S>_{vkp,vdec}.json with "passed":
  vkp   the cross-fit probe (readout_cf, PW's, fit on training videos) reads the ball from s of the real frames; report_lehami.gate of those real readings:
        G1 (fast mean >= 4.7, slope >= 0.7) and ID (2.30-2.70, slope >= 0.8), both on the real frames (the one-step slot holds the real readings)
  vdec  the real frames' s drawn by D1's decoder (the AE path, q_ref = frame 3) read by the measurement decoder: G1 (fast mean >= 4.7, slope >= 0.7) on those
        frames (they sit in the recon slot of the parabola file; frames 0-3 hold the real frames' encoder-decoder readings)
usage: python results/ldr_dinov2/ldr_pw_eval.py eval --run <train_runs>/D2_s2 --out <runs>/eval
       python results/ldr_dinov2/ldr_pw_eval.py vkp --run <train_runs>/D1_s2 --out <runs>/D1_s2_vkp.json
       python results/ldr_dinov2/ldr_pw_eval.py vdec --run <train_runs>/D1_s2 --out <runs>/D1_s2_vdec.json
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("PW_ROOT") or os.environ.get("DINO_WORK") or HERE.parents[1])
PWC = Path(os.environ.get("PO_PW_CODE") or HERE.parent / "pw_patch")
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PWC))
ROWS = ("D2", "D2TF", "D1")
STEP = 61170


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def label(cfg, k):
    return f"{cfg['arm']}_s{cfg['seed']}_e{k}"


def build(cfg):
    """the run's model (weights are loaded by the caller, strictly)"""
    arm = cfg["arm"]
    assert arm in ROWS and cfg["kind"] == "PT", f"not an LDR PhyWorld row: {arm}"
    if arm == "D1":
        import ldr_d1 as D1
        D1.modules()
        return D1.build("PT", "D1", None)
    import ldr_d2 as D2
    D2.modules()
    units = cfg["ldr"]["units"]
    if sha256(D2.UNITS) != units["sha256"]:
        raise SystemExit(f"{D2.UNITS}: not the units file of the run (sha256 differs from config.json)")
    return D2.build("PT", arm, None)


def predict_d2(model, q, torch):
    import ldr_d2 as D2
    B, T = q.shape[:2]
    act = torch.zeros(B, T, 1, device=q.device)
    roll = D2.rollout(model, q, act, 4, T - 4)[0]
    one = torch.stack([D2.one_step(model, q, act, t) for t in range(4, T)], 1)
    return one, roll


def predict_d1(model, q, torch):
    import ldr_d1 as D1
    import ldr_d2 as D2
    T = q.shape[1]
    S = model.state(q)
    shat = D1.rollout_s(model, S, 4, T - 4)[0]
    roll = torch.stack([model.decode(q[:, 3], S[:, 3], shat[:, k]) for k in range(T - 4)], 1)
    one = []
    for t in range(4, T):
        s, v, a0r = D2.start_state(S, t)
        s1 = model.step(s, v, D2.gate(a0r, model.kappa()))[0]
        one.append(model.decode(q[:, t - 1], S[:, t - 1], s1))
    return torch.stack(one, 1), roll


def predict(model, Z, dev, bs):
    """Z (N, 14, 196 x 384) standardized real latents (CPU) -> one step (N, 14, D) (NaN before 4) and rollout (N, 14, D) (frames 0-3 real)"""
    import torch
    N, T, D = Z.shape
    one = torch.full((N, T, D), float("nan"))
    roll = Z.clone()
    f = predict_d1 if getattr(model, "mode", None) == "d1" else predict_d2
    with torch.no_grad():
        for s in range(0, N, bs):
            q = Z[s:s + bs].reshape(-1, T, 196, D // 196).to(dev).float()
            o, r = f(model, q, torch)
            one[s:s + bs, 4:] = o.reshape(o.shape[0], T - 4, D).cpu()
            roll[s:s + bs, 4:] = r.reshape(r.shape[0], T - 4, D).cpu()
    return one, roll


def cmd_eval(a, rest):
    import pw_eval_v2 as EV
    cfg = json.load(open(Path(a.run) / "config.json"))
    assert cfg["arm"] in ROWS
    EV.predict = predict
    M0 = EV.M

    class Models:
        N_PATCH = getattr(M0, "N_PATCH", None)

        @staticmethod
        def build(kind, arm, seed):
            return build(cfg)
    EV.M = Models

    def label_of(c, step):
        k = {v: k for k, v in EV.KS.items()}[step]
        return label(c, k), k
    EV.label_of = label_of
    return EV.main(["--run", a.run, "--out", a.out] + rest)


def load_model(run, dev):
    import torch
    cfg = json.load(open(Path(run) / "config.json"))
    model = build(cfg)
    w = Path(run) / f"weights_step{STEP}.pt"
    model.load_state_dict(torch.load(w, map_location="cpu", weights_only=True), strict=True)
    return model.to(dev).eval(), cfg, w


def fresh(p):
    p = Path(p)
    if p.exists():
        raise SystemExit(f"{p} exists: never overwritten")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def write(path, rec):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(rec, indent=1, ensure_ascii=False) + "\n")
    os.replace(tmp, path)
    print(f"{path}: passed {rec['passed']}", flush=True)
    return 0


def states_of(model, tok, st, dev, bs=4):
    """tokens (n, T, 196, 384) memmap rows -> head states (n, T, 48) float32 CPU"""
    import torch
    out = []
    with torch.no_grad():
        for s in range(0, len(tok), bs):
            x = torch.from_numpy(np.ascontiguousarray(tok[s:s + bs])).to(dev)
            q = (x.float() - st.mu) / st.sd
            out.append(model.state(q).float().cpu())
    return torch.cat(out)


def cmd_vkp(a):
    import torch
    import pw_common as P
    import pw_train as TR
    torch.set_grad_enabled(False)
    out = fresh(a.out)
    dev = torch.device(a.device)
    model, cfg, w = load_model(a.run, dev)
    assert cfg["arm"] == "D1"
    PH = P.phy()
    EP, RC, RL = PH["EP"], PH["RC"], PH["RL"]
    st = TR.Standardize("PT", dev)
    tokens = {"train": np.load(P.STORE / "train_tokens.npy", mmap_mode="r"), "eval": np.load(P.STORE / "eval_tokens.npy", mmap_mode="r")}

    def embed(h5_path, ids):
        src = tokens["train" if "train" in Path(h5_path).name else "eval"]
        ids = np.asarray(ids)
        return torch.cat([states_of(model, src[ids[s:s + 32]], st, dev) for s in range(0, len(ids), 32)])

    log = lambda m: print(m, flush=True)  # noqa: E731
    n = a.max_videos or len(np.load(P.h5("eval").with_suffix(".npz"))["params"])
    fixed = embed(str(P.h5("eval")), np.arange(n)).numpy()
    old = EP.onestep, EP.rollout
    EP.onestep = lambda model_, E, dev_, bs=0: torch.from_numpy(fixed)
    EP.rollout = lambda model_, E, dev_, bs=0: torch.from_numpy(fixed)
    try:
        res, check = EP.run_eval(None, embed, dev, log, a.fit_videos, n, str(P.h5("train")), str(P.h5("eval")), keep_fit=True)
    finally:
        EP.onestep, EP.rollout = old
    old_k = RC.KINDS
    RC.KINDS = ("real", "lin_one", "lin_roll")
    try:
        cf, fold, check_cf = RC.cross_fit(res, res["emb_fit"], dev, log)
    finally:
        RC.KINDS = old_k
    L = {"params": res["params"], "positions": res["positions"]}
    for q in ("xy_cf", "r_cf"):
        for k in ("real", "onestep", "rollout"):
            L[f"{q}_{k}"] = cf[f"{q}_real"]
    A = RL.make_arrays(L, EP.inside(res["params"], res["positions"]))
    s = RL.summarize(A, A, k10=13)
    g = RL.gate(s)
    rec = {"check": "V-kp (design 4.1): the probe reads the ball from D1's state of the real frames", "run": str(Path(a.run).resolve()),
           "weights_sha256": sha256(w), "fit_videos": int(len(res["fit_videos"])), "eval_videos": int(n), "fast": s["fast"], "ID": s["ID"], "gate": g,
           "probe_check": check, "cross_fit_check": check_cf, "code_sha256": sha256(__file__), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "passed": bool(g["passed"])}
    return write(out, rec)


def cmd_vdec(a):
    import torch
    import pw_common as P
    import pw_train as TR
    torch.set_grad_enabled(False)
    out = fresh(a.out)
    dev = torch.device(a.device)
    model, cfg, w = load_model(a.run, dev)
    assert cfg["arm"] == "D1"
    PH = P.phy()
    MR, RL = PH["MR"], PH["RL"]
    st = TR.Standardize("PT", dev)
    rr = np.load(P.RUNS / "stage0" / "real_recon.npz")
    n = a.max_videos or len(rr["params"])
    src = np.load(P.STORE / "eval_tokens.npy", mmap_mode="r")
    dec, drec = P.load_decoder(dev)
    T = 14
    so = np.full((n,) + rr["stats_recon"].shape[1:], np.nan, np.float32)
    so[:, :4] = rr["stats_recon"][:n, :4]
    for s0 in range(0, n, a.bs):
        x = torch.from_numpy(np.ascontiguousarray(src[s0:s0 + a.bs, :T])).to(dev)
        q = (x.float() - st.mu) / st.sd
        S = model.state(q)
        ae = torch.stack([model.decode(q[:, 3], S[:, 3], S[:, t]) for t in range(4, T)], 1)
        tok = (ae * st.sd + st.mu).float()
        b = tok.shape[0]
        so[s0:s0 + b, 4:T] = P.ball_stats_of_tokens(dec, tok.reshape(-1, 196, 384), dev).reshape(b, T - 4, 8)
    npz = out.with_name(out.stem + "_stats.npz")
    P.parabola_npz(npz, rr["params"][:n], rr["positions"][:n], {"real": rr["stats_real"][:n], "recon": so, "onestep": so, "rollout": so})
    A = MR.analyse(npz)
    s = RL.summarize(A, A, k10=13)
    g = RL.gate(s)
    rec = {"check": "V-dec (design 4.1): D1's decoder draws the real frames' states and the measurement decoder reads them", "run": str(Path(a.run).resolve()),
           "weights_sha256": sha256(w), "eval_videos": int(n), "fast": s["fast"], "G1": g["real_frame_readout"], "decoder": drec, "stats_npz": str(npz),
           "code_sha256": sha256(__file__), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "passed": bool(g["real_frame_readout"])}
    return write(out, rec)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eval")
    e.add_argument("--run", required=True)
    e.add_argument("--out", required=True)
    for name in ("vkp", "vdec"):
        p = sub.add_parser(name)
        p.add_argument("--run", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--device", default="cuda")
        p.add_argument("--max_videos", type=int, default=0)
        p.add_argument("--fit_videos", type=int, default=3000)
        p.add_argument("--bs", type=int, default=8)
    a, rest = ap.parse_known_args(argv)
    if a.cmd == "eval":
        return cmd_eval(a, rest)
    if rest:
        raise SystemExit(f"unknown arguments {rest}")
    return {"vkp": cmd_vkp, "vdec": cmd_vdec}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
