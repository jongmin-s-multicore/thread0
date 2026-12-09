"""PT-C mechanism: evaluation, version 4: the rows LG and F2c, LG's |U| record, and E2 (design results/lab/design/20261208_ptc_mechanism/design.md 4.3, 13.1,
34, 36, 37, 54; H-pview design 12; Lab, Designer, Engineer 2026-12-08; Coder). dino_wm env, cwd = thread0-clothsize, GPU (RTX 3090 Ti for the verdict).

Version 3 (pm_eval_v3.py over v2 and v1, passed) is imported unchanged; every command of it stays (eval, vframe, vframe_eye, vsample, vsample_c, vcheck,
eye_read, eye_template, collect). Added:
  rows     LG (pm_lg.setup) and F2c (pm_f2c.setup) join pm_eval's ROWS for eval, vframe and vframe_eye. For F2c, before its module is imported (its C_FILE
           and devices() are read at import and at the force): PM_F2C_DEVICES = the run's config.json "devices"; PM_F2C_C_FILE = this machine's
           runs/ptc_mech/f2c_s0/c.json, whose sha256 must equal the config's c_file.sha256 (else the command stops: pm_f2c would build with c = 1).
  unorm    (GPU or CPU) LG's mass factor U (design 36, Designer): on the 100 sample frames of V-spd (the first 100 mid4 training clips, frame 3 and its
           action) x 196 tokens, the median of ||U_i||_F (384 x r) and the median of |U_ij| over every entry; --init: the initial weights of seed 0 at the
           run's r. r = 0: "U 없음". -> runs/ptc_mech/lg_s0/u_norm_e<26..30>.json, u_norm_init.json
  e2       (GPU) E2 (4.3, 13.1) of C mid4 seed k at one checkpoint, variant swap ((가): the rollout's starting p from the real frames 0-3 replaced by the p of
           the same row of nine/ind, from its real frames 0-3; later p from the model) or shuffle ((나): before every one of the nine steps, the p of every
           episode permuted over the 196 tokens with one permutation per step, default_rng(0) per set, drawn in step order). lc6p_eval (passed) runs
           after m4_train.swap with its own arguments on the sets nine/a200, nine/a248, pr420/a420 only (its lc_common view); its run_batch is wrapped:
           the batches come in lc6p_eval's order (set by set, rows 0.., --bs), each batch's frames 0-3 are checked equal to the set's (bit for bit), the
           rollout is redone with the change, the one step is lc6p_eval's. Layout of lc6p_eval's file (px/roll/<set>, px/one, z1, roll_mean, ...).
           -> runs/ptc_mech/e2/C_s<k>_<swap|shuffle>_e<K>.npz (its "meta" json gains pair_sha256, pair, e2_variant, e2_permutations_sha256: Analyst)
              and .e2.json (the same with the code's sha256)
  lnp      (CPU) design 54 / H-pview 12: for one E2 file and its pair (runs/cloth_mid4/eval/PTC_s<k>_e<K>.npz, the unchanged C at the same checkpoint and
           episodes), ln of the sum over episodes and steps 4..12 of the decoded cloth pixels: per set the changed rollout and C, and C at nine/ind;
           per episode the sums are in the npz files -> <E2 file>.lnp.json
usage (cwd thread0-clothsize, env sourced):
  python results/ptc_mech/pm_eval_v4.py eval --row F2c --run train_runs/ptc_mech/F2c_s0 --step 61170 --out runs/ptc_mech/eval/F2c_s0_e30.npz
  python results/ptc_mech/pm_eval_v4.py unorm --run train_runs/ptc_mech/LG_s0 --step 61170 --out runs/ptc_mech/lg_s0/u_norm_e30.json
  python results/ptc_mech/pm_eval_v4.py e2 --variant swap --seed 0 --step 61170 --out runs/ptc_mech/e2/C_s0_swap_e30.npz
  CUDA_VISIBLE_DEVICES= python results/ptc_mech/pm_eval_v4.py lnp --e2 runs/ptc_mech/e2/C_s0_swap_e30.npz
"""
import argparse
import hashlib
import json
import os
import sys
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pm_eval_v3 as V3  # noqa: E402

V1 = V3.V1
ROOT = V1.ROOT
V1.ROWS.update({"LG": "pm_lg", "F2c": "pm_f2c"})
C_REF = ROOT / "runs" / "ptc_mech" / "f2c_s0" / "c.json"
E2_SETS = ("nine/a200", "nine/a248", "pr420/a420")
STEPS = list(range(4, 13))
KS = V1.KS


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def write_json(p, obj):
    p = Path(p)
    if p.exists():
        raise SystemExit(f"{p} exists: never overwritten")
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    os.replace(tmp, p)


def prep_f2c(run):
    """F2c's environment from its run: devices and c.json (checked against the config's record)"""
    cfg = json.load(open(Path(run) / "config.json"))
    want = (cfg.get("c_file") or {}).get("sha256")
    if not C_REF.exists() or want is None or sha256(C_REF) != want:
        raise SystemExit(f"F2c: {C_REF} missing or its sha256 differs from the config's c_file record ({want}); not evaluated")
    os.environ["PM_F2C_DEVICES"] = ",".join(str(int(d)) for d in cfg["devices"])
    os.environ["PM_F2C_C_FILE"] = str(C_REF)


# ------------------------------------------------------------------------------------------------ LG's |U|
def cmd_unorm(a):
    import pm_lg as LGm
    P, LT = LGm.setup()
    torch, _, M, DM = LGm.modules()
    dev = torch.device(a.device)
    if a.init:
        cfg = json.load(open(Path(a.run) / "config.json"))
        m = LGm.build("PT", LGm.ROW, 0, r=cfg["r"])
        label, r = f"initial weights of seed 0, r {cfg['r']}", cfg["r"]
    else:
        run = Path(a.run)
        cfg = json.load(open(run / "config.json"))
        m = LGm.build("PT", LGm.ROW, None, r=cfg["r"])
        m.load_state_dict(torch.load(run / f"weights_step{a.step}.pt", map_location="cpu", weights_only=True), strict=True)
        label, r = f"{run.name} step {a.step}", cfg["r"]
    rec = {"what": "LG |U| (design 36, Designer): median ||U_i||_F and median |U_ij| on the V-spd sample frames", "of": label, "r": r}
    if r == 0:
        rec.update(U="U 없음")
        write_json(a.out, rec)
        print(f"{a.out}: U 없음", flush=True)
        return 0
    m = m.to(dev).eval()
    ds = LT.Clips(13)
    tr, _ = LT.C.split_clips(len(ds), 0)
    st = LT.Standardize("PT", dev)
    H, pr = m.predictor.flow.H_net, m.predictor
    fro, ent = [], []
    idx = tr[: a.frames]
    with torch.no_grad():
        for s in range(0, len(idx), a.bs):
            batch = torch.utils.data.default_collate([ds[i] for i in idx[s: s + a.bs]])
            x, act = LT.prepare(batch, dev, st)
            B = x.shape[0]
            q = x[:, 3].reshape(B, -1)
            u = m.action_encoder(act[:, 3:4]).reshape(B, -1)
            _, h = DM.v_and_core(H, q, u)
            _, U = LGm.mass(pr, h)
            U = U.double()
            fro.append(torch.linalg.norm(U, dim=(-2, -1)).reshape(-1).cpu())
            ent.append(U.abs().reshape(-1).float().cpu())
    fro, ent = torch.cat(fro), torch.cat(ent)
    rec.update(frames=len(idx), tokens_per_frame=196, median_U_fro=float(fro.median()), median_abs_U_entry=float(ent.median()),
               entries=int(ent.numel()), sample="the first 100 mid4 training clips (split_clips(len, 0)), frame 3 and its action (as V-spd)",
               device=str(dev), code_sha256={"pm_eval_v4.py": sha256(__file__), "pm_lg.py": sha256(LGm.__file__)})
    write_json(a.out, rec)
    print(f"{a.out}: written", flush=True)
    return 0


# ------------------------------------------------------------------------------------------------ E2
def cmd_e2(a):
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    sys.path.insert(0, str(ROOT / "results" / "cloth_mid4"))
    import m4_train as MT
    MT.swap()
    import lc6p_eval as E
    P, torch, LE = E.P, E.torch, E.LE
    L0 = P.L
    P.L = types.SimpleNamespace(**{k: getattr(L0, k) for k in dir(L0) if not k.startswith("__")})
    P.L.SETS = {k: L0.SETS[k] for k in E2_SETS}
    run = ROOT / "train_runs" / "cloth_mid4" / f"PTC_s{a.seed}"
    pair = ROOT / "runs" / "cloth_mid4" / "eval" / f"PTC_s{a.seed}_e{ {v: k for k, v in KS.items()}[a.step] }.npz"
    ev = json.load(open(P.EVTOK / "index.json"))
    n_of = {k: (min(a.max_eps, len(ev["sets"][k]["names"])) if a.max_eps else len(ev["sets"][k]["names"])) for k in E2_SETS}
    queue = [(k, s, min(n_of[k], s + a.bs)) for k in E2_SETS for s in range(0, n_of[k], a.bs)]
    perms = {}
    for k in E2_SETS:
        rng = np.random.default_rng(0)
        perms[k] = [rng.permutation(196) for _ in STEPS]
    cache = {}
    st_box = {}
    base_rb = E.run_batch

    def tokens(key, s, e, dev):
        st = st_box.setdefault("st", E.TR.Standardize("PT", dev))
        f = np.load(P.EVTOK / ev["sets"][key]["file"], mmap_mode="r")
        tok = torch.from_numpy(np.ascontiguousarray(f[s:e][:, P.L.RAW5])).to(dev)
        x = st(tok)
        return x.reshape(x.shape[0], 13, -1)

    def run_batch(model, Z, A):
        key, s, e = queue.pop(0)
        dev = Z.device
        want = tokens(key, s, e, dev)
        if not torch.equal(Z[:, :4], want[:, :4]):
            raise SystemExit(f"E2: the batch order differs from lc6p_eval's ({key} rows {s}-{e})")
        roll0, one = base_rb(model, Z, A)
        d = Z.shape[-1]
        q = Z[:, 3].float()
        if a.variant == "swap":
            ind = tokens("nine/ind", s, e, dev)
            p = LE.p_causal_last(ind[:, :4].float())
        else:
            p = LE.p_causal_last(Z[:, :4].float())
        out = []
        with torch.no_grad():
            for j in range(len(STEPS)):
                if a.variant == "shuffle":
                    pi = torch.as_tensor(perms[key][j], device=dev)
                    p = p.reshape(p.shape[0], 196, -1)[:, pi].reshape(p.shape[0], d)
                o = model.predictor(torch.cat([q, p], -1).unsqueeze(1), A[:, 3 + j: 4 + j], None)[:, 0]
                q, p = o[:, :d], o[:, d:]
                out.append(q)
        roll = torch.stack(out, 1).to(roll0.dtype)
        if a.variant == "none" and not torch.equal(roll, roll0):
            raise SystemExit("E2 (none): the redone rollout differs from lc6p_eval's")
        return roll, one
    E.run_batch = run_batch
    argv = ["--run", str(run), "--step", str(a.step), "--out", str(out), "--device", a.device, "--bs", str(a.bs)] + (["--max_eps", str(a.max_eps)] if a.max_eps else [])
    rc = E.main(argv)
    if queue:
        raise SystemExit(f"E2: {len(queue)} batches were not seen; the order differs from lc6p_eval's")
    side = {"what": "E2 (design 4.3, 13.1, 54)", "variant": a.variant, "seed": a.seed, "step": a.step, "sets": list(E2_SETS),
            "swap_source": "nine/ind, the same row, p_causal_last of its real frames 0-3" if a.variant == "swap" else None,
            "permutations": ("default_rng(0) per set, one permutation of the 196 tokens per step 4..12, applied to p before the step" if a.variant == "shuffle" else None),
            "permutations_sha256": {k: hashlib.sha256(np.stack(v).astype(np.int64).tobytes()).hexdigest() for k, v in perms.items()} if a.variant == "shuffle" else None,
            "pair": str(pair), "pair_sha256": sha256(pair) if pair.exists() else None, "run": str(run),
            "code_sha256": {"pm_eval_v4.py": sha256(__file__), "lc6p_eval.py": sha256(E.__file__)}}
    write_json(str(out).replace(".npz", ".e2.json"), side)
    z = dict(np.load(out, allow_pickle=False))
    meta = json.loads(str(z["meta"])) if "meta" in z else {}
    meta.update(pair_sha256=side["pair_sha256"], pair=side["pair"], e2_variant=a.variant, e2_permutations_sha256=side["permutations_sha256"])
    z["meta"] = np.array(json.dumps(meta))
    tmp = str(out) + ".tmp.npz"
    np.savez(tmp, **z)
    os.replace(tmp, out)
    return rc


def cmd_lnp(a):
    f = Path(a.e2)
    side = json.load(open(str(f).replace(".npz", ".e2.json")))
    pair = Path(side["pair"])
    z, c = np.load(f), np.load(pair)
    rec = {"what": "ln sum px (design 54, H-pview 12): sum over episodes and steps 4..12 of the decoded cloth pixels", "e2": str(f), "pair": str(pair),
           "e2_sha256": sha256(f), "pair_sha256": sha256(pair), "sets": {}}
    for k in E2_SETS:
        x = np.asarray(z[f"px/roll/{k}"], np.float64)
        n = x.shape[0]
        y = np.asarray(c[f"px/roll/{k}"], np.float64)[:n]
        rec["sets"][k] = {"episodes": n, "ln_sum_px_changed": float(np.log(x[:, STEPS].sum())), "ln_sum_px_C": float(np.log(y[:, STEPS].sum()))}
    n = np.asarray(z[f"px/roll/{E2_SETS[0]}"]).shape[0]
    rec["ln_sum_px_C_ind"] = float(np.log(np.asarray(c["px/roll/nine/ind"], np.float64)[:n][:, STEPS].sum()))
    write_json(str(f).replace(".npz", ".lnp.json"), rec)
    print(f"{f}: lnp written", flush=True)
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd = argv[0] if argv else ""
    if cmd == "unorm":
        ap = argparse.ArgumentParser(prog="pm_eval_v4.py unorm")
        ap.add_argument("--run", required=True)
        ap.add_argument("--step", type=int, default=0)
        ap.add_argument("--init", action="store_true")
        ap.add_argument("--frames", type=int, default=100)
        ap.add_argument("--bs", type=int, default=10)
        ap.add_argument("--device", default="cuda")
        ap.add_argument("--out", required=True)
        return cmd_unorm(ap.parse_args(argv[1:]))
    if cmd == "e2":
        ap = argparse.ArgumentParser(prog="pm_eval_v4.py e2")
        ap.add_argument("--variant", required=True, choices=("swap", "shuffle", "none"), help="none: tests only, no change (must equal lc6p_eval's rollout)")
        ap.add_argument("--seed", type=int, required=True)
        ap.add_argument("--step", type=int, required=True, choices=sorted(KS.values()))
        ap.add_argument("--out", required=True)
        ap.add_argument("--device", default="cuda")
        ap.add_argument("--bs", type=int, default=20)
        ap.add_argument("--max_eps", type=int, default=0)
        return cmd_e2(ap.parse_args(argv[1:]))
    if cmd == "lnp":
        ap = argparse.ArgumentParser(prog="pm_eval_v4.py lnp")
        ap.add_argument("--e2", required=True)
        return cmd_lnp(ap.parse_args(argv[1:]))
    if cmd in ("eval", "vframe", "vframe_eye") and "--row" in argv and argv[argv.index("--row") + 1] == "F2c":
        prep_f2c(argv[argv.index("--run") + 1])
    return V3.main(argv)


if __name__ == "__main__":
    sys.exit(main())
