"""cloth mid4 follow-up, Part 2: training of the row M and its checks (design results/lab/design/20261207_cloth_mid4_followup/design.md, 5.1, 8, 13.2, 13.3;
Lab 2026-12-07; Coder). dino_wm env, GPU (CPU for tests).

The training is lc6p_train's (passed, unchanged) on the mid4 inputs (m4_train.swap, passed, unchanged), with two names of the imported modules pointed at M
before lc6p_train.main runs: lc6p_models.build -> m4_mmodel.build (arm "M") and lh_common.lehami_loss -> m4_mmodel.m_loss. Everything else is C's: the clip list
and its split, the sampler and its seed (V-order), clips of 13, batch 8, 61,170 steps, AdamW lr 5e-5 on every parameter, wd 1e-3, warm-up 611 then cosine,
gradient norm 1, fp32, the checkpoint steps, the log, the non-finite stop. The command given to lc6p_train is C's with --arm M:
  train --kind PT --arm M --seed S --batch 8 --clip 13 --out train_runs/cloth_mid4/M_s<S> [--resume]
Commands:
  train    the training; before it, <out>/mid4_inputs.json (m4_train.inputs_record, as m4_train.main writes it) and <out>/m_inputs.json (the sha256 of this file,
           m4_mmodel.py, vit.py, proprio.py; the parameter count; the clip numbers of the first three batches (V-order))
  bench    lc6p_train.bench with kind PT and arm M (AGENTS.md 3.4: real, one-batch, loader-only speeds; peak memory; throwaway weights)
  info     the parameter count of M and of B's parts (predictor, action and proprio encoders of the mid4 s1 epoch 15 checkpoint) and the proprio B received
  vway     V-way-M: the M run's config.json against the C run of the same seed: only arm, parameters, shared_tensors_sha256, started_utc, device, host may
           differ; mid4_inputs.json only utc; the first three batches (m_inputs.json) equal C's sampler's (V-order). Exit 0 / 3 / 2 (not run).
  vform    V-form-M (13.3): B = DINO-WM mid4 s1 epoch 15 (cloth_size_eval.load_model); nine/ind rows 0-7 and nine/a248 rows 0-3, frames as lc6p_dino_eval
           (eval_acwm_phys.Episode, model frames raw 0, 5, .., 60, actions of 30 dims with the ind_train statistics); one step of frame 4 from the real frame 3
           and of frame 8 from the real frame 7: B's path cloth_size_eval.ahead (VWorldModel.rollout) against MModel.step with B's weights and no
           standardization; max over episodes and steps of ||z_M - z_B|| / ||z_B|| (196 x 384 visual tokens) <= 1e-5; the parameter counts equal.
  vloss    V-loss-M on one batch of the training clips (seed-0 initial weights): m_loss's frame-4 term is bit equal to the teacher-forcing one step from the real
           frame 3; the frame-5 term equals the step from the frame-4 prediction (self-fed) and not the one from the real frame 4. Exit 0 / 3.
usage (cwd thread0-clothsize, env sourced):
  python results/cloth_mid4/m4_mtrain.py train --seed 0 [--resume]
  python results/cloth_mid4/m4_mtrain.py bench --batch 8 --clip 13 --steps 500 --out runs/cloth_mid4/mtrain_s0/bench.json
  python results/cloth_mid4/m4_mtrain.py vway --run train_runs/cloth_mid4/M_s0 --out runs/cloth_mid4/mtrain_s0/v_way.json
  python results/cloth_mid4/m4_mtrain.py vform --out runs/cloth_mid4/mtrain_checks/v_form.json [--device cuda]
  python results/cloth_mid4/m4_mtrain.py vloss --out runs/cloth_mid4/mtrain_checks/v_loss.json [--device cpu]
  python results/cloth_mid4/m4_mtrain.py info --out runs/cloth_mid4/mtrain_checks/info.json
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m4_train as MT  # noqa: E402

ROOT = MT.ROOT
TRAIN_ROOT = Path(os.environ.get("M4_TRAIN_ROOT") or ROOT / "train_runs" / "cloth_mid4")
B_RUN, B_EPOCH = "train_cloth_sim_h1f5_mid4_s1", 15
WAY_KEYS = {"arm", "parameters", "shared_tensors_sha256", "started_utc", "device", "host"}
TOL_FORM = 1e-5


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def run_dir(seed):
    return TRAIN_ROOT / f"M_s{seed}"


def train_argv(seed, out, resume=False):
    return ["train", "--kind", "PT", "--arm", "M", "--seed", str(seed), "--batch", "8", "--clip", "13", "--out", str(out)] + (["--resume"] if resume else [])


def setup():
    """m4_train.swap (the mid4 inputs), then lc6p_models.build and lh_common.lehami_loss pointed at M for arm M (the other arms keep the passed functions)"""
    P, LT = MT.swap()
    import m4_mmodel as MM
    if getattr(LT.M.build, "m4_patched", False):
        return P, LT, MM
    build0, loss0 = LT.M.build, LT.C.lehami_loss

    def build(kind, arm, seed):
        return MM.build(kind, arm, seed) if arm == MM.ARM else build0(kind, arm, seed)

    def loss(model, *args, **kw):
        return MM.m_loss(model, *args, **kw) if isinstance(model, MM.MModel) else loss0(model, *args, **kw)
    build.m4_patched = True
    LT.M.ARMS = tuple(LT.M.ARMS) + (MM.ARM,)
    LT.M.build, LT.C.lehami_loss = build, loss
    return P, LT, MM


def first_batches(LT, seed, n=3, batch=8, clip=13):
    """the clip numbers of the first n batches of lc6p_train's sampler for this seed (the same call as cmd_train's make_loader)"""
    ds = LT.Clips(clip)
    tr, _ = LT.C.split_clips(len(ds), seed)
    s = LT.C.StepBatchSampler(tr, batch, seed, 0, None)
    out = []
    for b in s:
        out.append([int(x) for x in b])
        if len(out) == n:
            break
    return out


def code_record(MM):
    return {"m4_mtrain.py": sha256(__file__), "m4_mmodel.py": sha256(MM.__file__), "m4_train.py": sha256(MT.__file__),
            "vit.py": sha256(MM.REPO / "models" / "vit.py"), "proprio.py": sha256(MM.REPO / "models" / "proprio.py")}


def cmd_train(a):
    out = Path(a.out) if a.out else run_dir(a.seed)
    if not out.name.endswith(f"_s{a.seed}"):
        raise SystemExit(f"--out {out} must end with _s{a.seed}")
    P, LT, MM = setup()
    if not (out / "mid4_inputs.json").exists():
        write_records(out, a.seed, P, LT, MM)
    elif not a.resume:
        raise SystemExit(f"{out / 'mid4_inputs.json'} exists: use --resume or another --out")
    return LT.main(train_argv(a.seed, out, a.resume))


def write_records(out, seed, P, LT, MM):
    """<out>/mid4_inputs.json (as m4_train.main writes it) and <out>/m_inputs.json"""
    P.write_json(out / "mid4_inputs.json", MT.inputs_record())
    m = MM.MModel(seed)
    P.write_json(out / "m_inputs.json", {"row": "M", "seed": seed, "parameters": sum(p.numel() for p in m.parameters()), "code_sha256": code_record(MM),
                                         "first_batches": first_batches(LT, seed), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})


def cmd_bench(a):
    import torch
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    P, LT, MM = setup()
    res = LT.bench(a.batch, a.clip, a.steps, torch.device(a.device), a.workers, kind="PT", arm=MM.ARM)
    res["bench_of"] = "m4_mtrain.py bench (lc6p_train.bench with arm M)"
    P.write_json(out, res)
    print(json.dumps({k: res.get(k) for k in ("kind", "arm", "batch", "clip", "steps")}), flush=True)
    return 0


def _load(p):
    return json.load(open(p))


def _diff(a, b, allowed):
    keys = sorted(set(a) | set(b))
    d = [k for k in keys if a.get(k, "<missing>") != b.get(k, "<missing>")]
    return d, [k for k in d if k not in allowed]


def cmd_vway(a):
    run = Path(a.run)
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    c = _load(run / "config.json") if (run / "config.json").exists() else None
    if c is None:
        print(f"V-way-M: no {run}/config.json", file=sys.stderr)
        return 2
    cref = Path(a.ref) if a.ref else TRAIN_ROOT / f"PTC_s{c['seed']}"
    need = [cref / "config.json", cref / "mid4_inputs.json", run / "mid4_inputs.json", run / "m_inputs.json"]
    if not all(p.exists() for p in need):
        print(f"V-way-M: missing {[str(p) for p in need if not p.exists()]}", file=sys.stderr)
        return 2
    c0 = _load(cref / "config.json")
    d, bad = _diff(c, c0, WAY_KEYS)
    i, i0 = _load(run / "mid4_inputs.json"), _load(cref / "mid4_inputs.json")
    di, ibad = _diff(i, i0, {"utc"})
    _, LT, _ = setup()
    fb = first_batches(LT, c0["seed"])
    order_ok = _load(run / "m_inputs.json")["first_batches"] == fb
    rec = {"check": "V-way-M (design 8, 13.2)", "run": str(run), "ref": str(cref), "config_keys_differing": d, "config_keys_not_allowed": bad,
           "allowed": sorted(WAY_KEYS), "mid4_inputs_keys_not_allowed": ibad, "arm": [c.get("arm"), c0.get("arm")], "seed": [c.get("seed"), c0.get("seed")],
           "cards": [c.get("device", {}).get("gpu"), c0.get("device", {}).get("gpu")], "V-order_first_three_batches_equal": order_ok,
           "passed": not bad and not ibad and order_ok and c.get("arm") == "M" and c.get("seed") == c0.get("seed")}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1))
    print(f"V-way-M: passed {rec['passed']}; keys differing {d}; not allowed {bad + ibad}; V-order {order_ok}", flush=True)
    return 0 if rec["passed"] else 3


def load_b(dev):
    import m4_mmodel as MM
    sys.path.insert(0, str(MM.REPO / "repro" / "eval"))
    from cloth_size_eval import load_model
    return load_model(B_RUN, B_EPOCH, dev)


def count(m):
    return sum(p.numel() for p in m.parameters())


def cmd_info(a):
    import torch
    import m4_mmodel as MM
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    m = MM.MModel(0)
    rec = {"M_parameters": count(m), "M_parts": {k: count(getattr(m, k)) for k in ("predictor", "action_encoder", "proprio_encoder")},
           "B_proprio_in_training": "zeros of one dimension: datasets/acwm_phys_dset.py ACWMPhysDataset.get_frames returns proprio = torch.zeros(len(frames), 1) "
                                    "(proprio_dim = 1); the evaluation gives the same zeros (lc6p_dino_eval, cloth_size_eval.ahead)",
           "acwm_phys_dset_sha256": sha256(MM.REPO / "datasets" / "acwm_phys_dset.py")}
    if not a.no_b:
        b, cfg = load_b(torch.device(a.device))
        rec["B"] = {"run": B_RUN, "epoch": B_EPOCH, "parts": {k: count(getattr(b, k)) for k in ("predictor", "action_encoder", "proprio_encoder")},
                    "predictor_cfg": {k: cfg.predictor[k] for k in cfg.predictor}, "proprio_in_chans": int(b.proprio_encoder.in_chans),
                    "action_in_chans": int(b.action_encoder.in_chans)}
        rec["parameters_equal"] = rec["B"]["parts"] == rec["M_parts"]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1, default=str))
    print(json.dumps({"M_parameters": rec["M_parameters"], "parameters_equal": rec.get("parameters_equal")}), flush=True)
    return 0


def cmd_vform(a):
    import hydra
    import numpy as np
    import torch
    import m4_mmodel as MM
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    sys.path.insert(0, str(ROOT / "results" / "lc6_patch"))
    import lc6p_common as P
    P.dino_env()
    from cloth_size_eval import ahead
    from datasets.acwm_phys_dset import ACWMPhysDataset
    from eval_acwm_phys import Episode, OBS_HW
    dev = torch.device(a.device)
    b, cfg = load_b(dev)
    m = MM.MModel(None).load_vwm(b).to(dev).eval()
    H, f, hw = cfg.num_hist, cfg.frameskip, OBS_HW["cloth_sim"]
    ds = cfg.env.dataset
    tf = hydra.utils.instantiate(ds.transform)
    kw = dict(normalize_action=cfg.normalize_action, action_dims=list(ds.action_dims), action_format=ds.action_format)
    train = ACWMPhysDataset(ds.data_path, "ind_train", **kw)
    counts = np.load(P.COUNTS, allow_pickle=False)
    rows, worst = [], 0.0
    with torch.no_grad():
        for key, nrow in (("nine/ind", a.rows_ind), ("nine/a248", a.rows_a248)):
            root, split = P.L.SETS[key]
            d = ACWMPhysDataset(root, split, transform=tf, action_stats=(train.action_mean, train.action_std), **kw)
            names = [str(x) for x in counts[f"names/{key}"]][:nrow]
            for r, nm in enumerate(names):
                ep = Episode(d, d.video_names.index(nm), tf, hw)
                fo, fa = ep.vis[: f * 12 + 1: f], ep.act[: f * 12].reshape(12, -1)
                zr = b.encode_obs({"visual": fo[None].to(dev), "proprio": torch.zeros(1, 13, 1, device=dev)})["visual"][0]
                st, zk = ahead(b, fo, fa, H, 1, dev)
                for k in (4, 8):
                    zb = zk["visual"][k - st, 0]
                    a_emb = m.action_encoder(fa[k - 1][None, None].to(dev))
                    zm, _ = m.step(zr[k - 1][None], a_emb, m.prop0(1, dev))
                    rel = float(torch.linalg.vector_norm(zm[0] - zb) / torch.linalg.vector_norm(zb))
                    rows.append({"set": key, "row": r, "step": k, "rel": rel})
                    worst = max(worst, rel)
    pe = {k: count(getattr(b, k)) for k in ("predictor", "action_encoder", "proprio_encoder")}
    pm = {k: count(getattr(m, k)) for k in ("predictor", "action_encoder", "proprio_encoder")}
    rec = {"check": "V-form-M (design 8, 13.3)", "B": [B_RUN, B_EPOCH], "rows": rows, "max_rel": worst, "tol": TOL_FORM,
           "parameters": {"B": pe, "M": pm}, "parameters_equal": pe == pm, "passed": bool(worst <= TOL_FORM and pe == pm),
           "device": P.FC.device_record(a.device), "code_sha256": code_record(MM)}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1))
    print(f"V-form-M: {len(rows)} one steps, passed {rec['passed']}, parameters equal {pe == pm}", flush=True)
    return 0 if rec["passed"] else 3


def cmd_vloss(a):
    import torch
    import torch.nn.functional as F
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    _, LT, MM = setup()
    dev = torch.device(a.device)
    ds = LT.Clips(13)
    tr, _ = LT.C.split_clips(len(ds), 0)
    batch = torch.utils.data.default_collate([ds[i] for i in tr[: a.batch]])
    std = LT.Standardize("PT", dev)
    x, act = LT.prepare(batch, dev, std)
    m = MM.MModel(0).to(dev).train()
    o = MM.m_loss(m, None, x, act, diag=True)
    B = x.shape[0]
    with torch.no_grad():
        p0 = m.prop0(B, dev)
        v4, pr4 = m.step(x[:, 3], m.action_encoder(act[:, 3:4]), p0)
        t4 = F.mse_loss(v4, x[:, 4])
        v5_self, _ = m.step(v4, m.action_encoder(act[:, 4:5]), pr4)
        v5_real, _ = m.step(x[:, 4], m.action_encoder(act[:, 4:5]), m.prop0(B, dev))
        t5_self, t5_real = F.mse_loss(v5_self, x[:, 5]), F.mse_loss(v5_real, x[:, 5])
    rec = {"check": "V-loss-M (design 8)", "batch": a.batch, "terms": len(o["terms"]),
           "frame4_bit_equal_teacher_forcing": bool(torch.equal(o["terms"][0].detach(), t4)),
           "frame5_equal_self_fed": bool(torch.equal(o["terms"][1].detach(), t5_self)),
           "frame5_differs_from_real_input": bool(not torch.equal(o["terms"][1].detach(), t5_real)),
           "loss_is_mean_of_terms": bool(torch.equal(o["loss"].detach(), (sum(o["terms"]) / len(o["terms"])).detach()))}
    rec["passed"] = all(rec[k] for k in rec if k.startswith(("frame", "loss_is"))) and rec["terms"] == 7
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1))
    print(f"V-loss-M: passed {rec['passed']}", flush=True)
    return 0 if rec["passed"] else 3


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--seed", type=int, required=True)
    t.add_argument("--out", default=None)
    t.add_argument("--resume", action="store_true")
    b = sub.add_parser("bench")
    b.add_argument("--batch", type=int, required=True)
    b.add_argument("--clip", type=int, required=True, choices=(13, 10))
    b.add_argument("--steps", type=int, default=500)
    b.add_argument("--out", required=True)
    b.add_argument("--device", default="cuda")
    b.add_argument("--workers", type=int, default=6)
    w = sub.add_parser("vway")
    w.add_argument("--run", required=True)
    w.add_argument("--ref", default=None)
    w.add_argument("--out", required=True)
    i = sub.add_parser("info")
    i.add_argument("--out", required=True)
    i.add_argument("--device", default="cpu")
    i.add_argument("--no_b", action="store_true")
    f = sub.add_parser("vform")
    f.add_argument("--out", required=True)
    f.add_argument("--device", default="cuda")
    f.add_argument("--rows_ind", type=int, default=8)
    f.add_argument("--rows_a248", type=int, default=4)
    v = sub.add_parser("vloss")
    v.add_argument("--out", required=True)
    v.add_argument("--device", default="cpu")
    v.add_argument("--batch", type=int, default=2)
    a = ap.parse_args(argv)
    return {"train": cmd_train, "bench": cmd_bench, "vway": cmd_vway, "info": cmd_info, "vform": cmd_vform, "vloss": cmd_vloss}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
