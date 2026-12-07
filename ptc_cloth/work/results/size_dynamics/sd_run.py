"""Size as a dynamics parameter: the one steps of one run-checkpoint again on the CPU, with the real action and with the pair episode's action, and the sums of
sd_core (design results/lab/design/20261202_size_as_dynamics/design.md 2-4, 8; Engineer criteria results/lab/shared/engineer/20261202_size_as_dynamics.md C1-C10;
Coder 2026-12-02). dino_wm env, cwd thread0-clothsize with repro/env.sh sourced, CPU (CUDA_VISIBLE_DEVICES=), torch threads --threads (default 6, 4-8).
Values go to files only; nothing but progress and paths is printed.

  run --kind dino --label all9lr_s1_e30
        DINO-WM all9-lr (history 1). The checkpoints of runs/lc6_patch/stage0/dino_c4.json (sha256 checked). Frames as lc6p_dino_eval (eval_acwm_phys.Episode,
        the dataset transform, model frames raw 0, 5, ..., 60, the 12 actions of 30 dims with the ind_train statistics). One step k = 4..12:
        cloth_size_eval.ahead(model, frames, actions, 1, 1) (imported unchanged; lc6p_dino_eval's call). z = model.encode_obs of the 13 frames (lc6p_dino_eval's
        z_real). z1_cpu = mean over tokens and dims of (one step - z)^2 (raw tokens, dino_c4.npz's z1 definition). The pair action: the same call with the
        actions of the pair episode (history 1: the prediction of frame k uses the action of step k - 1 alone).
  run --kind pt --run train_runs/lc6_patch/PTA_s0 --step 61170
        LC6-patch PT arm: lc6p_eval's inputs (lc6p_train.Standardize("PT"), lc6p_eval.fs_actions with lc6p_train.action_table checked equal to the run's
        config.json); one step k = 4..12 = lc_eval.forward("lehami", model, Z[:, k - 4:k], A, k - 1, 1) (lc6p_eval.run_batch's line; forward uses the action
        embedding of step k - 1 alone). z1_cpu = mean of (one step - real)^2 in the standardized latent (the stored z1's space). A diverged seed is refused.
  Both: the 16 sets of design 2 (lc_common.SETS without pr350/a248), the counts.npz episodes 0..n-1 (n = 100, or --eps 50 by the time rule), steps 4..12.
        y = the Stage 0 evaluation tokens (lc6p_evaltok, float16), standardized with token_stats.npz; one step standardized the same way (PT: already).
        pair episode of index i: (i + n / 2) mod n in the counts.npz order.
        sd_core.step_sums per episode.
        V-device (design 4): per set |sum z1_cpu - sum z1_stored| / sum z1_stored over the episodes and steps <= 1e-3 (stored: DINO-WM dino_c4.npz z1/<model>/<set>,
        PT runs/lc6_patch/eval/<label>.npz z1/<set>); a set whose stored key is missing has no V-device (design 10 2: narrative); passed when every set that has
        one passes.
        Output (never overwritten): <out>/<label>.npz (<set>/<key> (n, 9), <set>/bias (n,), <set>/z1_cpu (n, 9)) with meta.
  floor V-floor's E_n (design 10 1): the eleven judged sets (nine in range, ln1/a010, pr420/a420), episodes 0-9, frames of steps 3..12 encoded again on the CPU by the
        rollout-quality Stage 0 path (rq_stage0.Source: the frames as predictor_long.Frames, lc6p_common.encode, float16; V-enc's function), against the stored
        evaluation tokens: sd_core.enc_noise in the standardized space; E_n = the mean over (episode, step) per size. With it, per size, the mean over (episode,
        step) of ||Delta~||^2 of the real tokens (episodes 0..n-1, sd_core.step_sums); V-floor passes when that mean >= 100 E_n -> <out>/floor.json, floor.npz
  plan  the time rule of design 8 from the bench files (PT-A, PT-B, PT-C s0 e30 and DINO-WM s1 e30, episodes 100): estimate = 10 (t_A + t_B + t_C) + 10 t_D;
        above 24 CPU hours -> PT e30 only and 50 episodes per set -> <out>/plan.json (the rule does not change after the bench)
usage (cwd thread0-clothsize, source repro/env.sh): CUDA_VISIBLE_DEVICES= python -I $DINO_WORK/results/size_dynamics/sd_run.py run --kind dino --label all9lr_s1_e30
        ... sd_run.py floor [--out runs/size_dynamics] [--eps 100]; ... sd_run.py plan
        [--out runs/size_dynamics/run] [--threads 6] [--eps 100] [--max_eps N (tests)]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sd_core as S  # noqa: E402

ROOT = Path(os.environ.get("LP_ROOT") or os.environ.get("DINO_WORK") or HERE.parents[1])
sys.path.insert(0, str(ROOT / "results" / "lc6_patch"))
sys.path.insert(0, str(ROOT / "results" / "rollout_quality"))
import lc6p_common as P  # noqa: E402
import rq_stage1 as RS  # noqa: E402  (diverged, dino_label; unchanged)

BASE = Path(os.environ.get("SD_RUNS") or ROOT / "runs" / "size_dynamics")
SETS = [k for k in P.L.SETS if k != "pr350/a248"]
VDEV = 1e-3
BENCH = {"PTA_s0_e30": 10, "PTB_s0_e30": 10, "PTC_s0_e30": 10, "DINO_s1_e30": 10}
LIMIT_H = 24.0


def pair_index(i, n):
    return (i + n // 2) % n


class Common:
    def __init__(self):
        s = P.load_stats()
        import torch
        self.mu = torch.as_tensor(s["token_mean"], dtype=torch.float32)
        self.sd = torch.as_tensor(s["token_std"], dtype=torch.float32)
        self.ev = json.load(open(P.EVTOK / "index.json"))
        self.counts = np.load(P.COUNTS, allow_pickle=False)

    def std(self, x):
        """raw tokens (..., 196, 384) -> standardized, flattened to (..., 196 x 384) float32"""
        x = (x.float() - self.mu) / self.sd
        return x.reshape(*x.shape[:-2], -1)

    def names(self, key):
        names = [str(x) for x in self.counts[f"names/{key}"]]
        if self.ev["sets"][key]["names"] != names:
            raise SystemExit(f"{key}: the token index names differ from counts.npz")
        return names

    def tokens(self, key):
        return np.load(P.EVTOK / self.ev["sets"][key]["file"], mmap_mode="r")


def vdev_of(z1_cpu, z1_stored):
    a, b = np.asarray(z1_cpu, np.float64), np.asarray(z1_stored, np.float64)
    if not (np.isfinite(a).all() and np.isfinite(b).all()) or b.sum() <= 0:
        return {"rel": None, "passed": False}
    rel = abs(a.sum() - b.sum()) / b.sum()
    return {"rel": float(rel), "passed": bool(rel <= VDEV)}


def put(arr, key, s, e, sums, bias, n):
    for k, v in sums.items():
        arr.setdefault(f"{key}/{k}", np.full((n, 9), np.nan))[s:e] = v
    arr.setdefault(f"{key}/bias", np.full(n, np.nan))[s:e] = bias


def run_dino(a, com):
    import hydra
    import torch
    P.dino_env()
    sys.path.insert(0, str(ROOT / "results" / "lehami_lcfs"))
    from cloth_size_eval import ahead, load_model
    from datasets.acwm_phys_dset import ACWMPhysDataset
    from eval_acwm_phys import Episode, OBS_HW
    dj = json.load(open(P.RUNS / "stage0" / "dino_c4.json"))
    if a.label not in dj["models"]:
        raise SystemExit(f"{a.label} is not one of {sorted(dj['models'])}")
    name, ep = dj["models"][a.label][0], int(dj["models"][a.label][1])
    path = os.path.join(os.environ["DINO_TRAIN"], "outputs", name, "checkpoints", f"model_{ep}.pth")
    if P.sha256(path) != dj["checkpoints"][a.label]["sha256"]:
        raise SystemExit(f"{path}: sha256 differs from dino_c4.json")
    model, cfg = load_model(name, ep, "cpu")
    model.eval()
    H, f, hw = cfg.num_hist, cfg.frameskip, OBS_HW["cloth_sim"]
    assert f == 5 and H == 1, (f, H)
    ds = cfg.env.dataset
    tf = hydra.utils.instantiate(ds.transform)
    kw = dict(normalize_action=cfg.normalize_action, action_dims=list(ds.action_dims), action_format=ds.action_format)
    train = ACWMPhysDataset(ds.data_path, "ind_train", **kw)
    stored_path = P.RUNS / "stage0" / "dino_c4.npz"
    stored = np.load(stored_path, allow_pickle=False)
    label = RS.dino_label(a.label)
    arr, vdev, t0 = {}, {}, time.time()
    for key in a.sets:
        root, split = P.L.SETS[key]
        d = ACWMPhysDataset(root, split, transform=tf, action_stats=(train.action_mean, train.action_std), **kw)
        names = com.names(key)
        n_pool = a.eps
        n = min(a.max_eps, n_pool) if a.max_eps else n_pool
        tokf = com.tokens(key)
        z1 = np.full((n, 9), np.nan)
        for i in range(n):
            epi = Episode(d, d.video_names.index(names[i]), tf, hw)
            fo, fa = epi.vis[: f * 12 + 1: f], epi.act[: f * 12].reshape(12, -1)
            fa2 = d.actions[d.video_names.index(names[pair_index(i, n_pool)])][: f * 12].reshape(12, -1)
            with torch.no_grad():
                zr = model.encode_obs({"visual": fo[None], "proprio": torch.zeros(1, 13, 1)})["visual"][0]          # (13, 196, 384)
                st, zk = ahead(model, fo, fa, H, 1, "cpu")
                st2, zk2 = ahead(model, fo, fa2, H, 1, "cpu")
            assert st == st2 == 1
            one, one2 = zk["visual"][3:, 0], zk2["visual"][3:, 0]                                                    # frames 4..12
            z1[i] = ((one - zr[4:]) ** 2).mean((1, 2)).double().numpy()
            y = com.std(torch.from_numpy(np.asarray(tokf[i][P.L.RAW5], np.float32)))[None]
            sums, bias = S.step_sums(y, com.std(one)[None], com.std(one2)[None])
            put(arr, key, i, i + 1, sums, bias, n)
        arr[f"{key}/z1_cpu"] = z1
        sk = f"z1/{a.label}/{key}"
        vdev[key] = vdev_of(z1, np.asarray(stored[sk], np.float64)[:n, 4:]) if sk in stored.files else {"rel": None, "passed": None, "missing": sk}
        print(f"{label} {key}: {n} episodes ({time.time() - t0:.0f} s)", flush=True)
    meta = {"row": "DINO-WM", "label": label, "model": a.label, "kind": "dino", "checkpoint": path, "checkpoint_sha256": dj["checkpoints"][a.label]["sha256"],
            "stored": str(stored_path), "stored_sha256": P.sha256(stored_path)}
    import cloth_size_eval
    import eval_acwm_phys
    return label, arr, vdev, meta, t0, {"cloth_size_eval.py": cloth_size_eval.__file__, "eval_acwm_phys.py": eval_acwm_phys.__file__}


def run_pt(a, com):
    import h5py
    import lc6p_eval as EV
    TR, M, torch = EV.TR, EV.M, EV.torch
    run = Path(a.run)
    cfg = json.load(open(run / "config.json"))
    if cfg["kind"] != "PT":
        raise SystemExit("the rows of design 2 are the PT arms")
    if RS.diverged(cfg["kind"] + cfg["arm"], cfg["seed"]):
        raise SystemExit(f"{cfg['kind']}{cfg['arm']} seed {cfg['seed']}: 학습 발산 (run_status), not read")
    label = EV.label_of(cfg, a.step)
    wpath = run / f"weights_step{a.step}.pt"
    model = M.build(cfg["kind"], cfg["arm"], None)
    model.load_state_dict(torch.load(wpath, map_location="cpu", weights_only=True), strict=True)
    model.eval()
    _, _, rec = TR.action_table()
    if not (rec["mean"] == cfg["action"]["mean"] and rec["std"] == cfg["action"]["std"]):
        raise SystemExit("the action statistics differ from the run's config.json record")
    mean, std = torch.tensor(rec["mean"]), torch.tensor(rec["std"])
    stz = TR.Standardize("PT", "cpu")
    stored_path = P.RUNS / "eval" / f"{label}.npz"
    stored = np.load(stored_path, allow_pickle=False)
    arr, vdev, t0 = {}, {}, time.time()
    with h5py.File(P.EVAL_H5, "r") as fh:
        for key in a.sets:
            names = com.names(key)
            n_pool = a.eps
            n = min(a.max_eps, n_pool) if a.max_eps else n_pool
            g = fh[key]
            h5n = [x.decode() if isinstance(x, bytes) else str(x) for x in g["names"][:]]
            if h5n[: len(names)] != names:
                raise SystemExit(f"{key}: eval_sets.h5 names differ from counts.npz")
            tokf = com.tokens(key)
            raw_act = g["action"][: n_pool * P.T_RAW].reshape(n_pool, P.T_RAW, -1)
            z1 = np.full((n, 9), np.nan)
            for s in range(0, n, a.bs):
                e = min(n, s + a.bs)
                tok = torch.from_numpy(np.ascontiguousarray(tokf[s:e][:, P.L.RAW5]))
                Z = stz(tok).reshape(e - s, 13, -1)
                pidx = [pair_index(i, n_pool) for i in range(s, e)]
                with torch.no_grad():
                    A = model.action_encoder(EV.fs_actions(raw_act[s:e], mean, std))
                    A2 = model.action_encoder(EV.fs_actions(raw_act[pidx], mean, std))
                    one = torch.stack([EV.LE.forward("lehami", model, Z[:, k - EV.C4:k], A, k - 1, 1)[:, -1] for k in range(EV.C4, EV.T13)], 1)
                    one2 = torch.stack([EV.LE.forward("lehami", model, Z[:, k - EV.C4:k], A2, k - 1, 1)[:, -1] for k in range(EV.C4, EV.T13)], 1)
                z1[s:e] = ((one - Z[:, 4:]) ** 2).mean(-1).double().numpy()
                sums, bias = S.step_sums(Z, one, one2)
                put(arr, key, s, e, sums, bias, n)
            arr[f"{key}/z1_cpu"] = z1
            sk = f"z1/{key}"
            vdev[key] = vdev_of(z1, np.asarray(stored[sk], np.float64)[:n, 4:]) if sk in stored.files else {"rel": None, "passed": None, "missing": sk}
            print(f"{label} {key}: {n} episodes ({time.time() - t0:.0f} s)", flush=True)
    meta = {"row": f"PT-{cfg['arm']}", "label": label, "kind": "pt", "seed": cfg["seed"], "step": a.step, "weights_sha256": P.sha256(wpath),
            "stored": str(stored_path), "stored_sha256": P.sha256(stored_path)}
    return label, arr, vdev, meta, t0, {"lc6p_eval.py": EV.__file__, "lc6p_train.py": TR.__file__, "lc6p_models.py": M.__file__, "lc_eval.py": EV.LE.__file__}


def cmd_run(a):
    import torch
    torch.set_num_threads(a.threads)
    a.sets = a.sets.split(",") if a.sets else SETS
    out = Path(a.out)
    if a.kind == "pt":
        import lc6p_eval as EV
        want = EV.label_of(json.load(open(Path(a.run) / "config.json")), a.step)
    else:
        want = RS.dino_label(a.label)
    f = out / f"{want}.npz"
    if f.exists():
        raise SystemExit(f"{f} exists: never overwritten")
    com = Common()
    label, arr, vdev, meta, t0, code = (run_pt if a.kind == "pt" else run_dino)(a, com)
    assert label == want, (label, want)
    meta["V-device"] = {"per_set": vdev, "rule": f"per set |sum z1_cpu - sum z1_stored| / sum z1_stored <= {VDEV}",
                        "passed": bool(all(v["passed"] for v in vdev.values() if v["passed"] is not None)),
                        "missing_sets": [k for k, v in vdev.items() if v["passed"] is None]}
    code = {"sd_run.py": __file__, "sd_core.py": S.__file__, "lc6p_common.py": P.__file__, "rq_stage1.py": RS.__file__, **code}
    meta.update(seconds=round(time.time() - t0, 1), threads=a.threads, eps=a.eps, max_eps=a.max_eps, sets=a.sets, batch=a.bs, torch=torch.__version__,
                host=os.uname().nodename, cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), y="evaluation tokens (lc6p_evaltok), token_stats standardized",
                pair="(i + n / 2) mod n, counts.npz order", code_sha256={k: P.sha256(v) for k, v in code.items()},
                inputs_sha256={"stats": P.sha256(P.STATS), "evaltok_index": P.sha256(P.EVTOK / "index.json"), "counts": P.sha256(P.COUNTS)})
    out.mkdir(parents=True, exist_ok=True)
    tmp = str(f) + ".tmp.npz"
    np.savez(tmp, meta=np.array(json.dumps(meta, default=str)), **arr)
    os.replace(tmp, f)
    print(f"wrote {f}", flush=True)
    return 0


JUDGED = [f"nine/{s}" for s in P.L.NINE] + ["ln1/a010", "pr420/a420"]
FLOOR_EPS, FLOOR_FACTOR = 10, 100.0


def cmd_floor(a):
    import torch
    out = Path(a.out)
    for f in ("floor.json", "floor.npz"):
        if (out / f).exists():
            raise SystemExit(f"{out / f} exists: never overwritten")
    import rq_stage0 as R0
    src = R0.Source(a.threads)
    com = Common()
    frames = [5 * k for k in range(3, 13)]                                           # raw frames of steps 3..12
    from predictor_long import n_obs_of
    arr, res, t0 = {}, {"sizes": {}}, time.time()
    n_f = min(FLOOR_EPS, a.max_eps) if a.max_eps else FLOOR_EPS
    for key in (a.sets.split(",") if a.sets else JUDGED):
        names = src.names(key)
        tok = src.tokens(key)
        if key not in src.ds:
            src.ds[key] = P.eval_dataset(src.cfg, key, src.stats_act)
        d = src.ds[key]
        en = np.full((n_f, 10), np.nan)
        for e in range(n_f):
            i = d.video_names.index(names[e])
            v = d.get_frames(i, range(n_obs_of(d, i)))[0]["visual"]
            assert v.shape[0] == P.T_RAW, v.shape
            mine = torch.from_numpy(src.encode(v[frames].float()).astype(np.float32))
            ref = torch.from_numpy(np.asarray(tok[e][frames], np.float32))
            en[e] = S.enc_noise(com.std(mine), com.std(ref))
        n = min(a.max_eps, a.eps) if a.max_eps else a.eps
        nn = np.full((n, 9), np.nan)
        for s0 in range(0, n, 20):
            e0 = min(n, s0 + 20)
            y = com.std(torch.from_numpy(np.asarray(tok[s0:e0][:, P.L.RAW5], np.float32)))
            nn[s0:e0] = S.step_sums(y, y[:, 4:], y[:, 4:])[0]["nn"]
        arr[f"E/{key}"], arr[f"nn/{key}"] = en, nn
        E_n, mnn = float(en.mean()), float(nn.mean())
        res["sizes"][key] = {"E_n": E_n, "mean_nn": mnn, "passed": bool(np.isfinite(E_n) and np.isfinite(mnn) and mnn >= FLOOR_FACTOR * E_n)}
        print(f"floor {key}: {n_f} + {n} episodes ({time.time() - t0:.0f} s)", flush=True)
    res.update(rule=f"mean over (episode, step) of ||Delta~||^2 >= {FLOOR_FACTOR} E_n; E_n = mean ||(z_cpu - y) / token_std||^2 over episodes 0..{FLOOR_EPS - 1}, steps 3..12",
               floor_episodes=n_f, eps=a.eps, max_eps=a.max_eps, seconds=round(time.time() - t0, 1), threads=a.threads,
               code_sha256={k: P.sha256(v) for k, v in {"sd_run.py": __file__, "sd_core.py": S.__file__, "rq_stage0.py": R0.__file__, "lc6p_common.py": P.__file__}.items()},
               inputs_sha256={"stats": P.sha256(P.STATS), "evaltok_index": P.sha256(P.EVTOK / "index.json"), "counts": P.sha256(P.COUNTS)})
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "floor.npz", **arr)
    P.write_json(out / "floor.json", res)
    print(f"wrote {out / 'floor.json'}", flush=True)
    return 0


def plan_from(seconds):
    """seconds {PTA_s0_e30, PTB_s0_e30, PTC_s0_e30, DINO_s1_e30} (episodes 100) -> the time rule of design 8"""
    est = sum(BENCH[k] * seconds[k] for k in BENCH) / 3600.0
    over = est > LIMIT_H
    return {"bench_seconds": seconds, "estimate_hours": est, "rule": "10 (t_A + t_B + t_C) + 10 t_D > 24 h -> PT e30 only, 50 episodes per set",
            "pt_epochs": [30] if over else [26, 27, 28, 29, 30], "eps": 50 if over else 100, "dino_checkpoints": 10}


def cmd_plan(a):
    out = Path(a.out)
    f = out / "plan.json"
    if f.exists():
        raise SystemExit(f"{f} exists: never overwritten")
    secs, shas = {}, {}
    for k in BENCH:
        z = np.load(out / f"{k}.npz", allow_pickle=False)
        m = json.loads(str(z["meta"]))
        if m.get("max_eps") or m.get("eps") != 100 or m.get("sets") != SETS:
            raise SystemExit(f"{k}: the bench runs are full (100 episodes, every set, no --max_eps)")
        secs[k], shas[k] = float(m["seconds"]), P.sha256(out / f"{k}.npz")
    res = plan_from(secs)
    res["bench_sha256"] = shas
    P.write_json(f, res)
    print(f"wrote {f}", flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", allow_abbrev=False)
    r.add_argument("--kind", required=True, choices=("pt", "dino"))
    r.add_argument("--run", default=None)
    r.add_argument("--step", type=int, default=61170)
    r.add_argument("--label", default=None, help="DINO-WM model label of dino_c4.json, e.g. all9lr_s1_e30")
    r.add_argument("--out", default=str(BASE / "run"))
    r.add_argument("--threads", type=int, default=6)
    r.add_argument("--bs", type=int, default=20)
    r.add_argument("--eps", type=int, default=100, choices=(50, 100))
    r.add_argument("--sets", default="", help="comma list (tests); default the 16 sets")
    r.add_argument("--max_eps", type=int, default=0)
    p = sub.add_parser("plan", allow_abbrev=False)
    p.add_argument("--out", default=str(BASE / "run"))
    fl = sub.add_parser("floor", allow_abbrev=False)
    fl.add_argument("--out", default=str(BASE))
    fl.add_argument("--threads", type=int, default=6)
    fl.add_argument("--eps", type=int, default=100, choices=(50, 100))
    fl.add_argument("--sets", default="")
    fl.add_argument("--max_eps", type=int, default=0)
    a = ap.parse_args(argv)
    return {"run": cmd_run, "plan": cmd_plan, "floor": cmd_floor}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
