"""In-range rollout quality, Stage 1: the rollouts of one run-checkpoint again on the CPU and the measures of section 4 (design
results/lab/design/20261202_inrange_rollout_quality/design.md 2-4, 9, 12, 13; Engineer criteria results/lab/shared/engineer/20261202_inrange_rollout_quality.md;
Coder 2026-12-02). dino_wm env, cwd thread0-clothsize with repro/env.sh sourced, CPU (CUDA_VISIBLE_DEVICES=), torch threads --threads (default 6).
Values go to files only; nothing but progress and paths is printed.

  run --kind pt --run train_runs/lc6_patch/PTA_s0 --step 61170
         LC6-patch PT arm (A, B, C): lc6p_eval's inputs (imported unchanged: lc6p_train.Standardize with data_ssd/lc6_patch/token_stats.npz, fs_actions with
         lc6p_train.action_table checked equal to the run's config.json), batches of 20 episodes, float32; rollout = lc_eval.forward("lehami", model, Z[:, :4], A, 3, 9)
         (lc6p_eval.run_batch's rollout call; the one step is not made), turned back to token values (q x token_std + token_mean). A seed in a run_status
         "diverged" entry is refused (학습 발산).
  run --kind dino --label all9lr_s1_e30
         DINO-WM all9-lr (the checkpoints of runs/lehami_cloth/eval/dino_all9lr.npz meta; sha256 checked against runs/lc6_patch/stage0/dino_c4.json):
         cloth_size_eval.load_model on the CPU, eval_acwm_phys.Episode frames as lc6p_dino_eval, lcfs_dino_eval.rollout_c4 (frame 3 alone, the actions of steps 3..11)
  Both: the nine in-range sets, the counts.npz episodes 0..99, steps 4..12; y = the Stage 0 evaluation tokens; regions C, B of rq_stage0 (sets/<set>.npz);
         rq_common.measure per (episode, step). V-device (design 3): the mean token of the CPU prediction against the stored GPU roll_mean (PT: runs/lc6_patch/eval/
         <label>.npz roll_mean/<set>; DINO-WM: stage0/dino_c4.npz roll_mean/<model>/<set>), relative ||difference|| / ||roll_mean|| per (episode, step); pass: median
         <= 1e-3 and largest <= 1e-2 over every (set, episode, step), and the relative RMS difference to the stored video tokens of nine/ind rows 0 and 50 <= 1e-2.
         The prediction tokens of nine/ind rows 0 and 50 are kept (float16); no other prediction token is stored.
         Output (never overwritten): <out>/<row label>.npz (<set>/<key> (episodes, 9), vdev/<set>, video/<row>) with meta (seconds, threads, inputs' and code sha256).
  plan   the time rule of design 9 with 13 7: estimate = 20 x t(PT-A s0 e30) + 10 x t(PT-C s0 e30) + 10 x t(DINO-WM s1 e30) (the three bench runs, full);
         above 24 CPU hours -> LC6-patch checkpoints e26 and e30 only -> <out>/plan.json (the rule does not change after the bench)
usage (cwd thread0-clothsize, source repro/env.sh): CUDA_VISIBLE_DEVICES= python -I $DINO_WORK/results/rollout_quality/rq_stage1.py run --kind pt --run ... --step 61170
        [--out runs/rollout_quality/stage1] [--stage0 runs/rollout_quality/stage0] [--threads 6] [--max_eps N (tests)]
       ... rq_stage1.py plan [--out runs/rollout_quality/stage1]
"""
import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rq_common as Q  # noqa: E402

ROOT = Path(os.environ.get("LP_ROOT") or os.environ.get("DINO_WORK") or HERE.parents[1])
sys.path.insert(0, str(ROOT / "results" / "lc6_patch"))
import lc6p_common as P  # noqa: E402

BASE = Path(os.environ.get("RQ_RUNS") or ROOT / "runs" / "rollout_quality")
STEPS = list(range(4, 13))
VIDEO_ROWS = (0, 50)
VDEV_MED, VDEV_MAX, VDEV_VIDEO = 1e-3, 1e-2, 1e-2
BENCH = {"PTA_s0_e30": 20, "PTC_s0_e30": 10, "DINO_s1_e30": 10}
LIMIT_H = 24.0


def nine():
    return [f"nine/{s}" for s in P.L.NINE]


def dino_label(lab):
    """all9lr_s1_e30 -> DINO_s1_e30 (stage0.json's gate labels)"""
    s, e = lab.split("_")[1:]
    return f"DINO_{s}_{e}"


def diverged(arm_name, seed):
    for f in sorted(glob.glob(str(P.RUNS / "stage1" / "run_status_seed*.json"))):
        for d in json.load(open(f)).get("diverged", []):
            if d["arm"].replace("-", "") == arm_name and int(d["seed"]) == int(seed):
                return True
    return False


def rel_rows(mine, ref):
    """(n, 9, 384) float32 mean tokens vs the stored (n, 9, 384) -> (n, 9) ||difference|| / ||stored||"""
    a, b = np.asarray(mine, np.float64), np.asarray(ref, np.float64)
    return np.linalg.norm(a - b, axis=-1) / np.linalg.norm(b, axis=-1)


def rel_rms(mine, ref):
    a, b = np.asarray(mine, np.float64), np.asarray(ref, np.float64)
    return float(np.sqrt(np.mean((a - b) ** 2)) / np.sqrt(np.mean(b ** 2)))


class Common:
    def __init__(self, a):
        self.stage0 = Path(a.stage0)
        s = P.load_stats()
        self.st = {k: np.asarray(s[k], np.float64) for k in ("token_mean", "token_std", "mean_mean", "mean_std")}
        self.ev = json.load(open(P.EVTOK / "index.json"))
        self.counts = np.load(P.COUNTS, allow_pickle=False)

    def regions(self, key):
        z = np.load(self.stage0 / "sets" / f"{key.replace('/', '__')}.npz", allow_pickle=False)
        return np.asarray(z["C"]), np.asarray(z["B"])

    def names(self, key):
        names = [str(x) for x in self.counts[f"names/{key}"]]
        if self.ev["sets"][key]["names"] != names:
            raise SystemExit(f"{key}: the token index names differ from counts.npz")
        return names

    def tokens(self, key):
        return np.load(P.EVTOK / self.ev["sets"][key]["file"], mmap_mode="r")


def measure_batch(S, s, yhat, y, C, B, st):
    """yhat, y (b, 9, 196, 384) float32 -> S[key][s + i, j]"""
    for i in range(yhat.shape[0]):
        for j in range(9):
            Q.put(S, (s + i, j), Q.measure(yhat[i, j], y[i, j], C[s + i, j], B[s + i, j], st))


def run_pt(a, com):
    sys.path.insert(0, str(ROOT / "results" / "lc6_patch"))
    import h5py
    import lc6p_eval as EV
    TR, M, torch = EV.TR, EV.M, EV.torch
    run = Path(a.run)
    cfg = json.load(open(run / "config.json"))
    if cfg["kind"] != "PT":
        raise SystemExit("Stage 1 rolls out the PT arms; PV is read from its stored roll_mean (rq_report)")
    if diverged(cfg["kind"] + cfg["arm"], cfg["seed"]):
        raise SystemExit(f"{cfg['kind']}{cfg['arm']} seed {cfg['seed']}: 학습 발산 (run_status), not read")
    label = EV.label_of(cfg, a.step)
    wpath = run / f"weights_step{a.step}.pt"
    model = M.build(cfg["kind"], cfg["arm"], None)
    model.load_state_dict(torch.load(wpath, map_location="cpu", weights_only=True), strict=True)
    model.eval()
    _, _, rec = TR.action_table()
    mean, std = torch.tensor(rec["mean"]), torch.tensor(rec["std"])
    if not (rec["mean"] == cfg["action"]["mean"] and rec["std"] == cfg["action"]["std"]):
        raise SystemExit("the action statistics differ from the run's config.json record")
    stz = TR.Standardize("PT", "cpu")
    stored_path = P.RUNS / "eval" / f"{label}.npz"
    stored = np.load(stored_path, allow_pickle=False)
    arr, vdev, video, t0 = {}, [], {}, time.time()
    with h5py.File(P.EVAL_H5, "r") as f:
        for key in nine():
            names = com.names(key)
            n = min(a.max_eps, len(names)) if a.max_eps else len(names)
            g = f[key]
            h5n = [x.decode() if isinstance(x, bytes) else str(x) for x in g["names"][:]]
            if h5n[: len(names)] != names:
                raise SystemExit(f"{key}: eval_sets.h5 names differ from counts.npz")
            tokf = com.tokens(key)
            raw_act = g["action"][: n * P.T_RAW].reshape(n, P.T_RAW, -1)
            C, B = com.regions(key)
            S = Q.empty((n, 9))
            rmean = np.full((n, 9, P.VIS), np.nan, np.float32)
            for s in range(0, n, a.bs):
                e = min(n, s + a.bs)
                tok = torch.from_numpy(np.ascontiguousarray(tokf[s:e][:, P.L.RAW5]))
                Z = stz(tok).reshape(e - s, 13, -1)
                with torch.no_grad():
                    A = model.action_encoder(EV.fs_actions(raw_act[s:e], mean, std))
                    roll = EV.LE.forward("lehami", model, Z[:, :4], A, 3, 9)
                rb = (roll.reshape(e - s, 9, P.N_PATCH, P.VIS) * stz.sd + stz.mu).float()
                rmean[s:e] = rb.mean(2).numpy()
                yh, y = rb.numpy(), tok[:, 4:].float().numpy()
                measure_batch(S, s, yh, y, C, B, com.st)
                if key == "nine/ind":
                    for r in VIDEO_ROWS:
                        if s <= r < e:
                            video[r] = yh[r - s]
            arr.update({f"{key}/{k}": v for k, v in S.items()})
            v = rel_rows(rmean, np.asarray(stored[f"roll_mean/{key}"], np.float32)[:n, 4:])
            arr[f"vdev/{key}"] = v
            vdev.append(v.ravel())
            print(f"{label} {key}: {n} episodes ({time.time() - t0:.0f} s)", flush=True)
    vid_rel = {r: rel_rms(video[r], np.asarray(stored[f"video_tokens/nine/ind/{r}"], np.float32)[4:]) for r in video}
    for r, t in video.items():
        arr[f"video/{r}"] = t.astype(np.float16)
    meta = {"row": f"PT-{cfg['arm']}", "label": label, "kind": "pt", "seed": cfg["seed"], "step": a.step, "weights_sha256": P.sha256(wpath),
            "stored": str(stored_path), "stored_sha256": P.sha256(stored_path),
            "code_sha256": code_sha({"lc6p_eval.py": EV.__file__, "lc6p_train.py": TR.__file__, "lc6p_models.py": M.__file__, "lc_eval.py": EV.LE.__file__})}
    return label, arr, np.concatenate(vdev), vid_rel, meta, t0


def run_dino(a, com):
    import hydra
    import torch
    P.dino_env()
    sys.path.insert(0, str(ROOT / "results" / "lehami_lcfs"))
    from cloth_size_eval import load_model
    from datasets.acwm_phys_dset import ACWMPhysDataset
    from eval_acwm_phys import Episode, OBS_HW
    import lcfs_dino_eval as LF
    dj = json.load(open(P.RUNS / "stage0" / "dino_c4.json"))
    if a.label not in dj["models"]:
        raise SystemExit(f"{a.label} is not one of {sorted(dj['models'])}")
    name, ep = dj["models"][a.label][0], int(dj["models"][a.label][1])
    path = os.path.join(os.environ["DINO_TRAIN"], "outputs", name, "checkpoints", f"model_{ep}.pth")
    if P.sha256(path) != dj["checkpoints"][a.label]["sha256"]:
        raise SystemExit(f"{path}: sha256 differs from dino_c4.json")
    model, cfg = load_model(name, ep, "cpu")
    H, f, hw = cfg.num_hist, cfg.frameskip, OBS_HW["cloth_sim"]
    assert f == 5 and H == 1, (f, H)
    ds = cfg.env.dataset
    tf = hydra.utils.instantiate(ds.transform)
    kw = dict(normalize_action=cfg.normalize_action, action_dims=list(ds.action_dims), action_format=ds.action_format)
    train = ACWMPhysDataset(ds.data_path, "ind_train", **kw)
    stored_path = P.RUNS / "stage0" / "dino_c4.npz"
    stored = np.load(stored_path, allow_pickle=False)
    label = dino_label(a.label)
    arr, vdev, video, t0 = {}, [], {}, time.time()
    for key in nine():
        root, split = P.L.SETS[key]
        d = ACWMPhysDataset(root, split, transform=tf, action_stats=(train.action_mean, train.action_std), **kw)
        names = com.names(key)
        n = min(a.max_eps, len(names)) if a.max_eps else len(names)
        tokf = com.tokens(key)
        C, B = com.regions(key)
        S = Q.empty((n, 9))
        rmean = np.full((n, 9, P.VIS), np.nan, np.float32)
        for i, nm in enumerate(names[:n]):
            epi = Episode(d, d.video_names.index(nm), tf, hw)
            fo, fa = epi.vis[: f * 12 + 1: f], epi.act[: f * 12].reshape(12, -1)
            with torch.no_grad():
                v = LF.rollout_c4(model, fo, fa, "cpu")[1:].float()                     # frames 4..12
            rmean[i] = v.mean(-2).numpy()
            yh, y = v.numpy()[None], np.asarray(tokf[i][[5 * k for k in STEPS]], np.float32)[None]
            measure_batch(S, i, yh, y, C, B, com.st)
            if key == "nine/ind" and i in VIDEO_ROWS:
                video[i] = yh[0]
        arr.update({f"{key}/{k}": v for k, v in S.items()})
        vv = rel_rows(rmean, np.asarray(stored[f"roll_mean/{a.label}/{key}"], np.float32)[:n, 4:])
        arr[f"vdev/{key}"] = vv
        vdev.append(vv.ravel())
        print(f"{label} {key}: {n} episodes ({time.time() - t0:.0f} s)", flush=True)
    vid_rel = {r: rel_rms(video[r], np.asarray(stored[f"video_tokens/{a.label}/nine/ind/{r}"], np.float32)[4:]) for r in video}
    for r, t in video.items():
        arr[f"video/{r}"] = t.astype(np.float16)
    meta = {"row": "DINO-WM", "label": label, "model": a.label, "kind": "dino", "checkpoint": path, "checkpoint_sha256": dj["checkpoints"][a.label]["sha256"],
            "stored": str(stored_path), "stored_sha256": P.sha256(stored_path), "code_sha256": code_sha({"lcfs_dino_eval.py": LF.__file__})}
    return label, arr, np.concatenate(vdev), vid_rel, meta, t0


def code_sha(extra):
    d = {"rq_common.py": Q.__file__, "rq_stage1.py": __file__, "lc6p_common.py": P.__file__}
    d.update(extra)
    return {k: P.sha256(v) for k, v in d.items()}


def cmd_run(a):
    import torch
    torch.set_num_threads(a.threads)
    out = Path(a.out)
    if not (Path(a.stage0) / "stage0.json").exists():
        raise SystemExit("Stage 0 (stage0.json) first")
    com = Common(a)
    if a.kind == "pt":
        import lc6p_eval as EV
        want = EV.label_of(json.load(open(Path(a.run) / "config.json")), a.step)
    else:
        want = dino_label(a.label)
    f = out / f"{want}.npz"
    if f.exists():
        raise SystemExit(f"{f} exists: never overwritten")
    label, arr, vdev, vid_rel, meta, t0 = (run_pt if a.kind == "pt" else run_dino)(a, com)
    assert label == want, (label, want)
    med, mx = float(np.median(vdev)), float(np.max(vdev))
    meta["V-device"] = {"median": med, "max": mx, "video_rel_rms": vid_rel,
                        "rule": f"median <= {VDEV_MED}, largest <= {VDEV_MAX}, video rows {VIDEO_ROWS} relative RMS <= {VDEV_VIDEO}",
                        "passed": bool(med <= VDEV_MED and mx <= VDEV_MAX and len(vid_rel) == len(VIDEO_ROWS) and all(v <= VDEV_VIDEO for v in vid_rel.values()))}
    if a.max_eps:
        meta["V-device"]["passed"] = None if len(vid_rel) < len(VIDEO_ROWS) else meta["V-device"]["passed"]
    meta.update(seconds=round(time.time() - t0, 1), threads=a.threads, max_eps=a.max_eps, batch=a.bs, torch=torch.__version__, host=os.uname().nodename,
                cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), stage0_sha256=P.sha256(Path(a.stage0) / "stage0.json"),
                inputs_sha256={"stats": P.sha256(P.STATS), "evaltok_index": P.sha256(P.EVTOK / "index.json"), "counts": P.sha256(P.COUNTS)})
    out.mkdir(parents=True, exist_ok=True)
    tmp = str(f) + ".tmp.npz"
    np.savez(tmp, meta=np.array(json.dumps(meta, default=str)), **arr)
    os.replace(tmp, f)
    print(f"wrote {f}", flush=True)
    return 0


def plan_from(seconds):
    """seconds {PTA_s0_e30, PTC_s0_e30, DINO_s1_e30} -> the time rule"""
    est = sum(BENCH[k] * seconds[k] for k in BENCH) / 3600.0
    return {"bench_seconds": seconds, "estimate_hours": est, "rule": "20 t(PT-A) + 10 t(PT-C) + 10 t(DINO-WM) > 24 h -> LC6-patch e26, e30 only",
            "lc6_checkpoints": [26, 30] if est > LIMIT_H else [26, 27, 28, 29, 30], "rows_of": 4 if est > LIMIT_H else 10}


def cmd_plan(a):
    out = Path(a.out)
    f = out / "plan.json"
    if f.exists():
        raise SystemExit(f"{f} exists: never overwritten")
    secs, shas = {}, {}
    for k in BENCH:
        z = np.load(out / f"{k}.npz", allow_pickle=False)
        m = json.loads(str(z["meta"]))
        if m.get("max_eps"):
            raise SystemExit(f"{k}: the bench runs are full (no --max_eps)")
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
    r.add_argument("--out", default=str(BASE / "stage1"))
    r.add_argument("--stage0", default=str(BASE / "stage0"))
    r.add_argument("--threads", type=int, default=6)
    r.add_argument("--bs", type=int, default=20)
    r.add_argument("--max_eps", type=int, default=0)
    p = sub.add_parser("plan", allow_abbrev=False)
    p.add_argument("--out", default=str(BASE / "stage1"))
    a = ap.parse_args(argv)
    return {"run": cmd_run, "plan": cmd_plan}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
