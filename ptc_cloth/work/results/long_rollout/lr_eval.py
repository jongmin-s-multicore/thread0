"""Long rollout: frames, tokens and pixel counts of the long episodes, the 50-step rollouts of C, M, B, the quantities of design 4-6 and the videos
(design results/lab/design/20261208_long_rollout/design.md 2-7, 12, 13; Lab 2026-12-08; Coder). dino_wm env, cwd thread0-clothsize with repro/env.sh sourced.

Model frames: raw 0, 5, ..., 275 (56 frames, RAW). k = 1 ... 50 is model frame 3 + k (design 3); the rollouts give frames 4-53.
Every passed module is imported unchanged: cloth_mid4/m4_mtrain_v2.setup (m4_train.swap: the mid4 token statistics and raw-action file; arm M), lc6p_common
(encode, encoder_and_resize, the decoder pair path), lc6p_train (Standardize, action_table, models.build), lc6p_vread (draw, count), lehami_cloth/lc_eval.forward
("lehami": C's (q, p) steps), m4_mmodel_v2 (M's step with proprio_encoder(0)), cloth_size_eval (load_model, to_u8), fixed_token/train_cloth (load_cfg, make_dataset),
cloth_mid4/m4_report (weights_pair, band, fl).

prep   (GPU) per size of the generation (gen_long.py, <LR_DATA>/<size>_long): metadata.pt of the made episodes (number order; the dataset class reads it), then per
       episode the 56 model frames by ACWMPhysDataset.get_frames with the all9-lr transform (the evaluation tokens' path, lc6p_evaltok), tokens P.encode (float16),
       Real cloth px (to_u8 + lc6p_vread.count = cloth_size_eval2.objects, the counts.npz measure), Enc-Dec px (the real tokens drawn by D_(n mod 2) and counted),
       the raw 6-d actions (dims 0, 1, 2, 4, 5, 6; 275 rows + a NaN row, as eval_sets.h5).
       Writes <LR_STORE>/tok_<size>.npy (n, 56, 196, 384) float16, <LR_STORE>/prep_<size>.npz (names, numbers, px_real, px_encdec (n, 56), raw_act (n, 276, 6)),
       <LR_RUNS>/prep.json:
         V-token: nine/ind episodes 0-1 by this path against the stored evaluation tokens (frames RAW5): max|this - stored| / max|stored| <= 1e-2; the uint8
                  frames equal eval_sets.h5's pixels
         V-gen (5, 13): per size, the mean Real px of model frames 0-12 against the current evaluation set of the size (counts.npz px, nine/<size>, ln1/a010,
                  pr420/a420) within 10 %; the action statistics of the first 64 steps: per step t = 3..63 the mean and the std over episodes of |a_t|
                  (the 6 raw dims) against the same set's eval_sets.h5 actions; the step-averaged relative difference of each within 10 % (the largest per-step
                  difference is written)
         generation: gen_long.status (made, unstable, unread over 30 %, median clip fraction) per size
         clip (design 14): per size and window the median over episodes of the clipped share of the window's raw action steps (W1 15-59, W2 60-139, W3 140-264;
                  clipped = one of the six numbers of actions and commanded_actions (float32) differs by more than 1e-6); the recount over all steps equals the json
eval   (GPU) --row C|M|B --seed k: C = PT-C mid4 train_runs/cloth_mid4/PTC_s<k> step 61,170 (k 0-2), M = train_runs/cloth_mid4/M_s<k> (k 0-2), B = DINO-WM mid4
       train_cloth_sim_h1f5_mid4_s<k> epoch 15 (k 1-3; design 3).
         C: (q, p) from the real frames 0-3, 50 lehami steps with the actions of steps 3-52 (lc_eval.forward, as lc6p_eval.run_batch with n = 50)
         M: from the real frame 3, 50 steps of model.step with proprio_encoder(0) (m4_mmodel_v2.run_batch's loop)
         B: VWorldModel.rollout from the real frame 3 (encode_obs of the dataset frame) with the actions of steps 3-52 (lcfs_dino_eval.rollout_c4's call)
       The predicted tokens (C, M de-standardized) are drawn by D_(n mod 2) and counted. V-repro: the same functions on the first 5 episodes of the current
       pr420/a420 set give the stored evaluation's roll_mean of steps 4-12 (runs/cloth_mid4/eval) within relative 1e-2 (else the file says passed false).
       Writes <LR_RUNS>/eval/<ROW>_s<k>.npz: px/roll/<size> (n, 56) (NaN outside 4-53), roll_mean/<size> (n, 56, 384) (0-3 real), video_tokens/<size>/<row>
       (54, 196, 384) float16 for rows 0, 1 of a420, ind, a010 (frames 0-3 real), meta (checkpoint sha256, card, V-repro, prep sha256).
report (CPU) design 4-6 and 12 for every size with the files present: P_roll(k), R_s(k), d(k) (edge a060 for the small side, a160 for the large side), g(k),
       u(k) per row-seed; windows W1 1-9, W2 10-25, W3 26-50 with u(W) = sum g / sum d; G-long (e(W) on ind <= 0.20, per seed; C and B need >= 2 seeds),
       V-read-long (sum Enc-Dec / sum Real in 0.90-1.10 per set and window), V-real (>= 90 % of the frames with Real px >= 6), the bootstrap (m4_report.weights_pair:
       per out-of-range size a new default_rng(0), the out-of-range set first, then the edge set; 10,000 draws; the same draws for every row and seed); D_W = u_B - u_C
       and the 6 marks (12.1: max u_C < min u_B over the seeds); V-cont (W1 u_C, u_B beside the mid4 follow-up's u on the current data, m4f_values.json,
       note over 0.10); M vs C and copy (frame 3 held: px Enc-Dec of frame 3) as narrative. Writes <LR_RUNS>/report/
       values.json, tables.md (never overwritten). The verdict sentences are the Designer's and the sealed reading is the Analyst's.
video  (CPU) design 7: rows 0-1 of a420, ind, a010: GT | B (seed 2) | C (seed 1) | M (seed 1) (the seeds of the mid4 follow-up videos), frames 0-53, drawn
       from the eval files' video tokens; PNG of k = 9, 25, 50. <LR_RUNS>/videos/.
usage (cwd thread0-clothsize, env sourced):
  python $DINO_WORK/results/long_rollout/lr_eval.py prep [--sizes ...] [--device cuda] [--workers 8]
  python $DINO_WORK/results/long_rollout/lr_eval.py eval --row C --seed 0 [--device cuda]
  CUDA_VISIBLE_DEVICES= python $DINO_WORK/results/long_rollout/lr_eval.py report
  CUDA_VISIBLE_DEVICES= python $DINO_WORK/results/long_rollout/lr_eval.py video
"""
import argparse
import glob
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("LP_ROOT") or os.environ.get("DINO_WORK") or HERE.parents[1])
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "results" / "cloth_mid4"))
LR_DATA = Path(os.environ.get("LR_DATA") or "$DATA/data/cloth_sim_long/gen")
LR_STORE = Path(os.environ.get("LR_STORE") or ROOT / "data_ssd" / "long_rollout")
LR_RUNS = Path(os.environ.get("LR_RUNS") or ROOT / "runs" / "long_rollout")
MID4_TRAIN = Path(os.environ.get("LR_MID4_TRAIN") or ROOT / "train_runs" / "cloth_mid4")
MID4_EVAL = Path(os.environ.get("LR_MID4_EVAL") or ROOT / "runs" / "cloth_mid4" / "eval")
M4F_VALUES = Path(os.environ.get("LR_M4F_VALUES") or ROOT / "runs" / "cloth_mid4" / "report_f" / "m4f_values.json")
V_CONT = 0.10
SIZES = ("a010", "a026", "a040", "a060", "ind", "a160", "a200", "a248", "a420")
CUR_SET = {"a010": "ln1/a010", "a420": "pr420/a420", **{s: f"nine/{s}" for s in ("a026", "a040", "a060", "ind", "a160", "a200", "a248")}}
SMALL, LARGE = ("a010", "a026", "a040"), ("a200", "a248", "a420")
EDGE = {**{s: "a060" for s in SMALL}, **{s: "a160" for s in LARGE}}
T_LONG, N_ACT, FS = 56, 275, 5
RAW = list(range(0, FS * T_LONG, FS))
C4, H = 4, 50
WINDOWS = {"W1": (1, 9), "W2": (10, 25), "W3": (26, 50)}
SEEDS = {"C": (0, 1, 2), "M": (0, 1, 2), "B": (1, 2, 3)}
VIDEO = {"a420": (0, 1), "ind": (0, 1), "a010": (0, 1)}
VIDEO_SEEDS = {"B": 2, "C": 1, "M": 1}
STEP = 61170
TOL_TOKEN, TOL_GEN, TOL_REPRO = 1e-2, 0.10, 1e-2
VREPRO_N = 5
G_LONG, VREAD = 0.20, (0.90, 1.10)
CLIP_TOL = 1e-6
CLIP_STEPS = {w: (FS * (2 + lo), FS * (3 + hi) - 1) for w, (lo, hi) in WINDOWS.items()}   # raw action steps into the frames of the window: W1 15-59, W2 60-139, W3 140-264
DRAWS = 10_000


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def rel_max(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.nanmax(np.abs(a - b)) / np.nanmax(np.abs(b)))


# ------------------------------------------------------------------ setup
def env_setup():
    """m4_mtrain_v2.setup (swap + arm M), then the dino_wm path; -> (P, TR, MM, TC)"""
    import m4_mtrain_v2 as T
    P, LT, MM = T.setup()
    TC = P.dino_env()
    sys.path.insert(0, str(P.ROOT / "results" / "lc6_patch"))
    import lc6p_train as TR
    return P, TR, MM, TC, T


def made_metas(data, size):
    """the made episodes of a size (mp4 and json), number order"""
    d = Path(data) / f"{size}_long"
    out = []
    for f in sorted(glob.glob(str(d / ".meta" / "episode_*.json"))):
        j = json.load(open(f))
        if (d / j["video_path"]).exists():
            out.append(j)
    return sorted(out, key=lambda j: j["number"])


def clip_windows(metas):
    """design 14 (Engineer's reading, long-rollout record 4): step t is clipped when one of the six numbers of the stored actions and commanded_actions (float32)
    differs by more than 1e-6; per episode the clipped share of the window's raw action steps (CLIP_STEPS); per window the median over episodes; the recount of
    all steps must equal the json's clipped_steps"""
    sh, eq = {w: [] for w in WINDOWS}, []
    for j in metas:
        a, c = np.asarray(j["actions"], np.float32), np.asarray(j["commanded_actions"], np.float32)
        cl = (np.abs(a - c)[:, [0, 1, 2, 4, 5, 6]] > CLIP_TOL).any(1)
        eq.append(int(cl.sum()) == int(j["clipped_steps"]))
        for w, (lo, hi) in CLIP_STEPS.items():
            sh[w].append(float(cl[lo: hi + 1].mean()))
    return {"median_share": {w: (float(np.median(v)) if v else None) for w, v in sh.items()}, "raw_steps": CLIP_STEPS, "tol": CLIP_TOL,
            "recount_equals_json": bool(eq) and all(eq), "episodes": len(metas)}


def write_metadata(data, size):
    """<size>_long/metadata.pt: a list of the made episodes (ACWM layout: video_path, actions (275, 8) float32 tensor, length, seed, ...); an existing file with
    other episodes stops"""
    import torch
    metas = made_metas(data, size)
    recs = []
    for j in metas:
        r = {k: j[k] for k in ("video_path", "length", "seed", "x0", "number", "size")}
        r["actions"] = torch.tensor(j["actions"], dtype=torch.float32)
        if tuple(r["actions"].shape) != (N_ACT, 8) or r["length"] != N_ACT + 1:
            raise SystemExit(f"{size}: {j['video_path']} is not an episode of {N_ACT} actions")
        recs.append(r)
    p = Path(data) / f"{size}_long" / "metadata.pt"
    if p.exists():
        old = torch.load(p, map_location="cpu", weights_only=True)
        if [(e["video_path"], int(e["seed"])) for e in old] != [(e["video_path"], int(e["seed"])) for e in recs]:
            raise SystemExit(f"{p} exists with other episodes (more episodes made since? move it away first)")
        return recs
    tmp = str(p) + ".tmp"
    torch.save(recs, tmp)
    os.replace(tmp, p)
    return recs


def long_dataset(cfg, data, size, stats):
    """ACWMPhysDataset of <size>_long with the all9-lr transform and the given action statistics (lc6p_common.eval_dataset's call, another root)"""
    import hydra
    from datasets.acwm_phys_dset import ACWMPhysDataset
    ds = cfg.env.dataset
    tf = hydra.utils.instantiate(ds.transform)
    kw = dict(normalize_action=cfg.normalize_action, action_dims=list(ds.action_dims), action_format=ds.action_format)
    return ACWMPhysDataset(str(data), f"{size}_long", transform=tf, action_stats=stats, **kw)


# ------------------------------------------------------------------ prep
def action_stats_64(raw):
    """raw (n, >= 64, 6) -> per step t of 0..63: mean and std (ddof 0) over episodes of |a_t|"""
    m = np.linalg.norm(np.asarray(raw[:, :64], np.float64), axis=-1)
    return m.mean(0), m.std(0)


def vgen_actions(new_raw, cur_raw):
    mn, sn = action_stats_64(new_raw)
    mc, sc = action_stats_64(cur_raw)
    t = slice(3, 64)
    rm, rs = np.abs(mn[t] - mc[t]) / mc[t], np.abs(sn[t] - sc[t]) / sc[t]
    return {"mean_rel_step_avg": float(rm.mean()), "std_rel_step_avg": float(rs.mean()), "mean_rel_max_step": float(rm.max()), "std_rel_max_step": float(rs.max()),
            "steps": [3, 63], "passed": bool(rm.mean() <= TOL_GEN and rs.mean() <= TOL_GEN)}


def cmd_prep(a):
    import h5py
    import torch
    P, TR, MM, TC, T = env_setup()
    import lc6p_decoder as D
    import lc6p_vread as VR
    from cloth_size_eval import to_u8
    import gen_long as GL
    dev = torch.device(a.device)
    S, cfg = TC.load_cfg()
    base = TC.make_dataset(cfg, "ind_train")
    stats = (base.action_mean, base.action_std)
    enc, resize = P.encoder_and_resize(cfg, dev)
    decs = {q: D.load_decoder(Path(P.DEC) / f"D{q}" / "decoder.pt", dev) for q in (0, 1)}
    pool = ProcessPoolExecutor(a.workers) if a.workers > 1 else None
    LR_STORE.mkdir(parents=True, exist_ok=True)
    rec = {"utc_start": utc(), "sizes": {}, "device": P.FC.device_record(a.device), "data": str(LR_DATA)}
    counts = np.load(P.COUNTS, allow_pickle=False)
    t0 = time.time()
    try:
        # V-token: this path on the stored evaluation set nine/ind, episodes 0-1
        ev = json.load(open(P.EVTOK / "index.json"))
        d0 = P.eval_dataset(cfg, "nine/ind", stats)
        names = ev["sets"]["nine/ind"]["names"][:2]
        tokf = np.load(P.EVTOK / ev["sets"]["nine/ind"]["file"], mmap_mode="r")
        rels, u8eq = [], []
        with h5py.File(P.EVAL_H5, "r") as f:
            for i, nm in enumerate(names):
                vis = d0.get_frames(d0.video_names.index(nm), P.L.RAW5)[0]["visual"]
                tk = P.encode(enc, resize, vis, dev).float().numpy()
                rels.append(rel_max(tk, np.asarray(tokf[i][P.L.RAW5], np.float32)))
                px_h5 = f["nine/ind/pixels"][i * P.T_RAW: (i + 1) * P.T_RAW][P.L.RAW5]
                u8eq.append(bool(np.array_equal(to_u8(vis), px_h5)))
        rec["V-token"] = {"set": "nine/ind", "episodes": 2, "rel_max": max(rels), "u8_equal_eval_h5": all(u8eq), "tol": TOL_TOKEN,
                          "passed": bool(max(rels) <= TOL_TOKEN and all(u8eq))}
        for size in a.sizes.split(","):
            if not (LR_DATA / f"{size}_long").is_dir():
                rec["sizes"][size] = {"made": 0, "note": "no folder"}
                continue
            recs = write_metadata(LR_DATA, size)
            if a.max_eps:
                recs = recs[: a.max_eps]
            n = len(recs)
            ds = long_dataset(cfg, LR_DATA, size, stats)
            tokp, prp = LR_STORE / f"tok_{size}.npy", LR_STORE / f"prep_{size}.npz"
            if prp.exists():
                raise SystemExit(f"{prp} exists: never overwritten")
            mm = np.lib.format.open_memmap(str(tokp) + ".tmp.npy", mode="w+", dtype=np.float16, shape=(n, T_LONG, P.N_PATCH, P.VIS))
            px_real, px_ed = np.zeros((n, T_LONG)), np.zeros((n, T_LONG))
            raw = np.full((n, N_ACT + 1, 6), np.nan, np.float32)
            nums = np.array([int(r["number"]) for r in recs])
            names = [r["video_path"] for r in recs]
            for i, r in enumerate(recs):
                idx = ds.video_names.index(r["video_path"])
                vis = ds.get_frames(idx, RAW)[0]["visual"]
                tk = P.encode(enc, resize, vis, dev)
                mm[i] = tk.numpy()
                px_real[i] = VR.count(to_u8(vis), pool)
                px_ed[i] = VR.count(VR.draw(decs[int(nums[i]) % 2], tk.numpy(), dev), pool)
                raw[i, :N_ACT] = r["actions"].numpy()[:, [0, 1, 2, 4, 5, 6]]
            mm.flush()
            del mm
            os.replace(str(tokp) + ".tmp.npy", tokp)
            np.savez(prp, names=np.array(names), numbers=nums, px_real=px_real, px_encdec=px_ed, raw_act=raw)
            cur = CUR_SET[size]
            cur_px = np.asarray(counts[f"px/{cur}"], np.float64)
            with h5py.File(P.EVAL_H5, "r") as f:
                ncur = len(counts[f"names/{cur}"])
                cur_raw = f[cur]["action"][: ncur * P.T_RAW].reshape(ncur, P.T_RAW, -1)
            vpx = float(px_real[:, :13].mean() / cur_px[:, :13].mean())
            rec["sizes"][size] = {"made": n, "current_set": cur, "clip": clip_windows(made_metas(LR_DATA, size)[:n]), "V-gen_px": {"ratio_new_over_current": vpx, "passed": bool(abs(vpx - 1) <= TOL_GEN)},
                                  "V-gen_actions": vgen_actions(raw, cur_raw), "tok_sha256": P.sha256(tokp), "prep_sha256": P.sha256(prp)}
            print(f"[prep {size}] {n} episodes ({time.time() - t0:.0f} s)", flush=True)
    finally:
        if pool is not None:
            pool.shutdown()
    rec["generation"] = GL.status(str(LR_DATA), list(SIZES), a.n)
    rec["code_sha256"] = {"lr_eval.py": P.sha256(__file__), "gen_long.py": P.sha256(GL.__file__)}
    rec["seconds"], rec["utc_end"] = round(time.time() - t0, 1), utc()
    LR_RUNS.mkdir(parents=True, exist_ok=True)
    out = LR_RUNS / ("prep.json" if not a.max_eps else f"prep_test{a.max_eps}.json")
    P.write_json(out, rec)
    print(f"wrote {out}", flush=True)
    return 0


# ------------------------------------------------------------------ rollouts
class Row:
    """the model of one row-seed with roll(tok (b, T, 196, 384) float16 on dev, raw (b, >= 5 (H + 3), 6), frames, ds_idx) -> (b, H, 196, 384) float32 tokens"""

    def __init__(self, row, seed, dev, P, TR, MM, TC):
        import torch
        self.row, self.seed, self.dev, self.P, self.torch = row, seed, dev, P, torch
        if row in ("C", "M"):
            run = MID4_TRAIN / f"{'PTC' if row == 'C' else 'M'}_s{seed}"
            self.cfg = json.load(open(run / "config.json"))
            self.wpath = run / f"weights_step{STEP}.pt"
            m = TR.M.build(self.cfg["kind"], self.cfg["arm"], None)
            m.load_state_dict(torch.load(self.wpath, map_location="cpu", weights_only=True), strict=True)
            self.model = m.to(dev).eval()
            _, _, rec = TR.action_table()
            if rec["mean"] != self.cfg["action"]["mean"] or rec["std"] != self.cfg["action"]["std"]:
                raise SystemExit("the action statistics differ from the run's config.json record")
            self.mean, self.std = torch.tensor(rec["mean"]), torch.tensor(rec["std"])
            self.st = TR.Standardize(self.cfg["kind"], dev)
            self.MM = MM
            sys.path.insert(0, str(P.ROOT / "results" / "lehami_cloth"))
            import lc_eval as LE
            self.LE = LE
        else:
            import hydra
            from cloth_size_eval import load_model
            from datasets.acwm_phys_dset import ACWMPhysDataset
            self.name = f"train_cloth_sim_h1f5_mid4_s{seed}"
            self.wpath = Path(os.environ["DINO_TRAIN"]) / "outputs" / self.name / "checkpoints" / "model_15.pth"
            self.model, cfg = load_model(self.name, 15, dev)
            assert cfg.num_hist == 1 and cfg.frameskip == FS
            ds = cfg.env.dataset
            self.tf = hydra.utils.instantiate(ds.transform)
            self.kw = dict(normalize_action=cfg.normalize_action, action_dims=list(ds.action_dims), action_format=ds.action_format)
            tr = ACWMPhysDataset(ds.data_path, "ind_train", **self.kw)
            self.stats = (tr.action_mean, tr.action_std)
            self.DS = ACWMPhysDataset
        self.sha = P.sha256(self.wpath)

    def dataset(self, root, split):
        return self.DS(str(root), split, transform=self.tf, action_stats=self.stats, **self.kw)

    def roll(self, tok, raw, ds=None, idx=None, h=H):
        torch = self.torch
        b = tok.shape[0]
        with torch.no_grad():
            if self.row == "B":
                out = []
                for i in range(b):
                    obs = ds.get_frames(idx[i], [FS * (C4 - 1)])[0]["visual"]
                    act = ds.actions[idx[i]][: FS * (C4 - 1 + h)].reshape(C4 - 1 + h, -1)
                    z, _ = self.model.rollout({"visual": obs[None].to(self.dev), "proprio": torch.zeros(1, 1, 1, device=self.dev)}, act[None, C4 - 1:].to(self.dev))
                    v = z["visual"][0]
                    assert v.shape[0] == h + 1, v.shape
                    out.append(v[1:].float())
                return torch.stack(out)
            Z = self.st(tok).reshape(b, tok.shape[1], -1)
            u = torch.nan_to_num((torch.from_numpy(np.asarray(raw, np.float32)) - self.mean) / self.std, 0.0)
            nstep = C4 - 1 + h
            A = self.model.action_encoder(u[:, : FS * nstep].reshape(b, nstep, -1).to(self.dev))
            if self.row == "C":
                r = self.LE.forward("lehami", self.model, Z[:, :C4], A, C4 - 1, h)
            else:
                z = Z.reshape(b, Z.shape[1], self.P.N_PATCH, self.P.VIS)
                vis, r = z[:, C4 - 1], []
                for t in range(C4 - 1, C4 - 1 + h):
                    vis, _ = self.model.step(vis, A[:, t], self.model.prop0(b, self.dev))
                    r.append(vis.reshape(b, -1))
                r = torch.stack(r, 1)
            return (r.reshape(b, h, self.P.N_PATCH, self.P.VIS) * self.st.sd + self.st.mu).float()

    def stored_roll_mean(self, n):
        if self.row == "B":
            z = np.load(MID4_EVAL / "dino_mid4.npz", allow_pickle=False)
            return z[f"roll_mean/mid4_s{self.seed}_e15/pr420/a420"][:n, C4:13]
        z = np.load(MID4_EVAL / f"{'PTC' if self.row == 'C' else 'M'}_s{self.seed}_e30.npz", allow_pickle=False)
        return z["roll_mean/pr420/a420"][:n, C4:13]


def vrepro(R, P, dev):
    """the same rollout functions on the first VREPRO_N episodes of the stored pr420/a420 set, 9 steps, against the stored roll_mean of steps 4-12"""
    import h5py
    import torch
    key = "pr420/a420"
    ev = json.load(open(P.EVTOK / "index.json"))
    names = ev["sets"][key]["names"][:VREPRO_N]
    tokf = np.load(P.EVTOK / ev["sets"][key]["file"], mmap_mode="r")
    tok = torch.from_numpy(np.ascontiguousarray(tokf[:VREPRO_N][:, P.L.RAW5])).to(dev)
    with h5py.File(P.EVAL_H5, "r") as f:
        raw = f[key]["action"][: VREPRO_N * P.T_RAW].reshape(VREPRO_N, P.T_RAW, -1)
    ds, idx = None, None
    if R.row == "B":
        root, split = P.L.SETS[key]
        ds = R.dataset(root, split)
        idx = [ds.video_names.index(n) for n in names]
    r = R.roll(tok, raw, ds, idx, h=13 - C4)
    mine = r.mean(2).cpu().numpy()
    rm = rel_max(mine, R.stored_roll_mean(VREPRO_N))
    return {"set": key, "episodes": VREPRO_N, "steps": [4, 12], "rel_max": rm, "tol": TOL_REPRO, "passed": bool(rm <= TOL_REPRO)}


def cmd_eval(a):
    import torch
    P, TR, MM, TC, T = env_setup()
    import lc6p_decoder as D
    import lc6p_vread as VR
    if a.seed not in SEEDS[a.row]:
        raise SystemExit(f"row {a.row} has seeds {SEEDS[a.row]}")
    out = LR_RUNS / "eval" / f"{a.row}_s{a.seed}.npz" if not a.out else Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    dev = torch.device(a.device)
    t0 = time.time()
    R = Row(a.row, a.seed, dev, P, TR, MM, TC)
    vr = vrepro(R, P, dev)
    decs = {q: D.load_decoder(Path(P.DEC) / f"D{q}" / "decoder.pt", dev) for q in (0, 1)}
    pool = ProcessPoolExecutor(a.workers) if a.workers > 1 else None
    arr, prep_sha = {}, {}
    try:
        for size in a.sizes.split(","):
            prp = LR_STORE / f"prep_{size}.npz"
            if not prp.exists():
                continue
            pz = np.load(prp, allow_pickle=False)
            prep_sha[size] = P.sha256(prp)
            names, nums, raw = [str(x) for x in pz["names"]], pz["numbers"], pz["raw_act"]
            n = min(len(names), a.max_eps) if a.max_eps else len(names)
            tokf = np.load(LR_STORE / f"tok_{size}.npy", mmap_mode="r")
            ds, idx = None, None
            if a.row == "B":
                ds = R.dataset(LR_DATA, f"{size}_long")
                idx_all = [ds.video_names.index(x) for x in names[:n]]
            px = np.full((n, T_LONG), np.nan)
            rmean = np.full((n, T_LONG, P.VIS), np.nan, np.float32)
            for s in range(0, n, a.bs):
                e = min(n, s + a.bs)
                tok = torch.from_numpy(np.ascontiguousarray(tokf[s:e])).to(dev)
                if a.row == "B":
                    idx = idx_all[s:e]
                r = R.roll(tok, raw[s:e], ds, idx)
                rmean[s:e, :C4] = P.mean_token(tok[:, :C4]).cpu().numpy()
                rmean[s:e, C4:C4 + H] = r.mean(2).cpu().numpy()
                rr = r.cpu().numpy()
                for i in range(e - s):
                    px[s + i, C4:C4 + H] = VR.count(VR.draw(decs[int(nums[s + i]) % 2], rr[i], dev), pool)
                    if size in VIDEO and (s + i) in VIDEO[size]:
                        arr[f"video_tokens/{size}/{s + i}"] = np.concatenate([np.asarray(tokf[s + i, :C4], np.float32), rr[i]]).astype(np.float16)
            arr[f"px/roll/{size}"], arr[f"roll_mean/{size}"], arr[f"names/{size}"] = px, rmean, np.array(names[:n])
            print(f"[{a.row}_s{a.seed} {size}] {n} episodes ({time.time() - t0:.0f} s)", flush=True)
    finally:
        if pool is not None:
            pool.shutdown()
    meta = {"row": a.row, "seed": a.seed, "checkpoint": str(R.wpath), "checkpoint_sha256": R.sha, "V-repro": vr, "prep_sha256": prep_sha, "H": H, "c": C4,
            "frames": [C4, C4 + H - 1], "device": P.FC.device_record(a.device), "host": os.uname().nodename, "torch": torch.__version__, "max_eps": a.max_eps,
            "stats_sha256": P.sha256(P.STATS), "decoders_sha256": {q: P.sha256(Path(P.DEC) / f"D{q}" / "decoder.pt") for q in (0, 1)},
            "code_sha256": {"lr_eval.py": P.sha256(__file__)}, "seconds": round(time.time() - t0, 1), "utc": utc()}
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(out) + ".tmp.npz"
    np.savez(tmp, meta=np.array(json.dumps(meta, default=str)), **arr)
    os.replace(tmp, out)
    print(f"wrote {out} (V-repro passed {vr['passed']})", flush=True)
    return 0


# ------------------------------------------------------------------ report
def window_sums(x, w):
    lo, hi = WINDOWS[w]
    return x[..., C4 - 1 + lo: C4 - 1 + hi + 1]


def quantities(px_roll_s, px_ed_s, real_s, real_e, Ws, We):
    """per draw (rows of Ws / We): P(k), d(k), for k = 1..50 -> arrays (draws + 1, 50)"""
    sl = slice(C4, C4 + H)
    num = Ws @ np.nan_to_num(px_roll_s[:, sl])
    den = Ws @ px_ed_s[:, sl]
    Rs, Re = Ws @ real_s[:, sl], We @ real_e[:, sl]
    return num / den, np.abs(np.log(Rs / Re))


def u_windows(g, d):
    return {w: g[:, lo - 1: hi].sum(1) / d[:, lo - 1: hi].sum(1) for w, (lo, hi) in WINDOWS.items()}


def mark(D, uc, ub):
    from m4_report import band
    b = band(D)
    v, lo, hi = b["value"], b["lo"], b["hi"]
    if None in (v, lo, hi) or not uc or not ub:
        return "가르지 못함", b
    if v >= 0.10 and lo > 0 and max(uc) < min(ub):
        return "C 가 덜 옮긴다", b
    if abs(v) < 0.05 and -0.10 <= lo and hi <= 0.10:
        return "다르지 않다", b
    if v <= -0.10 and hi < 0 and min(uc) > max(ub):
        return "C 가 더 옮긴다", b
    return "가르지 못함", b


def vcont(sizes, path=None):
    """design 5 V-cont: W1 u_C and u_B of the new data beside the mid4 follow-up's rollout u on the current data (m4f_values.json: C = the mean of the three
    seed values C_u_roll, B = base_u_roll "DINO-WM mid4"); a difference over 0.10 adds the note (narrative, never stops the verdict)"""
    path = Path(path or M4F_VALUES)
    if not path.exists():
        return {"file": str(path), "present": False}
    old = json.load(open(path))["sizes"]
    out = {"file": str(path), "present": True, "tol": V_CONT, "sizes": {}}
    for s, rec in sizes.items():
        o = old.get(CUR_SET[s])
        if o is None:
            continue
        cv = [o["seeds"][k]["C_u_roll"]["value"] for k in sorted(o["seeds"]) if o["seeds"][k].get("C_u_roll", {}).get("value") is not None]
        old_c = float(np.mean(cv)) if cv else None
        old_b = o["base_u_roll"]["DINO-WM mid4"]["value"]
        new = {r: (rec["row_values"][r]["W1"]["u"]["value"] if rec["row_values"][r]["W1"].get("read") else None) for r in ("C", "B")}
        diff = {r: (None if new[r] is None or ov is None else float(new[r] - ov)) for r, ov in (("C", old_c), ("B", old_b))}
        note = any(v is not None and abs(v) > V_CONT for v in diff.values())
        out["sizes"][s] = {"current_set": CUR_SET[s], "new_W1": new, "current": {"C": old_c, "B": old_b}, "new_minus_current": diff,
                           "note": "새 data 의 W1 이 지금 data 와 다르다" if note else None}
    return out


def cmd_report(a):
    import m4_report as R4
    out = LR_RUNS / "report"
    if (out / "values.json").exists():
        raise SystemExit(f"{out}/values.json exists: never overwritten")
    prep = {s: np.load(LR_STORE / f"prep_{s}.npz", allow_pickle=False) for s in SIZES if (LR_STORE / f"prep_{s}.npz").exists()}
    files = {(r, k): LR_RUNS / "eval" / f"{r}_s{k}.npz" for r in SEEDS for k in SEEDS[r]}
    ev = {rk: np.load(p, allow_pickle=False) for rk, p in files.items() if p.exists()}
    meta = {rk: json.loads(str(z["meta"])) for rk, z in ev.items()}
    V = {"utc": utc(), "sizes_prepared": sorted(prep), "rows_present": sorted(f"{r}_s{k}" for r, k in ev), "checks": {}, "sizes": {}, "marks": {}}
    for rk, m in meta.items():
        V["checks"][f"V-repro {rk[0]}_s{rk[1]}"] = m["V-repro"]
    # per set and window: V-read-long, V-real
    vset = {}
    for s, z in prep.items():
        vset[s] = {}
        for w in WINDOWS:
            ed, rl = window_sums(z["px_encdec"], w), window_sums(z["px_real"], w)
            ratio = float(ed.sum() / rl.sum())
            share = float((rl >= 6).mean())
            vset[s][w] = {"V-read-long": ratio, "V-read-long_passed": bool(VREAD[0] <= ratio <= VREAD[1]), "V-real_share": share, "V-real_passed": bool(share >= 0.90)}
    V["checks"]["sets"] = vset
    # G-long per row-seed and window on ind
    glong = {}
    if "ind" in prep:
        for rk, z in ev.items():
            if "px/roll/ind" not in z.files:
                continue
            glong[f"{rk[0]}_s{rk[1]}"] = {}
            for w in WINDOWS:
                e_ = abs(float(np.log(np.nansum(window_sums(z["px/roll/ind"], w)) / window_sums(prep["ind"]["px_encdec"][: len(z["px/roll/ind"])], w).sum())))
                glong[f"{rk[0]}_s{rk[1]}"][w] = {"e": e_, "passed": bool(e_ <= G_LONG)}
    V["checks"]["G-long"] = glong
    for s in [x for x in SMALL + LARGE if x in prep and EDGE[x] in prep]:
        ze, zs = prep[EDGE[s]], prep[s]
        ns, ne = len(zs["names"]), len(ze["names"])
        Ws, We = R4.weights_pair(ns, ne, DRAWS)
        sign = 1.0 if s in SMALL else -1.0
        rec = {"edge": EDGE[s], "episodes": ns, "edge_episodes": ne, "rows": {}, "d_k": None}
        useable = {w: vset[s][w]["V-read-long_passed"] and vset[s][w]["V-real_passed"] and vset[EDGE[s]][w]["V-read-long_passed"] and vset[EDGE[s]][w]["V-real_passed"]
                   for w in WINDOWS}
        rec["window_readable"] = useable
        seed_u = {}
        for rk, z in ev.items():
            if f"px/roll/{s}" not in z.files:
                continue
            P_, d = quantities(z[f"px/roll/{s}"], zs["px_encdec"][: ns], zs["px_real"], ze["px_real"], Ws, We)
            g = sign * np.log(P_)
            u = u_windows(g, d)
            lab = f"{rk[0]}_s{rk[1]}"
            seed_u[rk] = u
            rec["rows"][lab] = {"u_k": [R4.fl(x) for x in (g[0] / d[0])], "g_k": [R4.fl(x) for x in g[0]], "P_k": [R4.fl(x) for x in P_[0]],
                                "u": {w: R4.band(u[w]) for w in WINDOWS}}
            rec["d_k"] = [R4.fl(x) for x in d[0]]
        # copy: frame 3 held
        Pc = (Ws @ zs["px_encdec"][:, [C4 - 1]]) / (Ws @ zs["px_encdec"][:, C4:C4 + H])
        _, dc = quantities(np.repeat(zs["px_encdec"][:, [C4 - 1]], T_LONG, 1), zs["px_encdec"], zs["px_real"], ze["px_real"], Ws, We)
        uc = u_windows(sign * np.log(Pc), dc)
        rec["copy"] = {"u": {w: R4.band(uc[w]) for w in WINDOWS}}
        # rows: seed mean over the seeds that pass G-long in that window
        rows = {}
        for row in ("B", "C", "M"):
            rows[row] = {}
            for w in WINDOWS:
                ks = [k for (r, k) in seed_u if r == row and glong.get(f"{r}_s{k}", {}).get(w, {}).get("passed")]
                need = 2 if row in ("B", "C") else 1
                if len(ks) < need:
                    rows[row][w] = {"read": False, "reason": "읽지 않음 (범위 안 gate, " + w + ")", "seeds": ks}
                    continue
                mean = np.mean([seed_u[(row, k)][w] for k in ks], 0)
                rows[row][w] = {"read": True, "seeds": ks, "seeds_out": [k for k in SEEDS[row] if k not in ks], "u": R4.band(mean),
                                "seed_values": {str(k): R4.fl(seed_u[(row, k)][w][0]) for k in ks}, "_draws": mean}
        rec["row_values"] = {r: {w: {k: v for k, v in x.items() if k != "_draws"} for w, x in rows[r].items()} for r in rows}
        # D_W = u_B - u_C and the marks; M vs C (narrative)
        rec["D_B_minus_C"], rec["D_M_minus_C"] = {}, {}
        for w in WINDOWS:
            if not useable[w]:
                why = "읽지 않음 (끝 크기)" if not (vset[EDGE[s]][w]["V-read-long_passed"] and vset[EDGE[s]][w]["V-real_passed"]) else "읽지 않음 (V-read 나 V-real)"
                V["marks"].setdefault(s, {})[w] = why
                continue
            for other, key in (("B", "D_B_minus_C"), ("M", "D_M_minus_C")):
                if rows[other][w]["read"] and rows["C"][w]["read"]:
                    D = rows[other][w]["_draws"] - rows["C"][w]["_draws"]
                    m, b = mark(D, list(rows["C"][w]["seed_values"].values()), list(rows[other][w]["seed_values"].values()))
                    rec[key][w] = {"D": b, "mark": m}
                    if other == "B":
                        V["marks"].setdefault(s, {})[w] = m
                elif other == "B":
                    V["marks"].setdefault(s, {})[w] = rows["C"][w].get("reason") if not rows["C"][w]["read"] else rows["B"][w].get("reason")
        V["sizes"][s] = rec
    V["checks"]["V-cont"] = vcont(V["sizes"])
    gen = json.load(open(LR_RUNS / "prep.json")).get("generation", {}) if (LR_RUNS / "prep.json").exists() else {}
    V["generation"] = gen
    V["h_long_inputs"] = {"size": "a420", "W3": V["marks"].get("a420", {}).get("W3"), "W2": V["marks"].get("a420", {}).get("W2"), "W1": V["marks"].get("a420", {}).get("W1"),
                          "a420_unread_generation": gen.get("a420", {}).get("unread_generation"), "a160_unread_generation": gen.get("a160", {}).get("unread_generation")}
    V["code_sha256"] = {"lr_eval.py": _sha(__file__), "m4_report.py": _sha(R4.__file__)}
    out.mkdir(parents=True, exist_ok=True)
    (out / "values.json").write_text(json.dumps(V, indent=1, ensure_ascii=False))
    (out / "tables.md").write_text(tables(V))
    print(f"wrote {out}/values.json", flush=True)
    return 0


def _sha(p):
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def tables(V):
    fm = lambda x: "–" if x is None else f"{x:.3f}"
    L = ["# 긴 rollout: 표시 (설계 4–6절)", "", "D_W = u_B − u_C (양수면 C 가 덜 옮긴다). 판정 문장은 Designer, 봉인 읽기는 Analyst 가 낸다.", "",
         "| size | W1 | W2 | W3 |", "|---|---|---|---|"]
    for s, m in V["marks"].items():
        L.append(f"| {s} | " + " | ".join(m.get(w, "–") for w in WINDOWS) + " |")
    L += ["", "| size | row | W1 u | W2 u | W3 u |", "|---|---|---|---|---|"]
    for s, rec in V["sizes"].items():
        for r, ws in rec["row_values"].items():
            L.append(f"| {s} | {r} | " + " | ".join(fm(ws[w]["u"]["value"]) if ws[w].get("read") else ws[w].get("reason", "–") for w in WINDOWS) + " |")
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------ video
def cmd_video(a):
    import torch
    P, TR, MM, TC, T = env_setup()
    sys.path.insert(0, str(P.ROOT / "results" / "video_tools"))
    import vt_cloth as VT
    import lc6p_decoder as D
    import lc6p_vread as VR
    from cloth_size_eval import to_u8
    MV, MC, vt_png = VT.MV, VT.MC, VT.vt_png
    MV.FPS, MV.HOLD = MC.FPS, MC.HOLD
    out = LR_RUNS / "videos" if not a.out else Path(a.out)
    if (out / "videos.json").exists():
        raise SystemExit(f"{out}/videos.json exists: never overwritten")
    dev = torch.device("cpu")
    torch.set_num_threads(a.threads)
    S, cfg = TC.load_cfg()
    base = TC.make_dataset(cfg, "ind_train")
    stats = (base.action_mean, base.action_std)
    decs = {q: D.load_decoder(Path(P.DEC) / f"D{q}" / "decoder.pt", dev) for q in (0, 1)}
    panels = [("DINO-WM mid4 (B)", "B"), ("PT-C mid4 (C)", "C"), ("M", "M")]
    ev = {r: np.load(LR_RUNS / "eval" / f"{r}_s{VIDEO_SEEDS[r]}.npz", allow_pickle=False) for _, r in panels
          if (LR_RUNS / "eval" / f"{r}_s{VIDEO_SEEDS[r]}.npz").exists()}
    vids, pngs = [], {}
    (out / "half_speed").mkdir(parents=True, exist_ok=True)
    for size, rows in VIDEO.items():
        prp = LR_STORE / f"prep_{size}.npz"
        if not prp.exists():
            continue
        pz = np.load(prp, allow_pickle=False)
        ds = long_dataset(cfg, LR_DATA, size, stats)
        for r in rows:
            if r >= len(pz["names"]):
                continue
            nm, q = str(pz["names"][r]), int(pz["numbers"][r]) % 2
            gt = to_u8(ds.get_frames(ds.video_names.index(nm), RAW[: C4 + H])[0]["visual"])
            imgs = {lab: VR.draw(decs[q], np.asarray(ev[k][f"video_tokens/{size}/{r}"], np.float32), dev) for lab, k in panels
                    if k in ev and f"video_tokens/{size}/{r}" in ev[k].files}
            frames = []
            for t in range(C4 + H):
                row = [MV.label_box(gt[t], ["GT", f"{size} k={max(0, t - C4 + 1)}"])]
                row += [MV.label_box(imgs[p][t], [p, "real" if t < C4 else "rollout"]) for p in imgs]
                frames.append(np.concatenate(row, 1))
            stem = f"{size}_{os.path.splitext(nm)[0]}_Bs{VIDEO_SEEDS['B']}_Cs{VIDEO_SEEDS['C']}_Ms{VIDEO_SEEDS['M']}"
            MV.write_mp4(frames, str(out / f"{stem}.mp4"))
            MV.write_mp4(frames, str(out / "half_speed" / f"{stem}.mp4"), repeat=2)
            for k in (9, 25, 50):
                pf = out / "png" / f"{stem}_k{k:02d}.png"
                eq = vt_png.save_png(frames[C4 - 1 + k], pf)
                pngs[str(pf.relative_to(out))] = {"sha256": vt_png.sha256(pf), "equal": eq, "k": k}
            vids.append({"size": size, "row": r, "episode": nm, "decoder_parity": q, "panels": ["GT"] + list(imgs), "video": f"{stem}.mp4"})
    res = {"videos": vids, "pngs": pngs, "seeds": VIDEO_SEEDS, "fps": MC.FPS, "frames": [0, C4 + H - 1], "code_sha256": {"lr_eval.py": P.sha256(__file__)}, "utc": utc()}
    (out / "videos.json").write_text(json.dumps(res, indent=1))
    print(f"wrote {out}", flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep")
    p.add_argument("--sizes", default=",".join(SIZES))
    p.add_argument("--device", default="cuda")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--n", type=int, default=50, help="N of the generation (for the status)")
    p.add_argument("--max_eps", type=int, default=0)
    p = sub.add_parser("eval")
    p.add_argument("--row", required=True, choices=("C", "M", "B"))
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--sizes", default=",".join(SIZES))
    p.add_argument("--device", default="cuda")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--bs", type=int, default=10)
    p.add_argument("--max_eps", type=int, default=0)
    p.add_argument("--out", default="")
    sub.add_parser("report")
    p = sub.add_parser("video")
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--out", default="")
    a = ap.parse_args(argv)
    return {"prep": cmd_prep, "eval": cmd_eval, "report": cmd_report, "video": cmd_video}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
