"""In-range rollout quality, Stage 0: V-enc, the four ladders and the checks of 5.3 on real frames (design results/lab/design/20261202_inrange_rollout_quality/design.md
5, 9, 12, 13; Engineer criteria results/lab/shared/engineer/20261202_inrange_rollout_quality.md; Coder 2026-12-02). dino_wm env, cwd thread0-clothsize with
repro/env.sh sourced, CPU (CUDA_VISIBLE_DEVICES=), torch threads --threads (default 6). No model value. Values go to files only.

Frames: the nine in-range test sets (nine/<size>), the counts.npz episodes 0..99 in order, model steps k = 4..12 (raw 5k), the token path of lc6p_evaltok (imported
  unchanged: lc6p_common.eval_dataset with the all9-lr transform and the ind_train action statistics, ACWMPhysDataset.get_frames of all the episode's frames as
  predictor_long.Frames does, then the raw frames 5k picked); a ladder changes the [-1, 1] 224 x 224 frame there, before DINOv2's Resize, and the changed frame is
  encoded on the CPU by lc6p_common.encode (the cache's expression, float16).
Regions: cloth_size_eval2.objects of cloth_size_eval.to_u8 of the real frame (equality with eval_sets.h5 pixels is recorded) -> rq_common.regions.
y = the Stage 0 evaluation tokens (data_ssd/lc6_patch/evaltok, float16 -> float32). Statistics: data_ssd/lc6_patch/token_stats.npz for every row (design 12 4).
  venc     unchanged frames of episodes 0..19 of the nine sets encoded on the CPU vs the evaluation tokens: D_all mean <= 1e-4 and the largest per-cell 1 - cos <= 1e-3
           -> <out>/venc.json (+ venc.npz per (set, episode, step) D_all and the largest cell value)
  ladders  refuses unless venc passed (design 5.1). Per set (resumable: a set whose file exists is skipped) -> <out>/sets/<set>.npz:
           blur1, blur2, blur4 (rq_common.blur, sigma 1, 2, 4 pixels), erase (rq_common.erase, grown 3 pixels), swap (the partner episode's evaluation token at step k,
           rq_common.swap_partner on counts.npz px), tblur (rq_common.tblur of the evaluation token), copy (Real-copy: the evaluation token of step 3) -> the
           rq_common.measure sums per (episode, step) for each; regions C, B (100, 9, 196); partner indices; V-sep: the ladder tokens drawn by the decoder pair
           D_(n mod 2) (lc6p_vread.draw, counted by lc6p_vread.count), px per (episode, step), and the pair's px of the real tokens (vread.npz px_pair)
  judge    pools per size (rq_common.pooled; swap over the paired cells), the swap shortage (paired cells < half), V-blur, V-swap, V-erase (5.3 with V-enc's
           D_all mean), the V-sep table (mean |ln(px_ladder / px_pair)|) -> <out>/stage0.json, stage0.md. A non-finite ladder value stops the judge (design 14:
           a code error)
usage (cwd thread0-clothsize, source repro/env.sh): CUDA_VISIBLE_DEVICES= python -I $DINO_WORK/results/rollout_quality/rq_stage0.py venc|ladders|judge
        [--out runs/rollout_quality/stage0] [--threads 6] [--sets nine/ind,...] [--max_eps N (tests)] [--workers 6]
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
import rq_common as Q  # noqa: E402

ROOT = Path(os.environ.get("LP_ROOT") or os.environ.get("DINO_WORK") or HERE.parents[1])
sys.path.insert(0, str(ROOT / "results" / "lc6_patch"))
import lc6p_common as P  # noqa: E402

OUT = Path(os.environ.get("RQ_RUNS") or ROOT / "runs" / "rollout_quality") / "stage0"
STEPS = list(range(4, 13))
RAW = [5 * k for k in STEPS]
SIGMAS = (1, 2, 4)
VENC_EPS, VENC_DALL, VENC_CELL = 20, 1e-4, 1e-3
LADDERS = ("blur1", "blur2", "blur4", "erase", "swap", "tblur", "copy")
ENCODED = ("blur1", "blur2", "blur4", "erase")
DRAWN = ("blur1", "blur2", "blur4", "erase", "swap", "tblur")
VSWAP_FACTOR, VSWAP_SEP, VSWAP_SHORT_MAX = 100.0, 2.0, 2


def sha256(p):
    return P.sha256(p)


def nine():
    return [f"nine/{s}" for s in P.L.NINE]


class Source:
    """the frames, masks and evaluation tokens of the nine sets (the lc6p_evaltok path)"""

    def __init__(self, threads):
        import torch
        torch.set_num_threads(threads)
        self.torch = torch
        TC = P.dino_env()
        from cloth_size_eval import to_u8
        from cloth_size_eval2 import objects
        self.to_u8, self.objects = to_u8, objects
        _, cfg = TC.load_cfg()
        base = TC.make_dataset(cfg, "ind_train")
        self.cfg, self.stats_act = cfg, (base.action_mean, base.action_std)
        self.enc, self.resize = P.encoder_and_resize(cfg, "cpu")
        self.ev = json.load(open(P.EVTOK / "index.json"))
        self.counts = np.load(P.COUNTS, allow_pickle=False)
        self.ds = {}

    def names(self, key):
        names = [str(x) for x in self.counts[f"names/{key}"]]
        if self.ev["sets"][key]["names"] != names:
            raise SystemExit(f"{key}: the token index names differ from counts.npz")
        return names

    def tokens(self, key):
        return np.load(P.EVTOK / self.ev["sets"][key]["file"], mmap_mode="r")

    def vis(self, key, name):
        """(9, 3, 224, 224) float32 frames of steps 4..12 (all frames read as predictor_long.Frames, then the raw 5k picked)"""
        from predictor_long import n_obs_of
        if key not in self.ds:
            self.ds[key] = P.eval_dataset(self.cfg, key, self.stats_act)
        d = self.ds[key]
        i = d.video_names.index(name)
        v = d.get_frames(i, range(n_obs_of(d, i)))[0]["visual"]
        assert v.shape[0] == P.T_RAW, v.shape
        return v[RAW].float()

    def masks(self, vis):
        u8 = self.to_u8(vis)
        _, m = self.objects(u8)
        return u8, np.asarray(m, bool)

    def encode(self, vis):
        """float32 numpy or tensor (n, 3, 224, 224) -> float16 tokens (n, 196, 384) numpy (lc6p_common.encode on the CPU)"""
        t = self.torch.as_tensor(np.asarray(vis, np.float32))
        return P.encode(self.enc, self.resize, t, "cpu", bs=64).numpy()


def cmd_venc(a):
    out = Path(a.out)
    if (out / "venc.json").exists():
        raise SystemExit(f"{out}/venc.json exists: never overwritten")
    src = Source(a.threads)
    n_e = min(VENC_EPS, a.max_eps) if a.max_eps else VENC_EPS
    arr, t0 = {}, time.time()
    for key in a.sets:
        names = src.names(key)
        tok = src.tokens(key)
        dall, cmax = np.full((n_e, 9), np.nan), np.full((n_e, 9), np.nan)
        for e in range(n_e):
            mine = src.encode(src.vis(key, names[e])).astype(np.float32)
            ref = np.asarray(tok[e][RAW], np.float32)
            for j in range(9):
                d = Q.one_minus_cos(mine[j], ref[j])
                dall[e, j], cmax[e, j] = d.mean(), d.max()
        arr[f"D_all/{key}"], arr[f"cell_max/{key}"] = dall, cmax
        print(f"venc {key}: {n_e} episodes ({time.time() - t0:.0f} s)", flush=True)
    dm = float(np.mean([arr[f"D_all/{k}"].mean() for k in a.sets]))
    cm = float(max(arr[f"cell_max/{k}"].max() for k in a.sets))
    res = {"D_all_mean": dm, "cell_max": cm, "rule": f"D_all mean <= {VENC_DALL} and largest cell 1 - cos <= {VENC_CELL}", "passed": bool(dm <= VENC_DALL and cm <= VENC_CELL),
           "episodes": n_e, "sets": a.sets, "full": bool(a.sets == nine() and n_e == VENC_EPS), "seconds": round(time.time() - t0, 1), "threads": a.threads,
           "inputs_sha256": {"evaltok_index": sha256(P.EVTOK / "index.json"), "counts": sha256(P.COUNTS)}, "code_sha256": code_sha()}
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "venc.npz", **arr)
    P.write_json(out / "venc.json", res)
    print(f"wrote {out / 'venc.json'}", flush=True)
    return 0


def code_sha():
    import lc6p_evaltok
    import lc6p_vread
    d = {"rq_common.py": Q.__file__, "rq_stage0.py": __file__, "lc6p_common.py": P.__file__, "lc6p_evaltok.py": lc6p_evaltok.__file__, "lc6p_vread.py": lc6p_vread.__file__}
    return {k: sha256(v) for k, v in d.items()}


def cmd_ladders(a):
    out = Path(a.out)
    vj = out / "venc.json"
    if not (vj.exists() and json.load(open(vj))["passed"]):
        raise SystemExit(f"{vj} missing or not passed: no ladder values (design 5.1)")
    import lc6p_decoder as D
    import lc6p_vread as VR
    from concurrent.futures import ProcessPoolExecutor
    src = Source(a.threads)
    stats = P.load_stats()
    st = {k: np.asarray(stats[k], np.float64) for k in ("token_mean", "token_std", "mean_mean", "mean_std")}
    decs = {p: D.load_decoder(Path(a.dec_dir) / f"D{p}" / "decoder.pt", "cpu") for p in (0, 1)}
    vread = np.load(Path(a.vread), allow_pickle=False)
    h5 = __import__("h5py").File(P.EVAL_H5, "r")
    pool = ProcessPoolExecutor(a.workers) if a.workers > 1 else None
    (out / "sets").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    try:
        for key in a.sets:
            f = out / "sets" / f"{key.replace('/', '__')}.npz"
            if f.exists():
                continue
            names = src.names(key)
            n_e = min(len(names), a.max_eps) if a.max_eps else len(names)
            num = np.array(src.ev["sets"][key]["numbers"][:n_e])
            tok = src.tokens(key)
            px = np.asarray(src.counts[f"px/{key}"], np.float64)[:n_e]
            partner = np.stack([Q.swap_partner(px[:, k], num) for k in STEPS], 1)          # (n_e, 9)
            S = {lad: Q.empty((n_e, 9)) for lad in LADDERS}
            Creg, Breg = np.zeros((n_e, 9, 196), bool), np.zeros((n_e, 9, 196), bool)
            pxl = {lad: np.full((n_e, 9), np.nan) for lad in DRAWN}
            h5_equal = np.zeros((n_e, 9), bool)
            pix = h5[key]["pixels"]
            for e in range(n_e):
                vis = src.vis(key, names[e])
                u8, masks = src.masks(vis)
                h5_equal[e] = [np.array_equal(u8[j], pix[e * P.T_RAW + RAW[j]]) for j in range(9)]
                y = np.asarray(tok[e][RAW], np.float32)
                regs = [Q.regions(masks[j]) for j in range(9)]
                for j in range(9):
                    Creg[e, j], Breg[e, j] = regs[j]
                v = vis.numpy()
                lad_tok = {f"blur{s}": src.encode(Q.blur(v, s)) for s in SIGMAS}
                lad_tok["erase"] = src.encode(Q.erase(v, masks))
                sw = np.full((9, 196, 384), np.nan, np.float32)
                for j, k in enumerate(STEPS):
                    if partner[e, j] >= 0:
                        sw[j] = np.asarray(tok[partner[e, j]][5 * k], np.float32)
                lad_tok["swap"] = sw
                lad_tok["tblur"] = np.stack([Q.tblur(y[j].astype(np.float16).astype(np.float32)) for j in range(9)]).astype(np.float32)
                lad_tok["copy"] = np.repeat(np.asarray(tok[e][15], np.float32)[None], 9, 0)
                for lad, t in lad_tok.items():
                    t32 = np.asarray(t, np.float32)
                    for j in range(9):
                        if lad == "swap" and partner[e, j] < 0:
                            continue
                        Q.put(S[lad], (e, j), Q.measure(t32[j], y[j], regs[j][0], regs[j][1], st))
                    if lad in DRAWN:
                        ok = np.isfinite(t32).all((1, 2))
                        if ok.any():
                            u8d = VR.draw(decs[int(num[e]) % 2], t32[ok], "cpu")
                            pxl[lad][e, ok] = VR.count(u8d, pool)
                if e % 10 == 9:
                    print(f"ladders {key}: {e + 1}/{n_e} episodes ({time.time() - t0:.0f} s)", flush=True)
            arr = {f"{lad}/{k}": S[lad][k] for lad in LADDERS for k in Q.KEYS}
            arr.update({f"px/{lad}": pxl[lad] for lad in DRAWN})
            arr.update(C=Creg, B=Breg, partner=partner, px_real=px[:, STEPS], px_pair=np.asarray(vread[f"px_pair/{key}"], np.float64)[:n_e][:, STEPS],
                       h5_equal=h5_equal, numbers=num)
            tmp = str(f) + ".tmp.npz"
            np.savez(tmp, **arr)
            os.replace(tmp, f)
            print(f"ladders {key}: done ({time.time() - t0:.0f} s)", flush=True)
    finally:
        h5.close()
        if pool is not None:
            pool.shutdown()
    meta = {"sets": a.sets, "max_eps": a.max_eps, "threads": a.threads, "seconds_this_call": round(time.time() - t0, 1), "venc_sha256": sha256(vj),
            "inputs_sha256": {"stats": sha256(P.STATS), "evaltok_index": sha256(P.EVTOK / "index.json"), "counts": sha256(P.COUNTS), "vread": sha256(a.vread),
                              "decoders": {p: sha256(Path(a.dec_dir) / f"D{p}" / "decoder.pt") for p in (0, 1)}}, "code_sha256": code_sha()}
    P.write_json(out / f"ladders_meta_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.json", meta)
    return 0


def size_of(key):
    return key.split("/")[1]


def judge(out, sets=None):
    """the per-size pooled ladder values and the checks of 5.3 -> dict (also used by rq_report)"""
    out = Path(out)
    vj = json.load(open(out / "venc.json"))
    sets = sets or nine()
    per, sep = {}, {}
    for key in sets:
        z = np.load(out / "sets" / f"{key.replace('/', '__')}.npz", allow_pickle=False)
        Sx = lambda lad: {k: z[f"{lad}/{k}"] for k in Q.KEYS}  # noqa: E731
        paired = np.asarray(z["partner"]) >= 0
        s = size_of(key)
        per[s] = {lad: Q.pooled(Sx(lad), paired if lad == "swap" else None) for lad in LADDERS}
        per[s]["swap_paired"] = int(paired.sum())
        per[s]["swap_cells"] = int(paired.size)
        per[s]["swap_short"] = bool(paired.sum() * 2 < paired.size)
        per[s]["h5_equal_frames"] = int(np.asarray(z["h5_equal"]).sum())
        per[s]["nonfinite"] = {lad: per[s][lad]["nonfinite"] for lad in LADDERS if not per[s][lad]["valid"]}
        pp = np.asarray(z["px_pair"], np.float64)
        sep[s] = {lad: float(np.nanmean(np.abs(np.log(np.asarray(z[f"px/{lad}"], np.float64) / pp)))) for lad in DRAWN}
    bad = {s: v["nonfinite"] for s, v in per.items() if v["nonfinite"]}
    if bad:
        raise SystemExit(f"non-finite ladder values {bad}: a code error, stop (design 14)")
    sizes = [size_of(k) for k in sets]
    lt = lambda *x: all(v is not None for v in x) and all(a < b for a, b in zip(x, x[1:]))  # noqa: E731  (a missing value fails the check)
    vb = all(lt(per[s]["blur1"]["b"], per[s]["blur2"]["b"], per[s]["blur4"]["b"]) and lt(per[s]["blur1"]["D_all"], per[s]["blur2"]["D_all"], per[s]["blur4"]["D_all"])
             for s in sizes)
    short = [s for s in sizes if per[s]["swap_short"]]
    vs = len(short) <= VSWAP_SHORT_MAX and all(per[s]["swap"]["D_C"] is not None and per[s]["swap"]["D_B"] is not None
                                                and per[s]["swap"]["D_C"] >= VSWAP_SEP * per[s]["swap"]["D_B"]
                                                and per[s]["swap"]["D_C"] >= VSWAP_FACTOR * vj["D_all_mean"] for s in sizes if s not in short)
    ve = all(per[s]["erase"]["D_B"] is not None and per[s]["erase"]["D_C"] is not None and per[s]["erase"]["D_B"] >= VSWAP_SEP * per[s]["erase"]["D_C"] for s in sizes)
    checks = {"V-blur": bool(vb), "V-swap": bool(vs), "V-erase": bool(ve)}
    ladder = {s: {"D_C_swap": per[s]["swap"]["D_C"], "D_B_erase": per[s]["erase"]["D_B"], "b1": per[s]["blur1"]["b"], "b2": per[s]["blur2"]["b"],
                  "swap_short": per[s]["swap_short"]} for s in sizes}
    return {"V-enc": {k: vj[k] for k in ("D_all_mean", "cell_max", "passed", "full")}, "checks": checks, "all_failed": not any(checks.values()),
            "swap_short_sizes": short, "per_size": per, "ladder": ladder, "V-sep": sep}


def cmd_judge(a):
    out = Path(a.out)
    for f in ("stage0.json", "stage0.md"):
        if (out / f).exists():
            raise SystemExit(f"{out / f} exists: never overwritten")
    res = judge(out, a.sets)
    res["inputs_sha256"] = {"venc.json": sha256(out / "venc.json")} | {p.name: sha256(p) for p in sorted((out / "sets").glob("*.npz"))}
    res["code_sha256"] = code_sha()
    P.write_json(out / "stage0.json", res)
    fm = lambda x: "–" if x is None else f"{x:.4g}"  # noqa: E731
    L = ["# Rollout quality Stage 0", "", f"V-enc: {'통과' if res['V-enc']['passed'] else '넘지 못함'} (D_all 평균 {fm(res['V-enc']['D_all_mean'])}, 칸 최대 {fm(res['V-enc']['cell_max'])})", "",
         "| check | 결과 |", "|---|---|"] + [f"| {k} | {'통과' if v else '넘지 못함'} |" for k, v in res["checks"].items()]
    L += ["", f"값 부족 (L-swap): {', '.join(res['swap_short_sizes']) or '없음'}", "", "| size | b σ1 | b σ2 | b σ4 | D_all σ1 | D_all σ2 | D_all σ4 | D_C swap | D_B swap | D_C erase | D_B erase | swap 짝 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s, v in res["per_size"].items():
        L.append(f"| {s} | {fm(v['blur1']['b'])} | {fm(v['blur2']['b'])} | {fm(v['blur4']['b'])} | {fm(v['blur1']['D_all'])} | {fm(v['blur2']['D_all'])} | {fm(v['blur4']['D_all'])} | "
                 f"{fm(v['swap']['D_C'])} | {fm(v['swap']['D_B'])} | {fm(v['erase']['D_C'])} | {fm(v['erase']['D_B'])} | {v['swap_paired']}/{v['swap_cells']} |")
    L += ["", "## V-sep (서술): mean |ln(px_ladder ÷ px_pair)|", "", "| size | " + " | ".join(DRAWN) + " |", "|---" * (len(DRAWN) + 1) + "|"]
    for s, v in res["V-sep"].items():
        L.append(f"| {s} | " + " | ".join(fm(v[l]) for l in DRAWN) + " |")
    (out / "stage0.md").write_text("\n".join(L) + "\n")
    print(f"wrote {out / 'stage0.json'}", flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    ap.add_argument("cmd", choices=("venc", "ladders", "judge"))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--sets", default=",".join(nine()))
    ap.add_argument("--max_eps", type=int, default=0)
    ap.add_argument("--dec_dir", default=str(P.DEC))
    ap.add_argument("--vread", default=str(P.RUNS / "stage0" / "vread.npz"))
    a = ap.parse_args(argv)
    a.sets = a.sets.split(",")
    return {"venc": cmd_venc, "ladders": cmd_ladders, "judge": cmd_judge}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
