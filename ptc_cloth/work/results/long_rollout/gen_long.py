#!/usr/bin/env python3
"""gen_long.py: long cloth episodes for the long-rollout test (design results/lab/design/20261208_long_rollout/design.md 2, 13; Lab 2026-12-08; Coder).
A new file. The simulation, the rendering, the video format and the size specs are the cloth_sim code, imported and not changed (thread0-clothsim/repro/cloth_sim:
cloth_env.ClothMoveEnv, SIZES, ball_start, family_spec; cloth_env_ladder.register with the fitted ladder scales (the s of 0.10x and 4.2x used by ln1/a010 and pr420/a420);
actions.py constants and limits; gen_ladder.action_seed and stored_seeds; gen_dataset.write_video: 512 x 512, 16 fps, h264 crf 23).
Only the length changes (design 2):
  actions  N_ACT = 275 steps (276 raw frames, model frames 0-55 at frameskip 5; the 50-step rollout uses model frames 4-53). sample_long is actions_ood.sample_parts
           (noise scale 1) for n steps: the same random draws in the same order, the AR(1) noise and the drift MU from step N_ZERO = 3 on, the workspace limits and the
           sphere rule, the executed step stored. Design 13 (가): every 64-step part follows the same law and starts from the end position (the summed displacement d)
           and the end velocity (the AR(1) state) of the part before; the three still steps are only at the start. So the first 64 steps are bit for bit
           actions_ood.sample_parts of the same stream (checked by --vact), and the later parts continue them. MU is a constant of actions.py (no random drift is drawn).
  clip     design 13 (나): no threshold. Per episode the steps changed by the workspace limits or the sphere rule (actions_ood.clipped_steps' rule) are counted, over all
           steps and over the first 64; --status gives the median fraction per size.
  unstable design 13 (다): one attempt only (cloth_env healthy: NaN, out of the scene, stretched over 60 times, inside the sphere). An unstable episode is not drawn
           again: <split>/.unstable/episode_<i>.json (seed, reason, the step). A size whose unstable episodes are over 30 % of N is "읽지 않음 (생성)"; --status writes it.
Sizes (design 2), in the order of the seed number s_idx: a010 (0.10x), a026, a040, a060, ind (1.00x), a160, a200, a248, a420 (4.2x).
Seeds (design 13): reset seed = 90,000,000 + 100,000 * s_idx + i; x0 = the first uniform draw of default_rng(seed) in the size's x0 range; actions from
  default_rng(gen_ladder.action_seed(seed, 1)) = [seed, 17, 10] (the stream rule of the ladder and the 4.2x pairs). --check_seeds compares the candidates with every
  stored seed of cloth_sim, cloth_sim_action_ood(_prime), cloth_sim_ladder, cloth_sim_pairs, cloth_sim_pairs_42, cloth_sim_pairs_42b and with the new folder (every
  stored seed must be the seed of its file); an overlap is rc 1.
Order of work (--claim): the number i of every size before i + 1, the sizes of design 2's first group first (ind, a160, a420, a010, then a060, a026, a040, a200,
  a248), so that a run stopped by the deadline has the same N in every size and the first group is never behind.
Per episode json: video_path, actions (executed, n x 8), commanded_actions, length (frames), n_steps, seed, action_seed, x0, size, s_idx, number, scale_s,
  cloth_dimx, cloth_dimy, n_attempts 1, clipped_steps (all), clipped_steps_first64, clip_fraction, gen_worker, gen_gpu_index, gen_gpu_name, gen_driver, gen_host,
  gen_utc, t_sim_s, t_enc_s.
Layout: <out>/<size>_long/episode_%05d.mp4, .meta/episode_%05d.json, .unstable/episode_%05d.json, <out>/.claim/<size>_long_episode_%05d.
usage:  python gen_long.py <out> --scales <ladder scale json> [--sizes ...] [--n 50] [--claim --name w1] [--worker 0 --workers 2]
        python gen_long.py <out> --check_seeds [--n 50]          the seed check (json, rc 1 on an overlap)
        python gen_long.py <out> --status [--n 50]               per size: made, unstable, to do, unread (over 30 %), median clip fraction
        python gen_long.py <out> --clean_claims [--n 50]         remove the claim files of unfinished episodes (no worker may run)
        python gen_long.py --vact [--n_check 200]                the first 64 steps of sample_long equal actions_ood.sample_parts (no pyflex needed)
        python gen_long.py <out> --bench --scales ... --sizes a010,a420 --n 5   five episodes per size into a bench folder (Hardware's N rule)
Needs pyflex and a GPU for rendering (CUDA_VISIBLE_DEVICES and EGL_GPU choose it), except --vact, --check_seeds, --status, --clean_claims.
"""
import argparse
import glob
import json
import os
import socket
import subprocess
import sys
import time

import numpy as np

os.environ.pop("DISPLAY", None)
ROOT = os.environ.get("DINO_WORK") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CLOTHSIM = os.environ.get("LR_CLOTHSIM") or os.path.join(ROOT, "thread0-clothsim", "repro", "cloth_sim")
sys.path.insert(0, CLOTHSIM)
from actions import KEEP_OUT, MU, N_ZERO, PHI, RHO, SCALE, SIGMA, SPHERE_CENTER, limits  # noqa: E402
import actions_ood as AO  # noqa: E402

SEED_BASE = 90_000_000
SIZE_ORDER = ("a010", "a026", "a040", "a060", "ind", "a160", "a200", "a248", "a420")   # s_idx
WORK_ORDER = ("ind", "a160", "a420", "a010", "a060", "a026", "a040", "a200", "a248")   # design 2: first group 1.00, 1.60, 4.2, 0.10, then the rest
LADDER = ("a010", "a420")
N_ACT = int(os.environ.get("LR_N_ACT", 275))
N_DEFAULT = 50
UNREAD_SHARE = 0.30
KIND = "long"
EXISTING_ROOTS = ("$DATA/data/cloth_sim", "$DATA/data/cloth_sim_action_ood", "$DATA/data/cloth_sim_action_ood_prime",
                  "$DATA/data/cloth_sim_ladder", "$DATA/data/cloth_sim_pairs/gen", "$DATA/data/cloth_sim_pairs_42/gen",
                  "$DATA/data/cloth_sim_pairs_42b/gen")


# ------------------------------------------------------------------ actions
def sample_long(rng, n=N_ACT, ball_y=0.616, z_red=-0.318, z_blue=0.306, x0=0.36):
    """actions_ood.sample_parts (k = 1) for n steps: {"actions", "commanded" (n, 8) float32, "noise", "commanded_f64", "executed_f64" (n, 2, 3)}"""
    noise = np.zeros((n, 2, 3))
    sd_e = (1.0 * SIGMA) * np.sqrt(1.0 - PHI**2)
    for t in range(N_ZERO, n):
        c = rng.standard_normal(3)
        u = rng.standard_normal((2, 3))
        e = np.sqrt(RHO) * c[None] + np.sqrt(1.0 - RHO)[None] * u
        noise[t] = PHI * noise[t - 1] + sd_e[None] * e
    commanded = noise.copy()
    commanded[N_ZERO:] += MU[None]
    raw = commanded.copy()
    lo, hi = limits(ball_y, z_red, z_blue)
    start = np.array([[x0, ball_y, z_red], [x0, ball_y, z_blue]])
    d = np.zeros((2, 3))
    for t in range(n):
        new = np.clip(d + SCALE * raw[t], lo, hi)
        for b in range(2):
            v = start[b] + new[b] - SPHERE_CENTER
            r = np.linalg.norm(v)
            if r < KEEP_OUT:
                new[b] = SPHERE_CENTER + v * (KEEP_OUT / r) - start[b]
        raw[t] = (new - d) / SCALE
        d = new
    return {"actions": pack(raw), "commanded": pack(commanded), "noise": noise, "commanded_f64": commanded, "executed_f64": raw}


def pack(step):
    a = np.zeros((len(step), 8), dtype=np.float32)
    a[:, [3, 7]] = 1.0
    a[:, 0:3] = step[:, 0]
    a[:, 4:7] = step[:, 1]
    return a


def clipped(parts, atol=1e-12):
    """actions_ood.clipped_steps' rule for any length: (n,) bool"""
    return (np.abs(parts["executed_f64"] - parts["commanded_f64"]) > atol).reshape(len(parts["executed_f64"]), -1).any(1)


def vact(n_check=200):
    """the first 64 steps of sample_long are actions_ood.sample_parts of the same stream, bit for bit, for n_check seeds and three ball starts"""
    starts = ((0.616, -0.318, 0.306, 0.36), (0.45, -0.2, 0.2, 0.30), (0.774, -0.45, 0.45, 0.44))
    bad = []
    for j in range(n_check):
        st = starts[j % 3]
        a = AO.sample_parts(np.random.default_rng([SEED_BASE + j, 17, 10]), 1.0, *st)
        b = sample_long(np.random.default_rng([SEED_BASE + j, 17, 10]), N_ACT, *st)
        ok = all(np.array_equal(a[k], b[k][: AO.N_STEPS]) for k in ("actions", "commanded", "noise", "commanded_f64", "executed_f64"))
        ok = ok and np.array_equal(AO.clipped_steps(a), clipped(b)[: AO.N_STEPS])
        if not ok:
            bad.append(j)
    return {"checked": n_check, "n_steps": N_ACT, "first64_equal": not bad, "differ": bad[:20], "passed": not bad}


# ------------------------------------------------------------------ names, seeds
def reset_seed(size, i):
    return SEED_BASE + 100_000 * SIZE_ORDER.index(size) + int(i)


def split_dir(out, size):
    return os.path.join(out, f"{size}_{KIND}")


def paths(out, size, i):
    d = split_dir(out, size)
    return d, os.path.join(d, f"episode_{i:05d}.mp4"), os.path.join(d, ".meta", f"episode_{i:05d}.json")


def unstable_path(out, size, i):
    return os.path.join(split_dir(out, size), ".unstable", f"episode_{i:05d}.json")


def is_done(out, size, i):
    _, mp4, meta = paths(out, size, i)
    return (os.path.exists(mp4) and os.path.exists(meta)) or os.path.exists(unstable_path(out, size, i))


def stored_seeds(root):
    """{split: [seed]} of the splits below root, read as gen_ladder.stored_seeds reads them (metadata.pt with torch, else the .meta json files); written here
    because importing gen_ladder needs pyflex (cloth_env), and the seed check runs without it"""
    out = {}
    for d in sorted(glob.glob(os.path.join(root, "*", ""))):
        split = os.path.basename(os.path.dirname(d))
        mp = os.path.join(d, "metadata.pt")
        if os.path.exists(mp):
            import torch
            out[split] = [int(e["seed"]) for e in torch.load(mp, map_location="cpu", weights_only=True)]
        elif os.path.isdir(os.path.join(d, ".meta")):
            out[split] = [int(json.load(open(f))["seed"]) for f in sorted(glob.glob(os.path.join(d, ".meta", "episode_*.json")))]
    return out


def check_seeds(out, sizes, n, existing=EXISTING_ROOTS):
    cand = {reset_seed(s, i) for s in sizes for i in range(n)}
    old = {}
    for root in existing:
        if os.path.isdir(root):
            old[root] = {s for v in stored_seeds(root).values() for s in v}
    new, wrong = {}, []
    for f in sorted(glob.glob(os.path.join(out, f"*_{KIND}", ".meta", "episode_*.json"))):
        j = json.load(open(f))
        i = int(os.path.basename(f)[len("episode_"):-len(".json")])
        new[(j["size"], i)] = int(j["seed"])
        if int(j["seed"]) != reset_seed(j["size"], i):
            wrong.append(f)
    return {"seed_base": SEED_BASE, "candidates": len(cand), "candidate_range": [min(cand), max(cand)] if cand else None,
            "existing": {r: {"seeds": len(s), "range": [min(s), max(s)] if s else None, "overlap_with_candidates": len(cand & s)} for r, s in old.items()},
            "existing_roots_missing": [r for r in existing if not os.path.isdir(r)], "new_stored": len(new), "new_stored_with_a_wrong_seed": len(wrong)}


def overlap_of(res):
    return sum(v["overlap_with_candidates"] for v in res["existing"].values()) + res["new_stored_with_a_wrong_seed"]


# ------------------------------------------------------------------ status, claims
def status(out, sizes, n):
    res = {}
    for size in sizes:
        made, unstable, clip = 0, 0, []
        for i in range(n):
            _, mp4, meta = paths(out, size, i)
            if os.path.exists(mp4) and os.path.exists(meta):
                made += 1
                clip.append(json.load(open(meta))["clip_fraction"])
            elif os.path.exists(unstable_path(out, size, i)):
                unstable += 1
        res[size] = {"asked": n, "made": made, "unstable": unstable, "to_do": n - made - unstable, "unstable_share": unstable / n if n else None,
                     "unread_generation": bool(n and unstable / n > UNREAD_SHARE), "clip_fraction_median": float(np.median(clip)) if clip else None}
    return res


def tasks_of(sizes, n, first=0):
    order = [s for s in WORK_ORDER if s in sizes]
    return [(s, i) for i in range(first, first + n) for s in order]


def clean_claims(out, sizes, n):
    cd, k = os.path.join(out, ".claim"), 0
    if not os.path.isdir(cd):
        return 0
    for size, i in tasks_of(sizes, n):
        f = os.path.join(cd, f"{size}_{KIND}_episode_{i:05d}")
        if os.path.exists(f) and not is_done(out, size, i):
            os.remove(f)
            k += 1
    return k


def gpu_info():
    idx = os.environ.get("EGL_GPU") or (os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0]) or "0"
    out = {"gen_gpu_index": idx, "gen_gpu_name": None, "gen_driver": None}
    try:
        t = subprocess.run(["nvidia-smi", "-i", str(idx), "--query-gpu=name,driver_version", "--format=csv,noheader"], capture_output=True, text=True, timeout=60).stdout.strip()
        if t:
            name, drv = [x.strip() for x in t.split(",")[:2]]
            out.update(gen_gpu_name=name, gen_driver=drv)
    except Exception:
        pass
    return out


# ------------------------------------------------------------------ one episode
def run_episode(env, size, seed, SIZES, ball_start):
    """one attempt: frames (n + 1, 512, 512, 3) uint8 (up to the failing step), parts, ok, info, the failing step"""
    import gen_ladder as G
    x0 = float(np.random.default_rng(seed).uniform(*SIZES[size]["x0"]))
    parts = sample_long(np.random.default_rng(G.action_seed(seed, 1.0)), N_ACT, *ball_start(size), x0=x0)
    env.reset(seed=seed, size=size, x0=x0)
    frames = [env.render()]
    ok, fail_step = env.healthy(), None
    if not ok:
        fail_step = 0
    for t in range(N_ACT):
        if not ok:
            break
        frames.append(env.step(parts["actions"][t]))
        ok = env.healthy()
        if not ok:
            fail_step = t + 1
    info = dict(env.info)
    info["fail"] = "" if ok else env.fail
    return np.stack(frames), parts, ok, info, fail_step, x0


def write_json(p, d):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + f".tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(d, f)
    os.replace(tmp, p)


def generate(a, sizes):
    import cloth_env as CE
    import cloth_env_ladder as L
    from gen_dataset import write_video
    need = [s for s in sizes if s in LADDER]
    if need:
        if not a.scales:
            raise SystemExit(f"--scales is needed for {need}")
        sc = L.load_scales(a.scales)
        L.register({s: sc[s] for s in need})
    if CE.N_FRAMES != 65:
        raise SystemExit("cloth_env.N_FRAMES is not 65: not the cloth_sim code this file was written for")
    env = CE.ClothMoveEnv()
    who = {"gen_worker": a.name or str(a.worker), "gen_host": socket.gethostname(), **gpu_info()}
    os.makedirs(a.out, exist_ok=True)
    logf = open(a.log or os.path.join(a.out, f"gen_log_{a.name or a.worker}.jsonl"), "a")
    tasks = tasks_of(sizes, a.n, a.first)
    if not a.claim:
        tasks = tasks[a.worker::a.workers]
    n_done = n_bad = 0
    t_start = time.time()
    for size, i in tasks:
        if is_done(a.out, size, i):
            continue
        if a.claim:
            cd = os.path.join(a.out, ".claim")
            os.makedirs(cd, exist_ok=True)
            try:
                os.close(os.open(os.path.join(cd, f"{size}_{KIND}_episode_{i:05d}"), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            except FileExistsError:
                continue
        seed = reset_seed(size, i)
        t0 = time.time()
        frames, parts, ok, info, fail_step, x0 = run_episode(env, size, seed, CE.SIZES, CE.ball_start)
        t_sim = time.time() - t0
        utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        if not ok:
            n_bad += 1
            write_json(unstable_path(a.out, size, i), {"size": size, "number": int(i), "seed": int(seed), "fail": info["fail"], "fail_step": fail_step, "attempts": 1,
                                                       "x0": round(x0, 5), "gen_utc": utc, **who})
            logf.write(json.dumps({"size": size, "i": i, "seed": seed, "unstable": True, "fail": info["fail"], "fail_step": fail_step, "t_sim": round(t_sim, 2)}) + "\n")
            logf.flush()
            continue
        d, mp4, meta = paths(a.out, size, i)
        t1 = time.time()
        if not a.bench_no_video:
            os.makedirs(d, exist_ok=True)
            write_video(mp4, frames)
        t_enc = time.time() - t1
        cl = clipped(parts)
        rec = dict(video_path=os.path.basename(mp4), actions=parts["actions"].tolist(), commanded_actions=parts["commanded"].tolist(), length=int(len(frames)),
                   n_steps=N_ACT, seed=int(seed), action_seed=[int(seed), 17, 10], x0=round(x0, 5), size=size, s_idx=SIZE_ORDER.index(size), number=int(i),
                   scale_s=float(CE.SIZES[size]["width"] / 0.609), cloth_dimx=int(info["cloth_dimx"]), cloth_dimy=int(info["cloth_dimy"]), n_attempts=1,
                   clipped_steps=int(cl.sum()), clipped_steps_first64=int(cl[:64].sum()), clip_fraction=float(cl.mean()), gen_utc=utc, t_sim_s=round(t_sim, 2),
                   t_enc_s=round(t_enc, 2), **who)
        if not a.bench_no_video:
            write_json(meta, rec)
        n_done += 1
        logf.write(json.dumps({"size": size, "i": i, "seed": seed, "unstable": False, "t_sim": round(t_sim, 2), "t_enc": round(t_enc, 2), "t_end": round(time.time(), 2)}) + "\n")
        logf.flush()
        if n_done % 10 == 0:
            print(f"[{who['gen_worker']}] {n_done} episodes, {n_bad} unstable, {(time.time() - t_start) / n_done:.1f} s/episode", flush=True)
    print(f"[{who['gen_worker']}] done: {n_done} episodes, {n_bad} unstable, {time.time() - t_start:.0f} s", flush=True)
    return 0


def bench(a, sizes):
    """five (--n) episodes per size into the bench folder (a new folder), then the times per size from the log"""
    if os.path.exists(os.path.join(a.out, "bench.json")):
        raise SystemExit(f"{a.out}/bench.json exists")
    a.claim, a.worker, a.workers, a.first = False, 0, 1, 0
    a.log = os.path.join(a.out, "gen_log_bench.jsonl")
    generate(a, sizes)
    rows = [json.loads(x) for x in open(a.log)]
    res = {"n_steps": N_ACT, "frames": N_ACT + 1, "per_size": {}}
    for s in sizes:
        r = [x for x in rows if x["size"] == s]
        ok = [x for x in r if not x["unstable"]]
        res["per_size"][s] = {"episodes": len(r), "unstable": len(r) - len(ok), "t_sim_mean": float(np.mean([x["t_sim"] for x in ok])) if ok else None,
                              "t_enc_mean": float(np.mean([x["t_enc"] for x in ok])) if ok else None}
    tt = [x["t_sim"] + x.get("t_enc", 0) for x in rows]
    res["seconds_per_episode_mean"] = float(np.mean(tt)) if tt else None
    res["gpu"] = gpu_info()
    write_json(os.path.join(a.out, "bench.json"), res)
    print(json.dumps(res), flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    ap.add_argument("out", nargs="?", default="")
    ap.add_argument("--scales", default="")
    ap.add_argument("--sizes", default=",".join(SIZE_ORDER))
    ap.add_argument("--n", type=int, default=N_DEFAULT)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--claim", action="store_true")
    ap.add_argument("--name", default="")
    ap.add_argument("--log", default="")
    ap.add_argument("--check_seeds", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--clean_claims", action="store_true")
    ap.add_argument("--vact", action="store_true")
    ap.add_argument("--n_check", type=int, default=200)
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--bench_no_video", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    sizes = [s for s in a.sizes.split(",") if s]
    bad = [s for s in sizes if s not in SIZE_ORDER]
    if bad:
        raise SystemExit(f"unknown sizes {bad}")
    if a.vact:
        r = vact(a.n_check)
        print(json.dumps(r), flush=True)
        return 0 if r["passed"] else 1
    if not a.out:
        raise SystemExit("the output folder is needed")
    if a.check_seeds:
        r = check_seeds(a.out, sizes, a.n)
        print(json.dumps(r), flush=True)
        return 1 if overlap_of(r) else 0
    if a.status:
        print(json.dumps(status(a.out, sizes, a.n)), flush=True)
        return 0
    if a.clean_claims:
        print(json.dumps({"removed": clean_claims(a.out, sizes, a.n)}), flush=True)
        return 0
    if a.bench:
        return bench(a, sizes)
    return generate(a, sizes)


if __name__ == "__main__":
    sys.exit(main())
