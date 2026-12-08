"""PT-C mechanism: the rows of design 44.2 trained on a card outside this machine (F2c, LG, T1q8, T1p8, E3 seed 1, E6 seed 1; design
results/lab/design/20261208_ptc_mechanism/design.md 20, 44, 45; Lab and Designer 2026-12-08; Coder). dino_wm env. See ptc_cloth/OUTSIDE_RUNS_v2.md.

The rows train with their own code on this machine (pm_f2c.py, pm_lg.py, pm_t1.py, pm_e3.py, pm_e6.py, all through results/lc6_patch/lc6p_train.py after the
mid4 swap), which reads the mid4 inputs from M4_DATA (default $DINO_WORK/data_ssd/cloth_mid4). Outside, those inputs are made as follows (design 20.1: the data
and the training list may not change):
  - copied from the branch (this machine's files, sha256 checked): cache/index.json (the episode list, order, offsets), cache/train_actions.npy, mid4_actions.h5
    and .json, token_stats.npz and .json (the standardization statistics), and F2c's c.json. So config.json's cache_index_sha256, stats_sha256 and
    action_pairing are this machine's.
  - made outside: cache/train_tokens.npy, every frame of the 3,800 episodes encoded in index.json's order and offsets by the cache's token path (the slim cfg's
    dataset transform, lc6p_common.encoder_and_resize / encode: dinov2_vits14, Resize 196, float16, 256 frames per batch). The dataset's normalized actions are
    checked equal, bit for bit, to the copied train_actions.npy. A token sample (four episodes, frames 0 and 32) is written for V-out-token on this machine.
Commands:
  prep      (outside, GPU) the mid4 inputs above -> M4_DATA, outside_cache.json, token_sample.npz
  refs      (this machine, CPU) the shipped folder: the mid4 inputs to copy, F2c's c.json (as f2c_c.json), the reference configs of the early check
            (device and host removed), inputs.json with their sha256
  tokref    (this machine, CPU) the same sample frames of this machine's cache -> npz (V-out-token compares the two, relative 1e-2)
  run       (outside) python <module> <args> with TF32 off (torch.backends.cuda.matmul.allow_tf32 = False, torch.backends.cudnn.allow_tf32 = False; design 44.1,
            the fp32 rows), the flags recorded in <run>/precision.json when --record is given
  early     (outside, CPU) V-recipe at the start: the run's config.json against the shipped reference config of the row (F2c: F2b s0; LG: C mid4 s0; T1p8: F2a s0;
            E3 s1: C mid4 s1; E6 s1: M s1; T1q8: none here, its pair T1q1 trains on this machine), only the row module's allowed keys may differ
  vback     (this machine, CPU) after the upload is back: the row module's own V-pair / V-one-change on the returned run against this machine's reference, with
            the mid4_inputs keys that hold outside paths (cache, stats, actions_h5) allowed to differ
  pack      (outside, CPU) the upload folder: the five checkpoints, config.json, log.jsonl, mid4_inputs.json, the row's records (bench, r.json, m.json,
            devices.json, checks), status.json when it diverged, precision.json, outside_cache.json, token_sample.npz, run.json, env.txt, SHA256SUMS; in the text
            files the folders DINO_WORK, DATASET_DIR and HOME are written as $DINO_WORK, $DATASET_DIR, $HOME
usage (outside, cwd thread0-clothsize, env sourced; ptc_cloth/OUTSIDE_RUNS_v2.md):
  python results/ptc_mech/pm_outside.py prep --refdir $DINO_WORK/outside_refs [--device cuda] [--workers 8]
  python results/ptc_mech/pm_outside.py run --record <dir> -- results/ptc_mech/pm_f2c.py train --seed 0
  python results/ptc_mech/pm_outside.py early --row F2c --seed 0 --refdir $DINO_WORK/outside_refs --out <json>
  python results/ptc_mech/pm_outside.py pack --row F2c --seed 0 --out $DINO_WORK/upload/runs/F2c_s0_<card>_<id>
"""
import argparse
import hashlib
import json
import os
import platform
import runpy
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("LP_ROOT") or os.environ.get("DINO_WORK") or HERE.parents[1])
M4_DATA = Path(os.environ.get("M4_DATA") or ROOT / "data_ssd" / "cloth_mid4")
SAMPLE_EPISODES = (0, 950, 1900, 2850)
SAMPLE_FRAMES = (0, 32)
STEPS = (53014, 55053, 57092, 59131, 61170)
SHIPPED = {"cache/index.json": "index.json", "cache/train_actions.npy": "train_actions.npy", "mid4_actions.h5": "mid4_actions.h5",
           "mid4_actions.json": "mid4_actions.json", "token_stats.npz": "token_stats.npz", "token_stats.npz.json": "token_stats.npz.json"}
ROWS = {  # row: (module, seeds, reference (this machine's train_runs path, relative to ROOT) or None, the module's allowed config keys' attribute)
    "F2c": ("pm_f2c.py", (0,), "train_runs/ptc_mech/F2b_s{s}", "ALLOWED"),
    "LG": ("pm_lg.py", (0,), "train_runs/cloth_mid4/PTC_s{s}", "ALLOWED"),
    "T1q8": ("pm_t1.py", (0,), None, "VPAIR_ALLOWED"),
    "T1p8": ("pm_t1.py", (0,), "train_runs/ptc_mech/F2a_s{s}", "VPAIR_ALLOWED"),
    "E3": ("pm_e3.py", (1,), "train_runs/cloth_mid4/PTC_s{s}", "ALLOWED"),
    "E6": ("pm_e6.py", (1,), "train_runs/cloth_mid4/M_s{s}", "ALLOWED"),
}
OUTSIDE_PATH_KEYS = {"cache", "stats", "actions_h5"}
TEXT = {".json", ".jsonl", ".log", ".txt"}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def write_json(path, rec):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(rec, indent=1, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


# ------------------------------------------------------------------------------------------------ prep (outside)
def cmd_prep(a):
    import numpy as np
    refdir = Path(a.refdir)
    manifest = json.load(open(refdir / "inputs.json"))
    cdir = M4_DATA / "cache"
    if (cdir / "CACHE_DONE").exists():
        raise SystemExit(f"{cdir} has a cache: never overwritten")
    for rel, name in SHIPPED.items():
        src = refdir / name
        if sha256(src) != manifest["sha256"][name]:
            raise SystemExit(f"{src}: sha256 differs from inputs.json (copy the branch's files unchanged)")
        dst = M4_DATA / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            shutil.copyfile(src, dst)
    t0 = time.time()
    sys.path.insert(0, str(ROOT / "results" / "cloth_mid4"))
    import m4_prep as MP
    import torch
    P = MP.P
    TC = P.dino_env()
    S, cfg = TC.load_cfg()
    base = TC.make_dataset(cfg, "ind_train")
    idx = json.load(open(cdir / "index.json"))
    if not (torch.allclose(base.action_mean, torch.tensor(idx["action_mean"])) and torch.allclose(base.action_std, torch.tensor(idx["action_std"]))):
        raise SystemExit("the dataset's action statistics differ from the shipped index's")
    eps = idx["sets"]["train"]["episodes"]
    if a.max_episodes:
        eps = eps[: a.max_episodes]
    total = sum(e["n_obs"] for e in eps)
    stats = (base.action_mean, base.action_std)
    dsets = {}
    acts = np.load(cdir / "train_actions.npy", mmap_mode="r")
    act_equal = True
    for e in eps:
        if e["split"] not in dsets:
            dsets[e["split"]] = TC.make_dataset(cfg, e["split"], stats)
        d = dsets[e["split"]]
        i = d.video_names.index(e["name"])
        if int(d.n_obs[i]) != e["n_obs"]:
            raise SystemExit(f"{e['split']}/{e['name']}: {d.n_obs[i]} frames, the index says {e['n_obs']}")
        act_equal &= bool(np.array_equal(d.actions[i].numpy().astype(np.float32), np.asarray(acts[e["a_offset"]: e["a_offset"] + e["n_act"]])))
    if not act_equal:
        raise SystemExit("the dataset's normalized actions differ from the shipped train_actions.npy")
    dev = torch.device(a.device)
    enc, resize = P.encoder_and_resize(cfg, dev)
    tmp = cdir / "train_tokens.tmp.npy"
    mm = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(idx["sets"]["train"]["frames"], P.N_PATCH, P.VIS))
    kw = dict(multiprocessing_context="spawn", timeout=900) if a.workers > 0 else {}
    lazy = MP.LazyFrames([(e["split"], e["name"]) for e in eps], base.action_mean.tolist(), base.action_std.tolist())
    loader = torch.utils.data.DataLoader(lazy, batch_size=None, shuffle=False, num_workers=a.workers, **kw)
    with torch.no_grad():
        for j, vis in loader:
            z = P.encode(enc, resize, vis, dev).numpy()
            e = eps[j]
            if len(z) != e["n_obs"]:
                raise SystemExit(f"{e['name']}: {len(z)} frames encoded, {e['n_obs']} in the index")
            mm[e["offset"]: e["offset"] + len(z)] = z
            if j % 500 == 0:
                print(f"  encoded {j}/{len(eps)} episodes {time.time() - t0:.0f}s", flush=True)
    mm.flush()
    del mm
    os.replace(tmp, cdir / "train_tokens.npy")
    tok = np.load(cdir / "train_tokens.npy", mmap_mode="r")
    names, rows = sample_rows(eps)
    np.savez(M4_DATA / "token_sample.npz", tokens=np.asarray(tok[rows]), names=np.array(names))
    import torch as _t
    rec = {"what": "the mid4 inputs made outside (pm_outside.py prep)", "episodes": len(eps), "frames": total, "max_episodes": a.max_episodes,
           "copied_sha256": {name: manifest["sha256"][name] for name in SHIPPED.values()}, "actions_bit_equal": act_equal,
           "token_path": "the slim cfg's dataset transform, lc6p_common.encoder_and_resize / encode (dinov2_vits14, Resize 196, float16, 256 per batch)",
           "device": str(dev), "gpu": _t.cuda.get_device_name(0) if str(dev).startswith("cuda") else None, "torch": _t.__version__,
           "sample": {"episodes": list(SAMPLE_EPISODES), "frames": list(SAMPLE_FRAMES), "names": names}, "code_sha256": sha256(__file__),
           "seconds": round(time.time() - t0, 1), "utc": utc()}
    write_json(M4_DATA / "outside_cache.json", rec)
    (cdir / "CACHE_DONE").write_text(utc() + "\n")
    print(f"prep: {len(eps)} episodes, {total} frames -> {cdir}", flush=True)
    return 0


def sample_rows(eps):
    names, rows = [], []
    for k in SAMPLE_EPISODES:
        if k >= len(eps):
            continue
        for f in SAMPLE_FRAMES:
            names.append(f"{eps[k]['split']}/{eps[k]['name']}#frame{f}")
            rows.append(eps[k]["offset"] + f)
    return names, rows


def cmd_tokref(a):
    import numpy as np
    cdir = Path(a.cache)
    eps = json.load(open(cdir / "index.json"))["sets"]["train"]["episodes"]
    names, rows = sample_rows(eps)
    tok = np.load(cdir / "train_tokens.npy", mmap_mode="r")
    np.savez(a.out, tokens=np.asarray(tok[rows]), names=np.array(names))
    print(f"tokref: {len(rows)} frames -> {a.out}", flush=True)
    return 0


# ------------------------------------------------------------------------------------------------ run with TF32 off
def cmd_run(a):
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if a.record:
        write_json(Path(a.record) / "precision.json", {"matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32, "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
                                                      "rule": "design 44.1: fp32 rows outside run with TF32 off", "torch": torch.__version__, "utc": utc()})
    mod = Path(a.argv[0])
    sys.argv = [str(mod)] + list(a.argv[1:])
    sys.path.insert(0, str(mod.resolve().parent))
    try:
        runpy.run_path(str(mod), run_name="__main__")
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    return 0


# ------------------------------------------------------------------------------------------------ V-recipe at the start, and back on this machine
def module_allowed(row):
    import importlib
    sys.path.insert(0, str(HERE))
    mod, _, _, attr = ROWS[row]
    m = importlib.import_module(mod[:-3])
    return set(getattr(m, attr))


def compare(c, r, allowed):
    diff = sorted(k for k in set(c) | set(r) if c.get(k, "<missing>") != r.get(k, "<missing>"))
    return diff, [k for k in diff if k not in allowed]


def cmd_early(a):
    mod, seeds, ref, _ = ROWS[a.row]
    out = Path(a.out)
    rec = {"check": "V-recipe at the start (outside): the run's config.json against the shipped reference config", "row": a.row, "seed": a.seed, "utc": utc()}
    if ref is None:
        rec.update(passed=True, skipped=f"{a.row}'s pair trains on this machine; vback checks it when the run is back")
        write_json(out, rec)
        return 0
    run = ROOT / "train_runs" / "ptc_mech" / f"{a.row}_s{a.seed}"
    c = json.load(open(run / "config.json"))
    r = json.load(open(Path(a.refdir) / f"{a.row}_s{a.seed}_ref_config.json"))
    allowed = module_allowed(a.row) | {"device", "host", "started_utc"}
    diff, bad = compare(c, r, allowed)
    rec.update(keys_differing=diff, not_allowed=bad, allowed=sorted(allowed), shared_tensors_equal=c.get("shared_tensors_sha256") == r.get("shared_tensors_sha256"))
    if a.row in ("F2c", "T1p8"):
        rec["shared_tensors_equal"] = None                     # the pair is a PT-B row: its config's shared tensors are PT-B's (the module's vpair compares weights)
    rec["passed"] = bool(not bad and rec["shared_tensors_equal"] is not False and c.get("seed") == a.seed)
    write_json(out, rec)
    print(f"early V-recipe {a.row} s{a.seed}: passed {rec['passed']}", flush=True)
    return 0 if rec["passed"] else 3


def cmd_vback(a):
    mod, _, ref, _ = ROWS[a.row]
    run = Path(a.run)
    c = json.load(open(run / "config.json"))
    i = json.load(open(run / "mid4_inputs.json"))
    rec = {"check": "V-recipe back on this machine (design 20.3 V-out-recipe)", "row": a.row, "seed": a.seed, "run": str(run), "utc": utc()}
    refdir = ROOT / (ref.format(s=a.seed) if ref else f"train_runs/ptc_mech/T1q1_s{a.seed}")
    if not (refdir / "config.json").exists():
        rec.update(passed=False, error=f"no {refdir}/config.json (the reference trains on this machine first)")
        write_json(a.out, rec)
        return 3
    r = json.load(open(refdir / "config.json"))
    ri = json.load(open(refdir / "mid4_inputs.json"))
    allowed = module_allowed(a.row) | {"device", "host", "started_utc"}
    diff, bad = compare(c, r, allowed)
    idiff, ibad = compare(i, ri, OUTSIDE_PATH_KEYS | {"utc", "m4_train_sha256", "lc6p_train_sha256"})
    rec.update(reference=str(refdir), config_keys_differing=diff, config_not_allowed=bad, inputs_keys_differing=idiff, inputs_not_allowed=ibad,
               cache_index_equal=i.get("cache_index_sha256") == ri.get("cache_index_sha256"), stats_equal=i.get("stats_sha256") == ri.get("stats_sha256"))
    rec["passed"] = bool(not bad and not ibad and rec["cache_index_equal"] and rec["stats_equal"])
    write_json(a.out, rec)
    print(f"vback {a.row} s{a.seed}: passed {rec['passed']}", flush=True)
    return 0 if rec["passed"] else 3


# ------------------------------------------------------------------------------------------------ pack (outside)
def env_text():
    import torch
    lines = [f"python {platform.python_version()}", f"torch {torch.__version__}", f"torch CUDA {torch.version.cuda}", f"cudnn {torch.backends.cudnn.version()}",
             f"cards visible {torch.cuda.device_count()}"]
    for k in range(torch.cuda.device_count()):
        lines.append(f"card {k}: {torch.cuda.get_device_name(k)}, {torch.cuda.get_device_properties(k).total_memory // 2 ** 20} MiB")
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"], capture_output=True, text=True, timeout=60)
        lines.append("nvidia-smi: " + q.stdout.strip().replace("\n", " | "))
    except (OSError, subprocess.TimeoutExpired) as e:
        lines.append(f"nvidia-smi: failed ({type(e).__name__})")
    return "\n".join(lines) + "\n"


def path_subs():
    pairs = []
    for var in ("DINO_WORK", "DATASET_DIR", "HOME"):
        v = os.environ.get(var)
        if v:
            for form in {str(Path(v).resolve()), v.rstrip("/")}:
                if len(form) > 1:
                    pairs.append((form, f"${var}"))
    return sorted(pairs, key=lambda kv: -len(kv[0]))


def cmd_pack(a):
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    run = ROOT / "train_runs" / "ptc_mech" / f"{a.row}_s{a.seed}"
    rdir = ROOT / "runs" / "ptc_mech" / f"{a.row.lower()}_s{a.seed}"
    diverged = (rdir / "status.json").exists()
    need = [run / "config.json", run / "log.jsonl", run / "mid4_inputs.json", rdir / "run.json", M4_DATA / "outside_cache.json", M4_DATA / "token_sample.npz"]
    if not diverged:
        need += [run / f"weights_step{s}.pt" for s in STEPS]
    miss = [str(p) for p in need if not p.exists()]
    if miss:
        raise SystemExit(f"missing: {miss}")
    extra = sorted(p for p in rdir.glob("*.json") if p.name != "run.json") + sorted(run.glob("*.json"))
    out.mkdir(parents=True)
    (out / "runs").mkdir()
    subs = path_subs()
    for p in need + extra:
        dst = (out / "runs" / p.name) if p.parent == rdir else (out / p.name)
        if p.name in ("config.json", "mid4_inputs.json") or p.parent == run:
            dst = out / p.name
        if p.suffix in TEXT:
            t = p.read_text(errors="replace")
            for k, v in subs:
                t = t.replace(k, v)
            dst.write_text(t)
        else:
            shutil.copy2(p, dst)
    (out / "env.txt").write_text(env_text())
    files = sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file())
    (out / "SHA256SUMS").write_text("".join(f"{sha256(out / f)}  {f}\n" for f in files))
    print(f"pack: {len(files)} files in {out}; check them for tokens, e-mail addresses and paths before the upload", flush=True)
    return 0


def cmd_refs(a):
    """(this machine) the folder the branch ships: the mid4 inputs to copy, F2c's c.json, the reference configs of the early check, inputs.json (sha256)"""
    out = Path(a.out)
    if (out / "inputs.json").exists():
        raise SystemExit(f"{out}/inputs.json exists: never overwritten")
    out.mkdir(parents=True, exist_ok=True)
    src = Path(a.m4_data)
    man = {"sha256": {}, "from": "this machine", "utc": utc()}
    for rel, name in SHIPPED.items():
        shutil.copyfile(src / rel, out / name)
        man["sha256"][name] = sha256(out / name)
    c = Path(a.c_json)
    shutil.copyfile(c, out / "f2c_c.json")
    man["sha256"]["f2c_c.json"] = sha256(out / "f2c_c.json")
    for row, (_, seeds, ref, _) in ROWS.items():
        if ref is None:
            continue
        for sd in seeds:
            f = ROOT / ref.format(s=sd) / "config.json"
            name = f"{row}_s{sd}_ref_config.json"
            j = json.load(open(f))
            for k in ("device", "host"):
                j.pop(k, None)
            (out / name).write_text(json.dumps(j, indent=1) + "\n")
            man["sha256"][name] = sha256(out / name)
    write_json(out / "inputs.json", man)
    print(f"refs: {len(man['sha256'])} files -> {out}", flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep")
    p.add_argument("--refdir", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--max_episodes", type=int, default=0, help="tests: the first N episodes of the index")
    f = sub.add_parser("refs")
    f.add_argument("--out", required=True)
    f.add_argument("--m4_data", default=str(ROOT / "data_ssd" / "cloth_mid4"))
    f.add_argument("--c_json", default=str(ROOT / "runs" / "ptc_mech" / "f2c_s0" / "c.json"))
    t = sub.add_parser("tokref")
    t.add_argument("--cache", default=str(ROOT / "data_ssd" / "cloth_mid4" / "cache"))
    t.add_argument("--out", required=True)
    r = sub.add_parser("run")
    r.add_argument("--record", default="")
    r.add_argument("argv", nargs=argparse.REMAINDER)
    for name in ("early", "vback", "pack"):
        q = sub.add_parser(name)
        q.add_argument("--row", required=True, choices=sorted(ROWS))
        q.add_argument("--seed", type=int, required=True)
        q.add_argument("--out", required=True)
        if name == "early":
            q.add_argument("--refdir", required=True)
        if name == "vback":
            q.add_argument("--run", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        if a.argv and a.argv[0] == "--":
            a.argv = a.argv[1:]
        if not a.argv:
            raise SystemExit("run: give the module and its arguments after --")
    if a.cmd in ("early", "vback", "pack") and a.seed not in ROWS[a.row][1]:
        raise SystemExit(f"{a.row}: the seed of design 44.2 is {ROWS[a.row][1]}")
    return {"refs": cmd_refs, "prep": cmd_prep, "tokref": cmd_tokref, "run": cmd_run, "early": cmd_early, "vback": cmd_vback, "pack": cmd_pack}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
