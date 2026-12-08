"""PT-C mechanism, row E5 trained on a card outside this machine (design results/lab/design/20261208_ptc_mechanism/design.md 20, 827daea4; Lab 2026-12-08;
Coder). dino_wm env; GPU on the outside card for train, CPU for the rest. See ptc_cloth/OUTSIDE_RUNS.md (branch hanbin5/ptc-cloth).

The training is B's predictor_multi.py main (not changed) with the command that pm_e5.py cmd (passed, SHA256SUMS_pm_train1) builds from B's seed-0 command line,
on the outside machine's paths. Two functions are wrapped, only to record (the computation is not touched):
  predictor_multi.encode_split  calls the original, then copies the tokens of the sample frames (SAMPLE: four training episodes, one per size, frames 0 and 32)
                                to <run>/token_sample.npz (float16) with their episode names (design 20.2: "token 의 표본")
  predictor_multi.VWorldModel   a subclass whose __init__ records the sha256 of the predictor, action encoder and proprio encoder state dicts after the parent
                                __init__ (the bench builds throwaway models first; the last record is the training model's: init.json; design 20.3 V-out-init)
After main: run.json (seconds, the GPU's peak memory allocated, the card, torch, CUDA, driver).
Commands:
  prep   (outside, CPU) the reference files pm_e5.py reads, written from the branch's templates with the outside paths: <ref>/train.log (B's seed-0 command
         line, the machine's working folder and data root replaced by DINO_WORK and DATASET_DIR) and <ref>/train_s0.log (B's "train:" line)
  train  (outside, GPU) --cmd <cmd.json of pm_e5.py cmd> --run <folder>
  pack   (outside, CPU) --run <folder> --out <upload folder>: the two checkpoints (57,750 and 61,875 steps), the log (jsonl), cmd.json, the split file, V-hist
         records, token_sample.npz, init.json, run.json, train.log, env.txt (python, torch, CUDA, driver, card names, nvidia-smi), SHA256SUMS. In the text files
         (.json, .jsonl, .log, .txt) the folders DINO_WORK, DATASET_DIR and HOME are written as $DINO_WORK, $DATASET_DIR, $HOME
  initref (this machine, CPU) the sha256 of E5's initial weights for seed 0 built with pm_e5.build_cpu after torch.manual_seed(0) (predictor_multi's order)
  tokref  (this machine) --tokens <a token store> : the sample frames of this machine's E5 tokens (the memmap file of pm_e5_mm.py) to npz, for V-out-token
usage (outside; the folders as in OUTSIDE_RUNS.md):
  python results/ptc_mech/pm_e5_out.py prep --ref $DINO_WORK/runs/ptc_mech/e5_out/ref
  python results/ptc_mech/pm_e5_out.py train --cmd $DINO_WORK/runs/ptc_mech/e5_out/cmd.json --run $DINO_WORK/runs/ptc_mech/e5_out
  python results/ptc_mech/pm_e5_out.py pack --run $DINO_WORK/runs/ptc_mech/e5_out --out $DINO_WORK/upload/runs/E5_<card>_<id>
"""
import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("LP_ROOT") or os.environ.get("DINO_WORK") or HERE.parents[1])
COLAB = ROOT / "thread0-clothsize" / "repro" / "colab"
TEMPLATES = Path(os.environ.get("PM_OUT_TEMPLATES") or HERE / "outside_e5")
SAMPLE_EPISODES = (0, 950, 1900, 2850)      # positions in the training list: the first episode of a060, a080, a125, a160 (950 each, in that order)
SAMPLE_FRAMES = (0, 32)
STEPS = (57750, 61875)
EPOCHS = (14, 15)
_S = {}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def tensors_sha(sd):
    h = hashlib.sha256()
    for k in sorted(sd):
        v = sd[k].detach().cpu().contiguous()
        h.update(k.encode())
        h.update(str(v.dtype).encode())
        h.update(str(tuple(v.shape)).encode())
        h.update(v.numpy().tobytes())
    return h.hexdigest()


def cmd_prep(a):
    ref = Path(a.ref)
    ref.mkdir(parents=True, exist_ok=True)
    work = os.environ.get("DINO_WORK")
    data = os.environ.get("DATASET_DIR")
    if not work or not data:
        raise SystemExit("set DINO_WORK and DATASET_DIR (the folder that holds cloth_sim/)")
    for name in ("train.log", "train_s0.log"):
        t = (TEMPLATES / f"{name}.template").read_text()
        (ref / name).write_text(t.replace("@DINO_WORK@", str(Path(work).resolve())).replace("@DATASET_DIR@", str(Path(data).resolve())))
    rec = {"templates": {n: sha256(TEMPLATES / f"{n}.template") for n in ("train.log", "train_s0.log")}, "dino_work_set": True, "dataset_dir_set": True,
           "utc": utc()}
    (ref / "prep.json").write_text(json.dumps(rec, indent=1))
    print(f"prep: {ref}/train.log and train_s0.log written", flush=True)
    return 0


def trainer():
    if "PM" not in _S:
        sys.path.insert(0, os.getcwd())
        sys.path.insert(0, str(COLAB))
        import predictor_multi as PM
        _S["PM"] = PM
    return _S["PM"]


def sample_rows(eps, offs):
    names, rows = [], []
    for k in SAMPLE_EPISODES:
        d, i = eps[k]
        for f in SAMPLE_FRAMES:
            names.append(f"{d.split_path.name}/{d.video_names[i]}#frame{f}")
            rows.append(int(offs[k]) + f)
    return names, rows


def wrap(PM, run):
    import numpy as np
    import torch
    orig_encode, VWM = PM.encode_split, PM.VWorldModel
    inits = []

    def encode_split(eps, encoder, resize, dev, workers, devices):
        parts, offs = orig_encode(eps, encoder, resize, dev, workers, devices)
        names, rows = sample_rows(eps, offs)
        tok = PM.gather(parts, torch.tensor(rows), torch.device("cpu")).numpy().astype(np.float16)
        np.savez(run / "token_sample.npz", tokens=tok, names=np.array(names))
        (run / "token_sample.json").write_text(json.dumps({"names": names, "rows": rows, "shape": list(tok.shape), "npz_sha256": sha256(run / "token_sample.npz"),
                                                          "token_devices": [str(x) for x in devices]}, indent=1))
        return parts, offs

    class RecVWM(VWM):
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            inits.append({k: tensors_sha(getattr(self, k).state_dict()) for k in ("predictor", "action_encoder", "proprio_encoder")})
            (run / "init.json").write_text(json.dumps({"builds": inits, "training_model": inits[-1],
                                                      "rule": "the last build is the training model (the bench builds throwaway models first)"}, indent=1))
    PM.encode_split, PM.VWorldModel = encode_split, RecVWM


def cmd_train(a):
    import torch
    cmd = json.load(open(a.cmd))
    if not cmd.get("V-hist part 2", {}).get("passed"):
        raise SystemExit(f"{a.cmd}: V-hist part 2 not passed")
    argv = cmd["argv"]
    if argv[0] != "python" or not argv[1].endswith("predictor_multi.py"):
        raise SystemExit(f"{a.cmd}: not a predictor_multi.py command")
    run = Path(a.run)
    PM = trainer()
    wrap(PM, run)
    sys.argv = [argv[1]] + argv[2:]
    t0 = time.time()
    PM.main()
    dev = torch.device("cuda:0")
    rec = {"seconds": round(time.time() - t0, 1), "gpu_peak_allocated_gib": round(torch.cuda.max_memory_allocated(dev) / 2 ** 30, 2),
           "gpu_peak_reserved_gib": round(torch.cuda.max_memory_reserved(dev) / 2 ** 30, 2), "card": torch.cuda.get_device_name(0),
           "cards_visible": torch.cuda.device_count(), "torch": torch.__version__, "cuda": torch.version.cuda, "utc": utc()}
    (run / "run.json").write_text(json.dumps(rec, indent=1))
    print(f"run: {rec}", flush=True)
    return 0


def env_text():
    import torch
    lines = [f"python {platform.python_version()}", f"torch {torch.__version__}", f"torch CUDA {torch.version.cuda}",
             f"cudnn {torch.backends.cudnn.version()}", f"cards visible {torch.cuda.device_count()}"]
    for i in range(torch.cuda.device_count()):
        lines.append(f"card {i}: {torch.cuda.get_device_name(i)}, {torch.cuda.get_device_properties(i).total_memory // 2 ** 20} MiB")
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"], capture_output=True, text=True, timeout=60)
        lines.append("nvidia-smi: " + q.stdout.strip().replace("\n", " | "))
    except (OSError, subprocess.TimeoutExpired) as e:
        lines.append(f"nvidia-smi: failed ({type(e).__name__})")
    return "\n".join(lines) + "\n"


TEXT = {".json", ".jsonl", ".log", ".txt"}


def path_subs():
    """(text, placeholder) pairs for the packed text files: the outside machine's folders are not uploaded (OUTSIDE_RUNS.md)"""
    pairs = []
    for var in ("DINO_WORK", "DATASET_DIR", "HOME"):
        v = os.environ.get(var)
        if v:
            for form in {str(Path(v).resolve()), v.rstrip("/")}:
                if len(form) > 1:
                    pairs.append((form, f"${var}"))
    return sorted(pairs, key=lambda kv: -len(kv[0]))


def cmd_pack(a):
    run, out = Path(a.run), Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    outdir = run / "out"
    need = [outdir / f"train_cloth_sim_h1f5_mid4h4_s0_ep{e}.pt" for e in EPOCHS] + [outdir / "train_cloth_sim_h1f5_mid4h4_s0.jsonl",
                                                                                      outdir / "train_cloth_sim_h1f5_mid4h4_split.json"]
    need += [run / n for n in ("cmd.json", "slim_h4.json", "windows.json", "params.json", "v_list.json", "token_sample.npz", "token_sample.json", "init.json",
                               "run.json")]
    miss = [str(p) for p in need if not p.exists()]
    if miss:
        raise SystemExit(f"missing: {miss}")
    out.mkdir(parents=True)
    subs = path_subs()
    for p in need + ([run / "train.log"] if (run / "train.log").exists() else []):
        if p.suffix in TEXT:
            t = p.read_text(errors="replace")
            for k, v in subs:
                t = t.replace(k, v)
            (out / p.name).write_text(t)
        else:
            shutil.copy2(p, out / p.name)
    (out / "env.txt").write_text(env_text())
    (out / "steps.json").write_text(json.dumps({f"ep{e}": s for e, s in zip(EPOCHS, STEPS)}, indent=1))
    files = sorted(p.name for p in out.iterdir() if p.is_file())
    (out / "SHA256SUMS").write_text("".join(f"{sha256(out / f)}  {f}\n" for f in files))
    print(f"pack: {len(files)} files in {out}; check them for tokens, e-mail addresses and paths before the upload", flush=True)
    return 0


def cmd_initref(a):
    import torch
    from omegaconf import OmegaConf
    sys.path.insert(0, str(HERE))
    import pm_e5
    S = torch.load(a.slim, map_location="cpu", weights_only=False)
    cfg = OmegaConf.create(S["cfg"])
    torch.manual_seed(0)
    _, pr, ae, pe = pm_e5.build_cpu(cfg, 6 * cfg.frameskip)
    rec = {"seed": 0, "slim_sha256": sha256(a.slim), "training_model": {"predictor": tensors_sha(pr.state_dict()), "action_encoder": tensors_sha(ae.state_dict()),
                                                                       "proprio_encoder": tensors_sha(pe.state_dict())},
           "torch": torch.__version__, "rule": "torch.manual_seed(0), then predictor_multi's build order (proprio, action, predictor) on the CPU", "utc": utc()}
    Path(a.out).write_text(json.dumps(rec, indent=1))
    print(f"initref: {a.out}", flush=True)
    return 0


def cmd_tokref(a):
    import numpy as np
    meta = json.load(open(Path(a.tokens) / "tokens.json"))
    mm = np.memmap(Path(a.tokens) / meta["file"], dtype=np.float16, mode="r", shape=tuple(meta["shape"]))
    split = json.load(open(a.split))
    order = [(sp, n) for sp in ("a060_train", "a080_train", "a125_train", "a160_train") for n in split["splits"][sp]["train"]]
    lengths = meta.get("n_obs") or None
    if lengths is None:
        if meta["frames"] != len(order) * 64:
            raise SystemExit("tokref: the token store has no per-episode frame counts and not 64 frames per episode")
        offs = [64 * k for k in range(len(order))]
    else:
        offs = [sum(lengths[:k]) for k in range(len(order))]
    names, rows = [], []
    for k in SAMPLE_EPISODES:
        for f in SAMPLE_FRAMES:
            names.append(f"{order[k][0]}/{order[k][1]}#frame{f}")
            rows.append(offs[k] + f)
    tok = np.asarray(mm[rows])
    np.savez(a.out, tokens=tok, names=np.array(names))
    print(f"tokref: {len(rows)} frames to {a.out}", flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prep")
    p.add_argument("--ref", required=True)
    t = sub.add_parser("train")
    t.add_argument("--cmd", required=True)
    t.add_argument("--run", required=True)
    k = sub.add_parser("pack")
    k.add_argument("--run", required=True)
    k.add_argument("--out", required=True)
    i = sub.add_parser("initref")
    i.add_argument("--slim", required=True)
    i.add_argument("--out", required=True)
    r = sub.add_parser("tokref")
    r.add_argument("--tokens", required=True)
    r.add_argument("--split", required=True)
    r.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return {"prep": cmd_prep, "train": cmd_train, "pack": cmd_pack, "initref": cmd_initref, "tokref": cmd_tokref}[a.command](a)


if __name__ == "__main__":
    sys.exit(main())
