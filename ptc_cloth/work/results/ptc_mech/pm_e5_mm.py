"""PT-C mechanism, row E5, version 2: the training tokens in a float16 file on disk, read through the page cache (Lab 2026-12-08; design
results/lab/design/20261208_ptc_mechanism/design.md 3.2, 7 V-hist, 15; Coder). dino_wm env, GPU (CPU for tests), cwd thread0-clothsize with repro/env.sh sourced.

Version 1 (pm_e5.py, run_pm_e5.sh, SHA256SUMS_pm_train1 470667ba, passed, not changed) ran B's command, which keeps the training tokens on cuda:0 and in pinned
RAM (--token_devices cuda:0,cpu, 17.3 GB each). With 5-frame windows the step needs more GPU memory: the run stopped with a CUDA OOM (2026-12-08T03:29Z), and the
host's RAM cannot hold all 34.1 GiB either. Version 2 runs the same predictor_multi.py main (not changed) with the same command (pm_e5.py cmd; the training
recipe, batch, precision, windows, seeds, batch order are untouched) and one function replaced before main runs:
  predictor_multi.encode_split -> disk_encode_split: the same loop (the same DataLoader over Frames, encoder(resize(...)) in chunks of 256 on the training GPU,
  .half()) writes the tokens into <tokens>/train_tokens.f16 (np.memmap, (frames, 196, 384) float16), and returns that file as the one token part
  (a CPU tensor over the read-only memmap). predictor_multi.gather reads the frames of each batch from it (the kernel's page cache, no pinned memory) and copies
  them to the GPU. No training token stays on the GPU. --token_devices is not used any more (recorded in tokens.json). The validation tokens stay in RAM
  (encode_all, as before; 3.6 GB).
  The file is reused when tokens.json says it is complete for the same episodes (names, frame counts, sha256 of the slim and of predictor_multi / predictor_long).
V-mm (before the training, on the training GPU, every start): the original predictor_multi.encode_split on the first K = 8 episodes (one device, the same
  encoder and TF32 switches) against the file's rows of those episodes: bit-equal (every frame), and predictor_multi.gather of 256 random frames of those
  episodes from both stores: bit-equal. A difference stops the run (V_MM_FAILED). Result: <tokens>/v_mm.json.
Commands:
  train  --cmd <cmd.json of pm_e5.py cmd> --tokens <folder>: predictor_multi.main with the command's arguments and disk_encode_split
usage (cwd thread0-clothsize, env sourced):
  python results/ptc_mech/pm_e5_mm.py train --cmd runs/ptc_mech/e5_mm/cmd.json --tokens runs/ptc_mech/e5_mm/tokens
"""
import argparse
import hashlib
import itertools
import json
import os
import sys
import time
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("LP_ROOT") or os.environ.get("DINO_WORK") or HERE.parents[1])
COLAB = ROOT / "thread0-clothsize" / "repro" / "colab"
K_CHECK = 8
N_GATHER = 256
_S = {}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def trainer():
    """predictor_multi as a module (its main reads sys.argv)"""
    if "PM" not in _S:
        sys.path.insert(0, os.getcwd())
        sys.path.insert(0, str(COLAB))
        import predictor_multi as PM
        _S["PM"], _S["orig"] = PM, PM.encode_split
    return _S["PM"]


def episode_record(eps):
    from predictor_long import n_obs_of
    names = [f"{getattr(d, 'split_path', Path('?')).name}/{d.video_names[i]}" for d, i in eps]
    n_obs = [int(n_obs_of(d, i)) for d, i in eps]
    return {"episodes": len(eps), "names_sha256": hashlib.sha256("\n".join(names).encode()).hexdigest(), "n_obs_sha256":
            hashlib.sha256(",".join(map(str, n_obs)).encode()).hexdigest(), "frames": sum(n_obs)}, n_obs


def open_file(path, frames, shape, mode):
    import numpy as np
    return np.memmap(path, dtype=np.float16, mode=mode, shape=(frames,) + tuple(shape))


def as_part(path, frames, shape):
    import torch
    mm = open_file(path, frames, shape, "r")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                     # read-only memmap: torch warns that the tensor is not writable (it is never written)
        return torch.from_numpy(mm)


def make_disk_encode_split(tok_dir, slim_sha, check=True):
    import torch
    PM = trainer()
    orig = _S["orig"]
    tok_dir = Path(tok_dir)

    @torch.no_grad()
    def disk_encode_split(eps, encoder, resize, dev, workers, devices):
        from predictor_long import Frames
        rec_e, n_obs = episode_record(eps)
        offs = torch.tensor([0] + list(itertools.accumulate(n_obs))[:-1])
        total = sum(n_obs)
        probe = encoder(resize(torch.zeros(1, 3, 224, 224, device=dev)))                 # as encode_split
        shape = (probe.shape[1], probe.shape[2])
        path, meta = tok_dir / "train_tokens.f16", tok_dir / "tokens.json"
        want = {"file": path.name, "shape": [total, *shape], "dtype": "float16", **rec_e, "slim_sha256": slim_sha,
                "predictor_multi_sha256": sha256(COLAB / "predictor_multi.py"), "predictor_long_sha256": sha256(COLAB / "predictor_long.py"),
                "token_devices": f"not used (asked for {list(devices)}): one part, a read-only float16 memmap on {dev}'s host"}
        old = json.load(open(meta)) if meta.exists() else {}
        reuse = old.get("complete") and all(old.get(k) == v for k, v in want.items() if k != "token_devices") and path.exists() \
            and path.stat().st_size == total * shape[0] * shape[1] * 2
        if reuse:
            print(f"tokens: reusing {path} ({total} frames)", flush=True)
        else:
            tok_dir.mkdir(parents=True, exist_ok=True)
            meta.write_text(json.dumps(dict(want, complete=False), indent=1))
            mm = open_file(path, total, shape, "w+")
            loader = torch.utils.data.DataLoader(Frames(eps), batch_size=None, shuffle=False, num_workers=workers)
            t0 = time.time()
            for n, (k, vis) in enumerate(loader):
                z = torch.cat([encoder(resize(vis[s: s + 256].to(dev))) for s in range(0, len(vis), 256)]).half()     # encode_split's line
                o = int(offs[k])
                mm[o: o + len(z)] = z.cpu().numpy()
                if n % 500 == 0:
                    print(f"  encoded {n}/{len(eps)} episodes {time.time() - t0:.0f}s", flush=True)
            mm.flush()
            del mm
            meta.write_text(json.dumps(dict(want, complete=True, encode_seconds=round(time.time() - t0, 1),
                                            utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())), indent=1))
        part = as_part(path, total, shape)
        if check:
            v = v_mm(eps, encoder, resize, dev, workers, part, offs, orig, PM)
            (tok_dir / "v_mm.json").write_text(json.dumps(v, indent=1))
            if not v["passed"]:
                (tok_dir / "V_MM_FAILED").write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + "\n")
                raise SystemExit("V-mm failed: the disk tokens differ from encode_split's (see v_mm.json)")
            print(f"V-mm: passed (first {v['episodes']} episodes, {v['frames']} frames bit-equal; gather of {v['gather_frames']} frames bit-equal)", flush=True)
        print(f"tokens: {total} frames in {path} ({path.stat().st_size / 2 ** 30:.1f} GiB, page cache; none on the GPU)", flush=True)
        return [(0, part)], offs
    return disk_encode_split


def v_mm(eps, encoder, resize, dev, workers, part, offs, orig, PM):
    import torch
    k = min(K_CHECK, len(eps))
    ref_parts, ref_offs = orig(eps[:k], encoder, resize, dev, workers, [dev])
    ref = torch.cat([t.cpu() for _, t in ref_parts])
    n = ref.shape[0]
    rows = part[:n]
    frames_equal = bool(torch.equal(rows, ref)) and bool(torch.equal(ref_offs, offs[:k]))
    g = torch.Generator().manual_seed(0)
    idx = torch.randint(n, (N_GATHER,), generator=g)
    a = PM.gather(ref_parts, idx, dev).cpu()
    b = PM.gather([(0, part)], idx, dev).cpu()
    return {"check": "V-mm: disk tokens against predictor_multi.encode_split", "episodes": k, "frames": n, "frames_bit_equal": frames_equal,
            "gather_frames": N_GATHER, "gather_bit_equal": bool(torch.equal(a, b)), "device": str(dev),
            "tf32": bool(torch.backends.cuda.matmul.allow_tf32), "passed": frames_equal and bool(torch.equal(a, b)),
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def cmd_train(a):
    cmd = json.load(open(a.cmd))
    if not cmd.get("V-hist part 2", {}).get("passed"):
        raise SystemExit(f"{a.cmd}: V-hist part 2 not passed")
    argv = cmd["argv"]
    if argv[0] != "python" or not argv[1].endswith("predictor_multi.py"):
        raise SystemExit(f"{a.cmd}: not a predictor_multi.py command")
    PM = trainer()
    slim = argv[2]
    PM.encode_split = make_disk_encode_split(a.tokens, sha256(slim))
    sys.argv = [argv[1]] + argv[2:]
    PM.main()
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    sub = ap.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train")
    t.add_argument("--cmd", required=True)
    t.add_argument("--tokens", required=True)
    a = ap.parse_args(argv)
    return {"train": cmd_train}[a.command](a)


if __name__ == "__main__":
    sys.exit(main())
