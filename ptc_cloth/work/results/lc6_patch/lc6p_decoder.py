"""LC6-patch Stage 0: one decoder of the shared pair (design 5.2; Engineer S3; Coder 2026-11-30). dino_wm env, cwd = thread0-clothsize, GPU (CPU for tests).

Structure and loss: DINO-WM's decoder, conf/decoder/vqvae.yaml (models.vqvae.VQVAE: channel 384, n_embed 2048, n_res_block 4, n_res_channel 128, quantize False) built
as train.py builds it (hydra.utils.instantiate(cfg.decoder, emb_dim=384)) from scratch (torch.manual_seed(0)); loss = MSE of the decoded frame against the frame in
[-1, 1] (VWorldModel.decoder_criterion; the VQ term is 0 without quantize); Adam, lr 3e-4 constant (train.py's decoder optimiser and training.decoder_lr); fp32;
40,000 steps of batch 64.
Input: the real patch tokens (float16 -> float32, not standardized: the DINO-WM decoder reads the encoder's tokens). Target: the uint8 frame of the same image
(all9_train.h5 / eval_sets.h5: to_u8 of the dataset transform, the frames LC used) as u8 / 127.5 - 1 (the transform's [-1, 1] value up to its rounding to uint8).
Frames (design 5.2, D2's rule):
  in range       every raw frame (65) of every episode of the all9-lr training list (the token cache, index.json), its target from all9_train.h5 (mapped by split and
                 video name through all9_train.json)
  out of range   the lc_common.OOR_FIT sets (0.10, 0.15, 0.20x, the 3.5x and 4.2x K sets, their 2.48x partner sets): the episodes with number n mod 2 = 1 - p for D_p,
                 all 65 raw frames (lc6p_evaltok tokens; eval_sets.h5 frames). Episode i is read by D_(i mod 2), which did not learn it.
  batches        a size is drawn uniformly from the 14 sizes (nine in range, a010, a015, a020, a350, a420; the partner sets count as a248), then a frame uniformly
                 among that size's frames (numpy default_rng([0, p]); 64 independent draws per batch).
Writes <DEC>/D<p>/decoder.pt (the VQVAE state dict and its config), train.json (losses every 500 steps, frames per size, device, inputs and code sha256),
train_frames.json (the episodes learned: split or set, name, size; Engineer's V-leak). Never overwrites.
usage (cwd thread0-clothsize, env sourced): python results/lc6_patch/lc6p_decoder.py --parity 0 [--steps 40000] [--batch 64] [--device cuda] [--workers 6]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lc6p_common as P  # noqa: E402

LOG_EVERY = 500


class Frames:
    """the training frames of one decoder: per size a list of (source, row) and the readers; source 0 = cache/all9_train.h5, 1 = an out-of-range set"""

    def __init__(self, parity, cache=P.CACHE, evtok=P.EVTOK, max_eps=0):
        idx = json.load(open(Path(cache) / "index.json"))
        h5i = P.train_h5_index()
        self.cache, self.evtok = Path(cache), Path(evtok)
        self.by_size, self.learned = {}, []
        for e in idx["sets"]["train"]["episodes"]:
            hi = h5i[(e["split"], e["name"])]
            assert e["n_obs"] == P.T_RAW, e
            self.by_size.setdefault(e["size"], []).extend((0, e["offset"] + t, hi, t) for t in range(P.T_RAW))
            self.learned.append({"source": e["split"], "name": e["name"], "size": e["size"]})
        ev = json.load(open(self.evtok / "index.json"))
        self.sets = list(P.L.OOR_FIT)
        for si, key in enumerate(self.sets):
            rec = ev["sets"][key]
            n = len(rec["names"]) if not max_eps else min(max_eps, len(rec["names"]))
            for i in range(n):
                if rec["numbers"][i] % 2 != 1 - parity:
                    continue
                self.by_size.setdefault(P.OOR_SIZE[key], []).extend((1, si, i, t) for t in range(P.T_RAW))
                self.learned.append({"source": key, "name": rec["names"][i], "size": P.OOR_SIZE[key]})
        self.sizes = sorted(self.by_size)
        self._tok = self._h5 = self._ev = self._eh5 = None

    def open(self):
        import h5py
        if self._tok is None:
            self._tok = np.load(self.cache / "train_tokens.npy", mmap_mode="r")
            self._h5 = h5py.File(P.TRAIN_H5, "r")
            self._ev = [np.load(self.evtok / f"{k.replace('/', '__')}_tokens.npy", mmap_mode="r") for k in self.sets]
            self._eh5 = h5py.File(P.EVAL_H5, "r")
            off = self._h5["ep_offset"][:]
            self._off = off

    def get(self, item):
        """(source, a, b, t) -> float32 tokens (196, 384), uint8 frame (224, 224, 3)"""
        self.open()
        src, a, b, t = item
        if src == 0:
            return np.asarray(self._tok[a], np.float32), self._h5["pixels"][int(self._off[b]) + t]
        key = self.sets[a]
        return np.asarray(self._ev[a][b, t], np.float32), self._eh5[key + "/pixels"][b * P.T_RAW + t]


class Batches:
    """an iterable dataset of batches: sizes uniform, then frames uniform within the size"""

    def __init__(self, frames, batch, steps, seed):
        self.f, self.batch, self.steps, self.seed = frames, batch, steps, seed

    def plan(self):
        rng = np.random.default_rng(self.seed)
        sizes = self.f.sizes
        for _ in range(self.steps):
            si = rng.integers(0, len(sizes), self.batch)
            yield [self.f.by_size[sizes[s]][rng.integers(0, len(self.f.by_size[sizes[s]]))] for s in si]


def collate(frames, items):
    import torch
    toks, ims = zip(*(frames.get(it) for it in items))
    x = torch.from_numpy(np.stack(toks))
    y = torch.from_numpy(np.stack(ims)).permute(0, 3, 1, 2).float() / 127.5 - 1.0
    return x, y


def build_decoder(dev):
    import hydra
    import torch
    TC = P.dino_env()
    S, cfg = TC.load_cfg()
    torch.manual_seed(0)
    dec = hydra.utils.instantiate(cfg.decoder, emb_dim=P.VIS).to(dev)
    return dec, {k: (v if not hasattr(v, "items") else dict(v)) for k, v in dict(cfg.decoder).items()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parity", type=int, required=True, choices=(0, 1))
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default=None)
    ap.add_argument("--max_eps", type=int, default=0, help="tests: the first N episodes of every out-of-range set")
    a = ap.parse_args(argv)
    import torch
    out = Path(a.out or P.DEC / f"D{a.parity}")
    if (out / "decoder.pt").exists():
        raise SystemExit(f"{out}/decoder.pt exists: never overwritten")
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device)
    t0 = time.time()
    frames = Frames(a.parity, max_eps=a.max_eps)
    P.write_json(out / "train_frames.json", {"parity": a.parity, "episodes": frames.learned,
                                             "frames_per_size": {s: len(v) for s, v in frames.by_size.items()}})
    dec, dcfg = build_decoder(dev)
    opt = torch.optim.Adam(dec.parameters(), lr=a.lr)
    crit = torch.nn.MSELoss()
    plan = list(Batches(frames, a.batch, a.steps, [0, a.parity]).plan())
    loader = torch.utils.data.DataLoader(plan, batch_size=None, shuffle=False, num_workers=a.workers, collate_fn=lambda items: collate(frames, items),
                                         pin_memory=dev.type == "cuda", persistent_workers=a.workers > 0, prefetch_factor=4 if a.workers > 0 else None)
    dec.train()
    hist, acc, n = [], torch.zeros((), device=dev), 0
    for step, (x, y) in enumerate(loader, 1):
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        rec, diff = dec(x[:, None])
        loss = crit(rec, y) + 0.25 * diff.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        acc += loss.detach()
        n += 1
        if step % LOG_EVERY == 0 or step == a.steps:
            r = {"step": step, "mse": float(acc) / n, "seconds": round(time.time() - t0, 1)}
            hist.append(r)
            print(json.dumps(r), flush=True)
            if not np.isfinite(r["mse"]):
                (out / "NONFINITE").write_text(f"step {step}\n")
                raise SystemExit(f"non-finite loss at step {step}")
            acc, n = torch.zeros((), device=dev), 0
    torch.save({"state": dec.state_dict(), "config": dcfg, "emb_dim": P.VIS, "parity": a.parity}, out / "decoder.pt.tmp")
    os.replace(out / "decoder.pt.tmp", out / "decoder.pt")
    info = {"parity": a.parity, "steps": a.steps, "batch": a.batch, "lr": a.lr, "optimizer": "Adam", "loss": "MSE + 0.25 x VQ term (0 without quantize)",
            "decoder_config": dcfg, "history": hist, "frames_per_size": {s: len(v) for s, v in frames.by_size.items()}, "sizes": frames.sizes,
            "inputs_sha256": {"cache_index": P.sha256(P.CACHE / "index.json"), "evtok_index": P.sha256(P.EVTOK / "index.json"), "all9_train_json": P.sha256(P.TRAIN_JSON)},
            "device": P.FC.device_record(a.device), "decoder_sha256": P.sha256(out / "decoder.pt"),
            "code_sha256": {"lc6p_decoder.py": P.sha256(__file__), "lc6p_common.py": P.sha256(P.__file__)}, "max_eps": a.max_eps, "seconds": round(time.time() - t0, 1)}
    P.write_json(out / "train.json", info)
    print(f"wrote {out}", flush=True)
    return 0


def load_decoder(path, dev="cpu"):
    """the saved pair member -> VQVAE in eval mode"""
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=False)
    dec, _ = build_decoder(dev)
    dec.load_state_dict(ck["state"], strict=True)
    return dec.eval()


if __name__ == "__main__":
    sys.exit(main())
