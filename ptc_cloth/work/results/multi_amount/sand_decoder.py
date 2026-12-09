"""The measurement decoder of sand_sim (multi-amount design results/lab/design/20261209_multi_amount/design.md 1.4, 4.1, 14.2, 19.2; Lab 2026-12-08; Coder2).
dino_wm env, cwd thread0-clothsize with repro/env.sh sourced, GPU (CPU for tests).

One decoder for every row and episode (Designer 19.2), the cloth mid4 decoder's recipe with the passed lc6p_decoder.py imported unchanged: build_decoder
(DINO-WM's conf/decoder/vqvae.yaml VQVAE, from scratch with torch.manual_seed(0)), loss = MSE(decoded, frame in [-1, 1]) + 0.25 x VQ term (0), Adam lr 3e-4
constant, fp32, 40,000 steps of batch 64.
Data: Coder0's cache of the decoder split (<SD_STORE>/dec, sand_prep.py dec): dec_tokens.npy (rows, 196, 384) float16 (the real DINOv2 patch tokens, not
standardized), dec_frames.npy (rows, 224, 224, 3) uint8 (the dataset transform's frame through to_u8; target u8 / 127.5 - 1), index.json {"episodes": [{split,
name, amount, offset, n_frames}], ...}, DEC_DONE. Every amount of the design (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0) must be there (--amounts to change).
Batches (as lc6p_decoder): an amount drawn uniformly, then a frame uniformly among that amount's frames (numpy default_rng([0, 0]), 64 independent draws).
Output <out> (default <train>/multi_amount/sand_decoder): decoder.pt (lc6p_decoder's layout: lc6p_decoder.load_decoder reads it, lc6p_vread.draw draws),
train.json (losses every 500 steps, frames per amount, inputs and code sha256, device), train_frames.json (the episodes learned), DECODER_DONE. last.pt every
2,000 steps for --resume (the batch plan is deterministic, so a resumed run is the same run). Nothing is overwritten.
usage: python results/multi_amount/sand_decoder.py [--store <dir>] [--out <dir>] [--steps 40000] [--batch 64] [--device cuda] [--workers 6] [--resume]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("LP_ROOT") or os.environ.get("DINO_WORK") or HERE.parents[1])
sys.path.insert(0, str(ROOT / "results" / "lc6_patch"))
import lc6p_common as P  # noqa: E402
import lc6p_decoder as LD  # noqa: E402  (build_decoder, Batches, collate; passed, unchanged)

AMOUNTS = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0)
STORE = Path(os.environ.get("SD_STORE") or ROOT / "data_ssd" / "sand_sim_train")
OUT = Path(os.environ.get("SD_OUT") or ROOT / "train_runs" / "multi_amount" / "sand_decoder")
LR = 3e-4
LOG_EVERY, SAVE_EVERY = 500, 2000


class Frames:
    """what LD.Batches and LD.collate read: by_size (here by amount) lists of row numbers, sizes, get(row) -> (float32 tokens, uint8 frame)"""

    def __init__(self, store, amounts):
        self.dir = Path(store) / "dec"
        if not (self.dir / "DEC_DONE").exists():
            raise SystemExit(f"{self.dir}: no DEC_DONE (the cache is not finished)")
        idx = json.load(open(self.dir / "index.json"))
        tok = np.load(self.dir / "dec_tokens.npy", mmap_mode="r")
        fr = np.load(self.dir / "dec_frames.npy", mmap_mode="r")
        assert tok.shape[1:] == (196, 384) and fr.shape[1:] == (224, 224, 3) and fr.dtype == np.uint8 and len(tok) == len(fr), (tok.shape, fr.shape)
        self.n_rows = len(tok)
        self.by_size, self.learned, seen = {}, [], np.zeros(len(tok), bool)
        for e in idx["episodes"]:
            a = float(e["amount"])
            rows = range(int(e["offset"]), int(e["offset"]) + int(e["n_frames"]))
            assert rows.stop <= len(tok) and not seen[rows.start:rows.stop].any(), f"{e}: rows outside the cache or used twice"
            seen[rows.start:rows.stop] = True
            if a not in amounts:
                continue
            self.by_size.setdefault(a, []).extend(rows)
            self.learned.append({"split": e["split"], "name": e["name"], "amount": a})
        missing = [a for a in amounts if a not in self.by_size]
        if missing:
            raise SystemExit(f"{self.dir}: no decoder episodes of the amounts {missing}")
        self.sizes = sorted(self.by_size)
        self._tok = self._fr = None

    def get(self, row):
        if self._tok is None:
            self._tok = np.load(self.dir / "dec_tokens.npy", mmap_mode="r")
            self._fr = np.load(self.dir / "dec_frames.npy", mmap_mode="r")
        return np.asarray(self._tok[row], np.float32), np.asarray(self._fr[row])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store", default=str(STORE))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--amounts", default=",".join(str(a) for a in AMOUNTS))
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--save_every", type=int, default=SAVE_EVERY)
    ap.add_argument("--stop_at", type=int, default=0, help="tests: leave after this step (with last.pt)")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args(argv)
    import torch
    out = Path(a.out)
    if (out / "decoder.pt").exists():
        raise SystemExit(f"{out}/decoder.pt exists: never overwritten")
    if (out / "train_frames.json").exists() and not a.resume:
        raise SystemExit(f"{out} has a run: use --resume or another --out")
    amounts = tuple(float(x) for x in a.amounts.split(","))
    frames = Frames(a.store, amounts)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device)
    P.dino_env()
    dec, dcfg = LD.build_decoder(dev)
    opt = torch.optim.Adam(dec.parameters(), lr=LR)
    start, hist = 0, []
    inputs = {f: P.sha256(frames.dir / f) for f in ("index.json", "DEC_DONE")}
    info_keys = {"steps": a.steps, "batch": a.batch, "amounts": list(amounts), "inputs_sha256": inputs}
    if a.resume and (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        if ck["info"] != info_keys:
            raise SystemExit("last.pt was made with other inputs or settings")
        dec.load_state_dict(ck["state"])
        opt.load_state_dict(ck["opt"])
        start, hist = int(ck["step"]), ck["history"]
    if not (out / "train_frames.json").exists():
        P.write_json(out / "train_frames.json", {"episodes": frames.learned, "frames_per_amount": {str(k): len(v) for k, v in frames.by_size.items()}})
    plan = list(LD.Batches(frames, a.batch, a.steps, [0, 0]).plan())[start:]
    loader = torch.utils.data.DataLoader(plan, batch_size=None, shuffle=False, num_workers=a.workers, collate_fn=lambda items: LD.collate(frames, items),
                                         pin_memory=dev.type == "cuda", persistent_workers=a.workers > 0, prefetch_factor=4 if a.workers > 0 else None)
    crit = torch.nn.MSELoss()
    dec.train()
    acc, n, t0 = torch.zeros((), device=dev), 0, time.time()
    for step, (x, y) in enumerate(loader, start + 1):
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
        if (a.save_every and step % a.save_every == 0 and step != a.steps) or step == a.stop_at:
            torch.save({"state": dec.state_dict(), "opt": opt.state_dict(), "step": step, "history": hist, "info": info_keys}, out / "last.pt.tmp")
            os.replace(out / "last.pt.tmp", out / "last.pt")
        if step == a.stop_at:
            return 0
    torch.save({"state": dec.state_dict(), "config": dcfg, "emb_dim": P.VIS, "parity": None}, out / "decoder.pt.tmp")
    os.replace(out / "decoder.pt.tmp", out / "decoder.pt")
    P.write_json(out / "train.json", {"what": "sand_sim measurement decoder (design 4.1, 19.2)", **info_keys, "lr": LR, "optimizer": "Adam",
                                      "loss": "MSE + 0.25 x VQ term (0 without quantize)", "decoder_config": dcfg, "history": hist, "resumed_from": start,
                                      "frames_per_amount": {str(k): len(v) for k, v in frames.by_size.items()}, "device": P.FC.device_record(a.device),
                                      "decoder_sha256": P.sha256(out / "decoder.pt"),
                                      "code_sha256": {"sand_decoder.py": P.sha256(__file__), "lc6p_decoder.py": P.sha256(LD.__file__)},
                                      "seconds": round(time.time() - t0, 1)})
    (out / "DECODER_DONE").write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + "\n")
    print(f"wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
