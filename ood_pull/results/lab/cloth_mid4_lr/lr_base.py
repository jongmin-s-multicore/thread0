"""The base learning rates of the training config, written for the watcher and the check of the training chains (design 20261119_cloth_mid4_lr_schedule, VS2; Coder 2026-11-19).
Reads predictor_lr and action_encoder_lr from the cfg of the slim file (the config that predictor_multi.py builds its two optimizers from) and writes them with the sha256 of the slim file.
torch and omegaconf (the training environment, CPU). usage: python lr_base.py --slim <slim.pt> --out <json>
"""
import argparse
import hashlib
import json
import os
import time

ROOT = os.environ["DINO_WORK"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--slim", default=f"{ROOT}/runs/cloth_size/slim/cloth_sim_slim.pt")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    from omegaconf import OmegaConf
    S = torch.load(a.slim, map_location="cpu")
    cfg = OmegaConf.create(S["cfg"])
    h = hashlib.sha256()
    with open(a.slim, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    d = {"made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "slim": a.slim, "slim_sha256": h.hexdigest(), "predictor_lr": float(cfg.training.predictor_lr),
         "action_encoder_lr": float(cfg.training.action_encoder_lr), "batch_size": int(cfg.training.batch_size), "torch": torch.__version__}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(d, open(a.out + ".tmp", "w"), indent=1)
    os.replace(a.out + ".tmp", a.out)
    print(f"predictor_lr {d['predictor_lr']!r} action_encoder_lr {d['action_encoder_lr']!r} (slim sha256 {d['slim_sha256'][:12]}...) written to {a.out}")


if __name__ == "__main__":
    main()
