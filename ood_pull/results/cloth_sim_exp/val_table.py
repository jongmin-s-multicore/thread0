"""Per-size latent validation loss from the predictor_long.py logs of the cloth-size runs (no decoder involved).

val_<size>_test_z_visual_loss is the one-step latent MSE (the training loss) on the first 20 episodes of each test split, measured at
the logged epochs (1 epoch = 4,125 optimizer steps in every run); val_z_visual_loss is the ind validation split (200 episodes).

usage: python3 -I val_table.py <runs/cloth_size> [epoch]   -> markdown table on stdout
"""
import glob, json, os, sys

SIZES = ["a026", "a040", "a060", "a080", "ind", "a125", "a160", "a200", "a248"]
JOBS = [("a0", "ind only, seed 0"), ("a1", "ind only, seed 1"), ("a2", "ind only, seed 2"), ("b", "ind + a026"), ("c", "ind + a248"), ("d", "ind + a026 + a248")]
runs, ep = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 15
print(f"| model (epoch {ep}) | ind valid | " + " | ".join(SIZES) + " |")
print("|---|---:|" + "---:|" * len(SIZES))
for j, lab in JOBS:
    f = glob.glob(os.path.join(runs, j, "out", "*.jsonl"))
    if not f:
        continue
    recs = [json.loads(l) for l in open(f[0]) if l.strip()]
    r = [x for x in recs if x.get("epoch") == ep and "val_z_visual_loss" in x]
    if not r:
        continue
    r = r[-1]
    print(f"| {lab} | {r['val_z_visual_loss']:.3f} | " + " | ".join(f"{r.get(f'val_{s}_test_z_visual_loss', float('nan')):.3f}" for s in SIZES) + " |")
