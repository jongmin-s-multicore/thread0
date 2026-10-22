"""Read the generated dataset with the repository loaders (cwd = repo root, env sourced):
  python repro/cloth_sim/check_loader.py [root]
1. load_acwm_phys_slice_train_val on ind_train (what train.py does with conf/env/cloth_sim.yaml): one batch of the slice dataset.
2. load_acwm_phys_split for every <size>_test split (whole episodes, action statistics of ind_train).
3. ACWMPhysDataset for an extra split with the ind_train action statistics (what predictor_long.py --extra_split <split> does)."""
import os
import sys

import torch

sys.path.insert(0, os.getcwd())
from datasets.acwm_phys_dset import ACWMPhysDataset, load_acwm_phys_slice_train_val, load_acwm_phys_split  # noqa: E402
from datasets.img_transforms import default_transform  # noqa: E402

root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.environ["DATASET_DIR"], "cloth_sim")
dims = [0, 1, 2, 4, 5, 6]
tf = default_transform(img_size=224)
datasets, traj = load_acwm_phys_slice_train_val(tf, root, normalize_action=True, action_dims=dims, num_hist=1, num_pred=1, frameskip=5)
loader = torch.utils.data.DataLoader(datasets["train"], batch_size=8, shuffle=True, num_workers=4)
obs, act, state = next(iter(loader))
print(f"ind_train slices: train {len(datasets['train'])}, valid {len(datasets['valid'])} (episodes {len(traj['train'])} / {len(traj['valid'])})")
print(f"  batch: visual {tuple(obs['visual'].shape)} {obs['visual'].dtype} range [{obs['visual'].min():.2f}, {obs['visual'].max():.2f}], action {tuple(act.shape)}")
base = traj["train"].dataset
for split in sorted(d for d in os.listdir(root) if d.endswith("_test")):
    d = load_acwm_phys_split(tf, root, split, normalize_action=True, action_dims=dims)
    o, a, s, _ = d[0]
    print(f"{split}: {len(d)} episodes, episode 0 visual {tuple(o['visual'].shape)}, actions {tuple(a.shape)}")
extra = ACWMPhysDataset(root, "a248_train", transform=tf, normalize_action=True, action_dims=dims, action_stats=(base.action_mean, base.action_std))
o, a, s = extra.get_slice(0, 0, 10, 5)
print(f"a248_train as extra split: {len(extra)} episodes, slice visual {tuple(o['visual'].shape)}, action {tuple(a.shape)}")
print("action mean / std of ind_train:", base.action_mean.numpy().round(5).tolist(), base.action_std.numpy().round(5).tolist())
