"""water_sim training of PT-C and the DINO-WM model of the evaluation (design results/lab/design/20261209_multi_amount, 3; Coder0 2026-12-09). dino_wm env, GPU.
A copy of results/sand_sim/sand_train.py (passed) in which only the dataset's names differ (diff the two files); ma_eval_v2.py imports it for water_sim.

PT-C: results/lc6_patch/lc6p_train.py (passed, unchanged) with its own commands, after swapping only the data-defined inputs of a row (water_prep.py):
  LC6P_CACHE -> STORE/<row>/cache, LC6P_STATS -> STORE/<row>/token_stats.npz (lc6p_stats.py stats on that cache, unchanged),
  lc6p_common.TRAIN_H5 / TRAIN_JSON -> STORE/<row>/water_actions.h5 / .json, lc6p_models.ACT_IN 30 -> 15 (3 action dimensions x frameskip 5).
  lc6p_train.action_table z-scores the row's own h5 rows (design 3: the row's training list). The recipe is cloth mid4 C's (PT arm C, clips of 13, 61,170 steps,
  batch 8, AdamW 5e-5 wd 1e-3, warm-up 1 % then cosine, clip 1.0, fp32, checkpoints 53,014 / 55,053 / 57,092 / 59,131 / 61,170).
  Before training, <out>/water_inputs.json records the swapped inputs and their sha256. check_action_pairing's one-frame-shift test can read false for a dimension
  that is often exactly 0; it is recorded in config.json and does not stop the training.
DINO-WM: thread0-clothsize/repro/colab/predictor_multi.py (unchanged), the cloth mid4 B recipe (from scratch, batch 24, TF32 + bf16, 15 x 4,125 steps), on
  STORE/<row>/slim.pt:
    cd thread0-clothsize && python repro/colab/predictor_multi.py STORE/<row>/slim.pt STORE/roots <root>/train_runs/multi_amount/DINOWM_water_<row> \
        --seeds 0 --devices cuda:0 --token_devices cuda:0,cpu --tf32 --amp --workers 8 --epochs 14,15 --ref_epoch_steps 4125 --val_every 5 \
        --held_out_max 0 --tag <row>
  -> train_water_sim_h1f5_<row>_s0_ep14.pt, _ep15.pt (predictor, action_encoder, proprio_encoder).
dino_model(row, weights, device) builds that model (CachedTokens in the encoder's place: its visual input is DINOv2 tokens) and returns (model, action_mean,
  action_std) for the evaluation.
usage (cwd thread0-clothsize, env sourced; WATER_STORE):
  python results/water_sim/water_train.py train --row single --kind PT --arm C --seed 0 --batch 8 --clip 13 --out train_runs/multi_amount/PTC_water_single_s0
  python results/water_sim/water_train.py stats --row single           (the token statistics of the row's cache)
  python results/water_sim/water_train.py bench --row single --batch 8 --clip 13 --steps 500 --out runs/water_sim/bench_ptc_single.json
"""
import json
import os
import runpy
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import water_prep as SP  # noqa: E402  (paths, sha256)

ACT_IN = 15


def paths(row):
    d = SP.STORE / row
    return {"cache": d / "cache", "stats": d / "token_stats.npz", "h5": d / "water_actions.h5", "slim": d / "slim.pt"}


def set_env(row):
    p = paths(row)
    os.environ["LC6P_CACHE"] = str(p["cache"])
    os.environ["LC6P_STATS"] = str(p["stats"])
    return p


def swap(row):
    """set the LC6-patch inputs to the row's; must run before lc6p_common / lc6p_train are imported"""
    if "lc6p_common" in sys.modules or "lc6p_train" in sys.modules:
        raise SystemExit("lc6p_common was imported before the swap")
    p = set_env(row)
    sys.path.insert(0, str(SP.LC6P))
    import lc6p_common as P
    import lc6p_models as M
    import lc6p_train as LT
    P.TRAIN_H5, P.TRAIN_JSON = p["h5"], p["h5"].with_suffix(".json")
    M.ACT_IN = ACT_IN
    assert LT.P is P and LT.M is M and P.CACHE == p["cache"] and P.STATS == p["stats"]
    return P, LT, M


def inputs_record(row):
    p = paths(row)
    return {"what": f"water_sim {row} inputs of lc6p_train (design 3, the data-defined cells)", "row": row, "cache_index_sha256": SP.sha256(p["cache"] / "index.json"),
            "stats_sha256": SP.sha256(p["stats"]), "actions_h5_sha256": SP.sha256(p["h5"]), "actions_json_sha256": SP.sha256(p["h5"].with_suffix(".json")),
            "act_in": ACT_IN, "code_sha256": {"water_train.py": SP.sha256(__file__), "water_prep.py": SP.sha256(SP.__file__)},
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


class _CPUMask:
    """models.vit.Attention puts its mask on 'cuda' (self.bias = mask.to('cuda')); on a CPU build this keeps it on the CPU (lc6p_models' way)"""

    def __init__(self, t):
        self.t = t

    def to(self, *a, **k):
        return self.t


def predictor(cfg, H, emb_dim, device):
    """the config's ViTPredictor on `device` (cuda: on that card, as predictor_multi's torch.cuda.device; cpu: with the mask kept on the CPU)"""
    import hydra
    import torch
    import models.vit as vit
    build = lambda: hydra.utils.instantiate(cfg.predictor, num_patches=(cfg.img_size // 16) ** 2, num_frames=H,
                                            dim=emb_dim + (cfg.proprio_emb_dim * cfg.num_proprio_repeat + cfg.action_emb_dim * cfg.num_action_repeat) * cfg.concat_dim)
    dv = torch.device(device)
    if dv.type == "cpu":
        orig = vit.generate_mask_matrix
        vit.generate_mask_matrix = lambda npatch, nwindow: _CPUMask(orig(npatch, nwindow))
        try:
            return build()
        finally:
            vit.generate_mask_matrix = orig
    if dv.index is None:
        return build()
    with torch.cuda.device(dv):
        return build()


def dino_model(row, weights, device):
    """-> (VWorldModel with CachedTokens as the encoder, action_mean, action_std) of a DINO-WM weights file of predictor_multi.py"""
    import itertools  # noqa: F401
    import hydra
    import torch
    from omegaconf import OmegaConf
    sys.path.insert(0, str(SP.LC6P))
    import lc6p_common as P
    P.dino_env()
    sys.path.insert(0, os.path.join(P.FC.REPO_CLOTH, "repro", "colab"))
    from predictor_long import CachedTokens
    from models.visual_world_model import VWorldModel
    S = torch.load(paths(row)["slim"], map_location="cpu", weights_only=False)
    cfg = OmegaConf.create(S["cfg"])
    H, Pp, f = cfg.num_hist, cfg.num_pred, cfg.frameskip
    emb_dim, patch_size = 384, 14
    A = 3 * f
    pe = hydra.utils.instantiate(cfg.proprio_encoder, in_chans=1, emb_dim=cfg.proprio_emb_dim)
    ae = hydra.utils.instantiate(cfg.action_encoder, in_chans=A, emb_dim=cfg.action_emb_dim)
    pr = predictor(cfg, H, emb_dim, device)
    m = VWorldModel(image_size=cfg.img_size, num_hist=H, num_pred=Pp, encoder=CachedTokens(emb_dim, patch_size), proprio_encoder=pe, action_encoder=ae, decoder=None,
                    predictor=pr, proprio_dim=cfg.proprio_emb_dim, action_dim=cfg.action_emb_dim, concat_dim=cfg.concat_dim, num_action_repeat=cfg.num_action_repeat,
                    num_proprio_repeat=cfg.num_proprio_repeat, train_encoder=False, train_predictor=True, train_decoder=False)
    W = torch.load(weights, map_location="cpu", weights_only=True)
    m.predictor.load_state_dict(W["predictor"])
    m.action_encoder.load_state_dict(W["action_encoder"])
    m.proprio_encoder.load_state_dict(W["proprio_encoder"])
    m = m.to(device)
    m.eval()                                      # VWorldModel.eval() returns None (thread0-clothsize models/visual_world_model.py)
    return m, S["action_mean"], S["action_std"]


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--row" not in argv:
        raise SystemExit("--row is required")
    k = argv.index("--row")
    row = argv[k + 1]
    del argv[k: k + 2]
    if row not in SP.ROWS:
        raise SystemExit(f"--row {row}")
    cmd = argv[0] if argv else ""
    if cmd == "stats":
        set_env(row)
        sys.path.insert(0, str(SP.LC6P))
        sys.argv = [str(SP.LC6P / "lc6p_stats.py"), "stats"]
        runpy.run_path(str(SP.LC6P / "lc6p_stats.py"), run_name="__main__")
        return 0
    P, LT, _ = swap(row)
    if cmd == "train":
        if "--out" not in argv:
            raise SystemExit("--out is required")
        out = Path(argv[argv.index("--out") + 1])
        rec = out / "water_inputs.json"
        if not rec.exists():
            P.write_json(rec, inputs_record(row))
    return LT.main(argv)


if __name__ == "__main__":
    sys.exit(main())
