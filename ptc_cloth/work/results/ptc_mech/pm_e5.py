"""PT-C mechanism, row E5: DINO-WM with history 4 trained with B's trainer and command (design results/lab/design/20261208_ptc_mechanism/design.md 3.2,
7 V-hist, 786b0fe2; Lab and Designer 2026-12-08; Coder). B = the mid4 DINO-WM base (runs/lab/cloth_mid4_seeds03, predictor_multi.py, history 1).

predictor_multi.py reads num_hist from the config inside its first argument (the slim checkpoint, cfg as yaml text), so E5 runs B's seed-0 command with a slim
copy whose config says num_hist 4. Nothing else of the slim changes, and predictor_multi.py / predictor_long.py are not changed.
  slim     <out>/cloth_sim_slim_h4.pt: B's slim with the two config lines "num_hist: 1" (top level) and "  num_hist: 1" (model.num_hist) set to 4; every other key
           is the same object. <out>/slim_h4.json: sha256 of both files, the text lines that differ, the parsed config keys that differ (V-hist part 1).
  cmd      <out>/cmd.json: B's seed-0 command (the "seed 0 command:" line of runs/lab/cloth_mid4_seeds03/train.log) with the slim (1st positional), the out
           folder (3rd positional) and --tag (mid4h4) changed; V-hist part 2: only these differ, --seeds 0 on both; the trainer files' sha256.
  vlist    after predictor_multi.py --list_only: the training lists of the four splits equal B's mid4 split file (V-hist part 3).
  windows  the training windows of history 4 (num_hist + num_pred = 5 frames, frameskip 5) and of B (2 frames), counted as predictor_long.slices counts them from
           the episode lengths in metadata.pt (CPU, no tokens); B's count must equal B's log line "train: 3800 episodes, 209000 slices" (V-hist part 4).
  params   the parameter counts of B's model and E5's (predictor, action and proprio encoders), built as predictor_multi.py's build() builds them, and one
           forward pass of each on random tokens (CPU; models/vit.py's '.to("cuda")' of the attention mask is kept on the CPU here): the loss is finite and the
           prediction has num_hist frames.
usage (dino_wm env, CPU):
  CUDA_VISIBLE_DEVICES= python results/ptc_mech/pm_e5.py slim --out runs/ptc_mech/e5_train
  CUDA_VISIBLE_DEVICES= python results/ptc_mech/pm_e5.py cmd --out runs/ptc_mech/e5_train
  CUDA_VISIBLE_DEVICES= python results/ptc_mech/pm_e5.py vlist --split runs/ptc_mech/e5_train/list_only_split.json --out runs/ptc_mech/e5_train/v_list.json
  CUDA_VISIBLE_DEVICES= python results/ptc_mech/pm_e5.py windows --out runs/ptc_mech/e5_train/windows.json
  CUDA_VISIBLE_DEVICES= python results/ptc_mech/pm_e5.py params --slim runs/ptc_mech/e5_train/cloth_sim_slim_h4.pt --out runs/ptc_mech/e5_train/params.json
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("LP_ROOT") or os.environ.get("DINO_WORK") or HERE.parents[1])
sys.path.insert(0, str(ROOT / "results" / "cloth_mid2"))
import m2_checks as MC  # noqa: E402  (passed, SHA256SUMS_m2_train d6c43c9a; only its helpers are used)

B_LOG = Path(os.environ.get("PM_B_LOG") or ROOT / "runs/lab/cloth_mid4_seeds03/train.log")
B_TRAIN_LOG = Path(os.environ.get("PM_B_TRAIN_LOG") or ROOT / "runs/lab/cloth_mid4_seeds03/train/out/train_s0.log")
SPLIT4 = Path(os.environ.get("PM_MID4_SPLIT") or ROOT / "runs/lab/cloth_mid4_seeds03/train/out/train_cloth_sim_h1f5_mid4_split.json")
DATA = Path(os.environ.get("PM_DATA") or "/data/dinowm/data") / "cloth_sim"
SPLITS = ("a060_train", "a080_train", "a125_train", "a160_train")
H4, TAG = 4, "mid4h4"
SLIM_NAME = "cloth_sim_slim_h4.pt"


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def h4_text(text):
    lines = text.split("\n")
    hits = [i for i, l in enumerate(lines) if re.fullmatch(r"( *)num_hist: 1", l)]
    if len(hits) != 2 or lines[hits[0]] != "num_hist: 1" or lines[hits[1]] != "  num_hist: 1":
        raise SystemExit(f"expected the lines 'num_hist: 1' and '  num_hist: 1' once each, found {[lines[i] for i in hits]}")
    new = list(lines)
    for i in hits:
        new[i] = new[i].replace("num_hist: 1", f"num_hist: {H4}")
    return "\n".join(new), hits


def flat(d, pre=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, f"{pre}{k}."))
        else:
            out[f"{pre}{k}"] = v
    return out


def cmd_slim(a):
    import torch
    from omegaconf import OmegaConf
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    MC.fresh(out / SLIM_NAME)
    ref = MC.ref_argv(B_LOG)
    src = Path(MC.opt_pairs(ref)[0][0])
    S = torch.load(src, map_location="cpu", weights_only=False)
    text, hits = h4_text(S["cfg"])
    S2 = dict(S)
    S2["cfg"] = text
    tmp = out / (SLIM_NAME + ".tmp")
    torch.save(S2, tmp)
    os.replace(tmp, out / SLIM_NAME)
    back = torch.load(out / SLIM_NAME, map_location="cpu", weights_only=False)
    c0 = flat(OmegaConf.to_container(OmegaConf.create(S["cfg"]), resolve=False))
    c1 = flat(OmegaConf.to_container(OmegaConf.create(back["cfg"]), resolve=False))
    dcfg = sorted(k for k in set(c0) | set(c1) if c0.get(k, "<missing>") != c1.get(k, "<missing>"))
    same_keys = list(back) == list(S)
    others = [k for k in S if k != "cfg" and not same_obj(S[k], back[k])]
    ok = dcfg == ["model.num_hist", "num_hist"] and c1["num_hist"] == H4 and c1["model.num_hist"] == H4 and same_keys and not others
    rec = {"check": "V-hist part 1 (design 7): the slim differs from B's only in num_hist", "source": str(src), "source_sha256": MC.sha256(src),
           "slim_h4": str(out / SLIM_NAME), "slim_h4_sha256": MC.sha256(out / SLIM_NAME), "cfg_lines_changed": [S["cfg"].split("\n")[i] + " -> " + text.split("\n")[i] for i in hits],
           "cfg_keys_differing": dcfg, "keys_same_order": same_keys, "other_keys_differing": others, "model_name": back["model_name"], "passed": ok,
           "utc": utc(), "code_sha256": MC.sha256(__file__)}
    MC.write(out / "slim_h4.json", rec)
    print(f"V-hist part 1: passed {ok}; cfg keys differing {dcfg}", flush=True)
    return 0 if ok else 3


def same_obj(x, y):
    import torch
    if isinstance(x, torch.Tensor):
        return isinstance(y, torch.Tensor) and x.dtype == y.dtype and x.shape == y.shape and bool(torch.equal(x, y))
    if isinstance(x, float) and isinstance(y, float) and x != x and y != y:  # NaN in the slim (val_z_visual_loss etc.)
        return True
    return x == y


def cmd_cmd(a):
    out = Path(a.out)
    MC.fresh(out / "cmd.json")
    ref = MC.ref_argv(B_LOG)
    new = list(ref)
    pos, _ = MC.opt_pairs(ref)
    new[new.index(pos[0])] = str((out / SLIM_NAME).resolve())
    new[new.index(pos[2])] = str(out.resolve() / "out")
    new[new.index("--tag") + 1] = TAG
    if a.token_devices:  # placement of the cached training tokens only (same float16 tokens, gathered onto the training GPU); Lab decides if 24 GB is short
        new[new.index("--token_devices") + 1] = a.token_devices
    p0, o0 = MC.opt_pairs(ref)
    p1, o1 = MC.opt_pairs(new)
    dpos = [i for i in range(max(len(p0), len(p1))) if p0[i:i + 1] != p1[i:i + 1]]
    dopt = sorted(k for k in set(o0) | set(o1) if o0.get(k) != o1.get(k))
    start = MC.b_start(B_LOG)
    allowed = ["--tag", "--token_devices"] if a.token_devices else ["--tag"]
    ok = dpos == [0, 2] and dopt == allowed and o0.get("--seeds") == o1.get("--seeds") == "0" and len(ref) == len(new)
    rec = {"argv": new, "reference_argv": ref, "reference_log": str(B_LOG), "reference_log_sha256": MC.sha256(B_LOG), "positionals_differing": dpos,
           "options_differing": dopt, "seeds": [o0.get("--seeds"), o1.get("--seeds")],
           "V-hist part 2": {"passed": ok, "rule": "only the slim (1st positional, num_hist 4), the out folder (3rd positional) and --tag differ; --seeds 0 on both"
                             + ("; --token_devices changed by request (token placement only)" if a.token_devices else "")},
           "trainer": {"B_started_utc": start, "files": MC.trainer_record(start or "")}, "utc": utc(), "code_sha256": MC.sha256(__file__)}
    MC.write(out / "cmd.json", rec)
    print(f"V-hist part 2: passed {ok}; positionals differing {dpos}; options differing {dopt}", flush=True)
    return 0 if ok else 3


def cmd_vlist(a):
    out = Path(a.out)
    MC.fresh(out)
    if not Path(a.split).exists():
        print(f"V-hist part 3: no {a.split}", file=sys.stderr)
        return 2
    s, s4 = json.load(open(a.split)), json.load(open(SPLIT4))
    same = {sp: list(s["splits"].get(sp, {}).get("train", [])) == list(s4["splits"][sp]["train"]) for sp in SPLITS}
    counts = {sp: len(s["splits"].get(sp, {}).get("train", [])) for sp in SPLITS}
    ok = (sorted(s["splits"]) == sorted(SPLITS) and all(same.values()) and all(v == 950 for v in counts.values())
          and s.get("base_train", {}).get("rule") == "none" and len(s.get("base_train", {}).get("train", [None])) == 0)
    rec = {"check": "V-hist part 3: the training list equals B's mid4 list", "split_file": str(a.split), "split_file_sha256": MC.sha256(a.split),
           "mid4_split_file": str(SPLIT4), "same_train_lists": same, "counts": counts, "passed": ok, "utc": utc()}
    MC.write(out, rec)
    print(f"V-hist part 3: passed {ok}", flush=True)
    return 0 if ok else 3


def windows_of(lengths, frames, f=5):
    return sum(max(T - frames * f + 1, 0) for T in lengths)


def cmd_windows(a):
    import torch
    out = Path(a.out)
    MC.fresh(out)
    s4 = json.load(open(SPLIT4))
    lengths = []
    for sp in SPLITS:
        meta = torch.load(DATA / sp / "metadata.pt", map_location="cpu", weights_only=True)
        if not isinstance(meta, list):
            raise SystemExit(f"metadata.pt of {sp} is not a list")
        by = {Path(m["video_path"]).name: len(m["actions"]) for m in meta}  # ACWMPhysDataset: video_names and seq_lengths = len(actions)
        names = s4["splits"][sp]["train"]
        miss = [n for n in names if n not in by]
        if miss:
            raise SystemExit(f"{sp}: {len(miss)} training names not in metadata.pt (first {miss[:2]})")
        lengths += [by[n] for n in names]
    wb, w4 = windows_of(lengths, 2), windows_of(lengths, H4 + 1)
    logline = next((l.strip() for l in open(B_TRAIN_LOG) if l.startswith("train: ")), "")
    m = re.match(r"train: (\d+) episodes, (\d+) slices", logline)
    ok = bool(m) and int(m.group(1)) == len(lengths) and int(m.group(2)) == wb
    rec = {"check": "V-hist part 4: training windows (predictor_long.slices on the episode lengths)", "episodes": len(lengths),
           "window_frames": {"B": 2, "E5": H4 + 1}, "frameskip": 5, "windows": {"B": wb, "E5": w4}, "B_log_line": logline, "B_count_matches_log": ok,
           "lengths_seen": sorted(set(lengths)), "passed": ok, "utc": utc()}
    MC.write(out, rec)
    print(f"V-hist part 4: passed {ok}; window frames B 2, E5 {H4 + 1}; windows B {wb}, E5 {w4} over {len(lengths)} episodes", flush=True)
    return 0 if ok else 3


def build_cpu(cfg, A):
    """predictor_multi.py build() on the CPU (same hydra calls and arguments)"""
    import contextlib
    import hydra
    import torch
    sys.path.insert(0, str(ROOT / "thread0-clothsize"))
    sys.path.insert(0, str(ROOT / "thread0-clothsize" / "repro" / "colab"))
    from models.visual_world_model import VWorldModel
    from predictor_long import CachedTokens
    real_to = torch.Tensor.to

    def to_cpu(self, *args, **kw):  # models/vit.py: self.bias = generate_mask_matrix(...).to('cuda')
        if args and args[0] == "cuda":
            return self
        return real_to(self, *args, **kw)
    H, P, emb_dim = cfg.num_hist, cfg.num_pred, 384
    torch.Tensor.to = to_cpu
    try:
        pe = hydra.utils.instantiate(cfg.proprio_encoder, in_chans=1, emb_dim=cfg.proprio_emb_dim)
        ae = hydra.utils.instantiate(cfg.action_encoder, in_chans=A, emb_dim=cfg.action_emb_dim)
        pr = hydra.utils.instantiate(cfg.predictor, num_patches=(cfg.img_size // 16) ** 2, num_frames=H,
                                     dim=emb_dim + (cfg.proprio_emb_dim * cfg.num_proprio_repeat + cfg.action_emb_dim * cfg.num_action_repeat) * cfg.concat_dim)
    finally:
        torch.Tensor.to = real_to
    m = VWorldModel(image_size=cfg.img_size, num_hist=H, num_pred=P, encoder=CachedTokens(emb_dim, 14), proprio_encoder=pe,
                    action_encoder=ae, decoder=None, predictor=pr, proprio_dim=cfg.proprio_emb_dim, action_dim=cfg.action_emb_dim,
                    concat_dim=cfg.concat_dim, num_action_repeat=cfg.num_action_repeat, num_proprio_repeat=cfg.num_proprio_repeat,
                    train_encoder=False, train_predictor=True, train_decoder=False)
    return m, pr, ae, pe


def cmd_params(a):
    import torch
    from omegaconf import OmegaConf
    out = Path(a.out)
    MC.fresh(out)
    ref = MC.ref_argv(B_LOG)
    rec = {"check": "parameter counts and one CPU forward pass (design 11: parameter counts before values)", "rows": {}}
    ok = True
    for row, path in (("B", Path(MC.opt_pairs(ref)[0][0])), ("E5", Path(a.slim))):
        S = torch.load(path, map_location="cpu", weights_only=False)
        cfg = OmegaConf.create(S["cfg"])
        A = 6 * cfg.frameskip  # dset.action_dim (six action dims, thread0-clothsize/conf/env/cloth_sim.yaml) * frameskip
        torch.manual_seed(0)
        m, pr, ae, pe = build_cpu(cfg, A)
        H, P = cfg.num_hist, cfg.num_pred
        n = {"predictor": sum(p.numel() for p in pr.parameters()), "action_encoder": sum(p.numel() for p in ae.parameters()),
             "proprio_encoder": sum(p.numel() for p in pe.parameters())}
        obs = {"visual": torch.randn(2, H + P, 196, 384), "proprio": torch.zeros(2, H + P, 1)}
        act = torch.randn(2, H + P, A)
        z_pred, _, _, loss, comp = m(obs, act)
        good = bool(torch.isfinite(loss)) and z_pred.shape[1] == H
        ok = ok and good
        rec["rows"][row] = {"slim": str(path), "num_hist": H, "num_pred": P, "window_frames": H + P, "params": n, "params_total": sum(n.values()),
                            "z_pred_frames": int(z_pred.shape[1]), "forward_ok": good}
    rec["passed"] = ok and rec["rows"]["E5"]["num_hist"] == H4 and rec["rows"]["B"]["num_hist"] == 1
    rec["utc"] = utc()
    MC.write(out, rec)
    print(f"params: B {rec['rows']['B']['params_total']}, E5 {rec['rows']['E5']['params_total']}; forward ok {ok}", flush=True)
    return 0 if rec["passed"] else 3


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("slim", "cmd", "windows"):
        p = sub.add_parser(n)
        p.add_argument("--out", required=True)
        if n == "cmd":
            p.add_argument("--token_devices", default="", help="only when Lab asks (24 GB short): e.g. cpu; default B's cuda:0,cpu")
    q = sub.add_parser("params")
    q.add_argument("--slim", required=True)
    q.add_argument("--out", required=True)
    v = sub.add_parser("vlist")
    v.add_argument("--split", required=True)
    v.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return {"slim": cmd_slim, "cmd": cmd_cmd, "vlist": cmd_vlist, "windows": cmd_windows, "params": cmd_params}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
