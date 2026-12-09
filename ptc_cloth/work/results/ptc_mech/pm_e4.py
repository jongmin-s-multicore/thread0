"""PT-C mechanism, row E4: DINO-WM's predictor with a 3 x 3 local convolution in place of attention, trained with B's trainer and command (design
results/lab/design/20261208_ptc_mechanism/design.md 3.2, 6.1, 7 V-conv, 9e5a33c5; Lab and Designer 2026-12-08; Coder). dino_wm env, GPU (CPU for tests),
cwd thread0-clothsize with repro/env.sh sourced.

The network is the October conv predictor (thread0-predfno/models/pred_variants.py, OperatorPredictor with op "conv"; copied byte for byte here as
predfno_pred_variants.py, sha256 dafeb3d5): the ViT's block layout (pre-LayerNorm residual blocks, depth 6, MLP 2048, dropout 0.1, final LayerNorm, absolute
output) with the attention replaced by down (404 -> 96), a 3 x 3 circular convolution of the 14 x 14 patch grid (LocalConv, one matmul over the 9 shifted
copies, no bias), up (96 -> 404); no positional embedding; one frame (num_hist 1). Width 96 and kernel 3 are the October run's (--op_width 96,
--conv_kernel 3; the October run was fp32 on Cloth Move, E4 uses B's TF32 and bf16, design limit 4).
B's trainer (predictor_multi.py, not changed) builds its predictor with hydra.utils.instantiate(cfg.predictor, num_patches, num_frames, dim) from the slim's
config, so E4 runs B's seed-0 command with a slim copy whose config says predictor._target_ = pm_e4.conv_predictor (depth, mlp_dim and dropout are read from
the same block; heads, emb_dropout and pool are not used by the conv network). Nothing else of the slim changes. The command differs from B's in the slim
(1st positional), the out folder (3rd positional) and --tag (mid4conv).
Tokens: B's placement (--token_devices cuda:0,cpu) or, with --disk_tokens, the disk file of pm_e5_mm.make_disk_encode_split (passed; V-mm on every start) in
<run>/tokens. Only the place of the tokens differs.
Commands:
  slim     <out>/cloth_sim_slim_conv.pt and slim_conv.json (V-one-change of the config: only predictor._target_ differs)
  cmd      <out>/cmd.json from B's seed-0 command (V-one-change of the command)
  params   parameter counts of E4 and B (predictor, action and proprio encoders) and one CPU forward pass of E4
  vconv    V-conv (CPU): one LocalConv layer's output at a token does not change when a token outside its 3 x 3 neighbourhood changes, and does change for a
           neighbour; the receptive field of the whole predictor (tokens whose input reaches one output token, from autograd); block count
  train    --cmd <cmd.json> [--disk_tokens <folder>]: predictor_multi.main with the command (results/ptc_mech on sys.path for the hydra target)
usage (cwd thread0-clothsize, env sourced):
  CUDA_VISIBLE_DEVICES= python results/ptc_mech/pm_e4.py slim --out runs/ptc_mech/e4_train
  CUDA_VISIBLE_DEVICES= python results/ptc_mech/pm_e4.py cmd --out runs/ptc_mech/e4_train
  CUDA_VISIBLE_DEVICES= python results/ptc_mech/pm_e4.py params --slim runs/ptc_mech/e4_train/cloth_sim_slim_conv.pt --out runs/ptc_mech/e4_train/params.json
  CUDA_VISIBLE_DEVICES= python results/ptc_mech/pm_e4.py vconv --out runs/ptc_mech/e4_train/v_conv.json
  python results/ptc_mech/pm_e4.py train --cmd runs/ptc_mech/e4_train/cmd.json --disk_tokens runs/ptc_mech/e4_train/tokens
"""
import argparse
import importlib.util
import json
import math
import os
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("LP_ROOT") or os.environ.get("DINO_WORK") or HERE.parents[1])
sys.path.insert(0, str(ROOT / "results" / "cloth_mid2"))
import m2_checks as MC  # noqa: E402  (passed; its command helpers only)

B_LOG = Path(os.environ.get("PM_B_LOG") or ROOT / "runs/lab/cloth_mid4_seeds03/train.log")
TAG = "mid4conv"
SLIM_NAME = "cloth_sim_slim_conv.pt"
TARGET_B, TARGET_E4 = "models.vit.ViTPredictor", "pm_e4.conv_predictor"
WIDTH, KERNEL = 96, 3
PV_FILE = HERE / "predfno_pred_variants.py"
PV_SHA = "dafeb3d56f1bb8d710a7536da48ea4f33b999330610f598d4b8c041f1cd37a7f"


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def pred_variants():
    """the October module, loaded from the byte copy (its 'from models.vit import FeedForward' resolves to thread0-clothsize's models)"""
    if "predfno_pred_variants" in sys.modules:
        return sys.modules["predfno_pred_variants"]
    if MC.sha256(PV_FILE) != PV_SHA:
        raise SystemExit(f"{PV_FILE}: sha256 differs from the October file's")
    repo = str(ROOT / "thread0-clothsize")
    if repo not in sys.path:
        sys.path.insert(0, repo)
    spec = importlib.util.spec_from_file_location("predfno_pred_variants", PV_FILE)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["predfno_pred_variants"] = mod
    spec.loader.exec_module(mod)
    return mod


def conv_predictor(num_patches, num_frames, dim, depth, mlp_dim, dropout, heads=None, emb_dropout=None, pool=None, **unused):
    """the hydra target of E4's slim: OperatorPredictor(dim, op='conv', grid, depth, mlp_dim, dropout, width 96, kernel 3); one frame"""
    assert num_frames == 1, "the conv predictor takes one frame (num_hist 1)"
    grid = int(round(math.sqrt(num_patches)))
    assert grid * grid == num_patches, num_patches
    return pred_variants().OperatorPredictor(dim, op="conv", grid=grid, depth=depth, mlp_dim=mlp_dim, dropout=dropout, width=WIDTH, kernel=KERNEL)


def conv_text(text):
    lines = text.split("\n")
    hits = [i for i, l in enumerate(lines) if l == f"  _target_: {TARGET_B}"]
    k = [i for i, l in enumerate(lines) if l == "predictor:"]
    if len(hits) != 1 or len(k) != 1 or hits[0] != k[0] + 1:
        raise SystemExit("expected one 'predictor:' block whose first line is the ViTPredictor target")
    new = list(lines)
    new[hits[0]] = f"  _target_: {TARGET_E4}"
    return "\n".join(new), hits[0]


def flat(d, pre=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, f"{pre}{k}."))
        else:
            out[f"{pre}{k}"] = v
    return out


def same_obj(x, y):
    import torch
    if isinstance(x, torch.Tensor):
        return isinstance(y, torch.Tensor) and x.dtype == y.dtype and x.shape == y.shape and bool(torch.equal(x, y))
    if isinstance(x, float) and isinstance(y, float) and x != x and y != y:
        return True
    return x == y


def cmd_slim(a):
    import torch
    from omegaconf import OmegaConf
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    MC.fresh(out / SLIM_NAME)
    src = Path(MC.opt_pairs(MC.ref_argv(B_LOG))[0][0])
    S = torch.load(src, map_location="cpu", weights_only=False)
    text, line = conv_text(S["cfg"])
    S2 = dict(S)
    S2["cfg"] = text
    tmp = out / (SLIM_NAME + ".tmp")
    torch.save(S2, tmp)
    os.replace(tmp, out / SLIM_NAME)
    back = torch.load(out / SLIM_NAME, map_location="cpu", weights_only=False)
    c0 = flat(OmegaConf.to_container(OmegaConf.create(S["cfg"]), resolve=False))
    c1 = flat(OmegaConf.to_container(OmegaConf.create(back["cfg"]), resolve=False))
    dcfg = sorted(k for k in set(c0) | set(c1) if c0.get(k, "<missing>") != c1.get(k, "<missing>"))
    others = [k for k in S if k != "cfg" and not same_obj(S[k], back[k])]
    ok = dcfg == ["predictor._target_"] and c1["predictor._target_"] == TARGET_E4 and list(back) == list(S) and not others
    rec = {"check": "V-one-change of the config (design 7): only predictor._target_ differs from B's slim", "source": str(src), "source_sha256": MC.sha256(src),
           "slim_conv": str(out / SLIM_NAME), "slim_conv_sha256": MC.sha256(out / SLIM_NAME), "cfg_keys_differing": dcfg, "line": line,
           "other_keys_differing": others, "predictor_block": {k: c1[k] for k in c1 if k.startswith("predictor.")}, "width": WIDTH, "kernel": KERNEL,
           "pred_variants_sha256": MC.sha256(PV_FILE), "passed": ok, "utc": utc(), "code_sha256": MC.sha256(__file__)}
    MC.write(out / "slim_conv.json", rec)
    print(f"V-one-change (config): passed {ok}; keys differing {dcfg}", flush=True)
    return 0 if ok else 3


def cmd_cmd(a):
    out = Path(a.out)
    MC.fresh(out / "cmd.json")
    ref = MC.ref_argv(B_LOG)
    new = list(ref)
    pos, _ = MC.opt_pairs(ref)
    new[new.index(pos[0])] = str((out / SLIM_NAME).resolve())
    new[new.index(pos[2])] = str(out.resolve() / "out")
    new[new.index("--tag") + 1] = TAG
    p0, o0 = MC.opt_pairs(ref)
    p1, o1 = MC.opt_pairs(new)
    dpos = [i for i in range(max(len(p0), len(p1))) if p0[i:i + 1] != p1[i:i + 1]]
    dopt = sorted(k for k in set(o0) | set(o1) if o0.get(k) != o1.get(k))
    ok = dpos == [0, 2] and dopt == ["--tag"] and o0.get("--seeds") == o1.get("--seeds") == "0" and len(ref) == len(new)
    start = MC.b_start(B_LOG)
    rec = {"argv": new, "reference_argv": ref, "reference_log": str(B_LOG), "reference_log_sha256": MC.sha256(B_LOG), "positionals_differing": dpos,
           "options_differing": dopt, "seeds": [o0.get("--seeds"), o1.get("--seeds")],
           "V-one-change command": {"passed": ok, "rule": "only the slim (1st positional, conv predictor), the out folder (3rd positional) and --tag differ; --seeds 0"},
           "trainer": {"B_started_utc": start, "files": MC.trainer_record(start or "")}, "utc": utc(), "code_sha256": MC.sha256(__file__)}
    MC.write(out / "cmd.json", rec)
    print(f"V-one-change (command): passed {ok}; positionals differing {dpos}; options differing {dopt}", flush=True)
    return 0 if ok else 3


def build_cpu(cfg, A):
    """predictor_multi.py build() on the CPU (the same hydra calls); models/vit.py's mask '.to("cuda")' kept on the CPU for B's ViT"""
    import hydra
    import torch
    for p in (str(ROOT / "thread0-clothsize"), str(ROOT / "thread0-clothsize" / "repro" / "colab"), str(HERE)):
        if p not in sys.path:
            sys.path.insert(0, p)
    real_to = torch.Tensor.to

    def to_cpu(self, *args, **kw):
        if args and args[0] == "cuda":
            return self
        return real_to(self, *args, **kw)
    torch.Tensor.to = to_cpu
    try:
        pe = hydra.utils.instantiate(cfg.proprio_encoder, in_chans=1, emb_dim=cfg.proprio_emb_dim)
        ae = hydra.utils.instantiate(cfg.action_encoder, in_chans=A, emb_dim=cfg.action_emb_dim)
        pr = hydra.utils.instantiate(cfg.predictor, num_patches=(cfg.img_size // 16) ** 2, num_frames=cfg.num_hist,
                                     dim=384 + (cfg.proprio_emb_dim * cfg.num_proprio_repeat + cfg.action_emb_dim * cfg.num_action_repeat) * cfg.concat_dim)
    finally:
        torch.Tensor.to = real_to
    return pr, ae, pe


def cmd_params(a):
    import torch
    from omegaconf import OmegaConf
    out = Path(a.out)
    MC.fresh(out)
    rec = {"check": "parameter counts and one CPU forward pass of the predictor", "rows": {}}
    for row, path in (("B", Path(MC.opt_pairs(MC.ref_argv(B_LOG))[0][0])), ("E4", Path(a.slim))):
        S = torch.load(path, map_location="cpu", weights_only=False)
        cfg = OmegaConf.create(S["cfg"])
        torch.manual_seed(0)
        pr, ae, pe = build_cpu(cfg, 6 * cfg.frameskip)
        n = {"predictor": sum(p.numel() for p in pr.parameters()), "action_encoder": sum(p.numel() for p in ae.parameters()),
             "proprio_encoder": sum(p.numel() for p in pe.parameters())}
        y = pr(torch.randn(2, 196, 404))
        rec["rows"][row] = {"slim": str(path), "predictor_class": type(pr).__name__, "params": n, "params_total": sum(n.values()),
                            "forward_shape": list(y.shape), "forward_finite": bool(torch.isfinite(y).all())}
    rec["passed"] = rec["rows"]["E4"]["predictor_class"] == "OperatorPredictor" and rec["rows"]["E4"]["forward_shape"] == [2, 196, 404] \
        and rec["rows"]["E4"]["forward_finite"]
    MC.write(out, rec)
    print(f"params: B {rec['rows']['B']['params_total']}, E4 {rec['rows']['E4']['params_total']}", flush=True)
    return 0 if rec["passed"] else 3


def cmd_vconv(a):
    import torch
    out = Path(a.out)
    MC.fresh(out)
    PV = pred_variants()
    torch.manual_seed(0)
    g = 14
    mix = PV.LocalConv(WIDTH, KERNEL)
    h = torch.randn(1, g, g, WIDTH)
    ti, tj = 7, 7
    with torch.no_grad():
        y0 = mix(h)[0, ti, tj]
        far, near = h.clone(), h.clone()
        far[0, (ti + 2) % g, (tj + 3) % g] += 5.0                 # outside the 3 x 3 neighbourhood
        near[0, (ti + 1) % g, (tj - 1) % g] += 5.0                # inside it
        y_far, y_near = mix(far)[0, ti, tj], mix(near)[0, ti, tj]
        far_all = True
        for di in range(g):
            for dj in range(g):
                if min(abs(di - ti), g - abs(di - ti)) <= 1 and min(abs(dj - tj), g - abs(dj - tj)) <= 1:
                    continue
                f2 = h.clone()
                f2[0, di, dj] += 1.0
                far_all = far_all and bool(torch.equal(mix(f2)[0, ti, tj], y0))
    net = PV.OperatorPredictor(404, op="conv", grid=g, depth=6, mlp_dim=2048, dropout=0.0, width=WIDTH, kernel=KERNEL).eval()
    x = torch.randn(1, g * g, 404, requires_grad=True)
    w = torch.randn(404, generator=torch.Generator().manual_seed(1))   # a random read-out: the final LayerNorm makes the plain sum (nearly) constant
    yv = (net(x)[0, ti * g + tj] * w).sum()
    (gx,) = torch.autograd.grad(yv, [x])
    reach = (gx[0].abs().sum(-1) > 0).reshape(g, g)
    rows, cols = reach.any(1).nonzero().flatten().tolist(), reach.any(0).nonzero().flatten().tolist()
    rec = {"check": "V-conv (design 7)", "kernel": KERNEL, "width": WIDTH, "blocks": len(net.blocks), "grid": g,
           "far_token_does_not_change_the_layer_output": bool(torch.equal(y_far, y0)), "every_token_outside_3x3_does_not_change_it": far_all,
           "neighbour_changes_it": bool(not torch.equal(y_near, y0)), "receptive_field_tokens": int(reach.sum()), "receptive_field_rows": len(rows),
           "receptive_field_cols": len(cols), "receptive_field_expected": f"{min(2 * len(net.blocks) + 1, g)} x {min(2 * len(net.blocks) + 1, g)} (circular grid {g} x {g})"}
    rec["passed"] = rec["far_token_does_not_change_the_layer_output"] and far_all and rec["neighbour_changes_it"] and \
        rec["receptive_field_rows"] == rec["receptive_field_cols"] == min(2 * len(net.blocks) + 1, g)
    MC.write(out, rec)
    print(f"V-conv: passed {rec['passed']}; receptive field {rec['receptive_field_rows']} x {rec['receptive_field_cols']} of {g} x {g}", flush=True)
    return 0 if rec["passed"] else 3


def cmd_train(a):
    cmd = json.load(open(a.cmd))
    if not cmd.get("V-one-change command", {}).get("passed"):
        raise SystemExit(f"{a.cmd}: the command check did not pass")
    argv = cmd["argv"]
    sys.path.insert(0, os.getcwd())
    sys.path.insert(0, str(ROOT / "thread0-clothsize" / "repro" / "colab"))
    sys.path.insert(0, str(HERE))                                  # hydra resolves pm_e4.conv_predictor
    import predictor_multi as PM
    if a.disk_tokens:
        import pm_e5_mm
        PM.encode_split = pm_e5_mm.make_disk_encode_split(a.disk_tokens, MC.sha256(argv[2]))
    sys.argv = [argv[1]] + argv[2:]
    PM.main()
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    sub = ap.add_subparsers(dest="command", required=True)
    for n in ("slim", "cmd", "vconv"):
        p = sub.add_parser(n)
        p.add_argument("--out", required=True)
    q = sub.add_parser("params")
    q.add_argument("--slim", required=True)
    q.add_argument("--out", required=True)
    t = sub.add_parser("train")
    t.add_argument("--cmd", required=True)
    t.add_argument("--disk_tokens", default="")
    a = ap.parse_args(argv)
    return {"slim": cmd_slim, "cmd": cmd_cmd, "params": cmd_params, "vconv": cmd_vconv, "train": cmd_train}[a.command](a)


if __name__ == "__main__":
    sys.exit(main())
