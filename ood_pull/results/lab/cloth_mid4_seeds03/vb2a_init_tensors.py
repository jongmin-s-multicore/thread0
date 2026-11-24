"""VB2a: the initial tensors of the models that predictor_multi.py and predictor_long.py build for a seed (design 20261112_cloth_mid4_seeds03, 9.1 VB2a; request CB4). CPU only.

The design says that the initial weights of mid4 seed 0 are the ones of the reference run of seed 0 (the existing mixed arm, trained with predictor_long.py on a Colab L4), because
the seed alone decides them. This script builds the model of a seed with the build() code of every script, on the CPU, and compares the tensors by name, bit by bit.
The build() functions are nested in main() of each script and cannot be imported, so their source is cut out of the file (ast), compiled with the module globals of the file and
the same constants (cfg, A = action_dim * frameskip, emb_dim, patch_size, H, P) that main() computes, and called after torch.manual_seed(seed). No copy of the code is kept here:
a change of build() in either file changes what is compared. predictor_multi.build puts the model on a GPU inside "with torch.cuda.device(dev)": that call is replaced by a
no-op context, nothing else of torch is changed. models/vit.py builds its attention mask on 'cuda': the mask hack of predictor_long.py for a CPU test (keep it where it is) is used.

Code paths compared (seed list --seeds, default 0,1,2,3):
  multi        repro/colab/predictor_multi.py of the work tree (the code that trains mid4 seeds 0 and 3)
  long         repro/colab/predictor_long.py of the work tree
  long_head    repro/colab/predictor_long.py of git HEAD (the code of the reference runs: the work tree differs from HEAD only by --base_train and --list_only, not in build())
Tensors compared: the three modules that weights() saves (predictor, action_encoder, proprio_encoder) as "saved" and the whole VWorldModel state_dict as "full".
Per pair: n_tensors, n_equal (bit-equal: dtype, shape and bytes), n_different, n_missing (a name in one only), max_abs_diff, n_equal_constant (equal tensors that are constant, such as
zero biases and ones of LayerNorm: they are equal for every seed), n_equal_nonconstant (must be 0 for two different seeds) and the first different names.
Result: vb2a.pass = seed 0 of multi equals seed 0 of long and of long_head in every tensor; seed_distinct = the seed 3 tensors of multi differ from seeds 0, 1, 2 in every
non-constant tensor. Built-in small checks (checks): the same seed built twice is equal; seed 0 against seed 1 differs; a copy of seed 0 with one element changed by one ulp is found.

usage (cwd = thread0, training env of repro/env.sh; no GPU is used):
  env -i HOME=$HOME PATH=<envs/dino_wm/bin>:/usr/bin:/bin CUDA_VISIBLE_DEVICES= TORCH_HOME=<torch_home> python results/lab/cloth_mid4_seeds03/vb2a_init_tensors.py
      [--out results/lab/cloth_mid4_seeds03/values/vb2a.json] [--seeds 0,1,2,3] [--multi <file>] [--long <file>] [--slim <slim.pt>] [--data_root $DATASET_DIR]
(--multi and --long take another file: the test of the script uses a copy of predictor_multi.py that draws one more random number before the model is built.)
Exit code 0 when vb2a.pass and seed_distinct and every check hold, 1 when one fails, 2 for a crash.
"""
import argparse
import ast
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # nothing of this script may reach a GPU
sys.dont_write_bytecode = True
import torch  # noqa: E402

ROOT = os.environ["DINO_WORK"]
REPO = f"{ROOT}/thread0"
SAVED = ("predictor", "action_encoder", "proprio_encoder")  # what predictor_*.py weights() writes into a checkpoint


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def nested_source(path, outer="main", inner="build"):
    """the source of `def inner` nested in `def outer` of a file, dedented"""
    src = open(path).read()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.FunctionDef) and node.name == outer:
            for sub in ast.walk(node):
                if isinstance(sub, ast.FunctionDef) and sub.name == inner:
                    return textwrap.dedent("\n".join(src.split("\n")[sub.lineno - 1:sub.end_lineno]))
    raise SystemExit(f"{path}: no def {inner} inside def {outer}")


class _Cuda:
    def __getattr__(self, k):
        return (lambda dev: contextlib.nullcontext()) if k == "device" else getattr(torch.cuda, k)


class _Torch:
    """torch with torch.cuda.device(...) as a context that does nothing (predictor_multi.build wraps the model construction in it); every other name is torch's"""
    cuda = _Cuda()

    def __getattr__(self, k):
        return getattr(torch, k)


def compile_build(path, modname, consts, shim_torch):
    mod = load_module(modname, path)
    ns = dict(vars(mod))
    if shim_torch:
        ns["torch"] = _Torch()
    ns.update(consts)
    exec(compile(nested_source(path), f"{path}:build", "exec"), ns)
    return ns["build"]


def states(model, parts):
    """{name: tensor} of the saved modules ("saved") and of the whole model ("full")"""
    saved = {f"{k}.{n}": t.detach().clone() for k, m in zip(SAVED, parts) for n, t in m.state_dict().items()}
    return {"saved": saved, "full": {n: t.detach().clone() for n, t in model.state_dict().items()}}


def same_bits(a, b):
    f = lambda t: t.detach().cpu().reshape(-1).contiguous().view(torch.uint8)
    return a.dtype == b.dtype and a.shape == b.shape and bool(torch.equal(f(a), f(b)))


def is_constant(t):
    return t.numel() > 0 and bool((t == t.reshape(-1)[0]).all())


def compare(a, b):
    """tensors a and b ({name: tensor}) by name"""
    names = sorted(set(a) | set(b))
    out = {"n_tensors": len(names), "n_equal": 0, "n_different": 0, "n_missing": 0, "n_equal_constant": 0, "n_equal_nonconstant": 0, "max_abs_diff": 0.0, "different": []}
    for n in names:
        if n not in a or n not in b:
            out["n_missing"] += 1
            continue
        x, y = a[n], b[n]
        if same_bits(x, y):
            out["n_equal"] += 1
            out["n_equal_constant" if is_constant(x) else "n_equal_nonconstant"] += 1
            continue
        out["n_different"] += 1
        d = float("inf") if x.shape != y.shape else float((x.double() - y.double()).abs().max())
        out["max_abs_diff"] = max(out["max_abs_diff"], d)
        if len(out["different"]) < 8:
            out["different"].append({"name": n, "max_abs_diff": d})
    return out


def main(argv):
    sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=f"{ROOT}/results/lab/cloth_mid4_seeds03/values/vb2a.json")
    ap.add_argument("--seeds", default="0,1,2,3")
    ap.add_argument("--multi", default=f"{REPO}/repro/colab/predictor_multi.py")
    ap.add_argument("--long", default=f"{REPO}/repro/colab/predictor_long.py")
    ap.add_argument("--slim", default=f"{ROOT}/runs/cloth_size/slim/cloth_sim_slim.pt")
    ap.add_argument("--data_root", default=os.environ.get("DATASET_DIR", os.environ["DINO_WORK"] + "/data"))
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args(argv)
    t0 = time.time()
    torch.set_num_threads(a.threads)
    os.chdir(REPO)
    sys.path[:0] = [REPO, f"{REPO}/repro/colab"]
    import hydra
    from omegaconf import OmegaConf
    seeds = [int(s) for s in a.seeds.split(",")]
    # the constants that main() of both scripts computes before build()
    pl = load_module("predictor_long", a.long) if os.path.abspath(a.long) != os.path.abspath(f"{REPO}/repro/colab/predictor_long.py") else None
    if pl is None:
        import predictor_long as pl  # noqa: F811
    S = torch.load(a.slim, map_location="cpu")
    cfg = OmegaConf.create(S["cfg"])
    H, P, f = cfg.num_hist, cfg.num_pred, cfg.frameskip
    ds = OmegaConf.create(OmegaConf.to_container(cfg.env.dataset))
    ds.data_path = pl.remap(ds.data_path, a.data_root)
    with contextlib.redirect_stdout(io.StringIO()):  # the loader prints its split indices
        _, trajs = hydra.utils.call(ds, num_hist=H, num_pred=P, frameskip=f)
    A = trajs["train"].dataset.action_dim * f
    with contextlib.redirect_stdout(io.StringIO()):
        enc = hydra.utils.instantiate(cfg.encoder)
    emb_dim, patch_size = enc.emb_dim, enc.patch_size
    del enc
    import models.vit as vit  # models/vit.py builds its attention mask on 'cuda': keep it where it is (the mask hack of predictor_long.py for a CPU test)

    class _Stay(torch.Tensor):
        def to(self, *x, **k):
            return self.as_subclass(torch.Tensor)
    _gen = vit.generate_mask_matrix
    vit.generate_mask_matrix = lambda npatch, nwindow: _gen(npatch, nwindow).as_subclass(_Stay)
    consts = {"cfg": cfg, "A": A, "emb_dim": emb_dim, "patch_size": patch_size, "H": H, "P": P, "dev": "cpu"}
    head = subprocess.run(["git", "-C", REPO, "show", "HEAD:repro/colab/predictor_long.py"], capture_output=True, text=True, check=True).stdout
    tmp = tempfile.mkdtemp(prefix="vb2a_")
    head_path = f"{tmp}/predictor_long_head.py"
    open(head_path, "w").write(head)
    builds = {"multi": compile_build(a.multi, "predictor_multi_vb2a", consts, True), "long": compile_build(a.long, "predictor_long_vb2a", consts, False),
              "long_head": compile_build(head_path, "predictor_long_head", consts, False)}

    def build(path, seed):
        torch.manual_seed(seed)  # as both scripts do right before build()
        if path == "multi":
            R = builds["multi"]("cpu")
            return states(R["model"], (R["pred"], R["ae"], R["pe"]))
        model, pred, ae, pe, _, _ = builds[path]()
        return states(model, (pred, ae, pe))
    T = {(p, s): build(p, s) for s in seeds for p in builds}
    res = {"made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "device": "cpu", "torch": torch.__version__, "seeds": seeds,
           "constants": {"A": A, "emb_dim": emb_dim, "patch_size": patch_size, "num_hist": H, "num_pred": P, "frameskip": f, "slim": a.slim, "slim_sha256": sha256(a.slim)},
           "code": {"multi": {"path": os.path.abspath(a.multi), "sha256": sha256(a.multi)}, "long": {"path": os.path.abspath(a.long), "sha256": sha256(a.long)},
                    "long_head": {"git": subprocess.run(["git", "-C", REPO, "log", "-1", "--format=%h", "--", "repro/colab/predictor_long.py"], capture_output=True, text=True).stdout.strip(),
                                  "sha256": hashlib.sha256(head.encode()).hexdigest()}}}
    res["multi_vs_long"] = {f"seed{s}": {g: {p: compare(T[("multi", s)][g], T[(p, s)][g]) for p in ("long", "long_head")} for g in ("saved", "full")} for s in seeds}
    res["seed_pairs_multi"] = {f"{x}_vs_{y}": {g: compare(T[("multi", x)][g], T[("multi", y)][g]) for g in ("saved", "full")} for i, x in enumerate(seeds) for y in seeds[i + 1:]}
    ok_equal = all(c["n_different"] == 0 and c["n_missing"] == 0 for s in seeds for g in res["multi_vs_long"][f"seed{s}"].values() for c in g.values())
    res["vb2a"] = {"seed": 0, "n_tensors_saved": res["multi_vs_long"]["seed0"]["saved"]["long"]["n_tensors"] if 0 in seeds else None,
                   "n_equal_saved": res["multi_vs_long"]["seed0"]["saved"]["long"]["n_equal"] if 0 in seeds else None,
                   "max_abs_diff_saved": max(res["multi_vs_long"]["seed0"]["saved"][p]["max_abs_diff"] for p in ("long", "long_head")) if 0 in seeds else None,
                   "pass": bool(0 in seeds and all(c["n_different"] == 0 and c["n_missing"] == 0 for g in res["multi_vs_long"]["seed0"].values() for c in g.values())),
                   "pass_all_seeds": bool(ok_equal)}
    new = max(seeds)
    others = [s for s in seeds if s != new]
    res["seed_distinct"] = {"seed": new, "against": others, "pass": bool(others and all(res["seed_pairs_multi"][f"{min(new, s)}_vs_{max(new, s)}"][g]["n_equal_nonconstant"] == 0
                                                                                      and res["seed_pairs_multi"][f"{min(new, s)}_vs_{max(new, s)}"][g]["n_different"] > 0 for s in others for g in ("saved", "full")))}
    # small checks: the comparison itself
    t_a, t_b = build("multi", seeds[0]), build("multi", seeds[0])
    twice = compare(t_a["saved"], t_b["saved"])
    other = compare(T[("multi", seeds[0])]["saved"], T[("multi", seeds[1])]["saved"]) if len(seeds) > 1 else None
    nudged = {k: v.clone() for k, v in t_a["saved"].items()}
    key = max(nudged, key=lambda k: nudged[k].numel())
    flat = nudged[key].reshape(-1)
    flat[0] = torch.nextafter(flat[0], torch.tensor(float("inf"), dtype=flat.dtype))
    ulp = compare(t_a["saved"], nudged)
    res["checks"] = {"same_seed_built_twice_equal": twice["n_different"] == 0 and twice["n_equal"] == twice["n_tensors"],
                     "seed_a_vs_seed_b_differ": bool(other and other["n_different"] > 0 and other["max_abs_diff"] > 0), "one_ulp_found": ulp["n_different"] == 1 and ulp["different"][0]["name"] == key,
                     "one_ulp_tensor": key, "same_seed_twice": twice, "one_ulp": ulp}
    res["checks"]["all"] = bool(res["checks"]["same_seed_built_twice_equal"] and res["checks"]["seed_a_vs_seed_b_differ"] and res["checks"]["one_ulp_found"])
    res["seconds"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    tmpf = a.out + ".tmp"
    json.dump(res, open(tmpf, "w"), indent=1)
    os.replace(tmpf, a.out)
    v = res["vb2a"]
    print(f"VB2a seed 0, multi against long and long_head: saved tensors {v['n_tensors_saved']}, equal {v['n_equal_saved']}, max |diff| {v['max_abs_diff_saved']}, pass {v['pass']} (all seeds {v['pass_all_seeds']})")
    for s in seeds:
        for g in ("saved", "full"):
            c = res["multi_vs_long"][f"seed{s}"][g]["long"]
            print(f"  seed {s} {g}: {c['n_equal']} of {c['n_tensors']} tensors equal to long, {res['multi_vs_long'][f'seed{s}'][g]['long_head']['n_equal']} to long_head")
    for k, pair in res["seed_pairs_multi"].items():
        c = pair["saved"]
        print(f"  seeds {k} (multi, saved): {c['n_tensors']} tensors, {c['n_equal']} equal ({c['n_equal_constant']} constant, {c['n_equal_nonconstant']} not constant), {c['n_different']} different, max |diff| {c['max_abs_diff']:.4g}")
    print(f"seed {new} differs from {others} in every non-constant tensor: {res['seed_distinct']['pass']}")
    print(f"checks: {res['checks']['all']} (same seed twice equal {res['checks']['same_seed_built_twice_equal']}, seeds differ {res['checks']['seed_a_vs_seed_b_differ']}, one ulp found {res['checks']['one_ulp_found']})")
    print(f"written {a.out} ({res['seconds']} s)")
    return 0 if (res["vb2a"]["pass"] and res["seed_distinct"]["pass"] and res["checks"]["all"]) else 1


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except SystemExit:
        raise
    except Exception as ex:  # a crash is exit code 2
        import traceback
        traceback.print_exc()
        print(f"crash: {ex!r}", file=sys.stderr)
        sys.exit(2)
