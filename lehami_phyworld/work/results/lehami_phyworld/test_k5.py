"""CPU tests of the K5 code (notes/lehami.md, "K5"; Coder 2026-11-27). No GPU; made-up or stored values only.

  CUDA_VISIBLE_DEVICES= le-wm/.venv/bin/python -I results/lehami_phyworld/test_k5.py [--e2e <folder>]

 A  the default (LH-P) and K2 paths are unchanged: train_lehami.py of before K5 (runs/lehami_phyworld/k5/orig, the K2 version, hashes in SHA256SUMS_k2.txt)
    and this one run 4 CPU steps with the same arguments, without --init-encoder and with it: weights of steps 2 and 4, log.jsonl and config.json are equal
 B  a K5 run (--init-encoder --freeze-encoder, 4 CPU steps): the encoder of both checkpoints equals LeWM run1's bit for bit, the other modules changed,
    config.json has freeze_encoder (trainable = all - encoder), log.jsonl has an encoder_check per checkpoint; the K5 config equals the K2 config plus freeze_encoder
 C  the helpers: after freeze_encoder and train_mode the encoder is in eval mode and takes no gradient, the projector is in train mode; the optimizer holds
    no encoder parameter; --freeze-encoder without --init-encoder stops; the run name is k5_arm<A>_s<seed>
 D  k5_check_frozen.py passes on the K5 run and fails on the K2 run (its encoder was trained) and on a K5 run whose checkpoint encoder was altered
 E  k5_report.py: rule 3 (failure place), H-K5a and H-K5b on made-up facts, and a report run with stand-in files (see test_k5_report in the file)
 F  (--e2e) chain_k5.sh with the test hooks (CPU, 4 steps, 8 eval videos) to the end
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import lh_common as C  # noqa: E402

ORIG = C.ROOT / "runs" / "lehami_phyworld" / "k5" / "orig"
N_OK = N_BAD = 0


def ok(cond, msg):
    global N_OK, N_BAD
    print(("ok   " if cond else "FAIL ") + msg, flush=True)
    if cond:
        N_OK += 1
    else:
        N_BAD += 1


SMOKE = ["--steps", "4", "--ckpt-steps", "2,4", "--batch", "4", "--workers", "0", "--device", "cpu", "--precision", "fp32", "--threads", "8", "--max-clips", "64",
         "--log-every", "2", "--val-every", "100000", "--save-every", "100000", "--smoke-img-size", "56", "--val-batches", "2"]


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "8", **kw})


def train(script, out, extra=()):
    return run([sys.executable, "-I", str(script), "--arm", "A", "--seed", "0", "--out", str(out), *SMOKE, *extra])


def log_values(path, kinds=("train", "val")):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    skip = {"sec_per_step", "elapsed_s"}
    return [{k: v for k, v in r.items() if k not in skip} for r in rows if r.get("kind") in kinds]


def same_state(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def cfg_wo(path, *drop):
    c = json.loads(Path(path).read_text())
    for k in ("started_utc", "code_sha256") + drop:
        c.pop(k, None)
    return c


def check_paths_unchanged(tmp):
    sums = dict(line.split()[::-1] for line in (HERE / "SHA256SUMS_k2.txt").read_text().splitlines())
    ok(all(C.sha256_of(ORIG / f) == sums[f] for f in ("lh_common.py", "train_lehami.py")), "the saved files of before K5 have the hashes of SHA256SUMS_k2.txt (the K2 version)")
    for tag, extra in (("default", ()), ("k2", ("--init-encoder", str(C.LEWM_RUN1_WEIGHTS)))):
        ro, rn = train(ORIG / "train_lehami.py", tmp / f"old_{tag}", extra), train(HERE / "train_lehami.py", tmp / f"new_{tag}", extra)
        good = ro.returncode == 0 and rn.returncode == 0
        ok(good, f"{tag} path: 4 CPU steps run with the file of before K5 and with this one (exit {ro.returncode}, {rn.returncode})" + ("" if good else (ro.stderr + rn.stderr)[-300:]))
        if not good:
            continue
        for st in (2, 4):
            wo = torch.load(tmp / f"old_{tag}" / f"weights_step{st}.pt", map_location="cpu", weights_only=True)
            wn = torch.load(tmp / f"new_{tag}" / f"weights_step{st}.pt", map_location="cpu", weights_only=True)
            ok(same_state(wo, wn), f"{tag} path: weights_step{st}.pt equal bit for bit ({len(wo)} tensors)")
        lo, ln = log_values(tmp / f"old_{tag}" / "log.jsonl", ("train", "val", "encoder_check")), log_values(tmp / f"new_{tag}" / "log.jsonl", ("train", "val", "encoder_check"))
        ok(lo == ln and len(lo) >= 2, f"{tag} path: log.jsonl equal ({len(lo)} lines, without the time columns), no encoder_check line")
        co, cn = cfg_wo(tmp / f"old_{tag}" / "config.json"), cfg_wo(tmp / f"new_{tag}" / "config.json")
        ok(co == cn and "freeze_encoder" not in cn, f"{tag} path: config.json equal (except the start time and the code hashes), no freeze_encoder key")


def check_k5_run(tmp):
    k5 = tmp / "k5_armA_s0"
    r = train(HERE / "train_lehami.py", k5, ["--init-encoder", str(C.LEWM_RUN1_WEIGHTS), "--freeze-encoder"])
    ok(r.returncode == 0 and "freeze encoder:" in r.stdout, f"train_lehami.py --init-encoder --freeze-encoder runs on CPU (exit {r.returncode}) " + ("" if r.returncode == 0 else r.stderr[-400:]))
    if r.returncode:
        return
    ref = {k[len("encoder."):]: v for k, v in torch.load(C.LEWM_RUN1_WEIGHTS, map_location="cpu", weights_only=True).items() if k.startswith("encoder.")}
    k2w = torch.load(tmp / "new_k2" / "weights_step4.pt", map_location="cpu", weights_only=True) if (tmp / "new_k2" / "weights_step4.pt").exists() else None
    for st in (2, 4):
        w = torch.load(k5 / f"weights_step{st}.pt", map_location="cpu", weights_only=True)
        enc = {k[len("encoder."):]: v for k, v in w.items() if k.startswith("encoder.")}
        ok(same_state(enc, ref), f"K5 weights_step{st}.pt: the encoder equals LeWM run1's bit for bit ({len(enc)} tensors)")
    w0 = C.build_model("A", seed=0).state_dict()
    w4 = torch.load(k5 / "weights_step4.pt", map_location="cpu", weights_only=True)
    moved = [k for k in w4 if not k.startswith("encoder.") and w4[k].is_floating_point() and not torch.equal(w4[k], w0[k])]
    ok(any(k.startswith("projector.") for k in moved) and any(k.startswith("predictor.") for k in moved), f"K5: the projector and predictor were trained ({len(moved)} tensors changed)")
    if k2w is not None:
        ok(any(k.startswith("encoder.") and not torch.equal(k2w[k], ref[k[len("encoder."):]]) for k in k2w), "K2 run (same steps): its encoder moved away from run1's (so the K5 check is not trivial)")
    ck = json.loads((k5 / "config.json").read_text())
    fz = ck.get("freeze_encoder", {})
    n_all = sum(v.numel() for v in w4.values() if v.is_floating_point()) - sum(b.numel() for k, b in w4.items() if "running_" in k or "num_batches" in k)
    n_enc = sum(v.numel() for k, v in w4.items() if k.startswith("encoder."))
    ok(fz.get("requires_grad") is False and fz.get("in_optimizer") is False and fz.get("eval_mode") is True and fz.get("frozen_parameters") == sum(p.numel() for p in C.build_model("A", seed=0).encoder.parameters())
       and fz.get("trainable_parameters") == ck["parameters"] - fz["frozen_parameters"], f"K5 config.json freeze_encoder: {json.dumps({k: fz.get(k) for k in ('trainable_parameters', 'frozen_parameters')})}")
    if (tmp / "new_k2" / "config.json").exists():
        ok(cfg_wo(k5 / "config.json", "freeze_encoder", "host") == cfg_wo(tmp / "new_k2" / "config.json", "host"), "K5 config.json = K2 config.json + freeze_encoder (all other keys and values equal)")
    ec = [x for x in log_values(k5 / "log.jsonl", ("encoder_check",))]
    ok([e["step"] for e in ec] == [2, 4] and all(e["same_as_start"] and e["encoder_training"] is False and e["encoder_sha256"] == fz["encoder_sha256_start"] for e in ec),
       "K5 log.jsonl: an encoder_check at steps 2 and 4, same as the start, eval mode")
    lt = log_values(k5 / "log.jsonl", ("train",))
    ok(all(np.isfinite([x[k] for k in ("loss", "pos_loss", "mom_loss", "sigreg_loss", "grad_norm")]).all() for x in lt), "K5: the logged loss terms and grad norm are finite")


def check_helpers():
    import importlib
    T = importlib.import_module("train_lehami")
    m = C.build_model("B", seed=1)
    n_tr, n_fr = T.freeze_encoder(m)
    T.train_mode(m, True)
    ok(not m.encoder.training and m.projector.training and m.predictor.training and all(not p.requires_grad for p in m.encoder.parameters())
       and all(p.requires_grad for n, p in m.named_parameters() if not n.startswith("encoder.")), "freeze_encoder + train_mode: encoder eval and no grad, the rest train and grad")
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-3)
    enc_ids = {id(p) for p in m.encoder.parameters()}
    ok(not any(id(p) in enc_ids for g in opt.param_groups for p in g["params"]) and n_tr + n_fr == sum(p.numel() for p in m.parameters()), "the optimizer holds no encoder parameter")
    T.train_mode(m, False)
    ok(m.encoder.training, "train_mode without the freeze: the encoder in train mode (the K2 / LH-P behaviour)")
    r = run([sys.executable, "-I", str(HERE / "train_lehami.py"), "--arm", "A", "--seed", "0", "--freeze-encoder", *SMOKE, "--out", "/nonexistent"])
    ok(r.returncode != 0 and "needs --init-encoder" in (r.stderr + r.stdout), "--freeze-encoder without --init-encoder stops")
    r = run([sys.executable, "-I", "-c", "import sys; sys.argv=['t','--arm','C','--seed','2','--init-encoder','x','--freeze-encoder']; sys.path.insert(0, %r); import train_lehami as T; a=T.parse(); "
             "print(f\"{'k5_' if a.freeze_encoder else 'k2_' if a.init_encoder else ''}arm{a.arm}_s{a.seed}\")" % str(HERE)])
    src = (HERE / "train_lehami.py").read_text()
    ok(r.stdout.split()[:1] == ["k5_armC_s2"] and "name = f\"{'k5_' if args.freeze_encoder else 'k2_' if args.init_encoder else ''}arm{args.arm}_s{args.seed}\"" in src, "the run name is k5_arm<A>_s<seed>")


def check_frozen_script(tmp):
    k5 = tmp / "k5_armA_s0"
    if not (k5 / "weights_step4.pt").exists():
        ok(False, "no K5 run to check")
        return
    r = run([sys.executable, "-I", str(HERE / "k5_check_frozen.py"), str(k5)])
    j = json.loads(r.stdout) if r.stdout.strip().startswith("{") else {}
    ok(r.returncode == 0 and j.get("passed") and j["checkpoints"]["4"]["encoder_equal_bit_for_bit"] and j["last_step"] == 4 and j["last_is_run_end"], "k5_check_frozen.py passes on the K5 run (steps 2 and 4)")
    r = run([sys.executable, "-I", str(HERE / "k5_check_frozen.py"), str(tmp / "new_k2")])
    j = json.loads(r.stdout) if r.stdout.strip().startswith("{") else {}
    ok(r.returncode == 1 and not j.get("passed") and not j["checkpoints"]["4"]["encoder_equal_bit_for_bit"], "k5_check_frozen.py fails on the K2 run (its encoder was trained, no freeze_encoder)")
    bad = tmp / "k5_bad"
    subprocess.run(["cp", "-r", str(k5), str(bad)])
    w = torch.load(bad / "weights_step4.pt", map_location="cpu", weights_only=True)
    k = next(x for x in w if x.startswith("encoder.") and w[x].is_floating_point())
    w[k] = w[k].clone()
    w[k].view(-1)[0] = torch.nextafter(w[k].view(-1)[0], torch.tensor(float("inf"), dtype=w[k].dtype))
    torch.save(w, bad / "weights_step4.pt")
    r = run([sys.executable, "-I", str(HERE / "k5_check_frozen.py"), str(bad)])
    j = json.loads(r.stdout) if r.stdout.strip().startswith("{") else {}
    ok(r.returncode == 1 and not j["checkpoints"]["4"]["encoder_equal_bit_for_bit"] and j["checkpoints"]["2"]["encoder_equal_bit_for_bit"], "k5_check_frozen.py fails when one encoder value of the last checkpoint moved by one ulp")


def check_e2e(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tag = "_test"
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "8", "LH_K5_TAG": tag, "LH_K5_K0OUT": str(out / "k0"), "LH_DEVICE": "cpu", "LH_BENCH": "0",
           "LH_EVAL_STEPS": "4", "LH_EVAL_ARGS": "--fit-videos 64 --max-eval 8 --device cpu", "LH_K0_ARGS": "--fit-videos 64 --max-eval 8"}
    run_dir, log_dir = C.TRAIN_RUNS / f"k5_armA_s0{tag}", C.RUNS / f"k5_armA_s0{tag}"
    for d in (run_dir, log_dir):
        if d.exists():
            subprocess.run(["rm", "-rf", str(d)])
    r = subprocess.run(["bash", str(HERE / "chain_k5.sh"), "A", "0", "--steps", "4", "--ckpt-steps", "4", "--batch", "4", "--workers", "0", "--precision", "fp32", "--threads", "8", "--max-clips", "64",
                        "--log-every", "2", "--val-every", "100000", "--save-every", "100000", "--smoke-img-size", "56", "--val-batches", "2"], capture_output=True, text=True, env=env)
    ok(r.returncode == 0 and "chain k5_armA_s0_test done" in r.stdout and "frozen check passed" in r.stdout,
       f"chain_k5.sh (test hooks, CPU, 4 steps, 8 eval videos) runs to the end (exit {r.returncode}) " + ("" if r.returncode == 0 else r.stdout[-400:] + r.stderr[-400:]))
    s0 = json.loads((log_dir / "step0_check.json").read_text()) if (log_dir / "step0_check.json").exists() else {}
    fc = json.loads((log_dir / "frozen_check.json").read_text()) if (log_dir / "frozen_check.json").exists() else {}
    ok(s0.get("passed") is True and fc.get("passed") is True and (log_dir / "CHAIN_DONE").exists() and (log_dir / "eval_step4" / "eval_step4_cf.npz").exists(),
       "the chain wrote the step-0 check (passed), the frozen check (passed), the evaluation and CHAIN_DONE")
    kj = out / "k0" / "k0_K5_A0_4.json"
    kk = json.loads(kj.read_text()) if kj.exists() else {}
    ok(kk.get("dims") == {"cls": 192, "proj": 96}, "the K0 readout of the K5 checkpoint (K5_A0_4) is there")
    for d in (run_dir, log_dir):
        subprocess.run(["rm", "-rf", str(d)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e2e", default="")
    ap.add_argument("--skip-report", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(8)
    with tempfile.TemporaryDirectory(dir=str(C.RUNS)) as t:
        t = Path(t)
        print("== A: the default and K2 paths")
        check_paths_unchanged(t)
        print("== B: a K5 run")
        check_k5_run(t)
        print("== C: helpers")
        check_helpers()
        print("== D: k5_check_frozen.py")
        check_frozen_script(t)
    if not a.skip_report:
        print("== E: k5_report.py")
        import test_k5_report
        global N_OK, N_BAD
        o, b = test_k5_report.run_all()
        N_OK, N_BAD = N_OK + o, N_BAD + b
    if a.e2e:
        print("== F: chain_k5.sh")
        check_e2e(a.e2e)
    print(f"{N_OK} ok, {N_BAD} failed")
    sys.exit(1 if N_BAD else 0)


if __name__ == "__main__":
    main()
