"""VS3: the new trainer predictor_multi_lr.py is neutral and drops the learning rate at the chosen step (design 20261119_cloth_mid4_lr_schedule, 9.1 VS3 and 11 CS1 small check; Coder 2026-11-19).
CPU only, no GPU. The method is that of results/lab/cloth_mid4_longer/vl2_milestone_check.py (VL2): the trainers run on the CPU through the same harness (the child mode: torch.cuda.device(...) does nothing,
torch.cuda.set_device / manual_seed / synchronize / empty_cache do nothing, models/vit.py keeps its attention mask where it is), float32 (no --amp, no --tf32), with the arguments of the chain apart from the device and the
speed switches: seed 0, mid4 data (--base_train none and the four extra splits, --tag mid4), --max_episodes 8, --ref_epoch_steps 6 steps per epoch, --epochs 1,2,3,4 (a weights file and a validation at every epoch).
Dropout then draws from the CPU generator that torch.manual_seed(seed) seeds. What the check cannot say: whether two GPU runs are bit-equal (bf16 kernels and atomics can differ run to run on a GPU). It says that the new code path
changes nothing when no drop is asked for and changes the learning rate exactly where it is asked to.

Runs (all seed 0, same data and settings; the trainer and the options differ):
  orig        predictor_multi.py (the trainer of the 30-epoch test, sha256 d0a42d7f...)
  orig_again  the same again (the determinism control: if two runs of one setting differ, the comparisons below say nothing)
  off         predictor_multi_lr.py without the two options
  neutral     predictor_multi_lr.py --lr_drop_epoch 3 --lr_drop_factor 1.0
  drop        predictor_multi_lr.py --lr_drop_epoch 3 --lr_drop_factor 0.1   (the drop is between step 12 and step 13: 6 steps per epoch, epochs 1 and 2 before it; the real run: step 61,875 and 61,876)
  err_*       predictor_multi_lr.py with options that must be refused: a factor without an epoch, an epoch after the last epoch, a factor of 0, a negative factor
Every AdamW.step of every run is recorded with the learning rates of its param groups (the child mode wraps AdamW.step: the two optimizers are told apart by the order in which the trainer builds them, the predictor's first).
Compared bit by bit (every tensor of predictor, action_encoder, proprio_encoder by name; equal = the same bytes):
  determinism   orig against orig_again at epochs 1-4
  off, neutral  against orig at epochs 1-4 (all equal)
  drop          against orig: equal at epochs 1 and 2 (before the drop), different at epochs 3 and 4 (the drop changed the training)
Learning rates: the step trace and the lr_predictor / lr_action_encoder of every epoch record of the jsonl log. off, neutral, orig: the values of the config (predictor_lr, action_encoder_lr of the slim file's cfg) at every step;
drop: the values of the config for the steps 1-12 and the config value times 0.1 for the steps 13-24, both optimizers, and the same per epoch (epochs 1, 2 and 3, 4). The records of off and neutral, and the epoch-0 and epoch
train and validation losses of off, neutral and orig, equal those of orig.
pass = every run ended as expected (the five runs with rc 0, the four err_ runs with a non-zero rc and the message of the assertion) and the determinism control is bit-equal and every comparison above holds.
The json has the device, precision, threads, torch version, the sha256 of both trainers and of the files used, the commands, every comparison (tensors compared, equal, different, largest absolute difference) and pass.
Exit code 0 when pass, 1 when not, 2 for a crash.

usage (cwd = thread0, the training environment of repro/env.sh; the file is not changed to run it):
  env -i HOME=$HOME PATH=$DINO_WORK/envs/dino_wm/bin:/usr/bin:/bin CUDA_VISIBLE_DEVICES= TORCH_HOME=<torch_home> OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 python results/lab/cloth_mid4_lr/vs3_check_lr.py
      [--work <dir>] [--out <json>] [--threads 4] [--parallel 2] [--drop_epoch 3] [--ref_epoch_steps 6] [--compare_only] [--only run1,run2]
  --compare_only  do not train: compare the files that are already in --work.   --only  a comma list of the runs above (a smoke test).
"""
import argparse
import contextlib
import hashlib
import json
import os
import platform
import subprocess
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True

ROOT = os.environ["DINO_WORK"]
REPO = f"{ROOT}/thread0"
COLAB = f"{REPO}/repro/colab"
SLIM = f"{ROOT}/runs/cloth_size/slim/cloth_sim_slim.pt"
DATA_ROOT = os.environ.get("DATASET_DIR", os.environ["DINO_WORK"] + "/data")
EPOCHS = "1,2,3,4"
N_EPOCHS = 4
SHA_ORIG = "d0a42d7f6479e9f90e9953756ba28839adb80d582d0716ca4676a93f62943afe"


def rule(m, n):
    return f"mod{m}=" + ".".join(str(i) for i in range(n))


DATA_ARGS = ["--tag", "mid4", "--extra_split", "a060_train,a080_train,a125_train,a160_train", "--extra_train", "all:" + rule(40, 19), "--base_train", "none"]
TAG, SEED = "mid4", 0


def run_table(drop_epoch):
    """name -> (trainer file, extra arguments, kind): kind 'train' ends with rc 0, 'refuse' ends with a non-zero rc and the message of the assertion"""
    m, lr = f"{COLAB}/predictor_multi.py", f"{COLAB}/predictor_multi_lr.py"
    return {
        "orig": (m, [], "train"), "orig_again": (m, [], "train"), "off": (lr, [], "train"),
        "neutral": (lr, ["--lr_drop_epoch", str(drop_epoch), "--lr_drop_factor", "1.0"], "train"),
        "drop": (lr, ["--lr_drop_epoch", str(drop_epoch), "--lr_drop_factor", "0.1"], "train"),
        "err_factor_alone": (lr, ["--lr_drop_factor", "0.1"], "refuse"),
        "err_epoch_after_last": (lr, ["--lr_drop_epoch", str(N_EPOCHS + 5), "--lr_drop_factor", "0.1"], "refuse"),
        "err_factor_zero": (lr, ["--lr_drop_epoch", str(drop_epoch), "--lr_drop_factor", "0"], "refuse"),
        "err_factor_negative": (lr, ["--lr_drop_epoch", str(drop_epoch), "--lr_drop_factor", "-0.5"], "refuse"),
    }


def child(argv):
    """the trainer's main() on the CPU: the arguments after `--child` are the trainer file and its own. With VS3_TRACE=<file> every AdamW.step is recorded (optimizer, step number, learning rates) and written when the run ends."""
    import runpy
    import torch
    torch.cuda.device = lambda d: contextlib.nullcontext()
    for name in ("set_device", "manual_seed", "synchronize", "empty_cache"):
        setattr(torch.cuda, name, lambda *a, **k: None)
    os.chdir(REPO)
    sys.path[:0] = [REPO, COLAB]
    import models.vit as vit  # models/vit.py builds its attention mask on 'cuda': keep it where it is

    class _Stay(torch.Tensor):
        def to(self, *x, **k):
            return self.as_subclass(torch.Tensor)
    _gen = vit.generate_mask_matrix
    vit.generate_mask_matrix = lambda npatch, nwindow: _gen(npatch, nwindow).as_subclass(_Stay)
    trace, created = [], []
    trace_path = os.environ.get("VS3_TRACE")
    if trace_path:
        _init, _step = torch.optim.AdamW.__init__, torch.optim.AdamW.step

        def init(self, *a, **k):
            _init(self, *a, **k)
            self._vs3_name = ("predictor", "action_proprio")[len(created)] if len(created) < 2 else f"extra{len(created)}"
            self._vs3_n = 0
            created.append(self._vs3_name)

        def step(self, *a, **k):
            self._vs3_n += 1
            trace.append({"opt": self._vs3_name, "step": self._vs3_n, "lr": [float(g["lr"]) for g in self.param_groups]})
            return _step(self, *a, **k)
        torch.optim.AdamW.__init__, torch.optim.AdamW.step = init, step
    script = argv[0]
    sys.argv = [script] + argv[1:]
    try:
        runpy.run_path(script, run_name="__main__")
    finally:
        if trace_path:
            json.dump({"created": created, "steps": trace}, open(trace_path, "w"))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def load(path):
    import torch
    return torch.load(path, map_location="cpu")


def same_bits(a, b):
    import torch
    f = lambda t: t.detach().cpu().reshape(-1).contiguous().view(torch.uint8)
    return a.dtype == b.dtype and a.shape == b.shape and bool(torch.equal(f(a), f(b)))


def compare_weights(pa, pb):
    """the three saved modules of two weights files, tensor by tensor: the name sets, bit equality, the largest absolute difference (double)"""
    A, B = load(pa), load(pb)
    out = {"n_tensors": 0, "n_equal": 0, "n_different": 0, "max_abs_diff": 0.0, "names_equal": True, "different": []}
    for mod in ("predictor", "action_encoder", "proprio_encoder"):
        if set(A[mod]) != set(B[mod]):
            out["names_equal"] = False
        for n in sorted(set(A[mod]) | set(B[mod])):
            out["n_tensors"] += 1
            if n in A[mod] and n in B[mod] and same_bits(A[mod][n], B[mod][n]):
                out["n_equal"] += 1
                continue
            out["n_different"] += 1
            d = float("inf") if not (n in A[mod] and n in B[mod]) else float((A[mod][n].double() - B[mod][n].double()).abs().max())
            out["max_abs_diff"] = max(out["max_abs_diff"], d)
            if len(out["different"]) < 6:
                out["different"].append({"name": f"{mod}.{n}", "max_abs_diff": d})
    return out


def records(path):
    out = []
    for line in open(path):
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out


def lr_expected(base, drop_epoch, factor, spe, n_epochs):
    """expected learning rates per epoch (1..n) and per step (1..n*spe) of both optimizers: the config value, times the factor from the drop epoch on (the same float product the trainer computes)"""
    per_epoch, per_step = {}, {"predictor": [], "action_proprio": []}
    for e in range(1, n_epochs + 1):
        f = factor if (drop_epoch and e >= drop_epoch) else None
        lp = [base["predictor"] * f] if f is not None else [base["predictor"]]
        la = [base["action_proprio"] * f] if f is not None else [base["action_proprio"]]
        per_epoch[e] = {"lr_predictor": lp, "lr_action_encoder": la}
        per_step["predictor"] += [lp] * spe
        per_step["action_proprio"] += [la] * spe
    return per_epoch, per_step


def main(argv):
    if argv and argv[0] == "--child":
        return child(argv[1:])
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--work", default=f"{ROOT}/runs/lab/cloth_mid4_lr/vs3")
    ap.add_argument("--out", default=f"{ROOT}/results/lab/cloth_mid4_lr/values/vs3.json")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--parallel", type=int, default=2)
    ap.add_argument("--drop_epoch", type=int, default=3)
    ap.add_argument("--ref_epoch_steps", type=int, default=6)
    ap.add_argument("--max_episodes", type=int, default=8)
    ap.add_argument("--only", default="")
    ap.add_argument("--compare_only", action="store_true")
    a = ap.parse_args(argv)
    a.work, a.out = os.path.abspath(a.work), os.path.abspath(a.out)  # the children change their working directory
    table = run_table(a.drop_epoch)
    names = [n for n in (a.only.split(",") if a.only else table) if n]
    assert all(n in table for n in names), f"--only: names from {list(table)}"
    assert 1 < a.drop_epoch <= N_EPOCHS, "the drop epoch is 2..4 (some epochs before it)"
    t0 = time.time()
    import torch
    from omegaconf import OmegaConf
    S = torch.load(SLIM, map_location="cpu")
    cfg = OmegaConf.create(S["cfg"])
    base = {"predictor": float(cfg.training.predictor_lr), "action_proprio": float(cfg.training.action_encoder_lr)}
    procs, cmds = {}, {}

    def start(name):
        trainer, extra, _ = table[name]
        out = os.path.join(a.work, name)
        os.makedirs(out, exist_ok=True)
        for f in os.listdir(out):
            os.remove(os.path.join(out, f))
        cmd = [sys.executable, os.path.abspath(__file__), "--child", trainer, SLIM, DATA_ROOT, out, "--seeds", str(SEED), "--devices", "cpu", "--token_devices", "cpu", "--workers", "2",
               "--epochs", EPOCHS, "--val_every", "5", "--held_out_max", "0", "--max_episodes", str(a.max_episodes), "--ref_epoch_steps", str(a.ref_epoch_steps)] + DATA_ARGS + extra
        env = dict(os.environ, OMP_NUM_THREADS=str(a.threads), MKL_NUM_THREADS=str(a.threads), OMP_WAIT_POLICY="PASSIVE", CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1",
                   VS3_TRACE=os.path.join(a.work, f"{name}.trace.json"))
        cmds[name] = " ".join(cmd[2:])
        procs[name] = subprocess.Popen(cmd, stdout=open(os.path.join(a.work, f"{name}.log"), "w"), stderr=subprocess.STDOUT, env=env, cwd=REPO)
        print(f"started {name}: pid {procs[name].pid}", flush=True)

    rcs = {}
    if a.compare_only:
        rcs = {n: None for n in names}
    else:
        os.makedirs(a.work, exist_ok=True)
        pending, running = list(names), []
        while pending or running:
            while pending and len(running) < a.parallel:
                n = pending.pop(0)
                start(n)
                running.append(n)
            time.sleep(2)
            for n in list(running):
                rc = procs[n].poll()
                if rc is not None:
                    rcs[n] = rc
                    running.remove(n)
                    print(f"ended {n}: rc {rc} after {time.time() - t0:.0f} s", flush=True)
    res = {"made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "device": "cpu", "precision": "float32 (no --amp, no --tf32)", "CUDA_VISIBLE_DEVICES": "(empty)", "torch": torch.__version__,
           "python": platform.python_version(), "threads_per_run": a.threads, "parallel_runs": a.parallel, "cpu_count": os.cpu_count(), "runs": names, "children_rc": rcs, "seed": SEED, "data": "mid4 (as the chain)",
           "max_episodes": a.max_episodes, "ref_epoch_steps": a.ref_epoch_steps, "epochs": EPOCHS, "drop_epoch": a.drop_epoch, "base_learning_rates_of_the_config": base,
           "files": {"script": {"path": os.path.abspath(__file__), "sha256": sha256(os.path.abspath(__file__))},
                     "predictor_multi": {"path": f"{COLAB}/predictor_multi.py", "sha256": sha256(f"{COLAB}/predictor_multi.py"), "expected_sha256": SHA_ORIG},
                     "predictor_multi_lr": {"path": f"{COLAB}/predictor_multi_lr.py", "sha256": sha256(f"{COLAB}/predictor_multi_lr.py")},
                     "predictor_long": {"path": f"{COLAB}/predictor_long.py", "sha256": sha256(f"{COLAB}/predictor_long.py")}, "slim": {"path": SLIM, "sha256": sha256(SLIM)}},
           "work": a.work, "commands": cmds}
    checks = {}
    # ---- every run ended as expected
    ok_end = {}
    for n in names:
        kind = table[n][2]
        log = os.path.join(a.work, f"{n}.log")
        text = open(log).read() if os.path.exists(log) else ""
        if a.compare_only:
            ok_end[n] = True
        elif kind == "train":
            ok_end[n] = bool(rcs[n] == 0)
        else:
            ok_end[n] = bool(rcs[n] not in (0, None) and ("lr_drop" in text) and "AssertionError" in text)
    checks["runs_ended_as_expected"] = bool(all(ok_end.values()))
    res["runs_ended_as_expected"] = ok_end
    model = None
    for n in names:
        if table[n][2] == "train" and os.path.isdir(os.path.join(a.work, n)):
            logs = [x for x in os.listdir(os.path.join(a.work, n)) if x.endswith(f"_{TAG}_s{SEED}.jsonl")]
            if logs:
                model = logs[0][:-len(".jsonl")]
                break
    if model is None:
        res["error"] = "no training log found: see the logs in the work folder"
        res["checks"], res["pass"] = checks, False
    else:
        f = lambda run, ep: os.path.join(a.work, run, f"{model}_ep{ep}.pt")
        train_runs = [n for n in names if table[n][2] == "train"]
        recs = {n: records(os.path.join(a.work, n, model + ".jsonl")) for n in train_runs}
        trace = {n: json.load(open(os.path.join(a.work, f"{n}.trace.json"))) for n in train_runs if os.path.exists(os.path.join(a.work, f"{n}.trace.json"))}
        eps = list(range(1, N_EPOCHS + 1))

        def cmp(x, y, which):
            return {f"ep{e}": compare_weights(f(x, e), f(y, e)) for e in which}
        equal = lambda c: all(v["n_different"] == 0 and v["n_tensors"] > 0 and v["names_equal"] for v in c.values())
        differ = lambda c: all(v["n_different"] > 0 for v in c.values())
        if "orig" in names and "orig_again" in names:
            res["determinism_orig_vs_orig_again"] = cmp("orig", "orig_again", eps)
            checks["deterministic"] = equal(res["determinism_orig_vs_orig_again"])
        for n in ("off", "neutral"):
            if n in names and "orig" in names:
                res[f"weights_{n}_vs_orig"] = cmp(n, "orig", eps)
                checks[f"{n}_equals_orig_at_every_epoch"] = equal(res[f"weights_{n}_vs_orig"])
        if "drop" in names and "orig" in names:
            before = [e for e in eps if e < a.drop_epoch]
            after = [e for e in eps if e >= a.drop_epoch]
            res["weights_drop_vs_orig_before_the_drop"] = cmp("drop", "orig", before)
            res["weights_drop_vs_orig_from_the_drop"] = cmp("drop", "orig", after)
            checks["drop_equals_orig_before_the_drop_epoch"] = equal(res["weights_drop_vs_orig_before_the_drop"])
            checks["drop_differs_from_orig_from_the_drop_epoch"] = differ(res["weights_drop_vs_orig_from_the_drop"])
        if "orig" in names:
            checks["training_moved"] = compare_weights(f("orig", 1), f("orig", N_EPOCHS))["n_different"] > 0
        # ---- learning rates: the records and the step trace
        spe = a.ref_epoch_steps
        lrchk = {}
        for n, factor, drop in (("off", 1.0, 0), ("neutral", 1.0, a.drop_epoch), ("drop", 0.1, a.drop_epoch), ("orig", 1.0, 0)):
            if n not in names:
                continue
            per_epoch, per_step = lr_expected(base, drop, factor, spe, N_EPOCHS)
            rec_ok, rec_seen = True, {}
            for e in eps:
                r = [x for x in recs[n] if x.get("epoch") == e]
                if n == "orig":
                    rec_seen[e] = None
                    continue
                got = (r[0].get("lr_predictor"), r[0].get("lr_action_encoder")) if len(r) == 1 else None
                rec_seen[e] = got
                rec_ok &= bool(got == (per_epoch[e]["lr_predictor"], per_epoch[e]["lr_action_encoder"]))
            tr = trace.get(n)
            step_ok, step_info = None, None
            if tr is not None:
                step_ok = bool(tr["created"][:2] == ["predictor", "action_proprio"])
                counts = {}
                for o in ("predictor", "action_proprio"):
                    seq = [s["lr"] for s in sorted((s for s in tr["steps"] if s["opt"] == o), key=lambda s: s["step"])]
                    counts[o] = len(seq)
                    step_ok &= bool(seq == per_step[o])
                step_info = {"steps_per_optimizer": counts, "expected_steps": N_EPOCHS * spe}
                if n == "drop":
                    first_low = {o: next((s["step"] for s in sorted((s for s in tr["steps"] if s["opt"] == o), key=lambda s: s["step"]) if s["lr"] != [base[o]]), None) for o in ("predictor", "action_proprio")}
                    step_info["first_step_at_the_dropped_rate"] = first_low
                    step_info["expected_first_step_at_the_dropped_rate"] = (a.drop_epoch - 1) * spe + 1
                    step_ok &= bool(all(v == (a.drop_epoch - 1) * spe + 1 for v in first_low.values()))
            lrchk[n] = {"factor": factor, "drop_epoch": drop, "records_ok": (None if n == "orig" else rec_ok), "records_seen": {str(e): v for e, v in rec_seen.items()}, "expected_per_epoch": {str(e): [v["lr_predictor"], v["lr_action_encoder"]] for e, v in per_epoch.items()},
                        "step_trace_ok": step_ok, "step_trace": step_info}
            checks[f"learning_rates_{n}"] = bool((lrchk[n]["records_ok"] in (True, None)) and step_ok is True)
        res["learning_rates"] = lrchk
        # ---- the other values of the records equal those of orig
        same = {}
        for n in ("off", "neutral"):
            if n in names and "orig" in names:
                keys = ("train_z_visual_loss_sampled", "val_z_visual_loss", "val_z_loss")
                same[n] = {str(e): all([x.get(k) for x in recs[n] if x.get("epoch") == e] == [x.get(k) for x in recs["orig"] if x.get("epoch") == e] for k in keys) for e in [0] + eps}
                checks[f"records_{n}_equal_orig"] = bool(all(same[n].values()))
        res["record_values_equal_to_orig"] = same
        # ---- refused options
        res["refused"] = {n: {"rc": rcs.get(n), "message": next((l for l in open(os.path.join(a.work, f"{n}.log")).read().splitlines() if "AssertionError" in l), None)} for n in names if table[n][2] == "refuse"
                          and os.path.exists(os.path.join(a.work, f"{n}.log"))}
        res["checks"] = checks
        res["pass"] = bool(all(checks.values()) and checks.get("deterministic") is not None)
    res["verdict_text"] = "pass" if res.get("pass") else "not pass: " + ", ".join(k for k, v in res.get("checks", {}).items() if not v)
    res["seconds"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out + ".tmp", "w"), indent=1)
    os.replace(a.out + ".tmp", a.out)
    for key in [k for k in res if k.startswith("weights_") or k.startswith("determinism")]:
        for ep, c in res[key].items():
            print(f"{key} {ep}: {c['n_equal']} of {c['n_tensors']} tensors bit-equal, max |diff| {c['max_abs_diff']}")
    print(f"checks {res.get('checks')}")
    print(f"VS3 pass: {res.get('pass')} ({res['seconds']} s), written {a.out}")
    return 0 if res.get("pass") else 1


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except SystemExit:
        raise
    except Exception as ex:
        import traceback
        traceback.print_exc()
        print(f"crash: {ex!r}", file=sys.stderr)
        sys.exit(2)
