"""VL2: the milestones of the 30-epoch training (epochs 5, 10, 11, ..., 30) do not change the training (design 20261118_cloth_mid4_longer, 9.1 VL2; request CL1 small check).
CPU only, no GPU. A new file: vb4_milestone_check.py of test B is not changed (this script is that method with the new epoch lists).

The design changes --epochs of predictor_multi.py from 5,10,15 to 5,10,11,...,30. predictor_multi.py evaluates (validation loss of the nine sizes) and saves a weights file at every
milestone and every 5th epoch. The check is that the weights at epoch 15 are bit-equal with the new list and with the old list. The script trains predictor_multi.py on the CPU three
times at the same time with --max_episodes 8 and the arguments of the chain (run_train.sh) apart from the device and the speed switches (seed 0, mid4 data: --base_train none and the
four extra splits; --data all9 uses the all9 data rules of the chain instead):
  new_list        --epochs 5,10,11,12,...,30   (to epoch 30: the evaluations and saves of the epochs after 15 happen too)
  old_list        --epochs 5,10,15
  old_list_again  --epochs 5,10,15, a second run of exactly the same settings (the determinism control: if two runs of one setting differ, the comparison above says nothing)
It then compares the weights files bit by bit (predictor, action_encoder, proprio_encoder, every tensor by name) at ep5, ep10 and ep15:
  milestone comparison   new_list against old_list
  determinism control    old_list against old_list_again
predictor_multi.py is not changed. It runs on the CPU through the same harness as vb4_milestone_check.py (the child mode): torch.cuda.device(...) does nothing, torch.cuda.set_device /
manual_seed / synchronize / empty_cache do nothing, models/vit.py keeps its attention mask where it is. --amp and --tf32 are not given (GPU switches): float32 on the CPU, --threads
threads per run. Dropout then draws from the CPU generator that torch.manual_seed(seed) seeds, instead of the CUDA generator of the GPU run; an extra evaluation (eval mode, no dropout)
draws from neither. What the check cannot say: whether two GPU runs are bit-equal (bf16 kernels and atomics of the backward pass can differ run to run for any milestone list). It says that
the extra milestones change nothing in the training state of the code path: the same seed, the extra evaluations and the extra saves leave the weights at epoch 15 as they are.
The check is meaningful when the run with the new list has a validation loss at every milestone epoch (11-14 and 16-30 are the extra evaluations) and the run with the old list has none
there, the weights files of the extra epochs exist only with the new list, and the weights at ep15 differ from those at ep10 (the training moved). The comparison is conclusive when the
determinism control is bit-equal. pass = the milestone comparison is bit-equal at ep5, ep10, ep15 and meaningful, and the determinism control is bit-equal.
The json has: weights_equal (milestone comparison), repeat_equal (determinism control), checks, pass, and the device, precision, torch version, threads and sha256 of the files used.

usage (cwd = thread0, training env of repro/env.sh):
  env -i HOME=$HOME PATH=<envs/dino_wm/bin>:/usr/bin:/bin CUDA_VISIBLE_DEVICES= TORCH_HOME=<torch_home> OMP_NUM_THREADS=6 python results/lab/cloth_mid4_longer/vl2_milestone_check.py
      [--work <dir>] [--out results/lab/cloth_mid4_longer/values/vl2.json] [--max_episodes 8] [--ref_epoch_steps 6] [--seed 0] [--data mid4|all9] [--predictor_multi <file>] [--threads 6]
      [--runs new_list,old_list,old_list_again] [--new_list 5,10,11,...,30]
  --ref_epoch_steps N  optimizer steps per epoch (0: one pass over the training slices; 37 with --max_episodes 8). Smaller numbers make the check shorter (default 6).
  --predictor_multi    another file in place of repro/colab/predictor_multi.py (the negative control uses a copy in which an evaluation changes the dropout stream).
  --compare_only       do not train: compare the files already in --work (the comparison can be repeated without the three trainings)
  --new_list           the epoch list of the new run (default 5,10,11,...,30); a shorter list (5,10,11,12,13,14,15) is enough for the weights at epoch 15 and is faster.
Exit code 0 when pass, 1 when not, 2 for a crash.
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
SLIM = f"{ROOT}/runs/cloth_size/slim/cloth_sim_slim.pt"
DATA_ROOT = os.environ.get("DATASET_DIR", os.environ["DINO_WORK"] + "/data")
NEW_LIST = ",".join(str(e) for e in [5] + list(range(10, 31)))
OLD_LIST = "5,10,15"
EPOCHS_COMPARED = (5, 10, 15)
# the data arguments of the chain (run_train.sh): mid4 as in test B, all9 as in CL1b
def rule(m, n):
    return f"mod{m}=" + ".".join(str(i) for i in range(n))


DATA_ARGS = {
    "mid4": ["--tag", "mid4", "--extra_split", "a060_train,a080_train,a125_train,a160_train", "--extra_train", "all:" + rule(40, 19), "--base_train", "none"],
    "all9": ["--tag", "all9", "--extra_split", "a026_train,a040_train,a060_train,a080_train,a125_train,a160_train,a200_train,a248_train", "--extra_train", "all:" + rule(100, 21),
             "--base_train", rule(100, 21)],
}


def child(argv):
    """predictor_multi.py main() on the CPU: the arguments after `--child` are its own"""
    import runpy
    import torch
    torch.cuda.device = lambda d: contextlib.nullcontext()
    for name in ("set_device", "manual_seed", "synchronize", "empty_cache"):
        setattr(torch.cuda, name, lambda *a, **k: None)
    os.chdir(REPO)
    sys.path[:0] = [REPO, f"{REPO}/repro/colab"]
    import models.vit as vit  # models/vit.py builds its attention mask on 'cuda': keep it where it is

    class _Stay(torch.Tensor):
        def to(self, *x, **k):
            return self.as_subclass(torch.Tensor)
    _gen = vit.generate_mask_matrix
    vit.generate_mask_matrix = lambda npatch, nwindow: _gen(npatch, nwindow).as_subclass(_Stay)
    script = argv[0]
    sys.argv = [script] + argv[1:]
    runpy.run_path(script, run_name="__main__")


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
    """the three saved modules of two weights files, tensor by tensor, bit by bit"""
    A, B = load(pa), load(pb)
    out = {"n_tensors": 0, "n_equal": 0, "n_different": 0, "max_abs_diff": 0.0, "different": []}
    for mod in ("predictor", "action_encoder", "proprio_encoder"):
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


def has_val(recs, epoch):
    r = [x for x in recs if x.get("epoch") == epoch]
    return bool(r and "val_z_visual_loss" in r[0])


def main(argv):
    if argv and argv[0] == "--child":
        return child(argv[1:])
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--work", default=f"{ROOT}/runs/lab/cloth_mid4_longer/vl2")
    ap.add_argument("--out", default=f"{ROOT}/results/lab/cloth_mid4_longer/values/vl2.json")
    ap.add_argument("--max_episodes", type=int, default=8)
    ap.add_argument("--ref_epoch_steps", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", choices=list(DATA_ARGS), default="mid4")
    ap.add_argument("--predictor_multi", default=f"{REPO}/repro/colab/predictor_multi.py")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--new_list", default=NEW_LIST)
    ap.add_argument("--runs", default="new_list,old_list,old_list_again")
    ap.add_argument("--compare_only", action="store_true", help="train nothing: compare the files that are already in --work (re-run of the comparison)")
    a = ap.parse_args(argv)
    runs = {"new_list": a.new_list, "old_list": OLD_LIST, "old_list_again": OLD_LIST}
    names = [n for n in a.runs.split(",") if n]
    assert names and all(n in runs for n in names), f"--runs: names from {list(runs)}"
    tag = DATA_ARGS[a.data][1]
    new_epochs = sorted(int(e) for e in a.new_list.split(","))
    extra_epochs = [e for e in new_epochs if e not in (5, 10, 15) and e <= new_epochs[-1]]
    t0 = time.time()
    procs = {}
    for name in ([] if a.compare_only else names):
        out = os.path.join(a.work, name)
        os.makedirs(out, exist_ok=True)
        for f in os.listdir(out):
            os.remove(os.path.join(out, f))
        cmd = [sys.executable, os.path.abspath(__file__), "--child", a.predictor_multi, SLIM, DATA_ROOT, out,
               "--seeds", str(a.seed), "--devices", "cpu", "--token_devices", "cpu", "--workers", "2", "--epochs", runs[name], "--val_every", "5", "--held_out_max", "0",
               "--max_episodes", str(a.max_episodes)] + DATA_ARGS[a.data]
        if a.ref_epoch_steps:
            cmd += ["--ref_epoch_steps", str(a.ref_epoch_steps)]
        env = dict(os.environ, OMP_NUM_THREADS=str(a.threads), MKL_NUM_THREADS=str(a.threads), OMP_WAIT_POLICY="PASSIVE", CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
        procs[name] = (subprocess.Popen(cmd, stdout=open(os.path.join(a.work, f"{name}.log"), "w"), stderr=subprocess.STDOUT, env=env, cwd=REPO), cmd)
        print(f"started {name}: epochs {runs[name]}, pid {procs[name][0].pid}", flush=True)
    rcs = {n: p.wait() for n, (p, _) in procs.items()} if not a.compare_only else {n: 0 for n in names}
    print(f"children ended: {rcs} after {time.time() - t0:.0f} s", flush=True)
    import torch
    res = {"made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "device": "cpu", "precision": "float32 (no --amp, no --tf32)", "torch": torch.__version__, "python": platform.python_version(),
           "threads_per_run": a.threads, "cpu_count": os.cpu_count(), "runs": names, "epoch_lists": {n: runs[n] for n in names}, "data": a.data, "max_episodes": a.max_episodes, "ref_epoch_steps": a.ref_epoch_steps,
           "seed": a.seed, "children_rc": rcs,
           "files": {"script": {"path": os.path.abspath(__file__), "sha256": sha256(os.path.abspath(__file__))}, "predictor_multi": {"path": os.path.abspath(a.predictor_multi), "sha256": sha256(a.predictor_multi)},
                     "predictor_long": {"path": f"{REPO}/repro/colab/predictor_long.py", "sha256": sha256(f"{REPO}/repro/colab/predictor_long.py")}, "slim": {"path": SLIM, "sha256": sha256(SLIM)}},
           "work": a.work, "commands": {n: " ".join(c[2:]) for n, (_, c) in procs.items()}}
    if any(rcs.values()):
        res["error"] = "a child failed: see the logs in the work folder"
        res["pass"] = False
    else:
        logs = [x for x in os.listdir(os.path.join(a.work, names[0])) if x.endswith(f"_{tag}_s{a.seed}.jsonl")]
        assert len(logs) == 1, f"one log of seed {a.seed} expected in {a.work}/{names[0]}: {logs}"
        model = logs[0][:-len(".jsonl")]  # <model name of the slim file>_<tag>_s<seed>
        f = lambda run, ep: os.path.join(a.work, run, f"{model}_ep{ep}.pt")
        recs = {n: records(os.path.join(a.work, n, model + ".jsonl")) for n in names}
        checks = {}
        if "new_list" in names and "old_list" in names:
            res["weights_equal"] = {f"ep{ep}": compare_weights(f("new_list", ep), f("old_list", ep)) for ep in EPOCHS_COMPARED}
            checks["extra_evaluations_ran_new_list"] = bool(all(has_val(recs["new_list"], e) for e in new_epochs))
            checks["no_evaluation_at_the_extra_epochs_old_list"] = bool(not any(has_val(recs["old_list"], e) for e in extra_epochs))
            checks["extra_epoch_files_only_new_list"] = bool(all(os.path.exists(f("new_list", e)) and not os.path.exists(f("old_list", e)) for e in extra_epochs))
            checks["training_moved"] = compare_weights(f("new_list", 10), f("new_list", 15))["n_different"] > 0
            checks["meaningful"] = all(checks.values())
            checks["milestone_neutral"] = all(c["n_different"] == 0 and c["n_tensors"] > 0 for c in res["weights_equal"].values())
            same = lambda k, a_, b_: [x.get(k) for x in recs[a_] if x.get("epoch") == 15] == [x.get(k) for x in recs[b_] if x.get("epoch") == 15]
            res["epoch15_losses"] = {"train_equal": same("train_z_visual_loss_sampled", "new_list", "old_list"), "val_equal": same("val_z_visual_loss", "new_list", "old_list"),
                                     "val_z_visual_loss": {n: [x.get("val_z_visual_loss") for x in recs[n] if x.get("epoch") == 15] for n in ("new_list", "old_list")}}
            res["epoch0_val_z_visual_loss"] = {n: [x.get("val_z_visual_loss") for x in recs[n] if x.get("epoch") == 0] for n in names}
        if "old_list" in names and "old_list_again" in names:
            res["repeat_equal"] = {f"ep{ep}": compare_weights(f("old_list", ep), f("old_list_again", ep)) for ep in EPOCHS_COMPARED}
            checks["deterministic"] = all(c["n_different"] == 0 and c["n_tensors"] > 0 for c in res["repeat_equal"].values())
        res["checks"] = checks
        res["pass"] = bool(checks.get("milestone_neutral") and checks.get("meaningful") and checks.get("deterministic"))
        res["verdict_text"] = ("pass" if res["pass"] else "not pass: " + ", ".join(k for k in ("milestone_neutral", "meaningful", "deterministic") if not checks.get(k)) if checks else "not pass")
    res["seconds"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out + ".tmp", "w"), indent=1)
    os.replace(a.out + ".tmp", a.out)
    for key in ("weights_equal", "repeat_equal"):
        for ep, c in res.get(key, {}).items():
            print(f"{key} {ep}: {c['n_equal']} of {c['n_tensors']} tensors bit-equal, max |diff| {c['max_abs_diff']}")
    print(f"checks {res.get('checks')}")
    print(f"VL2 pass: {res['pass']} ({res['seconds']} s), written {a.out}")
    return 0 if res["pass"] else 1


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
