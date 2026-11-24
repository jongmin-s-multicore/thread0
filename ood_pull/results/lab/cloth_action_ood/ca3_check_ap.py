"""CP2 small check of test A' (design 20261112_cloth_action_ood_prime 11, CP2; the CA3 check of test A on the data of A'): eval_ood.py gives the values of the unchanged repro/eval/cloth_size_eval2.py
on the same episodes. A copy of ca3_check.py with the data folder of A' ($DATASET_DIR/cloth_sim_action_ood_prime) and its own default output names; the comparison is the same. Two runs on the first
--max_eps (2) episodes of one split with one model, then a key by key comparison.

  --mode alias  (code check, needs no new data): the split ind_test of cloth_sim stands in for n1. The old code reads it as size "ind"; the wrapper reads it as size "ind_n1" from a scratch
                folder whose ind_n1_test is a link to ind_test. Both read the same files.
  --mode real   (after generation): the wrapper reads <size>_n1_test of the A' folder (--data_root) as size <size>_n1; the old code reads the same split by the path trick --sizes
                ../<name of the folder>/<size>_n1 (the data path of the model's config + that string + _test).
The comparison (same device for both runs): the same keys (the keys of the old run with their prefix renamed), the episode names equal, pixel counts and other integer-valued arrays equal,
the other float arrays with a relative difference (|a - b| / max |a|) of at most 1e-5 (same GPU type, Engineer's rule; on the CPU the arrays are expected to be bit-equal),
meta: models, checkpoints, H, frameskip, hw, device, gpu_name, torch, script_sha256 equal, and the hash of cloth_size_eval2.py is the one the Engineer recorded (--expect_sha 55be0000, prefix)
and did not change between the runs. The wrapper's side file lists the redirected split and the hash of its metadata.pt.
--negative runs the wrapper once more on a different split under the name <size>_n1 (alias mode: a125_test): the comparison must FAIL.
usage (the environment of thread0/repro/env.sh sourced, e.g. via `bash -c 'cd thread0 && . repro/env.sh >/dev/null && python ...'`):
  python results/lab/cloth_action_ood/ca3_check_ap.py [--mode alias|real] [--device cpu|cuda] [--max_eps 2] [--model s0_e15=train_cloth_sim_h1f5:15] [--size ind] [--data_root <A' folder>] [--scratch <dir>] [--out <json>] [--negative]
Exit code 0 when every check passes (with --negative: and the negative control fails as it should), 1 otherwise.
"""
import argparse
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import time

import numpy as np

ROOT = os.environ["DINO_WORK"]
REPO = f"{ROOT}/thread0"
HERE = f"{ROOT}/results/lab/cloth_action_ood"
OLD_DATA, NEW_DATA = os.environ.get("DATASET_DIR", os.environ["DINO_WORK"] + "/data") + "/cloth_sim", os.environ.get("DATASET_DIR", os.environ["DINO_WORK"] + "/data") + "/cloth_sim_action_ood_prime"
CHECKS = []


def check(name, ok, detail=None):
    CHECKS.append({"name": name, "pass": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"   {detail}" if detail is not None else ""), flush=True)
    return bool(ok)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def run(args, log):
    """a python run in the environment of the repo (cwd = repo, env.sh sourced) -> rc"""
    cmd = f"cd {REPO} && . repro/env.sh > /dev/null && exec python " + " ".join(shlex.quote(a) for a in args)
    t = time.time()
    with open(log, "w") as f:
        rc = subprocess.run(["bash", "-c", cmd], stdout=f, stderr=subprocess.STDOUT).returncode
    print(f"  ran {os.path.basename(args[0])} ({time.time() - t:.0f} s, rc {rc}), log {log}", flush=True)
    return rc


def compare(old_path, new_path, old_prefix, new_prefix):
    """-> dict of the comparison of two npz files with the key prefixes renamed"""
    zo, zn = np.load(old_path), np.load(new_path)
    ko = {k[len(old_prefix):]: k for k in zo.files if k.startswith(old_prefix)}
    kn = {k[len(new_prefix):]: k for k in zn.files if k.startswith(new_prefix)}
    res = {"n_keys_old": len(ko), "n_keys_new": len(kn), "only_old": sorted(set(ko) - set(kn)), "only_new": sorted(set(kn) - set(ko)), "other_keys_old": [k for k in zo.files if not k.startswith(old_prefix) and k != "meta"],
           "other_keys_new": [k for k in zn.files if not k.startswith(new_prefix) and k != "meta"], "int_unequal": [], "float_over_tol": [], "max_rel_diff": 0.0, "n_arrays": 0, "n_equal_bits": 0}
    for k in sorted(set(ko) & set(kn)):
        a, b = zo[ko[k]], zn[kn[k]]
        res["n_arrays"] += 1
        if a.dtype.kind in "US" or b.dtype.kind in "US":
            if not np.array_equal(a, b):
                res["int_unequal"].append(k)
            else:
                res["n_equal_bits"] += 1
            continue
        if a.shape != b.shape:
            res["int_unequal"].append(k + " (shape)")
            continue
        same = np.array_equal(a, b, equal_nan=True)
        res["n_equal_bits"] += int(same)
        if same:
            continue
        finite = np.isfinite(a) & np.isfinite(b)
        if (np.isfinite(a) != np.isfinite(b)).any():
            res["int_unequal"].append(k + " (NaN positions)")
            continue
        integer_valued = bool(np.all(a[finite] == np.round(a[finite])) and np.all(b[finite] == np.round(b[finite])))
        if integer_valued:
            res["int_unequal"].append(k)
            continue
        rel = float(np.abs(a[finite] - b[finite]).max() / max(np.abs(a[finite]).max(), 1e-300))
        res["max_rel_diff"] = max(res["max_rel_diff"], rel)
        if rel > 1e-5:
            res["float_over_tol"].append({"key": k, "rel": rel})
    mo, mn = json.loads(str(zo["meta"])), json.loads(str(zn["meta"]))
    res["meta_equal"] = {k: mo.get(k) == mn.get(k) for k in ("models", "checkpoints", "H", "frameskip", "hw", "device", "gpu_name", "torch", "script_sha256", "no_ahead5")}
    res["meta_script_sha256"] = mn.get("script_sha256")
    res["ok"] = bool(not res["only_old"] and not res["only_new"] and not res["int_unequal"] and not res["float_over_tol"] and all(res["meta_equal"].values()) and res["n_arrays"] > 0)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=("alias", "real"), default="alias")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max_eps", type=int, default=2)
    ap.add_argument("--model", default="s0_e15=train_cloth_sim_h1f5:15")
    ap.add_argument("--size", default="ind")
    ap.add_argument("--scratch", default="")
    ap.add_argument("--out", default=f"{HERE}/ca3_check_ap.json")
    ap.add_argument("--data_root", default=NEW_DATA, help="the folder of the A' splits (real mode); its name is used in the path of the old code")
    ap.add_argument("--expect_sha", default="55be0000", help="prefix of the sha256 of cloth_size_eval2.py recorded by the Engineer")
    ap.add_argument("--negative", action="store_true")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    assert os.environ.get("DINO_TRAIN"), "DINO_TRAIN is not set: source thread0/repro/env.sh first (see the usage line)"
    os.environ.update(OMP_NUM_THREADS=str(a.threads), MKL_NUM_THREADS=str(a.threads), OMP_WAIT_POLICY="PASSIVE", PYTHONDONTWRITEBYTECODE="1")
    scratch = a.scratch or f"{ROOT}/runs/lab/cloth_action_ood_prime/ca3_check_{a.mode}"
    shutil.rmtree(scratch, ignore_errors=True)
    os.makedirs(scratch)
    eval2 = f"{REPO}/repro/eval/cloth_size_eval2.py"
    sha_before = sha256(eval2)
    n1 = f"{a.size}_n1"
    if a.mode == "alias":
        root = f"{scratch}/alias_root"
        os.makedirs(root)
        os.symlink(f"{OLD_DATA}/{a.size}_test", f"{root}/{n1}_test")
        old_sizes, old_prefix, wrap_extra = a.size, f"{a.size}/", ["--data_root", root]
    else:
        name = os.path.basename(os.path.normpath(a.data_root))
        old_sizes, old_prefix, wrap_extra = f"../{name}/{n1}", f"../{name}/{n1}/", ["--data_root", a.data_root]
    common = ["--models", a.model, "--max_eps", str(a.max_eps), "--no_ahead5", "--device", a.device]
    old_npz, new_npz = f"{scratch}/old.npz", f"{scratch}/new.npz"
    rc_old = run([eval2, old_npz, "--sizes", old_sizes] + common, f"{scratch}/old.log")
    rc_new = run([f"{HERE}/eval_ood.py", new_npz, "--sizes", n1] + wrap_extra + common, f"{scratch}/new.log")
    check("both runs end with rc 0 and write their npz", rc_old == 0 and rc_new == 0 and os.path.exists(old_npz) and os.path.exists(new_npz), {"old": rc_old, "new": rc_new})
    res = {}
    if rc_old == 0 and rc_new == 0:
        res = compare(old_npz, new_npz, old_prefix, f"{n1}/")
        check(f"the keys are the same ({res['n_keys_old']} per size; no other key than <size>/... and meta in either file)", not res["only_old"] and not res["only_new"] and not res["other_keys_old"] and not res["other_keys_new"],
              {"only_old": res["only_old"], "only_new": res["only_new"], "other_old": res["other_keys_old"], "other_new": res["other_keys_new"]})
        check("integer-valued arrays (pixel counts, kf) and the episode names are equal; the other arrays within a relative 1e-5", not res["int_unequal"] and not res["float_over_tol"],
              {"arrays": res["n_arrays"], "bit-equal": res["n_equal_bits"], "max_rel_diff": res["max_rel_diff"], "int_unequal": res["int_unequal"], "float_over_tol": res["float_over_tol"]})
        check("meta: models, checkpoints (sha256), H, frameskip, hw, device, gpu_name, torch, script_sha256 equal", all(res["meta_equal"].values()), res["meta_equal"])
        side = json.load(open(new_npz + ".wrapper.json"))
        check("the wrapper's side file names the redirected split and the hash of its metadata.pt", side["redirected_splits"] == [f"{n1}_test"] and len(side["metadata_sha256"]) == 1 and side["cloth_size_eval2"]["sha256"] == sha_before,
              {"redirected": side["redirected_splits"], "data_root": side["data_root"], "metadata_sha256": {k: v[:12] for k, v in side["metadata_sha256"].items()}})
        res["wrapper_side_file"] = {k: side[k] for k in ("wrapper", "cloth_size_eval2", "data_root", "redirected_splits", "metadata_sha256")}
    check(f"cloth_size_eval2.py is the file the Engineer recorded ({a.expect_sha}...) and did not change", sha_before.startswith(a.expect_sha) and sha256(eval2) == sha_before, sha_before[:16])
    neg = None
    if a.negative:
        other = "a125" if a.size != "a125" else "ind"
        root2 = f"{scratch}/alias_root_negative"
        os.makedirs(root2)
        os.symlink(f"{OLD_DATA}/{other}_test", f"{root2}/{n1}_test")
        neg_npz = f"{scratch}/negative.npz"
        rc = run([f"{HERE}/eval_ood.py", neg_npz, "--sizes", n1, "--data_root", root2] + common, f"{scratch}/negative.log")
        neg = compare(old_npz, neg_npz, old_prefix, f"{n1}/") if rc == 0 else {"ok": False, "run_rc": rc}
        check(f"negative control: the wrapper on {other}_test under the name {n1} is NOT equal to the old run", rc == 0 and not neg["ok"], {"int_unequal": neg.get("int_unequal", [])[:5], "max_rel_diff": neg.get("max_rel_diff")})
    out = {"made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "mode": a.mode, "device": a.device, "max_eps": a.max_eps, "model": a.model, "size": a.size, "scratch": scratch, "comparison": res,
           "negative_control": neg, "checks": CHECKS, "n_pass": sum(c["pass"] for c in CHECKS), "n_checks": len(CHECKS), "pass": all(c["pass"] for c in CHECKS),
           "files": {"eval_ood.py": {"path": f"{HERE}/eval_ood.py", "sha256": sha256(f"{HERE}/eval_ood.py")}, "ca3_check_ap.py": {"path": os.path.abspath(__file__), "sha256": sha256(os.path.abspath(__file__))},
                     "cloth_size_eval2.py": {"path": eval2, "sha256": sha_before}}}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out + ".tmp", "w") as f:
        json.dump(out, f, indent=1, default=str)
    os.replace(a.out + ".tmp", a.out)
    print(f"{out['n_pass']} of {out['n_checks']} checks pass, written {a.out}")
    return 0 if out["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
