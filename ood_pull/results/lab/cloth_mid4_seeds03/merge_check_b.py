"""Check of the merged evaluation checkpoints of test B (Engineer's criteria "Checkpoints and evaluation (CB2, B2)": the PC5 check of the multisize test for mid4 seeds 0 and 3).
CPU. Numbers and pass flags, no verdict. The merge itself is `repro/colab/ckpt_tools.py merge` (unchanged, run by run_eval_b.sh): the trained modules of the training state
runs/lab/cloth_mid4_seeds03/train/out/<model>_mid4_s<seed>_ep<ep>.pt go into the base model's checkpoint (model_latest.pth of train_cloth_sim_h1f5: encoder and decoder stay), saved as
train_runs/outputs/<model>_mid4_s<seed>/checkpoints/model_<ep>.pth.
For every (seed 0, 3) x (ep 10, 14, 15): the tensors of the trained modules (predictor, action_encoder, proprio_encoder) equal the training state bit by bit (the file and the state have the
same name sets), the tensors of the frozen modules (encoder, decoder when present) equal those of the base model bit by bit, the epoch stored in the file equals the epoch of the state and ep,
at least one predictor tensor differs from the file of the same seed at another epoch, and the name set of every module equals that of the Stage 2 file mid4_s1 model_15 (a model of the same kind).
usage (cwd = thread0, env sourced): python <path>/merge_check_b.py [--ckpt_base $DINO_TRAIN] [--train_out <train/out>] [--out <json>]
Exit code 0 when every file passes, 1 otherwise, 2 when a file is missing.
"""
import argparse
import hashlib
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.getcwd())  # the checkpoints hold pickled modules of the repo (models.*): cwd = thread0
ROOT = os.environ["DINO_WORK"]
BASE = "train_cloth_sim_h1f5"
TRAINED = ("predictor", "action_encoder", "proprio_encoder")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def module_states(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return int(ck["epoch"]), {k: v.state_dict() for k, v in ck.items() if isinstance(v, torch.nn.Module)}


def same_bits(a, b):
    f = lambda t: t.detach().cpu().reshape(-1).contiguous().view(torch.uint8)
    return a.dtype == b.dtype and a.shape == b.shape and bool(torch.equal(f(a), f(b)))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ckpt_base", default=os.environ.get("DINO_TRAIN"))
    ap.add_argument("--train_out", default=f"{ROOT}/runs/lab/cloth_mid4_seeds03/train/out")
    ap.add_argument("--out", default=None)
    ap.add_argument("--seeds", default="0,3")
    ap.add_argument("--epochs", default="10,14,15")
    a = ap.parse_args()
    outputs = os.path.join(a.ckpt_base, "outputs")
    base_path = os.path.join(outputs, BASE, "checkpoints", "model_latest.pth")
    ref_path = os.path.join(outputs, f"{BASE}_mid4_s1", "checkpoints", "model_15.pth")
    for p in (base_path, ref_path):
        if not os.path.exists(p):
            print(f"missing {p}", file=sys.stderr)
            return 2
    _, base = module_states(base_path)
    _, ref = module_states(ref_path)
    res, ok = {"made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "base": {"path": base_path, "sha256": sha256(base_path)}, "name_set_reference": {"path": ref_path, "sha256": sha256(ref_path)}, "files": {}}, True
    by_seed = {}
    for seed in a.seeds.split(","):
        for ep in [int(e) for e in a.epochs.split(",")]:
            name = f"{BASE}_mid4_s{seed}"
            f = os.path.join(outputs, name, "checkpoints", f"model_{ep}.pth")
            st = os.path.join(a.train_out, f"{name}_ep{ep}.pt")
            if not (os.path.exists(f) and os.path.exists(st)):
                print(f"missing {f} or {st}", file=sys.stderr)
                return 2
            e_file, m = module_states(f)
            state = torch.load(st, map_location="cpu")
            by_seed.setdefault(seed, {})[ep] = m
            trained = [(mod, k) for mod in TRAINED for k in m[mod]]
            frozen = [(mod, k) for mod in m if mod not in TRAINED for k in m[mod]]
            eq_train = sum(1 for mod, k in trained if k in state[mod] and same_bits(m[mod][k], state[mod][k]))
            names_state = all(set(m[mod]) == set(state[mod]) for mod in TRAINED)
            eq_frozen = sum(1 for mod, k in frozen if mod in base and k in base[mod] and same_bits(m[mod][k], base[mod][k]))
            names_ref = all(set(m[mod]) == set(ref[mod]) for mod in m) and set(m) == set(ref)
            r = {"file": f, "sha256": sha256(f), "training_state": st, "training_state_sha256": sha256(st), "epoch_in_file": e_file, "epoch_in_state": int(state["epoch"]), "modules": sorted(m),
                 "tensors_in_file": sum(len(v) for v in m.values()), "trained_tensors": len(trained), "trained_equal_to_state": eq_train, "same_names_as_state": bool(names_state), "frozen_tensors": len(frozen),
                 "frozen_equal_to_base": eq_frozen, "same_names_as_reference_file": bool(names_ref)}
            res["files"][f"s{seed}_ep{ep}"] = r
    for seed, d in by_seed.items():
        for ep, m in d.items():
            others = [m2 for e2, m2 in d.items() if e2 != ep]
            r = res["files"][f"s{seed}_ep{ep}"]
            r["predictor_tensors_different_from_other_epochs"] = {str(e2): sum(1 for k in m["predictor"] if not same_bits(m["predictor"][k], m2["predictor"][k])) for e2, m2 in d.items() if e2 != ep}
            r["pass"] = bool(r["trained_equal_to_state"] == r["trained_tensors"] and r["same_names_as_state"] and r["frozen_equal_to_base"] == r["frozen_tensors"] and r["epoch_in_file"] == ep
                             and r["epoch_in_state"] == ep and r["same_names_as_reference_file"] and all(v >= 1 for v in r["predictor_tensors_different_from_other_epochs"].values()))
            ok &= r["pass"]
            print(f"s{seed} ep{ep}: trained equal {r['trained_equal_to_state']}/{r['trained_tensors']}, frozen equal {r['frozen_equal_to_base']}/{r['frozen_tensors']}, pass {r['pass']}", flush=True)
    res["pass"] = bool(ok)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(res, open(a.out + ".tmp", "w"), indent=1)
        os.replace(a.out + ".tmp", a.out)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
