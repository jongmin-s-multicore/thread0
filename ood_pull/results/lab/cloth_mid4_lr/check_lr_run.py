"""VS1 and VS2 of one training run with the learning rate lowered after the first half (design 20261119_cloth_mid4_lr_schedule, 9.1; request CS2 "VS1 und VS2 am Ende der Chain"; Coder 2026-11-19).
Called by run_train_lr.sh and run_train_lr_pair.sh after every training; can be run alone. Numbers and pass flags, no verdict. torch (CPU) for the tensors of VS1, otherwise the standard library.

VS1 first half unchanged: the training states of the epochs --vs1_epochs (5, 10, 14, 15) of the run equal those of the same run of the 30-epoch test (--ref_dir, the constant learning rate) in every tensor of the predictor,
the action encoder and the proprio encoder: the same set of names and a largest absolute difference of 0 (double precision). Per epoch and in all: the tensors compared, equal, different, bit-identical (equal raw bytes),
the names in one state only, the largest absolute difference. The sha256 of the files is written and no rule uses it (the save format of torch contains the file name). When VS1 fails the training goes on, Lab is told,
the epochs 10-15 are evaluated too and the values carry "first half differs" (design 9.1): the chain writes NOTIFY_LAB_VS1_<run> and the evaluation chain reads this file's "vs1.pass".
VS2 learning rate: the log <model>.jsonl has one record for every epoch 1..--last_epoch (once each) with lr_predictor and lr_action_encoder: the config values (--base_file, lr_base.json) for the epochs before
--drop_epoch and the config value times --factor from --drop_epoch on (relative difference at most 1e-12, one param group each), and the last epoch's steps_total is last_epoch x steps_per_epoch (123,750).
Failing is a stop of that seed's training and a message to Lab (the live check watch_lr_l.py does the stopping; this check says it again at the end).
Output json (--out): vs1 (per epoch: both paths, both sha256, the comparison; pass), vs2 (per epoch: the values read and the values expected; steps_total; pass), pass {vs1, vs2}.
Exit code 0 when both pass, 10 when only VS1 fails, 11 when VS2 fails (VS1 may or may not), 2 for a crash.
usage: python check_lr_run.py --run mid4_s0 --model train_cloth_sim_h1f5_mid4_s0 --out_dir <train/out> --ref_dir <30-epoch train/out> --base_file <lr_base.json> [--vs1_epochs 5,10,14,15]
       [--drop_epoch 16] [--factor 0.1] [--last_epoch 30] [--steps_per_epoch 4125] [--out <json>] [--no_sha]
"""
import argparse
import hashlib
import json
import os
import sys
import time

REL = 1e-12


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def weight_comparison(pa, pb):
    """the tensors of the three trained modules of two training states compared one by one (the method of analyze_longer_g.weight_comparison): the number compared, equal (largest absolute difference 0 in double precision),
    different, bit-identical (equal raw bytes), the names in one state only, the largest absolute difference, per module, and the (up to) three most different tensors"""
    import torch
    A, B = torch.load(pa, map_location="cpu"), torch.load(pb, map_location="cpu")
    m, n, n_eq, n_bit, only = 0.0, 0, 0, 0, 0
    mods, rows = {}, []
    for mod in ("predictor", "action_encoder", "proprio_encoder"):
        mods[mod] = {"n_tensors": 0, "n_equal": 0, "max_abs_difference": 0.0}
        only += len(set(A[mod]) ^ set(B[mod]))
        for k in A[mod]:
            if k not in B[mod]:
                continue
            a, b = A[mod][k], B[mod][k]
            d = float((a.double() - b.double()).abs().max()) if a.numel() and b.numel() and a.shape == b.shape else float("inf")
            try:
                same_bytes = bool(a.dtype == b.dtype and a.shape == b.shape and a.detach().contiguous().numpy().tobytes() == b.detach().contiguous().numpy().tobytes())
            except Exception:
                same_bytes = bool(torch.equal(a, b))
            n, n_eq, n_bit = n + 1, n_eq + int(d == 0.0), n_bit + int(same_bytes)
            m = max(m, d)
            mods[mod]["n_tensors"] += 1
            mods[mod]["n_equal"] += int(d == 0.0)
            mods[mod]["max_abs_difference"] = max(mods[mod]["max_abs_difference"], d)
            rows.append((d, f"{mod}.{k}"))
    rows.sort(key=lambda r: -r[0])
    return {"n_tensors_compared": n, "n_tensors_equal": n_eq, "n_tensors_different": n - n_eq, "n_tensors_bit_identical": n_bit, "n_names_in_one_state_only": only, "all_tensors_equal": bool(n > 0 and n_eq == n and only == 0),
            "max_abs_difference": m, "by_module": mods, "most_different": [{"tensor": k, "max_abs_difference": d} for d, k in rows[:3] if d > 0]}


def read_jsonl(path):
    out = []
    if os.path.exists(path):
        for line in open(path):
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    return out


def rel_diff(got, exp):
    """largest relative difference of two lists of one learning rate each (inf when the shapes differ)"""
    if not (isinstance(got, list) and len(got) == len(exp) and all(isinstance(g, (int, float)) for g in got)):
        return float("inf")
    return max((abs(g - e) / abs(e) for g, e in zip(got, exp)), default=0.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--ref_dir", required=True)
    ap.add_argument("--base_file", required=True)
    ap.add_argument("--vs1_epochs", default="5,10,14,15")
    ap.add_argument("--drop_epoch", type=int, default=16)
    ap.add_argument("--factor", type=float, default=0.1)
    ap.add_argument("--last_epoch", type=int, default=30)
    ap.add_argument("--steps_per_epoch", type=int, default=4125)
    ap.add_argument("--out", default=None)
    ap.add_argument("--no_sha", action="store_true")
    a = ap.parse_args()
    base = json.load(open(a.base_file))
    res = {"made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "run": a.run, "model": a.model, "script": os.path.abspath(__file__), "script_sha256": sha256(os.path.abspath(__file__)),
           "inputs": {"out_dir": a.out_dir, "ref_dir": a.ref_dir, "base_file": a.base_file, "base": {"predictor_lr": base["predictor_lr"], "action_encoder_lr": base["action_encoder_lr"]}, "drop_epoch": a.drop_epoch, "factor": a.factor,
                      "last_epoch": a.last_epoch, "steps_per_epoch": a.steps_per_epoch}}
    # ---- VS1
    per, ok1 = {}, True
    import torch
    res["torch"] = torch.__version__
    for e in sorted(int(x) for x in a.vs1_epochs.split(",")):
        pn, pr = os.path.join(a.out_dir, f"{a.model}_ep{e}.pt"), os.path.join(a.ref_dir, f"{a.model}_ep{e}.pt")
        cell = {"new": pn, "reference": pr, "new_exists": os.path.exists(pn), "reference_exists": os.path.exists(pr)}
        if cell["new_exists"] and cell["reference_exists"]:
            cell["new_sha256"] = None if a.no_sha else sha256(pn)
            cell["reference_sha256"] = None if a.no_sha else sha256(pr)
            cell["tensors"] = weight_comparison(pn, pr)
            cell["pass"] = bool(cell["tensors"]["all_tensors_equal"])
        else:
            cell["pass"] = False
        ok1 &= cell["pass"]
        per[str(e)] = cell
        t = cell.get("tensors") or {}
        print(f"VS1 {a.run} epoch {e}: {t.get('n_tensors_equal')} of {t.get('n_tensors_compared')} tensors equal, {t.get('n_tensors_bit_identical')} bit-identical, largest |difference| {t.get('max_abs_difference')}, pass {cell['pass']}", flush=True)
    res["vs1"] = {"rule": "every tensor of predictor, action_encoder and proprio_encoder equal (largest absolute difference 0, the same names) at the epochs " + a.vs1_epochs + " against the same run of the 30-epoch test",
                  "per_epoch": per, "n_tensors_compared": {k: (v.get("tensors") or {}).get("n_tensors_compared") for k, v in per.items()}, "n_tensors_equal": {k: (v.get("tensors") or {}).get("n_tensors_equal") for k, v in per.items()},
                  "max_abs_difference": {k: (v.get("tensors") or {}).get("max_abs_difference") for k, v in per.items()}, "pass": bool(ok1)}
    # ---- VS2
    recs = read_jsonl(os.path.join(a.out_dir, f"{a.model}.jsonl"))
    by = {}
    for r in recs:
        by.setdefault(r.get("epoch"), []).append(r)
    cells, ok2 = {}, True
    for e in range(1, a.last_epoch + 1):
        f = a.factor if e >= a.drop_epoch else None
        ep = [base["predictor_lr"] * f] if f is not None else [base["predictor_lr"]]
        ea = [base["action_encoder_lr"] * f] if f is not None else [base["action_encoder_lr"]]
        r = by.get(e, [])
        got_p, got_a = (r[0].get("lr_predictor"), r[0].get("lr_action_encoder")) if len(r) == 1 else (None, None)
        dp, da = rel_diff(got_p, ep), rel_diff(got_a, ea)
        c = {"records": len(r), "lr_predictor": got_p, "lr_action_encoder": got_a, "expected_predictor": ep, "expected_action_encoder": ea, "max_relative_difference": max(dp, da),
             "ok": bool(len(r) == 1 and dp <= REL and da <= REL)}
        ok2 &= c["ok"]
        cells[str(e)] = c
    last = by.get(a.last_epoch, [{}])[0]
    steps_ok = bool(last.get("steps_total") == a.last_epoch * a.steps_per_epoch)
    ok2 &= steps_ok
    res["vs2"] = {"rule": f"one record per epoch 1-{a.last_epoch} with lr_predictor and lr_action_encoder: the config value before epoch {a.drop_epoch}, the config value times {a.factor} from epoch {a.drop_epoch} on (relative difference <= 1e-12)",
                  "per_epoch": cells, "steps_total_last_epoch": last.get("steps_total"), "steps_total_expected": a.last_epoch * a.steps_per_epoch, "steps_total_ok": steps_ok, "n_epochs_ok": sum(1 for c in cells.values() if c["ok"]),
                  "n_epochs": a.last_epoch, "pass": bool(ok2)}
    for e in (1, a.drop_epoch - 1, a.drop_epoch, a.last_epoch):
        c = cells.get(str(e))
        if c:
            print(f"VS2 {a.run} epoch {e}: lr_predictor {c['lr_predictor']} lr_action_encoder {c['lr_action_encoder']} ok {c['ok']}", flush=True)
    print(f"VS2 {a.run}: {res['vs2']['n_epochs_ok']} of {a.last_epoch} epochs ok, steps_total of epoch {a.last_epoch} {last.get('steps_total')}, pass {ok2}", flush=True)
    res["pass"] = {"vs1": bool(ok1), "vs2": bool(ok2)}
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(res, open(a.out + ".tmp", "w"), indent=1)
        os.replace(a.out + ".tmp", a.out)
    if not ok2:
        return 11
    return 0 if ok1 else 10


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as ex:
        import traceback
        traceback.print_exc()
        print(f"crash: {ex!r}", file=sys.stderr)
        sys.exit(2)
