"""The evaluation plan of the size conservation law test: which parts (one per model run and condition), with which labels, sizes, data and script (design results/lab/design/20261119_size_conservation_law/design.md 5, 6, 10
and 14.7; Engineer's criteria "S2: evaluation", "E-L2"; requests CC3, CC4, CC7; Coder 2026-11-19). Standard library only. Both run_eval_law.sh and check_complete_law.py take the plan from this file, so that what the chain
evaluates and what the completeness check expects are the same.

Arms (label <arm>_s<seed>_e<epoch>; the model of a label is $DINO_TRAIN/outputs/<model>/checkpoints/model_<epoch>.pth, merged checkpoints that exist before this test, except ends2 whose checkpoints the chain merges):
  all9   seeds 1, 2   epochs 26-30   model train_cloth_sim_h1f5_all9_s<seed>     10 run-checkpoints   conditions ln1, ln3, ln1s4, bn1, bn1s4, bn3
  mid4L  seeds 0-3    epochs 26-30   model train_cloth_sim_h1f5_mid4L_s<seed>    20                   ln1
  ind    seeds 0-2    epochs 10, 15  model train_cloth_sim_h1f5 (seed 0), train_cloth_sim_h1f5_ind_s1, _ind_s2   6   ln1       (one size only: the negative control)
  ends2  seeds 1, 2   ln1: epochs 26-30; nine: epochs 15, 26-30   model train_cloth_sim_h1f5_ends2_s<seed>   10 (ln1), 12 (nine)   ln1, nine
Conditions (one part per model run and condition; a part holds every epoch of the run, one label each):
  ln1    ladder n1:          the rungs, splits <size>_test_n1 of the ladder root, rollout from the first real frame         cloth_size_eval3.py --start_step 0
  ln3    ladder n3:          the rungs, splits <size>_test_n3 (the same first states, 3 times the action noise)              eval3 --start_step 0
  ln1s4  ladder n1, start 4: the rungs, splits <size>_test_n1, the rollout starts from the real frame at model step 4 and predicts the steps 5-12   eval3 --start_step 4
  bn1    in-range baseline n1:   the sizes a026, ind, a248 (0.26, 1.00, 2.48), splits <size>_test_n1 of the ladder root (new episodes), start 0    eval3
  bn1s4  in-range baseline n1, start 4: the same splits, --start_step 4                                                  eval3
  bn3    in-range baseline n3:   the same sizes, splits <size>_test_n3                                                   eval3
  nine   the nine sizes of cloth_sim (a026 ... a248), splits <size>_test of the cloth_sim root, as the 30-epoch test (ends2 only)    cloth_size_eval2.py (sha256 55be0000...)
The rungs (the sizes of the ladder) and the rungs that have a ladder n3 split are an input, taken in this order (resolve(); the first one that exists is used, there is no mixing):
  1. LAW_RUNGS (a comma list of size codes such as a020,a015,a010,a300,a350,a500) with LAW_N3_RUNGS (the subset of them that have a ladder n3 split; "none" for no rung; not set: every rung has n3);
  2. values/s1.json (LAW_S1_FILE; written by s1_check.py after S1): "rungs_after_s1" {"small": {"rungs", "dropped_by_s1", "n3_usable_after_s1": {rung: bool}}, "large": {...}}: the FINAL list (S1 can drop a rung and can remove the
     n3 of a rung); the rungs are the small ones then the large ones in the file's order, n3 is the rungs whose n3_usable_after_s1 is true;
  3. values/rungs.json (LAW_RUNGS_FILE; written by select_rungs.py after Stage 0): "small" and "large" each with "rungs" and "n3_usable" {rung: bool}; used only when values/s1.json does not exist.
A file in another format, a rung code that is not aNNN, a rung twice, an empty list, or LAW_N3_RUNGS that is not a subset of LAW_RUNGS (or is set without LAW_RUNGS) is an error (exit code 2).
The ladder n3 condition (ln3) exists only for the rungs that have n3 (its sizes are those rungs, in the order of the rung list; no rung with n3: no ln3 part); a rung without n3 has the n1 conditions only. The in-range baselines
(a026, ind, a248) have n1 and n3. run_eval_law.sh resolves the lists once and exports LAW_RUNGS, LAW_N3_RUNGS and LAW_RUNGS_SOURCE, so that every later call (and check_complete_law.py) sees the same lists.
Smoke and rerun overrides (environment, the same for the chain and the check): LAW_SEEDS_<ARM> (space or comma list), LAW_EPOCHS_<ARM> (all conditions of the arm; ends2: LAW_EPOCHS_ENDS2_LADDER and LAW_EPOCHS_ENDS2_NINE),
LAW_CONDS_<ARM>. ARM is ALL9, MID4L, IND or ENDS2.
usage: python law_plan.py parts --arm all9 [--rungs a020,a015,...] [--n3 a020,...]    one line per part: name|arm|seed|cond|models|sizes|root|split_fmt|start_step|script|n_labels|epochs
       python law_plan.py resolve                                       one line RUNGS|N3_RUNGS|SOURCE (N3_RUNGS is none when no rung has n3); exit code 2 when there are no rungs or the input is wrong
       python law_plan.py rungs | n3 | source                           the rung list, the rungs with n3, the source, each alone
       python law_plan.py json [--rungs ...] [--n3 ...] [--arms all9,mid4L,ind,ends2]   the whole plan as json
       python law_plan.py seeds --arm ends2                              the seeds of an arm (after the overrides); python law_plan.py epochs --arm ends2   the epochs of all its conditions together
"""
import json
import os
import re
import sys

ROOT = os.environ["DINO_WORK"]
BASE = "train_cloth_sim_h1f5"
NINE = ["a026", "a040", "a060", "a080", "ind", "a125", "a160", "a200", "a248"]
BASELINE = ["a026", "ind", "a248"]
OLD_ROOT = os.environ.get("DATASET_DIR", os.environ["DINO_WORK"] + "/data") + "/cloth_sim"
E2630 = [26, 27, 28, 29, 30]
COND = {
    "ln1": {"sizes": "rungs", "root": "ladder", "split_fmt": "{size}_test_n1", "start": 0, "script": "eval3"},
    "ln3": {"sizes": "rungs", "root": "ladder", "split_fmt": "{size}_test_n3", "start": 0, "script": "eval3"},
    "ln1s4": {"sizes": "rungs", "root": "ladder", "split_fmt": "{size}_test_n1", "start": 4, "script": "eval3"},
    "bn1": {"sizes": "baseline", "root": "ladder", "split_fmt": "{size}_test_n1", "start": 0, "script": "eval3"},
    "bn1s4": {"sizes": "baseline", "root": "ladder", "split_fmt": "{size}_test_n1", "start": 4, "script": "eval3"},
    "bn3": {"sizes": "baseline", "root": "ladder", "split_fmt": "{size}_test_n3", "start": 0, "script": "eval3"},
    "nine": {"sizes": "nine", "root": "old", "split_fmt": "{size}_test", "start": 0, "script": "eval2"},
}
ARMS = {
    "all9": {"seeds": [1, 2], "conds": {c: E2630 for c in ("ln1", "ln3", "ln1s4", "bn1", "bn1s4", "bn3")}},
    "mid4L": {"seeds": [0, 1, 2, 3], "conds": {"ln1": E2630}},
    "ind": {"seeds": [0, 1, 2], "conds": {"ln1": [10, 15]}},
    "ends2": {"seeds": [1, 2], "conds": {"ln1": E2630, "nine": [15] + E2630}},
}


def model_of(arm, seed):
    if arm == "ind":
        return BASE if int(seed) == 0 else f"{BASE}_ind_s{seed}"
    return f"{BASE}_{arm}_s{seed}"


def label_of(arm, seed, epoch):
    return f"{arm}_s{seed}_e{epoch}"


def ladder_root():
    return os.environ.get("LAW_LADDER_ROOT", os.environ.get("DATASET_DIR", os.environ["DINO_WORK"] + "/data") + "/cloth_sim_ladder")


def _ints(text):
    return [int(x) for x in re.split(r"[ ,]+", text.strip()) if x]


RUNG = re.compile(r"a\d{3}")
SIDES = ("small", "large")


def rung_code(x):
    """a rung code (a010 for 0.10, a500 for 5.0)"""
    x = str(x).strip()
    if not RUNG.fullmatch(x):
        raise ValueError(f"a rung that is not a size code like a010: {x!r}")
    return x


def _codes(text):
    return [rung_code(x) for x in re.split(r"[ ,]+", text.strip()) if x]


def _from_s1(path):
    d = json.load(open(path))
    a = d.get("rungs_after_s1") if isinstance(d, dict) else None
    if not (isinstance(a, dict) and all(isinstance(a.get(sd), dict) and isinstance(a[sd].get("rungs"), list) and isinstance(a[sd].get("n3_usable_after_s1"), dict) for sd in SIDES)):
        raise ValueError(f"{path}: no rungs_after_s1 with small and large, each with rungs and n3_usable_after_s1 (the format of s1_check.py)")
    rungs = [rung_code(r) for sd in SIDES for r in a[sd]["rungs"]]
    n3 = [rung_code(r) for sd in SIDES for r in a[sd]["rungs"] if a[sd]["n3_usable_after_s1"].get(r) is True]
    dropped = [rung_code(r) for sd in SIDES for r in a[sd].get("dropped_by_s1", [])]
    return rungs, n3, f"s1.json ({path}): final rungs after S1" + (f", dropped by S1: {','.join(dropped)}" if dropped else "")


def _from_rungs_file(path):
    d = json.load(open(path))
    if not (isinstance(d, dict) and all(isinstance(d.get(sd), dict) and isinstance(d[sd].get("rungs"), list) and isinstance(d[sd].get("n3_usable"), dict) for sd in SIDES)):
        raise ValueError(f"{path}: no small and large with rungs and n3_usable (the format of select_rungs.py)")
    rungs = [rung_code(r) for sd in SIDES for r in d[sd]["rungs"]]
    n3 = [rung_code(r) for sd in SIDES for r in d[sd]["rungs"] if d[sd]["n3_usable"].get(r) is True]
    return rungs, n3, f"rungs.json ({path}): the Stage 0 choice, no s1.json"


def resolve(cli_rungs=None, cli_n3=None):
    """-> {"rungs": [...], "n3": [...], "source": text}. See the docstring for the order. Raises FileNotFoundError (no input at all) or ValueError (a wrong input)"""
    txt = cli_rungs if cli_rungs else os.environ.get("LAW_RUNGS", "")
    n3_txt = cli_n3 if cli_n3 is not None else os.environ.get("LAW_N3_RUNGS", "")
    if txt.strip():
        rungs = _codes(txt)
        t = n3_txt.strip()
        n3 = list(rungs) if t == "" else [] if t.lower() in ("none", "-") else _codes(t)
        if not set(n3) <= set(rungs):
            raise ValueError(f"LAW_N3_RUNGS {n3} is not a subset of the rungs {rungs}")
        src = os.environ.get("LAW_RUNGS_SOURCE") or ("LAW_RUNGS" + (" and LAW_N3_RUNGS" if t else " (every rung has n3)"))
    else:
        if n3_txt.strip():
            raise ValueError("LAW_N3_RUNGS is set without LAW_RUNGS (the files have their own n3 flags)")
        s1 = os.environ.get("LAW_S1_FILE", f"{ROOT}/results/lab/size_law/values/s1.json")
        rf = os.environ.get("LAW_RUNGS_FILE", f"{ROOT}/results/lab/size_law/values/rungs.json")
        if os.path.exists(s1):
            rungs, n3, src = _from_s1(s1)
        elif os.path.exists(rf):
            rungs, n3, src = _from_rungs_file(rf)
        else:
            raise FileNotFoundError(f"no rungs: LAW_RUNGS is not set, and neither {s1} nor {rf} exists")
    if not rungs:
        raise ValueError(f"no rung is left ({src})")
    if len(set(rungs)) != len(rungs):
        raise ValueError(f"a rung twice in the list {rungs}")
    return {"rungs": rungs, "n3": n3, "source": src}


def rungs(cli=None):
    return resolve(cli)["rungs"]


def sizes_of(cond, rung_list):
    s = COND[cond]["sizes"]
    return list(rung_list) if s == "rungs" else list(BASELINE) if s == "baseline" else list(NINE)


def seeds_of(arm):
    t = os.environ.get(f"LAW_SEEDS_{arm.upper()}")
    return _ints(t) if t else list(ARMS[arm]["seeds"])


def epochs_of(arm, cond):
    key = f"LAW_EPOCHS_{arm.upper()}" if arm != "ends2" else ("LAW_EPOCHS_ENDS2_NINE" if cond == "nine" else "LAW_EPOCHS_ENDS2_LADDER")
    t = os.environ.get(key) or (os.environ.get(f"LAW_EPOCHS_{arm.upper()}") if arm == "ends2" else None)
    return _ints(t) if t else list(ARMS[arm]["conds"][cond])


def conds_of(arm):
    t = os.environ.get(f"LAW_CONDS_{arm.upper()}")
    conds = [c for c in re.split(r"[ ,]+", t.strip()) if c] if t else list(ARMS[arm]["conds"])
    for c in conds:
        assert c in ARMS[arm]["conds"], f"{c} is not a condition of {arm}"
    return conds


def parts(arm, rung_list=None, n3_list=None):
    """the parts of an arm: list of dicts. rung_list is needed for the ladder conditions; n3_list is the subset of the rungs that have a ladder n3 split (None: all of them).
    The ladder n3 condition (ln3) has the rungs with n3 as its sizes and is not a part at all when no rung has n3"""
    out = []
    for seed in seeds_of(arm):
        for cond in conds_of(arm):
            c = COND[cond]
            eps = epochs_of(arm, cond)
            sizes = sizes_of(cond, rung_list) if c["sizes"] != "rungs" or rung_list else None
            if sizes is None:
                raise ValueError("the rung list is needed for the ladder conditions")
            if cond == "ln3":
                sizes = [r for r in sizes if n3_list is None or r in n3_list]
                if not sizes:
                    continue
            root = ladder_root() if c["root"] == "ladder" else OLD_ROOT
            out.append({"name": f"{arm}_s{seed}_{cond}", "arm": arm, "seed": int(seed), "cond": cond, "model": model_of(arm, seed), "epochs": eps,
                        "labels": [label_of(arm, seed, e) for e in eps], "models": ",".join(f"{label_of(arm, seed, e)}={model_of(arm, seed)}:{e}" for e in eps),
                        "sizes": sizes, "root": root, "split_fmt": c["split_fmt"], "start_step": c["start"], "script": c["script"]})
    return out


def main(argv):
    cmd = argv[1] if len(argv) > 1 else "json"
    opts = {argv[i]: argv[i + 1] for i in range(2, len(argv) - 1, 2) if argv[i].startswith("--")}
    arms = [a for a in re.split(r"[ ,]+", opts.get("--arms", opts.get("--arm", "all9,mid4L,ind,ends2"))) if a]
    if cmd == "seeds":
        print(" ".join(str(x) for x in seeds_of(arms[0])))
        return 0
    if cmd == "epochs":  # the epochs of all conditions of the arm together (the checkpoints that have to exist or to be merged)
        print(" ".join(str(e) for e in sorted({e for c in conds_of(arms[0]) for e in epochs_of(arms[0], c)})))
        return 0
    try:
        R = resolve(opts.get("--rungs"), opts.get("--n3"))
    except (FileNotFoundError, ValueError) as e:
        print(f"law_plan.py: {e}", file=sys.stderr)
        return 2
    rl, n3 = R["rungs"], R["n3"]
    if cmd == "resolve":
        print("|".join([",".join(rl), ",".join(n3) or "none", R["source"]]))
        return 0
    if cmd == "rungs":
        print(",".join(rl))
        return 0
    if cmd == "n3":
        print(",".join(n3) or "none")
        return 0
    if cmd == "source":
        print(R["source"])
        return 0
    if cmd == "parts":
        for a in arms:
            for p in parts(a, rl, n3):
                print("|".join([p["name"], p["arm"], str(p["seed"]), p["cond"], p["models"], ",".join(p["sizes"]), p["root"], p["split_fmt"], str(p["start_step"]), p["script"], str(len(p["labels"])), ",".join(map(str, p["epochs"]))]))
        return 0
    if cmd == "json":
        print(json.dumps({"rungs": rl, "n3_rungs": n3, "source": R["source"], "arms": {a: parts(a, rl, n3) for a in arms}}, indent=1))
        return 0
    print(__doc__, file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
