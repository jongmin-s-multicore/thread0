"""Command of the two-seed training (ONE process, TWO GPUs) of run_train_lr_pair.sh, made from the command of run_train_lr.sh and compared with it word by word. Standard library only.
pair_command_lr.py is pair_command.py of the 30-epoch test (results/lab/cloth_mid4_longer, sha256 c812d52e..., not changed) with the chain run_train_lr.sh in place of run_train.sh and the folder runs/lab/cloth_mid4_lr: the same method for the
runs with the learning rate lowered (design 20261119_cloth_mid4_lr_schedule, CS2; Coder 2026-11-19). The rest of this text is that of pair_command.py with the names of the chain changed; the pair command keeps the trainer and the two
learning-rate options of the single command (they are in all three commands that are compared).

The command is NOT written down a second time. For each of the two runs (default mid4:1 mid4:2) this script runs `MS_DRY=1 ML_RUNS=<run> bash run_train_lr.sh` (the environment of the caller goes along: ML_EPOCHS, ML_TRAIN_SCRIPT,
MS_OUT ...) and reads the training command and the watcher arguments from its output. Then it
  1. checks that the two single commands are the same apart from --seeds,
  2. makes the pair command: --seeds <s1>,<s2>  --devices cuda:0,cuda:1  --token_devices <given: default cuda:0,cuda:1; "none" leaves the option out> (the tokens of the training split over the two GPUs, 17.3 GB
     each, the validation tokens in RAM: predictor_multi.py with several seeds and no --token_devices does the same; the original two-seed arms were trained so), and nothing else (--extra appends arguments: a smoke run),
  3. compares: the pair command and the single command of the first run, with those three options taken out, must be the same word by word (paths, data arguments, epochs, every other option), and the watcher
     arguments of each run are the ones of run_train_lr.sh.
Seed 1 (first run) trains on cuda:0 and seed 2 on cuda:1: with CUDA_VISIBLE_DEVICES=0,1 and CUDA_DEVICE_ORDER=PCI_BUS_ID that is GPU 0 (RTX 3090 Ti) and GPU 1 (RTX 3090) of this machine.
usage: python pair_command.py [--runs "mid4:1 mid4:2"] [--token_devices cuda:0,cuda:1|none] [--extra "<arguments>"] [--train_dir <train folder>] [--out <params json>] [--compare_out <text>] [--dry]
  --dry  prints the lines of run_train_pair.sh MS_DRY=1 (the commands as the chain starts them, the single commands and the comparison); without --out nothing is written.
Exit code 0 when the command is the same as the single one apart from the three options, 3 otherwise (no params file is written then).
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

ROOT = os.environ["DINO_WORK"]
RESL = f"{ROOT}/results/lab/cloth_mid4_lr"
RUN_TRAIN = f"{RESL}/run_train_lr.sh"
ALLOWED = ("--seeds", "--devices", "--token_devices")
CUDA = ["cuda:0", "cuda:1"]


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def single(run):
    """-> (command tokens after `cd ... &&`, watcher argument tokens, stop file) of run_train_lr.sh for <tag>:<seed>"""
    env = dict(os.environ)
    env.update({"MS_DRY": "1", "ML_RUNS": run})
    out = subprocess.run(["bash", RUN_TRAIN], env=env, capture_output=True, text=True, check=True).stdout.splitlines()
    tag, seed = run.split(":")
    lines = [l for l in out if l.startswith("cd ") and f"--tag {tag} " in l and f"--seeds {seed} " in l]
    assert len(lines) == 1, f"{run}: {len(lines)} command lines in the MS_DRY output of run_train_lr.sh"
    cmd, sep, watch = lines[0].partition("   # watch_train_l.py ")
    assert sep, f"{run}: no watcher part in {lines[0][:200]}"
    cmd = cmd.split(" && ", 1)[1].split()
    wargs, sep, rest = watch.partition(" --pid <pid> --stop_file ")
    assert sep, f"{run}: no --pid/--stop_file in the watcher part"
    assert cmd[0] == "python", cmd[:2]
    return cmd, wargs.split(), rest.strip()


def opt(tokens, name):
    return tokens[tokens.index(name) + 1]


def without(tokens, names):
    out, i = [], 0
    while i < len(tokens):
        if tokens[i] in names:
            i += 2
        else:
            out.append(tokens[i])
            i += 1
    return out


def name_of(run):
    return f"{run.split(':')[0]}_s{run.split(':')[1]}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", default="mid4:1 mid4:2")
    ap.add_argument("--token_devices", default="cuda:0,cuda:1")
    ap.add_argument("--extra", default="")
    ap.add_argument("--train_dir", default=f"{os.environ.get('MS_OUT', ROOT + '/runs/lab/cloth_mid4_lr')}/train")
    ap.add_argument("--out", default=None)
    ap.add_argument("--compare_out", default=None)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    runs = a.runs.split()
    assert len(runs) == 2, "exactly two runs"
    assert runs[0].split(":")[0] == runs[1].split(":")[0], "the two runs must have the same tag"
    seeds = [r.split(":")[1] for r in runs]
    assert seeds[0] != seeds[1], "two different seeds"
    sing = {r: single(r) for r in runs}
    c1, c2 = sing[runs[0]][0], sing[runs[1]][0]
    same_singles = bool(without(c1, ("--seeds",)) == without(c2, ("--seeds",)) and opt(c1, "--seeds") == seeds[0] and opt(c2, "--seeds") == seeds[1])
    pair = list(c1)
    pair[pair.index("--seeds") + 1] = ",".join(seeds)
    pair[pair.index("--devices") + 1] = ",".join(CUDA)
    if a.token_devices == "none":
        i = pair.index("--token_devices")
        del pair[i:i + 2]
    else:
        pair[pair.index("--token_devices") + 1] = a.token_devices
    extra = a.extra.split()
    pair_cmd = pair + extra
    same_apart = bool(without(pair, ALLOWED) == without(c1, ALLOWED) == without(c2, ALLOWED))
    diffs = {o: {"single_" + name_of(r): (opt(sing[r][0], o) if o in sing[r][0] else None) for r in runs} | {"pair": (opt(pair, o) if o in pair else None)} for o in ALLOWED}
    names = [name_of(r) for r in runs]
    td = a.train_dir
    watch = {n: " ".join(sing[r][1]) for n, r in zip(names, runs)}
    stop = {n: sing[r][2] for n, r in zip(names, runs)}
    gpu_file = {n: f"{td}/gpu_{n}.json" for n in names}
    env_words = "CUDA_VISIBLE_DEVICES=0,1 CUDA_DEVICE_ORDER=PCI_BUS_ID"
    lines = [f"pair of runs {runs[0]} and {runs[1]}: one process, {env_words}; {names[0]} on {CUDA[0]}, {names[1]} on {CUDA[1]}",
             f"single command of run_train_lr.sh for {runs[0]}: {' '.join(c1)}", f"single command of run_train_lr.sh for {runs[1]}: {' '.join(c2)}",
             f"the two single commands are the same apart from --seeds: {same_singles}",
             f"pair command: {' '.join(pair_cmd)}",
             "differences to the single command (the only ones allowed): " + "; ".join(f"{o}: {[v for k, v in d.items() if k != 'pair']} -> {d['pair']}" for o, d in diffs.items()) + (f"; extra arguments appended: {a.extra}" if extra else ""),
             f"pair command and single command word by word the same apart from {', '.join(ALLOWED)}: {same_apart}"]
    for n, r in zip(names, runs):
        lines.append(f"watcher {n} (the arguments of run_train_lr.sh, plus --gpu_file): watch_train_p.py {watch[n]} --gpu_file {gpu_file[n]} --pid <pid> --stop_file {stop[n]}")
    if a.dry:
        print(f"cd {ROOT}/thread0 && env {env_words} {' '.join(pair_cmd)}")
        for n in names:
            print(f"   # watch_train_p.py {watch[n]} --gpu_file {gpu_file[n]} --pid <pid> --stop_file {stop[n]}")
    for l in lines:
        print(l)
    if a.compare_out:
        open(a.compare_out, "w").write("\n".join(lines) + "\n")
    ok = bool(same_singles and same_apart)
    if not ok:
        print("COMPARISON FAILED", file=sys.stderr)
        return 3
    if a.out:
        params = {"made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "script": os.path.abspath(__file__), "script_sha256": sha(os.path.abspath(__file__)), "run_train_sh_sha256": sha(RUN_TRAIN),
                  "runs": runs, "names": names, "seeds": seeds, "cuda_devices": dict(zip(names, CUDA)), "cuda_visible_devices": "0,1", "pair_cmd": " ".join(pair_cmd), "pair_cmd_tokens": pair_cmd,
                  "single_cmd": {n: " ".join(sing[r][0]) for n, r in zip(names, runs)}, "watch": watch, "stop_file": stop, "gpu_file": gpu_file, "differences": diffs, "extra_args": a.extra,
                  "same_apart_from_allowed": same_apart, "allowed_differences": list(ALLOWED), "tag": runs[0].split(":")[0]}
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(params, open(a.out + ".tmp", "w"), indent=1)
        os.replace(a.out + ".tmp", a.out)
        print(f"params written to {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
