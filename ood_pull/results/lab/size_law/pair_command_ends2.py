"""Command of the two-seed ends2 training (ONE process, TWO GPUs) of run_train_ends2.sh, made from the command of the 30-epoch test and compared with it word by word. Standard library only.
Design results/lab/design/20261119_size_conservation_law/design.md 14.5 and 14.8 (CC6); Engineer's E-L0 "명령의 견줌" (results/lab/shared/engineer/20261119_size_conservation_law.md). A new file: pair_command.py,
run_train.sh, run_train_pair.sh and predictor_multi.py of the 30-epoch test (results/lab/cloth_mid4_longer) are not changed.

The command is NOT written down a second time. The reference is the pair command of the 30-epoch test for mid4 seeds 1 and 2 (the file runs/lab/cloth_mid4_longer/train/pair/params_mid4_s1_mid4_s2.json, sha256
cb401348..., key "pair_cmd", 37 words). This script
  1. checks the sha256 of that file, and makes the pair command of the 30-epoch test again (`pair_command.py --runs "mid4:1 mid4:2" --dry` in a clean environment): the two must be the same words;
  2. makes the ends2 command from the reference with exactly four words replaced:
       the output folder   runs/lab/cloth_mid4_longer/train/out   ->  <train dir>/out   (default runs/lab/size_law/train/out)
       --tag               mid4  ->  ends2
       --extra_split       a060_train,a080_train,a125_train,a160_train  ->  a026_train,a248_train      (the two end sizes 0.26 and 2.48)
       --extra_train       all:mod40=0.1.....18  ->  all:mod40=0.1.....37                              (38 of 40 residues: 1,900 of the 2,000 episodes of each of the two sizes, 3,800 in all)
     everything else is the reference's word: the trainer repro/colab/predictor_multi.py, --seeds 1,2 --devices cuda:0,cuda:1 --token_devices cuda:0,cuda:1 --tf32 --amp --workers 8 --epochs 5,10,...,30
     --ref_epoch_steps 4125 --val_every 5 --bench 200 --held_out_max 0 --val_splits <the nine tests> --val_max 20 --base_train none. (--base_train none: the validation set and the action statistics are the base
     split's, as for mid4 and all9.) Options for a smoke run only: --trainer (another trainer file), --extra (arguments appended), --vl1_tol, --vl1_action, --poll_s, --after_min (watcher settings).
  3. compares word by word and says which words differ. Exit code 0 when the differences are the four above (and, with the smoke options, those only), 3 otherwise (nothing is written then).
The watcher arguments (watch_train_p.py, one per seed) are made here from the design: --vl1 is the epoch-0 validation loss of the original run of the seed (seed 1 2.964103942524303, seed 2 2.9582587465806442,
design 14.6 VE1), --vl1_tol 1e-4, --vl1_action stop, --vl1_ref_jsonl the log of that original run (the mid4 run of the seed in runs/lab/cloth_multisize/train/mid4_s12: the validation set and the initial
weights are the same). They are compared with the watcher arguments stored in the 30-epoch params: only --log, --run, --notify_dir and --summary_file differ (the run name and the folder).
Seed 1 trains on cuda:0 and seed 2 on cuda:1: with CUDA_VISIBLE_DEVICES=0,1 and CUDA_DEVICE_ORDER=PCI_BUS_ID that is GPU 0 (RTX 3090 Ti) and GPU 1 (RTX 3090) of this machine, as in the 30-epoch test.
usage: python pair_command_ends2.py [--runs "ends2:1 ends2:2"] [--train_dir <train folder>] [--out <params json>] [--compare_out <text>] [--dry] [--trainer <file>] [--extra "<arguments>"]
  --dry  prints the command as the chain starts it and the watcher lines, in the format of `pair_command.py --dry` (the line `cd <root>/thread0 && env ... python ...` and `   # watch_train_p.py ...`).
         Without --out nothing is written.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

ROOT = os.environ["DINO_WORK"]
RES_OLD = f"{ROOT}/results/lab/cloth_mid4_longer"
OLD_PARAMS = f"{ROOT}/runs/lab/cloth_mid4_longer/train/pair/params_mid4_s1_mid4_s2.json"
OLD_PARAMS_SHA_PREFIX = "cb401348"  # the Engineer's before-list
OLD_PAIR_COMMAND = f"{RES_OLD}/pair_command.py"
OLD_OUT = f"{ROOT}/runs/lab/cloth_mid4_longer/train/out"
OLD_TRAIN = f"{ROOT}/runs/lab/cloth_mid4_longer/train"
NEW_TRAIN_DEFAULT = f"{ROOT}/runs/lab/size_law/train"
TRAINER = "repro/colab/predictor_multi.py"
BASE = "train_cloth_sim_h1f5"
RULE = "all:mod40=" + ".".join(str(i) for i in range(38))  # 38 residues 0..37 of 40
# (option, 30-epoch word, ends2 word)
DATA = [("--tag", "mid4", "ends2"),
        ("--extra_split", "a060_train,a080_train,a125_train,a160_train", "a026_train,a248_train"),
        ("--extra_train", "all:mod40=" + ".".join(str(i) for i in range(19)), RULE)]
VL1 = {1: 2.964103942524303, 2: 2.9582587465806442}  # design 14.6 VE1: epoch-0 validation loss of the original run of the seed
VL1_REF_LOG = {s: f"{ROOT}/runs/lab/cloth_multisize/train/mid4_s12/out/{BASE}_mid4_s{s}.jsonl" for s in (1, 2)}
CUDA = ["cuda:0", "cuda:1"]
ENV_WORDS = "CUDA_VISIBLE_DEVICES=0,1 CUDA_DEVICE_ORDER=PCI_BUS_ID"


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def old_pair_command_now():
    """the 30-epoch pair command (words from `python` on) as pair_command.py makes it now, in a clean environment"""
    env = {"DINO_WORK": os.environ["DINO_WORK"], "HOME": os.environ.get("HOME", ""), "PATH": "/usr/local/bin:/usr/bin:/bin", "LANG": "C.UTF-8"}
    out = subprocess.run([sys.executable, "-I", "-B", OLD_PAIR_COMMAND, "--runs", "mid4:1 mid4:2", "--dry"], env=env, capture_output=True, text=True, check=True, cwd=ROOT).stdout.splitlines()
    lines = [l for l in out if l.startswith("cd ")]
    assert len(lines) == 1, f"{len(lines)} command lines in the --dry output of pair_command.py"
    words = lines[0].split(" && ", 1)[1].split()
    assert words[:3] == ["env", "CUDA_VISIBLE_DEVICES=0,1", "CUDA_DEVICE_ORDER=PCI_BUS_ID"] and words[3] == "python", words[:5]
    return words[3:]


def opt_index(words, name):
    return words.index(name)


def differences(old, new):
    """[(position, old word, new word)] of two word lists of the same length"""
    assert len(old) == len(new), (len(old), len(new))
    return [(i, o, n) for i, (o, n) in enumerate(zip(old, new)) if o != n]


def watch_args(seed, train_dir, tol, action, poll, after):
    out = f"{train_dir}/out"
    return (f"--log {out}/{BASE}_ends2_s{seed}.jsonl --run ends2_s{seed} --vl1 {VL1[seed]!r} --vl1_tol {tol} --vl1_action {action} --vl1_ref_jsonl {VL1_REF_LOG[seed]} "
            f"--poll_s {poll} --after_min {after} --notify_dir {train_dir} --summary_file {train_dir}/vl_checks_ends2_s{seed}.json")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", default="ends2:1 ends2:2")
    ap.add_argument("--train_dir", default=f"{os.environ.get('MS_OUT', ROOT + '/runs/lab/size_law')}/train")
    ap.add_argument("--out", default=None)
    ap.add_argument("--compare_out", default=None)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--trainer", default=TRAINER, help="a smoke run only: another trainer file (relative to thread0 or absolute)")
    ap.add_argument("--extra", default="", help="a smoke run only: arguments appended to the command")
    ap.add_argument("--vl1_tol", default="1e-4")
    ap.add_argument("--vl1_action", default="stop", choices=("stop", "note"))
    ap.add_argument("--poll_s", default="30")
    ap.add_argument("--after_min", default="10")
    ap.add_argument("--token_devices", default="cuda:0,cuda:1", help="a smoke run only")
    a = ap.parse_args()
    runs = a.runs.split()
    assert runs == ["ends2:1", "ends2:2"], f"the runs are ends2:1 and ends2:2 (VL1 has a reference for seeds 1 and 2 only): {runs}"
    seeds = [1, 2]
    names = ["ends2_s1", "ends2_s2"]
    td = a.train_dir
    # 1. the reference
    assert os.path.exists(OLD_PARAMS), f"missing {OLD_PARAMS}"
    old_sha = sha(OLD_PARAMS)
    assert old_sha.startswith(OLD_PARAMS_SHA_PREFIX), f"{OLD_PARAMS} sha256 {old_sha[:12]}... is not the file of the Engineer's before-list ({OLD_PARAMS_SHA_PREFIX}...)"
    P = json.load(open(OLD_PARAMS))
    old = P["pair_cmd"].split()
    assert old == P["pair_cmd_tokens"] and len(old) == 37, len(old)
    again = old_pair_command_now()
    ref_same = old == again
    assert ref_same, "the 30-epoch pair command made now differs from the stored one: " + str(differences(old, again) if len(old) == len(again) else (len(old), len(again)))
    # 2. the ends2 command: four words
    new = list(old)
    i_out = new.index(OLD_OUT)
    new[i_out] = f"{td}/out"
    for opt, was, now in DATA:
        j = opt_index(new, opt)
        assert new[j + 1] == was, f"{opt}: the 30-epoch word is {new[j + 1]!r}, expected {was!r}"
        new[j + 1] = now
    smoke = {}
    if a.trainer != TRAINER:
        k = new.index(TRAINER)
        new[k] = a.trainer
        smoke["trainer"] = a.trainer
    if a.token_devices != "cuda:0,cuda:1":
        k = new.index("--token_devices")
        new[k + 1] = a.token_devices
        smoke["token_devices"] = a.token_devices
    extra = a.extra.split()
    cmd = new + extra
    if extra:
        smoke["extra_args"] = a.extra
    # 3. the comparison
    diffs = differences(old, new)
    allowed_positions = {i_out} | {opt_index(old, opt) + 1 for opt, _, _ in DATA}
    allowed_names = {"output folder", "--tag", "--extra_split", "--extra_train"}
    kinds = {i_out: "output folder", **{opt_index(old, opt) + 1: opt for opt, _, _ in DATA}}
    test_positions = set()
    if "trainer" in smoke:
        test_positions.add(old.index(TRAINER))
    if "token_devices" in smoke:
        test_positions.add(old.index("--token_devices") + 1)
    unexpected = [d for d in diffs if d[0] not in allowed_positions and d[0] not in test_positions]
    only_four = bool(not unexpected and {kinds[d[0]] for d in diffs if d[0] in allowed_positions} == allowed_names)
    watch = {n: watch_args(s, td, a.vl1_tol, a.vl1_action, a.poll_s, a.after_min) for n, s in zip(names, seeds)}
    stop = {n: f"{td}/STOPPED_BY_WATCHER_{n}" for n in names}
    gpu_file = {n: f"{td}/gpu_{n}.json" for n in names}
    # the watcher arguments against the stored ones of the 30-epoch test (names and folders only; the watcher settings of a smoke run may differ and are listed as smoke options)
    old_watch = {on: P["watch"][on] for on in ("mid4_s1", "mid4_s2")}
    name_opts = {"--log", "--notify_dir", "--run", "--summary_file"}
    smoke_watch = {"--vl1_tol": a.vl1_tol != "1e-4", "--vl1_action": a.vl1_action != "stop", "--poll_s": a.poll_s != "30", "--after_min": a.after_min != "10"}
    for o, flag in smoke_watch.items():
        if flag:
            smoke["watcher " + o] = getattr(a, o[2:])
    watch_ok = True
    watch_diff = {}
    for n, on in zip(names, ("mid4_s1", "mid4_s2")):
        ow, nw = old_watch[on].split(), watch[n].split()
        if len(ow) != len(nw):
            watch_ok = False
            watch_diff[n] = f"{len(ow)} words against {len(nw)}"
            continue
        back = lambda w: w.replace(td, OLD_TRAIN).replace("ends2_s", "mid4_s").replace("ends2", "mid4")
        d = [(i, ow[i], nw[i]) for i in range(len(ow)) if ow[i] != nw[i]]
        watch_diff[n] = [{"old": ow[i], "new": nw[i], "option": ow[i - 1]} for i, _, _ in d]
        for i, o, w in d:
            opt = ow[i - 1]
            if opt in name_opts:
                watch_ok &= back(w) == o
            elif not smoke_watch.get(opt, False):
                watch_ok = False
        if sorted({ow[i - 1] for i, _, _ in d} & name_opts) != sorted(name_opts):
            watch_ok = False
    lines = [f"pair of runs {runs[0]} and {runs[1]}: one process, {ENV_WORDS}; {names[0]} on {CUDA[0]}, {names[1]} on {CUDA[1]}",
             f"30-epoch pair command (params_mid4_s1_mid4_s2.json sha256 {old_sha[:12]}..., made again now by pair_command.py: same words {ref_same}): {' '.join(old)}",
             f"ends2 pair command: {' '.join(cmd)}",
             "differences to the 30-epoch pair command (word position, 30-epoch word -> ends2 word): " + "; ".join(f"{p}: {o} -> {n}" for p, o, n in diffs) + (f"; arguments appended: {a.extra}" if extra else ""),
             f"the differences are the output folder, --tag, --extra_split and --extra_train and no others: {only_four}" + (f" (smoke options: {smoke})" if smoke else ""),
             f"word count 30-epoch {len(old)}, ends2 {len(new)} (+ {len(extra)} appended)"]
    for n in names:
        lines.append(f"watcher {n} (watch_train_p.py): {watch[n]} --gpu_file {gpu_file[n]} --pid <pid> --stop_file {stop[n]}")
    lines.append(f"the watcher arguments equal those of the 30-epoch test apart from the run name and the folder (--log, --run, --notify_dir, --summary_file): {watch_ok}")
    if a.dry:
        print(f"cd {ROOT}/thread0 && env {ENV_WORDS} {' '.join(cmd)}")
        for n in names:
            print(f"   # watch_train_p.py {watch[n]} --gpu_file {gpu_file[n]} --pid <pid> --stop_file {stop[n]}")
    for l in lines:
        print(l)
    if a.compare_out:
        open(a.compare_out, "w").write("\n".join(lines) + "\n")
    ok = bool(only_four and watch_ok and len(new) == len(old))
    if not ok:
        print("COMPARISON FAILED", file=sys.stderr)
        return 3
    if a.out:
        me = os.path.abspath(__file__)
        params = {"made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "script": me, "script_sha256": sha(me), "reference_params": OLD_PARAMS, "reference_params_sha256": old_sha,
                  "reference_pair_cmd": " ".join(old), "reference_made_again_equal": ref_same, "run_train_pair_sh_sha256": sha(f"{RES_OLD}/run_train_pair.sh"), "runs": runs, "names": names, "seeds": [str(s) for s in seeds],
                  "cuda_devices": dict(zip(names, CUDA)), "cuda_visible_devices": "0,1", "pair_cmd": " ".join(cmd), "pair_cmd_tokens": cmd, "watch": watch, "stop_file": stop, "gpu_file": gpu_file,
                  "differences": [{"position": p, "kind": kinds.get(p, "smoke option"), "reference_word": o, "ends2_word": n} for p, o, n in diffs], "extra_args": a.extra, "smoke_options": smoke,
                  "only_the_four_differences": only_four, "watch_equal_apart_from_names": watch_ok, "tag": "ends2", "vl1_references": {n: VL1[s] for n, s in zip(names, seeds)},
                  "vl1_ref_logs": {n: VL1_REF_LOG[s] for n, s in zip(names, seeds)}}
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(params, open(a.out + ".tmp", "w"), indent=1)
        os.replace(a.out + ".tmp", a.out)
        print(f"params written to {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
