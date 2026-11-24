"""CS2 small check: the commands of the lr-schedule chains against the commands of the 30-epoch test, word by word (design 20261119_cloth_mid4_lr_schedule, 11 CS2 "Small check"; Engineer's criterion "CS2 명령의 견줌"; Coder 2026-11-19).
Standard library only. Nothing is started: the chains are run with MS_DRY=1 (they print their commands and end).
Pairs compared (each as a list of words, with difflib's opcodes, no normalisation):
  seed 0 and seed 3 (one GPU):  `MS_DRY=1 ML_RUNS=mid4:<s> bash results/lab/cloth_mid4_longer/run_train.sh`  against  `MS_DRY=1 ML_RUNS=mid4:<s> bash results/lab/cloth_mid4_lr/run_train_lr.sh`
  seeds 1 and 2 (one process, two GPUs): `pair_command.py --runs "mid4:1 mid4:2" --dry` of the 30-epoch test against `pair_command_lr.py --runs "mid4:1 mid4:2" --dry`
and the watcher arguments of the runs (watch_train_l.py and watch_train_p.py: the VL1 reference values, the logs) with the one change that the folder runs/lab/cloth_mid4_longer becomes runs/lab/cloth_mid4_lr.
The only differences that may exist (everything else must be the same words in the same order):
  1. the trainer file:  repro/colab/predictor_multi.py  ->  repro/colab/predictor_multi_lr.py
  2. the output folder: runs/lab/cloth_mid4_longer/train/out  ->  runs/lab/cloth_mid4_lr/train/out
  3. the two added options at the end:  --lr_drop_epoch 16 --lr_drop_factor 0.1
The run names, the tag (--tag mid4), the seeds, the epochs list (5, 10, 11, ..., 30), --base_train none, --ref_epoch_steps 4125, the batch and learning rates (they come from the slim file's config, not from the command), --tf32, --amp, --token_devices,
--devices, the data arguments and the validation splits are therefore the same words. Output: a text with both commands and the differences, a json (--out) with the opcodes and pass. Exit code 0 when every pair passes, 1 otherwise.
usage: python check_lr_command.py [--out results/lab/cloth_mid4_lr/values/command_compare.json] [--text <file>]
"""
import argparse
import difflib
import json
import os
import subprocess
import sys
import time

ROOT = os.environ["DINO_WORK"]
OLD, NEW = f"{ROOT}/results/lab/cloth_mid4_longer", f"{ROOT}/results/lab/cloth_mid4_lr"
OLD_TRAINER, NEW_TRAINER = "repro/colab/predictor_multi.py", "repro/colab/predictor_multi_lr.py"
OLD_OUT, NEW_OUT = f"{ROOT}/runs/lab/cloth_mid4_longer/train/out", f"{ROOT}/runs/lab/cloth_mid4_lr/train/out"
ADDED = ["--lr_drop_epoch", "16", "--lr_drop_factor", "0.1"]
ENV = {"DINO_WORK": os.environ["DINO_WORK"], "HOME": os.environ.get("HOME", ""), "PATH": "/usr/local/bin:/usr/bin:/bin", "LANG": "C.UTF-8"}


def run(cmd, extra_env=None):
    env = dict(ENV, **(extra_env or {}))
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, cwd=ROOT)
    if p.returncode != 0:
        raise SystemExit(f"{' '.join(cmd)}: rc {p.returncode}: {p.stderr[-300:]}")
    return p.stdout.splitlines()


def single_dry(script, run_name):
    """-> (command words from `python` on, watcher words) of the MS_DRY output of a single-run chain"""
    tag, seed = run_name.split(":")
    out = run(["bash", script], {"MS_DRY": "1", "ML_RUNS": run_name})
    lines = [l for l in out if l.startswith("cd ") and f"--tag {tag} " in l and f"--seeds {seed} " in l]
    assert len(lines) == 1, f"{script} {run_name}: {len(lines)} command lines"
    cmd, sep, watch = lines[0].partition("   # watch_train_l.py ")
    assert sep, f"{script} {run_name}: no watcher part"
    words = cmd.split(" && ", 1)[1].split()
    wargs = watch.split(" --pid <pid> --stop_file ")[0].split()
    return words, wargs


def pair_dry(script, runs):
    out = run([sys.executable, "-I", "-B", script, "--runs", runs, "--dry"], {"PYTHONDONTWRITEBYTECODE": "1"})
    lines = [l for l in out if l.startswith("cd ")]
    assert len(lines) == 1, f"{script}: {len(lines)} command lines"
    words = lines[0].split(" && ", 1)[1].split()
    watchers = [l.split("# watch_train_p.py ", 1)[1].split(" --pid <pid> --stop_file ")[0].split() for l in out if "# watch_train_p.py " in l]
    return words, watchers


def classify(old, new):
    """difflib opcodes of two word lists -> (list of differences, list of unexpected ones)"""
    sm = difflib.SequenceMatcher(a=old, b=new, autojunk=False)
    diffs, bad = [], []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        a, b = old[i1:i2], new[j1:j2]
        kind = None
        if tag == "replace" and a == [OLD_TRAINER] and b == [NEW_TRAINER]:
            kind = "trainer file"
        elif tag == "replace" and a == [OLD_OUT] and b == [NEW_OUT]:
            kind = "output folder"
        elif tag == "insert" and b == ADDED and j2 == len(new):
            kind = "added options at the end"
        d = {"opcode": tag, "old_words": a, "new_words": b, "old_position": i1, "new_position": j1, "kind": kind}
        diffs.append(d)
        if kind is None:
            bad.append(d)
    return diffs, bad


def swap_folder(words):
    return [w.replace("runs/lab/cloth_mid4_lr", "runs/lab/cloth_mid4_longer") for w in words]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=f"{NEW}/values/command_compare.json")
    ap.add_argument("--text", default=None)
    a = ap.parse_args()
    res, text, ok = {"made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "script": os.path.abspath(__file__), "old_chain": f"{OLD}/run_train.sh", "new_chain": f"{NEW}/run_train_lr.sh",
                     "allowed_differences": ["trainer file", "output folder", "added options at the end"], "added_options": ADDED, "pairs": {}}, [], True
    jobs = []
    for s in (0, 3):
        jobs.append((f"mid4_s{s} (single, run_train.sh against run_train_lr.sh)", "single", s, lambda s=s: (single_dry(f"{OLD}/run_train.sh", f"mid4:{s}"), single_dry(f"{NEW}/run_train_lr.sh", f"mid4:{s}"))))
    jobs.append(("mid4_s1 and mid4_s2 (pair, pair_command.py against pair_command_lr.py)", "pair", "1,2", lambda: (pair_dry(f"{OLD}/pair_command.py", "mid4:1 mid4:2"), pair_dry(f"{NEW}/pair_command_lr.py", "mid4:1 mid4:2"))))
    for title, kind, s, get in jobs:
        (oc, ow), (nc, nw) = get()
        diffs, bad = classify(oc, nc)
        kinds = [d["kind"] for d in diffs]
        shape_ok = bool(sorted(k for k in kinds if k) == sorted(["trainer file", "output folder", "added options at the end"]) and not bad)
        if kind == "single":
            wdiff = swap_folder(nw) == ow
        else:
            wdiff = all(swap_folder(n) == o for n, o in zip(nw, ow)) and len(nw) == len(ow) == 2
        pas = bool(shape_ok and wdiff)
        ok &= pas
        res["pairs"][title] = {"old_command_words": oc, "new_command_words": nc, "n_words_old": len(oc), "n_words_new": len(nc), "differences": diffs, "unexpected_differences": bad,
                               "exactly_the_three_allowed_differences": shape_ok, "watcher_arguments_equal_apart_from_the_folder": bool(wdiff), "pass": pas}
        text += [f"== {title}", f"old ({len(oc)} words): {' '.join(oc)}", f"new ({len(nc)} words): {' '.join(nc)}"]
        for d in diffs:
            text.append(f"difference [{d['kind'] or 'UNEXPECTED'}]: {d['opcode']} old words {d['old_words']} -> new words {d['new_words']} (new word position {d['new_position']})")
        text += [f"exactly the three allowed differences and nothing else: {shape_ok}", f"watcher arguments equal apart from the folder cloth_mid4_longer -> cloth_mid4_lr: {wdiff}", f"pass: {pas}", ""]
    res["pass"] = bool(ok)
    text.append(f"all pairs pass: {ok}")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out + ".tmp", "w"), indent=1)
    os.replace(a.out + ".tmp", a.out)
    txt = "\n".join(text) + "\n"
    if a.text:
        open(a.text, "w").write(txt)
    print(txt)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
