"""CC6 small check: the command of the ends2 chain against the pair command of the 30-epoch test, word by word (design results/lab/design/20261119_size_conservation_law/design.md 14.8 CC6 "Small check"; Engineer's
E-L0 "명령의 견줌"; Coder 2026-11-19). Standard library only. Nothing is started: both chains print their commands (MS_DRY=1 / --dry) and end.
Compared (each as a list of words, with difflib's opcodes, no normalisation):
  30-epoch test:  `python results/lab/cloth_mid4_longer/pair_command.py --runs "mid4:1 mid4:2" --dry`  (the command that run_train_pair.sh starts; params_mid4_s1_mid4_s2.json holds the same 37 words, sha256 cb401348...)
  ends2:          `MS_DRY=1 bash results/lab/size_law/run_train_ends2.sh`
and the watcher arguments of the two seeds (watch_train_p.py).
The only differences that may exist (everything else must be the same words in the same order):
  1. the output folder    runs/lab/cloth_mid4_longer/train/out  ->  runs/lab/size_law/train/out
  2. --tag                mid4  ->  ends2
  3. --extra_split        a060_train,a080_train,a125_train,a160_train  ->  a026_train,a248_train
  4. --extra_train        all:mod40=0.1.....18  ->  all:mod40=0.1.....37
In the watcher arguments only --log, --run, --notify_dir, --summary_file (and --gpu_file, --stop_file, which are paths in the train folder) differ: the folder and the run name (mid4_s<seed> -> ends2_s<seed>); the
VL1 reference values (seed 1 2.964103942524303, seed 2 2.9582587465806442), the tolerance 1e-4, the action stop, the reference logs, the poll and after times are the same words.
Output: a text with both commands, the table of the 37 words (position, 30-epoch word, ends2 word, same) and the differences, and a json (--out) with the opcodes and pass. Exit code 0 when everything passes.
usage: python check_ends2_command.py [--out runs/lab/size_law/ends2_check/command_compare.json] [--text <file>]
"""
import argparse
import difflib
import hashlib
import json
import os
import subprocess
import sys
import time

ROOT = os.environ["DINO_WORK"]
OLD_PAIR_COMMAND = f"{ROOT}/results/lab/cloth_mid4_longer/pair_command.py"
NEW_CHAIN = f"{ROOT}/results/lab/size_law/run_train_ends2.sh"
OLD_PARAMS = f"{ROOT}/runs/lab/cloth_mid4_longer/train/pair/params_mid4_s1_mid4_s2.json"
OLD_OUT, NEW_OUT = f"{ROOT}/runs/lab/cloth_mid4_longer/train/out", f"{ROOT}/runs/lab/size_law/train/out"
OLD_TRAIN, NEW_TRAIN = f"{ROOT}/runs/lab/cloth_mid4_longer/train", f"{ROOT}/runs/lab/size_law/train"
EXTRA_OLD = "all:mod40=" + ".".join(str(i) for i in range(19))
EXTRA_NEW = "all:mod40=" + ".".join(str(i) for i in range(38))
ALLOWED = [("output folder", OLD_OUT, NEW_OUT), ("--tag", "mid4", "ends2"), ("--extra_split", "a060_train,a080_train,a125_train,a160_train", "a026_train,a248_train"), ("--extra_train", EXTRA_OLD, EXTRA_NEW)]
ENV = {"DINO_WORK": os.environ["DINO_WORK"], "HOME": os.environ.get("HOME", ""), "PATH": "/usr/local/bin:/usr/bin:/bin", "LANG": "C.UTF-8"}


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def run(cmd, extra_env=None):
    p = subprocess.run(cmd, env=dict(ENV, **(extra_env or {})), capture_output=True, text=True, cwd=ROOT)
    if p.returncode != 0:
        raise SystemExit(f"{' '.join(cmd)}: rc {p.returncode}: {p.stderr[-300:]}")
    return p.stdout.splitlines()


def parse_dry(out):
    """the lines of a --dry / MS_DRY output -> (command words from `python` on, [watcher words (without --pid and --stop_file part)])"""
    lines = [l for l in out if l.startswith("cd ")]
    assert len(lines) == 1, f"{len(lines)} command lines"
    words = lines[0].split(" && ", 1)[1].split()
    assert words[:4] == ["env", "CUDA_VISIBLE_DEVICES=0,1", "CUDA_DEVICE_ORDER=PCI_BUS_ID", "python"], words[:5]
    watchers = []
    for l in out:
        if "# watch_train_p.py " in l:
            w = l.split("# watch_train_p.py ", 1)[1].split()
            watchers.append(w)
    return words[3:], watchers


def classify(old, new):
    sm = difflib.SequenceMatcher(a=old, b=new, autojunk=False)
    diffs, bad = [], []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        a, b = old[i1:i2], new[j1:j2]
        kind = None
        for name, o, n in ALLOWED:
            if tag == "replace" and a == [o] and b == [n]:
                kind = name
        d = {"opcode": tag, "old_words": a, "new_words": b, "old_position": i1, "new_position": j1, "kind": kind}
        diffs.append(d)
        if kind is None:
            bad.append(d)
    return diffs, bad


def back(w):
    """a word of the ends2 watcher arguments with the folder and the run name of the 30-epoch test put back"""
    return w.replace(NEW_TRAIN, OLD_TRAIN).replace("ends2_s", "mid4_s")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=f"{ROOT}/runs/lab/size_law/ends2_check/command_compare.json")
    ap.add_argument("--text", default=None)
    a = ap.parse_args()
    old_words, old_watch = parse_dry(run([sys.executable, "-I", "-B", OLD_PAIR_COMMAND, "--runs", "mid4:1 mid4:2", "--dry"], {"PYTHONDONTWRITEBYTECODE": "1"}))
    new_words, new_watch = parse_dry(run(["bash", NEW_CHAIN], {"MS_DRY": "1"}))
    P = json.load(open(OLD_PARAMS))
    stored_same = P["pair_cmd"].split() == old_words
    diffs, bad = classify(old_words, new_words)
    kinds = sorted(d["kind"] for d in diffs if d["kind"])
    only_four = bool(kinds == sorted(n for n, _, _ in ALLOWED) and not bad and len(old_words) == len(new_words))
    # the watchers
    w_res = []
    w_ok = len(old_watch) == len(new_watch) == 2
    for ow, nw in zip(old_watch, new_watch):
        same_len = len(ow) == len(nw)
        d = [(i, ow[i], nw[i]) for i in range(min(len(ow), len(nw))) if ow[i] != nw[i]] if same_len else []
        opts = sorted({ow[i - 1] for i, _, _ in d})
        names_only = bool(same_len and all(back(n) == o for _, o, n in d))
        shape = bool(same_len and opts == ["--gpu_file", "--log", "--notify_dir", "--run", "--stop_file", "--summary_file"])
        w_res.append({"old_words": len(ow), "new_words": len(nw), "differing_options": opts, "differences": [{"old": o, "new": n} for _, o, n in d], "differences_are_names_and_folders_only": names_only,
                      "differing_options_as_expected": shape, "vl1_words_equal": bool(same_len and all(ow[i] == nw[i] for i in range(len(ow)) if ow[i - 1] in ("--vl1", "--vl1_tol", "--vl1_action", "--vl1_ref_jsonl", "--poll_s", "--after_min")))})
        w_ok &= bool(names_only and shape and w_res[-1]["vl1_words_equal"])
    fixed = {}
    for opt in ("--seeds", "--devices", "--token_devices", "--tf32", "--amp", "--epochs", "--ref_epoch_steps", "--base_train", "--val_every", "--bench", "--held_out_max", "--val_splits", "--val_max", "--workers"):
        if opt in old_words:
            i, j = old_words.index(opt), new_words.index(opt)
            same = bool(old_words[i:i + 2] == new_words[j:j + 2]) if opt not in ("--tf32", "--amp") else True
            fixed[opt] = {"old": old_words[i + 1] if opt not in ("--tf32", "--amp") else "(flag)", "new": new_words[j + 1] if opt not in ("--tf32", "--amp") else "(flag)", "same": same}
    trainer_same = bool(old_words[0] == new_words[0] == "python" and old_words[1] == new_words[1] == "repro/colab/predictor_multi.py")
    table = [{"position": i, "old": o, "new": n, "same": o == n} for i, (o, n) in enumerate(zip(old_words, new_words))]
    pas = bool(only_four and w_ok and stored_same and trainer_same and all(v["same"] for v in fixed.values()))
    res = {"made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "script": os.path.abspath(__file__), "script_sha256": sha(os.path.abspath(__file__)), "old_command": f"python {OLD_PAIR_COMMAND} --runs 'mid4:1 mid4:2' --dry",
           "new_command": f"MS_DRY=1 bash {NEW_CHAIN}", "new_chain_sha256": sha(NEW_CHAIN), "old_params": OLD_PARAMS, "old_params_sha256": sha(OLD_PARAMS), "predictor_multi_sha256": sha(f"{ROOT}/thread0/repro/colab/predictor_multi.py"),
           "old_command_words": old_words, "new_command_words": new_words, "n_words_old": len(old_words), "n_words_new": len(new_words), "stored_30_epoch_pair_cmd_equals_the_dry_output": stored_same,
           "differences": diffs, "unexpected_differences": bad, "exactly_the_four_allowed_differences": only_four, "trainer_word_same": trainer_same, "words_that_must_be_the_same": fixed, "watchers": w_res,
           "watcher_arguments_equal_apart_from_names_and_folders": w_ok, "table_of_words": table, "pass": pas}
    text = [f"30-epoch pair command ({len(old_words)} words; params_mid4_s1_mid4_s2.json sha256 {res['old_params_sha256'][:12]}..., the stored pair_cmd equals the --dry output: {stored_same}):", " ".join(old_words), "",
            f"ends2 command from `MS_DRY=1 bash run_train_ends2.sh` ({len(new_words)} words; run_train_ends2.sh sha256 {res['new_chain_sha256'][:12]}...):", " ".join(new_words), "", "word by word (position, 30-epoch word, ends2 word):"]
    for t in table:
        text.append(f"  {t['position']:2d} {'same' if t['same'] else 'DIFF'}  {t['old']}" + ("" if t["same"] else f"\n               -> {t['new']}"))
    for d in diffs:
        text.append(f"difference [{d['kind'] or 'UNEXPECTED'}]: {d['opcode']} old {d['old_words']} -> new {d['new_words']} (position {d['new_position']})")
    text += [f"exactly the four allowed differences (output folder, --tag, --extra_split, --extra_train) and nothing else: {only_four}", f"the trainer words are the same (python repro/colab/predictor_multi.py, sha256 {res['predictor_multi_sha256'][:12]}...): {trainer_same}",
             "the words that must be the same: " + ", ".join(f"{k} {v['new']}" + ("" if v["same"] else " (DIFFERENT)") for k, v in fixed.items())]
    for i, w in enumerate(w_res):
        text.append(f"watcher of seed {i + 1}: options that differ {w['differing_options']}; differences are names and folders only: {w['differences_are_names_and_folders_only']}; the VL1 reference, tolerance, action, reference log, poll and after words are equal: {w['vl1_words_equal']}")
    text.append(f"pass: {pas}")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out + ".tmp", "w"), indent=1)
    os.replace(a.out + ".tmp", a.out)
    txt = "\n".join(text) + "\n"
    if a.text:
        open(a.text, "w").write(txt)
    print(txt)
    return 0 if pas else 1


if __name__ == "__main__":
    sys.exit(main())
