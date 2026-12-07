"""cloth mid2 (design results/lab/design/20261207_cloth_mid4_followup/design.md 17.2, 17.3, 1c9ccd2f; Lab 2026-12-07; Coder): V-seed-C2 and the B-mid2 command
with V-cmd-B2. Standard library; CPU. Prints flags and key names, no value.

vseed2   V-seed-C2: train_runs/cloth_mid2/PTC_s0/config.json against train_runs/cloth_mid4/PTC_s0/config.json: only the keys that follow from the list, the statistics,
         the action file, the time or the card may differ (cache_index_sha256, stats_sha256, action, action_pairing, clips, train_clips, val_clips, started_utc,
         device, host); seed, recipe, initial weights (shared_tensors_sha256) and code must be equal. mid4_inputs.json: the list, statistics and action entries and
         utc may differ, m4_train_sha256 and lc6p_train_sha256 must be equal. Exit 0 passed, 3 not, 2 not run.
bcmd     the B-mid2 command (17.2): the seed-0 command of B (the "seed 0 command:" line of runs/lab/cloth_mid4_seeds03/train.log) split into arguments, with the out
         folder (third positional), --extra_split a080_train,a125_train and --tag mid2 changed; written to <out>/cmd.json (argv, the reference argv, the arguments
         that differ). V-cmd-B2 part 1: only those arguments differ (and --seeds is 0 on both sides).
         Part 3: the sha256 of predictor_multi.py and predictor_long.py now. B's log holds no sha of them; the log names the work tree thread0-clothsize at
         c082eb6 and both files carry uncommitted changes (the --base_train rule B used is in them); their modification times are written next to B's start
         time (17.3: "같지 않으면 차를 적고 Engineer 가 정한다").
blist    V-cmd-B2 part 2: the list file of predictor_multi.py --list_only (<out dir>/train_cloth_sim_h1f5_mid2_split.json) against the mid4 split file: splits a080_train
         and a125_train with the same train lists (950 each, names in order), no other split, base_train none. Exit 0 / 3 / 2.
usage:
  python results/cloth_mid2/m2_checks.py vseed2 --run train_runs/cloth_mid2/PTC_s0 --out runs/cloth_mid2/stage1/v_seed_c2.json
  python results/cloth_mid2/m2_checks.py bcmd --out runs/cloth_mid2/b_train
  python results/cloth_mid2/m2_checks.py blist --split runs/cloth_mid2/b_train/out/train_cloth_sim_h1f5_mid2_split.json --out runs/cloth_mid2/b_train/v_cmd_b2.json
"""
import argparse
import hashlib
import json
import os
import shlex
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("LP_ROOT") or os.environ.get("DINO_WORK") or HERE.parents[1])
REF_LOG = Path(os.environ.get("M2_B_LOG") or ROOT / "runs" / "lab" / "cloth_mid4_seeds03" / "train.log")
SPLIT4 = Path(os.environ.get("M2_MID4_SPLIT") or ROOT / "runs/lab/cloth_mid4_seeds03/train/out/train_cloth_sim_h1f5_mid4_split.json")
REPO = Path(os.environ.get("M2_REPO") or ROOT / "thread0-clothsize")
C_KEYS = {"cache_index_sha256", "stats_sha256", "action", "action_pairing", "clips", "train_clips", "val_clips", "started_utc", "device", "host"}
I_KEYS = {"cache", "cache_index_sha256", "train_list", "V-list", "stats", "stats_sha256", "actions_h5", "actions_h5_sha256", "actions_json_sha256", "utc"}
NEW = {"--extra_split": "a080_train,a125_train", "--tag": "mid2"}
SPLITS = ("a080_train", "a125_train")


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def fresh(p):
    if Path(p).exists():
        raise SystemExit(f"{p} exists: never overwritten")


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=str))


def diff(a, b, allowed):
    keys = sorted(set(a) | set(b))
    d = [k for k in keys if a.get(k, "<missing>") != b.get(k, "<missing>")]
    return d, [k for k in d if k not in allowed]


def cmd_vseed2(a):
    out = Path(a.out)
    fresh(out)
    run, ref = Path(a.run), Path(a.ref)
    need = [run / "config.json", ref / "config.json", run / "mid4_inputs.json", ref / "mid4_inputs.json"]
    if not all(p.exists() for p in need):
        print(f"V-seed-C2: missing {[str(p) for p in need if not p.exists()]}", file=sys.stderr)
        return 2
    c, c0 = (json.load(open(p / "config.json")) for p in (run, ref))
    i, i0 = (json.load(open(p / "mid4_inputs.json")) for p in (run, ref))
    d, bad = diff(c, c0, C_KEYS)
    di, ibad = diff(i, i0, I_KEYS)
    rec = {"check": "V-seed-C2 (design 17.3)", "run": str(run), "ref": str(ref), "config_keys_differing": d, "config_keys_not_allowed": bad, "allowed": sorted(C_KEYS),
           "mid4_inputs_keys_differing": di, "mid4_inputs_keys_not_allowed": ibad, "list_changed": "cache_index_sha256" in d and "stats_sha256" in d,
           "passed": not bad and not ibad and c.get("seed") == c0.get("seed") == 0 and "cache_index_sha256" in d and "stats_sha256" in d}
    write(out, rec)
    print(f"V-seed-C2: passed {rec['passed']}; keys differing {d}; not allowed {bad + ibad}", flush=True)
    return 0 if rec["passed"] else 3


def ref_argv(log=REF_LOG):
    for line in open(log):
        if "] seed 0 command: " in line:
            return shlex.split(line.split("] seed 0 command: ", 1)[1].strip())
    raise SystemExit(f"no 'seed 0 command:' line in {log}")


def opt_pairs(argv):
    """the arguments after the script: positionals in order and --name value pairs (a flag without a value maps to True)"""
    pos, opts, i = [], {}, 0
    rest = argv[2:]
    while i < len(rest):
        x = rest[i]
        if x.startswith("--"):
            if i + 1 < len(rest) and not rest[i + 1].startswith("--"):
                opts[x] = rest[i + 1]
                i += 2
            else:
                opts[x] = True
                i += 1
        else:
            pos.append(x)
            i += 1
    return pos, opts


def mid2_argv(ref, out_dir):
    a = list(ref)
    pos, _ = opt_pairs(a)
    k = a.index(pos[2])
    a[k] = str(out_dir)
    for name, v in NEW.items():
        a[a.index(name) + 1] = v
    return a


def trainer_record(start_utc):
    rec = {}
    for f in ("predictor_multi.py", "predictor_long.py"):
        p = REPO / "repro" / "colab" / f
        st = os.stat(p)
        rec[f] = {"sha256": sha256(p), "mtime_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(st.st_mtime)),
                  "modified_before_B_started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(st.st_mtime)) < start_utc}
    return rec


def b_start(log=REF_LOG):
    for line in open(log):
        if "] seed 0 command: " in line:
            return line[1:21]
    return None


def cmd_bcmd(a):
    out = Path(a.out)
    fresh(out / "cmd.json")
    ref = ref_argv()
    new = mid2_argv(ref, out.resolve() / "out")                     # absolute: the trainer runs with cwd thread0-clothsize
    p0, o0 = opt_pairs(ref)
    p1, o1 = opt_pairs(new)
    dpos = [i for i in range(max(len(p0), len(p1))) if (p0[i:i + 1] != p1[i:i + 1])]
    dopt = sorted(k for k in set(o0) | set(o1) if o0.get(k) != o1.get(k))
    start = b_start()
    work = [ln.strip() for ln in open(REF_LOG) if "code: work tree" in ln]
    rec = {"argv": new, "reference_argv": ref, "reference_log": str(REF_LOG), "reference_log_sha256": sha256(REF_LOG), "positionals_differing": dpos,
           "options_differing": dopt, "seeds": [o0.get("--seeds"), o1.get("--seeds")],
           "V-cmd-B2 part 1": {"passed": dpos == [2] and dopt == sorted(NEW) and o0.get("--seeds") == o1.get("--seeds") == "0" and len(ref) == len(new),
                               "rule": "only the out folder (3rd positional), --extra_split and --tag differ; --seeds 0 on both"},
           "trainer": {"B_started_utc": start, "B_code_line": work[:1], "files": trainer_record(start or ""),
                       "note": "B's log has no sha256 of the trainer; the files carry uncommitted changes over c082eb6 (B used --base_train, which is in them)"},
           "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "code_sha256": sha256(__file__)}
    write(out / "cmd.json", rec)
    print(f"V-cmd-B2 part 1: passed {rec['V-cmd-B2 part 1']['passed']}; options differing {dopt}; positionals differing {dpos}", flush=True)
    return 0 if rec["V-cmd-B2 part 1"]["passed"] else 3


def cmd_blist(a):
    out = Path(a.out)
    fresh(out)
    if not Path(a.split).exists():
        print(f"V-cmd-B2: no {a.split}", file=sys.stderr)
        return 2
    s2, s4 = json.load(open(a.split)), json.load(open(SPLIT4))
    same = {sp: list(s2["splits"].get(sp, {}).get("train", [])) == list(s4["splits"][sp]["train"]) for sp in SPLITS}
    counts = {sp: len(s2["splits"].get(sp, {}).get("train", [])) for sp in SPLITS}
    rec = {"check": "V-cmd-B2 part 2 (design 17.3)", "split_file": str(a.split), "split_file_sha256": sha256(a.split), "mid4_split_file": str(SPLIT4),
           "splits": sorted(s2["splits"]), "same_train_lists": same, "counts": counts, "base_train": s2.get("base_train", {}).get("rule"),
           "passed": sorted(s2["splits"]) == sorted(SPLITS) and all(same.values()) and all(v == 950 for v in counts.values())
           and s2.get("base_train", {}).get("rule") == "none" and len(s2.get("base_train", {}).get("train", [None])) == 0}
    write(out, rec)
    print(f"V-cmd-B2 part 2: passed {rec['passed']}", flush=True)
    return 0 if rec["passed"] else 3


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("vseed2")
    v.add_argument("--run", required=True)
    v.add_argument("--ref", default=str(ROOT / "train_runs" / "cloth_mid4" / "PTC_s0"))
    v.add_argument("--out", required=True)
    b = sub.add_parser("bcmd")
    b.add_argument("--out", required=True)
    s = sub.add_parser("blist")
    s.add_argument("--split", required=True)
    s.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return {"vseed2": cmd_vseed2, "bcmd": cmd_bcmd, "blist": cmd_blist}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
