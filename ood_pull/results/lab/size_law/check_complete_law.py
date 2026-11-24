"""V-complete of the size conservation law test: every part of the plan is there, complete, made with the right script and data on a GPU whose VL4 record passes (design results/lab/design/20261119_size_conservation_law/
design.md 9.1 V-complete, V-gpu and 14.6 VE4; Engineer's criteria "S2: evaluation" V-complete, checkpoint, evaluation code, V-gpu and "E-L2" VE4; request CC4; Coder 2026-11-19).
CPU, numpy and the standard library. Numbers and pass flags, no verdict. The expected parts come from law_plan.py (the same file that run_eval_law.sh evaluates): per arm, seed and condition one part
runs/lab/size_law/eval/part_<arm>_s<seed>_<cond>.npz that holds one label <arm>_s<seed>_e<epoch> per epoch. For every part:
  file, rc          the npz and the file part_<name>.rc exist, the rc is 0
  labels, sizes     exactly the labels of the plan and exactly the sizes of the condition (the rungs, the three in-range sizes, or the nine sizes), in the order of the plan
  episodes          every size has --max_eps (100) episodes, every episode has 13 model frames (kf)
  names             the episode names of every size are the first --max_eps episode files of its split folder (sorted), and the same list in every part that evaluates that split (equal between labels, runs and conditions);
                    a nine-size part also equals the names of the 30-epoch all9 evaluation (--nine_names_ref)
  data              (cloth_size_eval3.py) the meta names the root and the split format of the plan and the sha256 of every split's metadata.pt, and the file has that sha256 now
  script            the sha256 in the meta starts with --eval3_sha (cloth_size_eval3.py, the version of the L0 check) or --eval2_sha (cloth_size_eval2.py, 55be0000, for the nine-size part); an eval3 part also names
                    cloth_size_eval2.py 55be0000 as the file it imports; start_step in the meta is that of the condition (0 or 4; an eval2 part has 0)
  gpu               the meta has the GPU name; its VL4 record passes: "RTX 3090 Ti" -> values/vl4.json, "RTX 3090" -> values/vl4_gpu1.json of the 30-epoch test (--vl4_dir) with "pass": true. --expect_gpu names the GPU the chain
                    evaluated on (a part from another GPU fails). A part made on a CPU (name "cpu") passes only with --allow_cpu (a smoke run)
  checkpoints       the meta has a path and a sha256 for every label; the path is $DINO_TRAIN/outputs/<model>/checkpoints/model_<epoch>.pth of the plan; the sha256 equals the one in --before (the Engineer's list
                    of the checkpoints that must not change) when the file is listed there, and the one in <--merge_check_dir>/merge_check_ends2_s<seed>.json for the ends2 checkpoints
  pattern           eval3 parts: the px of every label is finite at all 13 steps for start_step 0, NaN at the steps 0-4 and finite at the steps 5-12 for start_step 4 (the rollout started at the real step 4); px/real and px/recon finite
The check does not read any value of an evaluation, only the layout. A part that is missing or fails is listed with its name; the chain run again (same job) evaluates only the parts that are missing or fail.
The plan (law_plan.py) takes the rungs and the rungs with a ladder n3 split from --rungs and --n3_rungs, else LAW_RUNGS and LAW_N3_RUNGS, else values/s1.json (the final list after S1), else values/rungs.json: the same resolution as the
chain, which exports its result, so a part list made by the chain is checked against the same list; the ladder n3 part (ln3) has only the rungs with n3 as its sizes. The output says which of the two ways compared the
checkpoint sha256 of every part (before_list, merge_check, or none).
usage: python check_complete_law.py --eval_dir <eval folder> [--arms all9,mid4L,ind,ends2] [--rungs a020,...] [--n3_rungs a020,...] [--max_eps 100] [--expect_gpu "RTX 3090 Ti"] [--allow_cpu] [--vl4_dir <values folder>]
         [--eval3_sha <prefix>] [--eval2_sha 55be0000] [--before <sha256 list>] [--merge_check_dir <folder>] [--nine_names_ref <npz>] [--only <part name>] [--quiet] [--out <json>]
  --only <name>   check that one part (the chain uses it to skip a part that is already complete)
Exit code 0 when every expected part passes, 1 otherwise, 2 when the plan cannot be made (no rungs).
"""
import argparse
import json
import os
import re
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import law_plan as LP  # noqa: E402

ROOT = LP.ROOT
EVAL3_SHA_DEFAULT = os.environ.get("LAW_EVAL3_SHA", "")  # the chain passes the pinned prefix; empty: the check reports the sha256 and does not compare
ROLLOUT_FIRST = {0: 0, 4: 5}  # first step of the rollout predictions for start_step 0 / 4 (step 0 is the Enc->Dec of the first frame for start 0)


def sha256_file(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def read_before(path):
    d = {}
    if path and os.path.exists(path):
        for line in open(path):
            p = line.split(None, 1)
            if len(p) == 2:
                d[p[1].strip()] = p[0]
    return d


def vl4_record(vl4_dir, gpu_name):
    """(file name, pass flag or None) of the VL4 record of the GPU a part was made on"""
    if not gpu_name or gpu_name == "cpu":
        return None, None
    fn = "vl4.json" if "3090 Ti" in gpu_name else "vl4_gpu1.json" if "3090" in gpu_name else None
    if fn is None:
        return None, False
    p = os.path.join(vl4_dir, fn)
    if not os.path.exists(p):
        return fn, False
    return fn, bool(json.load(open(p)).get("pass") is True)


def episode_files(root, split):
    d = os.path.join(root, split)
    return sorted(f for f in os.listdir(d) if re.fullmatch(r"episode_\d+\.mp4", f)) if os.path.isdir(d) else []


def check_part(spec, a, names_seen, before, merge_dir):
    name = spec["name"]
    path = os.path.join(a.eval_dir, f"part_{name}.npz")
    rc_path = os.path.join(a.eval_dir, f"part_{name}.rc")
    row = {"name": name, "arm": spec["arm"], "seed": spec["seed"], "cond": spec["cond"], "file": path, "checks": {}, "reasons": []}
    c = row["checks"]
    c["file_exists"] = os.path.exists(path)
    rc = open(rc_path).read().strip() if os.path.exists(rc_path) else None
    row["rc"] = rc
    c["rc_is_0"] = bool(rc == "0")
    if not c["file_exists"]:
        row["pass"] = False
        row["reasons"].append("the part file does not exist")
        return row
    try:
        z = np.load(path)
        meta = json.loads(str(z["meta"]))
    except Exception as e:  # an unusable file is a failed part, not a crash
        row["pass"] = False
        c["file_readable"] = False
        row["reasons"].append(f"the part file cannot be read: {type(e).__name__}: {e}")
        return row
    c["file_readable"] = True
    sizes = spec["sizes"]
    row["labels"], row["sizes"] = sorted(meta.get("models", {})), meta.get("sizes")
    c["labels_equal_plan"] = bool(sorted(meta.get("models", {})) == sorted(spec["labels"]))
    c["sizes_equal_plan"] = bool(meta.get("sizes") == sizes and all(f"{s}/kf" in z.files for s in sizes) and not [k for k in z.files if k.endswith("/kf") and k.split("/")[0] not in sizes])
    n_eps = {s: int(len(z[f"{s}/kf"])) for s in sizes if f"{s}/kf" in z.files}
    row["episodes"] = n_eps
    c["episodes_per_size"] = bool(n_eps and all(n == a.max_eps for n in n_eps.values()) and len(n_eps) == len(sizes))
    c["every_episode_has_13_model_frames"] = bool(n_eps and all(bool((z[f"{s}/kf"] == 13).all()) for s in n_eps))
    # names
    ok_dir, ok_between = True, True
    for s in n_eps:
        split = spec["split_fmt"].format(size=s)
        names = [str(x) for x in z[f"{s}/names"]]
        want = episode_files(spec["root"], split)[: a.max_eps]
        if names != want:
            ok_dir = False
            row["reasons"].append(f"names of {s}: not the first {a.max_eps} episode files of {spec['root']}/{split}")
        key = (spec["root"], split)
        if key in names_seen and names_seen[key][1] != names:
            ok_between = False
            row["reasons"].append(f"names of {s} differ from those of the part {names_seen[key][0]} (split {split})")
        names_seen.setdefault(key, (name, names))
    if spec["cond"] == "nine" and a.nine_names_ref and os.path.exists(a.nine_names_ref):  # the same episodes as the 30-epoch all9 evaluation (Engineer's VE4: "episode 이름이 all9 의 평가와 같다")
        ref = np.load(a.nine_names_ref)
        same = bool(n_eps and all(f"{s}/names" in ref.files and [str(x) for x in ref[f"{s}/names"]][: a.max_eps] == [str(x) for x in z[f"{s}/names"]] for s in n_eps))
        c["names_equal_the_30_epoch_all9_part"] = same
        if not same:
            row["reasons"].append(f"names differ from those of {a.nine_names_ref}")
    c["names_are_the_first_episode_files_of_the_split"] = bool(ok_dir and n_eps)
    c["names_equal_in_every_part_of_the_split"] = bool(ok_between)
    # script and data
    sha = str(meta.get("script_sha256", ""))
    want_sha = a.eval2_sha if spec["script"] == "eval2" else a.eval3_sha
    row["script"], row["script_sha256"] = meta.get("script"), sha
    c["script_is_the_checked_version"] = bool(sha and (sha.startswith(want_sha) if want_sha else True) and meta.get("script") == ("cloth_size_eval2.py" if spec["script"] == "eval2" else "cloth_size_eval3.py"))
    c["start_step_is_the_condition's"] = bool(int(meta.get("start_step", 0)) == spec["start_step"])
    if spec["script"] == "eval3":
        c["eval3_imports_the_unchanged_eval2"] = bool(str(meta.get("imported_scripts", {}).get("cloth_size_eval2.py", "")).startswith(a.eval2_sha))
        c["data_root_and_split_format_are_the_plan's"] = bool(meta.get("root") == spec["root"] and meta.get("split_fmt") == spec["split_fmt"])
        ms = meta.get("metadata_sha256", {})
        c["metadata_sha256_is_the_files_now"] = bool(set(ms) == set(sizes) and all(os.path.exists(os.path.join(spec["root"], spec["split_fmt"].format(size=s), "metadata.pt")) and
                                                                                      sha256_file(os.path.join(spec["root"], spec["split_fmt"].format(size=s), "metadata.pt")) == ms[s] for s in sizes))
    # gpu
    gpu = meta.get("gpu_name")
    row["gpu_name"] = gpu
    if gpu == "cpu":
        c["gpu_has_a_passing_vl4_record"] = True if a.allow_cpu else False
        row["vl4_record"] = None
        if not a.allow_cpu:
            row["reasons"].append("the part was made on a CPU")
    else:
        fn, ok = vl4_record(a.vl4_dir, gpu)
        row["vl4_record"] = fn
        c["gpu_has_a_passing_vl4_record"] = bool(ok)
        if not ok:
            row["reasons"].append(f"GPU {gpu!r}: the VL4 record {fn} is missing or does not pass")
        if a.expect_gpu:
            c["gpu_is_the_expected_one"] = bool(gpu and a.expect_gpu in gpu and ("Ti" in a.expect_gpu or "Ti" not in gpu.replace(a.expect_gpu, "")))
    # checkpoints
    ck = meta.get("checkpoints", {})
    dino = os.environ.get("DINO_TRAIN", f"{ROOT}/train_runs")
    sha_ok, found, equal, n_before, n_merge = True, 0, 0, 0, 0
    path_ok = sorted(ck) == sorted(spec["labels"])
    for lab, e in zip(spec["labels"], spec["epochs"]):
        v = ck.get(lab)
        if not v or not v.get("path") or not v.get("sha256"):
            path_ok = False
            continue
        want_path = os.path.join(dino, "outputs", spec["model"], "checkpoints", f"model_{e}.pth")
        if os.path.abspath(v["path"]) != os.path.abspath(want_path):
            path_ok = False
            row["reasons"].append(f"{lab}: checkpoint path {v['path']} is not {want_path}")
        rel = os.path.relpath(v["path"], ROOT)
        if rel in before:
            found += 1
            n_before += 1
            equal += int(before[rel] == v["sha256"])
            if before[rel] != v["sha256"]:
                sha_ok = False
                row["reasons"].append(f"{lab}: checkpoint sha256 differs from the before-list")
        if spec["arm"] == "ends2" and merge_dir:
            mc = os.path.join(merge_dir, f"merge_check_ends2_s{spec['seed']}.json")
            if os.path.exists(mc):
                f = json.load(open(mc)).get("files", {}).get(f"ep{e}", {})
                found += 1
                n_merge += 1
                equal += int(f.get("sha256") == v["sha256"])
                if f.get("sha256") != v["sha256"]:
                    sha_ok = False
                    row["reasons"].append(f"{lab}: checkpoint sha256 differs from the merge check")
    row["checkpoint_sha256_compared"], row["checkpoint_sha256_equal"] = found, equal
    row["checkpoint_sha256_compared_with"] = ("before_list" if n_before else "") + ("+" if n_before and n_merge else "") + ("merge_check" if n_merge else "") or "none (the sha256 of the part meta only: the checkpoint is not in the before-list and has no merge check)"
    c["checkpoints_in_meta_are_the_plans"] = bool(path_ok)
    c["checkpoint_sha256_equal_to_the_lists"] = bool(sha_ok)
    # pattern (eval3 parts)
    if spec["script"] == "eval3":
        first = ROLLOUT_FIRST.get(spec["start_step"])
        pat = True
        for s in n_eps:
            for lab in spec["labels"]:
                k = f"{s}/px/{lab}"
                if k not in z.files:
                    pat = False
                    continue
                px = z[k]
                if first is None or not (np.isfinite(px[:, first:]).all() and (first == 0 or np.isnan(px[:, :first]).all())):
                    pat = False
            for kind in ("real", "recon"):
                if f"{s}/px/{kind}" not in z.files or not np.isfinite(z[f"{s}/px/{kind}"]).all():
                    pat = False
        c["px_pattern_is_the_start_steps"] = bool(pat)
    row["pass"] = bool(all(v for v in c.values()))
    for k, v in c.items():
        if not v and not any(k.replace("_", " ")[:20] in r for r in row["reasons"]):
            row["reasons"].append(f"check failed: {k}")
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--eval_dir", default=f"{ROOT}/runs/lab/size_law/eval")
    ap.add_argument("--arms", default="all9,mid4L,ind,ends2")
    ap.add_argument("--rungs", default=None, help="the rungs (default: the same resolution as the chain: LAW_RUNGS, else values/s1.json, else values/rungs.json)")
    ap.add_argument("--n3_rungs", default=None, help="the rungs that have a ladder n3 split (default: LAW_N3_RUNGS or the n3 flags of the file; none = no rung)")
    ap.add_argument("--max_eps", type=int, default=100)
    ap.add_argument("--expect_gpu", default="")
    ap.add_argument("--allow_cpu", action="store_true")
    ap.add_argument("--vl4_dir", default=f"{ROOT}/results/lab/cloth_mid4_longer/values")
    ap.add_argument("--eval3_sha", default=EVAL3_SHA_DEFAULT)
    ap.add_argument("--eval2_sha", default="55be0000")
    ap.add_argument("--before", default=f"{ROOT}/runs/lab/engineer_scratch/size_law/before_sha256.txt")
    ap.add_argument("--merge_check_dir", default=None)
    ap.add_argument("--nine_names_ref", default=f"{ROOT}/runs/lab/cloth_mid4_longer/leval/eval/part_all9_s1.npz", help="a part of the 30-epoch test whose episode names a nine-size part must equal ('' skips)")
    ap.add_argument("--only", default=None)
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    arms = [x for x in re.split(r"[ ,]+", a.arms) if x]
    try:
        need = any(LP.COND[c]["sizes"] == "rungs" for arm in arms for c in LP.conds_of(arm))
        R = LP.resolve(a.rungs, a.n3_rungs) if need else None
    except (FileNotFoundError, ValueError) as e:
        print(f"check_complete_law.py: {e}", file=sys.stderr)
        return 2
    rl, n3 = (R["rungs"], R["n3"]) if R else (None, None)
    plan = [p for arm in arms for p in LP.parts(arm, rl, n3)]
    if a.only:
        plan = [p for p in plan if p["name"] == a.only]
        if not plan:
            print(f"check_complete_law.py: no part {a.only} in the plan", file=sys.stderr)
            return 2
    before = read_before(a.before)
    merge_dir = a.merge_check_dir or os.path.join(a.eval_dir, "check")
    names_seen = {}
    rows = [check_part(p, a, names_seen, before, merge_dir) for p in plan]
    # names equal between parts: the first part of a split fixed the list, a later part that differs failed above; recompute the flags that a later difference set on the earlier part is not needed
    failed = [r["name"] for r in rows if not r["pass"]]
    missing = [r["name"] for r in rows if not r["checks"].get("file_exists")]
    per_arm = {}
    for p, r in zip(plan, rows):
        d = per_arm.setdefault(p["arm"], {"parts_expected": 0, "parts_pass": 0, "run_checkpoints": set(), "labels_sizes_units": 0})
        d["parts_expected"] += 1
        d["parts_pass"] += int(r["pass"])
        d["run_checkpoints"] |= set(p["labels"])
        d["labels_sizes_units"] += len(p["labels"]) * len(p["sizes"])
    for d in per_arm.values():
        d["run_checkpoints"] = len(d["run_checkpoints"])
    res = {"made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "script": os.path.abspath(__file__), "script_sha256": sha256_file(os.path.abspath(__file__)), "eval_dir": a.eval_dir, "arms": arms, "rungs": rl, "n3_rungs": n3, "rungs_source": R["source"] if R else None,
           "max_eps": a.max_eps, "expect_gpu": a.expect_gpu or None, "allow_cpu": a.allow_cpu, "vl4_dir": a.vl4_dir, "eval3_sha_prefix": a.eval3_sha or None, "eval2_sha_prefix": a.eval2_sha,
           "before_list": a.before if before else None, "before_list_entries": len(before), "before_list_exists": bool(before),
           "checkpoint_sha256_compared_with": {k: sum(1 for r in rows if r.get("checkpoint_sha256_compared_with", "").startswith(k)) for k in ("before_list", "merge_check", "none")}, "parts": rows, "parts_expected": len(plan), "parts_pass": len(plan) - len(failed), "parts_missing": missing, "parts_failed": failed,
           "per_arm": per_arm, "complete": bool(plan and not failed)}
    if not a.quiet:
        for r in rows:
            print(f"{'ok  ' if r['pass'] else 'FAIL'} {r['name']}" + ("" if r["pass"] else ": " + "; ".join(r["reasons"][:3])))
        print("per arm: " + "; ".join(f"{k}: {v['parts_pass']}/{v['parts_expected']} parts, {v['run_checkpoints']} run-checkpoints, {v['labels_sizes_units']} label-size units of {a.max_eps} episodes" for k, v in per_arm.items()))
        print(f"complete: {res['complete']} ({res['parts_pass']}/{res['parts_expected']} parts pass, {len(missing)} missing)")
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(res, open(a.out + ".tmp", "w"), indent=1)
        os.replace(a.out + ".tmp", a.out)
    return 0 if res["complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
