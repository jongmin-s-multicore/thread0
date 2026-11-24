"""Checks of the evaluation parts of the action-OOD test (Engineer's criteria "A2: evaluation": new keys as PC2 of the multisize test; completeness; labels and checkpoints as in Stage 0 and 2).
CPU, numpy only. Numbers and pass flags, no verdict.

  new keys      the PC2 check of results/lab/cloth_multisize/check_eval.py (names and shapes of the keys of Appendix A.2, NaN at step 0 of the one-step keys, centre NaN exactly where the pixel
                count is below 6, centres in 0-224, token identity |z1 - (z1/copy - 2 zb + zc)| <= 1e-4 z1/copy at every defined cell) run unchanged on the splits <size>_n<k>
                (check_eval.py reads the sizes of ms_lib.SIZES; here ms_lib.Part is replaced by a class that lists the <size>_n<k> splits instead, nothing else changes)
  completeness  every part that is given has the labels and the splits that the file name says (part_ind_only, part_ind_a026, part_ind_a248, part_ref = the six run-checkpoints of the arm on ind_n<k>;
                part_mid4 = the four mid4 run-checkpoints on ind_n<k> and a125_n<k>; part_mid4_b03 = mid4 seeds 0 and 3, ep14, ep15, same splits as part_mid4) and the number of episodes of every split
                (--counts ind_n1:100,ind_n3:200,a125_n1:100,a125_n3:300, the others --n_episodes = 100; --max_eps N for a smoke run), the same episode names in the shared episodes of the splits of a size,
                rc files next to the npz are 0 (when --rc_dir is given: <part>.rc), GPU name recorded
  labels        the checkpoint path and sha256 of every label that Stage 0 / Stage 2 evaluated (their npz meta) are the same here; labels that are new (test B seeds 0 and 3) are listed
usage: python results/lab/cloth_action_ood/check_eval_a.py <part.npz> [...] [--ks 1,2,3] [--out <json>] [--stage_parts <glob of the Stage 0 and 2 npz>]
Exit code 0 when every flag is true, 1 otherwise.
"""
import argparse
import glob
import json
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ["DINO_WORK"]
MS = f"{ROOT}/results/lab/cloth_multisize"
sys.path.insert(0, MS)
import ms_lib  # noqa: E402


class NewPart(ms_lib.Part):
    def __init__(self, path):
        super().__init__(path)
        self.sizes = sorted({k.split("/")[0] for k in self.z if k.endswith("/kf")})  # <size>_n<k>


ms_lib.Part = NewPart
import check_eval  # noqa: E402

ARM_RUNS = {"part_ind_only": ["s0", "s1", "s2"], "part_ind_a026": ["a026", "a026_s1", "a026_s2"], "part_ind_a248": ["a248", "a248_s1", "a248_s2"], "part_ref": ["a026a248", "a026a248_s1", "a026a248_s2"]}


def expected(part_name, ks):
    """(labels, splits) a part must have"""
    name = re.sub(r"\.npz$", "", os.path.basename(part_name))
    kn = [format(float(k), "g") for k in ks]
    if name in ARM_RUNS:
        return [f"{r}_e{e}" for r in ARM_RUNS[name] for e in (10, 15)], [f"ind_n{k}" for k in kn]
    if name == "part_mid4":
        return [f"mid4_s{s}_e{e}" for s in (1, 2) for e in (10, 15)], [f"{z}_n{k}" for z in ("ind", "a125") for k in kn]
    if name == "part_mid4_b03":
        return [f"mid4_s{s}_e{e}" for s in (0, 3) for e in (14, 15)], [f"{z}_n{k}" for z in ("ind", "a125") for k in kn]
    return None, None


def stage_checkpoints(stage_glob):
    out = {}
    for p in sorted(glob.glob(stage_glob)):
        if os.path.basename(p).startswith("pc1"):
            continue
        z = np.load(p)
        m = json.loads(str(z["meta"]))
        for lab, c in m.get("checkpoints", {}).items():
            out.setdefault(lab, c)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("parts", nargs="+")
    ap.add_argument("--ks", default="1,2,3")
    ap.add_argument("--n_episodes", type=int, default=100)
    ap.add_argument("--counts", default="", help="episodes of single splits, e.g. ind_n1:100,ind_n3:200,a125_n1:100,a125_n3:300")
    ap.add_argument("--rc_dir", default="")
    ap.add_argument("--stage_parts", default=f"{ROOT}/runs/lab/cloth_multisize/stage[02]/eval/part_*.npz")
    ap.add_argument("--out", default=f"{HERE}/values/a2_check.json")
    ap.add_argument("--max_eps", type=int, default=0, help="smoke runs: the number of episodes expected instead of --n_episodes")
    a = ap.parse_args()
    ks = [float(k) for k in a.ks.split(",")]
    n_expect = a.max_eps or a.n_episodes
    counts = {} if a.max_eps else {k: v for k, v in (x.split(":") for x in a.counts.split(",") if x.strip())}
    counts = {k: int(v) for k, v in counts.items()}
    keys, bad_keys, _ = check_eval.run_new(a.parts)
    ref_ckpt = stage_checkpoints(a.stage_parts)
    comp = {}
    ok = bad_keys == 0
    for p in a.parts:
        part = NewPart(p)
        labs, splits = expected(p, ks)
        c = {"gpu_name": part.gpu, "labels": part.labels, "splits": part.sizes, "n_episodes": {s: int(len(part.z[f"{s}/kf"])) for s in part.sizes}, "sha256": part.sha256}
        c["labels_as_expected"] = None if labs is None else bool(sorted(part.labels) == sorted(labs))
        c["splits_as_expected"] = None if splits is None else bool(sorted(part.sizes) == sorted(splits))
        c["episodes_expected"] = {s: counts.get(s, n_expect) for s in part.sizes}
        c["episodes_as_expected"] = bool(all(n == c["episodes_expected"][s] for s, n in c["n_episodes"].items()))
        c["names_equal_in_size"] = bool(all(len({tuple(part.z[f"{s}/names"][: min(c["n_episodes"][t] for t in part.sizes if t.split("_n")[0] == size)]) for s in part.sizes if s.split("_n")[0] == size}) == 1
                                            for size in {s.split("_n")[0] for s in part.sizes}))
        rc_file = os.path.join(a.rc_dir, os.path.basename(p)[:-4] + ".rc") if a.rc_dir else None
        c["rc"] = (open(rc_file).read().strip() if rc_file and os.path.exists(rc_file) else None)
        c["rc_zero"] = None if rc_file is None else bool(c["rc"] == "0")
        cps = part.meta.get("checkpoints", {})
        c["checkpoints_equal_to_earlier_stage"] = {lab: (None if lab not in ref_ckpt else bool(cps.get(lab, {}).get("path") == ref_ckpt[lab]["path"] and cps.get(lab, {}).get("sha256") == ref_ckpt[lab]["sha256"]))
                                                   for lab in part.labels}
        c["new_labels_without_earlier_checkpoint"] = [lab for lab, v in c["checkpoints_equal_to_earlier_stage"].items() if v is None]
        c["script_sha256"] = part.meta.get("script_sha256")
        flags = [c["labels_as_expected"] is not False, c["splits_as_expected"] is not False, c["episodes_as_expected"], c["names_equal_in_size"], c["rc_zero"] is not False,
                 all(v is not False for v in c["checkpoints_equal_to_earlier_stage"].values())]
        c["pass"] = bool(all(flags))
        ok &= c["pass"]
        comp[os.path.basename(p)] = c
        print(f"{'PASS' if c['pass'] else 'FAIL'}  {os.path.basename(p)}: labels {len(part.labels)}, splits {part.sizes}, episodes {sorted(set(c['n_episodes'].values()))}, gpu {part.gpu}, rc {c['rc']}")
    res = {"made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "new_keys": keys, "new_keys_pass_false_count": int(bad_keys), "completeness": comp, "pass": bool(ok),
           "files": {"check_eval_a.py": {"path": os.path.abspath(__file__), "sha256": ms_lib.sha256(os.path.abspath(__file__))}, "check_eval.py": {"path": f"{MS}/check_eval.py", "sha256": ms_lib.sha256(f"{MS}/check_eval.py")}}}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out + ".tmp", "w") as f:
        json.dump(res, f, indent=1, default=str)
    os.replace(a.out + ".tmp", a.out)
    print(f"new keys: {bad_keys} (label, split) entries with a false flag; written {a.out}; pass {ok}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
