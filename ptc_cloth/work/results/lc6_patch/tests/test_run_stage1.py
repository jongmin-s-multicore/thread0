"""Test of run_stage1.sh on a made-up cache (Coder 2026-11-30). dino_wm env, CPU; made-up tokens (no result value). The tier step (1) is skipped by placing the two
cards' tier files (cmd_tier itself is the bench of test_stage1.py in a loop); everything after it runs as on the cards, with tiny training arguments.
  1. seed 0's chain: combine picks the larger tier number of the two cards (design 9), the plan check passes, PLAN_OK; the arms run in the design's order PV-A, PV-B,
     PV-C, PT-C, PT-A, PT-B; a run with NONFINITE moves to _try1 and trains again from the start, a second NONFINITE is 학습 발산 (Engineer A7), both in
     run_status_seed0.json; ARMS_DONE_seed0. Started again: every arm is skipped, nothing is trained again, run_status is unchanged.
  2. seed 1's chain: waits for PLAN_OK (already there), the same tier, its six arms, ARMS_DONE_seed1.
  3. a card without a fitting tier: TIER_NONE, exit 3, no arm starts.
  CUDA_VISIBLE_DEVICES= python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python -I results/lc6_patch/tests/test_run_stage1.py
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("LP_ROOT") or os.environ.get("DINO_WORK") or HERE.parents[2])
TD = Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR") or str(ROOT / "runs")))
os.environ["LC6P_CACHE"], os.environ["LC6P_STATS"] = str(TD / "cache"), str(TD / "stats.npz")
sys.path.insert(0, str(HERE.parent))
import lc6p_common as P  # noqa: E402

FAILS, N = [], [0]
TRAIN_ARGS = "--steps 2 --ckpt_steps 2 --device cpu --log_every 1 --val_every 0 --val_batches 1 --save_every 2 --max_clips 4"


def check(name, cond, detail=""):
    N[0] += 1
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail else ""), flush=True)
    if not cond:
        FAILS.append(name)


def made_up_cache():
    import h5py
    j = json.load(open(P.TRAIN_JSON))
    h5i = P.train_h5_index()
    eps, acts, off, aoff = [], [], 0, 0
    with h5py.File(P.TRAIN_H5, "r") as f:
        h5off = f["ep_offset"][:]
        allact = f["action"][:]
        amean, astd = np.nanmean(allact, 0), np.nanstd(allact, 0)
        for e in j["episodes"][:3]:
            hi = h5i[(e["split"], e["name"])]
            acts.append((allact[int(h5off[hi]): int(h5off[hi]) + 64] - amean) / astd)
            eps.append({"split": e["split"], "size": e["split"].split("_")[0], "name": e["name"], "offset": off, "n_obs": 65, "a_offset": aoff, "n_act": 64})
            off += 65
            aoff += 64
    (TD / "cache").mkdir(parents=True)
    json.dump({"sets": {"train": {"episodes": eps}}, "action_mean": amean.tolist(), "action_std": astd.tolist()}, open(TD / "cache" / "index.json", "w"))
    np.save(TD / "cache" / "train_actions.npy", np.concatenate(acts).astype(np.float32))
    np.save(TD / "cache" / "train_tokens.npy", np.random.default_rng(0).normal(size=(off, 196, 384)).astype(np.float16))
    import lc6p_stats as ST
    ST.main(["stats", "--chunk", "50"])


def chain(seed, runs, train_runs):
    env = dict(os.environ, LC6P_RUNS=str(runs), LC6P_TRAIN_RUNS=str(train_runs), LC6P_WORKERS="0", LC6P_TRAIN_ARGS=TRAIN_ARGS, CUDA_VISIBLE_DEVICES="",
               LP_ROOT=str(ROOT))
    r = subprocess.run(["bash", str(HERE.parent / "run_stage1.sh"), str(seed)], env=env, capture_output=True, text=True, timeout=7200)
    return r.returncode, r.stdout + r.stderr


def tier_file(path, chosen):
    path.write_text(json.dumps({"chosen": chosen, "tiers": []}))


def run():
    made_up_cache()
    runs, trr = TD / "runs", TD / "train_runs"
    (runs / "stage0").mkdir(parents=True)
    (runs / "stage0" / "STAGE0_DONE").write_text("x\n")
    s1 = runs / "stage1"
    s1.mkdir()
    tier_file(s1 / "tier_seed0.json", {"tier": 1, "batch": 2, "clip": 13, "self_fed": 7})
    tier_file(s1 / "tier_seed1.json", {"tier": 4, "batch": 2, "clip": 10, "self_fed": 4})
    for d, st in (("PVB_s0", 7), ("PVC_s0_try1", 5), ("PVC_s0", 9)):     # PV-B: a first stop; PV-C: stopped twice (made-up markers, the trainer's text)
        (trr / d).mkdir(parents=True)
        (trr / d / "NONFINITE").write_text(f"non-finite loss in the 1 steps ending at step {st}\n")
    rc, log = chain(0, runs, trr)
    order = re.findall(r"^train (P[TV]-[ABC]) seed 0", log, re.M)
    tj = json.load(open(s1 / "tier.json"))
    pj = json.load(open(s1 / "plan_check.json"))
    check("seed 0: combine picks the larger tier number (4: batch 2, clip 10) of the two cards", rc == 0 and tj["chosen"]["tier"] == 4 and tj["chosen"]["clip"] == 10,
          f"rc {rc}")
    check("seed 0: the plan check passed and PLAN_OK", pj["passed"] and (s1 / "PLAN_OK").exists() and pj["clip"] == 10)
    rs = json.load(open(s1 / "run_status_seed0.json"))
    check("seed 0: the arms in the design's order; PV-B stopped once: moved to _try1 and trained again; PV-C stopped twice: 학습 발산, not trained",
          order == ["PV-A", "PV-B", "PT-C", "PT-A", "PT-B"] and (trr / "PVB_s0_try1" / "NONFINITE").exists() and (trr / "PVB_s0" / "TRAIN_DONE").exists()
          and not (trr / "PVC_s0" / "TRAIN_DONE").exists(), f"{order}")
    check("seed 0: run_status_seed0.json in LP-1 v2's form (first_run_stopped PV-B step 7; diverged PV-C step 9, first run step 5)",
          rs == {"diverged": [{"arm": "PV-C", "kind": "PV", "seed": 0, "step": 9, "first_run_step": 5}],
                 "first_run_stopped": [{"arm": "PV-B", "kind": "PV", "seed": 0, "step": 7}]}, json.dumps(rs))
    done = all((trr / f"{k}_s0" / "TRAIN_DONE").exists() for k in ("PVA", "PVB", "PTC", "PTA", "PTB"))
    cfg = json.load(open(trr / "PTA_s0" / "config.json"))
    check("seed 0: five arms TRAIN_DONE with the tier's batch and clip, ARMS_DONE_seed0", done and cfg["batch"] == 2 and cfg["clip"] == 10
          and (s1 / "ARMS_DONE_seed0").exists())
    if rc != 0:
        print(log[-3000:], flush=True)
    rc2, log2 = chain(0, runs, trr)
    check("seed 0 started again: every arm skipped, nothing trained, run_status unchanged", rc2 == 0 and not re.search(r"^train ", log2, re.M)
          and log2.count("skip ") == 5 and "학습 발산" in log2 and json.load(open(s1 / "run_status_seed0.json")) == rs)
    rc, log = chain(1, runs, trr)
    order = re.findall(r"^train (P[TV]-[ABC]) seed 1", log, re.M)
    check("seed 1: the same tier, six arms in order, ARMS_DONE_seed1", rc == 0 and order == ["PV-A", "PV-B", "PV-C", "PT-C", "PT-A", "PT-B"]
          and json.load(open(trr / "PVA_s1" / "config.json"))["clip"] == 10 and (s1 / "ARMS_DONE_seed1").exists(), f"rc {rc}, {order}")
    if rc != 0:
        print(log[-3000:], flush=True)
    runs2, trr2 = TD / "runs2", TD / "train_runs2"
    (runs2 / "stage0").mkdir(parents=True)
    (runs2 / "stage0" / "STAGE0_DONE").write_text("x\n")
    (runs2 / "stage1").mkdir()
    tier_file(runs2 / "stage1" / "tier_seed0.json", {"tier": 1, "batch": 2, "clip": 13, "self_fed": 7})
    tier_file(runs2 / "stage1" / "tier_seed1.json", None)
    rc, log = chain(0, runs2, trr2)
    check("a card without a fitting tier: TIER_NONE, exit 3, no arm starts", rc == 3 and (runs2 / "stage1" / "TIER_NONE").exists()
          and json.load(open(runs2 / "stage1" / "tier.json"))["chosen"] is None and not list(trr2.glob("*/config.json")), f"rc {rc}")
    rc, log = chain(0, runs2, trr2)
    check("started again after TIER_NONE: stops at once (exit 3), no plan check, no arm", rc == 3 and not (runs2 / "stage1" / "plan_check.json").exists()
          and not list(trr2.glob("*/config.json")), f"rc {rc}")
    rc, log = chain(1, runs2, trr2)
    check("the other chain stops on TIER_NONE too (exit 3, no arm)", rc == 3 and not list(trr2.glob("*/config.json")), f"rc {rc}")


def main():
    try:
        run()
    finally:
        shutil.rmtree(TD, ignore_errors=True)
    print(f"{N[0] - len(FAILS)}/{N[0]} ok" + (f"; FAILED: {FAILS}" if FAILS else ""), flush=True)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
