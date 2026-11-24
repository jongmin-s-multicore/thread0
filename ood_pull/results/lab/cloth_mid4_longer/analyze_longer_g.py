"""CL3, edition g (Coder 2026-11-18, requests of Lab and Engineer). analyze_longer_g.py is analyze_longer.py (sha256 7b0c04c0..., not changed) with two additions:
(1) The evaluation GPU. Parts come from GPU 0 and GPU 1. The control part of a GPU is part_ctrl.npz (GPU 0) or part_ctrl_gpu1.npz (GPU 1) and its VL4 record values/vl4.json or values/vl4_gpu1.json
(run_eval_g.sh). doc["evaluation"] lists every part with the GPU that evaluated it (the meta of the part), the GPU of every run, the control part and the VL4 record of every GPU in use; every label of
doc["labels"] carries its "gpu_name"; the rerun control (VL3) compares a retrained label with the control part of the GPU that evaluated THAT label ("same_gpu", with "control_gpu", "control_part").
checks.VL4_evaluation_gpu is as before (values/vl4.json), checks.VL4_evaluation_gpus has the record of every GPU.
(2) The place of the training of every run (Engineer's row 7): doc["training_place"]["runs"][run] = where (local one GPU / local two-seed process / Colab L4 session), GPU name and index, torch, torchvision,
CUDA of the torch build, python, each with the record it was read from (train/gpu_<run>.json of run_train_pair.sh, the "GPU <n> (<name>)" line of the chain log, the Colab VM's own record l4/evidence/<run>/evidence.json
or the lines the VM printed at its start l4/exec_<id>.log). A version that no record holds is null with the reason: nothing is guessed. The local torch is read from the files of envs/dino_wm (repro/env.sh), not from
the run (the runs did not record it); doc["training_place"]["original_checkpoints"][seed] = the GPU of the original 15-epoch run (the chain logs of test B and Stage 1). Tables: Training place, Evaluation GPU, VL3 with the
GPU columns. Output files as analyze_longer.py (values/longer.json, longer_run.json, tables_longer.md, figures).
(3) The L3 fix (Coder 2026-11-18, after the Engineer's check of the values run of 20:38 UTC, section "L3: values and checks"). The code before it is analyze_longer_g.py f6f70f85... and is kept in runs/lab/cloth_mid4_longer/l3fix/orig/.
Keys and texts are added. No value of the decisions changes. The additions are:
(a) The GPU that made the DINOv2 tokens, per run and per original checkpoint (training_place.runs[run].token_gpu, original_checkpoints[seed].token_gpu). predictor_multi.py builds the encoder on the first device of --devices and encodes
every split with it. --token_devices says where the tokens are kept and does not change this. The device is looked up in the records of the run. The lines of the rule in predictor_multi.py are read and named in training_place.token_rule.
Per seed, the new run and the original are side by side (training_place.per_seed), and the differences are marks.
(b) The VL3 cells have those marks ("GPU kind differs (<GPU>)", "the GPU that made the tokens differs (<GPU>)").
(c) The VL3 weight comparison is by tensor (rerun_control.cells[*].weights.tensors: compared, equal, different, bit-identical). Equal means a largest absolute difference of 0. The file sha256 is kept in the cell and no rule uses it.
rerun_control.rerun_noise gives the rule, the seeds that went in, the same-GPU differences of their run-checkpoints with the summary, and the seeds left out with the reason.
(d) gaps.untrained_gap_training_environment and gaps.episode_count_gap_training_environment state the training GPU kind and torch version of the arms that the two gaps compare. They are made from training_place.
For the older arms they quote the design row and name it as such.
(e) The self test has two inputs where only VL5 fails: E1 or P_1 of a trained size is outside the VB1 bounds in one run-checkpoint. The first changes mid4L_s1_e12, which is in W1 but not in W2 or H-L3. The second changes mid4L_s1_e30 and mid4L_s2_e29, which
W2, the classes and H-L3 read, on a base where every run-checkpoint of W1, W2 and H-L3 passes VB1. In both, D, dP, the windows, the classes and the conditions are equal to those of the input without the change. Where the failing measure is P_1,
the one-step values (mid4.P_1) move and nothing else does. The self test also has the checks of the items above.
(f) Pass 3 (Coder 2026-11-19, Lab's request and the Engineer's note): the precision of the training of every run (TF32 matmul, bf16 autocast of the predictor forward: the options --tf32 and --amp of the command that
the record holds, training_place.runs[run].precision, original_checkpoints[seed].precision, with precision_source) and the places of the runs of the four first-version arms per seed (training_place.first_version_arms:
the Colab L4 jobs a0, b, c, d of seed 0 from their vm_job.log, the local runs a1 and a2 of ind only from driver.log and the launcher, the local two-seed runs of the mixed arms from seeds.log and local_multi.sh, with the
README table of results/cloth_sim_exp named as a document where a run has no record). training_place.precision_rule names the lines of predictor_long.py and predictor_multi.py that say what the two options do.
The two gap statements say the places and the precision of the arms they compare. No value of the decisions changes.

CL3: values of the 30-epoch runs of mid4 and the all-nine-size runs (design results/lab/design/20261118_cloth_mid4_longer/design.md, 7 and 9; request CL3). CPU, numpy only (matplotlib for the figures,
torch for the weight differences: both optional). Arithmetic only: no verdict sentence is written.

Input: the evaluation parts of the runs (run_eval.sh): part_mid4_s<0-3>.npz (labels mid4L_s<seed>_e<epoch>, epochs 10-15, 20, 25-30), part_all9_s<1,2>.npz (labels all9_s<seed>_e<epoch>) and part_ctrl.npz (the six
original checkpoints re-evaluated on the evaluation GPU: mid4_s0_e14 ... mid4_s2_e15); the Stage 0 parts and the Stage 2 part of the multisize test (the Real / Enc->Dec / copy rows); results_seeds.json
(the reference numbers, as analyze_ms.py reads them); b.json and stage2.json (the stored values of the original 15-epoch runs); the training logs and checks of the runs; vl2.json, vl4.json. Every measure is that of
results/lab/cloth_multisize and analyze_b.py (ms_lib.size_error_rows: the same bootstrap draws, 2,000 for P, 10,000 for E1, one fixed generator per size, so that the same episodes are resampled for every label).
Per run-checkpoint and size: P_roll, P_1, E1, M-MSE with 95 % intervals, u_law (rollout and one step; sizes 0.26, 0.40, 2.00, 2.48), v (sizes 0.26, 0.40, 1.00, 2.00, 2.48) as in analyze_b.py.
Design 7: D(s, e) = mean over the four trained sizes of |P_roll - 1|; dP(s, e) = mean of |P_roll(s, e) - P_roll(s, e-1)| (e-1 also evaluated); D_W, F_W = D and dP averaged over the seeds and the epochs of a window
(W1: epochs 11-15, dP pairs 10->11 ... 14->15; W2: epochs 26-30, pairs 25->26 ... 29->30); r_D = D_W2 / D_W1, r_F = F_W2 / F_W1 (primary); per-seed direction D_W2(s) < D_W1(s), F_W2(s) < F_W1(s) (point values);
in-range count per window (all four trained sizes in 0.90-1.10, inclusive); the one-step counterparts (P_1); the small-side swings (u_law of 0.26 and 0.40, neighbouring epochs); the rerun control (retrained
epochs 10, 14, 15 against the original checkpoints: sha256 of the training states, P_roll, P_1, u_law differences on the same GPU through the control part and against the stored values of the other GPU).
Intervals of D_W, F_W, r_D, r_F: the episode bootstrap of the draws of ms_lib (the draws of every run-checkpoint are paired through the same resampled episodes); not used by the conditions.
all9: D9, dP9, r_D9, r_F9 over the nine sizes (window rules as above, two seeds), reference values per size (E1, validation loss, M-MSE, P_1, P_roll at epochs 10, 15, 30), untrained gap (a value of an arm
minus the mean of the two all9 seeds at the same size and epoch, for the four 15-epoch arms at epochs 10 and 15 and for the mid4 30-epoch run at 10, 15, 30; trained cells too), episode-count gap (all9 minus mid4 at
the four common sizes, epochs 15 and 30).
Conditions (9.2, 9.3), arithmetic only (condition_true, condition_false; neither = the design says "가를 수 없음"): H-L1 true: r_D <= 0.5 and D_W2(s) < D_W1(s) for at least three of four seeds; false: r_D >= 0.8.
H-L2 the same with r_F. H-L0 true: H-L1 and H-L2 both false; false: H-L1 or H-L2 true. H-L1n, H-L2n (all9): the same with r_D9, r_F9 and both seeds. H-L3: the run-checkpoints of seeds 0-3 at epochs 29 and 30
(8), the size classes (kept, partial, clamped; analyze_b.classify3 with the epoch-30 intervals) of the rollout and one-step u_law at 2.48: true when the rollout is partial and the one step kept; false when the
rollout is kept or clamped, or the one step partial or clamped. The classes of 0.26, 0.40, 2.00 and the E1 classes (v) are written the same way.
VL5: the values of test B's VB1 at the trained sizes of every run-checkpoint (mid4: E1 <= the reference level + 0.03, P_1 0.95-1.05, P_roll 0.90-1.10; all9: P_1 and P_roll at the nine sizes, E1 where a level
exists); no run-checkpoint is left out for it. VL1, VL2, VL3, VL4, VL6: the numbers the design asks for (initial loss against the original run of the seed, vl2.json, the rerun control, vl4.json, completeness).
An incomplete set (--allow_partial) gives the values of what exists: a window that lacks a run-checkpoint is marked "complete": false and its conditions are null.

usage: python results/lab/cloth_mid4_longer/analyze_longer.py [--parts_dir runs/lab/cloth_mid4_longer/leval/eval] [--train_dir runs/lab/cloth_mid4_longer/train] [--out_dir results/lab/cloth_mid4_longer]
         [--allow_partial] [--selftest] [--parts p1.npz,p2.npz] [--no_figures]
Output: <out_dir>/values/longer.json (no time stamp), values/longer_run.json (time, sha256), tables_longer.md, figures/*.png.
"""
import argparse
import glob
import hashlib
import json
import os
import re
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ["DINO_WORK"]
MS = f"{ROOT}/results/lab/cloth_multisize"
for p in (MS, f"{ROOT}/results/lab/cloth_mid4_seeds03", f"{ROOT}/results/lab/analysis/loss_table"):
    sys.path.insert(0, p)
import analyze_ms as AM  # noqa: E402
import ms_design as DS  # noqa: E402
import ms_lib as L  # noqa: E402
import analyze_b as AB  # noqa: E402  (adds mid4_s0 and mid4_s3 to ms_lib.RUNS)

SIZES = list(L.SIZES)
AREA = dict(L.AREA)
SIZE_NAME = dict(AB.SIZE_NAME)
MID4 = ["a060", "a080", "a125", "a160"]
EVAL_EPOCHS = [10, 11, 12, 13, 14, 15, 20, 25, 26, 27, 28, 29, 30]
WINDOWS = {"W1": list(range(11, 16)), "W2": list(range(26, 31))}
BOUNDS = (0.90, 1.10)
R_TRUE, R_FALSE = 0.5, 0.8
SEEDS = {"mid4": [0, 1, 2, 3], "all9": [1, 2]}
LABEL_TAG = {"mid4": "mid4L", "all9": "all9"}
U_SIZES = ["a026", "a040", "a200", "a248"]
CTRL = ["mid4_s0_e14", "mid4_s0_e15", "mid4_s3_e14", "mid4_s3_e15", "mid4_s1_e15", "mid4_s2_e15"]
VL1_REF = {0: 2.979112507906827, 1: 2.964103942524303, 2: 2.9582587465806442, 3: 2.9645595297379925}
ORIG_STATE = {  # the training states of the original 15-epoch runs: (seed, epoch) -> path
    **{(s, e): f"{ROOT}/runs/lab/cloth_mid4_seeds03/train/out/train_cloth_sim_h1f5_mid4_s{s}_ep{e}.pt" for s in (0, 3) for e in (10, 14, 15)},
    **{(s, e): f"{ROOT}/runs/lab/cloth_multisize/train/mid4_s12/out/train_cloth_sim_h1f5_mid4_s{s}_ep{e}.pt" for s in (1, 2) for e in (10, 15)}}
for _s in range(4):
    L.RUNS[f"mid4L_s{_s}"] = ("mid4L", _s)
for _s in (1, 2):
    L.RUNS[f"all9_s{_s}"] = ("all9", _s)
L.TRAINED["mid4L"] = list(L.TRAINED["mid4"])
L.TRAINED["all9"] = list(SIZES)
STAGE_PARTS = AB.STAGE_PARTS


def band(v):
    return AM.draws_band(v)


def sha256(path):
    return L.sha256(path)


# ------------------------------------------------------------------ the arithmetic of the windows (pure functions of arrays of draws; element 0 is the point value) ------------------------------
def series(PD, run, epoch, sizes, kind):
    """D (kind "D") or dP (kind "F") of one run at one epoch as an array of draws, or None when an epoch or size is missing. PD[run][epoch][size] -> array (draws + 1,)"""
    P = PD.get(run, {})
    if kind == "D":
        if epoch not in P or any(s not in P[epoch] for s in sizes):
            return None
        return np.mean([np.abs(P[epoch][s] - 1.0) for s in sizes], axis=0)
    prev = epoch - 1
    if epoch not in P or prev not in P or any(s not in P[epoch] or s not in P[prev] for s in sizes):
        return None
    return np.mean([np.abs(P[epoch][s] - P[prev][s]) for s in sizes], axis=0)


def window_summary(PD, runs, epochs, sizes, kind):
    """the values of one window: per_run_epoch, by_run (mean over the window's epochs of a run), overall (mean over all run-epochs), missing (run, epoch), complete"""
    per, missing = {}, []
    for r in runs:
        per[r] = {}
        for e in epochs:
            v = series(PD, r, e, sizes, kind)
            if v is None:
                missing.append([r, e])
            else:
                per[r][e] = v
    allv = [v for r in runs for v in per[r].values()]
    return {"per_run_epoch": per, "by_run": {r: (np.mean(list(per[r].values()), axis=0) if per[r] else None) for r in runs}, "overall": (np.mean(allv, axis=0) if allv else None),
            "n_values": len(allv), "missing": missing, "complete": bool(not missing)}


def ratio(num, den):
    """-> (array of ratios or None, defined). Defined when both exist and the denominator's point value is not 0 (a zero window, e.g. equal epochs: no ratio)"""
    if num is None or den is None:
        return None, False
    with np.errstate(all="ignore"):
        r = np.asarray(num, float) / np.asarray(den, float)
    return r, bool(np.isfinite(r[0]))


def directions(w1, w2, runs):
    """per run: W2 value < W1 value (point values); None when a window lacks the run"""
    out = {}
    for r in runs:
        a, b = w1["by_run"].get(r), w2["by_run"].get(r)
        out[r] = None if a is None or b is None or not w1["complete"] or not w2["complete"] else bool(b[0] < a[0])
    return out


def hypothesis(r_arr, defined, dirs, need, complete):
    """true: r <= 0.5 and at least `need` runs went down; false: r >= 0.8. Both null when a window is incomplete; both false (undefined true) when r is not defined"""
    n_down = int(sum(1 for v in dirs.values() if v is True))
    out = {"r": None if r_arr is None else float(r_arr[0]), "defined": bool(defined), "n_runs_down": n_down, "n_runs": len(dirs), "need_runs_down": need, "thresholds": {"true_at_most": R_TRUE, "false_at_least": R_FALSE},
           "complete": bool(complete)}
    if not complete:
        out.update({"condition_true": None, "condition_false": None, "reason": "a window lacks run-checkpoints"})
        return out
    if not defined:
        out.update({"condition_true": False, "condition_false": False, "undefined": True, "reason": "r is not defined (a window is zero)"})
        return out
    out.update({"condition_true": bool(out["r"] <= R_TRUE and n_down >= need), "condition_false": bool(out["r"] >= R_FALSE), "undefined": False})
    return out


def inrange_count(PD, runs, epochs, sizes):
    """run-checkpoints of a window with every size's P_roll point value in 0.90-1.10 (inclusive): count, available, planned"""
    n_ok, n_av = 0, 0
    for r in runs:
        for e in epochs:
            if e in PD.get(r, {}) and all(s in PD[r][e] for s in sizes):
                n_av += 1
                n_ok += int(all(BOUNDS[0] <= PD[r][e][s][0] <= BOUNDS[1] for s in sizes))
    return {"count": n_ok, "available": n_av, "planned": len(runs) * len(epochs)}


def pack_array(a):
    return None if a is None else band(a)


def pack_summary(sm):
    return {"overall": pack_array(sm["overall"]), "by_run": {r: pack_array(v) for r, v in sm["by_run"].items()}, "n_values": sm["n_values"], "complete": sm["complete"], "missing": sm["missing"],
            "per_run_epoch": {r: {str(e): pack_array(v) for e, v in d.items()} for r, d in sm["per_run_epoch"].items()}}


def arm_arithmetic(PD, runs, sizes, need, name):
    """everything of design 7 / 9.2 for one measure (PD = the draws of P_roll or of P_1) of one arm: windows, ratios, per-run values, directions, in-range counts, hypothesis conditions"""
    S = {}
    for kind in ("D", "F"):
        for w, eps in WINDOWS.items():
            S[f"{kind}_{w}"] = window_summary(PD, runs, eps, sizes, kind)
    out = {"name": name, "runs": runs, "sizes": sizes, "windows": {k: pack_summary(v) for k, v in S.items()}}
    comp = {k: v["complete"] for k, v in S.items()}
    for kind in ("D", "F"):
        r, ok = ratio(S[f"{kind}_W2"]["overall"], S[f"{kind}_W1"]["overall"])
        dirs = directions(S[f"{kind}_W1"], S[f"{kind}_W2"], runs)
        per_run_r = {}
        for run in runs:
            a, b = S[f"{kind}_W1"]["by_run"].get(run), S[f"{kind}_W2"]["by_run"].get(run)
            rr, rok = ratio(b, a)
            per_run_r[run] = None if rr is None or not rok else float(rr[0])
        out[f"r_{kind}"] = {"band": (band(r) if r is not None and ok else None), "defined": ok, "per_run": per_run_r, "per_run_direction_W2_below_W1": dirs}
        out[f"hypothesis_{kind}"] = hypothesis(r, ok, dirs, need, comp[f"{kind}_W1"] and comp[f"{kind}_W2"])
    out["in_range"] = {w: inrange_count(PD, runs, eps, sizes) for w, eps in WINDOWS.items()}
    return out


# ------------------------------------------------------------------ measures of the labels ------------------------------------------------------------------
def collect_l(data, labels, W):
    """draws[label][size] = {P_roll, P_1, E1, M_MSE}: arrays of draws + 1, element 0 the point value (ms_lib.size_error_rows)"""
    out = {}
    for lab in labels:
        P = data.label[lab]["part"]
        out[lab] = {}
        for size in data.sizes:
            if size in P.sizes:
                se = L.size_error_rows(P, size, lab, W[size][0], W[size][1])
                out[lab][size] = {k: se[k] for k in ("P_roll", "P_1", "E1", "M_MSE")}
    return out


def label_cols(draws, ref):
    cols = AB.label_columns(draws, ref)
    for s, d in draws.items():
        cols[s]["M_MSE"] = band(d["M_MSE"])
    return cols


def read_jsonl(path):
    out = []
    if path and os.path.exists(path):
        for line in open(path):
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    return out


def val_losses(train_dir, tag, seed):
    """{epoch: {size: val_<size>_test_z_visual_loss}} of the new run's log (the last record of an epoch)"""
    out = {}
    for r in read_jsonl(os.path.join(train_dir, "out", f"train_cloth_sim_h1f5_{tag}_s{seed}.jsonl")):
        if "val_z_visual_loss" in r:
            out[int(r["epoch"])] = {s: r.get(f"val_{s}_test_z_visual_loss") for s in SIZES}
    return out


def mean_or_none(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


# ------------------------------------------------------------------ evaluation GPU of every part and training place of every run (the additions of analyze_longer_g.py) ------------------------------------------------------------------
# Lab 2026-11-18: GPU 1 evaluates from about 18:53 UTC, so the parts come from two GPUs; the values say which GPU evaluated which part and a run is compared with the control part of ITS GPU (part_ctrl.npz: GPU 0,
# part_ctrl_gpu1.npz: GPU 1; values/vl4.json and values/vl4_gpu1.json). Engineer's row 7: where, on which GPU and with which torch every run was trained, read from records, never guessed (a record that is
# not there gives null and the reason).
L4_DIR = f"{ROOT}/runs/lab/cloth_mid4_longer/l4"
CHAIN_LOGS = {  # chain logs that name the GPU of a training start: "GPU <n> (<name>) memory free ..." before the "run <tag>:<seed> command:" / "seed <seed> command:" lines of the same start
    "new": f"{ROOT}/runs/lab/cloth_mid4_longer/train.log",
    "original_b": f"{ROOT}/runs/lab/cloth_mid4_seeds03/train.log",        # the original seeds 0 and 3 (test B)
    "original_stage1": f"{ROOT}/runs/lab/cloth_multisize/stage1.log"}    # the original seeds 1 and 2 (Stage 1)
GPU_RE = re.compile(r"GPU (\d+) \((.+?)\) memory free")
CMD_RE = re.compile(r"\] (?:run (\w+):(\d+) command|seed (\d+) command):")
LOCAL_ENV = f"{ROOT}/envs/dino_wm"
PREDICTOR_MULTI = f"{ROOT}/thread0/repro/colab/predictor_multi.py"
DESIGN_MULTISIZE = f"{ROOT}/results/lab/design/20261112_cloth_multisize/design.md"
TOKEN_RULE_LINES = {  # the lines of predictor_multi.py that decide where the tokens are made (text that must be on the line)
    "encoder_built_on_the_first_device": "hydra.utils.instantiate(cfg.encoder).to(devs[0])",
    "training_split_encoded_with_it": "encode_split(eps, encoder, resize, devs[0]",
    "other_splits_encoded_with_it": "encode_all(eps, encoder, resize, devs[0]"}
FIRST_VERSION_DIR = f"{ROOT}/runs/cloth_size"   # the logs of the first-version arms: jobs a0..d (Colab L4, seed 0), a1 and a2 (local), b_s12, c_s12, d_s12 (local, two seeds in one process)
FIRST_VERSION_JOBS = {"ind_only": {0: "a0", 1: "a1", 2: "a2"}, "ind_a026": {0: "b", 1: "b_s12", 2: "b_s12"}, "ind_a248": {0: "c", 1: "c_s12", 2: "c_s12"}, "ref": {0: "d", 1: "d_s12", 2: "d_s12"}}
FIRST_VERSION_NAME = {"ind_only": "ind only", "ind_a026": "ind + a026", "ind_a248": "ind + a248", "ref": "ind + a026 + a248"}
CLOTHSIZE_TOOLS = f"{ROOT}/tools/colab/clothsize"                       # driver.sh, local_run.sh, local_multi.sh, jobs.json of the first-version arms
CLOTH_SIM_README = f"{ROOT}/results/cloth_sim_exp/README.md"           # the table of the arms: Model, Training episodes, Seed, Trained on, Model dir
PREDICTOR_LONG = f"{ROOT}/thread0/repro/colab/predictor_long.py"
CLOTHSIZE_REPO = f"{ROOT}/thread0"
PRECISION_LINES = {"tf32": "torch.backends.cuda.matmul.allow_tf32 = True", "bf16_autocast": 'torch.autocast("cuda", dtype=torch.bfloat16'}  # text that must be on the line
PRECISION_COMMITS = (("fcb1f23", "predictor_long.py"), ("1ab95a7", "predictor_long.py"), ("c082eb6", "predictor_long.py"), ("c082eb6", "predictor_multi.py"))  # the committed versions the first-version runs used


def option_of(text, name):
    """the value of `name value` in the text of a command line (None when the option is not there)"""
    m = re.search(rf"(?:^|\s){re.escape(name)}\s+(\S+)", text or "")
    return m.group(1) if m else None


def precision_of(command):
    """what the options --tf32 and --amp of a command line say: TF32 matmul and bf16 autocast of the predictor forward. command is the text of a command line or the list of its tokens. -> {"tf32": bool, "bf16_autocast": bool},
    both None when there is no command (nothing is guessed)"""
    toks = command.split() if isinstance(command, str) else list(command or [])
    if not toks:
        return {"tf32": None, "bf16_autocast": None}
    return {"tf32": "--tf32" in toks, "bf16_autocast": "--amp" in toks}


def precision_text(p):
    """the precision of a place in words: 'TF32 and bf16 autocast', 'TF32, no bf16 autocast', 'no TF32, bf16 autocast', 'no TF32, no bf16 autocast' or 'no record'"""
    if not p or p.get("tf32") is None or p.get("bf16_autocast") is None:
        return "no record"
    a, b = bool(p["tf32"]), bool(p["bf16_autocast"])
    return "TF32 and bf16 autocast" if a and b else ("TF32, no bf16 autocast" if a else ("no TF32, bf16 autocast" if b else "no TF32, no bf16 autocast"))


_PRECISION_RULE_CACHE = {}


def precision_rule_record(paths=None, commits=PRECISION_COMMITS, repo=CLOTHSIZE_REPO):
    """what --tf32 and --amp do in predictor_long.py and predictor_multi.py: --tf32 sets the TF32 flags of matmul and cudnn, --amp runs the predictor forward under torch.autocast with dtype bfloat16. The two lines of each
    script are read from the file (line number, text, file sha256). None when a file or a line is not there. committed_versions: the same lines in the committed versions of the scripts that the first-version runs used
    (git show, read only; None when no commit could be shown)"""
    paths = paths or {"predictor_long.py": PREDICTOR_LONG, "predictor_multi.py": PREDICTOR_MULTI}
    key = (tuple(sorted(paths.items())), tuple(commits), repo)
    if key in _PRECISION_RULE_CACHE:
        return _PRECISION_RULE_CACHE[key]
    scripts = {}
    for name, path in paths.items():
        found = {}
        if path and os.path.exists(path):
            for n, line in enumerate(open(path, errors="replace"), 1):
                for k, pat in PRECISION_LINES.items():
                    if pat in line and k not in found:
                        found[k] = {"line": n, "text": line.strip()}
        if len(found) != len(PRECISION_LINES):
            _PRECISION_RULE_CACHE[key] = None
            return None
        scripts[name] = {"path": path, "sha256": sha256(path), **found}
    versions = []
    for commit, name in (commits if repo and os.path.isdir(repo) else ()):
        try:
            txt = subprocess.run(["git", "-C", repo, "show", f"{commit}:repro/colab/{name}"], capture_output=True, text=True, timeout=30, check=True).stdout
        except Exception as e:
            versions.append({"commit": commit, "script": name, "found": None, "reason": f"git show failed: {type(e).__name__}"})
            continue
        ln = {k: next((n for n, t in enumerate(txt.splitlines(), 1) if pat in t), None) for k, pat in PRECISION_LINES.items()}
        versions.append({"commit": commit, "script": name, "tf32_line": ln["tf32"], "bf16_autocast_line": ln["bf16_autocast"], "found": all(v is not None for v in ln.values())})
    out = {"scripts": scripts, "committed_versions": versions or None,
           "rule": "--tf32 sets torch.backends.cuda.matmul.allow_tf32 and torch.backends.cudnn.allow_tf32 to True. --amp runs the predictor forward under torch.autocast with dtype bfloat16. Without an option the matmul is float32 and there is no autocast."}
    _PRECISION_RULE_CACHE[key] = out
    return out


def token_rule_record(path=PREDICTOR_MULTI, lines=TOKEN_RULE_LINES):
    """where predictor_multi.py makes the DINOv2 tokens. The encoder is built on devs[0] (the first device of --devices) and encodes every split. --token_devices says where the tokens are kept and does not change this. The lines are
    read from the file (line number, text, file sha256). The result is None when one of them is not found, and then no run is given a token GPU."""
    if not path or not os.path.exists(path):
        return None
    found = {}
    for n, line in enumerate(open(path, errors="replace"), 1):
        for k, pat in lines.items():
            if pat in line and k not in found:
                found[k] = {"line": n, "text": line.strip()}
    if len(found) != len(lines):
        return None
    return {"path": path, "sha256": sha256(path), "lines": found,
            "rule": "The DINOv2 encoder is built on the first device of --devices and encodes the training tokens and the other splits. --token_devices says where the training tokens are kept (GPU or RAM) and does not change which GPU makes them."}


def token_gpu(devices, device_map, rule, source, token_devices=None):
    """the GPU that made the tokens of a run. It is the first device of the --devices argument of its command (the encoder is built on it, see token_rule_record), looked up in device_map ('cuda:0' -> {gpu_name, gpu_index},
    the devices that the process saw). A record that is not there gives gpu_name None and the reason. Nothing is guessed."""
    first = str(devices).split(",")[0].strip() if devices else None
    out = {"gpu_name": None, "gpu_index": None, "cuda_device": first, "devices_argument": devices, "token_devices_argument": token_devices, "rule": "training_place.token_rule", "source": source}
    if not first:
        out["reason"] = "the record of the command has no --devices argument"
    elif rule is None:
        out["reason"] = "predictor_multi.py has no line that builds the encoder on the first device (training_place.token_rule is null)"
    elif not (device_map.get(first) or {}).get("gpu_name"):
        out["reason"] = f"{first} is not among the devices of the process in the records"
    else:
        out["gpu_name"], out["gpu_index"] = device_map[first]["gpu_name"], device_map[first].get("gpu_index")
    return out


def short_gpu(name):
    return None if not name else str(name).replace("NVIDIA GeForce ", "").replace("NVIDIA ", "")


def cuda_of_version(v):
    """'2.14.1+cu130' -> '13.0', '2.3.0+cu121' -> '12.1': the CUDA of a torch build as its version string names it (None without a +cu tag)"""
    m = re.search(r"\+cu(\d+)$", v or "")
    return f"{m.group(1)[:-1]}.{m.group(1)[-1]}" if m else None


def fmt_diff(x):
    """the largest difference of a VL4 record ({'diff': .., 'cell': ..}) as text"""
    if isinstance(x, dict) and x.get("diff") is not None:
        return f"{x['diff']:.3e} ({x.get('cell')})"
    return "–" if x is None else str(x)


def split_parts(paths):
    """(run parts, control parts): a control part is a file named part_ctrl*.npz (part_ctrl.npz: the evaluation GPU 0, part_ctrl_gpu1.npz: GPU 1)"""
    ctrl = [p for p in paths if os.path.basename(p).startswith("part_ctrl")]
    return [p for p in paths if p not in ctrl], ctrl


def parse_chain_log(path, default_tag="mid4"):
    """{(tag, seed): {gpu_index, gpu_name, log, line, command_line, utc, devices, token_devices}} of a chain log: the GPU line that precedes the command lines of a start (a 'chain start' line resets it); the last start of a seed wins.
    devices and token_devices are the --devices and --token_devices arguments of the command line (None when the line has none)"""
    out, cur = {}, None
    if not path or not os.path.exists(path):
        return out
    for n, line in enumerate(open(path, errors="replace"), 1):
        if "chain start" in line:
            cur = None
        m = GPU_RE.search(line)
        if m:
            cur = {"gpu_index": int(m.group(1)), "gpu_name": m.group(2), "log": path, "line": n, "utc": line[1:21]}
        m = CMD_RE.search(line)
        if m and cur is not None:
            cmd = line[m.end():]
            out[(m.group(1) or default_tag, int(m.group(2) or m.group(3)))] = dict(cur, command_line=n, utc=line[1:21], devices=option_of(cmd, "--devices"), token_devices=option_of(cmd, "--token_devices"), precision=precision_of(cmd))
    return out


def local_software(env=LOCAL_ENV):
    """torch, torchvision, CUDA and python of the environment that run_train.sh sources (repro/env.sh -> envs/dino_wm), read from its files (no import): the runs did not record their versions"""
    base = f"{env}/lib/python3.9/site-packages"
    out = {"env": env, "read_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "note": "read from the files of the environment when the values were made; the training runs themselves did not record these versions"}
    for pkg in ("torch", "torchvision"):
        p = f"{base}/{pkg}/version.py"
        txt = open(p).read() if os.path.exists(p) else ""
        m = re.search(r"__version__\s*(?::[^=]+)?=\s*'([^']+)'", txt)
        out[pkg] = m.group(1) if m else None
        out[f"{pkg}_version_file"] = {"path": p, "sha256": sha256(p)} if os.path.exists(p) else None
    pt = f"{base}/torch/version.py"
    m = re.search(r"cuda\s*(?::[^=]+)?=\s*'([^']+)'", open(pt).read()) if os.path.exists(pt) else None
    out["cuda_of_the_torch_build"] = m.group(1) if m else None
    di = sorted(glob.glob(f"{base}/torch-*.dist-info"))
    out["torch_dist_info_mtime_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(os.path.getmtime(di[0]))) if di else None
    cm = sorted(glob.glob(f"{env}/conda-meta/python-3.*.json"))
    out["python"] = re.sub(r"^python-([0-9.]+)-.*", r"\1", os.path.basename(cm[0])) if cm else None
    out["python_record"] = cm[0] if cm else None
    return out


def pair_token_gpu(name, train_dir, rule):
    """the GPU that made the tokens of a run of a two-seed process (run_train_pair.sh): the --devices argument of the pair command (train/pair/params_*.json, pair_cmd_tokens) names the first device, the gpu_<run>.json records of
    the runs of that process (train/gpu_<run>.json: cuda_device, name, gpu_index) say which GPU that device is. Both seeds of the process share the tokens of the first device."""
    for p in sorted(glob.glob(os.path.join(train_dir, "pair", "params_*.json"))):
        d = json.load(open(p))
        if name not in (d.get("names") or []):
            continue
        toks = d.get("pair_cmd_tokens") or []
        devices = toks[toks.index("--devices") + 1] if "--devices" in toks[:-1] else None
        tdev = toks[toks.index("--token_devices") + 1] if "--token_devices" in toks[:-1] else None
        dmap, recs = {}, {}
        for n in d["names"]:
            gp = os.path.join(train_dir, f"gpu_{n}.json")
            if os.path.exists(gp):
                g = json.load(open(gp))
                dmap[g.get("cuda_device")] = {"gpu_name": g.get("name"), "gpu_index": g.get("gpu_index")}
                recs[n] = {"path": gp, "sha256": sha256(gp)}
        return token_gpu(devices, dmap, rule, {"pair_params": {"path": p, "sha256": sha256(p), "made_utc": d.get("made_utc"), "cuda_visible_devices": d.get("cuda_visible_devices")}, "gpu_records": recs}, tdev)
    out = token_gpu(None, {}, rule, {"pair_params": None})
    out["reason"] = f"no train/pair/params_*.json names the run {name}"
    return out


def pair_precision(name, train_dir):
    """the precision of a run of a two-seed process (run_train_pair.sh): the options of the pair command (train/pair/params_*.json, pair_cmd_tokens). -> {"precision", "source"}"""
    for p in sorted(glob.glob(os.path.join(train_dir, "pair", "params_*.json"))):
        d = json.load(open(p))
        if name in (d.get("names") or []):
            return {"precision": precision_of(d.get("pair_cmd_tokens")), "source": {"pair_params": {"path": p, "sha256": sha256(p), "field": "pair_cmd_tokens"}}}
    return {"precision": precision_of(None), "source": {"pair_params": None, "reason": f"no train/pair/params_*.json names the run {name}"}}


def local_place(arm, seed, train_dir, logs, sw, rule=None):
    """where and on which GPU a mid4 (or local all9) run was trained: the two-seed process records its GPU in train/gpu_<run>.json (run_train_pair.sh), a one-GPU run in the chain log. token_gpu: the GPU that made its tokens"""
    name = f"{arm}_s{seed}"
    g = os.path.join(train_dir, f"gpu_{name}.json")
    if os.path.exists(g):
        d = json.load(open(g))
        pp = pair_precision(name, train_dir)
        return {"where": "local, one process with two seeds on two GPUs (run_train_pair.sh)", "gpu_name": d.get("name"), "gpu_index": d.get("gpu_index"), "cuda_device": d.get("cuda_device"), "driver_version": d.get("driver_version"),
                "torch": sw.get("torch"), "torchvision": sw.get("torchvision"), "cuda_of_the_torch_build": sw.get("cuda_of_the_torch_build"), "python": sw.get("python"),
                "precision": pp["precision"], "precision_source": pp["source"],
                "token_gpu": pair_token_gpu(name, train_dir, rule),
                "source": {"gpu_record": {"path": g, "sha256": sha256(g), "made_utc": d.get("made_utc")}, "software": "local_software"}}
    recs = parse_chain_log(logs.get("new"), "mid4")
    rec = recs.get((arm, seed)) or recs.get(("mid4", seed))
    if rec:
        src = {"chain_log": {"path": rec["log"], "line": rec["line"], "command_line": rec["command_line"], "start_utc": rec["utc"]}}
        return {"where": "local, one process on one GPU (run_train.sh)", "gpu_name": rec["gpu_name"], "gpu_index": rec["gpu_index"], "cuda_device": "cuda:0 (CUDA_VISIBLE_DEVICES=%d)" % rec["gpu_index"], "driver_version": None,
                "torch": sw.get("torch"), "torchvision": sw.get("torchvision"), "cuda_of_the_torch_build": sw.get("cuda_of_the_torch_build"), "python": sw.get("python"),
                "precision": rec.get("precision"), "precision_source": src,
                "token_gpu": token_gpu(rec.get("devices"), {"cuda:0": rec}, rule, src, rec.get("token_devices")),
                "source": {**src, "software": "local_software"}}
    return None


def colab_place(seed, l4_dir, rule=None):
    """an all9 run trained on a Colab L4 session: the VM's own record at the end (l4/evidence/all9_s<seed>/evidence.json, vm_evidence.py), else the lines the VM printed at its start (l4/exec_<id>.log:
    'deps ok <torch> <torchvision> <GPU> <hub>', python, nvidia-smi); the run id is in the driver log. None when neither exists. token_gpu: the --devices argument of the 'training command:' line of the driver log (the VM has
    one GPU, cuda:0)"""
    run = f"all9_s{seed}"
    drv = os.path.join(l4_dir, f"driver_{run}.log")
    if not os.path.exists(drv):
        return None
    txt = open(drv, errors="replace").read()
    ids = re.findall(rf"run (\d{{8}}T\d{{6}}Z): {run} on (ml-[\w-]+)", txt)
    if not ids:
        return None
    rid, session = ids[-1]
    out = {"where": f"Colab L4 session {session} (tools/colab/mlongerl4/driver.sh)", "gpu_name": None, "gpu_index": None, "driver_version": None, "torch": None, "torchvision": None, "cuda_of_the_torch_build": None, "python": None,
           "source": {"driver_log": {"path": drv, "sha256": sha256(drv)}, "run_id": rid}}
    ev = os.path.join(l4_dir, "evidence", run, "evidence.json")
    exe = os.path.join(l4_dir, f"exec_{rid}.log")
    if os.path.exists(ev):
        d = json.load(open(ev))
        gpu = [x.strip() for x in str(d.get("gpu", "")).split(",")]
        tc = str(d.get("torch_cuda_cudnn", "")).split()
        pk = d.get("packages") or {}
        out.update({"gpu_name": gpu[0] or None, "driver_version": gpu[1] if len(gpu) > 1 else None, "torch": pk.get("torch") or (tc[0] if tc else None), "torchvision": pk.get("torchvision"),
                    "cuda_of_the_torch_build": (tc[1] if len(tc) > 1 else None) or cuda_of_version(pk.get("torch") or (tc[0] if tc else None)), "cudnn": tc[2] if len(tc) > 2 else None, "python": d.get("python"), "os": d.get("os"), "ram": d.get("ram"), "cpu": d.get("cpu"), "nvidia_smi_header": d.get("nvidia_smi_header")})
        out["source"]["vm_evidence"] = {"path": ev, "sha256": sha256(ev), "made_utc": d.get("made_utc")}
    elif os.path.exists(exe):
        t = open(exe, errors="replace").read()
        m = re.search(r"deps ok (\S+) (\S+) (.+?) (\S+)\s*$", t, re.M)
        if m:
            out.update({"torch": m.group(1), "torchvision": m.group(2), "gpu_name": m.group(3)})
            out["cuda_of_the_torch_build"] = cuda_of_version(m.group(1))
        pyv = re.search(r"Python (\d+\.\d+\.\d+)", t)
        out["python"] = pyv.group(1) if pyv else None
        out["source"]["vm_log"] = {"path": exe, "sha256": sha256(exe), "lines": "the 'deps ok' line and the python --version line that vm_run.py printed"}
    else:
        out["source"]["missing"] = f"neither {ev} nor {exe}"
    fm = os.path.join(os.path.dirname(l4_dir), "train", "check", f"l4_manifest_{run}.json")
    if os.path.exists(fm):
        out["source"]["results_from_the_vm"] = {"path": fm, "sha256": sha256(fm)}
    cmds = [(n, l) for n, l in enumerate(txt.splitlines(), 1) if "training command:" in l]
    n_cmd, cmd = cmds[-1] if cmds else (None, "")
    out["token_gpu"] = token_gpu(option_of(cmd, "--devices"), ({"cuda:0": {"gpu_name": out["gpu_name"], "gpu_index": None}} if out["gpu_name"] else {}), rule,
                                 {"driver_log": {"path": drv, "sha256": sha256(drv), "command_line": n_cmd, "n_command_lines": len(cmds)}, "note": "cuda:0 is the first GPU of the VM. Its name is gpu_name of this place."}, option_of(cmd, "--token_devices"))
    out["precision"] = precision_of(cmd)
    out["precision_source"] = {"driver_log": {"path": drv, "sha256": sha256(drv), "command_line": n_cmd}}
    return out


def _predictor_tokens(text):
    """the tokens of the part of a log line that starts at 'python <path>predictor_long.py' or 'predictor_multi.py'; [] when the line has none"""
    m = re.search(r"python (\S*predictor_(?:long|multi)\.py)(.*)$", text or "")
    return ([m.group(1)] + m.group(2).split()) if m else []


def _readme_trained_on(readme, label):
    """the 'Trained on' cell and the line of the row of the table of the arms whose first cell is `label` (results/cloth_sim_exp/README.md: Model | Training episodes | Seed | Trained on | Model dir), None when it is not there"""
    if not readme or not os.path.exists(readme):
        return None
    for n, line in enumerate(open(readme, errors="replace"), 1):
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        if line.startswith("|") and len(c) >= 5 and c[0] == label:
            return {"path": readme, "line": n, "sha256": sha256(readme), "label": label, "trained_on": c[3]}
    return None


def _first_version_colab(job, base, sw):
    """seed 0 of an arm: a Colab L4 job. runs/cloth_size/<job>/vm_job.log has the line 'deps ok <torch> <GPU> <hub>', the line 'code <commit>' and the command line of predictor_long.py; gpu.txt names the GPU of the session"""
    vm = os.path.join(base, job, "vm_job.log")
    if not os.path.exists(vm):
        return None
    lines = open(vm, errors="replace").read().splitlines()
    dn, dm_ = next(((n, re.search(r"deps ok (\S+) (.+?) (\S+)\s*$", t)) for n, t in enumerate(lines, 1) if t.startswith("deps ok")), (None, None))
    cn, ct = next(((n, t) for n, t in enumerate(lines, 1) if "python repro/colab/predictor_long.py" in t), (None, ""))
    kn, kt = next(((n, t) for n, t in enumerate(lines, 1) if t.startswith("code ")), (None, ""))
    toks = _predictor_tokens(ct)
    gt = os.path.join(base, job, "gpu.txt")
    src = {"vm_job_log": {"path": vm, "sha256": sha256(vm), "deps_line": dn, "command_line": cn, "code_line": kn}}
    if os.path.exists(gt):
        src["gpu_txt"] = {"path": gt, "sha256": sha256(gt), "text": open(gt).read().strip()}
    return {"job": job, "where": "Colab L4 session (tools/colab/clothsize/driver.sh)", "script": os.path.basename(toks[0]) if toks else None, "gpu_name": dm_.group(2) if dm_ else None, "gpu_index": None, "cuda_device": "cuda:0",
            "torch": dm_.group(1) if dm_ else None, "torch_source": "the 'deps ok' line of the VM (vm_job.log)", "code_commit": (kt.split(None, 1) + [None])[1] if kt else None, "precision": precision_of(toks),
            "precision_source": {"vm_job_log": src["vm_job_log"]}, "source": src}


def _first_version_local_single(arm, seed, job, base, tools, readme, sw):
    """ind only, seeds 1 and 2: a local run of local_run.sh. driver.log has 'on local GPU <n> (<name>), code <commit>' and the command line (a1). A driver.log without those lines (a2 holds the last lines of the run only) gives
    no GPU and no command: the GPU is then the cell of the README table (a document, named as such) and the precision comes from the launcher, which takes the options of pred_common in jobs.json"""
    dl = os.path.join(base, job, "driver.log")
    lines = open(dl, errors="replace").read().splitlines() if os.path.exists(dl) else []
    gn, gm = next(((n, re.search(r"\] (\S+) on local GPU (\d+) \((.+?)\), code (\w+)", t)) for n, t in enumerate(lines, 1) if "on local GPU" in t), (None, None))
    cn, ct = next(((n, t) for n, t in enumerate(lines, 1) if "python repro/colab/predictor_long.py" in t), (None, ""))
    toks = _predictor_tokens(ct)
    place = {"job": job, "where": "local, one process on one GPU (tools/colab/clothsize/local_run.sh)", "script": os.path.basename(toks[0]) if toks else "predictor_long.py (the launcher's script)", "torch": sw.get("torch"),
             "torch_source": "the files of the local environment (training_place.local_software): the run did not record it", "source": {}}
    if gm:
        place.update({"gpu_name": gm.group(3), "gpu_index": int(gm.group(2)), "cuda_device": f"cuda:0 (CUDA_VISIBLE_DEVICES={gm.group(2)})", "code_commit": gm.group(4), "precision": precision_of(toks),
                      "precision_source": {"driver_log": {"path": dl, "sha256": sha256(dl), "command_line": cn}}})
        place["source"]["driver_log"] = {"path": dl, "sha256": sha256(dl), "gpu_line": gn, "command_line": cn}
        return place
    place.update({"gpu_name": None, "gpu_index": None, "cuda_device": None, "reason": f"{dl} has no 'on local GPU' line (it holds the last lines of the run), and no other record names the GPU"})
    doc = _readme_trained_on(readme, f"ind only (s{seed})") if arm == "ind_only" else None
    if doc:
        place["gpu_name_document"] = doc["trained_on"]
        place["source"]["readme_table"] = doc
    jj, sh = os.path.join(tools, "jobs.json"), os.path.join(tools, "local_run.sh")
    if os.path.exists(jj) and os.path.exists(sh) and "pred_common" in open(sh, errors="replace").read():
        common = json.load(open(jj)).get("pred_common", "")
        place["precision"] = precision_of(common)
        place["precision_source"] = {"jobs_json": {"path": jj, "sha256": sha256(jj), "field": "pred_common"}, "launcher": {"path": sh, "sha256": sha256(sh), "note": "local_run.sh runs the options of pred_common (without --tokens_cpu)"},
                                     "note": "the run's own log holds no command: the options are those of the launcher, not a record of this run"}
    else:
        place["precision"] = precision_of(None)
        place["precision_source"] = {"reason": "no command in driver.log, and the launcher or jobs.json is not there"}
    return place


def _first_version_pair(arm, seed, job, base, tools, sw):
    """the mixed arms, seeds 1 and 2: one process with two seeds on two GPUs (local_multi.sh: --seeds 1,2 --devices cuda:0,cuda:1, and predictor_multi.py gives the k-th seed the k-th device). seeds.log names the job, the devices and
    the code; the options are those of the COMMON line of the launcher; <job>/out/train.log says where the tokens are. No record names the GPU of a device: the GPU is None with the reason."""
    sl, sh = os.path.join(base, "seeds.log"), os.path.join(tools, "local_multi.sh")
    jb = job[:-4] if job.endswith("_s12") else job
    lines = open(sl, errors="replace").read().splitlines() if os.path.exists(sl) else []
    ln, lm = next(((n, re.search(r"\] " + re.escape(jb) + r" seeds (\S+) \((.+?)\) on (\S+), code (\w+)", t)) for n, t in enumerate(lines, 1) if re.search(r"\] " + re.escape(jb) + r" seeds ", t)), (None, None))
    common = None
    if os.path.exists(sh):
        for n, t in enumerate(open(sh, errors="replace"), 1):
            m = re.match(r'\s*COMMON="(.*?)"', t)
            if m:
                common = (n, m.group(1))
    toks = common[1].split() if common else []
    seeds, devs = (option_of(common[1], "--seeds") or "").split(","), (option_of(common[1], "--devices") or "").split(",")
    dev = dict(zip(seeds, devs)).get(str(seed)) if common else None
    tl = os.path.join(base, job, "out", "train.log")
    tn = next((n for n, t in enumerate(open(tl, errors="replace"), 1) if re.search(r"tokens .* on cuda:0, .* on cuda:1", t)), None) if os.path.exists(tl) else None
    src = {}
    if lm:
        src["seeds_log"] = {"path": sl, "sha256": sha256(sl), "line": ln, "devices_in_the_log": lm.group(3)}
    if common:
        src["launcher"] = {"path": sh, "sha256": sha256(sh), "line": common[0], "option_line": "COMMON"}
    if tn:
        src["train_log"] = {"path": tl, "sha256": sha256(tl), "line": tn, "text": "tokens on cuda:0 and cuda:1"}
    return {"job": job, "where": "local, one process with two seeds on two GPUs (tools/colab/clothsize/local_multi.sh)", "script": "predictor_multi.py", "gpu_name": None, "gpu_index": None, "cuda_device": dev,
            "reason": "the logs name the devices cuda:0 and cuda:1 only (seed 1 on cuda:0, seed 2 on cuda:1: the k-th seed of --seeds takes the k-th device of --devices), no record names the GPU of a device",
            "torch": sw.get("torch"), "torch_source": "the files of the local environment (training_place.local_software): the run did not record it", "code_commit": lm.group(4) if lm else None,
            "precision": precision_of(toks), "precision_source": {"launcher": src.get("launcher")} if common else {"reason": "local_multi.sh has no COMMON line"}, "source": src}


def first_version_arms(base=FIRST_VERSION_DIR, tools=CLOTHSIZE_TOOLS, readme=CLOTH_SIM_README, sw=None):
    """the places of the runs of the four first-version arms (ind_only, ind_a026, ind_a248, ref = ind + a026 + a248) per seed, read from the logs of runs/cloth_size: seed 0 of every arm a Colab L4 job (a0, b, c, d), ind only seeds 1 and 2
    local runs of local_run.sh (a1, a2), the mixed arms' seeds 1 and 2 one local process with two seeds (b_s12, c_s12, d_s12). Each place says where, the GPU (None and the reason when no record names it), the device, the script, the torch
    (the VM's line for Colab, the local environment's files for local runs, which did not record it), the code commit, the precision (TF32, bf16 autocast) and its source. {arm: {seed: place}}, None without the folder"""
    if not base or not os.path.isdir(base):
        return None
    sw = sw or {}
    out = {}
    for arm, seeds in FIRST_VERSION_JOBS.items():
        out[arm] = {}
        for seed, job in seeds.items():
            if seed == 0:
                p = _first_version_colab(job, base, sw)
            elif arm == "ind_only":
                p = _first_version_local_single(arm, seed, job, base, tools, readme, sw)
            else:
                p = _first_version_pair(arm, seed, job, base, tools, sw)
            out[arm][seed] = p if p is not None else {"job": job, "where": None, "gpu_name": None, "reason": f"no log of the job {job} in {base}", "precision": precision_of(None)}
    return out


def per_seed_gpus(places):
    """per seed 0-3: the GPU of the training and the GPU that made the tokens of the new mid4 run and of the original 15-epoch run side by side (names from training_place, None where no record names one), whether the GPU kinds
    differ, and the marks that the VL3 values of the seed have: "GPU kind differs (<GPU of the new run>)" and "the GPU that made the tokens differs (<GPU of the new run>)". A kind is the GPU name. A difference that
    cannot be decided (a name is missing) gives no mark and is listed in undecided."""
    out = {}
    for s in SEEDS["mid4"]:
        run = (places["runs"].get(f"mid4_s{s}") or {})
        orig = (places["original_checkpoints"].get(s) or {})
        nt, nk = run.get("gpu_name"), (run.get("token_gpu") or {}).get("gpu_name")
        ot, ok = orig.get("gpu_name"), (orig.get("token_gpu") or {}).get("gpu_name")
        e = {"new_run": f"mid4_s{s}", "new_run_trained_on": nt, "new_run_tokens_made_on": nk, "original_trained_on": ot, "original_tokens_made_on": ok,
             "training_gpu_kind_differs": (None if nt is None or ot is None else bool(nt != ot)), "token_gpu_kind_differs": (None if nk is None or ok is None else bool(nk != ok))}
        e["marks"] = ([f"GPU kind differs ({short_gpu(nt)})"] if e["training_gpu_kind_differs"] else []) + ([f"the GPU that made the tokens differs ({short_gpu(nk)})"] if e["token_gpu_kind_differs"] else [])
        e["undecided"] = [k for k in ("training_gpu_kind_differs", "token_gpu_kind_differs") if e[k] is None]
        e["sources"] = {"new_run_trained_on": f"training_place.runs.mid4_s{s}.source", "new_run_tokens_made_on": f"training_place.runs.mid4_s{s}.token_gpu.source",
                        "original_trained_on": f"training_place.original_checkpoints.{s}.source", "original_tokens_made_on": f"training_place.original_checkpoints.{s}.token_gpu.source"}
        out[s] = e
    return out


def training_places(train_dir, l4_dir=L4_DIR, logs=None, first_version_dir=FIRST_VERSION_DIR):
    """{run: place} for mid4_s0..3 and all9_s1, all9_s2 (Engineer's row 7), the places of the original 15-epoch checkpoints {seed: place} (the chain logs of test B and Stage 1), the rule that says where the tokens are made
    (token_rule) and per seed the new run and the original side by side (per_seed). Every place has token_gpu: the GPU that made the tokens, from the --devices argument of the recorded command"""
    logs = dict(CHAIN_LOGS, **(logs or {}))
    sw = local_software()
    rule = token_rule_record()
    places = {}
    for arm, seeds in SEEDS.items():
        for s in seeds:
            name = f"{arm}_s{s}"
            p = colab_place(s, l4_dir, rule) if arm == "all9" else None
            if p is None:
                p = local_place(arm, s, train_dir, logs, sw, rule)
            places[name] = p if p is not None else {"where": None, "gpu_name": None, "reason": "no record of this run: neither a Colab driver log, train/gpu_<run>.json nor a chain log names its GPU", "precision": precision_of(None)}
    orig = {}
    for seed, key in ((0, "original_b"), (3, "original_b"), (1, "original_stage1"), (2, "original_stage1")):
        rec = parse_chain_log(logs.get(key), "mid4").get(("mid4", seed))
        if rec:
            src = {"chain_log": rec["log"], "line": rec["line"], "command_line": rec["command_line"], "start_utc": rec["utc"]}
            tsrc = {"chain_log": {"path": rec["log"], "line": rec["line"], "command_line": rec["command_line"], "start_utc": rec["utc"]}}
            orig[seed] = {"gpu_name": rec["gpu_name"], "gpu_index": rec["gpu_index"], "source": src, "precision": rec.get("precision"), "precision_source": tsrc, "token_gpu": token_gpu(rec.get("devices"), {"cuda:0": rec}, rule, tsrc, rec.get("token_devices"))}
        else:
            tg = token_gpu(None, {}, rule, {"chain_log": logs.get(key)})
            tg["reason"] = f"no record of this run in {logs.get(key)}"
            orig[seed] = {"gpu_name": None, "reason": f"no record in {logs.get(key)}", "precision": precision_of(None), "token_gpu": tg}
    out = {"runs": places, "original_checkpoints": orig, "local_software": sw, "token_rule": rule, "precision_rule": precision_rule_record(),
           "first_version_arms": first_version_arms(first_version_dir, sw=sw)}
    out["per_seed"] = per_seed_gpus(out)
    return out


def vl4_records(out_dir):
    """every values/vl4*.json -> {GPU name of its control part: summary}; the VL4 record of each evaluation GPU"""
    rec = {}
    for p in sorted(glob.glob(os.path.join(out_dir, "values", "vl4*.json"))):
        d = json.load(open(p))
        names = [x.get("gpu_name") for x in d.get("parts", [])]
        rec[names[0] if names else p] = {"path": p, "sha256": sha256(p), "pass": d.get("pass"), "largest_abs_diff": d.get("largest_abs_diff_of_the_condition_measures"), "labels": len(d.get("labels", [])),
                                         "part": (d.get("parts") or [{}])[0].get("path"), "gpu_name": names[0] if names else None}
    return rec


def evaluation_info(data, ctrl_sets, info, vl4):
    """which GPU evaluated which part: every part of `data` and every control part with its GPU, the GPU of every run (one GPU per run), the control part and the VL4 record of every GPU in use"""
    ctrl_paths = {c["path"] for c in ctrl_sets}
    parts = [{"kind": "control" if p.path in ctrl_paths else "run", "path": p.path, "sha256": p.sha256, "gpu_name": p.gpu, "labels": len(p.labels)} for p in data.parts]
    have = {x["path"] for x in parts}
    for c in ctrl_sets:
        if c["path"] not in have:
            parts.append({"kind": "control", "path": c["path"], "sha256": c["sha256"], "gpu_name": c["gpu_name"], "labels": c["labels"]})
    by_run = {}
    for lab, i in info.items():
        if i["arm"] in ("mid4L", "all9"):
            by_run.setdefault(i["run"], set()).add(i.get("gpu_name"))
    runs = {r: {"gpu_name": (sorted(g, key=str)[0] if len(g) == 1 else None), "gpus": sorted(g, key=str), "one_gpu": bool(len(g) == 1)} for r, g in sorted(by_run.items())}
    gpus = sorted({g for r in runs.values() for g in r["gpus"] if g}, key=str)
    ctrl_gpus = sorted({c["gpu_name"] for c in ctrl_sets if c["gpu_name"]}, key=str)
    per_gpu = {g: {"runs": [r for r, v in runs.items() if g in v["gpus"]], "control_part": next((c["path"] for c in ctrl_sets if c["gpu_name"] == g), None), "vl4": vl4.get(g)} for g in gpus}
    return {"parts": parts, "runs": runs, "gpus_in_use": gpus, "control_gpus": ctrl_gpus, "per_gpu": per_gpu, "gpus_without_control_part": [g for g in gpus if g not in ctrl_gpus],
            "gpus_without_vl4_record": [g for g in gpus if g not in vl4]}



# ------------------------------------------------------------------ main analysis ------------------------------------------------------------------
def analyze(parts_new, out_dir, train_dir, allow_partial=False, figures=True, ref_parts=None, stage2_json=None, b_json=None, l4_dir=None, chain_logs=None):
    t0 = time.time()
    old = json.load(open(f"{ROOT}/results/cloth_sim_exp/results_seeds.json"))
    ref = DS.reference_numbers(old)
    data_ref = L.Data(ref_parts or STAGE_PARTS)
    run_paths, ctrl_paths = split_parts(parts_new)
    ctrl_paths = sorted(ctrl_paths)
    primary = [p for p in ctrl_paths if os.path.basename(p) == "part_ctrl.npz"] or ctrl_paths[:1]   # stays in `data`: the labels and columns of analyze_longer.py
    extra_ctrl = [p for p in ctrl_paths if p not in primary]                                         # the control part of another GPU: its own Data (the same labels cannot be in one Data)
    data = L.Data(run_paths + primary)
    W = {s: (L.weights(len(data_ref.reference_part(s).arr(s, "px/real")), L.B_RATIO, s), L.weights(len(data_ref.reference_part(s).arr(s, "px/real")), L.B_MEAN, s)) for s in data_ref.sizes}
    labels = sorted(data.label, key=lambda l: (data.label[l]["arm"], data.label[l]["seed"], data.label[l]["epoch"]))
    info = {lab: {**{k: data.label[lab][k] for k in ("run", "arm", "seed", "epoch")}, "gpu_name": data.label[lab]["part"].gpu} for lab in labels}
    draws = collect_l(data, labels, W)
    cols = {lab: label_cols(draws[lab], ref) for lab in labels}
    ctrl_sets = []   # the control parts: path, GPU name, columns of the control labels (the primary part's come from `cols`)
    for p in primary:
        part = next(x for x in data.parts if x.path == os.path.abspath(p))
        ctrl_sets.append({"path": part.path, "sha256": part.sha256, "gpu_name": part.gpu, "cols": {l: cols[l] for l in CTRL if l in cols}, "labels": len(part.labels)})
    for p in extra_ctrl:
        d_c = L.Data([p])
        labs_c = [l for l in CTRL if l in d_c.label]
        dr_c = collect_l(d_c, labs_c, W)
        ctrl_sets.append({"path": d_c.parts[0].path, "sha256": d_c.parts[0].sha256, "gpu_name": d_c.parts[0].gpu, "cols": {l: label_cols(dr_c[l], ref) for l in labs_c}, "labels": len(d_c.parts[0].labels)})
    vl4 = vl4_records(out_dir)
    places = training_places(train_dir, l4_dir or L4_DIR, chain_logs)
    # the arithmetic series: PD[kind][run][epoch][size]
    PR, P1, UR, UO = {}, {}, {}, {}
    for lab in labels:
        i = info[lab]
        if i["arm"] not in ("mid4L", "all9"):
            continue
        for size, d in draws[lab].items():
            PR.setdefault(i["run"], {}).setdefault(i["epoch"], {})[size] = d["P_roll"]
            P1.setdefault(i["run"], {}).setdefault(i["epoch"], {})[size] = d["P_1"]
            if size in U_SIZES:
                UR.setdefault(i["run"], {}).setdefault(i["epoch"], {})[size] = AB.u_of(d, ref, size, "roll")
                UO.setdefault(i["run"], {}).setdefault(i["epoch"], {})[size] = AB.u_of(d, ref, size, "one")
    runs = {arm: [f"{LABEL_TAG[arm]}_s{s}" for s in SEEDS[arm]] for arm in SEEDS}
    present = {arm: [r for r in runs[arm] if r in PR] for arm in runs}
    planned = {r: [e for e in EVAL_EPOCHS] for arm in runs for r in runs[arm]}
    missing_labels = [f"{r}_e{e}" for arm in runs for r in runs[arm] for e in planned[r] if r not in PR or e not in PR[r]]
    if missing_labels and not allow_partial:
        raise SystemExit(f"labels missing ({len(missing_labels)}): {missing_labels[:8]} ... (--allow_partial gives the values of what exists)")
    doc = {"script": os.path.relpath(os.path.abspath(__file__), ROOT), "script_sha256": sha256(os.path.abspath(__file__)), "partial": bool(missing_labels), "missing_labels": missing_labels,
           "config": {"b_ratio": L.B_RATIO, "b_mean": L.B_MEAN, "boot_seed": L.BOOT_SEED, "windows": {k: v for k, v in WINDOWS.items()}, "eval_epochs": EVAL_EPOCHS, "bounds": list(BOUNDS), "r_thresholds": {"true_at_most": R_TRUE, "false_at_least": R_FALSE},
                      "trained_sizes_mid4": MID4, "trained_sizes_all9": SIZES, "seeds": SEEDS, "thresholds_classes": {"third": AB.THIRD, "two_thirds": AB.TWO_THIRDS}},
           "inputs": {"parts": [{"path": p.path, "sha256": p.sha256, "gpu_name": p.gpu, "labels": p.labels} for p in data.parts],
                      "reference_parts": [{"path": p.path, "sha256": p.sha256, "gpu_name": p.gpu} for p in data_ref.parts], "results_seeds_json": f"{ROOT}/results/cloth_sim_exp/results_seeds.json"},
           "labels": info, "columns": cols}
    doc["evaluation"] = evaluation_info(data, ctrl_sets, info, vl4)
    doc["training_place"] = places
    # ---- mid4 and all9: the arithmetic of design 7 and 9.2
    doc["mid4"] = {"P_roll": arm_arithmetic(PR, runs["mid4"], MID4, 3, "mid4: D, dP of P_roll (four trained sizes)"), "P_1": arm_arithmetic(P1, runs["mid4"], MID4, 3, "mid4: one-step counterparts D_1, dP_1 (P_1)")}
    doc["all9"] = {"P_roll": arm_arithmetic(PR, runs["all9"], SIZES, 2, "all9: D9, dP9 of P_roll (nine trained sizes)"), "P_1": arm_arithmetic(P1, runs["all9"], SIZES, 2, "all9: one-step counterparts (P_1)")}
    # small-side swings: |u_law(e) - u_law(e-1)| of 0.26 and 0.40, mean over runs and the epochs of a window (point values)
    sw = {}
    for tag, UD in (("rollout", UR), ("one_step", UO)):
        sw[tag] = {}
        for size in ("a026", "a040"):
            sw[tag][size] = {}
            for w, eps in WINDOWS.items():
                v = [abs(UD[r][e][size][0] - UD[r][e - 1][size][0]) for r in runs["mid4"] for e in eps if r in UD and e in UD[r] and e - 1 in UD[r] and size in UD[r][e] and size in UD[r][e - 1]]
                sw[tag][size][w] = {"mean_abs_neighbour_difference": mean_or_none(v), "n": len(v)}
    doc["mid4"]["small_side_swings"] = sw
    # H-L0
    h1, h2 = doc["mid4"]["P_roll"]["hypothesis_D"], doc["mid4"]["P_roll"]["hypothesis_F"]
    known = all(h["condition_true"] is not None for h in (h1, h2))
    doc["mid4"]["hypothesis_H_L0"] = {"condition_true": bool(h1["condition_false"] and h2["condition_false"]) if known else None, "condition_false": bool(h1["condition_true"] or h2["condition_true"]) if known else None,
                                      "from": ["hypothesis_D (H-L1)", "hypothesis_F (H-L2)"]}
    # ---- H-L3 and the classes at epochs 29 and 30 (seeds 0-3)
    ul = [l for l in labels if info[l]["arm"] == "mid4L" and info[l]["epoch"] in (29, 30)]
    u30 = [l for l in ul if info[l]["epoch"] == 30]
    h3 = {"run_checkpoints": ul, "complete": bool(len(ul) == 8), "size_classes": {}, "e1_classes": {}}
    for size in U_SIZES:
        h3["size_classes"][size] = {}
        for meas, key in (("P_roll", "u_law_roll"), ("P_1", "u_law_one")):
            c = AB.classify3([cols[l][size][key]["value"] for l in ul], [cols[l][size][key] for l in u30], ("kept", "partial", "clamped"))
            h3["size_classes"][size][meas] = {**c, "values": {l: cols[l][size][key]["value"] for l in ul}, "epoch30_intervals": {l: [cols[l][size][key]["lo"], cols[l][size][key]["hi"]] for l in u30}}
    for size in AB.E1_SIZES:
        if all(size in cols[l] and "v" in cols[l][size] for l in ul):
            c = AB.classify3([cols[l][size]["v"]["value"] for l in ul], [cols[l][size]["v"] for l in u30], ("in-range", "partial", "degraded"))
            h3["e1_classes"][size] = {**c, "values": {l: cols[l][size]["v"]["value"] for l in ul}, "epoch30_intervals": {l: [cols[l][size]["v"]["lo"], cols[l][size]["v"]["hi"]] for l in u30}}
    if ul:
        rc, oc = h3["size_classes"]["a248"]["P_roll"]["class"], h3["size_classes"]["a248"]["P_1"]["class"]
        h3["H_L3"] = {"2.48_P_roll_class": rc, "2.48_P_1_class": oc, "complete": h3["complete"],
                      "condition_true": bool(h3["complete"] and rc == "partial" and oc == "kept") if h3["complete"] else None,
                      "condition_false": bool(h3["complete"] and (rc in ("kept", "clamped") or oc in ("partial", "clamped"))) if h3["complete"] else None}
    doc["mid4"]["H_L3_and_classes"] = h3
    # ---- VL5: the values of VB1 at the trained sizes (never a reason to leave a run-checkpoint out)
    vl5 = {}
    for lab in labels:
        i = info[lab]
        if i["arm"] == "mid4L":
            vl5[lab] = AB.vb1_row(draws[lab], ref)
        elif i["arm"] == "all9":
            row, ok = {}, True
            for s in SIZES:
                d = draws[lab][s]
                e1, p1, pr = float(d["E1"][0]), float(d["P_1"][0]), float(d["P_roll"][0])
                r = {"E1": e1, "E1_max": ref["v4_thresholds"].get(s), "E1_ok": (None if s not in ref["v4_thresholds"] else bool(e1 <= ref["v4_thresholds"][s])), "P_1": p1, "P_1_ok": bool(AB.VB1_BOUNDS["P_1"][0] <= p1 <= AB.VB1_BOUNDS["P_1"][1]),
                     "P_roll": pr, "P_roll_ok": bool(AB.VB1_BOUNDS["P_roll"][0] <= pr <= AB.VB1_BOUNDS["P_roll"][1])}
                r["pass"] = bool(r["P_1_ok"] and r["P_roll_ok"] and r["E1_ok"] is not False)
                ok &= r["pass"]
                row[s] = r
            row["pass"] = bool(ok)
            vl5[lab] = row
    doc["checks"] = {"VL5_trained_sizes": {"note": "values of test B's VB1 at the trained sizes; no run-checkpoint is left out", "rows": vl5,
                                           "n_pass": int(sum(1 for r in vl5.values() if r["pass"])), "n_rows": len(vl5)}}
    # ---- rerun control (VL3) and VL4
    doc["rerun_control"] = rerun_control(cols, info, train_dir, b_json or f"{ROOT}/results/lab/cloth_mid4_seeds03/values/b.json", ctrl_sets=ctrl_sets, places=places)
    vl4p = f"{out_dir}/values/vl4.json"
    doc["checks"]["VL4_evaluation_gpu"] = ({"path": vl4p, "sha256": sha256(vl4p), "pass": json.load(open(vl4p)).get("pass"), "largest_abs_diff": json.load(open(vl4p)).get("largest_abs_diff_of_the_condition_measures")} if os.path.exists(vl4p) else {"missing": vl4p})
    doc["checks"]["VL4_evaluation_gpus"] = {"note": "the VL4 record of every evaluation GPU (values/vl4.json: GPU 0, values/vl4_gpu1.json: GPU 1), by the GPU name of its control part", "records": vl4,
                                            "gpus_in_use": doc["evaluation"]["gpus_in_use"], "gpus_without_vl4_record": doc["evaluation"]["gpus_without_vl4_record"]}
    vl2p = f"{out_dir}/values/vl2.json"
    doc["checks"]["VL2_milestone_neutrality"] = ({"path": vl2p, "sha256": sha256(vl2p), "pass": json.load(open(vl2p)).get("pass"), "checks": json.load(open(vl2p)).get("checks")} if os.path.exists(vl2p) else {"missing": vl2p})
    doc["checks"]["VL1_initial_state"], doc["training"] = vl1_and_training(train_dir)
    doc["checks"]["VL6_completeness"] = completeness(data, info, train_dir, runs, planned)
    # ---- all9: reference values, untrained gap, episode-count gap
    doc["all9_reference"] = all9_reference(cols, info, train_dir, runs)
    doc["gaps"] = gaps(cols, info, train_dir, runs, doc["all9_reference"], stage2_json or f"{MS}/values/stage2.json", places=places)
    # ---- Real, Enc->Dec and copy rows
    doc["rows"] = reference_rows(data_ref, W, ref)
    doc = AM.clean(doc)
    os.makedirs(os.path.join(out_dir, "values"), exist_ok=True)
    out = os.path.join(out_dir, "values", "longer.json")
    with open(out + ".tmp", "w") as f:
        json.dump(doc, f, indent=1, allow_nan=False)
    os.replace(out + ".tmp", out)
    with open(os.path.join(out_dir, "values", "longer_run.json"), "w") as f:
        json.dump({"made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "elapsed_s": round(time.time() - t0, 1), "values_json": out, "values_json_sha256": sha256(out), "script_sha256": doc["script_sha256"],
                   "partial": doc["partial"], "missing_labels": len(missing_labels)}, f, indent=1)
    with open(os.path.join(out_dir, "tables_longer.md"), "w") as f:
        f.write(tables(doc))
    if figures:
        try:
            make_figures(doc, os.path.join(out_dir, "figures"))
        except Exception as e:  # the values are the product; a figure that cannot be drawn is reported
            print(f"figures not made: {e!r}", file=sys.stderr)
    return doc


# ------------------------------------------------------------------ pieces ------------------------------------------------------------------
def rerun_control(cols, info, train_dir, b_json, ctrl_sets=None, places=None):
    """VL3: the retrained epochs 10, 14, 15 against the original checkpoints: weights sha256, and P_roll, P_1, u_law differences. same_gpu: new label minus the control label of the control part of the GPU that
    EVALUATED the new label (ctrl_sets: part_ctrl.npz for GPU 0, part_ctrl_gpu1.npz for GPU 1; without ctrl_sets the control labels of `cols`, as analyze_longer.py); stored: new label minus the stored value of the original
    (RTX 3090 in b.json / stage2.json). Every cell says on which GPU the new label was evaluated, on which GPU its control part, where the new run was trained and where the original checkpoint (places), on which GPU
    the tokens of the new run and of the original were made, the marks of the seed (places["per_seed"]) and the tensor comparison of the two training states (weights.tensors: compared, equal, different). With places the block
    rerun_noise says which seeds went in, with their same-GPU differences, and which were left out (rerun_noise())."""
    b = json.load(open(b_json)) if os.path.exists(b_json) else None
    ctrl_by_gpu = {}
    for c in (ctrl_sets or []):
        ctrl_by_gpu.setdefault(c["gpu_name"], c)
    out = {"note": "same_gpu: new label minus the control label (original checkpoint evaluated again) of the control part of the GPU that evaluated the new label; stored: new label minus the stored value of the original (RTX 3090 in b.json / stage2.json)", "cells": {}}
    out["tensor_comparison"] = {"compared": "the tensors of the predictor, action_encoder and proprio_encoder of the two training states, one by one (cells[*].weights.tensors)",
                                "equal_means": "Two tensors are equal when their largest absolute difference is 0 (double precision). n_tensors_bit_identical counts the tensors whose raw bytes are equal.",
                                "file_sha256": "Written in the cell (original_sha256, retrained_sha256, sha256_equal). No rule uses it. The save format of torch contains the file name, so the files of equal tensors can differ."}
    for seed in range(4):
        for ep in (10, 14, 15):
            new = f"mid4L_s{seed}_e{ep}"
            if new not in cols:
                continue
            cell = {"weights": None, "same_gpu": None, "stored": None}
            gname = (info.get(new) or {}).get("gpu_name")
            cset = ctrl_by_gpu.get(gname) if ctrl_sets is not None else None
            ccols = cset["cols"] if cset is not None else (cols if ctrl_sets is None else {})
            cell["evaluation_gpu"] = gname
            cell["control_gpu"] = cset["gpu_name"] if cset is not None else (gname if ctrl_sets is None else None)
            cell["control_part"] = {"path": cset["path"], "sha256": cset["sha256"]} if cset is not None else None
            if places:
                cell["new_run_trained_on"] = (places["runs"].get(f"mid4_s{seed}") or {}).get("gpu_name")
                cell["original_trained_on"] = (places["original_checkpoints"].get(seed) or {}).get("gpu_name")
                ps = (places.get("per_seed") or {}).get(seed)
                if ps:
                    cell["new_run_tokens_made_on"], cell["original_tokens_made_on"], cell["marks"] = ps["new_run_tokens_made_on"], ps["original_tokens_made_on"], list(ps["marks"])
            op, np_ = ORIG_STATE.get((seed, ep)), os.path.join(train_dir, "out", f"train_cloth_sim_h1f5_mid4_s{seed}_ep{ep}.pt")
            if not (op and os.path.exists(op) and os.path.exists(np_)):
                cell["weights_missing_reason"] = (f"no original training state of seed {seed} at epoch {ep} (ORIG_STATE lists the epochs {sorted(e_ for (s_, e_) in ORIG_STATE if s_ == seed)})" if not op
                                                  else f"a training state file is missing: {op if not os.path.exists(op) else np_}")
            if op and os.path.exists(op) and os.path.exists(np_):
                cell["weights"] = {"original": op, "original_sha256": sha256(op), "retrained": np_, "retrained_sha256": sha256(np_)}
                cell["weights"]["sha256_equal"] = bool(cell["weights"]["original_sha256"] == cell["weights"]["retrained_sha256"])
                tc = weight_comparison(op, np_)
                cell["weights"]["max_abs_tensor_difference"] = None if tc is None else tc["max_abs_difference"]
                cell["weights"]["tensors"] = tc
            def diffs(other):
                d = {}
                for meas, sizes in (("P_roll", SIZES), ("P_1", SIZES), ("u_law_roll", U_SIZES), ("u_law_one", U_SIZES)):
                    v = [(s, cols[new][s][meas]["value"] - other[s][meas]["value"]) for s in sizes if s in cols[new] and meas in cols[new][s] and s in other and meas in other[s]]
                    if v:
                        a = [abs(x) for _, x in v]
                        d[meas] = {"max_abs": max(a), "mean_abs": float(np.mean(a)), "worst_size": v[int(np.argmax(a))][0], "by_size": {s: x for s, x in v}, "n_sizes": len(v)}
                # D of the four trained sizes
                if all(s in cols[new] and s in other for s in MID4):
                    d["D_roll"] = {"new": float(np.mean([abs(cols[new][s]["P_roll"]["value"] - 1) for s in MID4])), "other": float(np.mean([abs(other[s]["P_roll"]["value"] - 1) for s in MID4]))}
                    d["D_roll"]["difference"] = d["D_roll"]["new"] - d["D_roll"]["other"]
                return d
            ctrl = f"mid4_s{seed}_e{ep}"
            if ctrl in ccols:
                cell["same_gpu"] = {"label": ctrl, **diffs(ccols[ctrl])}
            elif ctrl_sets is not None:
                cell["same_gpu_missing_reason"] = (f"no control part was evaluated on {gname}" if cset is None else f"the label {ctrl} is not in {cset['path']}")
            if b:
                st = b["columns"].get(ctrl) or b["reference_columns"].get(ctrl)
                if st:
                    cell["stored"] = {"label": ctrl, **diffs(st)}
            out["cells"][f"s{seed}_e{ep}"] = cell
    if places and places.get("per_seed"):
        out["rerun_noise"] = rerun_noise(out["cells"], places["per_seed"])
    return out


RERUN_NOISE_RULE = ("The rerun noise is the difference between a retrained run and its original when the conditions are the original's. A seed goes in when its new run was trained on the same GPU kind as the original and its tokens were made on the same GPU kind. "
                    "When the training GPU kind is the same and the GPU that made the tokens is of another kind, the seed goes in if every tensor of every compared checkpoint equals the original's. Equal means a largest absolute difference of 0. "
                    "Tensors are counted, and file bytes are not used. A seed whose training GPU kind differs from the original's is left out. "
                    "The values are the differences on the same evaluation GPU (the control part of that GPU). A run-checkpoint without a control label has none.")
NOISE_MEASURES = ("P_roll", "P_1", "u_law_roll", "u_law_one")


def _tensor_text(by_epoch):
    """'At epoch 10, 72 of 73 tensors differ (largest 0.245). At epoch 15, ...' from {epoch: {n_tensors_compared, n_tensors_equal, max_abs_difference}}"""
    return " ".join(f"At epoch {e}, {t['n_tensors_compared'] - t['n_tensors_equal']} of {t['n_tensors_compared']} tensors differ (largest {t['max_abs_difference']:.3g})." for e, t in sorted(by_epoch.items(), key=lambda kv: int(kv[0])) if t)


def rerun_noise(cells, per_seed):
    """VL3 rerun noise: which seeds went in (rule RERUN_NOISE_RULE, decided from per_seed and the tensor comparison of the cells, nothing assumed), the same-GPU differences of P_roll, P_1 and u_law of the run-checkpoints of those seeds, the summary
    (largest absolute difference, number of cells and values) and the seeds left out with the reason. cells = rerun_control["cells"], per_seed = training_place["per_seed"] (keys are seeds)"""
    seeds = sorted({int(k.split("_")[0][1:]) for k in cells})
    decisions, noise_cells = {}, {}
    for sd in seeds:
        mine = {k: c for k, c in cells.items() if int(k.split("_")[0][1:]) == sd}
        withw = {k: c for k, c in mine.items() if c.get("weights")}
        tens = {k.split("_e")[1]: c["weights"].get("tensors") for k, c in withw.items()}
        by_epoch = {e: ({"n_tensors_compared": t["n_tensors_compared"], "n_tensors_equal": t["n_tensors_equal"], "max_abs_difference": t["max_abs_difference"]} if t else None) for e, t in tens.items()}
        known = bool(tens) and all(t is not None for t in tens.values())
        all_equal = bool(known and all(t["all_tensors_equal"] for t in tens.values()))
        ps = per_seed.get(sd)
        d = {"seed": sd, "marks": list(ps["marks"]) if ps else [], "tensors_by_epoch": by_epoch, "all_tensors_equal": (all_equal if known else None)}
        if not ps or ps["undecided"]:
            d.update({"included": False, "reason": "The GPU of the training or of the tokens of the new run or of the original is not in the records. Nothing is guessed."})
        elif ps["training_gpu_kind_differs"]:
            d.update({"included": False, "reason": f"The new run was trained on {short_gpu(ps['new_run_trained_on'])} and the original on {short_gpu(ps['original_trained_on'])}." + (f" {_tensor_text(by_epoch)}" if known else "")})
        elif ps["token_gpu_kind_differs"]:
            tk = f"The tokens were made on {short_gpu(ps['new_run_tokens_made_on'])} and the original's on {short_gpu(ps['original_tokens_made_on'])}."
            if not known:
                d.update({"included": False, "reason": tk + " The tensors were not compared."})
            elif all_equal:
                n_t = sum(t["n_tensors_compared"] for t in by_epoch.values())
                d.update({"included": True, "reason": tk + f" The compared checkpoints equal the original's in every tensor ({n_t} tensors at epochs {', '.join(sorted(by_epoch, key=int))}, largest absolute difference 0)."})
            else:
                d.update({"included": False, "reason": tk + f" {_tensor_text(by_epoch)}"})
        else:
            d.update({"included": True, "reason": f"The new run was trained and its tokens were made on {short_gpu(ps['new_run_trained_on'])}, the same GPU kind as the original."})
        decisions[str(sd)] = d
        if d["included"]:
            for k, c in withw.items():
                t = c["weights"]["tensors"]
                rec = {"seed": sd, "epoch": int(k.split("_e")[1]), "marks": list(c.get("marks") or []), "evaluation_gpu": c.get("evaluation_gpu"), "same_gpu": None,
                       "tensors": {"n_tensors_compared": t["n_tensors_compared"], "n_tensors_equal": t["n_tensors_equal"], "max_abs_difference": t["max_abs_difference"]} if t else None}
                sg = c.get("same_gpu")
                if sg:
                    rec["same_gpu_label"] = sg["label"]
                    rec["same_gpu"] = {m: {"max_abs": sg[m]["max_abs"], "mean_abs": sg[m]["mean_abs"], "worst_size": sg[m]["worst_size"], "n_values": sg[m]["n_sizes"]} for m in NOISE_MEASURES if m in sg}
                else:
                    rec["same_gpu_missing_reason"] = c.get("same_gpu_missing_reason")
                noise_cells[k] = rec
    with_vals = {k: r for k, r in noise_cells.items() if r["same_gpu"]}
    largest = {m: max((r["same_gpu"][m]["max_abs"] for r in with_vals.values() if m in r["same_gpu"]), default=None) for m in NOISE_MEASURES}
    cand = [(r["same_gpu"][m]["max_abs"], k, m, r["same_gpu"][m]["worst_size"]) for k, r in with_vals.items() for m in NOISE_MEASURES if m in r["same_gpu"]]
    all_max = max((c[0] for c in cand), default=None)
    top = max(cand) if cand and all_max > 0 else None   # where the largest difference is (None when it is 0)
    tl = [r["tensors"] for r in noise_cells.values() if r["tensors"]]
    summary = {"n_cells": len(noise_cells), "n_cells_with_same_gpu_values": len(with_vals), "n_cells_without_same_gpu_values": len(noise_cells) - len(with_vals), "n_values": int(sum(v["n_values"] for r in with_vals.values() for v in r["same_gpu"].values())),
               "largest_abs_difference": {"all": all_max, **largest}, "largest_at": ({"cell": top[1], "measure": top[2], "size": top[3]} if top else None),
               "tensors": {"n_cells": len(tl), "n_tensors_compared": int(sum(t["n_tensors_compared"] for t in tl)), "n_tensors_equal": int(sum(t["n_tensors_equal"] for t in tl)), "max_abs_difference": (max(t["max_abs_difference"] for t in tl) if tl else None)}}
    return {"rule": RERUN_NOISE_RULE, "seeds_included": [sd for sd in seeds if decisions[str(sd)]["included"]], "seeds_left_out": {k: v["reason"] for k, v in decisions.items() if not v["included"]},
            "seed_decisions": decisions, "cells": noise_cells, "summary": summary}


def weight_comparison(pa, pb):
    """the tensors of the three trained modules (predictor, action_encoder, proprio_encoder) of two training states compared one by one (torch when it can be imported, else None): the number compared, equal (largest absolute difference 0 in
    double precision), different and bit-identical (equal raw bytes), the largest absolute difference over all of them (max_abs_difference, the value that weight_difference gave), per module, and the (up to) three most different tensors
    among those that differ.
    The file bytes (sha256) are not used. The save format of torch contains the file name, so the files of equal tensors can differ."""
    try:
        import torch
    except Exception:
        return None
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
            d = float((a.double() - b.double()).abs().max())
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


def weight_difference(pa, pb):
    """largest |difference| over the tensors of the three trained modules of two training states (torch when it can be imported, else None)"""
    c = weight_comparison(pa, pb)
    return None if c is None else c["max_abs_difference"]


def vl1_and_training(train_dir):
    """VL1 per run: the epoch-0 validation loss against the original run of the seed (relative <= 1e-4) from the log (and the watcher's summary); the step counts and the checkpoint check of every run"""
    vl1, tr = {}, {}
    for arm, seeds in SEEDS.items():
        for s in seeds:
            name = f"{arm}_s{s}"
            log = os.path.join(train_dir, "out", f"train_cloth_sim_h1f5_{arm}_s{s}.jsonl")
            recs = read_jsonl(log)
            e0 = [r for r in recs if r.get("epoch") == 0 and "val_z_visual_loss" in r]
            last = [r for r in recs if "steps_total" in r]
            v = e0[0]["val_z_visual_loss"] if e0 else None
            rel = None if v is None else abs(v - VL1_REF[s]) / VL1_REF[s]
            vl1[name] = {"log": log if os.path.exists(log) else None, "epoch0_val_z_visual_loss": v, "reference_original_run_of_the_seed": VL1_REF[s], "relative_difference": rel, "tolerance": 1e-4, "pass": (None if rel is None else bool(rel <= 1e-4))}
            wp = os.path.join(train_dir, f"vl_checks_{name}.json")
            if os.path.exists(wp):
                w = json.load(open(wp))
                vl1[name]["watcher_summary"] = {"path": wp, "sha256": sha256(wp), "vl1": w.get("vl1"), "validation_losses_epoch0": {k: w["validation_losses_epoch0"].get(k) for k in ("keys_compared", "largest_relative_difference", "all_within_tolerance")} if w.get("validation_losses_epoch0") else None}
            cp = os.path.join(train_dir, "check", f"run_{name}.json")
            tr[name] = {"last_epoch": last[-1]["epoch"] if last else None, "steps_total_last_epoch": last[-1]["steps_total"] if last else None, "driver_done": (open(os.path.join(train_dir, f"DRIVER_DONE_{name}")).read().strip() if os.path.exists(os.path.join(train_dir, f"DRIVER_DONE_{name}")) else None),
                        "run_check": ({"path": cp, "sha256": sha256(cp), "pass": json.load(open(cp)).get("pass"), "n_checkpoints": json.load(open(cp))["checks"].get("n_checkpoints")} if os.path.exists(cp) else None)}
    return {"note": "epoch-0 validation loss of every run against the original run of the same seed (all9 seeds 1 and 2: the mid4 value of that seed; same validation set)", "runs": vl1, "n_pass": int(sum(1 for r in vl1.values() if r["pass"] is True)),
            "n_runs": len(vl1)}, tr


def completeness(data, info, train_dir, runs, planned):
    """VL6: the planned labels exist, nine sizes, 100 episodes each; the planned training checkpoints exist"""
    out = {"runs": {}}
    for arm in runs:
        for r in runs[arm]:
            labs = [l for l, i in info.items() if i["run"] == r]
            have = sorted(info[l]["epoch"] for l in labs)
            parts = {data.label[l]["part"] for l in labs}
            sizes_ok = bool(parts and all(p.sizes == SIZES for p in parts))
            n_ok = bool(parts and all(len(p.z[f"{s}/kf"]) == 100 for p in parts for s in p.sizes))
            out["runs"][r] = {"epochs_present": have, "epochs_planned": planned[r], "epochs_missing": [e for e in planned[r] if e not in have], "nine_sizes": sizes_ok, "episodes_100_each": n_ok,
                              "training_checkpoints": sorted(int(os.path.basename(f).split("_ep")[1][:-3]) for f in glob.glob(os.path.join(train_dir, "out", f"train_cloth_sim_h1f5_{arm}_s{r.split('_s')[1]}_ep*.pt")))}
    out["pass"] = bool(all(not v["epochs_missing"] and v["nine_sizes"] and v["episodes_100_each"] for v in out["runs"].values()))
    return out


METRICS5 = ("E1", "val_loss", "M_MSE", "P_1", "P_roll")


def metric_of(cols_label_size, meas):
    c = cols_label_size.get({"E1": "E1", "M_MSE": "M_MSE", "P_1": "P_1", "P_roll": "P_roll"}[meas]) if meas != "val_loss" else None
    return None if c is None else c["value"]


def all9_reference(cols, info, train_dir, runs):
    """per size and seed: E1, validation loss, M-MSE, P_1, P_roll of all9 at epochs 10, 15, 30 (+ the mean of the seeds)"""
    out = {}
    vl = {s: val_losses(train_dir, "all9", s) for s in SEEDS["all9"]}
    for ep in (10, 15, 30):
        out[f"ep{ep}"] = {}
        for size in SIZES:
            per = {}
            for s in SEEDS["all9"]:
                lab = f"all9_s{s}_e{ep}"
                c = cols.get(lab, {}).get(size)
                per[str(s)] = {"E1": c["E1"] if c else None, "M_MSE": c["M_MSE"] if c else None, "P_1": c["P_1"] if c else None, "P_roll": c["P_roll"] if c else None, "val_loss": vl[s].get(ep, {}).get(size)}
            mean = {m: mean_or_none([(per[k][m]["value"] if isinstance(per[k][m], dict) else per[k][m]) if per[k][m] is not None else None for k in per]) for m in METRICS5}
            out[f"ep{ep}"][size] = {"per_seed": per, "seed_mean": mean, "n_seeds": int(sum(1 for k in per if per[k]["P_roll"] is not None))}
    return out


def arm_means_stage2(stage2_json):
    """seed means of the four 15-epoch arms from stage2.json (E1, M_MSE, P_roll, P_1) and the training logs (val_loss): {arm: {epoch: {size: {metric: mean}}}}"""
    import extract_losses as EL
    s2 = json.load(open(stage2_json))
    logs = EL.read_logs()
    out = {}
    for arm in ("ind_only", "ind_a026", "ind_a248", "ref"):
        out[arm] = {}
        for ep in (10, 15):
            labs = [l for l, v in s2["labels"].items() if v["arm"] == arm and v["epoch"] == ep]
            seeds = sorted(s2["labels"][l]["seed"] for l in labs)
            out[arm][ep] = {"seeds": seeds, "sizes": {}}
            for size in SIZES:
                row = {}
                for m, key in (("E1", "E1"), ("M_MSE", "M_MSE"), ("P_1", "P_1"), ("P_roll", "P_roll")):
                    row[m] = mean_or_none([s2["rows"][size][l][key]["value"] for l in labs])
                vals = [logs[(arm, sd)]["epochs"][ep].get(f"val_{size}_test_z_visual_loss") for sd in seeds if (arm, sd) in logs and ep in logs[(arm, sd)]["epochs"]]
                row["val_loss"] = mean_or_none(vals)
                out[arm][ep]["sizes"][size] = row
    return out


def design_gpu_row(path=DESIGN_MULTISIZE):
    """the GPUs of the existing runs of the first version (ind_only and the mixed arms, which have no entry in training_place): the cell of the row 'GPU type' in the table of section 10 of the multisize design that lists the existing
    runs. This is the Designer's text and not a run record. The result is None when the file or the row is not there."""
    if not os.path.exists(path):
        return None
    for n, line in enumerate(open(path, errors="replace"), 1):
        if line.startswith("| GPU type |"):
            c = [x.strip() for x in line.strip().strip("|").split("|")]
            if len(c) >= 2:
                return {"path": path, "line": n, "sha256": sha256(path), "table": "section 10, columns Point | Existing runs of seeds 1 and 2 | mid4 on GPU 1 | Effect on the comparison", "row": "GPU type", "text": c[1]}
    return None


def _env_group(places, runs):
    """the places, GPU names, torch versions of some runs of training_place.runs (a run without a GPU name is listed in runs_without_record)"""
    ps = {r: places["runs"].get(r) or {} for r in runs}
    have = {r: p for r, p in ps.items() if p.get("gpu_name")}
    kind = lambda p: "Colab" if "Colab" in (p.get("where") or "") else ("local" if (p.get("where") or "").startswith("local") else "unknown")
    return {"runs": list(runs), "places": sorted({kind(p) for p in have.values()}), "gpus": sorted({p["gpu_name"] for p in have.values()}), "torch": sorted({p["torch"] for p in have.values() if p.get("torch")}),
            "torchvision": sorted({p["torchvision"] for p in have.values() if p.get("torchvision")}), "runs_without_record": [r for r in runs if r not in have],
            "precision": sorted({precision_text(p.get("precision")) for p in ps.values()}), "precision_by_run": {r: precision_text(p.get("precision")) for r, p in ps.items()}}


def _env_text(g):
    """'Colab L4, torch 2.14.1+cu130' from an _env_group"""
    return f"{' and '.join(g['places']) or 'place unknown'} {' and '.join(short_gpu(x) for x in g['gpus']) or 'GPU unknown'}, torch {' and '.join(g['torch']) or 'unknown'}"


def _join_and(xs):
    xs = list(xs)
    return xs[0] if len(xs) == 1 else (", ".join(xs[:-1]) + " and " + xs[-1] if xs else "")


def _fv_place_text(p):
    """a place of a first-version run in words: 'Colab L4 (torch 2.11.0+cu130)', 'local RTX 3090 (GPU 1)', 'local RTX 3090 (the README table of the arms, no run record)', 'local cuda:0 (no record names the GPU)'"""
    where = "Colab" if "Colab" in (p.get("where") or "") else "local"
    if p.get("gpu_name"):
        return f"{where} {short_gpu(p['gpu_name'])}" + (f" (GPU {p['gpu_index']})" if p.get("gpu_index") is not None and where == "local" else "") + (f" (torch {p['torch']})" if where == "Colab" and p.get("torch") else "")
    if p.get("gpu_name_document"):
        return f"{p['gpu_name_document']} (the README table of the arms, no run record)"
    return f"{where} {p.get('cuda_device') or 'on an unknown device'} (no record names the GPU)"


def _fv_text(fv):
    """the places of the first-version arms per seed in words. Arms with the same places are named together."""
    groups = {}
    for arm, seeds in fv.items():
        groups.setdefault(tuple((s, _fv_place_text(p)) for s, p in sorted(seeds.items())), []).append(arm)
    return " ".join(f"{_join_and([FIRST_VERSION_NAME[a] for a in arms])}: " + ", ".join(f"seed {s} {t}" for s, t in key) + "." for key, arms in groups.items())


def _launcher_sentence(fv):
    """which first-version runs have their options from a launcher script because their log holds no command: ' The options of ... are read from the launcher scripts, their logs hold no command.' (empty when every run has a command)"""
    single = [f"{FIRST_VERSION_NAME[a]} seed {s}" for a, seeds in fv.items() for s, p in sorted(seeds.items()) if "launcher" in (p.get("precision_source") or {}) and "one GPU" in (p.get("where") or "")]
    pair = sorted({a for a, seeds in fv.items() for p in seeds.values() if "launcher" in (p.get("precision_source") or {}) and "two seeds" in (p.get("where") or "")})
    items = single + (["the local two-seed runs of " + _join_and([FIRST_VERSION_NAME[a] for a in pair]) + " (seeds 1 and 2)"] if pair else [])
    return f" The options of {_join_and(items)} are read from the launcher scripts because their logs hold no command." if items else ""


def _prec_sentence(groups):
    """'Precision of the training: all9 TF32 and bf16 autocast, ...' from {name: [precision texts]}; a group whose runs differ lists the texts. The last sentence says whether the precision is the same in every arm."""
    parts, texts = [], set()
    for name, ts in groups.items():
        u = sorted(set(ts))
        texts.update(u)
        parts.append(f"{name} {u[0] if len(u) == 1 else 'differs (' + ' and '.join(u) + ')'}")
    return ("Precision of the training: " + ", ".join(parts) + ". " + ("The precision is the same in every arm." if len(texts) == 1 and "no record" not in texts else "The precision is not the same in every arm or has no record, and it enters the comparison."))


def training_environment(places, design_row=None):
    """what the two gaps compare in training GPU kind, torch version and precision. It is made from training_place and nothing is assumed. For the untrained gap, all9 (Colab) is compared with the 30-epoch mid4 runs and the original
    15-epoch mid4 runs (local GPUs, the torch of the environment's files) and with the first-version arms (training_place.first_version_arms: Colab L4 for seed 0, local runs for seeds 1 and 2, where the logs name the GPU, and the README
    table of the arms where they do not). For the episode-count gap, all9 is compared with the 30-epoch mid4 runs. Without first_version_arms in the places the first-version arms have no entry and the design row names their GPUs
    (design_row, from design_gpu_row). Returns {"untrained_gap": {...}, "episode_count_gap": {...}}, each with "statement", or None without places"""
    if not places or not places.get("runs"):
        return None
    all9 = _env_group(places, [r for r in places["runs"] if r.startswith("all9_")])
    mid4 = _env_group(places, [r for r in places["runs"] if r.startswith("mid4_")])
    og = places.get("original_checkpoints") or {}
    sw = places.get("local_software") or {}
    orig = {"seeds": sorted(og), "gpus": sorted({o["gpu_name"] for o in og.values() if o.get("gpu_name")}), "places": ["local"], "torch": ([sw["torch"]] if sw.get("torch") else []),
            "note": "the torch of the environment's files (training_place.local_software). The runs did not record it.",
            "precision": sorted({precision_text(o.get("precision")) for o in og.values()}), "precision_by_seed": {str(k): precision_text(o.get("precision")) for k, o in og.items()}}
    fv = places.get("first_version_arms")
    first = {"arms": ["ind_only", "ind_a026", "ind_a248", "ref"], "in_training_place": bool(fv), "design_row": design_row, "torch": None, "torch_reason": "no record of the torch version of these runs"}
    base = f"all9 ({', '.join(all9['runs'])}): {_env_text(all9)}. mid4 at 30 epochs ({', '.join(mid4['runs'])}): {_env_text(mid4)}."
    t_orig = f"The original 15-epoch mid4 runs (seeds {', '.join(str(x) for x in orig['seeds'])}): local {' and '.join(short_gpu(x) for x in orig['gpus']) or 'GPU unknown'}, torch {' and '.join(orig['torch']) or 'unknown'}."
    t_local = "The local torch version is read from the files of the environment. The runs did not record it."
    t_design = (f" The design of the multisize test names their GPUs (\"{design_row['text']}\", section 10, row GPU type)." if design_row else "")
    prec_groups = {"all9": list(all9["precision_by_run"].values()), "mid4 at 30 epochs": list(mid4["precision_by_run"].values()), "the original 15-epoch mid4 runs": list(orig["precision_by_seed"].values())}
    if fv:
        first.update({"in_training_place": True, "places": {a: {str(s): {k: p.get(k) for k in ("job", "where", "gpu_name", "gpu_index", "cuda_device", "gpu_name_document", "script", "torch", "code_commit")} | {"precision": precision_text(p.get("precision"))}
                                                              for s, p in sorted(seeds.items())} for a, seeds in fv.items()}, "torch": None})
        tv = sorted({p["torch"] for seeds in fv.values() for p in seeds.values() if p.get("torch") and "Colab" in (p.get("where") or "")})
        first["torch_reason"] = ("the VM's 'deps ok' line names the torch of the Colab runs (seed 0), the local runs did not record it (the environment's files: " + (sw.get("torch") or "unknown") + ")")
        first["torch_colab_runs"] = tv
        prec_groups["the first-version arms"] = [precision_text(p.get("precision")) for seeds in fv.values() for p in seeds.values()]
        t_first = (f"First-version arms. {_fv_text(fv)}" + t_design + f" The Colab runs of seed 0 used torch {_join_and(tv) or 'unknown'} (the VM's deps line). The local runs did not record their torch, the environment's files have {sw.get('torch') or 'unknown'}."
                   + _launcher_sentence(fv))
    else:
        t_first = "The arms ind_only, ind_a026, ind_a248 and ref have no entry in training_place." + t_design + " Their torch version is not recorded."
    t_prec = _prec_sentence(prec_groups)
    prec = {name: sorted(set(ts)) for name, ts in prec_groups.items()}
    common = {"all9": all9, "mid4_30_epochs": mid4, "derived_from": "training_place.runs, training_place.original_checkpoints, training_place.first_version_arms, training_place.local_software", "precision": prec}
    h_all = "The comparison of all9 with the other arms contains the difference in training GPU kind and torch version."
    h_one = "The comparison of all9 with the other arm (mid4) contains the difference in training GPU kind and torch version."
    t_prec_e = _prec_sentence({k: v for k, v in prec_groups.items() if k in ("all9", "mid4 at 30 epochs")})
    return {"untrained_gap": {"statement": f"{h_all} {base} {t_orig} {t_local} {t_first} {t_prec}", **common, "mid4_15_epochs_original": orig, "first_version_arms": first,
                              "compared_arms": ["ind_only", "ind_a026", "ind_a248", "ref", "mid4_30"]},
            "episode_count_gap": {"statement": f"{h_one} {base} {t_local} {t_prec_e}", **common, "compared_arms": ["mid4_30"]}}


def gaps(cols, info, train_dir, runs, ref9, stage2_json, places=None):
    """untrained gap (arm value - all9 mean, same size and epoch; trained cells too) and episode-count gap (all9 - mid4 at the four common sizes). untrained_gap_training_environment and episode_count_gap_training_environment
    give the training GPU kind and torch version of the compared arms (training_environment)"""
    out = {"untrained_gap": {}, "episode_count_gap": {}}
    arms = {}
    try:
        arms = arm_means_stage2(stage2_json)
    except Exception as e:  # the Stage 2 sources are not there (a test): the gap of the 15-epoch arms is not made
        out["untrained_gap_note"] = f"15-epoch arms not read: {e!r}"
    vlm = {s: val_losses(train_dir, "mid4", s) for s in SEEDS["mid4"]}
    mid4 = {}
    for ep in (10, 15, 30):
        mid4[ep] = {"seeds": [s for s in SEEDS["mid4"] if f"mid4L_s{s}_e{ep}" in cols], "sizes": {}}
        for size in SIZES:
            row = {}
            for m, key in (("E1", "E1"), ("M_MSE", "M_MSE"), ("P_1", "P_1"), ("P_roll", "P_roll")):
                row[m] = mean_or_none([cols[f"mid4L_s{s}_e{ep}"][size][key]["value"] for s in mid4[ep]["seeds"] if size in cols[f"mid4L_s{s}_e{ep}"]])
            row["val_loss"] = mean_or_none([vlm[s].get(ep, {}).get(size) for s in mid4[ep]["seeds"]])
            mid4[ep]["sizes"][size] = row
    arms["mid4_30"] = mid4
    case_arm = {"ind_only": "ind_only", "ind_a026": "ind_a026", "ind_a248": "ind_a248", "ref": "ref", "mid4_30": "mid4"}
    for arm, byep in arms.items():
        out["untrained_gap"][arm] = {}
        for ep, d in byep.items():
            r9 = ref9.get(f"ep{ep}")
            if not r9:
                continue
            out["untrained_gap"][arm][f"ep{ep}"] = {"seeds": d["seeds"], "cells": {}}
            for size in SIZES:
                cell = {"case": L.case_of(case_arm[arm], size), "metrics": {}}
                for m in METRICS5:
                    a, b9 = d["sizes"][size][m], r9[size]["seed_mean"][m]
                    cell["metrics"][m] = {"arm": a, "all9": b9, "gap": (None if a is None or b9 is None else a - b9)}
                out["untrained_gap"][arm][f"ep{ep}"]["cells"][size] = cell
    for ep in (15, 30):
        r9 = ref9.get(f"ep{ep}")
        if not r9 or ep not in mid4:
            continue
        out["episode_count_gap"][f"ep{ep}"] = {}
        for size in MID4:
            m4 = mid4[ep]["sizes"][size]
            out["episode_count_gap"][f"ep{ep}"][size] = {m: {"all9": r9[size]["seed_mean"][m], "mid4": m4[m], "gap": (None if r9[size]["seed_mean"][m] is None or m4[m] is None else r9[size]["seed_mean"][m] - m4[m])} for m in METRICS5}
    env = training_environment(places, design_gpu_row())
    if env:
        out["untrained_gap_training_environment"], out["episode_count_gap_training_environment"] = env["untrained_gap"], env["episode_count_gap"]
    return out


def reference_rows(data_ref, W, ref):
    """Real, Enc->Dec and copy rows of every size (as analyze_b.py)"""
    rows = {}
    for size in data_ref.sizes:
        rp = data_ref.reference_part(size)
        base = L.size_error_rows_reference(rp, size, W[size][0], W[size][1])
        r = {name: {k: band(v) for k, v in d.items()} for name, d in base.items()}
        if size in ref["size_table_9_2"]:
            one = np.ones(len(W[size][0]))
            r["real"]["u_law_roll"], r["real"]["u_law_one"] = band(AM.ln_ratio(one, ref["size_table_9_2"][size]["Q_law_roll"])), band(AM.ln_ratio(one, ref["size_table_9_2"][size]["Q_law_one"]))
            r["recon"]["u_law_roll"], r["recon"]["u_law_one"] = band(AM.ln_ratio(base["recon"]["P_roll"], ref["size_table_9_2"][size]["Q_law_roll"])), band(AM.ln_ratio(base["recon"]["P_1"], ref["size_table_9_2"][size]["Q_law_one"]))
        if size in AB.E1_SIZES:
            tab = ref["e1_table_9_4"][size]
            for name in ("real", "copy"):
                r[name]["v"] = band((base[name]["E1"] - tab["L"]) / tab["D_law"])
        rows[size] = r
    return rows


# ------------------------------------------------------------------ tables ------------------------------------------------------------------
def f3(v, d=3):
    return "–" if v is None else f"{v:.{d}f}"


def bt(b, d=3):
    return "–" if not b or b.get("value") is None else f"{b['value']:.{d}f} [{b['lo']:.{d}f}, {b['hi']:.{d}f}]"


def tables(doc):
    T = ["# Values of the 30-epoch runs (analyze_longer.py; numbers only, no verdict)", ""]
    T += [f"Partial: {doc['partial']} (missing labels: {len(doc['missing_labels'])}). D = mean |P_roll − 1| over the trained sizes, dP = mean |P_roll(e) − P_roll(e−1)|; windows W1 = epochs 11–15, W2 = epochs 26–30; "
          "ratios r = W2 / W1; intervals = episode bootstrap (not used by the conditions).", ""]
    for arm, title in (("mid4", "mid4 (0.60, 0.80, 1.25, 1.60), seeds 0–3"), ("all9", "all9 (nine sizes), seeds 1, 2")):
        for meas, mname in (("P_roll", "rollout P_roll"), ("P_1", "one step P_1")):
            a = doc[arm][meas]
            T += [f"## {title}: {mname}", "", "| | W1 | W2 | r = W2 / W1 |", "|---|---|---|---|"]
            for kind, nm in (("D", "D"), ("F", "dP")):
                T.append(f"| {nm} (all runs) | {bt(a['windows'][f'{kind}_W1']['overall'])} | {bt(a['windows'][f'{kind}_W2']['overall'])} | {bt(a[f'r_{kind}']['band']) if a[f'r_{kind}']['defined'] else 'not defined'} |")
            T += ["", "| run | D W1 | D W2 | D down | dP W1 | dP W2 | dP down | r_D | r_F |", "|---|---|---|---|---|---|---|---|---|"]
            for r in a["runs"]:
                g = lambda k, w: a["windows"][f"{k}_{w}"]["by_run"].get(r)
                T.append(f"| {r} | {f3(g('D', 'W1') and g('D', 'W1')['value'])} | {f3(g('D', 'W2') and g('D', 'W2')['value'])} | {a['r_D']['per_run_direction_W2_below_W1'].get(r)} | "
                         f"{f3(g('F', 'W1') and g('F', 'W1')['value'])} | {f3(g('F', 'W2') and g('F', 'W2')['value'])} | {a['r_F']['per_run_direction_W2_below_W1'].get(r)} | {f3(a['r_D']['per_run'].get(r))} | {f3(a['r_F']['per_run'].get(r))} |")
            T += ["", f"In-range (all sizes 0.90–1.10): W1 {a['in_range']['W1']['count']} of {a['in_range']['W1']['available']} (planned {a['in_range']['W1']['planned']}), W2 {a['in_range']['W2']['count']} of {a['in_range']['W2']['available']} (planned {a['in_range']['W2']['planned']}).", ""]
            if meas == "P_roll":
                for k, nm in (("hypothesis_D", "H-L1" if arm == "mid4" else "H-L1n"), ("hypothesis_F", "H-L2" if arm == "mid4" else "H-L2n")):
                    h = a[k]
                    T.append(f"- {nm}: r = {f3(h['r'])}, runs down {h['n_runs_down']} of {h['n_runs']} (need {h['need_runs_down']}): condition true {h['condition_true']}, condition false {h['condition_false']}" + (f" ({h['reason']})" if h.get('reason') else ""))
                if arm == "mid4":
                    h0 = doc["mid4"]["hypothesis_H_L0"]
                    T.append(f"- H-L0: condition true {h0['condition_true']}, condition false {h0['condition_false']}")
                T.append("")
    h3 = doc["mid4"]["H_L3_and_classes"]
    if h3.get("H_L3"):
        T += ["## H-L3 and the classes at epochs 29 and 30 (mid4 seeds 0–3)", "", f"H-L3: 2.48 rollout class {h3['H_L3']['2.48_P_roll_class']}, one-step class {h3['H_L3']['2.48_P_1_class']}: condition true {h3['H_L3']['condition_true']}, condition false {h3['H_L3']['condition_false']}", "",
              "| size | rollout class | one-step class | E1 class |", "|---|---|---|---|"]
        for s in U_SIZES:
            T.append(f"| {SIZE_NAME[s]} | {h3['size_classes'][s]['P_roll']['class']} | {h3['size_classes'][s]['P_1']['class']} | {h3['e1_classes'].get(s, {}).get('class', '–')} |")
        T.append("")
    T += ["## Checks", "", "| Check | Result |", "|---|---|"]
    c = doc["checks"]
    T.append(f"| VL1 initial state | {c['VL1_initial_state']['n_pass']} of {c['VL1_initial_state']['n_runs']} runs within 1e-4 |")
    T.append(f"| VL2 milestone neutrality | {c['VL2_milestone_neutrality'].get('pass')} |")
    T.append(f"| VL4 evaluation GPU | {c['VL4_evaluation_gpu'].get('pass')} (largest difference {c['VL4_evaluation_gpu'].get('largest_abs_diff')}) |")
    for g, r4 in (c.get("VL4_evaluation_gpus", {}).get("records") or {}).items():
        T.append(f"| VL4 of {short_gpu(g)} | {r4.get('pass')} (largest difference {fmt_diff(r4.get('largest_abs_diff'))}; {os.path.basename(r4['path'])}) |")
    for g in c.get("VL4_evaluation_gpus", {}).get("gpus_without_vl4_record") or []:
        T.append(f"| VL4 of {short_gpu(g)} | no record (a run was evaluated on this GPU) |")
    T.append(f"| VL5 trained sizes (VB1 values) | {c['VL5_trained_sizes']['n_pass']} of {c['VL5_trained_sizes']['n_rows']} run-checkpoints within the bounds; none left out |")
    T.append(f"| VL6 completeness | {c['VL6_completeness']['pass']} |")
    T += ["", "## Rerun control (VL3): retrained against the original, P_roll and P_1 differences", "",
          "| run, epoch | file sha256 equal | tensors equal / compared | max tensor diff | same GPU: P_roll max | P_1 max | stored (RTX 3090): P_roll max | P_1 max | evaluated on | control part evaluated on | new run trained on | new run tokens made on | original trained on | original tokens made on | marks |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, cell in doc["rerun_control"]["cells"].items():
        w, sg, st = cell["weights"], cell["same_gpu"], cell["stored"]
        tn = (w or {}).get("tensors")
        T.append(f"| {k} | {w['sha256_equal'] if w else '–'} | {(str(tn['n_tensors_equal']) + ' of ' + str(tn['n_tensors_compared'])) if tn else '–'} | {f3(w['max_abs_tensor_difference'], 6) if w and w['max_abs_tensor_difference'] is not None else '–'} | "
                 f"{f3(sg['P_roll']['max_abs']) if sg and 'P_roll' in sg else '–'} | "
                 f"{f3(sg['P_1']['max_abs']) if sg and 'P_1' in sg else '–'} | {f3(st['P_roll']['max_abs']) if st and 'P_roll' in st else '–'} | {f3(st['P_1']['max_abs']) if st and 'P_1' in st else '–'} | "
                 f"{short_gpu(cell.get('evaluation_gpu')) or '–'} | {short_gpu(cell.get('control_gpu')) or '–'} | {short_gpu(cell.get('new_run_trained_on')) or '–'} | {short_gpu(cell.get('new_run_tokens_made_on')) or '–'} | "
                 f"{short_gpu(cell.get('original_trained_on')) or '–'} | {short_gpu(cell.get('original_tokens_made_on')) or '–'} | {', '.join(cell.get('marks') or []) or '–'} |")
    kinds = {}
    for k, cell in doc["rerun_control"]["cells"].items():
        sd = int(k.split("_")[0][1:])
        kinds[sd] = (cell.get("new_run_trained_on"), cell.get("original_trained_on"))
    for sd, (a_, b_) in sorted(kinds.items()):
        if a_ and b_:
            T.append(f"- seed {sd}: the new run was trained on {short_gpu(a_)}, the original checkpoints on {short_gpu(b_)} (same GPU kind: {a_ == b_}).")
    rn = doc["rerun_control"].get("rerun_noise")
    if rn:
        g3 = lambda x: "–" if x is None else f"{x:.3g}"
        sm = rn["summary"]
        T += ["", "## Rerun noise (VL3): same-GPU differences of the seeds that went in", "", f"Rule: {rn['rule']}", "",
              f"Seeds that went in: {', '.join(str(x) for x in rn['seeds_included']) or 'none'}." + "".join(f" Seed {k} is left out. {v}" for k, v in rn["seeds_left_out"].items()), "",
              "| seed | epoch | tensors equal / compared | P_roll max | P_1 max | u_law rollout max | u_law one step max | marks |", "|---|---|---|---|---|---|---|---|"]
        for k, r in sorted(rn["cells"].items(), key=lambda kv: (kv[1]["seed"], kv[1]["epoch"])):
            sg, tn = r["same_gpu"], r["tensors"]
            val = lambda m: (g3(sg[m]["max_abs"]) if sg and m in sg else "–")
            T.append(f"| {r['seed']} | {r['epoch']} | {(str(tn['n_tensors_equal']) + ' of ' + str(tn['n_tensors_compared'])) if tn else '–'} | {val('P_roll')} | {val('P_1')} | {val('u_law_roll')} | {val('u_law_one')} | {', '.join(r['marks']) or '–'} |")
        la, st_ = sm["largest_abs_difference"], sm["tensors"]
        T += ["", "– = no same-GPU difference. The control part has no label for this run-checkpoint. It has six original checkpoints.", "",
              f"Same-GPU differences: {sm['n_cells_with_same_gpu_values']} of the {sm['n_cells']} run-checkpoints that went in have values ({sm['n_values']} values). Largest absolute difference: all {g3(la['all'])}, P_roll {g3(la['P_roll'])}, P_1 {g3(la['P_1'])}, "
              f"u_law rollout {g3(la['u_law_roll'])}, u_law one step {g3(la['u_law_one'])}" + (f" (largest at {sm['largest_at']['cell']}, {sm['largest_at']['measure']}, size {SIZE_NAME.get(sm['largest_at']['size'], sm['largest_at']['size'])})" if sm.get("largest_at") else "") + ". "
              f"Tensors of the {st_['n_cells']} run-checkpoints that went in: {st_['n_tensors_equal']} of {st_['n_tensors_compared']} equal, largest absolute difference {g3(st_['max_abs_difference'])}."]
    tp = doc.get("training_place")
    if tp:
        T += ["", "## Training place of every run (from the records named in the last column; – = no record)", "", "| run | where | GPU | tokens made on | precision | torch | torchvision | CUDA of the torch build | python | records |", "|---|---|---|---|---|---|---|---|---|---|"]
        for r, p in tp["runs"].items():
            recs = ", ".join(os.path.relpath(v["path"], ROOT) for v in (p.get("source") or {}).values() if isinstance(v, dict) and "path" in v) or (p.get("reason") or "–")
            tg = p.get("token_gpu") or {}
            T.append(f"| {r} | {p.get('where') or '–'} | {short_gpu(p.get('gpu_name')) or '–'} (index {p.get('gpu_index') if p.get('gpu_index') is not None else '–'}) | {short_gpu(tg.get('gpu_name')) or '–'} (index {tg.get('gpu_index') if tg.get('gpu_index') is not None else '–'}) | "
                     f"{precision_text(p.get('precision'))} | {p.get('torch') or '–'} | {p.get('torchvision') or '–'} | {p.get('cuda_of_the_torch_build') or '–'} | {p.get('python') or '–'} | {recs} |")
        T += ["", "Original 15-epoch checkpoints (the runs that VL3 compares with), trained on:", "", "| seed | GPU | precision | record |", "|---|---|---|---|"]
        for sd, p in sorted(tp["original_checkpoints"].items()):
            rec = p.get("source") or {}
            T.append(f"| {sd} | {short_gpu(p.get('gpu_name')) or '–'} | {precision_text(p.get('precision'))} | {os.path.relpath(rec['chain_log'], ROOT) + ' line ' + str(rec['line']) if rec else (p.get('reason') or '–')} |")
        fva = tp.get("first_version_arms")
        if fva:
            T += ["", "First-version arms (the arms of the untrained gap), per seed. – = no record. A GPU in brackets is a document: no record of the run names it.", "",
                  "| arm | seed | job | where | GPU | device | script | precision | torch | records |", "|---|---|---|---|---|---|---|---|---|---|"]
            for arm, seeds in fva.items():
                for sd, p in sorted(seeds.items(), key=lambda kv: int(kv[0])):
                    recs = ", ".join(os.path.relpath(v["path"], ROOT) for v in (p.get("source") or {}).values() if isinstance(v, dict) and "path" in v) or (p.get("reason") or "–")
                    gpu = short_gpu(p.get("gpu_name")) or (f"({p['gpu_name_document']})" if p.get("gpu_name_document") else "–")
                    T.append(f"| {FIRST_VERSION_NAME.get(arm, arm)} | {sd} | {p.get('job') or '–'} | {p.get('where') or '–'} | {gpu} | {p.get('cuda_device') or '–'} | {p.get('script') or '–'} | {precision_text(p.get('precision'))} | {p.get('torch') or '–'} | {recs} |")
        sw = tp.get("local_software") or {}
        T += ["", f"Local software (read from the files of {os.path.relpath(sw.get('env', ''), ROOT) if sw.get('env') else '–'}; the runs did not record it): torch {sw.get('torch')}, torchvision {sw.get('torchvision')}, CUDA of the build {sw.get('cuda_of_the_torch_build')}, python {sw.get('python')}.", ""]
        if tp.get("per_seed"):
            tr = (tp.get("token_rule") or {}).get("lines", {}).get("encoder_built_on_the_first_device")
            T += ["Training GPU and the GPU that made the tokens, per seed. The new mid4 run is compared with the original 15-epoch run. The tokens are made on the first device of --devices"
                  + (f" ({os.path.relpath(tp['token_rule']['path'], ROOT)} line {tr['line']})" if tr else "") + ".", "",
                  "| seed | new run trained on | new run tokens made on | original trained on | original tokens made on | marks |", "|---|---|---|---|---|---|"]
            for sd, e in sorted(tp["per_seed"].items(), key=lambda kv: int(kv[0])):
                T.append(f"| {sd} | {short_gpu(e['new_run_trained_on']) or '–'} | {short_gpu(e['new_run_tokens_made_on']) or '–'} | {short_gpu(e['original_trained_on']) or '–'} | {short_gpu(e['original_tokens_made_on']) or '–'} | {', '.join(e['marks']) or '–'} |")
            T.append("")
    ev = doc.get("evaluation")
    if ev:
        T += ["## Evaluation GPU (which GPU evaluated which part)", "", "| part | kind | GPU | labels |", "|---|---|---|---|"]
        for p in ev["parts"]:
            T.append(f"| {os.path.basename(p['path'])} | {p['kind']} | {short_gpu(p['gpu_name']) or '–'} | {p['labels']} |")
        T += ["", "| GPU | runs evaluated | control part | VL4 pass | largest difference |", "|---|---|---|---|---|"]
        for g, d in ev["per_gpu"].items():
            v4 = d.get("vl4") or {}
            T.append(f"| {short_gpu(g)} | {', '.join(d['runs'])} | {os.path.basename(d['control_part']) if d['control_part'] else 'none'} | {v4.get('pass', '–')} | {fmt_diff(v4.get('largest_abs_diff'))} |")
        T.append("")
    T += ["", "## all9: reference values (seed mean) at epochs 10, 15, 30", ""]
    for ep in ("ep10", "ep15", "ep30"):
        T += [f"### {ep}", "", "| size | E1 | val loss | M-MSE | P_1 | P_roll |", "|---|---|---|---|---|---|"]
        for s in SIZES:
            m = doc["all9_reference"][ep][s]["seed_mean"]
            T.append(f"| {SIZE_NAME[s]} | {f3(m['E1'])} | {f3(m['val_loss'], 4)} | {f3(m['M_MSE'], 2)} | {f3(m['P_1'])} | {f3(m['P_roll'])} |")
        T.append("")
    T += ["## Untrained gap (E1: arm − all9, seed means; case T trained, I, B, O not trained)", ""]
    env_u = (doc["gaps"].get("untrained_gap_training_environment") or {}).get("statement")
    if env_u:
        T += [env_u, ""]
    for arm, byep in doc["gaps"]["untrained_gap"].items():
        for ep, d in byep.items():
            T += [f"### {arm} {ep} (seeds {d['seeds']})", "", "| size | case | arm E1 | all9 E1 | gap E1 | gap val loss | gap P_roll |", "|---|---|---|---|---|---|---|"]
            for s in SIZES:
                c_ = d["cells"][s]
                T.append(f"| {SIZE_NAME[s]} | {c_['case']} | {f3(c_['metrics']['E1']['arm'])} | {f3(c_['metrics']['E1']['all9'])} | {f3(c_['metrics']['E1']['gap'])} | {f3(c_['metrics']['val_loss']['gap'], 4)} | {f3(c_['metrics']['P_roll']['gap'])} |")
            T.append("")
    T += ["## Episode-count gap (all9 − mid4 at the four common sizes)", ""]
    env_e = (doc["gaps"].get("episode_count_gap_training_environment") or {}).get("statement")
    if env_e:
        T += [env_e, ""]
    for ep, d in doc["gaps"]["episode_count_gap"].items():
        T += [f"### {ep}", "", "| size | E1 gap | val loss gap | M-MSE gap | P_1 gap | P_roll gap |", "|---|---|---|---|---|---|"]
        for s in MID4:
            g = d[s]
            T.append(f"| {SIZE_NAME[s]} | {f3(g['E1']['gap'])} | {f3(g['val_loss']['gap'], 4)} | {f3(g['M_MSE']['gap'], 2)} | {f3(g['P_1']['gap'])} | {f3(g['P_roll']['gap'])} |")
        T.append("")
    T += ["## Real, Enc→Dec and copy rows (P_roll, P_1, E1)", "", "| size | Real | Enc→Dec P_roll | Enc→Dec P_1 | copy E1 |", "|---|---|---|---|---|"]
    for s in SIZES:
        r = doc["rows"][s]
        T.append(f"| {SIZE_NAME[s]} | 1 | {bt(r['recon']['P_roll'])} | {bt(r['recon']['P_1'])} | {bt(r['copy']['E1'])} |")
    return "\n".join(T) + "\n"


def make_figures(doc, fig_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(fig_dir, exist_ok=True)
    cols, info = doc["columns"], doc["labels"]
    pal = ["#4C72B0", "#55A868", "#C44E52", "#8172B2", "#CCB974", "#64B5CD", "#8C613C", "#DA8BC3", "#797979"]
    for arm, sizes, seeds, fname in (("mid4", MID4, SEEDS["mid4"], "fig_mid4_p_roll.png"), ("all9", SIZES, SEEDS["all9"], "fig_all9_p_roll.png")):
        n = len(seeds)
        fig, axes = plt.subplots(2 if arm == "mid4" else 1, n, figsize=(3.4 * n, 5.6 if arm == "mid4" else 3.2), squeeze=False, sharex=True)
        for j, s in enumerate(seeds):
            run = f"{LABEL_TAG[arm]}_s{s}"
            ax = axes[0][j]
            for k, size in enumerate(sizes):
                pts = [(info[l]["epoch"], cols[l][size]["P_roll"]["value"]) for l in cols if info[l]["run"] == run and size in cols[l]]
                pts.sort()
                if pts:
                    ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", ms=3, lw=1.1, color=pal[k % len(pal)], label=SIZE_NAME[size])
            ax.axhline(1.0, color="black", lw=1.0)
            ax.axhline(BOUNDS[0], color="grey", lw=0.8, ls="--")
            ax.axhline(BOUNDS[1], color="grey", lw=0.8, ls="--")
            ax.set_title(f"{arm} seed {s}", fontsize=9)
            if j == 0:
                ax.set_ylabel("P_roll (Real = 1)")
                ax.legend(fontsize=6, ncol=2)
            if arm == "mid4":
                ax2 = axes[1][j]
                for tag, key, ls in (("rollout", "u_law_roll", "-"), ("one step", "u_law_one", "--")):
                    pts = sorted((info[l]["epoch"], cols[l]["a248"][key]["value"]) for l in cols if info[l]["run"] == run and "a248" in cols[l] and key in cols[l]["a248"])
                    if pts:
                        ax2.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", ms=3, lw=1.1, ls=ls, color="#C44E52", label=f"2.48 {tag}")
                ax2.axhline(0, color="black", lw=1.0)
                ax2.axhline(1 / 3, color="grey", lw=0.8, ls="--")
                ax2.axhline(2 / 3, color="grey", lw=0.8, ls="--")
                if j == 0:
                    ax2.set_ylabel("u_law at 2.48")
                    ax2.legend(fontsize=6)
                ax2.set_xlabel("epoch")
            else:
                ax.set_xlabel("epoch")
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, fname), dpi=150)
        plt.close(fig)


# ------------------------------------------------------------------ self test ------------------------------------------------------------------
def selftest():
    """the self test: hand-made inputs for the arithmetic, the plumbing against the values of test B, stand-in end-to-end runs, and the checks of the L3 fix. Its temporary folders (about 0.5 GB of stand-in parts, under $TMPDIR,
    /tmp by default) are removed at the end. ML_SELFTEST_KEEP=1 keeps them."""
    import shutil
    import tempfile
    made = []

    keep = os.environ.get("ML_SELFTEST_KEEP") == "1"

    def mk(prefix):
        d = tempfile.mkdtemp(prefix=prefix)
        made.append(d)
        return d

    def rm(d):   # a folder that no later check reads is removed at once (the peak under $TMPDIR is near 0.3 GB)
        if not keep and d in made:
            shutil.rmtree(d, ignore_errors=True)
            made.remove(d)
    try:
        return _selftest(mk, rm)
    finally:
        for d in ([] if keep else made):
            shutil.rmtree(d, ignore_errors=True)


def _selftest(mk, rm):
    ok, n = True, 0

    def expect(cond, what):
        nonlocal ok, n
        n += 1
        if not cond:
            ok = False
            print(f"FAIL: {what}")
        else:
            print(f"ok:   {what}")

    K = 5  # draws
    def arr(x):
        return np.full(K + 1, float(x))

    def make(f_of, runs=("r0", "r1", "r2", "r3"), sizes=MID4, epochs=EVAL_EPOCHS):
        return {r: {e: {s: arr(f_of(r, e, s)) for s in sizes} for e in epochs} for r in runs}
    runs = ["r0", "r1", "r2", "r3"]
    # 1. every epoch equal: F = 0, r_F not defined, D constant
    PD = make(lambda r, e, s: 1.07)
    a = arm_arithmetic(PD, runs, MID4, 3, "eq")
    expect(abs(a["windows"]["F_W1"]["overall"]["value"]) < 1e-15 and abs(a["windows"]["F_W2"]["overall"]["value"]) < 1e-15, "all epochs equal: F_W1 = F_W2 = 0")
    expect(a["r_F"]["defined"] is False and a["r_F"]["band"] is None and a["hypothesis_F"]["undefined"] is True and a["hypothesis_F"]["condition_true"] is False and a["hypothesis_F"]["condition_false"] is False, "all epochs equal: r_F is not defined and marked (neither condition)")
    expect(abs(a["windows"]["D_W1"]["overall"]["value"] - 0.07) < 1e-12 and abs(a["r_D"]["band"]["value"] - 1.0) < 1e-12, "all epochs equal: D = 0.07, r_D = 1")
    expect(a["hypothesis_D"]["condition_true"] is False and a["hypothesis_D"]["condition_false"] is True, "all epochs equal: r_D = 1 >= 0.8 -> H-L1 condition false")
    # 2. the error of W2 is half of W1: r_D 0.5 (errors that are exact in binary, so that the thresholds are met exactly)
    PD = make(lambda r, e, s: 1.0 + (0.125 if e <= 15 else 0.0625))
    a = arm_arithmetic(PD, runs, MID4, 3, "half")
    expect(a["r_D"]["band"]["value"] == 0.5, "W2 error half of W1: r_D = 0.5")
    expect(a["hypothesis_D"]["condition_true"] is True and a["hypothesis_D"]["condition_false"] is False and a["hypothesis_D"]["n_runs_down"] == 4, "r_D = 0.5, four runs down -> H-L1 condition true (0.5 included)")
    expect(all(v is True for v in a["r_D"]["per_run_direction_W2_below_W1"].values()), "per-run direction: every run down")
    # 3. r_D 0.8 and in between; three of four runs down needed
    PD = make(lambda r, e, s: 1.0 + (0.3125 if e <= 15 else 0.25))
    a = arm_arithmetic(PD, runs, MID4, 3, "p8")
    expect(a["r_D"]["band"]["value"] == 0.8 and a["hypothesis_D"]["condition_false"] is True and a["hypothesis_D"]["condition_true"] is False, "r_D = 0.8: condition false (0.8 included)")
    PD = make(lambda r, e, s: 1.0 + (0.3125 if e <= 15 else 0.1875))
    a = arm_arithmetic(PD, runs, MID4, 3, "p6")
    expect(abs(a["r_D"]["band"]["value"] - 0.6) < 1e-12 and a["hypothesis_D"]["condition_false"] is False and a["hypothesis_D"]["condition_true"] is False, "r_D = 0.6: neither condition")
    PD = make(lambda r, e, s: 1.0 + (0.125 if e <= 15 else (0.125 if r == "r0" else 0.0)))
    a = arm_arithmetic(PD, runs, MID4, 3, "r0flat")
    expect(a["r_D"]["per_run_direction_W2_below_W1"]["r0"] is False and a["hypothesis_D"]["n_runs_down"] == 3 and a["r_D"]["band"]["value"] == 0.25 and a["hypothesis_D"]["condition_true"] is True, "r0 equal (not down), three runs down, r_D = 0.25: true")
    PD = make(lambda r, e, s: 1.0 + (0.125 if e <= 15 else (0.0 if r in ("r1", "r2") else 0.125)))
    a = arm_arithmetic(PD, runs, MID4, 3, "twodown")
    expect(a["hypothesis_D"]["n_runs_down"] == 2 and a["r_D"]["band"]["value"] == 0.5 and a["hypothesis_D"]["condition_true"] is False, "r_D = 0.5 but only two runs down: not true")
    # 4. dP: alternating +-0.02 between neighbouring epochs in W1 and +-0.01 in W2: F ratio 0.5; epochs 20 (no neighbour 19, 21) has no pair
    PD = make(lambda r, e, s: 1.0 + (0.02 * (-1) ** e if e <= 15 else 0.01 * (-1) ** e))
    a = arm_arithmetic(PD, runs, MID4, 3, "alt")
    expect(abs(a["windows"]["F_W1"]["overall"]["value"] - 0.04) < 1e-12 and abs(a["windows"]["F_W2"]["overall"]["value"] - 0.02) < 1e-12 and abs(a["r_F"]["band"]["value"] - 0.5) < 1e-12, "dP of an alternating series: W1 0.04, W2 0.02, r_F 0.5")
    expect(a["windows"]["F_W1"]["n_values"] == 20 and a["windows"]["D_W2"]["n_values"] == 20, "twenty values per window (four seeds x five epochs)")
    # 5. in-range counts
    PD = make(lambda r, e, s: 1.10 if (r == "r0" and e == 12) else (1.1000001 if (r == "r1" and e == 11) else 1.0))
    a = arm_arithmetic(PD, runs, MID4, 3, "inr")
    expect(a["in_range"]["W1"]["count"] == 19 and a["in_range"]["W2"]["count"] == 20, "in-range counts: 1.10 is inside, 1.1000001 outside (19 of 20 in W1, 20 of 20 in W2)")
    # 6. an incomplete window: conditions null
    PD = make(lambda r, e, s: 1.0 + (0.10 if e <= 15 else 0.05))
    del PD["r3"][27]
    a = arm_arithmetic(PD, runs, MID4, 3, "inc")
    expect(a["hypothesis_D"]["condition_true"] is None and a["hypothesis_D"]["condition_false"] is None and a["windows"]["D_W2"]["complete"] is False and a["windows"]["D_W2"]["missing"] == [["r3", 27]], "a missing run-checkpoint: window incomplete, conditions null")
    # 7. the plumbing against test B: the part of test B gives u_law and v of b.json
    b = json.load(open(f"{ROOT}/results/lab/cloth_mid4_seeds03/values/b.json"))
    data_ref = L.Data(STAGE_PARTS)
    data_b = L.Data([AB.B_PART])
    ref = DS.reference_numbers(json.load(open(f"{ROOT}/results/cloth_sim_exp/results_seeds.json")))
    W = {s: (L.weights(len(data_ref.reference_part(s).arr(s, "px/real")), L.B_RATIO, s), L.weights(len(data_ref.reference_part(s).arr(s, "px/real")), L.B_MEAN, s)) for s in data_ref.sizes}
    labs = ["mid4_s0_e15", "mid4_s3_e14"]
    dr = collect_l(data_b, labs, W)
    worst = 0.0
    cells = 0
    for lab in labs:
        c = label_cols(dr[lab], ref)
        for size, cc in c.items():
            for key in ("P_roll", "P_1", "E1", "u_law_roll", "u_law_one", "v"):
                if key in cc:
                    for part in ("value", "lo", "hi"):
                        worst, cells = max(worst, abs(cc[key][part] - b["columns"][lab][size][key][part])), cells + 1
    expect(cells > 200 and worst <= 1e-9, f"test B part: u_law, v, P, E1 (value, lo, hi) of two labels equal b.json ({cells} numbers, largest difference {worst:.1e})")
    # 8. end to end with stand-in parts (the same arrays under the names of the new labels); the values have no meaning, the structure is checked
    tmp = mk("longer_standin_")
    parts = make_standin_parts(tmp)
    out = os.path.join(tmp, "res")
    doc = analyze(parts, out, os.path.join(tmp, "no_train"), allow_partial=False, figures=False, ref_parts=STAGE_PARTS)
    d = json.load(open(os.path.join(out, "values", "longer.json")))
    expect(d["partial"] is False and d["mid4"]["P_roll"]["hypothesis_D"]["condition_true"] is not None, "stand-in parts: complete, conditions computed")
    expect(d["mid4"]["P_roll"]["r_F"]["defined"] is False, "stand-in parts (the same arrays at every epoch): r_F not defined")
    expect(abs(d["mid4"]["P_roll"]["r_D"]["band"]["value"] - 1.0) < 1e-9, "stand-in parts: r_D = 1")
    expect(d["mid4"]["H_L3_and_classes"]["complete"] is True and d["mid4"]["H_L3_and_classes"].get("H_L3") is not None, "stand-in parts: H-L3 over eight run-checkpoints")
    expect(os.path.exists(os.path.join(out, "tables_longer.md")), "tables_longer.md written")
    # 9. the additions of edition g: GPU names, the records of the training place
    expect(short_gpu("NVIDIA GeForce RTX 3090 Ti") == "RTX 3090 Ti" and short_gpu("NVIDIA L4") == "L4" and short_gpu(None) is None, "short GPU names")
    expect(cuda_of_version("2.14.1+cu130") == "13.0" and cuda_of_version("2.3.0+cu121") == "12.1" and cuda_of_version("2.3.0") is None and fmt_diff({"diff": 0.00028, "cell": "c"}).startswith("2.800e-04") and fmt_diff(None) == "–", "CUDA of a torch build from its version string; the VL4 difference as text")
    rp, cp = split_parts(["/x/part_mid4_s0.npz", "/x/part_ctrl.npz", "/x/part_ctrl_gpu1.npz", "/x/part_all9_s1.npz"])
    expect(rp == ["/x/part_mid4_s0.npz", "/x/part_all9_s1.npz"] and cp == ["/x/part_ctrl.npz", "/x/part_ctrl_gpu1.npz"], "split_parts: run parts and the control parts of GPU 0 and GPU 1")
    logf = os.path.join(tmp, "chain.log")
    open(logf, "w").write("[2026-11-18T14:54:55Z] train chain start: out x\n[2026-11-18T14:54:55Z] GPU 1 (NVIDIA GeForce RTX 3090) memory free 23720 MiB, needs 21000; GPU 0 is not used\n"
                          "[2026-11-18T14:54:55Z] run mid4:0 command: python a\n[2026-11-18T16:12:33Z] train chain start: out x\n[2026-11-18T16:12:33Z] GPU 0 (NVIDIA GeForce RTX 3090 Ti) memory free 1 MiB, needs 2\n"
                          "[2026-11-18T16:12:33Z] run mid4:3 command: python b\n[2026-11-12T10:52:47Z] seed 1 command: python c\n")
    pl = parse_chain_log(logf)
    expect(pl[("mid4", 0)]["gpu_name"] == "NVIDIA GeForce RTX 3090" and pl[("mid4", 0)]["gpu_index"] == 1 and pl[("mid4", 3)]["gpu_name"] == "NVIDIA GeForce RTX 3090 Ti" and pl[("mid4", 1)]["gpu_index"] == 0 and len(pl) == 3,
           "chain log: the GPU line before the command lines of the same start; a new start resets it")
    expect(parse_chain_log(os.path.join(tmp, "no_such.log")) == {}, "a missing chain log gives no record")
    l4 = os.path.join(tmp, "l4")
    os.makedirs(os.path.join(l4, "evidence", "all9_s1"))
    open(os.path.join(l4, "driver_all9_s1.log"), "w").write("[driver ml-all9-s1 2026-11-18T16:36:08Z] run 20261118T163608Z: all9_s1 on ml-all9-s1; code tar 8f8c\n")
    open(os.path.join(l4, "exec_20261118T163608Z.log"), "w").write("[16:36:52 +0s] Python 3.12.12\n[16:37:11 +19s] deps ok 2.14.1+cu130 0.29.1+cu130 NVIDIA L4 1.33.0\n")
    cpl = colab_place(1, l4)
    expect(bool(cpl) and cpl["torch"] == "2.14.1+cu130" and cpl["torchvision"] == "0.29.1+cu130" and cpl["gpu_name"] == "NVIDIA L4" and cpl["python"] == "3.12.12" and "vm_log" in cpl["source"] and cpl["source"]["run_id"] == "20261118T163608Z" and cpl["cuda_of_the_torch_build"] == "13.0",
           "Colab place from the lines the VM printed at its start")
    json.dump({"made_utc": "t", "gpu": "NVIDIA L4, 580.1, 23034 MiB, 5 MiB", "torch_cuda_cudnn": "2.14.1+cu130 13.0 91002", "python": "3.12.12", "packages": {"torch": "2.14.1+cu130", "torchvision": "0.29.1+cu130"}}, open(os.path.join(l4, "evidence", "all9_s1", "evidence.json"), "w"))
    cpl = colab_place(1, l4)
    expect(cpl["driver_version"] == "580.1" and cpl["cuda_of_the_torch_build"] == "13.0" and "vm_evidence" in cpl["source"] and "vm_log" not in cpl["source"], "Colab place: the VM's own evidence file wins over the start lines")
    expect(colab_place(2, l4) is None, "a Colab run without a driver log has no place (nothing guessed)")
    trd = os.path.join(tmp, "train_places")
    os.makedirs(trd)
    json.dump({"cuda_device": "cuda:0", "gpu_index": 0, "name": "NVIDIA GeForce RTX 3090 Ti", "driver_version": "580.196.07", "made_utc": "t"}, open(os.path.join(trd, "gpu_mid4_s1.json"), "w"))
    tpl = training_places(trd, l4, {"new": logf, "original_b": logf, "original_stage1": logf})
    r = tpl["runs"]
    expect(r["mid4_s1"]["gpu_name"] == "NVIDIA GeForce RTX 3090 Ti" and "two seeds" in r["mid4_s1"]["where"] and r["mid4_s0"]["gpu_name"] == "NVIDIA GeForce RTX 3090" and r["mid4_s3"]["gpu_index"] == 0
           and r["all9_s1"]["torch"] == "2.14.1+cu130" and "Colab" in r["all9_s1"]["where"], "training places: pair record, chain log, Colab")
    expect(r["mid4_s2"]["gpu_name"] is None and "no record" in r["mid4_s2"]["reason"] and r["all9_s2"]["gpu_name"] is None, "a run without any record: GPU null and the reason")
    expect(tpl["original_checkpoints"][0]["gpu_name"] == "NVIDIA GeForce RTX 3090" and tpl["original_checkpoints"][2]["gpu_name"] is None, "originals: seed 0 from the log, seed 2 not in that log -> null with a reason")
    sw = tpl["local_software"]
    expect(bool(sw["torch"]) and bool(sw["torchvision"]) and bool(sw["cuda_of_the_torch_build"]) and bool(sw["python"]) and r["mid4_s0"]["torch"] == sw["torch"],
           f"local software read from the files of envs/dino_wm: torch {sw['torch']}, torchvision {sw['torchvision']}, CUDA of the build {sw['cuda_of_the_torch_build']}, python {sw['python']}")
    # 10. two evaluation GPUs end to end: stand-in parts of seeds 0, 2 and all9 seed 2 on GPU A, seeds 1, 3 and all9 seed 1 on GPU B; one control part and one VL4 record per GPU
    A, B = "NVIDIA GeForce RTX 3090 Ti", "NVIDIA GeForce RTX 3090"
    gp = {"part_mid4_s0.npz": A, "part_mid4_s2.npz": A, "part_mid4_s1.npz": B, "part_mid4_s3.npz": B, "part_all9_s1.npz": B, "part_all9_s2.npz": A}
    tmp2 = mk("longer_standin2_")
    parts2 = make_standin_parts(tmp2, gpus=gp)
    for fname, gpu in (("part_ctrl.npz", A), ("part_ctrl_gpu1.npz", B)):
        z = np.load(AB.B_PART)
        new = {k: z[k] for k in z.files if k != "meta"}
        m = json.loads(str(z["meta"]))
        m["gpu_name"] = gpu
        new["meta"] = np.array(json.dumps(m))
        np.savez(os.path.join(tmp2, fname), **new)
        parts2.append(os.path.join(tmp2, fname))
    out2 = os.path.join(tmp2, "res")
    os.makedirs(os.path.join(out2, "values"))
    json.dump({"pass": True, "largest_abs_diff_of_the_condition_measures": 1e-4, "labels": ["a"], "parts": [{"path": "x/part_ctrl.npz", "gpu_name": A}]}, open(os.path.join(out2, "values", "vl4.json"), "w"))
    json.dump({"pass": False, "largest_abs_diff_of_the_condition_measures": 0.5, "labels": ["a"], "parts": [{"path": "x/part_ctrl_gpu1.npz", "gpu_name": B}]}, open(os.path.join(out2, "values", "vl4_gpu1.json"), "w"))
    analyze(parts2, out2, os.path.join(tmp2, "no_train"), allow_partial=False, figures=False, ref_parts=STAGE_PARTS, l4_dir=l4, chain_logs={"new": logf, "original_b": logf, "original_stage1": logf})
    d2 = json.load(open(os.path.join(out2, "values", "longer.json")))
    ev = d2["evaluation"]
    expect(ev["runs"]["mid4L_s0"]["gpu_name"] == A and ev["runs"]["mid4L_s1"]["gpu_name"] == B and ev["runs"]["all9_s2"]["gpu_name"] == A and all(v["one_gpu"] for v in ev["runs"].values()), "evaluation: the GPU of every run from the meta of its part")
    expect(sorted(ev["gpus_in_use"]) == sorted([A, B]) and ev["gpus_without_control_part"] == [] and ev["gpus_without_vl4_record"] == [] and len([p for p in ev["parts"] if p["kind"] == "control"]) == 2,
           "evaluation: both GPUs in use, each with a control part and a VL4 record; both control parts listed")
    v4 = d2["checks"]["VL4_evaluation_gpus"]["records"]
    expect(v4[A]["pass"] is True and v4[B]["pass"] is False and d2["checks"]["VL4_evaluation_gpu"]["pass"] is True, "VL4: a record per GPU; the old entry is values/vl4.json")
    c = d2["rerun_control"]["cells"]
    expect(c["s0_e14"]["control_part"]["path"].endswith("part_ctrl.npz") and c["s0_e14"]["control_gpu"] == A == c["s0_e14"]["evaluation_gpu"] and c["s3_e14"]["control_part"]["path"].endswith("part_ctrl_gpu1.npz") and c["s3_e14"]["control_gpu"] == B,
           "VL3: a retrained label is compared with the control part of the GPU that evaluated it")
    expect(c["s0_e14"]["same_gpu"] is not None and c["s3_e14"]["same_gpu"] is not None and c["s1_e15"]["same_gpu"] is None and "is not in" in c["s1_e15"]["same_gpu_missing_reason"],
           "VL3: seeds 0 and 3 have control labels in the stand-in control parts; seed 1 has none (the reason is written)")
    expect(c["s0_e14"]["new_run_trained_on"] == B and c["s0_e14"]["original_trained_on"] == B and c["s3_e14"]["new_run_trained_on"] == A, "VL3 cells name where the new run and the original were trained (from the records)")
    expect(d2["labels"]["mid4L_s1_e10"]["gpu_name"] == B and set(d2["training_place"]["runs"]) == {"mid4_s0", "mid4_s1", "mid4_s2", "mid4_s3", "all9_s1", "all9_s2"}, "labels carry their GPU; the training place of the six runs is there")
    tbl = open(os.path.join(out2, "tables_longer.md")).read()
    rm(tmp2)
    expect("## Evaluation GPU" in tbl and "## Training place of every run" in tbl and "control part evaluated on" in tbl and "| VL4 of RTX 3090 Ti |" in tbl and "| VL4 of RTX 3090 |" in tbl, "tables: evaluation GPU, training place, VL3 GPU columns, VL4 per GPU")
    # 11. every run on one GPU with its control part (the situation before GPU 1): the same control as analyze_longer.py, no GPU without a control part
    tmp3 = mk("longer_standin3_")
    parts3 = make_standin_parts(tmp3, gpus={f: A for f in gp})
    z = np.load(AB.B_PART)
    new = {k: z[k] for k in z.files if k != "meta"}
    m = json.loads(str(z["meta"]))
    m["gpu_name"] = A
    new["meta"] = np.array(json.dumps(m))
    np.savez(os.path.join(tmp3, "part_ctrl.npz"), **new)
    parts3.append(os.path.join(tmp3, "part_ctrl.npz"))
    analyze(parts3, os.path.join(tmp3, "res"), os.path.join(tmp3, "no_train"), allow_partial=False, figures=False, ref_parts=STAGE_PARTS, l4_dir=l4, chain_logs={"new": logf, "original_b": logf, "original_stage1": logf})
    d3 = json.load(open(os.path.join(tmp3, "res", "values", "longer.json")))
    c3 = d3["rerun_control"]["cells"]
    expect(d3["evaluation"]["gpus_without_control_part"] == [] and d3["evaluation"]["control_gpus"] == [A] and c3["s0_e14"]["same_gpu"] is not None and c3["s3_e15"]["same_gpu"] is not None and c3["s0_e14"]["control_gpu"] == A, "one GPU: the control part of that GPU is used")
    check_same = [c3[k]["same_gpu"]["P_roll"]["max_abs"] for k in ("s0_e14", "s3_e14")] == [c["s0_e14"]["same_gpu"]["P_roll"]["max_abs"], c["s3_e14"]["same_gpu"]["P_roll"]["max_abs"]]
    expect(check_same, "same stand-in arrays: the same-GPU differences do not depend on how many GPUs the parts come from")
    rm(tmp3)
    # 12. the L3 fix: the GPU that made the tokens, the marks of the VL3 values, the rerun noise counted by tensor, the training environment of the two gaps, VL5 that fails alone
    # 12a. where the tokens are made (predictor_multi.py) and how a record names that GPU
    rule = token_rule_record()
    expect(rule is not None and rule["lines"]["encoder_built_on_the_first_device"]["line"] < rule["lines"]["training_split_encoded_with_it"]["line"] and "devs[0]" in rule["lines"]["other_splits_encoded_with_it"]["text"],
           f"token rule: the lines of predictor_multi.py that build the encoder on devs[0] and encode every split with it are found (lines {[v['line'] for v in (rule or {'lines': {}})['lines'].values()]})")
    expect(token_rule_record(path=logf) is None, "token rule: a file without those lines gives None (then no run is given a token GPU)")
    expect(option_of("python x --seeds 1,2 --devices cuda:0,cuda:1 --token_devices cuda:0,cpu --tf32", "--devices") == "cuda:0,cuda:1" and option_of("python x --seeds 1", "--devices") is None
           and option_of("python x --token_devices cuda:0,cpu", "--devices") is None and option_of("python x --token_devices cuda:0,cpu", "--token_devices") == "cuda:0,cpu", "option_of: the value after an option name. --token_devices is not --devices. None when the option is missing")
    g1 = {"cuda:0": {"gpu_name": "NVIDIA GeForce RTX 3090", "gpu_index": 1}}
    g2 = {"cuda:0": {"gpu_name": "GPU A", "gpu_index": 0}, "cuda:1": {"gpu_name": "GPU B", "gpu_index": 1}}
    t1 = token_gpu("cuda:0", g1, rule, {"x": 1}, "cuda:0,cpu")
    expect(t1["gpu_name"] == "NVIDIA GeForce RTX 3090" and t1["gpu_index"] == 1 and t1["cuda_device"] == "cuda:0" and t1["token_devices_argument"] == "cuda:0,cpu" and t1["source"] == {"x": 1}, "token GPU of a one-GPU process: the GPU that cuda:0 is")
    expect(token_gpu("cuda:0,cuda:1", g2, rule, {})["gpu_name"] == "GPU A" and token_gpu("cuda:1,cuda:0", g2, rule, {})["gpu_name"] == "GPU B" and token_gpu("cuda:0,cuda:1", g2, rule, {}, "cuda:1,cpu")["gpu_name"] == "GPU A",
           "token GPU of a two-GPU process: the first device of --devices (not the second, and --token_devices does not change it)")
    nr = [token_gpu(None, g1, rule, {}), token_gpu("cuda:0", g1, None, {}), token_gpu("cuda:3", g1, rule, {})]
    expect(all(x["gpu_name"] is None and x.get("reason") for x in nr) and "no --devices" in nr[0]["reason"], "token GPU: no --devices argument, no rule or an unknown device gives None and the reason (nothing guessed)")
    # 12b. the places of a stand-in that has the real arrangement: seeds 0 and 3 one GPU (RTX 3090), seeds 1 and 2 one process on two GPUs, all9 on a Colab L4, the originals on RTX 3090
    s12 = mk("longer_places_")

    def put(path, text):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        open(path, "w").write(text)
    one = "python repro/colab/predictor_multi.py a b c --seeds %d --devices cuda:0 --token_devices cuda:0,cpu --tf32"
    gl = "[2026-11-12T10:00:00Z] GPU 1 (NVIDIA GeForce RTX 3090) memory free 1 MiB, needs 2; GPU 0 is not used\n"
    put(os.path.join(s12, "new.log"), "[2026-11-18T14:54:55Z] train chain start: x\n" + gl + "[2026-11-18T14:54:55Z] run mid4:0 command: " + one % 0 + "\n[2026-11-18T16:12:33Z] train chain start: x\n" + gl
        + "[2026-11-18T16:12:33Z] run mid4:3 command: " + one % 3 + "\n")
    put(os.path.join(s12, "orig_b.log"), "[2026-11-12T18:27:32Z] train chain start: x\n" + gl + "[2026-11-12T18:27:35Z] seed 0 command: " + one % 0 + "\n[2026-11-12T18:27:35Z] seed 3 command: " + one % 3 + "\n")
    put(os.path.join(s12, "orig_s1.log"), "[2026-11-12T10:49:17Z] launcher\n" + gl + "[2026-11-12T10:52:47Z] seed 1 command: " + one % 1 + "\n[2026-11-12T10:52:47Z] seed 2 command: " + one % 2 + "\n")
    trd2 = os.path.join(s12, "train")
    put(os.path.join(trd2, "gpu_mid4_s1.json"), json.dumps({"cuda_device": "cuda:0", "gpu_index": 0, "name": "NVIDIA GeForce RTX 3090 Ti", "driver_version": "580", "made_utc": "t"}))
    put(os.path.join(trd2, "gpu_mid4_s2.json"), json.dumps({"cuda_device": "cuda:1", "gpu_index": 1, "name": "NVIDIA GeForce RTX 3090", "driver_version": "580", "made_utc": "t"}))
    put(os.path.join(trd2, "pair", "params_mid4_s1_mid4_s2.json"), json.dumps({"names": ["mid4_s1", "mid4_s2"], "cuda_visible_devices": "0,1", "made_utc": "t",
        "pair_cmd_tokens": ["python", "x.py", "--seeds", "1,2", "--devices", "cuda:0,cuda:1", "--token_devices", "cuda:0,cuda:1", "--tf32"]}))
    l42 = os.path.join(s12, "l4")
    for sd in (1, 2):
        put(os.path.join(l42, f"driver_all9_s{sd}.log"), f"[driver ml-all9-s{sd} 2026-11-18T16:36:08Z] run 2026111{sd}T163608Z: all9_s{sd} on ml-all9-s{sd}; code tar 8f8c\n"
            f"[16:39:40 +168s] training command: python repro/colab/predictor_multi.py /content/up/slim.pt /content/data /content/out --seeds {sd} --devices cuda:0 --token_devices cuda:0,cpu --tf32\n")
        put(os.path.join(l42, f"exec_2026111{sd}T163608Z.log"), "[16:36:52 +0s] Python 3.12.12\n[16:37:11 +19s] deps ok 2.14.1+cu130 0.29.1+cu130 NVIDIA L4 1.33.0\n")
    tp12 = training_places(trd2, l42, {"new": os.path.join(s12, "new.log"), "original_b": os.path.join(s12, "orig_b.log"), "original_stage1": os.path.join(s12, "orig_s1.log")})
    r12, o12, ps12 = tp12["runs"], tp12["original_checkpoints"], tp12["per_seed"]
    expect([r12[f"mid4_s{k}"]["token_gpu"]["gpu_name"] for k in range(4)] == ["NVIDIA GeForce RTX 3090", "NVIDIA GeForce RTX 3090 Ti", "NVIDIA GeForce RTX 3090 Ti", "NVIDIA GeForce RTX 3090"]
           and [r12[f"mid4_s{k}"]["gpu_name"] for k in range(4)] == ["NVIDIA GeForce RTX 3090", "NVIDIA GeForce RTX 3090 Ti", "NVIDIA GeForce RTX 3090", "NVIDIA GeForce RTX 3090"]
           and r12["mid4_s2"]["token_gpu"]["devices_argument"] == "cuda:0,cuda:1" and "pair_params" in r12["mid4_s2"]["token_gpu"]["source"] and "chain_log" in r12["mid4_s0"]["token_gpu"]["source"],
           "token GPU per run: one-GPU runs from the chain log, the two-seed process from its params and GPU records (seed 2 trains on cuda:1 = RTX 3090, its tokens are made on cuda:0 = RTX 3090 Ti)")
    expect(r12["all9_s1"]["token_gpu"]["gpu_name"] == "NVIDIA L4" and r12["all9_s2"]["token_gpu"]["devices_argument"] == "cuda:0" and r12["all9_s1"]["token_gpu"]["source"]["driver_log"]["command_line"] == 2
           and all(o12[k]["token_gpu"]["gpu_name"] == "NVIDIA GeForce RTX 3090" and o12[k]["token_gpu"]["devices_argument"] == "cuda:0" for k in range(4)), "token GPU: the Colab run (the training command line of the driver log, the VM's GPU), the original runs (their chain logs)")
    expect(ps12[0]["marks"] == [] and ps12[3]["marks"] == [] and ps12[0]["training_gpu_kind_differs"] is False and ps12[0]["token_gpu_kind_differs"] is False, "marks: seeds 0 and 3 (the original's GPU kind for training and tokens) have none")
    expect(ps12[1]["marks"] == ["GPU kind differs (RTX 3090 Ti)", "the GPU that made the tokens differs (RTX 3090 Ti)"] and ps12[1]["training_gpu_kind_differs"] is True, "marks: seed 1 (trained and tokens on RTX 3090 Ti, the original on RTX 3090)")
    expect(ps12[2]["marks"] == ["the GPU that made the tokens differs (RTX 3090 Ti)"] and ps12[2]["training_gpu_kind_differs"] is False and ps12[2]["token_gpu_kind_differs"] is True, "marks: seed 2 (trained on RTX 3090 like the original, tokens made on RTX 3090 Ti)")
    expect(tpl["per_seed"][2]["training_gpu_kind_differs"] is None and tpl["per_seed"][2]["marks"] == [] and "training_gpu_kind_differs" in tpl["per_seed"][2]["undecided"], "marks: a seed without a record of its GPU is undecided and has no mark (nothing guessed)")
    # 12c. the weight comparison is by tensor (the file bytes are not used)
    try:
        import torch
    except Exception:
        torch = None
    if torch is not None:
        wd = mk("longer_weights_")

        def state(bump=0.0):
            gg = torch.Generator().manual_seed(0)
            st = {"model_name": "m", "epoch": 1, "predictor": {"w": torch.randn(3, 3, generator=gg), "b": torch.zeros(3)}, "action_encoder": {"w": torch.ones(2, 2)}, "proprio_encoder": {"w": torch.ones(2)}}
            st["predictor"]["w"][0, 0] += bump
            return st
        pa, pb, pc = (os.path.join(wd, x) for x in ("a.pt", "b_other_name.pt", "c.pt"))
        torch.save(state(), pa)
        torch.save(state(), pb)
        torch.save(state(0.5), pc)
        ce, cd = weight_comparison(pa, pb), weight_comparison(pa, pc)
        expect(ce["n_tensors_compared"] == 4 and ce["n_tensors_equal"] == 4 and ce["n_tensors_bit_identical"] == 4 and ce["all_tensors_equal"] is True and ce["max_abs_difference"] == 0.0,
               f"weight comparison: the same tensors saved under two file names are equal tensor by tensor (4 of 4). The file sha256 is equal: {sha256(pa) == sha256(pb)}. The file bytes are not used.")
        expect(cd["n_tensors_compared"] == 4 and cd["n_tensors_equal"] == 3 and cd["n_tensors_different"] == 1 and cd["all_tensors_equal"] is False and abs(cd["max_abs_difference"] - 0.5) < 1e-6 and cd["most_different"][0]["tensor"] == "predictor.w"
               and weight_difference(pa, pc) == cd["max_abs_difference"] and cd["by_module"]["predictor"]["n_equal"] == 1, "weight comparison: one changed tensor: 3 of 4 equal, the largest difference 0.5 in predictor.w, the same number as weight_difference")
        real = {sd: (ORIG_STATE[(sd, 15)], f"{ROOT}/runs/lab/cloth_mid4_longer/train/out/train_cloth_sim_h1f5_mid4_s{sd}_ep15.pt") for sd in (1, 2)}
        if all(os.path.exists(x) for v in real.values() for x in v):
            c2, c1 = weight_comparison(*real[2]), weight_comparison(*real[1])
            expect(c2["n_tensors_compared"] == 73 and c2["all_tensors_equal"] is True and sha256(real[2][0]) != sha256(real[2][1]), "real checkpoints, seed 2 epoch 15: 73 of 73 tensors equal although the file sha256 differs")
            expect(c1["n_tensors_compared"] == 73 and c1["all_tensors_equal"] is False and 0 < c1["n_tensors_equal"] < 73 and c1["max_abs_difference"] > 0.1, "real checkpoints, seed 1 epoch 15: the tensors differ (largest difference above 0.1)")
    # 12d. the rerun noise: hand-made cells of the real arrangement (seeds 0 and 3 the original's conditions, seed 1 another training GPU, seed 2 another GPU for the tokens)
    RA, RB = "NVIDIA GeForce RTX 3090", "NVIDIA GeForce RTX 3090 Ti"
    fake = {"runs": {f"mid4_s{k}": {"gpu_name": (RB if k == 1 else RA), "token_gpu": {"gpu_name": (RB if k in (1, 2) else RA)}} for k in range(4)}, "original_checkpoints": {k: {"gpu_name": RA, "token_gpu": {"gpu_name": RA}} for k in range(4)}}
    pseed = per_seed_gpus(fake)

    def mkcell(sd, ep, n_eq=73, mx=0.0, noise=None, marks=(), n=73):
        sg = None
        if noise is not None:
            mm = lambda v, k: {"max_abs": v, "mean_abs": v / 2, "worst_size": "a125", "by_size": {}, "n_sizes": k}
            sg = {"label": f"mid4_s{sd}_e{ep}", "P_roll": mm(noise[0], 9), "P_1": mm(noise[1], 9), "u_law_roll": mm(noise[2], 4), "u_law_one": mm(noise[3], 4)}
        tn = {"n_tensors_compared": n, "n_tensors_equal": n_eq, "n_tensors_different": n - n_eq, "all_tensors_equal": bool(n_eq == n), "max_abs_difference": mx}
        c = {"weights": {"sha256_equal": bool(sd in (0, 3)), "max_abs_tensor_difference": mx, "tensors": tn}, "same_gpu": sg, "marks": list(pseed[sd]["marks"]), "evaluation_gpu": RA}
        if sg is None:
            c["same_gpu_missing_reason"] = "no control label"
        return c
    cells = {"s0_e10": mkcell(0, 10), "s0_e14": mkcell(0, 14, noise=(0, 0, 0, 0)), "s0_e15": mkcell(0, 15, noise=(0, 0, 0, 0)), "s1_e10": mkcell(1, 10, 1, 0.245), "s1_e15": mkcell(1, 15, 1, 0.231, noise=(0.031, 0.0079, 0.066, 0.098)),
             "s2_e10": mkcell(2, 10), "s2_e15": mkcell(2, 15, noise=(0, 3.2e-7, 0, 0)), "s3_e10": mkcell(3, 10), "s3_e14": mkcell(3, 14, 70, 0.01, noise=(0.002, 0, 0, 0)), "s3_e15": mkcell(3, 15, noise=(0, 0, 0, 0))}
    rn = rerun_noise(cells, pseed)
    expect(rn["seeds_included"] == [0, 2, 3] and list(rn["seeds_left_out"]) == ["1"] and "RTX 3090 Ti" in rn["seeds_left_out"]["1"] and "72 of 73 tensors differ" in rn["seeds_left_out"]["1"] and "0.245" in rn["seeds_left_out"]["1"],
           "rerun noise: seeds 0, 2, 3 go in and seed 1 is left out. The reason is another training GPU kind, and 72 of 73 tensors differ (largest 0.245).")
    expect(rn["seed_decisions"]["2"]["included"] is True and "every tensor" in rn["seed_decisions"]["2"]["reason"] and rn["seed_decisions"]["2"]["marks"] == ["the GPU that made the tokens differs (RTX 3090 Ti)"]
           and not cells["s2_e10"]["weights"]["sha256_equal"] and not cells["s2_e15"]["weights"]["sha256_equal"], "rerun noise: seed 2 goes in on its tensors (equal in every tensor) although the file sha256 of both checkpoints differs. It keeps its mark.")
    expect(rn["seed_decisions"]["3"]["included"] is True and rn["seed_decisions"]["3"]["all_tensors_equal"] is False, "rerun noise: a seed of the original's GPU kinds goes in whatever its tensors are (its differences are the noise)")
    expect(set(rn["cells"]) == {"s0_e10", "s0_e14", "s0_e15", "s2_e10", "s2_e15", "s3_e10", "s3_e14", "s3_e15"} and rn["cells"]["s2_e15"]["marks"] == ["the GPU that made the tokens differs (RTX 3090 Ti)"] and rn["cells"]["s0_e10"]["same_gpu"] is None
           and rn["cells"]["s0_e10"]["same_gpu_missing_reason"] == "no control label", "rerun noise: the cells of the seeds that went in (a run-checkpoint without a control label is listed with the reason)")
    sm = rn["summary"]
    expect(sm["n_cells"] == 8 and sm["n_cells_with_same_gpu_values"] == 5 and sm["n_cells_without_same_gpu_values"] == 3 and sm["n_values"] == 5 * 26 and sm["largest_abs_difference"]["all"] == 0.002 and sm["largest_abs_difference"]["P_1"] == 3.2e-7
           and sm["largest_abs_difference"]["P_roll"] == 0.002 and sm["largest_at"] == {"cell": "s3_e14", "measure": "P_roll", "size": "a125"} and sm["tensors"]["n_cells"] == 8 and sm["tensors"]["n_tensors_compared"] == 8 * 73
           and sm["tensors"]["n_tensors_equal"] == 8 * 73 - 3, "rerun noise: the summary (largest absolute difference and where, 5 of 8 cells with values, 130 values, tensors compared and equal)")
    c_b = {k: dict(v) for k, v in cells.items()}
    c_b["s2_e15"] = mkcell(2, 15, 72, 1e-6, noise=(0, 3.2e-7, 0, 0))
    rn_b = rerun_noise(c_b, pseed)
    expect(rn_b["seeds_included"] == [0, 3] and "1 of 73 tensors differ" in rn_b["seeds_left_out"]["2"] and "epoch 15" in rn_b["seeds_left_out"]["2"] and "tokens were made on RTX 3090 Ti" in rn_b["seeds_left_out"]["2"],
           "rerun noise: seed 2 with one differing tensor at epoch 15 is left out (the tokens were made on another GPU kind and the tensors are not all equal)")
    c_c = {k: dict(v) for k, v in cells.items()}
    for k in ("s2_e10", "s2_e15"):
        c_c[k] = dict(c_c[k], weights=dict(c_c[k]["weights"], tensors=None))
    rn_c = rerun_noise(c_c, pseed)
    expect(rn_c["seeds_included"] == [0, 3] and "not compared" in rn_c["seeds_left_out"]["2"], "rerun noise: seed 2 without a tensor comparison (no torch) is left out, not guessed in")
    rn_d = rerun_noise(cells, per_seed_gpus({"runs": {}, "original_checkpoints": {}}))
    expect(rn_d["seeds_included"] == [] and set(rn_d["seeds_left_out"]) == {"0", "1", "2", "3"} and all("not in the records" in v for v in rn_d["seeds_left_out"].values()), "rerun noise: seeds without a record of their GPUs are left out (nothing guessed)")
    # 12e. the training environment text of the two gaps is made from training_place. Other records give other words.
    fk = {"runs": {"all9_s1": {"gpu_name": "NVIDIA L4", "where": "Colab L4 session x", "torch": "9.1.1+cu999", "torchvision": "9.2"}, "all9_s2": {"gpu_name": "NVIDIA L4", "where": "Colab L4 session y", "torch": "9.1.1+cu999", "torchvision": "9.2"},
                    "mid4_s0": {"gpu_name": RA, "where": "local, one process on one GPU", "torch": "8.8.8", "torchvision": "8.9"}, "mid4_s1": {"gpu_name": RB, "where": "local, two seeds", "torch": "8.8.8", "torchvision": "8.9"}, "mid4_s2": {"gpu_name": None, "where": None}},
          "original_checkpoints": {0: {"gpu_name": RA}, 1: {"gpu_name": RA}}, "local_software": {"torch": "8.8.8"}}
    env = training_environment(fk, {"text": "ROW TEXT"})
    stu, ste = env["untrained_gap"]["statement"], env["episode_count_gap"]["statement"]
    expect("9.1.1+cu999" in stu and "8.8.8" in stu and "Colab L4" in stu and "local RTX 3090 and RTX 3090 Ti" in stu and "ROW TEXT" in stu and "2.14.1" not in stu and "2.3.0" not in stu and stu.startswith("The comparison of all9 with the other arms contains the difference in training GPU kind and torch version."),
           "untrained gap statement: the GPUs and torch versions are those of training_place (no version is written in the code), the design row is quoted")
    expect("9.1.1+cu999" in ste and "8.8.8" in ste and "ROW TEXT" not in ste and ste.startswith("The comparison of all9 with the other arm (mid4) contains the difference in training GPU kind and torch version.") and env["episode_count_gap"]["mid4_30_epochs"]["runs_without_record"] == ["mid4_s2"]
           and env["untrained_gap"]["first_version_arms"]["torch"] is None and training_environment(None) is None, "episode-count gap statement: all9 against the 30-epoch mid4 runs. A run without a record is listed and not counted. Without training_place there is no environment.")
    dr = design_gpu_row()
    expect(dr is not None and "Colab L4" in dr["text"], "the design row 'GPU type' (existing runs of the first version) is read from the multisize design")
    # 12f. the end-to-end stand-in documents have the new keys and sections
    cd_ = d["gaps"]
    expect("statement" in cd_["untrained_gap_training_environment"] and "statement" in cd_["episode_count_gap_training_environment"] and set(d["training_place"]["per_seed"]) == {"0", "1", "2", "3"} and "token_rule" in d["training_place"]
           and "rerun_noise" in d["rerun_control"] and "tensor_comparison" in d["rerun_control"], "stand-in document: gaps.*_training_environment, training_place.per_seed and token_rule, rerun_control.rerun_noise and tensor_comparison are there")
    expect(tbl.count("contains the difference in training GPU kind and torch version") == 2 and "## Rerun noise (VL3)" in tbl and "Training GPU and the GPU that made the tokens, per seed" in tbl and "| marks |" in tbl and "tensors equal / compared" in tbl,
           "tables: the training-environment statement under both gap headings, the rerun noise section, the per-seed GPU table, the marks and tensor columns of the VL3 table")
    # 12g. VL5 fails alone: E1 (or P_1) of a trained size outside the VB1 bounds in one run-checkpoint changes no value of the decisions (D, dP, windows, classes, conditions). The input: the stand-in parts with the rollout pixel
    # counts of every label scaled by a factor that depends on seed and epoch (so that D, dP and the ratios are not constants), then one array of one label changed.
    wd5 = mk("longer_wavy_")
    wparts = []
    for pth in parts:
        z5 = np.load(pth)
        new5 = {k: z5[k] for k in z5.files}
        for lab in json.loads(str(z5["meta"]))["models"]:
            mm5 = re.match(r".*_s(\d+)_e(\d+)$", lab)
            f5 = 1.0 + 0.02 * (((int(mm5.group(2)) * 7 + 3 * int(mm5.group(1))) % 11) - 5) / 5
            for k in [k for k in new5 if k.endswith(f"/px/{lab}")]:
                new5[k] = new5[k] * f5
        np.savez(os.path.join(wd5, os.path.basename(pth)), **new5)
        wparts.append(os.path.join(wd5, os.path.basename(pth)))
    analyze(wparts, os.path.join(wd5, "res"), os.path.join(tmp, "no_train"), allow_partial=False, figures=False, ref_parts=STAGE_PARTS)
    base_doc = json.load(open(os.path.join(wd5, "res", "values", "longer.json")))
    bm = base_doc["mid4"]["P_roll"]
    lab5, size5 = "mid4L_s1_e12", "a060"
    base_row = base_doc["checks"]["VL5_trained_sizes"]["rows"][lab5]
    expect(bm["windows"]["F_W1"]["overall"]["value"] > 0 and bm["r_F"]["defined"] is True and 0 < bm["r_D"]["band"]["value"] and bm["windows"]["D_W1"]["n_values"] == 20 and bm["hypothesis_D"]["condition_true"] is not None
           and bm["hypothesis_F"]["undefined"] is False, f"VL5 input: the stand-in values are not constants (D_W1 {bm['windows']['D_W1']['overall']['value']:.4f}, dP_W1 {bm['windows']['F_W1']['overall']['value']:.4f}, r_D {bm['r_D']['band']['value']:.3f}, r_F {bm['r_F']['band']['value']:.3f})")
    expect(base_row["pass"] is True and base_row[size5]["E1_ok"] is True and base_row[size5]["P_1_ok"] is True, f"VL5 input: the run-checkpoint {lab5} passes VB1 in the input without the change (E1 {base_row[size5]['E1']:.3f} <= {base_row[size5]['E1_max']:.3f}, P_1 {base_row[size5]['P_1']:.3f})")

    def vl5_variant(key, factor, tag):
        vd = mk(f"longer_vl5_{tag}_")
        vparts = []
        for pth in wparts:
            if os.path.basename(pth) == "part_mid4_s1.npz":
                z5 = np.load(pth)
                new5 = {k: z5[k] for k in z5.files}
                new5[key] = new5[key] * factor
                np.savez(os.path.join(vd, "part_mid4_s1.npz"), **new5)
                vparts.append(os.path.join(vd, "part_mid4_s1.npz"))
            else:
                vparts.append(pth)
        analyze(vparts, os.path.join(vd, "res"), os.path.join(tmp, "no_train"), allow_partial=False, figures=False, ref_parts=STAGE_PARTS)
        out_doc = json.load(open(os.path.join(vd, "res", "values", "longer.json")))
        rm(vd)
        return out_doc
    same = lambda a, b: json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    de = vl5_variant(f"{size5}/z1/{lab5}", 3.0, "e1")
    re5 = de["checks"]["VL5_trained_sizes"]
    expect(re5["rows"][lab5]["pass"] is False and re5["rows"][lab5][size5]["E1_ok"] is False and re5["rows"][lab5][size5]["P_1_ok"] is True and re5["rows"][lab5][size5]["P_roll_ok"] is True
           and re5["n_pass"] == base_doc["checks"]["VL5_trained_sizes"]["n_pass"] - 1 and re5["n_rows"] == base_doc["checks"]["VL5_trained_sizes"]["n_rows"] and de["partial"] is False,
           f"VL5 fails alone (E1 of {size5} in {lab5} now {re5['rows'][lab5][size5]['E1']:.3f} above the level {re5['rows'][lab5][size5]['E1_max']:.3f}): VL5 has one row less that passes, P_1 and P_roll of that row still pass")
    expect(all(same(re5["rows"][k], base_doc["checks"]["VL5_trained_sizes"]["rows"][k]) for k in re5["rows"] if k != lab5), "VL5 fails alone: every other VL5 row is the same as in the input without the change")
    expect(same(de["mid4"], base_doc["mid4"]) and same(de["all9"], base_doc["all9"]),
           "VL5 fails alone (E1): D, dP (windows by run and epoch, overall), r_D, r_F, directions, in-range counts, the conditions H-L1, H-L2, H-L0, the classes and H-L3, the one-step counterparts and the all9 values are the same as without the change")
    expect(de["mid4"]["P_roll"]["windows"]["D_W1"]["n_values"] == 20 and de["mid4"]["P_roll"]["windows"]["D_W1"]["complete"] is True and de["mid4"]["P_roll"]["windows"]["F_W2"]["n_values"] == 20
           and de["mid4"]["P_roll"]["in_range"] == bm["in_range"], "VL5 fails alone: the run-checkpoint is still in the windows (20 values of D and dP per window) and in the in-range counts")
    dp = vl5_variant(f"{size5}/ahead1/{lab5}", 1.3, "p1")
    rp5 = dp["checks"]["VL5_trained_sizes"]
    expect(rp5["rows"][lab5]["pass"] is False and rp5["rows"][lab5][size5]["P_1_ok"] is False and rp5["rows"][lab5][size5]["E1_ok"] is True and rp5["n_pass"] == base_doc["checks"]["VL5_trained_sizes"]["n_pass"] - 1,
           f"VL5 fails alone (P_1 of {size5} in {lab5} now {rp5['rows'][lab5][size5]['P_1']:.3f}, outside 0.95-1.05): VL5 has one row less that passes")
    expect(same(dp["mid4"]["P_roll"], base_doc["mid4"]["P_roll"]) and same(dp["mid4"]["hypothesis_H_L0"], base_doc["mid4"]["hypothesis_H_L0"]) and same(dp["mid4"]["H_L3_and_classes"], base_doc["mid4"]["H_L3_and_classes"])
           and same(dp["mid4"]["small_side_swings"], base_doc["mid4"]["small_side_swings"]) and same(dp["all9"]["P_roll"], base_doc["all9"]["P_roll"]) and not same(dp["mid4"]["P_1"], base_doc["mid4"]["P_1"]),
           "VL5 fails alone (P_1): D, dP, windows, r_D, r_F, H-L1, H-L2, H-L0, the classes and H-L3 (all from P_roll and the untrained sizes) are the same as without the change. The one-step counterparts D_1 and dP_1 (made from P_1) move.")
    rm(wd5)
    # 12h. VL5 fails alone at a run-checkpoint that the decisions use. In 12g the changed run-checkpoint (mid4L_s1_e12) is in W1 but not in W2 or H-L3. W2, the classes and H-L3 do not read it. Here it is mid4L_s1_e30 (the last epoch of W2, one of the eight
    # run-checkpoints of H-L3 and one of the four with an epoch-30 interval) and mid4L_s2_e29 (in W2 and one of the eight, without an epoch-30 interval). The base is the 12g input with the arrays of seed 3 under the names of seed 0.
    # Seed 0 of 12g fails VB1 at every epoch. A rule that leaves out the run-checkpoints that fail VL5 would change that base too. Here every run-checkpoint of W1, W2 and H-L3 passes VB1 before the change.
    size6 = "a060"
    ws6 = mk("longer_clean_src_")
    wc6 = mk("longer_clean_")
    cparts = []
    for pth in make_standin_parts(ws6, src_override={0: (AB.B_PART, "mid4_s3_e15")}):
        z6 = np.load(pth)
        new6 = {k: z6[k] for k in z6.files}
        for lab in json.loads(str(z6["meta"]))["models"]:
            mm6 = re.match(r".*_s(\d+)_e(\d+)$", lab)
            f6 = 1.0 + 0.02 * (((int(mm6.group(2)) * 7 + 3 * int(mm6.group(1))) % 11) - 5) / 5   # the factor of 12g
            for k in [k for k in new6 if k.endswith(f"/px/{lab}")]:
                new6[k] = new6[k] * f6
        np.savez(os.path.join(wc6, os.path.basename(pth)), **new6)
        cparts.append(os.path.join(wc6, os.path.basename(pth)))
    rm(ws6)
    analyze(cparts, os.path.join(wc6, "res"), os.path.join(tmp, "no_train"), allow_partial=False, figures=False, ref_parts=STAGE_PARTS)
    cb = json.load(open(os.path.join(wc6, "res", "values", "longer.json")))
    crows, ch3 = cb["checks"]["VL5_trained_sizes"]["rows"], cb["mid4"]["H_L3_and_classes"]
    expect(all(crows[f"mid4L_s{s}_e{e}"]["pass"] for s in range(4) for e in (10, 11, 12, 13, 14, 15, 25, 26, 27, 28, 29, 30)) and ch3["complete"] is True and len(ch3["run_checkpoints"]) == 8
           and ch3["H_L3"]["condition_true"] is not None and cb["mid4"]["P_roll"]["windows"]["D_W2"]["n_values"] == 20 and cb["mid4"]["P_roll"]["r_D"]["defined"] is True and cb["mid4"]["P_roll"]["r_F"]["defined"] is True,
           "VL5 input 2 (seed 0 has the arrays of seed 3): every run-checkpoint of W1, W2 and H-L3 passes VB1 before the change. H-L3 has its eight run-checkpoints and a condition. r_D and r_F are defined.")

    def vl5_variant_c(lab6, key, factor, tag):
        vd = mk(f"longer_vl5c_{tag}_")
        part6 = f"part_mid4_s{lab6.split('_e')[0][-1]}.npz"   # the part of the seed of lab6
        vparts = []
        for pth in cparts:
            if os.path.basename(pth) == part6:
                zv = np.load(pth)
                newv = {k: zv[k] for k in zv.files}
                newv[key] = newv[key] * factor
                np.savez(os.path.join(vd, os.path.basename(pth)), **newv)
                vparts.append(os.path.join(vd, os.path.basename(pth)))
            else:
                vparts.append(pth)
        analyze(vparts, os.path.join(vd, "res"), os.path.join(tmp, "no_train"), allow_partial=False, figures=False, ref_parts=STAGE_PARTS)
        out_doc = json.load(open(os.path.join(vd, "res", "values", "longer.json")))
        rm(vd)
        return out_doc
    for lab6, moves6 in (("mid4L_s1_e30", (("D_W2", "30"), ("F_W2", "30"))), ("mid4L_s2_e29", (("D_W2", "29"), ("F_W2", "29"), ("F_W2", "30")))):
        run6 = lab6.rsplit("_e", 1)[0]
        de6 = vl5_variant_c(lab6, f"{size6}/z1/{lab6}", 3.0, "e1")
        re6, rb6 = de6["checks"]["VL5_trained_sizes"], de6["checks"]["VL5_trained_sizes"]["rows"][lab6][size6]
        expect(re6["rows"][lab6]["pass"] is False and rb6["E1_ok"] is False and rb6["P_1_ok"] is True and rb6["P_roll_ok"] is True and re6["n_pass"] == cb["checks"]["VL5_trained_sizes"]["n_pass"] - 1
               and re6["n_rows"] == cb["checks"]["VL5_trained_sizes"]["n_rows"] and all(same(re6["rows"][k], crows[k]) for k in re6["rows"] if k != lab6),
               f"VL5 fails alone at {lab6}: E1 of {size6} is now {rb6['E1']:.3f}, above the level {rb6['E1_max']:.3f}. The row fails, its P_1 and P_roll still pass, n_pass is one lower, and every other row is the same.")
        h36 = de6["mid4"]["H_L3_and_classes"]
        expect(same(de6["mid4"], cb["mid4"]) and same(de6["all9"], cb["all9"]) and h36["complete"] is True and len(h36["run_checkpoints"]) == 8 and lab6 in h36["run_checkpoints"]
               and de6["mid4"]["P_roll"]["windows"]["D_W2"]["n_values"] == 20 and de6["mid4"]["P_roll"]["windows"]["F_W2"]["n_values"] == 20 and de6["mid4"]["P_roll"]["windows"]["D_W2"]["complete"] is True,
               f"VL5 fails alone at {lab6} (E1): mid4 and all9 are the same as without the change. This covers D and dP with the W2 values, r_D, r_F, the directions, the in-range counts, H-L1, H-L2, H-L0, the size classes, the E1 classes, H-L3 "
               "and its conditions, and D_1 and dP_1. The run-checkpoint is still among the eight of H-L3 and in W2 (20 values of D and of dP).")
        dp6 = vl5_variant_c(lab6, f"{size6}/ahead1/{lab6}", 1.3, "p1")
        rp6, rq6 = dp6["checks"]["VL5_trained_sizes"], dp6["checks"]["VL5_trained_sizes"]["rows"][lab6][size6]
        expect(rp6["rows"][lab6]["pass"] is False and rq6["P_1_ok"] is False and rq6["E1_ok"] is True and rq6["P_roll_ok"] is True and rp6["n_pass"] == cb["checks"]["VL5_trained_sizes"]["n_pass"] - 1
               and all(same(rp6["rows"][k], crows[k]) for k in rp6["rows"] if k != lab6),
               f"VL5 fails alone at {lab6}: P_1 of {size6} is now {rq6['P_1']:.3f}, outside 0.95-1.05. The row fails, its E1 and P_roll still pass, n_pass is one lower, and every other row is the same.")
        moved6 = sorted((wk, run, ep) for wk, w6 in dp6["mid4"]["P_1"]["windows"].items() for run, vals6 in w6["per_run_epoch"].items() for ep, val6 in vals6.items()
                        if not same(val6, cb["mid4"]["P_1"]["windows"][wk]["per_run_epoch"][run][ep]))
        expect(same({k: v for k, v in dp6["mid4"].items() if k != "P_1"}, {k: v for k, v in cb["mid4"].items() if k != "P_1"}) and same(dp6["all9"], cb["all9"]) and moved6 == sorted((wk, run6, ep) for wk, ep in moves6)
               and dp6["mid4"]["P_1"]["in_range"]["W2"]["count"] == cb["mid4"]["P_1"]["in_range"]["W2"]["count"] - 1 and dp6["mid4"]["P_1"]["in_range"]["W1"] == cb["mid4"]["P_1"]["in_range"]["W1"]
               and len(dp6["mid4"]["H_L3_and_classes"]["run_checkpoints"]) == 8,
               f"VL5 fails alone at {lab6} (P_1): everything is the same as without the change except mid4.P_1. In mid4.P_1 the values of {run6} move "
               f"({', '.join(('D_1' if wk.startswith('D') else 'dP_1') + ' at epoch ' + ep for wk, ep in moves6)}) and no other value does. The one-step in-range count of W2 is one lower. mid4.P_roll, H-L0, the classes, H-L3 and all9 are the same.")
    # 13. pass 3: the precision of the training (TF32, bf16 autocast) of every run and the places of the first-version arms, read from the records (Lab 2026-11-19)
    # 13a. the options of a command line
    expect(precision_of("python x --tf32 --amp --workers 8") == {"tf32": True, "bf16_autocast": True} and precision_of("python x --tf32 --workers 8") == {"tf32": True, "bf16_autocast": False}
           and precision_of("python x --amp") == {"tf32": False, "bf16_autocast": True} and precision_of("python x --workers 8") == {"tf32": False, "bf16_autocast": False}
           and precision_of(["python", "x", "--tf32", "--amp"]) == {"tf32": True, "bf16_autocast": True} and precision_of("python x --tf32x --amps") == {"tf32": False, "bf16_autocast": False}
           and precision_of(None) == {"tf32": None, "bf16_autocast": None} and precision_of("") == {"tf32": None, "bf16_autocast": None},
           "precision: --tf32 and --amp are whole tokens of the command (--tf32x is not --tf32). Without a command both are None, nothing is guessed.")
    expect([precision_text(x) for x in ({"tf32": True, "bf16_autocast": True}, {"tf32": True, "bf16_autocast": False}, {"tf32": False, "bf16_autocast": True}, {"tf32": False, "bf16_autocast": False}, {"tf32": None, "bf16_autocast": None}, None)]
           == ["TF32 and bf16 autocast", "TF32, no bf16 autocast", "no TF32, bf16 autocast", "no TF32, no bf16 autocast", "no record", "no record"], "precision words: the four combinations and no record")
    # 13b. what the options do in the two predictor scripts
    pr = precision_rule_record()
    expect(pr is not None and set(pr["scripts"]) == {"predictor_long.py", "predictor_multi.py"} and all(v["tf32"]["line"] < v["bf16_autocast"]["line"] for v in pr["scripts"].values())
           and (pr["committed_versions"] is None or all(c["found"] for c in pr["committed_versions"])),
           f"precision rule: the lines of predictor_long.py and predictor_multi.py that set TF32 and the bf16 autocast are found, also in the committed versions the runs used ({len(pr['committed_versions'] or []) if pr else 0} of them)")
    expect(precision_rule_record(paths={"a.py": logf}, commits=(), repo=None) is None, "precision rule: a script without those lines gives None")
    # 13c. the precision of the places of a stand-in with the real arrangement; the commands differ in --amp
    s13 = mk("longer_prec_")
    ca = "python repro/colab/predictor_multi.py a b c --seeds %d --devices cuda:0 --token_devices cuda:0,cpu --tf32 --amp"
    ct = "python repro/colab/predictor_multi.py a b c --seeds %d --devices cuda:0 --token_devices cuda:0,cpu --tf32"
    g13 = "[2026-11-12T10:00:00Z] GPU 1 (NVIDIA GeForce RTX 3090) memory free 1 MiB, needs 2; GPU 0 is not used\n"
    put(os.path.join(s13, "new.log"), "[2026-11-18T14:54:55Z] train chain start: x\n" + g13 + "[2026-11-18T14:54:55Z] run mid4:0 command: " + ca % 0 + "\n[2026-11-18T16:12:33Z] train chain start: x\n" + g13
        + "[2026-11-18T16:12:33Z] run mid4:3 command: " + ct % 3 + "\n")
    put(os.path.join(s13, "orig_b.log"), "[2026-11-12T18:27:32Z] train chain start: x\n" + g13 + "[2026-11-12T18:27:35Z] seed 0 command: " + ct % 0 + "\n[2026-11-12T18:27:35Z] seed 3 command: " + ca % 3 + "\n")
    put(os.path.join(s13, "orig_s1.log"), "[2026-11-12T10:49:17Z] launcher\n" + g13 + "[2026-11-12T10:52:47Z] seed 1 command: " + ca % 1 + "\n[2026-11-12T10:52:47Z] seed 2 command: " + ca % 2 + "\n")
    trd13 = os.path.join(s13, "train")
    put(os.path.join(trd13, "gpu_mid4_s1.json"), json.dumps({"cuda_device": "cuda:0", "gpu_index": 0, "name": "NVIDIA GeForce RTX 3090 Ti", "made_utc": "t"}))
    put(os.path.join(trd13, "gpu_mid4_s2.json"), json.dumps({"cuda_device": "cuda:1", "gpu_index": 1, "name": "NVIDIA GeForce RTX 3090", "made_utc": "t"}))
    put(os.path.join(trd13, "pair", "params_mid4_s1_mid4_s2.json"), json.dumps({"names": ["mid4_s1", "mid4_s2"], "made_utc": "t",
        "pair_cmd_tokens": ["python", "x.py", "--seeds", "1,2", "--devices", "cuda:0,cuda:1", "--token_devices", "cuda:0,cuda:1", "--tf32", "--amp"]}))
    l413 = os.path.join(s13, "l4")
    for sd, cmd in ((1, ca), (2, ct)):
        put(os.path.join(l413, f"driver_all9_s{sd}.log"), f"[driver ml-all9-s{sd} 2026-11-18T16:36:08Z] run 2026111{sd}T163608Z: all9_s{sd} on ml-all9-s{sd}; code tar 8f8c\n[16:39:40 +168s] training command: " + cmd % sd + "\n")
        put(os.path.join(l413, f"exec_2026111{sd}T163608Z.log"), "[16:36:52 +0s] Python 3.12.12\n[16:37:11 +19s] deps ok 2.14.1+cu130 0.29.1+cu130 NVIDIA L4 1.33.0\n")
    tp13 = training_places(trd13, l413, {"new": os.path.join(s13, "new.log"), "original_b": os.path.join(s13, "orig_b.log"), "original_stage1": os.path.join(s13, "orig_s1.log")}, first_version_dir=None)
    both, tf_only = {"tf32": True, "bf16_autocast": True}, {"tf32": True, "bf16_autocast": False}
    r13, o13 = tp13["runs"], tp13["original_checkpoints"]
    expect(r13["mid4_s0"]["precision"] == both and r13["mid4_s3"]["precision"] == tf_only and r13["mid4_s1"]["precision"] == both and r13["mid4_s2"]["precision"] == both
           and r13["all9_s1"]["precision"] == both and r13["all9_s2"]["precision"] == tf_only,
           "precision of the new runs: from the command of the chain log (one-GPU runs), the pair command (two-seed process) and the 'training command:' line of the driver log (Colab). A command without --amp has no bf16 autocast.")
    expect(o13[0]["precision"] == tf_only and o13[3]["precision"] == both and o13[1]["precision"] == both and o13[2]["precision"] == both and "chain_log" in o13[0]["precision_source"],
           "precision of the original checkpoints: from the command of their chain logs (seed 0 without --amp)")
    ps_new = r13["mid4_s0"]["precision_source"]
    expect("pair_params" in r13["mid4_s1"]["precision_source"] and r13["mid4_s1"]["precision_source"]["pair_params"]["field"] == "pair_cmd_tokens" and "driver_log" in r13["all9_s1"]["precision_source"]
           and "chain_log" in ps_new and ps_new["chain_log"]["line"] > 0, "precision sources: the record each precision was read from is named (pair params, driver log, chain log with the line)")
    expect(tp13["first_version_arms"] is None and tp13["precision_rule"] is not None, "without a folder of the first-version arms there are none, and the precision rule is in training_place")
    # 13d. the places of the first-version arms from stand-in logs of the real arrangement
    fv = mk("longer_fv_")
    fb, ft, fr = os.path.join(fv, "cloth_size"), os.path.join(fv, "tools"), os.path.join(fv, "README.md")
    ccmd = "[01:39:53 +79s] $ cd /content/thread0 && OMP_NUM_THREADS=8 python repro/colab/predictor_long.py /content/up/slim.pt /content/data /content/out --tf32 --amp --tokens_cpu --from_scratch --seed 0 --tag t"
    for job in ("a0", "b", "c", "d"):
        put(os.path.join(fb, job, "vm_job.log"), "[01:38:34 +0s] $ pip -q install x\ndeps ok 9.9.9+cu1 NVIDIA L4 1.33.0\n[01:38:47 +13s] $ tar -xzf code.tar.gz && echo code $(cat x)\ncode abc1234\n" + ccmd + "\n")
        put(os.path.join(fb, job, "gpu.txt"), "NVIDIA L4\n")
    put(os.path.join(fb, "a1", "driver.log"), "[02:24:18] a1 on local GPU 1 (NVIDIA GeForce RTX 3090), code fcb1f23\n[02:24:18] python repro/colab/predictor_long.py /x/slim.pt /d /o --tf32 --amp --from_scratch --seed 1\n"
        + '{"model": "m", "epoch": 15}\n[03:07:29] DRIVER DONE a1 rc=0\n')
    put(os.path.join(fb, "a2", "driver.log"), '{"model": "m", "epoch": 15}\n[02:24:06] DRIVER DONE a2 rc=0\n')
    put(os.path.join(fb, "seeds.log"), "".join(f"[12:57:12] {j} seeds 1,2 (t, x all:all) on cuda:0,cuda:1, code c082eb6\n" for j in ("b", "c", "d")))
    for j in ("b_s12", "c_s12", "d_s12"):
        put(os.path.join(fb, j, "out", "train.log"), "train: 3800 episodes, 209000 slices, tokens 17.3 GB on cuda:0, 17.3 GB on cuda:1\n")
    common = "--seeds 1,2 --devices cuda:0,cuda:1 --tf32 --amp --workers 8 --epochs 5,10,15"
    put(os.path.join(ft, "local_multi.sh"), f'#!/bin/bash\nCOMMON="{common}"\n')
    put(os.path.join(ft, "local_run.sh"), "#!/bin/bash\nARGS=$(python3 -c \"print(c['pred_common'].replace(' --tokens_cpu', ''))\")\n")
    put(os.path.join(ft, "jobs.json"), json.dumps({"pred_common": "repro/colab/predictor_long.py /content/up/slim.pt /content/data /content/out --tf32 --amp --tokens_cpu --from_scratch"}))
    put(fr, "| Model | Training episodes | Seed | Trained on | Model dir |\n|---|---|---|---|---|\n| ind only (s0) | x | 0 | Colab L4 | m0 |\n| ind only (s1) | x | 1 | local RTX 3090 | m1 |\n| ind only (s2) | x | 2 | local RTX 3090 | m2 |\n")
    fva = first_version_arms(fb, ft, fr, {"torch": "8.8.8"})
    a0, a1, a2, b1, b2 = fva["ind_only"][0], fva["ind_only"][1], fva["ind_only"][2], fva["ind_a026"][1], fva["ind_a026"][2]
    expect(set(fva) == set(FIRST_VERSION_JOBS) and all(set(v) == {0, 1, 2} for v in fva.values())
           and all(fva[a][0]["gpu_name"] == "NVIDIA L4" and fva[a][0]["torch"] == "9.9.9+cu1" and fva[a][0]["code_commit"] == "abc1234" and fva[a][0]["precision"] == both and fva[a][0]["script"] == "predictor_long.py" for a in fva),
           "first-version arms: seed 0 of every arm is a Colab L4 job (the VM's deps line: GPU and torch, the code line, the options of the command)")
    expect(a1["gpu_name"] == "NVIDIA GeForce RTX 3090" and a1["gpu_index"] == 1 and a1["code_commit"] == "fcb1f23" and a1["precision"] == both and a1["torch"] == "8.8.8" and "driver_log" in a1["precision_source"],
           "first-version arms: ind only seed 1 is a local run of local_run.sh. Its driver.log names the GPU and has the command, its torch is the local environment's")
    expect(a2["gpu_name"] is None and a2["gpu_name_document"] == "local RTX 3090" and "no 'on local GPU' line" in a2["reason"] and a2["precision"] == both and "launcher" in a2["precision_source"] and "jobs_json" in a2["precision_source"]
           and "readme_table" in a2["source"], "first-version arms: ind only seed 2 has no GPU line in its driver.log. The GPU is the README table (a document, named so), the options are the launcher's and jobs.json's")
    expect(b1["cuda_device"] == "cuda:0" and b2["cuda_device"] == "cuda:1" and b1["gpu_name"] is None and "no record names the GPU" in b1["reason"] and b1["code_commit"] == "c082eb6" and b1["precision"] == both
           and b1["source"]["train_log"]["line"] == 1 and b1["source"]["seeds_log"]["devices_in_the_log"] == "cuda:0,cuda:1" and b1["script"] == "predictor_multi.py",
           "first-version arms: the mixed arms' seeds 1 and 2 are one process with two seeds. Seed 1 takes cuda:0 and seed 2 cuda:1 (the k-th seed the k-th device), no record names the GPU of a device")
    ft2 = os.path.join(fv, "tools2")
    put(os.path.join(ft2, "local_multi.sh"), f'#!/bin/bash\nCOMMON="{common.replace(" --amp", "")}"\n')
    put(os.path.join(ft2, "local_run.sh"), open(os.path.join(ft, "local_run.sh")).read())
    put(os.path.join(ft2, "jobs.json"), json.dumps({"pred_common": "repro/colab/predictor_long.py /content/up/slim.pt /content/data /content/out --tf32 --tokens_cpu --from_scratch"}))
    fva2 = first_version_arms(fb, ft2, fr, {"torch": "8.8.8"})
    expect(fva2["ind_a248"][1]["precision"] == tf_only and fva2["ind_only"][2]["precision"] == tf_only and fva2["ind_only"][1]["precision"] == both and fva2["ind_only"][0]["precision"] == both,
           "first-version arms: a launcher without --amp (local_multi.sh) or a jobs.json without --amp gives no bf16 autocast to the runs that read their options there, and not to the others")
    os.remove(os.path.join(fb, "d", "vm_job.log"))
    fva3 = first_version_arms(fb, ft, fr, {"torch": "8.8.8"})
    expect(fva3["ref"][0]["where"] is None and fva3["ref"][0]["gpu_name"] is None and "no log of the job d" in fva3["ref"][0]["reason"] and fva3["ref"][0]["precision"] == {"tf32": None, "bf16_autocast": None}
           and fva3["ind_a026"][0]["gpu_name"] == "NVIDIA L4" and first_version_arms(os.path.join(fv, "nothing_here")) is None,
           "first-version arms: a job without a log has no place, GPU or precision and the reason. No folder gives None.")
    # 13e. the statements of the two gaps from those places
    RA13 = "NVIDIA GeForce RTX 3090"
    fk13 = {"runs": {"all9_s1": {"gpu_name": "NVIDIA L4", "where": "Colab L4 session x", "torch": "9.1.1+cu999", "precision": both}, "all9_s2": {"gpu_name": "NVIDIA L4", "where": "Colab L4 session y", "torch": "9.1.1+cu999", "precision": both},
                     "mid4_s0": {"gpu_name": RA13, "where": "local, one process on one GPU", "torch": "8.8.8", "precision": both}},
            "original_checkpoints": {0: {"gpu_name": RA13, "precision": both}, 1: {"gpu_name": RA13, "precision": both}}, "local_software": {"torch": "8.8.8"}, "first_version_arms": fva}
    env13 = training_environment(fk13, {"text": "ROW TEXT"})
    st13, se13 = env13["untrained_gap"]["statement"], env13["episode_count_gap"]["statement"]
    expect("First-version arms. ind only: seed 0 Colab L4 (torch 9.9.9+cu1), seed 1 local RTX 3090 (GPU 1), seed 2 local RTX 3090 (the README table of the arms, no run record). "
           "ind + a026, ind + a248 and ind + a026 + a248: seed 0 Colab L4 (torch 9.9.9+cu1), seed 1 local cuda:0 (no record names the GPU), seed 2 local cuda:1 (no record names the GPU)." in st13 and "ROW TEXT" in st13
           and "The options of ind only seed 2 and the local two-seed runs of ind + a026, ind + a248 and ind + a026 + a248 (seeds 1 and 2) are read from the launcher scripts because their logs hold no command." in st13
           and "Precision of the training: all9 TF32 and bf16 autocast, mid4 at 30 epochs TF32 and bf16 autocast, the original 15-epoch mid4 runs TF32 and bf16 autocast, the first-version arms TF32 and bf16 autocast. The precision is the same in every arm." in st13
           and env13["untrained_gap"]["first_version_arms"]["in_training_place"] is True and "First-version" not in se13 and se13.endswith("The precision is the same in every arm."),
           "untrained gap statement: the places of the first-version arms per seed, which options come from a launcher, and the precision of every group. The episode-count gap has the precision of all9 and mid4 only.")
    fk13b = dict(fk13, first_version_arms=fva2)
    st13b = training_environment(fk13b, None)["untrained_gap"]["statement"]
    expect("the first-version arms differs (TF32 and bf16 autocast and TF32, no bf16 autocast)" in st13b and st13b.endswith("The precision is not the same in every arm or has no record, and it enters the comparison."),
           "untrained gap statement: a first-version run without bf16 autocast makes the precision differ, and the statement says that it enters the comparison")
    fk13c = dict(fk13, runs=dict(fk13["runs"], mid4_s0={"gpu_name": RA13, "where": "local, one process on one GPU", "torch": "8.8.8"}))
    expect("mid4 at 30 epochs no record" in training_environment(fk13c, None)["untrained_gap"]["statement"] and training_environment(fk13c, None)["untrained_gap"]["statement"].endswith("has no record, and it enters the comparison."),
           "untrained gap statement: a run without a record of its precision is written as 'no record', not as a precision")
    # 13f. the end-to-end stand-in document and tables
    tpd = d["training_place"]
    expect("precision_rule" in tpd and "first_version_arms" in tpd and all("precision" in p for p in tpd["runs"].values() if p.get("where")) and all("precision" in p for p in tpd["original_checkpoints"].values())
           and "Precision of the training:" in d["gaps"]["untrained_gap_training_environment"]["statement"] and "precision" in d["gaps"]["untrained_gap_training_environment"] and "precision" in d["gaps"]["episode_count_gap_training_environment"],
           "stand-in document: training_place.precision_rule, first_version_arms, the precision of every run and original checkpoint, and the precision in both gap statements")
    expect("| run | where | GPU | tokens made on | precision |" in tbl and "| seed | GPU | precision | record |" in tbl and "| arm | seed | job | where | GPU | device | script | precision | torch | records |" in tbl
           and "First-version arms (the arms of the untrained gap), per seed" in tbl, "tables: the precision column of the training place and of the original checkpoints, and the table of the first-version arms")
    # 13g. the real logs of the first-version arms
    fvr = first_version_arms(sw={"torch": "x"})
    if fvr is not None:
        expect(all(fvr[a][0]["gpu_name"] == "NVIDIA L4" and fvr[a][0]["script"] == "predictor_long.py" and fvr[a][0]["precision"] == both for a in fvr) and fvr["ind_only"][1]["gpu_name"] == "NVIDIA GeForce RTX 3090"
               and fvr["ind_only"][1]["gpu_index"] == 1 and fvr["ind_only"][2]["gpu_name"] is None and fvr["ind_only"][2]["gpu_name_document"] == "local RTX 3090"
               and all(fvr[a][1]["cuda_device"] == "cuda:0" and fvr[a][2]["cuda_device"] == "cuda:1" and fvr[a][1]["precision"] == both and fvr[a][1]["code_commit"] == "c082eb6" for a in ("ind_a026", "ind_a248", "ref")),
               "the real logs of runs/cloth_size: seed 0 of every arm on Colab L4 (predictor_long.py, TF32 and bf16 autocast), ind only seed 1 on the local RTX 3090 (GPU 1), seed 2 a README row, the mixed arms' seeds 1 and 2 on cuda:0 and cuda:1")
    rm(s13)
    rm(fv)
    rm(wc6)
    rm(tmp)
    print(f"selftest: {n} checks, {'all pass' if ok else 'FAILED'}")
    return 0 if ok else 1


def make_standin_parts(tmp, gpus=None, src_override=None):
    """parts with the labels of the new runs made from the arrays of test B (seeds 0, 3) and Stage 2 (seeds 1, 2, all9): the same arrays at every epoch. Only for the self test.
    src_override: {seed: (part, label)} replaces the source arrays of a seed (the default is the list above)."""
    import numpy as np
    src = {0: (AB.B_PART, "mid4_s0_e15"), 3: (AB.B_PART, "mid4_s3_e15"), 1: (f"{ROOT}/runs/lab/cloth_multisize/stage2/eval/part_mid4.npz", "mid4_s1_e15"), 2: (f"{ROOT}/runs/lab/cloth_multisize/stage2/eval/part_mid4.npz", "mid4_s2_e15")}
    src.update(src_override or {})
    out = []
    plan = [("mid4", s, f"part_mid4_s{s}.npz", f"mid4L_s{s}", src[s]) for s in range(4)] + [("all9", s, f"part_all9_s{s}.npz", f"all9_s{s}", src[s]) for s in (1, 2)]
    for arm, s, fname, prefix, (sp, slabel) in plan:
        z = np.load(sp)
        meta = json.loads(str(z["meta"]))
        new, models, cks = {}, {}, {}
        for k in z.files:
            if k == "meta":
                continue
            if k.endswith("/" + slabel):
                head = k[: -len(slabel)]
                for e in EVAL_EPOCHS:
                    new[f"{head}{prefix}_e{e}"] = z[k]
            elif any(k.endswith("/" + l) for l in meta["models"]):
                continue
            else:
                new[k] = z[k]
        for e in EVAL_EPOCHS:
            models[f"{prefix}_e{e}"] = [f"train_cloth_sim_h1f5_{prefix}", e]
            cks[f"{prefix}_e{e}"] = {"path": "stand-in", "bytes": 0, "sha256": "0" * 64}
        meta2 = dict(meta, models=models, checkpoints=cks)
        if gpus and fname in gpus:
            meta2["gpu_name"] = gpus[fname]
        new["meta"] = np.array(json.dumps(meta2))
        path = os.path.join(tmp, fname)
        np.savez(path, **new)
        out.append(path)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--parts_dir", default=f"{ROOT}/runs/lab/cloth_mid4_longer/leval/eval")
    ap.add_argument("--parts", default=None, help="the parts (comma separated) instead of those of --parts_dir")
    ap.add_argument("--train_dir", default=f"{ROOT}/runs/lab/cloth_mid4_longer/train")
    ap.add_argument("--out_dir", default=f"{ROOT}/results/lab/cloth_mid4_longer")
    ap.add_argument("--l4_dir", default=L4_DIR, help="the folder of the Colab driver's records (driver_<run>.log, exec_<id>.log, evidence/)")
    ap.add_argument("--allow_partial", action="store_true")
    ap.add_argument("--no_figures", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    parts = a.parts.split(",") if a.parts else sorted(glob.glob(os.path.join(a.parts_dir, "part_mid4_s*.npz")) + glob.glob(os.path.join(a.parts_dir, "part_all9_s*.npz")) + glob.glob(os.path.join(a.parts_dir, "part_ctrl*.npz")))
    if not parts:
        raise SystemExit(f"no part in {a.parts_dir}")
    doc = analyze(parts, a.out_dir, a.train_dir, allow_partial=a.allow_partial, figures=not a.no_figures, l4_dir=a.l4_dir)
    ev = doc["evaluation"]
    print(f"analyze_longer_g: {len(doc['labels'])} labels, partial {doc['partial']}, evaluation GPUs {[short_gpu(g) for g in ev['gpus_in_use']]} (without a control part: {[short_gpu(g) for g in ev['gpus_without_control_part']]}), written {a.out_dir}/values/longer.json and tables_longer.md")
    rn = doc["rerun_control"].get("rerun_noise")
    if rn:
        sm = rn["summary"]
        print(f"rerun noise: seeds {rn['seeds_included']} went in, left out {sorted(rn['seeds_left_out'])}. {sm['n_cells']} run-checkpoints, {sm['n_cells_with_same_gpu_values']} with same-GPU values, largest absolute difference {sm['largest_abs_difference']['all']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
