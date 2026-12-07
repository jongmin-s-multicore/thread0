"""LC-fs values and tables (notes/lehami.md "## LC-fs"; Coder 2026-11-29). CPU, dino_wm env (as lc_analyze.py). Values and marks only; the verdict is LeHami's.

Steps 4-12 (decision (2)): the judgement code is not edited. At run time this script loads two copies with the step lists changed and checks the number of
  every replacement (a different count stops the script):
  results/lab/size_law/n3_stats.py   ROLL = 1..12 -> 4..12 (P_roll, PE_roll, g_roll, d = R over the same steps), ONE = 2..12 -> 4..12 (P_1, g_one), and the E1
                                     slices z1[:, 1:13], copy[:, 1:13] -> [:, 4:13] (2 replacements). It is put in sys.modules as "n3_stats" before anything
                                     imports it, so analyze_ft, analyze_large42, analyze_n3 and n4_core use it.
  results/lehami_cloth/lc_analyze.py the V-pos sums and P_EncProbe of the in-range-only probe, [:, 1:13] -> [:, 4:13] (4 replacements); loaded as lc_analyze_fs.
  Not changed (narrative only): lc_analyze.steps_table (steps 1-12; steps 1-3 are the given frames at c = 4, so g_roll = 0 there and g_one is NaN), short_length
  (steps 1-2: not written to the tables), analyze_large42.label_draws_w's own E1 slice (lc_analyze's large side reads only g_rel and g_rel_one).
Arms (judged; seeds 0, 1; k = 26..30): LeWMfs (runs/lehami_lcfs/eval/LeWMfs_s<sd>_e<k>.npz), LHfsA, LHfsB (LHfs<A>_s<sd>_e<k>.npz): lc_analyze.checkpoint_parts +
  arm_block (gate G1-G3, small and large side, V-read, V-pos, judged classes with LC's reading additions (1)-(4), steps, V-leak).
Rows (compared, with their gates): LCLeWM = LC's LeWM at c = 4 (LCLeWM_s<sd>_e<k>.npz: raw 0-15 given, 45 self-fed raw steps); DINO-WM all9-lr probe at c = 4:
  LC's runs/lehami_cloth/eval/dino_all9lr.npz with z_roll replaced by dino_c4.npz (the rollout from the real frame 3) and z_one, z1 set to NaN at steps 0-3
  (labels DINO_s<1,2>_e<k>); copy (frame 3): the LeWMfs files with z_roll = z_real of frame 3 at steps 4-12 (LeWMfs's probe; narrative).
Checks: V-same-DINO (dino_c4 z_real = LC's z_real for every set, the names and checkpoints equal), V-same-LC (every LCLeWM file: z_real, z_one at 4-12, z_raw1,
  zs, zv, zfit = LC's LeWM file of the same checkpoint, cell for cell), inputs unchanged after the run, the replacement counts.
Stopped runs (LP-1's rule): --status (default runs/lehami_lcfs/run_status.json, LP-1 v2 shape, arms LeWMfs, LHfsA, LHfsB): a diverged seed's five run-checkpoints
  are not read and count as failing G2 and G3 (G1 null); first_run_stopped entries are listed.
H-FS1 (LeWM): 맞음 = LeWMfs passes the gate (ten run-checkpoints, G1-G3 all); 반박 = ten run-checkpoints (diverged ones included) and at most 4 pass G2; else
  가르지 못함.
H-FS2 (LeHami): read only when LeWMfs passes the gate (else 읽지 않음). 맞음 = LHfsA or LHfsB passes the gate; 반박 = both have ten run-checkpoints and each has
  at most 5 passing G2; else 가르지 못함.
Narrative: per arm and row G1-G3 counts, the median e (all run-checkpoints x nine sizes, and per size), the 4.2x u_rel class, the step tables; LC's e of the same
  arm (results/lehami_cloth/out/lc_values.json: LeWM, K5A, K5B; steps 1-12 at c = 1) next to it.
Outputs (never overwritten): <out>/lcfs_values.json, lcfs_tables.md. Nothing but the paths is printed.
usage: CUDA_VISIBLE_DEVICES= envs/dino_wm/bin/python -I results/lehami_lcfs/lcfs_report.py [--eval_dir runs/lehami_lcfs/eval] [--out results/lehami_lcfs/out]
"""
import argparse
import glob
import hashlib
import json
import os
import re
import sys
import time
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("LP_ROOT") or os.environ.get("DINO_WORK") or HERE.parents[1])
N3 = ROOT / "results" / "lab" / "size_law" / "n3_stats.py"
LCA = ROOT / "results" / "lehami_cloth" / "lc_analyze.py"
DESIGN = "notes/lehami.md ## LC-fs (with the Coder's questions (1)-(5), 2026-11-29)"
ARMS = ("LeWMfs", "LHfsA", "LHfsB")
LC_SAME = {"LeWMfs": "LeWM", "LHfsA": "K5A", "LHfsB": "K5B"}
C4 = 4
N3_REPS = (("ROLL = list(range(1, 13))", "ROLL = list(range(4, 13))", 1), ("ONE = list(range(2, 13))", "ONE = list(range(4, 13))", 1), ("[:, 1:13]", "[:, 4:13]", 2))
LCA_REPS = (("[:, 1:13]", "[:, 4:13]", 4),)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def load_copy(name, path, reps):
    """the module source of path with the replacements (old, new, expected count) -> a module registered as sys.modules[name]; returns (module, record)"""
    src = Path(path).read_text()
    counts = {}
    for old, new, n in reps:
        c = src.count(old)
        if c != n:
            raise SystemExit(f"{path}: '{old}' occurs {c} times, {n} expected: the file is not the one this script was written for")
        src = src.replace(old, new)
        counts[old] = c
    if name in sys.modules:
        raise SystemExit(f"{name} was imported before the step 4-12 copy")
    m = types.ModuleType(name)
    m.__file__ = str(path)
    sys.modules[name] = m
    exec(compile(src, f"{path} (LC-fs steps 4-12)", "exec"), m.__dict__)
    return m, {"file": str(path), "file_sha256": sha256(path), "copy_sha256": hashlib.sha256(src.encode()).hexdigest(), "replacements": [[o, n, c] for o, n, c in reps]}


S, N3_REC = load_copy("n3_stats", N3, N3_REPS)
LA, LCA_REC = load_copy("lc_analyze_fs", LCA, LCA_REPS)
assert LA.S is S and LA.A.S is S and LA.L42.S is S and S.ROLL == list(range(4, 13)) and S.ONE == list(range(4, 13))
A = LA.A
TRUE, FALSE, UNDET, NOTREAD = LA.TRUE, LA.FALSE, LA.UNDET, LA.NOTREAD


def mark(t, f):
    return TRUE if t and not f else (FALSE if f and not t else ("모순" if t and f else UNDET))


def same_cells(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if a.shape != b.shape:
        return {"shape": [list(a.shape), list(b.shape)], "cells_differ": None}
    eq = (a == b) | (np.isnan(a) & np.isnan(b))
    return {"cells": int(a.size), "cells_differ": int((~eq).sum()), "max_abs": float(np.nanmax(np.abs(a - b))) if np.isfinite(a - b).any() else 0.0}


def read_arm(eval_dir, arm, counts, skip):
    per, extras, have = {}, {}, []
    for f in sorted(glob.glob(os.path.join(eval_dir, f"{arm}_s*_e*.npz"))):
        m = re.match(rf"^{arm}_s(\d+)_e(\d+)\.npz$", os.path.basename(f))
        if not m or int(m.group(1)) in skip:
            continue
        sd, k = int(m.group(1)), int(m.group(2))
        E = dict(np.load(f, allow_pickle=False))
        L = LA.label_of(arm, sd, k)
        parts, ex = LA.checkpoint_parts(E, counts, L)
        per[(sd, k)] = (parts, L)
        extras[L] = ex
        have.append(f"s{sd}_e{k}")
    return per, extras, have


def add_diverged(blk, arm, skip):
    blk.setdefault("gate", {"per_checkpoint": {}, "passed": False})
    for sd in sorted(skip):
        for k in LA.KS:
            blk["gate"]["per_checkpoint"][LA.label_of(arm, sd, k)] = {"diverged": True, "G1": None, "G2": False, "G3": False, "values": {}}
        blk["gate"]["passed"] = False
    return blk


def gate_counts(blk):
    g = blk["gate"]["per_checkpoint"]
    return {"run_checkpoints": len(g), "G1": sum(bool(v["G1"]) for v in g.values()), "G2": sum(bool(v["G2"]) for v in g.values()),
            "G3": sum(bool(v["G3"]) for v in g.values()), "passed": bool(len(g) == 10 and blk["gate"]["passed"])}


def e_median(gate):
    es = {s: [v["values"][s]["e"] for v in gate["per_checkpoint"].values() if v.get("values") and v["values"].get(s, {}).get("e") is not None] for s in LA.LC.NINE}
    allv = [x for v in es.values() for x in v]
    return {"all": S.fl(np.median(allv)) if allv else None, "per_size": {s: (S.fl(np.median(v)) if v else None) for s, v in es.items()}}


def dino_c4(lc_dino, c4_path, counts):
    E = dict(np.load(lc_dino, allow_pickle=False))
    meta = json.loads(str(E["meta"]))
    N = dict(np.load(c4_path, allow_pickle=False))
    nmeta = json.loads(str(N["meta"]))
    chk = {"names_equal": all(list(nmeta["names"][k]) == list(meta["names"][k][: len(nmeta["names"][k])]) for k in LA.LC.SETS),
           "models_equal": nmeta["models"] == meta["models"], "checkpoints_equal": all(nmeta["checkpoints"][l]["sha256"] == meta["checkpoints"][l]["sha256"] for l in meta["models"]),
           "complete": nmeta.get("max_eps", 0) == 0, "gpu": [nmeta.get("gpu_name"), meta.get("gpu_name")]}
    zr = {k: same_cells(N[f"z_real/{k}"], E[f"z_real/{k}"][: len(N[f"z_real/{k}"])]) for k in LA.LC.SETS}
    chk["z_real"] = {"cells_differ": sum((v["cells_differ"] if v["cells_differ"] is not None else 10 ** 9) for v in zr.values()), "max_abs": max(v.get("max_abs", 0.0) for v in zr.values())}
    chk["passed"] = bool(chk["names_equal"] and chk["models_equal"] and chk["checkpoints_equal"] and chk["complete"] and chk["z_real"]["cells_differ"] == 0)
    per, extras = {}, {}
    for lab in meta["models"]:
        m = re.match(r"all9lr_s(\d+)_e(\d+)$", lab)
        sd, k = int(m.group(1)), int(m.group(2))
        L = LA.label_of("DINO", sd, k)
        Ed = {key.replace(f"/{lab}/", f"/{L}/"): v for key, v in E.items()}
        for key in LA.LC.SETS:
            Ed[f"z_roll/{L}/{key}"] = N[f"z_roll/{lab}/{key}"]
            for q in ("z_one", "z1"):
                x = np.array(Ed[f"{q}/{L}/{key}"], np.float64 if q == "z1" else Ed[f"{q}/{L}/{key}"].dtype)
                x[:, :C4] = np.nan
                Ed[f"{q}/{L}/{key}"] = x
        parts, ex = LA.checkpoint_parts(Ed, counts, L, dino=True)
        per[(sd, k)] = (parts, L)
        extras[L] = ex
    return LA.arm_block(per, extras), chk


def copy_frame3(eval_dir, counts, skip):
    per, extras = {}, {}
    for f in sorted(glob.glob(os.path.join(eval_dir, "LeWMfs_s*_e*.npz"))):
        m = re.match(r"^LeWMfs_s(\d+)_e(\d+)\.npz$", os.path.basename(f))
        if not m or int(m.group(1)) in skip:
            continue
        sd, k = int(m.group(1)), int(m.group(2))
        E = dict(np.load(f, allow_pickle=False))
        for key in LA.LC.SETS:
            zr = E[f"z_real/{key}"]
            x = zr.copy()
            x[:, C4:] = zr[:, C4 - 1:C4]
            E[f"z_roll/{key}"] = x
            o = np.full_like(zr, np.nan)
            o[:, C4:] = zr[:, C4 - 1:-1]                   # one step: the real frame k - 1 copied to k
            E[f"z_one/{key}"] = o
        L = LA.label_of("copy3", sd, k)
        parts, ex = LA.checkpoint_parts(E, counts, L)
        per[(sd, k)] = (parts, L)
        extras[L] = ex
    return LA.arm_block(per, extras, gates=False) if per else None


def same_lc(eval_dir, lc_eval_dir):
    out = {}
    for f in sorted(glob.glob(os.path.join(eval_dir, "LCLeWM_s*_e*.npz"))):
        b = os.path.basename(f).replace("LCLeWM_", "LeWM_")
        g = os.path.join(lc_eval_dir, b)
        if not os.path.exists(g):
            out[b] = {"missing": g}
            continue
        M, T = np.load(f, allow_pickle=False), np.load(g, allow_pickle=False)
        d = 0
        for key in M.files:
            q = key.split("/")[0]
            if q in ("meta", "z_roll"):
                continue
            a, t = M[key], T[key]
            if q == "z_one":
                a, t = a[:, C4:], t[:, C4:]
            r = same_cells(a, t)
            d += r["cells_differ"] if r["cells_differ"] is not None else 10 ** 9
        out[b] = {"cells_differ": d, "gpu": [json.loads(str(M["meta"])).get("gpu"), json.loads(str(T["meta"])).get("gpu")]}
    return {"files": len(out), "all_equal": bool(out) and all(v.get("cells_differ") == 0 for v in out.values()), "detail": out}


def hypotheses(gc):
    """gc {arm: gate_counts} -> (H-FS1, H-FS2) by the note's rule"""
    lw = gc["LeWMfs"]
    r1 = bool(lw["run_checkpoints"] == 10 and lw["G2"] <= 4)
    h1 = {"mark": mark(lw["passed"], r1), "prediction_met": lw["passed"], "refutation_met": r1, **lw}
    if not lw["passed"]:
        return h1, {"mark": NOTREAD, "why": "LeWMfs does not pass the gate"}
    p = [x for x in ("LHfsA", "LHfsB") if gc[x]["passed"]]
    r2 = all(gc[x]["run_checkpoints"] == 10 and gc[x]["G2"] <= 5 for x in ("LHfsA", "LHfsB"))
    return h1, {"mark": mark(bool(p), r2), "arms_passing": p, "prediction_met": bool(p), "refutation_met": r2, "G2": {x: gc[x]["G2"] for x in ("LHfsA", "LHfsB")}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval_dir", default=str(ROOT / "runs" / "lehami_lcfs" / "eval"))
    ap.add_argument("--counts", default=str(ROOT / "runs" / "lehami_cloth" / "prep" / "counts.npz"))
    ap.add_argument("--lc_eval_dir", default=str(ROOT / "runs" / "lehami_cloth" / "eval"))
    ap.add_argument("--lc_values", default=str(ROOT / "results" / "lehami_cloth" / "out" / "lc_values.json"))
    ap.add_argument("--status", default=str(ROOT / "runs" / "lehami_lcfs" / "run_status.json"))
    ap.add_argument("--out", default=str(HERE / "out"))
    a = ap.parse_args(argv)
    for f in ("lcfs_values.json", "lcfs_tables.md"):
        if os.path.exists(os.path.join(a.out, f)):
            raise SystemExit(f"{a.out}/{f} exists: the outputs are never overwritten")
    t0 = time.time()
    lc_dino = os.path.join(a.lc_eval_dir, "dino_all9lr.npz")
    ins = sorted(glob.glob(os.path.join(a.eval_dir, "*.npz"))) + [a.counts, a.lc_values] + ([a.status] if os.path.exists(a.status) else [])
    ins += [p for p in [lc_dino] + sorted(glob.glob(os.path.join(a.lc_eval_dir, "LeWM_s*_e*.npz"))) if os.path.exists(p)]
    before = {p: sha256(p) for p in ins}
    status = json.load(open(a.status)) if os.path.exists(a.status) else {}
    diverged, first_stopped = status.get("diverged", []), status.get("first_run_stopped", [])
    for d in diverged + first_stopped:
        assert d["arm"] in ARMS and int(d["seed"]) in (0, 1), f"run_status: bad entry {d}"
    skip = {arm: {int(d["seed"]) for d in diverged if d["arm"] == arm} for arm in ARMS}
    counts = dict(np.load(a.counts, allow_pickle=False))
    arms, complete = {}, {}
    for arm in ARMS:
        per, extras, have = read_arm(a.eval_dir, arm, counts, skip[arm])
        blk = LA.arm_block(per, extras) if per else {}
        arms[arm] = add_diverged(blk, arm, skip[arm])
        complete[arm] = sorted(have)
    rows, checks = {}, {}
    per, extras, have = read_arm(a.eval_dir, "LCLeWM", counts, set())
    if per:
        rows["LC LeWM (raw interval, c = 4)"] = LA.arm_block(per, extras)
        complete["LCLeWM"] = sorted(have)
        checks["V-same-LC"] = same_lc(a.eval_dir, a.lc_eval_dir)
    c4 = os.path.join(a.eval_dir, "dino_c4.npz")
    if os.path.exists(c4):
        rows["DINO-WM all9-lr (probe, c = 4)"], checks["V-same-DINO"] = dino_c4(lc_dino, c4, counts)
    cp = copy_frame3(a.eval_dir, counts, skip["LeWMfs"])
    if cp:
        rows["copy (frame 3)"] = cp
    gc = {k: gate_counts(v) for k, v in {**arms, **{r: b for r, b in rows.items() if "gate" in b}}.items()}
    h1, h2 = hypotheses(gc)
    LCV = json.load(open(a.lc_values))
    narr = {}
    for name, b in {**arms, **rows}.items():
        if "gate" not in b:
            continue
        narr[name] = {"gate": gc.get(name), "e_median": e_median(b["gate"]), "a420_class_u_rel": (b.get("large") or {}).get("a420", {}).get("class_u_rel"),
                      "a420_judged_class": (b.get("large") or {}).get("a420", {}).get("judged_class")}
        if name in LC_SAME and LC_SAME[name] in LCV["arms"]:
            narr[name]["lc_same_arm"] = {"arm": LC_SAME[name], "e_median_steps_1_12_c1": e_median(LCV["arms"][LC_SAME[name]]["gate"])}
    V = {"arms": arms, "rows": rows, "gate_counts": gc, "hypotheses": {"H-FS1": h1, "H-FS2": h2}, "narrative": narr, "checks": checks, "complete": complete,
         "diverged": diverged, "first_run_stopped": first_stopped}
    V["checks"]["inputs_same_after"] = before == {p: sha256(p) for p in ins}
    V["meta"] = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "design": DESIGN, "steps": {"rollout": S.ROLL, "one_step": S.ONE, "E1": "z1[:, 4:13]"},
                 "copies": {"n3_stats": N3_REC, "lc_analyze": LCA_REC}, "inputs_sha256": before, "script_sha256": sha256(os.path.abspath(__file__)),
                 "seconds": round(time.time() - t0, 1)}
    os.makedirs(a.out, exist_ok=True)
    A.write_new(os.path.join(a.out, "lcfs_values.json"), json.dumps(A.clean(V), indent=1, ensure_ascii=False))
    A.write_new(os.path.join(a.out, "lcfs_tables.md"), tables(A.clean(V)))
    print(f"wrote {a.out}", flush=True)
    return 0


def tables(V):
    f3, bt = LA.f3, LA.bt
    L = ["# LC-fs: LeWM and LeHami at frameskip 5 on cloth, c = 4 (values)", "",
         f"Rule: {DESIGN}. LC's measure and gate over steps 4-12 (n3_stats, lc_analyze copies with the step lists changed). Values and marks only. Made {V['meta']['utc']}.",
         "", "## Gate (run-checkpoints)", "", "| row | self-fed steps | run-checkpoints | G1 | G2 | G3 | gate |", "|---|---|---|---|---|---|---|"]
    sf = {"LeWMfs": "9", "LHfsA": "9", "LHfsB": "9", "LC LeWM (raw interval, c = 4)": "45 raw", "DINO-WM all9-lr (probe, c = 4)": "9"}
    for k, g in V["gate_counts"].items():
        L.append(f"| {k} | {sf.get(k, '-')} | {g['run_checkpoints']} | {g['G1']} | {g['G2']} | {g['G3']} | {'passed' if g['passed'] else 'not passed'} |")
    L += ["", "## Hypotheses", ""] + [f"- {h}: {v['mark']}" + (f" ({v['why']})" if v.get("why") else "") for h, v in V["hypotheses"].items()]
    L += ["", "## e (median over run-checkpoints and the nine sizes; per size)", "", "| row | all | " + " | ".join(LA.LC.NINE) + " | LC same arm (steps 1-12, c = 1): all |",
          "|---|---|" + "---|" * len(LA.LC.NINE) + "---|"]
    for k, n in V["narrative"].items():
        lc = n.get("lc_same_arm")
        L.append(f"| {k} | {f3(n['e_median']['all'])} | " + " | ".join(f3(n["e_median"]["per_size"][s]) for s in LA.LC.NINE) + " | "
                 + (f"{lc['arm']} {f3(lc['e_median_steps_1_12_c1']['all'])}" if lc else "-") + " |")
    allrows = {**V["arms"], **V["rows"]}
    L += ["", "## Small side (0.10x judged; 0.20, 0.15x narrative)", "", "| row | size | u_edge (arm) | class u_edge | u_rel (arm) | class u_rel | judged class |", "|---|---|---|---|---|---|---|"]
    for a, b in allrows.items():
        for s in LA.SMALL:
            x = (b.get("small") or {}).get(s)
            if x:
                L.append(f"| {a} | {s} | {bt(x['u_edge']['arm'])} | {x['class_u_edge']} | {bt(x['u_rel']['arm'])} | {x['class_u_rel']} | {x.get('judged_class')} |")
    L += ["", "## Large side (4.2x judged, 3.5x with it)", "", "| row | size | u_rel (arm) | class | judged class |", "|---|---|---|---|---|"]
    for a, b in allrows.items():
        for s in LA.LARGE:
            x = (b.get("large") or {}).get(s)
            if x:
                L.append(f"| {a} | {s} | {bt(x['u_rel']['arm'])} | {x['class_u_rel']} | {x.get('judged_class')} |")
    L += ["", "## Steps (arm values, k = 4..12): g_roll(k) / g_one(k)", ""]
    for a, b in allrows.items():
        for key in ("steps_a010", "steps_a420"):
            t = b.get(key)
            if t:
                L.append(f"- {a} {key[6:]}: " + ", ".join(f"k{k} {f3(t['g_roll'][k]['value'])}/{f3(t['g_one'][k]['value']) if k in t['g_one'] else '-'}"
                                                   for k in sorted(t["g_roll"], key=int) if int(k) >= C4))
    if V["diverged"]:
        L += ["", "## Training diverged (G2 and G3 counted as failing)", ""] + [f"- {x['arm']} seed {x['seed']}: step {x['step']} (first run {x['first_run_step']})" for x in V["diverged"]]
    if V["first_run_stopped"]:
        L += ["", "## First run stopped (not used)", ""] + [f"- {x['arm']} seed {x['seed']}: step {x['step']}" for x in V["first_run_stopped"]]
    L += ["", "## Checks", ""] + [f"- {k}: " + json.dumps({kk: vv for kk, vv in v.items() if kk != "detail"} if isinstance(v, dict) else v, ensure_ascii=False) for k, v in V["checks"].items()]
    L += ["", "## Complete", ""] + [f"- {k}: " + (", ".join(v) or "-") for k, v in V["complete"].items()]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    sys.exit(main())
