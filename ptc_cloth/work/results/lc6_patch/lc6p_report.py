"""LC6-patch Stage 3 report: gates, out-of-range quantities and the hypothesis marks of the twelve arm runs (design 5.4, 5.5, 6 with the 14:42:01Z addition; Engineer
E3-E6; Coder 2026-11-30). CPU, dino_wm env. Values and marks only; the sentences of the verdict are the Designer's. Nothing but the paths is printed.

Steps 4-12: results/lehami_lcfs/lcfs_report.py is imported unchanged (its copies of n3_stats.py and lc_analyze.py with steps 4..12, Engineer-passed in LC-fs).
Inputs: <RUNS>/eval/<kind><arm>_s<seed>_e<k>.npz (lc6p_eval.py; kinds PT, PV; arms A, B, C; seeds 0, 1; k = 26..30), Stage 0's vread.npz / vread.json (the decoder
  pair on real tokens), dino_c4.npz / dino_c4.json / stage0.json (DINO-WM all9-lr, V-ref), counts.npz, LC's dino_all9lr.npz (the probe's fitting latents),
  stage1/run_status_seed<0,1>.json (Engineer A7).
Decoder reading (PT-A, PT-B, PT-C; the judgement, design 5.2): parts as lc6p_stage0 "shared": px/recon = vread px_pair (episode n by D_(n mod 2) from its real tokens),
  px/<label> = the rollout drawn by D_(n mod 2) (steps 0-3 = recon, not read), ahead1/<label> = the one step, z1 = lc6p_eval's (standardized tokens). lc_analyze_fs:
  in_range_gate (G1 = P_EncDec, G2 e, G3 E1), small_side, large_side, steps_table, E1 of the out-of-range sets. V-read-D (Stage 0, the pair) decides the sets used:
  the 0.10x class needs ln1/a010 (and bn1/a026 when the class falls back to u_rel: lc_analyze.judge_small, V-pos not used here), the 4.2x class pr420/a420 and a248.
Probe reading (PV-A, PV-B, PV-C: the values; PT: the second reading; narrative except PV's G3): lc_analyze_fs.checkpoint_parts(dino=True) + arm_block with LC's
  DINO-WM probe pair (zfit, zs, zv and z_real of dino_all9lr.npz: the same frozen DINOv2's token mean), z_roll / z_one = lc6p_eval's de-standardized mean tokens,
  z1 = lc6p_eval's (PV: the standardized mean token; PT: the standardized 196 tokens).
Diverged seeds (3.5, 6): an arm's seed in a run_status "diverged" entry is not read; its five run-checkpoints count as failing G2 and G3 (G1 null). The narrative of
  PT-C and PV-C is "학습 발산" without values when one of their seeds diverged (14:42:01Z; Engineer 7, fix 1).
V-complete (E6): every run-checkpoint file has all sets, z1 finite at steps 4-12 and, for PT, px/roll and px/one of shape (episodes, 13) finite at steps 4-12.
Counts: n_G2(X), n_G3(X) of the ten run-checkpoints; "passes" = ten run-checkpoints passing G1-G3 (PT by the decoder; PV: G3 only, design 5.4).
Marks (design 6): H-gate, H-token (with the 14:42:01Z rule for diverged seeds), H-form, H-out small (0.10x u_edge) and large (4.2x u_rel): D = u(PT-C) - u(X) per
  seed (seed values = the mean of the five checkpoints' point values), N = the larger |seed 0 - seed 1| of the two arms, true when both D >= max(0.15, 2N), false when
  both D < 0.05; read only when X and PT-C pass the gate and the set passes V-read-D. V-ref (stage0.json): G1 or G2 failing -> H-gate, H-form, H-out 가를 수 없음;
  G3 failing -> H-token too.
Outputs (never overwritten): <out>/lc6p_values.json, lc6p_tables.md.
usage: CUDA_VISIBLE_DEVICES= envs/dino_wm/bin/python -I results/lc6_patch/lc6p_report.py [--runs runs/lc6_patch] [--out results/lc6_patch/out]
"""
import argparse
import glob
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("LP_ROOT") or os.environ.get("DINO_WORK") or HERE.parents[1])
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "results" / "lehami_lcfs"))
import lcfs_report as R  # noqa: E402  (n3_stats and lc_analyze copies with steps 4..12)
import lc6p_stage0 as S0  # noqa: E402  (the DINO-WM rows, shared decoder)

LA, S = R.LA, R.S
A, L = LA.A, LA.LC
TRUE, FALSE, UNDET, NOTREAD = "참", "거짓", "가를 수 없음", "읽지 않음"
DIV = "학습 발산"
ARMS = ("PTA", "PTB", "PTC", "PVA", "PVB", "PVC")
NAME = {"PTA": "PT-A", "PTB": "PT-B", "PTC": "PT-C", "PVA": "PV-A", "PVB": "PV-B", "PVC": "PV-C"}
SEEDS, KS = (0, 1), LA.KS
SMALL_SETS = ("ln1/a020", "ln1/a015", "ln1/a010", "bn1/a026")
LARGE_SETS = ("pr350/a350", "pr350/a248", "pr420/a420", "pr420/a248")


def dec_parts(E, vread, counts, label):
    """decoder parts of one PT run-checkpoint (lc6p_stage0.parts_of's "shared" lines with lc6p_eval's keys)"""
    parts = {}
    for key in L.SETS:
        cond, size = key.split("/")
        p = parts.setdefault(cond, {})
        p[f"{size}/px/real"] = np.asarray(counts[f"px/{key}"], np.float64)
        p[f"{size}/names"] = counts[f"names/{key}"]
        p[f"{size}/px/recon"] = np.asarray(vread[f"px_pair/{key}"], np.float64)
        roll = np.asarray(E[f"px/roll/{key}"], np.float64).copy()
        roll[:, :4] = p[f"{size}/px/recon"][:, :4]                      # given frames, not read (steps 4..12)
        p[f"{size}/px/{label}"] = roll
        p[f"{size}/ahead1/{label}"] = np.asarray(E[f"px/one/{key}"], np.float64)
        p[f"{size}/z1/{label}"] = np.asarray(E[f"z1/{key}"], np.float64)
        p[f"{size}/z1/copy"] = np.asarray(E[f"z1/copy/{key}"], np.float64)
    return parts


def probe_E(E, lcd, label):
    """the dict lc_analyze.checkpoint_parts(dino=True) reads: LC's DINO-WM probe latents + this run-checkpoint's mean tokens and z1"""
    d = {"zfit": lcd["zfit"]}
    for key in L.SETS:
        d[f"z_real/{key}"] = lcd[f"z_real/{key}"]
        d[f"z_roll/{label}/{key}"] = E[f"roll_mean/{key}"]
        d[f"z_one/{label}/{key}"] = E[f"one_mean/{key}"]
        d[f"z1/{label}/{key}"] = np.asarray(E[f"z1/{key}"], np.float64)
        d[f"z1/copy/{key}"] = np.asarray(E[f"z1/copy/{key}"], np.float64)
    for key in L.OOR_FIT:
        d[f"zs/{key}"] = lcd[f"zs/{key}"]
    d[f"zv/{L.VPOS_SET}"] = lcd[f"zv/{L.VPOS_SET}"]
    return d


class ProbeFitCache:
    """The probe fits of a probe reading depend only on LC's DINO-WM latents (zfit, zs, z_real) and counts.npz, the same objects for every run-checkpoint here.
    Inside this context lc_analyze_fs.fit_pair, lc_common.fit_rows and lc_common.Ridge.fit return the result of the first call with the same input objects
    (fit_pair: the out-of-range inputs are compared with the cached ones array for array). lc_analyze.py and lc_common.py are not edited; the values equal the
    uncached call (tests/test_stage3_report.py)."""

    def __init__(self):
        self.fit_calls, self.fit_pair_calls, self.rows_calls = 0, 0, 0

    def __enter__(self):
        LC_, la = L, LA
        self.saved = (la.fit_pair, LC_.fit_rows, LC_.Ridge)
        orig_pair, orig_rows, orig_ridge = self.saved
        cache_pair, cache_rows, cache_fit = [], [], []
        me = self

        def fit_pair(zfit, fit_px, oor, fit_ids_in, oor_names):
            for (z0, p0, oor0, ids0, names0, out) in cache_pair:
                if z0 is zfit and p0 is fit_px and list(ids0) == list(fit_ids_in) and oor0.keys() == oor.keys() and all(
                        all(np.array_equal(a, b) for a, b in zip(oor0[k], oor[k])) and np.array_equal(names0[k], oor_names[k]) for k in oor):
                    return out
            me.fit_pair_calls += 1
            out = orig_pair(zfit, fit_px, oor, fit_ids_in, oor_names)
            cache_pair.append((zfit, fit_px, oor, list(fit_ids_in), oor_names, out))
            return out

        def fit_rows(z, px):
            for (z0, p0, out) in cache_rows:
                if z0 is z and p0 is px:
                    return out
            me.rows_calls += 1
            out = orig_rows(z, px)
            cache_rows.append((z, px, out))
            return out

        class Ridge(orig_ridge):
            def fit(self, X, y):
                for (x0, y0, a0, out) in cache_fit:
                    if x0 is X and y0 is y and a0 == self.alpha:
                        return out
                me.fit_calls += 1
                out = orig_ridge.fit(self, X, y)
                cache_fit.append((X, y, self.alpha, out))
                return out
        la.fit_pair, LC_.fit_rows, LC_.Ridge = fit_pair, fit_rows, Ridge
        return self

    def __exit__(self, *exc):
        LA.fit_pair, L.fit_rows, L.Ridge = self.saved
        return False


def read_runs(eval_dir, arm, skip):
    files = {}
    for f in sorted(glob.glob(os.path.join(eval_dir, f"{arm}_s*_e*.npz"))):
        m = re.match(rf"^{arm}_s(\d+)_e(\d+)\.npz$", os.path.basename(f))
        if m and int(m.group(1)) not in skip:
            files[(int(m.group(1)), int(m.group(2)))] = f
    return files


def complete_check(E, kind, counts):
    """E6: every set's keys; z1 finite at steps 4-12; PT: px/roll and px/one of shape (episodes of counts.npz, 13) and finite at steps 4-12 (Engineer 7, fix 2:
    a NaN pixel count would make a ratio None and fail G1 / G2 silently)"""
    meta = json.loads(str(E["meta"]))
    keys = ["z1", "z1/copy", "roll_mean", "one_mean"] + (["px/roll", "px/one"] if kind == "PT" else [])
    ok = meta.get("max_eps", 0) == 0 and all(f"{q}/{k}" in E for q in keys for k in L.SETS)
    bad = []
    if ok:
        for k in L.SETS:
            n = len(counts[f"names/{k}"])
            if not np.isfinite(np.asarray(E[f"z1/{k}"])[:, 4:]).all():
                bad.append(f"z1/{k}")
            for q in (("px/roll", "px/one") if kind == "PT" else ()):
                x = np.asarray(E[f"{q}/{k}"])
                if x.shape != (n, 13) or not np.isfinite(x[:, 4:]).all():
                    bad.append(f"{q}/{k}")
    return bool(ok and not bad), meta, bad


def dec_block(per, vr_ok):
    gs = {l: LA.in_range_gate(parts, l) for parts, l in per.values()}
    blk = {"labels": sorted(l for _, l in per.values()), "gate": {"per_checkpoint": gs, "passed": bool(len(gs) == 10 and all(v["passed"] for v in gs.values()))},
           "small": LA.small_side(per), "large": LA.large_side(per), "V-read-D": vr_ok}
    for size in LA.SMALL:
        b = blk["small"][size]
        b["judged_class"] = LA.judge_small(b["class_u_edge"], b["class_u_rel"], vr_ok[f"ln1/{size}"], vr_ok["bn1/a026"], True)
    for size in LA.LARGE:
        cond = "pr" + size[1:]
        b = blk["large"][size]
        b["judged_class"] = b["class_u_rel"] if vr_ok[f"{cond}/{size}"] and vr_ok[f"{cond}/{LA.PARTNER}"] else "not used (V-read-D)"
    blk["steps_a010"] = LA.steps_table(per, "ln1/a010", +1.0)
    blk["steps_a420"] = LA.steps_table(per, "pr420/a420", -1.0)
    blk["E1_out_of_range"] = {key: A.tree({sd: {k: S.label_draws(parts[key.split("/")[0]], key.split("/")[1], l, +1.0)["E1"] for (sd2, k), (parts, l) in per.items() if sd2 == sd}
                                            for sd in sorted({sd for sd, _ in per})})[0]["arm"] for key in ("ln1/a020", "ln1/a015", "ln1/a010", "pr350/a350", "pr420/a420")}
    return blk


def add_diverged(blk, arm, skip):
    g = blk.setdefault("gate", {"per_checkpoint": {}, "passed": False})
    for sd in sorted(skip):
        for k in KS:
            g["per_checkpoint"][LA.label_of(arm, sd, k)] = {"diverged": True, "G1": None, "G2": False, "G3": False, "values": {}}
        g["passed"] = False
    return blk


def counts_of(blk, g3_only=False):
    g = blk.get("gate", {}).get("per_checkpoint", {})
    n2, n3 = sum(bool(v["G2"]) for v in g.values()), sum(bool(v["G3"]) for v in g.values())
    passed = len(g) == 10 and (n3 == 10 if g3_only else blk["gate"]["passed"])
    return {"run_checkpoints": len(g), "G1": sum(bool(v["G1"]) for v in g.values()), "G2": n2, "G3": n3, "passes": bool(passed), "rule": "G3 only" if g3_only else "G1-G3"}


def seed_vals(block_side, size, q):
    s = block_side[size][q]["seeds"]
    return {int(sd): v["value"] for sd, v in s.items()}


def h_out(dec, x, q_side, size, q, vr_sets):
    """D = u(PT-C) - u(X) per seed; N = the larger seed difference of the two arms"""
    if not all(dec["PTC"]["V-read-D"][s] and dec[x]["V-read-D"][s] for s in vr_sets):
        return {"mark": UNDET, "why": f"V-read-D fails on {vr_sets}"}
    uc, ux = seed_vals(dec["PTC"][q_side], size, q), seed_vals(dec[x][q_side], size, q)
    if not all(uc.get(sd) is not None and ux.get(sd) is not None for sd in SEEDS):
        return {"mark": UNDET, "why": "a seed value is missing", "u_PTC": uc, "u_X": ux}
    D = {sd: uc[sd] - ux[sd] for sd in SEEDS}
    N = max(abs(uc[0] - uc[1]), abs(ux[0] - ux[1]))
    thr = max(0.15, 2 * N)
    t, f = all(D[sd] >= thr for sd in SEEDS), all(D[sd] < 0.05 for sd in SEEDS)
    out = {"mark": TRUE if t else (FALSE if f else UNDET), "D": D, "N": N, "threshold": thr, "u_PTC": uc, "u_X": ux}
    if all(D[sd] <= -thr for sd in SEEDS):
        out["note"] = "Hamiltonian arm 이 더 당긴다"
    if not t and not f:
        out["note_small_difference"] = "noise floor 아래의 점 값 차" if all(abs(D[sd]) < thr for sd in SEEDS) else None
    return out


def hypotheses(nc, dec, div, vref):
    """nc {arm: counts} (PT by the decoder, PV by G3); dec {PT arm: decoder block}; div {arm: diverged seeds}; vref stage0.json V-ref"""
    H = {}
    fails = lambda a: nc[a]["G2"] <= 5 or nc[a]["G3"] <= 5
    gate_ok = vref["G1_all"] and vref["G2_all"]
    div_note = lambda arms: [DIV + f" ({NAME[a]})" for a in arms if div[a]]
    # H-gate
    passing = [a for a in ("PTA", "PTB") if nc[a]["passes"]]
    m = TRUE if passing else (FALSE if all(fails(a) for a in ("PTA", "PTB")) else UNDET)
    H["H-gate"] = {"mark": m if gate_ok else UNDET, "mark_before_V-ref": m, "arms_passing": [NAME[a] for a in passing], "notes": div_note(("PTA", "PTB"))
                   + ([] if gate_ok else ["V-ref 의 G1 이나 G2 실패: 가를 수 없음"])}
    # H-token (14:42:01Z rule)
    used = [x for x in ("A", "B") if not div["PT" + x] and not div["PV" + x]]
    t = any(nc["PT" + x]["G3"] == 10 and nc["PV" + x]["G3"] <= 5 for x in used)
    f = len(used) == 2 and all(nc["PT" + x]["G3"] <= 5 or nc["PV" + x]["G3"] == 10 for x in used)
    m = TRUE if t else (FALSE if f else UNDET)
    sent = []
    if m == FALSE:
        for x in used:
            if nc["PT" + x]["G3"] <= 5:
                sent.append(f"{x}: token 196 개를 써도 LeHami predictor 는 cloth 의 움직임을 배우지 못한다")
            if nc["PV" + x]["G3"] == 10:
                sent.append(f"{x}: vector 하나로도 이 frame 간격과 recipe 에서는 움직임을 배운다")
    H["H-token"] = {"mark": m if vref["G3_all"] else UNDET, "mark_before_V-ref": m, "forms_used": used, "sentences": sent,
                    "notes": ([DIV + " (쓰지 않은 꼴이 있다)"] if len(used) < 2 else []) + ([] if vref["G3_all"] else ["V-ref 의 G3 실패: 가를 수 없음"]),
                    "n_G3": {NAME[a]: nc[a]["G3"] for a in ("PTA", "PTB", "PVA", "PVB")}}
    # H-form
    c_ok = nc["PTC"]["passes"]
    if c_ok and all(fails(a) for a in ("PTA", "PTB")):
        m = TRUE
    elif c_ok and passing:
        m = FALSE
    else:
        m = UNDET
    H["H-form"] = {"mark": m if gate_ok else UNDET, "mark_before_V-ref": m, "PT-C_passes": c_ok,
                   "notes": ([] if c_ok else ["free 꼴도 이 recipe 로는 gate 를 넘지 못한다"]) + div_note(("PTA", "PTB", "PTC")) + ([] if gate_ok else ["V-ref 의 G1 이나 G2 실패: 가를 수 없음"])}
    # H-out
    for side, q_side, size, q, sets in (("small", "small", "a010", "u_edge", ("ln1/a010",)), ("large", "large", "a420", "u_rel", ("pr420/a420", "pr420/a248"))):
        if not c_ok or not passing:
            H[f"H-out ({side})"] = {"mark": NOTREAD, "why": "X 와 PT-C 가 모두 gate 를 넘어야 읽는다"}
            continue
        per_x = {NAME[x]: h_out(dec, x, q_side, size, q, sets) for x in passing}
        for v in per_x.values():
            if not gate_ok:
                v["mark_before_V-ref"], v["mark"] = v["mark"], UNDET
        H[f"H-out ({side})"] = {"per_arm": per_x}
    return H


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=str(ROOT / "runs" / "lc6_patch"))
    ap.add_argument("--counts", default=str(ROOT / "runs" / "lehami_cloth" / "prep" / "counts.npz"))
    ap.add_argument("--lc_dino", default=str(ROOT / "runs" / "lehami_cloth" / "eval" / "dino_all9lr.npz"))
    ap.add_argument("--out", default=str(HERE / "out"))
    a = ap.parse_args(argv)
    for f in ("lc6p_values.json", "lc6p_tables.md"):
        if os.path.exists(os.path.join(a.out, f)):
            raise SystemExit(f"{a.out}/{f} exists: the outputs are never overwritten")
    t0 = time.time()
    runs = Path(a.runs)
    st0 = runs / "stage0"
    ins = sorted(glob.glob(str(runs / "eval" / "*.npz"))) + [str(st0 / f) for f in ("vread.npz", "vread.json", "dino_c4.npz", "dino_c4.json", "stage0.json")]
    ins += [a.counts, a.lc_dino] + sorted(glob.glob(str(runs / "stage1" / "run_status_seed*.json")))
    before = {p: R.sha256(p) for p in ins}
    counts = dict(np.load(a.counts, allow_pickle=False))
    lcd = dict(np.load(a.lc_dino, allow_pickle=False))
    vread = dict(np.load(st0 / "vread.npz", allow_pickle=False))
    vr = json.load(open(st0 / "vread.json"))
    vr_ok = {k: all(v["in_band"].values()) for k, v in vr["sets"].items()}
    s0 = json.load(open(st0 / "stage0.json"))
    vref = s0["V-ref"]
    diverged, first = [], []
    for f in sorted(glob.glob(str(runs / "stage1" / "run_status_seed*.json"))):
        j = json.load(open(f))
        diverged += j.get("diverged", [])
        first += j.get("first_run_stopped", [])
    div = {arm: {int(d["seed"]) for d in diverged if d["arm"].replace("-", "") == arm} for arm in ARMS}
    dec, probe, nc, complete = {}, {}, {}, {}
    with ProbeFitCache() as pc:
        for arm in ARMS:
            kind = arm[:2]
            files = read_runs(runs / "eval", arm, div[arm])
            per_d, per_p, ex_p, comp = {}, {}, {}, {}
            for (sd, k), f in files.items():
                E = dict(np.load(f, allow_pickle=False))
                ok, meta, bad = complete_check(E, kind, counts)
                lab = LA.label_of(arm, sd, k)
                comp[lab] = {"complete": ok, "not_complete": bad, "gpu": meta["device"], "weights_sha256": meta["weights_sha256"]}
                if kind == "PT":
                    per_d[(sd, k)] = (dec_parts(E, vread, counts, lab), lab)
                parts, ex = LA.checkpoint_parts(probe_E(E, lcd, lab), counts, lab, dino=True)
                per_p[(sd, k)] = (parts, lab)
                ex_p[lab] = ex
            complete[arm] = comp
            if kind == "PT":
                dec[arm] = add_diverged(dec_block(per_d, vr_ok) if per_d else {}, arm, div[arm])
            probe[arm] = add_diverged(LA.arm_block(per_p, ex_p) if per_p else {}, arm, div[arm])
            nc[arm] = counts_of(dec[arm]) if kind == "PT" else counts_of(probe[arm], g3_only=True)
    arr = dict(np.load(st0 / "dino_c4.npz", allow_pickle=False))
    dmeta = json.load(open(st0 / "dino_c4.json"))
    per, gates, small, large = S0.rows(arr, vread, dmeta, counts, "shared")
    dino = dec_block(per, vr_ok)
    H = hypotheses(nc, dec, div, vref)
    classes = {NAME[x]: {"a010_u_edge": dec[x]["small"]["a010"]["judged_class"], "a420_u_rel": dec[x]["large"]["a420"]["judged_class"]}
               for x in ("PTA", "PTB", "PTC") if nc[x]["passes"]}
    def narr_c(arm, value):
        """design 6, 14:42:01Z: the narrative of PT-C and PV-C is "학습 발산" without values when a seed diverged (Engineer 7, fix 1)"""
        return DIV if arm in ("PTC", "PVC") and div[arm] else value

    narr = {"classes_of_gate_passing_rows": classes,
            "DINO-WM all9-lr (shared decoder)": {"gate": counts_of(dino), "a010_u_edge": dino["small"]["a010"]["judged_class"], "a420_u_rel": dino["large"]["a420"]["judged_class"]},
            "free form, token count (PT-C vs PV-C, n_G3)": {"PT-C": narr_c("PTC", nc["PTC"]["G3"]), "PV-C": narr_c("PVC", nc["PVC"]["G3"])},
            "probe second reading (PT)": {NAME[x]: narr_c(x, counts_of(probe[x])) for x in ("PTA", "PTB", "PTC")},
            "probe reading (PV, G1-G3 narrative)": {NAME[x]: narr_c(x, counts_of(probe[x])) for x in ("PVA", "PVB", "PVC")},
            "e_median (decoder)": {NAME[x]: narr_c(x, R.e_median(dec[x]["gate"])) for x in ("PTA", "PTB", "PTC") if dec[x].get("gate")},
            "real_row": "u = 0 by definition (Real against itself); copy: E1 = 1 by definition"}
    if not nc["PTC"]["passes"]:
        narr["X next to DINO-WM (PT-C fails the gate)"] = {NAME[x]: classes.get(NAME[x]) for x in ("PTA", "PTB") if nc[x]["passes"]}
    V = {"counts": {NAME[k]: v for k, v in nc.items()}, "hypotheses": H, "decoder": {NAME[k]: v for k, v in dec.items()}, "probe": {NAME[k]: v for k, v in probe.items()},
         "dino": dino, "V-read-D": vr_ok, "V-ref": vref, "narrative": narr, "complete": complete, "diverged": diverged, "first_run_stopped": first,
         "checks": {"V-complete": all(len([1 for v in complete[a].values() if v["complete"]]) == 5 * (2 - len(div[a])) for a in ARMS)}}
    V["checks"]["inputs_same_after"] = before == {p: R.sha256(p) for p in ins}
    V["meta"] = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "design": "results/lab/design/20261130_lc6_patch/design.md (5, 6; d93f87c87ce6b58f)",
                 "steps": {"rollout": S.ROLL, "one_step": S.ONE}, "inputs_sha256": before, "script_sha256": R.sha256(os.path.abspath(__file__)),
                 "lcfs_report_sha256": R.sha256(R.__file__),
                 "probe_fits": {"fit_pair": pc.fit_pair_calls, "fit_rows": pc.rows_calls, "Ridge.fit": pc.fit_calls, "rule": "ProbeFitCache: one fit, reused"}, "seconds": round(time.time() - t0, 1)}
    os.makedirs(a.out, exist_ok=True)
    c = A.clean(V)
    A.write_new(os.path.join(a.out, "lc6p_values.json"), json.dumps(c, indent=1, ensure_ascii=False))
    A.write_new(os.path.join(a.out, "lc6p_tables.md"), tables(c))
    print(f"wrote {a.out}", flush=True)
    return 0


def tables(V):
    f3 = lambda x: "-" if x is None else f"{x:.3f}"
    L_ = ["# LC6-patch arms (values)", "", f"Made {V['meta']['utc']}. Steps 4-12. Marks only; the verdict sentences are the Designer's.", "",
          "## Gate counts (PT by the shared decoder, PV by G3)", "", "| arm | run-checkpoints | G1 | G2 | G3 | passes |", "|---|---|---|---|---|---|"]
    for k, v in V["counts"].items():
        L_.append(f"| {k} | {v['run_checkpoints']} | {v['G1']} | {v['G2']} | {v['G3']} | {v['passes']} |")
    L_ += ["", "## Hypotheses", ""]
    for k, v in V["hypotheses"].items():
        if "per_arm" in v:
            for x, w in v["per_arm"].items():
                L_.append(f"- {k}, {x}: {w['mark']} (D {json.dumps(w.get('D'))}, threshold {f3(w.get('threshold'))})")
        else:
            L_.append(f"- {k}: {v['mark']}" + (f" ({'; '.join(v.get('notes', []))})" if v.get("notes") else ""))
    L_ += ["", "## Out-of-range classes (decoder, judged)", "", "| row | 0.10x u_edge | 4.2x u_rel |", "|---|---|---|"]
    div_c = {d["arm"] for d in V.get("diverged", []) if d["arm"] in ("PT-C", "PV-C")}      # 14:42:01Z; Engineer 8: no values for a diverged C arm
    for k, v in V["decoder"].items():
        if k in div_c:
            L_.append(f"| {k} | 학습 발산 | 학습 발산 |")
        elif v.get("small"):
            L_.append(f"| {k} | {f3(v['small']['a010']['u_edge']['arm']['value'])} ({v['small']['a010']['judged_class']}) | "
                      f"{f3(v['large']['a420']['u_rel']['arm']['value'])} ({v['large']['a420']['judged_class']}) |")
    d = V["dino"]
    L_.append(f"| DINO-WM all9-lr | {f3(d['small']['a010']['u_edge']['arm']['value'])} ({d['small']['a010']['judged_class']}) | "
              f"{f3(d['large']['a420']['u_rel']['arm']['value'])} ({d['large']['a420']['judged_class']}) |")
    L_ += ["", f"## Checks: {json.dumps(V['checks'], ensure_ascii=False)}", "", f"Diverged: {json.dumps(V['diverged'], ensure_ascii=False)}"]
    return "\n".join(L_) + "\n"


if __name__ == "__main__":
    sys.exit(main())
