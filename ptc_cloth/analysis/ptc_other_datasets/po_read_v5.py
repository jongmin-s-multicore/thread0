"""VERSION 5 (= version 4 1f20da83 plus design 22, 7159cb79; replaces version 4; before any Pour Water value): the Pour Water deadline of 16.4 is
2026-12-09T04:00:00Z. Any Pour Water evaluation file (PT-C five, DINO-WM) with mtime after it, or files still missing when the reading time (--now, default
the clock) is after it -> mark and sentence "마감 뒤에 끝남 (16.4, 22)" and the line is not read. Prediction 12 ("a decided mark within the deadline")
is read with 04:00Z: true when the high mark is decided from files that all ended by 04:00Z; the result carries "04:00Z 로 읽음 (22절)". Nothing else changes.
VERSION 4 text follows.
VERSION 4 (= version 3 070660ca plus design 16-19, 4e31f1d6, Pour Water; replaces version 3; before any Pour Water value). Nothing of
Push Sand, PhyWorld, Cloth Move or 4.3 changes; Pour Water is a separate line (16.4) and is not in the 4.3 table.
Pour Water (16.3, 17, 19; layout Coder 2, results/ptc_other/po_pour_eval.py, SHA256SUMS_po_pour_eval, Engineer record 25):
  <RUNS>/pour/eval/<label>.npz, labels PTC_pour_s0_e26..e30 and DINOWM_pour; keys px/band/<real|encdec|roll|one>/<g>, px/full/... (n, 60), model frames
  0-59, roll and one NaN at 0-3; z1/<g>, z1/copy/<g> (n, 60); groups ind, low, high. Divergence: <RUNS>/pour/run_status_s0.json, a non-empty "diverged".
  The measurement is band (16.3); full is narrative. Window W = model steps 50-59 (17 Q2).
  gate per checkpoint (InD): G1 sum_{ep, W} encdec / sum real in [0.90, 1.10]; G2 mean over k in W of |ln(sum_ep roll_k / sum_ep encdec_k)| <= 0.20 (17);
    G3 E1 = mean over episodes of nanmean(z1[4:60]) / nanmean(copy[4:60]) <= 0.80 (17: steps 4-59). PT-C passes with >= 4 of 5 (divergence = fail); the
    base must pass (else "읽지 않음 (기준의 gate)").
  Per OoD group (high = verdict, low = second): V-read sum_W encdec / sum_W real >= 0.70 (else "읽지 않음 (V-read)"); steps of W with
    |mean_OoD encdec_k - mean_InD encdec_k| < 256 px (19) left out for both rows, fewer than 4 left -> "읽지 않음 (실제의 차가 작음)";
    r(k) = (mean_OoD pred_k - mean_InD pred_k) / (mean_OoD encdec_k - mean_InD encdec_k); R-bar = mean over kept k (pred = roll; one step narrative);
    PT-C value = mean of its five checkpoints; D = R-bar(PT-C) - R-bar(DINO-WM); interval: per group and quantity a new default_rng(0), multinomial weights
    for the OoD group first, then InD, 10,000 draws, the same weights for every checkpoint and both rows; marks of 4.1 (0.10, 0.05).
  Sentence (16.4): "물의 양에서도 PT-C 가 <mark> (seed 하나, 예비)" from the high group, with "물 적음에서는 <mark>" beside. Files missing -> 읽지 못함.
  V-repro: <RUNS>/pour/vrepro.json "passed" copied (narrative). Predictions 10 (PT-C passes the gate), 11 (high: "PT-C 가 더 지킨다"), 12 (a decided
  high mark at a reading time before 2026-12-09T02:00Z).
VERSION 3 text follows.
VERSION 3 (= version 2 70e724b9 plus the Engineer's record 18 (other datasets, 2026-12-08T12:1xZ); replaces version 2; before any Push Sand value):
the ACWM divergence record is <RUNS>/<ds>/run_status_s0.json {"diverged": [...], "first_run_stopped": [...]} written by the training chain
(run_po_sand_v2.sh) and the eval runner. The file is per seed, so any entry in its "diverged" list means PT-C seed 0 diverged; "first_run_stopped"
(a host accident followed by a clean rerun) is not divergence and is copied to the output as narrative. The version 1-2 path <RUNS>/<ds>/<ds>_s0/
status.json is still read when present (either file naming PTC divergence counts). Nothing else changes.
VERSION 2 text follows.
VERSION 2 (= version 1 4ac49daa plus design 15, 11ab4ec8 (deadline 2026-12-09, the user's words through Lab); replaces version 1; before any
PhyWorld seed 2 value): PhyWorld is read from seed 2 alone: the mark of seed 2 with "(seed 하나, 예비)" (가르지 못함 -> "가르지 못함 (seed 하나,
예비)"); seed 2 failing gate S -> "읽지 않음 (gate)"; seed 3 is not read ("뺌 (15)"). Cloth Move is not done: its line is "하지 않음 (마감)" and it is
not read. Predictions 3 and 4 are "읽지 못함 (seed 3 을 뺌)", 7 is "읽지 못함 (마감)". Nothing else changes.
VERSION 1 text follows.
Analyst (2026-12-08, before any new-run value): sealed reading of the PT-C recipe on other datasets (design results/lab/design/20261208_ptc_other_datasets/
design.md 8afac8c5: sections 4.1-4.3, 12, 13). It reads the evaluation arrays itself and applies the design's rules; the producer's report is compared afterwards.
File layout from Coder [e3084a] (2026-12-08T06:4xZ message).

ACWM (Push Sand "sand", Cloth Move "clothmove"): <RUNS>/<ds>/eval/<label>.npz, labels PTC_<ds>_s0_e26..e30 and DINOWM_<ds>; arrays (n_episode, 13), model steps 0-12:
  px/real/<g>, px/encdec/<g>, px/roll/<g> (steps 4-12), px/one/<g> (steps 4-12), z1/<g>, z1/copy/<g>; groups: sand ind / ood; clothmove ind / larger (verdict),
  smaller (narrative). Divergence: <RUNS>/<ds>/<ds>_s0/status.json "diverged" containing "PTC_<ds>_s0" (absent = none).
  retention r(k) = (mean_OoD pred_k - mean_InD pred_k) / (mean_OoD encdec_k - mean_InD encdec_k), k = 4..12 (pred = px/roll for the rollout R-bar, px/one for the
    one-step R-bar, narrative). Steps with |mean_OoD encdec_k - mean_InD encdec_k| < 256 px (one patch, 12.2 2; Coder: 224/14 = 16 px, group_stats.py l.67) are left
    out for both rows (decided from the point values); fewer than 4 steps left -> "읽지 않음 (실제의 차가 작음)". R-bar = mean of r(k) over the kept steps.
  PT-C row value = mean of the five checkpoints' R-bar (12.1 3); the base is its one checkpoint.
  gate per checkpoint (InD): G1 sum_{ep, k=4..12} encdec / sum real in [0.90, 1.10]; G2 mean over k = 4..12 of |ln(sum_ep roll_k / sum_ep encdec_k)| <= 0.10;
    G3 E1 = mean over episodes of nanmean(z1[4:13]) / nanmean(copy[4:13]) <= 0.80. PT-C passes with >= 4 of 5 (divergence = fail); the base must pass, else the
    dataset is "읽지 않음 (기준의 gate)"; PT-C failing -> "읽지 않음 (PT-C 의 gate)".
  V-read: OoD group sum_{k=4..12} encdec / sum real >= 0.70, else "읽지 않음 (V-read)".
  D = R-bar(PT-C) - R-bar(DINO-WM). Interval: per dataset and quantity a new default_rng(0); multinomial weights for the OoD group first, then the InD group (12.1 4);
    the same weights for every checkpoint of both rows; 10,000 draws; 95 % percentiles. Marks: PT-C 가 더 지킨다 = D >= 0.10 and lo > 0; 다르지 않다 = |D| < 0.05
    and -0.10 < lo, hi < 0.10; PT-C 가 덜 지킨다 = D <= -0.10 and hi < 0; else 가르지 못함. One seed -> "(seed 하나, 예비)".
PhyWorld seeds 2, 3 (4.2): <RUNS>/pw/eval/PTC_s<S>_e<k>_dec.npz (k = 26..30), DINO-WM row <RUNS>/pw/stage0/dino_step60000.npz; tools unchanged from PW-patch:
  pw_common.phy() (make_report.analyse, report_lehami.summarize / gate, RR.boot) and pw_report.judge (gate S: ID one step mean 2.30-2.70, slope >= 0.8, readable
  videos >= 90 %). PT-C seed passes S with >= 4 of 5 checkpoints; divergence (<RUNS>/pw/stage1/run_status_seed<S>.json "diverged" PTC) = fail.
  per video (fast group, id radius): one step = mean of frames 4..12 of vx onestep; rollout k = 10 = frame 13 of vx rollout (pw_report's k10 = 13). PT-C seed value =
    nanmean over its five checkpoints. d = mean over videos of (PT-C - DINO-WM), interval RR.boot (video-paired, default_rng(0), 10,000; videos with a value in
    both). Marks: PT-C 가 더 따라간다 = d >= 0.3 and lo > 0; 다르지 않다 = |d| < 0.15 and -0.3 < lo, hi < 0.3; PT-C 가 덜 따라간다 = d <= -0.3 and hi < 0;
    else 가르지 못함. Rollout is the verdict; one step the second.
  two-seed sentence (mid4 follow-up 4.3, 12.1 2): the same named mark in both -> "<mark> (두 seed)"; one named, the other 가르지 못함 -> "<mark> (seed 하나, 예비,
    seed k 는 가르지 못함)"; one named, the other failing S -> "<mark> (seed 하나, 예비, seed k 는 gate S)"; two different named marks -> "가르지 못함 (seed 사이에
    다름)"; both 가르지 못함 -> "가르지 못함 (두 seed)"; one 가르지 못함 and the other failing S -> "가르지 못함 (seed 하나, seed k 는 gate S)"; both failing S ->
    "읽지 않음 (gate S, 두 seed)". Seeds 0, 1 (stored PW-patch files, if given by --pw01 DIR) are narrative only (0절).
4.3 (paper sentence, first wave = Push Sand and PhyWorld rollout): each read dataset gives "더" (its named "더 지킨다 / 더 따라간다", one-seed forms included, 12.1 2),
  "no" (다르지 않다 or 덜), "und" (가르지 못함) or unread (읽지 않음 / missing).
  both "더" -> 넓어진다; one "더" and one "no" -> 경계 "이득은 <A> 에서는 나왔고 <B> 에서는 나오지 않았다"; both "no" -> 경계 "이득은 cloth_sim 의 크기에서만 보였다.
  Push Sand 의 모래 양과 PhyWorld 의 공 속도에서는 나오지 않았다"; any "und" -> "가르지 못함" with "<other> 에서는 이득이 나오지 않았다" (other "no") or "<other> 에서는
  나왔다 (<und> 은 가르지 못함)" (other "더"); one dataset unread -> the read one alone ("이득은 <A> 에서는 나왔다" / "<A> 에서는 이득이 나오지 않았다" / 가르지 못함)
  with "<B> 는 읽지 않음 (<까닭>)"; both unread -> "읽지 못함". "(seed 하나, 예비)" is added for one-seed datasets. Cloth Move: its own line ("같은 성질의 다른 simulator").
Predictions 1-7 (design 9).
Usage: CUDA_VISIBLE_DEVICES= envs/dino_wm/bin/python -I po_read_v2.py RUNS_DIR OUT_JSON [--pw01 DIR] [--draws N (tests only)]. Prints only "wrote <path>".
Run under the host's memory cap (systemd-run --user --scope -p MemoryMax=8G -p MemorySwapMax=0).
"""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
C = slice(4, 13)
KS = (26, 27, 28, 29, 30)
PATCH_PX = 256.0
NR = "읽지 못함"
MORE_S, SAME, LESS_S, UND = "PT-C 가 더 지킨다", "다르지 않다", "PT-C 가 덜 지킨다", "가르지 못함"
MORE_P, LESS_P = "PT-C 가 더 따라간다", "PT-C 가 덜 따라간다"
DSNAME = {"sand": "Push Sand", "clothmove": "Cloth Move", "pw": "PhyWorld"}
OODG = {"sand": "ood", "clothmove": "larger"}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def pct(x):
    x = np.asarray(x, np.float64)
    x = x[np.isfinite(x)]
    return (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))) if len(x) else (None, None)


def e1(z1, cp):
    z1, cp = np.asarray(z1, np.float64)[:, C], np.asarray(cp, np.float64)[:, C]
    r = np.nanmean(z1, 1) / np.nanmean(cp, 1)
    r = r[np.isfinite(r)]
    return float(r.mean()) if len(r) else None


def acwm(RUNS, ds, DRAWS, reg):
    ev = RUNS / ds / "eval"
    labs = [f"PTC_{ds}_s0_e{k}" for k in KS]
    base = f"DINOWM_{ds}"
    files = {l: ev / f"{l}.npz" for l in labs + [base]}
    have = {l: f for l, f in files.items() if f.exists()}
    st = RUNS / ds / f"{ds}_s0" / "status.json"
    div = False
    if reg(st):
        div = f"PTC_{ds}_s0" in json.load(open(st)).get("diverged", [])
    st3 = RUNS / ds / "run_status_s0.json"
    stopped = None
    if reg(st3):
        j3 = json.load(open(st3))
        div = div or len(j3.get("diverged", []) or []) > 0
        stopped = j3.get("first_run_stopped")
    out = {"dataset": DSNAME[ds], "files": len(have), "diverged": div}
    if stopped:
        out["first_run_stopped (서술)"] = stopped
    if base not in have or (len([l for l in labs if l in have]) < 5 and not div):
        out["mark"] = NR
        return out
    for f in have.values():
        reg(f)
    og = OODG[ds]
    data = {}
    for l, f in have.items():
        z = np.load(f, allow_pickle=False)
        data[l] = {g: {q: np.asarray(z[f"{q}/{g}"], np.float64) for q in ("px/real", "px/encdec", "px/roll", "px/one", "z1", "z1/copy")}
                   for g in ("ind", og) if f"px/real/{g}" in z.files}
    d0 = data[base]
    real_o, real_i = d0[og]["px/real"], d0["ind"]["px/real"]
    enc_o, enc_i = d0[og]["px/encdec"], d0["ind"]["px/encdec"]
    # V-read
    vread = float(np.nansum(enc_o[:, C]) / np.nansum(real_o[:, C]))
    dr = np.nanmean(enc_o[:, C], 0) - np.nanmean(enc_i[:, C], 0)
    kept = [k for k in range(9) if abs(dr[k]) >= PATCH_PX]
    out.update({"V-read": vread, "V-read_ok": vread >= 0.70, "kept_steps": [k + 4 for k in kept], "n_kept": len(kept)})

    def gate(l):
        dd = data[l]["ind"]
        g1 = float(np.nansum(dd["px/encdec"][:, C]) / np.nansum(dd["px/real"][:, C]))
        e = [abs(math.log(np.nansum(dd["px/roll"][:, 4 + k]) / np.nansum(dd["px/encdec"][:, 4 + k]))) for k in range(9)]
        g2 = float(np.mean(e))
        g3 = e1(dd["z1"], dd["z1/copy"])
        return {"G1": g1, "G2_e": g2, "G3_E1": g3, "pass": bool(0.90 <= g1 <= 1.10 and g2 <= 0.10 and g3 is not None and g3 <= 0.80)}

    gates = {l: gate(l) for l in data}
    n_ptc = sum(gates[l]["pass"] for l in labs if l in data)
    ptc_pass = (not div) and n_ptc >= 4
    base_pass = gates[base]["pass"]
    out.update({"gate": gates, "PTC_n_pass": n_ptc, "PTC_pass": ptc_pass, "base_pass": base_pass})

    def rbar(l, q, Wo=None, Wi=None):
        po, pi_ = data[l][og][q][:, C], data[l]["ind"][q][:, C]
        if Wo is None:
            num = np.nanmean(po, 0) - np.nanmean(pi_, 0)
            den = dr
            r = num / den
            return float(np.mean(r[kept])) if kept else float("nan")
        po0, pi0 = np.nan_to_num(po), np.nan_to_num(pi_)
        eo0, ei0 = np.nan_to_num(enc_o[:, C]), np.nan_to_num(enc_i[:, C])
        mo = (Wo @ po0) / Wo.sum(1, keepdims=True)
        mi = (Wi @ pi0) / Wi.sum(1, keepdims=True)
        do = (Wo @ eo0) / Wo.sum(1, keepdims=True) - (Wi @ ei0) / Wi.sum(1, keepdims=True)
        r = (mo - mi) / do
        return np.mean(r[:, kept], 1)

    for q, nm in (("px/roll", "rollout"), ("px/one", "one_step")):
        rp = float(np.mean([rbar(l, q) for l in labs if l in data]))
        rb = rbar(base, q)
        rng = np.random.default_rng(0)
        no, ni = real_o.shape[0], real_i.shape[0]
        Wo = rng.multinomial(no, np.full(no, 1 / no), size=DRAWS).astype(np.float64)
        Wi = rng.multinomial(ni, np.full(ni, 1 / ni), size=DRAWS).astype(np.float64)
        bp = np.mean([rbar(l, q, Wo, Wi) for l in labs if l in data], 0) if kept else np.full(DRAWS, np.nan)
        bb = rbar(base, q, Wo, Wi) if kept else np.full(DRAWS, np.nan)
        D = rp - rb
        lo, hi = pct(bp - bb)
        out[nm] = {"Rbar_PTC": rp, "Rbar_DINOWM": rb, "Rbar_PTC_ckpt": {l: rbar(l, q) for l in labs if l in data}, "D": D, "lo": lo, "hi": hi}
    if not base_pass:
        mk = "읽지 않음 (기준의 gate)"
    elif not ptc_pass:
        mk = "읽지 않음 (PT-C 의 gate)"
    elif not out["V-read_ok"]:
        mk = "읽지 않음 (V-read)"
    elif len(kept) < 4:
        mk = "읽지 않음 (실제의 차가 작음)"
    else:
        D, lo, hi = out["rollout"]["D"], out["rollout"]["lo"], out["rollout"]["hi"]
        if D >= 0.10 and lo > 0:
            mk = MORE_S
        elif abs(D) < 0.05 and lo > -0.10 and hi < 0.10:
            mk = SAME
        elif D <= -0.10 and hi < 0:
            mk = LESS_S
        else:
            mk = UND
    out["mark"] = mk
    out["sentence"] = f"{mk} (seed 하나, 예비)" if not mk.startswith("읽지") and mk != NR else mk
    return out


def pour(RUNS, DRAWS, reg, now=None):
    import datetime as _dt
    DL = _dt.datetime(2026, 12, 9, 4, 0, tzinfo=_dt.timezone.utc)
    ev = RUNS / "pour" / "eval"
    labs = [f"PTC_pour_s0_e{k}" for k in KS]
    base = "DINOWM_pour"
    have = {l: ev / f"{l}.npz" for l in labs + [base] if (ev / f"{l}.npz").exists()}
    mt = [_dt.datetime.fromtimestamp(f.stat().st_mtime, _dt.timezone.utc) for f in have.values()]
    late = any(m > DL for m in mt) or (now is not None and now > DL and len(have) < len(labs) + 1)
    if late:
        return {"dataset": "Pour Water", "files": len(have), "file_mtime_max": max(mt).strftime("%Y-%m-%dT%H:%M:%SZ") if mt else None,
                "mark": "마감 뒤에 끝남 (16.4, 22)", "sentence": "Pour Water 는 마감 뒤에 끝남 (16.4, 22: 2026-12-09T04:00Z)"}
    div = False
    st = RUNS / "pour" / "run_status_s0.json"
    if reg(st):
        div = len(json.load(open(st)).get("diverged", []) or []) > 0
    out = {"dataset": "Pour Water", "files": len(have), "diverged": div}
    vr = RUNS / "pour" / "vrepro.json"
    if reg(vr):
        out["V-repro (서술)"] = json.load(open(vr)).get("passed")
    if base not in have or (len([l for l in labs if l in have]) < 5 and not div):
        out["mark"] = NR
        out["sentence"] = "읽지 못함 (평가 file 이 없음)"
        return out
    for f in have.values():
        reg(f)
    W = slice(50, 60)
    data = {}
    for l, f in have.items():
        z = np.load(f, allow_pickle=False)
        data[l] = {(m, q, g): np.asarray(z[f"px/{m}/{q}/{g}"], np.float64) for m in ("band", "full") for q in ("real", "encdec", "roll", "one")
                   for g in ("ind", "low", "high")}
        data[l].update({("z1", g): np.asarray(z[f"z1/{g}"], np.float64) for g in ("ind",)})
        data[l].update({("cp", g): np.asarray(z[f"z1/copy/{g}"], np.float64) for g in ("ind",)})
        for k, v in data[l].items():
            if v.ndim != 2 or v.shape[1] != 60:
                raise SystemExit(f"RECORD PROBLEM: {l} {k} shape {v.shape}")

    def gate(l):
        d = data[l]
        g1 = float(np.nansum(d[("band", "encdec", "ind")][:, W]) / np.nansum(d[("band", "real", "ind")][:, W]))
        e = [abs(math.log(np.nansum(d[("band", "roll", "ind")][:, k]) / np.nansum(d[("band", "encdec", "ind")][:, k]))) for k in range(50, 60)]
        z1, cp = d[("z1", "ind")][:, 4:60], d[("cp", "ind")][:, 4:60]
        r = np.nanmean(z1, 1) / np.nanmean(cp, 1)
        r = r[np.isfinite(r)]
        g3 = float(r.mean()) if len(r) else None
        g2 = float(np.mean(e))
        return {"G1": g1, "G2_e": g2, "G3_E1": g3, "pass": bool(0.90 <= g1 <= 1.10 and g2 <= 0.20 and g3 is not None and g3 <= 0.80)}

    gates = {l: gate(l) for l in data}
    n_ptc = sum(gates[l]["pass"] for l in labs if l in data)
    ptc_pass = (not div) and n_ptc >= 4
    base_pass = gates[base]["pass"]
    out.update({"gate": gates, "PTC_n_pass": n_ptc, "PTC_pass": ptc_pass, "base_pass": base_pass})
    d0 = data[base]
    for m in ("band", "full"):
        for og in ("high", "low"):
            enc_o, enc_i = d0[(m, "encdec", og)][:, W], d0[(m, "encdec", "ind")][:, W]
            real_o = d0[(m, "real", og)][:, W]
            vread = float(np.nansum(enc_o) / np.nansum(real_o))
            dr = np.nanmean(enc_o, 0) - np.nanmean(enc_i, 0)
            kept = [k for k in range(10) if abs(dr[k]) >= PATCH_PX]
            rec = {"V-read": vread, "V-read_ok": vread >= 0.70, "kept_steps": [50 + k for k in kept], "n_kept": len(kept),
                   "n_episodes": {"ood": int(enc_o.shape[0]), "ind": int(enc_i.shape[0])}}

            def rbar(l, q, Wo=None, Wi=None):
                po, pi_ = data[l][(m, q, og)][:, W], data[l][(m, q, "ind")][:, W]
                if Wo is None:
                    r = (np.nanmean(po, 0) - np.nanmean(pi_, 0)) / dr
                    return float(np.mean(r[kept])) if kept else float("nan")
                mo = (Wo @ np.nan_to_num(po)) / Wo.sum(1, keepdims=True)
                mi = (Wi @ np.nan_to_num(pi_)) / Wi.sum(1, keepdims=True)
                do = (Wo @ np.nan_to_num(enc_o)) / Wo.sum(1, keepdims=True) - (Wi @ np.nan_to_num(enc_i)) / Wi.sum(1, keepdims=True)
                return np.mean(((mo - mi) / do)[:, kept], 1)

            for q, nm in (("roll", "rollout"), ("one", "one_step")):
                rp = float(np.mean([rbar(l, q) for l in labs if l in data]))
                rb = rbar(base, q)
                rng = np.random.default_rng(0)
                no, ni = enc_o.shape[0], enc_i.shape[0]
                Wo = rng.multinomial(no, np.full(no, 1 / no), size=DRAWS).astype(np.float64)
                Wi = rng.multinomial(ni, np.full(ni, 1 / ni), size=DRAWS).astype(np.float64)
                if kept:
                    bp = np.mean([rbar(l, q, Wo, Wi) for l in labs if l in data], 0)
                    lo, hi = pct(bp - rbar(base, q, Wo, Wi))
                else:
                    lo, hi = None, None
                rec[nm] = {"Rbar_PTC": rp, "Rbar_DINOWM": rb, "D": rp - rb, "lo": lo, "hi": hi}
            if not base_pass:
                mk = "읽지 않음 (기준의 gate)"
            elif not ptc_pass:
                mk = "읽지 않음 (PT-C 의 gate)"
            elif not rec["V-read_ok"]:
                mk = "읽지 않음 (V-read)"
            elif len(kept) < 4:
                mk = "읽지 않음 (실제의 차가 작음)"
            else:
                D, lo, hi = rec["rollout"]["D"], rec["rollout"]["lo"], rec["rollout"]["hi"]
                if D >= 0.10 and lo > 0:
                    mk = MORE_S
                elif abs(D) < 0.05 and lo > -0.10 and hi < 0.10:
                    mk = SAME
                elif D <= -0.10 and hi < 0:
                    mk = LESS_S
                else:
                    mk = UND
            rec["mark"] = mk
            out[f"{m} {og}" + (" (서술)" if m == "full" else "")] = rec
    mh, ml = out["band high"]["mark"], out["band low"]["mark"]
    out["mark"] = mh
    w_ = {MORE_S: "더 지킨다", SAME: "다르지 않다", LESS_S: "덜 지킨다"}.get(mh)
    out["sentence"] = f"물의 양에서도 PT-C 가 {w_} (seed 하나, 예비)" if w_ else f"물의 양: {mh} (seed 하나, 예비)"
    out["sentence"] += f". 물 적음에서는 {ml}"
    return out


def phyworld(RUNS, DRAWS, reg, pw01=None):
    sys.path.insert(0, str(ROOT / "results" / "pw_patch"))
    import pw_common as P  # noqa: E402
    import pw_report as PR  # noqa: E402
    ph = P.phy()
    MR, RL = ph["MR"], ph["RL"]
    ev, st0 = RUNS / "pw" / "eval", RUNS / "pw" / "stage0"
    dfile = st0 / "dino_step60000.npz"
    out = {"dataset": "PhyWorld", "seeds": {}}
    if not reg(dfile):
        out["sentence_rollout"] = NR
        return out
    D = MR.analyse(str(dfile))
    md = (D["rc"] == "id") & (D["vc"] == "fast")
    d_one = MR.per_video(D["vx"]["onestep"], list(range(4, 13)))[md]
    d_roll = MR.per_video(D["vx"]["rollout"], [13])[md]

    def seed_read(folder, sd):
        files = {k: folder / f"PTC_s{sd}_e{k}_dec.npz" for k in KS}
        stf = folder.parent / "stage1" / f"run_status_seed{sd}.json"
        div = False
        if stf.exists():
            reg(stf)
            div = any(str(x.get("arm", "")).replace("-", "") == "PTC" for x in json.load(open(stf)).get("diverged", []))
        if not all(f.exists() for f in files.values()) and not div:
            return {"state": NR}
        if div:
            return {"state": "학습 발산", "S_pass": False}
        js, ones, rolls = {}, [], []
        for k, f in files.items():
            reg(f)
            A = MR.analyse(str(f))
            j = PR.judge(A)
            js[k] = {"S": j["S"], "class": j["class"]}
            m = (A["rc"] == "id") & (A["vc"] == "fast")
            ones.append(MR.per_video(A["vx"]["onestep"], list(range(4, 13)))[m])
            rolls.append(MR.per_video(A["vx"]["rollout"], [13])[m])
        nS = sum(v["S"] for v in js.values())
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            vo, vr = np.nanmean(np.stack(ones), 0), np.nanmean(np.stack(rolls), 0)
        res = {"state": "읽음", "S_per_ckpt": js, "n_S": nS, "S_pass": nS >= 4}
        for nm, v, dv in (("rollout", vr, d_roll), ("one_step", vo, d_one)):
            b = RL.RR.boot(v, dv, n=DRAWS, seed=0)
            d, lo, hi = b["diff"], b["lo"], b["hi"]
            if not res["S_pass"]:
                mk = "읽지 않음 (gate S)"
            elif d >= 0.3 and lo > 0:
                mk = MORE_P
            elif abs(d) < 0.15 and lo > -0.3 and hi < 0.3:
                mk = SAME
            elif d <= -0.3 and hi < 0:
                mk = LESS_P
            else:
                mk = UND
            res[nm] = {"d": d, "lo": lo, "hi": hi, "videos": b["videos"], "mark": mk}
        return res

    out["seeds"]["2"] = seed_read(ev, 2)
    out["seeds"]["3"] = {"state": "뺌 (15, 마감)"}
    if pw01:
        out["seeds 0, 1 (서술, 0절)"] = {str(sd): seed_read(Path(pw01), sd) for sd in (0, 1)}

    def one(q):
        s2 = out["seeds"]["2"]
        if s2.get("state") == NR:
            return NR
        if not s2.get("S_pass"):
            return "읽지 않음 (gate)"
        mk = s2[q]["mark"]
        return f"{mk} (seed 하나, 예비)"

    two = one
    out["sentence_rollout"] = two("rollout")
    out["sentence_one_step"] = two("one_step")
    return out


def word(sent):
    if sent in (None, NR) or str(sent).startswith("읽지"):
        return "unread"
    if str(sent).startswith(MORE_S) or str(sent).startswith(MORE_P):
        return "더"
    if str(sent).startswith(SAME) or str(sent).startswith(LESS_S) or str(sent).startswith(LESS_P):
        return "no"
    return "und"


def paper(sand, pw):
    A, B = ("Push Sand", sand.get("sentence", NR)), ("PhyWorld", pw.get("sentence_rollout", NR))
    seedone = {"Push Sand": True, "PhyWorld": "seed 하나" in str(B[1])}
    wa, wb = word(A[1]), word(B[1])
    tag = lambda n: " (seed 하나, 예비)" if seedone[n] else ""
    if wa == "unread" and wb == "unread":
        return {"line": NR}
    if "unread" in (wa, wb):
        (rn, rs, rw), (un, us) = ((A[0], A[1], wa), (B[0], B[1])) if wb == "unread" else ((B[0], B[1], wb), (A[0], A[1]))
        base = {"더": f"이득은 {rn} 에서는 나왔다{tag(rn)}", "no": f"{rn} 에서는 이득이 나오지 않았다{tag(rn)}", "und": "가르지 못함"}[rw]
        return {"line": base, "note": f"{un} 는 {us}"}
    if wa == "더" and wb == "더":
        return {"line": "넓어진다: PT-C 의 recipe 로 학습한 model 은 다른 dataset 의 다른 범위 밖 양 (모래의 양, 공의 속도) 에서도 DINO-WM 보다 덜 범위 쪽으로 옮긴다"
                        + f" (Push Sand seed 하나, 예비; PhyWorld {'seed 하나, 예비' if seedone['PhyWorld'] else '두 seed'})"}
    if {wa, wb} == {"더", "no"}:
        yes, no_ = (A[0], B[0]) if wa == "더" else (B[0], A[0])
        return {"line": f"경계: 이득은 {yes} 에서는 나왔고 {no_} 에서는 나오지 않았다{tag(yes)}"}
    if wa == "no" and wb == "no":
        return {"line": "경계: 이득은 cloth_sim 의 크기에서만 보였다. Push Sand 의 모래 양과 PhyWorld 의 공 속도에서는 나오지 않았다"}
    other = (B[0], wb) if wa == "und" else (A[0], wa)
    und = A[0] if wa == "und" else B[0]
    if other[1] == "no":
        note = f"{other[0]} 에서는 이득이 나오지 않았다"
    elif other[1] == "더":
        note = f"{other[0]} 에서는 나왔다 ({und} 은 가르지 못함)"
    else:
        note = None
    return {"line": "가르지 못함", "note": note}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("out")
    ap.add_argument("--pw01", default=None)
    ap.add_argument("--draws", type=int, default=10000)
    ap.add_argument("--now", default=None)
    a = ap.parse_args()
    RUNS, OUT = Path(a.runs), Path(a.out)
    ins = {}

    def reg(p):
        p = Path(p)
        if p.exists():
            q = p.resolve()
            ins[str(q.relative_to(ROOT)) if str(q).startswith(str(ROOT) + "/") else str(p)] = sha(p)
            return True
        return False

    R = {"meta": {"script_sha256": sha(__file__), "design": "8afac8c5 (4.1-4.3, 12, 13); 15 11ab4ec8; Engineer record 18 (run_status_s0.json); 16-19 4e31f1d6 (Pour Water)", "version": 5, "draws": a.draws}}
    sand = acwm(RUNS, "sand", a.draws, reg)
    cm = {"dataset": "Cloth Move", "sentence": "하지 않음 (마감)", "mark": "하지 않음 (마감)"}
    pw = phyworld(RUNS, a.draws, reg, a.pw01)
    import datetime as _dt0
    now_ = _dt0.datetime.fromisoformat(a.now.replace("Z", "+00:00")) if a.now else _dt0.datetime.now(_dt0.timezone.utc)
    pour_ = pour(RUNS, a.draws, reg, now_)
    R["Push Sand"], R["Cloth Move"], R["PhyWorld"], R["Pour Water (16, 따로 적는 줄)"] = sand, cm, pw, pour_
    R["4.3"] = paper(sand, pw)
    R["4.3 Cloth Move line (같은 성질의 다른 simulator)"] = cm.get("sentence", NR)
    p = {}
    p["1"] = NR if sand.get("mark") == NR else bool(sand.get("PTC_pass"))
    p["2"] = NR if word(sand.get("sentence", NR)) == "unread" else sand.get("mark") == MORE_S
    s2, s3 = pw["seeds"].get("2", {}), pw["seeds"].get("3", {})
    p["3"] = "읽지 못함 (seed 3 을 뺌)"
    p["4"] = "읽지 못함 (seed 3 을 뺌)"
    p["5"] = NR if R["4.3"]["line"] == NR else R["4.3"]["line"].startswith("넓어진다")
    p["6"] = NR if R["4.3"]["line"] == NR else R["4.3"]["line"].startswith("경계: 이득은 cloth_sim")
    p["7"] = "읽지 못함 (마감)"
    p["10"] = (NR if pour_.get("mark") == NR else "읽지 못함 (마감 뒤, 22절)" if str(pour_.get("mark", "")).startswith("마감 뒤")
               else bool(pour_.get("PTC_pass")))
    dec = pour_.get("mark") in (MORE_S, SAME, LESS_S, UND)
    p["11"] = (pour_["mark"] == MORE_S) if dec else NR
    import datetime as _dt
    now = _dt.datetime.now(_dt.timezone.utc)
    p["12"] = f"{bool(dec)} (04:00Z 로 읽음, 22절)"
    R["meta"]["utc"] = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    R["predictions"] = p
    R["inputs_sha256"] = ins
    OUT.write_text(json.dumps(R, indent=1, ensure_ascii=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
