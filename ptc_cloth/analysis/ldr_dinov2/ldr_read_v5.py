"""VERSION 5 (= version 4 c0103179 plus design 20, d853ade9 (D2-cloth back as a verdict row); replaces version 4; before any D2-cloth value).
D2-cloth is read again with the version-3 block (4.3: mid4 6.1 gate G1-G3, V-frame by two eye counts, >= 4 of 5; u at 4.2 vs C's three seeds, marks of
mechanism 4.1; sentence of 5). The Analyst's eye file is now analysis/ptc_mechanism/eye_analyst.json (row "D2cloth", with "utc"); the Engineer's is
shared/engineer/vframe_eye2_D2cloth_s0.json ("locked_utc"). Order of the cloth states: PhyWorld D2 diverged (run_status_D2_s2.json) -> "하지 않음
(PhyWorld D2 학습 발산, 4.3)"; the D2 V-code not passed -> "읽지 못함 (check: V-code)" (same D2 dynamics, design 20; a separate cloth V-code would need
a new version); any evaluation file with mtime after 2026-12-09T04:00Z, or an eye count with a time after it, or the reading run after it with files or eye
counts missing -> "판정 없음 (마감)"; before the deadline with files missing -> "읽지 못함" (interim). Prediction 8 is computed again (as version 3) when
the cloth block ran; otherwise it carries the state ("판정 없음 (마감)", "하지 않음 (...)") or "읽지 못함". The "다르지 않다" sentence reads "D2-cloth 와 C
는 다르지 않다" (version 3's "C 보다 다르지 않다" was a wording slip; the mark is unchanged).
VERSION 4 text follows.
VERSION 4 (= version 3 49e6b8f3 plus design 18, 4a657019 (D2-cloth not done) and the V-code gate (Engineer L22, Lab 2026-12-08); replaces
version 3; before any D2, D2-TF, D1 value).
V-code (L22): <RUNS>/ldr/pw/v_code.json {"D2": {..., "passed"}, "D1": {..., "passed"}, "passed"} (Coder, the LDR integrator compared with the public
LDR.rollout). Rows D2_s2, D2TF_s2 and D2raw_s2 use the D2 integrator and are read only when v_code.json exists, its top "passed" is true and "D2"."passed"
is true; D1_s2 likewise with "D1"."passed". Otherwise the row's state is "읽지 못함 (check: V-code)" (no gate, no mark), the verdicts that need it stay
"읽지 못함" with that note, and D2-raw's block says the same. The V-code file's keys other than "passed" are copied as narrative.
Design 18: D2-cloth is not done: the cloth block is not read; its line, sentence and prediction 8 are "읽지 못함 (마감)". The LDR comparison is PhyWorld only.
Nothing else changes.
VERSION 3 text follows.
VERSION 3 (= version 2 87b71764 plus design 16, d4179117; replaces version 2): the user's decision (사용자 요청) (16): the pair caveat
when PT-C seed 2 fails gate S is "짝은 PT-C seed 0 (host4, token file 이 다름)" (no card word); the card stays in run records only. The D2-raw
"하지 않음 (card)" is written "하지 않음 (마감 안에 GPU 가 남지 않음, 15.3)" (same state, clearer words). Nothing else changes.
VERSION 2 (= version 1 124857fb plus Designer [a2ce12] 2026-12-08: D2-raw (15.3) as a narrative block, no marks or verdict sentence: label D2raw_s2
at <RUNS>/ldr/pw/eval/D2raw_s2_e<k>_dec.npz, status run_status_D2raw_s2.json; gate S count of five, per-checkpoint class and the counts, fast one-step and
rollout k = 10 means (mean over videos of the five-checkpoint video values), paired d_roll and d_one against D2 (same RR.boot); files missing -> "하지 않음 (card)").
Analyst (2026-12-08, before any new-run value): sealed reading of the LDR baseline on frozen DINOv2 (design results/lab/design/20261208_ldr_dinov2/design.md
88ce5eb2: 3.4 as changed by 13, 4.1-4.3, 5, 10; 14 and 15 do not touch the verdicts; D2-raw (15.3) is not read here).
L0 per 13.2-13.3: speeds are computed here from the positions (x_pred, x_gt_read, x_gt_sim (360, 32)): v_k = (x[3 + k] - x[2 + k]) / 0.1, k = 1..10 (k = 1 is
frame 3 -> 4, k = 10 is frame 12 -> 13); frames where x_pred == 10 (empty prediction mask, metrics.py) or x_gt_sim is NaN are dropped (their differences removed),
the empty-frame count is written; a clip is usable for the side mean and slope with >= 3 usable k, for the k = 10 value when k = 10 is usable; fewer usable clips than
half of the side -> that side's class and predictions 9, 10 are "읽지 않음 (화면 밖)". V-read-L0 adds (13.3): per side |mean(sim position speed clip value) -
mean(|init[1]|)| <= 0.05 (signed by sign(init[1])). Sides use init[1] = v_gt_x. It reads the evaluation arrays itself and applies the design's rules. File layout from Coder [e3084a] (2026-12-08T07:4xZ message).

L0 (3.4): <RUNS>/ldr/l0/l0_clips.npz: v_gt_x (360,), v_pred_x, v_gt_read_x, v_gt_sim_x (360, 10) (k = 1-10), eval_abs_pos (360,), is_id (360,); l0_meta.json.
  sides by |v_gt_x|: fast > 4, slow < 1, in range 1-4. Signed speed: v * sign(v_gt_x). Clip value = nanmean over k = 1-10; side mean = mean over clips with a value;
  side slope = OLS of the clip value on |v_gt_x| (clips with a value); k = 10 value = mean over clips of the k = 10 column.
  class (fast side): pulled = mean <= 4.33 and slope <= 0.3; follows = mean >= (fast clips' mean |v_gt_x|) - 0.55 and slope >= 0.5; else between.
  V-read-L0: per side, |mean(read clip value) - mean(sim clip value)| <= 0.05 and the OLS slope of read on sim clip values in [0.95, 1.05]; any side failing ->
  L0 "읽지 않음 (도구)". V-L0-sha (narrative): OOD mean of eval_abs_pos vs the authors' 0.040 (within 0.01) and the meta's ood_pos.
PhyWorld (4.1, 4.2): rows D2_s2, D2TF_s2, D1_s2 at <RUNS>/ldr/pw/eval/<label>_e<k>_dec.npz (k = 26..30), divergence <RUNS>/ldr/pw/run_status_<label>.json
  ("diverged" non-empty = fail); pair PT-C seed 2 at <RUNS>/ptc_other/pw/eval/PTC_s2_e<k>_dec.npz (status <RUNS>/ptc_other/pw/stage1/run_status_seed2.json); when
  PT-C seed 2 fails gate S the pair is PT-C seed 0 at <RUNS>/pw_patch/combined/eval/PTC_s0_e<k>_dec.npz with the caveat "짝은 PT-C seed 0 (host4, card 와 token
  file 이 다름)"; DINO-WM row (narrative) <RUNS>/ptc_other/pw/stage0/dino_step60000.npz. Tools unchanged from PW-patch (pw_common.phy, pw_report.judge, RR.boot):
  gate S per checkpoint, a row passes with >= 4 of 5; class per checkpoint (fast one step). Per video (fast group): one step = mean of frames 4..12, rollout k = 10 =
  frame 13; a row's video value = nanmean over its five checkpoints. d = mean over videos of (X - Y), interval RR.boot (video-paired, default_rng(0), 10,000).
  Marks (both rows must pass, else "읽지 않음 (<행> 의 gate)"): 더 따라간다 = d >= 0.3 and lo > 0; 다르지 않다 = |d| < 0.15 and -0.3 < lo, hi < 0.3;
  덜 따라간다 = d <= -0.3 and hi < 0; else 가르지 못함. Rollout is the verdict mark; one step the second (narrative).
  D1: V-kp <RUNS>/ldr/pw/D1_s2_vkp.json "passed", V-dec D1_s2_vdec.json "passed"; failing -> "읽지 않음 (state 가 공의 자리를 담지 못함)" / "읽지 않음 (decoder 가
  범위 밖 frame 을 그리지 못함)".
  H-D2: 참 = D2 passes, pair passes, D2 vs pair rollout 더 따라간다; 거짓 = D2 fails gate (read), or the mark is 다르지 않다 / 덜 따라간다; else 가르지 못함.
  H-D1: 참 = D1 passes V-kp, V-dec and gate, D2 passes, D1 vs D2 rollout 더 따라간다; 거짓 = D1 passed V-kp and V-dec but fails gate, or D1 vs D2 is 다르지 않다 /
    덜 따라간다; 가르지 못함 = V-kp or V-dec not passed, D2 fails gate (then D1 vs PT-C is narrative), or else.
  H-TF: 참 = D2TF and D2 pass and D2TF vs D2 rollout 덜 따라간다; 거짓 = 다르지 않다 / 더 따라간다; else 가르지 못함.
cloth (4.3): D2cloth at <RUNS>/ldr/cloth/eval/D2cloth_s0_e26..30.npz (mid4 PT-C keys), C (PT-C mid4 seeds 0-2) at runs/cloth_mid4/eval/PTC_s<S>_e<k>.npz;
  gate mid4 6.1 (G1-G3, nine-size in-range sets a060, a080, ind, a125, a160) with V-frame by two eye counts (mechanism design 32-33): Analyst --eye
  (analysis/ptc_mechanism/vframe_eye.json, row "D2cloth") and Engineer results/lab/shared/engineer/vframe_eye2_D2cloth_s0.json; a checkpoint passes when G1-G3
  and the agreed eye pass; >= 4 of 5; any checkpoint differing -> "읽지 못함 (두 눈 셈이 다름)". Run only when the PhyWorld D2 ended without divergence (4.3).
  u at 4.2 (pr420/a420, large side, edge a160) as mid4 (g = -ln(P / P_EncDec), d = |ln(R_s / R_edge)|, u = g / d); D = u(D2cloth) - u(C); interval per quantity a
  new default_rng(0), multinomial for the out-of-range set first, then the edge set, same weights for all checkpoints, 10,000; marks (mechanism 4.1):
  "D2-cloth 가 C 보다 덜 옮긴다" = D <= -0.10, hi < 0, u below every C seed value; "더 옮긴다" = D >= 0.10, lo > 0, above every C seed value; "다르지 않다" =
  |D| < 0.05 and inside the C seed range; else 가르지 못함. 0.10x (ln1/a010, small side, edge a060) u is narrative. Gate failure -> "LDR 의 적분은 cloth 의 범위
  안을 맞추지 못했다".
Paper sentences (5) with "(seed 하나, 예비)"; predictions 1-10 (10).
Usage: CUDA_VISIBLE_DEVICES= envs/dino_wm/bin/python -I ldr_read_v4.py RUNS_DIR OUT_JSON [--vcode F] [--draws N (tests only)] (RUNS_DIR normally runs/).
Run under the host memory cap (systemd-run --user --scope -p MemoryMax=8G -p MemorySwapMax=0).
"""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
KS = (26, 27, 28, 29, 30)
NR = "읽지 못함"
VCODE_NR = "읽지 못함 (check: V-code)"
MORE, SAME, LESS, UND = "더 따라간다", "다르지 않다", "덜 따라간다", "가르지 못함"
TRUE, FALSE = "참", "거짓"
C = slice(4, 13)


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


def ols(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3:
        return None
    x, y = x[m], y[m]
    return float(np.sum((x - x.mean()) * (y - y.mean())) / np.sum((x - x.mean()) ** 2))


def l0(RUNS, reg):
    f = RUNS / "ldr" / "l0" / "l0_clips.npz"
    if not reg(f):
        return {"class": NR}
    reg(RUNS / "ldr" / "l0" / "l0_meta.json")
    meta = json.load(open(RUNS / "ldr" / "l0" / "l0_meta.json")) if (RUNS / "ldr" / "l0" / "l0_meta.json").exists() else {}
    z = np.load(f, allow_pickle=False)
    vg = np.asarray(z["v_gt_x"], np.float64)
    sgn = np.sign(vg)
    av = np.abs(vg)
    sides = {"fast": av > 4, "slow": av < 1, "in_range": (av >= 1) & (av <= 4)}
    import warnings
    out = {"sides": {}}

    def speeds(x, drop):
        x = np.asarray(x, np.float64).copy()
        x[drop] = np.nan
        v = (x[:, 4:14] - x[:, 3:13]) / 0.1
        return v * sgn[:, None]

    xp = np.asarray(z["x_pred"], np.float64)
    xs_ = np.asarray(z["x_gt_sim"], np.float64)
    empty = xp == 10
    drop = empty | ~np.isfinite(xs_)
    out["empty_prediction_frames"] = int(empty[:, 3:14].sum())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        vp = speeds(xp, drop)
        vr = speeds(z["x_gt_read"], ~np.isfinite(xs_))
        vs = speeds(xs_, ~np.isfinite(xs_))
        nk = np.isfinite(vp).sum(1)
        cp = np.where(nk >= 3, np.nanmean(vp, 1), np.nan)
        cr, cs = np.nanmean(vr, 1), np.nanmean(vs, 1)
    vread_ok = True
    for nm, m in sides.items():
        use = m & np.isfinite(cp)
        k10 = vp[m, 9]
        rec = {"clips": int(m.sum()), "usable_clips": int(use.sum()), "dropped_clips": int(m.sum() - use.sum()),
               "mean": float(np.nanmean(cp[use])) if use.any() else None, "slope": ols(av[use], cp[use]) if use.any() else None,
               "k10": float(np.nanmean(k10)) if np.isfinite(k10).any() else None, "k10_clips": int(np.isfinite(k10).sum()),
               "gt_mean_abs": float(av[m].mean()) if m.any() else None, "enough_clips": bool(use.sum() >= 0.5 * m.sum()) if m.any() else False}
        if m.any():
            dmean = abs(float(np.nanmean(cr[m]) - np.nanmean(cs[m])))
            sl = ols(cs[m], cr[m])
            dsim = abs(float(np.nanmean(cs[m]) - np.mean(av[m])))
            ok = dmean <= 0.05 and sl is not None and 0.95 <= sl <= 1.05 and dsim <= 0.05
            rec["V-read-L0"] = {"read_vs_sim_mean_diff": dmean, "read_vs_sim_slope": sl, "sim_vs_init_mean_diff": dsim, "passed": ok}
            vread_ok = vread_ok and ok
        out["sides"][nm] = rec
    fa = out["sides"]["fast"]
    if not vread_ok:
        cl = "읽지 않음 (도구)"
    elif not fa["enough_clips"]:
        cl = "읽지 않음 (화면 밖)"
    elif fa["mean"] is not None and fa["mean"] <= 4.33 and fa["slope"] is not None and fa["slope"] <= 0.3:
        cl = "pulled"
    elif fa["mean"] is not None and fa["mean"] >= fa["gt_mean_abs"] - 0.55 and fa["slope"] is not None and fa["slope"] >= 0.5:
        cl = "follows"
    else:
        cl = "between"
    out["class"] = cl
    out["thresholds"] = {"pulled_mean": 4.33, "follows_mean": (fa["gt_mean_abs"] - 0.55) if fa["gt_mean_abs"] is not None else None}
    isid = np.asarray(z["is_id"]).astype(bool)
    pos = np.asarray(z["eval_abs_pos"], np.float64)
    out["V-L0-sha (서술)"] = {"ood_abs_pos_mean": float(np.nanmean(pos[~isid])), "id_abs_pos_mean": float(np.nanmean(pos[isid])), "authors_ood": 0.040,
                             "within_0.01": bool(abs(float(np.nanmean(pos[~isid])) - 0.040) <= 0.01), "meta_eval": {k: meta.get(k) for k in ("id_pos", "ood_pos")},
                             "kappa": meta.get("kappa")}
    return out


def phyworld(RUNS, DRAWS, reg, vc_ok=None):
    sys.path.insert(0, str(ROOT / "results" / "pw_patch"))
    import pw_common as P  # noqa: E402
    import pw_report as PR  # noqa: E402
    ph = P.phy()
    MR, RL = ph["MR"], ph["RL"]

    def read_row(files, status_file, status_key=None):
        div = False
        if status_file is not None and Path(status_file).exists():
            reg(status_file)
            j = json.load(open(status_file))
            dl = j.get("diverged", [])
            div = any(str(x.get("arm", "")).replace("-", "") == "PTC" for x in dl if isinstance(x, dict)) if status_key == "PTC" else bool(dl)
        if div:
            return {"state": "학습 발산", "pass": False}
        if not all(Path(f).exists() for f in files):
            return {"state": NR}
        js, ones, rolls = [], [], []
        for f in files:
            reg(f)
            A = MR.analyse(str(f))
            j = PR.judge(A)
            js.append({"S": j["S"], "class": j["class"]})
            m = (A["rc"] == "id") & (A["vc"] == "fast")
            ones.append(MR.per_video(A["vx"]["onestep"], list(range(4, 13)))[m])
            rolls.append(MR.per_video(A["vx"]["rollout"], [13])[m])
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            vo, vr = np.nanmean(np.stack(ones), 0), np.nanmean(np.stack(rolls), 0)
        nS = sum(x["S"] for x in js)
        return {"state": "읽음", "per_ckpt": js, "n_S": nS, "pass": nS >= 4, "n_follows": sum(x["class"] == "follows" for x in js), "one": vo, "roll": vr}

    ev = RUNS / "ldr" / "pw" / "eval"
    rows = {}
    for lab in ("D2_s2", "D2TF_s2", "D1_s2", "D2raw_s2"):
        fam = "D1" if lab == "D1_s2" else "D2"
        if vc_ok is not None and not vc_ok.get(fam):
            rows[lab] = {"state": VCODE_NR}
            continue
        rows[lab] = read_row([ev / f"{lab}_e{k}_dec.npz" for k in KS], RUNS / "ldr" / "pw" / f"run_status_{lab}.json")
    pc2 = read_row([RUNS / "ptc_other" / "pw" / "eval" / f"PTC_s2_e{k}_dec.npz" for k in KS], RUNS / "ptc_other" / "pw" / "stage1" / "run_status_seed2.json", "PTC")
    pair, pair_note = pc2, None
    if pc2.get("state") == "읽음" and not pc2["pass"] or pc2.get("state") == "학습 발산":
        pc0 = read_row([RUNS / "pw_patch" / "combined" / "eval" / f"PTC_s0_e{k}_dec.npz" for k in KS], None)
        pair, pair_note = pc0, "짝은 PT-C seed 0 (host4, token file 이 다름)"
    dfile = RUNS / "ptc_other" / "pw" / "stage0" / "dino_step60000.npz"
    dino = None
    if reg(dfile):
        D = MR.analyse(str(dfile))
        md = (D["rc"] == "id") & (D["vc"] == "fast")
        dino = {"one": MR.per_video(D["vx"]["onestep"], list(range(4, 13)))[md], "roll": MR.per_video(D["vx"]["rollout"], [13])[md], "pass": True, "state": "읽음"}

    def compare(x, y, nx, ny):
        out = {}
        for q in ("roll", "one"):
            if x.get("state") != "읽음" or y.get("state") != "읽음":
                out[q] = {"mark": NR}
                continue
            b = RL.RR.boot(x[q], y[q], n=DRAWS, seed=0)
            d, lo, hi = b["diff"], b["lo"], b["hi"]
            if not x["pass"]:
                mk = f"읽지 않음 ({nx} 의 gate)"
            elif not y["pass"]:
                mk = f"읽지 않음 ({ny} 의 gate)"
            elif d >= 0.3 and lo > 0:
                mk = MORE
            elif abs(d) < 0.15 and lo > -0.3 and hi < 0.3:
                mk = SAME
            elif d <= -0.3 and hi < 0:
                mk = LESS
            else:
                mk = UND
            out[q] = {"d": d, "lo": lo, "hi": hi, "videos": b["videos"], "mark": mk}
        return out

    D2, D2TF, D1 = rows["D2_s2"], rows["D2TF_s2"], rows["D1_s2"]
    c_d2 = compare(D2, pair, "D2", "PT-C")
    c_tf = compare(D2TF, D2, "D2-TF", "D2")
    c_d1 = compare(D1, D2, "D1", "D2")
    c_d1pc = compare(D1, pair, "D1", "PT-C")
    vk, vd = RUNS / "ldr" / "pw" / "D1_s2_vkp.json", RUNS / "ldr" / "pw" / "D1_s2_vdec.json"
    vkp = json.load(open(vk)).get("passed") if reg(vk) else None
    vdec = json.load(open(vd)).get("passed") if reg(vd) else None
    narr = {}
    if dino:
        narr["vs DINO-WM (서술)"] = {n: compare(r, dino, n, "DINO-WM") for n, r in (("D2", D2), ("D1", D1), ("D2-TF", D2TF))}
    # verdicts
    m = c_d2["roll"]["mark"]
    if D2.get("state") == "읽음" and not D2["pass"] or D2.get("state") == "학습 발산":
        hd2 = FALSE
    elif m == MORE:
        hd2 = TRUE
    elif m in (SAME, LESS):
        hd2 = FALSE
    elif D2.get("state") != "읽음" or pair.get("state") != "읽음":
        hd2 = NR
    else:
        hd2 = UND
    if vkp is None or vdec is None or D1.get("state") not in ("읽음", "학습 발산"):
        hd1 = NR if (vkp is None or vdec is None) else NR
        d1note = None
    elif not vkp:
        hd1, d1note = UND, "읽지 않음 (state 가 공의 자리를 담지 못함)"
    elif not vdec:
        hd1, d1note = UND, "읽지 않음 (decoder 가 범위 밖 frame 을 그리지 못함)"
    elif not D1.get("pass"):
        hd1, d1note = FALSE, "D1 이 gate S 를 넘지 못함"
    elif not D2.get("pass"):
        hd1, d1note = UND, "D2 가 gate 를 넘지 못함 (D1 대 PT-C 는 서술)"
    else:
        mk = c_d1["roll"]["mark"]
        hd1 = TRUE if mk == MORE else (FALSE if mk in (SAME, LESS) else UND)
        d1note = None
    mtf = c_tf["roll"]["mark"]
    htf = TRUE if mtf == LESS else (FALSE if mtf in (SAME, MORE) else (NR if mtf == NR else UND))
    raw = rows["D2raw_s2"]
    if raw.get("state") == VCODE_NR:
        raw_block = VCODE_NR
    elif raw.get("state") == NR:
        raw_block = "하지 않음 (마감 안에 GPU 가 남지 않음, 15.3)"
    elif raw.get("state") == "학습 발산":
        raw_block = {"state": "학습 발산"}
    else:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            raw_block = {"n_S": raw["n_S"], "classes": [x["class"] for x in raw["per_ckpt"]],
                         "class_counts": {c: sum(x["class"] == c for x in raw["per_ckpt"]) for c in ("follows", "between", "pulled")},
                         "fast_one_step_mean": float(np.nanmean(raw["one"])), "fast_rollout_k10_mean": float(np.nanmean(raw["roll"]))}
        if D2.get("state") == "읽음":
            for q, nm in (("roll", "d_roll vs D2"), ("one", "d_one vs D2")):
                b = RL.RR.boot(raw[q], D2[q], n=DRAWS, seed=0)
                raw_block[nm] = {"d": b["diff"], "lo": b["lo"], "hi": b["hi"], "videos": b["videos"]}
    return {"D2-raw (15.3, 서술)": raw_block,
            "rows": {k: {kk: v for kk, v in r.items() if kk not in ("one", "roll")} for k, r in rows.items()},
            "pair": {kk: v for kk, v in pair.items() if kk not in ("one", "roll")}, "pair_note": pair_note,
            "PT-C seed 2": {kk: v for kk, v in pc2.items() if kk not in ("one", "roll")},
            "D2 vs PT-C": c_d2, "D2-TF vs D2": c_tf, "D1 vs D2": c_d1, "D1 vs PT-C (서술 when D2 fails)": c_d1pc,
            "D1 V-kp": vkp, "D1 V-dec": vdec, "narrative": narr,
            "verdicts": {"H-D2": hd2, "H-D1": hd1, "H-TF": htf}, "H-D1 note": d1note}


def cloth(RUNS, DRAWS, reg, eye_path, eye2_dir, pw_d2_ok):
    sys.path.insert(0, str(ROOT / "results" / "lc6_patch"))
    import lc6p_common as P  # noqa: E402
    ev = RUNS / "ldr" / "cloth" / "eval"
    labs = [f"D2cloth_s0_e{k}" for k in KS]
    files = {l: ev / f"{l}.npz" for l in labs}
    if not all(f.exists() for f in files.values()):
        return {"mark": NR, "run_condition (4.3)": pw_d2_ok}
    IN = ["nine/a060", "nine/a080", "nine/ind", "nine/a125", "nine/a160"]
    G2T = {"nine/a060": 0.20, "nine/a080": 0.10, "nine/ind": 0.10, "nine/a125": 0.10, "nine/a160": 0.20}
    OOR = {"pr420/a420": ("large", "nine/a160"), "ln1/a010": ("small", "nine/a060")}
    sets = IN + list(OOR)
    cfiles = {f"C_s{s}_e{k}": ROOT / "runs" / "cloth_mid4" / "eval" / f"PTC_s{s}_e{k}.npz" for s in (0, 1, 2) for k in KS}
    data = {}
    for l, f in list(files.items()) + list(cfiles.items()):
        reg(f)
        z = np.load(f, allow_pickle=False)
        data[l] = {s: {"roll": np.asarray(z[f"px/roll/{s}"], np.float64), "z1": z[f"z1/{s}"], "cp": z[f"z1/copy/{s}"]} for s in sets}
    counts = dict(np.load(P.COUNTS, allow_pickle=False))
    vread = dict(np.load(P.RUNS / "stage0" / "vread.npz", allow_pickle=False))
    reg(P.COUNTS)
    reg(P.RUNS / "stage0" / "vread.npz")
    n = {s: len(data["C_s0_e26"][s]["roll"]) for s in sets}
    rs = lambda a, s: np.nansum(np.asarray(a, np.float64)[: n[s], C], 1)
    rr = {s: rs(counts[f"px/{s}"], s) for s in sets}
    rp = {s: rs(vread[f"px_pair/{s}"], s) for s in sets}
    pe = {s: float(rp[s].sum() / rr[s].sum()) for s in sets}

    def e1(z1, cp):
        z1, cp = np.asarray(z1, np.float64)[:, C], np.asarray(cp, np.float64)[:, C]
        r = np.nanmean(z1, 1) / np.nanmean(cp, 1)
        r = r[np.isfinite(r)]
        return float(r.mean()) if len(r) else None

    gate = {}
    for l in labs:
        g1 = all(0.90 <= pe[s] <= 1.10 for s in IN)
        g2 = all(abs(math.log(rs(data[l][s]["roll"], s).sum() / rr[s].sum() / pe[s])) <= G2T[s] for s in IN)
        g3 = all((e1(data[l][s]["z1"], data[l][s]["cp"]) or 9) <= 0.80 for s in IN)
        gate[l] = bool(g1 and g2 and g3)
    eye1 = json.load(open(eye_path)).get("D2cloth", {}).get("checkpoints", {}) if eye_path and reg(eye_path) else {}
    f2 = Path(eye2_dir) / "vframe_eye2_D2cloth_s0.json"
    eye2 = json.load(open(f2)).get("checkpoints", {}) if reg(f2) else {}
    p1 = {l: eye1.get(l, {}).get("pass") for l in labs}
    p2 = {l: eye2.get(l, {}).get("pass") for l in labs}
    out = {"gate_G1_G3": gate, "eye": {"analyst": p1, "engineer": p2}}
    if any(v is None for v in list(p1.values()) + list(p2.values())):
        out["mark"] = "읽지 못함 (눈 확인 없음)"
        out["sentence"] = out["mark"]
        return out
    if any(bool(p1[l]) != bool(p2[l]) for l in labs):
        out["mark"] = "읽지 못함 (두 눈 셈이 다름)"
        out["sentence"] = out["mark"]
        return out
    k = sum(bool(gate[l] and p1[l]) for l in labs)
    out["n_pass"] = k
    passed = k >= 4

    def u(l, s, Wo=None, We=None):
        side, ed = OOR[s]
        so = rs(data[l][s]["roll"], s)
        if Wo is None:
            Ps, Qs, Rs, Re = so.sum() / rr[s].sum(), pe[s], rr[s].mean(), rr[ed].mean()
        else:
            Ps, Qs = (Wo @ so) / (Wo @ rr[s]), (Wo @ rp[s]) / (Wo @ rr[s])
            Rs, Re = (Wo @ rr[s]) / len(so), (We @ rr[ed]) / len(rr[ed])
        sg = 1.0 if side == "small" else -1.0
        return sg * np.log(Ps / Qs) / np.abs(np.log(Rs / Re))

    for s in OOR:
        cseed = {sd: float(np.mean([u(f"C_s{sd}_e{k_}", s) for k_ in KS])) for sd in (0, 1, 2)}
        ux = float(np.mean([u(l, s) for l in labs]))
        uc = float(np.mean(list(cseed.values())))
        rng = np.random.default_rng(0)
        no, ne = n[s], len(rr[OOR[s][1]])
        Wo = rng.multinomial(no, np.full(no, 1 / no), size=DRAWS).astype(np.float64)
        We = rng.multinomial(ne, np.full(ne, 1 / ne), size=DRAWS).astype(np.float64)
        bx = np.mean([u(l, s, Wo, We) for l in labs], 0)
        bc = np.mean([np.mean([u(f"C_s{sd}_e{k_}", s, Wo, We) for k_ in KS], 0) for sd in (0, 1, 2)], 0)
        D = ux - uc
        lo, hi = pct(bx - bc)
        out[s] = {"u_D2cloth": ux, "u_C": uc, "C_seed_values": cseed, "D": D, "lo": lo, "hi": hi}
    r = out["pr420/a420"]
    sv = list(r["C_seed_values"].values())
    if not passed:
        mk = "gate 를 넘지 못함"
        sent = "LDR 의 적분은 cloth 의 범위 안을 맞추지 못했다 (seed 하나, 예비)"
    else:
        D, lo, hi, ux = r["D"], r["lo"], r["hi"], r["u_D2cloth"]
        if D <= -0.10 and hi < 0 and all(ux < v for v in sv):
            mk = "덜 옮긴다"
        elif D >= 0.10 and lo > 0 and all(ux > v for v in sv):
            mk = "더 옮긴다"
        elif abs(D) < 0.05 and min(sv) <= ux <= max(sv):
            mk = SAME
        else:
            mk = UND
        sent = ("D2-cloth 와 C 는 다르지 않다 (4.2 배, seed 하나, 예비)" if mk == SAME else
                (f"D2-cloth 가 C 보다 {mk} (4.2 배, seed 하나, 예비)" if mk != UND else "D2-cloth 대 C 는 가르지 못함 (4.2 배, seed 하나, 예비)"))
    out["mark"], out["sentence"], out["passed"] = mk, sent, passed
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("out")
    ap.add_argument("--eye", default=str(ROOT / "results" / "lab" / "analysis" / "ptc_mechanism" / "eye_analyst.json"))
    ap.add_argument("--eye2-dir", default=str(ROOT / "results" / "lab" / "shared" / "engineer"))
    ap.add_argument("--draws", type=int, default=10000)
    ap.add_argument("--vcode", default=None)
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

    R = {"meta": {"script_sha256": sha(__file__), "design": "88ce5eb2 (3.4 + 13, 4.1-4.3, 5, 10); 16 d4179117; 18 4a657019; V-code L22; 20 d853ade9", "version": 5, "draws": a.draws}}
    R["L0"] = l0(RUNS, reg)
    vf = Path(a.vcode) if a.vcode else RUNS / "ldr" / "pw" / "v_code.json"
    vc = json.load(open(vf)) if reg(vf) else None
    top = bool(vc and vc.get("passed") is True)
    vc_ok = {"D2": top and (vc.get("D2") or {}).get("passed") is True, "D1": top and (vc.get("D1") or {}).get("passed") is True}
    R["V-code (L22)"] = {"file": str(vf), "present": vc is not None, "top passed": top, "D2 passed": vc_ok["D2"], "D1 passed": vc_ok["D1"],
                         "copied (서술)": {k: v for k, v in (vc or {}).items() if k not in ("D1", "D2")}}
    R["PhyWorld"] = pw = phyworld(RUNS, a.draws, reg, vc_ok)
    notes = {}
    if not vc_ok["D2"]:
        notes.update({"H-D2": VCODE_NR, "H-TF": VCODE_NR, "H-D1": VCODE_NR})
    if not vc_ok["D1"]:
        notes["H-D1"] = VCODE_NR
    pw["verdict notes (V-code)"] = notes
    # design 20: D2-cloth back as a verdict row; deadline 2026-12-09T04:00Z for training, evaluation and both eye counts
    import datetime as _dt
    DL = _dt.datetime(2026, 12, 9, 4, 0, 0, tzinfo=_dt.timezone.utc)
    now = _dt.datetime.now(_dt.timezone.utc)

    def _t(x):
        try:
            return _dt.datetime.strptime(str(x).replace("+00:00", "Z"), "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=_dt.timezone.utc)
        except Exception:
            return None
    cfs = [RUNS / "ldr" / "cloth" / "eval" / f"D2cloth_s0_e{k}.npz" for k in KS]
    have = [f for f in cfs if f.exists()]
    late = [f.name for f in have if _dt.datetime.fromtimestamp(f.stat().st_mtime, _dt.timezone.utc) > DL]
    e1f = Path(a.eye) if a.eye else None
    e1t = _t((json.load(open(e1f)).get("D2cloth") or {}).get("utc")) if e1f and e1f.exists() else None
    e2f = Path(a.eye2_dir) / "vframe_eye2_D2cloth_s0.json"
    e2t = _t(json.load(open(e2f)).get("locked_utc")) if e2f.exists() else None
    dstat = (RUNS / "ldr" / "pw" / "run_status_D2_s2.json")
    d2_div = bool(dstat.exists() and json.load(open(dstat)).get("diverged"))
    cinfo = {"files present": len(have), "late files": late, "analyst eye utc": str(e1t) if e1t else None, "engineer eye locked": str(e2t) if e2t else None,
             "deadline": "2026-12-09T04:00:00Z", "read at": now.strftime("%Y-%m-%dT%H:%M:%SZ")}
    if d2_div:
        cl = {"mark": "하지 않음 (PhyWorld D2 학습 발산, 4.3)", "sentence": "D2-cloth 는 하지 않음 (PhyWorld 의 D2 가 학습 발산, 4.3)"}
    elif not vc_ok["D2"]:
        cl = {"mark": VCODE_NR, "sentence": "D2-cloth " + VCODE_NR}
    elif late or (e1t and e1t > DL) or (e2t and e2t > DL) or (now > DL and (len(have) < 5 or e1t is None or e2t is None)):
        cl = {"mark": "판정 없음 (마감)", "sentence": "D2-cloth 는 판정 없음 (마감: 학습, 평가, 두 눈 셈이 04:00Z 안에 끝나지 않음)"}
    elif len(have) < 5:
        cl = {"mark": NR, "sentence": "D2-cloth 는 아직 평가 file 이 없음"}
    else:
        cl = cloth(RUNS, a.draws, reg, a.eye, a.eye2_dir, not d2_div)
    cl["deadline check (20)"] = cinfo
    R["cloth"] = cl
    v = pw["verdicts"]
    tag = " (seed 하나, 예비)"
    S = []
    if v["H-D2"] == TRUE:
        S.append("같은 DINOv2 token 위에서, 학습하지 않는 적분에 작은 잔차 가속만 학습하는 LDR 의 dynamics 가 PT-C 보다 빠른 공의 속도를 더 따라간다" + tag)
    elif v["H-D2"] == FALSE:
        m = pw["D2 vs PT-C"]["roll"]["mark"]
        if m == LESS:
            S.append("LDR 의 적분을 DINOv2 token 에 쓰면 PT-C 보다 덜 따라간다. 저자의 밀집 latent 판과 같은 쪽이다" + tag)
        elif m == SAME:
            S.append("PT-C 가 배운 걸음과 고정 적분이 빠른 공에서 같은 자리에 있다" + tag)
        else:
            S.append("D2 (LDR 의 dynamics) 는 gate S 를 넘지 못했다" + tag)
    if v["H-D1"] == TRUE:
        S.append("LDR 의 이득은 구조화된 latent 와 적분이 함께일 때 나온다 (고정 DINOv2 위에서도)" + tag)
    if v["H-TF"] in (TRUE, FALSE):
        S.append(f"H-TF {v['H-TF']}: D2-TF 대 D2 의 rollout 은 {pw['D2-TF vs D2']['roll']['mark']}. recipe split 의 cloth 결과 (rollout loss 가 더 옮김) 와 나란히 적는다" + tag)
    if R["L0"].get("class") in ("follows", "between", "pulled"):
        S.append(f"원래의 LDR 은 그들의 빠른 공을 {R['L0']['class']} 로 낸다 (공개 checkpoint, 부호 있는 속도)")
    if pw.get("pair_note"):
        S.append(pw["pair_note"])
    R["5 sentences"] = S
    R["cloth sentence (4.3)"] = cl.get("sentence", NR)
    p = {}
    D2 = pw["rows"]["D2_s2"]
    p["1"] = NR if D2.get("state") not in ("읽음", "학습 발산") else bool(D2.get("pass"))
    p["2"] = NR if v["H-D2"] == NR else v["H-D2"] == TRUE
    p["3"] = NR if D2.get("state") != "읽음" else D2.get("n_follows", 0) >= 4
    p["4"] = NR if pw["D1 V-kp"] is None or pw["D1 V-dec"] is None else bool(pw["D1 V-kp"] and pw["D1 V-dec"])
    D1 = pw["rows"]["D1_s2"]
    p["5"] = NR if (p["4"] is not True or D1.get("state") not in ("읽음", "학습 발산")) else bool(D1.get("pass"))
    p["6"] = NR if v["H-D1"] == NR else v["H-D1"] == TRUE
    p["7"] = NR if v["H-TF"] == NR else v["H-TF"] == TRUE
    p["8"] = bool(cl["passed"]) if "passed" in cl else (cl.get("mark") if str(cl.get("mark", "")).startswith(("판정 없음", "하지 않음")) else NR)
    p["9"] = NR if R["L0"].get("class") in (NR, "읽지 않음 (도구)", "읽지 않음 (화면 밖)") else R["L0"]["class"] == "follows"
    k10 = R["L0"].get("sides", {}).get("fast", {}).get("k10")
    p["10"] = NR if (k10 is None or R["L0"].get("class") in (NR, "읽지 않음 (도구)", "읽지 않음 (화면 밖)")) else k10 > 4
    R["predictions"] = p
    R["inputs_sha256"] = ins
    OUT.write_text(json.dumps(R, indent=1, ensure_ascii=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
