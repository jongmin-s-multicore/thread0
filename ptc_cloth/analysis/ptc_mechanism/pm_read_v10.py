"""Analyst (2026-12-08, before any new-run value), VERSION 10 (= version 9 13525d04 plus design 35, bb6d5d05; replaces version 9): H-LG cells
not in the 34.3 table: LG passes and F2 not read -> 남는다 with "F2 와의 견줌은 F2 를 읽은 뒤"; LG fails and F2 not read -> 가르지 못함 (F2 를 아직 읽지 못함);
LG and F2 fail and T1 not read -> 가르지 못함 (T1 을 아직 읽지 못함); T1 skipped by the 16.3 rule -> 거짓 (1 step 의 KDK 안에서) with the 16.2b caveat;
LG skipped by the 34.4 rule -> "판정 없음 (LG 를 하지 않음)" (not counted as undecided). F2 read = F2a and F2b both known, or one passed.
VERSION 9 (= version 8 d9abead1 plus design 34, 852c5338; replaces version 8): row LG
(RUNS/eval/LG_s0_e26..30.npz, RUNS/lg_s0 for status / host record, r.json {"r", "skipped"}); gate G1-G3 with V-frame (two eye counts); 4.1 mark vs C;
paired mark vs the F2 row (F2b if it passes, else F2a); in-range similarity |mean over the five in-range sizes of ln(E1_LG / E1_F2)| <= 0.10 (E1 of a row = mean over
its five checkpoints); H-LG by the 34.3 table; when H-LG remains, the F sentence gets "질량의 기하로도 같은 몫을 낸다"; predictions 34-36.
VERSION 8 (= version 7 6a80d4f6 plus design 30-33; replaces version 7):
V-frame is eye only (32) with two independent counts (33): Analyst --eye JSON and Engineer results/lab/shared/engineer/vframe_eye2_<ROW>_s0.json (--eye2-dir to
override), both {"checkpoints": {"<ROW>_s0_eNN": {"pass": bool, "frames": {...}}}}; a checkpoint passes when G1-G3 pass and the (agreed) eye pass is true; the row
passes with >= 4 of 5; any checkpoint whose two "pass" differ -> "읽지 못함 (두 눈 셈이 다름)" (unread, not failed); a missing record -> "읽지 못함 (눈 확인 없음)";
frame-mark agreement is narrative; the automatic components count is no longer read. Host accidents (30, 31): RUNS/<row lower>_s0/host_restart.json (absent = none);
host_none true -> the row is "없음 (host)"; count >= 1 with restarted_from_step null -> "host 의 사고로 한 번 처음부터 다시 학습함 (멈춘 step: <row> <steps>)"
is added to the sentences of the candidates that use that row (L, V, R, F, T as listed in the code); a step -> "host 의 사고로 step <n> 에서 다시 시작".
VERSION 7 (= version 6 30a322ce plus design 27, 93670f55; replaces version 6):
rows R1, R1b (RUNS/eval/R1_s0_e26..30.npz, R1b_s0_e26..30.npz, divergence RUNS/r1_s0, RUNS/r1b_s0; gate with V-frame and eye check like F2/T1);
marks (27.2): R1 vs C and R1 vs B with the 4.1 rule; R1b vs R1 and R1b vs E3 with the paired rule (더 옮긴다 = D >= 0.10 and lo > 0; 다르지 않다 = |D| < 0.05
and -0.10 < lo, hi < 0.10; 덜 옮긴다 = D <= -0.10 and hi < 0; else 가르지 못함; same draws as 4.1); a row failing its gate or V-frame:
"읽지 않음 (<행> 의 gate 또는 V-frame)" (values still written). Predictions (27.3): V and F: R1b vs R1 "더 옮긴다"; R: R1 vs C "X 가 더 옮긴다" and
R1b vs E3 "더 옮긴다"; opposite -> 거짓; key rows unchanged. Narrative: Paper's R1 < C, the 2 x 2 u table with G (alternative S). Predictions 24-27 (28 is
read by the recipe split script). VERSION 6 (= version 5 2eb2198b plus design 24, bcb767f3; replaces version 5): when the V-frame
tool check fails for every closing size, the automatic part is dropped and V-frame is the eye check alone (24). The script reads this from
RUNS/vframe/components.json key "auto_used" (false -> eye only; the components counts are then not read even if present). Absent key or true -> as version 5.
VERSION 5 (= version 4 e3c8320f plus design 21, 319a4884; replaces version 4): when E4 is
"X 가 덜 옮긴다" at 4.2, the L sentence gets "국소성, 자리를 옮겨도 같은 계산, 좁은 통로가 함께 바뀌었다"; when E4 fails its gate, the L sentence gets
"(E4 는 parameter 가 B 의 0.55 배인 행)"; E1 narrative LS of E4 from e1.npz ls/E4/s0/<set> when present (mean over episodes and tokens, beside C and B).
VERSION 4 (= version 3 6c522cbd plus Designer [a2ce12] 2026-12-08: when the E5 and E5alt
4.2 marks differ, "(다른 card 판은 <mark>)" is also added to the 5.3 V narrative; replaces version 3).
VERSION 3 (= version 2 93d0d039 plus design 20, 827daea4; replaces version 2):
E5 is dino_pm.npz E5_s0_e14/e15 (the version chosen by the Engineer under 20.5); E5alt_s0_e14/e15, when present, is read the same way and marked vs B as
narrative ("같은 recipe 의 다른 card 판"); RUNS/eval/e5_choice.json (chosen, chosen_card, chosen_torch, alt, alt_card, alt_torch) is copied; when the
chosen E5 was trained outside, the sentence "E5 는 <card> 에서 학습했다 (torch <판>). 평가는 RTX 3090 Ti" is added; when the two versions' 4.2 marks differ,
"다른 card 판은 <mark>" is added to the L and R sentences (the candidates with an E5 prediction). Version 2 text follows.
VERSION 2: sealed reading of the PT-C mechanism test (design results/lab/design/20261208_ptc_mechanism/
design.md e9d4740e, sections 4, 5, 12-17; version 1 pm_read.py 582d7bbf followed 9e5a33c5 and is replaced by this file).
Version 2 adds (Designer [a2ce12] answers 2026-12-08, Coder [e3084a] layout): rows T1q1, T1q8, T1p8 (RUNS/eval/<ROW>_s0_e26..30.npz, divergence
RUNS/<row lower>_s0/status.json or T1_DIVERGED); V-frame for F2a, F2b, T1q1, T1q8, T1p8 (16.1): a run-checkpoint passes when G1-G3 pass and the automatic
V-frame passes (RUNS/vframe/components.npz n/<label>/<size> (10, 3) vs n_real/<size> (10, 3), sizes ind, a060, a160: the share of the 90 frames where the model
count exceeds the Enc-Dec count is <= 0.30); the row passes with >= 4 of 5 such checkpoints AND the eye check (--eye JSON written by the Analyst before the
indicators are opened: {"<ROW>": {"pass": true/false}}); eye missing -> the row is "읽지 못함 (눈 확인 없음)"; eye fail with the count passed ->
"gate 의 수는 넘었으나 V-frame 에서 실패". T1 table (16.2), KDK table replacing the F line "F2a and F2b both fail" (16.2b; T1p8 "하지 않음" when
RUNS/t1q8_s0/m.json has "m" null or "skipped" true), T2 (16.4: rho per seed = mean e2 / mean e1 over episodes and t; marks C vs M, M vs B at a420; one
default_rng(0) per set and comparison, the same episode weights for all models, 10,000 draws), T verdict (16.5), E7 cos cell against the real-trajectory row R
(17.2: C >= 0.8 R and (C drop) - (R drop) <= 0.2 -> predicted; C < 0.5 R -> opposite; R < 0.1 -> "읽지 않음 (실제 궤적의 정렬이 낮음)"), F1 marks only when
R2(b) >= 0.10 and the PCA share of qddot >= 0.50 (17.3, f1.json pca_explained/<data>), F1 mid4 unread -> F undecided unless an opposite, the V sentence of
17.1, predictions 18-23. Text below the next line is version 1's description and still holds where not replaced.
sections 4, 5, 12, 13, 14). It reads the stored arrays itself and applies the design's rules; the producer's report is compared afterwards.

Inputs (file layout from Coder [e3084a], 2026-12-08T03:17Z message; RUNS = runs/ptc_mech)
  stored rows   B: runs/cloth_mid4/eval/dino_mid4.npz labels mid4_s1_e15, mid4_s2_e14/e15, mid4_s3_e14/e15 (13.4: seed values; s1 one checkpoint)
                C: runs/cloth_mid4/eval/PTC_s{0,1,2}_e26..30.npz; M: runs/cloth_mid4/eval/M_s{0,1,2}_e26..30.npz (px/roll/<set>, px/one/<set>, z1, z1/copy)
  new rows      E3, E6, F2a, F2b: RUNS/eval/<ROW>_s0_e26..30.npz (C-like keys); E5, E4: RUNS/eval/dino_pm.npz labels <ROW>_s0_e14, <ROW>_s0_e15 (dino-like keys,
                E1-err from z1_std/<lab>/<set> and z1_std/copy/<set>)
  divergence    RUNS/<row lower>_s0/status.json ("diverged" holds "<ROW>_s0") or RUNS/<row lower>_s0/<ROW>_DIVERGED; E5, E4 under RUNS/e5_train, RUNS/e4_train
  copy          RUNS/eval/copy.npz px/roll/<set> (narrative u)
  E1            RUNS/e1/e1.npz ls/<row>/s<k>/<set> (8, 49); P/C/s<k>/<set>, P_own/C/s<k>/<set>, Q_own/C/s<k>/<set> (8, 49); rows C s0-2, B s1-3, M s0-2;
                sets ind, a248, a420 (key suffix as given; the set key is matched by its last path part)
  E2            RUNS/e2/C_s<k>_<swap|shuffle>.npz px/roll/<set> (n, 13) for the 4.2, 2.48, 2.00 sets
  E7            RUNS/e7/e7.npz cos_dq_p/C/s<k>/<set>, ratio/C/s<k>/<set> (20, 9, 196); cont/<row>/s<k>/<set> (20, 8, 196); RUNS/e7/g.json (narrative)
  F1            RUNS/f1/f1.npz sse/<data>/<form>/<split>, sst/<data>/<form>/<split> (n_eps, 16); data mid4, nine, parabola; form a, a1, b; split test (mid4 also a420)
  shared        lc6p_common.COUNTS (px/<set> Real), lc6p_common.RUNS/stage0/vread.npz (px_pair/<set>)
Missing new-run inputs make the parts that need them "읽지 못함"; nothing is guessed.

Rows (4.1, 13.4). Steps 4..12. P = S(drawn)/S(real); P_EncDec = S(px_pair)/S(real); e = |ln(P_roll/P_EncDec)|; E1-err = mean over episodes of nanmean(z1)/nanmean(copy)
  g = ln(P/P_EncDec) small side, -ln(...) large side; d = |ln(R_s/R_edge)|, edges nine/a060 (small), nine/a160 (large); u = g/d.
  Gate (mid4 6.1) per run-checkpoint on a060, a080, ind, a125, a160: G1 P_EncDec in [0.90, 1.10]; G2 e <= 0.10 (a080, ind, a125), <= 0.20 (a060, a160); G3 E1-err <= 0.80.
  Self-fed new rows pass with >= 4 of 5, teacher-forcing new rows with 2 of 2; divergence = not passed. Stored rows: the reference values of 13.4 (B seeds 1-3).
  Seed value: mean over the seed's checkpoints; ref value: mean of its three seed values. D_X = u(X) - u(ref).
  Interval: per size and quantity (rollout, one step) one default_rng(0): multinomial weights for the out-of-range set first, then its edge set (13.4); the same
  weights for every run-checkpoint of every row; d recomputed per draw; 10,000 draws; 95 % percentiles.
  Marks (4.1, rollout for the verdicts; one step narrative): X 가 덜 옮긴다 = D <= -0.10, hi < 0, u(X) < every ref seed value; X 가 더 옮긴다 = D >= 0.10, lo > 0,
  u(X) > every ref seed value; 다르지 않다 = |D| < 0.05 and min(ref seeds) <= u(X) <= max(ref seeds); else 가르지 못함. A new row that fails its gate:
  "읽지 않음 (<행> 의 gate)". A set with P_EncDec outside [0.90, 1.10]: "읽지 않음 (V-read-D)".
  Pairs: E3-C, E6-M, E4-B, E5-B, F2a-C, F2b-C (14.3); narrative u(E3)-u(C), u(E6)-u(C); sizes 4.2 (verdict), 2.00 and 2.48 (narrative).
E1 (4.2, 13.3): LS per seed = mean of ls over episodes and output tokens; row value = mean of seed values. Difference LS_C - LS_B (and LS_C - LS_M) with one
  default_rng(0) per set and quantity, multinomial over the 8 episodes, the same weights for the six models, 10,000 draws. Marks at a420:
  C 가 더 국소 = diff >= 0.10, lo > 0, every C seed value > every other seed value; C 가 덜 국소 = diff <= -0.10, hi < 0, every C seed < every other seed;
  다르지 않다 = |diff| < 0.05 and -0.10 < lo, hi < 0.10; else 가르지 못함.
  Narrative (12.3): P (mean), P_own - Q_own with interval; "p_i 에 기댐" when P_own > Q_own and the interval's lower end > 0.
E2 (4.3, 13.1): per seed k and variant, D_p2,k = u(swapped C seed k) - u(C seed k) (u from the C seed's mean of five checkpoints vs the swapped file; d from the
  Real counts with an edge draw), one default_rng(0) per variant, seed, size and quantity (out-of-range first, then edge), same weights for both rollouts.
  Seed mark: 더 옮긴다 = D >= 0.10, lo > 0; 다르지 않다 = |D| < 0.05, -0.10 < lo, hi < 0.10; 덜 옮긴다 = D <= -0.10, hi < 0; else 가르지 못함.
  Variant word: 더 옮긴다 = >= 2 seeds 더 옮긴다 and none 다르지 않다 / 덜 옮긴다; 다르지 않다 = >= 2 seeds 다르지 않다 and none 더 옮긴다; else 가르지 못함.
E7 (4.4, 13.2): seed value = median of the whole array of that seed and set; row value = mean of the seed values. cos(Δq, p) cell (V): mean at a420 >= 0.5 and
  (mean at ind - mean at a420) <= 0.2 -> as predicted; mean at a420 < 0.3 -> opposite; else undecided. Continuation cell (V): C - B at a420 >= 0.10 -> as
  predicted; <= 0 -> opposite; else undecided. Intervals (written only): one default_rng(0) per set and quantity, multinomial over the 20 episodes, medians of the
  re-weighted arrays (episodes repeated by their counts), 10,000 draws. Narrative (12.3): (C - B at a420) - (C - B at ind) with interval; "OoD 에서 차가 커짐"
  when positive and lo > 0. M's continuation and the ratio medians are written beside. G (g.json) and the copy u are copied beside (narrative, alternative S).
F1 (14.2): R² per form = 1 - sum(SSE)/sum(SST) over episodes and the 16 dims; ΔR²_vel = R²(b) - R²(a1); one default_rng(0) per data and split, multinomial over
  episodes, 10,000 draws. Marks: 속도 항이 크게 더한다 = Δ >= 0.05 and lo > 0; 속도 항이 작다 = Δ < 0.02 and hi < 0.05; else 가르지 못함.
  Narrative: Δ(mid4 test) - Δ(parabola test) (the two bootstraps paired by draw index), R²(a), R²(a1), R²(b), mid4 a420.
Verdicts (5.1, 5.2, 13.6, 14.3, 14.4). Opposite side: predicted 다르지 않다 -> 더/덜 옮긴다; predicted 더 (덜) 옮긴다 -> 다르지 않다 or the reverse direction;
  E1 -> 다르지 않다 or C 가 덜 국소; E2 -> both variants 다르지 않다; E7 -> the cells' opposite rules. Undecided and unread cells are not counted.
  거짓 = any opposite; 남는다 = the key row (L: E4, V: E3, R: E6) as predicted and no opposite; else 가르지 못함.
  F: 거짓 = F1 mid4 "작다", or F2a and F2b both fail the gate, or an opposite among E3 (더 옮긴다), E6 and E4 (다르지 않다), E2 (any variant 더 옮긴다);
  남는다 = F1 mid4 "크게 더한다", F2b passes, no opposite; 넓은 꼴만 남는다 = F1 mid4 "크게 더한다", F2a passes, F2b fails, no opposite; else 가르지 못함.
  Added phrase when F remains (either form): the F2 row passing the gate (F2b first, else F2a) at 4.2 vs C: 다르지 않다 -> "범위 밖의 이득까지 맞음",
  더 옮긴다 -> "범위 안만 맞음 (그 꼴은 범위 밖의 이득을 내지 않음)", else "범위 밖은 가르지 못함".
  Sentences: 남는다 -> "<X> 후보는 이 시험들과 어긋나지 않는다 (seed 하나)"; 거짓 -> "<X> 후보는 <E...> 과 맞지 않는다 (seed 하나)".
  E5 narrative (5.3): 덜 옮긴다 -> V "넓은 꼴과 맞다"; 다르지 않다 -> V "좁은 꼴과 맞다".
Paper's table (12.2): per cell "맞음 / 맞지 않음 / 읽지 못함" by the stated mapping (narrative); the note "Paper 의 L 로는 맞음" when L is 거짓 only through E5 and/or E3
  and Paper's L cells there match.
Predictions 1-17 (9, 14.7) are read from the above.
Usage: CUDA_VISIBLE_DEVICES= envs/dino_wm/bin/python -I pm_read_v10.py RUNS_DIR OUT_JSON --eye EYE_JSON [--draws N (tests only)]. Prints only "wrote <path>".
"""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "results" / "lc6_patch"))
import lc6p_common as P  # noqa: E402

C = slice(4, 13)
IN = ["nine/a060", "nine/a080", "nine/ind", "nine/a125", "nine/a160"]
G2T = {"nine/a060": 0.20, "nine/a080": 0.10, "nine/ind": 0.10, "nine/a125": 0.10, "nine/a160": 0.20}
OOR = {"nine/a200": "large", "nine/a248": "large", "pr420/a420": "large"}
SZ = {"nine/a200": "2.00", "nine/a248": "2.48", "pr420/a420": "4.2"}
EDGE = {"small": "nine/a060", "large": "nine/a160"}
KS = (26, 27, 28, 29, 30)
E4M = ROOT / "runs" / "cloth_mid4" / "eval"
B_SEEDS = {1: ["mid4_s1_e15"], 2: ["mid4_s2_e14", "mid4_s2_e15"], 3: ["mid4_s3_e14", "mid4_s3_e15"]}
SELF_ROWS = ("E3", "E6", "F2a", "F2b", "T1q1", "T1q8", "T1p8", "R1", "R1b", "LG")
VF_ROWS = ("F2a", "F2b", "T1q1", "T1q8", "T1p8", "R1", "R1b", "LG")
TF_ROWS = ("E5", "E4", "E5alt")
PAIRS = {"E3": "C", "E6": "M", "E4": "B", "E5": "B", "E5alt": "B", "F2a": "C", "F2b": "C", "T1q1": "C", "T1q8": "C", "T1p8": "C", "R1": "C", "LG": "C"}
LESS, MORE, SAME, UND, NR = "X 가 덜 옮긴다", "X 가 더 옮긴다", "다르지 않다", "가르지 못함", "읽지 못함"
FALSE, REMAIN, UNDEC, BROAD = "거짓", "남는다", "가르지 못함", "넓은 꼴만 남는다"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def rs(a):
    return np.nansum(np.asarray(a, np.float64)[:, C], 1)


def e1err(z1, cp):
    z1, cp = np.asarray(z1, np.float64)[:, C], np.asarray(cp, np.float64)[:, C]
    r = np.nanmean(z1, 1) / np.nanmean(cp, 1)
    r = r[np.isfinite(r)]
    return float(r.mean()) if len(r) else None


def pct(x):
    x = np.asarray(x, np.float64)
    x = x[np.isfinite(x)]
    return (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))) if len(x) else (None, None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("out")
    ap.add_argument("--draws", type=int, default=10000)
    ap.add_argument("--eye", default=None)
    ap.add_argument("--eye2-dir", default=None)
    a = ap.parse_args()
    RUNS, OUT, DRAWS = Path(a.runs), Path(a.out), a.draws
    ins = {}

    def reg(p):
        p = Path(p)
        if p.exists():
            q = p.resolve()
            ins[str(q.relative_to(ROOT)) if str(q).startswith(str(ROOT) + "/") else str(p)] = sha(p)
            return True
        return False

    counts = dict(np.load(P.COUNTS, allow_pickle=False))
    vread = dict(np.load(P.RUNS / "stage0" / "vread.npz", allow_pickle=False))
    reg(P.COUNTS)
    reg(P.RUNS / "stage0" / "vread.npz")
    sets = IN + list(OOR)
    R = {"meta": {"script_sha256": sha(__file__), "design": "e9d4740e (4, 5, 12-17)", "version": 10, "tag": "seed 하나 (예비)", "draws": DRAWS}}

    # ---------------- rows ----------------
    rows = {}   # row -> {"labs": {seed: [lab]}, "data": {lab: {set: {...}}}, "kind": stored/self/tf}

    def load_c(files):
        out = {}
        for lab, f in files.items():
            z = np.load(f, allow_pickle=False)
            out[lab] = {s: {"roll": z[f"px/roll/{s}"], "one": z[f"px/one/{s}"], "z1": z[f"z1/{s}"], "cp": z[f"z1/copy/{s}"]} for s in sets}
        return out

    def load_d(f, labs):
        z = np.load(f, allow_pickle=False)
        return {lab: {s: {"roll": z[f"px/roll_shared/{lab}/{s}"], "one": z[f"px/one_shared/{lab}/{s}"], "z1": z[f"z1_std/{lab}/{s}"],
                          "cp": z[f"z1_std/copy/{s}"]} for s in sets} for lab in labs}

    dm4 = E4M / "dino_mid4.npz"
    reg(dm4)
    rows["B"] = {"labs": B_SEEDS, "data": load_d(dm4, [l for v in B_SEEDS.values() for l in v]), "kind": "stored"}
    for name, pre in (("C", "PTC"), ("M", "M")):
        files = {f"{name}_s{s}_e{k}": E4M / f"{pre}_s{s}_e{k}.npz" for s in (0, 1, 2) for k in KS}
        for f in files.values():
            reg(f)
        rows[name] = {"labs": {s: [f"{name}_s{s}_e{k}" for k in KS] for s in (0, 1, 2)}, "data": load_c(files), "kind": "stored"}
    status = {}
    for row in SELF_ROWS:
        files = {f"{row}_s0_e{k}": RUNS / "eval" / f"{row}_s0_e{k}.npz" for k in KS}
        d = RUNS / f"{row.lower()}_s0"
        div = (d / f"{row}_DIVERGED").exists() or (row.startswith("T1") and (d / "T1_DIVERGED").exists())
        sj = d / "status.json"
        if sj.exists():
            reg(sj)
            div = div or f"{row}_s0" in json.load(open(sj)).get("diverged", [])
        have = [f for f in files.values() if f.exists()]
        for f in have:
            reg(f)
        hr = d / "host_restart.json"
        hrec = json.load(open(hr)) if reg(hr) else None
        status[row] = {"diverged": div, "files": len(have), "host_restart": hrec}
        if hrec and hrec.get("host_none"):
            status[row]["host_none"] = True
            continue
        if len(have) == 5 and not div:
            rows[row] = {"labs": {0: list(files)}, "data": load_c(files), "kind": "self"}
    dpm = RUNS / "eval" / "dino_pm.npz"
    if reg(dpm):
        zf = np.load(dpm, allow_pickle=False).files
    else:
        zf = []
    for row in TF_ROWS:
        labs = [f"{row}_s0_e14", f"{row}_s0_e15"]
        d = RUNS / f"{row.lower()}_train"
        div = (d / f"{row}_DIVERGED").exists() if row != "E5alt" else False
        sj = d / "status.json"
        if sj.exists() and row != "E5alt":
            reg(sj)
            div = div or f"{row}_s0" in json.load(open(sj)).get("diverged", [])
        have = all(f"px/roll_shared/{l}/nine/ind" in zf for l in labs)
        status[row] = {"diverged": div, "files": 2 if have else 0}
        if have and not div:
            rows[row] = {"labs": {0: labs}, "data": load_d(dpm, labs), "kind": "tf"}
    R["new_row_status"] = status

    n = {s: len(rows["C"]["data"]["C_s0_e26"][s]["roll"]) for s in sets}
    rr = {s: rs(np.asarray(counts[f"px/{s}"], np.float64)[: n[s]]) for s in sets}
    rp = {s: rs(np.asarray(vread[f"px_pair/{s}"], np.float64)[: n[s]]) for s in sets}
    Penc = {s: float(rp[s].sum() / rr[s].sum()) for s in sets}
    R["P_EncDec"] = Penc

    def cut(x, s):
        return rs(x)[: n[s]]

    # gates
    gate = {}
    for row, rec in rows.items():
        for lab, dd in rec["data"].items():
            g1 = all(0.90 <= Penc[s] <= 1.10 for s in IN)
            ee = {s: abs(math.log(cut(dd[s]["roll"], s).sum() / rr[s].sum() / Penc[s])) for s in IN}
            g2 = all(ee[s] <= G2T[s] for s in IN)
            e1v = {s: e1err(dd[s]["z1"], dd[s]["cp"]) for s in IN}
            g3 = all(e1v[s] is not None and e1v[s] <= 0.80 for s in IN)
            gate[lab] = {"G1": g1, "G2": g2, "G3": g3, "e": ee, "E1err": e1v, "pass": g1 and g2 and g3}
    # V-frame by two independent eye counts (32, 33); the automatic part is not used
    eye1 = {}
    if a.eye and reg(a.eye):
        eye1 = json.load(open(a.eye))
    eye2_dir = Path(a.eye2_dir) if a.eye2_dir else ROOT / "results" / "lab" / "shared" / "engineer"
    eye2, eye_cmp = {}, {}
    row_pass, gate_note = {}, {}
    for row in SELF_ROWS + TF_ROWS:
        if row not in rows:
            row_pass[row] = False
            continue
        labs = rows[row]["labs"][0]
        if row in VF_ROWS:
            f2 = eye2_dir / f"vframe_eye2_{row}_s0.json"
            e2 = json.load(open(f2)) if reg(f2) else {}
            eye2[row] = {"file": str(f2), "locked_utc": e2.get("locked_utc")}
            c1 = eye1.get(row, {}).get("checkpoints", {})
            c2 = e2.get("checkpoints", {})
            p1 = {l: c1.get(l, {}).get("pass") for l in labs}
            p2 = {l: c2.get(l, {}).get("pass") for l in labs}
            fr_same = fr_all = 0
            for l in labs:
                for fk, fv in (c1.get(l, {}).get("frames") or {}).items():
                    m2 = ((c2.get(l, {}).get("frames") or {}).get(fk) or {}).get("mark")
                    if m2 is not None and isinstance(fv, dict) and fv.get("mark") is not None:
                        fr_all += 1
                        fr_same += int(m2 == fv.get("mark"))
            eye_cmp[row] = {"analyst": p1, "engineer": p2, "frame_mark_agreement (서술)": (fr_same / fr_all) if fr_all else None, "frames_compared": fr_all}
            kg = sum(bool(gate[l]["pass"]) for l in labs)
            if any(v is None for v in p1.values()) or any(v is None for v in p2.values()):
                row_pass[row] = False
                gate_note[row] = "읽지 못함 (눈 확인 없음)"
            elif any(bool(p1[l]) != bool(p2[l]) for l in labs):
                row_pass[row] = False
                gate_note[row] = "읽지 못함 (두 눈 셈이 다름)"
            else:
                k = sum(bool(gate[l]["pass"] and p1[l]) for l in labs)
                row_pass[row] = k >= 4
                if kg >= 4 and k < 4:
                    gate_note[row] = "gate 의 수는 넘었으나 V-frame 에서 실패"
        else:
            k = sum(gate[l]["pass"] for l in labs)
            row_pass[row] = k >= 4 if row in SELF_ROWS else k == 2
    R["gate"] = {"vframe": "eye only (32), two counts (33)", "rows": row_pass, "notes": gate_note, "per_checkpoint": gate, "eye_compare": eye_cmp, "eye2_files": eye2}

    # u per run-checkpoint, point and weighted
    def u_of(px, s, Wo=None, We=None):
        side = OOR[s]
        ed = EDGE[side]
        so = cut(px, s)
        if Wo is None:
            Ps, Qs, Rs, Re = so.sum() / rr[s].sum(), Penc[s], rr[s].mean(), rr[ed].mean()
        else:
            Ps = (Wo @ so) / (Wo @ rr[s])
            Qs = (Wo @ rp[s]) / (Wo @ rr[s])
            Rs, Re = (Wo @ rr[s]) / len(so), (We @ rr[ed]) / len(rr[ed])
        sg = 1.0 if side == "small" else -1.0
        return sg * np.log(Ps / Qs) / np.abs(np.log(Rs / Re))

    def row_value(row, s, q, Wo=None, We=None):
        rec = rows[row]
        sv = {sd: np.mean([u_of(rec["data"][l][s][q], s, Wo, We) for l in labs], 0) for sd, labs in rec["labs"].items()}
        return np.mean(list(sv.values()), 0), sv

    def mark(D, lo, hi, ux, refseeds):
        if D <= -0.10 and hi < 0 and all(ux < v for v in refseeds):
            return LESS
        if D >= 0.10 and lo > 0 and all(ux > v for v in refseeds):
            return MORE
        if abs(D) < 0.05 and min(refseeds) <= ux <= max(refseeds):
            return SAME
        return UND

    comp = {}
    for s in OOR:
        rec = {"size": SZ[s], "P_EncDec": Penc[s], "V-read-D": 0.90 <= Penc[s] <= 1.10}
        for q in ("roll", "one"):
            rng = np.random.default_rng(0)
            no, ne = n[s], len(rr[EDGE[OOR[s]]])
            Wo = rng.multinomial(no, np.full(no, 1 / no), size=DRAWS).astype(np.float64)
            We = rng.multinomial(ne, np.full(ne, 1 / ne), size=DRAWS).astype(np.float64)
            pv, bv = {}, {}
            for row in rows:
                v, sv = row_value(row, s, q)
                pv[row] = {"u": float(v), "seed_values": {str(k): float(x) for k, x in sv.items()}}
                bv[row] = row_value(row, s, q, Wo, We)[0]
            out = {"values": pv}
            for x, ref in list(PAIRS.items()) + [("E3 vs C (서술)", None), ("E6 vs C (서술)", None), ("R1 vs B", "B")]:
                xr, rf = (x.split()[0], ref) if ref else (x.split()[0], "C")
                key = x if ref else x
                if xr not in rows:
                    if status.get(xr, {}).get("host_none"):
                        out[key] = {"mark": "없음 (host)"}
                    else:
                        out[key] = {"mark": f"읽지 않음 ({xr} 의 gate)" if status.get(xr, {}).get("files") else NR}
                    continue
                D = pv[xr]["u"] - pv[rf]["u"]
                lo, hi = pct(bv[xr] - bv[rf])
                refseeds = list(pv[rf]["seed_values"].values())
                if str(gate_note.get(xr, "")).startswith("읽지 못함"):
                    mk = NR
                elif not row_pass[xr]:
                    mk = f"읽지 않음 ({xr} 의 gate 또는 V-frame)" if xr in ("R1", "R1b") else f"읽지 않음 ({xr} 의 gate)"
                elif not rec["V-read-D"]:
                    mk = "읽지 않음 (V-read-D)"
                else:
                    mk = mark(D, lo, hi, pv[xr]["u"], refseeds)
                out[key] = {"ref": rf, "D": D, "lo": lo, "hi": hi, "mark": mk}
            f2ref = "F2b" if row_pass.get("F2b") else ("F2a" if row_pass.get("F2a") else None)
            pairs2 = {"R1b vs R1": ("R1b", "R1"), "R1b vs E3": ("R1b", "E3")}
            if f2ref:
                pairs2["LG vs F2"] = ("LG", f2ref)
            for key, (xr, rf) in pairs2.items():
                if xr not in rows or rf not in rows:
                    out[key] = {"mark": NR}
                    continue
                D = pv[xr]["u"] - pv[rf]["u"]
                lo, hi = pct(bv[xr] - bv[rf])
                bad = [r for r in (xr, rf) if not row_pass[r]]
                unk = [r for r in (xr, rf) if str(gate_note.get(r, "")).startswith("읽지 못함")]
                if unk:
                    mk = NR
                elif bad:
                    mk = f"읽지 않음 ({', '.join(bad)} 의 gate 또는 V-frame)"
                elif not rec["V-read-D"]:
                    mk = "읽지 않음 (V-read-D)"
                elif D >= 0.10 and lo > 0:
                    mk = "더 옮긴다"
                elif abs(D) < 0.05 and lo > -0.10 and hi < 0.10:
                    mk = SAME
                elif D <= -0.10 and hi < 0:
                    mk = "덜 옮긴다"
                else:
                    mk = UND
                out[key] = {"D": D, "lo": lo, "hi": hi, "mark": mk}
            rec[q] = out
        cp = RUNS / "eval" / "copy.npz"
        if reg(cp):
            z = np.load(cp, allow_pickle=False)
            rec["copy_u_roll (서술)"] = float(u_of(z[f"px/roll/{s}"], s))
        comp[SZ[s]] = rec
    R["rows_4.1"] = comp
    M42 = {x: comp["4.2"]["roll"][x]["mark"] for x in PAIRS}
    P42 = {k: comp["4.2"]["roll"][k]["mark"] for k in ("R1b vs R1", "R1b vs E3", "R1 vs B")}

    # ---------------- E1 ----------------
    E1 = {"read": False}
    f1p = RUNS / "e1" / "e1.npz"
    if reg(f1p):
        z = np.load(f1p, allow_pickle=False)

        def getk(pref, setname):
            ks = [k for k in z.files if k.startswith(pref + "/") and k.split("/")[-1] == setname]
            return z[ks[0]] if ks else None

        E1 = {"read": True, "sets": {}}
        for st in ("ind", "a248", "a420"):
            ls = {}
            for row, seeds in (("C", (0, 1, 2)), ("B", (1, 2, 3)), ("M", (0, 1, 2))):
                for sd in seeds:
                    arr = getk(f"ls/{row}/s{sd}", st)
                    if arr is not None:
                        ls[(row, sd)] = np.asarray(arr, np.float64)
            rec = {}
            if len(ls) == 9:
                ne = ls[("C", 0)].shape[0]
                seedv = {f"{r}_s{sd}": float(v.mean()) for (r, sd), v in ls.items()}
                for other in ("B", "M"):
                    rng = np.random.default_rng(0)
                    W = rng.multinomial(ne, np.full(ne, 1 / ne), size=DRAWS).astype(np.float64)
                    cs = [v for (r, _), v in ls.items() if r == "C"]
                    os_ = [v for (r, _), v in ls.items() if r == other]
                    pc = np.mean([v.mean() for v in cs])
                    po = np.mean([v.mean() for v in os_])
                    bc = np.mean([(W @ v.mean(1)) / ne for v in cs], 0)
                    bo = np.mean([(W @ v.mean(1)) / ne for v in os_], 0)
                    diff = float(pc - po)
                    lo, hi = pct(bc - bo)
                    cvals = [v.mean() for v in cs]
                    ovals = [v.mean() for v in os_]
                    if diff >= 0.10 and lo > 0 and min(cvals) > max(ovals):
                        mk = "C 가 더 국소"
                    elif diff <= -0.10 and hi < 0 and max(cvals) < min(ovals):
                        mk = "C 가 덜 국소"
                    elif abs(diff) < 0.05 and lo > -0.10 and hi < 0.10:
                        mk = SAME
                    else:
                        mk = UND
                    rec[f"C - {other}"] = {"LS_C": float(pc), f"LS_{other}": float(po), "diff": diff, "lo": lo, "hi": hi, "mark": mk}
                rec["seed_values"] = seedv
            pn = {}
            for sd in (0, 1, 2):
                Pv, Po, Qo = getk(f"P/C/s{sd}", st), getk(f"P_own/C/s{sd}", st), getk(f"Q_own/C/s{sd}", st)
                if Pv is not None and Po is not None and Qo is not None:
                    pn[sd] = (np.asarray(Pv, np.float64), np.asarray(Po, np.float64), np.asarray(Qo, np.float64))
            if len(pn) == 3:
                ne = pn[0][0].shape[0]
                rng = np.random.default_rng(0)
                W = rng.multinomial(ne, np.full(ne, 1 / ne), size=DRAWS).astype(np.float64)
                dpt = float(np.mean([(po - qo).mean() for _, po, qo in pn.values()]))
                bd = np.mean([(W @ (po - qo).mean(1)) / ne for _, po, qo in pn.values()], 0)
                lo, hi = pct(bd)
                rec["P_narrative (12.3)"] = {"P": float(np.mean([p.mean() for p, _, _ in pn.values()])),
                                             "P_own": float(np.mean([p.mean() for _, p, _ in pn.values()])),
                                             "Q_own": float(np.mean([q.mean() for _, _, q in pn.values()])), "P_own - Q_own": dpt, "lo": lo, "hi": hi,
                                             "p_i 에 기댐": bool(dpt > 0 and lo is not None and lo > 0)}
            e4ls = getk("ls/E4/s0", st)
            if e4ls is not None:
                rec["E4 LS (21 서술)"] = float(np.asarray(e4ls, np.float64).mean())
            E1["sets"][st] = rec
    E1_mark = E1.get("sets", {}).get("a420", {}).get("C - B", {}).get("mark", NR) if E1["read"] else NR
    R["E1"] = E1

    # ---------------- E2 ----------------
    E2 = {"read": False}
    have_e2 = all((RUNS / "e2" / f"C_s{k}_{v}.npz").exists() for k in (0, 1, 2) for v in ("swap", "shuffle"))
    if have_e2:
        E2 = {"read": True, "sizes": {}}
        for k in (0, 1, 2):
            for v in ("swap", "shuffle"):
                reg(RUNS / "e2" / f"C_s{k}_{v}.npz")
        reg(RUNS / "e2" / "v_swap.json")
        for s in OOR:
            rec = {}
            for v in ("swap", "shuffle"):
                z = {k: np.load(RUNS / "e2" / f"C_s{k}_{v}.npz", allow_pickle=False) for k in (0, 1, 2)}
                seeds = {}
                for k in (0, 1, 2):
                    if f"px/roll/{s}" not in z[k].files:
                        seeds[str(k)] = {"mark": NR}
                        continue
                    labs = rows["C"]["labs"][k]
                    base = lambda Wo=None, We=None: np.mean([u_of(rows["C"]["data"][l][s]["roll"], s, Wo, We) for l in labs], 0)
                    sw = z[k][f"px/roll/{s}"]
                    D = float(u_of(sw, s) - base())
                    rng = np.random.default_rng(0)
                    no, ne = n[s], len(rr[EDGE[OOR[s]]])
                    Wo = rng.multinomial(no, np.full(no, 1 / no), size=DRAWS).astype(np.float64)
                    We = rng.multinomial(ne, np.full(ne, 1 / ne), size=DRAWS).astype(np.float64)
                    lo, hi = pct(u_of(sw, s, Wo, We) - base(Wo, We))
                    if D >= 0.10 and lo > 0:
                        mk = "더 옮긴다"
                    elif abs(D) < 0.05 and lo > -0.10 and hi < 0.10:
                        mk = SAME
                    elif D <= -0.10 and hi < 0:
                        mk = "덜 옮긴다"
                    else:
                        mk = UND
                    seeds[str(k)] = {"u_swapped": float(u_of(sw, s)), "D_p2": D, "lo": lo, "hi": hi, "mark": mk}
                ms = [x["mark"] for x in seeds.values()]
                if ms.count("더 옮긴다") >= 2 and not ({SAME, "덜 옮긴다"} & set(ms)):
                    word = "더 옮긴다"
                elif ms.count(SAME) >= 2 and "더 옮긴다" not in ms:
                    word = SAME
                else:
                    word = UND
                rec[v] = {"seeds": seeds, "word": word, "mean_D_p2": float(np.mean([x["D_p2"] for x in seeds.values() if "D_p2" in x])) if any("D_p2" in x for x in seeds.values()) else None,
                          "mean_u_swapped": float(np.mean([x["u_swapped"] for x in seeds.values() if "u_swapped" in x])) if any("u_swapped" in x for x in seeds.values()) else None}
            E2["sizes"][SZ[s]] = rec
    if E2["read"]:
        w = [E2["sizes"]["4.2"][v]["word"] for v in ("swap", "shuffle")]
        E2_cell = "예측대로" if "더 옮긴다" in w else ("반대" if w == [SAME, SAME] else UND)
    else:
        E2_cell = NR
    R["E2"] = E2

    # ---------------- E7 ----------------
    E7 = {"read": False}
    f7 = RUNS / "e7" / "e7.npz"
    if reg(f7):
        reg(RUNS / "e7" / "g.json")
        z = np.load(f7, allow_pickle=False)

        def getk7(pref, st):
            ks = [k for k in z.files if k.startswith(pref + "/") and k.split("/")[-1] == st]
            return np.asarray(z[ks[0]], np.float64) if ks else None

        def wmed(arr, w):
            idx = np.repeat(np.arange(arr.shape[0]), w.astype(int))
            return float(np.nanmedian(arr[idx]))

        E7 = {"read": True, "sets": {}}
        meds = {}
        for st in ("ind", "a248", "a420"):
            rec = {}
            for qty, rws in (("cos_dq_p", (("C", (0, 1, 2)),)), ("ratio", (("C", (0, 1, 2)),)),
                             ("cont", (("C", (0, 1, 2)), ("B", (1, 2, 3)), ("M", (0, 1, 2))))):
                for row, seeds in rws:
                    arrs = [getk7(f"{qty}/{row}/s{sd}", st) for sd in seeds]
                    if any(x is None for x in arrs):
                        continue
                    sv = [float(np.nanmedian(x)) for x in arrs]
                    rng = np.random.default_rng(0)
                    ne = arrs[0].shape[0]
                    W = rng.multinomial(ne, np.full(ne, 1 / ne), size=DRAWS)
                    bd = np.array([np.mean([wmed(x, W[i]) for x in arrs]) for i in range(DRAWS)])
                    lo, hi = pct(bd)
                    meds[(qty, row, st)] = (float(np.mean(sv)), bd)
                    rec[f"{qty}/{row}"] = {"seed_values": sv, "mean": float(np.mean(sv)), "lo": lo, "hi": hi}
            E7["sets"][st] = rec
        gj = RUNS / "e7" / "g.json"
        if gj.exists():
            E7["G (서술)"] = json.load(open(gj))
    Rref = {}
    if E7["read"]:
        for qty in ("cos_dq_p", "ratio", "cont"):
            for st in ("ind", "a248", "a420"):
                arr = getk7(f"{qty}/R", st)
                if arr is not None:
                    Rref[(qty, st)] = float(np.nanmedian(arr))
        E7["R (17.2)"] = {f"{q}/{st}": v for (q, st), v in Rref.items()}
    if E7["read"] and ("cos_dq_p", "C", "a420") in meds and ("cos_dq_p", "C", "ind") in meds and ("cos_dq_p", "a420") in Rref and ("cos_dq_p", "ind") in Rref:
        c42, cind = meds[("cos_dq_p", "C", "a420")][0], meds[("cos_dq_p", "C", "ind")][0]
        r42, rind = Rref[("cos_dq_p", "a420")], Rref[("cos_dq_p", "ind")]
        if r42 < 0.1:
            E7_cos = "읽지 않음 (실제 궤적의 정렬이 낮음)"
        elif c42 >= 0.8 * r42 and (cind - c42) - (rind - r42) <= 0.2:
            E7_cos = "예측대로"
        elif c42 < 0.5 * r42:
            E7_cos = "반대"
        else:
            E7_cos = UND
        E7["cos cell (17.2)"] = {"C_a420": c42, "C_ind": cind, "R_a420": r42, "R_ind": rind, "cell": E7_cos}
    else:
        E7_cos = NR
    if E7["read"] and ("cont", "C", "a420") in meds and ("cont", "B", "a420") in meds:
        dd = meds[("cont", "C", "a420")][0] - meds[("cont", "B", "a420")][0]
        E7_cont = "예측대로" if dd >= 0.10 else ("반대" if dd <= 0 else UND)
        E7["cont C - B at a420"] = {"diff": dd, "cell": E7_cont}
        if ("cont", "C", "ind") in meds and ("cont", "B", "ind") in meds:
            dind = meds[("cont", "C", "ind")][0] - meds[("cont", "B", "ind")][0]
            bdd = (meds[("cont", "C", "a420")][1] - meds[("cont", "B", "a420")][1]) - (meds[("cont", "C", "ind")][1] - meds[("cont", "B", "ind")][1])
            lo, hi = pct(bdd)
            E7["OoD 차 (12.3 서술)"] = {"value": dd - dind, "lo": lo, "hi": hi, "OoD 에서 차가 커짐": bool(dd - dind > 0 and lo is not None and lo > 0)}
    else:
        E7_cont = NR
    if E7["read"]:
        E7["cells"] = {"cos": E7_cos, "cont": E7_cont}
    R["E7"] = E7

    # ---------------- F1 ----------------
    F1 = {"read": False}
    ff = RUNS / "f1" / "f1.npz"
    if reg(ff):
        f1j = json.load(open(RUNS / "f1" / "f1.json")) if reg(RUNS / "f1" / "f1.json") else {}
        z = np.load(ff, allow_pickle=False)
        F1 = {"read": True, "data": {}}
        boots = {}
        for data in ("mid4", "nine", "parabola"):
            for split in ("test", "a420"):
                keys = {fm: (f"sse/{data}/{fm}/{split}", f"sst/{data}/{fm}/{split}") for fm in ("a", "a1", "b")}
                if not all(k1 in z.files and k2 in z.files for k1, k2 in keys.values()):
                    continue
                sse = {fm: np.asarray(z[k1], np.float64).sum(1) for fm, (k1, k2) in keys.items()}
                sst = {fm: np.asarray(z[k2], np.float64).sum(1) for fm, (k1, k2) in keys.items()}
                r2 = {fm: float(1 - sse[fm].sum() / sst[fm].sum()) for fm in sse}
                ne = len(sse["b"])
                rng = np.random.default_rng(0)
                W = rng.multinomial(ne, np.full(ne, 1 / ne), size=DRAWS).astype(np.float64)
                bdel = (1 - (W @ sse["b"]) / (W @ sst["b"])) - (1 - (W @ sse["a1"]) / (W @ sst["a1"]))
                dl = r2["b"] - r2["a1"]
                lo, hi = pct(bdel)
                pca = f1j.get(f"pca_explained/{data}", f1j.get("pca_explained", {}).get(data) if isinstance(f1j.get("pca_explained"), dict) else None) or {}
                if r2["b"] < 0.10:
                    mk = "읽지 않음 (맞춤의 설명력이 낮음)"
                elif pca.get("qddot") is None or pca["qddot"] < 0.50:
                    mk = "읽지 않음 (16 성분이 q̈ 를 설명하지 못함)"
                else:
                    mk = "속도 항이 크게 더한다" if (dl >= 0.05 and lo > 0) else ("속도 항이 작다" if (dl < 0.02 and hi < 0.05) else UND)
                boots[(data, split)] = (dl, bdel)
                F1["data"][f"{data}/{split}"] = {"R2": r2, "dR2_vel": dl, "lo": lo, "hi": hi, "mark": mk, "n_eps": ne, "pca_explained": pca}
        if ("mid4", "test") in boots and ("parabola", "test") in boots:
            dl = boots[("mid4", "test")][0] - boots[("parabola", "test")][0]
            lo, hi = pct(boots[("mid4", "test")][1] - boots[("parabola", "test")][1])
            F1["cloth mid4 - parabola (서술)"] = {"value": dl, "lo": lo, "hi": hi, "at least 0.03": bool(dl >= 0.03)}
    F1_mid4 = F1.get("data", {}).get("mid4/test", {}).get("mark", NR) if F1["read"] else NR
    R["F1"] = F1

    # ---------------- T2 (16.4) ----------------
    T2 = {"read": False}
    t2p = RUNS / "t2" / "t2.npz"
    if reg(t2p):
        z = np.load(t2p, allow_pickle=False)

        def gk(pref, st):
            ks = [k for k in z.files if k.startswith(pref + "/") and k.split("/")[-1] == st]
            return np.asarray(z[ks[0]], np.float64) if ks else None

        T2 = {"read": True, "sets": {}}
        for st in ("ind", "a248", "a420"):
            data = {}
            for row, seeds in (("C", (0, 1, 2)), ("M", (0, 1, 2)), ("B", (1, 2, 3))):
                for sd in seeds:
                    a1, a2 = gk(f"e1/{row}/s{sd}", st), gk(f"e2/{row}/s{sd}", st)
                    if a1 is not None and a2 is not None:
                        data[(row, sd)] = (a1, a2)
            if len(data) != 9:
                continue
            rho = {k: float(np.nanmean(v[1]) / np.nanmean(v[0])) for k, v in data.items()}
            rec = {"rho_seed": {f"{r}_s{sd}": x for (r, sd), x in rho.items()},
                   "e1_mean": {r: float(np.mean([np.nanmean(v[0]) for (rr_, _), v in data.items() if rr_ == r])) for r in ("C", "M", "B")},
                   "e2_mean": {r: float(np.mean([np.nanmean(v[1]) for (rr_, _), v in data.items() if rr_ == r])) for r in ("C", "M", "B")}}
            for x, y in (("C", "M"), ("M", "B")):
                rng = np.random.default_rng(0)
                ne = data[("C", 0)][0].shape[0]
                W = rng.multinomial(ne, np.full(ne, 1 / ne), size=DRAWS).astype(np.float64)

                def brho(r):
                    vals = []
                    for (rr_, sd), (a1, a2) in data.items():
                        if rr_ == r:
                            vals.append((W @ np.nanmean(a2, 1)) / (W @ np.nanmean(a1, 1)))
                    return np.mean(vals, 0)

                xs = [v for (r, _), v in rho.items() if r == x]
                ys = [v for (r, _), v in rho.items() if r == y]
                diff = float(np.mean(xs) - np.mean(ys))
                lo, hi = pct(brho(x) - brho(y))
                ptc = {"C": "C 가", "M": "M 이", "B": "B 가"}
                if diff <= -0.10 and hi < 0 and max(xs) < min(ys):
                    mk = f"{ptc[x]} 더 맞다"
                elif diff >= 0.10 and lo > 0 and min(xs) > max(ys):
                    mk = f"{ptc[y]} 더 맞다"
                elif abs(diff) < 0.05 and lo > -0.10 and hi < 0.10:
                    mk = SAME
                else:
                    mk = UND
                rec[f"{x} - {y}"] = {"diff": diff, "lo": lo, "hi": hi, "mark": mk}
            T2["sets"][st] = rec
    T2_mark = T2.get("sets", {}).get("a420", {}).get("C - M", {}).get("mark", NR) if T2["read"] else NR
    R["T2"] = T2

    # ---------------- verdicts ----------------
    def cell(pred, mk):
        """pred in (SAME, LESS, MORE); mk the 4.1 mark -> 예측대로 / 반대 / 세지 않음"""
        if mk in (SAME, LESS, MORE):
            if mk == pred:
                return "예측대로"
            return "반대"
        return "세지 않음"

    e1cell = NR if E1_mark == NR else ("예측대로" if E1_mark == "C 가 더 국소" else ("반대" if E1_mark in (SAME, "C 가 덜 국소") else "세지 않음"))

    def norm(c):
        return {"반대": "반대", "예측대로": "예측대로"}.get(c, "세지 않음")

    def cellp(pred, mk):
        if mk in ("더 옮긴다", SAME, "덜 옮긴다"):
            return "예측대로" if mk == pred else "반대"
        return "세지 않음"

    preds = {
        "L": {"E3": cell(SAME, M42["E3"]), "E6": cell(SAME, M42["E6"]), "E4": cell(LESS, M42["E4"]), "E5": cell(SAME, M42["E5"]), "E1": norm(e1cell)},
        "V": {"E3": cell(MORE, M42["E3"]), "E6": cell(SAME, M42["E6"]), "E4": cell(SAME, M42["E4"]), "E2": norm(E2_cell),
              "E7 cos": norm(E7_cos), "E7 cont": norm(E7_cont), "R1b vs R1": cellp("더 옮긴다", P42["R1b vs R1"])},
        "R": {"E3": cell(SAME, M42["E3"]), "E6": cell(LESS, M42["E6"]), "E4": cell(SAME, M42["E4"]), "E5": cell(SAME, M42["E5"]),
              "R1 vs C": cell(MORE, M42["R1"]), "R1b vs E3": cellp("더 옮긴다", P42["R1b vs E3"])},
    }
    key = {"L": "E4", "V": "E3", "R": "E6"}
    verd, sent = {}, {}
    for h, cells in preds.items():
        opp = [e for e, c in cells.items() if c == "반대"]
        if opp:
            verd[h] = FALSE
            sent[h] = f"{h} 후보는 {', '.join(opp)} 과 맞지 않는다 (seed 하나)"
        elif cells[key[h]] == "예측대로":
            verd[h] = REMAIN
            sent[h] = f"{h} 후보는 이 시험들과 어긋나지 않는다 (seed 하나)"
        else:
            verd[h] = UNDEC
            sent[h] = f"{h} 후보는 가르지 못함 (seed 하나)"
    fcells = {"E3": cell(MORE, M42["E3"]), "E6": cell(SAME, M42["E6"]), "E4": cell(SAME, M42["E4"]), "E2": norm(E2_cell),
              "R1b vs R1": cellp("더 옮긴다", P42["R1b vs R1"])}
    fopp = [e for e, c in fcells.items() if c == "반대"]

    def known_row(r):
        return bool((status[r]["files"] or status[r]["diverged"]) and not status[r].get("host_none") and not str(gate_note.get(r, "")).startswith("읽지 못함"))

    f2a, f2b = row_pass["F2a"], row_pass["F2b"]
    f2_known = known_row("F2a") and known_row("F2b")
    # T1 table (16.2)
    t1rows = ("T1q1", "T1q8", "F2a", "T1p8")
    mj = RUNS / "t1q8_s0" / "m.json"
    mval = None
    t1_skipped = False
    if reg(mj):
        mm = json.load(open(mj))
        mval = mm.get("m")
        t1_skipped = (mval is None) or bool(mm.get("skipped"))
    if t1_skipped:
        T1 = {"m": mval, "skipped": True, "line": "T1-q8, T1-p8 을 하지 않음 (16.3)", "T": UNDEC}
    elif all(known_row(r) for r in t1rows):
        passed = {r for r in t1rows if row_pass[r]}
        mtxt = f"{mval} substep" if mval else "substep"
        if passed == {"F2a", "T1p8"}:
            line, tv = "힘의 꼴이 몫이다 (F 쪽). T 거짓", FALSE
        elif passed == {"T1q8", "T1p8"}:
            line, tv = f"시간 전개가 몫이다 ({mtxt}). T 남는다", REMAIN
        elif passed == {"T1p8"}:
            line, tv = f"둘 다 몫이다. T 남는다 (p 와 함께일 때, {mtxt})", REMAIN
        elif passed == set(t1rows):
            line, tv = "시간 전개도 힘의 꼴도 이 2 × 2 에서는 실패의 몫이 못 된다 (위치만, 1 step 도 넘음). T 거짓", FALSE
        elif not passed:
            line, tv = "이 2 × 2 의 두 칸 (p, substep) 은 실패를 고치지 못한다. T 거짓", FALSE
        else:
            line, tv = f"가르지 못함 (넘은 칸: {', '.join(sorted(passed))})", UNDEC
        T1 = {"m": mval, "passed": sorted(passed), "line": line, "T": tv,
              "4.2 marks (서술)": {r: M42.get(r) for r in t1rows}}
    else:
        T1 = {"m": mval, "line": NR, "T": NR}
    # F verdict with the KDK table (16.2b) and 17.3
    both_fail = f2_known and not f2a and not f2b
    kdk = None
    if both_fail:
        p8k, q8k = known_row("T1p8"), known_row("T1q8")
        if t1_skipped:
            kdk = (FALSE, "거짓 (1 step 의 KDK 안에서). Hamiltonian 의 KDK 꼴 안에서는 속도에 의존하는 힘도 범위 안을 맞추지 못한다. 속도 항이 없어서인지 KDK 꼴 자체의 몫인지는 이 설계가 가르지 못한다")
        elif p8k and q8k:
            p8, q8 = row_pass["T1p8"], row_pass["T1q8"]
            if p8 and not q8:
                kdk = (UNDEC, "속도에 의존하는 힘은 1 step 의 KDK 아래에서 맞지 않고, 학습 때부터 간격을 나누면 맞는다")
            elif p8 and q8:
                kdk = (UNDEC, "간격을 나누면 위치만의 힘도 맞는다. F2 의 실패는 1 step 적분의 몫이다")
            elif not p8 and not q8:
                kdk = (FALSE, "Hamiltonian 의 KDK 꼴 안에서는 속도에 의존하는 힘도, 간격을 나누는 것도 범위 안을 맞추지 못한다. 속도 항이 없어서인지 KDK 꼴 자체의 몫인지는 이 설계가 가르지 못한다")
            else:
                kdk = (UNDEC, "T1-q8 만 넘음 (16.2b 의 표 밖)")
        else:
            kdk = (NR, "T1-p8, T1-q8 을 아직 읽지 못함")
    F1_unread = F1_mid4 == NR or str(F1_mid4).startswith("읽지 않음")
    if F1_mid4 == "속도 항이 작다" or fopp or (kdk is not None and kdk[0] == FALSE):
        verd["F"] = FALSE
        why = (["F1 cloth mid4"] if F1_mid4 == "속도 항이 작다" else []) + fopp + (["F2a, F2b gate (16.2b)"] if (kdk is not None and kdk[0] == FALSE) else [])
        sent["F"] = f"F 후보는 {', '.join(why)} 과 맞지 않는다 (seed 하나)" + (f". {kdk[1]}" if (kdk is not None and kdk[0] == FALSE) else "")
    elif kdk is not None:
        verd["F"] = UNDEC
        sent["F"] = f"F 후보는 가르지 못함 (seed 하나). {kdk[1]}"
    elif F1_unread:
        verd["F"] = UNDEC
        sent["F"] = f"F 후보는 가르지 못함 (seed 하나, F1 cloth mid4: {F1_mid4})"
    elif F1_mid4 == "속도 항이 크게 더한다" and f2b:
        verd["F"] = REMAIN
        sent["F"] = "F 후보는 이 시험들과 어긋나지 않는다 (seed 하나)"
    elif F1_mid4 == "속도 항이 크게 더한다" and f2a and not f2b and f2_known:
        verd["F"] = BROAD
        sent["F"] = "F 후보는 넓은 꼴만 남는다 (seed 하나)"
    else:
        verd["F"] = UNDEC
        sent["F"] = "F 후보는 가르지 못함 (seed 하나)"
    if T1.get("T") == REMAIN and T1.get("passed") == ["T1p8", "T1q8"]:
        sent["F"] += " (F2 의 판정은 1 step 의 적분 아래에서)"
    add = None
    if verd["F"] in (REMAIN, BROAD):
        r2 = "F2b" if f2b else "F2a"
        m = M42[r2]
        add = {"row": r2, "phrase": "범위 밖의 이득까지 맞음" if m == SAME else ("범위 안만 맞음 (그 꼴은 범위 밖의 이득을 내지 않음)" if m == MORE else "범위 밖은 가르지 못함")}
    # T verdict (16.5)
    if T1.get("T") == FALSE or T2_mark in (SAME, "M 이 더 맞다"):
        verd["T"] = FALSE
    elif T1.get("T") == REMAIN and T2_mark == "C 가 더 맞다":
        verd["T"] = REMAIN
    else:
        verd["T"] = UNDEC
    sent["T"] = {FALSE: "T 후보는 맞지 않는다 (seed 하나)", REMAIN: "T 후보는 이 시험들과 어긋나지 않는다 (seed 하나)", UNDEC: "T 후보는 가르지 못함 (seed 하나)"}[verd["T"]] + \
        f" (T1: {T1.get('line')}; T2 C 대 M: {T2_mark})"
    e5c = {}
    if reg(RUNS / "eval" / "e5_choice.json"):
        e5c = json.load(open(RUNS / "eval" / "e5_choice.json"))
    if e5c.get("chosen") == "outside" and e5c.get("chosen_card"):
        R["E5 outside (20.4)"] = f"E5 는 {e5c.get('chosen_card')} 에서 학습했다 (torch {e5c.get('chosen_torch')}). 평가는 RTX 3090 Ti"
        for h in ("L", "R"):
            sent[h] += ". " + R["E5 outside (20.4)"]
    if "E5alt" in rows:
        alt = M42.get("E5alt")
        R["E5alt (20.5 서술)"] = {"mark_4.2": alt, "choice": e5c}
        if alt != M42.get("E5"):
            for h in ("L", "R"):
                sent[h] += f" (다른 card 판은 {alt})"
    if M42.get("E4") == LESS:
        sent["L"] += ". 국소성, 자리를 옮겨도 같은 계산, 좁은 통로가 함께 바뀌었다"
    elif str(M42.get("E4", "")).startswith("읽지 않음 (E4 의 gate)"):
        sent["L"] += " (E4 는 parameter 가 B 의 0.55 배인 행)"
    # H-LG (34.2, 34.3)
    rj = RUNS / "lg_s0" / "r.json"
    rinfo = json.load(open(rj)) if reg(rj) else None
    lg_skipped = bool(rinfo and (rinfo.get("skipped") or rinfo.get("r") is None))
    f2_pass_any = row_pass.get("F2a") or row_pass.get("F2b")
    f2_both_known = known_row("F2a") and known_row("F2b")
    f2use = "F2b" if row_pass.get("F2b") else ("F2a" if row_pass.get("F2a") else None)
    sim = None
    if "LG" in rows and f2use:
        e1lg = {s_: np.mean([gate[l]["E1err"][s_] for l in rows["LG"]["labs"][0]]) for s_ in IN}
        e1f2 = {s_: np.mean([gate[l]["E1err"][s_] for l in rows[f2use]["labs"][0]]) for s_ in IN}
        lnm = float(np.mean([math.log(e1lg[s_] / e1f2[s_]) for s_ in IN]))
        sim = {"F2 row": f2use, "mean ln(E1_LG/E1_F2)": lnm, "similar": abs(lnm) <= 0.10}
    t1line = str(T1.get("line"))
    rtxt = f" (r = {rinfo.get('r')})" if rinfo and rinfo.get("r") is not None else ""
    if lg_skipped:
        hlg, hs = "판정 없음", "판정 없음 (LG 를 하지 않음, 34.4 의 48 시간 규칙)"
    elif str(gate_note.get("LG", "")).startswith("읽지 못함"):
        hlg, hs = UNDEC, f"가르지 못함 ({gate_note['LG']})"
    elif not known_row("LG"):
        hlg, hs = NR, NR
    elif row_pass["LG"]:
        if f2_pass_any:
            if sim and sim["similar"]:
                hlg, hs = REMAIN, "H-LG 남는다. 속도 의존 항을 질량의 기하로 담을 수 있다 (token 마다의 질량 block 으로)"
            else:
                hlg, hs = REMAIN, f"H-LG 남는다. 범위 안의 차 (ln E1 비 {sim['mean ln(E1_LG/E1_F2)'] if sim else None})"
        elif f2_both_known:
            hlg, hs = REMAIN, "H-LG 남는다. 질량의 기하를 가진 꼴은 넘고 자유 힘의 꼴은 넘지 못했다"
        else:
            hlg, hs = REMAIN, "H-LG 남는다. F2 와의 견줌은 F2 를 읽은 뒤 (35, 잠정)"
    else:
        if f2_pass_any:
            hlg, hs = FALSE, "H-LG 거짓 (token 마다의 질량 block 안에서). 자유 힘이 필요하다 (token 마다의 질량의 기하로는 모자랐다)"
        elif f2_both_known:
            if ("시간 전개가 몫" in t1line) or ("둘 다 몫" in t1line):
                hlg, hs = UNDEC, "가르지 못함. 1 step 의 적분 아래에서 실패"
            elif T1.get("skipped"):
                hlg, hs = FALSE, "H-LG 거짓 (1 step 의 KDK 안에서). Hamiltonian 의 KDK 꼴 안에서는 범위 안을 맞추지 못한다. 속도 항이 없어서인지 KDK 꼴 자체의 몫인지는 이 설계가 가르지 못한다"
            elif T1.get("T") == NR:
                hlg, hs = UNDEC, "가르지 못함 (T1 을 아직 읽지 못함)"
            else:
                hlg, hs = FALSE, "H-LG 거짓 (KDK 꼴 안에서). Hamiltonian 의 KDK 꼴 안에서는 범위 안을 맞추지 못한다. 속도 항이 없어서인지 KDK 꼴 자체의 몫인지는 이 설계가 가르지 못한다"
        else:
            hlg, hs = UNDEC, "가르지 못함 (F2 를 아직 읽지 못함)"
    verd["H-LG"] = hlg
    sent["H-LG"] = (hs + rtxt + " (seed 하나)") if hs != NR else NR
    if hlg == REMAIN:
        sent["F"] += ". 질량의 기하로도 같은 몫을 낸다 (H-LG)"
    R["H-LG (34)"] = {"r.json": rinfo, "similarity": sim, "LG 4.2 mark vs C": M42.get("LG"),
                      "LG vs F2 (paired)": comp["4.2"]["roll"].get("LG vs F2", {}).get("mark")}
    uses = {"L": ("E3", "E6", "E4", "E5"), "V": ("E3", "E6", "E4", "R1b", "R1"), "R": ("E3", "E6", "E4", "E5", "R1", "R1b"),
            "F": ("E3", "E6", "E4", "F2a", "F2b", "R1b", "R1"), "T": ("T1q1", "T1q8", "T1p8", "F2a")}
    host_notes = {}
    for r, st_ in status.items():
        h = st_.get("host_restart")
        if h and not h.get("host_none") and int(h.get("count", 0)) >= 1:
            if h.get("restarted_from_step") is None:
                host_notes[r] = f"host 의 사고로 한 번 처음부터 다시 학습함 (멈춘 step: {r} {', '.join(f'{x:,}' for x in h.get('stopped_steps', []))})"
            else:
                host_notes[r] = f"host 의 사고로 step {h['restarted_from_step']:,} 에서 다시 시작 ({r})"
    for h_, rws in uses.items():
        nts = [host_notes[r] for r in rws if r in host_notes and r in rows]
        if nts:
            sent[h_] += ". " + "; ".join(nts)
    R["host_notes (30, 31)"] = host_notes
    if verd["V"] == REMAIN and M42["E3"] == MORE:
        sent["V"] += ". p 를 빼면 더 옮긴다 (p 입력과 p 의 loss 를 함께 뺌. p 의 loss 만 뺀 C0 도 아홉 크기에서 더 옮겼다)"
    e5n = "V 의 넓은 꼴과 맞다" if M42["E5"] == LESS else ("V 의 좁은 꼴과 맞다" if M42["E5"] == SAME else None)
    if e5n and "E5alt" in rows and M42.get("E5alt") != M42.get("E5"):
        e5n += f" (다른 card 판은 {M42.get('E5alt')})"
    R["verdicts"] = {"cells": preds, "F cells": fcells, "E1 mark (4.2)": E1_mark, "E2 cell": E2_cell, "E7 cells": {"cos": E7_cos, "cont": E7_cont},
                     "F1 mid4": F1_mid4, "F2 gate": {"F2a": f2a, "F2b": f2b}, "KDK (16.2b)": kdk, "T1 (16.2)": T1, "T2 C vs M (a420)": T2_mark,
                     "verdict": verd, "sentence": sent, "F added phrase": add, "E5 (5.3 서술)": e5n}

    # ---------------- Paper's table (12.2, narrative) ----------------
    def m(x):
        return M42.get(x)

    msr = comp["4.2"]["roll"]["values"].get("M", {}).get("seed_values", {})
    mmin = min(msr.values()) if msr else None

    def sm_or_und(mk):
        return NR if mk in (None, NR) or str(mk).startswith("읽지") else ("맞음" if mk in (SAME, UND) else "맞지 않음")

    def is_(mk, want):
        return NR if mk in (None, NR) or str(mk).startswith("읽지") else ("맞음" if mk == want else "맞지 않음")

    e3 = comp["4.2"]["roll"].get("E3", {})
    e3u = comp["4.2"]["roll"]["values"].get("E3", {}).get("u")
    paper = {
        "E5": {"L 이득": is_(m("E5"), LESS), "V 이득": is_(m("E5"), LESS), "R 없음": sm_or_und(m("E5"))},
        "E4": {"L 큽니다": is_(m("E4"), LESS), "V 작습니다": sm_or_und(m("E4")), "R 작습니다": sm_or_und(m("E4"))},
        "E6": {"L 작습니다": sm_or_und(m("E6")), "V 작습니다": sm_or_und(m("E6")), "R 이득": is_(m("E6"), LESS)},
        "E3": {"L 줄어듭니다": NR if "D" not in e3 or str(m("E3")).startswith("읽지") else ("맞음" if e3["D"] > 0 else "맞지 않음"),
               "V 사라집니다": NR if e3u is None or mmin is None or str(m("E3")).startswith("읽지") else ("맞음" if (m("E3") == MORE and e3u >= mmin) else "맞지 않음"),
               "R 남습니다": is_(m("E3"), SAME)},
        "E1": {"L 자기 자리에 기댐": NR if E1_mark == NR else ("맞음" if E1_mark == "C 가 더 국소" else "맞지 않음"),
               "V p_i 에 기댐": NR if not E1["read"] or "P_narrative (12.3)" not in E1["sets"].get("a420", {}) else ("맞음" if E1["sets"]["a420"]["P_narrative (12.3)"]["p_i 에 기댐"] else "맞지 않음"),
               "R 차이 없음": NR if E1_mark == NR else ("맞음" if E1_mark == SAME else "맞지 않음")},
        "E7": {"V 더 이어지고 OoD 에서 커짐": NR if E7_cont == NR or "OoD 차 (12.3 서술)" not in E7 else ("맞음" if (E7_cont == "예측대로" and E7["OoD 차 (12.3 서술)"]["OoD 에서 차가 커짐"]) else "맞지 않음")},
    }
    if E2["read"]:
        s42 = E2["sizes"]["4.2"]
        anypos = any((s42[v]["mean_D_p2"] or 0) > 0 for v in ("swap", "shuffle"))
        vanish = any(s42[v]["word"] == "더 옮긴다" and mmin is not None and s42[v]["mean_u_swapped"] is not None and s42[v]["mean_u_swapped"] >= mmin for v in ("swap", "shuffle"))
        small = all(s42[v]["word"] == SAME for v in ("swap", "shuffle"))
        paper["E2"] = {"L 줄어듭니다": "맞음" if anypos else "맞지 않음", "V 사라집니다": "맞음" if vanish else "맞지 않음", "R 변화가 적습니다": "맞음" if small else "맞지 않음"}
    else:
        paper["E2"] = {"L 줄어듭니다": NR, "V 사라집니다": NR, "R 변화가 적습니다": NR}
    note = None
    if verd["L"] == FALSE:
        opp = [e for e, c in preds["L"].items() if c == "반대"]
        if set(opp) <= {"E5", "E3"} and all(paper[e][{"E5": "L 이득", "E3": "L 줄어듭니다"}[e]] == "맞음" for e in opp):
            note = "Paper 의 L 로는 맞음"
    R["paper_table (12.2 서술)"] = {"cells": paper, "L note": note}

    # ---------------- predictions ----------------
    def known(r):
        return known_row(r)

    p = {}
    p["1"] = all(row_pass[r] for r in ("E3", "E4", "E5", "E6")) if all(known(r) for r in ("E3", "E4", "E5", "E6")) else NR
    for k, (r, want) in {"2": ("E3", MORE), "3": ("E6", LESS), "4": ("E4", LESS), "5": ("E5", SAME)}.items():
        mk = M42[r]
        p[k] = NR if (mk in (NR, None) or str(mk).startswith("읽지")) else mk == want
    p["6"] = NR if E1_mark == NR else E1_mark == "C 가 더 국소"
    p["7"] = NR if not (E7["read"] and ("cos_dq_p", "C", "a420") in meds) else meds[("cos_dq_p", "C", "a420")][0] >= 0.5
    p["8"], p["9"], p["10"] = verd["L"] == REMAIN, verd["V"] == REMAIN, verd["R"] == REMAIN
    p["11"] = all(verd[h] in (FALSE, UNDEC) for h in ("L", "V", "R"))
    p["12"] = NR if F1_unread else F1_mid4 == "속도 항이 크게 더한다"
    pm = F1.get("data", {}).get("parabola/test", {}).get("mark", NR) if F1["read"] else NR
    p["13"] = NR if (pm == NR or str(pm).startswith("읽지 않음")) else pm == "속도 항이 작다"
    p["14"] = row_pass["F2a"] if known("F2a") else NR
    p["15"] = row_pass["F2b"] if known("F2b") else NR
    p["16"] = verd["F"] == REMAIN
    r2 = "F2b" if row_pass["F2b"] else ("F2a" if row_pass["F2a"] else None)
    p["17"] = NR if r2 is None else M42[r2] == SAME
    p["18"] = row_pass["T1q1"] if known("T1q1") else NR
    p["19"] = row_pass["T1q8"] if known("T1q8") else NR
    p["20"] = row_pass["T1p8"] if known("T1p8") else NR
    p["21"] = NR if T1.get("T") in (NR, None) or T1.get("skipped") else (T1.get("passed") in (["T1p8", "T1q8"], ["T1p8"]))
    p["22"] = NR if T2_mark == NR else T2_mark == "C 가 더 맞다"
    p["23"] = verd["T"] == REMAIN
    p["24"] = row_pass["R1"] if known("R1") else NR
    p["25"] = NR if (M42["R1"] in (NR, None) or str(M42["R1"]).startswith("읽지")) else M42["R1"] == LESS
    p["26"] = NR if (P42["R1b vs R1"] in (NR, None) or str(P42["R1b vs R1"]).startswith("읽지")) else P42["R1b vs R1"] == "더 옮긴다"
    rc = [preds["R"]["R1 vs C"], preds["R"]["R1b vs E3"]]
    p["27"] = True if "반대" in rc else (NR if all(c == "세지 않음" for c in rc) else False)
    p["28"] = "recipe split 의 봉인 script 가 읽는다"
    p["34"] = NR if rinfo is None else (not lg_skipped)
    p["35"] = row_pass["LG"] if known_row("LG") else NR
    p["36"] = NR if verd.get("H-LG") in (NR, "판정 없음") else verd.get("H-LG") == REMAIN
    vals = comp["4.2"]["roll"]["values"]
    R["27.3 서술"] = {"Paper R1 < C (R1 이 C 보다 덜 옮긴다)": NR if p["25"] == NR else p["25"],
                     "2x2 u at 4.2 (alternative S)": {r: vals.get(r, {}).get("u") for r in ("E3", "R1b", "C", "R1")},
                     "G (g.json, copied)": E7.get("G (서술)") if E7.get("read") else None,
                     "marks": P42}
    if r2:
        p["17 row"] = r2
    R["predictions"] = p
    R["inputs_sha256"] = ins
    OUT.write_text(json.dumps(R, indent=1, ensure_ascii=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
