"""test of ma_report_tf.py with made counts and motion whose values are known (CPU, numpy; no result values). Coder1 2026-12-09."""
import json
import math
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ma_report_tf as S  # noqa: E402
import ma_report_v4 as M  # noqa: E402

FAILS, N = [], [0]


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-300:]})" if not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


RNG = np.random.default_rng(1)
ED = {a: 3000 * M.VALUE[a] + 500 + RNG.normal(0, 20, (12, 1)) + np.linspace(0, 54, 55)[None] * 2 * M.VALUE[a] for a in M.AMOUNTS}


def make(folder, row, ck, r, scale=1.0, move=None, g3=0.5, meta=None):
    z = {}
    ref = ED["a100"].mean(0)
    for a in M.AMOUNTS:
        trained = a in M.TRAINED[row.split("_")[1]]
        roll = (ED[a] if trained else ref + r * (ED[a] - ref)) * scale
        roll = roll.copy()
        roll[:, :4] = np.nan
        z[f"episodes/{a}"] = np.array([f"episode_{i:05d}.mp4" for i in range(12)])
        z[f"px/real/{a}"], z[f"px/encdec/{a}"] = ED[a], ED[a]
        z[f"px/roll/{a}"], z[f"px/one/{a}"] = roll, roll.copy()
        z[f"z1/{a}"], z[f"z1copy/{a}"] = np.full((12, 55), g3), np.ones((12, 55))
        z[f"edge/{a}"], z[f"clip/{a}"] = np.zeros((12, 55), bool), np.zeros((12, 55), bool)
        z[f"tokmse/{a}"] = np.full((12, 55), 0.25)
        if a != "a100":
            z[f"tokret/{a}"] = np.full(55, r)
        if move is not None:
            z[f"move/pred/{a}"], z[f"move/real/{a}"] = np.full((12, 55), move * 2.0), np.full((12, 55), 2.0)
    z["meta"] = np.array(json.dumps({"row": row, **(meta or {})}))
    os.makedirs(f"{folder}/eval", exist_ok=True)
    np.savez(f"{folder}/eval/{row}_e{ck}.npz", **z)


def rows(folder, spec):
    for row, kw in spec.items():
        for ck in ((14, 15) if row.startswith("DINOWM") else range(26, 31)):
            make(folder, row, ck, **kw)


BASE = {"PTC_single": dict(r=0.4), "PTC_multi": dict(r=0.6), "DINOWM_single": dict(r=0.3), "DINOWM_multi": dict(r=0.5)}
TMP = os.environ.get("TMPDIR") or None


def run(td, extra=(), out="rep"):
    S.main(["--runs", f"{td}/run", "--out", f"{td}/{out}", *extra])
    return json.load(open(f"{td}/{out}/values.json")), Path(td, out, "tables.md").read_text()


def stops(f):
    try:
        f()
        return False
    except SystemExit:
        return True


with tempfile.TemporaryDirectory(dir=TMP) as td:
    # TF draws 4 % large in range (b > 0, larger than PT-C's 0), moves little (m 0.3); keeps more than PT-C
    rows(f"{td}/run", {**BASE, "PTCTF_single": dict(r=0.7, scale=1.04, move=0.3), "PTCTF_multi": dict(r=0.9, scale=1.04, move=0.3)})
    v, text = run(td)
    c = v["comparisons"]["H-TF-sand (single)"]["W1"]["a200"]
    check("D of TF - PT-C with the in-range scale, mark more", c["mark"] == M.MORE and c["value"] > 0.2, c)
    check("both notes on an H-TF-sand mark of more", c["notes"] == [S.NOTE_B, S.NOTE_M] and v["verdicts"]["H-TF-sand (single)"] == f"참; {S.NOTE_B}; {S.NOTE_M}", (c["notes"], v["verdicts"]))
    check("no note on H-width-TF", v["verdicts"]["H-width-TF"] == "참" and v["comparisons"]["H-width-TF"]["W1"]["a200"]["notes"] == [], v["verdicts"])
    b = v["b"]["PTCTF_multi"]
    check("b = ln 1.04 on every training amount and window; PT-C's 0", all(abs(b[a][w] - math.log(1.04)) < 1e-12 for a in ("a075", "a100", "a150") for w in M.WINDOWS)
          and abs(v["b"]["PTC_multi"]["a100"]["W1"]) < 1e-12 and list(v["b"]["PTC_single"]) == ["a100"], b["a100"])
    check("m only for the rows whose files hold it", set(v["m"]) == {"PTCTF_single", "PTCTF_multi"} and abs(v["m"]["PTCTF_multi"]["a200"]["W3"] - 0.3) < 1e-12)
    com = M.common(M.load(f"{td}/run")[0])
    d = com["a200"][2].mean(0) - com["a100"][2].mean(0)
    want = np.mean(d[3] / d[4:13])
    copy = v["copy"]["W1"]["a200"]
    check("copy: R from Enc-Dec at frame 3, e from the same", abs(copy["R"]["value"] - want) < 1e-9 and abs(copy["e"] - np.mean(np.abs(np.log(com["a200"][2].mean(0)[3]
          / com["a200"][2].mean(0)[4:13])))) < 1e-9, (copy, want))
    one = M.build(M.load(f"{td}/run")[0])
    check("the other rows' values and ma_report_v4's verdicts are unchanged", v["R"]["W1"]["PTC_multi"] == one["R"]["W1"]["PTC_multi"] and v["verdicts_one_seed"] == one["verdicts"]
          and list(M.VERDICTS) == ["H-width (DINO-WM)", "H-width (PT-C)", "H-model"] and set(M.NEED) == {"PTC", "DINOWM"}, (v["verdicts_one_seed"], one["verdicts"]))
    check("gate of a TF row counts 4 of 5", v["gate"]["PTCTF_multi"]["expected"] == 5 and v["gate"]["PTCTF_multi"]["passes"])
    check("same draws: D interval as computed from the draws", (lambda W, s: M.interval(M.retention(M.load(f"{td}/run")[0]["PTC_single"], com, "a200", s, W)[0] * 0 +
          M.retention(S.load(f"{td}/run")[0]["PTCTF_single"], com, "a200", s, W)[0] - M.retention(M.load(f"{td}/run")[0]["PTC_single"], com, "a200", s, W)[0])["lo"])
          (M.weights_pair(12, 12), list(M.WINDOWS["W1"])) == c["lo"])
    check("tables: verdict lines, b, m, copy, comparisons", all(s in text for s in ("H-TF-sand (multi):", "## b:", "## m:", "copy of frame 3", "PT-C-TF vs DINO-WM (multi)")))
    check("never overwritten", stops(lambda: run(td)))

with tempfile.TemporaryDirectory(dir=TMP) as td:
    # TF keeps more but draws small in range and moves enough: no note
    rows(f"{td}/run", {**BASE, "PTCTF_single": dict(r=0.7, scale=0.97, move=0.8), "PTCTF_multi": dict(r=0.6, scale=1.0, move=0.8, g3=0.9)})
    v, _ = run(td)
    check("no note: b not positive and m above 0.5", v["verdicts"]["H-TF-sand (single)"] == "참", v["verdicts"])
    check("a TF row that fails its gate is not read", v["verdicts"]["H-TF-sand (multi)"].startswith("읽지 않음 (PTCTF_multi 의 gate")
          and v["verdicts"]["H-width-TF"].startswith("읽지 않음"), v["verdicts"])
    mdir = f"{td}/motion"
    rows(mdir, {"PTC_multi": dict(r=0.6, move=0.9), "PTC_single": dict(r=0.4004, move=0.7), "PTCTF_multi": dict(r=0.0, move=0.1), "DINOWM_multi": dict(r=0.0, move=0.2)})
    v2, text2 = run(td, extra=["--motion_runs", mdir], out="rep2")
    check("--motion_runs adds m of the two PT-C rows only; the verdict files' values stay", abs(v2["m"]["PTC_multi"]["a100"]["W1"] - 0.9) < 1e-12
          and abs(v2["m"]["PTC_single"]["a200"]["W2"] - 0.7) < 1e-12 and abs(v2["m"]["PTCTF_multi"]["a100"]["W1"] - 0.8) < 1e-12 and "DINOWM_multi" not in v2["m"]
          and v2["R"] == v["R"] and v2["verdicts"] == v["verdicts"], v2["m"].keys())
    c = v2["motion_check"]
    x = c["per_row"]["PTC_single"]["W1"]["a200"]
    check("second run's R beside the verdict files' R, within a relative 1e-3", abs(x["rel"] - 0.001) < 1e-6 or x["rel"] <= 0.001001, x)
    check("the flag follows the largest difference", c["within_1e-3"] == (c["max_rel"] <= 1e-3) and c["per_row"]["PTC_multi"]["W3"]["a200"]["rel"] == 0.0
          and "Second run of the PT-C rows" in text2, c["max_rel"])
    rows(f"{td}/motion2", {"PTC_single": dict(r=0.5, move=0.7)})
    v3, _ = run(td, extra=["--motion_runs", f"{td}/motion2"], out="rep3")
    check("a second run with another R reads not within", v3["motion_check"]["within_1e-3"] is False and v3["motion_check"]["max_rel"] > 0.2, v3["motion_check"]["max_rel"])
    os.remove(f"{td}/motion2/eval/PTC_single_e30.npz")
    check("a second run without all checkpoints stops", stops(lambda: run(td, extra=["--motion_runs", f"{td}/motion2"], out="rep4")))

with tempfile.TemporaryDirectory(dir=TMP) as td:
    rows(f"{td}/run", {**BASE, "PTCTF_single": dict(r=0.7)})
    v, _ = run(td)
    check("one TF row missing: its comparisons not read; no m -> said so", "PTCTF_multi 없음" in v["verdicts"]["H-TF-sand (multi)"] and "m 없음" in v["verdicts"]["H-TF-sand (single)"], v["verdicts"])
with tempfile.TemporaryDirectory(dir=TMP) as td:
    rows(f"{td}/run", BASE)
    check("without a PTCTF file the report stops", stops(lambda: run(td)))
    rows(f"{td}/run", {"PTCTF_single": dict(r=0.7, meta={"seed": 1})})
    check("a seed-1 file stops", stops(lambda: run(td)))
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
raise SystemExit(1 if FAILS else 0)
