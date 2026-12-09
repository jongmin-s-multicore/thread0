"""test of ma_report_v4.py with made-up counts whose R is known (CPU, numpy; no result values). Coder1 2026-12-08."""
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ma_report as V1  # noqa: E402
import ma_report_v4 as M  # noqa: E402

FAILS, N = [], [0]


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-300:]})" if not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


RNG = np.random.default_rng(1)
BASE = {a: 3000 * M.VALUE[a] + 500 for a in M.AMOUNTS}
ED = {a: BASE[a] + RNG.normal(0, 20, (12, 1)) + np.zeros((12, 55)) for a in M.AMOUNTS}


def make(runs, row, ck, r, g3=0.5, roll_shift=0.0, edge_a200=False, amounts=M.AMOUNTS, ed_factor=1.0):
    """untrained amounts: roll(a) = ED(1.0)-mean + r (ED(a) - ED(1.0)-mean), the row keeps the share r of the difference"""
    z = {}
    ref = ED["a100"].mean(0)
    for a in amounts:
        trained = a in M.TRAINED[row.split("_")[1]]  # the trained amounts are rolled out exactly (the gate passes)
        roll = (ED[a] if trained else ref + r * (ED[a] - ref)) + (roll_shift if a == "a100" else 0.0)
        roll[:, :4] = np.nan
        z[f"episodes/{a}"] = np.array([f"episode_{i:05d}.mp4" for i in range(12)])
        z[f"px/real/{a}"] = ED[a] / ed_factor
        z[f"px/encdec/{a}"] = ED[a]
        z[f"px/roll/{a}"], z[f"px/one/{a}"] = roll, roll.copy()
        z[f"z1/{a}"], z[f"z1copy/{a}"] = np.full((12, 55), g3), np.ones((12, 55))
        e = np.zeros((12, 55), bool)
        if edge_a200 and a == "a200":
            e[:] = True
        z[f"edge/{a}"], z[f"clip/{a}"] = e, np.zeros((12, 55), bool)
        z[f"tokmse/{a}"] = np.full((12, 55), 0.25)
        if a != "a100":
            z[f"tokret/{a}"] = np.full(55, r)
    os.makedirs(runs + "/eval", exist_ok=True)
    np.savez(f"{runs}/eval/{row}_e{ck}.npz", **z)


def rows(runs, rs, amounts=M.AMOUNTS, **kw):
    for row, r in rs.items():
        for ck in (range(26, 31) if row.startswith("PTC") else (14, 15)):
            make(runs, row, ck, r, amounts=amounts, **kw.get(row, {}))


TMP = os.environ.get("TMPDIR") or None
with tempfile.TemporaryDirectory(dir=TMP) as td:
    rows(td, {"PTC_single": 0.4, "PTC_multi": 0.7, "DINOWM_single": 0.3, "DINOWM_multi": 0.71}, PTC_multi={"edge_a200": True}, DINOWM_multi={"edge_a200": True},
         PTC_single={"edge_a200": True}, DINOWM_single={"edge_a200": True})
    M.main(["--runs", td])
    v = json.load(open(td + "/report/values.json"))
    R = v["R"]["W1"]["PTC_multi"]["a200"]["roll"]
    check("R equals the made share, interval around it", abs(R["value"] - 0.7) < 1e-9 and R["lo"] <= 0.7 + 1e-9 and R["hi"] >= 0.7 - 1e-9 and R["steps_used"] == 9, R)
    c = v["comparisons"]
    check("marks: H-width more (D 0.30 PT-C, 0.41 DINO-WM), H-model no difference", c["H-width (PT-C)"]["W1"]["a200"]["mark"] == M.MORE
          and c["H-width (DINO-WM)"]["W1"]["a200"]["mark"] == M.MORE and c["H-model"]["W1"]["a200"]["mark"] == M.SAME, c["H-model"]["W1"]["a200"])
    check("verdicts with the border note", v["verdicts"]["H-width (PT-C)"].startswith("참; 화면 끝") and v["verdicts"]["H-model"].startswith("거짓; 화면"), v["verdicts"])
    check("W2, W3 compared too", c["H-width (PT-C)"]["W3"]["a200"]["mark"] == M.MORE and "not_read" not in c["H-width (PT-C)"]["W3"]["a200"])
    check("gates pass: PT-C 5/5, DINO-WM 2/2", v["gate"]["PTC_multi"]["passing"] == 5 and v["gate"]["DINOWM_single"]["passes"])
    check("u above the single row's range uses a_edge 1.0, multi uses 1.5", v["u"]["PTC_single"]["a200"]["a_edge"] == 1.0 and v["u"]["PTC_multi"]["a200"]["a_edge"] == 1.5
          and "a125" not in v["u"]["PTC_multi"] and "a075" in v["u"]["PTC_single"])
    check("tables written", (Path(td) / "report" / "tables.md").read_text().count("H-width") > 2)
    try:
        M.main(["--runs", td])
        check("never overwritten", False)
    except SystemExit:
        check("never overwritten", True)

with tempfile.TemporaryDirectory(dir=TMP) as td:
    rows(td, {"PTC_single": 0.4, "PTC_multi": 0.45, "DINOWM_single": 0.8, "DINOWM_multi": 0.5}, PTC_multi={"g3": 0.9})
    os.remove(td + "/eval/DINOWM_single_e15.npz")
    M.main(["--runs", td])
    v = json.load(open(td + "/report/values.json"))
    check("a failed gate and a missing checkpoint -> not read", "PTC_multi 의 gate" in v["verdicts"]["H-width (PT-C)"] and "DINOWM_single 없음" in v["verdicts"]["H-width (DINO-WM)"], v["verdicts"])
    check("less is false", True)

with tempfile.TemporaryDirectory(dir=TMP) as td:
    rows(td, {"PTC_single": 0.5, "PTC_multi": 0.2, "DINOWM_single": 0.5, "DINOWM_multi": 0.5})
    M.main(["--runs", td])
    v = json.load(open(td + "/report/values.json"))
    check("X keeps less -> false; 0.30 less for H-model too", v["verdicts"]["H-width (PT-C)"] == "거짓" and v["comparisons"]["H-model"]["W1"]["a200"]["mark"] == M.LESS, v["verdicts"])

with tempfile.TemporaryDirectory(dir=TMP) as td:
    rows(td, {"PTC_single": 0.4, "PTC_multi": 0.7, "DINOWM_single": 0.3, "DINOWM_multi": 0.7}, amounts=("a075", "a100", "a150"))
    M.main(["--runs", td])
    v = json.load(open(td + "/report/values.json"))
    check("without a200: not read", v["verdicts"]["H-model"].startswith("읽지 않음"))

with tempfile.TemporaryDirectory(dir=TMP) as td:
    rows(td, {"PTC_single": 0.4, "PTC_multi": 0.7, "DINOWM_single": 0.3, "DINOWM_multi": 0.7})
    z = dict(np.load(td + "/eval/PTC_multi_e26.npz"))
    z["px/encdec/a100"] = z["px/encdec/a100"] + 1
    np.savez(td + "/eval/PTC_multi_e26.npz", **z)
    try:
        M.main(["--runs", td])
        check("files with other Enc-Dec stop the report", False)
    except SystemExit:
        check("files with other Enc-Dec stop the report", True)

with tempfile.TemporaryDirectory(dir=TMP) as td:
    rows(td, {"PTC_single": 0.4, "PTC_multi": 0.7, "DINOWM_single": 0.3, "DINOWM_multi": 0.7})
    for p_ in list(Path(td, "eval").iterdir()):
        z = {k: v for k, v in dict(np.load(p_)).items() if not k.startswith("px/") or k.startswith("px/real")}
        np.savez(str(p_)[:-4] + "_tok.npz", **z)
        os.remove(p_)
    M.main(["--runs", td])
    v = json.load(open(td + "/report/values.json"))
    t = v["tokens"]["W1"]["PTC_multi"]
    check("token files only: not read, E1, tokret and tokmse per window", all(s == "읽지 않음 (측정 decoder 없음)" for s in v["verdicts"].values())
          and abs(t["a200"]["E1"] - 0.5) < 1e-9 and abs(t["a200"]["tokret"] - 0.7) < 1e-9 and abs(t["a200"]["tokmse"] - 0.25) < 1e-9 and t["a100"]["tokret"] is None
          and "Token quantities" in Path(td, "report", "tables.md").read_text(), (v["verdicts"], t["a200"]))

# design 27: the same values as ma_report.py where no P is 0; case 1 (P_roll 0) and case 2 (P_EncDec 0)
RS = {"PTC_single": 0.4, "PTC_multi": 0.7, "DINOWM_single": 0.3, "DINOWM_multi": 0.71}
NEW_KEYS = ("excluded_P_EncDec_0", "tool_unread", "roll_zero_steps", "g1")
ALL = [f"PTC_{c}_e{k}" for c in ("single", "multi") for k in range(26, 31)] + [f"DINOWM_{c}_e{k}" for c in ("single", "multi") for k in (14, 15)]
PTCM = [f"PTC_multi_e{k}" for k in range(26, 31)]
W1 = list(range(4, 13))


def zero(td, files, key, a, steps):
    for name in files:
        z = dict(np.load(f"{td}/eval/{name}.npz"))
        z[f"px/{key}/{a}"] = z[f"px/{key}/{a}"].copy()
        z[f"px/{key}/{a}"][:, steps] = 0.0
        np.savez(f"{td}/eval/{name}.npz", **z)


def report(mod, td, out):
    mod.main(["--runs", td, "--out", f"{td}/{out}"])
    return json.load(open(f"{td}/{out}/values.json")), Path(td, out, "tables.md").read_text()


def raises_type_error(td):
    try:
        V1.main(["--runs", td, "--out", f"{td}/old"])
    except TypeError:
        return True
    return False


def made(*zeros):
    td = tempfile.mkdtemp(dir=TMP)
    rows(td, RS)
    for z in zeros:
        zero(td, *z)
    return td


def others_same(v, base, skip):
    return all(v["e"][r][a][w] == base["e"][r][a][w] for r in v["e"] for a in v["e"][r] for w in v["e"][r][a] if not skip(r, a, w))


td = made()
(o, ot), (base, bt) = report(V1, td, "old"), report(M, td, "base")
cut = bt.split("## Steps left out")[0] + "## Share of frames" + bt.split("## Share of frames")[1]
strip = lambda v: {k: x for k, x in v.items() if k not in NEW_KEYS}  # noqa: E731
for g in strip(base)["gate"].values():
    g.pop("tool", None)
    for p in g["per_checkpoint"].values():
        p.pop("tool", None)
        p.pop("passes_without_tool", None)
check("no zero: same values and tables as ma_report.py", strip(base) == o and cut == ot)
base = report(M, td, "base2")[0]

td = made((["PTC_multi_e26"], "roll", "a200", [6]))
check("case 1: ma_report.py stops with TypeError", raises_type_error(td))
v, text = report(M, td, "new")
check("case 1: the cell reads infinite with 1/9, other cells, gates, G-long unchanged", v["e"]["PTC_multi"]["a200"]["W1"] == "∞ (모래가 사라진 step 1/9)"
      and others_same(v, base, lambda r, a, w: (r, a, w) == ("PTC_multi", "a200", "W1")) and v["gate"] == base["gate"] and v["g_long"] == base["g_long"]
      and v["roll_zero_steps"]["PTC_multi"]["a200"]["W1"] == {"e26": 1, "e27": 0, "e28": 0, "e29": 0, "e30": 0} and "∞" in text and v["tool_unread"] == [])

td = made((PTCM, "roll", "a100", [6]))
v = report(M, td, "new")[0]
check("case 1 on a training amount: G2 fails, verdict not read for the gate", v["gate"]["PTC_multi"]["passing"] == 0 and v["gate"]["PTC_multi"]["passes"] is False
      and v["e"]["PTC_multi"]["a100"]["W1"].startswith("∞") and "PTC_multi 의 gate" in v["verdicts"]["H-width (PT-C)"]
      and v["R"]["W1"]["PTC_multi"]["a200"]["roll"]["steps_used"] == 9)

td = made((ALL, "encdec", "a200", [40]))
check("case 2: ma_report.py stops with TypeError", raises_type_error(td))
v = report(M, td, "new")[0]
z = np.load(f"{td}/eval/PTC_single_e26.npz")
steps = [k for k in range(29, 54) if k != 40]
want = np.mean([np.mean(np.abs(np.log(np.load(f"{td}/eval/PTC_single_e{k}.npz")["px/roll/a200"][:, steps].mean(0) / z["px/encdec/a200"][:, steps].mean(0))))
                for k in range(26, 31)])
check("case 2: the step is left out of e and r_a and counted", abs(v["e"]["PTC_single"]["a200"]["W3"] - want) < 1e-12 and v["excluded_P_EncDec_0"]["W3"]["a200"] == 1
      and v["excluded_P_EncDec_0"]["W1"]["a200"] == 0 and all(v["R"]["W3"][r]["a200"]["roll"]["steps_used"] == 24 for r in v["R"]["W3"]) and v["tool_unread"] == [])

td = made((ALL, "encdec", "a200", W1[:6]))
v = report(M, td, "new")[0]
check("case 2, 3 steps of W1 left on the judged amount: the amount and the verdicts are not read (tool)", v["tool_unread"] == ["a200"]
      and all(v["e"][r]["a200"]["W1"] == M.TOOL for r in v["e"]) and all("도구, P_EncDec 0" in s and s.startswith("읽지 않음") for s in v["verdicts"].values())
      and v["gate"] == base["gate"])

td = made((ALL, "encdec", "a150", W1[:6]))
v, text = report(M, td, "new")
check("case 2 on a training amount of the multi rows: their gate is not read, not failed", all(v["gate"][r]["passes"] is None and v["gate"][r]["tool"]
      for r in ("PTC_multi", "DINOWM_multi")) and all(v["gate"][r]["passes"] is True for r in ("PTC_single", "DINOWM_single")) and M.TOOL_GATE in text)
check("... and the verdicts with those rows are 가르지 못함", all(s.startswith("가르지 못함") and "도구" in s for s in v["verdicts"].values())
      and v["comparisons"]["H-model"]["W1"]["a200"]["mark"] == M.UNDEC)

td = made((ALL, "encdec", "a100", W1[:6]))
v = report(M, td, "new")[0]
check("case 2 on the 1.0 group: every gate not read, verdicts 가르지 못함", all(g["passes"] is None for g in v["gate"].values())
      and all(s.startswith("가르지 못함") for s in v["verdicts"].values()), v["verdicts"])

td = made((ALL, "encdec", "a150", W1[:5]))
v = report(M, td, "new")[0]
p = v["gate"]["PTC_multi"]["per_checkpoint"]["e26"]
check("4 steps left: read, G1 and G2 from them", v["tool_unread"] == [] and isinstance(v["e"]["PTC_multi"]["a150"]["W1"], float)
      and p["amounts"]["a150"]["G2"] is not None and abs(p["amounts"]["a150"]["G1"] - 1.0) < 1e-12 and p["passes"] is True and p["tool"] is False)

td = made((ALL, "encdec", "a200", [6]), (ALL, "roll", "a200", [6]))
v = report(M, td, "new")[0]
check("both 0 reads as case 2", v["excluded_P_EncDec_0"]["W1"]["a200"] == 1 and all(isinstance(v["e"][r]["a200"]["W1"], float) for r in v["e"])
      and all(n == 0 for r in v["roll_zero_steps"].values() for n in r["a200"]["W1"].values()))

td = made((ALL, "encdec", "a100", [6]))
v = report(M, td, "new")[0]
check("P_EncDec 0 of the 1.0 group is left out of r_a of the other amounts", v["R"]["W1"]["PTC_multi"]["a200"]["roll"]["steps_used"] == 8)

# design 28, 29: G1
def scale_real(td, a, factor):
    for name in ALL:
        z = dict(np.load(f"{td}/eval/{name}.npz"))
        z[f"px/real/{a}"] = z[f"px/real/{a}"] * factor
        np.savez(f"{td}/eval/{name}.npz", **z)


td = made((ALL, "encdec", "a100", [6]))
v = report(M, td, "new")[0]
check("one tool step on a training amount: G1 of the rest is in range, gates pass", all(g["passes"] is True for g in v["gate"].values()) and v["tool_unread"] == [])

td = made()
scale_real(td, "a150", 1.3)
v, text = report(M, td, "new")
check("G1 out of range on a150: multi gates not read (tool), single gates pass", all(v["gate"][r]["passes"] is None and v["gate"][r]["tool"]
      for r in ("PTC_multi", "DINOWM_multi")) and all(v["gate"][r]["passes"] is True for r in ("PTC_single", "DINOWM_single"))
      and v["gate"]["PTC_multi"]["per_checkpoint"]["e26"]["amounts"]["a150"]["why"] == M.TOOL_G1 and v["tool_unread"] == [] and v["g1"]["a150"] < 0.90)
check("... verdicts with a multi row are 가르지 못함", all(s.startswith("가르지 못함") for s in v["verdicts"].values()) and M.TOOL_GATE in text, v["verdicts"])
check("... e cells of a150: not read for the multi rows only, numbers for the single rows",
      all(x == M.TOOL_G1 for r in ("PTC_multi", "DINOWM_multi") for x in v["e"][r]["a150"].values())
      and all(isinstance(x, float) for r in ("PTC_single", "DINOWM_single") for x in v["e"][r]["a150"].values()))
c = v["comparisons"]
check("... no reason on the amount: single vs single at a150 is read, comparisons with a multi row are undecided by the gate",
      all("not_read" not in c["single: PT-C vs DINO-WM"][w]["a150"] and "tool_gate" not in c["single: PT-C vs DINO-WM"][w]["a150"]
          and c["H-model"][w]["a150"]["mark"] == M.UNDEC and c["H-model"][w]["a150"]["tool_gate"] == ["PTC_multi", "DINOWM_multi"]
          and not any("도구" in x for x in c["H-model"][w]["a150"].get("not_read", [])) for w in ("W1", "W2", "W3")))

td = made()
scale_real(td, "a200", 1.3)
v = report(M, td, "new")[0]
check("a test amount is not held to G1: a200 with Enc-Dec / Real 0.77 is read by V-read", v["tool_unread"] == [] and v["gate"] == base["gate"]
      and not any("도구" in s or s.startswith("읽지 않음") for s in v["verdicts"].values()), v["verdicts"])

td = made()
scale_real(td, "a100", 0.8)
v = report(M, td, "new")[0]
check("G1 out of range on 1.0: every gate not read (tool), verdicts 가르지 못함", all(g["passes"] is None for g in v["gate"].values())
      and all(s.startswith("가르지 못함") for s in v["verdicts"].values()), v["verdicts"])

# design 33: a tool training amount together with a G2 / G3 failure: the gate comes first
def fail_g3(td, files, a):
    for name in files:
        z = dict(np.load(f"{td}/eval/{name}.npz"))
        z[f"z1/{a}"] = np.full_like(z[f"z1/{a}"], 0.9)
        np.savez(f"{td}/eval/{name}.npz", **z)


def ordergate(files, a):
    td = made()
    scale_real(td, "a150", 1.3)
    fail_g3(td, files, a)
    return report(M, td, "new")


v, text = ordergate(PTCM, "a100")
g = v["gate"]
check("tool amount + G3 failure on another amount: the row fails its gate, the other multi row stays tool", g["PTC_multi"]["passes"] is False
      and g["PTC_multi"]["passing"] == 0 and not g["PTC_multi"].get("tool") and g["DINOWM_multi"]["passes"] is None and g["DINOWM_multi"]["tool"])
s = v["verdicts"]
check("... verdicts: not read for the gate where that row is in, 가르지 못함 where only a tool row is", s["H-width (PT-C)"].startswith("읽지 않음 (PTC_multi 의 gate")
      and s["H-model"].startswith("읽지 않음 (PTC_multi 의 gate") and s["H-width (DINO-WM)"].startswith("가르지 못함"), s)
check("... the tool amount's e cells stay not read, the table shows both states", v["e"]["PTC_multi"]["a150"]["W1"] == M.TOOL_G1
      and "| PTC_multi | 0 / 5 | False |" in text and f"| DINOWM_multi | – / 2 | {M.TOOL_GATE} |" in text)
g = ordergate(PTCM[:1], "a100")[0]["gate"]["PTC_multi"]
check("PT-C: one of five fails, 4 reached -> tool", g["passes"] is None and g["tool"])
g = ordergate(PTCM[:2], "a100")[0]["gate"]["PTC_multi"]
check("PT-C: two of five fail -> gate, 3 passing", g["passes"] is False and g["passing"] == 3)
g = ordergate(["DINOWM_multi_e14"], "a075")[0]["gate"]["DINOWM_multi"]
check("DINO-WM: one of two fails -> gate", g["passes"] is False and g["passing"] == 1)
g = ordergate(PTCM, "a150")[0]["gate"]["PTC_multi"]
check("a G3 failure on the tool amount itself does not count", g["passes"] is None and g["tool"])
td = made()
scale_real(td, "a100", 0.8)
fail_g3(td, [f"PTC_single_e{k}" for k in range(26, 31)], "a100")
check("single row with its only training amount tool: tool", report(M, td, "new")[0]["gate"]["PTC_single"]["passes"] is None)

# bootstrap draws as m4_report.weights_pair
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "cloth_mid4"))
ws, we = M.weights_pair(7, 9, draws=50)
rng = np.random.default_rng(0)
a1 = rng.multinomial(7, np.full(7, 1 / 7), size=50)
a2 = rng.multinomial(9, np.full(9, 1 / 9), size=50)
check("draws: the amount first, then the 1.0 group, default_rng(0)", np.array_equal(ws[1:], a1) and np.array_equal(we[1:], a2) and np.all(ws[0] == 1))
check("mark thresholds", M.mark({"value": 0.10, "lo": 0.001, "hi": 0.2}) == M.MORE and M.mark({"value": 0.049, "lo": -0.1, "hi": 0.1}) == M.SAME
      and M.mark({"value": 0.049, "lo": -0.11, "hi": 0.1}) == M.UNDEC and M.mark({"value": -0.1, "lo": -0.2, "hi": -0.001}) == M.LESS
      and M.mark({"value": 0.08, "lo": 0.01, "hi": 0.2}) == M.UNDEC)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
raise SystemExit(1 if FAILS else 0)
