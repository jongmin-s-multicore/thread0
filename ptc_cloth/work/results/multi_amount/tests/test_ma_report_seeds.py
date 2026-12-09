"""test of ma_report_seeds.py with made-up counts whose R is known (CPU, numpy; no result values). Coder1 2026-12-09."""
import json
import os
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ma_report_seeds as S  # noqa: E402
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


def make(folder, env, seed, row, ck, r, g3=0.5, gone=False):
    z = {}
    ref = ED["a100"].mean(0)
    for a in M.AMOUNTS:
        trained = a in M.TRAINED[row.split("_")[1]]
        roll = ED[a] if trained else ref + r * (ED[a] - ref)
        roll = roll.copy()
        roll[:, :4] = np.nan
        if gone and a == "a200":
            roll[:, 4:] = 0.0
        z[f"episodes/{a}"] = np.array([f"episode_{i:05d}.mp4" for i in range(12)])
        z[f"px/real/{a}"], z[f"px/encdec/{a}"] = ED[a], ED[a]
        z[f"px/roll/{a}"], z[f"px/one/{a}"] = roll, roll.copy()
        z[f"z1/{a}"], z[f"z1copy/{a}"] = np.full((12, 55), g3), np.ones((12, 55))
        z[f"edge/{a}"], z[f"clip/{a}"] = np.zeros((12, 55), bool), np.full((12, 55), 0.25)
        z[f"tokmse/{a}"] = np.full((12, 55), 0.25 + seed)
        if a != "a100":
            z[f"tokret/{a}"] = np.full(55, r)
    meta = {"row": row, **({"seed": seed} if seed else {}), **({"env": env} if env != "sand" else {})}
    z["meta"] = np.array(json.dumps(meta))
    os.makedirs(f"{folder}/eval", exist_ok=True)
    np.savez(f"{folder}/eval/{row}_e{ck}.npz", **z)


def seed_folder(folder, env, seed, rs, **kw):
    for row, r in rs.items():
        for ck in (range(26, 31) if row.startswith("PTC") else (14, 15)):
            make(folder, env, seed, row, ck, r, **kw.get(row, {}))


R0 = {"PTC_single": 0.30, "PTC_multi": 0.60, "DINOWM_single": 0.20, "DINOWM_multi": 0.50}
R1 = {"PTC_single": 0.40, "PTC_multi": 0.80, "DINOWM_single": 0.30, "DINOWM_multi": 0.40}
TMP = os.environ.get("TMPDIR") or None
WORDS = re.compile(r"keeps more|keeps less|no difference|undecided|참|거짓|가르지|Verdict")


def run(td, env="sand", seed1=True, extra=(), out="rep"):
    S.main(["--env", env, "--seed0", f"{td}/s0", "--out", f"{td}/{out}", *(["--seed1", f"{td}/s1"] if seed1 else []), *extra])
    return json.load(open(f"{td}/{out}/values.json")), Path(td, out, "tables.md").read_text()


def stops(f):
    try:
        f()
        return False
    except SystemExit:
        return True


with tempfile.TemporaryDirectory(dir=TMP) as td:
    seed_folder(f"{td}/s0", "sand", 0, R0)
    seed_folder(f"{td}/s1", "sand", 1, R1)
    v, text = run(td)
    m = v["rows"]["W1"]["PTC_multi"]["a200"]["roll"]
    check("row value = mean of the two seeds, seed values beside it", abs(m["value"] - 0.7) < 1e-9 and m["seeds_used"] == [0, 1] and abs(m["per_seed"]["0"] - 0.6) < 1e-9
          and abs(m["per_seed"]["1"] - 0.8) < 1e-9 and m["lo"] <= 0.7 + 1e-9 <= m["hi"] + 2e-9, m)
    c = v["comparisons"]["H-model"]["W1"]["a200"]
    check("D = difference of the means; same-seed differences", abs(c["value"] - 0.25) < 1e-9 and abs(c["same_seed"]["0"] - 0.1) < 1e-9 and abs(c["same_seed"]["1"] - 0.4) < 1e-9
          and c["not_read"] == [], c)
    # the same bootstrap draws as the one-seed report, averaged draw by draw
    f0, f1 = M.load(f"{td}/s0")[0], M.load(f"{td}/s1")[0]
    com = M.common(f0)
    W = M.weights_pair(12, 12)
    steps = list(M.WINDOWS["W1"])
    want = M.interval(np.mean([M.retention(f["PTC_multi"], com, "a200", steps, W)[0] for f in (f0, f1)], 0)
                      - np.mean([M.retention(f["DINOWM_multi"], com, "a200", steps, W)[0] for f in (f0, f1)], 0))
    check("interval from the draw-by-draw seed means", want["lo"] == c["lo"] and want["hi"] == c["hi"], (want, c["lo"], c["hi"]))
    check("no mark and no verdict anywhere", not WORDS.search(text) and not WORDS.search(json.dumps(v, ensure_ascii=False)) and "verdicts" not in v["per_seed"]["0"]
          and "comparisons" not in v["per_seed"]["0"], WORDS.findall(text)[:5])
    t = v["tokens"]["W2"]["PTC_multi"]["a200"]["tokmse"]
    check("token quantities per seed and mean", t["per_seed"] == {"0": 0.25, "1": 1.25} and abs(t["mean"] - 0.75) < 1e-9, t)
    check("tables written with title and per-seed cells", text.startswith("# sand_sim: multi-amount, seeds 0, 1") and "s0 0.600, s1 0.800" in text)
    check("never overwritten", stops(lambda: run(td)))
    one, otext = run(td, seed1=False, out="one")
    check("one seed: its own value, equal to ma_report_v4's R", one["seeds"] == [0] and one["rows"]["W1"]["PTC_multi"]["a200"]["roll"]["value"]
          == M.build(f0)["R"]["W1"]["PTC_multi"]["a200"]["roll"]["value"])
    check("seed folders swapped stop (meta seed)", stops(lambda: S.main(["--env", "sand", "--seed0", f"{td}/s1", "--seed1", f"{td}/s0", "--out", f"{td}/x"])))
    check("sand files read as water stop (meta env)", stops(lambda: run(td, env="water", out="x")))
    z = dict(np.load(f"{td}/s1/eval/PTC_multi_e26.npz"))
    z["px/encdec/a200"] = z["px/encdec/a200"] + 1
    np.savez(f"{td}/s1/eval/PTC_multi_e26.npz", **z)
    check("another decoder's counts between seeds stop", stops(lambda: run(td, out="x")))

with tempfile.TemporaryDirectory(dir=TMP) as td:
    seed_folder(f"{td}/s0", "sand", 0, R0)
    seed_folder(f"{td}/s1", "sand", 1, R1, PTC_multi={"g3": 0.9})
    v, text = run(td)
    m = v["rows"]["W1"]["PTC_multi"]["a200"]["roll"]
    c = v["comparisons"]["H-width (PT-C)"]["W1"]["a200"]
    check("a seed that fails its gate is left out of the mean, still shown", m["seeds_used"] == [0] and m["left_out"] == {"1": "gate"} and abs(m["value"] - 0.6) < 1e-9
          and abs(m["per_seed"]["1"] - 0.8) < 1e-9 and c["X_used"] == [0] and c["Y_used"] == [0, 1] and list(c["same_seed"]) == ["0"]
          and abs(c["value"] - 0.25) < 1e-9 and "s1 0.800 (뺌)" in text, (m, c))
    check("gate table per seed", "| PTC_multi | 5 / 5 passes | 0 / 5 fails |" in text, text[:900])

with tempfile.TemporaryDirectory(dir=TMP) as td:
    seed_folder(f"{td}/s0", "water", 0, R0, PTC_single={"gone": True})
    seed_folder(f"{td}/s1", "water", 1, R1, DINOWM_multi={"g3": 0.9})
    seed_folder(f"{td}/s0b", "water", 0, {"DINOWM_multi": 0.5}, DINOWM_multi={"g3": 0.9})
    for p in Path(td, "s0b", "eval").iterdir():
        os.replace(p, Path(td, "s0", "eval", p.name))
    spill = {"per_amount": {"a200": {"share": 0.02, "episodes": 20}, "a100": {"share": 0.001, "episodes": 20}}}
    Path(td, "spill.json").write_text(json.dumps(spill))
    v, text = run(td, env="water", extra=["--spill", f"{td}/spill.json"])
    check("water words: no 모래, the e cell says 물이", "모래" not in text and "∞ (물이 사라진 step" in text and "모래" not in json.dumps(v, ensure_ascii=False)
          and text.startswith("# water_sim"))
    check("both seeds fail a gate -> no row value, named in not read", v["rows"]["W1"]["DINOWM_multi"]["a200"]["roll"]["value"] is None
          and "DINOWM_multi: no seed to read" in v["comparisons"]["H-model"]["W1"]["a200"]["not_read"])
    check("36.3 note only over 1 %", list(v["spill_notes"]) == ["a200"] and "table 밖 물이 화면에 보임 (비 0.020, a200, 앞 20 episode 로 계산)" in text)
with tempfile.TemporaryDirectory(dir=TMP) as td:
    seed_folder(f"{td}/s0", "sand", 0, R0)
    check("--spill is refused for sand", stops(lambda: S.main(["--env", "sand", "--seed0", f"{td}/s0", "--out", f"{td}/x", "--spill", "s.json"])))
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
raise SystemExit(1 if FAILS else 0)
