"""Test of m2_report_v2.py and run_m2_eval_v2.sh (design 20261207_cloth_mid4_followup 18, 9ff023a9; Engineer 29; Coder 2026-12-07). CPU, small. No value printed.
Version 1's test (tests/test_m2_eval.py) covers the unchanged files (merge, m2_dino_eval, m4_eval with mid2, videos, the other run-script stages).
  1 the version-1 files are unchanged (SHA256SUMS_m2_eval, SHA256SUMS_m2_train); bash -n; SHA256SUMS_m2_eval_v2
  2 the report on a made-up eval folder (two = B: mid4 seed 0 e14 / e15 renamed, C: C seed 0):
    gates: nine with LC6-patch's tool (ten DINO-WM and five PT-C run-checkpoints with G1-G3 and passed), four with Part 1's gate (seeds used equal [1, 2, 3], as the
    passed m4_values.json; C seed 0 >= 4 of 5); the four condition's point g of both rows equal m4_values.json's; two's PT-C g band equals four's (18.3);
    Δg at 4.2x (rollout) equals an independent computation; sentences only on the rollout; V-same-set passes on the real files; V-complete
  3 the gate rule (18.4): part_b_v2 with a failing row in one condition: "(<row> 이 gate 를 넘지 못함)" on that condition's Δg and the rollout sentence
    "적는 말 없음 (<조건> 조건의 행이 gate 를 넘지 못함)"; without failures the 17.5 sentence; a run-checkpoint that fails the nine gate is left out of the row
  4 18.6: a point value 0 counts in neither sign; a sign change is written first; 17.5's other words
  5 V-same-set fails on a file whose stored names are out of order and on a PT-C file whose meta has names_equal false (small made-up files)
  6 run_m2_eval_v2.sh with a fake interpreter: the report stage runs m2_report_v2.py; the sums of version 2 are checked
usage: CUDA_VISIBLE_DEVICES= python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python -I results/cloth_mid2/tests/test_m2_eval_v2.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
ROOT = CODE.parents[1]
REAL_PY = ROOT / "envs" / "dino_wm" / "bin" / "python"
EV4 = ROOT / "runs" / "cloth_mid4" / "eval"
TD = Path(tempfile.mkdtemp(prefix="m2r2_"))
FAILS, N = [], [0]


def check(name, cond, detail=""):
    N[0] += 1
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail else ""), flush=True)
    if not cond:
        FAILS.append(name)


def env_sourced():
    src = subprocess.run(["bash", "-c", f'source "{ROOT}/thread0-clothsize/repro/env.sh" >/dev/null 2>&1; env -0'], capture_output=True, text=True)
    e = dict(x.split("=", 1) for x in src.stdout.split("\0") if "=" in x)
    e.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="6")
    return e


def py(args, env, timeout=3600):
    return subprocess.run([str(REAL_PY), "-I"] + [str(x) for x in args], capture_output=True, text=True, env=env, cwd=ROOT / "thread0-clothsize", timeout=timeout)


def main():
    try:
        q = subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS_m2_train", "SHA256SUMS_m2_eval", "SHA256SUMS_m2_eval_v2"], cwd=CODE, capture_output=True, text=True)
        b = subprocess.run(["bash", "-n", str(CODE / "run_m2_eval_v2.sh")], capture_output=True)
        sums = (CODE / "SHA256SUMS_m2_eval_v2").read_text()
        check("1 version-1 files unchanged, bash -n, sums", q.returncode == b.returncode == 0
              and all(f in sums for f in ("m2_report_v2.py", "run_m2_eval_v2.sh", "tests/test_m2_eval_v2.py", "README_m2_eval_v2.md")))

        env = env_sourced()
        evr = TD / "evr"
        evr.mkdir()
        for k in (26, 27, 28, 29, 30):
            os.symlink(EV4 / f"PTC_s0_e{k}.npz", evr / f"PTC_s0_e{k}.npz")
        mk = py(["-c", f'''
import json, numpy as np
z = np.load("{EV4}/dino_mid4.npz", allow_pickle=False)
ren = {{"mid4_s0_e14": "mid2_s0_e14", "mid4_s0_e15": "mid2_s0_e15"}}
out = {{}}
for k in z.files:
    parts = k.split("/")
    labs = [p for p in parts if p.startswith("mid4_")]
    if labs and labs[0] not in ren:
        continue
    out["/".join(ren.get(p, p) for p in parts)] = z[k]
np.savez("{evr}/dino_mid2.npz", **out)
m = json.load(open("{EV4}/dino_mid4.json"))
m["models"] = {{"mid2_s0_e14": ["x", 14], "mid2_s0_e15": ["x", 15]}}
json.dump(m, open("{evr}/dino_mid2.json", "w"))
'''], env)
        rr = py([CODE / "m2_report_v2.py", "--out", TD / "rep", "--eval", evr, "--b_log", TD / "nolog"], env)
        ok = mk.returncode == 0 and rr.returncode == 0
        if ok:
            V = json.load(open(TD / "rep" / "m2_values.json"))
            O = json.load(open(ROOT / "runs" / "cloth_mid4" / "report" / "m4_values.json"))
            g9, g4 = V["gates"]["nine"], V["gates"]["four"]
            ok &= len(g9["DINO-WM all9-lr"]) == 10 and len(g9["PT-C (아홉)"]) == 5 and all({"G1", "G2", "G3", "passed"} <= set(v) for v in g9["DINO-WM all9-lr"].values())
            ok &= g4["seeds_used"] == O["seeds_used"] == [1, 2, 3] and g4["seeds_used_equal_1_2_3"] is True and g4["C seed 0_passes"] == O["ptc_pass"]
            for s in ("pr420/a420", "ln1/a010", "nine/a248"):
                f4 = V["part_B"][s]["rollout"]["four"]
                ok &= f4["g_PT-C"]["value"] == O["sizes"][s]["g_roll"]["PT-C-mid4"]["value"] and f4["g_DINO-WM"]["value"] == O["sizes"][s]["g_roll"]["DINO-WM mid4"]["value"]
                ok &= V["part_B"][s]["rollout"]["two"]["g_PT-C"] == f4["g_PT-C"]
                ok &= "sentence (one step)" not in V["part_B"][s]
            ok &= all("sentence (rollout)" in V["part_B"][s] for s in ("pr420/a420", "ln1/a010") if "left_out" not in V["part_B"][s])
            cnt = np.load(ROOT / "runs/lehami_cloth/prep/counts.npz", allow_pickle=False)
            vr = np.load(ROOT / "runs/lc6_patch/stage0/vread.npz", allow_pickle=False)
            d4 = np.load(EV4 / "dino_mid4.npz", allow_pickle=False)
            s = "pr420/a420"
            real, rec = np.asarray(cnt[f"px/{s}"], np.float64)[:, 4:13], np.asarray(vr[f"px_pair/{s}"], np.float64)[:, 4:13]
            n = len(real)
            rng = np.random.default_rng(0)
            W = np.vstack([np.ones((1, n)), rng.multinomial(n, np.full(n, 1.0 / n), size=10000)])
            g = lambda px: -np.log(((W @ px).sum(1) / (W @ real).sum(1)) / ((W @ rec).sum(1) / (W @ real).sum(1)))   # noqa: E731
            gd = np.mean([g(np.asarray(d4[f"px/roll_shared/mid4_s0_e{e}/{s}"], np.float64)[:, 4:13]) for e in (14, 15)], 0)
            gc = np.mean([g(np.asarray(np.load(EV4 / f"PTC_s0_e{k}.npz")[f"px/roll/{s}"], np.float64)[:, 4:13]) for k in (26, 27, 28, 29, 30)], 0)
            mine, dd = V["part_B"][s]["rollout"]["two"]["dg"], gd - gc
            lo, hi = np.percentile(dd[1:], [2.5, 97.5])
            ok &= abs(mine["value"] - dd[0]) < 1e-12 and abs(mine["lo"] - lo) < 1e-12 and abs(mine["hi"] - hi) < 1e-12
            ok &= V["V-same-set"]["passed"] is True and V["V-complete"]["passed"] is True and V["inputs_unchanged"] is True
            ok &= V["V-same-set"]["files"][str(ROOT / "runs/lc6_patch/stage0/dino_c4.npz")].get("rule_only") is True
        check("2 report v2: gates of nine and four, four's g = m4_values, two's PT-C band = four's, Δg independent, rollout-only sentences, V-same-set",
              bool(ok), (mk.stderr[-300:] + rr.stderr[-600:]) if not ok else "")

        sys.path.insert(0, str(CODE))
        import m2_report_v2 as M
        nn = 30
        rng = np.random.default_rng(1)
        sets = ["ln1/a010", "pr420/a420"]
        real = {x: rng.uniform(80, 120, (nn, 13)) for x in sets}
        recon = {x: real[x] * rng.uniform(0.97, 1.03, (nn, 13)) for x in sets}
        def grp(scale):
            return {q: {x: [[real[x] * scale * rng.uniform(0.98, 1.02, (nn, 13))]] for x in sets} for q in ("roll", "one")}
        G = {c: {"dino": grp(sc[0]), "ptc": grp(sc[1])} for c, sc in (("nine", (1.3, 1.1)), ("four", (1.3, 1.05)), ("two", (1.4, 1.0)))}
        vok = {x: True for x in M.V1.OOR2}
        saved = dict(M.V1.COND_SIZES)
        M.V1.COND_SIZES.clear()
        M.V1.COND_SIZES.update({x: ("nine", "four", "two") for x in sets})
        try:
            Bok = M.part_b_v2(real, recon, G, {}, vok, {"nine": [], "four": [], "two": []})
            Bf = M.part_b_v2(real, recon, G, {}, vok, {"nine": [], "four": [], "two": ["B-mid2"]})
        finally:
            M.V1.COND_SIZES.clear()
            M.V1.COND_SIZES.update(saved)
        ok = all(not Bok[x]["sentence (rollout)"].startswith("적는 말 없음") for x in sets)
        ok &= all(Bf[x]["sentence (rollout)"] == "적는 말 없음 (둘 조건의 행이 gate 를 넘지 못함)" for x in sets)
        ok &= all(Bf[x]["rollout"]["two"]["gate_note"] == "(B-mid2 이 gate 를 넘지 못함)" and Bf[x]["one step"]["two"]["gate_note"] == "(B-mid2 이 gate 를 넘지 못함)"
                  and "gate_note" not in Bf[x]["rollout"]["nine"] for x in sets)
        ok &= all(Bf[x]["rollout"]["two"]["dg"] == Bok[x]["rollout"]["two"]["dg"] for x in sets)
        g9 = {"DINO-WM all9-lr": {f"all9lr_s{sd}_e{k}": {"passed": not (sd == 2 and k == 28)} for sd in (1, 2) for k in M.KS},
              "PT-C (아홉)": {f"PTC_s0_e{k}": {"passed": k != 30} for k in M.KS}}
        class Ag:
            dino_c4, lc6p_eval = str(ROOT / "runs/lc6_patch/stage0/dino_c4.npz"), str(ROOT / "runs/lc6_patch/eval")
            eval4, eval = str(EV4), str(evr)
        Gr, _ = M.groups(Ag, g9, {"seeds_used": [1], "seed_labs": {1: ["mid4_s1_e15"]}}, ["pr420/a420"])
        lab9 = Gr["nine"]["labels"]
        ok &= lab9["DINO-WM"][1] == ["all9lr_s2_e26", "all9lr_s2_e27", "all9lr_s2_e29", "all9lr_s2_e30"] and len(lab9["DINO-WM"][0]) == 5
        ok &= lab9["PT-C"] == [f"PTC_s0_e{k}" for k in (26, 27, 28, 29)] and len(Gr["nine"]["ptc"]["roll"]["pr420/a420"][0]) == 4
        ok &= len(Gr["nine"]["dino"]["roll"]["pr420/a420"][1]) == 4 and Gr["four"]["labels"]["DINO-WM"] == [["mid4_s1_e15"]]
        check("3 gate rule 18.4: note on the failing condition, no words, values kept; failing run-checkpoints left out of the nine row", bool(ok))

        r_ = lambda v, lo_, hi_: {"dg": {"value": v, "lo": lo_, "hi": hi_}}   # noqa: E731
        S = M.sentence_v2
        ok = S([r_(0.0, -0.1, 0.1), r_(0.2, 0.1, 0.3), r_(0.5, 0.3, 0.7)]) == M.V1.S_UP
        ok &= S([r_(-0.1, -0.2, 0.0), r_(0.2, 0.1, 0.3), r_(0.5, 0.3, 0.7)]) == f"{M.V1.S_SIGN}. {M.V1.S_UP}"
        ok &= S([r_(0.5, 0.4, 0.6), r_(0.3, 0.2, 0.4), r_(0.1, 0.0, 0.2)]) == M.V1.S_DOWN
        ok &= S([r_(0.5, 0.4, 0.6), r_(0.1, 0.0, 0.2), r_(0.3, 0.2, 0.4)]) == M.V1.S_ORDER
        ok &= S([r_(0.1, 0.0, 0.2), r_(0.2, 0.1, 0.3), r_(0.3, 0.15, 0.45)]) == M.V1.S_OVER
        ok &= M.sign_word(0.0) == "0" and M.sign_word(-1e-9) == "-"
        check("4 18.6 sign rule and the 17.5 words", bool(ok))

        fk = TD / "fake"
        (fk / "e4").mkdir(parents=True)
        (fk / "e2").mkdir()
        (fk / "lc").mkdir()
        sets_ = ["ln1/a010", "pr420/a420"]
        names = {x: [str(y) for y in cnt[f"names/{x}"]] for x in sets_}
        nrow = {x: len(names[x]) for x in sets_}
        good_d = {f"names/{x}": np.array(names[x]) for x in sets_}
        np.savez(fk / "e4" / "dino_mid4.npz", **good_d)
        bad_d = dict(good_d)
        bad_d["names/ln1/a010"] = np.array(names["ln1/a010"][::-1])
        np.savez(fk / "e2" / "dino_mid2.npz", **bad_d)
        meta_ok = {"max_eps": 0, "names_equal": {x: True for x in sets_}}
        for d in ("lc", "e4", "e2"):
            for k in M.KS:
                m = dict(meta_ok)
                if d == "e2" and k == 30:
                    m = {"max_eps": 0, "names_equal": {"ln1/a010": False, "pr420/a420": True}}
                np.savez(fk / d / f"PTC_s0_e{k}.npz", meta=np.array(json.dumps(m)), **{f"px/roll/{x}": np.zeros((nrow[x], 13)) for x in sets_})
        np.savez(fk / "dino_c4.npz", **{f"px/roll_shared/all9lr_s1_e26/{x}": np.zeros((nrow[x], 13)) for x in sets_})
        json.dump({"max_eps": 0}, open(fk / "dino_c4.json", "w"))

        class A_:
            eval4, eval, lc6p_eval, dino_c4 = str(fk / "e4"), str(fk / "e2"), str(fk / "lc"), str(fk / "dino_c4.npz")
            counts, vread = str(ROOT / "runs/lehami_cloth/prep/counts.npz"), str(ROOT / "runs/lc6_patch/stage0/vread.npz")
        vs = M.v_same_set(A_, cnt, sets_)
        f = vs["files"]
        ok = vs["passed"] is False and f[str(fk / "e4" / "dino_mid4.npz")]["passed"] and not f[str(fk / "e2" / "dino_mid2.npz")]["passed"]
        ok &= not f[str(fk / "e2" / "PTC_s0_e30.npz")]["passed"] and f[str(fk / "e2" / "PTC_s0_e29.npz")]["passed"] and f[str(fk / "dino_c4.npz")]["passed"]
        check("5 V-same-set: out-of-order names and names_equal false fail", bool(ok))

        W_ = TD / "w"
        (W_ / "results/cloth_mid2").mkdir(parents=True)
        (W_ / "results/cloth_mid4").mkdir(parents=True)
        for src, dst, ss in ((CODE, W_ / "results/cloth_mid2", ("SHA256SUMS_m2_eval_v2", "SHA256SUMS_m2_eval", "SHA256SUMS_m2_train")),
                             (ROOT / "results/cloth_mid4", W_ / "results/cloth_mid4", ("SHA256SUMS_m4_stage2", "SHA256SUMS_m4_stage1", "SHA256SUMS_m4_f"))):
            for s_ in ss:
                shutil.copy2(src / s_, dst / s_)
                for line in (src / s_).read_text().splitlines():
                    fn = line.split(None, 1)[1].strip()
                    (dst / fn).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src / fn, dst / fn)
        for d in ("lc6_patch", "video_tools", "size_dynamics"):
            os.symlink(ROOT / "results" / d, W_ / "results" / d)
        (W_ / "thread0-clothsize/repro").mkdir(parents=True)
        (W_ / "thread0-clothsize/repro/env.sh").write_text("true\n")
        (W_ / "runs/cloth_mid2").mkdir(parents=True)
        (W_ / "runs/cloth_mid2/EVAL_DONE").write_text("x")
        fake = TD / "bin" / "python"
        fake.parent.mkdir()
        log = TD / "fake.log"
        fake.write_text(f'#!/usr/bin/env bash\necho "$@" >> {log}\nfor a in "$@"; do case "$a" in --out) o=1;; *) [ -n "${{o:-}}" ] && {{ mkdir -p "$a"; echo "{{}}" > "$a/m2_values.json"; o=; }};; esac; done\n')
        fake.chmod(0o755)
        base = {k: v for k, v in os.environ.items() if not k.startswith(("DINO_", "M4_", "M2_"))}
        base.update(DINO_WORK=str(W_), M2_PY=str(fake), CUDA_VISIBLE_DEVICES="")
        r6 = subprocess.run(["bash", str(W_ / "results/cloth_mid2/run_m2_eval_v2.sh"), "report"], capture_output=True, text=True, env=base, timeout=600)
        ok = r6.returncode == 0 and "m2_report_v2.py --out" in log.read_text() and "m2_report.py" not in log.read_text()
        (W_ / "results/cloth_mid2/m2_report_v2.py").write_text("changed\n")
        (W_ / "runs/cloth_mid2/REPORT_DONE").unlink(missing_ok=True)
        r7 = subprocess.run(["bash", str(W_ / "results/cloth_mid2/run_m2_eval_v2.sh"), "report"], capture_output=True, text=True, env=base, timeout=600)
        ok &= r7.returncode != 0 and "sha256" in (W_ / "runs/cloth_mid2/M2_FAILED").read_text()
        check("6 run_m2_eval_v2.sh: report runs m2_report_v2.py; a changed v2 file is refused", bool(ok), r6.stdout[-200:] + r7.stdout[-200:])
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        check(f"raised {type(e).__name__}", False)
    finally:
        shutil.rmtree(TD, ignore_errors=True)
    print(f"{N[0] - len(FAILS)}/{N[0]} ok" + (f"; FAILED: {FAILS}" if FAILS else ""), flush=True)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
