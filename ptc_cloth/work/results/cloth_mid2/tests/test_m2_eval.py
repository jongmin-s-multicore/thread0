"""Test of the cloth mid2 evaluation, report and videos: m2_dino_eval.py, m2_report.py, m2_videos.py, run_m2_eval.sh (design 20261207_cloth_mid4_followup 17.2-17.7,
18.3; Lab 2026-12-07; Coder). CPU, small. No value is printed: values are compared inside the test and only flags are shown.
Made-up runs: B-mid2's "states" are the passed mid4 seed-0 states of epochs 14 and 15 (runs/lab/cloth_mid4_seeds03/train/out), C-mid2's run is the passed C seed 0
weights with a config whose action record is the mid2 one; M4_DATA is a temporary .../cloth_mid2 made by m2_prep (the token statistics a copy of mid4's).
  1 the passed files are unchanged (cloth_mid4 stage1, stage2, m4_f; SHA256SUMS_m2_train); bash -n; SHA256SUMS_m2_eval
  2 merge (ckpt_tools.py merge, unchanged) of the two states into a temporary DINO_TRAIN, merge_check passes, and the merged epoch-15 tensors equal the passed
    mid4 seed-0 merged checkpoint's; a changed tensor fails the check
  3 m2_dino_eval eval on the CPU (1 episode per set, both labels): dino_mid2.npz / .json with dino_mid4.npz's key pattern for mid2_s0_e14, mid2_s0_e15 over the
    17 sets; z1_std uses the M4_DATA statistics; refused without the mid2 M4_DATA; never overwritten
  4 m4_eval.py (passed) with the mid2 environment on the made-up C-mid2 run (2 episodes per set): PTC_s0_e30 with the PT-C keys; a config with mid4's action
    record is refused (the statistics come from the mid2 rows)
  5 m2_report on a made-up eval folder (two = B: mid4 seed 0 e14 / e15 renamed, C: C seed 0): the four condition's point g of both rows equal the passed
    m4_values.json's; two's PT-C g band equals four's (18.3: a new rng per condition, same set); two's Δg band at 4.2x (rollout) equals an independent
    computation; part A has marks or a withheld reason, V-complete passes; the 17.5 sentence rules; never overwritten
  6 m2_videos on one episode (nine/ind row 0): panels GT | DINO-WM mid2 | PT-C mid2, names _s0, json paths exist
  7 run_m2_eval.sh with a fake interpreter: merge's ckpt_tools command lines, eval refused on a card other than the RTX 3090 Ti, the C-mid2 m4_eval lines and the
    B-mid2 line with the mid2 environment, report and videos lines; a diverged C-mid2 is not evaluated
usage: CUDA_VISIBLE_DEVICES= python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python -I results/cloth_mid2/tests/test_m2_eval.py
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
M4R = ROOT / "results" / "cloth_mid4"
EV4 = ROOT / "runs" / "cloth_mid4" / "eval"
ST4 = ROOT / "runs" / "lab" / "cloth_mid4_seeds03" / "train" / "out"
REF0 = ROOT / "train_runs" / "cloth_mid4" / "PTC_s0"
TD = Path(tempfile.mkdtemp(prefix="m2e_"))
FAILS, N = [], [0]

FAKE = r'''#!/usr/bin/env bash
REAL=__REAL__
if [ "$1" = "-c" ]; then
  case "$2" in *get_device_name*) echo "${FAKE_GPU:-NVIDIA GeForce RTX 3090 Ti}"; exit 0 ;; esac
  exec "$REAL" "$@"
fi
exec "$REAL" -c '
import json, os, sys
from pathlib import Path
a = sys.argv[1:]
open(os.environ["FAKE_LOG"], "a").write(json.dumps({"argv": a, "env": {k: os.environ.get(k) for k in ("M4_DATA", "M4_ACTIONS", "M4_TRAIN_ROOT")},
                                                    "cvd": os.environ.get("CUDA_VISIBLE_DEVICES")}) + "\n")
if a[0].endswith("ckpt_tools.py"):
    d = Path(a[2]) / "outputs" / a[5] / "checkpoints"; d.mkdir(parents=True, exist_ok=True)
    (d / ("model_" + a[4].rsplit("_ep", 1)[1].split(".")[0] + ".pth")).write_bytes(b"m")
    sys.exit(0)
o = Path(a[a.index("--out") + 1]) if "--out" in a else None
name = Path(a[1]).name
if o is not None:
    if o.suffix in (".npz", ".json"):
        o.parent.mkdir(parents=True, exist_ok=True); o.write_text("{}")
    else:
        o.mkdir(parents=True, exist_ok=True)
        f = {"m2_dino_eval.py": "dino_mid2.json", "m2_report.py": "m2_values.json", "m2_videos.py": "videos.json"}.get(name)
        if f:
            (o / f).write_text("{}")
' "$@"
'''


def check(name, cond, detail=""):
    N[0] += 1
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail else ""), flush=True)
    if not cond:
        FAILS.append(name)


def env_sourced(**kw):
    src = subprocess.run(["bash", "-c", f'source "{ROOT}/thread0-clothsize/repro/env.sh" >/dev/null 2>&1; env -0'], capture_output=True, text=True)
    e = dict(x.split("=", 1) for x in src.stdout.split("\0") if "=" in x)
    e.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="6")
    e.update({k: str(v) for k, v in kw.items()})
    return e


def py(args, env, timeout=3600):
    return subprocess.run([str(REAL_PY), "-I"] + [str(x) for x in args], capture_output=True, text=True, env=env, cwd=ROOT / "thread0-clothsize", timeout=timeout)


MAKE_C = r'''
import json, sys, shutil
sys.path.insert(0, sys.argv[1])
import m4_train as MT
P, LT = MT.swap()
from pathlib import Path
run, ref = Path(sys.argv[2]), Path(sys.argv[3])
run.mkdir(parents=True)
c = json.load(open(ref / "config.json"))
if sys.argv[4] == "mid2":
    _, _, rec = LT.action_table()
    c["action"] = rec
json.dump(c, open(run / "config.json", "w"))
shutil.copy2(ref / "weights_step61170.pt", run / "weights_step61170.pt")
(run / "TRAIN_DONE").write_text("x")
'''


def main():
    try:
        p = subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS_m4_stage1", "SHA256SUMS_m4_stage2", "SHA256SUMS_m4_f"], cwd=M4R, capture_output=True, text=True)
        q = subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS_m2_train", "SHA256SUMS_m2_eval"], cwd=CODE, capture_output=True, text=True)
        b = subprocess.run(["bash", "-n", str(CODE / "run_m2_eval.sh")], capture_output=True)
        sums = (CODE / "SHA256SUMS_m2_eval").read_text()
        check("1 passed files unchanged, bash -n, sums", p.returncode == q.returncode == b.returncode == 0
              and all(f in sums for f in ("m2_dino_eval.py", "m2_report.py", "m2_videos.py", "run_m2_eval.sh", "tests/test_m2_eval.py", "README_m2_eval.md")))

        base_env = env_sourced()
        DT = TD / "train_runs"
        (DT / "outputs").mkdir(parents=True)
        os.symlink(Path(base_env["DINO_TRAIN"]) / "outputs" / "train_cloth_sim_h1f5", DT / "outputs" / "train_cloth_sim_h1f5")
        bout = TD / "b_out"
        bout.mkdir()
        for e in (14, 15):
            os.symlink(ST4 / f"train_cloth_sim_h1f5_mid4_s0_ep{e}.pt", bout / f"train_cloth_sim_h1f5_mid2_s0_ep{e}.pt")
        M2D = TD / "data" / "cloth_mid2"
        env = env_sourced(DINO_TRAIN=DT, M2_B_OUT=bout, M2_DATA=M2D, M4_DATA=M2D, M4_ACTIONS=M2D / "mid2_actions.h5")
        prep = [py([CODE / "m2_prep.py", c], env) for c in ("list", "actions", "cache")]
        shutil.copy2(ROOT / "data_ssd" / "cloth_mid4" / "token_stats.npz", M2D / "token_stats.npz")
        mg = [py(["repro/colab/ckpt_tools.py", "merge", DT, "train_cloth_sim_h1f5", bout / f"train_cloth_sim_h1f5_mid2_s0_ep{e}.pt", "train_cloth_sim_h1f5_mid2_s0"], env)
              for e in (14, 15)]
        mc = py([CODE / "m2_dino_eval.py", "merge_check", "--out", TD / "mc.json"], env)
        ok = all(r.returncode == 0 for r in prep + mg) and mc.returncode == 0 and json.load(open(TD / "mc.json"))["passed"]
        cmp_ = py(["-c", f'''
import sys, torch
sys.path.insert(0, "{ROOT / 'thread0-clothsize'}")
a = torch.load("{DT}/outputs/train_cloth_sim_h1f5_mid2_s0/checkpoints/model_15.pth", map_location="cpu", weights_only=False)
b = torch.load("{base_env["DINO_TRAIN"]}/outputs/train_cloth_sim_h1f5_mid4_s0/checkpoints/model_15.pth", map_location="cpu", weights_only=False)
print("EQ", all(torch.equal(v, b[k].state_dict()[n]) for k in ("predictor", "action_encoder", "proprio_encoder") for n, v in a[k].state_dict().items()))
'''], env)
        ok &= "EQ True" in cmp_.stdout
        bad_state = TD / "bad_out"
        bad_state.mkdir()
        bad_py = py(["-c", f'''
import torch
s = torch.load("{bout}/train_cloth_sim_h1f5_mid2_s0_ep15.pt", map_location="cpu")
k = next(iter(s["predictor"])); s["predictor"][k] = s["predictor"][k] + 1
torch.save(s, "{bad_state}/train_cloth_sim_h1f5_mid2_s0_ep15.pt")
import shutil; shutil.copy("{bout}/train_cloth_sim_h1f5_mid2_s0_ep14.pt", "{bad_state}/train_cloth_sim_h1f5_mid2_s0_ep14.pt")
'''], env)
        mcb = py([CODE / "m2_dino_eval.py", "merge_check", "--out", TD / "mc_bad.json"], dict(env, M2_B_OUT=str(bad_state)))
        ok &= bad_py.returncode == 0 and mcb.returncode == 3
        check("2 merge, merge_check, equal to the passed mid4 s0 merged checkpoint, a changed tensor fails", bool(ok),
              " | ".join(r.stderr[-200:] for r in prep + mg + [mc, cmp_] if r.returncode))

        ev = TD / "eval2"
        r = py([CODE / "m2_dino_eval.py", "eval", "--out", ev, "--device", "cpu", "--workers", "1", "--max_eps", "1"], env, timeout=5400)
        ok = r.returncode == 0
        if ok:
            z = np.load(ev / "dino_mid2.npz")
            sets = json.load(open(ROOT / "data_ssd" / "lc6_patch" / "evaltok" / "index.json"))["sets"]
            want = set()
            for s in sets:
                want |= {f"z1/copy/{s}", f"z1_std/copy/{s}", f"px/real/{s}", f"names/{s}"}
                for lab in ("mid2_s0_e14", "mid2_s0_e15"):
                    want |= {f"px/{q}/{lab}/{s}" for q in ("recon_own", "roll_own", "one_own", "roll_shared", "one_shared")} | {f"z1/{lab}/{s}", f"z1_std/{lab}/{s}",
                                                                                                                         f"roll_mean/{lab}/{s}"}
            ok &= want <= set(z.files) and len(sets) == 17 and not any("/mid4_" in k for k in z.files)
            mj = json.load(open(ev / "dino_mid2.json"))
            ok &= mj["stats"] == str(M2D / "token_stats.npz") and mj["mid2"]["labels"] == ["mid2_s0_e14", "mid2_s0_e15"]
            ok &= bool(np.isfinite(z["z1_std/mid2_s0_e15/nine/ind"][:, 4:]).all())
        r2 = py([CODE / "m2_dino_eval.py", "eval", "--out", TD / "x"], dict(env, M4_DATA=str(ROOT / "data_ssd" / "cloth_mid4")))
        r3 = py([CODE / "m2_dino_eval.py", "eval", "--out", ev, "--device", "cpu"], env)
        ok &= r2.returncode != 0 and r3.returncode != 0 and "never overwritten" in r3.stderr
        check("3 m2_dino_eval: dino_mid4 key pattern for the mid2 labels, mid2 stats, refusals", bool(ok), r.stderr[-600:] if r.returncode else "")

        c2 = TD / "c2run" / "PTC_s0"
        rc = py(["-c", MAKE_C, M4R, c2, REF0, "mid2"], env)
        re_ = py([M4R / "m4_eval.py", "--run", c2, "--step", "61170", "--out", TD / "evc" / "PTC_s0_e30.npz", "--device", "cpu", "--max_eps", "2", "--bs", "2",
                  "--workers", "1"], env, timeout=5400)
        ok = rc.returncode == 0 and re_.returncode == 0
        if ok:
            z = np.load(TD / "evc" / "PTC_s0_e30.npz")
            ok &= json.loads(str(z["meta"]))["label"] == "PTC_s0_e30" and all(f"{q}/{s}" in z.files for q in ("px/roll", "px/one", "z1", "z1/copy")
                                                                              for s in ("nine/a080", "nine/a125", "pr420/a420", "ln1/a010"))
        c4 = TD / "c4run" / "PTC_s0"
        py(["-c", MAKE_C, M4R, c4, REF0, "mid4"], env)
        rbad = py([M4R / "m4_eval.py", "--run", c4, "--step", "61170", "--out", TD / "evc" / "bad.npz", "--device", "cpu", "--max_eps", "1"], env)
        ok &= rbad.returncode != 0 and "action statistics differ" in rbad.stderr
        check("4 m4_eval with the mid2 environment: PT-C keys and label; mid4's action record refused", bool(ok), (rc.stderr[-300:] + re_.stderr[-400:]) if not ok else "")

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
        rr = py([CODE / "m2_report.py", "--out", TD / "rep", "--eval", evr, "--b_log", TD / "nolog"], env)
        ok = mk.returncode == 0 and rr.returncode == 0
        if ok:
            V = json.load(open(TD / "rep" / "m2_values.json"))
            O = json.load(open(ROOT / "runs" / "cloth_mid4" / "report" / "m4_values.json"))
            for s in ("pr420/a420", "ln1/a010", "nine/a248"):
                f4 = V["part_B"][s]["rollout"]["four"]
                ok &= f4["g_PT-C"]["value"] == O["sizes"][s]["g_roll"]["PT-C-mid4"]["value"] and O["seeds_used"] == [1, 2, 3] \
                    and f4["g_DINO-WM"]["value"] == O["sizes"][s]["g_roll"]["DINO-WM mid4"]["value"]
                ok &= V["part_B"][s]["rollout"]["two"]["g_PT-C"] == f4["g_PT-C"]
            sys.path.insert(0, str(CODE))
            import m2_report as MR
            cnt = np.load(ROOT / "runs/lehami_cloth/prep/counts.npz", allow_pickle=False)
            vr = np.load(ROOT / "runs/lc6_patch/stage0/vread.npz", allow_pickle=False)
            d4 = np.load(EV4 / "dino_mid4.npz", allow_pickle=False)
            s = "pr420/a420"
            real, rec = np.asarray(cnt[f"px/{s}"], np.float64)[:, 4:13], np.asarray(vr[f"px_pair/{s}"], np.float64)[:, 4:13]
            n = len(real)
            rng = np.random.default_rng(0)
            W = np.vstack([np.ones((1, n)), rng.multinomial(n, np.full(n, 1.0 / n), size=10000)])
            g = lambda px: -np.log(((W @ px).sum(1) / (W @ real).sum(1)) / ((W @ rec).sum(1) / (W @ real).sum(1)))   # noqa: E731
            gd = np.mean([np.mean([g(np.asarray(d4[f"px/roll_shared/mid4_s0_e{e}/{s}"], np.float64)[:, 4:13]) for e in (14, 15)], 0)], 0)
            gc = np.mean([np.mean([g(np.asarray(np.load(EV4 / f"PTC_s0_e{k}.npz")[f"px/roll/{s}"], np.float64)[:, 4:13]) for k in (26, 27, 28, 29, 30)], 0)], 0)
            mine = V["part_B"][s]["rollout"]["two"]["dg"]
            dd = gd - gc
            lo, hi = np.percentile(dd[1:], [2.5, 97.5])
            ok &= abs(mine["value"] - dd[0]) < 1e-12 and abs(mine["lo"] - lo) < 1e-12 and abs(mine["hi"] - hi) < 1e-12
            A = V["part_A"]
            ok &= len(A["sizes"]) == 8 and all((r_["mark_roll"] is not None) or A["marks_withheld"] or r_["mark_roll"] == MR.R.NOREAD for r_ in A["sizes"].values())
            ok &= V["V-complete"]["passed"] is True and V["inputs_unchanged"] is True
            row = lambda v, lo_, hi_: {"dg": {"value": v, "lo": lo_, "hi": hi_}}   # noqa: E731
            S = MR.sentence
            ok &= S([row(0.1, 0.0, 0.2), row(0.2, 0.1, 0.3), row(0.5, 0.3, 0.7)]) == MR.S_UP
            ok &= S([row(0.1, 0.0, 0.2), row(0.2, 0.1, 0.3), row(0.3, 0.15, 0.45)]) == MR.S_OVER
            ok &= S([row(0.5, 0.4, 0.6), row(0.3, 0.2, 0.4), row(0.1, 0.0, 0.2)]) == MR.S_DOWN
            ok &= S([row(0.5, 0.4, 0.6), row(0.1, 0.0, 0.2), row(0.3, 0.2, 0.4)]) == MR.S_ORDER
            ok &= S([row(-0.1, -0.2, 0.0), row(0.2, 0.1, 0.3), row(0.5, 0.3, 0.7)]) == f"{MR.S_SIGN}. {MR.S_UP}"
            ok &= S([None, row(0.1, 0, 0.2), row(0.2, 0.1, 0.3)]).startswith("읽지 않음")
            again = py([CODE / "m2_report.py", "--out", TD / "rep", "--eval", evr], env)
            ok &= again.returncode != 0 and "never overwritten" in again.stderr
        check("5 report: four's point g = passed m4_values, two's PT-C band = four's, Δg band = independent, part A, V-complete, sentences", bool(ok),
              (mk.stderr[-300:] + rr.stderr[-500:]) if not ok else "")

        vid = TD / "vid"
        os.symlink(TD / "evc" / "PTC_s0_e30.npz", ev / "PTC_s0_e30.npz")          # the C panel's stored evaluation (test 4's file) next to dino_mid2 (test 3's)
        rv = py([CODE / "m2_videos.py", "--out", vid, "--eval", ev, "--run", c2, "--threads", "4", "--sets", json.dumps([["nine/ind", "InD (not trained)", "1.0x", [0]]])],
                env, timeout=5400)
        ok = rv.returncode == 0
        if ok:
            V = json.load(open(vid / "videos.json"))
            files = [p for p in vid.rglob("*") if p.suffix in (".mp4", ".png")]
            ok &= V["panels"] == ["GT", "DINO-WM mid2", "PT-C mid2"] and files and all(p.stem.endswith("_s0") for p in files)
            ok &= all((vid / k).exists() for k in V["pngs"])
        check("6 videos: panels, _s0 names, json paths", bool(ok), rv.stderr[-500:] if rv.returncode else "")

        W_ = TD / "w"
        for d in ("results/cloth_mid2", "results/cloth_mid4"):
            (W_ / d).mkdir(parents=True)
        for src, dst, ss in ((CODE, W_ / "results/cloth_mid2", ("SHA256SUMS_m2_eval", "SHA256SUMS_m2_train")),
                             (M4R, W_ / "results/cloth_mid4", ("SHA256SUMS_m4_stage2", "SHA256SUMS_m4_stage1", "SHA256SUMS_m4_f"))):
            for s_ in ss:
                shutil.copy2(src / s_, dst / s_)
                for line in (src / s_).read_text().splitlines():
                    f = line.split(None, 1)[1].strip()
                    (dst / f).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src / f, dst / f)
        for d in ("lc6_patch", "video_tools", "size_dynamics"):
            os.symlink(ROOT / "results" / d, W_ / "results" / d)
        (W_ / "thread0-clothsize/repro").mkdir(parents=True)
        (W_ / "thread0-clothsize/repro/env.sh").write_text("true\n")
        rw = W_ / "runs/cloth_mid2"
        (rw / "b_train").mkdir(parents=True)
        (rw / "b_train/BTRAIN_DONE").write_text("x")
        (W_ / "train_runs/cloth_mid2/PTC_s0").mkdir(parents=True)
        (W_ / "train_runs/cloth_mid2/PTC_s0/TRAIN_DONE").write_text("x")
        fake = TD / "bin" / "python"
        fake.parent.mkdir()
        fake.write_text(FAKE.replace("__REAL__", str(REAL_PY)))
        fake.chmod(0o755)
        log = TD / "fake.jsonl"
        base = {k: v for k, v in os.environ.items() if not k.startswith(("DINO_", "M4_", "M2_", "FAKE_"))}
        base.update(DINO_WORK=str(W_), DINO_TRAIN=str(W_ / "train_runs"), M2_PY=str(fake), FAKE_LOG=str(log), CUDA_VISIBLE_DEVICES="")
        sh = lambda st, **kw: subprocess.run(["bash", str(W_ / "results/cloth_mid2/run_m2_eval.sh"), st], capture_output=True, text=True, env=dict(base, **kw),  # noqa: E731
                                             timeout=600)
        r1 = sh("merge")
        calls = [json.loads(x) for x in log.read_text().splitlines()]
        mrg = [c["argv"] for c in calls if c["argv"][0].endswith("ckpt_tools.py")]
        ok = r1.returncode == 0 and mrg == [["repro/colab/ckpt_tools.py", "merge", str(W_ / "train_runs"), "train_cloth_sim_h1f5",
                                             str(rw / f"b_train/out/train_cloth_sim_h1f5_mid2_s0_ep{e}.pt"), "train_cloth_sim_h1f5_mid2_s0"] for e in (14, 15)]
        ok &= any(Path(c["argv"][1]).name == "m2_dino_eval.py" and c["argv"][2] == "merge_check" for c in calls) and (rw / "MERGE_DONE").exists()
        r2 = sh("eval", FAKE_GPU="NVIDIA GeForce RTX 3090")
        ok &= r2.returncode != 0 and "3090 Ti" in (rw / "M2_FAILED").read_text()
        (rw / "M2_FAILED").unlink()
        n0 = len(log.read_text().splitlines())
        r3 = sh("eval")
        calls = [json.loads(x) for x in log.read_text().splitlines()][n0:]
        ev_c = [c for c in calls if Path(c["argv"][1]).name == "m4_eval.py"]
        ev_b = [c for c in calls if Path(c["argv"][1]).name == "m2_dino_eval.py"]
        envw = {"M4_DATA": str(W_ / "data_ssd/cloth_mid2"), "M4_ACTIONS": str(W_ / "data_ssd/cloth_mid2/mid2_actions.h5"), "M4_TRAIN_ROOT": str(W_ / "train_runs/cloth_mid2")}
        ok &= r3.returncode == 0 and [c["argv"][2:] for c in ev_c] == [["--run", str(W_ / "train_runs/cloth_mid2/PTC_s0"), "--step", st, "--out",
                                                                       str(rw / f"eval/PTC_s0_e{k}.npz"), "--bs", "20", "--workers", "8"]
                                                                      for st, k in (("53014", 26), ("55053", 27), ("57092", 28), ("59131", 29), ("61170", 30))]
        ok &= len(ev_b) == 1 and ev_b[0]["argv"][2:] == ["eval", "--out", str(rw / "eval"), "--workers", "8"] and all(c["env"] == envw for c in ev_c + ev_b)
        r4, r5 = sh("report"), sh("videos")
        calls = [json.loads(x) for x in log.read_text().splitlines()]
        ok &= r4.returncode == 0 and r5.returncode == 0 and calls[-2]["argv"][1:] == [str(W_ / "results/cloth_mid2/m2_report.py"), "--out", str(rw / "report")]
        ok &= calls[-1]["argv"][1:] == [str(W_ / "results/cloth_mid2/m2_videos.py"), "--out", str(W_ / "results/cloth_mid2/videos_s0"), "--threads", "6"]
        shutil.rmtree(rw / "eval")
        (rw / "EVAL_DONE").unlink()
        (rw / "stage1").mkdir()
        (rw / "stage1/STAGE1_DIVERGED").write_text("x")
        n0 = len(log.read_text().splitlines())
        r6 = sh("eval")
        calls = [json.loads(x) for x in log.read_text().splitlines()][n0:]
        ok &= r6.returncode == 0 and not any(Path(c["argv"][1]).name == "m4_eval.py" for c in calls if len(c["argv"]) > 1) and "diverged" in r6.stdout
        check("7 run_m2_eval.sh: merge lines, card rule, eval lines and mid2 environment, report and videos, divergence", bool(ok),
              r1.stdout[-200:] + r3.stdout[-200:] + r6.stdout[-150:])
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
