"""Test of the evaluation version 3 (pm_eval_v3.py, run_pm_eval_v3.sh; design results/lab/design/20261208_ptc_mechanism/design.md 32, 33; Coder 2026-12-08).
CPU, small (four torch threads). A made-up R1 run holds the seed-0 initial weights (no training). Outputs go to a temporary folder. No result value of a
trained run is read.
  1 the passed files used are unchanged (SHA256SUMS_pm_eval, _pm_eval_v2, _pm_r1, _pm_train1, _pm_f2, _pm_e6); SHA256SUMS_pm_eval_v3 holds the new files;
    bash -n run_pm_eval_v3.sh; version 2's commands pass through (eval --help)
  2 vframe_eye of R1: 18 PNGs (3 sizes x steps 6, 9, 12 x model / Enc-Dec), frames.json with each PNG's sha256 and the run's; the model and Enc-Dec frames
    differ; a second run is refused; --out inside runs/ptc_mech/eval is refused
  3 eye_template: 45 frames, marks empty, not locked
  4 eye_read: all "꼴을 지킴" -> five passes, same; two step-12 "번짐" at one checkpoint in both -> that checkpoint fails in the result; one record differs at a
    checkpoint -> "읽지 못함 (두 눈 셈이 다름)"; the Analyst's row form reads the same and a stated pass that differs from the rule is listed; "조각남" with
    real_two_pieces true is not counted; an unlocked record, a missing step-12 mark and another row are refused
  5 run_pm_eval_v3.sh: vframe_eye with an unknown row stops; on another card it stops; eye_read writes <ROW>_s<SEED>_eye.json
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -p MemoryMax=8G python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python \
         results/ptc_mech/tests/test_pm_eval_v3.py
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PM = HERE.parent
ROOT = PM.parents[1]
PY = ROOT / "envs" / "dino_wm" / "bin" / "python"
REPO = ROOT / "thread0-clothsize"
base = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
TD = Path(tempfile.mkdtemp(prefix="pm_eval_v3_", dir=base))
FAILS, N = [], [0]


def sourced_env():
    p = subprocess.run(["bash", "-c", "source repro/env.sh >/dev/null 2>&1; env -0"], cwd=REPO, capture_output=True)
    env = dict(kv.split("=", 1) for kv in p.stdout.decode().split("\0") if "=" in kv)
    env.update(CUDA_VISIBLE_DEVICES="", DINO_WORK=str(ROOT), OMP_NUM_THREADS="4")
    return env


ENV = sourced_env()


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-600:]})" if info and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def run(args, cwd=REPO, env=None):
    p = subprocess.run([str(PY)] + [str(x) for x in args], cwd=cwd, capture_output=True, text=True, env=env or ENV)
    return p.returncode, p.stdout + p.stderr


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def t1():
    files = ["SHA256SUMS_pm_eval", "SHA256SUMS_pm_eval_v2", "SHA256SUMS_pm_r1", "SHA256SUMS_pm_train1", "SHA256SUMS_pm_f2", "SHA256SUMS_pm_e6", "SHA256SUMS_pm_eval_v3"]
    p = subprocess.run(["sha256sum", "-c"] + files, cwd=PM, capture_output=True, text=True)
    check("1 sha256 of the passed files and v3", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(PM / "SHA256SUMS_pm_eval_v3") if l.strip()}
    check("1 SHA256SUMS_pm_eval_v3 files", names == {"pm_eval_v3.py", "run_pm_eval_v3.sh", "tests/test_pm_eval_v3.py", "README_pm_eval_v3.md"}, names)
    check("1 bash -n run_pm_eval_v3.sh", subprocess.run(["bash", "-n", str(PM / "run_pm_eval_v3.sh")]).returncode == 0)
    rc, out = run([PM / "pm_eval_v3.py", "eval", "--help"])
    check("1 version 2's commands pass through", rc == 0 and "--max_eps" in out, out[-300:])


FAKE_RUN = r'''
import json, sys, torch
sys.path.insert(0, sys.argv[1])
row, run, cfg_src = sys.argv[2], sys.argv[3], sys.argv[4]
import pm_r1
P, LT, RT = pm_r1.setup()
from pathlib import Path
run = Path(run); run.mkdir(parents=True, exist_ok=True)
c = json.load(open(cfg_src)); c["arm"] = pm_r1.ARM[row]
(run / "config.json").write_text(json.dumps(c))
torch.save(LT.M.build("PT", pm_r1.ARM[row], 0).state_dict(), run / "weights_step61170.pt")
(run / "TRAIN_DONE").write_text("x\n")
print("made")
'''


def t2():
    import numpy as np
    from PIL import Image
    (TD / "fake_run.py").write_text(FAKE_RUN)
    run_dir = TD / "train_runs/ptc_mech/R1_s0"
    rc, out = run([TD / "fake_run.py", PM, "R1", run_dir, ROOT / "train_runs/cloth_mid4/PTC_s0/config.json"])
    check("2 R1 made-up run", rc == 0, out[-300:])
    o = TD / "vframe_eye"
    rc, out = run([PM / "pm_eval_v3.py", "vframe_eye", "--row", "R1", "--run", run_dir, "--step", "61170", "--out", o, "--device", "cpu"])
    d = o / "R1_s0_e30"
    pngs = sorted(p.name for p in d.glob("*.png")) if d.exists() else []
    want = sorted(f"{s}_row0_step{t:02d}_{k}.png" for s in ("ind", "a060", "a160") for t in (6, 9, 12) for k in ("model", "encdec"))
    fj = json.load(open(d / "frames.json")) if (d / "frames.json").exists() else {}
    check("2 vframe_eye: 18 PNGs and frames.json", rc == 0 and pngs == want and fj.get("png_sha256") == {p: sha(d / p) for p in want}
          and fj.get("config_sha256") == sha(run_dir / "config.json") and fj.get("weights_sha256") == sha(run_dir / "weights_step61170.pt"), out[-500:])
    if pngs == want:
        a = np.asarray(Image.open(d / "ind_row0_step12_model.png"))
        b = np.asarray(Image.open(d / "ind_row0_step12_encdec.png"))
        check("2 model and Enc-Dec frames differ", a.shape == b.shape and a.ndim == 3 and not np.array_equal(a, b))
    rc, out = run([PM / "pm_eval_v3.py", "vframe_eye", "--row", "R1", "--run", run_dir, "--step", "61170", "--out", o, "--device", "cpu"])
    check("2 a second run is refused", rc != 0 and "never overwritten" in out, out[-200:])
    rc, out = run([PM / "pm_eval_v3.py", "vframe_eye", "--row", "R1", "--run", run_dir, "--step", "61170", "--out", ROOT / "runs/ptc_mech/eval/x", "--device", "cpu"])
    check("2 --out inside eval/ is refused", rc != 0 and "apart from the numbers" in out and not (ROOT / "runs/ptc_mech/eval/x").exists(), out[-200:])


def record(path, by, marks=None, two=None, locked=True, row="R1", seed=0):
    rc, out = run([PM / "pm_eval_v3.py", "eye_template", "--row", row, "--seed", str(seed), "--by", by, "--out", path])
    r = json.load(open(path))
    for f in r["frames"]:
        f["mark"] = (marks or {}).get((f["ckpt"], f["size"], f["step"]), "꼴을 지킴")
        f["real_two_pieces"] = (two or {}).get((f["ckpt"], f["size"], f["step"]), False)
    if locked:
        r["locked_utc"] = "2026-12-08T06:00:00Z"
    Path(path).write_text(json.dumps(r, ensure_ascii=False))
    return r


def read(a, b, out, row="R1", seed=0):
    rc, txt = run([PM / "pm_eval_v3.py", "eye_read", "--row", row, "--seed", str(seed), "--a", a, "--b", b, "--out", out])
    return rc, (json.load(open(out)) if Path(out).exists() else {}), txt


def t3_4():
    e = TD / "eye"
    e.mkdir()
    rc, out = run([PM / "pm_eval_v3.py", "eye_template", "--row", "R1", "--seed", "0", "--by", "Engineer", "--out", e / "t.json"])
    t = json.load(open(e / "t.json"))
    check("3 eye_template", rc == 0 and len(t["frames"]) == 45 and all(f["mark"] is None for f in t["frames"]) and t["locked_utc"] is None
          and {f["ckpt"] for f in t["frames"]} == {26, 27, 28, 29, 30}, out[-200:])
    record(e / "a1.json", "Engineer")
    record(e / "b1.json", "Analyst")
    rc, r, out = read(e / "a1.json", e / "b1.json", e / "r1.json")
    check("4 all keep shape: five passes, same", rc == 0 and r["same_checkpoint_passes"] is True and r["result"] == {str(k): True for k in range(26, 31)}
          and r["frame_mark_agreement"] == 1.0, out[-300:])
    bad = {(27, "ind", 12): "번짐", (27, "a060", 12): "번짐"}
    record(e / "a2.json", "Engineer", bad)
    record(e / "b2.json", "Analyst", {**bad, (27, "a160", 6): "조각남"})
    rc, r, out = read(e / "a2.json", e / "b2.json", e / "r2.json")
    check("4 two step-12 번짐 -> checkpoint 27 fails, same", rc == 0 and r["result"] == {"26": True, "27": False, "28": True, "29": True, "30": True}
          and abs(r["frame_mark_agreement"] - 44 / 45) < 1e-12, (r.get("result"), out[-200:]))
    b2 = json.load(open(e / "b2.json"))
    rowform = {"R1": {"by": "Analyst", "locked_utc": b2["locked_utc"], "checkpoints": {}}}
    for f in b2["frames"]:
        c = rowform["R1"]["checkpoints"].setdefault(f"R1_s0_e{f['ckpt']}", {"pass": f["ckpt"] != 26, "frames": {}})
        c["frames"][f"{f['size']}_step{f['step']:02d}"] = {"mark": f["mark"], "real_two_pieces": f["real_two_pieces"]}
    (e / "b2_row.json").write_text(json.dumps(rowform, ensure_ascii=False))
    rc, r, out = read(e / "a2.json", e / "b2_row.json", e / "r2row.json")
    check("4 row form (the Analyst's file) reads the same; a stated pass that differs is listed", rc == 0
          and r["result"] == {"26": True, "27": False, "28": True, "29": True, "30": True} and r["stated_pass_differs"] == {"a": [], "b": [26, 27]}, (r.get("result"), r.get("stated_pass_differs"), out[-300:]))
    rc, r, out = read(e / "a2.json", e / "b1.json", e / "r3.json")
    check("4 records differ at a checkpoint -> 읽지 못함", rc == 0 and r["same_checkpoint_passes"] is False and r["result"] == "읽지 못함 (두 눈 셈이 다름)", out[-200:])
    pieces = {(28, "ind", 12): "조각남", (28, "a160", 12): "조각남"}
    record(e / "a4.json", "Engineer", pieces, two={(28, "ind", 12): True})
    record(e / "b4.json", "Analyst", pieces, two={(28, "ind", 12): True})
    rc, r, out = read(e / "a4.json", e / "b4.json", e / "r4.json")
    check("4 조각남 with a two-piece Enc-Dec is not counted", rc == 0 and r["result"]["28"] is True and r["counted_step12"]["a"]["28"] == ["a160"], (r.get("result"), out[-200:]))
    record(e / "a5.json", "Engineer", locked=False)
    rc, r, out = read(e / "a5.json", e / "b1.json", e / "r5.json")
    check("4 an unlocked record is refused", rc != 0 and "not locked" in out and not (e / "r5.json").exists(), out[-200:])
    record(e / "a6.json", "Engineer", {(29, "a060", 12): None})
    rc, r, out = read(e / "a6.json", e / "b1.json", e / "r6.json")
    check("4 a missing step-12 mark is refused", rc != 0 and "no mark" in out, out[-200:])
    record(e / "a7.json", "Engineer", row="F2b")
    rc, r, out = read(e / "a7.json", e / "b1.json", e / "r7.json")
    check("4 another row is refused", rc != 0 and "not R1" in out, out[-200:])


FAKE = '''#!/usr/bin/env bash
if [ "$1" = "-c" ]; then case "$2" in *get_device_name*) echo "${FAKE_GPU:-NVIDIA GeForce RTX 3060}"; exit 0 ;; esac; fi
exec __PY__ "$@"
'''


def t5():
    fake = TD / "fakepy"
    fake.write_text(FAKE.replace("__PY__", str(PY)))
    fake.chmod(0o755)
    w = TD / "w"
    (w / "results").mkdir(parents=True)
    for name in ("ptc_mech", "cloth_mid4", "lc6_patch", "ptc_split"):
        os.symlink(ROOT / "results" / name, w / "results" / name)
    os.symlink(REPO, w / "thread0-clothsize")
    env = dict(ENV, DINO_WORK=str(w), PM_PY=str(fake))
    sh = str(PM / "run_pm_eval_v3.sh")
    msg = lambda: (w / "runs/ptc_mech/EVAL_FAILED").read_text() if (w / "runs/ptc_mech/EVAL_FAILED").exists() else ""
    p = subprocess.run(["bash", sh, "vframe_eye", "R9", "0"], capture_output=True, text=True, env=dict(env, FAKE_GPU="NVIDIA GeForce RTX 3090 Ti"))
    check("5 vframe_eye unknown row stops", p.returncode != 0 and "unknown row" in msg(), msg())
    p = subprocess.run(["bash", sh, "vframe_eye", "R1", "0"], capture_output=True, text=True, env=env)
    check("5 vframe_eye on another card stops", p.returncode != 0 and "3090 Ti" in msg(), msg())
    p = subprocess.run(["bash", sh, "eye_read", "R1", "0", str(TD / "eye/a2.json"), str(TD / "eye/b2.json")], capture_output=True, text=True, env=env)
    o = w / "runs/ptc_mech/vframe_eye/R1_s0_eye.json"
    check("5 eye_read through the runner", p.returncode == 0 and o.exists() and json.load(open(o))["result"]["27"] is False, p.stdout[-300:] + msg())


try:
    for t in (t1, t2, t3_4, t5):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
