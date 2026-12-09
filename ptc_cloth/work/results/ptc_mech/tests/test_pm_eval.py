"""Test of the evaluation of the self-fed rows and V-frame (pm_eval.py, run_pm_eval.sh; design results/lab/design/20261208_ptc_mechanism/design.md 4.1, 6.1, 16.1,
16.6; Coder 2026-12-08). CPU, small (2 episodes per set, four torch threads); the real evaluation tokens, actions, counts, decoders and C/M configs. Made-up runs
hold the seed-0 initial weights of each row (no training). Outputs go to a temporary folder (run_test_clean.py, disk). No result value of a trained run is read.
  1 the passed files used are unchanged (SHA256SUMS_pm_train1, _pm_f2, _pm_e6; cloth_mid4 m4_m_v2, m4_m, m4_stage1; lc6_patch stage0, stage1, stage3_v3);
    SHA256SUMS_pm_eval holds the new files; run_pm_eval.sh passes bash -n
  2 components(): one blob 1; two blobs each >= 5 % 2; a speck under 5 % not counted; diagonal contact one component (8-connectivity); an empty mask 0;
    the closing (design 23) joins two blobs 2 pixels apart (2 without it) and keeps blobs 8 pixels apart as 2
  3 eval of E3, F2a and E6 (lc6p_eval after the row's setup, --max_eps 2): the file has the keys of the mid4 PT-C file (but the row-50 video keys, absent with
    2 episodes), meta arm is the row's; z1/copy of every set (the real frames only) equals C mid4 seed 0's file for the same episodes within 1e-4 relative (same frames
    and space; that file was made on the GPU, this one on the CPU)
  4 vframe of F2a (--max_eps 2): n/<size> and n_real/<size> of shape (2, 3), the json with frames 18; the nine PNGs in the --png folder; a --png inside the
    numbers' folder is refused; an existing label is refused
  5 vsample writes 40 plain PNGs (A, B) and a json without counts; vsample_c (one run, one set, 2 rows) writes plain frames and sheets; vcheck needs the
    eye-count files of A and B; equal counts of A, B and C pass; without C it does not pass; one different count fails; a changed PNG is refused
  6 collect writes components.npz (n/<label>/<size>, n_real/<size>) and components.json with auto_used (true; false with --auto_used false)
  7 run_pm_eval.sh: another card stops; an unknown row stops; a diverged run (status.json) is skipped with its marker; a run without TRAIN_DONE stops
usage: CUDA_VISIBLE_DEVICES= python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python results/ptc_mech/tests/test_pm_eval.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PM = HERE.parent
ROOT = PM.parents[1]
PY = ROOT / "envs" / "dino_wm" / "bin" / "python"
REPO = ROOT / "thread0-clothsize"
base = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
TD = Path(tempfile.mkdtemp(prefix="pm_eval_", dir=base))
FAILS, N = [], [0]
def sourced_env():
    """the environment of repro/env.sh (the evaluation imports need its library paths), as the runner gets it"""
    p = subprocess.run(["bash", "-c", "source repro/env.sh >/dev/null 2>&1; env -0"], cwd=REPO, capture_output=True)
    env = dict(kv.split("=", 1) for kv in p.stdout.decode().split("\0") if "=" in kv)
    env.update(CUDA_VISIBLE_DEVICES="", DINO_WORK=str(ROOT), OMP_NUM_THREADS="4")
    return env


ENV = sourced_env()
REF_C = ROOT / "runs/cloth_mid4/eval/PTC_s0_e30.npz"


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-600:]})" if info and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def run(args, cwd=REPO, env=None):
    p = subprocess.run([str(PY)] + [str(x) for x in args], cwd=cwd, capture_output=True, text=True, env=env or ENV)
    return p.returncode, p.stdout + p.stderr


def t1():
    for d, files in ((PM, ["SHA256SUMS_pm_train1", "SHA256SUMS_pm_f2", "SHA256SUMS_pm_e6", "SHA256SUMS_pm_eval"]),
                     (ROOT / "results/cloth_mid4", ["SHA256SUMS_m4_m_v2", "SHA256SUMS_m4_m", "SHA256SUMS_m4_stage1"]),
                     (ROOT / "results/lc6_patch", ["SHA256SUMS_stage0", "SHA256SUMS_stage1", "SHA256SUMS_stage3_v3"])):
        p = subprocess.run(["sha256sum", "-c"] + files, cwd=d, capture_output=True, text=True)
        check(f"1 {d.name} {' '.join(files)}", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(PM / "SHA256SUMS_pm_eval") if l.strip()}
    check("1 SHA256SUMS_pm_eval files", names == {"pm_eval.py", "run_pm_eval.sh", "tests/test_pm_eval.py", "README_pm_eval.md"}, names)
    check("1 bash -n run_pm_eval.sh", subprocess.run(["bash", "-n", str(PM / "run_pm_eval.sh")]).returncode == 0)


COMP = r'''
import json, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
import pm_eval as X
m = np.zeros((40, 40), bool)
r = {"empty": X.components(m)}
m[5:15, 5:15] = True
r["one"] = X.components(m)
m2 = m.copy(); m2[25:35, 25:35] = True
r["two"] = X.components(m2)
m3 = m.copy(); m3[30, 30] = True
r["speck"] = X.components(m3)
m4 = np.zeros((40, 40), bool); m4[5:15, 5:15] = True; m4[15:25, 15:25] = True
r["diagonal"] = X.components(m4)
g2 = np.zeros((40, 60), bool); g2[5:25, 5:25] = True; g2[5:25, 27:47] = True
r["gap2_closed"] = X.components(g2)
r["gap2_no_closing"] = X.components(g2, close=0)
g8 = np.zeros((40, 60), bool); g8[5:25, 5:22] = True; g8[5:25, 30:47] = True
r["gap8"] = X.components(g8)
print("RESULT " + json.dumps(r))
'''


def t2():
    (TD / "comp.py").write_text(COMP)
    rc, out = run([TD / "comp.py", PM])
    line = [l for l in out.split("\n") if l.startswith("RESULT ")]
    r = json.loads(line[-1][7:]) if line else {}
    check("2 components", r == {"empty": 0, "one": 1, "two": 2, "speck": 1, "diagonal": 1, "gap2_closed": 1, "gap2_no_closing": 2, "gap8": 2}, (r, out[-300:]))


FAKE_RUN = r'''
import json, sys, torch
sys.path.insert(0, sys.argv[1])
row, run, cfg_src = sys.argv[2], sys.argv[3], sys.argv[4]
import importlib
mod = importlib.import_module({"E3": "pm_e3", "F2a": "pm_f2", "E6": "pm_e6"}[row])
res = mod.setup()
LT = res[1]
from pathlib import Path
run = Path(run); run.mkdir(parents=True, exist_ok=True)
c = json.load(open(cfg_src)); c["arm"] = row
(run / "config.json").write_text(json.dumps(c))
torch.save(LT.M.build("PT", row, 0).state_dict(), run / "weights_step61170.pt")
(run / "TRAIN_DONE").write_text("x\n")
print("made")
'''


def keys(p):
    return {x[:-4] for x in zipfile.ZipFile(p).namelist()}


def t3():
    (TD / "fake_run.py").write_text(FAKE_RUN)
    ref = keys(REF_C) - {k for k in keys(REF_C) if k.startswith("video_tokens/") and k.endswith("/50")}
    import numpy as np
    zc = np.load(REF_C)
    for row, src in (("E3", "train_runs/cloth_mid4/PTC_s0"), ("F2a", "train_runs/cloth_mid4/PTC_s0"), ("E6", "train_runs/cloth_mid4/M_s0")):
        run_dir = TD / "train_runs/ptc_mech" / f"{row}_s0"
        rc, out = run([TD / "fake_run.py", PM, row, run_dir, ROOT / src / "config.json"])
        check(f"3 {row} made-up run", rc == 0, out[-400:])
        o = TD / "eval" / f"{row}_s0_e30.npz"
        rc, out = run([PM / "pm_eval.py", "eval", "--row", row, "--run", run_dir, "--step", "61170", "--out", o, "--device", "cpu", "--max_eps", "2"])
        check(f"3 {row} eval ran", rc == 0 and o.exists(), out[-500:])
        if not o.exists():
            continue
        k = keys(o)
        check(f"3 {row} keys of the mid4 PT-C file", k == ref, sorted(k ^ ref)[:6])
        z = np.load(o)
        meta = json.loads(str(z["meta"]))
        check(f"3 {row} meta arm", meta["arm"] == row, meta.get("arm"))
        sets = [x[len("z1/copy/"):] for x in ref if x.startswith("z1/copy/")]
        worst = max(float(np.nanmax(np.abs(z[f"z1/copy/{s}"][:2] - zc[f"z1/copy/{s}"][:2]) / np.abs(zc[f"z1/copy/{s}"][:2]))) for s in sets)
        nan_same = all(np.array_equal(np.isnan(z[f"z1/copy/{s}"][:2]), np.isnan(zc[f"z1/copy/{s}"][:2])) for s in sets)
        check(f"3 {row} z1/copy equals C's file within 1e-4 (real frames; C's file was made on the GPU)", nan_same and worst <= 1e-4, worst)


def t4():
    run_dir = TD / "train_runs/ptc_mech/F2a_s0"
    vf, png = TD / "vframe", TD / "vframe_png/F2a_s0_e30"
    rc, out = run([PM / "pm_eval.py", "vframe", "--row", "F2a", "--run", run_dir, "--step", "61170", "--out_dir", vf, "--png", png, "--device", "cpu", "--max_eps", "2"])
    check("4 vframe ran", rc == 0 and (vf / "F2a_s0_e30.npz").exists(), out[-500:])
    if not (vf / "F2a_s0_e30.npz").exists():
        return
    import numpy as np
    z = np.load(vf / "F2a_s0_e30.npz")
    check("4 shapes", all(z[f"{k}/{s}"].shape == (2, 3) for k in ("n", "n_real") for s in ("ind", "a060", "a160")), z.files)
    r = json.load(open(vf / "F2a_s0_e30.json"))
    check("4 json", r["frames"] == 18 and "passed" in r and r["steps"] == [6, 9, 12], r)
    check("4 PNGs", sorted(p.name for p in png.iterdir()) == sorted(f"{s}_row0_step{t:02d}.png" for s in ("ind", "a060", "a160") for t in (6, 9, 12)))
    rc, out = run([PM / "pm_eval.py", "vframe", "--row", "F2a", "--run", run_dir, "--step", "61170", "--out_dir", vf, "--device", "cpu", "--max_eps", "2"])
    check("4 an existing label is refused", rc != 0 and "never overwritten" in out, out[-200:])
    vf2 = TD / "vf2"
    rc, out = run([PM / "pm_eval.py", "vframe", "--row", "F2a", "--run", run_dir, "--step", "61170", "--out_dir", vf2, "--png", vf2 / "png", "--device", "cpu",
                   "--max_eps", "2"])
    check("4 a PNG folder inside the numbers' folder is refused", rc != 0 and "apart" in out, out[-200:])


def t5_6():
    vf, fr = TD / "vframe", TD / "vcheck_frames"
    rc, out = run([PM / "pm_eval.py", "vsample", "--out", fr, "--device", "cpu"])
    vs = json.load(open(fr / "vsample.json")) if (fr / "vsample.json").exists() else {}
    check("5 vsample: 40 plain PNGs and a json without counts", rc == 0 and len(vs.get("png_sha256", {})) == 40
          and len(list((fr / "A").glob("*.png"))) == 20 and len(list((fr / "B").glob("*.png"))) == 20
          and not any(k in json.dumps(vs) for k in ('"code"', '"counts"', '"components"')), out[-300:])
    rc, out = run([PM / "pm_eval.py", "vsample", "--out", fr, "--device", "cpu"])
    check("5 vsample never overwrites", rc != 0 and "never overwritten" in out, out[-200:])
    rc, out = run([PM / "pm_eval.py", "vcheck", "--sample_dir", fr, "--out", vf / "v_check0.json"])
    check("5 vcheck needs both eye-count files", rc != 0 and not (vf / "v_check0.json").exists(), out[-200:])
    rc, out = run([PM / "pm_eval.py", "vsample_c", "--out", fr, "--device", "cpu", "--max_runs", "1", "--max_sets", "1", "--max_eps", "2"])
    vc = json.load(open(fr / "vsample_c.json")) if (fr / "vsample_c.json").exists() else {}
    check("5 vsample_c: plain frames and sheets, a json without counts", rc == 0 and len(vc.get("png_sha256", {})) == 14
          and len(list((fr / "C_sheets/PTB_s0/nine_ind").glob("row*.png"))) == 2 and "sets_in_range" in vc
          and not any(k in json.dumps(vc) for k in ('"code"', '"counts"', '"components"')), out[-300:])
    probe = TD / "probe.py"
    probe.write_text(VC_PROBE)
    rc, out = run([probe, PM, fr])
    line = [l for l in out.split("\n") if l.startswith("RESULT ")]
    code = json.loads(line[-1][7:]) if line else {}
    check("5 code counts read for the test", rc == 0 and len(code.get("A", [])) == 20 and len(code.get("B", [])) == 20, out[-300:])
    if code:
        for smp in ("A", "B"):
            (TD / f"eye_{smp}.json").write_text(json.dumps({"counts": [{"row": r, "step": s_, "pieces_by_eye": n} for r, s_, n in code[smp]]}))
        cc = code.get("C", [])
        (TD / "eye_C.json").write_text(json.dumps({"counts": [{"run": "PTB_s0", "set": "nine/ind", "row": r, "step": s_, "pieces_by_eye": n} for r, s_, n in cc]}))
        rc, out = run([PM / "pm_eval.py", "vcheck", "--sample_dir", fr, "--human_a", TD / "eye_A.json", "--human_b", TD / "eye_B.json", "--human_c", TD / "eye_C.json",
                       "--out", vf / "v_check.json"])
        check("5 equal eye counts (A, B, C) pass", rc == 0 and json.load(open(vf / "v_check.json"))["passed"] is True and len(cc) == 2, out[-200:])
        rc, out = run([PM / "pm_eval.py", "vcheck", "--sample_dir", fr, "--human_a", TD / "eye_A.json", "--human_b", TD / "eye_B.json", "--out", vf / "v_check_noc.json"])
        check("5 without sample C it does not pass (design 26)", rc == 3 and json.load(open(vf / "v_check_noc.json"))["passed"] is False, out[-200:])
        other = [list(x) for x in code["B"]]
        other[0][2] += 1
        (TD / "eye_B2.json").write_text(json.dumps({"counts": [{"row": r, "step": s_, "pieces_by_eye": n} for r, s_, n in other]}))
        rc, out = run([PM / "pm_eval.py", "vcheck", "--sample_dir", fr, "--human_a", TD / "eye_A.json", "--human_b", TD / "eye_B2.json", "--human_c", TD / "eye_C.json",
                       "--out", vf / "v_check2.json"])
        r2 = json.load(open(vf / "v_check2.json"))
        check("5 one different count fails (code less than eye in B)", rc == 3 and r2["passed"] is False and r2["samples"]["B"]["code_less_than_eye"] == 1, out[-200:])
        f0 = fr / "B" / "row0_step09.png"
        b0 = f0.read_bytes()
        f0.write_bytes(b0[:-1] + bytes([b0[-1] ^ 1]))
        rc, out = run([PM / "pm_eval.py", "vcheck", "--sample_dir", fr, "--human_a", TD / "eye_A.json", "--human_b", TD / "eye_B.json", "--human_c", TD / "eye_C.json",
                       "--out", vf / "v_check3.json"])
        check("5 a changed PNG is refused", rc != 0 and "sha256 differs" in out, out[-200:])
        f0.write_bytes(b0)
    rc, out = run([PM / "pm_eval.py", "collect", "--dir", vf])
    import numpy as np
    ok = (vf / "components.npz").exists() and (vf / "components.json").exists()
    z = np.load(vf / "components.npz") if ok else None
    cj = json.load(open(vf / "components.json")) if ok else {}
    check("6 collect", rc == 0 and ok and "n/F2a_s0_e30/ind" in z.files and "n_real/ind" in z.files and "F2a_s0_e30" in cj["labels"] and cj["auto_used"] is True, out[-300:])
    rc, out = run([PM / "pm_eval.py", "collect", "--dir", vf, "--auto_used", "false"])
    check("6 collect --auto_used false", rc == 0 and json.load(open(vf / "components.json"))["auto_used"] is False, out[-200:])


VC_PROBE = r'''
import json, sys
import numpy as np
from pathlib import Path
from PIL import Image
sys.path.insert(0, sys.argv[1])
import pm_eval as X
sd = Path(sys.argv[2])
out = {}
for smp, steps in X.SAMPLES.items():
    out[smp] = []
    for i in range(10):
        for s in steps:
            u = np.asarray(Image.open(sd / smp / f"row{i}_step{s:02d}.png").convert("RGB"))
            out[smp].append([i, s, X.components(X.masks(u[None])[0])])
out["C"] = []
if (sd / "C" / "PTB_s0" / "nine_ind").exists():
    for i in range(2):
        u = np.asarray(Image.open(sd / "C" / "PTB_s0" / "nine_ind" / f"row{i}_step12.png").convert("RGB"))
        out["C"].append([i, 12, X.components(X.masks(u[None])[0])])
print("RESULT " + json.dumps(out))
'''


FAKE = '''#!/usr/bin/env bash
if [ "$1" = "-c" ]; then case "$2" in *get_device_name*) echo "${FAKE_GPU:-NVIDIA GeForce RTX 3060}"; exit 0 ;; esac; fi
exec __PY__ "$@"
'''


def t7():
    fake = TD / "fakepy"
    fake.write_text(FAKE.replace("__PY__", str(PY)))
    fake.chmod(0o755)
    w = TD / "w"
    (w / "results").mkdir(parents=True)
    for name in ("ptc_mech", "cloth_mid4", "lc6_patch"):
        os.symlink(ROOT / "results" / name, w / "results" / name)
    os.symlink(REPO, w / "thread0-clothsize")
    env = dict(ENV, DINO_WORK=str(w), PM_PY=str(fake))
    sh = str(PM / "run_pm_eval.sh")
    p = subprocess.run(["bash", sh, "eval", "E3", "0"], capture_output=True, text=True, env=env)
    msg = (w / "runs/ptc_mech/EVAL_FAILED").read_text() if (w / "runs/ptc_mech/EVAL_FAILED").exists() else ""
    check("7 another card stops", p.returncode != 0 and "3090 Ti" in msg, p.stdout[-300:] + msg)
    p = subprocess.run(["bash", sh, "eval", "E9", "0"], capture_output=True, text=True, env=dict(env, FAKE_GPU="NVIDIA GeForce RTX 3090 Ti"))
    msg = (w / "runs/ptc_mech/EVAL_FAILED").read_text() if (w / "runs/ptc_mech/EVAL_FAILED").exists() else ""
    check("7 unknown row stops", p.returncode != 0 and "unknown row" in msg, msg)
    (w / "runs/ptc_mech/e3_s0").mkdir(parents=True)
    (w / "runs/ptc_mech/e3_s0/status.json").write_text(json.dumps({"diverged": ["E3_s0"]}))
    p = subprocess.run(["bash", sh, "eval", "E3", "0"], capture_output=True, text=True, env=dict(env, FAKE_GPU="NVIDIA GeForce RTX 3090 Ti"))
    check("7 diverged run skipped", p.returncode == 0 and (w / "runs/ptc_mech/EVAL_E3_s0_DIVERGED").exists() and not (w / "runs/ptc_mech/eval").exists(),
          p.stdout[-300:])
    p = subprocess.run(["bash", sh, "eval", "F2a", "0"], capture_output=True, text=True, env=dict(env, FAKE_GPU="NVIDIA GeForce RTX 3090 Ti"))
    msg = (w / "runs/ptc_mech/EVAL_FAILED").read_text() if (w / "runs/ptc_mech/EVAL_FAILED").exists() else ""
    check("7 no TRAIN_DONE stops", p.returncode != 0 and "TRAIN_DONE" in msg, msg)


try:
    for t in (t1, t2, t3, t4, t5_6, t7):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
