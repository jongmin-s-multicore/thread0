"""Test of sand_train_tf_v2.py and run_sand_train_tf_v2.sh (design 20261209_multi_amount 38; Coder0 2026-12-09): the tests of sand_train_tf.py's
version run through the v2 files, and 7: V-pair's momentum_weight check on made-up config files. CPU, dino_wm env, cwd thread0-clothsize: made-up
a100_train episodes (65-frame 64 x 64 mp4), outputs in a temporary folder. No result value is printed (parameter counts, shapes and pass flags only).
  1 SHA256SUMS_sand_train_tf, SHA256SUMS_sand_prep, ptc_split's rs_train.py / rs_models.py lines; bash -n
  2 the row's inputs (sand_prep roots, actions, cache; sand_train stats) and the sand PT-C reference run of seed 0 (3 steps)
  3 the runner end to end with the real code on the CPU (a python shim adds the small settings): info, V-tf, bench, training, V-pair, DONE marker; config arm TF,
    row, the code sha; parameters equal PT-C's; V-tf's four checks true
  4 the trained weights load strictly into rs_models.build("PT","TF") and lc6p_models.build("PT","C"); they differ from the PT-C run's (the loss differs)
  5 V-pair fails against a PT-C of seed 1 and against a reference with another lr; train refuses --arm C and --kind PV
  6 the runner with a fake python: missing PT-C reference fails before anything runs; a failing V-pair stops the training and writes FAILED; seed 1 uses
    PTCTF_sand_<row>_s1 and <row>_ptctf_s1_*; last.pt gives --resume; NONFINITE gives DIVERGED; bad row / seed exit 2
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=10G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
         envs/dino_wm/bin/python results/sand_sim/tests/test_sand_train_tf_v2.py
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
SS = HERE.parent
ROOT = SS.parents[1]
PY = ROOT / "envs" / "dino_wm" / "bin" / "python"
REPO = ROOT / "thread0-clothsize"
TD = Path(tempfile.mkdtemp(prefix="sand_tf_", dir=os.environ.get("TMPDIR") or None))
RAW, STORE = TD / "raw", TD / "store"
WROOT = TD / "root"                     # the runner's root: its own runs/ and train_runs/, the code through links
FAILS, N = [], [0]
SMALL = ["--batch", "2", "--steps", "3", "--ckpt_steps", "3", "--device", "cpu", "--workers", "0", "--val_every", "1000", "--save_every", "1000", "--log_every", "1"]


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-900:]})" if info and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def sourced_env():
    p = subprocess.run(["bash", "-c", "source repro/env.sh >/dev/null 2>&1; env -0"], cwd=REPO, capture_output=True)
    env = dict(kv.split("=", 1) for kv in p.stdout.decode().split("\0") if "=" in kv)
    env = {k: v for k, v in env.items() if not k.startswith(("SS_", "SAND_"))}
    env.update(CUDA_VISIBLE_DEVICES="", DINO_WORK=str(ROOT), OMP_NUM_THREADS="8", SAND_RAW=str(RAW), SAND_STORE=str(STORE), PYTHONDONTWRITEBYTECODE="1")
    return env


ENV = sourced_env()


def run(args, code=None):
    cmd = [str(PY)] + (["-c", code] if code else []) + [str(x) for x in args]
    return subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, env=ENV)


def tf(*args):
    return run([SS / "sand_train_tf_v2.py", *args])


def res(p):
    line = [l for l in p.stdout.split("\n") if l.startswith("RESULT ")]
    return json.loads(line[-1][7:]) if line else {"stderr": p.stderr[-800:]}


def js(p):
    return json.load(open(p)) if Path(p).exists() else {}


def t1():
    for s in ("SHA256SUMS_sand_train_tf_v2", "SHA256SUMS_sand_train_tf", "SHA256SUMS_sand_prep"):
        p = subprocess.run(["sha256sum", "-c", s], cwd=SS, capture_output=True, text=True)
        check(f"1 {s}", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(SS / "SHA256SUMS_sand_train_tf_v2") if l.strip()}
    check("1 files", names == {"sand_train_tf_v2.py", "run_sand_train_tf_v2.sh", "tests/test_sand_train_tf_v2.py", "README_sand_train_tf_v2.md"}, names)
    p = subprocess.run(["bash", "-c", "grep -E ' (rs_train|rs_models)\\.py$' SHA256SUMS | sha256sum -c -"], cwd=ROOT / "results" / "ptc_split", capture_output=True, text=True)
    check("1 rs_train.py and rs_models.py unchanged; bash -n", p.returncode == 0 and p.stdout.count(": OK") == 2
          and subprocess.run(["bash", "-n", str(SS / "run_sand_train_tf_v2.sh")]).returncode == 0, p.stdout + p.stderr)


def ptc(out, seed, *more):
    return run([SS / "sand_train.py", "train", "--row", "single", "--kind", "PT", "--arm", "C", "--seed", seed, "--clip", "13", "--out", out, *SMALL, *more])


def t2():
    import torch
    rng = np.random.default_rng(0)
    d = RAW / "a100_train"
    d.mkdir(parents=True)
    recs = []
    for i in range(3):
        fr = np.full((65, 64, 64, 3), 200, np.uint8)
        for t in range(65):
            fr[t, 20:40, 10 + t // 3 + i: 30 + t // 3 + i] = (165, 156, 124)
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "64x64", "-r", "16", "-i", "-", "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", str(d / f"episode_{i:05d}.mp4")], input=fr.tobytes(), check=True)
        recs.append({"video_path": f"episode_{i:05d}.mp4", "actions": torch.from_numpy(rng.normal(size=(64, 3)).astype(np.float32) * 0.05), "length": 65,
                     "amount": 1.0, "n_particles": 100, "seed": i})
    torch.save(recs, d / "metadata.pt")
    r = [run([SS / "sand_prep.py", "roots", "--row", "single", "--max_eps", 3]), run([SS / "sand_prep.py", "actions", "--row", "single"]),
         run([SS / "sand_prep.py", "cache", "--row", "single", "--device", "cpu", "--workers", 0]), run([SS / "sand_train.py", "stats", "--row", "single"])]
    check("2 inputs of the row", all(p.returncode == 0 for p in r), "".join(p.stderr[-300:] for p in r if p.returncode))
    (WROOT / "results").mkdir(parents=True)
    for n in ("sand_sim", "ptc_split"):
        (WROOT / "results" / n).symlink_to(ROOT / "results" / n)
    p = ptc(WROOT / "train_runs/multi_amount/PTC_sand_single_s0", 0)
    check("2 sand PT-C reference run (3 steps)", p.returncode == 0, p.stderr[-900:])


def shim(path, body):
    path.write_text("#!/usr/bin/env python3\n" + body)
    path.chmod(0o755)
    return path


def runner(args, root=WROOT, **extra):
    env = dict(ENV, SS_ROOT=str(root), SS_SKIP_ENV="1", SS_POLL="1")
    env.update(extra)
    return subprocess.run(["bash", str(SS / "run_sand_train_tf_v2.sh"), *args], cwd=REPO, capture_output=True, text=True, env=env)


def t3():
    small = " ".join(SMALL)
    py = shim(TD / "py_small", f'import os, sys\na = sys.argv[1:]\nif len(a) > 1 and a[1] == "train":\n    a += "{small}".split()\n'
                               f'if len(a) > 1 and a[1] == "bench":\n    a += ["--steps", "3", "--batch", "2", "--device", "cpu", "--workers", "0"]\n'
                               f'os.execv("{PY}", ["{PY}"] + a)\n')
    p = runner(["single"], SS_PY=str(py))
    out, chk = WROOT / "train_runs/multi_amount/PTCTF_sand_single_s0", WROOT / "runs/sand_sim/train_tf/single_s0"
    check("3 runner exits 0 and writes single_ptctf_DONE", p.returncode == 0 and (WROOT / "runs/sand_sim/train/single_ptctf_DONE").exists(),
          p.stdout[-700:] + p.stderr[-700:])
    c, c0 = js(out / "config.json"), js(WROOT / "train_runs/multi_amount/PTC_sand_single_s0/config.json")
    check("3 config: arm TF, row, code sha; weights, TRAIN_DONE, sand_inputs.json", c.get("arm") == "TF" and "PT-C-TF" in c.get("row", "")
          and {"sand_train_tf.py", "rs_train.py", "rs_models.py"} <= set(c.get("code_sha256", {})) and (out / "weights_step3.pt").exists()
          and (out / "TRAIN_DONE").exists() and (out / "sand_inputs.json").exists(), c.get("arm"))
    info, vtf, vp = js(chk / "info.json"), js(chk / "v_tf.json"), js(chk / "v_pair.json")
    check("3 info passed; parameters equal PT-C's", info.get("passed") is True and info.get("parameters") == c0.get("parameters") == c.get("parameters"),
          (info.get("parameters"), c0.get("parameters")))
    print(f"     parameters {c.get('parameters')}")
    check("3 V-tf: first input, real inputs, own prediction in the self-fed loss, first-step terms", vtf.get("passed") is True
          and all(vtf.get(k) is True for k in ("frame4_input_equal_self_fed", "tf_inputs_real_frames", "self_fed_inputs_own_prediction_from_frame5", "first_step_terms_equal"))
          and vtf.get("terms") == 7, {k: v for k, v in vtf.items() if isinstance(v, bool)})
    check("3 V-pair is v2's: momentum_weight equal, not an allowed key; no .part left", vp.get("momentum_weight_equal") is True
          and "momentum_weight" not in vp.get("allowed_keys", ["momentum_weight"]) and not list(chk.glob("*.part")), vp)
    check("3 V-pair passed; bench written", vp.get("passed") is True and vp.get("config_keys_not_allowed") == [] and (chk / "bench.json").exists(), vp)
    p = runner(["single"], SS_PY=str(py))
    check("3 a second call does nothing", p.returncode == 0 and "done already" in p.stdout, p.stdout[-300:])


def t4():
    code = r'''
import json, sys, torch
sys.path.insert(0, sys.argv[1])
import sand_train as ST
_, _, M = ST.swap("single")
sys.path.insert(0, sys.argv[2])
import rs_models as R
a = torch.load(sys.argv[3], map_location="cpu", weights_only=True)
b = torch.load(sys.argv[4], map_location="cpu", weights_only=True)
m = R.build("PT", "TF", None); m.load_state_dict(a, strict=True)
M.build("PT", "C", None).load_state_dict(a, strict=True)
print("RESULT " + json.dumps({"arm": m.arm, "keys": sorted(a) == sorted(b), "differ": any(not torch.equal(a[k], b[k]) for k in a)}))
'''
    x = res(run([SS, ROOT / "results/ptc_split", WROOT / "train_runs/multi_amount/PTCTF_sand_single_s0/weights_step3.pt",
                 WROOT / "train_runs/multi_amount/PTC_sand_single_s0/weights_step3.pt"], code))
    check("4 weights load into both builders; same keys as PT-C, other values", x.get("arm") == "TF" and x.get("keys") is True and x.get("differ") is True, x)


def t5():
    out = WROOT / "train_runs/multi_amount/PTCTF_sand_single_s0"
    r1 = TD / "ptc_s1"
    p = ptc(r1, 1)
    v = tf("vpair", "--run", out, "--ref", r1, "--out", TD / "vp1.json")
    check("5 V-pair fails against a PT-C of seed 1", p.returncode == 0 and v.returncode == 3 and js(TD / "vp1.json").get("passed") is False
          and js(TD / "vp1.json").get("shared_tensors_equal") is False, p.stderr[-200:] + v.stdout[-300:])
    bad = TD / "ptc_lr"
    shutil.copytree(WROOT / "train_runs/multi_amount/PTC_sand_single_s0", bad, ignore=shutil.ignore_patterns("*.pt"))
    c = js(bad / "config.json")
    c["lr"] = c["lr"] * 2
    (bad / "config.json").write_text(json.dumps(c))
    v = tf("vpair", "--run", out, "--ref", bad, "--out", TD / "vp2.json")
    check("5 V-pair fails on another lr", v.returncode == 3 and js(TD / "vp2.json").get("config_keys_not_allowed") == ["lr"], v.stdout[-300:] + v.stderr[-300:])
    a = tf("train", "--row", "single", "--kind", "PT", "--arm", "C", "--seed", 0, "--batch", 2, "--clip", 13, "--out", TD / "no1")
    b = tf("train", "--row", "single", "--kind", "PV", "--arm", "TF", "--seed", 0, "--batch", 2, "--clip", 13, "--out", TD / "no2")
    check("5 train refuses --arm C and --kind PV", a.returncode != 0 and b.returncode != 0 and not (TD / "no1").exists() and not (TD / "no2").exists())


FAKE = '''import json, os, sys, time
from pathlib import Path
a = sys.argv[1:]
cmd = a[1]
val = lambda f: a[a.index(f) + 1]
with open(os.environ["FAKE_LOG"], "a") as f:
    f.write(" ".join(x.replace(os.environ["SS_ROOT"], "R") for x in a[1:]) + "\\n")
if cmd == "train":
    out = Path(val("--out")); out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text("{}")
    if os.environ.get("FAKE_NONFINITE"):
        (out / "NONFINITE").write_text("x"); sys.exit(1)
    if os.environ.get("FAKE_SLOW"):
        time.sleep(30); (out / "SLOW_FINISHED").write_text("x")
    (out / "last.pt").write_text("x"); (out / "TRAIN_DONE").write_text("x")
else:
    ok = not (cmd == "vpair" and os.environ.get("FAKE_VPAIR_FAIL"))
    p = Path(val("--out")); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"passed": ok}, indent=1))
    sys.exit(0 if ok else 3)
'''


def fake_root(name, ref=True):
    r = TD / name
    (r / "results").mkdir(parents=True)
    for n in ("sand_sim", "ptc_split"):
        (r / "results" / n).symlink_to(ROOT / "results" / n)
    (r / "store/multi").mkdir(parents=True)
    (r / "store/multi/token_stats.npz").write_text("x")
    if ref:
        for s in (0, 1):
            d = r / f"train_runs/multi_amount/PTC_sand_multi_s{s}"
            d.mkdir(parents=True)
            (d / "config.json").write_text("{}")
            (d / "sand_inputs.json").write_text("{}")
    return r


def fake(r, args, **extra):
    log = r / "log.txt"
    log.write_text("")
    py = shim(r / "fake", FAKE)
    p = runner(args, root=r, SS_PY=str(py), SAND_STORE=str(r / "store"), FAKE_LOG=str(log), **extra)
    marks = sorted(f.name for f in (r / "runs/sand_sim/train").iterdir()) if (r / "runs/sand_sim/train").exists() else []
    return p, log.read_text().splitlines(), marks


def t6():
    r = fake_root("f0", ref=False)
    p, lines, marks = fake(r, ["multi"])
    check("6 no PT-C reference: FAILED before anything is run", p.returncode == 1 and not lines and marks == ["multi_ptctf_FAILED"], (lines, marks))
    r = fake_root("f1")
    p, lines, marks = fake(r, ["multi"])
    check("6 seed 0 order info, vtf, bench, train, vpair and marker", p.returncode == 0 and [l.split()[0] for l in lines] == ["info", "vtf", "bench", "train", "vpair"]
          and "--kind PT --arm TF --seed 0 --batch 8 --clip 13 --out R/train_runs/multi_amount/PTCTF_sand_multi_s0" in lines[3]
          and marks == ["multi_ptctf_DONE"], (lines, marks, p.stdout[-300:]))
    p, lines, marks = fake(r, ["multi", "1"])
    check("6 seed 1: its own folder, reference and marker", p.returncode == 0 and any("PTCTF_sand_multi_s1" in l and "--seed 1 " in l for l in lines)
          and any(l.startswith("vpair") and "PTC_sand_multi_s1" in l for l in lines) and marks == ["multi_ptctf_DONE", "multi_ptctf_s1_DONE"], (lines, marks))
    r = fake_root("f2")
    d = r / "train_runs/multi_amount/PTCTF_sand_multi_s0"
    d.mkdir(parents=True)
    (d / "last.pt").write_text("x")
    p, lines, marks = fake(r, ["multi"])
    check("6 last.pt gives --resume", p.returncode == 0 and any(l.startswith("train") and l.endswith("--resume") for l in lines), lines)
    r = fake_root("f3")
    p, lines, marks = fake(r, ["multi"], FAKE_VPAIR_FAIL="1", FAKE_SLOW="1")
    check("6 a failing V-pair stops the training and writes FAILED", p.returncode == 1 and marks == ["multi_ptctf_FAILED"]
          and not (r / "train_runs/multi_amount/PTCTF_sand_multi_s0/SLOW_FINISHED").exists(), (marks, p.stdout[-300:]))
    p, lines, marks = fake(r, ["multi"])
    check("6 after a failed V-pair a new call does not pass", p.returncode == 1 and not (r / "runs/sand_sim/train/multi_ptctf_DONE").exists(), marks)
    r = fake_root("f4")
    p, lines, marks = fake(r, ["multi"], FAKE_NONFINITE="1")
    check("6 NONFINITE gives DIVERGED", p.returncode == 2 and marks == ["multi_ptctf_DIVERGED"], (marks, p.stdout[-300:]))
    r = fake_root("f5")
    a, la, _ = fake(r, ["both"])
    b, lb, _ = fake(r, ["multi", "01"])
    check("6 bad row / seed exit 2", a.returncode == 2 and b.returncode == 2 and not la and not lb)


def t7():
    base = {"arm": "C", "momentum_weight": 1.0, "lr": 5e-5, "seed": 0, "shared_tensors_sha256": "s", "code_sha256": {"a": "1"}, "started_utc": "t0",
            "device": "d0", "host": "h0"}
    inp = {"row": "multi", "stats_sha256": "x", "utc": "u0", "code_sha256": {}}

    def pair(name, ref_over=None, run_over=None, drop=()):
        run_, ref = TD / "p7" / name / "run", TD / "p7" / name / "ref"
        c = dict(base, arm="TF", split_arm="R-TF", row="PT-C-TF", code_sha256={"b": "2"}, started_utc="t1", device="d1", host="h1")
        c0 = dict(base)
        c.update(run_over or {})
        c0.update(ref_over or {})
        for k in drop:
            c.pop(k, None)
            c0.pop(k, None)
        for d, cc, ii in ((run_, c, dict(inp, utc="u1")), (ref, c0, inp)):
            d.mkdir(parents=True)
            (d / "config.json").write_text(json.dumps(cc))
            (d / "sand_inputs.json").write_text(json.dumps(ii))
        out = TD / "p7" / name / "vp.json"
        p = tf("vpair", "--run", run_, "--ref", ref, "--out", out)
        return p.returncode, js(out)

    rc, r = pair("same")
    check("7 only the allowed keys differ: passed", rc == 0 and r.get("passed") is True and r.get("momentum_weight") == [1.0, 1.0], (rc, r))
    rc, r = pair("mw", run_over={"momentum_weight": 0.5})
    check("7 another momentum_weight fails", rc == 3 and r.get("passed") is False and r.get("momentum_weight_equal") is False
          and r.get("config_keys_not_allowed") == ["momentum_weight"], (rc, r))
    rc, r = pair("none", drop=("momentum_weight",))
    check("7 momentum_weight missing in both fails", rc == 3 and r.get("passed") is False and r.get("momentum_weight_equal") is False, (rc, r))
    rc, r = pair("lr", run_over={"lr": 1e-4})
    check("7 another lr fails", rc == 3 and r.get("config_keys_not_allowed") == ["lr"], (rc, r))


try:
    for t in (t1, t2, t3, t4, t5, t6, t7):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
