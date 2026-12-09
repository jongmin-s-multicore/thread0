"""Test of D2, D2-TF, D2-raw (ldr_d2.py, run_ldr_pw.sh; design results/lab/design/20261208_ldr_dinov2/design.md 3.1, 3.3, 9, 15; Coder 2026-12-08). CPU, small:
a made-up PW-patch store (4 videos of 32 frames of float16 tokens with a slow drift, unit statistics), batch 2, 2 steps, no DataLoader workers. Outputs in a
temporary folder. No result value is read.
  1 sha256: pw_patch SHA256SUMS_stage0, _stage0_v2, _stage1_v2, _stage1_v3, _stage3_v3 unchanged; SHA256SUMS_ldr_d2 holds the new files; bash -n
  2 units (8 clips): passed, A > 0, kappa_0 = 0.3 A, the clips from the training side of split_clips(len, 2), the list sha
  3 V-init-D2, V-fd, V-tf pass
  4 the model: f's output Linear 0 at the start, kappa = 0.3 A (D2) and 0.15 (D2-raw), width A and 0.5; log_kappa a 0-d parameter
  5 training 2 steps of D2, D2-TF and D2-raw and of PT-C (pw_train unchanged): config.json has the row and the ldr fields; V-recipe-D2 of D2 and D2-TF
    against PT-C passes (73 tensors bit-equal); a config with another batch fails
  6 run_ldr_pw.sh with a fake python for ldr_d2.py train / dbench / vrecipe (units and the checks real on the made-up store): rows D2 D2TF ->
    TRAIN_DONE per row, LDR_PW_TRAIN_DONE; PT-C's config missing -> STOP_inputs; bench fails -> STOP_bench, nothing trained; V-recipe fails -> the training
    is stopped; D2 non-finite twice -> run_status_D2_s2.json diverged and DIVERGED_D2_s2 (no TRAIN_DONE_D2_s2), D2TF goes on
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -p MemoryMax=8G python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python \
         results/ldr_dinov2/tests/test_ldr_d2.py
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
LD = HERE.parent
ROOT = LD.parents[1]
PWC = ROOT / "results" / "pw_patch"
PY = ROOT / "envs" / "dino_wm" / "bin" / "python"
base = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
TD = Path(tempfile.mkdtemp(prefix="ldr_d2_", dir=base))
FAILS, N = [], [0]
STORE = TD / "store"
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4", PW_ROOT=str(ROOT), PW_STORE=str(STORE), PW_RUNS=str(TD / "runs"),
           PW_TRAIN_RUNS=str(TD / "tr"), LDR_D2_UNITS=str(TD / "units.json"))
ARGS = ["--seed", "2", "--batch", "2", "--clip", "14", "--tokens", "stored", "--steps", "2", "--ckpt_steps", "2", "--device", "cpu", "--workers", "0",
        "--max_videos", "4", "--max_clips", "8", "--log_every", "1", "--val_every", "1000", "--val_batches", "1", "--save_every", "1000", "--no_sha"]


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-600:]})" if info and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def run(args, env=None):
    p = subprocess.run([str(PY)] + [str(x) for x in args], cwd=str(ROOT), capture_output=True, text=True, env=env or ENV)
    return p.returncode, p.stdout + p.stderr


def load(p):
    return json.load(open(p))


def make_store(st):
    st.mkdir(parents=True)
    rng = np.random.default_rng(0)
    x = np.lib.format.open_memmap(st / "train_tokens.npy", mode="w+", dtype=np.float16, shape=(4, 32, 196, 384))
    b = rng.standard_normal((196, 384)).astype(np.float32)
    for v in range(4):
        d = 0.02 * rng.standard_normal((1, 384)).astype(np.float32)
        for t in range(32):
            x[v, t] = (b + d * t + 0.05 * rng.standard_normal((196, 384))).astype(np.float16)
    x.flush()
    np.savez(st / "token_stats.npz", token_mean=np.zeros(384), token_std=np.ones(384), mean_mean=np.zeros(384), mean_std=np.ones(384))


def t1():
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_stage0", "SHA256SUMS_stage0_v2", "SHA256SUMS_stage1_v2", "SHA256SUMS_stage1_v3", "SHA256SUMS_stage3_v3"],
                       cwd=PWC, capture_output=True, text=True)
    check("1 pw_patch sha256", p.returncode == 0, p.stdout[-300:])
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_ldr_d2"], cwd=LD, capture_output=True, text=True)
    check("1 SHA256SUMS_ldr_d2", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(LD / "SHA256SUMS_ldr_d2") if l.strip()}
    check("1 SHA256SUMS_ldr_d2 files", names == {"ldr_d2.py", "run_ldr_pw.sh", "tests/test_ldr_d2.py", "README_ldr_d2.md"}, names)
    check("1 bash -n run_ldr_pw.sh", subprocess.run(["bash", "-n", str(LD / "run_ldr_pw.sh")]).returncode == 0)


MODEL = r'''
import json, sys
sys.path.insert(0, sys.argv[1])
import ldr_d2 as L
L.setup()
import torch
out = {}
for row in ("D2", "D2raw", "D2TF"):
    m = L.build("PT", row, 2)
    out[row] = {"kappa": float(m.kappa()), "width": m.width, "out_zero": bool((m.predictor.out.weight == 0).all() and (m.predictor.out.bias == 0).all()),
                "log_kappa_dim": m.log_kappa.dim(), "parameters": sum(p.numel() for p in m.parameters())}
split = None
print("RESULT " + json.dumps(out))
'''


def t2_4():
    make_store(STORE)
    rc, out = run(["-I", LD / "ldr_d2.py", "units", "--seed", "2", "--out", TD / "units.json", "--max_videos", "4", "--clips", "8", "--no_sha"])
    u = load(TD / "units.json") if (TD / "units.json").exists() else {}
    CH = r'''
import json, sys
sys.path.insert(0, sys.argv[1])
import ldr_d2 as L
P, TR = L.setup()
ds = TR.Clips(14, "PT", "stored", 4)
tr, _ = TR.C.split_clips(len(ds), 2)
print("RESULT " + json.dumps(sorted(int(i) for i in tr)))
'''
    (TD / "tr.py").write_text(CH)
    _, o2 = run([TD / "tr.py", LD])
    trl = json.loads([l for l in o2.split("\n") if l.startswith("RESULT ")][-1][7:])
    check("2 units", rc == 0 and u.get("passed") and u["A"] > 0 and abs(u["kappa_0"] - 0.3 * u["A"]) < 1e-12 and set(u["clip_list"]) <= set(trl) and len(u["clip_list"]) == 8,
          out[-300:])
    for c in ("vinit", "vfd", "vtf"):
        rc, out = run(["-I", LD / "ldr_d2.py", c, "--out", TD / f"{c}.json", "--max_videos", "4"])
        check(f"3 {c}", rc == 0 and load(TD / f"{c}.json")["passed"], out[-300:])
    (TD / "model.py").write_text(MODEL)
    rc, out = run([TD / "model.py", LD])
    line = [l for l in out.split("\n") if l.startswith("RESULT ")]
    m = json.loads(line[-1][7:]) if line else {}
    ok = m and abs(m["D2"]["kappa"] - u["kappa_0"]) < 1e-5 * u["kappa_0"] and abs(m["D2raw"]["kappa"] - 0.15) < 1e-6 and m["D2"]["width"] == u["A"] \
        and m["D2raw"]["width"] == 0.5 and m["D2TF"]["width"] == u["A"] and all(v["out_zero"] and v["log_kappa_dim"] == 0 for v in m.values())
    check("4 the model's start", bool(ok), (m, out[-300:]))


def t5():
    for arm in ("D2", "D2TF", "D2raw"):
        rc, out = run(["-I", LD / "ldr_d2.py", "train", "--kind", "PT", "--arm", arm, "--out", TD / "tr" / f"{arm}_s2"] + ARGS)
        c = load(TD / "tr" / f"{arm}_s2" / "config.json") if (TD / "tr" / f"{arm}_s2" / "config.json").exists() else {}
        check(f"5 train {arm}", rc == 0 and (TD / "tr" / f"{arm}_s2" / "TRAIN_DONE").exists() and "ldr" in c and c["ldr"]["mode"] == ("tf" if arm == "D2TF" else "roll"),
              out[-400:])
    rc, out = run(["-I", PWC / "pw_train.py", "train", "--kind", "PT", "--arm", "C", "--out", TD / "tr" / "PTC_s2"] + ARGS)
    check("5 train PT-C (pw_train)", rc == 0, out[-300:])
    for arm in ("D2", "D2TF"):
        rc, out = run(["-I", LD / "ldr_d2.py", "vrecipe", "--run", TD / "tr" / f"{arm}_s2", "--ref-config", TD / "tr" / "PTC_s2" / "config.json", "--out", TD / f"vr_{arm}.json"])
        v = load(TD / f"vr_{arm}.json")
        check(f"5 V-recipe {arm}", rc == 0 and v["passed"] and v["tensors_compared"] == 73, v)
    bad = TD / "bad_s2"
    shutil.copytree(TD / "tr" / "D2_s2", bad)
    c = load(bad / "config.json")
    c["batch"] = 8
    (bad / "config.json").write_text(json.dumps(c))
    rc, out = run(["-I", LD / "ldr_d2.py", "vrecipe", "--run", bad, "--ref-config", TD / "tr" / "PTC_s2" / "config.json", "--out", TD / "vr_bad.json"])
    check("5 V-recipe another batch fails", rc == 3 and load(TD / "vr_bad.json")["not_allowed"] == ["batch"])


FAKE = r'''#!__PY__
import json, os, sys, time
from pathlib import Path
REAL = "__PY__"
a = sys.argv[1:]
if len(a) >= 3 and a[0] == "-I" and Path(a[1]).name == "ldr_d2.py" and a[2] in ("train", "dbench", "vrecipe"):
    cmd, rest = a[2], a[3:]
    arg = lambda k: rest[rest.index(k) + 1]
    log = open(os.environ["LOGF"], "a")
    if cmd == "dbench":
        if os.environ.get("FAKE_BENCH_FAIL"):
            log.write("bench fail\n"); sys.exit(1)
        Path(arg("--out")).write_text(json.dumps({"finite": True})); log.write("bench " + arg("--arm") + "\n"); sys.exit(0)
    if cmd == "vrecipe":
        ok = os.environ.get("FAKE_VRECIPE", "true") == "true"
        Path(arg("--out")).write_text(json.dumps({"passed": ok})); log.write("vrecipe\n"); sys.exit(0 if ok else 3)
    out = Path(arg("--out")); out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text("{}"); arm = arg("--arm"); log.write("train " + arm + "\n"); log.flush()
    if arm in os.environ.get("FAKE_NONFINITE", "").split(","):
        (out / "NONFINITE").write_text("non-finite loss in the 200 steps ending at step 400\n"); sys.exit(1)
    time.sleep(float(os.environ.get("FAKE_TRAIN_SEC", "8")))
    (out / "TRAIN_DONE").write_text("x"); sys.exit(0)
os.execv(REAL, [REAL] + a)
'''


def chain_space(name, ref=True):
    w = TD / name
    (w / "tr" / "PTC_s2").mkdir(parents=True)
    if ref:
        shutil.copy(TD / "tr" / "PTC_s2" / "config.json", w / "tr" / "PTC_s2" / "config.json")
    fake = w / "fakepy"
    fake.write_text(FAKE.replace("__PY__", str(PY)))
    fake.chmod(0o755)
    env = dict(ENV, PW_TRAIN_RUNS=str(w / "tr"), LDR_RUNS=str(w / "lr"), LDR_D2_UNITS=str(w / "units.json"), PW_PY=str(fake), LOGF=str(w / "calls.log"),
               LDR_UNITS_ARGS="--max_videos 4 --clips 8 --no_sha", LDR_CHECK_ARGS="--max_videos 4")
    return w, env


def chain(env, *rows, **extra):
    p = subprocess.run(["bash", str(LD / "run_ldr_pw.sh"), "2"] + list(rows), capture_output=True, text=True, env=dict(env, **extra), cwd=str(ROOT))
    return p.returncode, p.stdout + p.stderr


def calls(w):
    f = w / "calls.log"
    return f.read_text().split("\n")[:-1] if f.exists() else []


def t6():
    w, env = chain_space("c_pass")
    rc, out = chain(env, "D2", "D2TF")
    lr = w / "lr"
    check("6 chain D2 D2TF", rc == 0 and (lr / "LDR_PW_TRAIN_DONE").exists() and (lr / "TRAIN_DONE_D2_s2").exists() and (lr / "TRAIN_DONE_D2TF_s2").exists()
          and calls(w) == ["bench D2", "train D2", "vrecipe", "train D2TF", "vrecipe"], (rc, calls(w), out[-500:]))
    w, env = chain_space("c_noref", ref=False)
    rc, out = chain(env, "D2")
    check("6 PT-C config missing -> STOP_inputs", rc == 3 and (w / "lr" / "STOP_inputs").exists() and calls(w) == [], (rc, out[-200:]))
    w, env = chain_space("c_bench")
    rc, out = chain(env, "D2", FAKE_BENCH_FAIL="1")
    check("6 bench fails -> STOP_bench", rc == 3 and (w / "lr" / "STOP_bench").exists() and calls(w) == ["bench fail"], (rc, calls(w), out[-200:]))
    w, env = chain_space("c_vrecipe")
    rc, out = chain(env, "D2", FAKE_VRECIPE="false", FAKE_TRAIN_SEC="20")
    check("6 V-recipe fails -> training stopped", rc == 3 and (w / "lr" / "STOP_vrecipe_D2_s2").exists() and not (w / "tr" / "D2_s2" / "TRAIN_DONE").exists(),
          (rc, calls(w), out[-300:]))
    w, env = chain_space("c_nonfinite")
    rc, out = chain(env, "D2", "D2TF", FAKE_NONFINITE="D2", FAKE_TRAIN_SEC="1")
    st = load(w / "lr" / "run_status_D2_s2.json") if (w / "lr" / "run_status_D2_s2.json").exists() else {}
    check("6 D2 diverged twice, D2TF goes on", rc == 0 and [e["step"] for e in st.get("diverged", [])] == [400] and len(st.get("first_run_stopped", [])) == 1
          and (w / "tr" / "D2_s2_try1").exists() and (w / "lr" / "TRAIN_DONE_D2TF_s2").exists() and (w / "lr" / "DIVERGED_D2_s2").exists()
          and not (w / "lr" / "TRAIN_DONE_D2_s2").exists(), (rc, st, calls(w), out[-300:]))


try:
    for t in (t1, t2_4, t5, t6):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
