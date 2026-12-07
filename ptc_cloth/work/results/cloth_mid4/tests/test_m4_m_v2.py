"""Test of version 2 of the row M: m4_mmodel_v2.py, m4_mtrain_v2.py and run_m4_m_seed_v2.sh (cloth mid4 follow-up Part 2; design 20261207_cloth_mid4_followup
5.1, 8, 13.3, 14.3: proprio_encoder(0) at every step; version 1's test test_m4_m.py with the version-2 names, test 3 and test 5 extended;
Lab 2026-12-07; Coder). CPU, small (Lab: one test at a time on this host while trainings run). No loss value of a run is opened.
  1 the passed and the version-1 files are unchanged (SHA256SUMS_m4_stage1, SHA256SUMS_m4_c_seed, SHA256SUMS_m4_m, lc6_patch SHA256SUMS_stage0 / stage1);
    bash -n; SHA256SUMS_m4_m_v2
  2 V-form-M on the CPU (B = mid4 s1 epoch 15, nine/ind row 0 and nine/a248 row 0, steps 4 and 8): passed (rel <= 1e-5) and the parameter counts of M and of
    B's predictor, action and proprio encoders are equal (the full check, eight and four rows on the RTX 3090 Ti, is run_m4_m_seed_v2.sh checks)
  3 V-loss-M (one batch of two clips, seed-0 initial weights): the frame-4 term is bit equal to the teacher-forcing one step; frame 5 is self-fed; the proprio
    input of every step (5-10 and 4) is bit equal to proprio_encoder(0) (14.3)
  4 the training loop: in one process, lc6p_train's train for arm C and for arm M (3 CPU steps, 16 clips, batch 2, the same seed): the sampler gives both the
    same first batches (V-order, recorded at make_loader); M's config differs from C's only in arm, parameters, initial-weight sha, time (V-way-M passes on
    them, with m_inputs.json written as the trainer writes it); M's checkpoint loads into MModel strictly; an M config with another lr fails V-way-M
  5 lc6p_eval's contract: m4_mmodel_v2.run_batch's rollout from the real frame 3 equals stepping MModel by hand with proprio_encoder(0) at every step (frames
    4..12) and differs from version 1's rollout (predicted proprio carried); its one step equals the step from the real frame k - 1
  6 run_m4_m_seed_v2.sh with a fake interpreter: checks refused on a card other than the RTX 3090 Ti, done on it; a seed without the C run's config refused;
    seed 0: bench, train --seed 0, V-way-M passed, MTRAIN_DONE in mtrain_s0; two non-finite runs -> mtrain_s1/status.json {"diverged": ["M_s1"]};
    a failed V-way-M stops the training; training before CHECKS_DONE refused
usage: CUDA_VISIBLE_DEVICES= python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python -I results/cloth_mid4/tests/test_m4_m_v2.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
ROOT = CODE.parents[1]
REAL_PY = ROOT / "envs" / "dino_wm" / "bin" / "python"
REF = ROOT / "train_runs" / "cloth_mid4" / "PTC_s0"
TD = Path(tempfile.mkdtemp(prefix="m4m2_"))
FAILS, N = [], [0]

FAKE = r'''#!/usr/bin/env bash
REAL=__REAL__
if [ "$1" = "-c" ]; then
  case "$2" in *get_device_name*) echo "${FAKE_GPU:-NVIDIA GeForce RTX 3090 Ti}"; exit 0 ;; esac
  exec "$REAL" "$@"
fi
if [ "$1" = "-" ]; then exec "$REAL" "$@"; fi
exec "$REAL" -c '
import json, os, sys, time
from pathlib import Path
a = sys.argv[1:]
open(os.environ["FAKE_LOG"], "a").write(json.dumps(a) + "\n")
cmd = a[2]
W = Path(os.environ["DINO_WORK"])
o = Path(a[a.index("--out") + 1]) if "--out" in a else None
if cmd in ("info", "vloss", "vform", "bench"):
    o.parent.mkdir(parents=True, exist_ok=True)
    o.write_text(json.dumps({"passed": True, "parameters_equal": True}))
elif cmd == "vway":
    o.parent.mkdir(parents=True, exist_ok=True)
    bad = os.environ.get("FAKE_BADWAY") == "1"
    o.write_text(json.dumps({"passed": not bad})); sys.exit(3 if bad else 0)
elif cmd == "train":
    s = int(a[a.index("--seed") + 1])
    run = W / "train_runs" / "cloth_mid4" / f"M_s{s}"
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.json").write_text(json.dumps({"seed": s, "arm": "M"}))
    if os.environ.get("FAKE_BADWAY") == "1":
        time.sleep(60)
    if os.environ.get("FAKE_NONFINITE"):
        (run / "NONFINITE").write_text("x"); sys.exit(1)
    (run / "TRAIN_DONE").write_text("x")
' "$@"
'''


def check(name, cond, detail=""):
    N[0] += 1
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail else ""), flush=True)
    if not cond:
        FAILS.append(name)


def env_sourced():
    src = subprocess.run(["bash", "-c", f'source "{ROOT}/thread0-clothsize/repro/env.sh" >/dev/null 2>&1; env -0'], capture_output=True, text=True)
    e = dict(x.split("=", 1) for x in src.stdout.split("\0") if "=" in x)
    e.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="8")
    return e


def py(args, env, timeout=1800):
    return subprocess.run([str(REAL_PY), "-I"] + [str(x) for x in args], capture_output=True, text=True, env=env, cwd=ROOT / "thread0-clothsize", timeout=timeout)


LOOP = r'''
import json, sys
sys.path.insert(0, sys.argv[1])
import m4_mtrain_v2 as T
P, LT, MM = T.setup()
seen = {}
orig = LT.make_loader
def rec_loader(ds, idx, batch, seed, start=0, steps=None, workers=6, dev=None):
    L = orig(ds, idx, batch, seed, start, steps, workers, dev)
    it = iter(L.batch_sampler)
    seen.setdefault("calls", []).append([next(it) for _ in range(3)])
    return L
LT.make_loader = rec_loader
td = sys.argv[2]
small = ["--steps", "3", "--max_clips", "16", "--workers", "0", "--device", "cpu", "--log_every", "1", "--val_every", "0", "--ckpt_steps", "3",
         "--val_batches", "1", "--save_every", "0"]
rc_c = LT.main(["train", "--kind", "PT", "--arm", "C", "--seed", "0", "--batch", "2", "--clip", "13", "--out", td + "/PTC_s0"] + small)
import m4_train as MT
P.write_json(td + "/PTC_s0/mid4_inputs.json", MT.inputs_record())
T.T1.write_records(T.Path(td) / "M_s0", 0, P, LT, MM)
rc_m = LT.main(["train", "--kind", "PT", "--arm", "M", "--seed", "0", "--batch", "2", "--clip", "13", "--out", td + "/M_s0"] + small)
import torch
m = MM.MModel(None)
m.load_state_dict(torch.load(td + "/M_s0/weights_step3.pt", map_location="cpu", weights_only=True), strict=True)
print("RESULT " + json.dumps({"rc": [rc_c, rc_m], "same_first_batches": seen["calls"][0] == seen["calls"][1], "n_calls": len(seen["calls"])}))
'''

RUNB = r'''
import json, sys, torch
sys.path.insert(0, sys.argv[1])
import m4_mmodel_v2 as MM
torch.manual_seed(5)
m = MM.MModel(1).eval()
b = 2
Z = torch.randn(b, 13, 196 * 384)
A = torch.randn(b, 13, 10)
roll, one = MM.run_batch(m, Z, A)
z = Z.reshape(b, 13, 196, 384)
with torch.no_grad():
    vis = z[:, 3]
    ok_r = True
    for t in range(3, 12):
        vis, _ = m.step(vis, A[:, t], m.prop0(b, "cpu"))
        ok_r &= torch.equal(vis.reshape(b, -1), roll[:, t - 3])
    import m4_mmodel as V1
    r1, o1 = V1.run_batch(m, Z, A)
    ok_r &= torch.equal(r1[:, 0], roll[:, 0]) and not torch.equal(r1[:, 1:], roll[:, 1:]) and torch.equal(o1, one)
    ok_o = all(torch.equal(m.step(z[:, k - 1], A[:, k - 1], m.prop0(b, "cpu"))[0].reshape(b, -1), one[:, k - 4]) for k in range(4, 13))
    ok_o &= not torch.equal(roll[:, 1], one[:, 1])
print("RESULT " + json.dumps({"roll": bool(ok_r), "one": bool(ok_o), "shape": list(roll.shape)}))
'''


def result(r):
    for line in r.stdout.splitlines():
        if line.startswith("RESULT "):
            return json.loads(line[7:])
    return None


def main():
    try:
        p = subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS_m4_stage1", "SHA256SUMS_m4_c_seed", "SHA256SUMS_m4_m", "SHA256SUMS_m4_m_v2"], cwd=CODE,
                           capture_output=True, text=True)
        q = subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS_stage0", "SHA256SUMS_stage1"], cwd=ROOT / "results" / "lc6_patch", capture_output=True, text=True)
        b = subprocess.run(["bash", "-n", str(CODE / "run_m4_m_seed_v2.sh")], capture_output=True, text=True)
        sums = (CODE / "SHA256SUMS_m4_m_v2").read_text()
        check("1 passed files unchanged, bash -n, sums", p.returncode == 0 and q.returncode == 0 and b.returncode == 0
              and all(f in sums for f in ("m4_mmodel_v2.py", "m4_mtrain_v2.py", "run_m4_m_seed_v2.sh", "tests/test_m4_m_v2.py", "README_m4_m_v2.md")), p.stdout + q.stdout)

        env = env_sourced()
        r = py([CODE / "m4_mtrain_v2.py", "vform", "--device", "cpu", "--rows_ind", "1", "--rows_a248", "1", "--out", TD / "vform.json"], env)
        j = json.load(open(TD / "vform.json")) if r.returncode == 0 else {}
        check("2 V-form-M on the CPU (one row of ind and a248, steps 4 and 8), parameter counts equal", r.returncode == 0 and j.get("passed") is True
              and j.get("parameters_equal") is True and len(j.get("rows", [])) == 4, r.stderr[-400:])

        r = py([CODE / "m4_mtrain_v2.py", "vloss", "--device", "cpu", "--out", TD / "vloss.json"], env)
        j = json.load(open(TD / "vloss.json")) if r.returncode == 0 else {}
        check("3 V-loss-M: frame 4 bit equal to teacher forcing, frame 5 self-fed, proprio input = proprio_encoder(0) at steps 5-10", r.returncode == 0
              and j.get("passed") is True and j.get("proprio_inputs_steps_5_10_equal_proprio_encoder_0") == [True] * 6 and j.get("proprio_inputs_count") == 7,
              r.stderr[-400:])

        r = py(["-c", LOOP, CODE, TD], env)
        res = result(r) or {}
        ok = res.get("rc") == [0, 0] and res.get("same_first_batches") is True and res.get("n_calls") == 2
        vw = py([CODE / "m4_mtrain_v2.py", "vway", "--run", TD / "M_s0", "--ref", TD / "PTC_s0", "--out", TD / "vway.json"], env)
        jw = json.load(open(TD / "vway.json")) if (TD / "vway.json").exists() else {}
        ok &= vw.returncode == 0 and jw.get("passed") is True and set(jw.get("config_keys_differing", [])) <= {"arm", "parameters", "shared_tensors_sha256", "started_utc", "device"}
        c = json.load(open(TD / "M_s0" / "config.json"))
        c["lr"] = 1e-3
        json.dump(c, open(TD / "M_s0" / "config.json", "w"))
        vb = py([CODE / "m4_mtrain_v2.py", "vway", "--run", TD / "M_s0", "--ref", TD / "PTC_s0", "--out", TD / "vway_bad.json"], env)
        ok &= vb.returncode == 3 and json.load(open(TD / "vway_bad.json"))["config_keys_not_allowed"] == ["lr"]
        check("4 training loop C and M: same first batches, V-way-M on the configs, strict load, another lr fails", bool(ok),
              (r.stderr[-500:] + vw.stdout[-200:] + vw.stderr[-300:]) if not ok else json.dumps(res))

        r = py(["-c", RUNB, CODE], env)
        res = result(r) or {}
        check("5 run_batch v2: rollout = stepping by hand with proprio_encoder(0), differs from v1's, one step from the real frame k - 1", res.get("roll") is True and res.get("one") is True
              and res.get("shape") == [2, 9, 196 * 384], r.stderr[-300:])

        W = TD / "w"
        code = W / "results" / "cloth_mid4"
        code.mkdir(parents=True)
        for s in ("SHA256SUMS_m4_stage1", "SHA256SUMS_m4_m", "SHA256SUMS_m4_m_v2"):
            shutil.copy2(CODE / s, code / s)
            for line in (CODE / s).read_text().splitlines():
                f = line.split(None, 1)[1].strip()
                (code / f).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(CODE / f, code / f)
        lc = W / "results" / "lc6_patch"
        lc.mkdir(parents=True)
        for s in ("SHA256SUMS_stage0", "SHA256SUMS_stage1"):
            src = ROOT / "results" / "lc6_patch"
            shutil.copy2(src / s, lc / s)
            for line in (src / s).read_text().splitlines():
                f = line.split(None, 1)[1].strip()
                (lc / f).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src / f, lc / f)
        (W / "thread0-clothsize" / "repro").mkdir(parents=True)
        (W / "thread0-clothsize" / "repro" / "env.sh").write_text("true\n")
        (W / "runs" / "cloth_mid4" / "stage1").mkdir(parents=True)
        (W / "runs" / "cloth_mid4" / "stage1" / "STAGE1_DONE").write_text("x\n")
        c0 = W / "train_runs" / "cloth_mid4" / "PTC_s0"
        c0.mkdir(parents=True)
        shutil.copy2(REF / "config.json", c0 / "config.json")
        fake = TD / "bin" / "python"
        fake.parent.mkdir()
        fake.write_text(FAKE.replace("__REAL__", str(REAL_PY)))
        fake.chmod(0o755)
        log = TD / "fake.jsonl"
        base = {k: v for k, v in os.environ.items() if not k.startswith(("DINO_", "M4_", "FAKE_"))}
        base.update(DINO_WORK=str(W), M4_PY=str(fake), FAKE_LOG=str(log), CUDA_VISIBLE_DEVICES="")
        sh = lambda what, **kw: subprocess.run(["bash", str(code / "run_m4_m_seed_v2.sh"), str(what)], capture_output=True, text=True,   # noqa: E731
                                               env=dict(base, **kw), timeout=600)
        ck = W / "runs" / "cloth_mid4" / "mtrain_checks"
        early = sh(0)
        ok = early.returncode != 0 and "checks" in (W / "runs" / "cloth_mid4" / "mtrain_s0" / "MTRAIN_FAILED").read_text()
        (W / "runs" / "cloth_mid4" / "mtrain_s0" / "MTRAIN_FAILED").unlink()
        r1 = sh("checks", FAKE_GPU="NVIDIA GeForce RTX 3090")
        ok &= r1.returncode != 0 and (ck / "CHECKS_FAILED").exists() and not (ck / "CHECKS_DONE").exists()
        (ck / "CHECKS_FAILED").unlink()
        r2 = sh("checks")
        ok &= r2.returncode == 0 and (ck / "CHECKS_DONE").exists()
        r3 = sh(2)
        ok &= r3.returncode != 0 and "PTC_s2" in (W / "runs" / "cloth_mid4" / "mtrain_s2" / "MTRAIN_FAILED").read_text()
        r4 = sh(0)
        calls = [json.loads(x) for x in log.read_text().splitlines()]
        o0 = W / "runs" / "cloth_mid4" / "mtrain_s0"
        ok &= r4.returncode == 0 and (o0 / "MTRAIN_DONE").exists() and json.load(open(o0 / "v_way.json"))["passed"]
        ok &= any(c[2] == "bench" and c[c.index("--out") + 1] == str(o0 / "bench.json") for c in calls)
        ok &= any(c[2] == "train" and c[3:] == ["--seed", "0"] for c in calls) and any(c[2] == "vform" and c[c.index("--device") + 1] == "cuda" for c in calls)
        c1 = W / "train_runs" / "cloth_mid4" / "PTC_s1"
        c1.mkdir()
        shutil.copy2(REF / "config.json", c1 / "config.json")
        r5 = sh(1, FAKE_NONFINITE="1")
        o1 = W / "runs" / "cloth_mid4" / "mtrain_s1"
        ok &= r5.returncode == 2 and json.load(open(o1 / "status.json"))["diverged"] == ["M_s1"] and (o1 / "MTRAIN_DIVERGED").exists() \
            and (W / "train_runs" / "cloth_mid4" / "M_s1_try1").exists()
        c3 = W / "train_runs" / "cloth_mid4" / "PTC_s3"
        c3.mkdir()
        shutil.copy2(REF / "config.json", c3 / "config.json")
        t0 = time.time()
        r6 = sh(3, FAKE_BADWAY="1")
        ok &= r6.returncode != 0 and "V-way-M" in (W / "runs" / "cloth_mid4" / "mtrain_s3" / "MTRAIN_FAILED").read_text() and time.time() - t0 < 50
        check("6 run_m4_m_seed_v2.sh: checks card rule, C config needed, seed 0 names, divergence status, V-way-M stops, checks first", bool(ok),
              early.stdout[-150:] + r1.stdout[-150:] + r2.stdout[-150:] + r4.stdout[-200:] + r5.stdout[-150:] + r6.stdout[-150:])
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
