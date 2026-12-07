"""Test of m4_train_v2.py and run_m4_c_seed.sh (cloth mid4 follow-up Part 1, design 20261207_cloth_mid4_followup 3, 8, 13.2; Lab 2026-12-07; Coder).
CPU, small. No training run; no loss value is opened (the made-up runs' records are copies or invented numbers).
  1 the passed files are unchanged (SHA256SUMS_m4_stage1, lc6_patch SHA256SUMS_stage0 / stage1); run_m4_c_seed.sh passes bash -n; SHA256SUMS_m4_c_seed
  2 train: seed 0's command line is run_m4_stage1.sh's (--kind PT --arm C --seed 0 --batch 8 --clip 13 --out .../PTC_s0); seed S gives the same with S and
    PTC_s<S>; an --out without _s<S> is refused
  3 bench: lc6p_train.bench gets the arm and kind given (the passed bench command ran arm A); a real 2-step CPU bench of arm C writes arm C
  4 vseed: a config that differs only in seed, init sha, time, card, host passes; a recipe key (lr) or a different mid4 input fails; the seed of the reference fails
  5 check200's parts: the first-record runner stops a process after its step-200 record; the comparison passes on equal records and configs (time, memory and
    cuda_visible_devices aside) and fails on a loss key or a config key
  6 run_m4_c_seed.sh in a made-up DINO_WORK with a fake interpreter: seed 1 -> bench with --arm C, train --seed 1, V-seed passed, STAGE1_DONE in stage1_s1;
    two non-finite runs -> stage1_s2/status.json {"diverged": ["PTC_s2"]}, PTC_s2_try1; a config that fails V-seed stops the training at once; seed 0 refused
usage: CUDA_VISIBLE_DEVICES= python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python -I results/cloth_mid4/tests/test_m4_c_seed.py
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
TD = Path(tempfile.mkdtemp(prefix="m4cs_"))
FAILS, N = [], [0]

FAKE = r'''#!/usr/bin/env bash
REAL=__REAL__
if [ "$1" = "-c" ]; then
  case "$2" in *get_device_name*) echo "NVIDIA GeForce RTX 3090"; exit 0 ;; esac
  exec "$REAL" "$@"
fi
case "$3" in
  vseed) exec "$REAL" "$@" ;;
esac
exec "$REAL" -c '
import json, os, sys, time
from pathlib import Path
a = sys.argv[1:]
open(os.environ["FAKE_LOG"], "a").write(json.dumps(a) + "\n")
if a[2] == "bench":
    o = Path(a[a.index("--out") + 1]); o.parent.mkdir(parents=True, exist_ok=True); o.write_text("{}")
elif a[2] == "train":
    s = int(a[a.index("--seed") + 1])
    run = Path(os.environ["DINO_WORK"]) / "train_runs" / "cloth_mid4" / f"PTC_s{s}"
    ref = Path(os.environ["DINO_WORK"]) / "train_runs" / "cloth_mid4" / "PTC_s0"
    run.mkdir(parents=True, exist_ok=True)
    c = json.load(open(ref / "config.json")); c.update(seed=s, shared_tensors_sha256=f"init{s}", started_utc="now")
    if os.environ.get("FAKE_BADCFG"):
        c["lr"] = 1.0
    i = json.load(open(ref / "mid4_inputs.json")); i["utc"] = "now"
    json.dump(i, open(run / "mid4_inputs.json", "w")); json.dump(c, open(run / "config.json", "w"))
    if os.environ.get("FAKE_BADCFG"):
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


def copy_listed(src, dst, sums):
    shutil.copy2(src / sums, dst / sums)
    for line in (src / sums).read_text().splitlines():
        if line.strip():
            f = line.split(None, 1)[1].strip()
            (dst / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src / f, dst / f)


def main():
    try:
        p = subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS_m4_stage1", "SHA256SUMS_m4_c_seed"], cwd=CODE, capture_output=True, text=True)
        q = subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS_stage0", "SHA256SUMS_stage1"], cwd=ROOT / "results" / "lc6_patch", capture_output=True, text=True)
        b = subprocess.run(["bash", "-n", str(CODE / "run_m4_c_seed.sh")], capture_output=True, text=True)
        sums = (CODE / "SHA256SUMS_m4_c_seed").read_text()
        check("1 passed files unchanged, bash -n, sums", p.returncode == 0 and q.returncode == 0 and b.returncode == 0
              and all(f in sums for f in ("m4_train_v2.py", "run_m4_c_seed.sh", "tests/test_m4_c_seed.py", "README_m4_c_seed.md")), p.stdout + q.stdout)

        sys.path.insert(0, str(CODE))
        import m4_train_v2 as V
        import m4_train as MT
        line = [ln for ln in (CODE / "run_m4_stage1.sh").read_text().splitlines() if "m4_train.py\" train" in ln][0]
        old = line.split("m4_train.py\"", 1)[1].split()
        old = [x for x in old if x not in ('$1',)]
        new0 = V.train_argv(0, "$RUN")
        ok = old == [x if x != "$RUN" else '"$RUN"' for x in new0]
        got = []
        MT.main, keep = (lambda argv: got.append(argv) or 0), MT.main
        V.main(["train", "--seed", "1"])
        V.main(["train", "--seed", "2", "--resume"])
        try:
            V.main(["train", "--seed", "1", "--out", str(TD / "PTC_s2")])
            ok = False
        except SystemExit:
            pass
        MT.main = keep
        ok &= got[0] == V.train_argv(1, V.TRAIN_ROOT / "PTC_s1") and got[0][6] == "1" and got[0][-1].endswith("PTC_s1")
        ok &= got[1][-1] == "--resume" and got[1][-2].endswith("PTC_s2") and len(got) == 2
        check("2 train: seed 0 line = run_m4_stage1.sh's; seed S and PTC_s<S>; bad --out refused", bool(ok), f"{old} | {new0}")

        seen = {}

        class FakeLT:
            @staticmethod
            def bench(batch, T, n, dev, workers, kind="PT", arm="A"):
                seen.update(batch=batch, T=T, n=n, kind=kind, arm=arm)
                return {"kind": kind, "arm": arm}

        class FakeP:
            write_json = staticmethod(lambda p, o: Path(p).write_text(json.dumps(o)))
        sw = MT.swap
        MT.swap = lambda: (FakeP, FakeLT)
        V.main(["bench", "--kind", "PT", "--arm", "C", "--batch", "8", "--clip", "13", "--steps", "500", "--out", str(TD / "b.json"), "--device", "cpu"])
        MT.swap = sw
        ok = seen == {"batch": 8, "T": 13, "n": 500, "kind": "PT", "arm": "C"}
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4")
        src = subprocess.run(["bash", "-c", f'source "{ROOT}/thread0-clothsize/repro/env.sh" >/dev/null 2>&1; env -0'], capture_output=True, text=True)
        env.update(dict(x.split("=", 1) for x in src.stdout.split("\0") if "=" in x))
        env.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4")
        r = subprocess.run([str(REAL_PY), "-I", str(CODE / "m4_train_v2.py"), "bench", "--kind", "PT", "--arm", "C", "--batch", "2", "--clip", "13",
                            "--steps", "2", "--workers", "0", "--device", "cpu", "--out", str(TD / "bench_real.json")], capture_output=True, text=True, env=env,
                           cwd=ROOT / "thread0-clothsize", timeout=1800)
        jb = json.load(open(TD / "bench_real.json")) if r.returncode == 0 else {}
        ok &= r.returncode == 0 and jb.get("arm") == "C" and jb.get("kind") == "PT" and jb.get("finite") is True
        check("3 bench gets the arm and kind; real 2-step CPU bench of arm C", bool(ok), r.stderr[-400:] if r.returncode else "")

        ref = TD / "ref" / "PTC_s0"
        ref.mkdir(parents=True)
        for f in ("config.json", "mid4_inputs.json"):
            shutil.copy2(REF / f, ref / f)
        c0, i0 = json.load(open(ref / "config.json")), json.load(open(ref / "mid4_inputs.json"))

        def mk(name, cfg_upd, inp_upd):
            d = TD / "ref" / name
            d.mkdir()
            json.dump(dict(c0, **cfg_upd), open(d / "config.json", "w"))
            json.dump(dict(i0, **inp_upd), open(d / "mid4_inputs.json", "w"))
            return d
        good = mk("PTC_s1", {"seed": 1, "shared_tensors_sha256": "x", "started_utc": "t", "device": {"gpu": "NVIDIA GeForce RTX 3090"}, "host": "h"}, {"utc": "t"})
        lr = mk("PTC_s2", {"seed": 2, "shared_tensors_sha256": "x", "lr": 1.0}, {})
        inp = mk("PTC_s3", {"seed": 3, "shared_tensors_sha256": "x"}, {"stats_sha256": "other"})
        same = mk("PTC_s4", {"seed": 0}, {})
        rc = [V.main(["vseed", "--run", str(d), "--ref", str(ref), "--out", str(TD / f"vs_{d.name}.json")]) for d in (good, lr, inp, same)]
        ok = rc == [0, 3, 3, 3] and json.load(open(TD / "vs_PTC_s2.json"))["config_keys_not_allowed"] == ["lr"]
        check("4 vseed: seed/init/time/card/host pass; lr, a mid4 input, the reference seed fail", bool(ok), str(rc))

        a = TD / "c200" / "new"
        a.mkdir(parents=True)
        script = TD / "writer.py"
        script.write_text("import json, sys, time\nopen(sys.argv[1], 'a').write(json.dumps({'kind': 'train', 'step': 200, 'loss': 1.0}) + '\\n')\n"
                          "time.sleep(120)\n")
        t0 = time.time()
        rec, rcp, how = V.run_until_first_record([sys.executable, str(script), str(a / "log.jsonl")], a / "log.jsonl", 200, 60)
        ok = rec is not None and rec["step"] == 200 and how == "stopped after the record" and time.time() - t0 < 60
        b0 = TD / "c200" / "ref"
        b0.mkdir()
        recs = [{"kind": "train", "step": 200, "lr": 1e-5, "loss": 0.5, "grad_norm": 1.0, "sec_per_step": 0.1, "gpu_peak_gib": 3.0},
                {"kind": "train", "step": 400, "lr": 2e-5, "loss": 0.4}]
        for d, rs, extra in ((b0, recs, {}), (a, [dict(recs[0], sec_per_step=0.2, gpu_peak_gib=3.5)], {"started_utc": "later"})):
            (d / "log.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rs))
            cfg = dict(c0, **extra)
            cfg["device"] = dict(c0["device"], cuda_visible_devices="1" if d == a else "0")
            json.dump(cfg, open(d / "config.json", "w"))
            json.dump(dict(i0, utc="t" if d == a else i0["utc"]), open(d / "mid4_inputs.json", "w"))
        ok &= V.compare_200(a, b0)["passed"]
        (a / "log.jsonl").write_text(json.dumps(dict(recs[0], loss=0.5000001)) + "\n")
        r1 = V.compare_200(a, b0)
        (a / "log.jsonl").write_text(json.dumps(recs[0]) + "\n")
        json.dump(dict(json.load(open(a / "config.json")), wd=0.0), open(a / "config.json", "w"))
        r2 = V.compare_200(a, b0)
        ok &= not r1["passed"] and r1["record_keys_differing"] == ["loss"] and not r2["passed"] and r2["config_keys_not_allowed"] == ["wd"]
        check("5 check200: runner stops after the record; comparison equal / loss differs / config differs", bool(ok), how)

        W = TD / "w"
        code = W / "results" / "cloth_mid4"
        code.mkdir(parents=True)
        for s in ("SHA256SUMS_m4_stage1", "SHA256SUMS_m4_c_seed"):
            copy_listed(CODE, code, s)
        lc = W / "results" / "lc6_patch"
        lc.mkdir(parents=True)
        for s in ("SHA256SUMS_stage0", "SHA256SUMS_stage1"):
            copy_listed(ROOT / "results" / "lc6_patch", lc, s)
        (W / "thread0-clothsize" / "repro").mkdir(parents=True)
        (W / "thread0-clothsize" / "repro" / "env.sh").write_text("true\n")
        (W / "runs" / "cloth_mid4" / "stage1").mkdir(parents=True)
        (W / "runs" / "cloth_mid4" / "stage1" / "STAGE1_DONE").write_text("x\n")
        r0 = W / "train_runs" / "cloth_mid4" / "PTC_s0"
        r0.mkdir(parents=True)
        for f in ("config.json", "mid4_inputs.json"):
            shutil.copy2(REF / f, r0 / f)
        fake = TD / "bin" / "python"
        fake.parent.mkdir()
        fake.write_text(FAKE.replace("__REAL__", str(REAL_PY)))
        fake.chmod(0o755)
        log = TD / "fake.jsonl"
        base = {k: v for k, v in os.environ.items() if not k.startswith(("DINO_", "M4_", "FAKE_"))}
        base.update(DINO_WORK=str(W), M4_PY=str(fake), FAKE_LOG=str(log), CUDA_VISIBLE_DEVICES="")
        sh = lambda seed, **kw: subprocess.run(["bash", str(code / "run_m4_c_seed.sh"), str(seed)], capture_output=True, text=True,   # noqa: E731
                                               env=dict(base, **kw), timeout=600)
        s1 = sh(1)
        calls = [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []
        st1 = W / "runs" / "cloth_mid4" / "stage1_s1"
        ok = s1.returncode == 0 and (st1 / "STAGE1_DONE").exists() and json.load(open(st1 / "v_seed.json"))["passed"]
        ok &= any(c[2] == "bench" and c[c.index("--arm") + 1] == "C" and c[c.index("--kind") + 1] == "PT" and c[c.index("--out") + 1] == str(st1 / "bench.json")
                  for c in calls)
        ok &= any(c[2] == "train" and c[3:] == ["--seed", "1"] for c in calls) and (W / "train_runs" / "cloth_mid4" / "PTC_s1" / "TRAIN_DONE").exists()
        s2 = sh(2, FAKE_NONFINITE="1")
        st2 = W / "runs" / "cloth_mid4" / "stage1_s2"
        ok &= s2.returncode == 2 and json.load(open(st2 / "status.json"))["diverged"] == ["PTC_s2"] and (st2 / "STAGE1_DIVERGED").exists() \
            and (W / "train_runs" / "cloth_mid4" / "PTC_s2_try1").exists()
        t0 = time.time()
        s3 = sh(3, FAKE_BADCFG="1")
        st3 = W / "runs" / "cloth_mid4" / "stage1_s3"
        ok &= s3.returncode != 0 and (st3 / "STAGE1_FAILED").exists() and "V-seed" in (st3 / "STAGE1_FAILED").read_text() and time.time() - t0 < 50
        s0 = sh(0)
        ok &= s0.returncode != 0 and not (W / "runs" / "cloth_mid4" / "stage1_s0").exists()
        check("6 run_m4_c_seed.sh: seed 1 names and arm C, divergence status, V-seed stops a bad config, seed 0 refused", bool(ok),
              (s1.stdout[-300:] + s2.stdout[-200:] + s3.stdout[-200:] + s0.stderr[-100:]))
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
