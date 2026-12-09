"""Test of run_pp_eval_v3.sh and pp_vptc_npz.py (design 18, 647f8ce8; Engineer pusht 12, Lab 2026-12-07; Coder). Version 3 = version 2 (passed, 540e7008)
with V-ptc read from an npz of the 8 clips; tests 1-8 are version 2's on run_pp_eval_v3.sh, test 5 with the npz path, and test 9 is new. CPU, no model, no planning: a made-up DINO_WORK in TMPDIR with
copies of the code and goal files, links to the real weights (only their sha256 is read), and a fake interpreter that writes down every python command line
and makes empty outputs. The passed run_pp_eval.sh runs in the same made-up tree, so its command lines are the reference. No result value is opened.
  1 the passed files are unchanged (SHA256SUMS_pp_eval, SHA256SUMS_pp_train, SHA256SUMS_pp_eval_v2); run_pp_eval_v3.sh passes bash -n; SHA256SUMS_pp_eval_v3
    holds the new files
  2 every row's pp_plan.py command line without --targets / --out is the old one (A deq ptc deq1 10, B deq ptc 3, C deq ptc 2), the same DINO_WM_* variables;
    --targets is RUNS/targets/targets_<cell>.pkl (a link to the old file), --out RUNS/plan/<cell>_<row>
  3 the output shape for pp_analyst_read_v2.py: RUNS/plan/<cell>_<row>/plan.json, RUNS/targets/targets_<cell>.pkl.json, RUNS/stage1, RUNS/openloop/openloop.json
    (links into the old folder); host.json beside every plan; CELL_A_DONE, CELL_B_DONE; nothing written in the old folder's plan/
  4 cell C's rule reads RUNS: old B rows with >= 3 successes but RUNS's with fewer -> C_SKIPPED in RUNS, no C plan; RUNS's with >= 3 -> C runs; a missing B row
    -> refused
  5 V-host: vclips writes RUNS/vptc_clips; the vhost stage's pub command line equals the old prep's V-pub one (folder aside), V-ptc runs pp_vptc_npz.py on
    RUNS/vptc_clips (pp_check_eval.py is not called), an npz whose sha256 differs from its json is refused; vcompare: same successes -> ROWS_MAY_SPLIT (0),
    one episode differs -> ROWS_ONE_HOST (3), other goal file -> refused
  6 refusals: RUNS = the old folder, torch other than 2.3.0+cu121, a card other than RTX 3060, a row the cell has not, no interpreter; nothing planned
  7 PP_ENV_FILE sets the interpreter (a second fake one is used)
  8 report: the card check passes and pp_report.py / pp_videos.py get RUNS's folders; a row planned on another card -> the report is refused
  9 on this machine (CPU, the real token cache, dataset and PT-C weights): pp_check_eval.py vptc and pp_vptc_npz.py extract + vptc write the same rows, max_rel
    and passed (bit equal json values; nothing printed but the flag); the stand-in refuses an index it does not hold
usage: CUDA_VISIBLE_DEVICES= python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python -I results/pusht_planning_ptc/tests/test_pp_eval_v3.py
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
PP = HERE.parent
ROOT = PP.parents[1]
REAL_PY = ROOT / "envs" / "dino_wm" / "bin" / "python"
TD = Path(tempfile.mkdtemp(prefix="ppv3_"))
FAILS, N = [], [0]

FAKE = r'''#!/usr/bin/env bash
# fake interpreter of test_pp_eval_v2.py
REAL=__REAL__
if [ "$1" = "-c" ]; then
  case "$2" in *get_device_name*) printf '%s\n%s\n' "${FAKE_TORCH:-2.3.0+cu121}" "${FAKE_GPU:-NVIDIA GeForce RTX 3060}"; exit 0 ;; esac
  exec "$REAL" "$@"
fi
script=$2
case "$script" in
  *pp_vhost.py)
    if [ "$3" = versions ]; then
      exec "$REAL" -c 'import json, os, sys; from pathlib import Path; o = Path(sys.argv[1]); o.parent.mkdir(parents=True, exist_ok=True)
json.dump({"host": "testhost", "gpu": os.environ.get("FAKE_GPU", "NVIDIA GeForce RTX 3060"), "torch": os.environ.get("FAKE_TORCH", "2.3.0+cu121"),
           "env": {"DINO_WM_ROLLOUT_CHUNK": os.environ.get("DINO_WM_ROLLOUT_CHUNK")}}, open(o, "w"))' "$5"
    fi
    exec "$REAL" "$@" ;;
esac
exec "$REAL" -c '
import json, os, sys
from pathlib import Path
a = sys.argv[1:]
rec = {"py": os.environ.get("FAKE_NAME", "fake"), "argv": a, "env": {k: os.environ.get(k) for k in ("DINO_WM_ROLLOUT_CHUNK", "DINO_WM_SDPA", "DINO_WM_SKIP_SOLVED")}}
open(os.environ["FAKE_LOG"], "a").write(json.dumps(rec) + "\n")
if "--out" in a:
    o = Path(a[a.index("--out") + 1])
    if o.suffix == ".npz":
        import hashlib
        o.parent.mkdir(parents=True, exist_ok=True); o.write_bytes(b"clips")
        o.with_suffix(".json").write_text(json.dumps({"npz_sha256": hashlib.sha256(b"clips").hexdigest()}))
    elif o.suffix == ".json":
        o.parent.mkdir(parents=True, exist_ok=True); o.write_text("{}")
    else:
        o.mkdir(parents=True, exist_ok=True)
        name = {"pp_plan.py": "plan.json", "pp_report.py": "pp_values.json", "pp_videos.py": "videos.json"}.get(Path(a[1]).name)
        if name:
            (o / name).write_text("{}")
' "$@"
'''


def check(name, cond, detail=""):
    N[0] += 1
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail else ""), flush=True)
    if not cond:
        FAILS.append(name)


def make_world():
    W = TD / "w"
    code = W / "results" / "pusht_planning_ptc"
    (code / "tests").mkdir(parents=True)
    for sums in ("SHA256SUMS_pp_eval", "SHA256SUMS_pp_train", "SHA256SUMS_pp_eval_v2", "SHA256SUMS_pp_eval_v3"):
        shutil.copy2(PP / sums, code / sums)
        for line in (PP / sums).read_text().split("\n"):
            if line.strip():
                f = line.split(None, 1)[1].strip()
                (code / f).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(PP / f, code / f)
    for f in PP.glob("*.py"):
        if not (code / f.name).exists():
            shutil.copy2(f, code / f.name)
    (W / "thread0-pusht-lh" / "repro").mkdir(parents=True)
    (W / "thread0-pusht-lh" / "repro" / "env.sh").write_text("true\n")
    for name, py in (("fake", W / "envs" / "dino_wm" / "bin" / "python"), ("hostpy", W / "labwork" / "pusht" / "envs" / "dino_wm_pusht" / "bin" / "python")):
        py.parent.mkdir(parents=True)
        py.write_text(FAKE.replace("__REAL__", str(REAL_PY)).replace('os.environ.get("FAKE_NAME", "fake")', f'"{name}"'))
        py.chmod(0o755)
    (W / "train_runs").mkdir()
    os.symlink(ROOT / "train_runs" / "pusht_planning_ptc", W / "train_runs" / "pusht_planning_ptc")
    os.symlink(ROOT / "checkpoints", W / "checkpoints")
    (W / "data_ssd" / "pusht_planning_ptc").mkdir(parents=True)
    os.symlink(ROOT / "data_ssd" / "pusht_planning_ptc" / "stats.npz", W / "data_ssd" / "pusht_planning_ptc" / "stats.npz")
    old = W / "runs" / "pusht_planning_ptc"
    shutil.copytree(ROOT / "runs" / "pusht_planning_ptc" / "targets", old / "targets")
    (old / "stage1").mkdir(parents=True)
    (old / "stage1" / "STAGE1_DONE").write_text("x\n")
    (old / "openloop").mkdir()
    (old / "openloop" / "openloop.json").write_text("{}")
    (old / "vpub").mkdir()
    (old / "vpub" / "v_pub.json").write_text("{}")
    (old / "checks").mkdir()
    (old / "checks" / "v_ptc.json").write_text("{}")
    return W, code, old


def env_of(W, log, **kw):
    e = {k: v for k, v in os.environ.items() if not k.startswith(("PP_", "DINO_", "FAKE_"))}
    e.update(DINO_WORK=str(W), FAKE_LOG=str(log), DINO_WM_ROLLOUT_CHUNK="150", DINO_CKPT=str(W / "checkpoints"), CUDA_VISIBLE_DEVICES="")
    e.update({k: str(v) for k, v in kw.items()})
    return e


def sh(script, args, env):
    return subprocess.run(["bash", str(script)] + [str(x) for x in args], capture_output=True, text=True, env=env, timeout=1800)


def calls(log, script):
    if not log.exists():
        return []
    return [r for r in map(json.loads, log.read_text().splitlines()) if Path(r["argv"][1]).name == script]


def strip(argv):
    a, out = list(argv), []
    i = 0
    while i < len(a):
        if a[i] in ("--targets", "--out"):
            i += 2
            continue
        out.append(a[i])
        i += 1
    return out


def opt(argv, k):
    return argv[argv.index(k) + 1] if k in argv else None


def write_b(plan, deq, ptc):
    for row, k in (("deq", deq), ("ptc", ptc)):
        d = plan / f"B_{row}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "plan.json").write_text("{}")
        np.savez(d / "plan.npz", success=np.arange(30) < k)


def main():
    try:
        p = subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS_pp_eval", "SHA256SUMS_pp_train", "SHA256SUMS_pp_eval_v2", "SHA256SUMS_pp_eval_v3"], cwd=PP,
                           capture_output=True, text=True)
        sums3 = (PP / "SHA256SUMS_pp_eval_v3").read_text()
        b = subprocess.run(["bash", "-n", str(PP / "run_pp_eval_v3.sh")], capture_output=True, text=True)
        check("1 passed files unchanged, bash -n, new sums", p.returncode == 0 and b.returncode == 0
              and all(f in sums3 for f in ("run_pp_eval_v3.sh", "pp_vptc_npz.py", "tests/test_pp_eval_v3.py", "README_pp_eval_v3.md")), p.stdout[-300:])

        W, code, old = make_world()
        v1, v2 = code / "run_pp_eval.sh", code / "run_pp_eval_v3.sh"
        runs = W / "runs" / "pusht_planning_ptc_3060"
        L1, L2 = TD / "log_v1.jsonl", TD / "log_v2.jsonl"
        e1, e2 = env_of(W, L1), env_of(W, L2)
        rc1 = [sh(v1, [s], e1) for s in ("prep", "A", "B")]
        write_b(old / "plan", 5, 4)
        rc1.append(sh(v1, ["C"], e1))
        ok1 = all(r.returncode == 0 for r in rc1)
        rc2 = [sh(v2, [runs, "link"], e2)]
        for cell, rows in (("A", ("deq", "ptc", "deq1")), ("B", ("deq", "ptc"))):
            rc2 += [sh(v2, [runs, cell, r], e2) for r in rows]
        ok2 = all(r.returncode == 0 for r in rc2)
        old_plan_before = sorted(x.name for x in (old / "plan").iterdir())

        # 4 first: C reads RUNS's B rows (old B has 5 and 4 successes)
        write_b(runs / "plan", 2, 1)
        c_skip = sh(v2, [runs, "C", "deq"], e2)
        ok4 = c_skip.returncode == 0 and (runs / "C_SKIPPED").exists() and not (runs / "plan" / "C_deq").exists()
        (runs / "C_SKIPPED").unlink()
        write_b(runs / "plan", 1, 3)
        rc2 += [sh(v2, [runs, "C", r], e2) for r in ("deq", "ptc")]
        ok4 &= (runs / "plan" / "C_deq" / "plan.json").exists() and (runs / "plan" / "C_ptc" / "plan.json").exists() and (runs / "CELL_C_DONE").exists()
        nob = W / "runs" / "nob_3060"
        sh(v2, [nob, "link"], e2)
        r_nob = sh(v2, [nob, "C", "deq"], e2)
        ok4 &= r_nob.returncode != 0 and not (nob / "plan").exists()
        check("4 cell C's rule reads RUNS (skip, run, missing B refused)", bool(ok4), c_skip.stdout[-300:] + r_nob.stdout[-200:])

        P1 = {(opt(r["argv"], "--row"), Path(opt(r["argv"], "--out")).name): r for r in calls(L1, "pp_plan.py")}
        P2 = {(opt(r["argv"], "--row"), Path(opt(r["argv"], "--out")).name): r for r in calls(L2, "pp_plan.py")}
        want = [(row, f"{c}_{row}") for c, rows in (("A", ("deq", "ptc", "deq1")), ("B", ("deq", "ptc")), ("C", ("deq", "ptc"))) for row in rows]
        ok = ok1 and ok2 and all(k in P1 and k in P2 for k in want)
        det = []
        for k in want:
            if not ok:
                break
            a, b2 = P1[k]["argv"], P2[k]["argv"]
            same = strip(a) == strip(b2) and P1[k]["env"] == P2[k]["env"]
            t1, t2 = Path(opt(a, "--targets")), Path(opt(b2, "--targets"))
            same &= t1.name == t2.name and t2.parent == runs / "targets" and t2.resolve() == t1.resolve()
            same &= Path(opt(b2, "--out")) == runs / "plan" / k[1]
            if not same:
                det.append(f"{k}: {a} | {b2}")
            ok &= same
        check("2 every row's pp_plan.py command line equals the old one (targets, out aside), same DINO_WM_*", bool(ok),
              "; ".join(det)[-600:] or " ".join(r.stdout[-200:] + r.stderr[-200:] for r in rc1 + rc2 if r.returncode))

        ok = all((runs / "plan" / k[1] / "plan.json").exists() and (runs / "plan" / k[1] / "host.json").exists() for k in want)
        ok &= all((runs / "targets" / f"targets_{c}.pkl.json").exists() for c in "ABC") and (runs / "openloop" / "openloop.json").exists()
        ok &= all((runs / d).is_symlink() and (runs / d).resolve() == (old / d).resolve() for d in ("targets", "stage1", "openloop", "vpub"))
        ok &= (runs / "CELL_A_DONE").exists() and (runs / "CELL_B_DONE").exists() and (runs / "LINK_DONE").exists()
        ok &= old_plan_before == sorted(x.name for x in (old / "plan").iterdir())
        check("3 output shape for pp_analyst_read_v2.py, host.json, cell markers, old plan/ untouched", bool(ok))

        rc_vc = sh(v2, [runs, "vclips"], e2)
        VC = runs / "vptc_clips" / "vptc_clips.npz"
        ex = [r for r in calls(L2, "pp_vptc_npz.py") if r["argv"][2] == "extract"]
        ok5a = rc_vc.returncode == 0 and len(ex) == 1 and ex[0]["argv"][2:] == ["extract", "--out", str(VC)]
        VC.write_bytes(b"other")
        r_tamper = sh(v2, [runs, "vhost"], e2)
        ok5a &= r_tamper.returncode != 0 and "differs from its json" in r_tamper.stdout
        VC.write_bytes(b"clips")
        rv = sh(v2, [runs, "vhost"], e2)
        H = runs / "vhost" / subprocess.run(["hostname", "-s"], capture_output=True, text=True).stdout.strip()
        pub1 = [r for r in calls(L1, "pp_plan.py") if opt(r["argv"], "--row") == "pub"]
        pub2 = [r for r in calls(L2, "pp_plan.py") if opt(r["argv"], "--row") == "pub"]
        ok = rv.returncode == 0 and len(pub1) == 1 and len(pub2) == 1 and strip(pub1[0]["argv"]) == strip(pub2[0]["argv"]) \
            and Path(opt(pub2[0]["argv"], "--targets")).name == "targets_A10.pkl" and Path(opt(pub2[0]["argv"], "--out")) == H / "pub"
        vp = [r for r in calls(L2, "pp_vptc_npz.py") if r["argv"][2] == "vptc"]
        ok &= ok5a and not calls(L2, "pp_check_eval.py")
        ok &= len(vp) == 1 and vp[0]["argv"][2:] == ["vptc", "--clips_npz", str(VC), "--out", str(H / "v_ptc.json")] and (H / "VHOST_DONE").exists() \
            and (H / "versions.json").exists()
        hosts = []
        for i, k in enumerate((7, 7, 6)):
            d = TD / f"pub{i}"
            d.mkdir()
            s = np.arange(10) < k
            np.savez(d / "plan.npz", success=s, action_len=np.where(s, 5.0, np.inf), end_state=np.zeros((10, 7)) + 0.001 * i)
            json.dump({"targets_sha256": "t" if i < 2 else "t", "weights_sha256": "w", "n": 10, "row": "pub", "exact_plan_py_rollout": True, "max_iter": 10,
                       "planner": {}, "rollout_chunk": 150, "code_sha256": {}, "device": {"gpu": "NVIDIA GeForce RTX 3060"}}, open(d / "plan.json", "w"))
            hosts.append(d)
        c_ok = sh(v2, [runs, "vcompare", hosts[0], hosts[1]], e2)
        ok &= c_ok.returncode == 0 and (runs / "vhost" / "ROWS_MAY_SPLIT").exists()
        (runs / "vhost" / "v_host.json").unlink()
        c_bad = sh(v2, [runs, "vcompare", hosts[0], hosts[2]], e2)
        ok &= c_bad.returncode == 3 and (runs / "vhost" / "ROWS_ONE_HOST").exists() and not json.load(open(runs / "vhost" / "v_host.json"))["success_same_every_episode"]
        j = json.load(open(hosts[2] / "plan.json"))
        j["targets_sha256"] = "other"
        json.dump(j, open(hosts[2] / "plan.json", "w"))
        (runs / "vhost" / "v_host.json").unlink()
        c_ref = sh(v2, [runs, "vcompare", hosts[0], hosts[2]], e2)
        ok &= c_ref.returncode not in (0, 3) and not (runs / "vhost" / "v_host.json").exists()
        check("5 V-host: vclips, pub command line as the old V-pub, V-ptc on the npz, tampered npz refused; vcompare split / one host / refused", bool(ok),
              rc_vc.stdout[-200:] + r_tamper.stdout[-200:] + rv.stdout[-300:] + c_ok.stdout[-200:])

        n_before = len(calls(L2, "pp_plan.py"))
        bad = [sh(v2, [old, "A", "deq"], e2),
               sh(v2, [TD / "r_t", "link"], e2) and sh(v2, [TD / "r_t", "A", "deq"], env_of(W, L2, FAKE_TORCH="2.4.0+cu121")),
               sh(v2, [TD / "r_t", "A", "ptc"], env_of(W, L2, FAKE_GPU="NVIDIA GeForce RTX 3090")),
               sh(v2, [TD / "r_t", "B", "deq1"], e2),
               sh(v2, [TD / "r_t", "A", "deq"], env_of(W, L2, PP_PY=TD / "nopy"))]
        ok = all(r.returncode != 0 for r in bad) and len(calls(L2, "pp_plan.py")) == n_before and not (TD / "r_t" / "plan").exists()
        check("6 refusals: old folder, torch, card, row, interpreter; nothing planned", bool(ok), " | ".join(r.stdout.strip()[-120:] for r in bad))

        envf = TD / "host_env.sh"
        envf.write_text(f"export PP_PY={W / 'labwork' / 'pusht' / 'envs' / 'dino_wm_pusht' / 'bin' / 'python'}\n")
        r7 = sh(v2, [TD / "r_t", "A", "deq"], env_of(W, L2, PP_ENV_FILE=envf))
        last = calls(L2, "pp_plan.py")[-1]
        check("7 PP_ENV_FILE sets the interpreter", r7.returncode == 0 and last["py"] == "hostpy" and Path(opt(last["argv"], "--out")) == TD / "r_t" / "plan" / "A_deq",
              r7.stdout[-300:])

        rr = sh(v2, [runs, "report"], e2)
        rp, vd = calls(L2, "pp_report.py"), calls(L2, "pp_videos.py")
        ok = rr.returncode == 0 and len(rp) == 1 and len(vd) == 1 and json.load(open(runs / "cards.json"))["passed"]
        if ok:
            a = rp[0]["argv"]
            ok &= opt(a, "--out") == str(runs / "report") and opt(a, "--plan") == str(runs / "plan") and opt(a, "--targets") == str(runs / "targets") \
                and opt(a, "--status") == str(runs / "stage1" / "status.json") and opt(a, "--openloop") == str(runs / "openloop" / "openloop.json") \
                and opt(a, "--vpub") == str(runs / "vpub" / "v_pub.json")
            ok &= opt(vd[0]["argv"], "--plan") == str(runs / "plan") and Path(opt(vd[0]["argv"], "--out")) == code / "videos_pusht_planning_ptc_3060"
        hj = runs / "plan" / "B_ptc" / "host.json"
        j = json.load(open(hj))
        j["gpu"] = "NVIDIA GeForce RTX 3090"
        json.dump(j, open(hj, "w"))
        for f in ("cards.json", "REPORT_DONE"):
            (runs / f).unlink()
        shutil.rmtree(runs / "report")
        rr2 = sh(v2, [runs, "report"], e2)
        ok &= rr2.returncode != 0 and len(calls(L2, "pp_report.py")) == 1 and not json.load(open(runs / "cards.json"))["passed"]
        check("8 report: card check, RUNS's folders; another card refused", bool(ok), rr.stdout[-300:] + rr.stderr[-300:])

        src = subprocess.run(["bash", "-c", f'source "{ROOT}/thread0-pusht-lh/repro/env.sh" >/dev/null 2>&1; env -0'], capture_output=True, text=True,
                             env={k: v for k, v in os.environ.items() if not k.startswith(("PP_", "FAKE_", "DINO_"))})
        e9 = dict(x.split("=", 1) for x in src.stdout.split("\0") if "=" in x)   # the machine's env.sh, as run_pp_eval.sh sources it
        e9.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="8")
        rp_ = lambda *a: subprocess.run([str(REAL_PY), "-I"] + [str(x) for x in a], capture_output=True, text=True, env=e9, timeout=1800)   # noqa: E731
        q1 = rp_(PP / "pp_check_eval.py", "vptc", "--device", "cpu", "--out", TD / "v9" / "cache.json")
        q2 = rp_(PP / "pp_vptc_npz.py", "extract", "--out", TD / "v9" / "clips" / "vptc_clips.npz")
        q3 = rp_(PP / "pp_vptc_npz.py", "vptc", "--device", "cpu", "--clips_npz", TD / "v9" / "clips" / "vptc_clips.npz", "--out", TD / "v9" / "npz.json")
        ok = q1.returncode == 0 and q2.returncode == 0 and q3.returncode == 0
        if ok:
            j1, j2 = (json.load(open(TD / "v9" / f)) for f in ("cache.json", "npz.json"))
            ok &= j1["rows"] == j2["rows"] and j1["max_rel"] == j2["max_rel"] and j1["passed"] == j2["passed"] and j1["clips"] == j2["clips"] == 8
            sys.path.insert(0, str(PP))
            import pp_vptc_npz as VN
            st = VN.StoredItems(TD / "v9" / "clips" / "vptc_clips.npz")
            other = next(k for k in range(len(st)) if k not in st.pick)
            try:
                st[other]
                ok = False
            except KeyError:
                pass
        check("9 this machine: V-ptc on the cache and on the npz give the same json values; unknown index refused", bool(ok),
              (q1.stderr[-300:] + q2.stderr[-300:] + q3.stderr[-300:]) if not ok else "")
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
