"""run_ma_eval_v8.sh with a recording stand-in for python, called directly and behind results/ptc_other/py_with_stubs.sh. No data, no GPU, no result values.
usage: python tests/test_run_ma_eval_v8.py"""
import os
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
RUNNER = HERE / "run_ma_eval_v8.sh"
WRAP = HERE.parent / "ptc_other" / "py_with_stubs.sh"
N = [0, 0]


def check(name, ok):
    N[0] += bool(ok)
    N[1] += 1
    print(("ok   " if ok else "FAIL ") + name)


def run(tmp, stage, wrapped, fail=False, fail_at=1, seed=None, extra=None):
    log = tmp / "calls.txt"
    log.unlink(missing_ok=True)
    fake = tmp / "fakepy"
    fake.write_text('#!/bin/bash\necho "$PYTHONDONTWRITEBYTECODE|$*" >> "$CALLS"\n[ $(wc -l < "$CALLS") -ge $FAIL_AT ] && exit $FAKE_RC\nexit 0\n')
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    env = dict(os.environ, LP_ROOT=str(tmp), MA_RUNS=str(tmp / "runs"), MA_TRAIN=str(tmp / "train"), CALLS=str(log), FAKE_RC="3" if fail else "0", FAIL_AT=str(fail_at))
    env["MA_PY"] = str(WRAP) if wrapped else str(fake)
    env["PO_STUB_REAL_PY"] = str(fake)
    env.pop("MA_ENV", None)
    env.update(extra or {})
    rc = subprocess.run(["bash", str(RUNNER), stage] + ([] if seed is None else [str(seed)]), env=env, capture_output=True, text=True).returncode
    return rc, (log.read_text().splitlines() if log.exists() else [])


def main():
    tmp = Path(tempfile.mkdtemp())
    try:
        (tmp / "train" / "PTC_sand_multi_s0").mkdir(parents=True)
        (tmp / "train" / "PTC_sand_multi_s0" / "TRAIN_DONE").write_text("")
        for wrapped in (False, True):
            tag = "wrapper" if wrapped else "python"
            for stage, script, n in (("prep", "ma_eval_v2.py", 1), ("encdec", "ma_eval_v2.py", 1), ("rows", "ma_eval_v2.py", 5), ("tokens", "ma_eval_v2.py", 5),
                                     ("report", "ma_report_v4.py", 1)):
                rc, calls = run(tmp, stage, wrapped)
                args = [c.split("|", 1)[1].split() for c in calls]
                i = 1 if wrapped else 0
                good = rc == 0 and len(args) == n and all(a[i] == str(HERE / script) and (not wrapped or a[0].endswith("/run_with_stubs.py")) for a in args)
                if stage in ("rows", "tokens"):
                    good = good and all(a[a.index("--seed") + 1] == "0" for a in args)
                if stage == "report":
                    good = good and args[0][-1] == str(tmp / "runs")
                check(f"{tag} {stage}: calls and order of arguments", good)
                check(f"{tag} {stage}: DONE marker, no bytecode", (tmp / "runs" / f"{stage}_DONE").exists() and all(c.startswith("1|") for c in calls))
        for stage, at in (("prep", 1), ("encdec", 1), ("rows", 1), ("rows", 3), ("tokens", 1), ("tokens", 5), ("report", 1)):
            shutil.rmtree(tmp / "runs", ignore_errors=True)
            rc, calls = run(tmp, stage, True, fail=True, fail_at=at)
            mark = tmp / "runs" / f"{stage}_FAILED"
            check(f"{stage} failure at call {at}: exit 3, no DONE, stops there", rc == 3 and not (tmp / "runs" / f"{stage}_DONE").exists() and len(calls) == at)
            check(f"{stage} failure at call {at}: FAILED marker with stage and rc", mark.exists() and f"stage {stage} seed 0 rc 3" in mark.read_text())
        shutil.rmtree(tmp / "runs", ignore_errors=True)
        for stage in ("prep", "rows"):
            rc, _ = run(tmp, stage, True)
            check(f"{stage} success: no FAILED marker", rc == 0 and not (tmp / "runs" / f"{stage}_FAILED").exists())
        rc, _ = run(tmp, "nosuch", True)
        check("unknown stage: FAILED marker with the reason", rc == 1 and "rc 1 unknown stage" in (tmp / "runs" / "nosuch_FAILED").read_text())
        runs, train = tmp / "runs", tmp / "train"
        for cell in ("single", "multi"):
            (train / f"PTCTF_sand_{cell}_s0").mkdir(parents=True)
            (train / f"PTCTF_sand_{cell}_s0" / "TRAIN_DONE").write_text("")
        shutil.rmtree(runs)
        for wrapped in (False, True):
            rc, calls = run(tmp, "rows", wrapped)
            args = [c.split("|", 1)[1].split() for c in calls]
            i = 1 if wrapped else 0
            by = {}
            for a in args:
                by.setdefault((Path(a[i]).name, a[a.index("--row") + 1]), []).append(a[a.index("--ckpt") + 1])
            want5 = ["e30", "e29", "e28", "e27", "e26"]
            check(f"PT-C-TF rows with ma_eval_v3, PT-C with ma_eval_v2 ({'wrapper' if wrapped else 'python'})", rc == 0 and by == {
                ("ma_eval_v3.py", "PTCTF_multi"): want5, ("ma_eval_v3.py", "PTCTF_single"): want5, ("ma_eval_v2.py", "PTC_multi"): want5})
            shutil.rmtree(runs)
        shutil.rmtree(train)
        # which folders and weights the rows loop looks at, per seed and env
        for env_, seed in (("sand", 0), ("sand", 1), ("water", 0), ("water", 1)):
            for kind_dir in (f"PTC_{env_}_multi_s{seed}",):
                (train / kind_dir).mkdir(parents=True)
                (train / kind_dir / "TRAIN_DONE").write_text("")
            d = train / (f"DINOWM_{env_}_single" + ("" if seed == 0 else f"_s{seed}"))
            d.mkdir()
            (d / f"train_{env_}_sim_h1f5_single_s{seed}_ep15.pt").write_text("")
        (runs / "prep").mkdir(parents=True)
        (runs / "decoder").mkdir()
        want = {("PTC_multi", f"e{k}") for k in range(26, 31)} | {("DINOWM_single", "e15")}
        for env_ in ("sand", "water"):
            rc, calls = run(tmp, "rows", False, seed=1, extra={"MA_ENV": env_})
            args = [c.split("|", 1)[1].split() for c in calls]
            got = {(a[a.index("--row") + 1], a[a.index("--ckpt") + 1]) for a in args}
            check(f"{env_} seed 1 rows: the seed-1 folders, --seed 1, marker rows_s1_DONE", rc == 0 and got == want and len(args) == 6
                  and all(a[a.index("--seed") + 1] == "1" for a in args) and (runs / "rows_s1_DONE").exists() and not (runs / "rows_DONE").exists())
        links = [runs / "seed1" / d for d in ("prep", "decoder")]
        check("seed 1: prep and decoder are relative links to the seed-0 folders", all(p.is_symlink() and os.readlink(p) == f"../{p.name}" and p.resolve() == (runs / p.name).resolve() for p in links))
        (runs / "seed1" / "eval" / "PTC_multi_e30.npz").write_text("")
        (runs / "eval").mkdir(exist_ok=True)
        (runs / "eval" / "PTC_multi_e29.npz").write_text("")
        rc, calls = run(tmp, "rows", False, seed=1)
        check("seed 1 skips its own existing files only", rc == 0 and len(calls) == 5 and not any("--ckpt e30" in c for c in calls) and any("--ckpt e29" in c for c in calls))
        rc, calls = run(tmp, "report", False, seed=1)
        check("seed 1 report reads seed1/", rc == 0 and calls[0].split()[-1] == str(runs / "seed1") and (runs / "report_s1_DONE").exists())
        for stage in ("prep", "encdec"):
            rc, calls = run(tmp, stage, False, seed=1)
            check(f"{stage} with a seed stops without calling python", rc == 1 and not calls and "shared by the seeds" in (runs / f"{stage}_s1_FAILED").read_text())
        rc, calls = run(tmp, "report", False, extra={"MA_ENV": "water"})
        check("water report stops: no report script yet", rc == 1 and not calls and "no report script" in (runs / "report_FAILED").read_text())
        shutil.rmtree(runs)
        rc, calls = run(tmp, "rows", False, seed=1)
        check("seed 1 rows without the seed-0 prep stop", rc == 1 and not calls and "no " in (runs / "rows_s1_FAILED").read_text())
        (runs / "prep").mkdir()
        rc, calls = run(tmp, "tokens", False, seed=1)
        check("seed 1 tokens need prep only", rc == 0 and len(calls) == 6 and not (runs / "seed1" / "decoder").exists())
        for bad in ("01", "x", "-1"):
            rc, calls = run(tmp, "rows", False, seed=bad)
            check(f"seed {bad!r} refused", rc == 2 and not calls)
        rc, calls = run(tmp, "rows", False, extra={"MA_ENV": "cloth"})
        check("an unknown MA_ENV refused", rc == 2 and not calls)
    finally:
        shutil.rmtree(tmp)
    print(f"{N[0]}/{N[1]}")
    sys.exit(0 if N[0] == N[1] else 1)


if __name__ == "__main__":
    main()
