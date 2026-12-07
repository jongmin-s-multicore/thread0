"""Test of m4_report_f_p1.py (the Part 1 report, design 20261207_cloth_mid4_followup 16, 73421077; Lab 2026-12-07; Coder). CPU, small. No value is printed:
the made-up evaluation folder holds links to the passed C seed 0 files under C seed 1, 2 and M names, and only equality flags are compared.
  1 the passed files are unchanged (SHA256SUMS_m4_stage1, m4_stage2, m4_f); SHA256SUMS_m4_f_p1
  2 Part 1 in a folder of C and B only, then the same folder with M files added (M seed 0 links and a broken M_s1_e26.npz): the two outputs are equal
    (every key but "seconds"); no M path in inputs_sha256; the broken file is never opened (the run passes); V-complete passes on the C rows alone
  3 the full report (passed m4_report_f.py) on the folder with the M seed 0 links (broken file away): part1() of its values is bit equal to the Part 1
    report's "part1" (json values); the full report's V-complete fails (M seeds 1, 2 missing) while Part 1's passes
  4 contents: no D_way / D_form / M key in "part1", 5.4's word empty with the 16.4 note, H-share absent, the tables have no H-share line and an empty 5.4 line; 13.1 passed;
    --rows C gives the same "part1"; no --part / --rows refused; an existing output refused
usage: CUDA_VISIBLE_DEVICES= python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python -I results/cloth_mid4/tests/test_m4_report_f_p1.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
ROOT = CODE.parents[1]
REAL_PY = ROOT / "envs" / "dino_wm" / "bin" / "python"
EVAL = ROOT / "runs" / "cloth_mid4" / "eval"
TD = Path(tempfile.mkdtemp(prefix="m4p1_"))
FAILS, N = [], [0]


def check(name, cond, detail=""):
    N[0] += 1
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail else ""), flush=True)
    if not cond:
        FAILS.append(name)


def py(args):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4")
    return subprocess.run([str(REAL_PY), "-I"] + [str(x) for x in args], capture_output=True, text=True, env=env, timeout=1800)


def strip(j):
    j = dict(j)
    j.pop("seconds", None)
    return j


def walk_keys(x, out):
    if isinstance(x, dict):
        for k, v in x.items():
            out.add(str(k))
            walk_keys(v, out)
    elif isinstance(x, list):
        for v in x:
            walk_keys(v, out)
    return out


def main():
    try:
        p = subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS_m4_stage1", "SHA256SUMS_m4_stage2", "SHA256SUMS_m4_f", "SHA256SUMS_m4_f_p1"], cwd=CODE,
                           capture_output=True, text=True)
        sums = (CODE / "SHA256SUMS_m4_f_p1").read_text()
        check("1 passed files unchanged, sums", p.returncode == 0 and all(f in sums for f in ("m4_report_f_p1.py", "tests/test_m4_report_f_p1.py",
                                                                                          "README_m4_report_f_p1.md")), p.stdout)

        ev = TD / "eval"
        ev.mkdir()
        for f in ("dino_mid4.npz", "dino_mid4.json"):
            os.symlink(EVAL / f, ev / f)
        for j in (26, 27, 28, 29, 30):
            for k in (0, 1, 2):
                os.symlink(EVAL / f"PTC_s0_e{j}.npz", ev / f"PTC_s{k}_e{j}.npz")
        runs = TD / "runs"
        runs.mkdir()
        P1 = CODE / "m4_report_f_p1.py"
        common = ["--eval", ev, "--runs", runs]
        ra = py([P1, "--part", "1", "--out", TD / "a"] + common)
        for j in (26, 27, 28, 29, 30):
            os.symlink(EVAL / f"PTC_s0_e{j}.npz", ev / f"M_s0_e{j}.npz")
        (ev / "M_s1_e26.npz").write_bytes(b"not an npz")
        rb = py([P1, "--part", "1", "--out", TD / "b"] + common)
        ok = ra.returncode == 0 and rb.returncode == 0
        if ok:
            A, B = (json.load(open(TD / d / "m4f1_values.json")) for d in ("a", "b"))
            ok &= strip(A) == strip(B) and not any("/M_s" in k for k in B["inputs_sha256"]) and B["V-complete"]["passed"] is True
            ok &= (TD / "a" / "m4f1_tables.md").read_text() == (TD / "b" / "m4f1_tables.md").read_text()
        check("2 C-only folder vs the same folder with M files (one broken): equal outputs, no M input, V-complete on C", bool(ok),
              (ra.stderr[-400:] + rb.stderr[-400:]) if not ok else "")

        (ev / "M_s1_e26.npz").unlink()
        rf = py([CODE / "m4_report_f.py", "--out", TD / "full"] + common)
        ok = rf.returncode == 0
        if ok:
            sys.path.insert(0, str(CODE))
            import m4_report_f_p1 as Q
            F = json.load(open(TD / "full" / "m4f_values.json"))
            ok &= Q.part1(F) == B["part1"] and F["V-complete"]["passed"] is False and B["V-complete"]["passed"] is True
            ok &= F["per_seed"]["0"]["M"]["unread"] is None          # the full report did read M seed 0: the equality is not empty
        check("3 full report with M seed 0: part1() of its values bit equal to the Part 1 report", bool(ok), rf.stderr[-400:] if rf.returncode else "")

        ok = True
        keys = walk_keys(B["part1"], set())
        ok &= not any(k.startswith(("D_way", "D_form", "M_")) or k in ("M", "way", "form", "H-share", "opposite", "paper_word_key") for k in keys)
        ok &= B["part1"]["sentences"]["paper_word"] is None and "16.4" in B["part1"]["sentences"]["paper_word_note"]
        tl = (TD / "b" / "m4f1_tables.md").read_text().splitlines()
        ok &= not any(t.startswith("H-share") for t in tl) and any(t.startswith("5.4 의 말: <비움>") for t in tl)
        ok &= B["seed0_vs_passed_report"].get("passed") is True
        rc = py([P1, "--rows", "C", "--out", TD / "c"] + common)
        ok &= rc.returncode == 0 and json.load(open(TD / "c" / "m4f1_values.json"))["part1"] == B["part1"]
        r0 = py([P1, "--out", TD / "d"] + common)
        re_ = py([P1, "--part", "1", "--out", TD / "b"] + common)
        ok &= r0.returncode != 0 and not (TD / "d").exists() and re_.returncode != 0 and "never overwritten" in re_.stderr
        check("4 no M in part1, word empty with 16.4, no H-share, 13.1, --rows C, refusals", bool(ok), rc.stderr[-300:] if rc.returncode else "")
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
