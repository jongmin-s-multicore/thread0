"""Test of the card-check versions run_pm_eval_v5.sh and run_pm_tf_eval_v3.sh (Lab 2026-12-08 ~13:00Z: PM_ANY_CARD=1 skips the RTX 3090 Ti check and records the
card; without it the check is as before; Coder1 2026-12-08). CPU, bash only (a fake python prints the card name). No result value.
  1 SHA256SUMS_pm_eval_v5 and SHA256SUMS_pm_tf_eval_v3 hold the new files; the sums of v4 / v2 and earlier are unchanged; bash -n
  2 the new runners differ from v4 / v2 only in: the added header lines, ARGS_ALL (v5), the sha256 line (the new sum file added first) and the card block
  3 the card block, cut out of each new runner and run with fake cards:
      no PM_ANY_CARD, "NVIDIA GeForce RTX 3090 Ti" -> goes on, no any_card.log
      no PM_ANY_CARD, "NVIDIA GeForce RTX 3090"    -> fail (the failure marker), does not go on
      PM_ANY_CARD=0,  "NVIDIA GeForce RTX 3090"    -> fail
      PM_ANY_CARD=1,  "NVIDIA GeForce RTX 3090"    -> goes on; any_card.log has one line with the card, the stage and the script name
      PM_ANY_CARD=1,  "NVIDIA GeForce RTX 3060"    -> goes on; any_card.log has the second line
usage: CUDA_VISIBLE_DEVICES= python3 results/ptc_mech/tests/test_pm_any_card.py
"""
import difflib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PM = HERE.parent
TD = Path(tempfile.mkdtemp(prefix="pm_any_card_", dir=os.environ.get("TMPDIR") or tempfile.gettempdir()))
FAILS, N = [], [0]
PAIRS = {"run_pm_eval_v5.sh": "run_pm_eval_v4.sh", "run_pm_tf_eval_v3.sh": "run_pm_tf_eval_v2.sh"}


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-500:]})" if info and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def t1():
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_pm_eval_v5", "SHA256SUMS_pm_tf_eval_v3", "SHA256SUMS_pm_eval_v4", "SHA256SUMS_pm_eval_v3", "SHA256SUMS_pm_eval_v2",
                        "SHA256SUMS_pm_eval", "SHA256SUMS_pm_tf_eval_v2", "SHA256SUMS_pm_tf_eval"], cwd=PM, capture_output=True, text=True)
    check("1 sums (new and passed)", p.returncode == 0, p.stdout + p.stderr)
    n5 = {l.split()[1] for l in open(PM / "SHA256SUMS_pm_eval_v5") if l.strip()}
    n3 = {l.split()[1] for l in open(PM / "SHA256SUMS_pm_tf_eval_v3") if l.strip()}
    check("1 sum files list the new files", n5 == {"run_pm_eval_v5.sh", "tests/test_pm_any_card.py", "README_pm_any_card.md"}
          and n3 == {"run_pm_tf_eval_v3.sh", "tests/test_pm_any_card.py", "README_pm_any_card.md"}, (n5, n3))
    for f in PAIRS:
        check(f"1 bash -n {f}", subprocess.run(["bash", "-n", str(PM / f)]).returncode == 0)


def t2():
    for new, old in PAIRS.items():
        a, b = (PM / old).read_text().split("\n"), (PM / new).read_text().split("\n")
        rem = [l[1:] for l in difflib.unified_diff(a, b, lineterm="", n=0) if l.startswith("-") and not l.startswith("---")]
        add = [l[1:] for l in difflib.unified_diff(a, b, lineterm="", n=0) if l.startswith("+") and not l.startswith("+++")]
        bad_rem = [l for l in rem if not ("sha256sum -c" in l or "3090 Ti" in l or "card: $gpu" in l)]
        bad_add = [l for l in add if not (l.startswith("#") or l == 'ARGS_ALL="$*"' or "sha256sum -c" in l or "PM_ANY_CARD" in l or "3090 Ti" in l
                                          or l.strip() in ("else", "fi"))]
        check(f"2 {new} differs from {old} only in the header, sha256 and card lines", len(rem) == 3 and not bad_rem and not bad_add, (rem, bad_add))


def cut(name):
    """the card block of a runner: v5 = the card() function; v3 = the eval stage's lines from gpu=$($PY to log "card:"""
    lines = (PM / name).read_text().split("\n")
    if name == "run_pm_eval_v5.sh":
        i = lines.index("card() {")
        j = lines.index("}", i)
        return "\n".join(lines[i: j + 1]) + "\ncard\n"
    i = next(k for k, l in enumerate(lines) if l.strip().startswith("gpu=$($PY -c"))
    j = next(k for k in range(i, len(lines)) if lines[k].strip().startswith('log "card:'))
    return "\n".join(lines[i: j + 1]) + "\n"


HARNESS = '''set -euo pipefail
R=__R__; STAGE=eval; ARGS_ALL="eval F2a 0"; ROW=E4; VER=in; LAB=E4; PY=__PY__
fail() { echo "$STAGE: $1" > "$R/FAILED"; exit 1; }
log() { echo "$*"; }
__BLOCK__
echo x > "$R/WENT_ON"
'''


def t3():
    fake = TD / "fakepy"
    fake.write_text('#!/bin/bash\necho "$FAKE_CARD"\n')
    fake.chmod(0o755)
    for name in PAIRS:
        r = TD / name.replace(".sh", "")
        r.mkdir()
        h = TD / f"h_{name}"
        h.write_text(HARNESS.replace("__R__", str(r)).replace("__PY__", str(fake)).replace("__BLOCK__", cut(name)))
        cases = (("none", None, "NVIDIA GeForce RTX 3090 Ti", True, 0), ("none", None, "NVIDIA GeForce RTX 3090", False, 0),
                 ("0", "0", "NVIDIA GeForce RTX 3090", False, 0), ("1", "1", "NVIDIA GeForce RTX 3090", True, 1), ("1", "1", "NVIDIA GeForce RTX 3060", True, 2))
        for label, any_card, card, goes, n_log in cases:
            for f in ("FAILED", "WENT_ON"):
                if (r / f).exists():
                    (r / f).unlink()
            env = {k: v for k, v in os.environ.items() if k != "PM_ANY_CARD"}
            env["FAKE_CARD"] = card
            if any_card is not None:
                env["PM_ANY_CARD"] = any_card
            p = subprocess.run(["bash", str(h)], capture_output=True, text=True, env=env)
            log = (r / "any_card.log").read_text().split("\n")[:-1] if (r / "any_card.log").exists() else []
            ok = ((p.returncode == 0) is goes and (r / "WENT_ON").exists() is goes and (r / "FAILED").exists() is (not goes) and len(log) == n_log
                  and (n_log == 0 or (card in log[-1] and name in log[-1] and "eval" in log[-1])))
            check(f"3 {name}: PM_ANY_CARD={label}, {card.replace('NVIDIA GeForce ', '')} -> {'goes on' if goes else 'stops'}", ok,
                  (p.returncode, log, p.stdout[-200:], p.stderr[-200:]))


try:
    for t in (t1, t2, t3):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
raise SystemExit(1 if FAILS else 0)
