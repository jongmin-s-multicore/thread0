"""Test of fig_u_k_long.py (Lab 2026-12-08; Coder2). CPU, temporary folder. Only pass / fail is printed.
  1 SHA256SUMS_paper_mid4_long holds the new files; the passed v1 set unchanged
  2 the figure from report_v2/values.json: png, pdf, json; the 4.2 and 2.48 rows equal the means of the three seeds' u_k of the report (computed here), 50 steps;
    gate_failed_rows are B in W2 and C in W3 as counted here from the report's G-long; the json holds the values file's sha256
  3 a values file whose sha256 is not the one in the list stops
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
         envs/dino_wm/bin/python results/paper_figures/mid4/tests/test_figs_long.py
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FIG = HERE.parent
ROOT = FIG.parents[2]
PY = ROOT / "envs" / "dino_wm" / "bin" / "python"
VALUES = ROOT / "runs" / "long_rollout" / "report_v2" / "values.json"
base = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
TD = Path(tempfile.mkdtemp(prefix="paper_mid4_long_", dir=base))
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="", DINO_WORK=str(ROOT), OMP_NUM_THREADS="4")
FAILS, N = [], [0]


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-400:]})" if info and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def run(args):
    return subprocess.run([str(PY), str(FIG / "fig_u_k_long.py")] + [str(a) for a in args], capture_output=True, text=True, env=ENV, cwd=str(ROOT))


def t1():
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_paper_mid4_long", "SHA256SUMS_paper_mid4"], cwd=FIG, capture_output=True, text=True)
    check("1 sha256 of the long set and the passed v1 set", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(FIG / "SHA256SUMS_paper_mid4_long") if l.strip()}
    check("1 SHA256SUMS_paper_mid4_long files", names == {"fig_u_k_long.py", "tests/test_figs_long.py"}, names)


def t2():
    out = TD / "u"
    p = run(["--out", out])
    ok = p.returncode == 0 and all(out.with_suffix(x).exists() for x in (".png", ".pdf", ".json"))
    check("2 figure written", ok, p.stderr[-300:])
    if not ok:
        return
    J, V = json.load(open(out.with_suffix(".json"))), json.load(open(VALUES))
    check("2 json records the values file sha256", hashlib.sha256(VALUES.read_bytes()).hexdigest() in J["inputs_sha256"].values())
    bad = []
    for s in ("a420", "a248"):
        for r, nm, ks in (("B", "DINO-WM", (1, 2, 3)), ("M", "M (DINO-WM + PT-C recipe)", (0, 1, 2)), ("C", "PT-C", (0, 1, 2))):
            want = np.mean([[np.nan if x is None else x for x in V["sizes"][s]["rows"][f"{r}_s{k}"]["u_k"]] for k in ks], 0)
            got = np.array(J["panels"][s]["rows"][nm]["mean"])
            if len(got) != 50 or not np.allclose(got, want, rtol=0, atol=1e-12, equal_nan=True):
                bad.append(f"{s} {r}")
    check("2 rows = means of the three seeds' u_k, 50 steps", bad == [], bad)
    own = {w: [r for r, ks in (("B", (1, 2, 3)), ("C", (0, 1, 2))) if sum(V["checks"]["G-long"][f"{r}_s{k}"][w]["passed"] for k in ks) < 2] for w in ("W1", "W2", "W3")}
    check("2 gate rows: B in W2, C in W3", J["gate_failed_rows"] == own == {"W1": [], "W2": ["B"], "W3": ["C"]}, (J["gate_failed_rows"], own))


def t3():
    bad = TD / "values.json"
    shutil.copy(VALUES, bad)
    bad.write_text(bad.read_text() + "\n")
    p = run(["--out", TD / "b", "--values", bad])
    check("3 another values file stops", p.returncode != 0 and not (TD / "b.png").exists(), p.returncode)


try:
    for t in (t1, t2, t3):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
