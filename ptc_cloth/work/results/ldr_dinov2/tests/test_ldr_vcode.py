"""Test of ldr_vcode.py (design 15.6; Coder0 2026-12-08). CPU. Runs the comparison once into a temporary folder.
  1 SHA256SUMS_ldr_vcode holds the three files
  2 ldr_vcode runs, writes v_code.json with D1, D2, passed, the LDR commit and sha256; D1 and D2 pass; the LDR repository has no change afterwards
  3 the check can fail: with our D1 width changed to 0.4 the D1 comparison does not pass; with D2's kappa changed on our side only it does not pass
  4 a second run into the same file stops
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
         envs/dino_wm/bin/python results/ldr_dinov2/tests/test_ldr_vcode.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
LD = HERE.parent
ROOT = LD.parents[1]
PY = ROOT / "envs" / "dino_wm" / "bin" / "python"
base = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
TD = Path(tempfile.mkdtemp(prefix="ldr_vcode_", dir=base))
FAILS, N = [], [0]
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", DINO_WORK=str(ROOT))


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-600:]})" if info and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def git_state():
    return subprocess.run(["git", "-C", str(ROOT / "LDR"), "status", "--porcelain", "--ignored"], capture_output=True, text=True).stdout


def t1():
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_ldr_vcode"], cwd=LD, capture_output=True, text=True)
    check("1 SHA256SUMS_ldr_vcode", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(LD / "SHA256SUMS_ldr_vcode") if l.strip()}
    check("1 files", names == {"ldr_vcode.py", "tests/test_ldr_vcode.py", "README_ldr_vcode.md"}, names)


def t2_4():
    out = TD / "v_code.json"
    before = git_state()
    p = subprocess.run([str(PY), str(LD / "ldr_vcode.py"), "--out", str(out)], capture_output=True, text=True, env=ENV, cwd=str(TD))
    check("2 exit 0 and v_code.json", p.returncode == 0 and out.exists(), p.stderr[-800:])
    if out.exists():
        j = json.load(open(out))
        check("2 D1, D2, passed", j["D1"]["passed"] is True and j["D2"]["passed"] is True and j["passed"] is True and j["D1"]["residual_nonzero"] is True, j)
        check("2 LDR commit, sha, clean; code sha", bool(j["ldr_commit"]) and len(j["ldr_model_sha256"]) == 64 and set(j["code_sha256"]) == {"ldr_vcode.py", "ldr_d1.py", "ldr_d2.py"}, j)
    check("2 the LDR repository is unchanged", git_state() == before)
    p2 = subprocess.run([str(PY), str(LD / "ldr_vcode.py"), "--out", str(out)], capture_output=True, text=True, env=ENV, cwd=str(TD))
    check("4 a second run stops", p2.returncode != 0 and "never overwritten" in p2.stderr, p2.stderr[-300:])


def t3():
    code = r'''
import json, sys
sys.path.insert(0, sys.argv[1])
import torch
import ldr_vcode as V
import ldr_d1 as d1
import ldr_d2 as d2
d2.modules(); d1.modules()
LDR = V.load_ldr(sys.argv[2])
real_cls = d1.model_class()
class Bad(real_cls):
    def __init__(self, seed):
        super().__init__(seed); self.width = 0.4
def bad_ldr(**kw):
    kw["accel_scale"] = 0.5
    return LDR(**kw)
d1.model_class = lambda: Bad
r1 = V.v_d1(bad_ldr, torch, d1)
d1.model_class = lambda: real_cls
real_gate = d2.gate
d2.gate = lambda a0r, k: real_gate(a0r, k * 1.5)
r2 = V.v_d2(LDR, torch, d2)
print("RESULT " + json.dumps({"d1": r1["passed"], "d2": r2["passed"]}))
'''
    p = subprocess.run([str(PY), "-c", code, str(LD), str(ROOT / "LDR")], capture_output=True, text=True, env=ENV, cwd=str(TD))
    line = [l for l in p.stdout.split("\n") if l.startswith("RESULT ")]
    r = json.loads(line[-1][7:]) if line else {"stderr": p.stderr[-800:]}
    check("3 a changed width (D1) and a changed kappa (D2) do not pass", r.get("d1") is False and r.get("d2") is False, r)


try:
    for t in (t1, t2_4, t3):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
