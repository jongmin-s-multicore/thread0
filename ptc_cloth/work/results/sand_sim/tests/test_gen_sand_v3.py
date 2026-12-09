"""Test of gen_sand_v3.py / run_gen_sand_v3.sh (Coder0 2026-12-08). CPU; no pyflex needed for these checks.
  1 SHA256SUMS_gen_sand_v3 holds the files; version 2's sums still check; bash -n
  2 importing gen_sand_v3 sets the start radius 2.75 (board_path starts there; 65 and 276 frames), settle 120; the runner points to gen_sand_v3.py
"""
import subprocess
import sys
from pathlib import Path

import numpy as np

SS = Path(__file__).resolve().parent.parent
FAILS, N = [], [0]


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-400:]})" if info and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_gen_sand_v3"], cwd=SS, capture_output=True, text=True)
check("1 SHA256SUMS_gen_sand_v3", p.returncode == 0 and len(p.stdout.split("\n")) >= 4, p.stdout + p.stderr)
check("1 version 2 unchanged", subprocess.run(["sha256sum", "-c", "SHA256SUMS_gen_sand_v2"], cwd=SS, capture_output=True).returncode == 0)
check("1 bash -n", subprocess.run(["bash", "-n", str(SS / "run_gen_sand_v3.sh")]).returncode == 0)
sys.path.insert(0, str(SS))
import gen_sand_v3 as V  # noqa: E402

ok = all(abs(np.hypot(*V.G.board_path(np.random.default_rng(i), nf)[0, :2]) - 2.75) < 1e-9 for i in range(20) for nf in (65, 276))
check("2 start radius 2.75, settle 120", ok and V.G.START_R == 2.75 and V.G.SETTLE == 120)
txt = (SS / "run_gen_sand_v3.sh").read_text()
check("2 the runner calls gen_sand_v3.py of its folder", 'GEN=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/gen_sand_v3.py' in txt)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
