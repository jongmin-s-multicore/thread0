#!/usr/bin/env python3
"""gen_sand_v3.py: gen_sand.py (version 2, SHA256SUMS_gen_sand_v2 9ce7a4f2, passed, imported unchanged) with the shape values chosen by the sweep of design
19.1 on host5 (sweep1, 2026-12-08): settle 120 (version 2's default) and the board's start radius 2.75 = the 3.0x pile's r99 2.45 + 0.3 (was 2.3).
Only gen_sand.START_R is changed before gen_sand.main(); every command and option is version 2's. Run by run_gen_sand_v3.sh.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen_sand as G  # noqa: E402

START_R = 2.75
G.START_R = START_R
assert G.SETTLE == 120

if __name__ == "__main__":
    sys.exit(G.main())
