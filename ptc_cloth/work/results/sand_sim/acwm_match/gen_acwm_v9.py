#!/usr/bin/env python3
"""gen_acwm_v9.py: gen_acwm_v8.py (SHA256SUMS_gen_acwm_v8 ada23765, imported unchanged: its paired_compare) with the record of the dropped pairs that the Designer asked for (design 20261209_sand_acwm_match 30.2 (a),
Coder0 2026-12-09): checks / contact_gate.json "paired20" gets n_kept (the pairs left), dropped_episodes (the original episode numbers of the pairs that failed in the simulation and were dropped with their
original) and stability_warning_n_below_18 (true when fewer than 18 of the 20 pairs are left: three or more dropped, the generation may be unstable; the scene is NOT dropped from the choice for it: tell Lab and
the Designer); the console prints a WARNING line then. The contact gate itself (v7's, with v8's paired comparison) is unchanged.
usage: as gen_acwm_v7.py (mode --contact_gate)"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gen_acwm_v7 as V7  # noqa: E402
import gen_acwm_v8 as V8  # noqa: E402
import contact_count as CC  # noqa: E402
from gen_acwm_v8 import paired_compare  # noqa: E402
from gen_acwm_v7 import (B, REF, TRAIN_AMOUNTS, JUDGED_AMOUNTS, C2_ORIGINAL_RISE, C2_TOL, compare, c2, contact_of, particle_agreement, roundtrip)  # noqa: E402,F401
import json  # noqa: E402,F401
import time  # noqa: E402,F401
import os  # noqa: E402,F401

_V7_TEXT = Path(V7.__file__).read_text()
SRC7 = _V7_TEXT[_V7_TEXT.index("def contact_gate(a):"): _V7_TEXT.index("\n\ndef main(argv=None):")]
N_MIN_STABLE = 18


def _source():
    src = SRC7
    for old, new in (('    rows, recs = [], []\n    for e in ref["calib20"]["episodes"][: a.n_cal]:', '    rows, recs, kept, dropped = [], [], [], []\n    for e in ref["calib20"]["episodes"][: a.n_cal]:'),
                     ('        if not ok:\n            continue\n        rows.append(contact_of(fr, e["poses"]))\n        recs.append(rec)\n    s = CC.summary(rows)',
                      '        if not ok:\n            dropped.append(int(e["episode"]))\n            continue\n        rows.append(contact_of(fr, e["poses"]))\n        recs.append(rec)\n        kept.append(e)\n    s = CC.summary(rows)'),
                     ('"compare": compare(s, r["E_c"], r["E_c_se"], r["F_c"], r["F_c_se"]),',
                      '"compare": paired_compare(rows, kept), "n_kept": len(kept), "dropped_episodes": dropped, "stability_warning_n_below_18": bool(len(kept) < N_MIN_STABLE),'),
                     ('    print("paired20", json.dumps(res["paired20"]["summary"]), res["paired20"]["compare"]["passed"], flush=True)',
                      '    print("paired20", json.dumps(res["paired20"]["summary"]), res["paired20"]["compare"]["passed"], flush=True)\n'
                      '    if res["paired20"]["stability_warning_n_below_18"]:\n        print(f"WARNING: only {len(kept)} of 20 pairs are left (dropped episodes {dropped}): tell Lab and the Designer; the scene is not dropped for it", flush=True)'),
                     ('"code_sha256": B.sha256(__file__),', '"code_sha256": B.sha256(__file__), "gen_acwm_v7_sha256": B.sha256(V7.__file__), "gen_acwm_v8_sha256": B.sha256(V8.__file__),')):
        if old not in src:
            raise RuntimeError(f"the v7 contact gate does not contain {old[:70]}")
        src = src.replace(old, new)
    return src


exec(compile(_source().replace("def contact_gate(a):", "def contact_gate_v9(a):", 1), "gen_acwm_v9_gate", "exec"), globals())
V7.contact_gate = contact_gate_v9


def main(argv=None):
    return V7.main(argv)


if __name__ == "__main__":
    sys.exit(main())
