"""PT-C mechanism: evaluation of the self-fed rows and V-frame, version 2 (design results/lab/design/20261208_ptc_mechanism/design.md 27.1; Lab 2026-12-08;
Coder). dino_wm env, cwd = thread0-clothsize, GPU (RTX 3090 Ti for the verdict).

Version 1 (pm_eval.py, SHA256SUMS_pm_eval 77655a82, passed, not changed) is imported and run with two changes:
  rows     R1 and R1b (pm_r1.setup: m4_train.swap, then rs_train.patch, so lc6p_eval's model module builds TF and TFQ) join E3, E6, F2a, F2b and the T1 rows;
           eval and vframe work on them as on the others (27.1: R1 and R1b pass the gate with V-frame)
  vcheck   --need_c false now means false (version 1 read the string "false" as true; the Engineer's note, record 22): the value is turned into a bool before
           version 1's cmd_vcheck runs
Every command, argument and output is version 1's.
usage (cwd thread0-clothsize, env sourced): python results/ptc_mech/pm_eval_v2.py {eval|vframe|vsample|vsample_c|vcheck|collect} ... (as pm_eval.py)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pm_eval as V1  # noqa: E402

V1.ROWS.update({"R1": "pm_r1", "R1b": "pm_r1"})
_vcheck1 = V1.cmd_vcheck


def cmd_vcheck(a):
    a.need_c = (a.need_c == "true") if isinstance(a.need_c, str) else bool(a.need_c)
    return _vcheck1(a)


V1.cmd_vcheck = cmd_vcheck


def main(argv=None):
    return V1.main(argv)


if __name__ == "__main__":
    sys.exit(main())
