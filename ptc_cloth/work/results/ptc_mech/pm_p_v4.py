"""PT-C mechanism, candidate P v4: V-rerun v2 with R-TF seed 2's stored evaluation at its place (design results/lab/design/20261208_ptc_mechanism/design.md
51.11, 52; recipe split design 16.1: seed 2's verdict files are the RTX 3090 evaluations in runs/ptc_split/eval_s2_rtx3090/; Hardware's stop of 2026-12-08
11:27Z; Coder). pm_p_roll.py, pm_p.py (da0dbe30) and pm_p_v2.py (494f27f2) are used unchanged; only pm_p_v2.stored_file is replaced:
  RTF_s2 -> runs/ptc_split/eval_s2_rtx3090/PTTF_s2_e30.npz (pm_p_roll.STORED points at runs/ptc_split/eval/, where seed 2 has no file); every other row as v2.
The output is v2's v_rerun_v2.json, with "stored_override" and this file's sha256 added. m1, m2, m3, oracles: pm_p_v2.py's.
usage: CUDA_VISIBLE_DEVICES= python results/ptc_mech/pm_p_v4.py vrerun2
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pm_p_v2 as V  # noqa: E402

P, PR = V.P, V.PR
OVERRIDE = {"RTF_s2": (PR.ROOT / "runs/ptc_split/eval_s2_rtx3090/PTTF_s2_e30.npz", "px/roll/{key}")}
_stored_v2 = V.stored_file


def stored_file(row):
    return OVERRIDE[row] if row in OVERRIDE else _stored_v2(row)


V.stored_file = stored_file


def cmd_vrerun2():
    rc = V.cmd_vrerun2(None)
    f = V.OUT / "v_rerun_v2.json"
    j = json.load(open(f))
    j["stored_override"] = {r: {"file": str(p), "why": "recipe split 16.1: seed 2's verdict evaluation (RTX 3090)"} for r, (p, _) in OVERRIDE.items()}
    j["code_sha256"] = dict(j.get("code_sha256", {}), **{"pm_p_v4.py": P.sha256(__file__)})
    PR.write_json(f, j)
    return rc


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["vrerun2"]:
        return cmd_vrerun2()
    raise SystemExit("command: vrerun2 (m1, m2, m3, oracles: pm_p_v2.py)")


if __name__ == "__main__":
    sys.exit(main())
