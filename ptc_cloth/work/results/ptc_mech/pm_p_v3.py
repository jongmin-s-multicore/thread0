"""PT-C mechanism, candidate P v3: pm_p_v2.py with design 53's rule for the family value (design results/lab/design/20261208_ptc_mechanism/design.md 52, 53;
Designer 2026-12-08; Coder). pm_p_roll.py, pm_p.py (da0dbe30) and pm_p_v2.py (494f27f2) are used unchanged.

53: a seed whose V-rerun (52) fails is not read (as v2). The family value of B and C needs two or more readable seeds; with one or none, rows[B or C] is
  {"unreadable": "읽지 못함 (check: V-rerun)"} (the readable seed's own values stay in per_seed and its m1_<row>.npz). The narrative rows (M and the nine-size
  rows) give a family value with one or more readable seeds (v2's rule).
The json of m1, m2, m3 is v2's with: "seeds" = the readable seeds of every row (their per_seed entries and, for m1, m1_<row>.npz exist; m3: the seeds in a
  value, as its per_seed), "seeds_in_value" = the seeds the family value is the mean of, "family_min_seeds" = {"B": 2, "C": 2, "other": 1}.
Commands: m1, m2, m3, oracles (as pm_p_v2.py); vrerun2 is pm_p_v2.py's.
usage: CUDA_VISIBLE_DEVICES= python results/ptc_mech/pm_p_v3.py m1
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pm_p_v2 as V  # noqa: E402

P, PR = V.P, V.PR
MIN_SEEDS = {"B": 2, "C": 2}
_v2_filtered = V.filtered
_READ = {}


def filtered():
    design, unread = _v2_filtered()
    _READ.clear()
    _READ.update({f: list(ss) for f, ss in P.SEEDS.items()})
    P.SEEDS = {f: ss for f, ss in P.SEEDS.items() if len(ss) >= MIN_SEEDS.get(f, 1)}
    return design, unread


def cmd_m(which):
    V.filtered = filtered
    rc = V.cmd_m(which)
    f = V.OUT / f"{which}.json"
    j = json.load(open(f))
    fams = list(j["seeds_design"])
    j["seeds_in_value"] = {k: P.SEEDS.get(k, []) for k in fams}
    j["seeds"] = {k: _READ.get(k, []) for k in fams} if which != "m3" else dict(j["seeds_in_value"])   # m3's per_seed holds only the seeds in a value
    j["family_min_seeds"] = {"B": 2, "C": 2, "other": 1}
    for k in fams:
        if not P.SEEDS.get(k):
            j.setdefault("rows", {})[k] = {"unreadable": V.UNREAD}
    j["code_sha256"] = dict(j.get("code_sha256", {}), **{"pm_p_v3.py": P.sha256(__file__)})
    PR.write_json(f, j)
    return rc


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd = argv[0] if argv else ""
    if cmd in ("m1", "m2", "m3"):
        return cmd_m(cmd)
    if cmd == "oracles":
        return V.main(["oracles"])
    raise SystemExit("commands: m1, m2, m3, oracles (vrerun2: pm_p_v2.py)")


if __name__ == "__main__":
    sys.exit(main())
