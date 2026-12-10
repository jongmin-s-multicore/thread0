#!/usr/bin/env python3
"""gen_acwm_v6.py: gen_acwm_v5.py (SHA256SUMS_gen_acwm_v5 e073b4f4, sent for V, imported unchanged) with one Sim per process in the smoke (Coder0 2026-12-09; Engineer V of v4/v5 failed:
the smoke made a Sim in v1's smoke, a second in v4's and a third in v5's, and pyflex.init cannot be called twice in one process: glAssert, rc 134, the same as benchall).
  - smoke_cmd runs v5's smoke_cmd with every module's name "Sim" bound to a function that makes the Sim once and gives the same object back for the same config (a different config or other
    keywords raise, never a silent reuse). The names are put back when the smoke ends. A Sim is made again for every episode (reset makes a new scene), so one object is enough.
  - the settling friction pair is not used by this scene any more (design 22: friction 1.0, no pair); the code for it stays in v4/v5 (V-handoff is "not applicable" without a pair).
Everything else is v5's.
usage: as gen_acwm_v5.py
"""
import json
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gen_acwm_v5 as V5  # noqa: E402

V4, V3, V, B = V5.V4, V5.V3, V5.V, V5.B
_MODULES = (B, V, V3, V4, V5)
SIM_CLASS = V5.Sim
SIMS_MADE = [0]                                              # how many Sim objects this process made (the test reads it)


class OneSim:
    """a stand-in for the Sim class: the first call makes the Sim, later calls with the same arguments return it"""

    def __init__(self):
        self.sim, self.key = None, None

    def __call__(self, cfg=None, **kw):
        key = json.dumps([cfg, kw], sort_keys=True, default=str)
        if self.sim is None:
            self.sim, self.key = SIM_CLASS(cfg, **kw), key
            SIMS_MADE[0] += 1
        elif key != self.key:
            raise RuntimeError("the smoke asked for a Sim with another config: pyflex.init may be called once per process")
        return self.sim


def smoke_cmd(a):
    one = OneSim()
    old = [(m, m.Sim) for m in _MODULES]
    for m in _MODULES:
        m.Sim = one
    try:
        rc = V5.smoke_cmd(a)
    finally:
        for m, s in old:
            m.Sim = s
    f = Path(a.out) / "checks.json"
    res = json.load(open(f))
    res["code_sha256_v6"] = B.sha256(__file__)
    res["sims_made_in_smoke"] = SIMS_MADE[0]
    B.write_json(str(f), res)
    return rc


def main(argv=None):
    import argparse
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(allow_abbrev=False, add_help=False)
    ap.add_argument("out")
    ap.add_argument("--config", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--per", type=int, default=None)
    ap.add_argument("--n_far", type=int, default=4)
    ap.add_argument("--n_overlap", type=int, default=50)
    a, rest = ap.parse_known_args(argv)
    if a.smoke:
        return smoke_cmd(types.SimpleNamespace(out=a.out, config=a.config, per=(a.per or 20), n_far=a.n_far, n_overlap=a.n_overlap))
    return V5.main(argv)


if __name__ == "__main__":
    sys.exit(main())
