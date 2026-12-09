"""PT-C mechanism: evaluation of the teacher-forcing rows, version 2 (Engineer and Lab 2026-12-08). pm_tf_eval.py (passed, SHA256SUMS_pm_tf_eval, not changed) is
imported and run with one change: the slim of the outside E5 ("E5", "out") is this machine's E5 slim runs/ptc_mech/e5_train/cloth_sim_slim_h4.pt (the file the
Engineer used for 20.3's strict load and initref), not runs/ptc_mech/e5_mm/cloth_sim_slim_h4.pt (that folder exists only when the memmap E5 ran here; it did not).
PM_TF_E5_OUT_SLIM overrides the path. Before any command uses the outside E5, the slim must exist and its sha256 must be SLIM_SHA256; otherwise the command stops.
Every other row-version, command, argument and output is version 1's.
usage (cwd thread0-clothsize, env sourced): python results/ptc_mech/pm_tf_eval_v2.py {build|eval|collect|choice} ... (as pm_tf_eval.py)
"""
import hashlib
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pm_tf_eval as V1  # noqa: E402

SLIM = os.environ.get("PM_TF_E5_OUT_SLIM") or "runs/ptc_mech/e5_train/cloth_sim_slim_h4.pt"
SLIM_SHA256 = "9633a3aeae333add5a64b7d98e5ba7d3dd66f80f430df4aaf2e4874d05d27c5d"
V1.VERSIONS[("E5", "out")] = dict(V1.VERSIONS[("E5", "out")], slim=SLIM)
_spec1 = V1.spec_of


def spec_of(row, version, states_dir=""):
    v = _spec1(row, version, states_dir)
    if (row, version) == ("E5", "out"):
        p = Path(v["slim"])
        if not p.exists():
            raise SystemExit(f"E5 out: the slim {p} is not there")
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        if h != SLIM_SHA256:
            raise SystemExit(f"E5 out: the slim {p} has sha256 {h[:16]}.., not {SLIM_SHA256[:16]}.. (the Engineer's 20.3 file)")
    return v


V1.spec_of = spec_of


def main(argv=None):
    return V1.main(argv)


if __name__ == "__main__":
    sys.exit(main())
