"""Host check before an evaluation under run_with_stubs (Engineer 2026-12-08, other-dataset record 28; Coder2). Run through the shim on the host:
  cd <checkout>; source repro/env.sh
  PO_STUB_REAL_PY=<the env's python> <code root>/results/ptc_other/py_with_stubs.sh <code root>/results/ptc_other/check_stub_chain.py
It imports, in the evaluations' order, what the DINOWM rows (plan.load_model, eval_pour_water) and the PT-C rows (po_sand_train.swap, lc6p_train, lc_eval)
import, and checks that eval_phyworld comes from $LH_ROOT/le-wm-phyworld/phyworld and lehami from $LH_ROOT/lehami (lh_common's paths) and that every module
under gym, wandb, submitit, skimage, env is a stub. Prints the two file paths and "check_stub_chain passed" or the failed item; exit 0 / 1. No value is printed.
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, ".")                     # cwd = the checkout (plan, datasets, utils)

# the order of po_sand_eval.cmd_eval / po_pour_eval.cmd_eval: the baseline (plan) first, then the October code, then the PT-C chain. The order matters:
# le-wm-phyworld/utils.py (on sys.path through lh_common) needs stable_pretraining, which the dino_wm env lacks; the checkout's utils, imported first by
# plan, is the one the evaluations use.
from plan import load_model  # noqa: E402,F401
sys.path.insert(0, "repro/eval")
import eval_pour_water  # noqa: E402,F401
import po_sand_train  # noqa: E402

po_sand_train.swap()
sys.path.insert(0, str(ROOT / "results" / "lc6_patch"))
import lc6p_train  # noqa: E402,F401
sys.path.insert(0, str(ROOT / "results" / "lehami_cloth"))
import lc_eval  # noqa: E402,F401
import po_pour_train  # noqa: E402,F401

lh = Path(os.environ.get("LH_ROOT", "$DINO_WORK")).resolve()
ep = Path(sys.modules["eval_phyworld"].__file__).resolve()
le = Path(sys.modules["lehami"].__file__).resolve()
roots = ("gym", "wandb", "submitit", "skimage", "env")
stubs = all(type(sys.modules[m]).__name__ == "StubModule" for m in sys.modules if m.split(".")[0] in roots)
print(f"eval_phyworld {ep}")
print(f"lehami {le}")
fail = []
if ep != lh / "le-wm-phyworld" / "phyworld" / "eval_phyworld.py":
    fail.append(f"eval_phyworld is not $LH_ROOT/le-wm-phyworld/phyworld/eval_phyworld.py (LH_ROOT {lh})")
if not str(le).startswith(str(lh / "lehami")):
    fail.append(f"lehami is not under $LH_ROOT/lehami (LH_ROOT {lh})")
if not stubs:
    fail.append("a module under gym, wandb, submitit, skimage or env is not a stub (run it through py_with_stubs.sh)")
print("check_stub_chain " + ("passed" if not fail else "FAILED: " + "; ".join(fail)))
sys.exit(1 if fail else 0)
