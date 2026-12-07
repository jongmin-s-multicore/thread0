"""cloth mid4 PT-C: evaluation of one run-checkpoint (design results/lab/design/20261206_cloth_mid4_ptc/design.md, 5, 7; Coder 2026-12-06). dino_wm env, GPU.

results/lc6_patch/lc6p_eval.py (passed, unchanged) is run with its own arguments after m4_train.swap(): the token statistics are the mid4 ones (so z1 and its copy
are in the PT-C-mid4 standardized space, design 5) and lc6p_train.action_table reads the mid4 raw-action file (lc6p_eval stops when those statistics differ from
the run's config.json record). Everything else is lc6p_eval's: the evaluation tokens of the 17 lc_common sets (Stage 0 of LC6-patch), the shared decoder pair
D_(n mod 2), steps 4-12 (rollout from the real frames 0-3, one step from the real k-4..k-1), px/roll, px/one, z1, z1/copy, roll_mean, one_mean, video tokens.
--out is required (lc6p_eval's default is the LC6-patch eval folder).
usage (cwd thread0-clothsize, env sourced): python results/cloth_mid4/m4_eval.py --run train_runs/cloth_mid4/PTC_s0 --step 61170 --out runs/cloth_mid4/eval/PTC_s0_e30.npz
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m4_train as MT  # noqa: E402


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--out" not in argv:
        raise SystemExit("--out is required")
    MT.swap()
    import lc6p_eval as E
    return E.main(argv)


if __name__ == "__main__":
    sys.exit(main())
