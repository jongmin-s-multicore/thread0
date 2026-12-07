"""cloth mid4 follow-up: evaluation of one M run-checkpoint (design results/lab/design/20261207_cloth_mid4_followup/design.md, 5.1, 7.2, 13; Lab 2026-12-07;
Coder). dino_wm env, cwd = thread0-clothsize, GPU (RTX 3090 Ti for the verdict, design 7.2).

results/lc6_patch/lc6p_eval.py (passed, unchanged) is run with its own arguments after m4_mtrain_v2.setup() (m4_train.swap: the mid4 token statistics and raw-action
file, so z1 and z1/copy are in the PT-C-mid4 standardized space of 14.4; lc6p_models.build gives MModel for arm M) and with lc6p_eval.run_batch pointed at
m4_mmodel_v2.run_batch (M's rollout from the real frame 3 and one step from the real frame k - 1, frames 4..12). Everything else is lc6p_eval's: the evaluation tokens
of the 17 sets, the shared decoder pair D_(n mod 2), px/roll, px/one, z1, z1/copy, roll_mean, one_mean, video tokens, the checks of the action statistics against
the run's config.json. The file has the keys of the PT-C files (the Analyst's sealed script reads them with the same functions).
--out is required: runs/cloth_mid4/eval/M_s<seed>_e<26..30>.npz.
usage (cwd thread0-clothsize, env sourced): python results/cloth_mid4/m4_meval.py --run train_runs/cloth_mid4/M_s0 --step 61170 --out runs/cloth_mid4/eval/M_s0_e30.npz
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m4_mtrain_v2 as T  # noqa: E402  (version 2: proprio_encoder(0) at every step, design 14.3)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--out" not in argv:
        raise SystemExit("--out is required")
    _, _, MM = T.setup()
    import lc6p_eval as E
    E.run_batch = MM.run_batch
    return E.main(argv)


if __name__ == "__main__":
    sys.exit(main())
