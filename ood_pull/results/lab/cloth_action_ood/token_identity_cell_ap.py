"""token_identity_cell.py of test A (not changed) on the data and the parts of A': a small wrapper for the Engineer's judgement of a cell that does not pass the token identity (criteria A'2). CPU.
token_identity_cell.py reads the data of its recompute stage from the folder of test A; this wrapper points that folder to the A' data and changes two defaults, nothing else:
  --data_root   the folder of the A' splits (default $DATASET_DIR/cloth_sim_action_ood_prime; the recompute stage reads <split>_test of it)
  --parts_glob  default runs/lab/cloth_action_ood_prime/eval/part_*.npz (the parts of the maxima table)
  --out         default results/lab/cloth_action_ood/values/token_identity_cell_ap.json (not the json of test A)
  --part, --label, --split, --episode, --step, --no_recompute, --threads, --device are those of token_identity_cell.py; --part is required here (its default is the part of test A).
The cell of a failing (label, split) is in values/ap2_check.json (new_keys.token_identity_cells: part, split, label, episode, step). With --no_recompute only the numbers of the npz are made (items 1-3);
without it the one episode is recomputed in float32 and float64 on the CPU with the environment of thread0/repro/env.sh (run_token_cell_ap.sh does that; add --device cuda only in a GPU job).
usage: bash results/lab/cloth_action_ood/run_token_cell_ap.sh --part <part npz> --label <label> --split <split, e.g. a125_n3> --episode N --step K [--no_recompute]
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import token_identity_cell as T  # noqa: E402

ROOT = os.environ["DINO_WORK"]
DATA_ROOT = os.environ.get("DATASET_DIR", os.environ["DINO_WORK"] + "/data") + "/cloth_sim_action_ood_prime"


def main():
    argv = sys.argv[1:]
    data_root = DATA_ROOT
    if "--data_root" in argv:
        i = argv.index("--data_root")
        data_root = argv[i + 1]
        del argv[i: i + 2]
    if "--part" not in argv:
        raise SystemExit("--part <npz of A'> is required (the default of token_identity_cell.py is the part of test A)")
    if "--parts_glob" not in argv:
        argv += ["--parts_glob", f"{ROOT}/runs/lab/cloth_action_ood_prime/eval/part_*.npz"]
    if "--out" not in argv:
        argv += ["--out", f"{HERE}/values/token_identity_cell_ap.json"]
    T.NEW_DATA = data_root  # the recompute stage builds its dataset with this folder (read when called)
    sys.argv = [sys.argv[0]] + argv
    T.main()


if __name__ == "__main__":
    main()
