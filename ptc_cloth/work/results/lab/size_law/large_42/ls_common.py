"""ls_common.py of the 4.2x run (design results/lab/design/20261126_size_law_large_42/design.md 3 and 9; Engineer's criteria results/lab/shared/engineer/20261126_size_law_large_42.md 2; Coder 2026-11-26).
The constants and helpers of the large side with in-frame pairs (large_side/ls_common.py of 2026-11-25, sha256 771fce1f...) with the changes of this run and nothing else. Standard library only (no numpy).
The scripts gen_pairs.py, ls_select.py, ls_stage0.py and ls_plan.py in this folder are byte copies of the 11-25 files (sha256 equal): they import this file instead of the old one, so the code is the same and only these
constants differ:
  PAIRS_ROOT   /data/dinowm/data/cloth_sim_pairs_42 (NEW root, LS_PAIRS_ROOT overrides it). The 11-25 data in /data/dinowm/data/cloth_sim_pairs (OLD_PAIRS_ROOT) is read by C1 and V-same and never written
  RUNS         runs/lab/size_law/large_42 (logs, listings, markers of the generation)
  LS           results/lab/size_law/large_42
  N_MADE       a248 500 and a420 500: the numbers 0 - 499 of both sizes (the default of the generator and of ls_select.py: a run without --sizes makes these two sizes and no other)
  AREA         the six sizes (the old five and a420 = 4.2)
  LARGE        the old four and a420. The scripts take the large sizes that have data (selection.json sizes): the 4.2x run has a420 only. The old sizes stay in the tuple for C1 (LS_PAIRS=a350, the old
               3.5x sets) and so that the unchanged tests of the old scripts still run
  SCALE_FILES  a265, a280, a320, a350 as before; a420 from the same file as a350 (first round's ladder_scale_r0.json: names.a420.s = 1.8635, 32,025 particles; the scale is not fitted again)
The seed of the number i is 80,000,000 + i for the 2.48x and the 4.2x episode alike, as on 11-25 (PAIR_SEED_BASE is the old value): the 4.2x run reuses the seed block of the old pairs, so the same number has the same seed
in both runs. The seed check of gen_pairs.py compares it with the data of the first rounds (cloth_sim, cloth_sim_action_ood(_prime), cloth_sim_ladder: overlap 0), not with cloth_sim_pairs.

Data layout (new root /data/dinowm/data/cloth_sim_pairs_42; nothing of cloth_sim, cloth_sim_action_ood, cloth_sim_ladder or cloth_sim_pairs is written):
  gen/<size>_pair_n1/episode_<number>.mp4, .meta/episode_<number>.json, .frame0/episode_<number>.png   every generated episode of a size (gen_pairs.py); a number whose first attempt was unstable has
                                                                                                          .unstable/episode_<number>.json and no video
  sets/p<size>/<size>_pair_n1/ and sets/p<size>/a248_pair_n1/   the evaluation sets of one pair (ls_select.py): metadata.pt of the chosen 100 episodes (their own file names, e.g. episode_00017.mp4, so the two sets of a
                                                                 pair list the same names in the same order) and the video files as links to gen/
  sets/p000/a248_pair_n1/   the ninth set (B2): the first 100 stable 2.48x episodes by number, whether or not the cloth stays in the frame
"""
import os

ROOT = os.environ.get("DINO_WORK", "<ROOT>")
CLOTHSIM = f"{ROOT}/thread0-clothsim/repro/cloth_sim"
RES = f"{ROOT}/results/lab/size_law"
LS = f"{RES}/large_42"
RUNS = f"{ROOT}/runs/lab/size_law/large_42"
OLD_PAIRS_ROOT = "/data/dinowm/data/cloth_sim_pairs"
PAIRS_ROOT = os.environ.get("LS_PAIRS_ROOT", "/data/dinowm/data/cloth_sim_pairs_42")
GEN = f"{PAIRS_ROOT}/gen"
SETS = f"{PAIRS_ROOT}/sets"

PAIR_SEED_BASE = 80_000_000                          # the seed bundle 80,000,000 - 80,000,499 (cloth_sim 10,000,000 - 18,599,999, action-OOD 30,000,000 -, ladder 50,000,000 - 60,999,999, the S0 large sets 70,000,000 - 72,590,099)
PARTNER = "a248"                                     # the largest size of the training range
LARGE = ("a265", "a280", "a320", "a350", "a420")     # 2.65, 2.8, 3.2, 3.5 and 4.2 times (this run: a420)
N_MADE = {"a248": 500, "a420": 500}                  # episodes made per size in this run (numbers 0 ...)
AREA = {"a248": 2.48, "a265": 2.65, "a280": 2.8, "a320": 3.2, "a350": 3.5, "a420": 4.2}
N_SET = 100                                          # the episodes of a chosen set (K_s)
TARGET_MID = 14159.2375                              # cloth pixels at frame 3 for area 1.00 (cloth_env_ladder.TARGET_MID)
SCALE_FILES = {                                      # the fitted s of the sizes that are not one of the nine of cloth_env (the s of the first round's and of the second round's Stage 0, not fitted again)
    "a350": f"{ROOT}/runs/lab/size_law/s0/ladder_scale_r0.json",
    "a420": f"{ROOT}/runs/lab/size_law/s0/ladder_scale_r0.json",
    "a265": f"{ROOT}/runs/lab/size_law/s0_large/large_scale_r0.json",
    "a280": f"{ROOT}/runs/lab/size_law/s0_large/large_scale_r0.json",
    "a320": f"{ROOT}/runs/lab/size_law/s0_large/large_scale_r0.json",
}


def number_of_size(size):
    """a265 -> 2.65"""
    return AREA[size]


def reset_seed(i):
    """the reset seed of the number i: the same for the 2.48x episode and the large episode of a pair (design 3)"""
    return PAIR_SEED_BASE + int(i)


def split_name(size):
    return f"{size}_pair_n1"


def gen_dir(size, gen_root=None):
    return os.path.join(gen_root or GEN, split_name(size))


def episode_file(i):
    return f"episode_{int(i):05d}.mp4"


def set_root(size, sets_root=None):
    """the root of the evaluation sets of the pair of a large size (sets/p420) or of the ninth set (size None: sets/p000)"""
    return os.path.join(sets_root or SETS, "p000" if size is None else "p" + size[1:])
