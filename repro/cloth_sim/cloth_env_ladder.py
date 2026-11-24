"""Cloth sizes beyond the nine of cloth_env.AREA, for the size conservation law test (design results/lab/design/20261119_size_conservation_law/design.md, 5, 6 and 9.1; request CC1).

cloth_env.py is not changed. This file puts the eight candidate sizes of the ladder into cloth_env.SIZES at run time with the same rule as the nine sizes (rule B: only the size changes; cloth_env.family_spec(s):
width 0.609 * s, height 0.582 * s, mid layout, no compression). A candidate is named like the nine: a<area x 100, three digits>.

  candidate   a020  a015  a012  a010   a300  a350  a420  a500
  AREA        0.20  0.15  0.12  0.10   3.0   3.5   4.2   5.0      (cloth pixels at frame 3 relative to the ACWM mid mean 14159.2375 at 512x512, as cloth_env.AREA)

s of a candidate is fitted like calib/tune_family.py (fit_ladder_s.py): the mean cloth pixel count at frame 3 (zero actions for the three settling steps, 8 episodes) becomes AREA * 14159.2375.
LADDER_SCALE0 is the first guess s = AREA ** 0.43 (the nine fitted scales follow it within 4 %); the fitted values are written by fit_ladder_s.py to a json file and read with load_scales().

Splits, seeds and the pair of n1 and n3 are in gen_ladder.py (LADDER_ORDER here fixes the seed offset of every size).
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cloth_env import AREA, FAMILY_SCALE, SIZES, family_spec  # noqa: E402

LADDER_AREA = {"a020": 0.20, "a015": 0.15, "a012": 0.12, "a010": 0.10, "a300": 3.0, "a350": 3.5, "a420": 4.2, "a500": 5.0}
SMALL_SIDE = ("a020", "a015", "a012", "a010")  # from the range edge 0.26 outwards: 0.20, 0.15, 0.12, 0.10
LARGE_SIDE = ("a300", "a350", "a420", "a500")  # from the range edge 2.48 outwards: 3.0, 3.5, 4.2, 5.0
BASELINE = ("a026", "ind", "a248")  # sizes of the training range that get new test splits n1 and n3 (100 + 100 episodes each, new seeds; Designer, design 6, 2026-11-19 05:20:55Z)
LADDER_ORDER = SMALL_SIDE + LARGE_SIDE + BASELINE  # the seed offset of a size is 1,000,000 * its index here (gen_ladder.py)
S_EXPONENT = 0.43
LADDER_SCALE0 = {name: round(a**S_EXPONENT, 4) for name, a in LADDER_AREA.items()}
TARGET_MID = 14159.2375  # ACWM mid mean of the cloth pixels at frame 3 (results/cloth_sim/calib/targets.json "mid")
S_MIN, S_MAX = 0.2, 3.5  # bounds of the fit


def target_pixels(name):
    """the cloth pixel count at frame 3 that the size should have (512x512)"""
    area = LADDER_AREA[name] if name in LADDER_AREA else AREA[name]
    return area * TARGET_MID


def load_scales(path):
    """{name: s} of a json written by fit_ladder_s.py ({"names": {name: {"s": ...}}}) or a plain {name: s}"""
    d = json.load(open(path))
    d = d.get("names", d)
    return {k: float(v["s"] if isinstance(v, dict) else v) for k, v in d.items()}


def register(scales=None):
    """put the candidate sizes into cloth_env.SIZES (the nine sizes of cloth_env are not touched). scales: {name: s}; default LADDER_SCALE0 (the first guess)"""
    scales = dict(LADDER_SCALE0 if scales is None else scales)
    for name, s in scales.items():
        assert name in LADDER_AREA, f"{name} is not a candidate of the ladder"
        SIZES[name] = family_spec(float(s))
    return scales


def split_name(size, kind, k):
    """<size>_<kind>_n<k>: kind pilot (Stage 0, 20 episodes) or test (S1, 100 episodes), k the noise scale (1 or 3): a010_pilot_n1, a010_test_n3, ind_test_n3"""
    return f"{size}_{kind}_n{format(float(k), 'g')}"
