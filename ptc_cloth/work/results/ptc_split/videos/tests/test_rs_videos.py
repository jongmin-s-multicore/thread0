"""Test of rs_videos.py (Coder 2026-12-05). dino_wm env, CPU, cwd thread0-clothsize with repro/env.sh sourced. Real seed-1 checkpoints and their stored
evaluation files (GPU 0), real evaluation tokens; one episode (nine/ind row 0). No result value is printed or kept: only check flags and relative differences.
  1. pt_arm: the three panels build with their builders (PT-C lc6p_models, R-TF and R-TF-q rs_models); the record names the arm, seed 1, epoch 30 and the
     weights sha; a run of another seed (PTC_s0) stops; a stored file of another label stops; R-TF-q's predictor is rs_models.QPredictor
  2. make on nine/ind 0 with GT | DINO-WM | PT-C | R-TF | R-TF-q: panel order; one step passes (z1 over steps 4-12 against the stored file, 1e-3) for the three
     PT panels and DINO-WM; rollout roll_mean relative max < 1e-4 for the three PT panels; frames 0-3 of the PT panels are the real tokens; 6 PNGs equal; never
     overwritten
  (cwd thread0-clothsize, source repro/env.sh) CUDA_VISIBLE_DEVICES= python3 $DINO_WORK/results/lab/shared/coder/run_test_clean.py -- python -I $DINO_WORK/results/ptc_split/videos/tests/test_rs_videos.py
"""
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("LP_ROOT") or os.environ.get("DINO_WORK") or HERE.parents[3])
sys.path.insert(0, str(HERE.parent))
import rs_videos as V  # noqa: E402

VT, torch = V.VT, V.VT.torch
P = VT.P
FAILS, N = [], [0]
SETS = [("nine/ind", "범위 안", "1.00x", [0])]


def check(name, cond, detail=""):
    N[0] += 1
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail else ""), flush=True)
    if not cond:
        FAILS.append(name)


def main():
    td = Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR") or str(ROOT / "runs")))
    try:
        torch.set_num_threads(8)
        dev = torch.device("cpu")
        arms = V.arms_of(dev)
        names = [a.name for a in arms]
        recs = [a.record() for a in arms[1:]]
        ok = names[1:] == ["PT-C", "R-TF", "R-TF-q"]
        ok &= [r["arm"] for r in recs] == ["C", "TF", "TFQ"] and all(r["seed"] == 1 and r["epoch"] == 30 and len(r["sha256"]) == 64 for r in recs)
        ok &= [r["builder"] for r in recs] == ["lc6p_models.build", "rs_models.build", "rs_models.build"]
        ok &= isinstance(arms[3].a.model.predictor, V.RM.QPredictor) and not isinstance(arms[2].a.model.predictor, V.RM.QPredictor)
        stops = []
        for args in ((("PT-C", "C", ROOT / "train_runs" / "lc6_patch" / "PTC_s0", ROOT / "runs" / "lc6_patch" / "eval" / "PTC_s0_e30.npz", V.M.build)),
                     (("R-TF", "TF", ROOT / "train_runs" / "ptc_split" / "PTTF_s1", ROOT / "runs" / "ptc_split" / "eval" / "PTTFQ_s1_e30.npz", V.RM.build))):
            try:
                V.pt_arm(*args, dev)
                stops.append(False)
            except SystemExit:
                stops.append(True)
        ok &= stops == [True, True]
        check("1. pt_arm: three panels with their builders, records, seed and label checks stop, R-TF-q is the q-only predictor", ok, f"{names} {stops}")

        out = td / "videos"
        res = VT.make(arms, out, "test", threads=8, sets=SETS)
        v = res["videos"][0]
        ok = res["panels"] == ["GT"] + names
        rel = {}
        for nm in names:
            ok &= v["onestep"]["checks"][nm].get("passed") is True
        for nm in ("PT-C", "R-TF", "R-TF-q"):
            rel[nm] = v["rollout"]["checks"][nm]["roll_mean_rel_max"]
            rel[nm + " z1"] = v["onestep"]["checks"][nm].get("z1_rel")
            ok &= rel[nm] < 1e-4
        ok &= len(res["pngs"]) == 6 and res["pngs_all_equal"] and res["gt_px_equal_counts_all"]
        import h5py
        ev = json.load(open(P.EVTOK / "index.json"))
        tok13 = np.asarray(np.load(P.EVTOK / ev["sets"]["nine/ind"]["file"], mmap_mode="r")[0][P.L.RAW5])
        with h5py.File(VT.MC.EVAL_H5, "r") as eh:
            act = eh["nine/ind/action"][0: VT.L.T_RAW]
        c = VT.Ctx(key="nine/ind", row=0, name=v["episode"], number=v["episode_number"], tok13=tok13, raw_act=act, com=None)
        for a in arms[1:]:
            t, _ = a.roll(c)
            t1, _ = a.one(c)
            ok &= t.shape == (13, 196, 384) and np.array_equal(t[:4], np.asarray(tok13[:4], np.float32)) and np.array_equal(t1[:4], t[:4])
        try:
            VT.make(arms, out, "test", sets=SETS)
            ok = False
        except SystemExit as e:
            ok &= "never overwritten" in str(e)
        check("2. make (nine/ind 0): panels, one step passes for all four, rollout roll_mean rel < 1e-4, real frames 0-3, 6 PNGs, never overwritten", ok,
              ", ".join(f"{k} {x:.1e}" for k, x in rel.items() if x is not None))
    except (Exception, SystemExit) as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        check(f"raised {type(e).__name__}", False)
    finally:
        shutil.rmtree(td, ignore_errors=True)
    print(f"{N[0] - len(FAILS)}/{N[0]} ok" + (f"; FAILED: {FAILS}" if FAILS else ""), flush=True)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
