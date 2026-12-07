"""Test of lc6p_videos.py (Coder 2026-12-03; Engineer's check list results/lab/shared/engineer/20261203_lc6p_videos.md). dino_wm env, CPU, cwd thread0-clothsize with
repro/env.sh sourced. Made-up PT-A/B/C weights and decoders, a stand-in for the DINO-WM panel (its tokens = the real evaluation tokens), made-up stored evaluation files;
the evaluation tokens, frames, actions and counts are the real inputs. No result value is printed or kept.
  1. the six videos (the LC rule: three sets, rows 0 and 50), half_speed/ and grid.mp4; panels GT, DINO-WM all9-lr, PT-A, PT-B, PT-C in that order; the README table
     has the six rows and four scores; the DINO-WM checkpoint is noted "all9-lr seed 1 e30"
  2. V3: the GT panel's cloth px = counts.npz for every episode
  3. V6: the PT rollout of nine/ind row 0 made here by hand (standardize, lc_eval.forward("lehami", Z[:, :4], A, 3, 9), turn back) = the video's (relative difference of
     the mean token <= 1e-6 against a stored roll_mean set to the hand rollout); never overwritten
  (cwd thread0-clothsize, source repro/env.sh) CUDA_VISIBLE_DEVICES= python3 $DINO_WORK/results/lab/shared/coder/run_test_clean.py -- python -I $DINO_WORK/results/lc6_patch/tests/test_videos.py
"""
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("LP_ROOT") or os.environ.get("DINO_WORK") or HERE.parents[2])
TD = Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR") or str(ROOT / "runs")))
os.environ["LC6P_RUNS"], os.environ["LC6P_DEC"] = str(TD / "runs"), str(TD / "dec")
sys.path.insert(0, str(HERE.parent))
import lc6p_videos as VD  # noqa: E402

EV, TR, M, P, torch = VD.EV, VD.TR, VD.M, VD.P, VD.torch
torch.set_num_threads(6)
FAILS, N = [], [0]


def check(name, cond, detail=""):
    N[0] += 1
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail else ""), flush=True)
    if not cond:
        FAILS.append(name)


class StubDino:
    """stands in for DinoArm: its tokens are the real evaluation tokens; the stored values are zeros"""

    def __init__(self, dev):
        self.ev = json.load(open(P.EVTOK / "index.json"))
        self.path, self.sha = "made up", "made up"
        self.stored = {}

    def tokens(self, key, name):
        i = self.ev["sets"][key]["names"].index(name)
        return np.asarray(np.load(P.EVTOK / self.ev["sets"][key]["file"], mmap_mode="r")[i][P.L.RAW5], np.float32)


def setup():
    P.dino_env()
    import lc6p_decoder as D
    for p in (0, 1):
        dec, _ = D.build_decoder("cpu")
        torch.manual_seed(10 + p)
        for prm in dec.parameters():
            prm.data.normal_(0, 0.02)
        (TD / "dec" / f"D{p}").mkdir(parents=True)
        torch.save({"state": dec.state_dict()}, TD / "dec" / f"D{p}" / "decoder.pt")
    _, _, rec = TR.action_table()
    models = {}
    for arm in "ABC":
        run = TD / "train" / f"PT{arm}_s0"
        run.mkdir(parents=True)
        json.dump({"kind": "PT", "arm": arm, "seed": 0, "action": rec}, open(run / "config.json", "w"))
        torch.manual_seed(ord(arm))
        m = M.build("PT", arm, 0)
        with torch.no_grad():
            for prm in m.parameters():
                prm.add_(0.01 * torch.randn_like(prm))
        torch.save(m.state_dict(), run / f"weights_step{VD.STEP}.pt")
        models[arm] = m.eval()
    return models, rec


def hand_roll(m, rec):
    import h5py
    ev = json.load(open(P.EVTOK / "index.json"))
    tok = np.asarray(np.load(P.EVTOK / ev["sets"]["nine/ind"]["file"], mmap_mode="r")[0][P.L.RAW5])
    st = np.load(P.STATS)
    mu, sd = torch.as_tensor(st["token_mean"], dtype=torch.float32), torch.as_tensor(st["token_std"], dtype=torch.float32)
    with h5py.File(VD.MC.EVAL_H5, "r") as f:
        raw = f["nine/ind/action"][: P.T_RAW]
    with torch.no_grad():
        Z = ((torch.from_numpy(tok).float() - mu) / sd).reshape(1, 13, -1)
        A = m.action_encoder(EV.fs_actions(raw[None], torch.tensor(rec["mean"]), torch.tensor(rec["std"])))
        roll = EV.LE.forward("lehami", m, Z[:, :4], A, 3, 9)
        back = roll.reshape(9, 196, 384) * sd + mu
    return back.mean(1).numpy()


def main():
    try:
        models, rec = setup()
        ev = json.load(open(P.EVTOK / "index.json"))
        (TD / "runs" / "eval").mkdir(parents=True)
        (TD / "runs" / "stage0").mkdir(parents=True)
        for arm in "ABC":
            arr = {}
            for key, _, _ in VD.MC.SETS:
                n = len(ev["sets"][key]["names"])
                rm = np.zeros((n, 13, 384), np.float32)
                if key == "nine/ind":
                    rm[0, 4:] = hand_roll(models[arm], rec)
                arr[f"roll_mean/{key}"], arr[f"px/roll/{key}"] = rm, np.zeros((n, 13))
            np.savez(TD / "runs" / "eval" / f"PT{arm}_s0_e30.npz", **arr)
        VD.DinoArm = StubDino
        VD.DinoArm.stored = None
        stub_store = {}
        for key, _, _ in VD.MC.SETS:
            n = len(ev["sets"][key]["names"])
            stub_store[f"roll_mean/{VD.DINO_LABEL}/{key}"] = np.ones((n, 13, 384), np.float32)
            stub_store[f"px/roll_shared/{VD.DINO_LABEL}/{key}"] = np.zeros((n, 13))
        orig_init = StubDino.__init__

        def init(self, dev):
            orig_init(self, dev)
            self.stored = stub_store
        StubDino.__init__ = init
        args = ["--out", str(TD / "videos"), "--runs", str(TD / "train"), "--device", "cpu"]
        VD.main(args)
        j = json.load(open(TD / "videos" / "videos.json"))
        names = sorted(v["video"] for v in j["videos"])
        ok = len(names) == 6 and all((TD / "videos" / n_).exists() and (TD / "videos" / "half_speed" / n_).exists() for n_ in names) and (TD / "videos" / "grid.mp4").exists()
        ok &= j["panels"] == ["GT", "DINO-WM all9-lr", "PT-A", "PT-B", "PT-C"] and j["checkpoints"]["DINO-WM all9-lr"]["note"] == "all9-lr seed 1 e30"
        ok &= {(v["set"], v["row"]) for v in j["videos"]} == {(k, r) for k, _, _ in VD.MC.SETS for r in VD.MC.ROWS}
        rd = (TD / "videos" / "README.md").read_text()
        ok &= sum(1 for line in rd.splitlines() if line.startswith("| `")) == 6 and all(len(v["score_mean_abs_ln_px_ratio_steps_4_12"]) == 4 for v in j["videos"])
        check("1. six videos (three sets x rows 0, 50), half_speed, grid; panel order; README table; DINO-WM noted all9-lr seed 1 e30", ok)
        check("2. V3: the GT panel's cloth px = counts.npz for every episode", j["gt_px_equal_counts_all"] is True)
        v0 = next(v for v in j["videos"] if v["set"] == "nine/ind" and v["row"] == 0)
        ok = all(v0["V6"][f"PT-{arm}"]["roll_mean_rel_max"] <= 1e-6 for arm in "ABC")
        try:
            VD.main(args)
            ok &= False
        except SystemExit as e:
            ok &= "never overwritten" in str(e)
        check("3. V6: the PT rollout of nine/ind row 0 = the hand rollout (mean token, relative 1e-6); never overwritten", ok,
              "" if ok else json.dumps({a_: v0["V6"][f"PT-{a_}"] for a_ in "ABC"}))
    finally:
        shutil.rmtree(TD, ignore_errors=True)
    print(f"{N[0] - len(FAILS)}/{N[0]} ok" + (f"; FAILED: {FAILS}" if FAILS else ""), flush=True)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
