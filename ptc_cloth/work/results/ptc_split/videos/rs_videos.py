"""PT-C recipe split cloth videos: GT | DINO-WM all9-lr s1 e30 | PT-C s1 e30 | R-TF s1 e30 | R-TF-q s1 e30, rollout and one-step versions with PNG frames of
steps 4, 8, 12 (Lab 2026-12-05 after the verdict was sealed: seed 1 is the seed H-p read and all three arms were evaluated on GPU 0; the video rule of the
user via Lab 2026-12-05). Pictures only; no verdict uses them. dino_wm env, cwd thread0-clothsize with repro/env.sh sourced, CPU. Coder 2026-12-05.
results/video_tools/vt_cloth.py makes the videos (passed): the eight episodes, the shared decoder pair, the two versions, PNGs, videos.json, README.
The three PT panels are vt_cloth.PTRef with a model builder (vt_cloth._BuiltPT, lc6p_videos.PTArm's lines; the rollout and one step are lc6p_eval's
lc_eval.forward("lehami") as in the stored evaluation):
  PT-C   train_runs/lc6_patch/PTC_s1, builder lc6p_models.build, stored runs/lc6_patch/eval/PTC_s1_e30.npz
  R-TF   train_runs/ptc_split/PTTF_s1, builder rs_models.build (arm TF = PT-C's network), stored runs/ptc_split/eval/PTTF_s1_e30.npz
  R-TF-q train_runs/ptc_split/PTTFQ_s1, builder rs_models.build (arm TFQ = QModel, q only), stored runs/ptc_split/eval/PTTFQ_s1_e30.npz
Checks (vt_cloth's form, against the stored evaluation of seed 1 on GPU 0): rollout roll_mean (relative) and px/roll; one step z1 over steps 4-12 relative
<= 1e-3 and px/one. The config's arm and seed are checked (PTRef asserts the arm; this file asserts seed 1 and the stored label).
usage (cwd thread0-clothsize, env sourced): CUDA_VISIBLE_DEVICES= python -I $DINO_WORK/results/ptc_split/videos/rs_videos.py [--out results/ptc_split/videos/out]
"""
import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("LP_ROOT") or os.environ.get("DINO_WORK") or HERE.parents[2])
sys.path.insert(0, str(ROOT / "results" / "video_tools"))
sys.path.insert(0, str(ROOT / "results" / "lc6_patch"))
sys.path.insert(0, str(HERE.parent))
import vt_cloth as VT  # noqa: E402
import lc6p_models as M  # noqa: E402
import rs_models as RM  # noqa: E402

SEED, EPOCH = 1, 30
# panel name, arm in config.json, run folder, stored evaluation, builder
PANELS = (("PT-C", "C", ROOT / "train_runs" / "lc6_patch" / "PTC_s1", ROOT / "runs" / "lc6_patch" / "eval" / "PTC_s1_e30.npz", M.build),
          ("R-TF", "TF", ROOT / "train_runs" / "ptc_split" / "PTTF_s1", ROOT / "runs" / "ptc_split" / "eval" / "PTTF_s1_e30.npz", RM.build),
          ("R-TF-q", "TFQ", ROOT / "train_runs" / "ptc_split" / "PTTFQ_s1", ROOT / "runs" / "ptc_split" / "eval" / "PTTFQ_s1_e30.npz", RM.build))


def pt_arm(name, arm, run, stored, builder, dev):
    """a vt_cloth.PTRef for one seed-1 run; stops when the run's seed or the stored file's label do not match"""
    cfg = json.load(open(Path(run) / "config.json"))
    if int(cfg["seed"]) != SEED or cfg["arm"] != arm:
        raise SystemExit(f"{run}: config seed {cfg['seed']} arm {cfg['arm']}, want seed {SEED} arm {arm}")
    a = VT.PTRef(name, arm, dev, run=run, stored=stored, builder=builder)
    if Path(stored).name != f"{a.a.label}.npz":
        raise SystemExit(f"{stored}: the label of the run at step {VT.STEP} is {a.a.label}")
    rec = a.record

    def record():
        return dict(rec(), panel=name, arm=arm, seed=SEED, epoch=EPOCH, builder=f"{builder.__module__}.build")

    a.record = record
    return a


def arms_of(dev):
    """the panels after GT: DINO-WM all9-lr s1 e30, then PANELS"""
    return [VT.DinoRef(dev, VT.sd_files_of())] + [pt_arm(n, arm, run, st, b, dev) for n, arm, run, st, b in PANELS]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    ap.add_argument("--out", default=str(HERE / "out"))
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args(argv)
    dev = VT.torch.device("cpu")
    VT.make(arms_of(dev), a.out, "PT-C recipe split 영상 (천, seed 1 e30)", threads=a.threads,
            code={"rs_videos.py": VT.P.sha256(__file__), "rs_models.py": VT.P.sha256(RM.__file__), "lc6p_models.py": VT.P.sha256(M.__file__)})
    return 0


if __name__ == "__main__":
    sys.exit(main())
