"""OoD smaller 영상: 학습에 없던 smaller episode 를 첫 실제 프레임과 action 으로 끝까지 예측한 rollout 영상 (episode 하나가 파일 하나).
2x3 패널: Real | Encoder->Decoder | InD only / InD + larger | InD + larger, seed 1 | InD + smaller.
episode 는 발표 영상과 같은 대표 smaller 홀수 번호 episode 셋이다 (모든 모델에게 학습에 없던 것).
패널 라벨에 그 프레임의 천 픽셀 수를 적는다 (talk_render.py 와 같은 방식).

usage (cwd = $DINO_WM, env sourced):
  CUDA_VISIBLE_DEVICES=1 python <this> <out dir> [--scale 2]
"""
import os, sys, json, argparse
from pathlib import Path
import numpy as np
import torch
import imageio
from omegaconf import OmegaConf

WORK = os.environ["DINO_WORK"]
sys.path.insert(0, os.path.join(WORK, "results", "talk_ind_ood", "tools"))
import talk_render as TR

KEY = "cloth"
PANELS = [("Real", "real"), ("Encoder->Decoder", "recon"), ("InD only", "orig"),
          ("InD + larger", "large"), ("InD + larger, seed 1", "large_s1"), ("InD + smaller", "small")]
MODELS = {"orig": ("train_cloth_h1f5", 15), "large": ("train_cloth_h1f5_oodlarge", 15),
          "large_s1": ("train_cloth_h1f5_oodlarge_s1", 15), "small": ("train_cloth_h1f5_oodsmall", 15)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--scale", type=int, default=2)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    spec = TR.SPEC[KEY]
    cfg = OmegaConf.load(TR.CKPT / spec["base"][0] / "hydra.yaml")
    H, f, env, fps = cfg.num_hist, cfg.frameskip, cfg.env.name, 3
    d, _, tf = TR.load_sets(KEY, cfg)["ood_test"]
    names = list(d.video_names)
    models = {k: TR.load(*v, cfg, args.device) for k, v in MODELS.items()}
    summary = {}
    for name in spec["hero"]["ood_test/smaller"]:
        e = names.index(name)
        vis, fa = TR.episode(KEY, d, tf, e, f)
        base = TR.frames_of(models["orig"], vis, fa, H, args.device)  # real, encoder->decoder and the rollout of the original model
        fr = {"real": base["real"], "recon": base["recon"], "orig": base["rollout"]}
        for k in ("large", "large_s1", "small"):
            fr[k] = TR.frames_of(models[k], vis, fa, H, args.device, recon=False)["rollout"]
        m = TR.measures(KEY, fr)
        n = len(fr["real"])

        def tile(k):
            cells = [TR.show(fr[kd][k], env, (f"{lab}  frame {k * f}" if kd == "real" else lab) + TR.amount_text(KEY, m, kd, k), args.scale)
                     for lab, kd in PANELS]
            rows = [TR.hcat(cells[:3]), TR.hcat(cells[3:])]
            return np.concatenate([rows[0], np.full((4, rows[0].shape[1], 3), 255, np.uint8), rows[1]], 0)

        clip = lambda fs: [fs[0]] * 2 + fs + [fs[-1]] * (2 * fps)  # hold the first and the last frame
        path = out / f"{name.replace('.mp4', '')}.mp4"
        imageio.mimsave(path, clip([tile(k) for k in range(n)]), fps=fps, macro_block_size=2)
        summary[name] = {kd: {"first": int(m["px"][kd][0]), "last": int(m["px"][kd][-1])} for _, kd in PANELS}
        print("wrote", path, {kd: v["last"] for kd, v in summary[name].items()}, flush=True)
    json.dump(summary, open(out / "summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
