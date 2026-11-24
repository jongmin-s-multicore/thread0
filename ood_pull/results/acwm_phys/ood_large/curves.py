"""ood_small/curves.py 와 같다. 모델 목록에 large (InD + larger 25, seed 0), large_s1 (seed 1) 을 더했다.

usage (cwd = $DINO_WM, env sourced):
  CUDA_VISIBLE_DEVICES=0 python <this> <out.npz> [--models orig,ctrl,small,prev,large,large_s1] [--max_eps N] [--device cuda]
"""
import os, sys

sys.path.insert(0, os.path.join(os.environ["DINO_WORK"], "results", "acwm_phys", "ood_small"))
import curves as C

C.MODELS.update({"large": ("train_cloth_h1f5_oodlarge", 15), "large_s1": ("train_cloth_h1f5_oodlarge_s1", 15)})

if __name__ == "__main__":
    C.main()
