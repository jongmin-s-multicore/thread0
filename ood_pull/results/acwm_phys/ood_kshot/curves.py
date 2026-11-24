"""ood_small/curves.py 와 같다. 모델 목록에 large, large_s1 (ood_large) 과 kshot<k> (InD + larger 25 + smaller k 개) 를 더했다.

usage (cwd = 레포 루트, env sourced):
  CUDA_VISIBLE_DEVICES=1 python <this> <out.npz> --models orig,ctrl,small,prev,large,large_s1,kshot1,kshot2,kshot4,kshot8,kshot16
"""
import os, sys

sys.path.insert(0, os.path.join(os.environ["DINO_WORK"], "results", "acwm_phys", "ood_small"))
import curves as C

C.MODELS.update({"large": ("train_cloth_h1f5_oodlarge", 15), "large_s1": ("train_cloth_h1f5_oodlarge_s1", 15)})
C.MODELS.update({f"kshot{k}": (f"train_cloth_h1f5_kshot{k}", 15) for k in (1, 2, 4, 8, 16)})
C.MODELS["kshot4_s1"] = ("train_cloth_h1f5_kshot4_s1", 15)  # k=4 replicate, seed 1
C.MODELS["kshot16_s1"] = ("train_cloth_h1f5_kshot16_s1", 15)  # k=16 replicate, seed 1
C.MODELS["kshot25"] = ("train_cloth_h1f5_kshot25", 15)  # k=25 rerun with the local pipeline (prev is the Colab run)

if __name__ == "__main__":
    C.main()
