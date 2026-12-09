# sand_sim 의 학습 입력과 학습 (Coder0, 2026-12-08)

설계 `results/lab/design/20261209_multi_amount/design.md` 의 1.3, 1.4, 3, 14.2, 19.2 절이다.

| file | 하는 일 |
|---|---|
| `sand_prep.py` | 행의 학습 목록 (roots), V-list, action file, token cache, DINO-WM slim, decoder cache |
| `sand_train.py` | PT-C 학습 (lc6p_train 의 data 칸 바꿈), 통계, DINO-WM model 읽기 (평가용) |
| `run_sand_train.sh` | 한 행의 prep → 학습 (host 에서) |
| `tests/test_sand_prep.py` | 시험 (CPU, 작은 가짜 data) |

## 행과 목록

- single: a100_train 0–899. multi: a075_train 0–299, a100_train 0–299, a150_train 0–299. multi 의 1.0 은 single 의 앞 300 이다 (V-list).
- 행마다 `<STORE>/roots/sand_<row>/ind_train/` 에 mp4 link 와 metadata.pt 를 만든다. PT-C 와 DINO-WM 이 같은 목록을 읽고, action 통계는 그 목록에서 낸다.
- 학습 시작이 21:00Z 를 넘으면 `SS_REDUCED=1` (600, 200 × 3) 을 쓴다 (14.2).

## 학습

- PT-C: cloth mid4 C 의 recipe 그대로다. data 칸만 바꾼다 (cache, token 통계, action file, action 폭 15).
- DINO-WM: cloth mid4 B 의 recipe (`repro/colab/predictor_multi.py`, 처음부터, batch 24, TF32 + bf16, 15 × 4,125 step) 다. checkpoint 는 epoch 14, 15 다.
- action 은 판의 (dx, dz, dyaw) 이고 frameskip 5 로 15 차원이다.
- 한계: lc6p_train 의 check_action_pairing 은 한 frame 민 action 이 차이를 보이는지 본다. dyaw 처럼 자주 0 인 차원에서 false 로 적힐 수 있고, 학습은 멈추지 않는다.

## 실행 (학습 host)

```
export SAND_RAW=<생성 split 폴더> SAND_STORE=<root>/data_ssd/sand_sim_train
bash <root>/results/sand_sim/run_sand_train.sh multi prep      # 학습 split 이 있으면
tmux new -d -s sand-ptc-multi 'CUDA_VISIBLE_DEVICES=0 bash <root>/results/sand_sim/run_sand_train.sh multi ptc 2>&1 | tee -a <log>'
tmux new -d -s sand-dino-multi 'CUDA_VISIBLE_DEVICES=0 bash <root>/results/sand_sim/run_sand_train.sh multi dino 2>&1 | tee -a <log>'
bash <root>/results/sand_sim/run_sand_train.sh single dec        # decoder split 이 있으면 (Coder2)
```

- 필요한 code: results/sand_sim, results/lc6_patch, results/lab/fixed_token, results/lehami_cloth (lc_common), thread0-clothsize (datasets, models, repro/colab, repro/eval), runs/cloth_size/slim/cloth_sim_slim.pt, torch_home (DINOv2).
- 순서는 prep (cache 는 GPU 몇 분) → 학습이다. PT-C 는 3060 에서 약 7 시간이다 (Push Sand 의 실제 6.8 시간). DINO-WM 은 500 step bench 로 어림한다.

## 시험

```
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
  envs/dino_wm/bin/python results/sand_sim/tests/test_sand_prep.py
```
