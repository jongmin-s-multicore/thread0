# water_sim 의 학습 입력과 학습 (Coder0, 2026-12-09)

부탁은 Lab 이 했다. sand_sim 의 학습 묶음 (`SHA256SUMS_sand_prep` 5f2e9a10, `SHA256SUMS_sand_train_v2` e4a5bb3c) 을 복사해 dataset 의 이름과 경로만 바꿨다. sand 의 file 은 고치지 않았다.

| file | 원본 | 하는 일 |
|---|---|---|
| `water_prep.py` | `sand_sim/sand_prep.py` | 행의 학습 목록, V-list, action file, token cache, DINO-WM slim, decoder cache |
| `water_train.py` | `sand_sim/sand_train.py` | PT-C 학습, token 통계, DINO-WM model 읽기 (평가용) |
| `run_water_train.sh` | `sand_sim/run_sand_train_v2.sh` | 한 행의 prep → 학습, seed 인자 |
| `tests/test_water_prep.py` | `sand_sim/tests/test_sand_prep.py` | 시험 (CPU, 작은 가짜 data) |

## sand 와 다른 것

| 칸 | sand_sim | water_sim |
|---|---|---|
| 원본 split 기본 경로 | `$DATA/data/sand_sim` | `<root>/data_ssd/water_sim` (`WATER_RAW`) |
| STORE 기본 경로 | `<root>/data_ssd/sand_sim_train` | `<root>/data_ssd/water_sim_train` (`WATER_STORE`) |
| action 3 차원 | 판의 dx, dz, dyaw | 붓는 컵 회전축의 dx, dz 와 기울기 dθ (radian) |
| 환경 변수 | `SS_*`, `SAND_*` | `WT_*`, `WATER_*` (`WS_*` 는 water 생성기의 것이라 읽지 않는다) |

- 행 (학습 0.75, 1.0, 1.5 / single 은 1.0, 900 episode), 65 frame, frameskip 5, action 정규화 방법, token 통계, PT-C 와 DINO-WM 의 recipe, 학습 step 수는 같다. 시험 1 이 code 의 차이가 이름뿐인지 확인한다.

## 이름 (평가 code `ma_eval_v2.py` 가 읽는 것)

- PT-C: `train_runs/multi_amount/PTC_water_<row>_s<seed>/`
- DINO-WM: `DINOWM_water_<row>/` (seed 0), `DINOWM_water_<row>_s<k>/`; weight `train_water_sim_h1f5_<row>_s<seed>_ep14.pt`, `_ep15.pt`
- module `results/water_sim/water_train.py` 의 `swap(row)`, `dino_model(row, weights, device)`; `<STORE>/<row>/token_stats.npz`, `slim.pt`

## 실행

```
run_water_train.sh <single|multi> <prep|ptc|dino|dec> [seed]

export WATER_RAW=<학습 split 이 있는 폴더> WATER_STORE=<root>/data_ssd/water_sim_train
bash <root>/results/water_sim/run_water_train.sh multi prep
tmux new -d -s water-ptc-multi 'CUDA_VISIBLE_DEVICES=0 bash <root>/results/water_sim/run_water_train.sh multi ptc 2>&1 | tee -a <log>'
tmux new -d -s water-dino-multi 'CUDA_VISIBLE_DEVICES=1 bash <root>/results/water_sim/run_water_train.sh multi dino 2>&1 | tee -a <log>'
```

- `WATER_RAW` 아래에 `a075_train`, `a100_train`, `a150_train` (각 `episode_*.mp4` 와 `metadata.pt`) 이 있어야 한다.
- `<root>/data_ssd/water_sim_train/roots` 의 mp4 는 `WATER_RAW` 를 가리키는 link 다. 학습이 끝날 때까지 `WATER_RAW` 를 옮기지 않는다.
- `dec` 는 일곱 양의 `<amount>_dec` split 이 있어야 한다.
- 필요한 code 는 sand 학습과 같다 (`results/lc6_patch`, `results/lab/fixed_token`, `results/lehami_cloth`, `results/lehami_phyworld/lh_common.py`, `lehami`, `thread0-clothsize`, `runs/cloth_size/slim/cloth_sim_slim.pt`, `torch_home`).

## 시험

```
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
  envs/dino_wm/bin/python results/water_sim/tests/test_water_prep.py
```
