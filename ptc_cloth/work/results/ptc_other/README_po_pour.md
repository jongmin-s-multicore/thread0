# PT-C 를 다른 dataset 에: ACWM-Phys Pour Water 학습 (Coder 2, 2026-12-08)

설계 `results/lab/design/20261208_ptc_other_datasets/design.md` 의 16, 17절이다 (3, 6절과 12.2.3 도 따른다). RTX 3060 host 에서 Pour Water 의 token 을 다시 내고, PT-C (pour) seed 0 을 학습한다. 두 행 (PT-C, 기준 DINO-WM `train_pw_h1f5`) 의 평가는 `po_pour_eval.py` 에서 한다.

Push Sand 의 file (`po_sand*.py`, 통과) 과 LC6-patch 의 file (`results/lc6_patch`) 은 고치지 않는다. Push Sand 처럼, 학습 전에 data 가 정하는 입력만 바꿔 끼운다.

| file | 하는 일 |
|---|---|
| `po_pour.py` | 학습 목록, action file, token cache, V-token, V-list, action 짝 확인, V-recipe |
| `po_pour_train.py` | lc6p_train 에 Pour Water 의 입력을 끼우고 그대로 부름 |
| `po_pour_bench.py` | 학습하는 arm (PT-C) 의 bench |
| `run_po_pour.sh` | 학습 host 의 사슬 |
| `tests/test_po_pour.py` | 시험 |

## data 가 정하는 칸 (16.2, 17절. 기준 DINO-WM `train_pw_h1f5` 의 hydra.yaml 과 dataset code 에서 읽음)

| 칸 | 값 |
|---|---|
| loader | `datasets/acwm_pour_water_dset.py` (thread0-clothsize 의 file 이 hanbin5/water branch 의 blob a8506229 와 같다) |
| episode | ind_train 1,000 개에서 깨진 `episode_60`–`79` 를 뺀 980 개 (hydra.yaml 의 exclude). 모두 300 frame, action 300 개 |
| 학습 목록 | `split_traj_datasets(980 episode, 0.9, random_seed 42)` 의 882 episode (나머지 98 은 기준의 검증). `split.json` 에 번호와 이름 |
| action | metadata 의 action 의 차원 1, 3 (차원 0, 2 는 늘 0). raw frame 마다 2 차원이고, model step 마다 5 개를 이어 10 차원. action t 는 frame t 에서 t + 1 로 가는 것이라 action 299 는 쓰지 않는다 (h5 의 행 299 는 NaN) |
| action 정규화 | 기준과 같다: (a − mean) / (std + 1e-6). mean, std 는 980 episode 의 모든 action (torch, Bessel) |
| frameskip, clip | 5, 13 model frame (raw 61 frame) |
| clip 의 시작 | raw 0–239 의 모든 시작 (17절 Q1). episode 길이 300 과 clip 61 이 정하는 범위다. lc6p_train 의 `STARTS[13]` 을 240 으로 바꿔 끼운다 (`PO_POUR_STARTS`, 사슬의 기본 240). clip 은 882 × 240 = 211,680 개 |
| token | 기준의 dataset transform (default_transform 224: Resize 224, CenterCrop 224, Normalize 0.5) 뒤 lc6p_common.encode (기준 cfg 의 dinov2_vits14, Resize 196, float16). VWorldModel.encode_obs 와 같은 길 |
| 표준화 통계 | 학습 목록의 token 에서 lc6p_stats.py 로 (code 그대로) |

- 바뀌지 않는 칸은 Push Sand 와 같다: PT arm C, 61,170 step, batch 8, lr 5e-5, warmup 611 뒤 cosine, fp32, dropout 0, checkpoint 다섯, 자기 출력 7 step 의 loss. clip 은 `lh_common.split_clips(n, seed)` 로 90 / 10 을 학습과 검증에 나눈다.
- 입력을 끼우는 곳 (`po_pour_train.py`):
  - `LC6P_CACHE`, `LC6P_STATS`, `lc6p_common.TRAIN_H5 / TRAIN_JSON` 을 Pour Water 의 것으로 바꾼다.
  - `lc6p_models.ACT_IN` 30 → 10. parameter 가 cloth C 보다 200 개 적다.
  - `lc6p_train.action_table` → 기준의 정규화.
  - `lc6p_train.STARTS[13]` 5 → 240.
- `pour_inputs.json` 에 바꾼 입력과 sha256, starts 를 적는다. 이어 학습할 때 이 값이 다르면 멈춘다.

## 사슬 (`run_po_pour.sh 0`)

| 차례 | 하는 일 | 나오는 것 | 넘지 못하면 |
|---|---|---|---|
| 0 | code sha (lc6_patch stage0, stage1_v3; SHA256SUMS_po_pour), PO_IN 의 file 둘 | | `pour/STOP_code`, `STOP_inputs` |
| 1–4 | split, actions (CPU), cache (GPU), lc6p_stats (CPU) | STORE 의 split.json, pour_actions.h5, cache/, token_stats.npz | |
| 5 | V-token: 이 card 의 표본 64 frame 을 이 머신에서 낸 표본과 견줌 | `pour/vtoken.json` | `STOP_vtoken` |
| 6 | V-list, action 짝 | `pour/vlist.json`, `pour/pairing.json` | `STOP_vlist`, `STOP_pairing` |
| 7 | bench (PT-C, batch 8, clip 13, 500 step) | `pour/bench_c.json` | `STOP_bench` |
| 8 | seed 마다 PT-C 학습. config.json 이 생기면 곧 V-recipe | `PO_TRAIN_RUNS/PTC_pour_s<S>`, `pour/vrecipe_s<S>.json` | 학습을 멈추고 `STOP_vrecipe_s<S>` |

- 끝 표시는 `pour/POUR_TRAIN_DONE` 이다. 출력이 있는 차례는 건너뛴다. 멈춘 학습은 last.pt 에서 잇는다.
- cache 는 약 40 GB 다. 50 episode 마다 `cache/index.partial.json` 에 끝낸 episode 를 적는다. 사슬을 다시 시작하면 `--resume_cache` 로 남은 episode 만 낸다.
- loss 가 유한하지 않으면 Push Sand 와 같은 규칙이다 (한 번 다시, 두 번째면 학습 발산, `pour/run_status_s<S>.json`).

## 확인의 규칙

- **V-token** (6절, 12.2.3, 17절): ind_test 와 ood_test 의 episode 0–7, frame 0, 100, 200, 295 (model step 0, 20, 40, 59: 붓기 전, 붓는 중, 부은 뒤) 의 64 frame. frame 마다 ‖host − 기준‖ / ‖기준‖ (float32), 가장 큰 값이 1e-2 이하.
  - 10월의 Pour Water token 저장본이 없다. 그래서 기준 표본은 이 머신에서 같은 명령 (`po_pour.py vtoken-pick`) 으로 낸다 (17절에서 받음).
- **V-list**: cache 와 action file 의 episode 가 기준의 학습 split 과 이름, 차례까지 같다. 반복이 없고, 검증 episode 와 뺀 episode (60–79) 가 없다.
- **action 짝**: Push Sand 와 같다. (a) cache 의 action 을 되돌린 값이 h5 의 raw 행과 차원마다 1e-4 × std 안. (b) episode 마다 한 frame 밀린 행이 적어도 한 차원에서 100 배 이상 다름. 밀림이 보이지 않는 episode 는 차원마다 `episodes_without_shift_by_dim` 에 적는다.
- **V-recipe** (6절): 새 run 의 config 가 cloth mid4 C seed 0 의 config 와 data 칸과 그 기록 (seed, started_utc, device, host, clips, train_clips, val_clips, action_pairing, parameters, shared_tensors_sha256, action, stats_sha256, cache_index_sha256) 과 starts 만 다르다. starts 는 pour_inputs.json 의 값과 같을 때만 허용한다. 더해 parameter 가 C 보다 정확히 200 적고, code sha 가 같고, pour_inputs.json 이 act_in 10 과 config 의 cache, 통계 sha 를 적었다.

## 실행 (학습 host, Hardware)

먼저 할 것:
- ACWM-Phys pour_water (ind_train, ind_test, ood_test, 860 MB) 를 host 에 둔다. 경로는 `PO_POUR_DATA` 로 준다 (hydra.yaml 의 경로는 이 머신의 것).
- 기준 run 의 `hydra.yaml` 을 `PO_POUR_BASE` 에 둔다 (평가에는 `checkpoints/model_latest.pth` 도).
- PO_IN (기본 `PO_RUNS/pour/in`) 에 이 머신에서 옮긴 file 둘을 둔다:
  - `pour_vtoken_ref.npz` (+ .json): 이 머신에서 `python results/ptc_other/po_pour.py vtoken-pick --out pour_vtoken_ref.npz --device <cpu 또는 cuda>`.
  - `m4_PTC_s0_config.json`: 이 머신의 `train_runs/cloth_mid4/PTC_s0/config.json`.
- disk: STORE 에 약 45 GB.

```bash
tmux new -d -s po-pour 'PO_ROOT=<root> PO_POUR_STORE=<store> PO_POUR_DATA=<pour_water> PO_POUR_BASE=<train_pw_h1f5> PO_RUNS=<runs> PO_TRAIN_RUNS=<train_runs> \
  PO_PY=<root>/envs/dino_wm/bin/python FT_REPO_CLOTH=<root>/thread0-clothsize LP_ROOT=<root> TORCH_HOME=<torch_home> \
  CUDA_VISIBLE_DEVICES=0 bash <root>/results/ptc_other/run_po_pour.sh 0 2>&1 | tee -a <log>'
```

## 값 전에 알릴 것

- action 차원과 정규화, 학습 split, clip 의 시작: 위 표.
- token 의 sha: `cache/index.json` 과 run 의 `pour_inputs.json` 에 남는다.
- bench: `pour/bench_c.json`.

## 시험 (`tests/test_po_pour.py`, CPU)

이 머신의 pour_water data, 기준의 hydra.yaml 과 checkpoint, cloth mid4 C seed 0 config 를 쓴다. 출력은 임시 store 에 쓴다. 값은 찍지 않는다.

- split 이 따로 낸 randperm(980, 42) 와 같고 (882 / 98), 뺀 episode 가 없다. action mean, std 가 metadata.pt 에서 따로 낸 값과 같다.
- action file 의 행 0–298 이 raw action (차원 1, 3) 이고 행 299 가 NaN 이다.
- cache 의 token 이 기준 model 의 encode_obs (plan.load_model) 로 낸 token 과 bit 같다 (CPU). train_actions 가 정규화한 action 이다. 멈춘 cache 는 `--resume_cache` 없이는 멈추고, 있으면 남은 episode 만 내어 같은 token 이 된다.
- lc6p_stats, V-list (검증 episode 를 넣으면 실패), 짝 (한 행 밀면 실패).
- vtoken-pick 의 64 행이 정한 frame 이고 cache 의 길로 낸 token 과 같다. 같은 표본은 통과, 2 % 잡음과 다른 frame 차례는 실패.
- starts 가 없거나 241 이면 멈춘다. 2 step 학습: clip 이 2 × 240, parameter 가 C − 200, action embedding 의 weight 가 (10, 10, 1), 기준의 정규화. 다른 starts 로 이으면 멈춘다. V-recipe 가 진짜 C config 와 시험 인자 (batch, steps, ckpt_steps) 만 다르다. 만든 config 에서 parameter − 190, batch 4, pour_inputs.json 과 다른 starts 는 실패한다. bench 가 PT-C 다.
- 사슬 (가짜 python 이 po_pour_train, po_pour_bench 를 대신함): 끝까지 돌고 starts 기본값이 240. 입력이 없으면 멈춘다. V-token 실패와 bench 실패면 학습하지 않는다. V-recipe 실패면 학습을 멈추고, 다시 시작해도 학습하지 않는다.

```bash
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -p MemoryMax=8G python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python \
  results/ptc_other/tests/test_po_pour.py
```
