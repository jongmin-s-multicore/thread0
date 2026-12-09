# PT-C 를 다른 dataset 에: ACWM-Phys Push Sand (Coder, 2026-12-08)

설계 `results/lab/design/20261208_ptc_other_datasets/design.md` 의 2, 3, 5, 6절과 12.2.3 이다. host1 의 RTX 3060 에서 Push Sand 의 token 을 다시 내고, PT-C (sand) seed 0 을 학습한다. 두 행 (PT-C, 기준 DINO-WM) 의 평가는 다음 file 에서 한다.

LC6-patch 의 통과 file (`results/lc6_patch`) 은 고치지 않는다. cloth mid4 의 `m4_train.py` 처럼, 학습 전에 data 가 정하는 입력만 바꿔 끼운다.

| file | 하는 일 |
|---|---|
| `po_sand.py` | 학습 목록, action file, token cache, V-token, V-list, action 짝 확인, V-recipe |
| `po_sand_train.py` | lc6p_train 에 Push Sand 의 입력을 끼우고 그대로 부름 |
| `run_po_sand.sh` | host1 의 사슬 |
| `tests/test_po_sand.py` | 시험 |

## data 가 정하는 칸 (3절, 기준 DINO-WM `train_sand_h1f5` 의 hydra.yaml 과 dataset code 에서 읽음)

| 칸 | 값 |
|---|---|
| episode | ind_train 1,784 개, 모두 64 frame, action 63 개 |
| 학습 목록 | `split_traj_datasets(ind_train, 0.9, random_seed 42)` 의 1,605 episode (나머지 179 는 기준의 검증). `split.json` 에 번호와 이름 |
| action | `pose_next`: action t = frame t + 1 의 pusher 자세의 (x, z, cos yaw, sin yaw). raw frame 마다 4 차원, model step 마다 5 개를 이어 20 차원 |
| action 정규화 | 기준과 같다: (a − mean) / (std + 1e-6). mean, std 는 ind_train 1,784 episode 의 모든 action (torch, Bessel) |
| frameskip, clip | 5, 13 model frame (raw 61 frame). 시작은 raw 0–3 (lc6p_train 의 규칙 s + 60 < 64 가 시작 4 를 뺀다). episode 마다 clip 4 개, 모두 6,420 개 |
| token | 기준의 dataset transform (Resize (224, 224), Normalize 0.5) 뒤 lc6p_common.encode (기준 cfg 의 dinov2_vits14, Resize 196, float16). VWorldModel.encode_obs 와 같은 길 |
| 표준화 통계 | 학습 목록의 token 에서 lc6p_stats.py 로 (코드 그대로) |

- 바뀌지 않는 칸은 cloth mid4 C 와 같다: PT arm C, 61,170 step, batch 8, lr 5e-5, warmup 611 뒤 cosine, fp32, dropout 0, checkpoint 다섯, 자기 출력 7 step 의 loss.
- 학습 목록 안의 clip 은 cloth mid4 C 처럼 (설계 13절: 바꾸지 않음) `lh_common.split_clips(n, seed)` 로 90 / 10 을 학습과 검증에 나눈다. 그래서 학습에 쓰는 clip 은 6,420 개의 90 % (5,778 개) 다. 기준의 검증 episode 는 cache 에 없다.
- 입력을 끼우는 곳 (`po_sand_train.py`):
  - `LC6P_CACHE`, `LC6P_STATS`, `lc6p_common.TRAIN_H5 / TRAIN_JSON` 을 Push Sand 의 것으로 바꾼다.
  - `lc6p_models.ACT_IN` 30 → 20: action embedding (DINO-WM 의 ProprioceptiveEmbedding, Conv1d) 의 입력 폭이 model step 의 action 폭이라서다. parameter 가 cloth C 보다 100 개 적다 (20,080,868).
  - `lc6p_train.action_table` → 기준의 정규화. lc6p_train 의 것은 1e-6 없이 학습 목록의 h5 행만으로 z-score 한다.

## 사슬 (`run_po_sand.sh 0`)

| 차례 | 하는 일 | 나오는 것 | 넘지 못하면 |
|---|---|---|---|
| 0 | code sha (lc6_patch stage0, stage1_v3; SHA256SUMS_po_sand), PO_IN 의 file 둘 | | `sand/STOP_code`, `STOP_inputs` |
| 1–4 | split, actions (CPU), cache (GPU), lc6p_stats (CPU) | STORE 의 split.json, sand_actions.h5, cache/, token_stats.npz | |
| 5 | V-token: 이 card 의 표본 64 frame 을 이 머신의 10월 token 과 견줌 | `sand/vtoken.json` | `STOP_vtoken` |
| 6 | V-list, action 짝 | `sand/vlist.json`, `sand/pairing.json` | `STOP_vlist`, `STOP_pairing` |
| 7 | bench (PT-A, batch 8, clip 13, 500 step) | `sand/bench.json` | 규칙 없음 (Hardware 가 봄) |
| 8 | seed 마다 PT-C 학습. config.json 이 생기면 곧 V-recipe | `PO_TRAIN_RUNS/PTC_sand_s<S>`, `sand/vrecipe_s<S>.json` | 학습을 멈추고 `STOP_vrecipe_s<S>` |

- 끝 표시는 `sand/SAND_TRAIN_DONE` 이다. 출력이 있는 차례는 건너뛴다. 멈춘 학습은 last.pt 에서 잇는다.
- loss 가 유한하지 않으면 PW 쪽과 같은 규칙이다 (한 번 다시, 두 번째면 학습 발산, `sand/run_status_s<S>.json`).

## 확인의 규칙

- **V-token** (6절, 12.2.3): ind_test 와 ood_test 의 episode 0–7, frame 0, 20, 40, 60 의 64 frame. frame 마다 ‖host − 기준‖ / ‖기준‖ (float32), 가장 큰 값이 1e-2 이하.
  - 기준 표본은 이 머신에서 `po_sand.py vtoken-ref` 로 `acwm_ood_tokens/sand_tokens_real.npy` 에서 뽑는다. 64 frame 모두 그 file 에 있다.
  - 그 file 의 행은 ind_test 0–99, ood_test 0–99 의 차례다. step 은 frame / 5 다. `sand_real.npz` 의 (ep − 150, step) 과 520 칸을 견주어 차례를 확인했다.
- **V-list**: cache 와 action file 의 episode 가 기준의 학습 split 과 이름, 차례까지 같다. 반복이 없고, 검증 episode 가 없다.
- **action 짝**:
  - (a) cache 의 action 을 되돌린 값이 h5 의 raw 행과 차원마다 1e-4 × std 안이다.
  - (b) episode 마다 한 frame 밀린 행이 적어도 한 차원에서 100 배 이상 다르다.
  - lc6p_train 의 자체 확인은 (b) 를 모든 차원에 묻는다. pusher 가 거의 돌지 않는 episode 가 몇 있어 (ind_train 1,784 가운데 둘), cos yaw 열에서는 밀림이 보이지 않을 수 있다. 그때 config.json 의 `action_pairing.passed` 가 false 로 적힐 수 있는데, 이 까닭뿐이다. 사슬이 요구하는 것은 이 확인 (`pairing.json`) 이다. 밀림이 보이지 않는 episode 의 이름과 ind_train 번호를 차원마다 `episodes_without_shift_by_dim` 에 적는다 (설계 13절).
- **V-recipe** (6절): 새 run 의 config 가 cloth mid4 C seed 0 의 config 와 data 칸과 그 기록 (seed, started_utc, device, host, clips, train_clips, val_clips, action_pairing, parameters, shared_tensors_sha256, action, stats_sha256, cache_index_sha256) 만 다르다. 더해 parameter 가 C 보다 정확히 100 적고, code sha 가 같고, sand_inputs.json 이 act_in 20 과 config 의 cache, 통계 sha 를 적었다.

## 실행 (host1, Hardware)

먼저 할 것:
- ACWM-Phys push_sand (ind_train, ind_test, ood_test) 를 host 에 둔다 (설계 5절: 저자의 HF 에서 받음).
- 기준 run 의 `hydra.yaml` 을 `PO_SAND_BASE` (기본 `<root>/train_runs/outputs/train_sand_h1f5`) 에 둔다. data 경로는 `PO_SAND_DATA` 로 준다 (hydra.yaml 의 경로는 이 머신의 것).
- PO_IN (기본 `PO_RUNS/sand/in`) 에 이 머신에서 옮긴 file 둘을 둔다:
  - `sand_vtoken_ref.npz` (+ .json): 이 머신에서 `python results/ptc_other/po_sand.py vtoken-ref --out sand_vtoken_ref.npz`.
  - `m4_PTC_s0_config.json`: 이 머신의 `train_runs/cloth_mid4/PTC_s0/config.json`.
- disk: STORE 에 약 16 GB (token 1,605 × 64 frame).

```bash
tmux new -d -s po-sand 'PO_ROOT=<root> PO_SAND_STORE=<store> PO_SAND_DATA=<push_sand> PO_RUNS=<runs> PO_TRAIN_RUNS=<train_runs> \
  PO_PY=<root>/envs/dino_wm/bin/python FT_REPO_CLOTH=<root>/thread0-clothsize LP_ROOT=<root> TORCH_HOME=<torch_home> \
  CUDA_VISIBLE_DEVICES=0 bash <root>/results/ptc_other/run_po_sand.sh 0 2>&1 | tee -a <log>'
```

## 값 전에 알릴 것 (11절)

- action 차원과 정규화, 학습 split: 위 표. clip 단위의 90 / 10 나눔은 cloth mid4 C 와 같게 두었다 (Designer 에게 따로 물음).
- token 의 sha: `cache/index.json` 과 run 의 `sand_inputs.json` 에 남는다.
- bench: `sand/bench.json`.

## 시험 (`tests/test_po_sand.py`, CPU)

이 머신의 push_sand data, 기준의 hydra.yaml 과 checkpoint, 10월 token file, cloth mid4 C seed 0 config 를 쓴다. 출력은 임시 store 에 쓴다.

- split 이 따로 낸 randperm(1784, 42) 와 같고, action mean, std 가 따로 낸 값과 같다.
- action file 의 행이 raw pose_next action 이고 끝 행이 NaN 이다.
- cache 의 token 이 기준 model 의 encode_obs (plan.load_model, 10월 token 의 길) 로 낸 token 과 bit 같다 (CPU). train_actions 가 정규화한 action 이다.
- lc6p_stats, V-list (검증 episode 를 넣으면 실패), 짝 (한 행 밀면 실패).
- vtoken-ref 의 행이 10월 file 의 행과 같다. 같은 표본은 통과, 2 % 잡음은 실패.
- 2 step 학습: parameter 가 C − 100, action embedding 의 weight 가 (10, 20, 1), 기준의 정규화, V-recipe 가 진짜 C config 와 시험 인자 (batch, steps, ckpt_steps) 만 다름.
- 사슬 (가짜 python 은 po_sand_train 만 대신): 끝까지 돎, 입력이 없으면 멈춤, V-token 실패면 학습하지 않음, V-recipe 실패면 학습을 멈추고 다시 시작해도 학습하지 않음.

```bash
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -p MemoryMax=8G python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python \
  results/ptc_other/tests/test_po_sand.py
```
