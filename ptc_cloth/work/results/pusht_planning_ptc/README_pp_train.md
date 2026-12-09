# PushT planning: D-eq 와 PT-C 의 학습 (Coder, 2026-12-06)

설계는 `results/lab/design/20261206_pusht_planning_ptc/design.md` 의 Part A 다 (1–12절, 15, 16절, sha256 `ac49e2be`). 13절 (Part B) 은 14절에서 닫혀서 code 를 쓰지 않았다. 이 file 은 값이 나오기 전에 썼다. 평가 (새 MPC-CEM loop, V-pub), report, 영상은 다음 판에 쓴다.

통과한 file 과 thread0-pusht-lh 의 DINO-WM code (`models/vit.py`, `models/proprio.py`, `datasets/pusht_dset.py`, `plan.py`) 는 고치지 않고 불러 쓴다. LC6-patch 의 file 도 고치지 않는다 (PT-C 의 loss 는 `results/lehami_phyworld/lh_common.py` 의 `lehami_loss` 를 그대로 부른다).

## file

| file | 하는 일 |
|---|---|
| `pp_common.py` | 경로, data (궤적, cache), 목록 (궤적, clip, window), 공개 checkpoint 의 고정한 proprio encoder |
| `pp_models.py` | PT-C (PushT 의 크기), D-eq 의 predictor 와 action encoder, D-eq 의 loss |
| `pp_stats.py` | PT-C 의 표준화 통계 |
| `pp_train.py` | 두 행의 학습과 bench |
| `pp_check_train.py` | V-cache, V-deq-loss (설계 8절) |
| `run_pp_train.sh` | Hardware 가 실행하는 차례 |
| `tests/test_pp_train.py` | 시험 |

경로는 환경 변수로 바꿀 수 있다 (`PP_CACHE`, `PP_STATS`, `PP_TRAIN`, `PP_RUNS`, `PP_DATA`, `PP_PUB`, `PP_REPO`).
- token cache 의 기본값은 SSD 복사본 `data_ssd/pusht_noise_dinofeat.ssd_copy` 다 (Lab, 원본과 sha 같음). `data_ssd/pusht_noise_dinofeat` link 는 HDD 를 가리켜서 쓰지 않는다.

## data (설계 15.1, 15.2)

- token cache 는 궤적마다 raw 0, 5, 10, … frame 이다. `thread0-hwm/hwm/precompute_features.py` 가 공개 checkpoint 의 encoder 로 냈다.
  - 길: mp4 frame → dataset 의 default_transform(224) → `encoder_transform` (Resize 224) → DINOv2 vits14 x_norm_patchtokens → float16.
- proprio 와 action 은 cache 에 없다. PushT dataset 의 정규화한 값을 같은 raw frame 에서 읽는다.
  - action: rel_actions ÷ 100 을 ACTION_MEAN, STD 로 z-score 한다.
  - proprio: agent 의 x, y, vx, vy 를 PROPRIO_MEAN, STD 로 z-score 한다.
- model step 하나의 action 은 raw r … r + 4 의 다섯을 이은 10 차원이다.
- 쓰는 궤적: raw 61 장 이상인 학습 궤적 18,382 개 (18,685 개 가운데 303 개를 뺀다).

| 행 | 한 덩이 | 시작 | 개수 |
|---|---|---|---|
| PT-C | clip 13 장 (raw s, s+5, …, s+60) | 5 의 배수, s + 60 ≤ 길이 − 1 | 250,480 |
| D-eq | window 4 장 (raw s … s+15) 과 그 action 20 개 | 5 의 배수, s + 20 ≤ 길이 (공개 TrajSlicerDataset 의 끝) | 시험이 센다 |

- PT-C 의 action 은 step 0–11 에 있고 step 12 는 NaN (0 으로 바꿈) 이다. lehami_loss 는 step 3–9 의 action 만 쓴다 (lc6p_train 과 같다).
- 학습에는 목록의 모든 clip 과 window 를 쓴다. batch 는 `lh_common.StepBatchSampler(목록, batch, seed)` 가 고른다 (epoch 마다 순열, 꽉 찬 batch 만).
- validation 은 기록만 한다: val 궤적 21 개 (valid cache) 의 같은 꼴의 clip 과 window 다.
- LC6-patch 와 다른 곳: cloth 의 PT-C 는 clip 의 10 % 를 validation 으로 떼어 냈다. 여기서는 두 행이 같은 궤적의 data 를 모두 보도록 학습 data 를 떼지 않는다.

## 두 행 (설계 3, 4, 15)

| | PT-C | D-eq |
|---|---|---|
| model | q_i = [표준화한 token (384), 표준화한 proprio embedding (10)] (394), p_i (anchor 넷의 causal SG). free 꼴: Linear(394 × 2 + 10 → 404), ViT core (폭 404, depth 6, head 16, dim_head 64, mlp 2048, dropout 0, 한 frame 의 mask), Linear(404 → 788) | 공개 predictor: ViT (폭 404, history 3, block-causal mask, depth 6, head 16, mlp 2048, dropout 0.1, emb_dropout 0, pool mean) |
| action embedding | Conv1d (10 → 10) (15.4 c) | Conv1d (10 → 10), 학습 |
| proprio embedding | 공개 checkpoint 의 proprio encoder (고정) | 같다 (고정) |
| loss | `lh_common.lehami_loss` 그대로 (anchor frame 0–3, 자기 출력 7 step, p 의 참조 p_interp_series, SIGReg 무게 0) | VWorldModel.forward 의 z_loss (frame 0–2 로 1–3 을 예측, visual 과 proprio 채널의 MSE) |
| optimizer | AdamW lr 5e-5, wd 1e-3, warm-up 611 step 뒤 cosine, clip 1.0 | AdamW (predictor) lr 5e-4 와 AdamW (action encoder) lr 5e-4, wd 0.01 (기본값), schedule 과 clip 없음 |
| step, batch | 61,170 step, clip 8 개 | 49,701 step, window 32 개 |
| 본 frame | 6,361,680 | 6,361,728 |
| weight | 53,014, 55,053, 57,092, 59,131, 61,170 step | 마지막 step |
| 정밀도, seed | fp32, compile 없음, seed 0 | fp32, seed 0 (dropout 의 RNG 도 seed 0) |

- PT-C 의 꼴은 `results/lc6_patch/lc6p_models.py` 의 FreePredictor 와 같고 크기만 다르다. 만드는 차례도 같다: `torch.manual_seed(seed)` 뒤에 action embedding, core, 입력과 출력 Linear 순서다.
- core 의 attention mask: `models/vit.py` 는 mask 를 만들 때 'cuda' 에 둔다. 같은 값을 module 과 함께 옮겨지는 buffer 로 바꿔 둔다 (lc6p_models.make_core 의 법). D-eq 는 3 frame 의 block-causal mask 다.
- PT-C 의 표준화 (`pp_stats.py`, 15.4 d): 쓰는 18,382 궤적의 cache frame 모두에서 낸다.
  - token 은 차원마다 (384) 의 평균과 표준편차다 (float64 합, population std).
  - proprio embedding 은 10 차원의 같은 값이다.
  - planning 에서 PT-C 의 예측을 되돌릴 때 visual 은 token 을, proprio 는 196 token 의 평균을 쓴다 (15.4 a, `pp_train.Std.back`).
- D-eq 의 loss 는 `pp_models.deq_loss` 다. VWorldModel.encode (concat_dim 1) 와 forward 의 z_loss 를 cache 의 token 에 그대로 옮겼다.

## 검사 (`pp_check_train.py`, 설계 8절)

| 검사 | 하는 일 | 통과 |
|---|---|---|
| V-cache | frame 64 장을 고른다 (쓰는 학습 궤적 32, val 궤적 32, `default_rng(0)`). dataset 의 frame 과 transform, 공개 model 의 `encode_obs` 로 다시 내서 cache 와 견준다 | frame 마다 ‖새 값 − cache‖ ÷ ‖cache‖ 가 1e-2 이하 |
| V-deq-loss | 학습 window 8 개에서 `deq_loss` (cache token) 와 VWorldModel.forward 의 z_loss (같은 frame 의 image, 같은 weight, 공개 DINOv2, decoder 없음) 를 견준다. 둘 다 eval mode 다 | 상대 차 1e-3 이하. seed 1 의 D-eq 가 다른 loss 를 내는지도 본다 |

2026-12-06 에 CPU 에서 두 검사 모두 통과했다.

## 실행 (`run_pp_train.sh`)

```bash
tmux new -d -s pp-train 'CUDA_VISIBLE_DEVICES=1 bash $DINO_WORK/results/pusht_planning_ptc/run_pp_train.sh 2>&1 | tee -a $DINO_WORK/runs/pusht_planning_ptc/train.log'
```

1. code 의 sha256 (`SHA256SUMS_pp_train`) 을 확인한다.
2. 통계를 낸다 (CPU).
3. V-cache 와 V-deq-loss 를 본다. 하나라도 넘지 못하면 멈춘다.
4. 두 행을 bench 한다 (500 step, AGENTS.md 3.4 의 세 속도, peak memory): `runs/pusht_planning_ptc/stage0/bench_{deq,ptc}.json`.
5. D-eq 를 학습한다 (`train_runs/pusht_planning_ptc/DEQ_s0`). 유한하지 않은 loss 가 나오면 멈춘다.
6. PT-C 를 학습한다 (`train_runs/pusht_planning_ptc/PTC_s0`).
   - D-eq 와 다른 card 종류면 시작하지 않는다 (설계 7절: 두 행은 같은 card 에서 학습한다).
   - 유한하지 않은 loss 가 나오면 folder 를 `PTC_s0_try1` 로 옮기고 한 번 더 학습한다.
   - 두 번째도 그러면 `runs/pusht_planning_ptc/stage1/status.json` 에 `{"diverged": ["PTC_s0"]}` 를 쓴다 (학습 발산, 설계 4절).

- card 의 규칙 (설계 7절): 두 행은 한 card 에서 차례로 학습한다. GPU 1 한 장에서 D-eq 다음에 PT-C 를 학습하면 이 규칙을 지킨다. 한 칸의 두 행은 같은 card 에서 평가해야 하고, 그 규칙은 평가 script 가 지킨다.
- 끝난 단계는 건너뛴다. 멈춘 학습은 `last.pt` (5,000 step 마다) 에서 이어 간다. 이어 간 결과는 끊지 않은 학습과 bit 같다 (시험 6, CPU).
- 끝나면 `runs/pusht_planning_ptc/stage1/STAGE1_DONE` 를 쓴다. 그 밖의 표시는 `TRAIN_DONE_DEQ`, `TRAIN_DONE_PTC`, `PTC_DIVERGED`, `STAGE1_FAILED` 다.
- TMPDIR 은 짧게 둔다 (설정하지 않으면 /tmp). DataLoader worker 가 batch 를 넘길 때 TMPDIR 에 AF_UNIX socket 을 만들고, 경로가 길면 worker 안에서 실패해 학습이 멈춘다 (cloth mid4 의 시험에서 본 일). 시험은 worker 0 으로 돈다.
- `DINO_WM_SDPA` 는 끈다. 학습 mode 의 attention 은 어느 쪽이든 vit.py 의 기본 길이다.

## 시험

```bash
cd $DINO_WORK && source thread0-pusht-lh/repro/env.sh && CUDA_VISIBLE_DEVICES= python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python -I results/pusht_planning_ptc/tests/test_pp_train.py
```

| 시험 | 보는 것 |
|---|---|
| 1 | 실제 길이에서 목록: 궤적 18,382, clip 250,480, window, 시작과 끝 |
| 2 | Items: token 이 cache 의 줄, proprio 와 action 이 dataset 의 값, NaN 은 PT-C 의 step 12 에만 |
| 3 | 궤적 30 개의 `pp_stats` 가 numpy 로 바로 낸 값과 같음, 덮어쓰기 거절 |
| 4 | PT-C 의 꼴과 seed, Std 의 되돌림, D-eq 의 mask 가 vit.py 의 3 frame mask 와 같음, deq_loss 가 VWorldModel 의 z_loss 와 같음 (token 을 그대로 내는 가짜 encoder) |
| 5 | CPU 에서 V-cache 와 V-deq-loss 통과 |
| 6 | 두 행의 학습 (CPU, worker 0): 4 step 을 바로 간 것, 저장하며 간 것, 2 step 에서 이어 간 것의 weight 가 bit 같음. config, 덮어쓰기 거절, 유한하지 않은 loss 의 exit 2 |
| 7 | `run_pp_train.sh` 의 `bash -n`, 단계, sums |

시험은 model 의 결과 값을 읽거나 내지 않는다.

Sums: `SHA256SUMS_pp_train`.
