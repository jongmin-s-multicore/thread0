# cloth mid4 PT-C: 학습의 입력과 학습 (Coder, 2026-12-06)

설계는 `results/lab/design/20261206_cloth_mid4_ptc/design.md` 의 4, 7, 11, 14절이다 (sha256 `e28e65c2`). 이 file 은 값이 나오기 전에 썼다. 평가, DINO-WM mid4 의 재평가, report, 영상은 다음 판 (`README_m4_stage2.md`) 에 쓴다.

통과한 LC6-patch 의 code (`lc6p_train.py`, `lc6p_stats.py`, `lc6p_common.py`) 는 고치지 않는다. 학습 목록이 들어 있는 입력 셋만 mid4 의 것으로 바꿔 부른다.

| LC6-patch 가 읽는 것 | 아홉 크기 | mid4 |
|---|---|---|
| token cache (`LC6P_CACHE`) | `data_ssd/lc6_patch/cache` | `data_ssd/cloth_mid4/cache` (`m4_prep.py cache`) |
| token 통계 (`LC6P_STATS`) | `data_ssd/lc6_patch/token_stats.npz` | `data_ssd/cloth_mid4/token_stats.npz` (`lc6p_stats.py stats`, 고치지 않음) |
| raw action file (`lc6p_common.TRAIN_H5`, `TRAIN_JSON`) | `data_ssd/lehami_cloth/all9_train.h5/.json` | `data_ssd/cloth_mid4/mid4_actions.h5/.json` (`m4_prep.py actions`) |

## file

| file | 하는 일 |
|---|---|
| `m4_prep.py` | `actions`, `cache`, `vcache` |
| `m4_train.py` | 위 셋을 바꾼 뒤 `lc6p_train.py` 의 `train`, `bench` 를 그대로 부른다 |
| `run_m4_stage1.sh` | Hardware 가 실행하는 차례 (아래) |
| `tests/test_m4_stage1.py` | 시험 |

## 학습 목록 (V-list)

- 출처는 DINO-WM mid4 seed 0, 3 이 쓴 `runs/lab/cloth_mid4_seeds03/train/out/train_cloth_sim_h1f5_mid4_split.json` 이다. seed 1, 2 의 사본 (`runs/lab/cloth_multisize/train/mid4_s12/out/`) 과 byte 까지 같은지 본다.
- 차례: base_train (none 이라 ind_train 은 0 개) 다음에 extra_split 의 차례 (a060, a080, a125, a160) 로 splits.<크기>_train.train 이다.
- 확인하는 것:
  - 크기마다 950 개, 모두 3,800 개다.
  - 겹치는 episode 가 없다.
  - episode 번호를 40 으로 나눈 나머지가 0–18 이다.
  - 개수가 summary.per_split 과 같다.
- cache 의 index.json, action file 의 json, 학습 folder 의 `mid4_inputs.json` 에 이 기록이 들어간다.

## raw action file (`m4_prep.py actions`)

- `results/lehami_cloth/lc_convert.py` 의 꼴에서 pixel 을 뺐다.
- `action` (N, 6) float32: 줄 t 는 frame t 와 frame t → t + 1 의 action 이다. metadata 의 raw action 가운데 0, 1, 2, 4, 5, 6 차원이고, episode 의 마지막 줄 (frame 64) 은 NaN 이다. `ep_idx`, `step_idx`, `ep_len`, `ep_offset` 도 같은 꼴이다.
- `lc6p_train.action_table` 이 이 file 의 NaN 이 아닌 줄로 z-score 를 낸다. 그래서 action 의 통계도 mid4 목록의 것이 된다.

## token cache (`m4_prep.py cache`)

- `results/lab/fixed_token/train_cloth.py` 의 `cmd_cache` 와 같은 꼴이다 (LC6-patch 의 cache): train_tokens.npy (frame, 196, 384) float16, train_actions.npy, index.json, CACHE_DONE.
- 같은 길로 낸다: slim 의 cfg, dataset transform, Resize 196, dinov2_vits14, `.half()`, 256 장씩 (`lc6p_common.encode`). action 의 통계는 ind_train 의 것이다 (slim 과 같은지 확인한다).
- LC6-patch cache 에 있는 episode (split 과 이름이 같은 것) 는 다시 내지 않고 옮긴다 (설계 4절). mid4 의 3,800 개 가운데 800 개가 옮겨지고 3,000 개를 새로 낸다. 옮긴 episode 의 action 은 앞 cache 의 것과 bit 같아야 한다.
- episode 마다 index 에 `source` 를 적는다 (`lc6_patch_cache` 나 `encoded`).
- valid set 은 만들지 않는다. `lc6p_train.py` 는 train set 만 읽고, validation 은 학습 clip 을 `split_clips` 로 나눠 쓴다.
- 새로 낼 episode 의 frame 은 DataLoader worker (spawn) 가 읽는다. worker 는 (split, 이름) 만 받고 dataset 을 스스로 만든다 (`LazyFrames`). batch 하나가 15 분을 넘으면 멈춘다.
- TMPDIR 은 짧게 둔다 (설정하지 않으면 /tmp). torch 는 process 사이에 tensor 를 넘길 때 TMPDIR 에 AF_UNIX socket 을 만든다. 시험의 긴 TMPDIR 에서는 worker 안에서 "AF_UNIX path too long" 이 나고 main process 가 끝없이 기다렸다. 시험은 cache 단계에만 짧은 TMPDIR 를 준다.
- card: 앞 cache 는 RTX 3090 Ti 에서 냈다. 한 cache 안의 token 이 한 card 종류에서 나오도록 새 episode 도 RTX 3090 Ti (GPU 0) 에서 낸다. script 는 다른 card 에서 멈춘다. 시험에서 CPU 로 다시 낸 token 은 GPU 의 token 과 cell 의 약 절반이 달랐다 (가장 큰 차 0.17).

## V-cache (`m4_prep.py vcache`, 설계 7절)

- 크기마다 새로 낸 episode 의 첫째와 가운데, 옮긴 episode 의 첫째를 고른다. raw frame 65 장을 평가의 길 (`lc6p_common.encode`) 로 다시 내서 cache 와 견준다. 다른 cell 의 수와 가장 큰 차를 적는다.
- 옮긴 800 episode 는 모두 앞 cache 의 줄과 견준다.
- script 는 둘 다 bit 같을 때만 다음으로 간다.

## 학습 (`m4_train.py`)

- `lc6p_train.py` 의 recipe 그대로다: PT arm C, clip 13 (시작 raw 0–4), 61,170 step, batch 8, AdamW lr 5e-5 wd 1e-3, warm-up 1 % 뒤 cosine, clip 1.0, fp32. weight 는 53,014, 55,053, 57,092, 59,131, 61,170 step 에 저장한다.
- `--out` 이 꼭 있어야 한다. 없으면 lc6p_train 의 기본값이 아홉 크기 run 의 folder 다.
- 학습 전에 `<out>/mid4_inputs.json` 에 바꾼 입력의 경로와 sha256, 이 file 의 sha256 을 적는다. 나머지 기록은 lc6p_train 의 `config.json` 에 있다 (action 짝 확인, 통계와 cache index 의 sha256).

## 실행 (`run_m4_stage1.sh`)

```bash
tmux new -d -s m4-stage1 'CUDA_VISIBLE_DEVICES=0 bash $DINO_WORK/results/cloth_mid4/run_m4_stage1.sh 2>&1 | tee -a $DINO_WORK/runs/cloth_mid4/stage1/stage1.log'
```

1. code 의 sha256 (`SHA256SUMS_m4_stage1`, LC6-patch 의 `SHA256SUMS_stage0`, `SHA256SUMS_stage1`) 을 확인한다.
2. actions (CPU) 를 만든다. V-list 를 넘어야 한다.
3. cache 를 만든다 (RTX 3090 Ti). V-list 를 넘어야 한다.
4. 통계를 낸다 (CPU).
5. V-cache 를 본다 (RTX 3090 Ti). bit 같지 않으면 멈춘다.
6. bench 500 step (AGENTS.md 3.4 의 세 속도와 peak memory) 을 `runs/cloth_mid4/stage1/bench.json` 에 쓴다.
7. PT-C seed 0 을 학습한다 (`train_runs/cloth_mid4/PTC_s0`).
   - 유한하지 않은 loss 가 나오면 folder 를 `PTC_s0_try1` 로 옮기고 한 번 더 학습한다.
   - 두 번째도 그러면 `runs/cloth_mid4/stage1/status.json` 에 `{"diverged": ["PTC_s0"]}` 를 쓴다 (학습 발산).

- 끝난 단계는 건너뛰므로 다시 시작할 수 있다. 끝나면 `STAGE1_DONE`, 발산이면 `STAGE1_DIVERGED`, 실패면 `STAGE1_FAILED` (실패한 단계) 를 쓴다.
- 평가 (stage 2) 도 같은 card 종류에서 한다 (V-card).

## 시험

```bash
cd $DINO_WORK/thread0-clothsize && source repro/env.sh && CUDA_VISIBLE_DEVICES= python3 $DINO_WORK/results/lab/shared/coder/run_test_clean.py -- python -I $DINO_WORK/results/cloth_mid4/tests/test_m4_stage1.py
```

| 시험 | 보는 것 |
|---|---|
| 1 | 실제 split file 에서 V-list |
| 2 | actions (split 과 종류마다 둘): 꼴, metadata 의 raw 차원과 같음, 마지막 줄 NaN, 목록의 차례 |
| 3 | cache (split 과 종류마다 하나, CPU): 옮긴 줄이 LC6-patch 의 줄과 같음, 새로 낸 줄이 encode 의 길과 같음, action, Clips 가 읽는 index 의 칸, 덮어쓰기 거절 |
| 4 | vcache: 같은 device 에서 새로 낸 표본이 bit 같음, 옮긴 episode 가 앞 cache 와 같음 |
| 5 | 통계 (고치지 않은 code) 뒤 m4_train 2 step (CPU): action 짝 확인, config 와 mid4_inputs.json 의 sha256, `--out` 이 없으면 거절, 입력이 없으면 거절 |
| 6 | `run_m4_stage1.sh` 의 `bash -n`, 단계, sums file |

시험은 model 의 결과 값을 읽거나 내지 않는다.

Sums: `SHA256SUMS_m4_stage1`.
