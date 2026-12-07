# cloth mid2: 학습 (cloth mid4 후속 Part 3, Coder, 2026-12-07)

설계 `results/lab/design/20261207_cloth_mid4_followup/design.md` 17.1–17.3, 17.6절 (1c9ccd2f) 과 Lab 의 부탁에 따라 만들었다. 이 file 은 mid2 의 값이 나오기 전에 썼다. 평가, report, 영상은 다음 묶음이다.

통과한 file 은 고치지 않는다: `results/cloth_mid4/m4_train_v2.py`, `m4_train.py`, lc6_patch 의 `lc6p_train.py`, `lc6p_stats.py`, thread0-clothsize 의 `repro/colab/predictor_multi.py`.

| file | 하는 일 |
|---|---|
| `m2_prep.py` | mid2 목록, action file, cache index (mid4 cache 로 거는 link), 표준화 통계, V-list-2 |
| `m2_checks.py` | V-seed-C2 (`vseed2`), B-mid2 의 명령과 V-cmd-B2 (`bcmd`, `blist`) |
| `run_m2_c.sh` | C-mid2 의 차례: prep, bench (arm C), 학습 |
| `run_m2_b.sh` | B-mid2 의 차례: 명령, `--list_only` 와 V-cmd-B2, 학습 |
| `tests/test_m2_train.py` | 시험 |

## mid2 의 입력 (17.1)

- 목록: mid4 cache index (af8deff4) 의 episode 가운데 a080_train 과 a125_train 의 것이다. mid4 의 차례대로 950 + 950 이다.
- cache: 새로 내거나 복사하지 않는다. `data_ssd/cloth_mid2/cache/index.json` 은 mid4 index 에서 이 episode 만 남긴 것이고 offset 은 그대로다. `train_tokens.npy` 와 `train_actions.npy` 는 mid4 cache 의 file 로 거는 link 다.
- action file: `mid2_actions.h5` 는 `mid4_actions.h5` 에서 이 episode 의 행을 같은 차례로 옮긴 것이다. `lc6p_train.action_table` 이 학습 때 이 행으로 z-score 를 내므로, action 정규화는 mid2 의 행에서 나온다.
- 표준화 통계: `token_stats.npz` 는 `lc6p_stats.stats` 와 같은 셈 (2,048 frame 묶음마다 float64 합, 모집단 표준편차) 을 mid2 episode 의 행에 한 것이다. 이 행만 가진 cache 에 `lc6p_stats.stats` 를 돌린 값과 bit 같다 (시험 3).
- V-list-2: 목록이 mid4 split file 의 a080, a125 목록과 이름과 차례까지 같고, 크기마다 950 개이며, 번호를 40 으로 나눈 나머지가 0–18 이다. 표본 64 frame 이 mid4 cache 의 같은 episode, 같은 frame 과 bit 같다.

## C-mid2

- 통과한 `m4_train_v2.py train --seed 0` 을 그대로 부른다. 환경 변수만 mid2 로 바꾼다: `M4_DATA=data_ssd/cloth_mid2`, `M4_ACTIONS=data_ssd/cloth_mid2/mid2_actions.h5`, `M4_TRAIN_ROOT=train_runs/cloth_mid2`.
- 그래서 recipe 는 C 와 같다: 자기 출력 7 step, clip 13, batch 8, 61,170 step, lr 5e-5, warm-up 611 뒤 cosine, fp32, dropout 0.
- bench 는 학습할 arm C 로 돈다 (500 step).
- V-seed-C2: config 가 C seed 0 (`train_runs/cloth_mid4/PTC_s0`) 의 config 와 다를 수 있는 칸은 목록, 통계, action, 시각, card 에서 나오는 것뿐이다: `cache_index_sha256`, `stats_sha256`, `action`, `action_pairing`, `clips`, `train_clips`, `val_clips`, `started_utc`, `device`, `host`. 처음 weight 의 sha (seed 0) 와 code 는 같아야 한다. 학습이 config 를 쓰자마자 돌고, 넘지 못하면 학습을 멈춘다.

## B-mid2

- `m2_checks.py bcmd` 가 B 의 명령 (`runs/lab/cloth_mid4_seeds03/train.log` 의 "seed 0 command") 을 인자로 나누고, 세 곳만 바꾼다:
  1. 출력 folder: `runs/cloth_mid2/b_train/out` (절대 경로);
  2. `--extra_split a080_train,a125_train`;
  3. `--tag mid2`.
  seed 는 B 와 같은 0 이다. 바뀐 칸이 이 셋뿐인지 V-cmd-B2 의 첫 부분이 본다.
- 출력 folder 는 B 의 것과 같을 수 없다. 설계 17.3 의 "`--extra_split`, `--tag`, seed 만 다르다" 에 출력 folder 를 더해 적는다.
- trainer 의 sha (17.3):
  - B 의 log 에는 predictor_multi.py 와 predictor_long.py 의 sha 가 없다.
  - log 에는 "work tree thread0-clothsize c082eb6" 이 적혀 있다. 지금 두 file 은 c082eb6 에 commit 되지 않은 고침을 가지고 있고, B 가 쓴 `--base_train` 은 그 고침 안에 있다.
  - 두 file 의 마지막 수정 시각 (2026-11-12T09:31Z, 09:42Z) 은 B 의 시작 (18:27Z) 보다 앞이다.
  - `cmd.json` 에 지금의 sha 와 시각을 적는다. Engineer 가 정한다.
- `--list_only` 로 먼저 목록을 내고, `blist` 가 mid4 split file 의 a080, a125 목록과 같은지 본다 (V-cmd-B2 의 둘째 부분). 넘지 못하면 학습하지 않는다.
- 학습 명령은 B 의 것 그대로다: `--tf32 --amp`, `--epochs 5,10,14,15 --ref_epoch_steps 4125`, bench 200. checkpoint 는 epoch 14 (57,750 step) 와 15 (61,875 step) 를 쓴다.
- B 의 명령은 학습 token 을 cuda:0 과 RAM 에 나눈다 (`--token_devices cuda:0,cpu`). mid2 는 mid4 의 반이다. 시작 전의 RAM 은 Hardware 가 본다.

## 출력 이름

| 것 | 자리 |
|---|---|
| mid2 입력 | `data_ssd/cloth_mid2/` (mid2_list.json, mid2_actions.h5/.json, cache/, token_stats.npz, v_list2.json) |
| C-mid2 | `train_runs/cloth_mid2/PTC_s0`, `runs/cloth_mid2/stage1/` (bench.json, v_seed_c2.json, status.json, STAGE1_DONE) |
| B-mid2 | `runs/cloth_mid2/b_train/` (cmd.json, v_cmd_b2.json, list_only_split.json, out/train_cloth_sim_h1f5_mid2_s0_ep*.pt, BTRAIN_DONE) |

## 실행 (GPU 1, RTX 3090; 다른 card 면 시작하지 않는다)

```
tmux new -d -s m2-c 'CUDA_VISIBLE_DEVICES=1 bash $DINO_WORK/results/cloth_mid2/run_m2_c.sh 2>&1 | tee -a $DINO_WORK/runs/cloth_mid2/stage1/train.log'
tmux new -d -s m2-b 'CUDA_VISIBLE_DEVICES=1 bash $DINO_WORK/results/cloth_mid2/run_m2_b.sh 2>&1 | tee -a $DINO_WORK/runs/cloth_mid2/b_train/train.log'
```

## 시험

```
CUDA_VISIBLE_DEVICES= python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python -I results/cloth_mid2/tests/test_m2_train.py
```

학습은 돌리지 않고 token 도 내지 않는다. mid4 의 token file 은 link 만 걸고 64 frame 만 읽는다.

1. 통과한 file 이 바뀌지 않았다. bash -n. sums.
2. 진짜 mid4 입력으로 list, actions, cache, vlist 를 임시 folder 에 낸다.
   - V-list-2 가 통과한다.
   - action 의 행이 mid4 의 행과 같고, mean 은 mid2 의 행에서 낸 값이다.
   - index 의 offset 이 mid4 의 것이고, link 가 mid4 cache 를 가리킨다.
   - m4_train 의 swap 을 거친 `lc6p_train.Clips` 가 1,900 episode 를 보고, clip 0 의 token 이 mid4 cache 의 행과 같다.
   - 덮어쓰기는 거절한다.
3. 만든 cache 로 stats 가 `lc6p_stats.stats` 와 bit 같은지 본다: cache 전체, 이어진 부분, 끊긴 부분 셋을 chunk 2048, 37, 64 로.
4. m2_checks:
   - bcmd 를 B 의 진짜 log 로 돌린다.
   - blist 는 맞는 목록은 통과하고, 이름 하나를 바꾸거나 셋째 split 을 넣으면 실패한다.
   - vseed2 는 허용 칸만 바뀌면 통과하고, lr, 처음 weight, code 가 바뀌면 실패한다.
5. 가짜 interpreter 로 run_m2_c.sh 를 돌린다: card, 차례, arm C, mid2 환경 변수, V-seed-C2 에서 멈춤, 발산.
6. 가짜 trainer 로 run_m2_b.sh 를 돌린다: card, cmd.json 의 argv 로 `--list_only` 다음 학습, V-cmd-B2 의 둘째 부분에서 멈춤, BTRAIN_DONE.
