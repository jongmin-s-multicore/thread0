# PT-C mechanism: training of E5 and E3 (Coder, 2026-12-08)

설계 `results/lab/design/20261208_ptc_mechanism/design.md` (786b0fe2) 의 새 GPU 행 가운데 먼저 할 두 행, E5 와 E3 의 학습 code 다 (설계 3.2, 6.1, 7, Lab 의 차례).

통과한 file 은 고치지 않는다. 쓰는 통과 file 은 다음과 같다.

- `thread0-clothsize/repro/colab/predictor_multi.py`, `predictor_long.py`: B 의 trainer.
- `results/cloth_mid2/m2_checks.py`: 명령을 읽는 도구만 쓴다.
- `results/cloth_mid4/m4_train.py`: mid4 입력을 바꿔 넣는다.
- `results/lc6_patch/lc6p_train.py`: C 의 trainer.
- `results/ptc_split/rs_models.py`: R-TF-q 의 network.

| file | 하는 일 |
|---|---|
| `pm_e5.py` | E5 의 slim (num_hist 4), 명령, V-hist 의 네 부분, parameter 수 |
| `run_pm_e5.sh` | E5 학습 (GPU 1, RTX 3090) |
| `pm_e3.py` | E3 의 학습 (C 의 trainer 에 R-TF-q network 와 q 만의 loss), bench, info, V-nop, V-one-change |
| `run_pm_e3.sh` | E3 학습 (GPU 0, RTX 3090 Ti) |
| `tests/test_pm_train1.py` | 시험 |

## E5: history 4

predictor_multi.py 는 num_hist 를 첫 인자 (slim checkpoint) 안의 config 에서 읽는다. 그래서 E5 는 B 의 seed 0 명령을 그대로 쓰되, config 만 num_hist 4 인 slim 사본을 준다.

- `pm_e5.py slim`: B 의 slim 에서 config 의 두 줄을 4 로 바꾼다. 두 줄은 맨 위의 `num_hist: 1` 과 `model.num_hist` 다. 나머지 key 는 같은 값이다. B 의 slim 에 저장된 loss 셋은 NaN 이고, NaN 끼리는 같다고 본다.
- `pm_e5.py cmd`: B 의 명령 (`runs/lab/cloth_mid4_seeds03/train.log` 의 "seed 0 command") 에서 세 곳만 바꾼다.
  - slim (첫 위치 인자)
  - out folder (셋째 위치 인자)
  - `--tag mid4h4`
- V-hist 는 네 부분이다.
  1. slim 이 num_hist 만 다르다.
  2. 명령이 위 세 곳만 다르고, `--seeds 0` 이다.
  3. `--list_only` 로 쓴 학습 목록이 B 의 mid4 목록과 같다.
  4. window 가 frame 다섯 (history 4 + 다음 frame) 이다. window 수는 episode 길이로 `predictor_long.slices` 와 같게 센다.
- 값 전에 알릴 것 (CPU 에서 낸 값):
  - window: B 는 2 frame, 3,800 episode 에서 209,000 개다 (B 의 log 와 같다). E5 는 5 frame, 152,000 개다 (episode 마다 40 개).
  - parameter 수: B 는 19,964,562, E5 는 20,202,114 다. 차이 237,552 는 frame 셋이 더해진 position table (3 × 196 × 404) 이다.
- 학습 step 은 `--ref_epoch_steps 4125` 로 정해져 B 와 같다 (61,875 step). weight 는 `out/train_cloth_sim_h1f5_mid4h4_s0_ep{14,15}.pt` 다.
- GPU memory:
  - B 의 명령은 학습 token 을 cuda:0 과 RAM 에 반씩 둔다 (17.3 GB 씩).
  - E5 의 step 은 window 가 길어 B 보다 memory 를 더 쓴다.
  - bench 에서 memory 가 모자라면 Lab 에게 알린다. Lab 이 정하면, 처음 실행 전에 `PM_E5_TOKEN_DEVICES=cpu` 를 준다. 이때 token 은 모두 RAM 에 두고 (34.6 GB), `cmd.json` 에 그 바뀜이 적힌다.

```
tmux new -d -s pm-e5 'CUDA_VISIBLE_DEVICES=1 bash $DINO_WORK/results/ptc_mech/run_pm_e5.sh 2>&1 | tee -a $DINO_WORK/runs/ptc_mech/e5_train/train.log'
```

## E3: PT-C 에서 p 를 뺀 꼴

E3 는 C 의 trainer (`m4_train.swap` 뒤의 `lc6p_train`) 를 C 와 같은 방식으로 돌린다. 바꿔 넣는 것은 둘이다.

- network: `rs_models.QModel(196, seed)` 이고, recipe split 의 R-TF-q 와 같다.
  - 입력은 [q_i, e(u)] (394) 다. Linear(394, 394) → core → Linear(394, 384) 로 Δq_i 를 내고, q' = q + Δq 다.
  - p 는 읽지 않고 그대로 넘긴다.
  - seed 를 정한 뒤 action embedding 과 core 를 lc6p_models 의 차례로 만든다. 그래서 C 의 같은 seed 와 처음 weight 가 bit 같다 (`shared_tensors_sha256`).
- loss: C 의 자기 출력 7 step loss (`lh_common.lehami_loss`) 에 `momentum_weight 0` 을 준다. 그래서 loss = pos (q 의 MSE) 다.
  - mom_loss 는 log 에 남는다. p 를 그대로 넘기므로 이 값은 anchor p 와 target 의 차이고, gradient 가 없다.
- 나머지는 C 와 같다: mid4 입력, seed 의 clip 과 batch 차례, 61,170 step, AdamW lr 5e-5 wd 1e-3, warm-up 1 % 뒤 cosine, clip 1.0, fp32, checkpoint 다섯.
- `config.json` 에는 다음이 더 적힌다: 행 이름, loss, `momentum_weight 0`, 그리고 `rs_models.py`, `m4_train.py`, `pm_e3.py` 의 sha256.
- 시험 두 가지:
  - V-nop: 실제 mid4 batch 에서 다음을 본다.
    - 입력 폭이 394 다.
    - p 를 바꿔도 q' 가 bit 같다.
    - E3 의 loss 가 pos_loss 와 bit 같다.
    - C 의 기본 호출은 같은 model 에 mom 을 더한다.
  - V-one-change: 학습이 config.json 을 쓰면 곧 C mid4 의 같은 seed 와 견준다.
    - 다를 수 있는 key 는 arm, parameters, momentum_weight, code_sha256, row, loss, 시각과 card 의 key 다.
    - shared tensor 는 같아야 한다.
    - 통과하지 못하면 학습을 멈춘다.
- 발산 (lc6p_train 의 NONFINITE) 은 다시 돌리지 않는다. 설계 5.2 는 발산을 gate 를 넘지 못한 것으로 센다. `status.json` 과 `E3_DIVERGED` 를 쓴다.
- host 의 사고로 멈추면 (NONFINITE 없이), script 를 다시 시작할 때 last.pt 에서 이어 간다.
- 값 전에 알릴 것: parameter 수는 E3 가 19,777,992, C 가 20,080,968 이다.

```
tmux new -d -s pm-e3-s0 'CUDA_VISIBLE_DEVICES=0 bash $DINO_WORK/results/ptc_mech/run_pm_e3.sh 0 2>&1 | tee -a $DINO_WORK/runs/ptc_mech/e3_s0/train.log'
```

## 시험

```
CUDA_VISIBLE_DEVICES= python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python results/ptc_mech/tests/test_pm_train1.py
```

이 머신의 CPU 에서 진짜 B 의 명령 log, slim, mid4 목록, mid4 cache, C 의 config 로 돈다.

- 1: 통과한 file 이 그대로인지.
- 2–6: E5 의 slim, 명령, window, parameter 와 CPU forward, `--list_only` 와 목록 검사.
- 7: E3 의 shared tensor 가 C 와 같은지.
- 8: E3 의 V-nop.
- 9: E3 를 CPU 에서 3 step 학습한다. config, loss = pos_loss, V-one-change 를 보고, 같은 process 에서 arm C 가 그대로인지도 본다.
- 10: 두 script 가 다른 card 에서 멈추는지.
