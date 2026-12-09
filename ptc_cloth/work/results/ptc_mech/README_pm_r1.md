# PT-C mechanism: training of R1 and R1b (Coder, 2026-12-08)

설계 `results/lab/design/20261208_ptc_mechanism/design.md` 27.1, 27.5, 27.6 (93670f55) 의 두 행이다. mid4 목록에서 teacher forcing 으로 학습한다.

| 행 | 꼴 | 학습 | 처음 weight |
|---|---|---|---|
| R1 | PT-C 의 network ((q, p) 입력) | recipe split 의 R-TF: teacher forcing, PT-C 의 항과 무게 | C 의 같은 seed 와 모든 tensor 가 같다 |
| R1b | E3 의 network (`rs_models.QModel`, q 만) | recipe split 의 R-TF-q: teacher forcing, q 의 MSE | E3 의 같은 seed 와 모든 tensor 가 같다 |

- 이 두 행으로 입력 (q 만 / (q, p)) × 학습 (자기 출력 rollout / teacher forcing) 의 2 × 2 가 찬다: E3, R1b, C, R1.
- 통과한 `results/ptc_split/rs_train.py` 와 `rs_models.py` 를 고치지 않고, `m4_train.swap` (mid4 cache, 통계, action) 뒤에 부른다.
  - `rs_train.patch()` 가 lc6p_train 의 model module 을 rs_models 로, TF 와 TFQ 의 loss 를 `rs_train.tf_loss` 로 바꾼다.
  - 나머지는 C 와 같은 lc6p_train 이다: clip 13, k = 4..10, 61,170 step, batch 8, AdamW, warm-up 뒤 cosine, clip 1.0, fp32, checkpoint 다섯.
- `config.json` 에 행과 `m4_train.py`, `pm_r1.py` 의 sha256 이 더 적힌다. rs_train 은 자기와 rs_models 의 sha 를 적는다.
- parameter 수 (seed 0): R1 20,080,968 (C 와 같음), R1b 19,777,992 (E3 와 같음).

| file | 하는 일 |
|---|---|
| `pm_r1.py` | train, bench, info, V-tf, V-pair |
| `run_pm_r1.sh` | 학습 (GPU 0, RTX 3090 Ti, 27.5) |
| `tests/test_pm_r1.py` | 시험 |

## 시험 (27.6)

- V-tf: 실제 mid4 batch 와 같은 weight 로 본다.
  - tf_loss 의 첫 predictor 입력이 lehami_loss 의 것과 bit 같다 (frame 4 의 항, 실제 frame 0–3).
  - frame 5 부터 tf_loss 는 실제 frame k − 1 (R1 은 실제 frame k − 4 … k − 1 의 causal SG 도) 을 넣는다. lehami_loss 는 자기 예측을 넣는다.
  - R1b 의 loss 에는 p 항이 없다.
- V-pair: 학습이 config.json 을 쓰면 곧 견준다 (R1 대 C mid4 의 같은 seed, R1b 대 E3 의 같은 seed).
  - 다를 수 있는 key 는 arm, split_arm, row, loss, momentum_weight, code_sha256, 시각과 card 의 key 다.
  - shared tensor 는 같아야 한다.
  - 통과하지 못하면 학습을 멈춘다.
- 발산은 다시 돌리지 않는다. `status.json` 과 `R1_DIVERGED` 를 쓴다.

```
tmux new -d -s pm-r1-s0 'CUDA_VISIBLE_DEVICES=0 bash $DINO_WORK/results/ptc_mech/run_pm_r1.sh R1 0 2>&1 | tee -a $DINO_WORK/runs/ptc_mech/r1_s0/train.log'
CUDA_VISIBLE_DEVICES= python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python results/ptc_mech/tests/test_pm_r1.py
```

시험은 작게 돈다 (clip 8, 3 step, worker 없음, thread 넷).

- 1: 통과 file 이 그대로인지.
- 2: info (처음 weight 가 C 와 E3 와 같은지).
- 3: V-tf.
- 4: 행마다 CPU 3 step 학습. config, log, V-pair.
- 5: runner 가 V-pair 기준이 없을 때와 다른 card 에서 멈추는지.

평가는 `pm_eval_v2.py` (R1, R1b 를 더한 판) 로 한다.
