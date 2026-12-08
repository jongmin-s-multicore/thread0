# PT-C mechanism: training of E6 (Coder, 2026-12-08)

설계 `results/lab/design/20261208_ptc_mechanism/design.md` (9e5a33c5) 3.2, 6.1, 7 의 E6 다. M 에 delta 출력을 더하고, 학습 방식은 M 과 같다.

통과한 file 은 고치지 않는다. 쓰는 통과 file 은 다음과 같다.

- `results/cloth_mid4/m4_mtrain_v2.py`, `m4_mmodel_v2.py`: M version 2. 그 안에서 `m4_mtrain.py`, `m4_mmodel.py`, `m4_train.py` 를 부른다.
- `results/lc6_patch/lc6p_train.py`.

| file | 하는 일 |
|---|---|
| `pm_e6.py` | E6 의 model (EModel), 학습, bench, info, V-delta, V-one-change |
| `run_pm_e6.sh` | E6 학습 (GPU 0, RTX 3090 Ti, M seed 0 의 card) |
| `tests/test_pm_e6.py` | 시험 |

## Model

- M: (vis′, prop′) = predictor(z) 의 앞 384 와 그다음 10 이다. z = [vis (384), proprio_encoder(0) (10), action embedding (10)] 이고 token 마다 붙인다.
- E6: out = z + head(predictor(z)), (vis′, prop′) = out 의 앞 384 와 그다음 10 이다.
  - head 는 Linear(404, 404) 이고, weight 와 bias 가 처음에 0 이다.
  - 10월의 출력 실험의 delta 꼴과 같다 (`thread0-predfno/models/pred_variants.py` 의 `DeltaPredictor`: x + head(vit(x)), head 0).
- 처음 weight 와 batch 차례:
  - `MModel(seed)` 는 seed 를 정한 뒤 proprio encoder, action encoder, predictor 를 차례로 만든다. head 는 그 뒤에 만든다. 그래서 head 밖은 같은 seed 의 M 과 bit 같다.
  - `shared_state` 는 head 를 빼서 M 과 같은 sha 를 낸다 (`config.json` 의 `shared_tensors_sha256`).
- 나머지는 M version 2 와 같다.
  - 모든 step 의 proprio 입력은 proprio_encoder(0) 이다. 예측한 proprio 는 버리고, visual 만 다음 입력으로 넣는다.
  - loss 는 `m4_mmodel_v2.m_loss` 다: 실제 frame 3 에서 자기 출력 7 step, visual MSE.
  - 학습 설정은 lc6p_train 의 것이다: mid4 목록, clip 13, batch 8, 61,170 step, AdamW lr 5e-5 wd 1e-3, warm-up 뒤 cosine, clip 1.0, fp32, checkpoint 다섯.
  - `EModel` 은 `MModel` 의 subclass 라 m4_mtrain_v2 의 loss 가 그대로 쓰인다. 평가의 `m4_mmodel_v2.run_batch` 도 `model.step` 을 부르므로 그대로 쓰인다.
- parameter 수 (seed 0): E6 20,128,182, M 19,964,562 (head 163,620).

## 시험 (V-delta, V-one-change)

- V-delta: 실제 mid4 batch 로 본다.
  - 출력이 z + head(predictor(z)) 와 같다.
  - head 가 0 이면 visual 출력이 입력과 bit 같다 (copy).
  - head 밖의 모든 tensor 가 M 과 bit 같다.
  - head 가 random 이면 copy 와 다르다.
- V-one-change: 학습이 config.json 을 쓰면 곧 M mid4 의 같은 seed 와 견준다.
  - 다를 수 있는 key 는 arm, parameters, code_sha256, row, 시각과 card 의 key 다.
  - shared tensor 와 처음 세 batch 는 같아야 한다.
  - 통과하지 못하면 학습을 멈춘다.
- 발산은 다시 돌리지 않는다 (설계 5.2). `status.json` 과 `E6_DIVERGED` 를 쓴다.

```
tmux new -d -s pm-e6-s0 'CUDA_VISIBLE_DEVICES=0 bash $DINO_WORK/results/ptc_mech/run_pm_e6.sh 0 2>&1 | tee -a $DINO_WORK/runs/ptc_mech/e6_s0/train.log'
```

```
CUDA_VISIBLE_DEVICES= python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python results/ptc_mech/tests/test_pm_e6.py
```

시험은 학습 중에 돌리므로 작게 만들었다 (clip 8 개, worker 없음, thread 넷).

- 1: 통과 file 이 그대로인지.
- 2: info (parameter 수, shared tensor).
- 3: V-delta.
- 4: CPU 3 step 학습. config, log, head 가 움직이는지, V-one-change, 같은 process 의 arm M.
- 5: run_batch (평가 길) 에서 head 0 이면 copy 인지.
- 6: 다른 card 에서 멈추는지.
