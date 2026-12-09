# PT-C mechanism: evaluation of the teacher-forcing rows E5, E4 (Coder, 2026-12-08)

설계 `results/lab/design/20261208_ptc_mechanism/design.md` 4.1, 6.1, 15, 20.5 에 따른 E5 (history 4), E4 (local conv), 바깥 card E5 의 평가다. 자기 출력 행의 평가 (`pm_eval.py`) 에 E5 와 E4 가 없었다 (Hardware 의 짚음, Lab 2026-12-08). 통과한 file 은 고치지 않는다.

| file | 하는 일 |
|---|---|
| `pm_tf_eval.py` | build (평가 checkpoint), eval, collect, choice |
| `run_pm_tf_eval.sh` | Hardware 가 돌리는 script (eval 은 RTX 3090 Ti) |
| `tests/test_pm_tf_eval.py` | 시험 |

## build

- 평가 code 는 train.py 꼴의 checkpoint (`$DINO_TRAIN/outputs/<name>/checkpoints/model_N.pth`, `hydra.yaml`) 를 읽는다.
- predictor_multi.py 의 state (epoch 14, 15 = step 57,750, 61,875) 를 `ckpt_tools.build` (고치지 않음) 로 그 꼴로 만든다. 재료는 셋이다.
  - 행의 slim: E5 는 num_hist 4, E4 는 conv predictor target.
  - state.
  - 바탕 run `train_cloth_sim_h1f5` 의 decoder: mid4 DINO-WM 평가의 자기 decoder 이고, `ckpt_tools merge` 가 B 에 남긴 것과 같다.
- `ckpt_tools merge` 는 E5 에 쓰지 못한다. 바탕의 predictor 의 자리 표가 frame 하나 꼴이기 때문이다.
- 확인 (`runs/ptc_mech/tf_build/build_<row>_<version>.json`):
  - predictor, action, proprio encoder 의 tensor 가 state 와 같다.
  - decoder 가 바탕 run 의 것과 같다.
  - config 의 num_hist (E5 4, E4 1) 와 predictor target 이 맞다.
- 판:

| 행 | 판 | state | name |
|---|---|---|---|
| E5 | mm (이 머신, 디스크 token run) | `runs/ptc_mech/e5_mm/out` | `train_cloth_sim_h1f5_mid4h4_s0` |
| E5 | out (바깥 card) | upload folder (`--states_dir`) | `train_cloth_sim_h1f5_mid4h4out_s0` |
| E4 | local | `runs/ptc_mech/e4_train/out` | `train_cloth_sim_h1f5_mid4conv_s0` |

## eval

- `results/cloth_mid4/m4_dino_eval.py` (통과) 의 읽기를 줄마다 따른다. history 만 일반으로 했다. m4_dino_eval 은 num_hist 1 을 assert 한다.
- frame, action, 그리기, 세기는 m4_dino_eval 과 같다.
- rollout:
  - 맥락은 실제 frame c − H … c − 1 이다 (c = 4).
  - H = 1 (E4) 이면 실제 frame 3 하나이고, `lcfs_dino_eval.rollout_c4` 와 같다.
  - H = 4 (E5) 이면 실제 frame 0–3 이다 (설계 15절).
  - step c − H … 11 의 action 으로 `model.rollout` 을 부른다. 마지막 H frame 의 창이 밀려 간다.
- one step: frame k 를 실제 frame k − H … k − 1 에서 낸다 (`cloth_size_eval.ahead`, n = 1).
- 출력: `runs/ptc_mech/eval/tf/<label>.npz` 와 `.json`. key 는 dino_mid4.npz 와 같고, label 은 `<label>_s0_e14`, `_e15` 다.
- `collect` 가 label file 을 `runs/ptc_mech/eval/dino_pm.npz` 와 `.json` 으로 모은다. 함께 쓰는 key (px/real, names, z1/copy, z1_std/copy) 가 file 마다 같아야 한다.
- `choice` 는 `eval/e5_choice.json` (20.5) 을 쓴다.
  - 고른 판에는 label E5 를, 다른 판에는 E5alt 를 준다. 각 판의 학습 card 와 torch 도 적는다.
  - Engineer 가 file 시각으로 정한다. eval 은 이 json 이 있어야 E5 와 E5alt 를 돌린다.

```
bash $DINO_WORK/results/ptc_mech/run_pm_tf_eval.sh build E4 local
tmux new -d -s pm-tf-e4 'CUDA_VISIBLE_DEVICES=0 bash $DINO_WORK/results/ptc_mech/run_pm_tf_eval.sh eval E4 local E4 2>&1 | tee -a $DINO_WORK/runs/ptc_mech/tf_eval.log'
bash $DINO_WORK/results/ptc_mech/run_pm_tf_eval.sh choice mm "NVIDIA GeForce RTX 3090" 2.3.0+cu121 Engineer
bash $DINO_WORK/results/ptc_mech/run_pm_tf_eval.sh collect
```

## 시험

```
CUDA_VISIBLE_DEVICES= python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python results/ptc_mech/tests/test_pm_tf_eval.py
```

학습한 값은 없다. state 는 seed 0 의 처음 weight 다. 작게 돈다 (set 둘의 episode 하나, CPU, thread 넷).

- 1: 통과 file 이 그대로인지.
- 2: build 의 확인과 덮어쓰기 거절.
- 3: rollout_h. H = 1 이 rollout_c4 와 bit 같은지. H = 4 의 첫 rollout frame 이 실제 frame 0–3 에서 낸 frame 4 의 예측 (batch 1) 과 bit 같고, `ahead` (window 아홉을 한 batch 로) 와 1e-4 안인지.
- 4: eval 의 key 와 meta.
- 5: collect 와, 함께 쓰는 key 가 다를 때의 거절.
- 6: choice.
- 7: runner 의 거절.
