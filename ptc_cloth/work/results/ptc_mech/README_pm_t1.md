# PT-C mechanism: training of T1q1, T1q8, T1p8 (Coder, 2026-12-08)

설계 `results/lab/design/20261208_ptc_mechanism/design.md` 16.1, 16.3, 16.6 의 2 × 2 가운데 새로 학습하는 세 칸이다. 넷째 칸 F2a 는 `pm_f2.py` 의 run 이다.

통과한 file 은 고치지 않는다. 쓰는 통과 file 은 다음과 같다.

- `pm_f2.py`: mid4 setup, F2a 의 model 과 step.
- `results/lehami_diss/dh_models.py`: F arm, v_and_core, step.
- `lc6p_models.py`, `lc6p_train.py`, `m4_train.py`.

| file | 하는 일 |
|---|---|
| `pm_t1.py` | 세 칸의 model, 학습, bench, info, V-substep, V-pair |
| `run_pm_t1.sh` | 학습. T1q1 은 GPU 1 (RTX 3090), T1q8 과 T1p8 은 먼저 비는 card (RTX 3090 / 3090 Ti) |
| `tests/test_pm_t1.py` | 시험 |

## 칸

| 칸 | 힘 | 시간 전개 | 처음 weight |
|---|---|---|---|
| T1q1 | 위치만: PT-B 의 kick 에 f_i(q, u) = Linear(394, 384)(h_i) (dissipative 설계의 F arm) | frame 마다 leapfrog 1 step | dh_models 의 F (seed) |
| T1q8 | 같다 | frame 마다 m substep | 같다 |
| T1p8 | F2a 의 f_i = MLP([h_i, p_i]) | frame 마다 m substep | pm_f2 의 F2a (seed) |

- substep 하나는 PT-B 의 leapfrog 를 시간 폭 1/m 으로 한다 (kick ½·1/m, drift 1/m, kick ½·1/m). 힘은 kick 마다 그 자리의 (q, p) 에서 낸다.
  - code 는 `dh_models.step` 과 `pm_f2.step` 의 줄에 시간 폭을 인자로 더한 것이다.
- m substep 을 차례로 밟아 frame 한 간격을 건넌다. loss 는 frame 의 state 로만 낸다.
- m = 1 이면 `dh_models.step` (T1q1) 과 `pm_f2.step` (F2a) 과 bit 같다.
- 같은 seed 의 T1q1 과 T1q8 (그리고 F2a 와 T1p8) 은 처음 weight 와 batch 차례가 같다.
- parameter 수 (seed 0): T1q1 과 T1q8 은 19,770,597, T1p8 은 20,810,213 이다.

## m (16.3)

- T1q8 의 500 step bench 가 정한다. m = 8, 4, 2 의 차례로, 61,170 step 이 48 시간 안인 첫 m 을 쓴다.
- 셋 다 넘으면 T1q8 과 T1p8 을 하지 않는다 (`T1_SKIPPED`, Lab 에 알림).
- 정한 m 은 `runs/ptc_mech/t1q8_s0/m.json` 에 쓴다. T1q8 과 T1p8 의 학습과 평가가 모두 이것을 읽는다. `PM_T1_M` 이 있으면 그것을 쓴다 (bench 와 시험).
- T1p8 은 m.json 이 생길 때까지 기다린다.

## gradient checkpointing

- bench 가 checkpointing 없이 실패하면 (GPU memory) `--ckpt` 로 다시 bench 하고, 그 학습도 `--ckpt` 로 한다.
- `--ckpt` 를 주면 학습에서 substep 마다 `torch.utils.checkpoint` (use_reentrant False) 를 쓴다. substep 의 graph 를 들고 있지 않고 backward 에서 다시 만든다.
- 값은 같다. 시험 4 가 짧은 학습에서 weight 와 log 가 bit 같은지 본다.
- config.json 에 `checkpointing` 이 적힌다.

## 학습

- 학습 방식은 C 와 같다: lc6p_train, mid4 목록, clip 13, 자기 출력 7 step, `lehami_loss` 의 q 와 p 항, 61,170 step, batch 8, fp32, checkpoint 다섯.
- config.json 에는 다음이 더 적힌다: 행, `substeps`, `substep_dt`, `checkpointing`, code sha256.
- 발산은 다시 돌리지 않는다 (16.2). `status.json` 과 `T1_DIVERGED` 를 쓴다.
- V-pair: 학습이 끝나면 짝의 다른 run 이 있을 때 config 를 견준다 (T1q8 대 T1q1, T1p8 대 F2a).
  - 다를 수 있는 key 는 arm, row, substeps, dt, checkpointing, 시각, card, code 다.
  - 처음 weight 는 같아야 한다.

```
tmux new -d -s pm-t1q1-s0 'CUDA_VISIBLE_DEVICES=1 bash $DINO_WORK/results/ptc_mech/run_pm_t1.sh T1q1 0 2>&1 | tee -a $DINO_WORK/runs/ptc_mech/t1q1_s0/train.log'
```

## 시험

```
CUDA_VISIBLE_DEVICES= python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python results/ptc_mech/tests/test_pm_t1.py
```

- 1: 통과 file 이 그대로인지.
- 2: info (처음 weight 가 바탕과 같은지, substep 수).
- 3: V-substep.
  - 매끄러운 H (PT-B 꼴, token 둘, float64, 힘 0) 에서 m = 1, 2, 4, 8 의 오차를 m = 256 과 견준다. 이 머신에서 오차의 비는 4.14, 4.03, 4.01 이었다.
  - m = 1 이 바탕의 step 과 bit 같은지.
- 4: checkpointing 을 켠 학습과 끈 학습 (T1q8, m = 2, 2 step) 의 weight 와 log 가 같은지.
- 5: config 와 V-pair.
- 6: runner 의 card 와 m.json 거절.
