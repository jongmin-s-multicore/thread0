# PT-C recipe split: code (Coder, 2026-12-02)

이 code 는 PT-C 가 작은 천을 덜 당긴 까닭을 가른다. 후보는 자기 출력 7 step 의 rollout loss 와 운동량 p 입력이다. PT-C 에서 하나씩만 바꾼 arm 둘을 학습하고 평가한다.

- R-TF: PT-C 와 같은 network 와 (q, p) 입력, loss 만 teacher forcing.
- R-TF-q: q 하나의 입력, teacher forcing, q 의 MSE.

설계는 `results/lab/design/20261202_ptc_recipe_split/design.md` 이다. 10 절까지 있는 판 (b4bf2d9f) 을 읽었다. Engineer 기준은 `results/lab/shared/engineer/20261202_ptc_recipe_split.md` (C1–C10, 10 절을 넣은 판 66b6edbf) 이다. 이 code 로 낸 값은 아직 없다. 시험은 만든 token, cache, decoder, weight 로만 했다.

## file

| file | 하는 일 |
|---|---|
| `rs_models.py` | arm TF (R-TF), TFQ (R-TF-q). A, B, C 는 `lc6p_models` 그대로 |
| `rs_train.py` | 학습과 bench. `lc6p_train.py` 를 고치지 않고 부르고 model 과 loss 만 바꿔 넣는다 |
| `rs_eval.py` | 평가. `lc6p_eval.py` 를 고치지 않고 부르고 model 만 바꿔 넣는다 |
| `rs_report.py` | gate, u_edge, u_rel, H-loss, H-p (5 절) |
| `tests/test_rs.py` | 시험 |

## 고치지 않고 부르는 file

| file | sha256 앞 8 자 |
|---|---|
| `results/lc6_patch/lc6p_models.py` | 44f08bb8 |
| `results/lc6_patch/lc6p_train.py` | 50eb647e |
| `results/lc6_patch/lc6p_eval.py` (Stage 3 v3) | f9e19c50 |
| `results/lc6_patch/lc6p_report.py` (Stage 3 v3) | 8769c670 |
| `results/lc6_patch/lc6p_common.py` | c75c5f5f |
| `results/lehami_phyworld/lh_common.py` | 1f23258f |
| `results/lehami_cloth/lc_eval.py` | f9a916de |

## 정한 것

- R-TF (arm `TF`):
  - network 는 `lc6p_models.build("PT", "C", seed)` 그대로다. 그래서 같은 seed 에서 처음 weight 가 PT-C 와 모든 tensor 에서 bit 같다.
  - loss 는 teacher forcing 이다. frame k = 4–10 (PT-C 의 7 frame) 마다 실제 frame k − 1 의 q 와, 실제 frame k − 4 … k − 1 의 causal SG (`p_causal_last`, float32) 를 넣는다. action 은 step k − 1 의 것이다.
  - target 은 PT-C 와 같다. q 는 실제 frame k, p 는 `lh_common.sg_momentum` 의 `p_interp_series` 다 (10 절 1).
  - loss = mean_k MSE(q) + MOMENTUM_WEIGHT (1) × mean_k MSE(p) 로, PT-C 의 항과 무게와 같다.
  - frame 4 의 항은 PT-C 의 첫 step 과 입력, 출력, q 항이 bit 같다 (시험 2a).
- R-TF-q (arm `TFQ`):
  - seed 뒤에 공통 부분 (action embedding, core) 을 `lc6p_models` 의 차례로 만들고, 그 뒤 Linear(394, 394) 와 Linear(394, 384) 를 만든다. q' = q + Δq 다.
  - 공통 부분은 PT-C 와 bit 같다.
  - LH-P 의 interface ([q, p] 를 받아 [q', p] 를 냄) 를 지키되 p 는 읽지 않고 그대로 넘긴다. 그래서 `lc_eval.forward("lehami")` 와 `lc6p_eval` 이 그대로 돌고, 예측은 one step 이면 실제 frame k − 1 에만, rollout 이면 실제 frame 3 에만 달린다.
  - loss 는 q 의 MSE 만이고, mom_loss 는 0 으로 적는다.
- 학습 (`rs_train.py`):
  - `lc6p_train` 의 model module 과 `lh_common` 을 view 로 바꿔 TF, TFQ 의 loss 만 `tf_loss` 로 보낸다.
  - recipe 의 나머지는 `lc6p_train` 그대로다: data, action, seed 의 batch 차례, lr 과 cosine, clip 13, checkpoint 다섯, fp32, NONFINITE 멈춤, `--resume`.
  - config 에 `rs_models.py`, `rs_train.py` 의 sha256 과 `split_arm` 을 더한다.
  - `--out` 이 없으면 `train_runs/ptc_split/PT<arm>_s<seed>` 에 쓴다. LC6-patch 의 폴더에는 쓰지 않는다.
- 발산과 멈춤은 LC6-patch 와 같다 (10 절 2). 두 번 발산한 seed 는 `runs/ptc_split/stage1/run_status_seed<s>.json` 의 `diverged` 에 적는다 (arm 이름 `PT-TF`, `PT-TFQ`).
- 평가 (`rs_eval.py`):
  - `lc6p_eval` 의 model module 만 바꾼다.
  - 출력은 `runs/ptc_split/eval/PTTF_s<seed>_e<k>.npz` 와 `PTTFQ_...` 이고, 그 옆에 `.code.json` (이 code 의 sha256) 을 쓴다.
  - R-TF 의 file 은 같은 weight 를 arm C 로 둔 `lc6p_eval` 의 file 과 bit 같다 (시험 4).
  - R-TF-q 의 z1 은 표준화한 196 token latent 에서 낸다 (10 절 3).
- PT-C 는 LC6-patch 의 저장된 평가 file (`runs/lc6_patch/eval/PTC_*`) 을 그대로 쓴다 (10 절 4).
- 판정 (`rs_report.py`, 5 절):
  - 두 arm 이 모두 gate 를 넘을 때 읽는다 (`lc6p_report.counts_of` 의 passes, 열 개).
  - D = u(hi) − u(lo) 를 seed 마다 내고 (seed 값은 run-checkpoint 다섯의 평균), N 은 두 arm 의 seed 차 가운데 큰 값이다.
  - 두 seed 모두 D ≥ max(0.15, 2N) 이면 참, 두 seed 모두 D < 0.05 면 거짓, 그 밖은 가를 수 없음이다.
  - 두 seed 모두 D ≤ −max(0.15, 2N) 이면 반대 방향의 문장을 붙인다.
  - H-loss 는 hi = R-TF, lo = PT-C 다. H-p 는 hi = R-TF-q, lo = R-TF 다.
  - 0.10 배 u_edge 로 판정하고, 4.2 배 u_rel 은 서술이다.
  - V-read-D 가 실패한 set 이나 V-ref 의 G1, G2 실패는 LC6-patch 와 같게 가를 수 없음이다.
  - 서술로 class 를 적는다 (all9-lr 은 `lc6p_stage0.rows`).

## 실행 (Hardware, 3 절의 card)

seed 1 은 GPU 0 (RTX 3090 Ti), seed 0 은 GPU 1 (RTX 3090) 이다. 모두 `cd $DINO_WORK/thread0-clothsize && source repro/env.sh` 뒤에 한다.

먼저 bench 를 낸다 (batch 8, clip 13. 24 시간을 넘으면 시작하지 않고 Lab 에 알린다):

```bash
python $DINO_WORK/results/ptc_split/rs_train.py bench --arm TF --batch 8 --clip 13 --out $DINO_WORK/runs/ptc_split/bench_TF_s1.json
```

학습 (TF, TFQ 의 seed 1):

```bash
python $DINO_WORK/results/ptc_split/rs_train.py train --kind PT --arm TF --seed 1 --batch 8 --clip 13
```

평가 (checkpoint 다섯, 학습한 card 종류):

```bash
python $DINO_WORK/results/ptc_split/rs_eval.py --run $DINO_WORK/train_runs/ptc_split/PTTF_s1 --step 61170
```

report:

```bash
CUDA_VISIBLE_DEVICES= python -I $DINO_WORK/results/ptc_split/rs_report.py
```

## 시험

```bash
cd $DINO_WORK/thread0-clothsize && source repro/env.sh && CUDA_VISIBLE_DEVICES= python3 $DINO_WORK/results/lab/shared/coder/run_test_clean.py -- python -I $DINO_WORK/results/ptc_split/tests/test_rs.py
```

시험 6 (GPU) 은 GPU 가 보일 때만 돈다. Hardware 가 `CUDA_VISIBLE_DEVICES=<card>` 로 한 번 돌린다 (C10).

2026-12-02 결과: CPU 7/7 ok (`runs/solver_step_tests/test_rs.log`). GPU 부분은 아직 돌리지 않았다.
