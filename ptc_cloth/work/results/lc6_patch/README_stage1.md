# LC6-patch Stage 1–2 code: bench, tier, 데이터 확인, 여섯 arm 의 학습 (Coder, 2026-11-30)

설계는 `results/lab/design/20261130_lc6_patch/design.md` 의 3.2–3.5, 9, 13, 14절이다. Engineer 의 기준은 `results/lab/shared/engineer/20261130_lc6_patch.md` 의 A1–A10 과 덧붙임 3 이다. 이 file 은 값이 나오기 전에 썼다. Stage 0 의 file (`SHA256SUMS_stage0`) 은 고치지 않았다. 평가와 report (Stage 3) 의 code 는 따로 쓴다.

## file

| file | 하는 일 |
|---|---|
| `lc6p_models.py` | arm 의 model. PT-A, PT-B, PT-C 와 PV-A, PV-B, PV-C |
| `lc6p_train.py` | `train` (arm 하나, seed 하나), `bench` (세 속도), `tier` (9절의 규칙), `combine` (두 card 의 tier 를 하나로) |
| `lc6p_check_plan.py` | arm 을 시작하기 전의 데이터 확인 (14절 3, 덧붙임 3) |
| `run_stage1.sh` | card 하나의 사슬: tier, 확인, 여섯 arm |
| `tests/test_stage1.py` | model, loss, data, 학습의 시험 (25개, GPU 가 없으면 GPU 시험 하나를 건너뜀) |
| `tests/test_run_stage1.py` | `run_stage1.sh` 를 가짜 cache 로 끝까지 돌리는 시험 (10개) |

## model (`lc6p_models.py`)

- 상태: q_i 는 표준화한 patch token i (384 차원), p_i 는 그 운동량이다. predictor 는 [q (n × 384), p (n × 384)] 를 펼친 vector 를 받는다. LH-P 의 predictor 와 같은 꼴이라서 `lh_common.lehami_loss` 를 고치지 않고 부른다. PT 는 n = 196, PV 는 평균 token 하나 (n = 1) 다.
- 함께 쓰는 부분: `torch.manual_seed(seed)` 바로 뒤에 action embedding (`models.proprio.ProprioceptiveEmbedding`, 30 → 10) 과 core (`models.vit.ViTPredictor`, frame 하나, dim 394, depth 6, head 16, dim_head 64, mlp 2048, dropout 0) 를 이 차례로 만든다. 그래서 같은 seed 의 A, B, C 는 이 부분의 처음 weight 가 bit 같다.
- core 의 mask: `vit.py` 는 mask 를 만들 때 'cuda' 로 옮긴다. 만들 때만 CPU 에 두게 하고, 값이 같은 (frame 하나라 모두 1) buffer 로 바꿔 module 과 함께 움직이게 했다 (14절 6). `vit.py` 는 고치지 않았다.
- PT-A, PT-B: LeHami 의 `SeparableHamiltonianFlow` (leapfrog, dt 1, flow 의 p scale 1 고정) 를 고치지 않고 쓰고, 그 `H_net` 자리에 `TokenH` 를 넣는다.
  - K(p) = Σ_i k(p_i ÷ s). s = exp(log_s) 는 384 차원 하나이고 모든 token 이 같이 쓴다 (처음 1, 학습).
  - A 의 k 는 LeHami 의 MLP T (`SeparableHamiltonianNet._build_mlp(384, 1024, 3)`) 다. B 의 k 는 ½‖L p‖² 이고 L (384 × 384) 은 단위 행렬에서 시작한다.
  - V(q, u) = Σ_i head(core([q_i, e(u)])), head 는 Linear(394, 1) 이다. action embedding e(u) (10) 를 모든 token 에 붙인다.
  - flow 는 원래 `H_net` 을 hidden 1 의 "none" 꼴로 만든 뒤 바꾼다. "quadratic" 으로 만들면 (196 × 384)² 크기의 단위 행렬을 잡기 때문이다.
- PT-C: [q_i, p_i, e(u)] (778) → Linear(778, 394) → core → Linear(394, 768) → (Δq_i, Δp_i), q′ = q + Δq, p′ = p + Δp.
- p 의 기준: `lehami_loss` 는 `lh_common.sg_momentum` (float32, autocast 끔) 을 부르고, 그 안에서 p_ref 는 `derivative.p_interp_series`, p_anchor 는 `p_causal_last` 로 낸다.

## 학습 (`lc6p_train.py train`, 3.5절)

- loss: `lh_common.lehami_loss` 를 고치지 않고 쓴다. anchor 는 model frame 0–3, 자기 출력은 T − 6 step (clip 13 장이면 7, clip 10 장이면 4) 이다. SIGReg 의 weight 는 0 이고, 0 을 돌려주는 sigreg 를 넘긴다 (13절 7. 원래 SIGReg 를 weight 0 으로 부른 것과 loss 가 bit 같음을 시험한다).
- AdamW lr 5e-5, weight decay 1e-3, `lh_common.lr_at("step")` (warm-up 1 % 뒤 cosine), gradient clip 1.0, fp32, compile 없음, 61,170 step.
- weight: 53,014 / 55,053 / 57,092 / 59,131 / 61,170 step 에 저장한다. `last.pt` 는 5,000 step 마다 쓰고, `--resume` 은 거기서 잇는다.
- data:
  - token 은 Stage 0 의 cache 를 memmap 으로 읽고 device 에서 표준화한다. PT 는 차원마다, PV 는 평균 token 의 통계로 한다.
  - clip 13 장의 시작은 raw 0–4 (episode 마다 다섯) 다. tier 4 의 clip 10 장은 raw 0–19 (스물) 에서 시작한다 (14절 5).
  - action 은 all9_train.h5 의 raw 6 차원이다. episode 는 (split, 이름) 으로 찾는다. 열마다 NaN 이 아닌 행의 평균과 표준편차 (torch, Bessel) 로 z-score 하고, raw 행 s + 5t … s + 5t + 4 를 "(n f) d → n (f d)" 로 이어 step t 의 30 차원으로 만든다. 마지막 step 은 NaN 이고 NaN 은 0 으로 바꾼다 (LC-fs 의 규칙).
  - loss 가 쓰는 action step (3 … T − 4) 의 NaN 수를 log 에 적는다 (`action_nan_in_loss_steps`). 0 이 아니면 학습을 멈춘다.
  - clip 은 `lh_common.split_clips(n, seed)` 로 학습과 검증으로 나누고, `lh_common.StepBatchSampler(train, batch, seed)` 로 뽑는다. 같은 seed 의 여섯 arm 은 같은 batch 를 같은 차례로 본다.
- `config.json` 에 적는 것: arm, seed, tier, recipe, 통계·cache index·code·`ham_flow.py`·`vit.py` 의 sha256, 함께 쓰는 weight 의 sha256, action 짝 확인의 결과, GPU, host.
- log 의 train 기록마다 host 의 MemAvailable 과 Shmem, 학습 process 와 DataLoader worker 의 RssShmem 합, GPU memory 최댓값을 적는다 (Engineer A9).
- loss 가 유한하지 않으면 `NONFINITE` 를 쓰고 멈춘다. loss step 의 action 에 NaN 이 있으면 `ACTION_NAN` 을 쓰고 멈춘다.

## bench 와 tier (9절)

- `bench`: PT-A 로 N step 을 돌려 세 속도를 잰다. (1) loader 를 쓴 실제 step/s, (2) GPU 에 둔 batch 하나로 반복한 step/s, (3) loader 만의 batch/s 다. GPU memory 의 최댓값과 61,170 step 의 예상 시간도 적는다. weight 는 버린다.
- `tier`: tier (batch 24 / 12 / 8, clip 13 장; batch 8, clip 10 장) 를 차례로 본다. GPU memory 최댓값 22 GiB 이하이고 예상 시간 24 시간 이하인 첫 tier 를 고른다. 맞는 tier 가 없으면 exit 3 이다.
- `combine`: 두 card 의 tier 가 다르면 번호가 큰 tier 를 두 card 에 쓴다. 한 card 라도 맞는 tier 가 없으면 아무것도 고르지 않고 exit 3 이다.

## 데이터 확인 (`lc6p_check_plan.py`, 덧붙임 3 의 허용 차)

- action 짝: 학습 목록의 모든 episode 와 step 에서 cache 의 action 을 raw 로 되돌린 값과 h5 의 raw action 을 견준다. 차원마다 최대 |차| ≤ 1e-4 × std 여야 한다. 한 frame 밀린 짝의 차는 모든 episode 에서 차원마다 그 허용 차의 100 배 이상이어야 한다.
  - 실제 all9_train.h5 에서 한 frame 밀린 차의 최대는 모든 episode, 모든 차원에서 0.01 × std (100 배 기준) 를 넘는다 (값 전에 data 의 꼴만 확인).
- batch 계획: 두 seed 의 처음 2,000 batch 와 마지막 200 batch 에서 loss 가 쓰는 step 의 action 에 NaN, inf 가 없다. prepare 의 NaN → 0 뒤에는 어디에도 없다.
- token: cache 전체에 NaN, inf 가 없다. 한 번 훑어 모든 batch 의 token 을 덮는다.

## 실행 (`run_stage1.sh`, card 마다 사슬 하나)

```bash
tmux new -d -s lc6p-s1-seed0 'CUDA_VISIBLE_DEVICES=1 bash $DINO_WORK/results/lc6_patch/run_stage1.sh 0 2>&1 | tee -a $DINO_WORK/runs/lc6_patch/stage1/run_seed0.log'
```

```bash
tmux new -d -s lc6p-s1-seed1 'CUDA_VISIBLE_DEVICES=0 bash $DINO_WORK/results/lc6_patch/run_stage1.sh 1 2>&1 | tee -a $DINO_WORK/runs/lc6_patch/stage1/run_seed1.log'
```

1. Stage 0 이 끝났는지 (`runs/lc6_patch/stage0/STAGE0_DONE`) 본다.
2. 그 card 에서 tier 를 고른다 (`stage1/tier_seed<S>.json`). 이때 card 에 다른 일이 없어야 한다. 속도가 tier 를 정하기 때문이다.
3. seed 0 의 사슬이 두 card 의 file 을 기다려 `stage1/tier.json` (combine) 과 `stage1/plan_check.json` 을 쓰고 `PLAN_OK` 를 남긴다. seed 1 의 사슬은 `PLAN_OK` 를 기다린다.
   - 맞는 tier 가 없으면 `TIER_NONE`, 확인이 실패하면 `PLAN_FAIL` 을 쓰고 두 사슬 모두 멈춘다. arm 은 시작하지 않는다.
4. 설계의 차례로 여섯 arm 을 학습한다: PV-A, PV-B, PV-C, PT-C, PT-A, PT-B. 출력은 `train_runs/lc6_patch/<kind><arm>_s<S>` 다.
   - loss 가 유한하지 않아 멈춘 run 은 `<출력>_try1` 로 옮기고 같은 설정으로 처음부터 한 번 더 학습한다. 또 멈추면 '학습 발산' 이고 다음 arm 으로 간다 (Engineer A7).
   - 두 경우 모두 `stage1/run_status_seed<S>.json` 에 LP-1 v2 의 꼴로 적는다 (`diverged`: arm, kind, seed, step, first_run_step; `first_run_stopped`: arm, kind, seed, step).
   - 그 밖의 실패 (loss step 의 NaN action 포함) 는 사슬을 멈춘다.
5. 여섯 arm 이 끝나거나 발산하면 `stage1/ARMS_DONE_seed<S>` 를 쓴다.

- 사슬을 다시 시작하면 끝난 단계는 건너뛰고, 멈춘 arm 은 `last.pt` 에서 잇는다.
- tier 는 arm 을 하나라도 시작한 뒤에는 바꾸지 않는다 (`tier.json` 은 덮어쓰지 않는다).

## 시험

```bash
CUDA_VISIBLE_DEVICES= python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python -I results/lc6_patch/tests/test_stage1.py
```

```bash
CUDA_VISIBLE_DEVICES= python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python -I results/lc6_patch/tests/test_run_stage1.py
```

- GPU 시험 (core 와 thread0 의 `ViTPredictor`, TF32 끔) 은 `CUDA_VISIBLE_DEVICES=<GPU>` 로 돌린다. 나머지는 CPU 에 고정되어 있다. 2026-11-30 에 GPU 1 에서 25/25, CPU 에서 24/24 (GPU 시험 건너뜀) 였다.
- leapfrog 시험은 float32 에서 손으로 쓴 식과 bit 로 같은지 본다. `SeparableHamiltonianFlow` 가 q, p, u 를 스스로 float32 로 바꾸기 때문에 float64 로는 돌릴 수 없다. 덧붙임 3 의 "float64 에서 상대 1e-12" 대신 이 시험을 쓴다 (Engineer 에게 알림).
- ∂k/∂p_i 는 다른 token 의 p 를 바꿔도 bit 로 같고, ∂²K/∂p_i∂p_j (i ≠ j) 는 0 이다. ∂H/∂q, ∂H/∂p 는 float64 유한 차분과 1e-6 안에서 같다.
- `test_run_stage1.py` 는 tier 단계 (1) 를 두 card 의 tier file 을 미리 두어 건너뛴다. `cmd_tier` 가 부르는 bench 는 `test_stage1.py` 가 본다.
- 가짜 cache 는 실제 h5 의 action 세 episode 와 난수 token 이다. 시험은 결과 값을 내거나 남기지 않는다.
