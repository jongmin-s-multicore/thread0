# K6 projector: code

설계는 `results/lab/design/20261203_k6_projector/design.md` (4425a6af, 12절까지) 다. Engineer 의 기준은 `results/lab/shared/engineer/20261203_k6_projector.md` 다. 2026-12-03 에 Coder 가 썼다. 통과한 K6 file (`results/lehami_phyworld/` 의 train_k6, eval_k6, k6_common, lh_common, report_lehami) 은 고치지 않고 부른다. Python 은 le-wm env (`le-wm/.venv/bin/python`) 다.

## File

| file | 하는 일 |
|---|---|
| `kp_models.py` | 다섯 arm 의 model. 처음 weight 를 K6 차례로 만든다 |
| `kp_train.py` | 학습. train_k6.main 을 그대로 실행하고, 그 안의 build_model, lehami_loss (SIGReg weight), write_json 만 이 process 에서 바꾼다 |
| `kp_eval.py` | 평가. eval_k6.main 을 그대로 실행하고 build_model 만 바꾼다. `eval_<tag>_kp.json` 을 더 쓴다 |
| `kp_part0.py` | Part 0 (CPU). 저장된 K6 mean-A, mean-B 의 R_q, s_p, c_p, n_p 와 H-lin |
| `kp_report.py` | 두 seed 의 report (10.2, 11, 12 절): S, class, d, τ, arm 의 상태, H-proj, H-learn, H-sig, H-lin-proj, V-ref, V-repro, V-frozen |
| `kp_chain.sh` | arm 하나, seed 하나의 차례: bench 200 step, 학습 (발산하면 한 번 다시), step 61,170 평가 |
| `tests/test_kp.py` | 시험 (CPU, 가짜 feature 또는 몇 step 만 학습한 model) |
| `tests/test_gpu_kp.py` | GPU 의 짧은 시험 (Hardware 가 실행) |

## Arm

모든 arm 은 K6 mean-B 의 recipe 를 바꾸지 않는다: input patchmean, zero action, AdamW lr 5e-5 와 wd 1e-3, warmup 611 step 뒤 cosine, 61,170 step, batch 32 × clip 14, grad clip 1.0, bf16 autocast, `lehami_loss`, quadratic T.

| arm | q | SIGReg |
|---|---|---|
| REF | K6 의 projector (384 → 2048 → 96, BatchNorm, 학습) | 0.25 |
| NP | 표준화한 token 평균 (384). projector 는 만든 뒤 Identity 로 바꾼다 | 0.25 (gradient 는 0) |
| NS | K6 의 projector (학습) | 0 |
| RP | K6 의 projector 를 처음 weight 로 고정. 학습 중에도 eval mode 라 BatchNorm 은 처음 running mean 0, var 1 을 쓴다 | 0.25 (gradient 는 0) |
| LP | 학습하는 선형 projector `nn.Linear(384, 96)` (bias 있음, 은닉층과 BatchNorm 없음) | 0.25 |

- 처음 weight 의 차례는 seed, ViT-tiny (만들고 버림), K6 의 projector, action encoder, predictor 다. 그래서 다섯 arm 의 action encoder 와 K6 의 action encoder 가 bit 같다. REF 는 K6 mean-B 전체와 bit 같다. REF, NS, RP 의 projector 는 K6 의 projector_init (seed 0 `2bb458e1`, seed 1 `5ef3adef`) 이다.
- LP 의 선형 층은 predictor 뒤에 만든다. 그래야 action encoder 가 다섯 arm 에서 같고 (12.5), LP 의 predictor 처음 weight 도 REF 와 같다.
- NP 의 predictor 는 latent 384 (phase 768) 이고 action_emb_dim 은 192 로 둔다 (12.5). NP 의 predictor 처음 weight 는 크기가 달라 REF 와 다르다.
- RP 의 projector parameter 는 optimizer 에 들어가지 않는다. model 의 `parameters()` 가 requires_grad 인 것만 내기 때문이다. 학습 시작 때 kp_train 이 이것을 id 로 보고 config.json 의 `optimizer_check` 에 적는다.

## 실행

GPU 1 (RTX 3090) 에서 arm 과 seed 마다 (10.1 절):

```bash
tmux new -d -s kp-REF0 'CUDA_VISIBLE_DEVICES=1 bash $DINO_WORK/results/k6_projector/kp_chain.sh REF 0 2>&1 | tee -a $DINO_WORK/runs/k6_projector/chain_REF0.log'
```

- 학습 folder 는 `train_runs/k6_projector/kp_<arm>_s<seed>/` 다. train_k6 의 file 에 더해 `kp_done.json` 이 있다. 여기에 weights file 마다 projector 의 sha256 과 유한 여부가 있고, RP 는 V-frozen (projector 가 step 0 과 bit 같음) 이 있다.
- 평가 folder 는 `runs/k6_projector/kp_<arm>_s<seed>/eval_step61170/` 이다.
- loss 가 유한하지 않아 멈추면 chain 이 folder 를 `<run>_div1` 로 옮기고 처음부터 한 번 다시 한다. 다시 멈추면 `DIVERGED` 를 쓴다. report 는 그 seed 를 S 실패, "학습 발산" 으로 센다 (11.3).
- Part 0 (CPU, GPU 를 쓰지 않음):

```bash
CUDA_VISIBLE_DEVICES= le-wm/.venv/bin/python -I results/k6_projector/kp_part0.py
```

- report (열 run 이 끝난 뒤, CPU):

```bash
CUDA_VISIBLE_DEVICES= le-wm/.venv/bin/python -I results/k6_projector/kp_report.py
```

출력은 `runs/k6_projector/part0/` 과 `runs/k6_projector/report/` 이고, 덮어쓰지 않는다. 화면에는 path 만 나온다.

## 정의

- S 는 `report_lehami.gate` 의 id_one_step 이다 (ID one step 평균 2.30–2.70, 기울기 ≥ 0.8). 값이 있는 video 의 수는 표에 적고 판정에는 쓰지 않는다 (11.2).
- d_s(X) 는 fast one step 의 video 값으로 X − REF 를 낸다. 구간은 `report_runs.boot` (10,000 번, seed 0, 95 %) 로 낸다. τ = max(0.3, 2 N_ref), N_ref = |REF s0 의 fast 평균 − REF s1 의 fast 평균| 이다.
- H-learn: RP 가 같으면 거짓이다. RP 가 나빠지고 NS 가 같으면 참 ("projector 의 학습이 몫이다") 이다. RP 와 NS 가 모두 나빠지면 가르지 못함이고 "RP 의 결과에 SIGReg 의 몫이 섞인다" 를 붙인다. 그 밖은 가르지 못함이다.
- V-repro 는 REF 의 학습과 평가가 저장된 K6 mean-B 와 같은 GPU 종류일 때만 읽는다. 0.02 는 fast 평균과 ID 평균의 차에 쓴다.
- Part 0 의 p 는 frame t 의 `p_causal_last(q[t−3 … t])` 다. 참 v_x 는 (x_t − x_(t−1)) × 10 이고, 공이 t 와 t − 1 에서 화면 안인 frame 만 쓴다. ridge 는 평가의 `Ridge(alphas=(1,))` (입력 표준화) 이고 fit 은 평가의 fit video 3,000 개의 frame 4–12 다. c_p 의 계수는 ridge 계수를 표준편차로 나눠 원래 p 공간으로 되돌린 것이다. q 와 p 는 CPU fp32 로 내며, 학습과 평가의 bf16 과 다르다 (한계 5).

## 시험

```bash
CUDA_VISIBLE_DEVICES= python3 results/lab/shared/coder/run_test_clean.py -- le-wm/.venv/bin/python -I results/k6_projector/tests/test_kp.py
```

CPU 시험은 12/12 가 지났다 (2026-12-03). GPU 의 길 (bf16 autocast, card 이름, GPU 에서의 V-frozen) 은 `tests/test_gpu_kp.py` 로 Hardware 가 GPU 1 에서 한 번 실행해 본다 (B9). 다섯 arm 을 20 step 씩 학습하고 NP, RP 를 평가한다. 화면에는 ok / FAIL 만 나온다.

```bash
CUDA_VISIBLE_DEVICES=1 python3 results/lab/shared/coder/run_test_clean.py -- le-wm/.venv/bin/python -I results/k6_projector/tests/test_gpu_kp.py
```
