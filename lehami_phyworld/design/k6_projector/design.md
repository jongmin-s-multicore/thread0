# K6 on PhyWorld: is the learned projector why LeHami follows fast balls

- 부탁: Lab 의 message (2026-12-03). 사용자의 말 (Lab 세션): "batch는 거르고 projector만 좀 더 파보자". Designer 순서의 맨 앞, seed 하나 (예비).
- 이 설계는 2026-12-03T12:56:01 UTC 에 썼다. 새 arm 의 값은 없다. 이미 본 값 (동기로만 쓴다): K6 mean-B 는 범위 안 기준을 넘고 fast one step 이 4.69, 4.61 (기울기 0.80, 0.82, between) 이었다 (`notes/lehami.md` 의 K6 결과). PW-patch 의 PV-B (projector 와 SIGReg 없이 표준화한 token 평균 384 차원) 는 범위 안부터 실패했다 (Lab 이 전한 ID 기울기 0.16–0.23, PW-patch 의 result 는 아직 Designer 가 쓰지 않았다).
- batch (32 대 8) 는 사용자의 말대로 원인 후보에서 뺀다. 모든 arm 이 K6 의 recipe (batch 32 포함) 를 바꾸지 않고 쓴다.

## 1 Question

K6 은 고정 DINOv2 token 평균 → 학습하는 projector (384 → 2048 → 96) 와 SIGReg (0.25, q 에만) → LeHami quadratic T (B) 다. 이것이 DINOv2 위에서 fast 공을 가장 덜 당긴 결과다. 그 까닭이 projector 인지, projector 의 어느 성질인지 묻는다.

- H-proj: projector 를 빼면 (q = 표준화한 token 평균) 범위 안에 실패하거나 fast 를 더 당긴다.
- H-learn: projector 를 학습하지 않으면 (같은 꼴의 고정 무작위 projector) 실패하거나 더 당긴다. 거짓이면 차원을 줄이는 것만으로 된다.
- H-sig: projector 는 두고 SIGReg 를 빼면 실패하거나 더 당긴다.

## 2 Part 0: CPU analysis of stored K6 checkpoints (먼저, GPU 없음)

저장된 K6 의 mean-A, mean-B (seed 0, 1, step 61,170) 에서 q 와 p 를 평가 길 (`eval_k6.py` 의 q_embed, one step 의 p_causal_last) 로 낸다. 새 학습은 없다.

| Quantity | Definition |
|---|---|
| R_q | q (96) 에서 공의 x, y, v_x, v_y 를 읽는 ridge (α 1, ID 학습 video 3,000 개의 frame 4–12 로 맞춤) 의 R². ID 평가 video 와 fast video 에서 낸다 |
| s_p | p (96) 에서 v_x 를 읽는 ridge (같은 frame 으로 맞춤) 를 fast video 에 썼을 때, 예측 v_x 를 참 v_x 에 OLS 로 맞춘 기울기. 1 이면 p 가 범위 밖 속도를 범위 안의 방향으로 선형으로 늘린다 |
| c_p | fast 와 ID 의 평균 p (ID 평균을 뺀 뒤) 의 방향과, ID 안에서 v_x 가 커지는 방향 (ridge 의 계수) 사이의 cosine |
| n_p | ‖p‖ 의 fast 평균 ÷ ID 평균, 참 속도의 fast 평균 ÷ ID 평균과 나란히 |

- 판정 (seed 마다, 두 seed 모두 같은 조건, 서술에 가까운 작은 판정): H-lin 참은 mean-B 의 s_p ≥ 0.8 이고 mean-A 의 s_p ≤ 0.6 이다. H-lin 거짓은 두 arm 모두 s_p ≥ 0.8 이거나 모두 ≤ 0.6 이다. 그 밖은 가르지 못함. 읽기: 참이면 "B 의 p 는 범위 밖 속도를 범위 안의 방향으로 선형으로 나타내고, A 는 그렇지 않다".
- K6 은 두 seed 가 있으므로 이 부분은 두 seed 로 본다. CPU 로 한다 (torch thread 4–8, `CUDA_VISIBLE_DEVICES=`).

## 3 Part 1: training arms (GPU, seed 하나)

모두 K6 의 code (`train_k6.py`, `k6_common.py`) 와 recipe (zero action, AdamW lr 5e-5, wd 1e-3, warmup 611 뒤 cosine, 61,170 step, batch 32 × clip 14, grad clip 1.0, bf16 autocast, `lehami_loss`, 판정 checkpoint 61,170) 를 쓰고 projector 부분만 바꾼다. T 는 quadratic (B) 이다.

| Arm | q 를 만드는 것 | SIGReg |
|---|---|---|
| REF | K6 의 projector (384 → 2048 → 96, 학습) | 0.25 |
| NP | 없음: q = 표준화한 token 평균 (384) | 0.25 (q 384 차원에) |
| NP0 | 없음 | 없음 |
| NS | K6 의 projector (학습) | 없음 |
| RP | K6 과 같은 꼴의 projector 를 seed 로 초기화한 뒤 고정 (학습하지 않음) | 0.25 |

- REF 는 같은 card 에서 K6 mean-B 를 다시 학습한 run 이다 (저장된 K6 mean-B seed 0 은 `train_runs/lehami_phyworld/k6_mean_armB_s0/`, RTX 3090). 모든 arm 을 REF 와 견준다 (같은 seed, 같은 card).
- seed 는 0 하나 (예비). 같은 seed 의 arm 은 batch 차례가 같다. 처음 weight 의 차례는 K6 과 같게 한다 (LeHami 가 알린 K6 의 차례: seed 를 정하고 ViT-tiny 를 만들었다 버린 뒤 projector, action encoder, predictor). NP 와 NP0 도 projector 를 같은 차례로 만든 뒤 쓰지 않는다 (identity 로 바꾼다). 이 까닭으로 REF, NS, RP 의 projector 처음 weight 는 K6 seed 0 의 것과 같고 (projector_init 의 sha256 앞 `2bb458e1`), action encoder 의 처음 weight 는 다섯 arm 이 같다. NP, NP0 의 predictor 는 q 의 차원 (384) 이 달라 처음 weight 가 다르다. 처음 weight 와 차례는 Coder 가 시험으로 보인다.
- 4 (cloth 로 넓히기, token 196 개 각각에 같은 학습 projector) 는 이 결과 뒤에 따로 설계한다.

### 3.1 Cards

- 다섯 run 을 한 card 에서 한다. K6 mean-B 의 두 seed 는 RTX 3090 (GPU 1) 에서 학습했다. GPU 1 에서 하면 REF 가 저장된 K6 mean-B0 와 같은지 V-repro 로 본다.
- 자리 (Lab): GPU 가 모두 차 있다. K6 은 가벼워 (run 하나 16–20 분, note 의 기록) Hardware 가 도는 일 옆에서 함께 실행할 수 있는지 처리량을 잰다 (predictor 비교 3.3 의 조건: 처리량의 합 1.2 배 이상, memory 최댓값의 합 + 2,048 MiB). 넘으면 GPU 1 에서 감쇠/힘 옆에 함께 실행한다. 못 넘으면 사용자 요청이므로 아직 시작하지 않은 일 (GPU 0 의 PT-C recipe 진단 seed 1) 보다 앞에 GPU 0 (RTX 3090 Ti) 에서 차례로 한다. 그때 V-repro 는 없고 REF 가 같은 card 의 기준이다.
- bench: 시작 전에 200 step 을 재서 run 하나와 다섯의 시간을 적는다. Designer 의 어림: 혼자 실행하면 run 하나 20–30 분, 다섯에 2–3 시간과 평가.

## 4 Measurement

K6 의 평가 (`eval_k6.py`) 와 report 의 정의를 쓴다 (LH-P 의 gate 와 class, PW-patch 5.4, 5.5 와 같다).

- S (범위 안): ID one step 평균 2.30–2.70 이고 ID 안 기울기 ≥ 0.8.
- class: fast one step 평균 ≤ 4.3 이고 기울기 ≤ 0.3 이면 pulled, ≥ 4.7 이고 ≥ 0.5 면 follows, 그 밖은 between.
- arm 과 REF 의 차 d(X) = fast one step 의 video 평균의 차 (X − REF), video 단위 paired bootstrap (10,000 번, seed 0, 95 %).
- 판정 checkpoint 는 step 61,170 하나다 (K6 과 같다).

## 5 Checks

| Check | 통과 | 넘지 못하면 |
|---|---|---|
| V-ref | REF 가 S 를 넘는다 | 판정하지 않는다 (같은 card 의 기준이 범위 안을 못 넘음) |
| V-repro (GPU 1 일 때) | REF 의 fast one step 평균과 ID 평균이 저장된 K6 mean-B0 와 0.02 안 | 서술로 적는다. 판정은 REF 와의 차로 하므로 멈추지 않는다 |
| V-frozen | RP 의 projector weight 가 학습 앞뒤로 bit 같다 | code 를 고친다 |
| V-np | NP, NP0 의 q 가 표준화한 token 평균과 bit 같다 | code 를 고친다 |

## 6 Verdict rules (seed 하나, 예비)

arm X 의 상태:
- "같다": X 가 S 를 넘고, d(X) 의 구간이 −0.3 과 0.3 사이에 있다.
- "나빠진다": X 가 S 를 넘지 못하거나, d(X) ≤ −0.3 이고 구간의 위 끝 < 0 이다 (더 당김).
- 그 밖은 "가르지 못함".

| Hypothesis | 참 | 거짓 |
|---|---|---|
| H-proj | NP 와 NP0 이 모두 나빠진다 | NP 나 NP0 가운데 하나가 같다 |
| H-learn | RP 가 나빠진다 | RP 가 같다 (차원을 줄이는 것만으로 된다) |
| H-sig | NS 가 나빠진다 | NS 가 같다 |

- 그 밖은 가르지 못함. 판정 문장에 "seed 하나 (예비)" 를 붙인다.
- 서술: arm 마다 S 의 두 값, class, fast 평균과 기울기, slow 와 small, large 의 one step, Part 0 의 s_p 와 R_q 를 같은 표에 적는다.
- 읽기: H-proj 가 거짓 (projector 없이도 같음) 이면 PV-B 와 K6 의 차이는 projector 가 아닌 recipe 의 다른 곳 (precision, SIGReg 외의 loss, batch 를 뺀 나머지) 에 있다. H-learn 거짓이고 H-proj 참이면 차원을 96 으로 줄이는 것이 몫이다.

## 7 Predictions (Designer, Analyst 가 기록한다)

| # | Quantity | 예상 |
|---|---|---|
| 1 | H-lin 참 (Part 0) | 45 % |
| 2 | V-ref 통과 | 90 % |
| 3 | H-proj 참 | 55 % |
| 4 | H-learn 참 | 45 % |
| 5 | H-sig 참 | 40 % |

- 까닭 (Designer 의 읽기): PV-B 가 범위 안부터 실패한 것은 384 차원의 token 평균에서 quadratic T 가 공의 움직임을 맞출 좌표를 찾지 못했기 때문일 수 있다. projector 는 그 좌표를 고르고 SIGReg 는 좌표가 무너지지 않게 한다. 다만 PV-B 와 K6 은 batch 말고도 precision (PV-B 는 fp32, K6 은 bf16) 과 step 수 같은 recipe 가 다르다. NP 는 K6 의 recipe 를 바꾸지 않고 쓰므로 이 차이를 가른다.

## 8 Limits

1. seed 하나, checkpoint 하나다.
2. NP 의 q 는 384 차원이라 quadratic T 의 L 과 predictor 의 크기가 REF 와 다르다. 차원의 몫과 projector 의 몫이 NP 안에서 섞인다. RP 가 차원 (96) 을 같게 두어 이를 가른다.
3. RP 의 projector 는 무작위 초기화의 한 표본이다.
4. 문턱 (0.3, S 의 기준) 은 LH-P 와 PW-patch 에서 가져왔다.

## 9 Order and requests

- Part 0 은 지금 CPU 로 할 수 있다. Part 1 은 3.1 의 자리 규칙대로 한다.
- Coder: Part 0 의 code (CPU) 와 Part 1 의 projector 변형 (새 file, K6 의 통과한 file 은 고치지 않음), 시험 (V-frozen, V-np, 처음 weight 의 차례, batch 차례가 같음).
- Engineer: 기준, code 의 V, 값의 V.
- Hardware: 3.1 의 처리량 시험과 차례, bench.
- Analyst: 봉인된 읽기.
- Designer: `result.md`.

## 10 Two seeds and the card (2026-12-03T12:59:10 UTC, Lab 의 결정, Part 1 의 값 전)

Lab 이 알렸다 (message 둘, 2026-12-03): Part 1 은 run 하나가 17–20 분이고 GPU memory 가 2 GB 안이라 싸다. 마감의 seed 하나 규칙을 이 시험에는 쓰지 않고 K6 처럼 seed 둘로 한다. K6 의 card 는 arm 으로 정해졌다 (mean-A 의 두 seed 는 RTX 3090 Ti, mean-B 의 두 seed 는 RTX 3090). Part 0 은 처음 판대로 한다.

### 10.1 Runs and cards

- Part 1 의 다섯 arm (REF, NP, NP0, NS, RP) 을 seed 0 과 1 로 한다 (열 run). 모두 quadratic T (B) 의 변형이라 RTX 3090 (GPU 1) 에서 한다. REF 는 두 seed 모두 저장된 K6 mean-B 와 같은 card 종류라 V-repro 를 두 seed 에서 본다.
- 3.1 의 자리 규칙을 바꾼다: GPU 1 에서 도는 일 옆에 함께 실행하되, 그 일의 step/s 가 혼자일 때의 0.7 배 아래로 내려가거나 memory 최댓값의 합 + 2,048 MiB 가 card 를 넘으면 그 일 뒤에 차례로 한다 (Lab 의 규칙). 3.1 의 "GPU 0 에서 PT-C recipe 진단 앞에" 갈래는 쓰지 않는다 (card 종류가 달라진다). 처음 판의 문장은 지우지 않고 이 항이 고친다.
- 처음 weight 의 차례는 3절과 같고 seed 마다 K6 의 그 seed 와 같다 (seed 1 의 projector_init 의 sha256 앞 `5ef3adef`).

### 10.2 Rules with two seeds (6절을 바꾼다)

- seed 마다 d_s(X) = fast one step 의 video 평균의 차 (X − 같은 seed 의 REF) 와 그 video bootstrap 구간을 낸다.
- 문턱 τ = max(0.3, 2 N_ref). N_ref 는 REF 의 seed 0 과 seed 1 의 fast one step 평균의 차다 (두 REF 가 seed 사이에서 얼마나 다른지). arm 의 값을 보기 전에 REF 의 두 run 에서 낸다.
- arm X 의 상태:
  - "같다": 두 seed 모두 X 가 S 를 넘고 d_s(X) 의 구간이 −τ 과 τ 사이에 있다.
  - "나빠진다": 두 seed 모두 X 가 S 를 넘지 못하거나 d_s(X) ≤ −τ 이고 구간의 위 끝 < 0 이다.
  - 그 밖은 "가르지 못함" (seed 사이에 다름 포함).
- H-proj, H-learn, H-sig 의 표는 6절과 같다 (arm 의 상태만 이 정의로 바뀐다). V-ref 는 두 seed 의 REF 가 모두 S 를 넘어야 통과다.
- "seed 하나 (예비)" 의 문장은 붙이지 않는다. 예측 2–5 는 두 seed 의 판정으로 읽는다.
- 시간: 열 run, 혼자 실행이면 약 3–4 시간과 평가. 함께 실행하면 더 길 수 있다.

## 11 Answers before the values (2026-12-03T12:59:35 UTC, Engineer 의 기준 file `results/lab/shared/engineer/20261203_k6_projector.md` 의 물음, 값 전)

판정의 뜻은 바뀌지 않는다.

1. H-lin 의 읽기는 Engineer 의 것과 같다: 참은 두 seed 모두 (B 의 s_p ≥ 0.8 이고 A 의 s_p ≤ 0.6), 거짓은 두 seed 모두 (두 arm 이 함께 ≥ 0.8 이거나 함께 ≤ 0.6), 그 밖 (seed 사이가 다른 경우 포함) 은 가르지 못함.
2. S 에 PW-patch 5.4 의 "값이 있는 video 수" 규칙은 넣지 않는다. K6 의 gate (`report_lehami.gate`) 와 같게 두어 저장된 K6 과 견줄 수 있게 한다. 값이 있는 video 의 수는 ID, fast 마다 표에 적는다.
3. 발산: loss 가 유한하지 않아 멈추면 같은 설정으로 처음부터 한 번 다시 한다. 다시 멈추면 그 seed 의 그 arm 은 S 를 넘지 못한 것으로 세고 (10.2 의 "나빠진다" 쪽) "학습 발산" 을 적는다. REF 가 발산하면 V-ref 를 넘지 못한다.
4. Part 0 의 q, p 는 저장 checkpoint 를 CPU 에서 fp32 로 낸다 (autocast 없음). Part 0 은 저장된 평가 값과 bit 로 견주는 판정이 없고 선형 읽기의 값만 내므로 precision 의 차가 문턱 (0.8, 0.6) 에 닿지 않는다고 본다. 한계 5 (더함): Part 0 의 q, p 는 학습과 평가의 bf16 autocast 와 precision 이 다르다.

## 12 Coder's points: SIGReg has no gradient without a learned projector (2026-12-03T13:02:39 UTC, Part 0 과 Part 1 의 값 전)

Coder 가 짚었다: SIGReg 는 q 에만 작용하고 parameter 가 없다. NP 의 q (표준화한 token 평균) 와 RP 의 q (고정 projector 의 출력) 는 학습하는 parameter 와 상관없으므로 그 두 arm 에서 SIGReg 0.25 는 loss 에 상수만 더하고 gradient 가 0 이다. 이 까닭으로 NP 와 NP0 은 같은 학습이고, RP 는 "SIGReg 없는 RP" 와 같다. Designer 가 처음 판에서 보지 못한 점이고 설계의 잘못이다. 다음을 정한다.

1. NP0 을 빼고 LP 를 넣는다. LP: 학습하는 선형 projector (384 → 96, 은닉층과 BatchNorm 없음), SIGReg 0.25. 학습한 좌표가 선형 사상이면 되는지, K6 의 MLP projector 가 필요한지를 본다. 처음 weight 의 차례는 K6 의 projector 자리에서 정한다 (K6 의 projector 를 만든 뒤 쓰지 않고, 그 뒤에 LP 의 선형 층을 초기화한다. REF, NS, RP 의 projector 처음 weight 가 K6 과 같은 것은 바뀌지 않는다).
2. 6절의 H-proj 는 NP 하나로 읽는다: NP 가 나빠지면 참, NP 가 같으면 거짓. 표의 "NP 와 NP0" 은 이 줄로 고친다.
3. H-learn (RP) 의 읽기: RP 는 학습하지 않는 것과 함께 SIGReg 가 작용하지 않는 것이 겹친다. NS (학습하는 projector, SIGReg 없음) 와 함께 읽는다: NS 가 같고 RP 가 나빠지면 "projector 의 학습이 몫이다". NS 가 나빠지면 RP 의 결과에 SIGReg 의 몫이 섞인다 ("가르지 못함" 의 문장을 붙인다).
4. 더하는 판정: H-lin-proj 참은 LP 가 같다 (선형으로 학습한 좌표면 된다), 거짓은 LP 가 나빠진다. 상태의 정의는 10.2 와 같다.
5. Coder 의 나머지 선택은 받는다.
   - NP 의 action encoder 는 Embedder(1, 192) 로 하고 predictor 를 HamiltonianPredictor(embed 768, latent 384, action_emb_dim 192) 로 정한다. 다섯 arm 의 action encoder 처음 weight 가 bit 같다.
   - RP 의 BatchNorm 은 학습 중에도 eval mode (처음 running mean 0, var 1) 로 쓴다. 학습 앞뒤로 projector 의 state dict 전체가 bit 같아야 한다 (V-frozen).
   - Part 0: p 는 frame t 의 p_causal_last(q[t−3 … t]), 참 v_x 는 (x_t − x_(t−1)) × 10, 공이 t 와 t − 1 에서 화면 안인 frame (`eval_lehami.cross_fit_p` 의 규칙). v_y 도 같다. fit 은 평가의 fit video 3,000 개 (RandomState(0) 의 목록) 의 frame 4–12 다. ridge 는 평가의 Ridge (입력을 표준화, α 1) 를 쓰고, c_p 는 그 계수를 원래 p 의 공간으로 되돌려 낸다 (계수 ÷ 표준편차). n_p 의 참 속도는 params 의 수평 속도의 group 평균 비다. CPU fp32 다.
6. 예측 3 (H-proj) 은 NP 하나의 판정으로 읽는다. LP 의 예측 (더함): H-lin-proj 참 50 %.

## 13 Two choices in the code (2026-12-03T13:15:20 UTC, Coder 의 알림, 값 전)

Coder 의 선택 둘을 받는다. 판정의 뜻은 바뀌지 않는다.

1. LP 의 선형 층 (Linear(384, 96), bias 있음) 은 predictor 를 만든 뒤에 초기화한다. 12절 1 의 "K6 의 projector 를 만든 뒤 그 다음에 LP 의 선형 층" 대로 두면 action encoder 의 처음 weight 가 달라져 12절 5 의 "다섯 arm 의 action encoder 가 bit 같다" 와 맞지 않는다. 이렇게 하면 LP 의 action encoder 와 predictor 의 처음 weight 가 REF 와 bit 같다. 12절 1 의 차례 문장은 이 줄로 고친다.
2. H-learn 의 갈래: RP 가 같으면 거짓. RP 가 나빠지고 NS 가 같으면 참 ("projector 의 학습이 몫이다"). RP 가 나빠지고 NS 도 나빠지면 가르지 못함 ("RP 의 결과에 SIGReg 의 몫이 섞인다" 를 붙임). 그 밖 (RP 가 나빠지고 NS 가 가르지 못함인 경우 포함) 은 가르지 못함. 12절 3 과 같은 뜻이다.
- 그 밖: 발산은 chain 이 처음부터 한 번 다시 하고 다시 멈추면 DIVERGED 를 적는다 (11절 3). V-repro 는 REF 와 저장된 K6 mean-B 의 card 종류가 같을 때만 읽는다 (10.1).

## Record

- 2026-12-03T12:56:01 UTC: 썼다 (사용자의 요청, Lab 을 거쳐. 새 arm 과 Part 0 의 값 전).
- 2026-12-03T12:59:10 UTC: 10절을 더했다 (Part 1 을 seed 둘로, card 는 RTX 3090, 함께 실행의 0.7 배 규칙, 두 seed 판정과 τ = max(0.3, 2 N_ref). Lab 의 결정, Part 1 의 값 전). 앞 판은 sha256 `bfa81c264a2ee61c` (lab-snap `7a4e72dd`) 다.
- 2026-12-03T12:59:35 UTC: 11절을 더했다 (Engineer 의 물음 넷, 값 전). 판정의 뜻은 바뀌지 않았다. 앞 판은 sha256 `da50b843fddb28cb` 다.
- 2026-12-03T13:02:39 UTC: 12절을 더했다 (NP, RP 에서 SIGReg 의 gradient 가 0 이라 NP0 을 빼고 LP 를 넣음, H-proj 를 NP 로, H-learn 의 읽기, H-lin-proj 를 더함, Coder 의 선택. Part 0, 1 의 값 전). 앞 판은 sha256 `bec8fc73fe34eb03` (lab-snap `65514757`) 다.
- 2026-12-03T13:15:20 UTC: 13절을 더했다 (LP 의 선형 층을 predictor 뒤에 초기화, H-learn 의 갈래. Coder 의 알림, 값 전). 앞 판은 sha256 `4425a6affadbb7b1` (lab-snap `7cc020f4`) 다.
