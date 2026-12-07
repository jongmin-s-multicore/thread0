# Why PT-C pulled the small cloth less: rollout loss or momentum input

- 부탁: Lab 의 message (2026-12-02, LeHami note '## LC6-patch 결과' 를 근거로, 순서 (2)). 이 설계는 2026-12-02T23:32:45 UTC 에 썼다. 새 arm 의 값은 없다.
- 이미 본 값 (동기로만 쓴다, Lab 의 말): LC6-patch result.md (`../20261130_lc6_patch/result.md`, 5221d749) 4절 3 에서 PT-C 는 0.10 배 u_edge 0.237 (kept), 같은 도구의 DINO-WM all9-lr 은 0.456 (partial) 이었다. 이 값은 그 설계에서 판정이 아닌 서술이었다. 아래 가설과 문턱은 이 값을 본 뒤에 정했고, 판정은 새 run 의 값으로만 한다. PT-C 의 저장된 값은 새 비교의 한쪽으로 다시 쓴다 (8절 한계 1).

## 1 Question

PT-C 와 all9-lr 사이에는 여러 차이가 있다: 자기 출력 7 step 의 rollout loss, anchor 넷에서 낸 운동량 p 의 입력, token 의 표준화, 학습 길이와 lr, batch, precision. 이 설계는 앞의 둘을 하나씩 바꿔 작은 천을 덜 당긴 몫이 어디에 있는지 묻는다.

- H-loss: 같은 network 와 입력 ((q, p)) 에서 자기 출력 7 step 의 rollout loss 가 teacher forcing 보다 0.10 배 크기를 덜 당긴다.
- H-p: teacher forcing 에서 (q, p) 입력이 q 만의 입력보다 0.10 배 크기를 덜 당긴다.

## 2 Arms

모두 PT-C 의 code (`results/lc6_patch/lc6p_models.py` 의 FreePredictor 와 같은 core, `lc6p_train.py` 의 recipe) 에서 하나만 바꾼다.

| Arm | 입력 | Loss | 새 학습 |
|---|---|---|---|
| PT-C (있음) | [q_i, p_i, e(u)], p 는 anchor 넷의 causal SG | 자기 출력 7 step (frame 4–10), q 와 p 의 항 (`lehami_loss`, λ_p 1) | 없음. LC6-patch 의 열 개를 쓴다 |
| R-TF | 같다 | teacher forcing: frame k = 4–10 마다 실제 frame 의 (q, p) (p 는 실제 frame k − 4 … k − 1 의 causal SG) 를 넣어 frame k 의 (q, p) 를 맞춘다. 항과 무게는 PT-C 와 같다 | seed 0, 1 |
| R-TF-q | [q_i, e(u)] (p 없음, 실제 frame k − 1 하나) | teacher forcing, q 의 MSE 만 | seed 0, 1 |

- R-TF-q 의 network 는 PT-C 의 core 와 같고 입력 Linear 이 (384 + 10) → 394, 출력 Linear 이 394 → 384 (Δq) 다. q' = q + Δq.
- 같은 seed 의 R-TF, R-TF-q 는 PT-C 와 batch 차례가 같고 공통 부분 (action embed, core) 의 처음 weight 가 같다 (LC6-patch 3.5 와 같은 방법).
- recipe 의 나머지 (data, action, lr 5e-5 와 warmup 611 뒤 cosine, 61,170 step, checkpoint 다섯, batch 8 (LC6-patch 의 tier 3), clip 13, fp32, token 표준화) 는 PT-C 와 같다.

## 3 Cards (card 종류 규칙)

- seed s 의 새 arm 은 PT-C seed s 와 같은 종류의 card 에서 학습하고 평가한다: seed 0 은 RTX 3090 (GPU 1), seed 1 은 RTX 3090 Ti (GPU 0). PT-C 와 seed 안에서 견주기 때문이다.
- GPU 0 이 2026-12-03 11:30 UTC 무렵 비면 seed 1 의 R-TF, R-TF-q 를 먼저 한다. seed 0 은 GPU 1 이 predictor 비교 seed 1 뒤에 비면 한다. RTX 3060 (two lab RTX 3060 hosts) 과 Colab L4 는 쓰지 않는다 (쓰려면 PT-C 를 그 card 에서 다시 학습해야 한다).
- 한 card 에서 arm 둘을 함께 실행하는 조건은 predictor 비교 설계 3.3 과 같다 (처리량의 합 1.2 배 이상, memory 최댓값의 합 + 2,048 MiB 가 card 안).
- 시간 규칙: arm 하나의 bench 로 학습 시간이 24 시간을 넘으면 Lab 에 알리고 시작하지 않는다 (batch 를 바꾸지 않는다. PT-C 와 같아야 한다).

## 4 Measurement

LC6-patch 의 5절과 같다: 함께 쓰는 decoder 쌍, step 4–12, G1–G3 (5.4), 0.10 배 u_edge 와 4.2 배 u_rel (5.5, measure.md 4절). rollout 의 시작은 PT-C 와 같게 실제 frame 0–3 이다 (R-TF-q 는 실제 frame 3 하나에서 시작한다).

- seed 값: 그 seed 의 run-checkpoint 다섯의 점 값의 평균. N: 견주는 두 arm 의 seed 0 과 seed 1 의 seed 값 차 가운데 큰 값 (고정 token 설계 10절).
- 평가 code 는 LC6-patch 의 `lc6p_eval.py` 를 고치지 않고 부르고, R-TF-q 의 입력만 다르게 받는 새 판을 쓴다 (통과한 file 은 고치지 않는다).

## 5 Verdict rules

| Hypothesis | 읽는 조건 | 참 | 거짓 |
|---|---|---|---|
| H-loss | R-TF 와 PT-C 가 모두 gate 를 넘는다 (n = 10) | D_loss = u_edge(R-TF) − u_edge(PT-C) (0.10 배, seed 값) 가 두 seed 모두 max(0.15, 2N) 이상 | D_loss 가 두 seed 모두 0.05 미만 (음수 포함) |
| H-p | R-TF-q 와 R-TF 가 모두 gate 를 넘는다 | D_p = u_edge(R-TF-q) − u_edge(R-TF) 가 두 seed 모두 max(0.15, 2N) 이상 | D_p 가 두 seed 모두 0.05 미만 |

- 그 밖은 "가를 수 없음" 이다. 읽는 조건을 넘지 못하면 "읽지 않음" 과 넘지 못한 arm 을 적는다.
- D 가 두 seed 모두 −max(0.15, 2N) 이하면 반대 방향의 문장을 붙인다 (H-loss: "teacher forcing 이 더 적게 당긴다", H-p: "q 만의 입력이 더 적게 당긴다").
- 큰 쪽 (4.2 배 u_rel) 은 같은 식으로 내고 서술로 적는다. 앞의 값에서 두 행 모두 kept 였기 때문이다.
- 서술: arm 마다 0.10 배와 4.2 배의 class, all9-lr (같은 도구) 의 class 를 나란히 적는다. R-TF-q 가 all9-lr 의 class (partial) 와 같은지 적는다 (recipe 의 나머지 차이: 표준화, 학습 길이, lr, batch, precision).

## 6 Predictions (Designer, Analyst 가 기록한다)

| # | Quantity | 예상 |
|---|---|---|
| 1 | R-TF 가 gate 를 넘는다 | 85 % |
| 2 | R-TF-q 가 gate 를 넘는다 | 80 % |
| 3 | H-loss | 참 40 %, 거짓 35 %, 가를 수 없음 25 % |
| 4 | H-p | 참 25 %, 거짓 40 %, 가를 수 없음 35 % |
| 5 | R-TF-q 의 0.10 배 class 가 partial (all9-lr 과 같음) | 40 % |

- 까닭 (Designer 의 읽기): 자기 출력 loss 는 rollout 에서 크기가 바뀌는 것을 벌하므로 작은 천을 지키는 쪽으로 학습할 수 있다. p 는 anchor 넷의 실제 움직임을 나타내 한 step 의 변화를 정하지만, 크기 자체를 지키는 정보는 q 에 있다고 본다.

## 7 Stages and order

| Stage | 무엇 | 어디 |
|---|---|---|
| 0 | code (R-TF, R-TF-q 의 loss 와 입력, 평가의 새 판), 시험 | – |
| 1 | seed 1: bench, R-TF, R-TF-q 학습과 평가 | GPU 0 (RTX 3090 Ti), 2026-12-03 11:30 UTC 무렵부터 |
| 2 | seed 0: 같은 일 | GPU 1 (RTX 3090), predictor 비교 seed 1 뒤 |
| 3 | report, Engineer 의 V, Analyst 의 봉인, result.md | – |

- Designer 의 어림: LC6-patch 의 PT-C 와 같은 recipe 라 run 하나의 시간은 PT-C 와 비슷하다 (teacher forcing 은 자기 출력의 backward 가 없어 짧을 수 있다). bench 로 정한다. 0 CU.

## 8 Limits

1. PT-C 의 열 개는 LC6-patch 의 학습을 다시 쓴다. 같은 code 와 card 종류이지만 다른 날의 run 이다.
2. 가설과 문턱은 PT-C 와 all9-lr 의 0.10 배 값을 본 뒤에 정했다. 판정은 새 arm 의 값으로 한다. H-loss 의 한쪽 (PT-C) 은 이미 본 값이다.
3. teacher forcing 의 p 는 실제 frame 넷으로 낸 값이라 rollout 의 p 와 출처가 다르다.
4. seed 는 둘이다. all9-lr 과의 차이 가운데 표준화, 학습 길이, lr, batch, precision 은 이 설계가 가르지 않는다.

## 9 Requests

- Coder: code 와 시험 (R-TF 의 loss 가 PT-C 의 loss 와 입력만 다름, R-TF-q 의 입력, 처음 weight 와 batch 차례가 PT-C 와 같음).
- Engineer: 기준, code 의 V, 값의 V.
- Hardware: 3절의 card 와 차례.
- Analyst: 봉인된 읽기.
- Designer: `result.md`.

## 10 Answers before the values (2026-12-02T23:35:23 UTC, Engineer 의 기준 file `results/lab/shared/engineer/20261202_ptc_recipe_split.md` (768e6535) 의 물음, code 와 값 전)

판정, 문턱, 예측은 바뀌지 않는다.

1. p 의 target: PT-C 의 `lehami_loss` 는 frame k 의 p 를 실제 frame 의 q 열에서 낸 `p_interp_series` (LC6-patch 3.5 의 "p 의 참조") 로 맞춘다. rollout 의 p 가 아니다. R-TF 도 같은 target 을 쓴다. 다른 것은 각 step 의 입력 (자기 출력 대 실제 frame 의 (q, p)) 하나다. 이를 보이는 시험: 같은 weight 와 batch 에서 frame 4 (실제 anchor 0–3 에서 나온 첫 step) 의 loss 항이 R-TF 와 PT-C 에서 bit 같고, frame 5 부터는 입력만 다르다.
2. 발산과 멈춤의 규칙은 LC6-patch 와 같다: loss 가 유한하지 않아 멈추면 같은 설정으로 처음부터 한 번 다시 하고, 다시 멈추면 "학습 발산" (그 다섯은 gate 를 넘지 못함). Hardware 의 memory guard 가 멈춘 것은 발산이 아니며 code 가 지원하면 마지막 checkpoint (last.pt) 에서 다시 시작한다 (LC6-patch 15절).
3. 맞다. R-TF-q 의 E1 도 PT 와 같은 표준화한 token 196 개의 공간에서 낸다 (z1 과 copy 의 정의가 같다).
4. 맞다. PT-C 의 열 개는 LC6-patch 의 평가 file (Engineer 의 V 를 넘은 값) 을 다시 내지 않고 쓴다.

## 11 One seed (2026-12-03T05:28:06 UTC, 사용자의 마감과 Lab 의 결정, 새 arm 의 값 전)

Lab 이 알렸다 (message, 2026-12-03): 사용자가 "seed 여러개 안돌리면 안되나? 다음주 마감이야" 라고 했고, Lab 이 남은 GPU 실험을 seed 하나로 줄였다. 3절의 card 짝 규칙 (새 arm 은 PT-C 의 seed 와 같은 card 종류) 때문에 GPU 0 (RTX 3090 Ti) 에서 seed 1 만 실행한다. seed 0 (GPU 1) 은 실행하지 않는다. 새 arm 의 값은 없다.

- 견주는 PT-C 는 seed 1 의 run-checkpoint 다섯이다 (LC6-patch 의 평가 file).
- 읽는 조건: 견주는 두 arm 이 모두 다섯 run-checkpoint 에서 gate 를 넘는다 (n = 5).
- H-loss: D_loss,1 = u_edge(R-TF) − u_edge(PT-C) (seed 1 의 seed 값) ≥ max(0.15, 2 N_u) 면 참, D_loss,1 < 0.05 면 거짓. H-p: D_p,1 = u_edge(R-TF-q) − u_edge(R-TF) 에 같은 문턱. D ≤ −max(0.15, 2 N_u) 면 5절의 반대 방향 문장을 붙인다.
- N_u 는 같은 도구와 data 로 두 seed 를 잰 행에서 가져온다: LC6-patch 의 PT-C 와 DINO-WM all9-lr (함께 쓰는 decoder, step 4–12) 의 0.10 배 u_edge seed 값의 seed 0 과 seed 1 사이 차 가운데 큰 값. 새 arm 의 값 전에 Coder 가 저장 값에서 낸다. predictor 비교 설계 21.2 의 N_u 와 같은 값이다.
- 판정 문장에 "seed 하나 (예비)" 를 붙인다. 나중에 seed 0 을 실행하면 5절의 두 seed 규칙으로 다시 판정한다.
- 한계 5 (더함): seed 하나다. N_u 는 다른 run 에서 가져온 값이다.
- 판정 code (split_mark) 는 두 seed 를 가정하므로 Coder 가 새 판을 쓴다.

## 12 Seeds of the all9-lr row in N_u (2026-12-03T05:34:15 UTC, Analyst 의 지적, 새 arm 의 값 전)

- 고침: 11절은 N_u 의 DINO-WM all9-lr 행을 "seed 0 과 seed 1 사이" 라고 적었다. 그 행의 seed 는 1 과 2 다. N_u 는 PT-C 의 seed 0 과 1 사이 차와 all9-lr 의 seed 1 과 2 사이 차 가운데 큰 값이다 (predictor 비교 설계 23절과 같다). 판정의 뜻은 바뀌지 않는다.

## 13 Second seed on Colab (2026-12-03T15:41:15 UTC, 사용자의 말과 Lab 의 결정, 이 seed 의 값 전)

Lab 이 알렸다 (message, 2026-12-03): 사용자가 Colab CU 를 2026-12-15 까지 쓰자고 했다 ("g4, l4, a100 위주로 잡을 수 있으면 무조건 잡고 실험 돌려", 15:35 UTC). seed 하나 규칙으로 건너뛴 두 번째 seed 를 Colab 에서 한다. 이 seed 의 값은 없다. 한 seed 의 예비 판정은 남긴다.

### 13.1 Card and environment (공통 규칙)

- 이 seed 의 모든 arm 은 Colab 의 card 종류 하나 (G4, A100, L4 가운데 잡힌 것) 와 환경 하나에서 학습하고 평가한다. G4 는 torch 2.7.1 (CUDA 12.8) 이고 이 machine 은 torch 2.3.0 이다. 쓴 card, torch 판, VM 을 기록하고 판정 문장에 seed 마다 적는다 (예: "seed 0: RTX 3090, torch 2.3.0; seed 1: G4, torch 2.7.1").
- precision 은 fp32 이고 TF32 와 autocast 는 끈다 (이 machine 과 같다). batch, step 수, lr 은 바꾸지 않는다.
- token: VM 에서 HF 의 data 로 다시 낸다. 표준화 통계 (`token_stats.npz`) 와 함께 쓰는 decoder 쌍, counts 는 이 machine 의 file 을 올려 쓴다 (다시 맞추지 않는다).
- V-token: LC6-patch 의 V-cache 표본 (1,170 frame) 을 VM 에서 다시 내 이 machine 의 cache 와 견준다. 다른 칸의 비와 가장 큰 차를 적는다. 가장 큰 차가 0.05 이하면 통과다 (PW-patch 의 card 사이 차는 0.016 이었다). 넘으면 멈추고 Lab 에 알린다.
- V-env: 이 machine 에서 이미 평가한 checkpoint 하나 (LC6-patch 의 PT-C seed 1 e30) 를 VM 의 token, decoder, 평가 code 로 다시 평가한다. 아홉 크기의 e 와 E1 이 저장 값과 0.01 안이고 0.10 배 u_edge 가 0.02 안이면 통과다. 넘지 못하면 이 seed 의 값은 서술로만 적고 두 seed 판정에 쓰지 않는다.
- 견주는 기준 arm 이 이 machine 의 다른 card 에서 학습됐으면 같은 VM 에서 같은 seed 로 다시 학습해 짝을 맞춘다 (PT-C seed 0 은 이 machine 의 RTX 3090 에서 학습했으므로 VM 에서 PT-C seed 0 을 다시 학습한다). 다시 학습한 기준 arm 과 이 machine 의 같은 arm 의 값 (gate 의 수, seed 값) 을 나란히 적는다 (card 와 환경의 몫을 보는 서술).

### 13.2 Runs and verdict

- seed 0: PT-C, R-TF, R-TF-q 를 한 VM 에서 한다 (run 셋). 3절의 "seed 0 은 RTX 3090" 은 이 seed 에서 이 절로 바뀐다.
- 두 seed 가 모이면 5절의 두 seed 규칙으로 판정한다. seed 0 의 D 는 VM 의 PT-C seed 0 과 견주고, seed 1 의 D 는 이 machine 의 PT-C seed 1 과 견준다. N 은 5절의 정의 (견주는 두 arm 의 seed 사이 차 가운데 큰 값) 이고 card 의 몫이 들어가 문턱이 커진다. 11절의 빌린 N_u 는 한 seed 예비 판정에만 쓴다.
- VF seed 0 이 같은 card 종류와 환경에서 되면 PT-C seed 0 의 다시 학습은 한 번으로 두 설계가 함께 쓴다.
- 한계 6 (더함): 두 seed 는 card 와 torch 판이 다르다.

## 14 Third seed on a Colab L4 (2026-12-03T20:56:56 UTC, Lab 의 부탁, seed 2 의 값 전)

Lab 이 부탁했다 (message, 2026-12-03): Colab L4 하나가 비므로 seed 2 를 더한다. seed 2 의 run 은 시작 전이다. seed 0 (Colab A100, Lab 의 말) 과 seed 1 (이 machine 의 RTX 3090 Ti) 의 새 arm 값은 Designer 가 열지 않았다.

### 14.1 Runs

- seed 2: PT-C, R-TF, R-TF-q 를 같은 L4 VM 에서 학습하고 평가한다 (run 셋). PT-C seed 2 는 LC6-patch 에 없던 seed 라 `lc6p_train.py` 의 recipe 에서 seed 만 바꿔 새로 학습한다. 3절의 "Colab L4 는 쓰지 않는다" 는 PT-C 를 그 card 에서 학습한다는 조건이 맞아 이 seed 에서 풀린다.
- 13.1 의 공통 규칙을 L4 에 적용한다: card 종류 하나와 환경 하나, fp32, TF32 와 autocast 끔, batch 8, 61,170 step, lr 은 같다. V-token 과 V-env (이 machine 의 PT-C seed 1 e30 을 VM 에서 다시 평가) 의 문턱도 같다. torch 판을 기록한다.
- 같은 seed 안의 규칙은 2절과 같다: R-TF, R-TF-q 는 PT-C seed 2 와 batch 차례가 같고 공통 부분의 처음 weight 가 같다. 이 시험 (LC6-patch 3.5 의 방법) 을 seed 2 로도 본다.
- 세 run 을 한 card 에서 함께 실행할지는 3절의 조건 (처리량의 합 1.2 배 이상, memory 최댓값의 합 + 2,048 MiB 가 card 안) 으로 Hardware 가 정한다. 함께 실행하면 셋을 같은 때에 시작한다.
- session 이 회수되면 같은 card 종류 (L4) 와 같은 torch 판의 새 session 에서 last.pt 로 다시 시작한다. 다른 card 종류로 옮기지 않는다. 옮겨야 하면 세 run 을 모두 그 card 에서 처음부터 다시 한다.
- 발산과 멈춤의 규칙은 10절 2 와 같다.

### 14.2 Verdict with three seeds

seed s 의 D_s 는 그 seed 의 card 에서 학습한 두 arm 의 seed 값 차다. 견주는 PT-C 는 seed 0 이 A100 VM 의 PT-C, seed 1 이 이 machine 의 PT-C, seed 2 가 L4 VM 의 PT-C 다.

- 읽는 seed: 견주는 두 arm 이 모두 그 seed 의 run-checkpoint 다섯에서 gate 를 넘은 seed. Colab 의 seed 는 V-token 과 V-env 도 넘어야 한다.
- N (세 seed): arm 마다 세 seed 값에서 짝 셋의 차 (절댓값) 를 내고 평균한다. 이 값은 (가장 큰 값 − 가장 작은 값) × 2/3 과 같다. N 은 견주는 두 arm 의 값 가운데 큰 쪽이다. 5절의 N 은 짝 하나의 차였다. 짝 셋의 평균은 같은 양을 세 짝에서 낸 값이라 문턱의 눈금이 5절과 같다. τ = max(0.15, 2N).

| 판정 (읽는 seed 가 셋) | 조건 |
|---|---|
| 참 | D_s ≥ τ 인 seed 가 둘 이상이고 D_s < 0.05 인 seed 가 없다 |
| 거짓 | D_s < 0.05 인 seed 가 둘 이상이고 D_s ≥ τ 인 seed 가 없다 |
| 가를 수 없음 | 그 밖 |

- 이 규칙을 H-loss (D_loss) 와 H-p (D_p) 에 따로 쓴다.
- 반대 방향의 문장 (5절) 은 D_s ≤ −τ 인 seed 가 둘 이상이고 D_s > −0.05 인 seed 가 없을 때 붙인다.
- 까닭: 세 seed 가 모두 같아야 한다고 하면 card 가 다른 seed 하나의 흔들림으로 판정이 없어진다. 둘만 세면 남은 seed 가 반대쪽을 가리켜도 참이 된다. 둘 이상이 문턱을 넘고 남은 seed 가 반대쪽 문턱 안에 없을 때만 판정한다.
- 읽는 seed 가 둘이면 5절의 두 seed 규칙을 그 두 seed 에 쓴다 (N 은 그 두 seed 사이의 차). 읽지 않은 seed 와 까닭을 적는다. 읽는 seed 가 하나면 11절의 규칙 (빌린 N_u) 을 그 seed 에 쓰고 "seed 하나 (예비)" 를 붙인다.
- 판정의 차례: 한 seed 예비 판정 (11절), 두 seed 판정 (13.2), 세 seed 판정을 나온 차례대로 result.md 에 남긴다. 세 seed 판정이 나오면 이 판정이 설계의 판정이다. seed 2 가 2026-12-15 까지 끝나지 않으면 두 seed 판정이 설계의 판정이다.
- 판정 문장에 seed 마다 card 와 torch 판을 적고 이 문장을 붙인다: "seed 0 은 Colab A100, seed 1 은 이 machine 의 RTX 3090 Ti, seed 2 는 Colab L4 에서 했다. 세 seed 의 card 가 모두 다르다."
- 서술: seed 마다 D_loss, D_p, arm 마다 0.10 배와 4.2 배의 class 를 한 표에 적는다. PT-C 의 seed 값 셋과 LC6-patch 의 PT-C seed 0 (RTX 3090) 값을 나란히 적는다. 4.2 배 u_rel 의 D 는 같은 식으로 내고 서술로 적는다.

### 14.3 Predictions and limits

- 예측 (Designer, Analyst 가 기록한다): PT-C seed 2 가 다섯 모두 gate 를 넘는다 90 %. L4 가 V-token 과 V-env 를 넘는다 85 %. 6절의 예측은 바뀌지 않는다.
- 한계 7 (더함): 세 seed 는 card 가 모두 다르다. D_s 는 한 card 안의 차이지만 N 에는 card 의 몫이 들어가 문턱이 커질 수 있다. 세 seed 규칙은 PT-C 의 seed 0, 1 값을 본 뒤, 새 arm 의 값을 열기 전에 정했다.
- 판정 code (split_mark 와 report) 의 세 seed 판은 Coder 가 쓰고 Engineer 가 가짜 값으로 본다. Analyst 는 봉인된 읽기에 세 seed 판을 더한다.

## 15 Answers before the values (2026-12-03T20:59:47 UTC, Engineer 의 물음 셋, seed 2 의 값 전)

판정의 규칙과 문턱은 바뀌지 않는다.

1. 맞다. 14.2 의 거짓과 0.05 는 부호가 있는 D_s 로 센다 (5절의 "음수 포함"). D_s ≤ −τ 인 seed 도 "D_s < 0.05" 인 seed 에 넣어 센다. 반대 방향의 문장은 D_s ≤ −τ 인 seed 가 둘 이상이고 D_s > −0.05 인 seed 가 없을 때 붙인다.
2. 맞다. 읽는 seed 와 N 은 가설마다 따로 낸다. H-loss 는 R-TF 와 PT-C, H-p 는 R-TF-q 와 R-TF 로 낸다. 한 seed 가 H-loss 에서는 읽히고 H-p 에서는 읽히지 않을 수 있다.
3. 맞다. 설계의 판정은 2026-12-15 까지 끝났고 읽는 seed 를 모두 써서 낸다. 그런 seed 가 셋이면 14.2, 둘이면 5절의 두 seed 규칙 (어느 두 seed 든, seed 1 과 seed 2 도 포함), 하나면 11절의 규칙이다. 14.2 의 "seed 2 가 끝나지 않으면" 은 이 규칙의 한 경우다. 끝나지 않았거나 읽지 않은 seed 와 까닭을 판정 문장에 적는다.

## 16 Seed 2 is evaluated on this machine (2026-12-05T18:50:26 UTC, Lab 의 결정과 Engineer 의 제안, seed 2 의 판정 값 전)

seed 2 의 세 arm (PT-C, R-TF, R-TF-q) 은 Colab L4 에서 학습이 끝났다. R-TF-q 의 평가 다섯을 받기 전에 L4 VM 이 없어졌다 (2026-12-05 18:45 UTC 무렵, Lab 의 말). 사용자가 Colab 을 쓰지 않기로 해서 (2026-12-05) L4 에서 다시 평가하지 않는다. Lab 이 seed 2 를 이 machine 의 GPU 1 (RTX 3090) 에서 평가하기로 정했다. 14.1 의 "같은 L4 VM 에서 학습하고 평가한다" 는 seed 2 에서 학습에만 맞는다. GPU 1 의 평가 값은 아직 없다. seed 0, 1, 2 의 report 값은 Designer 가 열지 않았다.

### 16.1 Which files enter the verdict

- seed 2 의 판정에 쓰는 arm 은 셋이다. H-loss 는 R-TF s2 와 PT-C s2, H-p 는 R-TF-q s2 와 R-TF s2 로 낸다.
- 세 arm 의 checkpoint 열다섯 (arm 마다 epoch 26–30) 을 모두 GPU 1 에서 평가한다. 판정, gate 의 수, seed 값, N 에는 GPU 1 의 평가 file 만 쓴다. 한 seed 안에서 견주는 arm 을 서로 다른 card 로 평가하지 않는다.
- L4 에서 낸 평가 file 은 열 개가 있다 (PT-C s2 다섯: Engineer 의 2026-12-04T13:58:38Z 확인, R-TF s2 다섯: 2026-12-04T20:16:23Z 확인). 이 열 개는 판정에 쓰지 않고 V-env 와 서술에 쓴다 (16.3, 16.4).
- 평가의 설정은 VM 의 평가 job 과 같다: PT-C 는 `lc6p_eval.py`, R-TF 와 R-TF-q 는 split 의 평가 code (모두 통과한 판) 를 고치지 않고 같은 인자로 실행한다. 평가 token, 표준화 통계, 함께 쓰는 decoder 쌍은 이 machine 의 LC6-patch file 이다 (L4 VM 의 V-token 이 견준 기준 file).

### 16.2 Checks before the evaluation

| Check | 통과 | 넘지 못하면 |
|---|---|---|
| V-ckpt | 옮긴 checkpoint 열다섯의 sha256 이 VM 쪽 기록 (log, 받은 평가 file 의 meta 에 있는 weights sha, Hugging Face 의 file) 과 같다. PT-C s2 와 R-TF s2 는 L4 평가 file 의 meta 가 그 기록이다 | 다시 받을 곳이 없으면 그 checkpoint 는 평가하지 않는다. 그 arm 은 다섯이 모이지 않아 gate 를 넘지 못한 것으로 세지 않고 "읽지 않음 (checkpoint 를 확인하지 못함)" 으로 적는다 |
| V-load | checkpoint 를 strict 로 읽어 key 와 shape 이 모두 맞고 빠지거나 남는 key 가 없다. meta 의 step 이 53,014 / 55,053 / 57,092 / 59,131 / 61,170 이다. L4 VM 의 torch 는 2.3.0 으로 이 machine 과 같다 (Lab 의 말) | 평가하지 않고 Lab 에 알린다 |
| V-env (이 machine) | 16.3 | 16.3 |

- R-TF-q s2 는 L4 의 평가 file 이 없다. VM 쪽의 sha 기록이 log 에도 없으면 V-ckpt 는 다음으로 본다: file 다섯이 끝까지 읽히고 (torch 의 zip 은 잘린 file 을 읽지 못한다), meta 의 step 이 맞고, 모든 tensor 가 유한하고, config 의 `shared_tensors_sha256` 이 PT-C s2 와 같다. 이 길로 통과하면 H-p 의 판정 문장에 "R-TF-q s2 의 checkpoint 는 VM 쪽 sha 와 견주지 못했다" 를 붙인다.

### 16.3 V-env on this machine (Engineer 의 제안)

GPU 1 에서 낸 평가 file 을 같은 checkpoint 의 L4 평가 file 과 견준다. 같은 seed, 같은 checkpoint, 같은 code 에서 card 만 다르다.

- 견주는 file: R-TF s2 의 다섯 (Lab 이 정한 것) 과 PT-C s2 의 다섯 (Designer 가 더함. 다섯을 어차피 다시 내고 L4 file 이 있어 더 드는 일이 없다).
- 통과: 열 개 모두에서 아홉 크기의 e 와 E1 이 L4 값과 0.01 안이고 0.10 배 u_edge 가 0.02 안이다 (13.1 의 V-env 와 같은 문턱).
- 넘지 못하면 멈추고 Lab 에 알린다. 까닭 (옮긴 file, token, decoder, 인자) 을 찾아 고친 뒤 다시 낸다. 까닭을 찾지 못하면 seed 2 의 값은 서술로만 적고 판정에 쓰지 않는다 (13.1 의 규칙). 그때 판정은 15절 3 대로 남은 읽는 seed 로 낸다.
- R-TF-q s2 는 견줄 L4 file 이 없다. 같은 평가 code 를 쓰는 R-TF s2 가 통과하면 R-TF-q s2 의 평가 환경도 통과로 본다 (한계 9).
- 14.2 의 "Colab 의 seed 는 V-token 과 V-env 도 넘어야 한다" 는 seed 2 에서 다음으로 읽는다: 학습한 L4 VM 들이 V-token 을 넘었고 (학습 때의 기록, Engineer 의 확인), 16.2 의 세 check 를 넘었다.

### 16.4 Description of the card difference

판정에 닿지 않는 서술이다. report 가 낸다.

- checkpoint 열 개마다 GPU 1 값 − L4 값: 아홉 크기의 e 와 E1 의 차 가운데 가장 큰 절댓값, 0.10 배 u_edge 의 차, 4.2 배 u_rel 의 차. G1–G3 를 넘는지가 두 card 에서 같은지.
- D_loss,2 를 L4 의 file 로도 낸다 (R-TF s2 와 PT-C s2 의 L4 평가가 모두 있다). GPU 1 의 D_loss,2 와 나란히 적고, 두 값이 14.2 의 칸 (≥ τ, < 0.05, 그 사이) 가운데 같은 칸에 있는지 적는다. 다른 칸이면 H-loss 의 판정 문장에 "seed 2 의 D_loss 는 평가 card 에 따라 칸이 바뀐다" 를 붙인다. 판정은 GPU 1 의 값으로 낸 것을 바꾸지 않는다.
- c = 열 개에서 본 0.10 배 u_edge 차의 가장 큰 절댓값. seed 2 의 D_loss,2 나 D_p,2 가 문턱 (τ, 0.05, −τ, −0.05) 에서 c 보다 가까우면 그 값 옆에 "문턱 가까이 (card 의 차 안)" 를 적는다. 표시일 뿐이고 판정은 바뀌지 않는다.

### 16.5 Sentences and limits

- 14.2 의 card 문장을 이 문장으로 바꿔 붙인다: "seed 0 은 Colab A100, seed 1 은 이 machine 의 RTX 3090 Ti 에서 했다. seed 2 는 Colab L4 에서 학습하고 이 machine 의 RTX 3090 에서 평가했다 (torch 는 둘 다 2.3.0). seed 2 의 평가는 학습과 다른 card 에서 했다."
- 까닭의 문장: "seed 2 의 R-TF-q 평가를 받기 전에 L4 VM 이 없어졌다. Colab 을 쓰지 않기로 한 사용자의 결정 (2026-12-05) 으로 L4 에서 다시 평가하지 않았다."
- 판정의 규칙 (5절, 11절, 14.2, 15절) 과 문턱은 바뀌지 않는다. 읽는 seed 의 수에 따라 15절 3 대로 낸다.
- 서술의 "PT-C 의 seed 값 셋" (14.2) 에서 seed 2 의 값은 GPU 1 의 값이고, L4 의 값을 옆에 적는다. LC6-patch 의 PT-C seed 0 도 RTX 3090 에서 평가한 값이다.
- 한계 8 (더함): seed 2 는 학습한 card (L4) 와 평가한 card (RTX 3090) 가 다르다. 두 card 의 평가 차는 PT-C s2 와 R-TF s2 의 열 개에서 본 값이 있다 (16.4). R-TF-q s2 에는 그 값이 없다.
- 한계 9 (더함): R-TF-q s2 의 평가 환경은 R-TF s2 의 V-env 로 대신 확인했다. R-TF-q 는 입력이 다른 평가 판을 쓰므로 (4절) 같은 file 을 두 card 에서 견준 확인은 못 된다.
- 예측 (Designer, Analyst 가 기록한다): V-env 가 열 개 모두에서 통과한다 90 %. 두 card 의 D_loss,2 가 같은 칸에 있다 85 %. 6절과 14.3 의 예측은 바뀌지 않는다.

### 16.6 Requests

- Hardware: checkpoint 열다섯을 GPU 1 에서 평가한다 (16.1). 평가 file 의 meta 에 card 가 RTX 3090 으로 적히는지 본다.
- Engineer: 16.2 의 check, 16.3 의 V-env, 값의 V.
- Coder: report 가 seed 2 의 값을 GPU 1 의 folder 에서 읽고 16.4 의 표와 표시를 내는 새 판 (통과한 file 은 고치지 않는다).
- Analyst: 봉인된 읽기에 16.4 의 표시와 16.5 의 문장을 더한 새 판.

## 17 Checks of section 16.2 for R-TF-q seed 2 (2026-12-05T18:53:57 UTC, Engineer 의 확인, seed 2 의 판정 값 전)

Engineer 가 16절의 두 물음에 답했다. 아래는 그 답에서 옮겼고 Designer 가 다시 내지 않았다. 판정 규칙과 문턱은 바뀌지 않는다.

- V-ckpt (R-TF-q s2): VM 쪽 sha 와 견주는 길로 봤다. 마지막 L4 VM 이 남긴 sha 목록에 checkpoint 다섯의 값이 있고, 이 machine 으로 받은 file 다섯이 그 기록과 모두 같다. config (4a179022) 도 같다. 16.2 의 "R-TF-q s2 의 checkpoint 는 VM 쪽 sha 와 견주지 못했다" 는 붙지 않는다.
- V-token: R-TF-q s2 의 학습을 끝낸 마지막 L4 VM 의 기록이 있다 (`vtoken_check.json`, sha256 앞 `bba09403`: 88,058,880 칸에서 가장 큰 차 0, 통과). 16.3 의 "학습한 L4 VM 들이 V-token 을 넘었고" 는 세 arm 모두에서 맞다.
- 남은 check: V-load 와 V-env (열 개) 는 GPU 1 의 평가 뒤에 Engineer 가 본다.

## 18 Coder's readings of section 16.4 (2026-12-05T19:02:28 UTC, Coder 의 물음, seed 2 의 판정 값 전)

Coder 가 report 의 새 판 (`results/ptc_split/rs_report_v4.py`, SHA256SUMS_v4 앞 `971f56c8`, Engineer 의 V 전) 에서 정한 해석 둘을 알렸다. 둘 다 16.4 의 뜻과 맞다. 판정 규칙과 문턱은 바뀌지 않는다.

1. 칸의 견줌과 "seed 2 의 D_loss 는 평가 card 에 따라 칸이 바뀐다" 는 0.10 배의 H-loss 에만 붙이고, seed 2 가 H-loss 에서 읽는 seed 일 때만 붙인다. 칸을 나누는 τ 는 그 판정에서 쓴 τ 다 (GPU 1 의 값으로 낸 N). 4.2 배의 D_loss,2 는 두 card 의 값을 서술로만 적는다. seed 2 가 읽는 seed 가 못 되면 두 card 의 D_loss,2 는 값만 적는다.
2. "문턱 가까이 (card 의 차 안)" 는 GPU 1 의 0.10 배 D_loss,2 와 D_p,2 에 붙인다. 조건은 |D − 문턱| < c 이고 같을 때는 붙이지 않는다.

- V-env 는 report 도 열 짝에서 계산한다. Engineer 의 check 와 report 의 값이 다르면 report 가 표시하고 Engineer 의 V 에서 까닭을 본다.

## 19 R-TF-q seed 0 has two of five evaluations (2026-12-05T22:16:04 UTC, Engineer 의 알림과 Lab 의 결정, report v4 의 값이 나온 뒤이고 Designer 가 열기 전)

report v4 의 값 (`rs_v4_values`, sha256 앞 `e67394df`) 은 Engineer 의 V 를 통과했다. Designer 는 그 값을 아직 열지 않았다. 이 절은 판정 규칙을 바꾸지 않고, 설계에 적히지 않았던 결정 하나를 적는다.

- 사실 (Engineer, Lab): seed 0 의 R-TF-q 는 Colab A100 에서 평가가 epoch 26, 27 의 둘만 있다. 남은 셋을 내기 전에 A100 VM 이 없어졌고 (2026-12-04), Colab 을 쓰지 않기로 한 사용자의 결정 (2026-12-05) 으로 다시 내지 않았다.
- 결정 (Lab): 그 두 file 을 report 의 입력에서 뺐다. 통과한 report 의 규칙은 한 arm-seed 의 file 이 1–4 개면 멈추므로, 빼야 report 가 나온다.
- 판정에 닿는 곳: 14.2 의 읽는 seed 는 견주는 두 arm 이 run-checkpoint 다섯에서 모두 gate 를 넘은 seed 다. R-TF-q seed 0 은 다섯이 모이지 않아 두 file 을 넣든 빼든 H-p 에서 seed 0 은 읽지 않는다. H-loss 는 R-TF-q 를 쓰지 않으므로 바뀌지 않는다.
- 적는 까닭: report 는 code 의 문구로 "R-TF-q 의 file 없음 (끝나지 않음)" 을 적는다. result.md 는 실제 까닭으로 적는다: "R-TF-q s0 평가가 다섯 가운데 둘뿐 (A100 VM 소실 2026-12-04, Colab 을 쓰지 않기로 한 사용자의 결정 2026-12-05)".
- 한계 10 (더함): R-TF-q seed 0 의 epoch 26, 27 의 평가 값은 report 에 없다. H-p 는 seed 0 을 뺀 seed 로 낸다 (15절 3).

## Record

- 2026-12-02T23:32:45 UTC: 썼다 (Lab 의 부탁, 새 arm 의 값 전. PT-C 와 all9-lr 의 0.10 배 값은 본 뒤).
- 2026-12-02T23:35:23 UTC: 10절을 더했다 (Engineer 의 물음 넷, code 와 값 전). 판정, 문턱, 예측은 바뀌지 않았다. 앞 판은 sha256 `6eb01f5649e1ab39` (lab-snap `37921092`) 다.
- 2026-12-03T05:28:06 UTC: 11절을 더했다 (seed 하나로 줄임: 사용자의 마감과 Lab 의 결정, 새 arm 의 값 전). 문턱은 비를 지켜 옮겼다. 앞 판은 sha256 `b4bf2d9fc1f05d3d` 다.
- 2026-12-03T05:34:15 UTC: 12절을 더했다 (N_u 의 all9-lr 행의 seed 는 1 과 2, Analyst 의 지적, 새 arm 의 값 전). 앞 판은 sha256 `5509401a4bb7d856` 다.
- 2026-12-03T15:41:15 UTC: 13절을 더했다 (둘째 seed 를 Colab 에서: card 와 환경의 공통 규칙, V-token, V-env, 기준 arm 을 같은 VM 에서 다시 학습, 두 seed 판정. 사용자의 말과 Lab 의 결정, 이 seed 의 값 전). 앞 판은 sha256 `bdbde768c5775a1a` 다.
- 2026-12-03T20:56:56 UTC: 14절을 더했다 (셋째 seed 를 Colab L4 에서: PT-C, R-TF, R-TF-q 의 seed 2 를 한 VM 에서, 세 seed 판정의 규칙과 N. Lab 의 부탁, seed 2 의 값 전). 앞 판은 sha256 `f9f75aefedb59ae8` 다.
- 2026-12-03T20:59:47 UTC: 15절을 더했다 (Engineer 의 물음 셋: 부호가 있는 D_s, 가설마다 읽는 seed 와 N, 12-15 까지 끝나고 읽는 seed 를 모두 씀. seed 2 의 값 전). 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `501f740b8280e965` 다.
- 2026-12-05T18:50:26 UTC: 16절을 더했다 (seed 2 의 세 arm 을 이 machine 의 GPU 1 (RTX 3090) 에서 평가: 판정에는 GPU 1 의 file 만, check 셋, V-env 는 R-TF s2 와 PT-C s2 의 L4 평가 file 과 견줌, card 차의 서술과 표시, 판정 문장. Lab 의 결정과 Engineer 의 제안, seed 2 의 판정 값 전). 판정 규칙과 문턱은 바뀌지 않았다. 앞 판은 sha256 `ce6de6c4b79c2c62` 다.
- 2026-12-05T18:53:57 UTC: 17절을 더했다 (R-TF-q s2 의 V-ckpt 는 VM 쪽 sha 와 같음, 마지막 L4 VM 의 V-token 기록 있음. Engineer 의 확인, seed 2 의 판정 값 전). 판정 규칙과 문턱은 바뀌지 않았다. 앞 판은 sha256 `331b7f66468a0f7e` 다.
- 2026-12-05T19:02:28 UTC: 18절을 더했다 (16.4 의 해석 둘: 칸의 문장은 0.10 배 H-loss 에서 seed 2 를 읽을 때만, 표시의 조건은 |D − 문턱| < c. Coder 의 물음, seed 2 의 판정 값 전). 판정 규칙과 문턱은 바뀌지 않았다. 앞 판은 sha256 `bc771a837a769720` 다.
- 2026-12-05T22:16:04 UTC: 19절을 더했다 (R-TF-q seed 0 의 평가가 다섯 가운데 둘뿐이라 Lab 이 그 둘을 report 입력에서 뺌, result.md 에 적을 실제 까닭, 한계 10. Engineer 의 알림, report v4 의 값이 나온 뒤이고 Designer 가 열기 전). 판정 규칙과 문턱은 바뀌지 않았다. 앞 판은 sha256 `4b2c3705df320089` 다.
