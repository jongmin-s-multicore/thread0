# LDR on frozen DINOv2: a fixed integrator with a learned residual acceleration, on PhyWorld's fast ball and the mid4 cloth (design)

- 부탁: Lab 의 message 둘 (2026-12-08). 사용자가 arXiv 2608.09926 (LDR, Li et al.) 을 보고 (사용자 요청) 고 했고, 그 뒤에 (사용자 요청) 라고 했다 (Paper 를 거쳐 Lab 이 전한 말. Designer 는 transcript 를 열지 않았다). 둘째 message 는 논문 탐색 세션이 공개 code 를 읽은 결과 (`notes/paper_search/20261208_ldr_code.md`) 를 받아 L0 행과 정할 점 셋을 더했다.
- 이 설계는 2026-12-08T07:42:27 UTC 에 썼다. 새 run 의 값은 없다. 0 CU 이고 remote host 의 RTX 3060 에서 돌린다. seed 는 하나다 (예비, 12.1 의 마감).
- 범위: baseline 비교다. 새 기전의 판정이 아니다. 결과가 논문 1장의 관성 걸음 주장과 어떻게 이어지는지는 6절에 값 전에 적는다.
- LDR 의 사실의 출처: 논문 탐색 세션이 읽은 PDF v1, 공개 저장소 `adobe-research/LDR` 의 code, Hugging Face 의 card (`notes/paper_search/20261208_ldr_code.md`, 이하 "code note"). Designer 는 code 를 열지 않았다.

## 0 Exposure

이 설계는 아래 값을 모두 본 뒤에 썼다.

- PW-patch (`../20261130_pw_patch/result.md`): 같은 DINOv2 token 위의 PT-C seed 0 은 gate S 를 다섯 모두 넘었고 (fast one step 4.22–4.24, between, rollout k = 10 3.73–3.80), seed 1 은 하나만 넘었다. DINO-WM step 60,000 은 fast one step 4.00 (pulled), k = 10 3.85, 실제 5.25 다.
- K5, K6: K5 B (LeWM run1 encoder 고정, quadratic T) 는 fast one step 5.82, 5.74 (follows), K6 mean-B (DINOv2 token 평균) 는 4.69, 4.61 (between), K6 mean-A (MLP T) 는 3.38, 3.46 (pulled) 이다.
- recipe split (`../20261202_ptc_recipe_split/result.md`): cloth 아홉 크기에서 teacher forcing (R-TF) 이 PT-C 보다 0.10 배 u_edge 를 적게 옮겼다 (H-loss 거짓, 반대 방향: rollout loss 가 더 옮긴다). R-TF 는 영상에서 범위 안 1.00 배에서도 step 8 부터 모양을 잃었다.
- PhyWorld scale, collision, dissipative, mid4 와 mid4 후속의 판정과 값. PT-B 와 그 감쇠 판, 힘 판은 cloth 의 범위 안 G3 를 넘지 못했다.
- 랩의 앞 결과 (lab 기록, 10월): 학습하지 않는 pixel transport (S8 의 G1q) 와 keypoint 의 선형 dynamics (S3) 가 PhyWorld 의 범위 밖 공 속도를 지켰다.
- LDR 저자의 값 (code note 5절, seed 하나, 부호 없는 위치 오차, ID / OOD): parabola 256² single 에서 LDR 0.031 / 0.040, DiT-S 0.076 / 0.459, "w/o Dynamics Reasoning" (적분을 뺌) 0.134 / 0.191, "w/o Structured Latent" (고정 VAE latent 에 같은 적분) 0.054 / 0.200. 128² single 에서 같은 차례로 0.081 / 0.080, 0.166 / 0.388, 0.086 / 0.203, 0.091 / 0.301. 밀집 latent 에서는 적분을 더해도 parabola 의 OOD 오차가 적분을 뺀 판보다 작지 않았다.

## 1 Question and hypotheses

- 물음: LDR 의 dynamics (조건 frame 셋의 유한 차분으로 속도와 가속을 내고, 학습하지 않는 적분에 학습하는 잔차 가속만 더함) 를 고정 DINOv2 위에 올리면, 같은 token 위의 PT-C 와 DINO-WM 보다 범위 밖 빠른 공의 속도를 더 따라가는가. 구조화된 latent (채널마다의 soft-argmax) 가 그 몫에 필요한가. 원래의 LDR 은 범위 밖 속도를 학습 범위 쪽으로 옮기는가.

| Name | 물음 | 까닭 |
|---|---|---|
| H-D2 | token 위의 LDR dynamics (D2) 가 gate S 를 넘고, fast rollout 에서 PT-C 보다 더 따라간다 | 처음 weight 에서 D2 의 rollout 은 token 의 등가속 외삽 (gate 를 지난 a0) 이다. 학습하지 않는 길이 값을 나르면 값이 남는다 (0절의 S8, S3). 반대로 token 은 공의 자리에 선형이 못 되어 token 의 2 차 차분이 공의 가속을 뜻하지 않는다. 저자의 "w/o Structured Latent" 도 parabola 에서 적분의 이득이 없었다 |
| H-D1 | 구조화된 판 (D1) 이 gate S 를 넘고, fast rollout 에서 D2 보다 더 따라간다 | 저자의 값에서 이득은 적분과 keypoint 꼴의 latent 가 함께일 때 가장 컸다. D1 대 D2 가 latent 의 몫을 가른다 |
| H-TF | D2 의 rollout loss 를 teacher forcing 으로 바꾼 판 (D2-TF) 이 D2 보다 덜 따라간다 | recipe split 은 cloth 에서 반대 쪽 (rollout loss 가 더 옮긴다) 을 냈다. 적분이 고정일 때 학습 방식의 몫이 PhyWorld 에서 어느 쪽인지 본다 |
| L0 의 읽기 (판정 밖) | 공개 checkpoint 가 그들의 OOD 빠른 공을 따라가는가 | 저자의 표는 부호 없는 오차라 범위 쪽으로 옮겼는지를 보여 주지 않는다 (code note 5절) |

- 판정 꼴: baseline 비교라 "참 / 거짓 / 가르지 못함" 을 쓴다 (기전 후보가 아니다). 판정은 seed 하나 (예비) 다.

## 2 Rows

| Task | Row | Latent | Dynamics | 학습 | seed | 쓰임 |
|---|---|---|---|---|---|---|
| LDR data | L0 | LDR 원래 (scratch conv, keypoint 16) | LDR code | 없음 (공개 checkpoint `256x256/single_task/parabola.pt`) | – | 서술 (3.4) |
| PhyWorld | D2 | 표준화한 DINOv2 patch token 196 × 384 (PW-patch 와 같음) | 3.1 | 새로, rollout loss | 2 | 판정 |
| PhyWorld | D1 | DINOv2 token → 학습 head → keypoint 16 개의 (μx, μy, σ) | 3.2 | 새로, rollout + AE + latent rollout | 2 | 판정 |
| PhyWorld | D2-TF | D2 와 같음 | D2 와 같음 | 새로, teacher forcing (3.3) | 2 | 판정 (H-TF) |
| PhyWorld | PT-C | D2 와 같음 | free Δ (PW-patch 3.3) | 다른 dataset 설계의 seed 2 (host2) | 2 | 짝 |
| PhyWorld | DINO-WM | token | ViT, history 3 | 없음 (step 60,000) | 하나 | 참고 행 |
| PhyWorld | PT-C seed 0, 1, 3, K6 mean-B, K5 B | – | – | 없음 | – | 서술 |
| PhyWorld | L0-ours (선택) | L0 와 같음 | L0 와 같음 | 없음 | – | 서술 (3.4) |
| cloth mid4 | D2-cloth | mid4 의 token (C 와 같음) | 3.1 | 새로, rollout loss | 0 | 판정 (4.3, PhyWorld 뒤) |
| cloth mid4 | C (세 seed), R1 | – | – | 기전 설계의 run | – | 짝, 서술 |

- seed 2 를 고른 까닭: 다른 dataset 설계의 PT-C seed 2 가 host2 의 같은 card, 같은 token file 에서 학습한다. D2 의 network 는 PT-C 와 출력 Linear 의 폭만 다르다 (3.1). 같은 seed 면 batch 의 차례와 함께 쓰는 부분의 처음 weight 가 bit 같아서, D2 대 PT-C 가 dynamics 의 꼴만 바꾼 짝이 된다. PT-C seed 2 가 gate S 를 넘지 못하면 짝은 PT-C seed 0 (host4) 으로 바꾸고 card 와 token file 의 차를 단서로 적는다.
- collision: 이 설계에 넣지 않는다. PhyWorld 에서 D1 이나 D2 가 H-D1, H-D2 의 참을 내면, collision 설계 (`../20261206_phyworld_collision`) 의 도구로 같은 행을 더하는 것을 Lab 이 비용을 보고 정한다 (8절).

## 3 Method

### 3.0 Which LDR: the code's dynamics (정함, Lab 의 물음 2)

- 공개 code 의 dynamics 는 논문 Eq. 2 와 다르다 (code note 4.2). 논문은 가속을 쌓아 가는 3 차 꼴 (s̈ ← s̈ + f_θ) 이고, code 는 step 마다 고정 a0 에 f_θ 를 더하는 2 차 꼴이다. code 에는 논문에 없는 a0 의 gate (학습하는 κ) 와 0.5 · tanh 의 폭이 있다.
- 정함: D1, D2, D2-TF 는 code 의 dynamics 를 따른다. 까닭: 저자의 표의 값과 공개 checkpoint (L0) 가 code 의 식에서 나왔다. 견줄 수 있는 LDR 은 code 의 LDR 이다. 논문 Eq. 2 의 꼴은 하지 않는다 (한계 2).
- code 의 학습 장치 가운데 따르지 않는 것과 까닭:
  - 좌우 flip (확률 0.5): 짝인 PT-C 가 flip 없이 학습했다. flip 은 속도의 크기 범위를 바꾸지 않지만 학습 data 를 바꾼다. 짝이 dynamics 의 꼴만 다르게 하려고 뺀다. L0 은 저자가 flip 으로 학습한 checkpoint 를 바꾸지 않고 쓴다.
  - rollout 의 curriculum (step 에 따라 4, 8, 16, 29): 짝인 PT-C 의 자기 출력 8 step 으로 고정한다 (PW-patch 의 tier 2 memory 안).
  - VGG-19 의 perceptual loss: pixel 을 그리지 않으므로 token MSE 로 바꾼다.
  - 저자의 recipe (batch 256, 10,000 step, lr 1e-4 고정): PT-C 의 recipe (3.5) 로 바꾼다.

### 3.1 D2: the code's dynamics on the tokens

- state: token i 마다 ŝ_i (표준화한 값, 384), v_i. 조건 frame 셋 (t − 3, t − 2, t − 1) 에서 ŝ = q_{t−1}, v = q_{t−1} − q_{t−2}, a0_raw = q_{t−1} − 2 q_{t−2} + q_{t−3}, a0 = a0_raw³ ÷ (a0_raw² + κ²) (성분마다). κ = softplus(log_κ) 는 학습하고 처음 값은 0.15 다. κ 의 모양 (scalar 인지 차원마다인지) 은 code 를 따른다 (Coder 가 값 전에 알림).
- 한 step: v ← v + a0 + 0.5 · tanh(f_θ(ŝ, v)), ŝ ← ŝ + v. a0 는 rollout 내내 같다. 학습하는 것은 f_θ 와 κ 다.
- f_θ: PT-C 의 network 를 쓴다. token 마다 [ŝ_i, v_i] 와 action embed 를 입력 Linear 778 → 394 에 넣고, ViT core (폭 394, depth 6, head 16, 자리 embedding 196) 를 거쳐 출력 Linear 394 → 384 로 낸다. 출력 Linear 의 처음 weight 와 bias 는 0 이다 (처음 f = 0, code 의 마지막 층 0 과 같음).
  - code 의 f_θ 는 MLP 다. token 위에서 token 마다의 MLP 는 다른 token 을 보지 못해 공이 patch 사이를 옮겨 가는 것을 낼 수 없다. 이 때문에 token 사이를 보는 PT-C 의 core 를 쓴다 (한계 3). 이 행의 이름은 "LDR 의 dynamics + PT-C 의 network" 다.
  - 저자의 "w/o Structured Latent" 와 같은 자리다 (고정 밀집 latent 에 같은 적분). 다른 점은 latent (VAE 대 DINOv2 token) 와 f_θ 의 network 다.
- loss: 자기 출력 rollout 의 token MSE (ŝ 의 항 하나), 8 step (frame 4–11). v 에는 참조 항이 없다. LDR 의 AE loss 는 encoder 가 고정이라 없다. latent rollout loss 가 이 token MSE 에 해당한다.
- one step (평가): frame t 를 실제 frame t − 3 … t − 1 에서 한 step 으로 낸다 (DINO-WM 의 history 3 과 같은 frame). rollout: 실제 frame 1–3 에서 frame 4–13 을 낸다 (frame 0 은 쓰지 않는다. PT-C 는 frame 0–3 의 SG 를 쓴다. 한계 7).
- V-init-D2: 처음 weight 에서 D2 의 rollout 이 f = 0 의 두 줄 (gate 를 지난 a0 의 등가속 외삽) 을 따로 계산한 값과 상대 1e-6 안에서 같다.

### 3.2 D1: the structured version

- head: 표준화한 DINOv2 token 196 × 384 에 token 마다의 Linear 384 → 16 을 쓴다 (keypoint 16 개, code 와 같은 수). 채널마다 14 × 14 map 의 행 평균과 열 평균에 softmax 를 걸어 μx, μy 를 읽고 ([−1, 1]), 두 축 분산의 평균의 제곱근을 σ 로 한다 (code note 4.2 의 encoder 와 같은 읽기). state s 는 16 × 3 = 48 차원이다. softmax 의 온도는 code 를 따른다.
- dynamics: 3.1 의 두 줄과 gate 를 s 에 쓴다. f_θ 는 code 와 같다: [ŝ, v] (96) → 256 → 256 → 48 의 MLP (SiLU), 마지막 층의 처음 weight 0, 출력은 0.5 · tanh.
- decoder (LDR 의 warp 를 token 공간으로 옮긴 판, 원 논문에 없는 결정, 한계 5): 마지막 조건 frame 의 token q_ref 와 그 state s_ref, 목표 state s 를 받는다. keypoint 마다 s_ref 와 s 의 Gaussian map (14 × 14, 폭 σ) 을 그려 q_ref 와 token 마다 붙이고 (384 + 32), 작은 transformer (폭 394, depth 2, head 8) 로 Δq 를 내어 q̂ = q_ref + Δq 로 한다. 예측 token 이 q_ref 에서 오는 것은 LDR 의 decoder 가 마지막 조건 frame 의 pixel 을 옮겨 그리는 것과 같은 꼴이다.
- loss (code 의 무게): L_roll + 1.0 · L_ae + 0.5 · L_lat.
  - L_roll: 8 step 으로 낸 ŝ 를 decoder 로 그린 token 의 MSE.
  - L_ae: clip 의 실제 frame t 마다 head 로 낸 s_t 를 decoder 에 넣어 q_t 를 맞추는 token MSE.
  - L_lat: ŝ 와 실제 frame 의 s_t (gradient 를 멈춤) 의 MSE.
- 읽기: decoder 가 그린 token 을 PW-patch 의 measurement decoder 로 읽는다 (PT-C 와 같은 도구). 둘째 읽기는 ŝ 에서 공의 가로 자리를 읽는 cross-fit probe (K6 과 같은 `readout_cf.py`, 입력만 s) 다.
- 한 번에 바뀌는 것이 많은 행이다 (latent, decoder, loss 셋, f_θ 의 꼴). D1 대 D2 의 차는 "LDR 의 구조화된 꼴 전체" 의 몫으로 읽고, 칸 하나의 몫으로 줄이지 않는다.

### 3.3 D2-TF: teacher forcing

- D2 와 같은 network, 같은 처음 weight 와 batch 차례. step 마다 (ŝ, v, a0) 를 실제 frame 의 차분으로 다시 놓고 다음 frame 을 한 step 으로 낸다 (frame 4–11 의 여덟). loss 는 그 여덟 token MSE 의 평균이다.
- 정함 (Lab 의 물음): teacher forcing 판은 PhyWorld 에서만 한다. cloth 에서는 D2-cloth 가 gate 를 넘고 GPU 가 남을 때만 Lab 이 정한다. 까닭: H-TF 는 PhyWorld 에서 recipe split 의 cloth 결과와 같은 쪽인지를 보는 물음이고, 마감 안의 card 가 모자란다.

### 3.4 L0: the public checkpoint, evaluated only (Lab 의 물음 1)

- 무엇: HF `haodongli/LDR` 의 `256x256/single_task/parabola.pt` 를 공개 `eval.py` 로 그들의 평가 set (parabola ID 160 clip, OOD 200 clip) 에서 평가한다. 학습은 없다. `eval.py` 가 clip 별로 돌려주는 `x_vel` (예측 frame 에서 읽은 공의 가로 속도, frame 간격 0.1) 과 GT 의 가로 속도를 저장한다. code 를 고치지 않고 부르는 작은 script 가 이 배열을 읽는다.
- 나눔: GT 의 가로 속도의 크기로 clip 을 나눈다. 빠른 쪽 (\|v_GT\| > 4, 학습 범위 [1, 4] 의 위), 느린 쪽 (\|v_GT\| < 1), 범위 안 (1–4, OOD 가 반지름 쪽인 clip 과 ID 160). 속도는 GT 의 방향으로 부호를 맞춘다 (v_pred · sign(v_GT)). 저자의 학습이 좌우 flip 을 썼으므로 방향은 판정에 쓰지 않는다.
- 양: eval.py 는 조건 frame 0–2 뒤 29 frame 의 rollout 이라 one step 이 없다. rollout 의 frame 3–12 (k = 1–10) 의 가로 속도를 clip 마다 평균한 값의 쪽 평균, 쪽 안 slope (v_pred 를 v_GT 에 OLS), 그리고 k = 10 의 값을 낸다.
- 같은 class 규칙을 쓸 수 있는가 (Lab 의 물음): 랩의 규칙의 수를 바꾸지 않고는 쓰지 못한다. 랩의 문턱 (pulled ≤ 4.3, follows ≥ 4.7) 은 우리 fast group 의 참값 평균 5.25 와 학습 끝 3.97 에 맞춘 값이다. 그들의 빠른 쪽은 참값이 4–6 으로 퍼져 있고 평균이 다르다. 같은 자리의 문턱을 그들의 수로 다시 낸다 (값 전, 공식만 정함):
  - pulled: 쪽 평균 ≤ 학습 끝 4 + 0.33 = 4.33 이고 slope ≤ 0.3.
  - follows: 쪽 평균 ≥ (빠른 쪽 clip 의 참값 평균) − 0.55 이고 slope ≥ 0.5.
  - 그 밖은 between. 0.33 과 0.55 는 랩의 규칙에서 문턱과 학습 끝 (3.97 → 4.3), 문턱과 참값 (5.25 → 4.7) 의 거리다.
  - 단위: 그들의 좌표는 화면 폭 10 이고, 랩의 PhyWorld 좌표는 224 px ÷ 22.31 px/unit = 10.04 다. 같은 단위로 읽는다. 공을 읽는 mask 는 그들의 `metrics.py` (빨간 pixel) 이고 랩의 decoder 도구와 다르다 (한계 11).
- V-read-L0: GT frame 을 같은 `metrics.py` 로 읽은 가로 속도가 GT 의 simulator 값과 쪽마다 평균 0.05 안이고 slope 가 0.95–1.05 다. 넘지 못하면 L0 의 값은 "읽지 않음 (도구)" 이다.
- 서술: 쪽마다의 평균, slope, class, k = 10 의 값, 저자의 부호 없는 OOD 오차와의 관계, checkpoint 의 κ (`log_kappa` 를 softplus 로 바꾼 값) 와 그들의 학습 data 의 a0_raw 의 크기 분포 (중력을 a0 가 나르는지 f_θ 가 나르는지, code note 6절의 가설) 를 적는다. 판정에 들지 않는다.
- L0-ours (선택, 서술): 같은 checkpoint 를 랩의 `parabola_eval` (원래 256 px frame) 에 쓰고 PW-patch 의 mask 도구와 class 규칙으로 읽는다. 랩의 학습 범위 (1.015–3.970) 가 그들의 [1, 4] 와 거의 같아 랩의 규칙을 쓸 수 있다. 장면의 생김새 (공의 색, 배경) 가 달라 V-read-L0 와 같은 확인 (실제 frame 을 같은 도구로 읽음) 을 먼저 하고, 넘지 못하면 하지 않는다.

### 3.5 Recipe

- PhyWorld 행 (D2, D1, D2-TF): PW-patch 의 tier 2 와 같다. `parabola_train.h5`, clip 14, frameskip 1, `split_clips(570,000, seed)` 의 90 %, `StepBatchSampler(seed)`, batch 4, AdamW lr 5e-5, weight decay 1e-3, warmup 611 뒤 cosine, 61,170 step, gradient clip 1.0, fp32, dropout 0, checkpoint 다섯 (53,014, 55,053, 57,092, 59,131, 61,170). 표준화 통계는 host4 의 `token_stats.npz` (다른 dataset 설계 13.2 와 같음). κ 의 parameter 도 같은 optimizer 로 배운다.
- cloth 행 (D2-cloth): cloth mid4 의 C 와 같다 (mid4 목록, clip 13, frameskip 5, 자기 출력 7 step, lr 5e-5 warmup 611 뒤 cosine, 61,170 step, batch 8, fp32, checkpoint 다섯). 바뀌는 칸은 3.1 의 dynamics 와 loss 둘이다.
- 학습이 멈춘 run: PW-patch 3.5 의 규칙 (loss 가 유한하지 않으면 한 번 다시, 다시 멈추면 "학습 발산" 으로 다섯 checkpoint 가 gate 를 넘지 못한 것으로 셈).

## 4 Measurement, gates and verdict

### 4.1 PhyWorld: instruments and gate

- 도구: PW-patch 의 measurement decoder (공의 빨간 mask 의 중심), 5.1 의 frame 과 step, 5.4 의 gate S (ID one step 평균 2.30–2.70, ID 안 slope ≥ 0.8, 읽을 수 있는 video 90 %), 5.5 의 class (pulled, between, follows). 도구의 host 확인은 다른 dataset 설계의 host2 확인 (V-token, V-repro) 을 함께 쓴다.
- gate: 행마다 checkpoint 다섯 가운데 넷 이상이 gate S 를 넘으면 그 행은 넘는다 (다른 dataset 설계 4.2 와 같음).
- D1 의 앞 확인 (넘지 못하면 D1 의 범위 밖은 읽지 않는다):
  - V-kp: 실제 평가 frame 에서 head 로 낸 s 를 cross-fit probe 로 읽은 공의 가로 속도가 G1 (fast 평균 ≥ 4.7, slope ≥ 0.7) 과 ID (2.30–2.70, slope ≥ 0.8) 를 넘는다. checkpoint 61,170 에서 본다. 넘지 못하면 "읽지 않음 (state 가 공의 자리를 담지 못함)".
  - V-dec: 실제 fast frame 의 s 를 decoder 로 그린 token (AE 의 길) 을 measurement decoder 로 읽으면 G1 을 넘는다. 넘지 못하면 "읽지 않음 (decoder 가 범위 밖 frame 을 그리지 못함)".

### 4.2 PhyWorld: verdict (seed 하나, 예비)

- 판정 양 (다른 dataset 설계 4.2 와 같음): d_roll = fast rollout k = 10 속도의 video 평균의 차, d_one = fast one step 의 차. 같은 video 의 짝 bootstrap (fast 176 video, `default_rng(0)`, 10,000 번, 95 %). video 값은 checkpoint 다섯의 평균이다.
- 표시: "더 따라간다" (d ≥ 0.3, 아래 끝 > 0), "다르지 않다" (\|d\| < 0.15, 구간 −0.3 … +0.3 안), "덜 따라간다" (d ≤ −0.3, 위 끝 < 0), 그 밖은 가르지 못함. rollout 이 주된 표시이고 one step 은 둘째다.
- 두 행 모두 gate 를 넘을 때만 표시를 낸다. 넘지 못한 행이 있으면 "읽지 않음 (<행> 의 gate)" 이다.

| Hypothesis | 참 | 거짓 | 가르지 못함 |
|---|---|---|---|
| H-D2 | D2 가 gate 를 넘고, D2 대 PT-C 의 rollout 이 "더 따라간다" | D2 가 gate 를 넘지 못하거나, rollout 이 "다르지 않다" 나 "덜 따라간다" | 그 밖 (rollout 표시가 가르지 못함, 짝이 gate 를 넘지 못함) |
| H-D1 | D1 이 V-kp, V-dec, gate 를 넘고, D1 대 D2 의 rollout 이 "더 따라간다" | D1 이 V-kp, V-dec 를 넘은 뒤 gate 를 넘지 못하거나, rollout 이 "다르지 않다" 나 "덜 따라간다" | V-kp, V-dec 에서 읽지 않음. D2 가 gate 를 넘지 못함 (짝이 없음). 그 밖 |
| H-TF | 두 행이 gate 를 넘고, D2-TF 대 D2 의 rollout 이 "덜 따라간다" | "다르지 않다" 나 "더 따라간다" | 그 밖 |

- D2 가 gate 를 넘지 못하면 H-D1 의 견줌은 D1 대 PT-C 로 바꿔 서술로 적는다 (판정 밖).
- 함께 적는 것 (서술): 행마다 class 의 수 (다섯 가운데), D1, D2 대 DINO-WM 의 d, slow 의 one step, E1, 학습한 κ, PT-C seed 0, 1, 3 과 K6 mean-B, K5 B 의 값, L0 과 L0-ours 의 값.

### 4.3 cloth mid4 (D2-cloth, PhyWorld 뒤)

- 하는 조건: PhyWorld 의 D2 가 학습 발산 없이 끝난다 (gate 의 결과와 상관없이 한다. cloth 의 물음이 PhyWorld 와 다르기 때문이다).
- 도구와 gate: mid4 설계 6.1 (G1–G3) 과 기전 설계 32–33절의 V-frame (두 사람이 따로 눈으로 셈, checkpoint 다섯). 다섯 가운데 넷 이상.
- 판정 양: 4.2 배의 u 를 C (세 seed) 와 기전 설계 4.1 의 표시로 견준다 (ref 의 세 seed 범위 조건 포함). 0.10 배의 u 는 서술이다. R1 이 gate 를 넘었으면 R1 과의 짝 차를 기전 설계 27.2 의 법으로 서술로 적는다.
- 문장: "D2-cloth 가 C 보다 더 옮긴다 / 다르지 않다 / 덜 옮긴다 (4.2 배, seed 하나, 예비)". gate 를 넘지 못하면 "LDR 의 적분은 cloth 의 범위 안을 맞추지 못했다" 를 적는다.

## 5 What the paper may say (값 전에 정함)

| 결과 | 논문의 말 |
|---|---|
| H-D2 참 | "같은 DINOv2 token 위에서, 학습하지 않는 적분에 작은 잔차 가속만 학습하는 LDR 의 dynamics 가 PT-C 보다 빠른 공의 속도를 더 따라간다 (seed 하나)". 표에 이 행을 PT-C 보다 강한 비교 행으로 넣는다 |
| H-D2 거짓, PT-C 가 더 따라감 | "LDR 의 적분을 DINOv2 token 에 쓰면 PT-C 보다 덜 따라간다 (seed 하나). 저자의 밀집 latent 판과 같은 쪽이다" |
| H-D2 거짓, 다르지 않다 | "PT-C 가 배운 걸음과 고정 적분이 빠른 공에서 같은 자리에 있다" |
| H-D1 참 | "LDR 의 이득은 구조화된 latent 와 적분이 함께일 때 나온다 (고정 DINOv2 위에서도)" |
| H-TF 참 / 거짓 | 학습 방식의 몫을 cloth 의 recipe split 결과와 나란히 한 문장으로 적는다 |
| L0 이 follows / between / pulled | "원래의 LDR 은 그들의 빠른 공을 <class> 로 낸다 (공개 checkpoint, 부호 있는 속도)" 를 서술로 적는다. 저자의 부호 없는 오차와 함께 쓴다 |
| 읽지 않음이 섞임 | 읽은 행만으로 쓰고, 읽지 않은 행과 까닭을 적는다 |

- seed 하나라 모든 문장에 "(seed 하나, 예비)" 를 붙인다. code 의 dynamics 를 따랐다는 것을 행의 설명에 적는다 (3.0).

## 6 How this connects to the inertial-step claim of the paper's chapter 1

- Designer 는 논문 초안을 열지 않았다. Lab 이 "관성 걸음 주장" 이라고 부른 것을, 랩의 해석 note (`notes/ood_pull_solution_directions.md` 7절) 의 말 "학습하지 않은 고정 연산이 값을 운반하면 값이 유지된다. 학습한 dense map 이 매 step state 를 다시 만들면 값이 끌린다" 와 PT-C 의 q + p 걸음으로 읽었다. 다르면 Lab 이 알려 주고, 이 절을 새 절로 고친다.
- D2 의 처음 state 는 순수한 관성 걸음 (속도는 차분, 가속은 gate 를 지난 a0) 이고, 학습하는 것은 0.5 · tanh 로 묶인 잔차 가속과 κ 다. PT-C 의 걸음은 학습한 network 가 매 step 내는 Δ 다. 두 행은 "걸음을 고정으로 하는가, 배우는가" 에서 갈린다.
  - H-D2 참: 주장과 같은 쪽이다. 고정 걸음이 범위 밖 값을 PT-C 보다 더 나른다. 주장은 서지만, PT-C 가 그 꼴의 가장 좋은 판이 못 된다는 말을 함께 써야 한다.
  - H-D2 거짓 (PT-C 가 더 따라감): 고정 걸음이 token 공간에서는 더 나르지 못했다. 주장을 "token 공간에서는 배운 걸음이 고정 적분보다 낫다" 로 좁힌다. 저자의 "w/o Structured Latent" 와 같은 쪽이다.
  - H-D1 참이고 H-D2 거짓: 값을 나르는 데에는 걸음과 함께 걸음이 쓰는 좌표 (공의 자리에 선형인 latent) 가 필요하다. 주장에 "좌표" 의 조건을 붙인다.
  - L0: 원래 LDR 이 빠른 공을 follows 로 내면 "고정 걸음 + 구조화된 좌표" 의 꼴이 범위 밖 값을 나른다는 문헌 쪽의 근거가 된다. pulled 면 저자의 작은 부호 없는 오차가 범위 쪽 옮김을 숨겼다는 뜻이 된다.
- cloth: PhyWorld 의 공은 2 차 적분이 맞는 장면이다 (lab 기록 2026-11-28 의 LeHami 의 말: "parabola 는 quadratic T 가 정확히 맞는 장면"). cloth 의 크기는 그렇지 않다. D2-cloth 는 "고정 걸음의 이득이 그 걸음이 맞는 장면에서만 나오는가" 를 본다 (서술).

## 7 Videos

- PhyWorld: PW-patch 의 영상 법 (GT | DINO-WM | PT-C | D2 | D1, rollout 판과 one step 판, fast 여덟, ID 넷, slow 넷, label 영문). D2-TF 는 D2 옆에 따로 판 하나.
- L0: GT | L0 의 rollout, 빠른 쪽 여덟과 범위 안 넷 (참값 속도 차례로 고르게). 그들의 해상도 (256 px) 를 바꾸지 않는다.
- cloth: mid4 후속의 영상 법 (GT | C | D2-cloth, 4.2 배와 0.10 배, 범위 안 1.00 배).
- Analyst 가 볼 것 (`results/lab/analysis/ldr_dinov2/video_analysis.md`): fast 공이 rollout 에서 어디서부터 뒤처지는가, D2 의 공이 모양을 잃거나 둘로 나뉘는가 (token 의 2 차 차분이 만드는 꼴), D1 의 decoder 가 공을 옮겨 그리는가, L0 의 빠른 공이 화면을 나가는 frame 이 GT 와 같은가.

## 8 Cost, hosts, order

| 행 | host, card | 학습 시간 (어림, Hardware 의 bench 로 고친다) | GPU memory | 평가 |
|---|---|---|---|---|
| L0 | host1 (Push Sand 뒤) 이나 먼저 비는 remote host. checkpoint 와 평가 data 를 HF 에서 받음 | 없음 | 2–4 GiB (4 M parameter, 256²) | 0.3–1 시간 (360 clip × 29 frame) |
| D2 | host2, RTX 3060 (PT-C seed 2 뒤) | 3–7 시간 (PT-C 와 같은 core, 같은 tier) | 6–9 GiB | 0.5 시간 |
| D2-TF | host2 (D2 뒤) | 2–5 시간 | 4–7 GiB | 0.5 시간 |
| D1 | host1, RTX 3060 (Push Sand 뒤, 13:45Z 이후, L0 뒤) | 4–9 시간 (decoder 의 transformer 가 더해짐) | 7–11 GiB | 0.5 시간 |
| D2-cloth | 먼저 비는 remote host (mid4 token cache 를 `hanbin5/cloth-sim` 에서 다시 냄 30–45 분, 이 머신 cache 와 V-token) | 6.5–8 시간 | 4.5–6 GiB | 기전 설계 20절의 규칙 (평가는 이 머신의 RTX 3090 Ti) |
| L0-ours (선택) | L0 와 같은 host | 없음 | 2–4 GiB | 0.5 시간 |

- PhyWorld 의 token: host2 는 다른 dataset 설계가 다시 낸 token file 을 함께 쓴다. host1 에는 PhyWorld 의 h5 가 있고 token file 은 없다. host1 의 D1 은 PW-patch 의 PT 처럼 학습 중에 h5 의 frame 에서 token 을 낸다 (disk 를 쓰지 않음, 학습이 느려질 수 있음). host1 에서 token 을 다시 내면 host2 와 같은 code 로 내고 V-token 으로 견준다.
- 권하는 차례: host2 는 PT-C seed 2 → D2 → PT-C seed 3 → D2-TF (D2 의 짝은 seed 2 라 seed 3 을 기다리지 않는다). host1 은 Push Sand → L0 → D1 → L0-ours. D2-cloth 는 D2 가 끝난 뒤 먼저 비는 host.
- L0 는 학습이 없어 가장 먼저 값이 나온다. L0 의 값을 본 뒤에 D1, D2 의 판정 규칙을 바꾸지 않는다.
- 합: GPU 학습 약 16–30 시간 (host 둘, 선택 행 빼고), 0 CU.
- collision 의 어림 (Lab 이 정할 때): collision 설계의 도구로 D2, D1 두 행이면 같은 card 에서 각 4–9 시간에 token pass 가 더해진다.

## 9 Checks

| Check | 통과 | 넘지 못하면 |
|---|---|---|
| V-recipe-D2 | D2 의 config 가 PT-C seed 2 의 config 와 3.1 의 칸 (state, 적분과 gate, 출력 Linear 의 폭과 0.5 · tanh, loss 의 항) 과 시각만 다르다. 함께 쓰는 tensor 의 처음 weight 와 batch 차례가 bit 같다 | 고친다 |
| V-init-D2 | 3.1 | 고친다 |
| V-code | D2 와 D1 의 적분 함수가 같은 입력 (작은 무작위 s_0, s_1, s_2, 고정한 f) 에서 공개 code 의 `LDR.rollout` 의 적분과 상대 1e-6 안 (Coder 가 code 를 고치지 않고 불러 견줌) | 고친다 |
| V-fd | 실제 frame 에서 낸 v, a0_raw 가 따로 계산한 유한 차분과 bit 같다 (one step 과 rollout 의 시작) | 고친다 |
| V-tf | D2-TF 의 step 마다 입력이 실제 frame 의 차분이고, 첫 step 의 loss 항이 같은 weight 의 D2 의 첫 step 의 항과 bit 같다 | 고친다 |
| V-sa (D1) | softmax 의 합이 1, μ 가 [−1, 1] 안, σ > 0. 공 하나를 그린 작은 합성 map 에서 μ 가 공의 중심과 patch 하나 안 | 고친다 |
| V-kp, V-dec (D1) | 4.1 | 그 칸대로 |
| V-read-L0 | 3.4 | L0 은 읽지 않음 |
| V-L0-sha | 받은 checkpoint 와 평가 file 의 sha256 을 적고, `eval.py` 의 부호 없는 parabola OOD pos 가 저자의 0.040 과 0.01 안 | 서술로 적는다 (card 와 library 가 다름) |
| V-token | host 에서 다시 낸 token 의 표본이 이 머신의 같은 frame 의 token 과 상대 1e-2 안 (다른 dataset 설계 6절과 같음) | 다시 낸다 |
| V-frame (D2-cloth) | 기전 설계 32–33절 | 그 절대로 |

## 10 Predictions (Designer, 0절의 값을 본 뒤, Analyst 가 기록한다)

| # | Quantity | 예상 |
|---|---|---|
| 1 | D2 가 gate S 를 넘는다 | 40 % |
| 2 | H-D2 참 | 15 % |
| 3 | D2 의 fast one step class 가 다섯 가운데 넷 이상 follows | 15 % |
| 4 | D1 이 V-kp 와 V-dec 를 넘는다 | 45 % |
| 5 | D1 이 gate S 를 넘는다 (V-kp, V-dec 를 넘은 뒤) | 50 % |
| 6 | H-D1 참 | 25 % |
| 7 | H-TF 참 | 35 % |
| 8 | D2-cloth 가 gate (V-frame 포함) 를 넘는다 | 15 % |
| 9 | L0 의 빠른 쪽 class 가 follows | 55 % |
| 10 | L0 의 빠른 쪽 k = 10 속도가 학습 끝 4 보다 크다 | 75 % |

- 까닭: token 은 공의 자리에 선형이 못 되어 token 의 2 차 차분이 큰 곳은 공이 patch 를 넘는 자리다. 처음 state 의 외삽이 그 자리에서 커지고 잔차가 매 step 그것을 줄여야 한다. 저자의 밀집 latent 판은 parabola 에서 적분의 이득을 내지 못했다 (0.200 대 0.191). D1 은 공 하나의 장면에서 soft-argmax 가 공의 자리를 잡기 쉽지만, decoder 가 범위 밖 자리의 공을 그리는지가 걸림돌이다 (V-dec). L0 는 저자의 OOD 오차가 작아 (0.040) 크게 옮기지는 않았을 것으로 보지만, 부호 없는 평균이라 빠른 쪽만의 값은 모른다. cloth 에서는 PT-B 꼴과 감쇠 판이 G3 를 넘지 못했다.

## 11 Limits

1. seed 하나다. PT-C 는 PhyWorld 에서 seed 0 과 1 이 gate 에서 갈렸다.
2. code 의 dynamics 를 따랐다 (3.0). 논문 Eq. 2 의 3 차 꼴은 하지 않았다. flip, curriculum, VGG loss, 저자의 recipe 는 D1, D2 에 쓰지 않았다.
3. D2 의 f_θ 는 MLP 와 달리 token 사이를 보는 transformer 다. "token 위의 LDR" 을 만들려면 token 사이의 정보가 필요하다.
4. D2 에는 AE 와 pixel rollout loss 가 없다 (encoder 고정, 학습하는 decoder 없음).
5. D1 의 decoder 는 warp 를 token 공간으로 옮긴 판이다. LDR 의 warp renderer 와 같지 않다. 원 논문에 없는 결정이다.
6. 자기 출력 rollout 은 8 step 이다 (저자는 29 까지). PT-C 와 같은 길이로 맞췄다.
7. D2 는 조건 frame 셋을, PT-C 는 anchor 넷의 SG 를 쓴다. rollout 의 시작 frame 이 하나 다르다.
8. PhyWorld 의 짝 (PT-C seed 2) 은 다른 dataset 설계의 run 이다. 그 run 이 gate 를 넘지 못하면 짝이 card 와 token file 이 다른 seed 0 으로 바뀐다.
9. D1 은 바뀌는 칸이 많아 D1 대 D2 의 차를 칸 하나의 몫으로 읽지 못한다.
10. 6절의 "관성 걸음 주장" 은 Designer 가 note 에서 읽은 뜻이다. 초안의 문장과 다를 수 있다.
11. L0 는 그들의 data, 그들의 공 읽기 (빨간 pixel mask), 그들의 해상도로 낸 값이다. 랩의 PhyWorld 행과 같은 표의 같은 칸에 넣지 않고 따로 적는다. class 의 문턱은 3.4 의 공식으로 다시 냈다.
12. L0 의 학습은 좌우 flip 을 썼다. 방향이 다른 공의 값은 판정에 쓰지 않는다.

## 12 Requests, publication and license

### 12.1 Deadline

- 사용자의 말 (사용자 요청) 를 따라 seed 는 하나다. GPU 가 남으면 D2 seed 3 (PT-C seed 3 과 짝) 을 먼저 더한다.

### 12.2 Who does what

- Coder: L0 의 평가 script (공개 `eval.py` 를 고치지 않고 부르고 clip 별 속도를 저장), D2, D2-TF, D1 의 model 과 trainer (PW-patch 와 다른 dataset 설계의 code 를 고치지 않고 부르는 새 file), PW-patch 의 도구로 평가하는 code, D2-cloth (mid4 의 C 의 code 를 부름), 9절의 시험. 값 전에 알릴 것: parameter 수, κ 의 모양, softmax 의 온도, bench.
- Engineer: 기준에 이 설계, 9절의 V.
- Hardware: 8절의 차례와 bench, host1 의 token 길 (학습 중에 낼지, 다시 낼지), L0 의 checkpoint 와 평가 data 받기.
- Analyst: 예측 1–10 의 기록, 봉인 script 에 4.2, 4.3, 5절, 3.4 의 L0 class 공식. D2-cloth 의 V-frame 의 둘째 눈 셈.

### 12.3 Publication and license (Lab 의 물음 4)

- LDR 의 code 는 Adobe Research License (비상업 연구와 교육 전용, 취소될 수 있음) 다. Hugging Face 의 model card 와 dataset card 는 apache-2.0 으로 적혀 있어 code 의 license 와 다르다 (code note 1절).
- LDR 의 code 를 고친 사본이나 그 code 를 포함한 file 을 랩의 공개 GitHub 에 올릴 때는 `LICENSE` 를 함께 두고 "비상업 연구 전용" 을 README 에 적는다. L0 의 평가 script 처럼 LDR 의 code 를 고치지 않고 부르기만 하는 file 은 LDR 의 code 를 싣지 않고, 저장소 주소와 commit 을 적는다.
- 랩이 새로 쓰는 code (D1, D2 의 적분과 gate) 는 code note 에 적힌 식에서 다시 쓰고, LDR 의 code 를 복사하지 않는다. V-code 는 LDR 의 code 를 불러서 견주고, 그 시험 file 도 LDR 의 code 를 싣지 않는다. 이 판단은 법률 검토가 아니다 (code note 의 같은 단서).
- LDR 의 checkpoint 와 data 는 랩의 공개 Hugging Face repo 에 다시 올리지 않는다. 받은 곳 (`haodongli/LDR`) 과 sha256 만 적는다. L0 의 평가 출력 (clip 별 속도, 영상) 은 출처와 함께 올릴 수 있다.

## 13 L0 quantities, exactly, and the host2 order (2026-12-08T07:48:48 UTC, Analyst 의 물음, 논문 탐색의 code 대조, Lab 의 결정, 값 전)

1–12절의 판정, 문턱, 예측은 바뀌지 않는다. 3.4 의 L0 를 code 에 맞춰 고치고 (논문 탐색 세션이 공개 code 와 대조한 결과, code note 4.2 끝, 2026-12-08T07:45:39Z), 8절의 host2 차례를 바꾼다.

### 13.1 How L0 is run (3.4 의 "eval.py 로 평가" 를 바꿔 읽는다)

- 공개 `eval.py` 의 `evaluate_split` 은 clip 별 속도를 버리고 pos, rad 의 평균만 낸다. clip 별 속도는 `ldr/metrics.py` 의 `evaluate_xy(mode='all')` 가 돌려준다.
- 정함: 작은 driver 가 `evaluate_split` 의 loop 와 같은 차례 (bilinear resize, `gen`, GT 의 y 를 10 − y 로 뒤집기) 로 `gen` 과 `evaluate_xy` 를 부른다. LDR 의 code 는 고치지 않는다.
- checkpoint 는 driver 가 `torch.load(weights_only=True)` 로 열고 `build_ldr(num_pred=29, width=256, accel_scale=0.5, n_kp=16, warp_flow_res=64, kappa_init=0.15)` 에 `load_state_dict` 로 넣는다 (`eval.py` 의 `weights_only=False` 를 쓰지 않는다). mp4 를 푸는 데 imageio 의 ffmpeg plugin 을 쓴다 (code 의 `environment.yml` 의 판).

### 13.2 L0 quantities

- 나눔: 초기 속도와 반지름은 평가 file 의 `init_streams` 에서 읽는다 (parabola 는 init[0] 반지름, init[1] 초기 속도). split 목록은 ID 여부만 준다. 빠른 쪽, 느린 쪽, 범위 안의 경계는 3.4 와 같다 (\|init[1]\| > 4, < 1, 그 사이).
- 속도의 차례: `x_vel` 은 frame 3 부터 GT 의 공이 화면 안에 온전한 frame 의 위치 차를 0.1 로 나눈 값이다. 첫 값은 frame 3 → 4 다. 이 설계의 k 는 차분의 차례다: k = 1 은 frame 3 → 4, k = 10 은 frame 12 → 13 이다 (3.4 의 "frame 3–12 (k = 1–10)" 을 이 줄로 바꿔 읽는다).
- 쪽 평균: 빠른 쪽 clip 마다 쓸 수 있는 k (1–10) 의 v_pred · sign(v_GT) 를 평균하고, 그 clip 값들을 평균한다 (Analyst 가 읽은 뜻과 같다).
- slope: 같은 clip 값을 \|v_GT\| 에 OLS 로 맞춘 기울기다.
- k = 10 속도 (예측 10): 빠른 쪽 clip 들의 k = 10 값의 평균이다.
- 화면을 나간 frame: GT 의 공이 화면 안에 온전한 frame 만 쓴다. 쓸 수 있는 k 가 셋보다 적은 clip 은 쪽 평균과 slope 에서 뺀다. k = 10 을 쓸 수 없는 clip 은 k = 10 속도에서 뺀다. 뺀 clip 의 수를 쪽마다 적는다.
- 쪽에서 쓸 수 있는 clip 이 그 쪽의 절반보다 적으면 그 쪽의 class 와 예측 9, 10 은 "읽지 않음 (화면 밖)" 이다.
- 예측 mask 가 빈 frame: `metrics.py` 는 x 에 10 을 넣는다. 이 frame 의 차분은 속도에서 뺀다. 빈 frame 의 수를 적는다.

### 13.3 V-read-L0 (3.4 의 확인에 하나를 더한다)

- GT 위치의 차분을 0.1 로 나눈 가로 속도가 init[1] 과 쪽마다 평균 0.05 안이다. 이 확인으로 frame 간격과 단위가 함께 확인된다. 3.4 의 확인 (GT frame 을 `metrics.py` 로 읽은 속도가 GT 와 맞음) 과 둘 다 넘어야 L0 를 읽는다.

### 13.4 host2 order

- host2 의 차례 (Lab 의 결정, 8절의 줄을 이 줄로 바꿔 읽는다): PT-C seed 2 → PT-C seed 3 → D2 → D2-TF. 도는 사슬을 끊지 않으려고 바꾼다. D2 의 짝은 PT-C seed 2 로 바뀌지 않고 판정에 닿지 않는다.

## 14 The chapter-1 claim, read from the draft (2026-12-08T07:48:48 UTC, Paper 가 보낸 1장의 문장 (Lab 이 전함), 값 전)

6절의 읽기는 1장의 문장과 세 곳이 달랐다. 6절의 줄은 지우지 않고 이 절로 바꿔 읽는다. 판정 규칙 (4절) 과 논문의 말 (5절), 예측은 바뀌지 않는다.

### 14.1 What chapter 1 says (Paper 의 요약)

- 결론: 위치 갱신이 운동량에 선형인 predictor 는 LeWM 표현 위에서 빠른 공을 따라가지만 (K5 B, follows), DINOv2 위에서는 between 이다 (K6 mean-B). 범위 밖 속도는 predictor 의 구조와 encoder 가 함께 정한다.
- 주장 4: MLP T 는 범위 밖에서 포화하고 quadratic T 는 선형으로 이어진다. 그 차이가 이차 T 에서 온다는 것은 해석 (서술) 이다.
- 범위: "관성 (등속 성분) 을 범위 밖으로 옮긴다" 까지다.

### 14.2 Where section 6 was wrong

1. 6절은 1장을 "학습하지 않은 고정 연산이 값을 운반한다" 로 읽었다. 1장의 주장은 "위치 갱신이 운동량에 선형" 이고, K5 B 의 dq/dt = LᵀL p 에서 L 은 학습한 행렬이다. 6절이 쓴 문장은 Lab 의 해석 note (`notes/ood_pull_solution_directions.md` 7절) 의 일반 문장이고 1장의 문장이 아니다.
2. 6절은 PT-C 의 q + p 걸음을 1장의 주장에 넣었다. PT-C 는 1장에 들어 있지 않다 (PhyWorld 의 PT-C 는 결론이 없고, PT-C 는 2장 쪽이다).
3. 6절은 1장의 encoder 조건 (LeWM 에서 follows, DINOv2 에서 between) 을 빠뜨렸다.

### 14.3 How the results connect to chapter 1 (6절을 바꿔 읽는다)

- LDR 과 1장의 꼴: LDR 의 위치 갱신 ŝ ← ŝ + v 도 속도에 선형이다. 1장의 꼴과 다른 점은 둘이다. (가) 계수가 1 로 고정이다 (1장은 LᵀL 을 배운다). (나) 속도는 조건 frame 의 차분이고 학습한 운동량이 못 된다. 이 둘은 LDR 과 1장의 차이로 적는다. 잔차 가속의 tanh 는 속도를 다음 step 으로 넘기는 갱신 밖에 있어, 1장 주장 4 의 MLP T 의 포화와 같은 자리가 못 된다 (서술).
- 1장과 견주는 행은 K6 mean-B (DINOv2, between) 와 K5 B (LeWM, follows) 다. D2 와 D1 은 DINOv2 위의 행이라 K6 mean-B 의 class 와 나란히 적는다 (서술, 4.2 의 "함께 적는 것" 에 이미 있음).
  - D2 나 D1 이 between 이나 pulled: 1장의 encoder 조건 (DINOv2 에서는 between) 과 같은 쪽이다. 계수를 고정해도 DINOv2 위에서는 빠른 공을 따라가지 못했다고 1장의 서술에 붙일 수 있다.
  - D2 나 D1 이 follows (다섯 가운데 넷 이상): DINOv2 위에서도 속도에 선형인 위치 갱신이 빠른 공을 따라간 판이 생긴다. 1장의 "DINOv2 위에서는 between" 을 "K6 의 꼴 (token 평균, 학습한 L) 에서는 between" 으로 좁혀야 한다. D1 만 follows 이면 그 차이는 latent 의 좌표 (keypoint) 에서 오고, 1장의 "encoder 가 함께 정한다" 에 "같은 encoder 에서도 predictor 가 쓰는 좌표가 정한다" 를 더할 근거가 된다 (서술, seed 하나).
- L0 는 LDR 의 scratch encoder 와 고정 계수의 행이다. follows 면 1장의 LeWM 쪽 결과와 같은 쪽의 문헌 근거로 서술에 적는다. 1장의 범위 ("관성을 옮긴다") 를 넘는 말은 쓰지 않는다.
- D2 대 PT-C (H-D2) 와 D2-TF 대 D2 (H-TF) 는 2장 쪽의 견줌이다. 1장의 문장에 넣지 않는다.
- D2-cloth 는 1장과 상관없는 서술이다.

## 15 Units of κ and the tanh width on tokens, and the code facts (2026-12-08T07:48:48 UTC, 논문 탐색의 code 대조, Lab 의 부탁, 값 전)

1–14절의 판정, 문턱, 예측은 바뀌지 않는다. 3.1 과 3.2 의 칸 몇을 이 절의 줄로 바꿔 읽는다.

### 15.1 The problem

- code 의 κ 처음 값 0.15 와 잔차의 폭 0.5 는 LDR 의 latent 좌표 ([−1, 1]) 의 단위다. 그 좌표에서 속도 4 인 공은 frame 마다 약 0.08 움직인다 (논문 탐색의 계산).
- 표준화한 token 에서는 공이 지나는 patch 의 2 차 차분이 0.5 를 넘을 수 있다. a0 는 rollout 내내 고정이고 잔차는 step 마다 성분당 ±0.5 까지만 고칠 수 있다. 필요한 가속이 0.5 를 넘는 성분은 구조상 맞출 수 없다. 이대로면 D2 가 gate S 를 넘지 못할 때 그 까닭이 적분의 꼴인지 폭의 단위인지 가를 수 없다.

### 15.2 Rule (값 전, data 가 정하는 칸)

- 통계: 학습 split 의 범위 안 clip 에서, 표준화한 token 의 2 차 차분 \|q_t − 2 q_{t−1} + q_{t−2}\| 를 모든 성분, 모든 token, clip 안의 모든 t 에 걸쳐 모은다. 학습 split 의 clip 가운데 `default_rng(0)` 으로 고른 2,000 개를 쓴다. 평가 file 과 범위 밖 값은 쓰지 않는다.
- 폭: A = 그 분포의 99 번째 분위수. D2 의 잔차는 A · tanh(f) 다 (3.1 의 0.5 · tanh 를 바꿔 읽는다).
- κ 의 처음 값: κ_0 = 0.3 A (code 의 κ ÷ 폭 = 0.15 ÷ 0.5 = 0.3 을 지킨다).
- 까닭: 잔차가 범위 안에서 필요한 가속의 99 % 를 덮게 한다. code 의 두 상수의 비를 지켜 gate 의 뜻 (폭에 견주어 작은 2 차 차분을 0 쪽으로 줄임) 을 바꾸지 않는다.
- 기록: A, κ_0, 2,000 clip 의 목록 sha, 0.5 와 0.15 를 넘는 성분의 비율을 data 칸으로 적는다 (`runs/ldr/d2_units.json`). 이 값은 D2 를 학습하기 전에 내고, Engineer 가 V 한다.
- D2-TF 는 D2 의 A, κ_0 을 함께 쓴다. D2-cloth 는 같은 규칙을 mid4 학습 목록의 token 에서 따로 낸다.
- D1 은 latent 가 [−1, 1] 좌표라 code 의 상수 (0.5, 0.15) 를 바꾸지 않는다.

### 15.3 The unchanged version (D2-raw)

- D2-raw (LDR 단위의 0.5 와 0.15 를 바꾸지 않은 판) 는 서술 행으로 한다. host2 의 차례에서 D2-TF 뒤에 넣고, 마감 안에 card 가 남지 않으면 하지 않는다.
- 쓰임: D2 와 D2-raw 의 차는 "폭의 단위" 가 얼마나 결과를 바꾸는지를 보여 준다 (서술). 판정 (H-D2) 은 D2 로만 낸다.

### 15.4 D1 decoder: Gaussian maps

- code 는 σ 를 0.04 아래로 자르고 64 × 64 격자에 Gaussian 을 그린다. 14 × 14 격자의 간격은 2 ÷ 13 = 0.154 라서, σ 가 그보다 작으면 Gaussian 이 격자점 사이에서 0 에 가까워진다.
- 정함: Gaussian 을 56 × 56 격자 (patch 마다 4 × 4) 에 σ 의 아래 끝 0.04 로 그리고, 4 × 4 평균으로 14 × 14 에 줄인다.
- decoder 의 입력: code 와 같게 목표 Gaussian 에서 조건 Gaussian 을 뺀 map (keypoint 16 개) 을 q_ref 에 붙인다 (384 + 16). 3.2 의 "둘을 따로 붙임 (384 + 32)" 을 이 줄로 바꿔 읽는다.

### 15.5 Code facts (Coder 의 확인을 받는다)

- κ 는 scalar 하나다 (log_κ 는 0 차원). gate 는 성분마다 쓰고 κ 는 모든 성분이 함께 쓴다.
- soft-argmax 에 온도가 없다 (행 평균과 열 평균의 softmax, 격자 linspace(−1, 1)). σ = √(0.5 (var_x + var_y) + 1e-6).
- f 의 입력은 갱신 전의 [s, v] 다. 차례는 v ← v + a0 + 폭 · tanh(f), s ← s + v 로 3.1 과 같다.
- L_lat 은 target 쪽만 gradient 를 멈춘다. ŝ 쪽은 조건 latent 를 거쳐 head 로 gradient 가 간다. 3.2 의 L_lat 은 이 뜻으로 읽는다.

### 15.6 V-code (9절의 줄을 바꿔 읽는다)

- D1: f 의 MLP weight 를 `LDR.rollout` 의 `_residual` 과 같게 놓고, 같은 입력에서 rollout 이 상대 1e-6 안이다.
- D2: f 가 transformer 라서 f = 0 의 적분을 `LDR.rollout` 과 견준다. 0 이 아닌 f 는 instance 의 `_residual` 을 실행 중에 바꿔 넣어 견준다 (LDR 의 source 는 고치지 않는다). 폭 A 와 κ 는 같은 값으로 놓는다.

### 15.7 Words

- 사용자가 문서에서 쓰지 말라고 한 낱말 (몫, 나르다, 외삽, 서다) 이 1–12절에 있다. 그 줄은 지우지 않는다. "몫" 은 "어느 부분이 그 차이를 만드는가", "나르다" 는 "다음 step 으로 넘긴다", "외삽" 은 "같은 가속으로 다음 frame 을 내는 것", "서지만" 은 "맞지만" 으로 읽는다. 13절부터는 쓰지 않는다.

## 16 Card differences ignored (2026-12-08T09:18:22 UTC, 사용자의 말 (Lab 이 전함), Lab 의 결정, 새 run 의 값 전)

1–15절의 판정, 문턱, 예측은 바뀌지 않는다.

- 사용자의 말: (사용자 요청). Lab 은 이 말이 기전 실험 하나에 한정되지 않는다고 전했다 (기전 설계 44–45절과 같은 결정).
- 바꿔 읽는 줄 (그 절은 고치지 않는다):
  - 2절: PT-C seed 2 가 gate S 를 넘지 못해 짝을 seed 0 (host4) 으로 바꿀 때, "card 와 token file 의 차를 단서로 적는다" 는 "token file 의 차를 단서로 적는다" 로 읽는다. card 는 run 기록에만 적는다.
  - 8절의 D2-cloth 평가의 "기전 설계 20절의 규칙" 은 기전 설계 44.1 로 바꿔 읽은 20절이다 (판정 문장에 card 를 적지 않는다).
  - 9절 V-L0-sha 의 "(card 와 library 가 다름)" 은 서술의 까닭으로 남지만, L0 의 서술 문장에 card 를 적지 않는다.
  - 11절 한계 8 의 "card 와 token file 이 다른 seed 0" 은 "token file 이 다른 seed 0" 으로 읽는다.
- 바뀌지 않는 것: 3.5 의 recipe 칸과 9절의 확인 (V-recipe-D2, V-token 등). token file 이 다른 것은 data 의 차라서 단서로 남긴다.
- card 와 torch 의 판은 run 의 `run.json`, `env.txt` 와 Engineer 의 기록에 남긴다.

## 17 D1: five cells the design did not fix (2026-12-08T11:11:53 UTC, Coder 의 알림, D1 의 값 전)

1–16절의 판정, 문턱, 예측은 바뀌지 않는다. Coder 가 D1 (3.2, 15.4–15.5) 의 code 를 쓰며 정한 칸 다섯을 받는다.

1. decoder 의 출력 Linear (394 → 384) 의 처음 weight 와 bias 는 0 이다. 처음 decoder 는 q̂ = q_ref (마지막 조건 frame 의 copy) 를 낸다. f 의 마지막 층 0 과 같은 뜻이다. 받는다.
2. L_ae 의 frame: clip 의 frame 4–11 (L_roll 의 목표 frame 과 같음), q_ref 는 frame 3. 받는다.
3. 56 × 56 격자의 자리 (15.4): patch c 의 네 점을 (c + (u + 0.5) ÷ 4 − 0.5) · 2 ÷ 13 − 1 (u = 0–3) 에 놓는다. 네 점의 평균이 14 격자의 patch 중심 linspace(−1, 1, 14) 와 같다. 받는다.
4. 처음 weight 의 차례: `torch.manual_seed(seed)` 뒤 head, f, decoder (Linear, core, Linear), log_κ. 받는다.
5. token 의 격자 차례: token i 는 행 i // 14 (y), 열 i % 14 (x). DINOv2 의 patch 차례와 같아야 한다. V-sa (9절) 의 합성 map 시험에서 이 차례로 공의 중심이 맞는지 본다. 받는다.

- decoder 의 core 는 PT-C 꼴의 ViT 를 깊이 2, head 8 로 쓰고, dim_head 64 와 mlp 2048 은 PT-C 의 값이다. 받는다.
- V-code (15.6) 는 LDR 의 공개 code 를 불러야 하므로, 사용자의 허락 전에는 실행하지 않는다. 그 전에는 D1 의 적분이 code note 의 식과 같은지를 V-init 꼴의 시험 (f = 0 의 두 줄을 따로 계산한 값과 상대 1e-6) 으로만 본다. 허락 뒤에 V-code 를 더한다.

## 18 Deadline: D2-cloth removed, and the host2 order after seed 3 left (2026-12-08T11:58:36 UTC, 사용자의 말 (Lab 이 전함), Lab 의 결정, 새 run 의 값 전)

1–17절의 판정, 문턱은 바뀌지 않는다.

- 사용자의 말 (2026-12-08, Lab 이 전함): (사용자 요청). 마감은 2026-12-09 다.
- D2-cloth 를 하지 않는다. 4.3 의 cloth 판정과 5절의 cloth 문장, 6절의 cloth 줄, 예측 8 은 "읽지 못함 (마감)" 이다. 논문의 LDR 비교는 PhyWorld 만이다.
- host2 의 차례 (13.4 를 바꿔 읽음): 다른 dataset 설계의 PhyWorld PT-C seed 3 을 뺐으므로 (그 설계 15절) PT-C seed 2 → D2 → D2-TF → D2-raw (card 가 남으면) 다. D2 의 짝은 PT-C seed 2 로 바뀌지 않는다.

## 19 Evaluation on any free GPU during the deadline (2026-12-08T12:57:36 UTC, 사용자의 말 (Lab 이 전함), Lab 의 결정, 새 값 전)

앞 절의 판정, 문턱은 바뀌지 않는다. 사용자의 말: (사용자 요청).

- 마감 (2026-12-09T02:00Z) 동안 평가와 학습을 같은 card 종류에서 하라는 줄 (8절의 평가 card, 16절) 을 쓰지 않는다. 평가는 비는 GPU (RTX 3090 Ti, RTX 3090, RTX 3060) 에서 한다. card 는 run 기록에만 적는다.
- code, decoder 쌍 (나 측정 도구), episode, checkpoint 가 같은지의 확인은 바뀌지 않는다.
- 한계에 더한다: 같은 견줌 안의 두 행이 다른 card 에서 평가될 수 있다. card 사이의 차는 token 의 상대 1e-3 안팎으로 표시의 문턱보다 훨씬 작다고 보지만, 이 시험 안에서 확인하지 않았다.

## 20 D2-cloth back as a verdict row (2026-12-08T15:56:13 UTC, 사용자의 말 (Lab 이 전함), Lab 의 결정, D2-cloth 의 값 전)

1–19절의 판정, 문턱은 바뀌지 않는다. 18절의 "D2-cloth 를 하지 않는다" 를 이 절로 바꿔 읽는다.

- 사용자의 말 (Lab 이 전함): (사용자 요청). 마감이 2026-12-09T06:00Z 로 늦어졌다 (run 은 04:00Z 까지).
- 정함: D2-cloth 를 4.3 의 규칙대로 판정 행으로 되돌린다. 4.3 의 하는 조건 (PhyWorld 의 D2 가 학습 발산 없이 끝남), 도구와 gate (mid4 설계 6.1 의 G1–G3 와 기전 설계 32–33절의 V-frame 두 눈 셈, 다섯 가운데 넷 이상), 판정 양 (4.2 배의 u 를 C 세 seed 와 기전 설계 4.1 의 표시로), 문장은 바뀌지 않는다. 5절의 cloth 문장, 6절의 cloth 줄 (서술), 7절의 cloth 영상, 예측 8 을 되살린다.
- 자리: 이 머신의 GPU 0 (RTX 3090 Ti). R1b 평가가 끝난 뒤 (Lab 의 어림 2026-12-08T17:20Z. 시각이 아닌 R1b 의 끝 file 로 정한다) 시작한다. 학습 3–4 시간 (Lab 의 어림, 8절의 3060 어림 6.5–8 시간보다 짧음), 평가도 GPU 0. token 은 이 머신의 mid4 token cache (C 와 같은 것) 를 쓴다. 8절의 "remote host 에서 cache 를 다시 냄" 은 쓰지 않는다.
- 마감: 학습, 평가, V-frame 두 눈 셈이 2026-12-09T04:00Z 까지 끝나지 않으면 D2-cloth 는 "판정 없음 (마감)" 이다. 판정 규칙은 마감 뒤에도 바뀌지 않는다.
- V-code: PhyWorld D2 의 V-code (`runs/ldr/pw/v_code.json`, 통과) 가 D2-cloth 의 dynamics (같은 3.1 의 code, mid4 token 에서 15.2 의 규칙으로 따로 낸 A 와 κ_0) 를 덮는지 Engineer 가 본다. 덮지 못하면 cloth 용 V-code (같은 시험을 mid4 token 의 표본으로) 를 Coder 가 더하고 Engineer 가 학습 전에 본다.
- 노출: 18절 뒤에 Designer 는 PhyWorld D2 의 진행과 기전 설계의 판정 (E4 의 "덜 옮긴다", 후보 L, V, F, R 거짓) 을 보았다. D2-cloth 의 값은 아무도 보지 않았다. 예측 8 (15 %) 은 바꾸지 않는다.

## 21 The cloth V-code is in the code's tests (2026-12-08T16:04:49 UTC, Lab 의 알림, D2-cloth 의 값 전)

1–20절의 판정, 문턱은 바뀌지 않는다.

- 20절의 "cloth 용 V-code" 는 따로 file 이 없다. D2-cloth code (ca6019f4) 의 시험 안에 있고 (ldr_d2_cloth 의 rollout 과 one step 을 통과한 ldr_d2 와 같은 입력, 같은 고정 f, (A, 0.3A) 에서 상대 1e-6 으로 견줌), Engineer 가 자기 세션에서 12/12 로 다시 돌려 기록했다. 20절의 V-code 는 이 Engineer 기록으로 채운 것으로 읽는다.
- Analyst 의 봉인 script 는 v6 없이 v5 로 D2-cloth 를 읽는다 (Lab).

## 22 D2 with a second seed (2026-12-09T02:47:27 UTC, 사용자의 말 (Lab 이 전함), Lab 의 부탁, 새 run 의 값 전)

1–21절의 판정, 문턱은 바뀌지 않는다. D2 (PhyWorld) 의 둘째 seed 를 더하고, 그 결과로 H-D2, H-D1, H-TF 를 다시 읽는 법을 정한다.

### 22.0 Exposure and why

- Designer 는 D2 seed 2 의 gate S 0 / 5 (result 4절), D1, D2-TF, PT-C seed 0 과 2 의 값을 보았다. 둘째 seed 의 값은 아무도 보지 않았다.
- 물음 (Lab): D2 가 gate S 를 넘지 못한 것이 seed 의 운인가.

### 22.1 Row

- D2 seed 0. 3.1 의 dynamics, 4절의 recipe 와 평가 법은 seed 2 와 같다.
- 자리와 token file: PT-C seed 0 이 학습한 host (host4) 의 token file 과 `token_stats.npz` 로 학습한다. 까닭: 2절의 짝 법 (같은 seed 면 batch 차례와 함께 쓰는 부분의 처음 weight 가 bit 같음) 대로 D2 seed 0 과 PT-C seed 0 이 dynamics 의 꼴만 다른 짝이 된다. 5.1 에서 짝이 PT-C seed 0 으로 바뀌었으므로 이 짝이 설계의 짝이다.
- 한계: seed 0 과 seed 2 는 token file 과 host 가 다르다. 두 seed 의 차에는 seed 의 차와 함께 token file 의 차가 섞인다 (다른 dataset 설계의 V-token 범위 안).
- V-pair-D2s0: D2 seed 0 의 config 가 D2 seed 2 와 seed, host, token 경로만 다르고, 처음 weight 의 함께 쓰는 부분이 PT-C seed 0 과 bit 같다 (Engineer).

### 22.2 How the verdicts are read again

- gate S 는 4.1 대로 (다섯 가운데 넷).
- D2 seed 0 이 gate S 를 넘지 못하면:
  - H-D2: 거짓 (바뀌지 않음). 문장에 "(D2 는 두 seed 모두 gate S 를 넘지 못함)" 을 붙인다. "seed 의 운" 으로 보기 어렵다는 서술을 쓸 수 있다 (seed 둘).
  - H-D1, H-TF: 가르지 못함 (바뀌지 않음, 짝 D2 의 gate).
- D2 seed 0 이 gate S 를 넘으면:
  - H-D2: D2 seed 0 대 PT-C seed 0 을 4.2 의 표시로 낸다. 판정은 두 seed 를 함께 본다.
    - seed 0 의 표시가 "더 따라간다" 이면: 가르지 못함 (seed 사이에 갈림: seed 2 는 gate 를 넘지 못함, seed 0 은 더 따라감). 문장에 두 seed 의 결과를 함께 적는다.
    - seed 0 의 표시가 "다르지 않다" 나 "덜 따라간다" 이면: 거짓 (두 seed 모두 참의 줄에 닿지 않음). 문장에 seed 0 의 표시를 적는다.
    - 그 밖 (가르지 못함): 거짓을 지우지 않고 "가르지 못함 (seed 0), gate (seed 2)" 를 서술로 적는다. 4.2 의 표에서 seed 2 만으로 거짓이었으므로, seed 0 이 참의 줄에 닿지 않는 한 거짓으로 남는다.
  - H-D1: D1 은 seed 2 하나다. 4.2 의 짝 (같은 seed 의 D1 대 D2) 이 seed 2 에서 D2 의 gate 로 읽히지 않으므로 H-D1 은 가르지 못함으로 남는다. D1 seed 2 − D2 seed 0 을 서술로 적는다 (seed 가 다름).
  - H-TF: D2-TF 는 seed 2 하나다. 같은 이유로 가르지 못함으로 남고, D2-TF seed 2 − D2 seed 0 을 서술로 적는다.
- 서술: D2 seed 0 의 class (다섯), 빠른 공 one step 과 rollout k = 10 의 평균, PT-C seed 0 과 DINO-WM 의 값을 함께 적는다.

### 22.3 Predictions (Designer, 22.0 의 값을 본 뒤, Analyst 가 기록한다)

| # | Quantity | 예상 |
|---|---|---|
| 11 | D2 seed 0 이 gate S 를 넘는다 | 25 % |
| 12 | D2 seed 0 이 gate S 를 넘고, D2 seed 0 대 PT-C seed 0 의 rollout 이 "더 따라간다" | 5 % |

## Record

- 2026-12-08T07:42:27 UTC: 썼다 (사용자의 말 둘 (Paper 를 거쳐), Lab 의 부탁 둘, 논문 탐색 세션의 code note. 0절의 값을 본 뒤, 새 run 의 값 전).
- 2026-12-08T07:48:48 UTC: 13–15절을 더했다 (13: L0 를 eval.py 대신 gen 과 evaluate_xy 를 부르는 driver 로, k 는 차분의 차례 (k = 10 은 frame 12 → 13), 화면을 나간 frame 과 빈 mask 의 규칙, V-read-L0 에 init[1] 확인, host2 차례 PT-C s2 → s3 → D2 → D2-TF. 14: 1장의 문장 (Paper) 으로 6절을 바꿔 읽음. 15: D2 의 폭 A = 학습 token 2 차 차분의 99 번째 분위수, κ_0 = 0.3 A, D2-raw 는 서술 행, D1 의 Gaussian 56 격자와 차 map, code 의 사실, V-code. Analyst, 논문 탐색, Paper, Lab. 새 run 의 값 전). 1–12절의 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `2c8100d1752ad463` 다.
- 2026-12-08T09:18:22 UTC: 16절을 더했다 (card 차이는 무시: 2절, 8절, 9절 V-L0-sha, 한계 8 의 card 줄을 run 기록으로, token file 의 차는 남김. 사용자의 말, Lab 의 결정, 새 run 의 값 전). 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `88ce5eb287dbca12` 다.
- 2026-12-08T11:11:53 UTC: 17절을 더했다 (D1 의 칸 다섯을 받음: decoder 출력 0, L_ae frame 4–11, 56 격자의 자리, 처음 weight 차례, token 격자 차례. V-code 는 사용자의 허락 뒤. Coder 의 알림, D1 의 값 전). 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `d4179117ad0652af` 다.
- 2026-12-08T11:58:36 UTC: 18절을 더했다 (마감: D2-cloth 를 뺌, host2 차례 PT-C s2 → D2 → D2-TF → D2-raw. 사용자의 말 (Lab 이 전함), Lab 의 결정, 새 run 의 값 전). 앞 판은 sha256 `ed6d8f5ca390086c` 다.
- 2026-12-08T12:57:36 UTC: 19절을 더했다 (마감 동안 평가는 비는 GPU 에서, card 는 run 기록에만, 같음 확인은 그대로, 한계에 card 섞임. 사용자의 말, Lab 의 결정). 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `4a657019831c2a99` 다.
- 2026-12-08T15:56:13 UTC: 20절을 더했다 (D2-cloth 를 4.3 의 판정 행으로 되돌림, GPU 0 에서 R1b 평가 뒤, 04:00Z 의 마감 규칙, V-code 를 Engineer 가 봄. 사용자의 말 (Lab 이 전함), Lab 의 결정, D2-cloth 의 값 전). 1–19절의 판정, 문턱은 바뀌지 않았다. 앞 판은 sha256 `320849333ec85072` 다.
- 2026-12-08T16:04:49 UTC: 21절을 더했다 (D2-cloth 의 cloth V-code 는 code ca6019f4 의 시험 안, Engineer 의 12/12 기록으로 20절을 채움, 봉인 script v5. Lab 의 알림, D2-cloth 의 값 전). 1–20절의 판정, 문턱은 바뀌지 않았다. 앞 판은 sha256 `d853ade9d0bce287` 다.
- 2026-12-09T02:47:27 UTC: 22절을 더했다 (D2 seed 0 을 host4 의 PT-C seed 0 token 으로, 넘지 못하면 H-D2 거짓 (두 seed), 넘으면 seed 0 짝의 표시로 H-D2 를 다시 읽고 H-D1, H-TF 는 가르지 못함으로 남음, 예측 11–12. 사용자의 말, Lab 의 부탁, 새 run 의 값 전). 1–21절의 판정, 문턱은 바뀌지 않았다. 앞 판은 sha256 `894ccb45f6fd65e9` 다.
