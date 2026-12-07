# Design: LC6-patch, a LeHami predictor on the 196 patch tokens of frozen DINOv2 (cloth)

- 작성: Designer, 2026-11-30 14:39:47 UTC (`date -u`). 값 전이다. 이 시각에 이 시험의 code, 학습, 출력은 없다.
- 요청: Lab 의 message (2026-11-30). 사용자가 LeHami 세션에서 고정 DINOv2 encoder 를 써야 하는 것이 아닌지 물었다 (Lab 이 전함. Designer 는 transcript 를 열어 보지 않았다). Lab 이 정해 달라고 한 것은 여섯이다. token 마다 q, p 를 놓는지 projector 로 줄이는지, DINO-WM predictor 꼴의 비교 행, seed 둘, 판정 규칙, 예측, local RTX 3090 두 장 기준의 비용.
- LeHami 가 code 의 사실과 권고를 보냈다 (message, 2026-11-30. 출처는 `lehami` 저장소 f90a3b1 의 `ham_flow.py`, `results/lehami_phyworld/lh_common.py`, `results/lehami_lc6/README_lc6.md`). 권고는 token 마다 q, p 를 놓고 frameskip 5 로 하는 쪽이다. 이 설계는 그 권고를 받고 대조 둘 (free 꼴, vector 하나) 을 더한다.
- 읽은 기록: `notes/lehami.md` (읽은 판 sha256 앞 16 자 `254f2e8c17d30382`) 의 LC6, LC6 결과, LC-fs, LC-long 결과 절. LC 의 측정 문서 `../20261128_lehami_cloth_measure/measure.md` (`43fd3bb025fd25b2`). 고정 token 실험의 `../20261126_fixed_context_token/stage0.md` (`f73e5edb8fb13ddb`). readout 진단의 `../20261130_lc_readout_split/design.md` (`1b716f22a88c372a`) 10절. `results/lehami_lcfs/README_lcfs.md`.
- 먼저 읽을 곳: 3절 (arm), 6절 (판정 규칙), 9절 (비용과 시간 규칙), 12절 (Lab 이 정할 것).
- Designer 가 낸 산수는 "Designer 계산", 해석은 "Designer 의 읽기" 라고 적는다.

## 1 What is already measured

| Model | Latent | Predictor | Frame interval | 범위 안의 결과 | Source |
|---|---|---|---|---|---|
| LC6 (CLS-A, CLS-B, mean-A, mean-B) | 고정 DINOv2 의 vector 하나 (CLS 나 token 평균) 를 projector 로 q 96 차원 | LeHami (A 는 MLP T, B 는 quadratic T) | raw (frameskip 1) | gate 를 넘지 못함. G3 는 넷 모두 0/10 (E1 0.77–0.94, copy 는 1). G2 는 0, 0, 2, 0 | note 의 LC6 결과 |
| DINO-WM all9-lr | 고정 DINOv2 의 token 196 개 | ViT (teacher forcing, history 1) | frameskip 5 | 자기 decoder 로 낸 e 가 가운데 크기 0.045–0.087, 0.26 배 0.150, 2.48 배 0.026. E1 0.319–0.460 | measure.md 3절 |
| 고정 token 실험의 C2 | 고정 DINOv2 의 token 196 개 | 같은 ViT 에 context token, 자기 출력 8 step 의 loss | frameskip 5 | E1 이 teacher forcing 의 C0 보다 아홉 크기에서 0.059–0.073 크다 | stage0.md |
| LC-long 의 LeWM | 함께 학습한 ViT-tiny 의 vector 하나 | LeWM | raw | G2 10/10, G3 10/10, G1 0/10 | note 의 LC-long 결과 |

- LC6 과 DINO-WM all9-lr 사이에는 셋이 함께 다르다. latent 가 vector 하나다. frame 간격이 raw 다. predictor 의 꼴이 다르다. 어느 것이 LC6 의 실패의 자리인지 LC6 의 값으로는 가르지 못한다 (note 의 해석도 같다).
- LC-fs (frameskip 5 의 LeWM 과 LeHami) 는 실행 중이고 값이 없다.
- PhyWorld 에서는 고정 DINOv2 의 vector 하나 위의 LeHami 가 범위 안 gate 를 넘었다 (note 의 K6).

## 2 Question and hypotheses

물음은 셋이다.

1. cloth 에서 고정 DINOv2 의 token 196 개 위에 LeHami predictor 를 놓으면 범위 안 gate 를 넘는가.
2. LC6 이 움직임을 배우지 못한 것은 vector 하나로 줄여서인가.
3. gate 를 넘으면 범위 밖 크기의 당김이 같은 recipe 의 free 꼴보다 작은가.

| Hypothesis | 그림 | 가르는 측정 |
|---|---|---|
| H-gate | token 위의 LeHami 가 범위 안에서 크기를 지키고 움직임을 맞힌다 | PT-A, PT-B 의 gate |
| H-token | 같은 predictor 와 recipe 에서 token 196 개는 움직임을 배우고 vector 하나는 배우지 못한다 | PT 와 PV 의 G3 |
| H-form | free 꼴은 gate 를 넘고 Hamiltonian 꼴은 넘지 못한다 | PT-C 와 PT-A, PT-B 의 gate |
| H-out | gate 를 넘은 Hamiltonian arm 이 free 꼴보다 범위 밖 크기를 덜 당긴다 | 0.10 배 u_edge 와 4.2 배 u_rel 의 seed 짝 차 |

시험의 종류: 천 크기는 학습에서 여러 값을 가진 속성이고 범위 밖에서 본다 (memory `law-test-vs-attribute-test` 의 경우 2).

## 3 Method

### 3.1 State (Lab 의 첫 물음)

결정: token 마다 q 와 p 를 놓는다. 학습하는 projector 로 줄이지 않는다.

- q_i 는 frame 의 patch token i (i = 1–196, 384 차원) 를 표준화한 값이다. 표준화는 학습 목록의 token 에서 낸 차원마다의 평균과 표준편차다 (자리와 frame 을 모두 합쳐 낸다). 학습하지 않는 값이다.
- p_i 는 LeHami 의 방법 (anchor frame 넷에서 낸 causal SG 미분) 을 token 마다 쓴 값이다.
- SIGReg 는 쓰지 않는다. q 를 내는 학습하는 층이 없어서 무너질 값이 없다 (LeHami 의 의견과 같다).
- projector 를 쓰지 않는 까닭은 둘이다.
  - 예측이 DINOv2 의 token 공간에 남아서, 읽는 도구 (decoder, probe) 를 실제 frame 의 token 으로 한 번 맞춰 모든 run 에 쓸 수 있다. Lab 이 적은 이점과 같다.
  - projector 를 학습하면 q 가 다시 학습한 latent 가 된다. encoder 를 고정했을 때를 묻는 시험에 학습한 latent 의 물음 (LC-long 의 G1) 이 다시 들어온다.
- token 마다 작은 차원으로 줄이는 고정 사상 (LeHami 의 (a)) 도 쓰지 않는다. 줄인 공간에서 decoder 와 DINO-WM 의 행을 다시 맞춰야 하고, 줄이면서 잃는 값이 어느 결과에 들어가는지 가를 수 없다.

### 3.2 Hamiltonian arms (PT-A, PT-B)

H = Σ_i k(p_i) + V(q_1, …, q_196, u) 다. u 는 그 step 의 action (30 차원) 이다.

| Part | Definition |
|---|---|
| k (운동 에너지) | 모든 token 이 같은 k 를 쓴다. PT-A 는 LeHami 의 MLP T (hidden 1024, 3 층, 입력 384) 다. PT-B 는 quadratic T, k(p) = ½‖L p‖² 다 (L 은 384 × 384) |
| V (potential) | token 을 보는 transformer 가 출력 token 마다 scalar 하나를 내고 196 개를 더한다. transformer 는 DINO-WM 의 predictor 와 같은 꼴이다 (`thread0` 의 `models/vit.py`: depth 6, head 16, dim_head 64, mlp_dim 2048, 자리 embedding 196 개). action 은 DINO-WM 처럼 10 차원으로 embed 해 token 마다 붙인다 |
| token 사이의 상호작용 | V 의 attention 에만 있다. k 는 token 마다 따로다 |
| 적분 | LeHami 의 leapfrog 를 고치지 않고 쓴다 (`ham_flow.py`). ∂V/∂q_i 와 ∂k/∂p_i 는 autograd 로 낸다 |
| dropout | 0 이다. 힘이 미분이라 dropout 이 있으면 같은 state 의 힘이 부를 때마다 달라진다. all9-lr 은 0.1 이다 |

- 감쇠 항은 넣지 않는다. K7 에서 감쇠가 cloth 의 G2 를 고치지 못했다 (note). 넣을지는 이 결과 뒤에 Lab 이 정한다.
- 더함 (2026-11-30 16:25:01 UTC, 값 전): k 는 p_i ÷ s 에서 낸다. s 는 384 차원의 배우는 scale 이고 모든 token 이 함께 쓴다 (14절의 2).

### 3.3 Free control (PT-C, Lab 의 둘째 물음)

- 같은 transformer 에 token 마다 [q_i, p_i] (768 차원) 와 action 을 넣고, 출력 token 마다 (Δq_i, Δp_i) 를 낸다. q′ = q + Δq, p′ = p + Δp 다. scalar 와 autograd 의 힘이 없다. state, anchor, loss, clip, step 수, batch, seed 는 PT-A, PT-B 와 같다.
- LeHami 저장소의 free predictor (`free_predictor.py`, LH-P 의 arm C) 와 같은 자리의 대조다. Coder 가 그 file 의 입출력 꼴을 읽어 맞추고 README 에 적는다.
- DINO-WM all9-lr 은 새로 학습하지 않는 참고 행으로 쓴다 (LeHami 의 (c)). all9-lr 은 PT 와 recipe 가 여러 곳에서 다르다 (teacher forcing, history 1, 123,750 step, bf16, dropout 0.1). PT-A, PT-B 가 gate 를 넘지 못할 때 all9-lr 만으로는 Hamiltonian 꼴 때문인지 recipe 때문인지 가르지 못한다. PT-C 가 그 둘을 가른다.

### 3.4 One-vector rows (PV-A, PV-B, PV-C)

- 같은 code 에서 token 196 개의 자리에 그 평균 하나 (384 차원) 를 token 하나로 넣는다. 표준화는 평균 token 의 통계로 한다. 그 밖은 PT 와 같다.
- 까닭: LC6 과 PT 사이에는 token 수, frame 간격, projector 가 함께 다르다. PV 와 PT 사이에는 token 수만 다르다.
- PV 는 LC6 을 frameskip 5 로 다시 한 model 이 못 된다. LC6 은 projector 로 q 96 차원을 내고 SIGReg 를 걸었다 (11절의 한계 2).

### 3.5 Recipe (열두 run 이 같다)

| Item | Value |
|---|---|
| Data | all9 의 학습 목록 3,781 episode. frameskip 5, clip 은 model frame 13 장, 시작은 raw 0–4 의 다섯 (LC-fs 의 LeHami-fs 와 같다) |
| Action | 여섯 차원 (0, 1, 2, 4, 5, 6) × raw step 다섯 = 30 차원. z-score 와 묶는 차례는 LC-fs 와 같다 |
| Loss | `lehami_loss` 의 꼴 (LC-fs 와 같다). anchor 는 실제 frame 0–3, 자기 출력을 받는 7 step (frame 4–10), p 의 참조는 `p_interp_series`, SIGReg 의 무게는 0 |
| Optimiser | LC 의 LeHami 와 같다. lr 5e-5, warmup 611 step 뒤 cosine, 61,170 step |
| Checkpoints | 53,014, 55,053, 57,092, 59,131, 61,170 step (학습 길이의 26/30–30/30) |
| Batch | 24 (all9-lr 과 같다). 9절의 시간 규칙이 바꿀 수 있다 |
| Precision | fp32. compile 은 쓰지 않는다 |
| Seeds, cards | seed 0 은 GPU 1 (RTX 3090), seed 1 은 GPU 0 (RTX 3090 Ti). 한 seed 의 여섯 arm 은 같은 card 에서 학습하고 평가한다 |
| Token cache | 학습 목록의 모든 raw frame 의 token 을 float16 memmap 으로 저장한다 (37.0 GB, Designer 계산: 3,781 × 65 × 196 × 384 × 2 byte). `data_ssd` 에 놓는다 |

- 같은 seed 의 arm 은 batch 순서가 같고, 함께 쓰는 부분 (transformer, action embedding) 의 처음 weight 가 같다 (LH-P 의 A, B, C 와 같은 방법).
- 학습이 멈춘 run 의 규칙은 LC6 과 같다. loss 가 유한하지 않아 멈추면 같은 설정으로 처음부터 한 번 다시 실행한다. 다시 멈추면 그 seed 의 그 arm 은 run-checkpoint 다섯이 G1–G3 를 넘지 못한 것으로 세고 "학습 발산" 을 적는다.

## 4 Rows

| Row | Latent | New training | 쓰임 |
|---|---|---|---|
| PT-A, PT-B | token 196 개 | seed 둘씩 | 판정 |
| PT-C | token 196 개 | seed 둘 | 대조 (free 꼴) |
| PV-A, PV-B, PV-C | token 평균 하나 | seed 둘씩 | 대조 (vector 하나) |
| DINO-WM all9-lr | token 196 개 | 없음 (5.1 의 step 으로 다시 평가) | 참고 행, 도구의 확인 |
| Real, copy | – | – | Real 의 u 는 0, copy 의 E1 은 1 |
| LC6, C2, LC-fs 의 값 | – | 없음 | 표에 나란히 적는다 (서술) |

## 5 Measurement

### 5.1 Frames and steps

- LC-fs 와 같다. 실제 model frame 0–3 을 주고 step 4–12 를 예측한다 (자기 출력 9 step). 합은 step 4–12 로 낸다. one step 은 실제 frame k − 4 에서 k − 1 까지를 주고 step k 를 한 번 예측한 값이다 (k = 4–12).
- DINO-WM all9-lr 은 history 가 1 이라 실제 frame 3 에서 step 4–12 를 낸다 (LC-fs 에서 정한 것과 같다).

### 5.2 Instruments

| Instrument | Reads | Used for |
|---|---|---|
| 함께 쓰는 decoder 쌍 | 예측한 token 196 개를 그림으로 그리고 크기 시험과 같은 색 기준으로 천 pixel 을 센다 | PT 행과 DINO-WM 행의 P, e, u (판정) |
| 함께 쓰는 probe 쌍 | token 평균 (384 차원) 에서 ln(천 pixel) 을 읽는다. LC 의 DINO-WM 행의 probe 와 같다 (`lc_analyze.fit_pair`) | PV 행의 값 (서술), PT 행의 둘째 읽기 (서술) |
| E1 | one-step latent 오차 ÷ copy 의 오차. 그 행의 latent 에서 낸다 (PT 는 표준화한 token 196 개, PV 는 표준화한 평균 token, DINO-WM 은 크기 시험의 정의) | G3 |

decoder 쌍의 정의:

- 구조와 loss 는 DINO-WM 의 decoder 와 같다 (`conf/decoder/vqvae.yaml`: channel 384, n_res_block 4, n_res_channel 128, quantize 없음. decoder 의 lr 3e-4). 처음부터 학습한다. 40,000 step, batch 64 다.
- 학습 frame 은 readout 진단의 decoder stage 의 D2 와 같은 규칙이다. 범위 안은 all9 학습 목록의 raw frame 이다. 범위 밖 (0.10, 0.15, 0.20 배, 3.5 배와 4.2 배의 K set 과 그 2.48 배 짝 set) 은 episode 번호의 홀짝으로 나눈다. D_0 은 범위 안 frame 과 홀수 번호 episode 로, D_1 은 범위 안 frame 과 짝수 번호 episode 로 학습한다. episode i 는 D_(i mod 2) 로 그린다. batch 는 크기를 고르게 뽑고 그 크기의 frame 을 고르게 뽑는다.
- 입력은 실제 frame 의 token 이다. model 의 예측은 넣지 않는다.
- encoder 가 고정이라 이 쌍은 한 번 학습해 모든 행과 뒤의 run 에 쓴다.
- probe 대신 decoder 로 판정하는 까닭: LC 의 probe 는 V-pos 를 모든 행에서 넘지 못해 작은 쪽을 판정하지 못했다 (천의 자리를 크기로 일부 읽는다). pixel 을 세는 측정은 자리와 상관없다. token 196 개가 있으면 DINO-WM 의 크기 시험과 같은 축으로 잴 수 있다.

### 5.3 Checks on the instruments (model 의 값을 읽기 전)

| Check | Condition | If it fails |
|---|---|---|
| V-read-D | 쓰는 set 마다, decoder 마다 P_EncDec = Σ px(D(실제 token)) ÷ Σ px (step 4–12, 100 episode) 가 0.90 이상 1.10 이하다 | 그 set 은 판정에 쓰지 않는다. 범위 안 아홉 set 에서는 이 값이 G1 이다 |
| V-bridge-D | DINO-WM all9-lr 의 같은 예측 token 을 자기 decoder 와 함께 쓰는 decoder 로 읽은 0.10 배 u_edge, 4.2 배 u_rel 의 arm 값이 0.10 안이고 class 가 같다 | 빼지 않는다. "두 decoder 의 읽기가 다르다" 를 붙이고, 견줌은 함께 쓰는 decoder 의 행끼리만 한다 |
| V-ref | DINO-WM all9-lr 의 run-checkpoint 열 개가 5.1 의 step 과 함께 쓰는 decoder 로 G1–G3 를 모두 넘는다 | G1 이나 G2 에서 실패하면 gate 를 쓰는 판정 (H-gate, H-form, H-out) 은 "가를 수 없음" 이고 값만 적는다. G3 에서 실패하면 H-token 도 "가를 수 없음" 이다 |
| V-cache | cache 의 token 이 평가에서 다시 낸 token 과 같다 (같은 card 종류면 bit 까지. 다른 종류면 차의 가장 큰 값을 적는다) | 고친다 |
| V-leak | decoder 와 probe 를 맞춘 frame 에 예측이 없고, 읽는 episode 가 그 도구를 맞춘 frame 에 없다 | 고친다 |
| V-complete | 행, run-checkpoint, set, step 이 모두 있다 | 다시 낸다 |
| V-bench | 9절의 세 속도와 GPU memory | 9절의 시간 규칙 |

- 서술로 함께 낸다: decoder stage 의 D5 (실제 값에서 먼 예측 frame 의 표시). 거리는 표준화한 token 평균에서 낸다. 크기와 step 마다 표시된 frame 의 비율을 적는다.
- decoder stage 의 D4 (학습하지 않은 encoder 의 대조) 는 여기에 쓰지 않는다. D4 는 encoder 가 배운 것을 묻는 대조이고, 이 시험의 encoder 는 학습하지 않는 고정 DINOv2 다.

### 5.4 In-range gate

LC 의 gate 와 문턱이 같다. run-checkpoint 마다 아홉 범위 안 test set 에서 본다.

| Gate | Quantity | Threshold |
|---|---|---|
| G1 측정 | V-read-D 의 P_EncDec | 아홉 크기 모두 0.90–1.10. 도구의 값이라 PT 행과 DINO-WM 행이 같다 |
| G2 크기 | e = \|ln(P_roll ÷ P_EncDec)\| | 가운데 일곱 크기 (0.40–2.00 배) 에서 0.10 이하, 두 끝 크기 (0.26, 2.48 배) 에서 0.20 이하 |
| G3 움직임 | E1 | 아홉 크기 모두 0.80 이하 |

- PV 행은 decoder 로 읽을 수 없다 (token 하나). PV 의 판정에는 G3 만 쓴다. probe 로 읽은 e 는 서술이다.
- n_G2(X), n_G3(X) 는 행 X 의 run-checkpoint 열 개 가운데 그 gate 를 넘은 수다. "gate 를 넘는다" 는 열 개가 G1–G3 를 모두 넘는다는 뜻이다.

### 5.5 Out-of-range quantities

- measure.md 4절의 양을 쓴다 (set, d, g, u_edge, u_rel, class, 두 단계, seed 값, bootstrap). 다른 것은 둘이다. 천 pixel 을 함께 쓰는 decoder 로 낸다. 합을 step 4–12 로 낸다 (d 도 같은 step 으로 낸다. LC-fs 의 report 와 다르면 Coder 가 값 전에 알린다).
- 작은 쪽은 0.10 배의 rollout u_edge, 큰 쪽은 4.2 배의 짝으로 낸 u_rel 이다. 0.15, 0.20, 3.5 배의 값과 step 마다의 g_roll(k), g_one(k) 를 함께 적는다.

## 6 Verdict rules

run-checkpoint 를 빼지 않는다. "이하", "이상" 은 문턱과 같은 값을 포함한다.

| Hypothesis | True | False | Else |
|---|---|---|---|
| H-gate | PT-A 나 PT-B 가 gate 를 넘는다 (넘은 arm 을 적는다) | PT-A 와 PT-B 가 모두 n_G2 ≤ 5 이거나 n_G3 ≤ 5 다 | 가를 수 없음 |
| H-token | A, B 가운데 한 꼴에서 n_G3(PT) = 10 이고 n_G3(PV) ≤ 5 다 | A, B 두 꼴 모두에서 n_G3(PT) ≤ 5 이거나 n_G3(PV) = 10 이다 | 가를 수 없음 |
| H-form | PT-C 가 gate 를 넘고, PT-A 와 PT-B 가 모두 n_G2 ≤ 5 이거나 n_G3 ≤ 5 다 | PT-C 가 gate 를 넘고, PT-A 나 PT-B 가 gate 를 넘는다 | 가를 수 없음. PT-C 가 gate 를 넘지 못하면 "free 꼴도 이 recipe 로는 gate 를 넘지 못한다" 를 붙인다 |
| H-out (small) | gate 를 넘은 Hamiltonian arm X 와 PT-C 에서 D = u_edge(PT-C) − u_edge(X) (0.10 배, seed 값) 가 두 seed 모두 max(0.15, 2N) 이상이다 | D 가 두 seed 모두 0.05 미만이다 (음수 포함) | 가를 수 없음 |
| H-out (large) | 같은 식을 4.2 배의 u_rel 로 낸 D 가 두 seed 모두 max(0.15, 2N) 이상이다 | D 가 두 seed 모두 0.05 미만이다 (음수 포함) | 가를 수 없음 |

- H-token 의 거짓에는 문장을 붙인다. PT 가 넘지 못한 꼴에는 "token 196 개를 써도 LeHami predictor 는 cloth 의 움직임을 배우지 못한다" 를, PV 가 넘은 꼴에는 "vector 하나로도 이 frame 간격과 recipe 에서는 움직임을 배운다" 를 붙인다.
- 더함 (2026-11-30 14:42:01 UTC, 값 전, Analyst 의 물음. 이 시험의 code 와 출력은 없다): 학습이 두 번 발산한 run 과 H-token. 3.5 의 규칙은 발산한 seed 의 run-checkpoint 다섯을 G1–G3 를 넘지 못한 것으로 센다. 그 셈을 H-token 에 쓰면 움직임을 잰 값이 없는데 n_G3 가 내려가 참이나 거짓의 조건이 맞을 수 있다. H-token 에서는 다음과 같이 읽는다.
  - 꼴 X (A 나 B) 에서 PT-X 나 PV-X 에 발산한 seed 가 있으면 그 꼴은 H-token 에 쓰지 않는다.
  - 참: 쓰는 꼴 가운데 하나에서 n_G3(PT) = 10 이고 n_G3(PV) ≤ 5 다.
  - 거짓: 두 꼴을 모두 쓰고, 두 꼴 모두에서 n_G3(PT) ≤ 5 이거나 n_G3(PV) = 10 이다.
  - 그 밖은 "가를 수 없음" 이다. 쓰지 않은 꼴이 있으면 "학습 발산" 을 붙인다.
  - H-gate 와 H-form 은 3.5 의 셈을 쓴다 (발산한 arm 은 gate 를 넘지 못한 arm 이다). 판정 문장에 "학습 발산" 을 붙인다. PT-C 와 PV-C 의 서술도 발산한 seed 가 있으면 값 없이 "학습 발산" 으로 적는다.
- H-out 은 X 와 PT-C 가 모두 gate 를 넘을 때만 읽는다. X 가 둘이면 arm 마다 낸다. N 은 고정 token 설계 10절의 정의다 (견주는 두 arm 에서 seed 0 과 seed 1 의 seed 값의 차 가운데 큰 값). D 가 두 seed 모두 −max(0.15, 2N) 이하면 "Hamiltonian arm 이 더 당긴다" 를 붙인다.
- PT-C 가 gate 를 넘지 못하고 X 만 넘으면 X 의 class 를 DINO-WM all9-lr 의 class (같은 도구, 같은 step) 옆에 적는다. 판정은 하지 않는다 (recipe 가 다르다).
- gate 를 넘은 행마다 0.10 배 u_edge 와 4.2 배 u_rel 의 class (kept, partial, clamped, 가를 수 없음) 를 적는다.
- 문턱 아래의 arm 차는 "noise floor 아래의 점 값 차" 로만 적는다.
- PT-C 와 PV-C 의 n_G3 는 H-token 과 같은 꼴로 읽어 서술로 적는다 (free 꼴에서도 token 수가 가르는가).

### What each outcome says

| Outcome | Reading |
|---|---|
| H-gate 참 | cloth 에서 LeHami predictor 는 고정 DINOv2 의 token 위에서 범위 안을 배운다. 범위 밖의 판정 (H-out) 을 읽는다 |
| H-gate 거짓, H-form 참 | encoder 를 DINOv2 로 바꾸고 token 을 모두 써도 Hamiltonian 꼴은 cloth 의 범위 안에서 맞지 않는다. 같은 token 과 recipe 의 free 꼴은 배운다 |
| H-gate 거짓, PT-C 도 넘지 못함 | 이 recipe (anchor 넷, 자기 출력 7 step, 61,170 step) 가 token 위에서 맞지 않는다. 같은 token 의 all9-lr 과 C2 는 다른 recipe 로 배운다. Hamiltonian 꼴에 대해서는 말하지 못한다 |
| H-token 참 | LC6 의 실패는 vector 하나로 줄인 데에 있다 (이 code 와 recipe 안에서) |
| H-token 거짓 (PV 가 넘음) | LC6 의 실패는 raw 간격이나 projector 쪽에 있다. vector 하나는 까닭이 못 된다 |
| H-out 참 | Hamiltonian 꼴이 cloth 의 범위 밖 크기에서 free 꼴보다 덜 당긴다. cloth 에서 처음 나오는 결과다 |

## 7 Predictions (Designer, Analyst 가 기록한다)

| # | Quantity | 예상 |
|---|---|---|
| 1 | V-read-D 가 범위 안 아홉 set 에서 통과 (두 decoder) | 85 % |
| 2 | V-read-D 가 0.10 배 set 과 4.2 배 K set 에서 통과 | 70 % |
| 3 | V-bridge-D 통과 | 70 % |
| 4 | V-ref 통과 | 70 % |
| 5 | PT-C 가 gate 를 넘는다 | 50 % |
| 6 | H-gate | 참 20 %, 거짓 45 %, 가를 수 없음 35 % |
| 7 | n_G3(PT-A) = 10 이거나 n_G3(PT-B) = 10 이다 | 55 % |
| 8 | n_G3(PV-A) ≤ 5 이고 n_G3(PV-B) ≤ 5 다 | 45 % |
| 9 | H-token | 참 30 %, 거짓 35 %, 가를 수 없음 35 % |
| 10 | H-form | 참 30 %, 거짓 15 %, 가를 수 없음 55 % |
| 11 | PT-B 의 1.00 배 e 가 run-checkpoint 열 개 가운데 여섯 이상에서 0.20 을 넘는다 | 55 % |
| 12 | H-out (small) 을 읽게 되고 참이다 | 5 % |
| 13 | 9절의 bench 에서 tier 1 (batch 24) 이 맞지 않는다 | 75 % |

Designer 의 읽기 (값 전): 가장 그럴 법한 끝은 "free 꼴은 token 위에서 범위 안을 배우고, Hamiltonian 꼴은 one step (G3) 은 넘고 rollout 의 크기 (G2) 에서 실패한다" 이다. cloth 는 action 으로 움직이고 마찰로 멈추는 계이고, 지금까지 cloth 의 Hamiltonian arm (LC, K7, LC6) 은 모두 G2 를 넘지 못했다.

## 8 Stages and stop rules (값 전에 정한다)

| Stage | What | Stop rule |
|---|---|---|
| 0 도구 | token cache, decoder 쌍, V-read-D, DINO-WM all9-lr 의 5.1 평가 (두 decoder), V-bridge-D, V-ref. 새 arm 의 학습은 없다 | 범위 안 아홉 set 가운데 하나라도 V-read-D 에 실패하거나 V-ref 가 실패하면 arm 을 학습하지 않고 값을 Lab 에 알린다. 범위 밖 set 의 V-read-D 실패와 V-bridge-D 의 실패는 멈추지 않는다 (5.3 의 문장을 붙인다) |
| 1 | bench 와 시간 규칙 (9절), PV 여섯 run, PT-C 두 run | 시간 규칙에서 맞는 tier 가 없으면 시작하지 않는다 |
| 2 | PT-A, PT-B 네 run | Stage 1 의 값으로 멈추지 않는다. PT-C 가 gate 를 넘지 못해도 H-gate 와 H-token 은 읽는다 |
| 3 | 평가, report, Engineer 의 V, 판정 | – |

- Stage 0 의 값은 Stage 0 의 V 뒤에 읽는다. arm 의 값은 열두 run 이 모두 끝나고 Engineer 의 V 뒤에 한 번 읽는다.
- Stage 0 은 GPU 약 3–4 시간이다 (9절). 긴 학습 전에 도구와 참고 행을 먼저 본다.

## 9 Cost and time rule

근거로 쓴 값:

- 고정 token 실험의 C2 (같은 token, 같은 ViT, 자기 출력 8 step, batch 24, bf16) 는 RTX 3060 에서 1.637 step/s, GPU memory 최댓값 10.88 GiB 였다 (Hardware 의 bench. 고정 token 설계 6.3). RTX 3090 계열은 RTX 3060 의 2.6 배로 놓는다 (lab queue 가 잰 비). 4.3 step/s 다 (Designer 계산).
- LeHami 의 어림: Hamiltonian arm 의 step 은 2 차 미분 때문에 DINO-WM predictor 의 3–5 배다 (재지 않음).

| Part | 어림 (RTX 3090 계열 한 장) | 근거 |
|---|---|---|
| token cache | 수십 분, disk 37.0 GB | LC6 의 feature 뽑기와 같은 forward (note) |
| decoder 쌍 | 1–2 시간 | 재지 않았다. 40,000 step 둘 |
| PV 여섯 run | 모두 1–3 시간 | token 하나. LC 의 K5 run (약 1.5 시간) 보다 작게 봤다 |
| PT-C | run 하나 5–8 시간 | 4.3 step/s 에서 fp32 를 bf16 의 절반 속도로 놓아 약 2.4 step/s, 61,170 step |
| PT-A, PT-B | run 하나 15–40 시간 | PT-C 의 3–5 배 |
| 평가 | arm 마다 1 시간 안 | run-checkpoint 다섯, set 약 25 개 |

- batch 24 에서 PT-A, PT-B 의 GPU memory 는 24 GB 를 넘을 것으로 본다 (C2 가 bf16 으로 10.88 GiB 였고, fp32 와 2 차 미분의 graph 가 더해진다). 이 때문에 시간 규칙을 값 전에 정한다.

시간 규칙:

- 학습 전에 그 card 에서 PT-A 를 100 step 실행해 세 속도 (실제 step/s, GPU 의 batch 하나 반복, loader 만) 와 GPU memory 의 최댓값을 잰다 (AGENTS.md 3.4).
- 아래 tier 를 차례로 본다. GPU memory 의 최댓값이 22 GiB 이하이고 PT-A 의 예상 시간이 24 시간 이하인 첫 tier 를 쓴다.
- 더함 (2026-12-01 05:51:53 UTC, tier 의 결과 전): 맞는 tier 의 조건에 "bench 동안 그 GPU 의 nvidia-smi free 가 2,048 MiB 이상" 을 더했다 (15절).

| Tier | Batch | 자기 출력 step |
|---|---|---|
| 1 | 24 | 7 |
| 2 | 12 | 7 |
| 3 | 8 | 7 |
| 4 | 8 | 4 (frame 4–7) |

- 어느 tier 도 맞지 않으면 시작하지 않고 bench 값을 Lab 에 알린다.
- 고른 tier 는 열두 run 이 같다. step 수 61,170 은 바꾸지 않는다. arm 을 하나라도 시작한 뒤에는 tier 를 바꾸지 않는다.
- 두 card 의 bench 가 다른 tier 를 가리키면 번호가 큰 tier 를 두 card 에 쓴다.
- 더함 (2026-11-30 16:25:01 UTC, 값 전): tier 4 의 clip 길이와 시작은 14절의 5 가 정한다 (clip 10 장, 시작 raw 0–19).

합계 (Designer 계산, 어림):

- card 한 장 (seed 하나): PV 1–3 시간, PT-C 5–8 시간, PT-A 와 PT-B 30–48 시간 (시간 규칙이 run 하나를 24 시간 안으로 맞춘 값), 평가 3 시간. 합해 39–62 시간이다.
- 두 장이 함께 일하면 1.6–2.6 일, 78–124 GPU 시간이다. cache 와 decoder 쌍이 2–3 시간을 더한다. CU 는 0 이다.
- 순서 (card 마다): bench, PV 셋, PT-C, PT-A, PT-B, 평가. cache 와 decoder 쌍은 그 전에 한 번 한다. 실행 중인 일 (LC-fs, LP-1) 은 멈추지 않고 그 뒤에 시작한다 (Lab 의 순서).
- host 의 RAM 은 46 GB 다. cache 는 memmap 으로 읽고 RAM 에 다 올리지 않는다. LeWM 의 cloth 학습과 함께 실행하지 않는다 (이 host 에서 LeWM cloth 학습 둘을 함께 실행했을 때 swap 으로 느려졌다).
- 2 시간을 넘는 run 은 Lab 의 승인이 필요하다 (lab README 규칙 3).

## 10 Requests

- LeHami: 가설과 규칙이 맞으면 note 의 값 전 절에 옮긴다. 다르게 정할 것은 값 전에 Designer 에게 알린다.
- Analyst: 7절의 예측과 6절의 규칙을 기록한다. 값이 나오면 Designer 의 판정 전에 따로 읽는다.
- Coder:
  - token cache. 고정 token 실험의 `train_cloth.py cache` 를 쓸 수 있으면 고치지 않고 부른다.
  - token Hamiltonian predictor, free control, token 하나의 길. LeHami 의 leapfrog 와 loss 는 고치지 않고 부른다.
  - decoder 쌍의 학습과 V-read-D.
  - 5.1 의 평가. 예측 token 을 평가 중에 decoder 로 그려 pixel 수, token 평균, E1 을 저장한다. token 196 개를 모두 저장하면 arm 마다 약 34 GB 다 (Designer 계산: run-checkpoint 10 × set 25 × episode 100 × step 9 × 150.5 KB). 영상에 쓸 episode 몇 개의 token 만 따로 저장한다.
  - DINO-WM all9-lr 의 같은 평가 (두 decoder).
  - report. 설계와 다르게 정해야 하는 것은 값 전에 Designer 에게 알린다.
- Engineer: 기준을 code 전에 정하고 V 를 한다. 분석 code 를 통과시킨 뒤에 낸 출력이 판정에 쓰는 출력이다.
- Hardware: bench 를 먼저 하고 값을 Designer, Lab, Engineer 에게 알린다.
- Designer 는 Engineer 의 V 뒤에 값을 읽고 이 폴더의 `result.md` 에 적는다 (12절의 6).

## 11 Classification and limits

| Item | Class |
|---|---|
| token 마다 q, p 를 놓고 함께 쓰는 k 와 V 로 가는 predictor | 일반. 고정 encoder 의 token 이 있으면 쓸 수 있다. 장면의 state 를 사람이 정하지 않는다 |
| 천 pixel 과 색 기준 | 이 장면에 맞춘 값. 읽는 데만 쓴다 |
| quadratic T | 모든 task 에 같은 꼴이다. 마찰이 있는 천에는 맞지 않는 prior 다 (note) |

1. 새 구조다. V 를 transformer 로 낸 것, dropout 0, token 의 표준화는 Designer 가 정했다. PT-A, PT-B 의 실패는 이 선택에서 올 수 있다. PT-C 가 같은 transformer 를 써서 그 몫을 줄인다. 없애지는 못한다.
2. PV 는 LC6 과 같은 model 이 못 된다 (projector 와 SIGReg 가 없다). H-token 의 문장은 "이 code 와 recipe 안에서" 를 붙여 적는다.
3. 시간 규칙이 batch 나 자기 출력 step 수를 바꾸면 all9-lr, C2 와의 견줌에 그 차가 더 들어간다.
4. decoder 는 실제 token 으로 배운 방법으로 예측 token 을 그린다. 실제 token 의 분포에서 먼 예측의 그림은 뜻이 분명하지 않다. D5 의 표시는 token 평균의 거리만 본다. 크기 시험의 decoder 값과 같은 한계다.
5. seed 마다 card 가 다르다. arm 사이의 차는 같은 seed 안에서 낸다.
6. E1 은 행마다 자기 latent 에서 낸다. 행 사이에 크기를 견주지 않는다.
7. context 가 frame 넷이다. 크기 시험의 기존 값 (frame 0 에서 step 1–12) 과 step 이 다르다. V-bridge-D 와 V-ref 는 같은 step (4–12) 에서 본다.
8. 감쇠가 없다. 범위 안의 실패가 감쇠가 없어서 오는지는 이 시험이 가르지 않는다.

## 12 Decisions for Lab (Designer 의 의견과 함께)

1. PT-A 와 PT-B 를 모두 할지. 의견: 모두 한다. B 는 PhyWorld 에서 범위 밖 속도를 가장 잘 따라간 꼴이다. A 는 논문의 꼴이고 cloth 의 rollout 에서 B 보다 덜 커졌다 (LC 의 e). GPU 가 모자라면 A 를 먼저 한다.
2. run 하나의 시간 한도. LeHami 의 줄기는 12 시간을 썼다. 의견: 24 시간. 12 시간으로 정하면 시간 규칙의 한도만 12 로 바꾸고, 더 작은 batch 가 골라진다.
3. PV 여섯 run. 의견: 한다. 없으면 H-token 을 판정하지 못한다 (1–3 GPU 시간).
4. 함께 쓰는 decoder 쌍을 token 행의 판정 도구로 쓰는 것. 의견: 쓴다 (1–2 GPU 시간, 한 번).
5. LC-fs 의 결과와의 순서. 의견: LC-fs 의 결과와 상관없이 한다. 물음이 다르다. LC-fs 는 학습한 encoder 에서 frame 간격을 보고, 이 시험은 고정 encoder 에서 token 수와 predictor 의 꼴을 본다.
6. 판정을 적는 곳. 의견: 이 폴더의 `result.md` 에 Designer 가 적고 LeHami 가 note 에 옮긴다.

## 13 Answers before the values (2026-11-30 14:43:54 UTC)

Engineer 가 기준을 적으며 다섯을 물었고 (`results/lab/shared/engineer/20261130_lc6_patch.md`, Engineer 가 적은 hash `8da71ab4`), Coder 가 미리 읽은 것 셋을 알렸다 (두 message). 이 시각에 이 시험의 code 와 출력은 없다. 문턱은 바뀌지 않는다.

| # | From | Item | Answer |
|---|---|---|---|
| 1 | Engineer | 6절의 "PT-A 와 PT-B 가 모두 n_G2 ≤ 5 이거나 n_G3 ≤ 5" 의 읽기 | arm 마다 (n_G2 ≤ 5 또는 n_G3 ≤ 5) 를 보고, 두 arm 이 모두 그 조건에 맞아야 한다. H-form 의 참도 같다. H-token 의 거짓은 꼴마다 (n_G3(PT) ≤ 5 또는 n_G3(PV) = 10) 를 보고, 두 꼴이 모두 맞아야 한다 |
| 2 | Engineer | V-cache 의 "평가에서 다시 낸 token" | 평가 set 은 cache 에 없다. 학습 목록 frame 의 표본을 평가의 길 (같은 transform, 같은 encoder) 로 다시 encode 해 float16 으로 바꾼 값을 cache 와 견준다. 표본은 Engineer 의 기준대로다 |
| 3 | Engineer | 표준화 통계 | float16 cache 에서 float64 로 내고 file 하나에 저장한다. 모든 run 과 평가가 그 file 을 쓴다. PV 의 평균 token 의 통계도 그 file 에 넣는다. 평균 token 을 내는 정밀도는 학습과 평가에 같게 Coder 가 정해 README 에 적는다 |
| 4 | Engineer | V-ref 의 G3 가 H-token 을 막는 까닭 | G3 의 문턱 0.80 은 크기 시험에서 step 1–12 로 정한 값이다. 이 시험은 step 4–12 만 쓴다. 움직임을 배운 것이 알려진 all9-lr 이 그 step 에서 0.80 을 넘지 못하면, 그 step 의 E1 과 문턱이 "움직임을 배웠는가" 를 가르지 못한다는 뜻이다. E1 은 행마다 자기 latent 에서 내지만 all9-lr 과 PT 의 latent 는 같은 DINOv2 token 이다. H-token 은 G3 만 쓰므로 V-ref 의 G3 에 달려 있다 |
| 5 | Engineer | d 를 내는 step | step 4–12 다. d = \|ln(R_s ÷ R_edge)\| 의 R 은 Real 천 pixel 의 step 4–12 합이다. 짝으로 내는 큰 쪽도 같다 |
| 6 | Coder | token cache | 고정 token 실험의 cache file 이 이 host 에 없으면 `train_cloth.py cache` 를 고치지 않고 불러 새로 낸다. 그 cache 는 DINO-WM 의 dataset 길 (Resize 196) 의 frame 이다. 평가도 같은 길을 쓴다 (V-cache) |
| 7 | Coder | `lehami_loss` 가 무게 0 에서도 SIGReg 를 계산함 | loss file 을 고치지 않고 0 을 내는 sigreg 를 넘기는 방법을 받는다. loss 의 값이 같다는 것을 token 하나의 작은 입력에서 시험으로 보인다 |
| 8 | Coder | leapfrog 를 token 꼴로 부르는 법 | 시작할 때 읽고 값 전에 알린다. `SeparableHamiltonianFlow` 에 token 꼴의 k, V 를 넣을 수 없어 적분 식을 따로 부르게 되면, token 하나의 입력에서 `ham_flow.py` 의 출력과 같다는 시험을 넣는다 |

## 14 Answers before the values, second set (2026-11-30 16:25:01 UTC)

Coder 가 Stage 1 의 predictor 를 쓰는 방법 여섯을 알렸다 (message, 2026-11-30). 이 시각의 상태는 아래와 같다.

- Stage 0 의 출력은 없다. `data_ssd/lc6_patch` 폴더가 없다 (Designer 가 확인). Stage 0 의 code 는 Engineer 가 2026-11-30 15:59:58 UTC 에 통과시켰고 실행은 LeWM-fs seed 0 뒤로 잡혀 있다 (Engineer 의 기준 file 5절).
- arm 의 code 는 Coder 가 쓰는 중이다. `results/lc6_patch/` 에 `lc6p_models.py` 와 `lc6p_train.py` 가 있다. Designer 는 두 file 을 열지 않았다. arm 의 출력은 없다.
- Designer 가 읽어 견준 file: `lehami` 의 `models/lehami/ham_flow.py` 와 `derivative.py`, `results/lehami_phyworld/lh_common.py` 의 `lehami_loss` 와 `HAM_KW`, `thread0-clothsize` 의 `models/vit.py` 와 `models/proprio.py`, `datasets/traj_dset.py`.

| # | Item | Coder 의 방법 | Answer |
|---|---|---|---|
| 1 | leapfrog | `SeparableHamiltonianFlow` 를 고치지 않고 쓴다. `H_net` 의 자리에 token 꼴의 module 을 넣는다. K = Σ_i k(p_i) 이고 V = Σ_i (transformer 의 scalar) 다. q 와 p 는 펼친 vector 로 넘긴다 | 받는다. flow 의 step 은 `H_net.K` 와 `H_net.V` 만 부른다 (`ham_flow.py` 의 `forward`). 3.2 의 "leapfrog 를 고치지 않고 쓴다" 와 같은 방법이다. 13절 8 의 시험은 적분 식을 따로 부를 때의 것이라 이 방법에는 쓰지 않는다. Coder 의 두 시험을 받는다. token 하나에서 그 step 이 손으로 쓴 leapfrog 식과 같다. token 둘 이상에서 ∂k/∂p 가 token 사이에 섞이지 않는다 |
| 2 | p 의 scale | 384 차원의 배우는 scale s 하나를 k 안에 놓고 모든 token 이 함께 쓴다 (k(p_i ÷ s)). flow 의 scale 은 1 로 고정한다 | 받는다. LH-P 는 차원마다 배우는 s 를 쓴다 (`HAM_KW` 의 `learnable_scale=True`, 처음 값 1). flow 의 s 를 펼친 state 에 쓰면 196 × 384 칸마다 s 가 따로 생겨 3.2 의 "모든 token 이 같은 k" 와 맞지 않는다. s 를 k 안에 놓으면 H = Σ_i k(p_i ÷ s) + V 다. PT-A 는 MLP(p_i ÷ s), PT-B 는 ½‖L (p_i ÷ s)‖² 다. s 의 처음 값은 LH-P 와 같은 1 이다. PV 는 token 이 하나라 LH-P 의 꼴과 같다 |
| 3 | action | LC-fs 와 같다. h5 의 raw action 여섯 차원을 all9 학습 file 의 통계 (NaN 이 없는 줄, Bessel) 로 z-score 하고 raw step 다섯을 묶어 30 차원을 낸다. NaN 은 0 이다. cache 에 저장된 action 은 쓰지 않는다. embed 은 DINO-WM 의 `ProprioceptiveEmbedding` (Conv1d 30 → 10) 이고 10 차원을 token 마다 붙인다 | 받는다. 3.5 의 "z-score 와 묶는 차례는 LC-fs 와 같다" 와 같다. 참고 행 all9-lr 은 자기 정규화 (DINO-WM 의 길) 로 평가한다. 요청 둘. (가) token 은 cache 에서, action 은 h5 에서 온다. episode 와 frame 의 짝이 맞는지의 시험을 넣는다: cache 에 저장된 action 을 그 통계로 raw 값으로 바꾼 값이 h5 의 raw action 과 같다. 표본과 허용 차는 Engineer 가 정한다. (나) 학습의 loss 에 들어가는 action 에 NaN 이 없다는 것을 시험이나 log 로 남긴다 |
| 4 | 같은 seed 의 처음 weight | seed 를 건 뒤 action embed 과 ViT core (dim 394 = 384 + 10, depth 6, head 16, dim_head 64, mlp 2048, dropout 0, 자리 196) 를 먼저 낸다. 그 둘은 A, B, C 에서 bit 가 같다. 그 뒤에 arm 마다 다른 부분을 낸다. A, B 는 head 394 → 1 과 k 다. C 는 입력 Linear 778 → 394 와 출력 Linear 394 → 768 이다. PV 는 자리 하나의 core 를 같은 차례로 낸다 | 받는다. 3.5 의 "함께 쓰는 부분의 처음 weight 가 같다" 와 같다. PT-C 의 두 Linear 는 3.3 의 문장 ([q_i, p_i] 와 action 을 넣고 (Δq_i, Δp_i) 를 낸다) 을 dim 394 의 core 에 맞춘 것으로 읽는다. PT 와 PV 사이에는 처음 weight 가 같지 않다 (자리 embedding 의 수가 달라 난수의 차례가 다르다). 설계는 그 같음을 요구하지 않는다 |
| 5 | tier 4 | `lehami_loss` 를 고치지 않으려고 clip 을 10 장 (raw s … s + 45) 으로 줄인다. 자기 출력 step 은 10 − 1 − 2 − 3 = 4 다. 시작은 raw 0–4 의 다섯이다 | clip 10 장은 받는다. 시작은 raw 0–19 의 스물로 바꾼다 (아래 14.1) |
| 6 | Attention 의 mask | `thread0` 의 `models/vit.py` 는 mask 를 낼 때 'cuda' 로 옮긴다. 값이 같은 (모두 1) buffer 로 바꿔 module 과 함께 움직이게 한다 | 받는다. `vit.py` 60 줄이 `.to('cuda')` 다 (Designer 가 읽음). frame 하나에서는 mask 가 모두 1 이다. 요청: 같은 weight 와 같은 입력 (frame 하나, token 196 개) 에서 바꾼 core 의 출력이 `thread0` 의 `ViTPredictor` 의 출력과 같다는 시험을 GPU 에서 한 번 한다. 허용 차는 Engineer 가 정한다 |

### 14.1 Tier 4: clip length and starts

- 정한 것: tier 4 는 batch 8, clip 10 장 (raw s, s + 5, …, s + 45), 자기 출력 4 step (clip 의 frame 4–7), 시작 s 는 raw 0–19 의 스물이다. step 수 61,170, checkpoint, 평가 (실제 frame 0–3, step 4–12) 는 다른 tier 와 같다.
- 원래 문장 (9절의 표): "| 4 | 8 | 4 (frame 4–7) |". 9절은 tier 4 의 clip 길이와 시작을 따로 적지 않았고 3.5 의 "시작은 raw 0–4 의 다섯" 이 모든 tier 의 값으로 읽혔다.
- clip 10 장을 받는 까닭: `lehami_loss` 의 자기 출력 step 수는 T − 1 − 2 − 3 이다 (T 는 clip 의 frame 수). T = 13 이면 7, T = 10 이면 4 다. frame 4–7 의 p 참조는 centred 식 (frame t − 2 … t + 2) 으로 내므로 T = 10 일 때와 T = 13 일 때 값이 같다 (`p_interp_series` 는 frame 2 … T − 3 에 centred 식을 쓴다).
- 시작을 넓히는 까닭: 시작이 raw 0–4 이고 clip 이 10 장이면 target 은 raw 20–39 에만 있고 raw 50 뒤의 frame 은 학습에 들어오지 않는다. 평가의 step 4–12 가운데 다섯 (step 8–12, raw 40–60) 이 target 이 된 적 없는 frame 이 된다. 시작을 raw 0–19 로 넓히면 target 이 raw 20–54 에 놓인다. tier 1–3 의 target 과 같은 범위다 (Designer 계산: tier 1–3 은 raw s + 20 … s + 50, s = 0–4. tier 4 는 raw s + 20 … s + 35, s = 0–19. episode 는 raw 0–64 이고 s + 45 ≤ 64 다).
- loss 에 쓰는 action 은 clip 의 frame 3–6 에 있고 raw s + 15 … s + 34 다. 가장 큰 값은 53 이다 (Designer 계산).
- 9절의 시간 규칙은 같다. tier 4 를 볼 때의 bench 는 이 clip 과 시작으로 한다.
- Coder 가 loader 에서 시작을 넓히기 어려우면 값 전에 Designer 에게 알린다.

### 14.2 Limits added to section 11

9. clip 13 장에서 target 은 frame 4–10 이다 (raw 20–54). 평가의 step 11 과 12 (raw 55, 60) 는 어느 tier 에서도 target 이 된 적 없는 frame 이다. LC-fs 의 LeHami-fs 와 같은 조건이다. 참고 행 all9-lr 은 episode 의 모든 자리에서 뽑은 frame 을 배웠다 (DINO-WM 의 `TrajSlicerDataset`).
10. tier 4 가 골라지면 자기 출력을 4 step 까지 배운 model 을 9 step rollout 으로 평가한다. 시작이 raw 0–19 라 학습의 anchor 가 episode 의 중간에도 놓인다. tier 1–3 의 anchor 는 episode 의 처음 (raw 0–19) 에만 놓인다. tier 4 의 결과에는 이 두 차를 함께 적는다.
11. k 안의 s 는 모든 token 이 함께 쓴다. token 마다 다른 질량은 배우지 못한다. 3.2 의 "모든 token 이 같은 k" 와 같은 선택이다.

- 문턱 (5.4, 6절) 과 예측 (7절) 은 바뀌지 않는다.

## 15 Tier rule and the memory guard (2026-12-01 05:51:53 UTC, tier 의 결과 전)

Lab 이 알렸다 (message, 2026-12-01). Hardware 의 메모리 guard (`runs/lab/hardware/memfloor_gpu0.py`) 는 GPU 의 free 가 2,048 MiB 아래면 lab 의 일을 멈춘다. lab 밖의 사용자 일이 먼저이기 때문이다. seed 0 의 tier 1 bench 에서 OOM 이 나던 순간 free 가 1,470 MiB 라 guard 가 2026-12-01 05:48 UTC 에 seed 0 을 멈췄다. 9절의 tier 규칙은 torch 의 GPU memory 최댓값 22 GiB 까지 받는다. 24 GB card 에서 22 GiB 에 CUDA context 와 다른 process 가 더해지면 free 가 2,048 MiB 아래로 내려가 guard 가 학습을 멈출 수 있다. 이 시각에 tier 의 결과는 없다 (`runs/lab/hardware/lc6p/` 에 tier file 이 없다. Designer 는 bench log 의 값을 열지 않았다).

결정 (Lab 의 권고와 같다):

- 9절의 "맞는 tier" 에 조건 하나를 더한다: bench 동안 그 GPU 의 nvidia-smi free 가 2,048 MiB 이상이다. 값은 bench 의 100 step 동안 초마다 잰 free 의 가장 작은 값이다. 이 조건을 넘지 못하면 그 tier 는 맞지 않는 것으로 보고 다음 tier 를 본다.
- 이 조건은 두 card (seed 0 의 GPU 1, seed 1 의 GPU 0) 에 같게 건다. 두 card 가 다른 tier 를 가리키면 번호가 큰 tier 를 두 card 에 쓰는 9절의 규칙은 같다.
- bench 는 guard 를 켠 채로 한다. bench 의 log 에 그때 그 GPU 를 쓰던 다른 process 와 그 memory 를 적는다 (free 는 다른 process 의 몫을 포함한다).
- 고침 (2026-12-01 05:53:55 UTC, tier 의 결과 전, Hardware 의 알림): 위 줄대로는 할 수 없다. 통과한 code 의 tier 1 bench (batch 24, clip 13) 는 OOM 이 날 수 있고, 그 순간 card 가 차서 guard 가 사슬 전체를 멈춘다 (05:48:00 UTC 에 free 1,470 MiB). 또 code 는 처음 맞는 tier 에서 멈추므로, free 조건만 넘지 못한 tier 의 다음 tier 는 code 를 고치지 않으면 bench 되지 않는다. 고친 규칙: tier 의 bench 는 guard 없이 한다. tier 마다 bench 하는 동안 그 GPU 의 nvidia-smi free 를 초마다 재고 다른 process 를 log 에 적는다. code 가 고른 tier 의 free 최솟값이 두 card 모두 2,048 MiB 이상이면 그 tier 를 쓴다 (15절의 규칙과 같은 tier 다). 아니면 arm 을 걸지 않고 멈춘다. Coder 가 시작 tier 를 정하는 option 을 더하고, 그 다음 tier 부터 다시 bench 한다. 학습은 guard 를 켜고 한다. 원래 문장은 위 줄이다.
- 까닭: guard 가 학습 중에 멈추면 run 이 끝나지 않는다. guard 의 문턱을 tier 의 조건에 넣으면 고른 tier 가 guard 아래에서 끝까지 돌 수 있다. 22 GiB 와 24 시간의 조건은 바뀌지 않는다.
- 학습 중에 사용자의 일이 GPU 를 써서 guard 가 run 을 멈추면, 그 멈춤은 3.5 의 "학습 발산" 으로 세지 않는다. Hardware 는 code 가 중간부터 다시 시작하는 것을 지원하면 그렇게 하고, 아니면 같은 설정으로 처음부터 다시 한다. 멈춘 시각, 까닭, 다시 시작한 step 을 기록한다. tier 는 바꾸지 않는다 (9절).
- 더함 (2026-12-01 06:08:00 UTC, tier 의 결과 전, Lab 의 규칙을 Hardware 와 Coder 가 전하고 Engineer 가 tier v3 의 code 에서 확인): bench 하는 동안 그 card 를 다른 process 가 쓰고 있었고 그 tier 가 맞지 않으면, 그 tier 는 판정하지 않는다. tier 를 고르지 않고 tier file 을 쓰지 않으며, 기록은 `<out>.not_judged_<UTC>.json` 에 남기고 code 는 exit 4 로 끝난다. 그 일이 끝난 뒤 tier 단계를 다시 한다. 다른 process 가 있어도 그 tier 가 맞으면 판정한다 (free 는 다른 process 의 몫을 포함하므로 더 엄한 쪽이다). 다른 process 가 있을 때는 tier 1 처럼 OOM 이 나는 tier 도 판정하지 않음으로 끝난다. 이 규칙은 판정할 때 고르는 tier 를 바꾸지 않는다. 남의 일과 겹친 bench 를 버리고 다시 잰다.
- 예측 13 (tier 1 이 맞지 않음 75 %) 과 판정, 문턱은 바뀌지 않는다.

## Record

- 2026-11-30 14:39:47 UTC: 처음 씀. 값 전이다. 이 시험의 code 와 출력은 없다.
- 고치면 이 아래에 시각, 까닭, 원래 문장을 적는다.
- 2026-11-30 14:42:01 UTC: 6절에 더함을 붙였다 (Analyst 의 물음: 발산한 run 이 있는 꼴은 H-token 에 쓰지 않는다. 값 전). 앞 판은 lab-snap `e792e1e2`, sha256 `3051dba29e389861` 다. 문턱은 바뀌지 않았다.
- 2026-11-30 14:43:54 UTC: 13절을 더했다 (Engineer 의 물음 다섯과 Coder 의 알림 셋에 대한 답. 값 전). 앞 판은 lab-snap `95c7244a`, sha256 `d738a801ed8969dc` 다. 문턱은 바뀌지 않았다.
- 2026-11-30 16:25:01 UTC: 14절을 더했다 (Coder 의 알림 여섯에 대한 답. Stage 0 의 값과 arm 의 출력 전). 3.2 와 9절에 14절을 가리키는 줄을 하나씩 더했다. tier 4 의 clip 길이와 시작을 정했고 원래 문장은 14절의 5 에 적었다. 한계 9–11 을 14절에 더했다. 앞 판은 lab-snap `96c74f88`, sha256 `35f4c63fdf82998b` 다. 문턱과 예측은 바뀌지 않았다.
- 2026-12-01 05:51:53 UTC: 15절을 더했다 (Lab 의 알림: Hardware 의 메모리 guard 와 tier 규칙. tier 의 결과 전). 9절의 tier 규칙 아래에 15절을 가리키는 줄을 더했다. 판정, 문턱, 예측은 바뀌지 않았다. 앞 판은 lab-snap `d7f1cbf7`, sha256 `d93f87c87ce6b58f` 다.
- 2026-12-01 05:53:55 UTC: 15절의 bench 줄을 고쳤다 (Hardware 의 알림: guard 를 켠 bench 는 tier 1 의 OOM 에서 사슬을 멈추고, code 는 처음 맞는 tier 에서 멈춤). tier 의 bench 는 guard 없이, 학습은 guard 와 함께. 판정, 문턱, 예측은 바뀌지 않았다. 앞 판은 lab-snap `f4cf467b`, sha256 `24e0de738d4ba95c` 다.
- 2026-12-01 05:55:14 UTC: Lab 이 tier 단계를 guard 없이 하기로 정했다 (Lab 의 message). 15절의 05:53:55 UTC 고침과 같다. 기록 file 은 Hardware 의 `tier_mem.json` (초마다 nvidia-smi free, card 의 다른 process) 이고, 15절의 free 규칙을 이 기록으로 판정한다. 고른 tier 가 규칙을 넘지 못하면 arm 을 걸지 않고 Coder 가 시작 tier option 을 새 판으로 쓴다. 이 줄 밖의 글은 바뀌지 않았다. 앞 판은 lab-snap `cd4ce5ac`, sha256 `fd9e0d6837081c1d` 다.
- 2026-12-01 06:08:00 UTC: 15절에 한 줄을 더했다 (다른 process 와 겹친 bench 에서 맞지 않은 tier 는 판정하지 않고 다시 잼. Lab 의 규칙, tier v3 의 code). 판정, 문턱, 예측은 바뀌지 않았다. 앞 판은 lab-snap `e2a8b36d`, sha256 `5471618effd584ba` 다.
