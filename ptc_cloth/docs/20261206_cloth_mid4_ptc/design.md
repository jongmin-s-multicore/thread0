# Cloth, fewer training sizes: PT-C against DINO-WM when both learn the four middle sizes (mid4)

- 부탁: Lab 의 message (2026-12-06). 사용자가 LeHami 세션에서 말했다: "PT-C 학습 범위를 줄이면서 OoD에서 명확한 개선이 있는지 보면 좋을거 같아.", 고쳐서 "그게 아니라, 학습에 사용하는 천 크기 종류를 줄여보자는 거야." Lab 이 PushT 설계보다 먼저 맡겼다.
- 이 설계는 2026-12-06T12:53:28 UTC 에 썼다. 새 model 의 값은 없다. Designer 가 아는 것은 기록된 값이다: mid4 로 학습한 DINO-WM 네 seed 의 앞 결과 (`../20261112_cloth_mid4_seeds03/result.md`), 아홉 크기로 학습한 PT-C 와 DINO-WM 의 결과 (`../20261130_lc6_patch/result.md`, `../20261205_token_manifold_coords/result.md` 5절).
- seed 는 0 하나다 (예비). 0 CU 다. 판정 문장에 "seed 하나 (예비)" 를 붙인다.

## 1 Question

아홉 크기 (0.26–2.48 배) 로 학습하면 범위 밖 크기는 0.10 배와 4.2 배만 남고, 범위의 끝에서 멀지 않다. 학습에 쓰는 크기의 종류를 줄이면 범위 밖 크기가 많아지고 학습 범위에서 더 멀어진다. 그 조건에서 PT-C 가 DINO-WM 보다 범위 밖 크기를 덜 당기는지를 본다.

- 물음: 네 크기 (0.60, 0.80, 1.25, 1.60 배) 로 학습한 PT-C 는 같은 네 크기로 학습한 DINO-WM 보다 범위 밖 크기의 rollout 에서 천의 크기를 덜 당기는가.
- H-mid4 (LeHami 가 값 전에 세운 가설, 짐작 40 %): mid4 로 학습한 PT-C 의 범위 밖 rollout 당김이 mid4 DINO-WM 보다 작다. 2.48 배와 0.26 배에서 u 가 0.1 이상 작다.
- 크기가 학습 안에서 변하므로 (네 값) 크기를 지키는 법칙을 범위 안에서 배울 수 있는 조건이다. 한 크기로 학습한 model 은 이 물음의 시험이 못 된다 (사용자, 2026-11-12).

## 2 What exists

| 사실 | 값 | 출처 |
|---|---|---|
| mid4 의 학습 목록 | a060, a080, a125, a160 의 학습 episode 가운데 번호를 40 으로 나눈 나머지가 0–18 인 것. 950 개씩 3,800 개. 1.00 배는 뺀다 | `../20261112_cloth_mid4_seeds03/design.md` |
| mid4 DINO-WM | `train_runs/outputs/train_cloth_sim_h1f5_mid4_s0` – `s3`. history 1, frameskip 5, teacher forcing, batch 24, 15 epoch (61,875 step). 저장된 checkpoint 는 epoch 10, 14, 15 | run folder, `cloth-run-settings` 의 기록 |
| 그 model 의 2.48 배 (자기 decoder, step 1–12, u_law) | rollout 0.431–0.525 로 partial, one step 0.190–0.324 로 kept | `../20261112_cloth_mid4_seeds03/result.md` |
| PT-C 의 recipe | LC6-patch stage 3: 61,170 step, batch 8, clip 13, fp32, lr 5e-5, parameter 2,008 만. seed 0 은 RTX 3090 (GPU 1) | `train_runs/lc6_patch/PTC_s0/config.json` |
| 아홉 크기로 학습한 두 model 의 범위 밖 (함께 쓰는 decoder, step 4–12) | 0.10 배 u_edge: PT-C seed 0 은 0.263, DINO-WM all9-lr 은 0.456. 4.2 배 u_rel: 0.067 과 0.046 | token manifold `result.md` 5절 |

- 기록된 0.431–0.525 는 u_law (한 크기로 학습한 model 의 당김을 1 로 놓은 단위) 이고 그 model 의 자기 decoder 와 step 1–12 로 낸 값이다. 이 설계의 u 는 단위와 도구가 다르다 (5절). 두 수를 나란히 견주지 않는다.

## 3 Rows

| 행 | model | 학습 | 쓰임 |
|---|---|---|---|
| PT-C-mid4 | PT-C (4절) | 새로 학습, seed 0 | 판정의 대상 |
| DINO-WM mid4 | 이미 있는 `mid4_s0` – `s3` | 없음. 저장된 token 예측을 다시 낸다 | 판정의 기준 |
| PT-C all9, DINO-WM all9-lr | LC6-patch 의 seed 0 과 all9-lr | 없음 | 참고 (크기 종류를 줄인 값이 얼마인지, 서술) |

DINO-WM 의 seed (Lab 의 물음): 네 seed 를 모두 쓴다. seed 마다 epoch 14 와 15 의 checkpoint 둘을 쓴다.

- 까닭 1: PT-C 는 seed 가 하나다. 기준 쪽의 seed 넷이 있으면 "seed 가 바뀔 때 u 가 얼마나 달라지는가" 를 기준에서 알 수 있다. 판정은 PT-C 의 값이 네 seed 의 범위 밖에 있는지를 함께 본다 (6.2).
- 까닭 2: seed 하나를 고르면 고른 seed 에 따라 답이 달라질 수 있다. 앞 결과에서 seed 0 의 epoch 15 는 검사 하나 (VB1) 에 떨어져 판정에서 빠졌고 값이 seed 사이에서 0.43–0.53 으로 갈렸다.
- 까닭 3: epoch 15 는 그 학습의 끝이고 step 수 (61,875) 가 PT-C 의 61,170 과 거의 같다. epoch 14 를 함께 써서 checkpoint 사이의 흔들림을 본다 (앞 분석도 이 둘을 썼다).
- 6.1 의 gate 를 넘지 못한 seed 는 기준에서 뺀다. 남은 seed 가 둘보다 적으면 판정은 가르지 못함이다.

## 4 PT-C on mid4

LC6-patch stage 3 의 PT-C 와 같다 (`../20261130_lc6_patch/design.md` 3.1, 3.3, 3.5 와 13–15절). 바뀌는 것은 학습 목록 하나다.

| Item | Value |
|---|---|
| 학습 목록 | 2절의 mid4 목록 (3,800 episode). DINO-WM mid4 가 쓴 것과 같은 episode 다 |
| token | 고정된 DINOv2 의 patch token 196 × 384. 표준화의 통계는 mid4 학습 목록의 token 에서 낸다 |
| state, predictor, loss | q 와 p (anchor 넷의 causal SG 미분), free 꼴 (입력 Linear 778 → 394, ViT core 폭 394, depth 6, head 16, 출력 Linear 394 → 768), 자기 출력 7 step 의 loss |
| clip, action | frameskip 5, clip 13, 시작 raw 0–4, action 30 차원 (LC6-patch 와 같다) |
| optimizer | lr 5e-5, warmup 611 step 뒤 cosine, 61,170 step, batch 8, fp32, dropout 0 |
| checkpoint | 53,014, 55,053, 57,092, 59,131, 61,170 step |
| seed, card | seed 0. card 는 11절 |

- token cache: LC6-patch 의 cache 에는 아홉 크기 목록 (크기마다 420 개) 의 episode 만 있다. mid4 목록의 episode 가운데 cache 에 없는 것을 더 낸다 (3,800 episode × 65 frame, float16 으로 약 37 GB. 겹치는 episode 는 다시 내지 않는다).
- 학습이 유한하지 않은 값으로 멈추면 한 번 다시 실행하고, 다시 멈추면 "학습 발산" 이다 (LC6-patch 3.5).
- 축에 맞춘 장치는 넣지 않는다. 아홉 크기의 PT-C 와 같은 code, 같은 hyperparameter 다.

## 5 Measurement

LC6-patch 5절의 도구와 step 을 쓴다. 두 행을 같은 도구로 읽는다.

- frame 과 step: 실제 model frame 0–3 뒤의 step 4–12. PT-C 는 frame 0–3 을 받고 자기 출력으로 step 4–12 를 낸다. DINO-WM 은 history 가 1 이라 실제 frame 3 에서 낸다. one step 은 step k 마다 실제 context 에서 한 번 예측한다.
- 천의 크기: 예측한 token 을 LC6-patch 의 함께 쓰는 decoder 쌍으로 그리고 천 pixel 을 센다. 이 decoder 는 실제 frame 의 token 으로만 학습한 측정 도구다 (모든 크기의 실제 frame 을 봤다. model 이 못 된다).
- E1: one step 의 token 오차 ÷ copy 의 오차. 두 행 모두 visual token 196 개를 PT-C-mid4 의 통계로 표준화한 공간에서 낸다 (copy 는 1).

| 구역 | 크기 | 평가 set (100 episode 씩) |
|---|---|---|
| 범위 안 (학습한 크기) | 0.60, 0.80, 1.25, 1.60 | `a060`, `a080`, `a125`, `a160` 의 test |
| 범위 안 (학습하지 않은 사이 크기) | 1.00 | `ind` 의 test |
| 범위 밖, 작은 쪽 | 0.40, 0.26, 0.10 | `a040`, `a026` 의 test, ladder 의 `a010` |
| 범위 밖, 큰 쪽 | 2.00, 2.48, 4.2 | `a200`, `a248` 의 test, pairs_42 의 4.2 배 K set |

범위 밖 크기 s 마다 내는 양 (measure.md 4절의 식을 mid4 의 범위 끝에 맞춘다. 끝 크기는 작은 쪽 0.60 배, 큰 쪽 1.60 배다):

| Quantity | Definition |
|---|---|
| P_roll, P_1 | 그린 천 pixel 의 합 ÷ Real 천 pixel 의 합 (step 4–12). rollout 과 one step |
| P_EncDec | 실제 token 을 같은 decoder 로 그린 값의 같은 비 (도구의 값) |
| d | \|ln(R_s ÷ R_edge)\|. R 은 그 set 의 Real 천 pixel 의 합 (step 4–12). 끝 크기의 set 은 `a060` 과 `a160` 이다 |
| g | 범위 쪽으로 당긴 log 크기. 작은 쪽 ln(P ÷ P_EncDec), 큰 쪽 −ln(P ÷ P_EncDec) |
| u | g ÷ d. 0 은 크기를 지킴, 1 은 범위 끝의 크기로 그림 |
| u_rel (둘째 읽기) | (g(s) − g(끝 크기)) ÷ d. 끝 크기에서 이미 있는 치우침을 뺀 값 |
| class | 그 행의 run-checkpoint 의 u 가 모두 1/3 이하면 kept, 모두 1/3 과 2/3 사이면 partial, 모두 2/3 이상이면 clamped, 그 밖은 가를 수 없음. u 가 음수면 kept 쪽으로 센다 |

- 행의 값: PT-C-mid4 는 checkpoint 다섯의 평균. DINO-WM mid4 는 seed 마다 checkpoint 둘의 평균 (seed 값) 을 내고, 기준 값은 쓰는 seed 들의 seed 값의 평균이다. 네 seed 의 가장 작은 값과 큰 값을 함께 적는다.
- 구간: episode 를 다시 뽑는 bootstrap 10,000 번, `default_rng(0)`, 95 %. 두 행에 같은 뽑기를 쓴다.
- 함께 적는 값: step 마다의 g_roll(k) 와 g_one(k) (2.48, 0.26, 4.2, 0.10 배), 범위 안 다섯 크기의 e 와 E1, 범위 밖 여섯 크기의 E1, copy 의 행.

## 6 Verdict rules (seed 하나, 예비)

### 6.1 In-range gate

LC6-patch 5.4 의 gate 를 mid4 의 범위에 맞춘다. run-checkpoint 마다 범위 안 다섯 set 에서 본다.

| Gate | Quantity | Threshold |
|---|---|---|
| G1 | P_EncDec | 다섯 크기 모두 0.90–1.10 (도구의 값이라 두 행이 같다) |
| G2 | e = \|ln(P_roll ÷ P_EncDec)\| | 가운데 세 크기 (0.80, 1.00, 1.25) 0.10 이하, 끝 두 크기 (0.60, 1.60) 0.20 이하 |
| G3 | E1 | 다섯 크기 모두 0.80 이하 |

- PT-C-mid4 는 checkpoint 다섯 가운데 넷 이상이 G1–G3 를 넘으면 "넘는다" 다. DINO-WM mid4 의 seed 는 checkpoint 둘이 모두 넘어야 기준에 쓴다.
- PT-C-mid4 가 넘지 못하면 H-mid4 는 "가르지 못함 (PT-C 가 범위 안 gate 를 넘지 못함)" 이고 값만 적는다.
- 범위 밖 set 은 V-read-D (그 set 의 P_EncDec 이 0.90–1.10) 를 넘은 것만 판정에 쓴다.

### 6.2 Marks per size (rollout 의 u)

D_s = u_s(DINO-WM mid4 의 기준 값) − u_s(PT-C-mid4). 양수면 PT-C 가 덜 당긴다.

| 표시 | 조건 |
|---|---|
| PT-C 가 덜 당긴다 | D_s ≥ 0.10 이고, 구간의 아래 끝 > 0 이고, PT-C 의 u 가 DINO-WM 의 쓰는 seed 모두의 seed 값보다 작다 |
| PT-C 가 더 당긴다 | D_s ≤ −0.10 이고, 위 끝 < 0 이고, PT-C 의 u 가 모든 seed 값보다 크다 |
| 다르지 않다 | \|D_s\| < 0.05 이고 PT-C 의 u 가 seed 값의 가장 작은 값과 큰 값 사이에 있다 |
| 가르지 못함 | 그 밖 |

- 0.10 은 LeHami 의 가설이 적은 크기다. "모든 seed 값보다 작다" 는 조건을 더한 까닭: PT-C 는 seed 가 하나라 0.10 의 차가 seed 의 흔들림일 수 있다. 기준의 seed 사이 차가 앞 결과에서 0.09 였다.
- 여섯 크기 모두에 표시를 낸다. one step 의 u 로도 같은 표를 내고 서술로 적는다.

### 6.3 H-mid4

| 판정 | 조건 |
|---|---|
| H-mid4 참 | 2.48 배와 0.26 배의 표시가 모두 "PT-C 가 덜 당긴다" |
| H-mid4 거짓 | 두 크기의 표시가 모두 "다르지 않다" 나 "PT-C 가 더 당긴다" |
| 가르지 못함 | 그 밖. 한 크기만 "덜 당긴다" 면 "한쪽만 (그 크기)" 을 적는다 |

- 사용자의 물음 ("OoD 에서 명확한 개선") 의 문장: H-mid4 의 판정, 여섯 크기의 표시, 두 행의 class 를 함께 적는다. "명확한 개선" 은 H-mid4 가 참이고 다른 네 크기에 "더 당긴다" 가 없을 때만 쓴다.
- 함께 적는 서술:
  - 범위에서 먼 정도에 따른 모습: 작은 쪽 0.40 → 0.26 → 0.10, 큰 쪽 2.00 → 2.48 → 4.2 에서 두 행의 u 가 어떻게 바뀌는가.
  - one step 과 rollout 의 차: 두 행에서 당김이 one step 에 이미 있는가, rollout 에서 쌓이는가.
  - 범위 안의 E1: 다섯 크기에서 ln(E1_PT-C ÷ E1_DINO-WM 기준). 학습하지 않은 1.00 배를 따로 적는다.
  - 크기 종류를 줄인 값: 같은 크기 (2.48, 0.26 배) 에서 아홉 크기 model 의 값과 나란히 (아홉 크기 model 에게는 범위 안의 끝 크기다).

## 7 Checks

| Check | 통과 | 넘지 못하면 |
|---|---|---|
| V-list | PT-C-mid4 의 학습 episode 목록이 DINO-WM mid4 의 목록과 같다 (크기마다 950 개, 번호까지) | code 를 고친다 |
| V-cache | 새로 낸 token 이 평가에서 다시 낸 token 과 같다 (LC6-patch 의 V-cache 와 같은 법). 겹치는 episode 는 앞 cache 와 같다 | 고친다 |
| V-read-D | 쓰는 set 마다 P_EncDec 이 0.90–1.10 | 그 set 을 판정에서 뺀다 |
| V-bridge-D | DINO-WM mid4 의 같은 예측 token 을 그 model 의 자기 decoder 와 함께 쓰는 decoder 로 읽은 2.48 배와 0.26 배의 u 가 0.10 안이고 class 가 같다 | 빼지 않는다. "두 decoder 의 읽기가 다르다" 를 붙이고 견줌은 함께 쓰는 decoder 의 값으로만 한다 |
| V-pred | DINO-WM mid4 의 다시 낸 예측이 앞 평가의 저장 값과 맞는다 (같은 step 에서 token 평균의 상대 차 1e-3 안. card 가 다르면 가장 큰 차를 적는다) | 고친다 |
| V-card | PT-C-mid4 의 평가와 DINO-WM mid4 의 평가를 같은 card 종류에서 했다 | 다시 평가한다 |
| V-complete | 행, run-checkpoint, set, step 이 모두 있다 | 다시 낸다 |

## 8 Videos

사용자의 지시 (2026-12-05) 대로 영상으로 만들고 Analyst 가 분석한다. `lc6p_videos.py` 와 `onestep_videos.py` 의 법을 쓴다 (통과한 file 은 고치지 않고 부르는 새 file).

- 칸: GT | DINO-WM mid4 | PT-C mid4. 같은 episode, 같은 decoder 쌍, 칸 224 px, 작은 label, 13 frame, 3 fps, `half_speed/`, `grid.mp4`. DINO-WM 은 epoch 15 의 seed 하나 (gate 를 넘은 seed 가운데 2.48 배 u 가 가운데인 seed. 값이 나온 뒤 이 규칙으로 정한다), PT-C 는 61,170 step.
- episode: 범위 밖 여섯 크기의 row 0 과 50 (12 개), 범위 안은 0.60, 1.00, 1.60 배의 row 0 (3 개).
- 판 둘: rollout 판과 one step 판 (둘째 줄에 한 frame 앞의 실제 frame 과의 차).
- step 4, 8, 12 의 frame 을 압축하지 않은 PNG 로 저장하고 sha256 을 적는다.
- Analyst 가 볼 것 (`results/lab/analysis/cloth_mid4_ptc/video_analysis.md`, 서술):
  - 범위 밖 크기에서 그린 천이 GT 보다 큰가 작은가, 어느 step 부터 크기가 달라지는가.
  - 크기가 달라질 때의 모습: 천 전체가 고르게 커지거나 작아지는가, 가장자리가 번지는가, 모양이 학습한 크기의 천으로 바뀌는가.
  - 두 행이 눈으로 갈리는 크기와 step.
  - 천의 움직임 (gripper 가 잡은 모서리의 자리, 접힘) 이 두 행에서 GT 와 같은가.
  - 범위 안의 세 episode 에서 두 행이 GT 와 갈리는 곳.

## 9 Predictions (Designer 와 LeHami, Analyst 가 기록한다)

| # | Quantity | 예상 |
|---|---|---|
| 1 | PT-C-mid4 가 범위 안 gate 를 넘는다 | 75 % |
| 2 | 2.48 배의 표시가 "PT-C 가 덜 당긴다" | 20 % |
| 3 | 0.26 배의 표시가 "PT-C 가 덜 당긴다" | 35 % |
| 4 | H-mid4 참 | LeHami 40 %, Designer 12 % |
| 5 | 2.48 배의 표시가 "PT-C 가 더 당긴다" | 25 % |
| 6 | PT-C-mid4 의 4.2 배 class 가 kept 가 못 된다 (partial, clamped, 가를 수 없음) | 70 % |
| 7 | 학습한 네 크기 모두에서 PT-C 의 E1 이 DINO-WM 기준보다 크다 | 65 % |
| 8 | 여섯 크기 가운데 "PT-C 가 덜 당긴다" 가 셋 이상 | 15 % |

- Designer 의 근거: 아홉 크기에서 PT-C 는 0.10 배를 덜 당겼고 (0.263 대 0.456) 4.2 배는 두 행 모두 kept 였다. token manifold 의 네 arm 과 PC arm 앞의 결과에서 범위 안 one step 의 이득은 범위 밖 크기로 옮겨지지 않았다. 큰 쪽에서 PT-C 가 나을 근거를 찾지 못했다.

## 10 Limits

1. DINO-WM mid4 는 teacher forcing 의 recipe 다. PT-C 와는 자기 출력의 loss, p 입력, history 의 수, batch, dropout, lr 이 함께 다르다. 차가 나면 어느 것의 몫인지를 이 설계는 가르지 않는다. PT-C recipe split 의 결과 (`../20261202_ptc_recipe_split`, H-loss) 와 함께 읽는다.
2. PT-C 는 seed 하나다. 기준의 seed 넷이 기준 쪽의 흔들림을 보이고, PT-C 쪽의 흔들림은 모른다.
3. 두 행의 학습량이 다르다. step 수는 거의 같고 (61,170 과 61,875) batch 가 8 과 24 다. PT-C 는 clip 하나에서 11 장을 보고 DINO-WM 은 window 하나에서 2 장을 본다.
4. 기준의 checkpoint 는 저장된 epoch 14 와 15 둘이다. PT-C 는 끝의 다섯이다.
5. 기준 model 은 앞에 학습한 것이라 학습한 card 가 seed 마다 다를 수 있다 (Hardware 가 기록에서 확인해 적는다). 평가는 두 행을 같은 card 종류에서 한다.
6. u 는 decoder 가 읽은 천 pixel 의 비다. 낮은 u 가 천의 모양까지 맞다는 뜻은 못 된다. 영상 분석이 모양을 본다.
7. 끝 크기에 가까운 범위 밖 크기 (2.00 배는 d 가 약 0.22, 0.40 배는 약 0.41) 는 d 가 작아 u 의 구간이 넓다. 같은 크기의 g 가 u 에서는 크게 보인다.
8. 범위 밖의 큰 쪽 2.00 과 2.48 배, 작은 쪽 0.40 과 0.26 배는 끝 크기의 set 과 다른 episode 다 (짝이 못 된다). d 는 set 의 합으로 낸다.
9. 0.10 배와 4.2 배는 mid4 의 범위에서 멀다 (천 pixel 로 끝 크기의 약 6 분의 1 과 2.6 배). decoder 의 V-read-D 가 그 set 에서 넘는지를 먼저 본다.
10. cloth 하나, 크기 축 하나다. 학습 크기의 다른 조합 (예: 두 끝 크기와 가운데) 은 보지 않는다.

## 11 Cost and card

| 일 | 어림 | 근거 |
|---|---|---|
| token cache 를 더 냄 | GPU 0.5–1 시간, disk 약 37 GB | LC6-patch 의 cache 와 같은 크기 |
| PT-C-mid4 의 학습 | 3–6 시간 | 아홉 크기의 PT-C 와 같은 step, batch, token 수. Hardware 가 500 step bench 로 어림한다 |
| PT-C-mid4 의 평가 | 0.5–1 시간 | checkpoint 다섯, set 열한 개 |
| DINO-WM mid4 의 평가 | 0.5–1 시간 | run-checkpoint 여덟, 같은 set |
| 영상 | 0.3 시간 | – |
| 합 | 5–9 GPU 시간, 0 CU | – |

- GPU memory: 아홉 크기의 PT-C seed 0 이 24 GB card 에서 batch 8 로 학습했다. 12 GB 안으로 어림하고 Hardware 가 bench 의 peak 을 적는다.
- card: 학습 하나이고 기준은 이미 있다. PT-C-mid4 의 학습, 그 평가, DINO-WM mid4 의 평가를 한 card 에서 한다 (V-card). 먼저 비는 card 를 쓴다: GPU 0 (RTX 3090 Ti, seed 1 사슬의 MD s1 뒤) 이나 GPU 1 (RTX 3090, PC arm 뒤). 아홉 크기의 PT-C seed 0 은 GPU 1 에서 학습했으므로, 참고 행과 card 까지 맞추려면 GPU 1 이다. 판정에는 어느 쪽이든 닿지 않는다.

## 12 Requests

- Coder: mid4 목록으로 PT-C 를 학습하는 실행 (LC6-patch 의 trainer 에 목록과 통계만 바꿈), token cache 를 더 내는 일, DINO-WM mid4 의 checkpoint 를 5절의 step 과 함께 쓰는 decoder 로 읽는 평가 (`lc6p_dino_eval.py` 의 길), report (gate, u, class, D_s, 표시, H-mid4, 서술의 양), 영상, 7절의 시험. 통과한 file 은 고치지 않는다. 값 전에 알릴 것: DINO-WM mid4 의 seed 마다 저장된 checkpoint, 4.2 배와 0.10 배 set 에서 끝 크기 set 과의 d 를 내는 길, E1 을 같은 공간에서 내는 길.
- Engineer: 기준, code 의 V, 값의 V. Hardware: bench, 실행, 기준 model 의 학습 card 확인.
- Analyst: 예측의 기록, 봉인 script (값 전), 봉인된 읽기, 영상 분석.
- Designer: 값 전의 물음에 절로 답하고, V 와 봉인 뒤에 `result.md` 를 쓴다.

## 13 Answers before the values (2026-12-06T12:55:31 UTC, Analyst 의 물음 둘, code 와 값 전)

Analyst 가 봉인 script 를 쓰기 전에 읽기가 갈리는 곳 둘을 물었다. Analyst 의 안을 받는다. 6절의 문턱과 판정의 조건은 바뀌지 않는다.

1. V-read-D 로 2.48 배나 0.26 배의 set 이 판정에서 빠진 때:
   - 빠진 크기의 표시는 "읽지 않음 (V-read-D)" 다. 다른 크기로 바꿔 읽지 않는다.
   - H-mid4 는 "가르지 못함 (V-read-D)" 다. 남은 한 크기가 "PT-C 가 덜 당긴다" 면 6.3 처럼 "한쪽만 (그 크기)" 을 붙인다.
   - 다른 네 크기 가운데 빠진 set 도 같은 표시다. 예측 8 은 읽은 크기만 센다.
2. PT-C-mid4 가 범위 안 gate 를 넘지 못한 때:
   - 여섯 크기 모두 D_s 와 구간, 두 행의 u 만 적고 6.2 의 표시는 내지 않는다. class 도 내지 않는다.
   - H-mid4 는 6.1 대로 "가르지 못함 (PT-C 가 범위 안 gate 를 넘지 못함)" 이다.
   - 예측의 기록: 1 은 틀림. 2, 3, 4, 5, 6, 8 은 읽지 못함. 7 (범위 안의 E1) 은 읽는다. E1 은 실제 token 에 댄 값이라 gate 와 상관없이 뜻이 같다.
3. 기준 쪽 (gate 를 넘은 DINO-WM seed 가 둘보다 적은 때):
   - 표시와 class, H-mid4 를 내지 않는다. H-mid4 는 "가르지 못함 (기준 행이 범위 안 gate 를 넘지 못함)" 이다. 네 seed 의 u 와 gate 의 값은 seed 마다 적는다.
   - 예측 2, 3, 4, 5, 8 은 읽지 못함이다. 6 은 PT-C-mid4 가 gate 를 넘었으면 읽는다.
   - 예측 7 과 6.3 의 E1 서술은 이때 네 seed 모두의 평균을 기준으로 쓰고 "gate 를 넘지 못한 seed 를 넣음" 을 붙인다.
4. 학습 발산: PT-C-mid4 가 "학습 발산" 이면 2 와 같고, 예측 7 도 읽지 못함이다.

## 14 Answers before the values: baseline checkpoints, bootstrap, class, E1 (2026-12-06T13:01:52 UTC, Coder 의 알림과 Engineer 의 물음 셋, code 와 값 전)

6절의 문턱과 판정의 조건은 바뀌지 않는다. 3절의 "seed 마다 epoch 14 와 15" 는 14.1 로 바뀐다.

### 14.1 Stored checkpoints of the baseline (Coder)

- 사실: `mid4_s0` 과 `s3` 에는 epoch 10, 14, 15 가 있다. `s1` 과 `s2` 에는 epoch 10 과 15 만 있다. 같은 학습을 30 epoch 까지 한 run (mid4L) 과 저장된 tensor 의 크기와 CRC32 를 견주면 s0, s2, s3 은 같은 epoch 의 checkpoint 가 같다. s1 은 다르다 (mid4L 의 s1 은 다른 card 에서 학습했다).
- 정함:

| seed | 쓰는 checkpoint | 출처 |
|---|---|---|
| s0 | epoch 14, 15 | `mid4_s0` |
| s2 | epoch 14, 15 | epoch 15 는 `mid4_s2`. epoch 14 는 mid4L 의 s2 (`model_14.pth`). 두 run 의 epoch 10 과 15 가 같으므로 같은 학습이다 |
| s3 | epoch 14, 15 | `mid4_s3` |
| s1 | epoch 15 하나 | `mid4_s1`. epoch 14 가 없고 mid4L 의 s1 은 다른 학습이라 쓰지 않는다. epoch 10 은 학습의 3 분의 2 지점이라 쓰지 않는다 |

- s1 의 seed 값은 epoch 15 하나의 값이다. gate 는 그 checkpoint 하나로 본다. 다른 seed 는 3절대로 둘의 평균이고 둘이 모두 gate 를 넘어야 한다.
- V-list 에 더한다: s2 의 epoch 14 로 쓰는 file 이 mid4L 의 run 에서 왔고, 두 run 의 epoch 15 가 tensor 까지 같다 (sha256 이나 CRC32 를 적는다).
- 한계에 더한다 (10절): 11. 기준의 run-checkpoint 는 일곱이다 (s1 은 하나). seed 값에 들어가는 checkpoint 의 수가 seed 마다 다르다.

### 14.2 Bootstrap (Coder 의 2, Engineer 의 1 과 2)

- d 와 u 에는 set 이 둘 들어간다 (범위 밖 set 과 끝 크기 set `a060` 이나 `a160`). 두 set 은 다른 episode 라 따로 다시 뽑는다. 뽑는 차례는 범위 밖 set 이 먼저, 끝 크기 set 이 다음이다. d 는 뽑을 때마다 다시 낸다 (고정하지 않는다). u_rel 의 g(끝 크기) 도 다시 뽑은 끝 크기 set 의 값이다.
- 양 (크기 s 와 rollout / one step) 마다 `default_rng(0)` 을 새로 연다.
- "같은 뽑기" 의 뜻은 Engineer 가 읽은 것과 같다: 뽑은 episode 의 index 를 기준의 run-checkpoint 일곱과 PT-C-mid4 의 다섯에 같게 쓴다. 뽑을 때마다 seed 값, 기준 값 (쓰는 seed 의 평균), D_s 를 다시 낸다. D_s 의 구간은 그 10,000 개의 2.5 % 와 97.5 % 다.
- 6.2 의 "PT-C 의 u 가 모든 seed 값보다 작다" 와 "사이에 있다" 는 다시 뽑지 않은 값 (점 값) 으로 본다.

### 14.3 Class of the baseline row (Engineer 의 3)

- class 는 run-checkpoint 의 점 값으로 낸다 (5절의 표와 같다). 기준 행은 gate 를 넘은 seed 의 run-checkpoint 모두 (많으면 일곱) 이고, PT-C-mid4 는 다섯이다. 구간의 조건은 넣지 않는다.
- seed 마다의 class (그 seed 의 checkpoint 로 낸 것) 도 함께 적는다 (서술).

### 14.4 E1 and the order of the code (Coder 의 3 과 4)

- E1: 두 행 모두 visual token 196 개를 PT-C-mid4 의 통계 (mid4 학습 목록의 token 의 차원마다의 평균과 표준편차) 로 표준화한 공간에서 z1 과 copy 를 낸다. DINO-WM mid4 는 `lc6p_dino_eval` 의 길에 이 통계 file 을 넣어 낸다. 받는다.
- d 를 내는 법 (R_s 는 그 set, R_edge 는 끝 크기 set 의 Real 천 pixel 의 step 4–12 합) 도 알린 것과 같다.
- code 의 차례 (학습에 필요한 것을 먼저, 평가와 report 와 영상은 학습 중에) 를 받는다. token cache 는 겹치는 800 episode 를 앞 cache 에서 옮기고 3,000 episode 를 새로 낸다.

## Record

- 2026-12-06T12:53:28 UTC: 썼다 (사용자의 지시, Lab 의 부탁. 새 model 의 값 전).
- 2026-12-06T12:55:31 UTC: 13절을 더했다 (V-read-D 로 판정 크기가 빠진 때, PT-C 나 기준이 범위 안 gate 를 넘지 못한 때의 표시와 예측의 기록. Analyst 의 물음 둘, code 와 값 전). 6절의 문턱과 조건은 바뀌지 않았다. 앞 판은 sha256 `39826c79cec3e371` (lab-snap `ec6787d4`) 다.
- 2026-12-06T13:01:52 UTC: 14절을 더했다 (기준의 checkpoint: s0, s2, s3 은 epoch 14 와 15, s1 은 15 하나, s2 의 14 는 mid4L 의 file. bootstrap 은 두 set 을 따로 뽑고 d 를 다시 냄. class 는 run-checkpoint 의 점 값. E1 의 공간. Coder 의 알림과 Engineer 의 물음 셋, code 와 값 전). 6절의 문턱과 조건은 바뀌지 않았다. 앞 판은 sha256 `61d991a2b73c2f06` (lab-snap `58674b96`) 다.
