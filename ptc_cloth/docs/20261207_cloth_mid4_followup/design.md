# Cloth mid4, follow-up: more seeds of PT-C, and DINO-WM's predictor trained the PT-C way

- 부탁: Lab 의 message (2026-12-07). 사용자의 말 (Paper 세션을 거쳐 2026-12-07): "학습 범위를 줄였을 때, 더 잘하면 훨씬 좋은거잖아", "주장을 완성하기 위해 필요한 실험이 있다면 빠르게 진행하자". 사용자가 세우려는 문장은 "학습 크기 범위를 좁혔을 때 PT-C (의 학습 방식) 는 범위 밖 크기를 DINO-WM 보다 잘 지킨다" 다.
- 이 설계는 2026-12-07T04:37:49 UTC 에 썼다. 새 run 의 값은 없다.
- 먼저 본 것 (단서): mid4 seed 0 의 값, 판정, 서술, 영상 분석을 모두 본 뒤에 썼다 (`../20261206_cloth_mid4_ptc/result.md`, 1–12절). seed 0 에서 PT-C 는 큰 쪽 세 크기 (2.00, 2.48, 4.2 배) 에서 "PT-C 가 덜 당긴다" 였고 작은 쪽 세 크기는 가르지 못함이었다. 이 설계의 새 가설 H-big 은 그 값을 보고 세웠다. 이 때문에 H-big 의 판정은 값을 모르는 seed (1, 2) 로만 내고 seed 0 은 옆에 적는다 (4.2).
- 함께 적는 단서 셋 (사용자의 문장을 쓸 때 늘 붙인다):
  1. mid4 의 차는 one step 에 없고 rollout 에만 있다 (seed 0, 여섯 크기 모두 one step 의 표시가 "덜 당긴다" 가 아니다).
  2. 작은 쪽 세 크기는 가르지 못했다 (seed 0).
  3. 범위 안의 one step 오차 E1 은 PT-C 가 DINO-WM 의 1.5–1.6 배다 (seed 0, ln 비 0.43–0.50).
- 노출의 단서: Hardware 가 card 의 사실을 확인하며 mid4 seed 0 의 `stage1.log` 의 앞 loss 줄 일곱 (step 200–1,400) 을 출력해 보았다 (쓰지 않음, Lab 의 알림). Designer 도 이 설계를 쓰며 seed 0 의 학습 log 의 첫 줄과 마지막 두 줄 (loss, 시간, GPU memory) 을 읽었다. 모두 seed 0 의 값이고 seed 1, 2 와 M 의 값은 아니다.
- 0 CU 다. 이 머신의 GPU 둘을 쓴다 (7절).

## 1 Questions

| # | 물음 | 부분 |
|---|---|---|
| Q1 | mid4 seed 0 의 큰 쪽 결과 (PT-C 가 덜 당긴다) 가 다른 seed 에서도 나오는가 | 1 (PT-C mid4 seed 1, 2) |
| Q2 | 그 차는 PT-C 의 꼴 (q 와 p 의 state, free 꼴의 입력과 출력) 의 몫인가, 학습 방식의 몫인가 | 2 (학습 방식을 맞춘 행) |
| Q3 | 학습 크기를 더 좁히면 (9 → 4 → 2) 범위 밖의 차가 커지는가 | 3 (선택, Lab 이 정한다) |

- H-big (Designer, seed 0 을 본 뒤): mid4 로 학습한 PT-C 는 큰 쪽 세 크기 (2.00, 2.48, 4.2 배) 모두에서 DINO-WM mid4 기준보다 rollout 의 천 크기를 덜 당긴다 (6.2 의 "PT-C 가 덜 당긴다").
- H-mid4 (앞 설계의 가설, 값 전): 2.48 배와 0.26 배에서 "PT-C 가 덜 당긴다". 판정 규칙은 앞 설계 6.3 과 같고 seed 마다 읽는다. 이 가설은 seed 0 의 값 전에 세웠으므로 seed 0 도 판정에 센다.
- H-share (Q2): 큰 쪽의 차가 학습 방식의 몫인지, 꼴의 몫인지, 둘 다인지 (5절).

## 2 Rows

| 행 | 꼴 | 학습 방식 | seed | 새 학습 |
|---|---|---|---|---|
| B (기준) | DINO-WM (ViT predictor, history 1, 다음 token 을 냄) | DINO-WM mid4 (teacher forcing, batch 24, 15 epoch, dropout 0.1, 표준화 없음) | 1, 2, 3 (seed 0 은 G2 에서 빠짐) | 없음. 앞 설계의 평가 file 을 쓴다 |
| C | PT-C (q, p, free 꼴) | PT-C (5.1 의 표) | 0 (있음), 1, 2 | seed 1, 2 |
| M | DINO-WM (B 와 같은 꼴) | PT-C (C 와 같음) | 0, 1, 2 | seed 0, 1, 2 |

- B 와 M 은 꼴이 같고 학습 방식이 다르다. M 과 C 는 학습 방식이 같고 꼴이 다르다. B 대 M 의 차가 학습 방식의 몫, M 대 C 의 차가 꼴의 몫이다. 두 차의 합이 앞 설계의 D_s (B 대 C) 다.
- 기준 B 는 앞 설계 3절과 14.1 과 같다 (seed 1, 2, 3 의 run-checkpoint 다섯, 기준 값은 seed 값의 평균). 앞 설계의 기준 평가 file (`runs/cloth_mid4/eval/dino_mid4.npz` 34e268ea, RTX 3090 Ti) 을 다시 내지 않고 쓴다.

## 3 Part 1: PT-C mid4 seed 1 and 2

- recipe 는 seed 0 과 같다 (앞 설계 4절, `train_runs/cloth_mid4/PTC_s0/config.json` 81fce659). 다른 것은 seed (처음 weight 와 clip 의 차례) 와 card 둘이다. 학습 목록, token cache (index af8deff4), 표준화 통계 (29ad454f), action file (f14c3f49) 은 seed 0 과 같은 file 을 쓴다.
- 측정, gate, 표시는 앞 설계 5절, 6.1, 6.2, 13절, 14절과 같다. seed 마다 따로 낸다 (PT-C 의 seed 값은 그 seed 의 checkpoint 다섯의 평균). bootstrap 은 14.2 의 법을 seed 마다 새로 연다.
- seed 의 값은 합치지 않는다. 세 seed 의 평균이나 합친 구간을 내지 않는다.

## 4 Seed sentences

### 4.1 Per size, three seeds (C 의 seed 0, 1, 2)

크기마다 seed 셋의 표시를 아래 꼴로 적는다. X, Y 는 6.2 의 세 표시 ("PT-C 가 덜 당긴다", "다르지 않다", "PT-C 가 더 당긴다") 가운데 하나다.

| 세 seed 의 표시 | 적는 말 |
|---|---|
| X, X, X | X (세 seed) |
| X, X, 가르지 못함 | X (세 seed 가운데 둘, seed k 는 가르지 못함) |
| X, 가르지 못함, 가르지 못함 | X (seed 하나, 예비, 다른 두 seed 는 가르지 못함) |
| 가르지 못함 셋 | 가르지 못함 (세 seed) |
| X 와 Y 가 함께 있음 | 가르지 못함 (seed 사이에 다름. seed 0 은 ⋯, seed 1 은 ⋯, seed 2 는 ⋯) |

- 읽지 않은 seed (gate, 학습 발산, 끝나지 못함) 는 빼고 남은 seed 로 4.3 의 두 seed 꼴이나 한 seed 꼴을 쓴다. 뺀 seed 와 까닭을 적는다.
- "다르지 않다" 와 다른 표시가 함께 있어도 seed 사이에 다름이다.
- "세 seed" 는 seed 셋의 일치이고 구간이나 검정이 못 된다. 세 seed 의 기준 B 는 같은 값이다 (기준은 바뀌지 않는다).

### 4.2 H-big and H-mid4

- seed 마다: H-big 은 큰 쪽 세 크기의 표시가 모두 "PT-C 가 덜 당긴다" 면 참이다. 세 크기 모두 "덜 당긴다" 가 못 되고 둘 이상이 "다르지 않다" 나 "PT-C 가 더 당긴다" 면 거짓이다. 그 밖은 가르지 못함이고 "덜 당긴다" 의 크기 수를 적는다. H-mid4 는 앞 설계 6.3 대로 seed 마다 낸다.
- H-big 의 판정은 seed 1 과 2 로만 낸다 (seed 0 은 이 가설을 만든 값이다):

| seed 1 | seed 2 | H-big |
|---|---|---|
| 참 | 참 | 참 (두 seed. seed 0 도 같은 쪽) |
| 거짓 | 거짓 | 거짓 (두 seed) |
| 참 | 거짓 (또는 반대) | 가르지 못함 (seed 사이에 다름) |
| 참 또는 거짓 | 가르지 못함 | <그 판정> (seed 하나, 예비, seed 2 는 가르지 못함) (seed 1 과 2 가 바뀐 꼴도 같다) |
| 가르지 못함 | 가르지 못함 | 가르지 못함 (두 seed) |

- seed 2 가 끝나지 않거나 읽지 않으면 seed 1 하나로 "(seed 하나, 예비, seed 2 는 <까닭>)" 이다.
- H-mid4 는 세 seed 를 4.1 의 꼴로 적는다 (참, 거짓, 가르지 못함을 X, Y 자리에 넣는다).
- 작은 쪽 세 크기도 4.1 의 꼴로 적는다 (서술). 큰 쪽과 다르게 seed 0 에서 가르지 못했다.

### 4.3 Two seeds and one seed

| 두 seed 의 표시 | 적는 말 |
|---|---|
| X, X | X (두 seed) |
| X, 가르지 못함 | X (seed 하나, 예비, seed k 는 가르지 못함) |
| X, Y | 가르지 못함 (seed 사이에 다름) |
| 가르지 못함, 가르지 못함 | 가르지 못함 (두 seed) |

- 한 seed 만 읽으면 "(seed 하나, 예비)" 다.

## 5 Part 2: the row M (DINO-WM's predictor, PT-C's training)

### 5.1 What M keeps and what it takes

| 항목 | M | 출처 |
|---|---|---|
| predictor | DINO-WM 의 `models.vit.ViTPredictor` (고치지 않음): depth 6, head 16, mlp 2048, 폭 404 (visual 384 + proprio embedding 10 + action embedding 10), 자리 196 | B 와 같음 (mid4 hydra.yaml) |
| 입력과 출력 | 실제 frame 하나 (history 1) 의 token 을 받아 다음 frame 의 token 을 낸다 (차를 내지 않는다). p 를 받지 않는다 | B 와 같음 |
| action, proprio encoder | DINO-WM 의 `ProprioceptiveEmbedding` 둘 (action 30 차원 → 10, proprio 는 B 의 평가처럼 0 → 10) | B 와 같음 |
| token 표준화 | mid4 학습 token 의 차원마다의 평균과 표준편차 (29ad454f) 로 입력을 표준화하고, 출력은 표준화한 공간의 token 이다. 읽을 때 되돌린다 | C 와 같음 |
| loss | 실제 frame 3 에서 시작해 자기 출력으로 frame 4–10 (7 step) 을 내고, 표준화한 visual token 의 MSE 를 7 step 에 건다. proprio 칸에는 loss 를 걸지 않는다. p 의 항은 없다 | C 의 q 항과 같은 꼴 |
| clip, batch, step | clip 13, batch 8, 61,170 step, checkpoint 53,014 / 55,053 / 57,092 / 59,131 / 61,170 | C 와 같음 |
| optimizer | AdamW, lr 5e-5 (모든 parameter), wd 1e-3, warmup 611 뒤 cosine, gradient norm 1 로 자름, fp32, dropout 0, emb_dropout 0 | C 와 같음 |
| clip 의 차례 | 같은 seed 의 C 와 같다 (같은 sampler 와 seed) | C 와 같음 |
| 처음 weight | ViTPredictor 의 기본 init 을 seed s 로 | M 만의 것 |

- 학습 방식에 dropout 을 넣었다. B 는 0.1, C 는 0 이다. Lab 이 적은 묶음 (token 표준화, 61,170 step, lr 5e-5, batch 8, fp32, 자기 출력 7 step) 에 학습의 규제인 dropout 을 더했다 (한계 2).
- history 의 수 (B 와 M 은 1, C 는 넷) 는 꼴에 넣었다. C 는 frame 넷에서 p 를 내기 때문이다.
- 측정은 3절과 같다. M 의 rollout 은 B 처럼 실제 frame 3 에서 시작해 step 4–12 를 낸다. E1 은 앞 설계 14.4 의 공간 (PT-C-mid4 의 통계로 표준화) 에서 낸다.

### 5.2 Differences and marks

크기 s 와 seed k 마다:

| 양 | 정의 | 양수의 뜻 |
|---|---|---|
| D_way | u_s(기준 B, seed 1–3 의 평균) − u_s(M seed k) | 학습 방식이 범위 쪽으로 옮기는 몫을 줄였다 |
| D_form | u_s(M seed k) − u_s(C seed k) | 꼴이 범위 쪽으로 옮기는 몫을 줄였다 |

- D_way 의 표시: 앞 설계 6.2 의 표에서 "PT-C" 를 "M" 으로 바꿔 쓴다 ("M 이 덜 당긴다": D ≥ 0.10, 아래 끝 > 0, M 의 u 가 기준 seed 값 모두보다 작다. "다르지 않다": \|D\| < 0.05 이고 M 의 u 가 기준 seed 값의 가장 작은 값과 큰 값 사이. "M 이 더 당긴다": D ≤ −0.10, 위 끝 < 0, M 의 u 가 모든 seed 값보다 큼).
- D_form 의 표시: "꼴이 덜 당긴다" 는 D ≥ 0.10 이고 아래 끝 > 0. "다르지 않다" 는 \|D\| < 0.05 이고 구간이 −0.10 … +0.10 안. "꼴이 더 당긴다" 는 D ≤ −0.10 이고 위 끝 < 0. 그 밖은 가르지 못함이다. M 과 C 는 같은 seed 의 짝이라 기준 seed 의 범위 조건은 없다.
- 구간: 앞 설계 14.2 의 bootstrap 에 M 의 run-checkpoint 다섯을 더해 같은 뽑기로 낸다 (양마다 `default_rng(0)`).
- 판정에 쓰는 크기는 큰 쪽 세 크기다. 작은 쪽 세 크기도 같은 표를 내고 서술로 적는다. one step 의 u 로도 같은 표를 내고 서술로 적는다.

### 5.3 H-share (seed 마다)

| 답 | 조건 (큰 쪽 세 크기) |
|---|---|
| 학습 방식 | D_way 가 셋 모두 "M 이 덜 당긴다" 이고, D_form 이 둘 이상 "다르지 않다" 이며 "꼴이 덜 당긴다" 가 없다 |
| 꼴 | D_form 이 셋 모두 "꼴이 덜 당긴다" 이고, D_way 가 둘 이상 "다르지 않다" 이며 "M 이 덜 당긴다" 가 없다 |
| 둘 다 | D_way 의 "M 이 덜 당긴다" 가 둘 이상이고 D_form 의 "꼴이 덜 당긴다" 도 둘 이상 |
| 가르지 못함 | 그 밖 |

- 읽는 조건: 그 seed 의 M 과 C 가 모두 6.1 의 gate (checkpoint 다섯 가운데 넷 이상) 를 넘는다. 넘지 못하면 그 seed 는 "읽지 않음 (<행> 의 gate)" 이다.
- seed 셋의 답을 4.1 의 꼴로 적는다 (X, Y 자리에 "학습 방식", "꼴", "둘 다" 를 넣는다). M 은 값이 없는 새 행이므로 seed 0 도 판정에 센다. 다만 seed 0 의 C 와 B 의 값은 이미 알려져 있다 (단서로 붙인다).
- 반대쪽의 서술: D_way 나 D_form 이 "더 당긴다" 인 크기가 있으면 표시와 함께 적는다 (예: 학습 방식이 u 를 줄이고 꼴이 늘린 때).
- 범위 안의 서술: 다섯 크기에서 ln(E1_M ÷ E1_B) 와 ln(E1_C ÷ E1_M). 단서 3 (C 의 E1 이 B 의 1.5–1.6 배) 이 학습 방식의 몫인지 꼴의 몫인지를 같은 꼴로 적는다.

### 5.4 The paper's word (사용자가 고를 말)

| H-share 의 문장 | 논문에 쓸 말 |
|---|---|
| 학습 방식 (세 seed 나 두 seed) | "PT-C 의 학습 방식" (token 표준화, 자기 출력 7 step, 61,170 step 의 lr 5e-5 cosine, batch 8, fp32, dropout 0). DINO-WM 의 predictor 도 이 방식으로 학습하면 덜 당긴다 |
| 꼴 (세 seed 나 두 seed) | "PT-C" (q 와 p 의 state 와 그 predictor) |
| 둘 다 | "PT-C 의 꼴과 학습 방식" (둘 모두 몫이 있다) |
| 가르지 못함, seed 사이에 다름, seed 하나 | "PT-C 의 recipe 로 학습한 model" (어느 쪽의 몫인지 적지 않는다) |

- "학습 방식" 이 답이어도 그 묶음 가운데 어느 것 (예: 자기 출력 loss, 표준화) 의 몫인지는 이 설계가 가르지 않는다 (한계 3). recipe split (`../20261202_ptc_recipe_split/result.md`) 에서 C 의 꼴로는 자기 출력 loss 가 0.10 배 천의 u_edge 를 늘렸다 (H-loss 거짓, 반대 방향, 세 seed). 큰 쪽과 M 의 꼴에서도 같은지는 모른다.
- 사용자의 문장은 H-big 이 참일 때만 큰 쪽에 대해 쓴다: "학습 크기를 네 개로 좁히면 <5.4 의 말> 은 큰 쪽 범위 밖 크기 (2.00–4.2 배) 의 천 크기를 DINO-WM 보다 잘 지킨다 (<seed 의 말>)". 작은 쪽은 4.1 의 문장을 따로 적는다. 1절의 단서 셋을 함께 적는다. "범위 밖 크기를" (큰 쪽과 작은 쪽 모두) 로 쓰는 것은 작은 쪽 세 크기도 4.1 에서 "PT-C 가 덜 당긴다 (두 seed 이상)" 일 때만이다.

## 6 Part 3 (선택): two sizes

- 조건 mid2: 0.80 배와 1.25 배로 학습한다 (mid4 목록에서 그 두 크기의 1,900 episode). 범위는 0.80–1.25 배이고, 0.60 배와 1.60 배가 범위 밖으로 들어온다.
- 행: C (PT-C) 와 B 의 짝 (DINO-WM mid2). mid2 로 학습한 DINO-WM 은 없다. 새로 학습해야 하고, 지금의 B 는 image 로 학습한 원래 pipeline 이다. token cache 에서 DINO-WM 의 원래 방식 (teacher forcing, batch 24, 61,875 step, dropout 0.1) 으로 학습하는 trainer 를 Coder 가 새로 써야 한다 (PushT 의 D-eq trainer 와 같은 길, V-deq-loss 같은 시험).
- 읽기 (서술만): 세 조건 (아홉, 넷, 둘) 에서 모두 범위 밖인 크기는 0.10 배와 4.2 배다. 조건마다 u 의 단위 (끝 크기) 가 달라 u 를 나란히 놓지 않고, g (범위 쪽으로 옮긴 log 크기) 의 차 g_B − g_C 를 나란히 적는다. 아홉 크기의 값은 LC6-patch 의 같은 도구의 값이다. seed 하나씩이고 세 점이라 "차가 커진다" 는 판정이 못 된다.
- 비용: Coder 의 trainer 와 시험, DINO-WM mid2 학습 (RTX 3090 Ti 에서 3–5 시간 어림), PT-C mid2 학습 (2.6–3 시간), 평가 둘 (1 시간). GPU 7–9 시간, memory 는 mid4 의 행과 같은 크기로 어림한다.
- card: 하면 두 행 모두 RTX 3090 Ti (GPU 0) 에서 학습하고 평가한다 (두 행이 같은 card 종류, 평가는 7.2 와 같다). Part 1, 2 의 GPU 0 차례가 끝난 뒤다.
- Designer 의 권고: 1 과 2 를 먼저 한다. 3 은 2 의 M seed 0 이 읽힌 뒤, GPU 가 비어 있을 때만 한다. 까닭: 3 은 판정을 내지 못하고 (seed 하나, 세 점), 새 trainer 가 필요하다. 사용자의 문장에는 1 과 2 가 닿는다. 정하는 것은 Lab 이다.

## 7 Cards, order, cost

### 7.1 Facts

- 기록의 확인: mid4 의 PT-C seed 0 (`train_runs/cloth_mid4/PTC_s0`) 은 GPU 0 (RTX 3090 Ti) 에서 학습하고 평가했다 (config 의 device, Engineer 기록 7–9절). 아홉 크기의 PT-C seed 0 (LC6-patch) 이 GPU 1 (RTX 3090) 이다. Lab 의 message 의 "seed 0 = GPU 1 (3090)" 은 아홉 크기의 run 이다. 이 설계는 기록대로 mid4 seed 0 = RTX 3090 Ti 로 정한다.
- 기준 B 의 평가와 C seed 0 의 평가는 RTX 3090 Ti 에서 했다 (V-card).
- C seed 0 의 학습 (Hardware, Lab 의 알림): 혼자 돌 때 0.152 s/step, 61,170 step 에 약 2.6 시간, card memory 4,501 MiB (log 의 torch peak 은 3.7 GiB). 앞 bench 의 15.2 GiB 와 1.011 s/step 은 card 를 나눠 쓸 때의 값이라 쓰지 않는다. 평가 다섯과 기준의 다시 냄, report, 영상이 약 40 분 (17:22–18:04Z).
- token cache (35 GB) 와 cloth 의 source 는 이 머신에만 있다. cloth 의 학습과 평가는 이 머신의 card 둘 (GPU 0 RTX 3090 Ti, GPU 1 RTX 3090) 에서만 한다. 두 card 모두 memory 는 넉넉하다.

### 7.2 Card rules

- 학습: 같은 seed 의 M 과 C 는 같은 card 종류에서 학습한다 (D_form 이 같은 seed, 같은 card 의 짝). M seed 0 은 C seed 0 과 같은 RTX 3090 Ti (GPU 0) 다.
- 평가: 판정에 들어가는 모든 평가 (C 와 M 의 모든 seed) 는 RTX 3090 Ti (GPU 0) 에서 한다. 기준 B 와 C seed 0 의 평가 file 이 그 card 이므로 다시 내지 않는다 (V-card). RTX 3090 에서 학습한 run 은 평가만 GPU 0 에서 한다. 학습 card 와 평가 card 가 다른 seed 를 기록에 적는다 (recipe split 의 seed 2 에서 평가 card 의 몫은 u 로 1.5e-4 아래였다).
- 한 card 에서 run 둘을 함께 실행할지는 predictor 비교 설계 3.3 의 조건 (처리량의 합 1.2 배 이상, memory 최댓값의 합 + 2,048 MiB 가 card 안) 으로 Hardware 가 정한다. 바꿔도 결과는 같은 recipe 다.

### 7.3 Order (권고)

| card | 차례 | 어림 |
|---|---|---|
| GPU 1 (RTX 3090, 지금 빔) | C seed 1 → M seed 1 | 각 3–3.5 시간 |
| GPU 0 (RTX 3090 Ti, P-L-F s1 뒤, 05:00Z 어림) | M seed 0 → C seed 2 → M seed 2 → 모든 평가와 report, 영상 | 학습 각 2.7–3 시간, 평가 run 하나 0.3–0.5 시간 |

- M seed 0 을 GPU 0 의 첫째로 놓는다. 이미 있는 C seed 0 과 짝이 되어 Q2 의 첫 답 (한 seed) 이 가장 일찍 나온다.
- 학습이 끝난 run 은 GPU 0 의 학습 사이에 평가를 넣지 않고, GPU 0 의 학습이 끝난 뒤 한꺼번에 평가한다. 다만 seed 1 의 두 run 과 M seed 0 이 끝나면 그 셋의 평가를 먼저 해서 한 seed 의 예비 결과를 낸다 (차례는 Hardware 가 정한다).
- 시간이 모자라면 줄이는 차례: 영상의 M 칸, seed 2 의 두 run (그때는 4.3 의 두 seed 꼴), Part 3.

### 7.4 GPU time and memory per row

| 행 | GPU 시간 (학습) | GPU 시간 (평가) | GPU memory peak |
|---|---|---|---|
| C seed 1 (RTX 3090) | 3–3.5 시간 | 0.3–0.5 시간 (RTX 3090 Ti) | 4,501 MiB (seed 0 의 card memory) |
| C seed 2 (RTX 3090 Ti) | 2.6 시간 | 0.3–0.5 시간 | 4,501 MiB |
| M seed 0, 2 (RTX 3090 Ti) | 2.5–3.5 시간 | 0.3–0.5 시간 | 4–7 GiB 어림 (C 와 같은 token 수와 같은 7 step 의 backward, 폭 404) |
| M seed 1 (RTX 3090) | 3–4 시간 | 0.3–0.5 시간 (RTX 3090 Ti) | 4–7 GiB 어림 |
| report, 영상 | CPU, 영상은 0.3 시간 | – | – |
| 합 (Part 1, 2) | 학습 14–18 시간, 평가 2–2.5 시간 | | 0 CU |

- M 의 시간과 peak, RTX 3090 의 C 의 시간은 Hardware 가 bench (GPU 1 의 200 step bench 포함) 로 고친다. 두 card 로 나누면 05:00Z 에서 15:00Z 안팎 (KST 14:00–24:00) 에 끝난다고 어림한다.

## 8 Checks

| Check | 통과 | 넘지 못하면 |
|---|---|---|
| V-form-M | M 의 module 에 DINO-WM mid4 seed 1 의 epoch 15 weight (predictor, action, proprio encoder) 를 넣고 표준화를 끈 길로 낸 one step 이 `lc6p_dino_eval` 의 길로 낸 같은 frame 의 one step 과 상대 1e-5 안. parameter 수가 B 의 그 부분과 같다 | code 를 고친다 |
| V-way-M | M 의 config 에서 학습 방식의 칸 (step, batch, clip, 자기 출력 7, lr, wd, schedule, clip norm, fp32, dropout 0, 표준화 통계 29ad454f, cache af8deff4, action file f14c3f49) 이 C 의 같은 seed 의 config 와 같다 | 고친다 |
| V-loss-M | 같은 weight 와 batch 에서 frame 4 의 loss 항이 실제 frame 3 에서 낸 teacher forcing 의 one step MSE 와 bit 같고, frame 5 부터는 입력만 자기 출력으로 바뀐다 | 고친다 |
| V-order | 같은 seed 의 M 과 C 의 처음 세 batch 의 clip 번호가 같다 | 고친다 |
| V-seed | C seed 1, 2 의 config 가 C seed 0 의 config 와 seed, 시각, card 칸만 다르다 | 고친다 |
| V-card | 판정에 들어가는 평가가 모두 RTX 3090 Ti 다 | 그 card 에서 다시 평가한다 |
| V-complete | 행, seed, checkpoint, set, step 이 모두 있다 | 다시 낸다 |

- 발산: 앞 설계 4절대로 한 번 다시 실행하고, 다시 멈추면 "학습 발산" (그 seed 의 그 행은 gate 를 넘지 못함) 이다. host 의 사고는 gate 의 실패가 못 되고, 같은 seed 로 한 번 다시 한다.
- 통과한 file 은 고치지 않는다. seed 인자판과 M 의 trainer 는 새 file 이다. seed 0 으로 C 를 실행하면 통과한 C seed 0 의 config 와 처음 200 step 의 loss 가 같아야 한다 (같은 card 에서).

## 9 Videos

- 칸: GT | DINO-WM mid4 (B) | M | PT-C mid4 (C). 앞 설계 8절의 법 (같은 decoder 쌍, 칸 224 px, 13 frame, 3 fps, `half_speed/`, `grid.mp4`, step 4, 8, 12 의 PNG) 이다. B 는 앞 영상과 같은 seed 2 epoch 15, M 과 C 는 seed 1 의 61,170 step 이다 (seed 1 이 없으면 seed 0). seed 는 file 이름에 적는다. label 은 영문이다.
- episode 는 앞 설계 8절과 같다 (범위 밖 여섯 크기의 row 0 과 50, 범위 안 0.60, 1.00, 1.60 배의 row 0).
- Analyst 가 볼 것 (`results/lab/analysis/cloth_mid4_ptc/video_analysis_followup.md`, 서술): 큰 쪽 (4.2 배) 에서 seed 0 의 모습 (DINO-WM 의 천이 step 8 부터 줄고 아래 자락이 먼저 없어짐, PT-C 는 V 꼴을 지킴) 이 seed 1 에서도 나오는가. M 의 천은 B 쪽인가 C 쪽인가. 범위 안 1.00 배와 1.60 배의 step 12 에서 M 이 꼴을 지키는가.

## 10 Predictions (Designer, seed 0 을 본 뒤, Analyst 가 기록한다)

| # | Quantity | 예상 |
|---|---|---|
| 1 | C seed 1 과 seed 2 가 모두 gate 를 넘는다 | 85 % |
| 2 | H-big 이 "참 (두 seed)" | 40 % |
| 3 | 2.48 배의 표시가 "PT-C 가 덜 당긴다 (세 seed)" | 45 % |
| 4 | 작은 쪽 세 크기 가운데 "PT-C 가 덜 당긴다 (두 seed 이상)" 가 하나라도 있다 | 25 % |
| 5 | M 이 세 seed 모두 gate 를 넘는다 | 70 % |
| 6 | H-share 가 "학습 방식" (두 seed 이상) | 35 % |
| 7 | H-share 가 "꼴" (두 seed 이상) | 15 % |
| 8 | H-share 가 가르지 못함이나 seed 사이에 다름 | 40 % |
| 9 | 범위 안 다섯 크기 모두에서 M 의 E1 이 B 보다 크다 (seed 0) | 60 % |

- 까닭: seed 0 의 큰 쪽 D 는 0.119–0.239 이고 4.2 배의 구간 아래 끝 (0.097) 이 0.10 근처다. seed 가 바뀌면 큰 쪽 셋 가운데 하나가 가르지 못함으로 떨어질 수 있다. 큰 쪽의 차가 one step 에 없고 rollout 에만 있으므로 자기 출력 loss 가 몫을 가질 수 있다고 본다. recipe split 에서는 R-TF-q (q 만, teacher forcing) 도 all9-lr 보다 0.10 배를 0.21 덜 당겼다 (학습 방식의 다른 칸의 몫). 꼴만의 몫은 낮게 본다.

## 11 Limits

1. H-big 은 seed 0 의 값을 보고 세웠다. 판정은 seed 1, 2 로 내지만 큰 쪽 세 크기를 고른 것은 seed 0 의 값이다.
2. "학습 방식" 은 여러 칸의 묶음이다 (token 표준화, 자기 출력 7 step loss, step 수와 lr 과 schedule, batch, fp32, dropout). M 은 그 묶음을 한꺼번에 바꾼다. 어느 칸의 몫인지는 가르지 않는다.
3. "꼴" 도 묶음이다 (p 입력, history 넷, 차를 내는 출력, 입력과 출력의 Linear). D_form 은 그 묶음의 몫이다.
4. 기준 B 는 seed 셋 (run-checkpoint 다섯) 의 평균 하나다. C 와 M 은 seed 마다 견준다. B 의 seed 는 C, M 의 seed 와 짝이 아니다.
5. 학습 card 가 seed 사이에 다르다 (seed 1 은 RTX 3090, seed 0 과 2 는 RTX 3090 Ti). seed 사이의 차에는 card 의 몫이 들어 있다. 평가는 모두 RTX 3090 Ti 다.
6. 앞 설계의 한계 1–11 이 남는다. 특히 u 는 decoder 가 읽은 천 pixel 의 비이고 모양까지 맞다는 뜻이 못 된다 (영상이 본다).
7. M 의 proprio 입력은 B 의 평가처럼 0 이다. B 는 학습 때 dataset 의 proprio 를 받았다 (cloth 의 proprio 는 action 쪽 값이 아니다). M 과 B 의 차에는 이 몫도 있다.
8. cloth 하나, 크기 축 하나다.

## 12 Requests

- Coder: C 의 seed 인자판 (통과한 `m4_train` 을 부르는 새 file), M 의 trainer (C 의 trainer 에서 model 과 loss 만 DINO-WM 의 ViTPredictor 와 visual MSE 로 바꾼 새 file), M 의 평가 (C 의 평가 길에 M 의 module), report 의 새 판 (3절의 seed 마다의 표, 4절의 문장, 5.2 의 D_way 와 D_form 과 표시, 5.3 의 H-share), 영상, 8절의 시험. 값 전에 알릴 것: M 의 parameter 수, B 가 학습 때 받은 proprio 의 값, 500 step bench.
- Engineer: 기준 file, code 의 V, 값의 V. Hardware: card 의 배치 (7절), bench, 실행, 학습 card 의 기록. Analyst: 예측 1–9 의 기록, 봉인 script (새 run 의 값 전), 봉인된 읽기, 영상 분석.
- Designer: 값 전의 물음에 절로 답하고, V 와 봉인 뒤에 `result.md` 를 쓴다. seed 하나의 예비 결과 (seed 1 이나 M seed 0) 가 먼저 나오면 그 절을 먼저 쓴다.

## 13 Answers before the values: the bootstrap draws, V-seed, V-form-M (2026-12-07T04:40:52 UTC, Engineer 의 물음 셋, 새 run 의 값 전)

Engineer 의 기준 file (`results/lab/shared/engineer/20261207_cloth_mid4_followup.md`, F1–F14) 의 물음 셋에 답한다. 판정, 문턱, 예측은 바뀌지 않는다.

1. 5.2 의 뽑기: 맞다. seed k 하나에서 C 의 D_s (3절, 앞 설계 6.2), D_way, D_form 을 같은 뽑기로 낸다.
   - 크기와 양 (rollout, one step) 마다 `default_rng(0)` 을 새로 연다. 범위 밖 set 을 먼저 뽑고 끝 크기 set 을 다음에 뽑는다 (앞 설계 14.2).
   - 뽑은 episode 의 index 를 기준 B 의 run-checkpoint 다섯, C seed k 의 다섯, M seed k 의 다섯에 같게 쓴다. 뽑을 때마다 B 의 seed 값과 기준 값, C 와 M 의 seed 값, D_s, D_way, D_form 을 다시 낸다.
   - seed 가 바뀌어도 `default_rng(0)` 으로 다시 연다. 3절의 "seed 마다 새로 연다" 는 이 뜻이다. 이 때문에 seed 0, 1, 2 의 구간은 같은 episode 뽑기 위에서 나고, seed 사이의 차는 model 의 차다.
   - C seed 0 의 D_s 는 이 법으로 다시 내면 앞 설계의 값과 같아야 한다 (같은 뽑기, 같은 file). 다르면 code 를 고친다.
2. V-seed: 맞다. seed 에서 따라 나오는 칸 (처음 weight 의 sha: projector, predictor 와 그 밖의 처음 weight, clip 차례의 기록이 있으면 그 값) 도 다른 칸에 넣는다. 그 밖의 칸 (recipe, 학습 목록, cache, 통계, action file, code sha) 은 seed 0 과 같아야 한다. M 의 V-way-M 도 같은 법으로 읽는다.
3. V-form-M 의 frame:
   - set: 범위 안 1.00 배 (`ind` 의 test) 의 row 0–7 (episode 여덟) 과 범위 밖 2.48 배 (`a248` 의 test) 의 row 0–3 (episode 넷).
   - step: 실제 frame 3 에서 낸 step 4 와 실제 frame 7 에서 낸 step 8 의 one step.
   - 양: episode 와 step 마다 \|\|z_M − z_eval\|\| ÷ \|\|z_eval\|\| (z 는 196 × 384 의 visual token, 표준화 전의 단위). 가장 큰 값이 1e-5 안이면 통과다.
   - card 는 RTX 3090 Ti, fp32 다. weight 는 DINO-WM mid4 seed 1 의 epoch 15 다 (5.1, 8절).

## 14 Coder's facts: parameters, proprio, the proprio channel in the rollout (2026-12-07T05:03:49 UTC, Coder 의 알림, 새 run 의 값 전)

Coder 가 값 전에 알린 사실과 정한 것에 답한다. 판정, 문턱, 예측은 바뀌지 않는다.

1. M 의 parameter 는 19,964,562 개다 (predictor 19,964,232, action encoder 310, proprio encoder 20). B (mid4 seed 1 epoch 15) 의 세 부분과 같다. V-form-M 의 parameter 수 조건에 이 값을 쓴다.
2. B 가 학습 때 받은 proprio 는 0 이다. `datasets/acwm_phys_dset.py` 의 `get_frames` 가 proprio 로 `torch.zeros(len(frames), 1)` 을 준다 (proprio_dim 1). 평가의 길과 같은 값이다.
   - 11절의 한계 7 ("B 는 학습 때 dataset 의 proprio 를 받았다") 은 사실과 다르다. 지우지 않고 이 줄로 고친다. B 와 M 의 proprio 입력은 모두 0 이고, 이 몫은 없다.
3. rollout 에서 proprio 칸에 무엇을 넣는가 (Coder 가 정한 것을 바꾼다):
   - Coder 의 안: 둘째 step 부터는 `VWorldModel._rollout` 처럼 예측한 proprio 칸을 다음 입력으로 쓰고 action 칸만 바꾼다.
   - 문제: 5.1 대로 M 은 proprio 칸에 loss 를 걸지 않는다. 그러면 자기 출력 7 step 의 학습에서 visual 의 loss 가 예측한 proprio 칸을 거쳐 뒤로 흐르고, M 은 token 마다 10 차원의 칸을 visual 이 아닌 자기 state 로 쓰게 배울 수 있다. B 는 teacher forcing 에서 proprio 칸에 늘 proprio_encoder(0) 을 받았고 loss 가 예측한 칸을 그 값으로 맞췄다. 그 칸이 M 에서만 자유로운 state 가 되면 꼴이 B 와 달라진다.
   - 정함: M 의 학습과 평가 모두, 모든 step 에서 proprio 칸의 입력은 proprio_encoder(0) 이다 (이 data 에서 proprio 는 늘 0 이고 미래의 정보가 아니다). 예측한 proprio 칸은 버린다. action 칸은 그 step 의 action 이다. visual 칸만 자기 출력을 받는다.
   - 기준 B 의 저장된 평가 (`dino_mid4.npz`) 는 `_rollout` 대로 예측한 proprio 칸을 이었다. B 는 그 칸을 proprio_encoder(0) 으로 맞추게 학습했으므로 두 길의 차는 작다고 보지만 확인하지 않았다. 한계 7 을 이 내용으로 바꿔 적는다: "기준 B 의 rollout 은 예측한 proprio 칸을 잇고, M 은 proprio_encoder(0) 을 받는다."
   - V-form-M 은 one step 만 보므로 이 정함에 닿지 않는다. V-loss-M 에 더한다: 같은 weight 와 batch 에서 step 5–10 의 proprio 칸 입력이 proprio_encoder(0) 과 bit 같다.
   - Coder 는 통과한 file 을 고치지 않고 새 판으로 쓰고, Engineer 에게 V 를 다시 맡긴다.
4. 500 step bench 는 Hardware 가 M 의 실행의 첫 단계로 낸다 (`runs/cloth_mid4/mtrain_s<S>/bench.json`). 받는다.

## 15 The paper's word when two of three seeds agree (2026-12-07T05:13:28 UTC, Coder 의 물음, 새 run 의 값 전)

- 물음: 5.4 의 "세 seed 나 두 seed" 에 4.1 의 "X (세 seed 가운데 둘, seed k 는 가르지 못함)" 이 드는가. Coder 는 report 에서 이 꼴을 "PT-C 의 recipe 로 학습한 model" 로 옮겼다.
- 정함: 들어간다. "X (세 seed 가운데 둘, seed k 는 가르지 못함)" 이면 5.4 의 X 의 말 ("PT-C 의 학습 방식", "PT-C", "PT-C 의 꼴과 학습 방식") 을 쓰고, 논문의 문장에 "(세 seed 가운데 둘, seed k 는 가르지 못함)" 을 붙인다.
- 까닭: 두 seed 만 읽혔을 때의 "X (두 seed)" 와 같은 근거 (seed 둘의 일치, 반대쪽 seed 없음) 다. 남은 seed 는 반대쪽을 가리키지 않았다. 반대쪽 표시가 있으면 4.1 대로 "seed 사이에 다름" 이고 5.4 의 마지막 줄 (recipe 의 말) 이다.
- 4.1 의 "X (seed 하나, 예비, 다른 두 seed 는 가르지 못함)" 은 5.4 의 마지막 줄 ("PT-C 의 recipe 로 학습한 model") 이다. Coder 의 다른 옮김은 받는다.

## 16 Reading Part 1 before Part 2 (2026-12-07T07:48:03 UTC, Lab 의 물음, 새 run 의 값 전)

Lab 이 물었다: Part 1 (3절, 4절의 H-big, H-mid4, 작은 쪽) 은 C seed 1, 2 와 기준 B 만 쓴다. C seed 1 의 평가가 끝나면 그 값이 모두 있다. M seed 2 의 학습 (끝 어림 13:15Z) 을 기다리지 않고 Part 1 을 먼저 읽어도 되는가. 판정, 문턱, 예측은 바뀌지 않는다. Designer 는 이 절을 새 run 의 값을 보지 않고 썼다.

1. 정함: 된다. Part 1 을 먼저 읽고, M 의 행이 모두 끝나면 Part 2 를 읽는다. 12절의 "seed 하나의 예비 결과가 먼저 나오면 그 절을 먼저 쓴다" 와 같은 길이다.
2. 판독이 두 번이 되는 것: 봉인 script (`cl_m4f_read.py`) 와 Coder 의 report 는 값 전에 고정되었고 두 번 모두 같은 file 을 쓴다. 규칙을 값 뒤에 바꾸는 일이 생기지 않는다. 13.1 대로 뽑기는 크기와 양마다 `default_rng(0)` 을 새로 열고 같은 index 를 모든 행에 쓰므로, B 와 C 의 값과 D_s 는 M 의 행이 있든 없든 같아야 한다.
   - 확인: 둘째 판독 (모든 행) 에서 Part 1 의 값 (C 의 gate, u, D_s 와 구간, 표시, 4절의 문장) 이 첫째 판독과 bit 같아야 한다. 다르면 첫째 판독을 Part 1 의 판정으로 두고, 차와 까닭을 result.md 에 적는다. Engineer 가 둘째 값 V 에서 이 같음을 본다.
3. Part 2 의 판정에 닿는 노출:
   - Part 1 이 여는 값은 C seed 1, 2 의 u 와 기준 B 의 u 다. D_form = u(M) − u(C) 의 한쪽이다.
   - 닿지 않는 까닭: M 의 학습, 평가, 판정 규칙 (5.2, 5.3, 13–15절) 과 code 는 이미 고정되었고 Engineer 를 넘었다. 남은 M 의 run 에서 사람이 고르는 것은 없다 (card, 차례, step 은 7절과 Hardware 의 chain 대로).
   - 막을 것: Part 1 이 열린 뒤에는 Part 2 의 규칙, 문턱, M 의 recipe, 평가할 checkpoint, 다시 학습할지를 바꾸지 않는다. host 사고가 나면 8절의 규칙 (같은 seed 로 한 번 다시) 만 쓴다. 이 밖의 물음이 생기면 Designer 가 절로 답하되, 그 절의 머리에 "Part 1 의 값을 본 뒤" 를 적고 판정의 규칙은 바꾸지 않는다.
   - M seed 0, 1 의 값이 Part 1 의 판독 때 이미 나와 있어도 Part 1 에서는 읽지 않는다 (Analyst 와 Designer 모두). Part 2 는 M 의 세 seed 를 한 번에 읽는다.
4. result.md 의 차례: Part 1 의 판정 절 → lab-snap → Part 1 의 봉인 판독과 견줌 → (M 이 끝난 뒤) Part 2 의 판정 절 → lab-snap → Part 2 의 견줌 → 영상. Part 2 의 절 머리에 "Part 1 의 값을 본 뒤에 쓴 절" 을 적는다. 사용자의 문장 (5.4) 은 Part 2 의 H-share 가 나온 뒤에 정한다. Part 1 의 절에서는 H-big 의 판정과 "<5.4 의 말>" 의 자리를 비운 문장만 적는다.
5. 영상 (9절) 은 M 의 칸이 있어 Part 2 뒤에 한 번 낸다.

## 17 Part 3 is run: two training sizes (mid2) (2026-12-07T10:33:06 UTC, Lab 의 결정, mid2 의 값 전)

- Lab 이 Part 3 (6절) 을 지금 하기로 정했다. 까닭은 셋이다: GPU 1 (RTX 3090) 이 빈다 (M seed 2 는 C seed 2 와 같은 card 라 GPU 0 에서 돈다), Part 1 의 값 V 가 통과했다, Part 3 은 서술이라 판정 규칙을 맞출 일이 없다.
- 노출의 단서: 이 절은 Part 1 의 값 V 가 통과한 뒤에 썼다. 첫 글 (17.8 의 예측 포함) 은 Part 1 의 값을 보지 않고 썼다. 넣기 전에 Designer 는 Part 1 의 봉인 판독의 요지를 받았고, Lab 의 부탁으로 result.md 의 Part 1 절 (1–2절) 을 먼저 써서 Part 1 의 값을 모두 보았다. 그 뒤 고친 곳은 Coder 가 알린 사실에 따른 B-mid2 의 trainer 와 정밀도 (17.2, 17.3, 17.5 의 단서) 뿐이고, 예측과 17.5 의 적는 말은 고치지 않았다. mid2 의 값은 없다.
- Part 2 에 닿는 사실 하나 (판정 규칙은 바꾸지 않는다, 16.3): Coder 의 확인으로 기준 B 는 TF32 와 bf16 autocast 로 학습했다. M 과 C 는 fp32 다. 이 정밀도의 차는 5.2 의 D_way (B 대 M) 에 들어가는 학습 방식의 묶음 (11절 한계 2) 의 한 칸이다. D_form (M 대 C) 에는 들어가지 않는다. Part 2 의 result 에 이 단서를 적는다.
- 6절은 지우지 않는다. 6절의 card ("두 행 모두 RTX 3090 Ti 에서 학습") 와 비용은 이 절로 바뀐다. 1–16절의 판정, 문턱, 예측은 바뀌지 않는다. Part 3 은 판정을 내지 않는다.

### 17.1 Training list and cache

- mid2 목록: mid4 목록 (2절, 앞 설계 2절) 가운데 a080 과 a125 의 episode 다. 크기마다 950 개, 합 1,900 개다. 번호는 mid4 목록과 같다 (번호를 40 으로 나눈 나머지가 0–18).
- token cache: mid2 목록은 mid4 목록의 부분이다. mid4 의 cache (index af8deff4) 에 모든 episode 가 있어 새로 낼 cache 는 없다. Coder 는 mid4 cache 의 index 에서 mid2 의 1,900 episode 를 고르는 목록 file 을 낸다 (cache 를 옮기거나 다시 내지 않는다).
- 표준화 통계: mid2 목록의 token 에서 차원마다의 평균과 표준편차를 새로 낸다 (앞 설계 4절의 "학습 목록의 token 에서 낸다" 규칙). action 의 정규화도 mid2 목록의 행에서 낸다 (mid4 가 mid4 목록에서 낸 것과 같은 규칙). 두 행이 같은 통계 file 과 action file 을 쓴다.
- V-list-2: mid2 목록이 mid4 목록의 a080, a125 부분과 번호까지 같고, 크기마다 950 개다. 고른 cache 의 token 이 mid4 cache 의 같은 episode, 같은 frame 과 bit 같다 (표본 64 frame).

### 17.2 Rows

| 행 | 꼴과 학습 방식 | step, batch | checkpoint | seed |
|---|---|---|---|---|
| C-mid2 (PT-C) | C 와 같다 (앞 설계 4절, `m4_train` 에 목록과 통계만 바꿈): 자기 출력 7 step, clip 13, lr 5e-5, warmup 611 뒤 cosine, fp32, dropout 0 | 61,170 step, batch 8 | 53,014 / 55,053 / 57,092 / 59,131 / 61,170 | 0 |
| B-mid2 (DINO-WM) | B 와 같은 code 와 명령 (`thread0-clothsize/repro/colab/predictor_multi.py`): ViTPredictor depth 6, head 16, mlp 2048, dropout 0.1, history 1, frameskip 5, teacher forcing 의 one step loss (visual), predictor lr 5e-5, action encoder lr 5e-4, proprio 0, 표준화 없음, TF32 와 bf16 autocast (`--tf32 --amp`, B 와 같음) | 61,875 step, batch 24 | 57,750 과 61,875 (mid4 의 epoch 14, 15 에 해당하는 step) | 0 |

- B-mid2 의 step: mid4 의 B 와 같은 61,875 step 이다. B 의 명령은 `--ref_epoch_steps 4125 --epochs 5,10,14,15` 로 epoch 를 step 수로 정하므로, 같은 명령이면 episode 가 반이어도 step 이 같다 (data 로는 약 30 번 돈다). C 도 조건과 상관없이 61,170 step 이라 조건 사이에서 학습량이 같다.
- B-mid2 의 trainer (Coder 의 확인으로 6절을 고침): 기준 B 는 `predictor_multi.py` 로 학습했다 (6절은 image 의 원래 pipeline 으로 적었다). 이 file 은 DINOv2 token 을 학습 전에 한 번 내고 `VWorldModel` 과 z_loss 로 predictor 를 학습하며 decoder 는 없다. B-mid2 는 B 의 명령 (`runs/lab/cloth_mid4_seeds03/train.log`) 에서 `--extra_split a080_train,a125_train` 과 `--tag mid2` 만 바꾸고 seed 0 으로 학습한다. 새 trainer 는 쓰지 않는다. 학습 code 와 정밀도가 B 와 같아진다.
- B-mid2 의 window 와 시작 frame 은 `predictor_multi.py` 가 B 에 쓴 법과 같다 (같은 code).

### 17.3 Checks

| Check | 통과 | 넘지 못하면 |
|---|---|---|
| V-list-2 | 17.1 | 고친다 |
| V-cmd-B2 | B-mid2 의 명령이 B (mid4) 의 명령과 `--extra_split`, `--tag`, seed 만 다르다. `--list_only` 로 낸 목록이 mid4 목록의 a080, a125 부분 (각 950, 번호까지) 과 같다. `predictor_multi.py` 의 sha 가 B 의 학습 때와 같다 (같지 않으면 차를 적고 Engineer 가 정한다) | 고친다 |
| V-seed-C2 | C-mid2 의 config 가 C seed 0 의 config 와 목록, 통계, action file, 시각, card 칸만 다르다 | 고친다 |
| V-card | 두 행의 학습은 RTX 3090, 평가는 RTX 3090 Ti 다 | 다시 평가한다 |
| V-read-D | 쓰는 set 마다 P_EncDec 0.90–1.10 (앞 설계 V-read-D) | 그 set 을 서술에서 뺀다 |

- 발산과 host 의 사고는 8절과 같다.

### 17.4 Measurement

앞 설계 5절의 도구 (함께 쓰는 decoder 쌍, step 4–12, 천 pixel 의 비) 를 mid2 의 범위에 맞춘다.

| 구역 | 크기 | 평가 set |
|---|---|---|
| 범위 안 (학습한 크기) | 0.80, 1.25 | `a080`, `a125` 의 test |
| 범위 안 (학습하지 않은 사이 크기) | 1.00 | `ind` 의 test |
| 범위 밖, 작은 쪽 | 0.60, 0.40, 0.26, 0.10 | `a060`, `a040`, `a026` 의 test, ladder 의 `a010` |
| 범위 밖, 큰 쪽 | 1.60, 2.00, 2.48, 4.2 | `a160`, `a200`, `a248` 의 test, pairs_42 의 4.2 배 K set |

- 끝 크기: 작은 쪽 0.80 배 (`a080`), 큰 쪽 1.25 배 (`a125`). d, g, u, u_rel 의 식은 앞 설계 5절과 같다. E1 은 C-mid2 의 통계로 표준화한 공간에서 낸다.
- gate (앞 설계 6.1 을 mid2 에 맞춤): G1 P_EncDec 세 크기 0.90–1.10, G2 e 는 1.00 배 0.10 이하, 끝 두 크기 (0.80, 1.25) 0.20 이하, G3 E1 세 크기 0.80 이하. C-mid2 는 checkpoint 다섯 가운데 넷 이상, B-mid2 는 둘 모두 넘어야 아래 서술에 쓴다. 넘지 못한 행은 값만 적는다.
- 행의 값: C-mid2 는 checkpoint 다섯의 평균, B-mid2 는 둘의 평균. 구간은 episode 단위 bootstrap 10,000 번, 크기와 양마다 `default_rng(0)` 을 새로 열고 같은 index 를 두 행에 쓴다 (13.1 과 같은 법).
- mid2 안의 서술: 크기마다 D2_s = u_s(B-mid2) − u_s(C-mid2) 와 구간, 6.2 의 표시를 이름만 빌려 적는다 (서술). 기준 seed 가 하나라 "모든 seed 값보다 작다" 조건은 없다.

### 17.5 Narrative across 9 → 4 → 2 (서술, 판정이 못 된다)

- 양: 조건마다 Δg_s = g_s(DINO-WM 행) − g_s(PT-C 행). g 는 범위 쪽으로 옮긴 log 크기 (작은 쪽 ln(P ÷ P_EncDec), 큰 쪽 −ln(P ÷ P_EncDec)) 이고 끝 크기와 상관없는 단위다. 양수면 PT-C 가 크기를 덜 옮긴다. rollout 과 one step 을 모두 낸다.
- 크기: 세 조건에서 모두 범위 밖인 0.10 배와 4.2 배. 두 조건 (넷, 둘) 에서 범위 밖인 0.40, 0.26, 2.00, 2.48 배는 넷과 둘만 나란히 적는다. 0.60 배와 1.60 배는 둘에서만 범위 밖이다.
- 쓰는 행:

| 조건 | DINO-WM 행 | PT-C 행 | 값의 출처 |
|---|---|---|---|
| 아홉 | all9-lr (seed 1, 2 의 run-checkpoint 열) | LC6-patch PT-C seed 0 (checkpoint 다섯) | LC6-patch 의 저장 평가 (같은 도구, step 4–12) |
| 넷 | 기준 B (seed 1–3, run-checkpoint 다섯) | C seed 0 (checkpoint 다섯) | 앞 설계와 이 설계의 평가 file |
| 둘 | B-mid2 seed 0 | C-mid2 seed 0 | 이 절 |

  - PT-C 는 세 조건 모두 seed 0 이다. 넷의 C seed 1, 2 는 옆에 적는다 (서술).
  - 구간: 조건마다 그 조건의 행끼리 episode bootstrap (위와 같은 법) 으로 낸다. 조건 사이는 다른 model 이라 짝이 아니다.
- 적는 말 (값 전에 정함):
  - 한 크기에서 Δg 가 아홉 < 넷 < 둘 이고, 둘의 구간의 아래 끝이 아홉의 구간의 위 끝보다 크면: "학습 크기를 좁힐수록 PT-C 와 DINO-WM 의 차가 크다 (서술, 조건마다 seed 하나, 세 점)".
  - 아홉 > 넷 > 둘 이고 둘의 위 끝 < 아홉의 아래 끝이면: "학습 크기를 좁힐수록 차가 작다 (서술, ⋯)".
  - 그 밖은 값만 적고 "차의 순서가 크기를 좁힌 차례와 같지 않다" 나 "구간이 겹친다" 를 적는다.
  - Δg 의 부호가 조건 사이에서 바뀌면 그 사실을 먼저 적는다.
- 함께 적는 단서: 넷과 둘의 DINO-WM 행은 같은 `predictor_multi.py` 와 정밀도 (TF32, bf16 autocast) 로 학습한다. 아홉의 all9-lr 의 학습 길과 정밀도는 Coder 가 기록에서 확인해 report 에 적는다. 넷의 B 는 seed 셋의 평균이고 둘의 B-mid2 는 seed 하나다. 학습 card 도 다르다 (아홉 PT-C RTX 3090, 넷 C seed 0 RTX 3090 Ti, 둘 RTX 3090). 조건마다 끝 크기와 범위 밖까지의 거리가 다르다. 이 차들이 Δg 에 함께 있다.

### 17.6 Card, order, cost

- 학습: 두 행 모두 GPU 1 (RTX 3090) 에서 차례로 한다. 어느 쪽을 먼저 할지는 code V 가 먼저 끝나는 쪽으로 Hardware 가 정한다. 기준 B 의 학습 card 는 seed 마다 섞여 있다 (Coder).
- 평가: 두 행 모두 RTX 3090 Ti (GPU 0) 에서, M 의 chain 이 끝난 뒤 (Lab 의 어림 13:30Z) 한다 (7.2 의 평가 규칙).
- 시간과 memory (어림, Hardware 의 bench 로 고친다):

| 행 | 학습 (RTX 3090) | 평가 (RTX 3090 Ti) | GPU memory |
|---|---|---|---|
| C-mid2 | 2.7–2.8 시간 (GPU 1 의 C bench 0.161 s/step) | 0.3–0.5 시간 | 4.4–4.5 GiB (C 와 같은 batch, token 수) |
| B-mid2 | 2–4 시간 (B 와 같은 명령, token 을 먼저 내는 시간 포함) | 0.2–0.3 시간 (checkpoint 둘) | 6–12 GiB |
| 아홉 크기의 Δg | – | CPU (저장 평가에서 냄) | – |
| 합 | 6–8 시간 | 0.5–0.8 시간 | 0 CU |

- 시간이 모자라면 B-mid2 의 checkpoint 를 61,875 하나로 줄인다 (그때 B-mid2 의 값은 checkpoint 하나의 값이라고 적는다).

### 17.7 Videos

- 칸: GT | DINO-WM mid2 | PT-C mid2. 앞 설계 8절의 법과 episode (범위 밖 크기마다 row 0 과 50, 범위 안 0.80, 1.00, 1.25 배의 row 0) 다. 0.60 배와 1.60 배를 범위 밖에 더한다. label 은 영문이다. Analyst 가 볼 것: 4.2 배와 0.10 배에서 mid4 의 영상 (10절) 의 모습이 더 뚜렷한가.

### 17.8 Predictions (Designer, Part 1 의 값 V 뒤이고 값은 보지 않음, Analyst 가 기록한다)

| # | Quantity | 예상 |
|---|---|---|
| 15 | C-mid2 와 B-mid2 가 모두 gate 를 넘는다 | 65 % |
| 16 | 4.2 배의 rollout Δg 가 둘에서 넷보다 크다 | 50 % |
| 17 | 4.2 배에서 17.5 의 "좁힐수록 차가 크다" 가 적힌다 | 25 % |
| 18 | 0.10 배에서 17.5 의 "좁힐수록 차가 크다" 가 적힌다 | 15 % |

- 까닭: 끝 크기 둘로는 범위 안에서 크기의 법칙을 배울 자리가 좁고 (두 값), gate 의 끝 크기 e 가 넘지 못할 수 있다. 세 점의 구간 조건은 seed 하나씩이라 닿기 어렵다.

### 17.9 Requests

- Coder: mid2 목록과 cache 고르기, 통계와 action file, C-mid2 의 실행 (`m4_train` 에 목록만 바꾼 새 판), B-mid2 의 명령 (`predictor_multi.py`, 17.2), 평가 (mid2 의 set 과 끝 크기), report (17.4, 17.5 의 표와 적는 말), 아홉 크기의 Δg 를 LC6-patch 저장 평가에서 내는 길, 영상, 17.3 의 시험. 값 전에 알릴 것: 아홉 all9-lr 의 학습 길과 정밀도, B-mid2 와 C-mid2 의 bench.
- Engineer: 기준, code V, 값 V. Hardware: GPU 1 의 학습 차례, GPU 0 의 평가 차례 (M chain 뒤), bench. Analyst: 예측 15–18 의 기록, Part 3 의 봉인 script (mid2 의 값 전), 영상 분석. Designer: V 와 봉인 뒤에 result.md 의 Part 3 절.

## 18 Answers before the mid2 values: the rows of the nine condition, the sets, the draws, gate and wording (2026-12-07T10:36:19 UTC, Engineer 의 물음 넷과 Analyst 의 물음 일곱, mid2 의 값 전)

17절의 서술 규칙을 봉인하기 전에 읽기가 갈리는 곳에 답한다. 1–17절의 판정, 문턱, 예측은 바뀌지 않는다. Part 3 은 판정을 내지 않는다. Designer 는 Part 1 의 값을 본 뒤이고 (17절 머리) mid2 의 값은 없다. 아래의 file 이름과 sha 는 값을 열지 않고 file 목록과 key 이름으로 정했다.

1. 아홉 조건의 행 (Engineer 1, Analyst 1):
   - DINO-WM all9-lr: `runs/lc6_patch/stage0/dino_c4.npz` (e23a3007), `dino_c4.json` (b9b4c8ac) 의 run-checkpoint 열 (`all9lr_s1_e26` … `all9lr_s1_e30`, `all9lr_s2_e26` … `all9lr_s2_e30`) 이고, 함께 쓰는 decoder 의 key (`px/roll_shared/…`, `px/one_shared/…`) 를 쓴다.
   - PT-C (아홉): `runs/lc6_patch/eval/PTC_s0_e26.npz` … `PTC_s0_e30.npz` (24c94c39, adec59bd, d167ca4a, 19203851, 72a468c4) 다.
   - gate: 그 설계의 gate 를 넘은 run-checkpoint 만 쓴다. LC6-patch result 는 all9-lr 열 개 (V-ref) 와 PT-C seed 0 다섯이 모두 넘었다고 적었으므로 모두 쓴다. report 가 그 gate 의 값을 같은 도구로 다시 보아 적는다.
   - 행의 g: DINO-WM 행은 seed 마다 run-checkpoint 의 평균 (seed 값) 을 내고 seed 값의 평균을 쓴다 (앞 설계 5절의 기준 값과 같은 법). 아홉은 seed 1, 2 의 평균, 넷은 Part 1 의 기준 B (seed 1–3) 다. PT-C 행은 checkpoint 다섯의 평균이다. Analyst 의 안과 같다.
2. 4.2 배와 0.10 배의 set (Engineer 2, Analyst 6): 17.4 의 "pairs_42 의 4.2 배 K set" 은 mid4 의 `pr420/a420` 이고 0.10 배는 `ln1/a010` 이다. 아홉 (dino_c4.npz, LC6-patch 의 PTC 평가) 과 넷 (cloth_mid4 의 평가) 의 file 에 같은 이름의 set 이 있다. 둘 (mid2) 도 같은 set, 같은 episode, 같은 decoder 쌍, 같은 `vread.npz` 와 counts 의 episode 로 평가한다.
   - V-same-set (17.3 에 더함): 세 조건의 0.10 배와 4.2 배 set 의 episode 번호와 `px/real` 이 같고, P_EncDec 가 같다 (같은 vread). 같으면 Δg 에서 P_EncDec 는 지워진다. 다르면 차를 적고 Δg 는 조건마다의 P_EncDec 로 낸다.
3. 뽑기 (Engineer 3): 크기와 양 (rollout, one step) 마다 `default_rng(0)` 을 새로 열고, 범위 밖 set 의 episode 만 뽑는다. g 는 끝 크기의 set 이 필요 없으므로 끝 크기의 뽑기는 하지 않는다. 13.1 의 차례 (범위 밖이 먼저) 라 범위 밖 set 의 index 는 끝 크기를 뽑든 안 뽑든 같다. 같은 index 를 그 조건의 두 행에 쓴다.
4. gate 를 넘지 못한 때 (Engineer 4, Analyst 5): C-mid2 나 B-mid2 가 17.4 의 gate 를 넘지 못하면 둘 조건의 Δg 는 값만 적고 "(<행> 이 gate 를 넘지 못함)" 을 붙인다. 17.5 의 적는 말은 내지 않고 "적는 말 없음 (둘 조건의 행이 gate 를 넘지 못함)" 으로 적는다. 아홉의 두 행은 LC6-patch 의 gate, 넷의 기준 B 는 Part 1 의 gate 를 따른다.
5. 적는 말은 rollout 의 Δg 에만 쓴다. one step 의 Δg 는 값과 구간만 적는다. 예측 16–18 도 rollout 이다 (Analyst 2).
6. 부호 (Analyst 3): 점 값의 부호로 읽는다. 0 (반올림 전의 값이 0) 은 어느 쪽에도 넣지 않고 "0" 으로 적는다.
7. 둘째 적는 말의 글자 (Analyst 4): "학습 크기를 좁힐수록 차가 작다 (서술, 조건마다 seed 하나, 세 점)".
8. 넷의 C seed 1, 2 (Analyst 7): 기준 B 와의 Δg 와 구간 (같은 법) 을 옆에 적는다. 적는 말의 순서 조건에는 seed 0 만 쓴다.

## 19 Correction of 17.1 for B-mid2, and the trainer sha of B (2026-12-07T10:53:54 UTC, Engineer 의 짚음, mid2 의 값 전)

1–18절의 판정, 문턱, 예측과 17.5 의 적는 말은 바뀌지 않는다. 17.1 의 줄은 지우지 않고 이 절로 고친다.

1. 17.1 의 "action 의 정규화도 mid2 목록의 행에서 낸다. 두 행이 같은 통계 file 과 action file 을 쓴다" 는 C-mid2 에만 맞는다.
   - B-mid2 는 17.2 대로 B 와 같은 code 와 명령 (`predictor_multi.py`, `--base_train none`) 을 쓴다. 이 명령에서 validation set 과 action 통계는 base split (`ind_train`) 에서 나온다 (file 머리의 주석. mid4 의 B 도 같다). token 표준화는 없다.
   - 정함: B-mid2 의 action 정규화는 mid4 의 B 와 같이 `ind_train` 에서 나온다. 17.2 의 "B 와 같은 code 와 명령" 을 따른다. C-mid2 는 17.1 대로 mid2 목록의 token 통계와 action 통계를 쓴다.
   - 이 차는 mid4 에서도 같은 꼴이었다 (B 는 `ind_train` 의 action 통계, C 는 mid4 목록의 통계). 조건 사이에서 행마다의 규칙이 같다.
2. B 의 trainer sha (17.3 의 V-cmd-B2): B 의 학습 log 에는 `predictor_multi.py` 의 sha 가 없다. Engineer 가 file 의 마지막 수정 시각 (B 의 시작보다 앞) 과 split file 의 `base_train` 칸을 근거로, B 를 학습한 code 가 지금의 file (d0a42d7f, d6ca906b) 과 같다고 정했다 (Engineer 기록 27절). Part 3 의 result 에 서술 단서로 적는다: "B (mid4) 의 trainer 가 B-mid2 의 trainer 와 같다는 것은 sha 가 아닌 수정 시각과 split 의 칸으로 확인했다".

## Record

- 2026-12-07T04:37:49 UTC: 썼다 (사용자의 말, Lab 의 부탁. mid4 seed 0 의 값을 본 뒤, 새 run 의 값 전).
- 2026-12-07T04:40:52 UTC: 13절을 더했다 (Engineer 의 물음 셋: seed 마다 같은 default_rng(0) 뽑기로 D_s, D_way, D_form 을 냄, V-seed 는 처음 weight 의 sha 도 다른 칸, V-form-M 은 1.00 배 여덟과 2.48 배 넷의 step 4, 8. 새 run 의 값 전). 판정, 문턱, 예측은 바뀌지 않았다. 앞 판은 sha256 `3e8e6502d29892ed` 다.
- 2026-12-07T05:03:49 UTC: 14절을 더했다 (Coder 의 알림: M 의 parameter 19,964,562 는 B 와 같음, B 의 학습 proprio 는 0 이라 한계 7 을 고침, M 의 rollout 에서 proprio 칸은 모든 step 에서 proprio_encoder(0) 을 받음 (Coder 의 안을 바꿈), V-loss-M 에 더함. 새 run 의 값 전). 판정, 문턱, 예측은 바뀌지 않았다. 앞 판은 sha256 `d3dcfc5dc589f379` 다.
- 2026-12-07T05:13:28 UTC: 15절을 더했다 (Coder 의 물음: 세 seed 가운데 둘이 같고 남은 seed 가 가르지 못함이면 5.4 의 이름 붙은 말을 쓰고 seed 의 말을 붙임. 새 run 의 값 전). 판정, 문턱, 예측은 바뀌지 않았다. 앞 판은 sha256 `29cbf6f2fe2db241` 다.
- 2026-12-07T07:48:03 UTC: 16절을 더했다 (Lab 의 물음: Part 1 을 M 보다 먼저 읽어도 됨, 둘째 판독의 Part 1 값이 bit 같아야 함, Part 1 뒤에 Part 2 의 규칙과 M 의 run 을 바꾸지 않음, result.md 의 차례. 새 run 의 값 전). 판정, 문턱, 예측은 바뀌지 않았다. 앞 판은 sha256 `59c349d2ee673b67` 다.
- 2026-12-07T10:33:06 UTC: 17절을 더했다 (Part 3 을 실행함, Lab 의 결정: mid2 목록과 cache, C-mid2 와 B-mid2 (B 와 같은 predictor_multi.py 명령, TF32 와 bf16), 시험, 측정과 gate, 9 → 4 → 2 의 Δg 서술과 적는 말, card (학습 RTX 3090, 평가 RTX 3090 Ti), 예측 15–18. Part 1 의 값 V 뒤이고 노출의 단서는 17절 머리. mid2 의 값 전). 1–16절의 판정, 문턱, 예측은 바뀌지 않았다. 앞 판은 sha256 `734210773f59e5c3` 다.
- 2026-12-07T10:36:19 UTC: 18절을 더했다 (Engineer 의 물음 넷과 Analyst 의 물음 일곱: 아홉 조건의 file 과 run-checkpoint, 행의 g 는 seed 값의 평균, 0.10 배와 4.2 배 set 이 세 조건에서 같음 (V-same-set), 뽑기는 범위 밖 set 만, gate 를 넘지 못하면 값만, 적는 말은 rollout 만, 부호와 글자. mid2 의 값 전). 판정, 문턱, 예측은 바뀌지 않았다. 앞 판은 sha256 `1c9ccd2f3a2b72ab` 다.
- 2026-12-07T10:53:54 UTC: 19절을 더했다 (Engineer 의 짚음: B-mid2 의 action 정규화는 B 와 같은 명령대로 ind_train 에서 나오고 token 표준화는 없음, 17.1 의 같은 통계 file 은 C-mid2 에만, B 의 trainer sha 는 수정 시각과 split 칸으로 정함. mid2 의 값 전). 판정, 문턱, 예측은 바뀌지 않았다. 앞 판은 sha256 `c7d5230e49af6561` 다.
