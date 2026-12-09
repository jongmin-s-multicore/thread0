# Training on several amounts: sand_sim and water_sim (PyFleX)

- 부탁: Lab 의 message (2026-12-08). 사용자의 말: (사용자 요청), (사용자 요청), 그리고 천의 생성기도 이 lab 이 만들었으니 같은 법으로 하자는 뜻의 말. cloth_sim 처럼 PyFleX 로 새 dataset 둘 (sand_sim, water_sim) 을 만들고, 학습에 양을 여럿 넣으면 범위 밖 양의 옮김이 줄어드는지 본다.
- 이 설계는 2026-12-08T15:27:53 UTC 에 썼다. 새 run 의 값은 없다.
- 이름: sand_sim 과 water_sim 은 이 lab 이 만드는 새 dataset 이다. ACWM-Phys 의 data 와 다른 dataset 이며, ACWM-Phys 의 Push Sand, Pour Water 와 "같은 꼴의 물리량 축" (모래의 양, 물의 부피) 을 가진 dataset 이다. 결과에서도 그렇게 적는다.

## 0 Exposure and the question

- 이 설계는 아래 값을 본 뒤에 썼다.
  - ACWM-Phys Push Sand (다른 dataset 설계의 result 1–2절): PT-C seed 0 은 범위 안 gate 를 넘지 못했다 (G3 0.8007–0.8009, 1/5). 서술 값: rollout R̄ PT-C 0.383, DINO-WM 0.392. 두 model 모두 2 배 모래 양의 차를 rollout 에서 약 40 % 만 남겼다.
  - ACWM-Phys Pour Water 의 10월 DINO-WM: 물 적음과 물 많음의 rollout 이 둘 다 범위 안 값 근처였다.
  - cloth_sim mid4: 크기 넷 (0.60, 0.80, 1.25, 1.60 배) 으로 학습하면 PT-C 가 큰 쪽 범위 밖 크기를 DINO-WM 보다 덜 옮겼다. 기전 설계에서는 후보 L, V, F, R 이 모두 거짓이었다.
- 값을 본 뒤의 해석 (Lab 과 사용자): ACWM 의 두 dataset 은 학습 data 에 양이 하나뿐이라 model 이 양의 축을 배울 수 없었다. cloth_sim 에서 한 크기로 학습한 model 도 범위 밖 크기를 범위 쪽으로 옮겼다.
- 물음:
  - H-width: 학습에 양을 셋 넣으면 (같은 학습량), 한 양으로 학습할 때보다 범위 밖 양을 덜 옮기는가. DINO-WM 과 PT-C 각각에서 묻는다.
  - H-model: 양 셋으로 학습할 때 PT-C 가 DINO-WM 보다 범위 밖 양을 덜 옮기는가 (cloth mid4 의 결과가 모래와 물에서도 나오는가).

## 1 Datasets

cloth_sim (`results/cloth_sim/README.md`) 을 본으로 쓴다. 양마다 split 을 따로 두고, 형식은 cloth_sim 과 같은 꼴 (episode 의 mp4 와 `metadata.pt`) 이다.

### 1.1 sand_sim

- 장면: DINO-WM 의 Granular 환경 (`thread0/env/deformable_env`, PyFleX 의 by_granular 장면, `conf/env/granular.yaml`). 주황 알갱이가 책상 위에 한 층의 정사각 배열로 놓이고, 막대 (pusher) 가 민다.
- 양: 알갱이 수. `area` A 가 알갱이 수를 정한다 (Coder0: floor((√A − 0.2)/0.23 + 1)² 개, A 5 → 81 개). 기준 양 1.0 은 공개 설정 A 5 (81 개) 다. 양 a 는 알갱이 수가 81a 에 가장 가까운 A 로 정하고, 실제 개수를 metadata 에 적는다. 양은 책상 위의 넓이로 나타난다.
- 배치: 알갱이 배열의 중심을 원점에 맞춘다 (공개 설정은 시작 모서리가 고정이라 양에 따라 중심이 옮겨 간다).
- action: 공개 설정의 법 ([start_x, start_z, end_x, end_z], start 는 알갱이에서 0.2 넘게 떨어진 자리, end 는 알갱이 하나를 지나 1.0 더 간 자리). push 하나가 model step 하나다. episode 는 push 12 번 (13 frame, frameskip 1) 이다. PT-C 의 실제 frame 0–3 뒤 step 4–12 꼴과 맞는다.
- 작업 공간: 공개 설정의 끝 점 제한 \|x\| < 1.5 에는 큰 양 (A 9 의 반변 1.48) 이 다 들어오지 않는다. 가장 큰 시험 양의 배열이 끝 점 제한과 화면 안에 들도록 제한과 카메라를 한 번 정하고, 모든 양에 같은 값을 쓴다. 양마다 action 의 규칙을 바꾸지 않는다. 정한 값은 생성 전에 알린다.
- 그림: 224 × 224, 카메라 하나 (공개 설정의 camera_view 1). Granular data 의 해상도다. cloth_sim 의 512 와 다르다.
- 측정: 주황 알갱이 pixel (Coder0: HSV hue 5–30, S > 120, V > 60). 알갱이가 겹치거나 쌓이면 보이는 pixel 이 줄어, 실제 pixel 의 episode 사이 변동이 천보다 클 수 있다. 판정 양은 Enc-Dec 에 견준 값으로 낸다 (4절).
- 되풀이: 알갱이 모양에 PyFleX 의 난수가 들어가 같은 seed 로도 완전히 되풀이되지 않을 수 있다 (cloth 의 FleX 생성에서도 있었다). 양마다 새로 만든 episode 를 쓴다.

### 1.2 water_sim

- 장면 (Coder1 의 어림): 붓는 컵과 받는 컵 (각각 box 다섯, 카메라 쪽 벽은 숨김), 물은 PyFleX 의 by_BowlFluid (scene 36). C++ 를 고치지 않는다.
- 양: 붓는 컵의 처음 물 높이 (물 알갱이 수). 기준 양 1.0 은 Coder 가 정하는 기준 높이다. 양 a 는 물 알갱이 수가 기준의 a 배인 높이다. 붓는 컵은 가장 큰 시험 양 (3.0 배) 이 들어가는 크기다. 컵의 크기는 모든 양에 같다.
- action: frame 마다 붓는 컵의 (dx, dy, dθ). action 의 규칙은 모든 양에 같고, 가장 적은 양 (0.5 배) 도 붓기가 일어나도록 기울기의 범위를 정한다. 붓기는 model step 4–12 (원본 frame 20–60) 안에서 일어나야 한다 (V-pour).
- episode: cloth_sim 과 같은 65 frame, 512 × 512, 16 fps 의 mp4. frameskip 5 로 model frame 13 개다.
- 측정: 파란 물의 색 mask. 판정 양은 화면의 물 pixel 의 합 (붓는 컵과 받는 컵) 이고, 받는 컵 안의 물은 서술이다. 물 알갱이의 자리를 저장해 컵마다의 알갱이 수를 참값으로 쓴다 (V-mask).

### 1.3 Amounts

| 칸 | sand_sim | water_sim |
|---|---|---|
| 한 양 학습 (single) | 1.0 | 1.0 |
| 양 셋 학습 (multi) | 0.75, 1.0, 1.5 | 0.75, 1.0, 1.5 |
| 범위 안 시험 | 0.75, 1.0, 1.5 (gate), 1.25 (서술, 학습에 없는 가운데 양) | 같음 |
| 범위 밖 시험 | 0.5 (서술), 2.0 (판정), 먼 양 (서술) | 0.5 (서술), 2.0 (판정), 3.0 (서술) |

- sand_sim 의 먼 양은 3.0 이다. 3.0 의 배열이 1.1 의 작업 공간과 화면에 들지 않으면, 들어가는 가장 큰 양 (2.5 이상) 을 생성 전에 정한다. 2.5 도 들지 않으면 먼 양은 하지 않는다.
- 판정 양 2.0 의 까닭: multi 의 끝 (1.5) 에서 1.33 배로, cloth mid4 의 2.00 배 (끝 1.60 에서 1.25 배) 와 비슷한 거리다. 두 dataset 모두 만들 수 있는 양이다. 3.0 은 끝에서 2 배라 cloth mid4 의 4.2 배 (2.6 배) 에 가깝지만, sand_sim 에서 만들 수 있는지 모른다.

### 1.4 Episodes

| split | sand_sim | water_sim |
|---|---|---|
| single 학습 (1.0) | 1,800 | 1,800 |
| multi 학습 (0.75, 1.0, 1.5) | 600 씩 (1.0 의 600 은 single 학습의 앞 600) | 같음 |
| 시험 (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 먼 양) | 100 씩 | 100 씩 |
| decoder 학습 (모든 양) | 양마다 300 | 같음 |

- 학습 episode 수는 single 과 multi 가 같다 (1,800). 학습량은 같은 model 종류 안에서 같다 (3절).
- 측정 decoder (4.1) 는 모든 양의 실제 frame 으로 학습한다. 학습 split 과 겹치지 않는 episode 다.
- 생성 수: 학습 1,800 + 1,200, 시험 700, decoder 2,100 으로 dataset 마다 5,800 episode 다.
- 작게 시작하는 판 (S): 모든 수를 반으로 한다 (single 900, multi 300 씩, 시험 50 씩, decoder 150 씩). S 로 끝까지 판정을 낸다. 판정 규칙은 같다. S 의 판정이 나온 뒤 GPU 가 남으면 Lab 이 정한다. S 에서는 학습 step 수가 같아 한 episode 를 더 자주 본다 (한계 3).

## 2 Rows

| dataset | 행 | 학습 data | seed |
|---|---|---|---|
| sand_sim | DINO-WM single | 1.0 | 0 |
| sand_sim | DINO-WM multi | 0.75, 1.0, 1.5 | 0 |
| sand_sim | PT-C single | 1.0 | 0 |
| sand_sim | PT-C multi | 0.75, 1.0, 1.5 | 0 |
| water_sim | 같은 넷 | | 0 |

- single 행은 비교를 위한 한 양 학습의 기준 행이다 (Lab).
- seed 는 하나 (예비) 다. 문장에 "(seed 하나, 예비)" 를 붙인다.

## 3 Recipes

- PT-C: cloth mid4 의 C 와 같다 (q 는 표준화한 DINOv2 patch token, p 는 anchor frame 넷의 causal SG, free 꼴 predictor, 자기 출력 7 step 의 loss, clip 13, lr 5e-5 warmup 611 뒤 cosine, 61,170 step, batch 8, fp32, checkpoint 다섯). data 가 정하는 칸만 바꾼다: frameskip (sand 1, water 5), action 의 차원과 정규화 (학습 split 의 action 으로), 표준화 통계 (그 행의 학습 split 의 token 으로).
- DINO-WM: cloth mid4 의 B 와 같다 (history 1, 같은 optimizer 와 lr, step 수 61,875, checkpoint 둘). data 가 정하는 칸만 바꾼다. 학습 episode 수가 single 과 multi 에서 같으므로 epoch 수도 같다.
- 같은 학습량: single 과 multi 는 같은 model 종류 안에서 step 수, batch, lr 이 같다. PT-C 와 DINO-WM 사이는 cloth mid4 와 같이 각자의 recipe 다.
- proprio 와 action 의 칸은 Coder 가 cloth_sim 의 법으로 정하고 값 전에 알린다.

## 4 Measurement and verdict

### 4.1 Drawing and quantities

- 그림: 예측한 token 을 측정 decoder (1.4, 모든 양의 실제 frame 의 DINOv2 token 으로 학습, predictor 와 상관없는 도구) 로 그린다. cloth mid4 의 "함께 쓰는 decoder 쌍" 과 같은 법이다. PT-C 의 q 는 표준화 전으로 되돌려 넣는다. 모든 행이 같은 decoder 를 쓴다.
- rollout: 실제 frame 0–3 뒤 step 4–12. DINO-WM 은 실제 frame 3 에서. one step 은 step 마다 실제 context 에서.
- 양 a 의 retention: r_a(k) = (P_pred(a, k) − P_pred(1.0, k)) ÷ (P_EncDec(a, k) − P_EncDec(1.0, k)). P 는 group 의 episode 평균 pixel (모래 또는 물). R̄_a 는 k = 4–12 의 평균이다. 1.0 은 모든 행이 학습한 양이다. R̄ = 1 은 실제 양의 차를 다 지켰다는 뜻이고, 0 은 1.0 의 양으로 옮겼다는 뜻이다.
- rollout 양 오차 (서술, Lab): e_a = k = 4–12 평균 \|ln(P_roll(a, k) ÷ P_EncDec(a, k))\|.
- 작은 차의 규칙: \|P_EncDec(a, k) − P_EncDec(1.0, k)\| 가 patch 하나의 넓이 (224 화면에서 256 px, 512 화면은 decoder 입력 224 에서 같은 값) 보다 작은 step 은 뺀다. 넷보다 적게 남으면 그 양은 "읽지 않음 (실제의 차가 작음)" 이다.

### 4.2 Gate (범위 안)

- G1: 행이 학습한 양마다 Enc-Dec pixel ÷ 실제 pixel 이 step 4–12 합에서 0.90–1.10.
- G2: 행이 학습한 양마다 e_a ≤ 0.10.
- G3: 행이 학습한 양마다 one step token 오차 E1 ≤ 0.80. E1 은 cloth mid4 의 법이다: episode 마다 (step 4–12 의 z1 평균) ÷ (같은 step 의 copy 평균) 을 내고 episode 에 걸쳐 평균한다 (`results/cloth_mid4/m4_report.py` 의 `e1_of`). copy 는 각 행이 자기 길로 낸 값을 쓴다.
- PT-C 는 checkpoint 다섯 가운데 넷 이상, DINO-WM 은 둘 모두. 넘지 못한 행은 "읽지 않음 (<행> 의 gate)" 이고, 그 행이 드는 견줌은 판정하지 않는다.
- V-read: 시험 양마다 Enc-Dec pixel ÷ 실제 pixel (step 4–12 합) 이 0.70 이상. 넘지 못한 양은 "읽지 않음 (V-read)".

### 4.3 Marks

견줌마다 D 를 내고, 구간은 같은 episode 의 짝 bootstrap 이다 (양마다 `default_rng(0)`, 10,000 번, 95 %, 범위 밖 group 먼저 1.0 group 다음, 같은 뽑기를 모든 행과 checkpoint 에).

| 표시 | 조건 |
|---|---|
| X 가 더 지킨다 | D ≥ 0.10 이고 아래 끝 > 0 |
| 다르지 않다 | \|D\| < 0.05 이고 구간이 −0.10 … +0.10 안 |
| X 가 덜 지킨다 | D ≤ −0.10 이고 위 끝 < 0 |
| 가르지 못함 | 그 밖 |

### 4.4 Verdicts (판정 양 2.0)

| 판정 | 양 | 참 | 거짓 | 그 밖 |
|---|---|---|---|---|
| H-width (DINO-WM) | D = R̄_2.0(DINO-WM multi) − R̄_2.0(DINO-WM single) | multi 가 더 지킨다 | 다르지 않다, 또는 multi 가 덜 지킨다 | 가르지 못함 |
| H-width (PT-C) | 같은 꼴, PT-C 의 두 행 | 같음 | 같음 | 같음 |
| H-model | D = R̄_2.0(PT-C multi) − R̄_2.0(DINO-WM multi) | PT-C 가 더 지킨다 | 다르지 않다, 또는 PT-C 가 덜 지킨다 | 가르지 못함 |

- 판정은 dataset 마다 따로 낸다 (sand_sim, water_sim).
- 0.5, 먼 양, 1.25 의 표시와 e_a, single 행의 PT-C 대 DINO-WM, one step 의 R̄ 은 서술이다.
- 문장 (예): "sand_sim 에서 양 셋으로 학습한 DINO-WM 은 한 양으로 학습한 DINO-WM 보다 2 배 모래를 덜 옮겼다 (seed 하나, 예비)". 결과는 PyFleX 로 만든 두 dataset 의 말로 쓰고 ACWM-Phys 의 결과로 쓰지 않는다.

## 5 Checks

| Check | 통과 | 넘지 못하면 |
|---|---|---|
| V-amount | 양마다 metadata 의 알갱이 수가 목표 (81a, 물은 기준의 a 배) 의 2 % 안. 측정 pixel 의 양 사이 차례가 양의 차례와 같다 | 생성기를 고친다 |
| V-view | 모든 양의 frame 0 에서 모래 (물) 가 화면 안에 있다 (Coder 가 가장 큰 양의 episode 20 개를 눈으로 보고 기록) | 1.1 의 작업 공간을 다시 정한다 |
| V-push (sand) | 양마다 push 의 80 % 이상이 알갱이에 닿는다 (알갱이 자리의 변화로 셈) | action 의 규칙을 다시 정한다 (모든 양에 같게) |
| V-pour (water) | 양마다 episode 의 90 % 이상에서 step 12 까지 받는 컵의 물 알갱이가 처음 물의 20 % 를 넘는다. 새는 물 (두 컵 밖) 은 5 % 아래 | action 과 컵을 다시 정한다 |
| V-mask | 색 mask 의 pixel 과 저장한 알갱이 수의 상관이 양마다 0.9 이상 (물: 컵마다) | mask 를 다시 정한다 (값 전) |
| V-recipe | 새 run 의 config 가 cloth mid4 의 C (B) 와 3절의 data 칸, seed, host, 시각만 다르다 | 고친다 |
| V-list | multi 의 1.0 학습 episode 가 single 학습의 앞 600 과 같다. 시험과 decoder 의 episode 가 학습과 겹치지 않는다 | 고친다 |
| V-decode | 실제 token 을 측정 decoder 로 그린 값이 Enc-Dec 과 bit 같다 (같은 길) | 고친다 |

- 생성 code 와 위의 check 는 Engineer 가 생성 전에 본다 (V-amount, V-view, V-push, V-pour, V-mask 는 smoke 의 양마다 episode 20 개로).

## 6 Hosts, order, time

| 일 | 어디 | 어림 |
|---|---|---|
| 생성기 code (sand Coder0, water Coder1) | CPU | 2–4 시간 (calibration 포함) |
| 생성 S (dataset 마다 2,900 episode) | host0 (sand), host4 (water), CPU worker | sand 는 Coder0 의 bench 로 정한다. water 는 episode 당 2–5 초 × 2,900 ÷ worker 수 (Coder1). 1–3 시간 |
| token 과 표준화 통계 | 각 host 의 RTX 3060 | 0.5–1 시간 |
| 측정 decoder | 각 host | 1–2 시간 |
| PT-C 학습 (61,170 step) | RTX 3060 | 6.7 시간 (ACWM Push Sand PT-C 의 500 step bench 가 낸 projected_hours 6.67, 실제 학습 6.8 시간) |
| DINO-WM 학습 (61,875 step) | RTX 3060 | 모른다. 500 step bench 로 정한다 |
| 평가 | 비는 GPU (20절의 결정) | 행마다 0.5 시간 |

- 차례 (판정의 핵심 짝 먼저): sand_sim 의 DINO-WM multi 와 PT-C multi (두 host 에 하나씩) → sand_sim 의 single 둘 → water_sim 의 multi 둘 → water_sim 의 single 둘.
- 한 host 에 학습 하나씩이면 sand_sim 의 판정은 이른 경우 2026-12-09 하루 안 (UTC) 이다. 마감 (2026-12-09T02:00Z) 안에는 끝나지 않는다. 사용자의 말 ((사용자 요청)) 로 받는다.
- 더 빨리 하려면 (Lab 이 정함): 이 머신의 GPU 둘이 비면 single 행을 그쪽에 넣는다. 팀원의 큰 card (issue #13) 에 DINO-WM 행을 맡길 수 있다 (기전 설계 20절의 법, 같은 code 와 data).
- card 는 run 기록에만 적는다 (사용자의 말, 다른 dataset 설계 14, 20절).

## 7 Predictions (Designer, 0절의 값을 본 뒤, Analyst 가 기록한다)

| # | Quantity | 예상 |
|---|---|---|
| 1 | sand_sim 의 네 행이 모두 gate 를 넘는다 | 55 % |
| 2 | water_sim 의 네 행이 모두 gate 를 넘는다 | 50 % |
| 3 | sand_sim H-width (DINO-WM) 참 | 45 % |
| 4 | sand_sim H-width (PT-C) 참 | 40 % |
| 5 | sand_sim H-model 참 | 25 % |
| 6 | water_sim H-width (DINO-WM) 참 | 40 % |
| 7 | water_sim H-model 참 | 20 % |
| 8 | sand_sim 의 먼 양이 3.0 으로 만들어진다 | 40 % |

- 까닭: cloth_sim 에서 넷으로 넓힌 학습 범위는 범위 밖 크기의 옮김을 줄였지만 판정 크기에서 DINO-WM 과 PT-C 의 결과가 갈렸다 (mid4). 모래의 양은 책상 위 넓이라 천의 크기와 꼴이 비슷하지만 알갱이가 흩어진다. 물은 붓는 동안 꼴이 크게 바뀐다.

## 8 Limits

1. seed 하나 (예비).
2. sand_sim 과 water_sim 은 이 lab 의 생성기다. ACWM-Phys 의 장면, 양, action 과 같다고 하지 않는다.
3. 작은 판 S 는 episode 가 반이고 학습 step 은 같아, 한 episode 를 더 자주 본다. 판정은 S 의 값으로 내고 그것을 적는다.
4. sand_sim 의 양은 책상 위 넓이다 (한 층). 쌓인 모래의 높이는 축이 아니다.
5. 모래와 물의 pixel 은 겹침과 가림으로 실제 양보다 작게 셀 수 있다. 판정은 Enc-Dec 에 견준 값으로 낸다.
6. 양마다 생성은 새 episode 다 (같은 seed 로 되풀이되지 않음). 양 사이의 차에는 episode 의 차가 섞인다. 시험 group 은 100 (S 는 50) 이다.
7. DINO-WM 과 PT-C 는 각자의 recipe 로 학습한다. H-model 은 recipe 묶음의 비교다.
8. 평가와 학습의 card 가 행 사이에 다를 수 있다 (20절의 결정).

## 9 Requests

- Coder0: sand_sim 생성기 (1.1, 1.3, 1.4), calibration (A 와 알갱이 수, 작업 공간과 카메라, V-push), 생성 bench. 값 전에 알릴 것: 양마다의 A 와 알갱이 수, 정한 작업 공간과 카메라, 먼 양, bench.
- Coder1: water_sim 생성기 (1.2), calibration (기준 높이, 컵, action 의 범위, V-pour, V-mask), bench.
- Coder (Lab 이 정함): token, 측정 decoder, 두 recipe 의 학습 입력, 평가와 report (4절의 양, gate, 표시, 판정).
- Engineer: 5절의 check, 생성 code 와 smoke, 학습 시작 file, 값 V.
- Hardware: host0 과 host4 의 생성과 학습, DINO-WM 500 step bench.
- Analyst: 봉인 script (4절), 예측 기록.
- 논문 탐색: ACWM-Phys 의 모래와 물 설정이 나오면 참고로 알린다 (이 설계의 양과 장면은 바꾸지 않는다).

## 10 Scenes from the PyFleX examples, and hosts (2026-12-08T15:31:19 UTC, 논문 탐색의 사실 (Lab 이 전함), 새 run 의 값 전)

1–9절의 판정, 문턱, 양, 행은 바뀌지 않는다. 1.1 과 1.2 의 장면, 6절의 host 를 이 절로 바꿔 읽는다.

### 10.1 Facts (논문 탐색, Lab 이 전함)

- 이 머신의 `PyFleX/bindings/examples` 에 ACWM-Phys 의 원형으로 보이는 예제가 있다.
  - 물: `test_FluidManip_wKuka.py` (`kuka_container.py`, scene `yz_fluidpour.h`). 제1저자의 앞 논문 3D-IntPhys 의 FluidPour 와 같은 장면이고, 위치 delta 의 clip ±0.01 이 ACWM 의 action 과 같다. 물은 붓는 컵의 `dim_*_fluid_pourer` (기본 10 × 20 × 10 = 2,000 알갱이) 와 받는 컵의 `dim_*_fluid_catcher` (25 × 5 × 25 = 3,125) 로 정한다.
  - 모래: `test_GranularManip.py` (scene 18, `yz_granularmanip.h`). 판 (box) 의 위치와 y 축 회전이 action 이라 ACWM 의 action 꼴과 같다. 모래 덩어리의 크기는 `scale` (기본 1.5) 로 정한다.
- ACWM 의 생성 code 는 공개되지 않았다. 어느 예제를 바탕으로 해도 이 설계의 dataset 은 "같은 꼴의 새 dataset" 이다 (머리말의 이름과 같음).
- issue #13 의 큰 card 는 F2c 까지만 쓸 수 있다 (팀원).

### 10.2 sand_sim: the GranularManip scene

- 정함: sand_sim 은 `test_GranularManip.py` 를 바탕으로 한다. 1.1 의 by_granular (DINO-WM Granular) 는 쓰지 않는다.
- 까닭: ACWM 의 Push Sand 와 action 의 꼴 (판의 위치와 회전, frame 마다 움직임) 이 같다. episode 를 65 frame, frameskip 5 로 두면 ACWM Push Sand 의 PT-C run 과 같은 data 칸이 되고, water_sim, cloth_sim 과도 같은 꼴이다. DINO-WM Granular 의 push 하나가 step 하나인 꼴은 이 설계의 다른 dataset 과 시간 축이 다르다.
- 바꿔 읽는 칸 (1.1):
  - 양: 모래 알갱이 수. 기준 양 1.0 은 예제의 기본 (`scale` 1.5) 의 알갱이 수다. 양 a 는 알갱이 수가 기준의 a 배에 가장 가까운 `scale` 로 정하고 실제 개수를 metadata 에 적는다 (V-amount 의 2 % 는 바뀌지 않는다).
  - action: frame 마다 판의 (dx, dz, dθ_y). 위치 delta 는 ±0.01 로 clip 한다 (ACWM 과 같음). 판이 모래에 닿도록 하는 규칙 (시작 자리와 방향) 은 모든 양에 같고, 가장 큰 시험 양의 모래 밖에서 시작한다 (예제는 중심에서 1.8 떨어진 자리에서 안쪽으로 민다). V-push 는 "frame 의 50 % 이상에서 판이 알갱이에 닿는다" 로 바꿔 읽는다 (frame 마다의 움직임이라 push 단위가 없다).
  - episode: 65 frame, 512 × 512, 16 fps, frameskip 5 (model frame 13). 실제 frame 0–3 뒤 step 4–12.
  - 측정: 모래의 색 mask (Coder0 가 이 장면의 색으로 정하고 값 전에 알림). 1.1 의 HSV 값은 by_granular 의 것이라 쓰지 않는다.
- 1.1 의 작업 공간 규칙 (가장 큰 시험 양이 화면과 작업 공간에 들도록 한 번 정하고 모든 양에 같게) 과 먼 양 (3.0, 들지 않으면 2.5 이상) 은 바뀌지 않는다.

### 10.3 water_sim: the FluidManip_wKuka scene

- 정함: water_sim 은 `test_FluidManip_wKuka.py` 를 바탕으로 한다. 1.2 의 by_BowlFluid 는 쓰지 않는다.
- 바꿔 읽는 칸 (1.2):
  - 양: 붓는 컵의 물 알갱이 수 (`dim_y_fluid_pourer`, 높이). 기준 양 1.0 은 예제의 기본 (2,000) 이다. x, z 의 dim 은 바꾸지 않는다. 붓는 컵의 크기는 가장 큰 시험 양 (3.0 배) 이 들어가는 크기로 정하고 모든 양에 같다 (예제는 컵의 크기가 물의 dim 을 따르지만 이 설계는 컵을 고정한다).
  - 받는 컵의 처음 물 (3,125) 은 모든 양에 같다. 양의 축은 붓는 컵의 물이다. 받는 컵의 처음 물은 retention 의 차 (양 a − 1.0) 에서 지워진다.
  - action: frame 마다 붓는 컵의 위치 delta (±0.01 clip) 와 기울기. 규칙은 모든 양에 같고, 0.5 배도 step 4–12 안에 붓기가 일어나야 한다 (V-pour).
  - 팔 (Kuka) 을 그릴지는 Coder1 이 예제가 headless 로 도는지 보고 생성 전에 정한다. 모든 양에 같게 한다.
  - V-pour 의 "처음 물의 20 %" 는 붓는 컵의 처음 물에 견준다. 새는 물은 두 컵 밖의 알갱이다.
- 1.2 의 episode 꼴 (65 frame, 512 × 512, 16 fps, frameskip 5) 과 측정 (화면 물 pixel 의 합, 받는 컵은 서술, V-mask) 은 바뀌지 않는다.

### 10.4 Hosts (6절을 바꿔 읽음)

- 6절의 "팀원의 큰 card 에 DINO-WM 행을 맡길 수 있다" 는 쓰지 않는다 (10.1).
- 쓰는 GPU:
  - host0 RTX 3060: 생성 뒤 학습.
  - host4 RTX 3060: ACWM Pour Water 의 PT-C 학습이 2026-12-08T20:25Z 에 끝난 뒤.
  - 이 머신의 RTX 3090 Ti, RTX 3090: R1b, 긴 rollout 평가, F2a, F2c 평가가 끝난 뒤.
- 차례는 6절과 같다 (sand_sim 의 multi 둘 → sand_sim 의 single 둘 → water_sim). 비는 GPU 에 다음 행을 넣는다 (20절의 결정, card 는 run 기록에만).
- 생성은 CPU 일이라 GPU 를 기다리지 않는다. sand_sim 은 host0, water_sim 은 host4 의 CPU 에서 한다. host4 의 생성은 Pour Water 학습과 함께 돌 수 있다. 학습의 data loader 와 CPU 를 나누므로, Hardware 가 worker 수를 정한다.

### 10.5 Predictions

- 바뀌지 않는다. 8 (sand_sim 의 먼 양이 3.0) 은 10.2 의 장면에서 읽는다.

## 11 sand_sim: a particle grid for every amount (2026-12-08T15:32:29 UTC, Coder0 의 사실, 새 run 의 값 전)

1–10절의 판정, 문턱, 양, 행은 바뀌지 않는다. 10.2 의 "양 a 는 알갱이 수가 기준의 a 배에 가장 가까운 `scale` 로 정한다" 를 이 절로 바꿔 읽는다.

- 사실 (Coder0):
  - `yz_granularmanip.h` 는 이 머신의 PyFleX 에서 고치지 않고는 불리지 않는다 (옛 인자 꼴의 Initialize). 새 사본 `tools/pyflex_sand` 에서 그 한 곳을 고쳐 빌드했다. 기존 PyFleX 는 바뀌지 않았다.
  - 예제의 장면은 box mesh 를 `scale` 하나로 입자로 채워 알갱이 수가 대략 (변의 개수)³ 이다. 기준 20³ = 8,000 에서 한 칸의 걸음이 약 15 % 라 V-amount (2 %) 를 넘지 못한다.
- 정함: 모든 양을 같은 간격 (radius 0.075) 의 입자 격자 (CreateParticleGrid, dim_x × dim_y × dim_z) 로 생성한다. 기준 양 1.0 도 같은 법 (20 × 20 × 20 = 8,000) 이다. 양마다 정육면체에 가까운 dim 을 고르고, 중심은 원점에 맞춘다. Coder0 의 예 (0.5 → 15 × 18 × 15, 1.5 → 23³, 3.0 → 29³ 등, 목표와의 차 2 % 안) 를 받는다. 정한 dim 과 개수는 smoke 뒤 값 전에 알린다.
- 까닭: 모든 양이 같은 법으로 만들어져야 양 사이의 차가 알갱이 수에만 있다. mesh 를 입자로 바꾸는 법과 격자의 처음 배치 차는 모든 양에 같은 쪽으로 들고, 판이 닿기 전 frame 0–3 에서 더미가 안정한다 (V-settle).
- 1.1 의 한계 4 ("양은 책상 위 넓이, 한 층") 는 by_granular 의 것이라 쓰지 않는다. sand_sim 의 양은 3 차원 덩어리이고, 안정한 뒤의 더미의 넓이와 높이가 함께 바뀐다. 한계 4 를 이 줄로 바꿔 읽는다.
- 더하는 check, V-settle: 양마다 smoke episode 20 개에서, 판이 처음 닿기 전 frame 의 알갱이 자리의 평균 속력이 frame 3 에서 radius 의 10 % 아래. 넘지 못하면 생성 전에 settle step 을 더한다 (모든 양에 같은 수).
- 생성에 쓰는 PyFleX 는 `tools/pyflex_sand` 다 (run 기록에 sha 를 적는다).

## 12 Long test episodes, and Coder0's three facts (2026-12-08T15:34:37 UTC, 사용자의 말 (Lab 이 전함), Coder0 과 Coder1 의 사실, 새 run 의 값 전)

1–11절의 판정 (H-width, H-model 의 판정 양 2.0, W1), 문턱, 양, 행은 바뀌지 않는다. 시험 episode 의 길이, 창마다의 서술, sand_sim 의 action 과 처음 모양과 mask 를 이 절로 정한다.

### 12.1 Long test episodes

- 사용자의 말 (Lab 이 전함): (사용자 요청). water_sim 도 같은 꼴로 한다.
- 시험 episode (1.4 의 시험 split, 양 일곱): 원본 276 frame (frameskip 5 로 model frame 55) 로 생성한다. 긴 rollout 설계 (`../20261208_long_rollout/design.md` 2절) 와 같은 길이다. 실제 frame 0–3 뒤 rollout k = 1–51 (model frame 4–54) 을 본다.
- 학습 episode 와 decoder episode 는 65 frame 이다 (1.4, 바뀌지 않음). 까닭: PT-C 와 DINO-WM 의 recipe (clip 13) 가 65 frame 에서 정해졌고, 긴 rollout 설계도 학습 data 를 바꾸지 않고 시험만 늘렸다. 학습에 긴 episode 를 넣으면 학습 data 의 움직임이 바뀌어 H-width 와 섞인다.
- action 에서 길이에 따라 바뀌는 칸 (sand 의 밀기 횟수, water 의 기울기의 끝 자리) 은 frame 마다의 통계가 65 frame 과 같도록 길이에 맞춘다. Coder 가 생성 전에 그 칸과 값을 알린다. 그 밖의 칸은 학습 episode 와 같다.
- 시험 split 의 수 (100, S 는 50) 는 바뀌지 않는다.

### 12.2 Quantities by window (서술)

- 창: W1 = k 1–9 (판정, 4절의 R̄ 과 같은 step), W2 = k 10–25, W3 = k 26–50. 긴 rollout 설계와 같다.
- 창마다 R̄_W(a) = 창 안의 r_a(k) 평균 (4.1 의 꼴). H-width 와 H-model 의 D 와 4.3 의 표시를 W2, W3 에서도 내고 서술로 적는다 ("25 step 까지는 <표시>, 50 step 까지는 <표시>").
- u(k) (긴 rollout 설계 4절의 꼴): u_a(k) = g_a(k) ÷ d_a, g_a(k) = −ln(P_roll(a, k) ÷ P_EncDec(a, k)) (큰 쪽, 작은 쪽은 부호를 바꿈), d_a = \|ln(a ÷ a_edge)\|. a_edge 는 그 행의 학습 범위의 가까운 끝이다 (single 1.0, multi 0.75 또는 1.5). 행마다 a_edge 가 달라 u 로는 행 사이를 견주지 않는다. 곡선 u_a(k), k = 1–50 을 행마다 그린다 (서술).
- 창의 gate (긴 rollout 설계의 G-long): 1.0 group 에서 e(W) = \|ln(Σ px_roll ÷ Σ px_EncDec)\| ≤ 0.20 이 아니면 그 행의 그 창은 "읽지 않음 (범위 안 gate, W)" 이다.
- 작은 차의 규칙 (4.1) 은 창마다 쓴다 (창 안에 넷보다 적게 남으면 그 창은 읽지 않음).
- action 이 작업 공간의 끝에 닿아 clip 되는 step 의 비율의 중앙값을 창마다 양마다 적는다 (긴 rollout 설계 14절). W3 에서 0.50 을 넘으면 그 창의 서술에 단서를 붙인다.

### 12.3 sand_sim action (Coder0 의 사실 1)

- 고침 (Designer 의 잘못): 10.2 의 "위치 delta 는 ±0.01 로 clip (ACWM 과 같음)" 은 Pour Water 예제의 clip 이다. Push Sand 에는 맞지 않는다 (판이 1.8 에서 64 frame 에 1.16 까지만 가서 1.0 배 모래에 닿지 못함).
- 사실 (Coder0, ACWM Push Sand ind_test 100 episode 의 action): frame 마다 이동의 중앙값 0.078 (p95 0.157, 최대 0.198), episode 의 path 길이 중앙값 4.15, 시작 반지름 1.62–1.98 (중앙값 1.81), 밀기 세 번.
- 정함: frame 마다 판의 이동은 약 0.08 (clip 0.16), 65 frame 에 밀기 세 번, 시작 반지름 1.8 (예제와 같음). 긴 시험 episode 에서는 밀기의 횟수를 길이에 비례해 늘린다 (276 frame 에 약 13 번, 생성 전에 정수로 정함). 모든 양에 같다. V-push (frame 의 50 % 이상에서 닿음) 는 바뀌지 않는다.

### 12.4 sand_sim initial shape (Coder0 의 사실 2)

- 사실: 격자로 만든 정육면체는 60 step 을 지나도 무너지지 않고 덩어리로 남는다 (정지 마찰 1, sleep threshold). 판이 밀면 흩어진다.
- 정함: 처음 모양은 ACWM Push Sand 의 frame 0 꼴에 맞춘다. Coder0 이 ACWM ind_test 의 frame 0 다섯 장을 보고 정한다 (data 의 사실, model 값이 아님).
  - ACWM 의 처음 모래가 더미 (위가 낮고 둥근 꼴) 이면: 격자의 입자에 작은 jitter (각 축 radius 의 ±20 %) 를 주고, 판이 없는 채 settle step 을 돌린 뒤의 모양을 frame 0 으로 쓴다. settle step 의 수와 jitter 는 모든 양에 같다.
  - ACWM 의 처음 모래가 덩어리 (모서리가 선 꼴) 이면: jitter 없이 격자로 시작한다.
  - 고른 쪽과 frame 0 의 그림 (양마다 하나) 을 생성 전에 알린다. V-settle (11절) 은 어느 쪽이든 쓴다.

### 12.5 sand_sim mask (Coder0 의 사실 3), and a correction to V-mask

- 정함: 모래의 mask 는 HSV hue 15–35, S ≥ 40, V > 60 이다 (Coder0 의 제안: 모래 hue 약 23, S 약 63, V 160–255, 책상 면 S ≈ 0, 판은 회색).
- 고침 (Designer 의 잘못): 5절의 V-mask ("색 mask 의 pixel 과 저장한 알갱이 수의 상관이 양마다 0.9 이상") 는 sand_sim 에서 뜻이 없다. 한 양 안에서는 알갱이 수가 일정하다. sand_sim 의 V-mask 는: 양 일곱의 frame 3 평균 mask pixel 이 양의 차례와 같은 차례이고, 양 사이의 상관 (평균 pixel 대 알갱이 수) 이 0.9 이상이다. water_sim 의 V-mask (컵마다 시간에 따라 바뀌는 알갱이 수와 pixel 의 상관) 는 바뀌지 않는다.

### 12.6 Cost (서술)

- Coder0 의 bench (RTX 3090 Ti, 224 px, 렌더 포함): 64 step episode 하나가 0.6 초, particle 3,375–21,896 에서 거의 같음. 512 px 렌더와 mp4 를 더해 65 frame episode 하나에 2–3 초로 본다. 276 frame 시험 episode 는 그 4 배 남짓이다.
- sand_sim 의 S 판: 65 frame episode (학습 900 + 600, decoder 1,050) 와 276 frame 시험 350 으로, worker 하나에 3–4 시간으로 본다. water_sim 은 Coder1 의 smoke 로 정한다.

### 12.7 water_sim amounts, rendering, and timing (Coder1 의 사실)

- 사실 (Coder1): 예제의 붓는 컵 (0.49 × 1.2 × 0.49) 은 기준 2,000 (10 × 20 × 10) 으로 거의 가득 차서 3 배가 들어가지 않는다. 첫 smoke (by_BowlFluid, host0 RTX 3060): headless 의 수면 렌더링은 되나 얇게 퍼진 물이 연하게 보여 색 mask 가 덜 센다. 점 렌더링은 mask 가 깨끗하다. 65 frame 512 px episode 하나가 약 0.7 초, 가라앉힐 때 새는 입자 0. 예제는 60 Hz step 하나가 frame 하나이고 처음 40 step 은 멈춰 있다가 기울인다 (step 당 최대 1.2°).
- 정함 (10.3 의 양을 바꿔 읽음): 물은 한 층 13 × 13 입자의 층 수로 정한다. 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0 배 = 6, 9, 12, 15, 18, 24, 36 층이다. 기준 1.0 은 12 층 (2,028 입자) 이다. 양의 비는 층 수의 비라 정확하다 (V-amount 는 층 수로 확인). 붓는 컵은 36 층이 들어가는 크기 (높이 약 2.2) 로 모든 양에 같다.
- 정함 (렌더링): 판정의 측정이 색 mask 라 점 렌더링을 쓴다. 모든 양과 split 에 같다. 수면 렌더링의 그림은 쓰지 않는다 (한계 9).
- 정함 (시간): frame 하나에 FleX step 몇 개를 쓰는지와 기울이기 시작하는 frame 은 Coder1 이 smoke 의 붓는 시점으로 정한다. 조건: 0.5 배도 V-pour (step 4–12 안에 붓기) 를 넘고, 모든 양에 같다. 정한 값은 생성 전에 알린다.
- 한계에 더한다: 9. water_sim 은 점 렌더링이라 물의 겉모습이 ACWM Pour Water 의 그림과 다르다.

## 13 water_sim from the Kuka smoke (2026-12-08T15:45:40 UTC, Coder1 의 사실, 새 run 의 값 전)

1–12절의 판정, 문턱, 양, 행은 바뀌지 않는다. 12.7 의 렌더링과 시간, 10.3 의 action 을 이 절로 바꿔 읽는다.

- 사실 (Coder1, host0 2026-12-08T15:41Z, 그림 `runs/water_sim/smoke_kuka/sheet_*.png`): Kuka 장면은 headless 로 돌고 ACWM Pour Water 와 같은 꼴 (테두리 컵, 하늘색 물, Kuka 팔) 이다. 가라앉힐 때 새는 입자 0. 배경은 검정이다 (ACWM 은 흰색). 예제 색의 수면 렌더링은 mask 가 얇은 물줄기까지 깨끗하다. 12.7 의 "수면 렌더링은 mask 가 덜 센다" 는 첫 smoke 의 다른 색에서 나온 사실이었다. 높이 2.2 의 컵을 가운데 축으로 기울이면 입구가 멀리 나가 물이 상자를 넘는다 (1 배: 받은 물 3 %, 흘린 물 31 %, 예제 컵은 흘린 물 5 %).
- 정함 (모든 양과 split 에 같다):
  - 렌더링: 수면 렌더링 (예제의 색). 12.7 의 점 렌더링과 한계 9 는 쓰지 않는다. 조건: water_sim 의 V-mask (컵마다 알갱이 수와 pixel 의 상관 0.9 이상) 를 넘는다. 넘지 못하면 점 렌더링으로 돌아간다 (생성 전).
  - 회전축: 컵 가운데에서 위로 H/4 (0.55) 올린 점. 붓는 컵의 x 범위 [−0.75, −0.6].
  - 시간: frame 하나 = FleX step 넷 (16 fps). 기울이기는 frame 8–14 에서 시작하고 목표 각 110°, step 당 최대 1.2° (예제와 같음).
  - action: frame 마다 회전축 점의 (dx, dz) 와 기울기 dθ (3 차원). 회전축 높이는 고정이다. 위치 delta 는 ±0.01 clip (예제와 같음).
  - 276 frame 시험: 65 frame 까지와 같은 법으로 계속한다 (목표 각 근처의 같은 잡음, 위치 random walk). 붓기는 앞 65 frame 안에서 대부분 끝난다. 그 뒤의 창 (W2, W3) 은 받은 물이 가라앉은 장면의 양을 본다 (서술).
  - 배경: 검정.
- V-pour (5절, 10.3) 는 바뀌지 않는다: 양마다 episode 의 90 % 이상에서 step 12 까지 받는 컵의 물이 붓는 컵의 처음 물의 20 % 를 넘고, 두 컵 밖의 물은 5 % 아래다. 새 회전축과 시간으로 calibration 에서 확인한다. 0.5 배는 85° 를 넘어야 쏟아지므로 목표 각 110° 로 넘는지 본다.
- 생성 시간 (Coder1): 65 frame episode 하나에 약 1 초 (physics 0.5, 렌더와 encode 0.5).

## 14 sand_sim shape, and the plan for the new deadline (2026-12-08T15:48:12 UTC, Coder0 의 사실, 사용자의 말과 Lab 의 결정 (Lab 이 전함), 새 run 의 값 전)

1–13절의 판정, 문턱, 행은 바뀌지 않는다. 12.4 의 처음 모양과 10.2 의 시작 반지름, 1.4 의 수와 6절의 차례를 이 절로 바꿔 읽는다.

### 14.1 Initial shape: a low slab (Coder0 의 안 C)

- 사실 (Coder0, smoke `runs/sand_sim/smoke_b`, 양 일곱 × 2 episode, data 의 사실): 12.4 의 jitter 와 settle 은 더미를 넓게 퍼뜨려 frame 0 의 수평 반지름 (99 %) 이 1.0 배 1.71, 3.0 배 2.45 다. 시작 반지름 1.8 이 1.0 배 이상에서 모래 안에 있다. ACWM 의 frame 0 모래는 판 폭의 약 1.3 배인 낮고 모난 덩어리다.
- 정함: jitter 없는 낮은 판 꼴의 격자 (높이가 밑변의 약 1/3, 예: 1.0 배 28 × 10 × 28) 로 시작한다. 양마다 밑변과 높이의 비를 같게 두고 dim 을 고르며, 알갱이 수는 기준 (1.0 배 격자의 개수) 의 a 배에서 2 % 안 (V-amount). 판의 시작 반지름은 모든 양에 2.3 이다 (3.0 배의 대각 반 2.1 밖). V-view 는 판의 시작 자리까지 화면 안에 드는지도 본다.
- 까닭: ACWM 의 낮은 덩어리에 가장 가깝고, 모든 양에서 판이 모래 밖에서 시작한다. 12.4 의 두 갈래 (ACWM frame 0 을 보고 정함) 가운데 "덩어리" 쪽이다.

### 14.2 Plan for the new deadline (sand_sim S)

- 사용자의 말 (Lab 이 전함): 마감은 2026-12-09T06:00Z. run 은 04:00Z 까지 끝내고, 04–06Z 에 판독과 result 를 한다. water_sim 은 마감 뒤다.
- 생성: host5 의 CPU worker 여럿으로 S 판 (학습 900 + 300 × 2, decoder 150 × 7, 긴 시험 50 × 7) 을 한다. 학습 split 을 먼저, 그다음 시험, 마지막 decoder 다.
- 학습 넷을 네 card 에서 함께 한다. host5, host0, 이 머신의 GPU 하나, host4 (20:25Z 뒤). 판정의 짝이 먼저다: PT-C multi 와 DINO-WM multi 를 먼저 비는 card 에, single 둘을 다음에. 학습 recipe (step 수) 는 줄이지 않는다.
- 측정 decoder (4.1): 이 머신의 다른 GPU 가 비면 그곳에서, 아니면 학습 넷 가운데 먼저 끝난 card 에서. 03:00Z 까지 decoder 가 없으면, DINO-WM multi 의 자기 decoder 를 모든 행의 측정에 쓰고 결과에 "측정 decoder 대신 DINO-WM multi 의 decoder" 를 적는다 (V-read 가 2.0 배를 거른다).
- 들어가지 않을 때 줄이는 차례 (값 전에 정함, 앞에서부터):
  1. 학습 시작이 21:00Z 를 넘으면: 학습 episode 를 single 600, multi 200 × 3 으로 줄인다 (같은 수의 법은 지킨다).
  2. 평가가 04:00Z 안에 안 들면: 시험 양 1.25, 0.5, 먼 양을 뺀다 (서술 칸).
  3. 그래도 안 들면: 시험 episode 를 양마다 25 로, 창은 W1, W2 만 (k 1–25) 본다.
  4. 한 행의 학습이 04:00Z 에 안 끝나면 그 행은 "마감 뒤" 로 적고, 그 행이 드는 판정은 마감의 보고에서 "판정 없음 (마감)" 이다. 판정 규칙은 마감 뒤에도 바뀌지 않는다.
- 생성의 V (V-amount, V-view, V-push, V-settle, V-mask) 는 smoke 20 episode 로 Engineer 가 본 뒤 생성을 시작한다.

## 15 Pusher speed, sand dims, and water values (2026-12-08T15:53:54 UTC, Engineer 의 짚음과 Coder0, Coder1 의 사실 (Lab 이 전함), 새 run 의 값 전)

1–14절의 판정, 문턱, 양, 행은 바뀌지 않는다. 12.3 의 판 속도와 13절의 water_sim 값을 이 절로 바꿔 읽는다.

- 판 속도 (12.3 을 바꿔 읽음): 생성기 code 를 고치지 않는다. 움직이는 frame 에서 판은 frame 마다 0.117 을 가고, 움직이는 frame 은 약 55 % (나머지는 멈춤과 회전) 다. frame 마다의 평균 이동 (0.063, ACWM 0.066) 과 episode path 길이의 중앙값 (4.03, ACWM 4.15, 200 seed) 이 ACWM 과 맞고, 빠르기는 clip 0.16 안이다. 12.3 의 "약 0.08" 은 ACWM 의 모든 frame 이동의 중앙값 (멈춤과 감속 구간 포함) 을 Designer 가 움직이는 frame 의 빠르기로 옮겨 적은 잘못이었다. ACWM 은 달리는 구간에서 0.116–0.117 이고 구간 끝에서 작아진다. 우리 code 에는 감속이 없다 (한계 10).
- sand_sim dim (Coder0, 11절과 14.1 의 법): 0.5 (22, 8, 22) 3,872, 0.75 (26, 9, 25) 5,850, 1.0 (28, 10, 28) 7,840, 1.25 (30, 11, 30) 9,900, 1.5 (33, 11, 32) 11,616, 2.0 (35, 13, 35) 15,925, 3.0 (41, 14, 41) 23,534. 목표 a × 7,840 과의 차는 1.6 % 안이다 (V-amount). 높이와 밑변의 비는 10/28 에서 5.2 % 안이다 (정수 dim 의 한계, 14.1 의 "같게" 를 이 범위로 읽는다). 먼 양은 3.0 이다. 긴 시험의 밀기는 13 번, frame 하나는 pyflex.step 여섯 (ACWM 10 fps) 이다.
- water_sim (13절을 바꿔 읽음, Coder1 의 CPU 확인): 회전축은 컵 가운데에서 위로 H/8 (0.275), 붓는 컵의 x 범위 [−0.80, −0.65] (H/4 와 [−0.75, −0.6] 은 넓은 컵의 벽이 받는 상자와 겹쳤다). 각도 잡음 ±0.1 에 감쇠 0.09, 목표 각 105–115° (가운데 110°). 500 seed 에서 85° 를 넘는 frame 이 27–37 (model frame 5–7) 이라 V-pour 의 창 (step 4–12) 안이다. 렌더링은 calibration 의 V-mask 로 정한다 (13절).
- 한계에 더한다: 10. sand_sim 의 판에는 구간 끝의 감속이 없다. 움직일 때의 빠르기는 ACWM 의 달리는 구간과 같다.
- 학습 card (14.2 를 바꿔 읽음, Lab 의 결정): host5, host0, host4 (20:25Z 뒤), 이 머신의 GPU 1 (RTX 3090, 19:35Z 뒤). GPU 0 은 LDR 의 D2-cloth 에 쓴다.

## 16 water_sim calibration: spilled water and the camera (2026-12-08T16:01:19 UTC, Coder1 의 calibration (data 의 사실), 새 run 의 값 전)

1–15절의 판정, 문턱, 양, 행은 바뀌지 않는다. 5절의 V-pour 의 "새는 물" 읽기와 water_sim 의 카메라를 이 절로 정한다.

- 사실 (Coder1, host0, 양마다 20 episode): V-amount 는 넘었다. 0.5–3 배 모두 frame 60 전에 받는 상자가 처음 물의 20 % 넘게 받는다 (모든 episode, 중앙값 74–83 %). frame 60 에서 두 용기 밖의 물은 9–13 % 이나 대부분 공중의 물줄기다 (공중 0.09–0.12, 상자 밖에 가라앉은 것 0.02–0.05). V-mask 는 상자 0.96–0.99 로 넘었고, 컵은 수면 렌더링 0.80–0.87 로 넘지 못했다. 까닭은 둘이다: 크게 기운 컵이 화면 왼쪽 밖으로 나갔고, 상자 밖 pixel 을 컵 pixel 로 셌다.
- 정함 (V-pour 의 새는 물): 마지막 frame (64) 에서 두 용기 밖에 있고 공중이 아닌 (책상 면에 닿은) 물 알갱이의 비가 5 % 아래면 넘는다. 공중의 물줄기는 새는 물로 세지 않는다. 까닭: V-pour 의 이 줄은 컵이 물을 흘리는지를 보는 확인이고, 떨어지는 중의 물은 흘린 물이 아니다. "공중" 과 "책상 면" 의 높이 기준은 Coder1 이 생성 전에 알린다. frame 60 의 값도 함께 저장한다.
- 정함 (카메라와 컵 mask): 카메라를 x −0.5 로 옮겨 기운 컵이 화면 안에 들게 하고, 컵의 물은 컵 윤곽 안의 pixel 로 센다. 모든 양과 split 에 같다. 렌더링은 수면 렌더링으로 하고 (13절), 이 카메라로 calibration 을 다시 해 V-mask (컵마다 0.9 이상) 를 본다. 넘지 못하면 13절대로 점 렌더링을 본다.
- 판정의 양 (4.1, 화면 물 pixel 의 합) 은 바뀌지 않는다. 컵과 상자 따로의 값은 서술이다.

## 17 water_sim: the height that separates falling and spilled water (2026-12-08T16:01:46 UTC, Coder1 의 알림, 새 run 의 값 전)

1–16절의 판정, 문턱은 바뀌지 않는다. 16절의 "공중" 과 "책상 면" 의 높이 기준을 정한다.

- 받는 상자의 테두리 높이 y = 1.92 (책상 면 1.20, 상자 높이 0.70) 를 쓴다. 두 용기 밖이면서 y > 1.92 인 물은 공중, y ≤ 1.92 인 물은 흘린 물로 센다. 테두리 아래로 떨어지는 중인 물도 흘린 물로 세므로 16절의 "책상 면에 닿은 물" 보다 엄격하다. 이 기준으로 5 % 아래면 16절의 기준으로도 넘는다. 생성기 (gen_v2) 가 frame 마다 두 비를 저장한다.
- V-pour 의 판단 (5절과 16절의 말을 하나로 정함, Engineer 의 물음): 양마다 두 줄을 episode 마다 보고, 두 줄 모두 episode 의 90 % 이상에서 맞아야 넘는다. (1) frame 60 까지 받는 상자의 물이 붓는 컵의 처음 물의 20 % 를 넘는다. (2) frame 64 에서 두 용기 밖의 흘린 물 (y ≤ 1.92) 이 붓는 컵의 처음 물의 5 % 아래다. 중앙값으로 판단하지 않는다 (5절의 "episode 의 90 % 이상" 꼴을 두 줄에 같게 쓴다). frame 60 의 두 용기 밖 전체 (흘린 물 + 공중) 의 중앙값은 서술로 적는다.

## 18 Sand at the image border (2026-12-08T16:12:03 UTC, Coder0 의 알림 (smoke20 통과), 새 run 의 값 전)

1–17절의 판정, 문턱은 바뀌지 않는다.

- 사실 (Coder0, `runs/sand_sim/smoke20/`): V-amount, V-settle, V-push, V-view, V-mask 를 모두 넘었다. 3.0 배의 늦은 frame 에서 밀린 모래가 화면 끝에 닿는 episode 가 있다. 긴 시험 (276 frame, 밀기 13 번) 의 W2, W3 에서 더 많을 수 있다.
- 정함 (서술의 단서, 판정을 막지 않음): 시험 episode 의 실제 frame 마다 모래 mask 가 화면 가장자리 (바깥 2 px 띠) 에 닿는지 센다. 양마다 창마다 (W1, W2, W3) episode 별 "닿은 frame 의 비" 의 중앙값을 적는다.
  - 그 중앙값이 0.50 을 넘는 양과 창에는 그 창의 서술 (12.2 의 D, 표시, u(k)) 에 "화면 끝에 닿은 모래가 많다 (비 <값>)" 를 붙인다. 화면 밖으로 나간 모래는 실제와 Enc-Dec 의 pixel 에서 함께 빠진다.
  - W1 (판정) 의 2.0 배나 1.0 배에서 0.50 을 넘으면 판정 문장에 같은 단서를 붙인다. 판정은 낸다.
- 12.2 의 clip 비율 (작업 공간 끝) 과 함께 적는다.

## 19 Collapsing the sand slab, and one measurement decoder (2026-12-08T16:13:10 UTC, Engineer 의 V, Lab 의 짚음, Coder2 의 물음, 새 run 의 값 전)

1–18절의 판정, 문턱, 양, 행은 바뀌지 않는다. 14.1 의 처음 모양, 11절의 V-settle, 4.1 의 측정 decoder 를 이 절로 바꿔 읽는다.

### 19.1 Sand slab

- 사실 (Engineer, smoke20 140 episode; Designer 가 `runs/sand_sim/smoke20/a300_last.png`, `a100_last.png` 를 봄): V-amount, V-view, V-push, V-mask 는 넘었다. jitter 없는 격자 판은 settle 60 step 뒤에도 무너지지 않아 frame 0 이 옆면이 수직인 상자다. V-settle (frame 2→3 의 속력) 은 처음부터 움직이지 않는 격자를 0 으로 넘겨 이것을 거르지 못한다. 판이 닿지 않은 부분은 마지막 frame 까지 네모 기둥으로 남는다 (3.0 배 둘, 1.0 배 왼쪽 아래 하나). 실제 모래의 안식각과 다른 꼴이고 양의 측정에 섞인다.
- 정함 (14.1 의 "jitter 없는" 을 바꿔 읽음, 모든 양에 같다):
  - 처음 모양: 14.1 의 낮은 판 격자 (dim 은 15절) 의 알갱이마다 축마다 radius 의 ±20 % 고른 jitter 를 준다. 판을 화면 밖에 둔 채 settle 한다. settle step 의 수는 smoke 에서 V-collapse 와 V-settle 을 모든 양이 넘는 가장 작은 수로 한 번 정하고, 모든 양과 split 에 같게 쓴다 (step 120 부터 60 씩 늘려 봄).
  - 판의 시작 반지름: 2.3 을 쓴다. settle 뒤 frame 0 에서 가장 큰 양 (3.0 배) 의 수평 반지름 99 % 가 2.2 를 넘으면, 시작 반지름을 (그 값 + 0.3) 으로 모든 양에 같게 바꾸고 생성 전에 알린다.
- 더하는 check, V-collapse (양마다 smoke 20 episode, 생성 전):
  1. frame 0 에서 알갱이의 처음 자리 (jitter 뒤) 로부터의 이동의 중앙값이 radius 의 0.5 이상 (판이 무너져 흘렀음).
  2. frame 0 의 그림에 옆면이 수직인 네모 덩어리가 없다. 마지막 frame 의 그림에 판이 닿지 않은 네모 기둥이 없다. Engineer 가 1.0 배와 3.0 배의 episode 20 개씩을 눈으로 보고 기록한다.
  - 넘지 못하면 settle step 을 늘리고, 그래도 넘지 못하면 jitter 를 radius 의 ±40 % 로 한 번 늘린다. 그래도 넘지 못하면 Lab 에 알린다.
- V-settle (11절) 은 바뀌지 않는다 (판이 닿기 전에 가라앉음).
- 처음 모양이 바뀌므로 V-amount, V-view, V-push, V-mask 도 새 smoke 에서 다시 본다.

### 19.2 One measurement decoder (Coder2 의 물음)

- 정함: 측정 decoder 하나를 1.4 의 decoder split (양 일곱, 학습과 시험의 episode 와 겹치지 않음) 의 실제 frame 으로 학습한다. 구조, loss, lr 3e-4, 40,000 step, batch 64, 양을 고르게 뽑음은 `lc6p_decoder` 와 같다. 모든 행과 episode 를 이 하나로 읽는다.
- 까닭: cloth mid4 의 decoder 쌍 (D0, D1) 은 시험 episode 의 일부를 decoder 가 배우지 않게 나누는 장치였다. 이 설계의 decoder split 은 시험과 따로 생성하므로 쌍이 필요 없다. 4.1 의 "함께 쓰는 decoder 쌍과 같은 법" 은 "predictor 와 상관없이 실제 frame 으로만 학습한 도구" 라는 뜻으로 읽는다.
- V-decode (5절) 는 이 decoder 로 본다.

## 20 Dropping the slab, and a numeric check for vertical faces (2026-12-08T16:13:40 UTC, Lab 의 제안, 새 run 의 값 전)

1–19절의 판정, 문턱, 양, 행은 바뀌지 않는다. 19.1 에 둘을 더한다 (Lab 의 제안이 19절과 엇갈려 왔다).

- 처음 모양 (19.1 에 더함): jitter 를 준 격자를 책상 면에서 radius 의 2 배 위에 놓고 떨어뜨린 뒤 settle 한다. 모든 양에 같다.
- V-collapse 에 셋째 줄을 더한다 (수로 보는 줄, 19.1 의 1, 2 와 함께 모두 넘어야 함): frame 0 의 알갱이 자리로 책상 면을 한 변 2 × radius (0.15) 의 칸으로 나누고, 칸마다 알갱이 높이의 최댓값을 낸다 (알갱이가 없는 칸은 0). 이웃한 두 칸 (가로, 세로) 의 높이 차의 99 % 값이 radius 의 3 배 (0.225) 아래다. 까닭: 격자 판의 수직 옆면은 한 칸에서 판의 높이 (약 0.7) 만큼 떨어지고, 안식각 40° 아래의 더미는 한 칸에 약 0.13 아래로 내려간다.
- 셋째 줄은 양마다 smoke 20 episode 에서 본다. 1, 2 와 함께 settle step 과 jitter 를 정하는 데 쓴다 (19.1 의 차례).

## 21 V-collapse is read per episode (2026-12-08T16:14:07 UTC, Engineer 의 물음, 새 run 의 값 전)

1–20절의 판정, 문턱은 바뀌지 않는다.

- V-collapse 의 (1) 과 (3) 은 episode 마다 낸다. (1) 은 그 episode 알갱이들의 이동의 중앙값, (3) 은 그 episode 의 이웃 칸 높이 차의 99 % 값이다. 양마다 smoke 의 모든 episode 가 넘어야 그 양이 넘는다. 양 안의 모든 알갱이나 칸을 합친 값으로 판단하지 않는다.
- Coder0 은 episode 별 값과, 1.0 배와 3.0 배의 episode 별 frame 0 과 마지막 frame 의 그림을 남긴다 ((2) 의 눈 확인).

## 22 water_sim calibration 2: spilling at large amounts, and the cup mask (2026-12-08T16:14:48 UTC, Engineer 의 V (calib_v2), 새 run 의 값 전)

1–21절의 판정, 문턱, 양, 행은 바뀌지 않는다. water_sim 의 생성 칸과 V-mask 의 읽기를 이 절로 정한다. water_sim 은 마감 뒤다 (14.2).

- 사실 (Engineer, calib_v2 의 episode json 140 개, `shared/engineer/20261208_water_sim.md` 5절): V-amount 는 넘었다 (n_pour = 169 × 층 수). V-pour 줄 1 (frame 60 의 받은 물 > 20 %) 은 일곱 양 모두 100 % 다. 줄 2 (frame 64 의 흘린 물 < 5 %) 가 맞는 episode 의 비는 0.5 배 0.90, 0.75 배 0.95, 1.0 배 1.00, 1.25 배 0.85, 1.5 배 1.00, 2.0 배 0.85, 3.0 배 0.65 라 1.25, 2.0, 3.0 배가 넘지 못했다. V-mask 는 받는 상자 0.962–0.975 로 넘었고, 붓는 컵은 0.5 배 0.882, 나머지 0.921–0.950 이다. Coder1 의 check.json 은 흘린 물의 중앙값으로 판단해 17절과 다르다.
- 정함 (흘림, 생성을 고친다, 모든 양에 같다): 17절의 문턱 (episode 의 90 % 이상, 5 %) 은 바꾸지 않는다. 장면을 아래 차례로 하나씩 바꿔 calibration 을 다시 하고, 일곱 양 모두 V-pour 두 줄을 넘는 첫 판을 쓴다.
  1. 기울이는 빠르기의 상한을 step 당 1.2° 에서 0.8° 로 낮춘다 (물줄기가 가늘어짐). 0.5 배가 85° 에 닿는 frame 이 model step 4–12 (원본 frame 20–60) 안에 있어야 한다 (줄 1).
  2. 1 로도 넘지 못하면 붓는 컵의 x 범위를 받는 상자 쪽으로 0.05 옮긴다 (벽이 겹치지 않는 한에서).
  3. 그래도 넘지 못하면 Lab 에 알린다.
- 정함 (V-mask 의 읽기): 판정의 양은 화면의 물 pixel 합이다 (4.1, 1.2). 붓는 컵과 받는 상자 따로의 값은 서술이다. V-mask 를 두 줄로 읽는다.
  1. 판정 양의 확인: 양 일곱의 frame 3 과 frame 60 의 평균 화면 물 pixel 이 양의 차례와 같은 차례이고, 양 사이의 상관 (평균 pixel 대 물 알갱이 수) 이 0.9 이상이다 (12.5 의 sand 꼴).
  2. 받는 상자의 확인: 상자 안의 pixel 과 상자 안의 알갱이 수의 상관이 양마다 0.9 이상 (16절).
  - 붓는 컵의 상관 (0.5 배 0.882) 은 서술로 적는다. 0.5 배의 컵에는 기운 뒤 물이 적게 남아 pixel 이 작다.
- check.json 의 V_pour 는 17절의 episode 꼴로 고친다 (Coder1). Engineer 는 episode 별 기록으로 따로 본다.

## 23 No fallback decoder; decoder-free quantities as narrative (2026-12-08T16:17:33 UTC, Coder1 의 사실 (Lab 이 전함), Lab 의 결정, 새 run 의 값 전)

1–22절의 판정, 문턱, 양, 행은 바뀌지 않는다. 14.2 의 측정 decoder 의 대안을 이 절로 바꿔 읽는다.

- 사실 (Coder1, Lab 이 전함): sand_sim 의 DINO-WM 학습 (Coder0 의 code) 은 predictor, action encoder, proprio encoder 만 학습하고 decoder 가 없다. 14.2 의 "DINO-WM multi 의 자기 decoder" 대안은 쓸 수 없다.
- 정함: 측정 decoder (19.2, Coder2) 가 sand_sim 의 pixel 판정 (R̄, e, G1, G2, V-read) 에 필요하다. 2026-12-09T03:00Z 까지 측정 decoder 의 학습과 V-decode 가 끝나지 않으면, sand_sim 의 H-width 와 H-model 은 "판정 없음 (마감)" 이다. 14.2 의 대안 줄은 쓰지 않는다. 판정 규칙은 마감 뒤에도 바뀌지 않는다 (decoder 가 끝나면 그 뒤에 같은 규칙으로 판정한다).
- decoder 없는 양 (서술, 판정에 쓰지 않음, decoder 가 있어도 함께 적는다):
  1. G3 의 one step token 오차 E1 (4.2 의 법) 을 행이 학습한 양과 시험 양 모두에서 낸다.
  2. token 의 양 retention: 시험 양 a 와 step k 에서 r_tok_a(k) = ⟨P̄_a(k) − P̄_1.0(k), Ȳ_a(k) − Ȳ_1.0(k)⟩ ÷ ‖Ȳ_a(k) − Ȳ_1.0(k)‖². P̄ 는 예측 token 의 group 평균, Ȳ 는 실제 token 의 group 평균이고, 둘 다 표준화하기 전의 DINOv2 token 공간 (모든 행에 같은 공간) 에서 patch 와 차원을 한 vector 로 펴서 낸다. 창마다 평균한다 (W1–W3). 1 은 실제 양의 차를 token 에서 다 지켰다는 뜻이고, 0 은 1.0 의 token 으로 옮겼다는 뜻이다.
  3. rollout token 오차: 같은 공간에서 예측과 실제 token 의 평균 제곱 차를 양마다 창마다.
  - 이 양들로 H-width, H-model 의 판정을 대신하지 않는다. decoder 가 없을 때 마감의 보고에는 "pixel 판정 없음 (마감), token 의 서술 값" 으로 적는다.

## 24 water_sim calibration 3: pouring came late (2026-12-08T16:29:19 UTC, Coder1 의 calib_v3 (data 의 사실), 새 run 의 값 전)

1–23절의 판정, 문턱, 양, 행은 바뀌지 않는다. 22절의 생성 고침 차례를 이 절로 바꿔 읽는다. water_sim 은 마감 뒤다.

- 사실 (Coder1, `runs/water_sim/calib_v3`, 22절 1 단계: 기울기 빠르기 상한 0.8°/step): V-pour 줄 2 (흘림) 는 일곱 양 모두 넘었다 (0.90–1.00). V-mask (22절의 두 줄) 도 넘었다. 85° 에 닿는 frame 은 36–43 이다. 줄 1 (frame 60 까지 받은 물 > 20 %) 은 0.5 배 0.60, 1.0 배 0.80 으로 새로 넘지 못했다. frame 60 의 받은 물의 중앙값이 74–83 % 에서 26–51 % 로 줄었다 (붓기가 늦어짐). 22절 2 단계 (컵을 상자 쪽으로) 는 흘림을 위한 고침이고, 벽이 겹치지 않으려면 0.025 까지만 옮길 수 있다.
- 정함 (22절의 차례를 바꿔 읽음, 모든 양에 같다): 흘림을 줄인 빠르기 상한 0.8° 를 지키고, 붓기를 이르게 하는 쪽부터 본다.
  1. 상한 0.8°/step 에 기울이기 시작을 frame 8–14 에서 4–10 으로 옮긴다.
  2. 1 로 줄 1 을 넘지 못하면 상한을 1.0°/step 으로 하고 시작은 frame 4–10 으로 둔 판을 본다.
  3. 2 로 줄 2 를 넘지 못하면 상한 1.0°/step 과 시작 frame 8–14 의 판 (Coder1 의 안 b) 을 본다.
  4. 셋 모두 두 줄을 넘지 못하면 Lab 에 알린다.
- 까닭: 흘림은 물줄기의 굵기 (기울이는 빠르기) 에 달렸고, 늦은 붓기는 시작 frame 에 달렸다. 한 번에 한 칸을 바꾸고, 이미 넘은 줄을 지킨 칸 (상한 0.8°) 을 먼저 지킨다.
- 기울이기가 frame 4 부터 시작하면 실제 frame 0–3 (context) 에 기울기의 시작이 들 수 있다. 모든 양에 같으므로 견줌에는 닿지 않는다 (서술).

## 25 water_sim calibration 4: one amount near the spill line (2026-12-08T16:34:52 UTC, Coder1 의 calib_v4 (data 의 사실), 새 run 의 값 전)

1–24절의 판정, 문턱, 양, 행은 바뀌지 않는다. 24절의 차례에서 빈 경우 (줄 1 은 넘고 줄 2 가 한 양에서 넘지 못함) 를 정한다.

- 사실 (Coder1, calib_v4, 24절 1 단계: 상한 0.8°, 시작 frame 4–10): 줄 1 은 일곱 양 모두 넘었다 (0.95–1.00). 줄 2 는 0.5 배만 0.85 다 (20 episode 가운데 3 개가 넘지 못함, 흘린 비 0.050, 0.053, 0.084). 나머지 여섯 양은 0.90–1.00 이다. V-mask 는 넘었다. 같은 상한의 calib_v3 에서 0.5 배의 줄 2 는 0.90 이었다.
- 정함: 생성기를 바꾸지 않고 0.5 배의 줄 2 를 episode 를 늘려 다시 본다.
  - calib_v4 와 같은 설정으로 0.5 배의 새 episode 40 개를 생성한다 (seed 는 앞의 20 과 겹치지 않게).
  - 앞의 20 과 합친 60 episode 에서 줄 1 과 줄 2 가 모두 90 % 이상이면 calib_v4 를 쓴다. 판단은 60 개의 값 하나로 내고, 40 개만으로 다시 판단하지 않는다.
  - 넘지 못하면 기울이기 시작을 frame 5–11 로 한 칸 늦춘 판을 일곱 양 모두 20 episode 로 다시 calibration 하고, 17절과 22절로 본다. 그래도 넘지 못하면 24절의 2 단계 (상한 1.0°, 시작 4–10) 로 간다.
- 까닭: 20 episode 에서 0.85 와 0.90 은 episode 하나의 차다. 생성기를 바꾸기 전에 같은 설정의 표본을 늘려 본다. 판단의 표본 수 (60) 를 값 전에 정해, 넘을 때까지 다시 뽑는 일을 막는다.

## 26 Generation uses the GPU; water_sim long episodes (2026-12-08T16:42:13 UTC, Coder1 의 사실 (Lab 이 전함), Lab 의 결정, 새 run 의 값 전)

1–25절의 판정, 문턱, 양, 행은 바뀌지 않는다. 10.4 의 생성 자리와 12.1 의 water_sim 칸을 이 절로 정한다.

- 고침 (Designer 의 잘못): 10.4 의 "생성은 CPU 일이라 GPU 를 기다리지 않는다" 는 틀렸다. FleX 의 계산과 렌더링은 GPU 에서 돈다. worker 하나가 GPU 메모리 1–2 GB 를 쓰고, 시작할 때 2.5 GB 가 비어 있어야 한다 (Coder1).
- 정함 (Lab 의 결정): water_sim 생성은 마감 학습과 같은 card 에서 하지 않는다. 마감 일이 없는 첫 빈 card 에서 하고, 그런 card 가 없으면 마감 뒤에 한다. sand_sim 의 생성 자리 (host5, 14.2) 는 Lab 과 Hardware 가 이 줄로 본다.
- water_sim 의 긴 시험 (12.1, Coder1 의 알림): gen_v4 의 action 법에는 길이에 따라 바뀌는 칸이 없다 (시작 frame 4–10, 목표 105–115°, 상한 0.8°/step, 잡음 ±0.1, 감쇠 0.09, x [−0.80, −0.65], z [−0.35, 0.35]). 시험 seed 350 개의 궤적에서 frame 0–64 의 frame 당 \|dθ\| 1.765°, \|dx\| 0.0073, \|dz\| 0.0208 은 학습 1.0 배 (1.761°, 0.0072, 0.0208) 와 같다. frame 65 뒤에는 각도가 목표 근처에 머물러 \|dθ\| 가 0.42° 로 작다 (13절의 "같은 법으로 계속").
- x 의 끝 (서술 단서): x 의 범위 폭이 0.15 로 좁아 x 가 끝에 붙은 solver step 의 비가 크다. 창마다 episode 중앙값이 양에 따라 0.43–0.54 다 (W2 의 0.5 배 0.54, 1.0 배 0.51, W1 의 2.0 배 0.52). 학습과 시험의 모든 양에 같은 법이다. 생성은 바꾸지 않는다 (바꾸면 calibration 부터 다시). 12.2 의 clip 단서 (창의 중앙값 0.50 초과) 는 water_sim 에서는 x 의 끝에 붙은 비로 읽고, 넘는 창의 서술에 붙인다.

## 27 Steps where P is zero (2026-12-08T17:50:24 UTC, Coder1 의 물음, sand_sim 의 값 전)

1–26절의 판정, 문턱은 바뀌지 않는다. 4.1 의 e_a 와 4.2 의 G2 에서 P 가 0 인 step 의 읽기를 정한다. P 는 (checkpoint, 양, step) 마다의 group 평균 pixel 이다.

- 두 경우를 나눈다. 까닭이 다르기 때문이다.
  1. P_roll(a, k) = 0 (P_EncDec > 0): model 의 예측에서 모래가 사라졌다. 이것은 가장 큰 크기 오차이고 빠진 값으로 읽지 않는다. 그 step 의 \|ln(P_roll ÷ P_EncDec)\| 는 무한이다.
     - G2: 그 checkpoint 는 G2 를 넘지 못한다 (Coder1 의 안, 지금의 code).
     - e 표 (서술): 그 칸은 "∞ (모래가 사라진 step <n>/<창의 step 수>)" 로 적는다. 빼지 않는다.
  2. P_EncDec(a, k) = 0: 측정 decoder 가 실제 frame 을 그리지 못했다 (도구의 일, 모든 행에 같음). 그 step 을 모든 행의 e 와 G2 와 r_a 에서 뺀다 (4.1 의 작은 차 규칙과 같은 법). 뺀 step 의 수를 양과 창마다 적는다.
     - 그 양의 W1 에서 남은 step 이 넷보다 적으면, 그 양은 "읽지 않음 (도구, P_EncDec 0)" 이다. 그 양이 행의 학습 양이면 그 행의 gate 는 "읽지 않음 (도구)" 이고 gate 실패로 세지 않는다. 그 행이 드는 판정은 가르지 못함이다.
- P_roll 과 P_EncDec 가 둘 다 0 인 step 은 2 로 읽는다.
- Lab 의 기본 안 (빠진 step 을 평균에서 뺌) 은 2 에만 쓴다. 1 을 빼면 모래를 잃은 model 이 G2 를 넘을 수 있어, gate 의 뜻 (범위 안을 맞춤) 과 어긋난다.
- 봉인 script (ma_read_v1) 와 report (ma_report) 는 이 절에 맞춘다. 맞추는 판은 sand_sim 의 값 전에 Engineer 가 본다.

## 28 G1 with tool steps, and the other readings of 27 (2026-12-08T17:53:06 UTC, Coder1 의 물음, sand_sim 의 값 전)

1–27절의 판정, 문턱은 바뀌지 않는다. 27절이 정하지 않은 G1 과 몇 칸의 읽기를 정한다.

- G1 (4.2, Enc-Dec ÷ 실제, step 4–12 의 합 0.90–1.10): 27절의 2 (P_EncDec = 0, 도구) 로 뺀 step 은 G1 의 두 합에서도 뺀다. 남은 step 으로 G1 을 낸다. G1 은 측정 decoder 의 확인이라 모든 행에 같다. 남은 step 의 G1 이 0.90–1.10 밖이면 그 양은 "읽지 않음 (도구, G1)" 이고, 그 양이 행의 학습 양이면 그 행의 gate 는 "읽지 않음 (도구)" (gate 실패로 세지 않음) 이다. 27절의 도구 줄과 같은 법이다.
  - 까닭: P_EncDec 가 0 인 step 하나로 합이 약 8/9 이 되어 G1 이 떨어지면, 도구의 일이 model 의 gate 실패로 세어진다.
- Coder1 이 정한 읽기를 받는다:
  1. 1.0 group 의 P_EncDec 가 0 인 step 은 모든 양의 r_a 에서 뺀다 (1.0 이 r_a 의 기준).
  2. G3, V-read, G-long 은 27절로 바뀌지 않는다 (G-long 은 창의 합이라 step 하나의 0 으로 무한이 되지 않음).
  3. e 표의 "∞" 칸의 n 은 그 행의 checkpoint 가운데 어느 하나라도 모래가 사라진 step 의 수다.
  4. 도구로 읽지 않는 양은 W1–W3 모두 읽지 않는다.
  5. 한 칸에 "읽지 않음" 의 까닭이 둘 이상이면, 도구가 아닌 까닭 (gate, V-read, 작은 차, 마감) 을 먼저 적는다.
- report (ma_report_v2) 와 봉인 script (ma_read_v2) 는 이 절에 맞춘다. Engineer 가 값 전에 본다.

## 29 Where the G1 reading of 28 applies (2026-12-08T17:53:52 UTC, Coder1 의 물음, sand_sim 의 값 전)

1–28절의 판정, 문턱은 바뀌지 않는다. 28절의 G1 줄의 범위를 정한다.

- 물음 1 (도구 step 이 없을 때도 쓰는가): 늘 쓴다. G1 은 측정 decoder 가 실제 frame 을 그리는지의 확인이라 model 과 상관없고 모든 행에 같다. G1 이 0.90–1.10 밖이면 (도구 step 을 뺀 뒤든 아니든) 그 양은 "읽지 않음 (도구, G1)" 이다. 4.2 의 "G1 실패는 gate 실패" 를 이 줄로 바꿔 읽는다. 그 양이 행의 학습 양이면 그 행의 gate 는 "읽지 않음 (도구)" 이고, 그 행이 드는 판정은 가르지 못함이다.
- 물음 2 (어느 양에 쓰는가): 행의 학습 양에만 쓴다 (gate 의 칸). 시험 양 (판정 양 2.0 포함) 은 4.2 의 V-read (≥ 0.70) 로 읽는다. 바뀌지 않는다.
- 까닭: model 이 맞추지 못한 것 (G2, G3) 과 도구가 그리지 못한 것 (G1, V-read) 을 나눠 적는다. 시험 양에 0.90–1.10 을 쓰면 V-read 를 값 뒤에 엄격하게 바꾸는 셈이라 쓰지 않는다.
- Coder1 의 안과 같다. report 와 봉인 script 는 이 절에 맞춘다.

## 30 The count in an ∞ cell (2026-12-08T17:54:26 UTC, Engineer 의 물음, sand_sim 의 값 전)

1–29절의 판정, 문턱은 바뀌지 않는다. 28절의 3 을 한 꼴로 정한다 (report 와 봉인 script 가 같은 수를 내도록).

- e 표 (서술) 의 "∞ (모래가 사라진 step <n>/<창의 step 수>)" 에서 n 은 창의 step 가운데, 그 행의 checkpoint 가운데 하나 이상에서 P_roll(a, k) = 0 인 step 의 수다. 분모는 창의 step 수 (W1 은 9) 다. 예: PT-C 행의 다섯 checkpoint 가운데 하나가 W1 의 한 step 에서 모래를 잃으면 "1/9" 다.
- checkpoint 와 step 을 합한 수 (예: 5/45) 는 쓰지 않는다. 28절의 3 과 같다.
- 칸의 값 (∞) 과 G2 (27절) 는 checkpoint 마다 낸다. 이 n 은 행의 칸에 붙이는 서술의 수다.

## 31 An amount that is trained for one row and tested for another (2026-12-08T17:55:30 UTC, Coder1 의 물음, sand_sim 의 값 전)

1–30절의 판정, 문턱은 바뀌지 않는다. 29절의 G1 을 행마다의 역할로 읽는다 (Coder1 의 안).

- 예: 1.5 배의 G1 이 0.90–1.10 밖이면, 1.5 배는 multi 행의 학습 양이고 single 행의 시험 양이다.
  - gate: multi 행의 gate 는 "읽지 않음 (도구)" 이고, 그 행이 드는 판정은 가르지 못함이다 (29절).
  - e 표 (서술): multi 행의 1.5 배 칸만 "읽지 않음 (도구, G1)" 이다. single 행의 1.5 배 칸은 시험 양이라 V-read (≥ 0.70) 로 읽고 값을 적는다.
  - 서술의 견줌: 양에 따로 까닭을 붙이지 않는다. multi 행이 드는 견줌은 gate 로 가르지 못함이고, single 끼리 (PT-C 대 DINO-WM) 는 V-read 로 읽는다.
- 0.75 배도 같다. 1.0 배는 모든 행의 학습 양이라 G1 이 밖이면 모든 행의 gate 가 "읽지 않음 (도구)" 이다.
- report 와 봉인 script 는 이 읽기로 같은 칸을 낸다.

## 32 Reading rules frozen (2026-12-08T17:56:57 UTC, Lab 의 결정, sand_sim 의 값 전)

- 읽기 규칙 굳힘: 1–31절이 sand_sim 의 마지막 읽기 규칙이다. 봉인 script (ma_read_v4) 와 Coder1 의 report 가 31절에 맞춰 Engineer 의 V 를 통과하면, 그 뒤로 읽기 규칙을 바꾸지 않는다.
- 예외는 Engineer 가 결함을 찾았을 때 하나다. 결함은 규칙이 스스로 모순되는 일과 code 가 진입점에서 멈추는 일이다. 그때도 결함을 고치는 데 필요한 줄만 새 절로 바꾼다.
- 까닭: 27–31절의 다섯 번의 바뀜 (한 시간 안) 이 reader 와 report 의 판을 늘렸다. 마감 안에 값이 나오려면 규칙이 굳어 있어야 한다.
- water_sim 의 읽기 규칙도 이 절의 뒤로는 sand_sim 과 같은 규칙을 쓴다 (water_sim 의 판정 양은 4.1, 1.2 의 화면 물 pixel 의 합). water_sim 에만 쓰이는 칸 (V-pour, 22절의 V-mask) 은 생성의 확인이라 읽기 규칙이 아니다.

## 33 A row with a tool amount and a gate failure (2026-12-08T17:58:39 UTC, Engineer 가 찾은 결함 (32절의 예외), sand_sim 의 값 전)

1–32절의 판정, 문턱은 바뀌지 않는다. 27절 ("학습 양이 도구면 그 행의 gate 는 읽지 않음 (도구)") 과 28절의 5 ("도구가 아닌 까닭을 먼저") 가 한 경우에서 다른 답을 낸다. 이 절이 그 경우를 정한다.

- 경우: 한 행의 학습 양 가운데 하나는 도구 (27절의 P_EncDec 0 이나 29절의 G1) 로 읽지 않고, 다른 학습 양에서 G2 나 G3 가 넘지 못한 checkpoint 가 있다.
- 정함 (28절의 5 가 먼저, Engineer 의 권함):
  1. 도구로 읽지 않는 학습 양을 빼고, 남은 학습 양으로 checkpoint 마다 G2, G3 를 본다.
  2. 그 수가 gate 의 수 (PT-C 다섯 가운데 넷, DINO-WM 둘 가운데 둘) 에 닿지 않으면, 그 행은 "읽지 않음 (<행> 의 gate)" 이다. 그 행이 드는 판정은 4.2 대로 읽지 않음이다.
  3. 그 수에 닿으면 (남은 학습 양에서 model 이 범위 안을 맞춤), 그 행의 gate 는 27절대로 "읽지 않음 (도구)" 이고 그 행이 드는 판정은 가르지 못함이다.
- 까닭: model 이 맞추지 못한 것이 도구의 이름 뒤에 숨지 않게 한다.
- 이 절에 맞지 않는 code 만 새 판을 낸다. 32절의 굳힘은 이 절을 더해 이어진다.

## 34 V-decode: a pixel tolerance in place of bit equality (2026-12-09T01:56:13 UTC, Engineer 가 찾은 결함 (32절의 예외), sand_sim 의 판정 값 전)

1–33절의 판정, 문턱, 양, 행과 읽기 규칙은 바뀌지 않는다. 5절의 V-decode 의 통과 줄 하나만 이 절로 바꾼다.

- 사실 (Engineer, `engineer/20261209_multi_amount.md` 27절): V-decode 는 28 칸 가운데 a125 single 의 episode 0 하나에서 넘지 못했다. 까닭은 표준화의 왕복 ((t − μ) ÷ σ · σ + μ) 이 float32 로 token 을 1–2e-6 바꾸는 데 있다. 그 칸에서 55 frame 가운데 1 frame 이 1 pixel 다르다 (모래 pixel 의 합 약 49 만). 같은 token 을 CPU 와 GPU 로 그려도 frame 마다 5–6 pixel 이 다르다.
- 결함: 5절의 "bit 같다" 는 예측의 길 (표준화된 공간에서 낸 token 을 되돌려 그림) 과 Enc-Dec 의 길이 float32 의 반올림 하나만큼 다르면 지킬 수 없다. 규칙의 뜻 (같은 decoder 와 같은 code 로 그렸는가) 과 맞지 않는 문턱이다.
- 정함: V-decode 는 칸 (행, 양, episode) 마다 아래 둘을 모두 넘으면 통과다.
  1. frame 마다 \|px_A − px_B\| ≤ 10 pixel.
  2. 그 칸의 모래 pixel 합의 상대 차 \|Σ px_A − Σ px_B\| ÷ Σ px_B ≤ 1e-3.
  - A 는 실제 token 을 측정 decoder 로 그린 값 (V-decode 의 길), B 는 reader 가 쓰는 Enc-Dec 값이다. card 와 장치는 run 기록에 적는다.
- 까닭: 판정 양 R̄ 의 표시 문턱은 0.10 과 0.05 이고, 작은 차의 규칙 (4.1, 12.2) 이 양 사이의 차가 작은 step 을 뺀다. 합의 상대 차 1e-3 은 R̄ 의 분자와 분모를 각각 많아야 그 크기만큼 바꾼다. 문턱보다 두 자릿수 넘게 작다. frame 의 10 pixel 은 CPU 와 GPU 사이의 차 (5–6 pixel) 를 덮고, decoder 나 checkpoint 가 다를 때 생기는 차 (frame 마다 수백 pixel 이상) 는 거른다.
- Lab 이 권한 합의 문턱 1e-4 대신 1e-3 을 고른 까닭: CPU 와 GPU 의 차 (frame 마다 5–6 pixel, 55 frame) 는 합에서 약 7e-4 라, 1e-4 로는 장치만 달라도 넘지 못한다.
- 적용: Engineer 의 V-decode 확인에만 쓴다. 봉인 reader 와 Coder1 의 report 는 바뀌지 않는다. Coder1 의 code 는 V-decode 가 runner 안에 있을 때만 이 문턱으로 고친다.
- 넘지 못하면: 5절대로 "고친다". 이 문턱을 다시 넓히지 않는다.
- 노출: Designer 는 Engineer 의 V-decode 차 (1 pixel, 5–6 pixel) 만 보았다. sand_sim 의 판정 값 (R̄, e, G1–G3, V-read) 은 보지 않았다.

## 35 Which V-decode file the reader uses (2026-12-09T01:58:36 UTC, Lab 의 결정, 34절의 뒤따름, sand_sim 의 판정 값 전)

1–34절의 판정, 문턱, 읽기 규칙은 바뀌지 않는다. 34절의 V-decode 를 reader 가 어느 file 에서 읽는지만 정한다.

- 34절의 V-decode 는 `decoder/vdecode_v2.json` (Coder1 의 `ma_vdecode_v2.py`, 34절의 문턱) 의 passed 와 utc 다. 23절의 "측정 decoder 의 학습과 V-decode 가 끝남" 의 시각은 max(학습 끝, vdecode_v2.json 의 utc) 이고, 23절의 03:00Z 는 바뀌지 않는다.
- 첫 V-decode file (`decoder/vdecode.json`, bit 같음의 문턱으로 passed false) 은 판정에 쓰지 않고 결과에 서술로 적는다 (28 칸 가운데 1 칸, 1 frame 의 1 pixel).
- 까닭: 봉인 reader ma_read_v4 는 첫 file 을 읽어, 34절이 통과해도 23절의 "판정 없음 (마감)" 으로 간다. Analyst 가 값 전에 이 절대로 ma_read_v5 를 낸다.

## 36 A second seed for the four sand rows, the two-seed reading, and spilled water (2026-12-09T02:47:27 UTC, 사용자의 말 (Lab 이 전함), Lab 의 부탁, Coder1 의 물음, seed 1 의 값 전)

1–35절의 판정 문턱, 양, 읽기 규칙은 바뀌지 않는다. seed 1 의 행과, 두 seed 를 함께 읽는 법, water_sim 의 생성 칸 하나를 더한다.

### 36.0 Exposure

- 사용자의 말 (Lab 이 전함): (사용자 요청). 14.2 의 마감 줄은 이 뒤의 run 에 쓰지 않는다.
- Designer 는 이 절을 쓰기 전에 sand_sim seed 0 의 값과 판정 (result 1–2절: H-width 두 model 참, H-model 가르지 못함, D +0.068) 을 보았다. seed 1 의 값은 아무도 보지 않았다.

### 36.1 Rows

- sand_sim 의 네 행 (DINO-WM single, DINO-WM multi, PT-C single, PT-C multi) 을 seed 1 로 한 번 더 학습한다. data (학습 split, 시험 episode), recipe (3절), 측정 decoder (19.2, 34–35절), 평가 code (`run_ma_eval_v6.sh`, `ma_report_v4.py`) 는 seed 0 과 같다. 처음 weight 와 batch 차례만 seed 를 따른다. card 는 run 기록에만 적는다.
- water_sim 은 네 행을 seed 0 과 seed 1 로 한다. 아래 36.2 의 법을 같게 쓴다.

### 36.2 Reading two seeds

- 행의 값: seed 마다 4.1 의 R̄ (gate 를 넘은 seed 의 checkpoint 평균) 을 내고, 행의 값은 두 seed 의 평균이다. 구간은 4.3 의 짝 bootstrap 을 같은 뽑기로 모든 행, seed, checkpoint 에 쓰고, seed 평균을 뽑기마다 낸다.
- 표시 (4.3 의 문턱에 seed 조건을 더함, 기전 설계 60.2 와 같은 꼴):
  - "X 가 더 지킨다": D ≥ 0.10, 아래 끝 > 0, X 의 두 seed 값 가운데 작은 것이 Y 의 두 seed 값 가운데 큰 것보다 크다.
  - "X 가 덜 지킨다": D ≤ −0.10, 위 끝 < 0, X 의 큰 seed 값이 Y 의 작은 seed 값보다 작다.
  - "다르지 않다": \|D\| < 0.05 이고 구간이 −0.10 … +0.10 안이며, seed 마다의 차 (같은 seed 번호끼리) 가 모두 \|·\| < 0.10.
  - 그 밖은 가르지 못함. seed 사이에 쪽이 갈리면 seed 조건이 "가르지 못함" 으로 거른다.
- 판정 (4.4 의 표를 이 표시로 읽음): H-width 와 H-model 은 두 seed 의 표시로 다시 낸다. 문장에 "(두 seed)" 를 붙인다. seed 0 의 판정 (result 1절) 은 지우지 않고, 두 seed 의 판정을 새 절로 나란히 적는다.
- gate 는 seed 마다 4.2 대로 본다. 한 행의 seed 1 이 gate 를 넘지 못하면 그 행의 값은 seed 0 하나이고, 그 행이 드는 판정은 seed 0 의 판정에 "(seed 1 은 gate)" 를 붙인다. seed 조건은 남은 seed 로 쓴다.
- 긴 창 (12.2) 의 표시와 G-long 도 같은 법이다 (G-long 은 seed 마다, 남은 seed 의 평균).
- 23절의 token 서술 값은 seed 마다와 평균을 적는다.

### 36.3 water_sim: spilled water off the table (Coder1 의 물음)

- 사실 (Coder1): a050 시험 episode 0 (276 frame) 에서 따르는 물 1,014 알갱이 가운데 16 (1.6 %) 이 frame 64–80 에 table 밖으로 떨어져 아래 면을 미끄러진다. 이 episode 에서는 떨어진 알갱이가 화면에 비치지 않아 판정 양 (화면 물 pixel 의 합) 에 들지 않는다.
- 정함: 그런 episode 를 data 에 남긴다. 까닭: 물리대로 생긴 넘침이고 모든 양에 같은 법이다. 빼면 episode 를 결과로 고르게 된다.
- 기록 (서술): 생성의 사전 확인에서 양마다 table 밖 알갱이 수와 그 가운데 화면에 비치는 수를 적는다. 시험 group 마다 화면에 비치는 table 밖 물의 pixel 이 그 group 의 화면 물 pixel 합의 1 % 를 넘으면, 그 양의 서술에 "table 밖 물이 화면에 보임 (비 <값>)" 을 붙인다. 판정은 낸다.
- 생성의 유효 검사를 "\|좌표\| ≥ 20 이면 버림" 에서 "NaN 이나 inf, 높이 y > 20, 또는 \|x\|·\|z\| ≥ 200 이면 버림" 으로 바꾼 것 (Lab 승인) 을 받는다. 학습 split 1,500 episode 는 옛 검사에서 버려진 적이 없어 바뀌지 않는다. 버린 episode 의 수를 양마다 적는다.

### 36.4 Predictions (Designer, seed 0 의 값을 본 뒤, Analyst 가 기록한다)

| # | Quantity | 예상 |
|---|---|---|
| 9 | sand_sim seed 1 의 네 행이 모두 gate 를 넘는다 | 80 % |
| 10 | sand_sim 두 seed 의 H-width (DINO-WM) 참 | 75 % |
| 11 | sand_sim 두 seed 의 H-width (PT-C) 참 | 75 % |
| 12 | sand_sim 두 seed 의 H-model 참 | 15 % |

## 37 water_sim: which V-decode file, and the water decoder (2026-12-09T02:56:06 UTC, Coder1 과 Coder2 의 사실 (Lab 이 전함), Lab 의 결정, water_sim 의 값 전)

1–36절의 판정, 문턱, 읽기 규칙은 바뀌지 않는다. 35절은 sand_sim 의 V-decode file 을 정한 절이다. water_sim 의 file 을 이 절로 정한다.

- 사실 (Coder1, Coder2):
  - water_sim 의 측정 decoder 는 sand_sim 의 통과한 decoder code 를 water 경로로 부른다.
  - 물 pixel 은 (B − R > 40) 이고 (B − G > 5) 인 pixel 이다.
  - water 의 V-decode 는 `ma_eval_v2` 의 encdec 단계가 34절의 문턱 (frame 마다 \|차\| ≤ 10 pixel, 칸의 pixel 합의 상대 차 ≤ 1e-3) 으로 `water/decoder/vdecode.json` 에 쓴다. water 에는 `vdecode_v2.json` 이 없다.
- 정함: water_sim 의 V-decode 는 `water/decoder/vdecode.json` 의 passed 와 utc 다. 34절의 문턱은 water 에도 같다. water_sim 은 마감 뒤 (14.2, 36.0) 라 23절의 03:00Z 는 쓰지 않는다. decoder 의 끝은 max(학습 끝, 이 file 의 utc) 로 run 기록에 적는다.
- 노출: Designer 는 water_sim 의 값을 보지 않았다.

## 38 Teacher forcing on sand_sim (PT-C-TF) (2026-12-09T03:02:19 UTC, 사용자의 말 (Lab 이 전함), Lab 의 부탁, 새 run 의 값 전)

1–37절의 판정, 문턱, 읽기 규칙은 바뀌지 않는다. 이 절은 행 둘과 판정 셋을 더한다.

### 38.0 Exposure and why

- 사용자의 말 (Lab 이 전함): (사용자 요청).
- Designer 는 이 절을 쓰기 전에 아래 값을 보았다.
  - sand_sim seed 0 (result 1–2절): 2.0 배 W1 의 R̄ 은 PT-C multi 0.908, PT-C single 0.656, DINO-WM multi 0.840, single 0.540.
  - cloth 의 teacher forcing:
    - recipe split 의 R-TF 는 PT-C 보다 덜 옮겼고, 영상에서 범위 안 1.00 배에서도 step 8 부터 모양을 잃고 실제보다 덜 움직였다.
    - 기전 설계의 R1 (세 seed) 은 4.2 배에서 C 와 가르지 못함이었다 (D −0.086). 범위 안에서 천을 1.01–1.06 배 크게 그렸다 (b 양수).
    - 긴 rollout 에서는 R1 의 세 seed 모두 W2 의 G-long 을 넘지 못했다.
- PT-C-TF 의 값은 아무도 보지 않았다.

### 38.1 Rows

| 행 | 학습 data | 학습 방식 | seed | 짝 |
|---|---|---|---|---|
| PT-C-TF multi | 0.75, 1.0, 1.5 (PT-C multi 와 같은 split) | teacher forcing | 0 | PT-C multi seed 0 |
| PT-C-TF single | 1.0 (PT-C single 과 같은 split) | teacher forcing | 0 | PT-C single seed 0 |

- network, 입력 ((q, p)), 표준화 통계, step 수, batch, lr, checkpoint 다섯은 같은 학습 양의 PT-C 행과 같다 (3절).
- 바뀌는 칸은 학습 방식 하나다: frame k = 4–10 마다 실제 frame 의 (q, p) (p 는 실제 frame k − 4 … k − 1 의 causal SG) 를 넣어 frame k 의 (q, p) 를 맞춘다. 항과 무게는 PT-C 와 같다 (recipe split 2절의 R-TF, 기전 설계 27절의 R1 과 같은 법).
- 처음 weight 와 batch 차례는 같은 학습 양의 PT-C seed 0 과 bit 같다 (V-pair-TF).
- 평가는 PT-C 와 같다. 실제 frame 0–3 뒤 자기 출력으로 rollout 하고, 같은 측정 decoder, 같은 평가 code, 같은 시험 episode 를 쓴다. teacher forcing 은 학습에만 쓴다.

### 38.2 Gate and checks

- gate: 4.2 대로 (G1–G3, 행이 학습한 양마다, checkpoint 다섯 가운데 넷). 33절의 순서와 27–31절의 0 과 도구 규칙도 같다. 넘지 못한 행은 "읽지 않음 (<행> 의 gate)" 이다.
- V-frame (기전 설계 32–33절) 은 쓰지 않는다. 까닭: V-frame 은 천이 한 장인지 (조각남, 번짐) 를 보는 확인이다. 모래는 처음부터 알갱이로 흩어진 꼴이라 조각의 수로 넘음과 넘지 못함을 가를 수 없다. 모래에서 같은 위험 (범위 안에서 그림이 실제와 다름) 은 G2 (양 오차 e) 와 아래 38.3 의 b 와 움직임 비가 맡는다.
- V-pair-TF: PT-C-TF 의 config 가 같은 학습 양의 PT-C seed 0 과 학습 방식 칸 하나만 다르다. 첫 batch 의 첫 step 의 loss 항이 같은 weight 의 PT-C 의 첫 step 항과 bit 같다 (Engineer).

### 38.3 Two caveats measured alongside (서술, 판정 문장에 붙음)

- 범위 안 치우침 b (기전 설계 60.4 와 같은 양): 행이 학습한 양마다, 창마다 b_a(W) = 창 안 k 의 평균 ln(P_roll(a, k) ÷ P_EncDec(a, k)) (부호 있음, 양수면 크게 그림). PT-C-TF, PT-C, DINO-WM 의 seed 0 행 모두에 적는다.
  - 까닭: 모든 양을 같은 배로 크게 그리면 R̄ 의 분자가 그 배만큼 커져 R̄ 이 커진다 ("더 지킨다" 쪽).
  - 단서 줄: 견줌의 표시가 "TF 가 더 지킨다" 이고 그 창에서 PT-C-TF 의 b 가 학습 양 모두에서 양수이며 짝 PT-C 의 b 보다 크면, "범위 안에서 크게 그리는 치우침과 가르지 않음" 을 붙인다.
- 움직임 비 (cloth 의 "덜 움직여 크기가 남는다" 에 맞섬):
  - 정의: 창마다, 양마다 m(W) = Σ_k ‖ẑ_k − ẑ_{k−1}‖² ÷ Σ_k ‖z_k − z_{k−1}‖². ẑ 는 rollout 의 예측 token, z 는 실제 token 이고, 같은 DINOv2 공간 (표준화 전, 23절과 같은 공간) 에서 episode 에 걸쳐 더한다.
  - 1 이면 실제만큼 움직이고, 0 이면 frame 3 에 멈춘다.
  - 함께 적는 것: copy (frame 3 을 바꾸지 않음) 의 R̄ 과 e. 판의 밀기가 모래의 넓이를 조금만 바꾸면 copy 의 R̄ 도 1 에 가까울 수 있다.
  - 단서 줄: 견줌의 표시가 "TF 가 더 지킨다" 이고 PT-C-TF 의 m(W1) 이 2.0 배나 학습 양에서 0.5 아래이면, "덜 움직여 양이 남는 것과 가르지 않음" 을 붙인다.
- 두 단서가 판정을 막지는 않는다. 판정 문장에 붙는다.

### 38.4 Verdicts (2.0 배, W1, seed 하나, 예비)

| 판정 | 양 | 참 | 거짓 | 가르지 못함 |
|---|---|---|---|---|
| H-TF-sand (multi) | D = R̄_2.0(PT-C-TF multi) − R̄_2.0(PT-C multi) | TF 가 더 지킨다 | 다르지 않다, 또는 TF 가 덜 지킨다 | 그 밖 |
| H-TF-sand (single) | D = R̄_2.0(PT-C-TF single) − R̄_2.0(PT-C single) | 같음 | 같음 | 같음 |
| H-width-TF | D = R̄_2.0(PT-C-TF multi) − R̄_2.0(PT-C-TF single) | multi 가 더 지킨다 | 다르지 않다, 또는 multi 가 덜 지킨다 | 그 밖 |

- 표시는 4.3 의 표 (0.10, 0.05) 와 짝 bootstrap (같은 뽑기를 모든 행과 checkpoint 에) 이다.
- H-TF-sand 의 "참" 의 쪽은 cloth recipe split 의 결과 (teacher forcing 이 덜 옮김) 와 같은 쪽이다.
- 서술: 0.5, 1.25, 3.0 배와 W2, W3 (G-long 은 행마다), one step 의 R̄, 23절의 token 값, PT-C-TF 대 DINO-WM (같은 학습 양). 긴 창의 꼬리는 1.0 의 봉인 문장과 같은 꼴로 붙인다.
- 문장 (예): "sand_sim 에서 teacher forcing 으로 학습한 PT-C (양 셋) 는 rollout loss 로 학습한 PT-C (양 셋) 와 견주어 2 배 모래의 양을 <표시> (seed 하나, 예비)", 38.3 의 단서를 붙인다.
- seed 1 을 더하면 36.2 의 두 seed 법을 쓴다.

### 38.5 Predictions (Designer, 38.0 의 값을 본 뒤, Analyst 가 기록한다)

| # | Quantity | 예상 |
|---|---|---|
| 13 | PT-C-TF 의 두 행이 모두 gate 를 넘는다 | 60 % |
| 14 | H-TF-sand (multi) 참 | 15 % |
| 15 | H-TF-sand (single) 참 | 30 % |
| 16 | H-width-TF 참 | 75 % |
| 17 | "TF 가 더 지킨다" 가 나온 칸에 38.3 의 단서가 하나 이상 붙는다 | 70 % |

- 까닭: PT-C multi 의 2.0 배 R̄ 이 0.908 이라 더 지킬 여지가 작다. single 은 여지가 크다 (0.656). cloth 의 R1 은 범위 안에서 크게 그렸고 긴 창에서 범위 안을 맞추지 못했다.

### 38.6 Requests

- Coder0: PT-C-TF 의 trainer. sand PT-C 의 code 와 recipe split 의 R-TF code 를 고치지 않고 부르는 새 file 로 쓴다. 값 전에 알릴 것: parameter 수 (PT-C 와 같아야 함), bench.
- Coder1: 평가와 report 에 PT-C-TF 두 행, 38.4 의 견줌, 38.3 의 b, m(W), copy 의 R̄ 과 e 를 더한다. 통과한 file 은 고치지 않고 새 판으로 낸다.
- Engineer: V-pair-TF, 38.3 의 m 이 알려진 열 (멈춘 예측 0, 실제와 같은 예측 1) 에서 맞는지 시험.
- Hardware: card 와 차례.
- Analyst: 예측 13–17 의 기록, 봉인 script 에 38.3–38.4.

## 39 Movement ratio for the pair rows, and two readings of 38.3 (2026-12-09T03:04:04 UTC, Coder1 의 물음, 새 run 의 값 전)

1–38절의 판정, 문턱, 단서 줄은 바뀌지 않는다.

- 사실 (Coder1): m(W) 에는 예측 token 이 필요한데, sand seed 0 의 PT-C 와 DINO-WM 평가 file 에는 예측 token 이 없다.
- 정함: 짝인 PT-C multi 와 PT-C single (seed 0, checkpoint 다섯) 의 rollout 을 따로 한 번 더 돌려 m(W) 만 낸다 (서술). 판정 file (`runs/multi_amount/sand/eval`) 은 고치지 않고, 새 출력은 다른 folder 에 쓴다. 다시 돈 rollout 의 R̄ 이 판정 file 의 R̄ 과 같은지 (상대 1e-3) 를 함께 적는다. DINO-WM 의 두 행은 짝이 아니므로 하지 않는다.
- 까닭: TF 의 m 이 낮을 때 그것이 teacher forcing 의 꼴인지, PT-C 에도 있는 꼴인지 가르려면 짝의 m 이 필요하다.
- 38.3 의 읽기 둘 (Coder1 의 읽기를 받음):
  1. b 단서: 그 창에서 PT-C-TF 의 b 가 학습 양 모두에서 0 보다 크고, 학습 양 모두에서 짝 PT-C 의 b 보다 클 때 붙는다. W2, W3 의 서술 표시에는 그 창의 b 를 쓴다.
  2. 두 단서가 붙는 곳은 TF − PT-C 의 견줌 둘 (H-TF-sand multi, single 과 그 서술 칸) 뿐이고, H-width-TF 에는 붙지 않는다. m 단서의 판단은 38.3 의 글대로 PT-C-TF 의 m(W1) 로 본다 (2.0 배와 학습 양 가운데 하나라도 0.5 아래). W2, W3 의 m(W) 는 서술로 함께 적는다.

## 40 The scope of prediction 17 (2026-12-09T03:48:16 UTC, Engineer 의 물음, PT-C-TF 의 값 전)

- 1–39절의 판정, 문턱, 단서 줄은 바뀌지 않는다.
- 38.5 의 예측 17 ("TF 가 더 지킨다 가 나온 칸에 38.3 의 단서가 하나 이상 붙는다") 은 판정 칸 둘 (H-TF-sand multi 와 single 의 2.0 배 W1) 만 센다. 그 둘 가운데 "TF 가 더 지킨다" 인 칸이 없으면 예측 17 은 읽지 못함이다.
- 까닭: 예측의 까닭 (38.5) 은 2.0 배 판정을 두고 썼다. 서술 칸에도 39절의 2 대로 단서를 붙이지만 이 예측에는 세지 않는다.

## 41 Plate contact in the sand_sim test episodes (narrative caveat) (2026-12-09T06:13:34 UTC, 사용자의 말 (sand_acwm_match 30절), Lab 의 부탁, 접촉 값 전)

- 1–40절의 판정, 문턱은 바뀌지 않는다. sand_sim 의 판정 (result 1–2절) 은 이미 나왔다. 이 절은 판정 뒤에 정하는 서술의 단서 규칙이고, 접촉의 값은 아무도 보지 않았다.
- 양: sand_acwm_match 30.1 과 같은 법 (그 장면의 camera 와 판의 자세, 판 앞면 0.05 안의 모래, 접촉 frame 3 이상인 episode) 으로 sand_sim seed 0 의 시험 episode 에서 양마다 접촉 episode 비 E_c 와 접촉 frame 비 F_c 를 W1 (k 1–9 의 model frame 에 해당하는 원본 frame) 에서 낸다. 생성기가 적은 V-push 의 셈 (판에 닿은 알갱이) 도 함께 적는다.
- 단서 규칙: 1.0 배나 2.0 배의 W1 에서 E_c 가 0.80 아래이면, result 의 H-width 와 H-model 문장에 "판이 모래에 닿지 않는 시험 episode 가 <1 − E_c> 이고, 그런 episode 는 copy 로도 양이 지켜진다" 를 붙인다. 서술로 접촉 episode 와 아닌 episode 의 R̄ 을 따로 적는다.
- 0.80 은 V-push (5절, push 의 80 % 이상이 알갱이에 닿음) 와 같은 크기다.
- 이 단서가 판정 (H-width 참, H-model 가르지 못함) 을 바꾸지는 않는다. 결과는 result 의 새 절로 쓴다.

## 42 Connecting sand_sim PT-C-TF (38–40절) to the PT-C vs R-TF replacement decision (2026-12-09T10:23:33 UTC, 사용자의 말 (Paper 와 Lab 을 거쳐), Lab 의 부탁, PT-C-TF 의 값 전)

1–41절의 판정 (`H-width`, `H-model`, `H-TF-sand`, `H-width-TF`), 문턱, 단서 규칙, 예측 1–17 은 바뀌지 않는다. 새 GPU run 은 없다. 이 절은 이미 진행 중인 `sand_sim` `PT-C-TF` (multi s0, single s0, 38–40절) 의 출력을 "우리 model 을 PT-C 에서 R-TF 로 바꿀지" 관점으로 읽는 값 전 규칙과 긴 창 (W2, W3) 치우침·안정성 연결 규칙을 더한다.

### 42.0 Why, and exposure

- 사용자의 말 (Paper 와 Lab 을 거쳐, 2026-12-09): `(사용자 요청)` (높은 우선순위).
- 38–40절이 이미 갖춘 것: `PT-C-TF multi/single` (seed 0) 대 짝 `PT-C` 의 2.0 배 W1 `R̄` 견줌 (`H-TF-sand`), 범위 안 크기 치우침 `b_a(W)` (W1·W2·W3, 모든 행), 움직임 비율 `m(W)` (W1·W2·W3, `PT-C-TF` 와 짝 `PT-C`) 및 copy `R̄`, 긴 창 W2·W3 의 `G-long` (`1.0` 배 `|b(W)| ≤ 0.20`).
- 보완할 지점 (값 전):
  1. 38.4절의 `H-TF-sand` 는 "TF 가 PT-C 보다 더 지킨다" 를 묻는 판정이라 `"다르지 않다"` 가 거짓으로 분류된다. 교체 여부 ("R-TF 가 PT-C 만큼 버티는가") 에서는 `"다르지 않다"` 가 유지에 해당하므로, 교체 유지 읽기 (`H-TF-hold-sand`) 를 값 전에 따로 정한다.
  2. cloth 긴 rollout 에서 R1 이 W1 은 넘기고 W2 에서 세 seed 모두 `G-long` 에 실패한 점과 연결해, `sand_sim` 에서도 W1 유지 판정 옆에 W2·W3 의 `G-long` 통과 여부와 `b_a(W)`, `m(W)` 를 반드시 붙이는 규칙을 값 전에 잠근다.
- 노출: `PT-C-TF` 의 값은 아직 아무도 보지 않았다.

### 42.1 Pre-value replacement reading (`H-TF-hold-sand`) and W2/W3 stability attachment

- 대상: 38.4절과 같은 `2.0` 배 W1 의 `D = R̄_2.0(PT-C-TF) − R̄_2.0(PT-C)` (multi 와 single 각각, 4.3절 표시와 같은 뽑기).
- `H-TF-hold-sand` (multi, single 각각, seed 하나, 예비):
  - 참 (W1 유지): 표시가 "TF 가 더 지킨다" 또는 "다르지 않다".
  - 거짓 (W1 못 미침): 표시가 "TF 가 덜 지킨다" (gate 실패 시 `"읽지 않음 (PT-C-TF 의 gate)"`).
  - 가르지 못함: 그 밖.
- 긴 창 W2·W3 안정성 및 치우침 연결 (값 전, 문장에 필수 부착):
  - `H-TF-hold-sand` 와 `H-TF-sand` 의 판정 문장 옆에, `PT-C-TF` 와 짝 `PT-C` 의 학습 양 `b_a(W1, W2, W3)` (부호 있음, `exp(b)` 배), `m(W1, W2, W3)`, 그리고 1.0 배 `G-long` (W2, W3 통과 여부) 를 나란히 적는다.
  - `PT-C-TF` 가 W1 에서 `H-TF-hold-sand` 참이지만 W2 의 `G-long` (`1.0` 배 `|b(W2)| ≤ 0.20`) 을 넘지 못하고 짝 `PT-C` 는 W2 의 `G-long` 을 넘으면, 문장에 `"짧은 창 W1 은 유지했으나 긴 창 W2 에서 범위 안 gate (G-long) 를 넘지 못해 교체 시 긴 rollout 안정성 손실이 확인됨"` 을 붙인다.
  - 38.3절과 39절의 치우침 (`b`) 및 덜 움직임 (`m`) 단서 규칙은 바꾸지 않고 적용한다.
- 38.4절의 서술 칸 (`PT-C-TF 대 DINO-WM` 같은 학습 양, 3.0 배, 0.5 배, W2·W3) 과 41절의 접촉 단서 (모든 양 `E_c = 1.000`, result 3–4절) 도 같은 표에 연결해 읽는다.

### 42.2 Prediction added (Designer, 42.0 을 본 뒤, Analyst 가 기록; 13–17 다음 번호 18)

| # | Quantity | 예상 |
|---|---|---|
| 18 | `PT-C-TF multi` 가 W2 의 `G-long` (1.0 배 `|b(W2)| ≤ 0.20`) 을 넘지 못한다 | 60 % |

- Designer 의 까닭: cloth 긴 rollout 에서 R1 세 seed 모두 10–25 step (W2) 에서 `|b|` 가 0.226–0.337 로 커져 `G-long` 을 넘지 못했다. `sand_sim` W2 에서도 teacher forcing 의 누적 치우침이 같은 방향으로 나타날 가능성이 높다.
- 구현: 38–40절의 평가·봉인 읽기 (`ma_read_tf_v1`) 가 이미 계산하는 `R̄`, 표시, `G-long`, `b_a(W)`, `m(W)` 만 쓰므로 새 학습·평가 run 이 필요 없고, Analyst 의 봉인 읽기 출력에 `H-TF-hold-sand` 와 W2 안정성 문구, 예측 18 만 추가하면 된다.

## 43 PT-C-TF multi seed 1 (2026-12-09T19:54:31 UTC, Lab 의 물음 (비는 GPU 1), PT-C-TF multi 의 값 전)

1–42절의 판정, 문턱, 단서 줄, 예측은 바뀌지 않는다. 38.4 의 "seed 1 을 더하면 36.2 의 두 seed 법을 쓴다" 에서 정하지 않은 행의 조건을 정한다.

- 노출: Designer 는 sand_sim 두 seed 의 판정 (result 5–6절) 과 PT-C-TF single seed 0 의 판정 (result 7–8절) 을 보았다. PT-C-TF multi 의 값은 아무도 보지 않았다.
- 행: PT-C-TF multi seed 1. 짝은 PT-C multi seed 1 (36.1, 학습과 평가가 이미 끝난 행) 이다.
- 같은 것: 학습 split, recipe, 측정 decoder, 평가 code 는 PT-C-TF multi seed 0 (38.1) 과 같다. 바뀌는 칸은 seed 하나다.
- V-pair-TF (38.2) 는 seed 1 끼리 본다. config 가 PT-C multi seed 1 과 학습 방식 칸 하나만 다르고, 처음 weight 와 batch 차례가 PT-C multi seed 1 과 bit 같으며, 첫 step 의 loss 항이 같은 weight 의 PT-C 첫 step 항과 bit 같다.
- card: 다른 GPU 종류를 써도 된다 (6절의 "card 는 run 기록에만", 다른 dataset 설계 14, 20절). card 는 run 기록에 적는다.
- 읽기 (36.2):
  - H-TF-sand (multi) 와 H-TF-hold-sand (multi) 를 두 seed 의 표시로 다시 내고, 문장에 "(두 seed)" 를 붙인다. seed 0 의 판정은 지우지 않고 새 절로 나란히 적는다.
  - 두 seed 의 표시에는 seed 조건이 더해진다. "TF 가 더 지킨다" 와 "TF 가 덜 지킨다" 는 두 seed 의 값이 겹치지 않아야 하고, "다르지 않다" 는 seed 마다의 차가 모두 0.10 안이어야 한다.
  - gate 는 seed 마다 본다. seed 1 이 gate 를 넘지 못하면 seed 0 의 판정에 "(seed 1 은 gate)" 를 붙인다.
  - 42.1 의 W2 G-long 줄은 seed 마다 보고, 두 seed 가 갈리면 둘 다 적는다.
  - 38.3 의 단서 줄은 두 seed 의 표시에도 같은 조건으로 붙는다 (b 와 m 은 seed 마다와 평균).
- 예측 13–18 은 seed 0 으로 읽는다. seed 1 로 다시 읽지 않는다.
- H-width-TF (38.4) 는 PT-C-TF single seed 1 이 없으므로 seed 0 하나로 남는다.
- 차례: PT-C-TF multi seed 0 의 판정이 먼저 나와도 되고 나중에 나와도 된다. 두 seed 의 절은 두 seed 가 모두 평가된 뒤에 쓴다.

## 44 Two readings of 43 and 36.2 (2026-12-09T20:01:37 UTC, Coder1 의 물음, PT-C-TF multi 의 값 전)

1–43절의 판정, 문턱, 단서 줄, 예측은 바뀌지 않는다. 43절과 36.2 의 글 두 곳을 이렇게 읽는다. Coder1 이 물은 기본값과 같다.

- 두 seed 의 표시에 붙는 38.3 의 단서 줄 (b 가 양수이고 PT-C 의 b 보다 큼, m(W1) < 0.5) 은 seed 평균의 b 와 m 으로 본다. 평균은 행의 값에 든 seed (gate 를 넘은 seed) 로 낸다. 표시가 seed 평균의 값에서 나오므로 단서도 같은 값으로 본다. 기전 설계의 결과 27절 (Δu_bias_int 는 S 의 b 평균) 과 같은 법이다. seed 마다의 b, m 과 seed 마다 조건을 넘는지는 서술로 함께 적는다.
- 36.2 에서 한 행의 seed 1 만 gate 를 넘지 못한 경우: 그 행의 값은 gate 를 넘은 seed (seed 0) 하나이고, 다른 행은 두 seed 의 평균이다. D 는 두 값의 차다. seed 조건은 행마다 남은 seed 로 보고, 같은 seed 번호끼리의 차는 두 행 모두에 있는 seed 로만 본다. 판정 문장에는 "(두 seed)" 대신 "(seed 1 은 gate)" 를 붙인다. 두 행을 모두 seed 0 으로 줄이지 않는다.
- 까닭: 36.2 의 "그 행의 값은 seed 0 하나", "seed 조건은 남은 seed 로 쓴다" 는 이 법을 뜻했다. 같은 절의 "seed 0 의 판정에 … 붙인다" 는 Designer 가 느슨하게 썼다. sand_sim 두 seed 의 통과한 보고 (`ma_report_seeds.py`) 도 이 법이다.

## Record

- 2026-12-08T15:27:53 UTC: 이 file 을 만들었다 (sand_sim, water_sim 의 양 셋 학습, H-width, H-model. 사용자의 말과 Lab 의 부탁, Coder0 과 Coder1 의 사실, 새 run 의 값 전).
- 2026-12-08T15:31:19 UTC: 10절을 더했다 (PyFleX 예제의 장면: sand_sim 은 GranularManip, water_sim 은 FluidManip_wKuka. issue #13 의 card 를 뺌, host. 논문 탐색의 사실과 Lab 의 부탁, 새 run 의 값 전). 1–9절의 판정, 문턱, 양, 행은 바뀌지 않았다. 앞 판은 sha256 `fc2100eacaae0dca` 다.
- 2026-12-08T15:32:29 UTC: 11절을 더했다 (sand_sim 의 모든 양을 같은 간격의 입자 격자로, tools/pyflex_sand, V-settle, 한계 4 를 바꿔 읽음. Coder0 의 사실, 새 run 의 값 전). 1–10절의 판정, 문턱, 양, 행은 바뀌지 않았다. 앞 판은 sha256 `a7fe2bb5bd92d9e9` 다.
- 2026-12-08T15:34:37 UTC: 12절을 더했다 (시험 episode 를 276 frame 으로 길게, 창 W1–W3 의 서술과 u(k), G-long. sand_sim 의 action (frame 마다 약 0.08, 밀기 세 번, 10.2 의 ±0.01 을 고침), 처음 모양, mask, V-mask 고침. water_sim 의 층 수, 점 렌더링, 시간. 사용자의 말 (Lab 이 전함), Coder0 과 Coder1 의 사실, 새 run 의 값 전). 1–11절의 판정, 문턱, 양, 행은 바뀌지 않았다. 앞 판은 sha256 `74a1783199565231` 다.
- 2026-12-08T15:45:40 UTC: 13절을 더했다 (water_sim 의 Kuka smoke: 수면 렌더링 (V-mask 조건), 회전축 H/4, frame 당 step 넷, 목표 각 110°, action 3 차원, 276 frame 의 법, 배경 검정. Coder1 의 사실, 새 run 의 값 전). 1–12절의 판정, 문턱, 양, 행은 바뀌지 않았다. 앞 판은 sha256 `ea9f1781d6e711e9` 다.
- 2026-12-08T15:48:12 UTC: 14절을 더했다 (sand_sim 의 처음 모양을 낮은 판 격자로, 시작 반지름 2.3. 새 마감 (06:00Z, run 04:00Z) 안의 S 판 계획: 생성 host5, 학습 넷을 네 card 에서, 측정 decoder 의 대안, 줄이는 차례. Coder0 의 사실, 사용자의 말과 Lab 의 결정, 새 run 의 값 전). 1–13절의 판정, 문턱, 행은 바뀌지 않았다. 앞 판은 sha256 `2030ce1aa9a0d366` 다.
- 2026-12-08T15:53:54 UTC: 15절을 더했다 (판 속도는 code 대로 (평균 이동과 path 길이가 ACWM 과 맞음, 12.3 의 0.08 을 고침), sand_sim 의 dim 일곱과 먼 양 3.0, water_sim 의 회전축 H/8 과 각도 잡음, 한계 10, 학습 card. Engineer, Coder0, Coder1 의 사실과 Lab 의 결정, 새 run 의 값 전). 1–14절의 판정, 문턱, 양, 행은 바뀌지 않았다. 앞 판은 sha256 `6cabc610b51bf614` 다.
- 2026-12-08T16:01:19 UTC: 16절을 더했다 (water_sim: V-pour 의 새는 물은 frame 64 에 가라앉은 것으로, 카메라 x −0.5 와 컵 윤곽 안의 mask, 수면 렌더링으로 다시 calibration. Coder1 의 calibration, 새 run 의 값 전). 1–15절의 판정, 문턱, 양, 행은 바뀌지 않았다. 앞 판은 sha256 `5bf21ba773d4c787` 다.
- 2026-12-08T16:01:46 UTC: 17절을 더했다 (water_sim 의 공중과 흘린 물의 높이 기준 y = 1.92, V-pour 의 판단을 episode 의 90 % 꼴로 정함. Coder1 의 알림과 Engineer 의 물음, 새 run 의 값 전). 1–16절의 판정, 문턱은 바뀌지 않았다. 앞 판은 sha256 `a148c54429af9c92` 다.
- 2026-12-08T16:12:03 UTC: 18절을 더했다 (sand_sim smoke20 통과, 화면 끝에 닿은 모래의 비를 창마다 적고 0.50 을 넘으면 서술 단서. Coder0 의 알림, 새 run 의 값 전). 1–17절의 판정, 문턱은 바뀌지 않았다. 앞 판은 sha256 `f1e1c4df4ac2b4e6` 다.
- 2026-12-08T16:13:10 UTC: 19절을 더했다 (sand_sim 의 판 격자에 jitter ±20 % radius 와 V-collapse 를 넘는 settle, 시작 반지름의 규칙, V-collapse (이동의 중앙값과 눈 확인), 새 smoke 에서 V 를 다시 봄. 측정 decoder 하나 (decoder split 일곱 양, lc6p_decoder 의 설정). Engineer 의 V, Lab 의 짚음, Coder2 의 물음, 새 run 의 값 전). 1–18절의 판정, 문턱, 양, 행은 바뀌지 않았다. 앞 판은 sha256 `1b65749cfea41036` 다.
- 2026-12-08T16:13:40 UTC: 20절을 더했다 (격자를 radius 2 배 위에서 떨어뜨림, V-collapse 의 셋째 줄: 칸 0.15 의 이웃 높이 차 99 % 값 < 0.225. Lab 의 제안, 새 run 의 값 전). 1–19절의 판정, 문턱, 양, 행은 바뀌지 않았다. 앞 판은 sha256 `14445fd32e3417e9` 다.
- 2026-12-08T16:14:07 UTC: 21절을 더했다 (V-collapse (1), (3) 은 episode 마다, 모든 episode 가 넘어야. Engineer 의 물음, 새 run 의 값 전). 1–20절의 판정, 문턱은 바뀌지 않았다. 앞 판은 sha256 `edb5f2db3b944714` 다.
- 2026-12-08T16:14:48 UTC: 22절을 더했다 (water_sim: 흘림은 문턱을 두고 생성을 고침 (기울기 빠르기 0.8°, 그다음 컵 자리), V-mask 를 판정 양 (화면 합, 양 사이 상관) 과 받는 상자로 읽음, 붓는 컵은 서술. Engineer 의 V, 새 run 의 값 전). 1–21절의 판정, 문턱, 양, 행은 바뀌지 않았다. 앞 판은 sha256 `77e8ee7116b6f1cc` 다.
- 2026-12-08T16:17:33 UTC: 23절을 더했다 (DINO-WM 에 decoder 가 없어 14.2 의 대안을 뺌, 03:00Z 까지 측정 decoder 가 없으면 sand 판정 없음 (마감), decoder 없는 서술 양 셋 (E1, token retention, token 오차). Coder1 의 사실과 Lab 의 결정, 새 run 의 값 전). 1–22절의 판정, 문턱, 양, 행은 바뀌지 않았다. 앞 판은 sha256 `e8eb9103fdf01b4b` 다.
- 2026-12-08T16:29:19 UTC: 24절을 더했다 (water_sim calib_v3: 붓기가 늦어 줄 1 이 0.5, 1.0 배에서 넘지 못함, 22절 2 단계 대신 고침 차례를 시작 frame 4–10 → 상한 1.0° 와 4–10 → 상한 1.0° 와 8–14 로. Coder1 과 Engineer 의 사실, 새 run 의 값 전). 1–23절의 판정, 문턱, 양, 행은 바뀌지 않았다. 앞 판은 sha256 `43c66f292a48e34e` 다.
- 2026-12-08T16:34:52 UTC: 25절을 더했다 (water_sim calib_v4: 0.5 배 줄 2 를 새 40 episode 와 합친 60 으로 한 번 판단, 넘지 못하면 시작 frame 5–11, 그다음 24절 2 단계. Coder1 의 사실, 새 run 의 값 전). 1–24절의 판정, 문턱, 양, 행은 바뀌지 않았다. 앞 판은 sha256 `03ca87038ddf26ea` 다.
- 2026-12-08T16:42:13 UTC: 26절을 더했다 (10.4 의 생성은 CPU 를 고침: FleX 는 GPU, water 생성은 마감 일이 없는 첫 빈 card 나 마감 뒤. water_sim 긴 시험의 action 통계와 x 끝 단서. Coder1 의 사실, Lab 의 결정, 새 run 의 값 전). 1–25절의 판정, 문턱, 양, 행은 바뀌지 않았다. 앞 판은 sha256 `1d0864b62344d348` 다.
- 2026-12-08T17:50:24 UTC: 27절을 더했다 (P 가 0 인 step: P_roll 0 은 무한 오차로 G2 실패와 e 표의 ∞, P_EncDec 0 은 도구로 모든 행에서 뺌과 넷 아래면 읽지 않음 (도구). Coder1 의 물음, sand_sim 의 값 전). 1–26절의 판정, 문턱은 바뀌지 않았다. 앞 판은 sha256 `43e36c838674e793` 다.
- 2026-12-08T17:53:06 UTC: 28절을 더했다 (G1 도 도구 step 을 빼고, 남은 G1 이 밖이면 읽지 않음 (도구, G1). Coder1 의 읽기 다섯을 받음. Coder1 의 물음, sand_sim 의 값 전). 1–27절의 판정, 문턱은 바뀌지 않았다. 앞 판은 sha256 `666a8a5723fde05a` 다.
- 2026-12-08T17:53:52 UTC: 29절을 더했다 (G1 은 도구의 확인으로 늘 쓰고 학습 양에만, 시험 양은 V-read. Coder1 의 물음, sand_sim 의 값 전). 1–28절의 판정, 문턱은 바뀌지 않았다. 앞 판은 sha256 `a8b8b8dee41c2672` 다.
- 2026-12-08T17:54:26 UTC: 30절을 더했다 (∞ 칸의 n 은 어느 checkpoint 라도 모래가 사라진 step 수 / 창의 step 수, 합한 수는 쓰지 않음. Engineer 의 물음, sand_sim 의 값 전). 1–29절의 판정, 문턱은 바뀌지 않았다. 앞 판은 sha256 `779be00323858025` 다.
- 2026-12-08T17:55:30 UTC: 31절을 더했다 (한 행의 학습 양이 다른 행의 시험 양일 때 G1 은 행의 역할로: 학습 행은 읽지 않음 (도구), 시험 행은 V-read. Coder1 의 물음, sand_sim 의 값 전). 1–30절의 판정, 문턱은 바뀌지 않았다. 앞 판은 sha256 `3775d1c9a8bf679d` 다.
- 2026-12-08T17:56:57 UTC: 32절을 더했다 (1–31절로 읽기 규칙을 굳힘, Engineer 가 찾은 결함만 예외. Lab 의 결정, sand_sim 의 값 전). 1–31절의 판정, 문턱은 바뀌지 않았다. 앞 판은 sha256 `8d89a495a1acd9ff` 다.
- 2026-12-08T17:58:39 UTC: 33절을 더했다 (도구 양과 gate 실패가 한 행에 함께 있을 때 gate 가 먼저: 도구 양을 뺀 학습 양의 G2, G3 로 gate 수를 봄. Engineer 가 찾은 결함, sand_sim 의 값 전). 1–32절의 판정, 문턱은 바뀌지 않았다. 앞 판은 sha256 `4ec5b56dac50fd02` 다.
- 2026-12-09T01:56:13 UTC: 34절을 더했다 (V-decode 의 bit 같음을 frame 마다 10 pixel 이하와 칸의 합의 상대 차 1e-3 이하로 바꿈, Engineer 의 확인에만 씀. Engineer 가 찾은 결함 (32절의 예외), Lab 의 결정, sand_sim 의 판정 값 전). 1–33절의 판정, 문턱, 읽기 규칙은 바뀌지 않았다. 앞 판은 sha256 `29716eec00deaf64` 다.
- 2026-12-09T01:58:36 UTC: 35절을 더했다 (34절의 V-decode 는 decoder/vdecode_v2.json 의 passed 와 utc, decoder 의 끝은 max(학습 끝, v2 utc), 03:00Z 는 바뀌지 않음, 첫 vdecode.json 은 서술. Lab 의 결정, sand_sim 의 판정 값 전). 1–34절의 판정, 문턱, 읽기 규칙은 바뀌지 않았다. 앞 판은 sha256 `1e1b8a6a9b49776f` 다.
- 2026-12-09T02:47:27 UTC: 36절을 더했다 (sand 네 행의 seed 1, 두 seed 의 읽기 (seed 평균, 4.3 의 문턱과 seed 조건), seed 마다 gate, water 도 같은 법, table 밖으로 떨어진 물의 episode 는 남김, 유효 검사의 바뀜을 받음, 예측 9–12. 사용자의 말, Lab 의 부탁, Coder1 의 물음, seed 1 의 값 전). 1–35절의 판정 문턱과 읽기 규칙은 바뀌지 않았다. 앞 판은 sha256 `920c31b663498a1f` 다.
- 2026-12-09T02:56:06 UTC: 37절을 더했다 (water 의 V-decode 는 water/decoder/vdecode.json 의 passed 와 utc, 34절 문턱, 03:00Z 는 쓰지 않음, water decoder 는 sand 의 통과한 code, 물 pixel 정의. Coder1, Coder2 의 사실, Lab 의 결정, water_sim 의 값 전). 1–36절의 판정, 문턱, 읽기 규칙은 바뀌지 않았다. 앞 판은 sha256 `993d2e2f787c3b4e` 다.
- 2026-12-09T03:02:19 UTC: 38절을 더했다 (sand PT-C-TF multi, single seed 0, 짝은 같은 학습 양의 PT-C seed 0, V-frame 은 쓰지 않고 범위 안 b 와 움직임 비 m 과 copy 의 R̄ 을 단서로, H-TF-sand 두 칸과 H-width-TF, 예측 13–17. 사용자의 말 (Lab 이 전함), Lab 의 부탁, 새 run 의 값 전). 1–37절의 판정, 문턱, 읽기 규칙은 바뀌지 않았다. 앞 판은 sha256 `98542218debe7a5a` 다.
- 2026-12-09T03:04:04 UTC: 39절을 더했다 (짝 PT-C 두 행의 m(W) 를 다른 folder 의 rollout 으로 서술만, 판정 file 은 고치지 않음, 38.3 의 b 와 m 단서의 읽기 둘을 받음. Coder1 의 물음, 새 run 의 값 전). 1–38절의 판정, 문턱, 단서 줄은 바뀌지 않았다. 앞 판은 sha256 `afe88015e7751484` 다.
- 2026-12-09T03:48:16 UTC: 40절을 더했다 (예측 17 은 판정 칸 둘 (H-TF-sand multi, single 의 2.0 배 W1) 만 셈. Engineer 의 물음, PT-C-TF 의 값 전). 1–39절의 판정, 문턱, 단서 줄은 바뀌지 않았다. 앞 판은 sha256 `df01ac099b7cbedc` 다.
- 2026-12-09T06:13:34 UTC: 30절을 더했다 (밀대 접촉: 원본과 같은 법으로 센 접촉 episode 비와 접촉 frame 비, C1-contact (같은 action 과 생성 action 에서 원본 이상), C2-contact (양 사이 0.10 안, 못 넘으면 시작 반지름을 양에 맞춤), 알갱이와 층을 다시 고름 (r 0.035/0.05, L 1/2, 마찰 셋, 차례: 시간, V-settle, 접촉, frame 0 과 zoom V-look, C1), 예측 9–11. 사용자의 말, Lab 의 결정, model 의 값 전). 1–29절의 판정 꼴, 판정 양, 문턱은 바뀌지 않았다. 앞 판은 sha256 `b017472113120d35` 다.
- 2026-12-09T10:23:33 UTC: 42절을 더했다 (진행 중인 sand_sim PT-C-TF 의 PT-C 대 R-TF 교체 관점 연결: H-TF-hold-sand, W1 유지 시에도 W2 G-long 실패·치우침 b·움직임 비 m 필수 부착 규칙, 예측 18; 새 run 없음. 사용자의 말과 Lab 의 부탁, PT-C-TF 값 전). 1–41절의 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `3558bde210fa36ca` 다.
- 2026-12-09T19:54:31 UTC: 43절을 더했다 (PT-C-TF multi seed 1: 짝 PT-C multi seed 1, V-pair-TF 를 seed 1 끼리, card 는 기록만, H-TF-sand (multi) 와 H-TF-hold-sand (multi) 를 36.2 의 두 seed 법으로 다시 냄, W2 G-long 은 seed 마다, 예측은 seed 0 으로만, H-width-TF 는 seed 0. Lab 의 물음, PT-C-TF multi 의 값 전). 1–42절의 판정, 문턱, 예측은 바뀌지 않았다. 앞 판은 sha256 `80d57ba074c412cd` 다.
- 2026-12-09T20:01:37 UTC: 44절을 더했다 (두 seed 표시의 38.3 단서는 seed 평균의 b, m 으로; 한 행의 seed 1 만 gate 실패면 그 행은 seed 0, 다른 행은 두 seed 평균, 판정에 (seed 1 은 gate). Coder1 의 물음, 기본값과 같음, PT-C-TF multi 의 값 전). 1–43절의 판정, 문턱, 예측은 바뀌지 않았다. 앞 판은 sha256 `028f595f9834f89c` 다.
