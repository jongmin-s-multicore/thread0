# sand_sim matched to the ACWM Push Sand scene: one amount against three amounts (design)

- 부탁: Lab 의 message (2026-12-09). 사용자의 말 (Paper 와 Lab 을 거쳐): (사용자 요청).
- 바탕: Coder0 의 조사 `results/sand_sim/acwm_match/survey.md` (sha256 `c6102b543eb91d6a`), 여러 양 설계 `../20261209_multi_amount/design.md` (39절까지, sha256 `df01ac099b7cbedc`). 이 설계는 여러 양 설계의 판정 꼴 (4.3, 4.4), gate (4.2), 두 seed 의 법 (36.2) 을 쓰고, 장면과 양의 정의만 새로 정한다.
- 지금까지의 sand_sim 결과 (여러 양 result 1–2절) 는 "ACWM 결과가 아님" 으로 남는다 (Paper 의 3장). 이 설계의 결과도 "ACWM 의 장면에 맞춘 이 lab 의 생성기" 의 결과다. ACWM 원본 test 의 칸 (6절) 만 원본 frame 을 쓴다.

## 0 Exposure

- Designer 는 이 설계를 쓰기 전에 아래 값을 보았다.
  - 여러 양 설계의 sand_sim seed 0 결과 (result 1–2절): 2.0 배 W1 의 R̄ 은 PT-C multi 0.908, single 0.656, DINO-WM multi 0.840, single 0.540. H-width 두 model 참, H-model 가르지 못함 (D +0.068).
  - ACWM 원본 Push Sand 의 다른 dataset 결과 (다른 dataset result 1–2절): ACWM 으로 학습한 PT-C seed 0 은 범위 안 gate 를 넘지 못했다 (G3 0.8007–0.8009, 1 / 5). 서술 값: rollout R̄ PT-C 0.383, DINO-WM 0.392.
  - Coder0 의 조사의 모든 칸 (장면, camera, action 법, 모래 넓이, 탁자 밖 모래의 비).
- 이 설계의 새 data 와 model 의 값은 아무도 보지 않았다.

## 1 Question and hypotheses

- 물음: 장면을 ACWM Push Sand 에 맞춘 모래 data 에서도, 학습 양을 셋으로 넓히면 범위 밖 모래 양을 덜 옮기는가. 양 셋으로 학습한 PT-C 가 DINO-WM 보다 덜 옮기는가.
- H-width-M (DINO-WM, PT-C 각각): multi 가 single 보다 범위 밖 양을 더 지킨다.
- H-model-M: multi 끼리 PT-C 가 DINO-WM 보다 더 지킨다.
- 판정 양은 2.0 배와 3.0 배 (사용자의 요청을 Lab 이 전함). 6절의 ACWM 원본 test 칸은 따로 판정한다.

## 2 Scene (survey.md 를 따름)

| 칸 | 정함 | 출처 |
|---|---|---|
| 탁자 | 한 변 6.0 의 정사각형 상자, 중심 원점, 윗면 y 0.5, 두께 0.5, 지면 평면 위. 색 RGB (226, 224, 225) | survey 1, 3.2절 |
| 판 | 폭 1.41, 높이 0.79, 아래 끝 y 0.5 (탁자 윗면), 두께 0.05 (어림하지 못한 칸이라 정함). 짙은 회색. 뒤 가운데에 붉은 막대 하나 (판에 수직, 길이 0.7) | survey 3.2절 |
| camera | 위치 (5.842, 8.675, −5.862), 방위 135.02°, 내림 −51.83°. 512 × 428 로 그려 가운데 304 줄을 잘라 512 × 304 | survey 3.1절 |
| 화면, 시간 | 512 × 304, 64 frame, 10 fps (frame 하나에 simulator 6 step) | survey 2절 |
| 모래 색 | 하늘색, 렌더된 pixel 의 중앙값이 RGB (77, 219, 253) 에 가깝도록 `g_colors[0]` 를 고쳐 다시 빌드 | survey 3.3, 4절 |
| 모래 mask | B − R > 60 (survey 의 규칙). Coder 가 smoke 에서 V-mask 로 정하고 값 전에 알린다 | survey 4절 |
| 처음 모래 | 탁자 중앙의 둥근 정사각형 판 격자, 변은 x, z 축에 나란함, 층은 아래 2.2 의 calibration 으로 정함. 가라앉힌 뒤 frame 0 | survey 3.3절 |
| 지면 | FleX 의 기본 체크무늬와 빛 | survey 4절 |

### 2.1 Actions (survey 2절의 법)

- 밀기 세 번. 한 번은 "그 자리에서 회전 → 직진" 이다.
- 시작: 원점에서 반지름 U(1.60, 2.00), 방위는 원 둘레에 고르게. 처음 판은 원점을 본다.
- 방향: 첫 방향 = 원점 쪽 방향 − macro 각도. 둘째, 셋째 = 앞 방향 − macro 각도. macro 각도는 U(−π/2, π/2), macro 거리는 U(0.80, 2.00). 판의 면은 밀기 방향에 수직이다.
- 속도: 직진 frame 당 0.118 (구간의 처음과 끝 frame 은 0.65 배), 회전 frame 당 4.55°. 64 frame 을 넘으면 마지막 밀기를 자른다.
- 판은 탁자 밖으로 나갈 수 있다 (원본의 33 % 와 같은 법). 시작 자리는 모든 양에 같은 법이고, 큰 양에서 판이 처음부터 모래 모서리에 닿는 일은 원본 (2.2 배) 에도 있다. 판과 겹친 알갱이 수를 episode 마다 적는다 (여러 양 설계의 시작 겹침과 같은 기록).
- V-action: 생성한 학습 episode 의 시작 반지름, macro 거리, 직진 속도의 중앙값, 탁자 밖 episode 의 비가 ACWM ind_train 의 값 (survey 2절) 과 10 % 안.

### 2.2 Grain size and layers: calibration against ACWM frames (값 전, model 과 상관없이)

- 알갱이 반지름 r 과 층 수 L 은 원본에서 읽지 못했다 (survey 3.4절). 아래 calibration 으로 정한다. model 의 값은 쓰지 않는다.
- 후보: r ∈ {0.075, 0.05, 0.035}. 후보마다 L 은 1.0 배 양의 frame 0 모래 pixel 이 ACWM ind_train 의 중앙값 (4,719) 의 10 % 안에 들도록 정한다.
- 시험: ACWM ind_train 에서 `default_rng(0)` 으로 고른 20 episode 의 action 을 바꾸지 않고 다시 써서 1.0 배로 생성한다 (ind_test 와 ood_test 는 쓰지 않음).
- 견주는 양 (episode 마다, 원본과 같은 법으로 센 모래 pixel):
  - C1: 끝 frame ÷ frame 0 의 모래 pixel 비. 원본 중앙값 1.23 (5–95 % 1.07–1.52).
  - C2: frame 12, 32, 63 의 모래 mask 의 IoU (원본 frame 과 우리 frame). 서술.
  - C3: 탁자 밖 모래 pixel 의 비 (survey 6절의 법). 원본 ind_train 은 5 % 넘는 episode 가 9.7 %.
- 고름: 생성 시간 규칙 (아래 8절) 을 넘는 후보는 뺀다. 남은 후보 가운데 C1 의 20 episode 중앙값이 1.23 에 가장 가까운 것을 고른다. 같은 거리 (0.02 안) 면 C2 의 평균이 큰 것, 그래도 같으면 r 이 큰 것 (빠름).
- 마찰과 응집은 sand gen v3 의 값을 바꾸지 않는다. C1 의 중앙값이 1.07–1.52 밖이면 Lab 에 알리고, 마찰 하나를 {v3 값, ×0.5, ×2} 에서 같은 법으로 고르는 둘째 calibration 을 한다 (그 뒤에는 바꾸지 않음).
- 고른 값, 세 양, 후보마다의 생성 시간을 run 기록과 result 의 앞 절에 적는다.

### 2.3 Scene match check (V-scene)

- V-cam: 판 중심 (action 의 x, 0.9, z) 을 우리 camera 로 투영한 pixel 과, 우리 렌더에서 찾은 판의 pixel 이 중앙값 2 pixel 안. 탁자 윗면의 네 모서리가 survey 3.1 의 투영과 3 pixel 안.
- V-look: calibration 의 20 episode 에서 frame 0, 32, 63 의 원본 | 우리 를 나란히 그린 그림을 Engineer 와 Analyst 가 따로 보고, 탁자, 판, 모래의 자리와 색이 같은 꼴인지 적는다 (서술, 판정을 막지 않음).
- V-amount (여러 양 설계와 같은 법): 양 a 의 frame 0 의 모래 넓이 (탁자 윗면 투영) 가 1.0 배의 a 배에서 5 % 안.
- V-cam 이나 V-amount 를 넘지 못하면 고친다 (생성 전).

## 3 Amounts

- 양 a 는 frame 0 의 모래 넓이 (탁자 윗면 위, 둥근 정사각형) 다. 1.0 배는 ACWM ind_train 의 중앙값 3.35 (한 변 약 1.9) 다. 층 수 L 은 모든 양에 같으므로 알갱이 수도 넓이에 비례한다 (원본의 "알갱이 두 배" 가 넓이 2.2 배였던 것과 같은 법, survey 3.3절).

| 칸 | 양 |
|---|---|
| 한 양 학습 (single) | 1.0 |
| 양 셋 학습 (multi) | 0.75, 1.0, 1.5 |
| 범위 안 시험 | 0.75, 1.0, 1.5 (gate), 1.25 (서술) |
| 범위 밖 시험 | 0.5 (서술), 2.0 (판정), 2.2 (ACWM ood 와 같은 넓이, 서술), 3.0 (판정) |

- 3.0 배는 한 변 약 3.3 이라 탁자 (한 변 6.0) 안에 놓인다. 시작 반지름 1.6–2.0 은 모래 모서리 (중심에서 약 2.3) 보다 안쪽이라 판이 모래 안에서 시작할 수 있다. 2.1 의 법대로 두고 겹침을 적는다.
- episode 수 (여러 양 설계의 S 판과 같음): 학습 single 900, multi 300 × 3. 시험 양마다 50. 측정 decoder split 은 양 여덟마다 150.

## 4 Amount with falling sand, and measurement

- 판정 양 (survey 6절의 A): 화면의 모든 모래 pixel (탁자 위와, 탁자 밖에서 화면에 보이는 것). 예측 token 은 측정 decoder (여러 양 설계 19.2 의 법, 이 설계의 decoder split 으로 새로 학습) 로 그린다. retention r_a(k), R̄_a, e_a, 작은 차의 규칙, 27–33절의 0 과 도구 규칙은 여러 양 설계와 같다.
- model frame: frameskip 5 로 13 개 (원본 frame 0, 5, …, 60). 실제 frame 0–3 뒤 step 4–12 를 rollout 한다. ACWM 의 Push Sand 평가 (다른 dataset 설계 4.1) 와 같은 꼴이다. 긴 창 (W2, W3) 은 없다.
- 서술로 함께 적는 양:
  - B: 탁자 윗면 다각형 안의 모래 pixel. C: 그 밖의 모래 pixel.
  - D: 생성기가 frame 마다 적는 알갱이 수 (탁자 위, 탁자 밖, 판 위). episode 마다 json 에 남긴다.
  - 가림: D 의 탁자 밖 알갱이 비와 C 의 pixel 비를 함께 적는다.
- 떨어지는 모래의 단서 (판정을 막지 않음): 시험 group 마다 끝 frame 에 D 의 탁자 밖 알갱이가 처음 수의 5 % 를 넘는 episode 의 비를 적는다. 2.0 배나 3.0 배나 1.0 배에서 그 비가 0.25 를 넘으면 그 양의 판정 문장에 "탁자 밖으로 떨어진 모래가 많은 episode 가 <비>" 를 붙인다.
- 까닭 (A 를 판정 양으로): 모래의 총량이 보존되는 양이라 retention 의 분자와 분모가 같은 규칙이다. 떨어진 모래를 빼는 B 는 양의 차와 떨어짐이 섞인다.

## 5 Rows, recipes, gate, verdicts (여러 양 설계와 같은 꼴)

- 행: DINO-WM single, DINO-WM multi, PT-C single, PT-C multi, seed 0. recipe 는 여러 양 설계 3절과 같다 (data 가 정하는 칸만: frameskip 5, action 의 차원과 정규화, 표준화 통계). action 은 frame 마다 판의 자세 (x, z, yaw) 의 차이다. Coder 가 ACWM 의 action 칸 (survey 2절) 과의 대응을 값 전에 알린다.
- gate: 여러 양 설계 4.2 (G1–G3, 행이 학습한 양마다, PT-C 다섯 가운데 넷, DINO-WM 둘 모두), 28–33절의 순서.
- 표시: 4.3 의 표 (0.10, 0.05), 같은 episode 의 짝 bootstrap (양마다 `default_rng(0)`, 10,000 번).
- 판정 (2.0 배와 3.0 배 따로):

| 판정 | 양 | 참 | 거짓 | 그 밖 |
|---|---|---|---|---|
| H-width-M (DINO-WM), a ∈ {2.0, 3.0} | R̄_a(multi) − R̄_a(single) | multi 가 더 지킨다 | 다르지 않다, 또는 multi 가 덜 지킨다 | 가르지 못함 |
| H-width-M (PT-C), a ∈ {2.0, 3.0} | 같은 꼴 | 같음 | 같음 | 같음 |
| H-model-M, a ∈ {2.0, 3.0} | R̄_a(PT-C multi) − R̄_a(DINO-WM multi) | PT-C 가 더 지킨다 | 다르지 않다, 또는 PT-C 가 덜 지킨다 | 가르지 못함 |

- 두 판정 양이 갈리면 (예: 2.0 배 참, 3.0 배 가르지 못함) 둘을 함께 적고 하나로 묶지 않는다.
- 서술: 0.5, 1.25, 2.2 배, one step 의 R̄, single 끼리, 23절의 token 값, 4절의 B, C, D.
- seed 1 을 더하면 36.2 의 두 seed 법을 쓴다.
- 문장 (예): "ACWM Push Sand 의 장면에 맞춘 sand_sim 에서 양 셋으로 학습한 DINO-WM 은 한 양으로 학습한 DINO-WM 보다 2 배 모래를 <표시> (seed 하나, 예비)". ACWM 의 결과로 쓰지 않는다.

## 6 Evaluating on the ACWM original tests

- 할 수 있다. 장면, camera, 화면 크기, 64 frame, frameskip 5, 모래 색을 맞추었으므로, 이 설계의 네 행을 ACWM 원본 ind_test (100, 양 하나) 와 ood_test (100, 넓이 2.2 배) 의 frame 과 action 으로 곧 평가할 수 있다. action 은 원본 metadata 의 판 자세를 5 절과 같은 법으로 바꾼다.
- 도구: 다른 dataset 설계 4.1 의 Push Sand 평가와 같은 도구 (ACWM 의 DINO-WM `train_sand_h1f5` 의 decoder, 모래 mask, 작은 차의 규칙, `po_sand_eval` 의 양) 를 쓴다. 까닭: 원본 frame 을 그 도구로 읽은 값이 이미 있다 (ACWM 으로 학습한 DINO-WM R̄ 0.392, PT-C 0.383). 같은 도구여야 견줄 수 있다.
- gate (ACWM 칸): 행마다 ACWM ind_test 에서 다른 dataset 설계 4.1 의 G1–G3 (G3 는 mid4 의 e1_of 의 법, 다른 dataset result 2.1). V-read 는 그 설계와 같다.
- 판정 (ACWM 칸, 따로 적음): R̄ 은 다른 dataset 설계 4.1 의 r(k) (ood_test 대 ind_test, step 4–12).
  - H-width-A (DINO-WM, PT-C 각각): R̄(multi) − R̄(single) 에 4.3 의 표시. 두 행이 모두 ACWM 칸의 gate 를 넘을 때만 낸다.
  - H-model-A: R̄(PT-C multi) − R̄(DINO-WM multi). 같은 조건.
  - 문장: "이 lab 의 생성기로 학습하고 ACWM 원본 Push Sand test 로 평가하면 …" (seed 하나, 예비). 학습 data 가 원본이 아님을 문장에 적는다.
- 서술: ACWM 으로 학습한 DINO-WM 과 PT-C (다른 dataset result 2절) 의 값을 같은 표에 나란히 적는다. 학습 data 가 달라 판정에 쓰지 않는다.
- 단서: 우리 생성 frame 과 원본 frame 의 차 (알갱이의 크기와 무늬, 마찰) 가 남는다. ACWM 칸의 gate 를 넘지 못한 행은 "읽지 않음 (ACWM 칸의 gate)" 이고, 그 까닭이 이 차인지 model 의 차인지 가르지 않는다.

## 7 Checks

| Check | 통과 | 넘지 못하면 |
|---|---|---|
| V-action | 2.1 | 고친다 |
| V-cam, V-amount | 2.3 | 고친다 |
| V-look | 2.3 (두 사람이 따로 봄) | 서술 |
| V-mask | 모래 mask 의 pixel 이 frame 0 의 알갱이 수와 상관 0.9 이상 (양 여덟의 smoke) | 고친다 |
| V-settle | 가라앉힌 뒤 frame 0–3 의 모래 pixel 변화가 2 % 안 | 고친다 |
| V-count | D 의 (탁자 위 + 탁자 밖 + 판 위) 가 episode 마다 처음 알갱이 수와 같다 (사라진 알갱이는 따로 셈) | 고친다 |
| V-decode | 여러 양 설계 34절의 문턱 | 고친다 |
| V-acwm | ACWM 칸의 평가 code 가 ACWM 으로 학습한 DINO-WM 의 R̄ 을 다른 dataset result 의 값 (0.392) 과 상대 1e-3 안에서 다시 낸다 | 고친다 |

## 8 Hosts, cost, order

- 생성: remote host 의 GPU (FleX). 2.2 의 calibration 이 먼저다. 생성 시간 규칙: 고른 r 과 L 로 학습 1,800 + 시험 400 + decoder 1,200 episode 가 host 하나에서 24 시간 안 (Coder 의 bench). 넘으면 그 후보를 빼고, 남은 후보가 없으면 Lab 에 알린다.
- 학습: 행 넷, 여러 양 설계와 같은 card 법. 측정 decoder 는 생성 뒤.
- ACWM 칸의 평가: ACWM 의 frame 과 `train_sand_h1f5` 가 이 머신에 있으므로 이 머신에서 한다.
- 마감은 없다 (사용자, 2026-12-09).

## 9 Predictions (Designer, 0절의 값을 본 뒤, Analyst 가 기록한다)

| # | Quantity | 예상 |
|---|---|---|
| 1 | 네 행이 모두 gate 를 넘는다 | 55 % |
| 2 | H-width-M (DINO-WM) 2.0 배 참 | 65 % |
| 3 | H-width-M (PT-C) 2.0 배 참 | 60 % |
| 4 | H-model-M 2.0 배 참 | 20 % |
| 5 | H-width-M (DINO-WM) 3.0 배 참 | 60 % |
| 6 | ACWM 칸에서 네 행이 모두 gate 를 넘는다 | 30 % |
| 7 | ACWM 칸의 H-width-A (DINO-WM) 참 (gate 를 넘을 때) | 45 % |
| 8 | 2.2 의 calibration 이 r = 0.075 를 고른다 | 35 % |

- 까닭: 여러 양 설계의 sand_sim 에서 H-width 는 두 model 모두 컸다 (+0.25, +0.30). 장면이 바뀌어도 양을 넓힌 학습의 효과는 남을 것으로 보지만, 판의 크기와 밀기 법이 달라 single 의 R̄ 이 높을 수 있다 (차가 줄어듦). ACWM 칸은 알갱이의 무늬가 달라 gate 에서 떨어질 위험이 크다.

## 10 Limits

1. seed 하나 (예비).
2. 장면은 원본의 영상과 action 에서 읽은 값으로 맞추었다. 원본의 생성 code, 알갱이 수, 마찰은 모른다 (survey 3.4, 7절).
3. 양은 넓이다. 층 수를 모든 양에 같게 두었다는 가정이 원본에 맞는지 모른다.
4. 판정 양 A 는 탁자 뒤에 가린 모래와 화면 밖 모래를 세지 않는다. D 와 견주어 크기를 적는다.
5. 64 frame 짜리 episode 라 긴 창이 없다. 여러 양 설계의 W2, W3 와 견줄 수 없다.
6. ACWM 칸은 학습 data (이 lab 의 생성기) 와 시험 data (원본) 가 다르다.

## 11 Requests

- Coder0: 2절의 장면 (탁자, 판과 손잡이, camera 와 자르기, 모래 색의 다시 빌드, action 법), 2.2 의 calibration code 와 bench, 4절의 D 기록, 7절의 시험. 값 전에 알릴 것: 모래 mask 의 규칙, action 칸의 대응, 후보마다의 L 과 생성 시간.
- Coder1: 평가와 report (여러 양 설계의 code 를 고치지 않고 부르는 새 판, 2.0 과 3.0 의 두 판정, 4절의 B, C, D 와 떨어짐 단서). 6절의 ACWM 칸은 `po_sand_eval` 을 고치지 않고 부르는 새 file.
- Coder2: 측정 decoder (19.2 의 법, 이 설계의 decoder split).
- Engineer: 7절의 확인, V-look 의 한 눈. Analyst: 예측 1–8 의 기록, 봉인 script, V-look 의 다른 눈. Hardware: host 와 차례.

## 12 Coder0's facts, the (r, L) candidates, and the friction stage (2026-12-09T03:54:09 UTC, Coder0 의 알림과 물음, model 의 값 전)

1–11절의 판정, 문턱, 양, 행은 바뀌지 않는다. 2.2 의 후보와 둘째 calibration 을 이 절로 바꿔 읽는다.

- 노출: Designer 는 Coder0 의 calibration 전 시험 (1.0 배, r 0.05, L 2, 20 episode) 의 C1 중앙값 0.96 (5–95 % 0.65–1.17) 과 그림의 서술 (자리와 움직임은 같은 꼴, 우리 모래가 덜 퍼짐) 을 보았다. 장면의 값이고 model 의 값은 아니다.
- 받는 사실과 고침 (Coder0):
  - 모래와 탁자의 색은 다시 빌드하지 않고 `pyflex.set_color` 로 정한다. V-color 를 더한다: 렌더한 모래 pixel 과 탁자 pixel 의 색 중앙값이 목표 (2절) 와 채널마다 10 안.
  - 모래 mask 는 B − R > 60 이고 B > 150 이다. 원본과 우리 frame 에 같은 규칙을 쓴다.
  - action 의 대응: 원본 action t 는 frame t 의 판 자세다. 우리 action t 는 (dx, dz, dyaw) = 자세 t+1 − 자세 t 이고 (yaw = 2 atan2(qy, qw), 감음 처리), 63 개다. 학습 때는 학습 split 의 평균과 표준편차로 표준화하고 5 frame 을 붙여 15 차원이다 (6절의 ACWM 칸도 같은 변환 `acwm_actions_from_original`).
  - action 법의 두 칸 (원본 ind_train 에서 읽음): 세 밀기의 속도는 episode 마다 하나의 배율로 정하고, 세 밀기가 합쳐 약 62 ± 2.5 frame 이 되게 한다. 직진은 회전이 끝나기 1 frame 전에 시작한다. 이것으로 V-action 의 네 양이 원본의 10 % 안이다. 받는다.
- 후보 (2.2 를 바꿔 읽음): frame 0 의 모래 pixel 은 넓이에 비례하고 층 수 L 로 바뀌지 않는다 (Coder0 의 측정). 이 때문에 후보마다 한 변의 알갱이 수를 frame 0 pixel 이 4,719 의 3 % 안이 되게 맞추고, 후보는 (r, L) 쌍이다: r ∈ {0.075, 0.05, 0.035}, L ∈ {1, 2, 3, 5}. 2.2 의 고름 규칙 (생성 시간 규칙을 넘는 쌍을 빼고, C1 의 중앙값이 1.23 에 가장 가까운 쌍, 같으면 C2, 그래도 같으면 빠른 쌍) 을 쌍에 쓴다.
- 마찰 (2.2 의 둘째 calibration 을 바꿔 읽음):
  - 첫 단계 (마찰은 v3 의 static = dynamic = 1.0) 에서 고른 쌍의 C1 중앙값이 1.07–1.52 밖이면, 그 쌍으로 둘째 단계를 한다.
  - 둘째 단계의 후보는 static = dynamic ∈ {0.25, 0.5, 1.0} 이다. 고름은 C1 의 중앙값이 1.23 에 가장 가까운 값이다.
  - 까닭: 첫 시험에서 우리 모래가 덜 퍼졌다 (C1 0.96). 마찰이 낮을수록 모래가 더 넓게 밀리는 쪽이라 낮은 쪽을 넓게 본다. v3 의 값도 후보에 남긴다.
  - 감쇠와 응집은 바꾸지 않는다 (다시 빌드가 필요). 둘째 단계 뒤에도 1.07–1.52 밖이면 Lab 에 알리고, 다시 빌드하는 셋째 단계는 새 절로 값 전에 정한다. 그때까지 생성을 시작하지 않는다.
- 고른 (r, L, 마찰), 쌍마다의 C1, C2, C3, 생성 시간을 run 기록과 result 의 앞 절에 적는다. 예측 8 ("r = 0.075 를 고른다") 은 고른 쌍의 r 로 읽는다.

## 13 The reference value of V-acwm (2026-12-09T03:56:23 UTC, Engineer 의 물음, ACWM 칸의 값 전)

- 1–12절의 판정, 문턱은 바뀌지 않는다. 7절의 V-acwm 줄 하나를 바꿔 읽는다.
- 7절의 "0.392" 는 다른 dataset result 에 적은 반올림 값이다. V-acwm 의 기준은 저장된 평가 file `runs/ptc_other/sand/eval/DINOWM_sand.npz` 에서 통과한 code (다른 dataset 의 Push Sand 법, step 4–12, 작은 차의 규칙) 로 낸 rollout R̄ 의 반올림 전 값 (Engineer 가 낸 값 0.39239) 이다. 새 ACWM 칸의 평가 code 가 같은 checkpoint 와 같은 episode 로 낸 R̄ 이 그 값과 상대 1e-3 안이면 통과다.
- 까닭: 반올림 값과 견주면 반올림만으로 문턱에 닿을 수 있다 (0.39239 와 0.392 의 차가 상대 9.8e-4).

## 14 First calibration stage: the chosen (r, L) (2026-12-09T04:14:25 UTC, Hardware 의 calibration 목록 cbc0e55c, model 의 값 전)

- 1–13절의 판정, 문턱, 양은 바뀌지 않는다. 12절의 고름 규칙을 첫 단계의 값에 썼다. 장면의 값이고 model 의 값은 아니다.
- 입력: `runs/sand_sim/acwm_match_host2/cal/calibrate_r0.035.json` (c85eb7e8), `calibrate_r0.05.json` (2e536a43), `calibrate_r0.075.json` (38b082ca). 열두 쌍 모두 20 / 20 episode, frame 0 pixel 이 4,719 의 10 % 안이다. 생성 시간 (mp4 인코딩 포함, 3,400 episode) 은 1.62–1.94 시간으로 모두 24 시간 규칙 안이다.
- C1 (끝 ÷ frame 0 모래 pixel, 20 episode 의 중앙값), 1.23 에 가까운 차례:

| (r, L) | C1 중앙값 (5–95 %) | C2 평균 | C3 (5 % 넘는 episode 비) |
|---|---|---|---|
| (0.075, 5) | 1.036 (0.823–1.639) | 0.652 | 0.15 |
| (0.075, 3) | 1.010 (0.757–1.371) | 0.648 | 0.15 |
| (0.05, 5) | 1.005 (0.760–1.439) | 0.675 | 0.10 |
| (0.075, 2) | 0.991 | 0.641 | 0.15 |
| (0.075, 1) | 0.990 | 0.584 | 0.10 |
| (0.035, 5) | 0.989 | 0.683 | 0.10 |
| (0.05, 3), (0.05, 2), (0.05, 1) | 0.977, 0.956, 0.953 | 0.678, 0.664, 0.619 | 0.10, 0.10, 0.05 |
| (0.035, 3), (0.035, 2), (0.035, 1) | 0.912, 0.857, 0.823 | 0.674, 0.669, 0.644 | 0.10, 0.10, 0.05 |

- 고름: (r, L) = (0.075, 5). 둘째 (0.075, 3) 와의 C1 차가 0.026 으로 12절의 "같은 거리 (0.02 안)" 밖이라 C2 로 가르지 않는다. 설정 file 은 `cfg_r0.075_L5.json` 이다.
- 같은 20 episode 의 원본 C1 중앙값은 1.206 이다 (survey 의 1.23 은 더 많은 episode 의 값). 고름은 2.2 의 목표 1.23 으로 했다. 1.206 으로 해도 같은 쌍이 고른다.
- 고른 쌍의 C1 중앙값 1.036 은 12절의 범위 1.07–1.52 밖이다. 12절대로 이 쌍으로 둘째 단계 (static = dynamic 마찰 ∈ {0.25, 0.5, 1.0}) 를 한다.
- 예측 8 ("r = 0.075 를 고른다") 은 맞음이다. 둘째 단계는 r 을 바꾸지 않는다.

## 15 Second calibration stage: friction 0.25 (2026-12-09T04:17:51 UTC, Hardware 의 목록 cal2_list c5a7c02c, model 의 값 전)

- 1–14절의 판정, 문턱, 양은 바뀌지 않는다. 12절의 둘째 단계 규칙을 썼다. 장면의 값이고 model 의 값은 아니다.
- 입력: `runs/sand_sim/acwm_match_host2/cal2/calibrate2_r0.075_L5.json` (7875687f). (r, L) = (0.075, 5), 같은 20 episode, 세 마찰 모두 20 / 20 이고 frame 0 pixel 이 10 % 안이다.

| static = dynamic 마찰 | 한 변 알갱이 수 | C1 중앙값 (5–95 %) | C2 평균 | C3 (5 % 넘는 episode 비) |
|---|---|---|---|---|
| 0.25 | 14 | 1.101 (0.960–1.598) | 0.609 | 0.10 |
| 0.5 | 17 | 1.074 (0.882–1.617) | 0.660 | 0.10 |
| 1.0 | 19 | 1.036 (0.823–1.639) | 0.652 | 0.15 |

- 고름: 마찰 0.25 (`cfg_r0.075_L5_f0.25.json`, f0a58646). C1 중앙값 1.101 이 1.23 에 가장 가깝고 12절의 범위 1.07–1.52 안이라, 셋째 단계 없이 생성을 시작할 수 있다.
- 남는 차 (서술): C1 은 원본 (같은 20 episode 1.206, 더 많은 episode 1.23) 보다 여전히 작다. 우리 모래가 밀려도 원본보다 덜 넓어진다. 한계 2 에 이 차를 더한다. C2 (mask IoU) 는 세 마찰에서 0.61–0.66 으로 비슷하다.
- 고른 장면: r 0.075, L 5, 마찰 0.25, 색은 `colors_cfg.json` (92a40584, V-color 통과), camera 는 `vcam/v_cam.json` (e96ff22d). 생성은 V-cam, V-amount 와 나머지 7절의 확인 뒤다.

## 16 The smoke failed V-settle and V-amount: longer settling, and the count set by area (2026-12-09T04:23:50 UTC, Hardware 의 smoke 9d17be8f, model 의 값 전)

1–15절의 판정, 문턱, 양의 정의 (3절: 양은 frame 0 의 모래 넓이) 는 바뀌지 않는다. 3절의 "층 수가 같으므로 알갱이 수도 넓이에 비례한다" 는 가정과, 생성의 가라앉힘 길이를 이 절로 바꾼다.

- 사실 (`runs/sand_sim/acwm_match_host2/smoke/checks.json`, 9d17be8f, 장면의 값): 마찰 0.25, r 0.075, L 5 에서 알갱이 수는 양에 비례하게 놓였다 (0.5 배 500 개에서 3.0 배 2,880 개). 그러나 frame 0 의 넓이는 비례하지 않는다. 1.0 배에 대한 넓이 비 ÷ 양이 0.5 배 1.225, 0.75 배 1.065, 1.25 배 0.963, 1.5 배 0.875, 2.0 배 0.827, 2.2 배 0.807, 3.0 배 0.715 다. 3.0 배의 넓이는 1.0 배의 2.14 배다. frame 0–3 의 모래 pixel 변화는 최대 0.031 (1.5 배) 로 V-settle 의 2 % 를 넘는다.
- 읽기: 마찰이 낮아 놓은 판이 가라앉는 동안 넓어진다. 작은 더미는 둘레의 비가 커서 넓이가 더 늘고, 큰 더미는 frame 0 에도 아직 넓어지는 중이다. 두 실패는 같은 까닭에서 온다.
- 정함 (마찰은 바꾸지 않는다: 15절의 마찰은 C1 로 고른 값이고, V-amount 를 맞추려고 바꾸면 두 목적이 섞인다):
  1. 가라앉힘: 생성의 가라앉힘 길이를 늘려, 모든 양에서 frame 0–3 의 모래 pixel 변화가 2 % 안이 되게 한다. 길이는 모든 양에 같고, 가장 큰 양 (3.0 배) 에서 V-settle 을 넘는 가장 짧은 길이를 smoke 로 정한다. 정한 길이를 run 기록에 적는다.
  2. 양의 알갱이 수: 양은 3절대로 frame 0 의 넓이다. 양마다 한 변의 알갱이 수를 가라앉힌 뒤의 frame 0 넓이가 1.0 배 넓이의 a 배에서 5 % 안 (V-amount) 이 되도록 smoke 로 정한다. 층 수 L 은 5 로 같다. 이 때문에 알갱이 수는 넓이에 비례하지 않을 수 있다. 양마다의 알갱이 수와 그 비를 run 기록과 result 의 앞 절에 적는다.
  3. 2.2 배 group 의 목표 넓이는 ACWM ood_test 의 중앙값 넓이 7.15 (1.0 배 3.35 에 대한 2.13 배) 로 한다 (3절의 "ACWM ood 와 같은 넓이").
  4. 1.0 배의 알갱이 수가 15절의 calibration 과 달라지면 (가라앉힘이 길어져서), 1.0 배의 C1 을 같은 20 episode 로 다시 내어 1.07–1.52 안인지 본다. 밖이면 Lab 에 알리고 생성하지 않는다.
- 다시 smoke 하고, V-settle, V-amount 와 나머지 7절의 확인을 모두 넘은 뒤 생성한다.
- 한계에 더한다: 7. 양을 넓이로 맞추었으므로 양 사이의 알갱이 수 비가 넓이 비와 다르다. 원본의 "알갱이 두 배" 와 넓이 2.2 배의 관계 (survey 3.3절) 와 같은지는 모른다.

## 17 Friction chosen again with the starting shape: 0.5 first (2026-12-09T04:24:55 UTC, Analyst 의 V-look `vlook_analyst_f025.md` 661d3bbd, Lab 의 짚음, model 의 값 전)

1–16절의 판정, 문턱, 양의 정의는 바뀌지 않는다. 15절의 마찰 고름과 16절의 "마찰은 바꾸지 않는다" 를 이 절로 바꾼다. 16절의 가라앉힘과 넓이 맞춤 규칙은 아래 2 에서 쓴다.

- 사실 (장면의 값): 마찰 0.25 에서 frame 0 의 모래가 가라앉으며 가장자리가 무너져 둥근 무더기가 되고, 흩어진 알갱이가 둘레에 많다. 원본 frame 0 은 또렷한 둥근 정사각형이다. 마찰 1.0 에서는 frame 0 이 원본처럼 둥근 정사각형이었다 (Analyst 의 두 V-look). 같은 까닭이 smoke 의 V-settle, V-amount 실패를 낸다 (16절).
- 15절이 빠뜨린 것: 12절의 고름은 C1 (밀린 뒤 넓어짐) 하나로 했다. frame 0 은 model 의 입력이고, 6절의 ACWM 칸은 원본 frame 0 을 넣는다. 처음 모양이 원본과 다르면 그 차가 판정과 ACWM 칸 모두에 섞인다. 범위 안의 마찰 (0.25 와 0.5, C1 1.101 과 1.074) 은 둘 다 12절의 범위를 넘으므로, 처음 모양을 지키는 쪽을 먼저 고른다.
- 정함:
  1. 마찰 0.5 (`cfg_r0.075_L5_f0.5.json`, 1c3ab533) 로 16절 전의 가라앉힘 길이와 알갱이 수 비례 (3절) 를 바꾸지 않고 smoke 한다. V-settle, V-amount 와 7절의 나머지를 모두 넘고, frame 0 이 둥근 정사각형인지 두 사람이 따로 본 V-look 이 둘 다 "같은 꼴" 이면 마찰 0.5 로 생성한다.
  2. 넘지 못하면 마찰 0.5 에 16절의 1–4 (가라앉힘을 늘림, 양마다 알갱이 수를 넓이로 맞춤, 2.2 배 목표 7.15, 1.0 배가 바뀌면 C1 을 다시 확인) 를 쓴다. 그래도 넘지 못하거나 frame 0 의 V-look 이 다르면 Lab 에 알리고, 마찰 1.0 (C1 1.036, 범위 밖) 을 쓸지는 새 절로 값 전에 정한다. 마찰 0.25 는 쓰지 않는다.
- 한계에 더한다: 8. 마찰 0.5 의 C1 1.074 는 원본 (같은 20 episode 1.206) 보다 작다. 우리 모래는 밀려도 원본보다 덜 넓어진다. 처음 모양을 맞추는 쪽을 앞에 두어 이 차가 남는다.
- 예측 8 (r = 0.075) 은 바뀌지 않는다 (맞음).

## 18 Two readings for the fixed generator: unequal sides and V-settle with the plate away (2026-12-09T04:32:27 UTC, Coder0 의 알림 (gen_acwm_v3 2f8ebc4f), model 의 값 전)

1–17절의 판정, 문턱, 양의 정의는 바뀌지 않는다.

- 양의 맞춤 (16절의 2): r 0.075 에서 한 변의 알갱이 수가 하나 바뀌면 넓이가 약 15 % 바뀌어 5 % 안에 못 들 수 있다 (Coder0). 두 변의 알갱이 수를 따로 (nx × nz) 고르는 것을 받는다. 다만 두 변의 차는 1 이하로 한다 (Coder0 의 안은 2 이하). 까닭: 원본의 처음 모래는 두 변이 같은 둥근 정사각형이고 (survey 3.3, 1.91 × 1.92), 차 2 는 r 0.075 의 작은 양에서 변의 비가 약 1.15 라 V-look 에서 직사각형으로 보일 수 있다. 차 1 이면 넓이의 한 칸이 약 7 % 라 3.5 % 안으로 맞출 수 있다. 양마다의 (nx, nz, L) 과 알갱이 수를 적는다.
- V-settle (7절): 가라앉힘의 확인이므로, 판이 모래에서 먼 자리에 있는 상태로 frame 0–3 의 모래 pixel 변화를 본다 (Coder0 의 settle 단계). 판의 시작 자리가 큰 양에서 모래에 닿아 생기는 frame 0–3 의 변화 (path_change_max) 는 서술로 적는다. 원본에서도 큰 양에서 판이 모래 모서리 안에서 시작한다 (2.1).

## 19 Friction 0.5 fails the frame-0 look: settle at 1.0 and push at a lower friction if possible, else 1.0 (2026-12-09T04:33:11 UTC, Analyst 의 V-look `vlook_frame0_f05.md` 24ce17e0, 17절의 2, model 의 값 전)

1–18절의 판정, 문턱, 양의 정의는 바뀌지 않는다. 17절의 2 의 끝 ("마찰 1.0 을 쓸지는 새 절로") 을 이 절로 정한다.

- 사실 (장면의 값): 마찰 0.5 smoke 의 frame 0 을 Analyst 는 여덟 양 모두 "다른 꼴" 로 보았다 (둥근 무더기, 곧은 변과 모서리 없음, 흩어진 알갱이). 17절의 1 은 두 사람 모두 "같은 꼴" 이어야 하므로, Engineer 의 기록과 상관없이 넘지 못한다. 마찰 1.0 의 frame 0 은 원본과 같은 둥근 정사각형이었다. 16절의 고침 (가라앉힘을 늘림) 은 무너질 시간을 늘리는 쪽이라 마찰 0.5 의 frame 0 을 원본 쪽으로 되살리지 못할 것으로 본다 (어림, Lab 도 같은 걱정을 짚음).
- 정함 (앞에서부터):
  1. 가라앉힘과 밀기의 마찰을 나눈다 (Lab 이 낸 길): 가라앉힘 동안 (frame 0 전) 은 마찰 1.0, frame 0 부터는 밀기 마찰 μ ∈ {0.25, 0.5}. PyFleX 에서 episode 가운데 마찰을 바꿀 수 있는지 Coder0 이 먼저 확인한다 (다시 빌드 없이). 할 수 있으면 두 μ 로 같은 20 episode 의 C1 을 다시 내고 (12절의 법), 아래를 모두 넘는 μ 가운데 C1 중앙값이 1.23 에 가까운 것을 고른다.
     - C1 이 1.07–1.52 안 (12절의 범위).
     - V-settle (18절의 읽기), V-amount (16절의 2, 18절의 차 1 이하), 7절의 나머지.
     - 두 사람의 frame 0 V-look 이 모두 "같은 꼴".
  2. 1 을 할 수 없거나 넘지 못하면 마찰 1.0 을 쓴다 (가라앉힘과 밀기 모두). 고른 쌍 (r 0.075, L 5) 의 C1 은 1.036 으로 12절의 범위 아래 끝 (1.07) 보다 0.034 작다. 처음 모양을 C1 의 범위보다 먼저 지킨다 (17절의 까닭). V-settle, V-amount (16절의 2 와 18절) 와 두 사람의 frame 0 V-look 을 넘어야 생성한다.
  3. 2 도 넘지 못하면 Lab 에 알리고 생성하지 않는다.
- 한계에 더한다: 9. 1 의 꼴이면 가라앉힘과 밀기의 마찰이 다르다. frame 0 뒤 판이 닿지 않은 모래가 낮은 마찰에서 다시 무너지는지는 18절의 V-settle (판이 먼 상태의 frame 0–3) 이 본다. 원본이 그렇게 만들었는지는 모른다. 2 의 꼴이면 우리 모래는 밀려도 원본보다 덜 넓어진다 (C1 1.036 대 원본 1.206, 범위 밖). 이 차는 판정 문장의 단서로 붙인다: "이 생성기의 모래는 원본보다 밀려도 덜 넓어진다 (C1 <값> 대 1.21)".
- 고른 꼴과 값을 run 기록과 result 의 앞 절에 적는다.

## 20 The far verdict amount when the plate starts inside the sand (2026-12-09T04:35:07 UTC, Engineer 의 기록 (sand_acwm 8절), Lab 의 물음, model 의 값 전)

1–19절의 판정 꼴, 문턱은 바뀌지 않는다. 5절의 판정 양 "3.0 배" 를 이 절로 바꿔 읽는다.

- 사실 (장면의 값, Engineer): 마찰 0.5 smoke 에서 3.0 배는 판이 처음부터 모래와 겹친 episode 가 19 / 20 이다 (마찰 0.25 는 7 / 20). 판의 시작 반지름 (1.6–2.0, 원본 법) 이 3.0 배 더미의 반 폭 (약 1.65) 과 비슷하다. 2.2 배의 겹침은 적다 (smoke 의 최대 1 알갱이).
- 문제: 판이 모래 안에서 시작하면 3.0 배는 양과 함께 "밀기의 시작 꼴" 도 바뀐다. 학습 (0.75–1.5 배) 에서는 이런 시작이 드물어, 3.0 배의 R̄ 에 action 의 꼴의 차가 섞인다. 시작 반지름을 양에 맞춰 늘리면 원본 법과 달라지고, 시험 양에서만 action 분포가 바뀌어 같은 문제가 다른 꼴로 남는다.
- 정함:
  - 겹친 episode: 판의 처음 자세에서 판과 겹친 알갱이가 10 이상인 episode (여러 양 설계의 시작 겹침과 같은 문턱). 1 이상인 수도 함께 적는다.
  - 먼 판정 양: 시험 양 {3.0, 2.5, 2.2} 가운데, 고른 장면 (19절) 의 smoke 에서 겹친 episode 의 비가 0.25 이하인 가장 큰 양. 2.5 배를 시험 양에 더한다 (50 episode, 같은 법). 셋 모두 0.25 를 넘으면 먼 판정 양은 없고 2.0 배만 판정한다.
  - 2.0 배도 같은 확인을 한다. 2.0 배가 0.25 를 넘으면 Lab 에 알린다.
  - 판정에 쓰지 않는 큰 양 (예: 3.0 배) 은 서술로 적고, 겹친 episode 의 비를 함께 적는다. 서술에서 겹친 episode 와 겹치지 않은 episode 의 R̄ 을 따로 적는다.
  - 시작 반지름은 원본 법 (1.6–2.0) 을 바꾸지 않는다. 6절의 ACWM 칸도 원본 action 을 쓰므로 바뀌지 않는다.
- 사용자의 요청은 (사용자 요청) 이었다 (Lab 이 전함). 3.0 배가 위 확인을 넘지 못해 다른 양이 먼 판정 양이 되면, 그 까닭 (판이 모래 안에서 시작하는 episode 의 비) 을 판정 문장에 적는다.
- 예측 5 ("H-width-M (DINO-WM) 3.0 배 참") 는 3.0 배가 먼 판정 양일 때만 읽고, 아니면 "읽지 못함 (3.0 배는 판의 시작 겹침으로 서술)" 이다.

## 21 The friction switch by rebuilding the scene, and the 2.5× decoder split (2026-12-09T04:40:31 UTC, Coder0 의 알림 (gen_acwm_v4 b82cc0cc), model 의 값 전)

1–20절의 판정, 문턱, 양의 정의는 바뀌지 않는다.

- 사실 (Coder0): PyFleX 에는 돌고 있는 scene 의 마찰을 바꾸는 호출이 없다. 대신 가라앉힘을 마찰 1.0 의 scene 에서 하고, 알갱이 위치를 읽어 밀기 마찰 μ 의 scene 을 다시 만든 뒤 (알갱이 수, 색, camera, 판, 탁자는 같음) 읽은 위치를 다시 넣고 속도를 0 으로 정한다. frame 0 전에 일어나고, 다시 빌드는 없다.
- 정함: 이 법을 19절의 1 ("가라앉힘 1.0, frame 0 부터 μ") 로 받는다. 확인 하나를 더한다.
  - V-handoff: 위치를 다시 넣은 직후와 가라앉힘의 끝에서 알갱이 위치의 차가 모든 알갱이에서 0.1 r (0.0075) 안이고, 다시 넣은 뒤 판이 먼 상태의 frame 0–3 에서 V-settle (18절) 을 넘는다. smoke 의 양 아홉 모두에서 본다. 넘지 못하면 19절의 2 (마찰 1.0) 로 간다.
- 2.5 배의 decoder split: 측정 decoder 는 시험 양 모두의 실제 frame 으로 학습한다 (여러 양 설계 19.2 의 법). 2.5 배는 먼 판정 양이 될 수 있으므로 (20절) decoder split 에 2.5 배 150 episode 를 더한다. Coder2 의 prep 양 목록도 아홉으로 한다.
- 3.0 배의 seed 번호가 바뀐 것 (양을 크기 차례로 놓으려고, 생성한 data 가 없음) 을 받는다.

## 22 The friction split fails V-settle: friction 1.0 (2026-12-09T04:49:30 UTC, Engineer 의 기록 `shared/engineer/20261209_sand_acwm.md` 10절 (파일 f35fd8c8), Lab 의 결정, model 의 값 전)

1–21절의 판정, 문턱, 양의 정의는 바뀌지 않는다. 19절의 차례를 이 절로 끝낸다.

- 사실 (Engineer 가 host2 GPU 에서 확인, 장면의 값): 마찰 나눔 (19절의 1, 21절의 법) 은 맞게 돈다. 위치를 다시 넣은 차는 0 이고 (V-handoff 통과), frame 0 은 마찰 1.0 의 frame 0 과 bit 같다. 그러나 판이 먼 상태의 V-settle (18절) 이 μ 0.25 와 0.5 모두, 양 아홉 모두에서 0.02 를 넘는다. 마찰을 낮추면 frame 0 뒤에 모래가 다시 무너진다. 마찰을 1.0 으로 두면 그 변화는 최대 0.0008 이다.
- 정함: 19절의 1 은 V-settle 로 떨어졌다. 21절대로 19절의 2 를 쓴다: 마찰 1.0 (가라앉힘과 밀기 모두), r 0.075, L 5. 같은 20 episode 의 C1 을 다시 내는 run 은 하지 않는다 (마찰 1.0 의 C1 1.036 은 14절의 값, 15절의 표).
- 생성의 조건: 마찰 1.0 의 smoke (양 아홉) 가 V-settle (18절), V-amount (16절의 2, 18절의 차 1 이하), 7절의 나머지와 두 사람의 frame 0 V-look ("같은 꼴") 을 넘어야 한다. 같은 smoke 로 20절의 먼 판정 양 (3.0, 2.5, 2.2 배의 판 겹침 비) 을 정한다.
- 판정 문장의 단서 (19절의 2): "이 생성기의 모래는 원본보다 밀려도 덜 넓어진다 (C1 1.036 대 원본 1.206, 같은 20 episode)". 한계 9 의 둘째 줄이 이 꼴이다.

## 23 Which C1 goes into the verdict caveat (2026-12-09T05:01:39 UTC, Engineer 의 기록 (sand_acwm 11–14절), Lab 의 결정, model 의 값 전)

- 1–22절의 판정, 문턱, 양의 정의는 바뀌지 않는다.
- 22절의 "C1 을 다시 내지 않는다" 와 16절의 4 ("1.0 배의 알갱이 수가 바뀌면 C1 을 다시 확인") 가 겹친다. 생성 장면 (v6b) 은 넓이 맞춤으로 1.0 배의 알갱이 수가 바뀌어, launcher 가 C1 을 다시 낸다.
- 정함: 판정 문장의 C1 단서 (22절) 에는 v6b 의 넓이 맞춤 뒤에 같은 20 episode 로 낸 `c1.json` 의 C1 중앙값을 쓴다. 14절 calibration 의 1.036 은 그 옆에 calibration 의 값으로 함께 적는다. 원본의 값은 같은 20 episode 의 1.206 이다.
- 마찰 1.0 은 22절대로 C1 의 범위 (1.07–1.52) 밖이어도 생성한다. 16절의 4 의 "범위 밖이면 생성하지 않음" 은 마찰 1.0 의 장면에는 쓰지 않는다. launcher 가 C1 의 범위로 멈추지 않는지 Engineer 가 확인한다.

## 24 The exact wording of the C1 caveat (2026-12-09T05:03:14 UTC, Engineer 의 물음, model 의 값 전)

- 1–23절의 판정, 문턱은 바뀌지 않는다. 22, 23절의 판정 문장 단서를 글자로 정한다.
- 단서 문장 (판정 문장 셋 모두의 끝에 붙임): "이 생성기의 모래는 원본보다 밀려도 덜 넓어진다 (C1 <v6b c1.json 의 C1 중앙값, 소수 셋째 자리> 대 원본 1.206, 같은 20 episode; calibration 단계의 값 1.036)".
- <...> 칸은 `c1.json` 의 값이다. 그 값이 1.07 이상이면 단서 문장은 붙이지 않고, 같은 숫자를 서술에만 적는다 (22절의 단서가 겨눈 것은 범위 밖의 경우다).
- 사실 (Engineer): launcher `start_acwm_v6b.sh` (9e5976ac) 는 C1 의 범위 밖 (rc 3) 을 적고 smoke 로 넘어간다. C1 의 범위로 생성을 막는 단계는 없다. 23절과 맞다.

## 25 The friction-1.0 smoke: V-action's share check, and the far verdict amount 2.2 (2026-12-09T05:20:41 UTC, Hardware 의 smoke `smoke_v6_f1.0/checks.json` 99e951d7, model 의 값 전)

1–24절의 판정, 문턱, 양의 정의는 바뀌지 않는다. 2.1 의 V-action 의 "탁자 밖 episode 의 비" 줄을 이 절로 바꿔 읽고, 20절의 먼 판정 양을 정한다.

- 사실 (장면의 값): 마찰 1.0, r 0.075, L 5, 넓이 맞춤 뒤 (양마다 한 변 12–37, 두 변 같음) 의 smoke 에서 V-amount, V-mask, V-settle, V-count, V-handoff 는 넘었다. V-action 은 네 양 가운데 탁자 밖 episode 의 비 하나가 넘지 못했다 (우리 0.30, 원본 0.335, 상대 −0.104, 문턱 10 %). 다른 셋은 상대 0.010, −0.023, 0.010 이다.
- 읽기: 탁자 밖의 비는 episode 하나마다 있음과 없음의 비라, smoke 의 50 episode 에서는 표본의 흔들림이 크다 (이항의 표준 오차 약 0.067). 0.30 과 0.335 의 차 (0.035) 는 그 안이다. action 의 code 는 앞 판 (v1 의 V-action 통과, 0.346) 과 같다. 문턱 10 % 는 연속 양 (반지름, 거리, 속도) 에 맞춘 값이고 50 episode 의 비에는 너무 좁다 (설계의 결함).
- 정함:
  - V-action 의 탁자 밖 비는, 우리 비와 원본 비의 차가 우리 쪽 이항 표준 오차의 2 배 안이거나 상대 10 % 안이면 넘는다. 다른 세 양의 문턱은 상대 10 % 로 바뀌지 않는다.
  - 이 smoke 에서는 차 0.035 가 2 × 0.065 (50 episode, p 0.30) 안이라 넘는다.
  - 생성한 학습 split (1,800 episode) 에서 같은 비를 다시 내어 result 의 앞 절에 적는다.
- 먼 판정 양 (20절): 판과 겹친 알갱이 10 이상인 episode 의 비는 2.0 배 0.04, 2.2 배 0.18, 2.5 배 0.34, 3.0 배 0.84 다. 0.25 이하인 {3.0, 2.5, 2.2} 가운데 가장 큰 양은 2.2 배다. 판정 양은 2.0 배와 2.2 배다. 2.0 배는 0.25 아래라 Lab 에 알릴 일이 없다.
  - 3.0 배와 2.5 배는 서술이다. 판이 겹친 episode 와 아닌 episode 의 R̄ 을 따로 적는다.
  - 20절대로 판정 문장에 까닭을 적는다: "3.0 배는 판이 모래 안에서 시작하는 episode 가 84 % 라 서술로 둠 (사용자의 요청은 2 배와 3 배)".
  - 예측 5 (3.0 배) 는 "읽지 못함 (3.0 배는 판의 시작 겹침으로 서술)" 이다.
- 생성의 남은 조건: 두 사람의 frame 0 V-look 이 "같은 꼴" (17절의 1, 22절). 그 뒤 생성한다.

## 26 Note on 25: a generation-check threshold changed after seeing the smoke (2026-12-09T05:22:11 UTC, Lab 의 부탁, model 의 값 전)

- 1–25절의 판정, 문턱은 바뀌지 않는다. 25절의 V-action 고침이 어떤 순서로 정해졌는지 적는다.
- 25절의 V-action 탁자 밖 비의 문턱 (2 표준 오차나 상대 10 %) 은 smoke 의 실패 (0.30 대 0.335, 상대 −0.104) 를 본 뒤에 고친 생성 확인의 문턱이다. model 의 값 (R̄, gate, 표시) 은 아무도 보지 않았고, 이 문턱은 판정에 들지 않는다.
- action code 가 앞 판과 같다는 근거: 같은 action code 로 만든 앞 판 (gen_acwm v1, 12절) 의 V-action 에서 같은 비가 0.346 (원본 0.335, 상대 +0.033) 으로 넘었다. 이번 0.30 과 앞 판 0.346 의 차는 50 episode 의 흔들림 안이다.
- 한계에 더한다: 12. V-action 의 탁자 밖 비의 문턱은 smoke 의 결과를 본 뒤 고쳤다 (생성 확인의 문턱, model 값과 무관). 생성한 학습 split 1,800 episode 의 같은 비를 result 의 앞 절에 적는다.

## 27 Corrections to 25: the episode count of V-action, and the wording for the far amount (2026-12-09T05:22:51 UTC, Engineer 의 기록 (sand_acwm 16절), model 의 값 전)

1–26절의 판정, 문턱은 바뀌지 않는다.

- 25절의 숫자 고침 (Designer 의 잘못): smoke 의 V-action 은 양 아홉 × 학습 20 = 180 episode 를 합쳐 본다 (25절은 50 으로 적었다). 이항 표준 오차는 0.034, 2 배는 0.068 이다. 차 0.035 는 그 안이라 판단 (넘음) 은 바뀌지 않는다. 26절의 "50 episode 의 흔들림" 도 "180 episode 의 흔들림" 으로 읽는다.
- 더한 근거 (Engineer, CPU): 같은 action 법으로 2,700 episode 를 만들면 탁자 밖 비는 0.338 (원본 0.335) 이고 다른 세 양도 2.3 % 안이다. action 법은 원본과 맞는다.
- 판정 문장의 까닭 글: 25절의 글 대신 봉인 읽기 `sa_read_v4` (통과, 고정) 가 붙이는 글을 쓴다: "3.0 배 대신 2.2 배로 판정 (판이 모래 안에서 시작하는 episode 의 비: 3.0 배 0.84, 2.5 배 0.34)". 뜻이 같고 2.5 배의 값까지 적는다. 사용자의 요청 ((사용자 요청)) 과의 차는 Lab 이 사용자에게 알린다.
- frame 0 V-look: Engineer 는 "같은 꼴" 이다 (sand_acwm 16절). Analyst 의 V-look 이 남은 조건이다.

## 28 Both frame-0 looks pass: generation may start (2026-12-09T05:25:23 UTC, Analyst 의 V-look `vlook_frame0_f10_v6.md` 4725f03e, Engineer 의 기록 (sand_acwm 16절), model 의 값 전)

- 1–27절의 판정, 문턱은 바뀌지 않는다.
- 두 사람의 frame 0 V-look (17절의 1, 22절): Engineer 는 "같은 꼴" (sand_acwm 16절), Analyst 는 "같은 꼴" 이다 (서로의 기록을 보기 전에 따로 봄). Analyst 의 서술: 1.0 배 이상은 변이 축을 따르는 둥근 정사각형, 0.5 와 0.75 배는 모서리가 덜 또렷하나 촘촘하다. 무너진 가장자리와 흩어진 알갱이는 거의 없다. 남는 차는 알갱이의 결 (원본은 매끈한 막) 과 탁자 옆면의 밝기다 (한계 2 에 이미 있는 차).
- 22절의 생성 조건 (V-settle, V-amount, 7절, 두 V-look) 을 모두 넘었다. 25–27절의 V-action 판단과 먼 판정 양 (2.2 배) 과 함께, 마찰 1.0, r 0.075, L 5 의 장면 (`tune_amounts.json` 29bb0d35 의 양마다 알갱이 수) 으로 생성을 시작한다.

## 29 The multi row's 1.0× episodes are the first 300 of the single row's (2026-12-09T05:29:04 UTC, Hardware 의 생성 상태 (`--status`), model 의 값 전)

- 1–28절의 판정, 문턱, 양은 바뀌지 않는다.
- 사실 (생성기): 학습 split 은 a100 900, a075 300, a150 300 (합 1,500) 이다. multi 의 1.0 배 300 episode 는 single 의 900 episode 가운데 앞 300 을 같이 쓴다. 시험 (아홉 양 × 50) 과 decoder (아홉 양 × 150) 는 빠진 것이 없다. 생성의 합은 3,300 이다.
- 정함: 받는다. 따로 300 을 더 만들지 않는다. 3절의 "multi 300 × 3" 은 양마다 300 episode 라는 뜻으로 읽는다. 까닭: 두 행의 1.0 배 data 가 겹쳐도 두 행이 배우는 것은 양의 넓이 (one 대 three) 로 갈린다. 겹친 300 은 두 행의 1.0 배 episode 를 같게 해서 짝을 더 곱게 한다. 학습 step 과 batch 는 3절대로 두 행이 같다.
- 8절의 생성 수 (학습 1,800) 는 1,500 으로 읽는다.

## 30 Does the plate push the sand: a contact gate, contact across amounts, and grains and layer again (2026-12-09T06:12:57 UTC, 사용자의 말 (Paper 와 Lab 을 거쳐), Lab 의 결정, model 의 값 전)

1–29절의 판정 꼴 (5절), 판정 양 (25, 27절), 표시와 문턱은 바뀌지 않는다. 이 절은 생성 전의 gate 를 더하고, 2.2, 12, 14–22절의 장면 고름을 이 절의 차례로 다시 한다. 이미 만든 data (마찰 1.0, r 0.075, L 5) 는 지우지 않고, 이 절의 gate 를 넘지 못하면 판정에 쓰지 않는다.

### 30.0 Why

- 사용자의 말 (Paper 와 Lab 을 거쳐): (사용자 요청)
- 사실 (Paper 가 frame 으로 봄, 장면의 값): 원본은 얇고 매끈한 정사각 층이고 밀대가 처음부터 밀어 갈고리 꼴로 넓어진다. 우리 a075_train episode 0 은 굵은 둔덕이고 밀대가 64 frame 내내 모래 옆을 지나간다.
- 읽기: 밀대가 닿지 않는 episode 에서는 frame 3 을 바꾸지 않는 copy 로도 양이 지켜진다. 그런 episode 가 많으면 "범위 밖 양을 지키는가" 가 동역학 없이 맞춰지고 model 사이의 차가 흐려진다. 2.2 의 calibration 과 7절의 확인은 밀대가 모래에 닿는지를 보지 않았다 (설계의 빠짐).

### 30.1 Contact, counted the same way on the original and on ours

- 접촉 frame: 그 frame 의 밀대 자세 (action 의 x, z, yaw) 로 그린 밀대 앞면 (폭 1.41 의 선분) 에서 0.05 안에 모래가 있는 frame. 모래의 자리는 frame 의 모래 mask 를 탁자 윗면 (y 0.5) 으로 투영해 얻는다 (survey 3.1 의 camera). 원본과 우리 frame 에 같은 code 와 같은 mask 규칙 (12절) 을 쓴다.
- 접촉 episode: 접촉 frame 이 3 이상인 episode.
- 두 양: 접촉 episode 의 비 E_c, episode 마다의 접촉 frame 비의 평균 F_c.
- 우리 쪽에는 서술로 알갱이 기반의 같은 양 (밀대 상자 안에 들어온 알갱이가 있는 frame) 도 적는다.

### 30.2 Gate C1-contact (생성 전, model 의 값과 무관)

- (가) 같은 action: 2.2 의 calibration 20 episode (원본 ind_train 의 action 을 바꾸지 않고 다시 씀, 1.0 배) 에서 우리 E_c 와 F_c 가 원본의 같은 20 episode 의 값 이상이어야 한다 (차가 0 이상이거나, 짝 차의 이항 또는 평균의 표준 오차 2 배 안).
- (나) 생성한 action: smoke 의 학습 양 (0.75, 1.0, 1.5) 에서 우리 E_c, F_c 가 원본 ind_train (같은 code, 100 episode 이상) 의 값 이상 (같은 허용).
- 넘지 못한 장면은 생성에 쓰지 않는다.

### 30.3 Gate C2-contact across amounts

- smoke 의 양마다 E_c 를 낸다. 학습 양 (0.75, 1.0, 1.5) 과 판정 양 (2.0, 2.2) 의 E_c 가 서로 0.10 (절대) 안이어야 한다. 0.5, 1.25, 2.5, 3.0 배는 서술로 적는다.
- 넘지 못하면 시작 반지름을 양에 맞춘다: r_start(a) = (원본 법의 반지름) + (양 a 의 반 폭 − 1.0 배의 반 폭). 모든 split 과 모든 양에 같은 규칙으로 쓰고, 1.0 배는 원본 법과 같다. 이때 학습 action 의 분포가 원본과 조금 달라지고, 6절의 ACWM 칸 (원본 action) 과도 다르다. 이 차를 한계에 적는다. 20절의 "시작 반지름은 원본 법" 은 이 경우에만 바뀐다.
- 서술: 판정의 R̄ 과 함께, 접촉 episode 와 아닌 episode 의 R̄ 을 따로 적는다.

### 30.4 Grain size and the starting layer (2.2, 12–22절의 고름을 다시)

- 원본의 처음 모래는 얇고 매끈한 층이다. 우리 r 0.075, L 5 는 굵은 둔덕이다. 다시 고를 칸: r ∈ {0.035, 0.05}, L ∈ {1, 2}, 마찰 ∈ {0.25, 0.5, 1.0} (열두 장면). 층이 얇으면 가라앉으며 무너질 것이 적어, 앞에서 마찰 0.25 와 0.5 가 frame 0 에서 무너진 일 (17–22절) 이 다시 생기는지 본다.
- 고름의 차례 (앞에서부터, 넘지 못한 장면은 뺌):
  1. 생성 시간 규칙 (8절, 인코딩을 넣어 24 시간 안).
  2. V-settle (18절) 과 V-amount (16, 18절).
  3. C1-contact (30.2) 와 C2-contact (30.3, 시작 반지름을 맞추기 전의 값으로).
  4. 두 사람의 frame 0 V-look ("같은 꼴") 과 zoom V-look: 원본과 우리 frame 0 을 같은 자리에서 키운 그림에서 알갱이의 결이 같은 꼴인지 (두 사람이 따로 보고, 고름의 조건으로 쓴다).
  5. 남은 장면 가운데 C1 중앙값이 1.23 에 가까운 것. C1 의 범위 (1.07–1.52) 는 조건이 아니다. 범위 밖이면 24절의 단서 문장을 붙인다.
- 까닭: 사용자의 물음은 "밀대가 모래를 미는가" 와 "모래가 원본처럼 보이는가" 다. C1 (밀린 뒤 넓어짐) 은 그 둘을 넘은 장면 사이에서 고른다.
- 열두 장면 모두 3 이나 4 에서 떨어지면 Lab 에 알리고 생성하지 않는다.

### 30.5 Narrative on the earlier sand_sim

- 여러 양 설계의 sand_sim (Granular 장면) 의 시험 episode 에서도 같은 법 (그 장면의 camera 와 판) 으로 E_c, F_c 를 한 번 낸다. 그 단서 규칙은 여러 양 설계 41절에 적는다.

### 30.6 Predictions (Designer, 30.0 을 본 뒤, Analyst 가 기록한다)

| # | Quantity | 예상 |
|---|---|---|
| 9 | 이미 만든 장면 (r 0.075, L 5, 마찰 1.0) 이 C1-contact (가) 를 넘는다 | 20 % |
| 10 | 30.4 의 열두 장면 가운데 하나 이상이 1–4 를 모두 넘는다 | 55 % |
| 11 | C2-contact 를 넘으려고 시작 반지름을 양에 맞추게 된다 | 50 % |

## 31 The contact rule in numbers (2026-12-09T06:15:41 UTC, Coder0 의 제안과 사실, model 의 값 전)

1–30절의 판정, 문턱은 바뀌지 않는다. 30.1 의 접촉 정의를 이 절로 바꿔 읽는다.

- 사실 (Coder0, action 만, `out/contact_reach.json`): 판의 자취가 더미 자리 (반 변 0.95) 에 한 frame 이라도 겹치는 episode 는 원본 94.7 %, 우리 action 법 94.8 %, sand_sim 100 % 다. 원본에서도 처음 판은 모래 중심을 보고 (오차 0°), 첫 밀기 방향은 모래 중심에서 중앙값 43.6° 벗어난다 (우리 46.1°). action 법의 차로는 접촉의 차가 설명되지 않는다. 남는 쪽은 모래의 꼴 (굵은 둔덕, 덜 넓어짐) 이다 (어림). 이 때문에 30.3 의 시작 반지름 맞춤보다 30.4 의 층 고름이 먼저다.
- 접촉 frame (규칙 가, 세 data 에 같은 code: 원본 ind_train 과 ood_test, 우리 sand_acwm 의 split, sand_sim 의 시험 split):
  - 판의 자세 (원본은 action, 우리와 sand_sim 은 .meta 의 poses) 로 판 면 (1.412 × 0.05) 을 탁자 면에 놓는다.
  - 모래 mask 의 pixel 을 탁자 면 (y 0.5) 으로 되짚는다. 판에서 δ = 0.1 안에 있는 되짚은 넓이의 합이 A_min = 0.02 이상이면 접촉 frame 이다.
  - 30.1 의 δ 0.05 를 바꾼다: 모래의 높이 때문에 되짚은 점이 camera 에서 먼 쪽으로 밀리고, 알갱이 반지름 (0.075) 이 0.05 보다 크다.
- 접촉 episode: 접촉 frame 이 3 이상인 episode (30.1 과 같음). 1 이상인 비도 서술로 적는다.
- 규칙 (나), 우리와 sand_sim 만 (입자): 판 상자에서 알갱이 반지름 안의 알갱이 수가 10 이상인 frame (1 이상도 함께). 서술이고, 우리 data 에서 (가) 와 (나) 의 frame 마다 맞음 비를 적어 (가) 를 확인한다. 맞음 비가 0.8 아래이면 Lab 에 알린다.
- 한계에 더한다: 13. 규칙 (가) 는 모래의 높이로 되짚은 점이 밀리고 (원본의 얇은 층보다 우리 둔덕이 더), 판에 가린 모래는 세지 못한다. 세 data 에 같은 code 를 써서 견줌에는 쓰지만 절대 값은 아니다.

## 32 Contact across amounts measured against the original (2026-12-09T06:24:02 UTC, Coder0 의 원본 값 (contact_count.py), model 의 값 전)

1–31절의 판정, 문턱은 바뀌지 않는다. 30.2 와 30.3 의 접촉 gate 를 이 절로 바꿔 읽는다.

- 사실 (원본, 31절의 규칙, CPU): ind_train 처음 200 episode (1.0 배) 의 E_c 0.810 ± 0.028, F_c 0.488 ± 0.023. ood_test 100 (2.2 배) 의 E_c 0.990 ± 0.010, F_c 0.799 ± 0.019. 2.2 의 calibration 20 episode 는 E_c 0.900 ± 0.067, F_c 0.591 ± 0.071. 원본도 양이 크면 더 자주 닿는다 (1.0 배에서 2.2 배로 E_c +0.18). 접촉하면 대개 3 frame 넘게 닿는다 (E_c1 0.82 대 E_c 0.81). 넓이 문턱을 0 으로 두면 mask 잡음으로 모든 episode 가 접촉이 된다.
- 결함: 30.3 의 C2-contact (양 사이 E_c 가 0.10 안) 는 원본 자신이 넘지 못한다. 원본의 법을 맞춘 data 에 원본이 못 넘는 gate 를 거는 꼴이라 쓰지 않는다.
- 정함 (원본 대비):
  - C1-contact (30.2 의 (나) 를 바꿈): 우리 smoke 의 학습 양 (0.75, 1.0, 1.5) 의 E_c, F_c 가 원본 1.0 배 (0.810, 0.488) 이상이고, 판정 양 (2.0, 2.2) 의 E_c, F_c 가 원본 2.2 배 (0.990, 0.799) 이상이다 (차가 0 이상이거나 두 쪽 표준 오차의 합의 2 배 안). 30.2 의 (가) (같은 20 episode 의 짝, 원본 0.900, 0.591) 는 바뀌지 않는다.
  - C2-contact (30.3 을 바꿈): 우리 E_c 의 1.0 배에서 2.2 배로의 증가가 원본의 증가 (+0.18) 와 0.10 안이다. 양과 접촉이 얽힌 정도가 원본과 같아야 한다는 뜻이다. 넘지 못하면 30.3 의 시작 반지름 맞춤을 따진다.
  - 서술: 양마다 접촉 episode 와 아닌 episode 의 R̄ 을 따로 적는다 (30.3 과 같음).
- 더미의 높이는 확인하지 않는다. 접촉 gate 와 zoom V-look (30.4 의 4) 이 꼴의 차를 맡는다.

## 33 Note on 32, and a limit for the original tests (2026-12-09T06:25:58 UTC, Lab 의 부탁, model 의 값 전)

- 1–32절의 판정, 문턱은 바뀌지 않는다.
- 32절의 접촉 gate (원본 대비) 는 원본의 접촉 값 (Coder0, CPU) 을 본 뒤에 고친 생성 확인의 문턱이다. model 의 값 (R̄, gate, 표시) 은 아무도 보지 않았고, 이 문턱은 판정에 들지 않는다.
- 한계에 더한다: 14. 원본 Push Sand 에서도 양이 크면 밀대가 더 자주 닿는다 (접촉 episode 비 1.0 배 0.81, 2.2 배 ood 0.99). ACWM 원본의 범위 밖 시험에서는 양과 접촉이 함께 바뀐다. 6절의 ACWM 칸의 R̄ (ood 대 ind) 에는 양의 차와 접촉의 차가 함께 섞인다. 판정 문장에 "원본의 범위 밖 시험은 접촉도 많다 (0.99 대 0.81)" 를 붙인다.
- 같은 단서가 닿는 앞의 결과: 다른 dataset 설계의 Push Sand (ACWM 으로 학습한 PT-C 와 DINO-WM, 그 result 1–2절) 는 같은 ind_test 와 ood_test 로 읽었다. 그 서술 값 (R̄ 0.383, 0.392) 에도 이 단서가 닿는다. Pour Water (그 result 4–5절) 는 밀대가 없는 장면이라 접촉의 단서가 닿지 않는다. 다만 물 많음 group 은 frame 0 에 컵 밖 물방울이 있어 (water_acwm_match 12절) 양과 처음 넘침이 함께 바뀐다. 다른 dataset 설계에 이 두 줄을 서술의 단서로 적는 새 절을 따로 쓴다.

## 34 R-TF rows on ACWM-matched Push Sand (single and multi, seed 0) (2026-12-09T10:23:33 UTC, 사용자의 말 (Paper 와 Lab 을 거쳐), Lab 의 부탁, data 생성과 model 의 값 전)

1–33절의 판정 (`H-width-M`, `H-model-M`, `H-width-A`, `H-model-A`), 문턱, 장면 고름 규칙은 바뀌지 않는다. 이 절은 우리 model 을 PT-C 에서 R-TF 로 바꿀지 정하기 위해, 30–32절의 접촉 gate 와 V-look 을 넘어 최종 생성될 새 ACWM 맞춤 Push Sand data 에 `R-TF single` 과 `R-TF multi` 두 행 (seed 0) 을 더하고 값 전 판정 규칙, 범위 안 치우침·움직임 단서, 예측을 정한다.

### 34.0 Why, and exposure

- 사용자의 말 (Paper 와 Lab 을 거쳐, 2026-12-09): `(사용자 요청)` (높은 우선순위).
- 노출: 0절과 같으며, 30.4절의 열두 장면 후보 생성·선정 결과와 이 설계의 모든 model 값은 아직 없다.
- 물음: ACWM 원본 장면과 밀대 접촉 조건을 맞춘 새 Push Sand data 에서 teacher forcing (`R-TF`) 이 9 step rollout (`k = 4–12`) 의 범위 밖 모래 양 유지 (`R̄`) 에서 PT-C 만큼 버티거나 더 지키는가, 양 셋 학습의 이득 (`H-width-TF-M`) 과 DINO-WM 대비 우위 (`H-model-TF-M`) 가 나타나는가, 그리고 ACWM 원본 test 칸 (6절) 에서도 같은가.

### 34.1 Rows (단일 독립 변수: 학습 방식)

| 행 | 학습 양 | 학습 방식 | seed | 짝 기준 (처음 weight 와 batch 차례) |
|---|---|---|---|---|
| `R-TF multi` | 0.75, 1.0, 1.5 (PT-C multi 와 같은 split) | teacher forcing | 0 | `PT-C multi` seed 0 (bit 같음) |
| `R-TF single` | 1.0 (PT-C single 과 같은 split) | teacher forcing | 0 | `PT-C single` seed 0 (bit 같음) |

- 독립 변수: 학습 때 clip 13 안의 frame k = 4–10 의 예측 방식만 자기 출력 7 step rollout 에서 teacher forcing 으로 바꾼다 (여러 양 설계 38.1절의 PT-C-TF 와 동일).
- 고정 조건: network 꼴, 입력 `(q, p)`, action, 표준화 통계, 61,170 step, batch 8, lr 5e-5 warmup 611 뒤 cosine, fp32, checkpoint `e26..e30` 다섯, 평가 도구 (측정 decoder, 판정 양 A, 6절의 ACWM 칸 `po_sand_eval` 과 `train_sand_h1f5` decoder) 모두 짝 PT-C 행과 동일하다.
- 투입 시점: 30.4절과 32절의 장면 고름과 최종 data 생성이 끝난 뒤 5절의 네 행과 함께 학습에 투입한다.
- gate: Part 1 은 5절의 gate (행이 학습한 양마다 G1–G3, checkpoint 다섯 가운데 넷 이상; 모래이므로 V-frame 은 쓰지 않음, 여러 양 설계 38.2절과 동일). Part 2 (6절 ACWM 칸) 는 ACWM `ind_test` 에서 G1–G3 (다섯 가운데 넷 이상) 와 `V-read`.

### 34.2 Pre-value verdict rules (seed 하나, 예비)

Part 1 (ACWM 맞춤 `sand_sim`, 판정 양 `a ∈ {2.0, far}`, `far` 는 20·30.4절로 최종 선정된 먼 판정 양, step 4–12 `R̄_a`) 과 Part 2 (6절 ACWM 원본 Push Sand test 칸) 를 따로 판정한다. 표시 문턱은 5절과 동일 (0.10, 0.05, 같은 episode 짝 bootstrap, `default_rng(0)`, 10,000 번, 95 %).

| 판정 | 칸과 양 | 참 | 거짓 | 가르지 못함 |
|---|---|---|---|---|
| `H-TF-match` (multi, single 각각) | Part 1, `a ∈ {2.0, far}`: `R̄_a(R-TF) − R̄_a(PT-C)` | TF 가 더 지킨다 | 다르지 않다, 또는 TF 가 덜 지킨다 | 그 밖 (또는 gate 실패 시 읽지 않음) |
| `H-TF-hold-M` (multi, single 각각) | Part 1, `a ∈ {2.0, far}`: `R̄_a(R-TF) − R̄_a(PT-C)` | TF 가 더 지킨다, 또는 다르지 않다 | TF 가 덜 지킨다 | 그 밖 (또는 gate 실패 시 읽지 않음) |
| `H-width-TF-M` | Part 1, `a ∈ {2.0, far}`: `R̄_a(R-TF multi) − R̄_a(R-TF single)` | multi 가 더 지킨다 | 다르지 않다, 또는 multi 가 덜 지킨다 | 그 밖 |
| `H-model-TF-M` | Part 1, `a ∈ {2.0, far}`: `R̄_a(R-TF multi) − R̄_a(DINO-WM multi)` | R-TF 가 더 지킨다 | 다르지 않다, 또는 R-TF 가 덜 지킨다 | 그 밖 |
| `H-TF-A` (multi, single 각각) | Part 2 (ACWM 칸): `R̄(R-TF) − R̄(PT-C)` | TF 가 더 지킨다 | 다르지 않다, 또는 TF 가 덜 지킨다 | 그 밖 (또는 ACWM gate 실패 시 읽지 않음) |
| `H-TF-hold-A` (multi, single 각각) | Part 2 (ACWM 칸): `R̄(R-TF) − R̄(PT-C)` | TF 가 더 지킨다, 또는 다르지 않다 | TF 가 덜 지킨다 | 그 밖 |

- 2.0 배와 `far` 의 판정이 갈리면 5절대로 둘을 따로 적고 하나로 묶지 않는다.
- Part 2 에도 `H-width-TF-A`, `H-model-TF-A` 를 같은 표에 적고, 33절의 접촉 단서 (`"원본의 범위 밖 시험은 접촉도 많다 (0.99 대 0.81)"`) 와 6절의 학습 data 출처 문장을 붙인다. 24절의 C1 단서와 4절의 떨어짐 단서도 최종 장면에 해당하면 동일하게 붙인다.
- 서술: 나머지 시험 양 (0.5, 1.25 배 등), one step `R̄`, 4절의 B·C·D, 32절의 접촉 episode 대 비접촉 episode `R̄` 분리 값.

### 34.3 Companion clues: in-range size bias b and movement ratio m (서술, 단서 규칙)

여러 양 설계 38.3절과 39절의 규칙을 동일하게 적용한다.

- 범위 안 크기 치우침 `b`: Part 1 은 행이 학습한 양마다 (multi 는 0.75, 1.0, 1.5 배, single 은 1.0 배), Part 2 는 ACWM `ind_test` 에서 `b = step 4–12 평균 ln(P_roll ÷ P_EncDec)` (부호 있음, `exp(b)` 배 함께) 를 여섯 행 (`R-TF multi/single`, `PT-C multi/single`, `DINO-WM multi/single`) 모두에서 계산한다.
- 움직임 비율 `m`: 표준화 전 DINOv2 token 공간에서 `m = Σ_{k=4..12} ||ẑ_k − ẑ_{k−1}||² ÷ Σ_{k=4..12} ||z_k − z_{k−1}||²` 를 `R-TF` 두 행과 짝 `PT-C` 두 행 모두에서 양마다 계산하고, copy (frame 3 고정) 의 `R̄` 와 `e` 도 함께 적는다.
- 단서 붙임 규칙 (값 전, `R-TF 대 PT-C` 견줌 칸에 적용):
  1. 표시가 "TF 가 더 지킨다" 이고, 그 행의 학습 양 모두 (Part 2 는 `ind_test`) 에서 `b(R-TF) > 0` 이며 `b(R-TF) > b(PT-C)` 이면 `"범위 안에서 크게 그리는 치우침과 가르지 않음"` 을 붙인다.
  2. 표시가 "TF 가 더 지킨다" 이고, `R-TF` 의 `m` 이 판정 양 또는 학습 양 가운데 하나라도 0.5 아래이면 `"덜 움직여 양이 남는 것과 가르지 않음"` 을 붙인다.

### 34.4 Checks and predictions added

- 시험: `V-pair-TF` (`R-TF` 와 같은 학습 양의 `PT-C` seed 0 config 가 학습 방식·시각·card 만 다르고 처음 weight 와 batch 차례 bit 같음), `V-tf` (frame 4 loss bit 같음, frame 5 부터 실제 입력).
- 예측 (Designer, 34.0 을 본 뒤, Analyst 가 기록; 1–11 다음 번호 12–16):

| # | Quantity | 예상 |
|---|---|---|
| 12 | `R-TF multi` 와 `R-TF single` 이 모두 Part 1 gate 를 넘는다 | 65 % |
| 13 | `H-TF-match (multi)` 2.0 배 참 ("TF 가 더 지킨다") | 20 % |
| 14 | `H-TF-hold-M (multi)` 2.0 배 참 ("TF 가 더 지킨다" 또는 "다르지 않다") | 55 % |
| 15 | `H-width-TF-M` 2.0 배 참 (`R-TF multi` 가 `R-TF single` 보다 더 지킨다) | 70 % |
| 16 | `R-TF multi` 의 Part 1 학습 양 셋 (0.75, 1.0, 1.5 배) 치우침 `b` 가 모두 양수이고 짝 `PT-C multi` 보다 크다 | 55 % |

- Designer 의 까닭: 이 설계는 64 frame (9 step rollout `k = 4–12`) 이라 cloth W1 과 비슷한 짧은 창이다. cloth W1 에서 R1 이 gate 를 넘고 C 와 비슷하게 나왔으므로 `R-TF` 두 행의 gate 통과와 `H-TF-hold-M` 참 가능성을 절반 이상으로 본다 (예측 12, 14). 반면 multi 행의 `R̄` 자체가 높아 0.10 이상 더 지키기는 어렵고 (예측 13), cloth R1 처럼 양수 치우침 `b` 가 나타날 가능성이 절반 이상이다 (예측 16).
- 비용 어림: `R-TF` 두 행은 teacher forcing 이라 PT-C 의 절반 안팎 (각 2–4 시간, 3–4 GiB, 총 4–8 GPU 시간, 0 CU).
- 요청: Coder0/1 은 `R-TF` 두 행 학습·평가 (`b`, `m`, copy `R̄` 포함, 기존 통과 file 수정 금지), Engineer 는 `V-pair-TF`·`V-tf` 와 값 V, Hardware 는 최종 data 생성 뒤 네 행과 함께 투입, Analyst 는 예측 12–16 기록과 봉인 읽기 및 영상 비교 (`GT | PT-C multi | R-TF multi`).

## 35 Restart on gen_acwm_v10: the look against the original, the covered area, and the gates run again (2026-12-11T09:49:30 UTC, 사용자의 말 (사용자 요청) (Lab 을 거쳐), Lab 의 부탁, v10 의 data 와 model 의 값 전)

1–34절의 판정 꼴 (5절, 34.2), 판정 양의 규칙 (20, 25, 27절), 표시와 문턱은 바뀌지 않는다. 이 절은 v10 장면을 고르는 차례와 그 전에 넘을 확인을 정한다. 30.4 의 고름 차례 가운데 4 (frame 0 V-look 과 zoom V-look) 를 35.1 로 바꾼다.

### 35.0 Why, and exposure

- 2026-12-09T10:54Z 에 생성을 멈추었다 (Paper 가 본 차: 원본은 유체 표면처럼 그린 매끈한 막과 뭉친 굵은 덩어리, v3 는 낱알 점, 약한 응집, 약 3 배 덮음). Coder0 이 `gen_acwm_v10` 에서 렌더, 응집, 덮는 넓이를 고친다 (v9 는 고정). action 법과 camera 는 바꾸지 않는다.
- 노출: Designer 는 이 절을 쓰기 전에 v3 의 두 장면 (r0.035_L1_mu0.5, r0.05_L2_mu1.0) 의 smoke 값을 보았다. 장면의 값이고 model 의 값은 아니다.
  - 1.0 배 frame 0 모래 pixel 의 중앙값은 4,774.5 와 4,658 (원본 ind_train 4,719 에 대해 1.012, 0.987) 이다.
  - 2.2 배는 10,275 와 9,833.5 (원본 ood_test 10,158 에 대해 1.012, 0.968) 이다.
  - v3 의 접촉 gate 값 (Lab 의 기록, F_c 0.616–0.675 대 원본 0.799) 도 보았다.
- 읽기: 지금의 mask 로 센 frame 0 의 pixel 수는 v3 에서도 원본과 4 % 안이었다. Paper 의 "3 배" 가 어느 frame 의 무엇을 본 값인지는 기록에 없다. frame 0 의 pixel 수만 보면 v3 도 넘는다. 이 때문에 35.2 에 모래가 덮은 범위 (빈틈을 메운 넓이) 와 끝 frame 을 더한다.

### 35.1 V-look-acwm (두 사람이 따로 봄, 고름의 조건)

- 그림 (Coder0 의 나란히 그리는 도구, 원본 | 우리):
  - 2.2 의 calibration 20 episode (원본 ind_train 의 action 을 바꾸지 않고 다시 씀, 1.0 배): frame 0, 12, 32, 63.
  - 같은 20 episode 의 frame 0 과 frame 32 를 같은 자리에서 3 배로 키운 그림 (30.4 의 zoom).
  - 2.2 배: 우리 smoke 의 a220 과 원본 ood_test 의 앞 20 episode 의 frame 0 과 63 (action 이 달라 짝은 아님).
- 두 항목을 따로 적는다. 항목마다 "같은 꼴" 또는 "다른 꼴" 과 한두 줄의 까닭을 쓴다.
  1. 표면: 모래가 매끈한 막으로 보이는가, 낱알 점으로 보이는가 (색, 결, 가장자리).
  2. 덩어리: 밀린 뒤 모래가 뭉친 덩어리로 남는가, 흩어진 알갱이로 넓게 흩어지는가 (frame 12–63).
- 통과: Analyst 와 Engineer 둘 모두 두 항목에서 "같은 꼴" 이고, 35.2 의 넓이 비를 넘는다.
- 차례: 두 사람은 자기 기록을 잠근 (읽기 전용, sha 를 Lab 에 알림) 뒤 상대의 기록을 연다 (28절과 같은 법). 넓이 비의 값은 자기 기록을 잠근 뒤에 본다.
- 사용자: 통과한 장면의 그림을 Lab 이 사용자에게 보인다 (water_acwm_match 24절과 같은 법). 생성과 학습은 그 답을 기다리지 않는다. 사용자가 "다르다" 고 하면 그 장면의 data 는 판정에 쓰지 않고, 고쳐 만드는 것은 새 절로 정한다.

### 35.2 Covered area against the original (고름의 조건)

- mask: 지금의 모래 mask (12절, B − R > 60 이고 B > 150). 원본과 우리 frame 에 같은 code 를 쓴다.
- 두 넓이 (frame 하나마다):
  - A_px: mask 의 pixel 수.
  - A_ext: mask 를 5 × 5 정사각 요소로 닫고 (closing), 20 pixel 보다 작은 조각을 지우고, 안쪽의 빈 곳을 메운 넓이. 모래가 덮은 범위다. 점으로 흩어진 모래는 A_px 보다 A_ext 가 크다.
- 비와 띠 (중앙값 ÷ 중앙값):

| 비 | 우리 | 원본 | 띠 |
|---|---|---|---|
| A_px, frame 0, 1.0 배 | calibration 20 episode | ind_train 의 중앙값 4,719 | 0.90–1.10 |
| A_px, frame 0, 2.2 배 | smoke 의 a220 | ood_test 의 중앙값 10,158 | 0.90–1.10 |
| A_ext, frame 0, 1.0 배 | calibration 20 episode | 같은 20 episode | 0.80–1.25 |
| A_ext, frame 63, 1.0 배 | calibration 20 episode | 같은 20 episode | 0.80–1.25 |

- Lab 의 띠 (0.8–1.25) 를 A_px 에서 0.90–1.10 으로 좁힌 까닭: 3절에서 양은 frame 0 의 넓이이고 1.0 배는 원본의 중앙값이다. A_px 가 1.25 면 우리 1.0 배가 원본의 1.25 배 양이 되어, 6절의 ACWM 칸 (원본 ind_test) 이 single 행의 학습 양에서 벗어난다. 2.2 의 calibration 도 같은 10 % 를 썼고, 넓이 맞춤 (16절의 2) 은 3 % 안으로 맞추므로 이 띠는 넘기 어렵지 않다.
- A_ext 에 Lab 의 띠를 쓴 까닭: 닫는 요소의 크기에 따라 값이 바뀌고 원본의 기준 값이 아직 없다. 이 비는 "몇 배 덮는가" 를 겨눈 것이라 넓은 띠로도 3 배 같은 차는 잡힌다.
- frame 63 을 더한 까닭: 약한 응집으로 밀린 모래가 넓게 흩어지면 frame 0 이 같아도 끝 frame 에서 덮는 넓이가 커진다. 같은 action 의 20 episode 라 frame 63 의 견줌이 짝을 이룬다.
- 서술: A_px ÷ A_ext (메운 비) 를 원본과 우리 모두 적는다. 양 아홉마다 A_px 와 A_ext 를 적는다.

### 35.3 Gates run again on v10

v3 와 v6 의 확인 결과는 v10 에 쓰지 않는다. 아래를 v10 의 장면마다 다시 한다.

| 확인 | 규칙 | v10 에서 |
|---|---|---|
| 생성 시간 | 8절 (인코딩 포함 24 시간 안), 생성할 host 에서 bench | 다시 (렌더가 바뀌어 느려질 수 있음) |
| V-color | 12절 (모래와 탁자 색의 중앙값, 채널마다 10 안) | 다시 (렌더가 바뀜) |
| V-cam | 2.3 | 다시 |
| V-mask | 7절 (양 아홉의 smoke, 상관 0.9 이상) | 다시 (렌더가 바뀌면 mask 가 보는 것이 바뀜) |
| V-settle | 18절 (판이 먼 상태의 frame 0–3, 2 % 안) | 다시 |
| V-amount | 16절의 2, 18절 (두 변의 차 1 이하) | 다시 (넓이 맞춤을 v10 으로 다시 함) |
| V-count | 7절 | 다시 |
| V-handoff | 21절 | 마찰 나눔을 쓸 때만 |
| V-action | 2.1 과 25절의 탁자 밖 비 규칙 | 다시 (action code 는 같음, smoke 에서 기록) |
| C1-contact | 30.2 의 (가) 와 32절의 원본 대비 | 다시 |
| C2-contact | 32절 (1.0 배에서 2.2 배로의 E_c 증가가 원본 +0.18 과 0.10 안) | 다시 |
| 넓이 비 | 35.2 | 새로 |
| V-look-acwm | 35.1 | 새로 (28절과 30.4 의 4 를 바꿈) |
| 먼 판정 양 | 20, 25절 (판 겹침 10 이상인 episode 비 0.25 이하인 가장 큰 양) | 고른 장면의 smoke 로 다시 |
| C1 (끝 ÷ frame 0) | 23, 24절의 c1.json | 고른 장면으로 다시, 24절의 단서 규칙 |
| V-acwm | 13절 | 다시 하지 않음 (평가 code 의 확인, data 와 무관) |
| V-decode | 여러 양 설계 34절 | 측정 decoder 를 학습한 뒤 |

- 고름 차례 (30.4 를 바꿔 읽음, 앞에서부터, 넘지 못한 장면은 뺌):
  1. Coder0 이 v10 의 후보 장면 목록 (렌더 설정, 응집, r, L, 마찰) 을 값 전에 Lab 과 Designer 에게 알린다. 목록은 그 뒤 늘리지 않는다.
  2. 생성 시간.
  3. smoke 의 V-color, V-cam, V-mask, V-settle, V-amount, V-count, V-action.
  4. C1-contact 와 C2-contact.
  5. 35.2 의 넓이 비.
  6. 35.1 의 V-look-acwm.
  7. 남은 장면이 둘 이상이면 C1 중앙값이 1.23 에 가까운 것 (30.4 의 5 와 같음).
- 모든 후보가 떨어지면 Lab 에 알리고 생성하지 않는다. 새 후보는 새 절로 정한다.

### 35.4 Rows, amounts, data

- 행은 5절과 34절대로 여섯이다: DINO-WM, PT-C, R-TF 각각 single 과 multi, seed 0. recipe, gate, 짝 (34.1) 은 바뀌지 않는다.
- 판정 양: 2.0 배와 먼 판정 양이다. 먼 판정 양은 20절의 규칙을 v10 의 smoke 에 써서 정한다. 3.0 배가 그 규칙 (겹친 episode 비 0.25 이하) 을 넘으면 3.0 배로 판정하고, 넘지 못하면 2.5, 2.2 배의 차례로 내려간다 (20, 25절). 판정 문장의 까닭 글은 27절의 꼴에 v10 의 비를 넣는다. 6절의 ACWM 원본 test 칸은 따로 판정한다.
  - Lab 의 부탁은 "2.0 배와 3.0 배" 였다. 20절의 규칙을 두는 까닭: 양은 frame 0 의 넓이라 v10 에서도 3.0 배 더미의 반 폭 (약 1.65) 은 같고, 판의 시작 반지름 (1.6–2.0) 도 같다. v6 의 3.0 배는 겹친 episode 가 0.84 였다. 렌더와 응집을 고쳐도 이 겹침은 크게 바뀌지 않을 것으로 본다 (어림).
- data 의 수는 3절과 29절대로다 (학습 a100 900, a075 300, a150 300; 시험 양 아홉 × 50; decoder 양 아홉 × 150).
- 예측 5 와 같은 읽기 (20절의 끝) 를 v10 에도 쓴다.

### 35.5 What counts as nothing

- v3 의 열두 장면 (`runs/sand_sim/acwm_scenes_v3/`, `scenes_all12.sha256` 50dde9d4) 과 v6 의 생성 data (지운 HF dataset `hanbin5/sand-sim-acwm`, 이 머신의 `data_ssd/sand_acwm`) 는 장면 고름, gate, 측정 decoder, 학습, 판정, 서술 어디에도 쓰지 않는다. 문턱을 정하는 근거로도 쓰지 않는다 (35.0 에 적은 노출은 남김).
- 이 머신의 v6 data 는 지우지 않는다 (30절과 같음).
- 예측 9–11 (30.6) 은 v3 와 v6 장면을 두고 한 예측이라 "읽지 않음 (35절, 그 장면은 셈하지 않음)" 이다. v10 의 예측은 아래 35.7 과 Analyst 의 새 기록이다.

### 35.6 Hosts

- 장면 시험과 생성: 이 머신의 GPU 1, host1, host2, host4. host0, host3, host5 와 이 머신의 GPU 0 (사용자가 씀) 은 쓰지 않는다.
- 8절의 생성 시간 규칙은 생성할 host 에서 bench 한 값으로 본다 (host 마다 GPU 가 다름).
- 6절의 ACWM 칸 평가는 이 머신의 GPU 1 에서 한다.

### 35.7 Predictions (Designer, 35.0 의 값을 본 뒤, Analyst 가 기록한다)

| # | Quantity | 예상 |
|---|---|---|
| 17 | v10 의 후보 가운데 하나 이상이 35.3 의 1–6 을 모두 넘는다 | 50 % |
| 18 | 고른 장면이 C1-contact 를 넘는다 (35.3 의 4) | 45 % |
| 19 | 처음 V-look-acwm 에서 두 사람이 두 항목 모두 "같은 꼴" | 40 % |
| 20 | 고른 장면의 먼 판정 양이 3.0 배가 아니다 | 85 % |
| 21 | 고른 장면의 C1 중앙값이 1.07 이상 (24절의 단서가 붙지 않음) | 45 % |

- 까닭: 응집을 높이면 뭉친 덩어리가 판에 밀려 원본처럼 갈고리 꼴로 넓어질 수 있다. v3 의 접촉 F_c 는 원본보다 0.12–0.18 낮았고, 렌더와 응집만으로 그 차가 닫힐지는 반반으로 본다. 3.0 배의 겹침은 넓이와 시작 반지름이 정하므로 바뀌지 않을 것으로 본다.

### 35.8 Limits added

15. v10 의 렌더 (유체 표면) 와 응집은 원본의 그림을 보고 맞춘 값이다. 원본이 FleX 의 어떤 렌더와 응집을 썼는지는 모른다 (한계 2).
16. 35.2 의 A_ext 는 닫는 요소의 크기 (5 × 5) 와 작은 조각의 문턱 (20 pixel) 에 따라 바뀐다. 원본과 우리에 같은 값을 써서 견줌에만 쓴다.
17. 35.1 의 V-look-acwm 은 사람의 눈으로 정한 조건이다. 두 사람이 따로 보고 잠그지만, 문턱의 숫자는 없다.

## 36 Corrections to 35: prediction 18, the start-radius fallback, and the order of the area ratio and the look (2026-12-11T09:52:40 UTC, Analyst 의 짚음 (predictions_v10.md 14917fa2), v10 의 data 와 model 의 값 전)

1–35절의 판정 꼴, 판정 양의 규칙, 문턱, 띠는 바뀌지 않는다. 35절의 세 곳을 이 절로 바꿔 읽는다.

- 예측 18 (Designer 의 잘못): 35.3 의 차례로는 고른 장면이 이미 4 를 넘었으므로, 35.7 의 18 은 늘 맞음이 된다. 뜻은 "v10 의 후보 가운데 하나 이상이 35.3 의 1–4 를 넘는다" 였다. 그 뜻이면 18 은 17 (1–6 을 모두 넘음) 보다 작을 수 없는데, 35.7 은 18 45 %, 17 50 % 로 적었다. 두 값을 아래로 고친다 (v10 의 값 전).

| # | Quantity | 예상 (35.7 의 값) |
|---|---|---|
| 17 | v10 의 후보 가운데 하나 이상이 35.3 의 1–6 을 모두 넘는다 | 35 % (50 %) |
| 18 | v10 의 후보 가운데 하나 이상이 35.3 의 1–4 를 넘는다 | 50 % (45 %) |

  - 까닭: 접촉 (v3 는 열두 장면 모두 판정 양에서 떨어짐) 을 반반으로 보고, 그 뒤 넓이 비와 두 사람의 눈 (예측 19, 40 %) 을 함께 넘을 가능성을 곱하면 17 은 18 보다 꽤 작다.
- 시작 반지름 (30.3, 32절의 "따진다"): v10 에서는 시작 반지름을 양에 맞추지 않는다. C2-contact 를 넘지 못한 장면은 35.3 의 차례대로 뺀다. 까닭: 이번 다시 시작의 목적은 원본의 모습에 맞춤이다. 시작 반지름을 바꾸면 action 법이 원본 (2.1) 과 6절의 ACWM 칸 (원본 action) 에서 멀어진다. 20절의 먼 판정 양의 규칙도 원본 법의 시작 반지름을 바탕으로 한다. 모든 후보가 C2-contact 하나로만 떨어지면 Lab 에 알리고, 시작 반지름을 바꿀지는 새 절로 값 전에 정한다.
- 넓이 비와 V-look-acwm 의 차례 (35.3 의 5 와 6): 1–4 를 넘은 장면은 모두 35.1 의 그림을 두 사람에게 보낸다. 넓이 비 (35.2) 는 같은 때 내되, 두 사람이 자기 V-look 기록을 잠근 뒤에 그 값을 본다. 그림을 받았다는 것만으로 넓이 비의 넘음을 알 수 없게 한다 (Analyst 의 제안). 통과는 35.1 과 35.2 를 모두 넘는 것으로 바뀌지 않는다. 넓이 비에서 떨어질 장면도 보게 되어 눈의 일이 늘 수 있다.

## 37 Hosts: this machine's GPU 1 only (2026-12-11T09:56:05 UTC, Lab 의 고침, v10 의 data 와 model 의 값 전)

1–36절의 판정 꼴, 판정 양의 규칙, 문턱, 띠는 바뀌지 않는다. 35.6 을 이 절로 바꿔 읽는다.

- 사실 (Lab): 사용자의 2026-12-10 규칙 (remote host 에서 더 실행하지 않음) 이 이어진다. 35.6 의 host1, host2, host4 는 Lab 이 잘못 적어 보낸 것을 Designer 가 그 목록을 옮겨 적었다.
- 정함:
  - 장면 시험, smoke, 생성, 측정 decoder, 여섯 행의 학습과 평가, 6절의 ACWM 칸 평가는 모두 이 머신의 GPU 1 (RTX 3090) 에서 한다. remote host 와 GPU 0 (RTX 3090 Ti, 사용자가 씀) 은 쓰지 않는다.
  - card: 여섯 행의 학습과 평가, 측정 decoder 는 모두 같은 card (GPU 1 의 RTX 3090) 다. 34.1 의 짝 (R-TF 와 PT-C 의 처음 weight 와 batch 차례 bit 같음) 도 같은 card 에서 본다.
  - 8절의 생성 시간 규칙 (24 시간 안) 은 GPU 1 에서 bench 한 값으로 본다. GPU 1 은 생성과 학습을 차례로 하므로, 생성이 GPU 1 을 오래 차지하면 Lab 이 차례를 정한다.
- 서술: 6절의 ACWM 으로 학습한 DINO-WM 과 PT-C 의 저장 값 (다른 dataset result 2절) 은 다른 card 에서 낸 값일 수 있다. 이 값은 판정에 쓰지 않으므로 card 의 차는 판정에 닿지 않는다.

## 38 The v10 candidate list, the surface item of V-look-acwm, and Coder0's readings (2026-12-11T10:01:28 UTC, Coder0 의 알림 (README_gen_acwm_v10.md, render_gap_v10.md), v10 의 값 전)

1–37절의 판정 꼴, 판정 양의 규칙, 문턱, 띠는 바뀌지 않는다. 35.1 의 항목 1 의 글을 이 절로 바꿔 읽는다.

- 노출: Designer 는 `render_gap_v10.md` 의 장면 값 (frame 0 모래 안쪽의 3 × 3 high-pass 밝기 표준편차: 원본 Push Sand 8.1, 원본 Pour Water 0.8, v3 22–28; v3 a100 smoke 의 끝 ÷ 처음 pixel 비 0.96) 을 보았다. v10 의 값과 model 의 값은 없다.

### 38.1 Candidate list (35.3 의 1)

- 받는다. 마찰 1.0, FleX 유체 입자 장면 (36), 점 렌더 여덟 (간격 {0.055, 0.033} × 층 {2, 4} × {a: 점성 2, 응집 0.025; b: 점성 30, 응집 0.1}) 과, s55_L4_b 에 유체 표면 렌더를 쓴 s55_L4_b_surface 하나, 모두 아홉이다. 이 목록은 늘리지 않는다.
- 두 렌더를 함께 두는 까닭: 35.0 의 "원본은 유체 표면 렌더" 는 Paper 의 그림 읽기였다. Coder0 의 측정으로는 원본의 결 (8.1) 이 원본 Pour Water 의 유체 표면 (0.8) 보다 10 배 거칠다. 어느 쪽이 원본과 같은 꼴인지는 V-look-acwm 이 가른다.
- 아홉이 모두 떨어지면 35.3 의 끝대로 Lab 에 알리고, 새 후보는 새 절로 정한다.

### 38.2 The surface item of V-look-acwm (35.1 의 항목 1 을 바꿈)

- 35.1 의 항목 1 은 "매끈한 막인가, 낱알 점인가" 라고 원본의 꼴을 미리 적었다. 이 꼴이 틀렸을 수 있으므로 (38.1), 항목 1 을 아래로 바꾼다.
  1. 표면의 결: 우리 모래의 결 (점의 크기와 빽빽함, 점 사이 틈, 광택, 가장자리) 이 원본과 같은 꼴인가.
- 항목 2 (덩어리), 통과 조건, 잠금 차례는 바뀌지 않는다.
- 서술: 후보마다 Coder0 의 결 측정 (frame 0 모래 안쪽의 3 × 3 high-pass 밝기 표준편차, 원본과 같은 code) 을 적는다. gate 는 아니다 (원본과 v3 의 값을 본 뒤라 문턱을 정하지 않음). 두 사람은 이 값도 자기 V-look 기록을 잠근 뒤에 본다.

### 38.3 Coder0's readings of 35

- mask 는 원본과 우리 모두 mp4 인코딩을 거친 frame 에서 센다. 받는다 (원본의 기준 4,719 와 10,158 도 mp4 frame 의 값이고, 접촉 gate 와 같다).
- "smoke 의 a220" 은 smoke 와 같은 seed 의 20 episode 를 sheet 도구가 다시 생성한다. 받는다. 같은 GPU 에서도 frame 이 bit 까지 같지 않을 수 있다 (FleX). A_px 의 2.2 배 비는 sheet 가 다시 만든 20 episode 로 낸다.
- 3 배 zoom 은 `sand_acwm_videos.py` 의 고정 자리다. 받는다.
- A_ext 의 조각은 8-연결, 안쪽 빈 곳은 그림 가장자리와 이어지지 않은 빈 곳이다. 받는다. 원본의 큰 더미 가운데 빈 곳도 넓이에 들어가지만, 원본과 우리에 같은 code 를 쓴다.
- 두 사람이 잠근 뒤에 볼 값: `sheet/areas/areas.json` 과 함께 `c1` 단계의 출력과 38.2 의 결 측정. c1 (끝 ÷ 처음 pixel) 은 frame 63 의 A_ext 비와 가까운 양이라 같이 가린다.
- host: README 의 "이 머신의 GPU 1, host1, host2, host4 (35.6)" 는 37절대로 이 머신의 GPU 1 만으로 읽는다.

### 38.4 Limits added

18. 장면 36 은 설정으로 바꿀 수 없는 값이 v3 와 다르다: damping 0 (v3 0.14), solver 반복 4 (v3 12), vorticity confinement 40, adhesion 0, surface tension 0. 원본이 이 값을 썼는지는 모른다. 반복이 적어 입자 사이 제약이 덜 맞을 수 있고, 그 영향은 V-settle, V-count, V-amount 가 본다.

## 39 Hosts again: host0, 1, 2, 4, 5 and both local GPUs; card rules for scenes, generation, and the six rows (2026-12-11T10:41:48 UTC, 사용자의 말 (사용자 요청) (Lab 을 거쳐), Lab 의 물음, v10 의 data 와 model 의 값 전)

1–38절의 판정 꼴, 판정 양의 규칙, 문턱, 띠는 바뀌지 않는다. 37절 (이 머신의 GPU 1 만) 은 이 절로 바꾼다. host3 은 쓰지 않는다.

- 쓸 card: host0, host1, host2, host4, host5 의 RTX 3060 다섯, 이 머신의 GPU 0 (RTX 3090 Ti) 과 GPU 1 (RTX 3090).
- 사실: FleX 는 같은 머신, 같은 seed 에서도 frame 8 부터 frame 이 다르다 (2026-11-26 cloth 재생성에서 확인). 평가 값은 card 종류에 따라 1e-4 크기로 다를 수 있다 (Engineer 기록 ptc_other 79절, multi_amount 80절: 3060 과 3090 계열 사이).

### 39.1 Scene candidates (Lab 의 (a))

- 후보 하나의 모든 단계 (colors, vcam, settle, tuneamt, bench, smoke, contactgate, c1, texture, sheet) 는 한 card 에서 한다. 넓이 맞춤의 알갱이 수가 그 card 의 가라앉힘으로 정해지고, 뒤의 확인이 그 수를 쓰기 때문이다.
- 후보마다 그 후보를 실행한 card 에서 gate 를 읽는다. 후보끼리 card 가 달라도 된다. FleX 의 frame 은 같은 card 에서도 같지 않으므로, card 의 차는 이 흔들림과 같은 종류로 본다. 각 후보의 card 를 `scene.json` 과 run 기록에 적는다.
- 35.3 의 7 (C1 이 1.23 에 가까운 것) 은 다른 card 의 후보끼리 견줄 수 있다. 두 후보의 C1 차가 0.02 안이면 (12절의 "같은 거리") card 의 차로 가를 수 없으므로, 12절대로 넓이 비, 그래도 같으면 빠른 쪽으로 고른다.
- 8절의 생성 시간 규칙은 후보를 실행한 card 의 bench 로 본다. 생성은 여러 card 로 나눌 수 있으므로 (39.2), 이 규칙은 너무 느린 장면을 빼는 데만 쓴다.

### 39.2 Generation across cards (Lab 의 (b))

- 한 data set 을 여러 card 와 여러 card 종류로 나누어 생성해도 된다. 한 종류의 card 가 꼭 필요하지는 않다. 아래를 지킨다.
  1. 나눔: 각 (split, 양) group 의 episode 를 모든 생성 card 에 같은 비로 나눈다 (group 안의 episode 번호를 card 수로 돌려 가며 나눔). 한 양이나 한 split 이 한 card 에 몰리면 card 의 차가 양의 차나 학습과 시험의 차와 섞인다.
  2. 29절의 "multi 의 1.0 배 300 = single 900 의 앞 300" 은 바뀌지 않는다. 앞 300 도 1 의 나눔을 따른다.
  3. 측정 decoder split (양 아홉 × 150) 도 같은 법으로 나눈다.
  4. episode 마다 생성 card 와 host 를 metadata 에 적는다.
  5. card 마다 그 card 가 생성한 episode 로 확인한다 (생성 기록에서 CPU 로): (split, 양) 마다 frame 0 의 넓이가 V-amount (16절의 2, 5 % 안), 생성 기록의 V-count 와 판이 먼 상태의 V-settle. 넘지 못한 card 의 episode 는 넘은 card 에서 다시 생성한다.
  6. 서술: card 마다 (split, 양) 의 frame 0 A_px 중앙값을 적는다.

### 39.3 The six rows (Lab 의 (c))

- 판정의 견줌은 여섯 행 모두를 하나로 엮는다 (multi 와 single, PT-C 와 DINO-WM, R-TF 와 PT-C, R-TF 와 DINO-WM). 이 때문에 "견주는 두 행이 같은 card 종류" 를 지키려면 여섯 행 모두가 같은 종류여야 한다. Lab 의 안 (3060 다섯 + 이 머신의 card 하나) 은 한 행이 다른 종류가 되어, 그 행이 든 견줌이 card 종류로 갈린다. 아래로 정한다.
  - 학습: 여섯 행 모두 RTX 3060 에서 한다. 3060 은 다섯이므로 다섯 행이 먼저 시작하고, 남은 한 행은 처음 끝난 3060 에서 시작한다. 남는 행은 R-TF 의 한 행으로 한다 (teacher forcing 이라 짧다, 34.4 의 어림).
  - 34.1 의 짝 (R-TF 와 PT-C, 처음 weight 와 batch 차례 bit 같음) 은 같은 3060 종류에서 보며, V-pair-TF 는 바뀌지 않는다.
  - token cache: 각 family 의 cache 는 card 하나에서 한 번 만들고, 같은 file (같은 sha) 을 그 family 를 학습하는 host 에 옮긴다. host 마다 다시 encode 하지 않는다.
  - Part 1 평가 (우리 생성 data 의 판정): 여섯 행 모두 RTX 3060 에서 한다 (학습한 host 의 학습 뒤 평가로 해도 된다).
  - Part 2 평가 (6절의 ACWM 칸): ACWM 원본 frame 과 `train_sand_h1f5` 가 이 머신에 있으므로, 여섯 행 모두 이 머신의 GPU 1 (RTX 3090) 에서 한다. Part 1 과 Part 2 의 판정은 따로라, 각 판정 안의 견줌은 한 card 종류 안에 있다.
  - 측정 decoder: 하나를 학습해 여섯 행 모두의 Part 1 측정에 쓴다. 모든 행이 같은 decoder file 을 쓰므로, decoder 를 학습한 card 는 행 사이의 견줌에 닿지 않는다. 비는 card 어디서나 학습해도 된다 (Lab 의 "decoder 는 그 행들의 card 종류" 는 필요하지 않다). decoder 로 그리는 일은 각 평가의 card (Part 1 은 3060) 에서 한다.
- 이 머신의 GPU 0 과 GPU 1 은 장면 시험, 생성, 측정 decoder, Part 2 평가에 쓴다.
- card 와 host 는 run 기록과 result 의 앞 절에 적는다.

### 39.4 Limits added

19. 생성은 여러 card 종류에서 나누어 했다 (39.2). card 의 차는 양과 split 에 고르게 나누었지만, 그 크기는 따로 확인하지 않았다 (39.2 의 6 이 서술).
20. 학습과 Part 1 평가는 3060, Part 2 평가는 3090 이다. Part 1 과 Part 2 의 값을 서로 견줄 때는 card 종류가 다르다 (서술에만 해당).

## 40 host0 out: four 3060s and the six-row schedule (2026-12-11T10:46:28 UTC, 사용자가 host0 을 다른 일에 씀 (Lab 을 거쳐), Lab 의 부탁, v10 의 data 와 model 의 값 전)

1–39절의 판정 꼴, 판정 양의 규칙, 문턱, 띠는 바뀌지 않는다. 39절의 card 수를 이 절로 바꿔 읽는다.

- 쓸 card: host1, host2, host4, host5 의 RTX 3060 넷, 이 머신의 GPU 0 (RTX 3090 Ti) 과 GPU 1 (RTX 3090). host0 과 host3 은 쓰지 않는다.
- 39절에서 바꿔 읽는 줄:
  - 머리의 "host0, 1, 2, 4, 5" 와 card 목록의 "RTX 3060 다섯" 은 "host1, 2, 4, 5 의 RTX 3060 넷" 으로 읽는다.
  - 39.3 의 "3060 은 다섯이므로 다섯 행이 먼저 시작하고, 남은 한 행은 처음 끝난 3060 에서 시작한다. 남는 행은 R-TF 의 한 행으로 한다" 는 아래 차례로 바꾼다.
  - 39.1, 39.2 의 장면 시험과 생성은 위의 여섯 card 에서 한다. 39.2 의 나눔 규칙은 바뀌지 않는다.
- 여섯 행의 차례 (모두 3060, 39.3 의 card 규칙은 바뀌지 않음):
  1. 먼저 넷을 함께 시작한다: PT-C multi, PT-C single, DINO-WM multi, DINO-WM single. 학습이 긴 행 (PT-C 61,170 step, 3060 에서 약 6.7 시간) 을 먼저 시작한다.
  2. 처음 비는 3060 에서 R-TF multi, 그다음 비는 3060 에서 R-TF single 을 시작한다. R-TF 는 teacher forcing 이라 짧다 (34.4 의 어림). multi 가 먼저인 까닭은 R-TF multi 가 판정 넷 (H-TF-match, H-TF-hold-M 의 multi, H-width-TF-M, H-model-TF-M) 에 들고, single 은 둘에만 들기 때문이다.
  3. 34.1 의 짝 (R-TF 와 PT-C 의 처음 weight 와 batch 차례 bit 같음) 은 시작 시각과 상관없이 V-pair-TF 로 본다.
- Part 1 평가는 각 행의 3060 에서 학습 뒤에 하고, Part 2 평가와 측정 decoder 는 39.3 대로 이 머신의 GPU 에서 한다.
- 한계 19 와 20 은 바뀌지 않는다.

## 41 The mp4 encoder, host ids, and a stopped candidate on GPU 0 (2026-12-11T10:56:43 UTC, Engineer 의 기록 27절 (d88aa7b8), Lab 의 결정, v10 의 data 와 model 의 값 전)

1–40절의 판정 꼴, 판정 양의 규칙, 문턱, 띠는 바뀌지 않는다. 39.2 의 생성 card 를 이 절로 바꿔 읽는다.

- 사실 (Engineer): remote host 의 mp4 인코딩은 ffmpeg 4.2.2-static, 이 머신은 ffmpeg 8.0.1 이다. 둘 다 libx264, crf 18 이다. 모래 mask, 접촉, 넓이는 mp4 를 거친 frame 에서 센다 (38.3). remote host 는 모두 hostname 이 "remote host" 다.

### 41.1 Encoder

- 장면 시험 (39.1): 후보마다 실행한 host 의 encoder 를 쓰고, encoder 이름과 판을 `scene.json` 에 적는다. encoder 의 차는 card 의 차와 같은 흔들림으로 보고, gate 는 후보마다 그 encoder 의 frame 으로 읽는다.
- 생성 (39.2 를 바꿈): 본 생성 (학습, 시험, decoder split) 은 이 머신의 GPU 0 과 GPU 1 에서만 한다. 두 card 는 같은 encoder (ffmpeg 8.0.1) 를 쓰므로 data 의 encoder 는 하나다. 39.2 의 나눔 (각 (split, 양) group 을 두 card 에 같은 비로), card 마다의 확인, episode 마다의 card 기록은 바뀌지 않는다. remote host 로는 생성한 data 를 한 번 옮긴다.
- 서술: 고른 장면을 remote host 에서 시험했으면, 생성한 data 에서 35.2 의 A_px (frame 0, 1.0 배와 2.2 배의 시험 split, 원본 중앙값 대비) 를 다시 내어 장면 시험의 값과 함께 적는다. gate 는 아니다 (39.2 의 5 가 생성 쪽 확인).

### 41.2 Host ids

- remote host 의 hostname 이 같으므로, 기록에는 launcher 가 정한 환경 변수의 host id (host1, host2, host4, host5, local) 를 적는다. 39.1 의 `scene.json` 과 39.2 의 episode metadata 의 host 는 이 id 다. Hardware 의 run 기록은 GPU uuid 마다 host id 를 적는다.

### 41.3 A candidate stopped by other work on GPU 0

- 사용자가 GPU 0 에서 llama-server 를 시작해 후보가 멈추면, 그 멈춤은 `ERROR_<단계>` 이고 gate 의 결과가 아니다. 그 후보는 비는 card 에서 첫 단계부터 다시 한다 (39.1: 한 후보는 한 card). 멈춘 run 의 출력은 고름에 쓰지 않는다.
- 본 생성 가운데 GPU 0 의 일이 멈추면, 멈춘 episode 를 같은 seed 로 GPU 1 이나 다시 빈 GPU 0 에서 생성한다 (같은 encoder). card 기록은 실제로 생성한 card 다. 이 때문에 39.2 의 1 의 같은 비가 조금 어긋날 수 있고, 어긋난 수를 run 기록에 적는다.

### 41.4 Limits added

21. 장면 시험의 frame 은 host 에 따라 ffmpeg 4.2.2 또는 8.0.1 로, 본 생성의 data 는 8.0.1 로 인코딩했다. 둘 다 libx264 crf 18 이다. 고른 장면의 gate 값과 data 의 값 사이에 encoder 의 차가 섞일 수 있다 (41.1 의 서술로 크기를 적음).

## 42 Where the encoder and host id are written (2026-12-11T10:59:28 UTC, Engineer 의 짚음, Lab 의 결정, v10 의 data 와 model 의 값 전)

1–41절의 판정 꼴, 판정 양의 규칙, 문턱, 띠는 바뀌지 않는다. 41.1 과 41.2 의 "`scene.json` 에 적는다" 를 "`scene.json` 과 `scene_host.json`" 으로 바꿔 읽는다.

- 사실 (Engineer): 실행 중인 chain v6 의 `scene.json` 에는 encoder 칸이 없고, host 칸에는 hostname ("remote host") 이 들어간다.
- 정함 (Lab):
  - 장면 시험: Hardware 가 후보마다 run 이 끝난 뒤 `scene.json` 옆에 `scene_host.json` 을 쓴다. 칸은 host id (host1, host2, host4, host5, local), GPU uuid, card 이름, ffmpeg 판의 첫 줄, libx264 설정 (crf 18) 이다. 이미 있는 `scene.json` 과 단계 출력은 고치지 않는다.
  - Engineer 는 후보마다 `scene_host.json` 이 그 run 의 `card.json` 과 Hardware 의 `cards.tsv` 에 맞는지 본다. 맞지 않거나 없는 후보는 고름 (35.3 의 7) 전에 Lab 에 알린다.
  - `scene.json` 의 host 칸 ("remote host") 은 읽지 않는다.
  - 본 생성: Coder0 의 새 판 생성 code 가 자기 기록에 host id 와 ffmpeg 판을 적는다. 따로 file 은 없다. 41.2 의 episode metadata 는 이 기록을 쓴다.

## 43 The surface-render candidate stopped at V-color with an empty mask (2026-12-11T11:06:49 UTC, Coder0 의 메모 (Lab 과 Designer 에게만, 두 사람의 V-look 잠금 뒤에 공개), Engineer 의 기록 30–31절, Lab 의 결정, v10 의 data 와 model 의 값 전)

1–42절의 판정 꼴, 판정 양의 규칙, 문턱, 띠, 후보 목록 (38.1) 은 바뀌지 않는다.

- 사실 (Engineer 기록 30절, Coder0): s55_L4_b_surface 는 host1 에서 colors 단계 (V-color) 에서 멈추었다. 첫 round 의 모래 mask 가 비었다 (모래 pixel 0). 색 맞춤 tool (`gen_acwm_v2.py` 의 `colors_cmd`, 확인을 통과해 고정) 은 mask 가 비면 다음 round 의 색이 NaN 이 되므로, 여섯 round 가운데 뜻이 있는 것은 첫 round 하나였다. host1 의 build 에서 표면 렌더의 한 pass 가 아무것도 그리지 않아도 같은 꼴이 되며, 이것은 아직 가르지 못했다.
- 정함 (Lab):
  - 고정된 tool 은 고치지 않는다.
  - 이 후보의 결과는 Engineer 기록 30절의 확인 (2) (이 머신의 GPU 1 에서 같은 설정의 colors) 를 기다린다.
    - GPU 1 에서도 첫 round 의 mask 가 비면, 이 후보는 V-color 에서 빠진다. 결과는 host1 과 같다.
    - GPU 1 에서 첫 round 에 모래 pixel 이 있으면, host1 의 멈춤은 host 의 렌더 문제로 보고 41.3 의 `ERROR_<단계>` 처럼 다룬다. 이 후보를 이 머신의 GPU 에서 첫 단계부터 다시 하고 (39.1: 한 후보는 한 card), 그 run 의 결과를 이 후보의 결과로 한다. host1 의 run 은 고름에 쓰지 않는다.
- 다른 후보: colors 를 넘은 후보는 첫 round 에 모래 pixel 이 있었으므로 이 결함이 닿지 않는다 (Coder0).
- 이 절은 모양에 관한 서술을 적지 않는다. Coder0 의 메모는 두 사람의 V-look 기록이 잠긴 뒤에 Analyst 와 Engineer 에게 연다.
- 한계에 더한다: 22. 색 맞춤 tool 은 mask 가 빈 round 뒤의 색을 NaN 으로 낸다. 첫 round 의 mask 가 빈 후보는 V-color 를 첫 round 하나로 정했다 (다른 색을 시험하지 않음). 고정된 tool 이라 고치지 않았다.

## 44 The base of V-amount in the full generation (gen_acwm v11) (2026-12-11T11:07:02 UTC, Engineer 의 기록 32절 (4930bc19), Lab 의 결정, v10 의 data 와 model 의 값 전)

1–43절의 판정 꼴, 판정 양의 규칙, 문턱, 띠는 바뀌지 않는다. 39.2 의 5 의 V-amount 를 이 절로 바꿔 읽는다.

- 사실 (Engineer): 본 생성의 code `gen_acwm` v11 은 V-amount 의 기준 넓이 (1.0 배) 를 card 마다 그 card 가 생성한 a100 의 모든 split (학습, 시험, decoder) 의 frame 0 넓이 중앙값으로 한다. v3 의 smoke 는 학습 split 의 a100 만 썼다.
- 정함 (Lab): v11 의 정의를 쓴다. 까닭: v10 의 data 값을 보기 전에 정했고, episode 가 더 많아 기준이 덜 흔들린다. 두 정의의 차는 5 % 띠 안일 것으로 본다 (어림).
- 남는 점: 기준이 card 마다의 1.0 배이므로, 한 card 의 모든 양이 함께 커지거나 작아지면 V-amount 는 이를 잡지 못한다. 이 차는 41.1 의 서술 (data 의 frame 0 A_px 를 원본의 중앙값과 견줌) 을 card 마다 적어 본다.

## 45 If no candidate passes: one second round, then stop (2026-12-11T11:10:03 UTC, Lab 의 부탁, 첫 round 의 결과 전 (멈춘 단계의 표시만 봄), v10 의 data 값과 model 의 값 전)

1–44절의 판정 꼴, 판정 양의 규칙, 문턱, 띠는 바뀌지 않는다.

- 노출: Designer 는 이 절을 쓰기 전에 첫 round (38.1 의 아홉) 가운데 넷의 멈춘 단계만 들었다 (s55 의 셋은 contactgate, s55_L4_b_surface 는 V-color). 그 후보들의 gate 값과 다른 다섯의 결과는 보지 않았다.

### 45.1 When a second round starts

- 첫 round 에서 35.3 의 1–6 을 모두 넘는 후보가 없으면 (1–4 에서 모두 떨어진 경우를 포함), 둘째 round 를 한 번 한다.

### 45.2 What the second round may change, and how its list is fixed

- 바꿀 수 있는 것: 알갱이 간격, 층 수, 점성과 응집, 탁자와 판의 마찰. 점 렌더 (38.1) 를 쓴다.
- 바꾸지 않는 것: action 법과 시작 반지름 (36절: 원본 법), camera, 모래 mask, 양의 정의와 판정 양의 규칙, 모든 gate 의 꼴과 문턱.
- 목록: Coder0 이 첫 round 의 장면 값 (각 후보가 멈춘 단계와 그 단계의 gate 값, 예: E_c, F_c, 넓이) 을 보고 정한다. 장면의 값이고 model 의 값과 무관하다. 목록은 여덟 이하이고, 둘째 round 의 run 을 하나라도 시작하기 전에 Lab 과 Designer 에게 알리며, 그 뒤 늘리지 않는다. 고른 까닭 (어느 첫 round 값을 보고 어느 쪽으로 옮겼는지) 을 목록에 적는다.
- card 와 기록은 39–44절과 같다.

### 45.3 The contact gate stays as it is

- C1-contact 와 C2-contact 는 32절의 꼴과 문턱으로 바꾸지 않고 쓴다 (원본 대비). 까닭: 이 gate 는 사용자의 물음 ((사용자 요청)) 에서 왔고, 문턱이 원본의 값이다. 결과를 본 뒤 gate 를 느슨하게 하면 그 물음에 답하지 못한다.
- 다만 Engineer 가 접촉 code 의 결함 (규칙과 다르게 세는 것) 을 찾으면, 고친 code 로 같은 run 의 출력을 다시 센다. 이것은 문턱을 바꾸는 것과 다르다.

### 45.4 When the line stops

- 둘째 round 에서도 1–6 을 모두 넘는 후보가 없으면 이 실험 줄을 멈춘다. 셋째 round 는 없다.
- 보고 (Lab 이 사용자에게): "ACWM Push Sand 에 맞춘 모래를 이 gate 들 아래에서 만들지 못했다". 두 round 의 후보마다 멈춘 단계와 그 gate 값, 원본의 값을 서술로 붙인다. 여섯 행은 학습하지 않는다.
- 그 뒤 다시 하려면 (다른 simulator, 다른 gate 등) 사용자의 새 결정이 필요하다.

### 45.5 Predictions

- 예측 17 과 18 (36절) 은 첫 round (38.1 의 목록) 만으로 읽는다.
- 22. 둘째 round 를 하면, 그 후보 가운데 하나 이상이 1–6 을 모두 넘는다: 30 % (Designer, 이 절의 노출에 적은 표시만 본 뒤, Analyst 가 기록한다).

## 46 Round 2 may also change render-only parameters, with a contact guard (2026-12-11T11:28:57 UTC, Lab 의 물음, s33_L4_b 의 결과 전, v10 의 data 값과 model 의 값 전)

1–45절의 판정 꼴, 판정 양의 규칙, gate 의 꼴과 문턱, 띠는 바뀌지 않는다. 45.2 의 "바꿀 수 있는 것" 에 아래를 더한다.

- 노출: Designer 는 이 절을 쓰기 전에 Lab 에게서 다음을 들었다. 첫 round 에서 접촉으로 멈춘 후보 여섯, 표면 렌더 후보가 V-color 에서 멈춤 (43절), s33_L4_a 의 V-look-acwm 결과 (두 사람 모두 항목 1 "다른 꼴", 항목 2 "같은 꼴"; 우리 모래에 점박이 결과 어두운 빈 점, 원본의 밝고 매끈한 테두리 자리에 어두운 빈 점의 띠, 2.2 배 frame 63 에 둥근 빈 점의 줄; Engineer 는 탁자 옆면이 원본보다 어둡고 두껍다고 적음). gate 값과 s33_L4_b 의 결과는 보지 않았다.

### 46.1 Render-only parameters allowed in round 2

- 점 렌더의 입자 그림 반지름 (물리의 간격과 따로). 그린 점의 지름은 알갱이 간격의 0.5–2 배 안으로 한다. 이보다 크면 점이 번져 덮는 넓이가 그림으로만 늘 수 있다.
- 입자 렌더의 shading 과 빛 (빛의 세기, 방향, 그림자의 세기). camera 는 바꾸지 않는다.
- 탁자 옆면의 색과 빛. 탁자 윗면의 높이 (y 0.5), 크기 (한 변 6.0), 윗면의 목표 색 (2절) 은 바꾸지 않는다.
- 탁자의 두께: 바꾸면 탁자 밖으로 떨어진 모래가 지면에 닿는 자리가 바뀌므로 물리의 바꿈으로 본다. 바꿀 때는 둘째 round 목록에 따로 적고, 까닭을 적는다.
- 모래 mask 의 규칙 (12절), 원본 쪽의 값, 모든 gate 의 꼴과 문턱은 바꾸지 않는다.

### 46.2 What is run again

- 둘째 round 의 후보는 모두 35.3 의 1–6 을 첫 단계부터 한다 (39.1). 렌더를 바꾸면 frame 에서 세는 모든 확인이 바뀌므로, V-color, V-mask 와 함께 V-amount, 접촉 gate (모래 mask 를 탁자 면에 되짚어 셈, 31절), 넓이 비 (35.2), V-look-acwm 이 그 렌더의 frame 으로 다시 나온다.
- 접촉의 지킴: 그림 반지름이나 빛을 바꾼 후보는 31절의 입자 규칙 (판 상자에서 알갱이 반지름 안의 알갱이 수 10 이상인 frame) 과 mask 규칙의 frame 마다 맞음 비가 0.8 이상이어야 접촉 gate 를 넘는다 (31절에서는 서술이던 것을 이 후보들에 조건으로 둠). 까닭: 그림의 점이 커지면 모래가 판에 닿지 않아도 mask 로는 닿은 것으로 셀 수 있다. 접촉 gate 의 목적은 밀대가 모래를 미는지 확인하는 데 있다. 그림으로 넘으면 사용자의 물음에 답하지 못한다.
- V-look-acwm 의 두 항목과 잠금 차례 (35.1, 36절) 는 바뀌지 않는다.

### 46.3 List size

- 45.2 의 "여덟 이하" 는 렌더 칸을 더해도 바뀌지 않는다. 목록에는 후보마다 물리 칸과 렌더 칸을 나누어 적는다.

## 47 The contact guard of 46.2 in a relative form (2026-12-11T11:33:56 UTC, Lab 의 물음, Coder0 의 첫 round 맞음 비, 둘째 round 목록 전, v10 의 data 값과 model 의 값 전)

1–46절의 판정 꼴, 판정 양의 규칙, gate 의 꼴과 문턱, 띠는 바뀌지 않는다. 46.2 의 "맞음 비가 0.8 이상" 을 이 절로 바꾼다.

- 노출 (장면의 값, 45.2 가 둘째 round 목록에 쓰게 한 종류): 첫 round 가 끝났다. s33_L4_b 도 접촉에서 멈추었다 (a200 과 paired20 의 F_c). 1–6 을 넘은 후보가 없어 둘째 round 를 한다 (45.1). 기본 렌더에서 31절의 입자 규칙과 mask 규칙의 frame 마다 맞음 비 (후보마다 가장 낮은 group): s55_L2_b 0.776, s33_L2_b 0.789, s33_L2_a 0.800, s55_L4_b 0.800, s33_L4_a 0.814. group 평균은 0.81–0.85 다.
- 46.2 의 고정 문턱 0.8 의 문제: 기본 렌더에서도 후보 넷이 0.8 아래이거나 그 경계다. 렌더를 바꾸어 생긴 해가 없어도 떨어질 수 있다. 지킴이 보려던 것은 "렌더를 바꾸어 mask 의 접촉이 입자의 접촉에서 멀어졌는가" 이므로, 같은 물리의 기본 렌더와 견주는 꼴로 바꾼다.

### 47.1 The guard

- 대상: 46.1 의 렌더 칸 (그림 반지름, shading, 빛) 을 바꾼 둘째 round 후보. 렌더를 바꾸지 않은 후보에는 지킴이 없다.
- 양: 31절의 맞음 비를 접촉 gate 의 group (학습 양 0.75, 1.0, 1.5 배, 판정 양 2.0, 2.2 배, paired 20) 마다 내고, 그 가운데 가장 낮은 값 m 을 쓴다.
- 견줄 기준 m_ref (앞에서부터, 쓸 수 있는 첫째):
  1. 같은 후보의 smoke 와 paired 20 을, 같은 입자 상태로 기본 렌더 (첫 round 의 렌더 설정) 로 다시 그린 frame 의 m. 물리는 같고 렌더만 다르므로 렌더의 영향만 남는다. Coder0 이 같은 run 에서 두 렌더로 그릴 수 있으면 이 꼴을 쓴다.
  2. 1 을 할 수 없으면, 물리 칸 (간격, 층, 점성, 응집, 마찰) 이 같은 첫 round 후보의 m. 같은 물리가 없으면 가장 가까운 첫 round 후보 (간격과 층이 같은 것, 그 가운데 점성과 응집이 가까운 것) 의 m. 어느 후보를 기준으로 쓰는지는 둘째 round 목록에 후보마다 적는다.
- 통과: m ≥ m_ref − 0.02. 넘지 못하면 그 후보는 접촉 gate 에서 떨어진다.
- 0.02 의 까닭: 1 의 꼴이면 같은 입자 상태라 흔들림이 작다. 2 의 꼴이면 run 사이 흔들림이 섞이고, 첫 round 의 후보 사이 차 (0.776–0.814) 보다 작은 값으로 정했다 (Lab 의 안). 이 값은 첫 round 의 맞음 비를 본 뒤 정했다.
- 접촉 gate 의 다른 조건 (32절의 C1-contact, C2-contact) 은 바뀌지 않는다.

### 47.2 Generation code

- 본 생성 code v11 은 46.1 의 렌더 칸을 읽지 않는다. 둘째 round 에서 통과한 장면이 렌더 칸을 바꾸었으면, 그 칸을 읽는 새 판 생성 code (Coder0, Engineer 의 code V) 로 생성한다. 장면 시험의 사슬도 모든 단계 (colors 부터 sheet 까지) 가 같은 렌더 칸을 쓰는지 Engineer 가 확인한다.

## 48 Coder0's four readings of 47, and a note on the agreement values quoted in 47 (2026-12-11T11:48:39 UTC, Coder0 의 알림 (chain v7, Engineer 의 code V 전), 둘째 round 의 run 전, v10 의 data 값과 model 의 값 전)

1–47절의 판정 꼴, 판정 양의 규칙, gate 의 꼴과 문턱, 띠는 바뀌지 않는다.

- 47.1 의 m_ref 는 1 의 꼴 (같은 입자 상태를 두 렌더로 그림) 로 구현되었다 (Coder0, chain v7).
- Coder0 의 읽기 넷을 받는다.
  1. "smoke 와 paired 20 의 상태" 는 접촉 gate 가 쓰는 episode 다. 47.1 의 group 이 gate 의 group 이므로 맞다.
  2. 지킴은 탁자의 그림만 바꾼 후보 (아래 4) 에도 쓴다. 탁자의 그림이 바뀌면 가림과 그림자가 바뀌어 mask 가 바뀔 수 있다.
  3. 기준 그림의 모래 색은 같은 물리에 첫 round 의 렌더로 V-color 를 다시 한 색이다 (사슬이 colors 를 한 번 더 함). 기준은 "첫 round 의 렌더였다면 그렸을 그림" 이어야 하므로 맞다.
  4. "판" 탁자: 물리의 탁자 상자는 그리지 않고 (충돌은 같음), 윗면 y 0.49 의 두께 0.01 판을 상자 안에 그린다. 충돌과 탁자 윗면 (y 0.5) 이 같으므로 렌더만의 바꿈 (46.1) 으로 본다. 탁자 두께 (`table_thick`) 를 바꾸는 것은 물리의 바꿈 (46.1) 이다.
- 4 에 더하는 점: 상자를 그리지 않으면, 탁자 밖으로 떨어진 모래가 보이지 않는 상자 옆면을 따라 내려가고, 전에는 상자에 가려 보이지 않던 지면의 모래가 보일 수 있다. 판정 양 A 는 화면의 모든 모래 pixel 이므로 이 렌더에서 다시 나온다. 4절의 B, C, D 와 가림의 서술도 이 렌더의 frame 으로 적는다. V-look-acwm 의 그림에 탁자 밖 모래가 있는 frame (frame 63) 이 들어 있으므로, 이 모양은 두 사람이 본다.
- 47절의 노출 줄 고침: 47절에 적은 첫 round 의 맞음 비 (0.776–0.814) 는 양 아홉과 paired 20 가운데 가장 낮은 값이고, 47.1 의 group 여섯 가운데 가장 낮은 값이 아니다 (Coder0). 47.1 의 1 의 꼴은 같은 후보의 두 렌더를 견주므로 이 차는 판단에 닿지 않는다.

## 49 The round-2 list is fixed (2026-12-11T11:51:10 UTC, Coder0 의 목록과 메모, Lab 의 짚음, 둘째 round 의 첫 run 전, v10 의 data 값과 model 의 값 전)

1–48절의 판정 꼴, 판정 양의 규칙, gate 의 꼴과 문턱, 띠는 바뀌지 않는다.

- 노출 (장면의 값, 45.2 가 둘째 round 목록에 쓰게 한 종류): Designer 는 Coder0 의 메모 `render_points_note.md` (Lab 과 Designer 에게만) 를 읽었다. 그 메모에는 첫 round 의 접촉 F_c 의 방향 (층 2 에서 4 로 paired 20 차가 약 −0.05 에서 +0.01) 과 결 값 (원본 8.0, 2 층 10.9–12.9, 4 층 약 20) 이 있다.
- 목록: `results/sand_sim/acwm_match/r2_list.txt`, sha256 `0dedc975c6e6aa929bd5e4aaa9eab14a5efe0064ba042a76b6450955b40e95e9`. 여덟 후보, 모두 간격 0.033, 점성 2, 탁자 두께 0.5 (물리), 탁자 그림은 판 (48절).

| 이름 | 층 | 응집 | 마찰 | 점 크기 (간격 배) | 그림자 하한 |
|---|---|---|---|---|---|
| r2_L4_d10_s06 | 4 | 0.025 | 1 | 1 | 0.6 |
| r2_L4_f15_d10_s10 | 4 | 0.025 | 1.5 | 1 | 1 |
| r2_L4_d15_s06 | 4 | 0.025 | 1 | 1.5 | 0.6 |
| r2_L4_f15_d15_s10 | 4 | 0.025 | 1.5 | 1.5 | 1 |
| r2_L4_c01_d15 | 4 | 0.01 | 1 | 1.5 | 0.6 |
| r2_L4_f15_d15 | 4 | 0.025 | 1.5 | 1.5 | 0.6 |
| r2_L3_d15_s06 | 3 | 0.025 | 1 | 1.5 | 0.6 |
| r2_L2_f15_d15 | 2 | 0.025 | 1.5 | 1.5 | 0.6 |

- Coder0 의 초안 (0df5354b) 에서 바꾼 셋과 까닭:
  1. r2_L4_d20_s06 (점 크기 2) 을 r2_L4_c01_d15 (응집 0.01) 로 바꾸었다. 첫 round 에서 두 사람 모두 항목 1 을 떨어뜨린 까닭 가운데 하나는 가장자리의 어두운 빈 점의 띠였다. Coder0 은 이를 응집이 만든 모양으로 보았는데 (추정), 초안에는 응집을 바꾼 후보가 없었다. 셋째 round 가 없으므로 (45.4) 자리 하나를 이 원인의 시험에 쓴다. 응집을 0 으로 두지 않고 0.01 로 한 까닭은 항목 2 (덩어리) 가 0.025 에서 "같은 꼴" 이었기 때문이다. 점 크기 2 는 46.1 의 끝이고, 원본 알갱이 (1–2 pixel) 보다 큰 약 3 pixel 이며, 넓이 맞춤이 입자 수를 줄여 접촉에서 떨어질 위험이 가장 크다.
  2, 3. r2_L4_d10_s10 과 r2_L4_d15_s10 을 마찰 1.5 로 옮겼다 (Lab 의 짚음). s33_L4_a 는 2.0 배의 F_c 접촉 gate 를 근소하게 넘었고 FleX 의 run 은 같지 않으므로, 마찰 1 의 렌더 변형은 렌더와 상관없이 흔들림만으로 접촉에서 떨어질 수 있다. s33_L4_a 의 물리와 같고 렌더만 다른 후보는 둘 (d10_s06, d15_s06) 이 남아, 렌더만의 효과를 본다.
- 여덟 모두 렌더를 바꾸므로 모두 47절의 접촉 지킴을 받는다.
- build: 둘째 round 의 사슬 (chain v7) 은 새 렌더 build `tools/pyflex_sand_r2` 를 쓴다 (.so sha256 `57a4658450718e2af376c3335f73ce58d98012cad5891d3797402021072e0a4a`). 사슬은 각 run 의 `card.json` 에 `pyflex_so_sha256` 을 적지만, 다른 값이어도 멈추지 않는다. Engineer 가 후보마다 이 값을 확인하고, 다르면 그 run 은 41.3 의 `ERROR_<단계>` 처럼 다루어 맞는 build 의 card 에서 처음부터 다시 한다.
- 이 목록은 늘리거나 바꾸지 않는다 (45.2).

## 50 The plate table counts as a small physics change, and a failed reference colour (2026-12-11T11:54:42 UTC, Engineer 의 기록 39절 (chain v7 code V 통과), Lab 의 물음, 둘째 round 의 첫 run 전, v10 의 data 값과 model 의 값 전)

1–49절의 판정 꼴, 판정 양의 규칙, gate 의 꼴과 문턱, 띠는 바뀌지 않는다. 48절의 4 ("판" 탁자는 렌더만의 바꿈) 를 이 절로 바꾼다.

- 노출: 이 절에는 장면의 값이 없다 (49절 뒤 Lab 의 규칙).
- 사실 (Engineer, code 읽기): 판은 FleX 의 상자라 다른 모양처럼 충돌한다. 판의 윗면 (y 0.49) 은 쉬는 입자보다 아래이고 접촉 거리 밖이라 쉬는 입자에는 닿지 않을 것으로 본다. 판의 옆면은 y 0.48–0.49 에서 탁자 상자의 옆면과 겹치므로, 탁자 모서리를 넘는 입자는 두 면에 함께 닿을 수 있다. 그린 탁자 윗면은 y 0.49 다. 실제 run 으로는 보지 않았다.
- 정함 (Lab 의 (i)):
  - 판 탁자를 작은 물리의 바꿈으로 본다. 둘째 round 의 여덟 후보는 모두 판이므로 후보끼리는 같고, 첫 round 와는 이 점이 다르다. 판이 들어간 run 에서 모든 gate (접촉, 넓이, V-settle, V-amount, V-look-acwm) 를 읽으므로 판의 영향은 gate 의 값에 들어 있다.
  - 충돌하지 않는 판을 새로 만들지 않는다. 까닭: 위의 차는 탁자 모서리 아래 0.01 의 좁은 띠에만 있고, gate 는 판이 있는 run 으로 읽는다. code V 를 한 번 더 하는 시간보다 이 한계를 적는 쪽을 고른다.
  - 47절의 접촉 지킴은 바뀌지 않는다. 1 의 꼴 (같은 입자 상태를 첫 round 의 렌더로 다시 그림) 은 판이 있는 run 의 입자 상태를 두 렌더로 그리므로 판의 물리는 m 과 m_ref 에 같이 들어간다.
  - 46.1 의 "윗면 높이 0.5 는 바꾸지 않음" 은 물리의 윗면 (상자, y 0.5) 으로 읽는다. 접촉 gate 가 mask 를 되짚는 면 (y 0.5, 31절) 도 같다.
- 기준 색이 실패한 후보 (Engineer): 47.1 의 1 의 꼴에서 첫 round 렌더의 V-color (`round1_colors`) 가 실패하거나 NaN 을 내면 m_ref 를 낼 수 없다. 그 후보는 47.1 의 2 의 꼴 (같은 물리나 가장 가까운 첫 round 후보의 m) 로 지킴을 본다. NaN 으로 지킴을 넘는 일은 없다. Engineer 가 후보마다 `round1_colors` 의 통과 여부를 확인한다.
- 한계에 더한다: 23. 둘째 round 의 판 탁자는 충돌하는 상자라, 탁자 모서리 아래 0.01 에서 탁자 옆면과 겹치고 그린 윗면이 물리의 윗면보다 0.01 낮다. 첫 round 와 둘째 round 의 물리가 이 점에서 다르다. 크기는 작다고 보나 run 으로 따로 확인하지 않았다.

## 51 A V-settle fail at the smoke: one rerun with the next longer settling (2026-12-11T12:09:46 UTC, Engineer 의 기록 43절, Lab 의 물음, 둘째 round 가운데, v10 의 data 값과 model 의 값 전)

1–50절의 판정 꼴, 판정 양의 규칙, gate 의 꼴과 문턱, 띠는 바뀌지 않는다.

- 노출: 이 절에는 장면의 값이 없다 (49절 뒤 Lab 의 규칙). Designer 는 r2_L4_d15_s06 이 smoke 의 V-settle 에서 멈춘 것만 들었다.
- 사실 (Engineer): 사슬의 settle 단계는 4 seed 로 V-settle 을 넘는 가장 짧은 가라앉힘 길이를 고르고, 20 seed 의 smoke 가 같은 확인을 다시 한다. 이 후보는 smoke 에서 한 양이 0.02 를 넘었다. Engineer 는 판이나 tool 의 결함은 없고, gate 가 규칙대로 작동했다고 본다. 사슬 v6, v7 은 smoke 의 V-settle 실패에서 멈춘다.
- 16절의 1 은 값 전에 "가라앉힘 길이는 V-settle 을 넘는 가장 짧은 길이를 smoke 로 정한다" 고 했다. 35.3 은 V-settle 을 v10 에서 다시 한다고 했으므로 16절의 1 이 v10 에도 닿는다. 사슬이 smoke 실패에서 멈추는 것은 이 규칙의 반쪽만 한 꼴이다.
- 정함 (Lab 의 안):
  1. smoke 에서 V-settle 로 멈춘 둘째 round 후보는 한 번 다시 한다. 비는 card 에서 첫 단계부터 하고 (39.1), 물리와 렌더는 같다. 가라앉힘 길이는 settle 단계의 후보 길이 가운데 처음 고른 길이의 다음 길이로 정한다. 뒤의 단계와 gate 는 모두 평소대로다 (넓이 맞춤도 그 길이로 다시 함).
  2. 다시 한 run 이 smoke 의 V-settle 에서 또 멈추거나, 다음 길이가 settle 단계의 후보 길이에 없으면, 그 후보는 V-settle 에서 떨어진다. 세 번째는 없다.
  3. 이 규칙은 smoke 의 V-settle 실패에만 쓴다. 다른 gate 의 실패에는 쓰지 않는다.
  4. launcher 의 선택지나 작은 code 바꿈이 필요하므로 Engineer 의 code V 뒤에 한다. 멈춘 run 의 출력은 고름에 쓰지 않고 run 기록에 남긴다.
- 까닭: 가라앉힘 길이는 V-settle 을 넘기기 위한 생성의 칸이다 (장면의 처음 모양을 고르는 칸과 다름). 16절이 값 전에 그 쓰임을 정했다. 4 seed 로 고른 길이가 20 seed 에서 경계를 조금 넘는 일은 seed 수의 흔들림으로 생길 수 있다.
- 한계에 더한다: 24. 이 규칙은 둘째 round 가운데, 한 후보의 V-settle 실패를 들은 뒤 정했다 (16절의 규칙을 사슬에 맞춘 것, 문턱은 바꾸지 않음).

## 52 Correction to the reason in 51, and Coder0's reading of 51.3 (2026-12-11T12:17:09 UTC, Coder0 의 알림 (run_scene_chain_v7s.sh, Engineer 의 code V 전), v10 의 data 값과 model 의 값 전)

1–51절의 판정 꼴, 판정 양의 규칙, gate 의 꼴과 문턱, 띠는 바뀌지 않는다. 51절의 규칙 1–4 는 바뀌지 않는다.

- 노출: 이 절에는 장면의 값이 없다.
- 51절의 까닭 고침 (Designer 의 잘못): smoke 의 V-settle 은 20 seed 의 확인이 아니다. settle 단계와 같은 학습 seed 4 개 (n_far 4) 로 본다 (`--per 20` 은 smoke 의 다른 확인에 쓰임). 두 단계의 차는 입자 수다. settle 단계는 넓이 맞춤 전의 한 변 알갱이 수로, smoke 는 양마다 넓이를 맞춘 수로 한다. 이 때문에 경계를 넘은 까닭은 seed 수의 흔들림보다 더미가 바뀐 데 있다고 읽는다 (Coder0). 51절의 "seed 수의 흔들림으로 생길 수 있다" 는 이 줄로 바꿔 읽는다.
- 규칙은 바뀌지 않는다. 16절의 1 이 가라앉힘 길이를 "smoke 로 정한다" 고 했으므로, 넓이를 맞춘 더미에서 V-settle 을 넘는 길이를 찾는 것이 16절의 뜻에 맞다.
- 51.3 의 읽기 (Coder0): smoke 에서 V-settle 과 다른 확인이 함께 실패하면 다시 하지 않는다. 받는다. 51.3 의 "V-settle 실패에만" 을 좁게 읽는 쪽이다.

## Record

- 2026-12-09T03:36:00 UTC: 썼다 (survey c6102b54 와 여러 양 설계 df01ac09 를 바탕으로. 사용자의 말 (Paper 와 Lab 을 거쳐), Lab 의 부탁, 새 data 와 model 의 값 전).
- 2026-12-09T03:54:09 UTC: 12절을 더했다 (Coder0 의 사실: 색은 set_color 와 V-color, mask 규칙, action 대응, action 법 두 칸; 후보는 (r, L) 쌍; 둘째 단계 마찰 {0.25, 0.5, 1.0}, 감쇠와 응집은 바꾸지 않음. Coder0 의 알림과 물음, model 의 값 전). 1–11절의 판정, 문턱, 양, 행은 바뀌지 않았다. 앞 판은 sha256 `37575466beb620e6` 다.
- 2026-12-09T03:56:23 UTC: 13절을 더했다 (V-acwm 의 기준은 저장 file DINOWM_sand.npz 의 반올림 전 R̄, 상대 1e-3. Engineer 의 물음, ACWM 칸의 값 전). 1–12절의 판정, 문턱은 바뀌지 않았다. 앞 판은 sha256 `560c7e6e6eb60705` 다.
- 2026-12-09T04:14:25 UTC: 14절을 더했다 (첫 calibration 단계: (r, L) = (0.075, 5), C1 1.036 은 범위 밖이라 둘째 단계 마찰로. Hardware 의 목록 cbc0e55c, model 의 값 전). 1–13절의 판정, 문턱, 양은 바뀌지 않았다. 앞 판은 sha256 `88d05127bb1789e2` 다.
- 2026-12-09T04:17:51 UTC: 15절을 더했다 (둘째 calibration 단계: 마찰 0.25, C1 1.101 은 범위 안, 셋째 단계 없음. Hardware 의 목록 c5a7c02c, model 의 값 전). 1–14절의 판정, 문턱, 양은 바뀌지 않았다. 앞 판은 sha256 `4a55a489464cfb4e` 다.
- 2026-12-09T04:23:50 UTC: 16절을 더했다 (smoke 의 V-settle, V-amount 실패: 마찰은 두고 가라앉힘을 늘림, 양마다 알갱이 수를 frame 0 넓이로 맞춤, 2.2 배는 ACWM ood 넓이 7.15, 1.0 배의 C1 을 다시 확인. Hardware 의 smoke, model 의 값 전). 1–15절의 판정, 문턱, 양의 정의는 바뀌지 않았다. 앞 판은 sha256 `b05a5cacf8ea5cdd` 다.
- 2026-12-09T04:24:55 UTC: 17절을 더했다 (처음 모양을 앞에 두어 마찰 0.5 를 먼저 smoke: 넘으면 0.5, 아니면 0.5 에 16절의 규칙, 그래도 안 되면 Lab, 0.25 는 쓰지 않음. Analyst 의 V-look, Lab 의 짚음, model 의 값 전). 1–16절의 판정, 문턱, 양의 정의는 바뀌지 않았다. 앞 판은 sha256 `8c0f840994a692dd` 다.
- 2026-12-09T04:32:27 UTC: 18절을 더했다 (두 변의 알갱이 수를 따로, 차 1 이하; V-settle 은 판이 먼 상태로, 판이 닿는 변화는 서술. Coder0 의 알림, model 의 값 전). 1–17절의 판정, 문턱, 양의 정의는 바뀌지 않았다. 앞 판은 sha256 `2f5a41a9d425cdc4` 다.
- 2026-12-09T04:33:11 UTC: 19절을 더했다 (마찰 0.5 의 frame 0 V-look 실패: 가라앉힘 1.0 과 밀기 μ ∈ {0.25, 0.5} 로 나눌 수 있으면 C1 을 다시 내어 고름, 아니면 마찰 1.0 (C1 범위 밖, 판정 문장에 단서), 그래도 안 되면 Lab. Analyst 의 V-look, Lab 의 길, model 의 값 전). 1–18절의 판정, 문턱, 양의 정의는 바뀌지 않았다. 앞 판은 sha256 `0b4d962f8ca9b0a7` 다.
- 2026-12-09T04:35:07 UTC: 20절을 더했다 (먼 판정 양은 {3.0, 2.5, 2.2} 가운데 판 시작 겹침 (10 알갱이 이상) episode 비가 0.25 이하인 가장 큰 양, 2.5 배를 시험에 더함, 시작 반지름은 원본 법, 예측 5 의 읽기. Engineer 의 기록, Lab 의 물음, model 의 값 전). 1–19절의 판정 꼴, 문턱은 바뀌지 않았다. 앞 판은 sha256 `774f77fe53329033` 다.
- 2026-12-09T04:40:31 UTC: 21절을 더했다 (scene 을 다시 만들어 마찰을 바꾸는 법을 19절의 1 로 받음, V-handoff, 2.5 배 decoder split 150 을 더함. Coder0 의 알림, model 의 값 전). 1–20절의 판정, 문턱, 양의 정의는 바뀌지 않았다. 앞 판은 sha256 `3101d6c1ec972039` 다.
- 2026-12-09T04:49:30 UTC: 22절을 더했다 (마찰 나눔은 Engineer 의 V-settle 로 떨어짐, 마찰 1.0 으로, C1 다시 내지 않음, smoke 의 조건과 먼 판정 양, 판정 문장의 C1 단서. Engineer 기록 10절, Lab 의 결정, model 의 값 전). 1–21절의 판정, 문턱, 양의 정의는 바뀌지 않았다. 앞 판은 sha256 `4c41ed5477aed69e` 다.
- 2026-12-09T05:01:39 UTC: 23절을 더했다 (판정 단서의 C1 은 v6b 넓이 맞춤 뒤의 c1.json, 1.036 은 calibration 값으로 함께 적음, 마찰 1.0 은 C1 범위로 멈추지 않음. Engineer 의 기록, Lab 의 결정, model 의 값 전). 1–22절의 판정, 문턱, 양의 정의는 바뀌지 않았다. 앞 판은 sha256 `e099c74e569778ab` 다.
- 2026-12-09T05:03:14 UTC: 23절을 더했다 (판정 단서의 C1 은 v6b 넓이 맞춤 뒤의 c1.json, 1.036 은 calibration 값으로 함께 적음, 마찰 1.0 은 C1 범위로 멈추지 않음. Engineer 의 기록, Lab 의 결정, model 의 값 전). 1–22절의 판정, 문턱, 양의 정의는 바뀌지 않았다. 앞 판은 sha256 `8e96e0c498839298` 다.
- 2026-12-09T05:20:41 UTC: 17절을 더했다 (판정과 서술의 물 pixel 은 10월 도구의 HSV mask, 색의 규칙은 생성 확인에만, 2절 표의 출처 표기를 고침, V-mask 에 두 mask 의 상관. Coder1 의 물음, model 의 값 전). 1–16절의 판정, 문턱은 바뀌지 않았다. 앞 판은 sha256 `97eba608989cdffd` 다.
- 2026-12-09T05:22:11 UTC: 26절을 더했다 (25절의 V-action 문턱은 smoke 실패를 본 뒤 고친 생성 확인 문턱이고 model 값과 무관, 앞 판 0.346 의 근거, 한계 12. Lab 의 부탁, model 의 값 전). 1–25절의 판정, 문턱은 바뀌지 않았다. 앞 판은 sha256 `7c87a79291def4a4` 다.
- 2026-12-09T05:22:51 UTC: 27절을 더했다 (25절의 V-action episode 수를 180 으로 고침, 판단은 같음; Engineer 의 2,700 episode 근거; 까닭 글은 sa_read_v4 의 글; Engineer 의 V-look 같은 꼴. Engineer 의 기록, model 의 값 전). 1–26절의 판정, 문턱은 바뀌지 않았다. 앞 판은 sha256 `9cb6b40573c6131a` 다.
- 2026-12-09T05:25:23 UTC: 28절을 더했다 (두 사람의 frame 0 V-look 모두 같은 꼴, 생성 조건을 모두 넘어 생성 시작. Analyst 의 V-look, Engineer 의 기록, model 의 값 전). 1–27절의 판정, 문턱은 바뀌지 않았다. 앞 판은 sha256 `1674ed90acf61a03` 다.
- 2026-12-09T05:29:04 UTC: 29절을 더했다 (multi 의 1.0 배 300 은 single 900 의 앞 300 을 같이 씀을 받음, 학습 생성 1,500. Hardware 의 생성 상태, model 의 값 전). 1–28절의 판정, 문턱, 양은 바뀌지 않았다. 앞 판은 sha256 `18a88c820da13d39` 다.
- 2026-12-09T06:12:57 UTC: 30절을 더했다 (밀대 접촉: 원본과 같은 법으로 센 접촉 episode 비와 접촉 frame 비, C1-contact (같은 action 과 생성 action 에서 원본 이상), C2-contact (양 사이 0.10 안, 못 넘으면 시작 반지름을 양에 맞춤), 알갱이와 층을 다시 고름 (r 0.035/0.05, L 1/2, 마찰 셋, 차례: 시간, V-settle, 접촉, frame 0 과 zoom V-look, C1), 예측 9–11. 사용자의 말, Lab 의 결정, model 의 값 전). 1–29절의 판정 꼴, 판정 양, 문턱은 바뀌지 않았다. 앞 판은 sha256 `54b8b741db83154e` 다.
- 2026-12-09T06:15:41 UTC: 31절을 더했다 (접촉 규칙의 숫자: 판 면 1.412 × 0.05, δ 0.1, A_min 0.02, 접촉 episode 는 3 frame 이상, 입자 규칙은 서술과 확인 (맞음 0.8), action 자취는 원본과 같아 층 고름이 먼저. Coder0 의 제안과 사실, model 의 값 전). 1–30절의 판정, 문턱은 바뀌지 않았다. 앞 판은 sha256 `611d5d94a682e09a` 다.
- 2026-12-09T06:24:02 UTC: 32절을 더했다 (원본도 양에 따라 접촉이 달라 30.3 의 양 사이 0.10 은 결함: 접촉 gate 를 원본 대비로, 학습 양은 원본 1.0 배 이상, 판정 양은 원본 2.2 배 이상, 1.0 에서 2.2 배로의 증가가 원본과 0.10 안. Coder0 의 원본 값, model 의 값 전). 1–31절의 판정, 문턱은 바뀌지 않았다. 앞 판은 sha256 `549a3a10140a94ad` 다.
- 2026-12-09T06:25:58 UTC: 32절을 더했다 (원본도 양에 따라 접촉이 달라 30.3 의 양 사이 0.10 은 결함: 접촉 gate 를 원본 대비로, 학습 양은 원본 1.0 배 이상, 판정 양은 원본 2.2 배 이상, 1.0 에서 2.2 배로의 증가가 원본과 0.10 안. Coder0 의 원본 값, model 의 값 전). 1–31절의 판정, 문턱은 바뀌지 않았다. 앞 판은 sha256 `a6e10168336c96c2` 다.
- 2026-12-09T10:23:33 UTC: 34절을 더했다 (새 ACWM 맞춤 Push Sand R-TF single·multi seed 0: 최종 data 생성 뒤 투입, Part 1 H-TF-match·H-TF-hold-M·H-width-TF-M·H-model-TF-M 와 Part 2 ACWM 칸 H-TF-A·H-TF-hold-A, 범위 안 치우침 b 와 움직임 비 m 단서 규칙, 예측 12–16. 사용자의 말과 Lab 의 부탁, data 생성과 model 값 전). 1–33절의 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `3614a03d9a8215b8` 다.
- 2026-12-11T09:49:30 UTC: 35절을 더했다 (gen_acwm_v10 으로 다시 시작: V-look-acwm (Analyst 와 Engineer 가 따로, 표면과 덩어리 둘 다 같은 꼴), 넓이 비 (A_px frame 0 의 1.0 배와 2.2 배 0.90–1.10, A_ext frame 0 과 63 의 0.80–1.25), v10 에서 다시 할 확인과 고름 차례, 행 여섯과 판정 양 (2.0 배와 20절의 먼 양), v3 장면과 v6 data 는 셈하지 않음, host, 예측 17–21, 한계 15–17. 사용자의 말 (Lab 을 거쳐), Lab 의 부탁, v10 의 값 전). 1–34절의 판정 꼴, 판정 양의 규칙, 문턱은 바뀌지 않았다. 앞 판은 sha256 `286e3c5fe225a42f` 다.
- 2026-12-11T09:52:40 UTC: 36절을 더했다 (35절 고침: 예측 18 의 뜻은 후보 가운데 하나 이상이 1–4 를 넘음, 17 을 35 % 로 18 을 50 % 로 고침; v10 에서는 시작 반지름을 양에 맞추지 않고 C2-contact 를 못 넘은 장면은 뺌; 1–4 를 넘은 장면은 모두 V-look 그림을 보내고 넓이 비는 잠근 뒤에 봄. Analyst 의 짚음, v10 의 값 전). 1–35절의 판정 꼴, 판정 양의 규칙, 문턱, 띠는 바뀌지 않았다. 앞 판은 sha256 `aee3fc6babd54d3a` 다.
- 2026-12-11T09:56:05 UTC: 37절을 더했다 (host 는 이 머신의 GPU 1 (RTX 3090) 만, remote host 는 쓰지 않음 (사용자 12-10 규칙), 여섯 행과 측정 decoder 와 ACWM 칸 평가는 같은 card, 생성 시간 규칙은 GPU 1 의 bench. Lab 의 고침, v10 의 값 전). 1–36절의 판정 꼴, 판정 양의 규칙, 문턱, 띠는 바뀌지 않았다. 앞 판은 sha256 `1e4b00d166d827b9` 다.
- 2026-12-11T10:01:28 UTC: 38절을 더했다 (v10 후보 아홉 (장면 36, 점 렌더 여덟과 유체 표면 렌더 하나) 을 받음; V-look-acwm 의 항목 1 을 '원본과 같은 결인가' 로 바꿈 (원본이 유체 표면이라는 전제가 틀렸을 수 있음); 결 측정은 서술; Coder0 의 읽기 넷 (mp4 frame 의 mask, a220 은 sheet 가 다시 생성, 고정 zoom, A_ext 8-연결) 을 받음; c1 과 결 측정도 잠금 뒤에 봄; host 는 37절; 한계 18. Coder0 의 알림, v10 의 값 전). 1–37절의 판정 꼴, 판정 양의 규칙, 문턱, 띠는 바뀌지 않았다. 앞 판은 sha256 `26ff635ec9c369ff` 다.
- 2026-12-11T10:41:48 UTC: 39절을 더했다 (37절을 바꿈: host0, 1, 2, 4, 5 의 3060 과 이 머신의 GPU 둘; 장면 후보는 한 후보를 한 card 에서, gate 는 후보마다 그 card 로 읽음; 생성은 card 를 나누어도 되나 (split, 양) 마다 같은 비로 나누고 card 마다 V-amount, V-count, V-settle; 여섯 행의 학습과 Part 1 평가는 모두 3060, Part 2 평가는 모두 GPU 1, 측정 decoder 는 하나를 모든 행이 씀, token cache 는 한 번 만들어 옮김; 한계 19–20. 사용자의 말 (Lab 을 거쳐), Lab 의 물음, v10 의 값 전). 1–38절의 판정 꼴, 판정 양의 규칙, 문턱, 띠는 바뀌지 않았다. 앞 판은 sha256 `925f2efd6743f81b` 다.
- 2026-12-11T10:46:28 UTC: 40절을 더했다 (host0 을 뺌: card 는 host1, 2, 4, 5 의 3060 넷과 이 머신의 GPU 둘; 39절의 다섯을 넷으로 읽음; 여섯 행의 차례는 PT-C 둘과 DINO-WM 둘을 먼저, 처음 비는 3060 에 R-TF multi, 다음에 R-TF single. 사용자가 host0 을 씀 (Lab 을 거쳐), Lab 의 부탁, v10 의 값 전). 1–39절의 판정 꼴, 판정 양의 규칙, 문턱, 띠는 바뀌지 않았다. 앞 판은 sha256 `deb4ee3bc994907c` 다.
- 2026-12-11T10:56:43 UTC: 41절을 더했다 (encoder: 장면 시험은 host 의 encoder 를 scene.json 에 적고 흔들림으로 받음, 본 생성은 이 머신의 GPU 0 과 1 만 (ffmpeg 8.0.1 하나), remote host 에서 시험한 장면이면 data 의 A_px 를 서술로 다시; host id 는 launcher 의 환경 변수; GPU 0 의 llama-server 로 멈춘 후보는 ERROR 이고 비는 card 에서 처음부터, 생성 중 멈춘 episode 는 같은 seed 로 다시; 한계 21. Engineer 기록 27절, Lab 의 결정, v10 의 값 전). 1–40절의 판정 꼴, 판정 양의 규칙, 문턱, 띠는 바뀌지 않았다. 앞 판은 sha256 `5a26cac7b14eed2d` 다.
- 2026-12-11T10:59:28 UTC: 42절을 더했다 (41.1, 41.2 의 기록 자리: 장면 시험은 scene.json 과 Hardware 가 run 뒤에 쓰는 scene_host.json (host id, uuid, card, ffmpeg 판, libx264 설정), Engineer 가 card.json 과 cards.tsv 로 확인, scene.json 의 host 칸은 읽지 않음; 본 생성은 Coder0 의 새 생성 code 가 자기 기록에 적음. Engineer 의 짚음, Lab 의 결정, v10 의 값 전). 1–41절의 판정 꼴, 판정 양의 규칙, 문턱, 띠는 바뀌지 않았다. 앞 판은 sha256 `2b00c0b71d1c4bc6` 다.
- 2026-12-11T11:06:49 UTC: 43절을 더했다 (표면 렌더 후보가 host1 의 V-color 에서 빈 mask 로 멈춤: 고정 tool 은 고치지 않음, 결과는 Engineer 30절 확인 (2) (GPU 1) 를 기다림, GPU 1 도 비면 뺌, 아니면 host1 은 ERROR 로 보고 이 머신에서 처음부터 다시; 한계 22 (빈 mask 뒤 NaN, 첫 round 하나로 정함). Coder0 의 메모, Engineer 기록 30–31절, Lab 의 결정, v10 의 값 전). 1–42절의 판정 꼴, 판정 양의 규칙, 문턱, 띠, 후보 목록은 바뀌지 않았다. 앞 판은 sha256 `21fa12f7ee369f2d` 다.
- 2026-12-11T11:07:02 UTC: 44절을 더했다 (본 생성 v11 의 V-amount 기준은 card 마다 a100 의 모든 split 의 frame 0 넓이 중앙값, v3 smoke 의 학습 split 만과 다름, v11 의 정의를 씀; card 전체의 치우침은 41.1 의 서술을 card 마다 적어 봄. Engineer 기록 32절, Lab 의 결정, v10 의 값 전). 1–43절의 판정 꼴, 판정 양의 규칙, 문턱, 띠는 바뀌지 않았다. 앞 판은 sha256 `ce01e250a1641093` 다.
- 2026-12-11T11:10:03 UTC: 45절을 더했다 (1–6 을 넘는 후보가 없으면 둘째 round 한 번: 간격, 층, 점성과 응집, 마찰만 바꿈, 시작 반지름과 action, camera, mask, gate 는 바꾸지 않음, 목록은 첫 round 의 장면 값을 보고 여덟 이하로 run 전에 알림; 접촉 gate 는 32절 꼴 그대로 (code 결함만 다시 셈); 둘째 round 도 없으면 줄을 멈추고 '만들지 못함' 으로 보고, 셋째 round 없음; 예측 22. Lab 의 부탁, 첫 round 의 멈춘 단계 표시 넷만 봄, v10 의 값 전). 1–44절의 판정 꼴, 판정 양의 규칙, 문턱, 띠는 바뀌지 않았다. 앞 판은 sha256 `b8d04c63b90777ba` 다.
- 2026-12-11T11:28:57 UTC: 46절을 더했다 (둘째 round 에서 렌더만 바꾸는 칸도 허용: 점 그림 반지름 (지름이 간격의 0.5–2 배), 입자 렌더의 shading 과 빛, 탁자 옆면의 색과 빛; 탁자 두께는 물리의 바꿈으로 따로 적음; mask 규칙, camera, gate 는 바꾸지 않음; 모든 frame 확인을 다시 하고, 렌더를 바꾼 후보는 입자 접촉과 mask 접촉의 맞음 비 0.8 이상을 접촉 gate 의 조건으로; 목록 여덟 이하. Lab 의 물음, s33_L4_a 의 V-look 결과와 멈춤 수를 들은 뒤, s33_L4_b 의 결과 전, v10 의 값 전). 1–45절의 판정 꼴, 판정 양의 규칙, gate 의 꼴과 문턱, 띠는 바뀌지 않았다. 앞 판은 sha256 `00667af62ae99089` 다.
- 2026-12-11T11:33:56 UTC: 47절을 더했다 (46.2 의 접촉 지킴을 상대 꼴로: 렌더를 바꾼 후보의 group 최소 맞음 비 m 이 기준 m_ref − 0.02 이상, 기준은 같은 입자 상태를 기본 렌더로 다시 그린 값, 안 되면 같은 물리나 가장 가까운 첫 round 후보의 값; 첫 round 의 맞음 비를 노출로 적음; 렌더 칸을 쓰는 새 생성 code 와 사슬 확인. Lab 의 물음, Coder0 의 값, 둘째 round 목록 전, v10 의 data 값 전). 1–46절의 판정 꼴, 판정 양의 규칙, gate 의 꼴과 문턱, 띠는 바뀌지 않았다. 앞 판은 sha256 `5bb6006628ca5a1b` 다.
- 2026-12-11T11:48:39 UTC: 48절을 더했다 (47.1 은 같은 입자 상태를 두 렌더로 그리는 꼴로 구현; Coder0 의 읽기 넷을 받음 (gate 의 episode, 탁자 그림만 바꾼 후보에도 지킴, 기준 색은 첫 round 렌더의 V-color, '판' 탁자는 렌더만의 바꿈이고 table_thick 은 물리); 판 탁자에서 떨어진 모래의 보임이 바뀌어 A 와 B, C, D 는 그 렌더로 다시; 47절의 맞음 비는 양 아홉과 paired 20 의 최소. Coder0 의 알림, 둘째 round run 전, v10 의 값 전). 1–47절의 판정 꼴, 판정 양의 규칙, gate 의 꼴과 문턱, 띠는 바뀌지 않았다. 앞 판은 sha256 `f041d2f314d25717` 다.
- 2026-12-11T11:51:10 UTC: 49절을 더했다 (둘째 round 목록 0dedc975 고정: 여덟 후보, 초안에서 셋을 바꿈 (점 크기 2 를 응집 0.01 로, 그림자 1 의 두 후보를 마찰 1.5 로) 과 까닭; 여덟 모두 접촉 지킴; build pyflex_sand_r2 의 .so sha 는 Engineer 가 후보마다 확인, 다르면 ERROR; Coder0 의 메모를 노출로 적음. Coder0 의 목록, Lab 의 짚음, 둘째 round 첫 run 전, v10 의 값 전). 1–48절의 판정 꼴, 판정 양의 규칙, gate 의 꼴과 문턱, 띠는 바뀌지 않았다. 앞 판은 sha256 `4ad5eb6a12a4a219` 다.
- 2026-12-11T11:54:42 UTC: 50절을 더했다 (판 탁자는 작은 물리의 바꿈 (Lab 의 (i)): 여덟 후보 모두 같고, gate 는 판이 있는 run 으로 읽음, 충돌하지 않는 판은 만들지 않음, 접촉 지킴은 바뀌지 않음; round1_colors 가 실패하거나 NaN 이면 47.1 의 2 의 꼴, NaN 으로 넘지 않음; 한계 23. 장면 값 없음. Engineer 기록 39절, Lab 의 물음, 둘째 round 첫 run 전, v10 의 값 전). 1–49절의 판정 꼴, 판정 양의 규칙, gate 의 꼴과 문턱, 띠는 바뀌지 않았다. 앞 판은 sha256 `0b4882f3308ebbd9` 다.
- 2026-12-11T12:09:46 UTC: 51절을 더했다 (smoke 의 V-settle 로 멈춘 둘째 round 후보는 16절의 1 에 따라 한 번 다시: 비는 card 에서 처음부터, 같은 물리와 렌더, settle 후보 길이 가운데 다음 길이; 또 멈추거나 다음 길이가 없으면 뺌, 세 번째 없음; V-settle 실패에만; Engineer code V 뒤; 한계 24. 장면 값 없음. Engineer 기록 43절, Lab 의 물음, v10 의 값 전). 1–50절의 판정 꼴, 판정 양의 규칙, gate 의 꼴과 문턱, 띠는 바뀌지 않았다. 앞 판은 sha256 `d9988246d3762808` 다.
- 2026-12-11T12:17:09 UTC: 52절을 더했다 (51절 까닭 고침: smoke 의 V-settle 은 settle 단계와 같은 seed 4 개, 차는 넓이 맞춤 뒤의 입자 수; 규칙은 같음; V-settle 과 다른 확인이 함께 실패하면 다시 하지 않음 (Coder0 의 읽기). 장면 값 없음. Coder0 의 알림, v10 의 값 전). 1–51절의 판정 꼴, 판정 양의 규칙, gate 의 꼴과 문턱, 띠는 바뀌지 않았다. 앞 판은 sha256 `dcb9245c2e813c2a` 다.
