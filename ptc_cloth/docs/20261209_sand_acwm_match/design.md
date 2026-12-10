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
