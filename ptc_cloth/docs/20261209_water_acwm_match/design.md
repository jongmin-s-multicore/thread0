# water_sim matched to the ACWM Pour Water scene: one amount against a range of amounts (design)

- 부탁: Lab 의 message (2026-12-09). sand 에서 사용자가 짚은 (사용자 요청) 문제가 water 에도 있다는 Coder0 의 조사를 보고 Lab 이 정했다.
- 바탕: Coder0 의 조사 `results/water_sim/acwm_match/survey.md` (sha256 `7634107466757604`), sand 의 같은 설계 `../20261209_sand_acwm_match/design.md` (14절까지, `4a55a489464cfb4e`), 여러 양 설계 (40절까지, `b017472113120d35`), 다른 dataset 설계의 Pour Water (16–22절, `7159cb797884e135`).
- 지금 돌고 있는 water_sim 네 행 (여러 양 설계) 은 멈추지 않고, 그 결과는 "ACWM 장면이 아님" 으로 적는다 (Lab 의 결정). 이 설계의 결과도 "ACWM 의 장면에 맞춘 이 lab 의 생성기" 의 결과이고, 6절의 칸만 원본 frame 을 쓴다.

## 0 Exposure

- Designer 는 이 설계를 쓰기 전에 아래 값을 보았다.
  - ACWM Pour Water (다른 dataset result 4–5절): ACWM 으로 학습한 PT-C seed 0 과 DINO-WM 모두 gate 를 넘었다. 물 많음의 rollout R̄ 은 PT-C 0.055, DINO-WM 0.094 (가르지 못함), 물 적음은 0.127, −0.009 다.
  - sand_sim 의 여러 양 결과 (H-width 두 model 참, H-model 가르지 못함) 와 sand_acwm_match 의 첫 calibration 단계 (장면의 값).
  - Coder0 의 water 조사의 모든 칸.
- water_sim (여러 양 설계) 의 학습과 평가 값, 이 설계의 새 data 와 model 의 값은 보지 않았다.

## 1 Question and hypotheses

- 물음: 장면을 ACWM Pour Water 에 맞춘 물 data 에서, 학습의 물 양을 넓히면 범위 밖 물 양을 덜 옮기는가. 넓힌 학습에서 PT-C 가 DINO-WM 보다 덜 옮기는가.
- H-width-W (DINO-WM, PT-C 각각): range 학습이 one 학습보다 범위 밖 양을 더 지킨다.
- H-model-W: range 학습끼리 PT-C 가 DINO-WM 보다 더 지킨다.

## 2 Scene

| 칸 | 정함 | 출처 |
|---|---|---|
| 장면의 바탕 | PyFleX 예제 `test_FluidManip_wKuka.py` (KUKA 팔, 붓는 컵, 받는 상자). 여러 양 설계 10.3 과 같은 바탕 | survey 6절 |
| 받는 상자 | 처음에 비어 있다 (catcher 의 물 알갱이 0) | survey 5절의 2 |
| 컵 | 예제의 기본 크기에서 시작해, frame 0 의 컵이 화면 높이의 0.34 가 되고 1.0 배의 물이 컵 높이의 절반 근처에 오도록 크기를 정한다. 모든 양에 같은 컵 | survey 3, 5절의 5 |
| 배경과 빛 | 흰 배경, 밝은 회색 탁자, 주황과 흰 팔. 빛의 방향과 shape 의 색으로 맞춘다 (다시 빌드 없이) | survey 5절의 1 |
| camera | 수평 시선, 같은 거리. x 를 0 으로 두고 높이를 맞춘다. 2.2 의 V-cam 으로 정한다 | survey 5절의 7 |
| 화면, 시간 | 360 × 360, 300 frame, 10 fps. frame 하나의 solver step 수는 2.1 의 calibration 으로 정한다 | survey 2, 3절 |
| 물 색 | 하늘색, 렌더된 물 pixel 의 중앙값이 RGB (106, 168, 218) 에 채널마다 10 안 | survey 1절 |
| 물 mask | (B − R > 40) 이고 (B − G > 5) (10월 도구와 survey 의 규칙). 원본과 우리 frame 에 같게 | survey 0, 3절 |

### 2.0 Actions: the ACWM sequences replayed

- 원본 metadata 에는 action 법의 seed 나 macro 칸이 없다 (survey 2절). 법을 새로 흉내 내는 대신, 원본 action 열을 다시 쓴다.
  - action t 는 원본의 (0, Δy, 0, Δθ) 를 바꾸지 않은 4 차원이다 (컵을 위아래로 옮기고 기울임, frame 10 에 시작, 약 110° 뒤 frame 250 근처에서 세움).
  - 학습 episode: ACWM ind_train 의 성한 980 episode (깨진 60–79 를 뺌) 에서 `default_rng(0)` 으로 900 개의 action 열을 고른다. one 행과 range 행이 같은 900 열을 쓴다 (짝). 
  - 우리 시험 episode: ACWM ind_test 50 episode 의 action 열을 양마다 같게 쓴다. 학습 열과 겹치지 않는다.
  - 측정 decoder split: 남은 ind_train 80 열을 양마다 다시 쓴다.
- 까닭: action 의 축, 속도, 되돌림, frame 당 상한이 원본과 같아진다. 6절의 ACWM 칸도 같은 꼴의 action 을 받는다.
- V-action: 우리 생성에서 컵의 기울기 열 (simulator 가 낸 값) 이 원본 action 의 누적 기울기와 frame 마다 1° 안.

### 2.1 Solver steps per frame: calibration against ACWM frames (값 전, model 과 상관없이)

- frame 하나의 solver step 수 S 는 원본에서 읽지 못했다 (survey 8절). 후보 S ∈ {1, 2, 4}.
- 시험: ACWM ind_train 에서 `default_rng(1)` 로 고른 20 episode (2.0 의 학습 900 열과 겹쳐도 됨) 의 action 을 다시 쓴다. 물 양은 episode 마다 원본 frame 0 의 컵 물 pixel 에 10 % 안으로 맞춘다.
- 견주는 양 (episode 마다, 원본과 같은 mask):
  - C1: 상자 띠 (10월 도구의 띠, 224 화면에서 x 87–193, y 140–187) 의 물 pixel 이 끝 값의 절반에 처음 닿는 frame. 원본 값은 같은 20 episode 에서 Coder 가 낸다.
  - C2: 끝 frame ÷ frame 0 의 화면 물 pixel 비. 원본 ind_train 중앙값 1.56.
  - C3: 상자 밖에 남은 물 (튄 물) 의 pixel 비. 서술.
- 고름: C1 의 20 episode 중앙값이 원본 중앙값에 가장 가까운 S. 차가 2 frame 안으로 같으면 C2 가 1.56 에 가까운 S. 생성 시간 규칙 (8절) 을 넘는 S 는 뺀다.
- C1 이 원본과 10 frame 넘게 다르면 Lab 에 알리고, 점성 하나를 {예제 값, ×0.5, ×2} 에서 같은 법으로 고르는 둘째 단계를 한다 (sand 12절과 같은 꼴, 다시 빌드 없이 바꿀 수 있는 칸만).
- 고른 값, 세 양, 후보마다의 생성 시간을 run 기록과 result 의 앞 절에 적는다.

### 2.2 Scene match check

- V-cam: 원본 20 episode 의 끝 frame 의 상자 물 bbox 의 오른쪽 끝과 아래 끝 (화면의 0.82, 0.79) 과, frame 0 의 컵 물 bbox (x 0.21–0.40, y 0.39–0.58) 가 우리 렌더에서 각각 0.02, 0.03 안 (같은 episode 의 중앙값).
- V-color: 물 pixel 색 (2절), 배경 pixel 의 색 중앙값이 원본과 채널마다 10 안.
- V-look: 원본 | 우리 의 frame 0, 60, 150, 299 를 나란히 그린 그림을 Engineer 와 Analyst 가 따로 보고 같은 꼴인지 적는다 (서술).
- V-amount: 양 a 의 frame 0 컵 물 알갱이 수가 1.0 배의 a 배에서 2 % 안. 컵 물 pixel 은 a 배에서 10 % 안 (서술, 가림으로 비가 어긋날 수 있다).
- V-cam, V-color, V-amount 를 넘지 못하면 생성 전에 고친다.

## 3 Amounts

- 양 a 는 frame 0 의 컵 물 알갱이 수다. 1.0 배는 frame 0 의 컵 물 pixel 이 ACWM ind_train 의 중앙값 (3,853, 360 화면) 이 되는 수다.
- 원본 학습은 episode 마다 물 양이 다르고 연속이다 (5–95 % 의 pixel 2,569–5,657, 중앙값에 대한 0.67–1.47 배). 이 설계의 두 학습 꼴:

| 행 | 학습 양 |
|---|---|
| one | 모든 episode 가 1.0 배 |
| range | episode 마다 a ~ U(0.67, 1.47) (원본 학습의 5–95 % 범위와 같은 넓이) |

- range 는 원본 학습의 꼴이다. ACWM 으로 학습한 model (다른 dataset 의 Pour Water) 은 range 와 같은 꼴의 data 로 학습했다.
- 시험 양 (양마다 50 episode, 2.0 의 ind_test action 열):
  - 범위 안 (gate): 0.75, 1.0, 1.4. 서술: 1.2.
  - 범위 밖: 0.46 (원본 ood 의 적은 무리와 같은 크기, 서술), 0.5 (서술), 2.0 (판정), 2.25 (원본 ood 의 많은 무리와 같은 크기, 서술), 먼 양 (판정).
  - 먼 양은 3.0 이다. 2절의 컵에 3.0 배가 넘치지 않고 들어가지 않으면 들어가는 가장 큰 양 (2.25 이상) 으로 생성 전에 정하고 적는다.
- one 행의 gate 양은 1.0 하나, range 행은 0.75, 1.0, 1.4 다 (여러 양 설계 28–31절의 "행이 학습한 양" 을 range 의 범위 안 세 양으로 읽는다).

## 4 Measurement

- 판정 양: 상자 띠의 물 pixel (10월 도구, 다른 dataset 설계 19절의 띠와 mask). 화면 전체의 물 pixel 은 서술이다.
- model frame: frameskip 5 로 60 개 (원본 frame 0, 5, …, 295). 실제 frame 0–3 뒤 model step 4–59 를 rollout 한다. 창은 다른 dataset 설계 17절과 같다: R̄ 은 model step 50–59 (원본 250–295) 의 r(k) 평균이다. 서술 창: 20–29 (붓는 가운데), 35–44 (컵을 세우는 가운데).
- retention: r_a(k) = (P_pred(a, k) − P_pred(1.0, k)) ÷ (P_EncDec(a, k) − P_EncDec(1.0, k)), 띠 pixel 의 group 평균. 작은 차의 규칙은 여러 양 설계 4.1 (patch 하나의 넓이, 224 화면 256 px) 이다.
- 그림: 예측 token 은 이 설계의 측정 decoder (여러 양 설계 19.2 의 법, 이 설계의 decoder split 으로 학습) 로 그린다. V-decode 는 여러 양 설계 34절의 문턱이다.
- 상자 밖으로 튄 물 (서술): 생성기가 frame 마다 상자 안, 컵 안, 둘 밖의 알갱이 수를 episode json 에 적는다. 끝 frame 에 둘 밖이 처음 수의 5 % 를 넘는 episode 의 비가 2.0 배, 먼 양, 1.0 배에서 0.25 를 넘으면 그 양의 판정 문장에 단서를 붙인다.

## 5 Rows, recipes, gate, verdicts

- 행: DINO-WM one, DINO-WM range, PT-C one, PT-C range, seed 0. recipe 는 여러 양 설계 3절과 같다 (data 가 정하는 칸만: frameskip 5, action 4 차원의 정규화, 표준화 통계). DINO-WM 의 history 와 다른 칸은 ACWM Pour Water 의 기준 run (`train_pw_h1f5`) 과 같게 한다 (Coder 가 hydra.yaml 에서 읽어 값 전에 알림).
- gate (다른 dataset 설계 17절의 창): G1 Enc-Dec 띠 pixel ÷ 실제 0.90–1.10 (step 50–59), G2 rollout 양 오차 e 의 step 50–59 평균 ≤ 0.20, G3 one step 의 E1 ≤ 0.80 (step 4–59, mid4 의 e1_of 의 법). 행이 학습한 gate 양마다. PT-C 다섯 가운데 넷, DINO-WM 둘 모두. 여러 양 설계 27–33절의 0 과 도구 규칙과 순서를 쓴다.
- V-read: 시험 양마다 Enc-Dec 띠 pixel ÷ 실제 ≥ 0.70 (step 50–59).
- 표시: 여러 양 설계 4.3 의 표 (0.10, 0.05), 같은 episode 의 짝 bootstrap (양마다 `default_rng(0)`, 10,000 번).
- 판정 (2.0 배와 먼 양 따로):

| 판정 | 양 | 참 | 거짓 | 그 밖 |
|---|---|---|---|---|
| H-width-W (DINO-WM), a ∈ {2.0, 먼 양} | R̄_a(range) − R̄_a(one) | range 가 더 지킨다 | 다르지 않다, 또는 range 가 덜 지킨다 | 가르지 못함 |
| H-width-W (PT-C), 같은 a | 같은 꼴 | 같음 | 같음 | 같음 |
| H-model-W, 같은 a | R̄_a(PT-C range) − R̄_a(DINO-WM range) | PT-C 가 더 지킨다 | 다르지 않다, 또는 PT-C 가 덜 지킨다 | 가르지 못함 |

- 서술: 0.46, 0.5, 1.2, 2.25 배, 서술 창 둘, one step 의 R̄, one 끼리, 23절의 token 값, 화면 전체의 물 pixel, 튄 물.
- 두 판정 양이 갈리면 함께 적고 묶지 않는다. seed 1 을 더하면 여러 양 설계 36.2 의 두 seed 법을 쓴다.
- 문장 (예): "ACWM Pour Water 의 장면에 맞춘 water_sim 에서 물 양을 원본처럼 넓게 학습한 DINO-WM 은 한 양으로 학습한 DINO-WM 보다 2 배 물을 <표시> (seed 하나, 예비)". ACWM 의 결과로 쓰지 않는다.

## 6 Evaluating on the ACWM original tests

- 할 수 있다. 장면, camera, 화면, 300 frame, 4 차원 action 을 맞추었으므로 이 설계의 네 행을 ACWM 원본 ind_test (50) 와 ood_test (50: 물 적음 26, 물 많음 24) 의 frame 과 action 으로 평가한다.
- 도구와 법: 다른 dataset 설계 16–19절의 Pour Water 평가와 같다 (`train_pw_h1f5` epoch 6 의 decoder, 상자 띠, step 50–59, G1–G3, V-read, 작은 차의 규칙, `po_pour_eval` 의 양). 까닭: ACWM 으로 학습한 PT-C 와 DINO-WM 의 값 (다른 dataset result 4–5절) 이 같은 도구로 이미 있다.
- 판정 (ACWM 칸, 따로 적음): 물 많음 group 이 판정, 물 적음은 둘째 (다른 dataset 설계 16.3 과 같음).
  - H-width-A (DINO-WM, PT-C 각각): R̄(range) − R̄(one) 에 4.3 의 표시. 두 행이 모두 ACWM 칸의 gate (ind_test) 를 넘을 때만.
  - H-model-A: R̄(PT-C range) − R̄(DINO-WM range). 같은 조건.
  - 문장: "이 lab 의 생성기로 학습하고 ACWM 원본 Pour Water test 로 평가하면 …" (seed 하나, 예비, 학습 data 가 원본이 아님).
- 서술: ACWM 으로 학습한 DINO-WM 과 PT-C 의 값을 같은 표에 나란히 적는다 (판정에 쓰지 않음).
- V-acwm: ACWM 칸의 평가 code 가 저장 file `runs/ptc_other/pour/eval/DINOWM_pour.npz` (b0a9ef0a) 에서 통과한 code 로 낸 물 많음 rollout R̄ 의 반올림 전 값을, 같은 checkpoint 와 episode 로 상대 1e-3 안에서 다시 낸다 (sand 설계 13절과 같은 법).

## 7 Checks

| Check | 통과 | 넘지 못하면 |
|---|---|---|
| V-action | 2.0 | 고친다 |
| V-cam, V-color, V-amount | 2.2 | 고친다 |
| V-look | 2.2 (두 사람이 따로) | 서술 |
| V-mask | 물 mask 의 pixel 이 frame 0 컵 물 알갱이 수와 상관 0.9 이상 (양 아홉의 smoke) | 고친다 |
| V-count | 상자 안 + 컵 안 + 둘 밖 의 알갱이 수가 episode 마다 처음 수와 같다 | 고친다 |
| V-decode | 여러 양 설계 34절의 문턱 | 고친다 |
| V-acwm | 6절 | 고친다 |

## 8 Hosts, cost, order

- 생성: remote host 의 GPU (FleX). 2.1 의 calibration 이 먼저다. 생성 시간 규칙: 고른 S 로 학습 1,800 + 시험 450 + decoder 720 episode (300 frame) 와 mp4 인코딩이 host 하나에서 36 시간 안 (300 frame 이라 sand 의 24 시간보다 넓힘, Coder 의 bench). 넘으면 그 S 를 빼고, 남은 S 가 없으면 Lab 에 알린다.
- 학습: 행 넷. 측정 decoder 는 생성 뒤. ACWM 칸의 평가는 ACWM frame 과 `train_pw_h1f5` 가 있는 이 머신에서.
- 마감은 없다 (사용자, 2026-12-09).

## 9 Predictions (Designer, 0절의 값을 본 뒤, Analyst 가 기록한다)

| # | Quantity | 예상 |
|---|---|---|
| 1 | 네 행이 모두 gate 를 넘는다 | 50 % |
| 2 | H-width-W (DINO-WM) 2.0 배 참 | 45 % |
| 3 | H-width-W (PT-C) 2.0 배 참 | 40 % |
| 4 | H-model-W 2.0 배 참 | 15 % |
| 5 | 먼 양이 3.0 으로 만들어진다 | 40 % |
| 6 | ACWM 칸에서 네 행이 모두 gate 를 넘는다 | 30 % |
| 7 | ACWM 칸의 H-width-A (DINO-WM) 참 (gate 를 넘을 때) | 30 % |
| 8 | 2.1 의 calibration 이 S = 1 을 고른다 | 40 % |

- 까닭: ACWM Pour Water 에서는 원본처럼 넓은 양으로 학습한 두 model 모두 물 많음의 R̄ 이 0.06–0.09 로 작았다. 판정 창 (step 50–59) 이 붓기가 끝나고 컵을 세운 뒤라 상자의 물이 처음 양을 따르는 정도 자체가 작을 수 있다. 이 때문에 H-width 의 예상을 sand 보다 낮게 정했다.

## 10 Limits

1. seed 하나 (예비).
2. camera, 컵, 상자의 크기는 영상의 위치 비로 맞추었다. 원본의 3 차원 값과 생성 code 는 없다 (survey 8절).
3. 원본의 한 frame 의 solver step 수, 점성, 알갱이 크기는 모른다. 2.1 은 붓는 시점과 물 양의 비로만 맞춘다.
4. range 행의 양은 연속이라 range 의 gate 양 (0.75, 1.0, 1.4) 은 학습 분포 안의 점이다.
5. 판정 창은 300 frame 의 끝 (step 50–59) 이다. 다른 dataset 의 Pour Water 와 같은 창이고, sand 와 cloth 의 짧은 창과는 다르다.
6. ACWM 칸은 학습 data (이 lab 의 생성기) 와 시험 data (원본) 가 다르다.

## 11 Requests

- Coder0: 2절의 장면 (빈 상자, 흰 배경과 빛, 팔 색, 컵 크기, camera), 2.0 의 action 다시 쓰기와 V-action, 2.1 의 calibration code 와 bench, 4절의 알갱이 수 기록, 7절의 시험. 값 전에 알릴 것: 컵 크기와 먼 양이 들어가는지, DINO-WM 의 기준 run 칸, S 후보마다의 생성 시간.
- Coder1: 평가와 report (여러 양 설계의 code 를 고치지 않고 부르는 새 판, 창 50–59, 두 판정 양, 서술 창, 튄 물). 6절의 ACWM 칸은 `po_pour_eval` 을 고치지 않고 부르는 새 file.
- Coder2: 측정 decoder. Engineer: 7절, V-look 의 한 눈. Analyst: 예측 1–8 의 기록, 봉인 script, V-look 의 다른 눈. Hardware: host 와 차례.

## 12 The cup follows the water, as in the original (2026-12-09T04:51:24 UTC, Coder0 의 측정 `results/water_sim/acwm_match/out/cup_probe.json`, model 의 값 전)

1–11절의 판정, 문턱, 판정 양은 바뀌지 않는다. 2절의 "모든 양에 같은 컵" 과 3절의 먼 양의 줄을 이 절로 바꾼다.

- 사실 (원본 frame 0 의 측정, CPU, model 의 값 아님):
  - ind_train 98 episode 에서 frame 0 물 pixel 과의 상관이 컵 폭 0.62, 컵 윗선 −0.62 (물이 많으면 윗선이 위), 물 높이 0.96, 물 폭 0.57 이다. 원본의 컵은 일정하지 않고 물 양을 따라 커진다. 양의 대부분은 물 높이 (층 수) 다.
  - ood 많음 group 의 물 높이 중앙값은 115 pixel (ind 최대 91) 이고 컵 윗선이 더 위 (70.5 대 76) 다. frame 0 에 컵 밖의 흩어진 물방울이 물 pixel 의 5.6 % (중앙값) 다 (ind 는 0–0.3 %).
  - ood 적음 group 은 물이 낮고 (높이 35) 컵 폭이 ind 보다 넓게 잡혔다 (87 대 72). 선 검출의 문턱 방식이라 Coder0 이 그림으로 다시 본다.
  - 2절대로 컵을 예제 높이 1.2 로 고정하면 1.9 배까지만 들어가 2.0 배 이상을 만들 수 없다 (Coder0 의 계산).
- 정함:
  - 컵은 PyFleX 예제의 법대로 물 덩이의 크기를 따른다 (예제의 `size_*_pourer` 가 `dim_*_fluid_pourer` 를 따르는 식, Coder0 이 예제 code 에서 읽어 값 전에 알림). 원본의 컵이 물을 따라 커진다는 측정과 같은 쪽이다.
  - 양은 물 덩이의 층 수 (dim_y) 로만 바꾼다. 가로 두 변 (dim_x, dim_z) 은 모든 양에 같고, 1.0 배에서 frame 0 의 물 폭이 원본 ind 의 중앙값 (65 pixel) 에 맞는 값으로 정한다. 원본은 물 폭도 조금 바뀐다 (상관 0.57). 이것은 맞추지 않는다 (한계 7).
  - 1.0 배는 frame 0 의 물 pixel 이 원본 ind_train 중앙값 (3,853) 에 맞는 층 수다 (3절과 같음).
  - V-cup (2.2 에 더함): 1.0 배에서 렌더한 컵 윗선과 컵 폭이 원본 ind_train 중앙값 (윗선 76, 폭 72 pixel) 과 각각 4 pixel 안. 2.25 배에서 컵 윗선이 원본 ood 많음 group 의 중앙값 (70.5) 과 6 pixel 안 (서술).
  - 먼 양 (3절): 컵이 물을 따르므로 3.0 배를 생성한다. 3절의 "들어가지 않으면" 줄은 쓰지 않는다. 판정 양은 2.0 배와 3.0 배다.
  - 흩어진 물방울 (서술): 우리 frame 0 의 컵 밖 물 pixel 비를 양마다 적는다. 원본 ood 많음의 5.6 % 는 frame 0 의 물 pixel 을 키우므로, 6절의 ACWM 칸의 서술에 함께 적는다.
- 한계에 더한다: 7. 원본은 물 폭과 컵 폭도 양을 따라 조금 바뀌는데, 이 생성기는 층 수만 바꾼다. 8. ood 적음 group 의 넓은 컵은 맞추지 않는다.
- 예측 5 ("먼 양이 3.0 으로 만들어진다", 40 %) 는 이 절로 정해진다. 결과는 생성 뒤 V-amount 로 읽는다.

## 13 Correction to 12: the cup height is fixed in the example, and the far verdict amount (2026-12-09T04:53:32 UTC, Coder0 이 읽은 예제 code (`test_FluidManip_wKuka.py` 196–210행), model 의 값 전)

1–12절의 판정 꼴, 문턱은 바뀌지 않는다. 12절의 "먼 양 3.0 을 생성, 판정은 2.0 배와 3.0 배" 를 이 절로 바꾼다.

- 사실 (예제 code): 컵의 가로 크기는 물 덩이를 따른다 (size_x = dim_x · radius − 0.06, size_z 도 같음). 컵의 높이는 1.2 로 상수이고 컵 중심의 높이도 상수다. 이 때문에 층 수 (dim_y) 만 바꾸면 컵은 바뀌지 않는다. 12절의 "컵이 물을 따르므로 3.0 배를 만들 수 있다" 는 틀렸다 (Designer 의 잘못, 예제 code 를 읽기 전에 씀).
- 읽기: 원본 ood 많음 group 의 물 높이 (115 pixel, ind 최대 91) 와 frame 0 의 컵 밖 물방울 (5.6 %) 은, 원본도 높이 1.2 의 컵에 컵보다 많은 물을 넣어 처음부터 넘쳤다는 것과 맞다 (어림). 이 설계는 예제의 법을 따른다: 컵 가로는 물 덩이를 따르고 높이는 1.2, 양은 층 수로 바꾼다 (12절의 양 줄은 바뀌지 않음).
- 정함 (먼 판정 양, sand 설계 20절과 같은 꼴):
  - 넘침: frame 0 (가라앉힌 뒤) 에 컵 밖에 있는 물 알갱이의 비. 생성기가 episode 마다 적는다.
  - 시험 양에 2.5 배를 더한다 (50 episode).
  - 먼 판정 양: {3.0, 2.5, 2.25} 가운데 smoke 에서 넘침의 episode 중앙값이 0.10 이하인 가장 큰 양. 셋 모두 넘으면 2.0 배만 판정한다. 2.0 배도 같은 확인을 하고, 0.10 을 넘으면 Lab 에 알린다.
  - 0.10 은 원본 ood 많음 group 의 컵 밖 물 pixel 비 (중앙값 5.6 %, 90 % 분위 9.7 %) 를 덮는 크기다.
  - 판정에 쓰지 않는 큰 양은 서술로 적고 넘침의 비를 함께 적는다.
  - 사용자의 요청은 (사용자 요청) 였다 (Lab 이 전함, sand). 3.0 배가 빠지면 까닭 (컵이 넘침) 을 판정 문장에 적는다.
- V-cup 은 12절대로 1.0 배의 컵 윗선과 폭 (76, 72 pixel, 4 pixel 안) 이다. 원본 윗선의 양에 따른 변화 (상관 −0.62) 는 예제의 법으로 설명되지 않는다. 맞추지 않고 서술로 적는다 (한계 9).
- 예측 5 ("먼 양이 3.0 으로 만들어진다") 는 "3.0 배가 먼 판정 양이 된다" 로 읽는다.

## 14 The cup is constant and its position varies: amount as the fill fraction (2026-12-09T04:55:46 UTC, Coder0 의 다시 읽음 (cup_probe), model 의 값 전)

1–13절의 판정 꼴, 문턱, 먼 판정 양의 규칙 (13절) 은 바뀌지 않는다. 12절의 "원본의 컵이 물을 따라 커진다" 는 읽기와 3절의 1.0 배와 range 의 정의를 이 절로 바꾼다.

- 사실 (Coder0, 원본 frame 0, model 의 값 아님): ind_train 98 episode 에서 컵의 높이 ÷ 폭이 1.75–1.91 (중앙값 1.85) 로 거의 같고, 컵의 폭과 높이의 상관이 0.97 이다. 컵의 꼴은 같고 화면의 크기만 다르다. 컵의 자리 (camera 와의 거리) 가 episode 마다 다른 원근으로 읽힌다 (예제도 컵의 x, z 를 무작위로 뽑는다). 원근을 뺀 양 (물 높이 ÷ 컵 높이, 채운 비) 이 물 pixel ÷ 컵 폭² 와 상관 0.98 이다. 채운 비는 0.37–0.62, 중앙값 0.45 다. 컵 중심의 열은 85–124 pixel (표준편차 8) 이고, 환산한 x 는 −0.72 … −0.56 으로 예제의 범위 (−0.7 … −0.6) 와 맞는다.
- 12절의 고침: 원본의 컵은 양과 상관없이 같고 (예제와 같음), 앞의 상관 (컵 폭과 물 pixel 0.62) 은 원근에서 왔다. 13절의 정함 (예제의 컵, 양은 층 수) 은 바뀌지 않는다.
- 정함:
  - 양의 기준: 양 a 는 frame 0 의 채운 비 (물 덩이 높이 ÷ 컵 높이) 가 1.0 배 채운 비의 a 배인 층 수다. 1.0 배는 원본 ind_train 의 채운 비 중앙값 0.45 다 (3절의 "물 pixel 3,853" 을 바꿈. pixel 은 컵 자리의 원근으로 흔들린다).
  - range (3절을 바꿈): 원본 ind_train 의 채운 비의 5 % 와 95 % 분위 (Coder0 이 같은 98 episode 에서 낸다) 를 0.45 로 나눈 범위에서 episode 마다 a 를 고르게 뽑는다. 그 범위를 run 기록에 적는다. range 행의 gate 양 (0.75, 1.0, 1.4) 이 그 범위 밖이면, 범위의 아래 끝 근처, 1.0, 위 끝 근처의 세 양으로 바꾸어 적는다.
  - 컵의 자리: 예제대로 episode 마다 x, z 를 뽑는다. 범위는 예제의 기본 (x −0.7 … −0.6, z ±0.35) 이다. V-pos 를 더한다: smoke 의 1.0 배에서 frame 0 컵 중심 열의 중앙값이 원본 (ind_train) 과 5 pixel 안이고, 표준편차가 원본 (8 pixel) 의 0.5–2 배. 넘지 못하면 범위를 원본 쪽으로 고친다.
  - V-cup (12절) 은 컵이 범위의 가운데 자리에 있을 때 본다.
  - 컵의 넘침 (13절): 채운 비 1 이 넘침의 시작이라, 1.0 배가 0.45 이면 2.2 배 근처에서 컵이 찬다. 먼 판정 양의 규칙 (13절, 넘침 중앙값 0.10 이하) 은 바뀌지 않는다.
- 한계에 더한다: 10. 컵 자리의 원근으로 frame 0 의 물 pixel 이 episode 마다 흔들린다 (원본에서도 같음, Coder0 의 어림 ±15 %). retention 의 분자와 분모는 group 평균이라 모든 행과 양에 같은 흔들림이다.
- 예측은 바뀌지 않는다.

## 15 The original training amounts come in two groups: range drawn from the original values (2026-12-09T04:57:25 UTC, Coder0 의 측정 `results/water_sim/acwm_match/out/fill_fraction.json`, model 의 값 전)

1–14절의 판정 꼴, 문턱, 1.0 배의 기준 (채운 비 0.445) 은 바뀌지 않는다. 14절의 range 와 range 행의 gate 양을 이 절로 바꾼다.

- 사실 (원본 ind_train 98 episode 의 채운 비): 5 % 0.376, 중앙값 0.445, 95 % 0.601. 분포가 두 덩이 (0.38–0.40 근처, 0.58–0.60 근처) 로 갈린다. 컵 아래 끝을 잡는 법에 따라 값이 4–5 % 바뀌지만, 중앙값으로 나눈 비 (0.845–1.35) 는 거의 같다.
- 읽기: 원본의 학습 양은 연속이라기보다 두 값 근처에 모여 있다. 고른 뽑기 (14절) 는 원본에 없는 가운데 양을 많이 넣는다.
- 정함:
  - range: 학습 episode 마다 원본 ind_train 98 episode 의 채운 비 가운데 하나를 `default_rng(0)` 으로 뽑아 (돌려 넣으며) 그 비 ÷ 0.445 를 양으로 쓴다. 원본 학습의 양 분포를 바꾸지 않고 따른다. 뽑은 양의 분포를 run 기록에 적는다.
  - one: 1.0 배 (채운 비 0.445). 원본의 두 덩이 사이의 양이지만, 3절의 기준과 retention 의 기준 group 이 1.0 배라 바꾸지 않는다.
  - range 행의 gate 양: 두 덩이의 중앙값 (채운 비 0.49 에서 나눔) ÷ 0.445 와 1.0 배. Coder0 이 같은 98 episode 에서 두 중앙값을 내어 값 전에 알린다 (어림 0.88, 1.33). 0.75 와 1.4 는 서술 시험 양으로 남긴다.
  - 시험 양 (3절과 13절을 모음): 0.46, 0.5, 0.75, 두 덩이 중앙값 둘, 1.0, 1.2, 1.4, 2.0, 2.25, 2.5, 3.0. 판정은 2.0 배와 13절의 먼 판정 양이다.
- 한계에 더한다: 11. 1.0 배 (one 의 양) 는 원본 학습에서 드문 양이다.

## 16 The one-amount row learns the lower original group; 1.0× moves there (2026-12-09T04:59:10 UTC, Lab 의 물음, model 의 값 전)

1–15절의 판정 꼴, 문턱, 먼 판정 양의 규칙 (13절) 은 바뀌지 않는다. 3절과 14–15절의 "1.0 배" 의 기준, one 의 양, range 의 gate 양, 시험 양 목록을 이 절로 바꾼다.

- 물음 (Lab): 15절의 one (채운 비 0.445) 은 원본 학습의 두 덩이 사이라 원본에서 드문 양이다. range 에게도 1.0 배가 드문 양이 된다 (retention 의 기준 group 인데 range 가 거의 배우지 않음). 6절의 ACWM 칸에서 one 행에게는 원본 ind_test 의 두 덩이가 모두 배운 양 밖이다.
- 정함: 1.0 배를 원본의 아래 덩이의 중앙값으로 옮긴다.
  - 1.0 배 = 원본 ind_train 98 episode 가운데 채운 비 0.49 아래 덩이의 중앙값 0.3999 (66 episode, Coder0 이 `fill_fraction.json` f53c425c 에서 낸 값). 양 a 는 채운 비가 그 값의 a 배인 층 수다.
  - one: 1.0 배 (아래 덩이). range: 15절대로 원본 98 값에서 뽑고 새 1.0 배로 나눈다 (0.94–1.54 배). 두 행 모두 1.0 배를 배운다.
  - range 행의 gate 양: 1.0 배와 위 덩이의 중앙값 (0.5867, 32 episode, 1.467 배). one 행의 gate 양: 1.0 배.
  - 까닭 1: 기준 group (1.0 배) 을 두 행이 모두 배운다. 여러 양 설계에서 1.0 이 single 과 multi 모두의 학습 양이었던 것과 같은 꼴이다.
  - 까닭 2: range 의 위 덩이 (1.467 배) 에서 판정 양 2.0 배까지가 1.36 배로, 여러 양 설계 (multi 끝 1.5, 판정 2.0) 와 거리가 같다.
  - 까닭 3: 아래 덩이를 고르면 컵에 담기는 양이 커진다 (채운 비 0.3999 면 2.5 배에서 컵이 참). 위 덩이 (0.59) 를 1.0 으로 하면 1.7 배에서 컵이 차 2.0 배를 만들 수 없다.
- 시험 양 (15절과 Coder0 이 알린 목록을 바꿈, 모두 새 1.0 배에 대한 배): 0.5, 0.75, 1.0, 1.25 (두 덩이 사이, 서술), 1.467 (위 덩이), 2.0 (판정), 2.25, 2.5, 3.0 (13절의 먼 판정 양 후보). 원본 ood 의 적음과 많음 group 의 채운 비 중앙값 (Coder0 이 낸다) ÷ 새 1.0 배를 서술 시험 양으로 더한다. decoder split 도 같은 양이다.
- 6절의 ACWM 칸: 원본 ind_test 에는 두 덩이가 섞여 있어, one 행에게 위 덩이는 배운 양 밖이다. gate 와 판정의 법은 바뀌지 않는다 (ind_test 전체). 서술로 ind_test 를 두 덩이로 나눈 G2 와 R̄ 을 함께 적는다. one 행이 ACWM 칸의 gate 를 넘지 못하면 H-width-A 는 "읽지 않음 (one 의 ACWM gate)" 이다.
- 예측은 바뀌지 않는다. 14절의 한계 11 ("1.0 배가 원본에서 드문 양") 은 이 절로 쓰지 않는다.

## 17 Which water mask: the October tool for the measure, the colour rule for the generator checks (2026-12-09T05:15:12 UTC, Coder1 의 물음, model 의 값 전)

1–16절의 판정, 문턱은 바뀌지 않는다. 2절 표의 "물 mask" 줄을 이 절로 바꿔 읽는다.

- 사실 (Coder1): 10월 도구 (`eval_pour_water.water_mask`) 의 물 mask 는 HSV (색상 98–110, 채도 > 70, 명도 > 100) 다 (다른 dataset 설계 19절). 2절 표는 "(B − R > 40) 이고 (B − G > 5)" 를 "10월 도구와 survey 의 규칙" 이라 적었는데, 이 규칙은 survey 의 규칙이고 10월 도구의 규칙이 아니다 (Designer 의 잘못).
- 정함:
  - 판정 양과 서술의 물 pixel (4절의 상자 띠와 화면 전체, 5절, 6절의 ACWM 칸) 은 10월 도구 (`band_count`, `water_mask` 의 HSV) 로 센다. 6절의 ACWM 으로 학습한 두 model 과 같은 도구다.
  - 색의 규칙 (B − R > 40 이고 B − G > 5) 은 생성의 확인 (V-mask, V-color, V-cam 의 bbox, 채운 비와 넘침의 pixel 셈) 과 survey 의 값에만 쓴다.
  - V-mask 에 한 줄을 더한다: smoke 의 frame 에서 두 mask 의 물 pixel 수가 양마다 상관 0.95 이상. 넘지 못하면 Lab 에 알린다 (두 mask 가 다른 것을 세는지 본다).

## 18 Five points from the generator check (2026-12-09T05:26:10 UTC, Engineer 의 기록 (water_sim 18절, gen_wacwm 3944734c), model 의 값 전)

1–17절의 판정, 문턱은 바뀌지 않는다. 2.1, 2.2 의 확인 줄 몇을 이 절로 바꿔 읽는다.

1. V-amount (2.2, 14, 16절): 알갱이 수의 줄 (양 a 의 알갱이 수가 1.0 배의 a 배에서 2 %) 은 바뀌지 않는다. 채운 비의 줄을 더한다: 원본을 센 것과 같은 probe 로 우리 frame 0 의 채운 비를 낸다. 1.0 배의 채운 비 중앙값이 0.3999 의 5 % 안이어야 넘는다 (확인). 0.5–2.25 배는 채운 비 ÷ (0.3999 · a) 를 적는다 (서술). 컵 높이에서 잘리는 양 (2.5, 3.0 배) 은 이 줄에서 뺀다.
2. V-cam (2.2): code 가 보는 상자 앞 선의 자리 (열 298.5, 행 285.0, 원본 frame 0 의 상자 선에서 Coder0 이 맞춘 값, 2 pixel 안) 를 받는다. 상자의 기하로 camera 를 맞추는 확인이라 물의 움직임과 상관이 없다. 2.2 의 물 bbox 의 줄 (끝 frame 의 상자 물, frame 0 의 컵 물) 은 서술로 적는다.
3. range 의 뽑기 (15절): 98 값의 순열을 되풀이하는 뽑기 (값마다 9–10 번) 를 받는다. 원본 분포를 따르는 뜻은 같고, 값마다 나오는 수가 고르다.
4. C2 의 원본 값 (2.1): 2.1 의 1.56 은 survey 의 다른 도구의 값이다. 같은 도구 (probe) 로 같은 20 episode 에서 낸 원본 값 1.68 과 견준다.
5. 생성의 칸 (받음): frame 0 은 가라앉힘 60 solver step 뒤다. 컵 안의 판정 여유는 위 0, 옆과 아래 0.04 다 (넘침의 셈, 13절). 두 값을 run 기록과 result 의 앞 절에 적는다. V-settle 은 sand 18절과 같은 꼴로 더한다: 컵이 기울기 전인 frame 0–3 (원본은 frame 10 에 기울기 시작) 의 화면 물 pixel 변화가 2 % 안.

## 19 The model action uses dimensions 1 and 3 only (2026-12-09T05:41:25 UTC, Engineer 의 물음, model 의 값 전)

- 1–18절의 판정, 문턱은 바뀌지 않는다. 5절의 "action 4 차원의 정규화" 를 이 절로 바꿔 읽는다.
- 사실: 원본 action 의 차원 0 과 2 는 모든 episode 에서 0 이다 (survey 2절). 원본 baseline (`po_pour.py` 의 ACTION_DIMS (1, 3), `train_pw_h1f5` 의 action embedding 입력 10 = 2 차원 × frameskip 5) 도 차원 1, 3 만 쓴다.
- 정함: model 에 넣는 action 은 차원 1 (Δy) 과 3 (Δθ) 이다. 학습 split 의 평균과 표준편차로 표준화하고, frameskip 5 의 원본 step 을 붙여 model step 마다 10 차원이다. 학습 (Coder0 `wacwm_train`) 과 평가 (Coder1) 가 같은 칸을 쓴다. 6절의 ACWM 칸도 같은 변환이다.
- 까닭: 늘 0 인 차원은 표준편차가 0 이라 표준화가 정해지지 않고, baseline 과 같은 칸이어야 6절의 견줌이 같은 꼴이다.
- 생성은 2.0 대로 원본의 4 차원 action 을 바꾸지 않고 다시 쓴다. 이 절은 model 에 넣는 칸만 정한다.

## 20 Three settings after the GPU smoke: fill scale, settle length, cup position and light (2026-12-09T06:31:29 UTC, Engineer 의 GPU smoke (water_sim 25절) 와 Coder0 의 v3, model 의 값 전)

1–19절의 판정, 문턱, 양의 정의 (채운 비, 1.0 배 = 0.3999) 는 바뀌지 않는다. 생성의 설정 칸 셋을 이 절로 정한다. 모두 smoke 의 장면 값을 본 뒤 정하는 생성 설정이고, model 의 값과 무관하다.

- 사실 (Engineer 의 smoke v2): V-fill (18절, 1.0 배 probe 채운 비 0.246, 목표 0.3999), V-settle (2.0 배 0.14, 3.0 배 0.23), V-cam (화면 가장자리의 어두운 띠를 상자 선으로 읽음), V-pos (컵 중심 열 중앙값 120.5, 원본 110.0), 겉모습 (아래 띠, 빛) 이 넘지 못했다.
- 정함:
  1. 채운 비: 물이 층 간격의 식보다 촘촘하게 가라앉아 1.0 배의 채운 비가 식의 0.61 배다. 층 수의 비 (rows_scale) 를 GPU 의 probe 로 맞춰 1.0 배의 채운 비 중앙값이 0.3999 의 2 % 안이 되게 한다 (`--tune_fill`). 모든 양의 알갱이 수는 1.0 배의 a 배를 지킨다 (V-amount 의 알갱이 수 줄은 바뀌지 않음). 18절의 V-amount 의 채운 비 줄 (5 %) 도 함께 본다.
  2. 가라앉힘: 18절의 60 solver step 을 바꾼다. {60, 120, 180, 240, 300} 가운데 모든 양에서 frame 0–3 의 화면 물 pixel 변화가 2 % 안인 가장 짧은 길이를 smoke 로 정한다 (`--sweep_settle`). 모든 양에 같은 길이다. 8절의 36 시간 규칙을 bench 로 다시 본다.
  3. 컵의 자리와 빛: 컵 x 의 범위를 [−0.81, −0.71] 로 옮긴다 (14절의 "범위를 원본 쪽으로"). V-pos 를 다시 본다. 빛 (light_dir, light_fov) 은 격자로 찾고, 원본의 탁자와 배경 pixel (255 와 (243, 243, 240) 근처의 고른 색) 에 V-color 의 문턱 (채널마다 10) 으로 맞는 값을 고른다. V-cam 은 상자 선을 화면 가장자리의 어두운 띠와 가려 읽는 고친 code 로 다시 본다.
- 고른 값 (rows_scale, 가라앉힘 길이, 컵 x 범위, 빛) 과 smoke 의 확인 값을 run 기록과 result 의 앞 절에 적는다.
- 한계에 더한다: 12. 생성의 설정 칸 셋은 smoke 의 실패를 본 뒤에 정했다 (model 값과 무관).

## 21 The v4b smoke: V-settle scope for overflowing amounts, and far verdict amount 2.5× (2026-12-09T09:23:39 UTC, Hardware 의 smoke `acwm_match_v4b_host2/smoke/checks.json` 55386e6e, model 의 값 전)

1–20절의 판정 꼴, 문턱, 양의 정의는 바뀌지 않는다. 18절의 `V-settle` 적용 범위와 13절의 먼 판정 양을 이 절로 정한다. smoke 의 장면 값을 본 뒤 정하는 생성 확인의 범위 규칙이며 model 의 값과 무관하다.

- 사실 (`smoke/checks.json` 55386e6e, `wacwm_cfg_v4b.json` c1d21d1b: `rows_scale` 1.7482, `settle` 300, `cup_x` [−0.80, −0.60]):
  - 열 개 확인 가운데 아홉 개 (`V-amount`, `V-mask` corr 0.992 / HSV 1.000, `V-count`, `V-fill` 1.0 배 0.3909 = 목표의 97.7 %, `V-cup` 윗선 79 / 폭 71, `V-cam`, `V-color`, `V-pos` 중앙값 111.25 / 표준편차 5.62, `V-action`) 가 통과했다.
  - `V-settle` 은 0.5–2.5 배 열 양 모두 0.0030–0.0086 (2 % 의 절반 아래) 으로 통과했고, 3.0 배 하나만 0.048 로 넘지 못했다.
  - frame 0 넘침 중앙값 (13절): 2.0 배 0.007, 2.25 배 0.003, 2.5 배 0.022, 3.0 배 0.159 (컵 밖 물방울 비 18.6 %).
- 읽기: 3.0 배는 높이 1.2 컵의 용량을 물리적으로 넘어 처음부터 15.9 % 가 넘쳐 흐르므로 (13절로 이미 판정에서 빠진 서술 양), frame 0–3 동안 넘친 물이 떨어지며 4.8 % 변화가 생긴다. 3.0 배 하나 때문에 모든 episode 의 가라앉힘을 더 늘리면 전체 생성 시간만 커진다.
- 정함:
  1. `V-settle` (18절, frame 0–3 변화 ≤ 2 %) 은 넘침 중앙값이 0.10 이하인 양 (학습, gate, 판정 양을 모두 포함: 이 설정의 0.5–2.5 배 열 양) 에 적용한다. `settle = 300` 에서 열 양 모두 통과 (최대 0.0086) 다. 0.10 을 넘는 넘침 양 (3.0 배) 의 `V-settle` 값 (0.048) 은 서술로만 적고 생성을 막지 않는다.
  2. 먼 판정 양 (13절): `{3.0, 2.5, 2.25}` 가운데 넘침 중앙값 ≤ 0.10 인 가장 큰 양은 2.5 배 (0.022) 다. 판정 양은 2.0 배와 2.5 배다. 3.0 배는 서술로 남기고, 판정 문장에 "3.0 배는 frame 0 넘침이 15.9 % 라 서술로 적음 (먼 판정 양 2.5 배)" 을 붙인다.
  3. 예측 5 ("먼 양이 3.0 으로 만들어진다" → 13절 "3.0 배가 먼 판정 양이 된다", 40 %) 는 틀림이다.
  4. 생성 전 남은 조건: 2.1 의 S ∈ {1, 2, 4} calibration (C1, C2, C3 와 36 시간 bench; 고른 S 가 4 와 다르면 고른 S 에서 `V-fill` 과 `V-settle` 이 유지되는지 확인) 및 두 사람의 `V-look` (서술).
- 한계에 더한다: 13. `V-settle` 의 적용 범위 (넘침 중앙값 ≤ 0.10 인 양만) 는 smoke 실패를 본 뒤 정한 생성 확인 범위다 (model 값과 무관).

## 22 Pre-registered early-fill check: H-early (값 전) (2026-12-09T09:27:42 UTC, 사용자의 Pour Water 영상 관찰 (Lab 이 전함), water_acwm_match 의 model 값 전)

1–21절의 판정 (`H-width-W`, `H-model-W`, `H-width-A`, `H-model-A`) 과 문턱은 바뀌지 않는다. 이 절은 사용자의 Pour Water 영상 관찰 ((사용자 요청)) 을 아직 값이 없는 새 data 에서 값 전 검증 항목 (`H-early`) 으로 등록한다.

### 22.0 Why and independent variable

- 왜 하는가: ACWM Pour Water 영상에서 DINO-WM 은 물줄기가 상자에 닿기 전에 상자에 물을 미리 그린 반면, PT-C 는 물줄기가 닿은 뒤에 찼다 (다른 dataset 설계 24절). 그 관찰은 영상을 본 뒤의 사후 서술이다. 장면을 맞춘 새 `water_acwm_match` 에서는 model 값이 없으므로, 같은 현상을 값 전에 검증할 수 있다.
- 독립 변수: model 묶음 (PT-C range 대 DINO-WM range; 서술로 one 대 one, 그리고 6절의 ACWM 원본 test 칸). 같은 측정 도구, 같은 시험 episode, 같은 붓기 시작 문턱을 쓴다.
- 노출: Designer 는 ACWM Pour Water 영상 서술 (`high_episode_1` 에서 DINO-WM 이 step 5–15 에 미리 참) 만 보았다. 다른 dataset 24절의 수치와 `water_acwm_match` 의 model 값은 아무도 보지 않았다.

### 22.1 Quantities and tool check (다른 dataset 24.1 과 같은 정의)

- 평가 출력의 상자 띠 물 pixel (10월 HSV 도구, model step k = 4–59) 을 쓴다.
- episode 마다 Real 끝 물 양 `B_end` = Real 의 step 50–59 평균, 문턱 `θ_ep = max(100, 0.10 × B_end)`, `t_pour(X)` = step 4–59 중 `B_X(k) ≥ θ_ep` 인 가장 이른 step k.
- 양 1 (이른 채움): `t_pour(Real) ≥ 5` 인 episode 에서 `P_early(X)` = `k = 4 .. t_pour(Real) − 1` 의 평균, `r_early(X) = P_early(X) ÷ B_end` (PT-C 는 checkpoint 다섯의 episode 별 평균). 짝 차 `Δ_r = r_early(PT-C) − r_early(DINO-WM)` 와 `Δ_early = P_early(PT-C) − P_early(DINO-WM)`, 구간은 episode 짝 bootstrap (`default_rng(0)`, 10,000 번, 95 %).
- 양 2 (채움 시점 차): `Δt_pour(X) = t_pour(X) − t_pour(Real)` (유한한 episode 의 평균과 중앙값, "문턱 미도달" 수 별도), 이른 채움 episode 비 `S_early(X)` = `t_pour(X) ≤ t_pour(Real) − 3` 의 비 (1 step 이상 먼저인 비도 함께).
- `V-early-read`: 양마다 Enc-Dec 의 `P_early` 평균 < 100 px 이고 `|t_pour(Enc-Dec) − t_pour(Real)|` 중앙값 ≤ 1 step 이며, `t_pour(Real) ≥ 5` 인 episode 가 그 group 의 80 % 이상. 넘지 못한 양은 `H-early` 를 "읽지 않음 (V-early-read)" 으로 적는다.

### 22.2 Verdict: H-early (seed 하나, 예비)

- 판정 칸 (세 칸 따로, 하나로 묶지 않음):
  1. `water_acwm_match` 1.0 배 (범위 안, PT-C range 대 DINO-WM range).
  2. `water_acwm_match` 2.0 배 (범위 밖 판정 양, PT-C range 대 DINO-WM range).
  3. 6절의 ACWM 원본 test 물 많음 (PT-C range 대 DINO-WM range).
- 두 행 모두 해당 gate (5절 또는 6절) 와 `V-early-read` 를 넘을 때만 표시를 낸다.
- 표시 (양 `Δ_r = r_early(PT-C) − r_early(DINO-WM)`, 0–1 비율 척도라 4.3 과 같은 0.10 / 0.05 문턱):
  - "PT-C 가 덜 미리 그린다": `Δ_r ≤ −0.10` 이고 위 끝 < 0.
  - "PT-C 가 더 미리 그린다": `Δ_r ≥ +0.10` 이고 아래 끝 > 0.
  - "다르지 않다": `|Δ_r| < 0.05` 이고 구간이 −0.10 … +0.10 안.
  - 그 밖은 가르지 못함.

| H-early (칸마다 따로) | 조건 |
|---|---|
| 참 | 두 행이 gate 와 V-early-read 를 넘고 "PT-C 가 덜 미리 그린다" |
| 거짓 | 두 행이 gate 와 V-early-read 를 넘고 "다르지 않다" 또는 "PT-C 가 더 미리 그린다" |
| 가르지 못함 / 읽지 않음 | 그 밖, 또는 gate·V-early-read 미통과 |

- 서술: 2.5 배 (먼 판정 양), 0.5 배, 0.687 배, 1.467 배, one 행끼리 (PT-C one 대 DINO-WM one), `Δt_pour` 와 `S_early` (두 행과 Real, Enc-Dec).
- 문장 (예): "water_acwm_match 의 <1.0 배 / 2.0 배> 에서 붓기 시작 전 상자 이른 채움은 PT-C range 가 DINO-WM range 보다 <표시> (seed 하나, 예비)". `H-width-W` 와 `H-model-W` 의 판정을 바꾸지 않는다.

### 22.3 Predictions (Designer, 22.0 의 노출 뒤, Analyst 가 기록한다)

| # | Quantity | 예상 |
|---|---|---|
| 9 | H-early 참 (water_acwm_match 1.0 배, range 끼리) | 40 % |
| 10 | H-early 참 (water_acwm_match 2.0 배, range 끼리) | 45 % |
| 11 | DINO-WM range 의 S_early (3 step 이상 이른 채움) 가 2.0 배에서 0.50 이상 | 50 % |

- 까닭: DINO-WM (history 1, teacher forcing) 은 자기 출력 rollout 학습이 없고 한 frame 만 보아, 기울기 초기에서 붓기가 진행 중인 frame 쪽으로 평균해 상자에 물을 일찍 그릴 가능성이 있다. PT-C 는 4 frame 문맥과 자기 출력 7 step rollout 으로 학습하므로 붓기 전 빈 상자를 더 오래 유지할 수 있다. 다만 두 model 모두 50 step 이상의 긴 rollout 이라 10 % 이상 차가 안정적으로 날지는 불확실하다.

### 22.4 Requests

- Coder1: 다른 dataset 24절의 CPU 계산·그림 script (저장된 `runs/ptc_other/pour/eval/` 사용) 와 `water_acwm_match` 평가·report 에 22.1–22.2 추가.
- Engineer: `t_pour`, `P_early`, `r_early`, `S_early` 의 합성 시험과 확인.
- Analyst: 예측 9–11 기록, 봉인 script (`wa_read`) 에 `H-early` 추가.

## 23 Calibration chooses S = 1, all ten checks pass, generation starts (2026-12-09T09:41:48 UTC, Hardware 의 calibration `f330d77a` · bench `66118944` · S = 1 smoke `635110a8`, 두 V-look, model 의 값 전)

1–22절의 판정, 문턱, 양의 정의는 바뀌지 않는다. 2.1 의 calibration 과 생성 전 확인을 이 절로 마친다.

- 2.1 calibration (`runs/water_sim/acwm_match_v4b_host2/cal/calibrate.json` `f330d77a`, 원본 20 episode: C1 115.5 frame, C2 1.683, C3 0.153):
  - S = 1: C1 중앙값 116.0 (원본과 차 0.5 frame), C2 1.543, C3 0.126, 5.04 초/episode.
  - S = 2: C1 93.0, C2 1.405, C3 0.011.
  - S = 4: C1 82.5, C2 1.407, C3 0.000.
  - 고름: S = 1 (`cfg_chosen_S.json` `8a28389c`). 차 0.5 frame 으로 둘째 단계 점성 calibration 은 필요 없다.
  - 예측 8 ("2.1 의 calibration 이 S = 1 을 고른다", 40 %) 은 맞음 이다.
- 생성 시간 bench (`bench.json` `66118944`, 3,230 episode): 1 worker 4.97 시간, 2 worker 2.48 시간으로 8절의 36 시간 규칙을 크게 넘는다.
- S = 1 재확인 smoke (`acwm_match_v4b_S1_host2/smoke/checks.json` `635110a8`): 3.0 배의 V-settle (0.0122 ≤ 0.02; 0.5–2.5 배는 0.0019–0.0042) 까지 포함해 열 개 확인 모두 통과 (10 / 10). 먼 판정 양은 2.5 배 (넘침 0.022; 3.0 배 0.159 는 서술) 로 21절과 같다.
- 두 사람의 V-look (frame 0 은 S 와 무관하게 같은 설정): Engineer (`water_sim.md` 32절) 와 Analyst (`vlook_frame0_v4b.md` `4b02a24f`, 0.5–2.5 배) 모두 "같은 꼴" 이다.
- 생성 전 조건을 모두 넘었으므로 `cfg_chosen_S.json` (`8a28389c`, S = 1, `rows_scale` 1.7482, `settle` 300, `cup_x` [−0.80, −0.60]) 으로 본 생성을 시작한다.

## 24 User check before training, and what to compare with the original (2026-12-09T12:13:35 UTC, 사용자의 지시 (Lab 이 전함), model 의 값 전)

1–23절의 판정, 문턱, 예측, 행의 차례, gate 는 바뀌지 않는다. 학습의 시작 조건 하나를 더하고, 원본과 견줄 점을 이 설계의 줄에서 모아 적는다.

### 24.0 Why

- 사용자의 지시 (Lab 이 전함, 2026-12-09): water_acwm 의 생성 data 로 학습을 곧장 시작하지 않는다. sand_acwm 처럼 원본 ACWM-Phys Pour Water 와 눈으로 견준 뒤 정한다.
- sand_acwm 에서는 생성 전 확인 (calibration, smoke 의 V 줄) 을 모두 넘은 장면이 원본과 나란히 놓고 보니 렌더링 (매끈한 표면 대 낱알 점), 응집 (덩어리 대 얇게 퍼짐), 양의 범위에서 달랐다 (sand_acwm_match 의 보류). V 줄은 수치 몇 개를 맞추는 확인이라 겉모습 전체의 같음을 보장하지 않는다.

### 24.1 Start condition added

- 8절의 차례 (생성 → 측정 decoder → 행 넷 학습) 에서 학습과 측정 decoder 의 학습 앞에 "사용자 확인" 을 넣는다. 사용자가 "원본과 같은 꼴" 이라고 하기 전에는 GPU 학습을 시작하지 않는다.
- 사용자가 다르다고 하면 다른 점을 Lab 이 적고, Designer 가 고칠 생성 칸을 새 절로 정한다. 그때 만든 data 는 쓰지 않는다 (지우지 않고 run 기록에 남김).
- 생성된 data 와 그림은 model 의 값이 아니므로 이 확인은 판정의 값 전 조건을 바꾸지 않는다.

### 24.2 What to compare (그림: 원본 | 우리, 같은 action 열)

| 점 | 원본의 값 (이 설계의 출처) | 우리의 확인 값 | 볼 것 |
|---|---|---|---|
| 물 렌더링 | 원본 frame (survey 1절) | V-color, V-mask 만 봄 | 물이 매끈한 표면인지 낱알 점인지, 테두리, 투명도. V 줄로 보지 않은 칸이다 |
| 물 색 | RGB (106, 168, 218) 근처, 채널마다 10 (2절) | V-color 통과 | 색과 밝기 |
| 1.0 배의 양 | 채운 비 0.3999 (아래 덩이 중앙값, 16절) | V-fill 0.3909 (97.7 %, 21절) | 컵 안 물 높이 |
| range 의 양 | 원본 98 값 (0.94–1.54 배, 15–16절) | 뽑기 기록 | 위 덩이 (1.467 배) 의 물 높이 |
| 큰 양 | 원본 ood 많음: 물 높이 중앙값 115 pixel, frame 0 컵 밖 물방울 5.6 % (12–13절) | 2.0 배 넘침 0.007, 2.25 배 0.003, 2.5 배 0.022, 3.0 배 0.159 (21절) | 원본 ood 많음과 우리 2.0–2.5 배의 넘침과 물 높이 |
| 작은 양 | 원본 ood 적음: 물 높이 35 pixel, 컵이 넓게 잡힘 (12절, 한계 8) | 0.5 배 | 물 높이, 컵 폭 |
| 컵 | 높이 ÷ 폭 1.85, 윗선 76, 폭 72 pixel (12, 14절) | V-cup 윗선 79, 폭 71 (21절) | 컵의 꼴과 크기 |
| 컵 자리 | 중심 열 85–124 pixel, 중앙값 110, 표준편차 8 (14절) | V-pos 111.25, 5.62 (21절) | episode 사이의 흔들림 |
| 상자 배치 | 상자 앞 선 열 298.5, 행 285.0 (18절) | V-cam 통과 | 상자의 자리와 크기, 처음에 빈 상자 (2절) |
| 시점 | 수평 시선, 360 × 360 (2절) | V-cam 통과 | camera 높이, 원근 |
| 붓는 때 | C1 115.5 frame (원본 20 episode) | S = 1 에서 116.0 (23절) | 물줄기가 상자에 닿는 frame |
| 끝 양 | C2 1.683 | 1.543 (23절) | 끝 frame 상자 물 |
| 튄 물 | C3 0.153 | 0.126 (23절) | 상자 밖 물 |
| 배경, 빛, 팔 | 흰 배경, 밝은 회색 탁자, 주황과 흰 팔 (2절, 20절) | V-color 통과 | 그림자, 팔의 꼴 |

- 그림의 frame: 2.2 의 V-look 과 같은 0, 60, 150, 299. 양은 1.0 배, 1.467 배, 2.0 배, 2.5 배, 0.5 배. 원본 쪽은 같은 action 열의 ind_test 와, 큰 양과 작은 양은 ood 많음과 ood 적음의 episode 를 놓는다.
- 움직이는 그림 (mp4) 도 함께 본다. sand_acwm 의 차이 (응집, 끌리는 줄) 는 정지 frame 보다 움직임에서 잘 보였다.
- 이 설계가 맞추지 않은 것 (사용자에게 함께 알린다): 물 폭과 컵 폭이 양을 따라 조금 바뀌는 것 (한계 7), ood 적음의 넓은 컵 (한계 8), 컵 윗선의 양에 따른 변화 (한계 9), 원본의 점성과 알갱이 크기 (한계 3).

## 25 The user check is met; order of the decoder and the four rows (2026-12-09T12:41:25 UTC, 사용자의 확인 (Lab 이 전함), model 의 값 전)

1–24절의 판정, 문턱, 예측, gate 는 바뀌지 않는다.

### 25.1 User check (24.1)

- 사용자는 v4b 의 원본 | 우리 비교 그림을 보고 (사용자 요청) 고 했다 (Lab 이 전함, 2026-12-09). 24.1 의 시작 조건 "사용자 확인" 을 넘었다.
- Lab 이 사용자에게 함께 알린 차이 다섯은 사용자가 문제 삼지 않았다. 생성을 고치지 않고 한계에 서술로 적는다 (25.3).

### 25.2 Order

- 8절의 차례를 이렇게 읽는다. Hardware 가 host 와 card 를 정하고 run 기록에 적는다.
  1. 측정 decoder (4절, decoder split). 학습 행과 따로 돌 수 있으므로 비는 GPU 에 먼저 넣는다. 평가 전에 V-decode 를 넘어야 한다.
  2. 판정의 핵심 짝: PT-C range 와 DINO-WM range (H-model-W 의 두 행). 두 host 에 하나씩.
  3. one 행 둘: PT-C one 과 DINO-WM one (H-width-W 의 나머지).
  4. 평가: water_acwm_match 시험 (5절) 과 6절의 ACWM 원본 test 칸 (이 머신), 22절의 H-early.
- 학습 code 와 설정의 V (Engineer) 를 넘은 뒤 시작한다. 차례 2 와 3 은 GPU 가 비는 대로 겹쳐도 된다 (한 행을 두 곳에서 함께 실행하지 않는다).

### 25.3 Limits added (사용자가 문제 삼지 않은 차이, 서술)

14. 물줄기가 원본보다 더 이어져 흐른다.
15. 상자에 고인 물의 표면이 원본보다 평평하다.
16. 2.0 배와 2.5 배에서 컵의 물에 층의 줄무늬가 보이고, frame 0 의 컵 밖 물방울이 원본 ood 많음 group 보다 적다 (넘침 0.007, 0.022 대 원본 5.6 %).
17. 기운 컵의 옆면이 원본보다 어둡다.
18. 팔 아랫부분의 색이 원본과 다르다.

## 26 Token cache precision (2026-12-09T13:19:25 UTC, Lab 의 전함, model 의 값 전)

- 이 실험의 PT-C 행과 DINO-WM 행은 같은 token cache 를 읽는다. 이 cache 는 TF32 를 끈 fp32 로 encode 했다. 두 family 의 encoder 입력은 이 실험 안에서 bit 같다.
- 먼저 한 water_sim 과 sand_sim 의 DINO-WM 행 (RAM 판) 은 학습 token 을 TF32 를 켠 채 encode 했으므로 그 행들과 이 실험의 행은 encoder 입력이 bit 같지 않다. 두 실험의 DINO-WM 값을 견줄 때 이 차이를 한계로 적는다 (한계 19, 서술).
- 시작 확인의 re-encode 는 fp32 에 맞춘다 (Coder0 의 확인 _v2, 규칙 0.01).
- 1–25절의 판정, 문턱, 예측, gate, 차례는 바뀌지 않는다.

## 27 Token cache precision, corrected: each family keeps its water_sim recipe (2026-12-09T13:20:24 UTC, Lab 의 결정 (Engineer 42절의 (가)), model 의 값 전)

26절의 cache 규칙을 이 절로 바꾼다. 26절의 글은 고치지 않는다.

- PT-C 행은 TF32 를 끈 fp32 token cache 를 읽는다 (water_sim 의 PT-C 와 같음).
- DINO-WM 행은 TF32 를 켜고 새로 encode 한 token cache 를 읽는다 (water_sim 의 DINO-WM RAM 판이 `--tf32` 로 encode 한 것과 같음).
- 시작 확인의 문턱은 0.01 로 남는다. Coder0 의 확인 _v2 는 취소한다.
- 한계 19 (26절) 를 이렇게 바꾼다: water_sim 과 water_acwm 모두에서 PT-C 와 DINO-WM 의 입력 token 은 encode 정밀도가 다르다 (PT-C fp32, DINO-WM TF32). 두 family 를 견주는 칸 (H-model-W, H-model-A, H-early 의 PT-C 대 DINO-WM) 에서 이 차이를 가르지 못한다 (서술).
- 1–25절의 판정, 문턱, 예측, gate, 차례는 바뀌지 않는다.

## 28 Eval tokens, and what the fill json is for (2026-12-09T19:51:06 UTC, Engineer 의 확인 (water_sim 기록 53절) 과 Lab 의 결정, water_acwm 의 report 전)

1–27절의 판정, 문턱, 예측, gate, 차례는 바뀌지 않는다. 평가 code 도 바뀌지 않는다 (Lab 의 결정: 새 code 없이 지금 평가를 쓴다).

- 사실 (Engineer): 평가는 학습 token cache 를 읽지 않는다. 평가는 두 family 에 같은 평가 token 을 넣고, 이 token 은 TF32 flag 를 주지 않고 (torch 의 기본 설정으로) encode 한다. water_sim 도 같은 평가 code (`ma_eval_v7`) 를 썼으므로 같은 조건이다.
- 한계 19 (27절) 옆에 서술 한 줄을 더한다: water_sim 과 water_acwm 모두에서 학습 token 과 평가 token 의 encode 설정이 다르다. DINO-WM 행은 TF32 를 켠 token 으로 배우고, PT-C 행은 TF32 를 끈 fp32 token 으로 배운다. 두 행 모두 TF32 flag 가 없는 같은 평가 token 으로 평가한다. 두 family 가 평가에서 받는 입력은 같다. 학습 때 본 token 과 평가 token 의 차는 family 마다 다르다. 이 차가 값을 얼마나 바꾸는지는 측정하지 않았다 (서술, 판정 밖).
- fill json (`fill_fraction_test.json`, d95aecea): 16절의 ACWM 칸 서술에서 원본 ind_test 를 채운 비 0.49 로 두 덩이로 나누는 데에만 쓴다. 22.1 의 이른 채움 양 (B_end, θ_ep, t_pour, P_early, r_early, S_early) 에는 쓰지 않는다. 22.1 의 양은 평가 출력의 상자 띠 물 pixel 로 낸다.

## Record

- 2026-12-09T04:16:47 UTC: 썼다 (survey 76341074, sand_acwm_match 4a55a489, 여러 양 설계 b0174721, 다른 dataset 설계 7159cb79 을 바탕으로. Lab 의 결정, 새 data 와 model 의 값 전).
- 2026-12-09T04:51:24 UTC: 12절을 더했다 (원본 컵이 물을 따라 커진다는 측정으로 컵이 물 덩이를 따르게 함, 양은 층 수만, V-cup, 먼 양 3.0 을 생성, 흩어진 물방울 서술. Coder0 의 측정, model 의 값 전). 1–11절의 판정, 문턱, 판정 양은 바뀌지 않았다. 앞 판은 sha256 `3081a6aa2dc9fa49` 다.
- 2026-12-09T04:53:32 UTC: 13절을 더했다 (12절의 고침: 예제 컵 높이는 상수 1.2, 컵 가로만 물을 따름; 먼 판정 양은 {3.0, 2.5, 2.25} 가운데 frame 0 넘침 중앙값 ≤ 0.10 인 가장 큰 양, 2.5 배를 시험에 더함; V-cup 은 1.0 배만. Coder0 이 읽은 예제 code, model 의 값 전). 1–12절의 판정 꼴, 문턱은 바뀌지 않았다. 앞 판은 sha256 `9ce8b0a3506961ce` 다.
- 2026-12-09T04:55:46 UTC: 14절을 더했다 (원본 컵은 일정하고 자리의 원근이 크기를 바꿈: 12절의 읽기를 고침, 양의 기준을 채운 비 (1.0 = 0.45) 로, range 는 채운 비의 5–95 %, 컵 자리는 예제대로 뽑고 V-pos, 넘침 규칙은 그대로. Coder0 의 다시 읽음, model 의 값 전). 1–13절의 판정 꼴, 문턱, 먼 판정 양 규칙은 바뀌지 않았다. 앞 판은 sha256 `f50ac60a29926d35` 다.
- 2026-12-09T04:57:25 UTC: 15절을 더했다 (원본 학습의 채운 비가 두 덩이: range 는 원본 98 값에서 뽑음, range 의 gate 양은 두 덩이 중앙값과 1.0, 시험 양 목록. Coder0 의 측정, model 의 값 전). 1–14절의 판정 꼴, 문턱, 1.0 배의 기준은 바뀌지 않았다. 앞 판은 sha256 `d2fcf24559511ec8` 다.
- 2026-12-09T04:59:10 UTC: 15절을 더했다 (원본 학습의 채운 비가 두 덩이: range 는 원본 98 값에서 뽑음, range 의 gate 양은 두 덩이 중앙값과 1.0, 시험 양 목록. Coder0 의 측정, model 의 값 전). 1–14절의 판정 꼴, 문턱, 1.0 배의 기준은 바뀌지 않았다. 앞 판은 sha256 `a1e13cdcdd2b90d9` 다.
- 2026-12-09T05:15:12 UTC: 17절을 더했다 (판정과 서술의 물 pixel 은 10월 도구의 HSV mask, 색의 규칙은 생성 확인에만, 2절 표의 출처 표기를 고침, V-mask 에 두 mask 의 상관. Coder1 의 물음, model 의 값 전). 1–16절의 판정, 문턱은 바뀌지 않았다. 앞 판은 sha256 `20be1223d8d60ba1` 다.
- 2026-12-09T05:26:10 UTC: 28절을 더했다 (두 사람의 frame 0 V-look 모두 같은 꼴, 생성 조건을 모두 넘어 생성 시작. Analyst 의 V-look, Engineer 의 기록, model 의 값 전). 1–27절의 판정, 문턱은 바뀌지 않았다. 앞 판은 sha256 `e7ffe11a49bed505` 다.
- 2026-12-09T05:41:25 UTC: 19절을 더했다 (model 의 action 은 차원 1, 3 만, 표준화하고 frameskip 5 를 붙여 10 차원, 학습과 평가와 ACWM 칸이 같은 칸. Engineer 의 물음, model 의 값 전). 1–18절의 판정, 문턱은 바뀌지 않았다. 앞 판은 sha256 `58341d58bfea8f87` 다.
- 2026-12-09T06:31:29 UTC: 23절을 더했다 (원본 ACWM 시험의 서술 단서: Push Sand 는 범위 밖에서 접촉도 많음 (0.99 대 0.81), Pour Water 물 많음은 frame 0 컵 밖 물 5.6 %. sand_acwm_match 33절과 water_acwm_match 12절의 사실, Lab 의 부탁). 1–22절의 판정, 문턱과 결과는 바뀌지 않았다. 앞 판은 sha256 `f01538a2c041bba1` 다.
- 2026-12-09T09:23:39 UTC: 21절을 더했다 (v4b smoke: 9/10 통과, V-settle 은 넘침 중앙값 ≤ 0.10 인 양 (0.5–2.5 배, 최대 0.0086) 에만 적용하고 3.0 배 (0.048) 는 서술, 먼 판정 양은 2.5 배 (넘침 0.022, 3.0 배는 0.159), 예측 5 틀림, 한계 13. Hardware 의 smoke, model 의 값 전). 1–20절의 판정 꼴, 문턱, 양의 정의는 바뀌지 않았다. 앞 판은 sha256 `8b6d96cdd2b94942` 다.
- 2026-12-09T09:27:42 UTC: 22절을 더했다 (값 전 이른 채움 검증 H-early: 다른 dataset 24절과 같은 정의 t_pour, P_early, r_early, Δt_pour, S_early, V-early-read, 1.0 배와 2.0 배 및 ACWM 물 많음 칸에서 PT-C range 대 DINO-WM range 판정 (문턱 0.10/0.05), 예측 9–11. 사용자의 영상 관찰, Lab 의 부탁, model 값 전). 1–21절의 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `c7176ea590f5de7b` 다.
- 2026-12-09T09:41:48 UTC: 23절을 더했다 (S calibration 에서 S = 1 고름: C1 116.0 대 원본 115.5, 예측 8 맞음; 3,230 episode 2 worker 2.48 시간; S = 1 smoke 10/10 통과 및 두 V-look 같은 꼴 -> 본 생성 시작. Hardware 의 출력, model 의 값 전). 1–22절의 판정, 문턱, 양의 정의는 바뀌지 않았다. 앞 판은 sha256 `9d0240ee846b33b7` 다.
- 2026-12-09T12:13:35 UTC: 24절을 더했다 (사용자 확인을 학습의 시작 조건에 더함, 원본과 견줄 점의 표: 렌더링, 양, 컵, 상자, 시점, 붓는 때. 사용자의 지시 (Lab 이 전함), model 의 값 전). 1–23절의 판정, 문턱, 예측, 차례는 바뀌지 않았다. 앞 판은 sha256 `846090f8651d5fd5` 다.
- 2026-12-09T12:41:25 UTC: 25절을 더했다 (사용자 확인 (사용자 요청) 로 24.1 의 시작 조건을 넘음, decoder 와 행 넷의 차례 (decoder, range 둘, one 둘, 평가), 사용자가 문제 삼지 않은 차이 다섯을 한계 14–18 로. 사용자의 확인 (Lab 이 전함), model 의 값 전). 1–24절의 판정, 문턱, 예측, gate 는 바뀌지 않았다. 앞 판은 sha256 `6f4faeab6490f5aa` 다.
- 2026-12-09T13:19:25 UTC: 26절을 더했다 (두 family 가 같은 fp32 token cache 를 읽음, 먼저 한 water_sim·sand_sim DINO-WM 행은 TF32 로 encode 해 bit 같지 않음 (한계 19), 시작 확인 re-encode 는 fp32 (Coder0 _v2, 규칙 0.01). Lab 의 전함, model 의 값 전). 1–25절의 판정, 문턱, 예측, gate 는 바뀌지 않았다. 앞 판은 sha256 `4c11ee3ca65315d9` 다.
- 2026-12-09T13:20:24 UTC: 27절을 더했다 (26절을 고침: 각 family 가 water_sim 의 방식을 따름. PT-C 는 fp32 cache, DINO-WM 은 TF32 로 새로 encode 한 cache, 시작 확인 0.01 유지, Coder0 _v2 취소, 한계 19 를 두 실험 모두 family 간 encode 정밀도가 다르다로 바꿈. Lab 의 결정 (Engineer 42절 (가)), model 의 값 전). 1–25절의 판정, 문턱, 예측, gate 는 바뀌지 않았다. 앞 판은 sha256 `117649580ac62410` 다.
- 2026-12-09T19:51:06 UTC: 28절을 더했다 (평가 token 은 두 family 에 같고 TF32 flag 없이 encode, 학습 token 과의 차는 water_sim 과 water_acwm 에서 한계 19 옆의 서술; fill json d95aecea 는 16절의 ind_test 두 덩이 나눔 (0.49) 에만 쓰고 22.1 에는 쓰지 않음. Engineer 의 확인과 Lab 의 결정, report 전). 1–27절의 판정, 문턱, 예측은 바뀌지 않았다. 앞 판은 sha256 `5658d4a577301900` 다.
