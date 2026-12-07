# PT-C recipe split (R-TF, R-TF-q): result

- 설계: `design.md` (sha256 `83aac9c54ae17e0c`. 판정 규칙은 5절, 11절, 14.2, 15절이고 seed 2 의 평가는 16–18절, seed 0 의 R-TF-q 는 19절이다).
- 값: `runs/ptc_split/report_v4/rs_v4_values.json` (sha256 앞 `e67394df`), `rs_v4_tables.md` (`3bc2d149`). Engineer 의 값 V 는 2026-12-05T22:15:44Z 에 통과했다 (`results/lab/shared/engineer/20261202_ptc_recipe_split.md` 의 "report v4 값 V" 절). Engineer 가 자기 code 로 gate 의 수, seed 값 열여섯, D, N, τ, 16.4 의 값을 다시 냈고 report 와 같았다.
- 이 file 은 2026-12-05T22:20:54 UTC 에 썼다. Analyst 와 Lab 이 판정 표시와 D 의 값을 message 로 먼저 알렸고 Designer 는 그것을 본 뒤에 썼다. Analyst 의 봉인된 읽기 file 은 이 판을 lab-snap 에 넣은 뒤에 연다 (9절). 아래 판정은 설계의 규칙을 report 의 값에 대어 Designer 가 다시 냈다.
- 입력에 관한 결정 (설계 19절): seed 0 의 R-TF-q 는 평가 file 이 다섯 가운데 둘만 있다 (A100 VM 소실 2026-12-04, Colab 을 쓰지 않기로 한 사용자의 결정 2026-12-05). Lab 이 그 두 file 을 report 의 입력에서 뺐다. report 는 이 seed 를 code 의 문구 "R-TF-q 의 file 없음 (끝나지 않음)" 으로 적는다. 이 file 은 이 줄의 첫 문장을 까닭으로 적는다.
- card: seed 0 은 Colab A100, seed 1 은 이 machine 의 RTX 3090 Ti 에서 했다. seed 2 는 Colab L4 에서 학습하고 이 machine 의 RTX 3090 에서 평가했다 (torch 는 둘 다 2.3.0). seed 2 의 평가는 학습과 다른 card 에서 했다. seed 2 의 R-TF-q 평가를 받기 전에 L4 VM 이 없어졌다. Colab 을 쓰지 않기로 한 사용자의 결정 (2026-12-05) 으로 L4 에서 다시 평가하지 않았다.

## 1 Verdicts

u_edge 는 0.10 배 천의 rollout 크기가 실제 크기에서 범위 안 쪽으로 옮겨 간 몫이다 (0 이면 실제 크기, 1 이면 범위의 가장자리). D_loss = u_edge(R-TF) − u_edge(PT-C), D_p = u_edge(R-TF-q) − u_edge(R-TF) 다.

| Hypothesis | 판정 | 읽은 seed | D | 문턱 |
|---|---|---|---|---|
| H-loss: 자기 출력 7 step 의 rollout loss 가 teacher forcing 보다 0.10 배를 덜 당긴다 | 거짓 (세 seed). 반대 방향의 문장이 붙는다: "teacher forcing 이 더 적게 당긴다" | 0, 1, 2 | −0.297, −0.173, −0.177 | N 0.080, τ 0.160 |
| H-p: teacher forcing 에서 (q, p) 입력이 q 만의 입력보다 0.10 배를 덜 당긴다 | 참, seed 하나 (예비) | 1 | 0.203 | N_u 0.051, τ 0.15 |

- H-loss 의 조건 (14.2): D_s < 0.05 인 seed 가 셋이고 D_s ≥ τ 인 seed 가 없다. 반대 방향의 문장은 D_s ≤ −τ 인 seed 가 둘 이상이고 D_s > −0.05 인 seed 가 없을 때 붙는다. 셋 모두 −τ 아래다.
- H-p 에서 읽지 않은 seed:
  - seed 0: R-TF-q s0 평가가 다섯 가운데 둘뿐 (A100 VM 소실 2026-12-04, Colab 을 쓰지 않기로 한 사용자의 결정 2026-12-05).
  - seed 2: R-TF-q 가 다섯 run-checkpoint 모두에서 G2 를 넘지 못했다 (n_G 5 / 0 / 5).
  - 읽는 seed 가 하나라 11절의 규칙 (빌린 N_u) 으로 냈다 (15절 3).
- 문턱까지의 거리 (판정의 수 옆에 적는다):
  - H-loss 의 거짓 (D < 0.05) 은 세 seed 모두 0.22 넘게 떨어져 있다.
  - 반대 방향의 문장 (D ≤ −0.160) 은 seed 0 이 0.137, seed 1 이 0.013, seed 2 가 0.017 만큼 문턱 아래다. τ 는 R-TF 의 seed 값 셋의 벌어짐 (0.120) 에서 나온 수라, 두 seed 에서는 이 문장이 문턱에 가깝다.
  - H-p 의 참은 문턱 (0.15) 보다 0.053 위다.
- 나온 차례의 판정 (14.2 의 "차례대로 남긴다"). 앞의 둘은 report 에 없고 Designer 가 report 의 seed 값으로 계산했다.

| 차례 | H-loss | H-p |
|---|---|---|
| seed 1 하나 (11절, τ 0.15) | 거짓, 반대 방향 (D −0.173) | 참 (D 0.203) |
| seed 0 과 1 (5절, N 0.073, τ 0.15) | 거짓, 반대 방향 (D −0.297, −0.173) | seed 0 을 읽지 않아 seed 1 하나의 판정과 같다 |
| seed 0, 1, 2 (14.2) | 거짓, 반대 방향 | seed 1 하나의 판정과 같다 (seed 2 는 gate) |

## 2 Values

seed 값은 그 seed 의 run-checkpoint 다섯 (epoch 26–30) 의 점 값의 평균이다.

| seed | arm | n_G1 / n_G2 / n_G3 | 0.10 배 u_edge | class | 4.2 배 u_rel | class |
|---|---|---|---|---|---|---|
| 0 | PT-C | 5 / 5 / 5 | 0.263 | kept | 0.068 | kept |
| 0 | R-TF | 5 / 5 / 5 | −0.034 | kept | −0.005 | kept |
| 0 | R-TF-q | 평가 둘뿐, report 에 없음 | – | – | – | – |
| 1 | PT-C | 5 / 5 / 5 | 0.212 | kept | 0.103 | kept |
| 1 | R-TF | 5 / 5 / 5 | 0.039 | kept | −0.061 | kept |
| 1 | R-TF-q | 5 / 5 / 5 | 0.242 | kept | 0.060 | kept |
| 2 | PT-C | 5 / 5 / 5 | 0.263 | kept | 0.105 | kept |
| 2 | R-TF | 5 / 5 / 5 | 0.086 | kept | −0.0001 | kept |
| 2 | R-TF-q | 5 / 0 / 5 | 0.191 | kept | −0.007 | kept |

| seed | D_loss (0.10 배) | D_loss (4.2 배, 서술) | D_p (0.10 배) | D_p (4.2 배, 서술) |
|---|---|---|---|---|
| 0 | −0.297 | −0.072 | – | – |
| 1 | −0.173 | −0.164 | 0.203 | 0.122 |
| 2 | −0.177 | −0.105 | 0.105 (읽지 않음) | −0.007 (읽지 않음) |

- 4.2 배 (서술): H-loss 는 같은 식으로 거짓이다 (N 0.041, τ 0.15). D ≤ −τ 인 seed 는 하나 (seed 1) 라 반대 방향의 문장은 붙지 않는다. H-p 는 seed 1 의 D 0.122 로 "가를 수 없음" 이다.
- 같은 도구로 본 DINO-WM all9-lr 의 0.10 배 class 는 partial 이다 (LC6-patch 의 값 0.456). R-TF-q 는 읽은 seed 에서 kept 다.
- PT-C 의 seed 값 (0.10 배): seed 0 (A100 에서 다시 학습) 0.263, LC6-patch 의 seed 0 (RTX 3090) 0.263, seed 1 0.212, seed 2 0.263.

## 3 Seed 2 on two cards (서술, 설계 16.4)

- GPU 1 (RTX 3090) 과 L4 에서 같은 checkpoint 를 평가한 짝은 열 개다 (PT-C s2 와 R-TF s2 의 epoch 26–30). 짝마다 weights 의 sha256 이 같다.
- 차의 가장 큰 절댓값: 아홉 크기의 e 3.5e-5, E1 6.1e-9, 0.10 배 u_edge 1.5e-4, 4.2 배 u_rel 9.2e-6. G1–G3 를 넘는지는 열 짝 모두 두 card 에서 같다. V-env (문턱 0.01, 0.01, 0.02) 는 통과다.
- D_loss,2 는 GPU 1 에서 −0.1772, L4 에서 −0.1773 이다. 두 값은 같은 칸 (< 0.05) 에 있다. "평가 card 에 따라 칸이 바뀐다" 는 문장은 붙지 않는다.
- c = 1.5e-4 다. D_loss,2 와 D_p,2 는 어느 문턱에서도 c 보다 멀어 "문턱 가까이 (card 의 차 안)" 표시는 없다.
- 이 열 짝에서 평가 card 의 몫은 판정의 문턱 (0.05, 0.15) 의 삼백분의 일보다 작다.

## 4 What the values show

판정이 아닌 서술이다.

1. 같은 network 와 (q, p) 입력에서 teacher forcing (R-TF) 의 0.10 배 u_edge 는 −0.034, 0.039, 0.086 이고 rollout loss (PT-C) 는 0.263, 0.212, 0.263 이다. 세 seed 모두 R-TF 가 0.17 이상 작다. PT-C 가 all9-lr 보다 작은 천을 덜 당긴 것은 자기 출력 7 step 의 loss 덕이 아니다. 그 loss 를 빼자 값이 0 쪽으로 더 갔다.
2. teacher forcing 에서 p 를 빼면 (R-TF-q) seed 1 의 u_edge 가 0.039 에서 0.242 로 커진다. seed 2 도 같은 쪽 (0.086 에서 0.191, D 0.105) 이지만 R-TF-q s2 가 G2 를 하나도 넘지 못해 읽지 않았다.
3. R-TF-q 는 seed 사이에서 고르지 않다. seed 1 은 gate 를 다섯 모두 넘었고 seed 2 는 rollout 한 범위 안 천의 크기 (G2) 에서 다섯 모두 실패했다. seed 2 의 R-TF-q 는 L4 VM 을 옮겨 저장된 state 에서 다시 시작한 run 이다 (Engineer 의 기록). 실패가 seed 의 몫인지 card 와 이음의 몫인지는 가르지 못한다.
4. seed 1 에서 차를 차례로 놓으면 (서술, 한 seed): all9-lr 0.456 (seed 1 과 2 의 값), R-TF-q 0.242, R-TF 0.039, PT-C 0.212 다. q 만 넣고 teacher forcing 으로 학습한 R-TF-q 도 all9-lr 보다 0.21 작다. 이 몫은 이 설계가 가르지 않은 차이 (token 의 표준화, 학습 길이와 lr, batch, precision; 한계 4) 에 있다. p 를 넣으면 0.20 더 작아지고, rollout loss 로 바꾸면 0.17 커진다.
5. R-TF 의 u_edge 는 seed 0 에서 음수 (−0.034) 다. rollout 한 천이 실제보다 조금 작다는 뜻이다. u_edge 가 0 에 가깝다는 것만으로 천의 모양이 실제와 같다고 읽을 수는 없다 (predictor depth 의 영상에서 u_edge 가 낮은 arm 의 작은 천이 실제보다 작아지는 episode 가 있었다). 영상은 6절에 적는다.

Designer 의 읽기 (값에서 나온 판정이 못 된다): 설계 때 Designer 는 rollout loss 가 크기를 지키는 쪽이라고 봤다 (H-loss 참 40 %). 값은 반대였다. PT-C 가 all9-lr 보다 작은 천을 덜 당긴 까닭은 (q, p) 입력과 이 설계가 가르지 않은 recipe 의 차이 쪽에 있고, rollout loss 는 그 몫을 줄였다. H-p 는 한 seed 의 예비 판정이라 "p 입력이 까닭이다" 까지는 말할 수 없다.

## 5 Checks

| Check | 결과 |
|---|---|
| 같은 seed 의 처음 weight 와 batch 차례 (2절) | 통과. seed 마다 config 의 `shared_tensors_sha256` 이 PT-C 와 같다 (Engineer 의 기록) |
| V-token, V-env (seed 0, A100 VM) | 통과 |
| V-token (seed 2 를 학습한 L4 VM 넷) | 넷 모두 통과 (가장 큰 차 0) |
| V-ckpt, V-load (seed 2, 설계 16.2) | 통과. 세 arm 모두 VM 쪽 sha 와 견주는 길로 봤다 (17절) |
| V-env (이 machine, 16.3) | 통과 (3절의 열 짝). R-TF-q s2 는 견줄 L4 file 이 없어 R-TF s2 의 통과로 대신했다 (한계 9) |
| R-TF 가 gate 를 넘는가 | 세 seed 모두 5 / 5 / 5 |

## 6 Videos

이 설계에는 Videos 절이 없다 (사용자의 영상 지시보다 먼저 쓴 설계다). Lab 이 영상을 Coder 에게 맡겼다: 칸은 GT | DINO-WM | PT-C | R-TF | R-TF-q, seed 1 의 epoch 30 이다. Analyst 의 영상 분석이 나오면 설계 목록 (`../README.md`) 의 행에서 링크한다. 4절 5 의 물음 (R-TF 의 0.10 배 천이 실제와 같은 크기와 모양인가) 은 그 frame 에서 본다.

## 7 Predictions

| # | Quantity | 예상 | 결과 |
|---|---|---|---|
| 1 | R-TF 가 gate 를 넘는다 | 85 % | 넘음 (세 seed) |
| 2 | R-TF-q 가 gate 를 넘는다 | 80 % | seed 1 은 넘음, seed 2 는 넘지 못함 (G2 0 / 5), seed 0 은 평가 둘뿐 |
| 3 | H-loss | 참 40 %, 거짓 35 %, 가를 수 없음 25 % | 거짓 (반대 방향) |
| 4 | H-p | 참 25 %, 거짓 40 %, 가를 수 없음 35 % | 참 (seed 하나, 예비) |
| 5 | R-TF-q 의 0.10 배 class 가 partial | 40 % | kept (일어나지 않음) |
| 14.3 | PT-C seed 2 가 다섯 모두 gate 를 넘는다 | 90 % | 넘음 |
| 14.3 | L4 가 V-token 과 V-env 를 넘는다 | 85 % | 넘음 |
| 16.5 | V-env 가 열 개 모두 통과 | 90 % | 통과 |
| 16.5 | 두 card 의 D_loss,2 가 같은 칸 | 85 % | 같은 칸 |

- 두 가설 모두 Designer 가 더 높게 본 쪽과 다른 결과다. H-loss 는 참을 가장 높게 봤는데 반대 방향의 거짓이고, H-p 는 거짓을 가장 높게 봤는데 한 seed 에서 참이다.

## 8 Limits

설계의 한계 1–10 이 남는다. 이 결과에서 무게가 있는 것을 적는다.

1. H-p 는 seed 하나의 예비 판정이다. N_u 는 다른 run (PT-C 와 all9-lr 의 seed 차) 에서 가져온 값이다 (한계 5).
2. 세 seed 는 card 가 모두 다르다. D_s 는 한 card 안의 차이고 N 에는 card 의 몫이 들어 있다 (한계 6, 7).
3. seed 2 는 학습한 card (L4) 와 평가한 card (RTX 3090) 가 다르다. PT-C s2 와 R-TF s2 의 열 짝에서 두 card 의 평가 차는 1.5e-4 아래였다. R-TF-q s2 에는 그 값이 없다 (한계 8, 9).
4. R-TF-q seed 0 의 epoch 26, 27 의 평가 값은 report 에 없다 (한계 10).
5. PT-C 는 이미 본 값 (LC6-patch) 이 한쪽에 있다 (한계 2). 가설과 문턱은 PT-C 와 all9-lr 의 0.10 배 값을 본 뒤에 정했다.
6. all9-lr 과의 차이 가운데 표준화, 학습 길이, lr, batch, precision 은 이 설계가 가르지 않는다 (한계 4). 4절 4 의 0.21 은 그 묶음의 값이고 한 seed 다.
7. u_edge 는 0.10 배 천의 크기 하나를 본다. 모양과 움직임은 영상에서 본다 (6절).
8. Designer 는 Analyst 와 Lab 의 message 로 판정 표시를 먼저 봤다.

## 9 Comparison with the Analyst's sealed reading (2026-12-05T22:22:56 UTC)

1–8절을 lab-snap 에 넣은 뒤 (`b63d22ee`, sha256 `fb700498781fe28b`) Analyst 의 봉인된 읽기를 열었다: `results/lab/analysis/ptc_recipe_split/ptc_analyst_reading_v8_20261205T221708Z.json` (sha256 앞 `12e14f7f`, script `ptc_analyst_read_v8.py` `7c45c874`, 설계 18절의 판 `4b2c3705` 를 따름).

| 칸 | Designer (1–3절) | Analyst 의 읽기 |
|---|---|---|
| H-loss (0.10 배) | 거짓 (세 seed), 반대 방향의 문장 | 같다 |
| H-loss 의 D, N, τ | −0.297, −0.173, −0.177; 0.080; 0.160 | 같다 |
| H-p (0.10 배) | 참, seed 하나 (예비), 읽은 seed 1 | 같다 |
| H-p 의 D, N_u, τ | 0.203; 0.051; 0.15 | 같다 |
| H-p 에서 읽지 않은 seed | seed 0 (평가 둘뿐), seed 2 (R-TF-q 의 gate) | 같다. seed 0 의 까닭은 "R-TF-q 평가 둘뿐 (Colab 을 멈춤)" 으로 적혀 있다 |
| 4.2 배 (서술) | H-loss 거짓, H-p 가를 수 없음 | 같다 |
| gate 의 수와 seed 값 (2절) | 2절의 표 | 모든 자리가 report 와 같다 |
| seed 2 의 두 card (3절) | 열 짝, V-env 통과, c 1.5e-4, D_loss,2 같은 칸, 표시 없음 | 같다 (Analyst 가 따로 낸 V-env 도 열 짝 통과) |
| card 와 까닭의 문장 (16.5) | 머리말의 두 문장 | 판정 넷 모두에 같은 두 문장이 붙어 있다 |
| 예측 | 7절 | 같다 |

- 다른 칸은 없다. Analyst 의 script 는 설계 19절 앞의 판을 따랐고, 19절이 적은 것 (seed 0 의 R-TF-q 를 읽지 않는 실제 까닭) 은 그 읽기에 이미 있다.
- report 는 seed 0 의 까닭을 code 의 문구로 적는다 (머리말). 이 file 과 Analyst 의 읽기는 실제 까닭으로 적었다.
- 1절의 "나온 차례의 판정" 가운데 앞의 둘과 "문턱까지의 거리" 는 report 와 Analyst 의 읽기에 없는 계산이다. Analyst 가 report 의 seed 값으로 다시 계산해 맞다고 알렸다 (message, 2026-12-05).

## 10 Does this result decide S4? (2026-12-06T16:55:48Z UTC)

Lab 의 물음 (2026-12-06, 목록 6, Paper 세션이 주장 고리에서 짚은 곳): S4 "PT-C 가 작은 천을 DINO-WM 보다 덜 끌어온다" 를 판정으로 올릴 수 있는가, 이 설계가 이미 답하는가. 1–9 절은 바뀌지 않는다.

### 10.1 Answer: no

- 이 설계의 물음은 PT-C 와 all9-lr 의 차가 어디서 오는가였다. 차 자체는 판정의 대상이 아니었다. 설계 머리말이 적었듯이 0.10 배 값 (PT-C 0.237, all9-lr 0.456) 은 LC6-patch 에서 서술이었고, 이 설계의 가설과 문턱은 그 값을 본 뒤에 정했다.
- LC6-patch 의 result 4절 3 도 "PT-C 와 all9-lr 은 recipe (자기 출력 7 step, anchor 넷, batch 8 대 teacher forcing) 가 달라 판정에 쓰지 않는다" 고 적었다.
- 두 쪽의 값은 이제 모두 열렸다. 지금 문턱을 정해 이 값으로 판정을 내면 값을 본 뒤에 세운 규칙이 된다. 이 file 은 그렇게 하지 않는다.

### 10.2 What can be written as description

- 같은 도구 (함께 쓰는 decoder, step 4–12) 의 0.10 배 u_edge: PT-C 의 seed 값 0.263, 0.212, 0.263 (세 seed, 2절), DINO-WM all9-lr 0.456 (seed 1, 2 의 run-checkpoint 열 개, LC6-patch). 세 PT-C seed 가 모두 all9-lr 보다 0.19 이상 작다. 4.2 배 u_rel 은 두 행 모두 kept 다.
- 이 서술에는 4절 4 를 함께 적어야 한다: q 만 넣고 teacher forcing 으로 학습한 R-TF-q (seed 1) 도 0.242 로 all9-lr 보다 0.21 작다. 차의 큰 몫은 이 설계가 가르지 않은 묶음 (token 의 표준화, 학습 길이와 lr, batch, precision) 에 있다 (한 seed). rollout loss 는 당김을 늘렸다 (H-loss 거짓, 반대 방향).
- 이 때문에 S4 를 "PT-C 의 꼴 (p 입력이나 rollout loss) 이 DINO-WM 보다 덜 당긴다" 로 쓰면 이 결과와 맞지 않는다. 쓸 수 있는 문장은 "PT-C 의 recipe 로 학습한 model 이 DINO-WM all9-lr 보다 0.10 배 천을 덜 당겼다 (서술, 세 seed 대 두 seed)" 다.

### 10.3 How S4 could become a verdict (Designer 의 권고)

- (가) cloth mid4 설계 (`../20261206_cloth_mid4_ptc/design.md`) 의 H-mid4 는 같은 꼴의 물음 (같은 크기 종류로 학습한 PT-C 대 DINO-WM, 범위 밖 크기의 rollout 당김) 을 값 전 규칙으로 묻는다. 학습 크기가 넷이라 조건은 다르지만, 값 전 규칙으로 판정이 나올 수 있는 자리는 지금 이 설계 하나다. 새 비용이 없고 사용자의 요청 ("학습에 사용하는 천 크기 종류를 줄여보자는 거야") 과 같은 축이다.
- (나) 아홉 크기 조건에서 판정을 원하면 값을 보지 않은 새 run 이 필요하다: PT-C 와 all9-lr 의 새 seed (예: seed 3) 를 같은 card 종류에서 학습하고, 문턱을 학습 전에 정한다. GPU 의 비용이 크고 한 seed 씩이다.
- (다) 꼴의 몫을 판정하려면 recipe 를 맞춘 비교가 필요하다: DINO-WM 의 ViT predictor 를 PT-C 의 recipe (표준화, 61,170 step, lr 5e-5, batch 8, fp32) 로 학습한 행. 4절 4 의 0.21 이 recipe 의 몫인지 이 행이 가른다.
- Designer 는 (가) 를 권한다. 논문의 S4 는 mid4 의 판정이 나올 때까지 10.2 의 서술 문장으로 쓴다. (다) 는 S4 를 꼴의 주장으로 쓰고 싶을 때만 필요하다. 정하는 것은 Lab 이다.
