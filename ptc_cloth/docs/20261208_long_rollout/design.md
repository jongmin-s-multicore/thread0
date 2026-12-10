# Long rollouts on new cloth data: does PT-C's size retention on mid4 last to 25 and 50 steps?

- 부탁: Lab 의 message (2026-12-08). Paper 가 사용자의 말 (사용자 요청), (사용자 요청) 와 함께 낸 시험이다 (Lab 이 전한 말. Designer 는 transcript 를 열지 않았다).
- 이 설계는 2026-12-08T12:08:20 UTC 에 썼다. 새 data 와 새 rollout 의 값은 없다. 새 학습은 없다 (mid4 의 저장 checkpoint).
- 마감 (2026-12-09T02:00Z) 의 1–3 순위 (H-pview, R1 과 R1b, F2a 와 F1) 를 밀어내지 않는다. 마감 안에 끝나지 않으면 그 사실을 적고, 끝난 뒤에 result 를 쓴다.
- 말하는 범위: cloth_sim mid4 (학습 크기 0.60–1.60 배) 의 저장 model 과 새로 만든 긴 평가 episode 까지다.

## 0 Exposure

- 이 설계는 mid4, mid4 후속 (`../20261207_cloth_mid4_followup/result.md`), 기전 설계의 CPU 행 (`../20261208_ptc_mechanism/result.md` 1절) 의 값을 모두 본 뒤에 썼다. 4.2 배에서 PT-C 가 DINO-WM 보다 천 크기를 덜 범위 쪽으로 옮긴다는 판정 (step 4–12, 9 step) 을 안다.
- 긴 step 의 값은 아무도 보지 않았다.

## 1 Question and hypothesis

- 물음: 지금의 9 step (model step 4–12) 에서 본 차 (PT-C 가 큰 천의 크기를 DINO-WM 보다 덜 옮김) 가 25 step 과 50 step 에서도 남는가, 사라지는가, 뒤집히는가.
- H-long: 4.2 배에서 PT-C 와 DINO-WM 의 u 의 차가 50 step (k = 26–50) 에서도 "PT-C 가 덜 옮긴다" 로 남는다.
- 판정 꼴: "참 / 거짓 / 가르지 못함". 참은 "남는다" 다. 거짓은 둘로 적는다 ("사라진다", "뒤집힌다").

## 2 New evaluation data (FleX)

- 생성: 지금의 cloth_sim 평가 set 과 같은 생성 설정 (simulator, 천의 물성, camera, action 을 내는 법, 해상도) 에서 episode 길이만 늘린다. 원본 frame 276 이상 (model frame 55 이상, frameskip 5). action 을 내는 법에서 길이에 따라 바뀌는 칸 (예: 끝 frame 의 수) 이 있으면 Coder 가 값 전에 알리고, 그 칸만 길이에 맞춘다.
- 크기: 0.10, 0.26, 0.40, 0.60, 1.00, 1.60, 2.00, 2.48, 4.2 배. 0.60 과 1.60 배는 mid4 의 끝 크기라 d 를 내는 데 필요하다 (Lab 의 목록에 더함).
- episode 수 N (값 전, 시간으로만 정함): Hardware 와 Coder 의 생성 bench 로 크기 아홉 × N 의 생성과 encode 와 평가가 2026-12-09T00:00Z 안에 끝나는 가장 큰 N 을 {50, 30, 20} 에서 고른다. 20 도 들어가지 않으면 우선 크기 넷 (1.00, 1.60, 4.2, 0.10 배) 을 N = 20 으로 만들고, 나머지 크기는 마감 뒤에 생성한다. 고른 N 과 크기를 run 기록에 적는다.
- 새 set 이다: FleX 는 같은 seed 로도 frame 8 부터 달라진다 (`flex-generation-not-reproducible`). 지금의 평가 set 의 episode 와 견주지 않고 새 set 으로 다룬다. 생성 seed 는 지금의 평가 set 과 겹치지 않게 Coder 가 정한다.
- encode 와 측정: 지금과 같은 DINOv2 token 길 (LC6-patch 의 평가 token 과 같은 함수), 같은 mid4 표준화, 같은 천 mask (`eval_acwm_phys_quant.measure`).
- 임시판 (서술, 필요할 때만): 지금의 episode 를 action 0 으로 늘린 판은 만들지 않는다. 새 data 가 마감 안에 하나도 나오지 않을 때만 Lab 이 정한다.

## 3 Rows and rollouts

| 행 | checkpoint | 시작 |
|---|---|---|
| C (PT-C mid4) | seed 0, 1, 2 의 61,170 step | 실제 frame 0–3 의 (q, p) |
| B (DINO-WM mid4) | seed 1, 2, 3 의 epoch 15 | 실제 frame 3 |
| M (DINO-WM, C 의 학습 길) | seed 0, 1, 2 의 61,170 step | 실제 frame 3 |
| R1 (서술) | seed 0, 기전 설계 27절의 gate 를 넘었을 때만 | 실제 frame 0–3 |
| copy (서술) | – | frame 3 을 바꾸지 않음 |

- rollout: 자기 출력으로 50 step (model frame 4–53). k = 1 … 50 은 frame 3 + k 다. 지금의 9 step 은 k = 1–9 다.
- 측정 도구: mid4 후속의 decoder 쌍 (D_(n mod 2)) 으로 예측 token 을 그려 천 pixel 을 센다. Enc-Dec 은 실제 frame 의 token 을 같은 decoder 로 그린 값이다.
- 평가 card: 기전 설계 56절대로 RTX 3090 Ti 나 RTX 3090. card 는 run 기록에만.

## 4 Quantities

- step 마다: P_roll(k) = Σ_episode px_roll(k) ÷ Σ_episode px_EncDec(k). R_s(k) = Σ_episode px_Real(k).
- g(k) = 범위 쪽으로 옮긴 log 크기 (작은 쪽 ln P_roll(k), 큰 쪽 −ln P_roll(k)).
- d(k) = \|ln(R_s(k) ÷ R_edge(k))\| (R_edge 는 0.60 배나 1.60 배 set 의 같은 k 의 합). 천이 오래 움직이면 보이는 넓이가 바뀌므로 d 를 k 마다 낸다.
- u(k) = g(k) ÷ d(k). 곡선 u(k), k = 1–50 을 행마다 그린다.
- 창: W1 = k 1–9 (지금의 9 step), W2 = k 10–25, W3 = k 26–50. 창의 u 는 창 안의 g 의 합 ÷ d 의 합 (step 마다의 비를 평균하지 않는다).
- 행의 값: seed 의 평균 (C, B, M 은 세 seed). 구간: episode bootstrap (`default_rng(0)`, 10,000 번, 95 %, 크기마다 같은 뽑기를 모든 행과 seed 에, 범위 밖 set 을 먼저 뽑고 끝 크기 set 을 다음에).
- 견줌: D_W = u_B(W) − u_C(W). 양수면 PT-C 가 덜 옮긴다.

## 5 Checks and gates

| Check | 통과 | 넘지 못하면 |
|---|---|---|
| V-read-long | set 마다, 창마다 Σ px_EncDec ÷ Σ px_Real 이 0.90–1.10 (decoder 가 긴 episode 의 늦은 frame 을 그리는지) | 그 set 의 그 창은 "읽지 않음 (V-read)" |
| V-real | 창마다 Real 의 천 pixel 이 6 이상인 frame 이 그 set 의 frame 의 90 % 이상 (천이 화면을 떠나거나 접혀 사라지지 않음) | 그 set 의 그 창은 "읽지 않음 (V-real)" |
| G-long (행마다, 창마다) | 범위 안 1.00 배에서 e(W) = \|ln(Σ px_roll ÷ Σ px_EncDec)\| ≤ 0.20 이고, 그 창의 E1 은 서술 | 그 행의 그 창의 범위 밖 값은 "읽지 않음 (범위 안 gate, W)" |
| V-cont | W1 의 u_C, u_B (새 data, 4.2 배) 를 mid4 후속의 같은 양 (지금 data) 과 나란히 적는다. 차가 0.10 을 넘으면 "새 data 의 W1 이 지금 data 와 다르다" 를 붙인다 | 서술 (판정을 막지 않음) |
| V-gen | 새 data 의 첫 13 model frame 의 Real 천 pixel 의 크기마다 평균이 지금의 평가 set 의 같은 크기와 10 % 안 (생성 설정이 같다) | Lab 에 알리고, 판정 문장에 "생성 설정의 차" 를 붙인다 |

- G-long 의 문턱 0.20 은 LeHami cloth measure 3절의 끝 크기 문턱과 같은 크기다. 9 step 의 gate (0.10) 보다 넓게 두는 까닭: 50 step 의 자기 출력은 범위 안에서도 오차가 쌓인다. 이 문턱은 값 전에 정했다.

## 6 Verdict (4.2 배, W3 가 판정, W2 는 둘째)

| 표시 (창 W) | 조건 |
|---|---|
| C 가 덜 옮긴다 | D_W ≥ 0.10, 아래 끝 > 0, C 의 세 seed 값이 모두 B 의 세 seed 값보다 작다 |
| 다르지 않다 | \|D_W\| < 0.05, 구간이 −0.10 … +0.10 안 |
| C 가 더 옮긴다 | D_W ≤ −0.10, 위 끝 < 0, C 의 세 seed 값이 모두 B 의 세 seed 값보다 크다 |
| 가르지 못함 | 그 밖 |

| H-long | 조건 |
|---|---|
| 참 ("남는다") | W3 가 "C 가 덜 옮긴다" |
| 거짓 ("사라진다") | W3 가 "다르지 않다" |
| 거짓 ("뒤집힌다") | W3 가 "C 가 더 옮긴다" |
| 가르지 못함 | 그 밖, 또는 W3 를 읽지 않음 (V-read, V-real, G-long) |

- W2 의 표시를 판정 문장에 함께 적는다 ("25 step 까지는 <표시>").
- W1 이 "C 가 덜 옮긴다" 가 아니면 (새 data 에서 지금의 차가 다시 나오지 않으면) 판정 문장에 "새 data 의 9 step 에서 차가 다시 나오지 않았다" 를 붙인다.
- 서술: M 대 C (같은 꼴의 표), u(k) 곡선의 모양 (차가 언제 커지고 줄어드는지), 0.10, 0.26, 0.40 배 (작은 쪽), 2.00, 2.48 배, R1, copy 의 u(k).
- 문장: "mid4 의 4.2 배 천에서, PT-C 가 DINO-WM 보다 천 크기를 덜 옮기는 차는 50 step 까지 <남는다 / 사라진다 / 뒤집힌다> (새 cloth_sim 평가 data, N episode, 저장 checkpoint 세 seed 씩)".

## 7 Videos

- 4.2 배, 1.00 배, 0.10 배의 row 0–1 에서 GT | B | C | M 의 rollout 판 (k = 1–50, 매 step). label 영문. 영상 법은 mid4 후속과 같다.
- Analyst 가 볼 것: 천이 언제부터 범위 쪽으로 작아지는지, 50 step 에서 천의 모양이 남는지 (조각나거나 번지는지), 두 model 이 갈리는 step.

## 8 Cost and order

- 생성: FleX 의 episode 하나가 지금 길이 (원본 65 frame) 의 4–5 배다. 시간은 Hardware 와 Coder 의 bench 로 정한다 (2절의 N 규칙).
- encode: 크기 아홉 × N × 55 frame. RTX 3090 에서 N = 50 이면 수십 분.
- rollout 평가: 행 아홉 (C, B, M 세 seed 씩) × 크기 아홉 × N × 50 step 과 decoder. GPU 에서 행마다 수 분.
- 차례: 1–3 순위가 GPU 와 CPU 를 쓰지 않는 자리에서 돌린다. 생성은 FleX 가 쓰는 GPU 의 빈 자리 (remote host 포함, 같은 생성 code 와 설정이면 host 는 run 기록에만).
- 0 CU.

## 9 Predictions (Designer, 0절을 본 뒤, Analyst 가 기록한다)

| # | Quantity | 예상 |
|---|---|---|
| 1 | 마감 안에 4.2 배의 W3 를 읽는다 | 40 % |
| 2 | 새 data 의 W1 이 "C 가 덜 옮긴다" | 65 % |
| 3 | H-long 참 ("남는다") | 35 % |
| 4 | H-long "사라진다" | 30 % |
| 5 | B 와 C 가 모두 1.00 배의 W3 에서 G-long 을 넘는다 | 45 % |

- 까닭: 9 step 의 차는 one step 에는 없고 rollout 에서 생겼다 (mid4 후속). step 이 길어지면 두 model 이 모두 학습 범위 쪽으로 더 옮겨 끝 크기 근처에서 만날 수 있다. 범위 안에서도 50 step 의 자기 출력은 오차가 쌓여 gate 를 넘지 못할 수 있다.

## 10 Limits

1. 새 data 는 지금의 평가 set 과 episode 가 다르다 (FleX 의 재현성). W1 의 견줌은 서술이다.
2. 50 step 의 천은 action 으로 많이 움직여, 보이는 넓이가 크기 말고도 바뀐다. d(k) 를 step 마다 내어 줄인다.
3. decoder 쌍은 13 frame episode 의 frame 으로 학습했다. 늦은 frame 의 자세를 그리는지는 V-read-long 이 본다.
4. N 은 마감으로 정한다 (2절). N = 20 이면 구간이 넓다.
5. G-long 의 문턱 0.20 은 9 step 의 문턱보다 넓다.

## 11 Requests

- Coder: 생성 설정에서 길이만 바꾼 생성 code (지금의 생성 code 를 고치지 않는 새 판), encode, 50 step rollout 평가 (mid4 후속의 평가 code 를 부름), 4–6절의 양과 표, 5절의 확인, 영상. 값 전에 알릴 것: action 을 내는 법의 길이 칸, 생성 seed, 생성 bench.
- Hardware: 생성 bench 와 2절의 N, 생성과 평가의 자리 (1–3 순위를 밀어내지 않음).
- Engineer: 기준에 이 설계, 5절의 확인.
- Analyst: 예측 1–5 의 기록, 봉인 script 에 4–6절.

## 12 Answers to the Engineer before the values (2026-12-08T12:13:46 UTC, Engineer 의 물음 넷, 새 값 전)

1–11절의 판정, 문턱, 예측은 바뀌지 않는다.

1. 6절의 "C 의 세 seed 값이 모두 B 의 세 seed 값보다 작다" 는 max u_C < min u_B (아홉 쌍 모두) 다. 같은 번호끼리의 세 쌍이 아니다 (mid4 후속과 같은 읽기). "더 옮긴다" 는 min u_C > max u_B.
2. G-long 은 seed 마다 본다. 넘지 못한 seed 는 그 창에서 빼고, 남은 seed 의 평균으로 행의 값을 낸다. C 와 B 는 둘 이상 남아야 그 창을 읽는다 (기전 설계 53절과 같은 법). 하나 이하면 그 행의 그 창은 "읽지 않음 (범위 안 gate, W)" 이다. seed 가 빠지면 6절의 세 seed 조건은 남은 seed 로 쓰고, 판정 문장에 빠진 seed 를 적는다.
3. 끝 크기 (1.60 배) 의 set 이 그 창에서 V-read-long 이나 V-real 을 넘지 못하면 d 를 낼 수 없어 4.2 배의 그 창도 "읽지 않음 (끝 크기)" 이다.
4. 크기 넷만 만들어 0.60 배가 없으면 작은 쪽의 d 를 낼 수 없다. 0.10 배는 서술이라 판정에 닿지 않는다. 그때 0.10 배는 g(k) 만 적는다.

## 13 Long actions, seeds, and unstable episodes (2026-12-08T12:20:07 UTC, Coder 의 알림, 새 data 의 값 전)

1–12절의 판정, 문턱, 예측은 바뀌지 않는다. 2절의 "action 을 내는 법에서 길이에 따라 바뀌는 칸" 을 정한다.

- 사실 (Coder): `repro/cloth_sim/actions.py` 의 N_STEPS = 64 가 고정이고, noise 와 drift 의 통계는 64 step 의 ACWM Cloth Move metadata (2,000 episode) 에서 맞춘 값이다.
- (가) drift: 64 step 마다 같은 법으로 새로 뽑는다. 다음 64 step 은 앞 구간의 끝 자리와 속도를 시작 값으로 한다 (자리가 튀지 않게). 까닭: 맞춘 통계는 64 step 구간의 통계라, 구간마다 새로 뽑으면 구간 하나하나가 학습 data 의 action 과 같은 분포다. 한 drift 를 275 step 으로 늘리면 작업 공간 끝에 더 자주 닿는다.
- (나) 작업 공간과 sphere 규칙의 clip: 문턱을 두지 않는다. episode 마다 clip 된 step 의 비율을 적고, 크기마다 그 비율의 중앙값을 run 기록과 result 의 서술에 적는다.
- (다) 불안정 episode (NaN, 늘어남, 공 안, 장면 밖): 4.2 배 생성과 같이 다시 뽑지 않고 빼며, 빠진 수를 크기마다 적는다. 한 크기에서 빠진 episode 가 N 의 30 % 를 넘으면 그 크기는 "읽지 않음 (생성)" 이고, 4.2 배나 끝 크기 (1.60 배) 가 그렇다면 판정은 "가르지 못함 (생성)" 이다.
- 생성 seed: 90,000,000 + (크기 번호 × 100,000) + episode 번호. 쓰인 띠와 겹치지 않는지 4.2 배 생성의 seed 확인과 같은 법으로 본다. 받는다.
- 시간 (Coder 의 어림, bench 전): 276 frame 의 episode 하나에 RTX 3060 에서 약 50 초. 크기 아홉 × N 이 N = 50 이면 host 하나에 약 6.3 시간, N = 20 이면 약 2.5 시간이다. 2절의 N 규칙 (00:00Z 안) 은 바뀌지 않는다. 실제 bench (크기 0.10, 4.2 배의 episode 다섯씩) 로 정한다.
- V-gen (5절) 에 더한다: 첫 64 step 의 action 의 통계 (step 마다의 크기의 평균과 표준편차) 가 지금 평가 set 의 같은 크기와 10 % 안.

## 14 The constant drift over 275 steps (2026-12-08T12:30:33 UTC, Coder 와 Engineer 의 알림, 새 data 의 값 전)

1–13절의 판정, 문턱은 바뀌지 않는다. 13절 (가) 를 이 절로 바꿔 읽는다.

- 사실 (Coder, Engineer): `actions.py` 의 drift 는 뽑는 값과 달리 상수 MU 다 (두 공이 sphere 쪽으로 step 마다 x −4.8e-4, z ±1e-4). 뽑는 값은 AR(1) noise 하나다. Coder 의 code 는 AR 상태와 자리를 다음 구간으로 넘기고, 64 step 마다 noise 만 같은 법으로 뽑는다. 첫 64 step 은 지금 생성 code 와 bit 같다 (300 seed). 13절 (가) 의 "drift 를 새로 뽑는다" 는 이 꼴로 읽는다 (Designer 가 drift 를 뽑는 값으로 잘못 읽었다).
- 결과: 275 step 동안 공이 64 step 때의 약 4.3 배를 간다. 늦은 step 에는 작업 공간의 clip 과 sphere 의 미끄러짐이 많아, 학습 data 에 없는 움직임이 들어간다.
- 정함 (마감 때문에 생성을 바꾸지 않는다): 생성은 Coder 의 code 대로 한다. drift 가 상수라 "64 step 마다 다시 뽑는" 길은 없다. MU 의 부호를 바꾸거나 0 으로 두는 길은 공이 sphere 에서 멀어지는 움직임을 넣어, 그것도 학습 data 에 없는 움직임이다. 학습 data 의 법을 바꾸지 않는 판을 쓰고 한계로 적는다.
  - 창마다 (W1, W2, W3) 크기마다 clip 된 step 의 비율의 중앙값을 적는다.
  - W3 에서 4.2 배나 1.60 배 set 의 그 중앙값이 0.50 을 넘으면, H-long 의 판정 문장에 "50 step 의 뒤쪽은 작업 공간의 끝에 닿은 움직임이 많다 (clip 비율 <값>)" 를 붙인다. 판정은 낸다.
  - 범위 안 1.00 배의 G-long 이 W3 에서 넘지 못하면 그 창은 5절대로 읽지 않는다.
- 한계에 더한다: 6. 늦은 step 의 action 은 학습 data 의 움직임과 다르다 (상수 drift 가 쌓임). W2, W3 의 차는 크기의 범위 밖과 움직임의 범위 밖이 섞인 값이다.

## 15 d(k) by episode means, V-gen readings, N = 20 (2026-12-08T12:43:56 UTC, Engineer, Coder0, Coder2 의 물음, Lab 의 결정, 새 data 의 값 전)

1–14절의 판정, 문턱은 바뀌지 않는다.

- d(k) (4절을 바꿔 읽음): R_s(k) 는 episode 의 평균 (Σ px_Real(k) ÷ N_s) 으로 낸다. 13 (다) 로 크기마다 episode 수가 달라지면 합의 비에 ln(N_edge ÷ N_s) 가 섞이기 때문이다 (mid4 의 d 도 episode 평균). bootstrap 에서는 뽑은 무게의 합으로 나눈다. P_roll(k) 는 한 set 안의 비라 바뀌지 않는다. Coder0 가 `lr_eval_v2` 를 낸다.
- V-gen 의 action (13절, Coder0 의 읽기를 받는다): step 3–63 의 \|a_t\| (raw 여섯 차원) 의 episode 평균과 표준편차를 낸다. step 마다의 상대 차를 step 에 걸쳐 평균해 평균과 표준편차가 각각 10 % 안이면 통과다. step 마다의 가장 큰 차는 적기만 한다.
- V-gen 의 px (5절): N = 20 이면 평균의 표본 오차만 8 % 안팎이라 (지금 set 의 0.10 배는 episode 사이의 CV 0.36), 10 % 를 넘지 못한 크기가 있으면 판정 문장에 "생성 설정의 차" 를 붙이는 규칙은 바뀌지 않는다. 그 문장 옆에 그 크기의 표본 오차 (지금 set 의 CV ÷ √N) 를 함께 적는다.
- N 과 자리 (Lab 의 결정): N = 20 (2절의 규칙: 3090 의 bench 35.9 초/episode 로 N = 30 은 00:00Z 를 넘을 위험). 생성은 host0 의 RTX 3060 에서 한다. 생성에 쓴 ffmpeg 의 판 (정적 v4.2.2) 을 V-gen 의 기록에 적고, 지금 set 을 만든 판과 다르면 그것도 적는다.

## 16 Evaluation on any free GPU during the deadline (2026-12-08T12:57:36 UTC, 사용자의 말 (Lab 이 전함), Lab 의 결정, 새 값 전)

앞 절의 판정, 문턱은 바뀌지 않는다. 사용자의 말: (사용자 요청).

- 마감 (2026-12-09T02:00Z) 동안 평가와 학습을 같은 card 종류에서 하라는 줄 (3절의 평가 card) 을 쓰지 않는다. 평가는 비는 GPU (RTX 3090 Ti, RTX 3090, RTX 3060) 에서 한다. card 는 run 기록에만 적는다.
- code, decoder 쌍 (나 측정 도구), episode, checkpoint 가 같은지의 확인은 바뀌지 않는다.
- 한계에 더한다: 같은 견줌 안의 두 행이 다른 card 에서 평가될 수 있다. card 사이의 차는 token 의 상대 1e-3 안팎으로 표시의 문턱보다 훨씬 작다고 보지만, 이 시험 안에서 확인하지 않았다.

## 17 R1 seeds 1 and 2 in the long rollout (2026-12-09T01:49:36 UTC, Lab 의 부탁, R1 seed 1, 2 의 긴 rollout 값 전)

1–16절의 판정 (H-long), 문턱, 예측은 바뀌지 않는다. 3절의 R1 행 ("seed 0, 서술") 에 seed 1, 2 를 더하는 규칙이다. R1 은 이 설계에서 서술 행으로 남는다.

### 17.0 Exposure

- Designer 는 이 절을 쓰기 전에 R1 seed 0 의 긴 rollout 값 (result 4–5절: G-long 0.062, 0.226, 0.131, 1.00 배 b, 창별 u), C, B, M 의 긴 rollout 값과 H-long 의 판정 (result 1–2절), 기전 설계의 R1 seed 0 값 (기전 result 8, 11, 15절) 을 보았다.
- R1 seed 1, 2 의 값 (긴 rollout, 기전의 9 step, gate, 눈 셈) 은 보지 않았다. 기전 쪽의 marker file 이 있다는 것 (평가와 눈 셈이 끝남) 만 보았다.

### 17.1 Rows and inputs

- R1 seed 0, 1, 2 의 61,170 step checkpoint (기전 설계 27, 60절). 시작은 실제 frame 0–3 의 (q, p), 자기 출력 50 step, mid4 후속의 decoder 쌍, 새 cloth_sim 평가 data (N = 20, 15절) 로 seed 0 과 같다. 평가 code 는 R1 seed 0 의 것과 같은 code 이고, Engineer 가 끝 확인과 함께 code, decoder 쌍, episode 가 seed 0 과 같은지 본다. card 는 run 기록에만 적는다 (16절).
- 넣는 조건 (seed 마다): 그 seed 가 기전 설계 60절의 gate (mid4 6.1 의 G1–G3 와 32–33절의 V-frame 두 눈 셈, 다섯 가운데 넷) 를 넘었을 때만 넣는다. 넘지 못한 seed 는 "읽지 않음 (기전 gate)" 이다.
- 마감: 그 seed 의 긴 rollout 평가 file 과 Engineer 의 끝 확인이 2026-12-09T04:00Z 안에 있어야 마감의 보고에 넣는다. 넘긴 seed 는 "마감 뒤" 로 적고 읽지 않는다. 끝난 뒤에 같은 규칙으로 result 의 새 절을 쓴다.

### 17.2 Quantities (4절과 같음)

- seed 마다, 창마다 (W1, W2, W3): 4절의 u(W) (창 안 g 의 합 ÷ d 의 합, 15절의 d 규칙), 크기 4.2 배 (중심), 2.48, 2.00 배와 작은 쪽 (0.10, 0.26, 0.40 배).
- 범위 안 치우침: 1.00 배에서 창마다 b(W) = ln(Σ px_roll ÷ Σ px_EncDec) (result 4절과 같은 양, 부호 있음). G-long 의 e(W) 는 그 절댓값이다.
- G-long 은 seed 마다, 창마다 본다 (12절의 2). 넘지 못한 seed 는 그 창에서 뺀다.
- R1 행의 창 값: 남은 seed 의 평균.
  - 남은 seed 가 셋이면 "(세 seed)", 둘이면 "(두 seed, seed k 는 <G-long / 기전 gate / 마감 뒤>)".
  - 하나면 그 seed 의 값만 적고 "(seed 하나)" 를 붙인다. 구간과 표시는 내지 않는다.
- 구간: 4절의 episode bootstrap (`default_rng(0)`, 10,000 번, 95 %) 을 C, B, M 과 같은 뽑기로 쓴다.

### 17.3 Narrative marks (판정 밖)

- 둘 이상의 seed 가 남은 창에서, R1 대 C 를 6절의 표와 같은 문턱으로 적는다. D = u_C(W) − u_R1(W), 표시는 "R1 이 덜 옮긴다" (D ≥ 0.10, 아래 끝 > 0, max u_R1 < min u_C), "다르지 않다" (\|D\| < 0.05, 구간 −0.10 … +0.10 안), "R1 이 더 옮긴다" (D ≤ −0.10, 위 끝 < 0, min u_R1 > max u_C), 그 밖은 "가르지 못함". seed 조건은 남은 seed 끼리의 모든 쌍이다 (12절의 1).
- C 의 그 창이 G-long 으로 읽히지 않으면 (result 1절의 W3 처럼) R1 대 C 의 표시는 내지 않고 값만 나란히 적는다. R1 대 B 도 같은 법으로 적는다.
- 치우침의 단서 (기전 설계 60.4 와 같은 법): R1 의 표시 옆에 그 창의 1.00 배 b (seed 마다와 평균) 를 함께 적는다. 남은 seed 의 b 가 모두 양수이고 표시가 "R1 이 덜 옮긴다" 이면, "범위 안에서도 천을 크게 그리는 치우침과 가르지 않음" 을 붙인다. R1 의 작은 u 를 "덜 옮긴다" 로만 쓰지 않는다 (result 4절의 읽기).
- 이 표시들은 H-long 과 기전 설계의 후보 판정 (R 등) 을 바꾸지 않는다. 기전 설계 60절의 세 seed 읽기 (9 step) 와 나란히 서술로 적는다.

### 17.4 Checks

- V-read-long, V-real, 끝 크기 (12절의 3) 는 seed 0 과 같다. set 과 창이 그 check 를 넘지 못하면 모든 seed 에서 그 칸은 읽지 않는다.
- V-pair-R1: seed 1, 2 의 평가 config 가 seed 0 과 checkpoint 경로와 card 만 다르다 (Engineer).

### 17.5 Requests

- Coder2: seed 0 과 같은 평가 code 로 `runs/long_rollout/eval/R1_s1.npz`, `R1_s2.npz`. Engineer: 끝 확인과 V-pair-R1. Analyst: 봉인 script 에 17.2–17.3 (값 전).

## Record

- 2026-12-08T12:08:20 UTC: 썼다 (사용자의 말 둘 (Paper 와 Lab 을 거쳐), Lab 의 부탁. 0절의 값을 본 뒤, 새 data 와 rollout 의 값 전).
- 2026-12-08T12:13:46 UTC: 12절을 더했다 (Engineer 의 물음 넷: 세 seed 조건은 아홉 쌍, G-long 은 seed 마다 (둘 이상 남아야), 끝 크기가 읽히지 않으면 그 창도 읽지 않음, 0.60 이 없으면 0.10 은 g 만. 새 값 전). 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `ffde424471644f07` 다.
- 2026-12-08T12:20:07 UTC: 13절을 더했다 (64 step 마다 drift 를 새로 뽑음, clip 비율은 적기만, 불안정 episode 는 빼고 30 % 를 넘으면 그 크기는 읽지 않음, seed 띠 90,000,000, V-gen 에 action 통계. Coder 의 알림, 새 data 의 값 전). 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `06bb58e7d683c109` 다.
- 2026-12-08T12:30:33 UTC: 14절을 더했다 (drift 는 상수 MU 라 275 step 동안 4.3 배를 감. 생성은 바꾸지 않고 창마다 clip 비율의 중앙값을 적음, W3 의 4.2 배나 1.60 배가 0.50 을 넘으면 판정 문장에 단서, 한계 6. Coder 와 Engineer 의 알림, Lab 의 물음, 새 data 의 값 전). 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `f773baee754bdc4d` 다.
- 2026-12-08T12:43:56 UTC: 15절을 더했다 (d(k) 는 episode 평균의 비, V-gen action 의 읽기, V-gen px 의 표본 오차를 함께 적음, N = 20, host0 3060, ffmpeg 판을 기록. Engineer, Coder0, Coder2 의 물음, Lab 의 결정, 새 data 의 값 전). 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `3ea31b926e20bb95` 다.
- 2026-12-08T12:57:36 UTC: 16절을 더했다 (마감 동안 평가는 비는 GPU 에서, card 는 run 기록에만, 같음 확인은 그대로, 한계에 card 섞임. 사용자의 말, Lab 의 결정). 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `ca8271ae5e4f7353` 다.
- 2026-12-09T01:49:36 UTC: 17절을 더했다 (R1 seed 1, 2 를 서술 행에 더함: 기전 gate 를 넘은 seed 만, 04:00Z 안의 평가 file 만, G-long 은 seed 마다, 남은 seed 수를 문장에, R1 대 C 와 B 는 6절의 문턱으로 서술 표시, 1.00 배 b 를 함께 적음. Lab 의 부탁, R1 seed 1, 2 의 긴 rollout 값 전). 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `96ec9075fdf5081f` 다.
