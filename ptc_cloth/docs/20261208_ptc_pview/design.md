# Is the token velocity p a second observation of the cloth's extent? (H-pview, CPU, mid4)

- 부탁: Lab 의 message (2026-12-08). Paper 가 사용자의 말 (사용자 요청) 와 함께 낸 가설과 시험이다 (Lab 이 전한 말. Designer 는 transcript 를 열지 않았다).
- 이 설계는 2026-12-08T11:21:54 UTC 에 썼다. 새 시험의 값은 없다. 모두 CPU 이고 저장 checkpoint 와 실제 frame 만 쓴다. 새 학습은 없다. 0 CU. remote host 의 CPU 에서 돌려도 된다 (사용자의 말, Lab 이 전함).
- 말하는 범위: cloth_sim mid4 (학습 크기 0.60–1.60 배) 의 실제 frame 과 저장 checkpoint 까지다.

## 0 Exposure: this hypothesis was set after values

H-pview 는 아래 값을 본 뒤에 세운 가설이다. 이 시험의 판정은 그 값을 쓰지 않는다.

- 기전 설계 (`../20261208_ptc_mechanism/result.md` 1절): V 거짓 (E7 에서 PT-C 의 한 step 방향과 p 의 cos 가 4.2 배에서 0.059, 실제 궤적 0.326), E1 의 값 (LS 0.96–0.99, PT-C 의 Δq 에서 p 쪽 의존의 비 P 0.47–0.50).
- recipe split 의 H-p (seed 1, 예비: teacher forcing 에서 p 를 빼면 작은 쪽 천을 더 옮김) 와 R-TF 의 결과.
- Designer 는 위의 값을 모두 보았다. 이 설계의 새 양 (p 로 읽은 크기, p 의 자리, E2) 의 값은 아무도 보지 않았다.

## 1 Hypothesis and questions

- H-pview (Paper): token 속도 p 는 천의 움직임이 encoder 를 거쳐 token 공간에 찍힌 값이다. 천의 움직이는 가장자리와 주름에서 크고, 그 공간 분포에 천이 차지하는 범위가 들어 있다. PT-C 는 p 를 이동 방향으로 쓰기보다 크기의 두 번째 관측으로 쓴다.
- 물음:
  - Q1: 실제 frame 의 p 만으로 범위 안 천의 크기가 읽히는가.
  - Q2: 범위 밖에서, 범위 안 frame 으로만 맞춘 probe 의 p 의 읽기가 q 의 읽기보다 크기를 덜 학습 범위 쪽으로 옮기는가.
  - Q3: q 와 p 를 함께 쓴 읽기가 q 만의 읽기보다 범위 밖 크기를 덜 옮기는가.
  - Q4: ‖p_i‖ 가 천의 가장자리 patch 에 몰리고, 큰 ‖p_i‖ 의 넓이가 천의 넓이에 비례하는가.
  - Q5: 기전 설계의 E2 (가) 에서 4.2 배 천의 시작 p 를 1.00 배의 p 로 바꾸면 rollout 의 천이 1.00 배 쪽 (작은 쪽) 으로 가는가 (기전 설계 54절).

## 2 Data, tokens and p

- frame: cloth_sim 의 실제 frame, model frame (raw 다섯 간격) 0–12. 표준화는 C 의 mid4 통계 (29ad454f).
- q: frame 의 DINOv2 patch token 196 × 384 (표준화).
- p: PT-C 와 같은 정의의 causal SG (anchor frame 넷, frame t − 3 … t) 를 token 마다 낸다. 쓸 수 있는 frame 은 3–12 의 열 장이다. 모든 입력이 같은 frame 3–12 를 쓴다.
- 맞추는 값: a = ln(px), px 는 그 frame 의 Real 천 pixel 수 (`eval_acwm_phys_quant.measure`, 224 × 224). px 가 6 미만인 frame 은 뺀다.
- 맞추는 episode (범위 안만): mid4 학습 목록에서 학습 크기 넷마다 번호 차례의 앞 100 episode (400 episode × 10 frame).
- 옮긴 frame (LeHami cloth measure 2.2 와 같은 법): 맞추는 frame 마다 그림을 (0, −16), (0, 16), (−16, 0), (16, 0) 으로 옮긴 frame 을 함께 넣는다. p 는 anchor frame 넷을 같은 만큼 옮긴 뒤에 낸다. 옮긴 frame 의 a 는 옮긴 그림에서 다시 센 px 다.
- 읽는 set (실제 frame, episode 는 set 마다 번호 차례의 앞 100, 100 개가 없으면 모두): 범위 안 test (0.60, 0.80, 1.00 (`ind`), 1.25, 1.60 배), 범위 밖 작은 쪽 0.40 (`a040`), 0.26 (`a026`), 0.10 (`ln1/a010`) 배, 큰 쪽 2.00 (`a200`), 2.48 (`a248`), 4.2 (`pr420/a420`) 배. set 이름은 mid4 후속 설계 (`../20261207_cloth_mid4_followup/design.md`) 에 있고, Coder 가 file 에 맞춰 적는다.

## 3 Probes (Q1–Q3)

### 3.1 Inputs

| 이름 | 입력 | 까닭 |
|---|---|---|
| (a) | q 의 patch 평균 (384) | LeHami cloth measure 의 기준 (DINO-WM 행의 z) |
| (a2) | q 196 × 384 를 펼친 vector 의 PCA 64 성분 | (b), (d) 와 같은 꼴의 q 기준 (Q2, Q3 의 견줌) |
| (b) | p 196 × 384 의 PCA 64 성분 | p 만 |
| (c) | ‖p_i‖ 의 196 칸 map | p 의 크기의 자리만 |
| (d) | (a2) 와 (b) 를 붙인 128 성분 | q 와 p 함께 |

- PCA 는 맞추는 frame (옮긴 frame 포함) 에서 입력마다 따로 낸다. 평균 pooling 한 p 는 0 에 가까울 수 있어 쓰지 않는다 (Lab 의 (b) 를 이 꼴로 정함).
- probe: 표준화한 입력에서 a 를 내는 ridge (선형, 절편 있음, alpha 1). LeHami cloth measure 2.2 와 같다. 다른 alpha 로 고르지 않는다.
- 읽은 값: px̂ = exp(probe(입력)).

### 3.2 Quantities

- V-read (범위 안): set 마다 P_X(s) = Σ px̂ ÷ Σ px (frame 3–12, episode). 범위 안 test frame 에서 a 의 R² 도 낸다 (서술).
- 범위 밖: d(s) 는 mid4 설계의 정의 (끝 크기 0.60, 1.60 배의 `a060`, `a160` 과의 \|ln(R_s ÷ R_edge)\|, R 은 Real 천 pixel 의 합) 를 frame 3–12 로 낸다. g_X(s) = 범위 쪽으로 옮긴 log 크기 (작은 쪽 ln P_X(s), 큰 쪽 −ln P_X(s)). u_X(s) = g_X(s) ÷ d(s). 0 은 실제 크기를 읽음, 1 은 끝 크기로 읽음.
- 견줌: D_qp(s) = u_a2(s) − u_b(s) (Q2), D_qd(s) = u_a2(s) − u_d(s) (Q3). 양수면 p 를 쓴 읽기가 덜 옮긴다. 구간은 episode bootstrap (`default_rng(0)`, 10,000 번, 95 %, 같은 뽑기를 모든 입력에).

### 3.3 Checks on the probes

| Check | 통과 | 넘지 못하면 |
|---|---|---|
| V-read | 입력마다 범위 안 다섯 set 모두 P_X 가 0.90–1.10 | 그 입력의 범위 밖 값은 서술 |
| V-pos | 입력마다 0.10 배 set 의 실제 frame 을 위로 8, 16 pixel 옮겼을 때 \|ln(Σ px̂(옮김) ÷ Σ px̂(옮기지 않음))\| 가 두 자리 모두 0.10 이하 (옮긴 그림에서 센 px 가 달라진 episode 는 뺌. LeHami cloth measure 2.3) | 그 입력의 작은 쪽 값은 "읽지 않음 (V-pos)" 이고 "자리를 크기로 읽는다" 를 붙인다 |
| V-leak | 맞추는 episode 가 읽는 set 에 없다. 범위 밖 frame 을 맞추는 데 쓰지 않는다 | 고친다 |
| V-p | 이 시험의 p 가 같은 frame 에서 PT-C 의 평가 code 가 낸 p 와 bit 같다 | 고친다 |

### 3.4 Marks (4.2 배가 판정, 다른 크기는 서술)

| 표시 | 조건 |
|---|---|
| Q1 "p 로 읽힌다" | (b) 가 V-read 를 넘고 범위 안 test 의 R² ≥ 0.80 |
| Q1 "p 로 읽히지 않는다" | (b) 의 R² < 0.50 이거나 범위 안 set 둘 이상에서 P_b 가 0.90–1.10 밖 |
| Q2, Q3 "p 를 쓴 읽기가 덜 옮긴다" | D ≥ 0.10 이고 아래 끝 > 0 |
| Q2, Q3 "다르지 않다" | \|D\| < 0.05 이고 구간이 −0.10 … +0.10 안 |
| Q2, Q3 "p 를 쓴 읽기가 더 옮긴다" | D ≤ −0.10 이고 위 끝 < 0 |
| 그 밖 | 가르지 못함 |

- 0.10, 0.05 는 mid4 의 문턱과 같다. 견주는 두 입력이 모두 V-read 를 넘을 때만 Q2, Q3 의 표시를 낸다. 0.10 배 (작은 쪽) 는 같은 표시를 서술로 적는다 (V-pos 를 넘은 입력만).
- (a) 와 (c) 의 u 는 모든 set 에서 서술로 적는다.

### 3.5 p inside the rollout (서술)

- PT-C (C mid4 seed 0–2) 의 rollout 이 낸 p 를 probe (b) 로, 같은 rollout 의 q 를 probe (a2) 로 읽는다. set 은 1.00, 2.00, 2.48, 4.2 배의 row 0–19, step 4–12. 기전 설계 P (29절) 의 CPU 다시 내기가 저장한 rollout token (q, p) 를 쓰고, 없으면 같은 법으로 낸다.
- R1 (mid4 의 teacher forcing, 기전 설계 27절) 이 gate 를 넘으면 그 rollout 의 p 도 같은 법으로 읽는다. R1 은 자기 출력 rollout 으로 학습하지 않았다.
- 양: u_b,roll(s), u_a2,roll(s) 와 둘의 차, 그리고 실제 frame 의 같은 값 (3.2). 판정에 쓰지 않는다.

## 4 Where p is large (Q4)

- patch 의 천 비율: frame 의 천 mask (224 × 224, 측정 code 의 mask) 를 14 × 14 patch 로 나눠 patch 마다 천 pixel 의 비율 f_i 를 낸다. 안 (f_i ≥ 0.9), 가장자리 (0.1 < f_i < 0.9), 바깥 (f_i ≤ 0.1).
- 몰림: frame 마다 가장자리 patch 의 ‖p_i‖ 평균 ÷ 안 patch 의 평균 (E_in), 가장자리 ÷ 바깥 (E_out). episode 마다 frame 3–12 의 평균을 내고, set 마다 episode 의 평균과 구간 (bootstrap 같은 법). 안 patch 나 가장자리 patch 가 없는 frame 은 빼고 수를 적는다.
- 넓이: τ = 맞추는 frame (옮기지 않은 것) 의 모든 ‖p_i‖ 의 90 번째 분위수 (값 전에 정함, 범위 안에서만 냄). frame 마다 ‖p_i‖ > τ 인 patch 의 수 n_τ. set 마다 ln(mean n_τ) 를 ln(mean px) 에 맞춘 기울기와 R² (점은 아홉 크기: 0.26, 0.40, 0.60, 0.80, 1.00, 1.25, 1.60, 2.00, 2.48 배의 set 평균). n_τ 의 평균이 1 아래인 set 은 빼고 적는다.

| 표시 | 조건 |
|---|---|
| "가장자리에 몰린다" | 범위 안 다섯 set 모두 E_in ≥ 1.5 이고 아래 끝 > 1, 그리고 E_out ≥ 1.5 이고 아래 끝 > 1 |
| "몰리지 않는다" | 범위 안 set 셋 이상에서 E_in 의 위 끝 ≤ 1.2 |
| "넓이에 비례한다" | 기울기 0.8–1.2 이고 R² ≥ 0.80 |
| "비례하지 않는다" | 기울기 < 0.5 나 > 1.5, 또는 R² < 0.50 |
| 그 밖 | 가르지 못함 |

- 한계: 천 mask 는 frame 의 모습이고 p 는 네 frame 의 변화라, 빨리 움직인 천은 mask 와 p 가 한 patch 어긋날 수 있다.

## 5 H-pview verdict (CPU 행, 표시마다)

| 판정 | 조건 |
|---|---|
| 남는다 | Q1 "p 로 읽힌다", Q4 의 두 표시 ("가장자리에 몰린다", "넓이에 비례한다"), Q5 가 "1.00 배 쪽" (기전 설계 54절), Q2 가 "더 옮긴다" 가 아님 |
| 거짓 | Q1 "p 로 읽히지 않는다", 또는 Q4 "몰리지 않는다", 또는 Q5 가 "반대 쪽" (기전 설계 54절) |
| 가르지 못함 | 그 밖 (Q5 를 아직 읽지 못함 포함) |

- Q3 와 Q4 의 "넓이에 비례한다" 를 빼고 읽은 판정 하나를 서술로 함께 적는다 (Q4 의 넓이는 τ 하나의 고름에 따라 달라지기 때문).
- 문장: "남는다" 이면 "실제 frame 의 p 는 천의 범위를 담고, PT-C 의 E2 (가) 는 p 를 크기 쪽으로 쓴다는 읽기와 맞다 (cloth mid4, 저장 checkpoint, 값을 본 뒤에 세운 가설)". 거짓이면 어긋난 칸을 적는다.
- 논문에서는 "값을 본 뒤에 세운 가설" 을 판정 문장에 붙인다.

## 6 Rows not in the verdict

- 아홉 크기 조건 (LC6-patch 의 PT-C) 과 R-TF (recipe split) 의 p: 같은 probe 를 아홉 크기의 학습 목록으로 맞춰 다시 내는 것은 이 설계에 넣지 않는다. 필요하면 Lab 이 정한다.
- 영상: ‖p_i‖ map 을 천 그림 위에 겹친 그림 (1.00, 2.48, 4.2, 0.26 배, row 0, frame 6, 9, 12). label 영문. Analyst 가 볼 것: 큰 ‖p_i‖ 가 천의 가장자리를 따라 놓이는가, 큰 천에서 그 테두리가 커지는가.

## 7 Cost

- DINOv2 encode: 맞추는 frame 400 episode × 13 frame × 5 (옮기지 않음과 넷), 읽는 set 열하나 × 100 episode × 13 frame, V-pos 의 옮김 둘. CPU 에서 1–3 시간 (remote host 의 CPU 면 그 host 의 bench 로 고친다).
- PCA, ridge, bootstrap: 30 분 안.
- 3.5 의 rollout 읽기: P 의 저장 token 이 있으면 몇 분, 없으면 C 셋의 rollout 을 CPU 에서 다시 내 1–2 시간.
- 0 CU, GPU 없음.

## 8 Predictions (Designer, 0절을 본 뒤, Analyst 가 기록한다)

| # | Quantity | 예상 |
|---|---|---|
| 1 | Q1 "p 로 읽힌다" | 45 % |
| 2 | (b) 가 V-pos 를 넘는다 | 45 % |
| 3 | Q2 "p 를 쓴 읽기가 덜 옮긴다" (4.2 배) | 25 % |
| 4 | Q3 "덜 옮긴다" (4.2 배) | 25 % |
| 5 | Q4 "가장자리에 몰린다" | 70 % |
| 6 | Q4 "넓이에 비례한다" | 40 % |
| 7 | Q5 "1.00 배 쪽" | 50 % |
| 8 | H-pview "남는다" | 10 % |

- 까닭: 움직이는 것은 천의 테두리와 gripper 라서 큰 p 는 가장자리에 놓일 것으로 본다. 그러나 p 는 움직임의 크기에도 따르고, 같은 크기의 천도 episode 마다 움직임이 다르다. 범위 안에서만 맞춘 선형 probe 는 범위 밖에서 q 와 비슷하게 범위 쪽으로 읽을 것으로 본다.

## 9 Limits

1. 값을 본 뒤에 세운 가설이다 (0절).
2. probe 는 선형 하나이고 alpha 1 로 고정이다. 비선형 probe 의 읽기는 다를 수 있다.
3. p 는 네 frame 의 차분이라 움직임이 작은 frame 에서는 천의 범위가 p 에 잘 나타나지 않는다. 이 시험은 움직임의 크기를 고르지 않는다.
4. (b) 의 PCA 64 는 맞추는 frame 의 p 의 변화가 큰 주축이다. 범위 밖 p 의 새 방향은 주축 밖에서 사라질 수 있다 ((a2) 도 같다).
5. Q4 의 넓이는 문턱 τ 하나에 따라 달라진다.
6. Q5 는 기전 설계의 E2 (GPU 평가) 의 값이라 그 행이 와야 읽는다.

## 10 Requests

- Coder: 2–4절의 code (encode, p, 옮긴 frame, PCA, probe, 양, Q4 의 mask 비율과 τ), 3.5 의 rollout 읽기, 3.3 의 시험, 영상. 값 전에 알릴 것: set 이름과 episode 수, CPU 시간 어림, P 의 저장 token 을 쓸 수 있는지.
- Engineer: 기준에 이 설계, 3.3 의 확인.
- Hardware: CPU 의 자리 (이 머신이나 remote host), 다른 CPU 일과 하나씩.
- Analyst: 예측 1–8 의 기록, 봉인 script 에 3.4, 4, 5절.

## 11 Answer to Paper: earlier tests that read cloth size from p

- design 폴더에서 cloth 크기를 p 만으로 읽은 시험은 찾지 못했다 (design.md, result.md, measure.md 를 "probe" 와 p 의 꼴로 찾음).
- Paper 가 찾은 넷 (PhyWorld linear probe 12-06, LeHami cloth measure 11-28, LC readout split 11-30, LeWM cloth probe 12-01) 은 모두 위치 쪽 latent (q, 평균 token, embedding) 에서 크기나 공의 자리를 읽었다.
- 가까운 것 셋 (p 를 읽었으나 cloth 크기가 아님):
  - K6 projector (`../20261203_k6_projector`, 12-03): PhyWorld 에서 K6 mean-B 의 p 로 빠른 공의 속도를 선형으로 읽었다 (fast 의 평균 p 가 옮겨 간 방향이 범위 안 v_x 의 방향과 거의 직각, ‖p‖ 의 비 1.66–1.79 대 참 속도의 비 2.10).
  - T saturation (`../20261202_lehami_t_saturation`, 12-02): PT 행의 ‖p_half‖ 와 drift 를 많이 움직인 token 여덟에서 냈다 (크기의 읽기가 아님).
  - 기전 설계 E1 의 P (Δq 의 p 쪽 의존의 비) 와 E7 (cos(Δq, p)): p 의 쓰임을 본 시험이고 크기의 읽기는 아니다.

## 12 Coder's facts before the values (2026-12-08T11:25:02 UTC, Coder 의 알림, 새 시험의 값 전)

1–11절의 판정, 문턱, 예측은 바뀌지 않는다. Coder 가 알린 data 의 자리와 법을 받는다.

- 읽는 set 열하나: `eval_sets.h5` 의 test video, 100 episode × raw 65 frame. 범위 안 `nine/a060`, `nine/a080`, `nine/ind`, `nine/a125`, `nine/a160`, 작은 쪽 `nine/a040`, `nine/a026`, `ln1/a010`, 큰 쪽 `nine/a200`, `nine/a248`, `pr420/a420`. 받는다.
- 읽는 set 의 token 은 LC6-patch 의 평가 token (PT-C 의 평가가 쓴 것), px 는 `counts.npz` 의 `px/<set>` (100 × 13, measure 의 천 mask). 받는다.
- 맞추는 episode: mid4 학습 목록의 `a060_train`, `a080_train`, `a125_train`, `a160_train` 에서 번호 차례 앞 100 씩. 옮기지 않은 frame 의 token 은 mid4 cache (C 가 학습한 token 과 bit 같음), 옮긴 frame 넷과 V-pos 의 frame 은 dataset 의 mp4 frame 을 옮겨 CPU 에서 같은 token 길로 낸다. px 는 같은 measure 로 다시 센다. 받는다.
- V-token (3.3 에 더함): 옮기지 않은 frame 몇 (Coder 가 수를 정함, 64 이상) 을 CPU 에서 다시 내어 mid4 cache 의 token 과 상대 1e-2 안 (LC6-patch 의 V-cache 와 같은 문턱). 넘지 못하면 옮긴 frame 을 쓰지 않고 그것을 적는다. 그때 V-pos 는 "읽지 않음 (V-token)" 이다.
- 3.5 의 rollout token: 기전 P 의 저장 token (`runs/ptc_mech/p/tokens/C_s<k>/<set>.npy`, p 는 `pmom/C_s<k>/<set>.npy`) 을 읽기만 한다. 그 seed 의 V-rerun (기전 52–53절) 이 읽을 수 있음일 때만 쓰고, 아니면 3.5 대로 같은 법으로 다시 낸다. 받는다.
- CPU 시간 어림 1–2 시간 (옮긴 frame 20,800 장과 V-pos 2,600 장의 encode). 받는다.

## 13 Answers to the Engineer before the values (2026-12-08T11:27:39 UTC, Engineer 의 물음 여섯, 새 시험의 값 전)

1–12절의 판정, 문턱, 예측은 바뀌지 않는다. 아래는 글의 뜻을 정하는 줄이다.

1. V-leak 에 "probe 를 맞춘 frame 에 model 의 예측이 없다" 를 넣는다 (2절의 "맞추는 frame 은 실제 frame 만" 과 같은 뜻).
2. 4.2 배에서 (a2) 나 (b) 가 V-read 를 넘지 못해 Q2 의 표시가 나지 않으면, 5절의 "Q2 가 '더 옮긴다' 가 아님" 은 맞는 것으로 읽는다. 표시가 나지 않은 칸은 반대 쪽으로 세지 않는다 (기전 설계 5.2 와 같은 법). 판정 문장에 "Q2 는 읽지 않음 (V-read)" 을 붙인다.
3. 5절의 둘째 서술 판정 "Q3 와 Q4 의 넓이를 빼고 읽은 판정" 은 "Q4 의 넓이를 빼고 읽은 판정" 으로 고친다. Q3 는 판정 조건에 들지 않는다 (Designer 의 글의 잘못).
4. V-p 는 같은 token 을 PT-C 평가 code 의 p 함수에 CPU 로 넣어 낸 p 와 bit 같은지로 본다. 저장된 GPU 평가의 p 와의 차는 run 기록에 적는다.
5. Q4 의 천 mask 는 frame t (p 의 마지막 anchor frame) 에서 낸다.
6. V-token 의 문턱은 상대 1e-2 다. 12절의 "LC6-patch 의 V-cache 와 같은 문턱" 은 틀렸다 (LC6-patch 의 V-cache 는 같은 card 종류면 bit 같음, 다르면 차의 최댓값을 적음). 그 말을 지우고 읽는다.

## 14 PCA by subspace iteration, and what if it does not converge (2026-12-08T11:55:44 UTC, Engineer 의 물음 (기준 file 7절), 새 시험의 값 전)

1–13절의 판정, 문턱, 예측은 바뀌지 않는다.

- 사실: 3.1 의 PCA 64 는 75,264 차원이라 정확한 고윳값 분해를 8 GB 안에서 할 수 없다. Coder 의 v2 는 반복법 (subspace iteration, 벡터 128) 으로 내고, 멈춤 규칙을 값 전에 정했다: 연속 두 pass 의 64 축 부분공간의 가장 작은 cos 가 0.999 이상이고 Ritz 값의 변화가 1e-3 이하면 멈춤, 상한 40 pass. 받는다.
- 40 pass 안에 멈추지 못하면: 같은 법으로 80 pass 까지 더 한다. 그래도 멈추지 못하면 80 pass 의 부분공간을 쓰고, 그 입력의 표시에 "PCA 는 근사 (수렴 못함, 마지막 두 pass 의 가장 작은 cos <값>)" 를 붙인다. 표시와 판정은 내린다.
- 까닭: probe 는 어느 64 축 부분공간 위에서도 같은 법 (범위 안 frame 으로만 맞춤) 으로 맞춘다. 부분공간이 정확한 주축과 조금 달라도 읽기가 범위 밖의 값을 보고 정해지지 않는다. 읽기가 맞는지는 V-read 와 범위 안 R² 가 따로 본다. 이 때문에 수렴하지 못한 것을 "읽지 못함" 으로 두지 않는다.
- 기록: 입력마다 pass 수, 마지막 두 pass 의 가장 작은 cos 와 Ritz 값의 변화, 앞 64 성분이 설명한 분산의 비를 적는다.

## Record

- 2026-12-08T11:21:54 UTC: 썼다 (Paper 의 가설과 사용자의 말 (Lab 을 거쳐), Lab 의 부탁. 0절의 값을 본 뒤, 새 시험의 값 전).
- 2026-12-08T11:25:02 UTC: 12절을 더했다 (Coder 의 값 전 사실: set 과 token 과 px 의 자리, 맞추는 episode, V-token 을 더함, P 의 저장 token 을 V-rerun 통과 seed 만. 새 시험의 값 전). 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `e1ff51c71aec56a6` 다.
- 2026-12-08T11:27:39 UTC: 13절을 더했다 (Engineer 의 물음 여섯: V-leak 의 문장, Q2 를 읽지 못하면 반대로 세지 않음, 둘째 서술 판정은 Q4 넓이만 뺌, V-p 는 CPU 의 같은 함수와 bit, Q4 mask 는 frame t, V-token 은 상대 1e-2 이고 LC6-patch 의 말은 틀림. 새 시험의 값 전). 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `dc61c34a9b679c5a` 다.
- 2026-12-08T11:55:44 UTC: 14절을 더했다 (PCA 는 반복법, 40 pass 에 멈추지 못하면 80 pass 까지, 그래도면 근사 단서를 붙여 표시를 냄. Engineer 의 물음, 새 시험의 값 전). 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `d7ff82d6620e70ef` 다.
