# Why PT-C moves the large out-of-range cloth less: local transport, the tangent, or rollout training with a delta output

- 부탁: Lab 의 message (2026-12-08). 사용자가 Paper 세션에서 (사용자 요청) 라고 했다. 사용자는 논문 2장에 PT-C 에서 이론 하나를 끌어내고 싶어 한다. 실험 목록과 후보 셋은 Paper 의 제안이다 (lab 기록 2026-12-08T02:27:00Z).
- 이 설계는 2026-12-08T02:32:35 UTC 에 썼다. 새 run 의 값은 없다.
- 노출의 단서: cloth mid4 후속의 값과 서술을 모두 본 뒤에 썼다 (`../20261207_cloth_mid4_followup/result.md` baed5354). 특히 판정 크기를 4.2 배로 고른 것 (4절) 은 그 결과 (4.2 배의 차가 세 seed 모두 꼴 쪽, 2.00 배는 학습 방식 쪽) 를 보고 정했다. recipe split 의 값 (`../20261202_ptc_recipe_split/result.md`), 크기와 반응 G 의 값 (`../20261202_size_as_dynamics/result.md`), 10월의 predictor 출력 실험과 local conv 실험 (`results/predparam/`, `results/predfno/`) 도 본 뒤다.
- seed 는 먼저 하나 (seed 0, 예비) 다. GPU 가 남으면 6.4 의 차례로 seed 를 더한다. 0 CU 다.

## 1 Question and the three candidates

- 물음: cloth mid4 의 큰 쪽 범위 밖 크기 (특히 4.2 배) 에서 PT-C 가 DINO-WM 보다 천의 크기를 범위 쪽으로 덜 옮기는 까닭은 무엇인가.
- 이미 아는 것 (mid4 후속): 2.00 배의 차는 학습 방식 쪽 (D_way, 세 seed), 4.2 배의 차는 꼴 쪽 (D_form, 세 seed) 에 있었다. 이 설계는 4.2 배의 "꼴의 몫" 이 꼴의 어느 부분에서 오는지를 묻는다. PT-C 의 꼴은 묶음이다: p 입력 (anchor frame 넷의 causal SG 미분), delta 출력 (q' = q + Δq), token 마다의 입력과 출력 Linear, 그 위의 ViT core.

| 후보 | 주장 | 이 설계에서 뜻하는 것 |
|---|---|---|
| L (국소 운반) | 자리마다의 국소 정보로 다음 값을 내면 전역 성질 (크기) 을 지킨다 | token i 의 변화가 가까운 token 에 주로 의존하는 predictor 는 범위 밖 크기를 덜 옮긴다 |
| V (접선) | PT-C 는 p 로 궤적의 접선을 들고 q + Δq 로 그 방향을 따라 움직인다. DINO-WM 은 frame 하나에서 다음 점을 새로 고른다 | p 를 빼면 4.2 배의 이득이 사라진다. p 가 rollout 에서 쓰이고 Δq 가 p 의 방향을 따른다 |
| R (rollout 학습 + delta 출력) | 자기 출력 rollout 으로 학습하고 delta 로 내면 충분하다 | p 없이도 rollout 학습과 delta 출력을 함께 가진 predictor 는 PT-C 만큼 덜 옮긴다 |

- 세 후보는 서로를 배제하지 않는다. 판정은 후보마다 "거짓" (그 후보의 예측과 반대인 표시가 나옴), "남는다" (읽은 모든 실험에서 예측이 맞음), "가르지 못함" 으로 낸다 (5절). "참" 은 쓰지 않는다. 원인 실험 몇 개로 한 후보만 맞다고 말할 수 없기 때문이다.
- 함께 보는 대안 S (작은 반응, 서술): PT-C 의 한 step 반응 G 는 실제 변화의 0.32–0.42 이고 DINO-WM 은 0.55–0.65 다 (size as dynamics result). PT-C 가 한 step 에 덜 움직여 copy 에 가까우므로 크기도 덜 옮긴다는 읽기다. 판정하지 않고, 행마다 G 와 u 를 나란히 적는다 (4.4).

## 2 What is known (단서)

| 사실 | 값 | 출처 |
|---|---|---|
| mid4, 4.2 배의 u (rollout) | 기준 B 0.296 (seed 1–3: 0.331, 0.280, 0.278). C (PT-C) 0.177, 0.196, 0.185. M 0.282, 0.325, 0.325 | mid4 후속 result 1–4절 |
| 4.2 배의 D_form = u(M) − u(C) | 0.105, 0.129, 0.139 (세 seed 모두 "꼴이 덜 당긴다") | 같은 file 3.2 |
| recipe split, q 만 넣은 teacher forcing (R-TF-q) | 아홉 크기 조건의 0.10 배에서 p 를 빼자 u_edge 가 커졌다 (H-p 참, seed 하나). 4.2 배 u_rel 의 D_p 는 가르지 못함 | recipe split result 1–2절 |
| DINO-WM 의 출력만 abs, delta, transport 로 바꿈 (teacher forcing) | 모두 범위 밖 크기를 옮겼다 (2.5 배 rollout r(12) 0.00–0.07) | `results/predparam/`, 2026-10-21 |
| 3×3 local conv (attention 을 3×3 circular conv 로 바꿈, block 여섯, abs 출력, teacher forcing, fp32) | Cloth Move 2.5 배 one step 유지 0.92 대 ViT 0.71, rollout r(5) 0.59 대 0.29. rollout 은 그래도 크기를 잃음 (r(12) 0.20) | `results/predfno/README.md` |
| PhyWorld K5 C (LeWM encoder 위, q 와 p 의 free transformer) | 범위 밖 속도를 범위 쪽으로 옮겼다 (범위 안 gate 를 넘지 못함) | LeHami 기록 |

- K5 C 의 단서가 V 에 주는 읽기는 "p 를 입력으로 받는 것만으로는 모자라고, p 를 위치 갱신에 얼마나 곧게 쓰는지가 중요할 수 있다" 다 (Paper). 이 설계의 E7 이 그것을 본다.
- local conv 의 block 여섯을 쌓으면 receptive field 는 13×13 으로 14×14 격자의 거의 모두다. 층 하나가 국소라는 뜻이고, 전체 map 이 국소라는 뜻은 못 된다 (E1 이 실제로 의존하는 범위를 본다).

## 3 Rows and experiments

### 3.1 Stored rows (새 학습 없음)

| 행 | 꼴 | 학습 방식 | seed | 출처 |
|---|---|---|---|---|
| B | DINO-WM ViT, history 1, abs 출력 | teacher forcing, batch 24, 61,875 step, TF32 와 bf16 | 1, 2, 3 (epoch 14, 15) | mid4 기준 |
| C | PT-C (q, p, delta, free core) | 자기 출력 7 step, batch 8, 61,170 step, fp32 | 0, 1, 2 | mid4 후속 |
| M | DINO-WM ViT, history 1, abs 출력 | C 와 같음 | 0, 1, 2 | mid4 후속 |

### 3.2 New GPU rows (mid4 목록, seed 0 먼저)

| 행 | 꼴 | 학습 방식 | 견주는 행 | 홀로 바꾼 것 |
|---|---|---|---|---|
| E5 | DINO-WM ViT, history 4, abs 출력 | B 와 같음 (`predictor_multi.py` 의 명령에서 num_hist 만 4) | B | 여러 frame 의 맥락 |
| E3 | PT-C 에서 p 를 뺀 꼴: 입력 [q_i, e(u)], 출력 Δq_i, q' = q + Δq. recipe split 의 R-TF-q 와 같은 network | C 와 같음 (자기 출력 7 step, q 의 MSE 만) | C | p |
| E4 | DINO-WM ViT 의 attention 을 3×3 local conv 로 바꾼 꼴 (10월 `results/predfno` 의 `LocalConv` 와 같은 꼴), history 1, abs 출력 | B 와 같음 | B | 국소성 |
| E6 | M 과 같은 DINO-WM ViT 에 delta 출력 (z' = z + head 의 출력, 표준화한 공간) | M 과 같음 | M | delta 출력 |

- E3 과 E6 은 거의 같은 network 다 (둘 다 p 없음, delta 출력, rollout 학습). 다른 곳은 token 의 입력 꼴 (E3 은 [q_i, e(u)] 를 Linear 로 394 차원에, E6 은 DINO-WM 의 visual 384 + proprio 10 + action 10 을 붙임) 과 core 의 폭 (394, 404) 이다. 두 행의 값이 가까우면 두 결과가 서로를 받친다. 멀면 그 차를 서술로 적는다.
- E4 는 B 의 학습 방식을 쓴다. 정밀도는 B 와 같은 TF32 와 bf16 이다 (10월의 conv arm 은 fp32 였다, 한계 4).
- 각 새 행의 처음 weight 와 batch 차례: 같은 code 의 같은 seed 규칙을 쓴다. E6 은 M seed 0 과 head 밖의 처음 weight 가 같다. E3 은 C seed 0 과 action embedding 과 core 의 처음 weight 가 같다 (recipe split 2절의 방법). E5, E4 는 B 의 seed 0 규칙이다 (B 의 seed 0 은 gate 에서 빠졌으므로 처음 weight 를 견주지 않는다).

### 3.3 CPU rows on stored checkpoints

| 실험 | 대상 | 무엇을 보는가 |
|---|---|---|
| E1 (의존하는 범위) | C seed 0–2, B seed 1–3 (epoch 15), M seed 0–2 (61,170 step) | token i 의 출력 변화가 어느 token 의 입력에 의존하는가 |
| E2 (p 바꿈) | C seed 0–2 | 범위 밖 rollout 에서 p 를 바꾸면 u 가 바뀌는가 |
| E7 (방향의 이어짐) | C, B, M 의 세 seed | Δq 가 p 의 방향을 따르는가. 한 step 의 변화가 앞 step 의 변화와 같은 쪽인가 |

- E1 과 E7 은 CPU 에서 저장 checkpoint 로 한다. E2 는 rollout 을 decoder 로 그려 u 를 내야 하므로 다른 평가와 같은 RTX 3090 Ti 에서 한다 (평가 하나에 30 분 안팎, GPU 학습 사이에 넣는다).

## 4 Measurement

### 4.1 Rows (E3–E6)

- mid4 후속과 같다: 함께 쓰는 decoder 쌍, 실제 frame 0–3 뒤의 step 4–12, u, d, 6.1 의 gate (G1–G3, 범위 안 다섯 크기). 평가는 모두 RTX 3090 Ti 다. E1 의 계산 공간 (E1 의 이름이 겹치므로 아래에서 one step 오차는 "E1-err" 로 쓴다) 은 C 의 표준화 공간이다.
- checkpoint: 자기 출력 학습의 행 (E3, E6) 은 C 와 같은 다섯 (53,014 … 61,170). teacher forcing 의 행 (E5, E4) 은 B 와 같은 57,750 과 61,875 이다. gate 는 앞 설계 6.1 대로 (다섯 가운데 넷 이상, 또는 둘 모두).
- 판정 크기: 4.2 배 (2절의 까닭, 노출 단서). 2.00 배와 2.48 배는 같은 표로 내고 서술로 적는다.
- 견줌: D_X = u(X) − u(ref) (X 는 새 행 seed 0, ref 는 3.2 의 견주는 행의 세 seed 평균). 양수면 X 가 범위 쪽으로 더 옮긴다. 구간은 mid4 후속 13.1 의 법 (크기와 양마다 `default_rng(0)`, 같은 episode index 를 모든 행에).

| 표시 | 조건 |
|---|---|
| X 가 덜 옮긴다 | D_X ≤ −0.10, 위 끝 < 0, u(X) 가 ref 의 세 seed 값 모두보다 작다 |
| X 가 더 옮긴다 | D_X ≥ 0.10, 아래 끝 > 0, u(X) 가 ref 의 세 seed 값 모두보다 크다 |
| 다르지 않다 | \|D_X\| < 0.05, u(X) 가 ref 의 세 seed 값의 가장 작은 값과 큰 값 사이 |
| 가르지 못함 | 그 밖 |

- 0.10 과 0.05 는 mid4 의 문턱과 같다. ref 의 세 seed 범위 조건은 새 행이 seed 하나라서 넣는다 (mid4 6.2 와 같은 까닭).
- E6 과 E3 은 C 와도 견준다 (서술): u(E6) − u(C), u(E3) − u(C).

### 4.2 E1 (의존하는 범위)

- 양: 출력 token i 의 Δ (C 는 Δq_i, B 와 M 은 다음 token 에서 입력 token 을 뺀 값) 를 입력 token j 의 q_j (C 는 p_j 도 따로) 로 미분한 block 의 Frobenius 크기 J_ij. 출력 token 은 14×14 격자의 7×7 부분 격자 (한 칸 건너, 49 개), 입력 j 는 196 개 모두다. vector-Jacobian 곱으로 낸다 (출력 token 하나마다 random 방향 4 개의 평균, 같은 방향을 모든 행에).
- 국소 몫 LS = Σ_{j ∈ i 의 3×3 이웃} J_ij² ÷ Σ_j J_ij² 를 출력 token 과 episode 로 평균한다. 고르게 의존하면 9/196 = 0.046 이다. C 는 q 와 p 를 합한 LS 와, p 만의 몫 P = Σ_j J_ij(p)² ÷ (Σ_j J_ij(q)² + Σ_j J_ij(p)²) 를 함께 낸다.
- set: 1.00 배 (범위 안), 2.48 배, 4.2 배의 episode 여덟씩 (row 0–7), 실제 frame 3 에서의 one step. 구간은 episode bootstrap (`default_rng(0)`, 10,000 번).
- 표시 (4.2 배): "C 가 더 국소" 는 LS_C − LS_B ≥ 0.10 이고 아래 끝 > 0 이며, C 의 세 seed 값이 모두 B 의 세 seed 값보다 크다. "다르지 않다" 는 \|LS_C − LS_B\| < 0.05 이고 구간이 −0.10 … +0.10 안. "C 가 덜 국소" 는 반대 조건. 그 밖은 가르지 못함. M 과 C 도 같은 표로 낸다.

### 4.3 E2 (p 바꿈)

- C seed 0–2 의 4.2 배, 2.48 배, 2.00 배 rollout 에서 두 가지로 p 를 바꾼다.
  - (가) 바꿔 넣기: rollout 이 시작하는 state (실제 frame 0–3 에서 낸 p) 의 p 를 1.00 배 (`ind` test) 의 같은 row 번호 episode 에서 낸 p 로 바꾼다. 그 뒤의 p 는 model 이 낸다.
  - (나) 섞기: 매 step, token 사이에서 p 를 섞는다 (frame 안의 같은 순열을 step 마다 새로, 순열은 `default_rng(0)` 에서).
- 양: D_p2 = u(바꾼 rollout) − u(C) 를 seed 마다 내고, 4.1 의 표시 (ref 는 바꾸지 않은 C 의 세 seed) 로 적는다. 판정은 세 seed 의 표시가 같은 쪽일 때 (4.1 의 "더 옮긴다" 가 둘 이상이고 반대 표시가 없을 때) "더 옮긴다 (seed 셋 가운데 k)" 로 적는다.
- 한계: 학습한 network 는 학습 때 본 적 없는 입력 (섞인 p) 에서 어떤 쪽으로든 틀릴 수 있다. E2 는 V 의 필요 조건 (p 가 rollout 에서 쓰인다) 만 본다. R 을 가르지 못한다 (R 도 p 로 학습한 network 가 p 를 쓰는 것을 막지 않는다).

### 4.4 E7 (방향의 이어짐)

- C: token 마다 cos(Δq_i, p_i) 와 크기의 비 \|Δq_i\| ÷ \|p_i\| 의 중앙값 (rollout step 4–12). 범위 안 1.00 배와 범위 밖 4.2 배, 2.48 배.
- 세 행 모두: 같은 token 의 이번 step 변화와 앞 step 변화의 cos(Δz_t,i, Δz_t−1,i) 의 중앙값 (step 5–12). C 도 같은 양을 낸다 (같은 양끼리 견준다).
- episode: 크기마다 20 개 (row 0–19). 구간은 episode bootstrap.
- 함께 적는 값 (서술, 대안 S): 행마다 범위 안의 반응 G (size as dynamics 의 식) 와 4.2 배의 u. G 가 작은 행이 u 도 작은지 나란히 적는다. copy (frame 3 을 바꾸지 않음) 의 u 도 같은 도구로 한 번 낸다 (RTX 3090 Ti, 몇 분).

## 5 Verdict rules (seed 하나, 예비)

### 5.1 What each candidate predicts

판정은 4.2 배의 표시로 한다 (4.1). "없음" 은 그 후보가 그 실험에 예측을 하지 않는다는 뜻이다.

| 실험 | L 의 예측 | V 의 예측 | R 의 예측 |
|---|---|---|---|
| E3 (C 에서 p 를 뺌) 대 C | 다르지 않다 | E3 가 더 옮긴다 | 다르지 않다 |
| E6 (M 에 delta 출력) 대 M | 다르지 않다 | 다르지 않다 | E6 가 덜 옮긴다 |
| E4 (local conv) 대 B | E4 가 덜 옮긴다 | 다르지 않다 | 다르지 않다 |
| E5 (history 4) 대 B | 다르지 않다 | 없음 (5.3) | 다르지 않다 |
| E1, C 대 B | C 가 더 국소 | 없음 | 없음 |
| E2 (가) 나 (나) 대 C | 없음 | 하나라도 "더 옮긴다" | 없음 |
| E7, C 의 4.2 배 cos(Δq, p) | 없음 | 0.5 이상이고 범위 안 값에서 0.2 넘게 떨어지지 않음 | 없음 |
| E7, 4.2 배 이어짐 cos, C − B | 없음 | 0.10 이상 | 없음 |

- L 의 E3, E6 예측 ("다르지 않다") 은 p 와 delta 출력이 token 사이의 의존 범위를 바꾸지 않는다는 L 의 뜻에서 왔다. R 의 E4 예측은 local conv 행이 teacher forcing 과 abs 출력이라 R 의 두 요소가 모두 없다는 데서 왔다.

### 5.2 Verdict per candidate

| 판정 | 조건 |
|---|---|
| 거짓 | 예측이 있는 실험 가운데 하나라도 예측과 반대 쪽의 표시가 났다. "반대 쪽" 은: 예측이 "다르지 않다" 인데 "더 옮긴다" 나 "덜 옮긴다" 가 남, 예측이 "더 (덜) 옮긴다" 인데 "다르지 않다" 나 반대 방향이 남. E7 의 예측은 cos(Δq, p) 가 0.3 아래이거나 이어짐 차가 0 이하일 때 반대 쪽이다. E1 은 "다르지 않다" 나 "C 가 덜 국소" 일 때 반대 쪽이다. E2 는 (가) 와 (나) 가 모두 "다르지 않다" 일 때 반대 쪽이다 |
| 남는다 | 예측이 있는 실험 가운데 읽은 것 모두에서 예측이 맞았고, 판정의 핵심 행 (L 은 E4, V 는 E3, R 은 E6) 을 읽었다 |
| 가르지 못함 | 그 밖 (가르지 못함 표시는 반대 쪽으로 세지 않는다. 핵심 행이 gate 를 넘지 못하면 이 칸) |

- 문장 (seed 하나, 예비): "남는다" 이면 "X 후보는 이 시험들과 어긋나지 않는다 (seed 하나)", "거짓" 이면 "X 후보는 E<n> 과 맞지 않는다 (seed 하나)" 로 쓰고 어긋난 실험을 적는다. 논문에서 이론으로 쓰는 것은 남은 후보뿐이고, 남은 후보가 둘 이상이면 함께 적는다.
- 새 행이 gate 를 넘지 못하면 그 행의 표시는 "읽지 않음 (<행> 의 gate)" 이고, 그 행을 예측으로 쓰는 후보의 판정에서 뺀다. 학습 발산은 gate 를 넘지 못한 것으로 센다. host 의 사고는 같은 seed 로 한 번 다시 한다.

### 5.3 E5 and the rest (서술)

- E5 는 세 후보 모두에 대한 대조다. L 과 R 은 "다르지 않다" 를 예측한다. V 는 E5 에 예측을 하지 않는다: 여러 frame 은 접선의 정보를 담지만 위치 갱신에 곧게 쓰지 않으므로 V 의 좁은 꼴 ("p 를 위치 갱신에 곧게 쓴다") 로는 "다르지 않다" 이고, 넓은 꼴 ("접선의 정보가 있으면 된다") 로는 "덜 옮긴다" 다.
- E5 가 "덜 옮긴다" 이면: L 과 R 은 5.2 대로 거짓이 되고, V 에는 "넓은 꼴과 맞다" 를 서술로 적는다. E5 가 "다르지 않다" 이면 V 의 좁은 꼴과 맞다고 서술로 적는다.
- 2.00 배와 2.48 배의 표시, E3 과 E6 의 C 대비 차, 대안 S 의 G 와 u, copy 의 u 는 서술로 적는다.

## 6 Cards, order, cost

### 6.1 Card rules

- 같은 행끼리 견주는 짝의 card 종류를 맞춘다.
  - E3 seed 0 은 C seed 0 과 같은 RTX 3090 Ti (GPU 0) 에서, E6 seed 0 은 M seed 0 과 같은 RTX 3090 Ti 에서 학습한다.
  - E5 와 E4 의 짝 B 는 seed 마다 학습 card 가 섞여 있다 (Coder 의 확인). E5 와 E4 는 서로 같은 RTX 3090 (GPU 1) 에서 학습한다.
- 평가 (u, gate, E2, copy) 는 모두 RTX 3090 Ti 다 (mid4 후속 7.2 와 같음). 저장 행 (B, C, M) 의 평가 file 은 다시 내지 않는다.
- E1 과 E7 은 CPU (fp32) 다. 저장 checkpoint 를 같은 code 로 읽는다.

### 6.2 Order

| card | 차례 |
|---|---|
| GPU 0 (RTX 3090 Ti) | E3 s0 → E6 s0 → 평가 (E3, E6, E5, E4, E2, copy) |
| GPU 1 (RTX 3090) | E5 s0 → E4 s0 |
| CPU | E1, E7 (code V 뒤 곧) |

- E5 와 E3 을 먼저 한다 (Lab 의 차례). code 가 가장 적게 바뀌는 행들이다 (E5 는 기존 명령의 num_hist, E3 은 recipe split 의 R-TF-q network 에 C 의 loss).
- 평가는 학습 사이에 넣지 않고 GPU 0 의 학습이 끝난 뒤 한꺼번에 한다. 다만 E3 과 E5 가 끝나면 그 둘을 먼저 평가해 V 의 핵심 행 (E3) 을 일찍 읽는다.

### 6.3 GPU time and memory (어림, Hardware 의 bench 로 고친다)

| 행 | 학습 시간 | GPU memory | 평가 |
|---|---|---|---|
| E5 (history 4, batch 24, TF32 와 bf16) | 1.5–3 시간 (B-mid2 는 history 1 로 약 40 분이었다. token 이 넷 배라 attention 이 커진다) | 8–16 GiB | 0.2–0.3 시간 |
| E3 (C 와 같은 recipe, p 없음) | 2.4–2.7 시간 (C 는 0.152 s/step) | 3–4 GiB | 0.3–0.5 시간 |
| E4 (local conv, B 의 recipe) | 0.7–1.5 시간 | 2–5 GiB | 0.2–0.3 시간 |
| E6 (M 과 같은 recipe, delta 출력) | 2.5–2.7 시간 (M 은 0.144–0.155 s/step) | 3.5–4 GiB | 0.3–0.5 시간 |
| E2 (평가만) | – | 4 GiB 안 | 0.5–1 시간 (seed 셋 × 변형 둘 × 크기 셋) |
| copy 의 u | – | – | 0.1 시간 |
| E1, E7 (CPU) | CPU 3–8 시간 (vector-Jacobian 곱 49 × 4 × episode 24 × checkpoint 아홉) | – | – |
| 합 (seed 0) | GPU 7–10 시간 (두 card 로 나누면 약 6 시간), 평가 2–3 시간 | | 0 CU |

### 6.4 More seeds

- GPU 가 남으면 seed 1 을 더한다. 차례는 핵심 행이 먼저다: E3, E6, E4, E5. seed 를 더하면 mid4 후속 4.3 의 두 seed 문장 꼴로 적는다 (같은 표시면 "(두 seed)", 하나가 가르지 못함이면 "(seed 하나, 예비, seed k 는 가르지 못함)", 반대 표시면 "가르지 못함 (seed 사이에 다름)"). 5.2 의 판정은 두 seed 문장의 표시로 다시 낸다.

## 7 Checks

| Check | 통과 | 넘지 못하면 |
|---|---|---|
| V-one-change | 새 행의 config 가 견주는 행의 config 와 3.2 의 "홀로 바꾼 것" 과 그에 따르는 칸 (seed, 시각, card, parameter 수) 만 다르다 | 고친다 |
| V-hist (E5) | B 의 명령과 num_hist 만 다르고, window 가 frame 다섯 (history 4 + 다음 frame) 이다 | 고친다 |
| V-nop (E3) | E3 의 network 에 p 가 들어가는 길이 없다 (입력 차원 394 = 384 + 10). C 의 loss 에서 p 항을 뺀 것 말고 같다 | 고친다 |
| V-delta (E6) | E6 의 출력이 z + head(·) 이고, head 를 0 으로 놓으면 copy 와 bit 같다. head 밖은 M 과 같은 module 이다 | 고친다 |
| V-conv (E4) | E4 의 mixing 이 3×3 이웃만 쓴다 (한 층에서 먼 token 을 바꾸면 그 층의 출력이 바뀌지 않는다). block 수와 receptive field 를 적는다 | 고친다 |
| V-jac (E1) | 작은 model 에서 vector-Jacobian 곱으로 낸 J_ij 가 유한 차분과 상대 1e-3 안. 같은 입력에서 두 번 내면 bit 같다 | 고친다 |
| V-swap (E2) | 바꾸지 않은 rollout 을 E2 의 code 로 내면 저장된 C 의 평가와 같다 (token 평균 상대 1e-5) | 고친다 |
| V-card | 4.1 과 E2 의 평가가 모두 RTX 3090 Ti 다 | 다시 평가한다 |

## 8 Videos

- 칸: GT | B | M | C | E3 | E6 | E4 | E5, 4.2 배와 2.48 배의 row 0 과 50, 범위 안 1.00 배의 row 0. 앞 설계의 법 (같은 decoder 쌍, 칸 224 px, 13 frame, label 영문, step 4, 8, 12 의 PNG). 새 행은 seed 0, 저장 행은 앞 영상과 같은 seed.
- E2 의 판: C seed 1 의 4.2 배 row 0 에서 GT | C | C (가) | C (나).
- Analyst 가 볼 것: E3 와 E6 의 4.2 배 천이 C 쪽인가 M 쪽인가. E4 가 B 보다 V 꼴을 지키는가. E2 에서 p 를 바꾸면 천이 어떻게 달라지는가.

## 9 Predictions (Designer, 값 전, Analyst 가 기록한다)

Paper 가 후보마다 적은 예측표는 이 설계를 쓸 때 Designer 에게 오지 않았다. 아래는 Designer 의 예측이다. Paper 의 표가 오면 값 전에 새 절로 옮긴다.

| # | Quantity | 예상 |
|---|---|---|
| 1 | 새 행 넷이 모두 gate 를 넘는다 | 60 % (E4 가 가장 위험) |
| 2 | E3 가 C 보다 "더 옮긴다" (4.2 배) | 45 % |
| 3 | E6 가 M 보다 "덜 옮긴다" (4.2 배) | 35 % |
| 4 | E4 가 B 보다 "덜 옮긴다" (4.2 배) | 40 % |
| 5 | E5 가 B 와 "다르지 않다" (4.2 배) | 55 % |
| 6 | E1 에서 "C 가 더 국소" | 25 % |
| 7 | E7 에서 C 의 4.2 배 cos(Δq, p) 가 0.5 이상 | 60 % |
| 8 | L 이 "남는다" | 15 % |
| 9 | V 가 "남는다" | 25 % |
| 10 | R 이 "남는다" | 15 % |
| 11 | 세 후보 모두 "거짓" 이나 "가르지 못함" | 50 % |

- 까닭: recipe split 에서 p 를 빼면 작은 쪽에서 더 옮겼다 (한 seed). 4.2 배는 그 시험에서 갈리지 않았다. 10월 실험에서 출력만 delta 로 바꾼 것은 teacher forcing 에서 거의 효과가 없었다. rollout 학습과의 조합은 시험한 적이 없다. PT-C 의 core 는 attention 이라 Δq 가 국소에 기댈 까닭이 꼴에는 없다.

## 10 Limits

1. 판정 크기 4.2 배는 mid4 후속의 값을 보고 골랐다. 판정은 새 행의 값으로 낸다.
2. 각 새 행은 꼴의 한 칸만 바꾸려 했지만 따라 바뀌는 칸이 있다 (E3 의 입력 Linear 폭, E6 의 head, E4 의 parameter 수와 속도). V-one-change 가 그 칸을 적는다.
3. seed 하나다. 견주는 저장 행은 세 seed 다. 새 행의 seed 사이 흔들림은 모른다.
4. E4 는 B 의 정밀도 (TF32, bf16) 로 학습한다. 10월의 conv arm (fp32, Cloth Move 데이터) 과 data 와 정밀도가 다르다.
5. E2 는 학습 때 본 적 없는 입력을 넣는 시험이다 (4.3).
6. "국소" (E1) 는 one step 의 미분으로 본 값이다. rollout 을 거치면 의존 범위가 넓어진다.
7. 후보 셋 밖의 설명 (대안 S, 작은 반응) 은 판정하지 않는다.
8. cloth 하나, 크기 축 하나다.

## 11 Requests

- Coder: E5 의 명령 (num_hist 4), E3 의 trainer (recipe split R-TF-q network + C 의 자기 출력 loss), E4 의 predictor (10월 `LocalConv` 를 B 의 trainer 에), E6 의 trainer (M 의 trainer 에 delta 출력), 평가 (mid4 후속의 평가 길에 새 행), E1 (vector-Jacobian 곱), E2 (p 바꿈, 평가 길), E7, copy 의 u, report (4절의 표, 5절의 판정과 문장), 영상, 7절의 시험. 통과한 file 은 고치지 않고 새 판으로 쓴다. 값 전에 알릴 것: 새 행의 parameter 수, E4 의 receptive field, E5 의 window 수, 각 행의 bench.
- Engineer: 기준 file, code V, 값 V. Hardware: card 의 배치 (6.1, 6.2), bench, 실행. Analyst: 예측 1–11 의 기록, 봉인 script (새 run 의 값 전), 봉인된 읽기, 영상 분석. Paper: 후보마다의 예측표가 있으면 Lab 을 거쳐 Designer 에게 (값 전에 절로 옮긴다).
- Designer: 값 전의 물음에 절로 답하고, V 와 봉인 뒤에 `result.md` 를 쓴다.

## 12 Paper's prediction table (2026-12-08T02:35:47 UTC, Lab 이 전함, 새 run 의 값 전)

Paper 가 Lab 에 보낸 표를 옮긴다 (L / V / R 의 차례, Paper 가 쓴 말). 판정은 5.1 과 5.2 를 쓴다. 이 절은 판정 규칙을 바꾸지 않는다. Paper 의 표는 결과 때 서술로 견준다 (12.3).

### 12.1 The table as sent

| 실험 | L | V | R |
|---|---|---|---|
| E1 | PT-C 는 자기 자리에 기댑니다 | PT-C 는 p_i 에 기댑니다 | 차이 없음 |
| E2 | 이득이 줄어듭니다 | 이득이 사라집니다 | 변화가 적습니다 |
| E7 | (예측 없음) | PT-C 가 더 이어지고, OoD 에서 그 차가 커집니다 | (예측 없음) |
| E5 | 이득 | 이득 | 없음 |
| E3 | 줄어듭니다 | 사라집니다 | 남습니다 |
| E4 | 큽니다 | 작습니다 | 작습니다 |
| E6 | 작습니다 | 작습니다 | 이득 |

### 12.2 Paper's words read as the marks of section 4, and the cells that differ from 5.1

Paper 의 말을 4절의 표시로 옮기는 법 (값 전에 정함): 새 행 대 견주는 행에서 "이득" 과 "큽니다" 는 "X 가 덜 옮긴다", "작습니다" 와 "없음" 은 "다르지 않다" 나 가르지 못함 (0.10 에 닿지 않음), E3 대 C 에서 "남습니다" 는 "다르지 않다", "줄어듭니다" 는 D_E3 > 0 (E3 가 C 보다 더 옮김, 표시는 묻지 않음), "사라집니다" 는 "E3 가 더 옮긴다" 이고 u(E3) 가 M 의 세 seed 값 범위 안이나 그 위. E2 의 "줄어듭니다" 는 (가) 나 (나) 의 D_p2 > 0, "사라집니다" 는 "더 옮긴다" 이고 u 가 M 의 세 seed 범위 안이나 그 위, "변화가 적습니다" 는 (가) 와 (나) 가 모두 "다르지 않다".

| 실험 | 후보 | Paper | 5.1 | 같은가 |
|---|---|---|---|---|
| E1 | L | C 가 자기 자리에 기댐 | C 가 더 국소 (B 대비) | 같은 쪽. Paper 는 B 와의 견줌을 말하지 않았다 |
| E1 | V | C 가 p_i 에 기댐 | 예측 없음 | 다름. 12.3 의 서술 양 (P) 으로 적는다 |
| E1 | R | 차이 없음 (C 와 B 의 LS) | 예측 없음 | 다름. 판정에 쓰지 않고 서술로 적는다 |
| E2 | L | 이득이 줄어듦 | 예측 없음 | 다름. 섞기 (나) 는 token 사이의 짝을 바꾸므로 L 에도 뜻이 있다는 Paper 의 읽기다. 판정에 쓰지 않는다 |
| E2 | V | 이득이 사라짐 | 하나라도 "더 옮긴다" | Paper 가 더 센 예측 ("사라짐") 이다. 판정은 5.1 의 약한 조건 |
| E2 | R | 변화가 적음 | 예측 없음 | 다름. 4.3 의 한계 (학습한 network 는 p 로 학습했다) 때문에 5.1 은 R 의 예측을 두지 않았다 |
| E7 | V | C 가 더 이어지고 OoD 에서 차가 커짐 | 이어짐 cos 의 C − B 가 4.2 배에서 0.10 이상 | Paper 에 "OoD 에서 차가 커짐" 이 더 있다. 12.3 의 서술 양으로 적는다 |
| E5 | L | 이득 | 다르지 않다 | 다름 (반대). Paper 는 여러 frame 이 국소 운반의 정보를 준다고 읽는다 |
| E5 | V | 이득 | 예측 없음 (5.3 의 넓은 꼴은 "덜 옮긴다") | 5.3 의 넓은 꼴과 같다 |
| E5 | R | 없음 | 다르지 않다 | 같다 |
| E3 | L | 줄어듦 | 다르지 않다 | 다름 |
| E3 | V | 사라짐 | E3 가 더 옮긴다 | Paper 가 더 세다 ("사라짐") |
| E3 | R | 남음 | 다르지 않다 | 같다 |
| E4 | L | 큼 | E4 가 덜 옮긴다 | 같다 |
| E4 | V, R | 작음 | 다르지 않다 | 같은 쪽 ("작음" 이 0.10 에 닿지 않는 덜 옮김이면 가르지 못함으로 나올 수 있다) |
| E6 | L, V | 작음 | 다르지 않다 | 같은 쪽 |
| E6 | R | 이득 | E6 가 덜 옮긴다 | 같다 |

- 판정에서 갈릴 수 있는 곳: L 의 E5 와 E3. Paper 의 표대로면 E5 가 "덜 옮긴다" 이거나 E3 가 C 보다 더 옮겨도 L 은 맞다. 5.1 대로면 그 결과에서 L 은 거짓이다. 판정은 5.1 로 내고, 이 두 칸이 그렇게 나오면 result 에 "Paper 의 L 로는 맞음" 을 함께 적는다.

### 12.3 Narrative quantities added for Paper's cells

- E1, V 의 칸: C 의 출력 token i 에서 자기 p_i 의 몫 P_own = J_ii(p)² ÷ Σ_j (J_ij(q)² + J_ij(p)²) 와 4.2 의 P (모든 j 의 p 몫). "p_i 에 기댐" 은 P_own 이 자기 q_i 의 몫 J_ii(q)² ÷ (같은 분모) 보다 크고 그 차의 구간이 0 을 넘지 않을 때로 적는다 (서술).
- E7, V 의 칸: 이어짐 cos 의 C − B 를 범위 안 1.00 배와 4.2 배에서 내고, (4.2 배의 차) − (1.00 배의 차) 와 구간을 적는다. 양수이고 아래 끝 > 0 이면 "OoD 에서 차가 커짐" 이다 (서술).
- 결과 때: 실험과 후보마다 Paper 의 표와 맞는지 (12.2 의 옮김으로) 를 한 표로 적는다. 판정 (5.2) 은 바뀌지 않는다.

## 13 Answers before the values: E2, E7, E1, references, init, "remains" (2026-12-08T02:35:47 UTC, Analyst 의 물음 여섯과 Engineer 의 물음 여섯, 새 run 의 값 전)

Engineer 의 기준 file (`results/lab/shared/engineer/20261208_ptc_mechanism.md`, X1–X15) 과 Analyst 의 물음에 답한다. 5.1 의 예측과 문턱은 바뀌지 않는다. 13.6 은 5.2 의 "남는다" 를 더 좁게 읽는 정함이다.

### 13.1 E2 (Analyst 1, 2; Engineer 1)

- D_p2 는 같은 seed 의 짝이다: D_p2,k = u(바꾼 C seed k) − u(C seed k). 같은 episode 뽑기를 두 rollout 에 쓴다. 4.3 의 "ref 의 세 seed 값 모두" 조건은 쓰지 않는다 (짝이라 필요 없다).
- seed 하나의 표시: "더 옮긴다" 는 D_p2,k ≥ 0.10 이고 아래 끝 > 0. "다르지 않다" 는 \|D_p2,k\| < 0.05 이고 구간이 −0.10 … +0.10 안. "덜 옮긴다" 는 D_p2,k ≤ −0.10 이고 위 끝 < 0. 그 밖은 가르지 못함.
- 변형 하나 ((가) 또는 (나)) 의 말: "더 옮긴다" 는 seed 둘 이상이 "더 옮긴다" 이고 "다르지 않다" 나 "덜 옮긴다" 인 seed 가 없을 때. "다르지 않다" 는 seed 둘 이상이 "다르지 않다" 이고 "더 옮긴다" 인 seed 가 없을 때. 그 밖은 가르지 못함. 5.2 의 E2 반대 쪽 ("(가) 와 (나) 가 모두 다르지 않다") 은 이 변형의 말로 읽는다.

### 13.2 E7 (Analyst 3, 4; Engineer 2)

- seed 하나의 값은 token, step, episode 에 걸친 중앙값이다. 판정에 쓰는 값은 C 의 세 seed 값의 평균 (B 는 seed 1–3 의 epoch 15, M 은 세 seed) 이다. 구간은 적기만 하고 조건에 쓰지 않는다.
- cos(Δq, p) (4.2 배): 0.5 이상이고 (1.00 배의 평균 − 4.2 배의 평균) ≤ 0.2 이면 예측대로. 0.3 아래면 반대 쪽. 그 밖 (0.3 이상 0.5 아래, 또는 떨어짐이 0.2 를 넘음) 은 그 칸의 가르지 못함.
- 이어짐 cos 의 C − B (4.2 배, 평균의 차): 0.10 이상이면 예측대로, 0 이하면 반대 쪽, 그 사이는 가르지 못함.

### 13.3 E1 (Engineer 3, 4)

- channel: 모든 행에서 출력과 입력 모두 visual 384 channel 만 쓴다. C 는 q 의 앞 384 차원 (token) 의 Δq 를 q 의 앞 384 차원 (와 P 를 낼 때 p 의 앞 384 차원) 으로 미분한다. B 와 M 은 다음 visual token 에서 입력 visual token 을 뺀 값을 입력 visual token 으로 미분한다. proprio 와 action 칸은 넣지 않는다.
- 공간: 모든 행을 C 의 표준화 공간 (mid4 통계 29ad454f) 에서 낸다. M 은 이미 그 공간이다. B 는 J 를 그 공간으로 옮긴다: J_std = S⁻¹ J S (S 는 그 통계의 표준편차의 대각). random 방향은 이 공간의 384 차원에서 뽑고 (출력 token 하나마다 넷, `default_rng(0)`), 모든 행에 같은 방향을 쓴다.
- 표시의 양: LS 는 seed 마다 episode 와 출력 token 의 평균이고, 행의 값은 세 seed 의 평균이다. LS_C − LS_B 의 구간은 같은 episode 뽑기를 여섯 model (C 셋, B 셋) 에 쓴 차의 bootstrap 이다. 4.2 의 "C 의 세 seed 값이 모두 B 의 세 seed 값보다 크다" 조건도 함께 쓴다.

### 13.4 Reference values and checkpoints (Engineer 5)

- 기준 B 의 값은 mid4 와 같다: gate 를 넘은 seed 1, 2, 3 의 seed 값 평균이고, seed 값은 앞 설계 14.1 대로 seed 1 은 epoch 15 하나, seed 2 와 3 은 epoch 14 와 15 의 평균이다. C 와 M 은 세 seed 의 seed 값 (checkpoint 다섯의 평균) 평균이다.
- 새 행의 seed 값: E5 와 E4 는 checkpoint 둘 (57,750, 61,875) 의 평균, E3 과 E6 은 다섯의 평균이다.
- 4.1 의 구간은 mid4 13.1 대로 범위 밖 set 을 먼저, 끝 크기 set 을 다음에 뽑는다 (Analyst 5). E1 과 E7 의 bootstrap 은 크기와 양마다 `default_rng(0)` 을 새로 연다.

### 13.5 E3's initial weights (Engineer 6)

- 맞다. action embedding 과 core 는 C seed 0 과 bit 같아야 한다. 입력 Linear (C 는 798 → 394, E3 은 394 → 394) 와 출력 Linear (C 는 394 → 788, E3 은 394 → 384) 는 폭이 달라 다르다. V-one-change 에 이 두 칸을 적는다.

### 13.6 "Remains" (Analyst 6)

- 5.2 의 "남는다" 는 핵심 행 (L 은 E4, V 는 E3, R 은 E6) 의 표시가 그 후보의 예측대로일 때만이다. 핵심 행이 가르지 못함이면, 다른 실험이 모두 맞아도 "가르지 못함" 이다. 나머지 실험은 5.2 대로 반대 쪽이면 거짓, 가르지 못함이면 세지 않는다.

## 14 Candidate F: a latent force that depends on the velocity (2026-12-08T02:41:33 UTC, 사용자의 말 (사용자 요청) (Paper 를 거쳐), Lab 의 부탁, 새 run 의 값 전)

1–13절의 판정, 문턱, 예측은 바뀌지 않는다. 이 절은 후보 F 와 그 시험 F1, F2 를 더한다.

### 14.0 Exposure

- 후보 F 는 Paper 가 이미 나온 값 셋을 보고 맞춰 본 뒤에 세웠다 (Lab 의 알림). (가) cloth: 힘이 위치와 action 만 받는 판 (LC6-patch 의 PT-A, PT-B, dissipative 설계의 F) 은 모두 범위 안 gate 를 넘지 못했고 PT-C 만 넘었다. (나) collision: D-B 는 G-c 를 넘지 못했고 D-F (힘을 자유 f(q, p) 로 바꿈) 는 넘었다. (다) parabola: B 와 F 가 다르지 않았다. Designer 도 이 셋을 모두 본 뒤다.
- 이 셋은 F 의 판정에 쓰지 않는다. F 의 판정은 새로 하는 F1, F2 와 1–13절의 새 행 (E3, E6, E4, E2) 의 값으로만 낸다.

### 14.1 The candidate

- 실제 상태 x 가 m ẍ = F(x, u) 를 따르고 token 이 q = φ(x) 이면, q̈ = J(x) F / m + Γ(q)[q̇, q̇] 다 (J 는 φ 의 Jacobian, Γ 는 encoder 가 휜 데서 오는 항이고 속도의 제곱에 비례한다).
- 이 때문에 token 공간에서 q 를 움직이는 힘은 위치만의 함수 −∂V/∂q 가 될 수 없다. 분리형 Hamiltonian T(p) + V(q) (PT-A, PT-B) 는 둘째 항을 담지 못한다.
- V (접선) 와의 관계: F 는 V 를 좁힌 판이다. PT-C 는 (q, p) 를 받아서, 접선 (p) 이 휜 곡면에서 어떻게 돌아가는지 (Γ 의 항) 까지 함께 배운다는 주장이다.

| 후보 | 주장 | 이 설계에서 뜻하는 것 |
|---|---|---|
| F (속도에 의존하는 latent 힘) | token 공간의 힘에 속도의 제곱 항이 있다. 그 항을 표현하는 predictor 만 cloth 의 범위 안을 맞추고, 그 구조가 범위 밖의 크기도 지킨다 | 실제 token 궤적의 q̈ 를 속도의 제곱 항이 더 설명한다 (F1). PT-B 에 p 에 의존하는 힘을 더하면 범위 안 gate 를 넘는다 (F2) |

### 14.2 F1: fitting q̈ on real token trajectories (CPU, no training)

- 궤적: 실제 frame 의 표준화 token (C 의 공간: cloth 는 mid4 통계 29ad454f, 아홉 크기 조건은 LC6-patch 의 통계, parabola 는 PW-patch 의 저장 token 과 그 통계). model frame (raw 다섯 간격) 의 열에서 Savitzky–Golay (창 5, 2 차, 가운데) 로 q̇ 와 q̈ 를 낸다. 창이 들어가지 않는 처음과 끝의 frame 둘씩은 뺀다.
- 좌표: token 은 그 공간에서 PCA 로 줄인다. PCA 는 맞춤 episode 의 token 으로 내고, 앞 K = 16 성분을 쓴다 (값 전에 고정). action 은 30 차원을 맞춤 episode 의 PCA 앞 8 성분으로 줄인다 (parabola 는 action 이 없다). 모든 token 이 같은 함수를 쓴다 (token 의 자리는 넣지 않는다).
- 맞추는 함수 (ridge, 값 전에 고정):

| 판 | feature |
|---|---|
| (a) 위치와 action | 1, q (16), u (8), q⊗q 의 위 삼각 (136), q⊗u (128) |
| (a′) 감쇠까지 | (a) + q̇ (16) |
| (b) 속도의 제곱까지 | (a′) + q̇⊗q̇ 의 위 삼각 (136) |

  - F 의 주장에 맞는 양은 (b) 가 (a′) 보다 더 설명하는 몫이다. (a′) 를 두는 까닭: 속도의 선형 항 (마찰, 감쇠) 의 몫을 속도의 제곱 항과 가른다.
  - feature 는 맞춤 episode 에서 낸 평균과 표준편차로 표준화한다. 목표 q̈ (16 차원) 도 같다.
- 과적합을 막는 규칙: λ 는 맞춤 episode 안에서 episode 단위 5 겹 교차 검증으로 고른다 (격자 10⁻³, 10⁻², …, 10³, 판마다 따로). 설명력은 맞춤에 쓰지 않은 episode 로만 낸다. feature 의 수 (최대 441) 는 맞춤 sample 수 (token × frame × episode, 수백만) 의 1 % 아래다.
- episode: cloth mid4 는 mid4 학습 목록에서 크기마다 100 개 (번호 차례의 앞 100) 로 맞추고, 범위 안 네 크기의 test 각 100 개에서 값을 낸다. 아홉 크기는 all9 학습 목록에서 크기마다 45 개로 맞추고, 아홉 크기의 test 로 낸다. parabola 는 학습 video 400 개 (번호 차례의 앞 400) 로 맞추고, ID 평가 video (group ID 176) 로 낸다.
- 양: 맞춤에 쓰지 않은 episode 의 R² (16 차원의 분산 가중 평균) 를 판마다 낸다. ΔR²_vel = R²(b) − R²(a′). 구간은 episode bootstrap (`default_rng(0)`, 10,000 번, 95 %).
- 표시:

| 표시 | 조건 |
|---|---|
| 속도 항이 크게 더한다 | ΔR²_vel ≥ 0.05 이고 아래 끝 > 0 |
| 속도 항이 작다 | ΔR²_vel < 0.02 이고 위 끝 < 0.05 |
| 가르지 못함 | 그 밖 |

- F 의 예측: cloth 의 두 조건 (mid4, 아홉 크기) 모두 "크게 더한다", parabola 는 "작다". cloth 와 parabola 의 차 ΔR²_vel(cloth mid4) − ΔR²_vel(parabola) 는 0.03 이상이다 (서술 양, 구간을 함께 적는다).
- 서술: 범위 밖 4.2 배의 test 에서도 같은 맞춤 (범위 안의 계수) 의 ΔR²_vel 을 적는다. R²(a), R²(a′), R²(b) 의 값 자체도 적는다 (전체 설명력이 낮으면 ΔR² 의 뜻이 약하다).

### 14.3 F2: PT-B with a force that depends on the velocity (GPU, cloth mid4)

| 행 | 꼴 | 출처 |
|---|---|---|
| F2a | PT-B (quadratic T, V 의 transformer) 의 두 kick 에 힘 f_i(q, p, u) 를 더한다: p ← p − ½(∇_{q_i} V − f_i). f_i = MLP([h_i, p_i]), h_i 는 V 의 transformer 의 출력 token i (394), MLP 는 778 → 1,024 → 384 (tanh), 마지막 층의 처음 weight 0 | dissipative 설계의 F arm (`results/lehami_diss/dh_models.py`, f(q, u) = Linear(h_i)) 에 p_i 입력을 더한 판 |
| F2b | 같은 kick 에 f_i = g_i(q, u) − Γ_i(q)[v_i, v_i] 를 더한다. v_i = ∂k/∂p_i (quadratic T 의 속도). g_i = Linear(394 → 384)(h_i). Γ_i(q)[v, v] = C_i(q) · ((W v)²): W 는 64 × 384 의 배우는 행렬 (모든 token 이 함께 씀), (W v)² 는 성분마다의 제곱 (64), C_i(q) = Linear(394 → 384 × 64)(h_i). g 와 C 의 처음 weight 0 | 같은 code 에 Γ 의 head 를 더함 |

- F2b 는 F 의 좁은 꼴이다: 속도에 의존하는 몫을 속도의 이차 형식 (rank 64) 으로만 허락한다. F2a 는 넓은 꼴이다 (p 에 어떤 꼴로든 의존함).
- recipe: C 와 같다 (mid4 목록, clip 13, 자기 출력 7 step, `lehami_loss` 의 q 와 p 항, lr 5e-5 warmup 611 뒤 cosine, 61,170 step, batch 8, fp32, dropout 0, checkpoint 다섯). 적분은 PT-B 의 leapfrog 에 f 를 kick 마다 그 자리의 (q, p) 로 낸다 (명시적. 속도에 의존하는 힘이라 symplectic 이 아니다).
- 처음 weight: PT-B 와 겹치는 부분 (V 의 transformer, L, s, action embedding) 은 같은 seed 의 PT-B 규칙으로 낸다. 더한 head 는 0 이라 처음 state 의 f 는 0 이다 (V-reduce: f = 0 의 평가가 같은 weight 의 PT-B 와 bit 같다. dissipative 설계와 같은 법).
- mid4 의 PT-B 는 없다. F2 의 견줌은 gate 의 수 (절대) 와 C 와의 u 다. f(q, u) 판 (dissipative 의 F) 은 아홉 크기 조건이라 같은 표에 넣지 않고 서술로 적는다 (그 판은 n_G3 0 / 5 였다).
- collision D-F 의 code (`results/phyworld_collision` 의 D-F: q 의 걸음은 ∂T/∂p, p 의 걸음은 자유 tanh MLP f(q, p)) 는 vector feature (token 하나) 위의 code 다. token 196 개와 V 의 transformer 를 쓰는 F2 의 바탕은 dissipative 설계의 code 다. Coder 가 D-F 의 f 의 꼴 (입력, 폭, 처음 weight) 을 읽어 F2a 의 MLP 와 다른 곳을 값 전에 알린다.

#### F2 marks and the F verdict

- gate: mid4 6.1 (checkpoint 다섯 가운데 넷 이상이 G1–G3). 학습 발산은 넘지 못한 것으로 센다.
- 4.2 배의 견줌 (gate 를 넘은 행만): 4.1 의 표시를 ref = C (세 seed) 로 쓴다.

| 판정 | 조건 |
|---|---|
| F 거짓 | F1 의 cloth mid4 가 "속도 항이 작다", 또는 F2a 와 F2b 가 모두 gate 를 넘지 못함, 또는 아래 14.4 의 예측과 반대 쪽인 표시가 남 |
| F 남는다 | F1 의 cloth mid4 가 "크게 더한다" 이고 F2b 가 gate 를 넘고, 14.4 의 예측이 있는 실험 가운데 읽은 것이 모두 맞음 |
| 넓은 꼴만 남는다 | F2a 는 gate 를 넘고 F2b 는 넘지 못함 (속도에 의존하는 힘은 맞지만 이차 형식의 꼴은 아니다). 나머지는 "남는다" 와 같음 |
| 가르지 못함 | 그 밖 |

- F 가 4.2 배의 이득까지 설명하는가 (F 가 남거나 넓은 꼴만 남을 때 덧붙이는 말): gate 를 넘은 F2 행 (F2b 를 앞에, 없으면 F2a) 의 4.2 배 표시가 C 와 "다르지 않다" 이면 "범위 밖의 이득까지 맞음", "더 옮긴다" 이면 "범위 안만 맞음 (그 꼴은 범위 밖의 이득을 내지 않음)", 그 밖은 "범위 밖은 가르지 못함". 이 말은 판정에 들어가지 않는다.
- F1 의 parabola 칸과 아홉 크기 칸은 판정에 쓰지 않고 서술로 적는다 (예측대로인지만 적는다).

### 14.4 F's predictions on the experiments of sections 3–5

F 는 V 의 좁은 판이라 V 와 같은 쪽을 예측한다.

| 실험 | F 의 예측 |
|---|---|
| E3 (C 에서 p 를 뺌) 대 C | E3 가 더 옮긴다 (속도를 모르면 Γ 의 항을 낼 수 없다) |
| E6 대 M, E4 대 B | 다르지 않다 (둘 다 p 가 없다) |
| E2 (가)(나) 대 C | 하나라도 "더 옮긴다" |
| E5 대 B | 예측 없음 (여러 frame 은 속도를 담지만 그 꼴이 이차 형식으로 쓰이는지는 모른다) |
| E1, E7 | 예측 없음 |

- 5.2 의 "반대 쪽" 의 법을 쓴다. F 의 핵심 행은 F2b (gate) 와 F1 의 cloth mid4 다 (13.6 의 법: 핵심이 예측대로일 때만 "남는다").

### 14.5 Cards, order, cost

- F2b 는 RTX 3090 Ti (GPU 0) 에서 학습한다 (4.2 배 u 를 견주는 C seed 0 과 같은 card 종류). F2a 는 RTX 3090 (GPU 1) 에서 학습한다. F2a 와 F2b 는 서로의 u 를 표시로 견주지 않는다 (gate 의 수만 나란히). 평가는 모두 RTX 3090 Ti 다.
- 차례 (Lab 의 결정, F2 는 E3, E5 다음): GPU 0 은 E3 → F2b → E6, GPU 1 은 E5 → F2a → E4. CPU 는 E1, E7, F1 을 함께 돌린다. 6.2 의 차례에서 E6 과 E4 가 F2 뒤로 밀린다.

| 행 | 학습 시간 | GPU memory | 평가 |
|---|---|---|---|
| F2a | 12–16 시간 (dissipative 의 F arm 은 같은 step 수로 RTX 3090 에서 13.8 시간이었다. autograd 로 ∂V/∂q 를 낸다) | 6–14 GiB (Hardware 의 bench 로 고친다) | 0.3–0.5 시간 |
| F2b | 12–17 시간 (Γ 의 head 가 더해진다) | 6–16 GiB | 0.3–0.5 시간 |
| F1 | CPU 1–3 시간 (PCA, SG, ridge 의 교차 검증) | – | – |
| 합 | GPU 약 28 시간 (두 card 로 나누면 약 15 시간), 0 CU | | |

- 시간 규칙: F2 의 bench 로 학습 시간이 24 시간을 넘으면 Lab 에 알리고 시작하지 않는다 (batch 를 바꾸지 않는다).

### 14.6 Checks added

| Check | 통과 | 넘지 못하면 |
|---|---|---|
| V-reduce-F2 | f 의 head 가 0 일 때 F2a, F2b 의 one step 이 같은 weight 의 PT-B 와 bit 같다 | 고친다 |
| V-gamma (F2b) | Γ_i(q)[v, v] 가 v 의 이차 형식이다: 같은 q 에서 Γ[2v] = 4 Γ[v] (상대 1e-6) 이고, f 의 p 에 대한 의존이 Γ 를 거쳐서만 있다 (g 는 p 에 의존하지 않는다) | 고친다 |
| V-sg (F1) | SG 의 q̇, q̈ 가 알려진 이차식 열에서 정확하다 (상대 1e-10). F1 의 맞춤 episode 와 값을 내는 episode 가 겹치지 않는다 | 고친다 |
| V-ridge (F1) | λ 의 선택이 맞춤 episode 안에서만 이루어진다 (값을 내는 episode 의 값이 선택 code 에 들어가지 않는다) | 고친다 |

### 14.7 Predictions (Designer, 값 전, 14.0 의 단서를 본 뒤, Analyst 가 기록한다)

| # | Quantity | 예상 |
|---|---|---|
| 12 | F1 의 cloth mid4 가 "속도 항이 크게 더한다" | 35 % |
| 13 | F1 의 parabola 가 "속도 항이 작다" | 55 % |
| 14 | F2a 가 gate 를 넘는다 | 45 % |
| 15 | F2b 가 gate 를 넘는다 | 30 % |
| 16 | F 가 "남는다" (넓은 꼴만 남음은 넣지 않음) | 15 % |
| 17 | gate 를 넘은 F2 행이 있으면, 그 행의 4.2 배 표시가 C 와 "다르지 않다" | 35 % |

- 까닭: cloth 의 token 궤적은 접힘과 접촉이 많아 q̈ 가 SG 로 잘 정해지지 않을 수 있고, 16 차원의 이차 맞춤은 전체 설명력이 낮을 수 있다. dissipative 의 F arm (f(q, u)) 은 G2 는 넘고 G3 (one step 의 token 오차) 에서 실패했다. one step 의 실패가 힘의 꼴의 몫인지 Hamiltonian 의 다른 부분 (quadratic T, leapfrog) 의 몫인지 모른다.

### 14.8 Limits added

9. F 는 이미 나온 값 셋을 보고 세운 후보다 (14.0).
10. F1 은 16 차원의 PCA 와 이차 ridge 로 본 값이다. 다른 좌표나 함수에서는 ΔR²_vel 이 다를 수 있다. 좌표와 함수는 값 전에 고정했다.
11. F2b 의 이차 형식은 rank 64 로 제한했다. 실제 Γ 의 rank 가 더 크면 F2b 는 F 의 좁은 꼴을 다 담지 못한다.
12. F2 는 mid4 의 PT-B 없이 gate 의 수와 C 와의 u 로만 읽는다. PT-B 에서 무엇이 바뀌었는지는 아홉 크기 조건의 PT-B 와 dissipative F 의 값을 서술로 함께 적어 본다.

### 14.9 Requests added

- Coder: F1 (SG, PCA, ridge 와 교차 검증, 세 data), F2a 와 F2b (dissipative 의 F code 를 고치지 않고 부르는 새 file), 평가와 report 에 F2 행, 14.6 의 시험. 값 전에 알릴 것: F2a, F2b 의 parameter 수, collision D-F 의 f 와 다른 곳, F2 의 bench, F1 의 sample 수와 parabola token 의 출처.
- Engineer: 기준에 14절. Hardware: 14.5 의 차례와 bench. Analyst: 예측 12–17 의 기록, 봉인 script 에 F 의 판정.

## 15 E5's window and loss (2026-12-08T03:19:00 UTC, Coder 의 알림, 새 run 의 값 전)

- Coder 의 사실: E5 의 parameter 는 20,202,114 (B 19,964,562 에 자리 표 3 × 196 × 404 가 더해짐), E3 은 19,777,992 (C 20,080,968), E3 의 action embedding 과 core 는 C mid4 s0 과 bit 같다 (13.5 와 같음). E5 의 window 는 frame 다섯 (history 4 + 다음 하나) 으로 152,000 개 (B 는 frame 둘, 209,000 개) 다.
- E5 의 학습 loss: DINO-WM 의 원래 꼴대로 history 의 네 자리 모두에서 다음 frame 을 teacher forcing 으로 맞춘다 (frame-causal mask). 받는다. 이것은 num_hist 를 바꾸면 따라 바뀌는 칸이다 (V-one-change 에 적는다: window 하나의 목표 frame 이 넷, window 수가 0.73 배).
- E5 의 평가 rollout: 맥락은 실제 frame 0–3 이고, step 4 부터 마지막 frame 넷의 창을 밀어 간다. 받는다. B 의 평가는 실제 frame 3 하나에서 시작한다 (history 1). 두 행의 rollout 은 같은 step 4–12 를 낸다.

## 16 Force against time evolution: the 2 × 2 (T1) and the two-step composition (T2) (2026-12-08T03:19:00 UTC, 사용자의 말 (사용자 요청) (Paper 를 거쳐), Lab 의 부탁, 새 run 의 값 전)

1–15절의 판정, 문턱, 예측은 바뀌지 않는다.

### 16.0 Exposure and background

- 머리말에 더하는 줄 (Lab 의 부탁): 사용자가 2026-12-05 에 (사용자 요청) 라고 한 뒤로 PT-A, PT-B 는 새 설계에서 뺐다. 14절의 F2 와 이 절의 T1 은 사용자가 Hamiltonian 구조를 다시 시험하라고 넘긴 일 ((사용자 요청), (사용자 요청)) 이라 진행한다.
- 이 절도 mid4 후속과 solver step 의 값을 본 뒤에 썼다. solver step (`../20261202_lehami_solver_step/result.md`, LeHami 가 전한 판 fa2f3cba): 1 step 으로 학습한 PT-A, PT-B 를 평가 때만 2, 4, 8 step 으로 나눴다. 실제 frame 과의 오차는 커지지 않았고 (A_m 은 모든 run 에서 1.01 이하, cloth 의 PT-B seed 0 은 A_8 0.50 으로 줄었다), 나눈 예측은 1 step 예측과 달랐으며 (PT-B 의 g_8 0.41–0.84), 2 차 수렴이 보이지 않았다 (c 1.4–3.4). LeHami 는 이 결과를 "평가 때만 나누면 차이가 나지 않았다" 로 전했다. 이 설계는 그 file 의 수로 적는다. 평가 때만 나누는 판은 이미 있으므로 T1 에 넣지 않는다. T1 의 새 칸은 학습 때부터 나누는 판이다.
- dissipative (`../20261202_lehami_dissipative_cloth/result.md`, LeHami 가 전한 판 4834d203): PT-B 에 감쇠 D 나 힘 F(q, u) 를 더해도 n_G3 = 0 이었다. 그 결과가 남긴 후보는 kick–drift–kick (KDK) 의 꼴이다. 16.2b 가 F2 와 T1 을 함께 읽어 이 몫을 가른다.
- T saturation 의 결과 (LeHami): quadratic T 의 위치 갱신은 p 에 선형이다. F2b 의 v = ∂k/∂p 는 p 에 선형이고 Γ[v, v] 는 p 의 이차식이므로 두 사실은 부딪히지 않는다.
- Lab 이 전한 단서: LeWM encoder 로 frameskip 1 에서 학습한 LC 도 gate 를 넘지 못했다. 2026-12-05 에 사용자가 PT-A, PT-B 를 더 보지 않기로 했었다. 이 절은 사용자의 새 요청으로 Hamiltonian 판을 다시 학습한다.
- 물음: Hamiltonian 판이 cloth 의 범위 안을 맞추지 못한 몫이 힘의 꼴 (위치만의 힘, 14절의 F) 에 있는가, 시간 전개의 꼴 (frame 한 간격 (raw 다섯) 을 leapfrog 한 step 으로 건넘) 에 있는가. PT-C 는 frame 한 간격을 건너는 map 을 곧게 배운다.
- 후보 T (시간 전개): frame 한 간격을 한 step 으로 건너는 적분이 실패의 몫이다. 학습 때부터 간격을 잘게 나누면 위치만의 힘도 범위 안을 맞춘다.

### 16.1 T1: the 2 × 2 (GPU, cloth mid4)

| 칸 | 힘 | 시간 전개 (학습과 평가 모두) | 새 학습 |
|---|---|---|---|
| T1-q1 | 위치만: PT-B 의 −∂V/∂q 에 f_i(q, u) = Linear(394 → 384)(h_i) 를 더함 (dissipative 설계의 F arm 과 같은 꼴) | leapfrog 1 step | 한다 (mid4 에는 없다) |
| T1-q8 | 같다 | leapfrog m substep (m 은 16.3, 기본 8). 한 substep 의 시간 폭은 1/m | 한다 |
| F2a (있음) | 위치와 p: 14.3 의 f_i(q, p, u) | leapfrog 1 step | 하지 않는다 (14.3 의 run 을 쓴다) |
| T1-p8 | F2a 와 같다 | leapfrog m substep | 한다 |

- 위치만의 칸에 PT-B 의 −∂V/∂q 만이 아닌 f(q, u) 를 더한 판을 쓰는 까닭: F2a 와 그 판은 f 의 입력에 p_i 가 있는지 하나만 다르다 (head 의 폭은 F2a 가 MLP 로 더 크다. 한계에 적는다).
- substep 의 법: 한 substep 은 PT-B 의 leapfrog (kick ½ · Δt/m, drift Δt/m, kick ½ · Δt/m) 에 f 를 kick 마다 그 자리의 (q, p) 로 낸다. m substep 을 차례로 밟아 한 frame 간격을 건넌다. 학습의 loss 와 평가는 frame 간격마다의 state 로만 낸다 (substep 사이의 state 는 loss 에 들어가지 않는다).
- recipe 는 14.3 과 같다 (C 의 recipe). 처음 weight 는 같은 seed 의 PT-B 규칙이고, 더한 head 는 0 이다. m = 1 판과 m = 8 판은 처음 weight 와 batch 차례가 같다.
- gate: mid4 6.1 에 V-frame 을 더한다 (아래). 4.2 배의 견줌: gate 를 넘은 칸만, 4.1 의 표시를 ref = C (세 seed) 로.
- V-frame (값 전, F2a, F2b 와 T1 의 모든 칸에 쓴다. 14.3 의 gate 도 이 조건을 더해 읽는다): PT-B 는 step 6 안팎부터 천이 번지고 조각났다 (사용자가 2026-12-01, 12-05 에 짚음). 천 pixel 의 비만으로 넘었다고 하지 않는다.
  - 자동: run-checkpoint 마다 범위 안 1.00, 0.60, 1.60 배의 row 0–9 의 rollout step 6, 9, 12 에서 decoder 가 그린 천의 mask 의 연결 성분 수를 센다. 넓이가 천의 5 % 이상인 성분만 센다. 같은 frame 의 실제 천 (Enc-Dec) 보다 성분이 많은 frame 의 몫이 30 % 를 넘으면 그 run-checkpoint 는 V-frame 을 넘지 못한다.
  - 눈: Analyst 가 지표를 보기 전에 run 마다 checkpoint 하나 (마지막) 의 위 episode 셋 (1.00, 0.60, 1.60 배의 row 0) 의 step 6, 9, 12 PNG 를 보고 "천이 조각남", "가장자리가 번짐 (천의 경계가 두 patch 넘게 흐림)", "꼴을 지킴" 가운데 하나를 frame 마다 적는다. 셋 가운데 둘 이상의 step 12 가 "조각남" 이나 "번짐" 이면 그 run 은 V-frame 을 넘지 못한다 (자동의 결과와 함께 적는다).
  - gate 를 넘는다는 것은 G1–G3 와 V-frame 을 함께 넘는다는 뜻이다. V-frame 만 넘지 못하면 "gate 의 수는 넘었으나 V-frame 에서 실패" 로 적는다.

### 16.2 T1 verdict (seed 하나, 예비)

칸마다 gate 를 넘는지 (다섯 가운데 넷 이상) 로 읽는다.

| 넘은 칸 | 적는 말 |
|---|---|
| F2a, T1-p8 만 (p 의 두 칸) | 힘의 꼴이 몫이다 (F 쪽). T 거짓 |
| T1-q8, T1-p8 만 (substep 의 두 칸) | 시간 전개가 몫이다. T 남는다. F 의 F2 판정에는 "1 step 의 적분 아래에서" 를 붙인다 |
| T1-p8 하나 | 둘 다 몫이다. T 남는다 (p 와 함께일 때) |
| 넷 모두 | 시간 전개도 힘의 꼴도 이 2 × 2 에서는 실패의 몫이 못 된다 (위치만, 1 step 도 넘음). T 거짓 |
| 하나도 없음 | 이 2 × 2 의 두 칸 (p, substep) 은 실패를 고치지 못한다. T 거짓 |
| 그 밖 (예: T1-q1 만, T1-q1 과 F2a) | 가르지 못함. 넘은 칸의 무늬를 적는다 |

- "F 쪽" 의 줄은 14절의 F 판정을 바꾸지 않는다. F 의 판정은 14.3 대로 낸다. T1 은 F 의 판정 문장에 단서를 붙인다: substep 의 두 칸만 넘으면 F2 의 실패 (있다면) 는 1 step 적분 아래의 실패라는 말을 붙인다.
- 넘은 칸의 4.2 배 표시는 서술로 적는다. 판정에 들어가지 않는다.
- 학습 발산은 넘지 못한 것으로 센다. host 의 사고는 같은 seed 로 한 번 다시 한다.

### 16.2b Reading F2 together with T1 (the KDK form)

F2 (14.3) 가 gate 를 넘지 못할 때 "속도 항이 없다 (F 의 몫)" 와 "KDK 꼴의 몫" 을 가르는 규칙이다. 14.3 의 F 판정 가운데 "F2a 와 F2b 가 모두 gate 를 넘지 못함" 의 줄은 이 표로 바꿔 읽는다 (값 전).

| F2a, F2b | T1-p8 | T1-q8 | F 의 판정과 문장 |
|---|---|---|---|
| 둘 다 넘지 못함 | 넘음 | 넘지 못함 | 가르지 못함. "속도에 의존하는 힘은 1 step 의 KDK 아래에서 맞지 않고, 학습 때부터 간격을 나누면 맞는다" (T 남는다 쪽) |
| 둘 다 넘지 못함 | 넘음 | 넘음 | 가르지 못함. "간격을 나누면 위치만의 힘도 맞는다. F2 의 실패는 1 step 적분의 몫이다" |
| 둘 다 넘지 못함 | 넘지 못함 | 넘지 못함 | 거짓 (KDK 꼴 안에서). "Hamiltonian 의 KDK 꼴 안에서는 속도에 의존하는 힘도, 간격을 나누는 것도 범위 안을 맞추지 못한다. 속도 항이 없어서인지 KDK 꼴 자체의 몫인지는 이 설계가 가르지 못한다" |
| 둘 다 넘지 못함 | 하지 않음 (16.3) | – | 거짓 (1 step 의 KDK 안에서). 같은 단서를 붙인다 |
| 하나라도 넘음 | – | – | 14.3 대로 |

- 문장의 "KDK 꼴" 은 분리형 T 와 kick–drift–kick 의 차례를 함께 가리킨다. 이 설계는 그 둘을 따로 바꾸지 않는다.

### 16.3 Cost and the number of substeps

- PT-B 꼴의 run 하나는 같은 step 수로 RTX 3090 에서 약 14 시간이다 (dissipative 설계의 F arm 13.8 시간). m substep 은 힘의 계산 (V 의 transformer 와 autograd) 이 m 배라서 학습 시간이 m 배 가까이 늘 수 있다 (8 substep 이면 run 하나에 수십 시간에서 백 시간 안팎). 마감 (다음 주) 안에 넣기 어렵다.
- m 의 정함 (값 전, bench 로만 정한다): Hardware 가 T1-q8 의 500 step bench 를 m = 8 로 낸다. 61,170 step 의 어림이 48 시간 이하면 m = 8. 넘으면 m = 4 로 bench 해 48 시간 이하면 m = 4. 넘으면 m = 2. m = 2 도 48 시간을 넘으면 T1-q8, T1-p8 을 하지 않고 Lab 에 알린다. 정한 m 을 두 칸에 같게 쓰고 기록한다. m 이 8 이 아니면 판정 문장의 "8 substep" 을 그 m 으로 쓴다.
- memory: substep 의 autograd 는 graph 를 m 배 길게 잡는다. bench 의 peak 이 card 의 memory 를 넘으면 substep 사이에서 gradient checkpointing 을 쓴다 (결과는 같은 수식이다. Engineer 가 같음을 본다).

| 칸 | 학습 시간 (어림) | GPU memory (어림) | card |
|---|---|---|---|
| T1-q1 | 12–16 시간 | 6–14 GiB | RTX 3090 (GPU 1, F2a 와 같은 card) |
| T1-q8 | m 에 따라 24–48 시간 (16.3 의 규칙 안) | 8–22 GiB | 먼저 비는 card |
| T1-p8 | 같다 | 8–22 GiB | 먼저 비는 card |
| 평가 | 칸마다 0.3–0.5 시간 | – | RTX 3090 Ti |

- 차례 (Lab 의 결정, F2 다음): GPU 0 은 E3 → F2b → E6 → T1-p8, GPU 1 은 E5 → F2a → E4 → T1-q1 → T1-q8. 앞 행이 늦어지면 Hardware 가 먼저 비는 card 에 다음 칸을 넣는다. card 종류가 칸 사이에서 다를 수 있다 (한계). 2 × 2 의 판정은 gate 의 수 (절대) 로 하므로 card 의 몫은 작다고 본다.

### 16.4 T2: the two-step composition (CPU, stored checkpoints)

- 대상: C seed 0–2, M seed 0–2, B seed 1–3 (epoch 15). set: 범위 안 1.00 배, 범위 밖 4.2 배 (2.48 배는 서술). episode 20 개씩 (row 0–19).
- 양: 시작 t = 3 … 10 마다 실제 맥락에서 낸 one step 예측 ẑ_{t+1} 과, 그 예측을 다음 입력으로 다시 넣은 two step 예측 ẑ_{t+2} (C 는 자기 state (q, p) 를 다음 입력으로, M 과 B 는 자기 출력 token 을 입력으로) 를 낸다. 오차는 C 의 표준화 공간의 visual token 196 × 384 에서 낸다 (13.3 과 같은 공간, B 는 표준화해 견줌).
  - e1 = ‖ẑ_{t+1} − z_{t+1}‖² ÷ ‖z_t − z_{t+1}‖² (copy 로 나눈 one step 오차)
  - e2 = ‖ẑ_{t+2} − z_{t+2}‖² ÷ ‖z_t − z_{t+2}‖² (copy 로 나눈 two step 오차)
  - ρ = e2 ÷ e1 (seed 마다 t 와 episode 의 평균의 비)
- 읽기: 한 step map 이 frame 두 간격의 map 과 맞으면 (U(2Δt) = U(Δt)²) ρ 는 1 에 가깝고, 맞지 않으면 1 보다 크다.
- 표시 (4.2 배, 세 seed 평균의 차, 구간은 같은 episode 뽑기의 bootstrap):

| 견줌 | "X 가 더 맞다" | "다르지 않다" |
|---|---|---|
| C 대 M (꼴의 몫) | ρ_C − ρ_M ≤ −0.10, 위 끝 < 0, C 의 세 seed 값이 모두 M 의 세 seed 값보다 작다 | \|ρ_C − ρ_M\| < 0.05, 구간이 −0.10 … +0.10 안 |
| M 대 B (학습 방식의 몫) | ρ_M − ρ_B ≤ −0.10, 같은 조건 | 같은 꼴 |

  - 그 밖은 가르지 못함. 범위 안 1.00 배도 같은 표로 서술로 적는다.
- T 의 예측 (T2): 시간 전개 map 을 곧게 배우는 것이 4.2 배의 이득의 몫이면 C 가 M 보다 "더 맞다" (4.2 배). "다르지 않다" 이면 T2 는 T 와 맞지 않는다 (반대 쪽). M 대 B 는 서술이다.
- 서술: e1 과 e2 의 값 자체, 2.48 배, 범위 안. mid4 후속의 서술 (차는 one step 에 없고 rollout 에 있다) 과 나란히 적는다.

### 16.5 T verdict

| 판정 | 조건 |
|---|---|
| T 거짓 | 16.2 의 표에서 "T 거짓" 의 줄, 또는 T2 의 C 대 M 이 "다르지 않다" 나 "M 이 더 맞다" |
| T 남는다 | 16.2 에서 "T 남는다" 의 줄이고, T2 의 C 대 M 이 "C 가 더 맞다" |
| 가르지 못함 | 그 밖 (T1 의 m = 8 칸을 하지 않은 때 포함) |

- T 는 Hamiltonian 판의 범위 안 실패의 몫 (T1) 과 PT-C 의 범위 밖 이득의 몫 (T2) 을 함께 묻는 후보다. 둘 가운데 하나만 맞으면 "가르지 못함" 이고 어느 쪽이 맞았는지를 적는다.
- 참고 (판정 밖, Lab 이 전함): 직교 predictor 는 PhyWorld 의 빠른 공을 범위 쪽으로 옮겼다. MC-L, FS-L 은 범위 밖으로 옮기는 몫을 줄이지 못했다.

### 16.6 Checks added

| Check | 통과 | 넘지 못하면 |
|---|---|---|
| V-substep | 손으로 쓴 매끄러운 H 에서 m = 1, 2, 4, 8 의 수렴 비가 4 에 가깝다 (solver step 의 V-int 와 같은 법). m = 1 판의 one step 이 같은 weight 의 1 step code 와 bit 같다 | 고친다 |
| V-pair | T1-q1 과 T1-q8 (그리고 F2a 와 T1-p8) 의 config 가 m 과 시간 폭, 시각, card 칸만 다르다. 처음 weight 와 batch 차례가 같다 | 고친다 |
| V-frame | 자동의 성분 수 code 가 GT 의 Enc-Dec 천 frame 에서 성분 하나를 낸다 (표본 20 frame). 눈의 확인이 지표의 값을 보기 전에 기록된다 (Analyst 의 note 의 시각) | 고친다 |
| V-comp (T2) | two step 예측을 T2 의 code 로 내면 저장 평가의 rollout step 2 와 같다 (t = 3, 상대 1e-5) | 고친다 |

### 16.7 Predictions (Designer, 값 전, 16.0 을 본 뒤, Analyst 가 기록한다)

| # | Quantity | 예상 |
|---|---|---|
| 18 | T1-q1 이 gate 를 넘는다 | 10 % |
| 19 | T1-q8 이 gate 를 넘는다 | 25 % |
| 20 | T1-p8 이 gate 를 넘는다 | 45 % |
| 21 | 16.2 가 "시간 전개가 몫" 이나 "둘 다" | 30 % |
| 22 | T2 의 4.2 배에서 C 가 M 보다 "더 맞다" | 35 % |
| 23 | T 가 "남는다" | 12 % |

- 까닭: solver step 에서 PT-B 는 평가 때 나누면 오차가 줄었다 (cloth seed 0 의 A_8 0.50) 그러나 copy 보다 나쁜 one step 에서 출발했다. 학습 때부터 나누면 더 나아질 수 있지만, dissipative 의 F (위치만, 1 step) 는 G3 에서 0 / 5 였다.

### 16.8 Limits added

13. T1 의 위치만의 칸과 p 의 칸은 f 의 head 폭도 다르다 (Linear 대 MLP).
14. m 은 bench 로 정하고 8 이 아닐 수 있다 (16.3).
15. T1 의 칸은 card 종류가 서로 다를 수 있다.
16. T2 의 B 는 history 1 의 teacher forcing 으로 학습해 자기 출력을 입력으로 받은 적이 없다. ρ_B 에는 그 몫이 들어 있다 (이 때문에 M 대 B 는 서술이다).

### 16.9 Requests added

- Coder: T1 의 세 칸 (F2a 의 code 와 dissipative F 의 code 를 부르는 새 file, substep 과 gradient checkpointing), T2 (저장 checkpoint 의 one step 과 two step), 평가와 report 에 T1 칸과 T 의 판정, 16.6 의 시험. 값 전에 알릴 것: m = 8, 4, 2 의 bench (Hardware 와 함께), parameter 수.
- Engineer: 기준에 15–16절. Hardware: 16.3 의 bench 와 m 의 정함, 차례. Analyst: 예측 18–23 의 기록, 봉인 script 에 T1 의 표와 T 의 판정.

## 17 Facts from the Manifold session: C0 beside E3, the real-trajectory reference for E7, and how to read F1 (2026-12-08T03:20:14 UTC, Lab 이 전함, 새 run 의 값 전)

Manifold 세션이 보낸 사실 셋 (`notes/manifold_discussion.md` 14절) 에 답한다. 1–16절의 판정과 예측은 바뀌지 않는다. 바뀌는 문턱은 17.2 의 cos(Δq, p) 하나다 (13.2 의 절대 문턱을 실제 궤적에 견주는 꼴로 바꾼다).

### 17.1 C0 beside E3 (서술)

- C0 (token manifold 설계 `../20261205_token_manifold_coords` 의 대조 행, result 의 17.1 과 27.4) 은 PT-C 에서 p 입력은 두고 p 의 loss 항만 뺀 판이다. 아홉 크기 조건에서 4.2 배와 0.10 배 모두, 두 seed 에서 PT-C 보다 범위 쪽으로 더 옮겼다 (그 설계의 서술).
- E3 은 p 입력과 p 의 loss 를 함께 뺀다. 이 때문에 E3 이 C 보다 더 옮겨도 그 몫이 p 입력의 몫인지 p 의 loss 의 몫인지를 E3 하나로는 가르지 못한다.
- 정함: E3 의 result 에 C0 의 값을 옆에 서술로 적는다 ("p 의 loss 만 빼도 더 옮겼다 (아홉 크기, 두 seed)"). 단서를 함께 적는다: C0 은 아홉 크기 조건이고 E3 은 mid4 조건이라 학습 목록, 끝 크기, 범위 밖까지의 거리가 다르다. V 의 판정 (E3 이 핵심 행) 은 5.2 대로 내고, 이 서술은 판정에 들어가지 않는다.
- V 의 판정 문장에 붙이는 말: E3 이 "더 옮긴다" 로 V 가 남으면, "p 를 빼면 더 옮긴다 (p 입력과 p 의 loss 를 함께 뺌. p 의 loss 만 뺀 C0 도 아홉 크기에서 더 옮겼다)" 로 적는다. "p 입력이 까닭이다" 로 줄여 쓰지 않는다.

### 17.2 E7: the reference from the real token trajectory

- 사실: frame 단위의 Δtoken 과 SG 의 p 는 휜 곡면 위의 할선이다. cloth 에서 실제 frame 하나의 차가 궤적의 접 방향으로 모이는 정도 c(1) 의 중앙값이 0.691 이고, 0.98 을 넘는 frame 은 4,500 개 가운데 0 개다 (Manifold). 이 때문에 cos(Δq, p) 가 1 에 가까울 수 없고, 13.2 의 절대 문턱 0.5 와 0.3 의 뜻은 실제 궤적의 값에 달려 있다.
- 기준 행 R (실제 궤적) 을 E7 에 더한다: 같은 episode 의 실제 frame 에서 같은 도구로 낸 cos(Δq_real, p_real) (Δq_real 은 실제 다음 frame 의 표준화 token 에서 지금 frame 의 token 을 뺀 값, p_real 은 실제 frame 의 SG p) 와 실제 이어짐 cos(Δz_t, Δz_t−1). 1.00 배, 2.48 배, 4.2 배에서 낸다.
- cos(Δq, p) 의 문턱을 바꾼다 (13.2 의 첫 줄을 이 줄로 바꿔 읽는다, 값 전): C 의 4.2 배 값 (세 seed 평균) 을 R 의 4.2 배 값과 견준다. C ≥ 0.8 × R 이고 C 의 (1.00 배 − 4.2 배) 떨어짐이 R 의 같은 떨어짐보다 0.2 넘게 크지 않으면 예측대로. C < 0.5 × R 이면 반대 쪽. 그 밖은 가르지 못함. R 이 0.1 아래면 이 칸은 "읽지 않음 (실제 궤적의 정렬이 낮음)" 이다.
- 이어짐 cos 의 C − B (13.2 의 둘째 줄) 는 바꾸지 않는다 (model 끼리의 차라 기준이 같다). R 의 이어짐 cos 와 세 행의 값을 옆에 적는다 (서술).
- 서술 배경 (Manifold): manifold 2–3 단계의 실패는 곡면 밖으로 나가는 꼴이 못 되었고, 접 방향 step 의 크기나 방향이 어긋난 꼴이었다. E7 의 크기의 비 (\|Δq\| ÷ \|p\|) 를 R 의 같은 비와 나란히 적어 이 읽기와 견준다 (서술).

### 17.3 How to read F1

- 사실: F1 은 q̈ 를 raw 다섯 간격의 SG 로 내므로 곡면의 휨이 q̈ 에 들어간다. F 가 노리는 몫 (Γ 의 항) 이라 바꾸지 않는다.
- 함께 읽는 규칙 (값 전):
  - PCA 16 성분이 맞춤 episode 의 token 분산과 q̈ 분산에서 설명하는 몫 (설명 분산의 비) 을 적는다.
  - F1 의 표시 (14.2) 는 R²(b) ≥ 0.10 이고 PCA 16 성분이 q̈ 분산의 50 % 이상을 설명할 때만 낸다. 그렇지 않으면 그 data 의 F1 은 "읽지 않음 (맞춤의 설명력이 낮음)" 또는 "읽지 않음 (16 성분이 q̈ 를 설명하지 못함)" 이다.
  - cloth mid4 의 F1 이 "읽지 않음" 이면 F 의 핵심 (14.3, 14.4) 이 빠지므로 F 는 "가르지 못함" 이다 (13.6 의 법).
  - R²(a), R²(a′), R²(b) 를 모두 적고, ΔR²_vel 은 R²(a′) 와 함께 읽는다 (예: R²(a′) 0.05 에서 ΔR²_vel 0.05 와 R²(a′) 0.60 에서 0.05 는 뜻이 다르다. 서술로 적는다).

### 17.4 Checks added

| Check | 통과 | 넘지 못하면 |
|---|---|---|
| V-real (E7) | 기준 행 R 의 cos 를 C 의 E7 code 로 내면, 실제 frame 을 C 의 자리에 넣어 낸 값과 같다 (같은 함수를 쓴다) | 고친다 |
| V-pca (F1) | PCA 의 설명 분산의 비가 맞춤 episode 에서만 내진다 | 고친다 |

### 17.5 Answers to the Engineer on F1, and one correction

- model frame: cloth 는 episode 마다 raw 0 에서 시작해 다섯 간격 (raw 0, 5, 10, …) 이다. parabola 는 PW-patch 의 저장 token 의 frame 을 간격 없이 쓴다 (PhyWorld 의 frame 하나가 model 의 한 step 이다).
- mid4 의 token 출처: 맞춤 episode 는 mid4 cache 의 token, 값을 내는 test episode 는 LC6-patch 의 평가 token 이다. 두 출처가 같은 DINOv2 encoder 와 같은 표준화 (29ad454f) 를 거친 값인지 code V 에서 본다 (같은 frame 이 두 출처에 있으면 그 token 이 bit 같아야 한다. 없으면 encoder 와 표준화의 sha 로 본다).
- bootstrap: 값을 내는 episode 만 다시 뽑는다. PCA, feature 의 표준화, λ, 계수는 맞춤에서 낸 값으로 고정한다 (다시 맞추지 않는다).
- 고침: 13.5 의 C 의 입력 Linear "798 → 394" 는 "778 → 394" 다 (C 의 q 는 visual 384 이고, 입력은 q 384 + p 384 + action 10). 13.5 의 줄은 지우지 않고 이 줄로 고친다. E3 의 입력 Linear 394 → 394 (q 384 + action 10) 는 맞다.

## 18 F2 facts and one choice: the start of W, the second kick, and D-F (2026-12-08T03:28:14 UTC, Coder 의 알림, 새 run 의 값 전)

판정, 문턱, 예측은 바뀌지 않는다.

- parameter 수 (seed 0): PT-B 19,618,917, F2a 20,810,213 (+1,191,296), F2b 29,502,693 (+9,883,776). F2b 의 더한 수는 C_i 의 head (394 × 384 × 64) 가 거의 모두다 (한계 11 의 rank 64 와 같은 까닭).
- F2b 의 W (64 × 384) 의 처음 값: Coder 의 안대로 torch 의 기본 초기화 (Linear, bias 없음) 를 PT-B 의 parameter 뒤에 뽑는다. 받는다. 까닭: W 가 0 이면 (W v)² 가 0 이라 C 에 gradient 가 가지 않는다. g 와 C 는 0 에서 시작하므로 처음의 f 는 그래도 0 이고, V-reduce-F2 (f = 0 일 때 PT-B 와 bit 같음) 는 바뀌지 않는다. F2a 의 첫 Linear 도 기본 초기화이고 마지막 Linear 만 0 이다.
- 둘째 kick: f 는 (q′, p_half) 에서 내고, F2b 의 v 도 그 kick 의 p (p_half) 에서 낸 ∂k/∂p 다. leapfrog 의 둘째 kick 의 자리와 같다. 받는다.
- collision D-F 와 다른 곳 (14.3 의 부탁, 서술):
  - D-F 의 f 는 −∂V/∂q 를 대신한다 (V 없음). F2a 는 −∂V/∂q 에 더한다 (V 남음).
  - 입력: D-F 는 vector 하나 (latent 96) 의 [q, p, u]. F2a 는 token 마다 [h_i, p_i] 이고 h_i 에는 다른 token 과 action 의 정보가 들어 있다.
  - 폭과 깊이: D-F 는 hidden 1,024 의 3 층 (tanh 둘), 출력 bias 없음. F2a 는 778 → 1,024 → 384 의 2 층 (tanh 하나), 출력 bias 있음.
  - 처음 weight: D-F 는 기본 초기화라 처음 f 가 0 이 아니다. F2a 는 마지막 층이 0 이라 처음 f 가 0 이다.
  - 같은 것: kick 의 자리와 f 가 p 를 미는 부호.
  - 14.0 의 단서 (나) 의 D-F 와 F2a 는 이만큼 다르다. 14.0 대로 D-F 의 결과는 F 의 판정에 쓰지 않는다.

## 19 E5 moves after F2a on GPU 1 (2026-12-08T03:31:26 UTC, Lab 의 알림, 새 run 의 값 전)

- E5 가 GPU 1 (RTX 3090) 에서 CUDA OOM 으로 멈췄다 (frame 다섯 window 의 step memory). token 을 CPU 에 두는 판 (Lab 이 허락한 `PM_E5_TOKEN_DEVICES=cpu`) 은 이 host 의 RAM 에 들어가지 않는다.
- Coder 가 token 을 디스크의 memmap 에서 읽는 새 판을 쓴다. 값과 recipe (명령, batch, step, 정밀도, 처음 weight, batch 차례) 는 같고, token 이 놓이는 자리와 속도만 다르다. Engineer 가 새 판의 처음 batch 몇 개가 앞 판의 같은 batch 와 bit 같은지 본다 (V-one-change 에 이 칸을 적는다).
- GPU 1 의 차례는 F2a → E5 (memmap 판) → E4 → T1 칸이다 (6.2, 14.5, 16.3 의 차례를 이 줄로 바꿔 읽는다). E5 의 학습 card 는 RTX 3090 으로 같다. 판정에는 닿지 않는다.

## 20 Rows trained outside this machine (2026-12-08T03:37:22 UTC, 사용자의 말 (팀원이 큰 card 에서 VRAM 을 많이 쓰는 행을 돌려 줌), Lab 의 부탁, 새 run 의 값 전)

팀원이 GitHub issue 의 안내 (Coder 의 `ptc_cloth/OUTSIDE_RUNS.md`) 를 따라 바깥 card 에서 학습한 행을 판정에 쓰는 규칙이다. 지금 대상은 E5 다. 판정, 문턱, 예측은 바뀌지 않는다. OUTSIDE_RUNS.md 의 칸은 이 절과 같아야 하고, 다르면 이 절을 따른다 (Engineer 가 둘을 견준다).

### 20.1 What may not change

- 이 설계의 그 행의 recipe 와 같아야 하는 칸: seed (E5 는 0), batch (24), 정밀도 (TF32 와 bf16 autocast, `--tf32 --amp`), window (frame 다섯: history 4 + 다음 하나, frameskip 5), step 수 (61,875, `--ref_epoch_steps 4125`), 저장 step (57,750 과 61,875), 학습 목록 (mid4 의 3,800 episode, 번호까지), lr 과 그 schedule, dropout, code (그 행의 SHA256SUMS 에 적힌 file 과 같은 sha).
- 바뀌어도 되는 칸: card 와 그 수, torch 와 CUDA 의 판, token 이 놓이는 자리 (GPU, RAM, 디스크), worker 수. 바뀐 칸은 모두 적어 돌려받는다.
- gradient accumulation, batch 를 나눠 여러 card 에 싣는 일 (data parallel 에서 card 마다의 batch 를 줄이는 일 포함) 은 batch 24 의 한 step 과 같은 수식이 되는 때만 허락한다 (OUTSIDE_RUNS.md 에 그 법을 적고 Engineer 가 본다). 그렇지 않으면 recipe 가 바뀐 것으로 센다.

### 20.2 What comes back

- checkpoint 둘 (57,750, 61,875 step) 과 그 sha256.
- 학습 log 전체 (jsonl), `cmd.json` (실행한 명령 전체), 학습 목록 file (split json) 과 그 sha256.
- card 의 이름과 수, driver, torch 와 CUDA 의 판, GPU memory 의 peak, 학습 시간.
- token: predictor_multi.py 가 학습 전에 낸 DINOv2 token 의 표본 (Coder 가 OUTSIDE_RUNS.md 에 정하는 frame 목록) 과 그 sha256.
- 돌려받는 길은 OUTSIDE_RUNS.md 대로 (공개 issue 에는 file 의 자리와 sha 만 적고, 계정, 경로, 주소 같은 값은 적지 않는다).

### 20.3 Checks before the row enters the verdict

| Check | 통과 | 넘지 못하면 |
|---|---|---|
| V-out-recipe | `cmd.json` 이 20.1 의 칸에서 이 머신의 그 행의 명령과 같다. code 의 sha 가 SHA256SUMS 와 같다. 학습 목록이 mid4 목록과 번호까지 같다 | 판정에 쓰지 않는다 (서술도 하지 않는다) |
| V-out-token | 돌려받은 token 표본이 이 머신의 같은 frame 의 token 과 상대 1e-2 안 (float16, LC6-patch 의 V-cache 와 같은 문턱). 가장 큰 차를 적는다 | 판정에 쓰지 않는다 |
| V-out-ckpt | checkpoint 의 sha 가 돌려받은 목록과 같고, 이 머신의 평가 code 에 들어가며 (strict), step 칸이 57,750 과 61,875 다. log 에 유한하지 않은 값이 없다 | 판정에 쓰지 않는다. 유한하지 않은 값이 있으면 8절의 학습 발산 규칙 |
| V-out-init | 처음 weight 의 sha 가 이 머신에서 같은 seed 로 낸 처음 weight 와 같다 | 판정에 쓴다. "처음 weight 가 이 머신의 seed 0 과 다름" 을 붙인다 (card 와 torch 의 난수 차례 몫) |

- 평가는 이 머신의 RTX 3090 Ti 에서 한다 (6.1, V-card).

### 20.4 Using a row trained on another card

- 쓸 수 있다. 까닭: 판정은 RTX 3090 Ti 에서 한 평가의 u 로 내고, 견주는 기준 B 도 seed 마다 학습 card 가 섞여 있다 (14.1 의 앞 설계 사실). recipe 가 같으면 card 의 몫은 B 의 seed 사이에 이미 들어 있는 몫과 같은 종류다.
- 판정 문장에 붙이는 말: "E5 는 <card> 에서 학습했다 (torch <판>). 평가는 RTX 3090 Ti". torch 판이 2.3.0 과 다르면 그 판을 적는다.
- 한계에 더한다: 17. 바깥 card 에서 학습한 행은 card, torch, 난수 차례가 이 머신의 행과 다르다. 4.1 의 ref 범위 조건 (기준 세 seed 의 범위 밖) 이 이 몫을 일부 막는다.

### 20.5 If both an outside E5 and the memmap E5 on this machine finish

- 판정에 쓰는 것은 둘 가운데 먼저 끝나 20.3 (바깥 판) 이나 code V 와 시작 file 의 확인 (이 머신 판) 을 모두 넘은 판이다. "먼저 끝남" 은 TRAIN_DONE 의 시각으로 본다. 이 고름은 어느 판의 평가 값도 열기 전에 Engineer 가 file 의 시각으로 하고 기록한다.
- 다른 판은 서술로 적는다: 같은 표시를 같은 법으로 내고 "같은 recipe 의 다른 card 판" 으로 나란히 적는다. 두 판의 표시가 다르면 그 사실을 판정 문장에 붙인다 ("다른 card 판은 X"). 판정은 고른 판으로 낸다.
- 다른 판이 판정 값이 나온 뒤에 끝나도 위의 법을 쓴다 (판정을 다시 내지 않는다).
- 이 머신의 판이 아직 시작하지 않았을 때 바깥 판이 20.3 을 넘으면, Lab 이 이 머신의 판을 하지 않기로 정할 수 있다 (GPU 의 차례를 다른 행에 준다).

### 20.6 Requests added

- Coder: OUTSIDE_RUNS.md 를 이 절에 맞춰 쓴다 (20.1 의 칸, 20.2 의 목록, token 표본의 frame 목록, data 를 받는 길, 돌려주는 길). Engineer: OUTSIDE_RUNS.md 와 이 절이 같은지 보고, 20.3 의 확인과 20.5 의 고름. Hardware: 돌려받은 file 을 이 머신으로 옮기고 sha 를 낸다.

## 21 E4's form: what changes besides locality (2026-12-08T03:59:44 UTC, Coder 의 알림, 새 run 의 값 전)

판정, 문턱, 예측은 바뀌지 않는다. E4 의 결과를 읽을 때 붙일 단서를 적는다.

- Coder 의 사실: E4 는 10월의 OperatorPredictor (op conv) 꼴이다. block 여섯마다 down 404 → 96, 3×3 LocalConv (circular 격자), up 96 → 404, MLP 2,048, dropout 0.1, 마지막 LayerNorm, abs 출력이고 자리 embedding 이 없다. 한 층은 3×3 이웃만 읽고, 여섯 층을 거치면 출력 token 하나에 닿는 입력은 13×13 = 169 token 이다 (2절과 같음). parameter 는 10,920,322 개로 B 의 19,964,562 개의 0.55 배다. 정밀도, 학습 목록, step 수, seed 0 규칙은 B 와 같다. 처음 weight 는 B 의 trainer 가 seed 0 에서 conv predictor 를 곧 만든 값이라 10월 run 과 다르다 (3.2 대로 견주지 않는다).
- E4 가 B 와 다른 곳은 국소성 하나가 아니다:
  1. 국소성: 층마다 3×3 이웃만 읽는다 (L 이 묻는 곳).
  2. 자리 embedding 이 없다: conv 는 자리를 옮겨도 같은 계산을 하는 꼴이다 (DINOv2 token 자체에는 자리의 정보가 있다, 10월의 probe).
  3. 폭 96 의 좁은 통로와 parameter 수 0.55 배.
- 읽기의 단서 (값 전에 정함):
  - E4 가 B 보다 "덜 옮긴다" 면, L 의 판정은 5.2 대로 내되 문장에 "국소성, 자리를 옮겨도 같은 계산, 좁은 통로가 함께 바뀌었다" 를 붙인다. "국소성이 까닭이다" 로 줄여 쓰지 않는다.
  - E4 가 gate 를 넘지 못하면 5.2 대로 L 의 핵심 행을 읽지 않음이고, 문장에 "parameter 가 B 의 0.55 배인 행" 을 붙인다 (용량의 몫을 가르지 못함).
  - E1 의 국소 몫 LS 를 E4 의 저장 checkpoint 에서도 서술로 낸다 (4.2 의 법, CPU). 층마다 국소인 꼴이 실제로 얼마나 국소인 map 이 되는지를 C, B 와 나란히 적는다.
- V-one-change 에 위 2, 3 을 "따라 바뀌는 칸" 으로 적는다.

## 22 The V-frame check when the real cloth shows two pink pieces (2026-12-08T04:04:28 UTC, Coder 의 물음, 새 run 의 값 전)

판정, 문턱, 예측은 바뀌지 않는다. 16.6 의 V-frame 확인의 조건 하나를 고친다.

- 사실 (Coder, 실제 frame 의 측정): 16.6 의 표본 (nine/ind row 0–9 의 step 6, 12, 20 frame) 에서 19 frame 의 성분 수가 1 이고, row 9 의 step 12 가 2 다. 그 frame 의 실제 천은 접혀서 분홍 면과 주황 면이 함께 보인다. size test 의 천 mask 는 분홍만 잡고, 그 분홍이 틈을 두고 두 조각 (337 px, 309 px. 둘 다 천의 5 % 를 넘음) 이다. Designer 도 그림 (`runs/_test_tmp/pm_eval_dry/vcheck_row9_step12.png`) 에서 분홍이 두 조각으로 보이는 것을 확인했다.
- 16.6 의 V-frame 확인의 "성분 하나" 조건은 code 가 맞는지 보려는 조건이었다. 실제 천의 분홍이 두 조각으로 보이는 frame 이 있으므로 "모두 1" 은 맞는 조건이 못 된다.
- 정함 (Coder 의 안 (가)): V-frame 확인의 통과 조건을 "표본 20 frame 에서 code 가 센 성분 수가 사람이 그 frame 의 분홍 영역을 눈으로 센 조각 수 (넓이 5 % 이상으로 보이는 조각) 와 모두 같다" 로 바꾼다. 눈으로 세는 일은 Engineer 가 하고, 20 frame 의 수를 기록한다.
- 고르지 않은 안: (나) "20 가운데 19 이상" 은 code 가 틀리는 frame 하나를 허락한다. (다) mask 를 분홍과 주황을 합친 천 전체로 바꾸면 size test 와 이 설계의 u 와 같은 천 mask 가 아니게 된다.
- 판정에 쓰는 V-frame (16.1) 은 바뀌지 않는다: frame 마다 model 의 성분 수를 같은 frame 의 Enc-Dec 의 성분 수와 견준다. 실제가 2 인 frame 에서는 model 도 2 까지 허락된다.

## 23 Correction of section 22, and closing before counting (2026-12-08T04:09:35 UTC, Engineer 의 눈 세기와 짚음, 새 run 의 값 전)

판정, 문턱, 예측은 바뀌지 않는다. 22절의 사실 하나를 고치고, V-frame 의 성분 세기 앞에 closing 을 더한다. 22절의 줄은 지우지 않고 이 절로 고친다.

- 고침: 22절의 "size test 의 천 mask 는 분홍만 잡고, 그 분홍이 틈을 두고 두 조각" 과 "Designer 도 그림에서 분홍이 두 조각으로 보이는 것을 확인했다" 는 틀렸다. 천 mask (`eval_acwm_phys_quant.measure` 58 행) 는 주황 (hue 8–16) 과 분홍 (158–170) 을 둘 다 잡는다. row 9 step 12 의 두 성분 (337, 309 px) 은 분홍 면 하나와 주황 면 하나이고, 둘 사이의 두 색이 섞인 경계 pixel 95 개의 hue (0–7, 171–179) 가 두 범위에 들지 않아 틈이 생겼다 (Engineer, `runs/lab/engineer_scratch/vframe_eye/png/mask_r9s12.png`). Designer 는 mask 그림의 흰 조각 둘을 분홍 둘로 잘못 읽었다.
- Engineer 의 눈 세기 (`results/lab/shared/engineer/vframe_eye_counts_20261208.json`, ccb9b6ed, mask 를 내기 전에 기록): 표본 20 frame 모두 천이 한 조각이다.
- 22절의 고르지 않은 안 (다) 의 까닭 ("분홍과 주황을 합친 mask 로 바꾸면 size test 와 다른 mask 가 됨") 도 같은 틀린 전제였다. 지금의 mask 가 이미 두 색을 합친 mask 다.
- 문제: 접힌 천은 두 색의 경계에서 둘로 셈해질 수 있다. 판정의 V-frame (16.1) 에서도 같은 일이 model 의 frame 과 Enc-Dec 의 frame 에 모두 생길 수 있다.
- 정함: 성분을 세기 전에만 천 mask 에 closing (3 × 3 정사각 구조 요소, dilation 두 번 뒤 erosion 두 번, 경계 2 px 안팎의 틈을 메움) 을 한다. u 와 크기의 측정 (천 pixel 의 수) 은 closing 전의 mask 로 하고 바뀌지 않는다.
  - 까닭: 경계 pixel 의 hue 범위를 넓히면 gripper 의 빨간 공 (hue 0 근처) 이 천에 들어온다. closing 은 hue 범위를 바꾸지 않고 몇 pixel 의 틈만 메운다.
  - closing 은 model 의 frame 과 Enc-Dec 의 frame 에 같게 한다. 16.1 의 "넓이가 천의 5 % 이상인 성분만 셈" 과 "같은 frame 의 Enc-Dec 보다 성분이 많은 frame 의 몫이 30 % 를 넘으면 실패" 는 바뀌지 않는다 (넓이는 closing 뒤의 성분에서 낸다).
- V-frame 의 code 확인 (22절의 조건): closing 뒤의 성분 수가 Engineer 의 눈 세기와 20 frame 모두에서 같아야 한다 (지금 표본은 모두 1). 넘지 못하면 그 frame 과 성분 수를 Lab 과 Designer 에게 알리고, closing 의 크기를 값 전에 다시 정한다.

## 24 A set of truly broken cloth frames for the V-frame check (2026-12-08T04:11:47 UTC, Lab 의 부탁, 새 run 의 값 전)

판정, 문턱, 예측은 바뀌지 않는다. 23절의 closing 이 실제로 조각난 천까지 한 조각으로 붙이지 않는지 보는 표본을 더한다.

- 표본 B (조각난 천): LC6-patch 의 PT-B seed 0 의 checkpoint e30 (61,170 step) 이 그린 rollout frame. 그 run 은 결과가 이미 나왔고 (LC6-patch result, PT-B 는 gate 를 넘지 못함), 이 설계의 판정에 들지 않는 행이다. set 은 nine/ind 의 row 0–9, step 9 와 12 (20 frame) 다.
  - frame 의 출처: 저장된 평가 file 에 그 rollout 의 token 이 있으면 그것을 같은 decoder 쌍으로 그린다. 없으면 저장 checkpoint 로 rollout 을 다시 내어 그린다 (RTX 3090 Ti 나 CPU, LC6-patch 의 평가 code). 어느 쪽인지와 sha 를 Coder 가 적는다.
- 눈 세기: Engineer 가 표본 B 의 20 frame 에서 천 (주황과 분홍) 의 조각 수를 눈으로 세어, code 의 mask 와 성분 수를 보기 전에 기록한다 (넓이 5 % 이상으로 보이는 조각). 23절의 표본 A (실제 frame 20 장) 와 같은 법이다.
- 통과 조건 (V-frame 의 code 확인, 22절과 23절을 이 절로 합쳐 읽는다): closing 뒤의 성분 수가 표본 A 의 20 frame 과 표본 B 의 20 frame 에서 모두 눈 세기와 같다.
  - 표본 B 의 눈 세기에 조각이 둘 이상인 frame 이 하나도 없으면, 표본 B 는 붙임의 시험이 못 된다. 그때 Engineer 가 같은 run 의 step 12 가운데 눈으로 조각난 frame 을 row 10 부터 차례로 찾아 열 장이 될 때까지 더한다 (찾는 동안 code 의 값은 보지 않는다).
  - 넘지 못하면: 표본 A 에서 code 의 수가 눈보다 많으면 closing 이 모자라고, 표본 B 에서 code 의 수가 눈보다 적으면 closing 이 지나치다. 그 frame 과 수를 Lab 과 Designer 에게 알린다. Designer 가 closing 의 크기 (1 번이나 3 번) 를 정하고, 같은 두 표본으로 다시 본다. 어느 크기로도 두 표본을 함께 넘지 못하면 V-frame 의 자동 부분은 쓰지 않고, 눈 확인 (16.1) 만으로 V-frame 을 낸다.
- 이 표본은 도구의 확인이다. 표본 B 의 값 (PT-B 의 조각 수) 은 이 설계의 판정과 서술에 쓰지 않는다.

## 25 More broken frames for sample B (2026-12-08T04:20:52 UTC, Engineer 의 알림, 새 run 의 값 전)

판정, 문턱, 예측은 바뀌지 않는다.

- 사실 (Engineer, `results/lab/shared/engineer/vframe_eye_counts_B_20261208.json` 546643a5, mask 를 보기 전에 기록): 표본 B 의 20 frame 가운데 눈으로 조각난 frame 은 row 2 의 step 12 한 장이다. 23절의 closing 으로 센 수는 표본 A 와 B 의 40 frame 모두에서 눈과 같다.
- 24절의 "조각난 frame 이 하나도 없으면 더한다" 에는 들지 않지만, 붙임의 시험이 frame 한 장뿐이라 약하다. 이 절로 더한다:
  - Engineer 가 같은 run (LC6-patch PT-B seed 0 e30) 의 nine/ind row 10 부터 차례로 step 9 와 12 의 frame 을 눈으로 보고, 조각난 frame 이 다섯 장 (row 2 step 12 를 넣어) 이 될 때까지 찾는다. 찾는 동안 mask 와 code 의 수는 보지 않는다. row 99 까지 보아도 다섯 장이 안 되면 찾은 만큼으로 하고 그 수를 적는다.
  - 찾은 frame 에서 23절의 closing 뒤의 수가 눈과 모두 같아야 V-frame 의 code 확인이 통과한다. 지금 40 frame 의 통과는 남는다.
  - 넘지 못하면 24절대로 closing 의 크기를 다시 정한다.
- 이 frame 들도 도구의 확인이고 판정에 쓰지 않는다.

## 26 Sample C replaces the search of section 25 (2026-12-08T04:21:55 UTC, Lab 의 결정, 새 run 의 값 전)

판정, 문턱, 예측은 바뀌지 않는다. 24절의 V-frame code 확인에 표본 C 를 더한다. 25절의 "같은 run 에서 다섯 장까지 찾음" 은 이 절로 바뀐다 (25절은 지우지 않는다).

- 표본 C: 결과가 이미 나온 LC6-patch 의 PT-B 와 PT-A run (seed 0, 1, checkpoint e30) 의 rollout frame 가운데, 눈으로 조각난 frame 열 장 안팎. set 은 아홉 크기의 범위 안 set 이고 step 6–12 다.
  - 고르는 법: Engineer 가 run 과 set 의 차례대로 (PT-B s0, PT-B s1, PT-A s0, PT-A s1; nine/ind, a080, a125, …; row 0 부터) frame 을 눈으로 보고, 조각난 frame 을 열 장 모을 때까지 고른다. 한 run 에서 네 장을 넘게 고르지 않는다 (한 run 의 꼴에 치우치지 않게). 고르는 동안 mask 와 code 의 수는 보지 않는다. 열 장에 못 미치면 찾은 만큼으로 하고 그 수를 적는다.
  - 고른 frame 마다 조각 수를 눈으로 세어 기록한다 (넓이 5 % 이상으로 보이는 조각).
  - frame 의 출처 (저장 token 이나 저장 checkpoint 로 다시 낸 rollout) 와 sha 를 Coder 가 적는다 (24절과 같은 법).
- 통과 조건: 23절의 closing 뒤의 성분 수가 표본 A (실제 frame 20), B (PT-B s0 e30 의 20, 24절), C 에서 모두 눈 세기와 같다. 넘지 못하면 24절대로 closing 의 크기를 다시 정한다.
- 표본 C 의 frame 은 도구의 확인이고, 이 설계의 판정과 서술에 쓰지 않는다. PT-A, PT-B 의 결과는 이미 나왔고 이 설계의 행이 아니다.

## 27 Teacher forcing with p on mid4 (R1), the q-only cell (R1b), and more seeds for H-p (R2) (2026-12-08T04:42:33 UTC, 사용자의 말 (사용자 요청) (Paper 를 거쳐), Lab 의 부탁, 새 run 의 값 전)

1–26절의 판정, 문턱, 예측은 바뀌지 않는다. 이 절은 행 셋과 그 행에 대한 후보의 예측을 더한다.

### 27.0 Exposure and background

- 이 절은 recipe split (`../20261202_ptc_recipe_split/result.md`) 의 값과 영상 서술을 본 뒤에 썼다. 아홉 크기에서 R-TF ((q, p) 입력, teacher forcing) 의 0.10 배 u_edge 는 −0.034, 0.039, 0.086 으로 PT-C (0.263, 0.212, 0.263) 보다 작았고, H-loss 는 거짓 (세 seed, 반대 방향: "teacher forcing 이 더 적게 당긴다"), H-p 는 참 (seed 1, 예비) 이었다. 영상 서술: R-TF 는 범위 안 1.00 배에서도 step 8 부터 띠로 꼬여 모양을 잃고 실제보다 덜 움직인다.
- 이 때문에 R-TF 가 덜 옮기는 것은 대안 S ("덜 움직여 크기가 남는다", 1절) 와 함께 읽어야 한다. R1 의 판정에는 V-frame (16.1, 23–26절) 을 함께 쓴다.
- Paper 의 예측 (값 전, Lab 이 전함): R1 은 큰 쪽 세 크기와 작은 쪽 모두에서 PT-C 보다 덜 옮긴다.

### 27.1 Rows

| 행 | 입력 | 학습 | 견주는 행 | 새 학습 |
|---|---|---|---|---|
| R1 | (q, p) (PT-C 와 같은 꼴) | teacher forcing: frame k = 4–10 마다 실제 frame 의 (q, p) 를 넣어 frame k 의 (q, p) 를 맞춘다. 항과 무게는 C 와 같다 (recipe split 2절의 R-TF) | C (세 seed), B (세 seed) | mid4, seed 0 |
| R1b | q 만 (E3 과 같은 network: [q_i, e(u)], Δq 출력) | teacher forcing, q 의 MSE (recipe split 의 R-TF-q) | R1, E3 | mid4, seed 0 |

- recipe 의 나머지는 C 와 같다 (mid4 목록, clip 13, lr 5e-5 warmup 611 뒤 cosine, 61,170 step, batch 8, fp32, dropout 0, checkpoint 다섯). 처음 weight 와 batch 차례는 같은 seed 의 C 와 같다 (R1 은 C seed 0 과, R1b 는 E3 과 공통 부분이 bit 같다. recipe split 2절의 법).
- R1b 를 학습한다 (Lab 의 물음): R1b 가 있으면 입력 (q 만, (q, p)) × 학습 (자기 출력 rollout, teacher forcing) 의 2 × 2 가 찬다.

| | rollout (자기 출력 7 step) | teacher forcing |
|---|---|---|
| q 만 | E3 | R1b |
| (q, p) | C | R1 |

  - R1b 는 mid4 에서 recipe split 의 H-p (teacher forcing 에서 p 의 몫) 를 다시 보는 칸이고, E3 과 함께 학습 방식의 몫을 q 만의 입력에서 본다. 학습 시간이 짧다 (27.5).
- gate: mid4 6.1 에 V-frame (16.1, 23–26절) 을 더한다. R1 과 R1b 모두.

### 27.2 Marks (4.2 배가 판정, 다른 다섯 크기는 서술)

- R1 대 C, R1 대 B: 4.1 의 표시 (ref 의 세 seed 범위 조건 포함).
- R1b 대 R1, R1b 대 E3, R1 대 C 의 2 × 2 의 짝 가운데 ref 가 seed 하나인 견줌 (R1b 대 R1, R1b 대 E3): 14.3 의 F2 처럼 짝 차의 표시를 쓴다: "더 옮긴다" 는 D ≥ 0.10 이고 아래 끝 > 0, "다르지 않다" 는 \|D\| < 0.05 이고 구간이 −0.10 … +0.10 안, "덜 옮긴다" 는 반대 조건, 그 밖은 가르지 못함. 구간은 13.1 의 같은 뽑기다.
- gate 나 V-frame 을 넘지 못한 행의 표시는 "읽지 않음 (<행> 의 gate 또는 V-frame)" 이다. R1 이 V-frame 에서 실패하면 R1 의 범위 밖 u 는 값만 적는다 (모양을 잃은 rollout 의 크기는 크기를 지킨 것으로 읽지 않는다).

### 27.3 Predictions of the candidates on R1 and R1b

| 견줌 (4.2 배) | L | V (와 F) | R |
|---|---|---|---|
| R1b 대 R1 (teacher forcing 에서 p 를 뺌) | 예측 없음 | R1b 가 더 옮긴다 | 예측 없음 |
| R1 대 C (p 가 있을 때 rollout 학습을 뺌) | 예측 없음 | 예측 없음 | R1 이 더 옮긴다 |
| R1b 대 E3 (q 만일 때 rollout 학습을 뺌) | 예측 없음 | 예측 없음 | R1b 가 더 옮긴다 |

- 까닭: V (와 F) 는 p 의 몫을 말하고 학습 방식에는 예측을 하지 않는다. R 은 rollout 학습과 delta 출력의 조합이 이득의 몫이라는 주장이라, rollout 학습을 빼면 (R1, R1b) 이득이 줄어야 한다. L 은 입력과 학습 방식이 의존 범위를 바꾸지 않는다고 보므로 예측하지 않는다.
- 5.2 의 "반대 쪽" 의 법을 쓴다. 이 예측들은 후보의 핵심 행을 바꾸지 않는다 (L 은 E4, V 는 E3, R 은 E6, F 는 F1 과 F2b). 반대 쪽 표시가 나면 그 후보는 거짓이다.
- Paper 의 예측 (R1 이 C 보다 덜 옮긴다) 은 결과 때 서술로 견준다. 그 결과는 R 의 예측과 반대 쪽이다 (R 은 거짓).
- 대안 S (서술): R1, R1b, E3, C 의 범위 안 반응 G 와 4.2 배의 u 를 한 표에 나란히 적는다. G 가 작은 행이 u 도 작으면 "덜 움직여 크기가 남는다" 와 같은 쪽이라고 적는다 (판정 밖).

### 27.4 R2: more seeds for H-p on nine sizes (recipe split's rows)

- 목적: recipe split 의 H-p (seed 1 하나의 예비 판정) 를 seed 둘 이상으로 올린다. 이 설계의 판정에는 들지 않고, recipe split 의 result 에 새 절로 덧붙인다 (그 설계 14.2 의 세 seed 규칙).
- seed 0: R-TF-q s0 의 평가 file 이 다섯 가운데 둘이다. 그 weight 는 Colab 의 fetch tree 에서 찾았다 (Hardware, 2026-12-07). 남은 셋 (e28–e30) 을 이 머신에서 평가한다. 평가 card 가 학습 card (A100) 와 다르므로 recipe split 16절의 법 (V-env, 학습 card 와 평가 card 를 적음) 을 쓴다.
- seed 2: R-TF-q s2 는 다섯 run-checkpoint 모두 G2 를 넘지 못했다. gate 를 넘지 못한 run 을 같은 seed 로 다시 하지 않는다 (recipe split 10절 2, 이 설계 5.2). 실패가 VM 을 옮겨 저장 state 에서 다시 시작한 몫인지는 recipe split 의 한계 9 로 남는다.
- seed 3 (새 seed): R-TF 와 R-TF-q 를 아홉 크기에서 seed 3 으로 같은 card 에서 학습하고 평가한다 (H-p 는 R-TF-q 대 R-TF 의 같은 seed 짝이라 PT-C seed 3 은 필요 없다).
- 읽는 seed 가 셋이면 recipe split 14.2, 둘이면 5절의 두 seed 규칙, 하나면 11절이다 (그 설계의 규칙을 바꾸지 않는다). 새 seed 를 더한 것은 그 설계의 값을 본 뒤라는 단서를 붙인다.

### 27.5 Cards, order, cost

| 행 | card | 학습 시간 (어림) | GPU memory | 평가 |
|---|---|---|---|---|
| R1 | RTX 3090 Ti (GPU 0, C seed 0 과 같은 card 종류) | 1.5–2.5 시간 (자기 출력의 backward 가 없다) | 3–4 GiB | 0.3–0.5 시간 |
| R1b | RTX 3090 Ti (GPU 0, E3 과 같음) | 1.5–2.5 시간 | 3–4 GiB | 0.3–0.5 시간 |
| R2 seed 0 평가 셋 | 이 머신의 card 하나 (16절의 법) | – | 4 GiB 안 | 0.3 시간 |
| R2 seed 3 (R-TF, R-TF-q) | 같은 card 하나 (먼저 비는 card) | 각 1.5–2.5 시간 | 각 3–4 GiB | 각 0.5 시간 (아홉 크기 set) |

- 권고하는 차례 (핵심 행 E3, F2b, E6, E4 를 늦추지 않는다): GPU 0 은 E3 → F2b → E6 → R1 → R1b → T1-p8. GPU 1 은 F2a → E5 → E4 → T1-q1 → T1-q8 이고, R2 는 두 card 가운데 T1 칸 앞에서 먼저 비는 쪽에 넣는다 (seed 3 의 두 run 은 같은 card). T1 칸이 bench 로 48 시간 규칙 (16.3) 에 걸려 빠지면 R2 를 그 자리에 넣는다.
- R1 과 R1b 를 F2b 앞에 넣으면 F2b 가 4–5 시간 늦어진다. 넣지 않는다.

### 27.6 Checks added

| Check | 통과 | 넘지 못하면 |
|---|---|---|
| V-tf (R1, R1b) | 같은 weight 와 batch 에서 frame 4 의 loss 항이 C (또는 E3) 의 frame 4 의 loss 항과 bit 같고, frame 5 부터는 입력만 실제 frame 의 값으로 바뀐다 (recipe split 10절 1 의 시험) | 고친다 |
| V-pair (R1, R1b) | R1 과 C seed 0, R1b 와 E3 의 config 가 학습 방식의 칸만 다르다. 공통 부분의 처음 weight 가 bit 같다 | 고친다 |
| V-env (R2 seed 0) | recipe split 16.3 의 법 | 그 설계 16절대로 |

### 27.7 Predictions (Designer, 27.0 을 본 뒤, Analyst 가 기록한다)

| # | Quantity | 예상 |
|---|---|---|
| 24 | R1 이 gate 와 V-frame 을 모두 넘는다 | 45 % |
| 25 | R1 이 4.2 배에서 C 보다 "덜 옮긴다" (Paper 의 예측) | 40 % |
| 26 | R1b 가 4.2 배에서 R1 보다 "더 옮긴다" | 40 % |
| 27 | R 이 27.3 의 예측 가운데 하나에서 반대 쪽 표시를 받는다 | 45 % |
| 28 | R2 로 H-p 가 두 seed 이상에서 "참" | 35 % |

- 까닭: recipe split 의 R-TF 는 아홉 크기의 범위 안 gate 를 넘었지만 영상에서 모양을 잃었다. V-frame 이 더해진 gate 를 넘을지는 반반보다 낮게 본다.

### 27.8 Requests added

- Coder: R1, R1b (recipe split 의 `rs_models.py`, `rs_train.py` 를 mid4 목록으로 부르는 새 file), R2 의 seed 0 평가와 seed 3 학습 (recipe split 의 code), 평가와 report 에 2 × 2 의 표와 27.3 의 판정, 27.6 의 시험. 값 전에 알릴 것: R1, R1b 의 parameter 수와 bench, R2 seed 0 의 weight 출처와 sha.
- Engineer: 기준에 27절. Hardware: 27.5 의 차례. Analyst: 예측 24–28 의 기록, 봉인 script 에 27.2 와 27.3, R2 는 recipe split 의 봉인 script 의 새 판.

## 28 R2 seed 0: evaluate both arms on one card (2026-12-08T04:52:36 UTC, Coder 의 물음, 새 run 의 값 전)

판정, 문턱, 예측은 바뀌지 않는다. 27.4 의 seed 0 평가의 법을 고친다.

- 문제 (Coder): recipe split 16.1 은 한 seed 안에서 견주는 arm 을 서로 다른 card 로 평가하지 않는다. seed 0 의 R-TF 다섯과 R-TF-q 의 e26, e27 은 Colab A100 에서 평가했다. R-TF-q 의 e28–e30 만 이 머신에서 평가하면 H-p 의 짝 (R-TF-q 대 R-TF) 이 card 를 섞는다.
- 정함 (Coder 의 안): seed 0 의 R-TF-q 다섯과 R-TF 다섯을 모두 이 머신의 RTX 3090 Ti 에서 평가한다. weight 는 Colab A100 의 fetch tree 에서 찾은 file 이다 (sha 를 Coder 가 적는다). R-TF-q 의 e26, e27 과 R-TF 의 다섯은 A100 의 평가 file 이 있으므로, 이 머신의 평가와 견주는 V-env (recipe split 16.3 의 문턱) 에 쓴다.
- H-p 의 seed 0 의 값은 이 머신의 평가로 낸다. 27.4 와 Analyst 에게 보낸 "seed 0 의 R-TF-q 는 평가 card 가 섞인다" 는 단서를 이 정함에 따라 쓰지 않는다. 대신 "seed 0 은 A100 에서 학습하고 RTX 3090 Ti 에서 평가했다 (V-env 통과 여부)" 를 붙인다.
- seed 3 은 27.4 대로 같은 card 에서 학습하고 평가한다.

## 29 Is the pull a false restoring force? M1–M3 on stored checkpoints (2026-12-08T05:02:05 UTC, 사용자의 말 (Paper 를 거쳐), Lab 의 부탁, 새 run 의 값 전)

1–28절의 판정, 문턱, 예측은 바뀌지 않는다. 이 절은 후보 F 를 넓힌 측정을 더한다. 모두 CPU 이고 저장 checkpoint 를 쓴다. 새 학습은 없다.

### 29.0 The claim, scope, exposure

- 사용자의 말 (2026-12-08, Paper 를 거쳐): (사용자 요청)
- 주장 (후보 P, 가짜 복원력): cloth 크기의 범위 밖 끌어옴은 학습한 latent 의 힘이 범위 밖 q 에서 학습 범위 쪽으로 미는 가짜 복원력이기 때문이다. 그 힘은 범위 끝까지의 거리에 비례하는 용수철 꼴이고, rollout 에서 쌓인다.
- 범위: cloth_sim 의 크기 안의 기전 주장이다. 일반 원리로 쓰지 않는다. M3 (개입) 은 원인을 확인하는 데만 쓰고 방법으로 내세우지 않는다 (크기 축을 과제마다 정해 줘야 하므로 과제 하나에 맞춘 방법이 된다).
- 노출의 단서: Paper 가 이미 나온 값 넷을 보고 이 주장을 맞춰 보았다. (가) size as dynamics 의 일정한 치우침 (반응 G 가 모든 크기에서 1 보다 작음), (나) mid4 후속의 차가 one step 에는 없고 rollout 에서만 생김, (다) manifold M3 의 S, (라) recipe split 의 H-loss (자기 출력 loss 가 0.10 배 천의 u_edge 를 늘림). Designer 도 넷을 모두 본 뒤다. 이 넷은 P 의 판정에 쓰지 않는다.

### 29.1 Rows and sets

| 조건 | 행 (checkpoint) |
|---|---|
| mid4 | DINO-WM mid4 (B) seed 1–3 (epoch 15), M seed 0–2 (61,170), C (PT-C) seed 0–2 (61,170) |
| 아홉 크기 | all9-lr seed 1, 2 (e30), PT-C seed 0, 1 (LC6-patch e30), R-TF seed 0–2 (recipe split e30), R-TF-q seed 1 (e30) |

- set: mid4 는 범위 안 1.00 배 (`ind`), 범위 밖 2.00, 2.48, 4.2 배. 아홉 크기는 범위 안 1.00 배, 범위 밖 4.2 배 (2.48 배는 아홉 크기의 범위 안이다) 와 0.10 배. episode 는 set 마다 row 0–19.
- rollout: 각 행의 평가 길 (mid4 후속, LC6-patch, recipe split 의 code) 로 실제 frame 0–3 뒤의 step 4–12 를 CPU 에서 다시 내고 token 을 저장한다 (저장 평가는 token 을 모두 저장하지 않았다). V-rerun: 다시 낸 rollout 의 천 pixel 이 저장 평가의 값과 맞다 (같은 episode, 상대 1e-3 안. CPU 와 저장 card 의 차를 적는다).

### 29.2 The size direction (probe) and its check

- probe: 실제 frame 의 token (C 의 표준화 공간, visual 196 × 384) 을 맞춤 frame 의 PCA 64 성분으로 줄인 뒤, ridge 로 ln(P_EncDec) (그 frame 의 Enc-Dec 천 pixel 의 log) 를 맞춘다. 맞춤 frame 은 범위 안 크기의 실제 frame 만이다 (mid4 는 학습 네 크기의 test row 20–59, 아홉 크기는 학습 아홉 크기의 test row 20–59). λ 는 맞춤 안의 episode 단위 5 겹 교차 검증 (10⁻³ … 10³) 으로 고른다.
- 크기 방향 w: probe 의 계수를 token 공간으로 되돌린 vector (196 × 384) 를 단위 길이로 한 것. 조건마다 하나 (mid4 의 w, 아홉 크기의 w).
- V-probe (값 전, probe 가 크기를 읽는지): 아래 셋을 모두 넘어야 M1, M2 를 읽는다.
  1. 범위 안의 맞춤에 쓰지 않은 실제 frame (row 0–19) 에서 R² ≥ 0.80.
  2. 범위 밖 실제 frame (mid4 의 2.00, 2.48, 4.2 배, 아홉 크기의 4.2, 0.10 배) 에서 probe 의 예측과 ln(P_EncDec) 의 set 평균의 기울기가 0.8–1.2 (범위 밖에서도 같은 기울기로 읽는다).
  3. 한 episode 안에서 probe 의 예측의 시간 변화가 ln(P_EncDec) 의 시간 변화와 상관 ≥ 0.5 (episode 마다의 Pearson 의 중앙값). 크기 말고 시간 (gripper 의 자리, 천의 움직임) 을 읽는 probe 를 막는다.
  - 넘지 못하면 그 조건의 M1, M2 는 "읽지 않음 (V-probe)" 이다.

### 29.3 M1: the false force along w

- model 의 가속: C, R-TF, R-TF-q 는 그 step 의 Δp (p 의 갱신. R-TF-q 는 p 가 없으므로 q 의 이차 차분), B, M, all9-lr 은 q_{k+1} − 2q_k + q_{k−1} (rollout token 의 이차 차분). 실제의 가속: 같은 episode, 같은 frame 의 실제 token 에서 같은 법 (C 류는 실제 frame 의 SG p 의 차분, 나머지는 실제 token 의 이차 차분).
  - 같은 행 안에서 model 과 실제를 같은 법으로 낸다. 행 사이의 크기 견줌은 같은 법을 쓰는 행끼리 (C 류끼리, 이차 차분 행끼리) 와, 각 행의 실제와의 비로 한다 (아래 φ̃).
- 가짜 힘의 크기 방향 성분: φ_k = −σ · ⟨a_model,k − a_real,k, w⟩. σ 는 범위 밖의 쪽 (큰 쪽 +1, 작은 쪽 −1) 이라, φ_k > 0 이면 범위 쪽으로 민다. 범위 안 set 은 σ = +1 로 두고 부호를 바꾸지 않고 적는다.
- 정규화: φ̃ = φ̄ ÷ ⟨\|⟨a_real, w⟩\|⟩ (set 의 step 4–12, episode 의 평균의 비). 실제 가속의 크기 방향 성분의 크기에 견준 몫이라 행의 가속을 내는 법과 상관없이 견줄 수 있다.
- 양: set 마다 φ̃ 의 episode 평균과 구간 (episode bootstrap, set 마다 `default_rng(0)`, 10,000 번). 행의 값은 seed 의 평균 (mid4 의 B 는 seed 1–3).
- 용수철 꼴 (서술): 범위 밖 set 의 φ̃ 를 그 set 의 d (mid4 후속의 d, 범위 끝까지의 log 거리) 에 대해 원점을 지나는 직선으로 맞춘 기울기 k_spring 과 맞음의 R². 세 크기 (2.00, 2.48, 4.2) 의 점 셋이다.

### 29.4 M2: does it add up to u?

- episode 마다 step k 까지의 누적 Φ_k = Σ_{j=4}^{k} φ_j (정규화 전, w 의 단위) 와, 같은 episode 의 rollout 의 g(k) (mid4 후속의 g: 범위 쪽으로 옮긴 log 크기, step k 의 값) 의 Pearson 상관 ρ 와 기울기 β (g 를 Φ 에 대해).
- 양: 4.2 배 set 의 episode 마다의 ρ 의 중앙값, β 의 중앙값과 구간 (episode bootstrap).
- 읽기: P 가 맞으면 ρ 가 크고 β > 0 이다.

### 29.5 M3: substitute the real force along w (oracle, 원인의 확인만)

- rollout 의 step 마다 model 의 다음 state 를 내고, 그 가속의 w 성분을 같은 frame 의 실제 가속의 w 성분으로 바꾼다 (나머지 성분은 model 의 것). 실제 가속을 쓰므로 실제 쓸 수 있는 방법이 못 된다 (oracle).
- 대조: 같은 크기의 무작위 단위 방향 r (w 와 직교화, `default_rng(0)` 의 고정 다섯) 에 대해 같은 바꿈을 한다.
- 양: 4.2 배의 u (mid4 후속의 도구, 같은 decoder 쌍) 의 바뀜 Δu_w = u(바꿈) − u(원래), Δu_r (다섯의 평균). 대상은 mid4 의 B, M, C (각 seed 의 평균).
- 범위 안 1.00 배의 e (rollout 크기 오차) 와 E1 도 바꿈 전후로 적는다 (바꿈이 범위 안을 망치지 않는지).
- 주의: u 는 decoder 가 읽은 크기이고 w 는 probe 의 크기 방향이라, w 를 바꾸면 u 가 줄어드는 몫에는 정의가 겹친 몫이 있다. 이 때문에 판정에는 Δu_w 의 크기와 함께 무작위 방향 대조와, B 와 C 사이의 차를 함께 쓴다 (29.6).

### 29.6 Verdict for P (mid4, 4.2 배; 아홉 크기는 서술)

| 조건 | 양 | P 의 예측 |
|---|---|---|
| P1 | B 의 φ̃ (4.2 배) | 범위 쪽 (> 0), 아래 끝 > 0 |
| P2 | B 의 φ̃ (1.00 배) | \|φ̃(1.00)\| ≤ 0.25 × φ̃(4.2) (범위 안에서는 0 근처) |
| P3 | φ̃_B − φ̃_C (4.2 배) | > 0 이고 아래 끝 > 0 (PT-C 의 가짜 힘이 작다) |
| P4 | B 의 ρ (M2, 4.2 배) | 중앙값 ≥ 0.5 이고 β 의 아래 끝 > 0 |
| P5 | B 의 Δu_w 와 Δu_r (M3, 4.2 배) | Δu_w ≤ −0.5 × u_B(4.2) 이고 \|Δu_r\| < 0.05 |

| 판정 | 조건 |
|---|---|
| P 남는다 | V-probe 를 넘고 P1–P5 가 모두 예측대로 |
| P 거짓 | V-probe 를 넘고, P1 이 반대 쪽 (φ̃ 의 위 끝 ≤ 0) 이거나 P5 에서 \|Δu_w\| < 0.05 (크기 방향의 가짜 힘을 바꿔도 u 가 거의 바뀌지 않음) |
| 가르지 못함 | 그 밖 (V-probe 를 넘지 못한 때 포함) |

- P3 만 반대 쪽 (C 의 가짜 힘이 B 보다 크거나 같음) 이면 거짓으로 적지 않고 "가짜 복원력은 있으나 PT-C 의 이득을 설명하지 못한다" 를 적는다 (가르지 못함의 한 꼴).
- 차례의 예측 (Paper: 세기 DINO-WM > PT-C > R-TF) 은 서술이다: mid4 의 φ̃ 를 B, M, C 의 차례로, 아홉 크기의 4.2 배와 0.10 배의 φ̃ 를 all9-lr, PT-C, R-TF, R-TF-q 의 차례로 적고, k_spring 도 같다.
- F 와의 관계: P 는 F (14절) 를 넓힌 후보다. P 의 판정은 F 의 판정 (14.3, 16.2b) 을 바꾸지 않는다. F 가 "남는다" 이고 P 도 "남는다" 이면, "속도에 의존하는 힘을 표현하는 꼴이 범위 밖에서 가짜 복원력을 덜 낸다" 를 서술로 함께 적는다.

### 29.7 Checks added

| Check | 통과 | 넘지 못하면 |
|---|---|---|
| V-rerun | 29.1 대로 다시 낸 rollout 이 저장 평가와 맞다 | 고친다 |
| V-probe | 29.2 의 셋 | M1, M2 는 읽지 않음 |
| V-accel | 실제의 가속을 내는 code 가 알려진 이차식 열에서 정확하다 (이차 차분과 SG 의 차분 모두) | 고친다 |
| V-oracle | M3 에서 w 성분을 model 의 값으로 두면 (바꾸지 않으면) 원래 rollout 과 bit 같다 | 고친다 |

### 29.8 Cost

- 모두 CPU 다. rollout 을 다시 내는 일 (행 열네 × set 넷 × episode 20 × step 아홉) 이 가장 크고, CPU 에서 4–10 시간으로 어림한다. M3 는 B, M, C 의 아홉 run 에 바꿈 여섯 (w 하나와 무작위 다섯) 이라 rollout 54 벌 (4.2 배의 20 episode) 이다. 합 CPU 8–16 시간, 0 CU.
- 이 머신의 CPU 에서 다른 CPU 일 (E1, E7, F1) 과 함께 돌릴 때는 torch thread 를 넷에서 여덟으로 묶는다 (공유 CPU 의 규칙).

### 29.9 Predictions (Designer, 29.0 의 단서를 본 뒤, Analyst 가 기록한다)

| # | Quantity | 예상 |
|---|---|---|
| 29 | V-probe 를 넘는다 (mid4) | 55 % |
| 30 | P1 (B 의 4.2 배 가짜 힘이 범위 쪽) | 70 % |
| 31 | P3 (B 의 가짜 힘이 C 보다 큼) | 55 % |
| 32 | P5 (oracle 의 바꿈이 u 를 절반 넘게 줄이고 무작위는 거의 0) | 40 % |
| 33 | P 가 "남는다" | 20 % |

- 까닭: one step 의 반응이 모든 크기에서 작았다 (size as dynamics) 는 것은 치우침이 범위 밖에서만 생기지 않는다는 뜻일 수 있다 (P2 를 넘지 못할 수 있다). probe 가 크기와 함께 천의 자세를 읽으면 V-probe 를 넘지 못한다.

### 29.10 Requests added

- Coder: 29.1 의 rollout 다시 내기 (각 행의 평가 code 를 부르는 새 file, token 저장), probe 와 V-probe, M1 (가속, 투영, φ̃, k_spring), M2, M3 (oracle 바꿈, 무작위 대조), report, 29.7 의 시험. 값 전에 알릴 것: CPU 시간 어림, rollout token 의 크기 (disk).
- Engineer: 기준에 29절. Analyst: 예측 29–33 의 기록, 봉인 script 에 P 의 판정 (29.6).

## 30 CPU jobs beside training, and the stop of E3 and F2a (2026-12-08T05:10:46 UTC, Engineer 의 알림, 새 run 의 값 전)

판정, 문턱, 예측은 바뀌지 않는다.

- 사실 (Engineer): 2026-12-08T05:05Z 에 Engineer 의 확인 하나가 이 머신의 RAM 을 다 써서 학습 중이던 E3 (GPU 0) 와 F2a (GPU 1) 가 멈췄다.
- CPU 의 일 (E1, E7, F1, 29절의 M1–M3, 확인의 code) 은 학습이 도는 동안 하나씩, process 하나의 memory 상한 8 GB 안에서 돌린다 (Engineer 의 기준 X70). torch thread 는 넷에서 여덟이다 (29.8).
- E3 와 F2a 의 멈춤은 host 의 사고다 (8절, 14.3). 학습 발산이나 gate 의 실패로 세지 않는다.
  - code 가 지원하면 마지막 저장 state (last.pt) 에서 다시 시작한다 (LC6-patch 15절의 법). 다시 시작한 run 의 첫 step 들이 멈추기 전의 같은 step 과 같은 batch 차례를 쓰는지 Engineer 가 본다. 다시 시작한 자리 (step) 를 기록하고, 판정 문장의 단서로 "host 의 사고로 step <n> 에서 다시 시작" 을 붙인다.
  - 지원하지 않거나 state 가 없으면 같은 seed 로 처음부터 한 번 다시 학습한다 (8절). 두 번째도 사고로 끝나지 못하면 그 행은 "없음 (host)" 이다.
- 이 멈춤으로 6.2, 14.5, 16.3, 19절, 27.5 의 차례가 늦어진다. 차례 자체 (어느 card 에서 무엇 다음에 무엇) 는 바뀌지 않는다.

## 31 E3 and F2a restart from the beginning (2026-12-08T05:12:41 UTC, Lab 의 결정, 새 run 의 값 전)

판정, 문턱, 예측은 바뀌지 않는다. 30절의 E3 와 F2a 에 대한 줄을 이 절로 바꾼다 (30절은 지우지 않는다).

- Lab 의 결정: E3 와 F2a 는 last.pt 에서 다시 시작하지 않고 같은 seed 로 처음부터 다시 학습한다 (Hardware 가 맡는다). 까닭: resume 의 길이 끊기지 않은 run 과 bit 같은지 확인한 적이 없다. 8절의 "같은 seed 로 한 번 다시" 와도 맞다.
- Hardware 의 기록: 05:05:20Z 에 MemAvailable 약 600 MiB 에서 RAM watcher 가 E3 (GPU 0, 40,800 / 61,170 step 기록) 와 F2a (GPU 1, 6,200 / 61,170 step 기록) 를 멈췄다. 원인은 같은 host 의 CPU 일 (Engineer 의 확인, RSS 약 31.5 GB) 과 Coder 의 test 다. 05:05:23Z 에 wrapper 의 실수로 E3 가 resume 으로 다시 떴다가 05:07:38Z 에 다시 멈췄고, 이 resume run 은 쓰지 않는다. 앞 run 은 `*_host_stop_1` folder 로 옮겨 남겼고 그 last.pt 는 쓰지 않는다. 05:11:00Z 에 두 run 을 같은 seed 로 처음부터 다시 시작했다.
- 판정 문장의 단서: "host 의 사고로 한 번 처음부터 다시 학습함 (멈춘 step: E3 40,800, F2a 6,200)". 이 다시 학습이 8절의 "한 번" 이다. 두 번째도 사고로 끝나지 못하면 그 행은 "없음 (host)" 이다.
- 앞으로 resume 을 쓰는 조건: Engineer 가 먼저 그 resume 판이 끊기지 않은 run 과 같은지 확인해야 한다 (같은 seed 로 짧게 끊기지 않은 run 과, 같은 step 에서 끊고 resume 한 run 을 내어 그 뒤 몇 step 의 loss 와 weight 가 bit 같음). 확인을 넘지 않은 resume 판은 쓰지 않고 처음부터 다시 학습한다. 30절의 "code 가 지원하면 last.pt 에서" 는 이 확인을 넘은 때로 읽는다.

## 32 V-frame by eye only (2026-12-08T05:38:02 UTC, Engineer 의 표본 C, 24절의 규칙, 새 run 의 값 전)

판정, 문턱, 예측은 바뀌지 않는다. 24절의 규칙대로 V-frame 의 자동 부분을 쓰지 않고, 눈 확인을 넓힌다.

- 사실 (Engineer, `results/lab/shared/engineer/vframe_eye_counts_C_20261208.json` 254df5d3, mask 를 보기 전에 기록): 표본 C 의 열 장은 눈으로 모두 두 조각이다. 23절의 closing 2 로 센 수는 표본 A 20 / 20, B 20 / 20, C 7 / 10 이 맞았다. closing 0, 1, 3 에서도 C 의 같은 세 장이 어긋났고, closing 0 과 1 에서는 A, B 에서도 어긋났다.
- 까닭 (Engineer, `runs/lab/engineer_scratch/vframe_eye/png/mask_C3.png`): 흐리게 번진 천은 색의 대부분이 천 mask 의 hue 와 채도의 문턱 밖이라 mask 가 천의 일부만 잡는다. 남은 mask 가 작으면 (147 px, 72 px) 넓이 5 % 의 문턱이 4–7 px 이 되어 작은 점들이 조각으로 셈해진다. closing 의 크기로는 고칠 수 없다.
- 정함 (24절의 마지막 줄): V-frame 의 자동 부분 (성분 세기) 은 판정에 쓰지 않는다. V-frame 은 눈 확인만으로 낸다. 16.1 의 눈 확인을 아래처럼 넓힌다 (자동 부분이 맡던 checkpoint 마다의 확인을 눈이 맡는다):
  - 대상: V-frame 이 붙는 행 (F2a, F2b, T1 의 칸, R1, R1b) 의 checkpoint 다섯 모두.
  - frame: checkpoint 마다 범위 안 1.00, 0.60, 1.60 배의 row 0 의 step 6, 9, 12 (checkpoint 하나에 아홉 장).
  - 기록: Analyst 가 지표를 보기 전에 frame 마다 "조각남", "가장자리가 번짐 (천의 경계가 두 patch 넘게 흐림)", "꼴을 지킴" 가운데 하나를 적는다. 같은 frame 의 실제 (Enc-Dec) frame 이 두 조각이면 (접힘) model 의 두 조각은 "조각남" 으로 세지 않는다.
  - checkpoint 의 통과: 세 episode 의 step 12 가운데 둘 이상이 "조각남" 이나 "번짐" 이면 그 checkpoint 는 넘지 못한다.
  - 행의 통과: G1–G3 와 눈 확인을 함께 넘은 checkpoint 가 다섯 가운데 넷 이상.
- 한계에 더한다: 18. 이 사실은 천 mask 가 흐리게 번진 천을 덜 센다는 뜻이다. 번진 천을 그리는 행에서는 천 pixel 로 낸 양 (G2 의 e, u) 이 실제로 그려진 천보다 작은 쪽으로 치우칠 수 있다. V-frame 이 그런 행을 판정에서 빼는 까닭이다. V-frame 을 넘은 행의 u 에도 이 몫이 조금 남을 수 있다.
- 23–26절의 표본 A, B, C 와 눈 세기는 도구 확인의 기록으로 남는다 (판정에 쓰지 않는다).

## 33 Two independent eye counts for V-frame (2026-12-08T05:39:45 UTC, Lab 의 결정, 새 run 의 값 전)

판정, 문턱, 예측은 바뀌지 않는다. 32절의 눈 확인을 한 사람에게 맡기지 않는다.

- Engineer 와 Analyst 가 32절의 frame (checkpoint 다섯 × 범위 안 세 episode × step 6, 9, 12) 을 서로의 기록을 보지 않고 따로 본다. Engineer 가 먼저 보고 기록을 잠근다 (file 과 sha 를 Lab 에 알림). Analyst 는 그 뒤에 Engineer 의 기록을 열지 않고 본다.
- 두 사람 모두 그 행의 지표 (G1–G3, u, D 의 값) 를 열기 전에 본다. 기록의 시각을 적는다.
- 두 기록의 checkpoint 마다의 통과 (32절의 규칙: 세 episode 의 step 12 가운데 둘 이상이 "조각남" 이나 "번짐" 이면 넘지 못함) 가 다섯 checkpoint 모두에서 같으면 그 값을 쓴다. 하나라도 다르면 그 행의 V-frame 은 "읽지 못함 (두 눈 셈이 다름)" 이고, 그 행은 gate 를 넘은 행으로 세지 않는다 (그 행을 핵심으로 쓰는 후보의 판정은 "가르지 못함", 13.6 의 법).
- frame 하나의 표시 (조각남 / 번짐 / 꼴을 지킴) 가 달라도 checkpoint 의 통과가 같으면 같은 것으로 본다. frame 마다의 일치 몫은 서술로 적는다.
- 이 규칙은 V-frame 이 붙는 모든 행 (F2a, F2b, T1 의 칸, R1, R1b) 에 쓴다.

## 34 A DeLaN-form row: mass geometry instead of a free velocity force (LG) (2026-12-08T05:43:45 UTC, 사용자의 말 (Paper 를 거쳐), Lab 의 부탁, 새 run 의 값 전)

1–33절의 판정, 문턱, 예측은 바뀌지 않는다. 이 절은 행 LG 와 그 판정 H-LG 를 더한다.

### 34.0 Why, scope, exposure

- 사용자의 말 (2026-12-08, Paper 를 거쳐): (사용자 요청), (사용자 요청).
- 까닭 (Paper, Lab 이 전함): PT-C 의 p 는 SG 로 낸 token 의 속도 q̇ 이고, 정준 운동량과 다르다. 상태 (q, q̇) 는 Lagrangian 의 좌표다. PT-A, PT-B 는 그 속도를 운동량처럼 두고 분리형 H 를 강제한 판이다 (Cranmer et al., arXiv 2003.04630 의 지적과 같은 꼴). Euler–Lagrange 식에는 위치에 의존하는 질량과 속도에 의존하는 겉보기 힘 (14.1 의 Γ 항) 이 구조로 들어 있다.
- 범위: cloth 크기 안의 기전 주장이다. 논문에서는 H-LG 가 "남는다" 일 때만 "PT-C 의 state 를 Lagrangian 꼴로 읽는 것이 맞다" 는 해석 문장으로 쓰고, 아니면 뺀다.
- 제한 (값 전): token 마다의 질량 block 만 다룬다. token 사이의 Γ 는 V 의 attention 과 τ 에만 남는다. 196 × 384 = 75,264 차원의 전체 질량은 다루지 않는다.
- 노출의 단서: LC6-patch, dissipative, solver step, mid4 후속의 값을 본 뒤에 썼다. 특히 PT-B 와 그 감쇠 판 D, 힘 판 F (f(q, u)) 가 범위 안 gate (G3) 를 넘지 못한 것을 안다.

### 34.1 The row

- state: q_i (C 의 표준화 token 384), q̇_i = p_i (anchor frame 넷의 causal SG, C 와 같다).
- Lagrangian: L = Σ_i ½ q̇_iᵀ M_i(q) q̇_i − V(q, u).
  - V: PT-B 의 V (token 을 보는 transformer 가 출력 token 마다 scalar 를 내고 196 개를 더함, action embedding 을 token 마다 붙임). h_i 는 그 transformer 의 출력 token i (394).
  - M_i(q) = diag(softplus(d_i)) + U_i U_iᵀ + 10⁻³ I. d_i = Linear(394 → 384)(h_i), U_i = Linear(394 → 384 × r)(h_i), r = 16 (값 전에 정함, 34.4 의 비용 규칙으로만 줄인다). 양정치가 보장된다.
- 일반화 힘 (DeLaN, Lutter et al., arXiv 1907.04490 의 τ): τ_i = g_i(h_i) − γ ⊙ q̇_i. g_i = Linear(394 → 384)(h_i) (위치와 action 의 힘, 집게 힘을 받는 자리), γ = softplus(θ) (384, 모든 token 이 함께 쓰는 선형 감쇠).
  - τ 에 q̇ 의 자유 함수를 넣지 않는 까닭: 속도에 의존하는 몫이 질량의 기하 (M 이 q 에 의존해서 생기는 항) 로만 들어오게 해야 F2a (자유 힘 f(q, p, u)) 와 갈린다. 선형 감쇠만 따로 받는다 (DeLaN 의 τ 와 dissipative 의 D 와 같은 자리).
- 가속 (Euler–Lagrange): token 마다 M_i q̈_i = τ_i − ∂V/∂q_i − (Ṁ q̇)_i + ½ ∂/∂q_i (Σ_j q̇_jᵀ M_j q̇_j).
  - Ṁ q̇ 은 M 을 q 의 방향 q̇ 로 미분한 값 (forward-mode JVP, 모든 token 의 q 를 함께 움직임) 에 q̇ 을 곱한 값이다. 두 번째 항은 scalar Σ_j q̇_jᵀ M_j q̇_j 의 q 에 대한 기울기 (reverse-mode) 다. M_i⁻¹ 은 Woodbury 식으로 낸다 (rank 16).
- 적분: velocity Verlet (kick ½ − drift − kick ½, 다른 Hamiltonian 판의 KDK 와 같은 차례). 한 frame 간격을 1 step 으로 건넌다 (PT-B, F2a 와 같음). T1 의 substep 은 쓰지 않는다 (34.3 에서 T1 의 결과로 읽는다).
- recipe: C 와 같다 (mid4 목록, clip 13, 자기 출력 7 step, q 와 q̇ 의 loss 항 (q̇ 의 참조는 `p_interp_series`), lr 5e-5 warmup 611 뒤 cosine, 61,170 step, batch 8, fp32, dropout 0, checkpoint 다섯). seed 0.
- 처음 weight: V 의 transformer 와 action embedding 은 PT-B 의 seed 0 규칙. d 의 처음 값은 softplus(d) = 1 이 되게 (bias), U, g 는 0, γ 는 softplus(θ) = 0.01. 처음 state 에서 M_i = (1 + 10⁻³) I 이다.
- V-reduce-LG: U = 0, d 가 상수, γ = 0, g = 0 이면 LG 의 one step 이 T = ½ (1 + 10⁻³)⁻¹ \|q̇\|² 의 분리형 Hamiltonian 의 같은 leapfrog 와 상대 1e-6 안에서 같다 (질량이 상수면 Euler–Lagrange 의 기하 항이 0).

### 34.2 Gate and marks

- gate: mid4 6.1 (G1–G3) 과 V-frame (32–33절: 두 사람의 눈 확인, checkpoint 다섯) 을 함께. 다섯 가운데 넷 이상.
- gate 를 넘으면: 4.2 배의 u 를 4.1 의 표시로 C 와 견주고 (ref C 세 seed), F2 의 행 (gate 를 넘은 것) 과 짝 차의 표시 (27.2 의 법) 로 견준다. 29절의 가짜 힘 φ̃ (4.2 배) 를 LG 에서도 내어 B, C, F2 와 나란히 적는다 (서술).
- 범위 안의 비슷함: 범위 안 다섯 크기의 ln(E1_LG ÷ E1_F2) 의 평균의 절댓값이 0.10 이하면 "범위 안을 비슷하게 맞춘다" (F2 는 F2b 를 앞에, F2b 가 gate 를 넘지 못하면 F2a).

### 34.3 H-LG verdict (seed 하나, 예비)

| LG | F2 (a 나 b 가운데 하나라도) | T1 (16.2) | 판정과 문장 |
|---|---|---|---|
| 넘음 | 넘음, 범위 안이 비슷함 | – | H-LG 남는다. "속도 의존 항을 질량의 기하로 담을 수 있다" (token 마다의 질량 block 으로) |
| 넘음 | 넘음, 범위 안이 비슷하지 않음 | – | H-LG 남는다. 범위 안의 차 (ln E1 비) 를 함께 적는다 |
| 넘음 | 넘지 못함 | – | H-LG 남는다. "질량의 기하를 가진 꼴은 넘고 자유 힘의 꼴은 넘지 못했다" (서술을 붙임) |
| 넘지 못함 | 넘음 | – | H-LG 거짓 (token 마다의 질량 block 안에서). "자유 힘이 필요하다 (token 마다의 질량의 기하로는 모자랐다)" |
| 넘지 못함 | 넘지 못함 | "시간 전개가 몫이다" 나 "둘 다 몫이다" | 가르지 못함. "1 step 의 적분 아래에서 실패" |
| 넘지 못함 | 넘지 못함 | 그 밖 (T1 을 하지 않음 포함) | H-LG 거짓 (KDK 꼴 안에서). 16.2b 의 셋째 줄과 같은 단서 |
| V-frame 읽지 못함 (33절) | – | – | 가르지 못함 |

- H-LG 는 F (14절) 와 P (29절) 의 판정을 바꾸지 않는다. H-LG 가 남으면 F 의 판정 문장에 "질량의 기하로도 같은 몫을 낸다" 를 서술로 붙인다.
- Lab 이 전한 예측 (F): LG 는 분리형 PT-B 와 달리 범위 안 gate 를 넘는다. 결과 때 서술로 견준다.

### 34.4 Cost, card, order

- 비용: 힘 하나를 낼 때마다 V 의 기울기 (PT-B 와 같음) 에 더해 M 의 JVP 와 이차형식의 기울기가 더해진다. PT-B 의 한 step 의 2–4 배로 어림한다. PT-B 꼴 run 이 RTX 3090 에서 약 14 시간이었으므로 LG 는 RTX 3090 계열에서 30–55 시간, RTX 3060 에서 그 2–3 배다 (Hardware 의 bench 로 고친다). GPU memory 는 JVP 의 graph 로 PT-B 의 1.5–2.5 배로 어림한다 (Hardware 의 bench).
- 정함 (값 전, bench 로만): 이 머신의 card 에서 500 step bench 로 61,170 step 의 어림이 48 시간 이하면 r = 16 으로 한다. 넘으면 r = 4 로 bench 해 48 시간 이하면 r = 4. 넘으면 U 를 빼고 대각 질량 (r = 0) 으로 bench 한다. 그것도 48 시간을 넘으면 LG 를 하지 않고 Lab 에 알린다. 정한 r 을 판정 문장에 적는다.
- card: 이 머신의 card 둘은 하루 넘게 차 있다 (Lab). 줄에 넣는 자리: GPU 0 (RTX 3090 Ti) 의 R1b 뒤, T1-p8 앞. RTX 3090 Ti 에서 4.2 배의 u 를 C seed 0 과 같은 card 종류로 견줄 수 있다.
- remote RTX 3060 의 길 (Lab 이 낸 길): host 가 공개 dataset `hanbin5/cloth-sim` 에서 mid4 의 token cache 를 다시 만들고 (3060 에서 30–45 분), 이 머신 cache 의 표본과 V-token (상대 1e-2) 으로 견준다. 학습 card 가 다르면 20절의 규칙 (card 와 torch 를 판정 문장에, 평가는 이 머신의 RTX 3090 Ti) 을 쓴다. 3060 에서 48 시간 규칙을 넘을 가능성이 커서, 이 머신의 줄을 먼저 권한다.

### 34.5 Checks added

| Check | 통과 | 넘지 못하면 |
|---|---|---|
| V-reduce-LG | 34.1 | 고친다 |
| V-EL | 손으로 쓴 작은 Lagrangian (질량이 q 에 의존하는 2 차원 예) 에서 code 의 q̈ 가 해석해와 상대 1e-6 안 | 고친다 |
| V-spd | 모든 batch 에서 M_i 의 가장 작은 고윳값이 10⁻³ 이상 (표본 frame 100) | 고친다 |
| V-pair-LG | LG 의 config 가 PT-B seed 0 의 config 와 34.1 의 칸 (질량, τ, 적분) 과 seed, 시각, card 만 다르다 | 고친다 |

### 34.6 Predictions (Designer, 34.0 의 단서를 본 뒤, Analyst 가 기록한다)

| # | Quantity | 예상 |
|---|---|---|
| 34 | LG 가 48 시간 규칙 안에서 돈다 (r 의 값과 상관없이) | 55 % |
| 35 | LG 가 gate (V-frame 포함) 를 넘는다 | 20 % |
| 36 | H-LG 가 "남는다" | 15 % |

- 까닭: dissipative 의 F (위치만의 힘과 감쇠) 는 G3 에서 0 / 5 였다. 질량의 기하를 더해도 같은 KDK 의 1 step 이고, token 마다의 질량 block 은 token 사이의 겉보기 힘을 담지 못한다.

### 34.7 Requests added

- Coder: LG 의 model 과 trainer (dissipative 와 F2 의 code 를 고치지 않고 부르는 새 file, JVP 와 Woodbury), 평가와 report 에 LG, 34.5 의 시험. 값 전에 알릴 것: parameter 수, r = 16, 4, 0 의 bench (Hardware 와 함께).
- Engineer: 기준에 34절. Hardware: 34.4 의 bench 와 차례. Analyst: 예측 34–36 의 기록, 봉인 script 에 34.2–34.3, V-frame 의 둘째 눈 셈.

## 35 H-LG cells missing from the 34.3 table (2026-12-08T05:49:21 UTC, Analyst 의 물음, 새 run 의 값 전)

34.3 의 표에 없는 칸을 정한다. 1–34절의 판정, 문턱, 예측은 바뀌지 않는다. Analyst 의 봉인 script 9 판 (`pm_read_v9.py`) 의 읽기 가운데 아래 첫 줄만 바뀐다.

| LG | F2 | T1 | H-LG |
|---|---|---|---|
| 넘음 | 아직 읽지 못함 | – | 남는다. 34.3 의 첫 세 줄은 F2 가 어떻든 "남는다" 이므로 판정은 F2 를 기다리지 않는다. 판정 문장은 F2 를 읽은 뒤에 34.3 의 해당 줄로 고르고, 그 전에는 "F2 와의 견줌은 F2 를 읽은 뒤" 를 붙인다 |
| 넘지 못함 | 아직 읽지 못함 | – | 가르지 못함 (F2 를 아직 읽지 못함) |
| 넘지 못함 | 넘지 못함 | 아직 읽지 못함 (run 이 남아 있음) | 가르지 못함 (T1 을 아직 읽지 못함) |
| 넘지 못함 | 넘지 못함 | 하지 않음 (16.3 의 48 시간 규칙) | 거짓 (1 step 의 KDK 안에서). 16.2b 의 넷째 줄과 같은 단서. 34.3 의 "그 밖 (T1 을 하지 않음 포함)" 의 줄을 이렇게 읽는다 |
| 하지 않음 (34.4 의 48 시간 규칙) | – | – | 판정 없음 (LG 를 하지 않음). "가르지 못함" 과 세지 않는다 |

- F2 를 "읽음" 은 F2a 와 F2b 가 모두 V-frame (33절) 까지 나온 때다. 하나라도 gate 를 넘었으면 다른 하나를 기다리지 않는다 (34.3 의 "a 나 b 가운데 하나라도").
- result 를 쓸 때 "아직 읽지 못함" 의 칸이 남아 있으면 그 판정은 잠정이라고 적고, 칸이 채워지면 새 절로 고친다.

## 36 LG facts and one choice: the start of U, the pair config, and the second kick (2026-12-08T06:20:28 UTC, Coder 의 알림, 새 run 의 값 전)

판정, 문턱, 예측은 바뀌지 않는다. 34.1 의 줄 하나 (U 의 처음 값) 와 34.5 의 줄 하나 (V-pair-LG 가 견주는 config) 를 이 절의 줄로 바꿔 읽는다.

- parameter 수 (seed 0): PT-B 19,618,917, LG r = 16 22,349,541, r = 4 20,529,381, r = 0 19,922,661. PT-B 의 운동 에너지 parameter (log_s, L_kin) 는 처음 weight 의 뽑기 차례를 PT-B 와 bit 같게 하려고 만들어 두고 LG 의 힘에는 쓰지 않는다. 위 수에 들어 있다. 받는다.
- U 의 처음 값 (고침): 34.1 의 "U 는 0" 은 틀렸다. M 의 U 몫이 U Uᵀ 이라 U = 0 에서는 U 에 대한 기울기가 정확히 0 이고, U 가 학습 내내 0 에 머문다 (Coder 의 test 6). 18절의 F2b 의 W 와 같은 사정이다.
  - 정함: Coder 의 안대로 U 의 Linear 는 bias 0, weight 는 torch 의 기본 초기화에 0.01 을 곱한 값이다. 받는다.
  - 까닭: 0.01 을 곱하지 않은 기본 초기화면 처음 M 이 단위 행렬에서 멀어진다. 0.01 배면 처음 M 은 (1 + 10⁻³) I 에 작은 U Uᵀ 가 더해진 꼴이다. 34.1 의 "처음 state 에서 M_i = (1 + 10⁻³) I" 는 "처음 state 에서 M_i 는 (1 + 10⁻³) I 에 가깝다" 로 바꿔 읽는다. d, g, γ 의 처음 값은 34.1 대로다.
  - V-reduce-LG 는 U 를 0 으로 놓고 보므로 바뀌지 않는다.
  - 한계 (서술): U 가 작은 값에서 시작하면 U 의 기울기도 U 에 비례해 작다. 학습 앞쪽에서 U 가 늦게 자랄 수 있다. 다섯 checkpoint 의 \|U\| 의 중앙값을 run 기록에 적는다 (판정 밖).
- V-pair-LG 가 견주는 config (고침): mid4 목록에는 PT-B 의 run 이 없다. F2 의 V-pair 처럼 C mid4 seed 0 의 config 와 견준다. 공유 tensor 가 같고, LG 의 칸 (질량, τ, 적분) 과 seed 의 뽑기 차례, 시각, card 만 다르면 통과다.
- 둘째 kick: 가속은 (q′, q̇_half) 에서 낸다. F2 와 같은 explicit velocity Verlet 이다. 받는다. 가속이 속도에 의존하므로 이 적분은 symplectic 이 아니다. 판정 문장의 "KDK 꼴" 은 이 explicit 꼴을 가리킨다 (서술).
- bench: r = 16, 4, 0 의 500 step bench 는 runner 가 RTX 3090 Ti 에서 하고, 결과를 `runs/ptc_mech/lg_s0/` 의 file 로 알린다. 34.4 의 규칙으로 r 을 고른다.

## 37 F2c: the F2b form with the size of the Γ term limited (2026-12-08T08:17:11 UTC, 사용자의 말 (사용자 요청) (Paper 를 거쳐), Lab 의 부탁, 새 run 의 값 전)

1–36절의 판정, 문턱, 예측은 바뀌지 않는다. F2b 의 판정 (학습 발산이라 gate 를 넘지 못함, F 는 "남는다" 가 될 수 없음) 도 바뀌지 않는다. 이 절은 행 F2c 와, F 의 규칙에서 F2b 의 자리에 F2c 를 넣은 새 읽기를 더한다.

### 37.0 Why, and exposure

- 사용자의 말 (2026-12-08, Paper 를 거쳐, Lab 이 전함): latent force 를 더 밀고 싶다는 뜻과 (사용자 요청).
- 노출의 단서:
  - F2b seed 0 은 step 200 (warmup 안, lr 1.6e-5) 의 첫 기록에서 loss 가 유한하지 않았다 (Hardware, Engineer, 2026-12-08T08:07Z). F2b 의 500 step bench 도 finite 가 false 였다.
  - Engineer 의 읽기: 힘 −C(h)(Wv)² 은 위로 묶이지 않아 자기 출력 rollout 에서 커질 수 있다 (확인하지 않은 읽기).
  - F2b 의 진단 (`f2b_diag.py`, step 마다 loss, grad norm, \|g\|, \|C(h)(Wv)²\|, \|v\|) 은 이 절을 쓴 뒤 GPU 0 에서 돈다. 진단은 학습의 흐름만 보는 서술이고 판정 값이 아니다. 37.2 의 고름에 진단을 쓰는 규칙은 진단 전에 여기에 적는다.
  - F2a 는 돌고 있고 그 값은 보지 않았다.

### 37.1 The row

- 꼴: F2b 와 같다 (PT-B 의 두 kick 에 f_i = g_i(q, u) − Γ_i(q)[v_i, v_i], Γ_i = C_i(q) · ((W v)²), 14.3). 바뀌는 것은 Γ 항의 크기를 제한하는 장치뿐이고, 37.2 에서 고른다.
- 나머지는 F2b 와 같다: recipe (mid4 목록, clip 13, 자기 출력 7 step, q 와 p 의 loss 항, lr 5e-5 warmup 611 뒤 cosine, 61,170 step, batch 8, fp32, gradient clip, checkpoint 다섯), data, token, KDK 의 차례 (둘째 kick 은 (q′, p_half), 18절), 처음 weight (g 와 C 는 0, W 는 기본 초기화, 나머지는 PT-B 의 seed 0 규칙), 평가. seed 0. card 는 RTX 3090 Ti (GPU 0, F2b 와 같음).

장치 셋:

| # | 장치 | 정의 (값 전) |
|---|---|---|
| 1 | 출력 제한 | Γ 대신 c · tanh(Γ ÷ c) 를 쓴다 (성분마다). c 는 data 칸이다: 학습 split 의 범위 안 clip 에서 `default_rng(0)` 으로 고른 2,000 개의 실제 p (`p_interp_series`, 표준화 token 공간) 의 한 model step 의 변화 \|p_{t+1} − p_t\| 를 모든 성분, token, t 에 걸쳐 모은 분포의 99.9 번째 분위수. 평가 file 과 범위 밖 값은 쓰지 않는다. c 와 목록의 sha 를 학습 전에 `runs/ptc_mech/f2c_s0/c.json` 에 적고 Engineer 가 V 한다 |
| 2 | 무게를 천천히 올림 | Γ 항에 무게 λ(t) 를 곱한다: step 611 (warmup 끝) 까지 0, step 12,234 (전체의 20 %) 까지 직선으로 1, 그 뒤 1. checkpoint 다섯 (53,014 이후) 에서는 λ = 1 이라 평가하는 꼴은 F2b 와 같은 꼴이다. C 의 처음 weight 는 F2b 와 같이 0 이다 |
| 3 | 속도 표준화와 spectral norm | Γ 에 넣는 v 를 ṽ = v ÷ σ_v 로 바꾼다. σ_v 는 장치 1 과 같은 2,000 clip 의 실제 p 의 성분마다 표준편차 (처음 state 에서 quadratic T 의 v 는 p 와 같다). W 와 C 의 Linear 에 spectral norm 을 넣는다 (`torch.nn.utils.parametrizations.spectral_norm`, power iteration 1) |

### 37.2 Which devices (값 전, 진단의 결과로 고르는 규칙)

- 기본: 장치 1 과 2 를 함께 쓴다. 까닭: 발산이 warmup 안의 step 200 에서 났고 (학습 처음의 흐름), Engineer 의 읽기는 위로 묶이지 않은 힘이다. 장치 1 은 힘의 크기를, 장치 2 는 처음의 흐름을 막고, 둘 다 평가하는 꼴을 F2b 의 함수 꼴에서 벗어나게 하지 않는다 (장치 1 은 \|Γ\| < c 에서 거의 같은 값이다).
- 진단으로 장치 3 을 더하는 규칙: 진단의 기록에서 처음 유한하지 않은 step 의 앞 50 step 동안
  - \|v\| 가 처음 값 (step 1–10 의 평균) 의 10 배를 넘은 step 이 \|C(h)(Wv)²\| 가 처음 값의 10 배를 넘은 step 보다 이르면 (속도가 먼저 커짐), 장치 3 을 더한다.
  - 그렇지 않으면 (Γ 항이 먼저 커짐, grad norm 이 먼저 커짐, 둘이 같은 step) 기본으로 간다.
  - 진단이 F2c 의 학습 시작 전에 끝나지 않거나, 200 step 안에서 유한하지 않은 값이 다시 나오지 않으면 기본으로 간다.
- V-bench-F2c (학습 전): 고른 장치로 500 step bench 를 λ = 1 로 고정해서 (장치 2 를 끄고) 한다. loss 가 유한하지 않으면 장치 3 을 더해 bench 를 한 번 더 한다. 그것도 유한하지 않으면 F2c 를 하지 않고 Lab 에 알린다 (F2c 는 "하지 않음 (bench 발산)").
- 학습 발산: F2c 의 학습이 유한하지 않으면 5.2 의 법으로 gate 를 넘지 못한 것으로 센다. 다시 하지 않는다.
- 고른 장치와 그 까닭 (진단의 어느 줄인지) 을 run 기록과 판정 문장에 적는다.

### 37.3 What is recorded about the limit

checkpoint 다섯마다, 평가의 one step 과 rollout 에서 Γ 항이 낸 값 (장치 1 의 tanh 전의 값 Γ_raw) 을 모은다.

| 양 | 정의 |
|---|---|
| 크기 | \|Γ_raw\| ÷ c 의 중앙값과 99 번째 분위수. 범위 안 (1.00, 0.60, 1.60 배) 과 4.2 배를 따로 |
| 제한에 닿은 비율 s | \|Γ_raw\| > 2c 인 성분의 비율 (tanh(2) = 0.96, 출력이 제한에 거의 붙은 칸). 범위 안 s_in, 4.2 배 s_out. checkpoint 다섯의 중앙값 |
| 힘에서 Γ 항의 비 | 같은 kick 에서 \|λ c tanh(Γ_raw ÷ c)\| ÷ (\|∇V\| + \|g\| + \|λ c tanh(Γ_raw ÷ c)\|) 의 중앙값 (서술, Γ 항이 힘에서 얼마나 큰지) |

- 장치 1 을 쓰지 않으면 크기만 c 에 견주어 적고, s 는 "제한 없음" 이다.
- 문턱 (값 전):
  - s_in ≤ 0.01: 범위 안에서 제한에 거의 닿지 않았다. F2c 를 F 의 엄격한 꼴 (이차 형식) 의 시험으로 읽는다.
  - s_in > 0.01: 범위 안에서 제한에 자주 닿았다. F2c 는 "크기를 자른 꼴" 의 시험이고 엄격한 꼴의 시험으로 읽지 않는다 (37.4 의 "가르지 못함 (제한에 닿음)").
  - s_out > 0.05: 4.2 배에서 제한이 힘을 잘랐을 수 있다. 14.3 의 덧붙이는 말 ("범위 밖의 이득까지 맞음" 등) 을 F2c 로 내지 않고 "범위 밖은 제한에 닿음" 으로 적는다.

### 37.4 The new F reading with F2c in the strict-form slot

14.3 의 F 판정은 F2b 로 낸 값을 바꾸지 않는다. 같은 표를 F2b 대신 F2c 로 한 번 더 읽어 나란히 적는다 ("F (F2c 의 읽기)").

| F (F2c 의 읽기) | 조건 |
|---|---|
| 남는다 (크기를 제한한 이차 형식) | F1 의 cloth mid4 가 "크게 더한다", F2c 가 gate (mid4 6.1 과 32–33절의 V-frame, 다섯 가운데 넷) 를 넘음, s_in ≤ 0.01, 14.4 의 예측이 있는 실험 가운데 읽은 것이 모두 맞음 |
| 넓은 꼴만 남는다 | F2a 는 gate 를 넘고 F2c 는 넘지 못함. 나머지는 "남는다" 와 같음 |
| 거짓 | F1 의 cloth mid4 가 "속도 항이 작다", 또는 F2a 와 F2c 가 모두 gate 를 넘지 못함, 또는 14.4 의 예측과 반대 쪽인 표시가 남 |
| 가르지 못함 (제한에 닿음) | F2c 가 gate 를 넘었지만 s_in > 0.01 |
| 가르지 못함 | 그 밖. F2c 를 하지 않음 (bench 발산) 도 여기 |

- "남는다" 의 문장: "속도의 이차 형식으로 쓴 힘이, 크기를 범위 안 실제 변화의 99.9 번째 분위수로 묶고 무게를 천천히 올리면 범위 안을 맞춘다 (seed 하나, 예비, 장치 <고른 것>)". 장치 3 을 썼으면 "속도를 표준화하고 spectral norm 을 넣은 꼴" 을 붙인다.
- 4.2 배의 덧붙이는 말 (14.3) 은 F2c 가 gate 를 넘고 s_out ≤ 0.05 일 때만 F2c 로 낸다.
- 16.2b (F2 와 T1 을 함께 읽음) 와 34절 (LG 와 F2 의 견줌) 은 F2a 와 F2b 로 쓴 규칙이다. F2c 는 그 두 표에 넣지 않고, F2c 의 결과는 그 옆에 서술로 적는다.

### 37.5 Checks

| Check | 통과 | 넘지 못하면 |
|---|---|---|
| V-reduce-F2c | (가) λ = 0 이거나 C = 0 이면 F2c 의 한 step 이 같은 weight 의 F2b 의 C = 0 판과 bit 같다. (나) 장치 3 이 없고 c 를 10⁶ 으로 놓으면 F2c 의 한 step 이 F2b 와 상대 1e-6 안 | 고친다 |
| V-c | c.json 의 c 가 학습 split 의 범위 안 clip 에서만 나왔다 (목록 sha, 평가 file 과 겹침 없음) | 고친다 |
| V-ramp | λ(t) 가 step 0, 611, 6,422, 12,234, 61,170 에서 0, 0, 0.5 (상대 1e-3 안), 1, 1 이다 | 고친다 |
| V-pair-F2c | F2c 의 config 가 F2b seed 0 의 config 와 37.1 의 장치 칸과 시각만 다르다. 처음 weight 가 bit 같다 (spectral norm 의 parameter 를 빼고) | 고친다 |
| V-bench-F2c | 37.2 | 37.2 대로 |
| V-frame | 32–33절 | 그 절대로 |

### 37.6 Cost and order

- 학습 시간은 F2b 의 어림과 같다 (RTX 3090 Ti 에서 12–17 시간, 14.5). tanh 와 무게는 비용이 작다. spectral norm 은 Linear 마다 power iteration 한 번이 더해진다. GPU memory 는 F2b 의 어림 (6–16 GiB) 안이다.
- 줄: GPU 0 의 R1, R1b 뒤, R2 와 LG 앞 (Lab 의 권고를 받는다). 까닭: F2c 는 F 의 판정에 들어가는 행이고 R2 (recipe split 의 서술) 와 LG (H-LG) 보다 이 설계의 핵심 판정에 가깝다. F2b 의 진단은 E6 뒤 (10:45–11:00Z) 에 GPU 0 에서 돌아, F2c 의 장치 고름 전에 끝난다.
- c 의 계산은 CPU 일이다 (2,000 clip 의 p, `CUDA_VISIBLE_DEVICES=` 로).

### 37.7 Limits added

19. 크기의 제한이 결과를 바꿨을 수 있다. 특히 c 는 범위 밖에서 힘을 자를 수 있다 (s_out 으로 본다).
20. c 는 p 의 변화로 정했다. PT-B 는 s 와 L 을 배워 학습 뒤의 v 와 p 의 단위가 처음 state 와 다르다. c 의 뜻 (범위 안 실제 변화의 99.9 %) 은 처음 state 의 단위에서만 맞다.
21. 장치 2 의 무게 0 구간 (step 611 까지) 에서 F2c 는 Γ 가 없는 판 (g 만) 으로 배운다. 처음의 흐름이 F2b 와 다르다.
22. 장치 3 을 쓰면 Γ 의 함수 꼴이 F2b 보다 좁다 (Lipschitz 의 제한). 그때 판정 문장에 그 꼴을 적는다.

### 37.8 Predictions (Designer, 37.0 의 단서를 본 뒤, Analyst 가 기록한다)

| # | Quantity | 예상 |
|---|---|---|
| 37 | F2c 가 발산하지 않고 끝난다 | 75 % |
| 38 | F2c 가 gate (V-frame 포함) 를 넘는다 | 20 % |
| 39 | gate 를 넘었다면 s_in ≤ 0.01 | 60 % |
| 40 | F (F2c 의 읽기) 가 "남는다" | 8 % |

- 까닭: 크기를 묶으면 발산은 대개 막힌다. 그러나 dissipative 의 F (위치만의 힘과 감쇠) 는 G3 에서 0 / 5 였고, 이 꼴도 같은 KDK 의 1 step 이다. F1 의 cloth mid4 표시는 모른다.

### 37.9 Requests added

- Coder: F2c (F2b 의 code 를 고치지 않고 부르는 새 file, 장치 셋을 설정으로 켜고 끔), c.json 의 계산 (CPU), 37.3 의 양을 평가에 더함, 37.5 의 시험. 값 전에 알릴 것: parameter 수, 장치 3 의 parameter 의 수와 처음 weight 의 뽑기 차례.
- Engineer: 기준에 37절, 진단의 기록에서 37.2 의 세 줄 가운데 어느 줄인지를 읽어 Coder 와 Hardware 에 알림 (진단의 값은 서술).
- Hardware: 37.2 의 V-bench-F2c, 37.6 의 줄.
- Analyst: 예측 37–40 의 기록, 봉인 script 에 37.3 의 문턱과 37.4 의 읽기, F2c 의 V-frame 의 둘째 눈 셈.

## 38 The diagnostic rule of 37.2, fixed (2026-12-08T08:19:25 UTC, Engineer 의 물음 셋, F2b 진단 전, 새 run 의 값 전)

1–37절의 판정, 문턱, 예측은 바뀌지 않는다. 37.2 의 진단 규칙 (장치 3 을 더하는 조건) 을 이 절의 줄로 바꿔 읽는다.

- 고치는 까닭 (Engineer 의 지적): F2b 는 C 가 0 에서 시작해 step 1 의 Γ 가 정확히 0 이고, step 2–10 의 Γ 도 warmup 의 작은 lr 로 움직인 아주 작은 값이다. 37.2 의 "처음 값 (step 1–10 평균) 의 10 배" 는 학습이 안정해도 몇 step 안에 넘어, 규칙이 거의 늘 "Γ 가 먼저" 로 간다. 37.2 를 쓸 때 이것을 보지 못했다.
- 두 사건 (진단의 step 마다 기록, 모든 force 호출 (kick 둘 × rollout) 의 최대):
  - 속도의 사건 k_v: max\|v\| 가 step 1 의 max\|v\| 의 10 배를 처음 넘은 step. step 1 의 v 는 실제 data 의 p 에서 나와 0 이 아니다.
  - Γ 의 사건 k_Γ: max\|C(h)(Wv)²\| 가 1 (표준화 token 의 단위) 을 처음 넘은 step. 고정 값 1 은 C 의 처음 값 0 과 상관없고, c.json 이 진단 전에 없어도 쓸 수 있다.
- 규칙: 처음 유한하지 않은 step k 보다 앞에서 (step 1 … k − 1)
  - k_v 가 있고 k_v < k_Γ 이면 (k_Γ 가 없을 때 포함) 장치 3 을 더한다.
  - 그 밖 (k_Γ ≤ k_v, k_Γ 만 있음, 둘 다 없음) 이면 기본 (장치 1 과 2) 이다.
  - 진단이 F2c 의 장치를 정할 때까지 끝나지 않거나, 진단이 유한하지 않은 값을 다시 내지 않으면 기본이다 (37.2 와 같음).
- 창: 37.2 의 "앞 50 step" 은 쓰지 않는다. step 1 … k − 1 의 전체를 본다. k 가 작아도 (60 이하 포함) 같은 법이다 (Engineer 의 물음 3).
- 최대와 rms: 최대를 쓴다 (Engineer 의 물음 2). 발산은 최대에서 먼저 보인다. rms 는 서술로 적는다.
- \|∇V\|: 규칙에 쓰지 않는다. 진단의 새 판은 필요 없다.
- k_v, k_Γ, k 와 고른 장치를 run 기록과 판정 문장에 적는다.

## 39 Device 3: the spectral norm as a cap at 1 (2026-12-08T08:21:50 UTC, Coder 의 물음, 새 run 의 값 전)

1–38절의 판정, 문턱, 예측은 바뀌지 않는다. 37.1 의 장치 3 의 "spectral norm 을 넣는다" 를 이 절의 줄로 바꿔 읽는다.

- 문제 (Coder): `torch.nn.utils.parametrizations.spectral_norm` 은 weight 를 power iteration 의 σ 로 나눈다. C 의 처음 weight 는 0 이라 σ = 0 이고, 첫 step 부터 0 ÷ 0 이 된다.
- 정함: W 와 C 모두 weight ÷ max(σ, 1) 로 쓴다 (Coder 의 안 (가) 를 W 에도 쓴다). σ 는 같은 power iteration (한 번, u 의 처음 값은 무작위, 학습하지 않는 buffer) 으로 낸다. 0 벡터의 정규화는 F.normalize 의 eps 로 0 을 낸다 (나눗셈이 유한하다).
  - 뜻: spectral norm 을 1 이하로 묶는다 (Lipschitz 의 위 끝). σ ≤ 1 인 weight 는 바뀌지 않는다.
  - W 에도 같은 꼴을 쓰는 까닭: torch 의 spectral_norm 은 σ 를 정확히 1 로 맞춰 처음의 W 의 크기를 바꾼다. 같은 꼴을 쓰면 두 행렬이 같은 제한을 받고, σ ≤ 1 이면 처음의 W 가 F2b 와 같다.
- 처음 weight 와 뽑기 차례 (Coder): PT-B 의 parameter → F2b 의 head (g, C, W) → 장치 3 의 u (W 먼저, 그다음 C). 장치 3 이 없으면 u 를 뽑지 않아 F2b 와 같은 weight 다. 장치 3 의 학습하는 parameter 는 0 개다.
- V-cap (37.5 에 더함): (가) C = 0 에서 장치 3 의 출력이 유한하고 0 이다. (나) σ > 1 인 작은 무작위 행렬에서 출력의 spectral norm 이 1 과 상대 1e-3 안 (power iteration 한 번의 오차를 넘는 차는 test 에서 iteration 을 늘려 본다). (다) σ < 1 이면 출력이 입력과 bit 같다.
- 한계 22 (37.7) 에 붙임: 장치 3 은 spectral norm 의 정규화가 못 되고 위 끝의 제한이다.

## 40 Device 3: keep u when the iteration gives a zero vector (2026-12-08T08:24:56 UTC, Engineer 의 지적, 새 run 의 값 전)

1–39절의 판정, 문턱, 예측은 바뀌지 않는다. 39절의 power iteration 의 줄을 이 절로 고친다.

- 문제 (Engineer): power iteration 이 forward 마다 u buffer 를 갱신하면, C = 0 인 첫 forward 에서 v = normalize(Cᵀu) = 0, u = normalize(Cv) = 0 이 되어 u 가 0 벡터로 바뀐다. 그 뒤 C 가 0 이 아니게 되어도 iteration 은 0 을 낸다. σ 어림이 늘 0 이라 C 는 학습 내내 제한을 받지 않는다. 39절의 "0 벡터의 정규화는 eps 로 0 을 낸다" 가 이 문제를 만들었다.
- 정함: 한 iteration 에서 정규화 전의 \|Cᵀu\| 나 \|Cv\| 가 1e-12 이하이면 그 forward 에서는 u (와 v) 를 갱신하지 않고 앞의 값을 쓴다. 다시 뽑지 않는다 (뽑기 차례가 바뀌지 않는다). σ 는 그 forward 에서 0 으로 놓고 weight ÷ max(σ, 1) = weight 다 (C = 0 이면 출력 0). W 에도 같은 규칙을 쓴다.
- V-cap 에 (라) 를 더한다: C = 0 에서 forward 를 다섯 번 한 뒤 C 를 σ > 1 인 무작위 행렬로 바꾸면, u 가 0 벡터가 못 되고 (norm 1), 열 번의 forward 안에 출력의 spectral norm 이 1 과 상대 1e-2 안이다.

## 41 The test matrices of V-cap (2026-12-08T08:26:47 UTC, Engineer 의 계산, 새 run 의 값 전)

1–40절의 판정, 문턱, 예측은 바뀌지 않는다. 39절의 V-cap (나) 와 40절의 (라) 의 시험 행렬을 정한다.

- 까닭 (Engineer 의 계산): 무작위 u 에서 power iteration 열 번 뒤의 출력 spectral norm 이 Gaussian 24,576 × 394 에서 1.034, 1.037, 384 × 394 에서 1.021, 1.024 였다. 큰 무작위 행렬은 위의 특이값이 서로 가까워서, code 가 맞아도 1e-2 안에 들지 못한다. 39–40절의 시험은 code 의 잘못과 iteration 의 느림을 가르지 못했다.
- 시험 행렬: M = U diag(3, 1, 0.5, 0.25, …) Vᵀ (특이값은 3 다음부터 반씩 줄임). U, V 는 `default_rng(0)` 의 Gaussian 행렬을 QR 로 낸 직교 행렬이다. 크기는 64 × 48 (특이값 48 개) 이다. 첫 특이값과 둘째의 비가 3 이라 iteration 이 빨리 모인다.
- (나): M 에서 출력의 spectral norm 이 1 과 상대 1e-3 안 (forward 를 열 번 하며 iteration 을 열 번 한 뒤).
- (라): C = 0 에서 forward 를 다섯 번 한 뒤 C 를 M 으로 바꾸면 u 의 norm 이 1 이고, 열 번의 forward 안에 출력의 spectral norm 이 1 과 상대 1e-2 안.
- 실제 꼴 (C 는 24,576 × 394, W 는 64 × 384) 의 무작위 행렬에서 낸 값은 문턱 없이 서술로 적는다.
- 한계 22 (37.7) 에 붙임: 학습에서 u 는 step 사이에 갱신되어 몇백 step 뒤에는 첫 특이값을 따라가지만, 처음 수백 step 은 어림 σ̂ 가 실제 σ₁ 보다 작아 실제 spectral norm 이 1 을 조금 넘을 수 있다 (Engineer 의 계산에서 열 번 뒤 1.02–1.04).

## 42 Exposure before values: E1 test output (2026-12-08T09:06:06 UTC, Lab 의 알림, E1 의 판정 run 의 값 전)

1–41절의 판정, 문턱, 예측은 바뀌지 않는다. 이 절은 노출을 기록하고 E1 의 규칙을 고정한다.

- 무엇: Coder 가 E1 의 code 를 CPU 에서 episode 하나로 시험하면서, C seed 0 과 B seed 1 의 LS 와 P 값을 화면에 찍었다. set 셋마다 row 0 하나의 값이다. 판정에 쓰는 전체 run 의 값이 아니다.
- 누가 보았나: Coder 와 Lab. Designer 는 보지 않았고, 이 절에도 값을 적지 않는다. Analyst 와 Engineer 가 보았는지는 Lab 의 알림에 없다.
- 언제: 2026-12-08, 이 절을 쓰기 전 (Lab 의 알림을 2026-12-08T09:06:06 UTC 에 받음. 본 시각은 Coder 의 기록을 따른다).
- E1 의 규칙 고정: E1 의 판정 규칙은 이 시각의 판 (4.2 와 13.3, 그리고 그 뒤 절의 E1 에 관한 줄) 으로 고정한다. 앞으로 E1 의 규칙을 바꾸면 "값 뒤의 변경" 으로 적고, 바꾼 까닭과 바꾸기 전의 규칙으로 낸 판정을 함께 적는다.
- result 에 붙이는 단서: E1 의 판정 문장에 "Coder 와 Lab 이 판정 run 전에 C seed 0, B seed 1 의 episode 하나 값을 보았다 (규칙은 그 전에 고정됨)" 를 붙인다.

## 43 Who saw the E1 test output (2026-12-08T09:08:00 UTC, Lab 의 알림, E1 의 판정 run 의 값 전)

1–42절의 판정, 문턱, 예측은 바뀌지 않는다. 42절의 "Analyst 와 Engineer 가 보았는지는 Lab 의 알림에 없다" 를 이 줄로 바꿔 읽는다.

- Analyst 는 E1 의 시험 값을 보지 않았고, 묻지 않으며, 다른 세션의 기록도 열지 않는다고 Lab 에 알렸다.
- Engineer 는 Coder 의 E1 시험 출력을 보지 않았다고 Lab 에 알렸다 (Engineer 의 기록 54절).
- Designer 도 보지 않았다 (42절).
- 값을 본 세션은 Coder 와 Lab 둘이다. 판정을 쓰는 Designer 와 봉인 읽기를 쓰는 Analyst, 기준을 쓰는 Engineer 는 보지 않았다.

## 44 More rows on the outside RTX PRO 6000, and card differences ignored (2026-12-08T09:13:26 UTC, 사용자의 말 둘 (Lab 이 전함), Lab 의 부탁, 새 run 의 값 전)

1–43절의 판정, 문턱, 예측은 바뀌지 않는다. 이 절은 바깥 card 로 보낼 행과 차례를 정하고, 사용자의 결정으로 바뀌는 card 의 줄을 적는다.

### 44.0 The user's decisions

- (사용자 요청): E5 를 돌려 준 팀원의 RTX PRO 6000 (96 GB, Blackwell, torch 2.7.1+cu128) 을 앞으로도 쓴다.
- (사용자 요청): 바깥 card 에서 학습한 행은 이 머신의 행과 똑같이 판정에 넣는다. card 와 torch 의 판은 20.2 대로 run 기록에만 남긴다. card 대조 행과 섞인 card 의 견줌 규칙은 두지 않는다.

### 44.1 Card lines that this decision changes (그 절은 고치지 않고 이 줄로 바꿔 읽는다)

| 절 | 바뀌는 줄 | 바꿔 읽기 |
|---|---|---|
| 16.4 (차례) | "card 종류가 칸 사이에서 다를 수 있다 (한계)" | 한계로 세지 않는다. card 는 run 기록에만 |
| 20.3 V-out-init | 처음 weight 가 다르면 판정에 "처음 weight 가 이 머신의 seed 0 과 다름" 을 붙임 | 붙이지 않는다. 처음 weight 의 sha 의 같음과 다름은 run 기록에만 |
| 20.4 | 판정 문장에 "E5 는 <card> 에서 학습했다 (torch <판>)" 를 붙임 | 붙이지 않는다. run 기록에만 |
| 20.4 | 한계 17 (바깥 card 의 행은 card, torch, 난수 차례가 다름) | 한계에서 뺀다 |
| 20.5 | 두 판의 표시가 다르면 "다른 card 판은 X" 를 판정 문장에 붙임 | "같은 recipe 의 다른 run 은 X" 로 적는다 (card 라는 말을 쓰지 않는다). 판정에 쓰는 판을 고르는 법 (먼저 끝나 확인을 넘은 판, 값 전에 file 시각으로) 은 바뀌지 않는다 |
| 28 | R2 seed 0 의 단서 "A100 에서 학습하고 RTX 3090 Ti 에서 평가" | 붙이지 않는다. run 기록에만 |
| 34.4 | remote RTX 3060 의 길에서 "card 와 torch 를 판정 문장에" | run 기록에만 |

- 바뀌지 않는 것: 20.1 (recipe 의 칸: seed, batch, 정밀도, step, 학습 목록, code 의 sha), 20.3 의 V-out-recipe, V-out-token, V-out-ckpt. 이 셋은 card 와 상관없이 recipe 와 data 의 같음을 보는 확인이다. 평가는 6.1 대로 이 머신의 RTX 3090 Ti 에서 한다 (측정 도구를 하나로 한다).
- 정밀도: fp32 행 (PT 류, E3, E6, R 행, LG, F2, F2c, T1) 을 바깥 card 에서 돌릴 때는 TF32 를 끈 fp32 다 (`torch.backends.cuda.matmul.allow_tf32 = False`, `torch.backends.cudnn.allow_tf32 = False`). 이것은 20.1 의 정밀도 칸이다. B 류 (E5, E4) 는 B 와 같은 TF32 와 bf16 이다.

### 44.2 Rows to send outside, in order

근거: Hardware 의 행별 어림 (2026-12-08, 로컬 queue 의 시각과 bench 의 memory) 과 Lab 의 제안. 바깥 card 는 한 번에 한 행을 학습하고, 한 행이 끝나야 다음 행을 받는다.

| 차례 | 행 | 까닭 | 시작 조건 |
|---|---|---|---|
| 1 | F2c | 12–17 시간, F2b 의 bench 가 200 step 에 17.36 GiB. 로컬이면 GPU 0 을 12-09 오전까지 차지해, 3090 Ti 에서만 하는 F2a 와 E4 의 평가가 그 뒤로 밀린다. 밖으로 가면 그 평가가 F2a 가 끝난 뒤 (어림 19:15Z) 곧 돈다 | 38절로 장치가 정해지고 (F2b 진단 뒤) V-bench-F2c 를 넘은 때 |
| 2 | LG | 로컬 어림 30–55 시간 (48 시간 규칙 안), memory 가 PT-B 의 1.5–2.5 배라 24 GB 를 넘을 수 있다 | 34.4 의 r 의 bench 를 바깥 card 에서 한다 |
| 3 | T1-q8 | 24–48 시간, 22 GiB 까지 | 16.3 의 m 의 bench 를 바깥 card 에서 한다. T1 code 의 통과 |
| 4 | T1-p8 | 24–48 시간, 22 GiB 까지 | T1-q8 과 같은 m (16.3) |
| 5 | E3 seed 1 | V 의 핵심 행의 둘째 seed (44.3) | 1–4 뒤 |
| 6 | E6 seed 1 | R 의 핵심 행의 둘째 seed (44.3) | 5 뒤 |

- 로컬에 남는 행: R1, R1b, R2 (seed 0 평가와 seed 3 의 두 arm), E4, T1-q1, 그리고 모든 평가와 V-frame 의 frame. 평가는 6.1 대로 이 머신의 RTX 3090 Ti 다.
- 차례 1 의 F2c 가 장치의 고름이나 V-bench 에서 늦어지면, 바깥 card 는 기다리지 않고 LG 를 먼저 받는다. 그때 F2c 는 LG 다음이다. 고른 차례와 그 까닭을 run 기록에 적는다.
- 로컬 GPU 가 바깥 card 보다 먼저 비면, 5–6 의 seed 행을 로컬에서 먼저 시작해도 된다 (한 행을 두 곳에서 함께 실행하지 않는다).
- bench 의 card: 16.3 (m) 과 34.4 (r) 의 "이 머신의 card 에서 500 step bench" 는 "그 행을 학습하는 card 에서" 로 바꿔 읽는다. 48 시간 규칙은 바뀌지 않는다. 고른 m 과 r 을 판정 문장에 적는다 (16.3, 34.4 대로).
- T1 의 m: T1-q1 은 m 이 1 이라 bench 가 없다. T1-q8 과 T1-p8 은 같은 m 을 쓴다 (16.3). 바깥 card 의 bench 로 m 을 정하면 두 칸에 같게 쓴다.
- 바깥 run 이 host 의 사고로 멈추면 같은 seed 로 한 번 다시 한다 (5.2). 그 자리는 바깥과 로컬 가운데 먼저 비는 쪽이다. 학습 발산은 다시 하지 않는다.
- 돌려받는 것, 확인, 공개 issue 의 쓰기는 20.2–20.3 과 Coder 의 `OUTSIDE_RUNS.md` 대로다. Coder 가 runner 를 행마다의 recipe 칸 (20.1) 을 읽는 꼴로 넓힌다.

### 44.3 Extra seeds (E3 seed 1, E6 seed 1)

- 판정은 seed 0 으로 낸다 (4.1, 5.2 를 바꾸지 않는다). seed 1 은 같은 표시를 같은 법 (ref 는 같은 세 seed) 으로 내어 seed 0 옆에 적는다.
- 두 seed 의 표시가 같으면 판정 문장의 "(seed 하나)" 를 "(seed 둘, 같은 표시)" 로 쓴다. 다르면 seed 0 으로 판정하고 "seed 1 은 X" 를 붙인다.
- 처음 weight 와 batch 차례는 같은 code 의 seed 1 규칙이다 (E3 은 C seed 1 과, E6 은 M seed 1 과 공통 부분이 같다).

## 45 Where the card is recorded, the outside E5, and one correction (2026-12-08T09:15:36 UTC, Lab 의 알림, 새 run 의 값 전)

1–44절의 판정, 문턱, 예측은 바뀌지 않는다.

- card 를 적는 곳: 44.1 의 "run 기록" 은 그 run 의 `run.json`, `env.txt` 와 Engineer 의 기록 (기준 file 55절) 이다. 판정 문장과 result 의 판정 표에는 card 와 torch 의 판을 적지 않는다 (Lab 의 해석과 같다).
- 바깥 E5: Engineer 가 20.3 의 확인 넷을 모두 통과시켰다 (기준 file 55절). 처음 weight 도 이 머신의 seed 0 과 bit 같다. 판정에는 20.5 로 고른 판을 쓴다.
- 고침: 44.1 의 표 첫 줄의 "16.4 (차례)" 는 "16.3 (차례)" 다 (그 줄은 16.3 의 차례 줄에 있다).

## 46 How the seed-1 rows enter the verdict sentences (2026-12-08T09:21:04 UTC, Analyst 의 물음, 새 run 의 값 전)

1–45절의 판정, 문턱, 예측은 바뀌지 않는다. 44.3 의 "(seed 둘, 같은 표시)" 를 이 절로 바꿔 읽는다.

- 까닭: 후보의 판정은 여러 행의 표시로 낸다. E4, E5 처럼 seed 가 하나인 행이 같은 후보의 예측에 들어 있으면, 그 후보의 문장 전체를 "(seed 둘)" 로 쓰면 틀린다.
- 정함: seed 1 의 행 (E3, E6) 은 행마다 붙인다. 그 행이 예측에 들어가는 후보의 문장에 "(E3 seed 1 도 같은 표시)", "(E3 seed 1 은 X)", "(E3 seed 1 은 읽지 않음 (<까닭>))" 꼴로 적는다. F (F2b 의 읽기와 F2c 의 읽기) 도 같다.
- "(seed 둘, 같은 표시)" 는 그 후보의 예측에 드는 모든 행이 seed 둘이고 두 seed 의 표시가 모두 같을 때만 쓴다. 지금의 행으로는 어느 후보도 이 조건에 맞지 않아 쓰지 않는다.
- 판정은 seed 0 으로 낸다 (44.3 과 같다).

## 47 F2c devices: the diagnostic choice and the V-bench step (2026-12-08T09:28:46 UTC, Engineer 의 지적 (기록 60절), Lab 의 제안, 새 run 의 값 전)

1–46절의 판정, 문턱, 예측은 바뀌지 않는다. 37.2 와 38절의 장치 고름이 두 단계 (진단, V-bench) 라는 것을 봉인 읽기에 맞춘다.

- 부딪침 (Engineer): 진단 (38절) 이 장치 1, 2 를 고르고 V-bench-F2c 가 유한하지 않아 장치 3 을 더하면, run 의 장치는 진단의 장치와 다르다. 37.2 의 규칙대로 돈 run 이다. 봉인 읽기가 이 다름을 기록 문제로 읽으면 그 run 이 읽히지 않는다.
- 정함: run 의 장치는 `devices.json` 의 값이다. 진단의 장치 (`f2b_diag_rule.json`) 와 다른 것은 아래 둘이 모두 맞을 때만 허용한다.
  1. run 의 장치가 진단의 장치에 장치 3 하나를 더한 묶음이다.
  2. `devices.json` 의 까닭이 37.2 의 V-bench 규칙이고, 진단의 장치로 한 V-bench (λ = 1, 500 step) 의 기록이 있으며 그 loss 가 유한하지 않다.
- 허용하는 묶음의 기록 (Lab 의 제안): V-bench 단계가 장치 3 을 더하면 규칙 file (`f2b_diag_rule.json` 옆의 bench 기록, Coder 가 이름을 정함) 에 더한 장치, 진단 장치의 bench 의 loss 값과 유한 여부, 37.2 의 규칙 줄을 쓴다. 허용하는 묶음은 "진단의 장치 + 이 기록이 더한 장치" 다. 봉인 읽기는 `devices.json` 을 이 묶음과 견준다. 로컬 run 과 바깥 run 이 같다.
- 그 밖의 다름 (장치가 빠짐, 장치 3 말고 다른 것이 더해짐, V-bench 의 기록이 없거나 유한함) 은 기록 문제이고, F 의 F2c 읽기는 "읽지 못함 (기록: 장치)" 이다.
- 판정 문장에 적는 말: "진단은 장치 <진단의 장치>, V-bench 로 장치 3 을 더함". 다름이 없으면 "장치 <장치> (진단)" 이다.

## 48 Exposure before the verdict: Analyst saw C seed 0 values of E1, E7, T2 (2026-12-08T10:29:13 UTC, Lab 의 알림, 판정 전)

1–47절의 판정, 문턱, 예측은 바뀌지 않는다. 이 절은 노출을 기록하고 판정 문장의 단서를 정한다. 값은 적지 않는다.

- 무엇: Analyst 가 CPU 행 출력의 꼴을 보려고 json 의 정의 칸을 화면에 찍다가, E1, E7, T2 의 `C_s0.json` 의 "sets" 칸에 든 C seed 0 의 세 set 값을 보았다. 다른 행과 다른 seed 의 값은 보지 않았다.
- 언제: Engineer 의 값 V (Engineer 기록 67절) 뒤, 봉인 script 를 v19 로 고치기 전.
- 기록: Analyst 의 `analysis/ptc_mechanism/exposure_cpu_layout.md` (sha256 7cf15f80).
- 까닭과 고침의 범위: v18 이 찾는 입력의 꼴이 실제 출력과 달랐다. v19 는 입력을 읽는 줄만 고치고, 판정 규칙과 문턱은 고치지 않는다. Engineer 가 v18 과 v19 의 차가 그 범위 안인지 확인한다.
- E1, E7, T2 의 판정 규칙은 이 판 (E1 은 42절에서 이미 고정, E7 은 13.2 와 17.2, T2 는 16절) 으로 고정한다. 앞으로 바꾸면 "값 뒤의 변경" 으로 적고, 바꾸기 전 규칙의 판정을 함께 적는다.
- Designer 는 그 값을 보지 않았다.

### 48.1 Sentences

- E1 이 드는 후보 (L): "E1 은 판정 전에 C seed 0 의 값이 두 번 보였다 (Coder 와 Lab 이 CPU 시험에서 episode 하나, Analyst 가 출력 꼴을 보다가 세 set). 규칙은 그 전에 고정됨" 을 붙인다. 42–43절의 단서를 이 문장으로 바꿔 쓴다.
- E7 이 드는 후보 (V): "E7 은 판정 전에 Analyst 가 C seed 0 의 세 set 값을 보았다 (출력 꼴을 보다가). 규칙은 그 전에 고정됨" 을 붙인다.
- T2 가 드는 후보 (T, 16절): 같은 꼴로 "T2 는 …" 을 붙인다.
- 이 단서를 그 실험이 예측에 드는 후보의 문장에만 붙인다. 판정은 바뀌지 않는다.

## 49 F1: five cells the design did not fix (2026-12-08T10:42:10 UTC, Coder 의 알림, F1 의 값 전)

1–48절의 판정, 문턱, 예측은 바뀌지 않는다. Coder 가 F1 (14.2, 17.3) 의 code 를 쓰며 정한 칸 다섯을 받는다.

1. action 의 step: frame k 의 sample 에는 frame k 를 떠나는 model step k (raw 5k … 5k + 4) 의 action 30 차원을 붙인다. 받는다. 까닭: 이차 차분 q_{k+1} − 2 q_k + q_{k−1} 에서 frame k 의 속도를 바꾸는 것은 step k 의 action 이다. 한계 (서술): SG 창 다섯 (frame k − 2 … k + 2) 의 q̈ 에는 step k − 1 의 action 도 섞인다. 이 맞춤은 action 하나 (step k) 만 넣는다.
2. λ 의 척도: (ZᵀZ ÷ n + λ I) β = Zᵀ Y ÷ n (평균 제곱 오차 + λ \|β\|²). feature 를 표준화해 ZᵀZ ÷ n 의 대각이 1 이다. 받는다 (14.2 의 격자 10⁻³ … 10³ 이 뜻을 갖는 꼴이다).
3. 주축의 frame: token 의 PCA 는 맞춤 episode 의 모든 model frame (cloth 13, parabola 32) 으로, action 의 PCA 는 맞춤 episode 의 step 0–11 로 낸다. 받는다.
4. 교차 검증의 fold: 맞춤 episode 목록 (크기 차례, 크기 안에서 번호 차례) 의 자리를 5 로 나눈 나머지. episode 단위이고 fold 마다 모든 크기가 들어간다. 받는다.
5. R² 의 분산 가중: 표준화한 16 차원 목표 공간에서 내고, SST 는 값 set 의 평균 둘레다. 받는다. 17.3 의 "PCA 16 성분이 q̈ 분산의 50 % 이상" 은 이것과 따로, 맞춤 episode 의 raw q̈ 분산에서 낸다.

- parabola 의 맞춤 video: 14.2 대로 400 개 (번호 차례의 앞 400) 다. 300–399 의 token 을 host4 에서 옮기는 것을 기다린다. 옮길 수 없으면 300 개로 맞추고 그것을 run 기록에 적는다. parabola 의 F1 은 판정에 쓰지 않는 서술 칸 (14.3) 이라 이 바꿈은 판정에 닿지 않는다.

## 50 F1: two action steps instead of one (2026-12-08T10:45:56 UTC, Engineer 의 지적, Lab 의 부탁, F1 의 값 전)

1–49절의 판정, 문턱, 예측은 바뀌지 않는다. 49절 1 (action 의 step) 을 이 절로 바꾼다. 49절의 2–5 는 바뀌지 않는다.

- 사실 (Coder): frame k 의 sample 에 붙는 "step k 의 action" 은 model step 하나의 30 차원이고, 그 안에 raw step 다섯 (raw 5k … 5k + 4) 의 action 이 모두 들어 있다. frameskip 5 의 raw action 다섯을 하나만 쓰는 꼴이 못 된다 (Lab 의 물음의 답).
- 문제 (Engineer): q̈ 는 가운데 SG (frame k − 2 … k + 2) 라 frame k 로 들어오는 step k − 1 과 떠나는 step k 의 action 이 함께 닿는다. step k 하나만 넣으면 (a) 의 설명력이 낮게 나올 수 있다. 빠진 step k − 1 의 action 은 속도 q̇ 와 상관이 있어 (a′) 와 (b) 의 속도 항이 그 빈자리를 대신 설명할 수 있고, 그러면 ΔR²_vel 이 F 의 뜻 (Γ 의 항) 과 다른 까닭으로 커질 수 있다.
- 정함 (바꾼다): u 를 [step k − 1 의 action, step k 의 action] 으로 바꾼다.
  - action 의 PCA 는 49절 3 의 법 (맞춤 episode 의 step 0–11 의 30 차원) 으로 한 번 내어 두 step 에 같게 쓴다. step 마다 8 성분, 합 16 성분.
  - feature (14.2 의 표를 바꿔 읽음): (a) 는 1, q (16), u (16), q⊗q 의 위 삼각 (136), q⊗u (256). (a′) 는 (a) + q̇ (16). (b) 는 (a′) + q̇⊗q̇ 의 위 삼각 (136). 최대 577 개로 맞춤 sample 수의 1 % 아래다.
  - step k − 1 이 없는 frame (k = 0, 1) 은 SG 창이 들어가지 않아 이미 빠진다 (14.2).
  - parabola 는 action 이 없어 바뀌지 않는다.
- 판정 문장의 단서: F1 의 문장에 "u 는 frame 으로 들어오는 step 과 떠나는 step 의 action 둘 (각 PCA 8 성분)" 을 적는다.
- Coder 에게 `pm_f1_v2` 를 부탁한다 (`pm_f1` 은 통과 file 이라 고치지 않는다). Engineer 가 v2 를 V 한 뒤에 F1 을 돌린다. v1 로 이미 낸 출력이 있으면 판정에 쓰지 않고 열지 않는다.

## 51 P: cells the design did not fix (2026-12-08T10:48:01 UTC, Coder 의 물음, P 의 값 전)

1–50절의 판정, 문턱, 예측은 바뀌지 않는다. 29절의 P 를 code 로 옮길 때 정해지지 않은 칸 열하나를 정한다. Coder 의 안을 받는 칸은 "받는다" 로 적는다.

1. 가속의 step: "step k 의 가속" 은 frame k 를 낸 step 의 변화다. C 류 (C, 아홉 크기의 PT-C, R-TF) 는 Δp_k = p_k − p_{k−1} (p_3 은 실제 frame 0–3 의 마지막 causal p), 이차 차분 행 (B, M, all9-lr, R-TF-q) 은 z_k − 2 z_{k−1} + z_{k−2} (z_2, z_3 은 실제), 실제는 같은 식을 실제 token 에 쓴다. k = 4–12 의 아홉 값이다. 받는다. 29.3 의 식에서 k 를 하나 민 같은 양이다.
2. C 류의 실제 p: `p_interp_series` (fd_dt 1) 의 frame k 값 (E7 의 R 행과 같은 함수). 받는다.
3. V-probe 2 (기울기): 범위 밖 set 의 평균점만이면 아홉 크기는 점이 둘이라 기울기가 두 점으로 정해진다. 바꾼다: 범위 안 1.00 배 set 의 평균점을 더해 OLS (절편 있음) 를 낸다. mid4 는 1.00, 2.00, 2.48, 4.2 배의 네 점, 아홉 크기는 1.00, 4.2, 0.10 배의 세 점이다. set 평균은 row 0–19 의 13 frame 에서 낸다.
4. V-probe 1, 3: 맞춤에 쓰지 않은 범위 안 row 0–19 의 13 frame (범위 안 set 을 합침). 3 은 episode 마다 13 frame 의 Pearson 의 중앙값. 받는다.
5. probe: 맞춤 frame 은 row 20–59 의 13 model frame 모두. 목표는 ln(px_pair) 이고 px_pair 는 실제 token 을 decoder 쌍 (mid4 후속의 u 와 같은 쌍, D_(n mod 2)) 으로 그린 천 pixel 이다 (`runs/lc6_patch/stage0/vread.npz`). px = 0 인 frame 은 빼고 수를 적는다. PCA 64 는 표준화한 196 × 384 를 펼친 vector 의 Gram 으로 낸다. 받는다. 그 file 에 mid4 의 범위 안 네 크기의 row 20–59 와 범위 밖 set 이 모두 없으면, 같은 decoder 쌍과 같은 법으로 빈 칸을 내고 그것을 적는다.
6. φ̃: (episode × step 4–12 의 φ 의 평균) ÷ (같은 칸의 \|⟨a_real, w⟩\| 의 평균). bootstrap 은 episode 를 다시 뽑아 분자와 분모를 함께 다시 낸다. 받는다.
7. M2: g_i(k) = ± ln(px_roll_i(k) ÷ px_pair_i(k)) (작은 쪽 +, 큰 쪽 −, 범위 쪽으로 옮긴 log 크기가 양수), Φ 는 정규화 전의 누적, ρ 와 β (절편 있는 OLS, g 를 Φ 에) 는 episode 마다 k = 4–12 의 아홉 점. 받는다.
8. M3: 이차 차분 행은 z_k ← z_k − ⟨a_model,k − a_real,k, w⟩ w. C 는 그 step 의 Δp 의 w 성분만 바꾼다 (p_k ← p_k − ⟨Δp_model,k − Δp_real,k, w⟩ w, q_k 는 model 의 값). u(4.2) = g ÷ d 이고 g 는 20 episode 의 값, d 는 mid4 후속과 같이 100 episode 의 실제 pixel 에서 낸 set 상수다. e 와 E1 은 범위 안 1.00 배의 20 episode. 받는다.
9. k_spring 의 d: mid4 후속의 d (100 episode). 받는다.
10. R-TF seed 0: weight 는 recipe split 의 Colab run 의 fetch tree 에서 Hardware 가 찾은 적이 있다 (2026-12-07, 27.4). Hardware 에 이 머신으로 옮겨 달라고 한다. 받지 못하면 R-TF 행은 seed 1, 2 로 내고 그것을 적는다. 아홉 크기의 행은 서술이라 판정에 닿지 않는다.
11. V-rerun: (episode, step) 마다 천 pixel 의 상대차 최대가 1e-3 이하면 통과다. 행마다 저장 평가와 같은 checkpoint 를 쓴다 (mid4 의 C 와 M 은 61,170 step, B 는 epoch 15, 아홉 크기의 행은 e30). 저장 평가의 card 와 CPU 의 차는 run 기록에 적는다 (44.1). 받는다.

## 52 P: what V-rerun passes on (2026-12-08T11:03:11 UTC, Engineer 의 물음, P 의 값 전)

1–51절의 판정, 문턱, 예측은 바뀌지 않는다. 51절 11 의 V-rerun 의 통과 조건을 이 절로 바꿔 읽는다.

- 문제 (Engineer): 천 pixel 은 수천 개라 상대 1e-3 는 몇 pixel 이다. CPU 와 저장 평가의 card (RTX 3090 Ti, 아홉 크기 행의 일부는 Colab) 사이의 작은 token 차 (Engineer 기록 67절에서 상대 7e-4) 가 decoder 의 mask 경계에서 pixel 몇 개를 뒤집을 수 있다 (LPWM 의 앞 사례). 그러면 code 가 맞아도 V-rerun 이 넘지 못한다.
- V-rerun 의 뜻: 다시 낸 rollout 이 저장 평가와 같은 길 (checkpoint, 입력 frame, action, 표준화, decoder) 로 나왔는지를 본다. card 의 작은 수치 차는 44.1 대로 무시한다.
- 통과 (셋 모두):
  1. token: 저장 평가에 같은 칸의 token (one step 의 `z1` 이나 `z1_std` 등) 이 있으면, 다시 낸 token 과의 상대차의 최대가 1e-2 이하 (LC6-patch 의 V-cache 와 같은 문턱). 저장 token 이 없는 행은 이 줄을 건너뛰고 그것을 적는다.
  2. pixel 칸의 크게 다른 칸: (episode, step) 마다 천 pixel 의 상대차가 5e-2 를 넘는 칸이 없다. 이 크기의 차는 mask 경계의 뒤집힘으로 보기 어렵고, 길 (checkpoint, 입력, action, 표준화, decoder) 이 다르다는 뜻으로 읽는다.
  3. 판정에 쓰는 양: set 마다 다시 낸 rollout 의 u (4.2 배) 와 g(k) 의 episode 평균이 저장 평가에서 낸 같은 양과 절대 0.01 안이다 (4.1 의 표시 문턱 0.05 의 다섯 분의 하나).
- 적는 것: 상대차가 1e-3 를 넘는 pixel 칸의 수와 비율, pixel 칸의 최대 상대차, token 의 최대 상대차, 저장 평가의 card. 판정 문장에는 적지 않는다 (44.1).
- 넘지 못하면: 2 나 3 에서 넘지 못하면 그 행의 M1–M3 은 "읽지 못함 (check: V-rerun)" 이고 29.7 대로 고친다. 1 만 넘지 못하면 (2, 3 은 통과) 그 행은 쓰고 token 의 최대 상대차를 run 기록에 적는다.
- runner: 51절 11 의 "1e-3 를 넘으면 멈춤" 은 이 셋으로 바꾼다. 1e-3 를 넘는 칸이 있어도 셋을 넘으면 M1 으로 간다.

## 53 P: V-rerun per seed (2026-12-08T11:10:19 UTC, Analyst 의 물음, P 의 값 전)

1–52절의 판정, 문턱, 예측은 바뀌지 않는다. 52절의 "그 행" 을 이 절로 바꿔 읽는다.

- 단위: V-rerun 은 seed 마다 (행과 seed 의 짝마다) 본다. 52절의 2 나 3 에서 넘지 못한 seed 는 빼고, 그 행의 값은 남은 seed 의 평균으로 낸다 (Coder 의 P v2 의 꼴).
- 남아야 하는 seed 의 수:
  - 판정에 쓰는 mid4 의 B 와 C: 29.1 의 세 seed 가운데 둘 이상이 남아야 그 행을 읽는다. 하나 이하로 남으면 그 행은 "읽지 못함 (check: V-rerun)" 이다.
  - 서술 행 (mid4 의 M, 아홉 크기의 행): 하나 이상 남으면 쓴다.
- 행을 읽지 못할 때의 P: B 를 읽지 못하면 P 는 "읽지 못함 (check: V-rerun)" 이다. C 만 읽지 못하면 P3 를 빼고 읽는다 (Analyst 의 v26 의 꼴: V-probe 를 넘고 P1 의 반대 쪽이나 P5 의 \|Δu_w\| < 0.05 가 하나라도 있으면 거짓, 그 밖은 "가르지 못함 (check: V-rerun, C 로 P3 를 읽지 못함)").
- 문장의 단서: seed 가 빠진 행은 "B 는 seed 1, 3 (seed 2 는 V-rerun 에서 빠짐)" 꼴로 P 의 판정 문장에 붙인다.
- 기록: m1, m2, m3 의 json 에 읽은 seed (`seeds`), 29.1 의 seed (`seeds_design`), 빠진 행과 seed (`unreadable`) 가 있어야 한다. 봉인 읽기는 `seeds` 가 `seeds_design` 과 다르면 `unreadable` 와 견주어, 빠진 seed 가 모두 `unreadable` 에 있을 때만 진행한다. 그 밖의 다름은 기록 문제 (code 3) 다.

## 54 E2 (가): which way does the swapped p move the cloth (2026-12-08T11:21:54 UTC, Lab 의 부탁 (H-pview), E2 의 값 전)

1–53절의 판정, 문턱, 예측은 바뀌지 않는다. E2 는 아직 돌지 않았다 (GPU 평가 전). 이 절은 E2 (가) 에 서술 양 하나와 H-pview 설계 (`../20261208_ptc_pview/design.md`) 의 Q5 칸을 더한다. E2 의 V 판정 (4.3, 13.1) 은 바뀌지 않는다.

- 노출의 단서: H-pview 는 V 거짓과 E1, E7 의 값을 본 뒤에 세운 가설이다 (그 설계 0절).
- 양 (4.2 배, C seed 마다): Δ_s = (rollout (가) 의 ln P) − (바꾸지 않은 C 의 ln P). P 는 decoder 쌍으로 그린 천 pixel 의 step 4–12 합 (4.1 과 같은 도구, 같은 episode). 음수면 시작 p 를 1.00 배의 p 로 바꾼 rollout 의 천이 더 작다 (1.00 배 쪽). 구간은 episode bootstrap (`default_rng(0)`, 10,000 번).
- 칸 (H-pview 의 Q5):

| 칸 | 조건 |
|---|---|
| 1.00 배 쪽 | seed 둘 이상에서 Δ_s < 0 이고 위 끝 < 0, 그리고 아래 끝 > 0 인 seed 가 없다 |
| 반대 쪽 | seed 둘 이상에서 Δ_s > 0 이고 아래 끝 > 0, 그리고 위 끝 < 0 인 seed 가 없다 |
| 가르지 못함 | 그 밖 |

- 서술: θ_s = Δ_s ÷ (같은 row 의 1.00 배 C rollout 의 ln P − 4.2 배 C rollout 의 ln P). 1 이면 1.00 배 rollout 의 크기까지, 0 이면 바뀌지 않음. 범위 끝 (1.60 배) 까지 간 것과 1.00 배까지 간 것을 가르는 데 쓴다. 2.48 배와 2.00 배도 같은 양을 적는다.
- 큰 쪽에서 "1.00 배 쪽" 은 u 가 커지는 쪽이라, E2 (가) 의 4.1 의 표시 "더 옮긴다" 와 같은 방향이다. 두 칸은 다른 문턱 (부호와 구간, 대 0.10) 으로 따로 낸다.

## 55 Deadline: T1-q8 and T1-p8 removed (2026-12-08T11:58:35 UTC, 사용자의 말 (Lab 이 전함), Lab 의 결정, 새 run 의 값 전)

1–54절의 문턱은 바뀌지 않는다.

- 사용자의 말 (2026-12-08, Lab 이 전함): (사용자 요청). 마감은 2026-12-09 다.
- 바깥 card 의 T1-q8, T1-p8 (각 24–48 시간) 은 마감 뒤에 끝나므로 하지 않는다. F2c 는 남긴다. 바깥 card 의 차례는 F2c → LG 다 (44.2 의 3, 4 를 뺌).
- 노출의 단서: 이 절은 T2 의 값 (result 1.3: 4.2 배 C − M = −0.060, 가르지 못함) 을 본 뒤에 썼다. 아래 규칙은 이미 있는 규칙 (16.2, 16.2b, 16.5, 35절) 의 "하지 않음" 의 줄을 따르고, 새 문턱을 두지 않는다.
- T 의 판정 (16.5): "T 남는다" 는 16.2 의 "T 남는다" 의 줄이 필요해 나올 수 없다. "T 거짓" 은 T2 의 C 대 M 이 "다르지 않다" 나 "M 이 더 맞다" 일 때인데, T2 는 "가르지 못함" 이었다 (result 1.3). 16.5 의 "그 밖 (T1 의 m = 8 칸을 하지 않은 때 포함)" 에 따라 T 는 "가르지 못함 (T1 의 m = 8 칸을 마감으로 하지 않음)" 이다.
- T1-q1: 2 × 2 의 다른 칸이 없어 16.2 를 읽지 못한다. T1-q1 의 gate 는 서술이다. GPU 1 의 자리가 다른 판정 행에 필요하면 Lab 이 T1-q1 을 뺄 수 있다 (판정에 닿지 않는다).
- F 와 T1 을 함께 읽는 16.2b: F2a 와 F2b 가 모두 gate 를 넘지 못하면, T1-p8 이 마감으로 하지 않은 칸이라 16.2b 의 "하지 않음 (16.3)" 의 줄을 쓴다: "거짓 (1 step 의 KDK 안에서)" 이고 그 줄의 단서와 "(T1-p8 은 마감으로 하지 않음)" 을 붙인다. 하나라도 넘으면 14.3 대로다.
- H-LG (34–35절) 의 T1 칸: 35절의 "T1 을 하지 않음" 의 줄을 쓴다 (LG 와 F2 가 모두 넘지 못하면 "거짓 (1 step 의 KDK 안에서)", "(마감)" 을 붙임).
- 예측: 18 (T1-q1 gate) 은 T1-q1 을 하면 읽고, 19 (T1-q8), 20 (T1-p8), 21 (16.2 의 "시간 전개" 나 "둘 다"), 23 (T 남는다) 은 "읽지 못함 (마감)" 이다.

## 56 Deadline: more rows removed, and evaluation on the RTX 3090 (2026-12-08T12:00:09 UTC, 사용자의 말 (Lab 이 전함), Lab 의 결정, 새 run 의 값 전)

1–55절의 문턱은 바뀌지 않는다. 마감은 2026-12-09T02:00Z 이고 run 은 00:00Z 까지 끝낸다 (사용자, Lab 이 전함).

- T1-q1 을 하지 않는다. T 의 판정은 16.5 를 T2 하나로 읽는다: T2 의 C 대 M 이 "다르지 않다" 나 "M 이 더 맞다" 면 "T 거짓", 그 밖은 "가르지 못함". "T 남는다" 는 T1 이 없어 나올 수 없다. T2 는 4.2 배에서 "가르지 못함" 이었으므로 (result 1.3) T 는 "가르지 못함 (T1 을 마감으로 하지 않음)" 이다. 예측 18 은 "읽지 못함 (마감)" 이다.
- E3 seed 1, E6 seed 1 을 하지 않는다. 44.3 과 46절의 seed 1 문장은 붙지 않는다. 판정 문장은 seed 0 의 꼴이다.
- R2 seed 3 을 하지 못할 수 있다. R2 는 이 설계의 R 의 판정에 들지 않는다 (27.4: recipe split 의 H-p 에 덧붙임). R 의 판정은 5.1 과 27.3 의 행 (E3, E6, E4, E5, R1, R1b) 으로 내고 바뀌지 않는다. R2 seed 3 이 없으면 recipe split 의 H-p 는 읽은 seed (seed 0 의 R2 와 seed 1) 로 그 설계의 두 seed 규칙 (5절) 을 쓴다.
- 평가의 card: 6.1 과 V-card 의 "평가는 모두 RTX 3090 Ti" 를 바꾼다. 사용자의 (사용자 요청) (44절) 를 평가에도 쓴다. 새 행의 평가를 RTX 3090 (GPU 1) 에서 해도 된다.
  - 까닭: 4.1 의 표시 문턱은 u 의 0.10 과 0.05 이고, card 사이의 차는 token 의 상대 7e-4 (Engineer 기록 67절, CPU 대 3090 Ti) 크기다. 같은 decoder 쌍과 같은 code 를 쓴다.
  - 같은 견줌 안에서 기준 행 (C, B, M 의 세 seed) 은 이미 RTX 3090 Ti 에서 평가했다. 새 행을 RTX 3090 에서 평가하면 그 사실과 card 를 run 기록에만 적는다 (44.1). 판정 문장에는 적지 않는다.
  - V-card (7절) 는 쓰지 않는다. 평가 code, decoder 쌍, episode, checkpoint 가 같은지는 계속 본다.
- F2c 와 LG: 바깥 card 의 F2c 는 2026-12-09T04Z 에 끝날 것으로 보여 마감 뒤다. LG 는 F2c 뒤다. 마감 안에는 F 의 F2c 의 읽기 (37.4) 와 H-LG (34–35절) 를 내지 못한다. 둘은 "판정 없음 (마감)" 이고, run 이 마감 뒤에 끝나면 판정을 result 의 새 절로 낸다.

## 57 Correction: H-LG is read before the deadline (2026-12-08T12:01:19 UTC, Engineer 의 지적, F2a 의 값 전)

1–56절의 판정, 문턱, 예측은 바뀌지 않는다. 56절의 "LG 는 F2c 뒤라 H-LG 는 판정 없음 (마감)" 은 틀렸다. 이 절로 바꿔 읽는다.

- 사실 (Engineer 기록 88절): LG seed 0 은 이미 바깥 card 에서 돌아왔고 학습이 발산했다 (`runs/ptc_mech/lg_s0/status.json`). 5.2 와 34.3 대로 gate 를 넘지 못한 것으로 센다. Designer 가 56절을 쓸 때 이것을 확인하지 않았다.
- H-LG 의 F2 칸은 34.3 의 "F2a 나 F2b 가운데 하나라도" 이고 F2c 는 들지 않는다. F2b 는 발산이었다 (result 3절). F2a 의 gate 를 읽으면 H-LG 를 마감 안에 낸다.
  - F2a 가 gate 를 넘으면: 34.3 의 넷째 줄, "H-LG 거짓 (token 마다의 질량 block 안에서). 자유 힘이 필요하다 (token 마다의 질량의 기하로는 모자랐다)".
  - F2a 가 넘지 못하면: T1 을 하지 않았으므로 (55–56절) 35절의 "T1 을 하지 않음" 의 줄, "H-LG 거짓 (1 step 의 KDK 안에서)" 에 16.2b 의 넷째 줄의 단서와 "(T1 은 마감으로 하지 않음)" 을 붙인다.
  - F2a 를 마감 안에 읽지 못하면: 35절의 "LG 넘지 못함, F2 아직 읽지 못함" 의 줄, "가르지 못함 (F2 를 아직 읽지 못함)".
- 판정 문장에 "LG 는 학습 발산 (seed 0)" 을 붙인다. 고른 r 과 학습한 card 는 run 기록에 적는다 (44.1).
- 예측: 34 (48 시간 규칙 안에서 돈다) 는 bench 의 기록으로 읽고, 35 (gate 를 넘는다) 는 틀림, 36 (H-LG 가 남는다) 은 틀림이다.

## 58 F2c arrives before the deadline (2026-12-08T12:54:23 UTC, Lab 의 알림 (issue #13 의 팀원의 글), F2c 의 값 전)

1–57절의 판정, 문턱은 바뀌지 않는다. 56절의 "F 의 F2c 의 읽기는 판정 없음 (마감)" 은 F2c 가 2026-12-09T04Z 에 온다는 전제였다. 이 절로 바꿔 읽는다.

- 사실 (Lab 이 전함): 바깥 F2c 는 2026-12-08T11:30:52Z 에 시작했다. 장치는 1, 2 (진단의 장치. V-bench 가 유한해 장치 3 없음). bench 의 어림 8.72 시간이라 20:15Z 에 끝날 것으로 보고, 받기와 확인, RTX 3090 Ti 평가를 더해 21:30Z 에 값이 나올 것으로 본다. 팀원의 card 는 F2c 뒤에는 쓰지 않는다.
- 규칙:
  - F2c 의 평가와 V-frame (32–33절의 두 사람 눈 셈) 이 2026-12-09T00:00Z 안에 끝나면, 37.4 의 규칙대로 F 의 F2c 의 읽기를 낸다.
  - 넘기면 56절대로 "판정 없음 (마감)" 이고, F2c 의 값은 끝난 뒤 result 의 새 절에 서술로 적는다.
- F2c 의 칸이 낼 수 있는 표시 (값 전, 이미 아는 칸으로 정해진 것):
  - 37.4 의 "남는다" 와 "넓은 꼴만 남는다" 는 F1 의 cloth mid4 가 "크게 더한다" 여야 하는데 "읽지 않음" 이었다 (result 4.5). 이 둘은 나올 수 없다.
  - 37.4 의 거짓의 셋째 조건 ("14.4 의 예측과 반대 쪽인 표시가 남") 은 E2 로 이미 맞았다 (result 5.1). 이 때문에 F2c 의 gate 와 s_in 이 어떻게 나와도 F 의 F2c 의 읽기는 "거짓 (E2 반대)" 이다.
  - F2c 의 값 (gate 의 수, V-frame, s_in, s_out, Γ 항의 크기, 4.2 배의 u 와 C 와의 표시) 은 판정 문장 옆에 서술로 적는다. 37.3 의 "s_in > 0.01 이면 엄격한 꼴의 시험으로 읽지 않음" 과 "s_out > 0.05 이면 4.2 배의 덧붙임을 내지 않음" 은 그 서술에 쓴다.
- F 의 F2b 의 읽기 (거짓, E2) 와 Paper 의 문장은 바뀌지 않는다. H-LG (34–35, 57절) 의 F2 칸은 F2a 와 F2b 이고 F2c 는 들지 않는다.

## 59 Evaluation on any free GPU during the deadline (2026-12-08T12:57:36 UTC, 사용자의 말 (Lab 이 전함), Lab 의 결정, 새 값 전)

앞 절의 판정, 문턱은 바뀌지 않는다. 사용자의 말: (사용자 요청).

- 마감 (2026-12-09T02:00Z) 동안 평가와 학습을 같은 card 종류에서 하라는 줄 (6.1 과 7절의 V-card, 56절, 28절) 을 쓰지 않는다. 평가는 비는 GPU (RTX 3090 Ti, RTX 3090, RTX 3060) 에서 한다. card 는 run 기록에만 적는다.
- code, decoder 쌍 (나 측정 도구), episode, checkpoint 가 같은지의 확인은 바뀌지 않는다.
- 한계에 더한다: 같은 견줌 안의 두 행이 다른 card 에서 평가될 수 있다. card 사이의 차는 token 의 상대 1e-3 안팎으로 표시의 문턱보다 훨씬 작다고 보지만, 이 시험 안에서 확인하지 않았다.

## 60 R1 seeds 1 and 2, and the in-range size bias (2026-12-08T16:33:01 UTC, 사용자의 말 (Paper 와 Lab 을 거쳐), Lab 의 부탁, R1 seed 1, 2 의 값 전)

1–59절의 판정, 문턱, 예측은 바뀌지 않는다. R 의 판정 (거짓, E4, result 8–9절) 도 바뀌지 않는다. 이 절은 R1 (PT-C 꼴, teacher forcing, 27절) 의 seed 를 늘려 서술을 세 seed 로 다시 읽는 법을 정한다.

### 60.1 Rows

- 사용자의 말 (Paper 와 Lab 을 거쳐): (사용자 요청). 마감은 2026-12-09T06:00Z (run 은 04:00Z 까지).
- R1 seed 1, 2: 27절의 R1 과 같은 recipe (mid4 목록, clip 13, lr 5e-5 warmup 611 뒤 cosine, 61,170 step, batch 8, fp32, checkpoint 다섯). 처음 weight 와 batch 차례는 같은 seed 의 C 와 공통 부분이 bit 같다 (27절의 V-pair, seed 만 바뀜).
- 자리: seed 1 은 이 머신의 GPU 1 (RTX 3090, 19:35Z 뒤), seed 2 는 GPU 0 (RTX 3090 Ti, sand_sim 측정 decoder 뒤, 23:00Z 어림). R1 seed 0 의 학습은 3.0 시간이었다 (11:09–14:09Z). card 는 run 기록에만 적는다 (59절).
- gate: 27절과 같다 (mid4 6.1 의 G1–G3 와 V-frame 의 두 눈 셈, 32–33절, checkpoint 다섯 가운데 넷 이상).

### 60.2 Three-seed reading (R1 대 C, R1 대 B, 서술)

- 양: 4.2 배의 u (4.1). 행의 값은 gate 를 넘은 seed 의 평균이고, seed 값은 그 seed 의 checkpoint 다섯의 평균이다. 구간은 13.1 의 episode bootstrap 이다. 같은 뽑기를 모든 seed 와 checkpoint 에 쓰고, seed 평균은 뽑기마다 낸다.
- 표시 (4.1 의 문턱, seed 조건은 mid4 후속과 긴 rollout 12절의 꼴):
  - "R1 이 덜 옮긴다": D = u_R1 − u_ref ≤ −0.10, 위 끝 < 0, max u_R1 (seed) < min u_ref (seed).
  - "R1 이 더 옮긴다": D ≥ 0.10, 아래 끝 > 0, min u_R1 > max u_ref.
  - "다르지 않다": \|D\| < 0.05 이고 구간이 −0.10 … +0.10 안.
  - 그 밖은 가르지 못함.
  - 4.1 의 "ref 의 세 seed 범위" 조건은 새 행이 seed 하나일 때의 조건이라, 두 seed 이상이면 위의 seed 조건으로 바꿔 읽는다.
- 견줌: R1 대 C (27.2), R1 대 B (서술). 2.00 배와 2.48 배도 같은 표로 적는다.
- 읽는 자리: R 의 예측 "R1 이 C 보다 더 옮긴다" (27.3) 와 Paper 의 예측 "R1 이 C 보다 덜 옮긴다" 를 이 표시와 나란히 서술로 적는다. R 은 E4 로 이미 거짓이라 판정은 바뀌지 않는다.
- 문장: "R-TF (PT-C 꼴, teacher forcing) 는 4.2 배 천을 C 보다 <표시> (cloth mid4, seed <넘은 seed 의 수>)".

### 60.3 If not all seeds finish (2026-12-09T04:00Z)

- gate 를 넘은 seed 가 셋: 60.2 대로 "(세 seed)".
- 둘 (seed 0 과 다른 하나, 또는 한 seed 가 gate 를 넘지 못함): 60.2 의 법을 두 seed 로 쓰고 "(두 seed, seed k 는 <마감 뒤 / gate>)" 를 붙인다.
- 하나 (seed 0 만): result 8.2 의 seed 하나 읽기 (4.1 의 표시, ref 범위 조건) 가 남는다. 늦은 seed 는 "마감 뒤" 로 적고, 끝나면 같은 규칙으로 새 절을 쓴다.
- seed 사이에 표시가 갈려도 (예: seed 값이 C 의 범위를 가로지름) 위의 seed 조건이 "가르지 못함" 으로 거른다.

### 60.4 In-range size bias (서술, Paper 의 단서)

- Paper 의 단서 (Lab 이 전함): 그림 1 v2 에서 R-TF 는 범위 안에서도 천을 1.02–1.04 배 크게 그린다.
- 정함: 범위 안 다섯 set (0.60, 0.80, 1.00, 1.25, 1.60 배) 마다 b = step 4–12 평균 ln(P_roll ÷ P_EncDec) 를 행마다 seed 마다 낸다 (부호 있음, 양수면 크게 그림). exp(b) 를 "배" 로 함께 적는다. 행: R1 (seed 마다), C, B, M (세 seed 씩). G2 (\|e\| ≤ 0.10) 를 넘은 행에서도 b 의 부호와 크기를 적는다.
- 범위 밖 u 와 함께 읽는 단서: 범위 안에서 크게 그리는 행은 범위 밖에서도 같은 치우침이 u 를 작게 할 수 있다. 둘을 가르지 않고, b 와 u 를 한 표에 나란히 적는다.
- 긴 rollout 의 R1 서술 행 (긴 rollout 설계 3절) 에도 같은 b 를 창마다 (W1–W3) 1.00 배에서 적는다.

## Record

- 2026-12-08T02:32:35 UTC: 썼다 (사용자의 말 (사용자 요청), Paper 의 제안, Lab 의 부탁. mid4 후속의 값을 본 뒤, 새 run 의 값 전).
- 2026-12-08T02:35:47 UTC: 12절을 더했다 (Paper 의 예측표, 4절의 표시로 옮기는 법, 5.1 과 다른 칸, 서술 양 둘. 새 run 의 값 전). 판정 규칙은 바뀌지 않았다. 앞 판은 sha256 `786b0fe2a4c66bf7` 다.
- 2026-12-08T02:35:47 UTC: 13절을 더했다 (Analyst 와 Engineer 의 물음: E2 는 같은 seed 짝과 변형의 말, E7 은 세 seed 평균과 문턱, E1 은 visual 384 channel 과 C 의 표준화 공간, 기준 값과 checkpoint, E3 의 처음 weight, 남는다는 핵심 행이 예측대로일 때만. 새 run 의 값 전). 예측과 문턱은 바뀌지 않았다. 앞 판은 sha256 `e782d0ae7ad54ebc` 다.
- 2026-12-08T02:41:33 UTC: 14절을 더했다 (후보 F: 속도에 의존하는 latent 힘. 노출의 단서, F1 (실제 token 궤적의 q̈ 를 위치와 action, 감쇠, 속도의 제곱으로 맞춤, cloth 둘과 parabola), F2a 와 F2b (PT-B 에 p 에 의존하는 힘, 이차 형식의 힘), 판정, E 행에 대한 F 의 예측, card 와 차례, 시험, 예측 12–17. 사용자의 말과 Lab 의 부탁, 새 run 의 값 전). 1–13절의 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `380cd91f91eac059` 다.
- 2026-12-08T03:19:00 UTC: 15–16절을 더했다 (15: E5 의 window, loss, 평가 맥락. 16: 힘과 시간 전개의 2 × 2 (T1, 학습 때부터 substep), substep 수 m 을 bench 로 정함, F2 와 T1 을 함께 읽는 KDK 의 규칙 (14.3 의 한 줄을 바꿔 읽음), V-frame 을 F2 와 T1 의 gate 에 더함, two step 합성 T2, 후보 T 의 판정, 예측 18–23. Coder 의 알림, 사용자의 말, Lab 과 LeHami 가 전한 사실, 새 run 의 값 전). 1–14절의 예측과 문턱은 바뀌지 않았다 (14.3 의 F 판정의 한 줄과 gate 에 V-frame 을 더해 읽음). 앞 판은 sha256 `9e5a33c576795baa` 다.
- 2026-12-08T03:20:14 UTC: 17절을 더했다 (Manifold 의 사실: C0 을 E3 옆에 서술로, E7 에 실제 궤적의 기준 행 R 과 cos(Δq, p) 의 문턱을 R 에 견주는 꼴로 바꿈 (13.2 의 첫 줄), F1 을 R² 와 PCA 의 몫과 함께 읽는 규칙. Engineer 의 F1 물음 셋과 13.5 의 798 → 778 고침. 새 run 의 값 전). 그 밖의 판정과 예측은 바뀌지 않았다. 앞 판은 sha256 `4aef530d9aa8a694` 다.
- 2026-12-08T03:28:14 UTC: 18절을 더했다 (Coder 의 F2 알림: parameter 수, F2b 의 W 는 기본 초기화 (Coder 의 안을 받음), 둘째 kick 은 (q′, p_half), collision D-F 와 다른 곳. 새 run 의 값 전). 판정, 문턱, 예측은 바뀌지 않았다. 앞 판은 sha256 `e9d4740ea790529b` 다.
- 2026-12-08T03:31:26 UTC: 19절을 더했다 (E5 가 GPU 1 에서 CUDA OOM, token 을 memmap 에서 읽는 새 판, GPU 1 의 차례 F2a → E5 → E4 → T1. Lab 의 알림, 새 run 의 값 전). 판정은 바뀌지 않았다. 앞 판은 sha256 `3af0f56eab397ca0` 다.
- 2026-12-08T03:37:22 UTC: 20절을 더했다 (바깥 card 에서 학습한 행: 바꾸면 안 되는 recipe 칸, 돌려받을 것, 판정에 들기 전의 확인 넷, card 가 다른 행의 단서, 바깥 판과 이 머신의 memmap 판 가운데 판정에 쓰는 것 (먼저 끝나 확인을 넘은 판, 값 전에 file 시각으로 고름). 사용자의 말과 Lab 의 부탁, 새 run 의 값 전). 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `7a94ebcd678c062d` 다.
- 2026-12-08T03:59:44 UTC: 21절을 더했다 (Coder 의 E4 알림: op conv 꼴, receptive field 13×13, parameter 0.55 배, 자리 embedding 없음. E4 의 결과에 붙일 단서와 E4 의 LS 서술. 새 run 의 값 전). 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `827daea4b1ea04c9` 다.
- 2026-12-08T04:04:28 UTC: 22절을 더했다 (V-frame 확인의 조건: 실제 천의 분홍이 두 조각인 frame 이 있어 "모두 1" 을 "code 의 수가 눈으로 센 조각 수와 같음" 으로 바꿈, Coder 의 안 (가). 새 run 의 값 전). 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `319a4884a5debb91` 다.
- 2026-12-08T04:09:35 UTC: 23절을 더했다 (22절의 사실 고침: 천 mask 는 주황과 분홍을 함께 잡고 row 9 step 12 의 틈은 두 색의 경계, Engineer 의 눈 세기 20 frame 모두 한 조각. 성분 세기 앞에만 3 × 3 closing 두 번, u 의 측정은 그대로. 새 run 의 값 전). 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `3d80ef5f033f6493` 다.
- 2026-12-08T04:11:47 UTC: 24절을 더했다 (V-frame 의 code 확인에 조각난 천의 표본 B 를 더함: LC6-patch PT-B seed 0 e30 의 rollout frame 20 장, Engineer 의 눈 세기, 두 표본을 함께 넘어야 통과, closing 크기를 고치는 법과 자동 부분을 버리는 조건. Lab 의 부탁, 새 run 의 값 전). 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `9e0f2649b69555ff` 다.
- 2026-12-08T04:20:52 UTC: 25절을 더했다 (표본 B 의 조각난 frame 이 한 장뿐이라 다섯 장까지 더 찾음, Engineer 의 알림, 새 run 의 값 전). 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `bcb767f3f8982e24` 다.
- 2026-12-08T04:21:55 UTC: 26절을 더했다 (V-frame code 확인에 표본 C: 결과가 나온 PT-B, PT-A run 의 조각난 frame 열 장 안팎, 눈 세기 먼저, A, B, C 모두 통과. 25절의 찾기를 바꿈. Lab 의 결정, 새 run 의 값 전). 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `041245752533d91a` 다.
- 2026-12-08T04:42:33 UTC: 27절을 더했다 (R1: mid4 의 R-TF, R1b: mid4 의 R-TF-q 로 입력 × 학습 방식의 2 × 2 를 채움, 표시, 후보의 예측 (V, F 는 R1b 대 R1, R 은 R1 대 C 와 R1b 대 E3), V-frame, R2: 아홉 크기 R-TF-q seed 0 의 남은 평가와 새 seed 3 (seed 2 는 다시 하지 않음), card 와 차례 (GPU 0 의 E6 뒤), 예측 24–28. 사용자의 말과 Lab 의 부탁, 새 run 의 값 전). 1–26절의 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `9532e4466b5ae51e` 다.
- 2026-12-08T04:52:36 UTC: 28절을 더했다 (R2 seed 0: R-TF-q 와 R-TF 의 다섯씩을 모두 RTX 3090 Ti 에서 평가, A100 의 평가 file 은 V-env 에 씀, Coder 의 안. 새 run 의 값 전). 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `93670f55380f5fb7` 다.
- 2026-12-08T05:02:05 UTC: 29절을 더했다 (후보 P, 가짜 복원력: 범위 안으로만 맞춘 크기 probe 의 방향 w 와 V-probe, M1 의 가짜 힘의 w 성분 φ̃ 와 용수철 꼴, M2 의 누적과 u, M3 의 oracle 바꿈과 무작위 대조, 판정 P1–P5, 예측 29–33. 모두 CPU, 저장 checkpoint. 사용자의 말과 Lab 의 부탁, 새 run 의 값 전). 1–28절의 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `32acc0c5765bdab0` 다.
- 2026-12-08T05:10:46 UTC: 30절을 더했다 (CPU 의 일은 학습 중 하나씩 8 GB 상한 안에서, 05:05Z 의 E3 와 F2a 의 멈춤은 host 의 사고로 last.pt 에서 다시 시작하거나 처음부터 한 번. Engineer 의 알림, 새 run 의 값 전). 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `6b12eada080a0bf4` 다.
- 2026-12-08T05:12:41 UTC: 31절을 더했다 (E3 와 F2a 는 같은 seed 로 처음부터 다시 학습 (05:11:00Z, 멈춘 step E3 40,800, F2a 6,200, 실수로 뜬 E3 의 resume run 은 쓰지 않음), 판정 문장의 단서, 앞으로 resume 은 Engineer 의 같음 확인을 넘은 때만. Lab 의 결정과 Hardware 의 기록, 새 run 의 값 전). 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `2c3a3963ac3522cc` 다.
- 2026-12-08T05:38:02 UTC: 32절을 더했다 (표본 C 에서 자동 성분 세기가 어느 closing 으로도 눈과 맞지 않아 24절대로 자동 부분을 버림. V-frame 은 눈 확인만으로, checkpoint 다섯 모두의 범위 안 세 episode 의 step 6, 9, 12. 한계 18. Engineer 의 기록, 새 run 의 값 전). 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `514601be5739bbed` 다.
- 2026-12-08T05:39:45 UTC: 33절을 더했다 (V-frame 의 눈 확인을 Engineer 가 먼저, Analyst 가 따로, 둘 다 지표 전에. checkpoint 마다의 통과가 같으면 쓰고 다르면 그 행은 읽지 못함. Lab 의 결정, 새 run 의 값 전). 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `f4e6cdf9d9489b08` 다.
- 2026-12-08T05:43:45 UTC: 34절을 더했다 (DeLaN 꼴 행 LG: token 마다의 질량 M_i(q) = 대각 + rank 16 + 10⁻³ I, V 는 PT-B 꼴, τ = 위치와 action 의 힘 − 선형 감쇠, Euler–Lagrange 의 가속을 1 step 의 velocity Verlet 로, substep 없음. 판정 H-LG, 예측 34–36, r 의 bench 규칙. 사용자의 말 (Paper 를 거쳐), Lab 의 부탁, 새 run 의 값 전). 1–33절의 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `68d9e436d489126d` 다.
- 2026-12-08T05:49:21 UTC: 35절을 더했다 (34.3 의 표에 없는 H-LG 칸: LG 가 넘으면 F2 를 기다리지 않고 남는다, F2 나 T1 을 아직 읽지 못하면 가르지 못함, T1 을 하지 않으면 거짓 (1 step 의 KDK 안에서), LG 를 하지 않으면 판정 없음. Analyst 의 물음, 새 run 의 값 전). 1–34절의 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `852c5338d7252a16` 다.
- 2026-12-08T06:20:28 UTC: 36절을 더했다 (LG 의 parameter 수, U 의 처음 값을 0 에서 기본 초기화 × 0.01 로 고침 (U = 0 은 기울기가 0), V-pair-LG 는 C mid4 seed 0 의 config 와 견줌, 둘째 kick 은 (q′, q̇_half) 의 explicit velocity Verlet. Coder 의 알림, 새 run 의 값 전). 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `bb6d5d05cb2f6985` 다.
- 2026-12-08T08:17:11 UTC: 37절을 더했다 (F2c: F2b 의 꼴에 Γ 항의 크기 제한. 기본은 출력 제한 c·tanh(Γ/c) (c = 범위 안 실제 p 변화의 99.9 번째 분위수) 와 무게 0 → 1 (step 611–12,234), 진단에서 속도가 먼저 커지면 속도 표준화와 spectral norm 을 더함. 제한에 닿은 비율 s_in ≤ 0.01 이면 엄격한 꼴의 시험, s_out > 0.05 이면 범위 밖 덧붙임을 내지 않음. F2b 자리에 F2c 를 넣은 F 의 새 읽기, 예측 37–40, 한계 19–22. 사용자의 말 (Paper 를 거쳐), Lab 의 부탁, 새 run 의 값 전). 1–36절의 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `3444c3fccf60df4a` 다.
- 2026-12-08T08:19:25 UTC: 38절을 더했다 (37.2 의 진단 규칙을 고침: 속도의 사건은 max|v| 가 step 1 의 10 배, Γ 의 사건은 max|C(Wv)²| > 1, 유한하지 않은 step 앞의 전체를 보고 k_v < k_Γ 이면 장치 3, 최대를 씀. Engineer 의 물음, F2b 진단 전, 새 run 의 값 전). 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `de14bab1dfa6e292` 다.
- 2026-12-08T08:21:50 UTC: 39절을 더했다 (장치 3 의 spectral norm 을 W 와 C 모두 weight ÷ max(σ, 1) 의 위 끝 제한으로. C 의 처음 weight 0 에서 0 ÷ 0 을 피함. 뽑기 차례, V-cap. Coder 의 물음, 새 run 의 값 전). 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `8f28a752ab23b998` 다.
- 2026-12-08T08:24:56 UTC: 40절을 더했다 (장치 3 의 power iteration: 정규화 전 norm 이 1e-12 이하이면 u 를 갱신하지 않음, V-cap (라). Engineer 의 지적, 새 run 의 값 전). 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `55e60c3a188a4452` 다.
- 2026-12-08T08:26:47 UTC: 41절을 더했다 (V-cap 의 시험 행렬: 64 × 48, 특이값 3, 1, 0.5, …, rng 0 의 직교 U, V. 실제 꼴의 무작위 행렬은 서술. 한계 22 에 처음 수백 step 의 σ̂ < σ₁. Engineer 의 계산, 새 run 의 값 전). 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `1a01b571cc1ceb60` 다.
- 2026-12-08T09:06:06 UTC: 42절을 더했다 (E1 의 값 전 노출: Coder 의 CPU 시험에서 C s0, B s1 의 LS, P 값, set 마다 row 0 하나를 Coder 와 Lab 이 봄. E1 규칙을 이 판으로 고정, 바꾸면 값 뒤의 변경. Lab 의 알림). 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `dc23ffa95b002c90` 다.
- 2026-12-08T09:08:00 UTC: 43절을 더했다 (E1 시험 값을 본 세션은 Coder 와 Lab 둘, Analyst, Engineer, Designer 는 보지 않음. Lab 의 알림). 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `020724dd78b96baa` 다.
- 2026-12-08T09:13:26 UTC: 44절을 더했다 (사용자의 말 둘: 바깥 RTX PRO 6000 을 계속 씀, card 차이는 무시. card 의 줄 (16.3, 20.3–20.5, 28, 34.4) 을 run 기록에만 남기는 것으로 바꿔 읽음. 바깥 차례 F2c → LG → T1-q8 → T1-p8 → E3 s1 → E6 s1, 한 번에 한 행. bench 는 학습하는 card 에서. 더할 seed 의 읽기. Lab 의 부탁과 Hardware 의 어림, 새 run 의 값 전). 1–43절의 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `bb0c928600d63e41` 다.
- 2026-12-08T09:15:36 UTC: 45절을 더했다 (card 는 run.json, env.txt, Engineer 기록 55절에만. 바깥 E5 는 20.3 을 모두 통과, 처음 weight 가 bit 같음. 44.1 의 절 번호 고침 16.4 → 16.3. Lab 의 알림, 새 run 의 값 전). 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `b913a6bf01bba443` 다.
- 2026-12-08T09:21:04 UTC: 46절을 더했다 (seed 1 의 행은 그 행이 드는 후보의 문장에 행마다 붙임, "(seed 둘, 같은 표시)" 는 후보의 모든 예측 행이 seed 둘일 때만이라 지금은 쓰지 않음. Analyst 의 물음, 새 run 의 값 전). 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `9848362be8d34d9e` 다.
- 2026-12-08T09:28:46 UTC: 47절을 더했다 (F2c 의 run 장치는 devices.json. 허용하는 묶음 = 진단의 장치 + V-bench 가 더한 장치 3, V-bench 단계가 더한 장치와 bench 값과 규칙 줄을 기록. 그 밖의 다름은 읽지 못함. 판정 문장의 말. Engineer 의 지적, Lab 의 제안, 새 run 의 값 전). 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `1923b15b04ef3d11` 다.
- 2026-12-08T10:29:13 UTC: 48절을 더했다 (판정 전 노출: Analyst 가 출력 꼴을 보다가 E1, E7, T2 의 C seed 0 세 set 값을 봄 (기록 7cf15f80). v19 는 입력 읽기만 고침. E1, E7, T2 의 규칙 고정, L, V, T 의 문장에 단서, E1 은 42–43절과 함께. Lab 의 알림). 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `6e8968a94f285092` 다.
- 2026-12-08T10:42:10 UTC: 49절을 더했다 (F1 의 칸 다섯을 받음: action 은 frame 을 떠나는 step k, λ 는 평균 꼴, PCA 의 frame, fold 는 자리 mod 5, R² 는 표준화 목표 공간. parabola 맞춤 400 을 기다리고 못 옮기면 300 (서술 칸). Coder 의 알림, F1 의 값 전). 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `a1184ec16278a558` 다.
- 2026-12-08T10:45:56 UTC: 50절을 더했다 (F1 의 u 를 [step k − 1, step k] 의 action 둘로 바꿈, 각 PCA 8, feature 최대 577. 49절 1 을 갈음. pm_f1_v2 를 부탁, v1 의 출력은 쓰지 않음. Engineer 의 지적, Lab 의 부탁, F1 의 값 전). 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `5b28658fc9cebced` 다.
- 2026-12-08T10:48:01 UTC: 51절을 더했다 (P 의 칸 열하나: Coder 의 안을 받고, V-probe 2 에 범위 안 1.00 배의 평균점을 더함 (mid4 네 점, 아홉 크기 세 점). R-TF seed 0 의 weight 는 Hardware 가 옮김. Coder 의 물음, P 의 값 전). 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `5b09505215331a23` 다.
- 2026-12-08T11:03:11 UTC: 52절을 더했다 (P 의 V-rerun: token 상대 1e-2, pixel 칸 상대 5e-2 를 넘는 칸 없음, u 와 g 의 set 평균이 저장 평가와 0.01 안. 1e-3 의 pixel 칸은 수만 적음. Engineer 의 물음과 Lab 의 부탁, P 의 값 전). 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `88dbea2a9645b25d` 다.
- 2026-12-08T11:10:19 UTC: 53절을 더했다 (P 의 V-rerun 은 seed 마다, 실패한 seed 를 빼고 남은 seed 의 평균. B 와 C 는 둘 이상 남아야 읽음, 서술 행은 하나 이상. 문장의 단서와 기록의 견줌. Analyst 의 물음, P 의 값 전). 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `862075d6f5ccba2b` 다.
- 2026-12-08T11:21:54 UTC: 54절을 더했다 (E2 (가) 의 방향: 4.2 배에서 시작 p 를 1.00 배의 p 로 바꾼 rollout 의 ln P 차 Δ_s 와 1.00 배 쪽 / 반대 쪽 칸, θ 의 서술. H-pview 설계의 Q5. Lab 의 부탁, E2 의 값 전). 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `e791e980a94ca9c4` 다.
- 2026-12-08T11:58:35 UTC: 55절을 더했다 (마감: T1-q8, T1-p8 을 뺌, T 는 가르지 못함 (16.5), 16.2b 와 35절의 하지 않음 줄, T2 값을 본 뒤의 단서. 사용자의 말 (Lab 이 전함), Lab 의 결정, 새 run 의 값 전). 앞 판은 sha256 `e47c98f78f6364cd` 다.
- 2026-12-08T12:00:09 UTC: 56절을 더했다 (마감 02:00Z: T1-q1, E3 s1, E6 s1 을 뺌, T 는 T2 로만 (가르지 못함), R 의 판정은 R2 와 상관없음, 평가는 RTX 3090 에서도 되고 card 는 run 기록에만, F2c 의 읽기와 H-LG 는 판정 없음 (마감). 사용자의 말, Lab 의 결정, 새 run 의 값 전). 앞 판은 sha256 `260c36d4a17a4b69` 다.
- 2026-12-08T12:01:19 UTC: 57절을 더했다 (고침: LG s0 는 이미 학습 발산으로 돌아와 gate 실패, H-LG 는 F2a 의 gate 로 마감 안에 냄 (넘으면 거짓 (자유 힘), 못 넘으면 거짓 (1 step KDK, T1 은 마감으로 안 함), 못 읽으면 가르지 못함). Engineer 의 지적, F2a 의 값 전). 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `2a5527ac90c81e46` 다.
- 2026-12-08T12:54:23 UTC: 58절을 더했다 (F2c 가 마감 안에 옴: 00:00Z 안에 평가와 V-frame 이 끝나면 37.4 로 읽고 넘기면 판정 없음 (마감). 낼 수 있는 표시는 거짓 (E2 반대) 하나, F2c 의 값은 서술. Lab 과 Engineer 의 알림, F2c 의 값 전). 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `f0e873d36082b7b7` 다.
- 2026-12-08T12:57:36 UTC: 59절을 더했다 (마감 동안 평가는 비는 GPU 에서, card 는 run 기록에만, 같음 확인은 그대로, 한계에 card 섞임. 사용자의 말, Lab 의 결정). 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `7b60d90feb710dec` 다.
- 2026-12-08T16:33:01 UTC: 60절을 더했다 (R1 seed 1, 2: GPU 1 과 GPU 0, 27절의 recipe 와 gate. 세 seed 의 서술 읽기 (4.1 의 문턱, max/min seed 조건), 마감에 덜 끝난 경우, 범위 안 크기 치우침 b 의 서술. 사용자의 말 (Paper 와 Lab 을 거쳐), Lab 의 부탁, R1 seed 1, 2 의 값 전). 1–59절의 판정, 문턱, 예측은 바뀌지 않았다. 앞 판은 sha256 `d02c0b23f7d89be4` 다.
