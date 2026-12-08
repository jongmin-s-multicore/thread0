# Why PT-C moves the large out-of-range cloth less: local transport, the tangent, or rollout training with a delta output

- 부탁: Lab 의 message (2026-12-08). 사용자가 Paper 세션에서 "Lab에 실험 넘겨" 라고 했다. 사용자는 논문 2장에 PT-C 에서 이론 하나를 끌어내고 싶어 한다. 실험 목록과 후보 셋은 Paper 의 제안이다 (MEETINGS 2026-12-08T02:27:00Z).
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

## 14 Candidate F: a latent force that depends on the velocity (2026-12-08T02:41:33 UTC, 사용자의 말 "둘 다 해" (Paper 를 거쳐), Lab 의 부탁, 새 run 의 값 전)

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

## 16 Force against time evolution: the 2 × 2 (T1) and the two-step composition (T2) (2026-12-08T03:19:00 UTC, 사용자의 말 "lab에 이것도 넘겨봐" (Paper 를 거쳐), Lab 의 부탁, 새 run 의 값 전)

1–15절의 판정, 문턱, 예측은 바뀌지 않는다.

### 16.0 Exposure and background

- 머리말에 더하는 줄 (Lab 의 부탁): 사용자가 2026-12-05 에 "PT-A, PT-B는 가져올 가치도 없는거 같아" 라고 한 뒤로 PT-A, PT-B 는 새 설계에서 뺐다. 14절의 F2 와 이 절의 T1 은 사용자가 Hamiltonian 구조를 다시 시험하라고 넘긴 일 ("둘 다 해", "lab에 이것도 넘겨봐") 이라 진행한다.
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

## Record

- 2026-12-08T02:32:35 UTC: 썼다 (사용자의 말 "Lab에 실험 넘겨", Paper 의 제안, Lab 의 부탁. mid4 후속의 값을 본 뒤, 새 run 의 값 전).
- 2026-12-08T02:35:47 UTC: 12절을 더했다 (Paper 의 예측표, 4절의 표시로 옮기는 법, 5.1 과 다른 칸, 서술 양 둘. 새 run 의 값 전). 판정 규칙은 바뀌지 않았다. 앞 판은 sha256 `786b0fe2a4c66bf7` 다.
- 2026-12-08T02:35:47 UTC: 13절을 더했다 (Analyst 와 Engineer 의 물음: E2 는 같은 seed 짝과 변형의 말, E7 은 세 seed 평균과 문턱, E1 은 visual 384 channel 과 C 의 표준화 공간, 기준 값과 checkpoint, E3 의 처음 weight, 남는다는 핵심 행이 예측대로일 때만. 새 run 의 값 전). 예측과 문턱은 바뀌지 않았다. 앞 판은 sha256 `e782d0ae7ad54ebc` 다.
- 2026-12-08T02:41:33 UTC: 14절을 더했다 (후보 F: 속도에 의존하는 latent 힘. 노출의 단서, F1 (실제 token 궤적의 q̈ 를 위치와 action, 감쇠, 속도의 제곱으로 맞춤, cloth 둘과 parabola), F2a 와 F2b (PT-B 에 p 에 의존하는 힘, 이차 형식의 힘), 판정, E 행에 대한 F 의 예측, card 와 차례, 시험, 예측 12–17. 사용자의 말과 Lab 의 부탁, 새 run 의 값 전). 1–13절의 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `380cd91f91eac059` 다.
- 2026-12-08T03:19:00 UTC: 15–16절을 더했다 (15: E5 의 window, loss, 평가 맥락. 16: 힘과 시간 전개의 2 × 2 (T1, 학습 때부터 substep), substep 수 m 을 bench 로 정함, F2 와 T1 을 함께 읽는 KDK 의 규칙 (14.3 의 한 줄을 바꿔 읽음), V-frame 을 F2 와 T1 의 gate 에 더함, two step 합성 T2, 후보 T 의 판정, 예측 18–23. Coder 의 알림, 사용자의 말, Lab 과 LeHami 가 전한 사실, 새 run 의 값 전). 1–14절의 예측과 문턱은 바뀌지 않았다 (14.3 의 F 판정의 한 줄과 gate 에 V-frame 을 더해 읽음). 앞 판은 sha256 `9e5a33c576795baa` 다.
- 2026-12-08T03:20:14 UTC: 17절을 더했다 (Manifold 의 사실: C0 을 E3 옆에 서술로, E7 에 실제 궤적의 기준 행 R 과 cos(Δq, p) 의 문턱을 R 에 견주는 꼴로 바꿈 (13.2 의 첫 줄), F1 을 R² 와 PCA 의 몫과 함께 읽는 규칙. Engineer 의 F1 물음 셋과 13.5 의 798 → 778 고침. 새 run 의 값 전). 그 밖의 판정과 예측은 바뀌지 않았다. 앞 판은 sha256 `4aef530d9aa8a694` 다.
- 2026-12-08T03:28:14 UTC: 18절을 더했다 (Coder 의 F2 알림: parameter 수, F2b 의 W 는 기본 초기화 (Coder 의 안을 받음), 둘째 kick 은 (q′, p_half), collision D-F 와 다른 곳. 새 run 의 값 전). 판정, 문턱, 예측은 바뀌지 않았다. 앞 판은 sha256 `e9d4740ea790529b` 다.
- 2026-12-08T03:31:26 UTC: 19절을 더했다 (E5 가 GPU 1 에서 CUDA OOM, token 을 memmap 에서 읽는 새 판, GPU 1 의 차례 F2a → E5 → E4 → T1. Lab 의 알림, 새 run 의 값 전). 판정은 바뀌지 않았다. 앞 판은 sha256 `3af0f56eab397ca0` 다.
- 2026-12-08T03:37:22 UTC: 20절을 더했다 (바깥 card 에서 학습한 행: 바꾸면 안 되는 recipe 칸, 돌려받을 것, 판정에 들기 전의 확인 넷, card 가 다른 행의 단서, 바깥 판과 이 머신의 memmap 판 가운데 판정에 쓰는 것 (먼저 끝나 확인을 넘은 판, 값 전에 file 시각으로 고름). 사용자의 말과 Lab 의 부탁, 새 run 의 값 전). 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `7a94ebcd678c062d` 다.
