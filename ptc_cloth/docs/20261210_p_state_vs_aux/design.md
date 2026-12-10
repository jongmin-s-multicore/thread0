# p as state against an auxiliary derivative loss

- 부탁: Lab 의 message (2026-12-10). 사용자의 물음: (사용자 요청).
- 이 설계는 2026-12-10T00:12:53 UTC 에 썼다. 새 run 의 값은 없다.
- 노출의 단서: cloth mid4 의 2 × 2 (C, E3, R1, R1b, 세 seed) 의 값과 판정, ptc_mech 의 E1, E2, E7 의 값을 모두 본 뒤에 썼다 (`../20261208_ptc_mechanism/result.md` 1, 4, 5, 8, 15, 28절). Analyst 의 note (`../../analysis/p_state_vs_aux/note.md`, c20db108) 와 Lab 의 세 줄 (같은 날) 도 읽었다. 문턱과 예측은 그 값을 본 뒤에 정했다.

## 1 What is known, and what this design must allow

| 사실 | 값 | 출처 |
|---|---|---|
| rollout 학습에서 p 를 뺌 (E3 대 C, 4.2 배) | +0.035 [+0.028, +0.044], 다르지 않다 (세 seed) | mech result 28절 |
| teacher forcing 에서 p 를 뺌 (R1b 대 R1, 4.2 배) | +0.120 [+0.100, +0.145], R1b 가 더 옮긴다 (세 seed). 범위 안 치우침 단서가 붙음 | 같은 곳 |
| R1 의 범위 안 크기 치우침 | 다섯 크기 모두 양수 (+0.018 … +0.042, 세 seed 평균) | 같은 곳 28.2 |
| C 가 rollout 에서 p 를 쓰는가 | E1 의 p 비 0.47. 시작 p 바꿈과 p 섞기는 4.2 배 u 를 거의 바꾸지 않음 (다르지 않다). cos(Δq, p) 0.059 (실제 궤적 0.326) | mech result 1, 4, 5절 |
| p 를 loss 에만 쓴 run | 없다 | Analyst 의 note 3절 |

- R1 의 teacher forcing 입력 p 는 매 step 실제 frame k − 4 … k − 1 의 causal SG 미분으로 새로 낸 값이다 (`results/ptc_split/rs_train.py` 의 `tf_loss`). R1 은 학습 때 자기 p 를 들고 가지 않는다. 자기 p 를 들고 가는 것은 평가의 rollout 에서만이다.
- R1b − R1 의 +0.120 에는 세 요인이 함께 들어 있다.
  1. p loss 항 (p 의 목표를 맞추는 학습 신호).
  2. 입력의 정보량: R1 은 frame 넷 (SG 의 stencil) 을, R1b 는 frame 하나를 본다.
  3. 상태: rollout 에서 p 를 자기 출력으로 들고 가는가, 아니면 그때그때 예측한 q 에서 다시 내는가.
- 이 설계는 사용자의 물음 (사용자 요청) 이 거짓으로 나와도 결과가 되게 짠다. 지금의 값으로는 rollout 학습에서 p 상태의 이득이 보이지 않았고, teacher forcing 의 이득은 세 요인 가운데 어느 것에서 오는지 모른다.

## 2 Part A: theory (가설로 적는다, 새 run 없음)

"p 를 상태로 쓴다" 는 predictor 가 (q, p) 를 받아 (q′, p′) 를 내고 다음 step 에 p′ 를 다시 넣는다는 뜻이다. "q 만의 상태 + 미분 보조 loss" 는 predictor 가 q 만 받아 q′ 를 내고, 안쪽 표현에서 p 의 목표를 맞추는 head 를 함께 학습하되 그 출력을 다음 step 에 넣지 않는다는 뜻이다. 보조 loss 의 목표는 C 의 p 목표 (실제 token 궤적의 SG 미분, `p_interp_series`) 로 한다. Δq 를 목표로 하는 보조 loss 는 쓰지 않는다. 이 network 는 delta 출력이라 Δq 가 이미 주 출력이고, 그 보조 loss 는 주 loss 와 겹친다.

encoder 는 고정된 DINOv2 다. 보조 loss 는 q 를 바꾸지 못하고 predictor 안쪽의 표현만 바꾼다 (구조에서 나온 말). encoder 를 함께 학습하는 설정의 보조 loss 와는 다른 물음이다.

| 가설 | 주장 | 확인하는 양 | 맞는 쪽 | 반대 쪽 |
|---|---|---|---|---|
| (i) Markov 완결성 | history 가 짧으면 q 하나로는 다음 q 가 정해지지 않는다. 보조 loss 는 학습 신호만 바꾸고 rollout 의 상태는 q 만이라, 속도를 매 step 예측한 q 에서 다시 추측해야 한다 | P0: 실제 q_i(t) 하나에서 p_i(t) 를 읽는 ridge probe 의 R² (6.4). 정보 요인 (H-info, 5.2) 의 표시. 범위 안 one step 의 E1 (실제 context) 을 frame 하나의 행과 frame 넷의 행에서 견줌 | P0 의 R² 가 작고 (≤ 0.30), frame 넷을 본 행 (H4-TF) 이 frame 하나의 행 (R1b) 보다 덜 옮김 | P0 의 R² 가 큼 (≥ 0.60: q 하나에 속도가 거의 들어 있음), 또는 H4-TF 와 R1b 가 다르지 않음 |
| (ii) 오차의 길 | 예측한 q 의 유한 차분으로 낸 속도는 q 의 오차를 Δt 로 나눠 키운다. 들고 가는 p 는 그 나눗셈을 거치지 않는 제 오차를 가진다 | 상태 요인 (H-carry, 5.2): 같은 R1 checkpoint 를 p 를 들고 가며 (R1) 와 예측한 q 에서 다시 내며 (R1-re) rollout. 오차 비 ρ(k) = ε_re(k) ÷ ε_carry(k) (6.5) | R1-re 가 R1 보다 더 옮기고, ρ(k) 가 step 과 함께 1 위로 커짐 | R1-re 와 R1 이 다르지 않음, 또는 ρ(k) ≤ 1 |
| (iii) 범위 밖 | 들고 가는 p 는 학습 범위 밖의 값을 지닐 수 있다. 보조 head 는 q 의 특징을 거쳐서만 작용한다 | 4.2 배에서 p 의 크기 비 κ = median ‖p‖ ÷ ‖p_ref‖ 를 들고 간 p (R1, C), 다시 낸 p (R1-re), 보조 head 의 출력 (AUX-TF) 에서 (6.5). H-state 의 표시 | 1.00 배에서는 셋의 κ 가 비슷하고 4.2 배에서 들고 간 p 의 κ 가 1 에 가장 가까움. H-state 가 "R1 이 덜 옮긴다" | 4.2 배에서 head 의 κ 가 들고 간 p 만큼 1 에 가까움, 또는 H-state 가 "다르지 않다" |

- 기존 값이 이 가설들에 주는 단서 (값을 본 뒤): C 에서 Δq 가 p 의 방향을 따르지 않았다 (E7). (ii) 와 (iii) 가 말하는 "p 를 위치 갱신에 쓴다" 는 C 에서는 맞지 않았다. 이 설계는 같은 시험을 R1 과 새 행에서 다시 한다 (6.6).
- 세 가설은 서로를 배제하지 않는다. 판정은 5절의 표시로 내고, 가설마다 "맞는 쪽", "반대 쪽", "가르지 못함" 으로 적는다. "참" 은 쓰지 않는다 (원인 시험 몇 개로 한 설명만 맞다고 할 수 없음).

## 3 Part B: rows

모두 cloth mid4 (ptc_mechanism 과 같은 학습 목록, 고정된 DINOv2 token 196 × 384, frameskip 5, clip 13, batch 8, 61,170 step, AdamW lr 5e-5 wd 1e-3, warmup 1 % 뒤 cosine, clip 1.0, fp32, dropout 0, checkpoint 다섯 e26–e30) 다. Lab 이 적은 "lc6_patch 의 cloth 설정" 은 이 설정이다: C mid4 와 E3 은 lc6_patch 의 trainer (`lc6p_train.py`) 를 mid4 목록으로 돌린 run 이다.

### 3.1 Teacher forcing branch (판정의 본 줄기)

| 행 | network | 학습 입력 (frame k 를 맞출 때) | loss | 평가 rollout 의 상태 | 새 학습 | seed |
|---|---|---|---|---|---|---|
| R1 (있음) | PT-C 의 network (입력 778, 출력 768) | q = 실제 frame k − 1, p = 실제 frame k − 4 … k − 1 의 causal SG | pos + 1.0 × MSE(p′, p_ref) | (q, p) 를 들고 감 | 없음 | 0, 1, 2 |
| R1-re | R1 의 checkpoint (같은 weight) | (R1 과 같음) | (R1 과 같음) | q 만 들고 가고, p 는 매 step 마지막 q 넷 (frame 3 까지는 실제, 그 뒤는 예측) 의 causal SG 로 다시 냄. p′ 출력은 버림 | 없음 (평가만) | 0, 1, 2 |
| H4-TF | R1 과 같은 network | R1 과 같음 | pos 만 (p loss 무게 0) | R1-re 와 같음 (다시 냄) | 함 | 0, 1, 2 |
| AUX-TF | E3·R1b 의 network (입력 394, 출력 Δq 384) + 보조 head (Linear 394 → 384, 출력 token 의 core 특징에서) | q = 실제 frame k − 1 | pos + 1.0 × MSE(head, p_ref[:, k]) | q 만 들고 감. head 의 출력은 넣지 않음 | 함 | 0, 1, 2 |
| R1b (있음) | E3·R1b 의 network | q = 실제 frame k − 1 | pos 만 | q 만 | 없음 | 0, 1, 2 |

- 무게 1.0 은 C 와 R1 의 p loss 무게 (`lh_common.MOMENTUM_WEIGHT`) 와 같다. 보조 loss 의 목표 `p_ref` 도 R1 의 것과 같다 (`sg_momentum(z)[0]`).
- R1-re 와 H4-TF 는 p 를 "상태가 아닌 입력" 으로 쓰는 행이다: 속도의 정보는 매 step 예측한 q 의 역사에서 다시 낸다. Lab 이 적은 AUX-h2 (history 둘) 대신 이 꼴을 쓴다. 까닭: R1 의 입력 p 가 frame 넷의 SG 라, 같은 SG 를 다시 내면 R1 과 정보량이 같고 network 도 bit 같은 꼴이다. history 둘이면 정보량과 network 가 함께 달라진다.
- teacher forcing 학습에서 R1 과 "들고 가지 않는 R1" 은 같은 학습이다 (학습 때 p 는 늘 실제 frame 에서 다시 낸다). 상태 요인은 R1 의 checkpoint 를 다시 평가해 (R1-re) 새 학습 없이 가른다.
- 짝: H4-TF seed s 는 R1 seed s 와 모든 tensor 의 처음 weight 와 batch 차례가 bit 같다 (config 는 p loss 무게, 행 이름, 시각, card 만 다름). AUX-TF seed s 는 R1b seed s 와 공통 tensor (action embedding, 입력 Linear, core, 출력 Linear) 의 처음 weight 와 batch 차례가 bit 같다. head 의 처음 weight 는 공통 tensor 다음에 정한 규칙으로 낸다 (Coder 가 README 에 적는다).
- parameter 수: R1 과 H4-TF 20,080,968. R1b 19,777,992. AUX-TF 19,929,672 (R1b + 151,680). AUX-TF 와 R1 의 차 151,296 은 R1 의 입력 Linear 가운데 p 를 받는 부분이다.

### 3.2 Rollout branch (서술, GPU 가 남으면)

| 행 | network | 학습 | 평가 rollout | 새 학습 | seed |
|---|---|---|---|---|---|
| C (있음) | PT-C | 자기 출력 7 step, pos + 1.0 × mom | (q, p) 를 들고 감 | 없음 | 0, 1, 2 |
| C-re | C 의 checkpoint | (C 와 같음) | R1-re 와 같은 다시 냄 | 없음 (평가만) | 0, 1, 2 |
| AUX-roll | AUX-TF 와 같은 network | 자기 출력 7 step (E3 의 학습), pos + 1.0 × MSE(head, p_ref) | q 만 | 함 | 0, 1 |
| E3 (있음) | E3 | 자기 출력 7 step, pos 만 | q 만 | 없음 | 0, 1, 2 |

- 이 갈래에서는 4.2 배의 판정을 하지 않는다. E3 과 C 의 차가 +0.035 라 AUX-roll 이 그 사이에 놓이면 어느 쪽과도 0.10 의 차를 낼 여유가 없다 (Analyst 의 note 6절과 같은 까닭). 범위 안의 one step 과 step 별 rollout 오차, probe, κ 를 서술로 적는다.
- C-re 는 C 가 학습 때 본 적 없는 rollout (p 를 다시 냄) 이다. 이 행의 값은 "C 가 들고 간 p 를 다시 낸 p 로 바꾸면" 의 서술이고, R1-re 처럼 같은 학습의 두 평가로 읽지 않는다.
- AUX-roll 짝: seed s 는 E3 seed s 와 공통 tensor 와 batch 차례가 bit 같다.

### 3.3 Water or sand

이번에는 넣지 않는다. teacher forcing 의 q 만 행과 AUX-TF 를 Pour 나 sand 에 새로 학습해야 해서 (seed 마다 두 run 이상) 싸지 않다. cloth 의 판정이 나온 뒤 Lab 이 정한다 (11절).

## 4 Cards and cost

- 학습 card: 이 머신의 GPU 0 (RTX 3090 Ti) 과 GPU 1 (RTX 3090). host0, host5 는 쓰지 않는다 (사용자). card 규칙은 ptc_mechanism 44, 59절 (card 차이 무시) 이다. 학습과 평가의 card 종류와 host 를 config 와 run 기록에 적는다.
- 학습 시간: 기존 R1, R1b, E3 의 run 이 card 둘 모두에서 2.5–3.0 시간이었다 (config 의 시작 시각과 TRAIN_DONE 의 시각). AUX-TF 와 H4-TF 도 같은 꼴로 본다 (Hardware 의 bench 로 고친다).
- 평가: run 하나의 checkpoint 다섯에 mid4 평가 (범위 안 다섯 크기, 범위 밖 여섯 크기) 와 V-frame. 기존 행의 평가 시간으로 Hardware 가 어림한다. R1-re 와 C-re 는 평가만 (seed 셋씩).
- 합: 새 학습 여섯 (teacher forcing) 은 약 17 GPU 시간, card 둘로 약 9 시간이다. rollout 갈래의 AUX-roll 둘은 약 6 GPU 시간이 더 필요하다. 0 CU.

## 5 Verdict rules (4.2 배, 세 seed, 2.48·2.00 배 서술)

### 5.1 Marks

ptc_mechanism 64.2 의 3-seed 표시를 쓴다.

- 행의 값은 gate 를 넘은 seed 의 평균이다 (seed 값은 checkpoint 다섯의 평균). 구간은 13.1 의 episode bootstrap 이다 (같은 뽑기를 모든 행, seed, checkpoint 에 쓰고, 뽑기마다 seed 평균과 차를 냄, 95 %).
- 두 행 A 대 B (둘 다 gate 를 넘은 seed 가 둘 이상):
  - "A 가 더 옮긴다": D = u_A − u_B ≥ +0.10, 아래 끝 > 0, min_s u_A(s) > max_s u_B(s).
  - "A 가 덜 옮긴다": D ≤ −0.10, 위 끝 < 0, max_s u_A(s) < min_s u_B(s).
  - "다르지 않다": |D| < 0.05 이고 구간이 −0.10 … +0.10 안.
  - 그 밖은 "가르지 못함".
- seed 수 표기는 64.2 와 같다 ("(세 seed)" 또는 "(두 seed, <행> seed k 는 gate)").

### 5.2 Verdicts

| 판정 | 견줌 | 한 쪽의 답 | 다른 쪽의 답 |
|---|---|---|---|
| H-state (사용자의 물음의 견줌) | AUX-TF 대 R1 | "AUX-TF 가 더 옮긴다": p 상태 (R1) 가 미분 보조 loss (AUX-TF) 보다 큰 천을 더 지킨다 | "다르지 않다": 미분 보조 loss 가 p 상태만큼 지킨다 |
| H-carry (상태 요인, 가설 ii) | R1-re 대 R1 | "R1-re 가 더 옮긴다": rollout 에서 p 를 들고 가는 것이 다시 내는 것보다 낫다 | "다르지 않다": 같은 network 에서 p 를 들고 가든 다시 내든 같다 |
| H-loss4 (loss 요인, frame 넷) | H4-TF 대 R1-re | "H4-TF 가 더 옮긴다": p loss 항이 이득을 낸다 | "다르지 않다": 같은 입력에서 p loss 항은 이득을 내지 않는다 |
| H-loss1 (loss 요인, frame 하나) | AUX-TF 대 R1b | "AUX-TF 가 덜 옮긴다": 보조 loss 만으로도 q 만의 행이 덜 옮긴다 | "다르지 않다": q 만의 행에 보조 loss 를 더해도 같다 |
| H-info (정보 요인, 가설 i) | H4-TF 대 R1b | "H4-TF 가 덜 옮긴다": frame 넷의 속도 정보만으로 (loss 없이, 상태 없이) 이득이 난다 | "다르지 않다": 정보만으로는 이득이 없다 |

- 각 판정은 두 답 가운데 하나이거나 "가르지 못함" 이다. 반대 방향의 표시 (예: H-state 에서 "AUX-TF 가 덜 옮긴다") 도 표시대로 적고 "물음의 전제와 반대" 를 붙인다.
- 판정 문장 (사용자의 물음에 대한 답): H-state 의 답과 함께, 세 요인의 판정 (H-carry, H-loss4, H-info, H-loss1) 의 표를 적는다. 읽는 법:

| H-state | H-carry | 적는 말 |
|---|---|---|
| R1 이 낫다 | 들고 감이 낫다 | p 를 상태로 들고 가는 것 자체가 이득의 한 부분이다 (가설 ii 쪽) |
| R1 이 낫다 | 다르지 않다 | p 상태 행이 보조 loss 행보다 낫지만, 그 이득은 "상태" 에 있지 않고 입력의 속도 정보나 loss 항에 있다. H-info, H-loss4 로 어느 쪽인지 적는다 |
| 다르지 않다 | (무엇이든) | 이 설정에서 p 상태는 미분 보조 loss 보다 낫지 않다 |
| 가르지 못함 | (무엇이든) | 값과 구간, φ (아래) 를 적는다 |

- 비율 φ (서술): φ_state = (u_AUX-TF − u_R1) ÷ (u_R1b − u_R1). R1b − R1 의 차 가운데 보조 loss 로는 얻지 못한 부분이다. 같은 꼴로 φ_carry = (u_R1-re − u_R1) ÷ (u_R1b − u_R1), φ_info = (u_R1b − u_H4-TF) ÷ (u_R1b − u_R1) 를 구간과 함께 적는다. 세 비율의 합이 1 이 될 필요는 없다 (요인이 더해지는 꼴이라는 보장이 없다).
- 범위 안 크기 치우침 단서: 64.3 의 규칙을 각 견줌에 쓴다 (b 를 다섯 크기에서, 식의 꼴의 Δu_bias 를 1.00 배와 1.60 배에서, 단서 붙임 규칙도 같음). R1 의 치우침이 loss 항에서 오는지 (H4-TF 에 없고 AUX-TF 에 있음) 상태에서 오는지 (R1-re 에 없음) 를 서술로 적는다.

### 5.3 Gate

- 새 학습 행 (H4-TF, AUX-TF, AUX-roll): mid4 6.1 (G1–G3) 과 V-frame 두 눈 셈 (ptc_mechanism 32–33절), checkpoint 다섯 가운데 넷.
- 평가만 하는 행 (R1-re, C-re): rollout 이 바뀌므로 gate 를 그 rollout 으로 다시 낸다 (G1–G3 와 V-frame 의 자동 셈. 눈 셈은 마지막 checkpoint 하나를 Engineer 가 먼저, Analyst 가 따로).
- gate 를 넘지 못한 seed 는 그 행의 값에서 뺀다. 넘은 seed 가 둘 아래인 행이 든 판정은 "가르지 못함 (<행> 의 gate)" 이다. 학습 발산은 한 번 다시 하고, 다시 발산하면 gate 를 넘지 못한 것으로 센다. host 의 사고는 같은 seed 로 한 번 다시 한다.
- R1-re 가 gate 를 넘지 못하면 그 자체가 결과다: "R1 의 network 는 p 를 다시 내는 rollout 에서 범위 안을 지키지 못한다" 를 적고 H-carry 는 "가르지 못함 (R1-re 의 gate)" 이다.

## 6 Measurement

### 6.1 u, gate, b

mid4 의 도구 (함께 쓰는 decoder 쌍, 실제 frame 0–3 뒤의 step 4–12, u, d, G1–G3, V-read-D) 와 ptc_mechanism 4.1, 64.3 의 양을 바꾸지 않고 쓴다. 기존 행 (C, E3, R1, R1b) 은 통과한 평가 출력을 다시 쓴다.

### 6.2 In-range one step and rollout error by step

- one step: E1 (one step token 오차 ÷ copy 오차, C 의 표준화 공간) 을 범위 안 다섯 크기에서 행마다.
- rollout 오차: step k = 4 … 12 마다 e_tok(k) = MSE(q̂_k, q_k) ÷ MSE(q_3, q_k) (copy 대비, 같은 공간). 범위 안 다섯 크기와 4.2 배. 행 값과 구간은 5.1 과 같다.
- 서술 표시 (범위 안, step 10–12 평균의 ln 비): 두 행 A, B 의 ln(e_A ÷ e_B) 가 +0.10 이상이고 아래 끝 > 0 이면 "A 의 오차가 크다", |·| < 0.05 이고 구간이 ±0.10 안이면 "다르지 않다". 판정에는 쓰지 않는다. rollout 갈래 (3.2) 의 C, E3, AUX-roll 도 이 표로 적는다.

### 6.3 Use test (Lab 의 셋째 줄)

- ptc_mechanism 4.3 의 E2 (가: 시작 p 를 1.00 배의 같은 row 의 p 로 바꿈, 나: step 마다 token 사이에서 p 를 섞음) 를 p 를 입력으로 받는 행 모두에서 같은 법으로 낸다: C (있음), R1, R1-re, H4-TF. R1-re 와 H4-TF 의 (가) 는 시작 frame 0–2 를 1.00 배 episode 의 것으로 바꾸고 frame 3 은 바꾸지 않는다 (다시 내는 p 의 첫 값이 바뀜).
- E1 의 p 비 (ptc_mechanism 4.2, one step, 4.2 배) 도 같은 행에서 낸다.
- q 만의 행 (R1b, AUX-TF, E3, AUX-roll) 에는 p 입력이 없어 E2 를 낼 수 없다 ("해당 없음"). 이 행들의 "쓰임" 은 6.4 의 probe 로 본다: 안쪽에 p 가 있는지.
- 서술 표시는 ptc_mechanism 4.3 과 같다. 견줌: R1 과 C 의 E2 (teacher forcing 행이 rollout 행보다 p 를 더 쓰는가).

### 6.4 Probes (CPU)

- P0 (가설 i 의 전제): 실제 q_i(t) 하나에서 p_ref_i(t) 를 읽는 ridge (token 마다 같은 사상, 384 → 384). episode 로 다섯 묶음의 cross-fit, ridge 의 세기는 학습 묶음 안의 cross-validation. 범위 안 1.00 배와 4.2 배, t = 4, 8, 12. 양은 차원을 합한 R².
- head 의 R²: AUX-TF 와 AUX-roll 의 head 출력과 p_ref 의 R² (다시 맞추지 않음). 실제 context 의 one step 과 rollout 의 step 8, 12.
- 안쪽의 R²: R1b, E3, AUX-TF, AUX-roll 의 core 출력 h_i (394) 에서 p_ref_i 를 읽는 ridge (P0 와 같은 법). 실제 context 와 rollout.
- 읽는 법 (서술 표시):
  - "안쪽에 p 가 있다": 실제 context 의 head 나 안쪽 R² 가 P0 보다 0.10 이상 크다.
  - "rollout 에서 p 를 잃는다": rollout step 12 의 R² 가 실제 context 의 R² 보다 0.20 이상 작다.
  - H-state 가 "AUX-TF 가 더 옮긴다" 이고 AUX-TF 의 안쪽에 p 가 있으면 "보조 loss 행은 p 를 표현하지만 rollout 에 쓰지 못한다" 로 적는다. 안쪽에 p 가 없으면 "보조 loss 행은 p 를 표현하지 못한다" 로 적는다.

### 6.5 Velocity error path and size of p (가설 ii, iii)

- R1, C (들고 간 p) 와 R1-re, C-re (다시 낸 p), AUX-TF, AUX-roll (head) 의 rollout step 4 … 12 에서:
  - ε(k) = ‖p̂_k − p_ref,k‖ ÷ ‖p_ref,k‖ (token 과 episode 의 중앙값). 들고 간 p 는 ε_carry, 다시 낸 p 는 ε_re (R1 의 rollout 에서 예측한 q 로 SG 를 낸 값도 함께, 같은 rollout 안의 견줌).
  - ρ(k) = ε_re(k) ÷ ε_carry(k), 같은 rollout 안.
  - κ = median ‖p̂_k‖ ÷ ‖p_ref,k‖ 를 1.00 배와 4.2 배에서.
- 서술 표시: ρ(12) ≥ 1.5 이고 세 seed 모두 1 위면 "다시 낸 속도의 오차가 크다", ρ(12) ≤ 1 이면 "다시 낸 속도의 오차가 크지 않다".

### 6.6 Direction (서술)

- ptc_mechanism 4.4 의 cos(Δq, p) 와 ‖Δq‖ ÷ ‖p‖ 를 R1 과 H4-TF (다시 낸 p) 에서 1.00 배와 4.2 배로 낸다. C 의 0.059 와 실제 궤적 0.326 옆에 적는다.

## 7 Checks

| Check | 통과 | 넘지 못하면 |
|---|---|---|
| V-pair-h4 | H4-TF seed s 와 R1 seed s 의 모든 tensor 의 처음 weight 와 batch 차례가 bit 같고, config 는 p loss 무게, 행, 시각, card 만 다름 | code 를 고친다 |
| V-pair-aux | AUX-TF (AUX-roll) seed s 와 R1b (E3) seed s 의 공통 tensor 와 batch 차례가 bit 같음 | code 를 고친다 |
| V-nofeed | AUX 행에서 head 의 weight 나 출력을 바꿔도 rollout 의 q 가 bit 같음 | code 를 고친다 |
| V-aux-loss | 실제 batch 하나에서 AUX 의 보조 항이 같은 p_ref 에 대한 MSE 이고 무게가 1.0. frame 4 의 pos 항이 R1b 와 bit 같음 (같은 처음 weight) | code 를 고친다 |
| V-h4 | H4-TF 의 p 출력 쪽 weight 에 gradient 가 없음 (무게 0). frame 4 의 pos 항이 R1 과 bit 같음 | code 를 고친다 |
| V-re | R1-re 의 step 4 입력 p 가 R1 의 teacher forcing 입력 (실제 frame 0–3 의 causal SG) 과 bit 같고, step 5 부터는 예측한 q 가 들어감. R1-re 의 step 4 예측이 R1 의 step 4 예측과 bit 같음 | code 를 고친다 |
| V-e2 | 새 행의 E2 가 C 에서 통과한 E2 값을 다시 냄 (C seed 0 의 (가) 하나) | code 를 고친다 |
| V-probe | P0 의 cross-fit 에서 같은 episode 가 학습과 읽기 양쪽에 들지 않음. 무작위 p (섞은 episode) 에서 R² 가 0.02 아래 | code 를 고친다 |
| V-frame | ptc_mechanism 32–33절의 두 눈 셈 | 33절대로 |

## 8 Predictions (Designer, 1절의 값을 본 뒤, Analyst 가 기록한다)

| # | Quantity | 예상 |
|---|---|---|
| 1 | 새 학습 여섯 (H4-TF, AUX-TF 세 seed씩) 이 모두 gate 를 넘는다 | 75 % |
| 2 | R1-re 의 세 seed 가 gate 를 넘는다 | 55 % |
| 3 | H-state: "AUX-TF 가 더 옮긴다" (p 상태 행이 낫다) | 45 % |
| 4 | H-state: "다르지 않다" | 20 % |
| 5 | H-carry: "R1-re 가 더 옮긴다" (들고 감이 낫다) | 30 % |
| 6 | H-carry: "다르지 않다" | 35 % |
| 7 | H-loss1: "AUX-TF 가 덜 옮긴다" | 20 % |
| 8 | H-info: "H4-TF 가 덜 옮긴다" | 40 % |
| 9 | P0 의 R² (1.00 배, t = 8) ≤ 0.30 | 60 % |
| 10 | AUX-TF 의 실제 context head R² 가 P0 보다 0.10 이상 큼 | 65 % |
| 11 | R1 의 ρ(12) ≥ 1.5 (세 seed) | 50 % |
| 12 | 범위 안 b 가 다섯 크기 모두 양수인 행: H4-TF | 35 % |
| 13 | 같은 것: AUX-TF | 25 % |

- Designer 의 까닭: C 에서 p 의 쓰임이 약했고 (E2, E7), R1 의 학습은 p 를 들고 가지 않는다. 이 두 사실에서 상태 요인 (H-carry) 은 크지 않으리라 보고, 이득은 입력의 속도 정보나 p loss 항 쪽에 있으리라 본다 (8). 보조 loss 는 q 만의 행에서 안쪽에 p 를 만들지만 (10), 그것만으로 범위 밖 크기를 지키지는 못하리라 본다 (3, 7). R1-re 는 학습 때 본 적 없는 rollout 이라 gate 가 위험하다 (2).

## 9 Stages and stop rules (값 전에 정한다)

| 단계 | GPU 0 (RTX 3090 Ti) | GPU 1 (RTX 3090) | 그 사이 (CPU 나 비는 card) |
|---|---|---|---|
| 1 | H4-TF s0 학습, 평가 | AUX-TF s0 학습, 평가 | R1-re s0, s1, s2 평가. P0 probe |
| 2 | H4-TF s1 | AUX-TF s1 | 6.3–6.6 의 계산 (있는 행) |
| 3 | H4-TF s2 | AUX-TF s2 | |
| 4 (GPU 가 남으면) | AUX-roll s0 | AUX-roll s1 | C-re s0, s1, s2 평가 |

- 단계 1 에서 한 행의 s0 가 gate 를 넘지 못하면 (발산은 한 번 다시 한 뒤) 그 행의 s1, s2 를 하지 않고 Lab 에게 알린다. 그 행이 든 판정은 "가르지 못함 (<행> 의 gate)" 이다. 다른 행은 계속한다.
- R1-re 의 세 seed 가 모두 gate 를 넘지 못하면 H-carry 는 5.3 의 끝 줄대로 적고 C-re 는 하지 않는다.
- 단계 3 이 끝나면 teacher forcing 갈래의 판정을 낸다. 단계 4 는 그 뒤의 서술이다. Lab 이 GPU 를 다른 일에 쓰기로 하면 단계 4 를 하지 않아도 판정은 바뀌지 않는다.
- V-pair 나 V-re 가 넘지 못하면 학습과 평가를 시작하지 않는다.

## 10 New code (Coder 에게)

통과한 file 은 고치지 않는다. 새 file 은 `results/p_state_aux/` 에 놓는다.

1. model: `psa_models.py`. rs_models 의 QModel 에 보조 head (Linear 394 → 384, 출력 token 의 core 특징에서) 를 더한 `QAuxModel(n, seed)`. 공통 tensor 는 QModel 과 같은 seed 에서 bit 같게, head 는 그 뒤에 정한 규칙으로 낸다. forward 는 QModel 과 같은 꼴 (q′, 읽지 않은 p) 을 내고, head 의 출력은 따로 낸다 (평가 code 가 E3, R1b 와 같은 길로 돌게).
2. 학습: `psa_train.py`. `rs_train.py`, `pm_e3.py`, `lc6p_train.py` 를 고치지 않고 부른다.
   - H4-TF: rs_train 의 arm TF 를 p loss 무게 0 으로 (tf_loss 의 momentum_weight 인자). config 에 무게 0 과 행 이름을 적는다.
   - AUX-TF: tf_loss 의 TFQ 길에 보조 항 (1.0 × MSE(head, p_ref[:, k])) 을 더한 loss.
   - AUX-roll: pm_e3 의 학습 (lehami_loss, 무게 0) 에 보조 항을 더한 loss (step 마다 head 의 출력을 그 frame 의 p_ref 에 맞춤).
3. 평가: `psa_eval.py`. ptc_mech 의 통과한 평가 (mid4 의 u, gate, b, V-frame 의 자동 셈) 를 부르고, rollout 의 꼴 하나를 더한다: "다시 냄" (p 를 매 step 마지막 q 넷의 causal SG 로, frame 3 까지는 실제). R1-re, H4-TF, C-re 가 이 꼴을 쓴다. 평가 때 step 별 q̂, p̂ (들고 간 것, 다시 낸 것, head 의 것) 와 core 출력 h 의 일부 (6.4 에 쓰는 episode 와 step) 를 저장한다.
4. E2 와 E1, E7: ptc_mech 의 통과한 E2, E1, E7 code 를 새 행에 부르는 wrapper. R1-re 와 H4-TF 의 (가) 는 frame 0–2 바꾸기.
5. CPU 분석: `psa_probe.py` (6.4 의 P0, head, 안쪽의 ridge), `psa_err.py` (6.2 의 e_tok(k), 6.5 의 ε, ρ, κ).
6. report: `psa_report.py`. 5.1 의 표시와 5.2 의 판정 다섯, φ 셋, 64.3 의 치우침 단서, 6.2–6.6 의 서술 표. 기존 행은 통과한 출력을 읽는다.
7. 시험: 7절의 V-pair-h4, V-pair-aux, V-nofeed, V-aux-loss, V-h4, V-re, V-e2, V-probe.

## 11 Limits

1. 정보 요인과 상태 요인은 frame 넷의 SG 라는 한 꼴에서만 가른다. history 둘이나 다른 미분 stencil 은 보지 않는다.
2. teacher forcing 갈래의 결론은 teacher forcing 학습에서만 말한다. rollout 학습에서는 p 의 이득 자체가 보이지 않았다 (E3 대 C). 3.2 는 서술이다.
3. R1-re 와 C-re 는 학습 때 본 적 없는 rollout 꼴이다. R1-re 는 teacher forcing 학습의 입력과 같은 꼴이라 C-re 보다 덜하지만, 예측한 q 에서 낸 SG 는 학습 때 본 적이 없다.
4. 보조 loss 의 목표는 p_ref 하나, 무게는 1.0 하나다. 다른 무게와 Δq 목표는 보지 않는다.
5. 고정된 DINOv2 encoder 다. 보조 loss 가 encoder 를 바꾸는 설정에는 답하지 않는다.
6. cloth mid4, 4.2 배의 크기 하나가 판정이다. 범위 안 크기 치우침 (64.3) 을 가를 수 없는 부분이 남을 수 있다.
7. water 와 sand 는 이번에 하지 않는다 (3.3).

## 12 Is the question better split

- 나눈다. 사용자의 물음은 두 물음을 담고 있다.
  - (1-TF) p 의 이득이 보인 teacher forcing 에서, 그 이득이 상태에서 오는가, 입력의 속도 정보에서 오는가, p loss 에서 오는가. 이 설계의 판정 (5절) 이 답한다.
  - (1-roll) rollout 학습에서 p 상태가 보조 loss 보다 나은가. 지금의 값으로는 p 상태가 q 만보다도 낫지 않았다 (E3 대 C, 다르지 않다). 범위 밖 크기로는 답할 여유가 없고, 범위 안 오차와 probe 의 서술 (3.2) 만 낸다.
- 이론 (2절) 은 두 물음에 함께 쓴다. 가설 (ii) 는 H-carry 로, (i) 은 H-info 와 P0 로, (iii) 은 H-state 와 κ 로 읽는다.

## 13 Requests

- Coder: 10절의 code.
- Engineer: 기준에 이 설계, code V (7절), 값 V.
- Hardware: bench, 9절의 단계, card 와 host 의 기록.
- Analyst: 예측 1–13 의 기록, 봉인 읽기 script, 봉인 읽기.

## 14 Answers to Coder before code (2026-12-10T00:18:25 UTC, Coder0 의 물음 다섯, code 와 새 run 의 값 전)

판정, 문턱, 예측은 바뀌지 않는다. 5.3, 6.3, 6.4, 7절의 빈 곳과 5.3 의 잘못 하나를 정한다.

- 14.1 평가만 하는 행 (R1-re, C-re) 의 V-frame. 5.3 의 "V-frame 의 자동 셈" 은 잘못이다. ptc_mechanism 32절이 자동 셈을 판정에서 뺐다. 고친 규칙:
  - checkpoint 의 통과: G1–G3 와 두 눈 셈 (ptc_mechanism 32–33절의 frame 아홉 장, 규칙, 순서) 을 함께 넘는다.
  - 눈 셈은 R1-re, C-re 의 seed 셋 × checkpoint 다섯 모두에 한다 (마지막 checkpoint 하나만 보지 않는다). rollout 이 바뀌면 어느 checkpoint 든 꼴을 잃을 수 있다.
  - 행의 통과: 다섯 가운데 넷 이상. 자동 셈은 기록으로만 남긴다.
  - code 는 checkpoint 마다 32절의 frame 아홉 장과 Enc-Dec frame 을 내고, gate 는 두 눈 셈 기록 file 을 입력으로 받는다.
- 14.2 V-probe 의 섞기. V-probe 는 cross-fit 에 새는 곳이 없는지 보는 확인이다. episode 만 섞으면 token 위치마다의 평균 p 가 남고, 같은 ridge 가 q 의 위치 정보로 그 평균을 읽을 수 있다. 이 값은 새는 곳에서 오지 않고 실제 신호에서 온다.
  - 통과 기준: (episode, token) 을 함께 섞은 p 에서 R² < 0.02.
  - episode 만 섞은 R² 는 서술로 적는다 ("위치 평균 p 로 읽히는 R²"). P0 와 안쪽 R² 의 차 (6.4 의 0.10 문턱) 는 두 값이 같은 위치 평균을 함께 가지므로 바뀌지 않는다.
- 14.3 6.4 의 짝. Coder0 의 안을 쓴다.
  - 안쪽 R²: frame k 를 내는 step 의 core 출력 h (입력이 q_{k−1} 까지) 에서 p_ref_k 를 읽는다. AUX head 의 목표와 같은 짝이다.
  - P0: q_t 에서 p_t 를 읽는다 (t = k).
  - k: 실제 context 에서 4, 8, 12. rollout 에서 8, 12.
  - checkpoint: seed 마다 마지막 checkpoint (e30) 하나. seed 셋 모두.
  - 한계: h 는 q_{k−1} 까지의 history 를 보고 P0 는 frame 하나만 본다. "안쪽에 p 가 있다" 는 frame 하나로 읽히는 양보다 많다는 뜻으로만 읽는다.
- 14.4 64.3 의 둘째 조건을 D < 0 에 쓰는 법. 원래 식 `D − Δu_bias < 0.10` 을 부호에 맞춰 `sign(D) × (D − Δu_bias) < 0.10` 으로 읽는다 (상호작용은 0.05). Coder0 의 `|D − Δu_bias| < 0.10` 과 결과가 같다: 둘이 다른 경우는 Δu_bias 가 D 를 0.10 넘게 지나는 때뿐이고, 그때는 (가) 의 `|Δu_bias| ≥ 0.30 × |D|` 가 먼저 참이다. 어느 식으로 짜도 되고 README 에 적는다.
- 14.5 6.3 E2 (가) 의 "다시 냄" 행. Coder0 의 안이 맞다.
  - 바꾼 frame 0–2 는 history 에서 밀려날 때까지 p 의 SG 에 남는다: step 4 (frame 0–3), step 5 (1–4), step 6 (2–5). step 7 부터는 남지 않는다.
  - 바꾼 frame 은 p 의 계산에만 쓴다. network 에 들어가는 q 는 실제 frame 3 과 그 뒤의 예측 q 다.
  - 더 적는 양: 바꾼 frame 0–2 와 실제 frame 3 이 이어지는 곳에서 SG 가 큰 값을 낼 수 있다 (두 episode 의 천 크기가 다르면 q_3 − q_2 가 크다). 이 행의 (가) 는 C 의 (가) 와 바꾸는 크기가 다를 수 있다. step 4 의 ‖p̂_4(바꿈) − p̂_4(바꾸지 않음)‖ ÷ ‖p_ref,4‖ 를 행마다 (C 의 (가) 도) 적어 두 행의 바꿈 크기를 나란히 적는다. 서술이고 판정에 쓰지 않는다.

## Record

- 2026-12-10T00:12:53 UTC: 썼다 (Lab 의 부탁, 사용자의 물음. Analyst 의 note c20db108 와 Lab 의 세 줄을 넣음. 새 run 의 값 전).
- 2026-12-10T00:18:25 UTC: 14절 (Coder0 의 물음 다섯: R1-re·C-re 의 V-frame 은 두 눈 셈, V-probe 섞기, 6.4 짝, 64.3 의 D<0, E2 (가) 의 history). code 와 새 run 의 값 전 앞 판은 sha256 `7c41a769ec7a71e8` 다.
