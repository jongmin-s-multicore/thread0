# PushT planning success: PT-C against DINO-WM (frozen DINOv2, seed 0)

- 부탁: Lab 의 message (2026-12-06). 사용자가 LeHami 세션에서 (사용자 요청), 그다음에 (사용자 요청) 라고 물었고 (사용자 요청) 라고 확인했다. Lab 이 다른 설계보다 먼저 맡겼다.
- 이 설계는 2026-12-06T12:43:36 UTC 에 썼다. 새 model 의 값은 없다. Designer 가 읽은 것은 이미 기록된 공개 checkpoint 의 값 (`results/experiment_record.md` 2절, 4절), `notes/lehami.md` 의 'PT-C 를 PushT planning 성공률로 견줌', 설정 file, data 의 길이다.
- seed 는 0 하나다 (예비). 0 CU 다. 판정 문장에 "seed 하나 (예비)" 를 붙인다.

## 1 Question

지금까지 PT-C 와 DINO-WM 을 견준 양 (cloth 의 E1, u_edge, u_rel, PhyWorld 의 fast one step) 은 예측을 읽는 값이고 방향이 갈렸다. world model 을 쓰는 곳은 planning 이고 DINO-WM 논문의 기본 지표도 planning 성공률이다. PT-C 는 planning 으로 평가한 적이 없다.

- 물음: 같은 DINOv2 patch token 과 같은 PushT data 로 학습한 PT-C 가 DINO-WM 보다 MPC-CEM 의 성공률이 높은가.
- H-clear: PT-C 의 성공률이 DINO-WM 보다 높다 (기본 설정이나 먼 목표에서, 6절의 규칙).
- H-plan (LeHami 가 값 전에 세운 가설, 짐작 35 %): 목표가 50 step 이상이면 PT-C 의 성공률이 DINO-WM 보다 높다.

## 2 What exists

| 사실 | 값 | 출처 |
|---|---|---|
| 공개 DINO-WM PushT checkpoint 의 성공률 | 0.92 (50 episode, seed 99, 이항 표준오차 0.04. 논문 0.90) | experiment_record 2절, `runs/pusht_mpc` |
| 그 평가의 시간 | 5 시간 16 분 (GPU 1, MPC 10 회까지, 성공한 episode 는 건너뜀) | `runs/pusht_mpc/run_info.txt` |
| 목표 거리별 (공개 checkpoint, 쌍 20 개) | 25 step 17/20. 50 step 은 horizon 25 로 1/20, horizon 50 으로 4/20. 75 step 은 1/20 과 0/20 | experiment_record 4.2 |
| 그 실행의 시간 | 25 step 4.1 시간, 50 과 75 step 은 실행 하나에 14–17 시간 (GPU 를 나눠 쓴 때가 있다) | `runs/pusht_lh_*/run_info.txt` |
| 먼 목표가 안 되는 까닭 (공개 checkpoint) | horizon 25 에서는 비용 함수가 "agent 만 목표 자리에 간 상태" 를 낮게 매긴다. model 의 오차가 까닭이 못 된다. 긴 horizon 에서는 open-loop 오차가 커진다 (latent MSE 5 step 0.064, 25 step 0.146, 50 step 0.33) | experiment_record 4.1 |
| 공개 checkpoint 의 학습량 | epoch 2 (checkpoint 의 기록). 학습 window 는 1,981,721 개라 batch 32 로 약 124,000 step, frame 으로 약 1,590 만 장 | checkpoint, `seq_lengths.pkl` |
| data | `data/pusht_noise`: 학습 궤적 18,685 개 (raw frame 2,336,736 장, 길이 49–246), val 궤적 21 개 (2,514 장) | `seq_lengths.pkl` |
| token cache | `data_ssd/pusht_noise_dinofeat/{train,valid}/feat.f16`: 5 frame 간격의 DINOv2 patch token, 학습 474,498 장, 71 GB | HWM 의 실행 기록 (2026-10-12) |
| predictor (공개) | ViT depth 6, head 16, mlp 2048, 폭 404 (token 384 + proprio 10 + action 10), history 3, frameskip 5, parameter 2,012 만 | `hydra.yaml`, checkpoint |

- val 궤적은 21 개다. 평가 episode 는 이 21 개에서 뽑은 구간이라 서로 독립이 못 된다 (6절의 bootstrap 은 궤적 단위로 한다).

## 3 Rows

| 행 | model | 학습 | 쓰임 |
|---|---|---|---|
| D-eq | DINO-WM (공개 설정의 predictor 와 loss) | 새로 학습. PT-C 와 같은 양의 frame, 같은 token cache, 같은 card | 판정의 기준 |
| PT-C | PT-C 의 꼴 (4절) | 새로 학습 | 판정의 대상 |
| D-pub | 공개 checkpoint | 없음 | 참고 행. 판정에 쓰지 않는다 |

Lab 의 물음 2 (기준을 공개 checkpoint 로 할지, 다시 학습할지) 의 답: 판정은 다시 학습한 D-eq 로 낸다. 공개 checkpoint 는 참고 행으로 옆에 적는다.

- 까닭 1 (학습량): 공개 checkpoint 는 frame 약 1,590 만 장을 봤다. cloth 의 recipe 대로 학습한 PT-C 는 538 만 장을 본다 (61,170 step × clip 8 개 × 11 장). 세 배의 차다. 공개 checkpoint 와 견주면 model 의 꼴과 학습량이 섞인다.
- 까닭 2 (card 와 data 의 길): 공개 checkpoint 는 다른 장비에서 image 로 학습했다. D-eq 와 PT-C 는 같은 card, 같은 token cache, 같은 clip 의 시작점으로 학습한다.
- 까닭 3 (상한): 공개 checkpoint 는 기본 설정에서 0.92 라 상한에 가깝다. 학습량이 적은 D-eq 는 그보다 낮을 수 있고, 그러면 기본 설정에서도 차가 보일 자리가 생긴다.
- 치르는 값: 두 행 모두 공개 checkpoint 보다 덜 학습된 model 이다. 결과는 "이 학습량에서" 의 견줌이다 (한계 3). D-eq 가 기본 설정에서 0.50 에 못 미치면 판정 문장에 그 사실을 붙인다 (6.4).

학습량을 맞추는 법 (값 전에 정한다):

| 양 | PT-C | D-eq |
|---|---|---|
| optimizer step | 61,170 | 42,054 |
| batch | clip 8 개 (clip 하나는 model frame 11 장) | window 32 개 (window 하나는 4 장) |
| 본 frame | 5,382,960 | 5,382,912 |
| 예측한 frame | 3,425,520 (clip 마다 자기 출력 7 step) | 4,037,184 (window 마다 3 장) |

- 맞추는 양은 본 frame 의 수다. D-eq 의 step 수는 (PT-C 의 step × batch × 11) ÷ (32 × 4) 를 올림한 값이다.
- PT-C 의 batch 는 LC6-patch stage 3 이 실제로 쓴 값이다. Coder 가 그 config 에서 확인하고, 8 이 아니면 위 식으로 D-eq 의 step 수를 다시 내서 학습 전에 알린다.
- 두 행의 wall-clock 과 GPU memory 도 함께 적는다 (서술).

## 4 PT-C on PushT

cloth (LC6-patch stage 3) 와 PhyWorld (PW-patch) 의 PT-C 와 같은 꼴이다. PushT 에서 달라지는 곳은 proprio 와 action 의 차원 둘이다.

| Item | Value |
|---|---|
| token | 고정된 DINOv2 의 patch token 196 개 × 384. token cache 에서 읽는다. 차원마다 학습 frame 의 평균과 표준편차로 표준화한다 (학습하지 않는 값) |
| proprio | DINO-WM 과 같은 proprio (agent 의 자리와 속도 4 차원) 를 공개 checkpoint 의 proprio encoder (parameter 50 개의 선형 embedding, 10 차원) 로 옮긴다. 이 encoder 는 고정한다. 10 차원도 학습 frame 의 통계로 표준화한다 |
| state | q_i = [표준화한 token_i (384), 표준화한 proprio embedding (10)] 의 394 차원. p_i 는 anchor frame 넷에서 낸 causal SG 미분 (cloth 와 같은 식) |
| predictor | free 꼴: token 마다 [q_i, p_i] 와 action embedding 을 넣고 (Δq_i, Δp_i) 를 낸다. 입력 Linear (394 × 2 + 10 → 404), ViT core (폭 404, depth 6, head 16, dim_head 64, mlp 2048, dropout 0, 자리 196), 출력 Linear (404 → 788). core 의 크기는 공개 predictor 와 같다 |
| action | model step 하나의 raw action 다섯 (2 차원 × 5 = 10 차원), DINO-WM 의 PushT 와 같은 정규화. embedding 은 cloth 의 PT-C 와 같은 법 (10 차원) |
| clip | model frame 11 장 (raw 51 장, frameskip 5). anchor 는 실제 frame 0–3, 자기 출력을 받는 7 step (frame 4–10). 시작점은 token cache 가 있는 raw frame (5 의 배수) |
| loss | cloth 의 PT-C 와 같다 (`lehami_loss` 의 꼴, q 와 p 의 두 항, p 의 참조는 `p_interp_series`, SIGReg 의 무게 0). q 의 394 차원 모두에 건다 |
| optimizer | lr 5e-5, wd 와 warmup (611 step) 뒤 cosine 은 cloth 와 같다. 61,170 step, batch 8, fp32, compile 없음 |
| checkpoint | 마지막 step 하나를 평가한다 (planning 평가가 길다). 53,014 step 부터의 다섯은 저장만 한다 |
| seed, card | seed 0. card 는 7절 |

- proprio encoder 를 공개 checkpoint 의 것으로 고정하는 까닭: planning 의 비용은 latent 에서 낸다. 세 행 (D-eq, PT-C, D-pub) 의 목표 latent 가 같은 함수로 나오면 비용 함수가 행 사이에서 같다. PT-C 의 q 에 학습하는 층이 없다는 원칙 (LC6-patch 3.1) 도 지켜진다.
- planning 에 넘기는 값: PT-C 의 예측 q 를 표준화 전의 단위로 되돌려 visual (384) 과 proprio (10) 로 나눈다. 비용 함수는 DINO-WM 의 것을 고치지 않고 쓴다.
- 학습이 유한하지 않은 값으로 멈추면 같은 설정으로 한 번 다시 실행한다. 다시 멈추면 "학습 발산" 이고 PT-C 의 평가는 하지 않는다 (LC6-patch 3.5 의 규칙).

D-eq 의 recipe:

- 공개 설정과 같다: predictor (폭 404, history 3, causal mask), teacher forcing 의 one step loss (visual 과 proprio 의 MSE), predictor 와 action encoder 의 lr 5e-4, batch 32, dropout 은 공개 설정의 값, frameskip 5.
- 공개 설정과 다른 곳 셋 (한계 4): (1) image 대신 token cache 에서 읽고 window 의 시작점이 5 의 배수다. (2) proprio encoder 를 공개 checkpoint 의 것으로 고정한다. (3) decoder 를 학습하지 않는다 (planning 은 decoder 를 쓰지 않는다).
- 42,054 step 의 마지막 weight 를 평가한다.

## 5 Planning protocol

두 행에 같은 episode, 같은 planner 설정, 같은 seed (99) 를 쓴다. `plan.py` 와 planner 의 code 는 고치지 않고, 부르는 새 file 을 쓴다.

### 5.1 Planner

- `plan_pusht.yaml` 의 MPC-CEM: sample 300, topk 30, opt step 30, 비용은 마지막 step 의 visual 과 proprio 의 latent MSE (alpha 1). 고치지 않는다.
- model 에 주는 history: 행마다 학습 때와 같은 수의 실제 frame 을 준다. PT-C 는 넷 (15 env step 앞에서 시작해 5 step 간격), D-eq 는 셋 (10 env step 앞에서 시작).
  - episode 의 시작: 시작 상태보다 앞의 frame 은 val 궤적에서 읽는다 (시작 index 는 15 이상으로 뽑는다, 5.2).
  - MPC 가 다시 계획할 때: 실행한 action 으로 env 가 낸 frame 을 5 env step 마다 모아 마지막 넷 (셋) 을 준다.
- 공개된 방식 (frame 한 장으로 계획) 은 D-eq 에 한 번 더 실행한다 (기본 칸만, 6.5 의 대조).

### 5.2 Episodes

val 궤적 21 개에서 (시작, 목표) 쌍을 뽑는다. 시작 index 는 15 이상이고 목표는 d env step 뒤의 상태다. 궤적마다 고르게, seed 99 로 뽑고 목록을 file 로 저장한다 (sha256 을 적는다). 길이가 모자라 쌍을 낼 수 없는 궤적은 그 칸에서 뺀다 (val 궤적의 길이는 76–167 이다). 두 행이 같은 file 을 쓴다.

| 칸 | 목표 거리 d | planner horizon | 한 번에 실행하는 action | MPC 반복 | episode 수 | 쓰임 |
|---|---|---|---|---|---|---|
| A (기본) | 25 | 5 (25 env step) | 5 | 10 회까지, 성공하면 멈춤 | 50 | 논문의 기본 설정과 같다 |
| B (먼 목표) | 50 | 10 (50 env step) | 10 | 3 회까지 | 30 | model 의 긴 rollout 이 쓰이는 칸 |
| C (더 먼 목표) | 75 | 15 (75 env step) | 15 | 2 회까지 | 20 | Stage 3 (7절의 조건) |

- 먼 목표에서 planner horizon 을 목표 거리와 같게 놓는 까닭: horizon 25 로 먼 목표를 풀면 비용 함수의 문제로 막힌다는 것이 공개 checkpoint 에서 확인됐다 (2절). 그 칸은 model 을 바꿔도 달라질 까닭이 적다. horizon 을 목표 거리와 같게 놓은 칸이 model 의 rollout 오차를 본다. PT-C 는 자기 출력 7 step 으로 학습했고 칸 B 는 10 step, 칸 C 는 15 step 을 예측한다.
- 성공의 정의는 `plan.py` 를 따른다 (agent 와 block 의 상태가 목표와 문턱 안). "block 만 맞음" 과 block 의 끝 오차 (px, 각도) 도 함께 저장한다.
- 칸 B 와 C 의 MPC 반복 수는 공개 checkpoint 의 실행에서 "성공 수가 첫 반복 뒤로 늘지 않았다" 는 기록과 시간을 보고 줄였다. 반복마다의 성공 수를 저장한다.

## 6 Verdict rules (seed 하나, 예비)

### 6.1 Quantities

- s_X(칸) = 행 X 의 성공한 episode 의 비. Δ = s_PT-C − s_D-eq (같은 episode 끼리).
- 구간: 궤적 단위의 bootstrap. val 궤적 21 개를 복원 추출하고 뽑힌 궤적의 episode 를 모두 넣어 Δ 를 다시 낸다. 10,000 번, `default_rng(0)`, 95 % 다.
- 보조 양 (서술): block 의 끝 자리 오차 (px) 의 episode 평균의 차 e = e_PT-C − e_D-eq 와 같은 bootstrap 의 구간. 성공률보다 작은 차를 본다.

### 6.2 Marks per cell

| 칸 | "PT-C 가 높다" | "DINO-WM 이 높다" | "다르지 않다" |
|---|---|---|---|
| A (50 episode) | Δ ≥ 0.10 이고 구간의 아래 끝 > 0 | Δ ≤ −0.10 이고 위 끝 < 0 | \|Δ\| < 0.10 이고 구간이 −0.15 … +0.15 안 |
| B (30 episode) | Δ ≥ 0.20 이고 아래 끝 > 0 | Δ ≤ −0.20 이고 위 끝 < 0 | \|Δ\| < 0.10 이고 구간이 −0.20 … +0.20 안 |
| C (20 episode) | 표시를 내지 않는다. 값과 구간만 적는다 | | |

- 그 밖은 "가르지 못함" 이다.
- 상한과 하한의 붙임말: 두 행이 모두 0.90 이상이면 "두 행 모두 상한 근처", 두 행이 모두 2 episode 이하로 성공하면 "두 행 모두 닿지 못함" 을 붙인다. 뒤의 경우 그 칸의 표시는 "가르지 못함" 이고 보조 양을 읽는다.
- 문턱의 근거: 칸 A 에서 성공률 0.9 근처의 이항 표준오차가 0.04 다. 같은 episode 끼리의 차는 갈리는 episode 의 수가 정한다. 0.10 은 50 episode 가운데 다섯이 한쪽으로 갈린 크기다. 칸 B 는 episode 가 30 개라 0.20 (여섯) 으로 놓았다. 이 episode 수로는 0.20 보다 작은 차를 가르지 못한다 (한계 2).

### 6.3 Verdicts

| 판정 | 조건 |
|---|---|
| H-plan 참 | 칸 B 의 표시가 "PT-C 가 높다" |
| H-plan 거짓 | 칸 B 의 표시가 "DINO-WM 이 높다" 나 "다르지 않다" ("두 행 모두 닿지 못함" 이 붙지 않은 때) |
| H-clear 참 | 칸 A 나 칸 B 의 표시가 "PT-C 가 높다" 이고, 다른 칸의 표시가 "DINO-WM 이 높다" 가 아니다 |
| H-clear 거짓 | 두 칸의 표시가 모두 "다르지 않다" 나 "DINO-WM 이 높다" 다 |

- 그 밖은 가르지 못함이다. 칸 B 를 실행하지 않았으면 H-plan 은 "실행하지 않음" 이고 H-clear 는 칸 A 하나로 읽는다 (참: "PT-C 가 높다", 거짓: "다르지 않다" 나 "DINO-WM 이 높다").
- 사용자의 물음에 대한 문장은 H-clear 의 판정과 두 칸의 성공률, 구간을 함께 적는다. "명확한 개선" 은 H-clear 참일 때만 쓴다.

### 6.4 Gate on the baseline

- D-eq 의 칸 A 성공률이 0.50 에 못 미치면 판정 문장에 "기준 model 이 덜 학습됨 (공개 checkpoint 는 0.92)" 을 붙인다. 판정은 내되, Lab 이 학습량을 늘린 두 번째 판을 정한다.
- PT-C 가 "학습 발산" 이면 판정은 가르지 못함 (학습 발산) 이다.

### 6.5 Controls (서술, 판정에 쓰지 않는다)

- history 의 대조: D-eq 를 frame 한 장으로 계획한 칸 A 의 성공률. history 를 준 D-eq 와의 차를 적는다. 차가 0.10 이상이면 "history 가 기준을 바꾼다" 를 적는다.
- 참고 행: D-pub 의 기록된 값 (기본 설정 0.92, 목표 거리별 17/20, 4/20, 0/20). episode 와 history 가 달라 같은 표에 넣되 견주는 표시를 내지 않는다.
- open-loop 오차: 두 행과 D-pub 의 val 궤적 21 개에서 dataset 의 action 으로 낸 latent MSE (5, 25, 50, 75 step. `pusht_openloop_error.py` 의 식, 행마다 학습 때의 history). CPU 나 GPU 로 몇 분이다. planning 의 차가 예측의 차에서 왔는지를 읽는 데 쓴다.

## 7 Stages, cards, cost

| Stage | 하는 일 | 조건 |
|---|---|---|
| 0 | token cache 의 확인 (8절), bench (학습 500 step, planning 은 episode 둘) | 없다 |
| 1 | D-eq 와 PT-C 의 학습, open-loop 오차, 칸 A (두 행), history 의 대조 | Stage 0 통과 |
| 2 | 칸 B (두 행) | Stage 1 뒤. PT-C 가 발산했으면 하지 않는다 |
| 3 | 칸 C (두 행) | 칸 B 에서 어느 한 행이라도 3 episode 이상 성공했을 때만 |

- card 의 규칙: 두 행은 같은 card 에서 학습한다. 한 칸의 두 행은 같은 card 에서 평가한다. 칸이 다르면 card 가 달라도 된다 (칸 사이는 견주지 않는다).
- 권고하는 자리: 학습 둘은 GPU 0 (RTX 3090 Ti) 에서 차례로 (seed 1 사슬의 MD s1 이 끝난 뒤. MC-Q s1 과 MC-L s1 은 뒤로 미룬다는 Lab 의 안). 칸 A 의 두 행은 GPU 0, 칸 B 의 두 행은 PC arm 이 끝난 GPU 1 (RTX 3090). 두 card 가 겹쳐 비면 한 칸의 두 행을 한 card 에서 차례로 실행한다.
- 시간의 어림 (bench 전, 2절의 기록에서):

| 일 | 어림 | 근거 |
|---|---|---|
| PT-C 학습 | 4–8 시간 | cloth 의 PT-C 와 같은 step 수, token 의 수가 같다 |
| D-eq 학습 | 2–5 시간 | 42,054 step, token cache 라 encoder 를 지나지 않는다 |
| 칸 A, 행 하나 | 2–8 시간 | 공개 checkpoint 가 5.3 시간. 성공이 적으면 길어진다 |
| history 의 대조 | 2–8 시간 | 칸 A 와 같다 |
| 칸 B, 행 하나 | 5–15 시간 | 공개 checkpoint 는 20 쌍 × 6 회에 16.7 시간. 30 쌍 × 3 회라 그 0.75 배 |
| 칸 C, 행 하나 | 4–10 시간 | 20 쌍 × 2 회 |
| 합 (Stage 1–2) | 22–67 GPU 시간 | card 둘로 나누면 하루에서 이틀 |

- GPU memory 의 어림: PT-C 학습 8–14 GB (batch 8, 자기 출력 7 step), D-eq 학습 6–12 GB, planning 10–20 GB (rollout 을 150 개씩 끊는 지금 설정). 모두 24 GB 안으로 본다. Hardware 가 bench 에서 peak 을 내고, 20 GB 를 넘으면 planning 의 끊는 수를 줄인다 (결과는 바뀌지 않는다).
- 시간이 모자라면 줄이는 차례: history 의 대조, 칸 C, 칸 B 의 episode 수 (30 → 20, 그때 문턱은 0.25). 줄이면 판정 문장에 적는다. Lab 이 정한다.

## 8 Checks on the code

| Check | 통과 | 넘지 못하면 |
|---|---|---|
| V-cache | val 과 학습에서 고른 frame 64 장을 DINO-WM 의 transform 과 encoder 로 다시 낸 token 과 cache 의 상대 차가 1e-2 안 (float16) | cache 를 새로 낸다 |
| V-deq-loss | D-eq 의 새 trainer 가 낸 batch 하나의 loss 가 원래 `VWorldModel` 에 같은 frame 의 image 를 넣어 낸 predictor loss 와 상대 1e-3 안 (같은 weight) | code 를 고친다 |
| V-pub | 새 평가 file 로 D-pub 을 칸 A 의 처음 10 episode 에 frame 한 장으로 실행한 결과가 `plan.py` 로 같은 목표 file 을 실행한 결과와 episode 마다 같다 (성공 여부, 끝 상태) | code 를 고친다 |
| V-obj | 같은 frame 의 목표 latent (visual, proprio) 가 세 행에서 같다 (상대 1e-5) | code 를 고친다 |
| V-hist | PT-C 에 주는 frame 넷과 D-eq 에 주는 frame 셋이 5.1 의 간격이고, 다시 계획할 때 env 가 낸 frame 이다 (시험 episode 하나의 index 를 log 로 확인) | code 를 고친다 |
| V-ptc | PT-C 의 one step 과 rollout 이 학습 때의 함수와 같다 (같은 clip 에서 loss 의 예측과 planning 길의 예측이 상대 1e-4 안) | code 를 고친다 |

## 9 Videos

사용자의 지시 (2026-12-05) 대로 영상으로 만들고 Analyst 가 분석한다.

- 칸: GT 목표 (목표 상태의 frame, 멈춘 그림) | DINO-WM 의 plan (D-eq 가 고른 action 을 env 에서 실행한 frame) | PT-C 의 plan (같은 법). 같은 episode, 같은 시작 상태다. D-pub 의 영상은 episode 가 달라 넣지 않는다.
- episode: 칸 A 의 처음 12 개, 칸 B 의 처음 12 개, 칸 C 를 실행하면 처음 8 개. 목록은 평가 전에 정해진다 (목표 file 의 차례).
- env 의 frame 을 모두 쓴다 (예측을 그린 그림이 아닌 실제 env 의 frame 이다). 칸 224 px, 작은 label, `half_speed/`, `grid.mp4`, episode 마다 마지막 frame 의 PNG.
- Analyst 가 볼 것 (`results/lab/analysis/pusht_planning_ptc/video_analysis.md`, 서술):
  - block 이 목표 자세에 닿는가, agent 가 목표 자리에 닿는가.
  - 실패한 episode 에서 어디서 멈추는가: agent 만 목표 자리로 가고 block 은 남는 모습 (공개 checkpoint 의 알려진 실패) 이 두 행에 같이 나오는가.
  - 두 행이 갈리는 episode 에서 무엇이 다른가 (block 을 미는 방향, block 이 도는 방향, 멈추는 때).
  - 칸 B 에서 긴 계획의 첫 실행이 block 을 목표 쪽으로 옮기는가.

## 10 Predictions (Designer 와 LeHami, Analyst 가 기록한다)

| # | Quantity | 예상 |
|---|---|---|
| 1 | PT-C 의 학습이 발산하지 않는다 | 85 % |
| 2 | D-eq 의 칸 A 성공률이 0.50 이상 | 70 % (0.85 이상은 35 %) |
| 3 | PT-C 의 칸 A 성공률이 0.50 이상 | 50 % |
| 4 | 칸 A 의 표시가 "PT-C 가 높다" | 15 % ("DINO-WM 이 높다" 40 %) |
| 5 | H-plan 참 | LeHami 35 %, Designer 15 % |
| 6 | 칸 B 에 "두 행 모두 닿지 못함" 이 붙는다 | 45 % |
| 7 | 50 step 의 open-loop latent MSE 가 PT-C 쪽이 D-eq 보다 작다 | 55 % |
| 8 | H-clear 참 | 15 % |

- Designer 의 근거: PT-C 는 cloth 에서 자기 출력으로 학습해 rollout 의 크기를 덜 잃었고 one step 은 DINO-WM 보다 나빴다. 칸 A 의 CEM 은 5 step rollout 을 쓴다. lr 5e-5 의 61,170 step 이 새 data 에서 모자랄 수 있다. 칸 B 는 공개 checkpoint 도 4/20 이었다.

## 11 Limits

1. 이 결과는 학습 분포 안의 planning 에만 답한다. cloth 의 크기와 PhyWorld 의 속도에서 본 범위 밖의 당김에는 답하지 않는다.
2. episode 가 적다. val 궤적이 21 개이고 칸 B 는 30 쌍이다. 0.20 보다 작은 성공률의 차는 가르지 못한다. 보조 양 (block 의 끝 오차) 이 더 작은 차를 본다.
3. 두 행 모두 공개 checkpoint 의 3 분의 1 의 frame 으로 학습한다. 결과는 이 학습량에서의 견줌이다. 더 긴 학습에서 차례가 바뀔 수 있다.
4. D-eq 는 공개 recipe 와 세 곳이 다르다 (token cache 와 시작점, 고정한 proprio encoder, decoder 없음). 공개 checkpoint 와의 차에는 학습량과 이 셋이 함께 있다.
5. PT-C 와 DINO-WM 의 recipe 는 여러 곳이 다르다 (자기 출력 7 step 의 loss, p 입력, batch, dropout, lr 과 그 schedule, history 의 수). 이 설계는 그 묶음을 견주고 어느 것의 몫인지는 가르지 않는다. PT-C recipe split 의 결과 (`../20261202_ptc_recipe_split`) 와 함께 읽는다.
6. 두 행은 계획할 때 받는 실제 frame 의 수가 다르다 (넷과 셋). 행마다 학습 때의 수를 줬다. frame 한 장의 대조는 D-eq 에만 있다.
7. 먼 목표의 칸은 공개된 평가 방식이 아닌 연구실이 정한 방식이다 (horizon 을 목표 거리와 같게, 반복 수를 줄임).
8. seed 하나다. 학습 seed 와 planner seed 모두 하나다.
9. 성공률은 비용 함수와 planner 에도 달려 있다. model 이 나아도 비용 함수가 막는 칸에서는 차가 나지 않는다 (2절).

## 12 Requests

- Coder: token cache 로 학습하는 D-eq 의 trainer (새 file), PushT 의 PT-C (cloth 의 PT-C code 를 부르는 새 file), history 를 주는 planning 의 평가 file, 목표 file 을 만드는 code, 영상, report (성공률, Δ, bootstrap, 표시, 보조 양), 8절의 시험. 통과한 file 과 `plan.py` 는 고치지 않는다. 값 전에 알릴 것: LC6-patch stage 3 의 batch, token cache 의 꼴 (5 frame 간격의 시작, transform), 공개 설정의 dropout, `plan.py` 가 여러 frame 의 history 를 받는 길.
- Engineer: 기준, code 의 V, 값의 V. Hardware: bench (시간과 GPU memory 의 peak), 실행, card 의 기록.
- Analyst: 예측의 기록, 봉인 script (값 전), 봉인된 읽기, 영상 분석.
- LeHami: `plan.py` 와 PushT 의 code, data 의 자리를 Coder 에게 알린다.
- Designer: 값 전의 물음에 절로 답하고, V 와 봉인 뒤에 `result.md` 를 쓴다.

## 13 Part B: training on a cut range and planning outside it (2026-12-06T12:47:27 UTC, 사용자의 지시, Lab 의 부탁, 값 전)

- 사용자의 말 (LeHami 세션, 2026-12-06): (사용자 요청) Lab 이 같은 설계 안에 둘째 부분으로 쓰도록 맡겼다. 1–12절이 Part A (모든 data, 범위 안의 planning) 이고 이 절이 Part B 다. Part A 의 규칙은 바뀌지 않는다.
- 이 절을 쓸 때 새 model 의 값은 없다. Designer 가 더 읽은 것은 학습 data 의 상태 file (block 의 자리와 각도, action 의 크기의 분포) 이다.
- 연구실의 원칙대로 축에 맞춘 장치를 model 에 넣지 않는다. Part A 와 같은 두 model 을 data 만 잘라 학습한다.

### 13.1 Question

- 물음: 학습 data 에서 한 범위를 빼고 학습하면, 빠진 범위의 planning 에서 PT-C 가 DINO-WM 보다 성공률이 높은가. 그 차가 범위 안의 차보다 큰가.
- H-plan-ood (LeHami 가 값 전에 세운 가설, 짐작 30 %): 범위 밖에서 PT-C 의 성공률이 DINO-WM 보다 높고, 그 차가 범위 안의 차보다 크다.

### 13.2 The axis: where the block is (block 중심의 x)

고른 축은 block 중심의 x 좌표다 (화면은 512 × 512 px). 학습에는 block 이 왼쪽에 있는 구간만 쓰고, 범위 밖 episode 는 block 이 오른쪽에 있는 구간이다.

| 범위 | 조건 | 학습 clip 가운데 몫 (Designer 가 궤적의 10 분의 1 로 센 값) |
|---|---|---|
| 범위 안 | clip 의 raw frame 51 장 모두에서 block 의 x < 280 | 59.5 % (clip 약 17 만 개) |
| 사이 | 280 ≤ x ≤ 300 인 frame 이 있는 구간. 학습에도 평가에도 쓰지 않는다 | – |
| 범위 밖 | 구간의 모든 frame 에서 block 의 x > 300 | 11.7 % (clip 약 3.4 만 개) |

- 고른 까닭:
  - data 를 거르기만 하면 된다. 상태 file 에 block 의 자리가 있다.
  - 범위 밖 episode 가 많다. 빠진 구간이 평가의 재료가 된다 (clip 3 만 개 이상).
  - 범위에 끝이 있다. 범위 밖은 본 범위의 바깥쪽이고 (본 값들 사이가 아니다), cloth 의 크기와 PhyWorld 의 속도에서 본 물음과 같은 꼴이다.
  - planner 가 바뀌지 않는다. action 의 분포와 정규화가 범위 안과 밖에서 같다.
- 고르지 않은 후보:
  - block 의 각도: 주기가 있는 축이라 뺀 구간이 본 각도 사이에 놓인다. data 의 각도가 두 곳 (0–90 도, 270–360 도) 에 몰려 있어 자르는 자리를 정하기 어렵다.
  - action 의 크기: CEM 이 action 을 스스로 뽑는다. 범위 안 episode 에서도 model 은 큰 action 을 받는다. 범위 밖의 뜻을 episode 로 정할 수 없다.
  - 목표까지의 거리: data 를 자르는 축이 못 된다 (planner 의 설정이다). Part A 의 칸 B, C 가 본다.
- model 이 범위 밖에서 만나는 것: 오른쪽 patch 자리에 block 의 token 이 놓인 frame 이다. 학습에서 그 자리에는 block 이 없었다. 두 predictor 모두 자리 embedding 을 학습하는 ViT 다.

### 13.3 Data and episodes

- 뺀 궤적: 학습 궤적 18,685 개에서 400 개를 seed 99 로 골라 두 model 의 학습에서 뺀다 (평가의 재료).
- 학습 목록: 남은 궤적의 clip (raw 51 장, 시작은 5 의 배수) 가운데 범위 안 조건을 맞는 것. PT-C 는 이 clip 을 쓴다. DINO-WM 의 window (4 장) 는 이 clip 안에 놓인 것만 쓴다. 두 model 이 같은 frame 을 본다.
- token 의 표준화 통계와 action 의 정규화는 이 학습 목록에서 낸다.
- 평가 episode: 궤적 하나에서 하나. 시작 index 는 15 이상, 목표는 25 env step 뒤.
  - 범위 안 칸 (I): 뺀 궤적 400 개에서, history 의 첫 frame 부터 목표까지 모든 frame 이 범위 안 조건을 맞는 구간. 100 개.
  - 범위 밖 칸 (O): 같은 구간이 범위 밖 조건을 맞는 것. 100 개. 뺀 궤적에서 먼저 뽑고, 모자라면 다른 궤적의 범위 밖 구간에서 뽑는다 (그 구간의 frame 은 학습 목록에 없다).
  - 뽑는 법은 seed 99, 목록을 file 로 저장하고 sha256 을 적는다. episode 마다 시작과 목표의 block x 를 함께 적는다.
- val 궤적 21 개는 Part B 에 쓰지 않는다.

### 13.4 Rows and training

| 행 | model | 학습 data | 쓰임 |
|---|---|---|---|
| D-cut | DINO-WM (3절의 D-eq 와 같은 recipe) | 13.3 의 학습 목록 | 판정의 기준 |
| PT-C-cut | PT-C (4절과 같은 recipe) | 같다 | 판정의 대상 |
| D-pub | 공개 checkpoint | 모든 data | 참고 행. 판정에 쓰지 않는다 |

- step 수와 batch 는 Part A 와 같다 (PT-C 61,170 step × clip 8 개, DINO-WM 42,054 step × window 32 개. 본 frame 의 수가 같다).
- 공개 checkpoint 는 모든 data 로 학습했으므로 기준이 못 된다 (Lab). 참고 행으로는 쓴다: 같은 두 칸에서 D-pub 의 성공률을 내면 범위 밖의 구역이 그 자체로 더 어려운지가 보인다 (13.6 의 V-region).
- proprio encoder 는 Part A 와 같이 공개 checkpoint 의 것을 고정해 쓴다. agent 의 자리와 속도의 선형 embedding 이고 block 의 자리는 들어가지 않는다 (한계 B4).

### 13.5 Planning protocol

- planner 는 Part A 의 칸 A 와 같다 (MPC-CEM, horizon 5, 한 번에 action 5, 비용 alpha 1, seed 99, history 는 행마다 학습 때의 수).
- MPC 반복은 4 회까지 (env 100 step), 성공하면 멈춘다. Part A 의 10 회보다 줄였다. episode 를 100 개로 늘리는 값이다. 반복마다의 성공 수를 저장한다.
- 계획을 실행하는 동안 block 이 다른 범위로 넘어갈 수 있다. 막지 않는다. episode 마다 block x 의 가장 작은 값과 큰 값을 저장한다.

### 13.6 Verdict rules (seed 하나, 예비)

- s_X(I), s_X(O): 칸마다의 성공률. Δ_I = s_PT-C-cut(I) − s_D-cut(I), Δ_O 도 같다. DD = Δ_O − Δ_I.
- 구간: episode 가 궤적마다 하나라 episode 단위의 bootstrap 을 쓴다. 칸 안에서는 같은 episode 의 두 행을 함께 뽑고, DD 는 두 칸을 따로 뽑아 낸다. 10,000 번, 양마다 `default_rng(0)` 을 새로 열고, 95 % 다.

| 양 | 표시 | 조건 |
|---|---|---|
| Δ_I, Δ_O (칸마다) | PT-C 가 높다 | Δ ≥ 0.10 이고 아래 끝 > 0 |
| | DINO-WM 이 높다 | Δ ≤ −0.10 이고 위 끝 < 0 |
| | 다르지 않다 | \|Δ\| < 0.05 이고 구간이 −0.10 … +0.10 안 |
| DD | 범위 밖의 차가 더 크다 | DD ≥ 0.10 이고 아래 끝 > 0 |
| | 더 크지 않다 | DD ≤ 0.05 이고 위 끝 < 0.15 |

- 그 밖은 "가르지 못함" 이다.
- 이 episode 수에서 DD 의 구간은 반폭이 0.15–0.20 쯤으로 어림된다. DD 가 0.2 쯤보다 작으면 "더 크다" 에 닿기 어렵다 (한계 B2).

| 판정 | 조건 |
|---|---|
| H-plan-ood 참 | Δ_O 의 표시가 "PT-C 가 높다" 이고 DD 의 표시가 "범위 밖의 차가 더 크다" |
| H-plan-ood 거짓 | Δ_O 의 표시가 "DINO-WM 이 높다" 나 "다르지 않다". 또는 Δ_O 가 "PT-C 가 높다" 인데 DD 가 "더 크지 않다" (이때 "PT-C 가 높지만 범위 밖에서 더 높지는 않다" 를 적는다) |

- 그 밖은 가르지 못함이다.
- 사용자의 물음 ("OoD 에서 명확한 개선") 의 문장: Δ_O 의 표시가 "PT-C 가 높다" 일 때만 "범위 밖에서 PT-C 가 높다" 를 쓰고, 성공률 넷과 Δ_I, Δ_O, DD 를 구간과 함께 적는다.
- 붙임말과 조건:
  - 기준의 gate: s_D-cut(I) 가 0.50 에 못 미치면 "기준 model 이 덜 학습됨" 을 붙인다 (6.4 와 같다).
  - 하한: 범위 밖 칸에서 두 행이 모두 5 episode 이하로 성공하면 "두 행 모두 닿지 못함" 이고 Δ_O 와 DD 의 표시는 가르지 못함이다. 보조 양 (block 의 끝 자리 오차의 차와 구간) 을 읽는다.
  - V-region: D-pub 의 범위 밖 칸 성공률이 0.50 에 못 미치면 "범위 밖의 구역이 모든 data 로 학습한 model 에게도 어렵다" 를 붙인다. 그때 범위 밖의 낮은 성공률을 학습 범위의 탓으로 읽지 않는다.
  - 범위 밖이 맞는지: 두 행의 s(O) 와 s(I) 를 나란히 적고, 행마다 s(I) − s(O) 를 적는다. 두 행 모두 이 차가 0.10 보다 작으면 "data 를 잘라도 성공률이 내려가지 않았다" 를 붙인다. 그때 이 축은 범위 밖의 시험이 못 됐다는 뜻이고 H-plan-ood 는 가르지 못함이다.
- 서술로 함께 적는 양:
  - 범위 밖 episode 를 시작 x 의 중앙값으로 둘로 나눈 성공률 (범위의 끝에서 가까운 쪽과 먼 쪽).
  - open-loop latent MSE (5 step, 25 step) 를 뺀 궤적의 범위 안 clip 과 범위 밖 clip 에서 행마다 낸 값 (6.5 와 같은 식). 범위 밖에서 예측이 얼마나 나빠지는지를 planning 과 따로 본다.

### 13.7 Checks added for Part B

| Check | 통과 |
|---|---|
| V-cut | 학습 목록의 모든 clip 에서 block 의 x 가 280 아래다 (상태 file 로 다시 센다). 뺀 궤적 400 개의 frame 이 학습 목록에 없다. 범위 밖 episode 의 구간이 학습 목록의 어느 clip 과도 겹치지 않는다 |
| V-same-data | 두 행의 학습이 본 frame 의 집합이 같다 (clip 목록의 sha256, window 가 그 clip 안에 있는지) |
| V-episodes | episode 가 궤적마다 하나이고, 칸마다 조건 (I: 모든 frame x < 280, O: 모든 frame x > 300) 을 맞는다 |

- 8절의 검사는 Part B 의 code 에도 쓴다.

### 13.8 Cost, cards, order

| 부분 | 학습 수 | 학습 시간 (어림) | 평가 | 평가 시간 (어림) | 합 (GPU 시간) |
|---|---|---|---|---|---|
| Part A | 둘 (D-eq, PT-C) | 6–13 | 칸 A 두 행, history 의 대조, 칸 B 두 행 (Stage 3 는 따로) | 16–54 | 22–67 |
| Part B | 둘 (D-cut, PT-C-cut) | 6–13 | 두 칸 × 두 행 (episode 100 개, 반복 4 회까지), D-pub 의 두 칸 | 10–36 | 16–49 |

- 평가 시간의 근거: 공개 checkpoint 의 기록에서 episode 하나의 MPC 반복 한 번이 약 62 초다 (horizon 5). 100 episode × 4 회가 다 실행되면 6.9 시간이고, 성공해서 멈추는 episode 가 많으면 2 시간 안쪽이다.
- GPU memory 는 Part A 와 같다 (모두 24 GB 안으로 어림, Hardware 가 bench 로 확인).
- card 의 규칙은 7절과 같다: 견주는 두 행은 같은 card 에서 학습하고, 한 칸의 두 행은 같은 card 에서 평가한다. DD 는 두 칸의 값을 함께 쓰므로 Part B 의 네 평가 (두 칸 × 두 행) 는 한 card 에서 한다. D-pub 의 참고 평가는 다른 card 여도 된다.
- 차례의 안 (Lab 이 정한다):

| 안 | 차례 | 좋은 점 | 치르는 값 |
|---|---|---|---|
| 1 (B 먼저, Designer 의 권고) | GPU 0: D-cut 학습, PT-C-cut 학습, 네 평가. GPU 1 (PC arm 뒤): D-pub 의 두 칸, 그 뒤 Part A 의 학습 | 사용자가 강조한 OoD 의 답이 먼저 나온다. Part B 의 범위 안 칸이 범위 안 planning 의 견줌도 준다 (자른 data 에서) | 논문의 기본 설정 (val 50 episode) 과 먼 목표의 답이 뒤로 간다 |
| 2 (A 먼저) | 7절의 차례 뒤에 Part B | 공개 checkpoint 의 0.92 와 같은 설정의 값이 먼저 나온다 | OoD 의 답이 하루에서 이틀 뒤로 간다 |
| 3 (학습 넷을 먼저) | GPU 0 에서 학습 넷을 차례로 (12–26 시간), GPU 1 에서 끝난 model 부터 평가 | card 둘이 쉬지 않는다 | 한 칸의 두 행을 같은 card 에서 평가하려면 GPU 1 에 평가가 몰린다 |

- 안 1 에서 Part A 를 줄일 수 있다: Part B 가 끝난 뒤 Part A 는 칸 A (기본 설정) 와 칸 B (먼 목표) 가운데 Lab 이 고른 것만 한다.

### 13.9 Videos

9절의 법을 쓴다. 칸: GT 목표 | DINO-WM (D-cut) 의 plan | PT-C-cut 의 plan. 같은 episode 다.

- episode: 범위 안 칸의 처음 8 개, 범위 밖 칸의 처음 16 개 (시작 x 가 작은 쪽 8, 큰 쪽 8).
- Analyst 가 더 볼 것 (`results/lab/analysis/pusht_planning_ptc/video_analysis_b.md`):
  - 범위 밖 episode 에서 agent 가 block 에 닿는가, block 을 목표 쪽으로 미는가, 엉뚱한 쪽으로 미는가.
  - 범위 밖에서 두 행의 실패가 같은 모습인가 (예: agent 만 목표 자리로 감, block 을 왼쪽으로 끌고 감).
  - block 이 범위의 끝 (x 280–300) 을 넘어 왼쪽으로 들어온 뒤에는 계획이 맞아지는가.

### 13.10 Predictions (Designer 와 LeHami, Analyst 가 기록한다)

| # | Quantity | 예상 |
|---|---|---|
| B1 | s_D-cut(I) 가 0.50 이상 | 65 % |
| B2 | 두 행 모두 s(I) − s(O) 가 0.10 이상 (data 를 자른 값이 보인다) | 75 % |
| B3 | Δ_O 의 표시가 "PT-C 가 높다" | 15 % |
| B4 | H-plan-ood 참 | LeHami 30 %, Designer 8 % |
| B5 | 범위 밖 칸에 "두 행 모두 닿지 못함" 이 붙는다 | 25 % |
| B6 | D-pub 의 범위 밖 칸 성공률이 0.50 이상 | 80 % |

- Designer 의 근거: 두 predictor 모두 자리 embedding 을 학습하는 ViT 이고, 보지 못한 자리의 block 을 옮기는 데 PT-C 의 꼴 (p 입력, 자기 출력의 loss) 이 도울 까닭을 찾지 못했다. cloth 와 PhyWorld 에서 PT-C 는 범위 밖의 당김을 없애지 못했다.

### 13.11 Limits added for Part B

- B1. 축 하나 (block 의 x), 자르는 자리 하나 (280) 다. 다른 축과 다른 자리에서는 답이 다를 수 있다.
- B2. 칸마다 episode 100 개로는 DD 가 0.2 쯤보다 작을 때 가르지 못한다.
- B3. 범위 밖은 "block 이 본 적 없는 자리에 있다" 는 뜻이다. cloth 의 크기나 PhyWorld 의 속도처럼 물리량이 범위 밖인 경우와 같지 않다. 이 결과를 그 물음의 답으로 옮기지 않는다.
- B4. 고정한 DINOv2 와 공개 checkpoint 의 proprio encoder 는 모든 data 를 본 부분이다. predictor 만 자른 data 로 학습한다.
- B5. MPC 반복을 4 회로 줄였다. 논문의 설정 (10 회) 과 다르다. Part A 와 Part B 의 성공률을 나란히 견주지 않는다.
- B6. Part A 의 한계 3–6, 8, 9 는 Part B 에도 같다.

### 13.12 Requests added for Part B

- Coder: 학습 목록을 거르는 code 와 뺀 궤적의 목록, episode 목록을 뽑는 code, 13.7 의 시험, report 에 Part B 의 양 (Δ_I, Δ_O, DD, 표시, 붙임말, 서술의 양). Part A 의 trainer 와 평가 file 을 목록만 바꿔 쓴다. 값 전에 알릴 것: 13.2 의 몫을 모든 궤적으로 다시 센 값, 범위 밖 episode 100 개가 궤적마다 하나로 나오는지.
- Engineer, Hardware, Analyst, LeHami, Designer: 12절과 같다. Analyst 는 예측 B1–B6 을 기록한다.

## 14 Part B is withdrawn (2026-12-06T12:49:00 UTC, 사용자의 고침, Lab 의 알림, code 와 값 전)

- 13절 (Part B: block 의 x 로 PushT 의 학습 data 를 자르는 시험) 은 실행하지 않는다. 사용자의 말을 잘못 읽고 쓴 절이다. 사용자가 고쳐 말했다: (사용자 요청) 사용자가 뜻한 것은 cloth 에서 학습에 쓰는 크기의 종류를 줄이는 시험이고, 그 설계는 따로 쓴다 (`../20261206_cloth_mid4_ptc`).
- 이 설계에 남는 것은 Part A (1–12절: 모든 data, 범위 안의 planning 성공률) 다. H-plan-ood 와 예측 B1–B6 은 기록하지 않는다. 13절의 code 는 쓰지 않는다.
- 13절의 글은 지우지 않고 남긴다 (설계의 기록). 13.8 의 표 가운데 Part A 의 줄 (학습 둘, 22–67 GPU 시간) 은 7절과 같은 값이다.

## 15 Answers before the values: clip length, cache, public settings, history, four choices (2026-12-06T12:58:54 UTC, Coder 의 알림, code 와 값 전)

Coder 가 code 를 쓰기 전에 사실 넷과 고를 곳을 알렸다. 6절의 판정과 문턱은 바뀌지 않는다. 3절의 학습량 표와 4절의 clip 은 이 절로 바뀐다.

### 15.1 Clip length (3절과 4절의 고침)

- 사실: cloth 의 PT-C (LC6-patch stage 3, seed 0) 는 batch 8, clip 13 (model frame 13 장, raw 61 장) 이다. 자기 출력은 7 step (frame 4–10) 이고, frame 11 과 12 는 frame 9 와 10 의 p 의 참조에 쓰인다. 3절과 4절이 적은 "clip 11 장 (raw 51 장)" 으로는 자기 출력 7 step 이 나오지 않는다. Designer 가 잘못 적었다.
- 정함: clip 은 13 장이다 (cloth 와 같다). 본 frame 은 13 장을 모두 센다 (loss 에 쓰인 frame 이다).

| 양 | PT-C | D-eq |
|---|---|---|
| optimizer step | 61,170 | 49,701 |
| batch | clip 8 개 (clip 하나는 13 장) | window 32 개 (4 장) |
| 본 frame | 6,361,680 | 6,361,728 |
| 예측한 frame | 3,425,520 | 4,771,296 |

- D-eq 의 step 수는 3절의 식에서 11 을 13 으로 바꾼 값이다 (6,361,680 ÷ 128 을 올림). 공개 checkpoint 는 이 양의 약 2.5 배를 봤다 (3절의 "세 배" 는 이 값으로 읽는다).
- 궤적: clip 13 은 raw 61 장이 필요하다. 학습 궤적 18,685 개 가운데 61 장보다 짧은 303 개는 두 행 모두 쓰지 않는다. PT-C 의 clip 과 D-eq 의 window 는 남은 18,382 개에서, 시작이 5 의 배수인 것을 쓴다.
- planning 에서 PT-C 가 받는 실제 frame 은 넷으로 바뀌지 않는다 (anchor 0–3).

### 15.2 Facts taken as reported

- token cache: 궤적마다 raw 0, 5, 10, … 의 frame. mp4 의 frame 을 dataset 의 transform 과 model 의 encoder transform 으로 지나 DINOv2 vits14 의 patch token 을 float16 으로 저장했다. proprio 는 cache 에 없어 dataset 의 정규화한 proprio 를 같은 raw frame 에서 읽는다.
- 공개 설정: predictor 의 dropout 0.1, emb_dropout 0. AdamW lr 5e-4, wd 0.01, schedule 없음. D-eq 는 이 값을 쓴다. proprio encoder 를 고정하므로 encoder 쪽 optimizer 에는 action encoder 만 넣는다.
- `plan.py`, `cem.py`, `mpc.py` 로는 여러 frame 의 history 를 줄 수 없다 (CEM 이 action 을 horizon 만큼만 뽑고, 다시 계획할 때 마지막 frame 하나만 넘긴다).

### 15.3 The planning loop

- 새 file 이 MPC-CEM 의 loop 를 같은 차례로 다시 쓴다 (Coder 의 안): opt step 마다, episode 마다 CPU 의 `torch.randn` 을 부르고, `eval_every` 1 의 env 확인으로 일찍 멈추고, 성공한 episode 는 건너뛰고, 남은 action 으로 다음 CEM 을 시작하며 성공한 episode 의 action 은 0 으로 놓는다.
- history 를 넘기는 법: D-eq 에는 history frame 사이에 실제로 쓰인 action 둘을 계획한 action 앞에 붙인다 (episode 의 시작에서는 dataset 의 action, 다시 계획할 때는 실행한 action). PT-C 는 history 의 action 이 필요 없다.
- V-pub 을 보는 법: 두 쪽 (plan.py 를 감싼 file 과 새 file) 모두 planning 에 들어가기 앞에 `utils.seed(99)` 를 다시 부른다. plan.py 는 고치지 않는다. 받는다. V-pub 의 조건 (frame 한 장으로 실행한 D-pub 의 처음 10 episode 가 episode 마다 같음) 은 바뀌지 않는다.

### 15.4 Four choices

| # | 고를 곳 | 정함 |
|---|---|---|
| a | PT-C 의 예측은 token 마다 proprio 10 차원을 갖는다 (196 벌) | planning 에 넘기는 proprio 는 196 token 의 평균이다 (Coder 의 안) |
| b | episode 시작 앞의 history frame 의 그림 | env 가 그린 그림을 쓴다: val 의 상태를 env 에 놓고 그린다. 시작 frame 과 다시 계획할 때의 frame 이 env 가 그린 그림이라, history 를 mp4 의 frame 으로 주면 그림의 출처가 frame 사이에서 달라지고 그 차가 PT-C 의 p (frame 사이의 차) 에 섞인다. proprio 와 action 은 dataset 의 값이다 |
| c | PT-C 의 action embedding | Conv1d (10 → 10). cloth 의 PT-C 와 같은 법이다 |
| d | PT-C 의 token 과 proprio 의 표준화 통계 | 쓰는 학습 궤적 (15.1 의 18,382 개) 의 cache frame 에서 낸다 |

- b 의 확인을 V-hist 에 더한다: val 의 상태를 env 에 놓고 그린 시작 frame 이 목표 file 의 시작 frame 과 같다 (pixel 까지, 또는 가장 큰 차를 적는다).
- 한계에 더한다 (11절): 10. 두 행 모두 mp4 의 frame 으로 학습하고 env 가 그린 frame 으로 계획한다 (공개 checkpoint 의 평가와 같은 조건이다). 11. 새 planning loop 는 plan.py 의 loop 를 새 file 에 다시 썼다. 두 loop 가 같은지는 V-pub 이 본다.

## 16 Answers before the values: H-clear with a floor in cell B, what counts as success, empty bootstrap draws (2026-12-06T13:01:52 UTC, Engineer 의 물음 셋, code 와 값 전)

6절의 문턱은 바뀌지 않는다.

1. 칸 B 에 "두 행 모두 닿지 못함" 이 붙은 때의 H-clear: 칸 A 하나로 읽는다 (칸 B 를 실행하지 않은 때와 같은 조건: 참은 "PT-C 가 높다", 거짓은 "다르지 않다" 나 "DINO-WM 이 높다"). 판정 문장에 "칸 B 는 두 행 모두 닿지 못함" 을 붙인다. 두 행이 모두 실패한 칸은 두 행의 차에 대해 말하는 것이 없으므로 판정을 막지 않는다. H-plan 은 그때 가르지 못함이다 (6.3).
2. 성공의 뜻: `plan.py` 의 규칙이다. MPC 반복과 CEM 의 env 확인 가운데 한 번이라도 성공으로 판정되면 그 episode 는 성공이고 그 뒤로는 건너뛴다. 마지막 상태로 다시 보지 않는다. 공개 checkpoint 의 0.92 가 이 규칙의 값이다. 칸 A, B, C 가 같다. 보조 양 (block 의 끝 오차) 은 episode 가 멈춘 때의 상태로 낸다.
3. 궤적 bootstrap 에서 episode 가 하나도 없는 뽑기: 버리고 다음 뽑기로 바꾼다. 쓸 수 있는 뽑기가 10,000 개가 될 때까지 뽑고, 버린 수를 적는다. 그 칸에 episode 가 없는 궤적이 뽑히면 그 궤적의 기여는 비어 있다 (Engineer 가 읽은 것과 같다).

## 17 Answers before the values: prediction 7 and predictions under an undecided verdict (2026-12-06T14:36:56 UTC, Analyst 의 알림, code 와 값 전)

Analyst 가 봉인 script (`results/lab/analysis/pusht_planning_ptc/pp_analyst_read.py`) 를 값 전에 쓰며 고른 곳 둘을 알렸다. 6절의 문턱과 판정의 조건은 바뀌지 않는다.

1. 예측 7 (50 step 의 open-loop latent MSE 가 PT-C 쪽이 D-eq 보다 작다) 에 쓰는 양:
   - visual 의 latent MSE 로 읽는다 (model step 10, env 50 step). 6.5 가 가리킨 `pusht_openloop_error.py` 의 값이 visual 의 MSE 이고, 2절에 적은 공개 checkpoint 의 값 (50 step 0.33) 도 그 양이다. 같은 양이어야 참고 행과 나란히 놓을 수 있다.
   - Analyst 가 고른 visual + proprio 의 합 (planning 비용의 꼴) 과 proprio 하나의 값은 옆에 함께 적는다. 두 양의 답이 다르면 그 사실을 적는다.
   - Analyst 의 안과 다른 곳은 예측을 읽는 양 하나다.
2. 판정이 가르지 못함일 때의 예측:
   - H-plan 이 값이 있는데 가르지 못함이면 (예: 칸 B 가 "두 행 모두 닿지 못함") 예측 5 는 틀림으로 적고 옆에 "가르지 못함" 을 붙인다. 참이 나오지 않았기 때문이다. Analyst 의 안을 받는다.
   - 예측 8 (H-clear 참) 도 같은 법이다.
   - 칸 B 를 실행하지 않았거나 PT-C 가 학습 발산이면 예측 5 는 읽지 못함이다. 학습 발산이면 3, 4, 7, 8 도 읽지 못함이고 1 은 틀림이다.

## 18 Planning moves to the RTX 3060 of the remote hosts (2026-12-07T04:32:45 UTC, 사용자의 말과 Lab 의 결정, planning 의 값 전)

사용자가 (사용자 요청) 라고 했고 (Lab 의 알림, 2026-12-07), Lab 이 PushT 의 planning 을 remote host 의 RTX 3060 에서 처음부터 다시 하기로 정했다. 학습은 바뀌지 않는다. 6절의 판정, 문턱, 예측은 바뀌지 않는다. 7절의 card 자리 (칸 A 는 GPU 0, 칸 B 는 GPU 1) 는 이 절로 바뀐다. Designer 는 이 머신의 planning 출력을 열지 않았다.

### 18.1 Cards

- planning 의 card 는 모든 칸, 모든 행 (D-eq, PT-C, frame 한 장의 D-eq) 이 RTX 3060 하나의 종류다. 7절의 "한 칸의 두 행은 같은 card" 는 "같은 card 종류" 로 읽는다.
- 쓰는 code 와 weight 는 Engineer 가 통과시킨 file 과 같은 sha 다 (학습 sums d3f6b0b6, 평가 sums 1b98c5be, D-eq weights_step49701 94c05620, PT-C 의 61,170 step). torch 판은 이 머신과 같은 2.3.0+cu121 이어야 한다. 다르면 시작하지 않고 Lab 에 알린다.
- rollout 을 끊는 수 (지금 150) 는 모든 host, 모든 행이 같은 값을 쓴다. 12 GB 에 들지 않으면 Hardware 가 bench 로 한 값을 정해 모든 행에 쓰고 기록한다.

### 18.2 Iteration 0 on this machine is not used

- 이 머신에서 실행한 planning (칸 A 는 GPU 0, 칸 B 는 GPU 1, MPC 반복 0) 의 출력은 판정에도 서술에도 쓰지 않는다. file 은 지우지 않고 남긴다. 새 planning 은 다른 출력 folder 에 쓰고, report 는 그 folder 만 읽는다.
- 까닭: 한 칸의 성공률은 그 칸의 모든 episode 를 같은 card 종류에서 처음부터 끝까지 실행한 값이어야 한다. 반복 0 의 결과에 새 반복을 붙여 쓰면 한 episode 의 앞과 뒤가 다른 card 에서 계획된다.
- 이 머신의 출력을 연 session 이 있으면 Analyst 의 봉인 판독 note 의 "먼저 안 것" 에 적는다.

### 18.3 Order and what is cut

- 7절의 Stage 의 차례 (칸 A 와 history 의 대조, 칸 B, 칸 B 에서 한 행이라도 3 episode 이상 성공했을 때만 칸 C) 와 시간이 모자랄 때 줄이는 차례 (history 의 대조, 칸 C, 칸 B 의 episode 30 → 20 에 문턱 0.25) 는 바뀌지 않는다. 줄이는 것은 Lab 이 정하고 판정 문장에 적는다.

### 18.4 Rows on different hosts

- 행을 host 에 나누어 실행한다 (어느 행을 어느 host 에 둘지는 Hardware 가 정해 기록한다). 같은 칸의 두 행이 다른 host 에서 실행되면 아래 V-host 를 먼저 본다.
- V-host: planning 을 시작하기 전에 쓰는 host 마다 (1) V-pub 의 처음 10 episode (D-pub, frame 한 장) 를 실행해 host 사이에 episode 마다 성공 여부가 같고 끝 상태의 가장 큰 차를 적는다. (2) V-ptc 를 다시 본다 (허용 1e-4). (3) driver, torch, CUDA 의 판을 적는다.
- V-host 의 (1) 에서 성공 여부가 하나라도 다르면 행을 host 에 나누지 않는다. 그 칸의 두 행 (칸 A 는 history 의 대조까지 셋) 을 한 host 에서 차례로 실행하고, 칸 사이만 host 를 나눈다.
- host 의 사고로 끝나지 못한 칸은 같은 host 에서 그 칸의 그 행을 처음부터 다시 한다. 멈춘 자리에서 다시 시작하지 않는다.

### 18.5 Does the card difference between training and planning touch the verdict?

- 두 행 모두 이 머신의 RTX 3090 (GPU 1) 에서 학습했고 두 행 모두 RTX 3060 에서 계획한다. 판정의 양 Δ 는 같은 칸, 같은 episode, 같은 card 종류의 두 행의 차다. 학습 card 와 planning card 가 다른 것은 두 행에 같게 있고 한 행에만 있는 몫이 없다. 이 때문에 판정의 규칙과 문턱을 바꾸지 않는다.
- 닿는 곳은 숫자의 반올림이다. card 가 바뀌면 rollout 의 마지막 자리가 바뀌고, CEM 이 고르는 action 이 episode 에 따라 달라져 성공 여부가 바뀔 수 있다. 이 흔들림은 같은 card 종류의 planning seed 를 바꿀 때의 흔들림과 같은 종류이고 6.2 의 문턱 (칸 A 0.10, 칸 B 0.20) 이 다루는 몫이다.
- 한계에 더한다 (11절): 12. 학습 card (RTX 3090) 와 planning card (RTX 3060) 가 다르다. 성공률의 값은 이 머신에서 계획했을 때의 값과 같지 않을 수 있다. 공개 checkpoint 의 0.92 (참고 행) 는 이 머신의 GPU 1 에서 낸 값이라 card 도 다르다.
- 판정 문장에 "학습은 RTX 3090, planning 은 RTX 3060 (remote host)" 을 붙인다.

### 18.6 Requests

- Hardware: host 와 행의 배치, bench (RTX 3060 의 GPU memory peak 과 시간), V-host, 실행. Engineer: V-host 와 host 확인 (predictor 비교 설계 30.2 의 법), 끝난 뒤 값 V. Coder: 출력 folder 를 바꾸는 길 (통과한 file 은 고치지 않고, 바꿔야 하면 새 판). Analyst: 봉인 script 가 새 folder 를 읽는지 확인. Designer: V 와 봉인 뒤에 `result.md`.
- 시간의 어림: RTX 3060 은 이 머신의 RTX 3090 보다 느리다. 7절의 planning 시간 (칸 A 2–8 시간, 칸 B 5–15 시간, 행 하나) 의 1.5–2 배로 어림하고 Hardware 의 bench 로 고친다. 0 CU 다.

## 19 Card differences ignored, and the history control by counts (2026-12-08T12:11:39 UTC, 사용자의 말 (Lab 이 전함), Lab 과 Engineer 의 물음, Engineer 의 값 V 뒤, Designer 의 판정 전)

1–18절의 판정, 문턱, 예측은 바뀌지 않는다.

- 사용자의 말: (사용자 요청) (기전 설계 44, 56절과 같은 결정). 18.5 의 "판정 문장에 '학습은 RTX 3090, planning 은 RTX 3060 (remote host)' 을 붙인다" 는 쓰지 않는다. card 는 run 기록에만 적는다. 한계 12 도 한계에서 뺀다 (기전 설계 44.1 의 한계 17 과 같은 법). 18.5 의 첫 두 줄 (Δ 가 같은 card 종류의 두 행의 차라는 것) 은 남는다.
- 6.5 의 history 대조 (서술): "차가 0.10 이상" 은 성공한 episode 의 수로 견준다. 칸 A 의 episode 가 50 개라 차 = (history 를 준 D-eq 의 성공 수 − frame 한 장의 성공 수) ÷ 50 이고, 성공 수의 차가 5 이상이면 "history 가 기준을 바꾼다" 를 적는다. 소수의 뺄셈 (0.82 − 0.72 = 0.0999…) 가 문턱 0.10 에 닿은 차를 0.10 아래로 읽지 않게 하는 줄이다.
- 노출의 단서: Lab 의 message 에 칸 A 의 두 성공 수 (41/50, 36/50) 가 들어 있어 Designer 가 이 절을 쓰기 전에 보았다. 이 줄은 6.5 의 문턱 0.10 의 뜻 (50 episode 에서 5 개) 을 바꾸지 않는다. 서술 칸이라 판정에 닿지 않는다. report 의 code 는 마감이라 고치지 않고, result 에 개수로 견준 값과 이 경위를 적는다.

## 20 Evaluation on any free GPU during the deadline (2026-12-08T12:57:36 UTC, 사용자의 말 (Lab 이 전함), Lab 의 결정, 새 값 전)

앞 절의 판정, 문턱은 바뀌지 않는다. 사용자의 말: (사용자 요청).

- 마감 (2026-12-09T02:00Z) 동안 평가와 학습을 같은 card 종류에서 하라는 줄 (7절의 card 규칙, 18.1–18.5, 19절) 을 쓰지 않는다. 평가는 비는 GPU (RTX 3090 Ti, RTX 3090, RTX 3060) 에서 한다. card 는 run 기록에만 적는다.
- code, decoder 쌍 (나 측정 도구), episode, checkpoint 가 같은지의 확인은 바뀌지 않는다.
- 한계에 더한다: 같은 견줌 안의 두 행이 다른 card 에서 평가될 수 있다. card 사이의 차는 token 의 상대 1e-3 안팎으로 표시의 문턱보다 훨씬 작다고 보지만, 이 시험 안에서 확인하지 않았다.

## 21 R-TF on PushT planning: replacing rollout training with teacher forcing (2026-12-09T10:19:54 UTC, 사용자의 말 (Paper 와 Lab 을 거쳐), Lab 의 부탁, R-TF 의 값 전)

1–20절의 판정, 문턱, 예측은 바뀌지 않는다. 이 절은 우리 model 을 PT-C (자기 출력 7 step 학습) 에서 R-TF (같은 PT-C 꼴, teacher forcing) 로 바꿀지 정하기 위한 PushT planning 시험 (행 R-TF, seed 0) 의 조건, 판정 규칙, 범위 안 치우침 단서, 예측을 더한다.

### 21.0 Why, and exposure

- 사용자의 말 (Paper 와 Lab 을 거쳐, 2026-12-09): `(사용자 요청)` (높은 우선순위).
- 노출 (이미 기록된 결과):
  - PushT planning (`result.md` 1–2절): PT-C 는 D-eq 보다 칸 B (50 step) 에서 높았고 (0.40 대 0.17, Δ +0.23 [+0.03, +0.43], H-plan 참, H-clear 참), 칸 A (25 step) 는 가르지 못했으며 (0.84 대 0.72), 칸 C (75 step) 는 0.20 (4/20) 대 0.00 (0/20) 이었다. open-loop visual latent MSE 는 1 step 에서 PT-C 가 크고 (0.143 대 0.071) 10 step (50 env step) 에서 PT-C 가 작았다 (0.392 대 0.516).
  - cloth mid4 (`../20261208_ptc_mechanism/result.md` 19–20절): R1 (R-TF, 세 seed) 은 gate 와 두 눈 셈 5 / 5 를 넘고 4.2 배 u 0.100 (PT-C 0.186, D −0.086, 가르지 못함; B 보다 덜 옮김) 을 냈으며, 범위 안 다섯 크기에서 천을 1.01–1.06 배 크게 그리는 치우침 (b +0.006 … +0.055) 이 있었다.
  - cloth 긴 rollout (`../20261208_long_rollout/result.md` 6–8절): R1 은 9 step (W1) 은 세 seed 모두 넘겼으나 10–25 step (W2) 은 세 seed 모두 범위 안 gate (G-long, 1.00 배 e ≤ 0.20) 를 넘지 못했다 (b +0.226, +0.337, +0.332).
- 핵심 물음: cloth 의 긴 rollout (W2) 에서 약했던 teacher forcing (R-TF) 이 PushT 의 먼 목표 planning (칸 B: horizon 10 / 50 env step, 칸 C: horizon 15 / 75 env step) 에서 PT-C 만큼 버티는가. 짧은 목표 (칸 A: horizon 5 / 25 env step) 에서도 뒤지지 않는가.

### 21.1 The row (단일 독립 변수: 학습 방식)

- 행 이름: `R-TF` (seed 0, 예비).
- 독립 변수 (PT-C 와 다른 단 하나): 학습 때 clip 의 frame k = 4–10 을 예측하는 방식만 자기 출력 7 step rollout 에서 teacher forcing 으로 바꾼다 (step k 마다 직전 frame 의 예측 (q, p) 대신 실제 frame k − 1 의 (q, p) 를 입력으로 넣어 frame k 의 (q, p) 를 맞춘다. `../20261208_ptc_mechanism/design.md` 27.1절의 R1 과 같은 법).
- PT-C 와 같게 고정하는 조건 (4절, 15절):
  - network 꼴: [q_i, p_i] 와 action embedding 을 받아 (Δq_i, Δp_i) 를 내는 같은 PT-C 구조 (parameter 수 동일).
  - data 와 학습량: 같은 18,382 궤적, 같은 clip 13 장 (model frame 13, raw 61), 같은 batch 8, 같은 61,170 optimizer step (본 frame 6,361,680, 예측한 frame 3,425,520 으로 PT-C 와 동일하고 D-eq 49,701 step 과 본 frame 수가 맞음), 같은 표준화 통계, 고정된 공개 proprio encoder.
  - loss 와 optimizer: 같은 (q, p) 두 항의 MSE 와 무게, 같은 lr 5e-5, warmup 611 뒤 cosine, wd, fp32, dropout 0, compile 없음.
  - 처음 weight 와 batch 차례: PT-C seed 0 과 bit 같게 맞춘다 (`V-pair-pp`).
  - checkpoint: 마지막 step 61,170 하나를 planning 에 쓴다 (53,014 step 부터 다섯은 저장).
- planning 조건 (5절, 15절): PT-C, D-eq 와 같은 목표 file (`targets_<칸>.pkl.json`), 같은 MPC-CEM 설정 (`seed 99`, sample 300, topk 30, opt step 30, alpha 1), 같은 4 frame history (anchor 0–3, env 가 그린 그림), 같은 세 칸:
  - 칸 A (25 step, horizon 5, action 5, MPC 10 회까지, 50 episode)
  - 칸 B (50 step, horizon 10, action 10, MPC 3 회까지, 30 episode)
  - 칸 C (75 step, horizon 15, action 15, MPC 2 회까지, 20 episode). PT-C 가 이미 칸 B 에서 12/30 성공했으므로 7절의 Stage 3 조건 (한 행이라도 3 episode 이상 성공) 이 충족되어 R-TF 도 칸 A, B, C 를 모두 평가한다 (학습 발산 시 평가하지 않음).
- card 규칙: 19–20절 (사용자의 지시: card 차이는 무시) 을 따르며 비는 GPU 에서 학습과 planning 을 실행하고 card 와 host 는 run 기록에만 적는다. 같은 code, 같은 목표 file, 같은 CEM seed 와 rollout 끊는 수의 확인은 유지한다.

### 21.2 Pre-value verdict rules (seed 하나, 예비)

두 견줌을 따로 낸다. 주 견줌은 교체 여부에 답하는 `R-TF 대 PT-C` 이고, 보조 기준 견줌은 DINO-WM 과의 우위가 남는지 보는 `R-TF 대 D-eq` 다.

- 양과 구간 (6.1절, 16.3절과 동일):
  - 주 견줌: `Δ_TF(칸) = s_{R-TF}(칸) − s_{PT-C}(칸)` (같은 episode 짝 차).
  - 보조 기준 견줌: `Δ_D(칸) = s_{R-TF}(칸) − s_{D-eq}(칸)` (같은 episode 짝 차).
  - 구간: val 궤적 21 개 (번호 0–20) 단위의 복원 추출 bootstrap (`default_rng(0)`, 10,000 번, episode 가 0 개인 뽑기는 버리고 다음 뽑기로 대체, 95 %).
- 칸마다의 표시 (6.2절과 같은 문턱):

| 칸 (episode 수) | "R-TF 가 높다" | "<비교 행> 이 높다" | "다르지 않다" |
|---|---|---|---|
| A (50) | Δ ≥ +0.10, 아래 끝 > 0 | Δ ≤ −0.10, 위 끝 < 0 | \|Δ\| < 0.10, 구간이 −0.15 … +0.15 안 |
| B (30) | Δ ≥ +0.20, 아래 끝 > 0 | Δ ≤ −0.20, 위 끝 < 0 | \|Δ\| < 0.10, 구간이 −0.20 … +0.20 안 |
| C (20) | 표시를 내지 않음. 값, Δ, 95 % 구간만 적음 | | |

- 그 밖은 "가르지 못함" 이다. 붙임말 ("두 행 모두 상한 근처": 둘 다 ≥ 0.90, "두 행 모두 닿지 못함": 둘 다 ≤ 2 episode) 과 발산 규칙 (한 번 재시도 후 발산이면 평가하지 않음) 은 4절, 6.2절, 6.4절과 같다.
- 주 판정 `H-tf-hold` (R-TF 가 PushT planning 에서 PT-C 만큼 버티는가):

| 판정 | 조건 |
|---|---|
| H-tf-hold 참 | 칸 B 의 `R-TF 대 PT-C` 표시가 "R-TF 가 높다" 또는 "다르지 않다" 이고, 칸 A 의 표시가 "PT-C 가 높다" 가 아니며, `s_{R-TF}(A) ≥ 0.50` |
| H-tf-hold 거짓 | 칸 B 의 `R-TF 대 PT-C` 표시가 "PT-C 가 높다" 이거나, 칸 A 의 표시가 "PT-C 가 높다" 이거나, `s_{R-TF}(A) < 0.50` |
| H-tf-hold 가르지 못함 | 그 밖 (예: 칸 B 가 "가르지 못함" 이고 칸 A 도 "PT-C 가 높다" 가 아님). 학습 발산이면 "가르지 못함 (학습 발산)" |

  - 칸 A 에서 "R-TF 가 높다" 이고 칸 B 에서 "PT-C 가 높다" 이면 `H-tf-hold` 는 거짓이고, 판정 문장에 "짧은 목표 (칸 A) 에서는 R-TF 가 높으나 먼 목표 (칸 B) 에서 PT-C 에 못 미침" 을 붙인다.
  - 칸 C 는 표시가 없으나, `s_{R-TF}(C)` 와 `Δ_TF(C)` (구간 포함) 를 판정 문장 옆에 서술로 적는다 (PT-C 4/20, D-eq 0/20).
- 보조 기준 판정 `H-plan-TF`, `H-clear-TF` (`R-TF 대 D-eq`): 6.3절과 16.1절의 규칙에서 PT-C 자리에 R-TF 를 넣어 낸다 (R-TF 가 PT-C 와 가르지 못함일 때도 DINO-WM 대비 우위가 남는지 함께 읽는다).
- 보조 양 (서술): block 의 끝 자리 오차 (px) 의 짝 차 `e = e_{R-TF} − e_{PT-C}` 및 `e_{R-TF} − e_{D-eq}` (같은 21 궤적 bootstrap, 95 % 구간).

### 21.3 Companion clue: in-range size and state bias (서술, 판정 밖)

cloth 에서 R-TF 가 범위 안 천을 1.01–1.06 배 (긴 rollout W2 에서 1.25–1.40 배) 크게 그리며 치우침을 보인 현상이 PushT 의 범위 안 rollout 에서도 나타나는지 확인한다. 같은 21 개 val 궤적 (`openloop` 과 같은 시작점과 행별 history, model step k = 1, 5, 10, 15 = env 5, 25, 50, 75 step) 에서 네 행 (`R-TF`, `PT-C`, `D-eq`, `D-pub`) 을 나란히 낸다.

1. 복원한 T-block 면적 치우침 `b_block(k)` (cloth 의 `b` 와 같은 꼴):
   - 고정된 공개 PushT VQVAE decoder (`checkpoints/outputs/pusht/checkpoints/model_latest.pth`, 네 행 공통, 재학습 없음) 로 각 행의 open-loop 예측 visual token 과 실제 token (Enc-Dec) 을 복원한다.
   - 복원 frame 에서 T-block pixel 수 `P_roll(k)` 와 `P_EncDec(k)` 를 세어, `b_block(k) = 궤적 평균 ln(P_roll(k) ÷ P_EncDec(k))` (부호 있음, 양수면 크게 그림) 와 `exp(b_block(k))` ("배"), `|b_block(k)|`, block mask 가 비거나 조각난 frame 수를 k = 1, 5, 10, 15 와 구간 평균 (1–5, 6–10, 11–15, 칸 A·B·C horizon 대응) 마다 적는다.
   - `V-block-mask` (도구 확인, 값 전): 실제 val frame 과 Enc-Dec 복원 frame 에서 `|평균 ln(P_EncDec ÷ P_real)| ≤ 0.10`, 상대 오차 중앙값 `≤ 0.15`, 빈 mask 0 장을 넘고, Engineer 가 실제 10 장 + Enc-Dec 10 장 표본에서 mask 가 T-block 만 잡는지 (녹색 목표 윤곽이나 파란 agent 원이 섞이지 않는지) 눈으로 확인한다. 이 확인을 못 넘으면 `b_block` 은 `"읽지 않음 (V-block-mask)"` 으로 적고 아래 2–3 의 decoder 없는 지표를 읽는다 (planning 판정은 막지 않음).
2. Decoder 없는 latent·상태 치우침 (planning 비용 공간에서 항상 읽음):
   - visual token norm 치우침 `b_norm(k)`: `궤적 평균 ln(||q_vis_roll(k)||_2 ÷ ||q_vis_real(k)||_2)` (patch 평균, `exp(b_norm)` 함께). rollout 길이가 5 → 10 → 15 step 으로 늘 때 token 크기가 한쪽으로 커지거나 줄어드는지 본다.
   - proprio 상태 치우침: 부호 있는 평균 오차 벡터 `e_prop(k) = 궤적 평균 (z_prop_roll(k) − z_prop_real(k))` 의 L2 크기와 proprio RMSE 대비 비율, 및 `b_prop_norm(k) = 궤적 평균 ln(||z_prop_roll(k)||_2 ÷ ||z_prop_real(k)||_2)`.
   - 움직임 비율 `m_open(k)` (cloth 대안 S "덜 움직임" 확인): 구간 1–5, 6–10, 11–15 마다 `궤적 평균 (||q_vis_roll(k) − q_vis_roll(k − 1)||_2 ÷ ||q_vis_real(k) − q_vis_real(k − 1)||_2)`. R-TF 가 긴 horizon 에서 움직임을 줄이는지 또는 크기를 키우는지 본다.
3. Open-loop latent MSE (6.5절, 17절과 같은 꼴):
   - model step 1, 5, 10, 15 (env 5, 25, 50, 75 step) 의 `visual_mse`, `proprio_mse`, 합을 `R-TF`, `PT-C`, `D-eq`, `D-pub` 넷이 나란히 적는다.

### 21.4 Videos (서술, 9절의 꼴)

- 칸: `GT 목표 | PT-C 의 plan | R-TF 의 plan` (같은 episode, 같은 시작 상태).
- episode: 칸 A 처음 12 개, 칸 B 처음 12 개, 칸 C 처음 8 개 (목표 file 차례).
- Analyst 가 볼 것: 칸 B·C 에서 PT-C 와 R-TF 가 갈리는 episode 의 실패 양상 (agent 만 목표 자리로 가고 block 이 남는지, 긴 horizon 첫 실행에서 block 을 밀지 못하는지, 후반 MPC 반복에서 회복하는지).

### 21.5 Checks added

| Check | 통과 | 넘지 못하면 |
|---|---|---|
| V-tf-pp | 같은 weight 와 batch 에서 R-TF 의 frame 4 loss 가 PT-C 의 frame 4 loss 와 bit 같고, frame 5 부터는 입력만 실제 (q, p) 로 바뀜 | code 를 고친다 |
| V-pair-pp | R-TF config 가 PT-C seed 0 config 와 학습 방식 칸, 시각, card/host 만 다름. 처음 weight 와 batch 차례가 PT-C seed 0 과 bit 같음 | code 를 고친다 |
| V-ptc (R-TF) | R-TF 의 planning rollout 경로가 학습 one-step 함수와 상대 1e-4 안 | code 를 고친다 |
| V-block-mask | 21.3 의 1 (Enc-Dec 면적 일치 + Engineer 20 frame 눈 확인) | `b_block` 만 읽지 않음 |

- 8절의 `V-obj`, `V-hist` 도 R-TF 에 동일하게 확인한다.

### 21.6 Predictions (Designer, 21.0 을 본 뒤, Analyst 가 기록한다)

| # | Quantity | 예상 |
|---|---|---|
| 9 | R-TF 학습이 발산하지 않고 끝난다 | 90 % |
| 10 | 칸 A (25 step) 에서 `R-TF 대 PT-C` 표시가 "다르지 않다" 또는 "R-TF 가 높다" | 55 % |
| 11 | 칸 B (50 step) 에서 `R-TF 대 PT-C` 표시가 "PT-C 가 높다" | 45 % |
| 12 | `H-tf-hold` 참 (R-TF 가 칸 B 에서 PT-C 만큼 버티고 칸 A 도 뒤지지 않음) | 25 % |
| 13 | open-loop visual latent MSE 가 1 step 은 R-TF < PT-C 이고 10 step 은 R-TF > PT-C | 65 % |
| 14 | `H-plan-TF` 참 (칸 B 에서 R-TF 가 D-eq 보다 높다) | 25 % |

- Designer 의 까닭: teacher forcing 은 자기 출력 backward 가 없어 학습 안정성은 높고 1 step 오차는 작아지지만 (예측 9, 13), cloth 긴 rollout W2 (10–25 step) 에서 세 seed 모두 누적 오차와 크기 치우침으로 무너졌다. PushT 칸 B (horizon 10) 에서도 같은 누적 오차가 planning 비용을 흔들 가능성이 높고, 30 episode 문턱 (0.20) 때문에 "PT-C 가 높다" 또는 "가르지 못함" 쪽으로 갈 것으로 본다 (예측 11, 12, 14). 짧은 칸 A (horizon 5) 에서는 PT-C 가 0.84 로 높고 누적 길이가 짧아 R-TF 가 비슷하게 나올 여지가 있다 (예측 10).

### 21.7 Cost, limits, and requests

- 비용 어림: R-TF 학습은 자기 출력 backward 가 없어 PT-C 의 절반 안팎 (RTX 3090 / 3090 Ti 기준 2–4 시간, 3–5 GiB VRAM). planning 평가는 칸 A, B, C 합계 RTX 3060 기준 15–30 GPU 시간 (로컬 3090/3090 Ti 에서는 더 짧음, 0 CU). open-loop 과 치우침 계산은 몇 분.
- 한계 (11절에 추가): 13. seed 하나 (예비) 다. R-TF 가 칸 B 에서 버티거나 떨어지더라도 seed 간 변동은 이 시험으로 가리지 못한다. 14. 이 시험은 PushT 학습 분포 안의 planning 에 답하며, 범위 밖 물체 크기·속도 유지와는 별개다.
- 요청:
  - Coder: PT-C trainer 에 teacher forcing 선택을 더한 새 판 (통과한 file 은 수정 금지), R-TF planning 평가·open-loop·21.3 치우침 계산 (공개 decoder + `V-block-mask` 포함)·영상, 21.5 시험.
  - Engineer: 기준에 21절, code V (`V-tf-pp`, `V-pair-pp`, `V-ptc`, `V-block-mask` 눈 확인 포함), 값 V.
  - Hardware: bench, 학습, planning 평가 (칸 A → B → C), card/host 기록.
  - Analyst: 예측 9–14 기록, 봉인 읽기 script, 봉인 읽기, 21.4 영상 분석.

## Record

- 2026-12-06T12:43:36 UTC: 썼다 (사용자의 물음, Lab 의 부탁. 새 model 의 값 전).
- 2026-12-06T12:47:27 UTC: 13절을 더했다 (Part B: block 의 x 로 학습 data 를 자르고 범위 밖에서 planning 을 견줌. 축의 선택, data 와 episode, 판정 H-plan-ood, 비용과 차례의 안 셋, 영상, 예측 B1–B6. 사용자의 지시와 Lab 의 부탁, 값 전). 1–12절 (Part A) 은 바뀌지 않았다. 앞 판은 sha256 `cf6425f7e675c266` 다.
- 2026-12-06T12:49:00 UTC: 14절을 더했다 (13절의 Part B 를 실행하지 않음. 사용자의 고침: 뜻한 것은 cloth 의 학습 크기 종류를 줄이는 시험. Lab 의 알림, code 와 값 전). Part A (1–12절) 는 바뀌지 않았다. 앞 판은 sha256 `811fa9be88fdb40b` (lab-snap `bd3a6bfb`) 다.
- 2026-12-06T12:58:54 UTC: 15절을 더했다 (clip 은 13 장으로 고침, D-eq 는 49,701 step, 쓰는 궤적 18,382 개, cache 와 공개 설정의 사실, planning loop 를 새 file 로 다시 쓰는 법과 V-pub, 고를 곳 넷. Coder 의 알림, code 와 값 전). 6절의 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `1e9de89c1ecc9ca4` (lab-snap `6509e5c3`) 다.
- 2026-12-06T13:01:52 UTC: 16절을 더했다 (칸 B 가 두 행 모두 닿지 못함일 때 H-clear 는 칸 A 하나로 읽음, 성공은 plan.py 의 규칙, episode 가 없는 bootstrap 뽑기는 버림. Engineer 의 물음 셋, code 와 값 전). 6절의 문턱은 바뀌지 않았다. 앞 판은 sha256 `2cb81b5c7e7ed510` (lab-snap `17eaca41`) 다.
- 2026-12-06T14:36:56 UTC: 17절을 더했다 (예측 7 은 visual 의 latent MSE 로 읽고 합은 옆에 적음, 판정이 가르지 못함일 때 예측 5 와 8 은 틀림으로 적음. Analyst 의 알림, code 와 값 전). 6절의 문턱은 바뀌지 않았다. 앞 판은 sha256 `ac49e2bea7e09d75` (lab-snap `75d7d294`) 다.
- 2026-12-07T04:32:45 UTC: 18절을 더했다 (planning 을 remote host 의 RTX 3060 으로 옮김: 모든 행이 같은 card 종류, 이 머신의 반복 0 은 쓰지 않음, 줄이는 차례는 7절과 같음, 행을 host 에 나누는 조건 V-host, 학습 card 와 planning card 의 차가 판정에 닿는지. 사용자의 말과 Lab 의 결정, planning 의 값 전). 6절의 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `d95205317697d697` 다.
- 2026-12-08T12:11:39 UTC: 19절을 더했다 (card 차이 무시: 18.5 의 판정 문장 card 줄과 한계 12 를 run 기록으로. 6.5 의 history 대조는 성공 수의 차 5 이상으로 견줌 (소수 뺄셈의 오차). Lab 의 message 의 두 성공 수를 본 단서. Engineer 의 값 V 뒤, Designer 의 판정 전). 1–18절의 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `647f8ce88305b831` 다.
- 2026-12-08T12:57:36 UTC: 20절을 더했다 (마감 동안 평가는 비는 GPU 에서, card 는 run 기록에만, 같음 확인은 그대로, 한계에 card 섞임. 사용자의 말, Lab 의 결정). 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `e9ba77f8fd03006a` 다.
- 2026-12-09T10:19:54 UTC: 21절을 더했다 (R-TF PushT planning: PT-C 대 R-TF 단일 독립 변수 (teacher forcing), 칸 A·B·C 같은 목표·MPC-CEM, 주 판정 H-tf-hold 와 보조 H-plan-TF·H-clear-TF, 범위 안 T-block 면적·latent norm·움직임 치우침 단서와 V-block-mask, 영상, 예측 9–14. 사용자의 말과 Lab 의 부탁, R-TF 값 전). 1–20절의 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `99f7c3d893a1b17a` 다.
