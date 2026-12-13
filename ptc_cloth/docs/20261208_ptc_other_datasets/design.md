# The PT-C recipe on other datasets: Push Sand, PhyWorld's fast ball, and ACWM Cloth Move

- 부탁: Lab 의 message (2026-12-08). 사용자가 (사용자 요청) 는 뜻의 말을 했고, 그 뒤에 (사용자 요청) 라고 했다. 처음 맡긴 축 하나의 초안을 dataset 여럿의 실행 설계로 넓힌다.
- 이 결과로 논문의 주장이 정해진다. PT-C 의 recipe 로 학습한 model 의 이득 (cloth mid4 후속의 판정: 학습 크기를 네 개로 좁히면 큰 쪽 범위 밖 크기의 천 크기를 DINO-WM 보다 잘 지킨다) 이 다른 dataset 의 범위 밖 양에서도 나오면 주장이 넓어진다. 나오지 않으면 "이득은 cloth_sim 의 크기에서만 보였다" 는 경계가 정해진다. 어느 쪽이든 논문에 쓴다.
- 이 설계는 2026-12-08T04:59:11 UTC 에 썼다. 새 run 의 값은 없다. 0 CU 이고 remote host 의 RTX 3060 에서 돌린다.
- 원칙: PT-C 의 recipe 를 dataset 마다 고치지 않는다 (과제 하나에 맞춘 방법이 아닌지 보려는 시험이다). data 가 정하는 칸 (frameskip, action 의 차원, 학습 목록, 표준화 통계) 만 dataset 을 따르고, 그 칸은 3절에 값 전에 적는다.

## 0 Exposure

이 설계는 아래 값을 모두 본 뒤에 썼다.

- cloth_sim: LC6-patch (아홉 크기), recipe split, mid4, mid4 후속 (Part 1–3) 의 판정과 값.
- PW-patch (`../20261130_pw_patch/result.md`): PhyWorld 의 PT-C seed 0 은 gate S 를 다섯 모두 넘었고 (fast one step 4.22–4.24, between, rollout k = 10 3.73–3.80), seed 1 은 하나만 넘었다 (ID 평균 2.27–2.35, fast 3.79–3.89, pulled, k = 10 3.40–3.52). 같은 token 의 DINO-WM step 60,000 은 fast one step 4.00 (pulled), k = 10 3.85, 실제 5.25.
- ACWM-Phys 의 DINO-WM (2026-10, `results/experiment_record.md` 6.1–6.10): Cloth Move 의 2.5 배 천은 rollout retention r(k) 가 0.98, 0.80, 0.44, 0.36, 0.29 (k = 1–5) 이고 k = 12 에서 −0.02, one step 0.70–0.76 이다. Push Sand 의 모래 2 배는 실제 OoD frame 을 encoder–decoder 로 그리면 실제의 83 % 가 나오고 rollout 은 학습 때의 양으로 간다. Pour Water 는 상자에 부은 물이 frame 0 의 물 양과 거의 상관이 없다 (기울기 0.04). Stack Cube 의 시작 자리는 rollout 이 지킨다. 3 × 3 local conv 는 2.5 배 천의 one step retention 0.92 였다.
- 이 때문에 PhyWorld 의 판정은 새 seed (2, 3) 로만 낸다. ACWM 의 PT-C 는 새 run 이라 그 값은 모른다. DINO-WM 기준의 값은 알고 있다 (단서로 붙인다).

## 1 Datasets

| dataset 과 범위 밖 축 | DINO-WM 의 옮김이 보였나 | 기준 DINO-WM | 도구 | 고름 |
|---|---|---|---|---|
| ACWM-Phys Push Sand (모래의 양 2 배) | 보였다 (rollout 이 학습 때의 양으로 감) | `train_runs/outputs/train_sand_h1f5` (HF `hanbin5/dino-wm-acwm-phys`) | retention r(k) (그 run 의 decoder 로 그린 모래 pixel, 10월의 도구) | 첫 차례 |
| PhyWorld parabola (공의 가로 속도, fast) | 보였다 (fast one step 4.00, pulled) | PW-patch 의 참고 행 (step 60,000, 같은 token) | PW-patch 의 도구 (decoder 의 공 자리, gate S, fast one step, rollout k = 10) | 첫 차례 |
| ACWM-Phys Cloth Move (천 넓이 2.5 배) | 보였다 (r(12) −0.02) | `train_cloth_h1f5` | r(k) (천 pixel) | 둘째 차례 |
| ACWM-Phys Pour Water (물의 양) | 보였다 (기울기 0.04) | `train_pw_h1f5` | 물의 양 읽기는 있으나 r(k) 꼴의 판정 양과 gate 가 정해지지 않았다 | 이번에는 하지 않는다 (8절) |
| ACWM-Phys Stack Cube (시작 자리) | 보이지 않았다 (rollout 이 지킴) | – | – | 하지 않는다 (DINO-WM 의 옮김이 없음) |
| deformable Rope, Granular | 범위 밖 축이 정해진 평가 set 이 없다 | `train_rope`, `train_granular` | – | 하지 않는다 (data 144 GB 를 host 가 OSF 에서 받아야 하고, 범위 밖 축이 없음) |

- 첫 차례 둘은 천의 크기와 다른 성질이다: 모래의 양 (episode 안에서 일정한 양, 입자) 과 공의 속도 (frame 사이의 변화). Cloth Move 는 다른 simulator 의 같은 성질 (천의 넓이) 이라 "다른 dataset 에서도 같은 축이 되는가" 를 본다.
- cloth_sim 의 mid4 와 달리 이 dataset 들은 학습 범위를 좁히지 않는다. 각 dataset 의 원래 InD 와 OoD 를 쓴다.

## 2 Rows

| dataset | 행 | 학습 | seed | card |
|---|---|---|---|---|
| Push Sand | PT-C (sand) | 새로 (3절의 recipe) | 0 (예비), GPU 가 남으면 1 | host1 의 RTX 3060 |
| Push Sand | DINO-WM (sand) | 없음 (저장 run) | 저장 run 하나 | 평가만, 같은 card |
| PhyWorld | PT-C (PW-patch 의 recipe) | 새로 | 2, 3 | host2 의 RTX 3060 (두 seed 같은 card) |
| PhyWorld | DINO-WM | 없음 (PW-patch 의 참고 행) | 하나 | 평가만, 같은 card |
| Cloth Move | PT-C (clothmove) | 새로 | 0 | host0 의 RTX 3060 (PushT 뒤) |
| Cloth Move | DINO-WM | 없음 (저장 run) | 하나 | 평가만, 같은 card |

- 기준의 학습 card: ACWM 의 DINO-WM 은 RTX 3090 Ti 와 RTX 3090 에서 학습했고 (2026-12-13 에 고침. 전에는 Colab L4 라고 잘못 적었다), PhyWorld 의 기준은 학습 card 의 기록이 없다. 기준의 평가는 PT-C 와 같은 host 의 같은 card 에서 다시 한다 (V-repro 로 저장 값과 견준다). 학습 card 가 다른 것을 판정 문장의 단서로 붙인다.

## 3 PT-C's recipe and the data-defined cells

- 바꾸지 않는 칸 (cloth mid4 의 C 와 같다): token 마다의 state (q 는 표준화한 DINOv2 patch token 384, p 는 anchor frame 넷의 causal SG), free 꼴의 predictor (입력 Linear, ViT core 폭 394, depth 6, head 16, 출력 Linear), 자기 출력 7 step 의 loss (q 와 p 의 항), clip 13, lr 5e-5, warmup 611 뒤 cosine, 61,170 step, batch 8, fp32, dropout 0, checkpoint 다섯.
- PhyWorld 는 PW-patch 의 recipe (tier 2: batch 4, clip 14, 61,170 step, fp32) 를 쓴다. PW-patch 가 RTX 3060 의 memory 로 정한 tier 이고, seed 0, 1 의 값이 그 recipe 의 값이라 같은 recipe 를 쓴다.
- data 가 정하는 칸 (값 전에 적는다):

| 칸 | Push Sand | Cloth Move | PhyWorld |
|---|---|---|---|
| frameskip | 5 (기준 DINO-WM 과 같다) | 5 | 1 (PW-patch) |
| episode 의 길이 | 64 frame (clip 13 에 raw 61 이 들어간다) | 65 frame | PW-patch 와 같다 |
| action | 기준 DINO-WM 의 action 을 같은 정규화로 (raw step 다섯을 묶음) | 같은 법 | 없음 (PW-patch) |
| 학습 목록 | 기준 DINO-WM 의 학습 split 과 같은 episode | 같은 법 | PW-patch 와 같다 |
| 표준화 통계 | 그 학습 목록의 token 에서 | 같은 법 | PW-patch 의 통계 |
| token | host 에서 ACWM-Phys 의 mp4 를 DINO-WM 의 transform 과 DINOv2 로 다시 낸다 (이 머신의 `acwm_ood_tokens` 는 옮기지 않는다) | 같은 법 | host2 에서 PW-patch 와 같은 code 로 다시 낸다 (host4 의 memmap 을 sshfs 로 읽지 않는다) |

- action 의 차원이나 정규화가 기준 DINO-WM 의 run 에서 정해지지 않으면, Coder 가 그 run 의 hydra.yaml 과 dataset code 에서 읽어 값 전에 알린다.

## 4 Measurement and verdict

### 4.1 ACWM (Push Sand, Cloth Move)

- 그림: 두 행 모두 기준 DINO-WM run 의 decoder 로 그린다 (그 decoder 는 encoder 의 출력을 detach 해서 학습했으므로 predictor 와 상관없는 측정 도구다). PT-C 의 예측 q 는 표준화 전의 단위로 되돌려 decoder 에 넣는다.
- rollout: 실제 frame 0–3 뒤의 step 4–12 (DINO-WM 은 history 1 이라 실제 frame 3 에서). one step 은 step 마다 실제 context 에서 한 번.
- 양: retention r(k) = (OoD group 평균 − InD 평균) 의 예측 pixel ÷ 같은 차의 Enc-Dec pixel (10월의 정의, k 는 model step). 판정 양 R̄ = r(k) 의 k = 4–12 평균 (rollout). one step 의 R̄ 도 같은 꼴로 낸다 (서술).
- gate (InD, 두 행 모두): (G1) InD 의 Enc-Dec pixel 이 실제 pixel 의 0.90–1.10 배. (G2) InD 의 rollout 크기 오차 e = \|ln(P_roll ÷ P_EncDec)\| 의 step 4–12 평균이 0.10 이하. (G3) InD 의 one step token 오차 E1 (copy 로 나눔) 이 0.80 이하. PT-C 는 checkpoint 다섯 가운데 넷 이상. 기준은 run 하나라 그 checkpoint 가 넘으면 된다. 기준이 넘지 못하면 그 dataset 은 "읽지 않음 (기준의 gate)" 이다.
- V-read: OoD 의 Enc-Dec pixel 이 실제 OoD frame 의 같은 측정에서 크게 벗어나지 않음 (Push Sand 는 10월에 83 % 였다). 0.70 아래면 그 dataset 의 R̄ 은 "읽지 않음 (V-read)" 이다 (decoder 가 OoD 양을 그리지 못하면 retention 의 분모가 뜻을 잃는다).
- 표시: D = R̄(PT-C) − R̄(DINO-WM). 구간은 OoD 와 InD group 의 episode 를 따로 다시 뽑는 bootstrap (`default_rng(0)`, 10,000 번, 95 %, OoD 를 먼저).

| 표시 | 조건 |
|---|---|
| PT-C 가 더 지킨다 | D ≥ 0.10 이고 아래 끝 > 0 |
| 다르지 않다 | \|D\| < 0.05 이고 구간이 −0.10 … +0.10 안 |
| PT-C 가 덜 지킨다 | D ≤ −0.10 이고 위 끝 < 0 |
| 가르지 못함 | 그 밖 |

- 0.10 은 cloth mid4 의 문턱과 같은 크기다 (u 와 retention 은 둘 다 0–1 의 몫이다).

### 4.2 PhyWorld

- PW-patch 의 도구와 gate S (ID one step 평균 2.30–2.70, ID 안 slope ≥ 0.8, 다섯 가운데 넷 이상).
- 판정 양: d_roll = (PT-C 의 fast rollout k = 10 속도의 video 평균) − (DINO-WM 의 같은 값), d_one = fast one step 의 같은 차. 같은 video 의 짝 bootstrap (fast 176 video, `default_rng(0)`, 10,000 번). 표시는 "PT-C 가 더 따라간다" (d ≥ 0.3, 아래 끝 > 0), "다르지 않다" (\|d\| < 0.15, 구간 −0.3 … +0.3 안), "PT-C 가 덜 따라간다" (d ≤ −0.3, 위 끝 < 0), 그 밖은 가르지 못함. 0.3 은 PW-patch, LH-P 의 문턱이다.
- 판정은 rollout 이 주된 판정이고 one step 은 둘째다 (cloth 에서 차가 rollout 에 있었다).
- 두 seed (2, 3) 의 문장은 mid4 후속 4.3 의 꼴. seed 0, 1 은 같은 표시를 서술로.

### 4.3 What the paper may say (값 전에 정함)

dataset 마다의 문장 (첫 차례 둘이 판정, Cloth Move 는 하면 셋째):

| 넘은 dataset 의 표시 | 논문의 말 |
|---|---|
| 첫 차례 둘이 모두 "PT-C 가 더 지킨다 / 더 따라간다" | 넓어진다: "PT-C 의 recipe 로 학습한 model 은 다른 dataset 의 다른 범위 밖 양 (모래의 양, 공의 속도) 에서도 DINO-WM 보다 덜 범위 쪽으로 옮긴다 (dataset 마다 seed 의 수)" |
| 하나만 "더" 이고 다른 하나가 "다르지 않다" 나 "덜" | 경계: "이득은 <그 dataset> 에서는 나왔고 <다른 dataset> 에서는 나오지 않았다". 일반 원리로 쓰지 않는다 |
| 둘 다 "다르지 않다" 나 "덜" | 경계: "이득은 cloth_sim 의 크기에서만 보였다. Push Sand 의 모래 양과 PhyWorld 의 공 속도에서는 나오지 않았다" |
| 읽지 않음 (gate, V-read) 이 섞임 | 읽은 dataset 만으로 위의 표를 쓰고, 읽지 않은 dataset 과 까닭을 적는다 |

- Cloth Move 의 결과는 "같은 성질의 다른 simulator" 의 줄로 따로 적는다 (cloth_sim 의 결과가 그 dataset 에서도 나오는가).
- seed 하나의 dataset (Push Sand, Cloth Move) 은 "(seed 하나, 예비)" 를 붙인다.

### 4.4 Why PT-C seed 1 did not pass gate S on PhyWorld (CPU, 서술)

- PW-patch 의 저장 평가 (seed 0, 1 의 다섯 checkpoint) 에서 낸다. 새 학습은 없다.
- 볼 것: (가) checkpoint 마다 ID one step 의 평균과 slope 의 흐름 (step 53,014–61,170). (나) ID 를 실제 속도의 bin 다섯으로 나눈 bin 마다의 치우침 (예측 − 실제). 어느 속도의 ID 공이 평균을 2.30 아래로 내리는가. (다) seed 0 과 1 의 같은 표. (라) seed 0 (host4) 과 seed 1 (host2, sshfs) 의 token 이 같은 file 이었는지 (sha 6d742a36 의 기록) 와 P3m 의 차 (칸의 2.65 %) 가 ID 의 어느 frame 에 몰렸는지.
- 판정이 아니다. 새 seed (2, 3) 가 gate S 를 넘지 못하면 같은 표를 그 seed 에도 낸다.

## 5 Cards, data, order, cost

| host | 일 | 시간 (어림, Hardware 의 bench 로 고친다) |
|---|---|---|
| host1 (RTX 3060) | ACWM-Phys 를 저자의 HF 에서 받음 (5 GB) → Push Sand 의 token (10–15 분) → PT-C sand seed 0 학습 → 두 행의 평가 | 받기 1–2 시간, 학습 6.5–8 시간, 평가 0.5–1 시간 |
| host2 (RTX 3060) | PhyWorld token 을 다시 냄 (frame 약 99 만 장, 1 시간 안팎, disk 약 144 GB) → PT-C seed 2 → seed 3 → 평가 | token 1–2 시간, 학습 각 3–7 시간, 평가 각 0.5 시간 |
| host0 (RTX 3060, PushT 뒤) | Cloth Move 의 token → PT-C clothmove seed 0 → 평가 | 학습 6.5–8 시간 |
| 이 머신 (CPU) | 4.4 의 서술 | 1 시간 안 |

- GPU memory: PT-C (batch 8, clip 13, fp32) 는 card 에서 4.5 GB 안팎 (RTX 3060 12 GB 에 들어간다, Hardware). PhyWorld 의 tier 2 는 PW-patch 에서 10.8 GiB 안이었다.
- host RAM 30 GB, disk 200–300 GB (Hardware). host2 의 PhyWorld token 144 GB 와 다른 일이 disk 를 함께 쓰지 않게 Hardware 가 확인한다.
- 합: GPU 학습 약 23–30 시간 (host 셋으로 나누면 하루 안), 0 CU.
- GPU 가 남으면 seed 를 더하는 차례: Push Sand seed 1, Cloth Move seed 1.

## 6 Checks

| Check | 통과 | 넘지 못하면 |
|---|---|---|
| V-recipe | 새 PT-C run 의 config 가 cloth mid4 의 C seed 0 (PhyWorld 는 PW-patch 의 PT-C seed 0) 의 config 와 3절의 data 칸, seed, host, 시각만 다르다. code 의 sha 가 같다 | 고친다 |
| V-list | PT-C 의 학습 목록이 기준 DINO-WM 의 학습 split 과 같다 (번호까지) | 고친다 |
| V-token | host 에서 다시 낸 token 의 표본 (64 frame) 이 이 머신의 같은 frame 의 token (ACWM 은 `acwm_ood_tokens` 의 InD 와 OoD 의 실제 token, PhyWorld 는 PW-patch 의 token) 과 상대 1e-2 안 (float16) | 다시 낸다. 다시도 넘지 못하면 Lab 에 알린다 |
| V-repro | 기준 DINO-WM 을 host 의 평가 code 로 다시 평가한 r(k) (ACWM) 나 fast 값 (PhyWorld) 이 저장 값과 맞다 (r 은 0.01 안, 속도는 0.02 안. card 가 다르면 가장 큰 차를 적는다) | 고친다 |
| V-read | 4.1 의 V-read | 그 dataset 은 읽지 않음 |
| V-decode | PT-C 의 q 를 표준화 전으로 되돌려 decoder 에 넣는 길이, 실제 token 을 같은 길로 넣었을 때 Enc-Dec 과 bit 같다 | 고친다 |

## 7 Videos

- dataset 마다 GT | DINO-WM | PT-C, InD 셋과 OoD 다섯 episode (앞 영상들의 법, label 영문). PhyWorld 는 PW-patch 의 영상 법.
- Analyst 가 볼 것: OoD 의 모래 양 (천의 넓이, 공의 위치) 이 rollout 에서 어디서부터 학습 범위 쪽으로 가는가, 두 행이 갈리는 step.

## 8 Not run now

- Pour Water: DINO-WM 의 옮김은 보였다. 판정 양 (물 양의 retention 이나 상자의 물 기울기) 과 gate 를 값 전에 정하는 새 절이 필요하다. 첫 차례의 결과가 경계이면 다음 후보로 권한다.
- deformable (Rope, Granular): 범위 밖 축이 정해진 평가 set 이 없다.
- collision: 측정 decoder 와 token cache 가 없고, DINO-WM 의 옮김이 보이지 않았다.

## 9 Predictions (Designer, 0절의 값을 본 뒤, Analyst 가 기록한다)

| # | Quantity | 예상 |
|---|---|---|
| 1 | PT-C (sand) 가 gate 를 넘는다 | 65 % |
| 2 | Push Sand 의 표시가 "PT-C 가 더 지킨다" | 30 % |
| 3 | PhyWorld seed 2, 3 이 모두 gate S 를 넘는다 | 45 % |
| 4 | PhyWorld rollout 의 두 seed 문장이 "PT-C 가 더 따라간다 (두 seed)" | 10 % |
| 5 | 4.3 이 "넓어진다" | 7 % |
| 6 | 4.3 이 "이득은 cloth_sim 의 크기에서만" (둘 다 다르지 않다나 덜) | 45 % |
| 7 | Cloth Move 의 표시가 "PT-C 가 더 지킨다" | 40 % |

- 까닭: cloth_sim 의 이득은 범위를 좁힌 조건 (mid4) 에서 큰 쪽에 나왔고, 아홉 크기에서는 판정이 아니었다. PhyWorld 의 seed 0, 1 은 rollout 에서 DINO-WM 보다 작거나 비슷했다. Push Sand 는 모양이 정해지지 않은 입자라 PT-C 의 token 마다의 p 가 따라가는 모양이 다르다.

## 10 Limits

1. dataset 마다 seed 가 적다 (PhyWorld 둘, ACWM 하나).
2. 기준 DINO-WM 은 dataset 마다 저장 run 하나이고 학습 card 가 다르다 (ACWM 은 RTX 3090 Ti 와 RTX 3090).
3. 이 dataset 들은 학습 범위를 좁히지 않았다. mid4 후속의 판정과 조건이 다르다.
4. 측정 decoder 는 기준 DINO-WM 의 decoder 다 (InD frame 으로 학습). V-read 가 OoD 를 그리는지 본다.
5. PhyWorld 는 PW-patch 의 recipe (tier 2) 라 batch 와 clip 이 cloth 의 C 와 다르다.
6. 결과가 넓어진다여도 dataset 셋의 축 셋이다. "모든 범위 밖 축" 으로 넓히지 않는다.

## 11 Requests

- Coder: ACWM token 을 host 에서 내는 길 (DINO-WM transform, DINOv2), PT-C 의 ACWM 학습 (cloth 의 PT-C code 에 dataset loader 만 새 file), ACWM 평가 (r(k), 기준 decoder, gate, V-read), PhyWorld 의 새 seed (PW-patch code, seed 인자), report (4절), 4.4 의 서술 표, 6절의 시험, 영상. 값 전에 알릴 것: ACWM 의 action 차원과 정규화, 학습 split, token 의 sha, bench.
- Engineer: 기준, code V, host 확인, 값 V. Hardware: 5절의 host, 받기, disk, bench. Analyst: 예측 1–7 의 기록, 봉인 script (새 run 의 값 전), 영상 분석.
- Designer: 값 전의 물음에 절로 답하고, V 와 봉인 뒤에 `result.md` 를 쓴다.

## 12 Answers before the values (2026-12-08T05:04:27 UTC, Analyst 의 물음 다섯과 Engineer 의 물음 셋, 새 run 의 값 전)

판정, 문턱, 예측은 바뀌지 않는다. 4.3 의 표에 칸 하나를 더하고, 읽기를 정한다.

### 12.1 Analyst

1. 4.3 의 가르지 못함: 첫 차례 둘 가운데 하나라도 "가르지 못함" 이면 4.3 의 말은 "가르지 못함" 이고, 읽은 표시를 dataset 마다 적는다. 다른 하나가 "다르지 않다" 나 "덜" 이면 그 dataset 의 경계 ("<그 dataset> 에서는 이득이 나오지 않았다") 는 적는다. 다른 하나가 "더" 이면 "<그 dataset> 에서는 나왔다 (<가르지 못함의 dataset> 은 가르지 못함)" 를 적고, 넓어진다고는 쓰지 않는다. Analyst 의 안과 같다.
2. PhyWorld 의 표시: 두 seed 문장의 이름 붙은 말을 쓴다. "PT-C 가 더 따라간다 (seed 하나, 예비, seed k 는 가르지 못함)" 와 "(seed 하나, 예비, seed k 는 gate S)" 도 4.3 에서 "더" 로 세고, 4.3 의 문장에 "(seed 하나, 예비)" 를 붙인다. "가르지 못함 (seed 사이에 다름)" 은 가르지 못함이다.
3. PT-C 행의 값: checkpoint 다섯 모두의 평균이다 (mid4 와 같은 법). gate 는 다섯 가운데 넷 이상이 넘어야 그 행을 읽는다.
4. ACWM 의 구간: 맞다. OoD group 을 먼저, InD group 을 다음에 뽑고, 같은 뽑기를 두 행의 모든 checkpoint 에 쓴다. dataset 마다, 양 (rollout, one step) 마다 `default_rng(0)` 을 새로 연다.
5. V-read: OoD group 의 (Enc-Dec pixel 의 step 4–12 합) ÷ (실제 OoD frame 의 같은 측정의 step 4–12 합) 이 0.70 아래면 읽지 않음이다. 맞다.

### 12.2 Engineer

1. V-repro 의 견줌: 10월의 r(k) 는 첫 frame 에서 끝까지 rollout 한 값이다. V-repro 는 host 에서 기준 DINO-WM 을 10월의 법 (첫 frame 에서 rollout, k = 1–12, 같은 InD 와 OoD group) 으로 한 번 따로 내어 저장 값과 견준다 (r 은 0.01 안, card 가 다르면 가장 큰 차를 적는다). 이 견줌은 decoder, 천과 모래의 측정, group 이 10월과 같은지를 본다. 판정의 R̄ 는 이 설계의 법 (실제 frame 0–3 뒤의 step 4–12) 으로 두 행 모두 낸다.
2. 작은 차의 step: 10월 Push Sand 의 규칙 (실제의 group 차가 patch 하나의 넓이보다 작은 step 은 retention 에서 뺌) 을 이 설계의 R̄ 에도 쓴다. 두 dataset (Push Sand, Cloth Move) 모두, 두 행에 같은 step 을 뺀다 (Enc-Dec 의 group 차로 정하므로 행과 상관없다). 남은 step 의 수를 적고, step 4–12 가운데 넷보다 적게 남으면 그 dataset 의 R̄ 은 "읽지 않음 (실제의 차가 작음)" 이다.
3. V-token 의 표본 64 frame:
   - ACWM (dataset 마다): InD 32 frame 은 `ind_test` 의 episode 0–7 의 frame 0, 20, 40, 60, OoD 32 frame 은 `ood_test` 의 episode 0–7 의 같은 frame 이다. 이 머신의 기준은 `acwm_ood_tokens` 에 같은 frame 이 있으면 그것, 없으면 이 머신에서 같은 code 로 낸 token 이다 (어느 쪽인지 적는다).
   - PhyWorld: ID 32 frame 은 ID 평가 video 의 앞 여덟의 frame 0, 8, 16, 24, fast 32 frame 은 fast 평가 video 의 앞 여덟의 같은 frame 이다. 기준은 PW-patch 의 token (host4 의 memmap) 의 같은 frame 이다.

## 13 Answers to the Coder's facts before the values (2026-12-08T06:07:02 UTC, Coder 의 사실 열, 새 run 의 값 전)

1–12절의 판정, 문턱, 예측은 바뀌지 않는다. Coder 가 알린 사실 (Push Sand 1–7, PhyWorld 8–10) 을 받는다. 물음 하나 (Push Sand 3) 에 답한다.

### 13.1 Push Sand: validation clips

- 정함: PT-C 의 trainer 가 학습 목록 안의 clip 을 `split_clips(n, seed)` 로 90 / 10 나누는 법을 바꾸지 않고 쓴다. 기준의 검증 episode 179 로 바꾸지 않는다.
- 까닭: 3절의 "바꾸지 않는 칸" 은 cloth mid4 의 C 와 같은 trainer 다. cloth 의 C 도 같은 법으로 학습 목록의 clip 90 % 로 배웠다. dataset 사이에 PT-C 의 학습 법이 같아야 "다른 dataset 에서도" 의 견줌이 된다.
- V-list 는 episode 단위로 읽는다: PT-C 가 clip 을 뽑는 episode 의 목록이 기준 DINO-WM 의 학습 split 1,605 episode 와 번호까지 같다. 검증 clip 은 그 episode 안에서 나온다.
- 한계 7 을 더한다 (10절): PT-C 는 기준의 학습 episode 의 clip 90 % 로 배우고, 기준 DINO-WM 은 그 episode 를 다 쓴다. PT-C 쪽의 학습 표본이 약 10 % 적다. 한 표본을 보는 횟수는 PT-C 가 약 85 번이라 cloth mid4 C 의 약 29 번보다 많다 (서술).

### 13.2 The other facts

- action (1): pose_next, raw frame 마다 4 차원, model step 마다 20 차원, 기준과 같은 정규화 (ind_train 1,784 episode 의 action, 검증 episode 포함). 3절의 "같은 정규화" 로 받는다.
- parameter 수 (5): action embedding 의 입력 폭이 30 에서 20 으로 바뀌어 cloth C 보다 100 적은 20,080,868 이다. data 가 정하는 칸이다. V-recipe 는 차가 −100 인지 본다.
- 짝 확인 (6): pusher 가 거의 돌지 않는 episode 둘 때문에 `lc6p_train` 의 action_pairing 이 cos yaw 열에서 passed false 를 낼 수 있다. 사슬의 조건 "적어도 한 차원에서 밀림이 보임" 으로 읽는다. 그 차원과 둘의 episode 번호를 run 기록에 적는다.
- R̄ 의 작은 차 규칙 (7): patch 넓이 256 px 로 받는다 (12.2 의 규칙).
- PhyWorld 의 학습 목록 (8): seed 마다 `split_clips(570,000, seed)` 의 90 % 다. V-list 의 "PW-patch 와 같다" 는 같은 법 (같은 함수, seed 만 다름) 으로 읽는다. 번호가 seed 0 과 같을 필요는 없다.
- PhyWorld 의 표준화 통계 (9): host4 의 `token_stats.npz` (PT-C seed 0 config 의 것) 를 쓴다. host2 가 낸 통계는 따로 남기고 차를 서술로 적는다.
- V-repro (10): host 의 DINO-WM step 60,000 의 one step (ID, fast) 이 host4 의 저장 값과 0.02 안이어야 한다. 10월의 저장 값과의 차는 서술로 적는다.

## 14 Card differences ignored (2026-12-08T09:18:22 UTC, 사용자의 말 (Lab 이 전함), Lab 의 결정, 새 run 의 값 전)

1–13절의 판정, 문턱, 예측은 바뀌지 않는다.

- 사용자의 말: (사용자 요청). Lab 은 이 말이 기전 실험 하나에 한정되지 않는다고 전했다 (기전 설계 44–45절과 같은 결정).
- 바꿔 읽는 줄 (그 절은 고치지 않는다):
  - 2절 끝의 "학습 card 가 다른 것을 판정 문장의 단서로 붙인다" 는 쓰지 않는다. 기준 DINO-WM 의 학습 card (ACWM 은 RTX 3090 Ti 와 RTX 3090, PhyWorld 는 기록 없음) 는 run 기록에만 적는다.
  - 10절 한계 2 의 "학습 card 가 다르다" 는 한계에서 뺀다. "dataset 마다 저장 run 하나" 는 남는다.
- 바뀌지 않는 것: 3절의 recipe 칸, 6절의 V-recipe, V-list, V-token, V-repro, V-read, V-decode. V-repro 와 12.2 의 "card 가 다르면 가장 큰 차를 적는다" 는 확인의 기록이라 남긴다. 판정 문장에는 card 를 적지 않는다.
- card 와 torch 의 판은 run 의 `run.json`, `env.txt` 와 Engineer 의 기록에 남긴다.

## 15 Deadline: PhyWorld seed 3 and Cloth Move removed (2026-12-08T11:58:35 UTC, 사용자의 말 (Lab 이 전함), Lab 의 결정, 새 run 의 값 전)

1–14절의 문턱은 바뀌지 않는다. 판정에 쓰는 seed 와 dataset 이 줄어 판정 문장의 꼴을 바꾼다.

- 사용자의 말 (2026-12-08, Lab 이 전함): (사용자 요청). 마감은 2026-12-09 다.
- PhyWorld PT-C seed 3: 학습 중에 멈췄고 그 값은 아무도 보지 않았다 (Lab). 판정에 쓰지 않는다.
  - PhyWorld 의 판정은 seed 2 하나로 낸다. 4.2 의 표시를 seed 2 의 값으로 내고, 문장에 "(seed 하나, 예비)" 를 붙인다. 4.2 의 "두 seed (2, 3) 의 문장" 과 12.2 의 두 seed 문장의 꼴은 쓰지 않는다.
  - seed 2 가 gate S 를 넘지 못하면 PhyWorld 는 "읽지 않음 (gate)" 이다 (4.3 의 마지막 줄).
  - seed 0, 1 은 1절의 노출대로 서술이다. 판정에 세지 않는다.
  - 예측 4 ("PT-C 가 더 따라간다 (두 seed)") 는 두 seed 의 꼴이 없어 "읽지 못함 (seed 3 을 뺌)" 이다.
- Cloth Move: 마감 안에 끝나지 않아 하지 않는다. 4.3 의 "Cloth Move 의 결과는 같은 성질의 다른 simulator 의 줄로 따로 적는다" 는 쓰지 않는다. 논문의 말은 4.3 의 표대로 첫 차례 둘 (Push Sand, PhyWorld) 로만 정한다.
- 한계에 더한다: 8. PhyWorld 는 seed 하나 (2) 이고, Push Sand 도 seed 하나 (0) 다. 두 dataset 의 문장 모두 "(seed 하나, 예비)" 다.

## 16 Pour Water added (2026-12-08T12:10:40 UTC, 사용자의 말 (사용자 요청) (Paper 와 Lab 을 거쳐), Lab 의 부탁, 새 run 의 값 전)

1–15절의 판정, 문턱, 예측은 바뀌지 않는다. 1절과 8절의 "Pour Water 는 판정 양과 gate 가 정해지지 않아 이번에는 하지 않는다" 를 이 절로 바꿔 읽는다.

### 16.1 Exposure

- 10월의 값을 안다 (`results/experiment_record.md` 7행과 그 절): 실제 마지막 frame 의 물 pixel 은 물 적음 1,384, 물 많음 2,407, 범위 안 1,970 이고, Enc-Dec 은 실제의 96–100 %, DINO-WM 의 rollout 은 물 적음 2,049, 물 많음 2,077 로 둘 다 범위 안의 값 (2,045) 근처였다. DINO-WM 의 옮김이 보인 dataset 이다.
- 새 PT-C 의 값은 아무도 모른다.

### 16.2 Rows

| 행 | 학습 | seed | card |
|---|---|---|---|
| PT-C (pour) | 새로 (3절의 바꾸지 않는 칸) | 0 (예비) | Hardware 가 정하는 remote host 의 RTX 3060 |
| DINO-WM (pour) | 없음, 저장 run `train_pw_h1f5` 를 평가만 (10월의 평가에 쓴 checkpoint, 검증 loss 가 가장 낮은 step 560k) | 저장 run 하나 | 평가만, 같은 card |

- data 가 정하는 칸 (3절의 표에 더함): frameskip 5 와 history 1 (기준 run 과 같음), 원본 300 frame 의 episode 에서 clip 13 (원본 61), action 은 기준 run 의 action 을 같은 정규화로, 학습 목록은 기준 run 의 학습 split 과 같은 episode (깨진 `episode_60`–`79` 를 뺀 `valid_episodes.json`), 표준화 통계는 그 학습 목록의 token 에서, token 은 host 에서 ACWM-Phys 의 mp4 를 같은 transform 과 DINOv2 로 다시 낸다. action 의 차원이 기준 run 에서 정해지지 않으면 Coder 가 hydra.yaml 과 dataset code 에서 읽어 값 전에 알린다.

### 16.3 Measurement

- 범위 밖 축: 컵의 처음 물 양. 범위 밖 group 은 물 적음과 물 많음 (ACWM-Phys 의 OoD test) 이다. 범위 안은 InD test 다.
- 읽는 도구: 10월 `hanbin5/water` branch 의 평가가 쓴 물 pixel 측정 (기준 DINO-WM run 의 decoder 로 그린 frame 에서 물의 색 mask 를 세는 법, `pw.json` 을 낸 code) 을 쓴다. 10월 기록에 두 측정 (화면 전체, 상자 띠) 이 있다. 판정은 상자 띠 (상자에 부은 물) 로 낸다. 까닭: 이 축에서 바뀌는 것은 상자로 옮겨 간 물의 양이고, 화면 전체는 컵 안의 물도 함께 센다. 화면 전체는 서술이다. Coder 가 그 code 의 자리와 sha, 두 mask 의 정의를 값 전에 알린다. code 가 없거나 상자 띠의 정의가 없으면 화면 전체로 판정하고 그것을 적는다.
- 양: 4.1 의 retention r(k) 와 같은 꼴. r(k) = (OoD group 평균 − InD 평균) 의 예측 물 pixel ÷ 같은 차의 Enc-Dec 물 pixel, k 는 model step. R̄ = k = 4–12 의 평균 (rollout, 실제 frame 0–3 뒤). 물 적음과 물 많음을 따로 낸다. 판정은 물 많음 (큰 쪽) 으로 내고, 물 적음은 둘째로 적는다.
- gate (InD, 두 행 모두): 4.1 의 G1–G3 를 물 pixel 로 바꿔 쓴다. (G1) InD 의 Enc-Dec 물 pixel 이 실제의 0.90–1.10 배. (G2) InD 의 rollout 물 양 오차 e = \|ln(P_roll ÷ P_EncDec)\| 의 step 4–12 평균 0.10 이하. (G3) InD 의 one step token 오차 E1 (copy 로 나눔) 0.80 이하. PT-C 는 checkpoint 다섯 가운데 넷 이상.
- V-read: OoD group 마다 Enc-Dec 물 pixel 이 실제의 0.70 배 이상 (10월 96–100 %). 넘지 못하면 그 group 은 "읽지 않음 (V-read)".
- 작은 차의 규칙: 4.1 과 12.2 의 법을 쓴다 (차가 작은 step 은 뺌, 넷 아래면 읽지 않음). 차의 문턱은 Coder 가 알린 mask 의 넓이에 맞춰 Push Sand 와 같은 법으로 정한다.
- 표시: 4.1 의 표 (0.10, 0.05) 를 D = R̄(PT-C) − R̄(DINO-WM) 에 쓴다.

### 16.4 What the paper may say, and the deadline

- 4.3 의 표는 첫 차례 둘 (Push Sand, PhyWorld) 로 정하고 바뀌지 않는다. Pour Water 의 결과는 "같은 ACWM-Phys 의 다른 양 (물)" 의 줄로 따로 적는다: "물의 양에서도 PT-C 가 <더 지킨다 / 다르지 않다 / 덜 지킨다> (seed 하나, 예비)".
- 마감 (2026-12-09T02:00Z) 안에 PT-C (pour) 의 학습과 평가가 끝나지 않으면: 마감의 보고에는 "Pour Water 는 마감 뒤에 끝남" 을 적고 판정을 내지 않는다. 끝난 뒤에 이 절의 규칙으로 판정하고 result 의 새 절로 적는다. 판정 규칙은 마감 뒤에도 바뀌지 않는다.
- 우선순위: 마감 1–3 순위와 긴 rollout 설계 다음이다 (Lab).

### 16.5 Checks and predictions added

- 6절의 V-recipe, V-list, V-token, V-repro, V-decode 를 Pour Water 에도 쓴다. V-repro 는 기준 DINO-WM 을 host 의 평가 code 로 다시 평가한 마지막 frame 의 물 pixel 이 10월 값 (`pw.json`) 과 맞는지 (pixel 상대 0.02 안) 다.
- 예측 (Designer, 16.1 을 본 뒤, Analyst 가 기록): 10. PT-C (pour) 가 gate 를 넘는다 55 %. 11. 물 많음에서 "PT-C 가 더 지킨다" 25 %. 12. 마감 안에 판정이 나온다 20 %.

## 17 Pour Water: clip starts and the measurement window (2026-12-08T12:23:38 UTC, Coder 2 의 물음 (Lab 이 전함), 새 run 의 값 전)

1–16절의 판정은 바뀌지 않는다. 16.3 의 측정 창과 gate 의 창을 이 절로 바꿔 읽는다.

- 사실 (Coder 2): 지금의 clip 시작 (원본 0–64) 에는 붓는 장면이 없다. 상자 띠의 물은 model step 20 (원본 100) 근처에서야 끝 수준의 10 % 에 닿는다. 10월의 측정은 원본 250 이상의 frame (`FILL_FROM`) 에서 냈다.
- Q1, 학습 clip 의 시작: 원본 0–239 의 모든 시작으로 한다 (기준 DINO-WM 의 slicer 와 같은 범위). data 가 정하는 칸으로 받는다. 까닭: 시작의 범위는 episode 의 길이 (원본 300) 와 clip 의 길이 (원본 61) 가 정하고, cloth (원본 65 frame) 에서 시작이 0–3 이었던 것도 같은 법이다. step 61,170, batch 8 과 나머지 recipe 칸은 바뀌지 않는다.
- Q2, 측정 창: 실제 frame 0–3 뒤 60 step 을 rollout 한다 (model step 4–63). R̄ 은 model step 50–59 (원본 250–295) 의 r(k) 평균이다. 10월의 양과 같은 창이라 V-repro 가 10월의 값과 같은 양이 된다.
- gate 의 창 (16.3 을 바꿔 읽음): G1 은 InD 의 Enc-Dec 물 pixel 을 step 50–59 에서 본다. G2 는 InD 의 rollout 물 양 오차 e 의 step 50–59 평균이 0.20 이하 (긴 rollout 의 오차가 쌓이므로 긴 rollout 설계 5절의 G-long 과 같은 크기). G3 (one step 의 E1 ≤ 0.80) 은 step 4–59 의 one step 으로 낸다. V-read 와 작은 차의 규칙도 step 50–59 에서 쓴다.
- 한계에 더한다: 9. Pour Water 의 R̄ 은 50–59 step 의 긴 rollout 에서 내고, Push Sand 와 PhyWorld 는 짧은 창이다. 세 dataset 의 R̄ 은 같은 창의 양이 아니다. PT-C 는 자기 출력 7 step 으로 학습했으나 이 창은 그보다 훨씬 길다.
- V-token: 10월의 Pour Water token 저장본이 없어, 기준 token 을 이 머신에서 같은 함수로 새로 내고 host 의 token 과 견준다. 받는다.
- 마감: 학습이 2026-12-08T17:00Z 에 시작하면 00–01Z 에 끝나 16.4 의 "마감 뒤" 의 줄을 쓸 가능성이 크다.

## 18 Push Sand evaluated on one host (2026-12-08T12:25:50 UTC, Engineer 의 의견 (Lab 이 전함), Push Sand 의 판정 전)

1–17절의 판정, 문턱은 바뀌지 않는다. 2절의 "기준의 평가는 PT-C 와 같은 host 의 같은 card 에서 다시 한다" 를 14절 (card 차이 무시) 로 풀어 읽는다.

- Push Sand 의 두 행 (DINO-WM sand, PT-C sand) 과 V-repro 를 모두 한 host (host0, RTX 3060) 에서 평가한다. PT-C sand 를 학습한 host 와 달라도 된다. 평가 host 와 card 는 run 기록에 적는다. 판정 문장에는 적지 않는다.

## 19 Pour Water: facts from Coder 2, and one correction (2026-12-08T12:32:38 UTC, Coder 2 의 알림, 새 run 의 값 전)

1–18절의 판정, 문턱은 바뀌지 않는다.

- step 의 범위: episode 는 model frame 0–59 (원본 0–295) 까지다. rollout 은 실제 frame 0–3 뒤 model step 4–59 의 56 step 이다. 17절의 "model step 4–63" 은 "4–59" 로 읽는다. R̄ 의 창 50–59 는 바뀌지 않는다.
- 측정 도구 (10월 `eval_pour_water.py`, 고치지 않고 부름): 물 mask 는 HSV 의 H 98–110, S > 70, V > 100. 상자 띠는 224 px 에서 x 87–193, y 140–187 (넓이 4,982 px), 화면 전체는 50,176 px. 작은 차의 문턱에 쓰는 patch 넓이는 256 px 이다. 받는다.
- 고침: 16.2 의 기준 checkpoint "검증 loss 가 가장 낮은 step 560k" 는 틀렸다. 그 값은 실험 기록의 933k step 학습 model 의 값이다. 기준 DINO-WM 은 `train_pw_h1f5` 의 epoch 6 (`model_6`) 이고, 10월의 평가가 쓴 checkpoint 다 (`results/acwm_phys/pour_h1f5.json` 의 ckpt_epoch).
- V-repro: 10월의 값은 `results/pour_water/h1f5_ep6.json` 의 `m3_fill` 이다. model 의 물 pixel (`model_px`) 을 상대 0.02 로 견준다. 실제와 Enc-Dec 의 값은 기록만 한다 (실험 기록 표의 Enc-Dec 열은 다른 model 의 값이라 견주지 않는다).

## 20 Evaluation on any free GPU during the deadline (2026-12-08T12:57:36 UTC, 사용자의 말 (Lab 이 전함), Lab 의 결정, 새 값 전)

앞 절의 판정, 문턱은 바뀌지 않는다. 사용자의 말: (사용자 요청).

- 마감 (2026-12-09T02:00Z) 동안 평가와 학습을 같은 card 종류에서 하라는 줄 (2절의 '기준의 평가는 PT-C 와 같은 host 의 같은 card', 18절) 을 쓰지 않는다. 평가는 비는 GPU (RTX 3090 Ti, RTX 3090, RTX 3060) 에서 한다. card 는 run 기록에만 적는다.
- code, decoder 쌍 (나 측정 도구), episode, checkpoint 가 같은지의 확인은 바뀌지 않는다.
- 한계에 더한다: 같은 견줌 안의 두 행이 다른 card 에서 평가될 수 있다. card 사이의 차는 token 의 상대 1e-3 안팎으로 표시의 문턱보다 훨씬 작다고 보지만, 이 시험 안에서 확인하지 않았다.

## 21 Push Sand R-TF, only if a card is free (2026-12-08T16:33:14 UTC, 사용자의 말 (Paper 와 Lab 을 거쳐), Lab 의 결정, 새 run 의 값 전)

1–20절의 판정, 문턱은 바뀌지 않는다. 사용자의 말: (사용자 요청).

- 행 (서술): Push Sand 의 R-TF. PT-C (sand) 와 같은 꼴과 recipe (3절) 에서 학습 방식만 teacher forcing 으로 바꾼 행이다 (기전 설계 27절의 R1 과 같은 법). seed 0.
- 하는 조건: 다른 실험의 card 를 밀어내지 않고 비는 card 가 있을 때만 한다 (Lab). 마감 (2026-12-09T04:00Z) 안에 학습과 평가가 끝나지 않으면 "마감 뒤" 로 적고, 끝나면 같은 법으로 새 절을 쓴다.
- 읽기: 4.1 의 gate (G1–G3, E1 은 cloth mid4 의 `e1_of` 법), V-read, R̄, 표시를 DINO-WM (sand) 대비로 낸다. 서술이고 판정에 쓰지 않는다. 4.3 의 논문의 말 (PT-C 의 dataset 문장) 은 바뀌지 않는다. PT-C (sand) 는 gate 를 넘지 못했으므로 (result 2절) R-TF 대 PT-C 는 서술 값만 적는다.
- 범위 안 크기 치우침: 기전 설계 60.4 와 같은 b 를 InD 에서 낸다 (서술).

## 22 Pour Water: the deadline line read as 04:00Z (2026-12-09T01:49:54 UTC, 사용자의 말 (Lab 이 전함), Lab 의 결정, Pour Water 의 값 전)

1–21절의 판정, 문턱, 예측은 바뀌지 않는다. 16.4 의 마감 줄 하나를 이 절로 바꿔 읽는다.

- 사실: 16.4 는 마감이 2026-12-09T02:00Z 일 때 썼다. 그 뒤 사용자가 마감을 2026-12-09T06:00Z (15:00 KST) 로 늦추고, run 은 04:00Z 까지 끝내고 04–06Z 에 판독과 result 를 하라고 했다 (Lab 이 전함, 여러 양 설계 14.2 와 LDR 설계 20절에 적힌 말과 같음). 16.4 는 이 말 뒤에 고치지 않았다.
- 정함: 16.4 의 "마감 (2026-12-09T02:00Z) 안에 PT-C (pour) 의 학습과 평가가 끝나지 않으면" 을 "2026-12-09T04:00Z 안에 끝나지 않으면" 으로 읽는다. 학습과 평가가 04:00Z 안에 끝나면 16절의 규칙 (R̄, G1–G3, V-read, 작은 차, 4.1 의 표시) 으로 판정하고, 넘기면 16.4 대로 마감의 보고에 "Pour Water 는 마감 뒤에 끝남" 을 적는다.
- 예측 12 ("마감 안에 판정이 나온다", 20 %) 는 숫자를 바꾸지 않고, "마감" 을 04:00Z 로 읽는다. 예측은 02:00Z 를 전제로 했으므로, 결과 칸에 "04:00Z 로 읽음 (22절)" 을 함께 적는다.
- 노출: Designer 는 Pour Water 의 평가 값 (PT-C (pour) 와 DINO-WM 의 R̄, gate) 을 보지 않았다. Lab 의 message 에서 "평가는 host4 에서 끝났고 아직 이 머신으로 가져오지 않았다" 는 사실만 보았다.

## 23 Narrative caveats on the original ACWM tests: contact and early overflow (2026-12-09T06:26:54 UTC, sand_acwm_match 33절과 water_acwm_match 12절의 원본 사실, Lab 의 부탁)

- 1–22절의 판정, 문턱은 바뀌지 않는다. 결과 (result 1–5절) 도 바뀌지 않는다. 서술의 단서 둘을 더한다.
- Push Sand (result 1–2절, 판정은 읽지 않음 (PT-C 의 gate), 서술 값 R̄ PT-C 0.383, DINO-WM 0.392): 원본에서 밀대가 모래에 닿는 episode 의 비가 ind 0.81, ood (2 배) 0.99 다 (sand_acwm_match 31–32절의 법, Coder0). 범위 밖 시험에서는 양과 함께 접촉도 늘어, R̄ (ood 대 ind) 에는 양의 차와 접촉의 차가 함께 섞인다. 서술 값을 쓰는 곳에 "원본의 범위 밖 시험은 접촉도 많다 (0.99 대 0.81)" 를 붙인다.
- Pour Water (result 4–5절, 물의 양: 가르지 못함): 원본 물 많음 group 은 frame 0 에 컵 밖 물방울이 화면 물 pixel 의 5.6 % (중앙값) 다 (ind 0–0.3 %, water_acwm_match 12절). 범위 밖 시험에서 양과 함께 처음 넘침도 바뀐다. 판정 문장에 "원본의 물 많음 시험은 처음부터 컵 밖 물이 있다 (5.6 %)" 를 붙인다.
- 이 단서들은 값을 본 뒤에 적는 서술이고 판정을 바꾸지 않는다.

## 24 Pour Water early-fill descriptive check (영상을 본 뒤 세운 물음, 서술) (2026-12-09T09:27:42 UTC, 사용자의 관찰 (Paper 와 Lab 을 거쳐), 판정 밖)

1–23절의 판정 (물 많음 R̄ 가르지 못함, 물 적음 PT-C 가 더 지킨다) 과 문턱은 바뀌지 않는다. 이 절은 이미 저장된 평가 출력 (`runs/ptc_other/pour/eval/`) 에서 사용자의 영상 관찰을 숫자로 적는 서술 항목이다 (사후 분석이라 판정으로 쓰지 않는다).

### 24.0 Motivation and exposure

- 사용자의 관찰 (Paper 와 Lab 을 거쳐): (사용자 요청). Paper 는 `high_episode_1` 에서 DINO-WM 이 step 5 부터 상자 아래에 물 층을 그리고 step 15 (물줄기가 닿기 전) 에 상자가 차는 반면, PT-C 는 물줄기가 닿은 뒤에 찬다고 확인했다.
- 지금 판정 양 R̄ (step 50–59) 은 붓기가 끝난 뒤의 물 양만 보므로, 붓기 전에 상자가 미리 차는 현상을 잡지 못한다. 이 절은 그 현상을 모든 평가 episode 에서 숫자로 확인한다.

### 24.1 Definitions (CPU, 저장 평가 npz 만 사용)

- 입력: `runs/ptc_other/pour/eval/DINOWM_pour.npz` 와 `PTC_pour_s0_e26..30.npz` 의 상자 띠 물 pixel `px/band/<real|encdec|roll>/<ind|low|high>` (model step k = 4–59).
- episode 마다 붓기 시작 step `t_pour`:
  - 기준 끝 물 양 `B_end` = 그 episode 의 Real 상자 띠 물 pixel 의 step 50–59 평균.
  - 문턱 `θ_ep = max(100, 0.10 × B_end)` (224 화면 상자 띠 pixel, 100 px 는 빈 상자의 작은 잡음을 거르는 하한, 0.10 × B_end 는 17절의 붓기 시작 기준). 같은 episode 의 Real, Enc-Dec, 두 model 모두에 같은 `θ_ep` 를 쓴다.
  - `t_pour(X)` = step 4–59 가운데 `B_X(k) ≥ θ_ep` 인 가장 이른 step k. 끝까지 넘지 못하면 "문턱 미도달" 으로 따로 센다.
- 양 1 (이른 채움 `P_early` 와 정규화 비 `r_early`):
  - `t_pour(Real) ≥ 5` 인 episode 마다 (붓기 전 창 `k = 4 .. t_pour(Real) − 1` 이 비지 않음; 제외된 episode 수를 group 마다 적음),
  - `P_early(X)` = `k = 4 .. t_pour(Real) − 1` 의 상자 띠 물 pixel 평균, `r_early(X) = P_early(X) ÷ B_end`.
  - PT-C 는 episode 마다 다섯 checkpoint 의 평균을 먼저 낸다.
  - group 마다 (InD, 물 적음, 물 많음) Real, Enc-Dec, DINO-WM, PT-C 의 평균을 적고, 짝 차 `Δ_early = P_early(PT-C) − P_early(DINO-WM)` 와 `Δ_r = r_early(PT-C) − r_early(DINO-WM)` 의 95 % 구간을 episode 짝 bootstrap (`default_rng(0)`, 10,000 번) 으로 낸다 (음수면 PT-C 가 미리 차는 양이 적음).
- 양 2 (채움 시점 차 `Δt_pour` 와 이른 채움 episode 비 `S_early`):
  - `t_pour(Real)` 과 `t_pour(X)` 가 모두 유한한 episode 에서 `Δt_pour(X) = t_pour(X) − t_pour(Real)` 의 group 평균과 중앙값 (음수면 Real 보다 일찍 참). "문턱 미도달" episode 수는 따로 적는다.
  - `S_early(X)`: `t_pour(Real) ≥ 5` 인 episode 가운데 `t_pour(X) ≤ t_pour(Real) − 3` (원본 15 frame 이상 먼저 참) 인 비 (PT-C 는 다섯 checkpoint 의 평균). `t_pour(X) < t_pour(Real)` (1 step 이상 먼저) 의 비도 함께 적는다.
- 도구 확인 (`V-early-read`): group 마다 Enc-Dec 의 `P_early` 평균이 100 px 아래이고 `|t_pour(Enc-Dec) − t_pour(Real)|` 의 중앙값이 1 step 이하인지 함께 적는다 (decoder 자체가 물을 미리 그리지 않음을 확인).
- 서술이므로 판정 문장은 바꾸지 않고, 결과는 `result.md` 의 새 절로 덧붙인다. 같은 두 양의 값 전 검증은 `20261209_water_acwm_match` 22절에 등록한다.

## 25 Pour Water R-TF seed 0: testing teacher forcing on long-horizon water pouring (2026-12-09T10:23:33 UTC, 사용자의 말 (Paper 와 Lab 을 거쳐), Lab 의 부탁, 새 run 의 값 전)

1–24절의 판정, 문턱, 예측은 바뀌지 않는다. 4.3절과 16.4절의 PT-C 판정 문장도 바뀌지 않는다. 이 절은 우리 model 을 PT-C 에서 R-TF (같은 PT-C 꼴, teacher forcing) 로 바꿀지 정하기 위한 ACWM Pour Water 시험 (`R-TF (pour)`, seed 0) 의 조건, 값 전 판정 규칙 (`R̄` 와 이른 채움), 범위 안 치우침 단서, 예측을 더한다.

### 25.0 Why, and exposure

- 사용자의 말 (Paper 와 Lab 을 거쳐, 2026-12-09): `(사용자 요청)` (높은 우선순위).
- 노출 (이미 기록된 결과):
  - ACWM Pour Water (`result.md` 4–5절): PT-C (pour) 와 DINO-WM (`train_pw_h1f5` epoch 6) 모두 gate 를 넘었고, 물 많음 (`high`, step 50–59) `R̄` 는 PT-C 0.055 대 DINO-WM 0.094 (D −0.039, 가르지 못함), 물 적음 (`low`) 은 PT-C 0.343 대 DINO-WM 0.207 (D +0.136, PT-C 가 더 지킨다) 이었다.
  - 24절의 이른 채움 서술 수치 (`P_early`, `r_early`, `S_early`) 와 `R-TF (pour)` 의 값은 아직 보지 않았다.
  - cloth 긴 rollout (`../20261208_long_rollout/result.md` 6–8절): R1 (R-TF, 세 seed) 은 9 step (W1) 은 통과했으나 10–25 step (W2) 에서 세 seed 모두 범위 안 gate (G-long, e ≤ 0.20) 를 넘지 못했다.
- 핵심 물음: 56 step 긴 rollout (step 50–59 평가) 과 붓기 전 빈 상자 유지 (이른 채움 억제) 가 동시에 요구되는 ACWM Pour Water 에서, teacher forcing (`R-TF`) 이 PT-C 만큼 범위 안 gate, 끝 물 양 유지 (`R̄`), 이른 채움 억제를 지켜내는가.

### 25.1 The row (단일 독립 변수: 학습 방식)

- 행 이름: `R-TF (pour)` (seed 0, 예비).
- 독립 변수 (`PT-C (pour)` seed 0 과 다른 단 하나): 학습 때 clip 13 안의 frame k = 4–10 을 예측하는 방식만 자기 출력 7 step rollout 에서 teacher forcing 으로 바꾼다 (step k 마다 실제 frame k − 1 의 (q, p) 를 입력으로 넣어 frame k 의 (q, p) 를 맞춤, 기전 설계 27.1절의 R1 과 동일).
- 고정 조건 (`PT-C (pour)` seed 0 과 동일, 16–19절): 같은 `valid_episodes.json` 학습 목록, 같은 clip 시작 범위 (원본 0–239), 같은 표준화 통계, 같은 network 꼴과 (q, p) loss 무게, 같은 61,170 step, batch 8, lr 5e-5 warmup 611 뒤 cosine, fp32, checkpoint `e26..e30` 다섯. 처음 weight 와 batch 차례가 `PT-C (pour)` seed 0 과 bit 같다 (`V-pair-pour-tf`).
- 평가 도구와 창 (17절, 19절과 동일): 기준 DINO-WM (`train_pw_h1f5` epoch 6) 의 decoder, 10월 `eval_pour_water.py` 의 HSV 물 mask 와 상자 띠, 실제 frame 0–3 뒤 step 4–59 rollout (56 step), `R̄` 창 step 50–59, `V-read ≥ 0.70`, 작은 차 256 px 규칙.
- gate (17절과 동일): InD 에서 G1 (step 50–59 Enc-Dec 0.90–1.10 배), G2 (step 50–59 rollout 오차 e ≤ 0.20), G3 (step 4–59 one step E1 ≤ 0.80), checkpoint 다섯 가운데 넷 이상.
- card 규칙: 14절, 20절 (card 차이 무시) 을 따라 비는 GPU 에서 학습과 평가를 실행하고 card 와 host 는 run 기록에만 적는다.

### 25.2 Pre-value verdict rules (seed 하나, 예비)

두 판정을 따로 낸다. 하나는 끝 물 양 유지 (`R̄`), 다른 하나는 붓기 전 이른 채움 억제다.

1. 끝 물 양 유지 `H-tf-pour-R` (step 50–59, 상자 띠 `R̄`, 물 많음 `high` 판정, 물 적음 `low` 둘째):
   - 양: `D = R̄(R-TF) − R̄(PT-C)` (짝 bootstrap, 12.1절과 동일). 같은 표에 `R-TF 대 DINO-WM` 도 적는다.
   - 표시 (4.1절 문턱: 0.10, 0.05): "R-TF 가 더 지킨다" (`D ≥ +0.10`, 아래 끝 > 0), "다르지 않다" (`|D| < 0.05`, 구간 `−0.10 … +0.10` 안), "R-TF 가 덜 지킨다" (`D ≤ −0.10`, 위 끝 < 0), 그 밖은 "가르지 못함". gate 를 못 넘으면 `"읽지 않음 (R-TF 의 gate)"`.
   - `H-tf-pour-R` 참: `high` 표시가 "R-TF 가 더 지킨다". 거짓: "다르지 않다" 또는 "R-TF 가 덜 지킨다". 가르지 못함: 그 밖.
   - 교체 유지 관점 (`H-tf-pour-R-hold`, `high` 와 `low` 각각): "R-TF 가 더 지킨다" 또는 "다르지 않다" 이면 유지, "R-TF 가 덜 지킨다" 또는 gate 실패면 못 미침, 그 밖은 가르지 못함.
   - 23절 단서: `high` 문장에 `"원본의 물 많음 시험은 처음부터 컵 밖 물이 있다 (5.6 %)"` 를 붙인다.
2. 이른 채움 억제 `H-tf-pour-early-hold` (값 전 사전 등록, 24.1절과 `water_acwm_match` 22절의 식):
   - 양 (24.1절과 동일): episode 마다 `B_end = mean(Real[50..59])`, `θ_ep = max(100, 0.10 × B_end)`, `t_pour(X)`, 자격 episode (`t_pour(Real) ≥ 5`), 붓기 전 창 `k = 4 .. t_pour(Real) − 1` 의 평균 물 pixel `P_early(X)` 와 정규화 비 `r_early(X) = P_early(X) ÷ B_end`, 채움 시점 차 `Δt_pour(X)`, 3 step 이상 이른 채움 비 `S_early(X)` (1 step 이상 `S_early_1step` 함께).
   - 도구 확인 (`V-early-read`): `Enc-Dec` 의 `P_early` 평균 < 100 px, `median(|t_pour(Enc-Dec) − t_pour(Real)|) ≤ 1` step, 자격 episode 비율 ≥ 0.80.
   - 주 견줌 (`high` 판정, `ind`·`low` 와 `R-TF 대 DINO-WM` 은 서술): `Δ_r = r_early(R-TF) − r_early(PT-C)` (episode 짝 bootstrap, `default_rng(0)`, 10,000 번, 95 %).
   - 표시 (두 행 모두 gate 와 `V-early-read` 통과 시):
     - "R-TF 가 더 미리 그린다": `Δ_r ≥ +0.10`, 아래 끝 > 0.
     - "R-TF 가 덜 미리 그린다": `Δ_r ≤ −0.10`, 위 끝 < 0.
     - "다르지 않다": `|Δ_r| < 0.05`, 구간 `−0.10 … +0.10` 안.
     - 그 밖은 "가르지 못함".
   - `H-tf-pour-early-hold` ("R-TF 가 PT-C 만큼 이른 채움을 억제한다", `high`):
     - 참: 표시가 "다르지 않다" 또는 "R-TF 가 덜 미리 그린다".
     - 거짓: 표시가 "R-TF 가 더 미리 그린다".
     - 가르지 못함: 그 밖 (또는 gate · `V-early-read` 실패).

### 25.3 Companion clue: in-range water bias b and movement ratio m (서술, 단서 규칙)

- 범위 안 치우침 `b_ind(W)` (기전 설계 60.4절, 여러 양 설계 38.3절의 꼴): `ind_test` 상자 띠에서 `b_ind(W) = 창 W 안 k 의 평균 ln(P_roll(k) ÷ P_EncDec(k))` (부호 있음, `exp(b)` 배 함께) 를 창 `20–29`, `35–44`, `50–59` 마다 `R-TF`, `PT-C`, `DINO-WM` 셋 모두에서 계산한다.
- 움직임 비율 `m(W)` (여러 양 설계 38.3절의 식, 표준화 전 DINOv2 token 공간): 창 `4–12`, `20–29`, `35–44`, `50–59` 마다 `R-TF` 와 `PT-C` 의 `m(W)` 와 copy `R̄` 를 함께 적는다.
- 단서 규칙 (값 전): `H-tf-pour-R` 에서 "R-TF 가 더 지킨다" 가 나오고 step 50–59 에서 `b_ind(R-TF) > 0` 이며 `b_ind(R-TF) > b_ind(PT-C)` 이면 `"범위 안에서 물을 크게 그리는 치우침과 가르지 않음"` 을, `m(50–59) < 0.5` 이면 `"덜 움직여 양이 남는 것과 가르지 않음"` 을 판정 문장에 붙인다.

### 25.4 Checks and predictions added

- 시험: `V-tf` (frame 4 loss 가 `PT-C (pour)` 와 bit 같고 frame 5 부터 실제 입력), `V-pair-pour-tf` (`PT-C (pour)` seed 0 과 학습 방식·시각·card 만 다르고 처음 weight 와 batch 차례 bit 같음), `V-early-read` (25.2).
- 예측 (Designer, 25.0 을 본 뒤, Analyst 가 기록; 1–7, 10–12 다음 번호 13–17):

| # | Quantity | 예상 |
|---|---|---|
| 13 | `R-TF (pour)` 가 gate (step 50–59 G2 ≤ 0.20 포함) 를 넘는다 | 30 % |
| 14 | `H-tf-pour-R` (`high` `R̄`) 참 ("R-TF 가 더 지킨다") | 10 % |
| 15 | `H-tf-pour-early-hold` 참 (gate 와 `V-early-read` 통과 + `R-TF` 가 `high` 에서 `PT-C` 만큼 이른 채움 억제) | 15 % |
| 16 | gate 통과 조건부로, `R-TF (pour)` 의 `ind_test` step 50–59 `b_ind` 가 양수이고 `PT-C` 보다 크다 | 65 % |
| 17 | `R-TF (pour)` 의 `high` `S_early` 가 `PT-C` 보다 크다 (서술 포함) | 60 % |

- Designer 의 까닭: Pour Water 는 56 step 긴 rollout 이다. cloth 긴 rollout 에서 R1 세 seed 모두 10–25 step (W2) 의 G-long (0.20) 을 넘지 못했으므로 50–59 step 의 G2 통과 확률을 낮게 본다 (예측 13–15). teacher forcing 은 1 step 학습이라 긴 rollout 에서 양수 치우침과 이른 채움 증가가 나타날 가능성이 높다 (예측 16–17).
- 비용 어림: 학습 3–5 시간 (RTX 3060 / 3090, teacher forcing 이라 PT-C 의 절반 안팎, 3–4 GiB), 평가 0.5 시간 (0 CU).
- 요청: Coder 는 `R-TF (pour)` 학습·평가 (`early_fill` 과 `b_ind`, `m` 포함, 기존 통과 file 수정 금지), Engineer 는 code V 와 값 V, Hardware 는 실행, Analyst 는 예측 13–17 기록과 봉인 읽기 및 영상 비교 (`GT | PT-C | R-TF`, InD 3 + high 5 + low 3).

## 26 Three gaps in 25: which group the m note reads, a PT-C gate failure, and the low-group values (2026-12-09T12:11:45 UTC, Engineer 의 code V (기록 44절, 8a4c6a2a) 와 Lab 의 물음, R-TF (pour) 의 값 전)

1–25절의 판정, 문턱, 예측 13–17 은 바뀌지 않는다. 25절에서 정하지 않은 두 곳을 정하고, 25.0 의 글 하나를 고친다. R-TF (pour) 의 값은 아무도 보지 않았다.

### 26.1 The m note reads the group of the mark (25.3)

- 정함: `m(50–59) < 0.5` 의 단서를 붙일지는 "R-TF 가 더 지킨다" 가 나온 group 의 `m(50–59)` 로 본다. `high` 의 `H-tf-pour-R` 문장에는 `high` 의 m, `low` (둘째) 의 문장에는 `low` 의 m 을 쓴다.
- `ind` 의 m 과 다른 창 (4–12, 20–29, 35–44) 의 m 은 서술로 같은 표에 적고, 단서를 붙이는 데 쓰지 않는다.
- 까닭: 단서가 막으려는 것은 "그 group 에서 R-TF 가 덜 움직여 끝 물 양이 남아 보이는 것" 이다. 표시와 같은 group 의 움직임을 보아야 그 물음에 답한다.
- b 의 단서도 25.3 대로 `ind` 의 `b_ind(50–59)` 를 쓴다 (범위 안 치우침이라 `ind` 다). 바뀌지 않는다.

### 26.2 A PT-C gate failure (25.2)

- 사실: PT-C (pour) seed 0 은 이미 gate 를 넘었다 (result 4–5절). 같은 평가 출력을 쓰므로 이 경우는 생기지 않는다고 본다. 평가를 다시 돌려 PT-C 가 gate 를 넘지 못하면 다음과 같이 적는다.
- 정함: 짝인 PT-C 가 gate 를 넘지 못하면 `H-tf-pour-R`, `H-tf-pour-R-hold`, `H-tf-pour-early-hold` 를 모두 `"읽지 않음 (PT-C 의 gate)"` 로 적는다. "가르지 못함" 으로 적지 않는다.
- 까닭: "가르지 못함" 은 두 행을 읽었으나 차가 문턱 사이에 있을 때의 표시다. 짝을 읽을 수 없으면 견줌 자체가 없다. R-TF 가 gate 를 넘지 못한 경우는 25.2 대로 hold 를 "못 미침" 으로 적는다 (교체할 행이 기준을 넘지 못함).
- `V-early-read` 를 넘지 못한 group 은 25.2 대로 `H-tf-pour-early-hold` 를 `"읽지 않음 (V-early-read)"` 로 적는다 (water_acwm_match 22.1 과 같은 말).

### 26.3 Correction to the exposure line of 25.0

- 25.0 의 "물 적음 (`low`) 은 PT-C 0.343 대 DINO-WM 0.207 (D +0.136, PT-C 가 더 지킨다)" 의 두 값은 Designer 의 잘못이다. result 4.1 의 값은 PT-C 0.127, DINO-WM −0.009 다 (D +0.136 [+0.083, +0.190] 은 같다).
- 이 줄은 노출 기록이고 규칙과 예측에 쓰지 않았다. 판정과 예측 13–17 은 바뀌지 않는다.

## 27 Three more cells from the v2 report: R-TF gate and early-hold, V-read and hold, both gates (2026-12-09T12:14:35 UTC, Coder1 의 v2 보고 (`pour_rtf_report_v2.py` b888cfdd) 와 Lab 의 물음, R-TF (pour) 의 값 전)

1–26절의 판정, 문턱, 예측 13–17 은 바뀌지 않는다. 25–26절이 정하지 않은 칸 셋을 정한다. R-TF (pour) 의 값은 아무도 보지 않았다.

### 27.1 Rule

- 읽지 못하는 까닭이 있으면 표시 대신 `"읽지 않음 (<까닭>)"` 을 적는다. "가르지 못함" 은 두 행을 모두 읽었는데 차가 문턱 사이에 있을 때만 쓴다 (26.2 와 같은 뜻).
- 하나 다른 경우: R-TF 의 gate 실패는 교체할 행이 기준을 넘지 못한 결과라 `H-tf-pour-R-hold` 를 "못 미침" 으로 적는다 (25.2, 26.2 와 같다).

### 27.2 The three cells

| 경우 | H-tf-pour-R | H-tf-pour-R-hold | H-tf-pour-early-hold |
|---|---|---|---|
| (a) R-TF 만 gate 실패 | 읽지 않음 (R-TF 의 gate) | 못 미침 | 읽지 않음 (R-TF 의 gate) |
| (b) 그 group 의 V-read 실패 (Enc-Dec ÷ 실제 < 0.70) | 읽지 않음 (V-read) | 읽지 않음 (V-read) | 그 group 의 이른 채움은 V-early-read 로 본다 (26.2) |
| (b') 작은 차의 규칙으로 남는 step 이 넷 아래 | 읽지 않음 (작은 차) | 읽지 않음 (작은 차) | 같음 |
| (c) 두 행 모두 gate 실패 | 읽지 않음 (두 행의 gate) | 읽지 않음 (두 행의 gate) | 읽지 않음 (두 행의 gate) |

- (a) 의 까닭: 이른 채움 `r_early` 는 rollout 그림에서 낸다. gate 를 넘지 못한 행의 그림은 범위 안에서도 물 양이 맞지 않아 붓기 전 상자 pixel 의 뜻이 정해지지 않는다. 교체의 결론은 R-hold 의 "못 미침" 이 이미 낸다.
- (b) 의 까닭: V-read 는 측정 도구가 그 group 의 물 양을 읽는지 보는 확인이다. 도구가 읽지 못하면 두 행의 차도 읽을 수 없다. V-read 는 행과 상관없이 group 마다 정해지므로 R-TF 와 PT-C 에 같다.
- (c) 의 까닭: 기준 행 (PT-C) 이 gate 를 넘지 못하면 견줌이 없다 (26.2). R-TF 의 실패도 함께 적기 위해 까닭을 "두 행의 gate" 로 쓴다. PT-C (pour) seed 0 은 이미 gate 를 넘었으므로 (result 4–5절) (c) 와 PT-C 만의 실패는 생기지 않는다고 본다.
- 차례: gate → V-read → 작은 차 → V-early-read. 앞의 까닭이 있으면 뒤의 확인은 적지 않는다.
- 판정 문장에는 읽지 않은 까닭을 적고, 서술 표에는 읽은 값 (gate 를 넘지 못한 행의 R̄ 과 r_early 포함) 을 함께 적는다.

## 28 "다르지 않다" when an interval end is exactly ±0.10 (2026-12-09T12:18:23 UTC, Engineer 의 기록 (50–51절) 과 Lab 의 물음, R-TF (pour) 의 값 전)

- 1–27절의 판정, 문턱, 예측은 바뀌지 않는다.
- 정함: "다르지 않다" 의 구간 조건 "−0.10 … +0.10 안" 은 끝을 넣지 않는다 (아래 끝 > −0.10 이고 위 끝 < +0.10). 구간 끝이 정확히 −0.10 이나 +0.10 이면 "다르지 않다" 가 아니다. `|D| < 0.05` 도 끝을 넣지 않는다. R̄ 의 표시 (25.2 의 1) 와 이른 채움 `Δ_r` 의 표시 (25.2 의 2) 에 같다.
- 까닭: 이 설계의 앞 판독 (`po_read_v5`) 과 여러 양 설계의 계산이 같은 법 (끝 제외) 이다. 두 판독이 같은 법을 쓰게 한다.

## 29 Pour Water seed 1: the PT-C and R-TF pair, and reading two seeds (2026-12-09T21:01:52 UTC, Lab 의 물음 (비는 RTX 3090 둘), seed 1 의 값 전)

1–28절의 판정, 문턱, 예측은 바뀌지 않는다. 이 설계에는 Pour Water 의 seed 1 이 없었다. 이 절이 seed 1 의 짝과 두 seed 의 읽기를 정한다.

- 노출: Designer 는 Pour Water 의 seed 0 판정 (result 4–7절: PT-C 대 DINO-WM, R-TF 대 PT-C) 을 보았다. seed 1 의 값은 없다.

### 29.1 The pair (a)

- 행: `PT-C (pour)` seed 1, `R-TF (pour)` seed 1. 두 행을 함께 학습한다.
- recipe: 두 행 모두 seed 0 의 같은 행과 같다 (16–19절, 25.1). 바뀌는 칸은 seed 하나다 (처음 weight 와 batch 차례).
- `V-pair-pour-tf` (25.4) 는 seed 1 끼리 본다. `R-TF (pour)` seed 1 의 config 가 `PT-C (pour)` seed 1 과 학습 방식 칸 하나만 다르고, 처음 weight 와 batch 차례가 bit 같으며, frame 4 의 loss 항이 bit 같다 (`V-tf`).
- card 는 run 기록에 적는다 (RTX 3090).

### 29.2 Two-seed reading (b)

- 행의 값: seed 마다 R̄ (checkpoint 다섯의 평균) 을 내고, 행의 값은 gate 를 넘은 seed 의 평균이다. 구간은 12.1 의 짝 bootstrap 을 같은 뽑기로 모든 행, seed, checkpoint 에 쓰고 seed 평균을 뽑기마다 낸다. DINO-WM 은 기준 run 하나 (`train_pw_h1f5` epoch 6) 다.
- 표시 (4.1 의 문턱과 28절의 끝 제외에 seed 조건을 더함, 여러 양 설계 36.2 와 같은 꼴):
  - "R-TF 가 더 지킨다": D ≥ +0.10, 아래 끝 > 0, R-TF 의 작은 seed 값 > PT-C 의 큰 seed 값.
  - "R-TF 가 덜 지킨다": D ≤ −0.10, 위 끝 < 0, R-TF 의 큰 seed 값 < PT-C 의 작은 seed 값.
  - "다르지 않다": |D| < 0.05, 구간이 −0.10 … +0.10 안 (끝 제외), 같은 seed 번호끼리의 차가 모두 |·| < 0.10.
  - 그 밖은 가르지 못함.
- 다시 읽는 판정: `H-tf-pour-R` (물 많음), `H-tf-pour-R-hold` (물 많음, 물 적음), `H-tf-pour-early-hold` (물 많음). 문장에 "(두 seed)" 를 붙인다. seed 0 의 판정 (result 6–7절) 은 지우지 않고 새 절로 나란히 적는다.
- 이른 채움: `r_early` 는 episode 마다 행의 seed 와 checkpoint 의 평균이고 Δ_r 은 episode 짝 bootstrap (25.2) 이다. 표시에 같은 seed 조건을 더한다 ("더 미리 그린다" 와 "덜 미리 그린다" 는 seed 값이 겹치지 않아야 하고, "다르지 않다" 는 같은 seed 끼리의 차가 0.10 안).
- gate 는 seed 마다 본다 (17절). 한 행의 seed 1 만 gate 를 넘지 못하면 그 행의 값은 seed 0 이고 다른 행은 두 seed 의 평균이며, 판정에 "(seed 1 은 gate)" 를 붙인다 (여러 양 설계 44절과 같은 법). R-TF 가 두 seed 모두 gate 를 넘지 못하면 27.2 (a) 대로다. PT-C 가 두 seed 모두 넘지 못하면 26.2 대로다.
- 25.3 의 단서 (b_ind, m) 는 seed 평균의 b 와 m 으로 보고, seed 마다의 값과 조건을 서술로 적는다 (여러 양 설계 44절과 같은 법).
- V-read, 작은 차, `V-early-read` 는 Enc-Dec 와 실제에서 나오므로 seed 와 상관없다. seed 0 의 값을 쓴다.

### 29.3 What stays on seed 0 (c)

- 16.4 의 PT-C 대 DINO-WM 판정 ("물의 양", result 4–5절) 은 seed 0 으로 남는다. PT-C 두 seed 대 DINO-WM 의 값은 서술로 같은 표에 적는다.
- 예측 10–17 은 seed 0 으로 읽은 대로 남는다. seed 1 로 다시 읽지 않는다.
- 24절의 이른 채움 서술 (PT-C 대 DINO-WM) 은 seed 0 으로 남는다.

### 29.4 GPU kind (d)

- 학습 card 의 차이는 14, 20절대로 무시한다. RTX 3090 에서 학습해도 된다. 두 행을 같은 종류의 card 에서 학습하면 짝의 조건이 더 깨끗하다 (권함, 규칙은 아님).
- 평가는 seed 0 과 같은 종류의 card (RTX 3060) 에서 한다. 까닭: 보고는 모든 행의 Enc-Dec 와 실제 pixel 이 DINO-WM 평가 file 의 것과 같은지 (차 0) 확인한다 (보고 v4 의 `encdec_max_abs_px_vs_DINOWM`). 다른 종류의 card 에서 decoder 를 실행하면 이 값이 0 이 아닐 수 있다. 3060 이 비지 않아 3090 에서 평가하면, Engineer 가 그 차를 먼저 계산해 Lab 에 알리고 Lab 이 정한다.

## 30 Seed 1 also changes the clip split (2026-12-09T21:04:38 UTC, Coder1 의 사실 (Lab 이 전함), seed 1 의 값 전)

- 사실 (Coder1): `lh_common.split_clips(n, seed)` 는 seed 를 따른다. seed 1 은 seed 0 과 다른 90 % 의 clip 으로 학습하고 다른 10 % 로 검증한다. cloth 의 seed 들도 그랬다. 시험 set (ind, low, high) 은 split 과 상관없다.
- 정함: 29.1 의 "바뀌는 칸은 seed 하나다 (처음 weight 와 batch 차례)" 에 학습·검증 clip 의 나눔을 더한다. 이 나눔은 seed 의 한 부분으로 보고 seed 사이의 차에 포함된다. `valid_episodes.json` 의 episode 목록과 clip 시작 범위 (25.1) 는 seed 0 과 같다.
- 짝의 조건: `PT-C (pour)` seed 1 과 `R-TF (pour)` seed 1 은 같은 seed 라 같은 나눔을 쓴다. `V-pair-pour-tf` 가 이것도 확인한다 (나눔의 clip 목록이 bit 같음). 나눔에서 나오는 다른 칸 (표준화 통계를 학습 clip 에서 내면 그 값) 도 짝의 두 행에 같아야 한다.
- 1–29절의 판정, 문턱, 예측은 바뀌지 않는다.

## 31 Pour Water seed 2: a replacement seed for both rows (2026-12-10T10:46:01 UTC, Lab 의 결정, seed 1 의 gate 결과 뒤, seed 2 의 값 전)

1–30절의 판정, 문턱, 예측은 바뀌지 않는다. 이 설계에는 gate 를 넘지 못한 seed 를 바꾸는 글이 없었다 (result 8.0). 이 절이 Pour Water 의 seed 2 를 정한다.

- 노출과 때: 이 규칙은 seed 1 의 gate 결과 (두 행 모두 0 / 5, PT-C 는 G3, R-TF 는 G2) 와 seed 1 의 서술 값 (result 8.2) 을 본 뒤에 정했다. seed 2 의 값은 아직 없다. Designer 는 seed 0 과 seed 1 의 모든 값을 보았다.
- 까닭 (Lab): 같은 행 안의 seed 차 (물 많음 R̄ 에서 PT-C 0.446, R-TF 0.519) 가 seed 0 의 D (−0.293) 보다 크다. seed 0 판정이 다른 seed 에서도 남는지 보려면 seed 하나가 더 필요하다.

### 31.1 The pair (a)

- 행: `PT-C (pour)` seed 2, `R-TF (pour)` seed 2. config 는 seed 0, 1 의 같은 행과 같고 seed 칸만 2 다 (29.1). 30절대로 학습·검증 clip 의 나눔도 seed 2 를 따른다.
- `V-pair-pour-tf` 를 seed 2 끼리 본다 (29.1, 30절: 학습 방식 칸 하나만 다름, 처음 weight, batch 차례, clip 나눔이 bit 같음, frame 4 의 loss 항이 bit 같음).
- 이 머신의 card 에서 학습한다 (RTX 3090 Ti, RTX 3090). Colab 을 쓰지 않는다 (0 CU). 학습 card 의 차이는 14, 20, 29.4 절대로 무시하고 run 기록에 적는다.
- seed 3 은 없다.

### 31.2 Gate and reading (b)

- gate 는 seed 마다 17절의 G1–G3 이다 (G1 0.90–1.10, G2 ≤ 0.20, G3 ≤ 0.80, checkpoint 다섯).
- seed 1 은 두 행 모두 gate 로 빠진다 (result 8절). 판정에 쓰는 seed 는 0 과 2 다.
- 한 행의 seed 2 가 gate 를 넘으면 그 행의 값은 seed 0 과 2 의 평균이다. 29.2 의 표시 조건 (seed 값이 겹치지 않음, 같은 seed 번호끼리의 차) 에서 "seed 1" 을 "seed 2" 로 읽는다.
- 두 행 모두 seed 2 가 넘으면 판정은 두 seed (0, 2) 판정이다. 꼬리는 "(두 seed: 0, 2; seed 1 은 gate)" 다.
- 한 행만 넘으면 29.2 의 한 행 규칙 (여러 양 설계 44절의 법) 을 쓴다. 넘은 행은 두 seed 평균, 다른 행은 seed 0 이다. 같은 seed 번호끼리의 차는 seed 0 으로만 본다. 꼬리는 "(seed 2 는 <행> 만 gate 를 넘음; seed 1 은 gate)" 다.
- 두 행 모두 넘지 못하면 result 8절의 seed 0 판정이 남는다. 꼬리는 "(seed 0 만; seed 1, 2 는 gate; 두 seed 확인이 아니다)" 다.
- 다시 읽는 판정은 29.2 와 같다 (`H-tf-pour-R`, `H-tf-pour-R-hold`, `H-tf-pour-early-hold`). 이른 채움, 25.3 의 단서, V-read 는 29.2 의 법대로다. seed 0 의 판정 (result 6절) 과 seed 0 만의 판정 (result 8절) 은 지우지 않고 새 절로 나란히 적는다.
- 29.3 은 바뀌지 않는다. 예측 10–17 과 PT-C 대 DINO-WM 판정은 seed 0 으로 남는다.

### 31.3 Card for the evaluation (c)

- 두 행의 seed 2 평가는 이 머신의 RTX 3090 (GPU 1) 이나 RTX 3090 Ti (GPU 0) 에서 한다. 79절 덧붙임의 같음 규칙 (band pixel 칸은 상대 5e-2 또는 5 px) 과 84절의 limits 문장을 쓴다.
- 79절의 card 확인은 RTX 3090 에서만 했다. RTX 3090 Ti 에서 평가하면 Engineer 가 먼저 그 card 에서 DINO-WM 을 다시 만들어 host4 의 RTX 3060 file 과 견준다 (82절과 같은 법). 그 확인을 통과해야 seed 2 의 값을 읽는다. 한 행의 checkpoint 다섯은 한 card 에서 평가한다.
- seed 1 과 달리 seed 2 의 값은 판정에 들어간다. 79절에서 card 는 판정 양을 2e-4 안에서 움직였다. 표시를 정하는 조건 (D 와 0.10, 0.05, 구간 끝과 0, ±0.10, seed 값의 겹침, gate 문턱) 가운데 하나가 문턱에서 1e-3 안이면, 표시 옆에 "(card 차 안)" 을 적고 Lab 에 알린다. 그 표시는 Lab 이 정한다.

### 31.4 GPU hours and place (d)

- seed 0, 1 의 학습 log (`log.jsonl`, RTX 3060): 61,170 step, sec_per_step 중앙값 0.388–0.390 (PTC_pour_s0, PTC_pour_s1, RTF_pour_s1), 한 run 6.6 시간, gpu_peak 3.7 GiB. R-TF 와 PT-C 의 속도는 같다.
- 이 머신의 같은 network 와 step 수 (`train_runs/multi_amount/PTC_water_*`, 61,170 step): 0.151–0.163 s/step. 이것으로 보면 한 run 은 2.6–2.8 시간이다. 다른 학습 옆에서 실행하면 더 느릴 수 있으므로 위 끝은 0.25 s/step (4.3 시간) 으로 잡는다.
- 평가 (seed 1 의 기록, Engineer 82–83절): PT-C 약 15 분, R-TF 와 motion 약 20 분. 보고는 CPU 몇 초다.
- 합: 학습 2 run × 2.6–4.3 시간 = 5.2–8.6 GPU 시간, 평가 약 0.6 GPU 시간.
- 자리: psa stage 4 가 끝나 card 둘이 비는 13:15Z (Lab 의 예상) 에 두 학습을 두 card 에 하나씩 함께 시작한다. 학습은 15:55Z–17:35Z 에 끝나고, 평가와 보고는 그 뒤 1 시간 안이다.
- Hardware 가 볼 것 (판정 규칙은 아님): Pour store (`train_tokens.npy`, 39.8 GB) 는 지금 HDD 의 archive 사본 하나다 (INDEX 의 "하나 남은 사본"). 이 머신의 RAM 은 46 GB 다. 처음 1,000 step 의 sec_per_step 이 0.30 을 넘으면 store 의 자리 (SSD 사본) 를 Lab 과 정한다. 사본을 만들면 sha (`b773fc43`) 를 확인한다. archive 사본은 지우지 않는다.

### 31.5 Predictions (seed 2 의 값 전)

| # | Quantity | 예상 |
|---|---|---|
| 18 | PT-C (pour) seed 2 가 gate 를 넘는다 | 55 % |
| 19 | R-TF (pour) seed 2 가 gate 를 넘는다 | 45 % |
| 20 | 두 행 모두 넘고, 두 seed (0, 2) 의 `H-tf-pour-R` 표시가 "R-TF 가 덜 지킨다" 다 | 20 % |

- 까닭: seed 0 은 두 행 모두 넘었고 seed 1 은 두 행 모두 넘지 못했다. R-TF 는 seed 0 에서도 G2 가 0.170–0.183 으로 문턱 0.20 에 가까웠다. 예측 20 은 두 seed 조건 (seed 값이 겹치지 않음) 이 seed 차 0.4–0.5 앞에서 맞기 어렵다는 것을 넣었다.

### 31.6 Chain

- Coder: seed 2 의 학습과 평가 launcher (seed 인자만 2, 바뀌지 않은 runner), 두 seed (0, 2) 보고 (31.2 의 꼬리와 세 경우). 통과한 file 은 고치지 않고 새 이름으로 낸다.
- Engineer: 학습 전 `V-pair-pour-tf` (seed 2), 학습 끝 확인, 31.3 의 card 확인, 보고의 값 V.
- Analyst: 봉인 읽기를 seed 2 의 값 전에 준비한다 (31.2 의 세 경우).
- Hardware: 31.4 의 자리와 store 확인.

## 32 Two gaps in 31: a diverging seed 2, and which conditions raise "(card 차 안)" (2026-12-10T10:58:47 UTC, Coder1 의 물음과 Lab 의 결정, seed 1 의 gate 결과 뒤, seed 2 의 값 전)

1–31절의 판정, 문턱, 예측은 바뀌지 않는다. 이 절의 두 규칙은 seed 1 의 gate 결과를 본 뒤, seed 2 의 값이 나오기 전에 정했다.

### 32.1 A seed 2 that diverges (a)

- seed 2 의 학습이 발산하면 그 행은 gate 를 넘지 못한 것으로 센다. 발산은 loss 가 유한하지 않거나 학습의 멈춤 규칙이 학습을 멈춘 경우다. 그 행은 31.2 대로 "seed 0 만" 이다. checkpoint 가 몇 개 저장되었어도 읽지 않는다.
- 다시 학습하지 않는다. 같은 seed 는 같은 run 을 되풀이한다. seed 3 도 없다 (31.1).
- (0, 2) 보고가 발산에서 멈추면 Lab 이 이 규칙을 손으로 적용한다. 보고 code 는 바꾸지 않는다.
- 한 행만 발산하면 다른 행의 seed 2 는 gate 로 따로 보고, 31.2 의 세 경우 가운데 맞는 것을 쓴다.

### 32.2 Which conditions raise "(card 차 안)" (b)

- 31.3 의 "(card 차 안)" 은 그 표시를 정하는 조건이 문턱에서 1e-3 안일 때만 센다. 조건이 반대쪽으로 넘어가면 표시가 바뀌는 경우다.
  - "R-TF 가 더 지킨다", "R-TF 가 덜 지킨다" (참 / 거짓을 정하는 표시): D 의 문턱 (±0.10) 과 쪽을 정하는 구간 끝 (더 지킨다는 아래 끝과 0, 덜 지킨다는 위 끝과 0).
  - "다르지 않다": |D| < 0.05 와 구간이 −0.10 … +0.10 안 (끝 제외).
  - "다르지 않다" 에서 0 에 가까운 구간 끝은 표시를 정하지 않는다. 그것 하나로 선 flag 는 버린다.
- Designer 의 덧붙임 (Lab 확인 필요): 29.2 의 seed 조건도 표시를 정한다. "더 / 덜 지킨다" 에서는 seed 값의 겹침, "다르지 않다" 에서는 같은 seed 끼리의 차 |·| < 0.10 이다. gate 의 문턱 (31.3) 은 seed 2 를 행에 넣을지 정한다. 이 셋이 1e-3 안이면 flag 를 센다.
- code 는 더 넓게 flag 를 세워도 된다. Lab 은 이 규칙으로 flag 를 읽는다.

## 33 Lab confirms the 32.2 addition; s2 evals on GPU 1 (2026-12-10T16:01:30 UTC, Lab 확인 lab 기록 16:00:19Z, seed 2 의 값 전)

1–32절의 판정, 문턱, 예측은 바뀌지 않는다.

- Lab 이 32.2 의 Designer 덧붙임을 seed 2 의 값이 나오기 전에 확인했다. "(card 차 안)" flag 를 세우는 조건은 32.2 의 첫 목록과 다음 셋이다:
  - 29.2 의 seed 조건: "더 / 덜 지킨다" 에서는 seed 값의 겹침, "다르지 않다" 에서는 같은 seed 끼리의 차 |·| < 0.10.
  - 31.3 의 gate 문턱: seed 2 를 행에 넣을지 정한다.
  - 이 가운데 하나라도 문턱에서 1e-3 안이면 flag 를 세운다. 32.2 의 "Lab 확인 필요" 는 이 확인으로 닫는다.
- 평가 card: 사용자가 Hardware 에 (사용자 요청) 라고 부탁했고 (lab 기록 15:59:33Z), Hardware 가 GPU 0 을 비우기로 했다. 두 s2 평가 (PT-C, R-TF) 는 모두 GPU 1 (RTX 3090) 에서 한다. 31.3 은 3090 Ti 의 평가에만 DINO-WM 견줌을 먼저 요구하므로, GPU 0 의 견줌은 필요 없다 (Engineer ptc_other 103절). 한 행의 checkpoint 다섯은 한 card 에서 평가하고, 79절의 덧붙인 같음 규칙과 84절의 한계 문장은 바꾸지 않고 쓴다.

## 34 How Lab decides the "(card 차 안)" marks (2026-12-10T18:12:40 UTC, Lab 의 결정 lab 기록 18:12:30Z, seed 2 의 값을 보기 전)

1–33절의 판정, 문턱, 예측은 바뀌지 않는다. 31.3 의 "그 표시는 Lab 이 정한다" 의 법을 적는다.

- 때: report_v2 (`runs/ptc_other/pour_s2/report_seeds02`) 는 18:12:02Z 에 돌았고, launcher 가 card_margin 항목 2 개를 세었다. Lab 은 그 항목과 values.json, tables.md 를 열지 않았다. 이 규칙은 어느 표시에 flag 가 붙었는지 누구도 보기 전에 lab 기록 에 적혔다 (18:12:30Z). Designer 도 s2 의 값을 보지 않고 이 절을 썼다.
- 규칙:
  1. 32.2 가 버리는 flag 는 버린다: "다르지 않다" 표시에서 구간 끝과 0 을 견준 것 (Engineer ptc_other 108절, 79611f55).
  2. 남은 flag 마다 문턱까지의 거리를 본다. 2e-4 는 79절에서 card 가 seed 0 의 판정 양을 움직인 범위다 (31.3).
     - 거리 > 2e-4 (그리고 1e-3 안): 표시는 바뀌지 않고, 옆에 "(card 차 안)" 을 적는다.
     - 거리 ≤ 2e-4: 표시는 가르지 못함이 된다. card 하나로 표시가 뒤집힐 수 있기 때문이다.
  3. gate 문턱의 flag 가 2e-4 안이면, 그 행을 s2 를 넣은 것과 뺀 것 두 가지로 읽는다. 뺀 쪽은 31.2 의 "seed 0 만" 이다. 두 읽기의 표시가 같을 때만 표시가 남고 ("(card 차 안)" 과 함께), 다르면 가르지 못함이다.
- Designer 의 덧붙임 (뜻을 하나로 하려고, Lab 확인 필요):
  - 한 표시에 flag 가 여럿이면 가장 엄한 결과를 쓴다 (하나라도 2 나 3 에서 가르지 못함이면 가르지 못함).
  - 표시가 이미 가르지 못함이면 2, 3 은 그 표시를 바꾸지 않는다. "(card 차 안)" 만 적는다.
  - 거리는 보고가 낸 반올림 전 값으로 계산한다. 반올림한 표의 값으로 다시 내지 않는다.

## 35 Lab confirms the three 34 additions (2026-12-10T18:14:59 UTC, Lab 확인, seed 2 의 값을 보기 전)

1–34절의 판정, 문턱, 예측은 바뀌지 않는다.

- Lab 이 34절의 Designer 덧붙임 셋을 적힌 대로 확인했다. 확인은 card_margin 항목을 누구도 열기 전에 lab 기록 에 적혔다. 34절의 "Lab 확인 필요" 는 이 확인으로 닫는다.
  - 한 표시에 flag 가 여럿이면 가장 엄한 결과를 쓴다.
  - 표시가 이미 가르지 못함이면 34절의 2, 3 은 그 표시를 바꾸지 않고 "(card 차 안)" 만 적는다.
  - 거리는 보고가 낸 반올림 전 값으로 계산한다.
- Designer 는 이 절을 쓸 때까지 s2 의 값과 card_margin 항목을 보지 않았다.

## Record

- 2026-12-08T04:59:11 UTC: 썼다 (사용자의 말 둘, Lab 의 부탁, Hardware 의 사실. 0절의 값을 본 뒤, 새 run 의 값 전).
- 2026-12-08T05:04:27 UTC: 12절을 더했다 (Analyst 의 물음 다섯: 4.3 의 가르지 못함, PhyWorld 의 두 seed 말, checkpoint 다섯의 평균, 구간, V-read. Engineer 의 물음 셋: V-repro 는 10월의 법으로 따로 내어 견줌, 작은 차의 step 을 뺌 (넷 아래면 읽지 않음), V-token 의 표본 frame. 새 run 의 값 전). 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `83d35ca90ff82246` 다.
- 2026-12-08T06:07:02 UTC: 13절을 더했다 (Coder 의 값 전 사실 열을 받음. Push Sand 의 검증 clip 은 trainer 의 90 / 10 clip 나눔을 바꾸지 않음, V-list 는 episode 단위, 한계 7. 새 run 의 값 전). 1–12절의 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `55cade26b76c00e1` 다.
- 2026-12-08T09:18:22 UTC: 14절을 더했다 (card 차이는 무시: 2절의 판정 단서와 한계 2 의 card 줄을 run 기록으로. 사용자의 말, Lab 의 결정, 새 run 의 값 전). 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `8afac8c5e9a3803e` 다.
- 2026-12-08T11:58:35 UTC: 15절을 더했다 (마감: PhyWorld seed 3 과 Cloth Move 를 뺌, PhyWorld 는 seed 2 하나의 문장. 사용자의 말 (Lab 이 전함), Lab 의 결정, 새 run 의 값 전). 앞 판은 sha256 `ee3e283013773eee` 다.
- 2026-12-08T12:10:40 UTC: 16절을 더했다 (Pour Water: PT-C seed 0 을 새로, DINO-WM train_pw_h1f5 를 평가만, 축은 컵의 처음 물 양, 도구는 10월 hanbin5/water 의 물 pixel (판정은 상자 띠), R̄ 과 G1–G3, V-read, 마감 뒤의 줄, 예측 10–12. 사용자의 말 (Paper 와 Lab 을 거쳐), Lab 의 부탁, 새 run 의 값 전). 1–15절의 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `11ab4ec82a0ba04a` 다.
- 2026-12-08T12:23:38 UTC: 17절을 더했다 (Pour Water: clip 시작은 원본 0–239 (data 칸), R̄ 은 60 step rollout 의 step 50–59, gate 의 창도 50–59 (G2 0.20), 한계 9, V-token 은 새로 냄. Coder 2 의 물음, 새 run 의 값 전). 판정은 바뀌지 않았다. 앞 판은 sha256 `dbd2675ea2c9a2f1` 다.
- 2026-12-08T12:25:50 UTC: 18절을 더했다 (Push Sand 의 두 행과 V-repro 를 host0 의 RTX 3060 한 곳에서 평가, host 는 run 기록에만. Engineer 의 의견, Push Sand 의 판정 전). 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `96c92f341cc98025` 다.
- 2026-12-08T12:32:38 UTC: 19절을 더했다 (Pour Water: rollout 은 step 4–59, mask 와 상자 띠의 정의, 기준 checkpoint 는 train_pw_h1f5 의 epoch 6 (16.2 의 560k 는 틀림), V-repro 는 m3_fill 의 model_px 상대 0.02. Coder 2 의 알림, 새 run 의 값 전). 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `38ab7d083b35c54d` 다.
- 2026-12-08T12:57:36 UTC: 20절을 더했다 (마감 동안 평가는 비는 GPU 에서, card 는 run 기록에만, 같음 확인은 그대로, 한계에 card 섞임. 사용자의 말, Lab 의 결정). 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `4e31f1d6353319a0` 다.
- 2026-12-08T16:33:14 UTC: 21절을 더했다 (Push Sand R-TF 를 card 가 빌 때만 서술 행으로, gate 와 R̄ 와 범위 안 치우침. 사용자의 말 (Paper 와 Lab 을 거쳐), Lab 의 결정, 새 run 의 값 전). 1–20절의 판정, 문턱은 바뀌지 않았다. 앞 판은 sha256 `761470f64cbc6f6d` 다.
- 2026-12-09T01:49:54 UTC: 22절을 더했다 (16.4 의 Pour Water 마감 02:00Z 를 04:00Z 로 읽음, 예측 12 는 숫자를 두고 04:00Z 로 읽음. 사용자의 말 (Lab 이 전함), Lab 의 결정, Pour Water 의 값 전). 1–21절의 판정, 문턱, 예측은 바뀌지 않았다. 앞 판은 sha256 `c284aab29416d3b6` 다.
- 2026-12-09T06:26:54 UTC: 23절을 더했다 (원본 ACWM 시험의 서술 단서: Push Sand 는 범위 밖에서 접촉도 많음 (0.99 대 0.81), Pour Water 물 많음은 frame 0 컵 밖 물 5.6 %. sand_acwm_match 33절과 water_acwm_match 12절의 사실, Lab 의 부탁). 1–22절의 판정, 문턱과 결과는 바뀌지 않았다. 앞 판은 sha256 `7159cb797884e135` 다.
- 2026-12-09T09:27:42 UTC: 24절을 더했다 (Pour Water 이른 채움 서술 항목: 영상을 본 뒤 세운 물음으로 판정 밖, t_pour 문턱 max(100, 0.10 × B_end), 양 1 이른 채움 P_early 와 r_early 및 짝 bootstrap, 양 2 채움 시점 차와 이른 채움 비 S_early, V-early-read. 사용자의 관찰, Lab 의 부탁). 1–23절의 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `d03c64dedc3b9b64` 다.
- 2026-12-09T10:23:33 UTC: 25절을 더했다 (ACWM Pour Water R-TF seed 0: PT-C 대 R-TF 단일 독립 변수, step 50–59 R̄ 판정 H-tf-pour-R 과 유지 관점, 값 전 이른 채움 판정 H-tf-pour-early-hold, 범위 안 치우침 b_ind 와 움직임 비 m 단서, 예측 13–17. 사용자의 말과 Lab 의 부탁, 새 run 값 전). 1–24절의 판정과 문턱은 바뀌지 않았다. 앞 판은 sha256 `c0d199bc64840379` 다.
- 2026-12-09T12:11:45 UTC: 26절을 더했다 (25절의 빈 곳: m 단서는 표시가 나온 group 의 m(50–59), PT-C 의 gate 실패는 세 판정 모두 읽지 않음 (PT-C 의 gate), V-early-read 실패의 말, 25.0 의 물 적음 값 고침 (0.127, −0.009). Engineer 의 code V 와 Lab 의 물음, R-TF (pour) 의 값 전). 1–25절의 판정, 문턱, 예측은 바뀌지 않았다. 앞 판은 sha256 `31e05190774b282a` 다.
- 2026-12-09T12:14:35 UTC: 27절을 더했다 (v2 보고에서 나온 칸 셋: R-TF 만 gate 실패면 early-hold 읽지 않음, V-read 와 작은 차 실패면 R 과 hold 읽지 않음, 두 행 모두 gate 실패면 세 판정 읽지 않음 (두 행의 gate), 확인의 차례. Coder1 의 v2 보고와 Lab 의 물음, R-TF (pour) 의 값 전). 1–26절의 판정, 문턱, 예측은 바뀌지 않았다. 앞 판은 sha256 `9b209502df74f7e7` 다.
- 2026-12-09T12:18:23 UTC: 28절을 더했다 ("다르지 않다" 의 구간 끝 ±0.10 은 넣지 않음, po_read_v5 와 같은 법. Engineer 의 기록과 Lab 의 물음, R-TF (pour) 의 값 전). 1–27절의 판정, 문턱, 예측은 바뀌지 않았다. 앞 판은 sha256 `e66143c3b317d2e1` 다.
- 2026-12-09T21:01:52 UTC: 29절을 더했다 (Pour Water seed 1: PT-C 와 R-TF 의 짝, V-pair-pour-tf 를 seed 1 끼리, 두 seed 읽기 (seed 조건, 끝 제외, H-tf-pour-R, hold, early-hold), gate 는 seed 마다, 단서는 seed 평균, PT-C 대 DINO-WM 판정과 예측 10–17 은 seed 0, 학습 card 는 무시하되 평가는 3060. Lab 의 물음, seed 1 의 값 전). 1–28절의 판정, 문턱, 예측은 바뀌지 않았다. 앞 판은 sha256 `fc3f0fead59d8945` 다.
- 2026-12-09T21:04:38 UTC: 30절을 더했다 (seed 1 은 학습·검증 clip 나눔도 바꾼다 (seed 의 한 부분), episode 목록과 시험 set 은 같음, 짝의 두 행은 같은 나눔과 그에서 나오는 칸을 쓰고 V-pair-pour-tf 가 확인. Coder1 의 사실, seed 1 의 값 전). 1–29절의 판정, 문턱, 예측은 바뀌지 않았다. 앞 판은 sha256 `4fe87aa30f505d0c` 다.
- 2026-12-10T10:46:01 UTC: 31절을 더했다 (Pour Water seed 2: PT-C 와 R-TF 의 바꿀 seed, 같은 config, 이 머신의 card, 0 CU, seed 3 없음, gate G1–G3, 판정 seed 0 과 2 (세 경우의 꼬리), 평가 card 와 79절 규칙, 3090 Ti 면 card 확인 먼저, 문턱 1e-3 안이면 Lab 이 정함, GPU 시간 5.2–8.6 + 0.6, 13:15Z 시작, store 확인, 예측 18–20. Lab 의 결정, seed 1 의 gate 결과 뒤, seed 2 의 값 전). 앞 판은 sha256 `fdcbe6437ef6b2f7` 다.
- 2026-12-10T10:58:47 UTC: 32절을 더했다 (31절의 빈 곳 둘: 발산한 seed 2 는 그 행의 gate 실패 (seed 0 만, 다시 학습 없음, 보고가 멈추면 Lab 이 손으로), "(card 차 안)" 은 표시를 정하는 조건에만 (D 문턱과 쪽을 정하는 구간 끝, 다르지 않다는 |D| < 0.05 와 ±0.10 안), seed 조건과 gate 문턱도 센다는 Designer 의 덧붙임 (Lab 확인 필요). Coder1 의 물음과 Lab 의 결정, seed 1 의 gate 결과 뒤, seed 2 의 값 전). 앞 판은 sha256 `522738618bf0f489` 다.
- 2026-12-10T16:01:30 UTC: 33절을 더했다 (Lab 이 32.2 의 Designer 덧붙임을 seed 2 의 값 전에 확인: 29.2 의 seed 조건과 31.3 의 gate 문턱도 1e-3 안이면 flag. 사용자의 부탁으로 GPU 0 을 비워 두 s2 평가는 GPU 1 (3090), GPU 0 견줌 필요 없음 (Engineer 103절)). 앞 판은 sha256 `4ef269a4645a22c9` 다.
- 2026-12-10T18:12:40 UTC: 34절을 더했다 (Lab 이 '(card 차 안)' 표시를 정하는 법, seed 2 의 값을 보기 전 (lab 기록 18:12:30Z): 32.2 가 버리는 flag 를 버림, 거리 > 2e-4 는 표시가 남고 ≤ 2e-4 는 가르지 못함, gate flag 는 s2 를 넣고 빼고 두 읽기가 같을 때만 남음. Designer 덧붙임 셋은 Lab 확인 필요). 앞 판은 sha256 `524e841cb15bcc32` 다.
- 2026-12-10T18:14:59 UTC: 35절을 더했다 (Lab 이 34절의 Designer 덧붙임 셋 (가장 엄한 결과, 이미 가르지 못함은 바꾸지 않음, 반올림 전 값) 을 확인, seed 2 의 값을 보기 전). 앞 판은 sha256 `40bd866f8496ea62` 다.
