## K6: DINO-WM 의 encoder (고정 DINOv2) 위의 LeHami predictor (2026-11-29T00:11:16Z 의 `date -u` 뒤, 사용자의 말, 값 전)

결정. 사용자가 "공 실험에서 DINO-WM에 lehami predictor도 붙여봐야 하는거 아니야?" 라고 했다 (2026-11-29, 위 시각 전). 사용자가 하자고 한 것이므로 먼저 한다. K6 의 값은 없다.

질문. K5 는 LeWM 의 encoder 를 고정하고 그 위에 LeHami predictor 를 학습했다. K6 은 DINO-WM 이 쓰는 고정 DINOv2 (ViT-S/14, 224 px) 위에 같은 predictor 를 둔다. 논문의 DINO-LeHami 와 같은 꼴이다. 같은 고정 encoder 위의 DINO-WM predictor (fast one step 4.00, pulled) 와 견줄 수 있다. 랩의 앞 측정에서 고정 DINOv2 CLS 위의 LeWM predictor 는 범위 안부터 실패했다 (ID one step 2.96, 2.42, 2.66). 그러나 같은 CLS 는 실제 frame 에서 공의 위치와 반지름을 잘 읽었다 (cross-fit xy RMSE ID 0.061, fast 0.067, 반지름 ID 1.081 대 참 1.08; `results/lewm_phyworld/frozen_dinov2/eval/eval_s0_cf.json`). 그러니 그 실패는 encoder 보다 predictor 쪽일 수 있다.

설정 (값 전).
- 입력 둘. (i) CLS token (384, 논문의 DINO-LeHami). (ii) patch token 196 개의 평균 (384, DINO-WM 의 token 을 vector 하나로 줄인 것, LC 의 DINO-WM probe 와 같은 꼴). 둘 다 이미 저장되어 있다 (`data_ssd/lewm_phyworld/dinov2_{train,eval}.npz` 의 `cls`, `patchmean`). encoder 는 고정이므로 저장된 feature 로 학습한다. 학습 file 에 둘이 다 있는지는 Coder 가 확인한다.
- 나머지는 K5 와 같다. projector (384 → 2048 → 96, LH-P 와 같은 꼴), q 96, SG p, arm A (MLP T) 와 B (quadratic T), Eq. 5 의 8 step self-fed loss, q 에만 건 SIGReg 0.25, lr 5e-5 의 warmup 611 step 뒤 cosine, 61,170 step, batch 32 × clip 14, seed 0 과 1. 표준화는 frozen_dinov2 의 LeWM 실험과 같게 한다 (학습 feature 의 통계).
- 평가. LH-P 와 같은 `eval_lehami.py`, `report_lehami.py` (판정 step 61,170) 와 K0 의 readout (입력 feature 와 q). report 에 DINO-WM 행과 frozen DINOv2 + LeWM predictor 행을 함께 둔다.
- 먼저 볼 것 (판정과 무관, 서술). 입력 feature 자체의 실제 frame readout 이 K0 의 G1 (fast 평균 ≥ 4.7, fast slope ≥ 0.7) 과 S (ID slope ≥ 0.8) 를 넘는지. 넘지 못해도 학습은 돌린다 (싸므로).

판정 규칙 (값 전). gate, 범위 밖 class, arm 판정은 LH-P 의 규칙 그대로다 (gate 1: 실제 frame fast 평균 ≥ 4.7, slope ≥ 0.7; gate 2: ID one step 2.30–2.70, slope ≥ 0.8; class pulled/follows/between; arm 판정은 두 seed 가 같을 때만). arm 은 입력과 predictor 의 짝 넷 (CLS-A, CLS-B, mean-A, mean-B) 이다.

가설 (값 전, 상상으로 세움).
- H-K6a, 범위 안. 넷 가운데 하나 이상이 두 seed 모두 gate 를 넘는다. 반박: 넷 모두 두 seed 가운데 하나 이상에서 gate 를 넘지 못한다. 짐작 약 45 % (같은 CLS 위의 LeWM predictor 가 범위 안부터 실패했다).
- H-K6b, 범위 밖. gate 를 넘은 B arm 은 두 seed 모두 follows 다 (K2, K5 의 B 와 같음). 반박: gate 를 넘은 B arm 이 두 seed 모두 pulled 다. 그 밖은 가르지 못함. gate 를 넘은 B arm 이 없으면 읽지 않는다. B arm 이 둘 다 넘으면 둘 모두 예측을 채워야 맞음, 둘 모두 반박을 채우면 반박이다. 짐작 약 60 %.
- 읽는 방식. 예측 조건을 채우면 맞음, 반박 조건을 채우면 반박, 그 밖은 가르지 못함.
- 덧붙임 (2026-11-29T00:12:22Z 의 `date -u` 뒤에 Analyst 의 물음으로 더함, 값 전). H-K6b 의 'gate 를 넘은 B arm' 은 H-K6a 처럼 두 seed 모두 gate 를 넘은 B arm 만이다. 한 seed 만 넘은 B arm 은 H-K6b 에서 세지 않고, 그 seed 의 class 를 값으로만 적는다. 두 seed 모두 넘은 B arm 이 없으면 H-K6b 는 읽지 않는다. 재현 (2026-11-29T00:27:33Z 의 `date -u` 뒤에 Coder 의 물음으로 더함, 값 전). K5 의 규칙 2 와 같게, K0 가 다시 읽은 q 를 K6 의 평가 file 과 견주는 재현을 step 61,170 checkpoint 마다 본다. 재현을 넘지 못한 run-seed 는 H-K6a 와 H-K6b 에서 gate 를 넘은 것으로도, 넘지 못한 것으로도 세지 않는다 (그 조건을 채우지 못한 것으로 센다). 그런 run 이 있으면 그 사실을 적는다.

다음 (제안, 값 전). gate 를 넘는 arm 이 나오면 같은 encoder 위의 DINO-WM predictor (4.00) 와 표로 견준다. 넷 모두 넘지 못하면 실패의 자리 (입력 feature 의 readout, q 의 readout, one step) 를 K0 의 꼴로 적고 멈춘다.

계산량 (어림). 저장 feature 로 학습하므로 encoder forward 가 없다. run 당 GPU 30–60 분 (L1 의 어림), 여덟 run. 평가는 run 마다 checkpoint 둘. 2 시간 넘는 run 은 없을 것으로 본다. GPU 자리는 Lab 이 정한다.

| Stage | Who | What |
|---|---|---|
| 기록 | Analyst | 값 전에 이 절의 sha256 |
| code | Coder | 저장 feature (cls, patchmean) 를 입력으로 하는 LeHami 학습 (K5 의 code 에서 encoder 자리를 feature 읽기로), chain, 평가와 report (DINO-WM 행, frozen DINOv2 + LeWM 행), 입력 feature 의 readout |
| check | Engineer | 기준을 code 전에, code, smoke, V |
| run | Hardware | Lab 의 자리대로 |
| 판정 | LeHami | V 뒤에 이 규칙대로 |

## K6 결과 (2026-11-29T02:10:03Z 의 `date -u` 뒤, Engineer 의 V 뒤, 값)

출처. `results/lehami_phyworld/k6_report/k6_report.json` (sha256 eb7c2222…) 과 `k6_report.md` (da3f4c0a…) 다. Engineer 가 `k6_report.py` (ef867960) 를 고치지 않고 돌렸다. V 는 Engineer check file `20261126_lehami_phyworld_check.md` 의 'K6 의 시작 확인, report, V' 절이다 (K6 여덟 행과 frozen DINOv2 + LeWM 세 행의 모든 칸이 같고, DINO-WM 행은 LH-P report 와 같음). 여덟 run 은 2026-11-29T00:34–02:03Z 에 run 당 16–20 분이었고, 학습과 평가는 run 마다 같은 card 다 (GPU 1 RTX 3090: CLS-A0, CLS-B0, mean-B0, CLS-B1, mean-B1; GPU 0 RTX 3090 Ti: mean-A0, CLS-A1, mean-A1). 재현은 여덟 모두 넘었다 (q 0 ULP, 값 차 0). 그래서 여덟 모두 가설에서 센다.

입력 feature 의 readout (서술). 고정 DINOv2 의 CLS 와 patch 평균은 실제 frame 에서 G1 과 S 를 넘는다 (CLS fast 평균 5.248, fast slope 1.009, ID slope 1.000; patch 평균 5.263, 1.007, 1.004). 여덟 run 의 q 도 모두 넘는다.

평가 (step 61,170, 참값 ID 2.50, fast 5.25, seed 0 과 1).

| run | ID one step | slope | gate | fast one step | slope | class | fast k=10 | large r ret. k=10 |
|---|---|---|---|---|---|---|---|---|
| DINO-WM (자기 predictor) | 2.49 | 1.00 | pass | 4.00 | −0.06 | pulled | 3.82 | 0.83 |
| 고정 DINOv2 CLS + LeWM predictor (s0, s1, s2) | 2.94, 2.42, 2.64 | 0.72, 0.83, 0.77 | FAIL 2, pass, FAIL 2 | 1.93, 1.68, 1.67 | −1.51, −1.36, −1.49 | pulled | 3.60, 3.08, 3.29 (frame 12) | 0.49, 0.48, 0.49 |
| K6 CLS-A | 2.38, 2.40 | 0.80, 0.79 | FAIL 2, FAIL 2 | 3.57, 3.50 | −0.12, −0.17 | pulled | 3.76, 3.54 | 0.97, 0.97 |
| K6 CLS-B | 2.47, 2.43 | 0.81, 0.81 | pass, pass | 4.49, 4.44 | 0.77, 0.77 | between | 4.29, 4.43 | 0.92, 0.97 |
| K6 mean-A | 2.44, 2.39 | 0.88, 0.86 | pass, pass | 3.38, 3.46 | −0.55, −0.44 | pulled | 3.38, 3.34 | 0.99, 0.97 |
| K6 mean-B | 2.48, 2.46 | 0.86, 0.85 | pass, pass | 4.69, 4.61 | 0.80, 0.82 | between | 3.80, 3.46 | 1.00, 0.99 |

arm 의 결과 (규칙 1, 두 seed 가 같을 때만). CLS-A gate 실패 (pulled), CLS-B gate 통과 between, mean-A gate 통과 pulled, mean-B gate 통과 between.

가설 (규칙대로의 판정).
- H-K6a 는 맞음이다. CLS-B, mean-A, mean-B 가 두 seed 모두 gate 를 넘었다. 이 세션의 짐작 (약 45 %) 보다 결과가 좋았다.
- H-K6b 는 가르지 못함이다. 두 seed 모두 gate 를 넘은 B arm (CLS-B, mean-B) 은 두 seed 모두 between 이다. follows (예측) 도 pulled (반박) 도 아니다. 짐작 (약 60 %) 은 갈리지 않았다.

해석.
- 고정 DINOv2 위에서도 LeHami 의 predictor 는 범위 안을 배운다. 같은 CLS 위의 LeWM predictor 는 세 seed 가운데 둘이 gate 2 를 넘지 못했고, LeHami 는 CLS-B 와 두 patch 평균 arm 이 두 seed 모두 넘었다. 입력 feature 가 실제 frame 의 속도를 담고 있었으므로 (readout), 앞의 실패는 predictor 쪽이었다고 읽는다.
- 범위 밖 fast 의 one step 은 같은 고정 DINOv2 위에서 predictor 에 따라 갈린다. LeWM predictor 1.67–1.93 (세 seed 가운데 둘은 범위 안 gate 2 를 넘지 못함), A (MLP T) 3.38–3.57 (CLS-A 는 두 seed 모두 gate 2 를 넘지 못함, mean-A 3.38, 3.46 은 통과), DINO-WM 의 자기 predictor 4.00, B (quadratic T) 4.44–4.69 (모두 통과) 다. 이 줄은 점 추정의 값만이고 predictor 사이의 구간은 내지 않았다 (2026-11-29T02:11:58Z 의 `date -u` 뒤에 Analyst 의 권고로 고침). B 의 fast slope 는 0.77–0.82 로 fast 안의 속도 차이도 따라간다. PhyWorld 에서 quadratic T 가 관성을 가장 잘 옮긴다는 읽기가 encoder 를 바꿔도 같은 쪽이다.
- 같은 B 꼴이라도 encoder 에 따라 범위 밖 값의 크기가 다르다. LeWM encoder 를 고정한 K5 B 는 5.82, 5.74 (follows) 였고, 고정 DINOv2 위에서는 4.44–4.69 (between) 다. predictor 의 꼴이 끌림의 방향을 정하고, latent 가 어떻게 놓였는지가 얼마나 옮겨지는지를 정한다고 읽는다 (해석, 이 값으로 기제를 확인한 것은 아님).
- 반지름의 rollout 유지 (large r, k=10) 는 K6 의 네 arm 이 0.92–1.00 으로 DINO-WM (0.83) 과 LeWM predictor (0.48–0.49) 보다 높다.

다음 (K6 절의 '다음' 대로). gate 를 넘은 arm 을 DINO-WM predictor 와 견준 표가 위다. 미리 적은 다음 단계는 더 없다. 새 방향은 Lab 과 사용자가 정한다.
