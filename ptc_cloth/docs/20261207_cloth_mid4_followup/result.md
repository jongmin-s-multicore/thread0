# Cloth mid4 follow-up: result

- 설계: `design.md` (sha256 `734210773f59e5c3`, 16절까지). 판정 규칙은 4절, 13절, 15절이고, Part 1 을 먼저 읽는 것은 16절이다.
- 이 file 은 뒤에 덧붙이기만 한다. Part 1 (C seed 0, 1, 2 와 기준 B) 을 먼저 쓰고, Part 2 (M) 와 Part 3 (mid2) 은 값이 나온 뒤 새 절로 덧붙인다 (16.4).

## Note: what was known before this file

1. 설계 때의 단서 (설계 머리말): 설계는 mid4 seed 0 의 값, 판정, 서술, 영상을 모두 본 뒤에 썼다. H-big (큰 쪽 세 크기 모두) 은 seed 0 의 값을 보고 세운 가설이라 판정은 seed 1, 2 로만 낸다 (4.2).
2. 설계 5.3 의 seed 0 단서 (Engineer 의 알림): Part 2 의 H-share 에서 M seed 0 은 판정에 세지만, C seed 0 과 기준 B 의 값은 M 의 학습 전에 이미 알려져 있었다. Coder 의 report 는 이 단서를 H-share 의 문장에 붙이지 않으므로 이 file 이 붙인다 (Part 2 의 절).
3. 노출의 단서 (Hardware 가 log 의 loss 줄을 출력함, 셋 모두 결과에 쓰지 않음):
   - mid4 seed 0 의 `stage1.log` 의 step 200–1,400 의 loss 줄 일곱 (설계를 쓰기 전, card 의 사실을 확인하며).
   - seed 0 을 다시 실행한 `check200.log` 의 step 200 의 loss 줄 (seed 0 의 같음 확인).
   - C seed 1, 2 의 `train.log` 의 step 600–1,400 의 loss 줄 (2026-12-07T05:0xZ, 학습 중).
   - 그 뒤 Hardware 는 정해진 칸만 뽑는 reader (`runs/lab/hardware/safe_read.py`) 로만 log 를 읽는다. Designer 도 설계를 쓰며 seed 0 학습 log 의 첫 줄과 마지막 두 줄을 읽었다 (설계 머리말).
4. Part 1 의 절 (아래 1절) 을 쓰기 전에 Designer 는 Analyst 와 Lab 의 알림 (Part 1 봉인 판독의 요지: H-big, H-mid4, 큰 쪽 세 크기의 표시, 예측 1–4 의 결과, 0.40 배 문장의 조사 하나의 차) 을 받았다. 그 뒤 producer 의 file 과 Engineer 기록 21–22절을 읽었다. Part 1 의 봉인 판독 file 은 1절을 lab-snap 에 넣은 뒤에 연다. M 의 값은 열지 않았다.

## 1 Part 1: PT-C against DINO-WM mid4 over three seeds (2026-12-07T10:29:21Z UTC)

- 값: `runs/cloth_mid4/report_f_part1/m4f1_values.json` (03d77aa4), `m4f1_tables.md` (1c0bcc9c). M 의 file 은 입력에 없다 (Engineer 21절, F16).
- V: Engineer 기록 21절 (2026-12-07T10:22:47Z, 통과). Engineer 가 자기 code 로 gate, 기준 (seed 1, 2, 3), C 세 seed 의 u, D_s 와 구간을 다시 냈고 최대 차 4.4e-16, 표시 18 개와 H-big, H-mid4, 문장이 같았다. V-complete, V-card (평가 15 개와 기준 모두 RTX 3090 Ti), V-seed (C seed 1, 2), 13.1 의 뽑기 모두 통과다.
- gate: C 의 세 seed 모두 checkpoint 다섯 가운데 다섯이 넘었다. 기준은 앞 설계와 같은 seed 1, 2, 3 이다 (seed 0 은 G2 에서 빠짐).
- card: C seed 0, 2 는 RTX 3090 Ti, C seed 1 은 RTX 3090 에서 학습했다. 평가는 모두 RTX 3090 Ti 다.

### 1.1 Verdicts

| Hypothesis | 판정 |
|---|---|
| H-big: mid4 로 학습한 PT-C 는 큰 쪽 세 크기 (2.00, 2.48, 4.2 배) 모두에서 DINO-WM mid4 기준보다 rollout 의 천 크기를 덜 당긴다 (판정은 seed 1, 2) | 참 (두 seed. seed 0 도 같은 쪽) |
| H-mid4 (앞 설계의 가설): 2.48 배와 0.26 배 모두 "PT-C 가 덜 당긴다" | 가르지 못함 (세 seed). 세 seed 모두 한쪽만 (2.48 배) |

### 1.2 Marks per size (rollout u, D_s = u(기준) − u(PT-C))

| 크기 | 기준 u (seed 1, 2, 3) | seed 0: PT-C u, D_s [95 %], 표시 | seed 1 | seed 2 | 세 seed 의 말 (4.1) |
|---|---|---|---|---|---|
| 0.40 | 0.237 (0.291, 0.171, 0.249) | 0.158, 0.079 [0.010, 0.161], 가르지 못함 | 0.208, 0.029 [−0.039, 0.103], 다르지 않다 | 0.204, 0.033 [−0.037, 0.112], 다르지 않다 | 다르지 않다 (세 seed 가운데 둘, seed 0 은 가르지 못함) |
| 0.26 | 0.237 (0.288, 0.204, 0.218) | 0.181, 0.056 [−0.008, 0.118], 가르지 못함 | 0.204, 0.033 [−0.022, 0.086], 가르지 못함 | 0.209, 0.027 [−0.038, 0.089], 다르지 않다 | 다르지 않다 (seed 하나, 예비, 다른 두 seed 는 가르지 못함) |
| 0.10 | 0.322 (0.353, 0.307, 0.307) | 0.276, 0.046 [0.011, 0.081], 가르지 못함 | 0.306, 0.016 [−0.019, 0.050], 가르지 못함 | 0.280, 0.042 [0.007, 0.076], 가르지 못함 | 가르지 못함 (세 seed) |
| 2.00 | 0.361 (0.445, 0.339, 0.300) | 0.122, 0.239 [0.162, 0.376], 덜 당긴다 | 0.138, 0.223 [0.149, 0.357], 덜 당긴다 | 0.135, 0.227 [0.154, 0.360], 덜 당긴다 | PT-C 가 덜 당긴다 (세 seed) |
| 2.48 | 0.281 (0.312, 0.272, 0.259) | 0.138, 0.143 [0.107, 0.191], 덜 당긴다 | 0.164, 0.117 [0.083, 0.163], 덜 당긴다 | 0.146, 0.135 [0.098, 0.185], 덜 당긴다 | PT-C 가 덜 당긴다 (세 seed) |
| 4.2 | 0.296 (0.331, 0.279, 0.278) | 0.177, 0.119 [0.097, 0.146], 덜 당긴다 | 0.196, 0.101 [0.080, 0.125], 덜 당긴다 | 0.185, 0.111 [0.089, 0.137], 덜 당긴다 | PT-C 가 덜 당긴다 (세 seed) |

- 표의 "덜 당긴다" 는 "PT-C 가 덜 당긴다" 다. seed 0 의 값은 앞 설계의 result 2절과 같다 (Coder 의 seed 0 같음 확인).
- 문턱까지의 거리: seed 1 의 4.2 배 D 0.101 은 "덜 당긴다" 의 0.10 을 0.001 넘었다 (구간 아래 끝 0.080 > 0, PT-C 의 u 0.196 이 기준 seed 값 모두보다 작다). seed 1 의 0.10 배는 \|D\| 0.016 < 0.05 이지만 PT-C 의 u (0.306) 가 기준 seed 값의 가장 작은 값 (0.307) 보다 0.001 작아 "다르지 않다" 가 못 되고 가르지 못함이다.
- class: PT-C 는 세 seed, 여섯 크기 모두 kept 다.
- one step 의 표시 (서술): 열여덟 칸 가운데 "덜 당긴다" 는 없다. 앞 설계의 단서 (차는 one step 에 없고 rollout 에 있다) 가 세 seed 에서 같다.

### 1.3 Sentences (5.4, 16.4)

- 사용자의 문장 (H-big 이 참이라 큰 쪽에 대해 쓴다. 5.4 의 말은 Part 2 의 H-share 뒤에 정하므로 비운다): "학습 크기를 네 개로 좁히면 <5.4 의 말> 은 큰 쪽 범위 밖 크기 (2.00–4.2 배) 의 천 크기를 DINO-WM 보다 잘 지킨다 (두 seed, seed 0 도 같은 쪽)".
- 작은 쪽은 따로 적는다: "작은 쪽 범위 밖 크기 (0.40, 0.26, 0.10 배) 에서는 PT-C 와 DINO-WM 의 차가 "덜 당긴다" 의 문턱에 닿지 않는다 (0.40 배 다르지 않다, 세 seed 가운데 둘. 0.26 배 다르지 않다, seed 하나, 예비. 0.10 배 가르지 못함, 세 seed)". 5.4 대로 "범위 밖 크기를" (양쪽 모두) 로는 쓰지 않는다.
- 함께 적는 단서 셋 (설계 머리말): 차는 one step 에 없고 rollout 에 있다 (위 1.2 의 마지막 줄). 작은 쪽은 덜 당긴다로 나오지 않았다. 범위 안 one step 오차 E1 은 PT-C 가 DINO-WM 의 1.5–1.6 배다 (seed 0, 앞 설계 result 3절. 세 seed 의 값은 Part 2 의 서술에서 적는다).

### 1.4 Predictions (설계 10절, Part 1 의 것)

| # | Quantity | 예상 | 결과 |
|---|---|---|---|
| 1 | C seed 1 과 seed 2 가 모두 gate 를 넘는다 | 85 % | 맞음 (5 / 5, 5 / 5) |
| 2 | H-big 이 "참 (두 seed)" | 40 % | 맞음 |
| 3 | 2.48 배의 표시가 "PT-C 가 덜 당긴다 (세 seed)" | 45 % | 맞음 |
| 4 | 작은 쪽 세 크기 가운데 "PT-C 가 덜 당긴다 (두 seed 이상)" 가 하나라도 있다 | 25 % | 아님 |

- 예측 5–9 (M) 는 Part 2 에서 채운다.

### 1.5 Limits

1. H-big 의 큰 쪽 세 크기는 seed 0 의 값으로 골랐다. 판정은 seed 1, 2 로 냈다.
2. 기준 B 는 seed 셋 (run-checkpoint 다섯) 의 평균 하나이고, C 의 seed 와 짝이 아니다.
3. C 의 학습 card 가 seed 사이에 다르다 (seed 1 만 RTX 3090). 평가는 모두 RTX 3090 Ti 다.
4. PT-C 와 DINO-WM mid4 는 꼴과 학습 방식이 모두 다르다. 어느 쪽의 몫인지는 Part 2 (M) 가 본다. 기준 B 는 TF32 와 bf16 autocast 로 학습했다 (Coder 의 확인, `predictor_multi.py` 의 `--tf32 --amp`). PT-C 는 fp32 다.
5. u 는 decoder 가 읽은 천 pixel 의 비이고 모양까지 맞다는 뜻이 못 된다. 영상은 Part 2 뒤에 낸다 (16.5).

## 2 Comparison with the Analyst's sealed reading, Part 1 (2026-12-07T10:32:02Z UTC)

- 봉인 판독: `results/lab/analysis/cloth_mid4_followup/cl_m4f_reading_part1_20261207T102311Z.json` (5d163227), note (f66bde4b), `predictions.md` (4c48e358). 봉인 script `cl_m4f_read.py` (9421876b) 는 새 run 의 값 전에 썼고, Part 1 판독은 M 의 file 을 읽지 않게 (빈 `--m-dir`) 돌렸다 (16절). Analyst 의 note 는 판독 전에 안 것으로 Engineer 21절의 통과 알림 (file 과 sha) 하나만 적는다. Designer 는 1절이 lab-snap c3e6bd73 (10:31:08Z) 에 들어간 뒤에 열었다.
- 같은 것: 두 판정 (H-big "참 (두 seed. seed 0 도 같은 쪽)", H-mid4 "가르지 못함 (세 seed)"), 1.2 표의 기준 u, 기준 seed 값, PT-C 의 u, D_s 와 구간, rollout 과 one step 의 표시, 크기 문장 여섯, 쓰는 기준 seed (1, 2, 3) 와 gate, 예측 1–4 (1–3 맞음, 4 아님. Analyst 의 말로 거짓). producer 와 수의 최대 차는 0 이다. Analyst 가 1절의 사본 (e87cb51d) 을 견준 결과도 다른 곳이 없다 (`result_compare_part1.md` b6b159ed).
- 표기의 차: 0.40 배 문장의 조사 하나 (producer 와 1절 "seed 0 은", 봉인 판독 "seed 0 는").
- 봉인 판독이 더 적은 값: 범위 안 E1 의 ln(C ÷ B) 가 세 seed 모두 0.43–0.50 이다 (약 1.5–1.7 배). 1.3 의 단서 3 을 세 seed 에서 같다고 읽을 수 있다.
- M 은 열리지 않았다 (판독의 입력에 M 의 file 이 없다). Part 2 의 판정 규칙과 M 의 run 은 16.3 대로 바뀌지 않는다.

## 3 Part 2: the row M, and whose share the large-size gain is (2026-12-07T13:22:18Z UTC)

- 이 절은 Part 1 의 값을 본 뒤에 썼다 (설계 16.4). Part 1 의 값이 열린 뒤 Part 2 의 규칙, 문턱, M 의 recipe 와 run 은 바뀌지 않았다 (16.3. 그 뒤의 설계 17–19절은 Part 3 의 절이다).
- 설계 5.3 의 seed 0 단서: M seed 0 은 판정에 센다. 그러나 C seed 0 과 기준 B 의 값은 M 의 학습 전에 이미 알려져 있었다 (머리말 2).
- 값: `runs/cloth_mid4/report_f/m4f_values.json` (fa40ba72), `m4f_tables.md` (87121c4c).
- V: Engineer 기록 32절 (2026-12-07T13:16:53Z, 통과). Engineer 가 자기 code 로 gate, 기준, C 와 M 의 u, D_s, D_way, D_form 과 구간을 다시 냈고 최대 차 4.4e-16, 표시와 H-big, H-mid4, H-share, 세 seed 의 문장, 5.4 의 말이 같았다. 전체 report 의 Part 1 칸은 Part 1 report (03d77aa4) 와 bit 같다 (F17, 16.2 의 확인).
- 먼저 안 것: 이 절을 쓰기 전에 Designer 는 Analyst 의 알림 (Part 2 봉인 판독의 요지: H-share, seed 0 의 반대쪽 크기, 5.4 의 말, 예측 5–9) 과 Lab 의 부탁 (같은 요지, 2.00 배와 4.2 배의 몫, E1 의 비, 정밀도의 단서) 을 받았다. 그 뒤 producer 의 file 과 Engineer 기록 31–33절을 읽었다. Part 2 의 봉인 판독 file 과 영상 분석은 이 절을 lab-snap 에 넣은 뒤에 연다.
- gate: M 세 seed 모두 checkpoint 다섯 가운데 다섯이 넘었다. 발산은 없다. 같은 seed 의 M 과 C 는 같은 card 에서 학습했다 (seed 0, 2 는 RTX 3090 Ti, seed 1 은 RTX 3090). 평가는 모두 RTX 3090 Ti 다.

### 3.1 Verdict

| Hypothesis | 판정 |
|---|---|
| H-share: 큰 쪽의 차는 학습 방식의 몫인가, 꼴의 몫인가, 둘 다인가 (5.3, seed 마다) | 가르지 못함 (세 seed) |

- 5.4 의 말: "PT-C 의 recipe 로 학습한 model" (가르지 못함의 줄).
- 사용자의 문장 (1.3 의 비운 자리를 채운다): "학습 크기를 네 개로 좁히면 PT-C 의 recipe 로 학습한 model 은 큰 쪽 범위 밖 크기 (2.00–4.2 배) 의 천 크기를 DINO-WM 보다 잘 지킨다 (두 seed, seed 0 도 같은 쪽)". 1.3 의 작은 쪽 문장과 단서 셋을 함께 적는다.

### 3.2 Marks of D_way and D_form (rollout)

D_way = u(기준 B) − u(M), D_form = u(M) − u(C). 양수면 그 차례에서 범위 쪽으로 옮기는 몫이 줄었다.

| 크기 | D_way: seed 0 / 1 / 2 | D_form: seed 0 / 1 / 2 |
|---|---|---|
| 2.00 | 0.232 M 이 덜 당긴다 / 0.200 M 이 덜 당긴다 / 0.183 M 이 덜 당긴다 | 0.007 다르지 않다 / 0.023 다르지 않다 / 0.043 다르지 않다 |
| 2.48 | 0.112 M 이 덜 당긴다 / 0.079 가르지 못함 / 0.077 가르지 못함 | 0.031 다르지 않다 / 0.038 다르지 않다 / 0.057 가르지 못함 |
| 4.2 | 0.014 다르지 않다 / −0.029 다르지 않다 / −0.028 다르지 않다 | 0.105 꼴이 덜 당긴다 / 0.129 꼴이 덜 당긴다 / 0.139 꼴이 덜 당긴다 |
| 0.40 (서술) | −0.144 M 이 더 당긴다 / −0.044 다르지 않다 / −0.081 가르지 못함 | 0.223 꼴이 덜 당긴다 / 0.074 가르지 못함 / 0.114 꼴이 덜 당긴다 |
| 0.26 (서술) | −0.097 가르지 못함 / −0.072 가르지 못함 / −0.052 가르지 못함 | 0.152 꼴이 덜 당긴다 / 0.105 꼴이 덜 당긴다 / 0.079 가르지 못함 |
| 0.10 (서술) | −0.108 M 이 더 당긴다 / −0.096 가르지 못함 / −0.054 가르지 못함 | 0.154 꼴이 덜 당긴다 / 0.112 꼴이 덜 당긴다 / 0.097 가르지 못함 |

- 구간은 `m4f_tables.md` 에 있다 (13.1 의 같은 뽑기).
- H-share 를 seed 마다 정한 까닭 (5.3): 큰 쪽 세 크기에서 "학습 방식" 은 D_way 가 셋 모두 "M 이 덜 당긴다" 여야 하고, "꼴" 은 D_form 이 셋 모두 "꼴이 덜 당긴다" 여야 하고, "둘 다" 는 두 쪽이 각각 둘 이상이어야 한다. 세 seed 모두 D_way 는 하나나 둘 (2.00 배, seed 0 은 2.48 배도), D_form 은 하나 (4.2 배) 라 어느 줄에도 들지 않는다.
- 반대쪽의 서술 (5.3): seed 0 의 0.40 배와 0.10 배에서 D_way 가 "M 이 더 당긴다" 다. 학습 방식을 바꾸자 작은 천의 u 가 커졌다.

### 3.3 What the values show (서술)

판정이 아닌 서술이다.

1. 큰 쪽의 몫은 크기마다 다른 쪽에 있다. 2.00 배의 차는 세 seed 모두 학습 방식 쪽이다 (D_way "M 이 덜 당긴다", D_form "다르지 않다"). 4.2 배의 차는 세 seed 모두 꼴 쪽이다 (D_form "꼴이 덜 당긴다", D_way "다르지 않다"). 2.48 배는 seed 0 에서 학습 방식 쪽이고 seed 1, 2 는 어느 쪽도 문턱에 닿지 않는다. 범위에 가까운 큰 크기는 학습 방식이, 범위에서 먼 크기는 꼴이 몫을 가진다고 읽힌다.
2. 작은 쪽은 두 몫이 서로 반대다. D_form 은 아홉 칸 모두 양수 (0.074–0.223) 이고 여섯 칸이 "꼴이 덜 당긴다" 다. D_way 는 아홉 칸 모두 음수 (−0.044 … −0.144) 다. 학습 방식은 작은 천을 범위 쪽으로 더 옮기고 꼴은 덜 옮긴다. 두 몫이 지워져 C 와 B 의 차 (Part 1 의 D_s) 가 작은 쪽에서 문턱에 닿지 않았다. recipe split 의 결과 (PT-C 의 꼴에서 자기 출력 loss 가 0.10 배의 u_edge 를 늘림, H-loss 거짓 반대 방향) 와 같은 쪽이다.
3. 범위 안 one step 오차 E1 (서술, 세 seed 다섯 크기): ln(E1_M ÷ E1_B) 0.21–0.24, ln(E1_C ÷ E1_M) 0.21–0.26 이다. C 의 E1 이 B 의 1.5–1.7 배인 것 (1.3 의 단서 3) 은 학습 방식과 꼴에 거의 반씩 있다.
4. 사용자가 고를 말 (5.4): H-share 가 가르지 못함이라 논문에는 "PT-C" 나 "PT-C 의 학습 방식" 이 아닌 "PT-C 의 recipe 로 학습한 model" 로 쓴다. 3.3 의 1 은 크기마다의 서술로 함께 적을 수 있다 (판정이 못 된다).

### 3.4 Predictions (설계 10절, Part 2 의 것)

| # | Quantity | 예상 | 결과 |
|---|---|---|---|
| 5 | M 이 세 seed 모두 gate 를 넘는다 | 70 % | 맞음 |
| 6 | H-share 가 "학습 방식" (두 seed 이상) | 35 % | 아님 |
| 7 | H-share 가 "꼴" (두 seed 이상) | 15 % | 아님 |
| 8 | H-share 가 가르지 못함이나 seed 사이에 다름 | 40 % | 맞음 (가르지 못함, 세 seed) |
| 9 | 범위 안 다섯 크기 모두에서 M 의 E1 이 B 보다 크다 (seed 0) | 60 % | 맞음 |

### 3.5 Limits

1. 정밀도: 기준 B 는 TF32 와 bf16 autocast 로 학습했고 M 과 C 는 fp32 다 (설계 17절 머리). 이 차는 D_way 에만 들어간다. D_form 에는 들어가지 않는다.
2. "학습 방식" 과 "꼴" 은 각각 묶음이다 (설계 11절 한계 2, 3). 2.00 배의 학습 방식의 몫이 그 묶음의 어느 칸 (자기 출력 loss, 표준화, schedule, batch, 정밀도, dropout) 에 있는지는 가르지 않는다.
3. 기준 B 는 seed 셋의 평균 하나이고 M, C 의 seed 와 짝이 아니다. D_way 의 seed 사이 차에는 M 의 seed 만 들어간다.
4. 설계 11절 한계 7 (14절로 고침): 기준 B 의 저장 rollout 은 예측한 proprio 칸을 잇고, M 은 모든 step 에서 proprio_encoder(0) 을 받는다.
5. seed 1 의 학습 card 는 RTX 3090 이고 seed 0, 2 는 RTX 3090 Ti 다.

## 4 Comparison with the Analyst's sealed reading, Part 2 (2026-12-07T13:23:58Z UTC)

- 봉인 판독: `results/lab/analysis/cloth_mid4_followup/cl_m4f_reading_full_20261207T131707Z.json` (1b8e55cc), note (42e2df4b), `predictions.md` (87618090). script 는 Part 1 과 같은 `cl_m4f_read.py` (9421876b) 이고 모든 행으로 돌렸다. Analyst 의 note 는 판독 전에 안 것으로 Engineer 32–33절의 통과 알림 (file 과 sha) 만 적고, 5.3 의 단서를 함께 적는다. Designer 는 3절이 lab-snap 736d7639 (13:23:10Z) 에 들어간 뒤에 열었다.
- 16.2 의 같음: 이 판독의 Part 1 칸이 Part 1 판독 (5d163227) 과 같다 (`cl_m4f_part1_same_20261207T131707Z.json` e63c6ebd, "same"). producer 쪽도 같다 (Engineer 32절 F17). 1–2절의 Part 1 판정은 바뀌지 않는다.
- 같은 것: gate (C 와 M 의 세 seed 모두 5 / 5, 기준 seed 1–3), 여섯 크기 × 세 seed 의 D_way, D_form 과 구간과 표시, H-share "가르지 못함 (세 seed)", 반대쪽 크기 (seed 0 의 0.40, 0.10 배), 5.4 의 말, 범위 안 E1 의 ln 비, 예측 5–9. producer 와 324 칸의 수의 최대 차는 0 이다.
- 봉인 판독이 더 적은 값: M 의 u (예: 4.2 배 0.282, 0.325, 0.325; 2.00 배 0.129, 0.161, 0.178) 와 ln(E1_C ÷ E1_B) 0.426–0.503 이다. 3.3 의 1 (크기마다 몫이 다른 쪽에 있음) 과 같은 모습을 note 도 적는다 ("2.00 배와 2.48 배는 D_way 가 크고, 4.2 배와 작은 쪽은 D_form 이 크다").
- 표기의 차: 사용자의 문장 끝의 괄호를 봉인 판독은 "(참 (두 seed. seed 0 도 같은 쪽))" 으로, 3.1 은 "(두 seed, seed 0 도 같은 쪽)" 으로 적었다. 뜻은 같다. Part 1 의 0.40 배 조사 하나의 차는 2절과 같다.

## 5 Videos (서술) (2026-12-07T13:23:58Z UTC)

- 출처: Analyst 의 `results/lab/analysis/cloth_mid4_ptc/video_analysis_followup.md` (6c02e05c). 영상은 `results/cloth_mid4/videos_followup` (videos.json 4444bff7) 이고 Engineer 의 VV 를 넘었다 (33절). 칸은 GT | DINO-WM mid4 (B, seed 2 epoch 15) | M (seed 1) | PT-C mid4 (C, seed 1) 이고, episode 는 설계 9절의 열다섯이다. 숫자는 그 episode 하나의 천 pixel ÷ GT 다 (판정의 u 와 다른 양).
- 4.2 배: seed 0 영상의 모습이 다시 나온다. B 의 천은 step 8 부터 줄고 아래 자락이 먼저 없어진다 (episode 4 의 step 12 에 0.44). C 는 두 집게 아래의 V 꼴을 지키고 가장 길게 내려오지만 GT 보다는 작다 (0.65). M 은 그 사이이고 B 에 가깝다 (0.53). 구 높이에서 끝나지만 두 갈래 꼴을 조금 지킨다. 3.2 의 4.2 배 (D_form "꼴이 덜 당긴다", D_way "다르지 않다") 와 같은 쪽이다.
- 2.48 배와 2.00 배: 2.48 배 episode 0 에서 M 은 C 쪽이다 (step 12 에 B 0.84, M 1.01, C 1.13). 2.00 배는 네 칸이 비슷하다. 2.00–2.48 배에서 M 이 C 쪽인 것은 3.2 의 D_way 와 같은 쪽이다.
- 범위 안: 1.00 배와 1.60 배의 step 12 에서 B 는 꼴을 잃는다 (1.00 배 0.55 로 줄고, 1.60 배 2.26 으로 퍼짐). M 과 C 는 꼴을 지킨다 (1.00 배 0.95, 0.93. 1.60 배 1.28, 1.37). 앞 영상 (앞 설계의 result 10절) 의 B 와 C 의 모습이 다른 seed 에서도 나온다. M 도 C 처럼 rollout 에서 꼴을 지킨다. one step 의 E1 은 M 이 B 보다 크다 (3.3 의 3).
- 접혀 쌓인 자락은 세 model 모두 그리지 않는다.
- 한계: episode 하나, seed 하나씩의 그림이고 구간이 없다. M 대 B 의 차에는 정밀도의 차 (3.5 의 1) 도 들어 있다.

## 6 Wording of 3.3 item 1 in the paper (2026-12-07T13:25:27Z UTC, Analyst 의 짚음)

- 3.3 의 1 의 끝 문장 ("범위에 가까운 큰 크기는 학습 방식이, 범위에서 먼 크기는 꼴이 몫을 가진다고 읽힌다") 은 세 크기의 표시를 읽은 서술이고 판정이 못 된다. 2.48 배는 seed 1, 2 에서 D_way 도 D_form 도 문턱에 닿지 않았다.
- 논문에 옮길 때의 꼴: "2.00 배의 차는 학습 방식 쪽 (세 seed), 4.2 배의 차는 꼴 쪽 (세 seed) 에 있었다. 2.48 배는 seed 하나에서만 학습 방식 쪽이었다 (서술, H-share 는 가르지 못함)". 몫이 거리에 따라 옮겨 간다는 말은 쓰지 않는다 (크기 셋, 그 가운데 하나는 갈리지 않음).
