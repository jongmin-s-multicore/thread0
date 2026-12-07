# Cloth, fewer training sizes (mid4): PT-C against DINO-WM, result

- 설계: `design.md` (sha256 `e28e65c2e5c31a13`, 14절까지. 판정 규칙은 6절, 13절, 14절).
- 값: `runs/cloth_mid4/report/m4_values.json` (sha256 앞 `264bf656`), `m4_tables.md` (`60cc463e`). Engineer 의 값 V 는 2026-12-06T18:06:50Z 에 통과했다 (`results/lab/shared/engineer/20261206_cloth_mid4_ptc.md` 9절). Engineer 가 자기 code 로 gate, 여섯 크기의 d, u, 기준, D_s 와 구간, 표시, class, H-mid4 를 다시 냈고 최대 차는 5.8e-16 이었다.
- 영상: `results/cloth_mid4/videos_seed0` (videos.json `a6af5b5e`), Engineer 의 VV 는 18:07:39Z 에 통과했다 (10절).
- card: PT-C-mid4 의 학습과 평가, DINO-WM mid4 의 평가 모두 RTX 3090 Ti (V-card 통과).
- 이 file 은 2026-12-06T18:09:46Z UTC 에 썼다. 판정 표시와 크기별 D_s 는 Analyst 의 message 로 먼저 알았고 Designer 는 그것을 본 뒤에 썼다. Analyst 의 봉인된 읽기 file 은 이 판을 lab-snap 에 넣은 뒤에 연다 (9절). 아래 판정은 설계의 규칙을 값에 대어 Designer 가 다시 냈다.
- seed 하나 (예비) 다.

## 1 Verdict

| Hypothesis | 판정 |
|---|---|
| H-mid4: mid4 로 학습한 PT-C 의 범위 밖 rollout 당김이 mid4 DINO-WM 보다 작다 (2.48 배와 0.26 배에서 u 가 0.1 이상 작다) | 가르지 못함, 한쪽만 (2.48 배) |

- 2.48 배는 "PT-C 가 덜 당긴다" (D 0.143 [0.107, 0.191]), 0.26 배는 "가르지 못함" (D 0.056 [−0.008, 0.118]) 이다.
- 사용자의 물음 ("PT-C 학습 범위를 줄이면서 OoD에서 명확한 개선이 있는지 보면 좋을거 같아.") 에 대한 문장 (6.3): H-mid4 가 참이 아니므로 "명확한 개선" 은 쓰지 않는다. 쓸 수 있는 문장: "네 크기로 학습하면 PT-C 는 큰 쪽 세 크기 (2.00, 2.48, 4.2 배) 에서 DINO-WM 보다 천의 크기를 덜 당긴다. 작은 쪽 세 크기 (0.40, 0.26, 0.10 배) 는 PT-C 가 0.046–0.079 덜 당기지만 문턱 (0.10) 에 닿지 않아 가르지 못한다 (seed 하나, 예비)."
- gate: PT-C-mid4 는 다섯 run-checkpoint 모두 G1–G3 를 넘었다. 기준 행은 seed 1, 2, 3 이다. seed 0 은 epoch 15 가 G2 에서 넘지 못해 빠졌다 (가운데 크기 a080 의 e 0.111 > 0.10).
- 문턱까지의 거리: 0.26 배의 D 0.056 은 "덜 당긴다" 의 0.10 에서 0.044 아래이고 구간의 아래 끝이 0 아래다. 2.48 배는 D 가 0.10 보다 0.043 위, 구간의 아래 끝이 0.107 이다.

## 2 Marks per size (rollout u)

D_s = u(DINO-WM mid4 기준, seed 1–3 의 평균) − u(PT-C-mid4). 양수면 PT-C 가 덜 당긴다.

| 크기 | d | PT-C u | 기준 u (seed 1, 2, 3) | D_s [95 %] | 표시 | one step 의 표시 |
|---|---|---|---|---|---|---|
| 0.40 | 0.386 | 0.158 | 0.237 (0.291, 0.171, 0.249) | 0.079 [0.010, 0.161] | 가르지 못함 | 가르지 못함 |
| 0.26 | 0.928 | 0.181 | 0.237 (0.288, 0.204, 0.218) | 0.056 [−0.008, 0.118] | 가르지 못함 | 다르지 않다 |
| 0.10 | 1.802 | 0.276 | 0.322 (0.353, 0.307, 0.307) | 0.046 [0.011, 0.081] | 가르지 못함 | 가르지 못함 |
| 2.00 | 0.287 | 0.122 | 0.361 (0.445, 0.339, 0.300) | 0.239 [0.162, 0.376] | PT-C 가 덜 당긴다 | 가르지 못함 |
| 2.48 | 0.528 | 0.138 | 0.281 (0.312, 0.272, 0.259) | 0.143 [0.107, 0.191] | PT-C 가 덜 당긴다 | 가르지 못함 |
| 4.2 | 0.841 | 0.177 | 0.296 (0.331, 0.280, 0.278) | 0.119 [0.097, 0.146] | PT-C 가 덜 당긴다 | 가르지 못함 |

- "덜 당긴다" 의 세 조건 (D_s ≥ 0.10, 아래 끝 > 0, PT-C 의 u 가 seed 값 모두보다 작음) 을 큰 쪽 세 크기가 모두 채운다. 작은 쪽은 D_s 가 0.10 에 닿지 않는다. 0.10 배는 \|D_s\| < 0.05 이지만 PT-C 의 u (0.276) 가 seed 값의 가장 작은 값 (0.307) 보다 작아 "다르지 않다" 도 못 된다.
- class (run-checkpoint 의 점 값): PT-C 는 여섯 크기 모두 kept. 기준은 2.48 배와 4.2 배가 kept, 나머지 넷은 가를 수 없음.

## 3 In range

| set | PT-C e | DINO-WM e | PT-C E1 | DINO-WM E1 | ln(E1 비) |
|---|---|---|---|---|---|
| 0.60 (a060) | 0.022 | 0.024 | 0.733 | 0.475 | 0.434 |
| 0.80 (a080) | 0.003 | 0.034 | 0.709 | 0.446 | 0.464 |
| 1.00 (학습하지 않음) | 0.008 | 0.030 | 0.689 | 0.423 | 0.487 |
| 1.25 (a125) | 0.004 | 0.033 | 0.684 | 0.421 | 0.487 |
| 1.60 (a160) | 0.004 | 0.057 | 0.681 | 0.415 | 0.496 |

DINO-WM 의 값은 기준 행 (seed 1–3) 의 값이다.

## 4 What the values show

판정이 아닌 서술이다.

1. 범위에서 먼 정도에 따른 모습: PT-C 의 u 는 작은 쪽에서 0.158 → 0.181 → 0.276 (0.40 → 0.26 → 0.10 배), 큰 쪽에서 0.122 → 0.138 → 0.177 (2.00 → 2.48 → 4.2 배) 로 멀수록 조금씩 커진다. DINO-WM 기준은 작은 쪽 0.237 → 0.237 → 0.322, 큰 쪽 0.361 → 0.281 → 0.296 이다. 큰 쪽에서는 범위에 가장 가까운 2.00 배의 차가 가장 크다 (0.239).
2. one step 과 rollout: 여섯 크기 모두 one step 의 표시는 "덜 당긴다" 가 아니다 (0.26 배는 "다르지 않다"). 큰 쪽의 차는 one step 에 없고 rollout 에서 생긴다. PT-C 는 자기 출력 7 step 으로 학습했다 (LC6-patch 의 recipe).
3. 범위 안: PT-C 의 one step 오차 E1 은 다섯 크기 모두 DINO-WM 보다 크다 (ln 비 0.43–0.50, 약 1.5–1.6 배). 학습하지 않은 1.00 배도 같은 쪽이다 (0.487). rollout 의 크기 오차 e 는 PT-C 가 더 작다 (0.60 배를 뺀 네 크기에서 0.003–0.008 대 0.030–0.057, 0.60 배는 0.022 대 0.024). PT-C 는 한 step 의 token 을 덜 맞추지만 rollout 에서 천의 크기를 더 지킨다.
4. 아홉 크기 model 과의 견줌 (6.3 의 마지막 줄): 2.48 배와 0.26 배는 아홉 크기 model 에게 범위 안의 끝 크기다. LC6-patch 의 같은 도구로 본 아홉 크기 model 의 끝 두 크기 e 는 PT-C 0.000–0.010, DINO-WM all9-lr 0.001–0.156 이다 (`../20261130_lc6_patch/result.md` 의 표). 이 설계의 u 와 단위가 달라 나란히 놓지 않는다.
5. S4 와의 관계 (`../20261202_ptc_recipe_split/result.md` 10.3): S4 ("PT-C 가 작은 천을 DINO-WM 보다 덜 끌어온다") 를 판정으로 올릴 자리로 이 설계를 권했다. 작은 쪽 세 크기는 모두 "가르지 못함" 이다. S4 는 판정으로 올라가지 않는다. 판정으로 쓸 수 있는 것은 큰 쪽이다.

Designer 의 읽기 (판정이 못 된다): 설계 때 Designer 는 큰 쪽에서 PT-C 가 나을 근거를 찾지 못했다고 적었다 (9절, 예측 2 를 20 %). 값은 큰 쪽에서 셋 모두 덜 당겼고 작은 쪽은 가르지 못했다. 아홉 크기에서의 앞 결과 (PT-C 가 0.10 배를 덜 당김) 와는 쪽이 다르다.

## 5 Checks

| Check | 결과 |
|---|---|
| V-list | 통과 (s2 의 epoch 10, 15 가 같음) |
| V-cache | 통과 (Engineer 6절) |
| V-read-D | 여섯 set 모두 통과 (P_EncDec 0.90–1.10) |
| V-bridge-D | 통과. 2.48 배: 자기 decoder 0.269 대 함께 쓰는 decoder 0.281 (kept 같음). 0.26 배: 0.218 대 0.237 (가를 수 없음 같음) |
| V-pred | 통과 (최대 상대 차 1.08e-5, 저장 평가 RTX 3090, 지금 RTX 3090 Ti) |
| V-card | 통과 (모두 RTX 3090 Ti) |
| V-complete | 통과 |

## 6 Videos

- `results/cloth_mid4/videos_seed0`: GT | DINO-WM mid4 | PT-C mid4, 범위 밖 여섯 크기 × 둘과 범위 안 셋. DINO-WM 은 2.48 배 rollout u 가 가운데인 seed 2 (epoch 15), PT-C 는 epoch 30.
- Analyst 의 영상 분석은 뒤에 나온다 (`results/lab/analysis/cloth_mid4_ptc/`). 나오면 이 절에 링크를 더한다.

## 7 Predictions

| # | Quantity | 예상 | 결과 |
|---|---|---|---|
| 1 | PT-C-mid4 가 범위 안 gate 를 넘는다 | 75 % | 넘음 (5 / 5) |
| 2 | 2.48 배의 표시가 "PT-C 가 덜 당긴다" | 20 % | 일어남 |
| 3 | 0.26 배의 표시가 "PT-C 가 덜 당긴다" | 35 % | 일어나지 않음 (가르지 못함) |
| 4 | H-mid4 참 | LeHami 40 %, Designer 12 % | 가르지 못함 |
| 5 | 2.48 배의 표시가 "PT-C 가 더 당긴다" | 25 % | 일어나지 않음 |
| 6 | PT-C-mid4 의 4.2 배 class 가 kept 가 못 된다 | 70 % | 일어나지 않음 (kept) |
| 7 | 학습한 네 크기 모두에서 PT-C 의 E1 이 DINO-WM 기준보다 크다 | 65 % | 일어남 |
| 8 | 여섯 크기 가운데 "PT-C 가 덜 당긴다" 가 셋 이상 | 15 % | 일어남 (셋) |

## 8 Limits

설계의 한계와 14.1 의 한계 11 이 남는다. 이 결과에서 무게가 있는 것을 적는다.

1. PT-C 는 seed 하나다. "모든 seed 값보다 작다" 의 조건이 그 흔들림을 일부 막지만, PT-C 쪽의 흔들림은 이 시험에서 계산하지 못한다.
2. 기준 행은 seed 셋이고 run-checkpoint 다섯 (s1 은 하나, s2 와 s3 은 둘) 이다.
3. PT-C 와 DINO-WM mid4 는 recipe (자기 출력 7 step 대 teacher forcing, batch, 학습 길이, precision) 가 다르다. 이 결과는 두 model 의 견줌이고, 어느 차이가 큰 쪽의 차를 만드는지는 가르지 않는다 (recipe split 의 결과에서는 rollout loss 가 작은 천의 당김을 늘렸다).

## 9 Comparison with the Analyst's sealed reading (2026-12-06T18:11:24Z UTC)

- 봉인된 읽기: `results/lab/analysis/cloth_mid4_ptc/m4_analyst_reading_20261206T180731Z.json` (`37754bd7`), note (`8da24eee`). script `m4_analyst_read.py` (`9b4f6a1e`, 값 전, lab-snap 49e5f70d). 이 file 의 1–8 절을 lab-snap `60c1560d` 에 넣은 뒤에 열었다. 이 절은 처음 판에서 "(lab-snap 뒤에 쓴다.)" 로 비워 둔 자리를 채웠다.

| 항목 | 이 file | Analyst | 같은가 |
|---|---|---|---|
| H-mid4 | 가르지 못함, 한쪽만 (2.48 배) | 같다 | 같다 |
| 여섯 크기의 rollout 표시와 D_s, 구간 | 2절 | 같은 값 | 같다 |
| one step 의 표시 | 2절 | 같다 | 같다 |
| class | PT-C 여섯 모두 kept, 기준은 2.48 배와 4.2 배만 kept | 같다 | 같다 |
| 쓰는 seed, gate | seed 1, 2, 3, PT-C 5 / 5 | 같다 | 같다 |
| "명확한 개선" | 쓰지 않음 | 쓸 수 없음 | 같다 |
| 범위 안 E1 | 3절 | 같은 값 | 같다 |
| 예측 1–8 | 7절 | 같은 결과 | 같다 |

- 다른 읽기는 없다. Analyst 의 표는 빠진 seed 0 의 seed 값 (서술) 도 적는다. 4.2 배의 seed 2 값은 Analyst 0.279, Engineer 0.280 로 반올림의 차다.
- 4절 (서술) 은 Analyst 의 판독에 없는 Designer 의 글이다.

## 10 Video analysis (2026-12-06T18:11:24Z UTC)

- `results/lab/analysis/cloth_mid4_ptc/video_analysis.md` (`5492fe62`, Analyst, 서술, episode 하나씩). 6절의 "나오면 이 절에 링크를 더한다" 를 이 절로 채운다.
- 큰 쪽: step 4 에는 두 행 모두 Real 의 0.88–1.18 배이고 step 8 부터 갈린다. 4.2 배에서 DINO-WM 의 천은 Real 의 0.44–0.83 배로 줄고, 아래 자락이 먼저 없어진다. PT-C 는 0.72–0.98 배이고 두 gripper 아래의 V 꼴을 지킨다. 2절의 "one step 에는 차가 없고 rollout 에서 생긴다" 와 같은 쪽이다.
- 작은 쪽: 두 행이 episode 마다 엇갈린다. 2절의 "가르지 못함" 과 같은 쪽이다.
- 범위 안: 1.00 배 (학습하지 않음) 와 1.60 배의 step 12 에 DINO-WM 의 rollout 이 꼴을 잃는다 (Real 의 0.55 배인 좁은 띠, 2.26 배인 덩어리). PT-C 는 0.93, 1.11 배다. E1 은 PT-C 가 큰데 rollout 은 이 두 episode 에서 PT-C 가 Real 에 가깝다 (3절의 e 와 같은 쪽).
- 두 행 모두 접힘과 분홍 안쪽은 그리지 않는다.

## 11 What the Analyst received before running the sealed script (2026-12-06T19:23:20Z UTC, Lab 의 부탁)

1–10 절의 판정과 값은 바뀌지 않는다.

- 봉인 script `m4_analyst_read.py` (`9b4f6a1e`) 는 값이 나오기 전에 값 없이 썼다. lab-snap `49e5f70d` (2026-12-06T14:24:48Z) 에 들어 있다. PT-C-mid4 의 학습은 그 뒤 (17:46Z 끝) 에 끝났다.
- Analyst 가 그 script 를 실행하기 전 (18:07:31Z) 에 받은 것: Engineer 의 값 V 알림이 쓰는 기준 seed (1, 2, 3) 와 seed 0 이 G2 에서 빠진 것을 적어 보냈다 (Engineer 가 스스로 알림, Lab 의 전달). Analyst 의 note 는 "먼저 안 것: 없음" 이라 적었는데, 이 알림은 거기에 빠져 있다.
- script 는 그 알림 전에 고정되었으므로 판정의 규칙은 값의 영향을 받지 않았다. 9절의 "다른 읽기 없음" 은 이 사실을 붙여 읽는다.
- Lab 의 결정 (2026-12-06): 앞으로 Engineer 의 알림에는 통과와 실패, sha 만 적는다.

## 12 Correction of section 11 (2026-12-06T19:25:20Z UTC, Analyst 의 고침과 Lab 의 확인)

- 11절의 "Analyst 가 그 script 를 실행하기 전 (18:07:31Z) 에 받은 것" 은 틀렸다. Analyst 는 봉인 script 를 18:07:31Z 에 실행해 결과를 출력한 뒤에 Engineer 의 값 message 를 받았다. 실행 전에 본 것은 Engineer 기록의 절 제목 (값 V 통과) 하나다 (Analyst 의 note 의 Addendum).
- 그러므로 Analyst 의 note 의 "먼저 안 것: 없음" 은 맞다. 그 message 는 봉인된 읽기에 닿지 않았다. 9절의 "다른 읽기 없음" 은 단서 없이 읽는다.
- 11절의 문장은 지우지 않고 이 절로 고친다. 실행 전에 Engineer 의 message 를 받은 경우는 collision 의 읽기 v2 하나다 (`../20261206_phyworld_collision/result.md` 8절).
