# LC6-patch: result

- 설계: `design.md` (sha256 `a9c3a456a58f405d`. 판정 규칙은 6절과 그 더함, 측정은 5절, tier 는 9, 14, 15절).
- 값: `results/lc6_patch/out/lc6p_values.json` (sha256 `5a03332a4d258bd1`), `lc6p_tables.md` (`4147010c84c03587`), 2026-12-02T19:57:58Z. Stage 0 의 값: `runs/lc6_patch/stage0/stage0.json`. Engineer 의 V 는 2026-12-02 23:19:17 UTC 에 통과했다 (기록 `results/lab/shared/engineer/20261130_lc6_patch.md` 26절: gate, u, class, 가설 표시를 다시 내서 모두 같음).
- 이 file 의 1–8절은 2026-12-02T23:25:03 UTC 에 썼다. Analyst 의 봉인된 읽기 (`results/lab/analysis/lehami_lc6patch/analyst_arms_reading.json`, sha256 앞 `83485b6a`) 는 이 시각에 열지 않았다. 견준 결과는 9절에 적는다.
- tier: 두 card 모두 tier 3 (batch 8, clip 13, 자기 출력 7 step) 이었다 (`runs/lc6_patch/stage1/tier.json`). 학습이 발산한 run 은 없다 (`diverged` 비어 있음).

## 1 Stage 0 (5.3)

| Check | 결과 |
|---|---|
| V-read-D | 열일곱 set 모두 통과 (범위 안 아홉, 0.10, 0.15, 0.20 배, 0.26 배 짝, 3.5 배와 그 짝, 4.2 배와 그 짝) |
| V-bridge-D | 통과. DINO-WM all9-lr 의 0.10 배 u_edge: 함께 쓰는 decoder 0.456, 자기 decoder 0.436 (둘 다 partial). 4.2 배 u_rel: 0.046, 0.036 (둘 다 kept) |
| V-ref | 통과. all9-lr 의 run-checkpoint 열 개가 G1, G2, G3 를 모두 넘음 |
| 멈춤 | 없음 (8절) |
| V-complete | 통과. 입력 file 이 실행 전후 같음 |

## 2 Gate (5.4)

| arm | n_G1 | n_G2 | n_G3 | gate | E1 (아홉 크기 × 열 개) | e, 가운데 일곱 크기 | e, 끝 두 크기 |
|---|---|---|---|---|---|---|---|
| PT-A | 10 | 0 | 0 | 넘지 못함 | 1.034–1.056 | 0.000–0.177 | 0.038–0.180 |
| PT-B | 10 | 1 | 0 | 넘지 못함 | 1.505–4.474 | 0.005–0.143 | 0.007–0.081 |
| PT-C | 10 | 10 | 10 | 넘음 | 0.672–0.770 | 0.000–0.033 | 0.000–0.010 |
| PV-A | – | – | 0 | 넘지 못함 (G3 만) | 1.029–1.043 | – | – |
| PV-B | – | – | 0 | 넘지 못함 (G3 만) | 1.615–1.860 | – | – |
| PV-C | – | – | 0 | 넘지 못함 (G3 만) | 0.784–0.855 | – | – |
| DINO-WM all9-lr (참고) | 10 | 10 | 10 | 넘음 | 0.373–0.482 | 0.002–0.075 | 0.001–0.156 |

- G3 의 문턱은 E1 ≤ 0.80 이다. copy (frame k − 1 을 바꾸지 않고 낸 예측) 의 E1 은 1 이다. PT-A 와 PV-A 의 E1 은 copy 와 거의 같고, PT-B 와 PV-B 는 copy 보다 크다.
- PV 의 판정에는 G3 만 쓴다 (5.4). probe 로 읽은 G1, G2 는 서술이다 (PV-A, PV-B 는 G2 0/10, PV-C 는 10/10).

## 3 Verdicts (6절)

| Hypothesis | 판정 | 근거 |
|---|---|---|
| H-gate | 거짓 | PT-A 와 PT-B 모두 n_G3 = 0 (≤ 5). PT-A 는 n_G2 도 0 |
| H-token | 거짓 | 두 꼴 모두 쓴다 (발산 없음). A: n_G3(PT-A) = 0, B: n_G3(PT-B) = 0, 둘 다 ≤ 5 |
| H-form | 참 | PT-C 가 gate 를 넘고 (10/10), PT-A 와 PT-B 가 모두 n_G3 ≤ 5 |
| H-out (small) | 읽지 않음 | gate 를 넘은 Hamiltonian arm 이 없다 |
| H-out (large) | 읽지 않음 | 같다 |

- H-token 의 거짓에 붙이는 문장 (6절): A 와 B 모두 "token 196 개를 써도 LeHami predictor 는 cloth 의 움직임을 배우지 못한다". PV 가 넘은 꼴은 없어 둘째 문장은 붙지 않는다.
- 판정 문장 (6절 What each outcome says 의 "H-gate 거짓, H-form 참"): encoder 를 고정 DINOv2 로 바꾸고 token 을 모두 써도 Hamiltonian 꼴 (PT-A, PT-B) 은 cloth 의 범위 안에서 맞지 않는다. 같은 token 과 recipe 의 free 꼴 (PT-C) 은 배운다.

## 4 What the values show (서술)

1. Hamiltonian 꼴이 실패한 곳은 G3 (one step 의 움직임) 다. PT-A 의 E1 은 1.03–1.06 으로 copy 와 거의 같아, 한 step 의 움직임을 예측하지 못한다. PT-B 는 1.5–4.5 로 copy 보다 나쁘다. 넓이 (G2) 는 PT-A 에서 가운데 크기 몇이 0.10 을 조금 넘는 정도로 무너지지 않았다 (e 의 중앙값 0.088). 설계 7절의 Designer 의 읽기 ("Hamiltonian 꼴은 G3 는 넘고 G2 에서 실패") 는 틀렸다. 반대로 G3 에서 실패했다.
2. free 꼴에서 token 수가 가른다: n_G3 는 PT-C 10, PV-C 0 이다 (PV-C 의 E1 0.78–0.86 은 문턱 0.80 근처). 6절의 서술 규칙대로 H-token 과 같은 꼴로 읽으면 free 꼴에서는 "token 196 개는 움직임을 배우고 vector 하나는 배우지 못한다" 의 꼴이다. 이것은 판정이 아니다.
3. gate 를 넘은 행의 범위 밖 class (6절): PT-C 는 0.10 배 u_edge 0.237 (kept), 4.2 배 u_rel 0.085 (kept). 같은 도구의 DINO-WM all9-lr 은 0.456 (partial), 0.046 (kept) 이다. PT-C 와 all9-lr 은 recipe (자기 출력 7 step, anchor 넷, batch 8 대 teacher forcing) 가 달라 판정에 쓰지 않는다.
4. 판정하지 않은 Hamiltonian 행의 class (표의 값): PT-A 0.165 (kept), 0.227 (undetermined). PT-B 0.542 (partial), 0.228 (kept). gate 를 넘지 못한 행이라 뜻을 읽지 않는다.
5. probe 의 둘째 읽기 (PT) 는 decoder 의 gate 수와 같다 (PT-A 10/0/0, PT-B 10/1/0, PT-C 10/10/10).

## 5 Predictions (7절)

| # | Quantity | 예상 | 결과 |
|---|---|---|---|
| 1 | V-read-D, 범위 안 아홉 set | 85 % | 맞음 |
| 2 | V-read-D, 0.10 배와 4.2 배 | 70 % | 맞음 |
| 3 | V-bridge-D | 70 % | 맞음 |
| 4 | V-ref | 70 % | 맞음 |
| 5 | PT-C 가 gate 를 넘는다 | 50 % | 맞음 |
| 6 | H-gate | 참 20, 거짓 45, 가를 수 없음 35 % | 거짓 |
| 7 | n_G3(PT-A) = 10 이거나 n_G3(PT-B) = 10 | 55 % | 틀림 (둘 다 0) |
| 8 | n_G3(PV-A) ≤ 5 이고 n_G3(PV-B) ≤ 5 | 45 % | 맞음 |
| 9 | H-token | 참 30, 거짓 35, 가를 수 없음 35 % | 거짓 |
| 10 | H-form | 참 30, 거짓 15, 가를 수 없음 55 % | 참 |
| 11 | PT-B 의 1.00 배 e 가 여섯 이상에서 0.20 을 넘는다 | 55 % | 틀림 (가운데 크기의 e 는 0.143 이하) |
| 12 | H-out (small) 을 읽게 되고 참이다 | 5 % | 틀림 (읽지 않음) |
| 13 | bench 에서 tier 1 이 맞지 않는다 | 75 % | 맞음 (tier 3) |

## 6 Limits

1. 설계 11절의 한계 1–11 이 남는다. 특히 tier 3 (batch 8) 은 설계의 tier 1 (batch 24) 보다 적은 sample 을 본다. Hamiltonian 꼴의 실패가 이 recipe 와 batch 에 달렸는지는 이 시험이 가르지 않는다. 같은 recipe 의 PT-C 가 넘었으므로 recipe 전체의 문제는 아니다.
2. seed 는 둘이다.
3. H-out 은 읽지 못했다. cloth 에서 Hamiltonian 꼴의 범위 밖 판정은 이 시험으로 나오지 않는다.

## 7 For Lab (Designer 의 의견)

- cloth 의 고정 DINOv2 token 위에서 LeHami 의 Hamiltonian 꼴은 one step 의 움직임부터 배우지 못했다. T 의 꼴 (MLP, quadratic) 과 상관없다. 같은 조건의 free 꼴은 배웠다.
- 다음 시험의 후보 (Designer 의 의견, 할지는 Lab 이 정한다): 같은 token 과 recipe 에서 Hamiltonian 꼴에 감쇠나 port 항을 더한 arm. cloth 는 마찰로 멈추는 계라 보존 꼴이 맞지 않을 수 있다 (2절의 Designer 의 읽기). K7 에서 감쇠가 cloth 의 G2 를 고치지 못한 기록 (3.2) 이 있으므로, 이번에는 G3 (one step) 를 먼저 보는 작은 시험이 맞다.
- 진행 중인 solver step 과 T 포화 설계는 이 결과와 상관없이 바꾸지 않고 쓴다 (one step 의 꼴을 보는 측정이라 gate 를 넘지 못한 run 에서도 정의된다. solver step 설계 한계 6).

## 8 Stage 0 note

- Stage 0 의 값 (1절) 은 Stage 0 의 V 뒤 이 file 에 처음 적었다. 그 사이에 Stage 0 의 판정 문장은 따로 쓰지 않았다.

## 9 Comparison with Analyst's sealed reading

- 견준 file: `results/lab/analysis/lehami_lc6patch/analyst_arms_reading.json` (sha256 `83485b6a1e72a9dd`, script `arms_analyst_read.py` `845d6277`, lab-snap `cce8d5cf`). 1–8절이 lab-snap `5196b8dc` (2026-12-02 23:25:25 UTC, sha256 `c89d31f3b68b1069`) 에 들어간 뒤 열었다 (2026-12-02T23:25:50 UTC).
- 같은 것: arm 여섯의 n_G1, n_G2, n_G3 와 gate, 발산 없음, 빠진 run-checkpoint 없음, V-ref (Analyst 가 Stage 0 에서 다시 냄: G1, G2, G3 모두 열 개), 다섯 가설의 표시 (H-gate 거짓, H-token 거짓 (A, B 두 꼴을 씀), H-form 참, H-out 둘 다 읽지 않음), 예측 5–12 의 결과.
- 다른 것: 없다. Analyst 는 예측 1–4 (Stage 0) 와 13 (tier) 을 내지 않았다.
- 고침 (2026-12-02T23:27:39 UTC, Analyst 의 알림): 예측 1–4 는 Analyst 의 Stage 0 봉인 읽기 `results/lab/analysis/lehami_lc6patch/analyst_stage0_reading.json` (sha256 앞 `476cc446`, lab-snap `612e3517`, 2026-11-30) 에 있고 넷 모두 맞음으로 5절과 같다. 위 줄의 "예측 1–4 를 내지 않았다" 는 이 arm 의 읽기 file 에 없다는 뜻으로 고친다. 13 (tier) 은 Analyst 가 내지 않았다.

## Record

- 2026-12-02T23:25:03 UTC: 1–8절을 썼다 (Engineer 의 V 뒤, Analyst 의 봉인된 읽기를 열기 전).
- 2026-12-02T23:25:50 UTC: Analyst 의 봉인된 읽기를 열고 견주었다 (9절). 다른 것은 없다. 앞 판은 lab-snap `5196b8dc`, sha256 `c89d31f3b68b1069` 다.
- 2026-12-02T23:27:39 UTC: 9절에 고침 줄을 더했다 (Analyst 의 Stage 0 봉인 읽기에 예측 1–4 가 있고 같음). 앞 판은 sha256 `84df11b341a743e5` (lab-snap `d92a504c`) 다.
