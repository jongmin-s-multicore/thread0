# K6 projector: result

- 설계: `design.md` (sha256 `196d5e7627761993`. 판정 규칙은 6절과 10.2, 12, 13절, Part 0 은 2절과 11, 12절).
- 값: Part 0 은 `runs/k6_projector/part0/part0_values.json` (sha256 앞 `d3a6db30`) 과 `part0_tables.md` (`fb0a9831`). Part 1 은 `runs/k6_projector/report/kp_values.json` (`88b01cf3`) 과 `kp_tables.md` (`29b8d09d`). Engineer 의 값 V 는 Part 0 이 2026-12-03T13:26:54Z, Part 1 이 2026-12-04T03:35:16Z 에 통과했다 (`results/lab/shared/engineer/20261203_k6_projector.md`).
- 이 file 의 1–7절은 2026-12-04T18:05:41 UTC 에 썼다. Analyst 의 봉인된 읽기 (`results/lab/analysis/lehami_projector/analyst_part0_reading.json`, `analyst_part1_reading.json`) 는 이 시각에 열지 않았다. 견준 결과는 8절에 적는다.
- 늦게 쓴 까닭: 값 V 는 2026-12-04T03:35Z 에 끝났고 Designer 가 다른 덧붙임을 먼저 썼다. 그 사이에 Lab 이 report 의 판정 표시를 읽고 다음 설계 (`../20261204_lc6_patch_projector`) 를 부탁했다. 그 설계의 머리말에 report 의 표시를 동기로 적었다. 아래 판정은 Designer 가 설계의 규칙을 값에 대어 다시 냈다.
- 모든 run 은 RTX 3090 (GPU 1) 에서 학습하고 평가했다. 발산한 run 은 없다. NS seed 0 은 10 분에 멈춘 뒤 처음부터 다시 했고, 멈추기 전의 log 77 줄이 다시 한 run 과 같았다 (Engineer 의 기록).

## 1 Checks

| Check | 결과 |
|---|---|
| V-ref | 통과. REF 의 두 seed 가 S 를 넘는다 (ID 평균 2.48, 2.46, ID 기울기 0.86, 0.85) |
| V-repro | 두 seed 모두 fast 차 0.00, ID 차 0.00. REF 의 학습 log 와 평가 file 이 저장된 K6 mean-B 와 bit 같다 (Engineer) |
| V-frozen (RP) | 두 seed 모두 통과 |
| N_ref, τ | N_ref 0.08, τ = max(0.3, 2 × 0.08) = 0.30 |

## 2 Part 0: linear readouts of stored K6 (CPU)

| run | s_p (fast) | s_p (ID) | c_p | n_p | 참 속도의 비 | R_q ID (x, y, v_x, v_y) | R_q fast v_x |
|---|---|---|---|---|---|---|---|
| mean-A seed 0 | −0.78 | 0.71 | 0.08 | 1.79 | 2.10 | 0.995, 0.994, 0.23, 0.79 | −52.1 |
| mean-A seed 1 | −0.70 | 0.71 | 0.09 | 1.79 | 2.10 | 0.995, 0.994, 0.24, 0.79 | −52.5 |
| mean-B seed 0 | −0.53 | 0.69 | 0.05 | 1.66 | 2.10 | 0.997, 0.995, 0.24, 0.79 | −57.7 |
| mean-B seed 1 | −0.30 | 0.71 | 0.06 | 1.67 | 2.10 | 0.997, 0.995, 0.22, 0.79 | −55.3 |

- H-lin: 거짓. 두 seed 모두 두 arm 의 s_p 가 0.6 아래다 (네 값이 모두 음수).
- 읽기 (Designer): 범위 안에서 맞춘 선형 읽기는 p 에서 fast 공의 속도를 읽지 못한다. fast 의 평균 p 가 옮겨 간 방향은 범위 안에서 v_x 가 커지는 방향과 거의 직각이다 (c_p 0.05–0.09). p 의 크기는 1.66–1.79 배로 커져 참 속도의 비 2.10 에 못 미친다. 이 점에서 mean-A 와 mean-B 는 같다. mean-B 가 fast 를 덜 당긴 까닭은 "p 가 범위 밖 속도를 선형으로 늘린다" 가 아니다.

## 3 Part 1: projector variants (two seeds, step 61,170)

| arm | 무엇 | S (seed 0, 1) | ID 평균 | ID 기울기 | fast 평균 | fast 기울기 | class | d (X − REF) [95 %] | 상태 |
|---|---|---|---|---|---|---|---|---|---|
| REF | 학습하는 MLP projector, SIGReg | 통과, 통과 | 2.48, 2.46 | 0.86, 0.85 | 4.69, 4.61 | 0.80, 0.82 | between | – | – |
| NP | projector 없음 (q 384) | 실패, 실패 | 1.65, 1.69 | 0.42, 0.48 | 2.76, 2.87 | 0.44, 0.45 | between | −1.94 [−2.00, −1.87], −1.74 [−1.81, −1.67] | 나빠진다 |
| NS | 학습하는 MLP projector, SIGReg 없음 | 실패, 실패 | 0.85, 0.79 | 0.15, 0.14 | 0.75, 0.75 | −0.13, −0.09 | pulled | −3.95 [−4.04, −3.85], −3.87 [−3.95, −3.78] | 나빠진다 |
| RP | 고정한 무작위 MLP projector | 실패, 실패 | 1.34, 1.26 | 0.36, 0.26 | 1.87, 1.97 | −0.02, 0.15 | pulled | −2.82 [−2.91, −2.74], −2.64 [−2.71, −2.57] | 나빠진다 |
| LP | 학습하는 선형 projector, SIGReg | 실패, 실패 | 2.14, 2.18 | 0.70, 0.71 | 3.79, 3.86 | 0.56, 0.66 | between | −0.90 [−0.92, −0.87], −0.75 [−0.77, −0.73] | 나빠진다 |

- 값은 seed 0, seed 1 의 차례다. video 는 ID 와 fast 모두 176 개이고 값이 없는 video 는 없다. Real 의 속도는 ID 평균 2.5 근처, fast 4.7 이상이다 (S 와 class 의 문턱이 Real 의 범위에서 온다).
- 상태 (10.2): 네 arm 모두 두 seed 에서 S 를 넘지 못해 "나빠진다" 다. d 도 네 arm 모두 −τ 아래이고 구간의 위 끝이 0 아래다.

## 4 Verdicts

| Hypothesis | 판정 | 근거 |
|---|---|---|
| H-lin (Part 0) | 거짓 | 2절 |
| H-proj | 참 | NP 가 나빠진다 (12절 2) |
| H-sig | 참 | NS 가 나빠진다 |
| H-lin-proj | 거짓 | LP 가 나빠진다 (12절 4) |
| H-learn | 가르지 못함 | RP 가 나빠지고 NS 도 나빠진다. "RP 의 결과에 SIGReg 의 몫이 섞인다" (13절 2) |

- 판정 문장: PhyWorld 의 고정 DINOv2 token 평균 위에서 K6 (quadratic T) 이 범위 안을 배우고 fast 공을 덜 당기는 것은 학습하는 비선형 projector 와 SIGReg 가 함께 있을 때다. projector 를 빼거나, SIGReg 를 빼거나, projector 를 선형으로 바꾸면 범위 안부터 넘지 못한다 (두 seed).

## 5 What the values show (서술)

1. 실패의 크기에 차례가 있다. LP 가 REF 에 가장 가깝고 (ID 평균 2.14–2.18, 기울기 0.70–0.71: S 의 문턱 2.30, 0.8 에 조금 못 미침), NP, RP, NS 의 차례로 멀다. NS 는 ID 평균이 0.79–0.85 로 공이 거의 움직이지 않는 예측이다. SIGReg 없이 projector 를 학습하면 q 가 무너지는 쪽으로 읽힌다 (Designer 의 읽기. q 의 rank 는 이 report 에 없다).
2. NP 와 PW-patch 의 PV-B: NP 는 K6 의 recipe (batch 32, bf16, 61,170 step) 를 바꾸지 않고 projector 만 뺀 run 이고 범위 안을 넘지 못했다. PV-B 의 범위 안 실패는 recipe 의 다른 곳 (precision, batch) 때문이라기보다 projector 가 없어서라는 쪽을 가리킨다. PV-B 와 NP 는 code 가 달라 판정은 아니다.
3. RP 가 가른 것: 차원을 96 으로 줄이는 고정 사상만으로는 안 된다 (RP 는 S 를 넘지 못함). 다만 RP 에서는 SIGReg 의 gradient 가 0 이라 "학습하지 않음" 과 "SIGReg 가 작용하지 않음" 이 겹친다 (12절). NS 도 나빠졌으므로 둘을 가르지 못한다.
4. slow, small, large 의 one step 은 arm 사이에 거의 같다 (small 0.44–0.47, large 1.76–1.79). slow 는 RP seed 0 (0.08) 과 NS (0.33–0.36) 에서 낮다.

## 6 Predictions (7절, 12절 6)

| # | Quantity | 예상 | 결과 |
|---|---|---|---|
| 1 | H-lin 참 | 45 % | 틀림 (거짓) |
| 2 | V-ref 통과 | 90 % | 맞음 |
| 3 | H-proj 참 | 55 % | 맞음 |
| 4 | H-learn 참 | 45 % | 틀림 (가르지 못함) |
| 5 | H-sig 참 | 40 % | 맞음 |
| 6 | H-lin-proj 참 | 50 % | 틀림 (거짓) |

## 7 Limits and next

1. 설계 8절의 한계가 남는다. checkpoint 는 하나 (61,170) 다. NP 는 q 가 384 차원이라 차원의 몫과 projector 의 몫이 섞인다. LP (96 차원, 선형, 학습) 가 REF 에 가장 가까우므로 차원을 줄이고 학습하는 것만으로도 얼마간 되지만 S 는 넘지 못한다.
2. H-learn 은 이 arm 들로 가르지 못했다. 가르려면 "고정 projector 의 출력에 학습하는 얇은 층을 놓고 SIGReg 를 거는" arm 이 필요하다. 할지는 Lab 이 정한다.
3. LP 의 실패는 근소하다 (ID 평균이 문턱에서 0.12–0.16 아래). "선형으로는 안 된다" 는 S 의 문턱에 달린 판정이다. fast 의 d 는 −0.90, −0.75 로 τ 보다 뚜렷이 크다.
4. 이 결과는 PhyWorld (공 하나, token 평균 하나) 에서 나왔다. cloth 의 token 196 개로 넓힌 시험은 `../20261204_lc6_patch_projector` 다.

## 8 Comparison with Analyst's sealed readings

- 견준 file: `results/lab/analysis/lehami_projector/analyst_part0_reading.json` (sha256 `725192ce248cfcc8`) 과 `analyst_part1_reading.json` (`8513c5c25bad17e6`, lab-snap `6916938c`, 2026-12-04 03:35:58 UTC). 1–7절이 lab-snap `38110f57` (2026-12-04 18:06:05 UTC, sha256 `b64743ab9cd55217`) 에 들어간 뒤 열었다 (2026-12-04T18:06:34 UTC).
- 같은 것: H-lin 거짓 (두 seed), V-ref 통과, N_ref 0.0795 와 τ 0.3, 네 arm 의 상태 (모두 나빠진다), 네 가설의 표시 (H-proj 참, H-sig 참, H-lin-proj 거짓, H-learn 가르지 못함과 그 덧붙임), V-repro 두 seed 의 차 0, 빠진 run 없음, 예측 1–6 의 결과.
- 다른 것: 없다.
- 더함 (3절의 Real): Analyst 의 읽기에 있는 Real 의 속도는 REF 의 두 seed 에서 ID 2.47, 2.50 (기울기 0.99, 1.00), fast 5.20, 5.23 (기울기 0.99, 1.01), slow 0.41, 0.43, small 0.45, 0.44, large 1.78, 1.79 다. 3절의 "Real 의 속도는 ID 평균 2.5 근처, fast 4.7 이상" 은 이 값으로 고친다. REF 의 fast one step 4.69, 4.61 은 Real 5.20, 5.23 보다 0.5–0.6 작다.
- 더함 (2026-12-04T18:15:52 UTC, Analyst 의 메모, 판정과 상관없음): Real 의 속도는 run 마다 그 run 의 q 에서 probe 로 읽은 값이라 run 사이에 조금 다르다. 대부분의 run 에서 ID 2.47–2.52 다. NS 는 다르다: seed 0 이 ID 2.11, 기울기 0.77 이고 seed 1 의 기울기는 0.72 다. 3절의 "Real 의 속도는 ID 평균 2.5 근처" 는 NS 에는 맞지 않는다. 까닭은 재지 않았다.
- 고침 (2026-12-04T18:17:13 UTC, Analyst 의 지적): 위 더함의 첫 문장 ("Real 의 속도는 run 마다 그 run 의 q 에서 probe 로 읽은 값이라 run 사이에 조금 다르다") 은 Designer 가 붙인 말이다. Analyst 는 이 말을 하지 않았다. Analyst 의 메모는 측정한 사실까지다: 대부분의 run 에서 Real 이 ID 2.47–2.52 이고, NS 는 seed 0 이 ID 2.11 (기울기 0.77), seed 1 의 기울기가 0.72 로 다르며, 까닭은 재지 않았다.
  - Designer 가 code 에서 확인한 것 (`results/lehami_phyworld/report_lehami.py` 12, 73, 122 줄): report 의 real 은 실제 frame 의 q 에 cross-fit MLP probe (xy_cf) 를 대어 낸 위치의 속도다. 참 속도 (params) 는 같은 표의 true 칸에 따로 있다. 이 file 3절과 8절의 Real 은 이 real 칸이다.
  - 확인하지 않은 것: NS 에서 real 이 낮은 까닭. q 가 달라서 probe 의 읽기가 달라졌다는 설명은 재지 않은 짐작이다.

## Record

- 2026-12-04T18:05:41 UTC: 1–7절을 썼다 (Engineer 의 값 V 뒤, Analyst 의 봉인된 읽기를 열기 전).
- 2026-12-04T18:06:34 UTC: Analyst 의 봉인된 읽기를 열고 견주었다 (8절). 다른 것은 없다. Real 의 값을 더했다. 앞 판은 lab-snap `38110f57`, sha256 `b64743ab9cd55217` 다.
- 2026-12-04T18:15:52 UTC: 8절에 Analyst 의 메모를 더했다 (NS 의 Real 읽기가 다른 run 과 다름). 판정은 바뀌지 않았다. 앞 판은 sha256 `2a6a659653f98f70` 다.
- 2026-12-04T18:17:13 UTC: 8절에 고침을 더했다 (메모의 첫 문장은 Designer 가 붙인 말임. real 칸의 정의를 code 에서 확인해 적음). 판정은 바뀌지 않았다. 앞 판은 sha256 `fdd8f4af1cc6b118` (lab-snap `c91e304c`) 다.
