# Pour Water R-TF, seed 0 과 1 의 읽기

시각 2026-12-10T10:38:17Z. b 판 2026-12-10T10:41:41Z: 앞 판 (75b2624f) 에서 R̄ 표의 PT-C s1 물 적음 칸과 gate 표의 R-TF s0 G3 칸을 고치고, 3 절에 Real 과 Enc-Dec 값의 출처를 적었다 (Engineer text check, ptc_other §86). 판정은 같다. 읽기 script `po_rtf_read_v4.py` (sha256 0e0276b2, 값을 내기 전에 SHA256SUMS 에 적음), 출력 `po_rtf_read_v4_pour_seeds_20261210T103742Z.json` (3f95b9b2). 평가 file 31 개의 sha256 은 `runs/lab/hardware/card_effect/pour_report/inputs.txt` (68b70a4e) 와 모두 같다. 이 글을 쓸 때 생산 report 의 `values.json` 과 `tables.md` 는 열지 않았다. 열기 전에 알고 있던 것은 Engineer 알림 둘이다: 두 행의 seed 1 이 gate 에서 빠졌다는 것, card 차이에 관한 limits 문장.

규칙은 design `20261208_ptc_other_datasets` 29–30 절 (fdcbe643) 이다. 문턱과 gate 는 앞 절과 같다.

## 1 Gate

checkpoint 다섯 (e26–e30), 범위 안 50 episode. 통과 조건은 G1 0.90–1.10, G2 ≤ 0.20, G3 ≤ 0.80 이 다섯 가운데 넷 이상에서 맞는 것이다.

| row, seed | 통과 checkpoint | G1 | G2 | G3 |
|---|---|---|---|---|
| PT-C s0 | 5/5 | 0.996 | 0.046–0.068 | 0.690–0.691 |
| PT-C s1 | 0/5 | 0.996 | 0.088–0.106 | **0.836–0.838** |
| R-TF s0 | 5/5 | 0.996 | 0.170–0.183 | 0.597–0.598 |
| R-TF s1 | 0/5 | 0.996 | **0.261–0.366** | 0.597–0.598 |

seed 1 은 두 행 모두 다섯 checkpoint 에서 gate 를 넘지 못했다. 걸린 항은 PT-C 가 G3, R-TF 가 G2 다. 29.2 절은 한 행의 seed 1 만 빠지는 경우를 정했고 두 행이 모두 빠지는 경우는 적지 않았다. 여기서는 두 행의 값을 seed 0 으로 두었다. 따라서 아래 판정은 seed 0 읽기를 다시 낸 것이고 **두 seed 확인이 아니다.** seed 0 의 점 값과 구간은 앞 읽기 (`po_rtf_read_v3_pour_s0_20261209T194736Z.json`) 와 차 0 이다.

## 2 R̄ (step 50–59)

R̄ 는 Enc-Dec 의 (범위 밖 − 범위 안) 물 pixel 차를 1 로 둔 비율이다. 1 이면 많은 (또는 적은) 물의 차를 그대로 그린 것이고 0 이면 범위 안과 같게 그린 것이다. 구간은 episode bootstrap 10,000 번의 95 % 다. 범위 안 n = 50, 물 많음 n = 24, 물 적음 n = 26. V-read (Enc-Dec / Real) 는 0.966, 0.989.

| 행 | 물 많음 R̄ | 물 적음 R̄ |
|---|---|---|
| Enc-Dec (정의) | 1 | 1 |
| DINO-WM | 0.094 | −0.009 |
| PT-C s0 | 0.055 | 0.127 |
| R-TF s0 | −0.238 | 0.228 |
| PT-C s1 (gate 밖, 서술) | −0.391 | 0.131 |
| R-TF s1 (gate 밖, 서술) | −0.757 | 0.356 |
| **D = R-TF − PT-C (seed 0)** | **−0.293 [−0.440, −0.110]** | **0.101 [−0.075, 0.331]** |

## 3 이른 채움

`r_early` 는 실제 물이 문턱에 닿기 전 frame 들의 평균 물 pixel 을 마지막 물 pixel 로 나눈 값이다. 낮을수록 미리 그리지 않은 것이다. 물 많음 24 episode.

| | Real | Enc-Dec | DINO-WM | PT-C s0 | R-TF s0 |
|---|---|---|---|---|---|
| r_early | 0.007 | 0.004 | 0.546 | 0.011 | 0.001 |

Real 과 Enc-Dec 값은 v4 출력에 없어 seed 0 읽기 `po_rtf_read_v3_pour_s0_20261209T194736Z.json` 의 `early_fill/high/quantities` 에서 가져왔다 (seed 와 상관없는 값이다). 나머지 셋은 v4 출력의 값이다.

Δ_r (R-TF − PT-C) = −0.011 [−0.018, −0.005]. 크기가 0.05 아래이고 구간이 −0.10 과 0.10 사이에 있어 "다르지 않다" 다.

## 4 판정

| 판정 | 결과 | 표시 |
|---|---|---|
| H-tf-pour-R (물 많음) | 거짓 | R-TF 가 덜 지킨다 |
| H-tf-pour-R-hold 물 많음 | 못 미침 | |
| H-tf-pour-R-hold 물 적음 | 가르지 못함 | |
| H-tf-pour-early-hold | 참 | 다르지 않다 |

모든 문장에 "seed 1 은 두 행 모두 gate; 값은 seed 0 이고 두 seed 확인이 아니다" 를 붙인다. 물 많음 문장에는 "원본의 물 많음 시험은 처음부터 컵 밖 물이 있다 (5.6 %)" 도 붙인다.

## 5 한계

- seed 1 의 값은 gate 를 넘지 못한 행의 값이라 판정에 쓰지 않았다.
- seed 1 의 평가는 RTX 3090, seed 0 과 DINO-WM 은 RTX 3060 에서 했다. 내 확인에서 Enc-Dec 의 band pixel 차는 칸마다 최대 3 px 이고 Real 은 같다. seed 1 은 판정에 들어가지 않으므로 이 차가 판정을 바꾸지 않는다.
- PT-C 대 DINO-WM 의 "물의 양" 판정과 예측 10–17 은 seed 0 읽기 그대로 둔다.
