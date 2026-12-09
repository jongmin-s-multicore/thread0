# Reading: design 60, R1 with three seeds (0, 1, 2), sealed script pm_r1seeds_v2

- 읽은 때: 2026-12-09T01:50:20Z (같은 명령의 `date -u`). Analyst.
- 봉인 script: `pm_r1seeds_v2.py` (sha256 `4f79120c`, Engineer code V 통과).
- 명령: `pm_r1seeds_v2.py runs/ptc_mech OUT --eye analysis/ptc_mechanism/eye_analyst.json --long-runs runs/long_rollout --long-store data_ssd/long_rollout`, rc 0, record_problems 없음.
- 출력: `pm_r1seeds_20261209T015017Z.json` (sha256 `8737432e`).
- 입력:
  - R1 s1, s2 평가 file 은 Engineer 의 끝 확인을 통과했다 (Engineer 의 말, EVAL DONE s1 57228058, s2 f0a9d2d9). mtime 은 2026-12-08T22:27–22:44Z 로 04:00Z 전이다.
  - 발산: r1_s1, r1_s2 에 R1_DONE 이 있고 R1_DIVERGED 는 없다.
  - 두 눈 셈:
    - Engineer 의 vframe_eye2_R1_s1.json (76ea1da0) 과 vframe_eye2_R1_s2.json (2436f7f2) 은 locked 2026-12-09T01:49:11Z 다.
    - 내 eye_analyst.json 의 "R1s1", "R1s2" 행은 utc 01:50:07Z 다 (eye_analyst 703af4fd).
    - 나는 내 셈을 적기 전에 Engineer 의 셈과 두 seed 의 지표를 열지 않았다 (잠김 시각과 checkpoint 이름만 봄).
    - 내 셈에서는 열 checkpoint 의 90 장 모두 천 한 덩어리다.
- X94 (읽기 전, 이름과 모양만): 평가 file 열 개 모두 key 109 개이고, 모양이 R1_s0 와 같다.
- seed 0 의 앞 읽기 `pm_r1seeds_20261208T163925Z.json` (55136908, `reading_r1seeds_s0.md`) 를 이 읽기가 바꾼다 (60.3 의 셋 seed 경우).

## Seeds (60.1, 60.3)

| seed | 상태 | gate 와 눈을 넘은 checkpoint |
|---|---|---|
| 0 | pass | 5/5 |
| 1 | pass | 5/5 |
| 2 | pass | 5/5 |

세 seed 모두 넘는다. 60.2 의 두 seed 이상 규칙 (max/min seed 조건) 을 쓴다.

## 60.2: R1 against C and B (rollout u, n 100 episode, 13.1 의 bootstrap 10,000 번)

| 크기 | u R1 (s0, s1, s2; 평균) | ref u (seed 평균) | D [95 %] | 표시 |
|---|---|---|---|---|
| 4.2 vs C | 0.095, 0.101, 0.103; 0.100 | 0.186 | −0.086 [−0.102, −0.072] | 가르지 못함 |
| 4.2 vs B | 같음 | 0.296 | −0.197 [−0.232, −0.168] | R1 이 덜 옮긴다 |
| 2.48 vs C | 0.117, 0.134, 0.125; 0.125 | 0.149 | −0.024 [−0.056, +0.004] | 다르지 않다 |
| 2.48 vs B | 같음 | 0.281 | −0.156 [−0.212, −0.114] | R1 이 덜 옮긴다 |
| 2.00 vs C | 0.106, 0.115, 0.066; 0.096 | 0.132 | −0.036 [−0.125, +0.020] | 가르지 못함 |
| 2.00 vs B | 같음 | 0.361 | −0.265 [−0.464, −0.157] | R1 이 덜 옮긴다 |

- 4.2 배 R1 대 C 의 표시가 "가르지 못함" 인 까닭: D −0.086 이 문턱 −0.10 에 닿지 않는다. 다른 두 조건은 넘는다. 위 끝 −0.072 < 0 이고, R1 의 세 seed 최대 (0.103) 가 C 의 세 seed 최소 (0.177) 보다 작다.
- 봉인 문장: "R-TF (PT-C 꼴, teacher forcing) 는 4.2 배 천에서 C 와 가르지 못한다 (cloth mid4, 세 seed)".
- 나란히 적는 것 (60.2, 서술): R 의 예측 (27.3) 은 "R1 이 C 보다 더 옮긴다" 였고, Paper 의 예측은 "R1 이 C 보다 덜 옮긴다" 였다. 4.2 배의 D 는 덜 옮기는 쪽이고 세 seed 가 모두 C 보다 작지만, 문턱에 닿지 않는다. R 의 판정 (거짓, E4) 은 60절이 바꾸지 않는다.

## 60.4 in-range bias b (narrative)

b = step 4–12 평균 ln(Σ roll_k ÷ Σ px_pair_k). 양수면 크게 그린다.

| set | R1 s0 | R1 s1 | R1 s2 | R1 평균 | C 평균 (앞 읽기) |
|---|---|---|---|---|---|
| 0.60 | 0.026 | 0.044 | 0.055 | 0.042 | 0.018 |
| 0.80 | 0.012 | 0.015 | 0.043 | 0.023 | −0.003 |
| 1.00 | 0.022 | 0.006 | 0.027 | 0.018 | 0.007 |
| 1.25 | 0.025 | 0.023 | 0.031 | 0.026 | −0.004 |
| 1.60 | 0.032 | 0.028 | 0.040 | 0.034 | −0.008 |

- 세 seed 모두 다섯 set 에서 양수다 (exp(b) 1.006–1.057). seed 0 만의 읽기 (1.01–1.03 배) 보다 seed 2 가 조금 더 크게 그린다.
- 셈의 예 (12절과 같은 꼴, 측정 아님): 4.2 배 d 0.841 에서 R1 평균 b (1.00 배 0.018, 1.60 배 0.034) 는 u 를 약 0.02–0.04 낮출 수 있다. C 의 b (1.00 배 +0.007, 1.60 배 −0.008) 를 빼면 R1 − C 의 차 가운데 약 0.01–0.05 가 치우침에서 올 수 있다. D −0.086 은 그보다 크지만, 치우침을 빼면 문턱 −0.10 에서 더 멀어진다.
- 긴 rollout 1.00 배 b: R1 s0 만 있다 (W1 0.064, W2 0.230, W3 0.123). R1 s1, s2 의 긴 rollout 평가는 아직 없다 (Lab 의 말로 준비 중).
