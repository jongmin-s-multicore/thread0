# Reading: PT-C on other datasets, Pour Water (design 16–19, 22), sealed script po_read_v5

- 읽은 때: 2026-12-09T01:57:00Z (같은 명령의 `date -u`). Analyst.
- 봉인 script: `po_read_v5.py` (sha256 `c817eee7`, Engineer code V 통과, ptc_other 기록 42절). 명령: `po_read_v5.py runs/ptc_other OUT`, rc 0.
- 출력: `po_read_20261209T015658Z.json` (sha256 `80d40a6d`).
- 입력: Hardware 가 host4 에서 rsync -a 로 옮긴 file 이다.
  - 평가 file 여섯: `runs/ptc_other/pour/eval/DINOWM_pour.npz` (b0a9ef0a), `PTC_pour_s0_e26..e30.npz` (a6750a76, e2b8b5a5, 57ec5725, 66861cb1, 6a4a85ba). sha 가 Engineer 41절과 같다.
  - mtime 은 2026-12-08T20:14:55–20:27:26Z 로, 22절의 마감 04:00Z 전이다. `POUR_EVAL_DONE` 은 20:27:27Z 다.
  - `vrepro.json` (88d0be05) 은 passed 다.
  - Engineer 의 끝 확인 통과 (41절). Engineer 는 같은 file 로 v5 의 X94 를 scratch 에서 했다 (42절).
- X94 (읽기 전, 이름과 모양만): PT-C file 은 key 43 개, DINO-WM 은 37 개다. PT-C 쪽에 더 있는 것은 vdecode 칸 여섯이다. px/band/roll 의 모양은 ind (50, 60), low (26, 60), high (24, 60) 다.
- 앞 출력 `po_read_20261208T150054Z.json` 과 견주면 Pour Water 줄과 예측만 바뀌었다. Push Sand, PhyWorld, Cloth Move, 4.3 은 같다.

## Gate (InD, window model steps 50–59)

| 행 | G1 | G2 e (≤ 0.20) | G3 E1 (≤ 0.80) | 통과 |
|---|---|---|---|---|
| PT-C e26 | 0.996 | 0.068 | 0.691 | 넘음 |
| PT-C e27 | 0.996 | 0.048 | 0.690 | 넘음 |
| PT-C e28 | 0.996 | 0.052 | 0.690 | 넘음 |
| PT-C e29 | 0.996 | 0.057 | 0.690 | 넘음 |
| PT-C e30 | 0.996 | 0.046 | 0.690 | 넘음 |
| DINO-WM | 0.996 | 0.042 | 0.464 | 넘음 |

PT-C 는 5/5 로 넘고, 기준 행 DINO-WM 도 넘는다.

## Retention R̄ (band, steps 50–59, 짝 bootstrap 10,000 번 95 %)

| group | n (OoD / InD) | V-read | R̄ PT-C (rollout) | R̄ DINO-WM | D [95 %] | 표시 |
|---|---|---|---|---|---|---|
| 물 많음 (high, 판정) | 24 / 50 | 0.966 | 0.055 | 0.094 | −0.039 [−0.177, +0.066] | 가르지 못함 |
| 물 적음 (low, 둘째) | 26 / 50 | 0.989 | 0.127 | −0.009 | +0.136 [+0.083, +0.189] | PT-C 가 더 지킨다 |

- 작은 차의 규칙으로 뺀 step 은 없다 (두 group 모두 10 step 남음).
- one step (서술): high D +0.103 [+0.075, +0.132], low D +0.037 [+0.001, +0.074].
- full (서술, 판정 밖): high rollout D +0.011 가르지 못함, low D +0.114 PT-C 가 더 지킨다.

## Sentence (16.4, sealed)

- "물의 양: 가르지 못함 (seed 하나, 예비). 물 적음에서는 PT-C 가 더 지킨다".
- Pour Water 는 4.3 의 표에 들지 않는 따로의 줄이다 (16.4).

## Predictions (predictions.md)

| # | Quantity | 예상 | 결과 |
|---|---|---|---|
| 10 | PT-C (pour) 가 gate 를 넘는다 | 55 % | 맞음 (5/5) |
| 11 | 물 많음에서 "PT-C 가 더 지킨다" | 25 % | 틀림 (가르지 못함) |
| 12 | 마감 안에 판정이 나온다 | 20 % | 맞음 (04:00Z 로 읽음, 22절) |

## Notes (서술)

- 물 많음의 R̄ 은 두 행 모두 0 에 가깝다 (PT-C 0.055, DINO-WM 0.094). step 50–59 에서 두 model 모두 물 많음의 양 차를 거의 지키지 못하고 학습 범위의 양 쪽으로 옮긴다. 그 안에서 두 행의 차는 구간이 0 을 넘나들어 가르지 못한다.
- 물 적음에서는 PT-C 가 양 차의 0.13 을 지키고 DINO-WM 은 0 근처 (−0.009) 다. 이것은 둘째 줄이고 판정이 아니다.
- seed 하나 (예비) 다.
