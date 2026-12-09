# Reading: LDR on DINOv2, PhyWorld D2 and D1 (seed 2), sealed script v5

- 읽은 때: 2026-12-08T16:51:50Z (같은 명령의 `date -u`). Analyst.
- 봉인 script: `ldr_read_v5.py` (sha256 `7ea22d47`). 명령: `ldr_read_v5.py runs OUT --vcode runs/ldr/pw/v_code.json`, rc 0.
- 출력: `ldr_read_20261208T165147Z.json` (sha256 `1f4a1ff1`).
- 입력:
  - Engineer 의 값 V 통과 목록 `runs/lab/hardware/pm/lists/ldr_pw_eval_D1_D2.sha256` (`583e83e7`, 47 file). 내가 `runs/ldr/pw` 에서 `sha256sum -c` 해 모두 OK 였다.
  - `D1_s2_vkp.json` (`ad3e11ac`), `D1_s2_vdec.json` (`6cc2b664`), V-code `v_code.json` (`de9ae274`, top, D2, D1 모두 passed).
- 학습 발산: `run_status_<row>.json` 이 없다. Hardware 의 말로는 통과한 runner 가 NONFINITE 로 멈춘 때만 이 file 을 쓴다. 16:52Z 에 host1 과 host2 에서 *_try1, NONFINITE, DIVERGED_*, run_status_* 가 없음을 확인했다. Engineer 의 학습 끝 확인 (D1 7d2deb14, D2 7397110d) 에도 NaN/inf 가 없다. v5 는 file 이 없으면 발산 없음으로 읽는다.
- D2-TF 는 아직 평가 file 이 없다 (host2, 20:25Z 어림). D2-cloth 도 평가 file 이 없다. 두 행은 "읽지 못함" 이고, 나오면 같은 v5 로 다시 돌린다.

## Rows (gate S and class, five checkpoints e26–e30)

gate S (PW-patch 의 도구): ID one step 평균 2.30–2.70, ID 안 slope ≥ 0.8, 읽을 수 있는 video 90 % 이상. 행은 다섯 가운데 넷 이상이면 넘는다. class 는 fast one step 의 class 다 (fast group 참값 평균 5.25, 학습 끝 3.97).

| 행 | gate S | class (다섯) | 판단 |
|---|---|---|---|
| D2 s2 (LDR dynamics, 고정 DINOv2 token) | 0 / 5 | pulled ×5 | 넘지 못함 |
| D1 s2 (같은 dynamics, DINOv2 위 keypoint 꼴 latent) | 5 / 5 | follows ×5 | 넘음 |
| PT-C s2 (짝) | 0 / 5 | pulled ×5 | 넘지 못함 |
| PT-C s0 (대신한 짝, 4.1 의 규칙) | 5 / 5 | between ×5 | 넘음 |

- D1 은 V-kp 와 V-dec 를 넘었다 (state 가 공의 자리를 담고, decoder 가 범위 밖 frame 을 그림).
- PT-C seed 2 가 gate S 를 넘지 못해, 짝은 PT-C seed 0 이다 ("짝은 PT-C seed 0 (host4, token file 이 다름)").

## Comparisons (d = video 평균 차, 속도 단위, video 짝 bootstrap 10,000 번 95 %)

| 견줌 | rollout k = 10: d [구간] (video 수) | 표시 | one step: d [구간] (video 수) | 표시 |
|---|---|---|---|---|
| D2 − PT-C | −0.130 [−0.368, 0.109] (145) | 읽지 않음 (D2 의 gate) | −0.935 [−0.951, −0.918] (176) | 읽지 않음 (D2 의 gate) |
| D1 − D2 | 0.320 [0.066, 0.556] (140) | 읽지 않음 (D2 의 gate) | 1.489 [1.454, 1.525] (176) | 읽지 않음 (D2 의 gate) |
| D1 − PT-C (서술, D2 가 넘지 못할 때) | 0.202 [0.100, 0.304] (142) | 가르지 못함 | 0.555 [0.522, 0.588] (176) | 더 따라간다 |
| D1 − DINO-WM (서술) | 0.121 [0.033, 0.207] (142) | 다르지 않다 | 0.780 [0.727, 0.832] (176) | 더 따라간다 |
| D2 − DINO-WM (서술) | −0.205 [−0.435, 0.031] (145) | 읽지 않음 (D2 의 gate) | −0.710 [−0.745, −0.674] (176) | 읽지 않음 (D2 의 gate) |

표시의 문턱: 더 따라간다 = d ≥ 0.3 이고 아래 끝 > 0, 다르지 않다 = |d| < 0.15 이고 구간이 −0.3 … 0.3 안, 덜 따라간다 = d ≤ −0.3 이고 위 끝 < 0, 그 밖은 가르지 못함. rollout 이 판정의 표시이고 one step 은 둘째 (서술) 다.

## Verdicts (4.2, sealed)

| 판정 | 결과 | 까닭 (v5 의 규칙) |
|---|---|---|
| H-D2 | 거짓 | D2 가 gate S 를 넘지 못함 (읽음) |
| H-D1 | 가르지 못함 | D2 가 gate S 를 넘지 못해 D1 대 D2 를 읽지 않음. D1 대 PT-C 는 서술 |
| H-TF | 읽지 못함 | D2-TF 평가 file 없음 |

- 봉인 문장: "D2 (LDR 의 dynamics) 는 gate S 를 넘지 못했다 (seed 하나, 예비)". L0 의 문장 ("원래의 LDR 은 그들의 빠른 공을 follows 로 낸다") 과 짝의 단서가 함께 나온다.

## Predictions (설계 10절)

| # | Quantity | 예상 | 결과 |
|---|---|---|---|
| 1 | D2 가 gate S 를 넘는다 | 40 % | 틀림 (0/5) |
| 2 | H-D2 참 | 15 % | 틀림 (거짓) |
| 3 | D2 의 fast one step class 가 다섯 가운데 넷 이상 follows | 15 % | 틀림 (pulled ×5) |
| 4 | D1 이 V-kp 와 V-dec 를 넘는다 | 45 % | 맞음 |
| 5 | D1 이 gate S 를 넘는다 (V-kp, V-dec 를 넘은 뒤) | 50 % | 맞음 (5/5) |
| 6 | H-D1 참 | 25 % | 봉인 출력은 False. 판정이 "가르지 못함" (D2 가 gate 를 넘지 못해 D1 대 D2 를 읽지 않음) 이라 참이 아니다. 가설을 시험하지 못한 경우다 |
| 7 | H-TF 참 | 35 % | 읽지 못함 (D2-TF 평가 전) |
| 8 | D2-cloth 가 gate (V-frame 포함) 를 넘는다 | 15 % | 읽지 못함 (평가 전) |

## Notes (서술, 판정 밖)

- D2 는 다섯 checkpoint 모두 pulled 이고 gate S 를 넘지 못했다. 어느 칸에서 떨어졌는지는 봉인 출력에 없다 (v5 는 checkpoint 마다 S 와 class 만 적는다). Engineer 의 값 V 기록 (`engineer_ldr_dinov2_at_20261208T165140Z.md`, b938812f) 에 따르면 다섯 모두 real_frame_readout 은 참이고 id_one_step 이 거짓이다. 곧 범위 안 (ID) 의 one step 속도가 2.30–2.70 밖이다. 이것은 Engineer 의 말이고 나는 따로 셈하지 않았다.
- D1 은 같은 LDR dynamics 에 DINOv2 위 keypoint 꼴 latent 를 쓴 행이다. 다섯 모두 follows 이고, one step 에서 PT-C s0 과 DINO-WM 보다 더 따라간다 (d 0.555, 0.780). rollout k = 10 에서는 PT-C s0 과 가르지 못함 (d 0.202, 문턱 0.3 아래) 이고, DINO-WM 과는 다르지 않다 (d 0.121).
- D2 (token 위의 같은 dynamics) 는 one step 에서 PT-C s0 보다 0.935 낮다. 같은 걸음을 DINOv2 token 에 바로 쓰면 빠른 공을 범위 쪽으로 옮기고, keypoint 꼴 좌표를 넣으면 따라간다. 이것은 seed 하나의 서술이다. Designer result 1.3 의 틀 ("D2 가 between 이나 pulled 이고 D1 이 follows: 옮김은 걸음이 쓰는 좌표 쪽에 있다") 의 둘째 줄에 해당한다. 다만 H-D1 은 v5 규칙으로 가르지 못함이라 판정으로 쓰지 않는다.
- 짝이 PT-C seed 0 (host4) 이라 card 와 token file 이 다르다 (4.1 의 단서).
