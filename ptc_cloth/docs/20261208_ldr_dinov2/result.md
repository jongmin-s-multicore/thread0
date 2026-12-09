# LDR on frozen DINOv2: result

- 설계: `design.md` (21절까지). L0 의 규칙은 3.4 와 13절, 연결은 6절과 14.3 이다.
- 이 file 은 뒤에 덧붙이기만 한다. 1절은 L0 (판정 밖의 읽기), 2절은 봉인 읽기와의 견줌이다. D2, D2-TF, D1, D2-cloth 는 값이 나오면 새 절로 쓴다.

## Note: what was seen before this file

- 설계 0절의 노출에 더해, Designer 는 1절을 쓰기 전에 Engineer 기록 (`shared/engineer/20261208_ldr_dinov2.md` 의 "L0 출력의 끝 확인과 값 V" 절) 을 읽다가 L0 의 쪽 값과 class (빠른 쪽 follows) 를 보았다. 1.1 의 값은 그 뒤 Designer 가 출력 file 에서 규칙대로 따로 낸 값이다. D2, D2-TF, D1, D2-cloth 의 값은 보지 않았다. 봉인 읽기 (`analysis/ldr_dinov2/reading_l0.md`) 는 이 절이 lab-snap 에 들어간 뒤에 연다.

## 1 L0: the public LDR checkpoint (2026-12-08T16:19:10 UTC, 봉인 읽기를 열기 전)

### 1.0 Sentence

- 범위: LDR 공개 checkpoint (`256x256/single_task/parabola.pt`), 저자의 PhyWorld 꼴 parabola 평가 set (ID 160, OOD 200 clip), 저자의 평가 법 (`metrics.py` 의 빨간 pixel 로 읽은 공의 가로 속도).
- 문장: "원래의 LDR 은 학습 범위 [1, 4] 보다 빠른 공 (88 clip, 참 속도 평균 5.29) 을 follows 로 낸다. rollout k = 1–10 의 속도 평균 5.29, 참 속도에 대한 기울기 1.00, k = 10 의 속도 5.21 이다 (공개 checkpoint, 부호 있는 속도, 저자의 평가 법). 저자의 부호 없는 OOD 위치 오차 (0.040) 와 같은 쪽이고, 범위 쪽 옮김을 숨기지 않았다."
- 6절의 읽기: "고정 걸음 (속도에 선형인 위치 갱신, 계수 1) + 구조화된 좌표 (keypoint 꼴 latent, scratch encoder)" 의 꼴이 범위 밖 빠른 공의 속도를 지킨다는 문헌 쪽의 근거로 서술에 적는다 (14.3: 1장의 LeWM 쪽 결과와 같은 쪽, 1장의 범위를 넘는 말은 쓰지 않음).

### 1.1 Values (3.4, 13.2, 13.3)

| 쪽 | clip (씀) | 속도 평균 | 참 속도 평균 | 기울기 | k = 10 평균 (clip) | class |
|---|---|---|---|---|---|---|
| 빠른 쪽 (\|v\| > 4) | 88 (88) | 5.287 | 5.291 | 1.002 | 5.207 (51) | follows (문턱: 평균 ≥ 4.741, 기울기 ≥ 0.5) |
| 범위 안 (1–4) | 202 (202) | 2.502 | 2.506 | 0.996 | 2.502 (202) | (서술) |
| 느린 쪽 (\|v\| < 1) | 70 (70) | 0.474 | 0.473 | 1.016 | 0.478 (70) | (서술) |

- V-read-L0 (13.3): GT frame 을 `metrics.py` 로 읽은 속도와 simulator 속도의 쪽 평균 차 −0.021, −0.002, −0.010 (빠름, 느림, 안), 기울기 0.997, 0.995, 0.996. simulator 차분 ÷ 0.1 과 init[1] 의 차 0.000. 둘 다 넘어 L0 를 읽는다.
- 빠른 쪽 88 clip 가운데 37 은 frame 13 에서 공이 화면 밖이라 k = 10 값이 없다 (51 clip 으로 냄). 쪽 평균과 기울기는 88 clip 모두 (쓸 수 있는 k 가 셋 이상) 에서 냈다. 예측 mask 가 빈 frame 은 0 이다.
- 입력과 계산: `runs/ldr/l0/l0_clips.npz` (host1 RTX 3060 의 run, Engineer 의 끝 확인 통과). Designer 의 계산 `designer_calc/l0_calc.py` (sha256 `7ecd6425172b27c8`), 출력 `l0_calc.json` (`477da140998a8119`). Engineer 의 값 V 와 같다.

### 1.2 Predictions read here

| # | Quantity | 예상 | 결과 |
|---|---|---|---|
| 9 | L0 의 빠른 쪽 class 가 follows | 55 % | 맞음 |
| 10 | L0 의 빠른 쪽 k = 10 속도가 학습 끝 4 보다 크다 | 75 % | 맞음 (5.21) |

### 1.3 How D2 against L0 will be read (서술의 틀, D2 의 값 전)

- 행의 짝: L0 는 "LDR 의 dynamics + LDR 의 표현 (scratch encoder, keypoint latent)" 이다. D2 는 "같은 LDR 의 dynamics + 고정 DINOv2 token" 이다. D1 은 "같은 dynamics + DINOv2 위의 keypoint 꼴 latent" 다. PT-C 와 K6 mean-B 는 DINOv2 위의 학습한 걸음이다.
- 읽기 (설계 6절과 14.3 의 줄 안에서, 서술):
  - D2 가 follows (gate S 를 넘고 fast 가 다섯 가운데 넷 이상): 같은 고정 걸음이 DINOv2 token 위에서도 빠른 공의 속도를 지킨다. DINOv2 위의 PT-C 와 DINO-WM 이 범위 쪽으로 옮기는 까닭은 표현보다 학습한 걸음 쪽에 있다고 읽는다.
  - D2 가 between 이나 pulled 이고 D1 이 follows: 같은 걸음과 같은 encoder 에서 latent 의 좌표 (공의 자리에 선형인 keypoint) 가 갈랐다. 옮김은 걸음이 쓰는 좌표 쪽에 있다.
  - D2 와 D1 이 모두 between 이나 pulled: L0 와의 차는 표현 쪽 (DINOv2 encoder 와 그 위의 좌표) 에 있다. 1장의 "DINOv2 에서는 between" 과 같은 쪽이다.
- 단서 (이 견줌을 원인의 판정으로 쓰지 않는 까닭):
  1. L0 와 D2 는 data 가 다르다 (저자의 parabola set 과 랩의 PhyWorld set). 학습 범위는 [1, 4] 와 1.015–3.970 으로 거의 같다.
  2. 도구가 다르다. L0 는 `metrics.py` 의 빨간 pixel 이고, D2 는 PW-patch 의 decoder 와 mask 다. L0-ours (같은 checkpoint 를 랩의 도구로 읽음) 는 하지 않았다.
  3. 학습이 다르다. L0 는 저자의 pixel loss 와 학습량이고, D2 는 랩의 token loss 와 61,170 step 이다.
  4. seed 하나다.
- 이 틀은 D2 의 값이 나온 뒤 새 절에서 바꾸지 않고 쓰고, 판정 (H-D2, H-D1) 은 4.2 의 규칙으로 따로 낸다.

## 2 Comparison with the Analyst's sealed reading of L0 (2026-12-08T16:19:54 UTC)

- 연 것: `results/lab/analysis/ldr_dinov2/reading_l0.md` (sha256 `abfe921e35e485fa`), 출력 `ldr_read_20261208T161605Z.json` (`4f47b18fbf043c23`), 봉인 script v5 (7ea22d47). 1절이 lab-snap 57f09d67 (16:19:38Z) 에 들어간 뒤에 열었다.
- 같은 것: 세 쪽의 clip 수, 참값 평균, L0 평균, 기울기, k = 10 의 평균과 clip 수 (범위 안 k = 10 은 2.501 과 2.502 로 넷째 자리 반올림의 차), V-read-L0 의 통과, 빈 예측 frame 0, 빠른 쪽 class follows, 예측 9, 10 맞음.
- 다른 것: 없다. V-read 의 평균 차를 1.1 은 부호 있는 값 (−0.021 등), 봉인 읽기는 절대값으로 적었다.
- 봉인 읽기에만 있는 것 (서술): 학습한 κ 0.185. 저자의 OOD 위치 오차 0.0398 (저자 0.040), ID 0.0310. 빠른 쪽에서 k = 10 이 빠진 37 clip 은 참값 (simulator 자리) 이 frame 13 에서 NaN 이라 빠졌다 (frame 10–13 에서 NaN 인 clip 2, 10, 20, 37). k = 10 의 5.207 은 frame 13 까지 장면 안에 있던 clip 쪽으로 치우칠 수 있다. 1.1 의 "화면 밖" 은 이 읽기로 고쳐 읽는다 (까닭은 확인하지 않음).
- 문장 (1.0) 은 바뀌지 않는다.

## 3 Correction: the in-range k = 10 value (2026-12-08T16:21:09 UTC, Analyst 의 견줌 `result_compare_l0.md` f3db5f07)

- 1.1 의 범위 안 k = 10 평균 "2.502" 는 2.501 이다. `l0_calc.json` 의 값은 2.5014995 이고, Designer 가 넷째 자리로 먼저 반올림한 수 (2.5015) 를 다시 셋째 자리로 반올림해 2.502 로 적었다. 봉인 출력과 같은 값이다. 2절의 "넷째 자리 반올림의 차" 도 이 줄로 바꿔 읽는다. 서술 칸이라 class 와 예측에 닿지 않는다.
- 37 clip 이 빠진 까닭: 1.1 (Designer), Engineer 기록, 봉인 읽기 가운데 까닭을 따로 확인한 쪽은 없다. 확인한 사실은 참값 자리가 frame 13 에서 NaN 이라는 것까지다.

## 4 PhyWorld: H-D2 and H-D1 (2026-12-08T16:55:03 UTC, 봉인 읽기를 열기 전)

### 4.0 Sentences for Paper

- H-D2: 거짓. LDR 의 dynamics 를 고정 DINOv2 token 위에 둔 D2 (seed 2) 는 PhyWorld 의 범위 안 gate S 를 checkpoint 다섯 가운데 하나도 넘지 못했다 (0/5). 빠른 공의 one step 은 다섯 모두 pulled 다 (평균 3.29, 참 5.25).
- H-D1: 가르지 못함 (짝 D2 가 gate 를 넘지 못함, 4.2 의 표). D1 (같은 dynamics, DINOv2 위의 keypoint 16 개 latent) 은 V-kp, V-dec, gate S 를 모두 넘었고 (5/5), 빠른 공의 one step 이 다섯 모두 follows 다 (평균 4.78).
- 문장 (seed 하나, 예비, 설계 5절과 14.3): "같은 LDR 적분을 고정 DINOv2 token 위에 두면 빠른 공을 따라가지 못했다 (D2). 같은 적분이 DINOv2 위의 keypoint 좌표를 쓰면 one step 에서 빠른 공을 따라갔다 (D1). D1 의 rollout k = 10 은 평균 3.97 로 학습 끝 (약 4) 근처다."
- H-TF 는 D2-TF 의 평가 뒤에 낸다.

### 4.1 Values

| 행 | gate S (5 가운데) | class (one step, 다섯) | 빠른 공 one step 평균 | 빠른 공 rollout k = 10 평균 |
|---|---|---|---|---|
| D2 s2 | 0 | pulled 5 | 3.292 | 3.642 |
| D1 s2 | 5 | follows 5 | 4.782 | 3.970 |
| PT-C s2 (짝) | 0 | pulled 5 | 3.695 | 3.435 |

| 견줌 | rollout k = 10: d [95 %] (video) | 표시 | one step: d [95 %] | 표시 |
|---|---|---|---|---|
| D2 − PT-C | +0.207 [−0.024, +0.450] (145) | 가르지 못함 | −0.403 [−0.427, −0.378] | 덜 따라간다 |
| D1 − D2 (서술, D2 의 gate) | +0.320 [+0.066, +0.556] (140) | (더 따라간다) | +1.489 [+1.454, +1.525] | (더 따라간다) |
| D1 − PT-C (서술, 4.2 끝 줄) | +0.513 [+0.425, +0.600] (142) | (더 따라간다) | +1.087 [+1.039, +1.135] | (더 따라간다) |

- 4.2 대로 두 행이 gate 를 넘을 때만 표시를 낸다. D2 와 PT-C 가 gate 를 넘지 못해, 위 표의 표시는 규칙의 문턱을 값에 대어 본 것 (괄호) 이고 판정이 아니다. D2 − PT-C 의 줄도 같은 까닭으로 H-D2 에 쓰지 않는다 (H-D2 는 D2 의 gate 로 거짓).
- D1 의 앞 확인: V-kp 통과 (실제 frame 의 head state 를 probe 로 읽은 빠른 공 5.249, slope 1.000, ID 2.503, slope 1.001), V-dec 통과 (state 를 D1 의 decoder 로 그린 token 의 빠른 공 4.918, slope 0.807, G1 통과).
- 입력: `runs/ldr/pw/eval/` 의 D1_s2, D2_s2 (e26–e30) 와 `runs/ptc_other/pw/eval/` 의 PTC_s2 (Engineer 의 끝 확인과 값 V 통과). Designer 의 계산 `designer_calc/pw_d1d2_calc.py` (sha256 `3bda3187fe166518`), 출력 `pw_d1d2_calc.json` (`fb462e50f6d07ce7`). PW-patch 의 통과한 도구 (pw_report.judge, report_lehami, report_runs.boot) 를 고치지 않고 불렀다. video 값은 checkpoint 다섯의 평균, rollout k = 10 은 frame 13, 짝 bootstrap 10,000 번.

### 4.2 Reading (1.3 의 틀, 서술)

- 1.3 의 둘째 갈래 ("D2 가 between 이나 pulled 이고 D1 이 follows") 다. 같은 적분과 같은 encoder 에서, 걸음이 쓰는 좌표 (공의 자리에 선형인 keypoint) 가 one step 의 빠른 공을 갈랐다. 설계 14.3 의 "같은 encoder 에서도 predictor 가 쓰는 좌표가 정한다" 를 1장의 서술에 붙일 근거가 된다 (seed 하나).
- 단서:
  1. D1 의 class 는 one step 으로 낸다. rollout k = 10 (3.97) 은 학습 끝 근처로 돌아와, 10 step 에서는 빠른 속도를 다 지키지 못한다.
  2. V-dec 에서 D1 의 decoder 가 실제 빠른 frame 을 그리면 이미 4.92 (slope 0.81) 로 읽힌다. D1 의 decoder 길이 범위 밖 속도를 조금 낮춘다.
  3. D1 대 D2 는 latent, decoder, loss 셋, f 의 꼴이 함께 바뀐 견줌이다 (3.2). 칸 하나의 까닭으로 줄이지 않는다.
  4. 짝 PT-C seed 2 도 gate S 를 넘지 못했다 (다른 dataset 설계와 같음).
  5. L0 와의 견줌 (1.3 의 단서 넷) 은 바뀌지 않는다.

### 4.3 Predictions read here

| # | Quantity | 예상 | 결과 |
|---|---|---|---|
| 1 | D2 가 gate S 를 넘는다 | 40 % | 틀림 (0/5) |
| 2 | H-D2 참 | 15 % | 틀림 (거짓) |
| 3 | D2 의 fast one step class 가 다섯 가운데 넷 이상 follows | 15 % | 틀림 (pulled 5) |
| 4 | D1 이 V-kp 와 V-dec 를 넘는다 | 45 % | 맞음 |
| 5 | D1 이 gate S 를 넘는다 | 50 % | 맞음 (5/5) |
| 6 | H-D1 참 | 25 % | 틀림 (가르지 못함) |

- 7 (H-TF) 과 8 (D2-cloth) 은 그 평가 뒤에 적는다.

## 5 Comparison of 4 with the sealed reading, and three corrections (2026-12-08T16:58:27 UTC)

- 연 것: `results/lab/analysis/ldr_dinov2/reading_pw_d1d2.md` (sha256 `f48204326461f2ee`), 출력 `ldr_read_20261208T165147Z.json` (`1f4a1ff1a7c89be4`), 봉인 script v5 (7ea22d47), Analyst 의 견줌 `result_compare_pw_d1d2.md` (`c3ffbc6bbf0e4532`). 4절이 lab-snap 68f65c7e (16:57:39Z) 에 들어간 뒤에 열었다.
- 봉인의 판정과 문장 (옮김): H-D2 "거짓" (D2 가 gate S 를 넘지 못함), H-D1 "가르지 못함" (D2 가 gate S 를 넘지 못해 D1 대 D2 를 읽지 않음, D1 대 PT-C 는 서술), H-TF "읽지 못함" (D2-TF 평가 file 없음). 봉인 문장: "D2 (LDR 의 dynamics) 는 gate S 를 넘지 못했다 (seed 하나, 예비)". 4.0 의 판정과 같다.
- 같은 것: D2 gate 0/5 와 pulled 5, D1 의 V-kp, V-dec, gate 5/5 와 follows 5, D1 − D2 의 값, 예측 1–6 의 결과, 4.2 의 읽기 (1.3 의 둘째 갈래).

### 5.1 Correction: the pair is PT-C seed 0 (Designer 의 잘못)

- 설계 2절 (16절로 바꿔 읽음) 은 "PT-C seed 2 가 gate S 를 넘지 못하면 짝은 PT-C seed 0 (host4) 으로 바꾸고 token file 의 차를 단서로 적는다" 고 정했다. PT-C seed 2 는 gate S 0/5 라 짝은 seed 0 (gate 5/5, between 5) 이다. 4.1 은 seed 2 를 짝으로 적었다. 4.1 의 "D2 − PT-C" 와 "D1 − PT-C" 줄은 설계의 짝이 아닌 행 (gate 를 넘지 못한 seed 2) 과의 값이다. 아래 줄로 바꿔 읽는다.

| 견줌 (짝 PT-C seed 0, token file 이 다름) | rollout k = 10: d [95 %] (video) | 표시 | one step: d [95 %] (video) | 표시 |
|---|---|---|---|---|
| D2 − PT-C s0 | −0.130 [−0.368, +0.109] (145) | (가르지 못함) | −0.935 [−0.951, −0.918] (176) | (덜 따라간다) |
| D1 − PT-C s0 (서술, 4.2 끝 줄) | +0.202 [+0.100, +0.304] (142) | (가르지 못함) | +0.555 [+0.522, +0.588] (176) | (더 따라간다) |

- D2 − PT-C 의 표시는 D2 가 gate 를 넘지 못해 4.2 의 표시를 낼 수 없으므로 괄호로 적는다 (4.1 의 seed 2 줄도 같은 까닭으로 괄호로 읽는다). D1 − PT-C 는 서술이다.
- Paper 의 문장에 "D1 이 PT-C 보다 rollout 에서도 더 따라간다" 를 쓰지 않는다 (seed 0 짝의 rollout 은 가르지 못함). one step 에서는 D1 이 PT-C seed 0 보다 0.56 높다.

### 5.2 Addition: D1 and D2 against DINO-WM (4.2 의 서술 칸)

| 견줌 (DINO-WM step 60,000) | rollout k = 10: d [95 %] (video) | 표시 | one step: d [95 %] (video) | 표시 |
|---|---|---|---|---|
| D1 − DINO-WM | +0.121 [+0.033, +0.207] (142) | (다르지 않다) | +0.780 [+0.727, +0.832] (176) | (더 따라간다) |
| D2 − DINO-WM | −0.205 [−0.435, +0.031] (145) | (D2 의 gate 로 읽지 않음) | −0.710 [−0.745, −0.674] (176) | (D2 의 gate 로 읽지 않음) |

- 서술이고 판정에 쓰지 않는다. DINO-WM 은 gate S 를 넘지 못한 참고 행이다 (빠른 공 one step pulled, 4.00).

### 5.3 Where the row means come from

- 4.1 과 이 절의 행별 평균 (빠른 공 one step, rollout k = 10 의 video 평균) 은 봉인 v5 가 적지 않는 값이다. Designer 의 계산에서 냈다:
  - `designer_calc/pw_d1d2_calc.py` (sha256 `3bda3187fe166518`), 출력 `pw_d1d2_calc.json` (`fb462e50f6d07ce7`): D2 s2, D1 s2, PT-C s2.
  - `designer_calc/pw_pair_s0_calc.py` (`47f1a1acfc9f6af9`), 출력 `pw_pair_s0_calc.json` (`581acd16ae8bec2c`): PT-C s0 (one step 4.227, rollout k = 10 3.769), DINO-WM (4.002, 3.849), 그리고 5.1, 5.2 의 d.
  - 두 script 모두 PW-patch 의 통과한 도구 (pw_report.judge, report_lehami, report_runs.boot) 를 고치지 않고 부른다. 5.1 과 5.2 의 d 는 봉인 값과 모두 같다.
- 4.0 의 "D1 의 rollout k = 10 은 평균 3.97 로 학습 끝 근처" 는 이 계산의 값이다 (봉인 v5 에 없음).

## 6 Correction to 5.2: the DINO-WM row passes gate S (2026-12-08T16:59:29 UTC, Analyst 의 견줌 `result_compare_pw_d1d2_s5.md` 79a54dd0)

- 5.2 의 "DINO-WM 은 gate S 를 넘지 못한 참고 행이다" 는 틀렸다. Designer 의 계산 (`pw_pair_s0_calc.json`, 581acd16) 에서도 DINO-WM step 60,000 은 gate S 를 넘었다 (1/1). PW-patch result 의 값 (ID one step 2.49, slope 1.00) 과도 맞는다. pulled 는 빠른 공의 class 이고 gate S 의 실패가 아니다.
- 5.2 의 그 줄을 "DINO-WM 은 gate S 를 넘고 빠른 공의 class 가 pulled 인 참고 행이다 (one step 4.00)" 로 바꿔 읽는다. 5.2 의 표와 나머지 줄은 바뀌지 않는다. 서술이라 판정에 닿지 않는다.

## 7 D2-cloth: the cloth mid4 row (2026-12-08T20:05:28 UTC, 봉인 읽기를 열기 전)

- 노출: Lab 과 Analyst 의 message 에는 file 이름과 sha 만 있었다. 아래 값은 Designer 가 평가 출력과 두 눈 기록에서 따로 냈다. 두 눈 기록은 V-frame 의 입력이라 열었다 (Engineer `results/lab/shared/engineer/vframe_eye2_D2cloth_s0.json` d2c735a6, 잠김 20:01:37Z. Analyst `results/lab/analysis/ptc_mechanism/eye_analyst.json` 5a91b6b8, D2cloth 20:02:36Z). 봉인 읽기 (`reading_d2cloth.md`, `ldr_read_20261208T200256Z.json`, `predictions.md`) 는 이 절이 lab-snap 에 들어간 뒤에 연다.

### 7.0 Sentences for Paper

- D2-cloth (LDR 의 고정 적분과 잔차 가속을 mid4 의 DINOv2 token 위에 둔 행, seed 0) 는 gate 를 넘지 못했다 (0 / 5). 4.3 의 문장: "LDR 의 적분은 cloth 의 범위 안을 맞추지 못했다 (seed 하나, 예비)".
- 다섯 checkpoint 모두 G1 은 넘었고 G2, G3, V-frame 에서 떨어졌다.
  - one step 의 E1 은 범위 안 다섯 크기에서 2.96–3.09 다. 문턱은 0.80 이고, 1 보다 크다는 것은 직전 frame 을 다음 frame 으로 쓰는 copy 보다 one step 오차가 약 세 배 크다는 뜻이다.
  - rollout 의 천 크기 오차 e 는 0.27–0.36 으로 G2 의 허용 폭 (0.10, 0.60 배와 1.60 배는 0.20) 밖이다.
  - 두 눈 셈은 다섯 checkpoint 모두 "넘지 못함" 으로 같다 (기전 설계 33절). Engineer 의 기록은 checkpoint 마다 step 12 의 세 장이 모두 "조각남" 이나 "번짐" 이다.
- 4.3 의 판정 양 (4.2 배의 표시) 은 gate 때문에 내지 않는다: "읽지 않음 (D2-cloth 의 gate)". R1 과의 짝 차 (27.2) 도 내지 않는다.
- 6절의 cloth 줄 (서술): PhyWorld 의 D2 도 gate S 를 넘지 못했다 (4절, 0 / 5). 고정 적분을 DINOv2 token 위에 둔 판은 2 차 적분이 맞는 장면 (공) 과 맞지 않는 장면 (천) 모두에서 범위 안을 맞추지 못했다 (seed 하나). "고정 걸음의 이득이 그 걸음이 맞는 장면에서만 나오는가" 는 두 장면 모두 이득이 없어 가를 수 없다.

### 7.1 Values (mid4 6.1 의 gate, 기전 설계 32–33절의 V-frame)

| checkpoint | G1 | G2 (e, 다섯 크기의 최대) | G3 (E1, 다섯 크기의 범위) | 눈 (Engineer) | 눈 (Analyst) | 통과 |
|---|---|---|---|---|---|---|
| e26 | 넘음 | 못 넘음 (0.344) | 못 넘음 (2.970–3.089) | 못 넘음 | 못 넘음 | 못 넘음 |
| e27 | 넘음 | 못 넘음 (0.345) | 못 넘음 (2.955–3.069) | 못 넘음 | 못 넘음 | 못 넘음 |
| e28 | 넘음 | 못 넘음 (0.358) | 못 넘음 (2.967–3.081) | 못 넘음 | 못 넘음 | 못 넘음 |
| e29 | 넘음 | 못 넘음 (0.339) | 못 넘음 (2.962–3.077) | 못 넘음 | 못 넘음 | 못 넘음 |
| e30 | 넘음 | 못 넘음 (0.345) | 못 넘음 (2.959–3.074) | 못 넘음 | 못 넘음 | 못 넘음 |

- E1 은 m4_report 의 `e1_of` (episode 마다의 비의 평균) 이고, e 는 \|ln(P_roll ÷ P_EncDec)\| 다 (m4_report 의 in_range).
- 학습은 61,170 step 을 마쳤고 loss 는 유한했다 (마지막 기록 6.22). 평가는 RTX 3090 Ti 에서 2026-12-08T19:59:46Z 에 끝났다. 20절의 마감 (04:00Z) 안이다.
- 4.2 배 (서술, 판정 밖): u 는 D2-cloth 0.115 [0.057, 0.171], C 0.186 (seed 0.177, 0.196, 0.185) 이다. 2.48 배는 0.482 (C 0.149), 2.00 배는 0.866 (C 0.132). 범위 안부터 크기를 맞추지 못한 행이라 이 u 를 범위 쪽 옮김으로 읽지 않는다.
- Designer 의 계산: `designer_calc/d2cloth_calc.py` (sha256 `1fc908ffb7f29d84`), 출력 `d2cloth_calc.json` (`0aa5bb8b516730ee`). 기전 설계의 통과한 pm_report 의 load, build 와 m4_report 의 in_range, oor_draws 를 고치지 않고 불렀다. 평가 file 은 `runs/ldr/cloth/eval/D2cloth_s0_e26..30.npz` (`runs/ldr/d2_cloth/eval` 의 사본, `runs/ldr/cloth/D2cloth_copies.sha256` 에서 sha 가 같음) 다.

### 7.2 Predictions read here

| # | Quantity | 예상 | 결과 |
|---|---|---|---|
| 8 | D2-cloth 가 gate (V-frame 포함) 를 넘는다 | 15 % | 틀림 (0 / 5) |

- H-TF (예측 7) 는 D2-TF 의 평가 뒤에 낸다.

## 8 Comparison of 7 with the sealed reading of D2-cloth (2026-12-08T20:05:59 UTC)

- 연 것: `results/lab/analysis/ldr_dinov2/reading_d2cloth.md` (sha256 `b2619781684906eb`), 출력 `ldr_read_20261208T200256Z.json` (`dd2eca851c53a12d`, ldr_read_v5), 예측 기록 `predictions.md` (`3976f2b3df8cd1e5`). 7절이 lab-snap 726c6bd0 (20:05:43Z) 에 들어간 뒤에 열었다.
- 같은 것: gate 0 / 5, 두 눈 셈 (다섯 checkpoint 모두 넘지 못함으로 같음), 4.3 의 문장 "LDR 의 적분은 cloth 의 범위 안을 맞추지 못했다 (seed 하나, 예비)", 4.2 배의 u (0.115, C 0.186, C 의 seed 값 셋), 예측 8 틀림. PhyWorld 쪽 판정 (H-D2 거짓, H-D1 가르지 못함, H-TF 는 D2-TF 뒤) 은 바뀌지 않는다.
- 봉인 읽기에만 있는 것 (서술, 판정 밖): 0.10 배의 u 는 D2-cloth 0.167, C 0.287 (seed 0.276, 0.306, 0.280), D −0.121 [−0.202, −0.041] 이다. 4.2 배의 D 는 −0.071 [−0.129, −0.017] 이다. Analyst 의 눈 셈에서는 step 9 와 12 의 세 크기가 모두 "조각남" 이다 (천이 여러 조각으로 흩어지고 흰 안개가 퍼짐). 봉인 읽기도 범위 밖의 작은 u 를 "덜 옮긴다" 로 읽지 않는다. 7.1 과 같은 읽기다.
- 7절에만 있는 것: G1–G3 가운데 떨어진 칸 (G2 와 G3, G1 은 넘음) 과 그 값, 2.00 배와 2.48 배의 u. 봉인 출력은 checkpoint 마다 gate 의 참과 거짓만 적는다.
- 다른 것은 없다.

## 9 D2-TF and H-TF (2026-12-09T01:57:37 UTC, 봉인 읽기를 열기 전)

- 노출: Lab 의 message 에는 file 이름과 sha 만 있었다. 아래 값은 Designer 가 평가 출력에서 따로 냈다. 봉인 읽기 (`reading_pw_d2tf.md`, `ldr_read_20261209T015613Z.json`, `predictions.md`) 는 이 절이 lab-snap 에 들어간 뒤에 연다.

### 9.0 Sentences for Paper

- D2-TF (D2 의 rollout loss 를 teacher forcing 으로 바꾼 판, seed 2) 는 gate S 를 넘었다 (5 / 5). 빠른 공의 one step class 는 다섯 모두 between 이다 (평균 4.447, 참 5.25).
- H-TF: 가르지 못함. 4.2 의 표는 두 행이 모두 gate 를 넘어야 표시를 내는데, 짝 D2 가 gate S 를 넘지 못했다 (4절, 0 / 5). D2-TF 대 D2 의 표시는 "읽지 않음 (D2 의 gate)" 이다.
- 서술 (판정 밖): 같은 고정 적분에서 teacher forcing 판은 범위 안을 맞추었고 rollout loss 판은 맞추지 못했다. 빠른 공에서 D2-TF 는 one step 이 between 이나, rollout k = 10 의 속도는 평균 2.604 로 학습 끝 (약 4) 보다 크게 낮다 (읽을 수 있는 fast video 89 / 176). one step 은 빠른 공을 일부 따라가고, 자기 출력으로 굴리면 범위 안쪽으로 옮긴다.
- cloth 의 recipe split 과 나란히 (5절의 H-TF 줄, 서술): cloth 에서는 rollout loss 가 teacher forcing 보다 더 옮겼다 (recipe split, 기전 설계의 R1 세 seed 는 4.2 배에서 C 와 가르지 못함). PhyWorld 의 고정 적분에서는 짝 D2 가 범위 안을 맞추지 못해 같은 견줌을 낼 수 없다.

### 9.1 Values

| 행 | gate S (5 가운데) | class (one step, 다섯) | 빠른 공 one step 평균 | 빠른 공 rollout k = 10 평균 |
|---|---|---|---|---|
| D2-TF s2 | 5 | between 5 | 4.447 | 2.604 |
| D2 s2 (4.1 과 같음) | 0 | pulled 5 | 3.292 | 3.642 |

- 서술용 짝 차 (D2-TF − D2, 같은 video 의 짝 bootstrap, 표시는 내지 않음): rollout k = 10 −1.150 [−2.441, +0.292] (89 video), one step +1.155 [+1.134, +1.176] (176 video).
- 평가 file 은 `runs/ldr/pw/eval/D2TF_s2_e26..30_dec.npz` 이고, 끝 marker `EVAL_DONE_D2TF` 는 2026-12-08T20:23:24Z 로 04:00Z 안이다.
- Designer 의 계산: `designer_calc/d2tf_calc.py` (sha256 `9f3aecd36966d36b`), 출력 `d2tf_calc.json` (`5a961867e0db3c61`). 4절의 계산 (`pw_d1d2_calc.py`) 에서 행과 짝만 바꾸었다. 통과한 PW-patch 도구 (pw_report.judge, report_runs.boot) 를 고치지 않고 불렀다.

### 9.2 Predictions read here

| # | Quantity | 예상 | 결과 |
|---|---|---|---|
| 7 | H-TF 참 | 35 % | 읽지 못함 (H-TF 가르지 못함, 짝 D2 의 gate) |

## 10 Comparison of 9 with the sealed reading of D2-TF, and a correction to 9.2 (2026-12-09T01:58:02 UTC)

- 연 것: `results/lab/analysis/ldr_dinov2/reading_pw_d2tf.md` (sha256 `5f1ca7d0135332f5`), 출력 `ldr_read_20261209T015613Z.json` (`6b43d94f0bde3898`, ldr_read_v5), 예측 기록 `predictions.md` (`b7c7e1e2fafa82e2`). 9절이 lab-snap fe2157c0 (01:57:46Z) 에 들어간 뒤에 열었다.
- 같은 것: D2-TF 의 gate S 5 / 5 와 class (between 5), D2 의 0 / 5, D2-TF − D2 의 짝 차와 구간 (rollout −1.150 [−2.441, +0.292] 89 video, one step +1.155 [+1.134, +1.176] 176 video), 표시를 내지 않음 (읽지 않음, D2 의 gate), H-TF 가르지 못함, H-D2 거짓, H-D1 가르지 못함, 봉인 문장 (5절) 이 바뀌지 않음.
- 9.2 의 고침 (Designer 의 잘못): 9.2 는 예측 7 을 "읽지 못함" 으로 적었다. 4.3 (예측 6, H-D1 참) 은 같은 경우 (가설이 가르지 못함이라 참이 아님) 를 "틀림 (가르지 못함)" 으로 적었고, 봉인 출력도 예측 7 을 False 로 냈다. 예측 7 은 "틀림 (가르지 못함, 짝 D2 의 gate)" 으로 읽는다.
- 봉인 읽기에만 있는 것 (서술): D2-TF − DINO-WM 은 rollout k = 10 −1.241 [−2.504, +0.190] (91 video, 가르지 못함), one step +0.445 [+0.412, +0.479] (176 video, 더 따라간다) 이다. 봉인 읽기도 rollout 의 값은 읽을 수 있는 video 가 적어 (89–91) 서술로도 약하게 읽는다. 9.0 의 서술 (one step 은 일부 따라가고 rollout 은 범위 안쪽으로 옮김) 과 같은 쪽이다.

## Record

- 2026-12-08T16:19:10 UTC: 이 file 을 만들었다 (1절: L0 follows, D2 와의 견줌을 읽는 틀).
- 2026-12-08T16:19:54 UTC: 2절을 더했다 (봉인 읽기와 견줌, 같음).
- 2026-12-08T16:21:09 UTC: 3절을 더했다 (범위 안 k = 10 의 반올림을 고침).
- 2026-12-08T16:55:03 UTC: 4절을 더했다 (H-D2 거짓, H-D1 가르지 못함, 봉인 읽기를 열기 전).
- 2026-12-08T16:58:27 UTC: 5절을 더했다 (봉인 읽기와 견줌, 짝을 seed 0 으로 바로잡음, DINO-WM 대비, 행별 평균의 출처).
- 2026-12-08T16:59:29 UTC: 6절을 더했다 (5.2 의 DINO-WM gate 줄을 바로잡음).
- 2026-12-08T20:05:28 UTC: 7절을 더했다 (D2-cloth 0 / 5: G2, G3, V-frame 에서 떨어짐, "LDR 의 적분은 cloth 의 범위 안을 맞추지 못했다", 예측 8 틀림. 봉인 읽기를 열기 전. 앞 판은 sha256 `3ea52e51ecab042b`).
- 2026-12-08T20:05:59 UTC: 8절을 더했다 (D2-cloth 의 봉인 읽기와 견줌: 판정, gate, 눈 셈, 4.2 배 u, 예측 8 이 같음. 다른 것 없음. 앞 판은 sha256 `4567e719dfbd4360`).
- 2026-12-09T01:57:37 UTC: 9절을 더했다 (D2-TF gate S 5 / 5, between 5. H-TF 가르지 못함 (짝 D2 의 gate), 예측 7 읽지 못함. 봉인 읽기를 열기 전. 앞 판은 sha256 `7ae0d4c9e484a9c2`).
- 2026-12-09T01:58:02 UTC: 10절을 더했다 (D2-TF 의 봉인 읽기와 견줌: 판정과 값이 같음. 9.2 의 예측 7 을 "틀림 (가르지 못함)" 으로 고침. 앞 판은 sha256 `9807c0aa1a4e2f05`).
