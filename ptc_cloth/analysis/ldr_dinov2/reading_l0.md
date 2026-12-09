# Reading: LDR L0 (public checkpoint), sealed script v5

- 읽은 때: 2026-12-08T16:16:07Z (같은 명령의 `date -u`). Analyst.
- 봉인 script: `ldr_read_v5.py` (sha256 `7ea22d47`, Engineer 통과). 명령: `ldr_read_v5.py runs OUT --vcode runs/ldr/pw/v_code.json`, rc 0.
- 출력: `ldr_read_20261208T161605Z.json` (sha256 `4f47b18f`).
- 입력: `runs/ldr/l0/` 의 `l0_clips.npz` (`7b388a40`), `l0_meta.json` (`0327713c`), `l0_report.json` (`57b06531`), `l0_a0.npz` (`d6121a3b`). Engineer 의 목록 `runs/lab/hardware/pm/lists/ldr_l0_host1.sha256` (`96f76b43`) 과 sha 가 같다. Engineer 는 L0 출력의 값 V 를 통과로 두었다 (Engineer 의 message, 16:1xZ).
- 이 읽기에서 PhyWorld 의 D1, D2, D2-TF 와 D2-cloth 는 아직 평가 file 이 없어 "읽지 못함" 이다. 평가 code 가 나온 뒤 같은 v5 로 다시 돌린다 (Lab).

## L0 values (설계 3.4, 13.2–13.3)

속도는 공의 가로 속도 (frame 사이 자리 차 ÷ 0.1) 이고, 쪽 평균은 k = 1–10 과 clip 에 걸친 평균이다. Real 은 그 clip 들의 simulator 참값의 평균 절대값이다.

| side | n clips (쓴 것) | Real (참값 평균) | L0 평균 | L0 slope | L0 k = 10 (n) | V-read-L0 (평균 차, slope) |
|---|---|---|---|---|---|---|
| fast | 88 (88) | 5.291 | 5.287 | 1.002 | 5.207 (51) | 0.021, 0.997 (통과) |
| slow | 70 (70) | 0.473 | 0.474 | 1.016 | 0.478 (70) | 0.002, 0.995 (통과) |
| in range | 202 (202) | 2.506 | 2.502 | 0.996 | 2.501 (202) | 0.010, 0.997 (통과) |

- 빈 예측 frame: 0.
- class 문턱 (3.4 의 식, 값 전에 정한 공식): pulled 는 평균 ≤ 4.33 이고 slope ≤ 0.3, follows 는 평균 ≥ 빠른 쪽 참값 평균 − 0.55 = 4.741 이고 slope ≥ 0.5.
- 빠른 쪽 class: **follows**. 빠른 쪽 평균 5.287 이 4.741 이상이고 slope 1.002 가 0.5 이상이다.
- V-L0-sha (서술): OOD 의 eval_abs_pos 평균 0.0398 은 저자의 0.040 과 0.01 안이다. ID 는 0.0310 이다. meta 에는 id_pos, ood_pos 칸이 없다 (null). 학습한 κ 는 0.185 다.

## Sentence (설계 5절의 서술)

- 봉인 출력의 문장: "원래의 LDR 은 그들의 빠른 공을 follows 로 낸다 (공개 checkpoint, 부호 있는 속도)".
- 설계 5절대로 이 문장은 판정 밖의 서술이고, 저자의 부호 없는 오차와 함께 쓴다.

## Predictions (설계 10절, predictions.md)

| # | Quantity | 예상 | 결과 |
|---|---|---|---|
| 9 | L0 의 빠른 쪽 class 가 follows | 55 % | 맞음 (follows) |
| 10 | L0 의 빠른 쪽 k = 10 속도가 학습 끝 4 보다 크다 | 75 % | 맞음 (5.207) |

## Notes

- 이 값은 LDR 의 data (그들의 장면, 256 px, scratch conv encoder, keypoint 16) 위의 값이다. 우리 PhyWorld 와 장면, 속도 범위, encoder 가 다르다. 랩의 PT-C 나 DINO-WM 과 바로 견주지 않는다 (설계 3.4).
- 설계 8절대로 L0 의 값을 본 뒤 D1, D2 의 판정 규칙을 바꾸지 않는다.
- 빠른 쪽의 k = 10 은 51 clip 이다. 나머지 37 clip 은 k = 10 의 값이 없다 (출력의 k10_clips). 읽은 뒤 `l0_clips.npz` 를 세어 보니, 빠른 쪽 88 clip 가운데 simulator 자리 (x_gt_sim) 가 NaN 인 clip 이 frame 10, 11, 12, 13 에서 2, 10, 20, 37 개다. 빈 예측 frame 은 0 이다. 그래서 k = 10 (frame 12 → 13) 이 빠진 것은 참값 쪽의 NaN 때문이다. 빠른 공이 화면이나 장면 밖으로 나간 것으로 보이지만, 그 까닭은 확인하지 않았다. k = 10 의 값 5.207 은 남은 51 clip 의 값이므로, frame 13 까지 장면 안에 있던 clip 쪽으로 치우쳐 있을 수 있다.
