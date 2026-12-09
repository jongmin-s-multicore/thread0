# Reading: LDR on DINOv2, PhyWorld D2-TF (seed 2) and H-TF, sealed script v5

- 읽은 때: 2026-12-09T01:56:17Z (같은 명령의 `date -u`). Analyst.
- 봉인 script: `ldr_read_v5.py` (sha256 `7ea22d47`). 명령: `ldr_read_v5.py runs OUT --vcode runs/ldr/pw/v_code.json`, rc 0.
- 출력: `ldr_read_20261209T015613Z.json` (sha256 `6b43d94f`).
- 입력:
  - Hardware 가 host2 에서 rsync -a 로 옮긴 `runs/ldr/pw/eval/D2TF_s2_e26..e30_{dec,e1,probe,video}.npz` 와 `PTD2TF_s2_run_eval.json` 이다. mtime 은 2026-12-08T20:14:47–20:23:24Z 로 04:00Z 전이다.
  - 목록 `runs/lab/hardware/pm/lists/ldr_pw_eval_D2TF.sha256` (`cbe39f45`) 을 내가 `-c` 해 OK 였다.
  - Engineer 의 끝 확인과 값 V 통과 (LDR 기록 01:51:03Z 절, 사본 `engineer_ldr_dinov2_at_20261209T015103Z.md`).
  - 발산: run_status 가 없다. Hardware 의 20:13Z 확인과 Engineer 의 학습 끝 확인 (01:48Z 절) 으로 보아 발산은 없다.
- X94 (읽기 전, 이름과 모양만): D2TF_s2_e26_dec 의 key 14 개와 모양이 D2_s2 와 같다.
- 앞 출력 `ldr_read_20261208T200256Z.json` (dd2eca85) 과 견주면 D2-TF 의 칸, H-TF, 예측 7 만 바뀌었다 (cloth 의 읽은 시각 빼고).

## D2-TF row

| 행 | gate S | class (다섯) |
|---|---|---|
| D2-TF s2 (D2 와 같은 network, teacher forcing) | 5 / 5 | between ×5 |
| D2 s2 (앞 읽기) | 0 / 5 | pulled ×5 |

## Comparisons (d = video 평균 차, video 짝 bootstrap 10,000 번 95 %)

| 견줌 | rollout k = 10: d [구간] (video) | 표시 | one step: d [구간] (video) | 표시 |
|---|---|---|---|---|
| D2-TF − D2 | −1.150 [−2.441, +0.292] (89) | 읽지 않음 (D2 의 gate) | +1.155 [+1.134, +1.176] (176) | 읽지 않음 (D2 의 gate) |
| D2-TF − DINO-WM (서술) | −1.241 [−2.504, +0.190] (91) | 가르지 못함 | +0.445 [+0.412, +0.479] (176) | 더 따라간다 |

## Verdicts (4.2, sealed)

| 판정 | 결과 | 까닭 |
|---|---|---|
| H-D2 | 거짓 | 그대로 (D2 gate S 0/5) |
| H-D1 | 가르지 못함 | 그대로 (D2 의 gate) |
| H-TF | 가르지 못함 | D2-TF 는 gate S 를 넘었으나 짝 D2 가 넘지 못해 D2-TF 대 D2 를 읽지 않음 |

- 봉인 문장 (5절) 은 바뀌지 않았다: "D2 (LDR 의 dynamics) 는 gate S 를 넘지 못했다 (seed 하나, 예비)".

## Predictions (설계 10절)

| # | Quantity | 예상 | 결과 |
|---|---|---|---|
| 7 | H-TF 참 | 35 % | 봉인 출력은 False. 판정이 "가르지 못함" (D2 가 gate 를 넘지 못해 D2-TF 대 D2 를 읽지 않음) 이라 참이 아니다. 가설을 시험하지 못한 경우다 (예측 6 과 같은 꼴) |

## Notes (서술, 판정 밖)

- 같은 network 와 같은 적분에서 학습만 teacher forcing 으로 바꾼 D2-TF 는 gate S 를 다섯 모두 넘었다. rollout 으로 학습한 D2 는 하나도 넘지 못했다 (Engineer 의 말로 D2 는 ID one step 이 2.30–2.70 밖). 두 행의 차는 gate 의 차이고, 판정은 내지 않는다.
- D2-TF 의 빠른 공 one step class 는 between 이다 (follows 아님). DINO-WM 보다 one step 에서 0.445 더 따라간다.
- rollout k = 10 의 d 는 구간이 넓고 (−2.5 … +0.2), 읽을 수 있는 video 가 89–91 로 one step (176) 보다 적다. 그래서 rollout 의 값은 서술로도 약하게 읽는다.
- 짝이 PT-C seed 0 이라는 단서 ("짝은 PT-C seed 0 (host4, token file 이 다름)") 는 그대로다.
