# Reading: LDR on DINOv2, D2-cloth (cloth mid4, seed 0), sealed script v5

- 읽은 때: 2026-12-08T20:03:01Z (같은 명령의 `date -u`). Analyst.
- 봉인 script: `ldr_read_v5.py` (sha256 `7ea22d47`). 명령: `ldr_read_v5.py runs OUT --vcode runs/ldr/pw/v_code.json`, rc 0.
- 출력: `ldr_read_20261208T200256Z.json` (sha256 `dd2eca85`).
- 입력:
  - 평가: `runs/ldr/cloth/eval/D2cloth_s0_e26..e30.npz`. Coder2 가 `runs/ldr/d2_cloth/eval/D2c_s0_e*.npz` 를 `cp -p` 로 복사했다. 원본과 복사본 열 file 의 목록 `runs/ldr/cloth/D2cloth_copies.sha256` (`6f2a0c03`) 을 내가 `-c` 해 모두 OK. mtime 19:53:23–19:59:37Z.
  - Engineer 의 평가 끝 확인 통과 (목록 `8511943c`, Engineer 의 말).
  - cloth V-code 의 근거 (LDR 설계 21절): Engineer 기록 `7833ff41` 의 D2-cloth 시험 12/12. v5 의 거름 (PhyWorld D2 V-code `v_code.json` de9ae274 + model.py sha) 은 통과로 읽었다.
  - 두 눈 셈: Engineer `shared/engineer/vframe_eye2_D2cloth_s0.json` (`d2c735a6`, locked_utc 2026-12-08T20:01:37Z). 내 `analysis/ptc_mechanism/eye_analyst.json` 의 "D2cloth" 행 (utc 2026-12-08T20:02:36Z, eye_analyst `5a91b6b8`). 나는 내 셈을 적기 전에 Engineer 의 셈과 D2-cloth 의 지표를 열지 않았다 (잠김 시각과 checkpoint 이름만 봄).
- X94 (읽기 전, 이름과 모양만): D2cloth_s0_e26 의 key 109 개와 모양이 mid4 PT-C (PTC_s0_e26) 와 같다.
- 마감 (LDR 설계 20절, 04:00Z): file 다섯, 늦은 file 없음, 두 눈 셈 시각 모두 04:00Z 전. 봉인 출력의 "deadline check (20)" 이 같다.

## Result (LDR design 4.3, 20)

| checkpoint | G1–G3 gate | 눈 (Analyst) | 눈 (Engineer) | 통과 |
|---|---|---|---|---|
| e26 | 넘지 못함 | 실패 | 실패 | 넘지 못함 |
| e27 | 넘지 못함 | 실패 | 실패 | 넘지 못함 |
| e28 | 넘지 못함 | 실패 | 실패 | 넘지 못함 |
| e29 | 넘지 못함 | 실패 | 실패 | 넘지 못함 |
| e30 | 넘지 못함 | 실패 | 실패 | 넘지 못함 |

- D2-cloth 는 gate 를 넘지 못한다 (0/5). 두 눈 셈이 다섯 checkpoint 모두 실패로 같다. 내 셈에서는 step 9 와 12 의 세 크기가 모두 조각남이다 (천이 여러 조각으로 흩어지고 흰 안개가 퍼짐). G1–G3 의 어느 칸에서 떨어졌는지는 봉인 출력에 없다 (checkpoint 마다 참/거짓만 적음).
- 표시: "gate 를 넘지 못함".
- 봉인 문장 (4.3): "LDR 의 적분은 cloth 의 범위 안을 맞추지 못했다 (seed 하나, 예비)".

## Narrative values (gate 를 넘지 못해 판정에 쓰지 않음)

| 크기 | u D2-cloth | u C (세 seed 평균, seed 값) | D [95 %] |
|---|---|---|---|
| 4.2 배 (pr420/a420) | 0.115 | 0.186 (0.177, 0.196, 0.185) | −0.071 [−0.129, −0.017] |
| 0.10 배 (ln1/a010) | 0.167 | 0.287 (0.276, 0.306, 0.280) | −0.121 [−0.202, −0.041] |

- D2-cloth 는 범위 안 (step 9, 12) 에서 천을 한 장으로 그리지 못하는 행이다. 범위 밖의 작은 u 를 "덜 옮긴다" 로 읽지 않는다.

## Predictions (LDR 설계 10절)

| # | Quantity | 예상 | 결과 |
|---|---|---|---|
| 8 | D2-cloth 가 gate (V-frame 포함) 를 넘는다 | 15 % | 틀림 (0/5) |

- PhyWorld 쪽 판정은 바뀌지 않았다 (H-D2 거짓, H-D1 가르지 못함, H-TF 읽지 못함; D2-TF 평가 전).
