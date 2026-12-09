# PT-C mechanism: report, marks part (Coder, 2026-12-08)

설계 `results/lab/design/20261208_ptc_mechanism/design.md` 4.1, 13.4, 14.3, 16.1, 20.4, 21 의 표시를 내는 report 의 첫 판이다.

- 후보 L, V, R, F, T 의 판정 (5.2, 14.3, 16.5) 에는 CPU 행 (E1, E2, E7, F1, T2) 도 필요하다. 그래서 판정은 그 행이 나온 뒤 다음 판에서 낸다.
- 이 판은 새 행의 표시, gate, 값, 서술을 낸다.
- result.md 의 문장은 Designer 가 쓴다.

통과한 `results/cloth_mid4/m4_report.py` (SHA256SUMS_m4_stage2) 와 `m4_report_f.py` (SHA256SUMS_m4_f) 를 고치지 않고 부른다. 그 안의 다음 것을 그대로 쓴다.

- u (rollout): u = g / d, g = −ln(P_roll / P_EncDec) (큰 쪽), d = |ln(R_s / R_edge)|.
- gate 6.1: G1, G2, G3, 범위 안 다섯 set.
- V-read-D.
- 13.1 의 bootstrap: 크기마다 새 `default_rng(0)`, 범위 밖 set 먼저, 그다음 끝 크기 set. 모든 행의 모든 run-checkpoint 에 같은 뽑기를 쓴다.

| file | 하는 일 |
|---|---|
| `pm_report.py` | values.json (marks, rows, references, sizes, narrative) 과 tables.md |
| `tests/test_pm_report.py` | 시험 |

## 행

- 저장된 기준 (13.4):
  - B: DINO-WM mid4. gate 를 넘은 seed 1, 2, 3 을 쓴다. seed 값은 그 seed 의 checkpoint 평균이다 (seed 1 은 epoch 15, seed 2 와 3 은 epoch 14 와 15). B 의 값은 seed 값의 평균이다.
  - C: PT-C mid4 seed 0–2. seed 값은 checkpoint 다섯의 평균이고, C 의 값은 셋의 평균이다.
  - M: M seed 0–2. C 와 같다.
- 새 행 (seed 0):
  - 자기 출력 행 E3, E6, F2a, F2b, T1q1, T1q8, T1p8: `runs/ptc_mech/eval/<ROW>_s0_e26..30.npz` 의 평균.
  - teacher forcing 행 E5, E4: `runs/ptc_mech/eval/dino_pm.npz` 의 label `<ROW>_s0_e14`, `_e15` 의 평균. E5 는 `eval/e5_choice.json` 이 고른 판이다 (20.5).
- 새 행을 읽는 조건:
  - checkpoint file 이 모두 있다.
  - 발산하지 않았다 (`status.json`).
  - 평가가 모두 RTX 3090 Ti 에서 돌았다 (V-card).
  - gate 를 넘었다: 자기 출력 행은 다섯 가운데 넷 이상, teacher forcing 행은 둘 모두 (13.4).
- F2a, F2b, T1 의 행은 run-checkpoint 가 V-frame 도 넘어야 gate 를 넘는다 (16.1).
  - `runs/ptc_mech/vframe/<label>.json` 을 읽는다.
  - `components.json` 의 `auto_used` 가 false 이면 자동 부분은 쓰지 않는다. 그때는 V-frame 없이 gate 의 수를 내고, 눈 확인은 Analyst 가 한다.
  - gate 의 수는 넘었으나 V-frame 에서만 실패하면 그렇게 적는다.
- 기준 (3.2, 14.3, 16.1): E3 → C, E6 → M, E4 → B, E5 → B, F2a / F2b / T1 의 셋 → C. E3 와 E6 는 C 와 견준 값도 서술로 적는다.

## 표시 (4.1)

크기마다 rollout u 로 D_X = u(X) − u(기준) 을 낸다. 구간은 같은 뽑기에서 X 의 뽑기와 기준 값의 뽑기의 차로 낸다.

| 표시 | 조건 |
|---|---|
| X 가 덜 옮긴다 | D_X ≤ −0.10, 위 끝 < 0, u(X) 가 기준의 seed 값 모두보다 작다 |
| X 가 더 옮긴다 | D_X ≥ 0.10, 아래 끝 > 0, u(X) 가 기준의 seed 값 모두보다 크다 |
| 다르지 않다 | \|D_X\| < 0.05, u(X) 가 기준의 seed 값의 가장 작은 값과 큰 값 사이 |
| 가르지 못함 | 그 밖 |

- 행을 읽지 않으면 "읽지 않음 (<까닭>)" 이다. 까닭은 gate, 발산, file 없음, V-card 가운데 하나다.
- 크기가 V-read-D 를 넘지 못하면 "읽지 않음 (V-read-D)" 다.
- 크기: 4.2 배 (판정), 2.00 배와 2.48 배 (서술).
- 표시와 함께 적는 단서:
  - E4: 자리 embedding 이 없고, 폭 96, parameter 0.55 배 (21절).
  - E5: 학습 card 와 torch (20.4).

```
python results/ptc_mech/pm_report.py --out runs/ptc_mech/report
```

출력 `runs/ptc_mech/report/values.json` 의 칸은 다음과 같다. Analyst 의 봉인 script 가 읽는다.

- `marks`: {행: {크기: 표시}}
- `rows`: 행마다 읽었는지, 까닭, gate, V-frame, card
- `references`: 기준의 label 과 gate
- `sizes`: 크기마다 d, P_EncDec, 기준의 값과 seed 값, 행마다 u, D, run-checkpoint 값
- `narrative`, `verdicts` (이 판에서는 null), `verdicts_note`

## 시험

```
CUDA_VISIBLE_DEVICES= python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python results/ptc_mech/tests/test_pm_report.py
```

새 run 의 값은 없고 읽지도 않는다. 새 행의 file 은 값이 이미 알려진 저장 C, M, B 평가 file 의 사본으로 만든다.

- 1: 통과 file 이 그대로인지.
- 2: `mark()` 의 네 말과 문턱.
- 3: 꾸민 행의 report.
  - E3 (C seed 0 의 사본) 의 D 와 구간이 같은 뽑기로 낸 u(C seed 0) − u(C) 와 같은지, 표시가 `mark()` 를 따르는지.
  - 기준.
  - V-frame 실패 (F2a), V-card (F2b), 발산 (T1q1), file 없음 (E4, T1q8, T1p8) 을 읽지 않는지.
  - `auto_used` false 이면 F2a 를 읽는지.
  - 기준의 seed.
- 4: 덮어쓰지 않는지, tables.md 에 모든 행이 있는지.
