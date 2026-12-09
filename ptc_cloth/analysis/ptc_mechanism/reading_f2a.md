# Reading: PT-C mechanism, F2a seed 0 and H-LG (design 34, 57), sealed script v31

- 읽은 때: 2026-12-08T19:39:39Z (같은 명령의 `date -u`). Analyst.
- 봉인 script: `pm_read_v31.py` (sha256 `9cf7b9b3`). 명령: `pm_read_v31.py runs/ptc_mech OUT --eye results/lab/analysis/ptc_mechanism/eye_analyst.json`, rc 0.
- 출력: `pm_read_20261208T193910Z.json` (sha256 `0ae2b7d9`).
- 입력:
  - Engineer 의 값 V 통과 목록: 평가 `runs/lab/hardware/pm/lists/F2a_s0_eval.sha256` (`199985b7`, `sha256sum -c` OK), frames `vframe_eye_F2a.sha` (`c7283220`).
  - 두 눈 셈: 내 `eye_analyst.json` 의 "F2a" 행 (utc 2026-12-08T19:38:59Z, Engineer 가 잠근 뒤에 셈), Engineer 의 `shared/engineer/vframe_eye2_F2a_s0.json` (`9a355197`, locked_utc 2026-12-08T19:37:38Z). 나는 내 셈을 적기 전에 Engineer 의 file 과 F2a 의 지표를 열지 않았다.
- X94 (읽기 전, 이름과 모양만): F2a_s0_e26..e30.npz 의 key 109 개와 모양이 R1_s0 과 같다.
- host 기록: F2a 는 host 의 사고로 한 번 처음부터 다시 학습했다 (멈춘 step 6,200, 2026-12-08T05:05:20Z, 다시 05:11:00Z). 봉인 출력이 이 줄을 문장에 붙인다 (31절).
- 앞 출력 `pm_read_20261208T172113Z.json` (`83e99322`) 과 견주면, 바뀐 칸은 F2a 의 gate 와 눈 셈, 4.1 의 F2a 칸, H-LG, KDK (16.2b), F 와 T 와 H-LG 의 문장, 예측 14 다.

## F2a row

- 두 눈 셈: 다섯 checkpoint 모두 pass 로 같다. 45 frame 가운데 40 frame 의 표시가 같다 (frame_mark_agreement 0.889, 서술).
- gate (checkpoint 다섯, n 100 episode):

| checkpoint | G1 | G2 (e, 다섯 set 가운데 최대) | G3 (E1-err, 0.60 / 0.80 / 1.00 / 1.25 / 1.60 배) | gate |
|---|---|---|---|---|
| e26 | 넘음 | 넘음 (0.031) | 0.855 / 0.820 / 0.785 / 0.781 / 0.778 | 넘지 못함 (G3) |
| e27 | 넘음 | 넘음 (0.034) | 0.853 / 0.819 / 0.784 / 0.780 / 0.778 | 넘지 못함 (G3) |
| e28 | 넘음 | 넘음 (0.021) | 0.850 / 0.817 / 0.783 / 0.779 / 0.776 | 넘지 못함 (G3) |
| e29 | 넘음 | 넘음 (0.018) | 0.852 / 0.818 / 0.783 / 0.779 / 0.777 | 넘지 못함 (G3) |
| e30 | 넘음 | 넘음 (0.023) | 0.852 / 0.818 / 0.784 / 0.780 / 0.777 | 넘지 못함 (G3) |

- G3 의 문턱은 E1-err ≤ 0.80 이다. 다섯 checkpoint 모두 0.60 배와 0.80 배에서 넘지 못한다 (0.817–0.855). 1.00–1.60 배는 0.776–0.785 로 넘는다. 행은 gate 를 넘지 못한다 (0/5).
- 4.2 배 u (서술, gate 로 읽지 않음): F2a 0.032, F2a − C D −0.153 [−0.231, −0.083], 표시 "읽지 않음 (F2a 의 gate)".

## Verdicts (34, 57; sealed)

| 칸 | 앞 출력 | 이 출력 |
|---|---|---|
| H-LG | 가르지 못함 (F2 를 아직 읽지 못함) | 거짓 |
| KDK (16.2b) | 없음 | 거짓 |
| F | 거짓 | 거짓 (맞지 않는 칸에 "F2a, F2b gate (16.2b)" 가 더해짐) |

- 봉인 문장 (H-LG): "H-LG 거짓 (1 step 의 KDK 안에서). Hamiltonian 의 KDK 꼴 안에서는 범위 안을 맞추지 못한다. 속도 항이 없어서인지 KDK 꼴 자체의 몫인지는 이 설계가 가르지 못한다 (T1 은 마감으로 하지 않음) (r = 16) (seed 하나). LG 는 학습 발산 (seed 0)".
- 봉인 문장 (KDK): "거짓 (1 step 의 KDK 안에서). Hamiltonian 의 KDK 꼴 안에서는 속도에 의존하는 힘도 범위 안을 맞추지 못한다. 속도 항이 없어서인지 KDK 꼴 자체의 몫인지는 이 설계가 가르지 못한다 (T1-p8 은 마감으로 하지 않음)".
- 다른 판정 (L, V, R, F 거짓; T, P 가르지 못함; F 의 F2c 읽기 판정 없음 (마감)) 은 바뀌지 않았다.

## Predictions (predictions.md)

| # | Quantity | 예상 | 결과 |
|---|---|---|---|
| 14 | F2a 가 gate 를 넘는다 | 45 % | 틀림 (0/5, G3) |

## Notes (서술)

- F2a 가 떨어진 칸은 작은 쪽 (0.60, 0.80 배) 의 one step 오차다. 범위 안의 rollout 크기 (G2) 와 그림 (G1, V-frame) 은 넘었다. "범위 안을 맞추지 못한다" 는 봉인 문장의 뜻은 이 G3 칸이다.
- 4.2 배의 u 0.032 는 C (0.186) 보다 훨씬 작지만, gate 로 읽지 않는 행의 값이라 판정과 서술의 견줌에 쓰지 않는다.
- 두 눈 셈의 frame 표시가 다섯 frame 에서 다르다. checkpoint 의 pass 는 같아서 V-frame 판단에는 닿지 않는다. 어느 frame 이 다른지는 Engineer 의 file 을 이 읽기 뒤에 연다.
