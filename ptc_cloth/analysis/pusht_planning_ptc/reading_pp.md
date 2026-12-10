# PushT planning (design 20261206_pusht_planning_ptc): sealed reading

- 쓴 시각: 2026-12-08T12:13:12Z (Analyst). 봉인 script pp_analyst_read_v2.py (1f0bf575) 를 Engineer PushT 기록 24절 (값 V 통과, 2026-12-08T12:10:06Z) 뒤에 돌렸다. 출력 pp_read_20261208T121234Z.json. RUNS = runs/pusht_planning_ptc_3060 (targets, openloop 은 runs/pusht_planning_ptc 로 가는 link).
- 첫 실행 (12:10:18Z) 은 RUNS 를 runs/pusht_planning_ptc 로 잘못 주어 plan 이 비어 있었다 (cells 없음, H-plan "실행하지 않음"). 그 출력은 pp_read_20261208T121018Z_wrong_runs_dir.json 으로 이름을 바꿔 남겼고 판독에 쓰지 않는다.
- 입력 sha 는 Engineer 24절의 sha 와 같다 (B_ptc beebed33, B_deq 6d3dc14d, C_ptc 1f6c2588, C_deq 15fd7477).
- seed 하나 (예비). planning 성공률이므로 Real 행은 없다 (목표에 닿았는지가 양이다).

## Results (확인: 봉인 읽기와 Engineer 의 my_pp.json 이 같다)

| Cell | n | D-eq success | PT-C success | Delta [95 % 구간] | 표시 |
|---|---|---|---|---|---|
| A | 50 | 36 (0.72) | 42 (0.84) | 0.12 [0.00, 0.25] | 가르지 못함 (아래 끝이 정확히 0.00, "> 0" 이 아님) |
| B | 30 | 5 (0.17) | 12 (0.40) | 0.23 [0.03, 0.43] | PT-C 가 높다 |
| C | 20 | 0 (0.00) | 4 (0.20) | 0.20 [0.05, 0.38] | 표시 없음 (값만) |

- 구간은 궤적 bootstrap (21 궤적, default_rng(0), 10,000 번, 버린 뽑기 0).
- block 끝 오차 e (PT-C − D-eq, px): A 1.62 [−6.06, 8.77], B −2.20 [−13.6, 9.66], C 7.47 [−13.4, 30.2]. 세 칸 모두 구간이 0 을 품는다.
- 판정: H-plan 참 (칸 B), H-clear 참 (B 가 PT-C 가 높다이고 A 는 DINO-WM 이 높다가 아님). D-eq 의 A 성공률 0.72 ≥ 0.50 이라 6.4 의 붙임말 없음. PT-C 는 발산하지 않았다. "명확한 개선" 의 말이 허락된다 (H-clear 참).
- open-loop latent MSE (model step 10, env 50 step, n 21): PT-C 0.397 (visual 0.392, proprio 0.005), D-eq 0.583 (visual 0.516, proprio 0.067), 공개 checkpoint 0.353 (visual 0.343, proprio 0.010). PT-C 가 D-eq 보다 작다 (예측 7 맞음). 공개 checkpoint 가 셋 가운데 가장 작다 (서술).
- 예측 (predictions.md 3e01c257): 1, 2, 3, 5, 7, 8 맞음. 4, 6 틀림. 2 의 "0.85 이상" 은 틀림.

## Caveats

1. 6.5 history 대조 (서술): D-eq 한 frame 41/50 = 0.82 와 history 36/50 = 0.72 의 차는 정확히 5/50 = 0.10 이다. 설계의 "|차| ≥ 0.10 → history 가 기준을 바꾼다" 에 든다. 봉인 script 는 float 로 0.0999… 를 내어 이 말을 붙이지 않았다 (Engineer 24절이 같은 것을 짚음). 봉인 script 의 결함이다. result 에는 "history 가 기준을 바꾼다 (차 5/50 = 0.10)" 로 적어야 한다. 판정에는 닿지 않는다.
2. 칸 A 의 표시는 구간 아래 끝이 정확히 0.00 인 경계에서 가르지 못함이다. 판정은 칸 B 로 정해지고 H-clear 의 조건도 A 의 표시와 상관없이 같다.
3. card 문장: 설계 18.5 는 판정 문장에 "학습은 RTX 3090, planning 은 RTX 3060 (remote host)" 을 붙이라고 하나 봉인 script 는 붙이지 않는다. PushT 설계에는 사용자의 (사용자 요청) 를 받은 절이 없다 (Engineer 24절의 말). Designer 가 정한다.
4. runs/pusht_planning_ptc_3060/EVAL_FAILED 가 있다 (내용 "report : videos"). report 의 영상 단계가 멈춘 표시다. 값 file 과 상관없다. 영상은 Engineer 25절의 v4 고침 뒤에 다시 만든다고 읽힌다.
