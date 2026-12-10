# p_state_vs_aux: sealed reading 과 producer report 의 대조

대조한 때: 2026-12-10T11:07:18Z. Engineer 의 끝 확인 (psa §38) 과 내 읽기 script 의 code V (§39, dca0276a) 가 통과한 뒤에 `runs/p_state_aux/report_tf_stage3/` (psa_values.json 7dbb01ab, psa_tables.md 403c3738) 를 열었다. 봉인 읽기는 `psa_read_v1_20261210T105506Z.json` (275dd841), 기록은 `reading.md` (d0b17957) 다.

## H-state 는 범위 안 치우침 단서와 함께만 쓸 수 있다

4.2 배, cloth mid4, 3 seeds × 5 checkpoints, 100 episodes. u 는 크게 갈수록 학습 크기 쪽으로 더 끌려온 것이고 Enc-Dec 이 0 이다 (Real 의 천 pixel 을 1 로 놓으면 Enc-Dec 0.997, R1 0.917, AUX-TF 0.821).

| 양 | 값 |
|---|---|
| D = u(AUX-TF) − u(R1), 측정 | +0.132 [+0.110, +0.158] |
| Δu_bias, 1.00 배의 b 로 계산 | +0.032 |
| Δu_bias, 1.60 배의 b 로 계산 | +0.055 |
| D − Δu_bias | +0.100 (1.00 배), +0.077 (1.60 배) |
| 판정 문턱 | 0.10 |

- 표시는 "AUX-TF 가 더 옮긴다" 다. 그 크기의 24–41 % 는 R1 이 범위 안에서 천을 Enc-Dec 보다 크게 그리고 (b 가 +0.018 … +0.042) AUX-TF 는 그렇지 않은 것 (−0.014 … +0.004) 에서 나올 수 있는 크기다.
- 그 크기를 빼면 차는 0.10 문턱에 걸치거나 아래다. Δu_bias 는 범위 안 치우침이 4.2 배에서도 그대로라고 놓은 산수이고 측정이 아니다.
- 그래서 쓸 수 있는 말은 "p 상태 행이 보조 loss 행보다 4.2 배 천을 더 지켰다. 차의 일부는 범위 안 크기 치우침과 가르지 못한다" 까지다. "p 를 상태로 둔 덕분" 이라는 말은 쓸 수 없다: H-carry 가 "다르지 않다" (+0.012 [+0.008, +0.016]) 다.

## Numbers

| 대상 | 수 | 가장 큰 차 |
|---|---|---|
| u 와 구간, seed 값 (R1, R1b, R1-re, H4-TF, AUX-TF; 4.2, 2.48, 2.00 배) | 90 | 0 |
| 판정 쌍의 u_A, u_B, D, 구간 (다섯 판정 × 세 크기) | 75 | 0 |
| φ 셋과 구간 | 9 | 0 |
| b (행 다섯 × 크기 다섯) | 25 | 0 |
| Δu_bias (다섯 판정 × 두 크기) | 10 | 0 |

다섯 verdict, 세 크기의 표시, 64.3 단서의 켜짐, 설계 5.2 의 문장이 모두 같다. report 에는 내가 읽지 않은 C, E3 행이 더 있다 (4.2 배 u: C 0.186, E3 0.221).

## Predictions

| # | 예상 | 결과 |
|---|---|---|
| 1 새 여섯 run 이 gate 를 넘음 | 75 % | 맞음 |
| 2 R1-re 세 seed 가 gate 를 넘음 | 55 % | 맞음 |
| 3 H-state "AUX-TF 가 더 옮긴다" | 45 % | 맞음 (치우침 단서) |
| 4 H-state "다르지 않다" | 20 % | 아님 |
| 5 H-carry "R1-re 가 더 옮긴다" | 30 % | 아님 |
| 6 H-carry "다르지 않다" | 35 % | 맞음 |
| 7 H-loss1 "AUX-TF 가 덜 옮긴다" | 20 % | 아님 |
| 8 H-info "H4-TF 가 덜 옮긴다" | 40 % | 아님 (가르지 못함) |
| 9 P0 R² (1.00 배, t = 8) ≤ 0.30 | 60 % | 맞음 (0.036; report 와 probe/p0.json) |
| 10 AUX-TF 의 head R² ≥ P0 + 0.10 | 65 % | 읽지 못함 |
| 11 R1 의 ρ(12) ≥ 1.5 | 50 % | 읽지 못함 |
| 12 H4-TF 의 b 가 다섯 크기 모두 양수 | 35 % | 아님 |
| 13 AUX-TF 의 b 가 다섯 크기 모두 양수 | 25 % | 아님 |

- 10: report 의 probe 표에 안쪽 R² 와 head R² 가 비어 있다. `runs/p_state_aux/probe/` 에는 p0.json 만 있고 `inner_AUXTF_s<k>.json` 이 없다. `run_psa_cpu.sh` 의 inner/head 단계가 아직 돌지 않은 것으로 보인다.
- 11: ρ = ε_re ÷ ε_carry 는 같은 rollout 의 들고 간 p 가 있어야 한다. report 의 velocity 에 R1 행이 없고 `extras/` 에 R1 의 file 이 없다. R1-re 는 p 출력을 버리므로 대신할 수 없다.

## Other points

- 설계 5.3 은 R1-re 의 gate 에 "V-frame 의 자동 셈" 을 적었고 두 읽기 모두 쓰지 않았다 (Engineer 의 지적). 설계 14.1 이 그 글을 잘못이라고 고쳐 두 눈 셈으로 바꾸고 자동 셈은 기록으로만 남기게 했으므로, 쓰지 않은 것이 설계대로다.
- velocity 표를 읽기 전에 확인할 것 (원인은 확인하지 않았다): 실제 frame 으로 낸 추정 (`real`) 의 ε 가 step 4, 8 에서 2.9–3.6 이고 step 12 에서 0.000 이며 κ 는 3.4–4.0 에서 1.000 이다. 실제 data 에서도 causal 추정과 p_ref 가 크게 다르다는 뜻이라, `re` 와 `head` 의 ε 를 model 의 속도 오차로 읽으면 안 될 수 있다.
- E2, E1, e_tok, ε, κ 는 내가 다시 계산하지 않았다. Engineer 의 끝 확인에 기댄다.
