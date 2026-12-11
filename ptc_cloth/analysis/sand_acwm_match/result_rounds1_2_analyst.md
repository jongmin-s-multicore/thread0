# sand_acwm_match rounds 1-2: 후보 17 개의 멈춘 단계와 gate 값 (Analyst 의 읽기)

- 적은 시각: 2026-12-11T13:11:24Z (Analyst). 이 file 을 읽기 전용으로 잠근다.
- 노출: round 2 의 마지막 V-look 기록 (`vlook_acwm_analyst_r2_L4_f15_d15_s10.md`, 7d211aa6) 을 잠그고, Lab 이 round 2 에 더 올 그림이 없다고 한 뒤에 설계 49–52절, `r2_list.txt`, 장면의 값, Engineer 의 V-look 기록의 판정 줄을 열었다. model 의 값은 없다 (학습하지 않았다).
- 만든 법: `rounds_table.py` (a807c41531297e992f509d1a60c404b8c175c4ff5ffe8649c8decb6a583648d1) 를 `rounds_cands.json` (fe1d59b2310a2a4779119e61923c6c1d71d2aad784482ad903f1f8962b6065d1) 으로 CPU 에서 돌렸다. 아래 표의 숫자는 script 가 gate file 에서 옮겼고, file 마다의 sha256 은 끝의 Sources 에 있다.
- remote host 의 file 은 Hardware 의 읽기 전용 사본 `runs/sand_sim/acwm_match/gate_copies/` 를 읽었다 (SHA256SUMS 의 sha256 25c5346072b131ed424c62c576220889b8bd398f22c291591e7803b43d3d5516). 사본이 host 의 원본과 같다는 것은 Hardware 의 말이고, 나는 사본이 SHA256SUMS 와 맞는 것을 확인했다.

## Result

- 두 round 의 후보 17 개 (round 1 아홉, round 2 여덟) 가운데 35.3 의 1–6 을 모두 넘은 것은 없다.
- round 1: 일곱 후보가 4 (접촉 gate) 에서, 표면 렌더 후보가 3 (V-color, 모래 pixel 0) 에서 멈추었다. s33_L4_a 는 1–5 를 넘고 6 (V-look-acwm) 에서 멈추었다. 4 에서 멈춘 일곱은 모두 접촉 frame 비 `F_c` 가 원본보다 낮아 떨어졌고, `E_c` 와 C2 는 넘었다.
- round 2: 여덟 후보 모두 1–5 (접촉 gate, 47절의 지킴, 넓이 비 넷) 를 넘고 6 에서 멈추었다. 네 후보 (d15_s06, f15_d15_s10, c01_d15, f15_d15) 는 첫 run 이 V-settle (a050 0.0201–0.0223, 한계 0.02) 에서 멈추어 51절대로 한 번 다시 돌렸다.
- V-look-acwm: 그림을 본 아홉 장면 모두 두 사람이 항목 1 (표면의 결) 을 "다른 꼴" 로 적었다. 항목 2 (덩어리) 는 Analyst 가 아홉 모두 "같은 꼴", Engineer 가 여덟 "같은 꼴" 과 하나 (r2_L2_f15_d15) "다른 꼴" 이다. 이 차는 통과 여부를 바꾸지 않는다.
- 2.0 배의 접촉 값은 넘은 후보도 원본보다 낮다. `F_c` 는 round 1 의 여덟 후보가 0.655–0.712, round 2 의 여덟 후보가 0.716–0.739 이고 원본은 0.799 다 (episode 100 대 100). round 2 의 차 (−0.083 에서 −0.060) 는 gate 의 허용 폭 안이다.
- 설계 45.4 대로면 이 실험 줄은 멈추고 여섯 행은 학습하지 않는다. 결정은 Lab 의 것이다.

## What the eyes saw (내 기록의 말)

- 원본의 모래는 바깥 테두리 띠가 가운데보다 진한 파란색이다. 아홉 장면 어느 것에도 이 띠가 같은 꼴로 나오지 않았다. 까닭은 장면마다의 `vlook_acwm_analyst_*.md` 에 있다. Engineer 의 까닭은 여기에 옮기지 않았다.
- 결 값 (아래 Texture) 이 원본 8.04 에 가까운 후보 (9.9–11.6) 도 두 사람 모두 항목 1 을 "다른 꼴" 로 적었다. 이 값은 모래 mask 를 4 번 깎은 안쪽만 보므로 테두리 띠는 들어 있지 않다.

## Predictions

| # | Quantity | 내 값 | Result |
|---|---|---|---|
| 12–16 | R-TF 행 | - | 읽지 않음 (학습 없음) |
| 17 | round 1 후보 하나 이상이 1–6 을 넘음 | 35 % | 아님 |
| 18 | round 1 후보 하나 이상이 1–4 를 넘음 | 50 % | 맞음 (s33_L4_a) |
| 19 | 처음 V-look 에서 두 사람이 두 항목 모두 "같은 꼴" | 30 % | 아님 |
| 20, 21 | 고른 장면의 먼 판정 양, C1 | 90 %, 45 % | 읽지 않음 (고른 장면 없음) |
| 22 | round 2 후보 하나 이상이 1–6 을 넘음 | 25 % | 아님 |

값의 출처: `predictions_v10.md` 14917fa2, `predictions_v10_round1_results.md` 81b0dcd8, `predictions_v10_s45.md` b531890b.

## Limits

- gate 는 장면의 확인이다. 이 결과는 어느 model 에 대해서도 말하지 않는다.
- V-look-acwm 은 사람의 눈이고 숫자 문턱이 없다 (설계 한계 17). 두 사람이 본 것은 같은 action 의 20 쌍 (1.0 배) 과 짝이 없는 2.2 배 20 개의 PNG 다.
- 후보마다 card 가 다르다 (RTX 3060, 3090, 3090 Ti). round 2 의 판 탁자는 round 1 과 물리가 조금 다르다 (한계 23).
- V-settle 로 다시 돌리는 규칙은 round 2 가운데 정했다 (한계 24).
- V-action 은 `checks.json` 의 `V-action.passed` (옛 규칙) 가 아니라 사슬이 쓰는 25절의 규칙으로 다시 계산했다.
- 생성 시간 (2) 은 값이 있는 run 모두 24 시간 안이다 (표면 렌더 후보는 V-color 에서 멈추어 값이 없다). V-count, V-amount, V-mask 는 smoke 까지 간 run 에서 모두 넘었다.

## Stop step (design 35.3)

step: 2 생성 시간, 3 smoke 확인, 4 접촉 gate, 5 넓이 비, 6 V-look-acwm

| round | candidate | host | 생성 시간 h (한계) | stop step | 멈추게 한 값 |
|---|---|---|---|---|---|
| 1 | s55_L2_a | 이 머신 | 0.77 (24) | 4 | paired20 F_c 0.546 (Real 0.591, diff -0.045, tol 0.034, n 20); a200 F_c 0.694 (Real 0.799, diff -0.105, tol 0.091, n 100) |
| 1 | s55_L2_b | 이 머신 | 0.80 (24) | 4 | paired20 F_c 0.524 (Real 0.591, diff -0.066, tol 0.043, n 20); a200 F_c 0.655 (Real 0.799, diff -0.144, tol 0.098, n 100) |
| 1 | s55_L4_a | 이 머신 | 0.86 (24) | 4 | a200 F_c 0.685 (Real 0.799, diff -0.114, tol 0.090, n 100); a220 F_c 0.714 (Real 0.799, diff -0.085, tol 0.083, n 100) |
| 1 | s55_L4_b | host5 | 0.83 (24) | 4 | paired20 F_c 0.545 (Real 0.591, diff -0.046, tol 0.038, n 20); a200 F_c 0.688 (Real 0.799, diff -0.111, tol 0.094, n 100) |
| 1 | s55_L4_b_surface | host1 | - | 3 | V-color: 모래 pixel 0, 색 중앙값 [nan, nan, nan] (Real [77.0, 219.0, 253.0], 허용 10) |
| 1 | s33_L2_a | host2 | 0.81 (24) | 4 | paired20 F_c 0.541 (Real 0.591, diff -0.049, tol 0.037, n 20); a200 F_c 0.687 (Real 0.799, diff -0.112, tol 0.093, n 100) |
| 1 | s33_L2_b | host4 | 0.83 (24) | 4 | paired20 F_c 0.535 (Real 0.591, diff -0.055, tol 0.038, n 20); a200 F_c 0.679 (Real 0.799, diff -0.120, tol 0.096, n 100) |
| 1 | s33_L4_a | 이 머신 | 0.89 (24) | 6 | V-look-acwm: Analyst: 1 다른 꼴, 2 같은 꼴; Engineer: 1 다른 꼴, 2 같은 꼴 |
| 1 | s33_L4_b | 이 머신 | 0.88 (24) | 4 | paired20 F_c 0.559 (Real 0.591, diff -0.032, tol 0.030, n 20); a200 F_c 0.705 (Real 0.799, diff -0.094, tol 0.090, n 100) |
| 2 | r2_L4_d10_s06 | 이 머신 | 0.88 (24) | 6 | V-look-acwm: Analyst: 1 다른 꼴, 2 같은 꼴; Engineer: 1 다른 꼴, 2 같은 꼴 |
| 2 | r2_L4_f15_d10_s10 | host1 | 0.93 (24) | 6 | V-look-acwm: Analyst: 1 다른 꼴, 2 같은 꼴; Engineer: 1 다른 꼴, 2 같은 꼴 |
| 2 | r2_L4_d15_s06 (first run) | 이 머신 | 0.86 (24) | 3 | V-settle: a050 0.0214 (한계 0.02) |
| 2 | r2_L4_d15_s06 (rerun) | host2 | 0.92 (24) | 6 | V-look-acwm: Analyst: 1 다른 꼴, 2 같은 꼴; Engineer: 1 다른 꼴, 2 같은 꼴 |
| 2 | r2_L4_f15_d15_s10 (first run) | host2 | 0.89 (24) | 3 | V-settle: a050 0.0223 (한계 0.02) |
| 2 | r2_L4_f15_d15_s10 (rerun) | 이 머신 | 0.89 (24) | 6 | V-look-acwm: Analyst: 1 다른 꼴, 2 같은 꼴; Engineer: 1 다른 꼴, 2 같은 꼴 |
| 2 | r2_L4_c01_d15 (first run) | host4 | 0.89 (24) | 3 | V-settle: a050 0.0201 (한계 0.02) |
| 2 | r2_L4_c01_d15 (rerun) | host4 | 0.91 (24) | 6 | V-look-acwm: Analyst: 1 다른 꼴, 2 같은 꼴; Engineer: 1 다른 꼴, 2 같은 꼴 |
| 2 | r2_L4_f15_d15 (first run) | host5 | 0.90 (24) | 3 | V-settle: a050 0.0223 (한계 0.02) |
| 2 | r2_L4_f15_d15 (rerun) | host5 | 0.92 (24) | 6 | V-look-acwm: Analyst: 1 다른 꼴, 2 같은 꼴; Engineer: 1 다른 꼴, 2 같은 꼴 |
| 2 | r2_L3_d15_s06 | 이 머신 | 0.83 (24) | 6 | V-look-acwm: Analyst: 1 다른 꼴, 2 같은 꼴; Engineer: 1 다른 꼴, 2 같은 꼴 |
| 2 | r2_L2_f15_d15 | 이 머신 | 0.80 (24) | 6 | V-look-acwm: Analyst: 1 다른 꼴, 2 같은 꼴; Engineer: 1 다른 꼴, 2 다른 꼴 |

## Markers

- round 1 `s55_L2_a` (이 머신; `runs/sand_sim/acwm_match/scenes_v10/s55_L2_a`)
  - STOP_contact: 1 2026-12-11T10:25:03Z a contact gate did not pass (contactgate/contact_gate.json)
- round 1 `s55_L2_b` (이 머신; `runs/sand_sim/acwm_match/scenes_v10/s55_L2_b`)
  - STOP_contact: 1 2026-12-11T10:44:28Z a contact gate did not pass (contactgate/contact_gate.json)
- round 1 `s55_L4_a` (이 머신; `runs/sand_sim/acwm_match/scenes_v10/s55_L4_a`)
  - STOP_contact: 1 2026-12-11T11:08:11Z a contact gate did not pass (contactgate/contact_gate.json)
- round 1 `s55_L4_b` (host5; `runs/sand_sim/acwm_match/gate_copies/host5/scenes_v10_v6/s55_L4_b`)
  - STOP_contact: 1 2026-12-11T11:19:33Z a contact gate did not pass (contactgate/contact_gate.json) (remote host, NVIDIA GeForce RTX 3060)
- round 1 `s55_L4_b_surface` (host1; `runs/sand_sim/acwm_match/gate_copies/host1/scenes_v10_v6/s55_L4_b_surface`)
  - STOP_colors: 1 2026-12-11T11:01:09Z V-color did not pass (colors_cfg.json) (remote host, NVIDIA GeForce RTX 3060)
- round 1 `s33_L2_a` (host2; `runs/sand_sim/acwm_match/gate_copies/host2/scenes_v10_v6/s33_L2_a`)
  - STOP_contact: 1 2026-12-11T11:17:23Z a contact gate did not pass (contactgate/contact_gate.json) (remote host, NVIDIA GeForce RTX 3060)
- round 1 `s33_L2_b` (host4; `runs/sand_sim/acwm_match/gate_copies/host4/scenes_v10_v6/s33_L2_b`)
  - STOP_contact: 1 2026-12-11T11:18:56Z a contact gate did not pass (contactgate/contact_gate.json) (remote host, NVIDIA GeForce RTX 3060)
- round 1 `s33_L4_a` (이 머신; `runs/sand_sim/acwm_match/scenes_v10_v6/s33_L4_a`)
  - SCENE_DONE: 0 2026-12-11T11:25:28Z the gates of 35.3 steps 2-4 passed (local, NVIDIA GeForce RTX 3090 Ti); V-look (35.1), then the area ratios (35.2), the texture and C1 (36, 38)
- round 1 `s33_L4_b` (이 머신; `runs/sand_sim/acwm_match/scenes_v10_v6/s33_L4_b`)
  - STOP_contact: 1 2026-12-11T11:32:32Z a contact gate did not pass (contactgate/contact_gate.json) (local, NVIDIA GeForce RTX 3090)
- round 2 `r2_L4_d10_s06` (이 머신; `runs/sand_sim/acwm_match/scenes_v10_v7/r2_L4_d10_s06`)
  - SCENE_DONE: 0 2026-12-11T12:30:13Z the gates of 35.3 steps 2-4 passed (local, NVIDIA GeForce RTX 3090 Ti); V-look (35.1), then the area ratios (35.2), the texture and C1 (36, 38)
- round 2 `r2_L4_f15_d10_s10` (host1; `runs/sand_sim/acwm_match/gate_copies/host1/scenes_v10_v7/r2_L4_f15_d10_s10`)
  - SCENE_DONE: 0 2026-12-11T12:44:07Z the gates of 35.3 steps 2-4 passed (remote host, NVIDIA GeForce RTX 3060); V-look (35.1), then the area ratios (35.2), the texture and C1 (36, 38)
- round 2 `r2_L4_d15_s06 (first run)` (이 머신; `runs/sand_sim/acwm_match/scenes_v10_v7/r2_L4_d15_s06`)
  - STOP_smoke: 1 2026-12-11T12:06:58Z did not pass: V-settle (smoke/checks.json) (local, NVIDIA GeForce RTX 3090)
- round 2 `r2_L4_d15_s06 (rerun)` (host2; `runs/sand_sim/acwm_match/gate_copies/host2/scenes_v10_v7s/r2_L4_d15_s06`)
  - SCENE_DONE: 0 2026-12-11T12:53:43Z the gates of 35.3 steps 2-4 passed (remote host, NVIDIA GeForce RTX 3060); V-look (35.1), then the area ratios (35.2), the texture and C1 (36, 38)
- round 2 `r2_L4_f15_d15_s10 (first run)` (host2; `runs/sand_sim/acwm_match/gate_copies/host2/scenes_v10_v7/r2_L4_f15_d15_s10`)
  - STOP_smoke: 1 2026-12-11T12:16:36Z did not pass: V-settle (smoke/checks.json) (remote host, NVIDIA GeForce RTX 3060)
- round 2 `r2_L4_f15_d15_s10 (rerun)` (이 머신; `runs/sand_sim/acwm_match/scenes_v10_v7s/r2_L4_f15_d15_s10`)
  - SCENE_DONE: 0 2026-12-11T13:05:15Z the gates of 35.3 steps 2-4 passed (local, NVIDIA GeForce RTX 3090); V-look (35.1), then the area ratios (35.2), the texture and C1 (36, 38)
- round 2 `r2_L4_c01_d15 (first run)` (host4; `runs/sand_sim/acwm_match/gate_copies/host4/scenes_v10_v7/r2_L4_c01_d15`)
  - STOP_smoke: 1 2026-12-11T12:16:33Z did not pass: V-settle (smoke/checks.json) (remote host, NVIDIA GeForce RTX 3060)
- round 2 `r2_L4_c01_d15 (rerun)` (host4; `runs/sand_sim/acwm_match/gate_copies/host4/scenes_v10_v7s/r2_L4_c01_d15`)
  - SCENE_DONE: 0 2026-12-11T12:54:07Z the gates of 35.3 steps 2-4 passed (remote host, NVIDIA GeForce RTX 3060); V-look (35.1), then the area ratios (35.2), the texture and C1 (36, 38)
- round 2 `r2_L4_f15_d15 (first run)` (host5; `runs/sand_sim/acwm_match/gate_copies/host5/scenes_v10_v7/r2_L4_f15_d15`)
  - STOP_smoke: 1 2026-12-11T12:16:40Z did not pass: V-settle (smoke/checks.json) (remote host, NVIDIA GeForce RTX 3060)
- round 2 `r2_L4_f15_d15 (rerun)` (host5; `runs/sand_sim/acwm_match/gate_copies/host5/scenes_v10_v7s/r2_L4_f15_d15`)
  - SCENE_DONE: 0 2026-12-11T12:54:09Z the gates of 35.3 steps 2-4 passed (remote host, NVIDIA GeForce RTX 3060); V-look (35.1), then the area ratios (35.2), the texture and C1 (36, 38)
- round 2 `r2_L3_d15_s06` (이 머신; `runs/sand_sim/acwm_match/scenes_v10_v7/r2_L3_d15_s06`)
  - SCENE_DONE: 0 2026-12-11T12:36:25Z the gates of 35.3 steps 2-4 passed (local, NVIDIA GeForce RTX 3090); V-look (35.1), then the area ratios (35.2), the texture and C1 (36, 38)
- round 2 `r2_L2_f15_d15` (이 머신; `runs/sand_sim/acwm_match/scenes_v10_v7/r2_L2_f15_d15`)
  - SCENE_DONE: 0 2026-12-11T12:56:27Z the gates of 35.3 steps 2-4 passed (local, NVIDIA GeForce RTX 3090 Ti); V-look (35.1), then the area ratios (35.2), the texture and C1 (36, 38)

## Pass/fail by stage

| round | candidate | V-color | V-cam | smoke checks | contact (paired20 / train / judged / C2) | guard (m / m_ref) | area ratios |
|---|---|---|---|---|---|---|---|
| 1 | s55_L2_a | pass | pass | pass | FAIL / pass / FAIL / pass | - | - |
| 1 | s55_L2_b | pass | pass | pass | FAIL / pass / FAIL / pass | - | - |
| 1 | s55_L4_a | pass | pass | pass | pass / pass / FAIL / pass | - | - |
| 1 | s55_L4_b | pass | pass | pass | FAIL / pass / FAIL / pass | - | - |
| 1 | s55_L4_b_surface | FAIL | - | - | - | - | - |
| 1 | s33_L2_a | pass | pass | pass | FAIL / pass / FAIL / pass | - | - |
| 1 | s33_L2_b | pass | pass | pass | FAIL / pass / FAIL / pass | - | - |
| 1 | s33_L4_a | pass | pass | pass | pass / pass / pass / pass | - | pass |
| 1 | s33_L4_b | pass | pass | pass | FAIL / pass / FAIL / pass | - | - |
| 2 | r2_L4_d10_s06 | pass | pass | pass | pass / pass / pass / pass | pass (0.825 / 0.813) | pass |
| 2 | r2_L4_f15_d10_s10 | pass | pass | pass | pass / pass / pass / pass | pass (0.837 / 0.828) | pass |
| 2 | r2_L4_d15_s06 (first run) | pass | pass | FAIL V-settle | - | - | - |
| 2 | r2_L4_d15_s06 (rerun) | pass | pass | pass | pass / pass / pass / pass | pass (0.840 / 0.817) | pass |
| 2 | r2_L4_f15_d15_s10 (first run) | pass | pass | FAIL V-settle | - | - | - |
| 2 | r2_L4_f15_d15_s10 (rerun) | pass | pass | pass | pass / pass / pass / pass | pass (0.850 / 0.830) | pass |
| 2 | r2_L4_c01_d15 (first run) | pass | pass | FAIL V-settle | - | - | - |
| 2 | r2_L4_c01_d15 (rerun) | pass | pass | pass | pass / pass / pass / pass | pass (0.841 / 0.815) | pass |
| 2 | r2_L4_f15_d15 (first run) | pass | pass | FAIL V-settle | - | - | - |
| 2 | r2_L4_f15_d15 (rerun) | pass | pass | pass | pass / pass / pass / pass | pass (0.848 / 0.830) | pass |
| 2 | r2_L3_d15_s06 | pass | pass | pass | pass / pass / pass / pass | pass (0.833 / 0.812) | pass |
| 2 | r2_L2_f15_d15 | pass | pass | pass | pass / pass / pass / pass | pass (0.838 / 0.817) | pass |

## Smoke values

| round | candidate | V-settle max change (limit 0.02) | over the limit | V-mask corr (limit 0.9) |
|---|---|---|---|---|
| 1 | s55_L2_a | 0.0043 | - | 0.9999 |
| 1 | s55_L2_b | 0.0061 | - | 0.9999 |
| 1 | s55_L4_a | 0.0148 | - | 0.9988 |
| 1 | s55_L4_b | 0.0127 | - | 0.9998 |
| 1 | s33_L2_a | 0.0012 | - | 0.9999 |
| 1 | s33_L2_b | 0.0041 | - | 1.0000 |
| 1 | s33_L4_a | 0.0177 | - | 0.9996 |
| 1 | s33_L4_b | 0.0117 | - | 0.9997 |
| 2 | r2_L4_d10_s06 | 0.0162 | - | 0.9995 |
| 2 | r2_L4_f15_d10_s10 | 0.0152 | - | 0.9995 |
| 2 | r2_L4_d15_s06 (first run) | 0.0214 | a050 0.0214 | 0.9995 |
| 2 | r2_L4_d15_s06 (rerun) | 0.0158 | - | 0.9994 |
| 2 | r2_L4_f15_d15_s10 (first run) | 0.0223 | a050 0.0223 | 0.9995 |
| 2 | r2_L4_f15_d15_s10 (rerun) | 0.0139 | - | 0.9995 |
| 2 | r2_L4_c01_d15 (first run) | 0.0201 | a050 0.0201 | 0.9996 |
| 2 | r2_L4_c01_d15 (rerun) | 0.0151 | - | 0.9995 |
| 2 | r2_L4_f15_d15 (first run) | 0.0223 | a050 0.0223 | 0.9995 |
| 2 | r2_L4_f15_d15 (rerun) | 0.0139 | - | 0.9995 |
| 2 | r2_L3_d15_s06 | 0.0141 | - | 0.9998 |
| 2 | r2_L2_f15_d15 | 0.0008 | - | 0.9999 |

## Contact values: ours vs Real (ACWM original)

`diff` = ours - Real. `tol` 은 gate 가 쓴 허용 폭 (2 표준 오차). 한쪽 조건이라 diff >= 0 이거나 |diff| <= tol 이면 pass.

| round | candidate | group | quantity | ours | Real | diff | tol | n | gate |
|---|---|---|---|---|---|---|---|---|---|
| 1 | s55_L2_a | paired20 | E_c | 0.800 | 0.900 | -0.100 | 0.138 | 20 | pass |
| 1 | s55_L2_a | paired20 | F_c | 0.546 | 0.591 | -0.045 | 0.034 | 20 | FAIL |
| 1 | s55_L2_a | a075 | E_c | 0.790 | 0.810 | -0.020 | 0.137 | 100 | pass |
| 1 | s55_L2_a | a075 | F_c | 0.458 | 0.488 | -0.030 | 0.112 | 100 | pass |
| 1 | s55_L2_a | a100 | E_c | 0.840 | 0.810 | +0.030 | 0.129 | 100 | pass |
| 1 | s55_L2_a | a100 | F_c | 0.499 | 0.488 | +0.011 | 0.104 | 100 | pass |
| 1 | s55_L2_a | a150 | E_c | 0.970 | 0.810 | +0.160 | 0.090 | 100 | pass |
| 1 | s55_L2_a | a150 | F_c | 0.667 | 0.488 | +0.179 | 0.096 | 100 | pass |
| 1 | s55_L2_a | a200 | E_c | 0.980 | 0.990 | -0.010 | 0.048 | 100 | pass |
| 1 | s55_L2_a | a200 | F_c | 0.694 | 0.799 | -0.105 | 0.091 | 100 | FAIL |
| 1 | s55_L2_a | a220 | E_c | 1.000 | 0.990 | +0.010 | 0.020 | 100 | pass |
| 1 | s55_L2_a | a220 | F_c | 0.749 | 0.799 | -0.050 | 0.082 | 100 | pass |
| 1 | s55_L2_b | paired20 | E_c | 0.800 | 0.900 | -0.100 | 0.200 | 20 | pass |
| 1 | s55_L2_b | paired20 | F_c | 0.524 | 0.591 | -0.066 | 0.043 | 20 | FAIL |
| 1 | s55_L2_b | a075 | E_c | 0.800 | 0.810 | -0.010 | 0.135 | 100 | pass |
| 1 | s55_L2_b | a075 | F_c | 0.443 | 0.488 | -0.045 | 0.111 | 100 | pass |
| 1 | s55_L2_b | a100 | E_c | 0.880 | 0.810 | +0.070 | 0.120 | 100 | pass |
| 1 | s55_L2_b | a100 | F_c | 0.479 | 0.488 | -0.010 | 0.103 | 100 | pass |
| 1 | s55_L2_b | a150 | E_c | 0.970 | 0.810 | +0.160 | 0.090 | 100 | pass |
| 1 | s55_L2_b | a150 | F_c | 0.639 | 0.488 | +0.151 | 0.101 | 100 | pass |
| 1 | s55_L2_b | a200 | E_c | 0.940 | 0.990 | -0.050 | 0.067 | 100 | pass |
| 1 | s55_L2_b | a200 | F_c | 0.655 | 0.799 | -0.144 | 0.098 | 100 | FAIL |
| 1 | s55_L2_b | a220 | E_c | 0.990 | 0.990 | +0.000 | 0.040 | 100 | pass |
| 1 | s55_L2_b | a220 | F_c | 0.715 | 0.799 | -0.084 | 0.086 | 100 | pass |
| 1 | s55_L4_a | paired20 | E_c | 0.800 | 0.900 | -0.100 | 0.200 | 20 | pass |
| 1 | s55_L4_a | paired20 | F_c | 0.584 | 0.591 | -0.007 | 0.081 | 20 | pass |
| 1 | s55_L4_a | a075 | E_c | 0.750 | 0.810 | -0.060 | 0.142 | 100 | pass |
| 1 | s55_L4_a | a075 | F_c | 0.445 | 0.488 | -0.043 | 0.112 | 100 | pass |
| 1 | s55_L4_a | a100 | E_c | 0.820 | 0.810 | +0.010 | 0.132 | 100 | pass |
| 1 | s55_L4_a | a100 | F_c | 0.497 | 0.488 | +0.009 | 0.104 | 100 | pass |
| 1 | s55_L4_a | a150 | E_c | 0.970 | 0.810 | +0.160 | 0.090 | 100 | pass |
| 1 | s55_L4_a | a150 | F_c | 0.668 | 0.488 | +0.180 | 0.094 | 100 | pass |
| 1 | s55_L4_a | a200 | E_c | 0.980 | 0.990 | -0.010 | 0.048 | 100 | pass |
| 1 | s55_L4_a | a200 | F_c | 0.685 | 0.799 | -0.114 | 0.090 | 100 | FAIL |
| 1 | s55_L4_a | a220 | E_c | 0.990 | 0.990 | +0.000 | 0.040 | 100 | pass |
| 1 | s55_L4_a | a220 | F_c | 0.714 | 0.799 | -0.085 | 0.083 | 100 | FAIL |
| 1 | s55_L4_b | paired20 | E_c | 0.800 | 0.900 | -0.100 | 0.138 | 20 | pass |
| 1 | s55_L4_b | paired20 | F_c | 0.545 | 0.591 | -0.046 | 0.038 | 20 | FAIL |
| 1 | s55_L4_b | a075 | E_c | 0.800 | 0.810 | -0.010 | 0.135 | 100 | pass |
| 1 | s55_L4_b | a075 | F_c | 0.461 | 0.488 | -0.028 | 0.111 | 100 | pass |
| 1 | s55_L4_b | a100 | E_c | 0.860 | 0.810 | +0.050 | 0.125 | 100 | pass |
| 1 | s55_L4_b | a100 | F_c | 0.500 | 0.488 | +0.012 | 0.104 | 100 | pass |
| 1 | s55_L4_b | a150 | E_c | 0.970 | 0.810 | +0.160 | 0.090 | 100 | pass |
| 1 | s55_L4_b | a150 | F_c | 0.675 | 0.488 | +0.187 | 0.095 | 100 | pass |
| 1 | s55_L4_b | a200 | E_c | 0.970 | 0.990 | -0.020 | 0.054 | 100 | pass |
| 1 | s55_L4_b | a200 | F_c | 0.688 | 0.799 | -0.111 | 0.094 | 100 | FAIL |
| 1 | s55_L4_b | a220 | E_c | 0.990 | 0.990 | +0.000 | 0.040 | 100 | pass |
| 1 | s55_L4_b | a220 | F_c | 0.726 | 0.799 | -0.073 | 0.084 | 100 | pass |
| 1 | s33_L2_a | paired20 | E_c | 0.750 | 0.900 | -0.150 | 0.164 | 20 | pass |
| 1 | s33_L2_a | paired20 | F_c | 0.541 | 0.591 | -0.049 | 0.037 | 20 | FAIL |
| 1 | s33_L2_a | a075 | E_c | 0.790 | 0.810 | -0.020 | 0.137 | 100 | pass |
| 1 | s33_L2_a | a075 | F_c | 0.458 | 0.488 | -0.030 | 0.112 | 100 | pass |
| 1 | s33_L2_a | a100 | E_c | 0.840 | 0.810 | +0.030 | 0.129 | 100 | pass |
| 1 | s33_L2_a | a100 | F_c | 0.494 | 0.488 | +0.006 | 0.104 | 100 | pass |
| 1 | s33_L2_a | a150 | E_c | 0.970 | 0.810 | +0.160 | 0.090 | 100 | pass |
| 1 | s33_L2_a | a150 | F_c | 0.662 | 0.488 | +0.174 | 0.097 | 100 | pass |
| 1 | s33_L2_a | a200 | E_c | 0.970 | 0.990 | -0.020 | 0.054 | 100 | pass |
| 1 | s33_L2_a | a200 | F_c | 0.687 | 0.799 | -0.112 | 0.093 | 100 | FAIL |
| 1 | s33_L2_a | a220 | E_c | 0.990 | 0.990 | +0.000 | 0.040 | 100 | pass |
| 1 | s33_L2_a | a220 | F_c | 0.747 | 0.799 | -0.052 | 0.083 | 100 | pass |
| 1 | s33_L2_b | paired20 | E_c | 0.750 | 0.900 | -0.150 | 0.164 | 20 | pass |
| 1 | s33_L2_b | paired20 | F_c | 0.535 | 0.591 | -0.055 | 0.038 | 20 | FAIL |
| 1 | s33_L2_b | a075 | E_c | 0.800 | 0.810 | -0.010 | 0.135 | 100 | pass |
| 1 | s33_L2_b | a075 | F_c | 0.456 | 0.488 | -0.032 | 0.111 | 100 | pass |
| 1 | s33_L2_b | a100 | E_c | 0.840 | 0.810 | +0.030 | 0.129 | 100 | pass |
| 1 | s33_L2_b | a100 | F_c | 0.490 | 0.488 | +0.002 | 0.104 | 100 | pass |
| 1 | s33_L2_b | a150 | E_c | 0.970 | 0.810 | +0.160 | 0.090 | 100 | pass |
| 1 | s33_L2_b | a150 | F_c | 0.666 | 0.488 | +0.178 | 0.097 | 100 | pass |
| 1 | s33_L2_b | a200 | E_c | 0.930 | 0.990 | -0.060 | 0.071 | 100 | pass |
| 1 | s33_L2_b | a200 | F_c | 0.679 | 0.799 | -0.120 | 0.096 | 100 | FAIL |
| 1 | s33_L2_b | a220 | E_c | 0.990 | 0.990 | +0.000 | 0.040 | 100 | pass |
| 1 | s33_L2_b | a220 | F_c | 0.736 | 0.799 | -0.063 | 0.084 | 100 | pass |
| 1 | s33_L4_a | paired20 | E_c | 0.850 | 0.900 | -0.050 | 0.176 | 20 | pass |
| 1 | s33_L4_a | paired20 | F_c | 0.599 | 0.591 | +0.009 | 0.080 | 20 | pass |
| 1 | s33_L4_a | a075 | E_c | 0.790 | 0.810 | -0.020 | 0.137 | 100 | pass |
| 1 | s33_L4_a | a075 | F_c | 0.473 | 0.488 | -0.016 | 0.111 | 100 | pass |
| 1 | s33_L4_a | a100 | E_c | 0.850 | 0.810 | +0.040 | 0.127 | 100 | pass |
| 1 | s33_L4_a | a100 | F_c | 0.525 | 0.488 | +0.036 | 0.105 | 100 | pass |
| 1 | s33_L4_a | a150 | E_c | 0.970 | 0.810 | +0.160 | 0.090 | 100 | pass |
| 1 | s33_L4_a | a150 | F_c | 0.698 | 0.488 | +0.210 | 0.092 | 100 | pass |
| 1 | s33_L4_a | a200 | E_c | 0.990 | 0.990 | +0.000 | 0.040 | 100 | pass |
| 1 | s33_L4_a | a200 | F_c | 0.712 | 0.799 | -0.087 | 0.090 | 100 | pass |
| 1 | s33_L4_a | a220 | E_c | 1.000 | 0.990 | +0.010 | 0.020 | 100 | pass |
| 1 | s33_L4_a | a220 | F_c | 0.768 | 0.799 | -0.031 | 0.080 | 100 | pass |
| 1 | s33_L4_b | paired20 | E_c | 0.850 | 0.900 | -0.050 | 0.100 | 20 | pass |
| 1 | s33_L4_b | paired20 | F_c | 0.559 | 0.591 | -0.032 | 0.030 | 20 | FAIL |
| 1 | s33_L4_b | a075 | E_c | 0.800 | 0.810 | -0.010 | 0.135 | 100 | pass |
| 1 | s33_L4_b | a075 | F_c | 0.469 | 0.488 | -0.020 | 0.111 | 100 | pass |
| 1 | s33_L4_b | a100 | E_c | 0.850 | 0.810 | +0.040 | 0.127 | 100 | pass |
| 1 | s33_L4_b | a100 | F_c | 0.516 | 0.488 | +0.028 | 0.104 | 100 | pass |
| 1 | s33_L4_b | a150 | E_c | 0.970 | 0.810 | +0.160 | 0.090 | 100 | pass |
| 1 | s33_L4_b | a150 | F_c | 0.687 | 0.488 | +0.199 | 0.094 | 100 | pass |
| 1 | s33_L4_b | a200 | E_c | 0.990 | 0.990 | +0.000 | 0.040 | 100 | pass |
| 1 | s33_L4_b | a200 | F_c | 0.705 | 0.799 | -0.094 | 0.090 | 100 | FAIL |
| 1 | s33_L4_b | a220 | E_c | 1.000 | 0.990 | +0.010 | 0.020 | 100 | pass |
| 1 | s33_L4_b | a220 | F_c | 0.758 | 0.799 | -0.041 | 0.081 | 100 | pass |
| 2 | r2_L4_d10_s06 | paired20 | E_c | 0.850 | 0.900 | -0.050 | 0.176 | 20 | pass |
| 2 | r2_L4_d10_s06 | paired20 | F_c | 0.588 | 0.591 | -0.002 | 0.066 | 20 | pass |
| 2 | r2_L4_d10_s06 | a075 | E_c | 0.790 | 0.810 | -0.020 | 0.137 | 100 | pass |
| 2 | r2_L4_d10_s06 | a075 | F_c | 0.469 | 0.488 | -0.020 | 0.112 | 100 | pass |
| 2 | r2_L4_d10_s06 | a100 | E_c | 0.840 | 0.810 | +0.030 | 0.129 | 100 | pass |
| 2 | r2_L4_d10_s06 | a100 | F_c | 0.522 | 0.488 | +0.034 | 0.105 | 100 | pass |
| 2 | r2_L4_d10_s06 | a150 | E_c | 0.970 | 0.810 | +0.160 | 0.090 | 100 | pass |
| 2 | r2_L4_d10_s06 | a150 | F_c | 0.698 | 0.488 | +0.210 | 0.093 | 100 | pass |
| 2 | r2_L4_d10_s06 | a200 | E_c | 0.990 | 0.990 | +0.000 | 0.040 | 100 | pass |
| 2 | r2_L4_d10_s06 | a200 | F_c | 0.716 | 0.799 | -0.083 | 0.090 | 100 | pass |
| 2 | r2_L4_d10_s06 | a220 | E_c | 1.000 | 0.990 | +0.010 | 0.020 | 100 | pass |
| 2 | r2_L4_d10_s06 | a220 | F_c | 0.775 | 0.799 | -0.024 | 0.078 | 100 | pass |
| 2 | r2_L4_f15_d10_s10 | paired20 | E_c | 0.800 | 0.900 | -0.100 | 0.200 | 20 | pass |
| 2 | r2_L4_f15_d10_s10 | paired20 | F_c | 0.578 | 0.591 | -0.013 | 0.054 | 20 | pass |
| 2 | r2_L4_f15_d10_s10 | a075 | E_c | 0.800 | 0.810 | -0.010 | 0.135 | 100 | pass |
| 2 | r2_L4_f15_d10_s10 | a075 | F_c | 0.472 | 0.488 | -0.016 | 0.112 | 100 | pass |
| 2 | r2_L4_f15_d10_s10 | a100 | E_c | 0.850 | 0.810 | +0.040 | 0.127 | 100 | pass |
| 2 | r2_L4_f15_d10_s10 | a100 | F_c | 0.526 | 0.488 | +0.038 | 0.105 | 100 | pass |
| 2 | r2_L4_f15_d10_s10 | a150 | E_c | 0.970 | 0.810 | +0.160 | 0.090 | 100 | pass |
| 2 | r2_L4_f15_d10_s10 | a150 | F_c | 0.707 | 0.488 | +0.219 | 0.092 | 100 | pass |
| 2 | r2_L4_f15_d10_s10 | a200 | E_c | 0.980 | 0.990 | -0.010 | 0.048 | 100 | pass |
| 2 | r2_L4_f15_d10_s10 | a200 | F_c | 0.725 | 0.799 | -0.074 | 0.089 | 100 | pass |
| 2 | r2_L4_f15_d10_s10 | a220 | E_c | 1.000 | 0.990 | +0.010 | 0.020 | 100 | pass |
| 2 | r2_L4_f15_d10_s10 | a220 | F_c | 0.788 | 0.799 | -0.011 | 0.077 | 100 | pass |
| 2 | r2_L4_d15_s06 (rerun) | paired20 | E_c | 0.900 | 0.900 | +0.000 | 0.145 | 20 | pass |
| 2 | r2_L4_d15_s06 (rerun) | paired20 | F_c | 0.583 | 0.591 | -0.008 | 0.035 | 20 | pass |
| 2 | r2_L4_d15_s06 (rerun) | a075 | E_c | 0.790 | 0.810 | -0.020 | 0.137 | 100 | pass |
| 2 | r2_L4_d15_s06 (rerun) | a075 | F_c | 0.477 | 0.488 | -0.011 | 0.111 | 100 | pass |
| 2 | r2_L4_d15_s06 (rerun) | a100 | E_c | 0.830 | 0.810 | +0.020 | 0.131 | 100 | pass |
| 2 | r2_L4_d15_s06 (rerun) | a100 | F_c | 0.534 | 0.488 | +0.046 | 0.105 | 100 | pass |
| 2 | r2_L4_d15_s06 (rerun) | a150 | E_c | 0.970 | 0.810 | +0.160 | 0.090 | 100 | pass |
| 2 | r2_L4_d15_s06 (rerun) | a150 | F_c | 0.708 | 0.488 | +0.219 | 0.091 | 100 | pass |
| 2 | r2_L4_d15_s06 (rerun) | a200 | E_c | 0.980 | 0.990 | -0.010 | 0.048 | 100 | pass |
| 2 | r2_L4_d15_s06 (rerun) | a200 | F_c | 0.729 | 0.799 | -0.070 | 0.087 | 100 | pass |
| 2 | r2_L4_d15_s06 (rerun) | a220 | E_c | 1.000 | 0.990 | +0.010 | 0.020 | 100 | pass |
| 2 | r2_L4_d15_s06 (rerun) | a220 | F_c | 0.788 | 0.799 | -0.011 | 0.077 | 100 | pass |
| 2 | r2_L4_f15_d15_s10 (rerun) | paired20 | E_c | 0.900 | 0.900 | +0.000 | 0.145 | 20 | pass |
| 2 | r2_L4_f15_d15_s10 (rerun) | paired20 | F_c | 0.578 | 0.591 | -0.013 | 0.040 | 20 | pass |
| 2 | r2_L4_f15_d15_s10 (rerun) | a075 | E_c | 0.780 | 0.810 | -0.030 | 0.138 | 100 | pass |
| 2 | r2_L4_f15_d15_s10 (rerun) | a075 | F_c | 0.481 | 0.488 | -0.007 | 0.112 | 100 | pass |
| 2 | r2_L4_f15_d15_s10 (rerun) | a100 | E_c | 0.830 | 0.810 | +0.020 | 0.131 | 100 | pass |
| 2 | r2_L4_f15_d15_s10 (rerun) | a100 | F_c | 0.540 | 0.488 | +0.051 | 0.106 | 100 | pass |
| 2 | r2_L4_f15_d15_s10 (rerun) | a150 | E_c | 0.970 | 0.810 | +0.160 | 0.090 | 100 | pass |
| 2 | r2_L4_f15_d15_s10 (rerun) | a150 | F_c | 0.712 | 0.488 | +0.224 | 0.092 | 100 | pass |
| 2 | r2_L4_f15_d15_s10 (rerun) | a200 | E_c | 0.990 | 0.990 | +0.000 | 0.040 | 100 | pass |
| 2 | r2_L4_f15_d15_s10 (rerun) | a200 | F_c | 0.739 | 0.799 | -0.060 | 0.086 | 100 | pass |
| 2 | r2_L4_f15_d15_s10 (rerun) | a220 | E_c | 1.000 | 0.990 | +0.010 | 0.020 | 100 | pass |
| 2 | r2_L4_f15_d15_s10 (rerun) | a220 | F_c | 0.794 | 0.799 | -0.005 | 0.075 | 100 | pass |
| 2 | r2_L4_c01_d15 (rerun) | paired20 | E_c | 0.900 | 0.900 | +0.000 | 0.145 | 20 | pass |
| 2 | r2_L4_c01_d15 (rerun) | paired20 | F_c | 0.581 | 0.591 | -0.009 | 0.037 | 20 | pass |
| 2 | r2_L4_c01_d15 (rerun) | a075 | E_c | 0.800 | 0.810 | -0.010 | 0.135 | 100 | pass |
| 2 | r2_L4_c01_d15 (rerun) | a075 | F_c | 0.479 | 0.488 | -0.009 | 0.112 | 100 | pass |
| 2 | r2_L4_c01_d15 (rerun) | a100 | E_c | 0.840 | 0.810 | +0.030 | 0.129 | 100 | pass |
| 2 | r2_L4_c01_d15 (rerun) | a100 | F_c | 0.535 | 0.488 | +0.047 | 0.105 | 100 | pass |
| 2 | r2_L4_c01_d15 (rerun) | a150 | E_c | 0.970 | 0.810 | +0.160 | 0.090 | 100 | pass |
| 2 | r2_L4_c01_d15 (rerun) | a150 | F_c | 0.708 | 0.488 | +0.220 | 0.092 | 100 | pass |
| 2 | r2_L4_c01_d15 (rerun) | a200 | E_c | 0.990 | 0.990 | +0.000 | 0.040 | 100 | pass |
| 2 | r2_L4_c01_d15 (rerun) | a200 | F_c | 0.731 | 0.799 | -0.068 | 0.087 | 100 | pass |
| 2 | r2_L4_c01_d15 (rerun) | a220 | E_c | 1.000 | 0.990 | +0.010 | 0.020 | 100 | pass |
| 2 | r2_L4_c01_d15 (rerun) | a220 | F_c | 0.789 | 0.799 | -0.010 | 0.076 | 100 | pass |
| 2 | r2_L4_f15_d15 (rerun) | paired20 | E_c | 0.900 | 0.900 | +0.000 | 0.145 | 20 | pass |
| 2 | r2_L4_f15_d15 (rerun) | paired20 | F_c | 0.580 | 0.591 | -0.010 | 0.039 | 20 | pass |
| 2 | r2_L4_f15_d15 (rerun) | a075 | E_c | 0.780 | 0.810 | -0.030 | 0.138 | 100 | pass |
| 2 | r2_L4_f15_d15 (rerun) | a075 | F_c | 0.479 | 0.488 | -0.009 | 0.112 | 100 | pass |
| 2 | r2_L4_f15_d15 (rerun) | a100 | E_c | 0.830 | 0.810 | +0.020 | 0.131 | 100 | pass |
| 2 | r2_L4_f15_d15 (rerun) | a100 | F_c | 0.538 | 0.488 | +0.050 | 0.106 | 100 | pass |
| 2 | r2_L4_f15_d15 (rerun) | a150 | E_c | 0.970 | 0.810 | +0.160 | 0.090 | 100 | pass |
| 2 | r2_L4_f15_d15 (rerun) | a150 | F_c | 0.711 | 0.488 | +0.223 | 0.092 | 100 | pass |
| 2 | r2_L4_f15_d15 (rerun) | a200 | E_c | 0.980 | 0.990 | -0.010 | 0.048 | 100 | pass |
| 2 | r2_L4_f15_d15 (rerun) | a200 | F_c | 0.736 | 0.799 | -0.063 | 0.087 | 100 | pass |
| 2 | r2_L4_f15_d15 (rerun) | a220 | E_c | 1.000 | 0.990 | +0.010 | 0.020 | 100 | pass |
| 2 | r2_L4_f15_d15 (rerun) | a220 | F_c | 0.792 | 0.799 | -0.007 | 0.076 | 100 | pass |
| 2 | r2_L3_d15_s06 | paired20 | E_c | 0.850 | 0.900 | -0.050 | 0.100 | 20 | pass |
| 2 | r2_L3_d15_s06 | paired20 | F_c | 0.563 | 0.591 | -0.027 | 0.033 | 20 | pass |
| 2 | r2_L3_d15_s06 | a075 | E_c | 0.800 | 0.810 | -0.010 | 0.135 | 100 | pass |
| 2 | r2_L3_d15_s06 | a075 | F_c | 0.476 | 0.488 | -0.013 | 0.111 | 100 | pass |
| 2 | r2_L3_d15_s06 | a100 | E_c | 0.850 | 0.810 | +0.040 | 0.127 | 100 | pass |
| 2 | r2_L3_d15_s06 | a100 | F_c | 0.526 | 0.488 | +0.038 | 0.105 | 100 | pass |
| 2 | r2_L3_d15_s06 | a150 | E_c | 0.970 | 0.810 | +0.160 | 0.090 | 100 | pass |
| 2 | r2_L3_d15_s06 | a150 | F_c | 0.700 | 0.488 | +0.212 | 0.093 | 100 | pass |
| 2 | r2_L3_d15_s06 | a200 | E_c | 0.980 | 0.990 | -0.010 | 0.048 | 100 | pass |
| 2 | r2_L3_d15_s06 | a200 | F_c | 0.718 | 0.799 | -0.081 | 0.089 | 100 | pass |
| 2 | r2_L3_d15_s06 | a220 | E_c | 1.000 | 0.990 | +0.010 | 0.020 | 100 | pass |
| 2 | r2_L3_d15_s06 | a220 | F_c | 0.776 | 0.799 | -0.023 | 0.078 | 100 | pass |
| 2 | r2_L2_f15_d15 | paired20 | E_c | 0.800 | 0.900 | -0.100 | 0.138 | 20 | pass |
| 2 | r2_L2_f15_d15 | paired20 | F_c | 0.559 | 0.591 | -0.032 | 0.036 | 20 | pass |
| 2 | r2_L2_f15_d15 | a075 | E_c | 0.800 | 0.810 | -0.010 | 0.135 | 100 | pass |
| 2 | r2_L2_f15_d15 | a075 | F_c | 0.480 | 0.488 | -0.008 | 0.112 | 100 | pass |
| 2 | r2_L2_f15_d15 | a100 | E_c | 0.850 | 0.810 | +0.040 | 0.127 | 100 | pass |
| 2 | r2_L2_f15_d15 | a100 | F_c | 0.526 | 0.488 | +0.038 | 0.105 | 100 | pass |
| 2 | r2_L2_f15_d15 | a150 | E_c | 0.970 | 0.810 | +0.160 | 0.090 | 100 | pass |
| 2 | r2_L2_f15_d15 | a150 | F_c | 0.689 | 0.488 | +0.201 | 0.094 | 100 | pass |
| 2 | r2_L2_f15_d15 | a200 | E_c | 0.980 | 0.990 | -0.010 | 0.048 | 100 | pass |
| 2 | r2_L2_f15_d15 | a200 | F_c | 0.717 | 0.799 | -0.082 | 0.090 | 100 | pass |
| 2 | r2_L2_f15_d15 | a220 | E_c | 0.990 | 0.990 | +0.000 | 0.040 | 100 | pass |
| 2 | r2_L2_f15_d15 | a220 | F_c | 0.782 | 0.799 | -0.017 | 0.078 | 100 | pass |

| round | candidate | C2: E_c rise a100 -> a220 (ours) | Real | limit | gate |
|---|---|---|---|---|---|
| 1 | s55_L2_a | 0.160 | 0.180 | within 0.1 | pass |
| 1 | s55_L2_b | 0.110 | 0.180 | within 0.1 | pass |
| 1 | s55_L4_a | 0.170 | 0.180 | within 0.1 | pass |
| 1 | s55_L4_b | 0.130 | 0.180 | within 0.1 | pass |
| 1 | s33_L2_a | 0.150 | 0.180 | within 0.1 | pass |
| 1 | s33_L2_b | 0.150 | 0.180 | within 0.1 | pass |
| 1 | s33_L4_a | 0.150 | 0.180 | within 0.1 | pass |
| 1 | s33_L4_b | 0.150 | 0.180 | within 0.1 | pass |
| 2 | r2_L4_d10_s06 | 0.160 | 0.180 | within 0.1 | pass |
| 2 | r2_L4_f15_d10_s10 | 0.150 | 0.180 | within 0.1 | pass |
| 2 | r2_L4_d15_s06 (rerun) | 0.170 | 0.180 | within 0.1 | pass |
| 2 | r2_L4_f15_d15_s10 (rerun) | 0.170 | 0.180 | within 0.1 | pass |
| 2 | r2_L4_c01_d15 (rerun) | 0.160 | 0.180 | within 0.1 | pass |
| 2 | r2_L4_f15_d15 (rerun) | 0.170 | 0.180 | within 0.1 | pass |
| 2 | r2_L3_d15_s06 | 0.150 | 0.180 | within 0.1 | pass |
| 2 | r2_L2_f15_d15 | 0.140 | 0.180 | within 0.1 | pass |

## Area ratios: ours / Real (median over episodes)

| round | candidate | pairs | quantity | ours | Real | ratio | band | gate |
|---|---|---|---|---|---|---|---|---|
| 1 | s33_L4_a | 20 | A_px_f0_1x | 5042.0 | 4719.0 | 1.068 | 0.9-1.1 | pass |
| 1 | s33_L4_a | 20 | A_px_f0_2.2x | 10902.0 | 10158.0 | 1.073 | 0.9-1.1 | pass |
| 1 | s33_L4_a | 20 | A_ext_f0_1x | 5123.0 | 4861.0 | 1.054 | 0.8-1.25 | pass |
| 1 | s33_L4_a | 20 | A_ext_f63_1x | 5832.0 | 5811.0 | 1.004 | 0.8-1.25 | pass |
| 2 | r2_L4_d10_s06 | 20 | A_px_f0_1x | 4919.0 | 4719.0 | 1.042 | 0.9-1.1 | pass |
| 2 | r2_L4_d10_s06 | 20 | A_px_f0_2.2x | 10699.0 | 10158.0 | 1.053 | 0.9-1.1 | pass |
| 2 | r2_L4_d10_s06 | 20 | A_ext_f0_1x | 4952.5 | 4861.0 | 1.019 | 0.8-1.25 | pass |
| 2 | r2_L4_d10_s06 | 20 | A_ext_f63_1x | 5629.5 | 5811.0 | 0.969 | 0.8-1.25 | pass |
| 2 | r2_L4_f15_d10_s10 | 20 | A_px_f0_1x | 4899.5 | 4719.0 | 1.038 | 0.9-1.1 | pass |
| 2 | r2_L4_f15_d10_s10 | 20 | A_px_f0_2.2x | 10684.0 | 10158.0 | 1.052 | 0.9-1.1 | pass |
| 2 | r2_L4_f15_d10_s10 | 20 | A_ext_f0_1x | 4937.5 | 4861.0 | 1.016 | 0.8-1.25 | pass |
| 2 | r2_L4_f15_d10_s10 | 20 | A_ext_f63_1x | 5588.5 | 5811.0 | 0.962 | 0.8-1.25 | pass |
| 2 | r2_L4_d15_s06 (rerun) | 20 | A_px_f0_1x | 4863.5 | 4719.0 | 1.031 | 0.9-1.1 | pass |
| 2 | r2_L4_d15_s06 (rerun) | 20 | A_px_f0_2.2x | 10655.0 | 10158.0 | 1.049 | 0.9-1.1 | pass |
| 2 | r2_L4_d15_s06 (rerun) | 20 | A_ext_f0_1x | 4872.5 | 4861.0 | 1.002 | 0.8-1.25 | pass |
| 2 | r2_L4_d15_s06 (rerun) | 20 | A_ext_f63_1x | 5556.5 | 5811.0 | 0.956 | 0.8-1.25 | pass |
| 2 | r2_L4_f15_d15_s10 (rerun) | 20 | A_px_f0_1x | 4852.0 | 4719.0 | 1.028 | 0.9-1.1 | pass |
| 2 | r2_L4_f15_d15_s10 (rerun) | 20 | A_px_f0_2.2x | 10632.0 | 10158.0 | 1.047 | 0.9-1.1 | pass |
| 2 | r2_L4_f15_d15_s10 (rerun) | 20 | A_ext_f0_1x | 4863.5 | 4861.0 | 1.001 | 0.8-1.25 | pass |
| 2 | r2_L4_f15_d15_s10 (rerun) | 20 | A_ext_f63_1x | 5492.0 | 5811.0 | 0.945 | 0.8-1.25 | pass |
| 2 | r2_L4_c01_d15 (rerun) | 20 | A_px_f0_1x | 4845.5 | 4719.0 | 1.027 | 0.9-1.1 | pass |
| 2 | r2_L4_c01_d15 (rerun) | 20 | A_px_f0_2.2x | 10628.0 | 10158.0 | 1.046 | 0.9-1.1 | pass |
| 2 | r2_L4_c01_d15 (rerun) | 20 | A_ext_f0_1x | 4858.0 | 4861.0 | 0.999 | 0.8-1.25 | pass |
| 2 | r2_L4_c01_d15 (rerun) | 20 | A_ext_f63_1x | 5546.0 | 5811.0 | 0.954 | 0.8-1.25 | pass |
| 2 | r2_L4_f15_d15 (rerun) | 20 | A_px_f0_1x | 4851.5 | 4719.0 | 1.028 | 0.9-1.1 | pass |
| 2 | r2_L4_f15_d15 (rerun) | 20 | A_px_f0_2.2x | 10631.0 | 10158.0 | 1.047 | 0.9-1.1 | pass |
| 2 | r2_L4_f15_d15 (rerun) | 20 | A_ext_f0_1x | 4862.5 | 4861.0 | 1.000 | 0.8-1.25 | pass |
| 2 | r2_L4_f15_d15 (rerun) | 20 | A_ext_f63_1x | 5499.5 | 5811.0 | 0.946 | 0.8-1.25 | pass |
| 2 | r2_L3_d15_s06 | 20 | A_px_f0_1x | 4771.0 | 4719.0 | 1.011 | 0.9-1.1 | pass |
| 2 | r2_L3_d15_s06 | 20 | A_px_f0_2.2x | 10392.0 | 10158.0 | 1.023 | 0.9-1.1 | pass |
| 2 | r2_L3_d15_s06 | 20 | A_ext_f0_1x | 4780.5 | 4861.0 | 0.983 | 0.8-1.25 | pass |
| 2 | r2_L3_d15_s06 | 20 | A_ext_f63_1x | 5273.5 | 5811.0 | 0.908 | 0.8-1.25 | pass |
| 2 | r2_L2_f15_d15 | 20 | A_px_f0_1x | 4940.0 | 4719.0 | 1.047 | 0.9-1.1 | pass |
| 2 | r2_L2_f15_d15 | 20 | A_px_f0_2.2x | 10852.5 | 10158.0 | 1.068 | 0.9-1.1 | pass |
| 2 | r2_L2_f15_d15 | 20 | A_ext_f0_1x | 4949.5 | 4861.0 | 1.018 | 0.8-1.25 | pass |
| 2 | r2_L2_f15_d15 | 20 | A_ext_f63_1x | 4825.0 | 5811.0 | 0.830 | 0.8-1.25 | pass |

## Texture (design 38.2, narrative, no gate)

frame 0 모래 안쪽의 3 x 3 high-pass 밝기 표준편차의 중앙값

| round | candidate | ours | n (frame) | Real (calib20) | n (frame) |
|---|---|---|---|---|---|
| 1 | s55_L2_a | 12.89 | 3 | 8.04 | 20 |
| 1 | s55_L2_b | 19.89 | 3 | 8.04 | 20 |
| 1 | s55_L4_a | 21.67 | 3 | 8.04 | 20 |
| 1 | s55_L4_b | 20.37 | 3 | 8.04 | 20 |
| 1 | s33_L2_a | 10.93 | 3 | 8.04 | 20 |
| 1 | s33_L2_b | 15.20 | 3 | 8.04 | 20 |
| 1 | s33_L4_a | 20.25 | 3 | 8.04 | 20 |
| 1 | s33_L4_b | 19.37 | 3 | 8.04 | 20 |
| 2 | r2_L4_d10_s06 | 19.62 | 3 | 8.04 | 20 |
| 2 | r2_L4_f15_d10_s10 | 19.04 | 3 | 8.04 | 20 |
| 2 | r2_L4_d15_s06 (first run) | 9.55 | 3 | 8.04 | 20 |
| 2 | r2_L4_d15_s06 (rerun) | 9.92 | 3 | 8.04 | 20 |
| 2 | r2_L4_f15_d15_s10 (first run) | 10.40 | 3 | 8.04 | 20 |
| 2 | r2_L4_f15_d15_s10 (rerun) | 11.17 | 3 | 8.04 | 20 |
| 2 | r2_L4_c01_d15 (first run) | 9.41 | 3 | 8.04 | 20 |
| 2 | r2_L4_c01_d15 (rerun) | 10.64 | 3 | 8.04 | 20 |
| 2 | r2_L4_f15_d15 (first run) | 9.83 | 3 | 8.04 | 20 |
| 2 | r2_L4_f15_d15 (rerun) | 10.37 | 3 | 8.04 | 20 |
| 2 | r2_L3_d15_s06 | 11.63 | 3 | 8.04 | 20 |
| 2 | r2_L2_f15_d15 | 3.12 | 3 | 8.04 | 20 |

## Sources (sha256)

- `results/lab/analysis/sand_acwm_match/vlook_acwm_analyst_r2_L2_f15_d15.md` 3278d59b19bb0f66a39985f5ce988d7af55322c7d7f1c28f8a2ce50d8a2b2bcc
- `results/lab/analysis/sand_acwm_match/vlook_acwm_analyst_r2_L3_d15_s06.md` 67157c6ba09ac0d47893390a38cc5e8ab20b290f5d0effe7912677be03082019
- `results/lab/analysis/sand_acwm_match/vlook_acwm_analyst_r2_L4_c01_d15_v7s.md` 05104db7ed8e7b1aca9ba32bd023e3b7971aeca751e3ed2427116fd0aaceeb78
- `results/lab/analysis/sand_acwm_match/vlook_acwm_analyst_r2_L4_d10_s06.md` 15e97dd643d7254c3e78c51803bee4633415e0c572d3441894c82e9311076f1a
- `results/lab/analysis/sand_acwm_match/vlook_acwm_analyst_r2_L4_d15_s06_v7s.md` 77a6e1a1c11d82781734f25ee8ea8421a443dbb91c2d51e0666bfc575b4e91ce
- `results/lab/analysis/sand_acwm_match/vlook_acwm_analyst_r2_L4_f15_d10_s10.md` 23ec5d4c3ce2837fbc3cf7aed18cb92e4c986167bf1900dde2350815d114231b
- `results/lab/analysis/sand_acwm_match/vlook_acwm_analyst_r2_L4_f15_d15_s10.md` 7d211aa65e53b7152ef423621b20ed468048834732e72ebaae2e9f83f83b85a1
- `results/lab/analysis/sand_acwm_match/vlook_acwm_analyst_r2_L4_f15_d15_v7s.md` 181f3938f0eb52e80692e2ef2df8bc84195151084fb835bca24021c313a46f44
- `results/lab/analysis/sand_acwm_match/vlook_acwm_analyst_s33_L4_a.md` 8c077d22b227906cb1361420160d8f4fa24714b9134050c65ca56d81256886fc
- `results/lab/shared/engineer/vlook_lock_sand_acwm_v10_r2_L2_f15_d15_engineer.md` 69221e2451812801e36269bc82d8ac48820e37e4963a84972f0f1fa0af0d7429
- `results/lab/shared/engineer/vlook_lock_sand_acwm_v10_r2_L3_d15_s06_engineer.md` 733ff836d5cc5583f1f1a86d391d7b7eab6364086adc0b693f29e5a320d6354c
- `results/lab/shared/engineer/vlook_lock_sand_acwm_v10_r2_L4_c01_d15_v7s_engineer.md` 4f748743f410888d377d0a5dbeef8952d6157bb0f3cfed621bf3306d14eed0b5
- `results/lab/shared/engineer/vlook_lock_sand_acwm_v10_r2_L4_d10_s06_engineer.md` 619f7d4e8ce2bbda6d9e0ed57dfcfa7aa6a1566bc074eb2991d2c7ae73a396ea
- `results/lab/shared/engineer/vlook_lock_sand_acwm_v10_r2_L4_d15_s06_v7s_engineer.md` 7298ba957868de0aa5447aa186d9d3568e92bbebc6447c87bb827d2c65c2187d
- `results/lab/shared/engineer/vlook_lock_sand_acwm_v10_r2_L4_f15_d10_s10_engineer.md` 66a810c81293c0d04c94a5a890656fc28cab5f4b2bae8466320f1b148c34b48d
- `results/lab/shared/engineer/vlook_lock_sand_acwm_v10_r2_L4_f15_d15_s10_v7s_engineer.md` 059b9d808d1ddafd56a09b348fbb42a53d911c13bd4bd753c6e77624bfa8e719
- `results/lab/shared/engineer/vlook_lock_sand_acwm_v10_r2_L4_f15_d15_v7s_engineer.md` e9bbdeb2d15e527b2d16ef8d0107b1742c47bdb05889541d5a25347ef62e3b6a
- `results/lab/shared/engineer/vlook_lock_sand_acwm_v10_s33_L4_a_engineer.md` 1422266eaf4597853d44acccbe3f97832efcac2712773c0272fa3833322d29c6
- `runs/sand_sim/acwm_match/gate_copies/host1/scenes_v10_v6/s55_L4_b_surface/STOP_colors` 0de915a9b5e3bca4bfaf90e25a641fab3585a65597888b011769571be639e97e
- `runs/sand_sim/acwm_match/gate_copies/host1/scenes_v10_v6/s55_L4_b_surface/card.json` 288fe506e5b383657bc2e4b3d4ca5b3342a75c450a71d675ec0bec689d56f55b
- `runs/sand_sim/acwm_match/gate_copies/host1/scenes_v10_v6/s55_L4_b_surface/colors_cfg.json` 7051d8fa775b216fb83583c96ffb66f63a2ff1dbc5de65fa70dbef1c4c0d1ca3
- `runs/sand_sim/acwm_match/gate_copies/host1/scenes_v10_v7/r2_L4_f15_d10_s10/SCENE_DONE` 728d00d939c157d6b8f7b77c73b3e597bf093c449ea9a6064828a5df94c76019
- `runs/sand_sim/acwm_match/gate_copies/host1/scenes_v10_v7/r2_L4_f15_d10_s10/card.json` c2cf47a70cbcc6e5b46d05759a7f33ff8ba6d6b2a1637512cec08a1580ef2870
- `runs/sand_sim/acwm_match/gate_copies/host1/scenes_v10_v7/r2_L4_f15_d10_s10/colors_cfg.json` 52c20ffcdb7ceb345db0ab632b6de59564c3d3d30e07d0521d79f34edb4707f7
- `runs/sand_sim/acwm_match/gate_copies/host1/scenes_v10_v7/r2_L4_f15_d10_s10/contactgate/contact_gate.json` dd64d67a29032604ac550b2f03b42fc197e64dc4e1eb1d4805e495a602f4749b
- `runs/sand_sim/acwm_match/gate_copies/host1/scenes_v10_v7/r2_L4_f15_d10_s10/sheet/areas/areas.json` 8c17f73178d6ed894c76b08761cfb47558210d3cc7d3203d411cea00e01f1de7
- `runs/sand_sim/acwm_match/gate_copies/host1/scenes_v10_v7/r2_L4_f15_d10_s10/smoke/checks.json` be256b4e97c24d572827a3de2cf840c9a08233e7c3ce1e3ff7ac6bbc3bc49a97
- `runs/sand_sim/acwm_match/gate_copies/host1/scenes_v10_v7/r2_L4_f15_d10_s10/texture/texture.json` 63da79fdeb2a377e2aa71d35ffcc8f2ca084d3aba49d0c7f52875c233fa65d06
- `runs/sand_sim/acwm_match/gate_copies/host1/scenes_v10_v7/r2_L4_f15_d10_s10/time.json` 565c5db40de34dc0fc47b24b6a64a740f74f8a0cce4d2b118b5d654842d96823
- `runs/sand_sim/acwm_match/gate_copies/host1/scenes_v10_v7/r2_L4_f15_d10_s10/vcam/v_cam.json` 5977ef838f394a4b536e6be55eb749b6716e4fa1191040fccffb267e8d4800cb
- `runs/sand_sim/acwm_match/gate_copies/host2/scenes_v10_v6/s33_L2_a/STOP_contact` 964111c65cd7730834e8efad5220a3b955bc9d59a376a3803119c029f1a2bfff
- `runs/sand_sim/acwm_match/gate_copies/host2/scenes_v10_v6/s33_L2_a/card.json` 697b934119fa05471af6e302c63052c27f75c03bb9a08361b5426cee8412938c
- `runs/sand_sim/acwm_match/gate_copies/host2/scenes_v10_v6/s33_L2_a/colors_cfg.json` e4efebb27177fb690a14ecfb6b1f0ca19cef1a9a50f0197521f03dfcbf0aebeb
- `runs/sand_sim/acwm_match/gate_copies/host2/scenes_v10_v6/s33_L2_a/contactgate/contact_gate.json` dc3adf515fc9e5bba9af79a286a080220999cd5ffd02390c633abe24b38b2157
- `runs/sand_sim/acwm_match/gate_copies/host2/scenes_v10_v6/s33_L2_a/smoke/checks.json` 81982b350ca7cfd513d5d168067f3927130f42665546107e8abd6e094ac76380
- `runs/sand_sim/acwm_match/gate_copies/host2/scenes_v10_v6/s33_L2_a/texture/texture.json` 13afab1efe95a0ca8a1e5d7a3a2d53c33c88450df16f7f7a441cce96cf09b9e8
- `runs/sand_sim/acwm_match/gate_copies/host2/scenes_v10_v6/s33_L2_a/time.json` ddc651578406a363e0b832c847751888b3567badeb68b219724bb4b98928a5f8
- `runs/sand_sim/acwm_match/gate_copies/host2/scenes_v10_v6/s33_L2_a/vcam/v_cam.json` a1b3daf83238b412eca3e0ea4427c4c95cbdcf90a2811940409f907616fd0c1e
- `runs/sand_sim/acwm_match/gate_copies/host2/scenes_v10_v7/r2_L4_f15_d15_s10/STOP_smoke` 8eb0ec8de5e66cb04451d307356f217772451336ee7e23a0ae996014abd7f9f8
- `runs/sand_sim/acwm_match/gate_copies/host2/scenes_v10_v7/r2_L4_f15_d15_s10/card.json` 77f36ce7dc9e5cac40d2dc7812875e3cc1ecdd78e8e09805348d925162b6371d
- `runs/sand_sim/acwm_match/gate_copies/host2/scenes_v10_v7/r2_L4_f15_d15_s10/colors_cfg.json` 21c39fa148c32e9633efe6b2adf1594be564c57822deb85219c59c3d69e5e9a6
- `runs/sand_sim/acwm_match/gate_copies/host2/scenes_v10_v7/r2_L4_f15_d15_s10/smoke/checks.json` 9d0a82634ffa370b727d537af4377eda3edeec0bb1c379a896c4cca6a826cb18
- `runs/sand_sim/acwm_match/gate_copies/host2/scenes_v10_v7/r2_L4_f15_d15_s10/texture/texture.json` b861b3bbdb775f6bec070e1071b2e99be76dadef30bb4fc53df64dfe4eb7c710
- `runs/sand_sim/acwm_match/gate_copies/host2/scenes_v10_v7/r2_L4_f15_d15_s10/time.json` 32f6fbdeb16036b0c9b6ef1060ce1aa7332ff7ce80141fe2f9c33d47c0f009a4
- `runs/sand_sim/acwm_match/gate_copies/host2/scenes_v10_v7/r2_L4_f15_d15_s10/vcam/v_cam.json` 5977ef838f394a4b536e6be55eb749b6716e4fa1191040fccffb267e8d4800cb
- `runs/sand_sim/acwm_match/gate_copies/host2/scenes_v10_v7s/r2_L4_d15_s06/SCENE_DONE` 7098912483e51cbf4267c4301dd487feef9c800aae0f20cfb34ed4134dc2bd83
- `runs/sand_sim/acwm_match/gate_copies/host2/scenes_v10_v7s/r2_L4_d15_s06/card.json` 16eba8547b1aeff3bde0af2778da909c6d2433066aee8be86edbbb87fc365fce
- `runs/sand_sim/acwm_match/gate_copies/host2/scenes_v10_v7s/r2_L4_d15_s06/colors_cfg.json` 2dfe0f67694af75741ec68f5310960e86039d9a2e689687b97242f5fbae46d5d
- `runs/sand_sim/acwm_match/gate_copies/host2/scenes_v10_v7s/r2_L4_d15_s06/contactgate/contact_gate.json` c5c138f53f0ade447fe6a7d0892277ca229c867e76305275e78d3a4e8ea0ae2c
- `runs/sand_sim/acwm_match/gate_copies/host2/scenes_v10_v7s/r2_L4_d15_s06/sheet/areas/areas.json` e9c16130bd05a3b6883498864cf86f74062317926584b258c9537ee4532f2787
- `runs/sand_sim/acwm_match/gate_copies/host2/scenes_v10_v7s/r2_L4_d15_s06/smoke/checks.json` eb2e7b2d30a00cbbb9c8935d1776be0b68fcb133e4c48eed2c80e46fdd248ce1
- `runs/sand_sim/acwm_match/gate_copies/host2/scenes_v10_v7s/r2_L4_d15_s06/texture/texture.json` 3f89cee062e9b37edd7b6ea3fb4d66406b10d32ca397f418a56697b00bd6ef81
- `runs/sand_sim/acwm_match/gate_copies/host2/scenes_v10_v7s/r2_L4_d15_s06/time.json` dd17bb27564d9d16098f10566cec5cc0dccf26152981e5fbe09b81cda807e310
- `runs/sand_sim/acwm_match/gate_copies/host2/scenes_v10_v7s/r2_L4_d15_s06/vcam/v_cam.json` 5977ef838f394a4b536e6be55eb749b6716e4fa1191040fccffb267e8d4800cb
- `runs/sand_sim/acwm_match/gate_copies/host4/scenes_v10_v6/s33_L2_b/STOP_contact` 6c5b568b3505c3e4bd6e3bd3037d05078120bc700e7ee25f232e3443741b6496
- `runs/sand_sim/acwm_match/gate_copies/host4/scenes_v10_v6/s33_L2_b/card.json` 9fc93ca762f6a247202a4f061f34e1d4d956c4e2f6cb625b9096dd14ea0cda8d
- `runs/sand_sim/acwm_match/gate_copies/host4/scenes_v10_v6/s33_L2_b/colors_cfg.json` 135737f5ffbd859830644a5fb56f69501aca5dfc3370aa47c1fbd6966c067b65
- `runs/sand_sim/acwm_match/gate_copies/host4/scenes_v10_v6/s33_L2_b/contactgate/contact_gate.json` d85fdf108b67dedc05252018afd00c891fc8d2d7bc43efbc52942a2d66339e16
- `runs/sand_sim/acwm_match/gate_copies/host4/scenes_v10_v6/s33_L2_b/smoke/checks.json` 500bb537b43410a5cf678151ab7891fa2bb4019beb9d4c64696bb56ab678427a
- `runs/sand_sim/acwm_match/gate_copies/host4/scenes_v10_v6/s33_L2_b/texture/texture.json` ad2eb3dbd8a8cb58eb56473b469f4492168dd567ab78844a39ab95428ce1a1d7
- `runs/sand_sim/acwm_match/gate_copies/host4/scenes_v10_v6/s33_L2_b/time.json` f43a3ae7627b8b262116fc2d0c08e0f58439fd169bd018c7c8916773157d6579
- `runs/sand_sim/acwm_match/gate_copies/host4/scenes_v10_v6/s33_L2_b/vcam/v_cam.json` 28723e5cbd1c397377dce004482a56b8fd19b342fd9c06fc467b61e32948ec94
- `runs/sand_sim/acwm_match/gate_copies/host4/scenes_v10_v7/r2_L4_c01_d15/STOP_smoke` 14de351afe6e130f844698b5f5db3eb5b7508d532095130f207278cc1e8eb1e9
- `runs/sand_sim/acwm_match/gate_copies/host4/scenes_v10_v7/r2_L4_c01_d15/card.json` 331bfc5e2a5b3e5dda889a619efa0bdd674228fefec24895419c6a98adf33bcf
- `runs/sand_sim/acwm_match/gate_copies/host4/scenes_v10_v7/r2_L4_c01_d15/colors_cfg.json` 10920d7bac6296e00373ef4a81bb57208631687700a506eff66487c0b21808fa
- `runs/sand_sim/acwm_match/gate_copies/host4/scenes_v10_v7/r2_L4_c01_d15/smoke/checks.json` 06a86861ce656644f62c734224fa88ab12089a8dad4c6c5eb2812b470505fadd
- `runs/sand_sim/acwm_match/gate_copies/host4/scenes_v10_v7/r2_L4_c01_d15/texture/texture.json` 6cae4bf18f6d205f01f0c4bb6e074004042c7f872ea02d5da51f8f0f57a2db4d
- `runs/sand_sim/acwm_match/gate_copies/host4/scenes_v10_v7/r2_L4_c01_d15/time.json` 32f6fbdeb16036b0c9b6ef1060ce1aa7332ff7ce80141fe2f9c33d47c0f009a4
- `runs/sand_sim/acwm_match/gate_copies/host4/scenes_v10_v7/r2_L4_c01_d15/vcam/v_cam.json` 5977ef838f394a4b536e6be55eb749b6716e4fa1191040fccffb267e8d4800cb
- `runs/sand_sim/acwm_match/gate_copies/host4/scenes_v10_v7s/r2_L4_c01_d15/SCENE_DONE` 8943cc4fb941c4074b42d28801fbbc014d3badb0f0b3ab30e733eee34f3eb2f5
- `runs/sand_sim/acwm_match/gate_copies/host4/scenes_v10_v7s/r2_L4_c01_d15/card.json` 5d171631db26d2e13d26d7cedae2a02da6e6370f8a1b5f445e3172d402583501
- `runs/sand_sim/acwm_match/gate_copies/host4/scenes_v10_v7s/r2_L4_c01_d15/colors_cfg.json` 10920d7bac6296e00373ef4a81bb57208631687700a506eff66487c0b21808fa
- `runs/sand_sim/acwm_match/gate_copies/host4/scenes_v10_v7s/r2_L4_c01_d15/contactgate/contact_gate.json` ea9fa99cf2ba7507f42686f79a574ee1b9168feba3d307b90330ebffafab3ebf
- `runs/sand_sim/acwm_match/gate_copies/host4/scenes_v10_v7s/r2_L4_c01_d15/sheet/areas/areas.json` 2818a9f39e0b9440dca63122cbae16843964e76dc8167f498c16e2ca4718fbad
- `runs/sand_sim/acwm_match/gate_copies/host4/scenes_v10_v7s/r2_L4_c01_d15/smoke/checks.json` 53bee7ab9cfe92d54936862cfdbf5c3a68f6fb37c93f458e188ee746e48196d3
- `runs/sand_sim/acwm_match/gate_copies/host4/scenes_v10_v7s/r2_L4_c01_d15/texture/texture.json` d67455efa12e265f52ced45195c5f70027e46d9e395c52ff2e6ef142d824ec75
- `runs/sand_sim/acwm_match/gate_copies/host4/scenes_v10_v7s/r2_L4_c01_d15/time.json` 9211c5418be6fda77059311f6da54cae8d03d45f202080b233f3f08a8d27d972
- `runs/sand_sim/acwm_match/gate_copies/host4/scenes_v10_v7s/r2_L4_c01_d15/vcam/v_cam.json` 5977ef838f394a4b536e6be55eb749b6716e4fa1191040fccffb267e8d4800cb
- `runs/sand_sim/acwm_match/gate_copies/host5/scenes_v10_v6/s55_L4_b/STOP_contact` 53ea022b42582a5eef30423f89a0bdebfacc673f548f62febd7a61602bcd15bc
- `runs/sand_sim/acwm_match/gate_copies/host5/scenes_v10_v6/s55_L4_b/card.json` 11e791190b096f9c85cd5757ff8caca824e7f081d3b3c29bdfc8e0e93d92d55f
- `runs/sand_sim/acwm_match/gate_copies/host5/scenes_v10_v6/s55_L4_b/colors_cfg.json` 87e00d57ccef0e566660b8b8f6d672c2cd69f4da1f2512644a556c739362a5d3
- `runs/sand_sim/acwm_match/gate_copies/host5/scenes_v10_v6/s55_L4_b/contactgate/contact_gate.json` f9a5f6a9f092b5bea24e56a429de9fcdd476fd40334a59ca035fe9838b3372b5
- `runs/sand_sim/acwm_match/gate_copies/host5/scenes_v10_v6/s55_L4_b/smoke/checks.json` 301b80903c6e5a251ead15e312c966faeb5a9b156034c184971c3e73410b5953
- `runs/sand_sim/acwm_match/gate_copies/host5/scenes_v10_v6/s55_L4_b/texture/texture.json` bc40c0ff1b4c24fd36df5877e5862adbfb61b00a9bcf689a1fc440122dfec272
- `runs/sand_sim/acwm_match/gate_copies/host5/scenes_v10_v6/s55_L4_b/time.json` f43a3ae7627b8b262116fc2d0c08e0f58439fd169bd018c7c8916773157d6579
- `runs/sand_sim/acwm_match/gate_copies/host5/scenes_v10_v6/s55_L4_b/vcam/v_cam.json` e96ff22d8fcfaa1fb16ac6bcf294cbe7aff5fcb7df6972755b5fdbb0c7e7aad8
- `runs/sand_sim/acwm_match/gate_copies/host5/scenes_v10_v7/r2_L4_f15_d15/STOP_smoke` d77dbe4a6a37f4bc22332ef4049007d0e83fdb9e51fce47296748affeac7f56b
- `runs/sand_sim/acwm_match/gate_copies/host5/scenes_v10_v7/r2_L4_f15_d15/card.json` 25f143effb0a623ca60e7415a5165cad2a4d97db37ef6d0309ff4746bdccaf39
- `runs/sand_sim/acwm_match/gate_copies/host5/scenes_v10_v7/r2_L4_f15_d15/colors_cfg.json` cdb3ee94edbf43169009d2339d58aabe1e589f6fe03c314ca595dde2242dfe10
- `runs/sand_sim/acwm_match/gate_copies/host5/scenes_v10_v7/r2_L4_f15_d15/smoke/checks.json` c93a3e73bfc6e70cbbf458c0ee4cd2fad2a3d4021e9ff04fa94562c7ecb12fe4
- `runs/sand_sim/acwm_match/gate_copies/host5/scenes_v10_v7/r2_L4_f15_d15/texture/texture.json` bbfd1fcdf6cf3726d8d35056aece033fd98626fc92f511a9adc021ec7fe1a4f7
- `runs/sand_sim/acwm_match/gate_copies/host5/scenes_v10_v7/r2_L4_f15_d15/time.json` 621b7d0facbf55252cf280a6232b42cca9b0ce8688b084daa7ebe72cb96e25f0
- `runs/sand_sim/acwm_match/gate_copies/host5/scenes_v10_v7/r2_L4_f15_d15/vcam/v_cam.json` 5977ef838f394a4b536e6be55eb749b6716e4fa1191040fccffb267e8d4800cb
- `runs/sand_sim/acwm_match/gate_copies/host5/scenes_v10_v7s/r2_L4_f15_d15/SCENE_DONE` b8769d66146144abd62af10bbc434e54f7bdac582a2ea4a7487ef855ba4d2039
- `runs/sand_sim/acwm_match/gate_copies/host5/scenes_v10_v7s/r2_L4_f15_d15/card.json` 5d8c5cae0d2ccc33abae73edc3e80d1db509d74c4ecbcc1a8e67f89291a383f0
- `runs/sand_sim/acwm_match/gate_copies/host5/scenes_v10_v7s/r2_L4_f15_d15/colors_cfg.json` cdb3ee94edbf43169009d2339d58aabe1e589f6fe03c314ca595dde2242dfe10
- `runs/sand_sim/acwm_match/gate_copies/host5/scenes_v10_v7s/r2_L4_f15_d15/contactgate/contact_gate.json` 1293572be362cc136c623aa3f311ca89b6de34992d7822af1ab999d6999b0470
- `runs/sand_sim/acwm_match/gate_copies/host5/scenes_v10_v7s/r2_L4_f15_d15/sheet/areas/areas.json` 96f00109df7d86310051c4dc57b6e523bf6bcc1020bfc8d6892c15f91b97bd5a
- `runs/sand_sim/acwm_match/gate_copies/host5/scenes_v10_v7s/r2_L4_f15_d15/smoke/checks.json` a088ad259780991bd4921b684cfbb93282e64420b8b1a23b594071207b511a44
- `runs/sand_sim/acwm_match/gate_copies/host5/scenes_v10_v7s/r2_L4_f15_d15/texture/texture.json` 91c4de19f8639e65358a474ad8dd8b8b6c80f71076e71e586bccf16a340c5219
- `runs/sand_sim/acwm_match/gate_copies/host5/scenes_v10_v7s/r2_L4_f15_d15/time.json` dd17bb27564d9d16098f10566cec5cc0dccf26152981e5fbe09b81cda807e310
- `runs/sand_sim/acwm_match/gate_copies/host5/scenes_v10_v7s/r2_L4_f15_d15/vcam/v_cam.json` 5977ef838f394a4b536e6be55eb749b6716e4fa1191040fccffb267e8d4800cb
- `runs/sand_sim/acwm_match/scenes_v10/s55_L2_a/STOP_contact` ac624880fcaa871ca7a44b8f910f6a242acde7b796021320b0205e6f6960cb6a
- `runs/sand_sim/acwm_match/scenes_v10/s55_L2_a/colors_cfg.json` 780c58ec8d77ccb71b6abded4b9b6e49795a24c5abccc72122d126a55f6c96dd
- `runs/sand_sim/acwm_match/scenes_v10/s55_L2_a/contactgate/contact_gate.json` 0be90654fac287a742aed395dad656de748f71ef613888b7aa7435d7bebb5180
- `runs/sand_sim/acwm_match/scenes_v10/s55_L2_a/smoke/checks.json` b0c1023e9c53b576ada9e9d5dc9bf07673f4ce602882a8a66e9e63046ba9efd9
- `runs/sand_sim/acwm_match/scenes_v10/s55_L2_a/texture/texture.json` 3ae9e54e7f0bf6e49ac354d756304a6624b9086fdb520ef1f9221e5dc2d4415d
- `runs/sand_sim/acwm_match/scenes_v10/s55_L2_a/time.json` 523f7cff400bd47fee39235fcf7e13164c3b51b96d0c56e8f1e276f91dbef0e6
- `runs/sand_sim/acwm_match/scenes_v10/s55_L2_a/vcam/v_cam.json` 115571942ad046c623da5894f6f22a032bb2caa878457e2dd798388392ee1579
- `runs/sand_sim/acwm_match/scenes_v10/s55_L2_b/STOP_contact` 991ef77062a0be8a84c1dfd40db42abf39fa579c8a87dda51e6a525c1a7c7fd0
- `runs/sand_sim/acwm_match/scenes_v10/s55_L2_b/colors_cfg.json` e880c647542484150d7ddc80ac7305e6af5b28db1a421e392d1c12fbd9d6fc6b
- `runs/sand_sim/acwm_match/scenes_v10/s55_L2_b/contactgate/contact_gate.json` d97ce2105b1584158ed3cf7d46eec399bb52fd90fee8ccd0a097dcd8448e72fe
- `runs/sand_sim/acwm_match/scenes_v10/s55_L2_b/smoke/checks.json` afb370084221cbb9c189493c40b55ad42f6845623a37d8e834ebc2323059b6ba
- `runs/sand_sim/acwm_match/scenes_v10/s55_L2_b/texture/texture.json` 57295ec07727b94c6abe3ebf2c37269945698e10409c1acdd405630c5be032f7
- `runs/sand_sim/acwm_match/scenes_v10/s55_L2_b/time.json` cd0b1d4b6bf24bb893ea3274130ffcedebd7587fc73e87a0309157b76e9127aa
- `runs/sand_sim/acwm_match/scenes_v10/s55_L2_b/vcam/v_cam.json` e6107b22080f8177412ab72bb2873a1738fed19f320945ffbcfa77caa4918138
- `runs/sand_sim/acwm_match/scenes_v10/s55_L4_a/STOP_contact` c14a385eabdb407bfd18c74f2fe625af82a915dac2b1123e9dc3148174677d4f
- `runs/sand_sim/acwm_match/scenes_v10/s55_L4_a/colors_cfg.json` 81f26dc9872fbf5ec749e7aa606b43dc0dcf33360c662f8d187ded5ee558ca15
- `runs/sand_sim/acwm_match/scenes_v10/s55_L4_a/contactgate/contact_gate.json` 3bc560f505e656b0fe09df30062d1ec5ce30591a75ad2cb6a0448e04f6716cb3
- `runs/sand_sim/acwm_match/scenes_v10/s55_L4_a/smoke/checks.json` 9dbc8410cdd6a19061e668e5966b80a2a6d79f4b3063699bf7e8fe9e1a529040
- `runs/sand_sim/acwm_match/scenes_v10/s55_L4_a/texture/texture.json` 37550024c82550c6d8d86cc802f3b8e33494a603b1309d54f3a58eff68876e19
- `runs/sand_sim/acwm_match/scenes_v10/s55_L4_a/time.json` b912ba60441c0119621f059a02036c4ce0c3ab857784210833b3ae1fcd6f0296
- `runs/sand_sim/acwm_match/scenes_v10/s55_L4_a/vcam/v_cam.json` 6a55036567f7932cfaf4d0e4f26ed27fa06f98a25d1506ee6dbd8e2d1619ccce
- `runs/sand_sim/acwm_match/scenes_v10_v6/s33_L4_a/SCENE_DONE` ef727c66cfe9ae842c8671f39fb48cf376bd1d60375866c16881b43a63e2726e
- `runs/sand_sim/acwm_match/scenes_v10_v6/s33_L4_a/card.json` a68adf691bebf73f9047bc1fd5f68d50941fdcffc07f96ddb023ec1bfed944b9
- `runs/sand_sim/acwm_match/scenes_v10_v6/s33_L4_a/colors_cfg.json` b2ca5a59e7b95370e3fdbbb68b040abb9ddd8b472ab5710ea50836c86596359d
- `runs/sand_sim/acwm_match/scenes_v10_v6/s33_L4_a/contactgate/contact_gate.json` b9e437dffc7eb35c1c187626ee2fc53572d3a7ed0571045e0edebc0de409af29
- `runs/sand_sim/acwm_match/scenes_v10_v6/s33_L4_a/sheet/areas/areas.json` 4f2e2b25eb327e588e3999489cda54f8ee9812f53c8f95fc77e2179d5fd74a21
- `runs/sand_sim/acwm_match/scenes_v10_v6/s33_L4_a/smoke/checks.json` 1182709f587d451a7ed879482f6cb6dce77d5958d79756f61313fdde79125117
- `runs/sand_sim/acwm_match/scenes_v10_v6/s33_L4_a/texture/texture.json` c7f8002f4144eb5691cd1c54ca7b187deba2bff2b5314d4532a6e9a5a4b2057c
- `runs/sand_sim/acwm_match/scenes_v10_v6/s33_L4_a/time.json` 32f6fbdeb16036b0c9b6ef1060ce1aa7332ff7ce80141fe2f9c33d47c0f009a4
- `runs/sand_sim/acwm_match/scenes_v10_v6/s33_L4_a/vcam/v_cam.json` 79fedfbf03d4cda94dff0fd0c28cae101213a9fd859717e41bfe997f170accf9
- `runs/sand_sim/acwm_match/scenes_v10_v6/s33_L4_b/STOP_contact` 1d1bc9126d465ec0fcdf617b1804b0f2228bfe88ea2415548683dde7cd86f5d0
- `runs/sand_sim/acwm_match/scenes_v10_v6/s33_L4_b/card.json` 3f933556a768a4e16f3620aefe424a5e9a9c98cc3f569749ab7a6e3bca4b4b50
- `runs/sand_sim/acwm_match/scenes_v10_v6/s33_L4_b/colors_cfg.json` 9c74f8ba3b54688e7f42cfcd15a5c0844a7902548dd5095e5e6eb4aa8cf99773
- `runs/sand_sim/acwm_match/scenes_v10_v6/s33_L4_b/contactgate/contact_gate.json` 9865aaa7513e23b2c400708283ba1b8ee88b467eea5472c9a264d137a7aa86f0
- `runs/sand_sim/acwm_match/scenes_v10_v6/s33_L4_b/smoke/checks.json` 27b49e87039c2a5c61fcf545a335201c1606bf3dcf310debd6478215b73e5edf
- `runs/sand_sim/acwm_match/scenes_v10_v6/s33_L4_b/texture/texture.json` 732f7b8185eb9e124301f05f6a14bf940cde0a84bc0e4ef80debdc74eed7d0d0
- `runs/sand_sim/acwm_match/scenes_v10_v6/s33_L4_b/time.json` 48813299adba26ebc9e376feafc07c29cb30ba70a5b840b3050ac6cf9ea80e90
- `runs/sand_sim/acwm_match/scenes_v10_v6/s33_L4_b/vcam/v_cam.json` 65b09b02694065029e182e95cab6a41a836e68ff4ecc8e52a00be7834b444551
- `runs/sand_sim/acwm_match/scenes_v10_v7/r2_L2_f15_d15/SCENE_DONE` cb712ca5c46c74b9ab37cbd4134118ca9a327796d3131553d0163e659023b8bf
- `runs/sand_sim/acwm_match/scenes_v10_v7/r2_L2_f15_d15/card.json` 499281d5dcdc173108f21a091b3583334c4361b8376f653917d699ef9f6c2ded
- `runs/sand_sim/acwm_match/scenes_v10_v7/r2_L2_f15_d15/colors_cfg.json` 765f81e4b5b217634ac1898cc8eb1052c92b9566fb4e050f2ece1db738969f84
- `runs/sand_sim/acwm_match/scenes_v10_v7/r2_L2_f15_d15/contactgate/contact_gate.json` e490e98ec7f9eaa1a44910d2a9f826fcbfbec3ac1df33a9d968fc3f1f0400cca
- `runs/sand_sim/acwm_match/scenes_v10_v7/r2_L2_f15_d15/sheet/areas/areas.json` ba7dbf66e07c20c41cb20444358e2c89d2a76cc3e5aebe963d35f0eea65dcc5b
- `runs/sand_sim/acwm_match/scenes_v10_v7/r2_L2_f15_d15/smoke/checks.json` 77e3283d1833181348efd74b25c51aa5f388b340963039204c742d3a6b4dd640
- `runs/sand_sim/acwm_match/scenes_v10_v7/r2_L2_f15_d15/texture/texture.json` ea329c0499c446217c900ad93a9fad19be4c479fc97b2128f712ae5b6311d4ea
- `runs/sand_sim/acwm_match/scenes_v10_v7/r2_L2_f15_d15/time.json` cd0b1d4b6bf24bb893ea3274130ffcedebd7587fc73e87a0309157b76e9127aa
- `runs/sand_sim/acwm_match/scenes_v10_v7/r2_L2_f15_d15/vcam/v_cam.json` 1bd8d720276ab3e639b6dc226a28b83f3eb03e2fbe95f88a6e4ffe54bb7f1875
- `runs/sand_sim/acwm_match/scenes_v10_v7/r2_L3_d15_s06/SCENE_DONE` 2c938b3be11c707d900288174d0277a03e31a850bb185e897ede25baf83b2a8d
- `runs/sand_sim/acwm_match/scenes_v10_v7/r2_L3_d15_s06/card.json` ad5bbd765ba1ed2beac7975afbd1fd0fd89919a46ce5e3e51e764af4896dd68f
- `runs/sand_sim/acwm_match/scenes_v10_v7/r2_L3_d15_s06/colors_cfg.json` 0f22b3ccd0660d7ad041bf9315548d429ed4ef8d54b99e685d77c6c732a3ad74
- `runs/sand_sim/acwm_match/scenes_v10_v7/r2_L3_d15_s06/contactgate/contact_gate.json` 03d469ab28f8879cf33dd7ef98fe2c008f154dbd017234c723555248d488e54c
- `runs/sand_sim/acwm_match/scenes_v10_v7/r2_L3_d15_s06/sheet/areas/areas.json` 924ee0b2a040457bdb2a0c080a334b385e00b3e69d297fc729e15432f78b6c62
- `runs/sand_sim/acwm_match/scenes_v10_v7/r2_L3_d15_s06/smoke/checks.json` fb597c5bdcad799e54372122f40434b94af1003a8e431185bd3d5876c711e39f
- `runs/sand_sim/acwm_match/scenes_v10_v7/r2_L3_d15_s06/texture/texture.json` 39ddd2e997efe5f2ac31486c52612ff471be33264b077cfb5689cefb839e1442
- `runs/sand_sim/acwm_match/scenes_v10_v7/r2_L3_d15_s06/time.json` f43a3ae7627b8b262116fc2d0c08e0f58439fd169bd018c7c8916773157d6579
- `runs/sand_sim/acwm_match/scenes_v10_v7/r2_L3_d15_s06/vcam/v_cam.json` e4e15c8fb2d6272289cf1a9224f381373d9ad2a618dd1180122694984fbcbc47
- `runs/sand_sim/acwm_match/scenes_v10_v7/r2_L4_d10_s06/SCENE_DONE` 828294507f642ad9895ab0a314f0657e6ea444bfd3761891827c79cbeb6b669f
- `runs/sand_sim/acwm_match/scenes_v10_v7/r2_L4_d10_s06/card.json` 37573a68f2f9d8157d18cdd7b8b86132ba26dc8eb4a01c2f7f9ae44a073c8e6e
- `runs/sand_sim/acwm_match/scenes_v10_v7/r2_L4_d10_s06/colors_cfg.json` 36aaadaae3c227b2612fa74939aa3ef522357a496dfe361f14aebcfd69297b30
- `runs/sand_sim/acwm_match/scenes_v10_v7/r2_L4_d10_s06/contactgate/contact_gate.json` 734bc45037640cca8005984a3eaed8dffffa45f270fb16fe56a893f85ba16010
- `runs/sand_sim/acwm_match/scenes_v10_v7/r2_L4_d10_s06/sheet/areas/areas.json` 06dd350a7cfa4f86f8869f42d575d48064af6baa84a9b9fd7d940ab601e29f3c
- `runs/sand_sim/acwm_match/scenes_v10_v7/r2_L4_d10_s06/smoke/checks.json` ad31ba2b8ba8a4c37386b0f97d7a7969dc0b7a482f8db95da15231d46ce5387f
- `runs/sand_sim/acwm_match/scenes_v10_v7/r2_L4_d10_s06/texture/texture.json` 02f6d85397f3fa00c1000d5ec1260ff6ba7d5e5e8fc04b608bbbf22b32230c69
- `runs/sand_sim/acwm_match/scenes_v10_v7/r2_L4_d10_s06/time.json` 48813299adba26ebc9e376feafc07c29cb30ba70a5b840b3050ac6cf9ea80e90
- `runs/sand_sim/acwm_match/scenes_v10_v7/r2_L4_d10_s06/vcam/v_cam.json` d9503bd74272ea67e64aecf5271c360549c36c2e4252496d7b7a18bdf0743de3
- `runs/sand_sim/acwm_match/scenes_v10_v7/r2_L4_d15_s06/STOP_smoke` 352c32da0ce56daefdf0963a9c14d48dd3f67fdf58a22ba9ea62042284a1e37b
- `runs/sand_sim/acwm_match/scenes_v10_v7/r2_L4_d15_s06/card.json` 1f25e3cc9c6dd68afc3f6e79bc3e8b8f39c1b9ba38e1ec3113db629f74033742
- `runs/sand_sim/acwm_match/scenes_v10_v7/r2_L4_d15_s06/colors_cfg.json` 2dfe0f67694af75741ec68f5310960e86039d9a2e689687b97242f5fbae46d5d
- `runs/sand_sim/acwm_match/scenes_v10_v7/r2_L4_d15_s06/smoke/checks.json` dbb795fc9b2c7c236aa46ae4f1f37dba749a45e30107c877a0f21bbb1459cb5b
- `runs/sand_sim/acwm_match/scenes_v10_v7/r2_L4_d15_s06/texture/texture.json` c18d6a359386979fb52f0603ac1dca3cab6cc1c864ceaee8b6857ba5da501278
- `runs/sand_sim/acwm_match/scenes_v10_v7/r2_L4_d15_s06/time.json` b912ba60441c0119621f059a02036c4ce0c3ab857784210833b3ae1fcd6f0296
- `runs/sand_sim/acwm_match/scenes_v10_v7/r2_L4_d15_s06/vcam/v_cam.json` 42107895d99238fa724fc6818afd0682a4fbd5197f367ad0a4bc62fb3fce08e0
- `runs/sand_sim/acwm_match/scenes_v10_v7s/r2_L4_f15_d15_s10/SCENE_DONE` b79d9863a99d92815a7e0307b77f05b8d9e8089d57847f8edd46fd1741594a35
- `runs/sand_sim/acwm_match/scenes_v10_v7s/r2_L4_f15_d15_s10/card.json` 7fec6cc361e7c3b9db28f852fb32ffb0d1a0762d148880e8e49c4408e2624ad8
- `runs/sand_sim/acwm_match/scenes_v10_v7s/r2_L4_f15_d15_s10/colors_cfg.json` 21c39fa148c32e9633efe6b2adf1594be564c57822deb85219c59c3d69e5e9a6
- `runs/sand_sim/acwm_match/scenes_v10_v7s/r2_L4_f15_d15_s10/contactgate/contact_gate.json` 41ae44cff440c05551d4b672d4218e9d2904eb68fd683b782fafb936a5b7238a
- `runs/sand_sim/acwm_match/scenes_v10_v7s/r2_L4_f15_d15_s10/sheet/areas/areas.json` b766104eaabfbe2d2081151bc8aab2c2dbf0469caeef2330de3b6426dc19a5c2
- `runs/sand_sim/acwm_match/scenes_v10_v7s/r2_L4_f15_d15_s10/smoke/checks.json` 338f3aab8aed20be63da3c2c0df4b4573980f6b83588a3f18809228ae1dbf5c9
- `runs/sand_sim/acwm_match/scenes_v10_v7s/r2_L4_f15_d15_s10/texture/texture.json` 42a6e3467c00d68d71c5174e6f0d24f44f2c07834e8afa0be65efa26b00ddf1d
- `runs/sand_sim/acwm_match/scenes_v10_v7s/r2_L4_f15_d15_s10/time.json` 32f6fbdeb16036b0c9b6ef1060ce1aa7332ff7ce80141fe2f9c33d47c0f009a4
- `runs/sand_sim/acwm_match/scenes_v10_v7s/r2_L4_f15_d15_s10/vcam/v_cam.json` 42107895d99238fa724fc6818afd0682a4fbd5197f367ad0a4bc62fb3fce08e0
