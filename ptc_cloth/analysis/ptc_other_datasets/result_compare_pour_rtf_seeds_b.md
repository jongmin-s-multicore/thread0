# Pour R-TF 두 seed: 생산 report 와 내 읽기의 대조

시각 2026-12-10T10:38:56Z. b 판 2026-12-10T10:41:41Z: 읽기 글을 b 판으로 바꾸고 아래 2 번의 말을 고쳤다 (Engineer 권고). 생산 report: `runs/ptc_other/pour_rtf/report_seeds/` 의 `values.json` (20e6d482), `tables.md` (63bffe87). 내 읽기: `po_rtf_read_v4_pour_seeds_20261210T103742Z.json` (3f95b9b2), 글 `reading_pour_rtf_seeds_b.md`. 생산 report 는 내 글을 적은 뒤에 열었다.

## 값

R̄ 의 D 와 구간 (두 group, 견줌 셋), V-read, seed 와 행마다의 gate 통과 수, 이른 채움의 r_early 와 Δ_r 과 구간, b_ind, m(W), 판정 말 다섯을 견주었다. 131 칸에서 가장 큰 차는 6e-17 이고 1e-9 를 넘는 칸은 없다.

## 글

판정은 같다 (H-tf-pour-R 거짓, hold 는 물 많음 못 미침 / 물 적음 가르지 못함, early-hold 참). 글에서 다른 점 둘이다.

1. `tables.md` 의 문장 꼬리는 "(seed 1 은 gate; …)" 다. 두 행의 seed 1 이 모두 빠졌으므로 값은 seed 0 하나다. 보고에 옮길 때는 "seed 0 값이고 두 seed 확인이 아니다" 를 함께 적는 것이 맞다. 29.2 절은 이 경우를 따로 적지 않았다.
2. `tables.md` 1절의 Enc-Dec 줄은 괄호에 확인 조건 "행마다 모든 checkpoint 가 0" 을 적고 이어서 행마다의 값을 적는다. seed 1 은 이 조건에 맞지 않는다 (최대 3 px, card 차이). 값은 내 확인 (seed 1 의 Enc-Dec 최대 차 3 px, Real 은 같음) 과 같다.
