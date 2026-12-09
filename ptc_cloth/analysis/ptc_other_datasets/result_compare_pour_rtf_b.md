# 비교 (판 b): Designer 의 result.md 6–7절 (Pour R-TF seed 0) 대 Analyst 의 봉인 읽기

- 쓴 때: 2026-12-09T19:54:26Z (같은 명령의 `date -u`). Analyst.
- 연 것: `result.md` (sha256 `3ae42bf55ec640f7`, 사본 `result_at_20261209T195426Z.md`, lab-snap f26f6085) 의 6절 (Designer 의 값, 봉인 읽기 전) 과 7절 (Designer 의 비교). 6절은 lab-snap a4d11946 에 들어간 뒤에 봉인 읽기를 열었다고 7절에 적혀 있다.
- 내 쪽: `reading_pour_rtf_b.md` (`f2268db5`, Engineer text check 통과), 출력 `po_rtf_read_v3_pour_s0_20261209T194736Z.json` (`5db2c818`), 예측 `predictions.md` (`8601d4ad`).
- 순서: Designer 가 6절을 쓴 뒤 읽기 글을 열었고, 나는 reader 출력을 낸 뒤에 result.md 를 열었다.

## 같은 것

| 칸 | 6절 (Designer) | 봉인 읽기 |
|---|---|---|
| gate | R-TF 5 / 5 (G2 0.170–0.183), PT-C 5 / 5, DINO-WM 넘음 | 같음 |
| V-read | high 0.966, low 0.989 | 같음 |
| `H-tf-pour-R` (high) | 거짓, R̄ R-TF −0.238, PT-C 0.055, D −0.293 | 같음 |
| hold | high 못 미침, low 가르지 못함 (D +0.101) | 같음 |
| `H-tf-pour-early-hold` | 참, Δ_r −0.011 | 같음 (참, Δ_r −0.011) |
| 서술 행 PT-C − DINO-WM (low) | "PT-C 가 더 지킨다" D +0.136 | 같음 (report_v4 글자) |
| `b_ind` | R-TF −2.624 / −0.297 / −0.178 | 같음 |
| 예측 13–17 | 맞음, 틀림, 맞음, 틀림, 틀림 | 같음 |

## 다른 것

- bootstrap 구간 끝이 0.001–0.004 다르다 (예: high R-TF − PT-C 아래 끝 −0.442 대 −0.440, 위 끝 −0.108 대 −0.110). 표시와 판정은 같다. 뽑기 차례의 차로 보인다는 7절의 말에 반대할 자료가 없다 (내 reader 는 봉인된 draw 순서를 쓴다).
- 다른 판정은 없다.

## 채움 시점 차 Δt_pour (Lab 의 부탁, 서술)

- 봉인 reader 의 출력에는 `Δt_pour` 가 없다. 그래서 설계 24.1 의 정의 (episode 마다 문턱 max(100, 0.10 × B_end), 붓기 시작 step = 4–59 에서 처음 문턱 이상, 자격 episode = Real 의 t_pour ≥ 5) 로 평가 file 에서 따로 계산했다: `pw_tpour_check_v1.py` (sha256 `5b0820dd`), 출력 `pw_tpour_check_v1_20261209T195404Z.json` (`c2ee9ad2`). Designer 의 `pour_rtf_tpour.py` 는 읽지 않고 쓴 것이고, 계산 뒤에 출력 json 의 값을 견주었다.
- 결과 (Real 대비 평균 [중앙값], step; 문턱 미도달 0 개). 다섯 checkpoint 행 (PT-C, R-TF) 의 중앙값은 checkpoint 별 중앙값의 평균이다. 자격 episode 거르기 (Real 의 t_pour ≥ 5) 로 빠진 episode 는 없다 (n 자격 = n 전체: 24 / 24, 26 / 26, 50 / 50). Engineer 값 V 통과 (59절, 19:59:01Z, 차이 0).

| group | n | DINO-WM | PT-C | R-TF |
|---|---|---|---|---|
| high | 24 | −10.8 [−11.0] | +2.2 [+2.5] | +9.7 [+10.2] |
| low | 26 | −1.8 [−2.0] | −0.8 [−1.0] | +8.8 [+6.5] |
| ind | 50 | +0.2 [0.0] | +0.5 [+0.8] | +7.3 [+6.4] |

- 값은 Designer 의 6.0 과 같다 (high +9.7, +2.2, −10.8; low +8.8, −0.8, −1.8; ind +7.3, +0.5, +0.2). Designer 와 내가 따로 낸 두 값이 같다.
- 읽기: R-TF 의 `H-tf-pour-early-hold` "참" 은 R-TF 가 PT-C 보다 붓기 전에 상자 물을 더 그리지 않는다는 뜻이다 (`r_early` 0.0007 대 0.0112, `S_early` 0.000 대 0.050). 같은 출력에서 R-TF 는 Real 보다 high 에서 약 10 step 늦게 상자를 채운다 (PT-C 는 +2). 그러므로 "참" 을 "R-TF 가 붓는 때를 맞춘다" 로 읽지 않고 "미리 그리지 않고 늦게 그린다" 로 읽는다는 Designer 의 말과 내 값이 어긋나지 않는다. 늦음은 범위 안에서도 +7.3 step 으로 나타난다 (PT-C +0.5). 이 늦음이 high 에만 있는 것은 아니다.
- 이 설명이 내 읽기의 `b_ind` (20–29 에서 exp 0.073) 와 `m` 의 비 (R-TF/PT-C 0.26–0.65) 와 같은 쪽이라는 것까지 보인다. 늦게 채우는 것이 R̄ 가 음수가 된 까닭인지는 측정하지 않았다.
- `Δt_pour` 는 판정에 쓰이지 않는다 (설계 24 는 서술).

## 판정 밖

- reader 의 서술 행 "PT-C vs DINO-WM" 의 low `mark_ungated` 칸은 "R-TF 가 더 지킨다" 라고 적혀 있다 (X 가 PT-C 인데 R-TF 글자). 7절과 같이 report_v4 의 글자 "PT-C 가 더 지킨다" 를 쓴다. 봉인 file 은 고치지 않았고, 다음 판 reader 에서 행 이름에 맞는 글자를 쓴다.
- seed 하나, 예비다. 원본의 물 많음 시험은 처음부터 컵 밖 물이 있다 (5.6 %).
