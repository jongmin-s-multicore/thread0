# sand_sim PT-C-TF multi 대 PT-C multi, two seeds: Analyst sealed reading

설계: `design/20261209_multi_amount/design.md` 36.2, 38.3, 42.1, 43, 44절. 읽기 script: `ma_read_tf_seeds_v1.py` (42e7b407, 실행 전에 SHA256SUMS 에 등록, helper 는 통과한 `ma_read_tf_v2.py` 를 가져다 씀). 출력: `ma_read_tf_seeds_v1_sand_20261210T105901Z.json` (c97ec911). record problems 없음. Engineer 의 code V 는 아직이다.

노출: 이 읽기는 완전히 가려진 읽기가 아니다. script 를 쓰기 전에 Engineer 기록을 검색하다가 producer 의 첫 report 의 두 H 판정이 "가르지 못함 (두 seed)" 라는 한 줄이 출력됐다. 값은 보지 않았다. 판정 규칙은 설계에 미리 정해져 있다.

입력: 평가 file 20 개 (`report_tf_seeds_inputs.sha256` 5bcebdbd, `sha256sum -c` 통과) 와 움직임 file 10 개. seed 0 만의 값은 앞의 봉인 읽기 (`ma_read_tf_v2_sand_multi_20261209T200050Z.json`) 와 같은 칸에서 같다.

## Gate

네 (행, seed) 모두 checkpoint 다섯이 G2, G3 를 넘었다. 1.0 배 G-long 은 다음과 같다.

| Row | seed | W2 | W3 |
|---|---|---|---|
| PT-C-TF multi | 0 | 실패 | 실패 |
| PT-C-TF multi | 1 | 통과 | 실패 |
| PT-C multi | 0, 1 | 통과 | 통과 |

seed 0 의 PT-C-TF W2 는 checkpoint 별 e(W2) 가 0.193–0.204 로 문턱 0.20 에 붙어 있다.

## a200 (2.0 배), R-bar

R-bar 는 실제 양의 차 가운데 model 이 따라간 비다 (1 = Enc-Dec 만큼). 구간은 95 % bootstrap, 시험 episode 50 개 (amount 마다).

| Window | PT-C-TF multi | PT-C multi | D [95 %] | seeds (TF / PT-C) | 표시 |
|---|---|---|---|---|---|
| Real (Enc-Dec) | 1 | 1 | | | |
| W1 (step 4–12) | 0.964 (0.967, 0.960) | 0.909 (0.908, 0.911) | +0.054 [+0.032, +0.079] | 0, 1 / 0, 1 | 가르지 못함 |
| W2 (13–28) | 0.888 (seed 1) | 0.793 (0.808, 0.778) | +0.095 [+0.045, +0.151] | 1 / 0, 1 | 가르지 못함 |
| W3 (29–53) | | | | | 읽지 않음 (PT-C-TF multi 의 범위 안 gate) |

W2 의 PT-C-TF 값은 G-long 을 넘은 seed 1 하나다.

## Verdicts

- H-TF-sand (multi): 가르지 못함 (두 seed). D = +0.054 는 "다르지 않다" 의 |D| < 0.05 를 조금 넘고 "더 지킨다" 의 0.10 에는 못 미친다.
- H-TF-hold-sand (multi): 가르지 못함 (두 seed).
- seed 0 의 판정 (둘 다 가르지 못함) 은 그대로다.

## Other amounts (서술)

- W1: 0.5, 1.25, 1.5 배는 "다르지 않다", 0.75 배와 3.0 배는 "가르지 못함" 이다 (3.0 배 D = +0.074 [+0.058, +0.090]).
- W2: 3.0 배는 "TF 가 더 지킨다" (D = +0.140 [+0.108, +0.175], TF 는 seed 1 하나) 이고 "덜 움직여 양이 남는 것과 가르지 않음" 단서가 붙는다.

## b and m (38.3, W1)

| Row, seed | b a075 | b a100 | b a150 | b a200 | m a075 | m a100 | m a150 | m a200 |
|---|---|---|---|---|---|---|---|---|
| PT-C-TF multi 0 | −0.061 | −0.062 | −0.041 | −0.051 | 0.572 | 0.551 | 0.536 | 0.523 |
| PT-C-TF multi 1 | −0.058 | −0.059 | −0.044 | −0.052 | 0.557 | 0.538 | 0.498 | 0.471 |
| PT-C multi 0 | +0.004 | +0.002 | +0.000 | −0.035 | 0.567 | 0.566 | 0.541 | 0.504 |
| PT-C multi 1 | +0.005 | +0.003 | +0.001 | −0.034 | 0.568 | 0.563 | 0.545 | 0.507 |

PT-C-TF 는 두 seed 모두 학습 양에서 모래를 Enc-Dec 보다 4–6 % 작게 그린다 (서술). b 는 ln(rollout ÷ Enc-Dec), m 은 예측한 움직임 ÷ 실제 움직임이다.

## Limits

- Engineer 의 단서 (그대로 옮김, multi_amount §84): "sand PT-C-TF multi s1 was evaluated on an RTX 3090 Ti while a training shared the card. An alone rerun of e30 gave identical tokens and 2 of 5,500 pixel cells 1 pixel apart (rel ≤ 1.2e-4); verdict quantities moved by < 1e-6. Against the RTX 3060 (s0 rows), pixel cells differ up to 1e-2 and verdict quantities up to 1e-4 (§80)."
- Engineer 의 단서 (§87): "PT-C multi's m comes from motion runs on an RTX 3060 (seed 0) and an RTX 3090 Ti (seed 1); on the shared arrays the seed-1 motion run is within 1.6e-3 of the RTX 3060 eval (§87), and on one checkpoint the card kind moved m by < 1e-4 (§80)."
- PT-C-TF single 은 seed 0 하나라 H-width-TF 는 다시 읽지 않았다 (설계 43절).
- 예측 13–18 은 seed 0 으로만 읽는다.
