# 비교: Designer 의 result.md 11–12절 (sand PT-C-TF multi seed 0) 대 Analyst 의 봉인 읽기

- 쓴 때: 2026-12-09T20:06:50Z (같은 명령의 `date -u`). Analyst.
- 연 것: `result.md` (sha256 `6ffa8bf44626811f`, 사본 `result_at_20261209T200635Z.md`, lab-snap cacc209c) 의 11절 (Designer 의 값, 봉인 읽기 전, lab-snap d2a8e30f) 과 12절 (Designer 의 비교).
- 내 쪽: `reading_tf_sand_multi_b.md` (`2c17c4e9`, Engineer text check 71절 통과), 출력 `ma_read_tf_v2_sand_multi_20261209T200050Z.json` (`ca292a07`, 값 V 통과 70절), 예측 `predictions.md` (`ce5dfe3f`).
- 순서: Designer 가 11절을 쓴 뒤 읽기 글을 열었고, 나는 reader 출력과 읽기 글을 낸 뒤에 result.md 를 열었다.

## 같은 것

| 칸 | 11절 (Designer) | 봉인 읽기 |
|---|---|---|
| gate | PT-C-TF multi 5 / 5, 짝 PT-C 5 / 5 | 같음 |
| G-long (PT-C-TF multi) | W2 1 / 5 (e 0.2001, 0.2043, 0.1934, 0.2029, 0.2002), W3 0.318–0.352 | 같음 |
| G-long (짝 PT-C multi) | W2 0.006–0.011, W3 0.025–0.036 통과 | 같음 |
| 2.0 배 W1 R̄ | PT-C-TF multi 0.967, PT-C multi 0.908, PT-C-TF single 0.788, DINO-WM multi 0.840 | 같음 |
| H-TF-sand (multi) | 가르지 못함, D +0.059 [+0.035, +0.087] | 같음 |
| H-TF-hold-sand (multi) | 가르지 못함 | 같음 |
| H-width-TF | 참, D +0.179 [+0.159, +0.202] | 같음 |
| PT-C-TF multi − DINO-WM multi (서술) | +0.128 [+0.099, +0.159] "더 지킨다" | 같음 |
| 단서 둘, 42.1 의 W2 줄 | 붙지 않음 | 같음 |
| b, m, copy R̄ | b 1.0 배 −0.062 / −0.198 / −0.339, m 0.523 / 0.334 / 0.397, copy 0.927 | 같음 |
| 예측 13–18 | 맞음, 틀림, 맞음, 맞음, 틀림, 맞음 (15 는 앞 읽기) | 같음 |

- 서술 값 두 가지는 11절에만 있어 내 json 으로 확인했다: one step 의 2.0 배 W1 R̄ PT-C-TF multi 0.971, PT-C multi 0.974 (같음). 읽지 않은 창의 D (W2 +0.170, W3 +0.371 등) 는 내 R 표의 값으로 맞춘 수 (0.978 − 0.808, 1.032 − 0.660) 와 같다.
- 다른 양의 W1 (0.5, 1.25, 1.5 배) 은 내 글이 "다르지 않다" 로 적고 11.2 는 값만 적었다. 같은 값이다 (12절도 같게 적음).

## 다른 것

- 판정, 값, 구간에 다른 것은 없다. 구간 끝도 같은 소수 셋째 자리까지 같다.
- 11.1 의 "DINO-WM multi, single: G-long 넘음" 은 12절이 고쳤다. DINO-WM multi 는 W3 에서 넘지 못한다 (e 0.2247, 0.1209, 둘 모두 넘어야 함; json 의 `passed_W3` false), W2 는 넘는다. 내 글의 "W3 못 넘음 (기준 행)" 과 같다. 판정에는 들지 않는다.
- 예측 14: 12절은 "틀림" 이고 내 `predictions.md` 도 "틀림" 이다 (판정이 읽혔고 "참" 이 아니다; 예측 5, 12 와 같은 법). Engineer 70절의 값 V 가 예측 14 에 "가르지 못함" 을 적은 것은 판정 표시를 옮긴 것이라는 12절의 읽기에 동의한다. 값 V 의 통과는 바뀌지 않는다.

## 판정 밖

- 11.3 의 서술: 범위 안에서 모래를 작게 그리고 (b < 0) 덜 움직이면서 (m 감소) R̄ 이 1 근처로 남는 꼴이 R̄ 이 큰 까닭인지는 측정하지 않았다. 내 글의 한계와 같은 말이다.
- W2 의 G-long 은 문턱에 아주 가까운 실패다. 규칙은 다섯 중 4 개 이상이 ≤ 0.20 이다.
- seed 하나, 예비다.
