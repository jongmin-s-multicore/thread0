# PT-C mechanism: Designer result.md 8절 vs Analyst sealed reading v31 (interim 2)

- 쓴 시각: 2026-12-08T14:36:46Z (Analyst). 견준 file: Designer result.md 8절 (c7d5e6cd, 사본 result_at_20261208T143547Z.md), 봉인 읽기 pm_read_20261208T143110Z.json (pm_read_v31 9cf7b9b3) 과 reading_v31_interim2.md (0663cc1a).

## Same

- E4: u 0.146, D (대 B) −0.150 [−0.171, −0.132] "덜 옮긴다", 2.00 배 −0.117, 2.48 배 −0.129 "덜 옮긴다".
- R1: u 0.095, D (대 C) −0.091 [−0.108, −0.076] 가르지 못함, 대 B −0.201 [−0.236, −0.173] "덜 옮긴다" (서술). V-frame 두 눈 셈의 checkpoint 통과 다섯이 같다.
- 판정: L 거짓 (E1), V 거짓 (E7 cos, E2, E4), R 거짓 (E4; 중간의 가르지 못함에서 바뀜, R1b 가 와도 바뀌지 않음), F 거짓, T 가르지 못함, P 가르지 못함, H-LG 가르지 못함 (F2a).
- 예측 1, 4, 11, 24 맞음, 10, 25 틀림.

## Different (판정은 같고 "맞지 않는 칸" 하나)

| 칸 | Designer 8.3 | 봉인 읽기 v31 |
|---|---|---|
| F 의 맞지 않는 칸 | E2 ("바뀐 것 없음") | E4, E2 |

- 설계 14.4 의 F 예측표: "E6 대 M, E4 대 B — 다르지 않다 (둘 다 p 가 없다)". E4 가 "덜 옮긴다" 라 F 에도 반대 쪽 칸이다. V 의 줄에는 Designer 도 E4 를 넣었다. F 의 문장은 "F 후보는 E4, E2 와 맞지 않는다" 가 설계의 법이다. 판정 (거짓) 은 같다.

## Only in one file (서술)

- Designer 8.4 의 "E1 을 빼고 GPU 행만으로 읽은 L" (가르지 못함) 은 판정 밖의 읽기라 봉인 script 가 내지 않는다. 표의 표시는 봉인 출력의 칸 (E4 예측대로, E3·E6·E5 세지 않음) 과 같다.
- Designer 8.2 의 R1 2.00 배 −0.025 [−0.112, +0.035], 2.48 배 −0.032 [−0.067, −0.000] (가르지 못함) 는 봉인 출력의 같은 칸과 같다. checkpoint 마다의 u 는 Designer 의 r1_calc 값이고 견주지 않았다 (판정 밖).

## Addendum (2026-12-08T14:38:18Z): Designer result.md 9절 (cee29500)

- Designer 가 9.1 에서 F 의 맞지 않는 칸을 E4 와 E2 로 고쳤다 (Designer 의 말: "Designer 의 잘못"). V 문장에도 E4 를 더했다. 이제 판정과 칸이 봉인 읽기와 모두 같다.
