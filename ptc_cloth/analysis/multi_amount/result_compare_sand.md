# Compare: Designer sand_sim result (1–2절) and the sealed reading

- 견준 때: 2026-12-09T02:47:03Z (Analyst). Designer 사본: 첫 판 `result_at_20261209T024413Z.md` (95569637, lab-snap efe05f1b 에서 꺼냄, 1절만), 둘째 판 `result_at_20261209T024622Z.md` (2절 더함). 봉인: `ma_read_20261209T024129Z.json` (5e1552d8), `reading_sand.md` (86ce512c). Engineer 의 값 V 와 글 대조 통과.

## Same

- 네 행의 gate (2/2, 2/2, 5/5, 5/5) 와 1.1 표의 G1, G2 (e 최대), G3 (E1) 범위. V-read 0.993–1.003, 도구 칸과 P_EncDec 0 step 없음, vdecode_v2 passed 01:58:26Z.
- 1.2 의 R̄ 표 (0.5, 1.25, 2.0, 3.0 배, 네 행), 세 판정의 D, 구간, 표시, 판정. W1 의 서술 칸 (H-width 다섯 양, H-model 0.75/1.25/1.5 배 다르지 않다와 0.5/3.0 배 가르지 못함, single 끼리 0.5 배 밖 +0.116…+0.181).
- e (2.0 배 W1): 0.052, 0.035, 0.179, 0.141. 1.3 의 W2, W3 값과 표시, DINO-WM multi 의 G-long W3 (e14 0.225), 3.0 배 W2/W3 화면 끝 0.938, 1.000.
- 1.4 token 값 (2.0 배 W1): retention 0.876, 0.663, 0.892, 0.647; one step E1 0.438, 0.582, 0.752, 0.807; token 오차 0.471, 0.734, 0.503, 0.796. 봉인 출력의 decoder 없는 서술 칸과 같다.
- 2.1 의 cloth mid4 값 (2.00 배 u: PT-C 0.132, DINO-WM 0.361) 은 오늘의 pm_read 출력 (ad67aa57) 의 C, B 와 같다. 2.1 의 고친 줄이 맞다.

## Differences (판정 밖)

1. 1.0 의 판정 문장에 긴 창의 꼬리가 없었다. Designer 2절이 봉인 문장을 Paper 에 쓴다고 적었다. 같은 의견이다.
2. 1.0 의 마지막 서술 줄 (cloth mid4 와 같은 쪽) 은 틀렸고 Designer 2.1 이 고쳤다. 위 값으로 확인했다.
3. 예측 5 의 결과 칸: Designer "틀림 (가르지 못함)", Analyst predictions.md 와 봉인 출력 "가르지 못함". 판정 (H-model 가르지 못함) 은 같다. 칸의 이름을 어느 쪽으로 맞출지는 Lab 이 정한다 (Designer 의 말대로). 내 file 은 봉인 출력의 말을 그대로 둔다.

## Not compared

- 1.4 의 "W3 에서는 모든 행이 0.08–0.50" 은 2.0 배 칸 (0.105–0.475) 만 견줬다. 다른 양은 보지 않았다.
