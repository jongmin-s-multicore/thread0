# Compare: Designer result.md 7–8절 와 sand_sim PT-C-TF single 봉인 읽기

- 적은 때: 2026-12-09T12:32:56Z (Analyst). Designer result.md (sha256 b3b79518edb4ff4e, 사본 `result_at_20261209T123256Z.md`) 의 7절 (2026-12-09T12:30:42 UTC, 봉인 읽기 전) 을 내 봉인 읽기 `reading_tf_sand_single.md` (b8f7f5ad) 와 `ma_read_tf_v2_sand_single_20261209T122847Z.json` (91532bd6) 에 견주었다. 내 읽기는 Designer 7절을 보기 전에 끝났다 (12:28:47Z). 8절은 Designer 의 대조다.

## 같은 것

- gate 5 / 5, V-read, G-long (W2 넘음, W3 넘지 못함), 2.0 배 W1 의 R 값 (0.788, 0.656) 과 D +0.132 [+0.106, +0.160], H-TF-sand (single) 참, H-TF-hold-sand (single) 참, b, PT-C-TF 의 m (0.513, 0.417, 0.513), 두 단서와 42.1 의 W2 줄이 붙지 않음, copy R 0.927, PT-C-TF 대 DINO-WM, 다른 양의 W1 표시, 예측 15 맞음.
- 짝 PT-C single 의 m (2.0 배 W1 0.525, W2 0.461, W3 0.470): Designer 는 Coder1 report 의 motion file 에서 냈다. 내 첫 읽기는 짝 file 이 없어 비웠고, Hardware 가 가져온 motion file (목록 71d46324) 로 다시 돌린 `ma_read_tf_v2_sand_single_pairmove_20261209T123209Z.json` (f3d76a45) 에서 같은 값이 나왔다.

## 다른 것

1. W3 의 H-TF-sand: Designer 7.2 는 D +0.232 를 서술로 적었고 봉인 읽기는 "읽지 않음 (범위 안 gate, W3)" 이다. 12.2 의 법 (G-long 을 넘지 못한 창은 그 행의 표시를 내지 않음) 대로 봉인 읽기가 맞고, Designer 도 8절에서 같게 정리했다. 값은 표시가 아닌 값이다.
2. 예측 17: 나는 single 칸만 보고 "틀림" 으로 적었으나, 40절은 판정 칸 둘 (multi 와 single 의 2.0 배 W1) 을 세므로 multi 가 읽힐 때까지 "아직" 이다. Designer 의 말에 맞춰 `predictions.md` 17 의 결과 칸을 "아직" 으로 고쳤다. 봉인 읽기의 JSON 의 17 (거짓) 은 single 칸만의 값이고 그대로 둔다.

- 봉인 읽기에만 있는 것 (서술): 모든 양과 창의 R 표, W2 의 양별 표시.

## Correction to the pair-move note (Engineer §64)

- `reading_tf_sand_single_pairmove.md` (cde27c83, Engineer 값 V 통과, 고치지 않음) 의 넷째 줄 "문장 ... 같다" 는 판정 단어와 표시가 같다는 뜻이다. 두 판정 문장 (H-TF-sand single, H-TF-hold-sand single) 의 42.1 괄호 안에는 짝 PT-C 의 m (2.0 배 W1/W2/W3 = 0.525 / 0.461 / 0.470) 이 새로 들어갔다. 42.1 이 요구하는 병기이고 판정 단어와 표시는 같다.
