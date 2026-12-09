# PT-C on other datasets: Push Sand (sealed reading)

- 쓴 시각: 2026-12-08T15:01:27Z (Analyst). 봉인 script po_read_v4.py (1f20da83) 를 Engineer 다른 dataset 기록 35절 (Push Sand 평가의 끝 확인, 값 V 통과) 뒤에 RUNS = runs/ptc_other 로 돌렸다. 출력 po_read_20261208T150054Z.json. 입력 목록 sand_eval_host0.sha256 (f607d480) 을 runs/ptc_other/sand 에서 -c 했고 OK. 학습 host1, 평가 host0 (card 는 run 기록에만, 설계 14, 18, 20절).
- seed 하나 (0), 예비.

## Result

- Push Sand: "읽지 않음 (PT-C 의 gate)". PT-C 는 다섯 checkpoint 가운데 하나만 gate 를 넘었다 (넷 이상이 필요).
- 넘지 못한 칸은 G3 (InD one step 의 E1 = z1 ÷ copy, 문턱 ≤ 0.80) 하나다. G1, G2 는 다섯 모두 넘는다.

| 행 | G1 (Enc-Dec ÷ Real, InD) | G2 (rollout 양 오차) | G3 (E1) | gate |
|---|---|---|---|---|
| Real | 1.00 | – | – | – |
| DINO-WM (train_sand_h1f5 model_18) | 0.977 | 0.019 | 0.454 | 넘음 |
| PT-C e26 | 0.977 | 0.008 | 0.7996 | 넘음 |
| PT-C e27 | 0.977 | 0.009 | 0.8007 | 넘지 못함 |
| PT-C e28 | 0.977 | 0.008 | 0.8007 | 넘지 못함 |
| PT-C e29 | 0.977 | 0.009 | 0.8009 | 넘지 못함 |
| PT-C e30 | 0.977 | 0.009 | 0.8008 | 넘지 못함 |

- 넷의 G3 는 문턱보다 0.0007–0.0009 위다. 규칙 (설계 4.1, ≤ 0.80) 대로 넘지 못함이다. Engineer 35절의 단서: z1/copy 가 두 행 사이에 상대 0.36 % (InD) 까지 다르다 (실제 token 을 다른 길로 냄). G3 는 각 행이 자기 copy 로 나누므로 PT-C 의 G3 에는 들지 않는다.
- V-read (OoD Enc-Dec ÷ Real, step 4–12): 0.855 (≥ 0.70, 넘음). 작은 차로 뺀 step 없음 (아홉 step 모두 남음). V-repro passed (Engineer, max 1.1e-4).

## Values not used for the verdict (서술, gate 를 넘지 못한 행)

- R̄ (rollout, step 4–12): PT-C 0.383 (다섯 checkpoint 0.382–0.383), DINO-WM 0.392. D = −0.010 [−0.031, +0.010] (OoD 100, InD 100 episode bootstrap).
- R̄ (one step): PT-C 0.749, DINO-WM 0.816. D = −0.067 [−0.078, −0.055].
- 두 행 모두 Real 의 모래 양 차의 약 40 % 만 rollout 에 남긴다 (R̄ = 1 이 Real 의 차를 다 지킴).

## Consequences

- 4.3 (논문의 말): PhyWorld 도 "읽지 않음 (gate)" 이라 4.3 은 "읽지 못함" 이다. 이 설계의 두 dataset 모두 판정을 내지 못했다.
- Pour Water: 평가 file 이 아직 없다 ("읽지 못함").
- 예측: 1 (PT-C sand 가 gate 를 넘음) 틀림. 2, 5, 6 읽지 못함. 3, 4 seed 3 을 뺌. 7 마감. 10, 11 Pour Water 뒤. 12 는 지금의 출력에서 틀림 (Pour Water 가 02:00Z 전에 판정되면 다시 돌린 출력이 정한다).
