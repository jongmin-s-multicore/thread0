# PT-C on other datasets: PhyWorld seed 2 (sealed reading)

- 쓴 시각: 2026-12-08T12:26:05Z (Analyst). 봉인 script po_read_v3.py (070660ca) 를 Engineer 다른 dataset 기록 20절 (file 옮김, X94, PhyWorld 값 V 통과) 뒤에 RUNS = runs/ptc_other 로 돌렸다. 출력 po_read_20261208T122544Z.json. 입력 sha 는 출력의 inputs_sha256 에 있다 (DINO-WM stage0 dino_step60000.npz f0df9c3f, PT-C seed 2 e26–e30).
- --pw01 (seed 0, 1 의 서술) 은 주지 않았다. 두 seed 는 설계 0절대로 서술이고 판정에 세지 않는다.

## Result

- PhyWorld: "읽지 않음 (gate)" (설계 15절: seed 2 가 gate S 를 넘지 못함). PT-C seed 2 는 다섯 checkpoint (26–30) 모두 gate S 를 넘지 못했다 (0/5).
- gate 의 값은 봉인 script 가 적지 않는다 (S 와 class 만). Engineer 기록 20절의 말: PT-C 의 ID one step 평균 2.266–2.306, slope 0.774–0.788 (모두 0.8 바로 아래). DINO-WM step 60,000 은 2.487, slope 1.002 로 넘는다. Real (실제 frame 읽기) 의 ID slope 는 0.999 로 측정 도구는 읽는다.
- 판정에 쓰지 않는 값 (gate 를 넘지 못해 서술): d = PT-C − DINO-WM (fast 공, 같은 video 짝)
  - rollout (k = 10): −0.41 [−0.48, −0.35], video 147.
  - one step: −0.31 [−0.35, −0.26], video 176.
  - 두 값 모두 PT-C 가 DINO-WM 보다 빠른 공의 속도를 덜 따라가는 쪽이다. gate 를 넘지 못한 행이라 이것으로 말하지 않는다.
- Push Sand: file 이 아직 없어 "읽지 못함" (file 0). 옮겨지면 같은 script 로 다시 돌린다.
- Cloth Move: "하지 않음 (마감)". seed 3: "뺌 (15, 마감)".
- 4.3 (논문의 말): Push Sand 가 없어 "읽지 못함". PhyWorld 는 읽지 않음 (gate) 이므로 4.3 은 Push Sand 하나로 정해진다 (Push Sand 뒤에 다시 돌린다).

## Predictions (predictions.md, 이 판독 뒤의 상태)

- 1, 2, 5, 6: Push Sand 뒤. 3, 4: 읽지 못함 (seed 3 을 뺌). 7: 읽지 못함 (마감). 10–12 (Pour Water): 뒤.
- 단서: 예측 3 ("seed 2, 3 이 모두 gate S 를 넘는다") 은 seed 3 이 없어 script 가 읽지 못함으로 적지만, seed 2 가 넘지 못했으므로 seed 3 과 상관없이 맞을 수 없다 (서술).
