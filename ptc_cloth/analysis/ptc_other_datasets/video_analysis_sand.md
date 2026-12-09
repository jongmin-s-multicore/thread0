# Push Sand: video analysis (Analyst 의 눈, 서술)

- 쓴 시각: 2026-12-08T15:49:34Z (Analyst). 본 것: runs/ptc_other/sand/videos/rollout/png/ 의 PNG (범위 안 episode 0–2, 2 배 모래 episode 0–4, step 4, 8, 12). 칸: GT | DINO-WM (train_sand_h1f5 model_18) | PT-C (seed 0, e30). 모두 기준 run 의 decoder 하나로 그렸다 (Engineer 39절; frames.npz b3b0ee98 은 videos.json 의 sha 와 같음). 판: video_sand_rollout_ind.png, video_sand_rollout_ood.png.
- 판정 (읽지 않음, PT-C 의 gate) 에 쓰지 않는 서술이다. PT-C 는 gate 를 넘지 못한 행이고 seed 하나다. 이 장면의 모래는 하늘색이다.

## Seen

1. 범위 안 (ind): 두 model 모두 GT 의 모래 덩어리의 자리와 꼴을 step 12 까지 따라간다. 판이 끌고 간 가는 모래 줄 (ep 1 step 12) 은 두 model 모두 일부만 그린다. ep 2 step 12 에서 GT 는 두 갈래로 나뉜 모래이고, DINO-WM 은 두 갈래를 GT 와 비슷한 넓이로, PT-C 는 두 갈래를 조금 작게 그린다.
2. 2 배 모래 (ood): GT 의 모래가 넓은데, 두 model 모두 step 4 부터 모래를 GT 보다 좁게 그리고 step 12 에서 그 차가 커진다 (ep 1, 3, 4 가 뚜렷함; ep 4 step 12 에서 GT 는 넓은 판 꼴, 두 model 은 판 둘레의 작은 덩어리). 두 model 의 줄어든 정도는 눈으로 비슷하다. 측정 R̄ (PT-C 0.383, DINO-WM 0.392) 과 같은 쪽이다.
3. PT-C 의 그림은 모래 안에 흰 점과 흐린 자리가 더 많다 (ood ep 1, 2 의 step 4, ep 3 의 step 8). 판 (pusher) 이 흐리거나 두 조각으로 그려진 frame 도 있다 (ood ep 4 step 4). DINO-WM 의 그림은 모래의 가장자리가 더 매끈하다. token MSE 에서 PT-C 가 큰 것 (sand_zroll.md, ind +0.022, ood +0.036) 과 같은 쪽이다.

## Limits

- 범위 안 셋, 2 배 다섯 episode, 각 step 셋만 보았다. one step 판은 보지 않았다.
- 눈으로 본 것이고, 모래 양의 측정은 sand_rollout_err.md 와 sand_table.md 다.
