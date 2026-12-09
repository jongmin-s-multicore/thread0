# Long rollouts: video analysis (design 7절, Analyst 의 눈, 서술)

- 쓴 시각: 2026-12-08T15:50:27Z (Analyst). 본 것: runs/long_rollout/videos/png/ 의 PNG 18 장 (4.2 배, 1.00 배, 0.10 배의 episode 0–1, k = 9, 25, 50; videos.json 의 sha 와 같음을 확인). 칸: GT | B (DINO-WM mid4 seed 2) | C (PT-C mid4 seed 1) | M (seed 1). Engineer 기록 14절의 끝 확인 통과. 판: video_long_a420.png, video_long_ind.png, video_long_a010.png.
- 판정 (H-long 가르지 못함) 에 쓰지 않는 서술이다. 천의 분홍은 천의 뒷면이다 (GT 에도 나옴).

## Design questions

1. 천이 언제부터 범위 쪽으로 작아지는가 (4.2 배): B 는 k = 9 에 이미 GT 보다 훨씬 좁다 (ep 0 에서 가는 띠). C 와 M 은 k = 9 에 GT 보다 작지만 넓은 천을 남기고, C 가 셋 가운데 가장 넓다. k = 25 에는 B 와 M 이 가는 띠가 되고, C 는 B, M 보다 넓은 천을 남긴다 (ep 0). k = 50 에는 셋 모두 GT 보다 훨씬 작다. 측정 u (4.2 배 W1 C 0.175, B 0.262, M 0.292; W2 C 0.383, M 0.618) 와 같은 차례다.
2. 50 step 에서 천의 모양이 남는가: C 의 천은 k = 25 부터 흐리고 조각나는 frame 이 많다 (4.2 배 ep 0 k = 50, 1.00 배 ep 0 과 ep 1 의 k = 50 에서 분홍과 주황이 섞인 흐린 덩어리). B 와 M 은 대부분 한 덩어리의 가는 띠로 남는다 (1.00 배 ep 0 k = 50 의 B 는 흐림). 범위 안 G-long 에서 C seed 0, 1 이 W3 를 넘지 못한 것 (e 0.33, 0.30) 과 같은 쪽이다.
3. 두 model 이 갈리는 step: 4.2 배에서 B 와 C 는 k = 9 에 이미 다르다 (B 가 좁음). 1.00 배에서는 k = 9 까지 세 model 이 GT 와 비슷하고 k = 25 부터 갈린다.

## Other things seen

- k = 25 부터 GT 의 천은 gripper 를 따라 화면 왼쪽으로 옮겨 가는데 (설계 14절의 상수 drift), 세 model 의 천은 공 근처에 남는 frame 이 많다 (4.2 배 ep 0, 1.00 배 ep 1). 늦은 step 에서 model 은 천의 자리도 따라가지 못한다. W2, W3 의 크기 차에는 자리의 어긋남이 섞인다 (한계 6).
- 0.10 배 (작은 쪽, 서술) 의 k = 25 에서 C 와 M 은 GT 의 작은 천보다 훨씬 큰 천을 그린다 (범위 쪽으로 키움). B 는 작게 남는다.

## Limits

- 크기 셋, 각 episode 둘, k 셋만 보았다. 행마다 seed 하나 (B 2, C 1, M 1).
