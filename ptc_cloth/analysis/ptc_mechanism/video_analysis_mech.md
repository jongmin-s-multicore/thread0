# PT-C mechanism: video analysis (design 8, Analyst 의 눈)

- 쓴 시각: 2026-12-08T14:34:10Z (Analyst). 본 것: runs/ptc_mech/videos_e4/ (Engineer 기록 108절의 끝 확인 통과; 목록 videos_e4.sha256 17e448d1). rows 판의 PNG 다섯 (4.2 배 episode 4 의 step 4, 8, 12; 4.2 배 episode 159 의 step 12; 1.00 배 episode 0 의 step 12) 과 e2 판의 PNG 셋 (4.2 배 episode 4, C seed 1). 판: video_rows_e4.png, video_e2.png.
- rows 판의 칸: GT | DINO-WM mid4 (B, seed 2) | M (seed 1) | PT-C mid4 (C, seed 1) | E3 | E6 | E4 | E5 (새 행은 seed 0). GT 는 실제 frame 이고 나머지는 rollout 을 decoder 로 그린 그림이다.
- 판정에 쓰지 않는 서술이다. 눈으로 본 것이고, 측정한 값은 reading_v31_interim2.md 와 reading_v30_interim.md 다.

## Design questions

1. E3 과 E6 의 4.2 배 천이 C 쪽인가 M 쪽인가: C 쪽이다. episode 4 의 step 8, 12 에서 E3 (p 를 뺀 PT-C) 과 E6 (delta 출력의 M) 의 천은 C 와 길이와 폭이 비슷하고, B 와 M 처럼 공 둘레에 좁게 말린 꼴이 아니다. 측정 u (4.2 배) 도 E3 0.216, E6 0.212 로 C 0.186 쪽이고 M 0.310 과 멀다.
2. E4 가 B 보다 V 꼴 (두 gripper 에 걸린 천) 을 지키는가: 지킨다. episode 4 step 8 에서 GT 는 두 꼭지가 있는 V 꼴이다. B 는 한 줄기로 좁아졌고, E4 는 두 꼭지와 긴 천을 남긴다. step 12 에서도 E4 의 천이 B 보다 길고 넓다. 측정 u 도 E4 0.146 으로 B 0.296 보다 범위 쪽으로 덜 옮겼다.
3. E2 에서 p 를 바꾸면 천이 어떻게 달라지는가: 거의 같다. step 4 에서는 C 와 (가) 바꿔 넣기, (나) 섞기가 구별되지 않는다. step 8, 12 에서 (가) 는 아래쪽이 조금 좁고, (나) 는 가장자리가 조금 흐리지만 천의 넓이와 꼴은 C 와 비슷하다. 측정한 E2 의 "다르지 않다" (D_p2 0.02–0.06) 와 같은 쪽이다.

## Other things seen

- 4.2 배 episode 4 의 GT 는 큰 천이 아래로 넓게 퍼진다. 모든 행의 rollout 이 GT 보다 작고 좁다 (u 가 모두 0 보다 큼). 눈으로 큰 쪽부터: E4, C ≈ E3 ≈ E6, E5, M ≈ B.
- episode 159 의 step 12 에서는 행 사이의 차가 작다. 모두 두 gripper 에 걸린 천이고 GT 의 아래로 퍼진 자락은 어느 행에도 없다.
- 1.00 배 (범위 안) 의 step 12 에서는 B 의 천이 공 위 오른쪽으로 다른 자세를 그린다 (seed 2, episode 0). 다른 행은 GT 와 비슷하다.
- 가설 (측정하지 않음): E4 의 국소 conv 는 한 patch 가 먼 patch 의 크기 정보를 받지 않으므로, 범위 밖의 큰 천 전체를 학습 크기 쪽으로 줄이는 힘이 약할 수 있다. E4 는 국소성, 자리 바꿈 불변, 좁은 통로를 함께 바꾸어 이 시험은 셋을 가르지 않는다.

## Limits

- episode 셋, 그 가운데 4.2 배는 둘이다. 새 행은 seed 하나, 견주는 행은 seed 하나씩만 그렸다.
