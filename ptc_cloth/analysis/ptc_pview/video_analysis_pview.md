# H-pview: video analysis (design 6절, Analyst 의 눈)

- 쓴 시각: 2026-12-08T12:28:36Z (Analyst). 본 것: runs/ptc_mech/pview/video/ 의 PNG 12 장 (frames.json 의 sha 와 같음을 -c 로 확인). 크기 넷 (0.26, 1.00, 2.48, 4.2 배) × frame 6, 9, 12, row 0. 실제 frame 위에 ‖p_i‖ (dynamic latent p 의 patch 크기) 를 빨강으로 겹쳤다. 투명도는 그 frame 의 가장 큰 ‖p_i‖ 로 나눈 값이라, frame 사이의 빨강의 진하기는 견주지 않는다.
- 내가 붙인 판: video_montage_pview.png (행 = 크기, 열 = frame 6, 9, 12, 2 배 확대). 그림은 Real frame 그 자체다 (예측 frame 이 아님).
- 판정에 쓰지 않는 서술이다. 눈으로 본 것이고, 측정한 값은 reading_pview.md 의 Q4 다.

## Design questions

1. 큰 ‖p_i‖ 가 천의 가장자리를 따라 놓이는가: 보이지 않는다. 열두 장 모두에서 천의 윤곽을 따르는 띠는 없다. 가장 진한 patch 는 두 gripper 공 둘레와 gripper 가 쥔 위쪽 모서리 둘레에 있다. 천의 안 patch 와 가장자리 patch 는 비슷한 진하기다. Q4 몰림의 값 (E_in 1.06–1.11) 과 같은 쪽이다.
2. 큰 천에서 그 테두리가 커지는가: 빨간 넓이는 천이 클수록 넓어진다 (0.26 배 < 1.00 배 < 2.48 배 ≈ 4.2 배). 그러나 테두리로 커지지 않고, gripper 둘레와 위쪽 천에 덩어리로 커진다. 4.2 배 frame 9, 12 에서 바닥 쪽에 펼쳐진 큰 천 자락은 위쪽보다 옅다.

## Other things seen

- 0.26 배: 천이 작아 빨간 patch 가 천보다 넓게 퍼진다 (gripper 둘레와 공 오른쪽 배경). 작은 천에서 ‖p_i‖ 의 큰 곳은 천의 넓이가 아니라 gripper 가 움직이는 자리를 따른다.
- 배경 (바닥 무늬) 에도 옅은 빨강이 고르게 깔린다. E_out (가장자리 ÷ 바깥) 2–3.3 은 이 옅은 바탕과 천 위의 차다.
- 공 (장애물) 의 테두리에 빨간 patch 가 놓인 frame 이 있다 (1.00 배 frame 6, 2.48 배 frame 9). 천이 공에 걸려 움직이는 자리와 겹친다.
- 가설 (측정하지 않음): ‖p_i‖ 는 천의 넓이보다 frame 사이에 움직인 자리 (gripper 와 끌려가는 천) 를 따르는 것으로 보인다. 그러면 넓이 기울기가 1 보다 작은 것 (0.46) 과 맞을 수 있다. 이 시험은 움직임의 크기를 따로 측정하지 않아 가르지 않는다.

## Limits

- row 0 의 한 episode, frame 셋이다. 다른 episode 는 보지 않았다.
- 투명도가 frame 마다의 최대로 나뉘어, 크기 사이의 ‖p_i‖ 의 절대 크기는 그림으로 견줄 수 없다.
