# PushT planning: video analysis (design 9절, Analyst 의 눈)

- 쓴 시각: 2026-12-08T12:40:36Z (Analyst). 본 것: results/pusht_planning_ptc/videos_pusht_planning_ptc_3060/ (Engineer PushT 기록 27절의 끝 확인 뒤). 마지막 frame PNG 32 장 (videos.json 의 sha 와 같음을 확인), 두 행이 갈린 episode 다섯 (A 1, A 5, B 1, B 6, B 7) 의 mp4 에서 frame 0, 25, 50, 100, 150.
- 칸: Goal (목표 상태의 frame) | DINO-WM (D-eq) | PT-C. 모두 실제 env 의 frame 이다 (예측 그림이 아님). 초록 T 는 env 가 늘 그리는 표지이고, 목표는 Goal 칸의 회색 block 과 파란 agent 의 자리다.
- 내가 붙인 판: video_last_A.png, video_last_B.png, video_last_C.png (마지막 frame, 왼쪽 숫자는 episode, D/d = D-eq 성공/실패, P/p = PT-C 성공/실패), video_mid_A.png, video_mid_B.png (갈린 episode 의 중간 frame).
- 판정에 쓰지 않는 서술이고, 눈으로 본 것이다. seed 하나 (예비).

## Design questions

1. block 이 목표 자세에 닿는가, agent 가 목표 자리에 닿는가.
   - 칸 A (25 step): 성공 episode 에서는 두 행 모두 block 의 자리와 회전이 Goal 의 block 과 겹치고, agent 도 Goal 의 자리 근처다 (12 개 가운데 D-eq 10, PT-C 10).
   - 칸 B (50 step): 성공은 D-eq 1 개 (ep 0), PT-C 4 개 (ep 0, 1, 6, 7). 실패한 episode 의 많은 수에서 block 은 목표 자리 근처까지 가지만 회전이 다르다 (ep 2, 5, 8, 10, 11).
   - 칸 C (75 step): 처음 8 개는 두 행 모두 실패다. block 이 목표 자리 근처에 가지만 회전이 다른 episode 가 많고 (ep 0, 1, 3, 4, 5), PT-C 의 ep 6 은 block 을 목표에서 멀리 왼쪽으로 밀었다.
2. 실패에서 어디서 멈추는가 (agent 만 목표 자리로 가고 block 이 남는 모습):
   - 두 행 모두에 나온다. A 1 의 PT-C: agent 는 Goal 의 자리 (위쪽) 에 있고 block 은 90° 가까이 돌아간 채 목표 근처에 남는다. A 5 의 D-eq: agent 는 Goal 의 자리에 있고 block 은 줄기가 더 세워진 채 남는다.
   - 칸 B 의 실패 (ep 3, 5, 8, 11) 에서도 agent 가 목표 자리 근처에 있고 block 의 회전이 맞지 않은 모습이 두 행에 모두 보인다.
3. 두 행이 갈리는 episode 에서 무엇이 다른가:
   - A 1 (D-eq 성공, PT-C 실패): frame 25 에서 PT-C 는 block 을 목표 쪽으로 밀면서 반대로 돌렸고, 그 뒤 회전을 되돌리지 못했다. D-eq 는 frame 50 이전에 맞춘다.
   - A 5 (D-eq 실패, PT-C 성공): 두 행 모두 block 을 목표 쪽으로 옮기지만, D-eq 는 마지막에 block 을 시계 쪽으로 덜 돌려 줄기가 세워진 채 멈춘다.
   - B 1, B 6, B 7 (D-eq 실패, PT-C 성공): PT-C 는 첫 실행 (frame 50) 에서 block 의 자리와 회전을 모두 맞춘다. D-eq 는 frame 50 에 block 이 목표 가까이 있지만 회전이나 자리가 조금 다르고, 다시 계획한 뒤 (frame 100, 150) 에도 맞추지 못한다. B 1 에서는 D-eq 의 agent 가 화면 오른쪽 끝으로 나간다.
4. 칸 B 에서 긴 계획의 첫 실행이 block 을 목표 쪽으로 옮기는가: 본 다섯 episode 에서는 두 행 모두 frame 25–50 에 block 을 목표 쪽으로 옮긴다. 차이는 마지막 회전과 자리를 맞추는지에 있다.

## Limits

- 칸마다 처음 12 개 (C 는 8 개) episode 이고, 중간 frame 은 갈린 episode 다섯만 보았다.
- block 의 자리와 회전은 눈으로 본 것이다. 성공의 판단은 plan.py 의 규칙 (출력의 success) 을 따른다.
