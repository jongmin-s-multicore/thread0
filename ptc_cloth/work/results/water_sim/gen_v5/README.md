# water_sim 생성기 v5 (2026-12-09, Coder1)

v4 에서 바꾼 것은 episode 의 유효 검사 하나다 (`water_env.invalid`). 장면, action 법, 렌더링, 세기, seed 는 v4 와 같다.

- v4: 어느 입자든 |좌표| ≥ 20 이면 버렸다.
- v5: 좌표가 NaN/inf 이거나, 높이 y > 20 이거나, |x| 또는 |z| ≥ 200 일 때만 버린다.

까닭: 상자 밖으로 튀어 table 밖으로 떨어진 물은 바닥을 계속 미끄러진다. 276 frame 의 test episode 에서는 시뮬레이션이 정상이어도 이 입자가 20 을 넘었다. 2026-12-08 의 본 생성은 a050_test 에서 한 episode 가 다섯 번 걸려 멈췄다. 65 frame 의 학습 episode 1,500 개는 v4 의 검사에 한 번도 걸리지 않았으므로 그대로 쓴다.

나머지 설명은 `../gen_v4/README.md` 와 같다. 실행은 `../gen_run_v2/` 로 한다.
