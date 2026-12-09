# water_sim 생성기 v4 (2026-12-08, Coder1)

v3 에서 바꾼 것 (설계 24절 1): 기울이기 시작 frame 4–10 (8–14 에서). 상한 0.8°/step 는 그대로. 아래는 v3 까지의 설명이다.

v2 에서 바꾼 것 (설계 22절): 기울이는 빠르기 상한 0.8°/step (1.2 에서), `check_water.py` 의 V-pour 는 17절의 episode 꼴, V-mask 는 화면 합의 양 차례·상관 (frame 3, 60) 과 상자의 양마다 상관. 아래는 v2 의 설명이다.

`gen/` 의 calibration 뒤 바꾼 것: 카메라를 왼쪽으로 0.5 (기울인 컵이 화면 밖으로 나갔다), 기본 렌더링은 수면 (설계 13절), 컵 pixel 은 화면에 비친 컵 윤곽 안, 두 용기 밖의 물을 가라앉은 것 (상자 테두리 아래) 과 공중에 있는 것으로 나눠 센다. 장면과 action 법은 같다.

설계 `results/lab/design/20261209_multi_amount/design.md` 10.3, 12절. PyFleX 예제 `test_FluidManip_wKuka.py` (scene 17) 의 장면을 patch 판 PyFleX (`tools/pyflex_cloth`) 에서 만든다. 형식은 sand_sim (Coder0) 과 같다.

| file | 내용 |
|---|---|
| `water_env.py` | 장면, 기울임 법, 세기, 색 mask, episode 하나 |
| `gen_dataset.py` | split 마다 episode 를 만든다 (worker 여럿, 다시 실행 가능) |
| `merge_meta.py` | `.meta/*.json` → `metadata.pt` |
| `check_water.py` | V-amount, V-pour, V-mask 와 V-view 그림 |
| `run_water_calib.sh` | 양마다 20 episode 의 calibration (수면 렌더링) |
| `kuka_scene.py`, `transformations.py` | 예제의 복사 (pybullet DIRECT, 관절 수 확인에 raise) |
| `tests/test_water_gen.py` | 진짜 pybullet + 가짜 pyflex (CPU) |

정한 값 (calibration 전): 물 한 층 13×13, 양 0.5–3배 = 6, 9, 12, 15, 18, 24, 36 층. 붓는 컵 0.655 × 2.2 × 0.655, 회전축은 가운데에서 위로 H/8, 높이 3.0, x ∈ [−0.80, −0.65], z ∈ [−0.35, 0.35]. frame 하나 = solver step 4개, 처음 60 step 가라앉힘. frame 4–10 에서 기울이기 시작, 목표 105–115도, step 당 최대 0.8도, 잡음 ±0.1, 감쇠 0.09. action = (dx, dz, dθ[rad]) frame 사이. 영상 512×512 16 fps, 학습·decoder 65 frame, 시험 276 frame. 렌더링은 설계 13절대로 수면 (`WS_DRAW_MESH=0` 이면 점).
