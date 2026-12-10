# ACWM Push Sand の장면に맞춘 sand_sim 생성기 (Coder0, 2026-12-09)

설계 `results/lab/design/20261209_sand_acwm_match/design.md` (37575466) 의 2, 2.1, 2.2, 2.3, 3, 4, 7절. 장면의 값은 `survey.md` 에서 왔다. 통과한 sand v2 생성기 (`results/sand_sim/gen_sand.py`) 는 고치지 않고 이름만 부른다 (wrap, paths, merge, status, claim 등).

| file | 하는 일 |
|---|---|
| `gen_acwm.py` | 생성기, smoke, V-cam, calibration, bench |
| `run_gen_acwm.sh` | 위 명령의 runner (colors, vcam, smoke, calibrate, bench, gen) |
| `tests/test_gen_acwm.py` | CPU 시험 (가짜 pyflex, GPU 없음) |

## 장면

- PyFleX scene 18 (GranularManip) 의 지금 build 를 그대로 쓴다. **다시 빌드하지 않는다**: 모래 색은 `pyflex.set_color` 로 scene 을 만든 뒤에 정한다 (scene 이 `g_colors[0]` 를 모래색으로 두는 것을 덮어쓴다).
- 탁자: 한 변 6.0 의 상자, 윗면 y 0.5, 두께 0.5, 색 0.69 (렌더 RGB (228, 226, 226), 원본 (226, 224, 225)). 판: 폭 1.412, 높이 0.79, 두께 0.05, 중심 y 0.9, 짙은 회색. 막대: 길이 0.7, 판 뒤 (밀기 방향의 반대) 가운데, 붉은색.
- camera: 위치 (5.842, 8.675, −5.862), 방위 135.02°, 내림 −51.83° 를 `set_camPos`, `set_camAngle` 로 준다 (PyFleX 는 세로 시야각 45° 고정). 512 × 428 로 그려 가운데 304 줄 (62–365) 을 자르면 초점 517 pixel 의 512 × 304 이다.
- 모래: 색 (0.02, 0.62, 0.93), 반지름 r, 한 변 nx 개의 판 격자 (간격 1.0001 r, 층 L), jitter 0.2 r, 탁자 윗면 2 r 위에서 떨어뜨려 120 step 가라앉힌 뒤가 frame 0. 양 a 는 한 변이 nx1 √a 개 (층은 같음) 라서 넓이와 알갱이 수가 a 에 비례한다.
- 한 frame = 6 step, 64 frame, 10 fps mp4 (h264 crf 18).

## action (설계 2.1, 원본 ind_train 1,784 episode 에서 읽은 법)

- 밀기 셋: "그 자리에서 회전 → 직진". 시작 반지름 U(1.6, 2.0), 방위는 원 둘레에 고르게, 처음에 원점을 본다. 방향 d1 = 원점 쪽 − macro1, d2 = d1 − macro2, d3 = d2 − macro3. macro 각도 U(−π/2, π/2), macro 거리 = 밀기 거리 U(0.8, 2.0). 판의 면은 밀기 방향에 수직이다 (yaw = π/2 − 방향).
- 속도: episode 마다 속도 배율을 정해 세 밀기가 약 62 ± 2.5 frame 에 끝나게 한다 (원본은 회전과 직진이 합쳐 59–67 frame). 직진 0.130, 회전 5.0°/frame 에 그 배율, 밀기마다 ±3 % 흔들림, 회전과 직진의 처음과 끝 frame 은 0.65 배, 직진은 회전이 끝나기 1 frame 전에 시작한다. 64 frame 을 넘으면 자른다.
- 저장: `actions` (63, 3) = (dx, dz, dyaw 라디안, wrap) 가 frame t → t + 1, `poses` (64, 3) = (x, z, yaw). 원본의 action (x, 0.9, z, 0, qy, 0, qw) 은 frame 의 자세이므로 `acwm_actions_from_original` 이 (63, 3) 으로 바꾼다 (a[t+1] − a[t], yaw = 2 atan2(qy, qw)).
- 이 법이 원본과 얼마나 맞는지 (V-action): 400 path 에서 시작 반지름 중앙값 1.803 (원본 1.798), 밀기 거리 1.428 (1.398), 직진 속도 0.117 (0.118), 판 중심이 탁자 밖으로 나가는 episode 0.346 (0.335). 모두 10 % 안이다 (시험 2 에 들어 있다).

## 기록 D 와 pixel (설계 4, 7)

frame 0..63 마다 `particles_on_board` (판 상자의 반지름 안), `particles_on_table` (그 밖에서 |x|, |z| ≤ 3 이고 y ≥ 0.5 − r), `particles_off_table`, `particles_lost` (유한하지 않음). 네 값의 합이 `n_particles` 다 (V-count). `sand_px` (모래 mask: B − R > 60 이고 B > 150), `sand_px_table` (탁자 윗면 다각형 안), `sand_px_off` (밖), `area_f0` (frame 0 모래를 윗면 평면 y 0.5 에 투영한 넓이, 원본과 같은 법), `start_overlap`, `h99_f0` 도 json 과 metadata.pt 에 있다.

모듈의 함수: `sand_mask(rgb)`, `table_polygon_px(width, height)`, `table_mask(width, height)` (224 × 224 frame 에는 `(224, 224)` 를 준다), `plane_area(mask)`, `poses_from_original`, `acwm_actions_from_original`.

## split, seed, 개수

양 여덟 a050 a075 a100 a125 a150 a200 a220 a300 (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.2, 3.0). `<양>_train` 은 a075 (300), a100 (900), a150 (300) 만, `<양>_test` 50, `<양>_dec` 150 (여덟 양 모두). seed = 200,000,000 + 1,000,000 × 양 번호 + (train 0, test 500,000, dec 700,000) + 번호 + 10,000 × 시도. 저장은 `<out>/<split>/episode_%05d.mp4`, `.meta/episode_%05d.json`, `metadata.pt` (merge). 시험 episode 도 64 frame 이다.

## 설정 (설계 2.2): 설계 글과 다르게 한 곳

- 설계 2.2 는 "L 은 1.0 배 frame 0 pixel 이 4,719 의 10 % 안이 되게" 정한다고 한다. 측정하니 frame 0 pixel 은 넓이에 거의 비례 (px ≈ 1,410 × 넓이, 원본의 4,719 / 3.35 와 같다) 하고 **층 수 L 은 pixel 을 거의 바꾸지 않는다**. 그래서 pixel 은 한 변 개수 `nx1` 로 맞춘다 (`tune_nx`, 4,719 의 3 % 안). L 은 r 마다 자유로 남아, calibration 이 여러 L 을 내고 C1 (끝 / 처음 pixel 비, 원본 중앙값 1.23) 이 원본에 가까운 것을 고른다. 이것은 Designer 의 결정이 필요한 변경이라 값 전에 알렸다.
- calibration 이 정한 geometry 는 `cfg_r<r>_L<L>.json` ({"radius", "layers", "nx1"}) 로 나온다. 생성은 `SA_CONFIG=<그 file>` 이다.

## 실행 (Hardware)

```
CUDA_VISIBLE_DEVICES=<빈 card> bash <root>/results/sand_sim/acwm_match/run_gen_acwm.sh colors     # 색 확인
CUDA_VISIBLE_DEVICES=<빈 card> bash <root>/results/sand_sim/acwm_match/run_gen_acwm.sh vcam       # V-cam
CUDA_VISIBLE_DEVICES=<빈 card> bash <root>/results/sand_sim/acwm_match/run_gen_acwm.sh calibrate  # 설계 2.2
SA_CONFIG=<cfg json> bash ... bench ; smoke ; gen
```

- calibrate 는 r 하나에 층 넷이라 r 셋에 합 약 30–40 분 (episode 하나가 약 2–7 초). GPU 메모리 약 1 GB.
- calibrate 는 ACWM 원본 ind_train 의 `metadata.pt` 와 20 episode 의 mp4 를 읽는다 (`AM_ACWM=<그 폴더>`, 기본 `$DATA/data/acwm_phys/particle/push_sand/ind_train`). 파일 목록은 `python gen_acwm.py <아무 폴더> --list_acwm` 이 낸다 (`default_rng(0).choice(1784, 20, replace=False)`).
- gen 은 `SA_DATA` (기본 `$DATA/data/sand_acwm`) 에 쓰고 worker 여럿이 claim file 로 나눈다.
- host 에 필요한 것: 이 폴더와 `results/sand_sim/gen_sand.py`, `tools/pyflex_sand` 의 build, ffmpeg, dino_wm env (opencv, scipy, decord 는 시험과 V-cam 만).

## 시험

```
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
  envs/dino_wm/bin/python results/sand_sim/acwm_match/tests/test_gen_acwm.py
```

## 이미 한 GPU 실행 (run 기록)

2026-12-09 03:4x–04:5x UTC, 이 머신의 GPU 1 (RTX 3090, E6 s1 학습 옆, 각 1–2 분, 약 1 GB) 에서 시험 렌더를 한 것이다: 장면과 camera 확인 (`runs/sand_sim/acwm_match/probe*.png`), 색 시험, 층 수와 한 변 개수에 따른 frame 0 pixel (r 셋), 조명 방향 탐색 (`light_search.py`, 기본 (0.1, 5, 0.1) 가 원본 배경에 가장 가깝다), calibration 한 후보 (r 0.05, L 2, 20 episode, `runs/sand_sim/acwm_match/cal/`). 앞으로 GPU 실행은 Hardware 가 한다.
