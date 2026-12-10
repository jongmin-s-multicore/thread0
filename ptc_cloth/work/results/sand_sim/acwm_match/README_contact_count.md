# 밀대 접촉 셈 (Coder0, 2026-12-09)

설계 `results/lab/design/20261209_sand_acwm_match/design.md` 30–31절, 여러 양 설계 41절. 밀대가 모래를 미는지를 세 data (ACWM 원본 Push Sand, 우리 sand_acwm, sand_sim) 에 같은 code 로 센다. CPU, model 값 없음.

| file | 하는 일 |
|---|---|
| `contact_count.py` | 접촉 셈. 명령 `original` (ACWM 원본 frame + action), `episodes` (우리 또는 sand_sim 의 mp4 + .meta) |
| `contact_reach.py` | action 만으로 본 "판 자취가 더미 자리에 닿는가" (첫 보고, 입자 없음) |
| `tests/test_contact_count.py` | 합성 frame 시험 |

## 정의 (31절)

- 접촉 frame: 그 frame 의 밀대 pose (action 의 x, z, yaw) 의 판 앞면 (판의 전체 폭, 두께의 절반만큼 앞, 면의 법선 (sin yaw, cos yaw)) 에서 δ = 0.1 안에 있는 모래 pixel 의 넓이 합이 A_min = 0.02 이상인 frame. 모래 pixel 의 자리는 frame 의 모래 mask 의 pixel 중심을 탁자 윗면 (y = table_y) 에 되짚은 점이고 넓이는 pixel 의 발자국 (한 pixel 이 평면에 만드는 넓이) 이다.
- 접촉 episode: 접촉 frame 이 3 이상. E_c = 접촉 episode 의 비, E_c1 = 접촉 frame 이 1 이상인 episode 의 비 (서술), F_c = episode 마다 (접촉 frame ÷ frame 수) 의 평균. E_c 의 이항 표준 오차와 F_c 의 평균의 표준 오차를 함께 낸다.
- 장면: `acwm` (원본과 sand_acwm: survey 3.1 의 camera, 512 × 304, 탁자 윗면 0.5, 판 반폭 0.706 과 두께 0.05, 하늘색 모래 mask), `sand_sim` (gen_sand.py 의 camera (4.5, 5.5, 4.5), yaw 45°, pitch −40°, 512 × 512, 바닥 0, 판 반폭 0.4 와 두께 0.1, HSV 모래 mask).
- frame 마다 area_005 (0.05 안), area_01 (0.1 안), px_01 (0.1 안의 pixel 수) 를 남겨, 다른 (δ, A_min) 도 읽을 수 있다 (`summary_for`, `sensitivity`: δ 0.05, 0.1 × A_min 0, 0.005, 0.02, 0.1).
- `summary_w1`: raw frame 20–60 (model step 4–12, frameskip 5) 만 센 같은 값 (여러 양 설계의 W1). 짧은 episode 는 그 창에 frame 이 없으면 뺀다.
- 한계: 모래의 높이 때문에 되짚은 점이 카메라에서 먼 쪽으로 밀린다 (ACWM 장면 pitch −52°, 더미 높이 0.4 이하면 최대 약 0.3). 판 뒤의 모래는 판에 가려진다. "pixel 하나라도" 규칙은 mask 의 잡음에 약해서 (원본 ind_train 200 에서 E_c = 1.0) 넓이 규칙을 쓴다.

## 출력의 꼴

`episodes`: `{"what", "scene", "root", "delta", "a_min", "episode_min_frames", "w1_frames": [20, 60], "splits": {<split>: {"summary": {episodes, E_c, E_c_se, E_c1, F_c, F_c_se}, "summary_w1": 같은 꼴, "particle_rule_E_c_ge10", "frame_agreement_pixel_vs_particle_ge10", "frame_agreement_pixel_vs_particle_ge1", "sensitivity": {...}, "episodes": [{"episode": "episode_00000.mp4" (= .meta 의 video_path), "near": {area_005, area_01, px_01: frame 마다}, contact_frames, frames, contact_share, contact_episode, contact_episode_ge1, "particle_rule": {key ("particles_on_board" 우리, "touch_counts" sand_sim), frames_ge_1, frames_ge_10, episode_ge_10, agree_with_pixel_rule_ge10, agree_with_pixel_rule_ge1}}]}}}`. 양 key 는 split 이름 (a050_test … 우리: a050 a075 a100 a125 a150 a200 a220 a250 a300, sand_sim: a050 … a300). 입자 규칙 (나) 은 서술이고 (가) 와 frame 마다 맞는 비가 0.8 아래이면 Lab 에 알린다.
`original`: 같은 꼴에 `episodes` 가 episode 번호.

## 원본의 값 (이 machine, 2026-12-09, δ 0.1, A_min 0.02)

`out/contact_original_calib20.json` (2.2 의 calibration 20 episode), `out/contact_original_ind_train200.json` (ind_train 처음 200), `out/contact_original_ood_test.json` (ood_test 100, 2.2 배 더미).
