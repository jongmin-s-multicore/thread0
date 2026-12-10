# gen_acwm v4: 가라앉힘과 밀기의 마찰을 따로 (Coder0, 2026-12-09)

설계 `results/lab/design/20261209_sand_acwm_match/design.md` 18, 19, 20절 (3101d6c1). v3 (`SHA256SUMS_gen_acwm_v3` 2f8ebc4f) 는 Engineer 의 V 가 실패였다 (두 변의 차 2 대신 1, smoke 의 V-settle 이 판 경로의 변화). v3 는 고치지 않았고 v4 가 v3 를 import 해 고치고 더한다. 생성과 calibration 에는 v4 의 runner 만 쓴다.

| file | 하는 일 |
|---|---|
| `gen_acwm_v4.py` | config 의 `friction_settle`; `--tune_amounts` 의 두 변의 차 1 이하; 시험 양 2.5 (a250_test); smoke 의 V-settle (판이 먼 상태) 과 판 시작 겹침의 비; `--write_scene` |
| `run_gen_acwm_v4.sh` | v3 runner 와 같은 모드 (gen_acwm_v4.py 를 부름) |
| `tests/test_gen_acwm_v4.py` | CPU 시험 (가짜 pyflex) |

## 마찰을 episode 가운데에서 바꾸는 법 (재빌드 없음)

Designer 의 물음: 다시 빌드하지 않고 가라앉힌 뒤에 마찰을 바꿀 수 있는가.

- PyFleX 에는 돌고 있는 scene 의 마찰을 바꾸는 호출이 없다 (마찰은 scene 의 `Initialize` 가 정한다).
- 그래서 이렇게 한다: `friction_settle` 로 scene 을 만들어 가라앉히고, 알갱이 위치를 읽은 뒤, `friction` 으로 scene 을 다시 만들고 (알갱이 수, 색, camera, 판과 탁자 shape 는 같음) 위치를 되돌려 놓고 (`set_positions`) 속도를 0 으로 둔다. 이 일은 가라앉힘 뒤 첫 `board()` 호출에서, 즉 frame 0 을 그리기 전에 일어난다. `friction_settle` 이 없거나 `friction` 과 같으면 아무것도 바뀌지 않는다.
- 한계: GPU 에서 실제로 맞게 도는지는 확인하지 못했다 (CPU 시험은 가짜 pyflex). 한 episode 에 `set_scene` 이 한 번 더 든다. 같은 알갱이 수의 scene 이라 위치를 그대로 놓을 수 있고, 가라앉힘 뒤 속도를 0 으로 두면 frame 0 은 정지한 더미다. Hardware 의 `c1` 실행이 첫 확인이다 (episode 시간과 C1).
- episode 의 json 에 `friction` (밀기), `friction_settle` (가라앉힘) 이 적힌다.

## 설계 18, 20 에서 바뀐 것

- **두 변의 차**: `--tune_amounts` 가 nx 와 nz 의 차를 1 이하로 고른다 (v3 는 2).
- **V-settle (smoke)**: 판이 먼 상태로 frame 0–3 의 모래 pixel 변화를 양마다 본다 (`V-settle.far_change_max`, 모두 2 % 이하여야 통과). v1 smoke 의 판 경로 episode 의 변화는 `path_change_max` 로 서술에 남는다.
- **시험 양 2.5** (설계 20): `a250_test` 50 episode 가 split 에 더해지고 (decoder 와 학습 split 은 없음), smoke, settle sweep, 넓이 맞춤에 들어간다. 양을 크기 차례로 두어 (a220, a250, a300) a300 의 seed 가 v1–v3 와 다르다 (아직 생성한 data 가 없다).
- **판 시작 겹침**: 모든 episode 의 json 과 metadata.pt 에 `start_pose` (x, z, yaw) 와 `start_overlap` (판의 처음 자세와 겹친 알갱이 수, 정수 하나) 가 있다 (frame 0 의 `particles_on_board[0]` 과 같다). smoke 의 `checks.json` 의 `start_overlap` 에 양마다 첫 시험 episode `--n_overlap` (50) 개의 10 이상, 1 이상인 episode 의 비 (`ge10_share`, `ge1_share`) 와 최댓값이 있다 (시험 split 과 같은 seed).
- **chosen_scene.json** (`--write_scene`, runner 의 `scene`): 고른 장면의 radius, layers, friction_settle, friction_push, C1_median (c1.json 에서), path ("19.1" 두 마찰, "19.2" 마찰 1.0), settle, nx_by_amount 와 config, c1 의 sha256. `SA_SMOKE` 로 smoke 의 checks.json 을 주면 a200, a220, a250, a300 의 `smoke_overlap_ge10_share`, `smoke_overlap_ge1_share`, 전체 양의 ge10 비, `smoke_checks_sha256` 도 들어간다. 덮어쓰지 않는다. `SA_OUT` 아래 (예: `runs/sand_sim/acwm_match_host2/`) 에 놓인다.

## 설계 19 의 순서 (Hardware)

마찰 1.0 의 쌍 (`cfg_r0.075_L5.json`, nx1 19) 에서 시작한다.

```
S=<root>/results/sand_sim/acwm_match/run_gen_acwm_v4.sh      # 환경은 run_gen_acwm_v3.sh 와 같음
# config 둘: cfg_r0.075_L5.json 에 {"friction_settle": 1.0, "friction": 0.25} 와 {"friction_settle": 1.0, "friction": 0.5} 를 더한 것 (settle, nx_by_amount 는 그 뒤에 정함)
SA_CONFIG=<마찰 0.25 의 config> bash $S c1     # 같은 20 episode 의 C1 (1.07–1.52 안인지)
SA_CONFIG=<마찰 0.5 의 config> bash $S c1
SA_CONFIG=<고른 config> bash $S settle         # 가라앉힘 길이: friction_settle 로 가라앉힘
SA_CONFIG=<settle 이 든 config> bash $S tuneamt  # 두 변의 차 1 이하
SA_CONFIG=<cfg_amt.json> bash $S c1 ; SA_CONFIG=<cfg_amt.json> bash $S smoke
SA_CONFIG=<cfg_amt.json> SA_C1=<c1.json> SA_SMOKE=<smoke/checks.json> SA_PATH=19.1 bash $S scene      # chosen_scene.json (Analyst)
SA_CONFIG=<cfg_amt.json> bash $S gen
```

## 시험

```
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
  envs/dino_wm/bin/python results/sand_sim/acwm_match/tests/test_gen_acwm_v4.py
```
