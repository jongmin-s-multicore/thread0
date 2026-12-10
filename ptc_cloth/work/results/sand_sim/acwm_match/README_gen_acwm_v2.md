# gen_acwm v2: 마찰, 색 확인, 둘째 calibration 단계 (Coder0, 2026-12-09)

설계 `results/lab/design/20261209_sand_acwm_match/design.md` 12절 (560c7e6e). `gen_acwm.py` (SHA256SUMS_gen_acwm 06ee3fd0) 는 V 를 요청한 file 이라 고치지 않았다. `gen_acwm_v2.py` 가 그것을 import 해 Sim, load_cfg, run_episode, DEFAULT_CFG 를 바꾼 뒤 그 main 을 부른다. 장면, action 법, D 기록, smoke, V-cam, 첫 calibration, bench, gen 은 v1 의 것이다 (`README_gen_acwm.md`). 학습 생성에는 v2 runner 를 쓴다.

| file | 하는 일 |
|---|---|
| `gen_acwm_v2.py` | v1 에 더한 것: friction, 색, V-color, calibrate2, benchall |
| `run_gen_acwm_v2.sh` | v1 runner 의 모드와 colors (V-color, SA_TUNE), calibrate2, benchall |
| `tests/test_gen_acwm_v2.py` | CPU 시험 (가짜 pyflex) |

## 더한 것

- **마찰**: config 의 `friction` (기본 1.0 = sand v3 의 값) 이 `set_scene` 의 인자 4, 5 (static, dynamic) 로 간다. 감쇠와 응집은 그대로다 (scene 헤더의 상수, 다시 빌드하지 않는다). 모든 episode 의 json 에 `friction` 과 쓴 색이 적힌다.
- **색**: config 의 `sand_color`, `table_color` 나 `$AM_COLORS` 의 json (아래 colors 의 출력) 로 정하고, 둘 다 없으면 gen_acwm 의 상수다. config 가 `$AM_COLORS` 보다 앞선다.
- **V-color** (`--colors`): 판을 먼 곳에 두고 1.0 배 episode 하나를 가라앉힌 frame 0 에서 모래 pixel 의 RGB 중앙값과 탁자의 한 patch 를 목표 (모래 (77, 219, 253), 탁자 (226, 224, 225)) 와 채널마다 10 안인지 본다. `colors.json` 에 passed 와 값이 적히고, 넘지 못하면 종료 코드 3 이다. `--tune` 이면 색을 목표 쪽으로 고쳐 가며 (6 번까지) `colors_cfg.json` 에 쓴다. runner 는 이 file 이 있으면 이후 모든 모드에서 `AM_COLORS` 로 읽는다.
- **둘째 calibration 단계** (`--calibrate2`, 설계 12): 첫 단계에서 고른 쌍의 `cfg_r<r>_L<L>.json` 에 마찰 static = dynamic ∈ {0.25, 0.5, 1.0} 을 주고, 마찰마다 한 변 개수 nx1 을 다시 4,719 pixel 의 3 % 안으로 맞춘 뒤 같은 20 episode 로 C1, C2, C3 를 낸다. `calibrate2_r<r>_L<L>.json`, `cfg_r<r>_L<L>_f<마찰>.json` ({"radius", "layers", "nx1", "friction"}), 그림이 나온다. 결과에는 `C1_in_range_1.07_1.52` 가 더 있다.
- **benchall**: 폴더의 `cfg_*.json` 마다 8 양의 생성 시간을 재고 (episode 하나씩 SA_PER) 한 번에 낸다 (`bench_<cfg>.json`, 쌍마다의 생성 시간 규칙용).

## 실행 (Hardware)

```
R=<root>; export SA_ROOT=$R SA_PY=$R/envs/dino_wm/bin/python SA_OUT=$R/runs/sand_sim/acwm_match AM_ACWM=<ACWM ind_train 의 사본> CUDA_VISIBLE_DEVICES=0 EGL_GPU=0 PATH=<ffmpeg>:$PATH
S=$R/results/sand_sim/acwm_match/run_gen_acwm_v2.sh
SA_TUNE=1 bash $S colors        # 색 확인과 조정 -> colors_cfg.json (V-color 가 passed 여야 함)
bash $S vcam                    # V-cam
bash $S calibrate               # 첫 단계 (마찰 1.0): r 셋 x 층 넷 -> $SA_OUT/cal
SA_CFG_DIR=$SA_OUT/cal SA_PER=2 bash $S benchall    # 쌍마다의 생성 시간 -> $SA_OUT/benchall
SA_BASE_CONFIG=$SA_OUT/cal/cfg_r<r>_L<L>.json bash $S calibrate2   # 둘째 단계 (첫 단계에서 고른 쌍) -> $SA_OUT/cal2
SA_CONFIG=<고른 cfg> bash $S smoke ; SA_CONFIG=<고른 cfg> bash $S gen
```

- calibrate2 는 마찰 셋 × 20 episode 라 첫 단계의 한 쌍의 3 배쯤 (이 machine 의 3090 에서 episode 하나 2–7 초).
- 쌍은 Designer 의 고름 규칙으로 고른다 (생성 시간 규칙을 넘는 쌍을 빼고, C1 이 1.23 에 가장 가까운 것, 같으면 C2, 그래도 같으면 빠른 것). 마찰도 같다 (C1 이 1.23 에 가장 가까운 값). 둘째 단계 뒤에도 C1 이 1.07–1.52 밖이면 생성을 시작하지 말고 Lab 과 Designer 에게 알린다.

## 시험

```
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
  envs/dino_wm/bin/python results/sand_sim/acwm_match/tests/test_gen_acwm_v2.py
```
