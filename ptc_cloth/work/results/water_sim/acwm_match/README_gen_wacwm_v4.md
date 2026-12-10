# gen_wacwm v4: +z 조명, 브래킷 채운 비 맞춤, 설정 병합 고침 (Coder0, 2026-12-09)

host2 에서 실행한 `gen_wacwm_v3` 확인 결과 (Hardware 보고) 에서 나온 세 가지 문제를 고친 판이다. 통과한 `gen_wacwm_v3` (`ff3b2635`), `v2` (`9f2898f9`), `v1` (`3944734c`) 은 건드리지 않고 import 해 바꾼다.

| file | 하는 일 |
|---|---|
| `gen_wacwm_v4.py` | 브래킷 할선 `tune_fill_v4` (고정 컵 위치), 일곱 영역 확인과 전체 설정 저장을 하는 `colors_v4`, `AM_COLORS` 병합 `load_cfg_v4` |
| `run_gen_wacwm_v4.sh` | 러너: `WA_CONFIG` 가 있어도 `colors_cfg.json` 이 있으면 `AM_COLORS` 전달, `tunefill` 기본 10 round |
| `run_wacwm_look_v2.sh` | 빛 탐색 격자: 기본 `WA_LIGHT_DIRS` 맨 앞에 카메라 쪽 `+z` 방향 (`0,5,3.5`, `0,5,2.5`) 포함 |
| `wacwm_cfg_v4.json` | 기본 설정: `cup_x [-0.81, -0.71]`, `draw_planes 0`, `light_dir [0.0, 5.0, 3.5]`, `light_fov 100.0` |
| `tests/test_gen_wacwm_v4.py` | CPU 시험 (가파른 곡선에서 v3 발산 재현 및 v4 수렴 확인, 설정 병합 확인) |

## 바뀐 것 세 가지

1. **카메라 쪽 `+z` 빛 방향**: 수직 위쪽 빛 (`z ≈ 0`) 에서는 컵 앞면 물의 B 채널이 204 에 막혔고, `light_dir [0, 5, 3.5]`, `light_fov 100` 에서는 일곱 영역 모두 오차 2.0 안, `table_spread 0.0` 으로 통과했다. `run_wacwm_look_v2.sh` 의 기본 후보 맨 앞과 `wacwm_cfg_v4.json` 에 이 방향을 넣었다.
2. **`tune_fill` 수렴 (`tune_fill_v4`)**: `d(ln fill)/d(ln scale) ≈ 1.6 > 1` 과 round 마다 새 컵 위치를 뽑던 문제 때문에 곱셈 갱신이 진동했다. 이제 `default_rng(7)` 로 컵 위치를 처음 한 번만 뽑아 모든 round 에 고정하고, 브래킷 `(lo, hi)` 가 잡히기 전에는 감쇠 거듭제곱 이동 (`(target / f)^0.55`), 잡힌 뒤에는 `[lo + 0.2*(hi-lo), hi - 0.2*(hi-lo)]` 안의 안전 할선법을 쓰며, 정수 줄 양자화로 이미 본 줄 수가 다시 나오면 `±1` 줄로 옮긴다 (기본 10 round).
3. **설정 병합 (`load_cfg_v4`, `colors_v4`)**: `load_cfg_v4` 는 기본 설정 위에 `AM_COLORS` 를 먼저 얹고 `--config` 파일을 그 위에 얹어, `--config` 에 색 키가 없어도 맞춘 색이 빠지지 않는다. 또한 `colors --tune` 은 일곱 영역 모두를 확인하고 `colors_cfg.json` (두 색 키) 과 함께 전체 설정 사본 `cfg_colors.json` 을 저장한다.

## 실행 순서 (Hardware, GPU)

```bash
# 이미 통과한 host2 cfg_after_look.json (ea953957) 이 있으면 바로 2번부터 실행 가능
# 1. 빛 + 색 맞춤 (새로 할 때)
CUDA_VISIBLE_DEVICES=0 WA_CONFIG=results/water_sim/acwm_match/wacwm_cfg_v4.json WA_TUNE=1 \
  bash results/water_sim/acwm_match/run_gen_wacwm_v4.sh colors
# 2. 채운 비 맞춤 -> $WA_OUT/tunefill/cfg_fill.json
CUDA_VISIBLE_DEVICES=0 WA_CONFIG=$WA_OUT/colors/cfg_colors.json \
  bash results/water_sim/acwm_match/run_gen_wacwm_v4.sh tunefill
# 3. 가라앉힘 길이 탐색 -> $WA_OUT/settle/cfg_settle.json
CUDA_VISIBLE_DEVICES=0 WA_CONFIG=$WA_OUT/tunefill/cfg_fill.json \
  bash results/water_sim/acwm_match/run_gen_wacwm_v4.sh settle
# 4. smoke -> calibrate -> bench -> scene -> gen
CUDA_VISIBLE_DEVICES=0 WA_CONFIG=$WA_OUT/settle/cfg_settle.json \
  bash results/water_sim/acwm_match/run_gen_wacwm_v4.sh smoke
```

## 시험

```bash
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
  envs/dino_wm/bin/python results/water_sim/acwm_match/tests/test_gen_wacwm_v4.py
```
